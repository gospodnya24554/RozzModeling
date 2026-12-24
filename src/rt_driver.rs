//! Compute GI with optional native inline ray queries. One static world-space
//! BLAS preserves the primitive numbering used by the shading/index buffers.
//! Camera changes reuse the TLAS and the two vertex radiance caches.
use crate::{
    radiance,
    scene::{MAX_TRIANGLES, MAX_VERTICES},
};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    mem::size_of,
    sync::{mpsc, Arc, OnceLock},
    time::Duration,
};
use wgpu::{Backends, BufferUsages as Usage, DeviceType, Features};

const QUERY: Features = Features::EXPERIMENTAL_RAY_QUERY;
const TIMEOUT: Duration = Duration::from_secs(60);
type Result<T> = std::result::Result<T, String>;
type Vertex = [f32; 12];
type Uniform = [[f32; 4]; 8];
type Image = Vec<[f32; 4]>;

fn enumerate(backends: Backends) -> Vec<wgpu::Adapter> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    desc.backends &= backends & wgpu::Instance::enabled_backend_features();
    let enabled = desc.backends;
    if enabled.is_empty() {
        return Vec::new();
    }
    let instance = wgpu::Instance::new(desc);
    let mut adapters = pollster::block_on(instance.enumerate_adapters(enabled));
    adapters.sort_by_key(|adapter| match adapter.get_info().device_type {
        DeviceType::DiscreteGpu => 0,
        DeviceType::IntegratedGpu => 1,
        DeviceType::VirtualGpu => 2,
        DeviceType::Other => 3,
        DeviceType::Cpu => 4,
    });
    adapters
}

fn physical(kind: DeviceType) -> bool {
    matches!(kind, DeviceType::DiscreteGpu | DeviceType::IntegratedGpu)
}

fn describe(adapter: &wgpu::Adapter) -> Value {
    let info = adapter.get_info();
    json!({
        "device": info.name,
        "type": format!("{:?}", info.device_type),
        "backend": format!("{:?}", info.backend),
        "driver": info.driver,
        "driver_info": info.driver_info,
        "physical_gpu": physical(info.device_type),
        "ray_query": adapter.features().contains(QUERY),
        "max_storage_binding_bytes": adapter.limits().max_storage_buffer_binding_size,
    })
}

pub(crate) fn adapters() -> Value {
    let available = enumerate(Backends::VULKAN | Backends::DX12);
    Value::Array(available.iter().map(describe).collect())
}

struct Scene<'a> {
    vertices: &'a [Vertex],
    indices: &'a [u32],
    extent: [u32; 2],
}

impl Scene<'_> {
    fn validate(&self) -> Result<()> {
        let [w, h] = self.extent;
        if !(1..=4096).contains(&w) || !(1..=4096).contains(&h) || w * h > 4096 * 2160 {
            return Err("unsupported image size (4096 per side, 4096x2160 pixels maximum)".into());
        }
        if !(3..=MAX_VERTICES).contains(&self.vertices.len())
            || !(3..=MAX_TRIANGLES * 3).contains(&self.indices.len())
            || !self.indices.len().is_multiple_of(3)
            || self
                .indices
                .iter()
                .any(|&i| i as usize >= self.vertices.len())
            || self
                .vertices
                .iter()
                .any(|v| v[..3].iter().any(|x| !x.is_finite()))
        {
            return Err("invalid or oversized ray-tracing geometry".into());
        }
        Ok(())
    }

    fn image_bytes(&self) -> u64 {
        u64::from(self.extent[0] * self.extent[1]) * 16
    }

    fn limits(&self, query: bool) -> wgpu::Limits {
        let bytes = self.image_bytes();
        let mut limits = wgpu::Limits {
            max_storage_buffers_per_shader_stage: if query { 6 } else { 7 },
            max_buffer_size: (bytes * 2).max(64 << 20),
            max_storage_buffer_binding_size: bytes.max(64 << 20),
            ..wgpu::Limits::downlevel_defaults()
        };
        if query {
            // Some wgpu versions check both the vertex and primitive count.
            limits.max_blas_primitive_count =
                self.vertices.len().max(self.indices.len() / 3) as u32;
            limits.max_blas_geometry_count = 1;
            limits.max_tlas_instance_count = 1;
            limits.max_acceleration_structures_per_shader_stage = 1;
        }
        limits
    }
}

struct Context {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fault: Arc<OnceLock<String>>,
}

impl Context {
    fn open(adapter: &wgpu::Adapter, scene: &Scene<'_>, query: bool) -> Result<Self> {
        let limits = scene.limits(query);
        let mut violation = None;
        limits.check_limits_with_fail_fn(&adapter.limits(), true, |name, need, got| {
            violation = Some(format!("limit {name}: need {need}, adapter provides {got}"));
        });
        if let Some(message) = violation {
            return Err(message);
        }
        let mut desc = wgpu::DeviceDescriptor {
            label: Some("RozzModeling GI"),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        };
        if query {
            if !adapter.features().contains(QUERY) {
                return Err("inline ray queries unsupported".into());
            }
            desc.required_features = QUERY;
            // SAFETY: opt in only to wgpu's experimental ray query feature.
            // Use trusted built-in WGSL, validated triangle/index bounds and
            // wgpu's checked BLAS/TLAS builder. No untrusted shader is run.
            desc.experimental_features = unsafe { wgpu::ExperimentalFeatures::enabled() };
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&desc))
            .map_err(|e| format!("request_device: {e}"))?;
        let fault = Arc::new(OnceLock::new());
        let errors = fault.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let _ = errors.set(format!("wgpu: {e}"));
        }));
        let lost = fault.clone();
        device.set_device_lost_callback(move |reason, message| {
            let _ = lost.set(format!("device lost ({reason:?}): {message}"));
        });
        Ok(Self {
            device,
            queue,
            fault,
        })
    }

    fn check(&self) -> Result<()> {
        match self.fault.get() {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    fn wait(&self, index: wgpu::SubmissionIndex) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: Some(TIMEOUT),
            })
            .map_err(|e| format!("GI completion: {e}"))?;
        self.check()
    }

    fn buffer(&self, label: &str, size: u64, usage: Usage) -> Result<wgpu::Buffer> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
        self.check()?;
        Ok(buffer)
    }

    fn upload(&self, label: &str, data: &[u8], usage: Usage) -> Result<wgpu::Buffer> {
        let buf = self.buffer(label, data.len() as u64, usage | Usage::COPY_DST)?;
        self.queue.write_buffer(&buf, 0, data);
        self.check()?;
        Ok(buf)
    }

    fn build_tlas(
        &self,
        scene: &Scene<'_>,
        vertices: &wgpu::Buffer,
        indices: &wgpu::Buffer,
    ) -> Result<wgpu::Tlas> {
        let size = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: scene.vertices.len() as u32,
            index_format: Some(wgpu::IndexFormat::Uint32),
            index_count: Some(scene.indices.len() as u32),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let flags = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
        let update_mode = wgpu::AccelerationStructureUpdateMode::Build;
        let blas = self.device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("static world BLAS"),
                flags,
                update_mode,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size.clone()],
            },
        );
        self.check()?;
        let mut tlas = self.device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("world TLAS"),
            max_instances: 1,
            flags,
            update_mode,
        });
        self.check()?;
        tlas[0] = Some(wgpu::TlasInstance::from_blas_untransformed(&blas));
        let geometry = wgpu::BlasTriangleGeometry {
            size: &size,
            vertex_buffer: vertices,
            first_vertex: 0,
            vertex_stride: size_of::<Vertex>() as u64,
            index_buffer: Some(indices),
            first_index: Some(0),
            transform_buffer: None,
            transform_buffer_offset: None,
        };
        let build = wgpu::BlasBuildEntry {
            blas: &blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![geometry]),
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures([&build], [&tlas]);
        self.check()?;
        let index = self
            .queue
            .submit([encoder.finish()])
            .ok_or("GPU submission failed")?;
        self.check()?;
        self.wait(index)?;
        Ok(tlas)
    }
}

// Both passes share the same explicit layout even when an entry point uses
// only some bindings. A software pipeline never declares a native TLAS.
fn layout(device: &wgpu::Device, query: bool) -> wgpu::BindGroupLayout {
    use wgpu::{BindingType, BufferBindingType};
    let entries: [_; 8] = std::array::from_fn(|i| {
        let ty = if i == 4 && query {
            BindingType::AccelerationStructure {
                vertex_return: false,
            }
        } else {
            BindingType::Buffer {
                ty: match i {
                    0 => BufferBindingType::Uniform,
                    _ => BufferBindingType::Storage {
                        read_only: matches!(i, 1 | 2 | 4),
                    },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        };
        wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        }
    });
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("GI scene layout"),
        entries: &entries,
    })
}

pub(crate) struct Session {
    pub info: Value,
    context: Context,
    bindings: wgpu::BindGroup,
    cache: wgpu::ComputePipeline,
    render: wgpu::ComputePipeline,
    uniform: wgpu::Buffer,
    color: wgpu::Buffer,
    guide: wgpu::Buffer,
    staging: wgpu::Buffer,
    extent: [u32; 2],
    vertex_count: u32,
    pending: VecDeque<wgpu::SubmissionIndex>,
}

impl Session {
    pub(crate) fn new(
        mode: &str,
        vertices: &[Vertex],
        indices: &[u32],
        extent: [u32; 2],
    ) -> Result<Self> {
        let scene = Scene {
            vertices,
            indices,
            extent,
        };
        scene.validate()?;
        let both = Backends::VULKAN | Backends::DX12;
        let attempts: &[(Backends, bool)] = match mode {
            "auto" => &[(both, true), (both, false)],
            "software" => &[(both, false)],
            "vulkan" | "test-rt" => &[(Backends::VULKAN, true)],
            "dx12" => &[(Backends::DX12, true)],
            _ => return Err(format!("unknown ray traversal mode {mode}")),
        };
        let mut failures = Vec::new();
        for &(backends, query) in attempts {
            // Re-enumerate to avoid requesting two devices from one adapter
            // handle if native pipeline creation failed in automatic mode.
            for adapter in enumerate(backends) {
                let info = adapter.get_info();
                let label = format!("{} ({:?})", info.name, info.backend);
                if query && mode != "test-rt" && !physical(info.device_type) {
                    failures.push(format!("{label}: not a physical GPU"));
                    continue;
                }
                match Self::create(&adapter, &scene, query) {
                    Ok(mut session) => {
                        session.info["mode"] = json!(mode);
                        session.info["fallback_reasons"] = json!(failures);
                        return Ok(session);
                    }
                    Err(e) => failures.push(format!("{label}: {e}")),
                }
            }
        }
        if mode == "dx12" {
            failures.push(
                "DXR needs D3D12 ray tracing tier 1.1 and a compatible dxcompiler.dll".into(),
            );
        }
        Err(format!(
            "no compatible adapter for {mode}: {}",
            failures.join(" | ")
        ))
    }

    fn create(adapter: &wgpu::Adapter, scene: &Scene<'_>, query: bool) -> Result<Self> {
        let context = Context::open(adapter, scene, query)?;
        let device = &context.device;
        let group_layout = layout(device, query);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GI compute layout"),
            bind_group_layouts: &[Some(&group_layout)],
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GI"),
            source: wgpu::ShaderSource::Wgsl(radiance::shader(query).into()),
        });
        context.check()?;
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let cache = pipeline("update_cache");
        let render = pipeline("render");
        context.check()?;

        let uniform = context.buffer(
            "GI camera and sample",
            size_of::<Uniform>() as u64,
            Usage::UNIFORM | Usage::COPY_DST,
        )?;
        let geometry_usage = if query {
            Usage::STORAGE | Usage::BLAS_INPUT
        } else {
            Usage::STORAGE
        };
        let vertices = context.upload(
            "GI vertices",
            bytemuck::cast_slice(scene.vertices),
            geometry_usage,
        )?;
        let indices = context.upload(
            "GI indices",
            bytemuck::cast_slice(scene.indices),
            geometry_usage,
        )?;
        let tlas;
        let nodes;
        let traversal = if query {
            tlas = context.build_tlas(scene, &vertices, &indices)?;
            tlas.as_binding()
        } else {
            let bvh = radiance::bvh(scene.vertices, scene.indices);
            if bvh.is_empty() || bvh.len() > MAX_TRIANGLES * 2 + 1 {
                return Err("invalid software BVH size".into());
            }
            nodes = context.upload("GI BVH", bytemuck::cast_slice(&bvh), Usage::STORAGE)?;
            nodes.as_entire_binding()
        };
        let vertex_count = scene.vertices.len() as u32;
        let cache_bytes = u64::from(vertex_count) * 16;
        let cache_a = context.buffer("radiance A", cache_bytes, Usage::STORAGE)?;
        let cache_b = context.buffer("radiance B", cache_bytes, Usage::STORAGE)?;
        let output = Usage::STORAGE | Usage::COPY_SRC;
        let color = context.buffer("radiance image", scene.image_bytes(), output)?;
        let guide = context.buffer("depth and normal", scene.image_bytes(), output)?;
        let staging = context.buffer(
            "GI readback",
            scene.image_bytes() * 2,
            Usage::COPY_DST | Usage::MAP_READ,
        )?;
        let mut binding = 0;
        let entries = [
            uniform.as_entire_binding(),
            vertices.as_entire_binding(),
            indices.as_entire_binding(),
            color.as_entire_binding(),
            traversal,
            cache_a.as_entire_binding(),
            cache_b.as_entire_binding(),
            guide.as_entire_binding(),
        ]
        .map(|resource| {
            let entry = wgpu::BindGroupEntry { binding, resource };
            binding += 1;
            entry
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GI resources"),
            layout: &group_layout,
            entries: &entries,
        });
        context.check()?;
        let mut info = describe(adapter);
        info["traversal"] = json!(if !query {
            "wgsl_bvh"
        } else if adapter.get_info().backend == wgpu::Backend::Dx12 {
            "dxr_ray_query"
        } else {
            "vulkan_ray_query"
        });
        info["hardware_rt"] = json!(query && physical(adapter.get_info().device_type));
        Ok(Self {
            info,
            context,
            bindings,
            cache,
            render,
            uniform,
            color,
            guide,
            staging,
            extent: scene.extent,
            vertex_count,
            pending: VecDeque::new(),
        })
    }

    /// The caller sets the image sample to zero after camera changes while
    /// retaining the independent world-space cache iteration counter.
    pub(crate) fn step(&mut self, uniform: &Uniform) -> Result<()> {
        let [w, h] = self.extent;
        if uniform[0][..2] != [w as f32, h as f32]
            || !uniform.iter().flatten().all(|v| v.is_finite())
        {
            return Err("invalid GI uniforms or viewport mismatch".into());
        }
        self.context.check()?;
        if self.pending.len() >= 3 {
            self.context.wait(self.pending.pop_front().unwrap())?;
        }
        let ctx = &self.context;
        ctx.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        // Two separate compute passes provide a storage barrier between this
        // iteration's radiance writes and the primary rays that consume them.
        for (pipeline, x, y) in [
            (&self.cache, self.vertex_count.div_ceil(64), 1),
            (&self.render, w.div_ceil(8), h.div_ceil(8)),
        ] {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        ctx.check()?;
        let index = ctx
            .queue
            .submit([encoder.finish()])
            .ok_or("GPU submission failed")?;
        ctx.check()?;
        self.pending.push_back(index);
        Ok(())
    }

    pub(crate) fn readback(&mut self) -> Result<(Image, Image)> {
        let ctx = &self.context;
        ctx.check()?;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let bytes = self.color.size();
        encoder.copy_buffer_to_buffer(&self.color, 0, &self.staging, 0, bytes);
        encoder.copy_buffer_to_buffer(&self.guide, 0, &self.staging, bytes, bytes);
        let index = ctx
            .queue
            .submit([encoder.finish()])
            .ok_or("GPU submission failed")?;
        ctx.check()?;
        let (tx, rx) = mpsc::sync_channel(1);
        self.staging
            .map_async(wgpu::MapMode::Read, .., move |status| {
                let _ = tx.send(status);
            });
        let read = || -> Result<(Image, Image)> {
            ctx.wait(index)?;
            rx.recv_timeout(TIMEOUT)
                .map_err(|e| format!("GI callback: {e}"))?
                .map_err(|e| format!("GI mapping: {e}"))?;
            let data = self
                .staging
                .get_mapped_range(..)
                .map_err(|e| format!("GI pixels: {e}"))?;
            let pixels = bytemuck::try_cast_slice::<_, [f32; 4]>(&data)
                .map_err(|e| format!("GI alignment: {e}"))?;
            let (rgba, guide) = pixels.split_at(bytes as usize / 16);
            Ok((rgba.to_vec(), guide.to_vec()))
        }();
        self.staging.unmap();
        self.pending.clear();
        read
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_mesh_and_images_before_driver_access() {
        let vertices = [[0.; 12]; 3];
        for indices in [&[0, 1, 3][..], &[0, 1, 2, 0][..], &[]] {
            assert!(Session::new("auto", &vertices, indices, [2, 2]).is_err());
        }
        for extent in [[0, 2], [1, u32::MAX], [4096, 2161]] {
            assert!(Session::new("auto", &vertices, &[0, 1, 2], extent).is_err());
        }
        let mut invalid = vertices;
        invalid[0][1] = f32::NAN;
        assert!(Session::new("auto", &invalid, &[0, 1, 2], [2, 2]).is_err());
    }

    #[test]
    fn reports_rt_eligibility_conservatively() {
        assert!(!physical(DeviceType::Cpu));
        assert!(!physical(DeviceType::VirtualGpu));
        assert!(!physical(DeviceType::Other));
        assert!(physical(DeviceType::DiscreteGpu));
        assert!(physical(DeviceType::IntegratedGpu));
    }
}
