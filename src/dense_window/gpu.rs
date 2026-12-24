//! Indexed clay preview. Mesh buffers stay resident across pointer motion.
//! The cheap compositor can refresh the ring without rasterizing geometry again.
use super::{Camera, Toolbar};
use crate::{
    dense_sculpt::Sculpt, error, gpu_surface_command::valid_size, virtual_geo::Frame, Result,
};
use glam::{Vec2, Vec3};
use minifb::{Window, WindowOptions};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::{Arc, OnceLock},
    time::Duration,
};
use wgpu::{util::DeviceExt, BufferUsages as Buf, TextureFormat as Format, TextureUsages as Tex};

const COLOR: Format = Format::Rgba8UnormSrgb;
const DEPTH: Format = Format::Depth32Float;
const STRIDE: u64 = size_of::<[f32; 6]>() as u64;

struct Batch {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
}

fn pack(points: &[Vec3], normals: &[Vec3], range: Range<usize>, out: &mut Vec<[f32; 6]>) {
    out.clear();
    out.extend(range.map(|i| {
        let p = points[i];
        let n = normals[i];
        [p.x, p.y, p.z, n.x, n.y, n.z]
    }));
}

// Merge nearby sorted IDs to avoid one staging allocation per changed vertex.
// Limit writes for scattered changes by falling back to one dirty bounding span.
fn upload_ranges(ids: &[u32]) -> Vec<Range<usize>> {
    let Some(&first) = ids.first() else {
        return Vec::new();
    };
    let mut ranges = Vec::new();
    let mut current = first as usize..first as usize + 1;
    for &id in &ids[1..] {
        let i = id as usize;
        if i > current.end + 24 {
            if ranges.len() >= 1023 {
                ranges.clear();
                ranges.push(first as usize..*ids.last().unwrap() as usize + 1);
                return ranges;
            }
            ranges.push(current);
            current = i..i + 1;
        } else {
            current.end = i + 1;
        }
    }
    ranges.push(current);
    ranges
}

pub(super) struct Native {
    // Drop the surface BEFORE its owning minifb Win32 / X11 window.
    surface: wgpu::Surface<'static>,
    pub window: Window,
    config: wgpu::SurfaceConfiguration,
}

pub(super) struct Viewport<T = Native> {
    pub target: T,
    pub adapter: Value,
    pub uploads: u64,
    pub patch_bytes: u64,
    pub page_uploads: usize,
    pub rerender: bool,
    size: [u32; 2],
    device: wgpu::Device,
    queue: wgpu::Queue,
    fault: Arc<OnceLock<String>>,
    depth: wgpu::TextureView,
    clay: wgpu::TextureView,
    chrome: wgpu::Texture,
    uniform: wgpu::Buffer,
    shader: wgpu::RenderPipeline,
    compose: wgpu::RenderPipeline,
    model_group: wgpu::BindGroup,
    screen_group: wgpu::BindGroup,
    batches: BTreeMap<u32, Batch>,
    scratch: Vec<[f32; 6]>,
}

fn fail(message: impl std::fmt::Display) -> crate::SceneError {
    error("gpu_surface_frame", "dense_window", message)
}

impl Viewport {
    pub fn new(size: [u32; 2], title: &str, bounded: bool) -> Result<Self> {
        let [w, h] = size;
        if !valid_size(size) {
            return Err(fail("invalid viewport extent"));
        }
        let mut window = Window::new(title, w as usize, h as usize, WindowOptions::default())
            .map_err(|e| error("gpu_surface_window", "dense_window", format!("{e:?}")))?;
        window.set_target_fps(if bounded { 0 } else { 60 });
        if window.get_size() != (w as usize, h as usize) {
            return Err(fail("unexpected native client size"));
        }
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        // SAFETY: minifb's native Win32/X11 handles outlive the surface both
        // on early returns (local drop order) and in Viewport (field order).
        // No handle leaves this window's UI thread.
        let surface = unsafe {
            let target = wgpu::SurfaceTargetUnsafe::from_display_and_window(&window, &window)
                .map_err(fail)?;
            instance.create_surface_unsafe(target)
        }
        .map_err(fail)?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(fail)?;

        let caps = surface.get_capabilities(&adapter);
        let mut config = surface
            .get_default_config(&adapter, w, h)
            .ok_or_else(|| fail("no surface configuration"))?;
        config.format = [Format::Bgra8UnormSrgb, COLOR]
            .into_iter()
            .find(|f| caps.formats.contains(f))
            .ok_or_else(|| fail("sRGB surface required"))?;
        config.present_mode = wgpu::PresentMode::Fifo;
        config.desired_maximum_frame_latency = 2;
        let format = config.format;
        let view = Self::init(
            Native {
                surface,
                window,
                config,
            },
            size,
            format,
            adapter,
        )?;
        view.target
            .surface
            .configure(&view.device, &view.target.config);
        view.check()?;
        Ok(view)
    }
    pub fn acquire(&mut self) -> Result<Option<wgpu::SurfaceTexture>> {
        use wgpu::CurrentSurfaceTexture::*;
        self.check()?;
        match self.target.surface.get_current_texture() {
            Success(image) | Suboptimal(image) => Ok(Some(image)),
            Timeout | Occluded => Ok(None),
            Outdated => {
                self.target
                    .surface
                    .configure(&self.device, &self.target.config);
                Ok(None)
            }
            Lost | Validation => {
                self.check()?;
                Err(fail("surface lost or failed validation"))
            }
        }
    }

    pub fn present(
        &mut self,
        image: wgpu::SurfaceTexture,
        camera: &Camera,
        toolbar: &mut Toolbar,
        ring: Option<(Vec2, f32)>,
        tint: [f32; 4],
    ) -> Result<()> {
        self.draw(&image.texture, camera, toolbar, ring, tint)?;
        self.queue.present(image);
        self.check()
    }
}

impl<T> Viewport<T> {
    fn init(target: T, size: [u32; 2], format: Format, adapter: wgpu::Adapter) -> Result<Self> {
        let [w, h] = size;
        let info = adapter.get_info();
        let adapter_info = json!({"name":info.name,"backend":format!("{:?}",info.backend),"device_type":format!("{:?}",info.device_type)});
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Dense mesh editor"),
            required_limits: wgpu::Limits {
                max_texture_dimension_2d: 4096,
                ..wgpu::Limits::downlevel_webgl2_defaults()
            },
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(fail)?;
        let fault = Arc::new(OnceLock::new());
        let lost = fault.clone();
        device.set_device_lost_callback(move |reason, message| {
            let _ = lost.set(format!("device lost ({reason:?}): {message}"));
        });
        let errors = fault.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let _ = errors.set(e.to_string());
        }));

        let texture = |height, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("dense viewport"),
                size: wgpu::Extent3d {
                    width: w,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let depth = texture(h, DEPTH, Tex::RENDER_ATTACHMENT).create_view(&Default::default());
        let clay = texture(h, COLOR, Tex::RENDER_ATTACHMENT | Tex::TEXTURE_BINDING)
            .create_view(&Default::default());
        let chrome = texture(
            super::hud::HEIGHT,
            COLOR,
            Tex::COPY_DST | Tex::TEXTURE_BINDING,
        );
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dense view"),
            size: 128,
            usage: Buf::UNIFORM | Buf::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::include_wgsl!("dense.wgsl"));
        let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
        let layouts = [Some(wgpu::VertexBufferLayout {
            array_stride: STRIDE,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attrs,
        })];
        let pipeline = |model: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(if model {
                    "dense indexed clay"
                } else {
                    "dense toolbar"
                }),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(if model { "model" } else { "screen" }),
                    compilation_options: Default::default(),
                    buffers: if model { &layouts } else { &[] },
                },
                primitive: Default::default(),
                depth_stencil: model.then_some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(if model { "shade" } else { "compose" }),
                    compilation_options: Default::default(),
                    targets: &[Some(if model { COLOR } else { format }.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let shader = pipeline(true);
        let compose = pipeline(false);
        if let Some(message) = fault.get() {
            return Err(fail(message));
        }
        let binding = || wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        };
        let model_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dense camera"),
            layout: &shader.get_bind_group_layout(0),
            entries: &[binding()],
        });
        let screen_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dense compositor"),
            layout: &compose.get_bind_group_layout(0),
            entries: &[
                binding(),
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&clay),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &chrome.create_view(&Default::default()),
                    ),
                },
            ],
        });
        if let Some(message) = fault.get() {
            return Err(fail(message));
        }
        Ok(Self {
            target,
            adapter: adapter_info,
            uploads: 0,
            patch_bytes: 0,
            page_uploads: 0,
            rerender: true,
            size,
            device,
            queue,
            fault,
            depth,
            clay,
            chrome,
            uniform,
            shader,
            compose,
            model_group,
            screen_group,
            batches: BTreeMap::new(),
            scratch: Vec::new(),
        })
    }

    fn upload(&mut self, id: u32, points: &[Vec3], normals: &[Vec3], indices: &[u32]) {
        pack(points, normals, 0..points.len(), &mut self.scratch);
        let buffer = |bytes, usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("dense geometry"),
                    contents: bytes,
                    usage,
                })
        };
        self.batches.insert(
            id,
            Batch {
                vertices: buffer(
                    bytemuck::cast_slice(&self.scratch),
                    Buf::VERTEX | Buf::COPY_DST,
                ),
                indices: buffer(bytemuck::cast_slice(indices), Buf::INDEX),
                count: indices.len() as u32,
            },
        );
        self.uploads += STRIDE * points.len() as u64 + 4 * indices.len() as u64;
        self.rerender = true;
    }

    pub fn update_pages(&mut self, frame: &Frame) {
        let ids = frame.pages.iter().map(|p| p.id).collect::<BTreeSet<_>>();
        self.batches.retain(|id, _| ids.contains(id));
        for page in &frame.pages {
            if !self.batches.contains_key(&page.id) {
                self.upload(page.id, &page.positions, &page.normals, &page.indices);
                self.page_uploads += 1;
            }
        }
        self.rerender = true;
    }

    pub fn update_sculpt(&mut self, sculpt: &mut Sculpt) {
        let ids = sculpt.take_dirty();
        if self.batches.is_empty() {
            self.upload(0, sculpt.positions(), sculpt.normals(), sculpt.indices());
            // A whole mesh mirror is unnecessary after the initial transfer.
            self.scratch = Vec::new();
            return;
        }
        for range in upload_ranges(&ids) {
            let offset = range.start as u64 * STRIDE;
            pack(
                sculpt.positions(),
                sculpt.normals(),
                range,
                &mut self.scratch,
            );
            let bytes = bytemuck::cast_slice(&self.scratch);
            self.queue
                .write_buffer(&self.batches[&0].vertices, offset, bytes);
            self.patch_bytes += bytes.len() as u64;
            self.rerender = true;
        }
    }

    pub fn check(&self) -> Result<()> {
        self.fault.get().map_or(Ok(()), |e| Err(fail(e)))
    }

    pub fn finish(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(30)),
            })
            .map_err(fail)?;
        self.check()
    }

    fn draw(
        &mut self,
        image: &wgpu::Texture,
        camera: &Camera,
        toolbar: &mut Toolbar,
        ring: Option<(Vec2, f32)>,
        tint: [f32; 4],
    ) -> Result<()> {
        if toolbar.dirty {
            self.queue.write_texture(
                self.chrome.as_image_copy(),
                bytemuck::cast_slice(&toolbar.pixels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.size[0] * 4),
                    rows_per_image: None,
                },
                self.chrome.size(),
            );
            toolbar.dirty = false;
        }
        let (p, r) = ring.unwrap_or_default();
        let light = (camera.back + camera.up * 0.85 - camera.right * 0.65).normalize();
        let mut data = [[0f32; 4]; 8];
        data[..4].copy_from_slice(&camera.clip.to_cols_array_2d());
        data[4] = camera.eye.extend(1.).to_array();
        data[5] = light.extend(0.).to_array();
        data[6] = [p.x, p.y, r, toolbar.height as f32];
        data[7] = tint;
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::cast_slice(&data));

        let mut encoder = self.device.create_command_encoder(&Default::default());
        if self.rerender {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dense clay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.clay,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_viewport(
                0.,
                toolbar.height as f32,
                self.size[0] as f32,
                (self.size[1] - toolbar.height) as f32,
                0.,
                1.,
            );
            pass.set_pipeline(&self.shader);
            pass.set_bind_group(0, &self.model_group, &[]);
            for batch in self.batches.values() {
                pass.set_vertex_buffer(0, batch.vertices.slice(..));
                pass.set_index_buffer(batch.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..batch.count, 0, 0..1);
            }
            self.rerender = false;
        }
        {
            let surface_view = image.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("dense compose"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.compose);
            pass.set_bind_group(0, &self.screen_group, &[]);
            pass.draw(0..3, 0..1);
        }
        let _ = self.queue.submit([encoder.finish()]);

        self.check()
    }
}

impl Viewport<()> {
    pub fn offline(size: [u32; 2]) -> Result<Self> {
        if !valid_size(size) {
            return Err(fail("maximum capture 4096 per side, 1920x1080 pixels"));
        }
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(fail)?;
        Self::init((), size, COLOR, adapter)
    }
    pub fn capture(&mut self, camera: &Camera, bar: &mut Toolbar) -> Result<Vec<u8>> {
        let [w, h] = self.size;
        let image = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dense capture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR,
            usage: Tex::RENDER_ATTACHMENT | Tex::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.draw(&image, camera, bar, None, [0.; 4])?;
        let pitch = (w * 4).div_ceil(256) * 256;
        let read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dense capture readback"),
            size: u64::from(pitch * h),
            usage: Buf::MAP_READ | Buf::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            image.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            image.size(),
        );
        self.queue
            .submit([encoder.finish()])
            .ok_or_else(|| fail("capture submission failed"))?;
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        read.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.finish()?;
        rx.recv_timeout(Duration::from_secs(30))
            .map_err(fail)?
            .map_err(fail)?;
        let bytes = read.get_mapped_range(..).map_err(fail)?;
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for row in bytes.chunks_exact(pitch as usize) {
            pixels.extend_from_slice(&row[..(4 * w) as usize]);
        }
        drop(bytes);
        read.unmap();
        Ok(pixels)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dirty_writes_merge_short_gaps_and_bound_staging_count() {
        assert!(upload_ranges(&[]).is_empty());
        assert_eq!(upload_ranges(&[1, 2, 7, 300, 301]), [1..8, 300..302]);
        let sparse = (0..4096).map(|i| i * 99).collect::<Vec<_>>();
        let spans = upload_ranges(&sparse);
        assert!(spans.len() <= 1024);
        assert!(sparse
            .iter()
            .all(|i| spans.iter().any(|r| r.contains(&(*i as usize)))));
    }
}
