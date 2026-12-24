//! Main editor surface. The viewport stays on the GPU; the existing editor
//! compositor supplies opaque sRGB chrome and transparent viewport pixels.
use super::{attach, check, valid_size, Attachment, Format, GpuRenderer, Tex};
use crate::scene::{Camera, Generated, Scene};
use minifb::Window;
use wgpu::{BufferUsages, SurfaceConfiguration};

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Plan {
    canvas: [u32; 2],
    rect: [u32; 4],
    source: [u32; 2],
}

impl Plan {
    pub(crate) fn new(
        (w, h): (u32, u32),
        (x, y, vw, vh): (usize, usize, usize, usize),
        (sw, sh): (u32, u32),
    ) -> Option<Self> {
        let rect = [
            u32::try_from(x).ok()?,
            u32::try_from(y).ok()?,
            u32::try_from(vw).ok()?,
            u32::try_from(vh).ok()?,
        ];
        let canvas = [w, h];
        let source = [sw, sh];
        (valid_size(canvas)
            && valid_size(source)
            && rect[2] > 0
            && rect[3] > 0
            && rect[0].checked_add(rect[2])? <= w
            && rect[1].checked_add(rect[3])? <= h)
            .then_some(Self {
                canvas,
                rect,
                source,
            })
    }
}

struct Composite {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    chrome: Option<wgpu::Texture>,
    bound: Option<([u32; 2], wgpu::BindGroup)>,
    rect: Option<[u32; 4]>,
}

impl Composite {
    fn new(device: &wgpu::Device, format: Format) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("gpu_surface_editor.wgsl"));
        let image = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("editor viewport and chrome"),
            entries: &[
                image(0),
                image(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("editor viewport rectangle"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("editor compositor pipeline"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("GPU viewport with CPU editor chrome"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_present"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_editor"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            layout,
            uniform,
            chrome: None,
            bound: None,
            rect: None,
        }
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, plan: Plan, pixels: &[u32]) {
        let [w, h] = plan.canvas;
        if self
            .chrome
            .as_ref()
            .is_none_or(|t| [t.width(), t.height()] != plan.canvas)
        {
            self.bound = None;
            self.chrome = Some(device.create_texture(&wgpu::TextureDescriptor {
                label: Some("CPU editor chrome words"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: Format::Rgba8UnormSrgb,
                usage: Tex::COPY_DST | Tex::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            }));
        }
        let upload = self
            .chrome
            .as_ref()
            .expect("chrome has the admitted canvas extent");
        // Main editor surface is explicitly little endian; the shader
        // swizzles native BGR bytes. Queue writes do not need 256-byte pitch.
        queue.write_texture(
            upload.as_image_copy(),
            bytemuck::cast_slice(pixels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: None,
            },
            upload.size(),
        );
        if self.rect != Some(plan.rect) {
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&plan.rect));
            self.rect = Some(plan.rect);
        }
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        source: &wgpu::TextureView,
        out: &wgpu::TextureView,
        size: [u32; 2],
    ) {
        if self
            .bound
            .as_ref()
            .is_none_or(|(current, _)| *current != size)
        {
            let chrome = self
                .chrome
                .as_ref()
                .expect("CPU chrome uploaded")
                .create_view(&Default::default());
            self.bound = Some((
                size,
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("retained editor input textures"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(source),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&chrome),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.uniform.as_entire_binding(),
                        },
                    ],
                }),
            ));
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("main editor surface composition"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: out,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bound.as_ref().expect("bound source").1, &[]);
        pass.draw(0..3, 0..1);
    }
}

pub(crate) enum Present {
    Submitted,
    Deferred,
    Occluded,
}

pub(crate) struct EditorSurface {
    composer: Composite,
    renderer: GpuRenderer,
    surface: wgpu::Surface<'static>,
    config: SurfaceConfiguration,
    resident: Option<(u64, u64)>,
    raster: Option<([u32; 2], Camera)>,
    retry: u8,
}

impl EditorSurface {
    /// The caller must drop this renderer before replacing/destroying the
    /// borrowed native Window, and use it only on the owning UI thread.
    pub(crate) unsafe fn new(window: &Window) -> Result<Self> {
        if !cfg!(target_endian = "little") {
            return Err("unsupported editor chrome word order".into());
        }
        // SAFETY: the desktop owner drops this before destroying/replacing
        // the minifb Window, just like the dedicated viewer.
        let Attachment {
            surface,
            renderer,
            config,
            ..
        } = unsafe { attach(window, None, wgpu::PowerPreference::LowPower, "window") }
            .map_err(|why| why.to_string())?;
        let composer = Composite::new(&renderer.device, config.format);
        check(&renderer.fault)?;
        Ok(Self {
            composer,
            renderer,
            surface,
            config,
            resident: None,
            raster: None,
            retry: 0,
        })
    }

    pub(crate) fn label(&self) -> &'static str {
        if self.renderer.is_software() {
            "GPU Surface (software adapter)"
        } else {
            "GPU Surface"
        }
    }

    pub(crate) fn draw(
        &mut self,
        plan: Plan,
        (world, scene, owners): (&Generated, &Scene, &[(usize, usize)]),
        camera: &Camera,
        (revision, posed): ((u64, u64), bool),
        redraw: bool,
        chrome: &[u32],
    ) -> Result<Present> {
        use wgpu::CurrentSurfaceTexture::*;
        let [w, h] = plan.canvas;
        if chrome.len() != (w * h) as usize {
            return Err("editor composition extent mismatch".into());
        }
        check(&self.renderer.fault)?;
        if [self.config.width, self.config.height] != plan.canvas || self.retry != 0 {
            self.renderer.wait()?;
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.renderer.device, &self.config);
            check(&self.renderer.fault)?;
        }
        let current = match self.surface.get_current_texture() {
            Success(image) | Suboptimal(image) => image,
            Occluded => {
                self.retry = 0;
                return Ok(Present::Occluded);
            }
            Timeout | Outdated if self.retry == 0 => {
                self.retry = 1;
                return Ok(Present::Deferred);
            }
            Timeout | Outdated | Lost | Validation => {
                return Err("editor surface acquisition failed".into())
            }
        };
        if [current.texture.width(), current.texture.height()] != plan.canvas {
            if self.retry != 0 {
                return Err("editor surface extent did not stabilize".into());
            }
            self.retry = 1;
            return Ok(Present::Deferred);
        }
        let dirty = posed || self.resident != Some(revision);
        if dirty {
            // Solve live Lumen-lite 32³ 3D GI + Surface Cache Reflections on scene load/edit
            // (skipped during live joint posing so interactive scrubbing stays at 60 FPS).
            if !posed && self.resident != Some(revision) {
                let _ = self.renderer.solve_and_upload_gi(world, 32, 12);
            }
            self.renderer
                .upload_prepared(crate::gpu::Prepared::authored(world, scene, |row| {
                    owners.iter().find_map(|&(r, m)| (r == row).then_some(m))
                })?)?;
            self.resident = Some(revision);
        }
        self.composer
            .upload(&self.renderer.device, &self.renderer.queue, plan, chrome);
        let output = current.texture.create_view(&Default::default());
        let composer = &mut self.composer;
        let mut composite =
            |device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, input: &wgpu::TextureView| {
                composer.encode(device, enc, input, &output, plan.source);
            };
        let raster = (plan.source, *camera);
        if redraw || dirty || self.raster != Some(raster) {
            self.renderer.submit(
                camera,
                &world.light,
                plan.source[0],
                plan.source[1],
                false,
                Some(&mut composite),
            )?;
            self.raster = Some(raster);
        } else {
            self.renderer
                .present_retained(plan.source, &mut composite)?;
        }
        drop(output);
        self.renderer.queue.present(current);
        check(&self.renderer.fault)?;
        self.retry = 0;
        Ok(Present::Submitted)
    }
}

impl Drop for EditorSurface {
    fn drop(&mut self) {
        // Finish queued access while its native owner is still live, before
        // the first CPU paint, or before destroying/replacing the window.
        let _ = self.renderer.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn editor_surface_bounds_include_both_native_canvas_and_scaled_viewport() {
        let p = Plan::new((1280, 760), (277, 58, 1003, 670), (722, 482)).unwrap();
        assert_eq!(p.rect, [277, 58, 1003, 670]);
        assert!(Plan::new((1280, 760), (277, 58, 1004, 670), (722, 482)).is_none());
        assert!(Plan::new((1280, 760), (277, 58, 1003, 0), (722, 482)).is_none());
        assert!(Plan::new((1280, 760), (277, 58, 1003, 670), (0, 482)).is_none());
        assert!(Plan::new((4096, 2160), (277, 58, 1003, 670), (722, 482)).is_none());
    }
}
