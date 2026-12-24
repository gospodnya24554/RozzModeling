//! Native window presentation. minifb pumps events, but never draws a CPU image.
use super::{check, Format, GpuRenderer, Prepared, Tex, COLOR};
use crate::{
    error,
    gpu_surface_command::valid_size,
    scene::{Camera, Light},
    Result,
};
use minifb::{Key, KeyRepeat, Window, WindowOptions};
use std::time::{Duration, Instant};
use wgpu::rwh::{HasWindowHandle, RawWindowHandle};

const SURFACE_LATENCY: u32 = 2;

fn choose_format(caps: &wgpu::SurfaceCapabilities) -> Option<Format> {
    [Format::Bgra8UnormSrgb, Format::Rgba8UnormSrgb]
        .into_iter()
        .find(|f| caps.formats.contains(f))
}

fn extent(window: &Window) -> [u32; 2] {
    let (w, h) = window.get_size();
    [w, h].map(|n| u32::try_from(n).unwrap_or(u32::MAX))
}

struct Blit {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    source: Option<([u32; 2], wgpu::BindGroup)>,
}

impl Blit {
    fn new(device: &wgpu::Device, format: Format) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("gpu_surface_blit.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GPU surface source"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GPU surface pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sRGB GPU surface presentation"),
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
                entry_point: Some("fs_present"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            layout,
            source: None,
        }
    }

    fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::TextureView,
        output: &wgpu::TextureView,
        extent: [u32; 2],
    ) {
        // This live renderer has one fixed-sample input allocation per size.
        // Recreate the bind group only when that allocation changes.
        if self.source.as_ref().is_none_or(|(e, _)| *e != extent) {
            self.source = Some((
                extent,
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("retained GPU surface input"),
                    layout: &self.layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(input),
                    }],
                }),
            ));
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("native window GPU-only present pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output,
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
        pass.set_bind_group(0, &self.source.as_ref().unwrap().1, &[]);
        pass.draw(0..3, 0..1);
    }
}

struct Attachment {
    surface: wgpu::Surface<'static>,
    renderer: GpuRenderer,
    config: wgpu::SurfaceConfiguration,
    platform: &'static str,
}

// SAFETY: the owner keeps the same native window and display alive until
// this attachment is dropped, and uses the surface on the owning UI thread.
unsafe fn attach(
    window: &Window,
    fixed: Option<[u32; 2]>,
    power_preference: wgpu::PowerPreference,
    operation: &'static str,
) -> Result<Attachment> {
    let handle = window
        .window_handle()
        .map_err(|e| error("gpu_surface_window", "handle", e))?;
    let platform = match handle.as_raw() {
        RawWindowHandle::Win32(_) => "win32",
        RawWindowHandle::Xlib(_) => "x11",
        _ => {
            return Err(error(
                "gpu_surface_window",
                "handle",
                "expected the existing Win32 or X11 window",
            ))
        }
    };
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    // SAFETY: minifb keeps its Win32/X11 window/display until Drop (close
    // events set a flag); both handles refer to the same live owned Window,
    // are used on this UI thread, and the surface is dropped before Window
    // on all exits, including errors below and reverse local drop order.
    let surface = unsafe {
        let target = wgpu::SurfaceTargetUnsafe::from_display_and_window(window, window)
            .map_err(|e| error("gpu_surface_window", "handle", e))?;
        instance.create_surface_unsafe(target)
    }
    .map_err(|e| error("gpu_surface_create", operation, e))?;
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        compatible_surface: Some(&surface),
        power_preference,
        ..Default::default()
    }))
    .map_err(|e| error("gpu_surface_adapter", "adapter", e))?;
    let caps = surface.get_capabilities(&adapter);
    let format = choose_format(&caps).ok_or_else(|| {
        error(
            "gpu_surface_format",
            operation,
            "native sRGB RGBA8 or BGRA8 is required",
        )
    })?;
    if !caps.present_modes.contains(&wgpu::PresentMode::Fifo)
        || !caps.usages.contains(Tex::RENDER_ATTACHMENT)
        || !adapter
            .get_texture_format_features(COLOR)
            .allowed_usages
            .contains(Tex::RENDER_ATTACHMENT | Tex::TEXTURE_BINDING)
    {
        return Err(error(
            "gpu_surface_format",
            operation,
            "FIFO and GPU sampling of the sRGB scene target are required",
        ));
    }
    let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
        wgpu::CompositeAlphaMode::Opaque
    } else {
        *caps
            .alpha_modes
            .first()
            .ok_or_else(|| error("gpu_surface_format", operation, "no surface alpha mode"))?
    };
    let actual = extent(window);
    if !valid_size(actual) || fixed.is_some_and(|requested| actual != requested) {
        return Err(error(
            "gpu_surface_extent",
            operation,
            "actual client extent does not fit the requested viewport",
        ));
    }
    let renderer = GpuRenderer::for_adapter(adapter)
        .map_err(|e| error("gpu_surface_adapter", "adapter", e))?;
    let config = wgpu::SurfaceConfiguration {
        usage: Tex::RENDER_ATTACHMENT,
        format,
        color_space: wgpu::SurfaceColorSpace::Auto,
        width: actual[0],
        height: actual[1],
        present_mode: wgpu::PresentMode::Fifo,
        desired_maximum_frame_latency: SURFACE_LATENCY,
        alpha_mode,
        view_formats: vec![],
    };
    surface.configure(&renderer.device, &config);
    check(&renderer.fault).map_err(|why| error("gpu_surface_configure", operation, why))?;
    Ok(Attachment {
        surface,
        renderer,
        config,
        platform,
    })
}

#[path = "gpu_surface_editor.rs"]
pub(crate) mod editor;

pub(crate) enum Frame {
    Presented {
        at: Instant,
        acquire: Duration,
        submit_and_present: Duration,
    },
    Closed,
    Skipped,
}

pub(crate) struct Native {
    // Drop GPU work and the borrowed native surface before minifb destroys
    // either underlying window or display. Do not expose the owner or handles.
    blit: Blit,
    renderer: GpuRenderer,
    surface: wgpu::Surface<'static>,
    window: Window,
    config: wgpu::SurfaceConfiguration,
    platform: &'static str,
    reconfigure: bool,
    skipped: u64,
    resize_count: u64,
    fixed: bool,
}

impl Native {
    pub(crate) fn new(requested: [u32; 2], fixed: bool) -> Result<Self> {
        let [w, h] = requested;
        let mut window = Window::new(
            "RozzModeling | GPU surface viewer",
            w as usize,
            h as usize,
            WindowOptions {
                resize: !fixed,
                ..Default::default()
            },
        )
        .map_err(|e| {
            error(
                "gpu_surface_window",
                "window-gpu",
                format!("{e:?}; start this command in an active Windows or X11 desktop session"),
            )
        })?;
        // Benchmark uses only native swapchain pacing, not a minifb timer cap.
        window.set_target_fps(if fixed { 0 } else { 60 });
        // A live minifb owner is moved intact into Native below the surface.
        let Attachment {
            surface,
            renderer,
            config,
            platform,
        } = unsafe {
            attach(
                &window,
                fixed.then_some(requested),
                wgpu::PowerPreference::HighPerformance,
                "window-gpu",
            )?
        };
        let blit = Blit::new(&renderer.device, config.format);
        check(&renderer.fault).map_err(|e| error("gpu_surface_configure", "window-gpu", e))?;
        Ok(Self {
            blit,
            renderer,
            surface,
            window,
            config,
            platform,
            reconfigure: false,
            skipped: 0,
            resize_count: 0,
            fixed,
        })
    }

    pub(crate) fn upload(&mut self, scene: Prepared<'_>) -> Result<()> {
        self.renderer
            .upload_prepared(scene)
            .map_err(|e| error("gpu_surface_upload", "scene", e))?;
        self.wait()
    }

    pub(crate) fn wait(&mut self) -> Result<()> {
        self.renderer
            .wait()
            .map_err(|e| error("gpu_surface_frame", "device", e))
    }

    pub(crate) fn dimensions(&self) -> [u32; 2] {
        [self.config.width, self.config.height]
    }

    pub(crate) fn label(&self) -> &'static str {
        self.platform
    }

    pub(crate) fn usage(&self) -> (u64, u64, u64) {
        (
            self.renderer.allocated_bytes(),
            self.skipped,
            self.resize_count,
        )
    }

    pub(crate) fn profile(&self) -> (&str, bool, wgpu::TextureFormat, u32) {
        (
            self.renderer.adapter_name(),
            self.renderer.is_software(),
            self.config.format,
            self.config.desired_maximum_frame_latency,
        )
    }

    pub(crate) fn frame(
        &mut self,
        camera: &mut Camera,
        home: &Camera,
        light: &Light,
    ) -> Result<Frame> {
        self.window.update();
        if !self.window.is_open() || self.window.is_key_down(Key::Escape) {
            return Ok(Frame::Closed);
        }
        if !self.fixed {
            if self.window.is_key_pressed(Key::Home, KeyRepeat::No) {
                *camera = *home;
            }
            let direction = i32::from(self.window.is_key_down(Key::Right))
                - i32::from(self.window.is_key_down(Key::Left));
            if direction != 0 {
                let turn = glam::Quat::from_rotation_y(direction as f32 * 0.022);
                camera.eye = camera.target + turn * (camera.eye - camera.target);
            }
        }
        let size = extent(&self.window);
        if size.contains(&0) {
            self.skipped += 1;
            return Ok(Frame::Skipped);
        }
        if !valid_size(size) || (self.fixed && size != self.dimensions()) {
            return Err(error(
                "gpu_surface_extent",
                "frame",
                "native client size changed or exceeds the supported viewport",
            ));
        }
        if size != self.dimensions() || self.reconfigure {
            self.wait()?;
            self.blit.source = None;
            self.config.width = size[0];
            self.config.height = size[1];
            self.surface.configure(&self.renderer.device, &self.config);
            check(&self.renderer.fault).map_err(|e| error("gpu_surface_configure", "frame", e))?;
            self.resize_count += 1;
            self.reconfigure = false;
        }
        self.draw(camera, light)
    }

    fn draw(&mut self, camera: &Camera, light: &Light) -> Result<Frame> {
        use wgpu::CurrentSurfaceTexture::*;
        let extent = self.dimensions();
        let start = Instant::now();
        let surface_frame = match self.surface.get_current_texture() {
            Success(image) => image,
            Suboptimal(image) => {
                drop(image);
                self.reconfigure = true;
                self.skipped += 1;
                return Ok(Frame::Skipped);
            }
            Timeout | Occluded => {
                self.skipped += 1;
                return Ok(Frame::Skipped);
            }
            Outdated => {
                self.reconfigure = true;
                self.skipped += 1;
                return Ok(Frame::Skipped);
            }
            Lost => {
                return Err(error(
                    "gpu_surface_lost",
                    "frame",
                    "native surface was lost; reopen the window",
                ))
            }
            Validation => {
                let why = check(&self.renderer.fault)
                    .err()
                    .unwrap_or_else(|| "surface frame acquisition failed validation".into());
                return Err(error("gpu_surface_frame", "frame", why));
            }
        };
        let acquired = Instant::now();
        if [
            surface_frame.texture.width(),
            surface_frame.texture.height(),
        ] != extent
        {
            self.reconfigure = true;
            self.skipped += 1;
            return Ok(Frame::Skipped);
        }
        let output = surface_frame.texture.create_view(&Default::default());
        let blit = &mut self.blit;
        self.renderer
            .submit(
                camera,
                light,
                extent[0],
                extent[1],
                false,
                Some(&mut |device, encoder, input| {
                    blit.encode(device, encoder, input, &output, extent)
                }),
            )
            .map_err(|e| error("gpu_surface_frame", "frame", e))?;
        drop(output);
        self.renderer.queue.present(surface_frame);
        check(&self.renderer.fault).map_err(|e| error("gpu_surface_frame", "frame", e))?;
        let at = Instant::now();
        Ok(Frame::Presented {
            at,
            acquire: acquired - start,
            submit_and_present: at - acquired,
        })
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // Interrupted measurements and window/surface errors also take this
        // path. Drain the queue while the surface and its owner are still live.
        let _ = self.renderer.wait();
    }
}

#[cfg(test)]
#[path = "gpu_surface_tests.rs"]
mod tests;
