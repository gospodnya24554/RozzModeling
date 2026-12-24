//! One existing offscreen capture-quality frame; bounded staging only.
use super::{check, validate_frame_size, Camera, Capture, GpuRenderer, Light, Result};

const STAGING_BUDGET: u32 = 1 << 20;

struct Plan {
    height: u32,
    pitch: u32,
    rows: u32,
}

impl Plan {
    fn new([width, height]: [u32; 2]) -> Result<Self> {
        validate_frame_size([width, height])?;
        let pitch = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let rows = height.min(STAGING_BUDGET / pitch);
        Ok(Self {
            height,
            pitch,
            rows,
        })
    }

    fn bytes(&self) -> u64 {
        u64::from(self.pitch) * u64::from(self.rows)
    }

    fn strips(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..self.height)
            .step_by(self.rows as usize)
            .map(|y| (y, (self.height - y).min(self.rows)))
    }
}

#[derive(Debug)]
pub(crate) struct StripReadback {
    pub(crate) pitch: u32,
    pub(crate) rows: u32,
    pub(crate) count: u32,
    pub(crate) bytes: u64,
    pub(crate) full_bytes: u64,
}

impl GpuRenderer {
    /// Borrow top-to-bottom padded strips synchronously from one sRGB RGBA8
    /// image. The inner result stops on consumer failure after unmapping.
    pub(crate) fn with_rgba_strips<E>(
        &mut self,
        camera: &Camera,
        light: &Light,
        extent: [u32; 2],
        mut consume: impl FnMut(&[u8], usize) -> std::result::Result<(), E>,
    ) -> Result<std::result::Result<StripReadback, E>> {
        let plan = Plan::new(extent)?;
        self.submit_frame(camera, light, extent, Capture::Strips, None)?;
        let bytes = plan.bytes();
        // An existing renderer may have used full capture at this size.
        // Drain before dropping its differently-sized staging allocation.
        if self
            .targets
            .as_ref()
            .and_then(|t| t.readback.as_ref())
            .is_some_and(|old| old.size() != bytes)
        {
            self.wait()?;
        }
        let targets = self.targets.as_mut().unwrap();
        targets.ensure_readback(&self.device, bytes);
        let buffer = targets.readback.as_ref().unwrap().clone();
        check(&self.fault)?;
        for (y, rows) in plan.strips() {
            self.throttle()?;
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let image = &self.targets.as_ref().unwrap().image;
            let source = wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d { x: 0, y, z: 0 },
                ..image.as_image_copy()
            };
            encoder.copy_texture_to_buffer(
                source,
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(plan.pitch),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width: extent[0],
                    height: rows,
                    depth_or_array_layers: 1,
                },
            );
            let submission = self.queue.submit([encoder.finish()]);
            check(&self.fault)?;
            self.pending
                .push_back(submission.ok_or("GPU strip copy submission failed")?);
            // Queue order makes the single resolved draw visible to all copies.
            // Map exactly this strip, including row padding but excluding any
            // stale rows from a previous strip. The mapped view drops before
            // unmap, even on consumer failure, and both before the next copy.
            let prefix = u64::from(plan.pitch) * u64::from(rows);
            if let Err(why) = self.with_readback_range(buffer.clone(), prefix, |mapped| {
                consume(mapped, plan.pitch as usize)
            })? {
                return Ok(Err(why));
            }
        }
        Ok(Ok(StripReadback {
            pitch: plan.pitch,
            rows: plan.rows,
            count: plan.height.div_ceil(plan.rows),
            bytes: buffer.size(),
            full_bytes: u64::from(plan.pitch) * u64::from(plan.height),
        }))
    }
}

#[cfg(test)]
#[path = "gpu_strip_readback_tests.rs"]
mod tests;
