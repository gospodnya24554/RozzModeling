//! An opt-in raster-work bound for MCP previews. The ordinary renderer does
//! not count fragments or run this pass. Counting uses its real projections,
//! clipping and span boundaries, but does not sample, shade or update a frame.

use super::{
    axes, clip, reserve, validate, Camera, ClipVertex, Generated, Projected, RenderError, Renderer,
    ShadowMap, Triangle, View, SHADOW_SIZE,
};
use glam::{DVec2, Vec2, Vec3};

#[derive(Debug)]
pub(crate) enum DraftWorkError {
    CameraBudget,
    ShadowBudget,
    Render(RenderError),
}

struct Work(usize);

impl Work {
    fn charge(&mut self, n: usize) -> bool {
        let Some(next) = self.0.checked_sub(n) else {
            return false;
        };
        self.0 = next;
        true
    }

    fn charge_triangle(&mut self, points: [Vec3; 3], width: usize, height: usize) -> bool {
        let Some(tri) = Triangle::new(points) else {
            return true;
        };
        // Rows with no interior pixels still cost a scan conversion step.
        let start = points
            .iter()
            .map(|p| p.y.ceil() as usize)
            .min()
            .unwrap_or(0)
            .min(height);
        let end = points
            .iter()
            .map(|p| p.y.ceil() as usize)
            .max()
            .unwrap_or(0)
            .min(height);
        if !self.charge(end - start) {
            return false;
        }
        let mut pixels = 0;
        tri.spans(width, 0..height, |span, _, _| pixels += span.len());
        self.charge(pixels)
    }
}

impl Renderer {
    pub(crate) fn check_draft_work(
        &mut self,
        world: &Generated,
        cameras: &[Camera; 2],
        size: [usize; 2],
        allow_paint: bool,
    ) -> Result<(), DraftWorkError> {
        // Painted callers have already validated the committed OPAQUE owner's
        // binding and the small scene. Both paths count the same raster work.
        self.check_small_preview_work(world, cameras, size, allow_paint)
    }

    pub(crate) fn check_pick_work(
        &mut self,
        world: &Generated,
        camera: &Camera,
        size: [usize; 2],
    ) -> Result<(), DraftWorkError> {
        self.check_small_preview_work(world, &[*camera], size, false)
    }

    pub(crate) fn check_painted_pick_work(
        &mut self,
        world: &Generated,
        camera: &Camera,
        size: [usize; 2],
    ) -> Result<(), DraftWorkError> {
        // Caller already validated all bindings as OPAQUE nearest/repeat base color.
        // The cold-shadow/camera visits are the same conservative bound as scalar.
        self.check_small_preview_work(world, &[*camera], size, true)
    }

    fn check_small_preview_work<const N: usize>(
        &mut self,
        world: &Generated,
        cameras: &[Camera; N],
        size: [usize; 2],
        allow_paint: bool,
    ) -> Result<(), DraftWorkError> {
        let counts = validate(world).map_err(DraftWorkError::Render)?;
        if world.textured() && !allow_paint {
            return Err(DraftWorkError::Render(RenderError::Geometry));
        }
        let radiance = world.light.color * world.light.intensity;
        let sun = world
            .light
            .direction
            .try_normalize()
            .ok_or(DraftWorkError::Render(RenderError::Light))?;
        let first = cameras
            .first()
            .ok_or(DraftWorkError::Render(RenderError::Dimensions))?;
        let mut views = [View::new(first, size).map_err(DraftWorkError::Render)?; N];
        for (view, camera) in views.iter_mut().zip(cameras).skip(1) {
            *view = View::new(camera, size).map_err(DraftWorkError::Render)?;
        }
        reserve(&mut self.scratch, counts.vertices).map_err(DraftWorkError::Render)?;

        // Always bound a cold shadow, even if a matching cache could be reused.
        if counts.vertices != 0
            && radiance.max_element() > 0.
            && !shadow_work(world, sun, &mut self.scratch, Work(24 * 1024 * 1024))
        {
            return Err(DraftWorkError::ShadowBudget);
        }
        if !camera_work(world, views, &mut self.scratch, Work(4 * 1024 * 1024)) {
            return Err(DraftWorkError::CameraBudget);
        }
        Ok(())
    }
}

fn shadow_work(world: &Generated, sun: Vec3, scratch: &mut Vec<Projected>, mut work: Work) -> bool {
    // This uses the same anchor, right/up basis, inset and float operation
    // order as ShadowMap::prepare, with no bitmap or cached geometry.
    let anchor = world
        .meshes
        .iter()
        .find_map(|mesh| mesh.vertices.first())
        .map_or(Vec3::ZERO, |v| v.position);
    let (right, up) = axes(sun);
    let mut map = ShadowMap {
        anchor,
        right,
        up,
        sun,
        ..ShadowMap::default()
    };
    let mut lo = Vec2::splat(f32::INFINITY);
    let mut hi = Vec2::splat(f32::NEG_INFINITY);
    for vertex in world.meshes.iter().flat_map(|m| m.vertices.iter()) {
        let p = map.uv(vertex.position - anchor);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    map.origin = lo;
    map.scale = ((hi - lo).max(Vec2::splat(1e-4)) / (SHADOW_SIZE - 3) as f32).recip();
    for mesh in &world.meshes {
        scratch.clear();
        scratch.extend(mesh.vertices.iter().map(|v| Projected {
            point: map.project(v.position - anchor),
            outside: 0,
            row: 0,
        }));
        for tri in mesh.indices.as_chunks::<3>().0 {
            if !work.charge_triangle(
                tri.map(|i| scratch[i as usize].point),
                SHADOW_SIZE,
                SHADOW_SIZE,
            ) {
                return false;
            }
        }
    }
    true
}

fn camera_work<const N: usize>(
    world: &Generated,
    views: [View; N],
    scratch: &mut Vec<Projected>,
    mut work: Work,
) -> bool {
    // Share the cap across both views, not one allowance for each.
    for view in views {
        let [width, height] = view.dims;
        for mesh in &world.meshes {
            scratch.clear();
            scratch.extend(mesh.vertices.iter().map(|v| view.project(v.position)));
            for tri in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| scratch[i as usize]);
                if a.outside & b.outside & c.outside != 0 {
                    continue;
                }
                let mask = a.outside | b.outside | c.outside;
                // Some camera triangles are culled by row before clipping.
                // Counting their spans too is conservative.
                if mask == 0 {
                    if !work.charge_triangle([a, b, c].map(|p| view.screen(p.point)), width, height)
                    {
                        return false;
                    }
                    continue;
                }
                let points = [a, b, c].map(|p| ClipVertex {
                    point: p.point,
                    uv: DVec2::ZERO,
                    normal: Vec3::ZERO,
                });
                let mut ok = true;
                clip(points, mask, |face| {
                    if ok {
                        ok =
                            work.charge_triangle(face.map(|v| view.screen(v.point)), width, height);
                    }
                });
                if !ok {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_charges_scan_rows_and_pixels_even_before_depth_rejection() {
        // Four half-open rows have 4+3+2+1 visits. Walking those rows also
        // costs four units, independent of any eventual visible pixel.
        let tri = [
            Vec3::new(0., 0., 1.),
            Vec3::new(4., 0., 1.),
            Vec3::new(0., 4., 1.),
        ];
        let mut enough = Work(14);
        assert!(enough.charge_triangle(tri, 4, 4));
        assert!(!enough.charge_triangle(tri, 4, 4));
        assert!(!Work(13).charge_triangle(tri, 4, 4));
    }
}
