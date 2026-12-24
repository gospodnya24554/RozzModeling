//! Read-only probes of one pixel in the projected geometry and depth of the
//! last committed CPU frame. The camera render itself has no new buffers.
use super::{
    clip, ClipAttributes, Renderer, Triangle, View, MAX_MESHES, MAX_PIXELS, MAX_SIDE, MAX_TRIANGLES,
};
use crate::scene::{Camera, Generated};
use glam::{DVec2, Vec2, Vec3};

#[path = "render_pick_plane.rs"]
mod plane;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PickError {
    StaleFrame,
    AlphaCutout,
    UnstablePoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PaintedPickError {
    Raster(PickError),
    Ambiguous,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PixelTriangle {
    pub mesh_index: usize,
    pub triangle_index: usize,
    pub barycentric: [f64; 3],
    /// Original UV interpolation, matching the raster's own clipped UV/z
    /// plane. Never derive a texel from rounded/clamped display barycentrics.
    pub uv0: Option<DVec2>,
}

#[derive(Clone, Copy)]
struct PickVertex {
    point: Vec3,
    original: DVec2,
    uv: DVec2,
}

impl ClipAttributes for PickVertex {
    fn point(self) -> Vec3 {
        self.point
    }
    fn interpolate(self, outside: Self, t: f32) -> Self {
        Self {
            point: self.point.lerp(outside.point, t),
            original: self.original.lerp(outside.original, f64::from(t)),
            uv: self.uv.lerp(outside.uv, f64::from(t)),
        }
    }
}

pub(crate) fn opaque_pick_scope(scene: &Generated) -> Result<(), PickError> {
    if scene
        .meshes
        .iter()
        .any(|m| m.paint.as_ref().is_some_and(|p| p.alpha_cutoff.is_some()))
    {
        Err(PickError::AlphaCutout)
    } else {
        Ok(())
    }
}

struct Fragment<'a> {
    mesh: usize,
    face: usize,
    ids: [u32; 3],
    verts: [PickVertex; 3],
    screen: [Vec3; 3],
    triangle: &'a Triangle,
    offset: Vec2,
    x: f32,
    z: f32,
}
impl Fragment<'_> {
    fn attribute(&self, attr: impl Fn(PickVertex) -> DVec2) -> DVec2 {
        self.triangle
            .uv_plane([0, 1, 2].map(|i| attr(self.verts[i]) * f64::from(self.screen[i].z)))
            .span(self.offset)
            .at(self.x)
            / f64::from(self.z)
    }
}

impl Renderer {
    pub(crate) fn probe_triangle(
        &self,
        scene: &Generated,
        camera: &Camera,
        dims: (u32, u32),
        pixel: (usize, usize),
    ) -> Result<Option<PixelTriangle>, PickError> {
        self.first_triangle::<false>(scene, camera, dims, pixel)
            .map(|p| p.map(|(hit, _, _)| hit))
    }

    pub(crate) fn probe_painted_triangle(
        &self,
        scene: &Generated,
        camera: &Camera,
        dims: (u32, u32),
        pixel: (usize, usize),
    ) -> Result<Option<PixelTriangle>, PaintedPickError> {
        let Some((hit, displayed, view)) = self
            .first_triangle::<true>(scene, camera, dims, pixel)
            .map_err(PaintedPickError::Raster)?
        else {
            return Ok(None);
        };
        let mesh = &scene.meshes[hit.mesh_index];
        let ids = mesh.indices.as_chunks::<3>().0[hit.triangle_index];
        let front = ids.map(|i| mesh.vertices[i as usize].position);
        let mut ambiguous = false;
        // Revisit covering fragments at this pixel only, against the *final*
        // winner. Hidden equal-depth fragments must not veto an actual front.
        self.visit_pixel::<false>(scene, view, pixel, |f| {
            if ambiguous || (f.mesh == hit.mesh_index && f.face == hit.triangle_index) {
                return;
            }
            if f.z.to_bits() == displayed.to_bits() {
                ambiguous = true;
                return;
            }
            // Cyclic order/clipped fan or differently triangulated coincident
            // polygons can have different raster depth words. Never use an
            // epsilon on raster depth: a real one-ULP separation is ordered.
            let other = &scene.meshes[f.mesh];
            ambiguous = f
                .ids
                .iter()
                .all(|i| plane::contains(front, other.vertices[*i as usize].position));
        })
        .map_err(PaintedPickError::Raster)?;
        if ambiguous {
            Err(PaintedPickError::Ambiguous)
        } else {
            Ok(Some(hit))
        }
    }

    fn first_triangle<const PAINT: bool>(
        &self,
        scene: &Generated,
        camera: &Camera,
        dims: (u32, u32),
        pixel: (usize, usize),
    ) -> Result<Option<(PixelTriangle, f32, View)>, PickError> {
        let (w, h) = dims;
        if !(1..=MAX_SIDE).contains(&w)
            || !(1..=MAX_SIDE).contains(&h)
            || w * h > MAX_PIXELS
            || pixel.0 >= w as usize
            || pixel.1 >= h as usize
            || self.color.len() != (w * h) as usize
            || scene.meshes.len() > MAX_MESHES
        {
            return Err(PickError::StaleFrame);
        }
        opaque_pick_scope(scene)?;
        if scene.meshes.is_empty() && self.depth.is_empty() && self.scratch.is_empty() {
            return Ok(None);
        }
        if self.depth.len() != self.color.len() {
            return Err(PickError::StaleFrame);
        }
        let displayed = self.depth[pixel.1 * w as usize + pixel.0];
        if displayed == 0. {
            return Ok(None);
        }
        let view =
            View::new(camera, [w as usize, h as usize]).map_err(|_| PickError::StaleFrame)?;
        let mut best = 0f32;
        let mut winner = None;
        self.visit_pixel::<PAINT>(scene, view, pixel, |f| {
            if f.z <= best {
                return;
            }
            best = f.z;
            let weights = f.attribute(|v| v.original);
            let uv0 =
                (PAINT && scene.meshes[f.mesh].paint.is_some()).then(|| f.attribute(|v| v.uv));
            winner = Some((f.mesh, f.face, weights, uv0));
        })?;
        if best.to_bits() != displayed.to_bits() {
            return Err(PickError::StaleFrame);
        }
        let (mesh_index, triangle_index, uv, uv0) = winner.ok_or(PickError::StaleFrame)?;
        let weights = [1. - uv.x - uv.y, uv.x, uv.y];
        if weights.iter().any(|w| !(-2e-5..=1.00002).contains(w))
            || uv0.is_some_and(|uv| !uv.is_finite())
        {
            return Err(PickError::UnstablePoint);
        }
        let weights = weights.map(|w| w.max(0.));
        let total = weights.iter().sum::<f64>();
        Ok(Some((
            PixelTriangle {
                mesh_index,
                triangle_index,
                barycentric: weights.map(|w| w / total),
                uv0,
            },
            displayed,
            view,
        )))
    }

    fn visit_pixel<const PAINT: bool>(
        &self,
        scene: &Generated,
        view: View,
        pixel: (usize, usize),
        mut visit: impl FnMut(Fragment<'_>),
    ) -> Result<(), PickError> {
        let mut scratch = self.scratch.as_slice();
        let mut count = 0;
        for (mesh_index, mesh) in scene.meshes.iter().enumerate() {
            let len = mesh.indices.len() / 3;
            if len > MAX_TRIANGLES - count
                || !mesh.indices.len().is_multiple_of(3)
                || (PAINT && mesh.paint.is_some() && mesh.uv.len() != mesh.vertices.len())
            {
                return Err(PickError::StaleFrame);
            }
            count += len;
            let (points, next) = scratch
                .split_at_checked(mesh.vertices.len())
                .ok_or(PickError::StaleFrame)?;
            scratch = next;
            for (face_index, &ids) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
                let [Some(a), Some(b), Some(c)] = ids.map(|i| points.get(i as usize).copied())
                else {
                    return Err(PickError::StaleFrame);
                };
                if a.outside & b.outside & c.outside != 0 {
                    continue;
                }
                let mask = a.outside | b.outside | c.outside;
                if mask & 1 == 0 {
                    let min = a.row.min(b.row).min(c.row) as usize;
                    let max = a.row.max(b.row).max(c.row) as usize;
                    if !(min..max).contains(&pixel.1) {
                        continue;
                    }
                }
                let verts = [0, 1, 2].map(|i| PickVertex {
                    point: [a, b, c][i].point,
                    original: [DVec2::ZERO, DVec2::X, DVec2::Y][i],
                    uv: if PAINT && mesh.paint.is_some() {
                        mesh.uv[ids[i] as usize].as_dvec2()
                    } else {
                        DVec2::ZERO
                    },
                });
                let mut sample = |verts: [PickVertex; 3]| {
                    let screen = verts.map(|v| view.screen(v.point));
                    let Some(tri) = Triangle::new(screen) else {
                        return;
                    };
                    tri.spans(view.dims[0], pixel.1..pixel.1 + 1, |range, offset, z| {
                        if range.contains(&pixel.0) {
                            let x = (pixel.0 - range.start) as f32;
                            visit(Fragment {
                                mesh: mesh_index,
                                face: face_index,
                                ids,
                                verts,
                                screen,
                                triangle: &tri,
                                offset,
                                x,
                                z: z + tri.dz.x * x,
                            });
                        }
                    });
                };
                if mask == 0 {
                    sample(verts);
                } else {
                    clip(verts, mask, sample);
                }
            }
        }
        if !scratch.is_empty() {
            return Err(PickError::StaleFrame);
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        scene::{Material, Mesh, Scene, Vertex},
        texture::{make_test_image, Paint},
    };
    use glam::Vec2;

    fn clipping_scene() -> (Camera, Generated) {
        let camera = Camera {
            eye: Vec3::ZERO,
            target: Vec3::Z,
            fov_y_deg: 60.,
        };
        let mut light = Scene::demo().light;
        light.intensity = 0.;
        let mesh = Mesh {
            double_sided: false,
            vertex_rgb: None,
            paint: None,
            normal_paint: None,
            metallic_roughness: None,
            uv: vec![],
            vertices: [
                Vec3::new(-0.02, -0.02, 0.01),
                Vec3::new(0.03, -0.01, 0.06),
                Vec3::new(0., 0.04, 0.06),
            ]
            .map(|position| Vertex {
                position,
                normal: -Vec3::Z,
            })
            .to_vec(),
            indices: vec![0, 1, 2],
            material: Material {
                base_color: Vec3::splat(0.5),
                roughness: 0.7,
                metallic: 0.,
            },
        };
        (
            camera,
            Generated {
                meshes: vec![mesh],
                camera,
                light,
            },
        )
    }

    #[test]
    fn painted_ambiguity_follows_actual_visible_plane_not_a_depth_epsilon() {
        let (camera, mut scene) = clipping_scene();
        let dims = (101, 85);
        let sample = (50, 42);
        let mut r = Renderer::new();
        let original = scene.meshes[0].clone();
        let mut cyclic = original.clone();
        cyclic.indices = vec![1, 2, 0];
        let words = |r: &mut Renderer, mesh: &crate::scene::Mesh| {
            let single = Generated {
                camera,
                light: scene.light,
                meshes: vec![mesh.clone()],
            };
            r.render(&single, &camera, dims.0, dims.1).unwrap();
            r.depth.iter().map(|d| d.to_bits()).collect::<Vec<_>>()
        };
        let a = words(&mut r, &original);
        let b = words(&mut r, &cyclic);
        let witness = a
            .iter()
            .zip(&b)
            .enumerate()
            .find(|(_, (&a, &b))| a != 0 && b != 0 && a.abs_diff(b) == 1)
            .map(|(i, _)| (i % dims.0 as usize, i / dims.0 as usize))
            .expect("the identical clipped surface has an actual one-ULP raster difference");
        scene.meshes.push(cyclic);
        r.render(&scene, &camera, dims.0, dims.1).unwrap();
        assert_eq!(
            r.probe_painted_triangle(&scene, &camera, dims, witness),
            Err(PaintedPickError::Ambiguous)
        );

        let mut back = original.clone();
        for v in &mut back.vertices {
            v.position.x *= 100.;
            v.position.y *= 100.;
            v.position.z = 4.;
        }
        let mut front = back.clone();
        for v in &mut front.vertices {
            v.position.z = 4f32.next_down();
        }
        let back_z = words(&mut r, &back)[sample.1 * dims.0 as usize + sample.0];
        let front_z = words(&mut r, &front)[sample.1 * dims.0 as usize + sample.0];
        assert_eq!(
            front_z,
            back_z + 1,
            "actual reciprocal depth words are adjacent"
        );
        // The two coincident occluded backs cannot veto the real closer owner,
        // whether it is submitted first or last at this exact one-ULP depth.
        for (meshes, owner) in [
            (vec![front.clone(), back.clone(), back.clone()], 0),
            (vec![back.clone(), back, front], 2),
        ] {
            scene.meshes = meshes;
            r.render(&scene, &camera, dims.0, dims.1).unwrap();
            assert_eq!(
                r.probe_painted_triangle(&scene, &camera, dims, sample)
                    .unwrap()
                    .unwrap()
                    .mesh_index,
                owner
            );
        }
    }

    #[test]
    fn sampled_clipped_triangle_carries_original_projective_weights() {
        let (camera, mut scene) = clipping_scene();
        let mut renderer = Renderer::new();
        let dims = (101, 85);
        let center = (50, 42);
        renderer.render(&scene, &camera, dims.0, dims.1).unwrap();
        let found = renderer
            .probe_triangle(&scene, &camera, dims, center)
            .unwrap()
            .unwrap();
        assert_eq!((found.mesh_index, found.triangle_index), (0, 0));
        // Screen center is X=Y=0 in the original triangle. Solving its
        // original X/Y equations gives (3, 2, 2) / 7, not a clipped fan's
        // barycentrics and not the screen-affine barycentrics.
        let expect = [3. / 7., 2. / 7., 2. / 7.];
        for (a, b) in found.barycentric.into_iter().zip(expect) {
            assert!((a - b).abs() < 2e-5, "{a} != {b}");
        }
        assert_eq!(
            renderer.probe_triangle(&scene, &camera, dims, (0, 0)),
            Ok(None)
        );
        assert_eq!(
            renderer.probe_triangle(&scene, &camera, (101, 84), center),
            Err(PickError::StaleFrame)
        );

        let mut occluder = scene.meshes[0].clone();
        occluder.material.base_color = Vec3::Y;
        scene.meshes.insert(0, occluder);
        renderer.render(&scene, &camera, dims.0, dims.1).unwrap();
        assert_eq!(
            renderer.probe_triangle(&scene, &camera, dims, center),
            Ok(Some(found)),
            "coincident opaque faces keep first submitted depth"
        );
        // An opaque surface at constant closer Z overrides even when drawn
        // later. A flat coplanar-material shortcut would pick the wrong mesh.
        for vertex in &mut scene.meshes[1].vertices {
            vertex.position.z = 0.026;
        }
        renderer.render(&scene, &camera, dims.0, dims.1).unwrap();
        assert_eq!(
            renderer
                .probe_triangle(&scene, &camera, dims, center)
                .unwrap()
                .unwrap()
                .mesh_index,
            1
        );
    }

    #[test]
    fn alpha_cutout_refuses_even_when_the_raster_has_an_opaque_winner() {
        let (camera, mut scene) = clipping_scene();
        let mut mask = scene.meshes[0].clone();
        for vertex in &mut mask.vertices {
            vertex.position.z = 0.026;
        }
        mask.paint = Some(Paint {
            filter: crate::texture::BaseColorFilter::Nearest,
            image: make_test_image(1, 1, 4, &[255, 0, 0, 0]),
            alpha_factor: 1.,
            alpha_cutoff: Some(0.5),
        });
        mask.uv = vec![Vec2::ZERO, Vec2::X, Vec2::Y];
        let mut renderer = Renderer::new();
        let dims = (101, 85);
        renderer.render(&scene, &camera, dims.0, dims.1).unwrap();
        let reference = renderer.pixels().to_vec();
        scene.meshes.push(mask);
        renderer.render(&scene, &camera, dims.0, dims.1).unwrap();
        assert_eq!(renderer.pixels(), reference.as_slice());
        assert_eq!(
            renderer.probe_triangle(&scene, &camera, dims, (50, 42)),
            Err(PickError::AlphaCutout)
        );
    }
}
