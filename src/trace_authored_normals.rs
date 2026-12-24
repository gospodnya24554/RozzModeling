//! Shading-only tangent normals for authored static UV0 materials.
use super::{reserved, Hit, TraceError, TraceOptions, Triangle};
use crate::{
    scene::{Generated, Geometry, Mesh, Scene},
    tangent_normal as tangent, texture,
};
use glam::{Vec2, Vec3, Vec3A};
use std::mem::size_of;

pub(crate) const FLAG: &str = "--authored-normal-map";
pub(crate) const PROFILE: &str = "opaque_authored_normal_map";
const MESHES: usize = 32;
const VERTICES: usize = texture::MAX_TANGENT_VERTICES;
const TRIANGLES: usize = 65_536;
const PIXELS: u64 = 2_073_600;
const SAMPLES: u32 = 128;
const PRIMARY: u64 = 16_777_216;
const UV_EXTENT: f32 = 128.0;
const BASE_FRONT: f32 = 0.25;
const HORIZON: f32 = 1e-4;

fn check_counts(meshes: usize, vertices: usize, triangles: usize) -> Result<(), TraceError> {
    if meshes > MESHES || vertices > VERTICES || triangles > TRIANGLES {
        return Err(TraceError::AuthoredNormalLimit);
    }
    Ok(())
}

pub(crate) fn check_settings(o: &TraceOptions) -> Result<(), TraceError> {
    let pixels = u64::from(o.width) * u64::from(o.height);
    if pixels == 0
        || pixels > PIXELS
        || !(1..=SAMPLES).contains(&o.samples)
        || pixels * u64::from(o.samples) > PRIMARY
    {
        return Err(TraceError::AuthoredNormalLimit);
    }
    Ok(())
}

pub(crate) fn check_scene(scene: &Scene) -> Result<(), TraceError> {
    if scene.stock_athletic_top.is_some() {
        return Err(TraceError::AuthoredNormalScope);
    }
    let mut maps = 0;
    let mut verts = 0;
    let mut tris = 0;
    for o in &scene.objects {
        if o.double_sided {
            return Err(TraceError::AuthoredNormalScope);
        }
        let mapped = o.normal_texture.is_some();
        maps += usize::from(mapped);
        let (p, i) = match &o.geometry {
            Geometry::Mesh {
                positions, indices, ..
            }
            | Geometry::MeshPacked {
                positions, indices, ..
            }
            | Geometry::MeshCompact {
                positions, indices, ..
            }
            | Geometry::MeshCompactUv {
                positions, indices, ..
            } => (positions, indices),
            _ if mapped => return Err(TraceError::AuthoredNormalScope),
            _ => continue, // Bound generated scalar geometry in prepare().
        };
        verts += p.len();
        tris += i.len() / 3;
    }
    if maps == 0 {
        return Err(TraceError::AuthoredNormalScope);
    }
    check_counts(scene.objects.len(), verts, tris)
}

#[derive(Clone, Copy)]
struct VertexFrame {
    uv: Vec2,
    // Preserve authored words. The historical tracer separately normalizes its
    // scalar-material normal stream, which must stay bit-exact for scale zero.
    normal: Vec3,
}

struct Layer {
    base: u32,
    frames: Vec<VertexFrame>,
    paint: texture::NormalPaint,
}

pub(super) struct NormalMap {
    layers: Vec<Option<Layer>>,
}

impl NormalMap {
    // Constructor has already checked all position/index bounds. Recheck the
    // generated role and actual translated geometry (not only the JSON frame).
    pub(super) fn prepare(world: &Generated, anchor: Vec3) -> Result<Self, TraceError> {
        check_counts(
            world.meshes.len(),
            world.meshes.iter().map(|m| m.vertices.len()).sum(),
            world.meshes.iter().map(|m| m.indices.len() / 3).sum(),
        )?;
        let mut layers = reserved(world.meshes.len())?;
        let mut base = 0;
        for mesh in &world.meshes {
            layers.push(
                mesh.normal_paint
                    .as_deref()
                    .map(|paint| Layer::prepare(mesh, paint, base, anchor))
                    .transpose()?,
            );
            base += mesh.vertices.len() as u32;
        }
        Ok(Self { layers })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.layers.capacity() * size_of::<Option<Layer>>()
            + self
                .layers
                .iter()
                .flatten()
                .map(|layer| layer.frames.capacity() * size_of::<VertexFrame>())
                .sum::<usize>()
    }

    pub(super) fn at_hit(
        &self,
        triangle: &Triangle,
        hit: &Hit,
        wo: Vec3A,
        geometric: Vec3A,
        base_shading: Vec3A,
    ) -> Vec3A {
        self.layers[triangle.material as usize]
            .as_ref()
            .map_or(base_shading, |layer| {
                layer.at_hit(triangle, hit, wo, geometric, base_shading)
            })
    }
}

impl Layer {
    fn prepare(
        mesh: &Mesh,
        paint: &texture::NormalPaint,
        base: u32,
        anchor: Vec3,
    ) -> Result<Self, TraceError> {
        if mesh.uv.len() != mesh.vertices.len()
            || mesh
                .uv
                .iter()
                .any(|uv| !uv.is_finite() || uv.abs().max_element() > UV_EXTENT)
        {
            return Err(TraceError::AuthoredNormalFrame);
        }
        texture::validate_normal_frames(mesh.vertices.len(), &mesh.indices, &paint.tangents, |i| {
            mesh.vertices[i].normal
        })
        .map_err(|_| TraceError::AuthoredNormalFrame)?;
        paint
            .image
            .validate_normal_role()
            .map_err(|_| TraceError::AuthoredNormalFrame)?;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v = tri.map(|i| mesh.vertices[i as usize]);
            let p = v.map(|v| Vec3A::from(v.position - anchor));
            let g = Triangle::new(p, [0; 3], 0).geometry_normal();
            if g == Vec3A::ZERO || v.iter().any(|v| g.dot(Vec3A::from(v.normal)) < BASE_FRONT) {
                return Err(TraceError::AuthoredNormalFrame);
            }
        }
        let mut frames = reserved(mesh.vertices.len())?;
        frames.extend(
            mesh.uv
                .iter()
                .zip(&mesh.vertices)
                .map(|(&uv, v)| VertexFrame {
                    uv,
                    normal: v.normal,
                }),
        );
        Ok(Self {
            base,
            frames,
            paint: paint.clone(),
        })
    }

    fn at_hit(
        &self,
        triangle: &Triangle,
        hit: &Hit,
        wo: Vec3A,
        geometric: Vec3A,
        base_shading: Vec3A,
    ) -> Vec3A {
        if self.paint.scale.value() == 0.0 {
            return base_shading;
        }
        let ids = triangle.normals.map(|i| (i - self.base) as usize);
        let [a, b, c] = ids.map(|i| self.frames[i]);
        // Every authored N was proven to face its original geometric normal.
        // If the face-forward geometry now disagrees, this is a back hit;
        // it remains an opaque blocker with the usual scalar-material shade.
        if geometric.dot(Vec3A::from(a.normal)) < 0.0 || geometric.dot(wo) < HORIZON {
            return base_shading;
        }
        let [ta, tb, tc] = ids.map(|i| self.paint.tangents[i].truncate());
        let [u, v] = [hit.u, hit.v];
        let [ud, vd] = [f64::from(u), f64::from(v)];
        let uv = a.uv.as_dvec2() * (1.0 - ud - vd) + b.uv.as_dvec2() * ud + c.uv.as_dvec2() * vd;
        let pixels = self
            .paint
            .image
            .pixels()
            .expect("validated immutable normal data");
        let rgb = pixels.raw_rgb8(pixels.texel(uv));
        let j = 1.0 - u - v;
        let n = a.normal * j + b.normal * u + c.normal * v;
        let t = ta * j + tb * u + tc * v;
        // Handedness is constant on each input triangle. The same normal is
        // used for all BSDF, NEE and PDF terms of this bounce. This is purely a
        // shading policy: keep both geometric ray hemispheres & true offsets.
        tangent::Triangle::from_validated_handedness(self.paint.tangents[ids[0]].w)
            .shade(n, t, rgb, self.paint.scale)
            .ok()
            .map(Vec3A::from)
            .filter(|s| s.dot(geometric) >= HORIZON && s.dot(wo) >= HORIZON)
            // A well-formed texture can tilt away from the particular ray
            // or geometry. BVH's edge slack may also narrowly extrapolate
            // the frame. Never repair, reflect or resample such directions.
            .unwrap_or(base_shading)
    }
}

#[cfg(test)]
#[path = "trace_authored_normals_tests.rs"]
mod tests;
