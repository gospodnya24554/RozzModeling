//! Compact authored media for the raster preview. Geometry ownership comes
//! from the generator (never material equality); ranges use the GPU's actual
//! reordered vertex stream. No scene descriptors or media BVH reach the shader.
use super::{paint, Generated, Pod, Prepared, Result, Vec3, Zeroable};
use crate::scene::Scene;
use rozz_trace_medium::Interior;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Binding {
    lo_ext: [f32; 4],    // min corner / sphere center; extinction
    hi_radius: [f32; 4], // max corner; positive W = sphere radius, else box
    color_weight: [f32; 4],
    vertices: [u32; 4], // inclusive start, exclusive end
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Media {
    fog_lo_ext: [f32; 4],
    fog_hi: [f32; 4],
    fog_color: [f32; 4],
    count: [u32; 4],
    bindings: [Binding; 8],
}

impl Media {
    pub(super) fn anchored(mut self, center: Vec3) -> Self {
        let shift = |v: &mut [f32; 4]| {
            for i in 0..3 {
                v[i] -= center[i];
            }
        };
        if self.fog_lo_ext[3] != 0. {
            shift(&mut self.fog_lo_ext);
            shift(&mut self.fog_hi);
        }
        for b in &mut self.bindings[..self.count[0] as usize] {
            shift(&mut b.lo_ext);
            if b.hi_radius[3] == 0. {
                shift(&mut b.hi_radius);
            }
        }
        self
    }
}
impl<'a> Prepared<'a> {
    pub(crate) fn authored(
        world: &'a Generated,
        scene: &Scene,
        mesh_for: impl Fn(usize) -> Option<usize>,
    ) -> Result<Self> {
        let mut prepared = Self::new(world)?;
        let Some(media) = &scene.trace_media else {
            return Ok(prepared);
        };
        let m = &mut prepared.media;
        if let Some(f) = media.fog {
            let f = f.prepare(Vec3::ZERO).ok_or("invalid GPU fog bounds")?;
            m.fog_lo_ext = Vec3::from(f.bounds.min)
                .extend(f.medium.extinction)
                .to_array();
            m.fog_hi = Vec3::from(f.bounds.max).extend(0.).to_array();
            m.fog_color = Vec3::from(f.medium.albedo).extend(0.).to_array();
        }
        if let Some(bindings) = &media.subsurface {
            for (target, spec) in m.bindings.iter_mut().zip(bindings) {
                let (row, obj) = scene
                    .objects
                    .iter()
                    .enumerate()
                    .find(|(_, o)| o.id == spec.object)
                    .ok_or("unknown subsurface owner")?;
                let slot = mesh_for(row).ok_or("unsupported GPU subsurface owner")?;
                let geometry = world.meshes.get(slot).ok_or("invalid GPU owner slot")?;
                let base = prepared
                    .paint
                    .as_ref()
                    .and_then(paint::Plan::order)
                    .map_or_else(
                        || {
                            world.meshes[..slot]
                                .iter()
                                .map(|mesh| mesh.vertices.len() as u32)
                                .sum()
                        },
                        |order| order.bases[slot],
                    );
                let s = spec
                    .prepare(&obj.geometry, obj.position.into())
                    .ok_or("unsupported GPU subsurface shape")?;
                let (lo, hi, radius) = match s.interior {
                    Interior::Box(b) => (b.min, b.max, 0.),
                    Interior::Sphere { center, radius } => (center, center, radius),
                };
                *target = Binding {
                    lo_ext: Vec3::from(lo).extend(s.medium.extinction).to_array(),
                    hi_radius: Vec3::from(hi).extend(radius).to_array(),
                    color_weight: Vec3::from(s.medium.albedo).extend(s.strength).to_array(),
                    vertices: [base, base + geometry.vertices.len() as u32, 0, 0],
                };
                m.count[0] += 1;
            }
        }
        Ok(prepared)
    }
}
