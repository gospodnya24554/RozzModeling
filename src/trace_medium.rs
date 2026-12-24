//! Bind validated authored volumes to the trace BVH's local origin and actual
//! generated mesh indices, without making other backends guess object order.
use crate::{scene::Scene, trace::TraceError};
use glam::Vec3;
use rozz_trace_medium::{Fog, Subsurface};

#[derive(Default)]
pub(crate) struct PreparedMedia {
    pub(crate) fog: Option<Fog>,
    subsurface: Vec<(u32, Subsurface)>,
}

impl PreparedMedia {
    pub(crate) fn new(
        scene: &Scene,
        mesh_owners: &[usize],
        anchor: Vec3,
    ) -> Result<Self, TraceError> {
        let Some(media) = &scene.trace_media else {
            return Ok(Self::default());
        };
        let mut subsurface = Vec::new();
        if let Some(bindings) = &media.subsurface {
            subsurface
                .try_reserve_exact(bindings.len())
                .map_err(|_| TraceError::Allocation)?;
            for spec in bindings {
                let row = scene
                    .objects
                    .iter()
                    .position(|o| o.id == spec.object)
                    .ok_or(TraceError::Geometry)?;
                let object = &scene.objects[row];
                let mut mesh = mesh_owners
                    .iter()
                    .enumerate()
                    .filter(|(_, &owner)| owner == row);
                let (index, _) = mesh.next().ok_or(TraceError::Geometry)?;
                if mesh.next().is_some() {
                    return Err(TraceError::Geometry);
                }
                let index = u32::try_from(index).map_err(|_| TraceError::Geometry)?;
                let prepared = spec
                    .prepare(&object.geometry, (object.position - anchor).into())
                    .ok_or(TraceError::Geometry)?;
                subsurface.push((index, prepared));
            }
        }
        let fog = media
            .fog
            .map(|fog| fog.prepare(anchor).ok_or(TraceError::Geometry))
            .transpose()?;
        Ok(Self { fog, subsurface })
    }

    pub(crate) fn subsurface_for(&self, material: u32) -> Option<Subsurface> {
        self.subsurface
            .iter()
            .find_map(|&(index, media)| (index == material).then_some(media))
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.subsurface.capacity() * std::mem::size_of::<(u32, Subsurface)>()
    }
}
