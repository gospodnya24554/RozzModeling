//! Strict static context for the finite direct RZHF1 viewport only.
use crate::{
    error,
    scene::{Geometry, Scene, Terrain},
    Result,
};

const MAX_LANDMARKS: usize = 8;
const MAX_VERTICES: usize = 2048;
const MAX_TRIANGLES: usize = 4096;

pub(super) struct Profile<'a> {
    pub(super) terrain_slot: usize,
    pub(super) terrain: &'a Terrain,
    pub(super) counts: [usize; 2],
}

pub(super) fn profile(scene: &Scene) -> Result<Profile<'_>> {
    let mismatch = || {
        error(
            "atlas_view_scope",
            "--scene",
            "expected one direct full-detail Terrain (8 or 16 cells) and optional named direct Box/Mesh landmarks, all untextured and one-sided",
        )
    };
    let budget = |why| error("atlas_view_budget", "--scene", why);
    if !scene.images.is_empty() || scene.stock_athletic_top.is_some() {
        return Err(mismatch());
    }
    if scene.objects.len() > MAX_LANDMARKS + 1 {
        return Err(budget("expected at most eight static landmarks"));
    }

    let mut terrain = None;
    let mut counts = [0, 0];
    for (slot, o) in scene.objects.iter().enumerate() {
        if o.double_sided
            || o.base_color_texture.is_some()
            || o.normal_texture.is_some()
            || o.metallic_roughness_texture.is_some()
        {
            return Err(mismatch());
        }
        let [v, t] = match &o.geometry {
            Geometry::Terrain(t)
                if terrain.is_none() && matches!(t.resolution, 8 | 16) && t.lod_pixels == 0.0 =>
            {
                terrain = Some((slot, t));
                continue;
            }
            Geometry::Box { .. } => [24, 12],
            Geometry::Mesh {
                positions, indices, ..
            } => [positions.len(), indices.len() / 3],
            _ => return Err(mismatch()),
        };
        counts[0] += v;
        counts[1] += t;
        if counts[0] > MAX_VERTICES || counts[1] > MAX_TRIANGLES {
            return Err(budget(
                "landmarks exceed 2048 additional vertices or 4096 additional triangles",
            ));
        }
    }
    let (terrain_slot, terrain) = terrain.ok_or_else(mismatch)?;
    Ok(Profile {
        terrain_slot,
        terrain,
        counts,
    })
}
