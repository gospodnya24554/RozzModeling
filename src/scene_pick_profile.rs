//! Small committed capture scope. Ordinary generation and draft scope are unchanged.
use super::{error, Checked, Geometry, Placement, Scene};
use crate::texture::BaseColorFilter;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PickProfile {
    StaticAnchor,
    NearestTexel,
    PaintedSample,
}

impl PickProfile {
    pub(crate) fn painted(self) -> bool {
        self != Self::StaticAnchor
    }

    pub(crate) fn admits(self, filter: BaseColorFilter) -> bool {
        matches!(
            (self, filter),
            (Self::NearestTexel, BaseColorFilter::Nearest)
                | (
                    Self::PaintedSample,
                    BaseColorFilter::Nearest | BaseColorFilter::Linear
                )
        )
    }
}

impl Scene {
    pub(super) fn validate_pick_profile(&self, profile: PickProfile) -> Checked<()> {
        if !profile.painted() && !self.images.is_empty() {
            return Err(error(
                "pick_scope",
                "images",
                "visible receipts are limited to untextured committed scenes",
            ));
        }
        if self.objects.len() > 32 {
            return Err(error(
                "pick_budget",
                "objects",
                "visible receipts allow at most 32 objects",
            ));
        }
        let mut vertices = 0usize;
        let mut triangles = 0usize;
        for (i, object) in self.objects.iter().enumerate() {
            let path = format!("objects[{i}]");
            if object
                .base_color_texture
                .is_some_and(|b| b.alpha_cutoff.is_some() || !profile.admits(b.filter))
                || object.normal_texture.is_some()
                || object.metallic_roughness_texture.is_some()
            {
                return Err(error(
                    "pick_scope",
                    &path,
                    match profile {
                        PickProfile::NearestTexel => "painted receipts require OPAQUE nearest/repeat base color only; MASK and data maps are unsupported",
                        PickProfile::PaintedSample => "sample receipts require OPAQUE nearest or linear/repeat base color; MASK and data maps are unsupported",
                        PickProfile::StaticAnchor => "texture bindings are unsupported",
                    },
                ));
            }
            let source: &Geometry = match &object.geometry {
                Geometry::Modified { source, .. }
                    if object.geometry.accepts_static_point_bend() =>
                {
                    source.as_ref()
                }
                geometry => geometry,
            };
            let (v, t) = match source {
                Geometry::Mesh { positions, indices, .. }
                    | Geometry::MeshPacked { positions, indices, .. }
                    | Geometry::MeshCompact { positions, indices, .. }
                    | Geometry::MeshCompactUv { positions, indices, .. }
                    | Geometry::MeshCompactRgb { positions, indices, .. } => (positions.len(), indices.len() / 3),
                Geometry::Box { .. }
                    | Geometry::Sphere { .. }
                    | Geometry::Cylinder { .. }
                    | Geometry::Cone { .. }
                    | Geometry::Capsule { .. }
                    | Geometry::Torus { .. }
                    | Geometry::Lathe { .. } => Placement::from(object).budget(source, &path)?,
                _ => return Err(error(
                    "pick_scope", &path,
                    "expected a static primitive, indexed mesh, or a mesh with one supported affine prefix",
                )),
            };
            vertices = vertices.saturating_add(v);
            triangles = triangles.saturating_add(t);
            if vertices > 32_768 || triangles > 65_536 {
                return Err(error(
                    "pick_budget",
                    &path,
                    "visible receipts allow up to 32768 vertices and 65536 triangles",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn bare_affine_triangle_is_recovered_only_from_the_exact_generated_vertices() {
        let scene = Scene::parse(
            r#"{"version":1,
          "camera":{"eye":[0,0,5],"target":[0,0,0],"fov_y_deg":40},
          "light":{"direction":[0,1,0],"color":[1,1,1],"intensity":1},
          "objects":[{"id":"offset-panel","position":[2,-1,0.25],
            "geometry":{"kind":"modified","source":{"kind":"mesh",
              "positions":[[1,0,0],[0,1,0],[0,0,1]],"indices":[0,1,2]},
              "modifiers":[{"kind":"scale","factors":[2,0.5,1]}]},
            "material":{"base_color":[0.3,0.4,0.5],"roughness":0.75,"metallic":0}}]}"#,
        )
        .unwrap();
        let (mut world, owners) = scene
            .generate_with_raster_owners(PickProfile::StaticAnchor)
            .unwrap();
        assert_eq!(owners, [0]);
        let owner = &scene.objects[0];
        let exact = |mesh: &crate::scene::Mesh| {
            owner
                .geometry
                .static_affine_surface_triangle(mesh, 0, owner.position)
        };
        assert_eq!(
            exact(&world.meshes[0]),
            Some([Vec3::new(2., 0., 0.), Vec3::new(0., 0.5, 0.), Vec3::Z])
        );
        world.meshes[0].vertices[0].position.x += 0.001;
        assert!(
            exact(&world.meshes[0]).is_none(),
            "the same indices are not viewport provenance"
        );
        #[cfg(feature = "desktop")]
        assert!(owner
            .geometry
            .static_bend_triangle(&scene.generate().unwrap().meshes[0], 0, owner.position)
            .is_none());
    }
}
