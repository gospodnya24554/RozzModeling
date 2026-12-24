//! Additional limits for small MCP draft and explicit held-pose views.

use super::{error, Checked, Command, Geometry, PickProfile, Placement, Scene};

pub(crate) const DRAFT_BATCH_BYTES: usize = 32 * 1024;
pub(crate) const DRAFT_COMMANDS: usize = 8;

pub(super) fn check_command(command: &Command) -> Checked<()> {
    if matches!(
        command,
        Command::CreateObject { .. }
            | Command::ModifyObject { .. }
            | Command::DeleteObject { .. }
            | Command::DuplicateObject { .. }
            | Command::SetPointBend { .. }
            | Command::ClearPointBend { .. }
            | Command::SetLight { .. }
    ) {
        return Ok(());
    }
    Err(error(
        "draft_scope",
        "op",
        "draft previews keep the source camera and do not edit saved joint poses",
    ))
}

impl Scene {
    pub(super) fn validate_draft_profile(&self) -> Checked<()> {
        self.validate_small_preview_profile(None)
    }

    pub(crate) fn validate_painted_draft_profile(&self) -> Checked<()> {
        // Same small direct scene and texture bound as the committed owner
        // witness, with the old draft's additional exclusion of stacks.
        self.validate_pick_profile(PickProfile::PaintedSample)
            .map_err(|mut e| {
                e.code = match e.code {
                    "pick_scope" => "draft_scope",
                    "pick_budget" => "draft_budget",
                    other => other,
                };
                e
            })?;
        if let Some((i, _)) = self
            .objects
            .iter()
            .enumerate()
            .find(|(_, o)| matches!(&o.geometry, Geometry::Modified { .. }))
        {
            return Err(error(
                "draft_scope",
                &format!("objects[{i}].geometry"),
                "painted color drafts require direct meshes or static primitives",
            ));
        }
        Ok(())
    }

    pub(crate) fn validate_custom_pose_preview_profile(&self, actor: &str) -> Checked<()> {
        self.validate_small_preview_profile(Some(actor))
    }

    fn validate_small_preview_profile(&self, held_actor: Option<&str>) -> Checked<()> {
        let (scope, budget, view) = if held_actor.is_some() {
            (
                "custom_joint_preview_scope",
                "custom_joint_preview_budget",
                "held-pose previews",
            )
        } else {
            ("draft_scope", "draft_budget", "draft previews")
        };
        if !self.images.is_empty() {
            return Err(error(
                scope,
                "images",
                format!("{view} require an untextured scene without an image table"),
            ));
        }
        if self.objects.len() > 32 {
            return Err(error(
                budget,
                "objects",
                format!("{view} allow at most 32 objects"),
            ));
        }
        let (mut vertices, mut triangles) = (0usize, 0usize);
        for (i, object) in self.objects.iter().enumerate() {
            let path = format!("objects[{i}]");
            if object.base_color_texture.is_some()
                || object.normal_texture.is_some()
                || object.metallic_roughness_texture.is_some()
            {
                return Err(error(
                    scope,
                    &path,
                    format!("{view} do not accept texture bindings"),
                ));
            }
            if object.geometry.custom_joint().is_some() && held_actor != Some(object.id.as_str()) {
                let message = if held_actor.is_some() {
                    "only the explicitly named actor can own a shown custom joint"
                } else {
                    "draft preview cannot show the authored custom joint pose"
                };
                return Err(error(
                    scope,
                    &format!("{path}.geometry.custom_joint"),
                    message,
                ));
            }
            if !matches!(
                object.geometry,
                Geometry::Box { .. }
                    | Geometry::Sphere { .. }
                    | Geometry::Cylinder { .. }
                    | Geometry::Cone { .. }
                    | Geometry::Capsule { .. }
                    | Geometry::Torus { .. }
                    | Geometry::Lathe { .. }
                    | Geometry::Mesh { .. }
                    | Geometry::MeshPacked { .. }
                    | Geometry::MeshCompact { .. }
                    | Geometry::MeshCompactUv { .. }
                    | Geometry::MeshCompactRgb { .. }
                    | Geometry::Human {
                        joint_pose: None,
                        ..
                    }
            ) {
                return Err(error(
                    scope,
                    &path,
                    "only static primitives, authored meshes and direct humans without a saved joint pose are supported",
                ));
            }
            let path = format!("{path}.geometry");
            let (v, t) = Placement::from(object).budget(&object.geometry, &path)?;
            vertices = vertices.saturating_add(v);
            triangles = triangles.saturating_add(t);
            if vertices > 32_768 || triangles > 65_536 {
                return Err(error(
                    budget,
                    &path,
                    format!("{view} allow at most 32768 vertices and 65536 triangles"),
                ));
            }
        }
        Ok(())
    }
}
