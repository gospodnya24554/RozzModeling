//! A short-lived lease over the last eligible *committed* CPU raster.
//! No copy of its World, depth or PNG is kept for picking.

use super::{
    bad_arg, base64, encode_png_limited, preview_camera, problem, CachedWorld, Checked, Images,
    Object, Renderer, Session, MIN_PREVIEW,
};
use crate::{
    render::{opaque_pick_scope, DraftWorkError, PickError},
    scene::{Camera, PickProfile},
    texture::BaseColorFilter,
};
use serde_json::{json, Value};
use std::{collections::hash_map::RandomState, hash::BuildHasher};

const MAX_WIDTH: u32 = 192;
const MAX_HEIGHT: u32 = 128;
const MAX_PNG: usize = 96 * 1024;

pub(super) struct PickCache {
    // Only captured by generation of this very CachedWorld.
    owners: Vec<usize>,
    profile: PickProfile,
    receipt: Option<Receipt>,
}

struct Receipt {
    id: String,
    camera: Camera,
    width: u32,
    height: u32,
}

pub(super) struct PickView {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) yaw: f32,
    pub(super) profile: PickProfile,
}

pub(super) fn invalidate(cache: &mut Option<CachedWorld>) {
    if let Some(visible) = cache.as_mut().and_then(|world| world.visible.as_mut()) {
        visible.receipt = None;
    }
}

pub(super) fn requested_profile(args: &Object) -> Checked<Option<PickProfile>> {
    let mut profile = None;
    for (key, mode) in [
        ("pick_receipt", PickProfile::StaticAnchor),
        ("painted_pick_receipt", PickProfile::NearestTexel),
        ("painted_sample_receipt", PickProfile::PaintedSample),
    ] {
        if let Some(value) = args.get(key) {
            if value
                .as_bool()
                .ok_or_else(|| bad_arg(key, "expected a boolean"))?
                && profile.replace(mode).is_some()
            {
                return Err(bad_arg(key, "choose one committed receipt profile"));
            }
        }
    }
    Ok(profile)
}

pub(super) fn capture(
    session: &Session,
    id: &str,
    view: PickView,
    cache: &mut Option<CachedWorld>,
    renderer: &mut Renderer,
    token: (&RandomState, &mut u64),
) -> Checked<(Value, Images)> {
    let PickView {
        width,
        height,
        yaw,
        profile,
    } = view;
    if !(MIN_PREVIEW..=MAX_WIDTH).contains(&width) || !(MIN_PREVIEW..=MAX_HEIGHT).contains(&height)
    {
        return Err(problem(
            "pick_budget",
            "preview",
            "request explicit pickable dimensions: width 32..192 and height 32..128",
        ));
    }
    if !cache.as_ref().is_some_and(|c| {
        c.id == id
            && c.revision == session.revision
            && c.visible.as_ref().is_some_and(|v| v.profile == profile)
    }) {
        *cache = None; // Keep at most one generated world.
        let (world, owners) = session.scene.generate_with_raster_owners(profile)?;
        if profile.painted() {
            check_painted_owners(&session.scene, &world, &owners, profile)?;
        }
        *cache = Some(CachedWorld {
            id: id.to_owned(),
            revision: session.revision,
            world,
            visible: Some(PickCache {
                owners,
                profile,
                receipt: None,
            }),
        });
    }
    let cached = cache.as_mut().expect("captured-world slot installed");
    let camera = preview_camera(cached.world.camera, yaw);
    opaque_pick_scope(&cached.world).map_err(pick_error)?;
    let size = [width as usize, height as usize];
    (if profile.painted() {
        renderer.check_painted_pick_work(&cached.world, &camera, size)
    } else {
        renderer.check_pick_work(&cached.world, &camera, size)
    })
    .map_err(|e| match e {
        DraftWorkError::ShadowBudget => problem(
            "pick_budget",
            "shadow",
            "cold shadow exceeds the pickable preview work limit",
        ),
        DraftWorkError::CameraBudget => problem(
            "pick_budget",
            "camera",
            "camera exceeds the pickable preview work limit",
        ),
        DraftWorkError::Render(e) => problem("render", "preview", e.to_string()),
    })?;
    let pixels = renderer
        .render(&cached.world, &camera, width, height)
        .map_err(|e| problem("render", "preview", e.to_string()))?;
    let png = encode_png_limited(width, height, pixels, MAX_PNG)
        .map_err(|e| problem("image_budget", "preview", e.to_string()))?;
    let (secret, serial) = token;
    *serial = serial.checked_add(1).ok_or_else(|| {
        problem(
            "pick_budget",
            "preview_receipt",
            "preview receipt counter exhausted; reopen the server",
        )
    })?;
    let a = secret.hash_one(("preview-receipt", *serial, 0_u8));
    let b = secret.hash_one(("preview-receipt", *serial, 1_u8));
    let receipt = format!("preview_{a:016x}{b:016x}");
    let mut data = session.status(id);
    data["width"] = json!(width);
    data["height"] = json!(height);
    data["png_bytes"] = json!(png.len());
    data["camera"] = json!(camera);
    data["yaw_deg"] = json!(yaw);
    data["preview_receipt"] = json!(receipt);
    cached
        .visible
        .as_mut()
        .expect("captured-world owner map")
        .receipt = Some(Receipt {
        id: receipt,
        camera,
        width,
        height,
    });
    Ok((data, [Some(base64(&png)), None, None, None]))
}

pub(super) fn locate(
    session: &Session,
    id: &str,
    args: &Object,
    cache: Option<&CachedWorld>,
    renderer: &Renderer,
    profile: PickProfile,
) -> Checked<Value> {
    session.require_revision(args)?;
    let key = args
        .get("preview_receipt")
        .and_then(Value::as_str)
        .filter(|s| {
            s.len() == 40
                && s.starts_with("preview_")
                && s.as_bytes()[8..]
                    .iter()
                    .all(|&v| matches!(v, b'0'..=b'9' | b'a'..=b'f'))
        })
        .ok_or_else(|| {
            bad_arg(
                "preview_receipt",
                "expected a receipt from the committed PNG preview",
            )
        })?;
    let cached = cache
        .filter(|world| world.id == id && world.revision == session.revision)
        .ok_or_else(stale)?;
    let visible = cached
        .visible
        .as_ref()
        .filter(|v| v.profile == profile)
        .ok_or_else(stale)?;
    let frame = visible
        .receipt
        .as_ref()
        .filter(|record| record.id == key)
        .ok_or_else(stale)?;
    let pixel = args
        .get("pixel")
        .and_then(Value::as_array)
        .filter(|xy| xy.len() == 2)
        .and_then(|xy| Some([xy[0].as_u64()?, xy[1].as_u64()?]))
        .filter(|p| p[0] < u64::from(frame.width) && p[1] < u64::from(frame.height))
        .ok_or_else(|| {
            bad_arg(
                "pixel",
                "expected two integer coordinates inside the original PNG",
            )
        })?;
    let dims = (frame.width, frame.height);
    let xy = (pixel[0] as usize, pixel[1] as usize);
    let winner = if profile.painted() {
        renderer.probe_painted_triangle(&cached.world, &frame.camera, dims, xy)
            .map_err(|e| match e {
                crate::render::PaintedPickError::Raster(e) => pick_error(e),
                crate::render::PaintedPickError::Ambiguous => problem("ambiguous_pick", "pixel", "multiple covering surfaces share the visible depth or authored plane; choose another pixel"),
            })?
    } else {
        renderer
            .probe_triangle(&cached.world, &frame.camera, dims, xy)
            .map_err(pick_error)?
    };
    let mut data = session.status(id);
    data["camera"] = json!(frame.camera);
    data["width"] = json!(frame.width);
    data["height"] = json!(frame.height);
    data["pixel"] = json!(pixel);
    data["hit"] = Value::Null;
    if let Some(hit) = winner {
        let owner_index = *visible.owners.get(hit.mesh_index).ok_or_else(stale)?;
        let owner = session.scene.objects.get(owner_index).ok_or_else(stale)?;
        let mesh = cached.world.meshes.get(hit.mesh_index).ok_or_else(stale)?;
        let start = hit.triangle_index.checked_mul(3).ok_or_else(stale)?;
        let end = start.checked_add(3).ok_or_else(stale)?;
        let Some(&[a, b, c]) = mesh.indices.get(start..end) else {
            return Err(stale());
        };
        let vertices = [a, b, c];
        let [a, b, c] =
            vertices.map(|v| mesh.vertices.get(v as usize).map(|v| v.position.as_dvec3()));
        let [u, v, w] = hit.barycentric;
        let world = a.ok_or_else(stale)? * u + b.ok_or_else(stale)? * v + c.ok_or_else(stale)? * w;
        if profile.painted() {
            let texture = match (owner.base_color_texture, mesh.paint.as_ref(), hit.uv0) {
                (Some(binding), Some(paint), Some(uv)) => {
                    let pixels = paint.image.pixels().map_err(|_| stale())?;
                    let size = pixels.extent();
                    match paint.filter {
                        BaseColorFilter::Nearest => {
                            let offset = pixels.texel(uv);
                            let index = pixels.logical_texel(offset);
                            let [r, g, b] = pixels.raw_rgb8(offset);
                            json!({"image":binding.image, "size":size, "texel":[index % size[0], index / size[0]],
                                "rgba8":[r,g,b,pixels.alpha(offset)],"wrap":"repeat","filter":"nearest"})
                        }
                        BaseColorFilter::Linear if profile == PickProfile::PaintedSample => {
                            let (taps, rgb) = pixels.linear_sample_witness(uv);
                            json!({"image":binding.image,"size":size,"wrap":"repeat","filter":"linear",
                                "taps":taps,"linear_rgb":rgb.to_array()})
                        }
                        BaseColorFilter::Linear => return Err(stale()),
                    }
                }
                (None, None, None) => Value::Null,
                _ => return Err(stale()),
            };
            data["hit"] = json!({"object_id":owner.id, "point_world_m":world.to_array(),
                "triangle_index":hit.triangle_index,"vertex_indices":vertices,"barycentric":hit.barycentric,
                "uv0":hit.uv0.map(|uv|uv.to_array()),"base_color_texture":texture});
            return Ok(data);
        }
        let anchor = if owner.geometry.accepts_static_point_bend() {
            let local = owner
                .geometry
                .static_affine_surface_triangle(mesh, hit.triangle_index, owner.position)
                .ok_or_else(stale)?;
            let [a, b, c] = local.map(|p| p.as_dvec3());
            let p = (a * u + b * v + c * w).as_vec3();
            if !p.is_finite() || p.abs().max_element() > 8192. {
                return Err(problem(
                    "anchor_range",
                    "pixel",
                    "visible anchor is outside PointBend's local coordinate range",
                ));
            }
            json!({"space":"object_local_m","state":"post_prefix_pre_local_bend","anchor_m":p.to_array()})
        } else {
            Value::Null
        };
        data["hit"] = json!({
            "object_id":owner.id, "point_world_m":world.to_array(),
            "triangle_index":hit.triangle_index,"vertex_indices":vertices,
            "barycentric":hit.barycentric,"anchor":anchor
        });
    }
    Ok(data)
}

fn check_painted_owners(
    scene: &crate::scene::Scene,
    world: &crate::scene::Generated,
    owners: &[usize],
    profile: PickProfile,
) -> Checked<()> {
    if owners.len() != world.meshes.len() {
        return Err(stale());
    }
    for (mesh, i) in world.meshes.iter().zip(owners.iter().copied()) {
        let object = scene.objects.get(i).ok_or_else(stale)?;
        let ok = !(mesh.vertex_rgb.is_some() && mesh.paint.is_some())
            && mesh.normal_paint.is_none()
            && mesh.metallic_roughness.is_none()
            && match (object.base_color_texture, &mesh.paint) {
                (None, None) => true,
                (Some(binding), Some(paint)) => {
                    binding.alpha_cutoff.is_none()
                        && paint.alpha_cutoff.is_none()
                        && profile.admits(binding.filter)
                        && binding.filter == paint.filter
                        && binding.alpha_factor.to_bits() == paint.alpha_factor.to_bits()
                        && mesh.uv.len() == mesh.vertices.len()
                        && scene
                            .images
                            .get(binding.image)
                            .is_some_and(|img| img.same_storage(&paint.image))
                }
                _ => false,
            };
        if !ok {
            return Err(problem(
                "pick_scope",
                &format!("objects[{i}]"),
                "unsupported or ambiguous OPAQUE base-color owner",
            ));
        }
    }
    Ok(())
}

fn stale() -> crate::scene::SceneError {
    problem(
        "stale_preview",
        "preview_receipt",
        "request a fresh committed PNG with the receipt mode required by this tool",
    )
}

fn pick_error(error: PickError) -> crate::scene::SceneError {
    match error {
        PickError::StaleFrame => stale(),
        PickError::AlphaCutout => problem(
            "pick_scope",
            "preview",
            "cutout surfaces are outside the visible receipt scope",
        ),
        PickError::UnstablePoint => problem(
            "unstable_point",
            "pixel",
            "choose an unambiguous interior pixel",
        ),
    }
}

#[cfg(test)]
mod painted_owner_tests {
    use super::*;
    use crate::{scene::Scene, texture::make_test_image};

    #[test]
    fn byte_identical_replacement_storage_is_not_the_committed_binding() {
        let image = make_test_image(1, 1, 4, &[39, 17, 191, 0]);
        let text = json!({"version":1,"images":[image,image],
            "camera":{"eye":[0,0,3],"target":[0,0,0],"fov_y_deg":45},
            "light":{"direction":[0,0,1],"color":[1,1,1],"intensity":1},
            "objects":[{"id":"actual","position":[0,0,0],
                "geometry":{"kind":"mesh","positions":[[-1,-1,0],[1,-1,0],[0,1,0]],
                            "indices":[0,1,2],"uv":[[0,0],[1,0],[0,1]]},
                "base_color_texture":{"image":1,"alpha_factor":1},
                "material":{"base_color":[1,1,1],"metallic":0,"roughness":0.6}}]});
        let scene = Scene::parse(&text.to_string()).unwrap();
        let (mut world, owners) = scene
            .generate_with_raster_owners(PickProfile::NearestTexel)
            .unwrap();
        assert_eq!(owners, [0]);
        check_painted_owners(&scene, &world, &owners, PickProfile::NearestTexel).unwrap();
        // A shared image/table index alone does not establish a single texel:
        // reject either an unsupported declared binding or a mismatched runtime filter.
        world.meshes[0].paint.as_mut().unwrap().filter = crate::texture::BaseColorFilter::Linear;
        assert_eq!(
            check_painted_owners(&scene, &world, &owners, PickProfile::NearestTexel)
                .unwrap_err()
                .code,
            "pick_scope"
        );
        world.meshes[0].paint.as_mut().unwrap().filter = crate::texture::BaseColorFilter::Nearest;
        let mut changed_binding = scene.clone();
        changed_binding.objects[0]
            .base_color_texture
            .as_mut()
            .unwrap()
            .filter = crate::texture::BaseColorFilter::Linear;
        assert_eq!(
            check_painted_owners(&changed_binding, &world, &owners, PickProfile::NearestTexel)
                .unwrap_err()
                .code,
            "pick_scope"
        );
        let old = &scene.images[0];
        let actual = &scene.images[1];
        assert_eq!(old.bytes(), actual.bytes());
        assert!(!old.same_storage(actual));
        world.meshes[0].paint.as_mut().unwrap().image = old.clone();
        let err =
            check_painted_owners(&scene, &world, &owners, PickProfile::NearestTexel).unwrap_err();
        assert_eq!(err.code, "pick_scope");
        assert_eq!(err.path, "objects[0]");
    }
}
