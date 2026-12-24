//! Bounded native Daylight Bindery context; no atlas and no renderer here.
#[cfg(all(test, feature = "desktop"))]
use super::FrameObserver;
use super::{
    checked_translation, direct_path, has_literal_suffix, publish_walk, usage, Bounds,
    DescriptorFiles, FrameGuard, LocalLeaf, RenderShot, Walk, ACTOR, COMMAND, DIRECT_MAX_INPUT,
    FPS, FRAMES, HEIGHT, MAX_SHOT, WIDTH,
};
use crate::{
    error,
    scene::{Generated, Geometry, Mesh, Scene},
    Result,
};
use glam::Vec3;
use serde::Deserialize;
use serde_json::{json, value::RawValue};
use std::path::Path;

pub(super) const FLAG: &str = "--interior-shot";
const FLOOR_ID: &str = "uniform-floor";
const MAX_OBJECTS: usize = 24;
const MAX_VERTICES: usize = 4_096;
const MAX_TRIANGLES: usize = 8_192;
const ROOM_IDS: [&str; 19] = [
    FLOOR_ID,
    "complete-ceiling",
    "solid-right-wall",
    "solid-back-wall",
    "solid-front-wall",
    "open-window-wall",
    "oak-bindery-top",
    "bench-foot-00",
    "bench-foot-01",
    "bench-foot-10",
    "bench-foot-11",
    "stool-seat",
    "stool-foot-00",
    "stool-foot-01",
    "stool-foot-10",
    "stool-foot-11",
    "folio-lower-cover",
    "folio-paper",
    "folio-upper-cover",
];

struct Args<'a> {
    asset: &'a Path,
    shot: &'a Path,
    out: &'a Path,
}

impl<'a> Args<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let expected = || {
            usage(COMMAND, "expected --asset BO_TRAVEL.glb --interior-shot ROOMSHOT.json --out NEW.png; do not mix with --scene or --height-atlas")
        };
        if args.len() != 6 {
            return Err(expected());
        }
        let (mut asset, mut shot, mut out) = (None, None, None);
        for [flag, value] in args.as_chunks::<2>().0 {
            let (slot, name, suffix) = match flag.as_str() {
                "--asset" => (&mut asset, "--asset", ".glb"),
                FLAG => (&mut shot, FLAG, ".json"),
                "--out" => (&mut out, "--out", ".png"),
                _ => return Err(expected()),
            };
            if slot.is_some() {
                return Err(usage(name, "duplicate option"));
            }
            let p = direct_path(value, name)?;
            if value.starts_with("--") || !has_literal_suffix(p, value, suffix) {
                return Err(usage(
                    name,
                    "expected a direct local path with the required suffix",
                ));
            }
            *slot = Some(p);
        }
        Ok(Self {
            asset: asset.ok_or_else(expected)?,
            shot: shot.ok_or_else(expected)?,
            out: out.ok_or_else(expected)?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Shot<'a> {
    version: u32,
    #[serde(borrow)]
    scene: &'a RawValue,
    actor_translation: [f64; 3],
    floor_id: &'a str,
    floor_y: f32,
    corridor_xz: [[f32; 2]; 2],
}

impl<'a> Shot<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        let invalid = |why| error("person_place_interior_descriptor", FLAG, why);
        let text = std::str::from_utf8(bytes)
            .map_err(|why| error("person_place_interior_descriptor", FLAG, why))?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        if !text.trim_start().starts_with('{') {
            return Err(invalid("expected one named v2 indoor shot object"));
        }
        let shot: Self = serde_json::from_str(text)
            .map_err(|why| error("person_place_interior_descriptor", FLAG, why))?;
        if shot.version != 2
            || !shot.scene.get().trim_start().starts_with('{')
            || !shot.floor_y.is_finite()
        {
            return Err(invalid(
                "expected a v2 indoor shot with a named native scene and finite datum",
            ));
        }
        Ok(shot)
    }
}

fn floor_error(why: &'static str) -> crate::SceneError {
    error("person_place_room_floor", FLAG, why)
}

fn scope(why: &'static str) -> crate::SceneError {
    error("person_place_room_scope", FLAG, why)
}

struct Floor {
    xz: [[f32; 2]; 2],
    y: f32,
}

fn emitted_floor(mesh: &Mesh, claimed_y: f32) -> Result<Floor> {
    let bad = || {
        floor_error("expected the exact level top of the native floor Box as two upward rectangular triangles")
    };
    if mesh.vertices.len() != 24 || mesh.indices.len() != 36 {
        return Err(bad());
    }
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for v in &mesh.vertices {
        let p = v.position;
        if !p.is_finite() {
            return Err(bad());
        }
        lo = lo.min(p);
        hi = hi.max(p);
    }
    if lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z || hi.y.to_bits() != claimed_y.to_bits() {
        return Err(bad());
    }
    let corners = [[lo.x, lo.z], [hi.x, lo.z], [lo.x, hi.z], [hi.x, hi.z]];
    let mut masks = [0_u8; 2];
    let mut top = 0;
    for face in mesh.indices.as_chunks::<3>().0 {
        let [Some(a), Some(b), Some(c)] =
            face.map(|i| mesh.vertices.get(i as usize).map(|v| v.position))
        else {
            return Err(bad());
        };
        if [a, b, c].iter().all(|v| v.y.to_bits() == hi.y.to_bits()) {
            let area = (b - a).cross(c - a).y;
            if top == masks.len() || !area.is_finite() || area <= 0. {
                return Err(bad());
            }
            for p in [a, b, c] {
                let corner = corners
                    .iter()
                    .position(|q| q.map(f32::to_bits) == [p.x.to_bits(), p.z.to_bits()])
                    .ok_or_else(bad)?;
                masks[top] |= 1 << corner;
            }
            if masks[top].count_ones() != 3 {
                return Err(bad());
            }
            top += 1;
        }
    }
    // Together the two triangles use four corners; the two shared corners
    // are opposite, so they tile the rectangle rather than leaving a gap.
    if top != 2
        || (masks[0] | masks[1]) != 0b1111
        || !matches!(masks[0] & masks[1], 0b0110 | 0b1001)
    {
        return Err(bad());
    }
    Ok(Floor {
        xz: [[lo.x, lo.z], [hi.x, hi.z]],
        y: hi.y,
    })
}

struct Room {
    world: Generated,
    ids: Vec<String>,
    floor: Floor,
    all: Bounds,
}

fn stage(
    scene: &Scene,
    floor_id: &str,
    claimed_floor: f32,
    corridor_xz: [[f32; 2]; 2],
) -> Result<Room> {
    if floor_id != FLOOR_ID
        || !scene
            .objects
            .first()
            .is_some_and(|o| o.id == FLOOR_ID && matches!(o.geometry, Geometry::Box { .. }))
    {
        return Err(floor_error(
            "expected the authored uniform-floor as the direct floor Box",
        ));
    }
    if scene.objects.len() > MAX_OBJECTS
        || !scene.objects.iter().map(|o| o.id.as_str()).eq(ROOM_IDS)
        || !scene.images.is_empty()
        || scene.stock_athletic_top.is_some()
    {
        return Err(scope(
            "expected the ordered static Bindery room without image or generated object roles",
        ));
    }
    let mut expected = [0_usize; 2];
    for o in &scene.objects {
        if o.double_sided
            || o.base_color_texture.is_some()
            || o.normal_texture.is_some()
            || o.metallic_roughness_texture.is_some()
        {
            return Err(scope("room objects must be one-sided and untextured"));
        }
        let [vertices, triangles] = match &o.geometry {
            Geometry::Box { .. } if o.id != "open-window-wall" => [24, 12],
            Geometry::Mesh {
                positions,
                normals,
                indices,
                uv,
            } if o.id == "open-window-wall"
                && uv.is_empty()
                && normals.len() == positions.len() =>
            {
                [positions.len(), indices.len() / 3]
            }
            _ => {
                return Err(scope(
                    "expected direct Boxes and the authored untextured window-wall Mesh",
                ))
            }
        };
        expected[0] += vertices;
        expected[1] += triangles;
        if expected[0] > MAX_VERTICES || expected[1] > MAX_TRIANGLES {
            return Err(scope(
                "room mesh exceeds the static vertex or triangle budget",
            ));
        }
    }

    scene.validate_persistable()?;
    let world = scene.generate()?;
    let actual = [
        world.meshes.iter().map(|m| m.vertices.len()).sum::<usize>(),
        world
            .meshes
            .iter()
            .map(|m| m.indices.len() / 3)
            .sum::<usize>(),
    ];
    if world.meshes.len() != scene.objects.len() || actual != expected {
        return Err(scope(
            "each bounded room object must emit exactly its validated native mesh",
        ));
    }
    let floor = emitted_floor(&world.meshes[0], claimed_floor)?;
    let all = Bounds::checked(floor.xz)?;
    if !all.contains(corridor_xz[0]) || (0..2).any(|axis| corridor_xz[1][axis] > floor.xz[1][axis])
    {
        return Err(error(
            "person_place_corridor",
            "corridor_xz",
            "corridor must fit entirely inside the actual floor rectangle",
        ));
    }
    let eye = world.camera.eye;
    let ceiling_bottom = world.meshes[1]
        .vertices
        .iter()
        .map(|v| v.position.y)
        .fold(f32::INFINITY, f32::min);
    if !all.contains([eye.x, eye.z]) || eye.y <= floor.y || eye.y >= ceiling_bottom {
        return Err(scope("the fixed camera eye must be inside the floor footprint and between the floor and ceiling"));
    }
    let ids = scene.objects.iter().map(|o| o.id.clone()).collect();
    Ok(Room {
        world,
        ids,
        floor,
        all,
    })
}

pub(super) fn run_with(
    args: &[String],
    before_link: impl FnOnce() -> Result<()>,
    #[cfg(all(test, feature = "desktop"))] observe: Option<&mut FrameObserver<'_>>,
) -> Result<String> {
    let args = Args::parse(args)?;
    let output = LocalLeaf::pin(args.out, "--out")?;
    output.check_new()?;
    let descriptors = DescriptorFiles::open()
        .map_err(|why| error("person_place_descriptor_support", COMMAND, why))?;
    let actor_leaf = LocalLeaf::pin(args.asset, "--asset")?;
    let shot_leaf = LocalLeaf::pin(args.shot, FLAG)?;
    let actor_input = actor_leaf.read_pinned(&descriptors, DIRECT_MAX_INPUT)?;
    let shot_input = shot_leaf.read_pinned(&descriptors, MAX_SHOT)?;
    let shot = Shot::parse(&shot_input.bytes)?;
    let translation = checked_translation(shot.actor_translation)?;
    let corridor = Bounds::checked(shot.corridor_xz)?;
    let walk = Walk::open(&actor_input.bytes)?;
    let scene: Scene =
        serde_json::from_str(shot.scene.get()).map_err(|why| error("invalid_json", FLAG, why))?;
    let Room {
        world,
        ids,
        floor,
        all,
    } = stage(&scene, shot.floor_id, shot.floor_y, shot.corridor_xz)?;
    let (camera, light) = (world.camera, world.light);
    let static_meshes = world.meshes.len();
    let (frames, bytes) = publish_walk(
        &walk,
        RenderShot {
            world,
            translation,
            guard: FrameGuard {
                all,
                corridor,
                floor: floor.y,
                static_meshes,
                source_flag: FLAG,
                bounds_failure: "actor geometry leaves the admitted room floor",
            },
        },
        &output,
        &descriptors,
        || {
            before_link()?;
            actor_leaf
                .verify_snapshot(
                    &actor_input.file,
                    actor_input.stamp,
                    actor_input.bytes.len(),
                )
                .map_err(|_| actor_leaf.changed())?;
            shot_leaf
                .verify_snapshot(&shot_input.file, shot_input.stamp, shot_input.bytes.len())
                .map_err(|_| shot_leaf.changed())
        },
        #[cfg(all(test, feature = "desktop"))]
        observe,
    )?;
    Ok(json!({
        "ok":true, "command":COMMAND, "scope":"r2_bo_travel_indoor_box_v2",
        "backend":"software", "animation":"Walk", "camera":camera, "light":light,
        "actor_translation":translation.words(), "floor_id":FLOOR_ID, "floor_y":floor.y,
        "floor_bounds_xz":floor.xz, "room_object_ids":ids,
        "width":WIDTH, "height":HEIGHT, "fps":FPS, "plays":1,
        "frames":frames.intervals.len(), "authored_end_seconds":walk.end,
        "times_seconds":walk.times, "intervals":frames.intervals,
        "support_clearance_m":frames.support_clearance_m,
        "packets":[], "atlas_opened":false, "atlas_startup_header_bytes":0,
        "atlas_positioned_reads":0, "atlas_logical_bytes":0,
        "meshes":{"room":static_meshes,"actor":ACTOR},
        "render_world_draws":FRAMES, "renderers":1, "output_bytes":bytes, "out":args.out
    })
    .to_string())
}
