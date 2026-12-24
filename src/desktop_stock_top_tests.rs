//! Committed stock owner, exact held keys, and actual CPU raster. No display.
use super::super::{
    preview::StockTopSample,
    stock_loop::StockTransportAction,
    stock_top::{
        finish_stock_pump, keeps_stock_frame, restore_stock_frame, tick_stock, StockTopClicks,
        StockTopInput,
    },
    ui::{self, Screen},
};
use super::*;
use crate::{
    render::Renderer,
    rig::{Clip, HeldStockTopPose, StockTopLoop},
    scene::{Camera, Mesh, Scene, Vertex},
};
use glam::Vec3;
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

const ID: &str = "adult_manikin";
const SIZE: (u32, u32) = (80, 80);
const CANVAS: (u32, u32) = (900, 680);
const ORIGINAL: [f32; 3] = [0.055, 0.19, 0.26];
const BODY: usize = 1;
const TOP: usize = 2;
const NATIVE: (usize, usize) = (900, 680);

fn submit(clicks: &mut StockTopClicks, editor: &Editor, layout: &Layout, native: (usize, usize)) {
    clicks.submitted(layout.stock_top_chrome(&editor.state, native));
}

fn press(point: (usize, usize), native: (usize, usize)) -> StockTopInput {
    StockTopInput {
        down: Some(point),
        previous_left: false,
        mixed: false,
        native,
    }
}

fn authored() -> Value {
    let mut raw: Value =
        serde_json::from_str(include_str!("../examples/human.scene.json")).unwrap();
    raw["stock_athletic_top"] = json!({
        "actor": ID, "profile": "stock_athletic_top_v1", "base_color": ORIGINAL
    });
    raw
}

struct Scratch(PathBuf);
impl Scratch {
    fn authored() -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-stock-top-{}-{now}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("project.json"), authored().to_string()).unwrap();
        Self(path)
    }

    fn project(&self) -> PathBuf {
        self.0.join("project.json")
    }

    fn open(&self) -> Editor {
        let args = vec![
            "window".to_owned(),
            "--scene".to_owned(),
            self.project().to_str().unwrap().to_owned(),
        ];
        let opts = crate::Options::parse(&args).unwrap();
        let input = crate::window_input(&opts).expect("exact committed stock-top source must open");
        Editor::new(Document::from_window_input(input).unwrap())
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn explicit_committed_stock_top_opens_one_independent_retained_bind_mesh_without_idle() {
    let scratch = Scratch::authored();
    let mut editor = scratch.open();
    let plain = Editor::new(
        Document::new(
            Scene::parse(include_str!("../examples/human.scene.json")).unwrap(),
            None,
        )
        .unwrap(),
    );
    assert_eq!(editor.doc.world.meshes.len(), 3);
    assert_eq!(editor.doc.world.meshes[..TOP], plain.doc.world.meshes);
    let mesh = &editor.doc.world.meshes[TOP];
    assert_eq!(mesh.material.base_color, Vec3::from_array(ORIGINAL));
    assert_eq!(mesh.material.roughness, 0.88);
    assert_eq!(mesh.material.metallic, 0.);
    assert!(mesh.uv.is_empty() && mesh.paint.is_none() && mesh.normal_paint.is_none());
    // Read the issued interleaved fixture independently of the runtime reader.
    // Bind P/N and connectivity retain exact source rows; no weight is run
    // through either the GLB writer or the CPU body skinning path in this slice.
    let frozen = include_bytes!("../assets/stock-athletic-top.rzv");
    const HEAD: usize = 16;
    const STRIDE: usize = 44;
    const NV: usize = 1118;
    const NT: usize = 2060;
    let xyz = |b: &[u8], at: usize| -> Vec3 {
        Vec3::from_array(std::array::from_fn(|i| {
            let start = at + i * 4;
            f32::from_le_bytes(b[start..start + 4].try_into().unwrap())
        }))
    };
    assert_eq!(mesh.vertices.len(), NV);
    assert_eq!(mesh.indices.len(), 3 * NT);
    let (vertices, tail) = frozen[HEAD..HEAD + NV * STRIDE].as_chunks::<STRIDE>();
    assert!(tail.is_empty());
    for (row, actual) in vertices.iter().zip(&mesh.vertices) {
        assert_vertex_bits(
            *actual,
            Vertex {
                position: xyz(row, 0),
                normal: xyz(row, 12),
            },
        );
        let (weight_bytes, tail) = row[28..].as_chunks::<4>();
        assert!(tail.is_empty());
        let weights: f64 = weight_bytes
            .iter()
            .map(|w| f64::from(f32::from_le_bytes(*w)))
            .sum();
        assert!((weights - 1.).abs() < 2e-7 && row[24..28].iter().all(|&id| id < 163));
    }
    let (indices, tail) = frozen[HEAD + NV * STRIDE..].as_chunks::<2>();
    assert!(tail.is_empty());
    assert!(indices
        .iter()
        .map(|row| u32::from(u16::from_le_bytes(*row)))
        .eq(mesh.indices.iter().copied()));
    let original = editor.doc.world.meshes.clone();
    assert!(!editor.doc.preview.has_character() && editor.doc.preview.active_actor().is_none());
    for clip in [Clip::Idle, Clip::Walk, Clip::Run, Clip::Wave, Clip::Jaw] {
        editor.doc.preview.pose(&mut editor.doc.world, clip, 0.41);
    }
    assert_eq!(editor.doc.world.meshes, original);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}

fn render(r: &mut Renderer, editor: &Editor, eye: Vec3) -> (Camera, Vec<u32>) {
    let camera = Camera {
        eye,
        target: Vec3::new(0., 1.27, -0.07),
        fov_y_deg: 34.,
    };
    let pixels = r
        .render(&editor.doc.world, &camera, SIZE.0, SIZE.1)
        .unwrap();
    (camera, pixels.to_vec())
}

fn paint(editor: &Editor, camera: &Camera, viewport: &[u32]) -> Vec<u32> {
    let layout = editor.layout(CANVAS);
    let mut frame = vec![0; (CANVAS.0 * CANVAS.1) as usize];
    ui::paint(
        &mut frame,
        &Screen {
            layout: &layout,
            state: &editor.state,
            doc: &editor.doc,
            camera,
            viewport,
            viewport_size: SIZE,
            stats: "",
            animation: None,
            terrain_live: false,
            terrain_text: None,
            anchor_overlay: None,
        },
    );
    frame
}

fn assert_vertex_bits(a: Vertex, b: Vertex) {
    assert_eq!(
        a.position.to_array().map(f32::to_bits),
        b.position.to_array().map(f32::to_bits)
    );
    assert_eq!(
        a.normal.to_array().map(f32::to_bits),
        b.normal.to_array().map(f32::to_bits)
    );
}

fn assert_geometry(a: &Mesh, b: &Mesh) {
    assert_eq!(a.vertices.len(), b.vertices.len());
    for (&a, &b) in a.vertices.iter().zip(&b.vertices) {
        assert_vertex_bits(a, b);
    }
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.uv, b.uv);
}

#[test]
fn top_color_is_owner_only_local_in_two_actual_cpu_views_and_undoes_then_saves() {
    let scratch = Scratch::authored();
    let on_disk = std::fs::read(scratch.project()).unwrap();
    let mut editor = scratch.open();
    let body_before = editor.doc.world.meshes[BODY].clone();
    let prior_top = editor.doc.world.meshes[TOP].clone();
    assert!(editor
        .layout(CANVAS)
        .stock_top_swatches(&editor.state)
        .is_none());
    // The no-display test injects the runtime capability proved at native
    // Xlib window creation. Static bind itself does not need that capability.
    editor.state.static_add_input = true;
    let layout = editor.layout(CANVAS);
    let buttons = layout
        .stock_top_swatches(&editor.state)
        .expect("selected owner paints swatches");
    let color_rect = buttons[1].0;
    let hit = (
        color_rect.x + color_rect.w / 2,
        color_rect.y + color_rect.h / 2,
    );
    let action = layout
        .hit(hit, &editor.state, &editor.doc.scene.objects)
        .expect("painted Top color swatch shares its actual hit target");
    let rref = [Vec3::new(0.10, 1.32, 2.8), Vec3::new(-2.8, 1.32, 0.)];
    // Independent ray intersections on the issued R85 bind P/N asset:
    // front at full torso; side includes an already known backface at
    // (34,36), which the existing two-sided CPU viewport intentionally draws.
    let covered = [
        [(37, 36), (40, 42), (43, 45)],
        [(34, 36), (37, 45), (40, 49)],
    ];
    let body_pixel = (40, 22);
    let mut renderer = Renderer::new();
    let before = rref.map(|eye| render(&mut renderer, &editor, eye));
    let chrome_with_owner = paint(&editor, &before[0].0, &before[0].1);
    let swatch_pixel = chrome_with_owner[hit.1 * CANVAS.0 as usize + hit.0];
    assert_ne!(
        swatch_pixel, chrome_with_owner[0],
        "the real hit lies in a painted swatch"
    );
    let revision = editor.doc.view_revision();
    let ptr = |e: &Editor| {
        [BODY, TOP].map(|i| {
            (
                e.doc.world.meshes[i].vertices.as_ptr(),
                e.doc.world.meshes[i].indices.as_ptr(),
            )
        })
    };
    let fixed_buffers = ptr(&editor);

    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    let layout = editor.layout(CANVAS);
    assert!(layout.stock_top_swatches(&editor.state).is_none());
    assert_eq!(
        layout.hit(hit, &editor.state, &editor.doc.scene.objects),
        None
    );
    assert_ne!(
        paint(&editor, &before[0].0, &before[0].1),
        chrome_with_owner
    );
    let mut bad = Effects::default();
    editor.action(action, false, &layout, &mut bad);
    assert!(!bad.world && !editor.doc.can_undo());
    assert_eq!(editor.doc.world.meshes[TOP], prior_top);
    editor.action(Action::Select(0), false, &layout, &mut Effects::default());

    let layout = editor.layout(CANVAS);
    let mut clicks = StockTopClicks::default();
    submit(&mut clicks, &editor, &layout, NATIVE);
    submit(&mut clicks, &editor, &layout, NATIVE);
    let mut applied = Effects::default();
    clicks.apply(&mut editor, &layout, press(hit, NATIVE), &mut applied);
    assert!(applied.world && !applied.pose_target && editor.doc.dirty());
    assert_eq!(editor.doc.view_revision().1, revision.1 + 1);
    assert_eq!(ptr(&editor), fixed_buffers);
    assert_eq!(editor.doc.world.meshes[BODY], body_before);
    assert_geometry(&editor.doc.world.meshes[BODY], &body_before);
    assert_geometry(&editor.doc.world.meshes[TOP], &prior_top);
    let tint = editor.doc.world.meshes[TOP].material.base_color;
    assert_ne!(tint, prior_top.material.base_color);
    assert_eq!(std::fs::read(scratch.project()).unwrap(), on_disk);

    for i in 0..2 {
        let (camera, rgb) = render(&mut renderer, &editor, rref[i]);
        let old = &before[i].1;
        let pixel_index = |(x, y): (usize, usize)| y * SIZE.0 as usize + x;
        let probe = |xy| {
            renderer
                .probe_triangle(&editor.doc.world, &camera, SIZE, xy)
                .unwrap()
        };
        assert_eq!(probe(body_pixel).unwrap().mesh_index, BODY);
        assert_eq!(rgb[pixel_index(body_pixel)], old[pixel_index(body_pixel)]);
        for xy in covered[i] {
            assert_eq!(
                probe(xy).unwrap().mesh_index,
                TOP,
                "covered control {i}:{xy:?}"
            );
            assert_ne!(rgb[pixel_index(xy)], old[pixel_index(xy)]);
        }
        if i == 1 {
            let visible = probe((34, 36)).unwrap();
            let top = &editor.doc.world.meshes[TOP];
            let first = visible.triangle_index * 3;
            let [a, b, c] =
                std::array::from_fn(|k| top.vertices[top.indices[first + k] as usize].position);
            assert!(
                (b - a).cross(c - a).dot(camera.eye - a) < 0.,
                "CPU side view includes an actual backface"
            );
        }
        let mut changed = 0;
        for (at, (&a, &b)) in old.iter().zip(&rgb).enumerate() {
            if a != b {
                let (x, y) = (at % SIZE.0 as usize, at / SIZE.0 as usize);
                assert_eq!(
                    probe((x, y)).unwrap().mesh_index,
                    TOP,
                    "outside top: {i}:{x},{y}"
                );
                changed += 1;
            }
        }
        assert!(changed > covered[i].len());
    }

    editor.action(Action::Undo, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.world.meshes[TOP], prior_top);
    assert_eq!(editor.doc.view_revision(), revision);
    assert_eq!(ptr(&editor), fixed_buffers);
    assert!(!editor.doc.can_undo() && editor.doc.can_redo() && !editor.doc.dirty());
    editor.action(Action::Redo, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.world.meshes[TOP].material.base_color, tint);
    assert_eq!(ptr(&editor), fixed_buffers);
    editor.action(Action::Save, false, &layout, &mut Effects::default());
    let saved_bytes = std::fs::read(scratch.project()).unwrap();
    let disk: Value = serde_json::from_slice(&saved_bytes).unwrap();
    let stored: [f32; 3] =
        serde_json::from_value(disk["stock_athletic_top"]["base_color"].clone()).unwrap();
    assert_eq!(stored.map(f32::to_bits), tint.to_array().map(f32::to_bits));
    let saved = Scene::parse(std::str::from_utf8(&saved_bytes).unwrap()).unwrap();
    let original = Scene::parse(std::str::from_utf8(&on_disk).unwrap()).unwrap();
    assert_eq!(saved.objects, original.objects);
    assert_eq!(saved.camera, original.camera);
    assert_eq!(saved.light, original.light);
    let mut reopened = scratch.open();
    assert_eq!(reopened.doc.world.meshes, editor.doc.world.meshes);
    let reopened_color = reopened.doc.world.meshes[TOP].material.base_color;
    reopened.state.static_add_input = true;
    let current = reopened.layout(CANVAS);
    let moss = buttons[2].0;
    let mut stale = Effects::default();
    clicks.apply(
        &mut reopened,
        &current,
        press((moss.x + 2, moss.y + 2), NATIVE),
        &mut stale,
    );
    assert!(!stale.world && !reopened.doc.can_undo());
    assert_eq!(
        reopened.doc.world.meshes[TOP].material.base_color,
        reopened_color
    );
    assert!(!editor.doc.dirty());
}

#[test]
fn swatch_requires_recorded_down_on_exact_previously_submitted_chrome() {
    let scratch = Scratch::authored();
    let mut editor = scratch.open();
    let old = (1280, 512);
    let grown = (1280, 552);
    let clay = (155, 502);
    let prior_mesh = editor.doc.world.meshes[TOP].clone();
    let original_revision = editor.doc.view_revision();
    assert!(editor
        .layout(grown)
        .stock_top_swatches(&editor.state)
        .is_none());
    assert_eq!(editor.doc.world.meshes[TOP], prior_mesh);
    editor.state.static_add_input = true;
    let hidden = editor.layout(old);
    assert!(hidden
        .stock_top_chrome(&editor.state, (1280, 512))
        .is_none());
    let layout = editor.layout(grown);
    let native = (1280, 552);
    let hit = layout
        .hit(clay, &editor.state, &editor.doc.scene.objects)
        .unwrap();
    assert!(matches!(hit, Action::StockTopColor(_)));
    let mut clicks = StockTopClicks::default();
    submit(&mut clicks, &editor, &hidden, (1280, 512));
    submit(&mut clicks, &editor, &hidden, (1280, 512));

    let mut e = Effects::default();
    clicks.apply(&mut editor, &layout, press(clay, native), &mut e);
    assert!(
        !e.world,
        "a down on the old status strip cannot hit future chrome"
    );
    submit(&mut clicks, &editor, &layout, native);
    clicks.apply(&mut editor, &layout, press(clay, native), &mut e);
    assert!(
        !e.world,
        "queued input can predate the first new presentation"
    );
    submit(&mut clicks, &editor, &layout, native);

    // A sampled current cursor may show hit above, but that cannot supply
    // native origin. The actual down at (1,1) was off the swatch.
    for input in [
        StockTopInput {
            down: None,
            ..press(clay, native)
        },
        press((1, 1), native),
        StockTopInput {
            previous_left: true,
            ..press(clay, native)
        },
        StockTopInput {
            mixed: true,
            ..press(clay, native)
        },
        press(clay, (1280, 551)),
    ] {
        clicks.apply(&mut editor, &layout, input, &mut e);
        assert!(!e.world);
    }
    editor.action(hit, false, &layout, &mut e);
    assert!(
        !e.world,
        "generic UI signals cannot spoof the native origin"
    );
    editor.action(Action::Select(1), false, &layout, &mut e);
    let other_owner = editor.layout(grown);
    clicks.apply(&mut editor, &other_owner, press(clay, native), &mut e);
    assert!(!e.world && !editor.doc.can_undo());
    assert_eq!(editor.doc.world.meshes[TOP], prior_mesh);
    assert_eq!(editor.doc.view_revision(), original_revision);

    editor.action(Action::Select(0), false, &layout, &mut e);
    let layout = editor.layout(grown);
    // A reported focus/window transition invalidates the previous pair.
    clicks.submitted(None);
    clicks.apply(&mut editor, &layout, press(clay, native), &mut e);
    assert!(!e.world);
    submit(&mut clicks, &editor, &layout, native);
    submit(&mut clicks, &editor, &layout, native);
    clicks.apply(&mut editor, &layout, press(clay, native), &mut e);
    assert!(e.world && editor.doc.can_undo());
    assert_ne!(
        editor.doc.world.meshes[TOP].material.base_color,
        prior_mesh.material.base_color
    );
    assert_eq!(editor.doc.view_revision().1, original_revision.1 + 1);

    let current = editor.layout(grown);
    let moss = (188, 502);
    assert!(matches!(
        current.hit(moss, &editor.state, &editor.doc.scene.objects),
        Some(Action::StockTopColor(_))
    ));
    let after = editor.doc.world.meshes[TOP].material.base_color;
    let mut later = Effects::default();
    clicks.apply(&mut editor, &current, press(moss, native), &mut later);
    assert!(
        !later.world,
        "a later revision must publish its own swatch chrome"
    );
    assert_eq!(editor.doc.world.meshes[TOP].material.base_color, after);
}

#[test]
fn dressed_ownership_scope_and_legacy_generation_fail_closed() {
    let raw = authored();
    let attempt = |value: &Value| Scene::parse(&value.to_string()).unwrap_err().code;
    for (field, value) in [
        ("actor", json!("studio_ground")),
        ("profile", json!("unknown")),
        ("base_color", json!([1.01, 0.2, 0.2])),
    ] {
        let mut bad = raw.clone();
        bad["stock_athletic_top"][field] = value;
        assert!(
            matches!(
                attempt(&bad),
                "stock_top_owner" | "invalid_json" | "invalid_color"
            ),
            "{field}"
        );
    }
    let mut bad = raw.clone();
    bad["stock_athletic_top"] = Value::Null;
    assert_eq!(attempt(&bad), "invalid_json");
    bad = raw.clone();
    bad["objects"][0]["geometry"]["height"] = json!(1.77);
    assert_eq!(attempt(&bad), "stock_top_owner");
    bad = raw.clone();
    bad["objects"][0]["position"] = json!([0., 0.01, 0.]);
    assert_eq!(attempt(&bad), "stock_top_owner");
    bad = raw.clone();
    let mut other = bad["objects"][0].clone();
    other["id"] = json!("extra");
    bad["objects"].as_array_mut().unwrap().push(other);
    assert_eq!(attempt(&bad), "stock_top_owner");
    let mut scene = Scene::parse(&raw.to_string()).unwrap();
    let original = scene.clone();
    assert_eq!(
        scene.generate().unwrap_err().code,
        "stock_top_editor_required"
    );
    assert_eq!(
        scene
            .apply_json(
                &json!({
                    "version": 1, "commands":[{"op":"delete_object","id":ID}]
                })
                .to_string()
            )
            .unwrap_err()
            .code,
        "stock_top_owner"
    );
    assert_eq!(scene, original);
}

#[test]
fn held_walk_key_40_is_a_real_owner_inspector_action_and_reposes_the_pair() {
    let scratch = Scratch::authored();
    let old_bytes = std::fs::read(scratch.project()).unwrap();
    let mut editor = scratch.open();
    let mut renderer = Renderer::new();
    let (camera, initial_rgb) = render(&mut renderer, &editor, Vec3::new(0.10, 1.32, 2.8));
    // Contract: full-width (276 px) inspector, the authored stock human is
    // selected with two object rows. Below the known tint swatches at y494
    // and an explicit Held pose label, the middle key owns this live pixel.
    let walk = (120, 560);
    assert!(editor
        .layout(CANVAS)
        .hit(walk, &editor.state, &editor.doc.scene.objects)
        .is_none());
    let original_chrome = paint(&editor, &camera, &initial_rgb);
    editor.state.static_add_input = true;
    let layout = editor.layout(CANVAS);
    let swatches = layout.stock_top_swatches(&editor.state).unwrap();
    assert_eq!(swatches[0].0.y, 494, "real R86 stock owner/chrome opened");
    assert!(
        layout
            .hit(walk, &editor.state, &editor.doc.scene.objects)
            .is_some(),
        "no Walk key 40 inspector action on the exact stock owner"
    );
    assert!(
        layout.preview_hit(walk).is_none(),
        "not the general timeline"
    );
    let current_chrome = paint(&editor, &camera, &initial_rgb);
    let pixel = walk.1 * CANVAS.0 as usize + walk.0;
    assert_ne!(current_chrome[pixel], original_chrome[pixel]);
    let bind = editor.doc.world.meshes.clone();
    let initial_revision = editor.doc.view_revision();
    let mut clicks = StockTopClicks::default();
    let mut effects = Effects::default();
    submit(&mut clicks, &editor, &layout, NATIVE);
    clicks.apply(&mut editor, &layout, press(walk, NATIVE), &mut effects);
    assert!(!effects.world, "one submission is not a current receipt");
    submit(&mut clicks, &editor, &layout, NATIVE);
    clicks.apply(&mut editor, &layout, press(walk, NATIVE), &mut effects);
    assert!(effects.world && !effects.pose_target);
    assert_ne!(editor.doc.world.meshes[BODY].vertices, bind[BODY].vertices);
    assert_ne!(editor.doc.world.meshes[TOP].vertices, bind[TOP].vertices);
    assert_eq!(editor.doc.world.meshes[0], bind[0]);
    let (_, held_rgb) = render(&mut renderer, &editor, camera.eye);
    assert_ne!(held_rgb, initial_rgb);
    assert_eq!(editor.doc.view_revision(), initial_revision);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    assert!(!editor.doc.preview.has_character());
    assert_eq!(std::fs::read(scratch.project()).unwrap(), old_bytes);
}

const BIND_PICK: (usize, usize) = (40, 560);
const WALK_PICK: (usize, usize) = (120, 560);
const RUN_PICK: (usize, usize) = (216, 560);
const HELD_EYES: [Vec3; 2] = [Vec3::new(0.10, 1.32, 2.8), Vec3::new(-2.08, 1.32, 1.83)];

fn present_and_press(
    clicks: &mut StockTopClicks,
    r: &mut Renderer,
    editor: &mut Editor,
    xy: (usize, usize),
) -> Effects {
    // A no-display witness feeds the real reducer only after real paint of its
    // geometry. Native window opening and native input aren't emulated.
    let (camera, rgb) = render(r, editor, HELD_EYES[0]);
    let layout = editor.layout(CANVAS);
    let frame = layout
        .stock_top_chrome(&editor.state, NATIVE)
        .unwrap()
        .require_held_raster(editor.doc.preview.stock_top_view());
    let painted = paint(editor, &camera, &rgb);
    assert_ne!(painted[xy.1 * CANVAS.0 as usize + xy.0], painted[0]);
    clicks.submitted(Some(frame));
    clicks.submitted(Some(frame));
    let mut effects = Effects::default();
    clicks.apply(editor, &layout, press(xy, NATIVE), &mut effects);
    effects
}

fn check_landmarks(editor: &Editor, clip: HeldStockTopPose) {
    // Independent float64 replay of actual R85 emitted GLB weights, bind
    // matrices, and exact selected channels. Both vertices even distinguish
    // the neighboring keys (>=7.7 mm body; >=4.4 mm top).
    let expected: [[f64; 6]; 2] = match clip {
        HeldStockTopPose::Walk40 => [
            [
                -0.136_882_02,
                0.134_376_39,
                0.109_889_72,
                -0.846_978_84,
                -0.058_783_35,
                0.528_366_74,
            ],
            [
                0.103_622_496,
                1.356_642_2,
                -0.174_630_73,
                -0.039_745_774,
                0.133_096_52,
                -0.990_305_8,
            ],
        ],
        HeldStockTopPose::Run45 => [
            [
                -0.117_012_48,
                0.168_694_33,
                -0.422_674_98,
                -0.854_992_3,
                -0.200_885_12,
                0.478_156_18,
            ],
            [
                0.110_649_08,
                1.405_954_4,
                -0.114_645_39,
                -0.017_361_721,
                0.247_205,
                -0.968_807_64,
            ],
        ],
        HeldStockTopPose::Bind => unreachable!("true bind is compared bit for bit"),
    };
    assert_eq!(
        editor.doc.preview.stock_top_view().unwrap().sample.held(),
        Some(clip)
    );
    for (((slot, i), want), label) in [(BODY, 4828), (TOP, 949)]
        .into_iter()
        .zip(expected)
        .zip(["body", "top"])
    {
        let vertex = editor.doc.world.meshes[slot].vertices[i];
        let actual = [vertex.position.as_dvec3(), vertex.normal.as_dvec3()];
        let [px, py, pz, nx, ny, nz] = want;
        for (a, b) in actual
            .into_iter()
            .zip([glam::DVec3::new(px, py, pz), glam::DVec3::new(nx, ny, nz)])
        {
            assert!(
                (a - b).abs().max_element() < 2e-5,
                "{clip:?}, {label}, {a:?} vs {b:?}"
            );
        }
    }
}

type ProbeControl = ((usize, usize), usize, usize, f64);
type DepthWitness = (usize, usize, [u64; 3], u64);
type RasterWitness = (Camera, Vec<u32>, [DepthWitness; 3]);

const WALK_PROBES: [[ProbeControl; 3]; 2] = [
    [
        ((41, 24), BODY, 22642, 2.74272),
        ((40, 41), TOP, 556, 2.73864),
        ((43, 45), TOP, 377, 2.73247),
    ],
    [
        ((40, 20), BODY, 1368, 2.72154),
        ((43, 45), TOP, 351, 2.68020),
        ((38, 50), TOP, 144, 2.64574),
    ],
];
const RUN_PROBES: [[ProbeControl; 3]; 2] = [
    [
        ((40, 20), BODY, 22884, 2.65719),
        ((40, 41), TOP, 508, 2.69368),
        ((43, 45), TOP, 329, 2.70357),
    ],
    [
        ((40, 20), BODY, 10784, 2.69466),
        ((43, 45), TOP, 297, 2.64082),
        ((38, 50), TOP, 96, 2.63701),
    ],
];

fn checked_held_raster(
    render_state: &mut Renderer,
    editor: &Editor,
    camera_index: usize,
    probes: [ProbeControl; 3],
) -> RasterWitness {
    let (cam, image) = render(render_state, editor, HELD_EYES[camera_index]);
    let forward = (cam.target - cam.eye).as_dvec3().normalize();
    let guard = probes.map(|(xy, slot, tri, depth)| {
        // Probe must match the Renderer depth witness; actual geometry
        // independently reproduces the f64 camera-space depth/triangle.
        let h = render_state
            .probe_triangle(&editor.doc.world, &cam, SIZE, xy)
            .unwrap()
            .unwrap();
        assert_eq!((h.mesh_index, h.triangle_index), (slot, tri), "{xy:?}");
        let mesh = &editor.doc.world.meshes[h.mesh_index];
        let at = h.triangle_index * 3;
        let p: glam::DVec3 = (0..3)
            .map(|j| {
                mesh.vertices[mesh.indices[at + j] as usize]
                    .position
                    .as_dvec3()
                    * h.barycentric[j]
            })
            .sum();
        let actual_depth = forward.dot(p - cam.eye.as_dvec3());
        assert!(
            (actual_depth - depth).abs() < 8e-5,
            "{xy:?} at {actual_depth}"
        );
        (
            h.mesh_index,
            h.triangle_index,
            h.barycentric.map(f64::to_bits),
            actual_depth.to_bits(),
        )
    });
    (cam, image, guard)
}

#[test]
fn held_walk_run_walk_exact_bind_and_tint_history_keep_two_live_meshes() {
    let scratch = Scratch::authored();
    let on_disk = std::fs::read(scratch.project()).unwrap();
    let mut editor = scratch.open();
    editor.state.static_add_input = true;
    let mut renderer = Renderer::new();
    let mut clicks = StockTopClicks::default();
    let untouched = editor.doc.world.meshes.clone();
    let start_revision = editor.doc.view_revision();
    let base_cache = editor.doc.preview.memory_bytes();
    let pointers = |ed: &Editor| {
        [BODY, TOP].map(|i| {
            let mesh = &ed.doc.world.meshes[i];
            (mesh.vertices.as_ptr(), mesh.indices.as_ptr())
        })
    };
    let fixed = pointers(&editor);
    assert!(!present_and_press(&mut clicks, &mut renderer, &mut editor, BIND_PICK).world);
    assert_eq!(base_cache, editor.doc.preview.memory_bytes());

    assert!(present_and_press(&mut clicks, &mut renderer, &mut editor, WALK_PICK).world);
    check_landmarks(&editor, HeldStockTopPose::Walk40);
    let first_walk = editor.doc.world.meshes.clone();
    let held_cache = editor.doc.preview.memory_bytes();
    assert!(held_cache > base_cache);
    let walk_frames = std::array::from_fn::<_, 2, _>(|i| {
        checked_held_raster(&mut renderer, &editor, i, WALK_PROBES[i]).1
    });
    assert!(present_and_press(&mut clicks, &mut renderer, &mut editor, RUN_PICK).world);
    check_landmarks(&editor, HeldStockTopPose::Run45);
    let first_run = editor.doc.world.meshes.clone();
    assert_eq!(editor.doc.view_revision(), start_revision);
    assert!(!editor.doc.can_undo() && !editor.doc.dirty());
    assert!(!editor.doc.preview.has_character());
    assert_eq!(fixed, pointers(&editor));
    assert_eq!(held_cache, editor.doc.preview.memory_bytes());
    assert_eq!(editor.doc.world.meshes[0], untouched[0]);
    assert_eq!(
        editor.doc.world.meshes[BODY].material,
        untouched[BODY].material
    );
    assert_eq!(
        editor.doc.world.meshes[TOP].material,
        untouched[TOP].material
    );

    let before = std::array::from_fn::<_, 2, _>(|i| {
        checked_held_raster(&mut renderer, &editor, i, RUN_PROBES[i])
    });
    let clay = (155, 502);
    assert!(present_and_press(&mut clicks, &mut renderer, &mut editor, clay).world);
    let tint = editor.doc.world.meshes[TOP].material.base_color;
    assert_ne!(tint, untouched[TOP].material.base_color);
    assert_eq!(editor.doc.world.meshes[BODY], first_run[BODY]);
    assert_geometry(&editor.doc.world.meshes[TOP], &first_run[TOP]);
    for i in 0..2 {
        let (cam, rgb, guards) = checked_held_raster(&mut renderer, &editor, i, RUN_PROBES[i]);
        let same_pose_rgb = &before[i].1;
        assert_eq!(
            guards, before[i].2,
            "same real depth/triangle witnesses before tint"
        );
        assert_ne!(
            walk_frames[i], *same_pose_rgb,
            "actual CPU key changes visibility or shading"
        );
        let index = |(x, y)| y * SIZE.0 as usize + x;
        let safe_body = RUN_PROBES[i][0].0;
        let known_top = RUN_PROBES[i][1].0;
        assert_eq!(rgb[index(safe_body)], same_pose_rgb[index(safe_body)]);
        assert_ne!(rgb[index(known_top)], same_pose_rgb[index(known_top)]);
        assert_eq!(rgb[0], same_pose_rgb[0], "left sky control");
        let mut changed = 0;
        for (at, (&a, &b)) in rgb.iter().zip(same_pose_rgb).enumerate() {
            if a != b {
                let xy = (at % SIZE.0 as usize, at / SIZE.0 as usize);
                assert_eq!(
                    renderer
                        .probe_triangle(&editor.doc.world, &cam, SIZE, xy)
                        .unwrap()
                        .unwrap()
                        .mesh_index,
                    TOP,
                    "tint changed a non-garment pixel on view {i} {xy:?}",
                );
                changed += 1;
            }
        }
        assert!(changed >= 8, "only stable garment pixels change");
    }
    let tint_revision = editor.doc.view_revision();
    assert_eq!(tint_revision.1, start_revision.1 + 1);
    let saved_view = editor.doc.preview.stock_top_view();
    assert_eq!(std::fs::read(scratch.project()).unwrap(), on_disk);
    let layout = editor.layout(CANVAS);
    editor.action(Action::Undo, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.preview.stock_top_view(), saved_view);
    assert_eq!(editor.doc.world.meshes, first_run);
    assert_eq!(editor.doc.view_revision(), start_revision);
    assert!(editor.doc.can_redo() && !editor.doc.dirty());
    editor.action(Action::Redo, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.preview.stock_top_view(), saved_view);
    assert_eq!(editor.doc.world.meshes[TOP].material.base_color, tint);
    assert_geometry(&editor.doc.world.meshes[TOP], &first_run[TOP]);
    assert_eq!(editor.doc.view_revision(), tint_revision);

    assert!(present_and_press(&mut clicks, &mut renderer, &mut editor, WALK_PICK).world);
    check_landmarks(&editor, HeldStockTopPose::Walk40);
    assert_geometry(&editor.doc.world.meshes[BODY], &first_walk[BODY]);
    assert_geometry(&editor.doc.world.meshes[TOP], &first_walk[TOP]);
    assert_eq!(editor.doc.world.meshes[TOP].material.base_color, tint);
    assert!(present_and_press(&mut clicks, &mut renderer, &mut editor, BIND_PICK).world);
    assert_eq!(
        editor.doc.preview.stock_top_view().unwrap().sample,
        StockTopSample::Bind
    );
    assert_geometry(&editor.doc.world.meshes[BODY], &untouched[BODY]);
    assert_geometry(&editor.doc.world.meshes[TOP], &untouched[TOP]);
    assert_eq!(editor.doc.world.meshes[TOP].material.base_color, tint);
    assert!(present_and_press(&mut clicks, &mut renderer, &mut editor, RUN_PICK).world);
    assert!(editor.doc.can_undo() && editor.doc.dirty());
    assert_eq!(editor.doc.view_revision(), tint_revision);
    assert_eq!(fixed, pointers(&editor));
    assert_eq!(held_cache, editor.doc.preview.memory_bytes());

    editor.action(Action::Save, false, &layout, &mut Effects::default());
    let saved = std::fs::read(scratch.project()).unwrap();
    let mut expected = Scene::parse(std::str::from_utf8(&on_disk).unwrap()).unwrap();
    expected.stock_athletic_top.as_mut().unwrap().base_color = tint;
    assert_eq!(
        Scene::parse(std::str::from_utf8(&saved).unwrap()).unwrap(),
        expected
    );
    let raw: Value = serde_json::from_slice(&saved).unwrap();
    assert_eq!(raw["stock_athletic_top"].as_object().unwrap().len(), 3);
    assert!(!editor.doc.dirty());
    check_landmarks(&editor, HeldStockTopPose::Run45);
    let reopened = scratch.open();
    assert_geometry(&reopened.doc.world.meshes[BODY], &untouched[BODY]);
    assert_geometry(&reopened.doc.world.meshes[TOP], &untouched[TOP]);
    assert_eq!(reopened.doc.world.meshes[TOP].material.base_color, tint);
    assert_eq!(
        reopened.doc.preview.stock_top_view().unwrap().sample,
        StockTopSample::Bind
    );
    assert_eq!(reopened.doc.preview.memory_bytes(), base_cache);
    assert!(!reopened.doc.dirty() && !reopened.doc.can_undo());
}

#[test]
fn held_pose_rejects_stale_or_unpresented_native_receipts_and_wrong_slots() {
    let scratch = Scratch::authored();
    let mut editor = scratch.open();
    editor.state.static_add_input = true;
    let mut clicks = StockTopClicks::default();
    let before = editor.doc.world.meshes.clone();
    let first_view = editor.doc.preview.stock_top_view();
    let revision = editor.doc.view_revision();
    let layout = editor.layout(CANVAS);
    let captured = layout.stock_top_chrome(&editor.state, NATIVE).unwrap();

    let untouched =
        |clicks: &StockTopClicks, editor: &mut Editor, l: &Layout, input: StockTopInput| {
            let mut e = Effects::default();
            clicks.apply(editor, l, input, &mut e);
            assert!(!e.world && !e.pose_target && !editor.doc.dirty());
            assert_eq!(editor.doc.world.meshes, before);
        };
    let genuine = || press(WALK_PICK, NATIVE);
    let unsupported = captured.require_held_raster(None);
    assert!(unsupported.held.is_none() && captured.held.is_some());
    clicks.submitted(Some(unsupported));
    clicks.submitted(Some(unsupported));
    untouched(&clicks, &mut editor, &layout, genuine());
    clicks.submitted(Some(captured));
    clicks.submitted(Some(captured));

    let direct = layout
        .hit(WALK_PICK, &editor.state, &editor.doc.scene.objects)
        .unwrap();
    assert_eq!(direct, Action::StockTopPose(HeldStockTopPose::Walk40));
    editor.action(direct, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.world.meshes, before);
    untouched(
        &clicks,
        &mut editor,
        &layout,
        StockTopInput {
            down: None,
            ..genuine()
        },
    );
    untouched(
        &clicks,
        &mut editor,
        &layout,
        StockTopInput {
            previous_left: true,
            ..genuine()
        },
    );
    untouched(
        &clicks,
        &mut editor,
        &layout,
        StockTopInput {
            mixed: true,
            ..genuine()
        },
    );
    editor.state.help = true;
    untouched(&clicks, &mut editor, &layout, genuine());
    editor.state.help = false;
    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    untouched(&clicks, &mut editor, &layout, genuine());
    editor.action(Action::Select(0), false, &layout, &mut Effects::default());
    editor.state.static_add_input = false;
    untouched(&clicks, &mut editor, &layout, genuine());
    editor.state.static_add_input = true;
    clicks.submitted(None); // Observed native focus/window loss.
    clicks.submitted(Some(captured));
    untouched(&clicks, &mut editor, &layout, genuine());

    let old_native = (1280, 552);
    let resized_native = (1280, 620);
    let small = editor.layout((old_native.0 as u32, old_native.1 as u32));
    let large = editor.layout((resized_native.0 as u32, resized_native.1 as u32));
    let old_chrome = small.stock_top_chrome(&editor.state, old_native).unwrap();
    assert!(old_chrome.held.is_none());
    assert_eq!(
        large.hit(WALK_PICK, &editor.state, &editor.doc.scene.objects),
        Some(Action::StockTopPose(HeldStockTopPose::Walk40))
    );
    clicks.submitted(Some(old_chrome));
    clicks.submitted(Some(old_chrome));
    untouched(
        &clicks,
        &mut editor,
        &large,
        press(WALK_PICK, resized_native),
    );

    clicks.submitted(Some(captured));
    clicks.submitted(Some(captured));
    // Same persisted revision/owner/indices after Undo, but never the same
    // retained preview. Do not infer its identity from revision alone.
    assert!(editor.doc.add_primitive(0, false).is_ok());
    assert!(editor.doc.undo().unwrap());
    assert_eq!(editor.doc.view_revision(), revision);
    assert_ne!(editor.doc.preview.stock_top_view(), first_view);
    let latest = editor.layout(CANVAS);
    untouched(&clicks, &mut editor, &latest, genuine());
    let stale_raster = latest
        .stock_top_chrome(&editor.state, NATIVE)
        .unwrap()
        .require_held_raster(first_view);
    assert!(stale_raster.held.is_none());
    clicks.submitted(Some(stale_raster));
    clicks.submitted(Some(stale_raster));
    untouched(&clicks, &mut editor, &latest, genuine());

    let now = latest.stock_top_chrome(&editor.state, NATIVE).unwrap();
    clicks.submitted(Some(now));
    clicks.submitted(Some(now));
    let mut reopened = scratch.open();
    reopened.state.static_add_input = true;
    let reopened_layout = reopened.layout(CANVAS);
    untouched(&clicks, &mut reopened, &reopened_layout, genuine());

    editor.doc.world.meshes[TOP].indices.swap(0, 1);
    let corrupted = editor.doc.world.meshes.clone();
    let view = editor.doc.preview.stock_top_view();
    let mut effects = Effects::default();
    clicks.apply(&mut editor, &latest, genuine(), &mut effects);
    assert!(!effects.world && effects.chrome && editor.state.status.error);
    assert_eq!(editor.doc.world.meshes, corrupted);
    assert_eq!(editor.doc.preview.stock_top_view(), view);
    assert_eq!(editor.doc.view_revision(), revision);
}

#[test]
fn stock_play_walk_has_a_real_separate_owner_inspector_hit_and_paint() {
    let scratch = Scratch::authored();
    let mut editor = scratch.open();
    let mut renderer = Renderer::new();
    let (camera, rgb) = render(&mut renderer, &editor, HELD_EYES[0]);
    let old_revision = editor.doc.view_revision();
    let bind = editor.doc.world.meshes.clone();
    // 900x680 client: exact issued two-row owner with "Held pose" at y548,
    // transport below it, left Play Walk button [14,94)x[602,626).
    let play_walk = (54, 614);
    let unknown = editor.layout(CANVAS);
    assert!(unknown
        .hit(play_walk, &editor.state, &editor.doc.scene.objects)
        .is_none());
    assert!(unknown.preview_hit(play_walk).is_none());
    let before = paint(&editor, &camera, &rgb);

    editor.state.static_add_input = true;
    let layout = editor.layout(CANVAS);
    assert_eq!(
        layout.hit(WALK_PICK, &editor.state, &editor.doc.scene.objects),
        Some(Action::StockTopPose(HeldStockTopPose::Walk40)),
        "the real issued R87 held Walk button is already present"
    );
    let action = layout
        .hit(play_walk, &editor.state, &editor.doc.scene.objects)
        .expect("no separate Play Walk inspector action on the known R87 stock owner");
    assert!(!matches!(
        action,
        Action::StockTopPose(_) | Action::StockTopColor(_)
    ));
    assert!(
        layout.preview_hit(play_walk).is_none(),
        "not the ordinary timeline"
    );
    let after = paint(&editor, &camera, &rgb);
    let pix = play_walk.1 * CANVAS.0 as usize + play_walk.0;
    assert_ne!(
        before[pix], after[pix],
        "the same actual button pixel is painted"
    );
    editor.action(action, false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.world.meshes, bind, "generic actions cannot play");
    assert_eq!(editor.doc.view_revision(), old_revision);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}

const PLAY_WALK: (usize, usize) = (54, 614);
const PLAY_RUN: (usize, usize) = (142, 614);
const PAUSE_STOCK: (usize, usize) = (228, 614);

fn issue_stock_frame(
    clicks: &mut StockTopClicks,
    renderer: &mut Renderer,
    editor: &Editor,
) -> Vec<u32> {
    let (camera, rgb) = render(renderer, editor, HELD_EYES[0]);
    let layout = editor.layout(CANVAS);
    let reported = layout
        .stock_top_chrome(&editor.state, NATIVE)
        .unwrap()
        .require_held_raster(editor.doc.preview.stock_top_view());
    let composed = paint(editor, &camera, &rgb);
    clicks.submitted(Some(reported));
    composed
}

fn transport_click(
    clicks: &StockTopClicks,
    editor: &mut Editor,
    xy: (usize, usize),
    now: Instant,
) -> Effects {
    let layout = editor.layout(CANVAS);
    let mut effects = Effects::default();
    clicks.apply_transport(editor, &layout, press(xy, NATIVE), now, &mut effects);
    effects
}

fn current_stock_key(editor: &Editor, kind: StockTopLoop, index: usize) {
    let StockTopSample::Key(key) = editor.doc.preview.stock_top_view().unwrap().sample else {
        panic!("expected an actual authored key, not Bind");
    };
    assert_eq!((key.loop_kind(), key.index()), (kind, index));
}

fn sample_columns(editor: &Editor, expect: [[f64; 6]; 2]) {
    for ((slot, i), want) in [(BODY, 4828), (TOP, 949)].into_iter().zip(expect) {
        let v = editor.doc.world.meshes[slot].vertices[i];
        for (actual, expected) in [v.position, v.normal]
            .into_iter()
            .flat_map(|xyz| xyz.to_array())
            .map(f64::from)
            .zip(want)
        {
            assert!(
                (actual - expected).abs() < 2e-5,
                "{slot}:{i}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn stock_loop_real_raster_selects_wall_clock_keys_once_and_can_pause_across_two_keys() {
    let scratch = Scratch::authored();
    let old_bytes = std::fs::read(scratch.project()).unwrap();
    let mut editor = scratch.open();
    editor.state.static_add_input = true;
    let old_revision = editor.doc.view_revision();
    let bind = editor.doc.world.meshes.clone();
    let pointers = |e: &Editor| {
        [BODY, TOP].map(|i| {
            let m = &e.doc.world.meshes[i];
            (m.vertices.as_ptr(), m.indices.as_ptr())
        })
    };
    let fixed = pointers(&editor);
    let mut clicks = StockTopClicks::default();
    let mut renderer = Renderer::new();
    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    let mut last_screen = issue_stock_frame(&mut clicks, &mut renderer, &editor);
    let origin = Instant::now();
    assert!(transport_click(&clicks, &mut editor, PLAY_WALK, origin).stock_transport);
    assert!(!editor.doc.preview.has_character());

    // Independently parsed GLB timestamp table (not key/FPS), preserving the
    // exact 1.139999985... s f32 period; append one optional key per wake.
    let walk: [(u64, Option<usize>); 10] = [
        (0, Some(0)),
        (33_333_333, None),
        (34_000_000, Some(2)),
        (34_000_001, None),
        (68_000_000, Some(4)),
        (410_000_000, Some(24)),
        (661_000_000, Some(40)),
        (1_105_000_000, Some(66)),
        (1_140_000_000, Some(0)),
        (1_174_000_000, Some(2)),
    ];
    let mut first = None;
    let mut count = 0;
    for (ns, expected) in walk {
        let before = editor.doc.preview.stock_top_view();
        let mut effects = Effects::default();
        let result = tick_stock(
            &mut editor,
            origin + Duration::from_nanos(ns),
            true,
            false,
            &mut effects,
        );
        assert_eq!(result.is_some(), expected.is_some());
        assert_eq!(effects.world, expected.is_some());
        if let Some(index) = expected {
            count += 1;
            current_stock_key(&editor, StockTopLoop::Walk, index);
            assert_ne!(editor.doc.preview.stock_top_view(), before);
            let new_screen = issue_stock_frame(&mut clicks, &mut renderer, &editor);
            assert_ne!(new_screen, last_screen);
            last_screen = new_screen;
            if index == 0 {
                if let Some(prior) = &first {
                    assert_geometry(&editor.doc.world.meshes[BODY], prior);
                } else {
                    first = Some(editor.doc.world.meshes[BODY].clone());
                    assert_ne!(editor.doc.world.meshes[BODY].vertices, bind[BODY].vertices);
                }
            }
            if index == 24 {
                sample_columns(
                    &editor,
                    [
                        [
                            -0.133285720,
                            0.231240286,
                            -0.007834998,
                            -0.830989083,
                            -0.251856390,
                            0.496009580,
                        ],
                        [
                            0.158321698,
                            1.368856997,
                            -0.164114895,
                            0.070088604,
                            0.126947680,
                            -0.989430075,
                        ],
                    ],
                );
            }
        } else {
            assert_eq!(editor.doc.preview.stock_top_view(), before);
        }
    }
    assert_eq!(count, 8);
    assert_eq!(pointers(&editor), fixed);
    let second = origin + Duration::from_secs(2);
    // The previous two actual submitted keys were Walk0 then Walk2 with
    // one unchanged transport. Using full held-pose equality would fail.
    assert!(transport_click(&clicks, &mut editor, PLAY_RUN, second).stock_transport);
    let run: [(u64, Option<usize>); 7] = [
        (0, Some(0)),
        (34_000_000, Some(2)),
        (300_000_000, Some(18)),
        (700_000_000, Some(42)),
        (744_000_000, Some(45)),
        (760_000_000, None),
        (780_000_000, Some(1)),
    ];
    for (ns, expected) in run {
        let result = tick_stock(
            &mut editor,
            second + Duration::from_nanos(ns),
            true,
            false,
            &mut Effects::default(),
        );
        assert_eq!(result.is_some(), expected.is_some());
        if let Some(index) = expected {
            current_stock_key(&editor, StockTopLoop::Run, index);
            issue_stock_frame(&mut clicks, &mut renderer, &editor);
            if index == 45 {
                for (i, probes) in RUN_PROBES.into_iter().enumerate() {
                    checked_held_raster(&mut renderer, &editor, i, probes);
                }
            }
        }
    }
    sample_columns(
        &editor,
        [
            [
                -0.114683322,
                0.175487133,
                -0.389473061,
                -0.845255656,
                -0.290663061,
                0.448394760,
            ],
            [
                0.123973962,
                1.405055900,
                -0.111143492,
                0.006361510,
                0.248965812,
                -0.968491381,
            ],
        ],
    );
    let last = editor.doc.world.meshes.clone();
    let visible_key = editor.doc.preview.stock_top_view();
    let same_after_cycle = second + Duration::from_millis(1540);
    let mut repeated = Effects::default();
    assert!(tick_stock(&mut editor, same_after_cycle, true, false, &mut repeated).is_none());
    assert!(!repeated.world);
    assert_eq!(editor.doc.preview.stock_top_view(), visible_key);
    let elapsed = second + Duration::from_millis(1600);
    assert!(!transport_click(&clicks, &mut editor, PLAY_RUN, elapsed).stock_transport);
    let layout = editor.layout(CANVAS);
    assert!(layout
        .hit(BIND_PICK, &editor.state, &editor.doc.scene.objects)
        .is_none());
    assert!(transport_click(&clicks, &mut editor, PAUSE_STOCK, elapsed).stock_transport);
    assert!(!editor.doc.preview.stock_playing());
    assert_eq!(editor.doc.preview.stock_top_view(), visible_key);
    assert_eq!(editor.doc.world.meshes, last);
    assert!(tick_stock(
        &mut editor,
        elapsed + Duration::from_secs(20),
        true,
        false,
        &mut Effects::default(),
    )
    .is_none());
    assert_eq!(editor.doc.world.meshes, last);
    assert!(present_and_press(&mut clicks, &mut renderer, &mut editor, BIND_PICK).world);
    assert_geometry(&editor.doc.world.meshes[BODY], &bind[BODY]);
    assert_geometry(&editor.doc.world.meshes[TOP], &bind[TOP]);
    assert_eq!(pointers(&editor), fixed);
    assert_eq!(editor.doc.view_revision(), old_revision);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    assert_eq!(std::fs::read(scratch.project()).unwrap(), old_bytes);
}

#[test]
fn stock_loop_edited_tint_and_disk_save_use_the_current_key_without_persisting_it() {
    let scratch = Scratch::authored();
    let mut editor = scratch.open();
    editor.state.static_add_input = true;
    let mut clicks = StockTopClicks::default();
    let mut renderer = Renderer::new();
    let original = editor.doc.world.meshes.clone();
    let on_disk = std::fs::read(scratch.project()).unwrap();
    let t = Instant::now();
    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    assert!(transport_click(&clicks, &mut editor, PLAY_WALK, t).stock_transport);
    assert!(tick_stock(&mut editor, t, true, false, &mut Effects::default()).is_some());
    let key_time = t + Duration::from_millis(661);
    assert!(tick_stock(&mut editor, key_time, true, false, &mut Effects::default()).is_some());
    check_landmarks(&editor, HeldStockTopPose::Walk40);
    let prior_frame = editor.doc.preview.stock_top_view();
    let prior_mesh = editor.doc.world.meshes.clone();
    let before = std::array::from_fn::<_, 2, _>(|i| {
        checked_held_raster(&mut renderer, &editor, i, WALK_PROBES[i])
    });
    let clay = (155, 502);
    let layout = editor.layout(CANVAS);
    let action = layout
        .hit(clay, &editor.state, &editor.doc.scene.objects)
        .unwrap();
    assert!(present_and_press(&mut clicks, &mut renderer, &mut editor, clay).world);
    let tint = editor.doc.world.meshes[TOP].material.base_color;
    assert_ne!(tint, original[TOP].material.base_color);
    assert!(tick_stock(
        &mut editor,
        key_time + Duration::from_millis(100),
        true,
        keeps_stock_frame(action),
        &mut Effects::default(),
    )
    .is_none());
    assert_eq!(editor.doc.preview.stock_top_view(), prior_frame);
    assert_eq!(editor.doc.world.meshes[BODY], prior_mesh[BODY]);
    assert_geometry(&editor.doc.world.meshes[TOP], &prior_mesh[TOP]);
    for (i, (_, old, guards)) in before.iter().enumerate() {
        let (camera, pixels, new_guards) =
            checked_held_raster(&mut renderer, &editor, i, WALK_PROBES[i]);
        assert_eq!(new_guards, *guards);
        let mut affected = 0;
        for (j, (&pixel, &previous)) in pixels.iter().zip(old).enumerate() {
            if pixel != previous {
                let xy = (j % SIZE.0 as usize, j / SIZE.0 as usize);
                assert_eq!(
                    renderer
                        .probe_triangle(&editor.doc.world, &camera, SIZE, xy)
                        .unwrap()
                        .unwrap()
                        .mesh_index,
                    TOP
                );
                affected += 1;
            }
        }
        assert!(affected >= 8);
    }
    let layout = editor.layout(CANVAS);
    for (action, later, want) in [
        (Action::Undo, 200, original[TOP].material.base_color),
        (Action::Redo, 300, tint),
        (Action::Save, 400, tint),
    ] {
        editor.action(action, false, &layout, &mut Effects::default());
        assert!(tick_stock(
            &mut editor,
            key_time + Duration::from_millis(later),
            true,
            keeps_stock_frame(action),
            &mut Effects::default(),
        )
        .is_none());
        assert_eq!(editor.doc.preview.stock_top_view(), prior_frame);
        assert_eq!(editor.doc.world.meshes[TOP].material.base_color, want);
        assert_geometry(&editor.doc.world.meshes[TOP], &prior_mesh[TOP]);
        assert!(editor.doc.preview.stock_playing());
    }
    let mut authored = Scene::parse(std::str::from_utf8(&on_disk).unwrap()).unwrap();
    authored.stock_athletic_top.as_mut().unwrap().base_color = tint;
    let contents = std::fs::read_to_string(scratch.project()).unwrap();
    assert_eq!(Scene::parse(&contents).unwrap(), authored);
    let saved: Value = serde_json::from_str(&contents).unwrap();
    assert_eq!(saved["stock_athletic_top"].as_object().unwrap().len(), 3);
    assert!(!editor.doc.dirty());
    let mut reopened = scratch.open();
    assert!(!reopened.doc.preview.stock_playing());
    assert!(tick_stock(
        &mut reopened,
        t + Duration::from_secs(50),
        true,
        false,
        &mut Effects::default()
    )
    .is_none());
    assert_geometry(&reopened.doc.world.meshes[TOP], &original[TOP]);
    assert_geometry(&reopened.doc.world.meshes[BODY], &original[BODY]);
    assert_eq!(reopened.doc.world.meshes[TOP].material.base_color, tint);

    // An observed focus loss freezes the precise visible key and does not
    // resume when the next active clock wake arrives.
    let mut stopped = Effects::default();
    assert!(tick_stock(
        &mut editor,
        t + Duration::from_secs(4),
        false,
        false,
        &mut stopped
    )
    .is_none());
    assert!(stopped.stock_transport);
    assert!(tick_stock(
        &mut editor,
        t + Duration::from_secs(9),
        true,
        false,
        &mut Effects::default()
    )
    .is_none());
    assert!(!editor.doc.preview.stock_playing());
    assert_eq!(editor.doc.preview.stock_top_view(), prior_frame);
}

#[test]
fn stock_loop_rejects_unissued_raster_input_and_restores_prior_phase_on_real_render_error() {
    let scratch = Scratch::authored();
    let mut editor = scratch.open();
    editor.state.static_add_input = true;
    let t = Instant::now();
    let mut renderer = Renderer::new();
    let mut clicks = StockTopClicks::default();
    let layout = editor.layout(CANVAS);
    let old_revision = editor.doc.view_revision();
    let only_chrome = layout
        .stock_top_chrome(&editor.state, NATIVE)
        .unwrap()
        .require_held_raster(None);
    clicks.submitted(Some(only_chrome));
    clicks.submitted(Some(only_chrome));
    assert!(!transport_click(&clicks, &mut editor, PLAY_WALK, t).stock_transport);
    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    assert!(!transport_click(&clicks, &mut editor, PLAY_WALK, t).stock_transport);
    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    let real = || press(PLAY_WALK, NATIVE);
    for input in [
        StockTopInput {
            down: None,
            ..real()
        },
        StockTopInput {
            previous_left: true,
            ..real()
        },
        StockTopInput {
            mixed: true,
            ..real()
        },
        StockTopInput {
            native: (900, 654),
            ..real()
        },
    ] {
        let mut e = Effects::default();
        clicks.apply_transport(&mut editor, &layout, input, t, &mut e);
        assert!(!e.stock_transport && !e.world && !editor.doc.preview.stock_playing());
    }
    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    assert!(!transport_click(&clicks, &mut editor, PLAY_WALK, t).stock_transport);
    editor.action(Action::Select(0), false, &layout, &mut Effects::default());
    editor.state.help = true;
    assert!(!transport_click(&clicks, &mut editor, PLAY_WALK, t).stock_transport);
    editor.state.help = false;

    let old_view = editor.doc.preview.stock_top_state().unwrap();
    editor.doc.add_primitive(0, false).unwrap();
    assert!(editor.doc.undo().unwrap());
    assert_eq!(editor.doc.view_revision(), old_revision);
    assert_ne!(
        editor.doc.preview.stock_top_state().unwrap().lifetime,
        old_view.lifetime
    );
    assert!(!transport_click(&clicks, &mut editor, PLAY_WALK, t).stock_transport);
    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    assert!(transport_click(&clicks, &mut editor, PLAY_WALK, t).stock_transport);
    assert!(tick_stock(&mut editor, t, true, false, &mut Effects::default()).is_some());
    let visible = issue_stock_frame(&mut clicks, &mut renderer, &editor);
    let view = editor.doc.preview.stock_top_view();
    let meshes = editor.doc.world.meshes.clone();
    let first = t + Duration::from_millis(70);
    let mut pending = Effects::default();
    let step = tick_stock(&mut editor, first, true, false, &mut pending).unwrap();
    assert!(pending.world && editor.doc.preview.stock_top_view() != view);
    let mut invalid_camera = editor.doc.scene.camera;
    invalid_camera.eye = invalid_camera.target;
    let error = renderer
        .render(&editor.doc.world, &invalid_camera, SIZE.0, SIZE.1)
        .unwrap_err();
    assert_eq!(error, crate::render::RenderError::Camera);
    restore_stock_frame(&mut editor, step, error, &mut Effects::default()).unwrap();
    assert!(editor.state.status.error && !editor.doc.preview.stock_playing());
    assert_eq!(editor.doc.preview.stock_top_view(), view);
    assert_eq!(editor.doc.view_revision(), old_revision);
    assert!(!editor.doc.dirty() && editor.doc.can_redo());
    assert_geometry(&editor.doc.world.meshes[BODY], &meshes[BODY]);
    assert_geometry(&editor.doc.world.meshes[TOP], &meshes[TOP]);

    // No receipt for the failed candidate; the old actual CPU body/top
    // pixels can be rendered again bit for bit without a second world.
    clicks.submitted(None);
    assert!(!transport_click(&clicks, &mut editor, PLAY_RUN, first).stock_transport);
    let (camera, restored) = render(&mut renderer, &editor, HELD_EYES[0]);
    let repainted = paint(&editor, &camera, &restored);
    for y in 60..400 {
        let viewport_row = y * CANVAS.0 as usize + 280..(y + 1) * CANVAS.0 as usize;
        assert_eq!(repainted[viewport_row.clone()], visible[viewport_row]);
    }
}

#[test]
fn observed_post_pump_loss_freezes_stock_transport_and_keeps_legacy_chrome() {
    let scratch = Scratch::authored();
    let mut editor = scratch.open();
    editor.state.static_add_input = true;
    let mut clicks = StockTopClicks::default();
    let mut renderer = Renderer::new();
    let t = Instant::now();
    let layout = editor.layout(CANVAS);
    let actual = layout
        .stock_top_chrome(&editor.state, NATIVE)
        .unwrap()
        .require_held_raster(editor.doc.preview.stock_top_view());
    assert!(actual.transport.is_some() && actual.held.is_some());
    // The same old held/tint receipts remain present, but their new
    // neighboring transport loses authority after observed native change.
    let filtered =
        finish_stock_pump(&mut editor, Some(actual), false, &mut Effects::default()).unwrap();
    assert_eq!(filtered.tint_only(), actual.tint_only());
    assert_eq!(filtered.held, actual.held);
    assert!(filtered.transport.is_none());
    clicks.submitted(Some(actual));
    clicks.submitted(Some(filtered));
    assert!(!transport_click(&clicks, &mut editor, PLAY_WALK, t).stock_transport);
    assert!(!editor.doc.preview.stock_playing());

    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    assert!(transport_click(&clicks, &mut editor, PLAY_WALK, t).stock_transport);
    let mut effects = Effects::default();
    assert!(tick_stock(&mut editor, t, true, false, &mut effects).is_some());
    let last = t + Duration::from_millis(34);
    assert!(tick_stock(&mut editor, last, true, false, &mut effects).is_some());
    issue_stock_frame(&mut clicks, &mut renderer, &editor);
    current_stock_key(&editor, StockTopLoop::Walk, 2);
    let before_view = editor.doc.preview.stock_top_view();
    let before_meshes = editor.doc.world.meshes.clone();
    let current_layout = editor.layout(CANVAS);
    assert_eq!(
        current_layout.hit(PAUSE_STOCK, &editor.state, &editor.doc.scene.objects),
        Some(Action::StockTransport(StockTransportAction::Pause)),
    );
    let just_blitted = current_layout
        .stock_top_chrome(&editor.state, NATIVE)
        .unwrap()
        .require_held_raster(before_view);
    assert_eq!(
        finish_stock_pump(
            &mut editor,
            Some(just_blitted),
            true,
            &mut Effects::default()
        ),
        Some(just_blitted),
        "success with same native window keeps the actual pose certificate",
    );
    let mut observed = Effects::default();
    let no_transport = finish_stock_pump(&mut editor, Some(just_blitted), false, &mut observed);
    assert!(observed.stock_transport && observed.chrome && !observed.world);
    assert!(!editor.doc.preview.stock_playing());
    assert!(no_transport.unwrap().transport.is_none());
    clicks.submitted(no_transport);
    assert!(tick_stock(
        &mut editor,
        t + Duration::from_secs(2),
        true,
        false,
        &mut Effects::default(),
    )
    .is_none());
    assert_eq!(editor.doc.preview.stock_top_view(), before_view);
    assert_eq!(editor.doc.world.meshes, before_meshes);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}

#[test]
#[ignore = "release-mode headless pacing measurement; run alone on a fixed CPU scope"]
fn stock_top_cpu_pacing_witness() {
    // This samples completed CPU rasters, not compositor or display events.
    // 240 Hz synthetic wake cadence; the real transport still owns key choice.
    const WORK: Duration = Duration::from_secs(3);
    const PUMP: Duration = Duration::from_nanos(4_166_667);
    const W: u32 = 640;
    const H: u32 = 360;
    let camera = Camera {
        eye: HELD_EYES[0],
        target: Vec3::new(0., 1.27, -0.07),
        fov_y_deg: 34.,
    };
    let scratch = Scratch::authored();
    let reference = include_bytes!("../examples/human-stock-top.scene.json");
    let scene: Value = serde_json::from_slice(reference).unwrap();
    let mut textured = scene.clone();
    {
        use base64::{engine::general_purpose::STANDARD, Engine};
        textured["stock_athletic_top"]["texture"] = json!({
            "chart": "stock_athletic_top_uv_v1",
            "png": STANDARD.encode(include_bytes!("../examples/stock-top-pattern-64.png")),
        });
    }
    let input_before = textured.to_string();
    let clock_probe = |wall: Duration, grid: &crate::rig::StockTopGrid| {
        let t = wall.as_secs_f64();
        let period = f64::from(grid.duration());
        let index = grid
            .times()
            .partition_point(|&key| f64::from(key) <= t.rem_euclid(period))
            - 1;
        (t.div_euclid(period) as usize * grid.times().len()) + index
    };
    for trial in 0..3 {
        for textured_mode in [trial % 2 == 0, trial % 2 == 1] {
            for (kind, play) in [
                (StockTopLoop::Walk, PLAY_WALK),
                (StockTopLoop::Run, PLAY_RUN),
            ] {
                let grid = kind.grid().unwrap();
                // The global built-in asset tables are warm after the first
                // trial; open_ms is per-document, not per-process/disk cold.
                std::fs::write(
                    scratch.project(),
                    if textured_mode {
                        input_before.as_bytes()
                    } else {
                        reference
                    },
                )
                .unwrap();
                let start_open = Instant::now();
                let mut editor = scratch.open();
                let open_us = start_open.elapsed().as_micros();
                editor.state.static_add_input = true;
                let mut renderer = Renderer::new();
                let mut clicks = StockTopClicks::default();
                issue_stock_frame(&mut clicks, &mut renderer, &editor);
                issue_stock_frame(&mut clicks, &mut renderer, &editor);
                renderer.render(&editor.doc.world, &camera, W, H).unwrap();

                // A 240 Hz pump has fewer than 723 turns in 3 seconds.
                let mut observations = Vec::with_capacity(740);
                let origin = Instant::now();
                assert!(transport_click(&clicks, &mut editor, play, origin).stock_transport);
                let end = origin + WORK;
                let mut next = origin;
                loop {
                    let now = Instant::now();
                    if now >= end {
                        break;
                    }
                    if now < next {
                        std::thread::sleep(next - now);
                        continue;
                    }
                    let mut effects = Effects::default();
                    let step = tick_stock(&mut editor, now, true, false, &mut effects);
                    let after_pose = Instant::now();
                    if step.is_some() {
                        renderer.render(&editor.doc.world, &camera, W, H).unwrap();
                        let completed = Instant::now();
                        let StockTopSample::Key(key) =
                            editor.doc.preview.stock_top_view().unwrap().sample
                        else {
                            panic!("transport submitted Bind instead of a key");
                        };
                        observations.push((now, after_pose, completed, key.index()));
                    }
                    // Do not catch up after a slow render and never submit
                    // more than one raster for a single poll.
                    next = now + PUMP;
                }
                assert!(observations.len() >= 2, "{kind:?}: no useful samples");

                let mut previous_key = None;
                let mut previous_completion: Option<Instant> = None;
                let mut gaps = Vec::new();
                let mut pose_us = Vec::new();
                let mut raster_us = Vec::new();
                let mut in_between = 0usize;
                for (request, pose, complete, key) in &observations {
                    let absolute = clock_probe(*request - origin, grid);
                    assert_eq!(*key, absolute % grid.times().len());
                    if let Some(prior) = previous_key {
                        assert!(absolute > prior);
                        in_between += absolute - prior - 1;
                    }
                    if let Some(prior) = previous_completion {
                        gaps.push((*complete - prior).as_micros());
                    }
                    pose_us.push((*pose - *request).as_micros());
                    raster_us.push((*complete - *pose).as_micros());
                    previous_key = Some(absolute);
                    previous_completion = Some(*complete);
                }
                for v in [&mut gaps, &mut pose_us, &mut raster_us] {
                    v.sort_unstable();
                }
                let p95 = |xs: &[u128]| xs[(xs.len() * 95).div_ceil(100) - 1];
                println!(
                    "pacing trial={trial} textured={textured_mode} clip={kind:?} size={W}x{H} completed={} skipped_between={in_between} open_us={open_us} gap_p95_us={} gap_max_us={} pose_p95_us={} raster_p95_us={}",
                    observations.len(),
                    p95(&gaps),
                    gaps.last().unwrap(),
                    p95(&pose_us),
                    p95(&raster_us),
                );
            }
        }
    }
    // Preserve the plain fixture, and make the scoped embedded edit explicit.
    assert!(scene["stock_athletic_top"].get("texture").is_none());
}

#[test]
#[ignore = "release-mode same-work headless replay; use a fixed CPU scope"]
fn stock_top_cpu_same_work_replay() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    use std::io::{BufWriter, Write};

    let scratch = Scratch::authored();
    let mut scene: Value =
        serde_json::from_slice(include_bytes!("../examples/human-stock-top.scene.json")).unwrap();
    let art: &[u8] = match std::env::var("RM_REPLAY_STOCK_DETAIL").as_deref() {
        Ok("64") => include_bytes!("../examples/stock-top-detail-64.png"),
        Ok("256") => include_bytes!("../examples/stock-top-detail-256.png"),
        Err(std::env::VarError::NotPresent) => {
            include_bytes!("../examples/stock-top-pattern-64.png")
        }
        _ => panic!("RM_REPLAY_STOCK_DETAIL must be unset, 64, or 256"),
    };
    scene["stock_athletic_top"]["texture"] = json!({
        "chart": "stock_athletic_top_uv_v1",
        "png": STANDARD.encode(art),
    });
    std::fs::write(scratch.project(), scene.to_string()).unwrap();
    let camera = Camera {
        eye: HELD_EYES[0],
        target: Vec3::new(0., 1.27, -0.07),
        fov_y_deg: 34.,
    };
    let mut dump = std::env::var_os("RM_REPLAY_FRAME_DUMP").map(|path| {
        BufWriter::with_capacity(
            256 * 1024,
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .unwrap(),
        )
    });
    let sequence = [0, 6, 12, 18, 24, 30, 36, 42];
    for (width, height) in [(640, 360), (1280, 720)] {
        for (kind, play) in [
            (StockTopLoop::Walk, PLAY_WALK),
            (StockTopLoop::Run, PLAY_RUN),
        ] {
            let mut editor = scratch.open();
            editor.state.static_add_input = true;
            let mut renderer = Renderer::new();
            let mut clicks = StockTopClicks::default();
            issue_stock_frame(&mut clicks, &mut renderer, &editor);
            issue_stock_frame(&mut clicks, &mut renderer, &editor);
            renderer.enable_replay_phases();
            let grid = kind.grid().unwrap();
            let origin = Instant::now();
            assert!(transport_click(&clicks, &mut editor, play, origin).stock_transport);
            let mut samples = Vec::with_capacity(sequence.len() * 10);
            for cycle in 0..=10 {
                for key in sequence {
                    let seconds = f64::from(grid.duration()) * f64::from(cycle)
                        + f64::from(grid.times()[key])
                        + 0.0001;
                    let stamp = origin + Duration::from_secs_f64(seconds);
                    let begin_pose = Instant::now();
                    let mut effects = Effects::default();
                    assert!(tick_stock(&mut editor, stamp, true, false, &mut effects).is_some());
                    let begin_draw = Instant::now();
                    current_stock_key(&editor, kind, key);
                    let begin_draw_actual = Instant::now();
                    renderer
                        .render(&editor.doc.world, &camera, width, height)
                        .unwrap();
                    let completed = Instant::now();
                    let ([shadow, camera_pass], depth) = renderer.replay_frame();
                    if cycle > 0 {
                        samples.push([
                            (begin_draw - begin_pose).as_nanos(),
                            (completed - begin_draw_actual).as_nanos(),
                            shadow.as_nanos(),
                            camera_pass.as_nanos(),
                        ]);
                    }
                    if cycle == 10 {
                        if let Some(out) = dump.as_mut() {
                            for n in [width, height, key as u32] {
                                out.write_all(&n.to_le_bytes()).unwrap();
                            }
                            for &pixel in renderer.pixels() {
                                out.write_all(&pixel.to_le_bytes()).unwrap();
                            }
                            for &sample in depth {
                                out.write_all(&sample.to_bits().to_le_bytes()).unwrap();
                            }
                        }
                    }
                }
            }
            assert_eq!(samples.len(), 80);
            for (name, i) in [("pose", 0), ("render", 1), ("shadow", 2), ("camera", 3)] {
                let mut values: Vec<_> = samples.iter().map(|sample| sample[i]).collect();
                values.sort_unstable();
                println!(
                    "replay clip={kind:?} size={width}x{height} phase={name} count={} median_ns={} p95_ns={}",
                    values.len(),
                    values[values.len() / 2],
                    values[(values.len() * 95).div_ceil(100) - 1]
                );
            }
        }
    }
    if let Some(mut out) = dump {
        out.flush().unwrap();
    }
}
