//! Offscreen native editor/CPU witness. Native X11 input delivery is not simulated.
use super::{
    base_color_reload::{BaseColorFrame, BaseColorRaster, BaseColorReload},
    editor::{Editor, Effects},
    model::{Document, Field},
    ui::Action,
    Key, Keyboard, Keys,
};
use crate::{
    execute,
    render::Renderer,
    scene::{Mesh, Vertex},
    stock_top_texture_command::read_base_color_reload_png,
    texture::Image,
    window_input, Options,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use minifb::InputCallback;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        mpsc::{sync_channel, Receiver, SyncSender},
        Arc, Mutex,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const SIZE: (u32, u32) = (192, 128);
const FLAG: &str = "--base-color-reload-png";

struct Remove(PathBuf);
impl Drop for Remove {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct Fixture {
    room: PathBuf,
    source: PathBuf,
    reload: PathBuf,
    a: Vec<u8>,
    b: Vec<u8>,
    authored: Vec<u8>,
    normal: Vec<u8>,
    mr: Vec<u8>,
    sibling: Vec<u8>,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.room);
    }
}

fn png(width: u32, height: u32, kind: png::ColorType, texels: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut writer = png::Encoder::new(&mut bytes, width, height);
        writer.set_depth(png::BitDepth::Eight);
        writer.set_color(kind);
        writer.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut w = writer.write_header().unwrap();
        w.write_image_data(texels).unwrap();
        w.finish().unwrap();
    }
    bytes
}

impl Fixture {
    fn new() -> Self {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let room = std::env::temp_dir().join(format!(
            "rozz-live-base-color-{}-{suffix}",
            std::process::id()
        ));
        fs::create_dir(&room).unwrap();
        let (source, reload) = (
            room.join("source.scene.json"),
            room.join("fixed candidate.png"),
        );
        let a = png(
            2,
            2,
            png::ColorType::Rgb,
            &[85, 107, 163, 151, 70, 155, 99, 183, 199, 174, 77, 142],
        );
        // Mixed alpha is legal in this existing OPAQUE slot. All depth words
        // must remain identical regardless of those varying alpha bytes.
        let b = png(
            3,
            2,
            png::ColorType::Rgba,
            &[
                32, 219, 218, 0, 238, 29, 173, 255, 213, 144, 24, 4, 161, 41, 217, 96, 181, 236,
                51, 255, 23, 71, 229, 0,
            ],
        );
        let normal = png(2, 1, png::ColorType::Rgb, &[128, 128, 255, 158, 96, 230]);
        let mr = png(2, 1, png::ColorType::Rgb, &[22, 126, 181, 249, 167, 107]);
        let sibling = png(
            2,
            2,
            png::ColorType::Rgb,
            &[51, 104, 189, 221, 175, 33, 99, 139, 94, 185, 71, 122],
        );
        let tangents: Vec<_> = [1.0_f32, -0.0, 0.0, 1.0]
            .into_iter()
            .cycle()
            .take(16)
            .flat_map(f32::to_le_bytes)
            .collect();
        let panel = |id: &str, x: f32, index: usize, alpha_factor: f32| {
            json!({
                "id": id, "position": [x, 0, 0],
                "geometry": {
                    "kind": "mesh",
                    "positions": [[-0.625,-0.75,0],[0.625,-0.75,0],[0.625,0.75,0],[-0.625,0.75,0]],
                    "normals": [[0,0,1],[0,0,1],[0,0,1],[0,0,1]],
                    "indices": [2,0,1,3,0,2],
                    "uv": [[-0.25,1.25],[1.25,1.25],[1.25,-0.25],[-0.25,-0.25]],
                },
                "material": {"base_color": [0.75,0.5,0.875], "roughness":0.625, "metallic":0.125},
                "base_color_texture": {"image": index, "alpha_factor": alpha_factor},
            })
        };
        let mut left = panel("target", -0.8125, 0, 0.625);
        left["normal_texture"] =
            json!({"image": 1, "scale": 0.5, "tangents_f32le": STANDARD.encode(tangents)});
        left["metallic_roughness_texture"] = json!({"image": 2});
        let authored = serde_json::to_vec(&json!({
            "version": 1,
            "camera": {"eye": [0, 0, 4], "target": [0, 0, 0], "fov_y_deg": 40},
            "light": {"direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 2},
            "objects": [left, panel("other-owner", 0.8125, 3, 0.875)],
            "images": ([&a, &normal, &mr, &sibling].map(|p| STANDARD.encode(p))),
        }))
        .unwrap();
        fs::write(&source, &authored).unwrap();
        fs::write(&reload, &b).unwrap();
        Self {
            room,
            source,
            reload,
            a,
            b,
            authored,
            normal,
            mr,
            sibling,
        }
    }

    fn document(&self, path: &Path) -> Document {
        let args = ["window", "--scene", path.to_str().unwrap()].map(str::to_owned);
        Document::from_window_input(window_input(&Options::parse(&args).unwrap()).unwrap()).unwrap()
    }

    fn editor(&self) -> Editor {
        let args = [
            "window",
            "--scene",
            self.source.to_str().unwrap(),
            FLAG,
            self.reload.to_str().unwrap(),
        ]
        .map(str::to_owned);
        let mut editor = Editor::new(
            Document::from_window_input(window_input(&Options::parse(&args).unwrap()).unwrap())
                .unwrap(),
        );
        // We exercise the bridge behind its checked-X11 interface, not a
        // live window. This is the capability set by real run_input.
        editor.state.static_add_input = true;
        editor
    }

    fn read_export(&self, native: &Path, name: &str) -> Vec<u8> {
        let glb = self.room.join(name);
        let args = [
            "export",
            "--scene",
            native.to_str().unwrap(),
            "--out",
            glb.to_str().unwrap(),
        ]
        .map(str::to_owned);
        execute(&Options::parse(&args).unwrap()).unwrap();
        fs::read(glb).unwrap()
    }
}

#[derive(Debug, PartialEq, Eq)]
struct GeometryWords {
    vertices: Vec<([u32; 3], [u32; 3])>,
    indices: Vec<u32>,
    uv: Vec<[u32; 2]>,
}

fn geometry_words(mesh: &Mesh) -> GeometryWords {
    let bits = |v: &Vertex| {
        (
            v.position.to_array().map(f32::to_bits),
            v.normal.to_array().map(f32::to_bits),
        )
    };
    GeometryWords {
        vertices: mesh.vertices.iter().map(bits).collect(),
        indices: mesh.indices.clone(),
        uv: mesh
            .uv
            .iter()
            .map(|uv| uv.to_array().map(f32::to_bits))
            .collect(),
    }
}

fn allocation_words(mesh: &Mesh) -> [usize; 3] {
    [
        mesh.vertices.as_ptr() as usize,
        mesh.indices.as_ptr() as usize,
        mesh.uv.as_ptr() as usize,
    ]
}

fn paint(doc: &Document, row: usize) -> &Image {
    &doc.world.meshes[row].paint.as_ref().unwrap().image
}

#[derive(Debug, PartialEq, Eq)]
struct Frame {
    rgb: Vec<u32>,
    depth: Vec<u32>,
}

fn raster(r: &mut Renderer, doc: &Document) -> Frame {
    let rgb = r
        .render(&doc.world, &doc.scene.camera, SIZE.0, SIZE.1)
        .unwrap()
        .to_vec();
    let depth = r
        .replay_frame()
        .1
        .iter()
        .map(|d| d.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(rgb.len(), depth.len());
    assert!(r.replay_frame().1.iter().any(|d| d.is_finite() && *d > 0.0));
    Frame { rgb, depth }
}

fn target_only(before: &Frame, after: &Frame) {
    assert_eq!(before.depth, after.depth);
    let stride = SIZE.0 as usize;
    let changed = before
        .rgb
        .iter()
        .zip(&after.rgb)
        .enumerate()
        .filter_map(|(i, (a, b))| (a != b).then_some(i))
        .collect::<Vec<_>>();
    assert!(
        changed.len() > 900,
        "left panel only changed {} pixels",
        changed.len()
    );
    assert!(changed.iter().all(|i| i % stride < stride / 2));
    assert_ne!(
        before.rgb[57 * stride + 119],
        before.rgb[57 * stride + 142],
        "right control was not visibly textured"
    );
}

fn glb_material_images(bytes: &[u8]) -> [Vec<u8>; 4] {
    let word = |p| u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(word(4), 2);
    assert_eq!(word(8), bytes.len());
    assert_eq!(&bytes[16..20], b"JSON");
    let end = 20 + word(12);
    assert_eq!(&bytes[end + 4..end + 8], b"BIN\0");
    let meta: Value = serde_json::from_slice(&bytes[20..end]).unwrap();
    let index = |v: &Value| v.as_u64().unwrap() as usize;
    let material =
        |mesh: usize| &meta["materials"][index(&meta["meshes"][mesh]["primitives"][0]["material"])];
    let image = |texture: &Value| {
        let info = &meta["textures"][index(&texture["index"])];
        let image = &meta["images"][index(&info["source"])];
        assert_eq!(image["mimeType"], "image/png");
        assert!(image.get("uri").is_none());
        let view = &meta["bufferViews"][index(&image["bufferView"])];
        let start = end + 8 + index(&view["byteOffset"]);
        bytes[start..start + index(&view["byteLength"])].to_vec()
    };
    let (left, right) = (material(0), material(1));
    [
        image(&left["pbrMetallicRoughness"]["baseColorTexture"]),
        image(&left["normalTexture"]),
        image(&left["pbrMetallicRoughness"]["metallicRoughnessTexture"]),
        image(&right["pbrMetallicRoughness"]["baseColorTexture"]),
    ]
}

struct LiveGuard {
    rows: Vec<GeometryWords>,
    slots: Vec<[usize; 3]>,
    original_table: Vec<Image>,
    author: Vec<u8>,
    tangent: Arc<[glam::Vec4]>,
}

impl LiveGuard {
    fn new(doc: &Document) -> Self {
        assert_eq!(doc.world.meshes.len(), 2);
        let primary = &doc.world.meshes[0];
        let normal = primary.normal_paint.as_ref().unwrap();
        assert_eq!(normal.tangents[0].y.to_bits(), (-0.0_f32).to_bits());
        assert_eq!(
            doc.scene.objects[0]
                .base_color_texture
                .unwrap()
                .alpha_factor
                .to_bits(),
            0.625_f32.to_bits()
        );
        Self {
            rows: doc.world.meshes.iter().map(geometry_words).collect(),
            slots: doc.world.meshes.iter().map(allocation_words).collect(),
            original_table: doc.scene.images.clone(),
            author: serde_json::to_vec(&doc.scene.objects).unwrap(),
            tangent: Arc::clone(&normal.tangents),
        }
    }

    fn assert_in_place(&self, doc: &Document, expected: &[u8]) {
        assert_eq!(doc.scene.images.len(), self.original_table.len());
        assert_eq!(doc.scene.images[0].bytes(), expected);
        assert!(doc.scene.images[1..]
            .iter()
            .zip(&self.original_table[1..])
            .all(|(resolved, before)| resolved.same_storage(before)));
        assert_eq!(doc.scene.images[0].bytes(), paint(doc, 0).bytes());
        assert!(doc.scene.images[0].same_storage(paint(doc, 0)));
        assert!(paint(doc, 1).same_storage(&self.original_table[3]));
        assert_eq!(
            doc.world.meshes[0]
                .paint
                .as_ref()
                .unwrap()
                .alpha_factor
                .to_bits(),
            0.625_f32.to_bits()
        );
        assert!(doc.world.meshes[0]
            .paint
            .as_ref()
            .unwrap()
            .alpha_cutoff
            .is_none());
        let target = &doc.world.meshes[0];
        let normal = target.normal_paint.as_ref().unwrap();
        assert!(normal.image.same_storage(&self.original_table[1]));
        assert!(Arc::ptr_eq(&normal.tangents, &self.tangent));
        assert!(target
            .metallic_roughness
            .as_ref()
            .unwrap()
            .same_storage(&self.original_table[2]));
        assert_eq!(serde_json::to_vec(&doc.scene.objects).unwrap(), self.author);
        assert_eq!(
            doc.world
                .meshes
                .iter()
                .map(geometry_words)
                .collect::<Vec<_>>(),
            self.rows
        );
        // Integers compare allocations while the same meshes remain live;
        // never read any recorded address.
        assert_eq!(
            doc.world
                .meshes
                .iter()
                .map(allocation_words)
                .collect::<Vec<_>>(),
            self.slots
        );
    }
}

fn saved_copy_portable(fix: &Fixture, original: &mut Document, expected: &Frame) {
    let save = Remove(original.save_copy().unwrap());
    assert!(!original.dirty());
    let portable = fix.room.join("portable without source");
    fs::create_dir(&portable).unwrap();
    let moved = portable.join("only.scene.json");
    // Save Copy creates a unique file in the process directory. Copy and
    // remove it rather than requiring /tmp and the repo be the same volume.
    fs::copy(&save.0, &moved).unwrap();
    fs::remove_file(&save.0).unwrap();
    assert_eq!(fs::read(&fix.source).unwrap(), fix.authored);
    assert_eq!(fs::read(&fix.reload).unwrap(), fix.b);
    fs::remove_file(&fix.reload).unwrap();
    let hidden_source = fix.room.join("old native source moved aside.json");
    fs::rename(&fix.source, &hidden_source).unwrap();
    let reopened = fix.document(&moved);
    assert_eq!(paint(&reopened, 0).bytes(), fix.b);
    assert_eq!(paint(&reopened, 1).bytes(), fix.sibling);
    assert!(!reopened.dirty() && !reopened.can_undo() && !reopened.can_redo());
    let mut r = Renderer::new();
    r.enable_replay_phases();
    assert_eq!(&raster(&mut r, &reopened), expected);
    let glb = fix.read_export(&moved, "portable export.glb");
    assert_eq!(
        glb_material_images(&glb),
        [
            fix.b.clone(),
            fix.normal.clone(),
            fix.mr.clone(),
            fix.sibling.clone()
        ]
    );
    assert_eq!(fs::read_dir(&portable).unwrap().count(), 1);
    assert_eq!(fs::read(&hidden_source).unwrap(), fix.authored);
}

const TIMEOUT: Duration = Duration::from_secs(8);
const CANVAS: (u32, u32) = (640, 480);

fn pressed_f8() -> Keys {
    let mut keys = Keyboard::default();
    keys.track_add_form(true);
    keys.set_key_state(Key::F8, true);
    let sample = keys.read();
    assert!(sample.standalone_reload_key());
    sample
}

struct Held {
    reload: BaseColorReload,
    entered: Receiver<String>,
    release: SyncSender<()>,
}
impl Held {
    fn new(fixture: &Fixture) -> Self {
        let (entered, observed) = sync_channel(0);
        let (release, ready) = sync_channel(0);
        let barrier = Mutex::new(ready);
        let reload = BaseColorReload::with_reader(fixture.reload.to_str().unwrap(), move |path| {
            entered.send(path.to_owned()).unwrap();
            barrier.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
            read_base_color_reload_png(path)
        });
        Self {
            reload,
            entered: observed,
            release,
        }
    }

    fn for_attach(reload: BaseColorReload) -> Self {
        let (entered, observed) = sync_channel(0);
        let (release, ready) = sync_channel(0);
        let barrier = Mutex::new(ready);
        let mut reload = reload;
        reload.observe_fixed_reads(move |path| {
            entered.send(path.to_owned()).unwrap();
            barrier.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
        });
        Self {
            reload,
            entered: observed,
            release,
        }
    }

    fn presented(&mut self, editor: &Editor, renderer: &mut Renderer) -> (BaseColorFrame, Frame) {
        let frame = raster(renderer, &editor.doc);
        let raster = BaseColorRaster::new(editor);
        let layout = editor.layout(CANVAS);
        let shown = BaseColorFrame::new(editor, &layout, (640, 480), CANVAS, raster).unwrap();
        self.reload.submitted(Some(shown));
        self.reload.submitted(Some(shown));
        (shown, frame)
    }

    fn begin(&mut self, editor: &mut Editor, shown: BaseColorFrame, path: &Path) {
        self.reload.request(
            editor,
            Some(shown),
            pressed_f8(),
            true,
            &mut Effects::default(),
        );
        assert_eq!(
            self.entered.recv_timeout(TIMEOUT).unwrap(),
            path.to_str().unwrap()
        );
    }

    fn ready(&mut self) {
        self.release.send(()).unwrap();
        assert!(self.reload.wait_ready_for_test(TIMEOUT));
    }
}

#[test]
fn actual_held_reload_changes_only_target_color_and_is_one_portable_history_edit() {
    let fix = Fixture::new();
    let mut editor = fix.editor();
    let mut held = Held::new(&fix);
    let mut r = Renderer::new();
    r.enable_replay_phases();
    let geometry = LiveGuard::new(&editor.doc);
    let initial_stamp = editor.doc.view_revision();
    let (shown, a) = held.presented(&editor, &mut r);
    geometry.assert_in_place(&editor.doc, &fix.a);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo() && !editor.doc.can_redo());

    // Neither construction nor native open reads the configured PNG. Even an
    // otherwise valid F8 is discarded if the native presentation isn't clean.
    held.reload.request(
        &mut editor,
        Some(shown),
        pressed_f8(),
        false,
        &mut Effects::default(),
    );
    assert!(!held.reload.needs_pump(true));
    held.begin(&mut editor, shown, &fix.reload);
    {
        let mut keys = Keyboard::default();
        keys.track_add_form(true);
        keys.set_key_state(Key::F8, true);
        let _ = keys.read();
        keys.set_key_state(Key::F8, true);
        let repeat = keys.read();
        assert!(!repeat.standalone_reload_key());
        held.reload.request(
            &mut editor,
            Some(shown),
            repeat,
            true,
            &mut Effects::default(),
        );
    }
    held.reload.request(
        &mut editor,
        Some(shown),
        pressed_f8(),
        true,
        &mut Effects::default(),
    );
    let mut unchanged = Effects::default();
    held.reload
        .advance(&mut editor, Some(shown), &mut unchanged);
    assert!(!unchanged.paint && !unchanged.world && !editor.doc.dirty());
    assert_eq!(editor.doc.view_revision(), initial_stamp);
    assert_eq!(raster(&mut r, &editor.doc), a);
    geometry.assert_in_place(&editor.doc, &fix.a);

    held.ready();
    // A cached worker result by itself cannot paint with no presented owner.
    let mut pending = Effects::default();
    held.reload.advance(&mut editor, None, &mut pending);
    assert!(!pending.paint && !pending.world && !editor.doc.dirty());
    assert!(held.reload.needs_pump(true) && !held.reload.needs_pump(false));
    assert_eq!(raster(&mut r, &editor.doc), a);
    let mut committed = Effects::default();
    held.reload
        .advance(&mut editor, Some(shown), &mut committed);
    assert!(committed.paint && !committed.world && !committed.pose_target);
    assert!(!held.reload.needs_pump(true));
    geometry.assert_in_place(&editor.doc, &fix.b);
    let (shown_b, b) = held.presented(&editor, &mut r);
    target_only(&a, &b);
    assert!(editor.doc.dirty() && editor.doc.can_undo() && !editor.doc.can_redo());
    let after_stamp = editor.doc.view_revision();
    assert_ne!(after_stamp, initial_stamp);
    let b_identity = paint(&editor.doc, 0).clone();

    // A read of the exact current PNG is a real worker roundtrip, but does
    // not allocate another live image, revise the edit or add undo history.
    held.begin(&mut editor, shown_b, &fix.reload);
    held.ready();
    let mut same = Effects::default();
    held.reload.advance(&mut editor, Some(shown_b), &mut same);
    assert!(!same.paint && !same.world && !held.reload.needs_pump(true));
    assert_eq!(editor.doc.view_revision(), after_stamp);
    assert!(paint(&editor.doc, 0).same_storage(&b_identity));
    assert_eq!(raster(&mut r, &editor.doc), b);

    let ui = editor.layout(CANVAS);
    let mut undo = Effects::default();
    editor.action(Action::Undo, false, &ui, &mut undo);
    assert!(undo.paint && !undo.world);
    assert!(!editor.doc.can_undo() && editor.doc.can_redo() && !editor.doc.dirty());
    assert!(paint(&editor.doc, 0).same_storage(&geometry.original_table[0]));
    geometry.assert_in_place(&editor.doc, &fix.a);
    assert_eq!(raster(&mut r, &editor.doc), a);

    // Re-reading A while the B edit is in redo must leave that redo intact.
    let (shown_a, _) = held.presented(&editor, &mut r);
    fs::write(&fix.reload, &fix.a).unwrap();
    held.begin(&mut editor, shown_a, &fix.reload);
    held.ready();
    held.reload
        .advance(&mut editor, Some(shown_a), &mut Effects::default());
    assert!(!editor.doc.can_undo() && editor.doc.can_redo() && !editor.doc.dirty());
    assert!(paint(&editor.doc, 0).same_storage(&geometry.original_table[0]));
    fs::write(&fix.reload, &fix.b).unwrap();
    let mut redo = Effects::default();
    editor.action(Action::Redo, false, &ui, &mut redo);
    assert!(redo.paint && !redo.world);
    assert!(editor.doc.can_undo() && !editor.doc.can_redo() && editor.doc.dirty());
    assert!(paint(&editor.doc, 0).same_storage(&b_identity));
    geometry.assert_in_place(&editor.doc, &fix.b);
    assert_eq!(raster(&mut r, &editor.doc), b);
    saved_copy_portable(&fix, &mut editor.doc, &b);
}

#[test]
fn stale_worker_cannot_cross_selection_edit_focus_or_native_close() {
    for case in [
        "select A-B-A",
        "edit then undo",
        "focus lost",
        "native close",
    ] {
        let fix = Fixture::new();
        let mut editor = fix.editor();
        let mut held = Held::new(&fix);
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let (shown, frame) = held.presented(&editor, &mut renderer);
        let old = paint(&editor.doc, 0).clone();
        let stamp = editor.doc.view_revision();
        held.begin(&mut editor, shown, &fix.reload);
        let ui = editor.layout(CANVAS);
        let mut user = Effects::default();
        match case {
            "select A-B-A" => {
                editor.action(Action::Select(1), false, &ui, &mut user);
                assert_eq!(editor.state.selected, 1);
                editor.action(Action::Select(0), false, &ui, &mut user);
                assert_eq!(editor.state.selected, 0);
                assert_eq!(editor.doc.view_revision(), stamp);
                // The old displayed identity appears equal again, but the
                // real editor's selection generation has advanced twice.
                held.ready();
            }
            "edit then undo" => {
                editor.action(Action::Step(Field::Red, -1), false, &ui, &mut user);
                assert!(editor.doc.dirty() && editor.doc.can_undo());
                editor.action(Action::Undo, false, &ui, &mut user);
                assert_eq!(editor.doc.view_revision(), stamp);
                assert!(editor.doc.can_redo());
                held.ready();
            }
            "focus lost" => {
                // Same cancellation calls as the native bridge on losing
                // its presented surface. No assertion about a live X11 event.
                held.reload.submitted(None);
                assert!(held.reload.cancel(&mut editor, &mut user));
                held.release.send(()).unwrap();
                assert!(!held.reload.wait_ready_for_test(TIMEOUT));
            }
            "native close" => {
                held.ready(); // Cancellation wins even over mailbox-ready B.
                held.reload.submitted(None);
                editor.request_close(&mut user);
                assert!(user.exit);
                assert!(held.reload.cancel(&mut editor, &mut user));
            }
            _ => unreachable!(),
        }

        let mut late = Effects::default();
        held.reload.advance(&mut editor, Some(shown), &mut late);
        assert!(!late.paint && !late.world, "{case}");
        assert!(!held.reload.needs_pump(true), "{case}");
        assert!(paint(&editor.doc, 0).same_storage(&old));
        assert_eq!(paint(&editor.doc, 0).bytes(), fix.a, "{case}");
        assert_eq!(raster(&mut renderer, &editor.doc), frame, "{case}");
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());
        assert_eq!(editor.doc.can_redo(), case == "edit then undo");
        assert_eq!(fs::read(&fix.source).unwrap(), fix.authored);
        assert_eq!(fs::read(&fix.reload).unwrap(), fix.b);
        if case == "focus lost" {
            // Terminal draining, not a sleep, lets a fresh user action
            // succeed on the same coordinator after focus has returned.
            let (now, _) = held.presented(&editor, &mut renderer);
            held.begin(&mut editor, now, &fix.reload);
            held.ready();
            held.reload.advance(&mut editor, Some(now), &mut late);
            assert!(late.paint && !late.world);
            assert_eq!(paint(&editor.doc, 0).bytes(), fix.b);
        }
    }
}

fn corrupt_idat(raw: &[u8]) -> Vec<u8> {
    let mut broken = raw.to_vec();
    let mut pos = 8;
    loop {
        let size = u32::from_be_bytes(broken[pos..pos + 4].try_into().unwrap()) as usize;
        let end = pos + 8 + size;
        if &broken[pos + 4..pos + 8] == b"IDAT" {
            assert!(size > 4);
            broken[pos + 8] = 0; // invalid zlib header, structurally intact chunk
            let crc = crc32fast::hash(&broken[pos + 4..end]);
            broken[end..end + 4].copy_from_slice(&crc.to_be_bytes());
            return broken;
        }
        pos = end + 4;
    }
}

fn padded_png(raw: &[u8], exact: usize) -> Vec<u8> {
    let start = raw.len() - 12;
    assert_eq!(&raw[start + 4..start + 8], b"IEND");
    let payload = exact - raw.len() - 12;
    let mut out = raw[..start].to_vec();
    out.extend_from_slice(&(payload as u32).to_be_bytes());
    let tagged = out.len();
    out.extend_from_slice(b"tEXtTitle\0");
    out.resize(tagged + 4 + payload, b'x');
    let crc = crc32fast::hash(&out[tagged..]);
    out.extend_from_slice(&crc.to_be_bytes());
    out.extend_from_slice(&raw[start..]);
    assert_eq!(out.len(), exact);
    out
}

#[test]
fn bad_or_over_budget_worker_png_never_changes_document_or_visible_pixels() {
    use crate::texture::MAX_BYTES;
    for code in ["invalid_texture", "input_too_large", "texture_budget"] {
        let fix = Fixture::new();
        let mut before_file = fix.authored.clone();
        let attempted = match code {
            "invalid_texture" => corrupt_idat(&fix.b),
            "input_too_large" => vec![0; MAX_BYTES + 1],
            "texture_budget" => {
                let mut authored: Value = serde_json::from_slice(&before_file).unwrap();
                let solid_rgb = |w: u32, h: u32| {
                    let mut bytes = Vec::new();
                    let mut enc = png::Encoder::new(&mut bytes, w, h);
                    enc.set_color(png::ColorType::Rgb);
                    enc.set_depth(png::BitDepth::Eight);
                    enc.set_compression(png::Compression::Fast);
                    let mut w_out = enc.write_header().unwrap();
                    w_out
                        .write_image_data(&vec![100; w as usize * h as usize * 3])
                        .unwrap();
                    w_out.finish().unwrap();
                    STANDARD.encode(&bytes)
                };
                // Existing 4 fixture images total 12 texels. Fill the remaining
                // budget to exact MAX_TEXELS so reloading fix.b (6 vs 4 texels)
                // overflows texture_budget by 2 texels.
                let big = solid_rgb(8192, 4096);
                let almost = solid_rgb(8192, 4095);
                let rem = solid_rgb(8180, 1);
                let arr = authored["images"].as_array_mut().unwrap();
                arr.push(json!(big));
                arr.push(json!(big));
                arr.push(json!(big));
                arr.push(json!(almost));
                arr.push(json!(rem));
                before_file = serde_json::to_vec(&authored).unwrap();
                fs::write(&fix.source, &before_file).unwrap();
                fix.b.clone()
            }
            _ => unreachable!(),
        };
        fs::write(&fix.reload, &attempted).unwrap();
        let mut editor = fix.editor();
        let mut held = Held::new(&fix);
        let mut r = Renderer::new();
        r.enable_replay_phases();
        let guard = LiveGuard::new(&editor.doc);
        let stamp = editor.doc.view_revision();
        let (shown, previous) = held.presented(&editor, &mut r);
        held.begin(&mut editor, shown, &fix.reload);
        held.ready();
        let mut effect = Effects::default();
        held.reload.advance(&mut editor, Some(shown), &mut effect);
        assert!(
            editor.state.status.error && editor.state.status.text.contains(code),
            "{code}: {}",
            editor.state.status.text
        );
        assert!(!effect.paint && !effect.world && !held.reload.needs_pump(true));
        assert!(!editor.doc.dirty() && !editor.doc.can_undo() && !editor.doc.can_redo());
        assert_eq!(editor.doc.view_revision(), stamp);
        guard.assert_in_place(&editor.doc, &fix.a);
        assert!(paint(&editor.doc, 0).same_storage(&guard.original_table[0]));
        assert_eq!(raster(&mut r, &editor.doc), previous);
        assert_eq!(fs::read(&fix.source).unwrap(), before_file);
        assert_eq!(fs::read(&fix.reload).unwrap(), attempted);
    }
}

#[test]
fn declared_mask_and_unbound_base_color_block_the_worker() {
    for scenario in ["declared mask", "unbound"] {
        let fix = Fixture::new();
        let mut authored: Value = serde_json::from_slice(&fix.authored).unwrap();
        match scenario {
            "declared mask" => {
                authored["objects"][0]["base_color_texture"]["alpha_cutoff"] = json!(0.0);
                // A valid MASK native fixture cannot carry metallic-roughness.
                authored["objects"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("metallic_roughness_texture");
            }
            "unbound" => {
                authored["objects"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("base_color_texture");
            }
            _ => unreachable!(),
        }
        let bytes = serde_json::to_vec(&authored).unwrap();
        fs::write(&fix.source, &bytes).unwrap();
        let mut editor = Editor::new(fix.document(&fix.source));
        editor.state.static_add_input = true;
        let table = editor.doc.scene.images.clone();
        let mut worker = Held::new(&fix);
        let mut r = Renderer::new();
        r.enable_replay_phases();
        let prev = raster(&mut r, &editor.doc);
        let layout = editor.layout(CANVAS);
        let shown = BaseColorFrame::new(
            &editor,
            &layout,
            (640, 480),
            CANVAS,
            BaseColorRaster::new(&editor),
        );
        assert!(
            shown.is_some(),
            "{scenario} must reach the actual target check"
        );
        worker.reload.submitted(shown);
        worker.reload.submitted(shown);
        let mut effect = Effects::default();
        worker
            .reload
            .request(&mut editor, shown, pressed_f8(), true, &mut effect);
        assert!(
            !worker.reload.needs_pump(true),
            "{scenario} incorrectly started reading"
        );
        assert!(
            editor.state.status.error
                && editor
                    .state
                    .status
                    .text
                    .contains("base_color_reload_profile"),
            "{scenario}: {}",
            editor.state.status.text
        );
        assert!(!effect.paint && !effect.world);
        assert!(!editor.doc.dirty() && !editor.doc.can_undo() && !editor.doc.can_redo());
        assert_eq!(editor.doc.scene.images.len(), table.len());
        assert!(editor
            .doc
            .scene
            .images
            .iter()
            .zip(&table)
            .all(|(a, b)| a.same_storage(b)));
        assert_eq!(raster(&mut r, &editor.doc), prev, "{scenario}");
        assert_eq!(fs::read(&fix.source).unwrap(), bytes);
        assert_eq!(fs::read(&fix.reload).unwrap(), fix.b);
    }
}

#[test]
fn same_row_and_same_pixels_cannot_replace_the_live_paint_certificate_or_request_nonce() {
    let fix = Fixture::new();
    let mut doc = fix.document(&fix.source);
    let stamp = doc.view_revision();
    let old = paint(&doc, 0).clone();
    let before = serde_json::to_vec(&doc.scene).unwrap();
    let stale = |why: Box<dyn std::error::Error>| {
        let typed = why.downcast_ref::<crate::SceneError>().unwrap();
        assert_eq!(typed.code, "base_color_reload_stale");
    };
    let read = || read_base_color_reload_png(fix.reload.to_str().unwrap()).unwrap();
    let (a_lease, a_work) = doc.begin_base_color_reload(0).unwrap();
    let (b_lease, b_work) = doc.begin_base_color_reload(0).unwrap();
    let a_result = a_work.decode(read()).unwrap();
    let b_result = b_work.decode(read()).unwrap();
    stale(
        doc.finish_base_color_reload(0, a_lease, b_result)
            .unwrap_err(),
    );
    stale(
        doc.finish_base_color_reload(0, b_lease, a_result)
            .unwrap_err(),
    );
    assert_eq!(doc.view_revision(), stamp);
    assert!(paint(&doc, 0).same_storage(&old));
    assert!(!doc.dirty() && !doc.can_undo() && !doc.can_redo());

    let (lease, work) = doc.begin_base_color_reload(0).unwrap();
    let result = work.decode(read()).unwrap();
    // Fault-inject a foreign paint handle with the same bytes. It would
    // display the same pixels, but it does not belong to this scene slot.
    let foreign = Image::new(fix.a.clone()).unwrap();
    assert_eq!(foreign.bytes(), old.bytes());
    assert!(!foreign.same_storage(&old));
    doc.world.meshes[0].paint.as_mut().unwrap().image = foreign;
    let mut r = Renderer::new();
    r.enable_replay_phases();
    let mismatched_before = raster(&mut r, &doc);
    stale(doc.finish_base_color_reload(0, lease, result).unwrap_err());
    assert_eq!(doc.view_revision(), stamp);
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), before);
    assert!(doc.scene.images[0].same_storage(&old));
    assert!(!paint(&doc, 0).same_storage(&old));
    assert!(!doc.dirty() && !doc.can_undo() && !doc.can_redo());
    assert_eq!(raster(&mut r, &doc), mismatched_before);
    assert_eq!(fs::read(&fix.source).unwrap(), fix.authored);
}

#[test]
fn shared_native_f8_appends_only_selected_paint_and_roundtrips_exact_history() {
    let fix = Fixture::new();
    let mut native: Value = serde_json::from_slice(&fix.authored).unwrap();
    native["objects"][1]["base_color_texture"]["image"] = json!(0);
    let source = serde_json::to_vec(&native).unwrap();
    fs::write(&fix.source, &source).unwrap();
    let mut editor = fix.editor();
    let mut held = Held::new(&fix);
    let mut r = Renderer::new();
    r.enable_replay_phases();
    let (shown, before) = held.presented(&editor, &mut r);
    let before_scene = serde_json::to_vec(&editor.doc.scene).unwrap();
    let table = editor.doc.scene.images.clone();
    let guard = LiveGuard::new(&editor.doc);
    let mut effect = Effects::default();
    held.reload
        .request(&mut editor, Some(shown), pressed_f8(), true, &mut effect);
    assert!(
        held.reload.needs_pump(true),
        "F8 must start for the presented shared OPAQUE owner: {}",
        editor.state.status.text
    );
    assert_eq!(
        held.entered.recv_timeout(TIMEOUT).unwrap(),
        fix.reload.to_str().unwrap()
    );
    assert_eq!(raster(&mut r, &editor.doc), before);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    held.ready();
    let mut pending = Effects::default();
    held.reload.advance(&mut editor, None, &mut pending);
    assert!(!pending.paint && !pending.world && !editor.doc.dirty());
    assert_eq!(raster(&mut r, &editor.doc), before);
    let mut applied = Effects::default();
    held.reload.advance(&mut editor, Some(shown), &mut applied);
    assert!(applied.paint && !applied.world && editor.doc.can_undo());
    let after = raster(&mut r, &editor.doc);
    target_only(&before, &after);
    let assert_tail = |doc: &Document| {
        assert_eq!(doc.scene.images.len(), 5);
        assert!(doc.scene.images[..4]
            .iter()
            .zip(&table)
            .all(|(a, b)| a.same_storage(b)));
        assert!(paint(doc, 0).same_storage(&doc.scene.images[4]));
        assert_eq!(paint(doc, 0).bytes(), fix.b);
        assert!(paint(doc, 1).same_storage(&table[0]));
        assert_eq!(doc.scene.objects[0].base_color_texture.unwrap().image, 4);
        assert_eq!(doc.scene.objects[1].base_color_texture.unwrap().image, 0);
        assert_eq!(
            doc.world
                .meshes
                .iter()
                .map(geometry_words)
                .collect::<Vec<_>>(),
            guard.rows
        );
        assert_eq!(
            doc.world
                .meshes
                .iter()
                .map(allocation_words)
                .collect::<Vec<_>>(),
            guard.slots
        );
        let mesh = &doc.world.meshes[0];
        let normal = mesh.normal_paint.as_ref().unwrap();
        assert!(normal.image.same_storage(&table[1]));
        assert!(Arc::ptr_eq(&normal.tangents, &guard.tangent));
        assert!(mesh
            .metallic_roughness
            .as_ref()
            .unwrap()
            .same_storage(&table[2]));
        assert_eq!(
            mesh.paint.as_ref().unwrap().alpha_factor.to_bits(),
            0.625_f32.to_bits()
        );
    };
    assert_tail(&editor.doc);
    let tail = editor.doc.scene.images[4].clone();
    let after_scene = serde_json::to_vec(&editor.doc.scene).unwrap();
    let ui = editor.layout(CANVAS);
    let mut undone = Effects::default();
    editor.action(Action::Undo, false, &ui, &mut undone);
    assert!(undone.paint && !undone.world && editor.doc.can_redo());
    assert_eq!(editor.doc.scene.images.len(), 4);
    assert!(paint(&editor.doc, 0).same_storage(&table[0]));
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), before_scene);
    assert_eq!(raster(&mut r, &editor.doc), before);
    let mut redone = Effects::default();
    editor.action(Action::Redo, false, &ui, &mut redone);
    assert!(redone.paint && !redone.world && !editor.doc.can_redo());
    assert_tail(&editor.doc);
    assert!(tail.same_storage(&editor.doc.scene.images[4]));
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), after_scene);
    assert_eq!(raster(&mut r, &editor.doc), after);
    assert_eq!(fs::read(&fix.source).unwrap(), source);
    assert_eq!(fs::read(&fix.reload).unwrap(), fix.b);

    let saved = Remove(editor.doc.save_copy().unwrap());
    let other_room = fix.room.join("relocated shared paint");
    fs::create_dir(&other_room).unwrap();
    let moved = other_room.join("native only.scene.json");
    fs::copy(&saved.0, &moved).unwrap();
    fs::rename(&fix.source, fix.room.join("original source removed.json")).unwrap();
    fs::remove_file(&fix.reload).unwrap();
    let reopened = fix.document(&moved);
    let mut independent = Renderer::new();
    independent.enable_replay_phases();
    assert_eq!(raster(&mut independent, &reopened), after);
    assert_eq!(serde_json::to_vec(&reopened.scene).unwrap(), after_scene);
    let exported = fix.read_export(&moved, "relocated paint.glb");
    assert_eq!(
        glb_material_images(&exported),
        [
            fix.b.clone(),
            fix.normal.clone(),
            fix.mr.clone(),
            fix.a.clone()
        ]
    );
}

fn shared_fixture(fix: &Fixture) -> Value {
    let mut native: Value = serde_json::from_slice(&fix.authored).unwrap();
    native["objects"][1]["base_color_texture"]["image"] = json!(0);
    native
}

fn reopen_modified(fix: &Fixture, native: &Value) -> Document {
    fs::write(&fix.source, serde_json::to_vec(native).unwrap()).unwrap();
    fix.document(&fix.source)
}

fn apply_candidate(doc: &mut Document, fix: &Fixture) -> bool {
    let (lease, work) = doc.begin_base_color_reload(0).unwrap();
    let next = read_base_color_reload_png(fix.reload.to_str().unwrap()).unwrap();
    let ready = work.decode(next).unwrap();
    doc.finish_base_color_reload(0, lease, ready).unwrap()
}

fn assert_exact_table(actual: &[Image], expected: &[Image]) {
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().zip(expected).all(|(a, b)| a.same_storage(b)));
}

#[test]
fn shared_old_image_keeps_own_and_foreign_normal_and_metallic_roughness_roles() {
    let fix = Fixture::new();
    for (owner, role) in [
        (0, "normal_texture"),
        (0, "metallic_roughness_texture"),
        (1, "normal_texture"),
        (1, "metallic_roughness_texture"),
    ] {
        let mut native: Value = serde_json::from_slice(&fix.authored).unwrap();
        native["objects"][owner][role] = native["objects"][0][role].clone();
        native["objects"][owner][role]["image"] = json!(0);
        let mut doc = reopen_modified(&fix, &native);
        let old_table = doc.scene.images.clone();
        let mut r = Renderer::new();
        r.enable_replay_phases();
        let before = raster(&mut r, &doc);
        assert!(apply_candidate(&mut doc, &fix));
        assert_eq!(doc.scene.images.len(), 5);
        assert_exact_table(&doc.scene.images[..4], &old_table);
        let serialized = serde_json::to_value(&doc.scene).unwrap();
        assert_eq!(
            serialized["objects"][owner][role],
            native["objects"][owner][role]
        );
        assert_eq!(serialized["objects"][0]["base_color_texture"]["image"], 4);
        assert!(paint(&doc, 1).same_storage(&old_table[3]));
        let mesh = &doc.world.meshes[owner];
        let data = if role == "normal_texture" {
            &mesh.normal_paint.as_ref().unwrap().image
        } else {
            mesh.metallic_roughness.as_ref().unwrap()
        };
        assert!(data.same_storage(&old_table[0]));
        let after = raster(&mut r, &doc);
        target_only(&before, &after);
        assert!(doc.undo().unwrap());
        assert_exact_table(&doc.scene.images, &old_table);
        assert_eq!(raster(&mut r, &doc), before);
        assert!(doc.redo().unwrap());
        assert_eq!(raster(&mut r, &doc), after);
    }
}

#[test]
fn full_table_exact_reuse_preserves_current_first_then_lowest_warm_alias_and_redo() {
    let fix = Fixture::new();
    let mut native = shared_fixture(&fix);
    native["objects"][0]["base_color_texture"]["image"] = json!(9);
    native["objects"][1]["base_color_texture"]["image"] = json!(9);
    let table = native["images"].as_array_mut().unwrap();
    table.resize(crate::texture::MAX_IMAGES, json!(STANDARD.encode(&fix.a)));
    table[10] = json!(STANDARD.encode(&fix.b));
    table[14] = table[10].clone();
    let mut doc = reopen_modified(&fix, &native);
    let originally = serde_json::to_vec(&doc.scene).unwrap();
    let old = doc.scene.images.clone();
    let mut r = Renderer::new();
    r.enable_replay_phases();
    let before = raster(&mut r, &doc);
    fs::write(&fix.reload, &fix.a).unwrap();
    assert!(!apply_candidate(&mut doc, &fix));
    assert!(paint(&doc, 0).same_storage(&old[9]));
    assert!(!doc.dirty() && !doc.can_undo() && !doc.can_redo());
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), originally);
    fs::write(&fix.reload, &fix.b).unwrap();
    assert!(apply_candidate(&mut doc, &fix));
    assert_exact_table(&doc.scene.images, &old);
    assert!(paint(&doc, 0).same_storage(&old[10]));
    assert!(!paint(&doc, 0).same_storage(&old[14]));
    assert!(paint(&doc, 1).same_storage(&old[9]));
    let reusing = serde_json::to_vec(&doc.scene).unwrap();
    assert_eq!(reusing.len(), originally.len() + 1);
    let after = raster(&mut r, &doc);
    target_only(&before, &after);
    assert!(doc.undo().unwrap());
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), originally);
    assert_eq!(raster(&mut r, &doc), before);
    // Novel file at MAX_IMAGES may be read, but cannot append or silently
    // overwrite an existing slot; failure cannot clear redo.
    let next = png(1, 1, png::ColorType::Rgb, &[9, 18, 245]);
    fs::write(&fix.reload, &next).unwrap();
    let (lease, work) = doc.begin_base_color_reload(0).unwrap();
    let input = read_base_color_reload_png(fix.reload.to_str().unwrap()).unwrap();
    assert!(matches!(work.decode(input), Err(why) if why.code == "texture_budget"));
    drop(lease);
    assert!(doc.can_redo() && !doc.dirty());
    assert_exact_table(&doc.scene.images, &old);
    assert_eq!(raster(&mut r, &doc), before);
    assert!(doc.redo().unwrap());
    assert!(paint(&doc, 0).same_storage(&old[10]));
    assert_exact_table(&doc.scene.images, &old);
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), reusing);
    assert_eq!(raster(&mut r, &doc), after);
}

#[test]
fn late_table_identity_and_exact_tail_ownership_refusals_do_not_lose_history() {
    let fix = Fixture::new();
    let native = shared_fixture(&fix);
    let mut doc = reopen_modified(&fix, &native);
    let (lease, work) = doc.begin_base_color_reload(0).unwrap();
    let input = read_base_color_reload_png(fix.reload.to_str().unwrap()).unwrap();
    let ready = work.decode(input).unwrap();
    // A byte-equal foreign identity in any snapshot row proves that the
    // worker's table is no longer the exact authored one it reserved.
    let foreign = Image::new(doc.scene.images[3].bytes().to_vec()).unwrap();
    doc.scene.images[3] = foreign;
    let mark = serde_json::to_vec(&doc.scene).unwrap();
    let stamp = doc.view_revision();
    let err = doc.finish_base_color_reload(0, lease, ready).unwrap_err();
    assert_eq!(
        err.downcast_ref::<crate::SceneError>().unwrap().code,
        "base_color_reload_stale"
    );
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), mark);
    assert_eq!(doc.view_revision(), stamp);
    assert!(!doc.can_undo() && !doc.can_redo());
    assert!(paint(&doc, 0).same_storage(&doc.scene.images[0]));

    for other in [
        "base_color_texture",
        "normal_texture",
        "metallic_roughness_texture",
        "foreign tail Arc",
    ] {
        let mut doc = reopen_modified(&fix, &native);
        assert!(apply_candidate(&mut doc, &fix));
        match other {
            "base_color_texture" => {
                doc.scene.objects[1]
                    .base_color_texture
                    .as_mut()
                    .unwrap()
                    .image = 4
            }
            "normal_texture" => doc.scene.objects[0].normal_texture.as_mut().unwrap().image = 4,
            "metallic_roughness_texture" => {
                doc.scene.objects[0]
                    .metallic_roughness_texture
                    .as_mut()
                    .unwrap()
                    .image = 4
            }
            "foreign tail Arc" => {
                let a = Image::new(fix.b.clone()).unwrap();
                doc.world.meshes[0].paint.as_mut().unwrap().image = a.clone();
                doc.scene.images[4] = a;
            }
            _ => unreachable!(),
        }
        let table = doc.scene.images.clone();
        let before = serde_json::to_vec(&doc.scene).unwrap();
        let generation = doc.view_revision();
        let mut r = Renderer::new();
        r.enable_replay_phases();
        let frame = raster(&mut r, &doc);
        let err = doc.undo().unwrap_err();
        assert_eq!(
            err.downcast_ref::<crate::SceneError>().unwrap().code,
            "base_color_reload_stale",
            "{other}"
        );
        assert_eq!(doc.view_revision(), generation);
        assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), before);
        assert_exact_table(&doc.scene.images, &table);
        assert!(doc.can_undo() && !doc.can_redo());
        assert_eq!(raster(&mut r, &doc), frame);
    }

    let mut doc = reopen_modified(&fix, &native);
    assert!(apply_candidate(&mut doc, &fix));
    assert!(doc.undo().unwrap());
    // An occupied tail is not a place to restore old history, even if its
    // file bytes equal the remembered candidate exactly.
    doc.scene.images.push(Image::new(fix.b.clone()).unwrap());
    let table = doc.scene.images.clone();
    let before = serde_json::to_vec(&doc.scene).unwrap();
    let err = doc.redo().unwrap_err();
    assert_eq!(
        err.downcast_ref::<crate::SceneError>().unwrap().code,
        "base_color_reload_stale"
    );
    assert_exact_table(&doc.scene.images, &table);
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), before);
    assert!(!doc.can_undo() && doc.can_redo());
}

#[test]
fn shared_ready_f8_cannot_cross_selection_or_authored_aba_and_a_fresh_request_can() {
    for selection in [true, false] {
        let fix = Fixture::new();
        let native = shared_fixture(&fix);
        let mut editor = Editor::new(reopen_modified(&fix, &native));
        editor.state.static_add_input = true;
        let original = fs::read(&fix.source).unwrap();
        let table = editor.doc.scene.images.clone();
        let mut held = Held::new(&fix);
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let (shown, frame) = held.presented(&editor, &mut renderer);
        let stamp = editor.doc.view_revision();
        held.begin(&mut editor, shown, &fix.reload);
        held.ready();
        let layout = editor.layout(CANVAS);
        let mut user = Effects::default();
        if selection {
            editor.action(Action::Select(1), false, &layout, &mut user);
            editor.action(Action::Select(0), false, &layout, &mut user);
        } else {
            editor.action(Action::Step(Field::Red, -1), false, &layout, &mut user);
            assert!(editor.doc.dirty());
            editor.action(Action::Undo, false, &layout, &mut user);
        }
        assert_eq!(editor.state.selected, 0);
        assert_eq!(editor.doc.view_revision(), stamp);
        let mut late = Effects::default();
        held.reload.advance(&mut editor, Some(shown), &mut late);
        assert!(!late.paint && !late.world && !editor.doc.dirty());
        assert!(!editor.doc.can_undo());
        assert_eq!(editor.doc.can_redo(), !selection);
        assert_exact_table(&editor.doc.scene.images, &table);
        assert!(paint(&editor.doc, 0).same_storage(&table[0]));
        assert!(paint(&editor.doc, 1).same_storage(&table[0]));
        assert_eq!(raster(&mut renderer, &editor.doc), frame);

        let (presented, _) = held.presented(&editor, &mut renderer);
        held.begin(&mut editor, presented, &fix.reload);
        held.ready();
        let mut accepted = Effects::default();
        held.reload
            .advance(&mut editor, Some(presented), &mut accepted);
        assert!(accepted.paint && !accepted.world && editor.doc.can_undo());
        assert_eq!(editor.doc.scene.images.len(), 5);
        assert_exact_table(&editor.doc.scene.images[..4], &table);
        assert!(paint(&editor.doc, 0).same_storage(&editor.doc.scene.images[4]));
        assert!(paint(&editor.doc, 1).same_storage(&table[0]));
        target_only(&frame, &raster(&mut renderer, &editor.doc));
        assert_eq!(fs::read(&fix.source).unwrap(), original);
        assert_eq!(fs::read(&fix.reload).unwrap(), fix.b);
    }
}

#[path = "desktop_r117_mapped_reload_tests.rs"]
mod mapped_reload;

fn without_first_paint(fix: &Fixture) -> Vec<u8> {
    let mut scene: Value = serde_json::from_slice(&fix.authored).unwrap();
    let objects = scene["objects"].as_array_mut().unwrap();
    assert!(objects[0]
        .as_object_mut()
        .unwrap()
        .remove("base_color_texture")
        .is_some());
    // An ordinary finite terrain object contributes two real generated
    // meshes before the selected panel, so object row 1 is not mesh slot 1.
    objects.insert(
        0,
        json!({
            "id": "terrain-before-owner", "position": [64,-4,64],
            "geometry": {"kind":"terrain","seed":77,"min_chunk":[0,0],"chunks":[2,1],
                         "chunk_size":4.0,"height":0.75,"resolution":8,"lod_pixels":0.0},
            "material": {"base_color":[0.25,0.5,0.25],"roughness":0.8,"metallic":0.0}
        }),
    );
    let bytes = serde_json::to_vec(&scene).unwrap();
    fs::write(&fix.source, &bytes).unwrap();
    bytes
}

#[test]
fn first_base_color_f8_accepts_the_presented_unbound_uv_owner() {
    let fix = Fixture::new();
    let original = without_first_paint(&fix);
    let argv = [
        "window",
        "--scene",
        fix.source.to_str().unwrap(),
        FLAG,
        fix.reload.to_str().unwrap(),
        crate::stock_top_texture_command::BASE_COLOR_ATTACH_FLAG,
    ]
    .map(str::to_owned);
    let opts = Options::parse(&argv).unwrap();
    let mut editor =
        Editor::new(Document::from_window_input(window_input(&opts).unwrap()).unwrap());
    editor.state.static_add_input = true;
    let layout = editor.layout(CANVAS);
    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    assert_eq!(editor.doc.scene.objects[1].id, "target");
    assert!(editor.doc.scene.objects[1].base_color_texture.is_none());
    assert_eq!(editor.doc.world.meshes.len(), 4);
    assert_eq!(editor.doc.world.meshes[2].uv.len(), 4);
    assert!(editor.doc.world.meshes[2].paint.is_none());
    assert!(editor.doc.world.meshes[2].normal_paint.is_some());
    assert!(editor.doc.world.meshes[2].metallic_roughness.is_some());
    assert!(editor.doc.world.meshes[3].paint.is_some());
    let config = crate::base_color_reload_config(&opts).unwrap().unwrap();
    let mut held = Held::for_attach(BaseColorReload::configured(config, opts.base_color_attach));
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let (shown, before) = held.presented(&editor, &mut renderer);
    let mut effects = Effects::default();
    held.reload
        .request(&mut editor, Some(shown), pressed_f8(), true, &mut effects);
    assert!(
        held.reload.needs_pump(true),
        "F8 must start first base-color attach on emitted mesh 2, not object row 1: {}",
        editor.state.status.text
    );
    assert_eq!(
        held.entered.recv_timeout(TIMEOUT).unwrap(),
        fix.reload.to_str().unwrap()
    );
    assert_eq!(raster(&mut renderer, &editor.doc), before);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    assert_eq!(fs::read(&fix.source).unwrap(), original);
    held.ready();
    let mut applied = Effects::default();
    held.reload.advance(&mut editor, Some(shown), &mut applied);
    assert!(applied.paint && !applied.world && editor.doc.can_undo());
    let binding = editor.doc.scene.objects[1].base_color_texture.unwrap();
    assert_eq!(binding.image, 4);
    assert_eq!(binding.alpha_factor.to_bits(), 1.0_f32.to_bits());
    assert!(binding.alpha_cutoff.is_none());
    assert_eq!(paint(&editor.doc, 2).bytes(), fix.b);
    assert!(editor.doc.world.meshes[1].paint.is_none());
    target_only(&before, &raster(&mut renderer, &editor.doc));
    assert_eq!(fs::read(&fix.source).unwrap(), original);
}

fn attachment_editor(fix: &Fixture, source_flag: &str, path: &Path) -> (Editor, BaseColorReload) {
    let args = [
        "window",
        "--scene",
        fix.source.to_str().unwrap(),
        source_flag,
        path.to_str().unwrap(),
        crate::stock_top_texture_command::BASE_COLOR_ATTACH_FLAG,
    ]
    .map(str::to_owned);
    let opts = Options::parse(&args).unwrap();
    let mut editor =
        Editor::new(Document::from_window_input(window_input(&opts).unwrap()).unwrap());
    editor.state.static_add_input = true;
    let layout = editor.layout(CANVAS);
    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    let config = crate::base_color_reload_config(&opts).unwrap().unwrap();
    (
        editor,
        BaseColorReload::configured(config, opts.base_color_attach),
    )
}

fn attachment_frame(editor: &Editor, reload: &mut BaseColorReload) -> BaseColorFrame {
    let frame = BaseColorFrame::new(
        editor,
        &editor.layout(CANVAS),
        (640, 480),
        CANVAS,
        BaseColorRaster::new(editor),
    )
    .unwrap();
    reload.submitted(Some(frame));
    reload.submitted(Some(frame));
    frame
}

fn native_attachment_map(fix: &Fixture, map: &Path) {
    fs::write(
        map,
        serde_json::to_vec(&json!({"version":1,"objects":[
            {"id":"target","png":fix.reload.file_name().unwrap().to_str().unwrap()},
            {"id":"other-owner","png":"never requested.png"}
        ]}))
        .unwrap(),
    )
    .unwrap();
}

#[test]
fn first_base_color_map_is_lazy_and_undo_redo_and_relocated_save_preserve_exact_roles() {
    let fix = Fixture::new();
    let source_guard = without_first_paint(&fix);
    let map_file = fix.room.join("approved attachment map.json");
    native_attachment_map(&fix, &map_file);
    let (mut editor, mut reload) = attachment_editor(&fix, "--base-color-reload-map", &map_file);
    let (send, read) = sync_channel(4);
    reload.observe_mapped_reads(move |path| send.send(path.to_owned()).unwrap());
    assert!(read.try_recv().is_err() && !fix.room.join("never requested.png").exists());

    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let before = raster(&mut renderer, &editor.doc);
    let base_scene = serde_json::to_vec(&editor.doc.scene).unwrap();
    let allocations = editor
        .doc
        .world
        .meshes
        .iter()
        .map(allocation_words)
        .collect::<Vec<_>>();
    let geometry = editor
        .doc
        .world
        .meshes
        .iter()
        .map(geometry_words)
        .collect::<Vec<_>>();
    let table = editor.doc.scene.images.clone();
    let frame = attachment_frame(&editor, &mut reload);
    let normal = editor.doc.world.meshes[2].normal_paint.as_ref().unwrap();
    let tangent = Arc::clone(&normal.tangents);
    let own_material = editor.doc.scene.objects[1].material;
    reload.request(
        &mut editor,
        Some(frame),
        pressed_f8(),
        true,
        &mut Effects::default(),
    );
    assert_eq!(
        read.recv_timeout(TIMEOUT).unwrap(),
        fix.reload.file_name().unwrap().to_str().unwrap()
    );
    assert!(reload.wait_ready_for_test(TIMEOUT));
    reload.advance(&mut editor, None, &mut Effects::default());
    assert_eq!(raster(&mut renderer, &editor.doc), before);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    let mut effects = Effects::default();
    reload.advance(&mut editor, Some(frame), &mut effects);
    assert!(effects.paint && !effects.world && editor.doc.can_undo());
    assert_eq!(editor.doc.scene.objects[1].material, own_material);
    assert_eq!(
        editor.doc.scene.objects[1]
            .base_color_texture
            .unwrap()
            .alpha_factor
            .to_bits(),
        1.0_f32.to_bits()
    );
    assert_eq!(
        editor.doc.world.meshes[2]
            .paint
            .as_ref()
            .unwrap()
            .alpha_cutoff,
        None
    );
    assert_eq!(editor.doc.scene.images.len(), 5);
    assert_exact_table(&editor.doc.scene.images[..4], &table);
    let attached = editor.doc.scene.images[4].clone();
    assert!(paint(&editor.doc, 2).same_storage(&attached));
    assert_eq!(attached.bytes(), fix.b);
    let normal = editor.doc.world.meshes[2].normal_paint.as_ref().unwrap();
    assert!(normal.image.same_storage(&table[1]) && Arc::ptr_eq(&normal.tangents, &tangent));
    assert!(editor.doc.world.meshes[2]
        .metallic_roughness
        .as_ref()
        .unwrap()
        .same_storage(&table[2]));
    assert!(paint(&editor.doc, 3).same_storage(&table[3]));
    assert!(
        editor.doc.world.meshes[0].paint.is_none() && editor.doc.world.meshes[1].paint.is_none()
    );
    let check_geometry = |doc: &Document| {
        assert_eq!(
            doc.world
                .meshes
                .iter()
                .map(allocation_words)
                .collect::<Vec<_>>(),
            allocations
        );
        assert_eq!(
            doc.world
                .meshes
                .iter()
                .map(geometry_words)
                .collect::<Vec<_>>(),
            geometry
        );
    };
    check_geometry(&editor.doc);
    let painted_scene = serde_json::to_vec(&editor.doc.scene).unwrap();
    let after = raster(&mut renderer, &editor.doc);
    target_only(&before, &after);
    let layout = editor.layout(CANVAS);
    let mut undo = Effects::default();
    editor.action(Action::Undo, false, &layout, &mut undo);
    assert!(undo.paint && !undo.world && !editor.doc.can_undo() && editor.doc.can_redo());
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), base_scene);
    assert_eq!(raster(&mut renderer, &editor.doc), before);
    assert_exact_table(&editor.doc.scene.images, &table);
    check_geometry(&editor.doc);
    let mut redo = Effects::default();
    editor.action(Action::Redo, false, &layout, &mut redo);
    assert!(redo.paint && !redo.world && editor.doc.can_undo() && !editor.doc.can_redo());
    assert_eq!(
        serde_json::to_vec(&editor.doc.scene).unwrap(),
        painted_scene
    );
    assert_eq!(raster(&mut renderer, &editor.doc), after);
    assert!(paint(&editor.doc, 2).same_storage(&attached));
    check_geometry(&editor.doc);

    // Re-arming a bound owner in attach mode does not silently reload it.
    let later = attachment_frame(&editor, &mut reload);
    reload.request(
        &mut editor,
        Some(later),
        pressed_f8(),
        true,
        &mut Effects::default(),
    );
    assert!(!reload.needs_pump(true) && read.try_recv().is_err());
    assert!(editor
        .state
        .status
        .text
        .contains("base_color_attach_profile"));
    assert_eq!(
        serde_json::to_vec(&editor.doc.scene).unwrap(),
        painted_scene
    );
    assert_eq!(fs::read(&fix.source).unwrap(), source_guard);
    let saved = Remove(editor.doc.save_copy().unwrap());
    let moved = fix.room.join("relocated with no loose inputs");
    fs::create_dir(&moved).unwrap();
    let portable = moved.join("sole native.scene.json");
    fs::copy(&saved.0, &portable).unwrap();
    fs::remove_file(&saved.0).unwrap();
    for path in [&fix.source, &fix.reload, &map_file] {
        fs::remove_file(path).unwrap();
    }
    let reopened = fix.document(&portable);
    assert_eq!(serde_json::to_vec(&reopened.scene).unwrap(), painted_scene);
    assert_eq!(paint(&reopened, 2).bytes(), fix.b);
    assert_eq!(raster(&mut renderer, &reopened), after);
    assert_eq!(fs::read_dir(&moved).unwrap().count(), 1);
    let glb = fix.read_export(&portable, "actual relocated export.glb");
    let (meta, data) = {
        assert_eq!(&glb[..4], b"glTF");
        let length = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        assert_eq!(&glb[16..20], b"JSON");
        let end = 20 + length;
        assert_eq!(&glb[end + 4..end + 8], b"BIN\0");
        (
            serde_json::from_slice::<Value>(&glb[20..end]).unwrap(),
            &glb[end + 8..],
        )
    };
    let mat = meta["materials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m.get("normalTexture").is_some())
        .unwrap();
    assert_ne!(mat["alphaMode"], "MASK");
    assert_eq!(
        mat["pbrMetallicRoughness"]["baseColorFactor"],
        json!([0.75, 0.5, 0.875, 1.0])
    );
    let raw = |texture: &Value| {
        let image_index = meta["textures"][texture["index"].as_u64().unwrap() as usize]["source"]
            .as_u64()
            .unwrap() as usize;
        let view_index = meta["images"][image_index]["bufferView"].as_u64().unwrap() as usize;
        let view = &meta["bufferViews"][view_index];
        let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        &data[offset..offset + view["byteLength"].as_u64().unwrap() as usize]
    };
    assert_eq!(raw(&mat["pbrMetallicRoughness"]["baseColorTexture"]), fix.b);
    assert_eq!(
        raw(&mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]),
        fix.mr
    );
    assert_eq!(raw(&mat["normalTexture"]), fix.normal);
}

#[test]
fn first_base_color_late_same_bytes_source_replacement_and_selection_aba_are_not_commits() {
    for case in 0..3 {
        let fix = Fixture::new();
        let authored = without_first_paint(&fix);
        let map_file = fix.room.join("approved late map.json");
        native_attachment_map(&fix, &map_file);
        let mapped = case == 1;
        let (mut editor, mut reload) = attachment_editor(
            &fix,
            if mapped {
                "--base-color-reload-map"
            } else {
                FLAG
            },
            if mapped { &map_file } else { &fix.reload },
        );
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let before = raster(&mut renderer, &editor.doc);
        let clean = serde_json::to_vec(&editor.doc.scene).unwrap();
        let frame = attachment_frame(&editor, &mut reload);
        reload.request(
            &mut editor,
            Some(frame),
            pressed_f8(),
            true,
            &mut Effects::default(),
        );
        assert!(reload.wait_ready_for_test(TIMEOUT));
        if case < 2 {
            let replaced = if mapped { &map_file } else { &fix.reload };
            let next = replaced.with_extension("replacement");
            fs::write(&next, fs::read(replaced).unwrap()).unwrap();
            fs::rename(&next, replaced).unwrap();
        } else {
            let layout = editor.layout(CANVAS);
            editor.action(Action::Select(2), false, &layout, &mut Effects::default());
            editor.action(Action::Select(1), false, &layout, &mut Effects::default());
        }
        let mut effects = Effects::default();
        reload.advance(&mut editor, Some(frame), &mut effects);
        assert!(!effects.paint && !effects.world && !editor.doc.dirty() && !editor.doc.can_undo());
        assert!(!reload.needs_pump(true));
        match case {
            0 => assert!(editor.state.status.text.contains("input_changed")),
            1 => assert!(editor
                .state
                .status
                .text
                .contains("base_color_reload_map_changed")),
            _ => assert!(editor.state.status.text.contains("cancelled")),
        }
        assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), clean);
        assert_eq!(raster(&mut renderer, &editor.doc), before);
        assert_eq!(fs::read(&fix.source).unwrap(), authored);
    }
}

#[test]
fn first_base_color_reuses_exact_full_table_at_lowest_slot_or_refuses_before_decode() {
    let fix = Fixture::new();
    let mut native: Value = serde_json::from_slice(&without_first_paint(&fix)).unwrap();
    let images = native["images"].as_array_mut().unwrap();
    images.resize(crate::texture::MAX_IMAGES, json!(STANDARD.encode(&fix.a)));
    images[10] = json!(STANDARD.encode(&fix.b));
    images[14] = images[10].clone();
    let mut doc = reopen_modified(&fix, &native);
    let source = serde_json::to_vec(&doc.scene).unwrap();
    let old = doc.scene.images.clone();
    let (lease, work) = doc.begin_base_color_attach(1).unwrap();
    let input = Image::new(fix.b.clone()).unwrap();
    let (ready, visits) = crate::texture::measured_generic_inflate(|| work.decode(input));
    assert_eq!(visits, [0; 3]);
    assert!(doc
        .finish_base_color_attach(1, lease, ready.unwrap())
        .unwrap());
    assert_eq!(doc.scene.objects[1].base_color_texture.unwrap().image, 10);
    assert!(paint(&doc, 2).same_storage(&old[10]));
    assert!(!paint(&doc, 2).same_storage(&old[14]));
    assert_exact_table(&doc.scene.images, &old);
    assert!(doc.undo().unwrap());
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), source);
    let (lease, work) = doc.begin_base_color_attach(1).unwrap();
    let foreign = Image::new(png(1, 1, png::ColorType::Rgb, &[9, 17, 210])).unwrap();
    let (result, visits) = crate::texture::measured_generic_inflate(|| work.decode(foreign));
    assert!(matches!(result, Err(why) if why.code == "texture_budget"));
    assert_eq!(visits, [0; 3]);
    drop(lease);
    assert!(doc.can_redo() && !doc.dirty());
    assert_exact_table(&doc.scene.images, &old);
    assert!(doc.redo().unwrap());
    assert!(paint(&doc, 2).same_storage(&old[10]));
}

#[test]
fn first_base_color_empty_table_exact_native_cap_checks_before_any_inflate() {
    use crate::{
        scene::MAX_SCENE_BYTES,
        texture::{measured_generic_inflate, Binding},
    };

    let fix = Fixture::new();
    let mut scene: Value = serde_json::from_slice(&fix.authored).unwrap();
    scene.as_object_mut().unwrap().remove("images");
    let mut target = scene["objects"][0].clone();
    for field in [
        "base_color_texture",
        "normal_texture",
        "metallic_roughness_texture",
    ] {
        target.as_object_mut().unwrap().remove(field);
    }
    let filler = json!({
        "id":"large-repeated-faces","position":[4000,0,0],
        "geometry":{
            "kind":"mesh",
            "positions":([[0,0,0],[1,0,0],[0,1,0]].repeat(4)),
            "normals":([[0,0,1];12]),
            "uv":([[0,0],[1,0],[0,1]].repeat(4)),
            "indices":(0_u32..12).collect::<Vec<_>>(),
        },
        "material":{"base_color":[0.25,0.5,0.75],"roughness":0.5,"metallic":0.0}
    });
    scene["objects"] = json!([target, filler]);
    let pad_png = STANDARD.encode(padded_png(&fix.a, 35 * 1024 * 1024));
    scene["images"] = json!([pad_png]);
    let small = reopen_modified(&fix, &scene);
    let canonical = serde_json::to_string(&small.scene).unwrap();
    let mut independently_painted = small.scene.clone(); // Oracle only.
    independently_painted
        .images
        .push(Image::new(fix.b.clone()).unwrap());
    independently_painted.objects[0].base_color_texture = Some(Binding {
        filter: crate::texture::BaseColorFilter::Nearest,
        image: 1,
        alpha_factor: 1.0,
        alpha_cutoff: None,
    });
    let increase = serde_json::to_vec(&independently_painted).unwrap().len() - canonical.len();
    let filler_key = "\"indices\":[0,1,2,3,4,5,6,7,8,9,10,11]";
    assert_eq!(canonical.matches(filler_key).count(), 1);
    let budget = MAX_SCENE_BYTES - canonical.len() - increase;
    let (faces, long) = (budget / 6, budget % 6);
    let long_face = ",0,10,2"; // 10 is the same authored position as 1.
    let replacement = format!(
        "{}{}{}]",
        filler_key.strip_suffix(']').unwrap(),
        ",0,1,2".repeat(faces - long),
        long_face.repeat(long)
    );
    let before = canonical.replace(filler_key, &replacement);
    assert_eq!(before.len() + increase, MAX_SCENE_BYTES);
    fs::write(&fix.source, before.as_bytes()).unwrap();
    let mut doc = fix.document(&fix.source);
    assert_eq!(doc.scene.images.len(), 1);
    assert!(doc.scene.objects[0].base_color_texture.is_none());
    assert_eq!(doc.scene.compact_save_size().unwrap(), before.len());

    // A real valid extra ancillary chunk makes the new embedded scene exceed
    // the cap, not the PNG/source budget; the inflater must never be reached.
    let insert = fix.b.len() - 12;
    let mut big_png = fix.b[..insert].to_vec();
    let text = b"tEXtTest\0the compact scene boundary";
    big_png.extend_from_slice(&((text.len() - 4) as u32).to_be_bytes());
    big_png.extend_from_slice(text);
    big_png.extend_from_slice(&crc32fast::hash(text).to_be_bytes());
    big_png.extend_from_slice(&fix.b[insert..]);
    let (lease, work) = doc.begin_base_color_attach(0).unwrap();
    let image = Image::new(big_png).unwrap();
    let (refused, visits) = measured_generic_inflate(|| work.decode(image));
    assert!(matches!(refused, Err(why) if why.code == "budget_exceeded" && why.path == "$"));
    assert_eq!(visits, [0; 3]);
    drop(lease);
    assert_eq!(doc.scene.images.len(), 1);
    assert!(doc.scene.objects[0].base_color_texture.is_none() && !doc.dirty() && !doc.can_undo());

    let (lease, work) = doc.begin_base_color_attach(0).unwrap();
    let image = Image::new(fix.b.clone()).unwrap();
    let (ready, visits) = measured_generic_inflate(|| work.decode(image));
    assert_eq!(visits, [1; 3]);
    assert!(doc
        .finish_base_color_attach(0, lease, ready.unwrap())
        .unwrap());
    assert_eq!(doc.scene.images.len(), 2);
    assert!(paint(&doc, 0).same_storage(&doc.scene.images[1]));
    assert_eq!(doc.scene.compact_save_size().unwrap(), MAX_SCENE_BYTES);
    assert_eq!(
        serde_json::to_vec(&doc.scene).unwrap().len(),
        MAX_SCENE_BYTES
    );
    assert!(doc.undo().unwrap());
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), before.as_bytes());
    assert!(doc.redo().unwrap());
    assert_eq!(doc.scene.compact_save_size().unwrap(), MAX_SCENE_BYTES);
    assert_eq!(fs::read(&fix.source).unwrap(), before.as_bytes());
}

#[test]
fn first_base_color_final_guard_leaves_all_state_untouched_on_late_replaced_png() {
    let fix = Fixture::new();
    let authored = without_first_paint(&fix);
    let mut doc = fix.document(&fix.source);
    let source = crate::stock_top_texture_command::BaseColorReloadConfig::Single(
        fix.reload.to_str().unwrap().to_owned(),
    );
    let (lease, work) = doc.begin_base_color_attach(1).unwrap();
    let (image, pinned) = source
        .grant(Some("target"))
        .unwrap()
        .read_for_attach()
        .unwrap();
    let ready = work.decode(image).unwrap();
    let old = serde_json::to_vec(&doc.scene).unwrap();
    let stamp = doc.view_revision();
    let err = doc
        .finish_base_color_attach_guarded(1, lease, ready, || {
            let replacement = fix.reload.with_extension("replacement");
            fs::write(&replacement, &fix.b).unwrap();
            fs::rename(&replacement, &fix.reload).unwrap();
            pinned.check()
        })
        .unwrap_err();
    assert!(err.to_string().contains("input_changed"));
    assert_eq!(doc.view_revision(), stamp);
    assert_eq!(serde_json::to_vec(&doc.scene).unwrap(), old);
    assert!(
        doc.world.meshes[2].paint.is_none() && !doc.dirty() && !doc.can_undo() && !doc.can_redo()
    );
    assert_eq!(fs::read(&fix.source).unwrap(), authored);
}

fn shared_clear_fixture(fix: &Fixture) -> Vec<u8> {
    let terrain = without_first_paint(fix);
    let mut scene: Value = serde_json::from_slice(&terrain).unwrap();
    // The target, its own N/MR maps and the other panel all reference the
    // same physical table row. Other unused rows must survive a clear too.
    scene["objects"][1]["base_color_texture"] = json!({"image":1,"alpha_factor":0.625});
    scene["objects"][1]["metallic_roughness_texture"]["image"] = json!(1);
    scene["objects"][2]["base_color_texture"]["image"] = json!(1);
    let bytes = serde_json::to_vec(&scene).unwrap();
    fs::write(&fix.source, &bytes).unwrap();
    bytes
}

const CLEAR_BASE_PNG_CLICK: (usize, usize) = (150, 190);

fn native_clear_inspector(editor: &Editor, frame: &Frame) -> Vec<u32> {
    let layout = editor.layout(CANVAS);
    let mut composed = vec![0; (CANVAS.0 * CANVAS.1) as usize];
    super::ui::paint(
        &mut composed,
        &super::ui::Screen {
            layout: &layout,
            state: &editor.state,
            doc: &editor.doc,
            camera: &editor.doc.scene.camera,
            viewport: &frame.rgb,
            viewport_size: SIZE,
            stats: "",
            animation: None,
            terrain_live: editor.doc.preview.is_live(),
            terrain_text: None,
            anchor_overlay: None,
        },
    );
    composed
}

#[test]
fn clear_base_color_has_an_explicit_action_on_the_presented_shared_paint_owner() {
    let fix = Fixture::new();
    let source = shared_clear_fixture(&fix);
    let mut editor = Editor::new(fix.document(&fix.source));
    editor.state.static_add_input = true;
    let layout = editor.layout(CANVAS);
    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    let layout = editor.layout(CANVAS);
    assert_eq!(editor.doc.scene.objects[1].id, "target");
    assert_eq!(editor.doc.world.meshes.len(), 4);
    assert!(editor.doc.world.meshes[1].paint.is_none());
    assert_eq!(paint(&editor.doc, 2).bytes(), fix.normal);
    assert!(paint(&editor.doc, 2).same_storage(paint(&editor.doc, 3)));
    assert!(editor.doc.world.meshes[2].normal_paint.is_some());
    assert!(editor.doc.world.meshes[2].metallic_roughness.is_some());
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    assert_eq!(fs::read(&fix.source).unwrap(), source);
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let rendered = raster(&mut renderer, &editor.doc);
    let composed = native_clear_inspector(&editor, &rendered);
    let native = (CANVAS.0 as usize, CANVAS.1 as usize);
    assert_ne!(composed[200 * native.0 + 300], 0);
    assert!(BaseColorFrame::new(
        &editor,
        &layout,
        native,
        CANVAS,
        BaseColorRaster::new(&editor)
    )
    .is_some());
    let hit = layout.hit(
        CLEAR_BASE_PNG_CLICK,
        &editor.state,
        &editor.doc.scene.objects,
    );
    assert_eq!(
        format!("{hit:?}"),
        "Some(ClearBaseColor)",
        "the painted native Inspector must expose an explicit Clear base PNG click on selected authored row 1 / actual mesh 2",
    );
}

use super::{
    anchor::RasterStamp,
    base_color_clear::{ClearBaseColor, ClearBaseColorFrame},
};

const CLEAR_NATIVE: (usize, usize) = (CANVAS.0 as usize, CANVAS.1 as usize);

fn select_clear_target(editor: &mut Editor) {
    editor.state.static_add_input = true;
    let layout = editor.layout(CANVAS);
    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
}

fn clear_frame(editor: &Editor, rendered: &Frame, number: u64) -> ClearBaseColorFrame {
    let layout = editor.layout(CANVAS);
    let composed = native_clear_inspector(editor, rendered);
    let (x, y) = CLEAR_BASE_PNG_CLICK;
    assert_ne!(
        composed[y * CLEAR_NATIVE.0 + x],
        composed[y * CLEAR_NATIVE.0 + 212],
        "the accepted hit must have visible inspector chrome"
    );
    ClearBaseColorFrame::new(
        editor,
        &layout,
        CLEAR_NATIVE,
        RasterStamp {
            number,
            revision: editor.doc.view_revision(),
            camera: editor.doc.scene.camera,
            canvas: CANVAS,
            viewport: layout.viewport,
            raster: SIZE,
        },
        BaseColorRaster::new(editor),
    )
    .unwrap()
}

fn click_clear_color(
    clear: &mut ClearBaseColor,
    editor: &mut Editor,
    candidate: Option<ClearBaseColorFrame>,
    genuine: Option<(usize, usize)>,
) -> Effects {
    let layout = editor.layout(CANVAS);
    let hit = layout.hit(
        CLEAR_BASE_PNG_CLICK,
        &editor.state,
        &editor.doc.scene.objects,
    );
    assert_eq!(hit, Some(Action::ClearBaseColor));
    let mut effects = Effects::default();
    assert!(clear.click(editor, hit, candidate, genuine, &mut effects));
    effects
}

#[test]
fn clear_base_color_uses_one_paint_history_step_and_keeps_shared_roles_and_raw_depth() {
    let fix = Fixture::new();
    let source = shared_clear_fixture(&fix);
    let mut editor = Editor::new(fix.document(&fix.source));
    select_clear_target(&mut editor);
    let mut independent: Value = serde_json::from_slice(&source).unwrap();
    independent["objects"][1]
        .as_object_mut()
        .unwrap()
        .remove("base_color_texture")
        .unwrap();
    let reference = fix.room.join("independent clear.scene.json");
    fs::write(&reference, serde_json::to_vec(&independent).unwrap()).unwrap();
    let control = fix.document(&reference);
    let target_words = geometry_words(&editor.doc.world.meshes[2]);
    let target_allocations = allocation_words(&editor.doc.world.meshes[2]);
    let table = editor.doc.scene.images.clone();
    let normal = editor.doc.world.meshes[2].normal_paint.as_ref().unwrap();
    let tangent = Arc::clone(&normal.tangents);
    let assert_frozen_roles = |doc: &Document| {
        let target = &doc.world.meshes[2];
        assert_eq!(geometry_words(target), target_words);
        assert_eq!(allocation_words(target), target_allocations);
        assert_exact_table(&doc.scene.images, &table);
        let normal = target.normal_paint.as_ref().unwrap();
        assert_eq!(normal.scale.value().to_bits(), 0.5_f32.to_bits());
        assert!(Arc::ptr_eq(&normal.tangents, &tangent));
        assert!(normal.image.same_storage(&table[1]));
        assert!(target
            .metallic_roughness
            .as_ref()
            .unwrap()
            .same_storage(&table[1]));
        assert!(paint(doc, 3).same_storage(&table[1]));
    };
    let mut r = Renderer::new();
    r.enable_replay_phases();
    let before = raster(&mut r, &editor.doc);
    let expected = raster(&mut r, &control);
    target_only(&before, &expected);
    let presented = clear_frame(&editor, &before, 1);
    let mut clear = ClearBaseColor::default();
    clear.submitted(Some(presented));
    assert!(
        !click_clear_color(
            &mut clear,
            &mut editor,
            Some(presented),
            Some(CLEAR_BASE_PNG_CLICK)
        )
        .paint,
        "an input pre-dating the first displayed button must not edit"
    );
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    clear.submitted(Some(presented));
    let (effects, inflates) = crate::texture::measured_generic_inflate(|| {
        click_clear_color(
            &mut clear,
            &mut editor,
            Some(presented),
            Some(CLEAR_BASE_PNG_CLICK),
        )
    });
    assert!(effects.paint && effects.chrome && !effects.world);
    assert_eq!(inflates, [0; 3]);
    assert!(editor.doc.dirty() && editor.doc.can_undo() && !editor.doc.can_redo());
    assert!(editor.doc.scene.objects[1].base_color_texture.is_none());
    assert!(editor.doc.world.meshes[2].paint.is_none());
    assert_frozen_roles(&editor.doc);
    assert_eq!(
        serde_json::to_vec(&editor.doc.scene).unwrap(),
        serde_json::to_vec(&control.scene).unwrap()
    );
    assert_eq!(raster(&mut r, &editor.doc), expected);
    assert_eq!(fs::read(&fix.source).unwrap(), source);
    let layout = editor.layout(CANVAS);
    assert_eq!(
        layout.hit(
            CLEAR_BASE_PNG_CLICK,
            &editor.state,
            &editor.doc.scene.objects
        ),
        None
    );

    let mut undo = Effects::default();
    editor.action(Action::Undo, false, &layout, &mut undo);
    assert!(undo.paint && !undo.world && !editor.doc.dirty() && !editor.doc.can_undo());
    assert_eq!(
        editor.doc.scene.objects[1]
            .base_color_texture
            .unwrap()
            .alpha_factor
            .to_bits(),
        0.625_f32.to_bits()
    );
    assert!(paint(&editor.doc, 2).same_storage(&table[1]));
    assert_frozen_roles(&editor.doc);
    assert_eq!(raster(&mut r, &editor.doc), before);
    let mut redo = Effects::default();
    editor.action(Action::Redo, false, &layout, &mut redo);
    assert!(redo.paint && !redo.world && editor.doc.dirty() && !editor.doc.can_redo());
    assert_frozen_roles(&editor.doc);
    assert_eq!(raster(&mut r, &editor.doc), expected);

    let portable = fix.room.join("no original asset");
    fs::create_dir(&portable).unwrap();
    let saved = Remove(editor.doc.save_copy().unwrap());
    let filename = portable.join("cleared.scene.json");
    fs::copy(&saved.0, &filename).unwrap();
    fs::remove_file(&saved.0).unwrap();
    assert_eq!(fs::read(&fix.source).unwrap(), source);
    fs::remove_file(&fix.source).unwrap();
    fs::remove_file(&fix.reload).unwrap();
    let reopened = fix.document(&filename);
    assert!(!reopened.dirty() && !reopened.can_undo());
    assert_eq!(raster(&mut r, &reopened), expected);
    assert_eq!(
        serde_json::to_vec(&reopened.scene).unwrap(),
        serde_json::to_vec(&control.scene).unwrap()
    );
    let expected_glb = fix.read_export(&reference, "independent clear.glb");
    fs::remove_file(&reference).unwrap();
    assert_eq!(fs::read_dir(&portable).unwrap().count(), 1);
    assert_eq!(
        fix.read_export(&filename, "portable clear.glb"),
        expected_glb
    );
}

#[test]
fn clear_base_color_refuses_mixed_focus_lost_resized_and_selection_aba_input() {
    let fix = Fixture::new();
    let source = shared_clear_fixture(&fix);
    let mut editor = Editor::new(fix.document(&fix.source));
    select_clear_target(&mut editor);
    let mut r = Renderer::new();
    r.enable_replay_phases();
    let rendered = raster(&mut r, &editor.doc);
    let before = serde_json::to_vec(&editor.doc.scene).unwrap();
    let current = clear_frame(&editor, &rendered, 1);
    let mut clear = ClearBaseColor::default();
    clear.submitted(Some(current));
    clear.submitted(Some(current));
    for raw in [None, Some((8, 8))] {
        assert!(!click_clear_color(&mut clear, &mut editor, Some(current), raw).paint);
    }
    let different_raster = clear_frame(&editor, &rendered, 2);
    assert!(
        !click_clear_color(
            &mut clear,
            &mut editor,
            Some(different_raster),
            Some(CLEAR_BASE_PNG_CLICK)
        )
        .paint
    );
    let layout = editor.layout(CANVAS);
    assert!(ClearBaseColorFrame::new(
        &editor,
        &layout,
        (CLEAR_NATIVE.0 + 1, CLEAR_NATIVE.1),
        RasterStamp {
            number: 1,
            revision: editor.doc.view_revision(),
            camera: editor.doc.scene.camera,
            canvas: CANVAS,
            viewport: layout.viewport,
            raster: SIZE,
        },
        BaseColorRaster::new(&editor),
    )
    .is_none());
    clear.submitted(None); // real loop also clears the receipt on focus/close
    assert!(
        !click_clear_color(
            &mut clear,
            &mut editor,
            Some(current),
            Some(CLEAR_BASE_PNG_CLICK)
        )
        .paint
    );
    clear.submitted(Some(current));
    clear.submitted(Some(current));
    editor.action(Action::Select(2), false, &layout, &mut Effects::default());
    select_clear_target(&mut editor);
    assert!(
        !click_clear_color(
            &mut clear,
            &mut editor,
            Some(current),
            Some(CLEAR_BASE_PNG_CLICK)
        )
        .paint
    );
    let new_owner = clear_frame(&editor, &rendered, 1);
    assert!(
        !click_clear_color(
            &mut clear,
            &mut editor,
            Some(new_owner),
            Some(CLEAR_BASE_PNG_CLICK)
        )
        .paint
    );
    assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), before);
    assert_eq!(fs::read(&fix.source).unwrap(), source);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo() && !editor.doc.can_redo());
}

#[test]
fn clear_base_color_refuses_mask_and_live_terrain_and_cancels_a_ready_f8() {
    let fix = Fixture::new();
    let source = shared_clear_fixture(&fix);
    let mut masked: Value = serde_json::from_slice(&source).unwrap();
    masked["objects"][1]["base_color_texture"]["alpha_cutoff"] = json!(0.0);
    let masked_object = masked["objects"][1].as_object_mut().unwrap();
    masked_object.remove("normal_texture").unwrap();
    masked_object.remove("metallic_roughness_texture").unwrap();
    fs::write(&fix.source, serde_json::to_vec(&masked).unwrap()).unwrap();
    {
        let mut editor = Editor::new(fix.document(&fix.source));
        select_clear_target(&mut editor);
        assert_eq!(
            editor.doc.world.meshes[2]
                .paint
                .as_ref()
                .unwrap()
                .alpha_cutoff,
            Some(0.0)
        );
        let l = editor.layout(CANVAS);
        assert_eq!(
            l.hit(
                CLEAR_BASE_PNG_CLICK,
                &editor.state,
                &editor.doc.scene.objects
            ),
            None
        );
        assert!(!editor.doc.dirty() && !editor.doc.can_undo());
    }
    fs::write(&fix.source, &source).unwrap();
    let mut editor = Editor::new(fix.document(&fix.source));
    select_clear_target(&mut editor);
    assert!(editor.doc.preview.terrain_available);
    editor.doc.toggle_streaming().unwrap();
    assert!(editor.doc.preview.is_live());
    let l = editor.layout(CANVAS);
    assert_eq!(
        l.hit(
            CLEAR_BASE_PNG_CLICK,
            &editor.state,
            &editor.doc.scene.objects
        ),
        None
    );
    editor.doc.toggle_streaming().unwrap();
    assert!(!editor.doc.preview.is_live());

    let mut r = Renderer::new();
    r.enable_replay_phases();
    let mut held = Held::new(&fix);
    let (reload_frame, before) = held.presented(&editor, &mut r);
    held.begin(&mut editor, reload_frame, &fix.reload);
    held.ready();
    assert!(held.reload.awaiting_context());
    let shown = clear_frame(&editor, &before, 1);
    let mut clear = ClearBaseColor::default();
    clear.submitted(Some(shown));
    clear.submitted(Some(shown));
    let mut effects = click_clear_color(
        &mut clear,
        &mut editor,
        Some(shown),
        Some(CLEAR_BASE_PNG_CLICK),
    );
    assert!(effects.paint && !effects.world);
    held.reload
        .advance(&mut editor, Some(reload_frame), &mut effects);
    assert!(!held.reload.awaiting_context());
    assert!(editor.doc.scene.objects[1].base_color_texture.is_none());
    assert_eq!(editor.doc.scene.images.len(), 4);
    assert_eq!(fs::read(&fix.source).unwrap(), source);
    let mut undo = Effects::default();
    let l = editor.layout(CANVAS);
    editor.action(Action::Undo, false, &l, &mut undo);
    assert!(undo.paint && !undo.world && !editor.doc.can_undo());
    assert_eq!(raster(&mut r, &editor.doc), before);
}
