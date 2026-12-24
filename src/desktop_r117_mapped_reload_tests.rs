//! The real mapped presentation/worker bridge, with no live X11 harness.
use super::{
    allocation_words, assert_exact_table, corrupt_idat, geometry_words, paint, png, pressed_f8,
    raster, target_only, Action, BaseColorFrame, BaseColorRaster, BaseColorReload, Document,
    Editor, Effects, Fixture, Frame, Remove, Renderer, CANVAS, SIZE, TIMEOUT,
};
use crate::{
    base_color_reload_config, stock_top_texture_command::BASE_COLOR_RELOAD_MAP_FLAG as FLAG,
    window_input, Options,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        mpsc::{sync_channel, Receiver, SyncSender},
        Mutex,
    },
};

const LEFT: &str = "left granted R117.png";
const RIGHT: &str = "nested/right granted R117.png";

struct Mapped {
    fix: Fixture,
    map: PathBuf,
    right_png: Vec<u8>,
}

impl Mapped {
    fn new() -> Self {
        let fix = Fixture::new();
        let map = fix.room.join("approved paint map R117.json");
        fs::create_dir(fix.room.join("nested")).unwrap();
        fs::write(fix.room.join(LEFT), &fix.b).unwrap();
        fs::write(
            &map,
            serde_json::to_vec(&json!({"version": 1, "objects": [
                {"id": "target", "png": LEFT},
                {"id": "other-owner", "png": RIGHT},
            ]}))
            .unwrap(),
        )
        .unwrap();
        let right_png = png(
            2,
            2,
            png::ColorType::Rgb,
            &[35, 180, 210, 215, 145, 55, 225, 65, 191, 70, 169, 211],
        );
        Self {
            fix,
            map,
            right_png,
        }
    }

    fn write_right(&self) {
        fs::write(self.fix.room.join(RIGHT), &self.right_png).unwrap();
    }

    fn open(&self) -> crate::Result<(Editor, BaseColorReload)> {
        let args = [
            "window",
            "--scene",
            self.fix.source.to_str().unwrap(),
            FLAG,
            self.map.to_str().unwrap(),
        ]
        .map(str::to_owned);
        let options = Options::parse(&args)?;
        let input = window_input(&options)?;
        let cfg = base_color_reload_config(&options)?.unwrap();
        let doc = Document::from_window_input(input).unwrap();
        let mut editor = Editor::new(doc);
        editor.state.static_add_input = true;
        Ok((editor, BaseColorReload::new(cfg)))
    }

    fn write_source(&self, native: &Value) {
        fs::write(&self.fix.source, serde_json::to_vec(native).unwrap()).unwrap();
    }
}

struct HeldMap {
    reload: BaseColorReload,
    entered: Receiver<String>,
    release: SyncSender<()>,
}

impl HeldMap {
    fn new(mut reload: BaseColorReload) -> Self {
        let (entered, observed) = sync_channel(0);
        let (release, proceed) = sync_channel(0);
        let guard = Mutex::new(proceed);
        reload.observe_mapped_reads(move |path| {
            entered.send(path.to_owned()).unwrap();
            guard.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
        });
        Self {
            reload,
            entered: observed,
            release,
        }
    }

    fn begin(&mut self, editor: &mut Editor, shown: BaseColorFrame, expected: &str) {
        self.reload.request(
            editor,
            Some(shown),
            pressed_f8(),
            true,
            &mut Effects::default(),
        );
        assert_eq!(self.entered.recv_timeout(TIMEOUT).unwrap(), expected);
    }

    fn ready(&mut self) {
        self.release.send(()).unwrap();
        assert!(self.reload.wait_ready_for_test(TIMEOUT));
    }
}

fn shown(
    reload: &mut BaseColorReload,
    editor: &Editor,
    renderer: &mut Renderer,
) -> (BaseColorFrame, Frame) {
    let pixels = raster(renderer, &editor.doc);
    let layout = editor.layout(CANVAS);
    let cert = BaseColorFrame::new(
        editor,
        &layout,
        (640, 480),
        CANVAS,
        BaseColorRaster::new(editor),
    )
    .unwrap();
    reload.submitted(Some(cert));
    reload.submitted(Some(cert));
    (cert, pixels)
}

fn accept(reload: &mut BaseColorReload, editor: &mut Editor, presented: BaseColorFrame) {
    let mut effects = Effects::default();
    reload.advance(editor, Some(presented), &mut effects);
    assert!(
        effects.paint && !effects.world && !editor.state.status.error,
        "{}",
        editor.state.status.text
    );
}

fn right_only(before: &Frame, after: &Frame) {
    assert_eq!(before.depth, after.depth);
    let width = SIZE.0 as usize;
    let mut rgb = before
        .rgb
        .iter()
        .zip(&after.rgb)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i);
    assert!(rgb.clone().count() > 900);
    assert!(rgb.all(|i| i % width >= width / 2));
}

#[test]
fn actual_mapped_f8_reads_two_deliberately_requested_materials_in_order() {
    for shared in [false, true] {
        let files = Mapped::new();
        if shared {
            let mut authored: Value = serde_json::from_slice(&files.fix.authored).unwrap();
            authored["objects"][1]["base_color_texture"]["image"] = json!(0);
            files.write_source(&authored);
        }
        let native_bytes = fs::read(&files.fix.source).unwrap();
        let initial_config = fs::read(&files.map).unwrap();
        let (mut editor, reload) = files.open().unwrap();
        let mut held = HeldMap::new(reload);
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let initial_table = editor.doc.scene.images.clone();
        let initial_geometry: Vec<_> = editor.doc.world.meshes.iter().map(geometry_words).collect();
        let addresses: Vec<_> = editor
            .doc
            .world
            .meshes
            .iter()
            .map(allocation_words)
            .collect();
        let initial = serde_json::to_vec(&editor.doc.scene).unwrap();
        let (left, first) = shown(&mut held.reload, &editor, &mut renderer);
        assert!(!files.fix.room.join(RIGHT).exists());
        held.begin(&mut editor, left, LEFT);
        // A second F8 while this one is held cannot queue or perform work.
        held.reload.request(
            &mut editor,
            Some(left),
            pressed_f8(),
            true,
            &mut Effects::default(),
        );
        assert_eq!(raster(&mut renderer, &editor.doc), first);
        held.ready();
        let mut pending = Effects::default();
        held.reload.advance(&mut editor, None, &mut pending);
        assert!(!pending.paint && !editor.doc.dirty());
        assert_eq!(raster(&mut renderer, &editor.doc), first);
        accept(&mut held.reload, &mut editor, left);
        assert!(held.entered.try_recv().is_err());
        assert!(!files.fix.room.join(RIGHT).exists());
        assert_eq!(editor.doc.scene.images.len(), 4 + usize::from(shared));
        assert!(paint(&editor.doc, 1).same_storage(&initial_table[if shared { 0 } else { 3 }]));
        if shared {
            assert_exact_table(&editor.doc.scene.images[..4], &initial_table);
        }
        let left_changed = raster(&mut renderer, &editor.doc);
        target_only(&first, &left_changed);
        let intermediate = serde_json::to_vec(&editor.doc.scene).unwrap();
        let left_arc = paint(&editor.doc, 0).clone();

        // This path was absent at startup and when Left's worker ran. Its
        // first eligible snapshot is this deliberately chosen Right request.
        files.write_right();
        let layout = editor.layout(CANVAS);
        editor.action(Action::Select(1), false, &layout, &mut Effects::default());
        let (right, visible) = shown(&mut held.reload, &editor, &mut renderer);
        assert_eq!(visible, left_changed);
        held.begin(&mut editor, right, RIGHT);
        assert_eq!(raster(&mut renderer, &editor.doc), left_changed);
        held.ready();
        accept(&mut held.reload, &mut editor, right);
        let both = raster(&mut renderer, &editor.doc);
        right_only(&left_changed, &both);
        let final_bytes = serde_json::to_vec(&editor.doc.scene).unwrap();
        let right_arc = paint(&editor.doc, 1).clone();
        assert!(paint(&editor.doc, 0).same_storage(&left_arc));
        assert_eq!(left_arc.bytes(), files.fix.b);
        assert_eq!(right_arc.bytes(), files.right_png);
        assert_eq!(
            editor
                .doc
                .world
                .meshes
                .iter()
                .map(geometry_words)
                .collect::<Vec<_>>(),
            initial_geometry
        );
        assert_eq!(
            editor
                .doc
                .world
                .meshes
                .iter()
                .map(allocation_words)
                .collect::<Vec<_>>(),
            addresses
        );
        assert!(editor.doc.world.meshes[0]
            .normal_paint
            .as_ref()
            .unwrap()
            .image
            .same_storage(&initial_table[1]));
        assert!(editor.doc.world.meshes[0]
            .metallic_roughness
            .as_ref()
            .unwrap()
            .same_storage(&initial_table[2]));
        assert_eq!(fs::read(&files.fix.source).unwrap(), native_bytes);
        assert_eq!(fs::read(&files.map).unwrap(), initial_config);
        assert_eq!(fs::read(files.fix.room.join(LEFT)).unwrap(), files.fix.b);
        assert_eq!(
            fs::read(files.fix.room.join(RIGHT)).unwrap(),
            files.right_png
        );

        // Independently of the map and both loose files, history and an
        // explicit saved native copy own the original cached Image handles.
        fs::remove_file(&files.map).unwrap();
        fs::remove_file(files.fix.room.join(LEFT)).unwrap();
        fs::remove_file(files.fix.room.join(RIGHT)).unwrap();
        assert!(editor.doc.undo().unwrap());
        assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), intermediate);
        assert_eq!(raster(&mut renderer, &editor.doc), left_changed);
        assert!(editor.doc.undo().unwrap());
        assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), initial);
        assert_eq!(raster(&mut renderer, &editor.doc), first);
        assert!(editor.doc.redo().unwrap() && editor.doc.redo().unwrap());
        assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), final_bytes);
        assert!(paint(&editor.doc, 0).same_storage(&left_arc));
        assert!(paint(&editor.doc, 1).same_storage(&right_arc));
        assert_eq!(raster(&mut renderer, &editor.doc), both);
        let saved = Remove(editor.doc.save_copy().unwrap());
        let copy = files.fix.room.join("without loose assets.scene.json");
        fs::copy(&saved.0, &copy).unwrap();
        let moved = files.fix.document(&copy);
        assert_eq!(serde_json::to_vec(&moved.scene).unwrap(), final_bytes);
        assert_eq!(raster(&mut renderer, &moved), both);
        assert_eq!(fs::read(&files.fix.source).unwrap(), native_bytes);
    }
}

#[test]
fn warmed_map_and_selected_png_recheck_named_sources_before_commit() {
    for replace_map in [true, false] {
        let files = Mapped::new();
        let (mut editor, reload) = files.open().unwrap();
        let mut held = HeldMap::new(reload);
        let mut renderer = Renderer::new();
        renderer.enable_replay_phases();
        let table = editor.doc.scene.images.clone();
        let baseline = serde_json::to_vec(&editor.doc.scene).unwrap();
        let (current, before) = shown(&mut held.reload, &editor, &mut renderer);
        held.begin(&mut editor, current, LEFT);
        held.ready();
        let changed = if replace_map {
            files.map.clone()
        } else {
            files.fix.room.join(LEFT)
        };
        let replacement = files.fix.room.join("byte equal different identity");
        fs::write(&replacement, fs::read(&changed).unwrap()).unwrap();
        fs::rename(replacement, changed).unwrap();
        let mut effects = Effects::default();
        held.reload
            .advance(&mut editor, Some(current), &mut effects);
        let error = if replace_map {
            "base_color_reload_map_changed"
        } else {
            "input_changed"
        };
        assert!(
            editor.state.status.error && editor.state.status.text.contains(error),
            "{}",
            editor.state.status.text
        );
        assert!(!effects.paint && !effects.world && !editor.doc.dirty() && !editor.doc.can_undo());
        assert_eq!(serde_json::to_vec(&editor.doc.scene).unwrap(), baseline);
        assert_exact_table(&editor.doc.scene.images, &table);
        assert_eq!(raster(&mut renderer, &editor.doc), before);
        assert!(!files.fix.room.join(RIGHT).exists());
    }
}

#[test]
fn no_match_and_stale_selection_never_grant_an_unsolicited_png() {
    let files = Mapped::new();
    files.write_right();
    let mut native: Value = serde_json::from_slice(&files.fix.authored).unwrap();
    let mut extra = native["objects"][1].clone();
    extra["id"] = json!("not-mapped");
    extra["position"] = json!([8, 0, 0]);
    native["objects"].as_array_mut().unwrap().push(extra);
    files.write_source(&native);
    let (mut editor, reload) = files.open().unwrap();
    let mut held = HeldMap::new(reload);
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let initial = raster(&mut renderer, &editor.doc);
    let table = editor.doc.scene.images.clone();
    let layout = editor.layout(CANVAS);
    editor.action(Action::Select(2), false, &layout, &mut Effects::default());
    let (none, _) = shown(&mut held.reload, &editor, &mut renderer);
    held.reload.request(
        &mut editor,
        Some(none),
        pressed_f8(),
        true,
        &mut Effects::default(),
    );
    assert!(
        editor.state.status.error
            && editor
                .state
                .status
                .text
                .contains("base_color_reload_unmapped")
    );
    assert!(!held.reload.needs_pump(true) && held.entered.try_recv().is_err());
    editor.action(Action::Select(0), false, &layout, &mut Effects::default());
    let (left, _) = shown(&mut held.reload, &editor, &mut renderer);
    held.begin(&mut editor, left, LEFT);
    editor.action(Action::Select(1), false, &layout, &mut Effects::default());
    let (right, _) = shown(&mut held.reload, &editor, &mut renderer);
    held.reload.request(
        &mut editor,
        Some(right),
        pressed_f8(),
        true,
        &mut Effects::default(),
    );
    editor.action(Action::Select(0), false, &layout, &mut Effects::default());
    let (again, _) = shown(&mut held.reload, &editor, &mut renderer);
    held.reload
        .advance(&mut editor, Some(again), &mut Effects::default());
    held.release.send(()).unwrap();
    assert!(!held.reload.wait_ready_for_test(TIMEOUT));
    assert!(held.entered.try_recv().is_err());
    assert_exact_table(&editor.doc.scene.images, &table);
    assert_eq!(raster(&mut renderer, &editor.doc), initial);
    assert!(!editor.doc.dirty() && !editor.doc.can_undo());
}

fn unchanged_failure(files: &Mapped, expected: &str) {
    let (mut editor, reload) = files.open().unwrap();
    let mut held = HeldMap::new(reload);
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let table = editor.doc.scene.images.clone();
    let (current, before) = shown(&mut held.reload, &editor, &mut renderer);
    held.begin(&mut editor, current, LEFT);
    held.ready();
    let mut effects = Effects::default();
    held.reload
        .advance(&mut editor, Some(current), &mut effects);
    assert!(
        editor.state.status.error && editor.state.status.text.contains(expected),
        "{}",
        editor.state.status.text
    );
    assert!(!effects.paint && !effects.world && !editor.doc.dirty() && !editor.doc.can_undo());
    assert_exact_table(&editor.doc.scene.images, &table);
    assert_eq!(raster(&mut renderer, &editor.doc), before);
}

#[test]
fn selected_mapped_file_uses_existing_nofollow_and_predecode_budget() {
    use std::os::unix::fs::symlink;
    let files = Mapped::new();
    let chosen = files.fix.room.join(LEFT);
    fs::remove_file(&chosen).unwrap();
    symlink(&files.fix.reload, &chosen).unwrap();
    unchanged_failure(&files, "input_file_type");
    fs::remove_file(&chosen).unwrap();
    fs::hard_link(&files.fix.reload, &chosen).unwrap();
    unchanged_failure(&files, "input_file_type");
    fs::remove_file(&chosen).unwrap();

    // Decoding this PNG before reservation would report invalid_texture.
    // Shared append at MAX_IMAGES must first report texture_budget.
    fs::write(&chosen, corrupt_idat(&files.fix.b)).unwrap();
    let mut native: Value = serde_json::from_slice(&files.fix.authored).unwrap();
    native["objects"][1]["base_color_texture"]["image"] = json!(0);
    native["images"].as_array_mut().unwrap().resize(
        crate::texture::MAX_IMAGES,
        json!(STANDARD.encode(&files.fix.a)),
    );
    files.write_source(&native);
    unchanged_failure(&files, "texture_budget");
    native["images"].as_array_mut().unwrap().pop();
    files.write_source(&native);
    unchanged_failure(&files, "invalid_texture");
}

#[test]
fn mapped_cli_guards_manifest_cap_names_and_mutually_exclusive_paths() {
    let files = Mapped::new();
    let map = files.map.to_str().unwrap();
    let source = files.fix.source.to_str().unwrap();
    for other_flag in ["--base-color-reload-png", "--stock-top-reload-png", FLAG] {
        let args = [
            "window",
            "--scene",
            source,
            FLAG,
            map,
            other_flag,
            files.fix.reload.to_str().unwrap(),
        ]
        .map(str::to_owned);
        assert!(matches!(Options::parse(&args), Err(why) if why.code == "usage"));
    }
    for bad in [
        "../escape.png",
        "/absolute.png",
        "child//other.png",
        "https://example.invalid/paint.png",
        "./alias.png",
        "paint.png/.",
    ] {
        fs::write(
            &files.map,
            serde_json::to_vec(&json!({"version": 1,"objects":[{"id":"target","png":bad}]}))
                .unwrap(),
        )
        .unwrap();
        assert!(
            matches!(files.open(), Err(why) if why.code == "base_color_reload_map_path"),
            "{bad}"
        );
    }
    for positional in [
        json!([1,[{"id":"target","png":LEFT}]]),
        json!({"version":1,"objects":[["target",LEFT]]}),
    ] {
        fs::write(&files.map, serde_json::to_vec(&positional).unwrap()).unwrap();
        assert!(matches!(files.open(), Err(why) if why.code == "base_color_reload_map_format"));
    }
    let rows = vec![json!({"id":"target","png":LEFT}); 2];
    fs::write(
        &files.map,
        serde_json::to_vec(&json!({"version":1,"objects":rows})).unwrap(),
    )
    .unwrap();
    assert!(matches!(files.open(), Err(why) if why.code == "base_color_reload_map_format"));
    for n in [16, 17] {
        let rows: Vec<_> = (0..n)
            .map(|i| json!({"id":format!("exact-{i}"),"png":RIGHT}))
            .collect();
        fs::write(
            &files.map,
            serde_json::to_vec(&json!({"version":1,"objects":rows})).unwrap(),
        )
        .unwrap();
        if n == 16 {
            assert!(files.open().is_ok()); // no payload for any row at open
            let mut bytes = fs::read(&files.map).unwrap();
            bytes.resize(16 * 1024, b' ');
            fs::write(&files.map, &bytes).unwrap();
            assert!(files.open().is_ok());
            bytes.push(b' ');
            fs::write(&files.map, &bytes).unwrap();
            assert!(matches!(files.open(), Err(why) if why.code == "input_too_large"));
        } else {
            assert!(matches!(files.open(), Err(why) if why.code == "base_color_reload_map_format"));
        }
    }
    assert!(!files.fix.room.join(Path::new(RIGHT)).exists());
}
