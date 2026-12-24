//! Test the actual editor history and Save path without a native display.
use super::{ui::Action, Document, Editor, Effects, Renderer, WindowInput};
use crate::{scene::Scene, Options};
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

const CHILD: &str = "desktop::asset_merge_tests::asset_merge_controller_child";
const ROOM: &str = "ROZZ_TEST_EDITOR_ASSET_MERGE_ROOM";

const NATIVE: &str = concat!(
    "77u/ewogICJjYW1lcmEiOiB7CiAgICAiZXllIjogWwogICAgICAyLjQsCiAgICAgIDEuMywKICAgICAgNC43CiAgICBdL",
    "AogICAgImZvdl95X2RlZyI6IDQ2LAogICAgInRhcmdldCI6IFsKICAgICAgLTAuMTEsCiAgICAgIC0wLjAsCiAgICAgID",
    "AuMDMKICAgIF0KICB9LAogICJpbWFnZXMiOiBbCiAgICAiaVZCT1J3MEtHZ29BQUFBTlNVaEVVZ0FBQUFJQUFBQUNDQVl",
    "BQUFCeXRnMGtBQUFBQVhOU1IwSUFyczRjNlFBQUFCdEpSRUZVZUp4akVJeTg5ci9abS9zL2c4bGVwZjlWS21mK0F3QkhW",
    "Z2lUOE05L1F3QUFBQUJKUlU1RXJrSmdnZz09IgogIF0sCiAgImxpZ2h0IjogewogICAgImNvbG9yIjogWwogICAgICAwL",
    "jgxLAogICAgICAwLjkyLAogICAgICAxCiAgICBdLAogICAgImRpcmVjdGlvbiI6IFsKICAgICAgLTAuNDgsCiAgICAgID",
    "AuNiwKICAgICAgMQogICAgXSwKICAgICJpbnRlbnNpdHkiOiAzLjEKICB9LAogICJvYmplY3RzIjogWwogICAgewogICA",
    "gICAiYmFzZV9jb2xvcl90ZXh0dXJlIjogewogICAgICAgICJhbHBoYV9mYWN0b3IiOiAxLAogICAgICAgICJpbWFnZSI6",
    "IDAKICAgICAgfSwKICAgICAgImdlb21ldHJ5IjogewogICAgICAgICJpbmRpY2VzIjogWwogICAgICAgICAgMCwKICAgI",
    "CAgICAgIDEsCiAgICAgICAgICAyCiAgICAgICAgXSwKICAgICAgICAia2luZCI6ICJtZXNoIiwKICAgICAgICAibm9ybW",
    "FscyI6IFsKICAgICAgICAgIFsKICAgICAgICAgICAgMCwKICAgICAgICAgICAgMCwKICAgICAgICAgICAgMQogICAgICA",
    "gICAgXSwKICAgICAgICAgIFsKICAgICAgICAgICAgMCwKICAgICAgICAgICAgMCwKICAgICAgICAgICAgMQogICAgICAg",
    "ICAgXSwKICAgICAgICAgIFsKICAgICAgICAgICAgMCwKICAgICAgICAgICAgMCwKICAgICAgICAgICAgMQogICAgICAgI",
    "CAgXQogICAgICAgIF0sCiAgICAgICAgInBvc2l0aW9ucyI6IFsKICAgICAgICAgIFsKICAgICAgICAgICAgLTAuNSwKIC",
    "AgICAgICAgICAgLTAuNCwKICAgICAgICAgICAgMAogICAgICAgICAgXSwKICAgICAgICAgIFsKICAgICAgICAgICAgMC4",
    "0NCwKICAgICAgICAgICAgLTAuMzEsCiAgICAgICAgICAgIDAKICAgICAgICAgIF0sCiAgICAgICAgICBbCiAgICAgICAg",
    "ICAgIC0wLjAzLAogICAgICAgICAgICAwLjQ3LAogICAgICAgICAgICAwCiAgICAgICAgICBdCiAgICAgICAgXSwKICAgI",
    "CAgICAidXYiOiBbCiAgICAgICAgICBbCiAgICAgICAgICAgIDAuMDUsCiAgICAgICAgICAgIDAuOTQKICAgICAgICAgIF",
    "0sCiAgICAgICAgICBbCiAgICAgICAgICAgIDAuOSwKICAgICAgICAgICAgMC44NgogICAgICAgICAgXSwKICAgICAgICA",
    "gIFsKICAgICAgICAgICAgMC40OCwKICAgICAgICAgICAgMC4xNAogICAgICAgICAgXQogICAgICAgIF0KICAgICAgfSwK",
    "ICAgICAgImlkIjogImltcG9ydC1BbWJlcl9QYW5lbCIsCiAgICAgICJtYXRlcmlhbCI6IHsKICAgICAgICAiYmFzZV9jb",
    "2xvciI6IFsKICAgICAgICAgIDAuNywKICAgICAgICAgIDAuODUsCiAgICAgICAgICAxLjAKICAgICAgICBdLAogICAgIC",
    "AgICJtZXRhbGxpYyI6IDAuMDcsCiAgICAgICAgInJvdWdobmVzcyI6IDAuNzYKICAgICAgfSwKICAgICAgInBvc2l0aW9",
    "uIjogWwogICAgICAgIC0xLjQyLAogICAgICAgIDAuMDksCiAgICAgICAgMC4wNAogICAgICBdCiAgICB9CiAgXSwKICAi",
    "dmVyc2lvbiI6IDEKfQo=",
);

const GLB: &str = concat!(
    "Z2xURgIAAACQCAAAWAcAAEpTT057ImFjY2Vzc29ycyI6W3siYnVmZmVyVmlldyI6MCwiY29tcG9uZW50VHlwZSI6NTEyN",
    "iwiY291bnQiOjMsIm1heCI6WzAuNSwwLjU2LDBdLCJtaW4iOlstMC40OCwtMC40LDBdLCJ0eXBlIjoiVkVDMyJ9LHsiYn",
    "VmZmVyVmlldyI6MSwiY29tcG9uZW50VHlwZSI6NTEyNiwiY291bnQiOjMsInR5cGUiOiJWRUMzIn0seyJidWZmZXJWaWV",
    "3IjoyLCJjb21wb25lbnRUeXBlIjo1MTIzLCJjb3VudCI6MywidHlwZSI6IlNDQUxBUiJ9LHsiYnVmZmVyVmlldyI6Mywi",
    "Y29tcG9uZW50VHlwZSI6NTEyNiwiY291bnQiOjMsIm1heCI6WzAuNSwwLjU0LDBdLCJtaW4iOlstMC41MywtMC40MiwwX",
    "SwidHlwZSI6IlZFQzMifSx7ImJ1ZmZlclZpZXciOjQsImNvbXBvbmVudFR5cGUiOjUxMjYsImNvdW50IjozLCJ0eXBlIj",
    "oiVkVDMyJ9LHsiYnVmZmVyVmlldyI6NSwiY29tcG9uZW50VHlwZSI6NTEyNiwiY291bnQiOjMsInR5cGUiOiJWRUMyIn0",
    "seyJidWZmZXJWaWV3Ijo2LCJjb21wb25lbnRUeXBlIjo1MTIzLCJjb3VudCI6MywidHlwZSI6IlNDQUxBUiJ9XSwiYXNz",
    "ZXQiOnsidmVyc2lvbiI6IjIuMCJ9LCJidWZmZXJWaWV3cyI6W3siYnVmZmVyIjowLCJieXRlTGVuZ3RoIjozNiwiYnl0Z",
    "U9mZnNldCI6MCwidGFyZ2V0IjozNDk2Mn0seyJidWZmZXIiOjAsImJ5dGVMZW5ndGgiOjM2LCJieXRlT2Zmc2V0IjozNi",
    "widGFyZ2V0IjozNDk2Mn0seyJidWZmZXIiOjAsImJ5dGVMZW5ndGgiOjYsImJ5dGVPZmZzZXQiOjcyLCJ0YXJnZXQiOjM",
    "0OTYzfSx7ImJ1ZmZlciI6MCwiYnl0ZUxlbmd0aCI6MzYsImJ5dGVPZmZzZXQiOjgwLCJ0YXJnZXQiOjM0OTYyfSx7ImJ1",
    "ZmZlciI6MCwiYnl0ZUxlbmd0aCI6MzYsImJ5dGVPZmZzZXQiOjExNiwidGFyZ2V0IjozNDk2Mn0seyJidWZmZXIiOjAsI",
    "mJ5dGVMZW5ndGgiOjI0LCJieXRlT2Zmc2V0IjoxNTIsInRhcmdldCI6MzQ5NjJ9LHsiYnVmZmVyIjowLCJieXRlTGVuZ3",
    "RoIjo2LCJieXRlT2Zmc2V0IjoxNzYsInRhcmdldCI6MzQ5NjN9LHsiYnVmZmVyIjowLCJieXRlTGVuZ3RoIjo5NywiYnl",
    "0ZU9mZnNldCI6MTg0fV0sImJ1ZmZlcnMiOlt7ImJ5dGVMZW5ndGgiOjI4MX1dLCJpbWFnZXMiOlt7ImJ1ZmZlclZpZXci",
    "OjcsIm1pbWVUeXBlIjoiaW1hZ2UvcG5nIn1dLCJtYXRlcmlhbHMiOlt7InBick1ldGFsbGljUm91Z2huZXNzIjp7ImJhc",
    "2VDb2xvckZhY3RvciI6WzAuNjksMC4yLDAuMTEsMV0sIm1ldGFsbGljRmFjdG9yIjowLjA4LCJyb3VnaG5lc3NGYWN0b3",
    "IiOjAuNzF9fSx7InBick1ldGFsbGljUm91Z2huZXNzIjp7ImJhc2VDb2xvckZhY3RvciI6WzEsMC45LDAuODEsMV0sImJ",
    "hc2VDb2xvclRleHR1cmUiOnsiaW5kZXgiOjB9LCJtZXRhbGxpY0ZhY3RvciI6MC4xNCwicm91Z2huZXNzRmFjdG9yIjow",
    "LjY0fX1dLCJtZXNoZXMiOlt7InByaW1pdGl2ZXMiOlt7ImF0dHJpYnV0ZXMiOnsiTk9STUFMIjoxLCJQT1NJVElPTiI6M",
    "H0sImluZGljZXMiOjIsIm1hdGVyaWFsIjowLCJtb2RlIjo0fV19LHsicHJpbWl0aXZlcyI6W3siYXR0cmlidXRlcyI6ey",
    "JOT1JNQUwiOjQsIlBPU0lUSU9OIjozLCJURVhDT09SRF8wIjo1fSwiaW5kaWNlcyI6NiwibWF0ZXJpYWwiOjEsIm1vZGU",
    "iOjR9XX1dLCJub2RlcyI6W3sibWVzaCI6MCwibmFtZSI6IkFtYmVyIFBhbmVsIiwidHJhbnNsYXRpb24iOlstMC42NSww",
    "LDBdfSx7Im1lc2giOjEsIm5hbWUiOiJQYWludGVkIFBhbmVsIiwidHJhbnNsYXRpb24iOlswLjYzLDAuMTgsMC4xMl19X",
    "Swic2FtcGxlcnMiOlt7Im1hZ0ZpbHRlciI6OTcyOCwibWluRmlsdGVyIjo5NzI4LCJ3cmFwUyI6MTA0OTcsIndyYXBUIj",
    "oxMDQ5N31dLCJzY2VuZSI6MCwic2NlbmVzIjpbeyJub2RlcyI6WzAsMV19XSwidGV4dHVyZXMiOlt7InNhbXBsZXIiOjA",
    "sInNvdXJjZSI6MH1dfSAgIBwBAABCSU4Aj8L1vs3MzL4AAAAAAAAAPzMzs74AAAAAzczMvSlcDz8AAAAAAAAAAAAAAAAA",
    "AIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAABAAIAAAAUrge/PQrXvgAAAAAAAAA/w/WovgAAAADsUTg+cT0KPwAAA",
    "AAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAgD8AAAAAAAAAAAAAgD+PwnU9H4VrPwrXYz/helQ/16PwPo/C9T0AAAEAAgAAAI",
    "lQTkcNChoKAAAADUlIRFIAAAACAAAAAggGAAAAcrYNJAAAAAFzUkdCAK7OHOkAAAAbSURBVHicY3hpKPSfd0fCfwZd1Qf",
    "/T/dI/wcAS6UI8gwnP7oAAAAASUVORK5CYIIAAAA=",
);

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-startup-merge-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn args(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

fn window(values: &[&str]) -> Editor {
    let owned = args(values);
    let opts = Options::parse(&owned).unwrap();
    Editor::new(Document::from_window_input(crate::window_input(&opts).unwrap()).unwrap())
}

fn action(editor: &mut Editor, action: Action) -> Effects {
    let mut effects = Effects::default();
    editor.action(action, false, &editor.layout((900, 620)), &mut effects);
    effects
}

fn draw(editor: &Editor) -> (Vec<u32>, Vec<u32>) {
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let world = editor.doc.preview.visible_world(&editor.doc.world);
    let rgb = renderer
        .render(world, &world.camera, 113, 79)
        .unwrap()
        .to_vec();
    let depth = renderer
        .replay_frame()
        .1
        .iter()
        .map(|&z| z.to_bits())
        .collect();
    (rgb, depth)
}

fn view_bits(scene: &Scene) -> Vec<u32> {
    [
        scene.camera.eye,
        scene.camera.target,
        scene.light.direction,
        scene.light.color,
    ]
    .into_iter()
    .flat_map(|v| v.to_array())
    .chain([scene.camera.fov_y_deg, scene.light.intensity])
    .map(f32::to_bits)
    .collect()
}

#[test]
fn editor_startup_merge_is_one_undoable_fresh_copy() {
    // The existing Save uses process cwd. Do not change cwd in Cargo's
    // parallel test runner; invoke the same compiled test binary in isolation.
    let room = Temp::new();
    let input = room.0.join("inputs");
    let work = room.0.join("working");
    fs::create_dir(&input).unwrap();
    fs::create_dir(&work).unwrap();
    fs::write(
        input.join("Native Starting Point.JSON"),
        STANDARD.decode(NATIVE).unwrap(),
    )
    .unwrap();
    fs::write(input.join("Showcase.GLb"), STANDARD.decode(GLB).unwrap()).unwrap();
    let child = Command::new(std::env::current_exe().unwrap())
        .current_dir(&work)
        .env(ROOM, &room.0)
        .args(["--exact", CHILD, "--ignored", "--nocapture"])
        .output()
        .unwrap();
    assert!(
        child.status.success()
            && String::from_utf8_lossy(&child.stdout).contains("1 passed; 0 failed"),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
}

#[test]
#[ignore = "isolated child of editor_startup_merge_is_one_undoable_fresh_copy"]
fn asset_merge_controller_child() {
    let dir = PathBuf::from(std::env::var_os(ROOM).expect("isolated merge child")).join("inputs");
    let native = dir.join("Native Starting Point.JSON");
    let asset = dir.join("Showcase.GLb");
    let native_str = native.to_str().unwrap();
    let asset_str = asset.to_str().unwrap();
    let inputs = [fs::read(&native).unwrap(), fs::read(&asset).unwrap()];
    let original = window(&["window", "--scene", native_str]);
    assert_eq!(original.doc.path(), Some(native.as_path()));
    assert!(!original.doc.can_undo() && !original.doc.can_redo());
    let original_frame = draw(&original);

    let ordinary = args(&[
        "import",
        "--scene",
        native_str,
        "--asset",
        asset_str,
        "--out",
        "never-written.json",
    ]);
    let ordinary = Options::parse(&ordinary).unwrap();
    let (reference, report) = crate::scene_input(&ordinary).unwrap();
    assert!(report.unwrap().warnings.is_empty());
    let mut merged = window(&["window", "--scene", native_str, "--asset", asset_str]);
    assert_eq!(merged.doc.scene, reference);
    assert_eq!(view_bits(&merged.doc.scene), view_bits(&original.doc.scene));
    assert_eq!(
        merged.doc.scene.camera.target.y.to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        merged
            .doc
            .scene
            .objects
            .iter()
            .map(|o| o.id.as_str())
            .collect::<Vec<_>>(),
        [
            "import-Amber_Panel",
            "import-Amber_Panel-2",
            "import-Painted_Panel"
        ]
    );
    assert_eq!(merged.doc.scene.objects[0], original.doc.scene.objects[0]);
    assert_eq!(merged.doc.scene.images.len(), 2);
    assert_eq!(
        merged.doc.scene.images[0].bytes(),
        original.doc.scene.images[0].bytes()
    );
    assert_eq!(
        merged.doc.scene.objects[2]
            .base_color_texture
            .unwrap()
            .image,
        1
    );
    let kept_image = merged.doc.scene.images[0].clone();
    let imported_image = merged.doc.scene.images[1].clone();
    assert!(merged.doc.path().is_none() && merged.doc.recovery_source().is_none());
    assert!(merged.doc.dirty() && merged.doc.can_undo() && !merged.doc.can_redo());
    assert_eq!(fs::read_dir(".").unwrap().count(), 0);

    let original_revision = original.doc.view_revision().1;
    let merged_revision = merged.doc.view_revision().1;
    assert_eq!(merged_revision, original_revision + 1);
    let merged_frame = draw(&merged);
    assert_ne!(merged_frame.0, original_frame.0);
    assert_ne!(merged_frame.1, original_frame.1);

    // Check state guards before mutating, then the actual late error after
    // the swapped suffix has been validated and its preview prepared.
    merged.doc.scene.images.swap(0, 1);
    let stale = merged.doc.scene.clone();
    assert!(!action(&mut merged, Action::Undo).world);
    assert!(merged.state.status.error && merged.state.status.text.contains("asset_merge_state"));
    assert_eq!(merged.doc.scene, stale);
    assert_eq!(merged.doc.view_revision().1, merged_revision);
    assert!(merged.doc.can_undo() && !merged.doc.can_redo());
    merged.doc.scene.images.swap(0, 1);

    merged.doc.reject_next_prepared_preview = true;
    assert!(!action(&mut merged, Action::Undo).world);
    assert!(
        merged.state.status.error
            && merged
                .state
                .status
                .text
                .contains("injected prepared preview refusal")
    );
    assert_eq!(merged.doc.scene, reference);
    assert_eq!(merged.doc.view_revision().1, merged_revision);
    assert!(merged.doc.dirty() && merged.doc.can_undo() && !merged.doc.can_redo());
    assert_eq!(draw(&merged), merged_frame);

    assert!(action(&mut merged, Action::Undo).world);
    assert_eq!(merged.doc.scene, original.doc.scene);
    assert_eq!(view_bits(&merged.doc.scene), view_bits(&original.doc.scene));
    assert!(merged.doc.scene.images[0].same_storage(&kept_image));
    assert_eq!(merged.doc.view_revision().1, original_revision);
    assert!(!merged.doc.dirty() && !merged.doc.can_undo() && merged.doc.can_redo());
    assert_eq!(draw(&merged), original_frame);

    merged.doc.reject_next_prepared_preview = true;
    assert!(!action(&mut merged, Action::Redo).world);
    assert!(
        merged.state.status.error
            && merged
                .state
                .status
                .text
                .contains("injected prepared preview refusal")
    );
    assert_eq!(merged.doc.scene, original.doc.scene);
    assert_eq!(merged.doc.view_revision().1, original_revision);
    assert!(!merged.doc.dirty() && !merged.doc.can_undo() && merged.doc.can_redo());
    assert_eq!(draw(&merged), original_frame);
    assert!(action(&mut merged, Action::Redo).world);
    assert_eq!(merged.doc.scene, reference);
    assert_eq!(merged.doc.view_revision().1, merged_revision);
    assert_eq!(draw(&merged), merged_frame);
    assert!(merged.doc.scene.images[0].same_storage(&kept_image));
    assert!(merged.doc.scene.images[1].same_storage(&imported_image));
    assert_eq!(
        fs::read_dir(".").unwrap().count(),
        0,
        "undo/redo did not save"
    );

    action(&mut merged, Action::Save);
    assert!(!merged.doc.dirty());
    let saved = merged
        .doc
        .path()
        .expect("explicit first Save")
        .to_path_buf();
    assert_eq!(saved.extension().unwrap(), "json");
    assert!(saved
        .file_name()
        .unwrap()
        .to_string_lossy()
        .starts_with("rozz-project-"));
    assert_eq!(fs::read_dir(".").unwrap().count(), 1);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
    assert_eq!(fs::read(&native).unwrap(), inputs[0]);
    assert_eq!(fs::read(&asset).unwrap(), inputs[1]);
    let hidden_native = dir.join("withheld-native.json");
    let hidden_asset = dir.join("withheld-asset.glb");
    fs::rename(&native, &hidden_native).unwrap();
    fs::rename(&asset, &hidden_asset).unwrap();
    assert!(!native.exists() && !asset.exists());

    let reopened = window(&["window", "--scene", saved.to_str().unwrap()]);
    assert_eq!(reopened.doc.scene, reference);
    assert_eq!(
        view_bits(&reopened.doc.scene),
        view_bits(&original.doc.scene)
    );
    assert_eq!(draw(&reopened), merged_frame);
    assert_eq!(fs::read(hidden_native).unwrap(), inputs[0]);
    assert_eq!(fs::read(hidden_asset).unwrap(), inputs[1]);
    assert!(!Path::new("never-written.json").exists());
    assert_eq!(fs::read_dir(".").unwrap().count(), 1);
}

#[test]
fn editor_startup_merge_refuses_an_unrecordable_history_delta() {
    let bytes = STANDARD.decode(NATIVE).unwrap();
    let text = std::str::from_utf8(&bytes)
        .unwrap()
        .trim_start_matches('\u{feff}');
    let mut scene = Scene::parse(text).unwrap();
    let mut oversized = String::with_capacity(8 * 1024 * 1024 + 1);
    oversized.push_str("same-valid-native-identifier");
    scene.objects[0].id = oversized;
    let error = WindowInput::merged_asset(scene, 0, 0).err().unwrap();
    assert_eq!(
        (error.code, error.path.as_str()),
        ("asset_merge_history_budget", "--asset")
    );
}
