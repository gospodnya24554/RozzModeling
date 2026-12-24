//! Exercise the real options, startup document, controller and Save without a display.
use super::{model::Field, ui::Action, Document, Editor, Effects, Renderer, WindowInput};
use crate::{
    glb,
    scene::{Geometry, Material, Object, Scene},
    texture::{self, BaseColorFilter, Binding},
    Options,
};
use glam::{Vec2, Vec3};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

const CHILD: &str = "desktop::asset_open_tests::asset_controller_save_child";
const ASSET_ENV: &str = "ROZZ_TEST_EDITOR_ASSET_OPEN_INPUT";

struct Room(PathBuf);

impl Room {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("rozz-asset-open-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn example() -> Vec<u8> {
    let mut scene = Scene::empty();
    scene.images.push(texture::make_test_image(
        2,
        2,
        4,
        &[
            203, 32, 109, 255, 13, 184, 96, 255, 75, 35, 229, 255, 228, 166, 25, 255,
        ],
    ));
    for (row, position, base_color) in [
        (0, Vec3::new(-0.65, 0.02, 0.04), Vec3::new(0.82, 0.4, 0.19)),
        (1, Vec3::new(0.63, 0.15, 0.11), Vec3::new(0.78, 0.87, 0.92)),
    ] {
        scene.objects.push(Object {
            id: format!("panel-{row}"),
            position,
            double_sided: false,
            geometry: Geometry::Mesh {
                positions: vec![
                    Vec3::new(-0.59, -0.44, 0.),
                    Vec3::new(0.51, -0.33, 0.),
                    Vec3::new(0.12, 0.61, 0.),
                ],
                indices: vec![0, 1, 2],
                normals: vec![Vec3::Z; 3],
                uv: if row == 1 {
                    vec![
                        Vec2::new(0.06, 0.92),
                        Vec2::new(0.89, 0.83),
                        Vec2::new(0.47, 0.12),
                    ]
                } else {
                    Vec::new()
                },
            },
            material: Material {
                base_color,
                roughness: 0.71,
                metallic: 0.08,
            },
            base_color_texture: (row == 1).then_some(Binding {
                image: 0,
                alpha_factor: 1.,
                alpha_cutoff: None,
                filter: BaseColorFilter::Nearest,
            }),
            normal_texture: None,
            metallic_roughness_texture: None,
        });
    }
    let mut bytes = Vec::new();
    glb::write_glb(&scene.generate().unwrap(), &mut bytes).unwrap();
    bytes
}

fn opts(args: &[&str]) -> Vec<String> {
    args.iter().map(|arg| (*arg).into()).collect()
}

fn action(editor: &mut Editor, action: Action) -> Effects {
    let mut effects = Effects::default();
    editor.action(action, false, &editor.layout((900, 620)), &mut effects);
    effects
}

fn draw(editor: &Editor) -> (Vec<u32>, Vec<u32>) {
    let world = editor.doc.preview.visible_world(&editor.doc.world);
    let mut renderer = Renderer::new();
    renderer.enable_replay_phases();
    let rgb = renderer
        .render(world, &world.camera, 113, 79)
        .unwrap()
        .to_vec();
    let depth = renderer
        .replay_frame()
        .1
        .iter()
        .map(|&z| z.to_bits())
        .collect::<Vec<_>>();
    assert!(depth.iter().any(|&z| f32::from_bits(z) > 0.0));
    (rgb, depth)
}

#[test]
fn editor_static_glb_opens_edits_saves_and_reopens_native_copy() {
    // A real Save writes in the process working directory. Isolate that
    // directory in a test child, without changing cwd in Cargo's shared runner.
    let room = Room::new();
    let source_dir = room.0.join("asset");
    let edit_dir = room.0.join("working");
    fs::create_dir(&source_dir).unwrap();
    fs::create_dir(&edit_dir).unwrap();
    let source = source_dir.join("sample.GLb");
    fs::write(&source, example()).unwrap();
    let child = Command::new(std::env::current_exe().unwrap())
        .current_dir(&edit_dir)
        .env(ASSET_ENV, &source)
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
#[ignore = "isolated child of editor_static_glb_opens_edits_saves_and_reopens_native_copy"]
fn asset_controller_save_child() {
    let source = PathBuf::from(std::env::var_os(ASSET_ENV).expect("isolated asset test child"));
    let old = fs::read(&source).unwrap();
    let source_str = source.to_str().unwrap();
    let arguments = opts(&["window", "--asset", source_str, "--smoke-frames", "1"]);
    let parsed = Options::parse(&arguments).unwrap();
    let input = crate::window_input(&parsed).unwrap();
    assert!(matches!(&input, WindowInput::Legacy { project: None, .. }));
    let mut editor = Editor::new(Document::from_window_input(input).unwrap());
    assert_eq!(
        fs::read_dir(".").unwrap().count(),
        0,
        "open/preview must not save"
    );
    assert_eq!(editor.doc.world.meshes.len(), 2);
    assert_eq!(editor.doc.scene.images.len(), 1);
    let reference = opts(&[
        "import",
        "--asset",
        source_str,
        "--out",
        "never-written.json",
    ]);
    let reference = Options::parse(&reference).unwrap();
    let (reference, report) = crate::scene_input(&reference).unwrap();
    assert!(report.unwrap().warnings.is_empty());
    assert_eq!(editor.doc.scene, reference);
    assert_eq!(editor.doc.world.meshes[0].indices, [0, 1, 2]);
    assert!(editor.doc.world.meshes[1].paint.is_some());
    let initial = draw(&editor);

    action(&mut editor, Action::Select(0));
    action(&mut editor, Action::Number(Field::X));
    editor.state.number.as_mut().unwrap().text = "0.375".into();
    let mut effects = Effects::default();
    assert!(editor.commit(&mut effects) && effects.world);
    assert_eq!(
        editor.doc.scene.objects[0].position.x.to_bits(),
        0.375_f32.to_bits()
    );
    assert_eq!(editor.doc.scene.objects[1], reference.objects[1]);
    assert!(editor.doc.dirty());
    let edited = editor.doc.scene.clone();
    let edited_frame = draw(&editor);
    assert_ne!(edited_frame.0, initial.0);
    assert_ne!(edited_frame.1, initial.1);

    assert!(action(&mut editor, Action::Undo).world);
    assert_eq!(editor.doc.scene, reference);
    assert_eq!(draw(&editor), initial);
    assert!(action(&mut editor, Action::Redo).world);
    assert_eq!(editor.doc.scene, edited);
    assert_eq!(draw(&editor), edited_frame);
    assert_eq!(
        fs::read_dir(".").unwrap().count(),
        0,
        "edits must not auto-save"
    );

    action(&mut editor, Action::Save);
    assert!(!editor.doc.dirty());
    let files = fs::read_dir(".")
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    assert_eq!(files.len(), 1);
    let save = &files[0];
    assert_eq!(save.extension().unwrap(), "json");
    assert!(save
        .file_name()
        .unwrap()
        .to_string_lossy()
        .starts_with("rozz-project-"));
    assert_eq!(fs::read(&source).unwrap(), old);
    assert_eq!(fs::read_dir(source.parent().unwrap()).unwrap().count(), 1);
    let parked = source.with_file_name("withheld.glb");
    fs::rename(&source, &parked).unwrap();
    assert!(!source.exists());

    let arguments = opts(&["window", "--scene", save.to_str().unwrap()]);
    let parsed = Options::parse(&arguments).unwrap();
    let reopened = crate::window_input(&parsed).unwrap();
    assert!(matches!(&reopened, WindowInput::Loaded(_)));
    let reopened = Editor::new(Document::from_window_input(reopened).unwrap());
    assert_eq!(reopened.doc.scene, edited);
    assert_eq!(draw(&reopened), edited_frame);
    assert_eq!(fs::read(&parked).unwrap(), old);
    assert!(!Path::new("never-written.json").exists());
    assert_eq!(fs::read_dir(".").unwrap().count(), 1);
}
