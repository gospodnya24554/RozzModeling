//! Deterministic native recovery witnesses without an X11 window or a simulated OS crash.
use super::{
    model::{Document, Field},
    recovery_store::RecoveryStore,
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rozz-recovery-test-{}-{stamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn recovery_root(&self) -> PathBuf {
        let path = self.file("recovery folder");
        fs::create_dir(&path).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn native_open(path: &Path) -> Document {
    let args = ["window", "--scene", path.to_str().unwrap()].map(str::to_owned);
    let opts = crate::Options::parse(&args).unwrap();
    Document::from_window_input(crate::window_input(&opts).unwrap()).unwrap()
}

const SCENE: &str = r#"{
  "version": 1,
  "camera": {"eye": [2, 2, 4], "target": [0, 0, 0], "fov_y_deg": 47},
  "light": {"direction": [0, 1, 0], "color": [1, 1, 1], "intensity": 1},
  "objects": [{
    "id": "box-one", "position": [0, 0, 0],
    "geometry": {"kind": "box", "size": [1, 1, 1]},
    "material": {"base_color": [0.25, 0.5, 0.75], "roughness": 0.5, "metallic": 0}
  }]
}
"#;

fn native_source(scratch: &Scratch) -> (PathBuf, Vec<u8>) {
    let path = scratch.file("Исходный проект.json");
    let mut bytes = vec![0xef, 0xbb, 0xbf];
    bytes.extend_from_slice(SCENE.replace('\n', "\r\n").as_bytes());
    fs::write(&path, &bytes).unwrap();
    (path, bytes)
}

#[test]
fn edited_native_project_checkpoints_to_a_separate_reopenable_scene() {
    let scratch = Scratch::new();
    let root = scratch.recovery_root();
    let (source, original_bytes) = native_source(&scratch);
    let mut document = native_open(&source);
    let mut store = RecoveryStore::new(&root).unwrap();
    assert!(document.recovery_stamp().is_none());
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);

    assert!(document.edit(0, Field::X, 1.25).unwrap());
    let stamp = document.recovery_stamp().expect("accepted author edit");
    let snapshot = document.recovery_snapshot(stamp).unwrap().unwrap();
    assert_eq!(snapshot.stamp, stamp);
    let checkpoint = store.publish(&snapshot.bytes).unwrap();
    assert_ne!(checkpoint, source);
    assert_eq!(fs::read(&source).unwrap(), original_bytes);
    assert_eq!(document.path(), Some(source.as_path()));
    assert!(document.dirty() && document.can_undo() && !document.can_redo());

    let reopened = native_open(&checkpoint);
    assert!(!reopened.dirty());
    assert_eq!(
        reopened.scene.objects[0].position.x.to_bits(),
        1.25_f32.to_bits()
    );
    assert_eq!(reopened.scene, document.scene);
}

#[test]
fn checkpoint_leaves_explicit_save_guard_and_undo_state_intact() {
    let scratch = Scratch::new();
    let root = scratch.recovery_root();
    let (source, original_bytes) = native_source(&scratch);
    let mut document = native_open(&source);
    let mut store = RecoveryStore::new(&root).unwrap();
    assert_eq!(document.recovery_source(), Some(source.as_path()));
    assert!(!document.edit(0, Field::X, 0.0).unwrap());
    assert!(document.edit(0, Field::X, 9000.0).is_err());
    assert!(document.recovery_stamp().is_none());
    assert!(!document.dirty() && !document.can_undo());
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);

    assert!(document.edit(0, Field::X, 0.75).unwrap());
    let before_undo = document.recovery_stamp().unwrap();
    let revision = document.view_revision();
    let snapshot = document.recovery_snapshot(before_undo).unwrap().unwrap();
    assert_eq!(snapshot.source, source);
    let checkpoint = store.publish(&snapshot.bytes).unwrap();
    assert_eq!(fs::read(&checkpoint).unwrap(), snapshot.bytes);
    assert!(document.undo().unwrap());
    assert!(!document.dirty() && document.can_redo());
    assert!(document.recovery_stamp().is_none());
    assert!(document.recovery_snapshot(before_undo).unwrap().is_none());
    assert!(document.redo().unwrap());
    assert_eq!(document.view_revision(), revision);
    let after_redo = document.recovery_stamp().unwrap();
    assert_ne!(
        before_undo, after_redo,
        "do not reuse an old edit stamp on redo"
    );
    assert!(document.recovery_snapshot(before_undo).unwrap().is_none());
    assert!(!document.edit(0, Field::X, 0.75).unwrap());
    assert!(document.edit(0, Field::Red, 2.0).is_err());
    assert_eq!(document.recovery_stamp(), Some(after_redo));

    // Recovery must not adopt a newer disk baseline or mark the project saved.
    let externally_changed = SCENE.replace("box-one", "external-box");
    fs::write(&source, &externally_changed).unwrap();
    assert!(document
        .save()
        .unwrap_err()
        .to_string()
        .contains("Project changed on disk"));
    assert_eq!(fs::read(&source).unwrap(), externally_changed.as_bytes());
    assert_eq!(document.recovery_stamp(), Some(after_redo));
    assert!(document.dirty() && document.can_undo() && !document.can_redo());

    fs::write(&source, &original_bytes).unwrap();
    assert_eq!(document.save().unwrap(), source);
    assert!(!document.dirty() && document.can_undo());
    assert!(document.recovery_stamp().is_none());
    assert!(document.recovery_snapshot(after_redo).unwrap().is_none());
    assert_eq!(document.recovery_source(), Some(source.as_path()));
    assert_eq!(native_open(&source).scene, document.scene);
    assert_eq!(fs::read(&checkpoint).unwrap(), snapshot.bytes);
}

#[test]
fn recovery_captures_the_embedded_paint_edit_without_the_held_pose() {
    use crate::{
        rig::HeldStockTopPose,
        scene::{Scene, StockTopTexture},
    };

    let scratch = Scratch::new();
    let root = scratch.recovery_root();
    let source = scratch.file("stock top.json");
    let mut scene = Scene::parse(include_str!("../examples/human-stock-top.scene.json")).unwrap();
    let old = include_bytes!("../examples/stock-top-pattern-64.png");
    let new = include_bytes!("../examples/stock-top-detail-256.png");
    scene
        .attach_stock_top_texture(StockTopTexture::from_png(old.to_vec()).unwrap())
        .unwrap();
    let original = serde_json::to_vec(&scene).unwrap();
    fs::write(&source, &original).unwrap();
    let mut document = native_open(&source);
    let bind = document.preview.stock_top_view().unwrap();
    assert!(document
        .hold_stock_top(0, bind, HeldStockTopPose::Walk40)
        .unwrap());
    let walk = document.preview.stock_top_view().unwrap();
    assert_eq!(walk.sample.held(), Some(HeldStockTopPose::Walk40));
    assert!(document.recovery_stamp().is_none());
    assert!(!document.dirty() && !document.can_undo());
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);

    // Use the rolled-in production reload's sealed decode/apply path, not
    // direct mutation of the committed descriptor or its cached pixels.
    let (lease, work) = document.begin_stock_top_reload(0, walk).unwrap();
    let ready = work
        .decode(StockTopTexture::from_png(new.to_vec()).unwrap())
        .unwrap();
    assert!(document
        .finish_stock_top_reload(0, walk, lease, ready)
        .unwrap());
    let stamp = document.recovery_stamp().unwrap();
    assert!(document
        .hold_stock_top(0, walk, HeldStockTopPose::Run45)
        .unwrap());
    assert_eq!(document.recovery_stamp(), Some(stamp));
    let snapshot = document.recovery_snapshot(stamp).unwrap().unwrap();
    let checkpoint = RecoveryStore::new(&root)
        .unwrap()
        .publish(&snapshot.bytes)
        .unwrap();
    assert_eq!(fs::read(&source).unwrap(), original);
    assert!(document.dirty() && document.can_undo());
    assert_eq!(
        document.preview.stock_top_view().unwrap().sample.held(),
        Some(HeldStockTopPose::Run45)
    );
    let reopened = native_open(&checkpoint);
    assert_eq!(reopened.scene, document.scene);
    assert!(!reopened.dirty() && !reopened.can_undo());
    assert_eq!(
        reopened.preview.stock_top_view().unwrap().sample.held(),
        Some(HeldStockTopPose::Bind)
    );
    assert_eq!(
        reopened
            .scene
            .stock_athletic_top
            .as_ref()
            .unwrap()
            .texture
            .as_ref()
            .unwrap()
            .image()
            .unwrap()
            .bytes(),
        new,
    );
}

#[test]
fn interrupted_publish_leaves_the_previous_session_checkpoint_and_no_other_session_changes() {
    let scratch = Scratch::new();
    let root = scratch.recovery_root();
    let (source, original_bytes) = native_source(&scratch);
    let (mut a, mut b) = (native_open(&source), native_open(&source));
    let (mut first, mut second) = (
        RecoveryStore::new(&root).unwrap(),
        RecoveryStore::new(&root).unwrap(),
    );
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
    assert!(a.edit(0, Field::X, 0.25).unwrap());
    assert!(b.edit(0, Field::X, 2.0).unwrap());
    let (a_stamp, b_stamp) = (a.recovery_stamp().unwrap(), b.recovery_stamp().unwrap());
    assert_ne!(a_stamp, b_stamp);
    assert!(a.recovery_snapshot(b_stamp).unwrap().is_none());
    let a_before = a.recovery_snapshot(a_stamp).unwrap().unwrap().bytes;
    let b_before = b.recovery_snapshot(b_stamp).unwrap().unwrap().bytes;
    let a_path = first.publish(&a_before).unwrap();
    let b_path = second.publish(&b_before).unwrap();
    assert_ne!(
        a_path.parent(),
        b_path.parent(),
        "same source, isolated sessions"
    );
    for path in [&a_path, &b_path] {
        assert_eq!(
            path.ancestors().nth(2),
            Some(fs::canonicalize(&root).unwrap().as_path())
        );
        assert_eq!(path.file_name().unwrap(), "latest.scene.json");
    }

    assert!(a.edit(0, Field::X, 1.5).unwrap());
    let after_stamp = a.recovery_stamp().unwrap();
    let a_after = a.recovery_snapshot(after_stamp).unwrap().unwrap().bytes;
    // Test fault inside the staged-file path; no sleep, process crash, or
    // power-loss durability claim. The actual old checkpoint must reopen.
    assert_eq!(
        first.publish_interrupted(&a_after).unwrap_err().kind(),
        std::io::ErrorKind::Interrupted,
    );
    assert_eq!(fs::read(&a_path).unwrap(), a_before);
    assert_eq!(fs::read(&b_path).unwrap(), b_before);
    assert_eq!(native_open(&a_path).scene.objects[0].position.x, 0.25);
    assert_eq!(fs::read(&source).unwrap(), original_bytes);
    assert_eq!(a.recovery_stamp(), Some(after_stamp));
    assert!(a.dirty() && a.can_undo());
    assert_eq!(fs::read_dir(a_path.parent().unwrap()).unwrap().count(), 1);

    assert_eq!(first.publish(&a_after).unwrap(), a_path);
    assert_eq!(fs::read(&a_path).unwrap(), a_after);
    assert_eq!(native_open(&a_path).scene.objects[0].position.x, 1.5);
    assert_eq!(native_open(&b_path).scene.objects[0].position.x, 2.0);
    assert_eq!(fs::read(&b_path).unwrap(), b_before);
    assert_eq!(fs::read(&source).unwrap(), original_bytes);
    assert_eq!(fs::read_dir(a_path.parent().unwrap()).unwrap().count(), 1);
    assert_eq!(fs::read_dir(b_path.parent().unwrap()).unwrap().count(), 1);
    assert_eq!(fs::read_dir(&root).unwrap().count(), 2);
}

#[test]
fn moving_to_save_copy_revokes_recovery_for_the_original_session() {
    struct RemoveOnDrop(PathBuf);
    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let scratch = Scratch::new();
    let root = scratch.recovery_root();
    let (source, original_bytes) = native_source(&scratch);
    let mut document = native_open(&source);
    assert!(document.edit(0, Field::X, 0.25).unwrap());
    let stamp = document.recovery_stamp().unwrap();
    let snapshot = document.recovery_snapshot(stamp).unwrap().unwrap();
    let checkpoint = RecoveryStore::new(&root)
        .unwrap()
        .publish(&snapshot.bytes)
        .unwrap();
    let copy = RemoveOnDrop(document.save_copy().unwrap());
    assert!(!document.dirty());
    assert_eq!(document.path(), Some(copy.0.as_path()));
    assert!(document.recovery_source().is_none());
    assert_eq!(native_open(&copy.0).scene.objects[0].position.x, 0.25);
    assert!(document.edit(0, Field::X, 0.5).unwrap());
    assert!(document.dirty());
    assert!(document.recovery_stamp().is_none());
    assert!(document.recovery_snapshot(stamp).unwrap().is_none());
    assert_eq!(fs::read(&checkpoint).unwrap(), snapshot.bytes);
    assert_eq!(fs::read(&source).unwrap(), original_bytes);
}

#[test]
fn actual_recovery_coalesces_at_a_supplied_idle_deadline_without_duplicate_publication() {
    use super::ProjectRecovery;
    use std::time::{Duration, Instant};

    let scratch = Scratch::new();
    let root = scratch.recovery_root();
    let (source, original_bytes) = native_source(&scratch);
    let mut document = native_open(&source);
    let mut recovery = ProjectRecovery::new(&root).unwrap();
    let first = Instant::now();
    let second = first + Duration::from_millis(250);
    let debounce = Duration::from_millis(600);
    let due = second + debounce;
    recovery.advance(&document, first, true, true);
    assert!(recovery.deadline().is_none());
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);

    assert!(document.edit(0, Field::X, 0.25).unwrap());
    recovery.advance(&document, first, true, true);
    assert_eq!(recovery.deadline(), Some(first + debounce));
    assert!(document.edit(0, Field::X, 0.75).unwrap());
    recovery.advance(&document, second, true, true);
    assert_eq!(recovery.deadline(), Some(due));
    assert!(!document.edit(0, Field::X, 0.75).unwrap());
    recovery.advance(&document, first + debounce, true, true);
    assert_eq!(recovery.deadline(), Some(due));
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);

    // The production controller receives exactly the same instants here as a
    // window loop would. Busy at the actual due time is not a capture.
    recovery.advance(&document, due, true, false);
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
    let settled = due + Duration::from_millis(1);
    recovery.advance(&document, settled, true, true);
    let mut children = fs::read_dir(&root).unwrap();
    let session = children.next().unwrap().unwrap().path();
    assert!(children.next().is_none());
    let checkpoint = session.join("latest.scene.json");
    let checkpoint_bytes = fs::read(&checkpoint).unwrap();
    assert_eq!(
        checkpoint_bytes,
        serde_json::to_vec(&document.scene).unwrap()
    );
    assert_eq!(native_open(&checkpoint).scene.objects[0].position.x, 0.75);
    assert_eq!(fs::read(&source).unwrap(), original_bytes);
    assert!(document.dirty());
    assert!(recovery.deadline().is_none());
    // Keep an old inode live so even a same-byte atomic replacement can be
    // detected on the supported Linux desktop. No filesystem time heuristic.
    #[cfg(unix)]
    let old_inode = fs::File::open(&checkpoint).unwrap();

    let later = settled + debounce;
    recovery.advance(&document, later, true, true);
    assert!(recovery.deadline().is_none());
    assert!(document.edit(0, Field::X, 1.0).unwrap());
    recovery.advance(&document, later, true, true);
    assert_eq!(recovery.deadline(), Some(later + debounce));
    assert_eq!(document.save().unwrap(), source);
    recovery.advance(&document, later + debounce, true, true);
    assert!(recovery.deadline().is_none());
    assert!(!document.dirty());
    assert_eq!(native_open(&source).scene.objects[0].position.x, 1.0);
    assert_eq!(fs::read(&checkpoint).unwrap(), checkpoint_bytes);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            fs::metadata(&checkpoint).unwrap().ino(),
            old_inode.metadata().unwrap().ino()
        );
    }
    assert_eq!(fs::read_dir(session).unwrap().count(), 1);
}

#[test]
fn recovery_rejects_empty_or_oversize_payload_before_creating_a_session() {
    let scratch = Scratch::new();
    let root = scratch.recovery_root();
    let mut store = RecoveryStore::new(&root).unwrap();
    let too_large = vec![b' '; crate::scene::MAX_SCENE_BYTES + 1];
    for rejected in [b"".as_slice(), &too_large] {
        assert_eq!(
            store.publish(rejected).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput,
        );
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
    }
    assert!(RecoveryStore::new(&scratch.file("not created")).is_err());
    assert!(!scratch.file("not created").exists());
    let file = scratch.file("not a folder");
    fs::write(&file, b"preserve").unwrap();
    assert!(RecoveryStore::new(&file).is_err());
    assert_eq!(fs::read(&file).unwrap(), b"preserve");
}

#[cfg(unix)]
#[test]
fn recovery_store_refuses_symlink_root_and_a_substituted_session_leaf() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    let scratch = Scratch::new();
    let root = scratch.recovery_root();
    let fake_root = scratch.file("symlink");
    symlink(&root, &fake_root).unwrap();
    assert!(RecoveryStore::new(&fake_root).is_err());
    assert!(RecoveryStore::new(&fake_root.join(".")).is_err());
    let mut store = RecoveryStore::new(&root).unwrap();
    let (source, original_bytes) = native_source(&scratch);
    let mut document = native_open(&source);
    assert!(document.edit(0, Field::X, 0.25).unwrap());
    let stamp = document.recovery_stamp().unwrap();
    let first = document.recovery_snapshot(stamp).unwrap().unwrap().bytes;
    let checkpoint = store.publish(&first).unwrap();
    let dir = checkpoint.parent().unwrap();
    assert_eq!(fs::metadata(dir).unwrap().permissions().mode() & 0o077, 0);
    assert_eq!(
        fs::metadata(&checkpoint).unwrap().permissions().mode() & 0o077,
        0
    );
    let old = dir.join("retained.scene.json");
    fs::rename(&checkpoint, &old).unwrap();
    symlink(&source, &checkpoint).unwrap();
    assert!(store.publish(&first).is_err());
    assert!(fs::symlink_metadata(&checkpoint).unwrap().is_symlink());
    assert_eq!(fs::read(&source).unwrap(), original_bytes);
    assert_eq!(fs::read(&old).unwrap(), first);
}
