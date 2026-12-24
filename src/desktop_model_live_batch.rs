//! Prepare an entire edit/optional checkpoint from a private scene, build its
//! preview and reserve bounded Undo storage *before* the first visible change.
use super::{Change, Document, Generated, Preview, Scene, HISTORY_HEAP_BYTES};
use crate::{error, stock_top_texture_command::ProjectSlot, Result};
use rozzmodeling_live::{Batch, Reject};

pub(super) struct Snapshot {
    before: Vec<u8>,
    after: Vec<u8>,
}
impl Snapshot {
    pub(super) fn heap_bytes(&self) -> usize {
        self.before.capacity() + self.after.capacity() + size_of::<Self>()
    }
    pub(super) fn apply(&self, doc: &mut Document, forward: bool) -> super::Result<()> {
        let bytes = if forward { &self.after } else { &self.before };
        let scene = Scene::parse(std::str::from_utf8(bytes)?)?;
        let (world, preview) =
            Preview::prepare_for(&scene, doc.preview.is_live(), doc.preview.active_actor())?;
        doc.install_snapshot(scene, world, preview);
        Ok(())
    }
}
pub(in super::super) struct DroppedAsset(Prepared);
struct Prepared {
    scene: Scene,
    world: Generated,
    preview: Preview,
    history: Box<Snapshot>,
}

fn encode(scene: &Scene) -> Result<Vec<u8>> {
    serde_json::to_vec(scene).map_err(|why| error("editor_encoding", "scene", why))
}

impl Document {
    fn install_snapshot(&mut self, scene: Scene, world: Generated, mut preview: Preview) {
        let prior = std::mem::replace(&mut self.world, world);
        preview.retain_until_ready(&mut self.preview, prior);
        self.preview = preview;
        self.scene = scene;
    }

    fn prepare_batch(
        &self,
        from: Option<Vec<u8>>,
        native: Option<&str>,
    ) -> Result<Option<Prepared>> {
        let loaded = from
            .as_deref()
            .map(|bytes| {
                let text = std::str::from_utf8(bytes)
                    .map_err(|_| error("invalid_json", "checkpoint", "not a UTF-8 project"))?;
                Scene::parse(text.strip_prefix('\u{feff}').unwrap_or(text))
            })
            .transpose()?;
        let scene = match (loaded, native) {
            (Some(scene), None) => scene,
            (Some(scene), Some(native)) => scene.editor_candidate(native)?,
            (None, Some(native)) => self.scene.editor_candidate(native)?,
            (None, None) => return Ok(None),
        };
        self.prepare_scene_edit(scene)
    }
    pub(in super::super) fn prepare_dropped_asset(&self, scene: Scene) -> Result<DroppedAsset> {
        self.prepare_scene_edit(scene)?
            .map(DroppedAsset)
            .ok_or_else(|| error("studio_drop", "scene", "file contains no editable change"))
    }
    pub(in super::super) fn commit_dropped_asset(&mut self, ready: DroppedAsset) {
        self.install_batch(ready.0);
    }
    fn prepare_scene_edit(&self, scene: Scene) -> Result<Option<Prepared>> {
        let before = encode(&self.scene)?;
        let after = encode(&scene)?;
        // Compare the actual on-disk representation, including signed zero.
        if before == after {
            return Ok(None);
        }
        let history = Box::new(Snapshot { before, after });
        if history.heap_bytes() > HISTORY_HEAP_BYTES {
            return Err(error(
                "editor_history_budget",
                "commands",
                "transaction is too large for one Undo entry",
            ));
        }
        let (world, preview) =
            Preview::prepare_for(&scene, self.preview.is_live(), self.preview.active_actor())?;
        Ok(Some(Prepared {
            scene,
            world,
            preview,
            history,
        }))
    }

    fn install_batch(&mut self, prepared: Prepared) {
        let Prepared {
            scene,
            world,
            preview,
            history,
        } = prepared;
        self.install_snapshot(scene, world, preview);
        self.record(Change::LiveBatch(history));
    }

    pub(in super::super) fn apply_live_commands(&mut self, commands: &str) -> Result<bool> {
        rozzmodeling_live::validate_console(commands).map_err(|_| {
            error(
                "editor_invalid_command",
                "commands",
                "expected 1..32 bounded scene commands, no project operations",
            )
        })?;
        let Some(prepared) = self.prepare_batch(None, Some(commands))? else {
            return Ok(false);
        };
        self.install_batch(prepared);
        Ok(true)
    }

    /// Returns (world_changed, checkpoint_name_confirmed). File and memory
    /// commit share a boundary: after a successful disk publish only infallible
    /// swaps remain. Only an explicitly granted local copy may be saved or loaded.
    pub(in super::super) fn apply_bridge_batch(
        &mut self,
        batch: &Batch,
        mut checkpoint: Option<&mut ProjectSlot<'_>>,
    ) -> std::result::Result<(bool, bool), Reject> {
        if (batch.save || batch.load) && checkpoint.is_none() {
            return Err(Reject::ProjectNotGranted);
        }
        let from = if batch.load {
            Some(
                checkpoint
                    .as_deref()
                    .ok_or(Reject::ProjectNotGranted)?
                    .load()
                    .map_err(|_| Reject::ProjectConflict)?,
            )
        } else {
            None
        };
        let candidate = self
            .prepare_batch(from, batch.scene.as_deref())
            .map_err(|_| Reject::InvalidCommand)?;
        let name_confirmed = if batch.save {
            let scene = candidate.as_ref().map_or(&self.scene, |p| &p.scene);
            let bytes = encode(scene).map_err(|_| Reject::InvalidCommand)?;
            checkpoint
                .take()
                .ok_or(Reject::ProjectNotGranted)?
                .save(bytes)
                .map_err(|_| Reject::ProjectConflict)?
        } else {
            true
        };
        let changed = candidate.is_some();
        if let Some(ready) = candidate {
            self.install_batch(ready);
        }
        if !changed && !batch.save {
            return Err(Reject::Unchanged);
        }
        Ok((changed, name_confirmed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    fn doc() -> Document {
        Document::new(Scene::empty(), None).unwrap()
    }
    fn add(id: &str) -> Value {
        json!({"op":"create_object","object":{"id":id,"position":[0,0,0],"geometry":{"kind":"box","size":[1,1,1]},"material":{"base_color":[0.5,0.2,0.1],"metallic":0.0,"roughness":0.5}}})
    }
    fn native(entries: Vec<Value>) -> String {
        json!({"version":1,"commands":entries}).to_string()
    }
    #[test]
    fn one_ui_and_wire_transaction_has_one_undo_redo_and_no_failed_prefix() {
        let mut d = doc();
        let initial = serde_json::to_vec(&d.scene).unwrap();
        let before = d.authored_stamp();
        let invalid = native(vec![add("a"), json!({"op":"delete_object","id":"absent"})]);
        assert!(d.apply_live_commands(&invalid).is_err());
        assert_eq!(d.authored_stamp(), before);
        assert_eq!(serde_json::to_vec(&d.scene).unwrap(), initial);
        assert!(d.undo.is_empty());
        assert!(d.redo.is_empty());
        assert!(d.world.meshes.is_empty());
        let edits = vec![
            add("a"),
            add("b"),
            json!({"op":"modify_object","id":"a","position":[1.25,2.0,0.0]}),
            json!({"op":"delete_object","id":"b"}),
            json!({"op":"set_camera","camera":{"eye":[2,1,4],"target":[0,0,0],"fov_y_deg":48}}),
            json!({"op":"set_light","light":{"direction":[0.7,0.6,0.3],"color":[0.3,1,0.8],"intensity":1.2}}),
        ];
        let mut oracle = Scene::empty();
        oracle.apply_json(&native(edits.clone())).unwrap();
        let wanted = serde_json::to_vec(&oracle).unwrap();
        let batch =
            Batch::parse(&serde_json::to_vec(&json!({"revision":"1","commands":edits})).unwrap())
                .unwrap();
        assert_eq!(d.apply_bridge_batch(&batch, None), Ok((true, true)));
        assert_eq!(serde_json::to_vec(&d.scene).unwrap(), wanted);
        assert_eq!(d.world.meshes.len(), 1);
        assert_eq!(d.undo.len(), 1);
        assert!(d.undo().unwrap());
        assert_eq!(serde_json::to_vec(&d.scene).unwrap(), initial);
        assert!(d.undo.is_empty() && d.world.meshes.is_empty());
        assert!(d.apply_live_commands(&invalid).is_err());
        assert!(d.redo().unwrap());
        assert_eq!(serde_json::to_vec(&d.scene).unwrap(), wanted);
        assert_eq!(d.world.meshes.len(), 1);
        let before = d.authored_stamp();
        let uncapped = native(vec![json!({"op":"duplicate_object","id":"a","new_id":"z"})]);
        assert!(d.apply_live_commands(&uncapped).is_err());
        assert_eq!(d.authored_stamp(), before);
        let bad=Batch::parse(br#"{"revision":"2","commands":[{"op":"delete_object","id":"a"},{"op":"save_project"}]}"#).unwrap();
        assert_eq!(
            d.apply_bridge_batch(&bad, None),
            Err(Reject::ProjectNotGranted)
        );
        assert_eq!(d.authored_stamp(), before);
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use super::*;
    use serde_json::json;
    use std::{
        fs,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };
    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn batch(ops: serde_json::Value) -> Batch {
        Batch::parse(&serde_json::to_vec(&json!({"revision":"1","commands":ops})).unwrap()).unwrap()
    }

    #[test]
    fn immutable_checkpoint_reopens_newest_and_failing_save_keeps_undo_scene_and_files() {
        let path = std::env::temp_dir().join(format!(
            "rozz-live-checkpoint-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        let home = Scratch(path);
        let grant = home.0.join("only.json");
        let mut slot = match ProjectSlot::pin(&grant) {
            Ok(slot) => slot,
            Err(e) if e.code == "project_slot_platform" => return,
            Err(e) => panic!("{e}"),
        };
        let mut d = Document::new(Scene::empty(), None).unwrap();
        let create = json!({"op":"create_object","object":{"id":"a","position":[0,0,0],"geometry":{"kind":"box","size":[1,1,1]},"material":{"base_color":[1,0,0],"roughness":0.4,"metallic":0}}});
        let save = json!({"op":"save_project"});
        let load = json!({"op":"load_project"});
        let mut other = ProjectSlot::pin(&grant).unwrap();
        let first = batch(json!([create, save]));
        assert_eq!(
            d.apply_bridge_batch(&first, Some(&mut slot)),
            Ok((true, true))
        );
        let original = fs::read(&grant).unwrap();
        assert_eq!(original, encode(&d.scene).unwrap());
        // A second grant made before the first save cannot take ownership.
        let alternate = batch(json!([{"op":"modify_object","id":"a","position":[9,0,0]},save]));
        let substamp = d.authored_stamp();
        assert_eq!(
            d.apply_bridge_batch(&alternate, Some(&mut other)),
            Err(Reject::ProjectConflict)
        );
        assert_eq!(d.authored_stamp(), substamp);
        drop(other);
        let move_a = json!({"op":"modify_object","id":"a","position":[5,0,0]});
        let second = batch(json!([load, move_a, save]));
        assert_eq!(
            d.apply_bridge_batch(&second, Some(&mut slot)),
            Ok((true, true))
        );
        let target = encode(&d.scene).unwrap();
        assert_eq!(fs::read(&grant).unwrap(), original);
        drop(slot);
        let mut reopened = ProjectSlot::pin(&grant).unwrap();
        let mut doc2 = Document::new(Scene::empty(), None).unwrap();
        assert_eq!(
            doc2.apply_bridge_batch(&batch(json!([load])), Some(&mut reopened)),
            Ok((true, true))
        );
        assert_eq!(encode(&doc2.scene).unwrap(), target);
        let before = doc2.authored_stamp();
        let history = doc2.undo.len();
        let alien = home.0.join("only.json.r002.rzcheckpoint");
        fs::write(&alien, b"another writer").unwrap();
        assert_eq!(
            doc2.apply_bridge_batch(&alternate, Some(&mut reopened)),
            Err(Reject::ProjectConflict)
        );
        assert_eq!(doc2.authored_stamp(), before);
        assert_eq!(doc2.undo.len(), history);
        assert!(doc2.redo.is_empty());
        assert_eq!(encode(&doc2.scene).unwrap(), target);
        assert_eq!(fs::read(&alien).unwrap(), b"another writer");
        assert_eq!(fs::read_dir(&home.0).unwrap().count(), 3);
    }
}
