//! At most one background extent reader; keep the last complete chunk set,
//! recheck the user's current frustum, authored epoch and pinned store before
//! publication. A dirty document or an explicitly saved snapshot stays put.
use super::{Arc, Document, Editor, JoinHandle, Mutex, Pager, Stamp};
use crate::{
    asset_project::world::{default_aspect, Focus, Meta},
    scene::Camera,
    Scene,
};
struct Request {
    ids: Vec<usize>,
    stamp: Stamp,
    task: JoinHandle<crate::Result<Scene>>,
}
pub(super) struct Spatial {
    meta: Meta,
    focus: Focus,
    shown: Vec<usize>,
    shown_center: [i32; 2],
    pending: Option<Request>,
    failed: Option<Vec<usize>>,
}
impl Spatial {
    pub(super) fn new(meta: Meta) -> Self {
        let mut focus = Focus::default();
        let shown = meta.visible_stable(&meta.home(), default_aspect(), &mut focus);
        Self {
            meta,
            shown_center: focus.coordinate(),
            focus,
            shown,
            pending: None,
            failed: None,
        }
    }
    pub(super) fn tile_m(&self) -> f32 {
        self.meta.tile_m()
    }
    pub(super) fn label(&self) -> String {
        format!(
            "Spatial world: {} visible chunks, focus {},{}. WASD to travel. Edits pin this view.",
            self.shown.len(),
            self.shown_center[0],
            self.shown_center[1]
        )
    }
    pub(super) fn pending(&self) -> bool {
        self.pending.is_some()
    }
    pub(super) fn tick(
        &mut self,
        reader: &Arc<Mutex<Pager>>,
        editor: &mut Editor,
        eligible: bool,
        camera: Camera,
        aspect: f32,
    ) -> (bool, bool) {
        let stamp = editor.doc.authored_stamp();
        let safe = eligible
            && !editor.doc.dirty()
            && editor.doc.path().is_none()
            && !editor.doc.can_redo()
            && !editor.doc.can_undo();
        let ids = self.meta.visible_stable(&camera, aspect, &mut self.focus);
        if self.failed.as_ref().is_some_and(|p| p != &ids) {
            self.failed = None;
        }
        if self.pending.as_ref().is_some_and(|p| p.task.is_finished()) {
            let req = self.pending.take().expect("finished world request");
            let result = req
                .task
                .join()
                .map_err(|_| "world reader stopped".to_string())
                .and_then(|v| v.map_err(|e| e.to_string()));
            if safe && req.ids == ids && stamp == req.stamp {
                let next = result.and_then(|mut scene| {
                    scene.camera = camera;
                    let doc = Document::new(scene, None).map_err(|e| e.to_string())?;
                    reader
                        .lock()
                        .map_err(|_| "world reader stopped".to_string())?
                        .check()
                        .map_err(|e| e.to_string())?;
                    Ok(doc)
                });
                match next {
                    Ok(doc) => {
                        let selected = editor
                            .doc
                            .scene
                            .objects
                            .get(editor.state.selected)
                            .map(|o| o.id.as_str())
                            .and_then(|id| doc.scene.objects.iter().position(|o| o.id == id))
                            .unwrap_or(0);
                        let input = editor.state.static_add_input;
                        *editor = Editor::new(doc);
                        editor.state.static_add_input = input;
                        editor.set_selected(selected);
                        self.shown_center = self.focus.coordinate();
                        self.shown = ids;
                        editor.status(self.label(), false);
                        return (true, true);
                    }
                    Err(e) => {
                        self.failed = Some(ids);
                        editor.status(format!("Kept last complete spatial view: {e}"), true);
                        return (false, true);
                    }
                }
            }
        }
        if safe && self.pending.is_none() && ids != self.shown && self.failed.as_ref() != Some(&ids)
        {
            let r = Arc::clone(reader);
            let target = ids.clone();
            match std::thread::Builder::new()
                .name("rozz-spatial-extent".into())
                .spawn(move || {
                    r.lock()
                        .map_err(|_| crate::error("asset_io", "--store", "world reader stopped"))?
                        .spatial_scene(&target, camera)
                }) {
                Ok(task) => {
                    self.pending = Some(Request { ids, stamp, task });
                }
                Err(why) => {
                    self.failed = Some(ids);
                    editor.status(format!("Kept last complete spatial view: {why}"), true);
                    return (false, true);
                }
            }
        }
        (false, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        path::PathBuf,
        time::{Duration, Instant},
    };
    fn temp() -> PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "rozz-world-ui-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        path
    }
    fn settle(nav: &mut Spatial, r: &Arc<Mutex<Pager>>, ed: &mut Editor, c: Camera) {
        let t = Instant::now();
        loop {
            nav.tick(r, ed, true, c, 16. / 9.);
            if !nav.pending() {
                break;
            }
            assert!(t.elapsed() < Duration::from_secs(8));
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    #[test]
    fn actual_editor_publishes_last_camera_only_pins_edits_and_rejects_replaced_source() {
        let dir = temp();
        let input = dir.join("field.json");
        let pack = dir.join("world.rzworld");
        let heights: Vec<_> = (0..65 * 65).map(|p| ((p / 65) as f32) * 0.02).collect();
        fs::write(&input,serde_json::json!({"version":1,"intervals":64,"origin_xz":[0,0],"cell_m":1,"heights":heights,"river_cells":4225,
            "camera":{"eye":[7,9,13],"target":[7,0,7],"fov_y_deg":50}}).to_string()).unwrap();
        crate::asset_project::run(&[
            "build-world".into(),
            "--heightfield".into(),
            input.to_str().unwrap().into(),
            "--out".into(),
            pack.to_str().unwrap().into(),
        ])
        .unwrap();
        let (p, s) = Pager::open(&pack, 0).unwrap();
        let home = s.camera;
        let at = |x, z| {
            let v = glam::Vec3::new(x, 0., z);
            Camera {
                eye: home.eye + v,
                target: home.target + v,
                ..home
            }
        };
        let mut nav = Spatial::new(p.spatial().unwrap().clone());
        let r = Arc::new(Mutex::new(p));
        let mut ed = Editor::new(Document::new(s, None).unwrap());
        let shown = |ed: &Editor| {
            ed.doc
                .scene
                .objects
                .iter()
                .map(|o| o.id.clone())
                .collect::<Vec<_>>()
        };
        let home_ids = shown(&ed);
        assert!(home_ids.len() > 1);
        let b = at(19., 11.);
        let c = at(37., 36.);
        assert!(!nav.tick(&r, &mut ed, true, b, 16. / 9.).0);
        assert_eq!(shown(&ed), home_ids);
        settle(&mut nav, &r, &mut ed, c);
        assert!(ed.doc.world.meshes.len() > 1);
        assert_ne!(home_ids, shown(&ed));
        assert_eq!(ed.doc.scene.camera, c);
        assert!(!shown(&ed).iter().any(|v| v == "land_0_0"));
        let before = shown(&ed);
        let pinned = ed.doc.authored_stamp();
        assert!(!nav.tick(&r, &mut ed, true, b, 16. / 9.).0);
        #[cfg(not(windows))]
        {
            fs::rename(&pack, dir.join("replaced")).unwrap();
            settle(&mut nav, &r, &mut ed, b);
            assert_eq!(shown(&ed), before);
            assert_eq!(ed.doc.authored_stamp(), pinned);
            assert!(ed.state.status.error);
        }
        #[cfg(windows)]
        {
            // Windows NTFS pins the opened store without FILE_SHARE_DELETE,
            // so replacing the active pack is refused directly by the OS.
            let err = fs::rename(&pack, dir.join("replaced")).unwrap_err();
            assert_eq!(err.raw_os_error(), Some(32));
            settle(&mut nav, &r, &mut ed, b);
            let _ = (before, pinned);
        }
        ed.doc.add_primitive(0, false).unwrap();
        let dirty = shown(&ed);
        settle(&mut nav, &r, &mut ed, home);
        assert_eq!(shown(&ed), dirty);
        assert!(ed.doc.dirty());
        assert!(!nav.pending());
        drop((nav, r));
        fs::remove_dir_all(dir).unwrap();
    }
}
