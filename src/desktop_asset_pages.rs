//! At most one background read/PNG validation and one pending page choice.
//! The visible document and its camera are not changed until the replacement
//! document is valid and still matches the user's last clean navigation intent.
#[path = "desktop_world_navigation.rs"]
mod spatial;
use super::{Document, Editor, Key, Keys};
use crate::{asset_project::Pager, Scene};
use std::{
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::{Duration, Instant},
};

type Stamp = (u64, u64);
struct Pending {
    target: usize,
    stamp: Stamp,
    task: JoinHandle<crate::Result<Scene>>,
}
pub(super) struct Navigation {
    pager: Arc<Mutex<Pager>>,
    spatial: Option<spatial::Spatial>,
    index: usize,
    count: usize,
    wanted: Option<(usize, Stamp)>,
    pending: Option<Pending>,
}
impl Navigation {
    pub(super) fn new(pager: Pager, index: usize) -> Self {
        let count = pager.len();
        let spatial = pager.spatial().cloned().map(spatial::Spatial::new);
        Self {
            pager: Arc::new(Mutex::new(pager)),
            spatial,
            index,
            count,
            wanted: None,
            pending: None,
        }
    }
    pub(super) fn tile_m(&self) -> Option<f32> {
        self.spatial.as_ref().map(spatial::Spatial::tile_m)
    }
    pub(super) fn label(&self) -> String {
        if let Some(s) = &self.spatial {
            return s.label();
        }
        format!(
            "Asset page {} / {} (PgUp/PgDn). Store unchanged.",
            self.index + 1,
            self.count
        )
    }
    pub(super) fn deadline(&self) -> Option<Instant> {
        (self.pending.is_some() || self.spatial.as_ref().is_some_and(spatial::Spatial::pending))
            .then(|| Instant::now() + Duration::from_millis(16))
    }
    pub(super) fn step(keys: Keys) -> Option<isize> {
        [(Key::PageUp, -1), (Key::PageDown, 1)]
            .into_iter()
            .find(|(k, _)| {
                let bit = 1u128 << *k as usize;
                keys.edges == bit && keys.held & !bit == 0
            })
            .map(|(_, d)| d)
    }
    /// (committed a new document, status text changed). A page request cannot
    /// discard a newer edit, a different selection or an outstanding modal.
    pub(super) fn tick(
        &mut self,
        editor: &mut Editor,
        eligible: bool,
        direction: Option<isize>,
        camera: crate::scene::Camera,
        aspect: f32,
    ) -> (bool, bool) {
        if let Some(s) = &mut self.spatial {
            return s.tick(&self.pager, editor, eligible, camera, aspect);
        }
        let stamp = editor.doc.authored_stamp();
        let mut chrome = false;
        if !eligible || editor.doc.dirty() || self.wanted.is_some_and(|(_, s)| s != stamp) {
            self.wanted = None;
        }
        if let Some(dir) = direction.filter(|_| eligible) {
            chrome = true;
            if editor.doc.dirty() {
                editor.status(
                    "Asset page has unsaved edits. Save a separate copy or undo before switching.",
                    true,
                );
            } else {
                let from = self.wanted.map_or(self.index, |(n, _)| n);
                let next = from.saturating_add_signed(dir).min(self.count - 1);
                self.wanted = (next != self.index).then_some((next, stamp));
                editor.status(
                    if next == self.index {
                        self.label()
                    } else {
                        format!("Loading asset page {} / {}…", next + 1, self.count)
                    },
                    false,
                );
            }
        }
        if self.pending.as_ref().is_some_and(|p| p.task.is_finished()) {
            let p = self.pending.take().expect("finished page read");
            let result = p
                .task
                .join()
                .map_err(|_| "asset reader stopped".to_string())
                .and_then(|r| r.map_err(|e| e.to_string()));
            if self.wanted == Some((p.target, p.stamp))
                && p.stamp == stamp
                && eligible
                && !editor.doc.dirty()
            {
                self.wanted = None;
                let prepared = result.and_then(|scene| {
                    scene
                        .require_no_authored_rig_pose()
                        .and_then(|_| scene.require_no_facial_form_for_desktop())
                        .map_err(|e| e.to_string())?;
                    let doc = Document::new(scene, None).map_err(|e| e.to_string())?;
                    self.pager
                        .lock()
                        .map_err(|_| "asset reader stopped".to_string())?
                        .check()
                        .map_err(|e| e.to_string())?;
                    Ok(doc)
                });
                match prepared {
                    Ok(doc) => {
                        let input = editor.state.static_add_input;
                        let provider = std::mem::take(&mut editor.state.provider);
                        *editor = Editor::new(doc);
                        editor.state.provider = provider;
                        editor.state.static_add_input = input;
                        self.index = p.target;
                        editor.status(self.label(), false);
                        return (true, true);
                    }
                    Err(e) => editor.status(format!("Kept current asset page: {e}"), true),
                }
                chrome = true;
            }
        }
        if let Some((target, stamp)) = self.wanted.filter(|_| self.pending.is_none()) {
            let pager = self.pager.clone();
            match std::thread::Builder::new()
                .name("rozz-asset-page".to_owned())
                .spawn(move || {
                    pager
                        .lock()
                        .map_err(|_| crate::error("asset_io", "--store", "asset reader stopped"))?
                        .select(target)
                }) {
                Ok(task) => {
                    self.pending = Some(Pending {
                        target,
                        stamp,
                        task,
                    })
                }
                Err(e) => {
                    self.wanted = None;
                    editor.status(format!("Kept current asset page: {e}"), true);
                    chrome = true;
                }
            }
        }
        (false, chrome)
    }
}
