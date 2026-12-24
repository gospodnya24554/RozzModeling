//! Explicit painting from one armed local PNG, with a window-only commit.
use super::{
    editor::{Editor, Effects},
    model::{
        BaseColorAttachLease, BaseColorAttachWork, BaseColorReloadLease, BaseColorReloadWork,
        BaseColorStamp, PreparedBaseColorAttach, PreparedBaseColorReload,
    },
    ui::{Layout, Rect},
    Keys,
};
use crate::{
    error,
    stock_top_texture_command::{
        read_base_color_reload_png, BaseColorReloadConfig, BaseColorReloadWitness,
        BASE_COLOR_RELOAD_PNG_FLAG,
    },
    Result, SceneError,
};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
        Arc,
    },
    thread,
};

// A revision number alone can repeat through Undo. Only a completed raster
// of the current permanent preview can be paired with painted owner chrome.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct BaseColorRaster(BaseColorStamp);

impl BaseColorRaster {
    pub(super) fn new(editor: &Editor) -> Option<Self> {
        editor.doc.base_color_stamp().map(Self)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct BaseColorFrame {
    raster: BaseColorRaster,
    selected: usize,
    selection_epoch: u64,
    native: (usize, usize),
    canvas: (u32, u32),
    viewport: Rect,
}

impl BaseColorFrame {
    pub(super) fn stamp(self) -> BaseColorStamp {
        self.raster.0
    }

    pub(super) fn current(self, editor: &Editor) -> bool {
        self.selected == editor.state.selected
            && self.selection_epoch == editor.state.selection_epoch
            && editor.state.static_add_input
            && editor.state.preview_enabled()
            && editor.doc.base_color_stamp() == Some(self.raster.0)
    }

    pub(super) fn new(
        editor: &Editor,
        layout: &Layout,
        native: (usize, usize),
        canvas: (u32, u32),
        raster: Option<BaseColorRaster>,
    ) -> Option<Self> {
        let raster = raster?;
        if editor.doc.base_color_stamp() != Some(raster.0)
            || !layout.shows_base_color_owner(&editor.state, native)
            || native != (canvas.0 as usize, canvas.1 as usize)
        {
            return None;
        }
        Some(Self {
            raster,
            selected: editor.state.selected,
            selection_epoch: editor.state.selection_epoch,
            native,
            canvas,
            viewport: layout.viewport,
        })
    }
}

enum Lease {
    Reload(BaseColorReloadLease),
    Attach(BaseColorAttachLease),
}

enum Work {
    Reload(BaseColorReloadWork),
    Attach(BaseColorAttachWork),
}

enum Painted {
    Reload(PreparedBaseColorReload),
    Attach(PreparedBaseColorAttach),
}

impl Work {
    fn decode(self, image: crate::texture::Image) -> Result<Painted> {
        match self {
            Self::Reload(work) => work.decode(image).map(Painted::Reload),
            Self::Attach(work) => work.decode(image).map(Painted::Attach),
        }
    }
}

struct Ready {
    paint: Painted,
    witness: Option<BaseColorReloadWitness>,
}

type Terminal = Option<Result<Ready>>;
#[cfg(test)]
type Reader = dyn Fn(&str) -> Result<crate::texture::Image> + Send + Sync;
#[cfg(test)]
type MapObserver = dyn Fn(&str) + Send + Sync;

struct InFlight {
    cancel: Arc<AtomicBool>,
    done: Receiver<Terminal>,
}

struct Job {
    lease: Lease,
    selection_epoch: u64,
    ready: Terminal,
}

pub(super) struct BaseColorReload {
    config: BaseColorReloadConfig,
    attach: bool,
    shown: Option<BaseColorFrame>,
    input: Option<BaseColorFrame>,
    worker: Option<InFlight>,
    job: Option<Job>,
    #[cfg(test)]
    reader: Arc<Reader>,
    #[cfg(test)]
    mapped_before_read: Option<Arc<MapObserver>>,
    #[cfg(test)]
    fixed_before_read: Option<Arc<MapObserver>>,
}

impl BaseColorReload {
    pub(super) fn new(config: BaseColorReloadConfig) -> Self {
        Self::configured(config, false)
    }

    pub(super) fn configured(config: BaseColorReloadConfig, attach: bool) -> Self {
        Self {
            config,
            attach,
            shown: None,
            input: None,
            worker: None,
            job: None,
            #[cfg(test)]
            reader: Arc::new(read_base_color_reload_png),
            #[cfg(test)]
            mapped_before_read: None,
            #[cfg(test)]
            fixed_before_read: None,
        }
    }

    #[cfg(all(
        test,
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    pub(super) fn with_reader(
        path: &str,
        reader: impl Fn(&str) -> Result<crate::texture::Image> + Send + Sync + 'static,
    ) -> Self {
        let mut this = Self::new(BaseColorReloadConfig::Single(path.into()));
        this.reader = Arc::new(reader);
        this
    }

    #[cfg(all(
        test,
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    pub(super) fn observe_mapped_reads(&mut self, hook: impl Fn(&str) + Send + Sync + 'static) {
        self.mapped_before_read = Some(Arc::new(hook));
    }

    #[cfg(all(
        test,
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    pub(super) fn observe_fixed_reads(&mut self, hook: impl Fn(&str) + Send + Sync + 'static) {
        self.fixed_before_read = Some(Arc::new(hook));
    }

    pub(super) fn submitted(&mut self, frame: Option<BaseColorFrame>) {
        // A callback may predate this submission. Both successful submits
        // must agree on the authored world, owner and visible chrome.
        self.input = frame.filter(|f| Some(*f) == self.shown);
        self.shown = frame;
    }

    pub(super) fn request(
        &mut self,
        editor: &mut Editor,
        current: Option<BaseColorFrame>,
        keys: Keys,
        clean_native: bool,
        effects: &mut Effects,
    ) {
        if !clean_native || !keys.standalone_reload_key() || self.job.is_some() {
            return;
        }
        let Some(frame) = current.filter(|f| Some(*f) == self.input && f.current(editor)) else {
            return;
        };
        self.poll_worker(); // Retire a cancelled completion without joining.
        if self.worker.is_some() {
            return; // No queuing behind an active or cancelled read.
        }
        let owner = editor
            .doc
            .scene
            .objects
            .get(frame.selected)
            .map(|o| o.id.as_str());
        let grant = match self.config.grant(owner) {
            Ok(grant) => grant,
            Err(why) => return failed(editor, effects, why, self.attach),
        };
        let attach = self.attach;
        let begin = if attach {
            editor
                .doc
                .begin_base_color_attach(frame.selected)
                .map(|(lease, work)| (Lease::Attach(lease), Work::Attach(work)))
        } else {
            editor
                .doc
                .begin_base_color_reload(frame.selected)
                .map(|(lease, work)| (Lease::Reload(lease), Work::Reload(work)))
        };
        let (lease, work) = match begin {
            Ok(value) => value,
            Err(why) => return failed(editor, effects, why, attach),
        };
        let (send, done) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&cancel);
        #[cfg(test)]
        let read = Arc::clone(&self.reader);
        #[cfg(test)]
        let before_read = self.mapped_before_read.clone();
        #[cfg(test)]
        let before_fixed = self.fixed_before_read.clone();
        match thread::Builder::new()
            .name("rozz-base-color".into())
            .spawn(move || {
                let mut result = None;
                if !stopped.load(Ordering::Acquire) {
                    #[cfg(test)]
                    if let Some((hook, relative)) = before_read.as_ref().zip(grant.relative_name())
                    {
                        hook(relative);
                    }
                    #[cfg(test)]
                    if let Some((hook, path)) = before_fixed.as_ref().zip(grant.fixed_name()) {
                        hook(path);
                    }
                    if !stopped.load(Ordering::Acquire) {
                        #[cfg(test)]
                        let single = &*read;
                        #[cfg(not(test))]
                        let single = read_base_color_reload_png;
                        let source = if attach {
                            grant
                                .read_for_attach()
                                .map(|(image, witness)| (image, Some(witness)))
                        } else {
                            grant.read(single)
                        };
                        result = match source {
                            Ok((image, witness)) if !stopped.load(Ordering::Acquire) => {
                                let decoded = work.decode(image);
                                let checked = witness
                                    .as_ref()
                                    .map_or(Ok(()), BaseColorReloadWitness::check);
                                Some(checked.and(decoded).map(|paint| Ready { paint, witness }))
                            }
                            Err(why) => Some(Err(why)),
                            Ok(_) => None,
                        };
                    }
                }
                // There is no second job while this terminal is outstanding.
                let _ = send.send(if stopped.load(Ordering::Acquire) {
                    None
                } else {
                    result
                });
            }) {
            Ok(detached) => drop(detached),
            Err(why) => return failed(editor, effects, why, attach),
        }
        self.worker = Some(InFlight { cancel, done });
        self.job = Some(Job {
            lease,
            selection_epoch: frame.selection_epoch,
            ready: None,
        });
        editor.status(
            if attach {
                "Attaching a base-color PNG. The current surface stays visible."
            } else {
                "Loading base-color PNG. The current paint stays visible."
            },
            false,
        );
        effects.chrome = true;
    }

    pub(super) fn cancel(&mut self, editor: &mut Editor, effects: &mut Effects) -> bool {
        if self.job.take().is_none() {
            return false;
        }
        if let Some(worker) = &self.worker {
            worker.cancel.store(true, Ordering::Release);
        }
        if !effects.chrome {
            editor.status(
                if self.attach {
                    "Base-color PNG attachment cancelled."
                } else {
                    "Base-color PNG reload cancelled."
                },
                false,
            );
            effects.chrome = true;
        }
        true
    }

    pub(super) fn needs_pump(&self, can_present: bool) -> bool {
        self.job.as_ref().is_some_and(|job| {
            job.ready
                .as_ref()
                .is_none_or(|ready| ready.is_err() || can_present)
        })
    }

    pub(super) fn awaiting_context(&self) -> bool {
        self.job.is_some()
    }

    fn accept(&mut self, terminal: std::result::Result<Terminal, TryRecvError>) {
        let result = match terminal {
            Err(TryRecvError::Empty) => return,
            Ok(result) => result,
            Err(TryRecvError::Disconnected) => Some(Err(unavailable())),
        };
        self.worker = None;
        if let Some(job) = &mut self.job {
            job.ready = Some(result.unwrap_or_else(|| Err(unavailable())));
        }
    }

    fn poll_worker(&mut self) {
        if let Some(worker) = &self.worker {
            let terminal = worker.done.try_recv();
            self.accept(terminal);
        }
    }

    #[cfg(all(
        test,
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64"
    ))]
    pub(super) fn wait_ready_for_test(&mut self, timeout: std::time::Duration) -> bool {
        if let Some(worker) = &self.worker {
            let terminal = worker.done.recv_timeout(timeout).map_err(|why| match why {
                mpsc::RecvTimeoutError::Timeout => TryRecvError::Empty,
                mpsc::RecvTimeoutError::Disconnected => TryRecvError::Disconnected,
            });
            self.accept(terminal);
        }
        self.job.as_ref().is_some_and(|j| j.ready.is_some())
    }

    pub(super) fn advance(
        &mut self,
        editor: &mut Editor,
        current: Option<BaseColorFrame>,
        effects: &mut Effects,
    ) {
        let Some(job) = &self.job else {
            return;
        };
        let selected = editor.state.selected;
        let current_owner = match &job.lease {
            Lease::Reload(lease) => editor.doc.base_color_reload_current(selected, lease),
            Lease::Attach(lease) => editor.doc.base_color_attach_current(selected, lease),
        };
        if !editor.state.preview_enabled()
            || editor.state.selection_epoch != job.selection_epoch
            || !current_owner
        {
            self.cancel(editor, effects);
            return;
        }
        self.poll_worker();
        let Some(ready) = self.job.as_ref().and_then(|job| job.ready.as_ref()) else {
            return;
        };
        if effects.chrome
            || effects.world
            || effects.paint
            || effects.capture
            || (ready.is_ok() && current.filter(|f| Some(*f) == self.input).is_none())
        {
            return;
        }
        let job = self.job.take().expect("ready base-color job");
        match job.ready.expect("base-color terminal result") {
            Ok(Ready { paint, witness }) => {
                let applied = match (job.lease, paint) {
                    (Lease::Reload(lease), Painted::Reload(ready)) => {
                        if let Some(why) = witness.as_ref().and_then(|proof| proof.check().err()) {
                            return failed(editor, effects, why, self.attach);
                        }
                        editor.doc.finish_base_color_reload(selected, lease, ready)
                    }
                    (Lease::Attach(lease), Painted::Attach(ready)) => {
                        let Some(proof) = witness else {
                            return failed(editor, effects, unavailable(), self.attach);
                        };
                        editor
                            .doc
                            .finish_base_color_attach_guarded(selected, lease, ready, || {
                                proof.check()
                            })
                    }
                    _ => Err(unavailable().into()),
                };
                match applied {
                    Ok(true) => {
                        effects.paint = true;
                        effects.chrome = true;
                        editor.status(
                            if self.attach {
                                "Base-color PNG attached. Save to keep the edit."
                            } else {
                                "Base-color PNG reloaded. Save to keep the edit."
                            },
                            false,
                        );
                    }
                    Ok(false) => {
                        editor.status("Base-color PNG unchanged.", false);
                        effects.chrome = true;
                    }
                    Err(why) => failed(editor, effects, why, self.attach),
                }
            }
            Err(why) => failed(editor, effects, why, self.attach),
        }
    }
}

impl Drop for BaseColorReload {
    fn drop(&mut self) {
        if let Some(worker) = &self.worker {
            worker.cancel.store(true, Ordering::Release);
        }
    }
}

fn unavailable() -> SceneError {
    error(
        "base_color_reload_loader",
        BASE_COLOR_RELOAD_PNG_FLAG,
        "base-color PNG worker stopped",
    )
}

fn failed(editor: &mut Editor, effects: &mut Effects, why: impl std::fmt::Display, attach: bool) {
    let action = if attach { "attached" } else { "reloaded" };
    editor.status(format!("Base-color PNG not {action}: {why}"), true);
    effects.chrome = true;
}
