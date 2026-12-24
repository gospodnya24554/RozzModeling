//! One explicit stock-top PNG request at a time. Only the original checked
//! path snapshot and a sealed budget reservation enter this loader; no
//! document, renderer, history or clock can be mutated by the worker.
use super::model::{PreparedStockTopReload, StockTopReloadWork};
use crate::{
    scene::StockTopTexture,
    stock_top_texture_command::{read_reload_png, RELOAD_PNG_FLAG},
    Result, SceneError,
};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError},
        Arc,
    },
    thread,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct LoadToken(u64);

pub(super) struct LoadEvent {
    pub(super) token: LoadToken,
    pub(super) result: Result<PreparedStockTopReload>,
}

struct Job {
    token: LoadToken,
    work: StockTopReloadWork,
    cancelled: Arc<AtomicBool>,
}

struct Terminal {
    token: LoadToken,
    result: Option<Result<PreparedStockTopReload>>,
}

struct Active {
    token: LoadToken,
    cancelled: Arc<AtomicBool>,
}

struct Worker {
    start: SyncSender<Job>,
    done: Receiver<Terminal>,
}

#[cfg(test)]
type TestReader = dyn Fn(&str) -> Result<StockTopTexture> + Send + Sync;

pub(super) struct StockTopLoader {
    path: String,
    worker: Option<Worker>,
    active: Option<Active>,
    issued: u64,
    #[cfg(test)]
    reader: Arc<TestReader>,
}

fn unavailable(why: impl std::fmt::Display) -> SceneError {
    crate::error("stock_top_reload_loader", RELOAD_PNG_FLAG, why)
}

impl Worker {
    fn spawn(
        path: String,
        read: impl Fn(&str) -> Result<StockTopTexture> + Send + 'static,
    ) -> Result<Self> {
        let (start, requests) = mpsc::sync_channel::<Job>(1);
        let (terminal, done) = mpsc::sync_channel(1);
        // Disconnected endpoints stop the worker. Never join it on the
        // editor thread, even if a regular-file snapshot is still running.
        drop(
            thread::Builder::new()
                .name("rozz-stock-top".into())
                .spawn(move || {
                    while let Ok(job) = requests.recv() {
                        let Job {
                            token,
                            work,
                            cancelled,
                        } = job;
                        let result = if cancelled.load(Ordering::Acquire) {
                            None
                        } else {
                            // Take exactly one guarded snapshot. Metadata
                            // preflight precedes the reservation check and
                            // strict decode of the same encoded allocation.
                            match read(&path) {
                                Ok(candidate) if !cancelled.load(Ordering::Acquire) => {
                                    Some(work.decode(candidate))
                                }
                                Err(e) => Some(Err(e)),
                                Ok(_) => None,
                            }
                        };
                        let result = if cancelled.load(Ordering::Acquire) {
                            None
                        } else {
                            result
                        };
                        if terminal.send(Terminal { token, result }).is_err() {
                            break;
                        }
                    }
                })
                .map_err(unavailable)?,
        );
        Ok(Self { start, done })
    }
}

impl StockTopLoader {
    /// Does not launch a worker or read the configured path.
    pub(super) fn new(fixed_path: &str) -> Self {
        Self {
            path: fixed_path.into(),
            worker: None,
            active: None,
            issued: 0,
            #[cfg(test)]
            reader: Arc::new(read_reload_png),
        }
    }

    #[cfg(test)]
    pub(super) fn with_reader(
        fixed_path: &str,
        read: impl Fn(&str) -> Result<StockTopTexture> + Send + Sync + 'static,
    ) -> Self {
        let mut loader = Self::new(fixed_path);
        loader.reader = Arc::new(read);
        loader
    }

    /// Busy means the caller must discard this F8. There is no queued redo
    /// and a cancelled job still owns its slot until its terminal is drained.
    pub(super) fn start(&mut self, work: StockTopReloadWork) -> Result<Option<LoadToken>> {
        if self.is_busy() {
            return Ok(None);
        }
        let issued = self
            .issued
            .checked_add(1)
            .ok_or_else(|| unavailable("stock-top reload token limit reached"))?;
        if self.worker.is_none() {
            #[cfg(test)]
            let worker = {
                let read = Arc::clone(&self.reader);
                Worker::spawn(self.path.clone(), move |path| read(path))?
            };
            #[cfg(not(test))]
            let worker = Worker::spawn(self.path.clone(), read_reload_png)?;
            self.worker = Some(worker);
        }
        let token = LoadToken(issued);
        let cancelled = Arc::new(AtomicBool::new(false));
        let job = Job {
            token,
            work,
            cancelled: Arc::clone(&cancelled),
        };
        let worker = self.worker.as_ref().expect("worker just ensured");
        match worker.start.try_send(job) {
            Ok(()) => {
                self.issued = issued;
                self.active = Some(Active { token, cancelled });
                Ok(Some(token))
            }
            Err(TrySendError::Full(_)) => Err(unavailable("stock-top reload queue is occupied")),
            Err(TrySendError::Disconnected(_)) => {
                self.worker = None;
                Err(unavailable("stock-top reload worker stopped"))
            }
        }
    }

    pub(super) fn is_busy(&self) -> bool {
        self.active.is_some()
    }

    /// Suppress delivery. An in-progress bounded read or inflate does not
    /// block cancellation and may finish privately. Do not start a second
    /// worker while that request is still draining.
    pub(super) fn cancel(&mut self, token: LoadToken) -> bool {
        self.active.as_ref().is_some_and(|active| {
            active.token == token && !active.cancelled.swap(true, Ordering::AcqRel)
        })
    }

    /// None means no visible result; a cancelled completion can return None
    /// while taking the worker out of the busy state.
    pub(super) fn poll(&mut self) -> Option<LoadEvent> {
        self.active.as_ref()?;
        let terminal = self.worker.as_ref()?.done.try_recv();
        self.accept(terminal)
    }

    #[cfg(test)]
    pub(super) fn wait_event(&mut self, timeout: std::time::Duration) -> Option<LoadEvent> {
        use mpsc::RecvTimeoutError;
        self.active.as_ref()?;
        let terminal = self
            .worker
            .as_ref()?
            .done
            .recv_timeout(timeout)
            .map_err(|why| match why {
                RecvTimeoutError::Timeout => TryRecvError::Empty,
                RecvTimeoutError::Disconnected => TryRecvError::Disconnected,
            });
        self.accept(terminal)
    }

    fn accept(
        &mut self,
        terminal: std::result::Result<Terminal, TryRecvError>,
    ) -> Option<LoadEvent> {
        let token = self.active.as_ref()?.token;
        let result = match terminal {
            Ok(done) if done.token == token => done.result,
            Ok(_) => {
                self.worker = None;
                Some(Err(unavailable("stock-top reload worker token changed")))
            }
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => {
                self.worker = None;
                Some(Err(unavailable("stock-top reload worker stopped")))
            }
        };
        let active = self.active.take().expect("active token already checked");
        if active.cancelled.load(Ordering::Acquire) {
            return None;
        }
        result.map(|result| LoadEvent { token, result })
    }
}

impl Drop for StockTopLoader {
    fn drop(&mut self) {
        if let Some(active) = &self.active {
            active.cancelled.store(true, Ordering::Release);
        }
        // The channel fields close after Drop; the worker exits on its own.
    }
}
