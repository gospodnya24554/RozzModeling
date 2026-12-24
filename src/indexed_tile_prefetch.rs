//! One optional I/O worker. Ownership of the sole staging Vec moves across each job.
use super::wire::{Entry, Receipt, Source};
use crate::{error, scene::SceneError, Result};
use serde::Serialize;
use std::{
    sync::mpsc::{self, Receiver, SyncSender},
    thread::{Builder, Scope, ScopedJoinHandle},
    time::Instant,
};

const WORKER_STACK_BYTES: usize = 256 * 1024;

fn fault(message: impl std::fmt::Display) -> SceneError {
    error("indexed_prefetch", "--prefetch", message)
}

fn nanos(epoch: Instant) -> u64 {
    u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

struct Job {
    tile: usize,
    entry: Entry,
    staging: Vec<u8>,
}

pub(super) struct Ready {
    pub(super) staging: Vec<u8>,
    pub(super) receipt: Receipt,
}

struct Reply {
    tile: usize,
    ready: Result<Ready>,
    read_validate_ns: [u64; 2],
}

struct Pending {
    from_visit: usize,
    tile: usize,
    cpu_ns: Option<[u64; 2]>,
}

#[derive(Serialize)]
pub(super) struct Transition {
    from_visit: usize,
    to_visit: usize,
    tile: usize,
    cpu_ns: [u64; 2],
    read_validate_ns: [u64; 2],
    overlap_ns: u64,
}

pub(super) struct Worker<'scope> {
    send: Option<SyncSender<Job>>,
    receive: Option<Receiver<Reply>>,
    thread: Option<ScopedJoinHandle<'scope, ()>>,
    pending: Option<Pending>,
    transitions: Vec<Transition>,
    epoch: Instant,
}

impl<'scope> Worker<'scope> {
    pub(super) fn spawn<'env>(
        scope: &'scope Scope<'scope, 'env>,
        mut source: Source<'env>,
    ) -> Result<Self> {
        let epoch = Instant::now();
        let (send, jobs) = mpsc::sync_channel::<Job>(1);
        let (replies, receive) = mpsc::sync_channel::<Reply>(1);
        let thread = Builder::new()
            .name("rozz-indexed-io".into())
            .stack_size(WORKER_STACK_BYTES)
            .spawn_scoped(scope, move || {
                for Job {
                    tile,
                    entry,
                    mut staging,
                } in jobs
                {
                    let first = nanos(epoch);
                    let read = entry.read_validated(&mut source, &mut staging[..entry.bytes]);
                    let last = nanos(epoch);
                    let receipt = std::mem::take(&mut source.receipt);
                    let ready = read.map(|()| Ready { staging, receipt });
                    if replies
                        .send(Reply {
                            tile,
                            ready,
                            read_validate_ns: [first, last],
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .map_err(fault)?;
        Ok(Self {
            send: Some(send),
            receive: Some(receive),
            thread: Some(thread),
            pending: None,
            transitions: Vec::new(),
            epoch,
        })
    }

    pub(super) fn dispatch(
        &mut self,
        from_visit: usize,
        tile: usize,
        entry: Entry,
        staging: Vec<u8>,
    ) -> Result<()> {
        if self.pending.is_some() || staging.len() < entry.bytes {
            return Err(fault("invalid pending I/O or staging extent"));
        }
        self.send
            .as_ref()
            .ok_or_else(|| fault("worker was closed"))?
            .send(Job {
                tile,
                entry,
                staging,
            })
            .map_err(|_| fault("worker stopped before dispatch"))?;
        self.pending = Some(Pending {
            from_visit,
            tile,
            cpu_ns: None,
        });
        Ok(())
    }

    pub(super) fn ticks(&self) -> u64 {
        nanos(self.epoch)
    }

    pub(super) fn finish_render(&mut self, [first, last]: [u64; 2]) -> Result<()> {
        let pending = self
            .pending
            .as_mut()
            .ok_or_else(|| fault("render has no pending worker job"))?;
        pending.cpu_ns = Some([first, last]);
        Ok(())
    }

    /// Called only for a missing tile at the normal cache insertion point.
    pub(super) fn on_miss(&mut self, tile: usize) -> Result<Option<Ready>> {
        let Some(pending) = self.pending.take() else {
            return Ok(None);
        };
        if pending.tile != tile {
            return Err(fault("next real miss does not match the selected job"));
        }
        let reply = self
            .receive
            .as_ref()
            .ok_or_else(|| fault("worker was closed"))?
            .recv()
            .map_err(|_| fault("worker stopped before completing its read"))?;
        if reply.tile != tile {
            return Err(fault("completion does not match the requested tile"));
        }
        // Return a speculative error only at the precise matching demand.
        let ready = reply.ready?;
        let cpu_ns = pending
            .cpu_ns
            .ok_or_else(|| fault("matching render interval is missing"))?;
        let read_validate_ns = reply.read_validate_ns;
        let overlap_ns = cpu_ns[1]
            .min(read_validate_ns[1])
            .saturating_sub(cpu_ns[0].max(read_validate_ns[0]));
        self.transitions.push(Transition {
            from_visit: pending.from_visit,
            to_visit: pending.from_visit + 1,
            tile,
            cpu_ns,
            read_validate_ns,
            overlap_ns,
        });
        Ok(Some(ready))
    }

    fn stop(&mut self) -> Result<()> {
        // Drop both endpoints before join: a pending/failed read cannot keep
        // a sender blocked on delivery or hold the staging allocation.
        drop(self.send.take());
        drop(self.receive.take());
        if self
            .thread
            .take()
            .is_some_and(|worker| worker.join().is_err())
        {
            return Err(fault("worker panicked"));
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<Vec<Transition>> {
        if self.pending.is_some() {
            return Err(fault("an unmatched job remained before final publication"));
        }
        self.stop()?;
        Ok(std::mem::take(&mut self.transitions))
    }
}

impl Drop for Worker<'_> {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
