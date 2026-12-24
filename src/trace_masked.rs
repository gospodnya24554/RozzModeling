//! Binary MASK visibility and exact per-frame BVH work accounting.
use super::{TraceError, TraceOptions};
use crate::scene::{Geometry, Scene};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Condvar, Mutex, MutexGuard,
};

const MAX_MESHES: usize = 128;
const MAX_VERTICES: usize = 65_536;
const MAX_TRIANGLES: usize = 65_536;
const MAX_PIXELS: u64 = 1920 * 1080;
const MAX_SPP: u32 = 64;
const MAX_PRIMARY: u64 = 16_777_216;
pub(super) const MAX_VISITS: u64 = 64_000_000;
const BLOCK: u64 = 256;

pub(super) fn check_counts(
    meshes: usize,
    vertices: usize,
    triangles: usize,
) -> Result<(), TraceError> {
    if meshes > MAX_MESHES || vertices > MAX_VERTICES || triangles > MAX_TRIANGLES {
        Err(TraceError::MaskGeometry)
    } else {
        Ok(())
    }
}

pub(super) fn check_settings(o: &TraceOptions) -> Result<(), TraceError> {
    if o.adaptive_error.is_some() || o.lens_radius != 0. || o.focus_distance.is_some() {
        return Err(TraceError::MaskScope);
    }
    let size = u64::from(o.width) * u64::from(o.height);
    if !(1..=super::MAX_SIDE).contains(&o.width)
        || !(1..=super::MAX_SIDE).contains(&o.height)
        || size > MAX_PIXELS
        || !(1..=MAX_SPP).contains(&o.samples)
        || size * u64::from(o.samples) > MAX_PRIMARY
    {
        return Err(TraceError::MaskFrame);
    }
    Ok(())
}

/// The existing native/GLB parser already bounds descriptor decoding.
/// Check the smaller authored-mesh profile before generating a second
/// mesh copy, building an accelerator, or reserving a frame.
pub(crate) fn preflight(
    scene: &Scene,
    o: &TraceOptions,
    pose_or_optics: bool,
) -> Result<(), TraceError> {
    if !scene.objects.iter().any(|x| {
        x.base_color_texture
            .is_some_and(|p| p.alpha_cutoff.is_some())
    }) {
        return Ok(());
    }
    if pose_or_optics {
        return Err(TraceError::MaskScope);
    }
    check_settings(o)?;
    let mut vertices = 0;
    let mut faces = 0;
    for object in &scene.objects {
        let (positions, indices) = match &object.geometry {
            Geometry::Mesh {
                positions, indices, ..
            }
            | Geometry::MeshPacked {
                positions, indices, ..
            }
            | Geometry::MeshCompact {
                positions, indices, ..
            }
            | Geometry::MeshCompactUv {
                positions, indices, ..
            } => (positions, indices),
            _ if object
                .base_color_texture
                .is_some_and(|p| p.alpha_cutoff.is_some()) =>
            {
                return Err(TraceError::MaskScope);
            }
            _ => continue, // Scalar companions are bounded after tessellation.
        };
        vertices += positions.len();
        faces += indices.len() / 3;
        check_counts(scene.objects.len(), vertices, faces)?;
    }
    Ok(())
}

struct State {
    available: u64,
    loans: u8,
}

/// Reserve bounded batches, then debit one token *before* each BVH
/// operation. The renderer never retries work on a miss or consumes a
/// partially checked path. A worker waiting for credit cannot own a loan.
pub(super) struct WorkBudget {
    limit: u64,
    state: Mutex<State>,
    returned: Condvar,
    stopped: AtomicBool,
}

impl WorkBudget {
    pub(super) fn new(limit: u64) -> Self {
        Self {
            limit,
            state: Mutex::new(State {
                available: limit,
                loans: 0,
            }),
            returned: Condvar::new(),
            stopped: AtomicBool::new(false),
        }
    }

    pub(super) fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn stop(&self) {
        // Called while holding the same mutex used by the condition
        // variable; no missable transition between the check and wait.
        self.stopped.store(true, Ordering::Release);
        self.returned.notify_all();
    }

    pub(super) fn loan(&self) -> Loan<'_> {
        Loan {
            work: self,
            left: 0,
            active: false,
        }
    }

    pub(super) fn visits(&self) -> u64 {
        let s = self.lock();
        debug_assert_eq!(s.loans, 0, "render threads must release all leases");
        self.limit - s.available
    }
}

pub(super) struct Loan<'a> {
    work: &'a WorkBudget,
    left: u64,
    active: bool,
}
impl Loan<'_> {
    #[inline]
    pub(super) fn charge(&mut self) -> Result<(), TraceError> {
        if self.left == 0 {
            self.refill()?;
        }
        self.left -= 1;
        Ok(())
    }

    #[cold]
    fn refill(&mut self) -> Result<(), TraceError> {
        self.release(false);
        let work = self.work;
        let mut s = work.lock();
        loop {
            if work.stopped() {
                return Err(TraceError::MaskWork);
            }
            if s.available > 0 {
                self.left = s.available.min(BLOCK);
                s.available -= self.left;
                s.loans += 1;
                self.active = true;
                return Ok(());
            }
            if s.loans == 0 {
                // All credit is truly consumed, not only reserved by a
                // busy peer. Exact-cap success needs no extra refill.
                work.stop();
                return Err(TraceError::MaskWork);
            }
            // Every blocked thread has returned its prior loan. An active
            // holder processes paid work without waiting on the credit bank.
            s = work.returned.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn release(&mut self, panicking: bool) {
        if !self.active && !panicking {
            return;
        }
        let mut s = self.work.lock();
        if self.active {
            s.available += self.left;
            s.loans -= 1;
            self.active = false;
            self.left = 0;
        }
        if panicking {
            self.work.stop();
        } else if s.available > 0 || s.loans == 0 {
            self.work.returned.notify_all();
        }
    }
}

impl Drop for Loan<'_> {
    fn drop(&mut self) {
        self.release(std::thread::panicking());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn exact_cap_succeeds_then_next_visit_refuses() {
        for limit in [1, BLOCK - 1, BLOCK, BLOCK + 3] {
            let budget = WorkBudget::new(limit);
            let mut lease = budget.loan();
            for _ in 0..limit {
                lease.charge().unwrap();
            }
            assert!(!budget.stopped());
            drop(lease);
            assert_eq!(budget.visits(), limit);
            assert_eq!(budget.loan().charge(), Err(TraceError::MaskWork));
            assert!(budget.stopped());
            assert_eq!(budget.visits(), limit);
        }
    }

    #[test]
    fn no_false_refusal_when_a_peer_returns_unused_credits() {
        let budget = WorkBudget::new(3);
        let barrier = Barrier::new(2);
        let mut first = budget.loan();
        first.charge().unwrap();
        std::thread::scope(|s| {
            let peer = s.spawn(|| {
                let mut own = budget.loan();
                barrier.wait();
                own.charge().unwrap();
                own.charge().unwrap();
            });
            barrier.wait();
            drop(first);
            peer.join().unwrap();
        });
        assert_eq!(budget.visits(), 3);
        assert!(!budget.stopped());
    }

    #[test]
    fn one_and_six_workers_have_the_same_exact_boundary() {
        for n in [1, 6] {
            let budget = WorkBudget::new(513);
            let worked = std::sync::atomic::AtomicU64::new(0);
            std::thread::scope(|s| {
                for _ in 0..n {
                    s.spawn(|| {
                        let mut lease = budget.loan();
                        while lease.charge().is_ok() {
                            worked.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            assert_eq!(worked.into_inner(), 513);
            assert_eq!(budget.visits(), 513);
            assert!(budget.stopped());
        }
    }

    #[test]
    fn unwind_returns_the_unspent_lease_and_wakes_the_bank() {
        let budget = WorkBudget::new(5);
        let panicked = std::panic::catch_unwind(|| {
            let mut lease = budget.loan();
            lease.charge().unwrap();
            panic!("injected render worker failure");
        });
        assert!(panicked.is_err());
        assert!(budget.stopped());
        assert_eq!(budget.visits(), 1);
        assert_eq!(budget.loan().charge(), Err(TraceError::MaskWork));
    }
}
