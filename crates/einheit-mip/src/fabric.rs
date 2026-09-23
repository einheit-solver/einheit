//! **Level 1 of the racing fabric** — the state the racers of one process share.
//!
//! A racer ([`crate::driver`]) owns its subtree, its brancher and its counters; everything it
//! shares with the other racers of the same search lives here, and it touches this state only
//! through monotone, order-free operations:
//!
//! * **The incumbent.** Its key (minimization key space, see [`crate::driver`]) is an atomic a
//!   racer reads to refresh its cutoff; the verified point sits behind a lock that only an
//!   improvement takes. A candidate is verified on the original model *before* it is offered, and
//!   the key only ever decreases, so a racer pruning against a stale key prunes less, never more.
//! * **The node count**, which the node limit reads.
//! * **The level-2 endpoint.** A process is one participant on level 2: an improvement installed
//!   here is published there, and level 2's best point is verified and installed here. The racers
//!   never see level 2.
//! * **The event pump** to the search's observers and controllers.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use einheit_lp::Lp;

use crate::MipOptions;
use crate::incumbent::{self, Incumbent};
use crate::level2::SharedIncumbent;
use crate::pump::EventPump;

/// The level-1 state of one search.
pub(crate) struct Shared<'a> {
    lp: &'a Lp,
    opts: &'a MipOptions,
    /// `+1.0` for Minimize, `-1.0` for Maximize — `key(v) = dir * v`.
    dir: f64,
    pub(crate) start: Instant,
    /// The incumbent's key as `f64` bits; `+inf` until the first incumbent. Written only under
    /// the `incumbent` lock, so it only ever decreases.
    inc_key: AtomicU64,
    incumbent: Mutex<Option<Incumbent>>,
    /// Nodes solved by every racer (root and probe nodes included).
    nodes: AtomicU64,
    level2_imports: AtomicU64,
    level2_rejects: AtomicU64,
    /// The event pump to [`MipOptions::callbacks`]; `None` when there are none.
    pub(crate) pump: Option<EventPump>,
}

impl<'a> Shared<'a> {
    pub(crate) fn new(lp: &'a Lp, opts: &'a MipOptions, dir: f64) -> Self {
        Shared {
            lp,
            opts,
            dir,
            start: Instant::now(),
            inc_key: AtomicU64::new(f64::INFINITY.to_bits()),
            incumbent: Mutex::new(None),
            nodes: AtomicU64::new(0),
            level2_imports: AtomicU64::new(0),
            level2_rejects: AtomicU64::new(0),
            pump: EventPump::start(&opts.callbacks),
        }
    }

    /// `+1.0` for Minimize, `-1.0` for Maximize.
    pub(crate) fn dir(&self) -> f64 {
        self.dir
    }

    pub(crate) fn elapsed(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    /// Seconds left in the global budget; `None` = no limit. `Some(<=0)` = expired.
    pub(crate) fn remaining(&self) -> Option<f64> {
        self.opts.time_limit.map(|t| t - self.elapsed())
    }

    /// The incumbent's key; `+inf` while there is none.
    #[inline]
    pub(crate) fn incumbent_key(&self) -> f64 {
        f64::from_bits(self.inc_key.load(Ordering::Acquire))
    }

    /// The incumbent's objective (model sense), if there is one.
    pub(crate) fn incumbent_objective(&self) -> Option<f64> {
        let k = self.incumbent_key();
        k.is_finite().then_some(self.dir * k)
    }

    /// A copy of the incumbent, for the result.
    pub(crate) fn incumbent(&self) -> Option<Incumbent> {
        self.lock().clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Incumbent>> {
        self.incumbent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Install a VERIFIED point if it beats the incumbent; `true` when it did. `publish` sends it
    /// to level 2 (a point taken from level 2 is not sent back).
    pub(crate) fn offer(&self, inc: Incumbent, publish: bool) -> bool {
        let key = self.dir * inc.objective;
        let mut slot = self.lock();
        if key >= self.incumbent_key() {
            return false;
        }
        if publish && let Some(l2) = &self.opts.level2 {
            l2.publish(&SharedIncumbent {
                objective: inc.objective,
                x: inc.x.clone(),
            });
        }
        *slot = Some(inc);
        self.inc_key.store(key.to_bits(), Ordering::Release);
        true
    }

    /// Take level 2's best point if it beats the incumbent: verify it on the original model first
    /// and count it as imported or rejected. `true` when it was installed.
    pub(crate) fn pull_level2(&self) -> bool {
        let Some(l2) = &self.opts.level2 else {
            return false;
        };
        let Some(shared) = l2.best() else {
            return false;
        };
        if shared.x.len() != self.lp.num_cols()
            || self.dir * shared.objective >= self.incumbent_key()
        {
            return false;
        }
        match incumbent::verify(self.lp, &shared.x, self.opts.int_tol, self.opts.feas_tol) {
            Some(inc) => {
                let installed = self.offer(inc, false);
                if installed {
                    self.level2_imports.fetch_add(1, Ordering::Relaxed);
                }
                installed
            }
            None => {
                self.level2_rejects.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Count `n` solved nodes; returns the total after them.
    #[inline]
    pub(crate) fn add_nodes(&self, n: u64) -> u64 {
        self.nodes.fetch_add(n, Ordering::Relaxed) + n
    }

    pub(crate) fn nodes(&self) -> u64 {
        self.nodes.load(Ordering::Relaxed)
    }

    pub(crate) fn level2_counts(&self) -> (u64, u64) {
        (
            self.level2_imports.load(Ordering::Relaxed),
            self.level2_rejects.load(Ordering::Relaxed),
        )
    }

    /// Whether a controller asked to stop.
    #[inline]
    pub(crate) fn stop_requested(&self) -> bool {
        self.pump.as_ref().is_some_and(EventPump::stop_requested)
    }
}
