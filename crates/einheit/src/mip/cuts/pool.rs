//! The global cut pool (ADR 0056 (the node LP view is (original model + global cut pool by reference))): accepted **globally
//! valid** cuts, append-only while the root cut loop runs, **frozen** when it concludes. Nodes —
//! and racers, when the fabric lights up — read it by shared reference; a frozen pool is immutable
//! and needs zero synchronization. Local (subtree-scoped) cuts never enter here; they ride the
//! node delta (Branch-and-bound search — how Einheit walks the branch-and-bound tree on the racing fabric.).
//!
//! v1 deactivation (an aged-out cut) relaxes the row to free at the LP layer rather than deleting
//! it — the pool itself never renumbers, so warm bases over (original + pool) stay valid.

use super::mir::Cut;

/// The pool. `freeze()` is one-way — the type states ADR 0056 (the node LP view is (original model + global cut pool by reference))'s lifecycle in the API.
#[derive(Debug, Default)]
pub struct CutPool {
    cuts: Vec<Cut>,
    frozen: bool,
}

impl CutPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append an accepted cut. Panics (debug) if the pool is frozen — adding a global cut after
    /// the tree started would hand racers different relaxations mid-race.
    pub fn push(&mut self, cut: Cut) {
        debug_assert!(
            !self.frozen,
            "cut pushed into a frozen pool (ADR 0056 (the node LP view is (original model + global cut pool by reference)))"
        );
        self.cuts.push(cut);
    }

    /// Conclude the root loop: the pool becomes immutable.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.cuts.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
    }

    #[must_use]
    pub fn cuts(&self) -> &[Cut] {
        &self.cuts
    }

    /// Every pooled cut holds at `x` within `tol` — the incumbent-respects-pool assertion (a
    /// violated global cut at a *verified* incumbent names a bad cut; the check is cheap and the
    /// tests keep it always-on).
    #[must_use]
    pub fn respected_by(&self, x: &[f64], tol: f64) -> bool {
        self.cuts.iter().all(|c| c.violation(x) <= tol)
    }
}
