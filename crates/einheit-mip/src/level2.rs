//! **The level-2 boundary** — what a search exchanges with searches on other machines.
//!
//! The racing fabric shares state at three levels: level 0 inside one racer, level 1 among the
//! racers of one process, level 2 across machines. This module is the level-2 boundary as the
//! search sees it: a [`Level2`] implementation is called at the search's snapshot cadence, never
//! per node, and never by the racer's hot path beyond that.
//!
//! What crosses today is the **incumbent**, in both directions. Every search on the boundary
//! solves the same model, so a verified incumbent from any of them is feasible for all; an
//! incoming point is re-verified against the original model before it may tighten the local
//! cutoff (the fabric's validity gate), and a point that fails is counted and dropped. The merge
//! is monotone — only a better point is installed — so order and duplication do not matter.
//! Work distribution across machines (donated subtrees) needs the level-1 fabric first and is not
//! part of this boundary yet.
//!
//! [`Loopback`] is an in-process implementation: several searches in one process, each with its
//! own endpoint of one hub. It stands in for a network transport in tests.

use std::sync::{Arc, Mutex};

/// A verified integer-feasible point in model sense, as it crosses the boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct SharedIncumbent {
    /// The objective, model sense.
    pub objective: f64,
    /// The point.
    pub x: Vec<f64>,
}

/// One search's endpoint on the level-2 boundary.
pub trait Level2: Send + Sync {
    /// Offer this search's new incumbent to the other searches. Called once per improvement,
    /// with a point already verified on the original model. Must not block on the network.
    fn publish(&self, incumbent: &SharedIncumbent);

    /// The best incumbent the other searches have offered, if any. Called at the snapshot cadence;
    /// the search installs it only if it is better than its own and passes verification.
    fn best(&self) -> Option<SharedIncumbent>;
}

/// An in-process hub: every endpoint publishes into it and reads the best point from it.
#[derive(Debug, Default, Clone)]
pub struct Loopback {
    best: Arc<Mutex<Option<SharedIncumbent>>>,
    minimize: bool,
}

impl Loopback {
    /// A hub for a model with the given sense (`true` for minimize), which decides "better".
    #[must_use]
    pub fn new(minimize: bool) -> Self {
        Self {
            best: Arc::new(Mutex::new(None)),
            minimize,
        }
    }

    /// Another endpoint of the same hub, for another search.
    #[must_use]
    pub fn endpoint(&self) -> Self {
        self.clone()
    }

    fn better(&self, a: f64, b: f64) -> bool {
        if self.minimize { a < b } else { a > b }
    }
}

impl Level2 for Loopback {
    fn publish(&self, incumbent: &SharedIncumbent) {
        let mut best = self
            .best
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let replace = match best.as_ref() {
            None => true,
            Some(b) => self.better(incumbent.objective, b.objective),
        };
        if replace {
            *best = Some(incumbent.clone());
        }
    }

    fn best(&self) -> Option<SharedIncumbent> {
        self.best
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}
