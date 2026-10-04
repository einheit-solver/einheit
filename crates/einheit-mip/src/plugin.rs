//! **MIP extension points** for the plugin registry: branching rules and primal heuristics a
//! plugin supplies by name.
//!
//! Both are item kinds of [`einheit_plugin::Registrar::extension`], keyed by the traits below. A
//! plugin registers `Arc<dyn BrancherFactory>` or `Arc<dyn PrimalHeuristic>`; a caller looks one
//! up with [`brancher`] or [`heuristic`] and hands it to the search. einheit-mip's own rules
//! register the same way through [`plugin`], as the plugin `einheit-mip`.
//!
//! Cut separators are not an extension point yet: the search has no cut loop to call them from.

use std::sync::Arc;

use einheit_lp::Lp;
use einheit_plugin::{Plugin, Registrar, Registry, RegistryError};

use crate::brancher::{
    BranchDir, Brancher, Branching, MostFractional, NodeView, Pseudocost, Reliability,
};

/// Builds a fresh [`Brancher`] for one solve.
pub trait BrancherFactory: Send + Sync {
    /// A brancher for a solve of `lp`.
    fn build(&self, lp: &Lp) -> Box<dyn Brancher + Send>;
}

impl<F: Fn(&Lp) -> Box<dyn Brancher + Send> + Send + Sync> BrancherFactory for F {
    fn build(&self, lp: &Lp) -> Box<dyn Brancher + Send> {
        self(lp)
    }
}

/// A boxed brancher is a brancher: one indirect call per branching decision, which is once per
/// node — small beside the node's LP solve.
impl Brancher for Box<dyn Brancher + Send> {
    fn select(&mut self, lp: &Lp, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        (**self).select(lp, x, int_tol)
    }

    fn observe(&mut self, col: usize, dir: BranchDir, frac_dist: f64, degradation: f64) {
        (**self).observe(col, dir, frac_dist, degradation);
    }

    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        (**self).fork()
    }

    fn fresh(&self) -> Option<Box<dyn Brancher + Send>> {
        (**self).fresh()
    }

    fn branch(&mut self, node: &mut NodeView<'_>) -> Branching {
        (**self).branch(node)
    }

    fn budget_skips(&self) -> u64 {
        (**self).budget_skips()
    }
}

/// Proposes integer-feasible points. The search runs every heuristic in
/// [`MipOptions::heuristics`](crate::MipOptions::heuristics) once after the root LP, while no
/// incumbent exists, after its own root heuristics. A proposed point is verified against the
/// original model before it may become the incumbent, exactly as a leaf's is; a heuristic can
/// never install a point a leaf could not.
/// Where a primal heuristic runs ([`MipOptions::heur_queue`](crate::MipOptions::heur_queue)).
/// Without the heuristics queue every heuristic runs inline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// On the lead, after the root's cut loop and before the racers search: a heuristic cheap
    /// enough that the search should not start without its point.
    Inline,
    /// On the heuristics queue's time ([`HeurTime`]), from the root's point, while the racers
    /// search: a heuristic whose cost the search should not wait for.
    Defer,
}

/// Where the heuristics queue's work gets its time
/// ([`MipOptions::heur_time`](crate::MipOptions::heur_time)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HeurTime {
    /// A worker on a thread of its own, taken from the racers: the search races on one racer
    /// fewer, and the worker runs every point it takes as soon as it is posted.
    #[default]
    Thread,
    /// The racers' idle time: every racer searches, and one that waits for a node no other
    /// racer can spare runs the queued point instead, one point at a time. The root's point is
    /// run by the first racer that waits, whatever the tree holds.
    Idle,
}

pub trait PrimalHeuristic: Send + Sync {
    /// A name for diagnostics.
    fn name(&self) -> &str;

    /// Propose a point for `lp`, given the root LP optimum `root_x` and the seconds left in the
    /// solve (`None` = no limit). `None` when the heuristic finds nothing. `lp` is the model the
    /// search runs on: the presolved one under
    /// [`MipOptions::presolve`](crate::MipOptions::presolve), or the model with a slack column
    /// per indicator side under [`solve_model`](crate::solve_model), and the point is in its
    /// space; the search carries it back and verifies it on the original — against every
    /// indicator, too.
    fn run(&self, lp: &Lp, root_x: &[f64], remaining: Option<f64>) -> Option<Vec<f64>>;

    /// Where the search runs it. The default is [`Placement::Inline`], before the racers search.
    fn placement(&self) -> Placement {
        Placement::Inline
    }
}

/// The brancher factory `name` in `registry`.
pub fn brancher(
    registry: &Registry,
    name: &str,
) -> Result<Arc<dyn BrancherFactory>, RegistryError> {
    registry.extension::<dyn BrancherFactory>(name)
}

/// The primal heuristic `name` in `registry`.
pub fn heuristic(
    registry: &Registry,
    name: &str,
) -> Result<Arc<dyn PrimalHeuristic>, RegistryError> {
    registry.extension::<dyn PrimalHeuristic>(name)
}

/// einheit-mip's own branching rules, as the plugin `einheit-mip`: `most-fractional`,
/// `pseudocost` and `reliability`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MipPlugin;

/// The plugin that registers einheit-mip's own rules.
#[must_use]
pub fn plugin() -> MipPlugin {
    MipPlugin
}

impl Plugin for MipPlugin {
    fn name(&self) -> &'static str {
        "einheit-mip"
    }

    fn version(&self) -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    fn register(&self, r: &mut Registrar<'_>) {
        r.extension::<dyn BrancherFactory>(
            "most-fractional",
            Arc::new(|_: &Lp| Box::new(MostFractional) as Box<dyn Brancher + Send>),
        );
        r.extension::<dyn BrancherFactory>(
            "pseudocost",
            Arc::new(|_: &Lp| Box::new(Pseudocost::default()) as Box<dyn Brancher + Send>),
        );
        r.extension::<dyn BrancherFactory>(
            "reliability",
            Arc::new(|_: &Lp| Box::new(Reliability::default()) as Box<dyn Brancher + Send>),
        );
    }
}
