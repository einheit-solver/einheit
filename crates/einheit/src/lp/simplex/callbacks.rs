//! **Callbacks on a solve** — the [`Observer`]s and [`Controller`]s a caller sets on
//! [`Options::callbacks`](super::Options::callbacks).
//!
//! Both are called at the points a [`Progress`] report is made and nowhere else: every
//! from-scratch refactorization of the basis while a simplex phase is running, and once when each
//! phase ends. Never per pivot. The two differ in what they may do:
//!
//! - An **observer** reads. A solve takes the same pivots to the same answer with or without one.
//! - A **controller** reads and may stop the solve. It can only end a solve early: the solve then
//!   exits the way a time limit does, with [`Status::IterationLimit`](crate::lp::Status::IterationLimit),
//!   [`StopReason::Stopped`](crate::lp::StopReason::Stopped), and the controller's name in
//!   [`Solution::stopped_by`](crate::lp::Solution::stopped_by).
//!
//! A solve with no callbacks pays one `Option` test per refactorization and per phase boundary,
//! and nothing else; a stop costs nothing until it is asked for, because it arms the same deadline
//! a time limit arms.
//!
//! Both traits take `&self` and require `Send + Sync`, so one callback can be shared by the solves
//! an [`Options`](super::Options) value is cloned into. A callback that keeps state holds it behind
//! a lock or an atomic. Any `Fn(&Progress) + Send + Sync` closure is an observer.

use super::progress::Progress;
use crate::lp::solution::Solution;
use std::sync::Arc;

/// One snapshot of a branch-and-bound search, in **model sense** — what the MIP events of an
/// [`Observer`] and [`Controller::poll_search`] are handed. Made by the MIP search, never by an LP
/// solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchEvent {
    /// B&B nodes solved so far (root included).
    pub nodes: u64,
    /// Open nodes on the frontier (the plunge target not included).
    pub frontier: usize,
    /// Best verified incumbent objective, if any.
    pub incumbent: Option<f64>,
    /// Proven global dual bound, when finite.
    pub dual_bound: Option<f64>,
    /// Relative gap, when it exists (incumbent present and bound finite).
    pub gap: Option<f64>,
    /// Total simplex iterations across node LPs.
    pub lp_iters: u64,
    /// Seconds since the solve started.
    pub elapsed: f64,
}

impl SearchEvent {
    /// Nodes per second.
    #[must_use]
    pub fn nps(&self) -> f64 {
        self.nodes as f64 / self.elapsed.max(1e-9)
    }
}

/// What a solve is about to run on, handed to [`Observer::on_solve_start`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolveInfo<'a> {
    /// The qualified name of the backend running the solve, `simplex` for the built-in one.
    pub backend: &'a str,
    /// Rows of the model as the caller handed it, before presolve.
    pub rows: usize,
    /// Columns of the model as the caller handed it.
    pub cols: usize,
    /// Nonzeros of the constraint matrix.
    pub nonzeros: usize,
}

impl<'a> SolveInfo<'a> {
    /// The start of a solve of a `rows × cols` model with `nonzeros` entries on `backend`.
    #[must_use]
    pub fn new(backend: &'a str, rows: usize, cols: usize, nonzeros: usize) -> Self {
        Self {
            backend,
            rows,
            cols,
            nonzeros,
        }
    }
}

/// Watches a solve. Every method has a default that does nothing, so an observer implements only
/// the events it wants, and a new event does not break existing observers.
pub trait Observer: Send + Sync {
    /// A solve begins. Called by the caller that owns the whole solve (a plugin backend's
    /// dispatch, the CLI), before presolve; a bare [`solve`](super::solve) does not call it.
    fn on_solve_start(&self, _info: &SolveInfo<'_>) {}

    /// A progress report: a refactorization of a running phase, or the end of a phase.
    fn on_progress(&self, _progress: &Progress) {}

    /// A solve ended with `solution`, in the caller's model space (after postsolve). Called by
    /// the same caller as [`on_solve_start`](Self::on_solve_start).
    fn on_solve_end(&self, _solution: &Solution) {}

    /// A branch-and-bound search solved its root and starts the tree walk.
    fn on_root(&self, _event: &SearchEvent) {}

    /// A branch-and-bound search installed a better verified incumbent.
    fn on_incumbent(&self, _event: &SearchEvent) {}

    /// A periodic snapshot of a running branch-and-bound search.
    fn on_nodes(&self, _event: &SearchEvent) {}

    /// A branch-and-bound search ended; the final snapshot.
    fn on_search_end(&self, _event: &SearchEvent) {}
}

impl<F: Fn(&Progress) + Send + Sync> Observer for F {
    fn on_progress(&self, progress: &Progress) {
        self(progress);
    }
}

/// What a [`Controller`] asks the solve to do.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    /// Carry on.
    Continue,
    /// End the solve at its next loop top, as a time limit would.
    Stop,
}

/// Decides, at each progress report, whether a solve continues.
pub trait Controller: Send + Sync {
    /// The name a solve it stopped reports in [`Solution::stopped_by`](crate::lp::Solution::stopped_by).
    fn name(&self) -> &str;

    /// Called with each progress report, after the observers.
    fn poll(&self, progress: &Progress) -> Control;

    /// Called with each periodic snapshot of a branch-and-bound search, after the observers.
    /// Default: continue.
    fn poll_search(&self, _event: &SearchEvent) -> Control {
        Control::Continue
    }
}

/// The observers and controllers a solve reports to. Empty by default.
#[derive(Clone, Default)]
pub struct Callbacks {
    observers: Vec<Arc<dyn Observer>>,
    controllers: Vec<Arc<dyn Controller>>,
}

impl Callbacks {
    /// No observers and no controllers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// These callbacks plus `observer`, called after the ones already added.
    #[must_use]
    pub fn observe(mut self, observer: impl Observer + 'static) -> Self {
        self.observers.push(Arc::new(observer));
        self
    }

    /// These callbacks plus `controller`, polled after the ones already added.
    #[must_use]
    pub fn control(mut self, controller: impl Controller + 'static) -> Self {
        self.controllers.push(Arc::new(controller));
        self
    }

    /// Add a shared observer, called after the ones already added.
    pub fn add_observer(&mut self, observer: Arc<dyn Observer>) {
        self.observers.push(observer);
    }

    /// Add a shared controller, polled after the ones already added.
    pub fn add_controller(&mut self, controller: Arc<dyn Controller>) {
        self.controllers.push(controller);
    }

    /// Add every observer and controller of `other`, after the ones already here.
    pub fn extend(&mut self, other: Callbacks) {
        self.observers.extend(other.observers);
        self.controllers.extend(other.controllers);
    }

    /// Whether there is nothing to report to. A solve with empty callbacks builds no reports.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.observers.is_empty() && self.controllers.is_empty()
    }

    /// Tell every observer a branch-and-bound search solved its root.
    pub fn search_root(&self, event: &SearchEvent) {
        for observer in &self.observers {
            observer.on_root(event);
        }
    }

    /// Tell every observer a branch-and-bound search installed a better incumbent.
    pub fn search_incumbent(&self, event: &SearchEvent) {
        for observer in &self.observers {
            observer.on_incumbent(event);
        }
    }

    /// Hand a periodic search snapshot to every observer, then poll every controller. Returns the
    /// name of the first controller that asked to stop.
    pub fn search_nodes(&self, event: &SearchEvent) -> Option<String> {
        for observer in &self.observers {
            observer.on_nodes(event);
        }
        let mut stop = None;
        for controller in &self.controllers {
            if controller.poll_search(event) == Control::Stop && stop.is_none() {
                stop = Some(controller.name().to_owned());
            }
        }
        stop
    }

    /// Tell every observer a branch-and-bound search ended.
    pub fn search_end(&self, event: &SearchEvent) {
        for observer in &self.observers {
            observer.on_search_end(event);
        }
    }

    /// Tell every observer a solve begins.
    pub fn solve_started(&self, info: &SolveInfo<'_>) {
        for observer in &self.observers {
            observer.on_solve_start(info);
        }
    }

    /// Tell every observer a solve ended with `solution`.
    pub fn solve_ended(&self, solution: &Solution) {
        for observer in &self.observers {
            observer.on_solve_end(solution);
        }
    }

    /// Hand `progress` to every observer, then poll every controller. Returns the name of the
    /// first controller that asked to stop; every controller is polled either way, so each sees
    /// every report.
    /// Tell every observer about `progress` and poll every controller: the name of the first
    /// controller that asks to stop, if any. The built-in simplex calls this at its report points;
    /// a plugin backend reaches it through the registry.
    #[must_use]
    pub fn report_progress(&self, progress: &Progress) -> Option<String> {
        self.report(progress)
    }

    pub(super) fn report(&self, progress: &Progress) -> Option<String> {
        for observer in &self.observers {
            observer.on_progress(progress);
        }
        let mut stop = None;
        for controller in &self.controllers {
            if controller.poll(progress) == Control::Stop && stop.is_none() {
                stop = Some(controller.name().to_owned());
            }
        }
        stop
    }
}

impl std::fmt::Debug for Callbacks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let controllers: Vec<&str> = self.controllers.iter().map(|c| c.name()).collect();
        f.debug_struct("Callbacks")
            .field("observers", &self.observers.len())
            .field("controllers", &controllers)
            .finish()
    }
}
