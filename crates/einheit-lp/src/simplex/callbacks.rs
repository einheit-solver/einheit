//! **Callbacks on a solve** — the [`Observer`]s and [`Controller`]s a caller sets on
//! [`Options::callbacks`](super::Options::callbacks).
//!
//! Both are called at the points a [`Progress`] report is made and nowhere else: every
//! from-scratch refactorization of the basis while a simplex phase is running, and once when each
//! phase ends. Never per pivot. The two differ in what they may do:
//!
//! - An **observer** reads. A solve takes the same pivots to the same answer with or without one.
//! - A **controller** reads and may stop the solve. It can only end a solve early: the solve then
//!   exits the way a time limit does, with [`Status::IterationLimit`](crate::Status::IterationLimit),
//!   [`StopReason::Stopped`](crate::StopReason::Stopped), and the controller's name in
//!   [`Solution::stopped_by`](crate::Solution::stopped_by).
//!
//! A solve with no callbacks pays one `Option` test per refactorization and per phase boundary,
//! and nothing else; a stop costs nothing until it is asked for, because it arms the same deadline
//! a time limit arms.
//!
//! Both traits take `&self` and require `Send + Sync`, so one callback can be shared by the solves
//! an [`Options`](super::Options) value is cloned into. A callback that keeps state holds it behind
//! a lock or an atomic. Any `Fn(&Progress) + Send + Sync` closure is an observer.

use super::progress::Progress;
use std::sync::Arc;

/// Watches a solve. Every method has a default that does nothing, so an observer implements only
/// the events it wants, and a new event does not break existing observers.
pub trait Observer: Send + Sync {
    /// A progress report: a refactorization of a running phase, or the end of a phase.
    fn on_progress(&self, _progress: &Progress) {}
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
    /// The name a solve it stopped reports in [`Solution::stopped_by`](crate::Solution::stopped_by).
    fn name(&self) -> &str;

    /// Called with each progress report, after the observers.
    fn poll(&self, progress: &Progress) -> Control;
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

    /// Whether there is nothing to report to. A solve with empty callbacks builds no reports.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.observers.is_empty() && self.controllers.is_empty()
    }

    /// Hand `progress` to every observer, then poll every controller. Returns the name of the
    /// first controller that asked to stop; every controller is polled either way, so each sees
    /// every report.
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
