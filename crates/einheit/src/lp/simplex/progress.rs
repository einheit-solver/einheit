//! **Live progress from a solve** — the [`Progress`] report handed to the
//! [`Callbacks`](super::Callbacks) a caller sets on [`Options::callbacks`](super::Options::callbacks).
//!
//! A report is made at two kinds of point and nowhere else: every from-scratch refactorization
//! of the basis while a simplex phase is running ([`ProgressEvent::Refactorization`]), and once
//! when each phase ends ([`ProgressEvent::PhaseEnd`]). Never per pivot: the per-pivot loops do not
//! know reports exist. A report reads the solver's state and writes nothing, so a solve with
//! observers takes the same pivots to the same answer as one without; a solve with no callbacks
//! pays one `Option` test per refactorization and per phase boundary, and nothing else. A
//! controller that asks to stop arms the solve's deadline, so the loops see the stop through the
//! resource check they already make.
//!
//! What reaches a report: the cold solve `Solver::run` drives — every entry point that
//! runs it, with or without presolve, scaling or the dual form. A warm re-solve on the persistent
//! handle (`reoptimize`, [`LpReopt`](super::LpReopt)) runs no phase that reports, so it is silent.

use super::*;
use std::time::{Duration, Instant};

/// Which simplex loop a [`Progress`] report comes from.
///
/// The loops a cold solve runs, in the order it runs them: the **dual** driver runs
/// [`DualPhase1`](Self::DualPhase1) → [`DualPhase2`](Self::DualPhase2) → [`Cleanup`](Self::Cleanup)
/// (the last only when the dual optimum needs a primal pass at the true costs); the **primal**
/// driver runs [`PrimalPhase1`](Self::PrimalPhase1) → [`PrimalPhase2`](Self::PrimalPhase2). A phase
/// that has nothing to do still ends, and reports that it did.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressPhase {
    /// The primal driver's phase 1: minimizing the sum of bound violations until the basis is
    /// primal feasible.
    PrimalPhase1,
    /// The dual driver's phase 1: reaching a dual-feasible basis — by pivots on a subproblem with
    /// artificial bounds (the bound-flip phase 1, the default), or by shifting costs without a
    /// pivot. If the bound-flip attempt is abandoned the cost-shifting phase 1 runs next, as a
    /// second `DualPhase1`.
    DualPhase1,
    /// The dual driver's phase 2: driving out primal infeasibility from a dual-feasible basis.
    DualPhase2,
    /// The primal driver's phase 2: optimizing the objective from a primal-feasible basis.
    PrimalPhase2,
    /// The primal pass that follows the dual phase 2 when the costs it optimized were shifted or
    /// perturbed, or a reduced cost is wrong-signed at the true costs.
    Cleanup,
    /// A plugin backend's own phase: a backend that is not a simplex reports progress in it.
    Backend,
}

impl ProgressPhase {
    /// A short lower-case name for a display: `"primal phase 1"`, `"dual phase 1"`,
    /// `"dual phase 2"`, `"primal phase 2"`, `"cleanup"`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::PrimalPhase1 => "primal phase 1",
            Self::DualPhase1 => "dual phase 1",
            Self::DualPhase2 => "dual phase 2",
            Self::PrimalPhase2 => "primal phase 2",
            Self::Cleanup => "cleanup",
            Self::Backend => "backend",
        }
    }
}

impl std::fmt::Display for ProgressPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// What the solve was doing when it reported.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressEvent {
    /// The basis is about to be refactorized from scratch. The periodic report: a solve
    /// refactorizes every few dozen to few hundred pivots, and more often when it runs into
    /// numerical trouble.
    Refactorization,
    /// [`Progress::phase`] has just ended; the report carries its final state. Exactly one per
    /// phase that ran.
    PhaseEnd,
    /// A plugin backend's own periodic report.
    Periodic,
}

/// One progress report, handed to the [`Callbacks`](super::Callbacks) on
/// [`Options::callbacks`](super::Options::callbacks); see the module docs for when it is made.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    /// The loop that is running, or for [`ProgressEvent::PhaseEnd`] the loop that just ended.
    pub phase: ProgressPhase,
    /// Why this report was made.
    pub event: ProgressEvent,
    /// Simplex pivots taken so far. Never decreases within a solve: when an abandoned bound-flip
    /// phase 1 is retried, the abandoned attempt's pivots stay counted, so at the end this is
    /// [`Solution::iters`] plus [`Solution::phase1_abandoned_iters`].
    pub iters: u64,
    /// The objective `cᵀx + c₀` of the current iterate, in the sense of the model the simplex is
    /// running on. Under the dual driver the iterate is primal infeasible until the end, and this
    /// is the dual objective value, which approaches the optimum from the other side. `NaN` in
    /// [`ProgressPhase::DualPhase1`], whose iterate sits on artificial bounds.
    ///
    /// The model the simplex runs on is the one it is handed: after presolve it is the reduced
    /// model, whose objective carries the removed columns as a constant, so at the optimum this
    /// equals the original model's objective; under the dual form (`solve_dualized`) it is the
    /// dual form's objective, a minimization without the primal's constant, whose optimum is
    /// `−(cᵀx)` for a minimizing primal and `cᵀx` for a maximizing one.
    pub objective: f64,
    /// The sum of the basic variables' bound violations beyond the feasibility tolerance, against
    /// the bounds the running loop works on (the artificial ones in the bound-flip dual phase 1).
    pub primal_infeasibility: f64,
    /// The sum of the wrong-signed reduced costs of the nonbasic variables beyond their optimality
    /// tolerance, read from the reduced costs the running loop keeps: the dual loops maintain them;
    /// the primal loops hold the ones their most recent pricing computed, one pivot old at a
    /// refactorization. `NaN` where the loop holds none: in [`ProgressPhase::PrimalPhase1`], which
    /// prices a different objective, and in a primal phase that has not yet pivoted.
    pub dual_infeasibility: f64,
    /// Time since the solver was built for this model (the form build and the first
    /// factorization included; presolve and scaling are not).
    pub elapsed: Duration,
}

/// The solver's side of the reports: which phase is running and when it began. Present only when
/// [`Options::callbacks`](super::Options::callbacks) is not empty, so a solve without callbacks
/// carries a `None` and never reads a clock for it.
pub(super) struct ProgressState {
    /// The phase running now; `None` before the first phase and after the last, and throughout a
    /// warm re-solve, which reports nothing.
    phase: Option<ProgressPhase>,
    /// `iters` when [`phase`](Self::phase) began: a primal phase's pricing snapshot belongs to it
    /// only once it has pivoted.
    phase_start_iters: u64,
    /// When the solver was built.
    start: Instant,
}

impl ProgressState {
    pub(super) fn new() -> Self {
        Self {
            phase: None,
            phase_start_iters: 0,
            start: Instant::now(),
        }
    }
}

impl<'a> Solver<'a> {
    /// A phase boundary: report the end of the running phase, if one is running, and make `next`
    /// the running phase (`None`: no phase runs until the next boundary). Nothing else without
    /// callbacks, except that a dual pricer called through its interface is told a dual phase
    /// starts.
    pub(super) fn progress_phase(&mut self, next: Option<ProgressPhase>) {
        // A pricer called through its interface is told a dual phase starts, callbacks or not.
        if let Some(pricer) = self.dual.pricer.as_mut() {
            match next {
                Some(ProgressPhase::DualPhase1) => {
                    pricer.phase_start(crate::lp::dual_pricing::DualPricerPhase::Phase1);
                }
                Some(ProgressPhase::DualPhase2) => {
                    pricer.phase_start(crate::lp::dual_pricing::DualPricerPhase::Phase2);
                }
                _ => {}
            }
        }
        let Some(state) = self.progress.as_ref() else {
            return;
        };
        if let Some(phase) = state.phase {
            let stop = self.progress_report(phase, ProgressEvent::PhaseEnd);
            self.progress_stop(stop);
        }
        let iters = self.progress_iters();
        if let Some(state) = self.progress.as_mut() {
            state.phase = next;
            state.phase_start_iters = iters;
        }
    }

    /// A refactorization: report the running phase, if one is running. Nothing without callbacks.
    #[inline]
    pub(super) fn progress_refactorization(&mut self) {
        if let Some(phase) = self.progress.as_ref().and_then(|s| s.phase) {
            let stop = self.progress_report(phase, ProgressEvent::Refactorization);
            self.progress_stop(stop);
        }
    }

    /// A controller asked to stop: record the first one's name and arm the deadline at now, so the
    /// next resource check at a loop top ends the solve exactly as an expired time limit does.
    /// Nothing when no controller asked.
    #[inline]
    fn progress_stop(&mut self, stop: Option<String>) {
        if let Some(name) = stop {
            if self.core.stopped_by.is_none() {
                self.core.stopped_by = Some(name);
            }
            self.core.deadline = Some(Instant::now());
        }
    }

    /// The pivot count a report carries: this attempt's, plus an abandoned bound-flip phase 1's,
    /// so the count never falls back when the retry resets it.
    fn progress_iters(&self) -> u64 {
        self.core.iters + self.dual.phase1_abandoned_iters
    }

    /// Build the report for `phase` from the current state and hand it to the callbacks. Reads
    /// only. Returns the name of a controller that asked to stop.
    #[cold]
    #[inline(never)]
    fn progress_report(&self, phase: ProgressPhase, event: ProgressEvent) -> Option<String> {
        let state = self.progress.as_ref()?;
        let objective = if phase == ProgressPhase::DualPhase1 {
            f64::NAN
        } else {
            self.core.report_objective(&self.core.x)
        };
        let dual_infeasibility = match phase {
            ProgressPhase::DualPhase1 | ProgressPhase::DualPhase2 => {
                self.progress_dual_infeas_dual()
            }
            // The simplex never reports a plugin backend's phase.
            ProgressPhase::PrimalPhase1 | ProgressPhase::Backend => f64::NAN,
            ProgressPhase::PrimalPhase2 | ProgressPhase::Cleanup => {
                if self.progress_iters() > state.phase_start_iters {
                    self.progress_dual_infeas_primal()
                } else {
                    f64::NAN
                }
            }
        };
        self.core.opts.callbacks.report(&Progress {
            phase,
            event,
            iters: self.progress_iters(),
            objective,
            primal_infeasibility: self.primal_infeasibility(),
            dual_infeasibility,
            elapsed: state.start.elapsed(),
        })
    }

    /// Whether a nonbasic variable's reduced cost `d` is wrong-signed for its side beyond `tol`,
    /// and by how much.
    #[inline]
    fn progress_wrong_sign(at: pricing::NonbasicAt, d: f64, tol: f64) -> f64 {
        let bad = match at {
            pricing::NonbasicAt::Lower => d < -tol,
            pricing::NonbasicAt::Upper => d > tol,
            pricing::NonbasicAt::Zero => d.abs() > tol,
        };
        if bad { d.abs() } else { 0.0 }
    }

    /// The dual loops' dual infeasibility, from their maintained reduced costs; `NaN` when a
    /// refactorization has invalidated them and the loop has not yet recomputed them.
    fn progress_dual_infeas_dual(&self) -> f64 {
        if !self.dual.dual_d_valid || self.dual.dual_d.len() != self.core.ntot {
            return f64::NAN;
        }
        let mut s = 0.0;
        for k in 0..self.core.ntot {
            let VarStatus::Nonbasic(at) = self.core.status[k] else {
                continue;
            };
            if self.core.lo[k] == self.core.hi[k] {
                continue; // fixed: no sign condition
            }
            s += Self::progress_wrong_sign(at.into(), self.dual.dual_d[k], self.core.dual_tol[k]);
        }
        s
    }

    /// The primal loops' dual infeasibility: from the maintained reduced costs when the loop keeps
    /// them, otherwise from its most recent pricing (the nonbasic set and the reduced costs it
    /// priced, the latter scaled by `tol / dual_tol[k]`, which this undoes).
    fn progress_dual_infeas_primal(&self) -> f64 {
        let mut s = 0.0;
        if self.primal.d.len() == self.core.ntot {
            for k in 0..self.core.ntot {
                let VarStatus::Nonbasic(at) = self.core.status[k] else {
                    continue;
                };
                if self.core.lo[k] == self.core.hi[k] {
                    continue;
                }
                s += Self::progress_wrong_sign(at.into(), self.primal.d[k], self.core.dual_tol[k]);
            }
            return s;
        }
        let tol = self.core.opts.optimality_tol;
        for k in 0..self.core.ntot {
            let Some(at) = self.primal.status_view[k] else {
                continue;
            };
            let d = self.primal.reduced_buf[k] * (self.core.dual_tol[k] / tol);
            s += Self::progress_wrong_sign(at, d, self.core.dual_tol[k]);
        }
        s
    }
}
