//! The built-in observer `einheit.tracing`: every observer event, re-emitted as a `tracing` event.
//!
//! Enable it with the `tracing` feature and select it like any observer
//! (`observers.enabled = ["einheit.tracing"]`). Any `tracing` subscriber then receives the solve:
//! a JSON log, an OpenTelemetry exporter, a flame graph. Events are emitted at `INFO` for the start
//! and end of a solve and at `DEBUG` for progress reports, under the target `einheit`.
//!
//! `tracing` is not the callback contract: its fields are loosely typed and an event cannot return
//! a value, so it cannot carry a [`Progress`] as a struct or stop a solve. The typed
//! [`Observer`] is the contract; this observer forwards it.

use einheit_lp::{Observer, Progress, Solution, SolveInfo};

/// Re-emits every observer event as a `tracing` event under the target `einheit`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TracingObserver;

impl Observer for TracingObserver {
    fn on_solve_start(&self, info: &SolveInfo<'_>) {
        tracing::info!(
            target: "einheit",
            event = "solve_start",
            backend = info.backend,
            rows = info.rows,
            cols = info.cols,
            nonzeros = info.nonzeros,
        );
    }

    fn on_progress(&self, p: &Progress) {
        tracing::debug!(
            target: "einheit",
            event = "progress",
            phase = p.phase.label(),
            kind = ?p.event,
            iters = p.iters,
            objective = p.objective,
            primal_infeasibility = p.primal_infeasibility,
            dual_infeasibility = p.dual_infeasibility,
            elapsed_secs = p.elapsed.as_secs_f64(),
        );
    }

    fn on_solve_end(&self, s: &Solution) {
        tracing::info!(
            target: "einheit",
            event = "solve_end",
            status = s.status.as_str(),
            stop_reason = s.stop_reason.as_str(),
            objective = s.objective,
            iters = s.iters,
        );
    }
}
