//! The result of an LP solve: a [`Status`] and, when optimal, the primal solution.
//!
//! Mirrors the [`lp einheit`](crate) node contract (`wiki/architecture/lp-einheit.md`): the
//! optimal value (node dual bound), the primal point (for branching), and a status that
//! distinguishes a proven `Infeasible` / `Unbounded` from "no answer within limits"
//! (REQ-CORRECT-04).

/// Terminal status of an LP solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Solved to a proven optimum within tolerances.
    Optimal,
    /// Proven to have no feasible point.
    Infeasible,
    /// Feasible but the objective is unbounded in the optimization direction.
    Unbounded,
    /// The iteration cap was hit before a conclusion (not a proof of anything).
    IterationLimit,
}

impl Status {
    /// Lower-case wire name, used by the CLI and the benchmark adapter.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Optimal => "optimal",
            Status::Infeasible => "infeasible",
            Status::Unbounded => "unbounded",
            Status::IterationLimit => "iteration_limit",
        }
    }
}

/// The outcome of [`crate::simplex::solve`].
#[derive(Debug, Clone)]
pub struct Solution {
    /// What the solve concluded.
    pub status: Status,
    /// Optimal objective value in the model's original [`crate::Sense`] (meaningful when
    /// [`Status::Optimal`]; `NaN` otherwise).
    pub objective: f64,
    /// Primal values `x`, length `n` (populated when [`Status::Optimal`]).
    pub x: Vec<f64>,
    /// Simplex iterations performed.
    pub iters: u64,
    /// How many **residual-triggered** refactorizes fired during the solve — the conditioning-adaptive
    /// drift trigger (`‖B·col − a_q‖∞ > 1e-7`) rebuilding the factorization, as distinct from
    /// eta-budget / singular-update / startup refactorizes. Diagnostics only (the solve is identical
    /// whatever this is); it lets a test assert the drift trigger demonstrably fired on an
    /// ill-conditioned instance, and feeds the Forrest–Tomlin refactorize-frequency telemetry.
    pub residual_refactorizes: u64,
}
