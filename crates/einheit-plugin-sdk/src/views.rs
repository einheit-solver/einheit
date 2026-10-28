//! What a plugin's items are handed, as safe Rust values: the model, progress reports, solutions
//! and search events.

/// The sense of the objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sense {
    /// Minimize.
    Minimize,
    /// Maximize.
    Maximize,
}

/// A column's type. Its discriminants are the ABI's codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ColType {
    /// Real-valued.
    Continuous = einheit_plugin_abi::EH_COL_CONTINUOUS,
    /// Integer.
    Integer = einheit_plugin_abi::EH_COL_INTEGER,
    /// Binary: integer with the box `[0, 1]`.
    Binary = einheit_plugin_abi::EH_COL_BINARY,
}

/// A linear program a backend is asked to solve: minimize or maximize `obj · x + obj_offset`
/// subject to `row_lower <= A x <= row_upper` and `col_lower <= x <= col_upper`. `A` is stored by
/// column: column `j`'s entries are `row_idx[k]`, `val[k]` for `k` in `col_ptr[j] .. col_ptr[j +
/// 1]`. Infinite bounds are `f64::INFINITY` and its negative.
#[derive(Debug, Clone, Copy)]
pub struct LpView<'a> {
    /// The model's name; may be empty.
    pub name: &'a str,
    /// The objective's sense.
    pub sense: Sense,
    /// The number of rows.
    pub n_rows: usize,
    /// The number of columns.
    pub n_cols: usize,
    /// The objective's constant term.
    pub obj_offset: f64,
    /// The objective, one entry per column.
    pub obj: &'a [f64],
    /// Where each column starts in `row_idx` and `val`; `n_cols + 1` entries.
    pub col_ptr: &'a [usize],
    /// The row of each nonzero.
    pub row_idx: &'a [usize],
    /// The value of each nonzero.
    pub val: &'a [f64],
    /// Column lower bounds.
    pub col_lower: &'a [f64],
    /// Column upper bounds.
    pub col_upper: &'a [f64],
    /// Row lower bounds.
    pub row_lower: &'a [f64],
    /// Row upper bounds.
    pub row_upper: &'a [f64],
    /// Column types.
    pub col_type: &'a [ColType],
    pub(crate) native: einheit_plugin_abi::EhNative,
}

impl LpView<'_> {
    /// The number of nonzeros in `A`.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.val.len()
    }

    /// The native model when `token` is the token of the binary that made this view; see
    /// [`EhNative`](einheit_plugin_abi::EhNative). Einheit's own parts use it; a plugin in a
    /// loaded library never gets `Some`.
    #[doc(hidden)]
    #[must_use]
    pub fn native(&self, token: *const core::ffi::c_void) -> Option<*const core::ffi::c_void> {
        native(self.native, token)
    }
}

pub(crate) fn native(
    native: einheit_plugin_abi::EhNative,
    token: *const core::ffi::c_void,
) -> Option<*const core::ffi::c_void> {
    (!native.token.is_null() && native.token == token && !native.value.is_null())
        .then_some(native.value)
}

/// The phase of a simplex solve.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Primal phase 1.
    PrimalPhase1,
    /// Primal phase 2.
    PrimalPhase2,
    /// Dual phase 1.
    DualPhase1,
    /// Dual phase 2.
    DualPhase2,
    /// The primal pass after dual phase 2 that removes shifted or perturbed costs.
    Cleanup,
    /// A backend's own phase, outside the simplex.
    Other,
}

impl Phase {
    /// A short lower-case name: `"primal phase 1"`, `"dual phase 2"`, `"cleanup"`, `"other"`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::PrimalPhase1 => "primal phase 1",
            Self::PrimalPhase2 => "primal phase 2",
            Self::DualPhase1 => "dual phase 1",
            Self::DualPhase2 => "dual phase 2",
            Self::Cleanup => "cleanup",
            Self::Other => "other",
        }
    }
}

/// What a progress report marks.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressEvent {
    /// A refactorization of the basis.
    Refactorization,
    /// The end of a phase.
    PhaseEnd,
    /// A backend's own periodic report.
    Periodic,
}

/// A progress report during an LP solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Progress {
    /// The phase.
    pub phase: Phase,
    /// What the report marks.
    pub event: ProgressEvent,
    /// Iterations so far.
    pub iterations: u64,
    /// The current objective value.
    pub objective: f64,
    /// The current primal infeasibility.
    pub primal_infeasibility: f64,
    /// The current dual infeasibility.
    pub dual_infeasibility: f64,
    /// Seconds since the solve started.
    pub elapsed: f64,
}

/// What an observer is told when a solve starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolveInfo<'a> {
    /// The backend's qualified name.
    pub backend: &'a str,
    /// The model's number of rows.
    pub rows: usize,
    /// The model's number of columns.
    pub cols: usize,
    /// The model's number of nonzeros.
    pub nonzeros: usize,
}

/// A solve's outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Solved to optimality.
    Optimal,
    /// The model has no feasible point.
    Infeasible,
    /// The objective is unbounded.
    Unbounded,
    /// The solve stopped before it concluded; the stop reason says why.
    Stopped,
}

impl Status {
    /// A short lower-case name: `"optimal"`, `"infeasible"`, `"unbounded"`, `"stopped"`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Optimal => "optimal",
            Self::Infeasible => "infeasible",
            Self::Unbounded => "unbounded",
            Self::Stopped => "stopped",
        }
    }
}

/// Why a solve stopped.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// It concluded: optimal, infeasible or unbounded.
    Concluded,
    /// It reached its iteration limit.
    IterationLimit,
    /// It reached its time limit.
    TimeLimit,
    /// A controller stopped it.
    Controller,
    /// It stopped for a numerical reason.
    Numerical,
    /// It stopped for another reason.
    Other,
}

impl StopReason {
    /// A short lower-case name: `"concluded"`, `"iteration_limit"`, `"time_limit"`,
    /// `"controller"`, `"numerical"`, `"other"`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Concluded => "concluded",
            Self::IterationLimit => "iteration_limit",
            Self::TimeLimit => "time_limit",
            Self::Controller => "controller",
            Self::Numerical => "numerical",
            Self::Other => "other",
        }
    }
}

/// A solution, as an observer sees it at the end of a solve.
#[derive(Debug, Clone, Copy)]
pub struct SolutionView<'a> {
    /// The outcome.
    pub status: Status,
    /// Why the solve stopped.
    pub stop_reason: StopReason,
    /// The objective value.
    pub objective: f64,
    /// The primal point; empty when there is none.
    pub x: &'a [f64],
    /// The row duals; empty when there are none.
    pub row_duals: &'a [f64],
    /// Iterations.
    pub iterations: u64,
}

/// A report from a search over many LPs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchEvent {
    /// Nodes processed.
    pub nodes: u64,
    /// Open nodes.
    pub frontier: usize,
    /// The best solution's objective.
    pub incumbent: Option<f64>,
    /// The best proven bound.
    pub dual_bound: Option<f64>,
    /// The relative gap.
    pub gap: Option<f64>,
    /// LP iterations so far.
    pub lp_iterations: u64,
    /// Seconds since the search started.
    pub elapsed: f64,
}

/// A controller's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Control {
    /// Let the solve go on.
    #[default]
    Continue,
    /// Stop the solve.
    Stop,
}
