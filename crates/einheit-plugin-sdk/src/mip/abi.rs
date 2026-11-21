//! The **item kinds of einheit-mip's search** on Einheit's plugin C ABI: branching rules, primal
//! heuristics, cut separators and lazy-constraint checks.
//!
//! The ABI's core — the descriptor, versioning, strings, errors, the model view and native values —
//! is [`crate::abi`]. Kinds are keyed by string, so these four are defined here, beside
//! the search that calls them, and their C header `include/einheit_mip_plugin.h` includes the
//! core's `einheit_plugin.h`. A plugin's item names its kind ([`EH_KIND_MIP_BRANCHER`], …) and
//! points its `table` at the kind's function table ([`EhMipBrancherTable`], …).
//!
//! The rules every table follows are the core's: each starts with its own `size`, a call that can
//! fail returns a status and reports through its error, nothing unwinds across the boundary,
//! pointers handed in are valid until the call returns, and results go back through sinks einheit
//! provides ([`EhRowSink`], [`EhMipCtx::offer_point`]).
//!
//! **Points and rows are over the model's columns**: the model [`EhMipCtx::lp`] shows, which is
//! the model the search runs on. A search that calls a separator or a lazy-constraint check runs
//! on the model as given, without presolve, so their rows are over the columns the user wrote.
//!
//! **What einheit checks.** Every point a plugin proposes is verified on the model, and against
//! every lazy-constraint check, before it may become the incumbent. Every row is checked
//! structurally when it is added: its columns in range and not repeated, its coefficients and
//! finite sides finite, at least one side finite, `lower <= upper`. Whether a separator's row holds
//! for every integer-feasible point cannot be checked; a row a verified point violates is refused,
//! and one already in the search that a verified point violates withdraws the search's claim of a
//! proof. Every solution names the plugins whose rows or points it used.
//!
//! **State and threads.** A brancher has one state per racer: forked from the lead's
//! ([`EhMipBrancherTable::fork`]) or created anew. A heuristic, a separator and a lazy check have
//! one state per solve, called from every racer: one call at a time ([`EH_CALLS_SERIAL`]) or
//! concurrently ([`EH_CALLS_CONCURRENT`]), as its table declares.

#![warn(missing_docs)]

use crate::abi::{EhConfig, EhError, EhLp, EhNative, EhStatus};
use core::ffi::c_void;

/// The item kind of a branching rule, whose table is an [`EhMipBrancherTable`].
pub const EH_KIND_MIP_BRANCHER: &str = "mip-brancher";
/// The item kind of a primal heuristic, whose table is an [`EhMipHeuristicTable`].
pub const EH_KIND_MIP_HEURISTIC: &str = "mip-heuristic";
/// The item kind of a cut separator, whose table is an [`EhMipSeparatorTable`].
pub const EH_KIND_MIP_SEPARATOR: &str = "mip-separator";
/// The item kind of a lazy-constraint check, whose table is an [`EhMipLazyTable`].
pub const EH_KIND_MIP_LAZY: &str = "mip-lazy";

/// How einheit may call one state from several racers.
pub type EhCalls = u32;
/// One call at a time: einheit holds a lock around every call.
pub const EH_CALLS_SERIAL: EhCalls = 0;
/// Calls from several racers at once: the item keeps its state safe itself.
pub const EH_CALLS_CONCURRENT: EhCalls = 1;

/// A column's bounds at a node.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EhBound {
    /// The column.
    pub col: usize,
    /// Its lower bound.
    pub lower: f64,
    /// Its upper bound.
    pub upper: f64,
}

/// A row's sides: `lower <= row <= upper`, an infinite side absent.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EhRowSides {
    /// The row.
    pub row: usize,
    /// Its lower side.
    pub lower: f64,
    /// Its upper side.
    pub upper: f64,
}

/// What [`EhMipCtx::solve_lp`] changes in the model's LP before it solves. Bounds and sides not
/// named keep the values of the LP that produced the call's point: a node's bounds at a node.
#[repr(C)]
#[derive(Debug)]
pub struct EhLpChanges {
    /// This struct's size in bytes.
    pub size: usize,
    /// Column bounds, `n_cols` entries; a later entry for the same column wins.
    pub cols: *const EhBound,
    /// The number of entries in `cols`.
    pub n_cols: usize,
    /// Row sides, `n_rows` entries; a later entry for the same row wins.
    pub rows: *const EhRowSides,
    /// The number of entries in `rows`.
    pub n_rows: usize,
    /// A new objective, one entry per column in the model's sense; null keeps the model's.
    pub objective: *const f64,
    /// At most this many simplex iterations; 0 for no limit of the plugin's own.
    pub max_iters: u64,
    /// At most this many seconds; infinite for no limit of the plugin's own. The solve never
    /// runs past the search's own time limit.
    pub time_limit: f64,
}

/// How an LP solve of [`EhMipCtx::solve_lp`] ended.
pub type EhLpStatus = u32;
/// Solved to a proven optimum.
pub const EH_LP_OPTIMAL: EhLpStatus = 0;
/// Proven to have no feasible point.
pub const EH_LP_INFEASIBLE: EhLpStatus = 1;
/// Feasible, and the objective is unbounded.
pub const EH_LP_UNBOUNDED: EhLpStatus = 2;
/// Stopped at the iteration or time limit before a conclusion.
pub const EH_LP_LIMIT: EhLpStatus = 3;

/// Where [`EhMipCtx::solve_lp`] writes its outcome. The plugin provides it, and the buffer `x`.
#[repr(C)]
#[derive(Debug)]
pub struct EhLpResult {
    /// This struct's size in bytes.
    pub size: usize,
    /// How the solve ended.
    pub status: EhLpStatus,
    /// The optimal objective in the model's sense, its constant included; NaN unless optimal.
    pub objective: f64,
    /// A buffer of `len` values for the optimal point; null when the plugin wants no point.
    /// Written only when the solve is optimal.
    pub x: *mut f64,
    /// The number of values `x` holds: the model's number of columns.
    pub len: usize,
    /// Simplex iterations the solve took.
    pub iters: u64,
}

/// What every call of a search's item is handed besides its own arguments: the model, where the
/// search stands, and a way to offer points.
#[repr(C)]
#[derive(Debug)]
pub struct EhMipCtx {
    /// This struct's size in bytes.
    pub size: usize,
    /// The model the search runs on. Every point and row a call exchanges is over its columns.
    pub lp: *const EhLp,
    /// The racer making the call; 0 is the lead, which solves the root.
    pub racer: usize,
    /// Nodes solved so far, by every racer.
    pub nodes: u64,
    /// The incumbent over the model's columns, `lp.n_cols` entries; null when there is none.
    pub incumbent: *const f64,
    /// The incumbent's objective in the model's sense; NaN when there is none.
    pub incumbent_objective: f64,
    /// Seconds left in the solve; infinite when it has no time limit.
    pub remaining: f64,
    /// Einheit's own data, passed back to `offer_point`.
    pub host: *mut c_void,
    /// Offer a point over the model's columns, `len` of them. Einheit verifies it on the model
    /// and against every lazy-constraint check after the call returns, and installs it when it
    /// holds and beats the incumbent. [`EH_INVALID`](crate::abi::EH_INVALID) unless
    /// `len` is the model's number of columns and every value is finite.
    pub offer_point:
        Option<unsafe extern "C" fn(host: *mut c_void, x: *const f64, len: usize) -> EhStatus>,
    /// For a component of einheit's binary: the search's own state for this call.
    pub native: EhNative,
    /// Solve the model's LP with `changes` applied, warm from the basis of the LP that produced
    /// the point the call was made from, and write the outcome to `result`. Null when the call
    /// cannot lend an LP: everywhere but a heuristic's `run`. The racer's own LP is not touched.
    /// [`EH_INVALID`](crate::abi::EH_INVALID) when a change names a column or row out of
    /// range, has a non-finite objective entry or a NaN side, or puts a lower side above an upper
    /// one, or when `result.x` is not null and `result.len` is not the model's number of columns.
    pub solve_lp: Option<
        unsafe extern "C" fn(
            host: *mut c_void,
            changes: *const EhLpChanges,
            result: *mut EhLpResult,
        ) -> EhStatus,
    >,
    /// The bound changes of the node a heuristic's `run` is called at, from the model's bounds,
    /// root first; a later entry for the same column wins. The list a brancher gets in
    /// [`EhMipNode::bounds`] for that node. Empty (`n_node_bounds` 0) at the root and for every
    /// call that is not a heuristic's `run`.
    pub node_bounds: *const EhBound,
    /// The number of `node_bounds`.
    pub n_node_bounds: usize,
    /// The depth of the node a heuristic's `run` is called at; 0 at the root and for every call
    /// that is not a heuristic's `run`.
    pub node_depth: u32,
}

/// Where a separator or a lazy-constraint check writes rows. Einheit provides it and copies every
/// row before `add_row` returns.
#[repr(C)]
#[derive(Debug)]
pub struct EhRowSink {
    /// This struct's size in bytes.
    pub size: usize,
    /// Einheit's own data, passed back to `add_row`.
    pub host: *mut c_void,
    /// Add the row `lower <= sum vals[k] * x[cols[k]] <= upper` over `len` entries; an infinite
    /// side is absent. [`EH_INVALID`](crate::abi::EH_INVALID), with the row refused, when
    /// a column is out of range or repeated, a coefficient or a finite side is not finite, both
    /// sides are infinite, or `lower > upper`.
    pub add_row: Option<
        unsafe extern "C" fn(
            host: *mut c_void,
            cols: *const usize,
            vals: *const f64,
            len: usize,
            lower: f64,
            upper: f64,
        ) -> EhStatus,
    >,
}

/// A node whose LP point a brancher decides on.
#[repr(C)]
#[derive(Debug)]
pub struct EhMipNode {
    /// This struct's size in bytes.
    pub size: usize,
    /// The node's depth; the root is 0.
    pub depth: u32,
    /// The node LP's optimal point, `n_x` entries.
    pub x: *const f64,
    /// The number of entries of `x`: the model's number of columns.
    pub n_x: usize,
    /// The node LP's objective in the model's sense.
    pub objective: f64,
    /// The node's bound changes from the model's bounds, root first; a later entry for the same
    /// column wins.
    pub bounds: *const EhBound,
    /// The number of `bounds`.
    pub n_bounds: usize,
    /// A value within this distance of an integer counts as integral.
    pub int_tol: f64,
    /// For a component of einheit's binary: the search's own view of the node.
    pub native: EhNative,
}

/// What a brancher decides.
pub type EhBranchKind = u32;
/// Leave the choice to einheit: the most fractional integer column, or none when the point is
/// integral.
pub const EH_BRANCH_DEFAULT: EhBranchKind = 0;
/// Branch on [`EhBranch::col`] at [`EhBranch::value`]: one child with `x[col] <= floor(value)`
/// and one with `x[col] >= ceil(value)`. Einheit takes it when `col` is an integer column,
/// `value` is not integral and lies strictly inside the column's bounds at the node; otherwise it
/// branches as for [`EH_BRANCH_DEFAULT`].
pub const EH_BRANCH_ON: EhBranchKind = 1;

/// A brancher's decision, which einheit initializes to [`EH_BRANCH_DEFAULT`] before the call.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EhBranch {
    /// This struct's size in bytes.
    pub size: usize,
    /// [`EH_BRANCH_DEFAULT`] or [`EH_BRANCH_ON`].
    pub kind: EhBranchKind,
    /// The column to branch on.
    pub col: usize,
    /// The value to branch at.
    pub value: f64,
}

/// A branch that lowered a column's upper bound.
pub const EH_DOWN: u32 = 0;
/// A branch that raised a column's lower bound.
pub const EH_UP: u32 = 1;

/// The table of an [`EH_KIND_MIP_BRANCHER`] item: decides how a node branches. One state per
/// racer, called from that racer's thread only.
#[repr(C)]
#[derive(Debug)]
pub struct EhMipBrancherTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a brancher; the core ABI's `EhCreate`, spelled out so the header declares a
    /// function pointer that may be null.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a brancher.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// A state for another racer, starting from this one's: what it learned so far, or a share of
    /// it. Absent: each racer's state is created anew.
    pub fork: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            forked: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Decide how `node` branches, writing the decision to `out`.
    pub branch: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            ctx: *const EhMipCtx,
            node: *const EhMipNode,
            out: *mut EhBranch,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// After a child LP solved: its parent branched `col` in direction `dir` ([`EH_DOWN`] or
    /// [`EH_UP`]) across a rounding distance `distance`, and the LP bound rose by `gain >= 0` in
    /// the minimization sense. Optional.
    pub observe: Option<
        unsafe extern "C" fn(state: *mut c_void, col: usize, dir: u32, distance: f64, gain: f64),
    >,
}

/// When a heuristic runs at the root.
pub type EhAtRoot = u32;
/// On the lead, after the root's cut loop and before the tree starts.
pub const EH_ROOT_INLINE: EhAtRoot = 0;
/// On the heuristics queue's time, beside the racers, when the search has a queue; inline
/// otherwise.
pub const EH_ROOT_DEFER: EhAtRoot = 1;
/// Not at the root.
pub const EH_ROOT_NEVER: EhAtRoot = 2;

/// Whether a heuristic's cost is one the tree should wait for.
pub type EhHeurKind = u32;
/// Posted to the heuristics queue when the search has one; run between nodes otherwise.
pub const EH_HEUR_DEFERRED: EhHeurKind = 0;
/// Run inline by the racer that calls it, which waits for it.
pub const EH_HEUR_LOCAL: EhHeurKind = 1;

/// The data a heuristics job can carry, one bit each, for a heuristic's `pinned` and `live`
/// masks.
pub type EhJobItems = u32;
/// The LP point of the node the job was posted from.
pub const EH_JOB_NODE_POINT: EhJobItems = 1 << 0;
/// That node's optimal basis.
pub const EH_JOB_NODE_BASIS: EhJobItems = 1 << 1;
/// That node's local column bounds.
pub const EH_JOB_NODE_BOUNDS: EhJobItems = 1 << 2;
/// The incumbent's objective and point in the original model.
pub const EH_JOB_INCUMBENT: EhJobItems = 1 << 3;
/// The incumbent's point in the searched (presolved) model.
pub const EH_JOB_SEARCH_POINT: EhJobItems = 1 << 4;
/// The incumbents the search point replaced, newest first.
pub const EH_JOB_SOLUTION_POOL: EhJobItems = 1 << 5;
/// The root LP's point.
pub const EH_JOB_ROOT_POINT: EhJobItems = 1 << 6;
/// The job's work budget.
pub const EH_JOB_BUDGET: EhJobItems = 1 << 7;
/// The objective cutoff a new point must beat.
pub const EH_JOB_CUTOFF: EhJobItems = 1 << 8;
/// Every item's bit.
pub const EH_JOB_ALL: EhJobItems = (1 << 9) - 1;

/// The table of an [`EH_KIND_MIP_HEURISTIC`] item: proposes points through
/// [`EhMipCtx::offer_point`], with the incumbent in view.
#[repr(C)]
#[derive(Debug)]
pub struct EhMipHeuristicTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a heuristic.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a heuristic.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// How several racers may call the state: [`EH_CALLS_SERIAL`] or [`EH_CALLS_CONCURRENT`].
    pub calls: EhCalls,
    /// When it runs at the root: [`EH_ROOT_INLINE`], [`EH_ROOT_DEFER`] or [`EH_ROOT_NEVER`].
    pub at_root: EhAtRoot,
    /// Also run at every this-many-th node each racer solves, from the node's point; 0 for
    /// never.
    pub node_every: u64,
    /// Run from the LP point `x`, `len` entries.
    pub run: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            ctx: *const EhMipCtx,
            x: *const f64,
            len: usize,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Whether the search should wait for it: [`EH_HEUR_DEFERRED`] or [`EH_HEUR_LOCAL`].
    pub kind: EhHeurKind,
    /// The items it reads as they were when a job was posted (`EH_JOB_*` bits).
    pub pinned: EhJobItems,
    /// The items it reads as they are when it runs (`EH_JOB_*` bits), none of them in `pinned`.
    pub live: EhJobItems,
}

/// The table of an [`EH_KIND_MIP_SEPARATOR`] item: rows valid for every integer-feasible point
/// that cut off an LP point. At the root they enter the cut loop's candidates and go through the
/// same selection and pool as einheit's own cuts; at a node the selected ones join every racer's
/// relaxation and the node is solved again.
#[repr(C)]
#[derive(Debug)]
pub struct EhMipSeparatorTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a separator.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a separator.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// How several racers may call the state: [`EH_CALLS_SERIAL`] or [`EH_CALLS_CONCURRENT`].
    pub calls: EhCalls,
    /// Also separate at every this-many-th node each racer solves; 0 for the root only.
    pub node_every: u64,
    /// Separate the LP point `x`, `len` entries, writing rows to `rows`.
    pub separate: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            ctx: *const EhMipCtx,
            x: *const f64,
            len: usize,
            rows: *mut EhRowSink,
            error: *mut EhError,
        ) -> EhStatus,
    >,
}

/// The table of an [`EH_KIND_MIP_LAZY`] item: constraints the model leaves out and the search
/// needs for correctness. Called at every point the search would install as its incumbent.
#[repr(C)]
#[derive(Debug)]
pub struct EhMipLazyTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a check.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a check.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// How several racers may call the state: [`EH_CALLS_SERIAL`] or [`EH_CALLS_CONCURRENT`].
    pub calls: EhCalls,
    /// Check the integer-feasible point `x`, `len` entries: write the rows it violates to `rows`.
    /// Writing none accepts `x`. The rows join every racer's relaxation and stay for the rest of
    /// the solve. Writing rows of which `x` violates none rejects `x` and leaves the node it came
    /// from without a proof.
    pub check: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            ctx: *const EhMipCtx,
            x: *const f64,
            len: usize,
            rows: *mut EhRowSink,
            error: *mut EhError,
        ) -> EhStatus,
    >,
}

/// The size of `T` in bytes, as the `size` field of a table or struct states it.
#[must_use]
pub const fn size_of<T>() -> usize {
    core::mem::size_of::<T>()
}
