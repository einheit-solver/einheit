//! The **C ABI** of Einheit's plugins: the types a plugin library and Einheit exchange.
//!
//! A plugin is a shared library that exports one function, `einheit_plugin_entry`
//! ([`EH_ENTRY_SYMBOL`], of type [`EhEntry`]). It returns an [`EhPlugin`] descriptor: the ABI
//! version the plugin was built for, its name and version, and its items. Each item has a kind
//! (`"lp-backend"`, `"observer"`, `"controller"`, `"dual-pricer"`, `"primal-pricer"`,
//! `"ratio-test"`), a name, the settings it declares, and a function table for its kind
//! ([`EhLpBackendTable`], [`EhObserverTable`], [`EhControllerTable`], [`EhDualPricerTable`],
//! [`EhPrimalPricerTable`], [`EhRatioTestTable`]). Einheit's own parts are described by the same
//! tables.
//!
//! The rules every table follows:
//!
//! - **Versioning.** A plugin is loaded only when its [`EhPlugin::abi_major`] equals
//!   [`EH_ABI_MAJOR`]. While the major version is 0, the minor version must match too. Every
//!   descriptor, item and table starts with its own `size` in bytes, so a later minor version can
//!   append fields: Einheit reads a shorter table up to its size and treats a missing function as
//!   absent.
//! - **Status codes.** A call that can fail returns an [`EhStatus`] and reports a message through
//!   the [`EhError`] it was given. Nothing unwinds across the boundary: a plugin catches its own
//!   panics or exceptions.
//! - **Views in, sinks out.** Pointers a plugin receives (a model, a progress report, a solution)
//!   are valid until the call returns, and the plugin keeps none of them. Results go back through
//!   sinks Einheit provides ([`EhSolutionSink`]); no memory is freed on the other side of the
//!   boundary.
//! - **State.** An item creates its own state for each use (`create`) and frees it (`destroy`).
//!   Observers and controllers may be called from several threads at once; a backend's state is
//!   used by one thread at a time.
//! - **Strings** are UTF-8 and not NUL-terminated ([`EhStr`]).
//!
//! The C header `include/einheit_plugin.h` is generated from this module.

#![warn(missing_docs)]

use core::ffi::c_void;

/// The ABI major version. A plugin built for another major version is refused at load.
pub const EH_ABI_MAJOR: u32 = 0;
/// The ABI minor version. While [`EH_ABI_MAJOR`] is 0, a plugin must match it exactly.
pub const EH_ABI_MINOR: u32 = 6;

/// The name of the function every plugin library exports.
pub const EH_ENTRY_SYMBOL: &str = "einheit_plugin_entry";

/// The function every plugin exports as [`EH_ENTRY_SYMBOL`]. It returns a descriptor that stays
/// valid while the library is loaded, and the same descriptor on every call.
pub type EhEntry = unsafe extern "C" fn() -> *const EhPlugin;

/// The outcome of a call that can fail.
pub type EhStatus = i32;
/// The call succeeded.
pub const EH_OK: EhStatus = 0;
/// The call failed; the message went to the call's [`EhError`].
pub const EH_ERROR: EhStatus = 1;
/// An argument was out of range (a vector of the wrong length, a non-finite value).
pub const EH_INVALID: EhStatus = 2;

/// A controller's answer: let the solve go on.
pub const EH_CONTINUE: u32 = 0;
/// A controller's answer: stop the solve.
pub const EH_STOP: u32 = 1;

/// The item kind of an LP backend, whose table is an [`EhLpBackendTable`].
pub const EH_KIND_LP_BACKEND: &str = "lp-backend";
/// The item kind of an observer, whose table is an [`EhObserverTable`].
pub const EH_KIND_OBSERVER: &str = "observer";
/// The item kind of a controller, whose table is an [`EhControllerTable`].
pub const EH_KIND_CONTROLLER: &str = "controller";
/// The item kind of a dual pricer, whose table is an [`EhDualPricerTable`].
pub const EH_KIND_DUAL_PRICER: &str = "dual-pricer";
/// The item kind of a primal pricer, whose table is an [`EhPrimalPricerTable`].
pub const EH_KIND_PRIMAL_PRICER: &str = "primal-pricer";
/// The item kind of a ratio test, whose table is an [`EhRatioTestTable`].
pub const EH_KIND_RATIO_TEST: &str = "ratio-test";

/// A UTF-8 string that is not NUL-terminated. `ptr` may be null when `len` is 0.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhStr {
    /// The first byte.
    pub ptr: *const u8,
    /// The length in bytes.
    pub len: usize,
}

impl EhStr {
    /// A string over `s`'s bytes. The `EhStr` borrows `s`: it is valid while `s` is.
    #[must_use]
    pub const fn new(s: &str) -> Self {
        Self {
            ptr: s.as_ptr(),
            len: s.len(),
        }
    }

    /// The empty string.
    pub const EMPTY: Self = Self {
        ptr: core::ptr::null(),
        len: 0,
    };
}

/// Where a failing call reports why. Einheit provides it; a plugin calls `set` at most once per
/// call with a message, which Einheit copies before `set` returns.
#[repr(C)]
#[derive(Debug)]
pub struct EhError {
    /// Einheit's own data, passed back to `set`.
    pub host: *mut c_void,
    /// Record the message.
    pub set: Option<unsafe extern "C" fn(host: *mut c_void, message: EhStr)>,
}

/// A value Einheit and a component of the same binary may hand each other without the C
/// representation, such as the model or the solution as Einheit's own types.
///
/// `token` is the address of a static in Einheit's binary. A component compiled into that binary
/// recognizes it and may read `value` as the native type the field documents. A component in a
/// loaded library has its own copy of that static at another address, so it never matches, and
/// it must ignore `value`. Einheit's own parts use this to read the model without a copy and to
/// return the solution with all its diagnostics.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhNative {
    /// The identity of the binary that filled `value`; null when there is no native value.
    pub token: *const c_void,
    /// The native value; meaningful only to a component whose own token equals `token`.
    pub value: *const c_void,
}

impl EhNative {
    /// No native value.
    pub const NONE: Self = Self {
        token: core::ptr::null(),
        value: core::ptr::null(),
    };
}

/// The type of a setting's values, and of an [`EhValue`].
pub type EhValueKind = u32;
/// `true` or `false`, in [`EhValue::boolean`].
pub const EH_VALUE_BOOL: EhValueKind = 0;
/// A signed integer, in [`EhValue::int`].
pub const EH_VALUE_INT: EhValueKind = 1;
/// A finite floating-point number, in [`EhValue::float`]; an integer is accepted for it too.
pub const EH_VALUE_FLOAT: EhValueKind = 2;
/// A string, in [`EhValue::string`].
pub const EH_VALUE_STR: EhValueKind = 3;
/// One of a setting's listed choices, in [`EhValue::string`]. Only a setting's kind is ever a
/// choice; its values are strings.
pub const EH_VALUE_CHOICE: EhValueKind = 4;

/// A setting's value. `kind` says which field holds it; the others are zero.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhValue {
    /// Which field holds the value: [`EH_VALUE_BOOL`], [`EH_VALUE_INT`], [`EH_VALUE_FLOAT`] or
    /// [`EH_VALUE_STR`].
    pub kind: EhValueKind,
    /// The value of a boolean: 0 or 1.
    pub boolean: u8,
    /// The value of an integer.
    pub int: i64,
    /// The value of a number.
    pub float: f64,
    /// The value of a string.
    pub string: EhStr,
}

/// One setting an item declares. A run sets it under the item's place in the configuration tree,
/// for a backend `lp.<plugin>.<item>.<key>`.
#[repr(C)]
#[derive(Debug)]
pub struct EhSettingSpec {
    /// This struct's size in bytes.
    pub size: usize,
    /// The key: lower-case ASCII letters, digits, `-` and `_`, starting with a letter.
    pub key: EhStr,
    /// One sentence on what the setting does.
    pub help: EhStr,
    /// The type of its values; [`EH_VALUE_CHOICE`] for one of `choices`.
    pub kind: EhValueKind,
    /// The accepted strings when `kind` is [`EH_VALUE_CHOICE`].
    pub choices: *const EhStr,
    /// The number of `choices`.
    pub n_choices: usize,
    /// The value when nothing sets it. A choice's default is a string.
    pub default_value: EhValue,
}

/// One configured setting, as an item's `create` receives it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhConfigEntry {
    /// The setting's key.
    pub key: EhStr,
    /// Its value: the declared default unless the run set it.
    pub value: EhValue,
}

/// An item's settings, every declared key present.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhConfig {
    /// The settings.
    pub entries: *const EhConfigEntry,
    /// The number of `entries`.
    pub len: usize,
}

/// What [`EH_ENTRY_SYMBOL`] returns: a plugin's identity and items.
#[repr(C)]
#[derive(Debug)]
pub struct EhPlugin {
    /// This struct's size in bytes.
    pub size: usize,
    /// The ABI major version the plugin was built for: [`EH_ABI_MAJOR`].
    pub abi_major: u32,
    /// The ABI minor version the plugin was built for: [`EH_ABI_MINOR`].
    pub abi_minor: u32,
    /// The plugin's name, which qualifies every item it has (`<plugin>.<item>`). Lower-case ASCII
    /// letters, digits, `-` and `_`, starting with a letter.
    pub name: EhStr,
    /// The plugin's version, reported beside every solve it takes part in.
    pub version: EhStr,
    /// The plugin's items.
    pub items: *const EhItem,
    /// The number of `items`.
    pub n_items: usize,
}

/// One item of a plugin: a component Einheit can select by name.
#[repr(C)]
#[derive(Debug)]
pub struct EhItem {
    /// This struct's size in bytes.
    pub size: usize,
    /// The item's kind, e.g. [`EH_KIND_LP_BACKEND`]. It says what `table` points to.
    pub kind: EhStr,
    /// The item's name within the plugin. Same characters as a plugin name.
    pub name: EhStr,
    /// The plugin's own data for this item, passed to the table's `create`.
    pub data: *const c_void,
    /// The function table for `kind`.
    pub table: *const c_void,
    /// The settings the item declares.
    pub settings: *const EhSettingSpec,
    /// The number of `settings`.
    pub n_settings: usize,
}

/// What an item's `create` has: the item's data, its settings, where to write the new state, and
/// where to report an error. The tables spell this type out in their `create` fields, because the
/// header generator writes a nullable function pointer only for an inline `Option<fn>`; the two
/// are the same type.
pub type EhCreate = unsafe extern "C" fn(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus;

/// Free a state `create` made.
pub type EhDestroy = unsafe extern "C" fn(state: *mut c_void);

/// The sense of a model's objective.
pub type EhSense = u32;
/// Minimize the objective.
pub const EH_MINIMIZE: EhSense = 0;
/// Maximize the objective.
pub const EH_MAXIMIZE: EhSense = 1;

/// A column's type.
pub type EhColType = u8;
/// A real-valued column.
pub const EH_COL_CONTINUOUS: EhColType = 0;
/// An integer column.
pub const EH_COL_INTEGER: EhColType = 1;
/// A binary column: integer with the box `[0, 1]`.
pub const EH_COL_BINARY: EhColType = 2;

/// A linear program: minimize or maximize `obj · x + obj_offset` subject to
/// `row_lower <= A x <= row_upper` and `col_lower <= x <= col_upper`. Infinite bounds are IEEE
/// infinities. `A` is stored by column: column `j`'s entries are `row_idx[k]`, `val[k]` for `k` in
/// `col_ptr[j] .. col_ptr[j + 1]`.
#[repr(C)]
#[derive(Debug)]
pub struct EhLp {
    /// This struct's size in bytes.
    pub size: usize,
    /// The model's name; may be empty.
    pub name: EhStr,
    /// [`EH_MINIMIZE`] or [`EH_MAXIMIZE`].
    pub sense: EhSense,
    /// The number of rows.
    pub n_rows: usize,
    /// The number of columns.
    pub n_cols: usize,
    /// The number of nonzeros in `A`: `col_ptr[n_cols]`.
    pub nnz: usize,
    /// The objective's constant term.
    pub obj_offset: f64,
    /// The objective, `n_cols` entries.
    pub obj: *const f64,
    /// Where each column starts in `row_idx` and `val`, `n_cols + 1` entries.
    pub col_ptr: *const usize,
    /// The row of each nonzero, `nnz` entries.
    pub row_idx: *const usize,
    /// The value of each nonzero, `nnz` entries.
    pub val: *const f64,
    /// Column lower bounds, `n_cols` entries.
    pub col_lower: *const f64,
    /// Column upper bounds, `n_cols` entries.
    pub col_upper: *const f64,
    /// Row lower bounds, `n_rows` entries.
    pub row_lower: *const f64,
    /// Row upper bounds, `n_rows` entries.
    pub row_upper: *const f64,
    /// Column types ([`EH_COL_CONTINUOUS`], …), `n_cols` entries.
    pub col_type: *const EhColType,
    /// For a component of Einheit's binary: the model as `einheit::Model`.
    pub native: EhNative,
}

/// A solve's outcome.
pub type EhSolveStatus = u32;
/// Solved to optimality.
pub const EH_STATUS_OPTIMAL: EhSolveStatus = 0;
/// The model has no feasible point.
pub const EH_STATUS_INFEASIBLE: EhSolveStatus = 1;
/// The objective is unbounded.
pub const EH_STATUS_UNBOUNDED: EhSolveStatus = 2;
/// The solve stopped before it concluded; the stop reason says why.
pub const EH_STATUS_STOPPED: EhSolveStatus = 3;

/// Why a solve stopped.
pub type EhStopReason = u32;
/// It concluded: optimal, infeasible or unbounded.
pub const EH_STOP_CONCLUDED: EhStopReason = 0;
/// It reached its iteration limit.
pub const EH_STOP_ITERATION_LIMIT: EhStopReason = 1;
/// It reached its time limit.
pub const EH_STOP_TIME_LIMIT: EhStopReason = 2;
/// A controller stopped it.
pub const EH_STOP_CONTROLLER: EhStopReason = 3;
/// It stopped for a numerical reason.
pub const EH_STOP_NUMERICAL: EhStopReason = 4;
/// It stopped for another reason.
pub const EH_STOP_OTHER: EhStopReason = 5;

/// A solution, as an observer sees it at the end of a solve.
#[repr(C)]
#[derive(Debug)]
pub struct EhSolution {
    /// This struct's size in bytes.
    pub size: usize,
    /// The outcome.
    pub status: EhSolveStatus,
    /// Why the solve stopped.
    pub stop_reason: EhStopReason,
    /// The objective value.
    pub objective: f64,
    /// The primal point, `n_x` entries; null when there is none.
    pub x: *const f64,
    /// The number of entries of `x`.
    pub n_x: usize,
    /// The row duals, `n_row_duals` entries; null when there are none.
    pub row_duals: *const f64,
    /// The number of entries of `row_duals`.
    pub n_row_duals: usize,
    /// The simplex iterations, or the backend's own count of steps.
    pub iterations: u64,
    /// For a component of Einheit's binary: the solution as `einheit::lp::Solution`.
    pub native: EhNative,
}

/// Where a backend writes its solution. Einheit provides it. A backend sets at least the status;
/// every setter copies its arguments before it returns.
#[repr(C)]
#[derive(Debug)]
pub struct EhSolutionSink {
    /// This struct's size in bytes.
    pub size: usize,
    /// Einheit's own data, passed back to every function.
    pub host: *mut c_void,
    /// The identity of Einheit's binary, as in [`EhNative::token`].
    pub token: *const c_void,
    /// Set the outcome and why the solve stopped.
    pub set_status:
        Option<unsafe extern "C" fn(host: *mut c_void, status: EhSolveStatus, stop: EhStopReason)>,
    /// Set the objective value.
    pub set_objective: Option<unsafe extern "C" fn(host: *mut c_void, objective: f64)>,
    /// Set the primal point. [`EH_INVALID`] unless `len` is the model's number of columns.
    pub set_x:
        Option<unsafe extern "C" fn(host: *mut c_void, x: *const f64, len: usize) -> EhStatus>,
    /// Set the row duals. [`EH_INVALID`] unless `len` is the model's number of rows.
    pub set_row_duals:
        Option<unsafe extern "C" fn(host: *mut c_void, duals: *const f64, len: usize) -> EhStatus>,
    /// Set the iteration count.
    pub set_iterations: Option<unsafe extern "C" fn(host: *mut c_void, iterations: u64)>,
    /// For a component of Einheit's binary only: hand over the whole solution as a boxed
    /// `einheit::lp::Solution`, which Einheit takes ownership of. A component in a loaded library
    /// never calls it.
    pub put_native: Option<unsafe extern "C" fn(host: *mut c_void, solution: *mut c_void)>,
}

/// The phase of a simplex solve a progress report comes from.
pub type EhPhase = u32;
/// Primal phase 1.
pub const EH_PHASE_PRIMAL_1: EhPhase = 0;
/// Primal phase 2.
pub const EH_PHASE_PRIMAL_2: EhPhase = 1;
/// Dual phase 1.
pub const EH_PHASE_DUAL_1: EhPhase = 2;
/// Dual phase 2.
pub const EH_PHASE_DUAL_2: EhPhase = 3;
/// A backend's own phase, outside the simplex.
pub const EH_PHASE_OTHER: EhPhase = 4;
/// The primal pass after dual phase 2 that removes shifted or perturbed costs.
pub const EH_PHASE_CLEANUP: EhPhase = 5;

/// What a progress report marks.
pub type EhProgressEvent = u32;
/// A refactorization of the basis.
pub const EH_EVENT_REFACTORIZATION: EhProgressEvent = 0;
/// The end of a phase.
pub const EH_EVENT_PHASE_END: EhProgressEvent = 1;
/// A backend's own periodic report.
pub const EH_EVENT_PERIODIC: EhProgressEvent = 2;

/// A progress report during an LP solve.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhProgress {
    /// This struct's size in bytes.
    pub size: usize,
    /// The phase.
    pub phase: EhPhase,
    /// What the report marks.
    pub event: EhProgressEvent,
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
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhSolveInfo {
    /// This struct's size in bytes.
    pub size: usize,
    /// The backend's qualified name.
    pub backend: EhStr,
    /// The model's number of rows.
    pub rows: usize,
    /// The model's number of columns.
    pub cols: usize,
    /// The model's number of nonzeros.
    pub nonzeros: usize,
}

/// A report from a search over many LPs, such as branch and bound.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhSearchEvent {
    /// This struct's size in bytes.
    pub size: usize,
    /// Nodes processed.
    pub nodes: u64,
    /// Open nodes.
    pub frontier: usize,
    /// 1 when `incumbent` holds a value.
    pub has_incumbent: u8,
    /// The best solution's objective.
    pub incumbent: f64,
    /// 1 when `dual_bound` holds a value.
    pub has_dual_bound: u8,
    /// The best proven bound.
    pub dual_bound: f64,
    /// 1 when `gap` holds a value.
    pub has_gap: u8,
    /// The relative gap.
    pub gap: f64,
    /// LP iterations so far.
    pub lp_iterations: u64,
    /// Seconds since the search started.
    pub elapsed: f64,
}

/// What a backend's `solve` is handed besides the model.
#[repr(C)]
#[derive(Debug)]
pub struct EhSolveCtx {
    /// This struct's size in bytes.
    pub size: usize,
    /// How many threads the backend may use, its own included.
    pub threads: usize,
    /// The run's time limit in seconds; infinite for none.
    pub time_limit: f64,
    /// The run's iteration limit; `u64::MAX` for none.
    pub iteration_limit: u64,
    /// Einheit's own data, passed back to `report`.
    pub host: *mut c_void,
    /// Report progress to the run's observers and ask its controllers whether to go on:
    /// [`EH_CONTINUE`] or [`EH_STOP`]. A backend that stops on [`EH_STOP`] reports
    /// [`EH_STOP_CONTROLLER`].
    pub report: Option<unsafe extern "C" fn(host: *mut c_void, progress: *const EhProgress) -> u32>,
    /// For a component of Einheit's binary: the run's options as `einheit::lp::Options`.
    pub native: EhNative,
}

/// The table of an [`EH_KIND_LP_BACKEND`] item: something that solves a whole LP.
#[repr(C)]
#[derive(Debug)]
pub struct EhLpBackendTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// The tables of the built-in simplex's settings the backend reads, named as they sit under
    /// `lp.simplex` (e.g. `presolve` for `lp.simplex.presolve.*`); `*` for all. A run that sets
    /// anything else is refused while this backend is selected.
    pub reads: *const EhStr,
    /// The number of `reads`.
    pub n_reads: usize,
    /// Create a backend.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a backend.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// Solve `lp`, writing the solution to `out`.
    pub solve: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            lp: *const EhLp,
            ctx: *const EhSolveCtx,
            out: *mut EhSolutionSink,
            error: *mut EhError,
        ) -> EhStatus,
    >,
}

/// The table of an [`EH_KIND_OBSERVER`] item: something that watches solves. Every event is
/// optional.
#[repr(C)]
#[derive(Debug)]
pub struct EhObserverTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create an observer.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free an observer.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// A solve started.
    pub on_solve_start: Option<unsafe extern "C" fn(state: *mut c_void, info: *const EhSolveInfo)>,
    /// A progress report.
    pub on_progress: Option<unsafe extern "C" fn(state: *mut c_void, progress: *const EhProgress)>,
    /// A solve ended.
    pub on_solve_end: Option<unsafe extern "C" fn(state: *mut c_void, solution: *const EhSolution)>,
    /// A search finished its root.
    pub on_root: Option<unsafe extern "C" fn(state: *mut c_void, event: *const EhSearchEvent)>,
    /// A search found a better solution.
    pub on_incumbent: Option<unsafe extern "C" fn(state: *mut c_void, event: *const EhSearchEvent)>,
    /// A search's periodic report.
    pub on_nodes: Option<unsafe extern "C" fn(state: *mut c_void, event: *const EhSearchEvent)>,
    /// A search ended.
    pub on_search_end:
        Option<unsafe extern "C" fn(state: *mut c_void, event: *const EhSearchEvent)>,
}

/// The table of an [`EH_KIND_CONTROLLER`] item: something that may stop a solve. A controller
/// can only stop; the solve then reports that it was stopped and by which controller.
#[repr(C)]
#[derive(Debug)]
pub struct EhControllerTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a controller.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a controller.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// Asked at each progress report of an LP solve: [`EH_CONTINUE`] or [`EH_STOP`].
    pub poll: Option<unsafe extern "C" fn(state: *mut c_void, progress: *const EhProgress) -> u32>,
    /// Asked at each periodic report of a search: [`EH_CONTINUE`] or [`EH_STOP`].
    pub poll_search:
        Option<unsafe extern "C" fn(state: *mut c_void, event: *const EhSearchEvent) -> u32>,
}

/// What a dual pricer asks the dual simplex to compute at each pivot: a bit set.
pub type EhPricerRequests = u32;
/// `τ = B⁻¹ρ`, the FTRAN of the leaving row's BTRAN image `ρ = B⁻ᵀe_r`: one extra FTRAN per pivot.
pub const EH_REQUEST_TAU: EhPricerRequests = 1;

/// A dual pricer's answer when no row may leave.
pub const EH_NO_ROW: usize = usize::MAX;

/// The rows a dual pricer chooses the leaving row from.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhLeavingView {
    /// This struct's size in bytes.
    pub size: usize,
    /// The number of basis rows.
    pub n_rows: usize,
    /// Per basis row, the primal infeasibility of its basic variable past the feasibility
    /// tolerance: `> 0` for a row that may leave, `0` for one that may not. `n_rows` entries.
    pub infeasibility: *const f64,
}

/// One dual pivot, as a dual pricer's `update` sees it. Every vector is indexed by basis row and
/// taken before the pivot.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhDualPivot {
    /// This struct's size in bytes.
    pub size: usize,
    /// The number of basis rows.
    pub n_rows: usize,
    /// The leaving row `r`.
    pub row: usize,
    /// The entering column `α = B⁻¹a_q`, `n_rows` entries; the pivot element is `column[row]`.
    pub column: *const f64,
    /// `‖ρ‖² = ‖B⁻ᵀe_r‖²`, exact.
    pub rho_norm2: f64,
    /// `τ = B⁻¹ρ`, `n_rows` entries, when the pricer requested [`EH_REQUEST_TAU`] and no
    /// refactorization intervened; null otherwise.
    pub tau: *const f64,
}

/// The table of an [`EH_KIND_DUAL_PRICER`] item: the dual simplex's leaving-row rule. Einheit
/// creates one per solve and calls it from one thread at a time: `start` once (or `resume` on a
/// warm-start handle's re-solve), `phase_start` as each dual phase begins, then `choose` for each
/// leaving row, `update` after each pivot and `refactorized` after each refactorization. A pick
/// that is not a row that may leave, or [`EH_NO_ROW`] while one exists, is replaced by the row
/// with the largest infeasibility. The pricer owns the whole choice: the dual simplex's
/// positive-edge preference applies to its own pricers only.
#[repr(C)]
#[derive(Debug)]
pub struct EhDualPricerTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a pricer.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a pricer.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// What the pricer needs computed at each pivot ([`EH_REQUEST_TAU`]); absent means nothing.
    pub requests: Option<unsafe extern "C" fn(state: *mut c_void) -> EhPricerRequests>,
    /// A solve over `n_rows` basis rows starts. Optional.
    pub start: Option<unsafe extern "C" fn(state: *mut c_void, n_rows: usize)>,
    /// Choose the leaving row: write its index, or [`EH_NO_ROW`], to `row`.
    pub choose: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            view: *const EhLeavingView,
            row: *mut usize,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// The pivot on the chosen row has been taken. Optional.
    pub update: Option<unsafe extern "C" fn(state: *mut c_void, pivot: *const EhDualPivot)>,
    /// A warm re-solve on a persistent warm-start handle continues with this state, left by the
    /// handle's previous solve, instead of calling `start`. `same_basis` is 1 when it enters on the
    /// basis that solve left on (weights kept for it are current), 0 when the basis was restored.
    /// Optional; absent, einheit calls `start`.
    pub resume: Option<unsafe extern "C" fn(state: *mut c_void, n_rows: usize, same_basis: u8)>,
    /// A dual phase starts: [`EH_PHASE_DUAL_1`] or [`EH_PHASE_DUAL_2`]. Optional.
    pub phase_start: Option<unsafe extern "C" fn(state: *mut c_void, phase: EhPhase)>,
    /// The basis was refactorized from scratch: the same basis, a fresh factorization. Optional.
    pub refactorized: Option<unsafe extern "C" fn(state: *mut c_void)>,
}

/// A primal pricer's answer when no variable may enter.
pub const EH_NO_VARIABLE: usize = usize::MAX;

/// The variables a primal pricer chooses the entering variable from.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhEnteringView {
    /// This struct's size in bytes.
    pub size: usize,
    /// The number of variables: the model's columns, then one logical per row.
    pub n_vars: usize,
    /// Per variable, its reduced cost when moving it would improve the objective, and `0` for a
    /// variable that may not enter (a basic one, one at the bound its reduced cost points to, one
    /// whose reduced cost is within the optimality tolerance). A negative entry enters by
    /// increasing, a positive one by decreasing. `n_vars` entries.
    pub reduced_cost: *const f64,
}

/// One primal pivot, as a primal pricer's `update` sees it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhPrimalPivot {
    /// This struct's size in bytes.
    pub size: usize,
    /// The number of variables.
    pub n_vars: usize,
    /// The variable that entered.
    pub entering: usize,
    /// The variable that left the basis, or [`EH_NO_VARIABLE`] when the entering variable moved
    /// to its other bound and the basis did not change.
    pub leaving: usize,
    /// The pivot element, the entering column's entry in the leaving row.
    pub pivot: f64,
    /// The pivot row `ρᵀa_j` for every variable `j`, `n_vars` entries, when the pricer requested
    /// it ([`EH_REQUEST_PIVOT_ROW`]); null otherwise.
    pub pivot_row: *const f64,
}

/// What a primal pricer asks the primal simplex to compute at each pivot: a bit set.
pub type EhPrimalRequests = u32;
/// The pivot row `ρᵀA` of the leaving row: one extra BTRAN and a row of products per pivot.
pub const EH_REQUEST_PIVOT_ROW: EhPrimalRequests = 1;

/// The table of an [`EH_KIND_PRIMAL_PRICER`] item: the primal simplex's entering-variable rule.
/// Einheit creates one per solve and calls it from one thread at a time: `start` once, `choose`
/// for each entering variable and `update` after each pivot. A pick whose view entry is `0`, or
/// [`EH_NO_VARIABLE`] while a variable may enter, is replaced by the variable with the largest
/// reduced cost. The direction follows the reduced cost's sign. After many degenerate pivots the
/// primal simplex takes the first variable that may enter instead of asking, so it terminates
/// whatever the pricer picks.
#[repr(C)]
#[derive(Debug)]
pub struct EhPrimalPricerTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a pricer.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a pricer.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// What the pricer needs computed at each pivot ([`EH_REQUEST_PIVOT_ROW`]); absent means
    /// nothing.
    pub requests: Option<unsafe extern "C" fn(state: *mut c_void) -> EhPrimalRequests>,
    /// A solve over `n_vars` variables starts. Optional.
    pub start: Option<unsafe extern "C" fn(state: *mut c_void, n_vars: usize)>,
    /// Choose the entering variable: write its index, or [`EH_NO_VARIABLE`], to `variable`.
    pub choose: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            view: *const EhEnteringView,
            variable: *mut usize,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// The pivot has been taken. Optional.
    pub update: Option<unsafe extern "C" fn(state: *mut c_void, pivot: *const EhPrimalPivot)>,
}

/// A ratio test's answer when the entering variable reaches its own other bound first: no row
/// leaves, and the variable moves to that bound.
pub const EH_RATIO_FLIP: usize = usize::MAX;
/// A ratio test's answer when nothing bounds the step: the model is unbounded along this edge.
pub const EH_RATIO_UNBOUNDED: usize = usize::MAX - 1;

/// The entering move a ratio test chooses the leaving row for. For basis row `i`, as the entering
/// variable moves by `t` in direction `dir`, the basic variable of row `i` moves by
/// `−dir·column[i]·t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EhRatioView {
    /// This struct's size in bytes.
    pub size: usize,
    /// The number of basis rows.
    pub n_rows: usize,
    /// The entering column `B⁻¹a_q`, `n_rows` entries.
    pub column: *const f64,
    /// The value of each row's basic variable, `n_rows` entries.
    pub basic_value: *const f64,
    /// The lower bound of each row's basic variable (`-inf` allowed), `n_rows` entries.
    pub basic_lower: *const f64,
    /// The upper bound of each row's basic variable (`+inf` allowed), `n_rows` entries.
    pub basic_upper: *const f64,
    /// `+1` when the entering variable increases, `−1` when it decreases.
    pub dir: f64,
    /// The step at which the entering variable reaches its own other bound (`+inf` when there is
    /// none).
    pub entering_flip: f64,
    /// The primal feasibility tolerance: a row whose motion `|column[i]|` is at most this does not
    /// block.
    pub feas_tol: f64,
}

/// The table of an [`EH_KIND_RATIO_TEST`] item: the primal simplex's leaving-row rule. Einheit
/// creates one per solve and calls it from one thread at a time: `choose` for each entering move,
/// `on_step` after each pivot that changed the basis, and `reset` as a phase starts and after each
/// refactorization. The ratio test chooses the row; einheit takes the step to that row's bound
/// (or to the entering variable's other bound for [`EH_RATIO_FLIP`]) and accepts it only when no
/// basic variable then passes its bound by more than the feasibility tolerance. A choice that
/// fails this, or is not a row that blocks, is replaced by the Harris two-pass test's.
#[repr(C)]
#[derive(Debug)]
pub struct EhRatioTestTable {
    /// This struct's size in bytes.
    pub size: usize,
    /// Create a ratio test.
    pub create: Option<
        unsafe extern "C" fn(
            data: *const c_void,
            config: *const EhConfig,
            state: *mut *mut c_void,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// Free a ratio test.
    pub destroy: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// Choose the leaving row: write its index, [`EH_RATIO_FLIP`] or [`EH_RATIO_UNBOUNDED`] to
    /// `choice`.
    pub choose: Option<
        unsafe extern "C" fn(
            state: *mut c_void,
            view: *const EhRatioView,
            choice: *mut usize,
            error: *mut EhError,
        ) -> EhStatus,
    >,
    /// A phase starts or the basis was refactorized. Optional.
    pub reset: Option<unsafe extern "C" fn(state: *mut c_void)>,
    /// A pivot that changed the basis was taken. Optional.
    pub on_step: Option<unsafe extern "C" fn(state: *mut c_void)>,
}

/// The size of `T` in bytes, as the `size` field of a descriptor, item or table states it.
#[must_use]
pub const fn size_of<T>() -> usize {
    core::mem::size_of::<T>()
}
