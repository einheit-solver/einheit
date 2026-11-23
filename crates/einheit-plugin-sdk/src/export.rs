//! The boundary: a [`Plugin`] turned into the C descriptor and function tables Einheit reads, and
//! Einheit's calls turned back into the safe traits. Every `unsafe` block of the SDK is here.
//!
//! Every function Einheit calls catches a panic before it can cross the boundary. A panic while
//! creating an item or solving becomes [`EH_ERROR`] with the panic's message; a panic in an
//! observer event or a controller poll is printed to standard error and the event is dropped,
//! since those calls have no way to fail.

#![allow(unsafe_code)]

use crate::abi::{
    EH_ABI_MAJOR, EH_ABI_MINOR, EH_CONTINUE, EH_ERROR, EH_INVALID, EH_KIND_CONTROLLER,
    EH_KIND_DUAL_PRICER, EH_KIND_LP_BACKEND, EH_KIND_OBSERVER, EH_KIND_PRIMAL_PRICER,
    EH_KIND_RATIO_TEST, EH_NO_ROW, EH_NO_VARIABLE, EH_OK, EH_RATIO_FLIP, EH_RATIO_UNBOUNDED,
    EH_REQUEST_PIVOT_ROW, EH_REQUEST_TAU, EH_STOP, EhConfig, EhControllerTable, EhDualPivot,
    EhDualPricerTable, EhEnteringView, EhError, EhItem, EhLeavingView, EhLp, EhLpBackendTable,
    EhObserverTable, EhPlugin, EhPricerRequests, EhPrimalPivot, EhPrimalPricerTable,
    EhPrimalRequests, EhProgress, EhRatioTestTable, EhRatioView, EhSearchEvent, EhSettingSpec,
    EhSolution, EhSolutionSink, EhSolveCtx, EhSolveInfo, EhStatus, EhStr, EhValue, size_of,
};
use crate::settings::{Config, Kind, Setting, Value};
use crate::views::{
    ColType, Control, LpView, Phase, Progress, ProgressEvent, SearchEvent, Sense, SolutionView,
    SolveInfo, Status, StopReason, native,
};
use crate::{
    Controller, DualPivot, DualPricer, Error, ItemKind, LpBackend, Observer, Plugin, PrimalPivot,
    PrimalPricer, RatioChoice, RatioTest, RatioView,
};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------------------------
// Reading what Einheit passes
// ---------------------------------------------------------------------------------------------

/// The string `s` points to, borrowed for `'a`; invalid UTF-8 is replaced.
///
/// # Safety
/// `s.ptr` points to `s.len` readable bytes that stay valid for `'a`, or `s.len` is 0.
unsafe fn str_of<'a>(s: EhStr) -> std::borrow::Cow<'a, str> {
    // SAFETY: the caller's contract, and `slice_of` handles the empty string.
    let bytes = unsafe { slice_of(s.ptr, s.len) }.unwrap_or(&[]);
    String::from_utf8_lossy(bytes)
}

/// The `len` values at `ptr`, borrowed for `'a`; `None` for a null pointer with a nonzero length.
///
/// # Safety
/// When `len` is nonzero, `ptr` points to `len` initialized values that stay valid and unchanged
/// for `'a`.
unsafe fn slice_of<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        Some(&[])
    } else if ptr.is_null() {
        None
    } else {
        // SAFETY: non-null, `len` initialized values valid for `'a`, by the caller's contract.
        Some(unsafe { std::slice::from_raw_parts(ptr, len) })
    }
}

/// The struct `ptr` points to, when it is non-null and at least as large as this SDK's version of
/// it.
///
/// # Safety
/// `ptr` is null or points to a `T` whose leading `size` field is initialized, valid for `'a`.
unsafe fn read_sized<'a, T>(ptr: *const T, size: impl FnOnce(&T) -> usize) -> Option<&'a T> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: non-null and valid for `'a` by the caller's contract.
    let value = unsafe { &*ptr };
    (size(value) >= size_of::<T>()).then_some(value)
}

/// Report `message` through `error`, if Einheit gave one.
///
/// # Safety
/// `error` is null or points to a valid [`EhError`].
unsafe fn report(error: *mut EhError, message: &str) {
    if error.is_null() {
        return;
    }
    // SAFETY: non-null and valid by the caller's contract.
    let error = unsafe { &*error };
    if let Some(set) = error.set {
        // SAFETY: Einheit's own function and data; it copies the message before returning.
        unsafe { set(error.host, EhStr::new(message)) };
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "a panic with no message".to_owned()
    }
}

fn value_of(v: &EhValue) -> Option<Value> {
    use crate::abi::{EH_VALUE_BOOL, EH_VALUE_FLOAT, EH_VALUE_INT, EH_VALUE_STR};
    Some(match v.kind {
        EH_VALUE_BOOL => Value::Bool(v.boolean != 0),
        EH_VALUE_INT => Value::Int(v.int),
        EH_VALUE_FLOAT => Value::Float(v.float),
        // SAFETY: Einheit's strings are valid for the call that passed them, which outlives this.
        EH_VALUE_STR => Value::Str(unsafe { str_of(v.string) }.into_owned()),
        _ => return None,
    })
}

/// The settings `config` holds.
///
/// # Safety
/// `config` is null or points to a valid [`EhConfig`] for the duration of the call.
unsafe fn config_of(config: *const EhConfig) -> Config {
    if config.is_null() {
        return Config::default();
    }
    // SAFETY: non-null and valid by the caller's contract.
    let config = unsafe { &*config };
    // SAFETY: `entries` holds `len` entries, valid for the call.
    let entries = unsafe { slice_of(config.entries, config.len) }.unwrap_or(&[]);
    Config::from_pairs(
        entries
            .iter()
            .filter_map(|e| {
                // SAFETY: the key is valid for the call.
                let key = unsafe { str_of(e.key) }.into_owned();
                value_of(&e.value).map(|v| (key, v))
            })
            .collect(),
    )
}

fn phase_of(code: u32) -> Phase {
    use crate::abi::{
        EH_PHASE_CLEANUP, EH_PHASE_DUAL_1, EH_PHASE_DUAL_2, EH_PHASE_PRIMAL_1, EH_PHASE_PRIMAL_2,
    };
    match code {
        EH_PHASE_CLEANUP => Phase::Cleanup,
        EH_PHASE_PRIMAL_1 => Phase::PrimalPhase1,
        EH_PHASE_PRIMAL_2 => Phase::PrimalPhase2,
        EH_PHASE_DUAL_1 => Phase::DualPhase1,
        EH_PHASE_DUAL_2 => Phase::DualPhase2,
        _ => Phase::Other,
    }
}

fn phase_code(phase: Phase) -> u32 {
    use crate::abi::{
        EH_PHASE_CLEANUP, EH_PHASE_DUAL_1, EH_PHASE_DUAL_2, EH_PHASE_OTHER, EH_PHASE_PRIMAL_1,
        EH_PHASE_PRIMAL_2,
    };
    match phase {
        Phase::Cleanup => EH_PHASE_CLEANUP,
        Phase::PrimalPhase1 => EH_PHASE_PRIMAL_1,
        Phase::PrimalPhase2 => EH_PHASE_PRIMAL_2,
        Phase::DualPhase1 => EH_PHASE_DUAL_1,
        Phase::DualPhase2 => EH_PHASE_DUAL_2,
        Phase::Other => EH_PHASE_OTHER,
    }
}

fn event_of(code: u32) -> ProgressEvent {
    use crate::abi::{EH_EVENT_PHASE_END, EH_EVENT_REFACTORIZATION};
    match code {
        EH_EVENT_REFACTORIZATION => ProgressEvent::Refactorization,
        EH_EVENT_PHASE_END => ProgressEvent::PhaseEnd,
        _ => ProgressEvent::Periodic,
    }
}

fn event_code(event: ProgressEvent) -> u32 {
    use crate::abi::{EH_EVENT_PERIODIC, EH_EVENT_PHASE_END, EH_EVENT_REFACTORIZATION};
    match event {
        ProgressEvent::Refactorization => EH_EVENT_REFACTORIZATION,
        ProgressEvent::PhaseEnd => EH_EVENT_PHASE_END,
        ProgressEvent::Periodic => EH_EVENT_PERIODIC,
    }
}

fn progress_of(p: &EhProgress) -> Progress {
    Progress {
        phase: phase_of(p.phase),
        event: event_of(p.event),
        iterations: p.iterations,
        objective: p.objective,
        primal_infeasibility: p.primal_infeasibility,
        dual_infeasibility: p.dual_infeasibility,
        elapsed: p.elapsed,
    }
}

fn search_of(e: &EhSearchEvent) -> SearchEvent {
    SearchEvent {
        nodes: e.nodes,
        frontier: e.frontier,
        incumbent: (e.has_incumbent != 0).then_some(e.incumbent),
        dual_bound: (e.has_dual_bound != 0).then_some(e.dual_bound),
        gap: (e.has_gap != 0).then_some(e.gap),
        lp_iterations: e.lp_iterations,
        elapsed: e.elapsed,
    }
}

fn status_of(code: u32) -> Status {
    use crate::abi::{EH_STATUS_INFEASIBLE, EH_STATUS_OPTIMAL, EH_STATUS_UNBOUNDED};
    match code {
        EH_STATUS_OPTIMAL => Status::Optimal,
        EH_STATUS_INFEASIBLE => Status::Infeasible,
        EH_STATUS_UNBOUNDED => Status::Unbounded,
        _ => Status::Stopped,
    }
}

fn status_code(status: Status) -> u32 {
    use crate::abi::{
        EH_STATUS_INFEASIBLE, EH_STATUS_OPTIMAL, EH_STATUS_STOPPED, EH_STATUS_UNBOUNDED,
    };
    match status {
        Status::Optimal => EH_STATUS_OPTIMAL,
        Status::Infeasible => EH_STATUS_INFEASIBLE,
        Status::Unbounded => EH_STATUS_UNBOUNDED,
        Status::Stopped => EH_STATUS_STOPPED,
    }
}

fn stop_of(code: u32) -> StopReason {
    use crate::abi::{
        EH_STOP_CONCLUDED, EH_STOP_CONTROLLER, EH_STOP_ITERATION_LIMIT, EH_STOP_NUMERICAL,
        EH_STOP_TIME_LIMIT,
    };
    match code {
        EH_STOP_CONCLUDED => StopReason::Concluded,
        EH_STOP_ITERATION_LIMIT => StopReason::IterationLimit,
        EH_STOP_TIME_LIMIT => StopReason::TimeLimit,
        EH_STOP_CONTROLLER => StopReason::Controller,
        EH_STOP_NUMERICAL => StopReason::Numerical,
        _ => StopReason::Other,
    }
}

fn stop_code(stop: StopReason) -> u32 {
    use crate::abi::{
        EH_STOP_CONCLUDED, EH_STOP_CONTROLLER, EH_STOP_ITERATION_LIMIT, EH_STOP_NUMERICAL,
        EH_STOP_OTHER, EH_STOP_TIME_LIMIT,
    };
    match stop {
        StopReason::Concluded => EH_STOP_CONCLUDED,
        StopReason::IterationLimit => EH_STOP_ITERATION_LIMIT,
        StopReason::TimeLimit => EH_STOP_TIME_LIMIT,
        StopReason::Controller => EH_STOP_CONTROLLER,
        StopReason::Numerical => EH_STOP_NUMERICAL,
        StopReason::Other => EH_STOP_OTHER,
    }
}

/// The model `lp` points to, borrowed for the call.
///
/// # Safety
/// `lp` is null or points to a valid [`EhLp`] whose arrays have the lengths its fields state,
/// valid and unchanged for `'a`.
unsafe fn lp_of<'a>(lp: *const EhLp) -> Result<LpView<'a>, Error> {
    // SAFETY: the caller's contract.
    let lp = unsafe { read_sized(lp, |l| l.size) }.ok_or("the model is missing or too small")?;
    let (m, n, nnz) = (lp.n_rows, lp.n_cols, lp.nnz);
    /// The `len` values at `ptr`, or an error naming the array.
    ///
    /// # Safety
    /// As [`slice_of`].
    unsafe fn array<'a, T>(ptr: *const T, len: usize, what: &str) -> Result<&'a [T], Error> {
        // SAFETY: the caller's contract.
        unsafe { slice_of(ptr, len) }.ok_or_else(|| format!("the model's {what} is missing").into())
    }
    // SAFETY: the caller's contract gives every array of the model its stated length.
    let col_ptr = unsafe { array(lp.col_ptr, n + 1, "col_ptr") }?;
    // SAFETY: as above.
    let codes = unsafe { array(lp.col_type, n, "col_type") }?;
    // SAFETY: as above.
    let obj = unsafe { array(lp.obj, n, "objective") }?;
    // SAFETY: as above.
    let row_idx = unsafe { array(lp.row_idx, nnz, "row_idx") }?;
    // SAFETY: as above.
    let val = unsafe { array(lp.val, nnz, "val") }?;
    // SAFETY: as above.
    let col_lower = unsafe { array(lp.col_lower, n, "col_lower") }?;
    // SAFETY: as above.
    let col_upper = unsafe { array(lp.col_upper, n, "col_upper") }?;
    // SAFETY: as above.
    let row_lower = unsafe { array(lp.row_lower, m, "row_lower") }?;
    // SAFETY: as above.
    let row_upper = unsafe { array(lp.row_upper, m, "row_upper") }?;
    // SAFETY: the name is valid for `'a`; a name that is not UTF-8 reads as empty.
    let name = unsafe { slice_of(lp.name.ptr, lp.name.len) }
        .and_then(|b| std::str::from_utf8(b).ok())
        .unwrap_or("");
    if col_ptr.first().copied() != Some(0) || col_ptr.last().copied() != Some(nnz) {
        return Err("the model's col_ptr does not span its nonzeros".into());
    }
    if codes.iter().any(|&c| c > crate::abi::EH_COL_BINARY) {
        return Err("the model has an unknown column type".into());
    }
    // SAFETY: `ColType` is `repr(u8)` with the ABI's codes as its discriminants, and every code
    // was checked to be one of them just above.
    let col_type = unsafe { std::slice::from_raw_parts(codes.as_ptr().cast::<ColType>(), n) };
    Ok(LpView {
        name,
        sense: if lp.sense == crate::abi::EH_MAXIMIZE {
            Sense::Maximize
        } else {
            Sense::Minimize
        },
        n_rows: m,
        n_cols: n,
        obj_offset: lp.obj_offset,
        obj,
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        col_type,
        native: lp.native,
    })
}

// ---------------------------------------------------------------------------------------------
// What a backend writes through and reports to
// ---------------------------------------------------------------------------------------------

/// What a backend's [`solve`](LpBackend::solve) can ask of the run besides the model: its limits,
/// its thread budget, and the run's observers and controllers.
pub struct SolveCtx<'a> {
    raw: &'a EhSolveCtx,
}

impl std::fmt::Debug for SolveCtx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SolveCtx")
            .field("threads", &self.threads())
            .field("time_limit", &self.time_limit())
            .field("iteration_limit", &self.iteration_limit())
            .finish_non_exhaustive()
    }
}

impl SolveCtx<'_> {
    /// How many threads the backend may use, its own included.
    #[must_use]
    pub fn threads(&self) -> usize {
        self.raw.threads.max(1)
    }

    /// The run's time limit in seconds, if it has one.
    #[must_use]
    pub fn time_limit(&self) -> Option<f64> {
        self.raw
            .time_limit
            .is_finite()
            .then_some(self.raw.time_limit)
    }

    /// The run's iteration limit, if it has one.
    #[must_use]
    pub fn iteration_limit(&self) -> Option<u64> {
        (self.raw.iteration_limit != u64::MAX).then_some(self.raw.iteration_limit)
    }

    /// Report `progress` to the run's observers and ask its controllers whether to go on. On
    /// [`Control::Stop`] the backend ends its solve with [`StopReason::Controller`].
    #[must_use]
    pub fn report(&self, progress: &Progress) -> Control {
        let Some(f) = self.raw.report else {
            return Control::Continue;
        };
        let p = EhProgress {
            size: size_of::<EhProgress>(),
            phase: phase_code(progress.phase),
            event: event_code(progress.event),
            iterations: progress.iterations,
            objective: progress.objective,
            primal_infeasibility: progress.primal_infeasibility,
            dual_infeasibility: progress.dual_infeasibility,
            elapsed: progress.elapsed,
        };
        // SAFETY: Einheit's own function and data; `p` lives across the call.
        if unsafe { f(self.raw.host, &p) } == EH_STOP {
            Control::Stop
        } else {
            Control::Continue
        }
    }

    /// The run's native options when `token` is the token of the binary that made this context;
    /// see [`EhNative`](crate::abi::EhNative). For Einheit's own parts.
    #[doc(hidden)]
    #[must_use]
    pub fn native(&self, token: *const c_void) -> Option<*const c_void> {
        native(self.raw.native, token)
    }
}

/// Where a backend writes its solution: at least the status. Every setter copies its arguments.
pub struct SolutionOut<'a> {
    raw: &'a mut EhSolutionSink,
    n_rows: usize,
    n_cols: usize,
}

impl std::fmt::Debug for SolutionOut<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SolutionOut")
            .field("n_rows", &self.n_rows)
            .field("n_cols", &self.n_cols)
            .finish_non_exhaustive()
    }
}

impl SolutionOut<'_> {
    /// The model's number of rows: the length [`set_row_duals`](Self::set_row_duals) takes.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The model's number of columns: the length [`set_x`](Self::set_x) takes.
    #[must_use]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Set the outcome and why the solve stopped.
    pub fn set_status(&mut self, status: Status, stop: StopReason) {
        if let Some(f) = self.raw.set_status {
            // SAFETY: Einheit's own function and data.
            unsafe { f(self.raw.host, status_code(status), stop_code(stop)) };
        }
    }

    /// Set the objective value.
    pub fn set_objective(&mut self, objective: f64) {
        if let Some(f) = self.raw.set_objective {
            // SAFETY: Einheit's own function and data.
            unsafe { f(self.raw.host, objective) };
        }
    }

    /// Set the primal point: one value per column.
    pub fn set_x(&mut self, x: &[f64]) -> Result<(), Error> {
        if x.len() != self.n_cols {
            return Err(format!("x has {} values for {} columns", x.len(), self.n_cols).into());
        }
        let Some(f) = self.raw.set_x else {
            return Ok(());
        };
        // SAFETY: Einheit's own function and data; `x` lives across the call.
        match unsafe { f(self.raw.host, x.as_ptr(), x.len()) } {
            EH_OK => Ok(()),
            _ => Err("Einheit refused the primal point".into()),
        }
    }

    /// Set the row duals: one value per row.
    pub fn set_row_duals(&mut self, duals: &[f64]) -> Result<(), Error> {
        if duals.len() != self.n_rows {
            return Err(format!("{} row duals for {} rows", duals.len(), self.n_rows).into());
        }
        let Some(f) = self.raw.set_row_duals else {
            return Ok(());
        };
        // SAFETY: Einheit's own function and data; `duals` lives across the call.
        match unsafe { f(self.raw.host, duals.as_ptr(), duals.len()) } {
            EH_OK => Ok(()),
            _ => Err("Einheit refused the row duals".into()),
        }
    }

    /// Set the iteration count.
    pub fn set_iterations(&mut self, iterations: u64) {
        if let Some(f) = self.raw.set_iterations {
            // SAFETY: Einheit's own function and data.
            unsafe { f(self.raw.host, iterations) };
        }
    }

    /// The token of the binary that made this sink; see [`EhNative`](crate::abi::EhNative). For Einheit's own parts.
    #[doc(hidden)]
    #[must_use]
    pub fn token(&self) -> *const c_void {
        self.raw.token
    }

    /// Hand Einheit the whole solution as its native type. For Einheit's own parts only, after
    /// they matched [`token`](Self::token).
    ///
    /// # Safety
    /// `solution` is a `Box<einheit::lp::Solution>` turned into a raw pointer by a component of the
    /// binary whose token this sink carries; Einheit takes ownership of it.
    #[doc(hidden)]
    pub unsafe fn put_native(&mut self, solution: *mut c_void) {
        if let Some(f) = self.raw.put_native {
            // SAFETY: the caller's contract.
            unsafe { f(self.raw.host, solution) };
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The function tables
// ---------------------------------------------------------------------------------------------

/// Create an item's state from its factory. `make` returns the boxed trait object.
///
/// # Safety
/// `state` and `error` come from Einheit and follow [`crate::abi::EhCreate`]'s contract.
unsafe fn create_with<T: ?Sized>(
    make: impl FnOnce() -> Result<Box<T>, Error>,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    if state.is_null() {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "no place for the new state") };
        return EH_INVALID;
    }
    match catch_unwind(AssertUnwindSafe(make)) {
        Ok(Ok(item)) => {
            // A double box: the outer box is a thin pointer, which fits in `void *`.
            let thin: Box<Box<T>> = Box::new(item);
            // SAFETY: `state` is non-null and writable by the contract.
            unsafe { *state = Box::into_raw(thin).cast::<c_void>() };
            EH_OK
        }
        Ok(Err(e)) => {
            // SAFETY: `error` is Einheit's.
            unsafe { report(error, e.message()) };
            EH_ERROR
        }
        Err(panic) => {
            // SAFETY: `error` is Einheit's.
            unsafe { report(error, &panic_message(&*panic)) };
            EH_ERROR
        }
    }
}

/// Free a state [`create_with`] made.
///
/// # Safety
/// `state` is null or a pointer `create_with::<T>` wrote and nothing has freed.
unsafe fn destroy_as<T: ?Sized>(state: *mut c_void) {
    if !state.is_null() {
        // SAFETY: made by `Box::into_raw` of a `Box<Box<T>>` in `create_with`, freed only here.
        drop(unsafe { Box::from_raw(state.cast::<Box<T>>()) });
    }
}

/// The item behind `state`, borrowed for the call.
///
/// # Safety
/// `state` is a live pointer `create_with::<T>` wrote.
unsafe fn item<'a, T: ?Sized>(state: *mut c_void) -> &'a T {
    // SAFETY: the caller's contract.
    unsafe { &*state.cast::<Box<T>>() }
}

/// Run an event on a shared item, printing a panic instead of letting it cross the boundary.
fn guarded(what: &str, f: impl FnOnce()) {
    if let Err(panic) = catch_unwind(AssertUnwindSafe(f)) {
        eprintln!(
            "einheit plugin: {what} panicked: {}",
            panic_message(&*panic)
        );
    }
}

unsafe extern "C" fn observer_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: `data` is this item's `ItemData`, made by `Descriptor::build` and kept alive by it.
    let Some(ItemData::Observer(factory)) = (unsafe { data.cast::<ItemData>().as_ref() }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "not an observer's data") };
        return EH_INVALID;
    };
    // SAFETY: `config` is Einheit's, valid for the call.
    let config = unsafe { config_of(config) };
    // SAFETY: `state` and `error` are Einheit's.
    unsafe { create_with::<dyn Observer>(|| factory(&config), state, error) }
}

unsafe extern "C" fn observer_destroy(state: *mut c_void) {
    // SAFETY: Einheit frees each observer it created once.
    unsafe { destroy_as::<dyn Observer>(state) };
}

unsafe extern "C" fn observer_solve_start(state: *mut c_void, info: *const EhSolveInfo) {
    // SAFETY: Einheit passes a live observer and a valid report.
    let (o, Some(i)) = (unsafe { item::<dyn Observer>(state) }, unsafe {
        read_sized(info, |i| i.size)
    }) else {
        return;
    };
    // SAFETY: the backend's name is valid for the call.
    let backend = unsafe { str_of(i.backend) };
    let info = SolveInfo {
        backend: &backend,
        rows: i.rows,
        cols: i.cols,
        nonzeros: i.nonzeros,
    };
    guarded("an observer's on_solve_start", || o.on_solve_start(&info));
}

unsafe extern "C" fn observer_progress(state: *mut c_void, progress: *const EhProgress) {
    // SAFETY: Einheit passes a live observer and a valid report.
    let (o, Some(p)) = (unsafe { item::<dyn Observer>(state) }, unsafe {
        read_sized(progress, |p| p.size)
    }) else {
        return;
    };
    let p = progress_of(p);
    guarded("an observer's on_progress", || o.on_progress(&p));
}

unsafe extern "C" fn observer_solve_end(state: *mut c_void, solution: *const EhSolution) {
    // SAFETY: Einheit passes a live observer and a valid solution.
    let (o, Some(s)) = (unsafe { item::<dyn Observer>(state) }, unsafe {
        read_sized(solution, |s| s.size)
    }) else {
        return;
    };
    // SAFETY: the arrays have the stated lengths and are valid for the call.
    let x = unsafe { slice_of(s.x, s.n_x) }.unwrap_or(&[]);
    // SAFETY: as above.
    let row_duals = unsafe { slice_of(s.row_duals, s.n_row_duals) }.unwrap_or(&[]);
    let view = SolutionView {
        status: status_of(s.status),
        stop_reason: stop_of(s.stop_reason),
        objective: s.objective,
        x,
        row_duals,
        iterations: s.iterations,
    };
    guarded("an observer's on_solve_end", || o.on_solve_end(&view));
}

macro_rules! search_event_fn {
    ($name:ident, $method:ident) => {
        unsafe extern "C" fn $name(state: *mut c_void, event: *const EhSearchEvent) {
            // SAFETY: Einheit passes a live observer and a valid event.
            let (o, Some(e)) = (unsafe { item::<dyn Observer>(state) }, unsafe {
                read_sized(event, |e| e.size)
            }) else {
                return;
            };
            let e = search_of(e);
            guarded(concat!("an observer's ", stringify!($method)), || {
                o.$method(&e)
            });
        }
    };
}

search_event_fn!(observer_root, on_root);
search_event_fn!(observer_incumbent, on_incumbent);
search_event_fn!(observer_nodes, on_nodes);
search_event_fn!(observer_search_end, on_search_end);

static OBSERVER_TABLE: EhObserverTable = EhObserverTable {
    size: size_of::<EhObserverTable>(),
    create: Some(observer_create),
    destroy: Some(observer_destroy),
    on_solve_start: Some(observer_solve_start),
    on_progress: Some(observer_progress),
    on_solve_end: Some(observer_solve_end),
    on_root: Some(observer_root),
    on_incumbent: Some(observer_incumbent),
    on_nodes: Some(observer_nodes),
    on_search_end: Some(observer_search_end),
};

unsafe extern "C" fn controller_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: `data` is this item's `ItemData`, kept alive by its descriptor.
    let Some(ItemData::Controller(factory)) = (unsafe { data.cast::<ItemData>().as_ref() }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "not a controller's data") };
        return EH_INVALID;
    };
    // SAFETY: `config` is Einheit's, valid for the call.
    let config = unsafe { config_of(config) };
    // SAFETY: `state` and `error` are Einheit's.
    unsafe { create_with::<dyn Controller>(|| factory(&config), state, error) }
}

unsafe extern "C" fn controller_destroy(state: *mut c_void) {
    // SAFETY: Einheit frees each controller it created once.
    unsafe { destroy_as::<dyn Controller>(state) };
}

fn control_code(control: Control) -> u32 {
    match control {
        Control::Continue => EH_CONTINUE,
        Control::Stop => EH_STOP,
    }
}

unsafe extern "C" fn controller_poll(state: *mut c_void, progress: *const EhProgress) -> u32 {
    // SAFETY: Einheit passes a live controller and a valid report.
    let (c, Some(p)) = (unsafe { item::<dyn Controller>(state) }, unsafe {
        read_sized(progress, |p| p.size)
    }) else {
        return EH_CONTINUE;
    };
    let p = progress_of(p);
    let mut answer = Control::Continue;
    guarded("a controller's poll", || answer = c.poll(&p));
    control_code(answer)
}

unsafe extern "C" fn controller_poll_search(
    state: *mut c_void,
    event: *const EhSearchEvent,
) -> u32 {
    // SAFETY: Einheit passes a live controller and a valid event.
    let (c, Some(e)) = (unsafe { item::<dyn Controller>(state) }, unsafe {
        read_sized(event, |e| e.size)
    }) else {
        return EH_CONTINUE;
    };
    let e = search_of(e);
    let mut answer = Control::Continue;
    guarded("a controller's poll_search", || answer = c.poll_search(&e));
    control_code(answer)
}

static CONTROLLER_TABLE: EhControllerTable = EhControllerTable {
    size: size_of::<EhControllerTable>(),
    create: Some(controller_create),
    destroy: Some(controller_destroy),
    poll: Some(controller_poll),
    poll_search: Some(controller_poll_search),
};

unsafe extern "C" fn backend_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: `data` is this item's `ItemData`, kept alive by its descriptor.
    let Some(ItemData::LpBackend(factory)) = (unsafe { data.cast::<ItemData>().as_ref() }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "not a backend's data") };
        return EH_INVALID;
    };
    // SAFETY: `config` is Einheit's, valid for the call.
    let config = unsafe { config_of(config) };
    // SAFETY: `state` and `error` are Einheit's.
    unsafe { create_with::<dyn LpBackend>(|| factory(&config), state, error) }
}

unsafe extern "C" fn backend_destroy(state: *mut c_void) {
    // SAFETY: Einheit frees each backend it created once.
    unsafe { destroy_as::<dyn LpBackend>(state) };
}

unsafe extern "C" fn backend_solve(
    state: *mut c_void,
    lp: *const EhLp,
    ctx: *const EhSolveCtx,
    out: *mut EhSolutionSink,
    error: *mut EhError,
) -> EhStatus {
    if state.is_null() || out.is_null() {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "solve was called without a backend or a sink") };
        return EH_INVALID;
    }
    // SAFETY: a backend's state is used by one thread at a time, so this is the only reference.
    let backend = unsafe { &mut **state.cast::<Box<dyn LpBackend>>() };
    // SAFETY: Einheit's model, valid and unchanged for the call.
    let view = match unsafe { lp_of(lp) } {
        Ok(view) => view,
        Err(e) => {
            // SAFETY: `error` is Einheit's.
            unsafe { report(error, e.message()) };
            return EH_INVALID;
        }
    };
    // SAFETY: Einheit's context, valid for the call.
    let Some(ctx) = (unsafe { read_sized(ctx, |c| c.size) }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "the solve context is missing or too small") };
        return EH_INVALID;
    };
    let ctx = SolveCtx { raw: ctx };
    let mut out = SolutionOut {
        // SAFETY: non-null, Einheit's, and not used elsewhere during the call.
        raw: unsafe { &mut *out },
        n_rows: view.n_rows,
        n_cols: view.n_cols,
    };
    match catch_unwind(AssertUnwindSafe(|| backend.solve(&view, &ctx, &mut out))) {
        Ok(Ok(())) => EH_OK,
        Ok(Err(e)) => {
            // SAFETY: `error` is Einheit's.
            unsafe { report(error, e.message()) };
            EH_ERROR
        }
        Err(panic) => {
            // SAFETY: `error` is Einheit's.
            unsafe { report(error, &panic_message(&*panic)) };
            EH_ERROR
        }
    }
}

unsafe extern "C" fn pricer_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: `data` is this item's `ItemData`, kept alive by its descriptor.
    let Some(ItemData::DualPricer(factory)) = (unsafe { data.cast::<ItemData>().as_ref() }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "not a dual pricer's data") };
        return EH_INVALID;
    };
    // SAFETY: `config` is Einheit's, valid for the call.
    let config = unsafe { config_of(config) };
    // SAFETY: `state` and `error` are Einheit's.
    unsafe { create_with::<dyn DualPricer>(|| factory(&config), state, error) }
}

unsafe extern "C" fn pricer_destroy(state: *mut c_void) {
    // SAFETY: Einheit frees each pricer it created once.
    unsafe { destroy_as::<dyn DualPricer>(state) };
}

/// The pricer behind `state`, mutably for the call.
///
/// # Safety
/// `state` is a live pointer `create_with::<dyn DualPricer>` wrote, used by one thread at a time.
unsafe fn pricer<'a>(state: *mut c_void) -> &'a mut dyn DualPricer {
    // SAFETY: the caller's contract; a pricer's state is used by one thread at a time, so this is
    // the only reference.
    unsafe { &mut **state.cast::<Box<dyn DualPricer>>() }
}

unsafe extern "C" fn pricer_requests(state: *mut c_void) -> EhPricerRequests {
    if state.is_null() {
        return 0;
    }
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { pricer(state) };
    match catch_unwind(AssertUnwindSafe(|| p.requests())) {
        Ok(r) => {
            if r.tau {
                EH_REQUEST_TAU
            } else {
                0
            }
        }
        Err(panic) => {
            eprintln!(
                "einheit plugin: a dual pricer's requests panicked: {}",
                panic_message(&*panic)
            );
            0
        }
    }
}

unsafe extern "C" fn pricer_start(state: *mut c_void, n_rows: usize) {
    if state.is_null() {
        return;
    }
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { pricer(state) };
    guarded("a dual pricer's start", || p.start(n_rows));
}

unsafe extern "C" fn pricer_choose(
    state: *mut c_void,
    view: *const EhLeavingView,
    row: *mut usize,
    error: *mut EhError,
) -> EhStatus {
    if state.is_null() || row.is_null() {
        // SAFETY: `error` is Einheit's.
        unsafe {
            report(
                error,
                "choose was called without a pricer or a place for the row",
            )
        };
        return EH_INVALID;
    }
    // SAFETY: Einheit's view, valid for the call.
    let Some(view) = (unsafe { read_sized(view, |v| v.size) }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "the leaving view is missing or too small") };
        return EH_INVALID;
    };
    // SAFETY: `infeasibility` holds `n_rows` values by the ABI's contract.
    let Some(infeasibility) = (unsafe { slice_of(view.infeasibility, view.n_rows) }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "the leaving view has no infeasibilities") };
        return EH_INVALID;
    };
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { pricer(state) };
    match catch_unwind(AssertUnwindSafe(|| p.choose_leaving(infeasibility))) {
        Ok(choice) => {
            // SAFETY: `row` is non-null and writable by the contract.
            unsafe { *row = choice.unwrap_or(EH_NO_ROW) };
            EH_OK
        }
        Err(panic) => {
            // SAFETY: `error` is Einheit's.
            unsafe { report(error, &panic_message(&*panic)) };
            EH_ERROR
        }
    }
}

unsafe extern "C" fn pricer_update(state: *mut c_void, pivot: *const EhDualPivot) {
    if state.is_null() {
        return;
    }
    // SAFETY: Einheit's pivot, valid for the call.
    let Some(pivot) = (unsafe { read_sized(pivot, |p| p.size) }) else {
        return;
    };
    // SAFETY: `column` holds `n_rows` values by the ABI's contract.
    let Some(column) = (unsafe { slice_of(pivot.column, pivot.n_rows) }) else {
        return;
    };
    // SAFETY: `tau` is null or holds `n_rows` values by the ABI's contract.
    let tau = unsafe { slice_of(pivot.tau, pivot.n_rows) };
    if pivot.row >= column.len() {
        return;
    }
    let view = DualPivot {
        row: pivot.row,
        column,
        rho_norm2: pivot.rho_norm2,
        tau,
    };
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { pricer(state) };
    guarded("a dual pricer's update", || p.update(&view));
}

unsafe extern "C" fn pricer_resume(state: *mut c_void, n_rows: usize, same_basis: u8) {
    if state.is_null() {
        return;
    }
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { pricer(state) };
    guarded("a dual pricer's resume", || {
        p.resume(n_rows, same_basis != 0)
    });
}

unsafe extern "C" fn pricer_phase_start(state: *mut c_void, phase: u32) {
    if state.is_null() {
        return;
    }
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { pricer(state) };
    guarded("a dual pricer's phase_start", || {
        p.phase_start(phase_of(phase))
    });
}

unsafe extern "C" fn pricer_refactorized(state: *mut c_void) {
    if state.is_null() {
        return;
    }
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { pricer(state) };
    guarded("a dual pricer's refactorized", || p.refactorized());
}

static PRICER_TABLE: EhDualPricerTable = EhDualPricerTable {
    size: size_of::<EhDualPricerTable>(),
    create: Some(pricer_create),
    destroy: Some(pricer_destroy),
    requests: Some(pricer_requests),
    start: Some(pricer_start),
    choose: Some(pricer_choose),
    update: Some(pricer_update),
    resume: Some(pricer_resume),
    phase_start: Some(pricer_phase_start),
    refactorized: Some(pricer_refactorized),
};

// ---------------------------------------------------------------------------------------------
// Primal pricers
// ---------------------------------------------------------------------------------------------

unsafe extern "C" fn primal_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: `data` is this item's `ItemData`, kept alive by its descriptor.
    let Some(ItemData::PrimalPricer(factory)) = (unsafe { data.cast::<ItemData>().as_ref() })
    else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "not a primal pricer's data") };
        return EH_INVALID;
    };
    // SAFETY: `config` is Einheit's, valid for the call.
    let config = unsafe { config_of(config) };
    // SAFETY: `state` and `error` are Einheit's.
    unsafe { create_with::<dyn PrimalPricer>(|| factory(&config), state, error) }
}

unsafe extern "C" fn primal_destroy(state: *mut c_void) {
    // SAFETY: Einheit frees each pricer it created once.
    unsafe { destroy_as::<dyn PrimalPricer>(state) };
}

/// The primal pricer behind `state`, mutably for the call.
///
/// # Safety
/// `state` is a live pointer `create_with::<dyn PrimalPricer>` wrote, used by one thread at a time.
unsafe fn primal<'a>(state: *mut c_void) -> &'a mut dyn PrimalPricer {
    // SAFETY: the caller's contract; a pricer's state is used by one thread at a time, so this is
    // the only reference.
    unsafe { &mut **state.cast::<Box<dyn PrimalPricer>>() }
}

unsafe extern "C" fn primal_requests(state: *mut c_void) -> EhPrimalRequests {
    if state.is_null() {
        return 0;
    }
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { primal(state) };
    match catch_unwind(AssertUnwindSafe(|| p.requests())) {
        Ok(r) => {
            if r.pivot_row {
                EH_REQUEST_PIVOT_ROW
            } else {
                0
            }
        }
        Err(panic) => {
            eprintln!(
                "einheit plugin: a primal pricer's requests panicked: {}",
                panic_message(&*panic)
            );
            0
        }
    }
}

unsafe extern "C" fn primal_start(state: *mut c_void, n_vars: usize) {
    if state.is_null() {
        return;
    }
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { primal(state) };
    guarded("a primal pricer's start", || p.start(n_vars));
}

unsafe extern "C" fn primal_choose(
    state: *mut c_void,
    view: *const EhEnteringView,
    variable: *mut usize,
    error: *mut EhError,
) -> EhStatus {
    if state.is_null() || variable.is_null() {
        // SAFETY: `error` is Einheit's.
        unsafe {
            report(
                error,
                "choose was called without a pricer or a place for the variable",
            )
        };
        return EH_INVALID;
    }
    // SAFETY: Einheit's view, valid for the call.
    let Some(view) = (unsafe { read_sized(view, |v| v.size) }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "the entering view is missing or too small") };
        return EH_INVALID;
    };
    // SAFETY: `reduced_cost` holds `n_vars` values by the ABI's contract.
    let Some(reduced_cost) = (unsafe { slice_of(view.reduced_cost, view.n_vars) }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "the entering view has no reduced costs") };
        return EH_INVALID;
    };
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { primal(state) };
    match catch_unwind(AssertUnwindSafe(|| p.choose_entering(reduced_cost))) {
        Ok(choice) => {
            // SAFETY: `variable` is non-null and writable by the contract.
            unsafe { *variable = choice.unwrap_or(EH_NO_VARIABLE) };
            EH_OK
        }
        Err(panic) => {
            // SAFETY: `error` is Einheit's.
            unsafe { report(error, &panic_message(&*panic)) };
            EH_ERROR
        }
    }
}

unsafe extern "C" fn primal_update(state: *mut c_void, pivot: *const EhPrimalPivot) {
    if state.is_null() {
        return;
    }
    // SAFETY: Einheit's pivot, valid for the call.
    let Some(pivot) = (unsafe { read_sized(pivot, |p| p.size) }) else {
        return;
    };
    // SAFETY: `pivot_row` is null or holds `n_vars` values by the ABI's contract.
    let pivot_row = unsafe { slice_of(pivot.pivot_row, pivot.n_vars) };
    let view = PrimalPivot {
        entering: pivot.entering,
        leaving: (pivot.leaving != EH_NO_VARIABLE).then_some(pivot.leaving),
        pivot: pivot.pivot,
        pivot_row,
    };
    // SAFETY: Einheit passes the state it created.
    let p = unsafe { primal(state) };
    guarded("a primal pricer's update", || p.update(&view));
}

static PRIMAL_PRICER_TABLE: EhPrimalPricerTable = EhPrimalPricerTable {
    size: size_of::<EhPrimalPricerTable>(),
    create: Some(primal_create),
    destroy: Some(primal_destroy),
    requests: Some(primal_requests),
    start: Some(primal_start),
    choose: Some(primal_choose),
    update: Some(primal_update),
};

// ---------------------------------------------------------------------------------------------
// Ratio tests
// ---------------------------------------------------------------------------------------------

unsafe extern "C" fn ratio_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: `data` is this item's `ItemData`, kept alive by its descriptor.
    let Some(ItemData::RatioTest(factory)) = (unsafe { data.cast::<ItemData>().as_ref() }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "not a ratio test's data") };
        return EH_INVALID;
    };
    // SAFETY: `config` is Einheit's, valid for the call.
    let config = unsafe { config_of(config) };
    // SAFETY: `state` and `error` are Einheit's.
    unsafe { create_with::<dyn RatioTest>(|| factory(&config), state, error) }
}

unsafe extern "C" fn ratio_destroy(state: *mut c_void) {
    // SAFETY: Einheit frees each ratio test it created once.
    unsafe { destroy_as::<dyn RatioTest>(state) };
}

/// The ratio test behind `state`, mutably for the call.
///
/// # Safety
/// `state` is a live pointer `create_with::<dyn RatioTest>` wrote, used by one thread at a time.
unsafe fn ratio<'a>(state: *mut c_void) -> &'a mut dyn RatioTest {
    // SAFETY: the caller's contract; a ratio test's state is used by one thread at a time, so
    // this is the only reference.
    unsafe { &mut **state.cast::<Box<dyn RatioTest>>() }
}

unsafe extern "C" fn ratio_choose(
    state: *mut c_void,
    view: *const EhRatioView,
    choice: *mut usize,
    error: *mut EhError,
) -> EhStatus {
    if state.is_null() || choice.is_null() {
        // SAFETY: `error` is Einheit's.
        unsafe {
            report(
                error,
                "choose was called without a ratio test or a place for the choice",
            )
        };
        return EH_INVALID;
    }
    // SAFETY: Einheit's view, valid for the call.
    let Some(view) = (unsafe { read_sized(view, |v| v.size) }) else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "the ratio view is missing or too small") };
        return EH_INVALID;
    };
    // SAFETY: each vector holds `n_rows` values by the ABI's contract.
    let vectors = unsafe {
        (
            slice_of(view.column, view.n_rows),
            slice_of(view.basic_value, view.n_rows),
            slice_of(view.basic_lower, view.n_rows),
            slice_of(view.basic_upper, view.n_rows),
        )
    };
    let (Some(column), Some(basic_value), Some(basic_lower), Some(basic_upper)) = vectors else {
        // SAFETY: `error` is Einheit's.
        unsafe { report(error, "the ratio view is missing a vector") };
        return EH_INVALID;
    };
    let view = RatioView {
        column,
        basic_value,
        basic_lower,
        basic_upper,
        dir: view.dir,
        entering_flip: view.entering_flip,
        feas_tol: view.feas_tol,
    };
    // SAFETY: Einheit passes the state it created.
    let r = unsafe { ratio(state) };
    match catch_unwind(AssertUnwindSafe(|| r.choose(&view))) {
        Ok(c) => {
            let code = match c {
                RatioChoice::Row(i) => i,
                RatioChoice::Flip => EH_RATIO_FLIP,
                RatioChoice::Unbounded => EH_RATIO_UNBOUNDED,
            };
            // SAFETY: `choice` is non-null and writable by the contract.
            unsafe { *choice = code };
            EH_OK
        }
        Err(panic) => {
            // SAFETY: `error` is Einheit's.
            unsafe { report(error, &panic_message(&*panic)) };
            EH_ERROR
        }
    }
}

unsafe extern "C" fn ratio_reset(state: *mut c_void) {
    if state.is_null() {
        return;
    }
    // SAFETY: Einheit passes the state it created.
    let r = unsafe { ratio(state) };
    guarded("a ratio test's reset", || r.reset());
}

unsafe extern "C" fn ratio_on_step(state: *mut c_void) {
    if state.is_null() {
        return;
    }
    // SAFETY: Einheit passes the state it created.
    let r = unsafe { ratio(state) };
    guarded("a ratio test's on_step", || r.on_step());
}

static RATIO_TEST_TABLE: EhRatioTestTable = EhRatioTestTable {
    size: size_of::<EhRatioTestTable>(),
    create: Some(ratio_create),
    destroy: Some(ratio_destroy),
    choose: Some(ratio_choose),
    reset: Some(ratio_reset),
    on_step: Some(ratio_on_step),
};

// ---------------------------------------------------------------------------------------------
// The descriptor
// ---------------------------------------------------------------------------------------------

/// What an item's `data` points to: its factory.
enum ItemData {
    Observer(crate::ObserverFactory),
    Controller(crate::ControllerFactory),
    LpBackend(crate::BackendFactory),
    DualPricer(crate::PricerFactory),
    PrimalPricer(crate::PrimalPricerFactory),
    RatioTest(crate::RatioTestFactory),
}

/// The function table and data of an item whose kind another crate defines.
pub(crate) struct ForeignParts {
    table: *const c_void,
    data: *const c_void,
}

impl Plugin {
    /// Add an item named `name` of a kind this crate does not define, such as a kind another
    /// crate's header declares: `table` is that kind's function table and `data` what its
    /// `create` receives as the item's data. A setting added after it belongs to it, as for any
    /// item. The crate that defines the kind wraps this in a safe builder; a plugin author does
    /// not call it.
    ///
    /// # Safety
    /// `table` points to a function table of the kind `kind` names, laid out as that kind's
    /// definition states with its `size` first, and `table` and `data` stay valid, unchanged,
    /// for the rest of the process. Einheit calls the table's functions as the kind's contract
    /// says, from the threads that contract allows.
    #[must_use]
    #[doc(hidden)]
    pub unsafe fn foreign_item(
        self,
        kind: &str,
        name: &str,
        table: *const c_void,
        data: *const c_void,
    ) -> Self {
        self.push(
            name,
            ItemKind::Foreign {
                kind: kind.to_owned(),
                parts: ForeignParts { table, data },
            },
        )
    }
}

/// The helpers a crate that defines an item kind outside this ABI uses to write that kind's
/// function tables: reading what Einheit passes, reporting an error, and keeping an item's state.
/// A plugin author never needs them.
#[doc(hidden)]
pub mod ffi {
    use super::{AssertUnwindSafe, Config, EhConfig, EhError, EhLp, EhStatus, Error, LpView};
    use std::ffi::c_void;

    /// The settings `config` holds.
    ///
    /// # Safety
    /// `config` is null or points to a valid [`EhConfig`] for the duration of the call.
    #[must_use]
    #[doc(hidden)]
    pub unsafe fn config(config: *const EhConfig) -> Config {
        // SAFETY: the caller's contract.
        unsafe { super::config_of(config) }
    }

    /// Report `message` through `error`, if Einheit gave one.
    ///
    /// # Safety
    /// `error` is null or points to a valid [`EhError`].
    #[doc(hidden)]
    pub unsafe fn report(error: *mut EhError, message: &str) {
        // SAFETY: the caller's contract.
        unsafe { super::report(error, message) };
    }

    /// The model `lp` points to, borrowed for `'a`.
    ///
    /// # Safety
    /// `lp` is null or points to a valid [`EhLp`] whose arrays have the lengths its fields
    /// state, valid and unchanged for `'a`.
    #[doc(hidden)]
    pub unsafe fn lp<'a>(lp: *const EhLp) -> Result<LpView<'a>, Error> {
        // SAFETY: the caller's contract.
        unsafe { super::lp_of(lp) }
    }

    /// The `len` values at `ptr`, borrowed for `'a`; `None` for a null pointer with a nonzero
    /// length.
    ///
    /// # Safety
    /// When `len` is nonzero, `ptr` points to `len` initialized values that stay valid and
    /// unchanged for `'a`.
    #[must_use]
    #[doc(hidden)]
    pub unsafe fn slice<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
        // SAFETY: the caller's contract.
        unsafe { super::slice_of(ptr, len) }
    }

    /// The struct `ptr` points to, when it is non-null and its leading size, read by `size`, is
    /// at least this build's size of `T`.
    ///
    /// # Safety
    /// `ptr` is null or points to a `T` whose leading `size` field is initialized, valid for `'a`.
    #[must_use]
    #[doc(hidden)]
    pub unsafe fn sized<'a, T>(ptr: *const T, size: impl FnOnce(&T) -> usize) -> Option<&'a T> {
        // SAFETY: the caller's contract.
        unsafe { super::read_sized(ptr, size) }
    }

    /// Create an item's state from `make`, writing it to `state`: [`EH_OK`](super::EH_OK), or
    /// an error status with the factory's error or panic reported through `error`.
    ///
    /// # Safety
    /// `state` and `error` come from Einheit and follow
    /// [`EhCreate`](crate::abi::EhCreate)'s contract.
    #[doc(hidden)]
    pub unsafe fn create<T: ?Sized>(
        make: impl FnOnce() -> Result<Box<T>, Error>,
        state: *mut *mut c_void,
        error: *mut EhError,
    ) -> EhStatus {
        // SAFETY: the caller's contract.
        unsafe { super::create_with(make, state, error) }
    }

    /// Free a state [`create`] made.
    ///
    /// # Safety
    /// `state` is null or a pointer `create::<T>` wrote that nothing has freed.
    #[doc(hidden)]
    pub unsafe fn destroy<T: ?Sized>(state: *mut c_void) {
        // SAFETY: the caller's contract.
        unsafe { super::destroy_as::<T>(state) };
    }

    /// The item behind `state`, borrowed for the call.
    ///
    /// # Safety
    /// `state` is a live pointer `create::<T>` wrote, and nothing else uses it mutably during
    /// `'a`.
    #[must_use]
    #[doc(hidden)]
    pub unsafe fn state<'a, T: ?Sized>(state: *mut c_void) -> &'a mut T {
        // SAFETY: the caller's contract; the outer box is never moved while the state lives.
        let outer: &'a mut Box<T> = unsafe { &mut *state.cast::<Box<T>>() };
        outer
    }

    /// Run `f`, turning its error or its panic into a status with the message reported through
    /// `error`.
    ///
    /// # Safety
    /// `error` is null or points to a valid [`EhError`].
    #[doc(hidden)]
    pub unsafe fn guard(error: *mut EhError, f: impl FnOnce() -> Result<(), Error>) -> EhStatus {
        match std::panic::catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(())) => super::EH_OK,
            Ok(Err(e)) => {
                // SAFETY: the caller's contract.
                unsafe { super::report(error, e.message()) };
                super::EH_ERROR
            }
            Err(panic) => {
                // SAFETY: the caller's contract.
                unsafe { super::report(error, &super::panic_message(&*panic)) };
                super::EH_ERROR
            }
        }
    }

    /// Run `f`, which cannot fail, printing a panic instead of letting it cross the boundary.
    pub fn quiet(what: &str, f: impl FnOnce()) {
        super::guarded(what, f);
    }
}

/// A plugin as the C descriptor. Built once per library into a static and never dropped, so every
/// allocation its pointers target is leaked as it is made: nothing it points into is ever moved or
/// freed after a pointer to it exists.
pub struct Descriptor {
    plugin: EhPlugin,
}

// SAFETY: a descriptor is immutable once built, and everything it points to is leaked (so lives for
// the process) and never written again, or is a `'static` table. The factories it points to are
// `Send + Sync`.
unsafe impl Send for Descriptor {}
// SAFETY: as above.
unsafe impl Sync for Descriptor {}

impl std::fmt::Debug for Descriptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Descriptor")
            .field("items", &self.plugin.n_items)
            .finish_non_exhaustive()
    }
}

/// `s` as a string that lives for the process.
fn leak_str(s: &str) -> EhStr {
    let s: &'static str = Box::leak(s.into());
    EhStr::new(s)
}

/// `v` as a slice that lives for the process.
fn leak_slice<T>(v: Vec<T>) -> &'static [T] {
    Box::leak(v.into_boxed_slice())
}

/// `settings` as the ABI's specs, leaked to live for the process.
fn specs_of(settings: &[Setting]) -> &'static [EhSettingSpec] {
    use crate::abi::{EH_VALUE_BOOL, EH_VALUE_CHOICE, EH_VALUE_FLOAT, EH_VALUE_INT, EH_VALUE_STR};
    let specs: Vec<EhSettingSpec> = settings
        .iter()
        .map(|s| {
            let (kind, list): (u32, &'static [EhStr]) = match &s.kind {
                Kind::Bool => (EH_VALUE_BOOL, &[]),
                Kind::Int => (EH_VALUE_INT, &[]),
                Kind::Float => (EH_VALUE_FLOAT, &[]),
                Kind::Str => (EH_VALUE_STR, &[]),
                Kind::Choice(c) => (
                    EH_VALUE_CHOICE,
                    leak_slice(c.iter().map(|c| leak_str(c)).collect()),
                ),
            };
            let mut default = EhValue {
                kind: EH_VALUE_BOOL,
                boolean: 0,
                int: 0,
                float: 0.0,
                string: EhStr::EMPTY,
            };
            match &s.default {
                Value::Bool(b) => default.boolean = u8::from(*b),
                Value::Int(i) => {
                    default.kind = EH_VALUE_INT;
                    default.int = *i;
                }
                Value::Float(f) => {
                    default.kind = EH_VALUE_FLOAT;
                    default.float = *f;
                }
                Value::Str(t) => {
                    default.kind = EH_VALUE_STR;
                    default.string = leak_str(t);
                }
            }
            EhSettingSpec {
                size: size_of::<EhSettingSpec>(),
                key: leak_str(&s.key),
                help: leak_str(&s.help),
                kind,
                choices: list.as_ptr(),
                n_choices: list.len(),
                default_value: default,
            }
        })
        .collect();
    leak_slice(specs)
}

impl Descriptor {
    fn build(plugin: Plugin) -> Self {
        let items: Vec<EhItem> = plugin
            .items
            .into_iter()
            .map(|item| {
                let specs = specs_of(&item.settings);
                if let ItemKind::Foreign { kind, parts } = item.kind {
                    return EhItem {
                        size: size_of::<EhItem>(),
                        kind: leak_str(&kind),
                        name: leak_str(&item.name),
                        data: parts.data,
                        table: parts.table,
                        settings: specs.as_ptr(),
                        n_settings: specs.len(),
                    };
                }
                let (kind, payload, table): (&str, ItemData, *const c_void) = match item.kind {
                    ItemKind::Observer(factory) => (
                        EH_KIND_OBSERVER,
                        ItemData::Observer(factory),
                        std::ptr::from_ref(&OBSERVER_TABLE).cast(),
                    ),
                    ItemKind::Controller(factory) => (
                        EH_KIND_CONTROLLER,
                        ItemData::Controller(factory),
                        std::ptr::from_ref(&CONTROLLER_TABLE).cast(),
                    ),
                    ItemKind::DualPricer(factory) => (
                        EH_KIND_DUAL_PRICER,
                        ItemData::DualPricer(factory),
                        std::ptr::from_ref(&PRICER_TABLE).cast(),
                    ),
                    ItemKind::PrimalPricer(factory) => (
                        EH_KIND_PRIMAL_PRICER,
                        ItemData::PrimalPricer(factory),
                        std::ptr::from_ref(&PRIMAL_PRICER_TABLE).cast(),
                    ),
                    ItemKind::RatioTest(factory) => (
                        EH_KIND_RATIO_TEST,
                        ItemData::RatioTest(factory),
                        std::ptr::from_ref(&RATIO_TEST_TABLE).cast(),
                    ),
                    ItemKind::LpBackend { reads, factory } => {
                        let reads = leak_slice(reads.iter().map(|t| leak_str(t)).collect());
                        let table: &'static EhLpBackendTable =
                            Box::leak(Box::new(EhLpBackendTable {
                                size: size_of::<EhLpBackendTable>(),
                                reads: reads.as_ptr(),
                                n_reads: reads.len(),
                                create: Some(backend_create),
                                destroy: Some(backend_destroy),
                                solve: Some(backend_solve),
                            }));
                        (
                            EH_KIND_LP_BACKEND,
                            ItemData::LpBackend(factory),
                            std::ptr::from_ref(table).cast(),
                        )
                    }
                    ItemKind::Foreign { .. } => unreachable!("returned above"),
                };
                let data: &'static ItemData = Box::leak(Box::new(payload));
                EhItem {
                    size: size_of::<EhItem>(),
                    kind: leak_str(kind),
                    name: leak_str(&item.name),
                    data: std::ptr::from_ref(data).cast(),
                    table,
                    settings: specs.as_ptr(),
                    n_settings: specs.len(),
                }
            })
            .collect();
        let items = leak_slice(items);

        Descriptor {
            plugin: EhPlugin {
                size: size_of::<EhPlugin>(),
                abi_major: EH_ABI_MAJOR,
                abi_minor: EH_ABI_MINOR,
                name: leak_str(&plugin.name),
                version: leak_str(&plugin.version),
                items: items.as_ptr(),
                n_items: items.len(),
            },
        }
    }
}

/// The descriptor of `plugin`, built now and kept for the rest of the process: for a program that
/// adds a plugin it builds at run time, whose items may capture data.
#[must_use]
pub fn leak(plugin: Plugin) -> *const EhPlugin {
    let descriptor: &'static Descriptor = Box::leak(Box::new(Descriptor::build(plugin)));
    &raw const descriptor.plugin
}

/// The descriptor in `cell`, built from `build()` on first use. What [`export_plugin!`] and
/// [`plugin_entry!`] expand to.
///
/// [`export_plugin!`]: crate::export_plugin
/// [`plugin_entry!`]: crate::plugin_entry
pub fn descriptor(cell: &'static OnceLock<Descriptor>, build: fn() -> Plugin) -> *const EhPlugin {
    let descriptor = cell.get_or_init(|| {
        catch_unwind(build).map_or_else(
            |panic| {
                eprintln!(
                    "einheit plugin: building the plugin panicked: {}",
                    panic_message(&*panic)
                );
                Descriptor::build(Plugin::new("", ""))
            },
            Descriptor::build,
        )
    });
    &raw const descriptor.plugin
}

/// The entry a plugin library exports: the descriptor of the one plugin
/// [`export_plugin!`](crate::export_plugin) registered in the library. Null when it registered
/// none or several, which the host refuses.
///
/// The SDK defines this symbol, not each plugin crate, so a program that links several plugin
/// crates holds one definition of it.
#[unsafe(no_mangle)]
pub extern "C" fn einheit_plugin_entry() -> *const EhPlugin {
    let mut linked = inventory::iter::<crate::Linked>.into_iter();
    match (linked.next(), linked.next()) {
        // SAFETY: the entry was made by `plugin_entry!` in `export_plugin!`, so it is this crate's
        // own entry function, which takes nothing and returns a descriptor this crate built.
        (Some(only), None) => unsafe { ((only.0)().function())() },
        _ => std::ptr::null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{EhConfigEntry, EhNative};

    #[test]
    fn column_type_codes_match_the_abi() {
        assert_eq!(ColType::Continuous as u8, crate::abi::EH_COL_CONTINUOUS);
        assert_eq!(ColType::Integer as u8, crate::abi::EH_COL_INTEGER);
        assert_eq!(ColType::Binary as u8, crate::abi::EH_COL_BINARY);
    }

    #[test]
    fn a_native_value_needs_the_same_token() {
        let marker = 0u8;
        let token = (&raw const marker).cast::<c_void>();
        let value = std::ptr::dangling::<c_void>();
        let n = EhNative { token, value };
        assert_eq!(native(n, token), Some(value));
        let other = 0u8;
        assert_eq!(native(n, (&raw const other).cast()), None);
        assert_eq!(native(EhNative::NONE, token), None);
    }

    // ---- The glue driven the way a host drives it: the test Miri runs. ----

    use crate::{Config as Cfg, Controller, LpBackend, Observer, Plugin, Setting};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEEN_ITERATIONS: AtomicU64 = AtomicU64::new(0);

    struct Count;
    impl Observer for Count {
        fn on_progress(&self, p: &Progress) {
            SEEN_ITERATIONS.store(p.iterations, Ordering::SeqCst);
        }
    }

    struct StopAfter(u64);
    impl Controller for StopAfter {
        fn poll(&self, p: &Progress) -> Control {
            if p.iterations >= self.0 {
                Control::Stop
            } else {
                Control::Continue
            }
        }
    }

    /// Writes `x_j = j` and the objective `sum(obj_j * j)`.
    struct Index;
    impl LpBackend for Index {
        fn solve(
            &mut self,
            lp: &LpView<'_>,
            ctx: &SolveCtx<'_>,
            out: &mut SolutionOut<'_>,
        ) -> Result<(), Error> {
            #[allow(clippy::cast_precision_loss)]
            let x: Vec<f64> = (0..lp.n_cols).map(|j| j as f64).collect();
            let objective = lp.obj.iter().zip(&x).map(|(c, v)| c * v).sum();
            let stop = ctx.report(&Progress {
                phase: Phase::Other,
                event: ProgressEvent::Periodic,
                iterations: 7,
                objective,
                primal_infeasibility: 0.0,
                dual_infeasibility: 0.0,
                elapsed: 0.0,
            });
            assert_eq!(stop, Control::Continue);
            out.set_x(&x)?;
            out.set_objective(objective);
            out.set_status(Status::Optimal, StopReason::Concluded);
            Ok(())
        }
    }

    fn glue_plugin() -> Plugin {
        Plugin::new("glue", "1.2.3")
            .observer("count", |_| Ok(Count))
            .controller("stop", |c: &Cfg| {
                Ok(StopAfter(
                    u64::try_from(c.int("after").unwrap_or(0)).unwrap_or(0),
                ))
            })
            .setting(Setting::int("after", 5, "Stop after this many iterations."))
            .setting(Setting::choice("mode", &["a", "b"], "a", "A choice."))
            .lp_backend("index", &["presolve"], |_| Ok(Index))
            .lp_backend("refuse", &[], |_| -> Result<Index, Error> {
                Err("no".into())
            })
    }

    static GLUE: OnceLock<Descriptor> = OnceLock::new();

    fn item<'a>(d: &'a EhPlugin, name: &str) -> &'a EhItem {
        // SAFETY: the SDK built `d`; its items array holds `n_items` items.
        let items = unsafe { std::slice::from_raw_parts(d.items, d.n_items) };
        items
            .iter()
            // SAFETY: the SDK's strings are valid for the descriptor's life.
            .find(|i| unsafe { str_of(i.name) } == name)
            .unwrap()
    }

    #[derive(Default)]
    struct Message(Option<String>);
    unsafe extern "C" fn set_message(host: *mut c_void, m: EhStr) {
        // SAFETY: `host` is the test's `Message`, `m` valid for the call.
        unsafe { (*host.cast::<Message>()).0 = Some(str_of(m).into_owned()) };
    }

    #[test]
    fn a_host_drives_every_item_through_its_table() {
        // SAFETY: `descriptor` returns a pointer into the static it fills.
        let d = unsafe { &*descriptor(&GLUE, glue_plugin) };
        assert_eq!((d.abi_major, d.abi_minor), (EH_ABI_MAJOR, EH_ABI_MINOR));
        // SAFETY: the SDK's strings are valid for the descriptor's life.
        assert_eq!(unsafe { str_of(d.name) }, "glue");
        assert_eq!(item(d, "stop").n_settings, 2);
        assert_eq!(item(d, "count").n_settings, 0);
        let key = EhStr::new("after");
        let entries = [EhConfigEntry {
            key,
            value: EhValue {
                kind: crate::abi::EH_VALUE_INT,
                boolean: 0,
                int: 3,
                float: 0.0,
                string: EhStr::EMPTY,
            },
        }];
        let config = EhConfig {
            entries: entries.as_ptr(),
            len: entries.len(),
        };
        let mut message = Message::default();
        let mut error = EhError {
            host: (&raw mut message).cast(),
            set: Some(set_message),
        };
        let progress = EhProgress {
            size: size_of::<EhProgress>(),
            phase: crate::abi::EH_PHASE_DUAL_2,
            event: crate::abi::EH_EVENT_REFACTORIZATION,
            iterations: 4,
            objective: 1.0,
            primal_infeasibility: 0.0,
            dual_infeasibility: 0.0,
            elapsed: 0.5,
        };

        // An observer: create, an event, destroy.
        let obs = item(d, "count");
        // SAFETY: an observer item's table is an `EhObserverTable`.
        let t = unsafe { &*obs.table.cast::<EhObserverTable>() };
        let mut state = std::ptr::null_mut();
        // SAFETY: the item's own function and data; every pointer outlives the call.
        let created = unsafe { t.create.unwrap()(obs.data, &config, &mut state, &mut error) };
        assert_eq!(created, EH_OK);
        // SAFETY: the state just created.
        unsafe { t.on_progress.unwrap()(state, &progress) };
        assert_eq!(SEEN_ITERATIONS.load(Ordering::SeqCst), 4);
        // SAFETY: freed once.
        unsafe { t.destroy.unwrap()(state) };

        // A controller reads its setting from the config.
        let ctl = item(d, "stop");
        // SAFETY: a controller item's table is an `EhControllerTable`.
        let t = unsafe { &*ctl.table.cast::<EhControllerTable>() };
        let mut state = std::ptr::null_mut();
        // SAFETY: as above.
        let created = unsafe { t.create.unwrap()(ctl.data, &config, &mut state, &mut error) };
        assert_eq!(created, EH_OK);
        // SAFETY: the state just created; 4 iterations is past `after = 3`.
        assert_eq!(unsafe { t.poll.unwrap()(state, &progress) }, EH_STOP);
        // SAFETY: freed once.
        unsafe { t.destroy.unwrap()(state) };

        // A backend: a refused create reports its message.
        let refuse = item(d, "refuse");
        // SAFETY: a backend item's table is an `EhLpBackendTable`.
        let t = unsafe { &*refuse.table.cast::<EhLpBackendTable>() };
        let mut state = std::ptr::null_mut();
        // SAFETY: as above.
        let created = unsafe { t.create.unwrap()(refuse.data, &config, &mut state, &mut error) };
        assert_eq!(created, EH_ERROR);
        assert_eq!(message.0.take().as_deref(), Some("no"));

        // A backend solves a 1x2 model and writes through the sink.
        let backend = item(d, "index");
        // SAFETY: as above.
        let t = unsafe { &*backend.table.cast::<EhLpBackendTable>() };
        // SAFETY: the reads list holds `n_reads` strings.
        let reads = unsafe { std::slice::from_raw_parts(t.reads, t.n_reads) };
        // SAFETY: valid for the descriptor's life.
        assert_eq!(unsafe { str_of(reads[0]) }, "presolve");
        let mut state = std::ptr::null_mut();
        // SAFETY: as above.
        let created = unsafe { t.create.unwrap()(backend.data, &config, &mut state, &mut error) };
        assert_eq!(created, EH_OK);
        let (obj, col_ptr, row_idx, val) = ([2.0, 3.0], [0usize, 1, 2], [0usize, 0], [1.0, 1.0]);
        let (lo, up, rlo, rup, types) = ([0.0; 2], [1.0; 2], [0.0], [2.0], [0u8; 2]);
        let lp = EhLp {
            size: size_of::<EhLp>(),
            name: EhStr::new("tiny"),
            sense: crate::abi::EH_MINIMIZE,
            n_rows: 1,
            n_cols: 2,
            nnz: 2,
            obj_offset: 0.0,
            obj: obj.as_ptr(),
            col_ptr: col_ptr.as_ptr(),
            row_idx: row_idx.as_ptr(),
            val: val.as_ptr(),
            col_lower: lo.as_ptr(),
            col_upper: up.as_ptr(),
            row_lower: rlo.as_ptr(),
            row_upper: rup.as_ptr(),
            col_type: types.as_ptr(),
            native: EhNative::NONE,
        };
        #[derive(Default)]
        struct Sink {
            status: Option<(u32, u32)>,
            objective: f64,
            x: Vec<f64>,
            reports: u64,
        }
        unsafe extern "C" fn st(h: *mut c_void, a: u32, b: u32) {
            // SAFETY: `h` is the test's `Sink`.
            unsafe { (*h.cast::<Sink>()).status = Some((a, b)) };
        }
        unsafe extern "C" fn ob(h: *mut c_void, v: f64) {
            // SAFETY: as above.
            unsafe { (*h.cast::<Sink>()).objective = v };
        }
        unsafe extern "C" fn xs(h: *mut c_void, x: *const f64, n: usize) -> i32 {
            // SAFETY: as above; `x` holds `n` values for the call.
            unsafe { (*h.cast::<Sink>()).x = std::slice::from_raw_parts(x, n).to_vec() };
            EH_OK
        }
        unsafe extern "C" fn rep(h: *mut c_void, p: *const EhProgress) -> u32 {
            // SAFETY: as above; `p` is valid for the call.
            unsafe { (*h.cast::<Sink>()).reports += (*p).iterations };
            EH_CONTINUE
        }
        let mut sink_state = Sink::default();
        let host = (&raw mut sink_state).cast::<c_void>();
        let mut sink = EhSolutionSink {
            size: size_of::<EhSolutionSink>(),
            host,
            token: std::ptr::null(),
            set_status: Some(st),
            set_objective: Some(ob),
            set_x: Some(xs),
            set_row_duals: None,
            set_iterations: None,
            put_native: None,
        };
        let ctx = EhSolveCtx {
            size: size_of::<EhSolveCtx>(),
            threads: 1,
            time_limit: f64::INFINITY,
            iteration_limit: u64::MAX,
            host,
            report: Some(rep),
            native: EhNative::NONE,
        };
        // SAFETY: the backend's own function and state; every pointer outlives the call.
        let status = unsafe { t.solve.unwrap()(state, &lp, &ctx, &mut sink, &mut error) };
        assert_eq!(status, EH_OK, "{:?}", message.0);
        assert_eq!(sink_state.x, [0.0, 1.0]);
        assert!((sink_state.objective - 3.0).abs() < 1e-12);
        assert_eq!(sink_state.status, Some((crate::abi::EH_STATUS_OPTIMAL, 0)));
        assert_eq!(sink_state.reports, 7);
        // SAFETY: freed once.
        unsafe { t.destroy.unwrap()(state) };
    }
}
