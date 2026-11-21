//! The host side of the search's four item kinds: reading an item's table, calling it, and taking
//! back what it returns. Every `unsafe` block of the MIP search is here; what it hands the rest of
//! the crate is safe types.
//!
//! What is checked before an item is called: its table's size, its `create`, `destroy` and main
//! function, and the declarations it carries (`calls`, `at_root`). What is checked on every call:
//! the length and finiteness of an offered point, and every row ([`row_cuts`]). A brancher's
//! decision is taken only when it names an integer column at a value strictly inside the column's
//! bounds at the node.

#![allow(unsafe_code)]

use super::{Call, Placement};
use crate::lp::simplex::reoptimize_primal;
use crate::lp::{Model, Status as LpStatus, WarmStart, reoptimize};
use crate::mip::brancher::{BranchDir, Brancher, Branching, MostFractional, NodeView};
use crate::mip::cuts::root::Round;
use crate::mip::cuts::{Cut, Family};
use crate::plugin::{ForeignItem, RegistryError};
use einheit_plugin_sdk::abi::{
    EH_INVALID, EH_OK, EhCreate, EhDestroy, EhError, EhNative, EhStatus, EhStr,
};
use einheit_plugin_sdk::mip::JobData;
use einheit_plugin_sdk::mip::abi::{
    EH_BRANCH_ON, EH_CALLS_CONCURRENT, EH_CALLS_SERIAL, EH_DOWN, EH_LP_INFEASIBLE, EH_LP_LIMIT,
    EH_LP_OPTIMAL, EH_LP_UNBOUNDED, EH_ROOT_DEFER, EH_ROOT_INLINE, EH_ROOT_NEVER, EH_UP, EhBound,
    EhBranch, EhLpChanges, EhLpResult, EhMipBrancherTable, EhMipCtx, EhMipHeuristicTable,
    EhMipLazyTable, EhMipNode, EhMipSeparatorTable, EhRowSides, EhRowSink, size_of,
};
use std::ffi::c_void;
use std::sync::Mutex;

/// This crate's identity, as an [`EhNative::token`]: the address of a static only this binary
/// has. The search's own items recognize it; a loaded library has its own copy elsewhere.
static TOKEN: u8 = 0;

/// [`TOKEN`]'s address.
fn token() -> *const c_void {
    (&raw const TOKEN).cast()
}

fn invalid(item: &ForeignItem, reason: impl Into<String>) -> RegistryError {
    RegistryError::InvalidPlugin {
        plugin: item.plugin().name.clone(),
        reason: format!("`{}`: {}", item.name(), reason.into()),
    }
}

/// The table of `item`, an item of a kind whose table is a `T`, checked to be at least this
/// build's `T` by its leading `size`, and by `check`.
fn table_of<T>(
    item: &ForeignItem,
    size: impl FnOnce(&T) -> usize,
    check: impl FnOnce(&T) -> Option<&'static str>,
) -> Result<&'static T, RegistryError> {
    let ptr = item.table().cast::<T>();
    if ptr.is_null() {
        return Err(invalid(item, "no function table"));
    }
    // SAFETY: the registry gives every item of this kind a table of this kind, valid for the
    // process (libraries are never unloaded), whose leading field is its size; the size is read
    // first, and nothing past it before it is checked.
    let t: &'static T = unsafe { &*ptr };
    if size(t) < size_of::<T>() {
        return Err(invalid(item, "its table is smaller than this einheit's"));
    }
    match check(t) {
        Some(why) => Err(invalid(item, why)),
        None => Ok(t),
    }
}

fn calls_ok(calls: u32) -> bool {
    calls == EH_CALLS_SERIAL || calls == EH_CALLS_CONCURRENT
}

// ---------------------------------------------------------------------------------------------
// Errors and state
// ---------------------------------------------------------------------------------------------

/// Where an item reports an error; the message is copied out.
struct ErrorSlot(Option<String>);

unsafe extern "C" fn set_error(host: *mut c_void, message: EhStr) {
    // SAFETY: `host` is the `ErrorSlot` this call's `EhError` was made for.
    let slot = unsafe { &mut *host.cast::<ErrorSlot>() };
    let text = if message.len == 0 || message.ptr.is_null() {
        String::new()
    } else {
        // SAFETY: the message is valid for the call.
        let bytes = unsafe { std::slice::from_raw_parts(message.ptr, message.len) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    slot.0 = Some(text);
}

impl ErrorSlot {
    fn sink(&mut self) -> EhError {
        EhError {
            host: std::ptr::from_mut(self).cast(),
            set: Some(set_error),
        }
    }

    fn message(self, item: &ForeignItem) -> String {
        format!(
            "`{}` failed: {}",
            item.name(),
            self.0.unwrap_or_else(|| "it gave no reason".to_owned())
        )
    }
}

/// An item's state, freed by its `destroy` when dropped.
struct State {
    ptr: *mut c_void,
    destroy: Option<EhDestroy>,
}

// SAFETY: a state is handed to the item's functions only under the item's declared calling
// rules: a brancher's from its one racer, the others' under a lock unless they declared
// concurrent calls.
unsafe impl Send for State {}
// SAFETY: as above.
unsafe impl Sync for State {}

impl Drop for State {
    fn drop(&mut self) {
        if let Some(destroy) = self.destroy {
            // SAFETY: the state this item's `create` or `fork` made; freed once, here.
            unsafe { destroy(self.ptr) };
        }
    }
}

fn create(
    item: &ForeignItem,
    create: Option<EhCreate>,
    destroy: Option<EhDestroy>,
) -> Result<State, RegistryError> {
    // SAFETY: `create` is the `create` function of this item's table.
    let ptr = unsafe { item.create(create) }?;
    Ok(State { ptr, destroy })
}

// ---------------------------------------------------------------------------------------------
// The context, the point offers and the rows
// ---------------------------------------------------------------------------------------------

unsafe extern "C" fn offer_point(host: *mut c_void, x: *const f64, len: usize) -> EhStatus {
    // SAFETY: `host` is this call's `Call`, which nothing else touches during the call.
    let call = unsafe { &mut *host.cast::<Call<'_>>() };
    if len != call.lp.num_cols() || (len > 0 && x.is_null()) {
        return EH_INVALID;
    }
    let point = if len == 0 {
        Vec::new()
    } else {
        // SAFETY: `len` values valid for the call, by the contract.
        unsafe { std::slice::from_raw_parts(x, len) }.to_vec()
    };
    if point.iter().any(|v| !v.is_finite()) {
        return EH_INVALID;
    }
    call.points.push(point);
    EH_OK
}

/// A slice of `len` values at `ptr`, empty when `len` is 0; `None` for a null pointer with a
/// nonzero length.
///
/// # Safety
/// A non-null `ptr` points at `len` values valid for the call.
unsafe fn slice_or_empty<'s, T>(ptr: *const T, len: usize) -> Option<&'s [T]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    // SAFETY: by the contract.
    Some(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// The model of `call` with the row sides and objective of `changes`, or `None` when a change
/// breaks the ABI's rules.
fn changed_model(lp: &Model, rows: &[EhRowSides], objective: Option<&[f64]>) -> Option<Model> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let sides_ok = |lo: f64, hi: f64| {
        !lo.is_nan() && !hi.is_nan() && lo != f64::INFINITY && hi != f64::NEG_INFINITY && lo <= hi
    };
    if rows
        .iter()
        .any(|r| r.row >= m || !sides_ok(r.lower, r.upper))
    {
        return None;
    }
    if objective.is_some_and(|c| c.len() != n || c.iter().any(|v| !v.is_finite())) {
        return None;
    }
    let mut model = lp.clone();
    for r in rows {
        model.row_lower[r.row] = r.lower;
        model.row_upper[r.row] = r.upper;
    }
    if let Some(c) = objective {
        model.obj.copy_from_slice(c);
    }
    Some(model)
}

unsafe extern "C" fn solve_lp(
    host: *mut c_void,
    changes: *const EhLpChanges,
    result: *mut EhLpResult,
) -> EhStatus {
    // SAFETY: `host` is this call's `Call`, which nothing else touches during the call.
    let call = unsafe { &mut *host.cast::<Call<'_>>() };
    let Some(service) = call.lp_service else {
        return EH_INVALID;
    };
    if changes.is_null() || result.is_null() {
        return EH_INVALID;
    }
    // SAFETY: both are the plugin's, valid for the call; each size is read before anything past it.
    let (changes, result) = unsafe { (&*changes, &mut *result) };
    if changes.size < size_of::<EhLpChanges>() || result.size < size_of::<EhLpResult>() {
        return EH_INVALID;
    }
    let n = call.lp.num_cols();
    // SAFETY: the plugin's arrays of the lengths it gives, valid for the call.
    let (Some(cols), Some(rows)) = (
        unsafe { slice_or_empty(changes.cols, changes.n_cols) },
        unsafe { slice_or_empty(changes.rows, changes.n_rows) },
    ) else {
        return EH_INVALID;
    };
    let objective = if changes.objective.is_null() {
        None
    } else {
        // SAFETY: a non-null objective holds one value per column, by the contract.
        Some(unsafe { std::slice::from_raw_parts(changes.objective, n) })
    };
    let bounds_ok = |b: &EhBound| {
        b.col < n
            && !b.lower.is_nan()
            && !b.upper.is_nan()
            && b.lower != f64::INFINITY
            && b.upper != f64::NEG_INFINITY
            && b.lower <= b.upper
    };
    if !cols.iter().all(bounds_ok)
        || changes.time_limit.is_nan()
        || changes.time_limit < 0.0
        || (!result.x.is_null() && result.len != n)
    {
        return EH_INVALID;
    }
    let Some(mut model) = changed_model(call.lp, rows, objective) else {
        return EH_INVALID;
    };
    let mut bound_changes = service.bounds.to_vec();
    bound_changes.extend(cols.iter().map(|b| (b.col, b.lower, b.upper)));
    let mut opts = service.opts.clone();
    let mut limit = changes.time_limit;
    if let Some(r) = call.remaining {
        limit = limit.min(r.max(0.0));
    }
    opts.time_limit = limit.is_finite().then_some(limit).or(opts.time_limit);
    if changes.max_iters > 0 {
        opts.max_iters = opts.max_iters.min(changes.max_iters);
    }
    // A changed objective leaves the basis primal feasible at best, not dual feasible, so the
    // primal simplex resumes from it; otherwise the dual does, as for a node. A basis that does
    // not fit the model (it never should: both come from the same relaxation) is not used, and the
    // LP is solved from scratch with the bounds written into it.
    let sol = if service.basis.len() == model.num_cols() + model.num_rows() {
        let warm = WarmStart {
            basis: service.basis,
            bound_changes: &bound_changes,
        };
        if objective.is_some() {
            reoptimize_primal(&model, &warm, &opts)
        } else {
            reoptimize(&model, &warm, &opts)
        }
    } else {
        for &(j, lo, hi) in &bound_changes {
            model.col_lower[j] = lo;
            model.col_upper[j] = hi;
        }
        crate::lp::solve(&model, &opts)
    };
    call.lp_iters += sol.iters;
    result.iters = sol.iters;
    result.status = match sol.status {
        LpStatus::Optimal => EH_LP_OPTIMAL,
        LpStatus::Infeasible => EH_LP_INFEASIBLE,
        LpStatus::Unbounded => EH_LP_UNBOUNDED,
        LpStatus::IterationLimit => EH_LP_LIMIT,
    };
    if sol.status == LpStatus::Optimal {
        result.objective = sol.objective;
        if !result.x.is_null() {
            // SAFETY: the plugin's buffer of `n` values, checked above, valid for the call.
            unsafe { std::slice::from_raw_parts_mut(result.x, n) }.copy_from_slice(&sol.x[..n]);
        }
    } else {
        result.objective = f64::NAN;
    }
    EH_OK
}

/// Run `f` with the context of `call`: its model, incumbent and time, its point sink, and
/// `native` for einheit's own items.
fn with_ctx<R>(call: &mut Call<'_>, native: EhNative, f: impl FnOnce(&EhMipCtx) -> R) -> R {
    let (incumbent, objective) = match call.incumbent {
        Some((x, obj)) if x.len() == call.lp.num_cols() => (x.as_ptr(), obj),
        _ => (std::ptr::null(), f64::NAN),
    };
    let node_bounds: Vec<EhBound> = call
        .node_bounds
        .iter()
        .map(|&(col, lower, upper)| EhBound { col, lower, upper })
        .collect();
    crate::plugin::with_lp_view(call.lp, |lp| {
        let ctx = EhMipCtx {
            size: size_of::<EhMipCtx>(),
            lp: std::ptr::from_ref(lp),
            racer: call.racer,
            nodes: call.nodes,
            incumbent,
            incumbent_objective: objective,
            remaining: call.remaining.unwrap_or(f64::INFINITY),
            host: std::ptr::from_mut(call).cast(),
            offer_point: Some(offer_point),
            native,
            solve_lp: call.lp_service.is_some().then_some(solve_lp as _),
            node_bounds: node_bounds.as_ptr(),
            n_node_bounds: node_bounds.len(),
            node_depth: call.node_depth,
        };
        f(&ctx)
    })
}

/// The rows `lower <= vals · x[cols] <= upper` is over `n` columns, as `≤` cuts: one per finite
/// side, its columns in increasing order. `None` when the row breaks the ABI's rules: no entry, a
/// column out of range or repeated, a coefficient or a finite side that is not finite, no finite
/// side, or `lower > upper`; or when every coefficient is zero. Zero coefficients are dropped.
pub(crate) fn row_cuts(
    cols: &[usize],
    vals: &[f64],
    lower: f64,
    upper: f64,
    n: usize,
) -> Option<([Option<Cut>; 2], usize)> {
    if cols.is_empty() || cols.len() != vals.len() {
        return None;
    }
    if cols.iter().any(|&j| j >= n) || vals.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if lower.is_nan() || upper.is_nan() || lower == f64::INFINITY || upper == f64::NEG_INFINITY {
        return None;
    }
    if lower.is_infinite() && upper.is_infinite() || lower > upper {
        return None;
    }
    // A cut's columns are strictly increasing, as every cut of the loop's are.
    let mut entries: Vec<(usize, f64)> = cols.iter().copied().zip(vals.iter().copied()).collect();
    entries.sort_unstable_by_key(|e| e.0);
    if entries.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }
    let (c, v): (Vec<usize>, Vec<f64>) = entries.into_iter().filter(|e| e.1 != 0.0).unzip();
    if c.is_empty() {
        return None;
    }
    let mut out = [None, None];
    let mut k = 0;
    if upper.is_finite() {
        out[k] = Some(Cut {
            cols: c.clone(),
            coefs: v.clone(),
            rhs: upper,
        });
        k += 1;
    }
    if lower.is_finite() {
        out[k] = Some(Cut {
            cols: c,
            coefs: v.iter().map(|a| -a).collect(),
            rhs: -lower,
        });
        k += 1;
    }
    Some((out, k))
}

/// What a row sink writes into: the cut list of the call, reached only while the call runs.
struct RowHost {
    n: usize,
    out: *mut Vec<Cut>,
}

unsafe extern "C" fn add_row(
    host: *mut c_void,
    cols: *const usize,
    vals: *const f64,
    len: usize,
    lower: f64,
    upper: f64,
) -> EhStatus {
    // SAFETY: `host` is this call's `RowHost`, which nothing else touches during the call.
    let host = unsafe { &mut *host.cast::<RowHost>() };
    if len == 0 || cols.is_null() || vals.is_null() {
        return EH_INVALID;
    }
    // SAFETY: `len` values each, valid for the call, by the contract.
    let (cols, vals) = unsafe {
        (
            std::slice::from_raw_parts(cols, len),
            std::slice::from_raw_parts(vals, len),
        )
    };
    match row_cuts(cols, vals, lower, upper, host.n) {
        Some((cuts, k)) => {
            // SAFETY: the call's cut list, which nothing else reaches while the item writes rows.
            let out = unsafe { &mut *host.out };
            out.extend(cuts.into_iter().take(k).flatten());
            EH_OK
        }
        None => EH_INVALID,
    }
}

/// A lock around every call, for an item that declared its calls serial.
fn lock_for(calls: u32) -> Option<Mutex<()>> {
    (calls == EH_CALLS_SERIAL).then(|| Mutex::new(()))
}

fn locked<R>(lock: Option<&Mutex<()>>, f: impl FnOnce() -> R) -> R {
    let _guard = lock.map(|m| m.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    f()
}

// ---------------------------------------------------------------------------------------------
// Heuristics
// ---------------------------------------------------------------------------------------------

pub(crate) struct TableHeuristic {
    pub(crate) item: ForeignItem,
    pub(crate) table: &'static EhMipHeuristicTable,
    state: State,
    lock: Option<Mutex<()>>,
}

impl TableHeuristic {
    pub(crate) fn new(item: ForeignItem) -> Result<Self, RegistryError> {
        let table = table_of::<EhMipHeuristicTable>(
            &item,
            |t| t.size,
            |t| {
                if t.create.is_none() || t.destroy.is_none() {
                    Some("its table has no `create` or `destroy`")
                } else if t.run.is_none() {
                    Some("its table has no `run`")
                } else if !calls_ok(t.calls) {
                    Some("its `calls` is neither serial nor concurrent")
                } else if ![EH_ROOT_INLINE, EH_ROOT_DEFER, EH_ROOT_NEVER].contains(&t.at_root) {
                    Some("its `at_root` is not one of inline, defer and never")
                } else if JobData::from_table(t.kind, t.pinned, t.live).is_none() {
                    Some(
                        "its job data is not a kind with `pinned` and `live` items, none of them both",
                    )
                } else {
                    None
                }
            },
        )?;
        let state = create(&item, table.create, table.destroy)?;
        Ok(Self {
            lock: lock_for(table.calls),
            item,
            table,
            state,
        })
    }

    /// The heuristic's kind and the job data it reads, as its table declares them.
    pub(crate) fn job_data(&self) -> JobData {
        JobData::from_table(self.table.kind, self.table.pinned, self.table.live)
            .expect("checked when created")
    }

    pub(crate) fn placement(&self) -> Placement {
        match self.table.at_root {
            EH_ROOT_INLINE => Placement::Inline,
            EH_ROOT_DEFER => Placement::Defer,
            _ => Placement::Never,
        }
    }

    pub(crate) fn run(&self, call: &mut Call<'_>, x: &[f64]) -> Result<(), String> {
        let run = self.table.run.expect("checked when created");
        let mut slot = ErrorSlot(None);
        let mut error = slot.sink();
        let status = locked(self.lock.as_ref(), || {
            with_ctx(call, EhNative::NONE, |ctx| {
                // SAFETY: the item's own function and state, called under its calling rules;
                // every pointer passed lives across the call.
                unsafe { run(self.state.ptr, ctx, x.as_ptr(), x.len(), &mut error) }
            })
        });
        if status == EH_OK {
            Ok(())
        } else {
            Err(slot.message(&self.item))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Separators
// ---------------------------------------------------------------------------------------------

/// What a separator call hands einheit's own separators: the root cut loop's round, when the
/// call comes from it, and the call's cut list.
pub(crate) struct NativeSeparate<'n, 'a> {
    round: Option<&'n mut Round<'a>>,
    out: *mut Vec<Cut>,
}

impl NativeSeparate<'_, '_> {
    /// Run einheit's own separator of `family` on the round, adding its cuts to the call's list.
    /// `false` when the call has no round: einheit's own separators run in the root's cut loop.
    pub(crate) fn run(&mut self, family: Family) -> bool {
        let Some(round) = self.round.as_deref_mut() else {
            return false;
        };
        // SAFETY: the call's cut list, which nothing else reaches while einheit's own separator
        // writes it.
        let out = unsafe { &mut *self.out };
        round.separate(family, out);
        true
    }
}

pub(crate) struct TableSeparator {
    pub(crate) item: ForeignItem,
    pub(crate) table: &'static EhMipSeparatorTable,
    pub(crate) family: Option<Family>,
    state: State,
    lock: Option<Mutex<()>>,
}

impl TableSeparator {
    pub(crate) fn new(item: ForeignItem) -> Result<Self, RegistryError> {
        let table = table_of::<EhMipSeparatorTable>(
            &item,
            |t| t.size,
            |t| {
                if t.create.is_none() || t.destroy.is_none() {
                    Some("its table has no `create` or `destroy`")
                } else if t.separate.is_none() {
                    Some("its table has no `separate`")
                } else if !calls_ok(t.calls) {
                    Some("its `calls` is neither serial nor concurrent")
                } else {
                    None
                }
            },
        )?;
        let state = create(&item, table.create, table.destroy)?;
        let family = if item.builtin() {
            super::builtin::family_of(item.name())
        } else {
            None
        };
        Ok(Self {
            lock: lock_for(table.calls),
            family,
            item,
            table,
            state,
        })
    }

    pub(crate) fn separate(
        &self,
        call: &mut Call<'_>,
        x: &[f64],
        out: &mut Vec<Cut>,
        round: Option<&mut Round<'_>>,
    ) -> Result<(), String> {
        let separate = self.table.separate.expect("checked when created");
        let out: *mut Vec<Cut> = out;
        let mut native = NativeSeparate { round, out };
        let native_raw = EhNative {
            token: token(),
            value: std::ptr::from_mut(&mut native).cast(),
        };
        // The rows go to the same list einheit's own separators write natively: an item takes
        // one path per call, and each reaches the list only while it writes.
        let mut host = RowHost {
            n: call.lp.num_cols(),
            out,
        };
        let mut slot = ErrorSlot(None);
        let mut error = slot.sink();
        let status = locked(self.lock.as_ref(), || {
            with_ctx(call, native_raw, |ctx| {
                let mut sink = EhRowSink {
                    size: size_of::<EhRowSink>(),
                    host: std::ptr::from_mut(&mut host).cast(),
                    add_row: Some(add_row),
                };
                // SAFETY: the item's own function and state, called under its calling rules;
                // every pointer passed lives across the call.
                unsafe {
                    separate(
                        self.state.ptr,
                        ctx,
                        x.as_ptr(),
                        x.len(),
                        &mut sink,
                        &mut error,
                    )
                }
            })
        });
        if status == EH_OK {
            Ok(())
        } else {
            Err(slot.message(&self.item))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Lazy-constraint checks
// ---------------------------------------------------------------------------------------------

pub(crate) struct TableLazy {
    pub(crate) item: ForeignItem,
    table: &'static EhMipLazyTable,
    state: State,
    lock: Option<Mutex<()>>,
}

impl TableLazy {
    pub(crate) fn new(item: ForeignItem) -> Result<Self, RegistryError> {
        let table = table_of::<EhMipLazyTable>(
            &item,
            |t| t.size,
            |t| {
                if t.create.is_none() || t.destroy.is_none() {
                    Some("its table has no `create` or `destroy`")
                } else if t.check.is_none() {
                    Some("its table has no `check`")
                } else if !calls_ok(t.calls) {
                    Some("its `calls` is neither serial nor concurrent")
                } else {
                    None
                }
            },
        )?;
        let state = create(&item, table.create, table.destroy)?;
        Ok(Self {
            lock: lock_for(table.calls),
            item,
            table,
            state,
        })
    }

    pub(crate) fn check(
        &self,
        call: &mut Call<'_>,
        x: &[f64],
        out: &mut Vec<Cut>,
    ) -> Result<(), String> {
        let check = self.table.check.expect("checked when created");
        let mut host = RowHost {
            n: call.lp.num_cols(),
            out: std::ptr::from_mut(out),
        };
        let mut slot = ErrorSlot(None);
        let mut error = slot.sink();
        let status = locked(self.lock.as_ref(), || {
            with_ctx(call, EhNative::NONE, |ctx| {
                let mut sink = EhRowSink {
                    size: size_of::<EhRowSink>(),
                    host: std::ptr::from_mut(&mut host).cast(),
                    add_row: Some(add_row),
                };
                // SAFETY: the item's own function and state, called under its calling rules;
                // every pointer passed lives across the call.
                unsafe {
                    check(
                        self.state.ptr,
                        ctx,
                        x.as_ptr(),
                        x.len(),
                        &mut sink,
                        &mut error,
                    )
                }
            })
        });
        if status == EH_OK {
            Ok(())
        } else {
            Err(slot.message(&self.item))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Branchers
// ---------------------------------------------------------------------------------------------

/// What a brancher call hands einheit's own branching rules: the search's node, and where they
/// put their decision and their budget count.
pub(crate) struct NativeBranch {
    view: *mut c_void,
    out: Option<Branching>,
    budget_skips: u64,
}

impl NativeBranch {
    /// Decide the node with `rule`, one of einheit's own, as the search would call it directly.
    pub(crate) fn decide(&mut self, rule: &mut (dyn Brancher + Send)) {
        // SAFETY: `view` is the `NodeView` `branch_raw` handed over for this call, alive and used
        // by nothing else until the call returns.
        let view = unsafe { &mut *self.view.cast::<NodeView<'_>>() };
        self.out = Some(rule.branch(view));
        self.budget_skips = rule.budget_skips();
    }
}

/// The native node of a brancher call the search made, for einheit's own branching rules.
pub(crate) fn native_branch<'n>(
    node: &einheit_plugin_sdk::mip::Node<'n>,
) -> Option<&'n mut NativeBranch> {
    // SAFETY: a native value under this crate's token is the `NativeBranch` `branch_raw` made for
    // this call, used by nothing else until the call returns.
    node.native(token())
        .map(|p| unsafe { &mut *p.cast_mut().cast::<NativeBranch>() })
}

/// The native state of a separator call the search made, for einheit's own separators.
pub(crate) fn native_separate<'n>(
    ctx: &einheit_plugin_sdk::mip::Ctx<'n>,
) -> Option<&'n mut NativeSeparate<'n, 'n>> {
    // SAFETY: a native value under this crate's token is the `NativeSeparate`
    // `TableSeparator::separate` made for this call, used by nothing else until the call
    // returns; the lifetimes shrink to the call's.
    ctx.native(token())
        .map(|p| unsafe { &mut *p.cast_mut().cast::<NativeSeparate<'n, 'n>>() })
}

/// A branching rule from the registry, as the search's [`Brancher`]: one state per racer.
pub struct TableBrancher {
    pub(crate) item: ForeignItem,
    table: &'static EhMipBrancherTable,
    state: State,
    /// The node's bound changes as the ABI lays them out, one buffer reused node to node.
    bounds: Vec<EhBound>,
    /// What einheit's own rule last reported of its strong-branching budget.
    pub(crate) budget_skips: u64,
    /// Whether a failed call was reported already: a rule that fails at every node says so once.
    warned: bool,
}

impl std::fmt::Debug for TableBrancher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableBrancher")
            .field("item", &self.item.name())
            .finish_non_exhaustive()
    }
}

impl TableBrancher {
    pub(crate) fn new(item: ForeignItem) -> Result<Self, RegistryError> {
        let table = Self::table(&item)?;
        let state = create(&item, table.create, table.destroy)?;
        Ok(Self {
            item,
            table,
            state,
            bounds: Vec::new(),
            budget_skips: 0,
            warned: false,
        })
    }

    fn table(item: &ForeignItem) -> Result<&'static EhMipBrancherTable, RegistryError> {
        table_of::<EhMipBrancherTable>(
            item,
            |t| t.size,
            |t| {
                if t.create.is_none() || t.destroy.is_none() {
                    Some("its table has no `create` or `destroy`")
                } else if t.branch.is_none() {
                    Some("its table has no `branch`")
                } else {
                    None
                }
            },
        )
    }

    /// The rule's qualified name.
    #[must_use]
    pub fn name(&self) -> &str {
        self.item.name()
    }

    pub(crate) fn fork_raw(&self) -> Option<Self> {
        let Some(fork) = self.table.fork else {
            return Self::new(self.item.clone()).ok();
        };
        let mut forked: *mut c_void = std::ptr::null_mut();
        let mut slot = ErrorSlot(None);
        let mut error = slot.sink();
        // SAFETY: the item's own function and its state, used by this racer alone.
        let status = unsafe { fork(self.state.ptr, &mut forked, &mut error) };
        if status != EH_OK || forked.is_null() {
            crate::mip::reporter::note!("einheit mip: {}", slot.message(&self.item));
            return None;
        }
        Some(Self {
            item: self.item.clone(),
            table: self.table,
            state: State {
                ptr: forked,
                destroy: self.table.destroy,
            },
            bounds: Vec::new(),
            budget_skips: 0,
            warned: false,
        })
    }

    pub(crate) fn observe_raw(&mut self, col: usize, dir: BranchDir, distance: f64, gain: f64) {
        if let Some(observe) = self.table.observe {
            let dir = match dir {
                BranchDir::Down => EH_DOWN,
                BranchDir::Up => EH_UP,
            };
            // SAFETY: the item's own function and its state, used by this racer alone.
            unsafe { observe(self.state.ptr, col, dir, distance, gain) };
        }
    }

    pub(crate) fn branch_raw(&mut self, node: &mut NodeView<'_>) -> Branching {
        let branch = self.table.branch.expect("checked when created");
        self.bounds.clear();
        self.bounds
            .extend(
                node.bounds
                    .iter()
                    .map(|&(col, lower, upper)| EhBound { col, lower, upper }),
            );
        // What the call reads, copied out of the node before the node is handed over natively.
        let lp: &Model = node.lp;
        let sol = node.sol;
        let x: &[f64] = &sol.x;
        let (int_tol, depth, incumbent) = (node.int_tol, node.depth, node.incumbent);
        let mut spare = Vec::new();
        let mut points = node.points.take();
        let mut native = NativeBranch {
            view: std::ptr::from_mut(node).cast(),
            out: None,
            budget_skips: self.budget_skips,
        };
        let raw_node = EhMipNode {
            size: size_of::<EhMipNode>(),
            depth,
            x: x.as_ptr(),
            n_x: x.len(),
            objective: sol.objective,
            bounds: self.bounds.as_ptr(),
            n_bounds: self.bounds.len(),
            int_tol,
            native: EhNative {
                token: token(),
                value: std::ptr::from_mut(&mut native).cast(),
            },
        };
        let mut out = EhBranch {
            size: size_of::<EhBranch>(),
            kind: einheit_plugin_sdk::mip::abi::EH_BRANCH_DEFAULT,
            col: 0,
            value: f64::NAN,
        };
        let mut slot = ErrorSlot(None);
        let mut error = slot.sink();
        let mut call = Call {
            lp,
            incumbent,
            remaining: None,
            racer: 0,
            nodes: 0,
            points: match points.as_deref_mut() {
                Some(p) => p,
                None => &mut spare,
            },
            lp_service: None,
            lp_iters: 0,
            node_depth: 0,
            node_bounds: &[],
        };
        let status = with_ctx(&mut call, EhNative::NONE, |ctx| {
            // SAFETY: the item's own function and its state, used by this racer alone; every
            // pointer passed lives across the call, and the node behind the native value is
            // reached by nothing else during it.
            unsafe { branch(self.state.ptr, ctx, &raw_node, &mut out, &mut error) }
        });
        node.points = points;
        if let Some(decision) = native.out {
            self.budget_skips = native.budget_skips;
            return decision;
        }
        if status != EH_OK {
            if !self.warned {
                self.warned = true;
                crate::mip::reporter::note!(
                    "einheit mip: {}; branching on the most fractional column",
                    slot.message(&self.item)
                );
            }
        } else if out.kind == EH_BRANCH_ON && takes(node, out.col, out.value) {
            return Branching::On {
                col: out.col,
                val: out.value,
            };
        }
        match MostFractional.select(lp, x, int_tol) {
            Some((col, val)) => Branching::On { col, val },
            None => Branching::Integral,
        }
    }
}

/// Whether branching on `col` at `value` partitions the node: an integer column, a value that
/// is not integral, strictly inside the column's bounds at the node.
fn takes(node: &NodeView<'_>, col: usize, value: f64) -> bool {
    let lp: &Model = node.lp;
    if col >= lp.num_cols() || !lp.is_integer(col) || !value.is_finite() {
        return false;
    }
    if value.floor() == value {
        return false;
    }
    let (lo, hi) = node
        .bounds
        .iter()
        .rev()
        .find(|b| b.0 == col)
        .map_or((lp.col_lower[col], lp.col_upper[col]), |b| (b.1, b.2));
    lo < value && value < hi
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_with_both_sides_becomes_two_cuts_and_a_broken_one_none() {
        let (cuts, k) = row_cuts(&[2, 0], &[-2.0, 1.0], 1.0, 3.0, 3).unwrap();
        assert_eq!(k, 2);
        let up = cuts[0].as_ref().unwrap();
        assert_eq!(
            (up.cols.as_slice(), up.coefs.as_slice(), up.rhs),
            (&[0, 2][..], &[1.0, -2.0][..], 3.0)
        );
        let lo = cuts[1].as_ref().unwrap();
        assert_eq!((lo.coefs.as_slice(), lo.rhs), (&[-1.0, 2.0][..], -1.0));
        // A column out of range, a repeated column, a NaN, no finite side, crossed sides.
        assert!(row_cuts(&[3], &[1.0], 0.0, 1.0, 3).is_none());
        assert!(row_cuts(&[1, 1], &[1.0, 1.0], 0.0, 1.0, 3).is_none());
        assert!(row_cuts(&[1], &[f64::NAN], 0.0, 1.0, 3).is_none());
        assert!(row_cuts(&[1], &[1.0], f64::NEG_INFINITY, f64::INFINITY, 3).is_none());
        assert!(row_cuts(&[1], &[1.0], 2.0, 1.0, 3).is_none());
        assert!(row_cuts(&[], &[], 0.0, 1.0, 3).is_none());
        assert!(row_cuts(&[1], &[1.0], f64::INFINITY, f64::INFINITY, 3).is_none());
    }
}
