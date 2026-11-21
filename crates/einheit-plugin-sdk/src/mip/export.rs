//! The boundary: the four kinds' traits turned into their C function tables, and einheit-mip's calls
//! turned back into the traits. Every `unsafe` block of this crate is here.
//!
//! Every function the search calls catches a panic before it can cross the boundary and reports
//! it as an error with the panic's message; `observe`, which cannot fail, prints it instead.

#![allow(unsafe_code)]

use crate::abi::{EH_OK, EhConfig, EhError, EhNative, EhStatus};
use crate::mip::abi::{
    EH_BRANCH_DEFAULT, EH_BRANCH_ON, EH_CALLS_CONCURRENT, EH_HEUR_DEFERRED, EH_HEUR_LOCAL,
    EH_KIND_MIP_BRANCHER, EH_KIND_MIP_HEURISTIC, EH_KIND_MIP_LAZY, EH_KIND_MIP_SEPARATOR,
    EH_LP_INFEASIBLE, EH_LP_LIMIT, EH_LP_OPTIMAL, EH_LP_UNBOUNDED, EH_ROOT_DEFER, EH_ROOT_INLINE,
    EH_ROOT_NEVER, EH_UP, EhBound, EhBranch, EhLpChanges, EhLpResult, EhMipBrancherTable, EhMipCtx,
    EhMipHeuristicTable, EhMipLazyTable, EhMipNode, EhMipSeparatorTable, EhRowSides, EhRowSink,
    size_of,
};
use crate::mip::{
    AtRoot, Branch, Brancher, Ctx, Dir, Factory, HeurKind, Heuristic, JobData, LazyCheck,
    LpChanges, LpOutcome, LpSolve, Node, Rows, Separator,
};
use crate::{Error, Plugin, ffi};
use std::ffi::c_void;

// ---------------------------------------------------------------------------------------------
// The safe views' accessors
// ---------------------------------------------------------------------------------------------

pub(crate) fn native(native: EhNative, token: *const c_void) -> Option<*const c_void> {
    (!native.token.is_null() && native.token == token && !native.value.is_null())
        .then_some(native.value)
}

pub(crate) fn incumbent(raw: &EhMipCtx, n: usize) -> Option<(&[f64], f64)> {
    if raw.incumbent.is_null() {
        return None;
    }
    // SAFETY: a non-null incumbent holds the model's `n` columns, valid for the call the context
    // belongs to, which `'a` does not outlive.
    let x = unsafe { ffi::slice(raw.incumbent, n) }?;
    Some((x, raw.incumbent_objective))
}

pub(crate) fn offer_point(raw: &EhMipCtx, x: &[f64]) -> Result<(), Error> {
    let Some(offer) = raw.offer_point else {
        return Err("this search takes no points".into());
    };
    // SAFETY: einheit's own function and data; `x` lives across the call, which copies it.
    match unsafe { offer(raw.host, x.as_ptr(), x.len()) } {
        EH_OK => Ok(()),
        _ => Err("the search refused the point: one finite value per column".into()),
    }
}

/// The node a heuristic's call is made at: its depth and bound changes, `(0, [])` at the root and
/// from an einheit older than the fields, whose context ends before them.
pub(crate) fn node(raw: &EhMipCtx) -> (u32, Vec<(usize, f64, f64)>) {
    let present = raw.size >= std::mem::offset_of!(EhMipCtx, node_depth) + size_of::<u32>();
    if !present {
        return (0, Vec::new());
    }
    // SAFETY: einheit's own list of `n_node_bounds` entries, valid for the call.
    let bounds = unsafe { ffi::slice(raw.node_bounds, raw.n_node_bounds) }
        .map(|b| b.iter().map(|b| (b.col, b.lower, b.upper)).collect())
        .unwrap_or_default();
    (raw.node_depth, bounds)
}

pub(crate) fn solve_lp(raw: &EhMipCtx, n: usize, changes: &LpChanges) -> Result<LpSolve, Error> {
    // A context from an einheit older than the service ends before the field.
    let present = raw.size
        >= std::mem::offset_of!(EhMipCtx, solve_lp) + size_of::<Option<unsafe extern "C" fn()>>();
    let Some(solve) = raw.solve_lp.filter(|_| present) else {
        return Err("this call cannot solve an LP: only a heuristic's run can".into());
    };
    if changes.objective.as_ref().is_some_and(|c| c.len() != n) {
        return Err("an objective needs one value per column".into());
    }
    let cols: Vec<EhBound> = changes
        .bounds
        .iter()
        .map(|&(col, lower, upper)| EhBound { col, lower, upper })
        .collect();
    let rows: Vec<EhRowSides> = changes
        .sides
        .iter()
        .map(|&(row, lower, upper)| EhRowSides { row, lower, upper })
        .collect();
    let raw_changes = EhLpChanges {
        size: size_of::<EhLpChanges>(),
        cols: cols.as_ptr(),
        n_cols: cols.len(),
        rows: rows.as_ptr(),
        n_rows: rows.len(),
        objective: changes
            .objective
            .as_ref()
            .map_or(std::ptr::null(), |c| c.as_ptr()),
        max_iters: changes.max_iters.unwrap_or(0),
        time_limit: changes.time_limit.unwrap_or(f64::INFINITY),
    };
    let mut x = vec![0.0; n];
    let mut result = EhLpResult {
        size: size_of::<EhLpResult>(),
        status: EH_LP_LIMIT,
        objective: f64::NAN,
        x: x.as_mut_ptr(),
        len: n,
        iters: 0,
    };
    // SAFETY: einheit's own function and data; every array lives across the call, which reads
    // them and writes only `result` and the `n` values of `x`.
    if unsafe { solve(raw.host, &raw const raw_changes, &raw mut result) } != EH_OK {
        return Err(
            "the search refused the LP changes: a column or row out of range, a NaN side, \
                    a lower side above an upper one, or a non-finite objective entry"
                .into(),
        );
    }
    let outcome = match result.status {
        EH_LP_OPTIMAL => LpOutcome::Optimal {
            x,
            objective: result.objective,
        },
        EH_LP_INFEASIBLE => LpOutcome::Infeasible,
        EH_LP_UNBOUNDED => LpOutcome::Unbounded,
        _ => LpOutcome::Limit,
    };
    Ok(LpSolve {
        outcome,
        iters: result.iters,
    })
}

pub(crate) fn add_row(
    raw: &mut EhRowSink,
    cols: &[usize],
    vals: &[f64],
    lower: f64,
    upper: f64,
) -> Result<(), Error> {
    if cols.len() != vals.len() {
        return Err("a row needs one coefficient per column".into());
    }
    let Some(add) = raw.add_row else {
        return Err("this search takes no rows".into());
    };
    // SAFETY: einheit's own function and data; the slices live across the call, which copies them.
    match unsafe {
        add(
            raw.host,
            cols.as_ptr(),
            vals.as_ptr(),
            cols.len(),
            lower,
            upper,
        )
    } {
        EH_OK => Ok(()),
        _ => Err(
            "the search refused the row: a column out of range or repeated, a value that is \
                  not finite, no finite side, or lower above upper"
                .into(),
        ),
    }
}

/// The context `ctx` points to, with its model, valid for `'a`.
///
/// # Safety
/// `ctx` is null or a valid [`EhMipCtx`] for the call, whose model is valid for the call.
unsafe fn ctx_of<'a>(ctx: *const EhMipCtx) -> Result<Ctx<'a>, Error> {
    // SAFETY: the caller's contract.
    let raw =
        unsafe { ffi::sized(ctx, |c| c.size) }.ok_or("the context is missing or too small")?;
    // SAFETY: the context's model is valid for the call.
    let lp = unsafe { ffi::lp(raw.lp) }?;
    Ok(Ctx { raw, lp })
}

/// The point `x` points to.
///
/// # Safety
/// `x` points to `len` values valid for the call, or `len` is 0.
unsafe fn point_of<'a>(x: *const f64, len: usize, n: usize) -> Result<&'a [f64], Error> {
    if len != n {
        return Err("the point does not have one value per column".into());
    }
    // SAFETY: the caller's contract.
    unsafe { ffi::slice(x, len) }.ok_or_else(|| "the point is missing".into())
}

// ---------------------------------------------------------------------------------------------
// Branchers
// ---------------------------------------------------------------------------------------------

/// A brancher's state: the brancher, and how to make another for a racer when it cannot fork.
struct BrancherState {
    inner: Box<dyn Brancher>,
    factory: &'static Factory<dyn Brancher>,
    config: crate::Config,
}

unsafe extern "C" fn brancher_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: an item of this kind made by `brancher` has a leaked `Factory<dyn Brancher>` as its
    // data.
    let factory: &'static Factory<dyn Brancher> = unsafe { &*data.cast::<Factory<dyn Brancher>>() };
    // SAFETY: einheit's config, valid for the call.
    let config = unsafe { ffi::config(config) };
    let make = || {
        factory(&config).map(|inner| {
            Box::new(BrancherState {
                inner,
                factory,
                config: config.clone(),
            })
        })
    };
    // SAFETY: einheit's state slot and error, by the `create` contract.
    unsafe { ffi::create(make, state, error) }
}

unsafe extern "C" fn brancher_destroy(state: *mut c_void) {
    // SAFETY: a state `brancher_create` or `brancher_fork` made.
    unsafe { ffi::destroy::<BrancherState>(state) };
}

unsafe extern "C" fn brancher_fork(
    state: *mut c_void,
    forked: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: a live brancher state, used by the calling racer alone.
    let b = unsafe { ffi::state::<BrancherState>(state) };
    let make = || {
        let inner = match b.inner.fork() {
            Some(inner) => inner,
            None => (b.factory)(&b.config)?,
        };
        Ok(Box::new(BrancherState {
            inner,
            factory: b.factory,
            config: b.config.clone(),
        }))
    };
    // SAFETY: einheit's state slot and error.
    unsafe { ffi::create(make, forked, error) }
}

unsafe extern "C" fn brancher_branch(
    state: *mut c_void,
    ctx: *const EhMipCtx,
    node: *const EhMipNode,
    out: *mut EhBranch,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: a live brancher state, used by the calling racer alone.
    let b = &mut unsafe { ffi::state::<BrancherState>(state) }.inner;
    let run = || -> Result<(), Error> {
        // SAFETY: einheit's context, node and decision, valid for the call.
        let ctx = unsafe { ctx_of(ctx) }?;
        // SAFETY: as above.
        let raw = unsafe { ffi::sized(node, |n| n.size) }.ok_or("the node is missing")?;
        // SAFETY: as above.
        let x = unsafe { point_of(raw.x, raw.n_x, ctx.lp.n_cols) }?;
        // SAFETY: as above.
        let bounds = unsafe { ffi::slice(raw.bounds, raw.n_bounds) }
            .ok_or("the node's bounds are missing")?;
        let node = Node {
            depth: raw.depth,
            x,
            objective: raw.objective,
            bounds,
            int_tol: raw.int_tol,
            native: raw.native,
        };
        let decision = b.branch(&ctx, &node)?;
        if out.is_null() {
            return Err("no place for the decision".into());
        }
        // SAFETY: non-null, einheit's, written once here.
        let out = unsafe { &mut *out };
        match decision {
            Branch::Default => out.kind = EH_BRANCH_DEFAULT,
            Branch::On { col, value } => {
                out.kind = EH_BRANCH_ON;
                out.col = col;
                out.value = value;
            }
        }
        Ok(())
    };
    // SAFETY: einheit's error.
    unsafe { ffi::guard(error, run) }
}

unsafe extern "C" fn brancher_observe(
    state: *mut c_void,
    col: usize,
    dir: u32,
    distance: f64,
    gain: f64,
) {
    // SAFETY: a live brancher state, used by the calling racer alone.
    let b = &mut unsafe { ffi::state::<BrancherState>(state) }.inner;
    let dir = if dir == EH_UP { Dir::Up } else { Dir::Down };
    ffi::quiet("a brancher's observe", || {
        b.observe(col, dir, distance, gain)
    });
}

static BRANCHER_TABLE: EhMipBrancherTable = EhMipBrancherTable {
    size: size_of::<EhMipBrancherTable>(),
    create: Some(brancher_create),
    destroy: Some(brancher_destroy),
    fork: Some(brancher_fork),
    branch: Some(brancher_branch),
    observe: Some(brancher_observe),
};

pub(crate) fn brancher(plugin: Plugin, name: &str, factory: Factory<dyn Brancher>) -> Plugin {
    let data: &'static Factory<dyn Brancher> = Box::leak(Box::new(factory));
    // SAFETY: `BRANCHER_TABLE` is the brancher kind's table and a static; `data` is leaked, so
    // lives for the process, and is what `brancher_create` reads.
    unsafe {
        plugin.foreign_item(
            EH_KIND_MIP_BRANCHER,
            name,
            std::ptr::from_ref(&BRANCHER_TABLE).cast(),
            std::ptr::from_ref(data).cast(),
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Heuristics, separators and lazy checks: one shared state each
// ---------------------------------------------------------------------------------------------

unsafe extern "C" fn heuristic_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: an item of this kind made by `heuristic` has a `Factory<dyn Heuristic>` as its data.
    let factory = unsafe { &*data.cast::<Factory<dyn Heuristic>>() };
    // SAFETY: einheit's config, valid for the call.
    let config = unsafe { ffi::config(config) };
    // SAFETY: einheit's state slot and error, by the `create` contract.
    unsafe { ffi::create(|| factory(&config), state, error) }
}

unsafe extern "C" fn heuristic_destroy(state: *mut c_void) {
    // SAFETY: a state `heuristic_create` made.
    unsafe { ffi::destroy::<dyn Heuristic>(state) };
}

unsafe extern "C" fn heuristic_run(
    state: *mut c_void,
    ctx: *const EhMipCtx,
    x: *const f64,
    len: usize,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: a live heuristic state; `Heuristic` is `Sync`, so shared calls are sound.
    let h: &dyn Heuristic = unsafe { ffi::state::<dyn Heuristic>(state) };
    let run = || -> Result<(), Error> {
        // SAFETY: einheit's context and point, valid for the call.
        let ctx = unsafe { ctx_of(ctx) }?;
        // SAFETY: as above.
        let x = unsafe { point_of(x, len, ctx.lp.n_cols) }?;
        h.run(&ctx, x)
    };
    // SAFETY: einheit's error.
    unsafe { ffi::guard(error, run) }
}

pub(crate) fn heuristic(
    plugin: Plugin,
    name: &str,
    at_root: AtRoot,
    node_every: u64,
    data: &JobData,
    factory: Factory<dyn Heuristic>,
) -> Plugin {
    let (pinned, live) = data.masks();
    let table: &'static EhMipHeuristicTable = Box::leak(Box::new(EhMipHeuristicTable {
        size: size_of::<EhMipHeuristicTable>(),
        create: Some(heuristic_create),
        destroy: Some(heuristic_destroy),
        calls: EH_CALLS_CONCURRENT,
        at_root: match at_root {
            AtRoot::Inline => EH_ROOT_INLINE,
            AtRoot::Defer => EH_ROOT_DEFER,
            AtRoot::Never => EH_ROOT_NEVER,
        },
        node_every,
        run: Some(heuristic_run),
        kind: match data.kind {
            HeurKind::Deferred => EH_HEUR_DEFERRED,
            HeurKind::Local => EH_HEUR_LOCAL,
        },
        pinned,
        live,
    }));
    let data: &'static Factory<dyn Heuristic> = Box::leak(Box::new(factory));
    // SAFETY: `table` is the heuristic kind's table, leaked; `data` is leaked and is what
    // `heuristic_create` reads.
    unsafe {
        plugin.foreign_item(
            EH_KIND_MIP_HEURISTIC,
            name,
            std::ptr::from_ref(table).cast(),
            std::ptr::from_ref(data).cast(),
        )
    }
}

unsafe extern "C" fn separator_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: an item of this kind made by `separator` has a `Factory<dyn Separator>` as its data.
    let factory = unsafe { &*data.cast::<Factory<dyn Separator>>() };
    // SAFETY: einheit's config, valid for the call.
    let config = unsafe { ffi::config(config) };
    // SAFETY: einheit's state slot and error, by the `create` contract.
    unsafe { ffi::create(|| factory(&config), state, error) }
}

unsafe extern "C" fn separator_destroy(state: *mut c_void) {
    // SAFETY: a state `separator_create` made.
    unsafe { ffi::destroy::<dyn Separator>(state) };
}

unsafe extern "C" fn separator_separate(
    state: *mut c_void,
    ctx: *const EhMipCtx,
    x: *const f64,
    len: usize,
    rows: *mut EhRowSink,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: a live separator state; `Separator` is `Sync`, so shared calls are sound.
    let s: &dyn Separator = unsafe { ffi::state::<dyn Separator>(state) };
    let run = || -> Result<(), Error> {
        // SAFETY: einheit's context, point and sink, valid for the call.
        let ctx = unsafe { ctx_of(ctx) }?;
        // SAFETY: as above.
        let x = unsafe { point_of(x, len, ctx.lp.n_cols) }?;
        // SAFETY: as above; the sink is used by this call alone.
        let raw = unsafe { rows.as_mut() }.ok_or("no place for rows")?;
        s.separate(&ctx, x, &mut Rows { raw })
    };
    // SAFETY: einheit's error.
    unsafe { ffi::guard(error, run) }
}

pub(crate) fn separator(
    plugin: Plugin,
    name: &str,
    node_every: u64,
    factory: Factory<dyn Separator>,
) -> Plugin {
    let table: &'static EhMipSeparatorTable = Box::leak(Box::new(EhMipSeparatorTable {
        size: size_of::<EhMipSeparatorTable>(),
        create: Some(separator_create),
        destroy: Some(separator_destroy),
        calls: EH_CALLS_CONCURRENT,
        node_every,
        separate: Some(separator_separate),
    }));
    let data: &'static Factory<dyn Separator> = Box::leak(Box::new(factory));
    // SAFETY: `table` is the separator kind's table, leaked; `data` is leaked and is what
    // `separator_create` reads.
    unsafe {
        plugin.foreign_item(
            EH_KIND_MIP_SEPARATOR,
            name,
            std::ptr::from_ref(table).cast(),
            std::ptr::from_ref(data).cast(),
        )
    }
}

unsafe extern "C" fn lazy_create(
    data: *const c_void,
    config: *const EhConfig,
    state: *mut *mut c_void,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: an item of this kind made by `lazy` has a `Factory<dyn LazyCheck>` as its data.
    let factory = unsafe { &*data.cast::<Factory<dyn LazyCheck>>() };
    // SAFETY: einheit's config, valid for the call.
    let config = unsafe { ffi::config(config) };
    // SAFETY: einheit's state slot and error, by the `create` contract.
    unsafe { ffi::create(|| factory(&config), state, error) }
}

unsafe extern "C" fn lazy_destroy(state: *mut c_void) {
    // SAFETY: a state `lazy_create` made.
    unsafe { ffi::destroy::<dyn LazyCheck>(state) };
}

unsafe extern "C" fn lazy_check(
    state: *mut c_void,
    ctx: *const EhMipCtx,
    x: *const f64,
    len: usize,
    rows: *mut EhRowSink,
    error: *mut EhError,
) -> EhStatus {
    // SAFETY: a live check state; `LazyCheck` is `Sync`, so shared calls are sound.
    let l: &dyn LazyCheck = unsafe { ffi::state::<dyn LazyCheck>(state) };
    let run = || -> Result<(), Error> {
        // SAFETY: einheit's context, point and sink, valid for the call.
        let ctx = unsafe { ctx_of(ctx) }?;
        // SAFETY: as above.
        let x = unsafe { point_of(x, len, ctx.lp.n_cols) }?;
        // SAFETY: as above; the sink is used by this call alone.
        let raw = unsafe { rows.as_mut() }.ok_or("no place for rows")?;
        l.check(&ctx, x, &mut Rows { raw })
    };
    // SAFETY: einheit's error.
    unsafe { ffi::guard(error, run) }
}

static LAZY_TABLE: EhMipLazyTable = EhMipLazyTable {
    size: size_of::<EhMipLazyTable>(),
    create: Some(lazy_create),
    destroy: Some(lazy_destroy),
    calls: EH_CALLS_CONCURRENT,
    check: Some(lazy_check),
};

pub(crate) fn lazy(plugin: Plugin, name: &str, factory: Factory<dyn LazyCheck>) -> Plugin {
    let data: &'static Factory<dyn LazyCheck> = Box::leak(Box::new(factory));
    // SAFETY: `LAZY_TABLE` is the lazy kind's table and a static; `data` is leaked and is what
    // `lazy_create` reads.
    unsafe {
        plugin.foreign_item(
            EH_KIND_MIP_LAZY,
            name,
            std::ptr::from_ref(&LAZY_TABLE).cast(),
            std::ptr::from_ref(data).cast(),
        )
    }
}
