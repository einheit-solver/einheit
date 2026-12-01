//! The single-racer branch-and-bound loop.
//!
//! One racer, no fabric: pop a node (plunge target first, best-bound on backtrack) → prune
//! against the cached incumbent (the [`PruneRule`] cutoff, never-over-prune) → rebuild the bound
//! trail → [`reoptimize`] the node LP by dual warm-start → dispatch on the outcome
//! {Infeasible: prune · integral: verify-then-incumbent · fractional: branch, plunge one child}.
//! A racer solves every node it picks up **to completion** — no mid-solve polling, no bail
//! (racer speed comes first).
//!
//! **Key space.** All bound/incumbent comparisons run in *minimization key space*:
//! `key(v) = v` for a `Minimize` model, `key(v) = -v` for `Maximize` — one comparator, no
//! sense-branching on the hot path. Reported values are mapped back to the model's sense.

use crate::lp::presolve::{DefaultPresolve, PresolveResult, PresolveStatus, Presolver, Reductions};
use crate::lp::simplex::ReoptDualForm;
use crate::lp::solution::BasisStatus;
use crate::lp::{
    Driver, EdgeWeightMode, LpReopt, Model, Options as LpOptions, PresolveMode, Sense,
    Solution as LpSolution, Status as LpStatus, StopReason, WarmStart, reoptimize,
    solve as lp_solve,
};
use crate::mip::brancher::{
    BranchDir, BranchHistory, Brancher, Branching, MostFractional, NodeView, ProbeHelpers,
    ProbeLedger, ProbeOutcome, Pseudocost,
};
use crate::mip::clique::{self, CliqueTable};
use crate::mip::conflict::{self, Analyzer, ConflictReport, Explainer, ModelRows, Proof};
use crate::mip::cuts::root::{Round, Separation};
use crate::mip::cuts::{self, RootCutParams, RootCutStops};
use crate::mip::cuts::{Cut, Family};
use crate::mip::dive;
use crate::mip::dual_agg;
use crate::mip::fabric::{
    self, Claimed, Donated, Found, Halt, HeurJob, JobFeatures, OuterHalt, Polled, Postsolve,
    RacedProbe, Shared, Work,
};
use crate::mip::fixprop;
use crate::mip::fj;
use crate::mip::fp;
use crate::mip::fra;
use crate::mip::fra_eq;
use crate::mip::incumbent::{self, Incumbent};
use crate::mip::indicator::{self, IndicatorModel, Sides};
use crate::mip::job_data::{Carry, HeurKind, JobItem};
use crate::mip::lexred::LexPerm;
use crate::mip::live::{PathVersion, Version};
use crate::mip::local_mip;
use crate::mip::memory::{MemoryWatch, Pressure, SPILL_HARD};
use crate::mip::orbitope::{self, Entry, PackingOrbitope};
use crate::mip::parity::{self, ParityOutcome, ParityReport};
use crate::mip::plugin::{self, Call, Heuristic, LpService, Placement, Separator};
use crate::mip::probing::Implications;
use crate::mip::probing::{self, ProbeBudget, ProbeReport};
use crate::mip::propagate::{Infeasible, NodeBox, Propagator, RowView, Tolerances};
use crate::mip::prune::{self, PruneRule};
use crate::mip::pump::EventPump;
use crate::mip::redcost::Certificate;
use crate::mip::reporter::{Phase, Reporter, SearchEvent, Silent};
use crate::mip::restart;
use crate::mip::schedule;
use crate::mip::spill::{Batch, SpillStats};
use crate::mip::strengthen;
use crate::mip::submip;
use crate::mip::symmetry::{self, ChainChoice, ChainOffer, SymmetryReport};
use crate::mip::tempering;
use crate::mip::tree::{Basis, BranchStep, NodeId, PackedBasis, Tree, TreeMemory};
use crate::mip::{ClosedRootRestart, ClosedRootTrigger, Options, RootLp, Share, Solution, Status};
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// The longest resolvent that joins the relaxation as a conflict row
/// ([`Options::conflict_resolve`]). Provisional, not fitted: about popso's conflict length on
/// the seat that motivated it.
const CONFLICT_CUT_LEN: usize = 32;
/// Resolvents a racer gathers before they join the relaxation as one batch of live rows: each
/// batch is a version of the relaxation. Provisional, not fitted.
const CONFLICT_CUT_BATCH: usize = 16;
/// The most conflict rows one racer adds. Provisional, not fitted.
const CONFLICT_CUT_MAX: usize = 512;
/// The node LPs a conflict row may go without binding before it leaves the relaxation.
/// Provisional, not fitted: a node LP pays for every row it carries.
const CONFLICT_CUT_AGE: u64 = 1_000;
/// The most mutation rounds the root's job runs while each finds a better point
/// ([`Options::mutation_root`]). Provisional, not fitted.
const ROOT_MUTATION_ROUNDS: usize = 8;

/// [`search_with`] for a search run as a heuristic inside another: it stops, as a
/// controller would stop it, once the search whose halt code is `outer` halts. It races at most
/// `threads` racers and starts no thread beside them ([`nested_options`]). A sub-MIP fixes most
/// of its columns, so the search runs on `lp` without its fixed columns ([`without_fixed`]) and
/// its point is filled back to `lp`'s columns: the presolve removes a fixed column from each row
/// it is in one at a time, which on a long row costs far more than leaving it out.
pub(crate) fn solve_within<Br: Brancher>(
    lp: &Model,
    opts: &Options,
    brancher: Br,
    outer: &OuterHalt<'_>,
    threads: usize,
) -> Solution {
    let start = Instant::now();
    let opts = &nested_options(opts, threads);
    let compact = without_fixed(lp);
    let mut sol = race(
        compact.as_ref().map_or(lp, |(model, _)| model),
        opts,
        brancher,
        &mut Silent,
        MemoryWatch::for_process(opts.memory_limit),
        start,
        Some(outer),
    );
    if let Some((_, kept)) = compact
        && !sol.x.is_empty()
    {
        let mut x = lp.col_lower.clone();
        for (k, &j) in kept.iter().enumerate() {
            x[j] = sol.x[k];
        }
        sol.x = x;
    }
    sol
}

/// `lp` without its fixed columns, and the indices of the columns kept; `None` when no column is
/// fixed or every one is (a search on no column has no point to report). Each fixed column's value moves into the sides of the rows it is in and into the
/// objective's offset, so a point of the smaller model, filled with the fixed values, is a point
/// of `lp` with the same objective.
fn without_fixed(lp: &Model) -> Option<(Model, Vec<usize>)> {
    let kept: Vec<usize> = (0..lp.num_cols())
        .filter(|&j| lp.col_lower[j] != lp.col_upper[j])
        .collect();
    if kept.is_empty() || kept.len() == lp.num_cols() {
        return None;
    }
    let mut row_lower = lp.row_lower.clone();
    let mut row_upper = lp.row_upper.clone();
    let mut obj_offset = lp.obj_offset;
    let mut kept_at = vec![false; lp.num_cols()];
    for &j in &kept {
        kept_at[j] = true;
    }
    for j in (0..lp.num_cols()).filter(|&j| !kept_at[j]) {
        let v = lp.col_lower[j];
        obj_offset += lp.obj[j] * v;
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let (i, a) = (lp.row_idx[k], lp.val[k]);
            row_lower[i] -= a * v;
            row_upper[i] -= a * v;
        }
    }
    let mut col_ptr = Vec::with_capacity(kept.len() + 1);
    let (mut row_idx, mut val) = (Vec::new(), Vec::new());
    col_ptr.push(0);
    for &j in &kept {
        let range = lp.col_ptr[j]..lp.col_ptr[j + 1];
        row_idx.extend_from_slice(&lp.row_idx[range.clone()]);
        val.extend_from_slice(&lp.val[range]);
        col_ptr.push(row_idx.len());
    }
    let pick = |v: &[f64]| kept.iter().map(|&j| v[j]).collect::<Vec<f64>>();
    let model = Model {
        name: lp.name.clone(),
        sense: lp.sense,
        obj: pick(&lp.obj),
        obj_offset,
        col_ptr,
        row_idx,
        val,
        col_lower: pick(&lp.col_lower),
        col_upper: pick(&lp.col_upper),
        row_lower,
        row_upper,
        col_type: kept.iter().map(|&j| lp.col_type[j]).collect(),
        col_names: if lp.col_names.is_empty() {
            Vec::new()
        } else {
            kept.iter().map(|&j| lp.col_names[j].clone()).collect()
        },
        row_names: lp.row_names.clone(),
    };
    Some((model, kept))
}

/// The options a search run inside another runs under, the **sub-search profile**: `opts` on at
/// most `threads` racers (at least one, and never more than `opts` asks for), with no heuristics
/// worker, no cutoff prober, no probing after a restart, a root LP that races no interior-point
/// thread, and no restart. The profile is owned here, not by a setting: a sub-MIP, a crossover
/// and a closed-root RENS run under it, and `the_sub_search_profile_overrides_exactly_its_listed_fields`
/// pins the list. The caller grants the threads: its own,
/// plus racers that wait idle and cannot be woken while the sub-search runs. A sub-MIP thus
/// never takes the search over its thread budget, where eight racers each running an
/// eight-racer sub-MIP would load 64 threads (USER-directed, 2026-11-14).
fn nested_options(opts: &Options, threads: usize) -> Options {
    Options {
        workers: Some(threads.clamp(1, opts.checked_crew().workers)),
        racers: Share::Auto,
        heuristic_workers: Share::Auto,
        jumpers: Share::Auto,
        heuristic_queue: false,
        probing_cutoff: false,
        // A search inside another is run for a point within a node budget: a restart of it
        // does not probe again ([`Options::restart_probe_again`] is the search's own).
        restart_probe_again: false,
        root_lp: match opts.root_lp {
            RootLp::Race => RootLp::Dual,
            one => one,
        },
        // A search inside another is run for a point within a node budget: a restart on its
        // root's fixings ([`Options::restart`]) would spend that budget on a second root.
        restart: false,
        ..opts.clone()
    }
}

/// Solve `lp` as a MIP with the rule `brancher`: the search [`solve`](crate::mip::solve) runs once it
/// has created the rule [`Options::brancher`] names, and what the MIP search's own callers (the
/// command line, the feasibility probe) call with a rule they hold.
#[must_use]
pub(crate) fn search_with<Br: Brancher>(lp: &Model, opts: &Options, brancher: Br) -> Solution {
    search_reported(lp, opts, brancher, &mut Silent)
}

/// [`search_with`] with a [`Reporter`]. Both are monomorphized in; [`Silent`]
/// (`ACTIVE = false`) makes every reporting site statically dead — [`search_with`] IS this
/// function under `Silent`, cycle-identical to a build without the seam. The caller owns the
/// reporter and calls [`Reporter::on_done`] itself after the solve.
#[must_use]
pub(crate) fn search_reported<Br: Brancher, R: Reporter>(
    lp: &Model,
    opts: &Options,
    brancher: Br,
    rep: &mut R,
) -> Solution {
    // The solve clock starts here, before the MIP-mode presolve, so `wall_secs` and the time
    // limit cover every stage of the solve, as the field's own clocks do.
    let start = Instant::now();
    if let Err(why) = opts.crew() {
        crate::mip::reporter::note!("einheit mip: the search's threads do not add up: {why}");
        return not_started(lp, opts);
    }
    race(
        lp,
        opts,
        brancher,
        rep,
        MemoryWatch::for_process(opts.memory_limit),
        start,
        None,
    )
}

/// Solve `lp` as a MIP with the rule [`Options::brancher`] names (the default rule without one,
/// as [`solve`](crate::mip::solve)), reporting the search to `rep`. The reporter is monomorphized in;
/// [`Silent`] makes every reporting site statically dead, and `solve` is this function under
/// `Silent`. The caller owns the reporter and calls [`Reporter::on_done`] itself after the solve.
#[must_use]
pub fn solve_reported<R: Reporter>(lp: &Model, opts: &Options, rep: &mut R) -> Solution {
    let opts = &*honoured(opts);
    let rule = opts
        .brancher
        .clone()
        .unwrap_or_else(crate::mip::settings::default_brancher);
    match rule.create() {
        Ok(brancher) => search_reported(lp, opts, brancher, rep),
        Err(error) => refused(lp, opts, &rule, &error),
    }
}

/// `opts` with a time limit the solve can honour ([`crate::lp::deadline::time_limit`]): a NaN,
/// infinite or unrepresentably distant limit is no limit, a negative one is zero seconds. Every
/// budget the search derives from the limit is then finite, so no deadline built from one panics.
fn honoured(opts: &Options) -> Cow<'_, Options> {
    let limit = crate::lp::deadline::time_limit(opts.time_limit);
    if limit.map(f64::to_bits) == opts.time_limit.map(f64::to_bits) {
        Cow::Borrowed(opts)
    } else {
        Cow::Owned(Options {
            time_limit: limit,
            ..opts.clone()
        })
    }
}

/// A solve that did not start because its branching rule could not be created: status
/// [`Status::Unknown`], no point and no bound. [`plugin::brancher`] creates the rule once when it
/// resolves it, so this is a plugin whose `create` failed on a later solve.
fn refused(
    lp: &Model,
    opts: &Options,
    rule: &plugin::BranchingRule,
    error: &impl std::fmt::Display,
) -> Solution {
    crate::mip::reporter::note!(
        "einheit mip: the branching rule `{}` could not be created: {error}",
        rule.name()
    );
    not_started(lp, opts)
}

/// A solve that did not start: status [`Status::Unknown`], no point and no bound.
fn not_started(lp: &Model, opts: &Options) -> Solution {
    let memory = MemoryWatch::for_process(opts.memory_limit);
    let shared = Shared::new_at(lp, None, opts, 1.0, 1, memory, Instant::now());
    finish(shared, Outcome::at_root(Status::Unknown, f64::NEG_INFINITY))
}

/// Solve `model` — a MIP with indicator constraints ([`crate::mip::indicator`]) — with the rule
/// [`Options::brancher`] names, most-fractional without one. Without indicators it is
/// [`solve`](crate::mip::solve) on `model.lp` with that rule, the same search.
///
/// The racers search `model.lp` with a row appended per indicator side ([`indicator::lower`]):
/// with a slack column of its own, or with [`Options::indicator_big_m_rows`] the side's big-M row
/// where coupling bounds it. Every incumbent is carried back to `model.lp`'s columns and checked
/// against every indicator before it counts. The parity check ([`Options::parity`]) reads the
/// model the racers search, where every indicator row carries a continuous slack or is an
/// inequality, and so takes no part. Neither [`Options::presolve`] nor [`Options::probing`] is
/// applied.
///
/// An unbounded root relaxation proves nothing here — the indicators it leaves out can bound
/// every point — so the model is split on an indicator instead: searched once with its row an
/// ordinary row and once without it, its binary fixed in each, and the two answers combined.
///
/// # Panics
/// When an indicator is malformed ([`IndicatorModel::check`]).
#[must_use]
pub fn solve_model(model: &IndicatorModel, opts: &Options) -> Solution {
    let opts = &*honoured(opts);
    let Some(rule) = &opts.brancher else {
        return solve_model_deciding(model, opts, &mut MostFractional);
    };
    match rule.create() {
        Ok(mut brancher) => solve_model_deciding(model, opts, &mut brancher),
        Err(error) => refused(&model.lp, opts, rule, &error),
    }
}

/// [`solve_model`], one level of [`split_on_indicator`]'s recursion.
fn solve_model_deciding<Br: Brancher>(
    model: &IndicatorModel,
    opts: &Options,
    brancher: &mut Br,
) -> Solution {
    if model.indicators.is_empty() {
        return search_with(&model.lp, opts, &mut *brancher);
    }
    if let Err(why) = model.check() {
        panic!("a malformed indicator: {why}");
    }
    let start = Instant::now();
    let implied = opts
        .indicator_coupling
        .then(|| implied_bounds(&model.lp, opts));
    let (searched, sides) = indicator::lower(
        model,
        implied.as_ref().map(|(lower, upper)| indicator::Coupling {
            lower,
            upper,
            big_m_rows: opts.indicator_big_m_rows,
        }),
    );
    let memory = MemoryWatch::for_process(opts.memory_limit);
    let (parity, bounds) = if opts.parity {
        parity::check_and_tighten(&searched, opts.feas_tol)
    } else {
        (ParityReport::OFF, Vec::new())
    };
    let searched = if bounds.is_empty() {
        searched
    } else {
        with_bounds(&searched, &bounds)
    };
    let mut sol = if parity.outcome == ParityOutcome::Infeasible {
        // The unconditional equations contradict each other modulo 2: no integer point exists.
        let shared = Shared::new_at(&model.lp, None, opts, 1.0, 1, memory, start);
        finish(shared, Outcome::at_root(Status::Infeasible, f64::INFINITY))
    } else {
        race_on_indicators(
            &searched,
            &model.lp,
            &sides,
            opts,
            &mut *brancher,
            &mut Silent,
            memory,
            start,
        )
    };
    sol.parity = parity;
    sol.indicator_couplings = sides.couplings() as u64;
    if sol.status == Status::Unknown && sol.root_unbounded {
        return split_on_indicator(model, opts, brancher, start, sol);
    }
    sol
}

/// Search `model` with its first indicator decided both ways, and combine: the model's points
/// are the union of the two children's, so it is unbounded when a child is, infeasible when both
/// are, and otherwise its optimum is the better child's. A child with one indicator fewer can
/// split again while its relaxation stays unbounded; every split removes an indicator, so the
/// recursion ends. Each child runs on the budget the earlier ones left. `undecided` is the search
/// that asked for the split, returned when `z`'s bounds admit neither value.
fn split_on_indicator<Br: Brancher>(
    model: &IndicatorModel,
    opts: &Options,
    brancher: &mut Br,
    start: Instant,
    undecided: Solution,
) -> Solution {
    let mut children: Vec<Solution> = Vec::with_capacity(2);
    for on in [true, false] {
        let Some(child) = model.decide(0, on) else {
            continue;
        };
        let nodes: u64 = children.iter().map(|c| c.nodes).sum();
        let child_opts = Options {
            time_limit: opts
                .time_limit
                .map(|limit| (limit - start.elapsed().as_secs_f64()).max(0.0)),
            node_limit: opts.node_limit.map(|cap| cap.saturating_sub(nodes)),
            ..opts.clone()
        };
        children.push(solve_model_deciding(&child, &child_opts, brancher));
    }
    combine_split(model.lp.sense, children).unwrap_or(undecided)
}

/// The answer for a model whose points are the union of `children`'s, `None` without a child.
fn combine_split(sense: Sense, children: Vec<Solution>) -> Option<Solution> {
    let better = |a: f64, b: f64| match sense {
        Sense::Minimize => a < b,
        Sense::Maximize => a > b,
    };
    let nodes = children.iter().map(|c| c.nodes).sum();
    let lp_iters = children.iter().map(|c| c.lp_iters).sum();
    let proven = |s: Status| matches!(s, Status::Optimal | Status::Infeasible);
    // The status of the union: unbounded wins outright; otherwise a proof needs both children's.
    let status = if children.iter().any(|c| c.status == Status::Unbounded) {
        Status::Unbounded
    } else if let Some(open) = children.iter().find(|c| !proven(c.status)) {
        open.status
    } else if children.iter().all(|c| c.status == Status::Infeasible) {
        Status::Infeasible
    } else {
        Status::Optimal
    };
    // The point reported: the unbounded child's, or the better incumbent.
    let mut chosen: Option<Solution> = None;
    let mut dual_bound: Option<f64> = None;
    for child in children {
        if child.status != Status::Infeasible {
            dual_bound = Some(match dual_bound {
                None => child.dual_bound,
                Some(d) if child.dual_bound.is_nan() || d.is_nan() => f64::NAN,
                Some(d) if better(child.dual_bound, d) => child.dual_bound,
                Some(d) => d,
            });
        }
        let replace = match &chosen {
            None => true,
            Some(c) if status == Status::Unbounded => {
                child.status == Status::Unbounded && c.status != Status::Unbounded
            }
            Some(c) => {
                !child.x.is_empty() && (c.x.is_empty() || better(child.objective, c.objective))
            }
        };
        if replace {
            chosen = Some(child);
        }
    }
    let mut sol = chosen?;
    sol.status = status;
    sol.nodes = nodes;
    sol.lp_iters = lp_iters;
    sol.root_unbounded = false;
    (sol.dual_bound, sol.gap) = match status {
        Status::Optimal => (sol.objective, 0.0),
        Status::Infeasible => (
            match sense {
                Sense::Minimize => f64::INFINITY,
                Sense::Maximize => f64::NEG_INFINITY,
            },
            f64::INFINITY,
        ),
        _ => {
            let db = dual_bound.unwrap_or(f64::NAN);
            let gap = if sol.objective.is_nan() || !db.is_finite() {
                f64::INFINITY
            } else {
                (sol.objective - db).abs() / sol.objective.abs().max(1.0)
            };
            (db, gap)
        }
    };
    Some(sol)
}

/// The bounds `lp`'s rows imply on its columns, for an indicator's coupling to read its `M` from:
/// the model's bounds tightened by propagating every row, within [`ROOT_PROP_PASSES`]. Every
/// feasible point lies in them. A model whose rows propagation proves infeasible gets its own
/// bounds back, and the search finds the infeasibility.
fn implied_bounds(lp: &Model, opts: &Options) -> (Vec<f64>, Vec<f64>) {
    let rows = RowView::new(lp);
    let mut prop = Propagator::new(lp, &rows);
    prop.load(&[]);
    prop.seed_all_rows();
    let tol = Tolerances {
        feas: opts.feas_tol,
        int: opts.int_tol,
    };
    match prop.propagate(lp, tol, prop_work(ROOT_PROP_PASSES, rows.nnz())) {
        Ok(()) => (prop.lower().to_vec(), prop.upper().to_vec()),
        Err(_) => (lp.col_lower.clone(), lp.col_upper.clone()),
    }
}

/// The search behind every entry point, with its memory watch passed in (tests pass one with a
/// gauge they control) and the instant the solve started, which its clock and time limit count
/// from. With [`Options::presolve`] the racers search the model einheit-lp's presolve reduces
/// in its MIP mode, and every incumbent is carried back to `lp` through the reduction log
/// ([`Shared::to_original`]).
fn race<Br: Brancher, R: Reporter>(
    lp: &Model,
    opts: &Options,
    brancher: Br,
    rep: &mut R,
    memory: MemoryWatch,
    start: Instant,
    outer: Option<&OuterHalt<'_>>,
) -> Solution {
    let as_given;
    let opts = match on_model_as_given(opts) {
        Some(o) => {
            as_given = o;
            &as_given
        }
        None => opts,
    };
    let (parity, bounds) = if opts.parity {
        parity::check_and_tighten(lp, opts.feas_tol)
    } else {
        (ParityReport::OFF, Vec::new())
    };
    // The bounds the determined parities give hold at every integer point of `lp`: the search
    // runs on `lp` with them.
    let tightened;
    let lp = if bounds.is_empty() {
        lp
    } else {
        tightened = with_bounds(lp, &bounds);
        &tightened
    };
    let mut sol = if parity.outcome == ParityOutcome::Infeasible {
        // The equations contradict each other modulo 2: no integer point exists.
        let shared = Shared::new_at(lp, None, opts, 1.0, 1, memory, start);
        finish(shared, Outcome::at_root(Status::Infeasible, f64::INFINITY))
    } else {
        race_model(lp, opts, brancher, rep, memory, start, outer)
    };
    sol.parity = parity;
    sol
}

/// The options a search with a plugin's separator or lazy-constraint check runs under, when it
/// has one: the model as given, so the rows they write are over the columns the user wrote and a
/// constraint the model leaves out cannot be presolved, symmetry-reduced or restarted past. The
/// presolve's dual reductions, the symmetry handling and a restart's presolve all assume the
/// model holds every constraint. `None` without one.
fn on_model_as_given(opts: &Options) -> Option<Options> {
    (!opts.separators.is_empty() || !opts.lazy.is_empty()).then(|| Options {
        presolve: false,
        symmetry: false,
        restart: false,
        ..opts.clone()
    })
}

/// [`race`] past the parity check: the search of `lp`, on the presolved model when
/// [`Options::presolve`] asks for it.
fn race_model<Br: Brancher, R: Reporter>(
    lp: &Model,
    opts: &Options,
    mut brancher: Br,
    rep: &mut R,
    memory: MemoryWatch,
    start: Instant,
    outer: Option<&OuterHalt<'_>>,
) -> Solution {
    if !opts.presolve {
        return race_restarting(
            lp,
            lp,
            None,
            None,
            Carried::default(),
            opts.probing_race,
            opts,
            brancher,
            rep,
            memory,
            start,
            outer,
            opts.max_restarts,
        );
    }
    let presolve = |model: &Model| {
        DefaultPresolve::shipped()
            .mip_mode(opts.int_tol, opts.feas_tol)
            .dominated_pairs(opts.presolve_dominated_pairs)
            .keep_row_substitution(opts.presolve_keep_row)
            .presolve(model)
    };
    let first = presolve(lp);
    // Dual aggregation on the presolved model: the pairs become equations, and a second presolve
    // substitutes them out, so its postsolve carries them back ([`dual_agg`]).
    let pairs = if opts.dual_aggregation && first.status != PresolveStatus::Infeasible {
        dual_agg::dual_aggregations(&first.model)
    } else {
        Vec::new()
    };
    // Cliques of pairs of rows whose parts over the other columns cancel, written in as rows
    // ([`clique::paired_cliques`]): every node's relaxation then has them.
    let cliques = if opts.clique_paired_rows && first.status != PresolveStatus::Infeasible {
        clique::paired_cliques(&first.model)
    } else {
        Vec::new()
    };
    let second = (!pairs.is_empty() || !cliques.is_empty())
        .then(|| {
            let with_pairs = if pairs.is_empty() {
                Cow::Borrowed(&first.model)
            } else {
                Cow::Owned(dual_agg::with_equations(&first.model, &pairs))
            };
            presolve(&clique::with_clique_rows(&with_pairs, &cliques))
        })
        .filter(|p| p.status != PresolveStatus::Infeasible);
    let presolved = second.as_ref().unwrap_or(&first);
    let sizes = (
        (lp.num_rows(), lp.num_cols()),
        (presolved.model.num_rows(), presolved.model.num_cols()),
    );
    let mut sol = if presolved.status == PresolveStatus::Infeasible {
        // The presolve's MIP mode proved that no integer point exists.
        let shared = Shared::new_at(lp, None, opts, 1.0, 1, memory, start);
        finish(shared, Outcome::at_root(Status::Infeasible, f64::INFINITY))
    } else if outer_halted(outer) {
        // The search this one runs inside halted while it presolved: it stops here, proving
        // nothing.
        let dir = match lp.sense {
            Sense::Minimize => 1.0,
            Sense::Maximize => -1.0,
        };
        let shared = Shared::new_at(lp, None, opts, dir, 1, memory, start);
        finish(shared, Outcome::at_root(Status::Stopped, f64::NEG_INFINITY))
    } else {
        let post = |x: &[f64]| match &second {
            Some(p) => first.reductions.postsolve(&p.reductions.postsolve(x)),
            None => first.reductions.postsolve(x),
        };
        let (mut sol, as_given) = race_presolved(
            &presolved.model,
            lp,
            &post,
            opts,
            &mut brancher,
            rep,
            memory,
            start,
            outer,
        );
        if !as_given {
            sol.presolved = Some(sizes);
            sol.dual_aggregated = if second.is_some() { pairs.len() } else { 0 };
            sol.paired_clique_rows = if second.is_some() { cliques.len() } else { 0 };
        }
        return sol;
    };
    sol.presolved = Some(sizes);
    sol
}

/// The search of `presolved`, its points carried to `lp` through `post`. When `lp` rejected a
/// point the presolved model accepted and the search ended `unknown`, the reduction does not hold
/// for `lp` within the tolerances and the search proved nothing: `lp` is then searched as given,
/// without presolve, on the budget left. Returns the solution and whether it is that search's.
#[allow(clippy::too_many_arguments)]
fn race_presolved<Br: Brancher, R: Reporter>(
    presolved: &Model,
    lp: &Model,
    post: Postsolve<'_>,
    opts: &Options,
    brancher: &mut Br,
    rep: &mut R,
    memory: MemoryWatch,
    start: Instant,
    outer: Option<&OuterHalt<'_>>,
) -> (Solution, bool) {
    let on_presolved = race_restarting(
        presolved,
        lp,
        Some(post),
        None,
        Carried::default(),
        opts.probing_race,
        opts,
        &mut *brancher,
        rep,
        memory.clone(),
        start,
        outer,
        opts.max_restarts,
    );
    if on_presolved.status != Status::Unknown || on_presolved.postsolve_rejects == 0 {
        return (on_presolved, false);
    }
    let as_given = Options {
        node_limit: opts
            .node_limit
            .map(|cap| cap.saturating_sub(on_presolved.nodes)),
        ..opts.clone()
    };
    let mut sol = race_restarting(
        lp,
        lp,
        None,
        None,
        Carried::default(),
        opts.probing_race,
        &as_given,
        &mut *brancher,
        rep,
        memory,
        start,
        outer,
        opts.max_restarts,
    );
    sol.nodes += on_presolved.nodes;
    sol.lp_iters += on_presolved.lp_iters;
    sol.postsolve_rejects += on_presolved.postsolve_rejects;
    sol.postsolve_repairs += on_presolved.postsolve_repairs;
    (sol, true)
}

/// [`race_on`], started over from its root each time the root asks for a restart while restarts
/// are left ([`Options::restart`]). The restarted model is presolved again when
/// [`Options::presolve`] is on, mapped back through both presolves, and its search starts
/// from `seed`: the incumbent found so far, in `orig`'s space. With `probe_race`, probing races
/// this search's root ([`Options::probing_race`]); a restarted search probes again only with
/// [`Options::restart_probe_again`].
/// The conflicts probing found carry to the restarted search through its presolve
/// ([`carry_conflicts`]); `carried` are those this search starts with.
#[allow(clippy::too_many_arguments)]
fn race_restarting<Br: Brancher, R: Reporter>(
    lp: &Model,
    orig: &Model,
    post: Option<Postsolve<'_>>,
    seed: Option<Incumbent>,
    carried: Carried,
    probe_race: bool,
    opts: &Options,
    brancher: Br,
    rep: &mut R,
    memory: MemoryWatch,
    start: Instant,
    outer: Option<&OuterHalt<'_>>,
    restarts_left: u32,
) -> Solution {
    // The restarted search's rule, taken before this search spends the brancher; a rule that
    // cannot start over never restarts.
    let next = if (opts.restart || probe_race) && restarts_left > 0 {
        brancher.fresh()
    } else {
        None
    };
    let seeded = seed.is_some();
    let inherited = carried.closed_after_move;
    let was_spent = carried.restart_spent;
    let floor_in = carried.floor;
    let (mut sol, restart) = race_on(
        lp,
        orig,
        post,
        seed,
        carried,
        next.is_some(),
        probe_race,
        opts,
        brancher,
        rep,
        memory.clone(),
        start,
        outer,
    );
    if seeded {
        proven_by_seed(&mut sol);
    }
    let (
        Some((model, fixed, prepared, conflicts, closed, orbitopes, point, root_time, pool)),
        Some(next),
    ) = (restart, next)
    else {
        return sol;
    };
    // Every way a search restarts, at its root or from the tree, ends here.
    if R::ACTIVE {
        rep.on_phase(&Phase::Restart { fixed }, start.elapsed().as_secs_f64());
    }
    // A search whose root adopted the closed-root loop ([`Options::closed_root_loop`]) restarts
    // in its shape: clique and zero-half cuts, no bound tail-off, the binding freeze. Where the
    // adopted loop followed a shipped loop that had moved the bound, the restarted loop stops
    // as [`Options::closed_root_restart_stop`] says.
    // A search that restarted after a moved shipped loop keeps that stop through later restarts.
    let closed = closed.map(|shape| {
        if inherited {
            ClosedShape::AfterMove
        } else {
            shape
        }
    });
    let after_move = inherited || closed == Some(ClosedShape::AfterMove);
    let closed_opts;
    let opts = if let Some(shape) = closed {
        closed_opts = closed_shape_options(opts, shape);
        &closed_opts
    } else {
        opts
    };
    let seed = (!sol.objective.is_nan()).then(|| Incumbent {
        x: sol.x.clone(),
        objective: sol.objective,
    });
    // The root bound this search reached bounds every point the restarted search may find: its
    // model holds the points better than the incumbent, and they lie in this root's relaxation.
    // An incumbent the restarted search finds at it is optimal ([`Shared::with_floor`]).
    let dir = match orig.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    let floor = [
        floor_in,
        sol.root_cut_bound
            .is_finite()
            .then_some(dir * sol.root_cut_bound),
    ]
    .into_iter()
    .flatten()
    .reduce(f64::max);
    // The incumbent as a point of the restarted model, when the search carries one.
    let point = point.filter(|_| opts.restart_reference);
    // The solution pool as points of the restarted model ([`Options::restart_pool`]).
    let pool: Vec<Arc<Vec<f64>>> = if opts.restart_pool { pool } else { Vec::new() };
    // A restart that removed too few of the free integer columns is the last on root fixings
    // ([`Options::restart_min_reduction`]): the search it starts, and those after it, keep
    // their trees.
    let restart_spent = was_spent || removed_share(lp, &model) < opts.restart_min_reduction;
    // Orbitopes the restart's presolve does not let it carry ([`orbitopes_through`]).
    let mut dropped = 0;
    let mut later = if opts.presolve {
        let presolved = DefaultPresolve::shipped()
            .mip_mode(opts.int_tol, opts.feas_tol)
            .dominated_pairs(opts.presolve_dominated_pairs)
            .keep_row_substitution(opts.presolve_keep_row)
            .presolve(&model);
        if presolved.status == PresolveStatus::Infeasible {
            sol.restarts += 1;
            sol.restart_fixed += fixed as u64;
            restarted_model_is_empty(&mut sol, lp.sense);
            return sol;
        }
        let post2 = |x: &[f64]| {
            let y = presolved.reductions.postsolve(x);
            match post {
                Some(p) => p(&y),
                None => y,
            }
        };
        let map = presolved.reductions.reduced_columns();
        let (orbitopes, not_carried) = orbitopes_through(&orbitopes, &presolved, &map, &model);
        dropped = not_carried;
        let carried = Carried {
            conflicts: carry_conflicts(&conflicts, &map),
            orbitopes,
            restarted: true,
            rounds_done: prepared,
            closed_after_move: after_move,
            reference: point.map(|x| carry_point(&x, Some(&map), &presolved.model)),
            pool: pool
                .iter()
                .map(|x| carry_point(x, Some(&map), &presolved.model))
                .collect(),
            root_time,
            restart_spent,
            floor,
        };
        race_restarting(
            &presolved.model,
            orig,
            Some(&post2),
            seed,
            carried,
            probe_race && opts.restart_probe_again,
            opts,
            next,
            rep,
            memory,
            start,
            outer,
            restarts_left - 1,
        )
    } else {
        race_restarting(
            &model,
            orig,
            post,
            seed,
            Carried {
                conflicts,
                orbitopes,
                restarted: true,
                rounds_done: prepared,
                closed_after_move: after_move,
                reference: point.map(|x| carry_point(&x, None, &model)),
                pool: pool.iter().map(|x| carry_point(x, None, &model)).collect(),
                root_time,
                restart_spent,
                floor,
            },
            probe_race && opts.restart_probe_again,
            opts,
            next,
            rep,
            memory,
            start,
            outer,
            restarts_left - 1,
        )
    };
    later.restarts += 1;
    later.restart_fixed += fixed as u64;
    carry_first_race(&mut later, &sol);
    keep_the_first_bound(&mut later, &sol);
    later.symmetry.orbitopes_dropped += dropped;
    later
}

/// Whether the search a search runs inside has halted ([`solve_within`]); `false` for a
/// search that runs inside none.
fn outer_halted(outer: Option<&OuterHalt<'_>>) -> bool {
    outer.is_some_and(OuterHalt::halted)
}

/// Whether a point another component found ends a Local-MIP search, with `incumbent` the search's
/// incumbent key, `best` the key of the search's own best point (`+inf` while it has none) and
/// `own` the key of the last incumbent the search installed. While the search has no point, any
/// incumbent ends it, and so does a point queued for the worker. Once it has one, only an
/// incumbent better than both its point and its own installed incumbent does: the search's point
/// is polished before it is installed, so its incumbent can beat the point it came from, and that
/// incumbent is still the search's own.
fn other_point_ends_search(incumbent: f64, best: f64, own: f64, job_waiting: bool) -> bool {
    if !best.is_finite() {
        return incumbent.is_finite() || job_waiting;
    }
    let mine = best.min(own);
    incumbent < mine - 1e-6 * mine.abs().max(1.0)
}

/// A search's request to restart: the model to restart on, the integer columns the root fixing
/// fixed, and the pairs of literals probing proved conflicting, for the restarted search's clique
/// table.
type Restarting = (
    Model,
    usize,
    bool,
    Vec<(u32, u32)>,
    Option<ClosedShape>,
    Vec<PackingOrbitope>,
    Option<Arc<Vec<f64>>>,
    Option<Duration>,
    Vec<Arc<Vec<f64>>>,
);

/// How the root that asks for a restart adopted the closed-root loop, which decides the stop
/// rule of the restarted root's loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClosedShape {
    /// After a shipped loop whose first round left the bound unmoved.
    Unmoved,
    /// After a shipped loop that had moved the bound: another trigger let the closed loop in.
    AfterMove,
}

/// What a restarted search carries from the search it restarts: probing's conflicts
/// ([`carry_conflicts`]) and the packing orbitopes node propagation fixed by
/// ([`carry_orbitopes`]).
#[derive(Debug, Default)]
struct Carried {
    conflicts: Vec<(u32, u32)>,
    orbitopes: Vec<PackingOrbitope>,
    /// Whether this search restarts an earlier one: the rounds before the search
    /// ([`Options::implied_strengthening`]) run in a restarted search, where the racing probe's
    /// result that caused the restart is in the model, and not in the first.
    restarted: bool,
    /// Whether the model to restart on already carries the rounds' work: the lead previewed them
    /// on the racing probe's result and restarted on that model, so the restarted search runs
    /// them no more.
    rounds_done: bool,
    /// Whether an earlier search of this chain restarted in the closed shape after a shipped
    /// loop that had moved the bound ([`ClosedShape::AfterMove`]): later restarts keep its stop.
    closed_after_move: bool,
    /// The incumbent of the search it restarts as a point of this search's model
    /// ([`carry_point`]), for the neighbourhoods its heuristics centre on the incumbent.
    reference: Option<Vec<f64>>,
    /// What the solve's first root took ([`Shared::root_time`]).
    root_time: Option<Duration>,
    /// Whether the chain of restarts on root fixings has ended ([`Shared::restart_spent`]).
    restart_spent: bool,
    /// The best root bound of the searches before this one, as a key ([`Shared::with_floor`]):
    /// an incumbent at it is optimal. `None` in the first search.
    floor: Option<f64>,
    /// The solution pool of the search it restarts, as points of this search's model
    /// ([`Options::restart_pool`]); empty in the first search.
    pool: Vec<Vec<f64>>,
}

/// The options of a search restarted in the closed shape: clique and zero-half cuts and the
/// binding freeze. After a shipped loop whose first round left the bound unmoved the restarted
/// root's loop runs with no bound tail-off. After one that had moved the bound it stops as
/// [`Options::closed_root_restart_stop`] says: as the shipped loop does, or with no tail-off.
fn closed_shape_options(opts: &Options, shape: ClosedShape) -> Options {
    let mut o = opts.clone();
    o.clique_cuts = true;
    o.zero_half_cuts = true;
    o.root_cut_freeze = cuts::Freeze::Binding;
    match (shape, o.closed_root_restart_stop) {
        (ClosedShape::AfterMove, ClosedRootRestart::Shipped) => {}
        (ClosedShape::Unmoved, _) | (ClosedShape::AfterMove, ClosedRootRestart::Open) => {
            o.root_cut_stops.tailoff = 0.0;
        }
    }
    o.cover_cuts = false;
    o
}

/// The orbitopes a search on `presolved`, a presolve of `model`, carries from the search of
/// `model`, and how many it does not carry. An orbitope keeps only the points whose matrix
/// columns are sorted, which loses no optimum of the model it was found on. A presolve that kept
/// every optimum of that model kept a sorted one, and the orbitopes go to its columns
/// ([`carry_orbitopes`]). One that kept an optimum and may have dropped others
/// ([`PresolveResult::keeps_every_optimum`]: a dominated column, twin or pair fixed, a row
/// pinned) need not have kept a sorted one, so none is carried, and the search of the presolved
/// model looks for that model's own symmetry.
fn orbitopes_through(
    orbitopes: &[PackingOrbitope],
    presolved: &PresolveResult,
    map: &[Option<usize>],
    model: &Model,
) -> (Vec<PackingOrbitope>, usize) {
    if presolved.keeps_every_optimum() {
        (carry_orbitopes(orbitopes, map, model), 0)
    } else {
        (Vec::new(), orbitopes.len())
    }
}

/// The packing orbitopes carried to a presolved model: each entry mapped through `map`
/// ([`crate::lp::presolve::Reductions::reduced_columns`]), and an entry presolve removed kept as
/// the value `model` fixes it at. An orbitope with an entry removed and not fixed is dropped. The
/// restarted search keeps the same sorted points the search it restarts kept, so it fixes by the
/// same orbitopes and finds no symmetry of its own ([`race_on`]).
fn carry_orbitopes(
    orbitopes: &[PackingOrbitope],
    map: &[Option<usize>],
    model: &Model,
) -> Vec<PackingOrbitope> {
    orbitopes
        .iter()
        .filter_map(|o| {
            o.mapped(|j| match map.get(j).copied().flatten() {
                Some(k) => Some(Entry::Column(k)),
                None if model.col_lower[j] == model.col_upper[j] => {
                    Some(Entry::Fixed(model.col_lower[j] > 0.5))
                }
                None => None,
            })
        })
        .collect()
}

/// The share of `before`'s free integer columns that `after`, the same columns under a
/// restart's bounds, fixes. `1.0` when `before` has none.
fn removed_share(before: &Model, after: &Model) -> f64 {
    let free = |m: &Model| {
        (0..m.num_cols())
            .filter(|&j| m.is_integer(j) && m.col_lower[j] < m.col_upper[j])
            .count()
    };
    let was = free(before);
    if was == 0 {
        return 1.0;
    }
    1.0 - free(after) as f64 / was as f64
}

/// A point of the model a search restarts from, carried to `model`, the model the restarted
/// search starts on: each column that kept its value through the restart's presolve (`map`,
/// [`crate::lp::presolve::Reductions::reduced_columns`]; `None` when the model was not presolved)
/// takes it, and every column is held to `model`'s bounds. A column with no unchanged image
/// takes its bound nearest zero. The result need not be a point of `model`.
fn carry_point(x: &[f64], map: Option<&[Option<usize>]>, model: &Model) -> Vec<f64> {
    let held = |j: usize, v: f64| v.max(model.col_lower[j]).min(model.col_upper[j]);
    let mut out: Vec<f64> = (0..model.num_cols()).map(|j| held(j, 0.0)).collect();
    match map {
        Some(map) => {
            for (&v, image) in x.iter().zip(map) {
                if let Some(j) = *image
                    && j < out.len()
                {
                    out[j] = held(j, v);
                }
            }
        }
        None => {
            for (j, &v) in x.iter().enumerate().take(out.len()) {
                out[j] = held(j, v);
            }
        }
    }
    out
}

/// Probing's conflicts carried to a presolved model: each literal's column mapped through `map`
/// ([`crate::lp::presolve::Reductions::reduced_columns`]), a pair dropped when either column has
/// no unchanged image there. A conflict holds at every point postsolve returns, so it holds at
/// every integer-feasible point of the presolved model on the columns it maps to.
fn carry_conflicts(conflicts: &[(u32, u32)], map: &[Option<usize>]) -> Vec<(u32, u32)> {
    let image = |l: u32| {
        let j = map.get((l / 2) as usize).copied().flatten()?;
        u32::try_from(2 * j).ok().map(|k| k | (l & 1))
    };
    conflicts
        .iter()
        .filter_map(|&(u, v)| Some((image(u)?, image(v)?)))
        .collect()
}

/// Whether `table` lacks one of probing's `conflicts` (pairs of literals, `2j` for `x_j = 1` and
/// `2j + 1` for `x_j = 0`): a conflict it holds adds nothing a restarted root's table would.
/// What the heuristics worker remembers between its Local-MIP searches.
struct LocalRuns {
    /// The incumbent key the last search started from; NaN before the first.
    searched: f64,
    /// Searches from an incumbent in a row that installed nothing.
    fruitless: u32,
}

impl Default for LocalRuns {
    fn default() -> Self {
        LocalRuns {
            searched: f64::NAN,
            fruitless: 0,
        }
    }
}

fn lacks_a_conflict(table: &CliqueTable, conflicts: &[(u32, u32)]) -> bool {
    conflicts.iter().any(|&(u, v)| !table.adjacent(u, v))
}

/// Whether a racing probe's result restarts the search: its bounds fix at least `share` of the
/// `free` free integer columns, or it brings conflicts the root's clique table `missed`.
fn restarts_on_probe(fixed: usize, free: usize, share: f64, missed: bool) -> bool {
    restart::triggers(fixed, free, share) || missed
}

/// A restarted search started from an incumbent and its model holds no better point: the
/// search ends `Infeasible`, and the incumbent is the optimum.
fn proven_by_seed(sol: &mut Solution) {
    if sol.status == Status::Infeasible && !sol.objective.is_nan() {
        proven_by_seed_at(sol);
    }
}

/// A restarted model holds no point at all. It holds every point better than the incumbent, so
/// with an incumbent that incumbent is optimal. Without one, the restart came from probing, whose
/// bounds hold for every integer point, so the model has none: `Infeasible`.
fn restarted_model_is_empty(sol: &mut Solution, sense: Sense) {
    if sol.objective.is_nan() {
        sol.status = Status::Infeasible;
        sol.dual_bound = match sense {
            Sense::Minimize => f64::INFINITY,
            Sense::Maximize => f64::NEG_INFINITY,
        };
        sol.gap = f64::INFINITY;
    } else {
        proven_by_seed_at(sol);
    }
}

/// Report the incumbent of `sol` as the optimum.
fn proven_by_seed_at(sol: &mut Solution) {
    sol.status = Status::Optimal;
    sol.dual_bound = sol.objective;
    sol.gap = 0.0;
}

/// A restarted search's result counts the work of the search before it, and reports the root it
/// started from: the original model's root bounds and cut loop, and the probing and symmetry
/// passes run on that model. The restarted model already carries their fixings and cuts, so its
/// own symmetry pass finds nothing left to break. Its own root stays in
/// [`Solution::last_root`].
fn carry_first_race(later: &mut Solution, first: &Solution) {
    later.nodes += first.nodes;
    later.lp_iters += first.lp_iters;
    later.lp_dse_recomputes += first.lp_dse_recomputes;
    later.lp_dse_batched_recomputes += first.lp_dse_batched_recomputes;
    later.lp_refactorizes += first.lp_refactorizes;
    later.heur_incumbents += first.heur_incumbents;
    #[cfg(feature = "stats")]
    {
        let mut trail = first.incumbent_trail.clone();
        trail.append(&mut later.incumbent_trail);
        later.incumbent_trail = trail;
        later.heur_secs += first.heur_secs;
        later.idle_secs += first.idle_secs;
    }
    later.heur_jobs += first.heur_jobs;
    later.heur_pool_joins += first.heur_pool_joins;
    later.node_exchanged += first.node_exchanged;
    later.heur_pool_jobs += first.heur_pool_jobs;
    later.heur_pool_peak = later.heur_pool_peak.max(first.heur_pool_peak);
    later.heur_tree_secs += first.heur_tree_secs;
    later.heur_sub_mip_calls += first.heur_sub_mip_calls;
    later.heur_sub_mip_secs += first.heur_sub_mip_secs;
    later.heur_sub_mip_found += first.heur_sub_mip_found;
    later.sub_mip_carried += first.sub_mip_carried;
    later.cutoff_probes += first.cutoff_probes;
    later.cutoff_fix_prunes += first.cutoff_fix_prunes;
    later.cutoff_fixings = later.cutoff_fixings.max(first.cutoff_fixings);
    later.sb_probes += first.sb_probes;
    later.sb_iters += first.sb_iters;
    later.prop_tightenings += first.prop_tightenings;
    later.lexred_tightenings += first.lexred_tightenings;
    later.orbital_fixings += first.orbital_fixings;
    later.orbital_prunes += first.orbital_prunes;
    later.conflict.add(&first.conflict);
    later.rcf_refusals += first.rcf_refusals;
    later.certified_bound_kept += first.certified_bound_kept;
    later.certified_bound_lowered += first.certified_bound_lowered;
    later.restart_rcf_rounds += first.restart_rcf_rounds;
    later.postsolve_rejects += first.postsolve_rejects;
    later.postsolve_repairs += first.postsolve_repairs;
    later.root_lp_bound = first.root_lp_bound;
    later.root_cut_bound = first.root_cut_bound;
    later.restart_preview_bound = first.restart_preview_bound;
    later.root_cut_rounds = first.root_cut_rounds;
    later.root_cut_run_on_rounds = first.root_cut_run_on_rounds;
    later.root_cuts = first.root_cuts;
    later.root_cuts_gmi = first.root_cuts_gmi;
    later.root_gmi_base_cuts += first.root_gmi_base_cuts;
    later.root_cuts_agg = first.root_cuts_agg;
    later.root_cuts_stalled = first.root_cuts_stalled;
    later.root_cuts_indicator = first.root_cuts_indicator;
    later.root_cuts_clique = first.root_cuts_clique;
    later.root_cuts_zerohalf = first.root_cuts_zerohalf;
    later.root_cuts_dual_free = first.root_cuts_dual_free;
    later.root_rows_live = first.root_rows_live;
    later.clique_table = first.clique_table;
    later.root_cut_nnz = first.root_cut_nnz;
    later.root_cut_secs = first.root_cut_secs;
    later.root_lp_secs = first.root_lp_secs;
    later.root_lp_iters = first.root_lp_iters;
    if later.closed_root_rounds == 0 {
        later.closed_root_rounds = first.closed_root_rounds;
    }
    later.closed_root_found |= first.closed_root_found;
    later.closed_root_loop |= first.closed_root_loop;
    later.root_ipm = first.root_ipm;
    later.root_cut_stop = first.root_cut_stop;
    later.probing = first.probing;
    // The symmetry pass reported is the first search's. A restarted search that carries no
    // orbitope looks for symmetry again; its seconds and the orbitopes its presolve did not let
    // it carry are added, since the solve spent the one and did the other.
    let (again, dropped) = (
        later.symmetry.secs + later.symmetry.read_secs,
        later.symmetry.orbitopes_dropped,
    );
    later.symmetry = first.symmetry;
    later.symmetry.secs += again;
    later.symmetry.orbitopes_dropped += dropped;
    later.strengthened.coefficients += first.strengthened.coefficients;
    later.strengthened.rows += first.strengthened.rows;
    later.implied_strengthened.coefficients += first.implied_strengthened.coefficients;
    later.implied_strengthened.rows += first.implied_strengthened.rows;
    later.implied_rounds += first.implied_rounds;
    later.implied_aggregated += first.implied_aggregated;
    later.implied_lifted += first.implied_lifted;
    // The work the first search's heuristics, tree and plugins did is the solve's work too.
    later.prop_prunes += first.prop_prunes;
    later.prop_root_tightenings = first.prop_root_tightenings;
    later.rcf_root_tightenings = first.rcf_root_tightenings;
    later.rcf_tightenings += first.rcf_tightenings;
    later.rcf_prunes += first.rcf_prunes;
    later.indicator_branches += first.indicator_branches;
    later.fj_moves += first.fj_moves;
    later.fj_runs += first.fj_runs;
    later.tempering_rounds += first.tempering_rounds;
    later.tempering_points += first.tempering_points;
    later.fp_pumps += first.fp_pumps;
    later.fp_found += first.fp_found;
    later.dive_solves += first.dive_solves;
    later.fixprop_walks += first.fixprop_walks;
    later.fixprop_found += first.fixprop_found;
    later.fixprop_decisions += first.fixprop_decisions;
    later.fix_propagate_flips += first.fix_propagate_flips;
    later.fixprop_backtracks += first.fixprop_backtracks;
    later.fixprop_repairs += first.fixprop_repairs;
    later.fixprop_repaired += first.fixprop_repaired;
    later.sub_mip_nodes += first.sub_mip_nodes;
    later.sub_mip_runs += first.sub_mip_runs;
    later.sub_mip_empty += first.sub_mip_empty;
    later.sub_mip_found += first.sub_mip_found;
    later.crossover_runs += first.crossover_runs;
    later.crossover_found += first.crossover_found;
    later.mutation_runs += first.mutation_runs;
    later.mutation_found += first.mutation_found;
    later.proximity_runs += first.proximity_runs;
    later.proximity_found += first.proximity_found;
    later.fra_lp_iters += first.fra_lp_iters;
    later.fra_found += first.fra_found;
    later.fra_eq_found += first.fra_eq_found;
    later.local_mip_runs += first.local_mip_runs;
    later.local_mip_points += first.local_mip_points;
    later.local_mip_found += first.local_mip_found;
    later.local_mip_secs += first.local_mip_secs;
    later.node_retries += first.node_retries;
    later.unresolved_nodes += first.unresolved_nodes;
    later.node_resolves += first.node_resolves;
    later.sb_helped_probes += first.sb_helped_probes;
    later.sb_budget_skips += first.sb_budget_skips;
    later.level2_imports += first.level2_imports;
    later.level2_rejects += first.level2_rejects;
    later.donations += first.donations;
    later.indicator_rejects += first.indicator_rejects;
    later.indicator_couplings += first.indicator_couplings;
    later.lazy_rows += first.lazy_rows;
    later.node_cuts += first.node_cuts;
    later.node_cut_loops += first.node_cut_loops;
    later.node_cuts_removed += first.node_cuts_removed;
    later.node_cut_misfits += first.node_cut_misfits;
    later.path_versions += first.path_versions;
    later.path_rows_dropped += first.path_rows_dropped;
    later.path_rows_returned += first.path_rows_returned;
    later.path_full_returns += first.path_full_returns;
    later.root_cuts_plugin = first.root_cuts_plugin;
    // A plugin that contributed to either search contributed to the solve.
    for name in &first.contributors {
        if !later.contributors.contains(name) {
            later.contributors.push(name.clone());
        }
    }
    for name in &first.trusted {
        if !later.trusted.contains(name) {
            later.trusted.push(name.clone());
        }
    }
}

/// A restarted search that stopped before it had a bound of its own (a limit during its root)
/// reports the bound of the search before it. The restarted model holds every point better
/// than the incumbent, so the first search's bound still bounds the original model, and the
/// result keeps a finite gap where it had one.
fn keep_the_first_bound(later: &mut Solution, first: &Solution) {
    if matches!(later.status, Status::Optimal | Status::Infeasible)
        || later.gap.is_finite()
        || !first.gap.is_finite()
        || later.objective.is_nan()
    {
        return;
    }
    later.dual_bound = first.dual_bound;
    later.gap = (later.objective - first.dual_bound).abs() / later.objective.abs().max(1.0);
}

/// A search of `orig` with indicators `sides`, whose racers search `searched`: `orig` with the
/// indicators' rows appended, and the slacks of the sides lowered with one.
#[allow(clippy::too_many_arguments)]
fn race_on_indicators<Br: Brancher, R: Reporter>(
    searched: &Model,
    orig: &Model,
    sides: &Sides,
    opts: &Options,
    brancher: Br,
    rep: &mut R,
    memory: MemoryWatch,
    start: Instant,
) -> Solution {
    race_shared(
        searched,
        orig,
        None,
        Some(sides),
        &[],
        &[],
        &[],
        None,
        Vec::new(),
        None,
        None,
        Vec::new(),
        None,
        false,
        None,
        false,
        false,
        false,
        opts,
        brancher,
        rep,
        memory,
        start,
        None,
    )
    .0
}

/// A search of `orig` whose racers search `lp`: `orig` itself when `post` is `None`, else a
/// presolved model that `post` maps back to `orig`. Its clock counts from `start`, and it starts
/// from `seed`, an incumbent in `orig`'s space, when there is one. With `allow_restart` the root
/// may end the search with a model to restart on, returned beside the result. With `probe_race`
/// probing races the root on a racer of its own; with one racer it probes before the search.
/// `carried` are pairs of literals of `lp` proved conflicting before this search (by the probing
/// of the search it restarts), for the clique table.
#[allow(clippy::too_many_arguments)]
fn race_on<Br: Brancher, R: Reporter>(
    lp: &Model,
    orig: &Model,
    post: Option<Postsolve<'_>>,
    seed: Option<Incumbent>,
    carried: Carried,
    allow_restart: bool,
    probe_race: bool,
    opts: &Options,
    brancher: Br,
    rep: &mut R,
    memory: MemoryWatch,
    start: Instant,
    outer: Option<&OuterHalt<'_>>,
) -> (Solution, Option<Restarting>) {
    // Probing before the racers start: they all search the model with its bounds, and incumbents
    // are still verified on `orig`.
    let mut probe = ProbeReport::OFF;
    let Carried {
        conflicts: carried_conflicts,
        orbitopes: mut carried_orbitopes,
        restarted,
        rounds_done,
        closed_after_move: _,
        reference: carried_reference,
        root_time: carried_root_time,
        restart_spent,
        floor,
        pool: carried_pool,
    } = carried;
    // Clique strengthening rewrites the first search's root only
    // ([`Options::clique_strengthening`]): a restarted search runs probing's rounds on the model
    // as the restart left it, and a rewrite there cuts those rounds short (piperout-08: eight
    // rounds and 1,881 lifted rows without it, one round and none with it).
    let first_only;
    let opts = if restarted && opts.clique_strengthening {
        first_only = Options {
            clique_strengthening: false,
            ..opts.clone()
        };
        &first_only
    } else {
        opts
    };
    // The rounds on probing's two-sided results ([`Options::implied_strengthening`]) run where
    // the model already holds a probe's result: in a restarted search, or when probing before
    // the search was asked for. The first search keeps the racing probe as shipped.
    let rounds_on =
        opts.implied_strengthening.on() && ((restarted && !rounds_done) || opts.probing);
    let mut conflicts = carried_conflicts;
    // With one racer there is no racer to probe beside the root: it probes before the search.
    // Strengthening by probing's implications probes before the search, every binary, and
    // iterates: each round's tightened rows let the next round's propagation reach further, as
    // the field's presolve rounds do. The search then starts on the model the rounds leave.
    let probe_first = opts.probing || rounds_on || (probe_race && opts.checked_crew().workers <= 1);
    let probe_race = probe_race && !probe_first;
    let mut implied_done = strengthen::Strengthened::default();
    let mut implied_rounds = 0usize;
    let mut strengthened_in_rounds = strengthen::Strengthened::default();
    let mut implied_aggregated = 0usize;
    let mut implied_lifted = 0usize;
    // Orbitopes a presolve of the rounds does not let this search carry ([`orbitopes_through`]).
    let mut orbitopes_dropped = 0usize;
    // The presolves the rounds ran to substitute probing's equivalent binaries out, latest last;
    // a point of the searched model maps back through them, then through `post`.
    let mut chained: Vec<Reductions> = Vec::new();
    let probed: Model;
    let lp = if probe_first {
        let tol = Tolerances {
            feas: opts.feas_tol,
            int: opts.int_tol,
        };
        let mut budget = if opts.probing && !rounds_on {
            opts.probing_budget
        } else {
            race_budget(opts)
        };
        // Partition rows are probed only by the second racing probe, where the gate read them.
        budget.partition_rows = false;
        // Probing stops when the search this one runs inside halts, or when the time limit is
        // reached: the bounds it established until then hold. Clique cuts take probing's
        // conflicts into the clique table.
        // The rounds before the search ([`Options::implied_strengthening`]) stop early at a share
        // of the time limit, so a model whose probing is slow (ex9) does not wait for them.
        let deadline = opts.time_limit.map(|limit| {
            if rounds_on {
                limit * strengthen::ROUNDS_TIME_SHARE
            } else {
                limit
            }
        });
        let stop = || {
            outer_halted(outer)
                || deadline.is_some_and(|limit| start.elapsed().as_secs_f64() >= limit)
        };
        // Conflicts go to the clique table of the root's clique cuts and of the closed-root
        // loop, as the racing probe's do ([`race_probe`]).
        let want_conflicts = (opts.clique_cuts || opts.closed_root_loop) && opts.root_cuts;
        let rounds = if rounds_on {
            strengthen::IMPLIED_ROUNDS
        } else {
            1
        };
        let mut current: Option<Model> = None;
        probe = ProbeReport {
            ran: true,
            ..ProbeReport::OFF
        };
        for _ in 0..rounds {
            let mut implied = Implications::default();
            let mut found = Vec::new();
            let mut round = ProbeReport::OFF;
            // The rounds run before any racer starts, so every thread of the search's budget is
            // free to probe a share of the binaries ([`Options::implied_parallel`]).
            let threads = if rounds_on && opts.implied_parallel {
                opts.checked_crew().workers
            } else {
                1
            };
            let probed_model = probing::probe_recording_parallel_until(
                current.as_ref().unwrap_or(lp),
                tol,
                &budget,
                &mut round,
                &stop,
                want_conflicts.then_some(&mut found),
                rounds_on.then_some(&mut implied),
                threads,
            );
            conflicts.extend(found);
            merge_probe_reports(&mut probe, &round);
            let mut changed = false;
            match probed_model {
                Err(Infeasible) => {
                    let shared = Shared::new_at(orig, post, opts, 1.0, 1, memory, start);
                    if let Some(inc) = seed {
                        shared.offer(inc, false, Found::Carried);
                    }
                    let mut sol =
                        finish(shared, Outcome::at_root(Status::Infeasible, f64::INFINITY));
                    sol.probing = probe;
                    return (sol, None);
                }
                Ok(Some(model)) => {
                    current = Some(model);
                    changed = true;
                }
                Ok(None) => {}
            }
            if rounds_on {
                implied_rounds += 1;
            }
            if rounds_on && opts.implied_strengthening.strengthens() {
                // The bounds probing established first tighten the rows' maximum activities, so
                // the activity pass shrinks the big-M coefficients the union of the two sides
                // bounded; the implied pass then takes what one side alone bounds.
                if let Some((model, done)) =
                    strengthen::strengthen(current.as_ref().unwrap_or(lp), opts.feas_tol)
                {
                    strengthened_in_rounds.coefficients += done.coefficients;
                    strengthened_in_rounds.rows += done.rows;
                    current = Some(model);
                    changed = true;
                }
                if let Some((model, done)) =
                    strengthen::strengthen_implied(current.as_ref().unwrap_or(lp), &implied)
                {
                    implied_done.coefficients += done.coefficients;
                    implied_done.rows += done.rows;
                    current = Some(model);
                    changed = true;
                }
            }
            if rounds_on && opts.implied_strengthening.lifts() {
                // A probed binary enters the rows its side leaves slack. The coefficient passes
                // changed no integer point, so the probe's record holds on the model they left.
                if let Some((model, done)) =
                    strengthen::lift_implied(current.as_ref().unwrap_or(lp), &implied)
                {
                    implied_lifted += done.rows;
                    current = Some(model);
                    changed = true;
                }
            }
            if rounds_on && opts.implied_strengthening.aggregates() {
                // Binaries the two sides of a probe fix to opposite values equal the probed
                // binary or its complement: stated as equations, a presolve substitutes them out
                // and carries them in its postsolve, as dual aggregation's pairs are.
                if !implied.equivalences().is_empty() {
                    let base = current.as_ref().unwrap_or(lp);
                    let relations: Vec<(usize, usize, bool)> = implied
                        .equivalences()
                        .iter()
                        .map(|&(j, k, negated)| (k as usize, j as usize, negated))
                        .collect();
                    let presolved = DefaultPresolve::shipped()
                        .mip_mode(opts.int_tol, opts.feas_tol)
                        .dominated_pairs(opts.presolve_dominated_pairs)
                        .keep_row_substitution(opts.presolve_keep_row)
                        .presolve(&dual_agg::with_relations(base, &relations));
                    if presolved.status == PresolveStatus::Infeasible {
                        let shared = Shared::new_at(orig, post, opts, 1.0, 1, memory, start);
                        if let Some(inc) = seed {
                            shared.offer(inc, false, Found::Carried);
                        }
                        let mut sol =
                            finish(shared, Outcome::at_root(Status::Infeasible, f64::INFINITY));
                        sol.probing = probe;
                        return (sol, None);
                    }
                    let map = presolved.reductions.reduced_columns();
                    conflicts = carry_conflicts(&conflicts, &map);
                    let (kept, not_carried) =
                        orbitopes_through(&carried_orbitopes, &presolved, &map, base);
                    carried_orbitopes = kept;
                    orbitopes_dropped += not_carried;
                    implied_aggregated += relations.len();
                    chained.push(presolved.reductions);
                    current = Some(presolved.model);
                    changed = true;
                }
            }
            if !changed || round.stopped {
                break;
            }
        }
        match current {
            Some(model) => {
                probed = model;
                &probed
            }
            None => lp,
        }
    } else {
        lp
    };
    let post_chained = |x: &[f64]| {
        let mut y = x.to_vec();
        for r in chained.iter().rev() {
            y = r.postsolve(&y);
        }
        match post {
            Some(p) => p(&y),
            None => y,
        }
    };
    let post: Option<Postsolve<'_>> = if chained.is_empty() {
        post
    } else {
        Some(&post_chained)
    };
    // A restart re-presolves and maps its points through the postsolve it was given, which is
    // not this chain: a search that substituted equivalences out does not restart.
    let allow_restart = allow_restart && chained.is_empty();
    // Symmetry handling after probing: the racers search the model with its Schreier–Sims cuts
    // appended, whose feasible set keeps a member of every orbit at the same objective. The cuts
    // are rows: the columns, and so the conflicts carried for the clique table, are unchanged.
    let mut sym = SymmetryReport::OFF;
    // A restarted search keeps the orbitopes it carries, and looks for no symmetry of its own: a
    // reduction of another group could drop the sorted points the carried fixing keeps.
    let mut orbitopes: Vec<PackingOrbitope> = carried_orbitopes;
    // Lexicographic reduction's permutations are never carried: a restarted search's presolve
    // need not keep the symmetry they state, so the restart searches without them.
    let mut lexperms: Vec<LexPerm> = Vec::new();
    // Orbital fixing's generators are not carried either, for the same reason.
    let mut orbital_gens: Vec<Vec<u32>> = Vec::new();
    // With orbital fixing on and a chain built, the chain's cuts and fixings are not written
    // into the model: the search's root keeps one handling for those components, the chain when
    // it moves the root LP's bound and the node handling when it does not ([`Racer::read_chain`]).
    let mut chain: Option<ChainOffer> = None;
    let symmetric;
    let lp = if opts.symmetry && orbitopes.is_empty() {
        match symmetry::handle(
            lp,
            symmetry_budget(opts),
            // Orbitopal fixing is a node propagation: without one, the components stay in the
            // chain, whose cuts and fixings are part of the model.
            opts.symmetry_orbitopes && opts.propagation,
            opts.symmetry_lexred.is_some(),
            opts.symmetry_orbital,
            // The chain over columns that are not binary, on a model with an objective only
            // when asked for ([`Options::symmetry_leaders_with_objective`]).
            opts.symmetry_leaders_not_binary
                && (opts.symmetry_leaders_with_objective || lp.obj.iter().all(|&c| c == 0.0)),
            &mut sym,
            &mut orbitopes,
            &mut lexperms,
            &mut orbital_gens,
            &mut chain,
        ) {
            Some(model) => {
                symmetric = model;
                &symmetric
            }
            None => lp,
        }
    } else {
        lp
    };
    // Coefficient strengthening last: the bounds probing and symmetry handling fixed tighten the
    // rows' maximum activities it reads.
    let mut strengthened = strengthen::Strengthened::default();
    let tightened;
    let lp = match opts
        .coefficient_strengthening
        .then(|| strengthen::strengthen(lp, opts.feas_tol))
        .flatten()
    {
        Some((model, done)) => {
            strengthened = done;
            tightened = model;
            &tightened
        }
        None => lp,
    };
    let (mut sol, restart) = race_shared(
        lp,
        orig,
        post,
        None,
        &orbitopes,
        &lexperms,
        &orbital_gens,
        chain.as_ref(),
        conflicts,
        seed,
        // A search that substituted columns out searches another space than the point's.
        carried_reference.filter(|x| chained.is_empty() && x.len() == lp.num_cols()),
        if chained.is_empty() {
            carried_pool
                .into_iter()
                .filter(|x| x.len() == lp.num_cols())
                .collect()
        } else {
            Vec::new()
        },
        carried_root_time,
        restart_spent,
        floor,
        restarted,
        allow_restart,
        probe_race,
        opts,
        brancher,
        rep,
        memory,
        start,
        outer,
    );
    if probe_first {
        sol.probing = probe;
    }
    // The pass found the chain and the generators; the search's root kept one handling of them.
    // A search that ended before its root chose wrote no chain and fixed by no orbit.
    if chain.is_some() {
        sym.choice = sol.symmetry.choice;
        sym.read_secs = sol.symmetry.read_secs;
        if sym.choice == ChainChoice::Chain {
            sym.orbital = 0;
        } else if let Some(chain) = &chain {
            // The offered chain was not written; a chain led by columns that are not binary
            // was, and stays in the report.
            sym.leaders -= chain.leaders;
            sym.cuts -= chain.cuts.len();
            sym.fixed -= chain.fixed.len();
        }
    }
    sol.symmetry = sym;
    sol.symmetry.orbitopes_dropped += orbitopes_dropped;
    sol.strengthened = strengthened;
    sol.strengthened.coefficients += strengthened_in_rounds.coefficients;
    sol.strengthened.rows += strengthened_in_rounds.rows;
    sol.implied_strengthened.coefficients += implied_done.coefficients;
    sol.implied_strengthened.rows += implied_done.rows;
    sol.implied_rounds += implied_rounds;
    sol.implied_aggregated += implied_aggregated;
    sol.implied_lifted += implied_lifted;
    (sol, restart)
}

/// Add one probing round's report into the report of the rounds so far.
fn merge_probe_reports(into: &mut ProbeReport, round: &ProbeReport) {
    into.probed += round.probed;
    into.fixed += round.fixed;
    into.tightened += round.tightened;
    into.partition_rows += round.partition_rows;
    into.partition_found += round.partition_found;
    into.budget_spent |= round.budget_spent;
    into.stalled |= round.stalled;
    into.infeasible |= round.infeasible;
    into.stopped |= round.stopped;
    into.micros += round.micros;
}

/// The share of the time left that the root LP may have taken for the lead to preview the rounds
/// on the racing probe's result ([`Options::implied_strengthening`]), and the share of it the
/// preview's LP may spend. Provisional, not fitted.
const PREVIEW_LP_SHARE: f64 = 0.1;

/// The least time the preview's LP may take, so a root LP of a few milliseconds does not cap it
/// below what any LP needs, and the multiple of the root LP's time it may take above that: the
/// preview's model carries the equations and the tightened rows, so its LP is not the root's.
/// Provisional, not fitted.
const PREVIEW_LP_FLOOR_SECS: f64 = 2.0;
const PREVIEW_LP_MULTIPLE: f64 = 2.0;

/// The share of the free integer columns the racing probe must fix for the lead to preview the
/// rounds on its result when it proved no binary equal to another, and the share of the rows
/// its record must lift under the lifting step. Provisional, not fitted.
const PREVIEW_FIXED_SHARE: f64 = 0.01;

/// The preview LP's time with no time limit on the solve, when the probe proved binaries equal.
/// Provisional, not fitted.
const PREVIEW_LP_UNBOUNDED_SECS: f64 = 60.0;

/// The rounds on probing's results ([`Options::implied_strengthening`]) applied to `model` from
/// the racing probe's record, without probing again: the coefficient passes by mode, and the
/// binaries both sides fixed to opposite values stated as equations for the restart's presolve
/// to substitute away. The model as given when the record gives the rounds nothing to do: the
/// probe's bounds alone are then what the preview reads.
fn rounds_preview(model: &Model, implications: &Implications, opts: &Options) -> Model {
    let mode = opts.implied_strengthening;
    let mut current: Option<Model> = None;
    if mode.strengthens() {
        if let Some((m, _)) = strengthen::strengthen(model, opts.feas_tol) {
            current = Some(m);
        }
        if let Some((m, _)) =
            strengthen::strengthen_implied(current.as_ref().unwrap_or(model), implications)
        {
            current = Some(m);
        }
    }
    if mode.lifts()
        && let Some((m, _)) =
            strengthen::lift_implied(current.as_ref().unwrap_or(model), implications)
    {
        current = Some(m);
    }
    if mode.aggregates() && !implications.equivalences().is_empty() {
        let relations: Vec<(usize, usize, bool)> = implications
            .equivalences()
            .iter()
            .map(|&(j, k, negated)| (k as usize, j as usize, negated))
            .collect();
        current = Some(dual_agg::with_relations(
            current.as_ref().unwrap_or(model),
            &relations,
        ));
    }
    current.unwrap_or_else(|| model.clone())
}

/// How far above the root's bound, relative to its size, the rounds' preview relaxation must
/// stand for the search to restart on it: a move inside this is the re-presolve's and the second
/// root's cost for nothing (uccase12 restarted on 2e-6 and paid 40 s). Provisional, not fitted.
const PREVIEW_MOVE: f64 = 1e-4;

/// Whether the rounds' preview relaxation, at objective `preview` in the model's own sense, stands
/// above the root's bound `root` by [`PREVIEW_MOVE`] of its size (`dir` is +1 for a minimization,
/// −1 for a maximization): a restart that starts above where the root ended.
/// Whether the Schreier–Sims chain's cuts and fixings move the root LP's bound: `with` stands
/// strictly above `without` in the objective's direction, beyond the LP's own tolerance on the
/// bound's scale. A chain that cuts the root point off without moving the bound (neos-950242:
/// 210 fixings on a degenerate root at 1) leaves the relaxation as weak as it was, and the tree
/// is then orbital fixing's to shrink.
fn chain_moves_the_root(dir: f64, without: f64, with: f64) -> bool {
    dir * with > dir * without + ROOT_MOVE * without.abs().max(1.0)
}

/// The seconds the symmetry search may take, and each LP solve of the root's read between the
/// chain and orbital fixing ([`Racer::read_chain`]): [`symmetry::TIME_SHARE`] of the time limit,
/// at most [`symmetry::TIME_CAP`].
fn symmetry_budget(opts: &Options) -> f64 {
    opts.time_limit.map_or(symmetry::TIME_CAP, |t| {
        (t * symmetry::TIME_SHARE).min(symmetry::TIME_CAP)
    })
}

/// The relative move of a root bound that counts as a move ([`chain_moves_the_root`]): the LP's
/// optimality tolerance on the bound's scale, below which two solves of one model differ.
const ROOT_MOVE: f64 = 1e-6;

fn preview_beats_root(dir: f64, preview: f64, root: f64) -> bool {
    if !root.is_finite() {
        return preview.is_finite();
    }
    dir * preview > dir * root + PREVIEW_MOVE * root.abs().max(1.0)
}

/// Probing's budget when it races the root ([`Options::probing_race`]): every binary, since
/// the search does not wait for it, and stopped when the search ends.
/// Whether probing `relax`'s binaries with the row `dir · cᵀx ≤ cutoff − dir · c₀` beside its
/// own rows proves that no point has a key below `cutoff` ([`Options::probing_cutoff`]): the
/// probes empty the box, or the relaxation under their fixings, that row included, is infeasible
/// or reaches the cutoff. The probes stop once the search halts. Also returns the LP iterations
/// spent. Fixings that leave points hold only for points that beat the incumbent; they are not
/// kept.
fn cutoff_proves(
    relax: &Model,
    dir: f64,
    cutoff: f64,
    opts: &Options,
    shared: &Shared<'_>,
) -> (bool, u64) {
    let (cols, coefs): (Vec<usize>, Vec<f64>) = relax
        .obj
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c != 0.0)
        .map(|(j, &c)| (j, dir * c))
        .unzip();
    let rhs = cutoff - dir * relax.obj_offset;
    let model = cuts::with_cuts(relax, &[Cut { cols, coefs, rhs }]);
    let tol = Tolerances {
        feas: opts.feas_tol,
        int: opts.int_tol,
    };
    let mut report = ProbeReport::OFF;
    // Partition rows are probed only by the second racing probe.
    let budget = ProbeBudget {
        partition_rows: false,
        ..opts.probing_budget
    };
    let fixed = match probing::probe_until(&model, tol, &budget, &mut report, &|| shared.halted()) {
        Err(Infeasible) => return (true, 0),
        Ok(Some(fixed)) if !report.stopped && !shared.halted() => fixed,
        Ok(_) => return (false, 0),
    };
    if opts.probing_cutoff_fixings {
        // Every point better than the incumbent satisfies the probe's bounds: they hold for the
        // rest of the search ([`Options::probing_cutoff_fixings`]).
        let bounds: Vec<(usize, f64, f64)> = (0..relax.num_cols())
            .filter(|&j| {
                fixed.col_lower[j] > relax.col_lower[j] || fixed.col_upper[j] < relax.col_upper[j]
            })
            .map(|j| (j, fixed.col_lower[j], fixed.col_upper[j]))
            .collect();
        if !bounds.is_empty() {
            shared.publish_cutoff_bounds(bounds);
        }
    }
    let mut lp_opts = LpOptions {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        callbacks: crate::lp::Callbacks::new(),
        ..opts.lp.clone()
    };
    if let Some(limit) = opts.time_limit {
        lp_opts.time_limit = Some((limit - shared.elapsed()).max(0.0));
    }
    let lp = lp_solve(&fixed, &lp_opts);
    let proves = match lp.status {
        LpStatus::Infeasible => true,
        LpStatus::Optimal => dir * lp.objective >= cutoff,
        _ => false,
    };
    (proves, lp.iters)
}

/// How long the cutoff prober ([`serve_cutoff_probes`]) sleeps between reads of the incumbent.
/// Provisional, not fitted: the heuristics queue's idle poll.
const CUTOFF_POLL: Duration = Duration::from_millis(5);

/// The share of the search's wall the cutoff prober ([`serve_cutoff_probes`]) may spend probing:
/// a better cutoff waits until the probes so far are within it. Provisional, not fitted: it keeps
/// the prober's thread, which runs beside the racers rather than in place of one, from taking more
/// than a small part of their cores on a search whose incumbent improves often.
const CUTOFF_SHARE: f64 = 0.1;

/// The cutoff prober of a search with several racers ([`Options::probing_cutoff`]): a thread
/// beside them that, each time the shared incumbent improves, probes under its cutoff
/// ([`cutoff_proves`]) and halts the search as proven when the probes leave no better point. The
/// racers never wait for it. It sleeps between incumbents, spends at most [`CUTOFF_SHARE`] of the
/// wall, and ends when the search halts.
fn serve_cutoff_probes(lp: &Model, opts: &Options, shared: &Shared<'_>) {
    let rule = shared.prune_rule(lp);
    let mut probed = f64::INFINITY;
    let mut spent = 0.0;
    while !shared.halted() {
        let key = shared.incumbent_key();
        let cutoff = rule.cutoff(key);
        // A better cutoff waits while the probes have had their share of the wall.
        if !key.is_finite() || cutoff >= probed || spent > CUTOFF_SHARE * shared.elapsed() {
            std::thread::sleep(CUTOFF_POLL);
            continue;
        }
        probed = cutoff;
        let relax = shared.relaxation().unwrap_or(lp);
        let started = Instant::now();
        let (proves, _) = cutoff_proves(relax, shared.dir(), cutoff, opts, shared);
        spent += started.elapsed().as_secs_f64();
        shared.count_cutoff_probe();
        if proves {
            shared.halt(Halt::Proven);
        }
    }
}

fn race_budget(opts: &Options) -> ProbeBudget {
    ProbeBudget {
        total_passes: f64::INFINITY,
        stall: None,
        ..opts.probing_budget
    }
}

/// Probe `lp` beside the search `shared` describes, as racer `me` before it joins, and publish
/// what probing found: the bounds it established, or a proof that `lp` holds no integer point. It
/// stops when the search ends, and the search never waits for it: while it probes, the racer
/// counts as holding no node.
fn race_probe(lp: &Model, opts: &Options, shared: &Shared<'_>, me: usize, second: bool) {
    shared.begin_side_work(me);
    let tol = Tolerances {
        feas: opts.feas_tol,
        int: opts.int_tol,
    };
    let mut report = ProbeReport::OFF;
    // Clique cuts take probing's conflicts into the clique table.
    let mut conflicts = Vec::new();
    // A probe stops once the other has published: only one result is ever published, so what it
    // derived after that could not be used, and its racer joins the search sooner.
    let stop = || shared.halted() || shared.probe_published();
    let mut budget = race_budget(opts);
    // The second probe ([`Options::probing_both_orders`]) takes the other order, and with
    // partition-row probing on it alone probes the partition rows first: it publishes only a
    // result the lead restarts on, so a pass that finds nothing costs the first probe nothing.
    if second {
        budget.fewest_rows_first = !budget.fewest_rows_first;
    } else if opts.probing_both_orders {
        budget.partition_rows = false;
    }
    budget.partition_rows &= second;
    // With the rounds on probing's results on ([`Options::implied_strengthening`]), the probe
    // also counts the binaries its two sides fix to opposite values: a restart on them is where
    // the rounds substitute them out.
    let want_conflicts = (opts.clique_cuts || opts.closed_root_loop) && opts.root_cuts;
    let mut implications = Implications::default();
    let probed = probing::probe_recording_until(
        lp,
        tol,
        &budget,
        &mut report,
        &stop,
        want_conflicts.then_some(&mut conflicts),
        opts.implied_strengthening.on().then_some(&mut implications),
    );
    let bounds = probed.map(|probed| {
        probed.map_or_else(Vec::new, |m| {
            (0..lp.num_cols())
                .filter(|&j| m.col_lower[j] != lp.col_lower[j] || m.col_upper[j] != lp.col_upper[j])
                .map(|j| (j, m.col_lower[j], m.col_upper[j]))
                .collect()
        })
    });
    // Whether the lead will restart on this result: the same test as its checkpoint's, on the
    // model probing ran on. The lead's root LP stops on it ([`Options::root_lp_yields`]).
    let restarts = match &bounds {
        Err(Infeasible) => true,
        Ok(bounds) => {
            let free = |j: usize| lp.is_integer(j) && lp.col_lower[j] < lp.col_upper[j];
            let n_free = (0..lp.num_cols()).filter(|&j| free(j)).count();
            let fixed = bounds
                .iter()
                .filter(|&&(j, lo, hi)| free(j) && lo == hi)
                .count();
            restarts_on_probe(
                fixed + implications.equivalences().len(),
                n_free,
                opts.probing_restart_min_fixed_share,
                false,
            )
        }
    };
    // The second probe publishes only a result the lead will restart on.
    let published = (!second || restarts)
        && shared.publish_probe(RacedProbe {
            bounds,
            report,
            conflicts,
            implications,
        });
    if published && restarts {
        shared.probe_restarts().store(true, Ordering::Release);
    }
    shared.end_side_work();
}

/// Held by each racer of a race on more than one thread: when the racer unwinds from a panic, the
/// race halts ([`Halt::Panicked`]). The racers waiting for work are released, so the scope that
/// runs them can join them and propagate the panic. Without it a panicking racer leaves the others
/// waiting for its nodes, and the race never returns.
struct HaltOnUnwind<'s, 'a>(&'s Shared<'a>);

impl Drop for HaltOnUnwind<'_, '_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.halt(Halt::Panicked);
        }
    }
}

/// [`race_on`], with the indicators when the model has any.
#[allow(clippy::too_many_arguments)]
fn race_shared<Br: Brancher, R: Reporter>(
    lp: &Model,
    orig: &Model,
    post: Option<Postsolve<'_>>,
    sides: Option<&Sides>,
    orbitopes: &[PackingOrbitope],
    lexperms: &[LexPerm],
    orbital: &[Vec<u32>],
    chain: Option<&ChainOffer>,
    conflicts: Vec<(u32, u32)>,
    seed: Option<Incumbent>,
    reference: Option<Vec<f64>>,
    carried_pool: Vec<Vec<f64>>,
    root_time: Option<Duration>,
    restart_spent: bool,
    floor: Option<f64>,
    restarted: bool,
    allow_restart: bool,
    probe_race: bool,
    opts: &Options,
    brancher: Br,
    rep: &mut R,
    memory: MemoryWatch,
    start: Instant,
    outer: Option<&OuterHalt<'_>>,
) -> (Solution, Option<Restarting>) {
    let dir = match lp.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    // Each helper racer gets its own copy of the brancher; a rule that cannot be copied races
    // alone.
    let crew = opts.checked_crew();
    let mut racers = crew.workers;
    let mut forks: Vec<Box<dyn Brancher + Send>> = if racers > 1 {
        (1..racers)
            .map(|_| brancher.fork())
            .collect::<Option<Vec<_>>>()
            .unwrap_or_else(|| {
                crate::mip::reporter::note!(
                    "einheit mip: the brancher cannot fork; running one racer"
                );
                racers = 1;
                Vec::new()
            })
    } else {
        Vec::new()
    };
    // The heuristics queue runs with more than one racer. A worker of its own takes the last
    // racer's thread: it runs beside the racers and never searches the tree. On the racers' idle
    // time every racer searches. One racer has no queue: it runs the same heuristics itself
    // ([`Racer::local_heuristics`]).
    let queue = opts.heuristic_queue && racers > 1;
    // In the worker pool there is no dedicated worker: every thread is a racer, and any racer
    // works the queue for a time ([`Options::heuristic_pool`]).
    let pool = opts.heuristic_pool && opts.heuristic_queue_capacity > 1;
    // The single slot's worker is the one heuristic worker it can have ([`Options::crew`]).
    let worker = if queue && racers > 1 && !pool && crew.heuristic_workers > 0 {
        racers -= 1;
        forks.pop()
    } else {
        None
    };
    if R::ACTIVE {
        rep.on_racers(racers);
    }
    // Under a packing orbitope the heuristics search the model with the triangle fixed, while
    // the root solves, cuts and probes the model as it is ([`crate::mip::orbitope`]).
    let reduced = orbitope::reduced(lp, orbitopes);
    let shared = Shared::new_at(orig, post, opts, dir, racers, memory, start);
    let shared = match sides {
        Some(sides) => shared.with_indicators(sides),
        None => shared,
    }
    .with_orbitopes(orbitopes)
    .with_reduced(reduced.as_ref())
    .with_lexperms(lexperms)
    .with_orbital(orbital)
    .with_chain(chain)
    .with_restart(allow_restart)
    .with_reference(reference)
    .with_pool(carried_pool)
    .with_root_time(root_time)
    .with_restart_spent(restart_spent)
    .with_floor(floor)
    .with_restarted(restarted)
    .with_seed_key(
        seed.as_ref()
            .map_or(f64::INFINITY, |inc| dir * inc.objective),
    )
    .with_heur_queue(queue, opts.heuristic_queue_time)
    .with_conflicts(conflicts)
    .within(outer);
    if let Some(inc) = seed {
        shared.offer(inc, false, Found::Carried);
    }
    let probes_cutoff = opts.probing_cutoff && racers > 1;
    let outcomes = if forks.is_empty() && worker.is_none() {
        vec![Racer::new(lp, opts, &shared, 0, brancher, rep).run()]
    } else {
        // The lead racer solves the root on this thread and keeps the reporter; the helpers wait
        // in the pool for the nodes it donates.
        if probe_race {
            shared.set_probe_racing();
        }
        std::thread::scope(|s| {
            let helpers: Vec<_> = forks
                .into_iter()
                .enumerate()
                .map(|(i, b)| {
                    let shared = &shared;
                    std::thread::Builder::new()
                        .name(format!("einheit-racer-{}", i + 1))
                        .spawn_scoped(s, move || {
                            let _halt = HaltOnUnwind(shared);
                            // The first helper probes while the lead solves the root, then joins.
                            if i == 0 && probe_race {
                                race_probe(lp, opts, shared, i + 1, false);
                            }
                            // The second helper probes in the other order, when asked.
                            if i == 1 && probe_race && opts.probing_both_orders {
                                race_probe(lp, opts, shared, i + 1, true);
                            }
                            let mut quiet = Silent;
                            Racer::new(lp, opts, shared, i + 1, b, &mut quiet).run()
                        })
                        .expect("spawn a racer thread")
                })
                .collect();
            let worker = worker.map(|b| {
                let shared = &shared;
                std::thread::Builder::new()
                    .name("einheit-heuristics".into())
                    .spawn_scoped(s, move || {
                        let _halt = HaltOnUnwind(shared);
                        let mut quiet = Silent;
                        Racer::new(lp, opts, shared, racers, b, &mut quiet).serve_heuristics()
                    })
                    .expect("spawn the heuristics worker")
            });
            // The cutoff prober races beside the racers ([`Options::probing_cutoff`]).
            let prober = probes_cutoff.then(|| {
                let shared = &shared;
                std::thread::Builder::new()
                    .name("einheit-cutoff".into())
                    .spawn_scoped(s, move || {
                        let _halt = HaltOnUnwind(shared);
                        serve_cutoff_probes(lp, opts, shared);
                    })
                    .expect("spawn the cutoff prober")
            });
            let lead = {
                let _halt = HaltOnUnwind(&shared);
                Racer::new(lp, opts, &shared, 0, brancher, rep).run()
            };
            // A lead that ended the search at the root releases the waiting helpers; after a race
            // the halt is already recorded and this changes nothing.
            shared.halt(Halt::Root);
            if let Some(p) = prober {
                p.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            }
            let mut all = vec![lead];
            all.extend(helpers.into_iter().chain(worker).map(|h| {
                h.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            }));
            all
        })
    };
    let mut outcome = merge(&shared, outcomes);
    // A restart carries probing's conflicts: they hold for the restarted model, whose points are
    // points of this one.
    let restart = outcome.restart.take().map(|(model, fixed, prepared)| {
        (
            model,
            fixed,
            prepared,
            shared.conflicts().to_vec(),
            shared.closed_shape().then(|| {
                if shared.closed_after_move() {
                    ClosedShape::AfterMove
                } else {
                    ClosedShape::Unmoved
                }
            }),
            shared.orbitopes().to_vec(),
            // The incumbent as this search holds it, or the one it was itself restarted with.
            shared.search_point().or_else(|| shared.reference()),
            shared.root_time(),
            // The solution pool crossover draws from ([`Options::restart_pool`]).
            shared.solutions().0,
        )
    });
    let rule = shared.prune_rule(lp);
    // An incumbent another thread installed after the lead last looked: the one that ended the
    // search, as a rule. The reporter hears of it here, with the search's final numbers.
    let missed = (R::ACTIVE && shared.unreported())
        .then(|| (shared.found_by().map(Found::as_str), shared.elapsed()));
    let mut sol = finish(shared, outcome);
    sol.implied_integers = rule.implied;
    sol.objective_lattice = rule.granularity;
    if let Some((by, elapsed)) = missed {
        let e = SearchEvent {
            nodes: sol.nodes,
            frontier: 0,
            incumbent: Some(sol.objective),
            dual_bound: sol.dual_bound.is_finite().then_some(sol.dual_bound),
            gap: sol.gap.is_finite().then_some(sol.gap),
            lp_iters: sol.lp_iters,
            elapsed,
        };
        rep.on_incumbent_by(&e, by);
    }
    (sol, restart)
}

/// How far below a node LP's objective its certified bound must sit before it replaces the
/// objective as the node's bound ([`Options::certified_node_bound`]), relative to
/// `max(1, |objective|)`: the same relative `1e-6` the search allows a node bound against the
/// cutoff elsewhere, so a certificate that differs from the LP only by summation order changes
/// nothing.
const CERTIFIED_BOUND_TOL: f64 = 1e-6;

/// Solve one node LP: a dual warm start from `warm`, and, when that start fails numerically
/// or stalls rather than ending on the clock, the same node solved cold (the model with the
/// node's bounds applied). The second `bool` says whether the cold solve ran.
///
/// A warm start can end on an unrepairable singular basis, conclude on a point the final
/// feasibility audit rejects, or stop for a reason no limit explains (the dual loop finds every
/// primal-infeasible row refused as a pivot row, even on fresh factors); einheit-lp reports each as
/// `IterationLimit` with the reason in [`LpSolution::stop_reason`]. The node itself is not the
/// problem — the basis it was started from is — so a cold solve usually concludes.
///
/// A warm start can also **stall**: end on the iteration cap ([`StopReason::IterationCap`])
/// nobody lowered. The default cap is a bound on a solve that has stopped making progress: a
/// walk over the bases of one degenerate vertex that the engine finds no way out of looks like
/// this, and a cold start under the same pricing rule can walk into the same vertex. A stalled
/// node is solved cold on a Devex framework ([`EdgeWeightMode::DualDevex`]), whose pivots take
/// another path. The retry runs under the same cap, so a node spends at most its cap twice, and
/// on what the first attempt left of the time limit, so a node never runs past its limit; a node
/// already priced by Devex is not retried.
///
/// The clock, and a cap the caller set below the default, are returned as they stand: they are
/// the caller's budget, and a retry would spend past it. The cold solve's iterations and DSE
/// recomputes are added to the returned solution's.
#[must_use]
pub fn solve_node(lp: &Model, warm: &WarmStart, opts: &LpOptions) -> (LpSolution, bool) {
    let started = Instant::now();
    let sol = reoptimize(lp, warm, opts);
    match retry_options(&sol, opts, started.elapsed()) {
        Some(retry) => (solve_cold(lp, warm, &retry, &sol), true),
        None => (sol, false),
    }
}

/// [`solve_node`] on a persistent warm-start handle ([`LpReopt`], one per racer): the same node
/// LP, the same fallback, but a node whose warm start is the basis the handle already
/// holds — a child the racer plunges into from the parent it just solved — re-solves on the
/// handle's own column store, factorization and edge weights, with no rebuild and no cold
/// refactorize; any other basis (a heap pick, a donated node) restores on the handle's column
/// store. The handle is cleared before a retry, so the next node starts fresh rather
/// than from the factorization that failed or stalled. `lp` must be the model every call on this
/// handle uses.
#[must_use]
pub fn solve_node_on(
    handle: &mut LpReopt,
    lp: &Model,
    warm: &WarmStart,
    opts: &LpOptions,
) -> (LpSolution, bool) {
    let started = Instant::now();
    let sol = handle.reoptimize(lp, warm, opts);
    match retry_options(&sol, opts, started.elapsed()) {
        Some(retry) => {
            handle.clear();
            (solve_cold(lp, warm, &retry, &sol), true)
        }
        None => (sol, false),
    }
}

/// Whether a warm start ended on a numerical failure rather than a budget: an unrepairable
/// singular basis, a concluded point the final audit rejected, or an exit no limit explains —
/// the dual loop gives up that way when every primal-infeasible row is refused as a pivot row
/// even on fresh factors. Each says the basis the node started from is the problem, not the node.
fn failed_numerically(sol: &LpSolution) -> bool {
    sol.status == LpStatus::IterationLimit
        && matches!(
            sol.stop_reason,
            StopReason::SingularBasis
                | StopReason::InfeasiblePoint
                | StopReason::RefactorChurn
                | StopReason::Unattributed
        )
}

/// Whether a node LP solved under `opts` stalled: it ended on the iteration cap, and that cap is
/// the LP's default or above, not a budget the caller lowered.
fn stalled(sol: &LpSolution, opts: &LpOptions) -> bool {
    sol.status == LpStatus::IterationLimit
        && sol.stop_reason == StopReason::IterationCap
        && opts.max_iters >= LpOptions::default().max_iters
}

/// The options a node is solved cold with after the attempt `sol`, which took `spent` under
/// `opts`, or `None` when `sol` stands: `opts` itself after a numerical failure, `opts` on a
/// Devex framework after a stall under any other pricing rule. A time limit is the node's, not
/// an attempt's: the retry gets what `spent` left of it.
fn retry_options<'o>(
    sol: &LpSolution,
    opts: &'o LpOptions,
    spent: Duration,
) -> Option<Cow<'o, LpOptions>> {
    let edge_weight = if failed_numerically(sol) {
        opts.edge_weight
    } else if stalled(sol, opts) && opts.edge_weight != EdgeWeightMode::DualDevex {
        EdgeWeightMode::DualDevex
    } else {
        return None;
    };
    let time_limit = opts
        .time_limit
        .map(|limit| (limit - spent.as_secs_f64()).max(0.0));
    if edge_weight == opts.edge_weight && time_limit == opts.time_limit {
        return Some(Cow::Borrowed(opts));
    }
    Some(Cow::Owned(LpOptions {
        edge_weight,
        time_limit,
        ..opts.clone()
    }))
}

/// The node solved cold — the model with the node's bounds applied — after the warm start `sol`
/// failed numerically or stalled; `sol`'s work is added to the cold solve's.
fn solve_cold(lp: &Model, warm: &WarmStart, opts: &LpOptions, sol: &LpSolution) -> LpSolution {
    let mut node = lp.clone();
    for &(col, lo, hi) in warm.bound_changes {
        node.col_lower[col] = lo;
        node.col_upper[col] = hi;
    }
    let mut cold = lp_solve(&node, opts);
    cold.iters += sol.iters;
    cold.dse_recomputes += sol.dse_recomputes;
    cold.dse_batched_recomputes += sol.dse_batched_recomputes;
    cold.refactorizes += sol.refactorizes;
    cold
}

/// A search's root cut loop separation: each round calls einheit's own separators the options
/// turn on and then the plugins', all through the plugin registry. A plugin's row the incumbent
/// violates is refused.
/// The progress event of a root still being solved: its LP bound `objective` (the LP's own
/// sense, raised by the cut loop as it runs) beside the shared incumbent. The tree has not begun,
/// so the frontier is empty.
/// Whether the closed-root loop and phase apply, from what the shipped root cut loop did
/// ([`ClosedRootTrigger`]): its first round left the bound unmoved (`first_round_unmoved`), or,
/// under [`ClosedRootTrigger::Stalled`], it ended on its stall rounds (`stop`). A loop that did
/// not run (`stop` is `None`) left the bound where the root LP had it, so it applies under both.
/// [`ClosedRootTrigger::Capped`] reads the first round here; what it adds for the loop is
/// [`closed_loop_probes`].
fn closed_root_applies(
    trigger: ClosedRootTrigger,
    first_round_unmoved: bool,
    stop: Option<cuts::LoopStop>,
    on_lattice: bool,
) -> bool {
    let Some(stop) = stop else {
        return true;
    };
    match trigger {
        ClosedRootTrigger::FirstRound | ClosedRootTrigger::Capped => first_round_unmoved,
        ClosedRootTrigger::Stalled => first_round_unmoved || stop == cuts::LoopStop::Tailoff,
        ClosedRootTrigger::Lattice => {
            first_round_unmoved || (stop == cuts::LoopStop::Tailoff && on_lattice)
        }
    }
}

/// Whether the bound `bound_key` sits on the objective's lattice of step `step` at least one
/// step below the incumbent `incumbent_key` (key space; [`ClosedRootTrigger::Lattice`]): every
/// incumbent lies on the lattice, so the distance is a whole number of steps.
fn on_lattice_below(bound_key: f64, incumbent_key: f64, step: f64) -> bool {
    if step <= 0.0 || !bound_key.is_finite() || !incumbent_key.is_finite() {
        return false;
    }
    let steps = (incumbent_key - bound_key) / step;
    steps >= 1.0 - 1e-6 && (steps - steps.round()).abs() <= 1e-6
}

/// Whether a closed-root loop runs the capped streak
/// ([`Options::closed_root_capped_stall_rounds`]) under `trigger`: the lattice trigger gives it to
/// the loop after a moved bound, and with `lattice_first_round`
/// ([`Options::closed_root_lattice_first_round`]) to the loop an unmoved first round let in while
/// the bound sits `on_lattice` below the incumbent ([`on_lattice_below`]).
fn lattice_loop_runs_capped_streak(
    trigger: ClosedRootTrigger,
    first_round_unmoved: bool,
    lattice_first_round: bool,
    on_lattice: bool,
) -> bool {
    trigger == ClosedRootTrigger::Lattice
        && (!first_round_unmoved || (lattice_first_round && on_lattice))
}

/// Whether the tree starts from the root's LP point before the root's cut loops run
/// ([`Options::root_tree_early`]): the setting is on, there are racers to take the tree, the root
/// is not already proved or walked, the model has no indicator sides (whose slack the root's
/// processing reads), its point is fractional, and the root's pool stays in the relaxation
/// (neither [`Options::root_cut_age`] nor the search paths take it).
fn root_tree_early_applies(
    opts: &Options,
    racers: usize,
    proved_or_walked: bool,
    indicators: bool,
    fractional: bool,
) -> bool {
    opts.root_tree_early
        && opts.root_cuts
        && racers > 1
        && !proved_or_walked
        && !indicators
        && fractional
        && opts.root_cut_age == 0
        && !path_rows_on(opts)
}

/// The share of the model's rows the root's cut pool must hold for its rows to join the tree as
/// live rows that leave by age ([`Options::root_cut_age`]): with fewer the node LPs gain little
/// and lose the cuts the root's children would not have had binding. Provisional, not fitted:
/// popso's guard for the same hand-over.
pub const ROOT_POOL_LEAVE_SHARE: f64 = 0.2;

/// The relative rise of the root LP's bound below which clique strengthening's rewrite counts as
/// leaving it where it was ([`Options::clique_strengthening_moved`]). A tolerance on equal LP
/// bounds, not a fitted value.
pub const CLIQUE_MOVED_TOL: f64 = 1e-9;

/// Whether the root's pool leaves the root's relaxation ([`Options::root_cut_age`],
/// [`Options::root_cut_path_age`]): an age is set and the pool, `relax_rows − base_rows` rows over
/// a relaxation of `base_rows`, holds at least [`ROOT_POOL_LEAVE_SHARE`] of them.
fn root_pool_leaves(opts: &Options, base_rows: usize, relax_rows: usize) -> bool {
    (opts.root_cut_age > 0 || path_rows_on(opts))
        && relax_rows > base_rows
        && (relax_rows - base_rows) as f64 >= ROOT_POOL_LEAVE_SHARE * base_rows as f64
}

/// Whether the root's pool rows may leave and return per search path
/// ([`Options::root_cut_path_age`]): the age is set, and no lazy check and no separation below
/// the root add rows of their own to the relaxation.
fn path_rows_on(opts: &Options) -> bool {
    opts.root_cut_path_age > 0 && opts.lazy.is_empty() && opts.node_cut_every == 0
}

/// The most versions the search paths may make ([`Options::root_cut_path_age`]); the memory share
/// the versions may hold (`live::room`) bounds them too. A safety bound, not fitted.
pub const PATH_VERSIONS: usize = 4096;

/// A path drops its aged pool rows only when at least this share of its rows is past the age, so
/// that versions are made in batches and not one row at a time. Provisional, not fitted.
pub const PATH_DROP_SHARE: f64 = 0.05;

/// What a node's children get on a search path ([`Options::root_cut_path_age`]): the version,
/// which rows of the node's version it keeps (their positions there), and their ages.
struct PathChild<'s> {
    version: &'s PathVersion,
    keep: Vec<usize>,
    ages: Box<[u8]>,
}

/// The rows of `lp` from `from` on as cuts, in row order: each is a `≤` row (the shape
/// [`cuts::with_cuts`] appends), so `with_cuts(` the first `from` rows `, cut_rows(lp, from))` is
/// `lp` again, entry for entry.
fn cut_rows(lp: &Model, from: usize) -> Vec<Cut> {
    let m = lp.num_rows();
    let mut out: Vec<Cut> = (from..m)
        .map(|i| Cut {
            cols: Vec::new(),
            coefs: Vec::new(),
            rhs: lp.row_upper[i],
        })
        .collect();
    for j in 0..lp.num_cols() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            if i >= from {
                let cut = &mut out[i - from];
                cut.cols.push(j);
                cut.coefs.push(lp.val[k]);
            }
        }
    }
    out
}

/// Whether the closed-root loop asks a root for a backlog ([`ClosedRootTrigger::Capped`]): the
/// shipped loop moved the bound in its first round and then ended on its stall rounds, so the
/// first-round condition keeps the closed loop out, and one closed round says whether its
/// families have more violated cuts here than a round can take.
fn closed_loop_probes(
    trigger: ClosedRootTrigger,
    first_round_unmoved: bool,
    stop: Option<cuts::LoopStop>,
) -> bool {
    trigger == ClosedRootTrigger::Capped
        && !first_round_unmoved
        && stop == Some(cuts::LoopStop::Tailoff)
}

fn root_event(shared: &Shared<'_>, dir: f64, objective: f64, elapsed: f64) -> SearchEvent {
    let inc_key = shared.incumbent_key();
    let bound = (dir * objective).min(inc_key);
    let raw = inc_key - bound;
    SearchEvent {
        nodes: shared.nodes(),
        frontier: 0,
        incumbent: shared.incumbent_objective(),
        dual_bound: bound.is_finite().then_some(dir * bound),
        gap: (inc_key.is_finite() && bound.is_finite() && raw > 0.0)
            .then(|| raw / inc_key.abs().max(1.0)),
        lp_iters: 0,
        elapsed,
    }
}

struct SearchSeparation<'p> {
    separators: Vec<(Separator, Family)>,
    /// The incumbent in the searched space when the loop started, and its objective.
    incumbent: Option<(Arc<Vec<f64>>, f64)>,
    remaining: Option<f64>,
    racer: usize,
    nodes: u64,
    feas_tol: f64,
    /// Points the separators offered, with the separator to credit.
    offered: Vec<(Vec<f64>, Option<String>)>,
    /// Separators a row of which the incumbent violated.
    refused: Vec<String>,
    /// Separators whose call failed, reported once each.
    failed: Vec<String>,
    /// The reporter's view of the loop, handed each round's raised bound (`None` with a silent
    /// reporter): the progress table follows the root while it runs, not only once it ends.
    progress: Option<&'p mut dyn FnMut(f64)>,
    /// Threads beside the caller that einheit's own families may separate on, side by side
    /// ([`Options::root_cut_parallel`]); `0` separates them in turn.
    parallel: usize,
}

impl Separation for SearchSeparation<'_> {
    fn separate(&mut self, round: &mut Round<'_>, out: &mut Vec<Cut>, families: &mut Vec<Family>) {
        if let Some(progress) = self.progress.as_mut() {
            progress(round.objective);
        }
        // einheit's own families come first; side by side they give the candidates they give in
        // turn, in the same order.
        let own = self
            .separators
            .iter()
            .take_while(|(_, family)| !matches!(family, Family::Plugin(_)))
            .count();
        let mut rest = &self.separators[..];
        if self.parallel > 0 && own >= 2 {
            let mine: Vec<Family> = rest[..own].iter().map(|&(_, family)| family).collect();
            round.separate_parallel(&mine, self.parallel, out, families);
            rest = &rest[own..];
        }
        let (model, x) = (round.model, round.x);
        for (sep, family) in rest {
            let start = out.len();
            let mut points = Vec::new();
            let mut call = Call {
                lp: model,
                incumbent: self.incumbent.as_ref().map(|(x, o)| (x.as_slice(), *o)),
                remaining: self.remaining,
                racer: self.racer,
                nodes: self.nodes,
                points: &mut points,
                lp_service: None,
                lp_iters: 0,
                node_depth: 0,
                node_bounds: &[],
            };
            if let Err(why) = sep.separate(&mut call, x, out, Some(&mut *round))
                && !self.failed.iter().any(|f| f == sep.name())
            {
                crate::mip::reporter::note!("einheit mip: {why}");
                self.failed.push(sep.name().to_owned());
            }
            let who = sep.credit();
            self.offered
                .extend(points.into_iter().map(|p| (p, who.clone())));
            if matches!(family, Family::Plugin(_))
                && let Some((inc, _)) = &self.incumbent
                && refuse_violated(out, start, inc, self.feas_tol)
                && let Some(who) = who
            {
                self.refused.push(who);
            }
            families.resize(out.len(), *family);
        }
    }
}

/// Drop the rows of `cuts` from `start` on that the verified point `x` violates; `true` when one
/// was dropped. A separator's row a verified point violates is not valid.
fn refuse_violated(cuts: &mut Vec<Cut>, start: usize, x: &[f64], tol: f64) -> bool {
    let before = cuts.len();
    let mut k = start;
    while k < cuts.len() {
        if cuts[k].violation(x) > tol * (1.0 + cuts[k].rhs.abs()) {
            cuts.remove(k);
        } else {
            k += 1;
        }
    }
    cuts.len() < before
}

/// A split for a node whose LP point is integral within the tolerance but fails the
/// original-model check: the unfixed integer column farthest from an integer (the first on a
/// tie), and a value `val` half a unit off its rounded value `r`, clamped into the column's box,
/// so the ordinary floor/ceil split cuts the box into `[lo, r]` and `[r + 1, hi]` (or
/// `[lo, r − 1]` and `[r, r]` when `r` is the upper bound). Both halves are non-empty and
/// smaller, so repeated failures below the node fix a column each time and terminate. `None`
/// when every integer column is fixed in the node's box (`trail` over `lp`'s bounds): there is
/// nothing left to split.
fn unverified_split(lp: &Model, trail: &[(usize, f64, f64)], x: &[f64]) -> Option<(usize, f64)> {
    // (column, distance from an integer, its rounded value clamped into the box, the box's top)
    let mut best: Option<(usize, f64, f64, f64)> = None;
    for (j, &v) in x.iter().enumerate() {
        if !lp.is_integer(j) {
            continue;
        }
        let (lo, hi) = trail
            .iter()
            .rev()
            .find(|t| t.0 == j)
            .map_or((lp.col_lower[j], lp.col_upper[j]), |t| (t.1, t.2));
        let (lo, hi) = (lo.ceil(), hi.floor());
        if lo >= hi {
            continue;
        }
        let off = (v - v.round()).abs();
        if best.is_none_or(|b| off > b.1) {
            best = Some((j, off, v.round().clamp(lo, hi), hi));
        }
    }
    best.map(|(j, _, r, hi)| (j, if r < hi { r + 0.5 } else { r - 0.5 }))
}

/// Why the main loop stopped.
enum Stop {
    /// Frontier exhausted — the proof is closed.
    Proven,
    Time,
    Nodes,
    /// The global relative gap closed to [`Options::mip_gap`] — proven within-gap.
    Gap,
    /// A node LP ended without a conclusion (iteration cap) — no trustworthy bound.
    Unknown,
    /// A controller in [`Options::callbacks`] asked to stop.
    Stopped,
    /// The process reached its memory limit.
    Memory,
    /// Another racer halted the search.
    Halted,
    /// The lead restarts the search on what probing found ([`Options::probing_race`]); the
    /// model waits in [`Racer::pending_restart`].
    Restart,
}

/// The root's restart decision ([`Racer::restart_decision`]).
enum Restart {
    /// Restart on this model; the root fixing fixed this many integer columns. The flag says the
    /// model already carries the rounds on probing's results ([`Options::implied_strengthening`]),
    /// so the restarted search runs them no more.
    On(Box<Model>, usize, bool),
    /// The root fixing leaves no point better than the incumbent: the incumbent is optimal.
    NothingBetter,
}

/// What a racer did, summed into the result.
#[derive(Debug, Default, Clone, Copy)]
struct RacerStats {
    lp_iters: u64,
    /// DSE recompute totals across every LP the racer runs (root + nodes + dives + probes) —
    /// the [`Solution::lp_dse_recomputes`] / [`Solution::lp_dse_batched_recomputes`] pair.
    lp_dse_recomputes: u64,
    lp_dse_batched_recomputes: u64,
    /// From-scratch factorizations across the root and node LPs — what the node handle saves.
    lp_refactorizes: u64,
    /// LP reoptimizations spent by the rounding dive — a public counter. Kept OUT of `nodes` (the
    /// tree-size diagnostic): a dive is a probe, not search.
    // LP reoptimizations spent by the rounding dive — the lever's public non-vacuity
    // observable. Kept OUT of `nodes` (the tree-size diagnostic): a dive is a probe, not search.
    dive_solves: u64,
    /// Fix-and-propagate walks run, and the incumbents they installed.
    fixprop_walks: u64,
    fixprop_found: u64,
    fixprop_decisions: u64,
    fix_propagate_flips: u64,
    fixprop_backtracks: u64,
    fixprop_repairs: u64,
    fixprop_repaired: u64,
    fixprop_stops: [fixprop::FixPropStop; fixprop::GUIDES.len()],
    /// What the walks cost (measurement only, the `stats` feature).
    #[cfg(feature = "stats")]
    fixprop_work: fixprop::FixPropWork,
    /// Seconds this thread ran heuristics (as the dedicated worker, in the pool, or on a point it
    /// took while waiting) and seconds it waited for work (measurement only, the `stats` feature).
    #[cfg(feature = "stats")]
    heur_secs: f64,
    #[cfg(feature = "stats")]
    idle_secs: f64,
    /// The root sub-MIP: its neighbourhood, why it ended, the share it fixed, its nodes.
    sub_mip_kind: submip::Kind,
    sub_mip_stop: submip::Stop,
    sub_mip_fixed_share: f64,
    sub_mip_nodes: u64,
    /// Sub-MIPs run, those whose neighbourhood held no point, those that found one, and the
    /// fixing rate the next would use ([`Options::sub_mip_adaptive`]).
    sub_mip_runs: u64,
    sub_mip_empty: u64,
    sub_mip_found: u64,
    /// Sub-MIPs centred on the incumbent a restarted search carries ([`Racer::carried_centre`]).
    sub_mip_carried: u64,
    sub_mip_rate: f64,
    /// Crossover sub-MIPs run, and those that improved the incumbent ([`Options::crossover`]).
    crossover_runs: u64,
    crossover_found: u64,
    /// Mutation sub-MIPs run, and those that improved the incumbent ([`Options::mutation`]).
    mutation_runs: u64,
    mutation_found: u64,
    /// Proximity sub-MIPs run, and those that improved the incumbent ([`Options::proximity`]).
    proximity_runs: u64,
    proximity_found: u64,
    fra_stop: fra::FraStop,
    fra_lp_iters: u64,
    fra_found: u64,
    fra_eq_refusal: Option<fra_eq::Refusal>,
    fra_eq_stop: fra::FraStop,
    fra_eq_found: u64,
    local_mip_runs: u64,
    local_mip_points: u64,
    local_mip_found: u64,
    local_mip_secs: f64,
    /// Candidates the node LP called integral that FAILED original-model re-verification —
    /// zero on a healthy solve; a nonzero count is a correctness alarm, reported not swallowed.
    failed_verifications: u64,
    /// Nodes whose point failed verification with every integer column fixed, again after a cold
    /// re-solve, and the least bound key among them: their subtrees were not searched, so the
    /// search can prove nothing while one is outstanding.
    unresolved_nodes: u64,
    unresolved_key: Option<f64>,
    /// Nodes solved again as their own only child because their own bounds cut off their LP
    /// point ([`Racer::resolve_as_child`]).
    node_resolves: u64,
    /// Incumbents installed by a primal heuristic.
    // Incumbents installed by a primal heuristic — the lever's non-vacuity observable.
    heur_incumbents: u64,
    /// Points this racer took from the heuristics queue and ran heuristics from.
    heur_jobs: u64,
    heur_pool_joins: u64,
    /// Open nodes this racer gave the pool in exchange batches.
    exchanged: u64,
    heur_pool_jobs: u64,
    /// How feasibility jump ended on this racer, and the moves it took.
    fj_stop: fj::FjStop,
    fj_moves: u64,
    fj_runs: u64,
    /// Parallel tempering's rounds and the incumbents its points became.
    tempering_rounds: u64,
    tempering_points: u64,
    /// Probe sets run with the objective cutoff as a row ([`Racer::cutoff_probe`]).
    cutoff_probes: u64,
    /// Nodes the cutoff probe's bounds proved empty ([`Options::probing_cutoff_fixings`]).
    cutoff_fix_prunes: u64,
    /// Feasibility-pump LP re-solves.
    fp_pumps: u64,
    /// Feasibility pumps that ended on a verified point.
    fp_found: u64,
    /// Node LPs re-solved cold after their warm start failed numerically ([`solve_node`]).
    node_retries: u64,
    /// Columns node propagation tightened, summed over nodes.
    prop_tightenings: u64,
    /// Of those, the bounds lexicographic reduction moved ([`Options::symmetry_lexred`]).
    lexred_tightenings: u64,
    /// Columns orbital fixing set to 0, and nodes it proved empty ([`Options::symmetry_orbital`]).
    orbital_fixings: u64,
    orbital_prunes: u64,
    /// Nodes propagation pruned without an LP solve.
    prop_prunes: u64,
    /// What conflict analysis learned; what its rows did is read off the racer's kind
    /// ([`Racer::conflict_report`]).
    conflict: ConflictReport,
    /// Entries of the chains recording nodes' own tightenings above their children — what a
    /// solved node adds to the tree beyond its children.
    chain_entries: u64,
    /// The most the racer's tree held at any memory reading or at its end, field by field.
    tree_peak: TreeMemory,
    /// What this racer's donations to the pool and takes from it did ([`Options::spill`]).
    spill: SpillStats,
    /// Columns the root certificate bounds for the whole search, at this racer's last derivation.
    rcf_root_tightenings: u64,
    /// Bounds node LPs' reduced costs tightened.
    rcf_tightenings: u64,
    /// Nodes reduced-cost fixing closed: their box holds nothing better than the incumbent.
    rcf_prunes: u64,
    /// LP solutions whose duals could not bound their box.
    rcf_refusals: u64,
    /// Nodes the certified bound kept open where the LP objective would have pruned them.
    certified_bound_kept: u64,
    /// Nodes whose children carry a certified bound below the LP objective.
    certified_bound_lowered: u64,
    restart_rcf_rounds: u64,
    /// Integral points split on an indicator's column ([`Branching::Indicator`]).
    indicator_branches: u64,
    /// Child LPs the brancher solved to decide branchings (strong branching), and their simplex
    /// iterations — the latter also counted in `lp_iters`.
    sb_probes: u64,
    sb_iters: u64,
    sb_helped_probes: u64,
    /// Candidates the brancher's strong-branching budget left unevaluated, read from the brancher
    /// once, when the racer finishes.
    sb_budget_skips: u64,
    /// Rows the lazy checks added at this racer's candidates.
    lazy_rows: u64,
    /// Rows separators added at this racer's nodes: the plugins', and einheit's own.
    node_cuts: u64,
    /// Nodes at which this racer ran the cut loop of einheit's own separators.
    node_cut_loops: u64,
    /// Nodes this racer solved on an older relaxation: their stored basis had a row binding
    /// that has since left ([`Options::node_cut_age`]).
    node_cut_misfits: u64,
    /// Pool rows that left this racer's paths, and that came back ([`Options::root_cut_path_age`]).
    path_rows_dropped: u64,
    path_rows_returned: u64,
    path_full_returns: u64,
}

impl RacerStats {
    fn add_lp(&mut self, sol: &LpSolution) {
        self.lp_iters += sol.iters;
        self.lp_dse_recomputes += sol.dse_recomputes;
        self.lp_dse_batched_recomputes += sol.dse_batched_recomputes;
        self.lp_refactorizes += sol.refactorizes;
    }
}

/// What the root did: its LP bound before and after the cut loop, and the loop's work. Written
/// once by the lead at the root — never on a per-node path.
#[derive(Debug, Clone, Copy)]
struct RootStats {
    /// The root LP objective before any cut (model sense); `NaN` until the root concludes.
    lp_bound: f64,
    /// The root LP objective on the relaxation the tree solves (model sense).
    cut_bound: f64,
    /// The bound the rounds' preview reached on the racing probe's result (model sense), when
    /// the lead previewed one ([`Options::implied_strengthening`]); NaN otherwise.
    preview_bound: f64,
    cut_rounds: u32,
    /// Of those, the rounds the loop ran after its stall rule would have ended it.
    cut_run_on: u32,
    /// Cuts in the frozen pool, and how many of them are GMI cuts.
    cuts: u64,
    cuts_gmi: u64,
    /// GMI cuts the loop kept from other optimal vertices ([`Options::gmi_bases`]).
    gmi_base_cuts: u64,
    cuts_agg: u64,
    cuts_stalled: u64,
    cuts_indicator: u64,
    cuts_clique: u64,
    cuts_zero_half: u64,
    /// Binding cuts the freeze retired because their row dual was zero.
    cuts_dual_free: u64,
    /// Rows of the frozen pool that joined the tree as live rows ([`Options::root_cut_age`]).
    rows_live: u64,
    /// Plugin separators' cuts in the frozen pool.
    cuts_plugin: u64,
    /// What building the clique table did, when the loop separated clique cuts.
    clique_table: crate::mip::clique::CliqueStats,
    /// Nonzeros of the frozen pool's cuts.
    cut_nnz: u64,
    cut_secs: f64,
    /// The root LP's cold solve time, seconds.
    lp_secs: f64,
    /// The root LP's simplex iterations from a slack basis: the most a fix-and-propagate walk's
    /// final LP, a restriction of it, may take ([`fixprop::FixPropParams::max_lp_iters`]).
    lp_iters: u64,
    /// What the interior-point method did on the root LP ([`Options::root_lp`]).
    ipm: crate::mip::RootIpm,
    /// Rounds the closed-root phase's loop kept, and whether its RENS found a point
    /// ([`Options::closed_root`]).
    closed_rounds: u32,
    /// Whether the root adopted the closed-root loop ([`Options::closed_root_loop`]).
    closed_loop: bool,
    /// Whether the tree started from the root's LP point before its cut loops
    /// ([`Options::root_tree_early`]).
    tree_early: bool,
    /// Whether the tree started before the root's heuristics
    /// ([`Options::root_heuristics_beside_tree`]).
    heuristics_beside: bool,
    closed_found: bool,
    /// Why the cut loop ended; `None` when it did not run.
    cut_stop: Option<cuts::LoopStop>,
    /// The shipped cut loop's first round left the bound where the root LP had it
    /// ([`RootCutRun::first_round_unmoved`](cuts::RootCutRun::first_round_unmoved)); `false` when
    /// the loop did not run.
    first_round_unmoved: bool,
    /// Rounds of the last cut loop that accepted the full per-round cap
    /// ([`RootCutRun::capped_rounds`](cuts::RootCutRun::capped_rounds)).
    capped_rounds: u32,
    /// Columns root propagation tightened before the root LP.
    prop_tightenings: u64,
    /// What clique strengthening did before the root LP ([`Options::clique_strengthening`]).
    clique: crate::mip::clique::Strengthened,
    /// The rewrite fired and was dropped for leaving the root LP's bound where it was
    /// ([`Options::clique_strengthening_moved`]).
    clique_reverted: bool,
    /// The root relaxation was unbounded with indicators undecided, so the search proved
    /// nothing ([`resolve_unbounded_root`](Racer::resolve_unbounded_root)).
    unbounded: bool,
}

impl Default for RootStats {
    fn default() -> Self {
        RootStats {
            lp_bound: f64::NAN,
            cut_bound: f64::NAN,
            preview_bound: f64::NAN,
            cut_rounds: 0,
            cut_run_on: 0,
            cuts: 0,
            cuts_gmi: 0,
            gmi_base_cuts: 0,
            cuts_agg: 0,
            cuts_stalled: 0,
            cuts_indicator: 0,
            cuts_clique: 0,
            cuts_zero_half: 0,
            cuts_dual_free: 0,
            rows_live: 0,
            tree_early: false,
            heuristics_beside: false,
            cuts_plugin: 0,
            clique_table: crate::mip::clique::CliqueStats::default(),
            cut_nnz: 0,
            cut_secs: 0.0,
            lp_secs: 0.0,
            lp_iters: 0,
            ipm: crate::mip::RootIpm::default(),
            closed_rounds: 0,
            closed_found: false,
            closed_loop: false,
            cut_stop: None,
            first_round_unmoved: false,
            capped_rounds: 0,
            prop_tightenings: 0,
            clique: crate::mip::clique::Strengthened::default(),
            clique_reverted: false,
            unbounded: false,
        }
    }
}

/// Node propagation's work cap, in passes over the relaxation's nonzeros. Provisional — not
/// fitted: one pass bounds a node's propagation by what one read of the matrix costs, the order
/// of the node LP's own fixed cost, however far a chain of rows runs.
const NODE_PROP_PASSES: f64 = 1.0;

/// Root propagation's work cap, in passes over the model's nonzeros. Provisional — not fitted:
/// the root propagates once, from every row, so it may run ten node caps.
const ROOT_PROP_PASSES: f64 = 10.0;

/// The least work any propagation may do, in row-nonzero visits. Provisional — not fitted: the
/// caps exist to bound a long chain of rows on a large model, and on a small one a few passes cost
/// nothing, so a cap never stops propagation below this.
const PROP_WORK_FLOOR: u64 = 1_000;

/// A work cap of `passes` over `nnz` nonzeros, in row-nonzero visits, at least
/// [`PROP_WORK_FLOOR`].
fn prop_work(passes: f64, nnz: usize) -> u64 {
    ((passes * nnz as f64).ceil() as u64).max(PROP_WORK_FLOOR)
}

/// Whether some integer column of `lp` sits more than `int_tol` from an integer at `x`.
fn fractional(lp: &Model, x: &[f64], int_tol: f64) -> bool {
    (0..lp.num_cols()).any(|j| lp.is_integer(j) && (x[j] - x[j].round()).abs() > int_tol)
}

/// The root cut loop's wall budget: [`RootCutStops::effort_factor`] root-LP solve times, at least
/// [`RootCutStops::floor_secs`], and never more than [`RootCutStops::time_share`] of the
/// time limit or what is left of it.
fn root_cut_budget(
    stops: &RootCutStops,
    root_lp_secs: f64,
    time_limit: Option<f64>,
    remaining: Option<f64>,
) -> f64 {
    let mut budget = (stops.effort_factor * root_lp_secs).max(stops.floor_secs);
    if let Some(t) = time_limit {
        budget = budget.min(t * stops.time_share);
    }
    if let Some(r) = remaining {
        budget = budget.min(r.max(0.0));
    }
    budget
}

/// How a search ended, before the result is assembled from it and the shared state.
struct Outcome {
    status: Status,
    /// The proven global bound in key space; `NaN` on [`Status::Optimal`] (the incumbent is
    /// the bound).
    dual_key: f64,
    stats: RacerStats,
    /// The root's bounds and cut-loop work (the lead's; a helper's is the default).
    root: RootStats,
    /// Open nodes left, for the final snapshot.
    frontier: usize,
    /// The point to report instead of the incumbent: the model with no integer columns reports its
    /// LP solution.
    lp_point: Option<(f64, Vec<f64>)>,
    /// The controller that stopped a nested search (the unbounded-root probe).
    stopped_by: Option<String>,
    /// Whether the racer took part in the race; `status` and `dual_key` of a raced outcome are
    /// decided by [`merge`] from the search's halt reason.
    raced: bool,
    /// The lowest bound key the racer still held open when it stopped, a node it was solving
    /// included.
    open_key: f64,
    /// The model the search restarts on, and the integer columns the root fixing fixed
    /// ([`Options::restart`]): the lead's root asked for a restart.
    restart: Option<(Model, usize, bool)>,
    /// Arena nodes still holding a basis, and the distinct allocations among them (test builds
    /// only: the node-memory invariant's readout).
    #[cfg(test)]
    bases_held: (usize, usize),
    /// Live arena nodes that no open node (or the plunge target) descends to (test builds only).
    #[cfg(test)]
    unreachable_live: usize,
    /// Children stored below a chain of their parent's propagated tightenings (test builds only).
    #[cfg(test)]
    chained_children: u64,
}

impl Outcome {
    /// A search that ended before any racer ran: presolve decided it.
    fn at_root(status: Status, dual_key: f64) -> Self {
        Outcome {
            status,
            dual_key,
            stats: RacerStats::default(),
            root: RootStats::default(),
            frontier: 0,
            lp_point: None,
            stopped_by: None,
            raced: false,
            open_key: f64::INFINITY,
            restart: None,
            #[cfg(test)]
            bases_held: (0, 0),
            #[cfg(test)]
            unreachable_live: 0,
            #[cfg(test)]
            chained_children: 0,
        }
    }
}

/// Combine the racers' outcomes (the lead's first) into the search's.
fn merge(shared: &Shared<'_>, outcomes: Vec<Outcome>) -> Outcome {
    let mut it = outcomes.into_iter();
    let mut o = it.next().expect("the lead racer's outcome");
    if !o.raced {
        return o; // the search ended at the root; the helpers did nothing
    }
    for h in it {
        o.stats.lp_iters += h.stats.lp_iters;
        o.stats.lp_dse_recomputes += h.stats.lp_dse_recomputes;
        o.stats.lp_dse_batched_recomputes += h.stats.lp_dse_batched_recomputes;
        o.stats.lp_refactorizes += h.stats.lp_refactorizes;
        o.stats.dive_solves += h.stats.dive_solves;
        o.stats.fixprop_walks += h.stats.fixprop_walks;
        o.stats.fixprop_found += h.stats.fixprop_found;
        o.stats.fixprop_decisions += h.stats.fixprop_decisions;
        o.stats.fix_propagate_flips += h.stats.fix_propagate_flips;
        o.stats.fixprop_backtracks += h.stats.fixprop_backtracks;
        o.stats.fixprop_repairs += h.stats.fixprop_repairs;
        o.stats.fixprop_repaired += h.stats.fixprop_repaired;
        #[cfg(feature = "stats")]
        o.stats.fixprop_work.add(&h.stats.fixprop_work);
        #[cfg(feature = "stats")]
        {
            o.stats.heur_secs += h.stats.heur_secs;
            o.stats.idle_secs += h.stats.idle_secs;
        }
        if o.stats.fixprop_stops[0] == fixprop::FixPropStop::NotRun {
            o.stats.fixprop_stops = h.stats.fixprop_stops;
        }
        if o.stats.sub_mip_stop == submip::Stop::NotRun {
            o.stats.sub_mip_kind = h.stats.sub_mip_kind;
            o.stats.sub_mip_stop = h.stats.sub_mip_stop;
            o.stats.sub_mip_fixed_share = h.stats.sub_mip_fixed_share;
        }
        o.stats.sub_mip_nodes += h.stats.sub_mip_nodes;
        // The rate of the racer that ran the most sub-MIPs: the queue's worker, when there is one.
        if h.stats.sub_mip_runs > o.stats.sub_mip_runs {
            o.stats.sub_mip_rate = h.stats.sub_mip_rate;
        }
        o.stats.sub_mip_runs += h.stats.sub_mip_runs;
        o.stats.sub_mip_empty += h.stats.sub_mip_empty;
        o.stats.sub_mip_found += h.stats.sub_mip_found;
        o.stats.sub_mip_carried += h.stats.sub_mip_carried;
        o.stats.crossover_runs += h.stats.crossover_runs;
        o.stats.crossover_found += h.stats.crossover_found;
        o.stats.mutation_runs += h.stats.mutation_runs;
        o.stats.mutation_found += h.stats.mutation_found;
        o.stats.proximity_runs += h.stats.proximity_runs;
        o.stats.proximity_found += h.stats.proximity_found;
        o.stats.fra_lp_iters += h.stats.fra_lp_iters;
        o.stats.fra_found += h.stats.fra_found;
        o.stats.fra_eq_found += h.stats.fra_eq_found;
        if o.stats.fra_eq_stop == fra::FraStop::NotRun && o.stats.fra_eq_refusal.is_none() {
            o.stats.fra_eq_stop = h.stats.fra_eq_stop;
            o.stats.fra_eq_refusal = h.stats.fra_eq_refusal;
        }
        if o.stats.fra_stop == fra::FraStop::NotRun {
            o.stats.fra_stop = h.stats.fra_stop;
        }
        o.stats.local_mip_runs += h.stats.local_mip_runs;
        o.stats.local_mip_points += h.stats.local_mip_points;
        o.stats.local_mip_found += h.stats.local_mip_found;
        o.stats.local_mip_secs += h.stats.local_mip_secs;
        o.stats.failed_verifications += h.stats.failed_verifications;
        o.stats.unresolved_nodes += h.stats.unresolved_nodes;
        o.stats.node_resolves += h.stats.node_resolves;
        o.stats.unresolved_key = match (o.stats.unresolved_key, h.stats.unresolved_key) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        o.stats.heur_incumbents += h.stats.heur_incumbents;
        o.stats.heur_jobs += h.stats.heur_jobs;
        o.stats.heur_pool_joins += h.stats.heur_pool_joins;
        o.stats.exchanged += h.stats.exchanged;
        o.stats.heur_pool_jobs += h.stats.heur_pool_jobs;
        if o.stats.fj_stop == fj::FjStop::NotRun {
            o.stats.fj_stop = h.stats.fj_stop;
        }
        o.stats.fj_moves += h.stats.fj_moves;
        o.stats.fj_runs += h.stats.fj_runs;
        o.stats.tempering_rounds += h.stats.tempering_rounds;
        o.stats.tempering_points += h.stats.tempering_points;
        o.stats.cutoff_probes += h.stats.cutoff_probes;
        o.stats.cutoff_fix_prunes += h.stats.cutoff_fix_prunes;
        o.stats.fp_pumps += h.stats.fp_pumps;
        o.stats.fp_found += h.stats.fp_found;
        o.stats.node_retries += h.stats.node_retries;
        o.stats.prop_tightenings += h.stats.prop_tightenings;
        o.stats.lexred_tightenings += h.stats.lexred_tightenings;
        o.stats.orbital_fixings += h.stats.orbital_fixings;
        o.stats.orbital_prunes += h.stats.orbital_prunes;
        o.stats.conflict.add(&h.stats.conflict);
        o.stats.prop_prunes += h.stats.prop_prunes;
        o.stats.chain_entries += h.stats.chain_entries;
        o.stats.tree_peak = o.stats.tree_peak.sum(h.stats.tree_peak);
        o.stats.spill.add(&h.stats.spill);
        o.stats.rcf_root_tightenings = o
            .stats
            .rcf_root_tightenings
            .max(h.stats.rcf_root_tightenings);
        o.stats.rcf_tightenings += h.stats.rcf_tightenings;
        o.stats.rcf_prunes += h.stats.rcf_prunes;
        o.stats.rcf_refusals += h.stats.rcf_refusals;
        o.stats.certified_bound_kept += h.stats.certified_bound_kept;
        o.stats.certified_bound_lowered += h.stats.certified_bound_lowered;
        o.stats.restart_rcf_rounds += h.stats.restart_rcf_rounds;
        o.stats.indicator_branches += h.stats.indicator_branches;
        o.stats.sb_probes += h.stats.sb_probes;
        o.stats.sb_iters += h.stats.sb_iters;
        o.stats.sb_helped_probes += h.stats.sb_helped_probes;
        o.stats.sb_budget_skips += h.stats.sb_budget_skips;
        o.stats.lazy_rows += h.stats.lazy_rows;
        o.stats.node_cuts += h.stats.node_cuts;
        o.stats.node_cut_loops += h.stats.node_cut_loops;
        o.stats.node_cut_misfits += h.stats.node_cut_misfits;
        o.stats.path_rows_dropped += h.stats.path_rows_dropped;
        o.stats.path_rows_returned += h.stats.path_rows_returned;
        o.stats.path_full_returns += h.stats.path_full_returns;
        o.frontier += h.frontier;
        o.open_key = o.open_key.min(h.open_key);
    }
    let (pooled_key, pooled) = shared.pooled();
    o.frontier += pooled;
    let open_key = o.open_key.min(pooled_key);
    let has_incumbent = shared.incumbent_key().is_finite();
    (o.status, o.dual_key) = match shared.halt_reason() {
        // No open node anywhere: the incumbent is THE optimum (or none exists).
        Some(Halt::Proven) if has_incumbent => (Status::Optimal, f64::NAN),
        Some(Halt::Proven) => (Status::Infeasible, f64::INFINITY),
        Some(Halt::Time) => (Status::TimeLimit, open_key.min(shared.incumbent_key())),
        Some(Halt::Nodes) => (Status::NodeLimit, open_key.min(shared.incumbent_key())),
        // A racer stops on the gap it reads from the other racers' published bounds, which can
        // lag: by the time the outcomes are merged every open bound may already meet the
        // incumbent. That is a finished proof, not a gap-limited one.
        Some(Halt::Gap) if has_incumbent && open_key >= shared.incumbent_key() => {
            (Status::Optimal, f64::NAN)
        }
        Some(Halt::Gap) => (Status::GapLimit, open_key.min(shared.incumbent_key())),
        Some(Halt::Stopped) => (Status::Stopped, open_key.min(shared.incumbent_key())),
        Some(Halt::Memory) => (Status::MemLimit, open_key.min(shared.incumbent_key())),
        // A raced search always records its reason; anything else claims nothing.
        Some(Halt::Unknown | Halt::Root | Halt::Panicked) | None => {
            (Status::Unknown, open_key.min(shared.incumbent_key()))
        }
    };
    o
}

/// Assemble the result from a search's outcome and its shared state.
fn finish(mut shared: Shared<'_>, mut o: Outcome) -> Solution {
    // What the pool did with the racers' batches: pruned unread, held at most, written to disk.
    o.stats.spill.add(&shared.l1_stats());
    let pump = shared.pump.take();
    let credits = shared.take_credits();
    // A verified point violated a separator's row: the row was wrong, so the bound it gave is
    // not a bound, and nothing the search closed with it is proven.
    if credits.withdrawn.is_some() {
        o.stats.unresolved_key = Some(f64::NEG_INFINITY);
    }
    // An unresolved node's subtree was never searched: no proof holds while one is outstanding,
    // and its bound belongs in the dual bound.
    if let Some(key) = o.stats.unresolved_key {
        match o.status {
            Status::Optimal | Status::Infeasible => {
                o.status = Status::Unknown;
                o.dual_key = key.min(shared.incumbent_key());
            }
            _ if o.dual_key.is_nan() => {}
            _ => o.dual_key = o.dual_key.min(key),
        }
    }
    if o.stats.failed_verifications > 0 {
        crate::mip::reporter::note!(
            "einheit mip: {} incumbent candidate(s) failed re-verification",
            o.stats.failed_verifications
        );
    }
    let (objective, x) = match o.lp_point {
        Some(point) => point,
        None => match shared.incumbent() {
            Some(i) => (i.objective, i.x),
            None => (f64::NAN, Vec::new()),
        },
    };
    let (dual_bound, gap) = match o.status {
        Status::Optimal => (objective, 0.0),
        // No racer published a bound: the search stopped before one (a limit during the root).
        // The root LP's bound, when the root solved, is what was proved; otherwise nothing was,
        // and the bound is the vacuous one. Never the incumbent's objective, which would claim
        // the optimality the search never proved.
        _ if o.dual_key.is_nan() => {
            let root = o.root.cut_bound;
            if root.is_finite() && !objective.is_nan() {
                // A root bound past the incumbent leaves nothing better: it bounds at the incumbent.
                let db = if shared.dir() > 0.0 {
                    root.min(objective)
                } else {
                    root.max(objective)
                };
                (db, (objective - db).abs() / objective.abs().max(1.0))
            } else if root.is_finite() {
                (root, f64::INFINITY)
            } else {
                (-shared.dir() * f64::INFINITY, f64::INFINITY)
            }
        }
        _ => {
            let db = shared.dir() * o.dual_key; // back to model sense
            let gap = if objective.is_nan() || !db.is_finite() {
                f64::INFINITY
            } else {
                (objective - db).abs() / objective.abs().max(1.0)
            };
            (db, gap)
        }
    };
    let (level2_imports, level2_rejects) = shared.level2_counts();
    let mut sol = Solution {
        status: o.status,
        objective,
        x,
        dual_bound,
        gap,
        nodes: shared.nodes(),
        lp_iters: o.stats.lp_iters,
        lp_dse_recomputes: o.stats.lp_dse_recomputes,
        lp_dse_batched_recomputes: o.stats.lp_dse_batched_recomputes,
        lp_refactorizes: o.stats.lp_refactorizes,
        node_handle: shared.node_handle(),
        propagation: shared.propagation(),
        prop_root_tightenings: o.root.prop_tightenings,
        clique_rows_extended: o.root.clique.rows_extended as u64,
        clique_rows_dropped: o.root.clique.rows_dropped as u64,
        clique_fixed: o.root.clique.fixed as u64,
        clique_reverted: o.root.clique_reverted,
        prop_tightenings: o.stats.prop_tightenings,
        lexred_tightenings: o.stats.lexred_tightenings,
        orbital_fixings: o.stats.orbital_fixings,
        orbital_prunes: o.stats.orbital_prunes,
        conflict: o.stats.conflict,
        prop_prunes: o.stats.prop_prunes,
        reduced_cost_fixing: shared.reduced_cost_fixing(),
        rcf_root_tightenings: o.stats.rcf_root_tightenings,
        rcf_tightenings: o.stats.rcf_tightenings,
        rcf_prunes: o.stats.rcf_prunes,
        rcf_refusals: o.stats.rcf_refusals,
        certified_bound_kept: o.stats.certified_bound_kept,
        certified_bound_lowered: o.stats.certified_bound_lowered,
        restart_rcf_rounds: o.stats.restart_rcf_rounds,
        restarts: 0,
        restart_fixed: 0,
        implied_integers: 0,
        objective_lattice: 0.0,
        indicator_branches: o.stats.indicator_branches,
        heur_incumbents: o.stats.heur_incumbents,
        heur_jobs: o.stats.heur_jobs,
        heur_pool_joins: o.stats.heur_pool_joins,
        node_exchanged: o.stats.exchanged,
        heur_pool_jobs: o.stats.heur_pool_jobs,
        heur_pool_peak: shared.pool_counts().1 as u64,
        heur_tree_secs: shared.ledger().tree_secs(),
        heur_sub_mip_calls: shared.ledger().account(schedule::SUB_MIP).calls,
        heur_sub_mip_secs: shared.ledger().account(schedule::SUB_MIP).secs,
        heur_sub_mip_found: shared.ledger().account(schedule::SUB_MIP).found,
        fj_stop: o.stats.fj_stop.as_str(),
        fj_moves: o.stats.fj_moves,
        fj_runs: o.stats.fj_runs,
        tempering_rounds: o.stats.tempering_rounds,
        tempering_points: o.stats.tempering_points,
        cutoff_probes: o.stats.cutoff_probes + shared.cutoff_probes(),
        cutoff_fixings: shared.cutoff_bounds().len() as u64,
        cutoff_fix_prunes: o.stats.cutoff_fix_prunes,
        fp_pumps: o.stats.fp_pumps,
        fp_found: o.stats.fp_found,
        dive_solves: o.stats.dive_solves,
        fixprop_walks: o.stats.fixprop_walks,
        fixprop_found: o.stats.fixprop_found,
        fixprop_decisions: o.stats.fixprop_decisions,
        fix_propagate_flips: o.stats.fix_propagate_flips,
        fixprop_backtracks: o.stats.fixprop_backtracks,
        fixprop_repairs: o.stats.fixprop_repairs,
        fixprop_repaired: o.stats.fixprop_repaired,
        fixprop_stop: o.stats.fixprop_stops[0].as_str(),
        fixprop_locks_stop: o.stats.fixprop_stops[1].as_str(),
        #[cfg(feature = "stats")]
        fixprop_work: o.stats.fixprop_work,
        #[cfg(feature = "stats")]
        heur_secs: o.stats.heur_secs,
        #[cfg(feature = "stats")]
        idle_secs: o.stats.idle_secs,
        #[cfg(feature = "stats")]
        incumbent_trail: shared
            .trail
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|&(at, objective, found)| (at, objective, found.as_str()))
            .collect(),
        sub_mip_kind: o.stats.sub_mip_kind.as_str(),
        sub_mip_stop: o.stats.sub_mip_stop.as_str(),
        sub_mip_fixed_share: o.stats.sub_mip_fixed_share,
        sub_mip_nodes: o.stats.sub_mip_nodes,
        implied_strengthened: strengthen::Strengthened::default(),
        implied_rounds: 0,
        implied_aggregated: 0,
        implied_lifted: 0,
        sub_mip_runs: o.stats.sub_mip_runs,
        sub_mip_empty: o.stats.sub_mip_empty,
        sub_mip_found: o.stats.sub_mip_found,
        sub_mip_carried: o.stats.sub_mip_carried,
        crossover_runs: o.stats.crossover_runs,
        crossover_found: o.stats.crossover_found,
        mutation_runs: o.stats.mutation_runs,
        mutation_found: o.stats.mutation_found,
        proximity_runs: o.stats.proximity_runs,
        proximity_found: o.stats.proximity_found,
        fra_stop: o.stats.fra_stop.as_str(),
        fra_lp_iters: o.stats.fra_lp_iters,
        fra_found: o.stats.fra_found,
        fra_eq_refusal: o
            .stats
            .fra_eq_refusal
            .map_or("none", fra_eq::Refusal::as_str),
        fra_eq_stop: o.stats.fra_eq_stop.as_str(),
        fra_eq_found: o.stats.fra_eq_found,
        local_mip_runs: o.stats.local_mip_runs,
        local_mip_points: o.stats.local_mip_points,
        local_mip_found: o.stats.local_mip_found,
        local_mip_secs: o.stats.local_mip_secs,
        closed_root_rounds: o.root.closed_rounds,
        closed_root_found: o.root.closed_found,
        closed_root_loop: o.root.closed_loop,
        sub_mip_rate: o.stats.sub_mip_rate,
        node_retries: o.stats.node_retries,
        unresolved_nodes: o.stats.unresolved_nodes,
        node_resolves: o.stats.node_resolves,
        sb_probes: o.stats.sb_probes,
        sb_iters: o.stats.sb_iters,
        sb_helped_probes: o.stats.sb_helped_probes,
        sb_budget_skips: o.stats.sb_budget_skips,
        wall_secs: shared.elapsed(),
        stopped_by: None,
        level2_imports,
        level2_rejects,
        racers: shared.racers(),
        heur_worker: shared.heur_worker(),
        donations: shared.donations(),
        root_lp_bound: o.root.lp_bound,
        root_cut_bound: o.root.cut_bound,
        restart_preview_bound: o.root.preview_bound,
        root_cut_rounds: o.root.cut_rounds,
        root_cut_run_on_rounds: o.root.cut_run_on,
        root_cuts: o.root.cuts,
        root_cuts_gmi: o.root.cuts_gmi,
        root_gmi_base_cuts: o.root.gmi_base_cuts,
        root_cuts_agg: o.root.cuts_agg,
        root_cuts_stalled: o.root.cuts_stalled,
        root_cuts_indicator: o.root.cuts_indicator,
        root_cuts_clique: o.root.cuts_clique,
        root_cuts_zerohalf: o.root.cuts_zero_half,
        root_cuts_dual_free: o.root.cuts_dual_free,
        root_rows_live: o.root.rows_live,
        root_tree_early: o.root.tree_early,
        root_heuristics_beside: o.root.heuristics_beside,
        clique_table: o.root.clique_table,
        last_root: crate::mip::LastRoot {
            cut_bound: o.root.cut_bound,
            cut_rounds: o.root.cut_rounds,
            cuts_clique: o.root.cuts_clique,
            cuts_zerohalf: o.root.cuts_zero_half,
            clique_table: o.root.clique_table,
        },
        root_cut_nnz: o.root.cut_nnz,
        root_cut_secs: o.root.cut_secs,
        root_lp_secs: o.root.lp_secs,
        root_lp_iters: o.root.lp_iters,
        root_ipm: o.root.ipm,
        root_cut_stop: o.root.cut_stop.map_or("off", cuts::LoopStop::as_str),
        memory_limit: shared.memory_limit(),
        tree_memory: o.stats.tree_peak,
        spill: o.stats.spill.into(),
        presolved: None,
        postsolve_rejects: shared.postsolve_rejects(),
        postsolve_repairs: shared.postsolve_repairs(),
        parity: ParityReport::OFF,
        probing: shared.probe_report().unwrap_or(ProbeReport::OFF),
        // The symmetry pass is the caller's to report ([`race_on`]); the root's choice between
        // the chain and orbital fixing is this search's.
        symmetry: match shared.chain_kept() {
            Some((kept, secs)) => SymmetryReport {
                choice: if kept {
                    ChainChoice::Chain
                } else {
                    ChainChoice::Orbital
                },
                read_secs: secs,
                ..SymmetryReport::OFF
            },
            None => SymmetryReport::OFF,
        },
        strengthened: strengthen::Strengthened::default(),
        dual_aggregated: 0,
        paired_clique_rows: 0,
        indicator_rejects: shared.indicator_rejects(),
        indicator_couplings: 0,
        contributors: credits.contributors.into_iter().collect(),
        trusted: credits.trusted.into_iter().collect(),
        proof_withdrawn: credits.withdrawn,
        lazy_rows: o.stats.lazy_rows,
        node_cuts: o.stats.node_cuts,
        node_cut_loops: o.stats.node_cut_loops,
        node_cuts_removed: shared.live_rows_removed(),
        node_cut_misfits: o.stats.node_cut_misfits,
        path_versions: shared.path_rows().map_or(0, |p| p.len() as u64),
        path_rows_dropped: o.stats.path_rows_dropped,
        path_rows_returned: o.stats.path_rows_returned,
        path_full_returns: o.stats.path_full_returns,
        root_cuts_plugin: o.root.cuts_plugin,
        root_unbounded: o.root.unbounded,
    }
    .reported(pump, o.frontier);
    if o.status == Status::Stopped && o.stopped_by.is_some() {
        sol.stopped_by = o.stopped_by;
    }
    sol
}

/// One racer: the level-0 half of a search — its subtree, its plunge, its brancher and its
/// counters. What it shares with other racers goes through [`Shared`].
struct Racer<'s, 'a, Br: Brancher, R: Reporter> {
    lp: &'a Model,
    opts: &'a Options,
    shared: &'s Shared<'a>,
    /// This racer's index; racer 0 is the lead, which solves the root on the calling thread,
    /// reports, and talks to the observers' snapshot cadence and level 2.
    me: usize,
    /// The output seam: every use sits behind `if R::ACTIVE` — statically dead under
    /// [`Silent`].
    rep: &'s mut R,
    brancher: Br,
    /// Node-LP options: the caller's [`Options::lp`] with the v1 invariants forced.
    lp_opts: LpOptions,
    /// `+1.0` for Minimize, `-1.0` for Maximize — `key(v) = dir * v`.
    dir: f64,
    rule: PruneRule,

    /// The node LPs' options: [`Racer::lp_opts`] with the time limit rewritten per node, kept so a
    /// node does not clone the options.
    node_opts: LpOptions,
    /// The persistent warm-start handle the node LPs are solved on ([`Options::node_handle`]);
    /// `None` solves every node through the stateless entry.
    handle: Option<LpReopt>,
    /// The node's box and its constraint kinds ([`Options::propagation`]), made at this
    /// racer's first node over the relaxation the nodes solve; `None` until then, and whenever
    /// neither propagation nor reduced-cost fixing is on.
    prop: Option<Propagator<'s>>,
    /// With [`Options::conflict_resolve`]: the node's root-to-node bound trail and the positions
    /// of its branchings, which conflict resolution reads.
    conflict_path: (Vec<(usize, f64, f64)>, Vec<u32>),
    /// With [`Options::conflict_resolve`]: resolvents waiting to join the relaxation as conflict
    /// rows, and how many this racer has added.
    conflict_cuts: (Vec<Cut>, usize),
    /// The node LP's reduced-cost certificate ([`Options::reduced_cost_fixing`]), one buffer
    /// the racer reuses.
    cert: Certificate,
    /// The certified bound reduced-cost fixing took from the node LP just solved, read (and
    /// cleared) by the node's bound ([`Options::certified_node_bound`]).
    node_cert: Option<f64>,
    /// Derives conflict analysis's proofs from node LPs ([`Options::conflict_analysis`]).
    analyzer: Analyzer,
    /// Resolves a proof of a node's emptiness to a clause ([`Options::conflict_analysis`]).
    explainer: Explainer,
    /// How many of the search's learned rows this racer has read into its kind, and the buffer it
    /// reads the new ones into.
    proofs_read: u64,
    fresh: Vec<Arc<Proof>>,
    /// The global bounds the root certificate implies at cutoff `root_fix_key`, as absolute
    /// `(col, lo, hi)` bound changes every node applies to its box.
    root_fixes: Vec<(usize, f64, f64)>,
    /// The cutoff probe's bounds this racer applies at its nodes
    /// ([`Options::probing_cutoff_fixings`]), and the version of them it read.
    cutoff_bounds: Arc<Vec<(usize, f64, f64)>>,
    cutoff_bounds_read: u64,
    /// The version of the cutoff probe's bounds the lead last weighed for a restart
    /// ([`Racer::cutoff_checkpoint`]).
    cutoff_restart_read: u64,
    /// Scratch: the columns branched on along the path to the node being prepared, for
    /// lexicographic reduction's dynamic order ([`Options::symmetry_lexred`]).
    branched: Vec<u32>,
    /// The model the lead restarts on and the integer columns it fixes, set when the tree walk
    /// stops for a restart ([`Stop::Restart`]).
    pending_restart: Option<(Model, usize, bool)>,
    /// The share of the integer columns the racer's next sub-MIP may fix
    /// ([`Options::sub_mip_adaptive`]).
    fixing_rate: submip::FixingRate,
    /// Whether this search's root adopted the closed-root loop ([`Options::closed_root_loop`]).
    closed_loop_ran: bool,
    /// Whether the racer runs a point of the heuristics queue: the queue's worker always, a
    /// racer on the queue's idle time while it does.
    on_job: bool,
    /// The heuristics a lone racer runs itself ([`Options::heuristic_queue_one_racer`]), set up before its
    /// first node.
    local: Option<LocalHeur>,
    /// Crossover's place in the solution pool ([`Options::crossover`]): the incumbent it is
    /// pairing (the count of installs), and how many pooled points it has crossed it with.
    crossed: (u64, usize),
    /// Mutation sub-MIPs this racer ran ([`Options::mutation`]): each draws its neighbourhood
    /// with the next seed.
    mutations: u64,
    /// The root LP's row duals and point, kept by the lead when the heuristics queue defers the
    /// root heuristics with restarts on: the restart is then decided in the tree, at each better
    /// incumbent.
    root_sol: Option<(Vec<f64>, Vec<f64>)>,
    /// When the racer was made, and when its root ended and its tree began: what a restart
    /// would discard is read against what the root took ([`Racer::restart_is_due`]).
    race_began: Instant,
    tree_began: Option<Instant>,
    root_fix_key: f64,
    /// The root box the global bounds are derived in; made at the first derivation.
    root_box: Option<NodeBox>,
    /// The picked-up node's bound changes — its trail, then its own propagated tightenings — in
    /// one buffer the racer reuses.
    trail: Vec<(usize, f64, f64)>,
    /// The handle a brancher solves its child LPs on ([`NodeView::handle`]); empty, and free,
    /// until a brancher uses it.
    sb_handle: LpReopt,
    /// The clique table the root cut loop separated from, kept on the lead so a probe that
    /// publishes later restarts the search only for conflicts it lacks ([`Self::probe_checkpoint`]).
    root_cliques: Option<CliqueTable>,

    tree: Tree,
    /// The picked-up node's warm start, unpacked into one buffer the racer reuses.
    warm: Vec<BasisStatus>,
    /// The plunge target: dive here next, skipping the frontier.
    plunge: Option<NodeId>,
    /// How often the children of the search's branchings were cut off, every racer's, for a
    /// branching rule that reads it ([`NodeView::history`]).
    history: BranchHistory,
    /// What strong branching has cost the search against its other LPs, every racer's, for a
    /// branching rule that reads it ([`NodeView::ledger`]), and how many of this racer's LP
    /// iterations outside strong branching it holds.
    probe_ledger: ProbeLedger,
    ledger_lp_iters: u64,
    /// Prune threshold in key space (`+inf` until the first incumbent verifies), derived from
    /// the shared incumbent key this racer last read ([`Racer::sync_cutoff`]).
    cutoff_key: f64,
    /// The shared incumbent key `cutoff_key` was derived from.
    seen_key: f64,
    /// The cutoff key [`Racer::cutoff_probe`] last probed under; `+inf` before it ran.
    cutoff_probed: f64,
    /// The bound key of the node being solved; `+inf` between nodes. Part of what this racer
    /// holds open, so a stop in the middle of a node still reports a sound dual bound.
    in_flight: f64,

    /// Nodes this racer solved — the clock of its own cadences (dive retry, snapshots, memory).
    nodes: u64,
    /// The node count at which this racer next reads the process's memory.
    next_memory_check: u64,
    /// The best bound key among open nodes this racer took from the pool and could not store
    /// ([`Racer::absorb_batch`]); `+inf` when there are none. They are not searched, so the
    /// search stops, and the bound this racer reports keeps theirs.
    lost_key: f64,
    /// When this racer next checks the heuristics worker pool ([`Options::heuristic_pool`]).
    next_pool_check: Instant,
    /// Since when this racer's time is the tree's, for the heuristics' budget
    /// ([`Options::heuristic_budget_share`]), and whether it is away from the tree now.
    tree_mark: Instant,
    away: bool,
    /// When this racer may next give the pool an exchange batch, and the exchange's draw state
    /// ([`Options::exchange_interval_secs`]).
    next_exchange: Instant,
    exchange_rng: u64,
    /// What this racer's Local-MIP runs in the heuristics pool started from.
    local_runs: LocalRuns,
    /// Incumbents this racer installed: what a heuristic's call found.
    installs: u64,
    /// The search path's version the node in hand is solved on, the ages of its pool rows, and
    /// the version and ages its children get ([`Options::root_cut_path_age`]).
    path: Option<&'s PathVersion>,
    path_ages: Vec<u8>,
    path_child: Option<PathChild<'s>>,
    /// Points the sub-MIP offered that the shared incumbent took, installed or not: what decides
    /// whether a node job paid ([`Shared::node_job_done`]), where a point another racer beat
    /// while the job ran still counts.
    sub_mip_taken: u64,
    /// What this racer's donations under memory pressure and its takes from the pool's batches
    /// did ([`Options::spill`]).
    spill: SpillStats,
    /// The tree size, in bytes, this racer keeps under once memory has run short: set at the first
    /// reading at the spill threshold, lowered at each reading at the limit higher than the last;
    /// `0` before.
    spill_mark: u64,
    /// The share of the limit this racer's last reading at the limit read; `0.0` before one.
    spill_full_load: f64,
    /// The shared incumbent's key when this racer last read the gap: a racing search reads the
    /// gap again as soon as the incumbent moves, not only at the snapshot cadence.
    gap_read_at: f64,
    stats: RacerStats,
    root: RootStats,
    /// When the last periodic snapshot went to the pump, seconds into the solve.
    last_snapshot: f64,
    /// The version of the relaxation with the rows added after the root this racer solves on
    /// ([`crate::mip::live`]); `None` while no row has been added. Moved to the newest at each node.
    live: Option<&'s Version>,
    /// Points plugin components offered during their calls, with the component to credit when
    /// one becomes the incumbent; checked and offered once per node ([`Racer::drain_offers`]).
    offered: Vec<(Vec<f64>, Option<String>)>,
    /// The node a plugin separator's rows sent back to be solved again, and how many times in a
    /// row: a node is separated at most [`NODE_CUT_ROUNDS`] times.
    cut_again: Option<(NodeId, u32)>,
    /// Whether the node in hand was taken from the best of the frontier, or donated: not one the
    /// racer reached by plunging. Only such a node is separated by einheit's own separators.
    from_frontier: bool,
    /// How many nodes this racer has taken from the frontier.
    frontier_nodes: u64,
    /// This racer separates below the root at every multiple of this many frontier nodes:
    /// [`Options::node_cut_every`], and under [`Options::node_cut_backoff`] twice as many after
    /// each loop that adds no row, until a loop adds one.
    node_cut_gap: u64,
    /// Children stored below a tightening chain (test builds only).
    #[cfg(test)]
    chained_children: u64,
}

/// How long a lone racer whose frontier is empty sleeps between looks for a batch the pool is
/// reading back from disk. It has nothing else to work on.
const L1_WAIT: Duration = Duration::from_micros(200);

/// The fewest open nodes a racer keeps in memory when it spills: its best, which it works next.
/// A safety floor, not fitted.
const SPILL_KEEP: usize = 16;

/// The share of its mark a racer spills its tree down to, and the share of its tree its mark falls
/// to at a reading at the memory limit higher than its last: the gap is the hysteresis that keeps
/// it from spilling at every reading. Provisional, not fitted.
const SPILL_LOW_WATER: (u64, u64) = (3, 4);

/// The most open nodes one batch holds: a batch is taken back whole, so it must not refill
/// memory, and it is encoded as one bound-contiguous run. Provisional, not fitted.
const SPILL_SEGMENT: usize = 1 << 12;

/// The fewest open nodes a batch holds however small the racer's mark, so a file still carries
/// a batch worth opening. Provisional, not fitted.
const SPILL_SEGMENT_MIN: usize = 64;

/// Open nodes one batch holds when each stands for `per_open` bytes of the tree: as many as fit
/// in `room`, the gap between the racer's mark and its low water, within [`SPILL_SEGMENT_MIN`] and
/// [`SPILL_SEGMENT`]. A batch is taken back whole into a tree at its low water, so one that fits
/// in the gap does not lift the tree over its mark.
fn spill_segment_len(room: u64, per_open: u64) -> usize {
    usize::try_from(room / per_open.max(1))
        .unwrap_or(usize::MAX)
        .clamp(SPILL_SEGMENT_MIN, SPILL_SEGMENT)
}

/// `x` times the ratio `num / den`, without overflow.
fn mul_ratio(x: u64, (num, den): (u64, u64)) -> u64 {
    u64::try_from(u128::from(x) * u128::from(num) / u128::from(den)).unwrap_or(u64::MAX)
}

/// How many times in a row a node is separated by the plugin separators and solved again. A
/// bound on the work one node takes, provisional and not fitted: node separation runs only for a
/// plugin's separator.
const NODE_CUT_ROUNDS: u32 = 3;

/// How a candidate incumbent ended ([`Racer::offer_incumbent`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Offer {
    /// It passed every check and was offered to the shared incumbent, which kept it when
    /// `installed`.
    Taken { installed: bool },
    /// It could not be carried to the original model, or a lazy check rejected it without a row
    /// that cuts it off: it was never installed, and the node it came from has no proof.
    Unverifiable,
    /// A lazy check rejected it and added rows that cut it off: the node it came from is solved
    /// again over them.
    Cut,
}

impl Offer {
    /// Whether it became the shared incumbent: a point no better than the incumbent is taken and
    /// not installed, and a heuristic that found it found nothing.
    fn installed(self) -> bool {
        matches!(self, Offer::Taken { installed: true })
    }
}

/// What the lazy checks made of a candidate ([`Racer::lazy_check`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    /// Every check accepted it.
    Accept,
    /// Rows that cut it off joined the relaxation.
    Cut,
    /// It was rejected without a row that cuts it off, or a check failed.
    Reject,
}

/// Nodes between two checks of the clock for a periodic snapshot to the callbacks.
const SNAPSHOT_CHECK_NODES: u64 = 64;
/// Seconds between two periodic snapshots to the callbacks. A reporting cadence: it changes what
/// observers see and when a controller is asked, never the search path.
const SNAPSHOT_SECS: f64 = 0.1;

/// The heuristics queue's value of a node job: the weights of a logistic regression of "the job
/// finds a better point" on the job's features, as bias, promise, integrality, the arm's record,
/// an untried incumbent, `ln(1 + depth)` and `ln(1 + seconds)`. Fitted on node-job logs of the
/// synthetic tuning corpus (33 instances, 7801 jobs, 2026-11-18); held out by instance, the fit
/// ranks the jobs inside one solve at a mean AUC of 0.81 to 0.86.
const JOB_VALUE_WEIGHTS: [f64; 7] = [-4.762, 0.541, 3.318, 0.857, 0.766, -1.338, -0.332];

/// The share of the gap, from the racer's best open bound towards the incumbent, within which a
/// node's bound must lie for the node to be worth a node job ([`Options::heuristic_queue_post_promise`]):
/// the better half. Provisional, not fitted.
const PROMISE_SHARE: f64 = 0.5;

/// While no incumbent exists, re-dive every this-many tree nodes — the root dive is the main
/// weapon; this is the cheap periodic retry as the tree's LP points drift. Small enough to re-fire
/// within a short time limit even at slow-node rates, large enough to stay noise on fast-node
/// instances (a dive is ≤ #integer-columns LP solves, run only while the cutoff is +inf).
// While no incumbent exists, re-dive every this-many tree nodes — the root dive is the
// main weapon; this is the cheap periodic retry as the tree's LP points drift. Small enough to
// re-fire within the Sprint cap even at slow-node rates, large enough to stay noise on fast-node
// instances (a dive is ≤ #integer-columns LP solves, run only while the cutoff is +inf).
const DIVE_RETRY_NODES: u64 = 5_000;

impl<'s, 'a, Br: Brancher, R: Reporter> Racer<'s, 'a, Br, R> {
    fn new(
        lp: &'a Model,
        opts: &'a Options,
        shared: &'s Shared<'a>,
        me: usize,
        brancher: Br,
        rep: &'s mut R,
    ) -> Self {
        // Force the two v1 contract invariants regardless of what rode in on `opts.lp`:
        // dual simplex (reoptimize's entry requirement) and presolve OFF on every node LP (the LP
        // presolve is not MIP-sound — it substitutes away integer columns). A MIP-sound presolve
        // runs once, before the search
        // ([`Options::presolve`]).
        // The node LPs report nothing: the search reports through its own callbacks. Every LP the
        // racer solves stops once the search halts, and once the search this one runs inside
        // halts: the search returns only when its racers do, and a heuristic's LP can run long.
        let mut callbacks = crate::lp::Callbacks::new();
        callbacks.add_controller(Arc::new(SearchHalted(shared.halted_flag())));
        if let Some(flag) = shared.outer_halted_flag() {
            callbacks.add_controller(Arc::new(SearchHalted(flag)));
        }
        let lp_opts = LpOptions {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            callbacks,
            ..opts.lp.clone()
        };
        // On the handle, node LPs stay on the model as given: the route onto the LP dual (ADR
        // 0105 (a warm child on a tall model is raced onto the dual form)) was fitted on dives,
        // and the handle's first measurement isolates its persistent parts.
        let node_opts = LpOptions {
            reopt_dual_form: ReoptDualForm::Off,
            ..lp_opts.clone()
        };
        let handle = opts.node_handle.then(LpReopt::new);
        Racer {
            lp,
            opts,
            shared,
            me,
            rep,
            brancher,
            lp_opts,
            node_opts,
            handle,
            prop: None,
            conflict_path: (Vec::new(), Vec::new()),
            conflict_cuts: (Vec::new(), 0),
            cert: Certificate::new(),
            node_cert: None,
            analyzer: {
                let mut analyzer = Analyzer::new();
                analyzer.shorten = opts.conflict_shorten;
                analyzer
            },
            explainer: Explainer::new(),
            proofs_read: 0,
            fresh: Vec::new(),
            root_fixes: Vec::new(),
            cutoff_bounds: Arc::new(Vec::new()),
            cutoff_bounds_read: 0,
            cutoff_restart_read: 0,
            branched: Vec::new(),
            pending_restart: None,
            fixing_rate: submip::FixingRate::default(),
            closed_loop_ran: false,
            on_job: false,
            local: None,
            crossed: (0, 0),
            mutations: 0,
            root_sol: None,
            race_began: Instant::now(),
            tree_began: None,
            root_fix_key: f64::INFINITY,
            root_box: None,
            trail: Vec::new(),
            sb_handle: LpReopt::new(),
            root_cliques: None,
            dir: shared.dir(),
            rule: shared.prune_rule(lp),
            tree: Tree::new(),
            warm: Vec::new(),
            plunge: None,
            history: shared.history(lp.num_cols()),
            probe_ledger: shared.probe_ledger(),
            ledger_lp_iters: 0,
            cutoff_key: f64::INFINITY,
            seen_key: f64::INFINITY,
            cutoff_probed: f64::INFINITY,
            in_flight: f64::INFINITY,
            nodes: 0,
            next_memory_check: 0,
            lost_key: f64::INFINITY,
            next_pool_check: Instant::now(),
            tree_mark: Instant::now(),
            next_exchange: Instant::now(),
            local_runs: LocalRuns::default(),
            exchange_rng: 0x9e37_79b9_7f4a_7c15
                ^ (me as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9),
            // The root's work is not the tree's: the node loop starts the clock.
            away: true,
            installs: 0,
            path: None,
            path_ages: Vec::new(),
            path_child: None,
            sub_mip_taken: 0,
            spill: SpillStats::default(),
            spill_mark: 0,
            spill_full_load: 0.0,
            gap_read_at: f64::NAN,
            stats: RacerStats::default(),
            root: RootStats::default(),
            last_snapshot: 0.0,
            live: None,
            offered: Vec::new(),
            cut_again: None,
            from_frontier: false,
            frontier_nodes: 0,
            node_cut_gap: opts.node_cut_every,
            #[cfg(test)]
            chained_children: 0,
        }
    }

    /// The relaxation a node solves: the original model plus the frozen root cut pool once the
    /// lead has published it, else the original model, with the rows added after the root
    /// appended in the version this racer is on. The reference outlives the borrow of `self`, so
    /// a caller can hold it across mutations of the racer.
    #[inline]
    fn relax(&self) -> &'s Model {
        match self.live {
            Some(v) => &v.lp,
            None => self.base(),
        }
    }

    /// The root's relaxation, without the rows added after the root: what propagation and the
    /// rows' transposed view are built over. One atomic load.
    #[inline]
    fn base(&self) -> &'s Model {
        let shared: &'s Shared<'a> = self.shared;
        shared.relaxation().unwrap_or(self.lp)
    }

    /// The rows node propagation and the clauses it explains read: the root's relaxation with its
    /// cut pool, also when the pool left the relaxation the nodes solve ([`Options::root_cut_age`],
    /// [`Options::root_cut_path_age`]). Every pool row is valid for the whole search, so it
    /// tightens a box wherever the node's LP left it out. One atomic load in the common case.
    #[inline]
    fn prop_relax(&self) -> &'s Model {
        let shared: &'s Shared<'a> = self.shared;
        shared.root_relaxation(self.lp)
    }

    /// The searched model as the heuristics see it: with the orbitopes' triangle fixed when the
    /// search carries an orbitope ([`crate::mip::orbitope::reduced`]), the model itself otherwise.
    /// A point of it is a point of the searched model.
    #[inline]
    fn heur_model(&self) -> &'s Model {
        let shared: &'s Shared<'a> = self.shared;
        shared.reduced().unwrap_or(self.lp)
    }

    /// The relaxation as the heuristics see it: under an orbitope, the relaxation with the
    /// triangle fixed, once the root has published it; the relaxation itself otherwise. Both have
    /// the relaxation's rows, so a basis of one fits the other. With rows added after the root it
    /// is the live relaxation: a node's point then carries the triangle through the node's own
    /// bounds, and a root point does not.
    #[inline]
    fn heur_relax(&self) -> &'s Model {
        if self.live.is_some() {
            return self.relax();
        }
        let shared: &'s Shared<'a> = self.shared;
        shared.reduced_relaxation().unwrap_or_else(|| self.relax())
    }

    /// `model` with the orbitopes' triangle fixed, and its optimum from `from`'s basis: the model
    /// and the point the root's heuristics start from under an orbitope. `None` without an
    /// orbitope, or when the re-solve ends short of an optimum; the heuristics then keep the
    /// model and point they were given.
    fn reduce(&mut self, model: &Model, from: &LpSolution) -> Option<(Model, LpSolution)> {
        let reduced = orbitope::reduced(model, self.shared.orbitopes())?;
        let warm = WarmStart {
            basis: &from.var_status,
            bound_changes: &[],
        };
        self.node_opts.time_limit = self.remaining().map(|r| r.max(0.0));
        let sol = reoptimize(&reduced, &warm, &self.node_opts);
        self.stats.add_lp(&sol);
        (sol.status == LpStatus::Optimal).then_some((reduced, sol))
    }

    /// The chain the root reads its choice on ([`Self::read_chain`]): the offered chain, when
    /// symmetry handling offered generators both to the Schreier–Sims chain and to orbital
    /// fixing ([`ChainOffer`]) and the choice is still open. A chain without fixings cannot move
    /// the root LP's bound, so its generators go to orbital fixing here, without a read.
    fn chain_to_read(&self) -> Option<&'a ChainOffer> {
        let chain = self.shared.chain_offer()?;
        if chain.fixed.is_empty() {
            self.shared.keep_chain(false, 0.0);
            return None;
        }
        Some(chain)
    }

    /// The root's choice between `chain` and orbital fixing, read on the root LP: `root` is the
    /// solve of `model`, the model without the chain, within the symmetry budget
    /// ([`symmetry_budget`]), started at `root_started`.
    ///
    /// - `root` optimal: `model` with the chain is re-solved from its basis within the same
    ///   budget. A bound above the root's ([`chain_moves_the_root`]) keeps the chain; a bound
    ///   that did not move leaves the generators to orbital fixing.
    /// - A solve that ran out of the budget says nothing about the bound, and the chain is
    ///   kept: the model with it is solved as the root LP.
    /// - A root LP that ended for another reason (the search halted, racing probing restarts
    ///   it) reads no choice.
    ///
    /// A kept chain comes back as the model with it, `root` then being that model's root LP
    /// solve, and orbital fixing is off for the whole search. Everything before the choice
    /// (root propagation, probing beside the root) ran on the model without the chain, whose
    /// points are all the model's, so it holds under either handling.
    fn read_chain(
        &mut self,
        chain: &ChainOffer,
        model: &Model,
        root: &mut LpSolution,
        root_started: Instant,
    ) -> Option<Model> {
        let budget = symmetry_budget(self.opts);
        // A solve the budget ended, the search's own time limit not being what ended it.
        let ran_out = |me: &Self, sol: &LpSolution| {
            sol.status != LpStatus::Optimal
                && sol.stop_reason == StopReason::TimeLimit
                && !me.shared.halted()
                && me.remaining().is_none_or(|r| r > 0.0)
        };
        let with = chain.applied(model);
        let (kept, secs) = if root.status == LpStatus::Optimal {
            let started = Instant::now();
            // The cuts' logicals enter basic, as a cut round's do.
            let mut basis = root.var_status.clone();
            basis.resize(with.num_cols() + with.num_rows(), BasisStatus::Basic);
            let warm = WarmStart {
                basis: &basis,
                bound_changes: &[],
            };
            self.node_opts.time_limit =
                Some(self.remaining().map_or(budget, |r| r.max(0.0).min(budget)));
            let mut sol = reoptimize(&with, &warm, &self.node_opts);
            let kept = if sol.status == LpStatus::Optimal
                && chain_moves_the_root(self.dir, root.objective, sol.objective)
            {
                // The root LP is now the two solves: its iterations are both's, which is what
                // bounds a restriction of it ([`Self::root_iter_bound`]).
                sol.iters += root.iters;
                *root = sol;
                true
            } else if ran_out(self, &sol) {
                self.stats.add_lp(&sol);
                self.stats.add_lp(root);
                *root = self.solve_root_lp(&with, None);
                true
            } else {
                self.stats.add_lp(&sol);
                false
            };
            (kept, started.elapsed().as_secs_f64())
        } else if ran_out(self, root) {
            self.stats.add_lp(root);
            let secs = root_started.elapsed().as_secs_f64();
            *root = self.solve_root_lp(&with, None);
            (true, secs)
        } else {
            return None;
        };
        self.shared.keep_chain(kept, secs);
        kept.then_some(with)
    }

    /// Solve on `version` of the relaxation from here on. Each racer's persistent handles were
    /// built over the version it leaves, so they start over.
    fn use_version(&mut self, version: &'s Version) {
        self.live = Some(version);
        if let Some(handle) = &mut self.handle {
            handle.clear();
        }
        self.sb_handle.clear();
    }

    /// The shortest age a live row of this search can leave by, `None` when none can: the age of
    /// rows added below the root ([`Options::node_cut_age`]), and of the root's pool once it joined
    /// the tree as live rows ([`Options::root_cut_age`]).
    fn live_row_age(&self) -> Option<u64> {
        let root = if self.shared.root_rows() > 0 {
            self.opts.root_cut_age
        } else {
            0
        };
        [self.opts.node_cut_age, root]
            .into_iter()
            .filter(|&a| a > 0)
            .min()
    }

    /// The era of the relaxation this racer is on ([`crate::mip::live`]): what a basis it
    /// stores is packed with.
    fn era(&self) -> u32 {
        self.live.map_or(0, |v| v.era)
    }

    /// Choose the version of the relaxation the node in hand is solved on, and fit its stored
    /// basis in `self.warm`, packed under the era `stored`, to it. The node goes to the newest
    /// version; a basis stored before a removal of rows ([`Options::node_cut_age`]) is mapped
    /// onto it row by row. A basis with a removed row binding does not map: its node is solved
    /// on the last version of the basis's own era, which still has the row. The racer changes
    /// version, and its handles start over, only when the node's version is not the one it is
    /// on: a run of nodes of one older era is solved without a change.
    fn fit_warm(&mut self, stored: Option<u32>) {
        let shared: &'s Shared<'a> = self.shared;
        let newest = match self.live {
            Some(v) => v.newest(),
            None => match shared.live() {
                Some(v) => v,
                None => return,
            },
        };
        let mut version = newest;
        if let Some(era) = stored
            && era != newest.era
        {
            let fixed = newest.lp.num_cols() + self.base().num_rows();
            if shared
                .carry_basis(&mut self.warm, fixed, era, newest)
                .is_err()
                && let Some(old) = shared.last_live_of(era)
            {
                version = old;
                self.stats.node_cut_misfits += 1;
            }
        }
        if !self.live.is_some_and(|v| std::ptr::eq(v, version)) {
            self.use_version(version);
        }
        self.pad_warm();
    }

    /// Go to the search path's version a node is solved on ([`Options::root_cut_path_age`]):
    /// `stored`, the version a stored basis names with its pool rows' ages, or version 0 (the
    /// whole pool, the root's relaxation) for a node warm-started from the root's basis, its
    /// rows at age 0. The racer changes version, and its handles start over, only when the
    /// node's version is not the one it is on.
    fn enter_path(&mut self, stored: Option<(u32, Vec<u8>)>) {
        let shared: &'s Shared<'a> = self.shared;
        let Some(paths) = shared.path_rows() else {
            return;
        };
        let (version, ages) = match stored.and_then(|(id, ages)| Some((paths.get(id)?, ages))) {
            Some(found) => found,
            None => {
                let first = paths.get(0).expect("version 0 is made with the pool");
                (first, vec![0; first.ids.len()])
            }
        };
        if !self.live.is_some_and(|v| std::ptr::eq(v, &version.version)) {
            self.use_version(&version.version);
        }
        self.path = Some(version);
        self.path_ages = ages;
        self.path_child = None;
    }

    /// One node LP's step on its search path ([`Options::root_cut_path_age`]). Pool rows off the
    /// path that the node's point violates come back: the node is solved again on the version
    /// with them (version 0, the whole pool, when that version cannot be made), their logicals
    /// basic and their ages 0, and `true` is returned. Otherwise each
    /// row of the path ages by one where its logical is basic and returns to 0 where it binds,
    /// and the rows past the age leave the children's version once at least
    /// [`PATH_DROP_SHARE`] of the path's rows are past it (a dropped row is basic, so the
    /// children's basis stays a basis); `self.path_child` then says what the children get.
    fn path_step(
        &mut self,
        id: Option<NodeId>,
        depth: u32,
        sol: &LpSolution,
        own: &[(usize, f64, f64)],
        bound_key: f64,
    ) -> bool {
        self.path_child = None;
        let shared: &'s Shared<'a> = self.shared;
        let (Some(paths), Some(cur)) = (shared.path_rows(), self.path) else {
            return false;
        };
        let base = self.base();
        let fixed = base.num_cols() + base.num_rows();
        if sol.var_status.len() != fixed + cur.ids.len() || self.path_ages.len() != cur.ids.len() {
            return false;
        }
        let room = |held: u64| shared.path_room(held);
        if bound_key < self.cutoff_key && sol.x.len() == base.num_cols() {
            let tol = self.opts.feas_tol;
            let mut back: Vec<u32> = Vec::new();
            let mut on = cur.ids.iter().peekable();
            for (k, cut) in paths.cuts().iter().enumerate() {
                let k32 = k as u32;
                if on.peek() == Some(&&k32) {
                    on.next();
                    continue;
                }
                if cut.violation(&sol.x) > tol * cut.rhs.abs().max(1.0) {
                    back.push(k32);
                }
            }
            if !back.is_empty() {
                let mut ids: Vec<u32> = cur
                    .ids
                    .iter()
                    .copied()
                    .chain(back.iter().copied())
                    .collect();
                ids.sort_unstable();
                // With no room for the version, the node goes to version 0, which holds the
                // whole pool: a violated row is never left out of the node's LP.
                if let Some(next) = paths.get_or_make(base, &ids, room).or_else(|| paths.get(0)) {
                    let mut statuses = sol.var_status[..fixed].to_vec();
                    let mut ages = Vec::with_capacity(next.ids.len());
                    let mut k = 0;
                    for &row in next.ids.iter() {
                        if k < cur.ids.len() && cur.ids[k] == row {
                            statuses.push(sol.var_status[fixed + k]);
                            ages.push(self.path_ages[k]);
                            k += 1;
                        } else {
                            statuses.push(BasisStatus::Basic);
                            ages.push(0);
                        }
                    }
                    self.stats.path_rows_returned += back.len() as u64;
                    self.stats.path_full_returns += u64::from(next.ids.len() > ids.len());
                    let basis = PackedBasis::pack_on_path(&statuses, next.id, ages.into());
                    self.solve_again_with(id, depth, own, bound_key, basis);
                    return true;
                }
            }
        }
        let age = self.opts.root_cut_path_age;
        let ages: Vec<u8> = (0..cur.ids.len())
            .map(|k| {
                if sol.var_status[fixed + k] == BasisStatus::Basic {
                    self.path_ages[k].saturating_add(1)
                } else {
                    0
                }
            })
            .collect();
        let past = ages.iter().filter(|&&a| u32::from(a) > age).count();
        let least = ((PATH_DROP_SHARE * ages.len() as f64).ceil() as usize).max(1);
        let all = || (0..ages.len()).collect::<Vec<usize>>();
        let (version, keep) = if past >= least {
            let keep: Vec<usize> = (0..ages.len())
                .filter(|&k| u32::from(ages[k]) <= age)
                .collect();
            let ids: Vec<u32> = keep.iter().map(|&k| cur.ids[k]).collect();
            match paths.get_or_make(base, &ids, room) {
                Some(v) => {
                    self.stats.path_rows_dropped += past as u64;
                    (v, keep)
                }
                None => (cur, all()),
            }
        } else {
            (cur, all())
        };
        let ages = keep.iter().map(|&k| ages[k]).collect();
        self.path_child = Some(PathChild {
            version,
            keep,
            ages,
        });
        false
    }

    /// Pack `statuses`, a basis of the relaxation this racer is on, for a child of the node in
    /// hand: on a search path ([`Options::root_cut_path_age`]) over the children's version, with
    /// the rows it keeps and their ages; otherwise over this racer's era.
    fn pack_basis(&self, statuses: &[BasisStatus]) -> PackedBasis {
        if let Some(cur) = self.path {
            let base = self.base();
            let fixed = base.num_cols() + base.num_rows();
            if statuses.len() == fixed + cur.ids.len() {
                let (version, keep, ages) = match &self.path_child {
                    Some(child) => (child.version, child.keep.clone(), child.ages.clone()),
                    None => (
                        cur,
                        (0..cur.ids.len()).collect(),
                        self.path_ages.clone().into_boxed_slice(),
                    ),
                };
                let mut kept = Vec::with_capacity(fixed + keep.len());
                kept.extend_from_slice(&statuses[..fixed]);
                kept.extend(keep.iter().map(|&k| statuses[fixed + k]));
                return PackedBasis::pack_on_path(&kept, version.id, ages);
            }
        }
        PackedBasis::pack_in(statuses, self.era())
    }

    /// Extend the warm start in `self.warm` to the relaxation this racer is on: a basis stored
    /// over an older version gets the newer rows' logicals basic, which keeps it dual feasible.
    fn pad_warm(&mut self) {
        let relax = self.relax();
        let want = relax.num_cols() + relax.num_rows();
        if self.warm.len() < want {
            self.warm.resize(want, BasisStatus::Basic);
        }
    }

    fn key(&self, v: f64) -> f64 {
        self.dir * v
    }

    fn elapsed(&self) -> f64 {
        self.shared.elapsed()
    }

    /// Seconds left in the global budget; `None` = no limit. `Some(<=0)` = expired.
    fn remaining(&self) -> Option<f64> {
        self.shared.remaining()
    }

    /// Count one solved node, here and in the shared total.
    fn count_node(&mut self) {
        self.nodes += 1;
        self.shared.add_nodes(1);
    }

    fn outcome(&self, status: Status, dual_key: f64) -> Outcome {
        Outcome {
            status,
            dual_key,
            stats: RacerStats {
                sb_budget_skips: self.brancher.budget_skips(),
                tree_peak: self.stats.tree_peak.max(self.tree.memory()),
                spill: self.spill,
                conflict: self.conflict_report(),
                ..self.stats
            },
            root: self.root,
            frontier: self.tree.open_len(),
            lp_point: None,
            stopped_by: None,
            raced: false,
            open_key: f64::INFINITY,
            restart: None,
            #[cfg(test)]
            bases_held: self.tree.bases_held(),
            #[cfg(test)]
            unreachable_live: self.tree.unreachable_live(self.plunge),
            #[cfg(test)]
            chained_children: self.chained_children,
        }
    }

    fn lead(&self) -> bool {
        self.me == 0
    }

    fn run(mut self) -> Outcome {
        if !self.lead() {
            // A helper starts with nothing and waits for the lead's donations.
            let stop = self.main_loop();
            return self.end_race(stop);
        }
        // A model with no integer columns IS its relaxation — solve once, report as-is. Not with
        // a lazy check, whose constraints the relaxation leaves out.
        if !self.lp.has_integer_vars() && self.opts.lazy.is_empty() {
            return self.solve_as_pure_lp();
        }

        // Root: a cold solve seeds the first basis.
        // Until it concludes, the root is the node in flight and its bound is unknown: a stop now
        // proves nothing.
        self.in_flight = f64::NEG_INFINITY;
        if R::ACTIVE {
            let restarted = self.shared.restarted();
            self.rep
                .on_phase(&Phase::Root { restarted }, self.elapsed());
        }
        // Root propagation tightens the model's own bounds before the root LP: the root LP, the
        // cut loop and the tree all solve the tightened model, which holds every
        // integer-feasible point of the original.
        let tightened = if self.propagates() {
            match self.propagate_root() {
                Ok(t) => t,
                Err(Infeasible) => return self.outcome(Status::Infeasible, f64::INFINITY),
            }
        } else {
            None
        };
        let root_model: &Model = tightened.as_ref().unwrap_or(self.lp);
        // Clique strengthening rewrites the root model's set-packing rows by the clique table
        // ([`Options::clique_strengthening`]); every integer-feasible point of the original stays.
        // The table takes the conflicts probing has published by now (all of them when probing
        // ran before the search).
        let strengthened = self
            .opts
            .clique_strengthening
            .then(|| {
                let table = crate::mip::clique::CliqueTable::with_conflicts(
                    root_model,
                    true,
                    self.shared.conflicts(),
                );
                crate::mip::clique::strengthen(root_model, &table)
            })
            .flatten()
            .map(|(model, done)| {
                self.root.clique = done;
                model
            });
        let root_model: &Model = strengthened.as_ref().unwrap_or(root_model);
        // A search run inside another stops before its root LP once that search halted.
        if self.shared.stop_requested() {
            return self.end_race(Stop::Stopped);
        }
        let root_started = Instant::now();
        // The chain-or-orbital choice is read on this root LP: a kept chain is part of the
        // relaxation from here on, so the walks, the cut loop and every node solve the model
        // with its cuts and fixings.
        let offer = self.chain_to_read();
        let mut root = self.solve_root_lp(root_model, offer.map(|_| symmetry_budget(self.opts)));
        // Under `moved` a rewrite that leaves the root LP's bound where the original model has it
        // is dropped ([`Options::clique_strengthening_moved`]): the original's root LP, from the
        // rewritten one's basis, is the search's root.
        let reverted = self.opts.clique_strengthening_moved
            && strengthened.is_some()
            && root.status == LpStatus::Optimal
            && {
                let original = tightened.as_ref().unwrap_or(self.lp);
                let mut o = self.lp_opts.clone();
                o.time_limit = self.remaining().map(|r| r.max(0.0)).or(o.time_limit);
                let plain = crate::lp::reoptimize(
                    original,
                    &crate::lp::WarmStart {
                        basis: &root.var_status,
                        bound_changes: &[],
                    },
                    &o,
                );
                self.stats.add_lp(&plain);
                let unmoved = plain.status == LpStatus::Optimal
                    && self.key(root.objective) - self.key(plain.objective)
                        <= CLIQUE_MOVED_TOL * self.key(plain.objective).abs().max(1.0);
                if unmoved {
                    root = plain;
                }
                unmoved
            };
        if reverted {
            self.root.clique_reverted = true;
        }
        let root_model: &Model = if reverted {
            tightened.as_ref().unwrap_or(self.lp)
        } else {
            root_model
        };
        let chained =
            offer.and_then(|chain| self.read_chain(chain, root_model, &mut root, root_started));
        let root_model: &Model = chained.as_ref().unwrap_or(root_model);
        // The search halted while the root LP ran (a heuristic's point at the objective's floor):
        // the halt's reason stands.
        if root.status != LpStatus::Optimal && self.shared.halted() {
            self.stats.add_lp(&root);
            // A search proved while its root LP ran still reports its root: the observers get the
            // root event, with the bound the proof closed at (the incumbent's), and the hook order
            // stays root, then the end. A halt for any other reason (a limit, a stop) proves no
            // bound, and the search reports no root.
            if R::ACTIVE && matches!(self.shared.halt_reason(), Some(Halt::Proven)) {
                // The root is still in flight with no bound of its own; the proof's bound is the
                // incumbent, and the gap is closed.
                let mut e = self.event();
                e.dual_bound = e.incumbent;
                e.gap = e.incumbent.map(|_| 0.0);
                self.rep.on_root(&e);
            }
            return self.end_race(Stop::Halted);
        }
        // The root LP stopped because racing probing has a result that restarts the search: take
        // it now ([`Options::root_lp_yields`]). Should the checkpoint not restart after all, the
        // root LP is solved again without the stop.
        if root.status != LpStatus::Optimal
            && root.stopped_by.as_deref() == Some(ProbeRestarts::NAME)
        {
            if let Some(r) = self.probe_checkpoint() {
                self.stats.add_lp(&root);
                return self.restart_outcome(r);
            }
            root = self.solve_lp(root_model);
        }
        let root_lp_secs = root_started.elapsed().as_secs_f64();
        self.root.lp_secs = root_lp_secs;
        self.root.lp_iters = root.iters;
        self.root.ipm = root
            .ipm
            .as_ref()
            .map(crate::mip::RootIpm::of)
            .unwrap_or_default();
        self.count_node();
        self.stats.add_lp(&root);
        let stop = match root.status {
            LpStatus::Optimal => {
                // The root stays in flight until it is processed, now at its LP bound: an
                // incumbent installed or reported before then must not stand in for the bound.
                self.in_flight = self.key(root.objective);
                if R::ACTIVE && self.rep.progress_due(self.elapsed()) {
                    let e = root_event(self.shared, self.dir, root.objective, self.elapsed());
                    self.rep.on_workers(self.shared.workers());
                    self.rep.on_queue(self.shared.queue_status());
                    self.rep.on_progress(&e);
                }
                assert_eq!(
                    root.var_status.len(),
                    root_model.num_cols() + root_model.num_rows(),
                    "root solve returned no complete basis statement — cannot warm-start children"
                );
                self.root.lp_bound = root.objective;
                self.root.cut_bound = root.objective;
                if R::ACTIVE {
                    let phase = Phase::RootLp {
                        bound: root.objective,
                        secs: root_lp_secs,
                    };
                    self.rep.on_phase(&phase, self.elapsed());
                }
                if let Some(r) = self.probe_checkpoint() {
                    return self.restart_outcome(r);
                }
                // An incumbent found beside the root LP (Local-MIP, feasibility jump) may already
                // sit within the gap limit of its bound: the search stops there, as the tree's
                // loop would at its first node.
                if self.root_within_gap(root.objective) {
                    return self.end_race(Stop::Gap);
                }
                // With [`Options::fix_propagate_before_cuts`], fix-and-propagate walks from the root LP's
                // own point and basis, before the cut loop: the loop can spend the time the walks
                // need, the cut point can send both walks into contradictions that the root LP's
                // point does not, and the root is branched with the point in place. An integral
                // point without indicators is left to the root's processing, which makes it the
                // incumbent. The walks' point waits for the root event (the hook order is root,
                // then incumbents).
                let walked = if self.opts.fix_propagate_before_cuts
                    && (self.shared.sides().is_some()
                        || fractional(root_model, &root.x, self.opts.int_tol))
                {
                    match self.reduce(root_model, &root) {
                        Some((model, point)) => self.walk_root(&model, &point.var_status, &point.x),
                        None => self.walk_root(root_model, &root.var_status, &root.x),
                    }
                } else {
                    None
                };
                // A point that prunes the root ends the search there, so no cut can matter.
                let proved = walked.as_ref().is_some_and(|w| self.prunes_root(w, &root));
                let (root, cut_relax) = if self.opts.root_cuts && !proved {
                    let out = self.root_cut_loop(root_model, root, root_lp_secs, false, false);
                    if R::ACTIVE {
                        let phase = Phase::RootCuts {
                            bound: out.0.objective,
                            rounds: self.root.cut_rounds,
                        };
                        self.rep.on_phase(&phase, self.elapsed());
                    }
                    out
                } else {
                    (root, None)
                };
                // The closed-root loop ([`Options::closed_root_loop`]): a shipped loop that left
                // the bound where the root LP had it runs again with clique and zero-half cuts and
                // the binding freeze, and its relaxation replaces the shipped one when it moved
                // the bound.
                // A search with every shipped separator off asked for no cuts; it gets none here.
                let separates =
                    self.opts.cmir_cuts || self.opts.gmi_cuts || self.opts.aggregation_cuts;
                // Under the capped trigger a shipped loop that moved the bound and stalled is
                // asked for a backlog ([`closed_loop_probes`]): the closed loop runs, and is kept
                // only when its first round took the full cap and the loop moved the bound.
                // A loop that is dropped leaves the root as the shipped loop had it.
                let probes = closed_loop_probes(
                    self.opts.closed_root_trigger,
                    self.root.first_round_unmoved,
                    self.root.cut_stop,
                );
                let closed_runs = self.opts.closed_root_loop
                    && self.opts.root_cuts
                    && separates
                    && !proved
                    && (self.root_loop_stalled() || probes);
                // The tree starts while the closed-root loop runs ([`Options::root_tree_early`]):
                // the root's point after the shipped loop is branched now over the shipped loop's
                // relaxation and the whole tree is handed to the other racers; the closed loop's
                // rows join the running search as live rows when it ends
                // ([`root_tree_early_applies`]).
                let shipped_relax: &Model = cut_relax.as_ref().unwrap_or(root_model);
                let early = closed_runs
                    && root_tree_early_applies(
                        self.opts,
                        self.shared.racers(),
                        walked.is_some(),
                        self.shared.sides().is_some(),
                        fractional(shipped_relax, &root.x, self.opts.int_tol),
                    );
                if early {
                    if !std::ptr::eq(shipped_relax, self.lp) {
                        self.shared.set_relaxation(shipped_relax.clone());
                    }
                    self.shared
                        .publish_root(&root.var_status, self.stats.lp_iters - self.stats.sb_iters);
                    if self.opts.reduced_cost_fixing {
                        self.certify_root(&root);
                    }
                    if R::ACTIVE {
                        let e = self.event();
                        self.rep.on_root(&e);
                    }
                    if let Some(stop) = self.process_solved(None, 0, &[], &root, &[]) {
                        self.in_flight = f64::INFINITY;
                        return match stop {
                            Stop::Restart => match self.pending_restart.take() {
                                Some((model, fixed, prepared)) => Outcome {
                                    restart: Some((model, fixed, prepared)),
                                    ..self.outcome(Status::Unknown, f64::NAN)
                                },
                                None => self.end_race(stop),
                            },
                            _ => self.end_race(stop),
                        };
                    }
                    self.in_flight = f64::INFINITY;
                    self.root.tree_early = true;
                    self.hand_over_tree();
                    if R::ACTIVE {
                        let phase = Phase::Tree {
                            racers: self.shared.racers(),
                            early: true,
                        };
                        self.rep.on_phase(&phase, self.elapsed());
                    }
                }
                // The root's point over the relaxation the racers search: the closed loop's rows
                // reach them as live rows, so after it the lead's point is read over the newest
                // relaxation ([`Racer::root_over_newest`]).
                let uncut = early.then(|| root.clone());
                let early_base_rows = shipped_relax.num_rows();
                let (root, cut_relax) = if closed_runs {
                    let base = cut_relax.clone().unwrap_or_else(|| root_model.clone());
                    let lo = root.objective;
                    // Whether the shipped loop had moved the bound, read before the closed loop
                    // overwrites the root's statistics.
                    let after_move = !self.root.first_round_unmoved;
                    let shipped = probes.then(|| (self.root, self.root_cliques.take()));
                    if R::ACTIVE && !early {
                        self.rep.on_phase(&Phase::ClosedLoopStarts, self.elapsed());
                    }
                    let (closed, relax) =
                        self.root_cut_loop(&base, root.clone(), root_lp_secs, true, probes);
                    if R::ACTIVE && !early {
                        let phase = Phase::ClosedLoop {
                            bound: closed.objective,
                            rows: None,
                        };
                        self.rep.on_phase(&phase, self.elapsed());
                    }
                    let moved = (closed.objective - lo).abs() > 1e-6 * lo.abs().max(1.0);
                    let backlog = !probes || self.root.capped_rounds > 0;
                    let pruning = !self.opts.closed_root_needs_incumbent || self.has_incumbent();
                    match relax.filter(|_| moved && backlog && pruning) {
                        Some(relax) => {
                            self.closed_loop_ran = true;
                            self.root.closed_loop = true;
                            self.shared.set_closed_shape(after_move);
                            (closed, Some(relax))
                        }
                        None => {
                            if let Some(kept) = shipped {
                                (self.root, self.root_cliques) = kept;
                            }
                            (root, cut_relax)
                        }
                    }
                } else {
                    (root, cut_relax)
                };
                // The cut loops raised the root's bound. A root the tree started from early is
                // processed already: its rows join the running search, the lead takes the newest
                // relaxation, and the root's point over it (the uncut basis with every row added
                // since basic) is what the root's heuristics and the restart decision read.
                let root = match uncut {
                    Some(uncut) => {
                        if let Some(relax) = &cut_relax {
                            let cuts = cut_rows(relax, early_base_rows);
                            if !cuts.is_empty() {
                                self.shared.add_live_rows(self.base(), &cuts, 0);
                                self.root.rows_live = cuts.len() as u64;
                            }
                        }
                        if R::ACTIVE {
                            let phase = Phase::ClosedLoop {
                                bound: root.objective,
                                rows: Some(self.root.rows_live),
                            };
                            self.rep.on_phase(&phase, self.elapsed());
                        }
                        let root = self.root_over_newest(uncut);
                        // A closed loop that lifted the root's bound to the cutoff proves the
                        // incumbent, whatever the open nodes' older bounds say.
                        self.sync_cutoff();
                        if root.status == LpStatus::Optimal
                            && self.key(root.objective) >= self.cutoff_key
                        {
                            self.shared.halt(Halt::Proven);
                        }
                        root
                    }
                    None => root,
                };
                let processed = if early {
                    None
                } else {
                    self.in_flight = self.key(root.objective);
                    // With the root's pool to leave by age, the relaxation without it: the model
                    // the root's cut loop started from.
                    let leaving = ((self.opts.root_cut_age > 0 || path_rows_on(self.opts))
                        && cut_relax.is_some())
                    .then(|| root_model.clone());
                    if let Some(relax) = cut_relax.or(chained).or(strengthened).or(tightened) {
                        debug_assert_eq!(
                            root.var_status.len(),
                            relax.num_cols() + relax.num_rows()
                        );
                        match leaving.filter(|base| {
                            root_pool_leaves(self.opts, base.num_rows(), relax.num_rows())
                        }) {
                            Some(base) if path_rows_on(self.opts) => {
                                // The root's pool leaves and returns per search path
                                // ([`Options::root_cut_path_age`]): version 0 is `relax` row for row,
                                // and the lead goes to it, so the root's point is processed over the
                                // relaxation it was solved on.
                                let cuts = cut_rows(&relax, base.num_rows());
                                let pool = cuts.len();
                                self.shared.hand_root_pool_to_paths(base, cuts);
                                self.enter_path(None);
                                self.root.rows_live = pool as u64;
                            }
                            Some(base) => {
                                // The root's pool joins the tree as live rows that leave by age
                                // ([`Options::root_cut_age`]): the first version is `relax` row for
                                // row, and the lead goes to it, so the root's point is processed over
                                // the relaxation it was solved on.
                                let cuts = cut_rows(&relax, base.num_rows());
                                self.shared.hand_root_pool_to_tree(
                                    base,
                                    &cuts,
                                    self.opts.root_cut_age,
                                );
                                if let Some(first) = self.shared.live() {
                                    self.use_version(first);
                                }
                                self.root.rows_live = cuts.len() as u64;
                            }
                            None => self.shared.set_relaxation(relax),
                        }
                    }
                    self.shared
                        .publish_root(&root.var_status, self.stats.lp_iters - self.stats.sb_iters);
                    if self.opts.reduced_cost_fixing {
                        self.certify_root(&root);
                    }
                    // The root event goes out before the root's point is processed: an integral root
                    // becomes the incumbent inside `process_solved`, and the hook order is root, then
                    // incumbents, then the end.
                    if R::ACTIVE {
                        let e = self.event();
                        self.rep.on_root(&e);
                    }
                    if let Some(pump) = &self.shared.pump {
                        pump.root(self.event());
                    }
                    if let Some(point) = walked {
                        self.offer_walk(point);
                    }
                    let processed = self.process_solved(None, 0, &[], &root, &[]);
                    // Processed: the root is closed or its children are stored.
                    self.in_flight = f64::INFINITY;
                    processed
                };
                match processed {
                    Some(stop) => stop,
                    None => {
                        // With a fractional root and NO incumbent the cutoff is
                        // +inf and nothing can prune — the root heuristics fire here, before the
                        // tree walk, each behind its own flag: the feasibility pump first (the
                        // measured converter on binkar-class instances), then one bounded
                        // rounding dive if there is STILL no incumbent. Every candidate goes
                        // through the same original-model verification and only tightens the
                        // cutoff.
                        // A lone racer defers the root heuristics to itself, as a queue defers
                        // them to the worker.
                        let local = self.local_heuristics_on();
                        let worker = self.queues_heuristics() || local;
                        // Under an orbitope the root heuristics, here and on the queue, start
                        // from the optimum of the relaxation with the triangle fixed.
                        let reduced = self.reduce(self.relax(), &root).map(|(model, point)| {
                            self.shared.set_reduced_relaxation(model);
                            point
                        });
                        let from = reduced.as_ref().unwrap_or(&root);
                        // The other racers search the root's children while the lead runs the
                        // root's heuristics and the closed-root phase ([`Options::
                        // root_heuristics_beside_tree`]); the early tree handed them over already.
                        let beside = !early
                            && self.opts.root_heuristics_beside_tree
                            && self.shared.racers() > 1;
                        if beside {
                            self.root.heuristics_beside = true;
                            self.hand_over_tree();
                            if R::ACTIVE {
                                let phase = Phase::Tree {
                                    racers: self.shared.racers(),
                                    early: false,
                                };
                                self.rep.on_phase(&phase, self.elapsed());
                            }
                        }
                        self.root_heuristics(&from.var_status, &from.x, worker);
                        if self.opts.closed_root
                            && self.lead()
                            && self.wants_first_point()
                            && (self.closed_loop_ran || self.root_loop_stalled())
                        {
                            self.closed_root_phase(&root);
                        }
                        if worker {
                            // The deferred heuristics run from the root's point on the queue's
                            // time, and the tree starts at once.
                            let job = HeurJob {
                                depth: 0,
                                basis: from.var_status.clone(),
                                x: from.x.clone(),
                                root: true,
                                root_lp_iters: self.root_iter_bound(),
                                plugin: None,
                                bounds: Vec::new(),
                                features: JobFeatures::default(),
                            };
                            if local {
                                self.local = Some(LocalHeur::new(self.opts, Some(job)));
                            } else {
                                self.shared.post_root(job);
                            }
                            if self.opts.restart {
                                self.root_sol = Some((root.row_duals.clone(), root.x.clone()));
                            }
                        }
                        self.pull_level2();
                        let decided = self.restart_decision(&root.row_duals, &root.x);
                        // The root ends here: a restart decided later discards a tree.
                        let now = Instant::now();
                        self.tree_began = Some(now);
                        self.shared
                            .set_root_time(now.duration_since(self.race_began));
                        match decided
                            .or_else(|| self.probe_checkpoint())
                            .or_else(|| self.cutoff_probe())
                        {
                            Some(r) => return self.restart_outcome(r),
                            None => {
                                if R::ACTIVE && !early && !beside {
                                    let phase = Phase::Tree {
                                        racers: self.shared.racers(),
                                        early: false,
                                    };
                                    self.rep.on_phase(&phase, self.elapsed());
                                }
                                self.main_loop()
                            }
                        }
                    }
                }
            }
            LpStatus::Infeasible => return self.outcome(Status::Infeasible, f64::INFINITY),
            LpStatus::Unbounded => return self.resolve_unbounded_root(),
            LpStatus::IterationLimit => Stop::from_inconclusive(self.remaining()),
        };
        if let (Stop::Restart, Some((model, fixed, prepared))) =
            (&stop, self.pending_restart.take())
        {
            return Outcome {
                restart: Some((model, fixed, prepared)),
                ..self.outcome(Status::Unknown, f64::NAN)
            };
        }
        self.end_race(stop)
    }

    /// The root's point over the newest relaxation, after the tree started from the root early
    /// ([`Options::root_tree_early`]): the lead takes the newest version of the running search's
    /// relaxation and solves it from `uncut`'s basis, every row added since the root basic. An LP
    /// that does not end optimal leaves `uncut`, over the relaxation without the rows.
    fn root_over_newest(&mut self, uncut: LpSolution) -> LpSolution {
        let Some(version) = self.shared.live() else {
            return uncut;
        };
        self.use_version(version);
        let relax = self.relax();
        let mut basis = uncut.var_status.clone();
        basis.resize(relax.num_cols() + relax.num_rows(), BasisStatus::Basic);
        let mut o = self.lp_opts.clone();
        o.time_limit = self.remaining().map(|r| r.max(0.0)).or(o.time_limit);
        let sol = crate::lp::reoptimize(
            relax,
            &crate::lp::WarmStart {
                basis: &basis,
                bound_changes: &[],
            },
            &o,
        );
        self.stats.add_lp(&sol);
        if sol.status == LpStatus::Optimal {
            sol
        } else {
            uncut
        }
    }

    /// The outcome of a restart decision: the search ends to restart on the model, or ends
    /// proven when nothing better than the incumbent is left.
    fn restart_outcome(&mut self, r: Restart) -> Outcome {
        match r {
            Restart::On(model, fixed, prepared) => Outcome {
                restart: Some((*model, fixed, prepared)),
                ..self.outcome(Status::Unknown, f64::NAN)
            },
            Restart::NothingBetter => self.end_race(Stop::Proven),
        }
    }

    /// Threads beside this one that a root cut loop's own families may separate on
    /// ([`Options::root_cut_parallel`]): the threads waiting for work as the loop starts, which
    /// at a root are the racers the tree has not reached yet. `0` with the setting off.
    fn separation_threads(&self) -> usize {
        if self.opts.root_cut_parallel {
            self.shared.workers().idle
        } else {
            0
        }
    }

    /// Whether the heuristics queue runs ([`Options::heuristic_queue`]): a worker beside the racers.
    fn queues_heuristics(&self) -> bool {
        self.shared.heuristic_queue()
    }

    /// Work the heuristics queue until the search halts: the worker's whole life. It is a racer
    /// in name only: it holds no tree, publishes no bound and takes no donated node.
    fn serve_heuristics(mut self) -> Outcome {
        #[cfg(feature = "stats")]
        let began = Instant::now();
        self.work_the_queue();
        #[cfg(feature = "stats")]
        {
            self.stats.heur_secs += began.elapsed().as_secs_f64();
        }
        self.outcome(Status::Unknown, f64::NAN)
    }

    /// The dedicated worker's life: the start heuristics, then the queue's points until the
    /// search halts.
    fn work_the_queue(&mut self) {
        let mut local = LocalRuns::default();
        if self.opts.local_mip {
            // From every column's bound nearest zero, before feasibility jump: where it finds a
            // point, the jump has nothing left to look for.
            self.local_mip(&mut local);
        }
        if self.opts.feasibility_jump {
            self.feasibility_jump(true);
        }
        if self.opts.tempering && tempering::applies(self.lp) {
            self.tempering();
        }
        if !self.opts.local_mip {
            while let Some(job) = self.shared.wait_job() {
                self.run_job(&job);
            }
            return;
        }
        loop {
            // Each new incumbent gets one search before the next queued point: the tree posts
            // points faster than the worker takes them, so waiting for an empty queue would
            // starve it.
            self.local_mip(&mut local);
            match self.shared.poll_job() {
                Polled::Halted => break,
                Polled::Job(job) => self.run_job(&job),
                Polled::Idle => {}
            }
        }
    }

    /// Local-MIP in the heuristics pool, with this racer's own record of what it searched from.
    fn pool_local_mip(&mut self) {
        let mut runs = std::mem::take(&mut self.local_runs);
        self.local_mip(&mut runs);
        self.local_runs = runs;
    }

    /// Local-MIP ([`Options::local_mip`]) on the worker: once from every column's bound nearest
    /// zero while there is no incumbent, and once per incumbent another component found, before
    /// the worker's next queued point (`runs` holds the incumbent key it last started from). It
    /// stops at its work budget, when the search halts, or when another component finds a point
    /// better than its own, and the worker's next turn starts again from that one. The search
    /// from the bounds nearest zero may go [`Options::local_mip_first_stall_passes`] without
    /// improving; a search from an incumbent that finds nothing halves the next one's stall, down
    /// to a sixteenth, and one that finds a point restores it. The points it hands over are
    /// polished, verified and offered like any heuristic's; a polished point is still the
    /// search's own, and does not end it ([`other_point_ends_search`]).
    fn local_mip(&mut self, runs: &mut LocalRuns) {
        let shared = self.shared;
        let key = shared.incumbent_key();
        if key == runs.searched {
            return;
        }
        let searched_model = self.lp;
        // From an incumbent the search runs on the searched model, where the incumbent is a
        // point; with none, on the model as the heuristics see it.
        let (lp, start): (&Model, Vec<f64>) = match self.incumbent_point() {
            Some((point, _)) => (searched_model, point.to_vec()),
            None if key.is_finite() => return,
            None => {
                let model = self.heur_model();
                let start = (0..model.num_cols())
                    .map(|j| 0.0f64.max(model.col_lower[j]).min(model.col_upper[j]))
                    .collect();
                (model, start)
            }
        };
        // A search from an incumbent is an arm of the heuristics' budget ([`Options::heuristic_budget_share`]);
        // the first, before any incumbent, always runs.
        if key.is_finite() && !shared.ledger().allows(schedule::LOCAL_MIP) {
            return;
        }
        runs.searched = key;
        let stall = if key.is_finite() {
            local_mip::STALL_PASSES / f64::from(1u32 << runs.fruitless.min(4))
        } else {
            self.opts.local_mip_first_stall_passes
        };
        // The search from the bounds nearest zero may be given its own work budget, in all and
        // before its first point ([`Options::local_mip_first_search_passes`]).
        let budget = match self.opts.local_mip_first_search_passes {
            Some(p) if !key.is_finite() => local_mip::Budget {
                passes: p,
                first_passes: p,
                ..local_mip::Budget::default()
            },
            _ => local_mip::Budget::default(),
        };
        let seed = local_mip::SEED ^ self.stats.local_mip_runs;
        let rows = RowView::new(lp);
        let rule = self.rule;
        let (feas_tol, int_tol, min_step) =
            (self.opts.feas_tol, self.opts.int_tol, self.opts.mip_gap);
        let mut installed = 0u64;
        // The key of the last incumbent the search installed: its own point after polishing.
        let own = std::cell::Cell::new(f64::INFINITY);
        let began = Instant::now();
        let out = local_mip::local_mip(
            lp,
            &rows,
            &rule,
            &start,
            feas_tol,
            min_step,
            seed,
            local_mip::Budget {
                stall_passes: stall,
                feasible_first: self.opts.local_mip_feasible_first,
                escape_last: self.opts.local_mip_escape_last,
                walk: self.opts.local_mip_walk,
                ..budget
            },
            &mut |x| {
                if let Some(x) = self.polished(x)
                    && let Some(inc) = incumbent::verify(searched_model, &x, int_tol, feas_tol)
                    && let Offer::Taken { installed: true } =
                        self.offer_incumbent(inc, Found::LocalMip)
                {
                    installed += 1;
                    own.set(shared.incumbent_key());
                }
            },
            &|best| {
                shared.halted()
                    || other_point_ends_search(
                        shared.incumbent_key(),
                        best,
                        own.get(),
                        shared.job_waiting(),
                    )
            },
        );
        if key.is_finite() {
            runs.fruitless = if installed > 0 { 0 } else { runs.fruitless + 1 };
        }
        if installed > 0 && out.stop != fj::FjStop::Stopped {
            // The incumbent is the search's own last point: no second search from it.
            runs.searched = shared.incumbent_key();
        }
        shared
            .ledger()
            .charge(schedule::LOCAL_MIP, began.elapsed(), installed > 0);
        self.stats.local_mip_secs += began.elapsed().as_secs_f64();
        self.stats.local_mip_runs += 1;
        self.stats.local_mip_points += out.improvements;
        self.stats.local_mip_found += installed;
        self.stats.heur_incumbents += installed;
    }

    /// Parallel tempering on the searched model ([`Options::tempering`]), once, after feasibility
    /// jump: every feasible point that beats its best so far is verified and offered as it is
    /// found, like any heuristic's. It stops at its work budget or when the search halts; points
    /// queued for the worker meanwhile wait for it.
    fn tempering(&mut self) {
        let shared = self.shared;
        let rows = RowView::new(self.lp);
        let (lp, int_tol, feas_tol) = (self.lp, self.opts.int_tol, self.opts.feas_tol);
        let mut installed = 0u64;
        let out = tempering::tempering(
            lp,
            &rows,
            feas_tol,
            self.opts.tempering_params,
            tempering::SEED,
            &mut |x| {
                if let Some(inc) = incumbent::verify(lp, x, int_tol, feas_tol)
                    && let Offer::Taken { installed: true } =
                        self.offer_incumbent(inc, Found::Tempering)
                {
                    installed += 1;
                }
            },
            &|| shared.halted(),
        );
        self.stats.tempering_rounds += out.rounds;
        self.stats.tempering_points += installed;
        self.stats.heur_incumbents += installed;
    }

    /// Feasibility jump on the searched model ([`Options::feasibility_jump`]), from the moment the
    /// worker starts, for as long as it has nothing else to do: no point is queued for it, no
    /// incumbent exists and the search runs. With `reseed`, a search that ends without a point
    /// starts again from a new seed. Its point is verified and offered like any heuristic's, and marked as one that
    /// reads no objective, so the root heuristics still look for a first point of their own.
    fn feasibility_jump(&mut self, reseed: bool) {
        let shared = self.shared;
        let model = self.heur_model();
        let rows = RowView::new(model);
        let mut seed = fj::SEED;
        loop {
            let out = fj::feasibility_jump(model, &rows, self.opts.feas_tol, seed, &|| {
                shared.halted() || shared.incumbent_key().is_finite() || shared.job_waiting()
            });
            self.stats.fj_stop = out.stop;
            self.stats.fj_moves += out.moves;
            self.stats.fj_runs += 1;
            if let Some(x) = out.point {
                if let Some(inc) =
                    incumbent::verify(self.lp, &x, self.opts.int_tol, self.opts.feas_tol)
                    && let Offer::Taken { installed: true } =
                        self.offer_incumbent(inc, Found::FeasibilityJump)
                {
                    shared.mark_fj_incumbent();
                    self.stats.heur_incumbents += 1;
                }
                return;
            }
            if !reseed
                || out.stop != fj::FjStop::Work
                || shared.halted()
                || shared.incumbent_key().is_finite()
                || shared.job_waiting()
            {
                return;
            }
            seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
        }
    }

    /// The root heuristics after the cut loop, from the root's basis and point: fix-and-propagate
    /// from the cut point, the pump, the dive and the plugin heuristics, each behind its own flag,
    /// while no incumbent exists. With [`Options::fix_propagate_before_cuts`] the walk from the cut
    /// point runs only when the walk before the loop left no incumbent.
    fn root_heuristics(&mut self, basis: &[BasisStatus], x: &[f64], worker: bool) {
        if let Some(point) = self.walk_root(self.heur_relax(), basis, x) {
            self.offer_walk(point);
        }
        self.run_plugin_heuristics(basis, x, Placement::Inline);
        if !worker {
            self.deferred_heuristics(basis, x, self.root_iter_bound());
        }
    }

    /// The heuristics a worker takes when there is one ([`Placement::Defer`]): the pump, the dive,
    /// the deferred plugin heuristics and the sub-MIP, from the root's basis and point.
    fn deferred_heuristics(&mut self, basis: &[BasisStatus], x: &[f64], root_lp_iters: u64) {
        // Each step starts only while the search runs: once it halts, a heuristic that has not
        // begun would only hold up its end.
        self.maybe_feasible_rounding(basis, root_lp_iters);
        if self.shared.halted() {
            return;
        }
        self.maybe_pump_root(x);
        if self.shared.halted() {
            return;
        }
        if self.opts.dive && self.wants_first_point() {
            self.try_dive(&[], basis, x);
        }
        if self.shared.halted() {
            return;
        }
        self.run_plugin_heuristics(basis, x, Placement::Defer);
        self.maybe_sub_mip(x);
    }

    /// The heuristics of a search with one racer and no queue ([`Options::heuristic_queue_one_racer`]): the
    /// racer runs what a worker would, itself, before its next node. Feasibility jump runs once,
    /// before the first node; then the root's point runs the deferred root heuristics, and each
    /// node LP point kept at branching the sub-MIP and crossover, as queued points do. A search
    /// run inside another runs none of them ([`Shared::nested`]).
    fn local_heuristics(&mut self) {
        if self.local.is_none() && self.local_heuristics_on() {
            self.local = Some(LocalHeur::new(self.opts, None));
        }
        let Some(local) = self.local.as_mut() else {
            return;
        };
        if !local.jumped {
            local.jumped = true;
            // One search from the jump's seed: the worker re-seeds until a point is found, which
            // here would hold up the tree.
            self.feasibility_jump(false);
        } else if let Some(job) = local.job.take() {
            self.run_job(&job);
        }
    }

    /// Whether this search's racer runs the worker's heuristics itself: one racer, the queue
    /// option on but no queue, and not run inside another search.
    fn local_heuristics_on(&self) -> bool {
        self.shared.lone_heuristics()
    }

    /// Between nodes, at most once per [`Options::heuristic_pool_poll_secs`]: become a heuristics worker
    /// while the pool has fewer than its workers ([`Shared::join_pool_standing`]), or else a
    /// jumper while the queue holds its high band ([`Shared::join_pool`]); either way park this
    /// racer's tree in the node pool and work the queue, a jumper until the queue falls to its low
    /// band, then take work back.
    fn maybe_serve_pool(&mut self) {
        // The lead stays on the tree: it reports progress and takes the restarts and the probe's
        // result.
        if !self.opts.heuristic_pool || self.lead() {
            return;
        }
        let now = Instant::now();
        if now < self.next_pool_check {
            return;
        }
        self.next_pool_check =
            now + Duration::from_secs_f64(self.opts.heuristic_pool_poll_secs.max(0.0));
        let standing = self.shared.join_pool_standing();
        if !standing && !self.shared.join_pool() {
            return;
        }
        self.stats.heur_pool_joins += 1;
        self.hand_over_tree();
        self.shared.pool_member_empty(true);
        let left = self.leave_tree();
        self.work_pool(standing);
        self.back_to_tree(left);
    }

    /// What a job from a node at `depth` with bound key `bound_key` and LP point `x` is worth to
    /// the arm `arm` of the heuristics' ledger, higher better, and the features it was computed
    /// from. The value is the log-odds that the job finds a better point ([`JOB_VALUE_WEIGHTS`])
    /// over the node's promise (where its bound sits between this racer's best open bound and
    /// the incumbent, 1 at the best, 0 at the incumbent; 1 without an incumbent), the point's
    /// integrality (the share of integer columns already integral, which sets how small a RINS
    /// or RENS neighbourhood is), the arm's record (`(found + 1) / (calls + 1)`), whether the
    /// incumbent there is now is untried by a node job, the node's depth, and the solve's
    /// seconds so far (both as `ln(1 + ·)`).
    fn node_job_value(
        &self,
        bound_key: f64,
        x: &[f64],
        arm: usize,
        depth: u32,
    ) -> (f64, JobFeatures) {
        let inc = self.shared.incumbent_key();
        let promise = if inc.is_finite() {
            let best = self.open_bound_key().min(bound_key);
            let gap = inc - best;
            if gap > 0.0 {
                (1.0 - (bound_key - best) / gap).clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            1.0
        };
        let relax = self.relax();
        let (mut ints, mut integral) = (0usize, 0usize);
        for (j, &v) in x.iter().enumerate().take(relax.num_cols()) {
            if relax.is_integer(j) {
                ints += 1;
                integral += usize::from((v - v.round()).abs() <= self.opts.int_tol);
            }
        }
        let integrality = if ints == 0 {
            1.0
        } else {
            integral as f64 / ints as f64
        };
        let record = self.shared.ledger().account(arm);
        let record = (record.found + 1) as f64 / (record.calls + 1) as f64;
        let novel = f64::from(u8::from(self.shared.node_job_novel_always()));
        let secs = self.shared.start.elapsed().as_secs_f64();
        let [
            bias,
            w_promise,
            w_integrality,
            w_record,
            w_novel,
            w_depth,
            w_secs,
        ] = JOB_VALUE_WEIGHTS;
        let value = bias
            + w_promise * promise
            + w_integrality * integrality
            + w_record * record
            + w_novel * novel
            + w_depth * f64::from(depth).ln_1p()
            + w_secs * secs.ln_1p();
        let features = [
            promise as f32,
            integrality as f32,
            record as f32,
            novel as f32,
            depth as f32,
            secs as f32,
        ];
        (value, features)
    }

    /// Whether a node whose bound key is `bound_key` is worth a node job
    /// ([`Options::heuristic_queue_post_promise`]): always with the rule off or no incumbent, and otherwise
    /// when the node's bound lies in the better half of the gap between this racer's best open
    /// bound and the incumbent.
    fn node_job_promising(&self, bound_key: f64) -> bool {
        let inc = self.shared.incumbent_key();
        if !self.opts.heuristic_queue_post_promise || !inc.is_finite() {
            return true;
        }
        let best = self.open_bound_key().min(bound_key);
        bound_key <= best + PROMISE_SHARE * (inc - best)
    }

    /// Charge the time since the last mark to the tree for the heuristics' budget, unless this
    /// racer is away from it.
    fn tick_tree(&mut self) {
        if self.away || !self.shared.ledger().on() {
            return;
        }
        let now = Instant::now();
        self.shared.ledger().add_tree(now - self.tree_mark);
        self.tree_mark = now;
    }

    /// Leave the tree for work beside it, charging the tree its time so far: `true` when this
    /// call left it, for the matching [`Racer::back_to_tree`].
    fn leave_tree(&mut self) -> bool {
        if self.away {
            return false;
        }
        self.tick_tree();
        self.away = true;
        true
    }

    /// Come back to the tree after work beside it that this racer's [`Racer::leave_tree`] began.
    fn back_to_tree(&mut self, left: bool) {
        if left {
            self.away = false;
            self.tree_mark = Instant::now();
        }
    }

    /// Work the heuristics queue as a member of the pool until this racer leaves it, then take
    /// work back to the tree. A heuristics worker (`standing`) stays until the search halts, as a
    /// dedicated worker would; a jumper without a job goes back once the queue has fallen to its
    /// low band ([`Shared::jump_back`]), and otherwise waits for the next job.
    fn work_pool(&mut self, standing: bool) {
        #[cfg(feature = "stats")]
        let began = Instant::now();
        let wait = Duration::from_secs_f64(self.opts.heuristic_pool_poll_secs.max(0.0));
        loop {
            // A worker gives each new incumbent one Local-MIP search before its next job, as the
            // dedicated worker does: the queue is rarely empty, so waiting for an empty one
            // would starve the search. It returns at once while the incumbent is one it searched.
            if standing && self.opts.local_mip {
                self.pool_local_mip();
            }
            let job = match self.shared.pool_job() {
                Some(job) => job,
                // A jumper goes back once the queue has fallen to its low band; a worker stays.
                None if !standing && self.shared.jump_back() => break,
                None => match self.shared.pool_wait_job(wait) {
                    Some(job) => job,
                    None if self.shared.halted() => {
                        self.shared.leave_pool(standing);
                        break;
                    }
                    None => {
                        // No job came: a member runs Local-MIP from a new incumbent, as the
                        // dedicated worker does between its jobs.
                        if self.opts.local_mip {
                            self.pool_local_mip();
                        }
                        continue;
                    }
                },
            };
            self.stats.heur_pool_jobs += 1;
            self.run_job(&job);
        }
        self.shared.pool_member_empty(false);
        // Back on the tree with work for a while: a parked tree whole, or else a batch of the
        // pool's best nodes, so the racer does not touch the pool again at once.
        if let Some(tree) = self.shared.take_parked(self.me) {
            self.tree = *tree;
        }
        let batch = if self.tree.open_len() == 0 {
            self.shared
                .take_nodes(self.me, self.opts.heuristic_pool_take)
        } else {
            Vec::new()
        };
        for d in batch {
            let id = self.tree.adopt(
                &d.trail,
                &d.branchings,
                d.step,
                d.bound_key,
                d.depth,
                d.basis,
            );
            self.tree.enqueue(id);
        }
        // Or else the pool's best batch of the exchange or the spill.
        if self.tree.open_len() == 0
            && let Some(batch) = self.shared.take_batch(self.me, f64::INFINITY)
        {
            self.absorb_batch(batch);
        }
        #[cfg(feature = "stats")]
        {
            self.stats.heur_secs += began.elapsed().as_secs_f64();
        }
    }

    /// A plugin heuristic's job: the heuristic at index `i` of [`Options::heuristics`], from the
    /// node point, basis and bounds the job pinned, with the items it reads live taken from the
    /// search now. Charged to its arm of the heuristics' budget, and dropped when the arm no longer
    /// allows it.
    fn run_plugin_job(&mut self, i: usize, job: &HeurJob) {
        let opts: &'a Options = self.opts;
        let Some(h) = opts.heuristics.get(i) else {
            return;
        };
        let arm = schedule::PLUGINS + i;
        if !self.shared.ledger().allows(arm) {
            return;
        }
        let left = self.leave_tree();
        let (began, installs) = (Instant::now(), self.installs);
        #[cfg(feature = "stats")]
        let before = self.shared.incumbent_key();
        self.stats.heur_jobs += 1;
        self.on_job = true;
        self.run_heuristic(h, &job.x, &job.basis, &job.bounds, job.depth);
        self.drain_offers();
        self.on_job = false;
        self.shared
            .ledger()
            .charge(arm, began.elapsed(), self.installs > installs);
        #[cfg(feature = "stats")]
        {
            let after = self.shared.incumbent_key();
            let gain = if before.is_finite() && after < before {
                (before - after) / before.abs().max(1.0)
            } else {
                0.0
            };
            let found = self.installs > installs;
            self.shared.log_job(
                arm,
                &job.features,
                found,
                gain,
                began.elapsed().as_secs_f64(),
            );
        }
        self.back_to_tree(left);
    }

    /// Run heuristics from a point the heuristics queue held: the deferred root heuristics from
    /// the root's, the sub-MIP from any other.
    fn run_job(&mut self, job: &HeurJob) {
        // A job taken after the search halted is not run: the search ends when its threads do.
        if self.shared.halted() {
            return;
        }
        if let Some(i) = job.plugin {
            self.run_plugin_job(i as usize, job);
            return;
        }
        // A node job its arm's budget no longer allows is dropped: it waited behind others that
        // spent the share ([`Options::heuristic_budget_share`]). The root's job is never charged.
        if !job.root && !self.shared.ledger().allows(schedule::SUB_MIP) {
            return;
        }
        let left = self.leave_tree();
        let began = Instant::now();
        self.stats.heur_jobs += 1;
        self.on_job = true;
        let (installed, taken) = (self.stats.heur_incumbents, self.sub_mip_taken);
        let (installs, runs) = (self.installs, self.stats.sub_mip_runs);
        let inc_key = self.shared.incumbent_key();
        if job.root {
            self.deferred_heuristics(&job.basis, &job.x, job.root_lp_iters);
            self.maybe_crossover();
            // With [`Options::mutation_root`], the root's job mutates the incumbent too, round
            // after round while a round finds a better point.
            if self.opts.mutation && self.opts.mutation_root {
                for _ in 0..ROOT_MUTATION_ROUNDS {
                    let before = self.shared.incumbent_key();
                    self.mutate();
                    if self.shared.incumbent_key() >= before {
                        break;
                    }
                }
            }
        } else if self.opts.lns_rotate {
            self.rotate_neighbourhood(&job.x, inc_key);
        } else {
            self.maybe_sub_mip(&job.x);
            self.maybe_crossover();
        }
        if !self.opts.lns_rotate && self.shared.incumbent_key() >= inc_key {
            self.maybe_mutation();
        }
        if !job.root {
            self.shared.node_job_done(
                self.stats.heur_incumbents > installed || self.sub_mip_taken > taken,
                inc_key,
            );
            // A call is a sub-MIP searched or a point found: a neighbourhood refused before its
            // search (too few fixings, no time) costs nothing and counts no miss.
            let found = self.installs > installs;
            if found || self.stats.sub_mip_runs > runs {
                self.shared
                    .ledger()
                    .charge(schedule::SUB_MIP, began.elapsed(), found);
            }
            #[cfg(feature = "stats")]
            {
                let after = self.shared.incumbent_key();
                let gain = if inc_key.is_finite() && after < inc_key {
                    (inc_key - after) / inc_key.abs().max(1.0)
                } else {
                    0.0
                };
                self.shared.log_job(
                    schedule::SUB_MIP,
                    &job.features,
                    found,
                    gain,
                    began.elapsed().as_secs_f64(),
                );
            }
        }
        self.on_job = false;
        self.back_to_tree(left);
    }

    /// The lead's checkpoint for probing that races the root ([`Options::probing_race`]):
    /// once probing has published, take its result once. A proof that the model has no integer
    /// point ends the search ([`Restart::NothingBetter`]: proven, with or without an incumbent).
    /// Bounds that fix at least the restart share of the relaxation's free integer columns
    /// restart the search on them, when restarts are allowed; otherwise they become global bounds
    /// every node applies. So do conflicts the root's clique table lacks, because it was built
    /// before the probe published them: the restarted root's table takes them. A conflict the
    /// table already holds, one the rows imply, restarts nothing. `None` searches on.
    /// With [`Options::probing_cutoff_fixings`], the lead's restart on the cutoff probe's bounds:
    /// when a newly published set fixes at least [`Options::restart_min_fixed_share`] of the
    /// relaxation's free integer columns and a restart on root fixings is due
    /// ([`Self::restart_is_due`]), the search starts over on the relaxation with those bounds,
    /// keeping the incumbent, as a restart on reduced-cost fixings does: the bounds hold for
    /// every point better than it.
    fn cutoff_checkpoint(&mut self) -> Option<Restart> {
        if !self.opts.probing_cutoff_fixings
            || !self.opts.restart
            || !self.lead()
            || !self.shared.restart_allowed()
            || self.shared.restart_spent()
        {
            return None;
        }
        let version = self.shared.cutoff_bounds_version();
        if version == self.cutoff_restart_read {
            return None;
        }
        self.cutoff_restart_read = version;
        let bounds = self.shared.cutoff_bounds();
        let relax = self.relax();
        let free = |j: usize| relax.is_integer(j) && relax.col_lower[j] < relax.col_upper[j];
        let n_free = (0..relax.num_cols()).filter(|&j| free(j)).count();
        let mut model = relax.clone();
        let mut fixed = 0;
        for &(j, lo, hi) in bounds.iter() {
            let (l, h) = (lo.max(model.col_lower[j]), hi.min(model.col_upper[j]));
            if l > h + self.opts.feas_tol {
                // Nothing better than the incumbent is left.
                return Some(Restart::NothingBetter);
            }
            if l > h {
                continue;
            }
            if free(j) && l == h {
                fixed += 1;
            }
            model.col_lower[j] = l;
            model.col_upper[j] = h;
        }
        if !restart::triggers(fixed, n_free, self.opts.restart_min_fixed_share)
            || !self.restart_is_due()
        {
            return None;
        }
        Some(Restart::On(Box::new(model), fixed, false))
    }

    fn probe_checkpoint(&mut self) -> Option<Restart> {
        if !self.lead() {
            return None;
        }
        let shared: &'s Shared<'a> = self.shared;
        let probe = shared.take_probe()?;
        let missed = (self.opts.clique_cuts || self.closed_loop_ran)
            && self.root.cut_stop.is_some()
            && self
                .root_cliques
                .as_ref()
                .is_some_and(|table| lacks_a_conflict(table, &probe.conflicts));
        // With the lifting step on, a record that lifts a share of the rows gives the rounds
        // something to work with though the probe established no bound (a model of rows
        // `x₁ + x₂ − w ≤ 1`).
        let lifted = self.opts.implied_strengthening.lifts() && {
            let rows = self.lp.num_rows() as f64;
            strengthen::lift_implied(self.lp, &probe.implications)
                .is_some_and(|(_, done)| done.rows as f64 >= PREVIEW_FIXED_SHARE * rows)
        };
        let bounds = match &probe.bounds {
            Err(Infeasible) => return Some(Restart::NothingBetter),
            Ok(bounds) if bounds.is_empty() && !missed && !lifted => return None,
            Ok(bounds) => bounds,
        };
        let relax = self.relax();
        let free = |j: usize| relax.is_integer(j) && relax.col_lower[j] < relax.col_upper[j];
        let n_free = (0..relax.num_cols()).filter(|&j| free(j)).count();
        let mut model = relax.clone();
        let mut fixed = 0;
        for &(j, lo, hi) in bounds {
            let (l, h) = (lo.max(model.col_lower[j]), hi.min(model.col_upper[j]));
            if l > h + self.opts.feas_tol {
                // Probing's bounds and the root's both hold for every integer point: none is left.
                return Some(Restart::NothingBetter);
            }
            if l > h {
                continue; // the two agree within the tolerance; keep the root's bounds
            }
            if free(j) && l == h {
                fixed += 1;
            }
            model.col_lower[j] = l;
            model.col_upper[j] = h;
        }
        // With the rounds on probing's results on ([`Options::implied_strengthening`]), the
        // restart is decided by what they do: the rounds run on the probe's result here, without
        // probing again, and their relaxation is solved; the search restarts on that model when
        // its bound is above the root's, and the restarted search runs the rounds no more. A
        // root LP too slow for a preview falls back to the share.
        // A probe that fixed almost nothing and proved no binary equal to another gives the
        // rounds nothing to work with: its bounds go to the nodes without a preview, unless
        // its record lifts rows.
        let substantial = probe.equivalences() > 0
            || fixed as f64 >= PREVIEW_FIXED_SHARE * n_free as f64
            || lifted;
        if self.opts.implied_strengthening.on() && shared.restart_allowed() && substantial {
            let affordable = self
                .remaining()
                .is_none_or(|left| self.root.lp_secs <= left * PREVIEW_LP_SHARE);
            // The decision reads the rounds on the search's model without the root's cuts
            // (`self.lp`; `base()` is the published cut relaxation) against the bound the root
            // reached with them: a restart starts a fresh root, so the probe's results have to
            // beat the first root's whole work on their own. The model restarted on keeps the
            // cuts.
            let mut plain = self.lp.clone();
            for &(j, lo, hi) in bounds {
                plain.col_lower[j] = lo.max(plain.col_lower[j]);
                plain.col_upper[j] = hi.min(plain.col_upper[j]);
            }
            if affordable {
                let preview = rounds_preview(&plain, &probe.implications, self.opts);
                // The restart presolves what it restarts on, and that presolve may drop rows the
                // LP relaxation leaned on; the preview reads the presolved model, as the
                // restarted root will.
                let presolved = DefaultPresolve::shipped()
                    .mip_mode(self.opts.int_tol, self.opts.feas_tol)
                    .dominated_pairs(self.opts.presolve_dominated_pairs)
                    .keep_row_substitution(self.opts.presolve_keep_row)
                    .presolve(&preview);
                if presolved.status == PresolveStatus::Infeasible {
                    return Some(Restart::NothingBetter);
                }
                // The preview's LP may take what the root LP took, and no more: a preview that
                // cannot be read in that time decides nothing and costs no more than the root.
                let mut lp_opts = LpOptions {
                    driver: Driver::Dual,
                    presolve: PresolveMode::Off,
                    callbacks: crate::lp::Callbacks::new(),
                    ..self.opts.lp.clone()
                };
                // A preview that substitutes binaries out, or one whose rows took new entries,
                // is another LP than the root's and may take the whole share; one of fixings
                // alone takes the root LP's time.
                let mut cap = if probe.equivalences() > 0 || lifted {
                    f64::INFINITY
                } else {
                    (PREVIEW_LP_MULTIPLE * self.root.lp_secs).max(PREVIEW_LP_FLOOR_SECS)
                };
                if let Some(left) = self.remaining() {
                    cap = cap.min((left * PREVIEW_LP_SHARE).max(0.0));
                }
                if !cap.is_finite() {
                    cap = PREVIEW_LP_UNBOUNDED_SECS;
                }
                lp_opts.time_limit = Some(cap);
                let sol = lp_solve(&presolved.model, &lp_opts);
                self.stats.lp_iters += sol.iters;
                let restart = match sol.status {
                    LpStatus::Infeasible => return Some(Restart::NothingBetter),
                    LpStatus::Optimal => {
                        self.root.preview_bound = sol.objective;
                        // The preview is a relaxation of the model: a bound of it at the cutoff
                        // leaves nothing better than the incumbent, and no restart is needed to
                        // say so.
                        self.sync_cutoff();
                        if self.key(sol.objective) >= self.cutoff_key {
                            return Some(Restart::NothingBetter);
                        }
                        preview_beats_root(self.dir, sol.objective, self.root.cut_bound)
                    }
                    _ => false,
                };
                // Conflicts the root's clique table lacks restart the search as they do without
                // the preview: the restarted root's table takes them.
                if restart || missed {
                    let prepared = rounds_preview(&model, &probe.implications, self.opts);
                    return Some(Restart::On(Box::new(prepared), fixed, true));
                }
                shared.set_probe_bounds(bounds.clone());
                return None;
            }
        }
        // Binaries the probe proved equal to another count as fixings for the restart's share:
        // the restarted search's rounds substitute them out ([`Options::implied_strengthening`]).
        if shared.restart_allowed()
            && restarts_on_probe(
                fixed + probe.equivalences(),
                n_free,
                self.opts.probing_restart_min_fixed_share,
                missed,
            )
        {
            return Some(Restart::On(Box::new(model), fixed, false));
        }
        shared.set_probe_bounds(bounds.clone());
        None
    }

    /// Cutoff probing ([`Options::probing_cutoff`]) in a search with one racer, between nodes,
    /// once per cutoff ([`cutoff_proves`]); with more racers its own thread does it
    /// ([`serve_cutoff_probes`]).
    fn cutoff_probe(&mut self) -> Option<Restart> {
        if !self.opts.probing_cutoff || self.shared.racers() > 1 || self.shared.halted() {
            return None;
        }
        self.sync_cutoff();
        let cutoff = self.cutoff_key;
        if !cutoff.is_finite() || cutoff >= self.cutoff_probed {
            return None;
        }
        self.cutoff_probed = cutoff;
        self.stats.cutoff_probes += 1;
        let (proves, iters) = cutoff_proves(self.relax(), self.dir, cutoff, self.opts, self.shared);
        self.stats.lp_iters += iters;
        proves.then_some(Restart::NothingBetter)
    }

    /// Root propagation ([`Options::propagation`]): the model's bounds tightened from every
    /// row, within [`ROOT_PROP_PASSES`]. `Ok(Some(model))` is the model with the tightened bounds
    /// — what the root LP, the cut loop and the tree then solve; `Ok(None)` when nothing
    /// tightened. Orbitopal fixing is left to the nodes: its fixings would become bounds of the
    /// searched model.
    fn propagate_root(&mut self) -> Result<Option<Model>, Infeasible> {
        let rows = RowView::new(self.lp);
        let mut prop = self.propagator(self.lp, &rows).without_orbitopes();
        prop.load(&[]);
        prop.seed_all_rows();
        let work = prop_work(ROOT_PROP_PASSES, rows.nnz());
        prop.propagate(self.lp, self.tolerances(), work)?;
        prop.own_tightenings(&mut self.trail);
        self.root.prop_tightenings = self.trail.len() as u64;
        if self.trail.is_empty() {
            return Ok(None);
        }
        let mut model = self.lp.clone();
        for &(j, lo, hi) in &self.trail {
            model.col_lower[j] = lo;
            model.col_upper[j] = hi;
        }
        self.trail.clear();
        Ok(Some(model))
    }

    /// Whether nodes are propagated: node propagation is on, or an indicator side was lowered
    /// with a slack, which only propagation fixes ([`crate::mip::indicator`]).
    #[inline]
    fn propagates(&self) -> bool {
        self.opts.propagation || self.slack_sides().is_some()
    }

    /// The model's indicators when a side was lowered with a slack: the sides the indicator kind
    /// propagates. A big-M row is a linear row of the searched model.
    fn slack_sides(&self) -> Option<&'a Sides> {
        self.shared.sides().filter(|sides| sides.slacks() > 0)
    }

    /// A propagator over `model`'s rows `rows`, with the model's indicators when a side has a
    /// slack; the linear rows propagate only when node propagation is on.
    fn propagator<'r>(&self, model: &Model, rows: &'r RowView) -> Propagator<'r>
    where
        'a: 'r,
    {
        let n = model.num_cols();
        let prop = Propagator::new(model, rows).with_orbitopes(self.shared.orbitopes(), n);
        let prop = match self.opts.symmetry_lexred {
            Some(order) => prop.with_lexred(self.shared.lexperms(), n, order),
            None => prop,
        };
        let prop = if self.opts.symmetry_orbital {
            prop.with_orbital(self.shared.orbital(), n)
                .with_orbital_setwise(self.opts.symmetry_orbital_setwise)
        } else {
            prop
        };
        let prop = if self.learns_conflicts() {
            prop.with_conflicts(model.nnz())
        } else {
            prop
        };
        match self.slack_sides() {
            Some(sides) => prop.with_indicators(sides, self.opts.propagation),
            None => prop,
        }
    }

    /// Whether the racer learns conflict analysis's rows ([`Options::conflict_analysis`]): they
    /// are used by node propagation, so only when it runs.
    fn learns_conflicts(&self) -> bool {
        self.opts.conflict_analysis && self.opts.propagation
    }

    /// What conflict analysis did on this racer: the rows it learned, and what its kind's rows did.
    fn conflict_report(&self) -> ConflictReport {
        let mut report = self.stats.conflict;
        if let Some(kind) = self.prop.as_ref().and_then(|p| p.conflicts.as_ref()) {
            report.prunes = kind.prunes;
            report.tightenings = kind.tightenings;
            report.dropped = kind.dropped;
        }
        report
    }

    /// Learn the proof a node LP left ([`Options::conflict_analysis`]): its Farkas ray when it is
    /// infeasible, its row duals when its bound reached the cutoff. The node's box is the one
    /// [`prepare_node`](Self::prepare_node) loaded. The proof joins the search's pool, from which
    /// every racer reads it at its next node.
    fn learn_conflict(&mut self, sol: &LpSolution) {
        if !self.learns_conflicts() {
            return;
        }
        let Some(prop) = self.prop.as_ref() else {
            return;
        };
        let relax = self.relax();
        let tol = self.tolerances();
        let global = (relax.col_lower.as_slice(), relax.col_upper.as_slice());
        let derived = match sol.status {
            LpStatus::Infeasible => match &sol.farkas_ray {
                Some(ray) => self.analyzer.infeasible(relax, ray, &prop.nb, global, tol),
                None => Err(conflict::Refusal::NoProof),
            },
            LpStatus::Optimal => self.analyzer.cutoff(
                relax,
                &sol.row_duals,
                self.dir,
                self.cutoff_key,
                &prop.nb,
                global,
                tol,
            ),
            _ => return,
        };
        // With [`Options::conflict_resolve`], the proof resolved along the node's path is learned
        // beside it.
        if let Ok(proof) = &derived
            && self.opts.conflict_resolve
        {
            let shared: &'s Shared<'a> = self.shared;
            let base = self.prop_relax();
            let model = ModelRows {
                rows: shared.row_view(base),
                lp: base,
            };
            let (path, marks) = &self.conflict_path;
            let before = self.explainer.reductions;
            let resolved = self.explainer.resolve_path(
                &prop.nb,
                model,
                proof,
                self.cutoff_key,
                tol,
                path,
                marks,
                prop.conflicts.as_ref(),
            );
            self.stats.conflict.reduced += self.explainer.reductions - before;
            if let Some(resolved) = resolved {
                self.stats.conflict.resolved += 1;
                self.offer_conflict_cut(&resolved);
                shared.learned().publish(resolved);
            }
        }
        match derived {
            Ok(proof) => {
                if proof.from_cutoff() {
                    self.stats.conflict.learned_cutoff += 1;
                } else {
                    self.stats.conflict.learned_infeasible += 1;
                }
                let rhs = proof.rhs_at(self.cutoff_key);
                self.learn_clause(&proof.cols, &proof.vals, rhs);
                self.shared.learned().publish(proof);
            }
            Err(_) => self.stats.conflict.refused += 1,
        }
    }

    /// A resolvent over integer columns of at most [`CONFLICT_CUT_LEN`] columns joins the
    /// relaxation every racer solves as a conflict row, in batches of [`CONFLICT_CUT_BATCH`], at
    /// most [`CONFLICT_CUT_MAX`] a racer, and leaves once no node LP has had it binding for
    /// [`CONFLICT_CUT_AGE`] nodes. A cutoff resolvent's right-hand side is read at the cutoff now,
    /// so the row holds for every point better than the incumbent, as the store's rows do.
    fn offer_conflict_cut(&mut self, p: &crate::mip::conflict::Proof) {
        if p.cols.len() > CONFLICT_CUT_LEN || self.conflict_cuts.1 >= CONFLICT_CUT_MAX {
            return;
        }
        let rhs = p.rhs_at(self.cutoff_key);
        let base = self.base();
        if !rhs.is_finite()
            || p.cols
                .iter()
                .any(|&j| !base.col_type[j as usize].is_integer())
        {
            return;
        }
        let mut terms: Vec<(usize, f64)> = p
            .cols
            .iter()
            .map(|&j| j as usize)
            .zip(p.vals.iter().copied())
            .collect();
        terms.sort_by_key(|t| t.0);
        terms.dedup_by_key(|t| t.0);
        let (cols, coefs) = terms.into_iter().unzip();
        self.conflict_cuts.0.push(Cut { cols, coefs, rhs });
        if self.conflict_cuts.0.len() >= CONFLICT_CUT_BATCH {
            let batch = std::mem::take(&mut self.conflict_cuts.0);
            self.conflict_cuts.1 += batch.len();
            self.stats.conflict.cuts += batch.len() as u64;
            self.shared
                .add_live_rows(self.base(), &batch, CONFLICT_CUT_AGE);
        }
    }

    /// Learn the clause the row `Σ vals·x[cols] ≤ rhs`, which the node's box breaks, resolves to
    /// through the moves that made the box ([`Explainer`]).
    fn learn_clause(&mut self, cols: &[u32], vals: &[f64], rhs: f64) {
        let Some(prop) = self.prop.as_ref() else {
            return;
        };
        let shared: &'s Shared<'a> = self.shared;
        let base = self.prop_relax();
        let model = ModelRows {
            rows: shared.row_view(base),
            lp: base,
        };
        match self
            .explainer
            .clause(&prop.nb, model, prop.conflicts.as_ref(), cols, vals, rhs)
        {
            Ok(clause) => {
                self.stats.conflict.learned_clauses += 1;
                shared.learned().publish(clause);
            }
            Err(_) => self.stats.conflict.refused_clauses += 1,
        }
    }

    /// Learn the clause a node's propagation leaves when a model row or a learned row proved its
    /// box empty: the row, read on the side the box breaks, resolved through the box's moves.
    fn learn_from_propagation(&mut self) {
        if !self.learns_conflicts() {
            return;
        }
        let Some(prop) = self.prop.as_ref() else {
            return;
        };
        let Some(reason) = prop.nb.failed else {
            return;
        };
        let (cols, vals, rhs) = if reason & crate::mip::propagate::LEARNED_REASON != 0 {
            let Some(kind) = prop.conflicts.as_ref() else {
                return;
            };
            let (c, v, r) = kind.row((reason & !crate::mip::propagate::LEARNED_REASON) as usize);
            (c.to_vec(), v.to_vec(), r)
        } else {
            let base = self.prop_relax();
            let i = reason as usize;
            let (c, v) = self.shared.row_view(base).row(i);
            let act = crate::mip::propagate::activity(&prop.nb, c, v);
            if base.row_upper[i].is_finite() && act.min() > base.row_upper[i] {
                (c.to_vec(), v.to_vec(), base.row_upper[i])
            } else if base.row_lower[i].is_finite() && act.max() < base.row_lower[i] {
                (
                    c.to_vec(),
                    v.iter().map(|a| -a).collect(),
                    -base.row_lower[i],
                )
            } else {
                self.stats.conflict.refused_clauses += 1;
                return;
            }
        };
        let reads_cutoff = reason & crate::mip::propagate::LEARNED_REASON != 0
            && prop.conflicts.as_ref().is_some_and(|kind| {
                kind.reads_cutoff((reason & !crate::mip::propagate::LEARNED_REASON) as usize)
            });
        self.learn_clause(&cols, &vals, rhs);
        // With [`Options::conflict_resolve`], a row the propagation broke is resolved along the
        // node's path as a dual proof is.
        if self.opts.conflict_resolve {
            let tol = self.tolerances();
            let Some(prop) = self.prop.as_ref() else {
                return;
            };
            let shared: &'s Shared<'a> = self.shared;
            let base = self.prop_relax();
            let model = ModelRows {
                rows: shared.row_view(base),
                lp: base,
            };
            let start = crate::mip::conflict::Proof {
                cols,
                vals,
                rhs,
                cutoff_weight: 0.0,
                class: if reads_cutoff {
                    crate::mip::conflict::Class::Cutoff
                } else {
                    crate::mip::conflict::Class::Infeasible
                },
            };
            let before = self.explainer.reductions;
            let (path, marks) = &self.conflict_path;
            let resolved = self.explainer.resolve_path(
                &prop.nb,
                model,
                &start,
                self.cutoff_key,
                tol,
                path,
                marks,
                prop.conflicts.as_ref(),
            );
            self.stats.conflict.reduced += self.explainer.reductions - before;
            if let Some(resolved) = resolved {
                self.stats.conflict.resolved_propagation += 1;
                self.offer_conflict_cut(&resolved);
                shared.learned().publish(resolved);
            }
        }
    }

    /// The tolerances propagation reads: the ones incumbents are verified with.
    fn tolerances(&self) -> Tolerances {
        Tolerances {
            feas: self.opts.feas_tol,
            int: self.opts.int_tol,
        }
    }

    /// The root separation loop ([`cuts::root_cut_loop`]) on `model` (the model the root LP
    /// solved) from its optimal root solution `root`, within [`root_cut_budget`] of the root LP's
    /// solve time `root_lp_secs`. When it keeps cuts it returns the relaxation (`model` + the
    /// frozen pool's rows) for the caller to publish, with its optimal root solution in `root`'s
    /// place; otherwise `root` comes back as is.
    fn root_cut_loop(
        &mut self,
        model: &Model,
        root: LpSolution,
        root_lp_secs: f64,
        closed: bool,
        probe: bool,
    ) -> (LpSolution, Option<Model>) {
        let stops = &self.opts.root_cut_stops;
        let mut budget =
            root_cut_budget(stops, root_lp_secs, self.opts.time_limit, self.remaining());
        if closed {
            let share = self
                .remaining()
                .map_or(submip::TIME_CAP, |r| r * submip::CLOSED_ROOT_TIME_SHARE);
            // The first-round path's floor ([`Options::closed_root_floor_secs`]), within the
            // share.
            let floor = if probe {
                0.0
            } else {
                self.opts.closed_root_floor_secs
            };
            budget = share.min((submip::CLOSED_ROOT_EFFORT_LPS * root_lp_secs).max(floor));
        }
        let deadline = crate::lp::deadline::after(Instant::now(), budget);
        // The clique table of the model the root LP solved, with probing's conflicts when it
        // probed: its bounds and those conflicts hold at every integer-feasible point, so its
        // cliques do.
        let table = (self.opts.clique_cuts || closed)
            .then(|| CliqueTable::with_conflicts(model, true, self.shared.conflicts()));
        if let Some(t) = &table {
            self.root.clique_table = t.stats();
        }
        let shared = self.shared;
        let incumbent = move || shared.incumbent_key();
        let params = RootCutParams {
            max_rounds: stops.max_rounds,
            tailoff: stops.tailoff,
            // The closed-root shape stops on its tail-off: its own families decide its rounds.
            gap_share: if closed { 0.0 } else { stops.gap_share },
            // A closed loop the capped trigger let in runs a streak of its own
            // ([`Options::closed_root_capped_stall_rounds`]).
            // On the first-round path, a streak of its own when one is set
            // ([`Options::closed_root_unmoved_stall_rounds`]).
            // A closed loop the lattice trigger let in after a moved bound runs the capped
            // streak too: one stalled round is not the step it is there to find. With
            // [`Options::closed_root_lattice_first_round`] so does a loop an unmoved first round
            // let in on a bound on the lattice below the incumbent. A restarted search runs it
            // too: the floor the earlier root left proves an incumbent, it prunes no node.
            stall_rounds: if probe
                || (closed
                    && lattice_loop_runs_capped_streak(
                        self.opts.closed_root_trigger,
                        self.root.first_round_unmoved,
                        self.opts.closed_root_lattice_first_round,
                        on_lattice_below(
                            self.key(root.objective),
                            self.shared.incumbent_key(),
                            self.rule.granularity,
                        ),
                    )) {
                self.opts.closed_root_capped_stall_rounds
            } else if closed && self.opts.closed_root_unmoved_stall_rounds > 0 {
                self.opts.closed_root_unmoved_stall_rounds
            } else {
                stops.stall_rounds
            },
            stall_fracs: stops.stall_fracs,
            // Only the shipped loop runs on: the closed shape's own families decide its rounds.
            run_on: (!closed && !probe && stops.run_on).then_some(cuts::RunOn {
                window: stops.run_on_window,
                gain: stops.run_on_gain,
                work: stops.run_on_work_factor,
            }),
            // The shipped loop hands an unmoved first round to the closed-root loop at once;
            // the closed loop itself runs its stall streak through.
            stop_unmoved_first: !closed && self.opts.closed_root_loop,
            // A probing loop ends after a first round below the cap.
            stop_uncapped_first: probe,
            int_tol: self.opts.int_tol,
            incumbent: Some(cuts::IncumbentKey(&incumbent)),
            pool_share: stops.pool_share,
            aggregation: self.opts.aggregation_cuts,
            aggregation_rules: self.opts.aggregation_rules,
            indicators: if self.opts.indicator_cuts {
                self.shared.sides()
            } else {
                None
            },
            cliques: table.as_ref(),
            zero_half: self.opts.zero_half_cuts || closed,
            freeze: if closed {
                cuts::Freeze::Binding
            } else {
                self.opts.root_cut_freeze
            },
            // The closed-root shape ranks its cuts by efficacy: its own families decide its rounds.
            manager: if closed {
                cuts::CutSelection::Efficacy
            } else {
                self.opts.cut_selection
            }
            .params(self.opts.root_cut_per_round),
            mir: cuts::MirParams {
                cmir_f0_max: self.opts.cmir_f0_max,
                rounding_min_slack: self.opts.feas_tol,
                // The closed-root shape separates without cover cuts: its own families decide its rounds.
                cover_cuts: self.opts.cover_cuts && !closed,
                cover_compete: self.opts.cover_compete,
                cover_choice: self.opts.cover_choice,
                cmir_flips: self.opts.cmir_flips,
                aggregation_max_steps: self.opts.aggregation_max_steps,
                aggregation_cuts_per_path: self.opts.aggregation_cuts_per_path,
                ..cuts::MirParams::default()
            },
            cmir: self.opts.cmir_cuts,
            gmi: self.opts.gmi_cuts,
            gmi_bases: self.opts.gmi_bases,
            // The closed-root shape keeps GMI in every round: its own families decide its rounds.
            gmi_rounds: if closed {
                u32::MAX
            } else {
                self.opts.gmi_rounds.unwrap_or(u32::MAX)
            },
            ..RootCutParams::default()
        };
        // einheit's own separators the options turn on, then the plugins', each called through
        // the registry.
        let opts: &'a Options = self.opts;
        let mut separators: Vec<(Separator, Family)> = params
            .families()
            .map(|f| (plugin::builtin_separator(f), f))
            .collect();
        separators.extend(opts.separators.iter().enumerate().map(|(i, s)| {
            let i = u16::try_from(i).expect("fewer than 65536 separators");
            (s.clone(), Family::Plugin(i))
        }));
        let (incumbent, remaining, nodes) = (
            self.incumbent_point(),
            self.remaining(),
            self.shared.nodes(),
        );
        let separation_threads = self.separation_threads();
        // The reporter follows the loop at its own cadence: each round's raised bound beside the
        // shared incumbent, so a long root shows its progress (compiled out when silent).
        let (shared, dir, rep) = (self.shared, self.dir, &mut *self.rep);
        let mut follow = move |objective: f64| {
            let elapsed = shared.elapsed();
            if rep.progress_due(elapsed) {
                rep.on_workers(shared.workers());
                rep.on_queue(shared.queue_status());
                rep.on_progress(&root_event(shared, dir, objective, elapsed));
            }
        };
        let mut separation = SearchSeparation {
            separators,
            incumbent,
            remaining,
            racer: self.me,
            nodes,
            feas_tol: self.opts.feas_tol,
            offered: Vec::new(),
            refused: Vec::new(),
            failed: Vec::new(),
            progress: R::ACTIVE.then_some(&mut follow as &mut dyn FnMut(f64)),
            parallel: separation_threads,
        };
        let run = cuts::root::root_cut_loop_with(
            model,
            &root,
            &self.lp_opts,
            &params,
            deadline,
            root_lp_secs,
            &mut separation,
        );
        for who in &separation.refused {
            self.shared.withdraw_proof(who);
        }
        self.offered.append(&mut separation.offered);
        // The plugins' rows in the frozen pool enter the search on trust.
        for (i, sep) in opts.separators.iter().enumerate() {
            let theirs: Vec<Cut> = run
                .pool
                .cuts()
                .iter()
                .zip(&run.pool_families)
                .filter(|(_, f)| **f == Family::Plugin(i as u16))
                .map(|(c, _)| c.clone())
                .collect();
            self.root.cuts_plugin += theirs.len() as u64;
            if let Some(who) = sep.credit() {
                self.shared.trust(&who, &theirs);
            }
        }
        self.root.cut_stop = Some(run.stop);
        if !closed {
            self.root.first_round_unmoved = run.first_round_unmoved;
        }
        self.root.capped_rounds = run.capped_rounds;
        self.root.gmi_base_cuts += run.gmi_base_cuts;
        if self.lead() {
            self.root_cliques = table;
        }
        self.stats.lp_iters += run.lp_iters;
        self.stats.lp_dse_recomputes += run.lp_dse_recomputes;
        self.stats.lp_dse_batched_recomputes += run.lp_dse_batched_recomputes;
        self.root.cut_rounds = run.rounds;
        self.root.cut_run_on = run.run_on_rounds;
        self.root.cuts = run.pool.len() as u64;
        self.root.cuts_gmi = run.pool_gmi;
        self.root.cuts_agg = run.pool_aggregated;
        self.root.cuts_stalled = run.pool_stalled;
        self.root.cuts_indicator = run.pool_indicator;
        self.root.cuts_clique = run.pool_clique;
        self.root.cuts_zero_half = run.pool_zero_half;
        self.root.cuts_dual_free = run.retired_dual_free;
        self.root.cut_nnz = run.pool.cuts().iter().map(|c| c.cols.len() as u64).sum();
        self.root.cut_bound = run.bound_after;
        self.root.cut_secs = run.secs;
        match run.relaxation {
            Some((relax, sol)) => {
                debug_assert_eq!(sol.var_status.len(), relax.num_cols() + relax.num_rows());
                (sol, Some(relax))
            }
            None => (root, None),
        }
    }

    /// Whether the closed-root loop and phase apply to this root ([`Options::closed_root_loop`],
    /// [`Options::closed_root`]; [`closed_root_applies`]): under the default trigger, the root
    /// cut loop's first round left the bound where the root LP had it, which says the shipped
    /// families cannot move this root, whatever later stall rounds added; with one stall round
    /// (the default) that is the loop having left the bound where the root LP had it.
    fn root_loop_stalled(&self) -> bool {
        let on_lattice = self.opts.closed_root_trigger == ClosedRootTrigger::Lattice
            && on_lattice_below(
                self.key(self.root.cut_bound),
                self.shared.incumbent_key(),
                self.rule.granularity,
            );
        closed_root_applies(
            self.opts.closed_root_trigger,
            self.root.first_round_unmoved,
            self.root.cut_stop,
            on_lattice,
        )
    }

    /// The closed-root phase ([`Options::closed_root`]): from the root's relaxation and its optimal
    /// solution `root`, separate again with clique and zero-half cuts beside the shipped families,
    /// with no bound tail-off and the binding freeze, within [`submip::CLOSED_ROOT_TIME_SHARE`] of
    /// the time left and [`submip::CLOSED_ROOT_EFFORT_LPS`] root-LP solve times; then solve RENS around the loop's own point, fixing at most
    /// [`submip::CLOSED_ROOT_FIXED_SHARE`] of the integer columns, and offer its point. The search
    /// goes on over the root's relaxation as published.
    ///
    /// A root the cut loop has closed has no round left that can raise its bound, so the shipped
    /// tail-off ends the loop at once, at a vertex that can be far from any integer point; RENS
    /// around such a vertex can hold no point at any share. Rounds past the closed bound move the
    /// point towards the integer hull, and the binding freeze keeps that point instead of
    /// re-solving with only the cuts that carry a dual.
    fn closed_root_phase(&mut self, root: &LpSolution) {
        let model = self.relax();

        let Some(left) = self
            .remaining()
            .map_or(Some(f64::INFINITY), |r| (r > 0.0).then_some(r))
        else {
            return;
        };
        let share = if left.is_finite() {
            left * submip::CLOSED_ROOT_TIME_SHARE
        } else {
            submip::TIME_CAP
        };
        let secs = share.min(submip::CLOSED_ROOT_EFFORT_LPS * self.root.lp_secs);
        let deadline = crate::lp::deadline::after(Instant::now(), secs);
        let table = CliqueTable::with_conflicts(model, true, self.shared.conflicts());
        let stops = &self.opts.root_cut_stops;
        let params = RootCutParams {
            max_rounds: stops.max_rounds,
            // No bound tail-off: the phase is for a root whose bound may no longer move.
            tailoff: f64::NEG_INFINITY,
            pool_share: stops.pool_share,
            aggregation: self.opts.aggregation_cuts,
            aggregation_rules: self.opts.aggregation_rules,
            indicators: None,
            cliques: Some(&table),
            zero_half: true,
            freeze: cuts::Freeze::Binding,
            manager: cuts::ManagerParams {
                max_per_round: self.opts.root_cut_per_round,
                ..cuts::ManagerParams::default()
            },
            mir: cuts::MirParams {
                cmir_f0_max: self.opts.cmir_f0_max,
                rounding_min_slack: self.opts.feas_tol,
                cover_cuts: false,
                cmir_flips: self.opts.cmir_flips,
                aggregation_max_steps: self.opts.aggregation_max_steps,
                aggregation_cuts_per_path: self.opts.aggregation_cuts_per_path,
                ..cuts::MirParams::default()
            },
            cmir: self.opts.cmir_cuts,
            gmi: self.opts.gmi_cuts,
            ..RootCutParams::default()
        };
        let separators: Vec<(Separator, Family)> = params
            .families()
            .map(|f| (plugin::builtin_separator(f), f))
            .collect();
        let mut separation = SearchSeparation {
            separators,
            incumbent: None,
            remaining: self.remaining(),
            racer: self.me,
            nodes: self.shared.nodes(),
            feas_tol: self.opts.feas_tol,
            offered: Vec::new(),
            refused: Vec::new(),
            failed: Vec::new(),
            progress: None,
            parallel: self.separation_threads(),
        };
        // With the ladder ([`Options::closed_root_ladder`]) the loop runs 1, 2, 4, ... rounds at a
        // time, each stretch resuming from the last one's relaxation and point, and RENS runs after
        // each until it finds a point; without it, one stretch to the deadline and one RENS.
        let ladder = self.opts.closed_root_ladder;
        let mut rounds = if ladder { 1 } else { params.max_rounds };
        let mut from: Option<(Model, LpSolution)> = None;
        loop {
            let (m, r) = match &from {
                Some((m, r)) => (m, r),
                None => (model, root),
            };
            let stretch = RootCutParams {
                max_rounds: rounds,
                ..params
            };
            let run = cuts::root::root_cut_loop_with(
                m,
                r,
                &self.lp_opts,
                &stretch,
                deadline,
                self.root.lp_secs,
                &mut separation,
            );
            self.stats.lp_iters += run.lp_iters;
            self.root.closed_rounds += run.rounds;
            // A stretch that kept no round leaves the point it started from: the root's own, which
            // the root sub-MIP already has, or the last stretch's, which RENS already tried.
            let Some((relax, sol)) = run.relaxation.filter(|_| run.rounds > 0) else {
                return;
            };
            let found = self.closed_rens(&relax, &sol.x);
            if found || run.stop != cuts::LoopStop::Rounds || rounds >= params.max_rounds {
                return;
            }
            rounds = rounds.saturating_mul(2).min(params.max_rounds);
            from = Some((relax, sol));
        }
    }

    /// RENS at [`submip::CLOSED_ROOT_FIXED_SHARE`] around `x` in `relax`, its point verified and
    /// offered ([`Options::closed_root`]); `true` when it found one.
    fn closed_rens(&mut self, relax: &Model, x: &[f64]) -> bool {
        let int_tol = self.opts.int_tol;
        let nb = submip::rens_with(relax, x, int_tol, submip::CLOSED_ROOT_FIXED_SHARE, true);
        let budget = submip::time_budget(self.remaining(), self.opts.sub_mip_time_share);
        if budget < submip::MIN_TIME {
            return false;
        }
        let sub_opts = Options {
            time_limit: Some(budget),
            node_limit: Some(submip::NODE_BUDGET),
            sub_mip: false,
            // A sub-search looks for no symmetry: it is a neighbourhood of a model whose symmetry the
            // parent handled, and it would pay the whole detection budget per sub-MIP (decomp2's
            // sub-MIP ran 1,465 refinement rounds for no generator).
            symmetry: false,
            closed_root: false,
            // A neighbourhood is searched for a point, not a proof.
            probing_cutoff: false,
            heuristic_queue: false,
            presolve: true,
            heuristics: Vec::new(),
            separators: Vec::new(),
            lazy: Vec::new(),
            level2: None,
            callbacks: crate::lp::Callbacks::new(),
            ..self.opts.clone()
        };
        let sol = solve_within(
            &nb.sub,
            &sub_opts,
            Pseudocost::default(),
            &self.shared.as_outer(),
            self.root_threads(),
        );
        if !sol.objective.is_finite() || sol.x.len() != self.lp.num_cols() {
            return false;
        }
        let Some(x) = self.polished(&sol.x) else {
            return false;
        };
        let Some(inc) = incumbent::verify(self.lp, &x, int_tol, self.opts.feas_tol) else {
            return false;
        };
        self.root.closed_found = true;
        if self.offer_incumbent(inc, Found::ClosedRens).installed() {
            self.stats.heur_incumbents += 1;
        }
        true
    }

    /// Record why this racer stopped (the first reason any racer reaches ends them all) and hand
    /// back what it holds; [`merge`] decides the search's status.
    /// Whether the root restarts ([`Options::restart`]): with an incumbent, the root LP's
    /// reduced costs and the rows' propagation bound the relaxation's columns for every point
    /// better than the incumbent. `Some(Restart::On)` carries the relaxation with those bounds
    /// when they fix at least the option's share of the free integer columns;
    /// `Some(Restart::NothingBetter)` says the bounds hold no point at all, so the incumbent is
    /// optimal. `None` searches on.
    /// The root restart's reduced-cost fixing repeated until it fixes nothing new
    /// ([`Options::restart_rcf_until_stable`]): the root LP solved again over `bounds`, its own
    /// duals certified and fixed against the cutoff, and propagated, as long as a round tightens a
    /// bound. Each round's bounds hold for every point better than the incumbent, so their union
    /// does. `None` when a round proves that no point beats the incumbent; the bounds as they stand
    /// when a re-solve does not reach an optimum or its certificate is refused.
    fn rcf_until_stable(
        &mut self,
        relax: &Model,
        rows: &RowView,
        mut bounds: Vec<(usize, f64, f64)>,
    ) -> Option<Vec<(usize, f64, f64)>> {
        let tol = self.tolerances();
        loop {
            let mut model = relax.clone();
            for &(j, lo, hi) in &bounds {
                model.col_lower[j] = lo;
                model.col_upper[j] = hi;
            }
            let sol = self.solve_lp(&model);
            self.stats.restart_rcf_rounds += 1;
            match sol.status {
                LpStatus::Optimal => {}
                LpStatus::Infeasible => return None,
                _ => return Some(bounds),
            }
            let mut cert = Certificate::new();
            if !cert.certify(
                &model,
                self.dir,
                &sol.row_duals,
                &sol.x,
                &model.col_lower,
                &model.col_upper,
                self.lp_opts.optimality_tol,
            ) {
                return Some(bounds);
            }
            let mut prop = self.propagator(&model, rows).without_orbitopes();
            prop.load(&[]);
            if cert.fix(&mut prop.nb, self.cutoff_key, tol).is_err() {
                return None;
            }
            if self.opts.propagation
                && prop
                    .propagate(&model, tol, prop_work(ROOT_PROP_PASSES, rows.nnz()))
                    .is_err()
            {
                return None;
            }
            let mut round = Vec::new();
            prop.own_tightenings(&mut round);
            let mut by_col: std::collections::BTreeMap<usize, (f64, f64)> =
                bounds.iter().map(|&(j, lo, hi)| (j, (lo, hi))).collect();
            let mut moved = false;
            for (j, lo, hi) in round {
                let e = by_col
                    .entry(j)
                    .or_insert((relax.col_lower[j], relax.col_upper[j]));
                if lo > e.0 || hi < e.1 {
                    e.0 = e.0.max(lo);
                    e.1 = e.1.min(hi);
                    moved = true;
                }
            }
            bounds = by_col
                .into_iter()
                .map(|(j, (lo, hi))| (j, lo, hi))
                .collect();
            if !moved || self.shared.halted() {
                return Some(bounds);
            }
        }
    }

    fn restart_decision(&mut self, root_duals: &[f64], root_x: &[f64]) -> Option<Restart> {
        if !self.opts.restart || !self.shared.restart_allowed() || self.shared.halted() {
            return None;
        }
        self.sync_cutoff();
        if !self.cutoff_key.is_finite() {
            return None;
        }
        // A restarted search restarts again only on a better incumbent than the one it started
        // from ([`Options::restart_same_incumbent`]).
        if !self.opts.restart_same_incumbent && !self.shared.found_since_restart() {
            return None;
        }
        // Where the bound leaves only the lattice value next below the incumbent, the proof is
        // done but for a point at that value, and a restart throws away the tree that is
        // looking for it ([`Options::restart_point_missing`]).
        if !self.opts.restart_point_missing && self.only_the_point_is_missing() {
            return None;
        }
        let relax = self.relax();
        let tol = self.tolerances();
        let mut cert = Certificate::new();
        if !cert.certify(
            relax,
            self.dir,
            root_duals,
            root_x,
            &relax.col_lower,
            &relax.col_upper,
            self.lp_opts.optimality_tol,
        ) {
            self.stats.rcf_refusals += 1;
            return None;
        }
        let rows = RowView::new(relax);
        // The bounds found here become the model a restart searches: no orbitopal fixing.
        let mut prop = self.propagator(relax, &rows).without_orbitopes();
        prop.load(&[]);
        if cert.fix(&mut prop.nb, self.cutoff_key, tol).is_err() {
            return Some(Restart::NothingBetter);
        }
        if self.opts.propagation
            && prop
                .propagate(relax, tol, prop_work(ROOT_PROP_PASSES, rows.nnz()))
                .is_err()
        {
            return Some(Restart::NothingBetter);
        }
        let mut bounds = Vec::new();
        prop.own_tightenings(&mut bounds);
        if self.opts.restart_rcf_until_stable {
            match self.rcf_until_stable(relax, &rows, bounds) {
                Some(more) => bounds = more,
                None => return Some(Restart::NothingBetter),
            }
        }
        let free = |j: usize| relax.is_integer(j) && relax.col_lower[j] < relax.col_upper[j];
        let n_free = (0..relax.num_cols()).filter(|&j| free(j)).count();
        let fixed = bounds
            .iter()
            .filter(|&&(j, lo, hi)| free(j) && lo == hi)
            .count();
        if !restart::triggers(fixed, n_free, self.opts.restart_min_fixed_share)
            || self.shared.restart_spent()
            || !self.restart_is_due()
        {
            return None;
        }
        let mut model = relax.clone();
        for &(j, lo, hi) in &bounds {
            model.col_lower[j] = lo;
            model.col_upper[j] = hi;
        }
        Some(Restart::On(Box::new(model), fixed, false))
    }

    /// Whether the search's bound leaves no lattice value better than the incumbent but the one
    /// next below it: the objective has a lattice ([`PruneRule::granularity`]), and the best of
    /// the root's bound and the open nodes' lies above the value below that one. `false` without
    /// a lattice.
    fn only_the_point_is_missing(&self) -> bool {
        let step = self.rule.granularity;
        if step <= 0.0 {
            return false;
        }
        let root = self.key(self.root.cut_bound);
        let open = self.shared.open_bound(self.me, self.open_bound_key());
        let bound = match (root.is_nan(), open.is_nan()) {
            (false, false) => root.max(open),
            (false, true) => root,
            (true, false) => open,
            (true, true) => return false,
        };
        let tol = 1e-6 * self.cutoff_key.abs().max(1.0);
        bound.is_finite() && bound > self.cutoff_key - step + tol
    }

    /// Whether a restart on root fixings may fire now ([`restart::due`],
    /// [`Options::restart_late`]): the tree's age against what the solve's first root took
    /// ([`Shared::root_time`]), and for the flat rule whether the search's bound still stands
    /// where this search's root put it.
    fn restart_is_due(&self) -> bool {
        let Some(tree_began) = self.tree_began else {
            return true;
        };
        let root = self
            .shared
            .root_time()
            .unwrap_or_else(|| tree_began.duration_since(self.race_began));
        restart::due(self.opts.restart_late, tree_began.elapsed(), root, || {
            let root = self.key(self.root.cut_bound);
            let now = self.shared.open_bound(self.me, self.open_bound_key());
            !root.is_finite() || now <= root + ROOT_MOVE * root.abs().max(1.0)
        })
    }

    fn end_race(&self, stop: Stop) -> Outcome {
        let halt = match stop {
            Stop::Proven => Some(Halt::Proven),
            Stop::Time => Some(Halt::Time),
            Stop::Nodes => Some(Halt::Nodes),
            Stop::Gap => Some(Halt::Gap),
            Stop::Unknown => Some(Halt::Unknown),
            Stop::Stopped => Some(Halt::Stopped),
            Stop::Memory => Some(Halt::Memory),
            Stop::Halted | Stop::Restart => None,
        };
        if let Some(h) = halt {
            self.shared.halt(h);
        }
        Outcome {
            raced: true,
            open_key: self.open_bound_key(),
            ..self.outcome(Status::Unknown, f64::NAN)
        }
    }

    /// The threads a sub-MIP the lead runs at the root may race: the lead's own and every racer
    /// waiting idle for work. At the root the lead holds the only work, so no waiting racer can
    /// wake while the sub-MIP runs, and the search stays within its thread budget. A sub-MIP on
    /// the heuristics worker, or anywhere below the root, gets its caller's thread alone.
    fn root_threads(&self) -> usize {
        1 + self.shared.idle_racers()
    }

    fn has_incumbent(&self) -> bool {
        self.shared.incumbent_key().is_finite()
    }

    /// The point a sub-MIP searches the RINS neighbourhood of: the incumbent in the searched
    /// model's space, unless it is feasibility jump's, which reads no objective and is a poor
    /// centre; then the sub-MIP takes RENS around the LP point instead.
    fn rins_centre(&self) -> Option<Arc<Vec<f64>>> {
        if self.shared.incumbent_is_fj() {
            return None;
        }
        self.shared.search_point()
    }

    /// The centre of a RINS neighbourhood in a restarted search that has installed no point of
    /// its own: the incumbent it was restarted with, as carried to its model
    /// ([`Shared::reference`]), and that incumbent's objective without `model`'s constant,
    /// which the neighbourhood must beat. `None` in a search that carries none, or once the
    /// incumbent is feasibility jump's.
    fn carried_centre(&self, model: &Model) -> Option<(Arc<Vec<f64>>, f64)> {
        if self.shared.incumbent_is_fj() {
            return None;
        }
        let point = self.shared.reference()?;
        let objective = self.shared.incumbent_objective()?;
        (point.len() == model.num_cols()).then_some((point, objective - model.obj_offset))
    }

    /// A sub-search's point with its continuous columns re-solved at the LP's vertex
    /// ([`incumbent::polish`]): a sub-MIP's postsolve can leave them anywhere inside the
    /// feasibility tolerance, and on a model whose objective reads them that reads as a point
    /// better than the true optimum (markshare_4_0: 0.99999 against 1). `x` itself when there is
    /// nothing to polish. `None` once the search has halted: every LP a racer solves stops at the
    /// halt, so the polish could not end, and the unpolished point is the one that can read
    /// better than the optimum the search just proved; it is not offered. A halt that lands while
    /// the polish runs is read again after it.
    fn polished(&self, x: &[f64]) -> Option<Vec<f64>> {
        if self.lp_halted() {
            return None;
        }
        let mut o = self.lp_opts.clone();
        o.time_limit = self.remaining().map(|r| r.max(0.0)).or(o.time_limit);
        match incumbent::polish(self.lp, x, &o) {
            Some(p) => Some(p),
            None if self.lp_halted() => None,
            None => Some(x.to_vec()),
        }
    }

    /// Whether an LP this racer solves now would stop at once: this search, or the one it runs
    /// inside, has halted.
    fn lp_halted(&self) -> bool {
        self.shared.halted()
            || self
                .shared
                .outer_halted_flag()
                .is_some_and(|f| f.load(Ordering::Acquire))
    }

    /// Whether the root heuristics that look for a first point should run: no incumbent exists,
    /// or the only one is feasibility jump's, which reads no objective.
    fn wants_first_point(&self) -> bool {
        !self.has_incumbent() || self.shared.incumbent_is_fj()
    }

    /// Re-derive the cutoff when the shared incumbent improved since this racer last looked. One
    /// atomic load; a stale key only makes the cutoff weaker, never unsound.
    /// `true` when it did.
    #[inline]
    fn sync_cutoff(&mut self) -> bool {
        let k = self.shared.incumbent_key();
        if k < self.seen_key {
            self.seen_key = k;
            self.cutoff_key = self.rule.cutoff(k);
            return true;
        }
        false
    }

    /// Take the level-2 boundary's best incumbent if it beats the shared one (see
    /// [`Shared::pull_level2`]).
    fn pull_level2(&mut self) {
        if self.shared.pull_level2() {
            self.on_installed();
        }
    }

    /// The plugin heuristics of [`Options::heuristics`] that run at the root with
    /// `placement`, from the root's basis `basis` and point `root_x`, with the incumbent in view. Each point one
    /// offers is verified on the original model and by the lazy checks before it is offered, as a
    /// leaf's is.
    fn run_plugin_heuristics(
        &mut self,
        basis: &[BasisStatus],
        root_x: &[f64],
        placement: Placement,
    ) {
        let opts: &'a Options = self.opts;
        for h in opts
            .heuristics
            .iter()
            .filter(|h| h.placement() == placement)
        {
            self.run_heuristic(h, root_x, basis, &[], 0);
        }
        self.drain_offers();
    }

    /// The plugin heuristics due at this racer's node: those that run at every `node_every`-th
    /// node it solves, from the node's point `x`, basis `basis` and bounds `trail`.
    fn node_heuristics(
        &mut self,
        x: &[f64],
        basis: &[BasisStatus],
        trail: &[(usize, f64, f64)],
        depth: u32,
    ) {
        let opts: &'a Options = self.opts;
        let nodes = self.nodes;
        for (i, h) in opts
            .heuristics
            .iter()
            .enumerate()
            .filter(|(_, h)| h.node_every() > 0 && nodes.is_multiple_of(h.node_every()))
        {
            // Each plugin heuristic is an arm of the heuristics' budget ([`Options::heuristic_budget_share`]):
            // it runs while its share allows, and its call and what it found are charged to it.
            let arm = schedule::PLUGINS + i;
            if !self.shared.ledger().allows(arm) {
                continue;
            }
            // A deferred heuristic is one the tree should not wait for: with the queue its call
            // becomes a job, carrying the node's point and what it declares pinned, and the racer
            // goes on. A local one runs here.
            let data = h.job_data();
            if data.kind == HeurKind::Deferred && self.queues_heuristics() {
                let by_value = self.shared.queue_by_value();
                if by_value || self.shared.queue_wants_job() {
                    let pins = |item| data.items.contains(&(item, Carry::Pinned));
                    let (value, features) = if by_value {
                        self.node_job_value(self.in_flight, x, arm, 0)
                    } else {
                        (f64::INFINITY, JobFeatures::default())
                    };
                    // The racer decides whether the node is worth the heuristic, by the same
                    // floor as a node job ([`Options::heuristic_queue_post_min_value`]); the queue only holds it.
                    if value < self.shared.min_job_value() {
                        continue;
                    }
                    self.shared.try_post(value, || HeurJob {
                        depth,
                        basis: if pins(JobItem::NodeBasis) {
                            basis.to_vec()
                        } else {
                            Vec::new()
                        },
                        x: x.to_vec(),
                        root: false,
                        root_lp_iters: 0,
                        plugin: Some(i as u32),
                        bounds: if pins(JobItem::NodeBounds) {
                            trail.to_vec()
                        } else {
                            Vec::new()
                        },
                        features,
                    });
                }
                continue;
            }
            let left = self.leave_tree();
            let (began, installs) = (Instant::now(), self.installs);
            self.run_heuristic(h, x, basis, trail, depth);
            self.drain_offers();
            self.shared
                .ledger()
                .charge(arm, began.elapsed(), self.installs > installs);
            self.back_to_tree(left);
        }
    }

    /// One call of the heuristic `h` from the point `x`, which the LP with the basis `basis` and
    /// the bounds `bounds` over the relaxation's produced: the start of any LP the heuristic
    /// solves through its context. Its points wait for the next drain.
    fn run_heuristic(
        &mut self,
        h: &Heuristic,
        x: &[f64],
        basis: &[BasisStatus],
        bounds: &[(usize, f64, f64)],
        depth: u32,
    ) {
        let incumbent = self.incumbent_point();
        let mut points = Vec::new();
        let mut call = Call {
            lp: self.relax(),
            incumbent: incumbent.as_ref().map(|(x, o)| (x.as_slice(), *o)),
            remaining: self.remaining(),
            racer: self.me,
            nodes: self.shared.nodes(),
            points: &mut points,
            lp_service: Some(LpService {
                basis,
                bounds,
                opts: &self.lp_opts,
            }),
            lp_iters: 0,
            node_depth: depth,
            node_bounds: bounds,
        };
        if let Err(why) = h.run(&mut call, x) {
            crate::mip::reporter::note!("einheit mip: {why}");
        }
        self.stats.lp_iters += call.lp_iters;
        let who = h.credit();
        self.offered
            .extend(points.into_iter().map(|p| (p, who.clone())));
    }

    /// Root fix-and-propagate ([`Options::fix_propagate`]) on `model` from its optimal basis and
    /// point `root_x`: the model the root LP solved, before the cut loop, or the cut loop's
    /// relaxation after it ([`Options::fix_propagate_before_cuts`]). It fires only when enabled and no
    /// incumbent exists yet. It returns the walks' point, verified on the search's model, for
    /// [`offer_walk`](Self::offer_walk): the walk proposes, verification on the original model
    /// disposes.
    fn walk_root(
        &mut self,
        model: &Model,
        basis: &[BasisStatus],
        root_x: &[f64],
    ) -> Option<Incumbent> {
        if !self.opts.fix_propagate || !self.wants_first_point() {
            return None;
        }
        #[cfg(feature = "stats")]
        let started = Instant::now();
        let out = fixprop::fix_and_propagate(
            model,
            self.heur_model(),
            &self.lp_opts,
            basis,
            root_x,
            self.opts.int_tol,
            self.opts.feas_tol,
            self.remaining(),
            fixprop::FixPropParams {
                max_flips: self.opts.fix_propagate_flips,
                backtrack: self.opts.fix_propagate_backtrack,
                max_lp_iters: self.root_iter_bound(),
                repair: self.opts.fix_propagate_repair,
            },
        );
        self.stats.fixprop_walks += out.walks;
        self.stats.fixprop_repairs += out.repairs;
        self.stats.fixprop_repaired += out.repaired;
        self.stats.fixprop_decisions += out.decisions;
        self.stats.fix_propagate_flips += out.flips;
        self.stats.fixprop_backtracks += out.backtracks;
        self.stats.fixprop_stops = out.stops;
        #[cfg(feature = "stats")]
        self.stats.fixprop_work.add(&fixprop::FixPropWork {
            secs: started.elapsed().as_secs_f64(),
            ..out.work
        });
        self.stats.lp_iters += out.lp_iters;
        out.incumbent
    }

    /// Whether the root walks' point `walked` prunes the root LP `root` by the search's own rule.
    /// Not with lazy checks, which can still refuse the point when it is offered.
    fn prunes_root(&self, walked: &Incumbent, root: &LpSolution) -> bool {
        self.opts.lazy.is_empty()
            && self.key(root.objective) >= self.rule.cutoff(self.key(walked.objective))
    }

    /// Offer the root walks' point; it counts as theirs when it reaches the shared incumbent.
    fn offer_walk(&mut self, point: Incumbent) {
        if self.offer_incumbent(point, Found::FixPropagate).installed() {
            self.stats.heur_incumbents += 1;
            self.stats.fixprop_found += 1;
        }
    }

    /// The root sub-MIP ([`Options::sub_mip`]): over the RINS neighbourhood of the incumbent
    /// the root heuristics installed, or over the RENS neighbourhood of the root LP point when they
    /// found none, solved under a node and time budget. The helpers wait for the root's first
    /// donation, so the sub-MIP races every racer. Its point is verified on the searched model and
    /// offered like any leaf's. With [`Options::sub_mip_adaptive`] the neighbourhood fixes at
    /// most the racer's fixing rate ([`submip::FixingRate`]), and what the sub-MIP met adapts it.
    fn maybe_sub_mip(&mut self, root_x: &[f64]) {
        // The heuristics queue runs the sub-MIP from every point it holds.
        let on_worker = self.on_job;
        if !self.opts.sub_mip && !on_worker {
            return;
        }
        if !self.opts.sub_mip_adaptive {
            let outcome = self.sub_mip_once(root_x, submip::FixingRate::default(), on_worker);
            if outcome != Some(submip::Outcome::Found) {
                self.maybe_proximity(on_worker);
            }
            return;
        }
        // A neighbourhood that holds no point is usually proved empty by its presolve or its
        // root propagation, in milliseconds, so the same point is tried again at once at the
        // next rate, until a neighbourhood holds a point, the budget runs out, or the rate can
        // widen no further.
        loop {
            let rate = self.fixing_rate;
            let Some(outcome) = self.sub_mip_once(root_x, rate, on_worker) else {
                return;
            };
            self.fixing_rate.record(outcome);
            self.stats.sub_mip_rate = self.fixing_rate.cap();
            if outcome != submip::Outcome::Empty || self.fixing_rate == rate {
                if outcome != submip::Outcome::Found {
                    self.maybe_proximity(on_worker);
                }
                return;
            }
        }
    }

    /// Proximity search ([`Options::proximity`]) on the heuristics worker, after a sub-MIP found no
    /// point: while time is left in one sub-MIP budget, search the whole model for a point that
    /// beats the incumbent and lies nearest it ([`submip::proximity`]), and start again from each
    /// point found. Every point is verified on the searched model and offered like any other.
    fn maybe_proximity(&mut self, on_worker: bool) {
        if !self.opts.proximity || !on_worker {
            return;
        }
        let deadline = Instant::now()
            + Duration::from_secs_f64(
                submip::time_budget(self.remaining(), self.opts.sub_mip_time_share).max(0.0),
            );
        loop {
            let Some(centre) = self.shared.search_point() else {
                return;
            };
            let left = deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64();
            if left < submip::MIN_TIME || self.shared.halted() {
                return;
            }
            let model = self.heur_relax();
            let improve = submip::improvement(model, &centre, self.opts.int_tol);
            let sub = submip::proximity(model, &centre, improve);
            let sub_opts = Options {
                time_limit: Some(left),
                node_limit: Some(submip::NODE_BUDGET),
                sub_mip: false,
                // A sub-search looks for no symmetry: it is a neighbourhood of a model whose symmetry the
                // parent handled, and it would pay the whole detection budget per sub-MIP (decomp2's
                // sub-MIP ran 1,465 refinement rounds for no generator).
                symmetry: false,
                closed_root_ladder: false,
                probing_cutoff: false,
                heuristic_queue: false,
                presolve: true,
                heuristics: Vec::new(),
                separators: Vec::new(),
                lazy: Vec::new(),
                level2: None,
                callbacks: crate::lp::Callbacks::new(),
                ..self.opts.clone()
            };
            let sol = solve_within(
                &sub,
                &sub_opts,
                Pseudocost::default(),
                &self.shared.as_outer(),
                1,
            );
            self.stats.proximity_runs += 1;
            if !sol.objective.is_finite() || sol.x.len() != self.lp.num_cols() {
                return;
            }
            let Some(x) = self.polished(&sol.x) else {
                return;
            };
            let Some(inc) = incumbent::verify(self.lp, &x, self.opts.int_tol, self.opts.feas_tol)
            else {
                return;
            };
            match self.offer_incumbent(inc, Found::Proximity) {
                Offer::Taken { installed: true } => {
                    self.stats.proximity_found += 1;
                    self.stats.heur_incumbents += 1;
                }
                _ => return,
            }
        }
    }

    /// One sub-MIP over the neighbourhood of `root_x` that `rate` allows: what it met, or `None`
    /// when it did not run (too few fixings, or too little time).
    fn sub_mip_once(
        &mut self,
        root_x: &[f64],
        rate: submip::FixingRate,
        on_worker: bool,
    ) -> Option<submip::Outcome> {
        // Once the search halted no neighbourhood is searched: its presolve alone can take
        // seconds on a large model, and checks no halt.
        if self.shared.halted() {
            return None;
        }
        let model = self.heur_relax();
        let int_tol = self.opts.int_tol;
        let nb = match (self.rins_centre(), self.carried_centre(model)) {
            (Some(point), _) => {
                self.stats.sub_mip_kind = submip::Kind::Rins;
                let improve = submip::improvement(model, &point, int_tol);
                submip::rins_with(model, root_x, &point, int_tol, improve, rate.cap())
            }
            (None, Some((point, z))) => {
                self.stats.sub_mip_kind = submip::Kind::Rins;
                self.stats.sub_mip_carried += 1;
                let improve = submip::improvement_over(model, &point, z, int_tol);
                submip::rins_about(model, root_x, &point, int_tol, improve, rate.cap(), z)
            }
            (None, None) => {
                self.stats.sub_mip_kind = submip::Kind::Rens;
                submip::rens_with(model, root_x, int_tol, rate.cap(), rate.boxed())
            }
        };
        self.stats.sub_mip_fixed_share = nb.fixed_share();
        if nb.agreed_share() < submip::MIN_FIXED_SHARE {
            self.stats.sub_mip_stop = submip::Stop::FewFixings;
            return None;
        }
        let budget = submip::time_budget(self.remaining(), self.opts.sub_mip_time_share);
        if budget < submip::MIN_TIME {
            self.stats.sub_mip_stop = submip::Stop::Time;
            return None;
        }
        // The neighbourhood's search presolves it: with most integer columns fixed, presolve
        // removes them and what their rows imply, and the search runs on what is left. It runs
        // the parent's probing and root cut loop as the parent has them set: a neighbourhood is a
        // smaller MIP, and the same machinery that tightens the parent's root tightens its root.
        // It runs no sub-MIP from its root and no heuristics between its nodes
        // ([`Shared::nested`]). Its closed-root phase still runs a RENS, whose own search runs no
        // closed-root phase: two levels at most. That second level finds the points of
        // neos-1171448's neighbourhoods: without it the search ends a 120 s cap at −198 to −216,
        // with it at −290 to −309.
        let sub_opts = Options {
            time_limit: Some(budget),
            node_limit: Some(submip::NODE_BUDGET),
            sub_mip: false,
            // A sub-search looks for no symmetry: it is a neighbourhood of a model whose symmetry the
            // parent handled, and it would pay the whole detection budget per sub-MIP (decomp2's
            // sub-MIP ran 1,465 refinement rounds for no generator).
            symmetry: false,
            // The ladder is for the search's own root; a neighbourhood keeps the shipped phase.
            closed_root_ladder: false,
            // A neighbourhood is searched for a point, not a proof.
            probing_cutoff: false,
            heuristic_queue: false,
            presolve: true,
            heuristics: Vec::new(),
            separators: Vec::new(),
            lazy: Vec::new(),
            level2: None,
            callbacks: crate::lp::Callbacks::new(),
            ..self.opts.clone()
        };
        // It stops when this search halts: a point found after the proof closed is not needed.
        let sol = solve_within(
            &nb.sub,
            &sub_opts,
            Pseudocost::default(),
            &self.shared.as_outer(),
            if on_worker { 1 } else { self.root_threads() },
        );
        self.stats.sub_mip_nodes += sol.nodes;
        self.stats.sub_mip_runs += 1;
        Some(
            if !sol.objective.is_finite() || sol.x.len() != self.lp.num_cols() {
                self.stats.sub_mip_stop = submip::Stop::NoPoint;
                if sol.status == Status::Infeasible {
                    self.stats.sub_mip_empty += 1;
                    submip::Outcome::Empty
                } else {
                    submip::Outcome::BudgetOut
                }
            } else {
                self.stats.sub_mip_found += 1;
                let x = self.polished(&sol.x);
                match x.and_then(|x| incumbent::verify(self.lp, &x, int_tol, self.opts.feas_tol)) {
                    Some(inc) => {
                        let offer = self.offer_incumbent(inc, Found::SubMip);
                        if matches!(offer, Offer::Taken { .. }) {
                            self.sub_mip_taken += 1;
                        }
                        if offer.installed() {
                            self.stats.heur_incumbents += 1;
                        }
                        self.stats.sub_mip_stop = submip::Stop::Found;
                    }
                    None => self.stats.sub_mip_stop = submip::Stop::VerifyFailed,
                }
                submip::Outcome::Found
            },
        )
    }

    /// Crossover ([`Options::crossover`]) on the heuristics worker: a sub-MIP that fixes every
    /// integer column on which the incumbent and a pooled earlier incumbent agree, and asks for a
    /// better objective than the incumbent's (the RINS construction with the pooled point in the
    /// LP point's place). Each pooled point is paired with each incumbent once, newest first.
    fn maybe_crossover(&mut self) {
        if !self.opts.crossover || !self.on_job || self.shared.halted() {
            return;
        }
        let model = self.heur_relax();
        // Around the search's own incumbent; in a restarted search that has installed none yet
        // and carries its pool, around the incumbent it carries ([`Options::restart_pool`]).
        let (centre, z) = match self.rins_centre() {
            Some(centre) => (centre, None),
            None if self.opts.restart_pool => match self.carried_centre(model) {
                Some((centre, z)) => (centre, Some(z)),
                None => return,
            },
            None => return,
        };
        let (pool, installs) = self.shared.solutions();
        if self.crossed.0 != installs {
            self.crossed = (installs, 0);
        }
        let Some(partner) = pool.iter().rev().nth(self.crossed.1).cloned() else {
            return;
        };
        self.crossed.1 += 1;
        let int_tol = self.opts.int_tol;
        let nb = match z {
            Some(z) => {
                let improve = submip::improvement_over(model, &centre, z, int_tol);
                submip::rins_about(
                    model,
                    &partner,
                    &centre,
                    int_tol,
                    improve,
                    submip::MAX_FIXED_SHARE,
                    z,
                )
            }
            None => {
                let improve = submip::improvement(model, &centre, int_tol);
                submip::rins_with(
                    model,
                    &partner,
                    &centre,
                    int_tol,
                    improve,
                    submip::MAX_FIXED_SHARE,
                )
            }
        };
        if nb.agreed_share() < submip::MIN_FIXED_SHARE {
            return;
        }
        let budget = submip::time_budget(self.remaining(), self.opts.sub_mip_time_share);
        if budget < submip::MIN_TIME {
            return;
        }
        let sub_opts = Options {
            time_limit: Some(budget),
            node_limit: Some(submip::NODE_BUDGET),
            sub_mip: false,
            // A sub-search looks for no symmetry: it is a neighbourhood of a model whose symmetry the
            // parent handled, and it would pay the whole detection budget per sub-MIP (decomp2's
            // sub-MIP ran 1,465 refinement rounds for no generator).
            symmetry: false,
            closed_root_ladder: false,
            probing_cutoff: false,
            heuristic_queue: false,
            presolve: true,
            heuristics: Vec::new(),
            separators: Vec::new(),
            lazy: Vec::new(),
            level2: None,
            callbacks: crate::lp::Callbacks::new(),
            ..self.opts.clone()
        };
        let sol = solve_within(
            &nb.sub,
            &sub_opts,
            Pseudocost::default(),
            &self.shared.as_outer(),
            1,
        );
        self.stats.crossover_runs += 1;
        if !sol.objective.is_finite() || sol.x.len() != self.lp.num_cols() {
            return;
        }
        if let Some(x) = self.polished(&sol.x)
            && let Some(inc) = incumbent::verify(self.lp, &x, int_tol, self.opts.feas_tol)
            && let Offer::Taken { installed: true } = self.offer_incumbent(inc, Found::Crossover)
        {
            self.stats.crossover_found += 1;
            self.stats.heur_incumbents += 1;
        }
    }

    /// Mutation ([`Options::mutation`]) on the heuristics worker: a sub-MIP over the incumbent
    /// with a random share of its integer columns fixed at their values ([`submip::mutation`]),
    /// asking for a better objective. Each run draws its columns with the next seed, so a
    /// neighbourhood that held nothing is not drawn again.
    fn maybe_mutation(&mut self) {
        if !self.opts.mutation {
            return;
        }
        self.mutate();
    }

    /// A node job's one neighbourhood under [`Options::lns_rotate`]: the shared record picks
    /// RINS (RENS without an incumbent), the mutation or crossover among those that can run, the
    /// job searches it, and the record learns whether it found a better point than `inc_key`.
    fn rotate_neighbourhood(&mut self, x: &[f64], inc_key: f64) {
        // Crossover runs after every job as without the rotation: it pairs each new incumbent with
        // the pool once, and on seats such as neos-933966 its points are the search's best.
        // The rotation chooses between the job's own neighbourhoods.
        let centre = self.rins_centre().is_some();
        let available = [true, centre];
        if let Some(kind) = self.shared.lns_pick(available) {
            match kind {
                fabric::LNS_MUTATION => self.mutate(),
                _ => self.maybe_sub_mip(x),
            }
            self.shared
                .lns_record(kind, self.shared.incumbent_key() < inc_key);
        }
        self.maybe_crossover();
    }

    /// The mutation sub-MIP itself, whatever [`Options::mutation`] says: [`Self::maybe_mutation`]
    /// and the rotation call it.
    fn mutate(&mut self) {
        if !self.on_job || self.shared.halted() {
            return;
        }
        let budget = submip::time_budget(self.remaining(), self.opts.sub_mip_time_share);
        if budget < submip::MIN_TIME {
            return;
        }
        let model = self.heur_relax();
        let int_tol = self.opts.int_tol;
        // Around the search's own incumbent; in a restarted search that has installed none yet,
        // around the incumbent it carries ([`Options::mutation_carried`]).
        let (centre, z) = match self.rins_centre() {
            Some(centre) => (centre, None),
            None if self.opts.mutation_carried => match self.carried_centre(model) {
                Some((centre, z)) => (centre, Some(z)),
                None => return,
            },
            None => return,
        };
        let improve = match z {
            Some(z) => submip::improvement_over(model, &centre, z, int_tol),
            None => submip::improvement(model, &centre, int_tol),
        };
        self.mutations += 1;
        let seed = self.mutations ^ ((self.me as u64) << 32);
        let share = if self.opts.mutation_adaptive {
            self.shared.mutation_share()
        } else {
            submip::MAX_FIXED_SHARE
        };
        let nb = submip::mutation_about(model, &centre, share, seed, improve, z);
        // With [`Options::mutation_root_stalls`] the sub-MIP's root loop runs through that many
        // stalled rounds, any rise counting as progress, up to [`submip::MUTATION_ROOT_ROUNDS`].
        let mut stops = self.opts.root_cut_stops;
        if self.opts.mutation_root_stalls > 0 {
            stops.max_rounds = submip::MUTATION_ROOT_ROUNDS;
            stops.stall_rounds = self.opts.mutation_root_stalls;
            stops.tailoff = 0.0;
        }
        let sub_opts = Options {
            root_cut_stops: stops,
            time_limit: Some(budget),
            node_limit: Some(submip::NODE_BUDGET),
            sub_mip: false,
            // A sub-search looks for no symmetry: it is a neighbourhood of a model whose symmetry the
            // parent handled, and it would pay the whole detection budget per sub-MIP (decomp2's
            // sub-MIP ran 1,465 refinement rounds for no generator).
            symmetry: false,
            closed_root_ladder: false,
            probing_cutoff: false,
            heuristic_queue: false,
            presolve: true,
            heuristics: Vec::new(),
            separators: Vec::new(),
            lazy: Vec::new(),
            level2: None,
            callbacks: crate::lp::Callbacks::new(),
            ..self.opts.clone()
        };
        let sol = solve_within(
            &nb.sub,
            &sub_opts,
            Pseudocost::default(),
            &self.shared.as_outer(),
            1,
        );
        self.stats.mutation_runs += 1;
        if self.opts.mutation_adaptive {
            let outcome = if sol.objective.is_finite() {
                submip::Outcome::Found
            } else if sol.status == Status::Infeasible {
                submip::Outcome::Empty
            } else {
                submip::Outcome::BudgetOut
            };
            self.shared.record_mutation(share, outcome);
        }
        if !sol.objective.is_finite() || sol.x.len() != self.lp.num_cols() {
            return;
        }
        if let Some(x) = self.polished(&sol.x)
            && let Some(inc) = incumbent::verify(self.lp, &x, int_tol, self.opts.feas_tol)
            && let Offer::Taken { installed: true } = self.offer_incumbent(inc, Found::Mutation)
        {
            self.stats.mutation_found += 1;
            self.stats.heur_incumbents += 1;
        }
    }

    /// Feasible rounding ([`Options::feasible_rounding`]) on the root's relaxation from its optimal
    /// basis: its LP is a restriction of the root LP's sides and bounds, so it may take at most as
    /// many simplex iterations as the root LP took from a slack basis, as fix-and-propagate's final
    /// LP may. Its rounded point has its continuous columns set at the LP's vertex with the integers
    /// fixed ([`Racer::polished`]), and is verified and offered like any heuristic's.
    fn maybe_feasible_rounding(&mut self, basis: &[BasisStatus], root_lp_iters: u64) {
        if !self.opts.feasible_rounding {
            return;
        }
        let model = self.heur_relax();
        if basis.len() != model.num_cols() + model.num_rows() {
            return;
        }
        let mut o = self.lp_opts.clone();
        o.time_limit = self.remaining().map(|r| r.max(0.0)).or(o.time_limit);
        o.max_iters = o.max_iters.min(root_lp_iters.max(1));
        let out = fra::feasible_rounding(model, basis, &o);
        if out.stop == fra::FraStop::Empty && self.opts.feasible_rounding_equalities {
            self.feasible_rounding_equalities(&o);
        }
        self.stats.fra_stop = out.stop;
        self.stats.fra_lp_iters += out.lp_iters;
        self.stats.lp_iters += out.lp_iters;
        let Some(x) = out.point else {
            return;
        };
        if let Some(x) = self.polished(&x[..self.lp.num_cols()])
            && let Some(inc) = incumbent::verify(self.lp, &x, self.opts.int_tol, self.opts.feas_tol)
            && let Offer::Taken { installed: true } = self.offer_incumbent(inc, Found::Rounding)
        {
            self.stats.fra_found += 1;
            self.stats.heur_incumbents += 1;
        }
    }

    /// Feasible rounding with the integer equalities eliminated ([`fra_eq`]) on the searched model,
    /// when they emptied the inner parallel set: its LP is over a different model, so it is solved
    /// cold, under the time limit only. The point is polished, verified and offered.
    fn feasible_rounding_equalities(&mut self, o: &crate::lp::Options) {
        let mut o = o.clone();
        o.max_iters = crate::lp::Options::default().max_iters;
        let out = fra_eq::feasible_rounding(self.heur_model(), &o);
        self.stats.fra_eq_refusal = out.refusal;
        self.stats.fra_eq_stop = out.stop;
        let Some(x) = out.point else {
            return;
        };
        if let Some(x) = self.polished(&x)
            && let Some(inc) = incumbent::verify(self.lp, &x, self.opts.int_tol, self.opts.feas_tol)
            && let Offer::Taken { installed: true } = self.offer_incumbent(inc, Found::Rounding)
        {
            self.stats.fra_eq_found += 1;
            self.stats.heur_incumbents += 1;
        }
    }

    /// Root feasibility pumps ([`Options::pumps`]), in order, each only while no incumbent
    /// exists. A pump proposes; [`incumbent::verify`] (inside [`fp`]) disposes — and the driver
    /// installs through the same better-than-cached comparison as a node incumbent.
    fn maybe_pump_root(&mut self, root_x: &[f64]) {
        for i in 0..self.opts.pumps.len() {
            if !self.wants_first_point() {
                return;
            }
            let config = self.opts.pumps[i];
            let (start, time_limit) = (self.shared.start, self.opts.time_limit);
            let remaining = move || time_limit.map(|t| t - start.elapsed().as_secs_f64());
            let mut fp_stats = fp::FpStats::default();
            let found = fp::feasibility_pump(
                self.heur_model(),
                root_x,
                self.opts.int_tol,
                self.opts.feas_tol,
                config,
                remaining,
                &self.lp_opts.callbacks,
                &mut fp_stats,
            );
            self.stats.fp_pumps += fp_stats.pumps;
            self.stats.fp_found += fp_stats.found;
            if let Some(inc) = found {
                // No incumbent existed (guard above), so the offer always installs.
                self.offer_incumbent(inc, Found::Pump);
                self.stats.heur_incumbents += 1;
            }
        }
    }

    /// The node loop: plunge target first, best-bound backtrack, prune-at-pop, budget checks.
    fn main_loop(&mut self) -> Stop {
        let racing = self.shared.racers() > 1;
        self.back_to_tree(true);
        loop {
            self.tick_tree();
            self.in_flight = f64::INFINITY;
            if self.shared.halted() {
                return Stop::Halted;
            }
            if self.shared.stop_requested() {
                return Stop::Stopped;
            }
            if self.remaining().is_some_and(|r| r <= 0.0) {
                return Stop::Time;
            }
            if self
                .opts
                .node_limit
                .is_some_and(|cap| self.shared.nodes() >= cap)
            {
                return Stop::Nodes;
            }
            // A tree refused room for a chain says the process is out of memory, whatever the
            // last reading said.
            if self.tree.starved() || (self.nodes >= self.next_memory_check && self.memory_full()) {
                return Stop::Memory;
            }
            match self.probe_checkpoint() {
                Some(Restart::On(model, fixed, prepared)) => {
                    self.pending_restart = Some((*model, fixed, prepared));
                    return Stop::Restart;
                }
                Some(Restart::NothingBetter) => return Stop::Proven,
                None => {}
            }
            match self.cutoff_checkpoint() {
                Some(Restart::On(model, fixed, prepared)) => {
                    self.pending_restart = Some((*model, fixed, prepared));
                    return Stop::Restart;
                }
                Some(Restart::NothingBetter) => return Stop::Proven,
                None => {}
            }
            // Another racer's incumbent (this racer's own already moved the cutoff).
            let improved = self.sync_cutoff();
            if improved && R::ACTIVE {
                self.report_incumbent();
            }
            if let Some(Restart::NothingBetter) = self.cutoff_probe() {
                return Stop::Proven;
            }
            // With the root heuristics deferred, the restart is decided at each better incumbent.
            if improved && let Some((duals, x)) = self.root_sol.take() {
                match self.restart_decision(&duals, &x) {
                    Some(Restart::On(model, fixed, prepared)) => {
                        self.pending_restart = Some((*model, fixed, prepared));
                        return Stop::Restart;
                    }
                    Some(Restart::NothingBetter) => return Stop::Proven,
                    None => self.root_sol = Some((duals, x)),
                }
            }
            if racing {
                self.shared
                    .publish_open(self.me, self.open_bound_key(), self.tree.open_len());
                if self.shared.hungry() {
                    self.feed_waiting();
                }
                self.maybe_serve_pool();
            }
            // Gap limit: a global stop beside the budgets, exactly the field's semantics
            // (SCIP `limits/gap` et al.). Checked at the loop top so it fires as soon as an
            // improved incumbent or a drained frontier brings the proof within `mip_gap`. With
            // several racers the global bound takes the pool lock, so it is read at the snapshot
            // cadence, and again whenever the shared incumbent has moved since the last read: a
            // tree whose nodes are slow may never reach its next cadence, and an incumbent is
            // what closes a gap there. The stop may fire a few nodes late, never early.
            if self.opts.mip_gap > 0.0 {
                let inc = self.shared.incumbent_key();
                let read = !racing
                    || self.nodes.is_multiple_of(SNAPSHOT_CHECK_NODES)
                    || inc.to_bits() != self.gap_read_at.to_bits();
                if read {
                    self.gap_read_at = inc;
                    if self.global_gap().is_some_and(|g| g <= self.opts.mip_gap) {
                        return Stop::Gap;
                    }
                }
            }
            self.local_heuristics();
            let plunge = self.plunge.take();
            self.from_frontier = plunge.is_none();
            let id = match plunge.or_else(|| self.next_open()) {
                Some(id) => id,
                None => {
                    let left = self.leave_tree();
                    let work = self.find_work();
                    self.back_to_tree(left);
                    match work {
                        Ok(id) => id,
                        Err(stop) => return stop,
                    }
                }
            };
            self.frontier_nodes += u64::from(self.from_frontier);
            // The node's warm start is read once, by this solve: take it out of the tree now, so
            // a node pruned here or solved below keeps only its bound delta (memory follows the
            // open frontier, not every node ever stored).
            let basis = self.tree.take_basis(id);
            // Prune-at-pop: the cutoff may have tightened since this node was stored.
            if self.tree.node(id).bound_key >= self.cutoff_key {
                self.tree.close(id);
                continue;
            }
            self.in_flight = self.tree.node(id).bound_key;

            let mut trail = std::mem::take(&mut self.trail);
            self.tree.trail_into(id, &mut trail);
            if self.opts.conflict_resolve {
                self.conflict_path.0.clone_from(&trail);
                self.tree
                    .branchings_into(id, trail.len(), &mut self.conflict_path.1);
            }
            let own_from = trail.len();
            if (self.propagates() || self.opts.reduced_cost_fixing)
                && self.prepare_node(id, &mut trail).is_err()
            {
                // The node's box holds nothing better than the incumbent: pruned without an LP
                // solve.
                self.record_history(id, true);
                self.count_node();
                self.tree.close(id);
                self.trail = trail;
                continue;
            }
            // The root's basis is over the root's relaxation: it fits every version of the era it
            // was stored in. When the root's pool joined the tree as live rows, that is era 0.
            let stored = basis
                .as_ref()
                .map(|b| b.era())
                .or((self.shared.root_rows() > 0).then_some(0));
            // On a search path's version ([`Options::root_cut_path_age`]) the basis names its
            // version and carries its pool rows' ages.
            let on_path = basis
                .as_ref()
                .and_then(|b| b.path().map(|p| (p, b.ages().to_vec())));
            match &basis {
                Some(b) => b.unpack_into(&mut self.warm),
                None => {
                    // No basis stored for this node: warm-start from the root's, which stays
                    // dual feasible under any bound changes.
                    let root = self.shared.root_basis().expect("root basis published");
                    self.warm.clear();
                    self.warm.extend_from_slice(root);
                }
            }
            drop(basis);
            if self.shared.path_rows().is_some() {
                self.enter_path(on_path);
            } else {
                self.fit_warm(stored);
            }
            let sol = {
                let relax = self.relax();
                let warm = WarmStart {
                    basis: &self.warm,
                    bound_changes: &trail,
                };
                // Clamp at 0: `remaining()` can go (slightly) negative between the loop's budget
                // check and here, and einheit-lp converts the limit to a `Duration` (negative
                // panics). A 0 s budget makes the node LP exit immediately as IterationLimit,
                // which `Stop::from_inconclusive` reads as the timeout it is.
                self.node_opts.time_limit = self.remaining().map(|r| r.max(0.0));
                let (sol, retried) = match &mut self.handle {
                    Some(handle) => solve_node_on(handle, relax, &warm, &self.node_opts),
                    None => solve_node(relax, &warm, &self.node_opts),
                };
                self.stats.node_retries += u64::from(retried);
                sol
            };
            self.count_node();
            self.stats.add_lp(&sol);
            // Output tick: rate-limit FIRST (a cheap time compare), only then assemble
            // the event snapshot. Statically dead under `Silent`.
            if R::ACTIVE && self.rep.progress_due(self.elapsed()) {
                let e = self.event();
                self.rep.on_workers(self.shared.workers());
                self.rep.on_queue(self.shared.queue_status());
                self.rep.on_progress(&e);
            }
            if self.lead()
                && self.opts.level2.is_some()
                && self.nodes.is_multiple_of(SNAPSHOT_CHECK_NODES)
            {
                self.pull_level2();
            }
            if self.lead()
                && self.shared.pump.is_some()
                && self.nodes.is_multiple_of(SNAPSHOT_CHECK_NODES)
            {
                let now = self.elapsed();
                if now - self.last_snapshot >= SNAPSHOT_SECS {
                    self.last_snapshot = now;
                    let e = self.event();
                    if let Some(pump) = &self.shared.pump {
                        pump.nodes(e);
                    }
                }
            }

            match sol.status {
                LpStatus::Optimal => {
                    self.record_history(id, self.key(sol.objective) >= self.cutoff_key);
                    let (depth, ncol, nstep, nbound) = {
                        let n = self.tree.node(id);
                        (n.depth, n.col, n.step(), n.bound_key)
                    };
                    // Pseudocost learning signal: credit the realized LP-bound rise of
                    // this branch to its column/side. A no-op (inlined away) for stateless
                    // branchers like the most-fractional carry. A step that moved no rounding
                    // distance — an indicator's split of an integral column — teaches nothing.
                    if nstep.frac_dist > 0.0 {
                        self.brancher.observe(
                            ncol as usize,
                            if nstep.up {
                                BranchDir::Up
                            } else {
                                BranchDir::Down
                            },
                            f64::from(nstep.frac_dist),
                            (self.key(sol.objective) - nbound).max(0.0),
                        );
                    }
                    self.node_cert = None;
                    if self.opts.reduced_cost_fixing
                        && self.fix_node(&mut trail, own_from, &sol).is_err()
                    {
                        // Nothing in the node's box beats the incumbent: closed, no children.
                        self.stats.rcf_prunes += 1;
                        self.tree.close(id);
                        self.trail = trail;
                        continue;
                    }
                    if let Some(stop) =
                        self.process_solved(Some(id), depth, &trail, &sol, &trail[own_from..])
                    {
                        return stop;
                    }
                    // Periodic dive retry (opt-in): only while NO incumbent exists — the
                    // zero-pruning pathology this heuristic targets. The node's trail + basis are
                    // already in hand; the dive is a probe, its fixings never enter the tree.
                    if self.opts.dive
                        && !self.has_incumbent()
                        && self.nodes.is_multiple_of(DIVE_RETRY_NODES)
                    {
                        self.try_dive(&trail, &sol.var_status, &sol.x);
                    }
                    if !self.opts.heuristics.is_empty() {
                        self.node_heuristics(&sol.x, &sol.var_status, &trail, depth);
                    }
                    self.drain_offers();
                }
                // Node LP infeasible: prune, and learn from its Farkas ray.
                LpStatus::Infeasible => {
                    self.record_history(id, true);
                    self.learn_conflict(&sol);
                }
                LpStatus::Unbounded => {
                    // Tightening bounds cannot unbound a bounded root relaxation; reaching this
                    // means something is deeply wrong — stop without a claim rather than guess.
                    crate::mip::reporter::note!(
                        "einheit mip: node LP reported Unbounded under a bounded root — stopping"
                    );
                    return Stop::Unknown;
                }
                LpStatus::IterationLimit => {
                    let stop = Stop::from_inconclusive(self.remaining());
                    // A node LP that ends on anything but the clock leaves no bound to trust: the
                    // search stops without a claim, and says which ending it was.
                    if matches!(stop, Stop::Unknown) {
                        crate::mip::reporter::note!(
                            "einheit mip: a node LP ended without a conclusion ({:?} after {} \
                             iterations) — stopping without a claim",
                            sol.stop_reason,
                            sol.iters
                        );
                    }
                    return stop;
                }
            }
            // Solved (its children, if any, are stored) or infeasible: the racer is done with it.
            self.tree.close(id);
            self.trail = trail;
        }
    }

    /// Record in the branch history whether node `id`, a child of a branching, was cut off. A
    /// node that is not a branching's child (an indicator's split, a re-solve) teaches nothing.
    fn record_history(&mut self, id: NodeId, cutoff: bool) {
        let n = self.tree.node(id);
        let step = n.step();
        if step.frac_dist > 0.0 {
            let dir = if step.up {
                BranchDir::Up
            } else {
                BranchDir::Down
            };
            self.history.record(n.col as usize, dir, cutoff);
        }
    }

    /// Load node `id`'s box — the relaxation's bounds with `trail` applied — and tighten it
    /// before its LP: by the global bounds of the root certificate
    /// ([`Options::reduced_cost_fixing`]), then by propagation from the rows of the node's own
    /// branching column within [`NODE_PROP_PASSES`] ([`Options::propagation`]). The node's own
    /// tightenings are appended to `trail`; its ancestors' are already in it (each node's are
    /// recorded above its children).
    ///
    /// # Errors
    /// [`Infeasible`] when the box holds nothing better than the incumbent.
    fn prepare_node(
        &mut self,
        id: NodeId,
        trail: &mut Vec<(usize, f64, f64)>,
    ) -> Result<(), Infeasible> {
        // Propagation reads the root's relaxation with its pool: rows added after the root only
        // cut points off, so a box it proves empty is empty over every version.
        let relax = self.prop_relax();
        let shared: &'s Shared<'a> = self.shared;
        let rows = shared.row_view(relax);
        let tol = self.tolerances();
        if self.opts.reduced_cost_fixing {
            self.refresh_root_fixes();
        }
        let propagates = self.propagates();
        if self.prop.is_none() {
            self.prop = Some(self.propagator(relax, rows));
        }
        if self.opts.symmetry_lexred == Some(crate::mip::lexred::LexOrder::Dynamic)
            || self.opts.symmetry_orbital
        {
            self.tree.branched_into(id, &mut self.branched);
        }
        let prop = self.prop.as_mut().expect("the propagator was just made");
        prop.load(trail);
        prop.set_branched(&self.branched);
        if let Some(kind) = prop.conflicts.as_mut() {
            let pool = shared.learned();
            if pool.published() > self.proofs_read {
                self.proofs_read = pool.read_since(self.proofs_read, &mut self.fresh);
                for proof in self.fresh.drain(..) {
                    kind.insert(&proof);
                }
            }
            kind.set_cutoff(self.cutoff_key);
            kind.start_node();
        }
        for &(j, lo, hi) in &self.root_fixes {
            if prop.nb.tighten(j, lo, hi, tol).is_err() {
                self.stats.rcf_prunes += 1;
                return Err(Infeasible);
            }
        }
        for &(j, lo, hi) in shared.probe_bounds() {
            if prop.nb.tighten(j, lo, hi, tol).is_err() {
                self.stats.prop_prunes += 1;
                return Err(Infeasible);
            }
        }
        if self.opts.probing_cutoff_fixings {
            let version = shared.cutoff_bounds_version();
            if version != self.cutoff_bounds_read {
                self.cutoff_bounds_read = version;
                self.cutoff_bounds = shared.cutoff_bounds();
            }
            for &(j, lo, hi) in self.cutoff_bounds.iter() {
                if prop.nb.tighten(j, lo, hi, tol).is_err() {
                    self.stats.cutoff_fix_prunes += 1;
                    return Err(Infeasible);
                }
            }
        }
        if propagates {
            let before = prop.nb.tightenings;
            let before_lex = prop.lexred_tightenings();
            let (before_orb, before_orb_prunes) = prop.orbital_counts();
            prop.seed_column(self.tree.node(id).col as usize);
            let propagated = prop.propagate(relax, tol, prop_work(NODE_PROP_PASSES, rows.nnz()));
            let (after_orb, after_orb_prunes) = prop.orbital_counts();
            self.stats.orbital_fixings += after_orb - before_orb;
            self.stats.orbital_prunes += after_orb_prunes - before_orb_prunes;
            if propagated.is_err() {
                self.stats.prop_prunes += 1;
                self.learn_from_propagation();
                return Err(Infeasible);
            }
            self.stats.prop_tightenings += prop.nb.tightenings - before;
            self.stats.lexred_tightenings += prop.lexred_tightenings() - before_lex;
        }
        prop.own_tightenings(trail);
        Ok(())
    }

    /// The bound the solved LP `sol` of node `id` (the root when `None`) gives its subtree, as an
    /// objective key: the LP
    /// objective, or the Lagrangian bound of the LP's own duals over the node's box where that is
    /// lower by more than [`CERTIFIED_BOUND_TOL`] ([`Options::certified_node_bound`]).
    ///
    /// The certificate is the one [`fix_node`](Self::fix_node) already took when the node's LP
    /// objective sits below the cutoff, so a node that branches pays nothing more. A node whose
    /// LP objective reaches the cutoff is certified here, once: the LP's prune claim is the one a
    /// dual infeasibility inside its tolerance can make wrong, and a wrong prune loses the
    /// optimum. A certificate that cannot bound the box (a dual on a side the box leaves
    /// unbounded), or duals of another relaxation than the one the nodes solve, leave the LP's
    /// claim standing. The box is the node's, or the relaxation's own before the first node has
    /// made one.
    fn certified_bound(&mut self, id: Option<NodeId>, sol: &LpSolution) -> f64 {
        let lp_key = self.key(sol.objective);
        let taken = self.node_cert.take().filter(|_| id.is_some());
        if !self.opts.certified_node_bound || !lp_key.is_finite() {
            return lp_key;
        }
        if lp_key < self.cutoff_key {
            return match taken {
                Some(bound) if bound < lp_key - CERTIFIED_BOUND_TOL * lp_key.abs().max(1.0) => {
                    self.stats.certified_bound_lowered += 1;
                    bound
                }
                _ => lp_key,
            };
        }
        let relax = self.relax();
        let opt_tol = self.lp_opts.optimality_tol;
        let (lo, hi) = match self.prop.as_ref() {
            Some(prop) if id.is_some() => (prop.nb.lower(), prop.nb.upper()),
            _ => (relax.col_lower.as_slice(), relax.col_upper.as_slice()),
        };
        if !self
            .cert
            .certify(relax, self.dir, &sol.row_duals, &sol.x, lo, hi, opt_tol)
        {
            return lp_key;
        }
        let bound = self.cert.bound();
        if bound < self.cutoff_key - CERTIFIED_BOUND_TOL * self.cutoff_key.abs().max(1.0) {
            self.stats.certified_bound_kept += 1;
            return bound;
        }
        lp_key
    }

    /// Reduced-cost fixing at a solved node ([`Options::reduced_cost_fixing`]): once an
    /// incumbent exists, the node LP's duals are certified over the node's box — the box its LP
    /// solved, loaded by [`prepare_node`](Self::prepare_node) — and the columns they bound are
    /// tightened in it, then propagated from. The node's own tightenings in `trail` are rewritten
    /// from `own_from`, so the brancher and the chain above the children see them. The LP point
    /// stays in the box: a column is only bounded away from the side it sits at.
    ///
    /// # Errors
    /// [`Infeasible`] when the box holds nothing better than the incumbent.
    fn fix_node(
        &mut self,
        trail: &mut Vec<(usize, f64, f64)>,
        own_from: usize,
        sol: &LpSolution,
    ) -> Result<(), Infeasible> {
        if !self.cutoff_key.is_finite() || self.key(sol.objective) >= self.cutoff_key {
            return Ok(());
        }
        let relax = self.relax();
        let tol = self.tolerances();
        let opt_tol = self.lp_opts.optimality_tol;
        // Propagate from the fixings whenever the search propagates: an indicator's slack is
        // fixed only by propagation, so a model with an indicator side lowered with a slack
        // propagates with node propagation off too.
        let propagates = self.propagates();
        let base = self.prop_relax();
        let Some(prop) = self.prop.as_mut() else {
            return Ok(());
        };
        if !self.cert.certify(
            relax,
            self.dir,
            &sol.row_duals,
            &sol.x,
            prop.nb.lower(),
            prop.nb.upper(),
            opt_tol,
        ) {
            self.stats.rcf_refusals += 1;
            return Ok(());
        }
        self.node_cert = Some(self.cert.bound());
        let moved = self.cert.fix(&mut prop.nb, self.cutoff_key, tol)?;
        if moved == 0 {
            return Ok(());
        }
        self.stats.rcf_tightenings += moved;
        if propagates {
            let before = prop.nb.tightenings;
            let before_lex = prop.lexred_tightenings();
            let shared: &'s Shared<'a> = self.shared;
            let rows = shared.row_view(base);
            prop.propagate(base, tol, prop_work(NODE_PROP_PASSES, rows.nnz()))?;
            self.stats.prop_tightenings += prop.nb.tightenings - before;
            self.stats.lexred_tightenings += prop.lexred_tightenings() - before_lex;
        }
        trail.truncate(own_from);
        prop.own_tightenings(trail);
        Ok(())
    }

    /// Certify the root LP's duals over the root box and publish the certificate: every racer
    /// derives the global bounds it implies from it ([`refresh_root_fixes`](Self::refresh_root_fixes)).
    fn certify_root(&mut self, root: &LpSolution) {
        let relax = self.relax();
        let mut cert = Certificate::new();
        if cert.certify(
            relax,
            self.dir,
            &root.row_duals,
            &root.x,
            &relax.col_lower,
            &relax.col_upper,
            self.lp_opts.optimality_tol,
        ) {
            self.shared.set_root_certificate(cert);
        } else {
            self.stats.rcf_refusals += 1;
        }
    }

    /// Re-derive the global bounds the root certificate implies, when the cutoff improved since
    /// this racer last derived them. The derivation runs once per incumbent improvement, not per
    /// node.
    fn refresh_root_fixes(&mut self) {
        if self.cutoff_key >= self.root_fix_key {
            return;
        }
        let shared: &'s Shared<'a> = self.shared;
        let Some(cert) = shared.root_certificate() else {
            return;
        };
        self.root_fix_key = self.cutoff_key;
        let relax = self.relax();
        let tol = self.tolerances();
        let nb = self.root_box.get_or_insert_with(|| NodeBox::new(relax));
        nb.load(&[]);
        self.root_fixes.clear();
        // An empty root box means nothing anywhere beats the incumbent; every node's own bound
        // shows that, so no global bound is kept.
        if cert.fix(nb, self.cutoff_key, tol).is_ok() {
            nb.own_tightenings(&mut self.root_fixes);
        }
        self.stats.rcf_root_tightenings = self.root_fixes.len() as u64;
    }

    /// Record node `id`'s own tightenings `own` as its chain, when it has both. A chain the
    /// tree cannot make room for is left out, which loses no point (the subtree is searched over
    /// a larger box), and the racer stops at its next loop top ([`Tree::starved`]).
    fn attach_chain(&mut self, id: Option<NodeId>, own: &[(usize, f64, f64)]) {
        if let Some(id) = id
            && !own.is_empty()
            && self.tree.attach_chain(id, own)
        {
            self.stats.chain_entries += own.len() as u64;
        }
    }

    /// Read the process's memory, and schedule the next reading. `true` at the limit. The reading
    /// asks for room for this racer's tree to grow before its next one; memory at the soft
    /// threshold makes new children store no basis ([`Shared::check_memory`]).
    fn memory_full(&mut self) -> bool {
        let every = self.shared.memory_every();
        self.next_memory_check = self.nodes + every;
        // At most two children per solved node until the next reading, and the chain recording a
        // node's own tightenings (the mean so far stands in for the next nodes').
        let stores = usize::try_from(2 * every).unwrap_or(usize::MAX);
        let per_node = self.stats.chain_entries.div_ceil(self.nodes.max(1));
        let entries = usize::try_from(per_node * every).unwrap_or(usize::MAX);
        self.stats.tree_peak = self.stats.tree_peak.max(self.tree.memory());
        let (pressure, load) = self
            .shared
            .check_memory(self.tree.growth_bytes(stores, entries));
        match pressure {
            Pressure::Spill | Pressure::Full if self.spills() => {
                let full = pressure == Pressure::Full;
                let moved = self.spill_out(full.then_some(load));
                // Past the hard share spilling has not held the process: stop as without it.
                full && (!moved || load >= SPILL_HARD)
            }
            _ => pressure == Pressure::Full,
        }
    }

    /// Whether this racer donates open nodes to the pool under memory pressure: the option is on
    /// and the search is not a sub-MIP.
    fn spills(&self) -> bool {
        self.opts.spill && !self.shared.nested()
    }

    /// Donate this racer's worst open nodes to the pool once its tree has grown to its mark
    /// ([`Racer::spill_mark`]), down to [`SPILL_LOW_WATER`] of it. The first reading at the spill
    /// threshold sets the mark to the tree's size. A reading at the limit (`full`, the share of
    /// the limit read) that is higher than this racer's last one at the limit lowers the mark to
    /// that share of the tree. The racer encodes each batch and hands it over without waiting;
    /// the pool decides what goes to disk. Returns `false` only when a batch could not be encoded,
    /// which at the limit stops the search as without spilling.
    ///
    /// The process's resident set does not fall after a spill: the allocator keeps the freed
    /// memory and the tree reuses it. So a reading at the limit that has not grown since the last
    /// one says the process is holding, not growing, and the mark stays. One that has grown lowers
    /// every racer's mark at its own reading, so the trees shrink until the process stops growing.
    /// A racer whose frontier is down to its best [`SPILL_KEEP`] nodes has nothing to give.
    fn spill_out(&mut self, full: Option<f64>) -> bool {
        let bytes = self.tree.memory().bytes;
        match full {
            Some(load) => {
                if load > self.spill_full_load {
                    let base = if self.spill_mark == 0 {
                        bytes
                    } else {
                        self.spill_mark.min(bytes)
                    };
                    self.spill_mark = mul_ratio(base, SPILL_LOW_WATER).max(1);
                }
                self.spill_full_load = load;
            }
            None if self.spill_mark == 0 => self.spill_mark = bytes.max(1),
            None => {}
        }
        if bytes < self.spill_mark {
            return true;
        }
        let target = mul_ratio(self.spill_mark, SPILL_LOW_WATER);
        let open = self.tree.open_len();
        if open <= SPILL_KEEP {
            return true;
        }
        // Each open node stands for its share of the tree: its entry, its node, its part of the
        // ancestors and chains it alone keeps alive.
        let per_open = (bytes / open as u64).max(1);
        let excess = usize::try_from((bytes - target) / per_open).unwrap_or(usize::MAX);
        let keep = open.saturating_sub(excess).max(SPILL_KEEP);
        let ids = self.tree.drain_worst(keep);
        let segment = spill_segment_len(self.spill_mark - target, per_open);
        // Bound-contiguous batches, best first: a batch is taken back whole. A batch whose buffer
        // the system refuses is split in halves, best half first, down to the smallest segment:
        // at the limit a request of tens of megabytes is refused where its halves still fit.
        let mut start = 0;
        let mut len = segment.min(ids.len());
        while start < ids.len() {
            let leaves = &ids[start..start + len];
            match Batch::encode(&self.tree, leaves) {
                Ok(Some(batch)) => {
                    let open = batch.open();
                    if self.shared.donate_batch(batch).is_err() {
                        // The pool's disk is behind: keep these nodes and the rest, and race on.
                        // The next reading tries again; 110 % of the limit still stops the search.
                        self.spill.refused += 1;
                        for &id in &ids[start..] {
                            self.tree.enqueue(id);
                        }
                        self.tree.compact_chains();
                        return true;
                    }
                    self.spill.spilled += open;
                    self.spill.handed += 1;
                    for &id in leaves {
                        let _ = self.tree.take_basis(id);
                        self.tree.close(id);
                    }
                }
                Ok(None) => {}
                Err(_) if len > SPILL_SEGMENT_MIN => {
                    self.spill.split += 1;
                    len = len.div_ceil(2);
                    continue;
                }
                Err(_) => {
                    // No memory even for the smallest batch's bytes (or a broken forest): keep
                    // these nodes and the rest. At the limit this stops the search; below it the
                    // next reading tries again.
                    self.spill.errors += 1;
                    for &id in &ids[start..] {
                        self.tree.enqueue(id);
                    }
                    self.tree.compact_chains();
                    return false;
                }
            }
            // A split holds for the rest of this spill: memory does not come back between batches.
            start += len;
            len = len.min(ids.len() - start);
        }
        // The donated nodes' chains are garbage now: make their room the next chains'.
        self.tree.compact_chains();
        true
    }

    /// Take `batch` from the pool into this racer's tree: its open nodes below the cutoff are
    /// enqueued, the rest pruned. A parked tree replaces an empty one as it is, bases and all; a
    /// batch that does not decode, or that there is no memory to decode, stops the search as at
    /// the memory limit, since its nodes cannot be searched ([`Racer::lose`]).
    fn absorb_batch(&mut self, batch: Batch) {
        let empty = self.tree.memory().nodes == 0 && self.plunge.is_none();
        let best = batch.best();
        let bytes = match batch {
            Batch::Tree { tree, open, .. } if empty => {
                self.tree = *tree;
                self.cut_again = None;
                self.spill.read_back += open;
                return;
            }
            other => match other.into_bytes() {
                Ok(b) => b,
                Err(_) => return self.lose(best),
            },
        };
        match self
            .tree
            .read_forest(&mut bytes.as_slice(), self.cutoff_key)
        {
            Ok((kept, pruned)) => {
                self.spill.read_back += kept;
                self.spill.pruned += pruned;
            }
            Err(_) => self.lose(best),
        }
    }

    /// Open nodes this racer took from the pool, the best at bound key `best`, did not all reach
    /// its tree. They cannot be searched, so the search stops as at the memory limit, and the
    /// bound this racer reports from here on is no better than theirs.
    fn lose(&mut self, best: f64) {
        self.spill.errors += 1;
        self.lost_key = self.lost_key.min(best);
        self.shared.halt(Halt::Memory);
    }

    /// Take the pool's best batch when its best bound beats this racer's frontier by more than
    /// bound noise ([`prune::better_than`]), or the frontier is empty: the best open work in the
    /// search does not wait in the pool while the racers search worse nodes. A racer still above
    /// its spill's low water takes one only with an empty frontier ([`Racer::holds_its_spill`]).
    /// One relaxed load when the pool holds nothing better.
    fn pull_batch(&mut self) {
        let frontier = self.tree.best_open_bound().unwrap_or(f64::INFINITY);
        // Better by more than bound noise: a batch whose best bound ties the frontier holds no
        // better work, and under memory pressure taking it back undoes the spill that made it.
        let below = prune::better_than(frontier);
        if self.shared.l1_best_key() < below
            && !self.holds_its_spill(frontier)
            && let Some(batch) = self.shared.take_batch(self.me, below)
        {
            self.absorb_batch(batch);
        }
    }

    /// Whether this racer, with `frontier` as its best open bound, leaves the pool's batches
    /// where they are: it has spilled (it has a mark), its tree is still at or above its low
    /// water, and it has open nodes of its own. Decoding a batch at the limit can find no memory
    /// for its nodes, which are then lost to the search, and the batch came from a spill that
    /// tree's growth called for. With an empty frontier it takes a batch as before.
    fn holds_its_spill(&self, frontier: f64) -> bool {
        frontier.is_finite()
            && self.spill_mark > 0
            && self.tree.memory().bytes >= mul_ratio(self.spill_mark, SPILL_LOW_WATER)
    }

    /// The most promising open node: from the frontier, after taking the pool's best batch when
    /// it beats the frontier ([`Racer::pull_batch`]).
    fn next_open(&mut self) -> Option<NodeId> {
        self.pull_batch();
        self.tree.pop_best()
    }

    /// This racer's own nodes are spent: with one racer the proof is closed; with several, wait
    /// for a donated node, or for the search to halt.
    fn find_work(&mut self) -> Result<NodeId, Stop> {
        if self.shared.racers() == 1 {
            // The pool's batches are this racer's too: the proof closes once they are spent. A
            // batch on disk is read back by the pool's thread; with nothing else to do the racer
            // waits for it.
            while self.shared.l1_holds_batches() {
                if self.shared.halted() {
                    return Err(Stop::Halted);
                }
                if let Some(batch) = self.shared.take_batch(self.me, f64::INFINITY) {
                    self.absorb_batch(batch);
                    if let Some(id) = self.tree.pop_best() {
                        return Ok(id);
                    }
                } else {
                    std::thread::sleep(L1_WAIT);
                }
            }
            return Err(Stop::Proven); // frontier and pool empty — proof closed
        }
        loop {
            #[cfg(feature = "stats")]
            let began = Instant::now();
            let work = self.shared.wait_for_work(self.me);
            #[cfg(feature = "stats")]
            let began = {
                self.stats.idle_secs += began.elapsed().as_secs_f64();
                Instant::now()
            };
            match work {
                Some(Work::Node(d)) => {
                    return Ok(self.tree.adopt(
                        &d.trail,
                        &d.branchings,
                        d.step,
                        d.bound_key,
                        d.depth,
                        d.basis,
                    ));
                }
                Some(Work::Tree(tree)) => {
                    self.tree = *tree;
                    self.cut_again = None;
                    if let Some(id) = self.next_open() {
                        return Ok(id);
                    }
                }
                Some(Work::Batch(batch)) => {
                    self.absorb_batch(batch);
                    // Every node of it may be pruned by the cutoff: then wait again.
                    if let Some(id) = self.tree.pop_best() {
                        return Ok(id);
                    }
                }
                Some(Work::Probe(claimed)) => self.help_probe(*claimed),
                Some(Work::Heur(job)) => {
                    self.run_job(&job);
                    self.shared.end_job();
                    #[cfg(feature = "stats")]
                    {
                        self.stats.heur_secs += began.elapsed().as_secs_f64();
                    }
                }
                Some(Work::Start) => {
                    // As on a dedicated worker: Local-MIP first, from every column's bound nearest
                    // zero; then a jump run that ends without a point starts again from a new seed
                    // while nothing else waits.
                    if self.opts.local_mip {
                        self.pool_local_mip();
                    }
                    if self.opts.feasibility_jump {
                        self.feasibility_jump(true);
                    }
                    if self.opts.tempering && tempering::applies(self.lp) {
                        self.tempering();
                    }
                    self.shared.end_start();
                    #[cfg(feature = "stats")]
                    {
                        self.stats.heur_secs += began.elapsed().as_secs_f64();
                    }
                    // The racer that ran the start work stays on as the pool's standing member,
                    // as the dedicated worker it stands in for would.
                    if self.shared.join_pool_standing() {
                        self.stats.heur_pool_joins += 1;
                        self.shared.pool_member_empty(true);
                        self.work_pool(true);
                        if let Some(id) = self.next_open() {
                            return Ok(id);
                        }
                    }
                }
                None => return Err(Stop::Halted),
            }
        }
    }

    /// Solve a child LP the root's branching posted, from the root's basis on this racer's
    /// strong-branching handle, and record how it ended.
    fn help_probe(&mut self, claimed: Claimed) {
        let Claimed {
            ticket,
            index,
            task,
            opts,
        } = claimed;
        let outcome = match self.shared.root_basis() {
            _ if task.lo > task.hi => ProbeOutcome::empty(),
            Some(basis) => {
                let change = [(task.col, task.lo, task.hi)];
                let warm = WarmStart {
                    basis,
                    bound_changes: &change,
                };
                // The root's basis is over the root's relaxation, so the child is too; a handle
                // that held a later version starts over.
                if self.live.is_some() {
                    self.sb_handle.clear();
                }
                let root_relax = self.shared.root_relaxation(self.lp);
                let child = self.sb_handle.reoptimize(root_relax, &warm, &opts);
                let outcome = ProbeOutcome::of(&child);
                if outcome.failed() {
                    self.sb_handle.clear();
                }
                self.stats.sb_probes += 1;
                self.stats.sb_helped_probes += 1;
                self.stats.sb_iters += outcome.iters;
                self.stats.lp_iters += outcome.iters;
                self.stats.lp_refactorizes += outcome.refactorizes;
                outcome
            }
            // No root basis to start from: an outcome the brancher reads as no answer.
            None => ProbeOutcome {
                status: LpStatus::IterationLimit,
                stop_reason: StopReason::SingularBasis,
                ..ProbeOutcome::empty()
            },
        };
        self.shared.finish(ticket, index, outcome);
    }

    /// Park this racer's whole tree, the plunge target enqueued, in the node pool as one item for
    /// any racer to take: the racer leaves for the heuristics worker pool and holds nothing while
    /// it is away. No node is unpacked.
    fn hand_over_tree(&mut self) {
        if let Some(id) = self.plunge.take() {
            self.tree.enqueue(id);
        }
        self.cut_again = None;
        self.shared.park_tree(std::mem::take(&mut self.tree));
        self.shared.publish_open(self.me, f64::INFINITY, 0);
    }

    /// Hand an idle racer work: this racer's most promising open node, with its basis. The plunge
    /// target stays, and a racer never gives away its last node.
    /// A racer waits for work: hand it some. With the exchange ([`Options::exchange_interval_secs`])
    /// a racer with nodes to spare gives the pool a batch from the middle of its frontier, at most
    /// once per interval; between batches, or with too few nodes for one, its most promising
    /// node, so a waiting racer never waits out the interval.
    fn feed_waiting(&mut self) {
        if self.opts.exchange_interval_secs > 0.0 {
            let now = Instant::now();
            if now >= self.next_exchange {
                self.next_exchange =
                    now + Duration::from_secs_f64(self.opts.exchange_interval_secs);
                if self.exchange_out() {
                    return;
                }
            }
        }
        self.donate();
    }

    /// Give the pool a batch of [`Options::exchange_batch`] open nodes from the middle of this
    /// racer's frontier: drawn at random from the ranks between the best quarter and the worst
    /// third, so the racer keeps its most promising nodes and the pool does not fill with
    /// hopeless ones. `false` when the frontier holds fewer than four batches, or the batch does
    /// not encode; the frontier is then as it was. One pool lock, no file.
    fn exchange_out(&mut self) -> bool {
        let size = self.opts.exchange_batch.max(1);
        let open = self.tree.open_len();
        if open < 4 * size {
            return false;
        }
        // Ranks open/4.. in order, best first.
        let below = self.tree.drain_worst(open / 4);
        let span = (below.len() * 2 / 3).max(size).min(below.len());
        let mut picks: Vec<usize> = (0..span).collect();
        for k in 0..size {
            let r = k + (self.exchange_rand() % (span - k) as u64) as usize;
            picks.swap(k, r);
        }
        let mut chosen: Vec<usize> = picks[..size].to_vec();
        chosen.sort_unstable();
        let leaves: Vec<NodeId> = chosen.iter().map(|&k| below[k]).collect();
        match Batch::encode(&self.tree, &leaves) {
            Ok(Some(batch)) => {
                self.shared.push_batch(batch);
                for &id in &leaves {
                    let _ = self.tree.take_basis(id);
                    self.tree.close(id);
                }
                let mut given = chosen.into_iter().peekable();
                for (k, &id) in below.iter().enumerate() {
                    if given.peek() == Some(&k) {
                        given.next();
                    } else {
                        self.tree.enqueue(id);
                    }
                }
                self.stats.exchanged += size as u64;
                true
            }
            _ => {
                for &id in &below {
                    self.tree.enqueue(id);
                }
                false
            }
        }
    }

    /// The exchange's next draw (xorshift64).
    fn exchange_rand(&mut self) -> u64 {
        let mut x = self.exchange_rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.exchange_rng = x;
        x
    }

    fn donate(&mut self) {
        if self.plunge.is_none() && self.tree.open_len() < 2 {
            return;
        }
        let Some(id) = self.tree.pop_best() else {
            return;
        };
        let (step, bound_key, depth) = {
            let n = self.tree.node(id);
            (n.step(), n.bound_key, n.depth)
        };
        if bound_key >= self.cutoff_key {
            self.tree.close(id);
            return; // hopeless: pruned here rather than shipped
        }
        let (trail, branchings) = self.tree.trail_and_branchings(id);
        let basis = self.tree.take_basis(id);
        self.tree.close(id);
        self.shared.donate(Donated {
            trail,
            branchings,
            step,
            bound_key,
            depth,
            basis,
        });
    }

    /// Dispatch one OPTIMAL node LP, solved under the bound changes `trail` (the node's own
    /// propagated tightenings, `own`, at its end): prune on bound, else incumbent-or-branch;
    /// `own` is recorded above the node's children when it branches. `Some(stop)` bubbles a
    /// budget stop discovered here; `None` = keep looping.
    fn process_solved(
        &mut self,
        id: Option<NodeId>,
        depth: u32,
        trail: &[(usize, f64, f64)],
        sol: &LpSolution,
        own: &[(usize, f64, f64)],
    ) -> Option<Stop> {
        // The rows added below the root, and the root's pool when it joined the tree as live
        // rows, are aged on this node's basis ([`Options::node_cut_age`],
        // [`Options::root_cut_age`]): the binding ones are marked, and those no node LP has had
        // binding for their age leave the relaxation.
        if let Some(age) = self.live_row_age()
            && id.is_some()
            && self.path.is_none()
            && let Some(version) = self.live
        {
            let first = version.lp.num_cols() + self.base().num_rows();
            if sol.var_status.len() == version.lp.num_cols() + version.lp.num_rows() {
                self.shared
                    .age_live_rows(self.base(), version, &sol.var_status[first..], age);
            }
        }
        let bound_key = self.certified_bound(id, sol);
        // On a search path ([`Options::root_cut_path_age`]): pool rows the point violates come
        // back and the node is solved again with them; otherwise the path's rows age and the
        // children's version is chosen.
        if self.path_step(id, depth, sol, own, bound_key) {
            return None;
        }
        if bound_key >= self.cutoff_key {
            // The node's own (tighter) bound is hopeless — prune, don't branch, and learn from
            // its duals.
            if id.is_some() {
                self.learn_conflict(sol);
            }
            return None;
        }
        // Reduced-cost fixing bounds columns after the node's LP solved, and what propagation
        // derives from those bounds need not hold at the LP point: an indicator's slack is fixed at
        // zero once its switch is fixed on. Branching reads the point, so a node whose own bounds
        // cut its point off is solved again over its box, as its only child.
        let tol = self.opts.feas_tol;
        if let Some(&(col, lo, hi)) = own
            .iter()
            .find(|&&(j, lo, hi)| sol.x[j] < lo - tol || sol.x[j] > hi + tol)
        {
            self.resolve_as_child(id, depth, sol, own, bound_key, col, lo, hi);
            return None;
        }
        // The plugins' separators, at the nodes they asked for, before branching spends its
        // effort: rows they write that cut the point off join every racer's relaxation, and the
        // node is solved again over them.
        if !self.opts.separators.is_empty() && self.separate_node(id, sol) {
            let rounds = self
                .cut_again
                .filter(|c| Some(c.0) == id)
                .map_or(0, |c| c.1);
            let again = self.solve_again(id, depth, sol, own, bound_key);
            self.cut_again = Some((again, rounds + 1));
            return None;
        }
        // einheit's own separators below the root, at the nodes taken from the frontier: the
        // cuts that raise the node's bound join every racer's relaxation, and the node is solved
        // again over them.
        if self.node_cuts_due(id) && self.separate_own(id, depth, trail, sol, own, bound_key) {
            return None;
        }

        let incumbent = if self.shared.keeps_search_point() {
            self.incumbent_point()
        } else {
            None
        };
        let mut points = Vec::new();
        let branching = {
            self.node_opts.time_limit = self.remaining().map(|r| r.max(0.0));
            let solved = self.nodes.max(1) as f64;
            // The racer's LP work outside strong branching; a helper never solved the root, so it
            // counts the lead's.
            let own_lp_iters = self.stats.lp_iters - self.stats.sb_iters;
            let lp_iters = own_lp_iters
                + if self.lead() {
                    0
                } else {
                    self.shared.root_lp_iters()
                };
            // The search's ledger takes what this racer's other LPs took since its last
            // branching; the lead's hold the root's.
            self.probe_ledger
                .add_lp(own_lp_iters.saturating_sub(self.ledger_lp_iters));
            self.ledger_lp_iters = own_lp_iters;
            let mut node = NodeView {
                lp: self.relax(),
                bounds: trail,
                sol,
                dir: self.dir,
                cutoff_key: self.cutoff_key,
                int_tol: self.opts.int_tol,
                opts: &self.node_opts,
                deadline: self
                    .remaining()
                    .and_then(|r| crate::lp::deadline::after(Instant::now(), r)),
                mean_lp_iters: (self.stats.lp_iters - self.stats.sb_iters) as f64 / solved,
                lp_iters,
                handle: &mut self.sb_handle,
                probes: 0,
                probe_iters: 0,
                probe_refactorizes: 0,
                helpers: if self.opts.strong_branching_parallel_root
                    && trail.is_empty()
                    && self.shared.racers() > 1
                {
                    Some(self.shared as &dyn ProbeHelpers)
                } else {
                    None
                },
                depth,
                incumbent: incumbent.as_ref().map(|(x, o)| (x.as_slice(), *o)),
                points: Some(&mut points),
                history: Some(&self.history),
                ledger: Some(&self.probe_ledger),
            };
            let branching = self.brancher.branch(&mut node);
            self.stats.sb_probes += node.probes;
            self.stats.sb_iters += node.probe_iters;
            self.stats.lp_iters += node.probe_iters;
            self.stats.lp_refactorizes += node.probe_refactorizes;
            branching
        };
        if !points.is_empty() {
            let who = self.brancher.credit();
            self.offered
                .extend(points.into_iter().map(|p| (p, who.clone())));
        }
        // An integral point that switches on an indicator whose row it breaks is split on that
        // indicator's column while the node leaves it open; one it cannot split falls to the
        // verification below, which carries the point to the original model and leaves the node
        // unresolved when it fails there.
        let branching = match (branching, self.shared.sides()) {
            (Branching::Integral, Some(sides)) => {
                let relax = self.relax();
                let bounds_of = |j: usize| {
                    trail
                        .iter()
                        .rev()
                        .find(|t| t.0 == j)
                        .map_or((relax.col_lower[j], relax.col_upper[j]), |t| (t.1, t.2))
                };
                match sides.violation(&sol.x, bounds_of, self.opts.int_tol, self.opts.feas_tol) {
                    Some((z, true)) => {
                        self.stats.indicator_branches += 1;
                        Branching::Indicator { col: z }
                    }
                    _ => Branching::Integral,
                }
            }
            (branching, _) => branching,
        };
        let learn = !matches!(branching, Branching::Indicator { .. });
        if matches!(branching, Branching::On { .. }) {
            if self.queues_heuristics() && self.shared.queue_by_value() {
                // A racer posts a branching's point when it is likely enough to find
                // ([`Options::heuristic_queue_post_min_value`]), worth that likelihood: the queue keeps the most
                // valuable and drops the rest ([`ValueQueue`]).
                let (value, features) =
                    self.node_job_value(bound_key, &sol.x, schedule::SUB_MIP, depth);
                if value >= self.shared.min_job_value() {
                    self.shared.try_post(value, || HeurJob {
                        depth: 0,
                        basis: Vec::new(),
                        x: sol.x.clone(),
                        root: false,
                        root_lp_iters: 0,
                        plugin: None,
                        bounds: Vec::new(),
                        features,
                    });
                }
            } else if self.queues_heuristics()
                && self.shared.queue_wants_job()
                && self.shared.node_jobs_wanted()
                && self.shared.ledger().allows(schedule::SUB_MIP)
                && self.shared.node_job_novel()
                && self.node_job_promising(bound_key)
            {
                self.shared.try_post(f64::INFINITY, || HeurJob {
                    depth: 0,
                    basis: Vec::new(),
                    x: sol.x.clone(),
                    root: false,
                    root_lp_iters: 0,
                    plugin: None,
                    bounds: Vec::new(),
                    features: JobFeatures::default(),
                });
            } else if let Some(local) = self.local.as_mut().filter(|l| l.job.is_none()) {
                local.job = Some(HeurJob {
                    depth: 0,
                    basis: Vec::new(),
                    x: sol.x.clone(),
                    root: false,
                    root_lp_iters: 0,
                    plugin: None,
                    bounds: Vec::new(),
                    features: JobFeatures::default(),
                });
            }
        }
        let (col, val, keep) = match branching {
            Branching::On { col, val } => (col, val, None),
            Branching::OneSide { col, val, keep } => (col, val, Some(keep)),
            // Split the binary column at 0 and 1.
            Branching::Indicator { col } => (col, 0.5, None),
            // Both children of a column are empty: nothing better than the incumbent lies here.
            Branching::Prune => return None,
            Branching::Integral => {
                // Verify against the ORIGINAL model before it may cut anything.
                match incumbent::verify(self.lp, &sol.x, self.opts.int_tol, self.opts.feas_tol) {
                    Some(inc) => {
                        // The point is this node's optimum on the searched model. When it cannot
                        // be carried to the original, the node closes without it and is left
                        // unresolved: no proof is claimed past a point that was never verified.
                        match self.offer_incumbent(inc, Found::Leaf) {
                            Offer::Taken { .. } => {}
                            Offer::Unverifiable => self.leave_unresolved(bound_key),
                            // Lazy rows cut the point off: the node is solved again over them.
                            Offer::Cut => {
                                self.solve_again(id, depth, sol, own, bound_key);
                            }
                        }
                        return None;
                    }
                    None => {
                        self.stats.failed_verifications += 1;
                        // The point is integral only within the tolerance: its integer columns,
                        // snapped, violate the model. Its subtree still holds every integer point
                        // below the node, so the node is split, never closed.
                        match unverified_split(self.relax(), trail, &sol.x) {
                            Some((col, val)) => (col, val, None),
                            None => {
                                if self.resolve_fixed(trail, sol) {
                                    let _ = self.solve_again(id, depth, sol, own, bound_key);
                                }
                                return None;
                            }
                        }
                    }
                }
            }
        };

        // The node's own propagated tightenings hold in its whole subtree: its chain records them,
        // and the children's trails read them after its own delta.
        self.attach_chain(id, own);
        let parent = id;
        // Branch col at val: children take the floor/ceil halves of its effective node domain.
        let relax = self.relax();
        let (eff_lo, eff_hi) = match parent {
            Some(p) => {
                self.tree
                    .effective_bounds(p, col, relax.col_lower[col], relax.col_upper[col])
            }
            None => (relax.col_lower[col], relax.col_upper[col]),
        };
        let (fl, ce) = (val.floor(), val.ceil());
        debug_assert!(ce > fl, "brancher returned a non-fractional value");
        let col32 = u32::try_from(col).expect("column index outgrew u32");

        // An empty half is simply not created: its integer domain is empty, or the brancher proved
        // it holds nothing better than the incumbent.
        let down_ok = fl >= eff_lo && keep != Some(BranchDir::Up);
        let up_ok = ce <= eff_hi && keep != Some(BranchDir::Down);
        // Plunge toward the rounding side of the fractional value (warm-start locality).
        let down_first = val - fl < 0.5;

        // The branch signals for pseudocost learning: rounding distance each side moves; none for
        // an indicator's split.
        let down_step = BranchStep {
            up: false,
            frac_dist: if learn { (val - fl) as f32 } else { 0.0 },
        };
        let up_step = BranchStep {
            up: true,
            frac_dist: if learn { (ce - val) as f32 } else { 0.0 },
        };
        // One packed copy of the parent's basis, shared by both children (each reads it once,
        // when it is picked up) — or none once memory is tight: the children then warm-start
        // from the root's basis.
        let basis: Basis = if self.shared.memory_tight() {
            None
        } else {
            Some(Arc::new(self.pack_basis(&sol.var_status)))
        };
        let mut mk = |lo: f64, hi: f64, step: BranchStep, plunged: bool| {
            let basis = basis.clone();
            if plunged {
                let nid = self
                    .tree
                    .store(parent, col32, lo, hi, step, bound_key, depth + 1, basis);
                self.plunge = Some(nid);
            } else {
                self.tree
                    .push(parent, col32, lo, hi, step, bound_key, depth + 1, basis);
            }
        };
        match (down_ok, up_ok) {
            (true, true) => {
                // Sibling first so the plunge target is stored (and dived into) second… order is
                // irrelevant to correctness; ids stay allocation-ordered for determinism.
                mk(eff_lo, fl, down_step, down_first);
                mk(ce, eff_hi, up_step, !down_first);
            }
            (true, false) => mk(eff_lo, fl, down_step, true),
            (false, true) => mk(ce, eff_hi, up_step, true),
            // Both halves empty: no integer value exists in the domain — integer-infeasible node.
            (false, false) => {}
        }
        #[cfg(test)]
        if id.is_some() && !own.is_empty() {
            self.chained_children += u64::from(down_ok) + u64::from(up_ok);
        }
        None
    }

    /// A node whose own bounds cut off its LP point (`col` moved to `lo..=hi`): it keeps the bounds
    /// in a chain, as a branched node does, and gets one child over the same box, which the search
    /// solves like any other. The child warm-starts from the node's basis, which stays dual
    /// feasible under bound changes.
    #[allow(clippy::too_many_arguments)]
    fn resolve_as_child(
        &mut self,
        id: Option<NodeId>,
        depth: u32,
        sol: &LpSolution,
        own: &[(usize, f64, f64)],
        bound_key: f64,
        col: usize,
        lo: f64,
        hi: f64,
    ) {
        self.attach_chain(id, own);
        let parent = id;
        let basis: Basis = if self.shared.memory_tight() {
            None
        } else {
            Some(Arc::new(self.pack_basis(&sol.var_status)))
        };
        let col32 = u32::try_from(col).expect("column index outgrew u32");
        // A re-solve moves no rounding distance: it teaches the pseudocosts nothing.
        let step = BranchStep {
            up: false,
            frac_dist: 0.0,
        };
        let nid = self
            .tree
            .store(parent, col32, lo, hi, step, bound_key, depth + 1, basis);
        self.plunge = Some(nid);
        self.stats.node_resolves += 1;
    }

    /// Call the plugins' separators due at this node on its point: those whose `node_every`
    /// divides the racer's node count, while the node has been separated fewer than
    /// [`NODE_CUT_ROUNDS`] times in a row. The rows go through the cut manager's selection, as
    /// the root's do; a row the incumbent violates is refused and withdraws the claim of a proof.
    /// `true` when rows joined the relaxation.
    fn separate_node(&mut self, id: Option<NodeId>, sol: &LpSolution) -> bool {
        let rounds = self
            .cut_again
            .filter(|c| Some(c.0) == id)
            .map_or(0, |c| c.1);
        if rounds >= NODE_CUT_ROUNDS {
            return false;
        }
        let opts: &'a Options = self.opts;
        let nodes = self.nodes;
        let due = |s: &&Separator| s.node_every() > 0 && nodes.is_multiple_of(s.node_every());
        if !opts.separators.iter().any(|s| due(&s)) {
            return false;
        }
        // Only a fractional point is separated: an integral one goes to the incumbent's checks.
        if MostFractional
            .select(self.relax(), &sol.x, self.opts.int_tol)
            .is_none()
        {
            return false;
        }
        let incumbent = self.incumbent_point();
        let mut rows: Vec<Cut> = Vec::new();
        let mut source: Vec<usize> = Vec::new();
        for (i, sep) in opts.separators.iter().enumerate().filter(|(_, s)| due(s)) {
            let start = rows.len();
            let mut points = Vec::new();
            let mut call = Call {
                lp: self.relax(),
                incumbent: incumbent.as_ref().map(|(x, o)| (x.as_slice(), *o)),
                remaining: self.remaining(),
                racer: self.me,
                nodes: self.shared.nodes(),
                points: &mut points,
                lp_service: None,
                lp_iters: 0,
                node_depth: 0,
                node_bounds: &[],
            };
            if let Err(why) = sep.separate(&mut call, &sol.x, &mut rows, None) {
                crate::mip::reporter::note!("einheit mip: {why}");
            }
            let who = sep.credit();
            self.offered
                .extend(points.into_iter().map(|p| (p, who.clone())));
            if let Some((x, _)) = &incumbent
                && refuse_violated(&mut rows, start, x, self.opts.feas_tol)
                && let Some(who) = &who
            {
                self.shared.withdraw_proof(who);
            }
            source.resize(rows.len(), i);
        }
        let manager = self.opts.cut_selection.params(self.opts.root_cut_per_round);
        let accepted = cuts::select_indices(&rows, self.relax(), &sol.x, &manager);
        if accepted.is_empty() {
            return false;
        }
        let chosen: Vec<Cut> = accepted.iter().map(|&k| rows[k].clone()).collect();
        for (i, sep) in opts.separators.iter().enumerate() {
            let theirs: Vec<Cut> = accepted
                .iter()
                .filter(|&&k| source[k] == i)
                .map(|&k| rows[k].clone())
                .collect();
            if let Some(who) = sep.credit() {
                self.shared.trust(&who, &theirs);
            }
        }
        self.stats.node_cuts += chosen.len() as u64;
        self.shared.add_live_rows(self.base(), &chosen, 0);
        true
    }

    /// Whether einheit's own separators run at the node in hand ([`Options::node_cut_every`]):
    /// a node below the root, taken from the frontier, at a multiple of the racer's gap among
    /// such nodes (`node_cut_every`, longer while its loops add no row under
    /// [`Options::node_cut_backoff`]), while the rows added after the root are under their budget
    /// ([`Options::node_cut_rows_share`]), memory is not tight, and the relaxation's versions hold less
    /// than their share of it: each batch of rows is a copy of the relaxation that lives until
    /// the search ends.
    fn node_cuts_due(&self, id: Option<NodeId>) -> bool {
        let every = self.opts.node_cut_every;
        every > 0
            && self.opts.root_cuts
            && id.is_some()
            && self.from_frontier
            && self.frontier_nodes.is_multiple_of(self.node_cut_gap)
            && !self.shared.memory_tight()
            && self.shared.live_room()
            && ((self.shared.live_rows() - self.shared.root_rows()) as f64)
                < self.opts.node_cut_rows_share * self.lp.num_rows() as f64
    }

    /// einheit's own separators at a node below the root ([`Options::node_cut_every`]): the cut
    /// loop from the node's solution `sol` under the node's bounds `trail`, at most
    /// [`Options::node_cut_rounds`] rounds, with the families the root's loop runs on the
    /// relaxation's rows: c-MIR and its covers, aggregated c-MIR, and zero-half cuts.
    ///
    /// Every cut is derived over the relaxation's own bounds, so it holds at every node; the
    /// node's bounds enter only the loop's re-solves. GMI cuts are left out for their cost, not
    /// their validity: a tableau row is an identity for every point whatever basis gave its
    /// multipliers, and its variables are complemented at the relaxation's bounds, so a GMI cut
    /// from a node's basis holds everywhere too; but its exact derivation is most of a round's
    /// time, and at nodes it bought no bound for it. When the loop raised the node's bound, the
    /// cuts binding at its end join every racer's relaxation and the node is solved again over
    /// them, as [`solve_again`](Self::solve_again) stores it: from the loop's last basis when no
    /// other racer added rows meanwhile, else from the node's own. `true` when rows joined.
    fn separate_own(
        &mut self,
        id: Option<NodeId>,
        depth: u32,
        trail: &[(usize, f64, f64)],
        sol: &LpSolution,
        own: &[(usize, f64, f64)],
        bound_key: f64,
    ) -> bool {
        let model = self.relax();
        // Only a fractional point is separated: an integral one goes to the incumbent's checks.
        if MostFractional
            .select(model, &sol.x, self.opts.int_tol)
            .is_none()
        {
            return false;
        }
        let stops = &self.opts.root_cut_stops;
        let params = RootCutParams {
            max_rounds: self.opts.node_cut_rounds,
            tailoff: stops.tailoff,
            int_tol: self.opts.int_tol,
            pool_share: stops.pool_share,
            aggregation: self.opts.aggregation_cuts,
            aggregation_rules: self.opts.aggregation_rules,
            freeze: self.opts.root_cut_freeze,
            manager: self.opts.cut_selection.params(self.opts.root_cut_per_round),
            mir: cuts::MirParams {
                cmir_f0_max: self.opts.cmir_f0_max,
                rounding_min_slack: self.opts.feas_tol,
                cover_cuts: self.opts.cover_cuts,
                cover_compete: self.opts.cover_compete,
                cover_choice: self.opts.cover_choice,
                cmir_flips: self.opts.cmir_flips,
                aggregation_max_steps: self.opts.aggregation_max_steps,
                aggregation_cuts_per_path: self.opts.aggregation_cuts_per_path,
                ..cuts::MirParams::default()
            },
            cmir: self.opts.cmir_cuts,
            gmi: false,
            zero_half: self.opts.zero_half_cuts,
            implied_bounds: self
                .opts
                .implied_bound_cuts
                .then(|| self.shared.var_bounds(self.lp)),
            node_bounds: trail,
            ..RootCutParams::default()
        };
        let separators: Vec<(Separator, Family)> = params
            .families()
            .map(|f| (plugin::builtin_separator(f), f))
            .collect();
        if separators.is_empty() {
            return false;
        }
        let mut separation = SearchSeparation {
            separators,
            incumbent: None,
            remaining: self.remaining(),
            racer: self.me,
            nodes: self.shared.nodes(),
            feas_tol: self.opts.feas_tol,
            offered: Vec::new(),
            refused: Vec::new(),
            failed: Vec::new(),
            progress: None,
            parallel: 0,
        };
        let deadline = self
            .remaining()
            .and_then(|r| crate::lp::deadline::after(Instant::now(), r));
        let run = cuts::root::root_cut_loop_with(
            model,
            sol,
            &self.node_opts,
            &params,
            deadline,
            0.0,
            &mut separation,
        );
        self.stats.lp_iters += run.lp_iters;
        self.stats.lp_dse_recomputes += run.lp_dse_recomputes;
        self.stats.lp_dse_batched_recomputes += run.lp_dse_batched_recomputes;
        self.stats.node_cut_loops += 1;
        let Some((_, last)) = &run.relaxation else {
            self.node_cut_ran(false);
            return false;
        };
        // A loop that left the node's bound where its LP had it adds no row: its cuts would cost
        // every node LP a row and carry nothing here.
        let raised = self.key(last.objective);
        if raised - bound_key <= 1e-9 * bound_key.abs().max(1.0) {
            self.node_cut_ran(false);
            return false;
        }
        self.node_cut_ran(true);
        let rows = run.pool.cuts();
        let seen = self.live.map_or(0, |v| v.rows);
        let before = self
            .shared
            .add_live_rows(self.base(), rows, self.opts.node_cut_age);
        self.stats.node_cuts += rows.len() as u64;
        // The loop's last basis is over this racer's version with the new rows after it: the
        // newest version exactly when no other racer added rows since this node took its own,
        // and none left.
        let same_era = self.shared.live().is_some_and(|v| v.era == self.era());
        let from = if before == seen && same_era {
            last
        } else {
            sol
        };
        self.solve_again(id, depth, from, own, raised);
        true
    }

    /// Set how often this racer separates below the root, after a cut loop that `added` rows or
    /// added none ([`Options::node_cut_backoff`]): the gap doubles after a loop that added
    /// nothing and returns to [`Options::node_cut_every`] after one that added a row.
    fn node_cut_ran(&mut self, added: bool) {
        if !self.opts.node_cut_backoff {
            return;
        }
        self.node_cut_gap = if added {
            self.opts.node_cut_every
        } else {
            self.node_cut_gap.saturating_mul(2)
        };
    }

    /// A node whose point rows added after it solved cut off — a lazy check's, or a plugin
    /// separator's — solved again over them: one child over the same box, stored as
    /// [`resolve_as_child`](Self::resolve_as_child) stores one, and plunged into, so the racer
    /// takes it next and moves to the newest relaxation first. Its basis is the node's, which the
    /// new rows' logicals extend dual feasibly. Returns the child.
    fn solve_again(
        &mut self,
        id: Option<NodeId>,
        depth: u32,
        sol: &LpSolution,
        own: &[(usize, f64, f64)],
        bound_key: f64,
    ) -> NodeId {
        self.attach_chain(id, own);
        let parent = id;
        // The child restates column 0's bounds at the node: a bound change that changes nothing.
        let relax = self.relax();
        let (lo, hi) = match parent {
            Some(p) => self
                .tree
                .effective_bounds(p, 0, relax.col_lower[0], relax.col_upper[0]),
            None => (relax.col_lower[0], relax.col_upper[0]),
        };
        let basis: Basis = if self.shared.memory_tight() {
            None
        } else {
            Some(Arc::new(self.pack_basis(&sol.var_status)))
        };
        let step = BranchStep {
            up: false,
            frac_dist: 0.0,
        };
        let nid = self
            .tree
            .store(parent, 0, lo, hi, step, bound_key, depth + 1, basis);
        self.plunge = Some(nid);
        self.stats.node_resolves += 1;
        nid
    }

    /// [`Self::solve_again`] with the child's warm start given: the node is solved again over the
    /// version `basis` names ([`Options::root_cut_path_age`]). Under tight memory the child keeps
    /// no basis and starts from the root's, on version 0, which holds every pool row.
    fn solve_again_with(
        &mut self,
        id: Option<NodeId>,
        depth: u32,
        own: &[(usize, f64, f64)],
        bound_key: f64,
        basis: PackedBasis,
    ) -> NodeId {
        self.attach_chain(id, own);
        let parent = id;
        let relax = self.relax();
        let (lo, hi) = match parent {
            Some(p) => self
                .tree
                .effective_bounds(p, 0, relax.col_lower[0], relax.col_upper[0]),
            None => (relax.col_lower[0], relax.col_upper[0]),
        };
        let basis: Basis = (!self.shared.memory_tight()).then(|| Arc::new(basis));
        let step = BranchStep {
            up: false,
            frac_dist: 0.0,
        };
        let nid = self
            .tree
            .store(parent, 0, lo, hi, step, bound_key, depth + 1, basis);
        self.plunge = Some(nid);
        self.stats.node_resolves += 1;
        nid
    }

    /// A node whose LP point fails the original-model check with every integer column fixed in
    /// its box (`trail`): nothing is left to split, so the LP answer itself is inaccurate. The node
    /// is re-solved cold — a fresh factorization with its bounds applied, the numerical-retry path
    /// — and that point verified; with every integer column fixed it is the subtree's optimum, so
    /// a verified point closes the node soundly, as an infeasible cold LP or a bound past the
    /// cutoff does. A point that still fails leaves the node **unresolved**: counted, its bound
    /// kept, and the search no longer able to claim a proof ([`finish`]). `true` when lazy rows
    /// cut the cold point off and the node must be solved again over them.
    fn resolve_fixed(&mut self, trail: &[(usize, f64, f64)], sol: &LpSolution) -> bool {
        let mut node = self.relax().clone();
        for &(col, lo, hi) in trail {
            node.col_lower[col] = lo;
            node.col_upper[col] = hi;
        }
        let mut opts = self.lp_opts.clone();
        opts.time_limit = self.remaining().map(|r| r.max(0.0));
        let cold = lp_solve(&node, &opts);
        self.stats.add_lp(&cold);
        self.stats.node_retries += 1;
        let key = match cold.status {
            LpStatus::Infeasible => return false,
            LpStatus::Optimal => {
                if let Some(inc) =
                    incumbent::verify(self.lp, &cold.x, self.opts.int_tol, self.opts.feas_tol)
                {
                    match self.offer_incumbent(inc, Found::Leaf) {
                        Offer::Taken { .. } => return false,
                        Offer::Cut => return true,
                        Offer::Unverifiable => {}
                    }
                }
                self.key(cold.objective)
            }
            _ => self.key(sol.objective),
        };
        if key >= self.cutoff_key {
            return false;
        }
        self.leave_unresolved(key);
        crate::mip::reporter::note!(
            "einheit mip: a node's LP point FAILED original-model verification with every integer \
             column fixed, again after a cold re-solve (correctness alarm) — the node is \
             unresolved and the search will not claim a proof"
        );
        false
    }

    /// Offer a candidate VERIFIED on the searched model to the shared incumbent; if it wins,
    /// tighten this racer's cutoff and report it. The single incumbent gate — leaves, dives and
    /// heuristics all land here, so a heuristic can never install anything a leaf couldn't. On a
    /// presolved search the candidate is first carried to the original model
    /// ([`Shared::to_original`]). Every lazy check sees the candidate first ([`lazy_check`]), and
    /// a verified candidate is checked against the separators' trusted rows
    /// ([`Shared::check_trusted`]).
    ///
    /// [`lazy_check`]: Self::lazy_check
    fn offer_incumbent(&mut self, inc: Incumbent, found: Found) -> Offer {
        match self.lazy_check(&inc.x) {
            Verdict::Accept => {}
            Verdict::Cut => return Offer::Cut,
            Verdict::Reject => return Offer::Unverifiable,
        }
        self.shared.check_trusted(&inc.x);
        let point = self.shared.keeps_search_point().then(|| inc.x.clone());
        let Some(inc) = self.shared.to_original(inc) else {
            return Offer::Unverifiable;
        };
        let installed = self.shared.offer(inc, true, found);
        if installed {
            self.installs += 1;
            if let Some(point) = point {
                self.shared.set_search_point(point);
            }
            self.on_installed();
        }
        Offer::Taken { installed }
    }

    /// Run every lazy check on the searched-space candidate `x`. Rows a check adds join every
    /// racer's relaxation; a candidate they cut off is [`Verdict::Cut`]. A row that joined since
    /// this racer's version and cuts `x` off is the same verdict without a call: the node's point
    /// predates the row.
    fn lazy_check(&mut self, x: &[f64]) -> Verdict {
        if self.opts.lazy.is_empty() {
            return Verdict::Accept;
        }
        let seen = self.live.map_or(0, |v| v.rows);
        if self.shared.live_rows() > seen && self.shared.live_cuts_off(seen, x) {
            return Verdict::Cut;
        }
        let (incumbent, remaining) = (self.incumbent_point(), self.remaining());
        let mut rows: Vec<Cut> = Vec::new();
        let mut points = Vec::new();
        let mut failed = false;
        let opts: &'a Options = self.opts;
        for lazy in &opts.lazy {
            let start = rows.len();
            let mut call = Call {
                lp: self.relax(),
                incumbent: incumbent.as_ref().map(|(x, o)| (x.as_slice(), *o)),
                remaining,
                racer: self.me,
                nodes: self.shared.nodes(),
                points: &mut points,
                lp_service: None,
                lp_iters: 0,
                node_depth: 0,
                node_bounds: &[],
            };
            if let Err(why) = lazy.check(&mut call, x, &mut rows) {
                crate::mip::reporter::note!("einheit mip: {why}; the point is rejected");
                failed = true;
            }
            let who = lazy.credit();
            if rows.len() > start
                && let Some(who) = &who
            {
                self.shared.credit(who);
            }
            self.offered
                .extend(points.drain(..).map(|x| (x, who.clone())));
        }
        if !rows.is_empty() {
            self.stats.lazy_rows += rows.len() as u64;
            self.shared.add_live_rows(self.base(), &rows, 0);
        }
        let tol = self.opts.feas_tol;
        if rows
            .iter()
            .any(|r| r.violation(x) > tol * (1.0 + r.rhs.abs()))
        {
            Verdict::Cut
        } else if failed || !rows.is_empty() {
            Verdict::Reject
        } else {
            Verdict::Accept
        }
    }

    /// The incumbent in the searched model's space and its objective, when the search keeps it.
    fn incumbent_point(&self) -> Option<(Arc<Vec<f64>>, f64)> {
        let objective = self.shared.incumbent_objective()?;
        self.shared.search_point().map(|x| (x, objective))
    }

    /// Verify and offer the points plugin components offered since the last drain, crediting the
    /// component each came from when it becomes the incumbent. A point a check offers while
    /// these are offered waits for the next drain, so a component cannot keep one drain going.
    fn drain_offers(&mut self) {
        if self.offered.is_empty() {
            return;
        }
        for (x, who) in std::mem::take(&mut self.offered) {
            if x.len() != self.lp.num_cols() {
                continue;
            }
            match incumbent::verify(self.lp, &x, self.opts.int_tol, self.opts.feas_tol) {
                Some(inc) => {
                    if let Offer::Taken { installed: true } =
                        self.offer_incumbent(inc, Found::Offered)
                    {
                        self.stats.heur_incumbents += 1;
                        if let Some(who) = &who {
                            self.shared.credit(who);
                        }
                    }
                }
                None => self.stats.failed_verifications += 1,
            }
        }
    }

    /// Leave a node with bound key `key` unresolved: its subtree was not searched, so the search
    /// can no longer claim a proof ([`finish`]), and its bound stays in the dual bound.
    fn leave_unresolved(&mut self, key: f64) {
        self.stats.unresolved_nodes += 1;
        self.stats.unresolved_key = Some(self.stats.unresolved_key.map_or(key, |k| k.min(key)));
    }

    /// A new incumbent is installed in the shared state: take its cutoff and report it.
    fn on_installed(&mut self) {
        let _ = self.sync_cutoff();
        if R::ACTIVE {
            self.report_incumbent();
        }
        if let Some(pump) = &self.shared.pump {
            pump.incumbent(self.event());
        }
    }

    /// Tell the reporter of the incumbent with what found it, and note that it was told
    /// ([`Shared::unreported`]). Every call site is `R::ACTIVE`-gated.
    fn report_incumbent(&mut self) {
        let e = self.event();
        let by = self.shared.found_by().map(Found::as_str);
        self.shared.mark_reported(self.shared.incumbent_key());
        self.rep.on_incumbent_by(&e, by);
    }

    /// Snapshot the search for the reporter (model sense; only built when a hook will consume
    /// it — every call site is `R::ACTIVE`-gated).
    fn event(&self) -> SearchEvent {
        let dual_key = self.global_dual_key();
        SearchEvent {
            nodes: self.shared.nodes(),
            frontier: self.shared.open_nodes(self.me, self.tree.open_len()),
            incumbent: self.shared.incumbent_objective(),
            dual_bound: dual_key.is_finite().then_some(self.dir * dual_key),
            gap: self.global_gap(),
            lp_iters: self.stats.lp_iters,
            elapsed: self.elapsed(),
        }
    }

    /// Run one bounded rounding dive from a solved fractional point and account its work.
    fn try_dive(&mut self, base_trail: &[(usize, f64, f64)], basis: &[BasisStatus], x: &[f64]) {
        let out = dive::rounding_dive(
            self.heur_relax(),
            self.heur_model(),
            &self.lp_opts,
            base_trail,
            basis,
            x,
            self.opts.int_tol,
            self.opts.feas_tol,
            self.remaining(),
        );
        self.stats.dive_solves += out.lp_solves;
        self.stats.lp_iters += out.lp_iters;
        self.stats.lp_dse_recomputes += out.dse_recomputes;
        self.stats.lp_dse_batched_recomputes += out.dse_batched_recomputes;
        if let Some(inc) = out.incumbent {
            self.offer_incumbent(inc, Found::Dive);
        }
    }

    /// The lowest bound this racer still holds open, in key space: its frontier, its plunge
    /// target, the node it is solving, and nodes it took from the pool and lost.
    fn open_bound_key(&self) -> f64 {
        let mut k = self
            .tree
            .best_open_bound()
            .unwrap_or(f64::INFINITY)
            .min(self.in_flight)
            .min(self.lost_key);
        if let Some(p) = self.plunge {
            k = k.min(self.tree.node(p).bound_key);
        }
        k
    }

    /// Whether the incumbent sits within the gap limit ([`Options::mip_gap`]) of the root's LP
    /// bound `objective` (model sense) and above it: the root's bound bounds every point, so the
    /// gap the tree's loop reads at its first node is this one.
    fn root_within_gap(&self, objective: f64) -> bool {
        let inc = self.shared.incumbent_key();
        if self.opts.mip_gap <= 0.0 || !inc.is_finite() || !objective.is_finite() {
            return false;
        }
        let raw = inc - self.key(objective);
        raw > 0.0 && raw <= self.opts.mip_gap * inc.abs().max(1.0)
    }

    /// The current global relative gap `(incumbent − best open bound) / max(1, |incumbent|)`, in
    /// key space. `None` when it cannot stop the search: no incumbent, an empty frontier (the
    /// next pop closes the exact proof — report `Optimal`, not an under-claimed `GapLimit`), or
    /// a bound already at/above the incumbent (ditto: pruning drains those nodes to `Proven`).
    fn global_gap(&self) -> Option<f64> {
        let inc_key = self.shared.incumbent_key();
        if !inc_key.is_finite() {
            return None;
        }
        let bound = self.shared.open_bound(self.me, self.open_bound_key());
        let raw = inc_key - bound;
        (bound.is_finite() && raw > 0.0).then(|| raw / inc_key.abs().max(1.0))
    }

    /// The global dual bound in key space at a premature stop: the weakest open promise.
    fn global_dual_key(&self) -> f64 {
        self.shared
            .open_bound(self.me, self.open_bound_key())
            .min(self.shared.incumbent_key())
    }

    /// Root LP unbounded. That alone proves the MIP is **unbounded OR integer-infeasible** —
    /// never which one: the LP ray need not pass through integer points (max x s.t.
    /// 2x − 2y = 1, x,y ≥ 0 integer — the relaxation runs to ∞ along x = y + ½, yet no integer
    /// point satisfies the row, so the MIP is infeasible). Claiming `Unbounded` outright would
    /// be a wrong status on that class (soul: honest and exact).
    ///
    /// Disambiguate with a **zero-objective feasibility probe** under the caller's remaining
    /// budgets: for rational data, a feasible integer point + an unbounded relaxation proves the
    /// MIP unbounded (the rational recession ray scales to an integer ray), and a closed empty
    /// probe proves it infeasible. A budget-stopped probe passes its honest not-proven status
    /// through — never a guessed claim. (With no budgets set the probe, like the main search,
    /// runs to its proof; the ray-without-integer-points class can branch unboundedly there —
    /// the benchmark reality always carries a `time_limit`.)
    fn resolve_unbounded_root(mut self) -> Outcome {
        if self.shared.sides().is_some() {
            // The relaxation leaves out every undecided indicator, and deciding them can bound
            // every point: an unbounded relaxation proves nothing, and the probe below would
            // claim it did. `solve_model` decides an indicator and searches again.
            self.root.unbounded = true;
            return self.outcome(Status::Unknown, f64::NEG_INFINITY);
        }
        let mut feas = self.lp.clone();
        feas.obj.iter_mut().for_each(|c| *c = 0.0);
        feas.obj_offset = 0.0;
        let probe_opts = Options {
            time_limit: self.remaining().map(|r| r.max(0.0)),
            node_limit: self
                .opts
                .node_limit
                .map(|cap| cap.saturating_sub(self.shared.nodes())),
            // The probe solves a zero-objective model: its incumbents are not comparable with the
            // other searches' on the boundary, so it stays off level 2.
            level2: None,
            // It probes the model this search runs on, which is already presolved when that was
            // asked for.
            presolve: false,
            ..self.opts.clone()
        };
        let probe = search_with(&feas, &probe_opts, MostFractional);
        self.shared.add_nodes(probe.nodes);
        self.stats.lp_iters += probe.lp_iters;
        self.stats.lp_dse_recomputes += probe.lp_dse_recomputes;
        self.stats.lp_dse_batched_recomputes += probe.lp_dse_batched_recomputes;
        let status = match probe.status {
            // An integer-feasible point exists and the relaxation is unbounded ⇒ proven unbounded.
            // A gap-limit stop carries a verified incumbent too — feasibility is all we need here.
            Status::Optimal | Status::GapLimit => Status::Unbounded,
            // No integer point anywhere ⇒ the MIP is infeasible; the unbounded ray is irrelevant.
            Status::Infeasible => Status::Infeasible,
            // Budget stops pass through honestly — unbounded-or-infeasible stays UNPROVEN.
            Status::TimeLimit => Status::TimeLimit,
            Status::NodeLimit => Status::NodeLimit,
            // A zero objective cannot be unbounded; treat any residual oddity as inconclusive.
            Status::Unbounded | Status::Unknown => Status::Unknown,
            // A controller stopped the probe (it runs with the caller's callbacks): pass it on.
            Status::Stopped => Status::Stopped,
            Status::MemLimit => Status::MemLimit,
        };
        let dual_key = match status {
            Status::Infeasible => f64::INFINITY,
            _ => f64::NEG_INFINITY, // unbounded / unresolved: the relaxation's vacuous bound
        };
        let mut out = self.outcome(status, dual_key);
        if status == Status::Stopped {
            out.stopped_by = probe.stopped_by;
        }
        out
    }

    /// One node, no integers: the model IS its LP relaxation. On a presolved search the model
    /// without integer columns is the reduced one, and its point is carried to the original like
    /// any incumbent; one that fails there proves nothing.
    fn solve_as_pure_lp(mut self) -> Outcome {
        // Presolve can remove every column: the point is then empty and the objective the offset.
        let (lp_status, objective, point) = if self.lp.num_cols() == 0 {
            (LpStatus::Optimal, self.lp.obj_offset, Vec::new())
        } else {
            let sol = self.solve_lp(self.lp);
            self.stats.add_lp(&sol);
            (sol.status, sol.objective, sol.x)
        };
        self.count_node();
        // A heuristic's point at the objective's floor proves the optimum while the LP runs, and
        // the LP stops at that halt without a point of its own: the incumbent is the answer.
        if lp_status != LpStatus::Optimal
            && self.shared.halt_reason() == Some(Halt::Proven)
            && self.shared.incumbent_key().is_finite()
        {
            return self.outcome(Status::Optimal, f64::NAN);
        }
        let (status, obj, x) = match lp_status {
            LpStatus::Optimal if self.shared.presolved() => {
                let carried =
                    incumbent::verify(self.lp, &point, self.opts.int_tol, self.opts.feas_tol)
                        .and_then(|inc| self.shared.to_original(inc));
                match carried {
                    Some(inc) => (Status::Optimal, inc.objective, inc.x),
                    None => (Status::Unknown, f64::NAN, Vec::new()),
                }
            }
            LpStatus::Optimal => (Status::Optimal, objective, point),
            LpStatus::Infeasible => (Status::Infeasible, f64::NAN, Vec::new()),
            LpStatus::Unbounded => (Status::Unbounded, f64::NAN, Vec::new()),
            LpStatus::IterationLimit => match Stop::from_inconclusive(self.remaining()) {
                Stop::Time => (Status::TimeLimit, f64::NAN, Vec::new()),
                _ => (Status::Unknown, f64::NAN, Vec::new()),
            },
        };
        // A restarted search starts from an incumbent, and its model holds only the points
        // better than it: reduced-cost fixing cut the rest away. An LP optimum no better than
        // that incumbent, or no point at all, leaves the incumbent the answer, and the LP's
        // point is never reported over it.
        if self.shared.incumbent_key().is_finite() {
            match status {
                Status::Optimal if self.key(obj) >= self.shared.incumbent_key() => {
                    return self.outcome(Status::Optimal, f64::NAN);
                }
                Status::Infeasible => return self.outcome(Status::Infeasible, f64::NAN),
                _ => {}
            }
        }
        Outcome {
            lp_point: Some((obj, x)),
            // The bound is the LP objective itself (NaN without one).
            ..self.outcome(status, f64::NAN)
        }
    }

    /// A cold LP solve of `model` (root / pure-LP path) under the remaining global budget.
    fn solve_lp(&self, model: &Model) -> LpSolution {
        let mut o = self.lp_opts.clone();
        // Clamp at 0 — see the node loop: a negative budget must reach einheit-lp as "no time",
        // never as a negative `Duration`.
        o.time_limit = self.remaining().map(|r| r.max(0.0)).or(o.time_limit);
        lp_solve(model, &o)
    }

    /// The root LP, by the method [`Options::root_lp`] names. The interior-point route crosses
    /// over to an optimal basis, so the cut loop and the tree warm-start from it exactly as they do
    /// from the dual simplex's.
    /// Whether the lead's root LP stops for racing probing's restart
    /// ([`Options::root_lp_yields`]).
    fn yields_to_probe(&self) -> bool {
        self.opts.root_lp_yields && self.lead() && self.shared.probe_racing()
    }

    /// The simplex iterations a restriction of the root LP may take: the root LP's own from a
    /// slack basis. An interior-point root took none, and its crossover's few would starve a
    /// restriction's LP, so it bounds nothing.
    fn root_iter_bound(&self) -> u64 {
        match self.opts.root_lp {
            RootLp::Dual => self.root.lp_iters,
            RootLp::Ipm => u64::MAX,
            RootLp::Race if self.root.ipm.converged => u64::MAX,
            RootLp::Race => self.root.lp_iters,
        }
    }

    /// `budget` bounds the solve in seconds, beside the search's own time limit.
    fn solve_root_lp(&self, model: &Model, budget: Option<f64>) -> LpSolution {
        let mut o = self.lp_opts.clone();
        o.time_limit = self.remaining().map(|r| r.max(0.0)).or(o.time_limit);
        if let Some(budget) = budget {
            o.time_limit = Some(o.time_limit.map_or(budget, |t| t.min(budget)));
        }
        // The root LP stops once the search halts: a heuristic's point can end the search before
        // the root bound is known ([`Shared::offer`]).
        o.callbacks
            .add_controller(Arc::new(SearchHalted(self.shared.halted_flag())));
        // A search run inside another stops its root LP once that search halts too: the outer
        // search ends only when this one returns, and a sub-MIP's root LP can run for seconds.
        if let Some(flag) = self.shared.outer_halted_flag() {
            o.callbacks.add_controller(Arc::new(SearchHalted(flag)));
        }
        match self.opts.root_lp {
            RootLp::Dual => {
                if self.yields_to_probe() {
                    o.callbacks
                        .add_controller(Arc::new(ProbeRestarts(self.shared.probe_restarts())));
                }
                lp_solve(model, &o)
            }
            RootLp::Ipm => crate::lp::ipm::solve(model, &o, &crate::lp::ipm::IpmOptions::default()),
            RootLp::Race => self.race_root_lp(model, o),
        }
    }

    /// The root LP raced ([`RootLp::Race`]): the interior-point method runs on a thread of its own
    /// beside the dual simplex on the lead, and the first to reach the optimum is the root. The
    /// other is called off: the dual simplex at its next progress report, the interior-point
    /// method at its next iteration (its analysis cannot be interrupted, so its thread is detached
    /// and never waited for). A dual simplex stopped for another reason (the search halted,
    /// racing probing restarts it, the time limit) calls the interior-point method off and stands
    /// as the root's result, as it would without the race.
    ///
    /// The interior-point method starts only after the dual simplex's head start
    /// ([`Options::root_ipm_head_start_secs`]); a dual simplex done within it wakes the waiting thread,
    /// which then never starts.
    fn race_root_lp(&self, model: &Model, o: crate::lp::Options) -> LpSolution {
        const DUAL: u8 = 1;
        const IPM: u8 = 2;
        let called_off = Arc::new(AtomicBool::new(false));
        let winner = Arc::new(AtomicU8::new(0));
        let slot: Arc<Mutex<Option<LpSolution>>> = Arc::new(Mutex::new(None));
        let mut o_ipm = o.clone();
        o_ipm
            .callbacks
            .add_controller(Arc::new(CalledOff(Arc::clone(&called_off))));
        let head_start = Instant::now().checked_add(
            Duration::try_from_secs_f64(self.opts.root_ipm_head_start_secs)
                .unwrap_or(Duration::MAX),
        );
        let ipm_thread = {
            let (lp, off, won, kept) = (
                model.clone(),
                Arc::clone(&called_off),
                Arc::clone(&winner),
                Arc::clone(&slot),
            );
            let spawned = std::thread::Builder::new()
                .name("einheit-root-ipm".to_owned())
                .spawn(move || {
                    // The dual simplex's head start: wait it out unless the race is already
                    // decided. No deadline (an infinite head start) waits for the decision.
                    while !off.load(Ordering::Acquire) {
                        match head_start.map(|t| t.saturating_duration_since(Instant::now())) {
                            Some(Duration::ZERO) => break,
                            Some(left) => std::thread::park_timeout(left),
                            None => std::thread::park(),
                        }
                    }
                    if off.load(Ordering::Acquire) {
                        return;
                    }
                    let sol =
                        crate::lp::ipm::solve(&lp, &o_ipm, &crate::lp::ipm::IpmOptions::default());
                    if sol.status == LpStatus::Optimal {
                        *kept.lock().unwrap_or_else(PoisonError::into_inner) = Some(sol);
                        if won
                            .compare_exchange(0, IPM, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            off.store(true, Ordering::Release);
                        }
                    }
                });
            match spawned {
                Ok(h) => Some(h.thread().clone()),
                Err(_) => {
                    // No thread for the interior-point method: the dual simplex runs alone.
                    winner.store(DUAL, Ordering::Release);
                    None
                }
            }
        };
        let call_off = || {
            called_off.store(true, Ordering::Release);
            if let Some(t) = &ipm_thread {
                t.unpark();
            }
        };
        let mut o_dual = o;
        o_dual
            .callbacks
            .add_controller(Arc::new(CalledOff(Arc::clone(&called_off))));
        if self.yields_to_probe() {
            o_dual
                .callbacks
                .add_controller(Arc::new(ProbeRestarts(self.shared.probe_restarts())));
        }
        let dual = lp_solve(model, &o_dual);
        if dual.status == LpStatus::Optimal
            && winner
                .compare_exchange(0, DUAL, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            call_off();
            return dual;
        }
        if winner.load(Ordering::Acquire) == IPM
            && let Some(sol) = slot.lock().unwrap_or_else(PoisonError::into_inner).take()
        {
            return sol;
        }
        call_off();
        dual
    }
}

/// The heuristics a lone racer runs itself ([`Racer::local_heuristics`]).
struct LocalHeur {
    /// Whether feasibility jump, the worker's first job, has run.
    jumped: bool,
    /// The point kept for the next run, as the queue keeps one: the root's, then node LP points.
    job: Option<HeurJob>,
}

impl LocalHeur {
    fn new(opts: &Options, job: Option<HeurJob>) -> Self {
        Self {
            jumped: !opts.feasibility_jump,
            job,
        }
    }
}

/// The controller that calls off the loser of the root LP's race ([`RootLp::Race`]).
struct CalledOff(Arc<AtomicBool>);

impl crate::lp::Controller for CalledOff {
    fn name(&self) -> &str {
        "called-off"
    }

    fn poll(&self, _progress: &crate::lp::Progress) -> crate::lp::Control {
        if self.0.load(Ordering::Acquire) {
            crate::lp::Control::Stop
        } else {
            crate::lp::Control::Continue
        }
    }
}

/// The controller that stops the lead's root LP once the search has halted.
struct SearchHalted(Arc<std::sync::atomic::AtomicBool>);

impl crate::lp::Controller for SearchHalted {
    fn name(&self) -> &str {
        "search-halted"
    }

    fn poll(&self, _progress: &crate::lp::Progress) -> crate::lp::Control {
        if self.0.load(Ordering::Acquire) {
            crate::lp::Control::Stop
        } else {
            crate::lp::Control::Continue
        }
    }
}

/// The controller that stops the lead's root LP once racing probing has a result that will
/// restart the search ([`Options::root_lp_yields`]).
struct ProbeRestarts(Arc<std::sync::atomic::AtomicBool>);

impl ProbeRestarts {
    /// The name a root LP it stopped reports in `stopped_by`.
    const NAME: &'static str = "probe-restart";
}

impl crate::lp::Controller for ProbeRestarts {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn poll(&self, _progress: &crate::lp::Progress) -> crate::lp::Control {
        if self.0.load(Ordering::Acquire) {
            crate::lp::Control::Stop
        } else {
            crate::lp::Control::Continue
        }
    }
}

impl Solution {
    /// Hand the final snapshot to the callbacks, wait for them, and name the controller on a
    /// stopped search.
    fn reported(mut self, pump: Option<EventPump>, frontier: usize) -> Self {
        if let Some(pump) = pump {
            let finite = |v: f64| v.is_finite().then_some(v);
            let stopped_by = pump.finish(SearchEvent {
                nodes: self.nodes,
                frontier,
                incumbent: finite(self.objective),
                dual_bound: finite(self.dual_bound),
                gap: finite(self.gap),
                lp_iters: self.lp_iters,
                elapsed: self.wall_secs,
            });
            if self.status == Status::Stopped {
                self.stopped_by = stopped_by;
            }
        }
        self
    }
}

impl Stop {
    /// Classify an inconclusive node LP (`LpStatus::IterationLimit`): the wall budget expiring is a
    /// timeout; a genuine iteration-cap exit is `Unknown` (no trustworthy bound — stop honestly).
    fn from_inconclusive(remaining: Option<f64>) -> Stop {
        match remaining {
            Some(r) if r <= 0.0 => Stop::Time,
            _ => Stop::Unknown,
        }
    }
}

/// `lp` with the column bounds `bounds`, `(column, lower, upper)`, in place of its own.
fn with_bounds(lp: &Model, bounds: &[(usize, f64, f64)]) -> Model {
    let mut tightened = lp.clone();
    for &(j, lo, hi) in bounds {
        tightened.col_lower[j] = lo;
        tightened.col_upper[j] = hi;
    }
    tightened
}

#[cfg(test)]
mod tests {
    /// A Local-MIP search's own incumbent, polished below the point it came from, does not end
    /// the search; another component's incumbent below both does, and so does any incumbent or
    /// queued point while the search has no point.
    #[test]
    fn a_local_mip_search_is_not_ended_by_its_own_polished_point() {
        use super::other_point_ends_search;
        let inf = f64::INFINITY;
        // The search's point is at 100; its polished incumbent at 60 is the incumbent.
        assert!(!other_point_ends_search(60.0, 100.0, 60.0, false));
        // Another component's 50 beats both.
        assert!(other_point_ends_search(50.0, 100.0, 60.0, false));
        // Its own point improved past its incumbent: an incumbent above it does not end it.
        assert!(!other_point_ends_search(60.0, 40.0, 60.0, false));
        // Nothing installed yet: an incumbent below the search's point ends it.
        assert!(other_point_ends_search(90.0, 100.0, inf, false));
        assert!(!other_point_ends_search(100.0, 100.0, inf, true));
        // No point yet: any incumbent, or a point queued for the worker.
        assert!(other_point_ends_search(1e9, inf, inf, false));
        assert!(other_point_ends_search(inf, inf, inf, true));
        assert!(!other_point_ends_search(inf, inf, inf, false));
    }

    /// The closed-root trigger: under the default, only a first round that left the bound unmoved
    /// lets the closed shape in; under `stalled`, so does a loop that ended on its stall rounds
    /// with a moved bound; a loop that never ran left the bound where the root LP had it and lets
    /// it in under both.
    #[test]
    fn the_closed_root_trigger_reads_the_first_round_or_the_stall() {
        use super::closed_root_applies;
        use crate::mip::ClosedRootTrigger::{FirstRound, Lattice, Stalled};
        use crate::mip::cuts::LoopStop;
        assert!(closed_root_applies(
            FirstRound,
            true,
            Some(LoopStop::Tailoff),
            false
        ));
        assert!(closed_root_applies(
            FirstRound,
            true,
            Some(LoopStop::NoCut),
            false
        ));
        assert!(!closed_root_applies(
            FirstRound,
            false,
            Some(LoopStop::Tailoff),
            false
        ));
        assert!(closed_root_applies(FirstRound, false, None, false));
        assert!(closed_root_applies(
            Stalled,
            false,
            Some(LoopStop::Tailoff),
            false
        ));
        assert!(closed_root_applies(
            Stalled,
            true,
            Some(LoopStop::NoCut),
            false
        ));
        assert!(!closed_root_applies(
            Stalled,
            false,
            Some(LoopStop::Rounds),
            false
        ));
        assert!(closed_root_applies(Stalled, false, None, false));
        // Under `lattice` a stalled loop lets it in only with its bound on the lattice.
        assert!(closed_root_applies(
            Lattice,
            false,
            Some(LoopStop::Tailoff),
            true
        ));
        assert!(!closed_root_applies(
            Lattice,
            false,
            Some(LoopStop::Tailoff),
            false
        ));
        assert!(closed_root_applies(
            Lattice,
            true,
            Some(LoopStop::NoCut),
            false
        ));
    }

    /// A bound on the lattice a whole number of steps below the incumbent, and only then.
    #[test]
    fn a_bound_on_the_lattice_sits_whole_steps_below_the_incumbent() {
        use super::on_lattice_below;
        assert!(on_lattice_below(57.0, 58.0, 1.0));
        assert!(on_lattice_below(52_000.0, 52_600.0, 200.0));
        assert!(!on_lattice_below(57.5, 58.0, 1.0));
        assert!(
            !on_lattice_below(58.0, 58.0, 1.0),
            "no step below the incumbent"
        );
        assert!(!on_lattice_below(57.0, 58.0, 0.0), "no lattice");
        assert!(!on_lattice_below(57.0, f64::INFINITY, 1.0), "no incumbent");
    }

    /// The lattice trigger's closed loop runs the capped streak after a moved bound, and after an
    /// unmoved first round only when the setting is on and the bound sits on the lattice.
    #[test]
    fn an_unmoved_first_round_on_the_lattice_runs_the_capped_streak_when_set() {
        use super::lattice_loop_runs_capped_streak as streak;
        use crate::mip::ClosedRootTrigger::{Capped, Lattice};
        assert!(streak(Lattice, false, false, false), "a moved bound");
        assert!(!streak(Lattice, true, false, true), "setting off");
        assert!(!streak(Lattice, true, true, false), "off the lattice");
        assert!(streak(Lattice, true, true, true));
        assert!(!streak(Capped, true, true, true), "another trigger");
        assert!(!streak(Capped, false, true, true), "another trigger");
    }

    /// The capped trigger asks for a backlog only after a shipped loop that moved the bound and
    /// ended on its stall rounds, and reads the first round for everything else.
    #[test]
    fn the_capped_trigger_probes_a_loop_that_moved_and_stalled() {
        use super::{closed_loop_probes, closed_root_applies};
        use crate::mip::ClosedRootTrigger::{Capped, FirstRound, Stalled};
        use crate::mip::cuts::LoopStop;
        assert!(closed_loop_probes(Capped, false, Some(LoopStop::Tailoff)));
        assert!(!closed_loop_probes(Capped, true, Some(LoopStop::Tailoff)));
        assert!(!closed_loop_probes(Capped, false, Some(LoopStop::NoCut)));
        assert!(!closed_loop_probes(Capped, false, Some(LoopStop::Time)));
        assert!(!closed_loop_probes(Capped, false, None));
        assert!(!closed_loop_probes(
            FirstRound,
            false,
            Some(LoopStop::Tailoff)
        ));
        assert!(!closed_loop_probes(Stalled, false, Some(LoopStop::Tailoff)));
        // The loop without a probe, and the phase, read the first round.
        assert!(closed_root_applies(
            Capped,
            true,
            Some(LoopStop::Tailoff),
            false
        ));
        assert!(!closed_root_applies(
            Capped,
            false,
            Some(LoopStop::Tailoff),
            false
        ));
        assert!(closed_root_applies(Capped, false, None, false));
    }

    /// A restart in the closed shape runs its root loop with no tail-off after an unmoved first
    /// round. After a shipped loop that had moved the bound it stops as the setting says: as
    /// the shipped loop does by default, or with no tail-off.
    #[test]
    fn a_restart_after_a_moved_loop_stops_as_the_setting_says() {
        use super::{ClosedShape, closed_shape_options};
        use crate::mip::ClosedRootRestart::Open;
        let opts = Options::default();
        let tailoff = opts.root_cut_stops.tailoff;
        let stall = opts.root_cut_stops.stall_rounds;
        assert!(tailoff > 0.0);

        let unmoved = closed_shape_options(&opts, ClosedShape::Unmoved);
        assert!(unmoved.root_cut_stops.tailoff <= 0.0);
        assert_eq!(unmoved.root_cut_stops.stall_rounds, stall);

        // The default: the shipped stops, untouched.
        let moved = closed_shape_options(&opts, ClosedShape::AfterMove);
        assert!((moved.root_cut_stops.tailoff - tailoff).abs() <= f64::EPSILON);
        assert_eq!(moved.root_cut_stops.stall_rounds, stall);

        let with = |restart| Options {
            closed_root_restart_stop: restart,
            ..Options::default()
        };
        let open = closed_shape_options(&with(Open), ClosedShape::AfterMove);
        assert!(open.root_cut_stops.tailoff <= 0.0);
        assert_eq!(open.root_cut_stops.stall_rounds, stall);

        // Every closed shape separates clique and zero-half cuts under the binding freeze.
        for o in [&unmoved, &moved, &open] {
            assert!(o.clique_cuts && o.zero_half_cuts && !o.cover_cuts);
            assert_eq!(o.root_cut_freeze, cuts::Freeze::Binding);
        }
    }

    use super::*;
    use crate::lp::VarType;
    use crate::mip::plugin::HeurTime;
    use crate::model::ModelBuilder;
    use std::sync::atomic::AtomicUsize;

    /// Minimize `−x` over a flow `x ∈ [0, 10]` and its indicator `y` binary, `x − 35y ≤ 0` — and
    /// the node LP point the seam is driven with: `x = 1.02e-6`, `y = 2.9e-8`. The row holds as
    /// the LP left it, `y` is integral within `int_tol`, and with `y` snapped to 0 the row fails by
    /// `1.02e-6`, past the check's `1e-6`: an integral-looking point the incumbent check rejects.
    fn linked_with_an_unverifiable_point() -> (Model, LpSolution) {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 10.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("link", &[(x, 1.0), (y, -35.0)], f64::NEG_INFINITY, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        // A real solve for a complete basis statement; its point is replaced.
        let mut sol = lp_solve(&lp, &Options::default().lp);
        sol.x = vec![1.02e-6, 2.9e-8];
        sol.objective = -1.02e-6;
        assert!(incumbent::verify(&lp, &sol.x, 1e-6, 1e-6).is_none());
        (lp, sol)
    }

    /// A heuristics job taken after the search halted runs nothing, and one running when it halts
    /// starts no further step: the search ends when its threads do, and a neighbourhood's presolve
    /// checks no halt (commodity-tender's crossover presolved for 4 s after the gap stop).
    #[test]
    fn no_heuristic_starts_after_the_search_halts() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        // An integral point: its neighbourhood fixes every column, so the sub-MIP searches it.
        let node = HeurJob {
            depth: 0,
            basis: Vec::new(),
            x: vec![1.0, 0.0],
            root: false,
            root_lp_iters: 0,
            plugin: None,
            bounds: Vec::new(),
            features: JobFeatures::default(),
        };
        let running = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &running, 0, MostFractional, &mut quiet);
        racer.run_job(&node);
        assert_eq!(
            racer.stats.sub_mip_runs, 1,
            "a running search searches the point"
        );

        let halted = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        halted.halt(Halt::Stopped);
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &halted, 0, MostFractional, &mut quiet);
        racer.run_job(&node);
        racer.on_job = true;
        racer.maybe_sub_mip(&node.x);
        racer.maybe_crossover();
        racer.on_job = false;
        assert_eq!(racer.stats.heur_jobs, 0, "the job is not run");
        assert_eq!(racer.stats.sub_mip_runs, 0, "no neighbourhood is searched");
        assert_eq!(racer.stats.crossover_runs, 0, "nor crossed over");
    }

    /// An incumbent that brings the proof within the gap limit halts a racing search where it
    /// lands, not at a racer's next loop top, which a slow node can hold for seconds; one that
    /// does not, or one offered before any racer published a bound, leaves the search running.
    #[test]
    fn an_incumbent_within_the_gap_halts_the_search_where_it_lands() {
        // min −3x − 2y  s.t.  3x + 4y ≤ 6,  x, y binary; the objective's floor is −5.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -3.0, 0.0, 1.0);
        let y = b.add_var("y", -2.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let opts = Options {
            mip_gap: 0.6,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        let inc = |x: [f64; 2], objective: f64| Incumbent {
            x: x.to_vec(),
            objective,
        };
        assert!(shared.offer(inc([0.0, 0.0], 0.0), false, Found::Offered));
        assert_eq!(shared.halt_reason(), None, "no racer published a bound");
        // Racer 0 holds the root's nodes at −4.5; racer 1 waits with none.
        shared.publish_open(0, -4.5, 2);
        shared.publish_open(1, f64::INFINITY, 0);
        assert!(shared.offer(inc([0.0, 1.0], -2.0), false, Found::Offered));
        assert_eq!(shared.halt_reason(), None, "a gap of 2.5/2 is past 0.6");
        assert!(shared.offer(inc([1.0, 0.0], -3.0), false, Found::Offered));
        assert_eq!(
            shared.halt_reason(),
            Some(Halt::Gap),
            "a gap of 1.5/3 is within 0.6"
        );
    }

    /// max 10a + 9b + 8c + d  s.t.  a + b + c + d ≤ 2, binary — optimum 19 at a = b = 1.
    fn pick_two() -> Model {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let cols: Vec<_> = [10.0, 9.0, 8.0, 1.0]
            .iter()
            .enumerate()
            .map(|(j, &c)| b.add_var(format!("x{j}"), c, 0.0, 1.0))
            .collect();
        let row: Vec<_> = cols.iter().map(|&c| (c, 1.0)).collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, 2.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 4];
        lp
    }

    /// The cutoff probe keeps the bounds its probes derive ([`Options::probing_cutoff_fixings`]):
    /// against a cutoff of 18.5, setting `c` or `d` to 1 leaves at most 18 and 11, and setting `a`
    /// or `b` to 0 at most 17 and 18, so `a = b = 1` and `c = d = 0` are published for the nodes;
    /// the relaxation under those fixings still reaches 19, so the probe proves nothing. Deterministic, unlike a count over racing searches, whose
    /// probes depend on when the incumbent lands.
    #[test]
    fn the_cutoff_probe_publishes_the_bounds_its_probes_fix() {
        let lp = pick_two();
        // The objective key of a maximization is −objective; points keyed below the cutoff are
        // wanted, so a cutoff of −18.5 asks for an objective above 18.5.
        let cutoff = -18.5;
        let opts = Options {
            probing_cutoff_fixings: true,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let (proves, _) = cutoff_proves(&lp, -1.0, cutoff, &opts, &shared);
        assert!(!proves, "a = b = 1 still beats the cutoff");
        assert_eq!(shared.cutoff_bounds_version(), 1);
        let mut kept = shared.cutoff_bounds().as_ref().clone();
        kept.sort_by_key(|&(j, ..)| j);
        assert_eq!(
            kept,
            vec![(0, 1.0, 1.0), (1, 1.0, 1.0), (2, 0.0, 0.0), (3, 0.0, 0.0)]
        );

        // With the bounds not kept, the same probe publishes nothing.
        let off = Options {
            probing_cutoff_fixings: false,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &off, -1.0, 1, MemoryWatch::none());
        let (proves, _) = cutoff_proves(&lp, -1.0, cutoff, &off, &shared);
        assert!(!proves);
        assert_eq!(shared.cutoff_bounds_version(), 0);
    }

    /// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — optimum 3 at (1, 0).
    fn binary_knapsack() -> Model {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 3.0, 0.0, 1.0);
        let y = b.add_var("y", 2.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        lp
    }

    /// Two binaries that must cover one unit at a cost of 10 each, and a continuous `y` in
    /// `[0, 1e4]` priced at `y_cost`. Minimizing.
    fn cover_with_a_wide_column(y_cost: f64) -> Model {
        let mut b = ModelBuilder::new();
        let b1 = b.add_var("b1", 10.0, 0.0, 1.0);
        let b2 = b.add_var("b2", 10.0, 0.0, 1.0);
        let y = b.add_var("y", y_cost, 0.0, 1e4);
        b.add_constraint("cover", &[(b1, 1.0), (b2, 1.0)], 1.0, f64::INFINITY);
        b.add_constraint("cap", &[(y, 1.0)], f64::NEG_INFINITY, 1e4);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary, VarType::Binary, VarType::Continuous];
        lp
    }

    /// A node LP whose duals leave `y`'s reduced cost at `-1e-4`, inside a loose optimality
    /// tolerance, on a box `1e4` wide: its objective 10 overstates what the node holds by 1. The
    /// solution is the one the model with `y` free of cost has, which is that LP's answer, so the
    /// duals are a real LP's.
    fn overstated_node_lp() -> (Model, LpSolution) {
        let priced = cover_with_a_wide_column(-1e-4);
        let sol = crate::lp::solve(
            &cover_with_a_wide_column(0.0),
            &LpOptions {
                presolve: crate::lp::PresolveMode::Off,
                ..LpOptions::default()
            },
        );
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!((sol.objective - 10.0).abs() < 1e-9);
        assert!(sol.x[2].abs() < 1e-9, "y sits at its lower bound");
        (priced, sol)
    }

    /// The certified node bound ([`Options::certified_node_bound`]): a node whose LP objective
    /// reaches the cutoff but whose duals certify less stays open at the certified bound; with
    /// the option off it is pruned on the LP objective.
    #[test]
    fn a_node_the_lp_objective_would_prune_stays_open_at_its_certified_bound() {
        let (lp, sol) = overstated_node_lp();
        let opts = Options {
            certified_node_bound: true,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        racer.cutoff_key = 9.5;
        let bound = racer.certified_bound(Some(1), &sol);
        assert!((bound - 9.0).abs() < 1e-9, "certified bound {bound}");
        assert!(bound < racer.cutoff_key, "the node is not pruned");
        assert_eq!(racer.stats.certified_bound_kept, 1);

        let off = Options {
            certified_node_bound: false,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &off, 1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &off, &shared, 0, MostFractional, &mut quiet);
        racer.cutoff_key = 9.5;
        assert_eq!(
            racer.certified_bound(Some(1), &sol),
            10.0,
            "pruned on the LP objective"
        );
        assert_eq!(racer.stats.certified_bound_kept, 0);
    }

    /// A node LP whose duals certify its objective is pruned as before, and a certificate
    /// reduced-cost fixing took below the cutoff lowers the children's bound only by more than
    /// the tolerance.
    #[test]
    fn a_certified_lp_objective_stands() {
        let lp = cover_with_a_wide_column(0.0);
        let (_, sol) = overstated_node_lp();
        let opts = Options {
            certified_node_bound: true,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        racer.cutoff_key = 9.5;
        assert_eq!(racer.certified_bound(Some(1), &sol), 10.0);
        assert_eq!(racer.stats.certified_bound_kept, 0);

        // Below the cutoff: the bound reduced-cost fixing certified is read, once.
        racer.cutoff_key = 20.0;
        racer.node_cert = Some(9.0);
        assert_eq!(racer.certified_bound(Some(1), &sol), 9.0);
        assert_eq!(racer.stats.certified_bound_lowered, 1);
        assert_eq!(
            racer.certified_bound(Some(1), &sol),
            10.0,
            "the certificate was taken"
        );
        racer.node_cert = Some(10.0 - 1e-9);
        assert_eq!(
            racer.certified_bound(Some(1), &sol),
            10.0,
            "inside the tolerance"
        );
    }

    /// A racing probe restarts the search on its fixings at the share, or on conflicts the root's
    /// clique table missed whatever it fixes.
    #[test]
    fn the_chain_pays_when_it_moves_the_root_bound_in_the_objectives_direction() {
        // Minimising: a higher bound is a move; a lower or equal one is not.
        assert!(chain_moves_the_root(1.0, -18.29, -12.6));
        assert!(!chain_moves_the_root(1.0, 1.0, 1.0));
        assert!(!chain_moves_the_root(1.0, 1.0, 1.0 + 1e-9));
        assert!(!chain_moves_the_root(1.0, 5.0, 4.0));
        // Maximising: the bound moves down.
        assert!(chain_moves_the_root(-1.0, 100.0, 90.0));
        assert!(!chain_moves_the_root(-1.0, 100.0, 100.0));
        // The tolerance scales with the bound.
        assert!(!chain_moves_the_root(1.0, 1e6, 1e6 + 0.5));
        assert!(chain_moves_the_root(1.0, 1e6, 1e6 + 2.0));
    }

    #[test]
    fn a_probe_restarts_on_its_fixings_or_on_conflicts_the_table_missed() {
        assert!(restarts_on_probe(20, 100, 0.2, false));
        // The preview restarts only above the root's bound, in the model's own sense.
        assert!(preview_beats_root(1.0, 7991.0, 7489.0));
        assert!(!preview_beats_root(1.0, 99_718.0, 101_208.0));
        assert!(preview_beats_root(-1.0, -8739.0, -8700.0));
        assert!(!preview_beats_root(1.0, 7489.0, 7489.0));
        // uccase12's move, 11,507.33 to 11,507.35, is inside the bar; nubu's 6,301,870 to
        // 6,302,887 is not.
        assert!(!preview_beats_root(1.0, 11_507.353, 11_507.328));
        assert!(preview_beats_root(1.0, 6_302_887.0, 6_301_870.0));
        assert!(preview_beats_root(1.0, 1.0, f64::NAN));
        assert!(!restarts_on_probe(19, 100, 0.2, false));
        assert!(restarts_on_probe(19, 100, 0.2, true));
        assert!(restarts_on_probe(0, 100, 0.2, true));
    }

    /// A probe's conflict the root's clique table already holds restarts nothing; one it lacks
    /// does. In the knapsack `3x + 4y ≤ 6`, x = 1 and y = 1 conflict through the row itself, so
    /// the table holds the pair; x = 0 with y = 0 is no conflict of the table.
    #[test]
    fn only_a_conflict_the_table_lacks_counts_as_missed() {
        let lp = binary_knapsack();
        let table = CliqueTable::with_conflicts(&lp, true, &[]);
        let (x1, y1, x0, y0) = (0, 2, 1, 3);
        assert!(!lacks_a_conflict(&table, &[]));
        assert!(!lacks_a_conflict(&table, &[(x1, y1)]));
        assert!(!lacks_a_conflict(&table, &[(y1, x1)]));
        assert!(lacks_a_conflict(&table, &[(x1, y1), (x0, y0)]));
    }

    /// Probing's conflicts map through a presolve: a literal keeps its polarity on its column's
    /// image, and a pair over a column presolve removed, or merged a twin into, is dropped.
    #[test]
    fn conflicts_carry_through_a_presolve_on_the_columns_that_survive_unchanged() {
        let map = [Some(1), None, Some(0)];
        let got = carry_conflicts(&[(0, 4), (1, 5), (2, 4), (5, 0)], &map);
        assert_eq!(got, vec![(2, 0), (3, 1), (1, 2)]);
    }

    /// The conflicts a search starts with (a restarted search's, carried from the search it
    /// restarts) reach its clique table.
    #[test]
    fn carried_conflicts_reach_the_clique_table() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(1),
            clique_cuts: true,
            // No probing: the table's conflicts are the carried ones alone.
            probing_race: false,
            ..Options::default()
        };
        for (carried, want) in [(Vec::new(), 0), (vec![(0u32, 2u32)], 1)] {
            let sol = race_restarting(
                &lp,
                &lp,
                None,
                None,
                Carried {
                    conflicts: carried,
                    orbitopes: Vec::new(),
                    restarted: false,
                    rounds_done: false,
                    closed_after_move: false,
                    reference: None,
                    root_time: None,
                    restart_spent: false,
                    floor: None,
                    pool: Vec::new(),
                },
                false,
                &opts,
                MostFractional,
                &mut Silent,
                MemoryWatch::none(),
                Instant::now(),
                None,
                0,
            );
            assert_eq!(sol.status, Status::Optimal);
            assert_eq!(sol.clique_table.conflicts, want);
        }
    }

    /// The clique table's conflicts: those probing found before the search when it found any,
    /// else those the probe racing the root published, from the moment it publishes.
    #[test]
    fn the_table_takes_the_racing_probes_conflicts_once_published() {
        let lp = binary_knapsack();
        let opts = Options::default();
        let raced = |conflicts| RacedProbe {
            bounds: Ok(Vec::new()),
            report: ProbeReport::OFF,
            conflicts,
            implications: Implications::default(),
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        assert!(shared.conflicts().is_empty());
        shared.publish_probe(raced(vec![(0, 2)]));
        assert_eq!(shared.conflicts(), &[(0, 2)]);
        let first =
            Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none()).with_conflicts(vec![(1, 3)]);
        first.publish_probe(raced(vec![(0, 2)]));
        assert_eq!(first.conflicts(), &[(1, 3)]);
    }

    /// The root's posted child LPs: each task handed out once, to a waiting racer or the poster;
    /// an outcome read back once recorded; a closed or replaced batch hands out and reads nothing.
    #[test]
    fn the_board_hands_each_task_out_once() {
        use crate::mip::brancher::{ProbeHelpers, ProbeOutcome, ProbeTask};
        let lp = binary_knapsack();
        let opts = Options::default();
        let shared = Shared::new(&lp, None, &opts, 1.0, 3, MemoryWatch::none());
        let tasks = [
            ProbeTask {
                col: 0,
                lo: 0.0,
                hi: 0.0,
            },
            ProbeTask {
                col: 0,
                lo: 1.0,
                hi: 1.0,
            },
            ProbeTask {
                col: 1,
                lo: 0.0,
                hi: 0.0,
            },
        ];
        let ticket = shared.post(&tasks, &LpOptions::default());
        // A racer waiting for work gets the first task.
        match shared.wait_for_work(1) {
            Some(Work::Probe(c)) => assert_eq!((c.ticket, c.index, c.task), (ticket, 0, tasks[0])),
            _ => panic!("a waiting racer gets the posted task"),
        }
        assert_eq!(shared.claim(ticket), Some((1, tasks[1])));
        // Claimed and not done, or not claimed: no outcome yet.
        assert_eq!(shared.outcome(ticket, 0), None);
        assert_eq!(shared.outcome(ticket, 2), None);
        shared.finish(ticket, 0, ProbeOutcome::empty());
        assert_eq!(shared.outcome(ticket, 0), Some(ProbeOutcome::empty()));
        shared.close(ticket);
        assert_eq!(shared.claim(ticket), None);
        assert!(shared.claim_posted().is_none());
        // A new batch replaces the old one, whose ticket then reads nothing.
        let next = shared.post(&tasks[..1], &LpOptions::default());
        assert!(next > ticket);
        assert_eq!(shared.outcome(ticket, 0), None);
        assert_eq!(shared.claim(next), Some((0, tasks[0])));
    }

    #[test]
    fn a_racer_probing_beside_the_search_does_not_hold_up_its_proof() {
        // Two racers: racer 1 probes beside the search, racer 0 has nothing left to search and
        // waits for work. No open node is left anywhere, so racer 0 closes the proof at once
        // instead of waiting for racer 1's probing to end.
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(2),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        shared.begin_side_work(1);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            let shared = &shared;
            s.spawn(move || {
                let got = shared.wait_for_work(0);
                let _ = tx.send(got.is_none());
            });
            let returned = rx.recv_timeout(Duration::from_secs(5));
            if returned.is_err() {
                shared.halt(Halt::Stopped); // release the waiter so the test ends
            }
            assert_eq!(
                returned,
                Ok(true),
                "the waiting racer returned without a node"
            );
        });
        assert_eq!(shared.halt_reason(), Some(Halt::Proven));
    }

    /// A point of the heuristics queue, as a racer promotes it.
    fn job(root: bool) -> HeurJob {
        HeurJob {
            depth: 0,
            basis: Vec::new(),
            x: vec![0.5, 0.5],
            root,
            root_lp_iters: 0,
            plugin: None,
            bounds: Vec::new(),
            features: JobFeatures::default(),
        }
    }

    /// With the heuristics' budget on, a node job runs while the sub-MIP's share allows one and
    /// is charged to it; once the share is spent the next is dropped, and the tree's time earns
    /// it back. The root's job is never charged or dropped.
    #[test]
    fn a_node_job_runs_only_within_the_sub_mips_share() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(1),
            heuristic_budget_share: 0.1,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        // An integral point: its neighbourhood fixes every column, so the sub-MIP searches it.
        let node = |root| HeurJob {
            depth: 0,
            x: vec![1.0, 0.0],
            ..job(root)
        };
        racer.run_job(&job(false));
        let calls = |shared: &Shared| shared.ledger().account(schedule::SUB_MIP).calls;
        assert_eq!(
            calls(&shared),
            0,
            "a neighbourhood refused before its search is no call"
        );
        racer.run_job(&node(false));
        assert_eq!(racer.stats.heur_jobs, 2, "an arm that never ran may run");
        assert_eq!(calls(&shared), 1);
        racer.run_job(&node(false));
        assert_eq!(
            racer.stats.heur_jobs, 2,
            "no tree time yet: the job is dropped"
        );
        racer.run_job(&node(true));
        assert_eq!(
            racer.stats.heur_jobs, 3,
            "the root's job is not the budget's"
        );
        assert_eq!(calls(&shared), 1);
        shared.ledger().add_tree(Duration::from_secs(1_000));
        racer.run_job(&node(false));
        assert_eq!(racer.stats.heur_jobs, 4, "the tree's time earned it back");
    }

    /// A lone racer that runs the queue's work itself has no heuristics worker to bound the
    /// jobs' share of its time, so with the general budget off its own budget does: the first
    /// node job runs, and the next are dropped until the racer's time on the tree has earned
    /// them back. Several racers, a search run inside another, or the one-racer share at `0` leave
    /// the budget off, and a general budget takes precedence.
    #[test]
    fn a_lone_racers_node_jobs_run_only_within_their_share() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(1),
            heuristic_budget_share: 0.0,
            heuristic_budget_share_one_racer: 0.1,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        assert!(shared.lone_heuristics());
        assert!(shared.ledger().on(), "a lone racer's jobs are budgeted");
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        let node = HeurJob {
            depth: 0,
            x: vec![1.0, 0.0],
            ..job(false)
        };
        let calls = |shared: &Shared| shared.ledger().account(schedule::SUB_MIP).calls;
        racer.run_job(&node);
        assert_eq!(racer.stats.heur_jobs, 1, "an arm that never ran may run");
        assert_eq!(calls(&shared), 1);
        for _ in 0..10 {
            racer.run_job(&node);
        }
        assert_eq!(
            racer.stats.heur_jobs, 1,
            "no tree time yet: every later job is dropped"
        );
        shared.ledger().add_tree(Duration::from_secs(1_000));
        racer.run_job(&node);
        assert_eq!(racer.stats.heur_jobs, 2, "the tree's time earned it back");

        let off = |opts: &Options, racers: usize| {
            !Shared::new(&lp, None, opts, 1.0, racers, MemoryWatch::none())
                .ledger()
                .on()
        };
        assert!(off(&opts, 2), "several racers: the workers bound the queue");
        let zero = Options {
            heuristic_budget_share_one_racer: 0.0,
            ..opts.clone()
        };
        assert!(off(&zero, 1), "a one-racer share of 0 budgets nothing");
        let no_queue = Options {
            heuristic_queue_one_racer: false,
            ..opts.clone()
        };
        assert!(
            off(&no_queue, 1),
            "a racer that runs no jobs needs no budget"
        );
        let outer = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let inner = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none())
            .within(Some(&outer.as_outer()));
        assert!(
            !inner.ledger().on(),
            "a nested search runs no lone heuristics"
        );
        let general = Options {
            heuristic_budget_share: 0.3,
            ..opts.clone()
        };
        let both = Shared::new(&lp, None, &general, 1.0, 2, MemoryWatch::none());
        assert!(
            both.ledger().on(),
            "the general budget holds at any racer count"
        );
    }

    /// A node donated to the pool, as a busy racer hands it over.
    fn donated() -> Donated {
        Donated {
            trail: Vec::new(),
            branchings: Vec::new(),
            step: BranchStep {
                up: true,
                frac_dist: 0.5,
            },
            bound_key: 0.0,
            depth: 1,
            basis: None,
        }
    }

    /// On the racers' idle time ([`HeurTime::Idle`]), a waiting racer leaves a promoted point
    /// alone while another racer holds a node it can spare, and takes the node that comes. Once no
    /// racer can spare one, it takes the point, and while it runs it the proof closes without it.
    /// Points run one at a time: the next waits until the racer running one ends it.
    #[test]
    fn a_waiting_racer_runs_a_queued_point_only_when_no_node_is_coming() {
        let lp = binary_knapsack();
        let opts = Options {
            // The single slot and its dedicated worker (the defaults are the value queue and
            // the pool).
            heuristic_queue_capacity: 1,
            heuristic_pool: false,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Idle);
        // Racer 1 holds two open nodes: one it works on next, one it can spare.
        shared.publish_open(1, 0.0, 2);
        assert!(shared.try_post(1.0, || job(false)));
        std::thread::scope(|s| {
            let shared = &shared;
            let waiter = s.spawn(move || shared.wait_for_work(0));
            std::thread::sleep(Duration::from_millis(50));
            shared.donate(donated());
            match waiter.join().unwrap() {
                Some(Work::Node(_)) => {}
                _ => panic!("the waiting racer takes the node that was coming"),
            }
        });
        // Racer 1 is down to the node it works on: nothing is coming, so the point is taken.
        shared.publish_open(1, 0.0, 1);
        match shared.wait_for_work(0) {
            Some(Work::Heur(j)) => assert!(!j.root),
            _ => panic!("a racer no node is coming for takes the queued point"),
        }
        // Three racers: while racer 0 runs a point, the next one waits for it to end.
        let second = Shared::new(&lp, None, &opts, 1.0, 3, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Idle);
        assert!(second.try_post(1.0, || job(false)));
        assert!(matches!(second.wait_for_work(0), Some(Work::Heur(_))));
        assert!(second.try_post(1.0, || job(false)));
        second.publish_open(2, 0.0, 1);
        let (early, got) = std::thread::scope(|s| {
            let second = &second;
            let waiter = s.spawn(move || second.wait_for_work(1));
            std::thread::sleep(Duration::from_millis(50));
            let early = waiter.is_finished();
            // End the first point either way, so the waiter is released.
            second.end_job();
            (early, waiter.join().unwrap())
        });
        assert!(!early, "a second point waits for the first to end");
        assert!(
            matches!(got, Some(Work::Heur(_))),
            "the next point runs once the first ended"
        );
        second.end_job();
        // Racer 0 runs the point and holds no node; racer 1, out of nodes, closes the proof.
        assert!(shared.wait_for_work(1).is_none());
        assert_eq!(shared.halt_reason(), Some(Halt::Proven));
        shared.end_job();
    }

    /// The root's point goes to the first racer that waits, however many nodes the others could
    /// spare; with a worker of its own ([`HeurTime::Thread`]) no racer takes a point.
    #[test]
    fn the_roots_point_goes_to_the_first_racer_that_waits() {
        let lp = binary_knapsack();
        let opts = Options {
            // The single slot and its dedicated worker (the defaults are the value queue and
            // the pool).
            heuristic_queue_capacity: 1,
            heuristic_pool: false,
            ..Options::default()
        };
        let idle = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Idle);
        idle.publish_open(1, 0.0, 5);
        idle.post_root(job(true));
        match idle.wait_for_work(0) {
            Some(Work::Heur(j)) => assert!(j.root),
            _ => panic!("a waiting racer takes the root's point"),
        }
        idle.end_job();

        let thread = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        thread.post_root(job(true));
        thread.donate(donated());
        assert!(matches!(thread.wait_for_work(0), Some(Work::Node(_))));
        assert!(thread.wait_job().is_some_and(|j| j.root));
    }

    /// The node-job queue keeps the most valuable jobs whatever the order racers post them in,
    /// and hands them out best first after the root's: a post past its capacity drops the least
    /// valuable, and a post never fails while its job is worth more than the worst held.
    #[test]
    fn the_job_queue_keeps_the_most_valuable_jobs() {
        let lp = binary_knapsack();
        let opts = Options {
            heuristic_queue_capacity: 8,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 4, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        let tagged = |k: usize| HeurJob {
            depth: 0,
            basis: Vec::new(),
            x: vec![k as f64, 0.0],
            root: false,
            root_lp_iters: 0,
            plugin: None,
            bounds: Vec::new(),
            features: JobFeatures::default(),
        };
        std::thread::scope(|s| {
            for t in 0..4 {
                let shared = &shared;
                s.spawn(move || {
                    for k in 0..3 {
                        // Values 0..12 posted in an order that interleaves the threads.
                        let id = 3 * t + k;
                        shared.try_post(id as f64, || tagged(id));
                    }
                });
            }
        });
        shared.post_root(job(true));
        assert!(
            shared.wait_job().is_some_and(|j| j.root),
            "the root's job first"
        );
        let mut taken = Vec::new();
        while shared.job_waiting() {
            taken.push(shared.wait_job().unwrap().x[0] as usize);
        }
        assert_eq!(
            taken,
            (4..12).rev().collect::<Vec<_>>(),
            "the eight best, best first"
        );
    }

    /// Workers join the pool for good, up to their number; jumpers join while the queue holds
    /// its high band and another racer stays on the tree, and go back once it falls to its low
    /// band; a worker never does.
    #[test]
    fn workers_join_for_good_and_jumpers_by_the_band() {
        let lp = binary_knapsack();
        let opts = Options {
            heuristic_queue_capacity: 8,
            heuristic_pool: true,
            workers: Some(4),
            heuristic_workers: crate::mip::Share::Count(1),
            jumpers: crate::mip::Share::Count(2),
            // Four jobs to jump in, one or none to jump back.
            heuristic_pool_jump_high: 0.5,
            heuristic_pool_jump_low: 0.125,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 4, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        assert!(!shared.heur_worker(), "the pool has no dedicated worker");
        assert!(shared.join_pool_standing(), "the worker joins");
        assert!(!shared.join_pool_standing(), "one worker");
        assert!(!shared.join_pool(), "an empty queue wants no jumper");
        for k in 0..4 {
            assert!(shared.try_post(f64::from(k), || job(false)));
        }
        assert!(shared.join_pool(), "the high band: a jumper joins");
        assert!(shared.join_pool(), "and the second");
        assert!(!shared.join_pool(), "the last racer on the tree stays");
        assert_eq!(shared.pool_counts(), (3, 3));
        assert!(!shared.jump_back(), "the queue is above its low band");
        while shared.queue_len() > 1 {
            assert!(shared.pool_job().is_some());
        }
        assert!(shared.jump_back(), "the low band: a jumper goes back");
        assert!(shared.jump_back());
        assert_eq!(shared.pool_counts().0, 1, "the worker stays");
        shared.leave_pool(true);
        assert_eq!(shared.pool_counts(), (0, 3));
    }

    /// A standing pool worker gives a new incumbent its Local-MIP search at the top of each turn,
    /// before it looks at the queue, as the dedicated worker does: the queue sorted by value is
    /// rarely empty, and a search that waits for an empty queue never runs.
    #[test]
    fn a_pool_worker_searches_from_a_new_incumbent_before_its_next_job() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(2),
            local_mip: true,
            heuristic_queue_capacity: 8,
            heuristic_pool: true,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        assert!(shared.offer(
            Incumbent {
                x: vec![0.0, 1.0],
                objective: 2.0,
            },
            false,
            Found::Offered
        ));
        shared.set_search_point(vec![0.0, 1.0]);
        assert!(shared.try_post(1.0, || job(false)));
        // Halted, the worker takes no job and leaves after its first turn: what that turn ran
        // is what it runs before any job.
        shared.halt(Halt::Stopped);
        assert!(shared.join_pool_standing());
        racer.work_pool(true);
        assert_eq!(
            racer.stats.local_mip_runs, 1,
            "the new incumbent's search ran before the queue was read"
        );
    }

    /// A restarted search that keeps the pool of the search before it crosses the incumbent it
    /// carries with a pooled point ([`Options::restart_pool`]), and runs no crossover without
    /// the setting: the knapsack's empty incumbent and a pooled point that agree on six items
    /// leave four free, which take a better load.
    #[test]
    fn a_restarted_search_crosses_the_incumbent_it_carries_with_its_pool() {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let v: Vec<_> = (0..10)
            .map(|j| b.add_var(format!("x{j}"), 1.0 + j as f64, 0.0, 1.0))
            .collect();
        let row: Vec<_> = v.iter().map(|&x| (x, 1.0)).collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, 4.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 10];
        let mut pooled = vec![0.0; 10];
        pooled[..4].fill(1.0);
        for keep in [false, true] {
            let opts = Options {
                workers: Some(2),
                restart_pool: keep,
                ..Options::default()
            };
            let pool = if keep {
                vec![pooled.clone()]
            } else {
                Vec::new()
            };
            let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none())
                .with_heur_queue(true, HeurTime::Thread)
                .with_reference(Some(vec![0.0; 10]))
                .with_pool(pool);
            let mut quiet = Silent;
            let mut racer = Racer::new(&lp, &opts, &shared, 1, MostFractional, &mut quiet);
            assert!(shared.offer(
                Incumbent {
                    x: vec![0.0; 10],
                    objective: 0.0,
                },
                false,
                Found::Offered
            ));
            racer.on_job = true;
            racer.maybe_crossover();
            assert_eq!(racer.stats.crossover_runs, u64::from(keep), "keep {keep}");
            assert_eq!(racer.stats.crossover_found, u64::from(keep), "keep {keep}");
        }
    }

    /// A restarted search that has installed no incumbent of its own mutates the one it carries
    /// with [`Options::mutation_carried`], and not without it: from the empty knapsack carried as
    /// the reference, the free columns take an item.
    #[test]
    fn a_restarted_search_mutates_the_incumbent_it_carries() {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let v: Vec<_> = (0..10)
            .map(|j| b.add_var(format!("x{j}"), 1.0 + j as f64, 0.0, 1.0))
            .collect();
        let row: Vec<_> = v.iter().map(|&x| (x, 1.0)).collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, 4.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 10];
        for carried in [false, true] {
            let opts = Options {
                workers: Some(2),
                mutation: true,
                mutation_carried: carried,
                ..Options::default()
            };
            let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none())
                .with_heur_queue(true, HeurTime::Thread)
                .with_reference(Some(vec![0.0; 10]));
            let mut quiet = Silent;
            let mut racer = Racer::new(&lp, &opts, &shared, 1, MostFractional, &mut quiet);
            // The incumbent carried from the search before the restart: no search point yet.
            assert!(shared.offer(
                Incumbent {
                    x: vec![0.0; 10],
                    objective: 0.0,
                },
                false,
                Found::Offered
            ));
            racer.on_job = true;
            racer.maybe_mutation();
            assert_eq!(
                racer.stats.mutation_runs,
                u64::from(carried),
                "carried {carried}"
            );
            assert_eq!(
                racer.stats.mutation_found,
                u64::from(carried),
                "carried {carried}"
            );
        }
    }

    /// Mutation on the worker searches the incumbent's neighbourhood with most integer columns
    /// fixed at its values and installs the better point it finds: from the empty knapsack of
    /// ten items, the two columns left free can always take an item.
    #[test]
    fn mutation_on_the_worker_improves_the_incumbent() {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let v: Vec<_> = (0..10)
            .map(|j| b.add_var(format!("x{j}"), 1.0 + j as f64, 0.0, 1.0))
            .collect();
        let row: Vec<_> = v.iter().map(|&x| (x, 1.0)).collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, 4.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 10];
        let opts = Options {
            workers: Some(2),
            mutation: true,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 1, MostFractional, &mut quiet);
        assert!(shared.offer(
            Incumbent {
                x: vec![0.0; 10],
                objective: 0.0,
            },
            false,
            Found::Offered
        ));
        shared.set_search_point(vec![0.0; 10]);
        racer.on_job = true;
        racer.maybe_mutation();
        assert_eq!(racer.stats.mutation_runs, 1);
        assert_eq!(
            racer.stats.mutation_found, 1,
            "a better point from the free columns"
        );
        assert!(
            shared.incumbent_key() < 0.0,
            "installed: {}",
            shared.incumbent_key()
        );
        // Off, nothing runs.
        let off = Options {
            mutation: false,
            ..opts.clone()
        };
        let mut quiet_too = Silent;
        let mut idle = Racer::new(&lp, &off, &shared, 1, MostFractional, &mut quiet_too);
        idle.on_job = true;
        idle.maybe_mutation();
        assert_eq!(idle.stats.mutation_runs, 0);
    }

    /// The adaptive mutation widens its neighbourhood after one it searched to the end without a
    /// better point: from the optimal knapsack incumbent every neighbourhood is empty, so the
    /// next mutation fixes a step less; without the setting the share stays where it was.
    #[test]
    fn an_empty_mutation_neighbourhood_widens_the_next() {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let v: Vec<_> = (0..10)
            .map(|j| b.add_var(format!("x{j}"), 1.0 + j as f64, 0.0, 1.0))
            .collect();
        let row: Vec<_> = v.iter().map(|&x| (x, 1.0)).collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, 4.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 10];
        // The four most valuable items: 7 + 8 + 9 + 10 = 34, the optimum.
        let best: Vec<f64> = (0..10).map(|j| f64::from(u8::from(j >= 6))).collect();
        for adaptive in [false, true] {
            let opts = Options {
                workers: Some(2),
                mutation: true,
                mutation_adaptive: adaptive,
                ..Options::default()
            };
            let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none())
                .with_heur_queue(true, HeurTime::Thread);
            let mut quiet = Silent;
            let mut racer = Racer::new(&lp, &opts, &shared, 1, MostFractional, &mut quiet);
            assert!(shared.offer(
                Incumbent {
                    x: best.clone(),
                    objective: 34.0,
                },
                false,
                Found::Offered
            ));
            shared.set_search_point(best.clone());
            racer.on_job = true;
            racer.maybe_mutation();
            assert_eq!(racer.stats.mutation_runs, 1, "adaptive {adaptive}");
            assert_eq!(racer.stats.mutation_found, 0, "adaptive {adaptive}");
            let want = if adaptive {
                submip::MAX_FIXED_SHARE - submip::MUTATION_STEP
            } else {
                submip::MAX_FIXED_SHARE
            };
            assert!(
                (shared.mutation_share() - want).abs() < 1e-12,
                "adaptive {adaptive}: share {}",
                shared.mutation_share()
            );
        }
    }

    /// The pool's workers are the crew's heuristic workers: a count, or a share of the workers.
    #[test]
    fn the_pool_workers_are_the_crews_heuristic_workers() {
        use crate::mip::Share::{Count, Fraction};
        let lp = binary_knapsack();
        for (heur, workers, want) in [
            (Count(1), 7, 1),
            (Fraction(0.3), 7, 2),
            (Count(0), 7, 0),
            (Count(3), 4, 3),
        ] {
            let opts = Options {
                heuristic_queue_capacity: 8,
                heuristic_pool: true,
                workers: Some(workers),
                heuristic_workers: heur,
                ..Options::default()
            };
            let shared = Shared::new(&lp, None, &opts, 1.0, workers, MemoryWatch::none())
                .with_heur_queue(true, HeurTime::Thread);
            assert_eq!(shared.pool_workers(), want, "{heur} of {workers}");
        }
    }

    /// The progress display's count of what the threads do: a dedicated worker always runs
    /// heuristics; in the pool, the racers that joined it do.
    #[test]
    fn the_threads_are_counted_on_the_tree_on_heuristics_or_idle() {
        let lp = binary_knapsack();
        let carry = Options {
            // The single slot and its dedicated worker (the defaults are the value queue and
            // the pool).
            heuristic_queue_capacity: 1,
            heuristic_pool: false,
            ..Options::default()
        };
        let worker = Shared::new(&lp, None, &carry, 1.0, 2, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        let w = worker.workers();
        assert_eq!((w.tree, w.heuristics, w.idle), (2, 1, 0));

        let opts = Options {
            // The threads `Shared` is given, so the crew does not follow this box's cores.
            workers: Some(3),
            heuristic_queue_capacity: 16,
            heuristic_pool: true,
            ..Options::default()
        };
        let pool = Shared::new(&lp, None, &opts, 1.0, 3, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        let w = pool.workers();
        assert_eq!((w.tree, w.heuristics, w.idle), (3, 0, 0));
        assert!(pool.try_post(1.0, || job(false)));
        assert!(pool.join_pool_standing());
        let w = pool.workers();
        assert_eq!((w.tree, w.heuristics, w.idle), (2, 1, 0));
        pool.leave_pool(true);
        assert_eq!(pool.workers().heuristics, 0);
    }

    /// Every item a deferred built-in heuristic reads pinned is one a job copies when it is
    /// posted; a local heuristic runs on its caller's own state and needs no job.
    #[test]
    fn a_job_carries_every_item_a_deferred_heuristic_pins() {
        use crate::mip::job_data::{BUILTIN, Carry, HeurKind};
        for d in BUILTIN.iter().filter(|d| d.kind == HeurKind::Deferred) {
            for &(item, carry, _) in d.items {
                if carry == Carry::Pinned {
                    assert!(HeurJob::carries(item), "{} pins {}", d.name, item.as_str());
                }
            }
        }
    }

    /// In the pool, a racer waiting for a node leaves the queue's node jobs to the pool's members
    /// and takes the node when it comes, unless waiting racers may take node jobs.
    #[test]
    fn a_waiting_racer_in_the_pool_takes_node_jobs_only_when_allowed() {
        let lp = binary_knapsack();
        for waiting in [false, true] {
            let opts = Options {
                heuristic_queue_capacity: 8,
                heuristic_pool: true,
                heuristic_pool_waiting: waiting,
                // No start work: the test is about the node jobs.
                feasibility_jump: false,
                tempering: false,
                ..Options::default()
            };
            let shared = Shared::new(&lp, None, &opts, 1.0, 3, MemoryWatch::none())
                .with_heur_queue(true, HeurTime::Thread);
            assert!(shared.try_post(1.0, || job(false)));
            let got = std::thread::scope(|s| {
                let shared = &shared;
                let waiter = s.spawn(move || shared.wait_for_work(1));
                std::thread::sleep(Duration::from_millis(50));
                shared.donate(donated());
                waiter.join().unwrap()
            });
            if waiting {
                assert!(matches!(got, Some(Work::Heur(_))), "it takes the node job");
                shared.end_job();
            } else {
                assert!(matches!(got, Some(Work::Node(_))), "it waits for the node");
                assert_eq!(shared.queue_len(), 1, "the job stays for a member");
            }
        }
    }

    /// A pool member that holds no node counts toward the proof: with the other racer out of
    /// nodes the search closes rather than wait for the member. One that has not parked its tree
    /// yet does not count.
    #[test]
    fn a_pool_member_with_no_node_lets_the_proof_close() {
        let lp = binary_knapsack();
        let opts = Options {
            // The threads `Shared` is given, so the crew does not follow this box's cores.
            workers: Some(2),
            heuristic_queue_capacity: 8,
            heuristic_pool: true,
            feasibility_jump: false,
            tempering: false,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        assert!(shared.join_pool_standing());
        // Joined but not yet empty: racer 0 waits, since the member may still hold nodes.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            let shared = &shared;
            let tx = tx.clone();
            s.spawn(move || tx.send(shared.wait_for_work(0).is_none()).unwrap());
            assert!(
                rx.recv_timeout(Duration::from_millis(60)).is_err(),
                "no proof while the member may hold nodes"
            );
            shared.pool_member_empty(true);
            assert_eq!(
                rx.recv_timeout(Duration::from_secs(5)),
                Ok(true),
                "the proof closes"
            );
        });
        assert_eq!(shared.halt_reason(), Some(Halt::Proven));
    }

    /// In the worker pool, the start heuristics a dedicated worker would run go once to the first
    /// racer that waits.
    #[test]
    fn the_pools_start_work_goes_once_to_the_first_waiting_racer() {
        let lp = binary_knapsack();
        let opts = Options {
            heuristic_queue_capacity: 8,
            heuristic_pool: true,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 3, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        assert!(shared.heuristic_pool());
        shared.publish_open(0, 0.0, 5);
        assert!(matches!(shared.wait_for_work(1), Some(Work::Start)));
        assert_eq!(
            shared.workers().heuristics,
            1,
            "the start work runs heuristics"
        );
        shared.end_start();
        assert_eq!(shared.workers().heuristics, 0);
        shared.donate(donated());
        assert!(
            matches!(shared.wait_for_work(2), Some(Work::Node(_))),
            "start work runs once"
        );
    }

    /// A search run inside another runs on the model without its fixed columns and answers on
    /// every column: the fixed ones at their values, the objective the model's.
    #[test]
    fn a_search_run_inside_another_leaves_out_its_fixed_columns() {
        let mut lp = binary_knapsack();
        // y fixed at 1: 3x <= 2 leaves x at 0, and the objective is y's 2.
        lp.col_lower[1] = 1.0;
        let (small, kept) = without_fixed(&lp).unwrap();
        assert_eq!((small.num_cols(), kept), (1, vec![0]));
        assert_eq!((small.row_upper[0], small.obj_offset), (2.0, 2.0));
        assert!(without_fixed(&binary_knapsack()).is_none(), "nothing fixed");
        let mut all = binary_knapsack();
        all.col_lower = vec![0.0, 1.0];
        all.col_upper = vec![0.0, 1.0];
        assert!(without_fixed(&all).is_none(), "everything fixed");
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let outer = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let sol = solve_within(&lp, &opts, Pseudocost::default(), &outer.as_outer(), 1);
        assert_eq!(sol.status, Status::Optimal);
        assert_eq!(sol.x, vec![0.0, 1.0]);
        assert!((sol.objective - 2.0).abs() < 1e-9);
    }

    /// Every LP a racer solves stops once the search halts: a heuristic's LP that ran on after
    /// the proof closed would hold the search, which returns only when its racers do.
    #[test]
    fn a_racers_lps_stop_once_the_search_halts() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        assert_eq!(lp_solve(&lp, &racer.lp_opts).status, LpStatus::Optimal);
        shared.halt(Halt::Proven);
        let stopped = lp_solve(&lp, &racer.lp_opts);
        assert_eq!(
            stopped.stop_reason,
            StopReason::Stopped,
            "{:?}",
            stopped.status
        );
    }

    /// A parked tree counts in the pool's open nodes and bound while it waits, and goes whole to
    /// a racer that needs work or to the racer coming back from the heuristics pool.
    #[test]
    fn a_parked_tree_is_counted_and_taken_whole() {
        let lp = binary_knapsack();
        let carry = Options::default();
        let shared = Shared::new(&lp, None, &carry, 1.0, 3, MemoryWatch::none());
        let tree_with = |keys: &[f64]| {
            let mut t = Tree::new();
            for &k in keys {
                let id = t.adopt(&[(0, 0.0, 1.0)], &[0], BranchStep::default(), k, 1, None);
                t.enqueue(id);
            }
            t
        };
        shared.park_tree(Tree::new());
        assert_eq!(shared.pooled().1, 0, "an empty tree is not parked");
        shared.park_tree(tree_with(&[3.0, 5.0]));
        shared.park_tree(tree_with(&[1.0, 2.0, 4.0]));
        assert_eq!(shared.pooled(), (1.0, 5));
        assert_eq!(shared.open_nodes(0, 0), 5);
        let back = shared.take_parked(1).unwrap();
        assert_eq!((back.open_len(), back.best_open_bound()), (3, Some(1.0)));
        match shared.wait_for_work(2) {
            Some(Work::Tree(t)) => assert_eq!(t.open_len(), 2),
            _ => panic!("a waiting racer takes the parked tree"),
        }
        assert!(shared.take_parked(1).is_none());
    }

    /// A racer coming back from the heuristics pool takes a batch of the pool's best nodes and
    /// leaves the rest.
    #[test]
    fn a_racer_back_from_the_pool_takes_the_best_nodes() {
        let lp = binary_knapsack();
        let carry = Options::default();
        let shared = Shared::new(&lp, None, &carry, 1.0, 3, MemoryWatch::none());
        for key in [5.0, 1.0, 4.0, 2.0, 3.0] {
            shared.donate(Donated {
                bound_key: key,
                ..donated()
            });
        }
        let mut keys: Vec<f64> = shared
            .take_nodes(1, 3)
            .iter()
            .map(|d| d.bound_key)
            .collect();
        keys.sort_by(f64::total_cmp);
        assert_eq!(keys, vec![1.0, 2.0, 3.0]);
        assert_eq!(shared.pooled().1, 2, "the worst two stay");
        assert_eq!(shared.take_nodes(1, 10).len(), 2);
        assert!(shared.take_nodes(1, 10).is_empty());
    }

    /// A racer posts into the queue only while it holds fewer jobs than the bound: by default an
    /// empty queue, or with the pool as many as the free workers.
    #[test]
    fn racers_post_only_while_the_queue_wants_a_job() {
        let lp = binary_knapsack();
        // With the pool and no worker waiting, the demand is one job.
        for (pool, below, wanted) in [(false, 0, 1), (true, 0, 1), (false, 3, 3)] {
            let opts = Options {
                heuristic_queue_capacity: 8,
                heuristic_pool: pool,
                heuristic_queue_post_below: below,
                ..Options::default()
            };
            let shared = Shared::new(&lp, None, &opts, 1.0, 3, MemoryWatch::none())
                .with_heur_queue(true, HeurTime::Thread);
            let mut posted = 0;
            while shared.queue_wants_job() {
                assert!(shared.try_post(1.0, || job(false)));
                posted += 1;
            }
            assert_eq!(posted, wanted, "pool {pool}, below {below}");
        }
    }

    /// The yield gate lets the node jobs through until that many found nothing, and each one that
    /// installed an incumbent lets as many more through.
    #[test]
    fn the_yield_gate_stops_node_jobs_that_find_nothing() {
        let lp = binary_knapsack();
        let opts = Options {
            heuristic_queue_post_yield: 2,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        assert!(shared.node_jobs_wanted());
        shared.node_job_done(false, f64::INFINITY);
        assert!(shared.node_jobs_wanted());
        shared.node_job_done(false, f64::INFINITY);
        assert!(!shared.node_jobs_wanted(), "two found nothing");
        shared.node_job_done(true, f64::INFINITY);
        assert!(shared.node_jobs_wanted(), "one paid: two more through");
        shared.node_job_done(false, f64::INFINITY);
        assert!(!shared.node_jobs_wanted());
        let carry = Options::default();
        let ungated = Shared::new(&lp, None, &carry, 1.0, 2, MemoryWatch::none());
        for _ in 0..5 {
            ungated.node_job_done(false, f64::INFINITY);
        }
        assert!(ungated.node_jobs_wanted(), "0 gates nothing");
    }

    /// With the novelty rule a node job is not posted while the last one found nothing against the
    /// incumbent there is now; a new incumbent, or a job that paid, lets the next through. Without
    /// an incumbent, or with the rule off, every one is.
    #[test]
    fn a_node_job_waits_for_news_after_a_miss() {
        let lp = binary_knapsack();
        let opts = Options {
            heuristic_queue_post_novelty: true,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none());
        shared.node_job_done(false, f64::INFINITY);
        assert!(shared.node_job_novel(), "no incumbent: every job is posted");
        let inc = |x: [f64; 2], objective: f64| Incumbent {
            x: x.to_vec(),
            objective,
        };
        assert!(shared.offer(inc([0.0, 1.0], 2.0), false, Found::Offered));
        assert!(
            shared.node_job_novel(),
            "nothing missed against this incumbent yet"
        );
        shared.node_job_done(false, shared.incumbent_key());
        assert!(!shared.node_job_novel(), "the last job missed against it");
        assert!(shared.offer(inc([1.0, 0.0], 3.0), false, Found::Offered));
        assert!(shared.node_job_novel(), "a new incumbent");
        shared.node_job_done(false, shared.incumbent_key());
        assert!(!shared.node_job_novel());
        shared.node_job_done(true, shared.incumbent_key());
        assert!(shared.node_job_novel(), "a job that paid");
        let carry = Options::default();
        let off = Shared::new(&lp, None, &carry, -1.0, 2, MemoryWatch::none());
        assert!(off.offer(inc([1.0, 0.0], 3.0), false, Found::Offered));
        off.node_job_done(false, off.incumbent_key());
        assert!(off.node_job_novel(), "the rule is off");
    }

    /// With the promise rule a node job comes only from a node whose bound lies in the better half
    /// of the gap between the racer's best open bound and the incumbent; without an incumbent, or
    /// with the rule off, from every node.
    #[test]
    fn a_node_job_comes_from_the_better_half_of_the_gap() {
        // min −3x − 2y  s.t.  3x + 4y ≤ 6,  x, y binary: keys are the objective itself.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -3.0, 0.0, 1.0);
        let y = b.add_var("y", -2.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        for (promise, want) in [(true, [true, true, false]), (false, [true, true, true])] {
            let opts = Options {
                heuristic_queue_post_promise: promise,
                ..Options::default()
            };
            let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
            let mut quiet = Silent;
            let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
            // The racer's best open bound is −4.5.
            racer.in_flight = -4.5;
            assert!(racer.node_job_promising(-1.0), "no incumbent: every node");
            let inc = Incumbent {
                x: vec![0.0, 1.0],
                objective: -2.0,
            };
            assert!(shared.offer(inc, false, Found::Offered));
            // The gap runs from −4.5 to −2: its better half ends at −3.25.
            let got = [-4.0, -3.25, -3.0].map(|k| racer.node_job_promising(k));
            assert_eq!(got, [want[0], want[1], want[2]], "promise {promise}");
        }
    }

    /// A deferred plugin heuristic due at a node becomes a job carrying the node's point and the
    /// items it pins, and the racer does not call it; the job, taken from the queue, calls it with
    /// that point and those bounds. A local one is called inline.
    #[test]
    fn a_deferred_plugin_heuristic_at_a_node_becomes_a_job() {
        use crate::mip::plugin;
        use einheit_plugin_sdk::Plugin;
        use einheit_plugin_sdk::mip::{AtRoot, Ctx, JobData, MipItems};
        use std::sync::atomic::AtomicUsize;

        /// The node a call was told about: its depth and bound changes.
        type NodeSeen = Arc<Mutex<Option<(u32, Vec<(usize, f64, f64)>)>>>;
        /// Counts its calls, and keeps the point and the node it was handed last.
        struct Seen(Arc<AtomicUsize>, Arc<Mutex<Vec<f64>>>, NodeSeen);
        impl einheit_plugin_sdk::mip::Heuristic for Seen {
            fn run(&self, ctx: &Ctx<'_>, x: &[f64]) -> Result<(), einheit_plugin_sdk::Error> {
                self.0.fetch_add(1, Ordering::Relaxed);
                *self.1.lock().unwrap() = x.to_vec();
                *self.2.lock().unwrap() = Some((ctx.node_depth(), ctx.node_bounds()));
                Ok(())
            }
        }
        let lp = binary_knapsack();
        for deferred in [true, false] {
            let (calls, last, node) = (
                Arc::new(AtomicUsize::new(0)),
                Arc::new(Mutex::new(Vec::new())),
                NodeSeen::default(),
            );
            let (c, l, nd) = (Arc::clone(&calls), Arc::clone(&last), Arc::clone(&node));
            let data = if deferred {
                JobData::deferred()
                    .pinned(JobItem::NodePoint)
                    .pinned(JobItem::NodeBounds)
            } else {
                JobData::local().pinned(JobItem::NodePoint)
            };
            let mut registry = plugin::registry();
            registry
                .add_plugin(Plugin::new("test", "0.1.0").mip_heuristic_with(
                    "seen",
                    AtRoot::Never,
                    1,
                    data,
                    move |_| Ok(Seen(Arc::clone(&c), Arc::clone(&l), Arc::clone(&nd))),
                ))
                .unwrap();
            let opts = Options {
                heuristic_queue_capacity: 8,
                heuristics: vec![plugin::heuristic(&registry, "seen").unwrap()],
                ..Options::default()
            };
            let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none())
                .with_heur_queue(true, HeurTime::Thread);
            let mut quiet = Silent;
            let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
            let trail = [(1, 0.0, 0.0)];
            racer.node_heuristics(&[1.0, 0.0], &[], &trail, 1);
            if deferred {
                assert_eq!(
                    calls.load(Ordering::Relaxed),
                    0,
                    "the racer does not call it"
                );
                let job = shared.wait_job_now().expect("a job was posted");
                assert_eq!(
                    (job.plugin, &job.x[..], &job.bounds[..]),
                    (Some(0), &[1.0, 0.0][..], &trail[..])
                );
                assert!(job.basis.is_empty(), "the basis is not pinned");
                racer.run_job(&job);
            }
            assert_eq!(calls.load(Ordering::Relaxed), 1, "deferred {deferred}");
            assert_eq!(*last.lock().unwrap(), vec![1.0, 0.0]);
            // The node's depth and its bound changes, the list a brancher gets for the node.
            assert_eq!(
                *node.lock().unwrap(),
                Some((1, trail.to_vec())),
                "deferred {deferred}"
            );
        }
    }

    /// The exchange gives the pool one batch from the middle of a racer's frontier, at most once
    /// per interval: never the best quarter nor the worst third, and the rest stays in the
    /// racer's tree. A frontier too short for four batches gives its best node instead.
    #[test]
    fn the_exchange_gives_the_pool_a_batch_from_the_middle() {
        let lp = binary_knapsack();
        let opts = Options {
            exchange_interval_secs: 60.0,
            exchange_batch: 4,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        // Forty open nodes, bound keys 0..40 (a lower key is more promising).
        let step = BranchStep {
            up: true,
            frac_dist: 0.5,
        };
        for k in 0..40u32 {
            let id = racer
                .tree
                .adopt(&[(0, 0.0, 1.0)], &[0], step, f64::from(k), 1, None);
            racer.tree.enqueue(id);
        }
        racer.feed_waiting();
        assert_eq!(racer.tree.open_len(), 36, "one batch left the tree");
        assert_eq!(racer.stats.exchanged, 4);
        let batch = shared
            .take_batch(1, f64::INFINITY)
            .expect("the batch is in the pool");
        assert_eq!(batch.open(), 4);
        // Ranks 10..30 of 40: neither the best quarter nor the worst third.
        assert!(
            (10.0..30.0).contains(&batch.best()),
            "best {}",
            batch.best()
        );
        assert_eq!(
            racer.tree.best_open_bound(),
            Some(0.0),
            "the racer keeps its best"
        );
        racer.feed_waiting();
        assert_eq!(
            (racer.tree.open_len(), racer.stats.exchanged),
            (35, 4),
            "within the interval its best node, no second batch"
        );
        assert_eq!(racer.tree.best_open_bound(), Some(1.0));
        // A short frontier gives its best node.
        let mut short = Racer::new(&lp, &opts, &shared, 1, MostFractional, &mut quiet);
        for k in 0..5u32 {
            let id = short
                .tree
                .adopt(&[(0, 0.0, 1.0)], &[0], step, f64::from(k), 1, None);
            short.tree.enqueue(id);
        }
        short.feed_waiting();
        assert_eq!(short.tree.open_len(), 4);
        assert_eq!(
            short.tree.best_open_bound(),
            Some(1.0),
            "its best node went"
        );
    }

    /// A model with no integer columns is its own LP, which the lead solves alone. A heuristic's
    /// point at the objective's floor can prove the optimum first: the LP then stops at the halt,
    /// and the answer is that incumbent, never an unknown status without a point.
    #[test]
    fn a_pure_lp_stopped_by_a_heuristic_proof_reports_the_incumbent() {
        // min 0  s.t.  x + y = 1,  x, y in [0, 1], both continuous: every feasible point is
        // optimal, so one at objective 0 proves it.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 1.0, 1.0);
        let lp = b.build().unwrap();
        let opts = Options {
            workers: Some(2),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 0.0, 2, MemoryWatch::none());
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        // The point lands at the floor and halts the search before the lead's LP starts.
        assert!(shared.offer(
            Incumbent {
                x: vec![1.0, 0.0],
                objective: 0.0,
            },
            false,
            Found::Offered
        ));
        assert_eq!(shared.halt_reason(), Some(Halt::Proven));
        let out = racer.solve_as_pure_lp();
        assert_eq!(out.status, Status::Optimal);
        assert!(out.lp_point.is_none(), "the answer is the incumbent");
    }

    /// A restarted model holds only the points better than the incumbent its search starts
    /// from, and the restart's presolve can fix every integer column away. The LP optimum of
    /// such a model can be worse than the incumbent, and the incumbent stays the answer: before
    /// the fix the LP's point was reported as the optimum over it.
    #[test]
    fn a_pure_lp_no_better_than_the_seed_reports_the_seed() {
        // min x  s.t.  x >= 31 as a row, so no bound puts the objective's floor above the
        // seed: the LP optimum is 31.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 100.0);
        b.add_constraint("r", &[(x, 1.0)], 31.0, f64::INFINITY);
        let lp = b.build().unwrap();
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        // The seed a restarted search carries: a point of the model before the restart's
        // reduced-cost fixing, at 23.
        assert!(shared.offer(
            Incumbent {
                x: vec![23.0],
                objective: 23.0,
            },
            false,
            Found::Offered
        ));
        let out = racer.solve_as_pure_lp();
        assert_eq!(out.status, Status::Optimal);
        assert!(
            out.lp_point.is_none(),
            "the answer is the seed, not the LP's 31"
        );
    }

    /// A restarted search carries the root bound of the search before it as its floor: an
    /// incumbent it finds at that bound is optimal, and the search halts proven rather than
    /// searching its own tree for a bound it already has. Before the fix neos-827175 found its
    /// optimum 112.00152 at 9.5 s in the restarted search, at the first root's bound, and ran to
    /// the cap. An incumbent above the floor does not halt.
    #[test]
    fn an_incumbent_at_the_carried_root_bound_halts_the_search_proven() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 100.0);
        b.add_constraint("r", &[(x, 1.0)], 3.0, f64::INFINITY);
        let lp = b.build().unwrap();
        let opts = Options::default();
        let above =
            Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none()).with_floor(Some(3.0));
        assert!(above.offer(
            Incumbent {
                x: vec![5.0],
                objective: 5.0
            },
            false,
            Found::Offered
        ));
        assert_eq!(above.halt_reason(), None, "5 is above the floor of 3");
        let at = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none()).with_floor(Some(3.0));
        assert!(at.offer(
            Incumbent {
                x: vec![3.0],
                objective: 3.0
            },
            false,
            Found::Offered
        ));
        assert_eq!(
            at.halt_reason(),
            Some(Halt::Proven),
            "3 is at the carried floor"
        );
        // Without a carried floor the column bounds' floor (0 here) is all there is.
        let none = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none()).with_floor(None);
        assert!(none.offer(
            Incumbent {
                x: vec![3.0],
                objective: 3.0
            },
            false,
            Found::Offered
        ));
        assert_eq!(none.halt_reason(), None);
    }

    /// A restarted search is one whether or not the search it restarts reached a root bound: a
    /// racing probe can restart a search while its root LP still runs (ex10), and the restarted
    /// root then carries no floor. Its progress line must still say it restarted.
    #[test]
    fn a_restart_without_a_root_bound_is_still_a_restart() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        b.add_constraint("r", &[(x, 1.0)], 0.0, 1.0);
        let lp = b.build().unwrap();
        let opts = Options::default();
        let first = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none()).with_floor(None);
        assert!(!first.restarted());
        let floorless = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none())
            .with_floor(None)
            .with_restarted(true);
        assert!(floorless.restarted());
        let floored =
            Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none()).with_floor(Some(0.0));
        assert!(floored.restarted());
    }

    /// The restarted model with no point at all: the seed is the answer, and the search reports
    /// it rather than an empty point.
    #[test]
    fn an_infeasible_pure_lp_keeps_the_seed() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        b.add_constraint("r", &[(x, 1.0)], 2.0, f64::INFINITY);
        let lp = b.build().unwrap();
        let opts = Options {
            workers: Some(1),
            presolve: false,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        assert!(shared.offer(
            Incumbent {
                x: vec![0.5],
                objective: 0.5,
            },
            false,
            Found::Offered
        ));
        let out = racer.solve_as_pure_lp();
        assert_eq!(out.status, Status::Infeasible);
        assert!(
            out.lp_point.is_none(),
            "the seed is reported, not an empty point"
        );
    }

    /// A heuristic's point is polished before it is offered, so its continuous columns sit at the
    /// LP's vertex and not anywhere inside the feasibility tolerance. Once the search has halted
    /// the polish LP would stop at once, so no point comes back: the unpolished one reads better
    /// than the optimum (Local-MIP's points after the halt were installed as a wrong optimum).
    #[test]
    fn a_point_whose_polish_the_halt_stopped_is_not_offered() {
        // min s  s.t.  3x + s >= 4,  x integer in [0, 2],  s in [0, 10]: at x = 1 the vertex is
        // s = 1, and s = 0.9999995 is inside the tolerance and reads below it.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 2.0);
        let s = b.add_var("s", 1.0, 0.0, 10.0);
        b.add_constraint("r", &[(x, 3.0), (s, 1.0)], 4.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Continuous];
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        let slack = [1.0, 0.999_999_5];
        let polished = racer.polished(&slack).expect("a running search polishes");
        assert!((polished[1] - 1.0).abs() < 1e-9, "the vertex: {polished:?}");
        shared.halt(Halt::Proven);
        assert_eq!(
            racer.polished(&slack),
            None,
            "after the halt the unpolished point is not handed back"
        );
    }

    /// Local-MIP from an incumbent is an arm of the time budget: with the budget on, a run that
    /// spent the arm's share keeps the next from starting until the tree's time earns it back.
    #[test]
    fn local_mip_from_an_incumbent_is_held_to_the_time_budget() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(1),
            local_mip: true,
            heuristic_budget_share: 0.1,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        let inc = |x: [f64; 2], objective: f64| Incumbent {
            x: x.to_vec(),
            objective,
        };
        // A run that already spent its share with no tree time behind it.
        shared
            .ledger()
            .charge(schedule::LOCAL_MIP, Duration::from_millis(5), false);
        assert!(shared.offer(inc([0.0, 1.0], 2.0), false, Found::Offered));
        // Local-MIP starts from the incumbent's point in the searched model.
        shared.set_search_point(vec![0.0, 1.0]);
        let mut runs = LocalRuns::default();
        racer.local_mip(&mut runs);
        assert_eq!(racer.stats.local_mip_runs, 0, "the arm's share is spent");
        shared.ledger().add_tree(Duration::from_secs(1_000));
        racer.local_mip(&mut runs);
        assert_eq!(
            racer.stats.local_mip_runs, 1,
            "the tree's time earned it back"
        );
        assert_eq!(shared.ledger().account(schedule::LOCAL_MIP).calls, 2);
    }

    /// With the default single slot, a second point is dropped while the first waits.
    #[test]
    fn the_single_slot_drops_a_point_while_one_waits() {
        let lp = binary_knapsack();
        let opts = Options {
            // The single slot and its dedicated worker (the defaults are the value queue and
            // the pool).
            heuristic_queue_capacity: 1,
            heuristic_pool: false,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none())
            .with_heur_queue(true, HeurTime::Thread);
        assert!(shared.try_post(1.0, || job(false)));
        assert!(!shared.try_post(1.0, || job(false)), "the slot is full");
        assert!(shared.wait_job().is_some());
        assert!(!shared.job_waiting());
    }

    /// The knapsack the closed-root phase finds a point on: a fractional root whose integral
    /// columns sit at 0 or 1, so RENS around it has room for an integer point.
    fn fractional_knapsack() -> Model {
        let mut b = ModelBuilder::new();
        b.sense(crate::lp::Sense::Maximize);
        let w = [3.0, 4.0, 5.0, 6.0, 7.0, 3.0, 2.0, 5.0];
        let v = [4.0, 5.0, 7.0, 8.0, 9.0, 3.0, 2.0, 6.0];
        let x: Vec<_> = (0..w.len())
            .map(|i| b.add_var(format!("x{i}"), v[i], 0.0, 1.0))
            .collect();
        let row: Vec<_> = x.iter().zip(&w).map(|(&c, &a)| (c, a)).collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, 17.0);
        b.add_constraint(
            "pick",
            &[(x[0], 1.0), (x[2], 1.0), (x[4], 1.0)],
            f64::NEG_INFINITY,
            2.0,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; w.len()];
        lp
    }

    /// A lone racer runs the worker's heuristics itself, and a search run inside another runs
    /// none of them: a sub-MIP starts no sub-MIP of its own ([`Shared::nested`]).
    #[test]
    fn a_search_run_inside_another_runs_no_heuristics_of_a_lone_racer() {
        let lp = fractional_knapsack();
        let opts = Options {
            workers: Some(1),
            presolve: false,
            // No root walk and no root cuts: the root stays fractional and the tree branches.
            fix_propagate: false,
            root_cuts: false,
            closed_root: false,
            heuristic_queue: true,
            heuristic_queue_one_racer: true,
            feasibility_jump: true,
            ..Options::default()
        };
        let top = search_with(&lp, &opts, Pseudocost::default());
        assert_eq!(top.status, Status::Optimal);
        assert!(top.nodes > 1, "the tree must branch: {} nodes", top.nodes);
        assert!(top.fj_runs > 0, "the lone racer ran feasibility jump");
        let outer = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let inner = solve_within(&lp, &opts, Pseudocost::default(), &outer.as_outer(), 1);
        assert_eq!(inner.status, Status::Optimal);
        assert!(
            inner.nodes > 1,
            "the tree must branch: {} nodes",
            inner.nodes
        );
        assert_eq!((inner.fj_runs, inner.heur_jobs), (0, 0));
    }

    /// A lone racer that runs the worker's heuristics itself keeps the incumbent's point, as the
    /// queue does, so its node jobs search a RINS neighbourhood with a bound to beat; without the
    /// point each was a RENS around the node's point that found the incumbent again, and counted
    /// it as one.
    #[test]
    fn a_lone_racer_keeps_the_incumbents_point_for_its_node_jobs() {
        let lp = fractional_knapsack();
        let lone = Options {
            workers: Some(1),
            heuristic_queue: true,
            heuristic_queue_one_racer: true,
            ..Options::default()
        };
        assert!(!lone.sub_mip && lone.heuristics.is_empty());
        let shared = Shared::new(&lp, None, &lone, -1.0, 1, MemoryWatch::none());
        assert!(shared.lone_heuristics() && shared.keeps_search_point());
        let off = Options {
            heuristic_queue_one_racer: false,
            ..lone.clone()
        };
        let shared = Shared::new(&lp, None, &off, -1.0, 1, MemoryWatch::none());
        assert!(!shared.lone_heuristics() && !shared.keeps_search_point());
    }

    /// A strongly correlated knapsack over three rows, thirty items: with no root cuts its tree
    /// runs to hundreds of nodes.
    fn long_knapsack() -> Model {
        let mut b = ModelBuilder::new();
        b.sense(crate::lp::Sense::Maximize);
        let mut seed = 12_345u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            10.0 + ((seed >> 33) % 90) as f64
        };
        let w: Vec<[f64; 3]> = (0..30).map(|_| [draw(), draw(), draw()]).collect();
        let x: Vec<_> = (0..30)
            .map(|i| b.add_var(format!("x{i}"), w[i][0] + 10.0, 0.0, 1.0))
            .collect();
        for r in 0..3 {
            let row: Vec<_> = x.iter().zip(&w).map(|(&c, wi)| (c, wi[r])).collect();
            let cap = 0.5 * w.iter().map(|wi| wi[r]).sum::<f64>();
            b.add_constraint(format!("cap{r}"), &row, f64::NEG_INFINITY, cap.floor());
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 30];
        lp
    }

    /// A lone racer's node jobs find only points better than the incumbent, so a sub-MIP does not
    /// return a point after nearly every node, and `heur_incumbents` counts installs only. On the
    /// carry before this fix every node job was a RENS that found the incumbent again.
    #[test]
    fn a_lone_racers_node_jobs_find_only_better_points() {
        let lp = long_knapsack();
        let opts = Options {
            workers: Some(1),
            presolve: false,
            fix_propagate: false,
            root_cuts: false,
            closed_root: false,
            heuristic_queue: true,
            heuristic_queue_one_racer: true,
            // Feasibility jump's point would leave the sub-MIP on RENS until a better one lands.
            feasibility_jump: false,
            local_mip: false,
            // The test counts node jobs: a lone racer's budget would drop most of them.
            heuristic_budget_share_one_racer: 0.0,
            // No mutation: its points count as incumbents but not as the sub-MIP's finds, which
            // the last assertion compares.
            mutation: false,
            node_limit: Some(300),
            ..Options::default()
        };
        let sol = search_with(&lp, &opts, Pseudocost::default());
        eprintln!(
            "nodes {} sub_mip_runs {} sub_mip_found {} heur_incumbents {} heur_jobs {} kind {}",
            sol.nodes,
            sol.sub_mip_runs,
            sol.sub_mip_found,
            sol.heur_incumbents,
            sol.heur_jobs,
            sol.sub_mip_kind
        );
        assert!(
            sol.heur_jobs > 10,
            "the racer ran node jobs: {}",
            sol.heur_jobs
        );
        assert!(
            4 * sol.sub_mip_found <= sol.heur_jobs,
            "{} of {} node jobs found a point",
            sol.sub_mip_found,
            sol.heur_jobs
        );
        assert!(sol.heur_incumbents <= sol.sub_mip_found + 1);
    }

    /// A search run inside another races the threads its caller grants, never more than its
    /// options ask for, and starts no thread beside them: it never takes the search that started
    /// it over its thread budget.
    #[test]
    fn a_search_run_inside_another_races_only_the_threads_it_is_granted() {
        let lp = fractional_knapsack();
        let opts = Options {
            workers: Some(4),
            presolve: false,
            fix_propagate: false,
            root_cuts: false,
            closed_root: false,
            heuristic_queue: true,
            probing_cutoff: true,
            root_lp: RootLp::Race,
            // The dedicated worker this test counts (the pool, on by default, has none).
            heuristic_queue_capacity: 1,
            heuristic_pool: false,
            ..Options::default()
        };
        let top = search_with(&lp, &opts, Pseudocost::default());
        // The outer search takes the four threads it is given, one of them the worker's.
        assert_eq!((top.racers, top.heur_worker), (3, true));
        let outer = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        for (granted, raced) in [(0, 1), (1, 1), (3, 3), (9, 4)] {
            let inner = solve_within(
                &lp,
                &opts,
                Pseudocost::default(),
                &outer.as_outer(),
                granted,
            );
            assert_eq!(inner.status, Status::Optimal);
            assert_eq!(inner.racers, raced, "{granted} threads granted");
            assert!(!inner.heur_worker, "no heuristics worker beside it");
        }
        let nested = nested_options(&opts, 1);
        assert!(!nested.probing_cutoff, "no cutoff prober beside it");
        // Probing after a restart is the outer search's: inside it, a sub-MIP's node budget
        // would go to restarts (neos-885086's sub-MIPs ended at half their budget and found
        // fewer points).
        let again = Options {
            restart_probe_again: true,
            ..opts.clone()
        };
        assert!(
            !nested_options(&again, 1).restart_probe_again,
            "a nested search does not probe again after a restart"
        );
        assert_eq!(
            nested.root_lp,
            RootLp::Dual,
            "no interior-point thread at its root"
        );
        let ipm = Options {
            root_lp: RootLp::Ipm,
            ..opts.clone()
        };
        assert_eq!(
            nested_options(&ipm, 1).root_lp,
            RootLp::Ipm,
            "a lone method keeps its thread"
        );
    }

    /// The sub-search profile is exactly these overrides of the outer search's options, and no
    /// other field differs: the racer cap, no heuristics queue, no cutoff probing, no probing
    /// after a restart, a root LP that races no interior-point thread, and no restart. A change
    /// to the profile changes this list.
    #[test]
    fn the_sub_search_profile_overrides_exactly_its_listed_fields() {
        let opts = Options {
            workers: Some(4),
            ..Options::default()
        };
        let nested = nested_options(&opts, 2);
        let listed = Options {
            workers: nested.workers,
            racers: nested.racers,
            heuristic_workers: nested.heuristic_workers,
            jumpers: nested.jumpers,
            heuristic_queue: nested.heuristic_queue,
            probing_cutoff: nested.probing_cutoff,
            restart_probe_again: nested.restart_probe_again,
            root_lp: nested.root_lp,
            restart: nested.restart,
            ..opts.clone()
        };
        assert_eq!(format!("{nested:?}"), format!("{listed:?}"));
        assert_eq!(
            (
                nested.workers,
                nested.racers,
                nested.heuristic_queue,
                nested.probing_cutoff,
                nested.restart
            ),
            (Some(2), Share::Auto, false, false, false)
        );
    }

    /// A search run inside another ([`solve_within`]) stops once that search halts.
    #[test]
    fn a_search_run_inside_another_stops_when_it_halts() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(1),
            presolve: false,
            root_cuts: false,
            ..Options::default()
        };
        let outer = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let inner = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none())
            .within(Some(&outer.as_outer()));
        assert!(!inner.stop_requested());
        outer.halt(Halt::Proven);
        assert!(inner.stop_requested());
        // The search itself stops between its stages: after presolve, or before its root LP.
        for presolve in [true, false] {
            let opts = Options {
                presolve,
                ..opts.clone()
            };
            let sol = solve_within(&lp, &opts, Pseudocost::default(), &outer.as_outer(), 1);
            assert_eq!(sol.status, Status::Stopped, "presolve {presolve}");
            assert_eq!(sol.nodes, 0, "presolve {presolve}: no LP solved");
        }
    }

    /// A search run inside another does not restart on its root's fixings: it is run for a point
    /// within a node budget, and a restart would spend that budget on a second root.
    #[test]
    fn a_search_run_inside_another_does_not_restart_on_its_roots_fixings() {
        let mut seed = 91u64;
        let mut int = |lo: i64, hi: i64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            lo + ((seed >> 33) % (hi - lo + 1) as u64) as i64
        };
        let mut restarted = 0;
        for model in 0..20 {
            // Forty items of weights 10 to 60 and value-to-weight ratios 0.7 to 1.3, capacity
            // half the total weight: once the root holds a point, its reduced costs fix the
            // items far from the ratio at the capacity.
            let w: Vec<i64> = (0..40).map(|_| int(10, 60)).collect();
            let mut b = ModelBuilder::new();
            b.sense(Sense::Maximize);
            let row: Vec<_> = w
                .iter()
                .enumerate()
                .map(|(j, &a)| {
                    let v = (a * int(70, 130) / 100) as f64;
                    (b.add_var(format!("x{j}"), v, 0.0, 1.0), a as f64)
                })
                .collect();
            let cap = w.iter().sum::<i64>() / 2;
            b.add_constraint("cap", &row, f64::NEG_INFINITY, cap as f64);
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Binary; 40];
            let opts = Options {
                workers: Some(1),
                restart: true,
                // Any root fixing restarts.
                restart_min_fixed_share: 1e-9,
                ..Options::default()
            };
            let top = search_with(&lp, &opts, Pseudocost::default());
            assert_eq!(top.status, Status::Optimal, "model {model}");
            restarted += usize::from(top.restarts > 0);
            let outer = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
            let inner = solve_within(&lp, &opts, Pseudocost::default(), &outer.as_outer(), 1);
            assert_eq!(inner.status, Status::Optimal, "model {model}");
            assert_eq!(
                inner.restarts, 0,
                "model {model}: the search run inside another restarted"
            );
            assert!(
                (inner.objective - top.objective).abs() <= 1e-6 * top.objective.abs().max(1.0),
                "model {model}: {} inside, {} alone",
                inner.objective,
                top.objective
            );
        }
        eprintln!("{restarted} of 20 searches of their own restarted");
        assert!(restarted > 0, "no search of its own restarted");
    }

    /// A search run inside another stops its root LP once the outer search halts: the outer
    /// search returns only when the inner one does, so a root LP that ran on would hold it.
    #[test]
    fn a_search_run_inside_another_stops_its_root_lp_when_the_outer_one_halts() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let outer = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let inner = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none())
            .within(Some(&outer.as_outer()));
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &inner, 0, MostFractional, &mut quiet);
        assert_eq!(racer.solve_root_lp(&lp, None).status, LpStatus::Optimal);
        outer.halt(Halt::Proven);
        let stopped = racer.solve_root_lp(&lp, None);
        assert_eq!(
            stopped.stop_reason,
            StopReason::Stopped,
            "{:?}",
            stopped.status
        );
    }

    #[test]
    fn an_empty_restarted_model_is_infeasible_without_an_incumbent_and_optimal_with_one() {
        // Probing can restart the search before any incumbent exists. When presolve then proves
        // the restarted model empty, the model holds no integer point: the answer is
        // `Infeasible`, never an `Optimal` with no point behind it.
        let lp = binary_knapsack();
        let mut none = finish(
            Shared::new(&lp, None, &Options::default(), -1.0, 1, MemoryWatch::none()),
            Outcome::at_root(Status::Unknown, f64::NAN),
        );
        assert!(none.objective.is_nan());
        restarted_model_is_empty(&mut none, lp.sense);
        assert_eq!(none.status, Status::Infeasible);
        // With an incumbent, that incumbent is the optimum.
        let mut some = none.clone();
        some.objective = 3.0;
        some.x = vec![1.0, 0.0];
        restarted_model_is_empty(&mut some, lp.sense);
        assert_eq!(some.status, Status::Optimal);
        assert!((some.dual_bound - 3.0).abs() < 1e-12);
    }

    #[test]
    fn a_restarted_search_reports_the_first_symmetry_pass() {
        // A restart searches a model that already carries the first pass's Schreier–Sims cuts,
        // so the restarted search's own pass finds the model asymmetric. The result reports the
        // pass that found the generators and added the cuts.
        let lp = binary_knapsack();
        let solution = || {
            finish(
                Shared::new(&lp, None, &Options::default(), -1.0, 1, MemoryWatch::none()),
                Outcome::at_root(Status::Unknown, f64::NAN),
            )
        };
        let mut first = solution();
        first.symmetry = SymmetryReport {
            stop: symmetry::SymmetryStop::Done,
            generators: 6,
            moved_columns: 24,
            leaders: 3,
            leaders_not_binary: 0,
            cuts: 9,
            fixed: 7,
            orbitopes: 1,
            orbitope_fixed: 3,
            orbitopes_passed: 0,
            orbitopes_dropped: 0,
            lexred: 0,
            orbital: 0,
            sizing: symmetry::Sizing::default(),
            secs: 1e-4,
            choice: ChainChoice::NotRead,
            read_secs: 0.0,
        };
        let mut later = solution();
        later.symmetry = SymmetryReport {
            stop: symmetry::SymmetryStop::Asymmetric,
            ..SymmetryReport::OFF
        };
        carry_first_race(&mut later, &first);
        assert_eq!(later.symmetry, first.symmetry);
        // A restarted search that looked for symmetry again spent time on it, and one whose
        // presolve did not let it carry an orbitope dropped it: both are added to the report.
        let mut again = solution();
        again.symmetry = SymmetryReport {
            stop: symmetry::SymmetryStop::Done,
            generators: 2,
            orbitopes_dropped: 1,
            secs: 0.25,
            read_secs: 0.5,
            ..SymmetryReport::OFF
        };
        carry_first_race(&mut again, &first);
        assert_eq!(
            again.symmetry,
            SymmetryReport {
                orbitopes_dropped: 1,
                secs: 1e-4 + 0.75,
                ..first.symmetry
            }
        );
    }

    /// A search stopped before any racer published a bound reports the root LP's bound when the
    /// root solved, and the vacuous bound when it did not: never the incumbent's objective, which
    /// claims an optimality nothing proved. Before the fix both cases reported the
    /// incumbent as the bound.
    #[test]
    fn a_search_stopped_before_any_bound_reports_no_unproved_bound() {
        // Minimise x + y over binaries with x + y >= 1; the incumbent the search holds is 10.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        b.add_constraint("cover", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let opts = Options::default();
        let stopped = |root_cut_bound: f64| {
            let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
            assert!(shared.offer(
                Incumbent {
                    x: vec![0.0; lp.num_cols()],
                    objective: 10.0,
                },
                false,
                Found::Offered
            ));
            let mut o = Outcome::at_root(Status::MemLimit, f64::NAN);
            o.root.cut_bound = root_cut_bound;
            finish(shared, o)
        };
        let none = stopped(f64::NAN);
        assert_eq!(none.objective, 10.0);
        assert_eq!(none.dual_bound, f64::NEG_INFINITY, "no bound was proved");
        assert!(none.gap.is_infinite());
        let root = stopped(8.0);
        assert_eq!(root.dual_bound, 8.0, "the root LP's bound");
        assert!((root.gap - 0.2).abs() < 1e-12, "{}", root.gap);
    }

    /// A restarted search stopped by a limit before its root gave a bound reports the first
    /// search's bound and a finite gap, not the incumbent as its bound with an infinite gap.
    /// Before the fix, a memory limit read during a restarted root reported no gap
    /// (`full_memory_stops_the_search_with_memlimit_and_a_sound_bound`, four racers).
    #[test]
    fn a_restarted_search_stopped_without_a_bound_keeps_the_first_bound() {
        let lp = binary_knapsack();
        let solution = || {
            finish(
                Shared::new(&lp, None, &Options::default(), -1.0, 1, MemoryWatch::none()),
                Outcome::at_root(Status::Unknown, f64::NAN),
            )
        };
        let mut first = solution();
        first.status = Status::MemLimit;
        first.objective = 10.0;
        first.dual_bound = 12.0;
        first.gap = 2.0 / 10.0;
        let mut later = solution();
        later.status = Status::MemLimit;
        later.objective = 11.0;
        later.dual_bound = 11.0;
        later.gap = f64::INFINITY;
        keep_the_first_bound(&mut later, &first);
        assert_eq!(later.dual_bound, 12.0);
        assert!((later.gap - 1.0 / 11.0).abs() < 1e-12, "{}", later.gap);
        // A restarted search with a bound of its own keeps it.
        let mut own = solution();
        own.status = Status::TimeLimit;
        own.objective = 11.0;
        own.dual_bound = 11.5;
        own.gap = 0.5 / 11.0;
        keep_the_first_bound(&mut own, &first);
        assert_eq!(own.dual_bound, 11.5);
    }

    /// The first search's heuristics, level-2 imports and plugin contributors are the solve's
    /// work too: a restart adds them to the restarted search's report rather than dropping them.
    #[test]
    fn a_restart_reports_the_first_search_heuristic_work_and_contributors() {
        let lp = binary_knapsack();
        let solution = || {
            finish(
                Shared::new(&lp, None, &Options::default(), -1.0, 1, MemoryWatch::none()),
                Outcome::at_root(Status::Unknown, f64::NAN),
            )
        };
        let mut first = solution();
        first.fp_pumps = 3;
        first.fixprop_walks = 2;
        first.level2_imports = 1;
        first.contributors = vec!["a@1".into(), "b@1".into()];
        let mut later = solution();
        later.fp_pumps = 1;
        later.contributors = vec!["b@1".into()];
        carry_first_race(&mut later, &first);
        assert_eq!(later.fp_pumps, 4);
        assert_eq!(later.fixprop_walks, 2);
        assert_eq!(later.level2_imports, 1);
        assert_eq!(later.contributors, ["b@1", "a@1"]);
    }

    /// Generators offered to the chain and to orbital fixing are handled by one of them: until
    /// the root chooses, the offer stands and orbital fixing has its generators; a kept chain
    /// leaves orbital fixing none, and a chain not kept leaves them, and either way the offer is
    /// spent.
    #[test]
    fn a_kept_chain_leaves_orbital_fixing_no_generators() {
        let lp = binary_knapsack();
        let opts = Options::default();
        let gens = vec![vec![1u32, 0, 2]];
        let offer = ChainOffer {
            cuts: Vec::new(),
            fixed: vec![1],
            leaders: 1,
        };
        let shared = || {
            Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none())
                .with_orbital(&gens)
                .with_chain(Some(&offer))
        };
        let pending = shared();
        assert!(pending.chain_offer().is_some());
        assert_eq!(pending.orbital().len(), 1);
        assert_eq!(pending.chain_kept(), None);
        let kept = shared();
        kept.keep_chain(true, 0.25);
        assert!(kept.orbital().is_empty());
        assert!(kept.chain_offer().is_none());
        assert_eq!(kept.chain_kept(), Some((true, 0.25)));
        // The first choice stands.
        kept.keep_chain(false, 1.0);
        assert!(kept.orbital().is_empty());
        let left = shared();
        left.keep_chain(false, 0.5);
        assert_eq!(left.orbital().len(), 1);
        assert!(left.chain_offer().is_none());
        // The result reports the choice the root made.
        let sol = finish(left, Outcome::at_root(Status::Unknown, f64::NAN));
        assert_eq!(sol.symmetry.choice, ChainChoice::Orbital);
        assert_eq!(sol.symmetry.read_secs, 0.5);
    }

    /// Two identical binaries `x0`, `x1` in both rows of a set partition, at one cost: the MIP
    /// presolve fixes one of the twins, which keeps an optimum and drops the one that uses the
    /// other twin. An orbitope over the twins would keep only one of the two as well, and need
    /// not keep the same one, so a search of the presolved model carries no orbitope. Past a
    /// presolve that reduces nothing the orbitope is carried as it is.
    #[test]
    fn an_orbitope_is_not_carried_past_a_presolve_that_keeps_one_optimum() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..4)
            .map(|j| b.add_var(format!("x{j}"), if j < 2 { 3.0 } else { 4.0 }, 0.0, 1.0))
            .collect();
        b.add_constraint("r0", &[(x[0], 1.0), (x[1], 1.0), (x[2], 1.0)], 1.0, 1.0);
        b.add_constraint("r1", &[(x[0], 1.0), (x[1], 1.0), (x[3], 1.0)], 1.0, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 4];
        let orbitopes = [PackingOrbitope {
            rows: vec![vec![0, 1]],
        }];
        let reduced = DefaultPresolve::shipped()
            .mip_mode(1e-6, 1e-6)
            .dominated_pairs(true)
            .presolve(&lp);
        assert_eq!(reduced.dominated_twins, 1, "the presolve fixes a twin");
        assert!(!reduced.keeps_every_optimum());
        let map = reduced.reductions.reduced_columns();
        assert_eq!(
            orbitopes_through(&orbitopes, &reduced, &map, &lp),
            (Vec::new(), 1)
        );
        let same = crate::lp::presolve::IdentityPresolve.presolve(&lp);
        assert!(same.keeps_every_optimum());
        let map = same.reductions.reduced_columns();
        assert_eq!(
            orbitopes_through(&orbitopes, &same, &map, &lp),
            (orbitopes.to_vec(), 0)
        );
    }

    #[test]
    fn a_restarted_search_whose_model_holds_no_point_answers_with_its_incumbent() {
        // A restart searches the model the root fixing left, from the incumbent so far. When
        // that model holds no point at all (here its capacity row asks for more than every item
        // weighs), no point beats the incumbent: the answer is the incumbent, proved optimal.
        let orig = binary_knapsack();
        let mut empty = orig.clone();
        empty.row_lower[0] = 8.0;
        let seed = Incumbent {
            x: vec![1.0, 0.0],
            objective: 3.0,
        };
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let sol = race_restarting(
            &empty,
            &orig,
            None,
            Some(seed),
            Carried::default(),
            false,
            &opts,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
            0,
        );
        assert_eq!(sol.status, Status::Optimal);
        assert!((sol.objective - 3.0).abs() < 1e-9);
        assert_eq!(sol.x, vec![1.0, 0.0]);
    }

    #[test]
    fn a_candidate_the_original_rejects_once_postsolved_is_counted_and_never_installed() {
        // The racers search the model itself, but through a postsolve that moves x past its
        // upper bound: every candidate verifies on the searched model and fails on the original.
        let lp = binary_knapsack();
        let corrupt = |x: &[f64]| {
            let mut out = x.to_vec();
            out[0] += 1.0;
            out
        };
        let opts = Options {
            workers: Some(1), // one racer: the rejected leaves and the node count are then exact
            // No queue on the racer: feasibility jump's point x = 0 is one the corrupt postsolve
            // maps to a feasible point, and the test needs every candidate to fail.
            heuristic_queue_one_racer: false,
            ..Options::default()
        };
        let (sol, _) = race_on(
            &lp,
            &lp,
            Some(&corrupt),
            None,
            Carried::default(),
            false,
            false,
            &opts,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        assert!(sol.postsolve_rejects > 0, "a candidate was rejected");
        assert!(sol.x.is_empty(), "no rejected point was installed");
        assert!(sol.objective.is_nan());
        assert_ne!(
            sol.status,
            Status::Optimal,
            "a leaf whose point was rejected leaves its node unresolved"
        );
        assert!(sol.unresolved_nodes > 0);
        // The same search through the identity postsolve installs the optimum.
        let identity = |x: &[f64]| x.to_vec();
        let (sol, _) = race_on(
            &lp,
            &lp,
            Some(&identity),
            None,
            Carried::default(),
            false,
            false,
            &opts,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        assert_eq!(sol.status, Status::Optimal);
        assert_eq!(sol.postsolve_rejects, 0);
        assert!((sol.objective - 3.0).abs() < 1e-9);
    }

    #[test]
    fn a_presolved_search_a_reject_leaves_unproven_searches_the_model_as_given() {
        // The postsolve moves x past its upper bound, so the original model rejects every
        // candidate and the presolved search proves nothing; the search of the model as given
        // then proves the optimum, 3.
        let lp = binary_knapsack();
        let corrupt = |x: &[f64]| {
            let mut out = x.to_vec();
            out[0] += 1.0;
            out
        };
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let (sol, as_given) = race_presolved(
            &lp,
            &lp,
            &corrupt,
            &opts,
            &mut MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        assert!(as_given);
        assert!(sol.postsolve_rejects > 0);
        assert_eq!(sol.status, Status::Optimal);
        assert!((sol.objective - 3.0).abs() < 1e-9);
        // Through the identity postsolve nothing is rejected and the presolved search stands.
        let identity = |x: &[f64]| x.to_vec();
        let (sol, as_given) = race_presolved(
            &lp,
            &lp,
            &identity,
            &opts,
            &mut MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        assert!(!as_given);
        assert_eq!(sol.status, Status::Optimal);
    }

    #[test]
    fn a_node_whose_integral_looking_point_fails_verification_is_split_not_closed() {
        let (lp, sol) = linked_with_an_unverifiable_point();
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        assert!(racer.process_solved(None, 0, &[], &sol, &[]).is_none());
        assert_eq!(racer.stats.failed_verifications, 1);
        // Both halves of y's domain are stored: y = 0 (where the point is) and y = 1.
        let stored = usize::from(racer.plunge.is_some()) + racer.tree.open_len();
        assert_eq!(stored, 2, "the node was closed with its subtree");
    }

    #[test]
    fn a_fixed_node_whose_point_fails_verification_is_re_solved_cold() {
        let (lp, sol) = linked_with_an_unverifiable_point();
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        // y fixed at 0 in the node's box: nothing is left to split. The cold re-solve finds
        // x = 0, which verifies and is the subtree's optimum.
        assert!(
            racer
                .process_solved(None, 0, &[(1, 0.0, 0.0)], &sol, &[])
                .is_none()
        );
        assert_eq!(racer.stats.failed_verifications, 1);
        assert_eq!(racer.stats.node_retries, 1);
        assert_eq!(racer.stats.unresolved_nodes, 0);
        assert_eq!(shared.incumbent_objective(), Some(0.0));
        assert_eq!(
            usize::from(racer.plunge.is_some()) + racer.tree.open_len(),
            0
        );
    }

    #[test]
    fn a_node_the_check_never_accepts_keeps_the_search_from_claiming_optimal() {
        // Maximize x + y over x, y ∈ {0, 1} with 0.1x + 0.2y ≤ 0.3. In f64 the activity at
        // (1, 1) is 0.30000000000000004: the LP accepts it within its tolerance, and the check,
        // made exact here (`feas_tol = 0`), never does — not at the node, not after the cold
        // re-solve. That node stays unresolved: the search finds 1 and may not call it optimal,
        // and its bound, 2, stays in the dual bound.
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        b.add_constraint("r", &[(x, 0.1), (y, 0.2)], f64::NEG_INFINITY, 0.3);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        // An exact check: the premise needs it (the default tolerance accepts the point). Presolve
        // off: the premise is the check on the searched model, which presolve would move to the
        // postsolve's check on the original.
        // The dual-simplex root: the premise is the dual simplex's root point and basis, and a
        // raced root can take the interior-point method's.
        // Coefficient strengthening off: with the tolerance at zero the row's excess of one
        // rounding error counts, the pass rewrites the row, and the LP of the rewritten row
        // never proposes (1, 1).
        let opts = Options {
            workers: Some(1),
            feas_tol: 0.0,
            presolve: false,
            root_lp: RootLp::Dual,
            coefficient_strengthening: false,
            ..Options::default()
        };
        let got = search_with(&lp, &opts, MostFractional);
        assert_eq!(got.status, Status::Unknown);
        assert_eq!(got.unresolved_nodes, 1);
        assert_eq!(got.objective, 1.0);
        assert_eq!(got.dual_bound, 2.0);
    }

    /// A gap stop that finds, at the merge, every open bound at or above the incumbent reports
    /// `optimal`: the proof is complete. With a bound below the incumbent it stays `gaplimit`.
    #[test]
    fn a_gap_stop_whose_bound_meets_the_incumbent_is_optimal() {
        let mut b = ModelBuilder::new();
        // min −x: the objective's floor is −1, below the incumbent at 0, so the floor's proof
        // (`Shared::offer`) does not end the search before the gap stop does.
        let x = b.add_var("x", -1.0, 0.0, 1.0);
        b.add_constraint("r", &[(x, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary];
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        for (open, want) in [
            (f64::INFINITY, Status::Optimal),
            (0.0, Status::Optimal),
            (-0.5, Status::GapLimit),
        ] {
            let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
            let mut quiet = Silent;
            let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
            let inc = Incumbent {
                x: vec![0.0],
                objective: 0.0,
            };
            assert!(shared.offer(inc, true, Found::Offered));
            // The racer holds one node open at bound `open` when the gap stop ends it.
            racer.in_flight = open;
            let o = merge(&shared, vec![racer.end_race(Stop::Gap)]);
            assert_eq!(o.status, want, "open bound {open}");
        }
    }

    /// A search proved while its root LP runs (the cutoff prober proves a heuristic's point
    /// optimal) still reports its root, with the proven bound; a search halted at its root for a
    /// limit reports none. Here the proof, and the limit, are recorded before the root LP starts,
    /// so the root LP stops at once whatever the timing.
    #[test]
    fn a_search_proved_during_its_root_lp_reports_its_root() {
        /// The root event's dual bound, when there was one.
        #[derive(Default)]
        struct Root(Option<Option<f64>>);
        impl Reporter for Root {
            const ACTIVE: bool = true;
            fn on_root(&mut self, e: &SearchEvent) {
                self.0 = Some(e.dual_bound);
            }
        }
        // min −3x − 2y  s.t.  3x + 4y ≤ 6,  x, y binary: the optimum is −3 at (1, 0).
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -3.0, 0.0, 1.0);
        let y = b.add_var("y", -2.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let opts = Options {
            workers: Some(1),
            root_lp: RootLp::Dual,
            ..Options::default()
        };
        for (halt, want) in [(Halt::Proven, Some(Some(-3.0))), (Halt::Time, None)] {
            let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
            assert!(shared.offer(
                Incumbent {
                    x: vec![1.0, 0.0],
                    objective: -3.0,
                },
                false,
                Found::Offered
            ));
            shared.halt(halt);
            let mut root = Root::default();
            let o = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut root).run();
            // The premise: the root LP never concluded, so the search ended in the halted branch.
            assert!(o.root.lp_bound.is_nan(), "{halt:?}: the root LP concluded");
            assert_eq!(root.0, want, "{halt:?}");
        }
    }

    /// An incumbent within the gap limit of the root LP's bound ends the search at the root, before
    /// its cut loop: the tree's loop would stop at its first node on the same gap, after the root's
    /// cuts and processing had been paid for.
    #[test]
    fn an_incumbent_within_the_gap_of_the_root_lp_stops_the_search_at_the_root() {
        // min −3x − 2y  s.t.  3x + 4y ≤ 6,  x, y binary: the root LP is −4.5, the incumbent −3,
        // a gap of 1.5 over |−3|, which a gap limit of 0.5 accepts.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -3.0, 0.0, 1.0);
        let y = b.add_var("y", -2.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let opts = Options {
            workers: Some(1),
            mip_gap: 0.5,
            root_lp: RootLp::Dual,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        assert!(shared.offer(
            Incumbent {
                x: vec![1.0, 0.0],
                objective: -3.0,
            },
            false,
            Found::Offered
        ));
        let mut quiet = Silent;
        let o = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet).run();
        let o = merge(&shared, vec![o]);
        assert_eq!(o.status, Status::GapLimit);
        assert!(
            (o.root.lp_bound + 4.5).abs() < 1e-9,
            "the root LP concluded at {}",
            o.root.lp_bound
        );
        assert_eq!(o.root.cut_rounds, 0, "the cut loop ran");
        assert!(
            (o.dual_key + 4.5).abs() < 1e-9,
            "the bound reported is the root LP's, not {}",
            o.dual_key
        );
    }

    /// The root event carries the root's LP bound when an incumbent came first: the root is in
    /// flight until it is processed, so the incumbent does not stand in for the dual bound and
    /// the gap is the root's, not zero.
    #[test]
    fn the_root_event_reports_the_root_bound_beside_an_earlier_incumbent() {
        /// The dual bound and the gap the root event carried.
        #[derive(Default)]
        struct Root(Option<(Option<f64>, Option<f64>)>);
        impl Reporter for Root {
            const ACTIVE: bool = true;
            fn on_root(&mut self, e: &SearchEvent) {
                self.0 = Some((e.dual_bound, e.gap));
            }
        }
        // min −3x − 2y  s.t.  3x + 4y ≤ 6,  x, y binary: the root LP is −4.5 at (1, 3/4), and the
        // objective's floor, −5, is below the incumbent at 0, so the incumbent does not end the
        // search before the root.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -3.0, 0.0, 1.0);
        let y = b.add_var("y", -2.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        // No cuts: the root's bound is its LP's, the dual simplex's exactly.
        let opts = Options {
            workers: Some(1),
            root_cuts: false,
            root_lp: RootLp::Dual,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        // An incumbent found before the root, as a heuristic beside the root LP finds one.
        assert!(shared.offer(
            Incumbent {
                x: vec![0.0, 0.0],
                objective: 0.0,
            },
            false,
            Found::Offered
        ));
        let mut root = Root::default();
        let _ = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut root).run();
        let (bound, gap) = root.0.expect("no root event");
        assert_eq!(bound, Some(-4.5), "the root event's dual bound");
        assert_eq!(gap, Some(4.5), "the root event's gap");
    }

    /// The progress table follows the root while it runs: a row once the root LP is solved and
    /// one per cut round, before the root event, each with the root's bound and the shared
    /// incumbent. Without them a long root printed nothing until it ended, and a trace read off
    /// the table charged the whole root as a full gap.
    #[test]
    fn the_progress_table_reports_the_root_before_it_ends() {
        /// Every progress event the reporter received before the root event, then the root's.
        #[derive(Default)]
        struct Rows {
            before_root: Vec<(usize, Option<f64>, Option<f64>)>,
            rooted: bool,
        }
        impl Reporter for Rows {
            const ACTIVE: bool = true;
            fn on_root(&mut self, _e: &SearchEvent) {
                self.rooted = true;
            }
            fn on_progress(&mut self, e: &SearchEvent) {
                if !self.rooted {
                    self.before_root
                        .push((e.frontier, e.dual_bound, e.incumbent));
                }
            }
            fn progress_due(&mut self, _elapsed: f64) -> bool {
                true
            }
        }
        // The knapsack of the test above: the root LP is −4.5, the cut loop runs on it.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -3.0, 0.0, 1.0);
        let y = b.add_var("y", -2.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let opts = Options {
            workers: Some(1),
            root_lp: RootLp::Dual,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        assert!(shared.offer(
            Incumbent {
                x: vec![0.0, 0.0],
                objective: 0.0,
            },
            false,
            Found::Offered
        ));
        let mut rows = Rows::default();
        let _ = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut rows).run();
        let (frontier, bound, incumbent) = *rows
            .before_root
            .first()
            .expect("no row before the root event");
        assert_eq!(frontier, 0, "the tree has not begun");
        assert_eq!(bound, Some(-4.5), "the root LP's bound");
        assert_eq!(incumbent, Some(0.0), "the shared incumbent");
    }

    /// An incumbent at the objective's floor, the least key the column bounds allow, ends the
    /// search as proven; one above it does not, and a floor an infinite bound opens is never met.
    #[test]
    fn an_incumbent_at_the_objectives_floor_is_proven() {
        let model = |lo: f64| {
            let mut b = ModelBuilder::new();
            let x = b.add_var("x", 1.0, lo, 1.0);
            b.add_constraint("r", &[(x, 1.0)], f64::NEG_INFINITY, 1.0);
            b.build().unwrap()
        };
        let opts = Options::default();
        for (lo, x, halts) in [
            (0.0, 0.0, true),
            (0.0, 1.0, false),
            (f64::NEG_INFINITY, 0.0, false),
        ] {
            let lp = model(lo);
            let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
            assert!(shared.offer(
                Incumbent {
                    x: vec![x],
                    objective: x,
                },
                false,
                Found::Offered
            ));
            let want = halts.then_some(Halt::Proven);
            assert_eq!(shared.halt_reason(), want, "lower bound {lo}, point {x}");
        }
    }

    /// A feasibility-jump incumbent leaves the root heuristics that look for a first point
    /// running: it reads no objective, and on decomp2 it shut fix-and-propagate out and cost the
    /// search the optimum it finds at the root. Any other incumbent after it ends that.
    #[test]
    fn a_feasibility_jump_point_leaves_the_root_heuristics_running() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 1.0);
        b.add_constraint("r", &[(x, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary];
        let opts = Options::default();
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        assert!(racer.wants_first_point(), "no incumbent yet");
        assert!(shared.offer(
            Incumbent {
                x: vec![0.0],
                objective: 0.0
            },
            false,
            Found::Offered
        ));
        shared.mark_fj_incumbent();
        assert!(racer.wants_first_point(), "only feasibility jump's point");
        assert!(shared.offer(
            Incumbent {
                x: vec![1.0],
                objective: -1.0
            },
            false,
            Found::Offered
        ));
        assert!(!racer.wants_first_point(), "a point of another source");
    }

    /// A sub-MIP does not centre RINS on feasibility jump's point: on drayage-100-23 that
    /// neighbourhood missed the optimum RENS around the root LP's point finds. Any other
    /// incumbent becomes the centre again.
    #[test]
    fn a_feasibility_jump_point_is_no_rins_centre() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 1.0);
        b.add_constraint("r", &[(x, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary];
        let opts = Options::default();
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        assert!(shared.offer(
            Incumbent {
                x: vec![0.0],
                objective: 0.0
            },
            false,
            Found::Offered
        ));
        shared.set_search_point(vec![0.0]);
        shared.mark_fj_incumbent();
        assert!(racer.rins_centre().is_none(), "feasibility jump's point");
        assert!(shared.offer(
            Incumbent {
                x: vec![1.0],
                objective: -1.0
            },
            false,
            Found::Offered
        ));
        shared.set_search_point(vec![1.0]);
        assert_eq!(racer.rins_centre().as_deref(), Some(&vec![1.0]));
    }

    /// A restarted search holds its incumbent as a value and, when it carries one, as a point of
    /// its own model. Until it installs a point of its own, that point is the centre of its RINS
    /// neighbourhoods, with the incumbent's objective less the model's constant as the value to
    /// beat. A search that carries none, or whose incumbent is feasibility jump's, has no such
    /// centre, and a point of its own takes over.
    #[test]
    fn a_restarted_search_centres_on_the_incumbent_it_carries() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 2.0, 0.0, 1.0);
        let y = b.add_var("y", 3.0, 0.0, 1.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        lp.obj_offset = 10.0;
        let opts = Options::default();
        let carried = Incumbent {
            x: vec![0.0, 1.0],
            objective: 13.0,
        };
        // No carried point: nothing to centre on.
        let bare = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &bare, 0, MostFractional, &mut quiet);
        assert!(bare.offer(carried.clone(), false, Found::Offered));
        assert!(racer.carried_centre(&lp).is_none());

        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none())
            .with_reference(Some(vec![0.0, 1.0]));
        let mut quiet = Silent;
        let racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        assert!(
            racer.carried_centre(&lp).is_none(),
            "no incumbent, no value to beat"
        );
        assert!(shared.offer(carried, false, Found::Offered));
        assert!(racer.rins_centre().is_none(), "no point of its own yet");
        let (point, z) = racer.carried_centre(&lp).expect("the carried incumbent");
        assert_eq!((point.as_slice(), z), ([0.0, 1.0].as_slice(), 3.0));
        // Feasibility jump's point is no centre, carried or not.
        shared.mark_fj_incumbent();
        assert!(racer.carried_centre(&lp).is_none());
        // A point of its own takes over.
        assert!(shared.offer(
            Incumbent {
                x: vec![1.0, 0.0],
                objective: 12.0
            },
            false,
            Found::Offered
        ));
        shared.set_search_point(vec![1.0, 0.0]);
        assert_eq!(racer.rins_centre().as_deref(), Some(&vec![1.0, 0.0]));
    }

    /// A sub-MIP of a restarted search is the RINS neighbourhood of the incumbent it carries,
    /// where a search that carries none takes RENS around the LP point. On the knapsack
    /// `max 3x + 2y`, `3x + 4y <= 6`, the search holds the value 2 and carries the point
    /// `(0, 0)`, which is not the incumbent's and need not be: the neighbourhood fixes `y = 0`,
    /// where the LP point agrees with it, asks for more than 2 and finds `x = 1`.
    #[test]
    fn a_sub_mip_of_a_restarted_search_is_centred_on_the_incumbent_it_carries() {
        let lp = binary_knapsack();
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let held = Incumbent {
            x: vec![0.0, 1.0],
            objective: 2.0,
        };
        let root_x = [1.0, 0.0];

        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none())
            .with_reference(Some(vec![0.0, 0.0]));
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        assert!(shared.offer(held.clone(), false, Found::Offered));
        let outcome = racer.sub_mip_once(&root_x, submip::FixingRate::default(), false);
        assert_eq!(racer.stats.sub_mip_kind, submip::Kind::Rins);
        assert_eq!(racer.stats.sub_mip_carried, 1);
        assert_eq!(outcome, Some(submip::Outcome::Found));
        assert_eq!(shared.incumbent_objective(), Some(3.0));

        // The same search without a carried point: RENS, and no neighbourhood counted.
        let bare = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &bare, 0, MostFractional, &mut quiet);
        assert!(bare.offer(held, false, Found::Offered));
        racer.sub_mip_once(&root_x, submip::FixingRate::default(), false);
        assert_eq!(racer.stats.sub_mip_kind, submip::Kind::Rens);
        assert_eq!(racer.stats.sub_mip_carried, 0);
    }

    /// The lead reads its tree's age against what the solve's first root took, which a restarted
    /// search carries from the search it restarts: at its root a restart is always due, in a
    /// young tree too, and in an old one as [`Options::restart_late`] says. A tree with no node
    /// below its root's bound is not flat.
    #[test]
    fn the_lead_reads_its_trees_age_against_the_first_root() {
        let lp = binary_knapsack();
        let long_ago = Instant::now() - Duration::from_secs(60);
        for (late, old_tree_restarts) in [
            (crate::mip::RestartLate::Always, true),
            (crate::mip::RestartLate::Never, false),
            (crate::mip::RestartLate::Flat, false),
        ] {
            let opts = Options {
                restart_late: late,
                ..Options::default()
            };
            // The first root took a millisecond.
            let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none())
                .with_root_time(Some(Duration::from_millis(1)));
            let mut quiet = Silent;
            let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
            assert!(racer.restart_is_due(), "{late:?}: at the root");
            racer.root.cut_bound = 4.5;
            racer.tree_began = Some(long_ago);
            assert_eq!(
                racer.restart_is_due(),
                old_tree_restarts,
                "{late:?}: an old tree"
            );
            // The same tree against a first root that took an hour is young.
            let slow = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none())
                .with_root_time(Some(Duration::from_secs(3600)));
            let mut quiet = Silent;
            let mut racer = Racer::new(&lp, &opts, &slow, 0, MostFractional, &mut quiet);
            racer.root.cut_bound = 4.5;
            racer.tree_began = Some(long_ago);
            assert!(racer.restart_is_due(), "{late:?}: a young tree");
        }
        // A search records its own root's time only when it carries none.
        let opts = Options::default();
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        assert_eq!(shared.root_time(), None);
        shared.set_root_time(Duration::from_secs(2));
        shared.set_root_time(Duration::from_secs(9));
        assert_eq!(shared.root_time(), Some(Duration::from_secs(2)));
    }

    /// A point is carried through a restart's presolve by the columns that keep their value,
    /// each held to the restarted model's bounds; a column with no unchanged image takes its
    /// bound nearest zero. Without a presolve the columns are the same.
    #[test]
    fn a_point_is_carried_to_the_restarted_model_by_the_columns_that_keep_their_value() {
        let mut b = ModelBuilder::new();
        let a = b.add_var("a", 1.0, 0.0, 10.0);
        let c = b.add_var("c", 1.0, 0.0, 1.0);
        let d = b.add_var("d", 1.0, 2.0, 5.0);
        b.add_constraint("r", &[(a, 1.0), (c, 1.0), (d, 1.0)], 0.0, f64::INFINITY);
        let model = b.build().unwrap();
        // Four columns before the presolve: the second was removed, the others kept in another
        // order. The third's value lies above the first reduced column's bounds.
        let x = [1.0, 7.0, 30.0, 0.5];
        let map = [Some(1), None, Some(0), None];
        assert_eq!(carry_point(&x, Some(&map), &model), vec![10.0, 1.0, 2.0]);
        // No presolve: column by column, held to the bounds.
        assert_eq!(
            carry_point(&[11.0, 0.5, 1.0], None, &model),
            vec![10.0, 0.5, 2.0]
        );
    }

    /// The share of the free integer columns a restart's bounds fix.
    #[test]
    fn the_share_a_restart_removes_is_of_the_free_integer_columns() {
        let mut b = ModelBuilder::new();
        let vars: Vec<_> = (0..5)
            .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
            .collect();
        let row: Vec<_> = vars.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint("r", &row, 1.0, f64::INFINITY);
        let mut before = b.build().unwrap();
        // Four integer columns, one of them fixed already, and a continuous one.
        before.col_type = vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
        ];
        before.col_upper[3] = 0.0;
        let mut after = before.clone();
        assert_eq!(removed_share(&before, &after), 0.0);
        after.col_upper[0] = 0.0;
        after.col_upper[4] = 0.0;
        assert!((removed_share(&before, &after) - 1.0 / 3.0).abs() < 1e-12);
        let mut none = before.clone();
        none.col_type = vec![VarType::Continuous; 5];
        assert_eq!(removed_share(&none, &none), 1.0, "nothing to remove");
    }

    /// The solution pool keeps the incumbents the search point replaced, newest last and at most
    /// `POOL` of them, and counts the installs that name the incumbent crossover pairs them with.
    #[test]
    fn the_pool_keeps_the_replaced_incumbents() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 10.0);
        b.add_constraint("r", &[(x, 1.0)], f64::NEG_INFINITY, 10.0);
        let lp = b.build().unwrap();
        let opts = Options::default();
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        assert_eq!(shared.solutions(), (Vec::new(), 0));
        for v in 0..7 {
            shared.set_search_point(vec![f64::from(v)]);
        }
        let (pool, installs) = shared.solutions();
        assert_eq!(installs, 7);
        let kept: Vec<f64> = pool.iter().map(|p| p[0]).collect();
        assert_eq!(
            kept,
            vec![2.0, 3.0, 4.0, 5.0],
            "the newest four replaced points"
        );
        assert_eq!(shared.search_point().as_deref(), Some(&vec![6.0]));
    }

    /// A model with no objective: feasibility jump on the heuristics worker finds a point, the
    /// objective's floor proves it optimal, and the search ends there.
    #[test]
    fn feasibility_jump_proves_a_model_with_no_objective() {
        // Twelve binaries in four rows of three, each row asking for exactly one, and two rows
        // across them asking for at most two.
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..12)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        for r in 0..4 {
            let row: Vec<_> = (0..3).map(|k| (v[3 * r + k], 1.0)).collect();
            b.add_constraint(format!("p{r}"), &row, 1.0, 1.0);
        }
        for k in 0..2 {
            let row: Vec<_> = (0..4).map(|r| (v[3 * r + k], 1.0)).collect();
            b.add_constraint(format!("c{k}"), &row, f64::NEG_INFINITY, 2.0);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 12];
        let opts = Options {
            workers: Some(2),
            heuristic_queue: true,
            heuristic_queue_time: HeurTime::Thread,
            feasibility_jump: true,
            // On the dedicated worker this test reads (the pool, on by default, has none).
            heuristic_queue_capacity: 1,
            heuristic_pool: false,
            ..Options::default()
        };
        let sol = crate::mip::solve(&lp, &opts);
        assert_eq!(sol.status, Status::Optimal);
        assert_eq!(sol.objective, 0.0);
        assert!(sol.heur_worker);
    }

    /// A 40-item, 4-constraint 0/1 multi-knapsack with pseudo-random weights: enough tree that a
    /// 300-node search stops with closed and open nodes both.
    fn multi_knapsack() -> Model {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let mut seed: u64 = 0x2622;
        let mut next = |lo: u64, span: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (lo + (seed >> 33) % span) as f64
        };
        let n = 40;
        let vars: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), next(10, 90), 0.0, 1.0))
            .collect();
        for i in 0..4 {
            let row: Vec<_> = vars.iter().map(|&v| (v, next(5, 60))).collect();
            let cap = 0.4 * row.iter().map(|&(_, w)| w).sum::<f64>();
            b.add_constraint(format!("c{i}"), &row, f64::NEG_INFINITY, cap);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        lp
    }

    /// The cut loop's budget: `effort_factor` root-LP times, `floor_secs` at least, never more
    /// than `time_share` of the time limit nor what is left of it. The stops are set here, ten
    /// root-LP times, a tenth of a second and a fifth of the limit, so the formula is read with
    /// every bound active (the defaults lift most of them).
    #[test]
    fn the_root_cut_budget_follows_the_root_lp() {
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        let s = RootCutStops {
            effort_factor: 10.0,
            floor_secs: 0.1,
            time_share: 0.2,
            ..RootCutStops::default()
        };
        assert!(close(root_cut_budget(&s, 0.5, None, None), 5.0));
        assert!(close(root_cut_budget(&s, 1e-6, None, None), 0.1)); // the floor
        assert!(close(root_cut_budget(&s, 0.5, Some(10.0), Some(9.0)), 2.0)); // a fifth of the limit
        assert!(close(root_cut_budget(&s, 0.5, Some(100.0), Some(1.5)), 1.5)); // what is left
        assert!(close(
            root_cut_budget(&s, 0.5, Some(100.0), Some(-1.0)),
            0.0
        ));
    }

    #[test]
    fn only_open_nodes_hold_a_basis_and_siblings_share_one() {
        let lp = multi_knapsack();
        // One racer and a node limit: the search stops mid-tree, deterministically.
        let opts = Options {
            workers: Some(1),
            node_limit: Some(300),
            // Reduced-cost fixing off: it proves this tree inside the node limit, and the test
            // needs nodes left open there.
            reduced_cost_fixing: false,
            // No sub-MIP between nodes: its early incumbent prunes one child of most branchings,
            // and the test needs pairs of open siblings.
            heuristic_queue_one_racer: false,
            // No conflict analysis: its learned rows close one sibling of many pairs as well.
            conflict_analysis: false,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let out = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet).run();
        let (held, distinct) = out.bases_held;
        assert!(out.frontier > 0, "the node limit left open nodes");
        // A solved or pruned node gave its basis up: only the open nodes, and a stored plunge
        // target, still hold one.
        assert!(
            held <= out.frontier + 1,
            "{held} nodes hold a basis with {} open",
            out.frontier
        );
        // The two children of one branching share their parent's basis.
        assert!(
            distinct < held,
            "{distinct} distinct bases for {held} holders"
        );
        // A closed node no open node descends from was freed.
        assert_eq!(out.unreachable_live, 0, "closed nodes left in the arena");
    }

    #[test]
    fn a_nodes_propagated_tightenings_are_recorded_above_its_children() {
        let lp = multi_knapsack();
        // One racer and a node limit: the search stops mid-tree, deterministically.
        let opts = Options {
            workers: Some(1),
            node_limit: Some(300),
            propagation: true,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let out = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet).run();
        assert!(out.stats.prop_tightenings > 0, "no node tightened anything");
        assert!(
            out.chained_children > 0,
            "no child was stored below its parent's tightenings"
        );
        // The chains are freed with the subtrees they serve.
        assert_eq!(out.unreachable_live, 0, "closed nodes left in the arena");
    }

    /// A node's reduced-cost bounds join its bound changes: `min 3x + 2y + z` over
    /// `x + y + z ≥ 1`, binaries, has the LP optimum `z = 1` with reduced costs `(2, 1, 0)`. With
    /// the incumbent `y = 1` at 2 the cutoff is 1 (integral objective), so neither `x` nor `y` can
    /// leave 0 in anything better, and both bounds must reach the node's trail — the changes its
    /// children inherit.
    #[test]
    fn a_nodes_reduced_cost_bounds_join_its_bound_changes() {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = [3.0, 2.0, 1.0]
            .iter()
            .enumerate()
            .map(|(k, &c)| b.add_var(format!("v{k}"), c, 0.0, 1.0))
            .collect();
        b.add_constraint(
            "cover",
            &[(v[0], 1.0), (v[1], 1.0), (v[2], 1.0)],
            1.0,
            f64::INFINITY,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let opts = Options {
            workers: Some(1),
            reduced_cost_fixing: true,
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        assert!(shared.offer(
            Incumbent {
                x: vec![0.0, 1.0, 0.0],
                objective: 2.0,
            },
            true,
            Found::Offered,
        ));
        assert!(racer.sync_cutoff());
        let sol = lp_solve(&lp, &opts.lp);
        assert_eq!(sol.status, LpStatus::Optimal);
        let rows = shared.row_view(&lp);
        let mut prop = Propagator::new(&lp, rows);
        prop.load(&[]);
        racer.prop = Some(prop);
        let mut trail = Vec::new();
        assert!(racer.fix_node(&mut trail, 0, &sol).is_ok());
        assert!(
            trail.contains(&(0, 0.0, 0.0)),
            "x's bound is not in {trail:?}"
        );
        assert!(
            trail.contains(&(1, 0.0, 0.0)),
            "y's bound is not in {trail:?}"
        );
        assert_eq!(racer.stats.rcf_tightenings, 2);
    }

    const GIB: u64 = 1 << 30;

    /// A 1 GiB resident budget read every `every` nodes, whose gauge reports `used(k)` bytes on
    /// its `k`-th reading (from 0, counted across racers).
    fn watch(every: u64, used: impl Fn(u64) -> u64 + Send + Sync + 'static) -> MemoryWatch {
        use crate::mip::memory::{MemoryLimit, MemoryUsage};
        use std::sync::atomic::{AtomicU64, Ordering};
        let readings = AtomicU64::new(0);
        MemoryWatch {
            limit: MemoryLimit {
                virtual_bytes: None,
                resident_bytes: Some(GIB),
            },
            gauge: Arc::new(move || {
                Some(MemoryUsage {
                    virtual_bytes: 0,
                    resident_bytes: used(readings.fetch_add(1, Ordering::Relaxed)),
                })
            }),
            every,
        }
    }

    /// What a node is solved again with. A solve that ended on the iteration cap is a stall only
    /// when the cap is the default: it is then retried on a Devex framework, unless Devex already
    /// priced it. A cap the caller lowered is the caller's budget and stands, and so does a solve
    /// that concluded.
    #[test]
    fn a_stalled_node_is_retried_on_devex_and_a_lowered_cap_is_not() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 4.0);
        let y = b.add_var("y", -1.0, 0.0, 4.0);
        b.add_constraint("r", &[(x, 2.0), (y, 3.0)], f64::NEG_INFINITY, 7.5);
        let lp = b.build().unwrap();
        let node = |max_iters| LpOptions {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            max_iters,
            ..LpOptions::default()
        };
        // A solve cut at its first pivot ends as a stalled one does.
        let capped = lp_solve(&lp, &node(0));
        assert_eq!(
            (capped.status, capped.stop_reason),
            (LpStatus::IterationLimit, StopReason::IterationCap)
        );
        let default_cap = LpOptions::default().max_iters;
        let (uncapped, lowered, cut) = (node(default_cap), node(default_cap - 1), node(0));
        let no_time = Duration::ZERO;
        let retry = retry_options(&capped, &uncapped, no_time).expect("a stall is retried");
        assert_eq!(retry.edge_weight, EdgeWeightMode::DualDevex);
        assert_eq!(retry.max_iters, default_cap);
        assert!(retry_options(&capped, &cut, no_time).is_none());
        assert!(retry_options(&capped, &lowered, no_time).is_none());
        let devex = LpOptions {
            edge_weight: EdgeWeightMode::DualDevex,
            ..node(default_cap)
        };
        assert!(retry_options(&capped, &devex, no_time).is_none());
        let solved = lp_solve(&lp, &uncapped);
        assert_eq!(solved.status, LpStatus::Optimal);
        assert!(retry_options(&solved, &uncapped, no_time).is_none());
    }

    /// A node's time limit is the node's. The search hands a node LP what is left of its own
    /// budget, and a retry that took that number again from its own start ran a node past the
    /// search's limit by as long as its first attempt took (a 300 s search ended at 362 s). The
    /// retry gets the limit less what the first attempt spent, never below zero, and a node with
    /// no limit gets none.
    #[test]
    fn a_retry_runs_on_what_is_left_of_the_nodes_time_limit() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 4.0);
        b.add_constraint("r", &[(x, 2.0)], f64::NEG_INFINITY, 7.5);
        let lp = b.build().unwrap();
        let node = |time_limit| LpOptions {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            time_limit,
            ..LpOptions::default()
        };
        // A solve cut at its first pivot under the default cap ends as a stalled one does.
        let capped = LpSolution {
            status: LpStatus::IterationLimit,
            stop_reason: StopReason::IterationCap,
            ..lp_solve(&lp, &node(None))
        };
        let singular = LpSolution {
            stop_reason: StopReason::SingularBasis,
            ..capped.clone()
        };
        for failed in [&capped, &singular] {
            let limited = node(Some(10.0));
            let retry = retry_options(failed, &limited, Duration::from_secs(4)).expect("retried");
            assert_eq!(retry.time_limit, Some(6.0));
            let retry = retry_options(failed, &limited, Duration::from_secs(12)).expect("retried");
            assert_eq!(retry.time_limit, Some(0.0));
            let unlimited = node(None);
            let retry = retry_options(failed, &unlimited, Duration::from_secs(4)).expect("retried");
            assert_eq!(retry.time_limit, None);
        }
    }

    /// A warm start that stops for a reason no limit explains is solved again cold, under the same
    /// pricing, as one that ends on a singular basis is. The dual loop gives up that way when every
    /// primal-infeasible row is refused as a pivot row even on fresh factors, and the search
    /// stopped without a claim on it (neos-3135526-osun, which the field proves infeasible in a
    /// second).
    #[test]
    fn an_unattributed_warm_stop_is_retried_cold() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 4.0);
        b.add_constraint("r", &[(x, 2.0)], f64::NEG_INFINITY, 7.5);
        let lp = b.build().unwrap();
        let opts = LpOptions {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..LpOptions::default()
        };
        let unattributed = LpSolution {
            status: LpStatus::IterationLimit,
            stop_reason: StopReason::Unattributed,
            ..lp_solve(&lp, &opts)
        };
        let retry = retry_options(&unattributed, &opts, Duration::ZERO).expect("retried cold");
        assert_eq!(retry.edge_weight, opts.edge_weight);
        // A stop the clock explains is the caller's budget, and is not retried.
        let timed_out = LpSolution {
            stop_reason: StopReason::TimeLimit,
            ..unattributed.clone()
        };
        assert!(retry_options(&timed_out, &opts, Duration::ZERO).is_none());
    }

    /// Separation below the root makes a copy of the relaxation per batch of rows, so it stops
    /// once memory is tight: a search that separates at its nodes with room separates at none
    /// under a reading at the soft threshold from the first node on, and proves the same optimum.
    #[test]
    fn tight_memory_stops_separation_below_the_root() {
        let lp = multi_knapsack();
        let opts = Options {
            workers: Some(1),
            node_cut_every: 1,
            // The stages without spilling: a reading at 90 % would move nodes to disk instead.
            spill: false,
            ..Options::default()
        };
        let solve = |memory| {
            race(
                &lp,
                &opts,
                MostFractional,
                &mut Silent,
                memory,
                Instant::now(),
                None,
            )
        };
        let roomy = solve(MemoryWatch::none());
        let tight = solve(watch(1, |_| GIB / 10 * 9));
        assert!(roomy.node_cut_loops > 0, "the fixture separates at no node");
        assert_eq!((tight.node_cut_loops, tight.node_cuts), (0, 0));
        assert_eq!(roomy.status, Status::Optimal);
        assert_eq!(tight.status, Status::Optimal);
        assert!(
            (roomy.objective - tight.objective).abs() < 1e-6,
            "{} under pressure, {} without",
            tight.objective,
            roomy.objective
        );
    }

    #[test]
    fn tight_memory_stops_new_children_carrying_a_basis_and_the_search_goes_on() {
        let lp = multi_knapsack();
        // One racer and a node limit, so both runs stop with nodes open. The tree closes near 290 nodes on paths the heuristics' wall budgets pick on a loaded
        // box, so the limit sits well below that: at 300 a search could prove the optimum first
        // and leave no node open.
        let capped = Options {
            workers: Some(1),
            node_limit: Some(100),
            // Reduced-cost fixing off: it proves this tree inside the node limit, and the test
            // needs nodes left open there.
            reduced_cost_fixing: false,
            // The stages without spilling: a reading at 90 % would move nodes to disk instead.
            spill: false,
            // Symmetry handling closes this tree inside the node limit on some boxes (its
            // stabiliser steps run on a wall budget), and the test needs nodes left open there.
            symmetry: false,
            ..Options::default()
        };
        let bases = |memory| {
            let shared = Shared::new(&lp, None, &capped, -1.0, 1, memory);
            let mut quiet = Silent;
            Racer::new(&lp, &capped, &shared, 0, MostFractional, &mut quiet)
                .run()
                .bases_held
        };
        let (_, roomy) = bases(MemoryWatch::none());
        assert!(
            roomy > 1,
            "without pressure the open nodes hold {roomy} bases"
        );
        // 90 % of the budget from the first reading, the node loop's first pass after the root.
        let (held, distinct) = bases(watch(1, |_| GIB / 10 * 9));
        // Only the root's basis, stored with its children before that reading, can be left.
        assert!(
            held <= 1 && distinct <= 1,
            "{held} nodes hold {distinct} bases under pressure"
        );

        // To the end: the same optimum, proven.
        let opts = Options {
            workers: Some(1),
            // The stages without spilling: a reading at 90 % would move nodes to disk instead.
            spill: false,
            ..Options::default()
        };
        let free = race(
            &lp,
            &opts,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        let tight = race(
            &lp,
            &opts,
            MostFractional,
            &mut Silent,
            watch(1, |_| GIB / 10 * 9),
            Instant::now(),
            None,
        );
        assert_eq!(free.status, Status::Optimal);
        assert_eq!(tight.status, Status::Optimal);
        assert!(
            (free.objective - tight.objective).abs() < 1e-6,
            "{} under pressure, {} without",
            tight.objective,
            free.objective
        );
        assert_eq!(tight.memory_limit, Some(GIB));
    }

    /// The solve clock counts from the instant the solve started, before the MIP-mode presolve,
    /// so `wall_secs` and the time limit cover the presolve as the field's clocks cover theirs.
    /// The test starts the solve 400 ms in the past: a clock that starts only when the search's
    /// shared state is built reports a few milliseconds instead.
    #[test]
    fn the_solve_clock_counts_from_the_start_of_the_solve_presolve_included() {
        let lp = binary_knapsack();
        for presolve in [false, true] {
            let opts = Options {
                presolve,
                workers: Some(1),
                ..Options::default()
            };
            let start = Instant::now() - Duration::from_millis(400);
            let sol = race(
                &lp,
                &opts,
                MostFractional,
                &mut Silent,
                MemoryWatch::none(),
                start,
                None,
            );
            assert_eq!(sol.status, Status::Optimal, "presolve {presolve}");
            assert!(
                sol.wall_secs >= 0.4,
                "presolve {presolve}: the clock read {} s of a solve begun 0.4 s ago",
                sol.wall_secs
            );
        }
    }

    /// Two open nodes at bounds 3 and 4, encoded as one batch.
    fn two_node_batch() -> Batch {
        let mut tree = Tree::new();
        let step = BranchStep::default();
        tree.push(None, 0, 0.0, 0.0, step, 3.0, 1, None);
        tree.push(None, 0, 1.0, 1.0, step, 4.0, 1, None);
        let leaves = tree.drain_worst(0);
        Batch::encode(&tree, &leaves).unwrap().unwrap()
    }

    /// A batch a racer donates waits in the pool: the global bound, the open count and the
    /// leftovers read it, and the termination test cannot fire while it is there. An idle racer
    /// takes it and covers it in its own slot under the lock.
    #[test]
    fn a_donated_batch_waits_in_the_pool_and_the_bound_covers_it() {
        let lp = binary_knapsack();
        let opts = Options::default();
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        shared.publish_open(0, 5.0, 1);
        shared.publish_open(1, f64::INFINITY, 0);
        shared.push_batch(two_node_batch());
        assert_eq!(shared.l1_best_key(), 3.0);
        assert_eq!(shared.open_bound(0, 5.0), 3.0, "the pool covers the batch");
        assert_eq!(shared.open_nodes(0, 1), 3);
        assert_eq!(shared.pooled(), (3.0, 2));
        assert!(!shared.hungry());
        // A busy racer takes it only when it beats its own frontier.
        assert!(shared.take_batch(0, 2.0).is_none());

        let Some(Work::Batch(batch)) = shared.wait_for_work(1) else {
            panic!("the idle racer takes the batch");
        };
        assert_eq!(shared.pooled(), (f64::INFINITY, 0));
        assert_eq!(shared.l1_best_key(), f64::INFINITY);
        assert_eq!(
            shared.open_bound(0, 5.0),
            3.0,
            "the taker's slot covers it once it left the pool"
        );
        let Batch::Forest { bytes, .. } = batch else {
            panic!("a donated batch is a forest");
        };
        let mut tree = Tree::new();
        assert_eq!(
            tree.read_forest(&mut bytes.as_slice(), f64::INFINITY)
                .unwrap(),
            (2, 0)
        );
        assert_eq!(tree.best_open_bound(), Some(3.0));
    }

    /// Beyond the batches the pool keeps ready, the worst go to disk through the pool's I/O
    /// thread; the best come back ahead as racers take the ready ones. While a batch is on disk
    /// the termination test waits for it, and every node comes back.
    #[test]
    fn the_pool_writes_its_worst_batches_to_disk_and_reads_the_best_back_ahead() {
        let lp = binary_knapsack();
        let dir = spill_dir("pool");
        let opts = Options {
            spill: true,
            spill_dir: Some(dir.clone()),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        shared.publish_open(0, f64::INFINITY, 0);
        shared.publish_open(1, f64::INFINITY, 0);
        for _ in 0..L1_TEST_BATCHES {
            shared.push_batch(two_node_batch());
        }
        let files = || std::fs::read_dir(&dir).map_or(0, |d| d.flatten().count());
        // The pool's I/O thread writes in its own time.
        for _ in 0..1000 {
            if shared.l1_stats().segments > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(shared.l1_stats().segments > 0, "the overflow went to disk");
        assert!(files() > 0);
        assert_eq!(shared.pooled().1, 2 * L1_TEST_BATCHES);
        let mut got = 0;
        for _ in 0..10_000 {
            match shared.wait_for_work(1) {
                Some(Work::Batch(b)) => {
                    got += b.open();
                    shared.publish_open(1, f64::INFINITY, 0);
                }
                Some(_) => {}
                None => break,
            }
            if got == 2 * L1_TEST_BATCHES as u64 {
                break;
            }
        }
        assert_eq!(got, 2 * L1_TEST_BATCHES as u64, "every node came back");
        assert_eq!(shared.pooled(), (f64::INFINITY, 0));
        assert_eq!(shared.l1_stats().errors, 0);
        drop(shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A batch the pool cannot read back (here: no memory for its bytes) is not searched. The
    /// search halts as at the memory limit, and the batch stays in the bound and the open count
    /// the pool reports. Before this the batch left the pool, and the bound a `memlimit` result
    /// reported could pass the bound of nodes nobody had searched.
    #[test]
    fn a_batch_the_pool_cannot_read_back_keeps_its_bound_and_halts_the_search() {
        let lp = binary_knapsack();
        let dir = spill_dir("lost");
        let opts = Options {
            spill: true,
            spill_dir: Some(dir.clone()),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        shared.publish_open(0, f64::INFINITY, 0);
        shared.publish_open(1, f64::INFINITY, 0);
        for _ in 0..L1_TEST_BATCHES {
            shared.push_batch(two_node_batch());
        }
        for _ in 0..1000 {
            if shared.l1_stats().segments > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(shared.l1_stats().segments > 0, "the overflow went to disk");
        // From here the I/O thread has no memory for a batch it reads back.
        shared.refuse_spill_buffers(u32::MAX);
        let mut got = 0;
        for _ in 0..10_000 {
            match shared.wait_for_work(1) {
                Some(Work::Batch(b)) => {
                    got += b.open();
                    shared.publish_open(1, f64::INFINITY, 0);
                }
                Some(_) => {}
                None => break,
            }
        }
        assert_eq!(shared.halt_reason(), Some(Halt::Memory));
        assert!(shared.l1_stats().errors > 0);
        let left = 2 * L1_TEST_BATCHES as u64 - got;
        assert!(left > 0, "a batch was lost on its way back");
        // Every batch the racer did not take is still counted, at its bound.
        assert_eq!(shared.pooled(), (3.0, left as usize));
        assert_eq!(shared.open_bound(0, f64::INFINITY), 3.0);
        drop(shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Open nodes a racer took from the pool and could not store (no room for a chain) are not
    /// searched: the search halts as at the memory limit, and the bound the racer reports is no
    /// better than theirs.
    #[test]
    fn a_batch_a_racer_cannot_store_keeps_its_bound_in_what_the_racer_reports() {
        let lp = multi_knapsack();
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        // One open node at bound key -1000 under an ancestor with a chain. The forest holds the
        // ancestor first, so a tree with no room for its chain never reads the open node.
        let mut donor = Tree::new();
        let step = BranchStep::default();
        let above = donor.store(None, 0, 0.0, 1.0, step, -1000.0, 1, None);
        assert!(donor.attach_chain(above, &[(1, 0.0, 0.0)]));
        donor.push(Some(above), 2, 0.0, 0.0, step, -1000.0, 2, None);
        donor.close(above);
        let leaves = donor.drain_worst(0);
        let batch = Batch::encode(&donor, &leaves).unwrap().unwrap();
        assert_eq!(racer.open_bound_key(), f64::INFINITY);
        racer.tree.refuse_chains_after(0);
        racer.absorb_batch(batch);
        assert_eq!(shared.halt_reason(), Some(Halt::Memory));
        assert_eq!(racer.spill.errors, 1);
        // The open node never reached the tree, and the racer's bound still holds it.
        assert_eq!(racer.tree.open_len(), 0);
        assert!(racer.open_bound_key() <= -1000.0);
        // And through the racer's own stop: a racer that halts reports that bound.
        let out = racer.run();
        assert!(out.open_key <= -1000.0, "reported {}", out.open_key);
    }

    /// No memory for a batch's bytes. Below the limit the racer keeps its nodes and searches on,
    /// and the next reading tries again; at the limit it stops with `memlimit` and a bound no
    /// point beats. Before this the request aborted the process.
    #[test]
    fn a_batch_there_is_no_memory_to_encode_stays_in_the_tree() {
        let lp = multi_knapsack();
        let one = Options {
            workers: Some(1),
            ..Options::default()
        };
        let free = race(
            &lp,
            &one,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        assert_eq!(free.status, Status::Optimal);
        // (reading from the third on, the stop it must end in)
        for (load, halt) in [(GIB / 100 * 95, Halt::Proven), (GIB, Halt::Memory)] {
            let dir = spill_dir(&format!("refused-{load}"));
            let opts = Options {
                workers: Some(1),
                spill: true,
                spill_dir: Some(dir.clone()),
                ..Options::default()
            };
            let pressed = watch(16, move |k| if k < 2 { GIB / 2 } else { load });
            let shared = Shared::new(&lp, None, &opts, -1.0, 1, pressed);
            let mut quiet = Silent;
            let racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
            crate::mip::spill::refuse_buffers(u32::MAX);
            let out = racer.run();
            crate::mip::spill::refuse_buffers(0);
            assert_eq!(shared.halt_reason(), Some(halt), "at {load}");
            assert!(
                out.stats.spill.errors > 0,
                "at {load}: no batch was refused"
            );
            assert_eq!(out.stats.spill.spilled, 0, "at {load}");
            if halt == Halt::Memory {
                assert!(out.frontier > 0, "stopped mid-search, with nodes open");
                assert!(
                    out.open_key <= -free.objective + 1e-6,
                    "open bound key {} past the optimum {}",
                    out.open_key,
                    free.objective
                );
            } else {
                assert!((-shared.incumbent_key() - free.objective).abs() < 1e-6);
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A batch whose buffer the system refuses is split in halves, and the halves are donated:
    /// at the limit a request of tens of megabytes is refused where half of it still fits. Before
    /// this the first refused buffer kept every node in the tree and, at the limit, stopped the
    /// search with `memlimit`.
    #[test]
    fn a_batch_whose_buffer_is_refused_is_donated_in_halves() {
        let lp = multi_knapsack();
        let dir = spill_dir("halves");
        let opts = Options {
            workers: Some(1),
            spill: true,
            spill_dir: Some(dir.clone()),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        // Enough open nodes that a batch holds more than the smallest segment.
        let open = 2_000u64;
        let step = BranchStep::default();
        for k in 0..open {
            racer
                .tree
                .push(None, 0, 0.0, 1.0, step, -(k as f64), 1, None);
        }
        crate::mip::spill::refuse_buffers(1);
        let moved = racer.spill_out(Some(1.0));
        crate::mip::spill::refuse_buffers(0);
        assert!(moved, "the halves fit");
        assert_eq!(racer.spill.errors, 0);
        assert_eq!(racer.spill.split, 1);
        assert!(racer.spill.handed >= 2, "{} batches", racer.spill.handed);
        assert!(racer.spill.spilled > 0);
        assert_eq!(racer.spill.spilled + racer.tree.open_len() as u64, open);
        drop(racer);
        drop(shared);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A busy racer takes a batch back only when its best bound beats the frontier by more than
    /// bound noise. A batch that ties the frontier holds no better work, and taking it back undoes
    /// the spill that made it: under a memory cap more than half of the spilled nodes came back
    /// on bounds a few ulps below the frontier.
    #[test]
    fn a_batch_that_only_ties_the_frontier_stays_in_the_pool() {
        let lp = multi_knapsack();
        let opts = Options {
            workers: Some(2),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        let step = BranchStep::default();
        let frontier = -2.391_033_185_999_998_3;
        racer.tree.push(None, 0, 0.0, 1.0, step, frontier, 1, None);
        let batch_at = |best: f64| {
            let mut tree = Tree::new();
            tree.push(None, 0, 0.0, 0.0, step, best, 1, None);
            let leaves = tree.drain_worst(0);
            Batch::encode(&tree, &leaves).unwrap().unwrap()
        };
        // The bound a capped run pulled back on: a few ulps below the frontier.
        shared.push_batch(batch_at(-2.391_033_185_999_999));
        racer.pull_batch();
        assert_eq!(racer.tree.open_len(), 1, "a tie stays in the pool");
        assert_eq!(shared.pooled().1, 1);
        // A batch better by more than noise is taken.
        shared.push_batch(batch_at(frontier - 1e-3));
        racer.pull_batch();
        assert_eq!(racer.tree.open_len(), 2, "the better batch is taken");
        assert_eq!(shared.pooled().1, 1, "the tie is still there");
    }

    /// A racer whose tree is still at or above its spill's low water leaves a better batch in the
    /// pool while it has open nodes of its own, and takes it once its frontier is empty. Under a
    /// cap, racers that took batches back at the limit found no memory to decode them, and the
    /// search stopped with `memlimit` on nodes it could not store.
    #[test]
    fn a_racer_above_its_spills_low_water_takes_a_batch_only_with_an_empty_frontier() {
        let lp = multi_knapsack();
        let opts = Options {
            workers: Some(2),
            ..Options::default()
        };
        let shared = Shared::new(&lp, None, &opts, -1.0, 2, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        let step = BranchStep::default();
        racer.tree.push(None, 0, 0.0, 1.0, step, -1.0, 1, None);
        let mut donor = Tree::new();
        donor.push(None, 0, 0.0, 0.0, step, -5.0, 1, None);
        let leaves = donor.drain_worst(0);
        shared.push_batch(Batch::encode(&donor, &leaves).unwrap().unwrap());
        // A mark at the tree's size: the tree is above its low water.
        racer.spill_mark = racer.tree.memory().bytes.max(1);
        racer.pull_batch();
        assert_eq!(
            racer.tree.open_len(),
            1,
            "the batch stays while the racer holds its spill"
        );
        // Its tree below the low water, it takes the better batch.
        racer.spill_mark = 4 * racer.tree.memory().bytes;
        racer.pull_batch();
        assert_eq!(
            racer.tree.open_len(),
            2,
            "below the low water it takes the batch"
        );
        // And with an empty frontier a racer above its low water takes one too.
        donor.push(None, 0, 0.0, 0.0, step, -5.0, 1, None);
        let leaves = donor.drain_worst(0);
        shared.push_batch(Batch::encode(&donor, &leaves).unwrap().unwrap());
        while let Some(id) = racer.tree.pop_best() {
            racer.tree.close(id);
        }
        racer.spill_mark = 1;
        racer.pull_batch();
        assert_eq!(
            racer.tree.open_len(),
            1,
            "an empty frontier takes the batch"
        );
    }

    /// The pool refuses donations once its disk owes more than a sixteenth of the memory limit,
    /// so the bytes waiting to be written cannot grow without end while racers produce batches
    /// faster than the disk takes them (markshare2 under 8 GiB queued 1.8 GB before this).
    #[test]
    fn the_pool_refuses_donations_while_its_disk_is_behind() {
        use crate::mip::fabric::{L1_BACKLOG_BYTES, backlog_full};
        let gib = 1u64 << 30;
        assert!(
            !backlog_full(gib / 16, Some(gib)),
            "at the share it still takes"
        );
        assert!(backlog_full(gib / 16 + 1, Some(gib)), "past it it refuses");
        assert!(!backlog_full(L1_BACKLOG_BYTES, None));
        assert!(backlog_full(L1_BACKLOG_BYTES + 1, None));
        // Without a disk thread nothing is owed: a donation is always taken.
        let lp = binary_knapsack();
        let opts = Options::default();
        let shared = Shared::new(&lp, None, &opts, 1.0, 2, MemoryWatch::none());
        assert!(shared.donate_batch(two_node_batch()).is_ok());
        assert_eq!(shared.pooled().1, 2);
    }

    /// Batches pushed in this test: more than the pool keeps ready.
    const L1_TEST_BATCHES: usize = 6;

    /// A spill directory on the build's own disk: the system's temporary directory can be a
    /// memory-backed file system, which a spill refuses.
    fn spill_dir(name: &str) -> std::path::PathBuf {
        std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .join(format!("spill-{name}-{}", std::process::id()))
    }

    #[test]
    fn memory_at_its_limit_spills_open_nodes_and_the_search_still_proves_the_optimum() {
        let lp = multi_knapsack();
        let one = Options {
            workers: Some(1),
            ..Options::default()
        };
        let free = race(
            &lp,
            &one,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        assert_eq!(free.status, Status::Optimal);
        for racers in [1, 4] {
            let dir = spill_dir(&format!("full-{racers}"));
            let opts = Options {
                workers: Some(racers),
                spill: true,
                spill_dir: Some(dir.clone()),
                ..Options::default()
            };
            // Half the budget for two readings, then the limit for good: the resident set never
            // falls, as a real one does not after a spill.
            let full = watch(16, |k| if k < 2 { GIB / 2 } else { GIB });
            let sol = race(
                &lp,
                &opts,
                MostFractional,
                &mut Silent,
                full,
                Instant::now(),
                None,
            );
            assert_eq!(sol.status, Status::Optimal, "{racers} racers");
            assert!(
                (sol.objective - free.objective).abs() < 1e-6,
                "{racers} racers: {} against {}",
                sol.objective,
                free.objective
            );
            let s = sol.spill;
            // One racer's search is deterministic, so it spills and reads back on every run. Four
            // racers split the tree by timing: on a two-core runner each can finish holding no
            // more than the best open nodes a racer keeps, and spill nothing. The race is held to
            // the answer and the accounting below, whatever it spilled.
            if racers == 1 {
                assert!(s.spilled > 0, "one racer: nothing spilled");
                assert!(s.read_back > 0, "one racer: nothing read back");
            }
            assert_eq!(
                s.spilled,
                s.read_back + s.pruned,
                "{racers} racers: every spilled node was read back or pruned"
            );
            assert_eq!(s.errors, 0);
            let left = std::fs::read_dir(&dir).map_or(0, |d| d.count());
            assert_eq!(
                left, 0,
                "{racers} racers: the search removed its spill directory"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn a_stop_with_nodes_on_disk_reports_a_bound_that_covers_them() {
        let lp = multi_knapsack();
        let one = Options {
            workers: Some(1),
            ..Options::default()
        };
        let free = race(
            &lp,
            &one,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        let dir = spill_dir("stop");
        // One racer and a node limit, with memory at the limit from the second reading on (node
        // 32, well inside half of this small tree): the stop comes while spilled nodes wait on
        // disk.
        let opts = Options {
            workers: Some(1),
            spill: true,
            spill_dir: Some(dir.clone()),
            node_limit: Some(free.nodes / 2),
            ..Options::default()
        };
        let full = watch(16, |k| if k < 2 { GIB / 2 } else { GIB });
        let sol = race(
            &lp,
            &opts,
            MostFractional,
            &mut Silent,
            full,
            Instant::now(),
            None,
        );
        assert_eq!(sol.status, Status::NodeLimit);
        assert!(
            sol.spill.spilled > sol.spill.read_back + sol.spill.pruned,
            "nodes left on disk: {:?} after {} of {} nodes",
            sol.spill,
            sol.nodes,
            free.nodes
        );
        // A maximization: no feasible point beats the bound, and the spilled nodes are in it.
        assert!(
            sol.dual_bound >= free.objective - 1e-6,
            "bound {} below the optimum {}",
            sol.dual_bound,
            free.objective
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A segment is read back whole into a tree at its low water, so it holds no more open nodes
    /// than fit in the gap up to the mark: at a 28 MiB limit fixed 4,096-node segments lifted
    /// seven racers' trees to four times the spill-off arm's (mas76).
    #[test]
    fn a_spill_segment_fits_in_the_gap_between_the_mark_and_its_low_water() {
        // A 1 MiB mark at 3/4 low water leaves 256 KiB; at 1 KiB an open node, 256 nodes.
        let mark = 1 << 20;
        let room = mark - mul_ratio(mark, SPILL_LOW_WATER);
        assert_eq!(spill_segment_len(room, 1024), 256);
        assert!(spill_segment_len(room, 1024) as u64 * 1024 <= room);
        // A small mark still writes a batch worth a file; a large one is capped.
        assert_eq!(spill_segment_len(room, 1 << 20), SPILL_SEGMENT_MIN);
        assert_eq!(spill_segment_len(1 << 40, 64), SPILL_SEGMENT);
        assert_eq!(spill_segment_len(room, 0), SPILL_SEGMENT);
    }

    /// Memory that goes on growing past the limit while the trees spill is memory the spill does
    /// not hold: past [`SPILL_HARD`] of the limit the search stops with `memlimit` as it would
    /// without spilling. Before the hard share a spilling racer that had written its nodes went on
    /// whatever the reading, and the process outgrew its limit threefold (mas76 at 28 MiB).
    #[test]
    fn memory_past_the_hard_share_stops_a_spilling_search_with_memlimit() {
        let lp = multi_knapsack();
        let one = Options {
            workers: Some(1),
            ..Options::default()
        };
        let free = race(
            &lp,
            &one,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        let dir = spill_dir("hard");
        let opts = Options {
            workers: Some(1),
            spill: true,
            spill_dir: Some(dir.clone()),
            ..Options::default()
        };
        // Half the budget for eight readings, then past the hard share for good.
        let over = watch(16, |k| if k < 8 { GIB / 2 } else { GIB / 10 * 12 });
        let sol = race(
            &lp,
            &opts,
            MostFractional,
            &mut Silent,
            over,
            Instant::now(),
            None,
        );
        assert_eq!(sol.status, Status::MemLimit);
        assert!(sol.nodes < free.nodes, "stopped mid-search");
        // A maximization: no feasible point beats the bound, and the spilled nodes are in it.
        assert!(
            sol.dual_bound >= free.objective - 1e-6,
            "bound {} below the optimum {}",
            sol.dual_bound,
            free.objective
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A chain the tree cannot make room for, as when the system refuses the allocation: the
    /// racer leaves it out and stops as at the memory limit, with a bound no point beats. Before
    /// this the allocation aborted the process.
    #[test]
    fn a_chain_the_tree_cannot_hold_stops_the_search_with_memlimit() {
        let lp = multi_knapsack();
        let opts = Options {
            workers: Some(1),
            propagation: true,
            ..Options::default()
        };
        let free = race(
            &lp,
            &opts,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        assert_eq!(free.status, Status::Optimal);
        // The fixture: the search records chains, so there is one to refuse.
        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let whole = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet).run();
        assert!(whole.chained_children > 0, "no chain was recorded");

        let shared = Shared::new(&lp, None, &opts, -1.0, 1, MemoryWatch::none());
        let mut quiet = Silent;
        let mut racer = Racer::new(&lp, &opts, &shared, 0, MostFractional, &mut quiet);
        racer.tree.refuse_chains_after(2);
        let out = racer.run();
        // The racer halted the search as at the memory limit, which a race reports `memlimit`.
        assert_eq!(shared.halt_reason(), Some(Halt::Memory));
        assert!(out.frontier > 0, "stopped mid-search, with nodes open");
        // A maximization, in key space: what the racer still holds open is no worse than the
        // optimum's key.
        assert!(
            out.open_key <= -free.objective + 1e-6,
            "open bound key {} past the optimum {}",
            out.open_key,
            free.objective
        );
    }

    #[test]
    fn full_memory_stops_the_search_with_memlimit_and_a_sound_bound() {
        let lp = multi_knapsack();
        let one = Options {
            workers: Some(1),
            ..Options::default()
        };
        let free = race(
            &lp,
            &one,
            MostFractional,
            &mut Silent,
            MemoryWatch::none(),
            Instant::now(),
            None,
        );
        let optimum = free.objective;
        for racers in [1, 4] {
            let opts = Options {
                workers: Some(racers),
                // The stop without spilling: a spilling search goes on at the limit.
                spill: false,
                ..Options::default()
            };
            // Half the budget for eight readings, then all of it.
            let full = watch(16, |k| if k < 8 { GIB / 2 } else { GIB });
            let sol = race(
                &lp,
                &opts,
                MostFractional,
                &mut Silent,
                full,
                Instant::now(),
                None,
            );
            assert_eq!(sol.status, Status::MemLimit, "{racers} racers");
            assert!(
                sol.nodes < free.nodes,
                "{racers} racers: stopped mid-search"
            );
            // A maximization: no feasible point beats the bound.
            assert!(
                sol.dual_bound >= optimum - 1e-6,
                "{racers} racers: bound {} below the optimum {optimum}",
                sol.dual_bound
            );
            assert_eq!(sol.memory_limit, Some(GIB));
            if racers == 1 {
                assert!(
                    !sol.objective.is_nan(),
                    "the single racer holds an incumbent by its ninth reading"
                );
            }
            if !sol.objective.is_nan() {
                let inc = incumbent::verify(&lp, &sol.x, 1e-6, 1e-6).expect("a feasible point");
                assert!((inc.objective - sol.objective).abs() < 1e-6);
                assert!(sol.objective <= optimum + 1e-6);
                // A stop before any racer published a bound proves none: the gap is then
                // infinite and the bound the vacuous or the root's one, never the incumbent.
                // Which happens first is timing at four racers.
                assert!(sol.gap >= 0.0, "{}", sol.gap);
                if sol.gap.is_infinite() {
                    assert_ne!(sol.dual_bound, sol.objective, "{racers} racers");
                }
            }
        }
    }

    /// A 0-1 knapsack of eight items whose proof needs a tree: maximize value under one capacity
    /// row at about half the total weight.
    fn knapsack() -> Model {
        let items = [
            (9.0, 6.0),
            (7.0, 5.0),
            (8.0, 7.0),
            (5.0, 4.0),
            (6.0, 5.0),
            (4.0, 3.0),
            (7.0, 6.0),
            (3.0, 2.0),
        ];
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let cols: Vec<_> = items
            .iter()
            .enumerate()
            .map(|(i, &(value, _))| b.add_var(format!("x{i}"), value, 0.0, 1.0))
            .collect();
        let row: Vec<_> = cols
            .iter()
            .zip(&items)
            .map(|(&c, &(_, w))| (c, w))
            .collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, 19.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; items.len()];
        lp
    }

    /// Every installed incumbent is on the trail, in time order and improving, with what found
    /// it; the last is the reported optimum.
    #[cfg(feature = "stats")]
    #[test]
    fn the_incumbent_trail_names_what_found_each_point() {
        let lp = knapsack();
        let sol = crate::mip::solve(&lp, &Options::default());
        assert_eq!(sol.status, Status::Optimal);
        let trail = &sol.incumbent_trail;
        assert!(
            !trail.is_empty(),
            "a proved optimum was installed by something"
        );
        for w in trail.windows(2) {
            assert!(w[0].0 <= w[1].0, "{trail:?}");
            assert!(
                w[1].1 > w[0].1,
                "a maximization's incumbents only improve: {trail:?}"
            );
        }
        let last = trail.last().unwrap();
        assert!((last.1 - sol.objective).abs() < 1e-9, "{trail:?}");
        let known = [
            "leaf",
            "dive",
            "fix-propagate",
            "pump",
            "rounding",
            "sub-mip",
            "closed-rens",
            "proximity",
            "crossover",
            "feasibility-jump",
            "local-mip",
            "tempering",
            "offered",
            "carried",
        ];
        assert!(trail.iter().all(|t| known.contains(&t.2)), "{trail:?}");
    }

    // The lever gates' oracle arm is `most-fractional` named on the options: it must walk the
    // tree the rule's own type walks, node for node, or every gate would be judged against a
    // different search than the one it names.
    #[test]
    fn most_fractional_by_name_walks_the_tree_its_type_walks() {
        let lp = knapsack();
        // One racer: a race's node count varies run to run.
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let by_type = search_with(&lp, &opts, MostFractional);
        let by_name = crate::mip::solve(
            &lp,
            &opts
                .clone()
                .with_brancher(plugin::BranchingRule::most_fractional()),
        );
        assert_eq!(by_type.status, Status::Optimal);
        assert!(by_type.nodes > 1, "the knapsack must need a tree");
        assert_eq!(
            (
                by_name.status,
                by_name.nodes,
                by_name.lp_iters,
                by_name.objective.to_bits()
            ),
            (
                by_type.status,
                by_type.nodes,
                by_type.lp_iters,
                by_type.objective.to_bits()
            )
        );
    }

    /// The options' rule is the one the search runs: naming a rule other than the default changes
    /// the walk, so a rule left unread would show.
    #[test]
    fn the_options_rule_is_the_rule_the_search_runs() {
        let lp = knapsack();
        let opts = Options {
            workers: Some(1),
            ..Options::default()
        };
        let default = crate::mip::solve(&lp, &opts);
        let named = crate::mip::solve(
            &lp,
            &opts
                .clone()
                .with_brancher(plugin::BranchingRule::most_fractional()),
        );
        let by_type = search_with(&lp, &opts, MostFractional);
        assert_eq!(named.nodes, by_type.nodes);
        assert_eq!(default.objective, named.objective);
        assert_ne!(
            (default.nodes, default.lp_iters),
            (named.nodes, named.lp_iters),
            "reliability and most-fractional walked the same tree; the test cannot tell them apart"
        );
    }

    /// A rule with no `fork`: the search must run it alone rather than race copies it cannot make.
    struct Unforkable;

    impl Brancher for Unforkable {
        fn select(&mut self, lp: &Model, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
            MostFractional.select(lp, x, int_tol)
        }
    }

    #[test]
    fn a_brancher_that_cannot_fork_runs_one_racer() {
        let lp = knapsack();
        let opts = Options {
            workers: Some(4),
            ..Options::default()
        };
        let sol = search_with(&lp, &opts, Unforkable);
        assert_eq!(sol.status, Status::Optimal);
        assert_eq!(sol.racers, 1);
        assert_eq!(sol.donations, 0);
    }

    /// A 6-var general-integer model whose proof needs several levels of branching:
    /// min −(5a+4b+3c+7d+2e+6f) s.t. two overlapping capacity rows, vars in [0, 3].
    fn deeper() -> Model {
        let mut b = ModelBuilder::new();
        let obj = [5.0, 4.0, 3.0, 7.0, 2.0, 6.0];
        let w1 = [3.0, 2.0, 4.0, 5.0, 1.0, 3.0];
        let w2 = [1.0, 3.0, 2.0, 4.0, 2.0, 5.0];
        let cols: Vec<_> = obj
            .iter()
            .enumerate()
            .map(|(i, &c)| b.add_var(format!("v{i}"), -c, 0.0, 3.0))
            .collect();
        let r1: Vec<_> = (0..6).map(|i| (cols[i], w1[i])).collect();
        let r2: Vec<_> = (0..6).map(|i| (cols[i], w2[i])).collect();
        b.add_constraint("c1", &r1, f64::NEG_INFINITY, 11.5);
        b.add_constraint("c2", &r2, f64::NEG_INFINITY, 9.5);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 6];
        lp
    }

    // The pseudocost lever's non-vacuity arm: the search's observe hook must feed the rule on
    // every solved child. The rule is lent to the search and read after it.
    #[test]
    fn observations_flow_and_the_pseudocosts_learn() {
        let lp = deeper();
        let mut pc = Pseudocost::default();
        // Root cuts off: the loop closes this fixture's root, and the test needs the tree to branch.
        // No restart: the root's reduced-cost fixing would restart on a model with no tree left.
        let opts = Options {
            root_cuts: false,
            restart: false,
            ..Options::default()
        };
        let sol = search_with(&lp, &opts, &mut pc);
        assert_eq!(sol.status, Status::Optimal);
        assert!(sol.nodes > 1, "fixture must actually branch");
        assert!(
            pc.observations() > 0,
            "no observations reached the brancher on a {}-node tree",
            sol.nodes
        );
    }

    // The reliability lever gate's 40-item, 4-row 0/1 multi-knapsack (seed `0x1052`): a tree of
    // hundreds of nodes.
    fn reliability_knapsack() -> Model {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let mut seed: u64 = 0x1052;
        let mut next = |lo: u64, span: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (lo + (seed >> 33) % span) as f64
        };
        let n = 40;
        let vars: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), next(10, 90), 0.0, 1.0))
            .collect();
        for i in 0..4 {
            let row: Vec<_> = vars.iter().map(|&v| (v, next(5, 60))).collect();
            let cap = 0.4 * row.iter().map(|&(_, w)| w).sum::<f64>();
            b.add_constraint(format!("c{i}"), &row, f64::NEG_INFINITY, cap);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        lp
    }

    // The reliability lever's non-vacuity arm: strong branching solves child LPs, the search
    // counts the ones the rule counts, and they seed the pseudocosts.
    #[test]
    fn strong_branching_fires_and_seeds_the_pseudocosts() {
        let lp = reliability_knapsack();
        let mut rel = crate::mip::brancher::Reliability::default();
        // One racer, so the lent rule's own count is the search's; the root's own fixing and
        // cuts off, so the tree branches.
        let opts = Options {
            workers: Some(1),
            fix_propagate: false,
            propagation: false,
            presolve: false,
            root_cuts: false,
            probing_race: false,
            // No restart: a restarted search branches with a fresh rule, and the lent rule's
            // count would cover the first search only.
            restart: false,
            ..Options::default()
        };
        let sol = search_with(&lp, &opts, &mut rel);
        assert_eq!(sol.status, Status::Optimal);
        assert!(sol.sb_probes > 0, "no child LP was solved to branch");
        assert_eq!(sol.sb_probes, rel.probes());
        assert!(sol.sb_iters <= sol.lp_iters);
        // Every probe pair seeds two observations; the nodes' own children add theirs.
        assert!(rel.pseudocost().observations() >= sol.sb_probes / 2);
    }

    /// Branches on the most fractional column, and panics instead when it is the copy chosen to
    /// fail: the lead's own rule (`lead`), or the copies the helpers branch with.
    /// `failed` counts the selects of the failing copies, shared by every copy: a run whose count
    /// stays 0 never reached the failing rule and tests nothing.
    struct PanicsWhenItBranches {
        lead: bool,
        fails: bool,
        failed: Arc<AtomicUsize>,
    }

    impl Brancher for PanicsWhenItBranches {
        fn select(&mut self, lp: &Model, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
            if self.fails {
                self.failed.fetch_add(1, Ordering::SeqCst);
            }
            assert!(!self.fails, "this racer's rule fails on purpose");
            MostFractional.select(lp, x, int_tol)
        }

        fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
            Some(Box::new(PanicsWhenItBranches {
                lead: self.lead,
                fails: !self.lead,
                failed: Arc::clone(&self.failed),
            }))
        }
    }

    /// Run `solve` on a thread of its own: `Some` with how the thread ended when it ends within
    /// `secs`, `None` when it is still running then.
    fn ends_within(
        secs: u64,
        solve: impl FnOnce() + Send + 'static,
    ) -> Option<std::thread::Result<()>> {
        let (done, ended) = std::sync::mpsc::channel::<()>();
        let thread = std::thread::spawn(move || {
            // Dropped when `solve` returns or unwinds: either disconnects the channel.
            let _done = done;
            solve();
        });
        match ended.recv_timeout(std::time::Duration::from_secs(secs)) {
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
            Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Some(thread.join()),
        }
    }

    /// A racer that panics ends the race with its panic, whether it is the lead or a helper: the
    /// race halts as the racer unwinds, so the racers waiting for work are released and the solve
    /// returns the panic instead of waiting forever for the failed racer's nodes.
    ///
    /// Whether a helper branches at all is the race's timing: the lead can close the tree before
    /// it donates a node. A run whose failing rule never ran proves nothing either way, so such a
    /// run is repeated, and the assertion is read on a run in which the rule did fail.
    #[test]
    fn a_panicking_racer_ends_the_race_with_its_panic() {
        const ATTEMPTS: usize = 20;
        for lead in [true, false] {
            let mut reached = false;
            for _ in 0..ATTEMPTS {
                // Four racers on a tree large enough that the lead branches at the root and donates
                // nodes; the root's cuts and fixing off, so the root does not close the knapsack.
                let lp = multi_knapsack();
                let opts = Options {
                    workers: Some(4),
                    root_cuts: false,
                    fix_propagate: false,
                    // A helper must branch for the rule to fail: in the pool one racer is a standing
                    // worker, and the others can close this tree before a helper branches.
                    heuristic_queue_capacity: 1,
                    heuristic_pool: false,
                    ..Options::default()
                };
                let failed = Arc::new(AtomicUsize::new(0));
                let rule = PanicsWhenItBranches {
                    lead,
                    fails: lead,
                    failed: Arc::clone(&failed),
                };
                let ended = ends_within(60, move || {
                    let _ = search_with(&lp, &opts, rule);
                });
                let Some(joined) = ended else {
                    panic!(
                        "the race did not end within 60 s (the failing racer is the lead: {lead})"
                    );
                };
                if failed.load(Ordering::SeqCst) == 0 {
                    // No failing rule ran: the tree closed before a helper branched.
                    assert!(
                        joined.is_ok(),
                        "a panic with no failing rule run (lead: {lead})"
                    );
                    continue;
                }
                assert!(
                    joined.is_err(),
                    "the racer's panic propagates (lead: {lead})"
                );
                reached = true;
                break;
            }
            assert!(
                reached,
                "the failing rule never ran in {ATTEMPTS} races (lead: {lead}): no helper branched"
            );
        }
    }
}
