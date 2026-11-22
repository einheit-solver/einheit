//! **Fix-and-propagate**: a primal heuristic that fixes every integer column in turn and
//! propagates the rows after each fixing, with no LP until the walk is done (the shift-and-propagate
//! family: Berthold & Hendel 2015, *Shift-and-propagate*; Achterberg 2007, §9 on diving).
//!
//! From the root LP's point `x`, the integer columns are taken most-integral first, the values
//! the LP is surest about. Each is fixed to `x_j` rounded, or in a direction no row locks where
//! the rounding is a tie. After each fixing the node propagator ([`crate::mip::propagate`]) runs, so
//! every consequence (a binary a packing row now forces to 0, a flow bound a capacity row now
//! caps) is applied before the next choice, and a contradiction surfaces at the fixing that caused
//! it. A contradiction is undone: the box is restored from the walk's undo trail to what it was
//! before the fixing (the bounds every tightening replaced, popped latest first, as a constraint
//! solver's trail does), and the column is tried at its other rounding (at the neighbouring value in its box when its LP value was
//! integral, for a binary the other value). When that fails too, the walk gives up, or, with
//! backtracking on ([`FixPropParams::backtrack`]), it undoes fixings, latest first, back to the last
//! one whose other value it has not tried, takes that value and walks on from there (chronological
//! backtracking, as a constraint solver's depth-first search does). Either way it stops after a
//! budget of undone contradictions ([`MAX_FLIPS`] by default), every retry and every backtrack
//! counting one.
//!
//! With repair on ([`FixPropParams::repair`]), a fixing that contradicts is first repaired
//! instead of undone, as fix-propagate-repair does (Salvagnin, Roberti & Fischetti 2025): the
//! fixing is forced, a WalkSAT-style walk ([`crate::mip::repair`]) shifts the intervals of the columns
//! already fixed until every row holds, and the box is propagated again from there. Only when the
//! walk or that propagation fails is the fixing undone and its other value tried, as above.
//!
//! When the walk along the LP's point finds no point, a second walk runs from the root box along
//! the rows' locks instead ([`Guide::Locks`]): the most locked columns first, each moved the way
//! fewer rows that can still be violated forbid. It reads no LP value, so it reaches points the
//! LP's rounding steers away from.
//!
//! When every integer column is fixed, one warm-started LP over the model with those bounds sets
//! the continuous columns. It solves a restriction of the root LP from the root's basis, so it may
//! take at most as many simplex iterations as the root LP took from a slack basis
//! ([`FixPropParams::max_lp_iters`]): a restriction that needs more costs more than the root LP
//! itself. Its point is a candidate incumbent: the caller verifies it on the original model, as it
//! verifies every candidate, so the heuristic can only offer a point and never admit one.
//!
//! This is the difference from the rounding dive (the crate's `dive` module), which re-solves the
//! LP after every fixing and does not propagate. It learns a fixing was impossible only from an
//! infeasible LP, several fixings too late.

use crate::lp::solution::BasisStatus;
use crate::lp::{Model, Options as LpOptions, Sense, Status as LpStatus, WarmStart, reoptimize};
use std::time::Instant;

use crate::mip::dive::variable_locks;
use crate::mip::incumbent::{self, Incumbent};
use crate::mip::propagate::{NodeBox, Propagator, RowView, Tolerances, activity};
use crate::mip::repair::{self, Repair, Repaired};

/// Contradictions one walk may undo, by trying a column's other value or by backtracking, before it
/// gives up: the default of [`Options::fix_propagate_flips`](crate::mip::Options::fix_propagate_flips).
/// Provisional, not fitted: each undo restores the box from the trail and propagates the other
/// value, so the cap bounds that cost.
pub const MAX_FLIPS: usize = 64;

/// Propagation work per fixing, in passes over the model's nonzeros, at least
/// [`WORK_FLOOR`]. Provisional, not fitted: one fixing's consequences rarely run a whole pass.
pub const PASSES_PER_FIX: f64 = 1.0;

/// The least propagation work a fixing may spend, in row-nonzero visits.
pub const WORK_FLOOR: u64 = 1_000;

/// Why a walk ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FixPropStop {
    /// The walk did not run.
    #[default]
    NotRun,
    /// The time limit came before the walk ended.
    Time,
    /// Propagating the root box alone proved it empty.
    RootEmpty,
    /// A column contradicted at both its values, and no earlier fixing had a value left to try.
    BothRoundings,
    /// The budget of undone contradictions was spent and another came.
    FlipCap,
    /// Every integer column was fixed, and the LP over the continuous ones proved that no
    /// continuous point completes the fixings.
    LpInfeasible,
    /// Every integer column was fixed, and the LP over the continuous ones ended without a point:
    /// at its iteration bound or the time limit, or unbounded, which a restriction of the root's
    /// bounded LP is only through numerical trouble.
    LpUnfinished,
    /// The point failed verification on the model.
    VerifyFailed,
    /// The point verified: a candidate incumbent.
    Found,
}

impl FixPropStop {
    /// The token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            FixPropStop::NotRun => "not-run",
            FixPropStop::Time => "time",
            FixPropStop::RootEmpty => "root-empty",
            FixPropStop::BothRoundings => "both-roundings",
            FixPropStop::FlipCap => "flip-cap",
            FixPropStop::LpInfeasible => "lp-infeasible",
            FixPropStop::LpUnfinished => "lp-unfinished",
            FixPropStop::VerifyFailed => "verify-failed",
            FixPropStop::Found => "found",
        }
    }
}

/// What one walk did.
#[derive(Debug, Default)]
pub struct FixPropOutcome {
    /// Why each walk of [`GUIDES`] ended, in their order; [`FixPropStop::NotRun`] for a walk that
    /// did not run because one before it found a point.
    pub stops: [FixPropStop; GUIDES.len()],
    /// Walks run.
    pub walks: u64,
    /// Integer columns the walks fixed by choice (the rest propagation fixed).
    pub decisions: u64,
    /// Contradictions undone, by trying a column's other value or by backtracking.
    pub flips: u64,
    /// Of those, the backtracks: fixings undone to change an earlier column's value.
    pub backtracks: u64,
    /// Contradictions the repair walk was run on ([`FixPropParams::repair`]); each also counts
    /// as a flip.
    pub repairs: u64,
    /// Of those, the ones it repaired: every row held after the walk and the box propagated.
    pub repaired: u64,
    /// LP solves (at most one per walk, after its last fixing).
    pub lp_solves: u64,
    /// Simplex iterations in those solves.
    pub lp_iters: u64,
    /// The candidate, verified on the model the walk searched.
    pub incumbent: Option<Incumbent>,
    /// What the walks cost (measurement only, the `stats` feature): the final LPs' wall here,
    /// the walks' whole wall filled in by the caller that timed them.
    #[cfg(feature = "stats")]
    pub work: FixPropWork,
}

/// What fix-and-propagate's walks cost, for `--stats`: measurement only, compiled in by the
/// `stats` feature and absent from a default build.
#[cfg(feature = "stats")]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct FixPropWork {
    /// The walks' wall seconds, propagation and final LPs together.
    pub secs: f64,
    /// The final LPs over the continuous columns: solves, simplex iterations and wall seconds.
    pub lp_solves: u64,
    /// Simplex iterations in those solves.
    pub lp_iters: u64,
    /// Wall seconds in those solves.
    pub lp_secs: f64,
}

#[cfg(feature = "stats")]
impl FixPropWork {
    /// Add `other`'s work to this one.
    pub fn add(&mut self, other: &FixPropWork) {
        self.secs += other.secs;
        self.lp_solves += other.lp_solves;
        self.lp_iters += other.lp_iters;
        self.lp_secs += other.lp_secs;
    }
}

/// How far a walk may go: to undo contradictions, and in its final LP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixPropParams {
    /// Undone contradictions per walk, retries and backtracks together.
    pub max_flips: usize,
    /// Whether a column whose both values contradict sends the walk back to an earlier fixing,
    /// instead of ending it.
    pub backtrack: bool,
    /// The most simplex iterations a walk's final LP may take: the search passes the root LP's
    /// own count from a slack basis. That LP solves a restriction of the root LP, warm from the
    /// root's basis, and one that needs more pivots than the root LP took cold costs more than
    /// the root LP itself. A walk whose LP reaches it ends [`FixPropStop::LpUnfinished`].
    /// `u64::MAX` bounds nothing.
    pub max_lp_iters: u64,
    /// Whether a contradiction is first repaired by shifting fixed columns ([`crate::mip::repair`])
    /// before the fixing is undone.
    pub repair: bool,
}

impl Default for FixPropParams {
    fn default() -> Self {
        FixPropParams {
            max_flips: MAX_FLIPS,
            backtrack: false,
            max_lp_iters: u64::MAX,
            repair: false,
        }
    }
}

/// Which order and values a walk takes its fixings in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guide {
    /// The root LP's point: the most integral columns first, each at its nearer rounding.
    LpPoint,
    /// The rows' locks: the most locked columns first, each moved the way fewer rows that can
    /// still be violated forbid, the objective breaking a tie. It reads no LP value, so it reaches
    /// points the LP's rounding does not (Achterberg 2007, §9.1, on rounding by locks).
    Locks,
}

/// The walks, in the order they run; a walk runs only when the ones before it found no point.
pub const GUIDES: [Guide; 2] = [Guide::LpPoint, Guide::Locks];

/// Walk `model` (the model the root LP solved, rows and bounds), fixing every integer column and
/// propagating after each, then solving the LP over the continuous columns: first along the root
/// LP's point `x` (basis `basis`), then, when that finds no point, along the rows' locks.
/// `orig_check` is the model a candidate is verified on before it is offered: the search's model,
/// whose columns `model` shares. `params` bounds how each walk undoes contradictions.
#[allow(clippy::too_many_arguments)]
pub fn fix_and_propagate(
    model: &Model,
    orig_check: &Model,
    lp_opts: &LpOptions,
    basis: &[BasisStatus],
    x: &[f64],
    int_tol: f64,
    feas_tol: f64,
    time_limit: Option<f64>,
    params: FixPropParams,
) -> FixPropOutcome {
    fix_and_propagate_with(
        model, orig_check, lp_opts, basis, x, int_tol, feas_tol, time_limit, params, true,
    )
}

/// [`fix_and_propagate`]'s body. `exact` keeps running exact activities of the integral rows
/// ([`Propagator::exact_activities`]): a fixing then skips the rows it leaves unable to tighten,
/// as a fixing to 0 leaves a long set-partitioning row, instead of scanning each. It changes
/// nothing a walk derives, which the tests check against the plain scan.
#[allow(clippy::too_many_arguments)]
fn fix_and_propagate_with(
    model: &Model,
    orig_check: &Model,
    lp_opts: &LpOptions,
    basis: &[BasisStatus],
    x: &[f64],
    int_tol: f64,
    feas_tol: f64,
    time_limit: Option<f64>,
    params: FixPropParams,
    exact: bool,
) -> FixPropOutcome {
    let mut out = FixPropOutcome::default();
    let deadline = time_limit.and_then(|t| crate::lp::deadline::after(Instant::now(), t));
    let tol = Tolerances {
        feas: feas_tol,
        int: int_tol,
    };
    let rows = RowView::new(model);
    let work_per_fix = ((PASSES_PER_FIX * rows.nnz() as f64).ceil() as u64).max(WORK_FLOOR);
    let mut prop = Propagator::new(model, &rows);
    prop.keep_undo();
    if exact {
        prop.exact_activities(model);
    }
    let locks = variable_locks(model);
    let mut repair = params
        .repair
        .then(|| Repair::new(model.num_rows(), REPAIR_SEED));
    for (w, guide) in GUIDES.into_iter().enumerate() {
        let clean = prop.budget_stops();
        if !root_box(&mut prop, model, tol, work_per_fix) {
            out.stops[w] = FixPropStop::RootEmpty;
            return out;
        }
        out.walks += 1;
        let stop = match walk(
            &mut prop,
            model,
            &rows,
            x,
            guide,
            &locks,
            tol,
            work_per_fix,
            clean,
            deadline,
            params,
            repair.as_mut(),
            &mut out,
        ) {
            Some(stop) => stop,
            None => finish(
                &prop,
                model,
                orig_check,
                lp_opts,
                basis,
                int_tol,
                feas_tol,
                deadline,
                params.max_lp_iters,
                &mut out,
            ),
        };
        out.stops[w] = stop;
        if stop == FixPropStop::Found || stop == FixPropStop::Time {
            break;
        }
    }
    out
}

/// One walk from the root box in `prop`: every integer column fixed in `guide`'s order and value,
/// with a propagation after each. `clean` is the propagator's budget stops before the root box was
/// loaded ([`undo`]). `None` when every integer column ends fixed; otherwise why the walk stopped.
#[allow(clippy::too_many_arguments)]
fn walk(
    prop: &mut Propagator<'_>,
    model: &Model,
    rows: &RowView,
    x: &[f64],
    guide: Guide,
    (down_locks, up_locks): &(Vec<u32>, Vec<u32>),
    tol: Tolerances,
    work_per_fix: u64,
    clean: u64,
    deadline: Option<Instant>,
    params: FixPropParams,
    mut repair: Option<&mut Repair>,
    out: &mut FixPropOutcome,
) -> Option<FixPropStop> {
    let max_flips = params.max_flips;
    let n = model.num_cols();
    let mut order: Vec<usize> = (0..n).filter(|&j| model.is_integer(j)).collect();
    match guide {
        Guide::LpPoint => {
            let frac = |j: usize| (x[j] - x[j].round()).abs();
            order.sort_by(|&a, &b| frac(a).total_cmp(&frac(b)).then(a.cmp(&b)));
        }
        Guide::Locks => {
            let total = |j: usize| down_locks[j] + up_locks[j];
            order.sort_by(|&a, &b| total(b).cmp(&total(a)).then(a.cmp(&b)));
        }
    }
    let minimize = if model.sense == Sense::Minimize {
        1.0
    } else {
        -1.0
    };

    // The fixings made, in order: a column's position in `order`, the value not yet
    // tried, and the box before it on the undo trail. A backtrack pops back to an untried value.
    let mut stack: Vec<Decision> = Vec::new();
    let mut flips = 0;
    let mut at = 0;
    while at < order.len() {
        let j = order[at];
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return Some(FixPropStop::Time);
        }
        let (lo, hi) = (prop.lower()[j], prop.upper()[j]);
        if lo == hi {
            at += 1;
            continue; // propagation fixed it already
        }
        // The value first tried, and which way from it the other is taken when the LP value is
        // integral or the value is a bound.
        let (first, second) = match guide {
            Guide::LpPoint => {
                let (flo, fhi) = (x[j].floor().clamp(lo, hi), x[j].ceil().clamp(lo, hi));
                // Nearer rounding first; on a tie, up only when down is locked and up is not.
                let (dn, up) = (x[j] - flo, fhi - x[j]);
                let round_up = dn > up || (dn == up && down_locks[j] > 0 && up_locks[j] == 0);
                let first = if flo == fhi || !round_up { flo } else { fhi };
                let second = if flo == fhi {
                    neighbour(first, lo, hi, up_locks[j] <= down_locks[j])
                } else if first == flo {
                    fhi
                } else {
                    flo
                };
                (first, second)
            }
            Guide::Locks => {
                let (dl, ul) = live_locks(&prop.nb, model, rows, j, tol, work_per_fix)
                    .unwrap_or((down_locks[j], up_locks[j]));
                let cost = minimize * model.obj[j];
                let go_up = ul < dl || (ul == dl && cost < 0.0);
                // A bound in the chosen direction, or the LP value rounded where that is infinite.
                let at = |v: f64| {
                    if v.is_finite() {
                        v
                    } else {
                        x[j].round().clamp(lo, hi)
                    }
                };
                let first = if go_up { at(hi) } else { at(lo) };
                (first, neighbour(first, lo, hi, !go_up))
            }
        };
        let mark = prop.undo_mark();
        if fix(prop, model, j, first, tol, work_per_fix) {
            stack.push(Decision {
                at,
                col: j,
                other: Some(second),
                mark,
            });
            out.decisions += 1;
            at += 1;
            continue;
        }
        if let Some(rep) = repair.as_deref_mut() {
            if flips >= max_flips {
                return Some(FixPropStop::FlipCap);
            }
            flips += 1;
            out.flips += 1;
            out.repairs += 1;
            if repair_fixing(prop, model, rows, rep, j, first, tol, work_per_fix) {
                stack.push(Decision {
                    at,
                    col: j,
                    other: Some(second),
                    mark,
                });
                out.repaired += 1;
                out.decisions += 1;
                at += 1;
                continue;
            }
        }
        if flips >= max_flips {
            return Some(FixPropStop::FlipCap);
        }
        flips += 1;
        out.flips += 1;
        if undo(prop, model, mark, stack.len(), tol, work_per_fix, clean)
            && fix(prop, model, j, second, tol, work_per_fix)
        {
            stack.push(Decision {
                at,
                col: j,
                other: None,
                mark,
            });
            out.decisions += 1;
            at += 1;
            continue;
        }
        if !params.backtrack {
            return Some(FixPropStop::BothRoundings);
        }
        // Both values contradict: undo fixings, latest first, back to one with a value untried.
        loop {
            let Some(d) = stack.pop() else {
                return Some(FixPropStop::BothRoundings);
            };
            let Some(other) = d.other else { continue };
            if flips >= max_flips {
                return Some(FixPropStop::FlipCap);
            }
            flips += 1;
            out.flips += 1;
            out.backtracks += 1;
            if undo(prop, model, d.mark, stack.len(), tol, work_per_fix, clean)
                && fix(prop, model, d.col, other, tol, work_per_fix)
            {
                stack.push(Decision {
                    at: d.at,
                    col: d.col,
                    other: None,
                    mark: d.mark,
                });
                at = d.at + 1;
                break;
            }
        }
    }
    None
}

/// One fixing a walk made: the column's position in the walk's order, the column, the
/// other value still to try on a backtrack (`None` once both are tried), and the undo trail's mark
/// before the fixing, which restores the box it was made in.
#[derive(Debug, Clone, Copy)]
struct Decision {
    at: usize,
    col: usize,
    other: Option<f64>,
    mark: usize,
}

/// The value next to `v` in the box `[lo, hi]` (`lo < hi`): one up when `up` is preferred or `v`
/// is the lower bound, one down otherwise or at the upper bound.
fn neighbour(v: f64, lo: f64, hi: f64, up: bool) -> f64 {
    if v < hi && (up || v <= lo) {
        v + 1.0
    } else {
        v - 1.0
    }
}

/// Column `j`'s down and up locks, counted over the rows the box can still violate: a row whose
/// activity range already lies inside its sides locks nothing. `None` when `j`'s rows hold more
/// than `budget` nonzeros, and the caller reads the model's locks instead.
fn live_locks(
    nb: &NodeBox,
    model: &Model,
    rows: &RowView,
    j: usize,
    tol: Tolerances,
    budget: u64,
) -> Option<(u32, u32)> {
    let span = model.col_ptr[j]..model.col_ptr[j + 1];
    let visits: u64 = span
        .clone()
        .map(|k| rows.row(model.row_idx[k]).0.len() as u64)
        .sum();
    if visits > budget {
        return None;
    }
    let (mut down, mut up) = (0, 0);
    for k in span {
        let (i, a) = (model.row_idx[k], model.val[k]);
        let (cols, vals) = rows.row(i);
        let act = activity(nb, cols, vals);
        let (rlo, rhi) = (model.row_lower[i], model.row_upper[i]);
        let lo_live = rlo.is_finite() && act.min() < rlo - tol.feas * rlo.abs().max(1.0);
        let hi_live = rhi.is_finite() && act.max() > rhi + tol.feas * rhi.abs().max(1.0);
        if (a > 0.0 && lo_live) || (a < 0.0 && hi_live) {
            down += 1;
        }
        if (a > 0.0 && hi_live) || (a < 0.0 && lo_live) {
            up += 1;
        }
    }
    Some((down, up))
}

/// Every integer column is fixed in `prop`'s box: the LP over the continuous columns sets the
/// rest, in at most `max_lp_iters` simplex iterations, and the point is verified on `orig_check`.
#[allow(clippy::too_many_arguments)]
fn finish(
    prop: &Propagator<'_>,
    model: &Model,
    orig_check: &Model,
    lp_opts: &LpOptions,
    basis: &[BasisStatus],
    int_tol: f64,
    feas_tol: f64,
    deadline: Option<Instant>,
    max_lp_iters: u64,
    out: &mut FixPropOutcome,
) -> FixPropStop {
    let n = orig_check.num_cols();
    let fixings: Vec<(usize, f64, f64)> = (0..n)
        .filter(|&j| model.is_integer(j))
        .map(|j| (j, prop.lower()[j], prop.lower()[j]))
        .collect();
    let has_continuous = (0..n).any(|j| !model.is_integer(j));
    let point = if has_continuous {
        let warm = WarmStart {
            basis,
            bound_changes: &fixings,
        };
        let mut o = lp_opts.clone();
        o.time_limit = deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64());
        o.max_iters = o.max_iters.min(max_lp_iters);
        #[cfg(feature = "stats")]
        let started = Instant::now();
        let sol = reoptimize(model, &warm, &o);
        out.lp_solves += 1;
        out.lp_iters += sol.iters;
        #[cfg(feature = "stats")]
        {
            out.work.lp_solves += 1;
            out.work.lp_iters += sol.iters;
            out.work.lp_secs += started.elapsed().as_secs_f64();
        }
        match sol.status {
            LpStatus::Optimal => {}
            LpStatus::Infeasible => return FixPropStop::LpInfeasible,
            LpStatus::Unbounded | LpStatus::IterationLimit => return FixPropStop::LpUnfinished,
        }
        sol.x[..n].to_vec()
    } else {
        prop.lower()[..n].to_vec()
    };
    out.incumbent = incumbent::verify(orig_check, &point, int_tol, feas_tol);
    if out.incumbent.is_some() {
        FixPropStop::Found
    } else {
        FixPropStop::VerifyFailed
    }
}

/// Fix column `j` at `v` and propagate. `false` when the fixing or its propagation proves the box
/// empty; the box is then left as the contradiction found it, and the caller undoes it.
fn fix(
    prop: &mut Propagator<'_>,
    model: &Model,
    j: usize,
    v: f64,
    tol: Tolerances,
    work: u64,
) -> bool {
    if prop.nb.tighten(j, v, v, tol).is_err() {
        return false;
    }
    prop.propagate(model, tol, work).is_ok()
}

/// Repair walks per contradiction: a repaired box whose propagation contradicts again is walked
/// again from where that propagation stopped, at most this many times. Provisional, not fitted.
const REPAIR_ROUNDS: usize = 8;

/// The repair walk's seed: fixed, so the same walk makes the same moves.
const REPAIR_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Column `j`'s fixing at `v` contradicted, leaving the box as the contradiction found it: force
/// the fixing, walk the fixed columns' intervals until every row holds ([`Repair::run`]), and
/// propagate the repaired box from every row; when that propagation contradicts, walk again from
/// where it stopped, up to [`REPAIR_ROUNDS`] times. `true` when a propagation finds no
/// contradiction; on `false` the caller undoes the fixing.
#[allow(clippy::too_many_arguments)]
fn repair_fixing(
    prop: &mut Propagator<'_>,
    model: &Model,
    rows: &RowView,
    rep: &mut Repair,
    j: usize,
    v: f64,
    tol: Tolerances,
    work: u64,
) -> bool {
    if v < model.col_lower[j] || v > model.col_upper[j] {
        return false;
    }
    if prop.lower()[j] != v || prop.upper()[j] != v {
        prop.nb.shift(j, v, v);
    }
    let budget = work.saturating_mul(4);
    for _ in 0..REPAIR_ROUNDS {
        if rep.run(prop, model, rows, tol, repair::STEPS, budget) != Repaired::Feasible {
            return false;
        }
        prop.seed_all_rows();
        if prop.propagate(model, tol, budget).is_ok() {
            return true;
        }
    }
    false
}

/// Restore the box a fixing was made in, at the undo trail's `mark`, below `depth` fixings kept.
/// When a propagation of this walk, its root box's included, has stopped on its work budget (the
/// propagator's budget stops are past `clean`), the rows it dropped were never revisited, so every
/// box on the trail can miss consequences of its fixings, a contradiction included, that a pass
/// over every row finds. The restored box is then propagated again from every row under the budget
/// a rebuild of `depth` fixings has. `false` when that proves the box empty.
fn undo(
    prop: &mut Propagator<'_>,
    model: &Model,
    mark: usize,
    depth: usize,
    tol: Tolerances,
    work: u64,
    clean: u64,
) -> bool {
    prop.undo_to(mark);
    if prop.budget_stops() == clean {
        return true;
    }
    prop.seed_all_rows();
    let w = work.saturating_mul(4).saturating_add(depth as u64 * work);
    prop.propagate(model, tol, w).is_ok()
}

/// Load the root box, the model's bounds, and propagate it from every row. `false` when that box
/// is empty.
fn root_box(prop: &mut Propagator<'_>, model: &Model, tol: Tolerances, work: u64) -> bool {
    prop.load(&[]);
    prop.seed_all_rows();
    prop.propagate(model, tol, work.saturating_mul(4)).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Sense, VarType, solve as lp_solve};
    use crate::model::ModelBuilder;

    fn root(lp: &Model) -> (Vec<BasisStatus>, Vec<f64>) {
        // The search's own LP options: dual simplex, presolve off, so the basis covers every
        // column and row.
        let s = lp_solve(lp, &crate::mip::Options::default().lp);
        assert_eq!(s.status, LpStatus::Optimal);
        (s.var_status, s.x)
    }

    fn walk(lp: &Model) -> FixPropOutcome {
        let (basis, x) = root(lp);
        let opts = crate::mip::Options::default().lp;
        fix_and_propagate(
            lp,
            lp,
            &opts,
            &basis,
            &x,
            1e-6,
            1e-6,
            None,
            FixPropParams::default(),
        )
    }

    /// A dead end one level down: min −10a over binaries a, b, c with
    /// c ≥ a − b, c ≤ 1 − a + b, c ≥ a + b − 1, c ≤ 2 − a − b. The LP sits at a = 1, b = c = ½.
    /// The walk fixes a = 1 first (its LP value is integral), and nothing propagates. Then b = 0
    /// forces c to both 1 and 0, and so does b = 1. Only undoing a = 1 reaches a point:
    /// a = 0 leaves b and c free.
    #[test]
    fn a_dead_end_backtracks_to_an_earlier_fixing() {
        let mut b = ModelBuilder::new();
        let a = b.add_var("a", -10.0, 0.0, 1.0);
        let bb = b.add_var("b", 0.0, 0.0, 1.0);
        let c = b.add_var("c", 0.0, 0.0, 1.0);
        b.add_constraint("r1", &[(c, 1.0), (a, -1.0), (bb, 1.0)], 0.0, f64::INFINITY);
        b.add_constraint(
            "r2",
            &[(c, 1.0), (a, 1.0), (bb, -1.0)],
            f64::NEG_INFINITY,
            1.0,
        );
        b.add_constraint(
            "r3",
            &[(c, 1.0), (a, -1.0), (bb, -1.0)],
            -1.0,
            f64::INFINITY,
        );
        b.add_constraint(
            "r4",
            &[(c, 1.0), (a, 1.0), (bb, 1.0)],
            f64::NEG_INFINITY,
            2.0,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let (_, x) = root(&lp);
        assert_eq!(x, vec![1.0, 0.5, 0.5], "the LP point the walk starts from");
        let (basis, x) = root(&lp);
        let opts = crate::mip::Options::default().lp;
        let on = FixPropParams {
            backtrack: true,
            ..FixPropParams::default()
        };
        let out = fix_and_propagate(&lp, &lp, &opts, &basis, &x, 1e-6, 1e-6, None, on);
        assert_eq!(out.stops[0], FixPropStop::Found, "{:?}", out.stops);
        assert_eq!(out.backtracks, 1);
        let inc = out.incumbent.expect("a feasible point");
        assert_eq!(inc.x[0], 0.0, "a undone to 0: {:?}", inc.x);
        // Without backtracking the LP walk ends at the dead end.
        assert_eq!(walk(&lp).stops[0], FixPropStop::BothRoundings);
    }

    /// The same dead end, walked without backtracking but with repair: b = 0 under a = 1 forces c
    /// to 1 and violates c ≤ 1 − a + b. The repair walk shifts a fixed column instead of undoing
    /// b's fixing: a down to 0 breaks no other row, so it is the free move, and the walk goes on
    /// to a point the plain walk gives up before.
    #[test]
    fn a_dead_end_is_repaired_by_shifting_an_earlier_fixing() {
        let mut b = ModelBuilder::new();
        let a = b.add_var("a", -10.0, 0.0, 1.0);
        let bb = b.add_var("b", 0.0, 0.0, 1.0);
        let c = b.add_var("c", 0.0, 0.0, 1.0);
        b.add_constraint("r1", &[(c, 1.0), (a, -1.0), (bb, 1.0)], 0.0, f64::INFINITY);
        b.add_constraint(
            "r2",
            &[(c, 1.0), (a, 1.0), (bb, -1.0)],
            f64::NEG_INFINITY,
            1.0,
        );
        b.add_constraint(
            "r3",
            &[(c, 1.0), (a, -1.0), (bb, -1.0)],
            -1.0,
            f64::INFINITY,
        );
        b.add_constraint(
            "r4",
            &[(c, 1.0), (a, 1.0), (bb, 1.0)],
            f64::NEG_INFINITY,
            2.0,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let (basis, x) = root(&lp);
        let opts = crate::mip::Options::default().lp;
        let repair = FixPropParams {
            repair: true,
            ..FixPropParams::default()
        };
        let out = fix_and_propagate(&lp, &lp, &opts, &basis, &x, 1e-6, 1e-6, None, repair);
        assert_eq!(out.stops[0], FixPropStop::Found, "{:?}", out.stops);
        assert_eq!((out.repairs, out.repaired, out.backtracks), (1, 1, 0));
        let inc = out.incumbent.expect("a feasible point");
        assert_eq!(inc.x[0], 0.0, "a shifted to 0: {:?}", inc.x);
        // Without repair (and without backtracking) the walk ends at the dead end.
        assert_eq!(walk(&lp).stops[0], FixPropStop::BothRoundings);
    }

    /// A set-partitioning row and a packing row: x0 + x1 + x2 = 1, x0 + x1 ≤ 1 with the objective
    /// pulling all three up. The LP sits at a fractional point; the walk fixes one column to 1,
    /// propagation zeroes the others, and the point is feasible.
    #[test]
    fn a_partitioning_row_is_completed_by_propagation() {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let x: Vec<_> = (0..3)
            .map(|i| b.add_var(format!("x{i}"), 1.0 + f64::from(i) * 0.1, 0.0, 1.0))
            .collect();
        b.add_constraint("part", &[(x[0], 1.0), (x[1], 1.0), (x[2], 1.0)], 1.0, 1.0);
        b.add_constraint(
            "pack",
            &[(x[0], 2.0), (x[1], 1.0), (x[2], 1.0)],
            f64::NEG_INFINITY,
            1.5,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let out = walk(&lp);
        let inc = out.incumbent.expect("a feasible point");
        let ones = inc.x.iter().filter(|&&v| v == 1.0).count();
        assert_eq!(ones, 1, "one column at 1, got {:?}", inc.x);
    }

    /// x + y ≥ 1, x + z ≥ 1, y + z ≤ 1.2 over binaries, min 10x + y + 2z. Root propagation fixes
    /// nothing. The LP sits at x = 0.4, which rounds to 0, but x = 0 forces y = z = 1 and breaks
    /// the third row: propagation reports it at that fixing, and the walk flips x to 1.
    #[test]
    fn a_contradiction_flips_the_column() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 10.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        let z = b.add_var("z", 2.0, 0.0, 1.0);
        b.add_constraint("xy", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        b.add_constraint("xz", &[(x, 1.0), (z, 1.0)], 1.0, f64::INFINITY);
        b.add_constraint("yz", &[(y, 1.0), (z, 1.0)], f64::NEG_INFINITY, 1.2);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let out = walk(&lp);
        let inc = out.incumbent.expect("a feasible point");
        assert_eq!(inc.x[0], 1.0, "x flipped to 1: {:?}", inc.x);
        assert_eq!(out.flips, 1);
        assert_eq!(out.lp_solves, 0, "no continuous column, no LP");
        assert_eq!(out.stops, [FixPropStop::Found, FixPropStop::NotRun]);
    }

    /// A fixed-charge flow: y binary opens capacity 10 for a continuous flow f (f ≤ 10·y), demand
    /// needs f ≥ 4, and a second continuous g completes f + g = 7. Propagation fixes y = 1 at the
    /// root, but the continuous columns' own bounds (f = 4, g = 0) miss the equation: only the LP
    /// after the walk sets them.
    #[test]
    fn the_lp_sets_the_continuous_part() {
        let mut b = ModelBuilder::new();
        let y = b.add_var("y", 5.0, 0.0, 1.0);
        let f = b.add_var("f", 1.0, 0.0, 20.0);
        let g = b.add_var("g", 1.0, 0.0, 10.0);
        b.add_constraint("cap", &[(f, 1.0), (y, -10.0)], f64::NEG_INFINITY, 0.0);
        b.add_constraint("demand", &[(f, 1.0)], 4.0, f64::INFINITY);
        b.add_constraint("total", &[(f, 1.0), (g, 1.0)], 7.0, 7.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary, VarType::Continuous, VarType::Continuous];
        let out = walk(&lp);
        let inc = out.incumbent.expect("a feasible point");
        assert_eq!(inc.x[0], 1.0);
        assert!(
            (inc.x[1] + inc.x[2] - 7.0).abs() < 1e-9,
            "f + g = 7: {:?}",
            inc.x
        );
        assert!(
            (4.0 - 1e-9..=10.0 + 1e-9).contains(&inc.x[1]),
            "f in [4, 10]: {}",
            inc.x[1]
        );
        assert_eq!(out.lp_solves, 1);
    }

    /// min −10y + 100z + Σ x_j  s.t.  2y − z ≤ 1,  x_j + y ≥ ½ (j < 20), y, z binary, x_j ≥ 0.
    /// The LP sits at y = ½, z = 0, every x_j = 0. The LP walk fixes z = 0 (its LP value is
    /// integral), and propagation then fixes y = 0, so the final LP must lift every x_j to ½: a
    /// pivot each, from the root's basis.
    fn lifts() -> Model {
        let mut b = ModelBuilder::new();
        let y = b.add_var("y", -10.0, 0.0, 1.0);
        let z = b.add_var("z", 100.0, 0.0, 1.0);
        b.add_constraint("r", &[(y, 2.0), (z, -1.0)], f64::NEG_INFINITY, 1.0);
        for j in 0..20 {
            let x = b.add_var(format!("x{j}"), 1.0, 0.0, f64::INFINITY);
            b.add_constraint(
                format!("lift{j}"),
                &[(x, 1.0), (y, 1.0)],
                0.5,
                f64::INFINITY,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = [vec![VarType::Binary; 2], vec![VarType::Continuous; 20]].concat();
        lp
    }

    /// The final LP stops at its iteration bound, and the walk ends `lp-unfinished` rather than
    /// paying for a re-solve past it.
    #[test]
    fn a_final_lp_past_its_iteration_bound_ends_the_walk_unfinished() {
        let lp = lifts();
        let (basis, x) = root(&lp);
        assert_eq!(
            (x[0], x[1]),
            (0.5, 0.0),
            "the LP point the walk starts from"
        );
        let opts = crate::mip::Options::default().lp;
        let walk = |max_lp_iters| {
            let params = FixPropParams {
                max_lp_iters,
                ..FixPropParams::default()
            };
            fix_and_propagate(&lp, &lp, &opts, &basis, &x, 1e-6, 1e-6, None, params)
        };
        let free = walk(u64::MAX);
        assert_eq!(free.stops[0], FixPropStop::Found, "{:?}", free.stops);
        assert!(
            free.lp_iters >= 20,
            "the final LP lifts every x_j: {} iterations",
            free.lp_iters
        );
        let bounded = walk(free.lp_iters - 1);
        assert_eq!(
            bounded.stops[0],
            FixPropStop::LpUnfinished,
            "{:?}",
            bounded.stops
        );
    }

    /// x + 2y ≥ 1, x + 2z ≥ 1, y + z ≤ 1.5 over binaries, min 10x + y + z. Root propagation fixes
    /// nothing, and the LP sits at x = 0, y = z = 0.5: x's LP value is integral. Fixing x = 0
    /// rounds y and z up to 1 and breaks the third row, so the walk tries x's other value, 1.
    #[test]
    fn an_integral_lp_value_that_contradicts_takes_the_other_value() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 10.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        let z = b.add_var("z", 1.0, 0.0, 1.0);
        b.add_constraint("xy", &[(x, 1.0), (y, 2.0)], 1.0, f64::INFINITY);
        b.add_constraint("xz", &[(x, 1.0), (z, 2.0)], 1.0, f64::INFINITY);
        b.add_constraint("yz", &[(y, 1.0), (z, 1.0)], f64::NEG_INFINITY, 1.5);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let (_, root_x) = root(&lp);
        assert_eq!(root_x[0], 0.0, "the LP puts x at 0: {root_x:?}");
        let out = walk(&lp);
        let inc = out.incumbent.expect("a feasible point");
        assert_eq!(inc.x[0], 1.0, "x taken at 1: {:?}", inc.x);
        assert_eq!(out.flips, 1);
        assert_eq!(out.stops, [FixPropStop::Found, FixPropStop::NotRun]);
    }

    /// x1 + x2 + x3 ≥ 1, x2 = x3, x2 + x3 ≤ 1 over binaries, min 10·x1 + x2 + x3. The LP sits at
    /// x1 = 0, x2 = x3 = 0.5, but no integer point has x1 = 0. The LP walk fixes x1 = 0 first, and
    /// then both values of x2 contradict. The lock walk takes x2 first (the most locked), fixes it
    /// down (a lock tie, and down is cheaper), and propagation sets x3 = 0 and x1 = 1. With
    /// backtracking on, the LP walk goes back to x1 = 1 and finds the same point itself.
    #[test]
    fn the_lock_walk_finds_what_the_lp_walk_misses() {
        let mut b = ModelBuilder::new();
        let x1 = b.add_var("x1", 10.0, 0.0, 1.0);
        let x2 = b.add_var("x2", 1.0, 0.0, 1.0);
        let x3 = b.add_var("x3", 1.0, 0.0, 1.0);
        b.add_constraint(
            "cover",
            &[(x1, 1.0), (x2, 1.0), (x3, 1.0)],
            1.0,
            f64::INFINITY,
        );
        b.add_constraint("tie", &[(x2, 1.0), (x3, -1.0)], 0.0, 0.0);
        b.add_constraint("pack", &[(x2, 1.0), (x3, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let out = walk(&lp);
        let inc = out.incumbent.expect("a feasible point");
        assert_eq!(inc.x, vec![1.0, 0.0, 0.0]);
        assert_eq!(out.stops, [FixPropStop::BothRoundings, FixPropStop::Found]);
        assert_eq!(out.walks, 2);
        assert_eq!(out.flips, 1, "the lock walk's first value holds");
        // With backtracking the LP walk goes back past x2 to x1 and finds the point alone.
        let (basis, x) = root(&lp);
        let opts = crate::mip::Options::default().lp;
        let on = FixPropParams {
            backtrack: true,
            ..FixPropParams::default()
        };
        let out = fix_and_propagate(&lp, &lp, &opts, &basis, &x, 1e-6, 1e-6, None, on);
        assert_eq!(
            out.incumbent.expect("a feasible point").x,
            vec![1.0, 0.0, 0.0]
        );
        assert_eq!(out.stops, [FixPropStop::Found, FixPropStop::NotRun]);
        assert_eq!(out.backtracks, 1);
    }

    /// x + y ≥ 1 locks x down while y is free, and nothing once y = 1 satisfies it.
    #[test]
    fn a_row_the_box_satisfies_locks_nothing() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        b.add_constraint("cover", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let rows = RowView::new(&lp);
        let mut prop = Propagator::new(&lp, &rows);
        prop.load(&[]);
        let tol = Tolerances {
            feas: 1e-6,
            int: 1e-6,
        };
        assert_eq!(live_locks(&prop.nb, &lp, &rows, 0, tol, 100), Some((1, 0)));
        prop.nb.tighten(1, 1.0, 1.0, tol).unwrap();
        assert_eq!(live_locks(&prop.nb, &lp, &rows, 0, tol, 100), Some((0, 0)));
        assert_eq!(
            live_locks(&prop.nb, &lp, &rows, 0, tol, 1),
            None,
            "over budget"
        );
    }

    /// x = y = z and x + y = 1 over binaries: no integer point exists. Both values of the first
    /// column contradict in each walk, and they give up with no candidate.
    #[test]
    fn a_model_with_no_integer_point_gives_up() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        let z = b.add_var("z", 1.0, 0.0, 1.0);
        b.add_constraint("sum", &[(x, 1.0), (y, 1.0)], 1.0, 1.0);
        b.add_constraint("xz", &[(x, 1.0), (z, -1.0)], 0.0, 0.0);
        b.add_constraint("yz", &[(y, 1.0), (z, -1.0)], 0.0, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let out = walk(&lp);
        assert!(out.incumbent.is_none());
        assert_eq!(out.flips, 2, "one per walk");
        assert_eq!(out.stops, [FixPropStop::BothRoundings; 2]);
    }

    /// Two binaries that must differ (x + y = 1) and a third tied to the first (z = x): whichever
    /// the walk fixes first, propagation completes the rest, and no contradiction arises.
    #[test]
    fn propagation_fixes_what_follows_from_a_choice() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        let z = b.add_var("z", 1.0, 0.0, 1.0);
        b.add_constraint("one", &[(x, 1.0), (y, 1.0)], 1.0, 1.0);
        b.add_constraint("tie", &[(x, 1.0), (z, -1.0)], 0.0, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let out = walk(&lp);
        let inc = out.incumbent.expect("a feasible point");
        assert_eq!(inc.x[0] + inc.x[1], 1.0);
        assert_eq!(inc.x[0], inc.x[2]);
        assert_eq!(out.decisions, 1, "one choice, the rest propagated");
        assert_eq!(out.flips, 0);
    }

    /// A propagation cut short by its budget drops the rows still queued, and nothing revisits
    /// them, so a box restored from the trail can miss what a pass over every row finds (on
    /// decomp2 a dead end the walk then spent its flips in). Over binaries with x0 fixed at 1,
    /// x0 ≤ x1 ≤ x2 ≤ x3: a budget of one row reaches x1 only. Once a walk has stopped on its
    /// budget, every undo propagates the restored box from every row and reaches x3, the second
    /// as much as the first, since popping back below a full pass undoes it too; before any
    /// budget stop an undo only restores.
    #[test]
    fn an_undo_after_a_budget_stop_propagates_every_row() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..4)
            .map(|i| b.add_var(format!("x{i}"), 0.0, if i == 0 { 1.0 } else { 0.0 }, 1.0))
            .collect();
        for w in x.windows(2) {
            b.add_constraint(
                "chain",
                &[(w[0], 1.0), (w[1], -1.0)],
                f64::NEG_INFINITY,
                0.0,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 4];
        let rows = RowView::new(&lp);
        let tol = Tolerances {
            feas: 1e-6,
            int: 1e-6,
        };
        for stopped in [false, true] {
            let mut prop = Propagator::new(&lp, &rows);
            prop.keep_undo();
            prop.load(&[]);
            let clean = prop.budget_stops();
            let start = prop.undo_mark();
            prop.seed_all_rows();
            // One row's two nonzeros: x1 is raised, x2 and x3 wait in the queue.
            prop.propagate(&lp, tol, 2).unwrap();
            assert_eq!(prop.budget_stops(), clean + 1);
            assert_eq!(prop.lower(), &[1.0, 1.0, 0.0, 0.0]);
            let clean = if stopped { clean } else { prop.budget_stops() };
            let want: &[f64] = if stopped {
                &[1.0; 4]
            } else {
                &[1.0, 0.0, 0.0, 0.0]
            };
            for undo_no in 0..2 {
                assert!(undo(&mut prop, &lp, start, 0, tol, 2, clean));
                assert_eq!(prop.lower(), want, "stopped {stopped}, undo {undo_no}");
            }
        }
    }

    /// Running exact activities change nothing a walk derives: on random small integer models of
    /// packing, covering and knapsack rows, with general integers and a few continuous columns
    /// (whose rows are never kept exactly), both walks stop the same way after the same decisions,
    /// with and without backtracking, and offer the same point.
    #[test]
    fn exact_activities_change_nothing_a_walk_derives() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |k: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % k
        };
        let (mut walked, mut found) = (0, 0);
        for case in 0..300 {
            let n = 4 + next(12) as usize;
            let mut b = ModelBuilder::new();
            let mut types = Vec::with_capacity(n);
            let vars: Vec<_> = (0..n)
                .map(|j| {
                    let (hi, ty) = match next(10) {
                        0 => (4.0 + next(3) as f64, VarType::Continuous),
                        1 | 2 => (2.0 + next(4) as f64, VarType::Integer),
                        _ => (1.0, VarType::Binary),
                    };
                    types.push(ty);
                    b.add_var(format!("x{j}"), next(5) as f64 - 2.0, 0.0, hi)
                })
                .collect();
            for r in 0..2 + next(6) {
                let len = 2 + next(4) as usize;
                let mut terms = Vec::with_capacity(len);
                for _ in 0..len {
                    let v = vars[next(n as u64) as usize];
                    if terms.iter().any(|&(w, _)| w == v) {
                        continue;
                    }
                    let a = match next(4) {
                        0 => -1.0,
                        1 => 2.0 + next(3) as f64,
                        _ => 1.0,
                    };
                    terms.push((v, a));
                }
                let rhs = next(4) as f64;
                match next(3) {
                    0 => b.add_constraint(format!("r{r}"), &terms, f64::NEG_INFINITY, rhs),
                    1 => b.add_constraint(format!("r{r}"), &terms, rhs - 1.0, f64::INFINITY),
                    _ => b.add_constraint(format!("r{r}"), &terms, rhs, rhs + next(2) as f64),
                };
            }
            let mut lp = b.build().unwrap();
            lp.col_type = types;
            let opts = crate::mip::Options::default().lp;
            let s = lp_solve(&lp, &opts);
            if s.status != LpStatus::Optimal {
                continue;
            }
            for backtrack in [false, true] {
                let params = FixPropParams {
                    backtrack,
                    ..FixPropParams::default()
                };
                let run = |exact| {
                    fix_and_propagate_with(
                        &lp,
                        &lp,
                        &opts,
                        &s.var_status,
                        &s.x,
                        1e-6,
                        1e-6,
                        None,
                        params,
                        exact,
                    )
                };
                let (a, b) = (run(true), run(false));
                let summary = |o: &FixPropOutcome| {
                    (
                        o.stops,
                        o.walks,
                        o.decisions,
                        o.flips,
                        o.backtracks,
                        o.lp_solves,
                    )
                };
                assert_eq!(
                    summary(&a),
                    summary(&b),
                    "case {case}, backtrack {backtrack}"
                );
                let point = |o: &FixPropOutcome| o.incumbent.as_ref().map(|i| i.x.clone());
                assert_eq!(point(&a), point(&b), "case {case}, backtrack {backtrack}");
                walked += 1;
                found += usize::from(a.incumbent.is_some());
            }
        }
        assert!(walked > 200, "only {walked} walks ran");
        assert!(found > 50, "only {found} walks found a point");
    }
}
