//! The root separation loop: after the root LP is optimal and before the tree starts, repeat
//! *separate → select → append → re-solve warm* until a round adds nothing, the bound stops
//! moving, or the round cap binds; then freeze what is left into the pool the tree solves
//! against (ADR 0056 (the node LP view is (original model + global cut pool by reference))).
//!
//! **Separation.** Each round offers the manager up to three families at the current root point:
//! single-row c-MIR cuts from the **original** rows ([`separate_cmir`]); with
//! [`RootCutParams::aggregation`], c-MIR cuts from aggregations of the original rows with
//! variable-bound substitution ([`separate_aggregated`]); and GMI cuts from the current
//! relaxation's optimal tableau ([`separate_gmi`]) — whose rows include earlier rounds' cuts, so a
//! GMI cut's rank can grow round by round; validity does not depend on rank, since every
//! derivation is exact. Beside them, behind their own parameters: indicator hull cuts
//! ([`separate_indicator`]); clique cuts over the model's clique table ([`separate_clique`]),
//! which hold for every integer point whatever the point they were separated at; and zero-half
//! cuts from combinations of the current relaxation's rows ([`separate_zero_half`]), the kept
//! cuts among them, so a zero-half cut can combine earlier rounds' clique cuts.
//!
//! **Selection, twice.** The three separators that derive exactly (c-MIR, aggregation, GMI) run
//! the manager's rules on their `f64` screen first and derive only the survivors, at most the
//! round's cap each ([`manager`](super::manager)); the manager then selects the round's cuts from
//! every family's candidates and the inactive cuts the point violates.
//!
//! **Warm re-solve.** A round's cuts enter as new rows with their logicals basic. The previous
//! optimal basis plus those logicals is a basis of the extended model: the new rows' duals are
//! zero, so every reduced cost is unchanged and the basis stays **dual feasible**; only the new
//! rows are primal infeasible (the cuts are violated). That is exactly the start the dual simplex
//! wants, so each round is one [`reoptimize`] with no bound changes.
//!
//! **What never happens here.** A round whose re-solve does not end `Optimal` (a budget stop, a
//! numerical failure, even a claimed infeasibility) is dropped whole and the loop ends on the
//! previous relaxation — the loop never claims anything about the MIP; the tree does. Every cut
//! is valid for every integer-feasible point by construction (the exact derivation in [`mir`]),
//! and incumbents are still verified against the original model alone.
//!
//! **Budgets.** The caller's `deadline` bounds the loop's wall time (the driver derives it from
//! the root LP's own solve time, see the driver's effort budget). Within a round, GMI derivation
//! stops early enough to leave the round's re-solve its expected time — the previous re-solve's,
//! or the root LP's for the first — and a round is not started when the previous round's
//! separation alone would overrun what is left. The pool's nonzeros may be capped at a share of
//! the model's ([`POOL_NNZ_SHARE`], uncapped by default): a candidate that would exceed what is
//! left of that budget is passed over for a smaller one, and the loop stops once the budget is
//! spent. Every node LP
//! carries the pool, and the per-node warm start rebuilds and refactorizes it, so the pool's
//! size is a per-node cost.
//!
//! **Slack cuts retire every round.** After each round's re-solve, cuts whose logical is basic —
//! slack at the root point — leave the relaxation for an inactive list: removing a row whose
//! logical is basic keeps the remaining basis primal and dual feasible, so the bound does not
//! move. The pool budget counts only the active cuts, and each round offers the inactive cuts
//! that the new point violates to the manager beside the fresh ones. The last round's retirement
//! is the freeze: the pool is the cuts binding at the final root. A retired cut can become
//! binding deeper in the tree; without in-tree separation it is not re-added (provisional
//! policy).
//!
//! **The freeze can keep only the cuts that carry the bound** ([`Freeze::Dual`]). A cut can bind
//! at the final root with a row dual of zero: the root LP is degenerate there, and the cut holds
//! none of the bound. Such a cut costs every node LP its row and gives the root bound nothing.
//! Under [`Freeze::Dual`] it leaves the relaxation when the loop ends. The root point and duals
//! stay optimal without it, so the bound does not move.
//!
//! [`mir`]: super::mir

use super::gmi::Derivation;
use super::{
    AggregationRules, Aggregator, Cut, CutPool, ManagerParams, MirParams, RowView, select_indices,
    separate_aggregated, separate_clique, separate_cmir, separate_gmi, separate_indicator,
    separate_zero_half, with_cuts,
};
use crate::lp::solution::BasisStatus;
use crate::lp::{
    Lp, Options as LpOptions, Sense, Solution as LpSolution, Status as LpStatus, WarmStart,
    reoptimize,
};
use crate::mip::clique::CliqueTable;
use crate::mip::indicator::Sides;
use std::time::{Duration, Instant};

/// Round cap: a safety bound. The loop's stop rules were fitted together on a synthetic corpus (ADR
/// 0144, the root cut loop ends on its tail-off), and the fit ends the loop on [`TAILOFF`]; the
/// round, pool and wall budgets are set loose enough that they do not end it first.
// Round cap: a safety bound. The loop's stop rules were fitted together on a synthetic forge
// corpus (the 2026-09-30 root cut stop-rule fit; ADR 0144, the root cut loop ends on its
// tail-off), and the fit ends the loop on [`TAILOFF`]; the round, pool and wall budgets are set
// loose enough that they do not end it first.
const MAX_ROUNDS: u32 = 100;

/// Tail-off: stop once a round raises the root bound by less than this, relative to
/// `max(1, |bound|)`. Fitted (ADR 0144, the root cut loop ends on its tail-off): the rule that ends
/// the loop.
const TAILOFF: f64 = 1e-3;

/// The pool may carry at most this many nonzeros per nonzero of the model; `f64::INFINITY` lifts
/// the budget, as the fit does (ADR 0144, the root cut loop ends on its tail-off). The pool is a
/// per-node cost all the same: every node rebuilds and factorizes the matrix with its rows.
pub const POOL_NNZ_SHARE: f64 = f64::INFINITY;

/// The root cut loop's stop rules as the search applies them: the loop's own round cap, tail-off
/// and pool budget ([`RootCutParams`]), and the wall budget the driver derives from the root LP's
/// solve time. The defaults were fitted together (ADR 0144, the root cut loop ends on its
/// tail-off): the tail-off ends the loop, and the budgets are safety bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootCutStops {
    /// Stop after this many rounds that added cuts.
    pub max_rounds: u32,
    /// Stop once a round raises the root bound by less than this, relative to `max(1, |bound|)`.
    pub tailoff: f64,
    /// While the search holds an incumbent, stop once a round closes less than this share of the
    /// gap between the bound and the incumbent, in place of [`tailoff`](Self::tailoff); `0`
    /// keeps the tail-off throughout.
    pub gap_share: f64,
    /// The pool's nonzero budget as a share of the model's nonzeros; `f64::INFINITY` lifts it.
    pub pool_nnz_share: f64,
    /// The loop's wall budget in root-LP solve times.
    pub effort_lps: f64,
    /// The least wall budget, seconds.
    pub effort_floor_secs: f64,
    /// The most of the time limit the loop may spend.
    pub time_share: f64,
}

impl Default for RootCutStops {
    fn default() -> Self {
        RootCutStops {
            max_rounds: MAX_ROUNDS,
            tailoff: TAILOFF,
            gap_share: 0.0,
            pool_nnz_share: POOL_NNZ_SHARE,
            effort_lps: EFFORT_LPS,
            effort_floor_secs: EFFORT_FLOOR_SECS,
            time_share: TIME_SHARE,
        }
    }
}

/// The loop's wall budget in root-LP solve times: a safety bound (ADR 0144, the root cut loop ends
/// on its tail-off), ten root solves per round the loop may run.
const EFFORT_LPS: f64 = 1000.0;

/// The loop's least wall budget, seconds: a safety bound (ADR 0144, the root cut loop ends on its
/// tail-off).
const EFFORT_FLOOR_SECS: f64 = 10.0;

/// The most of the time limit the loop may spend: the whole of it (ADR 0144, the root cut loop
/// ends on its tail-off). The tail-off and the round cap end the loop first.
const TIME_SHARE: f64 = 1.0;

/// Why the loop ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopStop {
    /// A round accepted no cut.
    NoCut,
    /// A round raised the bound by less than the tail-off.
    Tailoff,
    /// The round cap bound.
    Rounds,
    /// The deadline passed, or the next round would not fit before it.
    Time,
    /// The pool's nonzero budget is spent.
    PoolFull,
    /// A round's re-solve did not end optimal; the round was dropped.
    Resolve,
}

impl LoopStop {
    /// The lowercase token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            LoopStop::NoCut => "nocut",
            LoopStop::Tailoff => "tailoff",
            LoopStop::Rounds => "rounds",
            LoopStop::Time => "time",
            LoopStop::PoolFull => "poolfull",
            LoopStop::Resolve => "resolve",
        }
    }
}

/// Which of the cuts binding at the final root the freeze keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Freeze {
    /// Every cut binding at the final root.
    Binding,
    /// The binding cuts whose row dual at the final root is not zero within the LP's optimality
    /// tolerance: those that carry the root bound. The default.
    #[default]
    Dual,
}

impl Freeze {
    /// The lowercase token the command line takes and `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Freeze::Binding => "binding",
            Freeze::Dual => "dual",
        }
    }
}

/// Which separator derived a cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Single-row c-MIR over an original row.
    Cmir,
    /// c-MIR over an aggregation of original rows.
    Aggregated,
    /// Gomory mixed-integer, from the optimal tableau.
    Gmi,
    /// A hull member of an indicator side ([`separate_indicator`]).
    Indicator,
    /// A clique of the clique table, or one the greedy grew over it ([`separate_clique`]).
    Clique,
    /// A zero-half cut from a combination of the relaxation's rows ([`separate_zero_half`]).
    ZeroHalf,
    /// A row a plugin's separator wrote, by the separator's place in the run's list.
    Plugin(u16),
}

/// Reads the search's incumbent key (`+inf` while there is none) for the loop's gap-share stop.
#[derive(Clone, Copy)]
pub struct IncumbentKey<'a>(pub &'a (dyn Fn() -> f64 + Sync));

impl std::fmt::Debug for IncumbentKey<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IncumbentKey({})", (self.0)())
    }
}

/// Parameters of the root loop. The defaults are provisional values, not fitted ones.
#[derive(Debug, Clone, Copy)]
pub struct RootCutParams<'a> {
    /// Stop after this many rounds that added cuts.
    pub max_rounds: u32,
    /// Stop once a round's relative root-bound improvement falls below this.
    pub tailoff: f64,
    /// While [`incumbent`](Self::incumbent) gives a finite key, stop once a round closes less
    /// than this share of the gap between the bound and it, in place of
    /// [`tailoff`](Self::tailoff); `0` keeps the tail-off throughout.
    pub gap_share: f64,
    /// The search's incumbent in minimization key space (`+inf` while there is none), read after
    /// every round.
    pub incumbent: Option<IncumbentKey<'a>>,
    /// Generation-side rejection rules of the MIR core.
    pub mir: MirParams,
    /// Per-round selection (efficacy floor, parallelism, cap).
    pub manager: ManagerParams,
    /// Separate single-row c-MIR cuts from the original rows.
    pub cmir: bool,
    /// Separate c-MIR cuts from aggregations of the original rows, with variable-bound
    /// substitution ([`separate_aggregated`]).
    pub aggregation: bool,
    /// How the aggregation complements and eliminates continuous columns
    /// ([`AggregationRules`]).
    pub aggregation_rules: AggregationRules,
    /// Separate GMI cuts from the optimal tableau.
    pub gmi: bool,
    /// With [`gmi`](Self::gmi), separate GMI cuts in the loop's first this many rounds only;
    /// `u32::MAX` separates them in every round.
    pub gmi_rounds: u32,
    /// The arithmetic GMI cuts are derived in; both give the same cuts.
    pub derivation: Derivation,
    /// The pool's nonzero budget as a share of the model's nonzeros ([`POOL_NNZ_SHARE`]);
    /// `f64::INFINITY` lifts it.
    pub pool_nnz_share: f64,
    /// Separate hull cuts for these indicator sides, over the model's bounds
    /// ([`separate_indicator`]); `None` separates none.
    pub indicators: Option<&'a Sides>,
    /// Separate clique cuts over this clique table of the model ([`separate_clique`]); `None`
    /// separates none.
    pub cliques: Option<&'a CliqueTable>,
    /// Separate zero-half cuts from combinations of the current relaxation's rows
    /// ([`separate_zero_half`]).
    pub zero_half: bool,
    /// Which binding cuts the freeze keeps ([`Freeze`]).
    pub freeze: Freeze,
}

impl Default for RootCutParams<'_> {
    fn default() -> Self {
        RootCutParams {
            max_rounds: MAX_ROUNDS,
            tailoff: TAILOFF,
            gap_share: 0.0,
            incumbent: None,
            mir: MirParams::default(),
            manager: ManagerParams::default(),
            cmir: true,
            aggregation: false,
            aggregation_rules: AggregationRules::Signed,
            gmi: true,
            gmi_rounds: u32::MAX,
            derivation: Derivation::Dyadic,
            pool_nnz_share: POOL_NNZ_SHARE,
            indicators: None,
            cliques: None,
            zero_half: false,
            freeze: Freeze::Binding,
        }
    }
}

/// What the root loop did.
#[derive(Debug)]
pub struct RootCutRun {
    /// The relaxation the tree solves — the original model with the pool's rows appended — and
    /// its optimal root solution (a basis `n + m + k` long). `None` when no cut survived to the
    /// freeze: the tree then solves the original model from the original root solution.
    pub relaxation: Option<(Lp, LpSolution)>,
    /// The frozen pool; its cuts are the appended rows, in order.
    pub pool: CutPool,
    /// How many of the pool's cuts are GMI cuts (the rest are c-MIR).
    pub pool_gmi: u64,
    /// How many of the pool's cuts are aggregated c-MIR cuts.
    pub pool_aggregated: u64,
    /// How many of the pool's cuts are indicator hull cuts.
    pub pool_indicator: u64,
    /// How many of the pool's cuts are clique cuts.
    pub pool_clique: u64,
    /// How many of the pool's cuts are zero-half cuts.
    pub pool_zero_half: u64,
    /// The family of each of the pool's cuts, in pool order.
    pub pool_families: Vec<Family>,
    /// Rounds whose cuts were kept (a round whose re-solve failed is not counted).
    pub rounds: u32,
    /// Cuts accepted over all kept rounds, before the freeze dropped the non-binding ones.
    pub separated: u64,
    /// Binding cuts the freeze retired because their row dual was zero ([`Freeze::Dual`]).
    pub retired_dual_free: u64,
    /// LP work of the re-solves (kept and dropped rounds alike).
    pub lp_iters: u64,
    pub lp_dse_recomputes: u64,
    pub lp_dse_batched_recomputes: u64,
    /// The root LP objective before any cut (model sense).
    pub bound_before: f64,
    /// The root LP objective of the relaxation the tree solves (model sense).
    pub bound_after: f64,
    /// Wall seconds spent in the loop.
    pub secs: f64,
    /// Why the loop ended.
    pub stop: LoopStop,
}

impl RootCutRun {
    fn add_lp(&mut self, sol: &LpSolution) {
        self.lp_iters += sol.iters;
        self.lp_dse_recomputes += sol.dse_recomputes;
        self.lp_dse_batched_recomputes += sol.dse_batched_recomputes;
    }
}

/// Retire the cuts whose logical is basic at `sol` — slack at the root point — from the
/// relaxation into `inactive`, and re-solve the smaller relaxation from `sol`'s basis without
/// them. Removing a row whose logical is basic keeps the remaining basis primal and dual feasible,
/// so the objective does not move and the re-solve takes no pivots. Returns the relaxation and its
/// optimal solution; when no cut is slack, or the re-solve does not end optimal, the inputs come
/// back unchanged. The re-solve runs outside the loop's deadline: it is one factorization, and
/// the freeze relies on it.
#[allow(clippy::too_many_arguments)]
fn retire_slack_cuts(
    lp: &Lp,
    relax: Lp,
    sol: LpSolution,
    cuts: &mut Vec<Cut>,
    family: &mut Vec<Family>,
    inactive: &mut Vec<(Cut, Family)>,
    lp_opts: &LpOptions,
    warm: &mut Vec<BasisStatus>,
    run: &mut RootCutRun,
) -> (Lp, LpSolution) {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let binding: Vec<bool> = (0..cuts.len())
        .map(|r| sol.var_status[n + m + r] != BasisStatus::Basic)
        .collect();
    if binding.iter().all(|&b| b) {
        return (relax, sol);
    }
    let kept: Vec<Cut> = cuts
        .iter()
        .zip(&binding)
        .filter(|(_, b)| **b)
        .map(|(c, _)| c.clone())
        .collect();
    warm.clear();
    warm.extend_from_slice(&sol.var_status[..n + m]);
    warm.extend(
        sol.var_status[n + m..]
            .iter()
            .zip(&binding)
            .filter(|(_, b)| **b)
            .map(|(s, _)| *s),
    );
    let smaller = with_cuts(lp, &kept);
    let resolved = reoptimize(
        &smaller,
        &WarmStart {
            basis: warm,
            bound_changes: &[],
        },
        lp_opts,
    );
    run.add_lp(&resolved);
    if resolved.status != LpStatus::Optimal {
        return (relax, sol); // keep the unreduced relaxation rather than fail
    }
    let mut kept_family = Vec::with_capacity(kept.len());
    for ((cut, f), b) in cuts.drain(..).zip(family.drain(..)).zip(&binding) {
        if *b {
            kept_family.push(f);
        } else {
            inactive.push((cut, f));
        }
    }
    *cuts = kept;
    *family = kept_family;
    (smaller, resolved)
}

/// The freeze under [`Freeze::Dual`]: retire every cut whose row dual at `sol` is zero within the
/// LP's optimality tolerance. Such a cut binds at the root point but carries none of the bound:
/// `sol`'s point satisfies the other rows, and its duals, zero on the rows removed, stay dual
/// feasible, so the same pair is optimal without them and the bound does not move.
///
/// When no cut carries a dual, every cut is retired and `None` comes back: the tree solves the
/// model from the root LP's own solution. Otherwise the smaller relaxation is re-solved from the
/// root LP's basis with the kept cuts' logicals basic, the start every round takes, within what is
/// left of `deadline`. It replaces the relaxation only if it ends optimal at the same bound within
/// the tolerance, and the cuts it leaves slack retire as a round's do. In every other case the
/// inputs come back unchanged.
#[allow(clippy::too_many_arguments)]
fn retire_dual_free_cuts(
    lp: &Lp,
    root: &LpSolution,
    relax: Lp,
    sol: LpSolution,
    cuts: &mut Vec<Cut>,
    family: &mut Vec<Family>,
    lp_opts: &LpOptions,
    deadline: Option<Instant>,
    warm: &mut Vec<BasisStatus>,
    run: &mut RootCutRun,
) -> Option<(Lp, LpSolution)> {
    let m = lp.num_rows();
    let tol = lp_opts.optimality_tol;
    if sol.row_duals.len() != m + cuts.len() {
        return Some((relax, sol));
    }
    let carrying: Vec<bool> = sol.row_duals[m..].iter().map(|y| y.abs() > tol).collect();
    let retired = carrying.iter().filter(|&&c| !c).count();
    if retired == 0 {
        return Some((relax, sol));
    }
    let keep = |cuts: &mut Vec<Cut>, family: &mut Vec<Family>| {
        let mut k = 0;
        cuts.retain(|_| {
            k += 1;
            carrying[k - 1]
        });
        let mut k = 0;
        family.retain(|_| {
            k += 1;
            carrying[k - 1]
        });
    };
    if retired == carrying.len() {
        keep(cuts, family);
        run.retired_dual_free = retired as u64;
        return None;
    }
    let kept: Vec<Cut> = cuts
        .iter()
        .zip(&carrying)
        .filter(|(_, c)| **c)
        .map(|(cut, _)| cut.clone())
        .collect();
    warm.clear();
    warm.extend_from_slice(&root.var_status);
    warm.extend(std::iter::repeat_n(BasisStatus::Basic, kept.len()));
    let smaller = with_cuts(lp, &kept);
    let mut o = lp_opts.clone();
    o.time_limit = left(deadline).or(lp_opts.time_limit);
    let resolved = reoptimize(
        &smaller,
        &WarmStart {
            basis: warm,
            bound_changes: &[],
        },
        &o,
    );
    run.add_lp(&resolved);
    let same_bound =
        (resolved.objective - sol.objective).abs() <= tol * sol.objective.abs().max(1.0);
    if resolved.status != LpStatus::Optimal || !same_bound {
        return Some((relax, sol));
    }
    keep(cuts, family);
    run.retired_dual_free = retired as u64;
    let mut inactive = Vec::new();
    let (relax, sol) = retire_slack_cuts(
        lp,
        smaller,
        resolved,
        cuts,
        family,
        &mut inactive,
        lp_opts,
        warm,
        run,
    );
    Some((relax, sol))
}

/// Seconds left before `deadline`; `None` = no deadline, `Some(0.0)` = expired.
fn left(deadline: Option<Instant>) -> Option<f64> {
    deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64())
}

/// One round of the root loop as a separator reads it: the model, the current relaxation and its
/// optimal point and basis, the rows, the parameters and the deadline.
pub(crate) struct Round<'a> {
    /// The model the loop started from.
    pub(crate) lp: &'a Lp,
    /// The current relaxation: `lp` with the kept cuts appended, or `lp` before the first.
    pub(crate) model: &'a Lp,
    /// `lp`'s rows (single-row c-MIR reuses their scratch).
    pub(crate) rows: &'a mut RowView,
    /// The current relaxation's rows, once a round kept cuts.
    pub(crate) relax_rows: Option<&'a RowView>,
    /// The relaxation's optimal point and basis.
    pub(crate) x: &'a [f64],
    pub(crate) basis: &'a [BasisStatus],
    pub(crate) params: &'a RootCutParams<'a>,
    /// When separation must stop to leave the round's re-solve its time.
    pub(crate) deadline: Option<Instant>,
    /// The round's place in the loop, from 0.
    pub(crate) index: u32,
    /// The current relaxation's LP objective at `x`: the root's bound as the loop has raised it.
    pub(crate) objective: f64,
}

impl Round<'_> {
    /// Separate the family `family` of einheit's own at the round's point, adding its candidates
    /// to `out`. A family without its input (indicators, a clique table) adds nothing.
    pub(crate) fn separate(&mut self, family: Family, out: &mut Vec<Cut>) {
        let p = self.params;
        let (min_efficacy, max_per_round) = (p.manager.min_efficacy, p.manager.max_per_round);
        match family {
            // The three exact derivations run the manager's selection on their screened
            // estimates first, and derive only its survivors.
            Family::Cmir => out.extend(separate_cmir(
                self.rows, self.lp, self.x, &p.mir, &p.manager,
            )),
            Family::Aggregated => {
                // Aggregation combines the current relaxation's rows, the loop's kept cuts among
                // them, as GMI's tableau does: a kept cut is a valid row like any other, and a
                // combination through it reaches cuts no combination of the model's rows gives.
                let relax_rows = self.relax_rows.unwrap_or(self.rows);
                let agg = Aggregator::new(self.model, relax_rows);
                out.extend(separate_aggregated(
                    self.model,
                    relax_rows,
                    &agg,
                    self.x,
                    &p.mir,
                    p.aggregation_rules,
                    &p.manager,
                    self.deadline,
                ));
            }
            Family::Gmi if self.index < p.gmi_rounds => out.extend(separate_gmi(
                self.model,
                self.relax_rows.unwrap_or(self.rows),
                self.x,
                self.basis,
                &p.mir,
                &p.manager,
                self.deadline,
                p.derivation,
            )),
            Family::Indicator => {
                if let Some(sides) = p.indicators {
                    // The bounds are the model's (root-propagated), so the cuts are globally
                    // valid.
                    out.extend(separate_indicator(
                        sides,
                        &self.lp.col_lower,
                        &self.lp.col_upper,
                        self.x,
                        min_efficacy,
                    ));
                }
            }
            Family::Clique => {
                if let Some(table) = p.cliques {
                    out.extend(separate_clique(
                        table,
                        self.x,
                        min_efficacy,
                        max_per_round,
                        self.deadline,
                    ));
                }
            }
            // Over the current relaxation's rows, as aggregation: a kept cut with integer
            // coefficients, a clique cut above all, is a row a combination may use.
            Family::ZeroHalf => out.extend(separate_zero_half(
                self.model,
                self.relax_rows.unwrap_or(self.rows),
                self.x,
                min_efficacy,
                max_per_round,
                self.deadline,
            )),
            // Past its rounds, GMI separates nothing.
            Family::Gmi | Family::Plugin(_) => {}
        }
    }
}

/// Who separates each round: the loop hands it the round and takes back the candidates with the
/// family of each.
pub(crate) trait Separation {
    /// Separate `round`, adding candidates to `out` and the family of each to `families`.
    fn separate(&mut self, round: &mut Round<'_>, out: &mut Vec<Cut>, families: &mut Vec<Family>);
}

/// The families `params` turns on, separated in place, in the loop's order.
struct Inline;

impl Separation for Inline {
    fn separate(&mut self, round: &mut Round<'_>, out: &mut Vec<Cut>, families: &mut Vec<Family>) {
        for family in round.params.families() {
            round.separate(family, out);
            families.resize(out.len(), family);
        }
    }
}

impl RootCutParams<'_> {
    /// The families these parameters turn on, in the order a round separates them.
    pub(crate) fn families(&self) -> impl Iterator<Item = Family> + use<> {
        [
            (self.cmir, Family::Cmir),
            (self.aggregation, Family::Aggregated),
            (self.gmi, Family::Gmi),
            (self.indicators.is_some(), Family::Indicator),
            (self.cliques.is_some(), Family::Clique),
            (self.zero_half, Family::ZeroHalf),
        ]
        .into_iter()
        .filter_map(|(on, family)| on.then_some(family))
    }
}

/// Run the root separation loop on `lp` from its optimal root solution `root` (`var_status`
/// `n + m` long). `lp_opts` are the node-LP options (dual driver, presolve off); `deadline`
/// bounds the loop's wall time; `root_lp_secs` is the root LP's solve time, the first round's
/// estimate of a re-solve (0 when unknown). See the module docs for the loop and its stopping
/// rules.
#[must_use]
pub fn root_cut_loop(
    lp: &Lp,
    root: &LpSolution,
    lp_opts: &LpOptions,
    params: &RootCutParams,
    deadline: Option<Instant>,
    root_lp_secs: f64,
) -> RootCutRun {
    root_cut_loop_with(
        lp,
        root,
        lp_opts,
        params,
        deadline,
        root_lp_secs,
        &mut Inline,
    )
}

/// [`root_cut_loop`] with each round separated by `separation`: the search's list of separators,
/// called through the plugin registry.
pub(crate) fn root_cut_loop_with(
    lp: &Lp,
    root: &LpSolution,
    lp_opts: &LpOptions,
    params: &RootCutParams,
    deadline: Option<Instant>,
    root_lp_secs: f64,
    separation: &mut dyn Separation,
) -> RootCutRun {
    let started = Instant::now();
    let (n, m) = (lp.num_cols(), lp.num_rows());
    debug_assert_eq!(root.status, LpStatus::Optimal);
    debug_assert_eq!(root.var_status.len(), n + m);
    let dir = match lp.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    let mut run = RootCutRun {
        relaxation: None,
        pool: CutPool::new(),
        pool_gmi: 0,
        pool_aggregated: 0,
        pool_indicator: 0,
        pool_clique: 0,
        pool_zero_half: 0,
        pool_families: Vec::new(),
        rounds: 0,
        separated: 0,
        retired_dual_free: 0,
        lp_iters: 0,
        lp_dse_recomputes: 0,
        lp_dse_batched_recomputes: 0,
        bound_before: root.objective,
        bound_after: root.objective,
        secs: 0.0,
        stop: LoopStop::Rounds,
    };
    let mut rows = RowView::new(lp);
    let mut cuts: Vec<Cut> = Vec::new();
    // Per pooled cut: the separator that derived it.
    let mut family: Vec<Family> = Vec::new();
    let mut cur: Option<(Lp, LpSolution)> = None;
    // The current relaxation's rows, for GMI's aggregation (the original rows until a round
    // keeps cuts).
    let mut cur_rows: Option<RowView> = None;
    // Cuts retired from the relaxation as slack, with their family; each round offers the
    // violated ones to the manager again.
    let mut inactive: Vec<(Cut, Family)> = Vec::new();
    let mut key = dir * root.objective;
    let mut warm: Vec<BasisStatus> = Vec::with_capacity(n + m);
    // The pool's nonzero budget, and what the kept cuts use of it.
    let nnz_budget = params.pool_nnz_share * lp.nnz() as f64;
    let mut pool_nnz = 0usize;
    // The time the next re-solve is expected to take, and the last round's separation time.
    let mut reserve = Duration::from_secs_f64(root_lp_secs.max(0.0));
    let mut last_separation = Duration::ZERO;

    for index in 0..params.max_rounds {
        if left(deadline) == Some(0.0) {
            run.stop = LoopStop::Time;
            break;
        }
        if deadline.is_some_and(|d| Instant::now() + last_separation + reserve > d) {
            run.stop = LoopStop::Time;
            break;
        }
        if pool_nnz as f64 >= nnz_budget {
            run.stop = LoopStop::PoolFull;
            break;
        }
        let separation_start = Instant::now();
        let separation_deadline = deadline.map(|d| {
            d.checked_sub(reserve)
                .unwrap_or(separation_start)
                .max(separation_start)
        });
        let (model, x, basis, objective) = match &cur {
            Some((r, s)) => (r, &s.x, &s.var_status, s.objective),
            None => (lp, &root.x, &root.var_status, root.objective),
        };
        let mut candidates = Vec::new();
        let mut families = Vec::new();
        let mut round = Round {
            lp,
            model,
            rows: &mut rows,
            relax_rows: cur_rows.as_ref(),
            x,
            basis,
            params,
            deadline: separation_deadline,
            index,
            objective,
        };
        separation.separate(&mut round, &mut candidates, &mut families);
        debug_assert_eq!(families.len(), candidates.len());
        let n_fresh = candidates.len();
        candidates.extend(inactive.iter().map(|(c, _)| c.clone()));
        // Efficacy order, then the nonzero budget: a cut that would overrun it is passed over
        // for a smaller one.
        let mut accepted = select_indices(&candidates, lp, x, &params.manager);
        let selected = !accepted.is_empty();
        let mut round_nnz = 0usize;
        accepted.retain(|&i| {
            let nnz = candidates[i].cols.len();
            let fits = (pool_nnz + round_nnz + nnz) as f64 <= nnz_budget;
            if fits {
                round_nnz += nnz;
            }
            fits
        });
        last_separation = separation_start.elapsed();
        if accepted.is_empty() {
            run.stop = if selected {
                LoopStop::PoolFull
            } else {
                LoopStop::NoCut
            };
            break;
        }
        warm.clear();
        warm.extend_from_slice(basis);
        warm.extend(std::iter::repeat_n(BasisStatus::Basic, accepted.len()));
        let kept = cuts.len();
        let added = accepted.len();
        let mut revived: Vec<usize> = Vec::new();
        for &i in &accepted {
            cuts.push(candidates[i].clone());
            if i < n_fresh {
                family.push(families[i]);
            } else {
                family.push(inactive[i - n_fresh].1);
                revived.push(i - n_fresh);
            }
        }
        let relax = with_cuts(lp, &cuts);
        let mut o = lp_opts.clone();
        o.time_limit = left(deadline).or(lp_opts.time_limit);
        let resolve_start = Instant::now();
        let sol = reoptimize(
            &relax,
            &WarmStart {
                basis: &warm,
                bound_changes: &[],
            },
            &o,
        );
        reserve = resolve_start.elapsed();
        run.add_lp(&sol);
        if sol.status != LpStatus::Optimal {
            cuts.truncate(kept); // the round is dropped whole
            family.truncate(kept);
            run.stop = LoopStop::Resolve;
            break;
        }
        revived.sort_unstable();
        for k in revived.into_iter().rev() {
            inactive.swap_remove(k);
        }
        run.rounds += 1;
        run.separated += added as u64;
        let new_key = dir * sol.objective;
        let gain = (new_key - key) / key.abs().max(1.0);
        // The share of the gap to the incumbent the round closed, when there is one.
        let closed = (params.gap_share > 0.0)
            .then(|| params.incumbent.map_or(f64::INFINITY, |f| (f.0)()))
            .filter(|inc| inc.is_finite())
            .map(|inc| {
                let open = inc - key;
                if open > 0.0 {
                    (new_key - key) / open
                } else {
                    1.0
                }
            });
        key = new_key;
        let (relax, sol) = retire_slack_cuts(
            lp,
            relax,
            sol,
            &mut cuts,
            &mut family,
            &mut inactive,
            lp_opts,
            &mut warm,
            &mut run,
        );
        pool_nnz = cuts.iter().map(|c| c.cols.len()).sum();
        cur_rows = Some(RowView::new(&relax));
        cur = Some((relax, sol));
        let tailed_off = match closed {
            Some(share) => share < params.gap_share,
            None => gain < params.tailoff,
        };
        if tailed_off {
            run.stop = LoopStop::Tailoff;
            break;
        }
    }

    // The freeze: the last round already retired its slack cuts; the pool is what stays active.
    if params.freeze == Freeze::Dual
        && let Some((relax, sol)) = cur.take()
    {
        cur = retire_dual_free_cuts(
            lp,
            root,
            relax,
            sol,
            &mut cuts,
            &mut family,
            lp_opts,
            deadline,
            &mut warm,
            &mut run,
        );
    }
    if cuts.is_empty() {
        cur = None; // no cut binds at the final root: the original model's optimum is optimal
    }

    if let Some((_, sol)) = &cur {
        run.bound_after = sol.objective;
    }
    run.pool_gmi = family.iter().filter(|&&f| f == Family::Gmi).count() as u64;
    run.pool_aggregated = family.iter().filter(|&&f| f == Family::Aggregated).count() as u64;
    run.pool_indicator = family.iter().filter(|&&f| f == Family::Indicator).count() as u64;
    run.pool_clique = family.iter().filter(|&&f| f == Family::Clique).count() as u64;
    run.pool_zero_half = family.iter().filter(|&&f| f == Family::ZeroHalf).count() as u64;
    run.pool_families = family;
    for c in cuts {
        run.pool.push(c);
    }
    run.pool.freeze();
    run.relaxation = cur;
    run.secs = started.elapsed().as_secs_f64();
    run
}
