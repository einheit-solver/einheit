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
//! **Stops.** A round is **stalled** when it raised the bound by less than the tail-off
//! ([`RootCutParams::tailoff`], relative to `max(1, |bound|)`; while an incumbent is known and a
//! gap share is set, when it closed less than that share of the gap to it) and, under
//! [`RootCutParams::stall_fracs`], when its point kept at least `0.9 − 0.1·streak` of the previous
//! point's fractional integer columns ([`round_stalled`]). The loop ends once
//! [`RootCutParams::stall_rounds`] rounds in a row are stalled; at the default of one, on the
//! first. A dual-degenerate root can take several rounds that move the point and not the bound
//! before a round moves both, which one stalled round cannot see; the fractionality clause and the
//! streak are what let a loop run through them. A loop whose caller runs the closed-root loop on an
//! unmoved root ends at once when its first round left the bound where the root LP had it
//! ([`RootCutParams::stop_unmoved_first`]): the closed shape takes over there, and a streak that
//! ran on would hand it a relaxation it cannot start from.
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
    Model, Options as LpOptions, Sense, Solution as LpSolution, Status as LpStatus, WarmStart,
    reoptimize,
};
use crate::mip::clique::CliqueTable;
use crate::mip::cuts::implbd::VarBounds;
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

/// Stall rounds: the loop ends once this many rounds in a row are stalled ([`round_stalled`]).
/// `1` ends it on the first stalled round, the fitted rule (ADR 0144, the root cut loop ends on
/// its tail-off); a larger count is provisional, not fitted.
const STALL_ROUNDS: u32 = 1;

/// The rounds the run-on rule reads its gain over ([`RunOn::window`]). Fitted on synthetic
/// instances with zero-half cuts on, after the gain: 5 reads below 3, and 2 loses the rule's
/// gain; 10 reads level with 5.
const RUN_ON_WINDOW: u32 = 5;

/// The gain over the window below which a loop that runs on ends ([`RunOn::gain`]), as a share
/// of the gap to the incumbent. Fitted on synthetic instances with zero-half cuts on: the fit's
/// instances read level from `1e-4` to `1e-3` and lose the rule's gain from `1e-2` up, and the
/// largest of the level values is kept.
const RUN_ON_GAIN: f64 = 1e-3;

/// The loop's re-solve pivots, in root-LP solves, past which it no longer runs on
/// ([`RunOn::work`]). Provisional: on the instances the window and the gain were fitted on, no
/// loop reaches it at 5, 20 or 80.
const RUN_ON_WORK: f64 = 20.0;

/// The least pivot budget [`RunOn::work`] allows, for a root LP that took few pivots.
const RUN_ON_WORK_FLOOR: f64 = 20_000.0;

/// Whether a stalled round also needs an unchanged number of fractional integer columns
/// ([`round_stalled`]). Off reads the bound alone, the fitted rule (ADR 0144, the root cut loop
/// ends on its tail-off).
const STALL_FRACS: bool = false;

/// The integrality tolerance the fractional count reads when the loop is run outside the search.
const INT_TOL: f64 = 1e-6;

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
    /// Stop once this many rounds in a row are stalled ([`round_stalled`]); `1` stops on the
    /// first.
    pub stall_rounds: u32,
    /// A stalled round also needs the number of fractional integer columns not to have fallen
    /// ([`round_stalled`]); off, the bound alone decides.
    pub stall_fracs: bool,
    /// Whether the loop runs on after the rule above would end it ([`RunOn`]); off ends it there.
    pub run_on: bool,
    /// [`RunOn::window`].
    pub run_on_window: u32,
    /// [`RunOn::gain`].
    pub run_on_gain: f64,
    /// [`RunOn::work`].
    pub run_on_work_factor: f64,
    /// The pool's nonzero budget as a share of the model's nonzeros; `f64::INFINITY` lifts it.
    pub pool_share: f64,
    /// The loop's wall budget in root-LP solve times.
    pub effort_factor: f64,
    /// The least wall budget, seconds.
    pub floor_secs: f64,
    /// The most of the time limit the loop may spend.
    pub time_share: f64,
}

impl Default for RootCutStops {
    fn default() -> Self {
        RootCutStops {
            max_rounds: MAX_ROUNDS,
            tailoff: TAILOFF,
            gap_share: 0.0,
            stall_rounds: STALL_ROUNDS,
            stall_fracs: STALL_FRACS,
            run_on: false,
            run_on_window: RUN_ON_WINDOW,
            run_on_gain: RUN_ON_GAIN,
            run_on_work_factor: RUN_ON_WORK,
            pool_share: POOL_NNZ_SHARE,
            effort_factor: EFFORT_LPS,
            floor_secs: EFFORT_FLOOR_SECS,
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
    /// The stall rounds in a row ran out: each raised the bound by less than the tail-off (or
    /// closed less than the gap share), and under the fractionality clause none lowered the
    /// fractional count enough ([`round_stalled`]).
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
    /// A variable bound a row implies, `x ≤ u₀ + (u₁ − u₀)·y` ([`VarBounds`]).
    ImpliedBound,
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

/// **A loop that runs on.** The stall rule ends a loop on its first round below the tail-off. A
/// loop under this rule goes on from there without GMI cuts, whose exact derivation is most of a
/// round's time, for as long as its other separators keep raising the bound.
///
/// - **Entering.** A stalled loop runs on when its bound rose by [`gain`](Self::gain) over the
///   last [`window`](Self::window) rounds, the rounds before the stall among them: one weak
///   round does not end a loop that was rising. A loop whose bound never left the root LP's does
///   not run on.
/// - **Staying.** From there the rise is read from the stall on, over the rounds since it and at
///   most the window, at the same rate: `gain` for a full window and the same share of it for
///   fewer rounds. The rounds before the stall no longer count, so a loop goes on for what its
///   run-on rounds raise and not for what the rounds before them did.
/// - **The work.** The loop's re-solves have taken at most [`work`](Self::work) root-LP solves
///   in pivots.
///
/// - **The yardstick.** The rise is measured against what was open between the bound and the
///   search's incumbent where the measured rounds began: a bound far from a poor incumbent has
///   to rise by more to be worth its rounds, and the reading does not move with a constant in
///   the objective. A search that holds no incumbent yet is read against the bound's size.
///
/// The window, the rate and the work are counts of what the loop did, so the same model runs
/// the same rounds on every machine while the incumbent is the same.
///
/// **The pool keeps the stalled loop's cuts.** The rounds a loop runs on retire cuts that have
/// gone slack at the root's new point, and the pool left at the end is fitted to that point: a
/// higher root over a tree that misses the cuts the stalled loop would have frozen. The cuts
/// that carried the bound at the stall are therefore put back after the freeze
/// ([`RootCutRun::pool_stalled`] counts them).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunOn {
    /// The rounds the gain is read over: to enter, the last `window` rounds (from the root LP
    /// while the loop is younger); to stay, the rounds since the stall, at most `window`.
    pub window: u32,
    /// The least rise of the bound over a full window, as a share of the gap to the incumbent
    /// (of `max(1, |bound|)` while the search holds none); fewer rounds since the stall need the
    /// same share of it.
    pub gain: f64,
    /// The most pivots the loop's re-solves may have taken, as a multiple of the root LP's own
    /// (of 20,000 pivots where the root LP took fewer than that share of them).
    pub work: f64,
}

impl RunOn {
    /// Whether a loop goes on: `keys` are the bound before the loop and after each of its rounds
    /// (minimization keys), `stall` the index in `keys` of the bound the loop stalled at (`None`
    /// while it has not run on yet), `incumbent` the search's incumbent key (`+inf` for none),
    /// `loop_pivots` the pivots of its re-solves, `root_pivots` the root LP's.
    fn holds(
        &self,
        keys: &[f64],
        stall: Option<usize>,
        incumbent: f64,
        loop_pivots: u64,
        root_pivots: u64,
    ) -> bool {
        let last = keys.len() - 1;
        let key = keys[last];
        let window = self.window as usize;
        // Entering reads the whole window; staying reads from the stall on, at the window's rate.
        let back = last.saturating_sub(window).max(stall.unwrap_or(0));
        let share = match stall {
            Some(_) => (last - back) as f64 / window as f64,
            None => 1.0,
        };
        // What was open where the measured rounds began, when the search holds an incumbent.
        let open = incumbent - keys[back];
        let scale = if open.is_finite() && open > 0.0 {
            open
        } else {
            key.abs().max(1.0)
        };
        key - keys[back] >= self.gain * share * scale
            && loop_pivots as f64 <= (self.work * root_pivots as f64).max(RUN_ON_WORK_FLOOR)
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
    /// Stop once this many rounds in a row are stalled ([`round_stalled`]); `1` stops on the
    /// first.
    pub stall_rounds: u32,
    /// A stalled round also needs the fractional count not to have fallen ([`round_stalled`]).
    pub stall_fracs: bool,
    /// Go on after the stall rule would end the loop ([`RunOn`]); `None` ends it there.
    pub run_on: Option<RunOn>,
    /// End the loop at once when its first round left the bound where the root LP had it,
    /// whatever the stall count: the caller runs the closed-root loop on such a root, and a
    /// streak here would defer it to a relaxation the closed loop cannot start from.
    pub stop_unmoved_first: bool,
    /// End the loop in its first round, before any cut is added, unless that round is
    /// **capped**: its selection fills the manager's full per-round cap
    /// ([`ManagerParams::max_per_round`]) and so leaves violated cuts it cannot take. The caller
    /// is asking whether the loop's families have a backlog on this root, and drops the loop
    /// when they do not.
    pub stop_uncapped_first: bool,
    /// The integrality tolerance the fractional count reads.
    pub int_tol: f64,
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
    /// With [`gmi`](Self::gmi), in each round that separates GMI cuts, also take this many other
    /// optimal vertices of the round's relaxation (small perturbations of its costs) and separate GMI
    /// cuts at each, keeping those that cut off their own vertex. `0` takes none.
    pub gmi_bases: u32,
    /// The pool's nonzero budget as a share of the model's nonzeros ([`POOL_NNZ_SHARE`]);
    /// `f64::INFINITY` lifts it.
    pub pool_share: f64,
    /// Separate hull cuts for these indicator sides, over the model's bounds
    /// ([`separate_indicator`]); `None` separates none.
    pub indicators: Option<&'a Sides>,
    /// Separate clique cuts over this clique table of the model ([`separate_clique`]); `None`
    /// separates none.
    pub cliques: Option<&'a CliqueTable>,
    /// Separate implied-bound cuts from this table of the model's variable bounds
    /// ([`VarBounds`]); `None` separates none.
    pub implied_bounds: Option<&'a VarBounds>,
    /// Separate zero-half cuts from combinations of the current relaxation's rows
    /// ([`separate_zero_half`]).
    pub zero_half: bool,
    /// Which binding cuts the freeze keeps ([`Freeze`]).
    pub freeze: Freeze,
    /// The bound changes `(column, lower, upper)` of the tree node the loop runs at; empty at the
    /// root. Every re-solve applies them on top of the model's bounds. No separator reads them:
    /// a cut is derived over the model's own bounds, so it holds outside the node as well.
    pub node_bounds: &'a [(usize, f64, f64)],
}

impl Default for RootCutParams<'_> {
    fn default() -> Self {
        RootCutParams {
            max_rounds: MAX_ROUNDS,
            tailoff: TAILOFF,
            gap_share: 0.0,
            stall_rounds: STALL_ROUNDS,
            stall_fracs: STALL_FRACS,
            run_on: None,
            stop_unmoved_first: false,
            stop_uncapped_first: false,
            int_tol: INT_TOL,
            incumbent: None,
            mir: MirParams::default(),
            manager: ManagerParams::default(),
            cmir: true,
            aggregation: false,
            aggregation_rules: AggregationRules::Signed,
            gmi: true,
            gmi_rounds: u32::MAX,
            derivation: Derivation::Dyadic,
            gmi_bases: 0,
            pool_share: POOL_NNZ_SHARE,
            indicators: None,
            cliques: None,
            implied_bounds: None,
            zero_half: false,
            freeze: Freeze::Binding,
            node_bounds: &[],
        }
    }
}

/// What the root loop did.
#[derive(Debug)]
pub struct RootCutRun {
    /// The relaxation the tree solves — the original model with the pool's rows appended — and
    /// its optimal root solution (a basis `n + m + k` long). `None` when no cut survived to the
    /// freeze: the tree then solves the original model from the original root solution.
    pub relaxation: Option<(Model, LpSolution)>,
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
    /// The first kept round left the bound where the root LP had it (within `1e-9` relative), or
    /// no round was kept: the condition under which the closed-root loop runs. Later rounds may
    /// have moved it.
    pub first_round_unmoved: bool,
    /// Rounds the loop counted as stalled ([`round_stalled`]), over the whole loop.
    pub stalled_rounds: u32,
    /// Rounds the loop ran after its stall rule would have ended it ([`RunOn`]).
    pub run_on_rounds: u32,
    /// Cuts in the pool that carried the bound when the loop stalled and that its run-on rounds
    /// had retired: put back after the freeze ([`RunOn`]).
    pub pool_stalled: u64,
    /// Rounds that accepted the full per-round cap ([`RootCutParams::stop_uncapped_first`]).
    pub capped_rounds: u32,
    /// GMI cuts kept from other optimal vertices ([`RootCutParams::gmi_bases`]).
    pub gmi_base_cuts: u64,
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
    lp: &Model,
    relax: Model,
    sol: LpSolution,
    cuts: &mut Vec<Cut>,
    family: &mut Vec<Family>,
    inactive: &mut Vec<(Cut, Family)>,
    lp_opts: &LpOptions,
    bounds: &[(usize, f64, f64)],
    warm: &mut Vec<BasisStatus>,
    run: &mut RootCutRun,
) -> (Model, LpSolution) {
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
            bound_changes: bounds,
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
    lp: &Model,
    root: &LpSolution,
    relax: Model,
    sol: LpSolution,
    cuts: &mut Vec<Cut>,
    family: &mut Vec<Family>,
    lp_opts: &LpOptions,
    bounds: &[(usize, f64, f64)],
    deadline: Option<Instant>,
    warm: &mut Vec<BasisStatus>,
    run: &mut RootCutRun,
) -> Option<(Model, LpSolution)> {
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
            bound_changes: bounds,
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
        bounds,
        warm,
        run,
    );
    Some((relax, sol))
}

/// The cuts the freeze would keep if the loop ended on the relaxation in hand: the active cuts,
/// under [`Freeze::Dual`] those whose row carries a dual at its solution.
fn frozen_here(
    lp: &Model,
    cur: Option<&(Model, LpSolution)>,
    cuts: &[Cut],
    family: &[Family],
    params: &RootCutParams<'_>,
    lp_opts: &LpOptions,
) -> Vec<(Cut, Family)> {
    let m = lp.num_rows();
    let duals = cur
        .map(|(_, sol)| sol.row_duals.as_slice())
        .filter(|d| params.freeze == Freeze::Dual && d.len() == m + cuts.len());
    cuts.iter()
        .zip(family)
        .enumerate()
        .filter(|(i, _)| duals.is_none_or(|d| d[m + i].abs() > lp_opts.optimality_tol))
        .map(|(_, (cut, f))| (cut.clone(), *f))
        .collect()
}

/// Put the cuts of `stalled` that the pool no longer holds back into it, after the freeze
/// ([`RunOn`]): rows whose logicals are basic on the final solution's basis, so the re-solve
/// pivots only for a cut the final point violates. A re-solve that does not end optimal leaves
/// the pool as the freeze had it. Returns the relaxation and its solution.
#[allow(clippy::too_many_arguments)]
fn restore_stalled_cuts(
    lp: &Model,
    relax: Model,
    sol: LpSolution,
    cuts: &mut Vec<Cut>,
    family: &mut Vec<Family>,
    stalled: Vec<(Cut, Family)>,
    lp_opts: &LpOptions,
    bounds: &[(usize, f64, f64)],
    deadline: Option<Instant>,
    warm: &mut Vec<BasisStatus>,
    run: &mut RootCutRun,
) -> (Model, LpSolution) {
    let missing: Vec<(Cut, Family)> = stalled
        .into_iter()
        .filter(|(cut, _)| !cuts.contains(cut))
        .collect();
    if missing.is_empty() {
        return (relax, sol);
    }
    let kept = cuts.len();
    warm.clear();
    warm.extend_from_slice(&sol.var_status);
    warm.extend(std::iter::repeat_n(BasisStatus::Basic, missing.len()));
    for (cut, f) in missing {
        cuts.push(cut);
        family.push(f);
    }
    let bigger = with_cuts(lp, cuts);
    let mut o = lp_opts.clone();
    o.time_limit = left(deadline).or(lp_opts.time_limit);
    let resolved = reoptimize(
        &bigger,
        &WarmStart {
            basis: warm,
            bound_changes: bounds,
        },
        &o,
    );
    run.add_lp(&resolved);
    if resolved.status != LpStatus::Optimal {
        cuts.truncate(kept);
        family.truncate(kept);
        return (relax, sol);
    }
    run.pool_stalled = (cuts.len() - kept) as u64;
    (bigger, resolved)
}

/// Seconds left before `deadline`; `None` = no deadline, `Some(0.0)` = expired.
/// The size of the objective perturbation that moves the relaxation to another optimal vertex, as
/// a share of each nonbasic column's cost (plus one). Provisional, not fitted: small enough that the perturbed optimum
/// is a vertex of the optimal face on well-scaled models, which [`other_optimal_vertices`] checks.
const GMI_BASES_PERTURB: f64 = 1e-6;

/// Up to `params.gmi_bases` optimal vertices of `model` other than `x`: each the optimum of the
/// relaxation under a small random perturbation of its nonbasic columns' costs, warm-started from
/// `basis`, kept
/// when its objective under the model's own costs equals `objective` (within a relative 1e-9)
/// and its basis differs from `basis`. A GMI cut needs only a basis and its vertex, so the cuts
/// separated at these are valid whatever the perturbation; the check keeps them on the face the
/// loop is trying to cut off.
#[allow(clippy::too_many_arguments)]
fn other_optimal_vertices(
    model: &Model,
    x: &[f64],
    basis: &[BasisStatus],
    objective: f64,
    params: &RootCutParams,
    lp_opts: &LpOptions,
    deadline: Option<Instant>,
    index: u32,
) -> Vec<(Vec<f64>, Vec<BasisStatus>)> {
    let n = model.num_cols();
    let tol = 1e-9 * objective.abs().max(1.0);
    let mut found: Vec<(Vec<f64>, Vec<BasisStatus>)> = Vec::new();
    for k in 0..params.gmi_bases {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ (u64::from(index) << 32 | u64::from(k));
        // Only the nonbasic columns' costs move: the duals stay the round's, so a column whose
        // reduced cost the perturbation cannot outweigh stays out, and the columns that enter are
        // those of the optimal face (reduced cost zero).
        let mut perturbed = model.clone();
        for (j, c) in perturbed.obj.iter_mut().enumerate() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            if basis[j] == BasisStatus::Basic {
                continue;
            }
            let u = (rng >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            *c += GMI_BASES_PERTURB * (1.0 + c.abs()) * u;
        }
        let mut o = lp_opts.clone();
        o.time_limit = left(deadline).or(lp_opts.time_limit);
        let sol = reoptimize(
            &perturbed,
            &WarmStart {
                basis,
                bound_changes: params.node_bounds,
            },
            &o,
        );
        if sol.status != LpStatus::Optimal || sol.x.len() < n || sol.var_status.as_slice() == basis
        {
            continue;
        }
        let value = model
            .obj
            .iter()
            .zip(&sol.x[..n])
            .map(|(c, v)| c * v)
            .sum::<f64>()
            + model.obj_offset;
        let at = model
            .obj
            .iter()
            .zip(&x[..n])
            .map(|(c, v)| c * v)
            .sum::<f64>()
            + model.obj_offset;
        if (value - at).abs() > tol || found.iter().any(|(_, b)| b == &sol.var_status) {
            continue;
        }
        found.push((sol.x, sol.var_status));
    }
    found
}

fn left(deadline: Option<Instant>) -> Option<f64> {
    deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64())
}

/// One round of the root loop as a separator reads it: the model, the current relaxation and its
/// optimal point and basis, the rows, the parameters and the deadline.
pub(crate) struct Round<'a> {
    /// The model the loop started from.
    pub(crate) lp: &'a Model,
    /// The current relaxation: `lp` with the kept cuts appended, or `lp` before the first.
    pub(crate) model: &'a Model,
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
    /// The loop is past its stall and runs on ([`RunOn`]): the round separates no GMI cut.
    pub(crate) run_on: bool,
    /// The current relaxation's LP objective at `x`: the root's bound as the loop has raised it.
    pub(crate) objective: f64,
}

/// What every family but c-MIR reads of a [`Round`]: everything except the model's mutable rows,
/// so several families can read it at once.
#[derive(Clone, Copy)]
struct Reading<'r> {
    lp: &'r Model,
    model: &'r Model,
    x: &'r [f64],
    basis: &'r [BasisStatus],
    params: &'r RootCutParams<'r>,
    deadline: Option<Instant>,
    index: u32,
    run_on: bool,
}

impl Round<'_> {
    /// Separate the family `family` of einheit's own at the round's point, adding its candidates
    /// to `out`. A family without its input (indicators, a clique table) adds nothing.
    pub(crate) fn separate(&mut self, family: Family, out: &mut Vec<Cut>) {
        let p = self.params;
        if family == Family::Cmir {
            // The three exact derivations run the manager's selection on their screened
            // estimates first, and derive only its survivors.
            out.extend(separate_cmir(
                self.rows, self.lp, self.x, &p.mir, &p.manager,
            ));
            return;
        }
        let relax_rows: &RowView = match self.relax_rows {
            Some(rows) => rows,
            None => self.rows,
        };
        self.reading().separate(family, relax_rows, out);
    }

    fn reading(&self) -> Reading<'_> {
        Reading {
            lp: self.lp,
            model: self.model,
            x: self.x,
            basis: self.basis,
            params: self.params,
            deadline: self.deadline,
            index: self.index,
            run_on: self.run_on,
        }
    }

    /// Separate `families` of einheit's own side by side, on up to `threads` scoped threads beside
    /// the calling one: c-MIR on the calling thread (its scratch is the model's rows), each other
    /// family on a thread of its own while threads are left, the rest after c-MIR on the calling
    /// thread. Each family's candidates are appended to `out` in the order of `families`, its
    /// family to `kinds`, so the round sees what [`Round::separate`] in that order gives.
    pub(crate) fn separate_parallel(
        &mut self,
        families: &[Family],
        threads: usize,
        out: &mut Vec<Cut>,
        kinds: &mut Vec<Family>,
    ) {
        // Before a round kept a cut the relaxation's rows are the model's, which c-MIR's scratch
        // holds: the families that read them read a copy.
        let copy;
        let relax_rows: &RowView = match self.relax_rows {
            Some(rows) => rows,
            None => {
                copy = RowView::new(self.lp);
                &copy
            }
        };
        let reading = Reading {
            lp: self.lp,
            model: self.model,
            x: self.x,
            basis: self.basis,
            params: self.params,
            deadline: self.deadline,
            index: self.index,
            run_on: self.run_on,
        };
        let rows: &mut RowView = self.rows;
        let mut parts: Vec<Vec<Cut>> = families.iter().map(|_| Vec::new()).collect();
        std::thread::scope(|scope| {
            let mut spawned = 0;
            let mut cmir = None;
            let mut later = Vec::new();
            for (&family, part) in families.iter().zip(parts.iter_mut()) {
                if family == Family::Cmir {
                    cmir = Some(part);
                } else if spawned < threads {
                    spawned += 1;
                    scope.spawn(move || reading.separate(family, relax_rows, part));
                } else {
                    later.push((family, part));
                }
            }
            if let Some(part) = cmir {
                let p = reading.params;
                part.extend(separate_cmir(
                    rows, reading.lp, reading.x, &p.mir, &p.manager,
                ));
            }
            for (family, part) in later {
                reading.separate(family, relax_rows, part);
            }
        });
        for (&family, part) in families.iter().zip(parts) {
            out.extend(part);
            kinds.resize(out.len(), family);
        }
    }
}

impl Reading<'_> {
    /// [`Round::separate`] for every family but c-MIR, over the relaxation's rows `relax_rows`.
    fn separate(&self, family: Family, relax_rows: &RowView, out: &mut Vec<Cut>) {
        let p = self.params;
        let (min_efficacy, max_per_round) = (p.manager.min_efficacy, p.manager.max_per_round);
        match family {
            Family::Cmir => unreachable!("c-MIR separates on the round's own rows"),
            Family::Aggregated => {
                // Aggregation combines the current relaxation's rows, the loop's kept cuts among
                // them, as GMI's tableau does: a kept cut is a valid row like any other, and a
                // combination through it reaches cuts no combination of the model's rows gives.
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
            Family::Gmi if self.index < p.gmi_rounds && !self.run_on => out.extend(separate_gmi(
                self.model,
                relax_rows,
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
                relax_rows,
                self.x,
                min_efficacy,
                max_per_round,
                self.deadline,
            )),
            // Past its rounds, GMI separates nothing.
            Family::ImpliedBound => {
                if let Some(table) = p.implied_bounds {
                    out.extend(table.separate(self.x, min_efficacy, max_per_round));
                }
            }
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
            (self.implied_bounds.is_some(), Family::ImpliedBound),
        ]
        .into_iter()
        .filter_map(|(on, family)| on.then_some(family))
    }
}

/// Integer columns of `lp` whose value in `x` is fractional beyond `int_tol`.
fn fractional_count(lp: &Model, x: &[f64], int_tol: f64) -> usize {
    (0..lp.num_cols())
        .filter(|&j| lp.is_integer(j) && (x[j] - x[j].round()).abs() > int_tol)
        .count()
}

/// Whether a round is stalled: it made no gain (`no_gain`: its bound rose by less than the
/// tail-off, or closed less than the gap share), and, under the fractionality clause (`fracs`),
/// the number of fractional integer columns at its point (`nfracs`) did not fall below
/// `(0.9 − 0.1·streak)` of the previous round's (`prev`), `streak` being the stalled rounds in a
/// row before it. The second clause is the stall test of SCIP's separation loop: a round that
/// moves the point towards integrality on a degenerate root is progress the bound does not show,
/// and the bar tightens as the streak grows. Without the clause the bound alone decides, the
/// fitted rule (ADR 0144, the root cut loop ends on its tail-off).
#[must_use]
pub fn round_stalled(no_gain: bool, fracs: bool, nfracs: usize, prev: usize, streak: u32) -> bool {
    if !no_gain {
        return false;
    }
    if !fracs {
        return true;
    }
    nfracs as f64 >= (0.9 - 0.1 * f64::from(streak)) * prev as f64
}

/// Run the root separation loop on `lp` from its optimal root solution `root` (`var_status`
/// `n + m` long). `lp_opts` are the node-LP options (dual driver, presolve off); `deadline`
/// bounds the loop's wall time; `root_lp_secs` is the root LP's solve time, the first round's
/// estimate of a re-solve (0 when unknown). See the module docs for the loop and its stopping
/// rules.
#[must_use]
pub fn root_cut_loop(
    lp: &Model,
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
    lp: &Model,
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
        first_round_unmoved: true,
        stalled_rounds: 0,
        run_on_rounds: 0,
        pool_stalled: 0,
        capped_rounds: 0,
        gmi_base_cuts: 0,
    };
    let mut rows = RowView::new(lp);
    let mut cuts: Vec<Cut> = Vec::new();
    // Per pooled cut: the separator that derived it.
    let mut family: Vec<Family> = Vec::new();
    let mut cur: Option<(Model, LpSolution)> = None;
    // The current relaxation's rows, for GMI's aggregation (the original rows until a round
    // keeps cuts).
    let mut cur_rows: Option<RowView> = None;
    // Cuts retired from the relaxation as slack, with their family; each round offers the
    // violated ones to the manager again.
    let mut inactive: Vec<(Cut, Family)> = Vec::new();
    let mut key = dir * root.objective;
    let mut warm: Vec<BasisStatus> = Vec::with_capacity(n + m);
    // The pool's nonzero budget, and what the kept cuts use of it.
    let nnz_budget = params.pool_share * lp.nnz() as f64;
    let mut pool_nnz = 0usize;
    // The time the next re-solve is expected to take, and the last round's separation time.
    let mut reserve = Duration::from_secs_f64(root_lp_secs.max(0.0));
    let mut last_separation = Duration::ZERO;
    // The stall streak, and the fractional count it compares a round against: the previous
    // round's point, the root's before the first.
    let mut stall = 0u32;
    let mut stall_nfracs = fractional_count(lp, &root.x, params.int_tol);
    // The bound before the loop and after each kept round, and whether the loop is past its
    // stall and runs on ([`RunOn`]).
    let mut keys = vec![key];
    let mut running_on = false;
    // Where in `keys` the loop stalled, and the cuts the freeze would have kept there.
    let mut stall_at: Option<usize> = None;
    let mut stalled_pool: Vec<(Cut, Family)> = Vec::new();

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
            run_on: running_on,
            objective,
        };
        separation.separate(&mut round, &mut candidates, &mut families);
        debug_assert_eq!(families.len(), candidates.len());
        let n_fresh = candidates.len();
        let n_inactive = inactive.len();
        candidates.extend(inactive.iter().map(|(c, _)| c.clone()));
        // Efficacy order, then the nonzero budget: a cut that would overrun it is passed over
        // for a smaller one.
        let mut accepted = select_indices(&candidates, lp, x, &params.manager);
        // GMI cuts from other optimal vertices of the relaxation: each is selected at the vertex
        // it cuts off, not at the round's point, which it may leave standing (it cuts the
        // optimal face elsewhere). They join the round after its own selection.
        if params.gmi && params.gmi_bases > 0 && index < params.gmi_rounds && !running_on {
            let model_rows = cur_rows.as_ref().unwrap_or(&rows);
            for (vx, vbasis) in other_optimal_vertices(
                model,
                x,
                basis,
                objective,
                params,
                lp_opts,
                separation_deadline,
                index,
            ) {
                let found = separate_gmi(
                    model,
                    model_rows,
                    &vx,
                    &vbasis,
                    &params.mir,
                    &params.manager,
                    separation_deadline,
                    params.derivation,
                );
                for i in select_indices(&found, lp, &vx, &params.manager) {
                    accepted.push(candidates.len());
                    candidates.push(found[i].clone());
                }
            }
            run.gmi_base_cuts += (candidates.len() - n_fresh - n_inactive) as u64;
        }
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
        // Asked for a backlog ([`RootCutParams::stop_uncapped_first`]): a first round whose
        // selection is below the cap ends the loop before its cuts are added or the LP is
        // solved again, so a loop that is dropped costs one separation.
        if params.stop_uncapped_first
            && run.rounds == 0
            && accepted.len() < params.manager.max_per_round
        {
            run.stop = LoopStop::Tailoff;
            break;
        }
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
            } else if i < n_fresh + n_inactive {
                family.push(inactive[i - n_fresh].1);
                revived.push(i - n_fresh);
            } else {
                family.push(Family::Gmi);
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
                bound_changes: params.node_bounds,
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
        if run.rounds == 1 {
            run.first_round_unmoved = (new_key - key).abs() <= 1e-9 * key.abs().max(1.0);
        }
        key = new_key;
        keys.push(key);
        let nfracs = fractional_count(lp, &sol.x, params.int_tol);
        let (relax, sol) = retire_slack_cuts(
            lp,
            relax,
            sol,
            &mut cuts,
            &mut family,
            &mut inactive,
            lp_opts,
            params.node_bounds,
            &mut warm,
            &mut run,
        );
        pool_nnz = cuts.iter().map(|c| c.cols.len()).sum();
        cur_rows = Some(RowView::new(&relax));
        cur = Some((relax, sol));
        let no_gain = match closed {
            Some(share) => share < params.gap_share,
            None => gain < params.tailoff,
        };
        let capped = added >= params.manager.max_per_round;
        run.capped_rounds += u32::from(capped);
        if round_stalled(no_gain, params.stall_fracs, nfracs, stall_nfracs, stall) {
            stall += 1;
            run.stalled_rounds += 1;
        } else {
            stall = 0;
        }
        stall_nfracs = nfracs;
        // A first round that left the bound where the root LP had it hands the root to the
        // closed-root loop at once ([`RootCutParams::stop_unmoved_first`]).
        let hand_over = params.stop_unmoved_first && run.rounds == 1 && run.first_round_unmoved;
        run.run_on_rounds += u32::from(running_on);
        if running_on || stall >= params.stall_rounds || hand_over {
            // A loop that has stalled goes on while its rule holds; the hand-over never waits.
            let incumbent = params.incumbent.map_or(f64::INFINITY, |f| (f.0)());
            let on = !hand_over
                && params.run_on.is_some_and(|rule| {
                    rule.holds(&keys, stall_at, incumbent, run.lp_iters, root.iters)
                });
            if !on {
                run.stop = LoopStop::Tailoff;
                break;
            }
            if stall_at.is_none() {
                stall_at = Some(keys.len() - 1);
                stalled_pool = frozen_here(lp, cur.as_ref(), &cuts, &family, params, lp_opts);
            }
            running_on = true;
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
            params.node_bounds,
            deadline,
            &mut warm,
            &mut run,
        );
    }
    // A loop that ran on keeps what it would have frozen at its stall ([`RunOn`]).
    if !stalled_pool.is_empty()
        && let Some((relax, sol)) = cur.take()
    {
        cur = Some(restore_stalled_cuts(
            lp,
            relax,
            sol,
            &mut cuts,
            &mut family,
            stalled_pool,
            lp_opts,
            params.node_bounds,
            deadline,
            &mut warm,
            &mut run,
        ));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Driver, Options as LpOptions, PresolveMode, VarType, solve as lp_solve};
    use crate::model::ModelBuilder;

    /// Separates every family the round's parameters turn on side by side, on `threads` threads.
    struct SideBySide(usize);

    impl Separation for SideBySide {
        fn separate(
            &mut self,
            round: &mut Round<'_>,
            out: &mut Vec<Cut>,
            families: &mut Vec<Family>,
        ) {
            let mine: Vec<Family> = round.params.families().collect();
            round.separate_parallel(&mine, self.0, out, families);
        }
    }

    /// Random pure-integer packing and covering models with general integers among binaries:
    /// fractional roots that c-MIR, aggregation, GMI, clique and zero-half cuts all reach.
    fn random_integer_model(seed: u64) -> Model {
        let mut state = seed | 1;
        let mut next = move |k: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % k
        };
        let n = 12 + next(10) as usize;
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let mut types = Vec::with_capacity(n);
        let vars: Vec<_> = (0..n)
            .map(|j| {
                let general = next(3) == 0;
                types.push(if general {
                    VarType::Integer
                } else {
                    VarType::Binary
                });
                let hi = if general { 3.0 } else { 1.0 };
                b.add_var(format!("x{j}"), 1.0 + next(9) as f64, 0.0, hi)
            })
            .collect();
        for r in 0..4 + next(5) {
            let mut terms = Vec::new();
            for &v in &vars {
                if next(3) == 0 {
                    terms.push((v, 1.0 + next(7) as f64));
                }
            }
            if terms.len() < 2 {
                continue;
            }
            let total: f64 = terms.iter().map(|t| t.1).sum();
            b.add_constraint(
                format!("r{r}"),
                &terms,
                f64::NEG_INFINITY,
                (total / 2.0).floor(),
            );
        }
        // Pairs of binaries that exclude each other, for the clique table.
        for r in 0..3 {
            let (i, k) = (next(n as u64) as usize, next(n as u64) as usize);
            if i != k {
                b.add_constraint(
                    format!("p{r}"),
                    &[(vars[i], 1.0), (vars[k], 1.0)],
                    f64::NEG_INFINITY,
                    1.0,
                );
            }
        }
        let mut lp = b.build().unwrap();
        lp.col_type = types;
        lp
    }

    /// Phase 3 of ADR 0288 (the root is a task pool, and the tree is the race): the families
    /// separated side by side give the loop the cuts they give in turn. Over random integer
    /// models with every family on and no deadline, the pool, its families and the bound are the
    /// same whether the families separate in turn or on three threads, and some models keep cuts.
    #[test]
    fn families_separated_side_by_side_give_the_same_cuts() {
        let mut kept = 0;
        for seed in 1..=40u64 {
            let lp = random_integer_model(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let root = lp_solve(&lp, &lp_opts());
            if root.status != LpStatus::Optimal {
                continue;
            }
            let table = CliqueTable::with_conflicts(&lp, true, &[]);
            let params = RootCutParams {
                aggregation: true,
                zero_half: true,
                cliques: Some(&table),
                ..RootCutParams::default()
            };
            let in_turn =
                root_cut_loop_with(&lp, &root, &lp_opts(), &params, None, 0.0, &mut Inline);
            let side = root_cut_loop_with(
                &lp,
                &root,
                &lp_opts(),
                &params,
                None,
                0.0,
                &mut SideBySide(3),
            );
            assert_eq!(in_turn.pool.cuts(), side.pool.cuts(), "model {seed}");
            assert_eq!(in_turn.pool_families, side.pool_families, "model {seed}");
            assert_eq!(in_turn.rounds, side.rounds, "model {seed}");
            assert_eq!(
                in_turn.bound_after.to_bits(),
                side.bound_after.to_bits(),
                "model {seed}"
            );
            kept += usize::from(!in_turn.pool.cuts().is_empty());
        }
        assert!(kept >= 10, "only {kept} models kept cuts");
    }

    /// The stall test on its own: a round that gained is never stalled; without the
    /// fractionality clause a round that did not gain always is; with it, a round whose point
    /// lost a tenth of its fractional columns is progress, and the bar tightens by a tenth per
    /// stalled round in a row.
    #[test]
    fn a_round_is_stalled_by_the_bound_and_by_the_fractional_count() {
        assert!(!round_stalled(false, false, 10, 10, 0));
        assert!(!round_stalled(false, true, 10, 10, 0));
        assert!(round_stalled(true, false, 1, 10, 0));
        // 9 of 10 fractional columns left: exactly the bar, stalled.
        assert!(round_stalled(true, true, 9, 10, 0));
        // 8 of 10: under the bar, progress.
        assert!(!round_stalled(true, true, 8, 10, 0));
        // After one stalled round the bar is 0.8: 8 of 10 is stalled now, 7 is not.
        assert!(round_stalled(true, true, 8, 10, 1));
        assert!(!round_stalled(true, true, 7, 10, 1));
        // No fractional column before: no count can fall, so the round is stalled.
        assert!(round_stalled(true, true, 0, 0, 0));
    }

    /// `max x0 + x1` over binaries with `x0 + x1 ≤ 1.5`: the LP optimum 1.5 is a face, and the
    /// dual simplex sits at one of its vertices, `(1, 1/2)` or `(1/2, 1)`. The cut `2x0 + x1 ≤ 2`
    /// is valid (the integer points are `(1, 0)`, `(0, 1)` and `(0, 0)`), cuts `(1, 1/2)` and keeps
    /// `(1/2, 1)`; `x0 + 2x1 ≤ 2` is its mirror. A round that adds the one the point violates
    /// moves the point along the face and leaves the bound at 1.5, with one fractional column as
    /// before: a stalled round. The round after adds the mirror and the bound falls to 4/3.
    fn degenerate_face() -> Model {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let v: Vec<_> = (0..2)
            .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
            .collect();
        b.add_constraint("face", &[(v[0], 1.0), (v[1], 1.0)], f64::NEG_INFINITY, 1.5);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        lp
    }

    /// Each round offers the two face cuts; the loop's selection keeps the violated one.
    struct FaceCuts;

    impl Separation for FaceCuts {
        fn separate(
            &mut self,
            _round: &mut Round<'_>,
            out: &mut Vec<Cut>,
            families: &mut Vec<Family>,
        ) {
            out.push(Cut {
                cols: vec![0, 1],
                coefs: vec![2.0, 1.0],
                rhs: 2.0,
            });
            out.push(Cut {
                cols: vec![0, 1],
                coefs: vec![1.0, 2.0],
                rhs: 2.0,
            });
            families.resize(out.len(), Family::Cmir);
        }
    }

    fn lp_opts() -> LpOptions {
        LpOptions {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..LpOptions::default()
        }
    }

    /// `max x` over `0 ≤ x ≤ 1000`, with a separator that lowers `x`'s bound by a quarter of the
    /// step before in every round, from 0.5. Every round is below the tail-off (`1e-3` of 1000),
    /// so the stall rule ends the loop after the first.
    struct Shrinking {
        rhs: f64,
        step: f64,
        /// Whether each round it separated was a run-on round.
        run_on: Vec<bool>,
    }

    impl Separation for Shrinking {
        fn separate(
            &mut self,
            round: &mut Round<'_>,
            out: &mut Vec<Cut>,
            families: &mut Vec<Family>,
        ) {
            self.run_on.push(round.run_on);
            self.rhs -= self.step;
            self.step /= 4.0;
            out.push(Cut {
                cols: vec![0],
                coefs: vec![1.0],
                rhs: self.rhs,
            });
            families.resize(out.len(), Family::Cmir);
        }
    }

    fn shrinking() -> Shrinking {
        Shrinking {
            rhs: 1000.0,
            step: 0.5,
            run_on: Vec::new(),
        }
    }

    /// A loop under the run-on rule goes past its first stalled round for as long as the bound
    /// rose enough over the window, and its rounds from there are marked for the separators.
    #[test]
    fn a_loop_runs_on_while_the_bound_rises_over_the_window() {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 1.0, 0.0, 1000.0);
        b.add_constraint("cap", &[(x, 1.0)], f64::NEG_INFINITY, 1000.0);
        let lp = b.build().unwrap();
        let root = lp_solve(&lp, &lp_opts());
        assert_eq!(root.status, LpStatus::Optimal);
        let params = |run_on: Option<RunOn>| RootCutParams {
            run_on,
            cmir: false,
            gmi: false,
            ..RootCutParams::default()
        };

        let mut cuts = shrinking();
        let plain = root_cut_loop_with(&lp, &root, &lp_opts(), &params(None), None, 0.0, &mut cuts);
        assert_eq!((plain.rounds, plain.stop), (1, LoopStop::Tailoff));
        assert_eq!(plain.run_on_rounds, 0);
        assert!(!plain.first_round_unmoved);

        // The window is two rounds and the bar 1e-4 of the bound, about 0.1. The rises are 0.5,
        // 0.125, 0.031 and 0.008: over two rounds 0.625 and 0.156 clear the bar and 0.039 does not.
        let rule = RunOn {
            window: 2,
            gain: 1e-4,
            work: 20.0,
        };
        let mut cuts = shrinking();
        let on = root_cut_loop_with(
            &lp,
            &root,
            &lp_opts(),
            &params(Some(rule)),
            None,
            0.0,
            &mut cuts,
        );
        assert_eq!((on.rounds, on.stop), (4, LoopStop::Tailoff));
        assert_eq!(on.run_on_rounds, 3);
        assert_eq!(cuts.run_on, [false, true, true, true]);
        assert!(on.bound_after < plain.bound_after);
        // The pool is the last round's cut, which binds, and the stalled loop's, which the
        // rounds after it made slack and retired: the freeze would have kept it at the stall.
        assert_eq!((plain.pool_stalled, on.pool_stalled), (0, 1));
        let rhs: Vec<f64> = on.pool.cuts().iter().map(|c| c.rhs).collect();
        assert_eq!(rhs.len(), 2, "{rhs:?}");
        assert!(rhs.contains(&999.5), "{rhs:?}");
        assert!((on.bound_after - rhs[0]).abs() < 1e-9, "{rhs:?}");

        // A loop whose first round left the bound where it was does not run on.
        let face = degenerate_face();
        let face_root = lp_solve(&face, &lp_opts());
        let flat = root_cut_loop_with(
            &face,
            &face_root,
            &lp_opts(),
            &params(Some(rule)),
            None,
            0.0,
            &mut FaceCuts,
        );
        assert_eq!((flat.rounds, flat.run_on_rounds), (1, 0), "{:?}", flat.stop);
    }

    /// The run-on rule's readings: entering on the rise over the window, from the root LP's bound
    /// while the loop is younger than the window; staying on the rise since the stall at the
    /// window's rate; the gap to the incumbent as the yardstick where there is one; and the pivots
    /// its re-solves took.
    #[test]
    fn the_run_on_rule_reads_the_window_and_the_work() {
        let rule = RunOn {
            window: 2,
            gain: 1e-2,
            work: 20.0,
        };
        // Entering, younger than the window: the rise since the root LP.
        assert!(rule.holds(&[10.0, 10.2], None, f64::INFINITY, 0, 1_000));
        assert!(!rule.holds(&[10.0, 10.05], None, f64::INFINITY, 0, 1_000));
        // Entering, past it: the last two rounds alone.
        assert!(!rule.holds(&[10.0, 12.0, 12.01, 12.02], None, f64::INFINITY, 0, 1_000));
        assert!(rule.holds(&[10.0, 12.0, 12.01, 12.2], None, f64::INFINITY, 0, 1_000));
        // Staying: the rounds before the stall do not count. One round since a stall at 12.2
        // needs half the window's bar, 0.061: 0.01 is under it though the window rose by 0.21.
        assert!(rule.holds(&[10.0, 12.0, 12.2, 12.21], None, f64::INFINITY, 0, 1_000));
        assert!(!rule.holds(&[10.0, 12.0, 12.2, 12.21], Some(2), f64::INFINITY, 0, 1_000));
        assert!(rule.holds(&[10.0, 12.0, 12.2, 12.27], Some(2), f64::INFINITY, 0, 1_000));
        // Staying, a full window since the stall: the last two rounds, at the whole bar.
        assert!(!rule.holds(
            &[10.0, 12.0, 12.05, 12.1, 12.15],
            Some(1),
            f64::INFINITY,
            0,
            1_000
        ));
        assert!(rule.holds(
            &[10.0, 12.0, 12.05, 12.1, 12.25],
            Some(1),
            f64::INFINITY,
            0,
            1_000
        ));
        // A bound below one in magnitude is read on an absolute bar.
        assert!(rule.holds(&[0.0, 0.02], None, f64::INFINITY, 0, 1_000));
        assert!(!rule.holds(&[0.0, 0.005], None, f64::INFINITY, 0, 1_000));
        // The work: twenty root-LP solves, and never less than the floor.
        assert!(rule.holds(&[10.0, 10.2], None, f64::INFINITY, 40_000, 2_000));
        assert!(!rule.holds(&[10.0, 10.2], None, f64::INFINITY, 40_001, 2_000));
        assert!(rule.holds(&[10.0, 10.2], None, f64::INFINITY, 20_000, 10));
        assert!(!rule.holds(&[10.0, 10.2], None, f64::INFINITY, 20_001, 10));
        // Against the gap: the rise is a share of what was open where the measured rounds began.
        // From 10 with the incumbent at 110, 0.2 is 0.2 % of the gap and 2 is 2 %.
        assert!(!rule.holds(&[10.0, 10.2], None, 110.0, 0, 1_000));
        assert!(rule.holds(&[10.0, 12.0], None, 110.0, 0, 1_000));
        // Staying, one round since a stall at 12: half the bar, 0.5 % of the 98 open there.
        assert!(!rule.holds(&[10.0, 12.0, 12.4], Some(1), 110.0, 0, 1_000));
        assert!(rule.holds(&[10.0, 12.0, 12.5], Some(1), 110.0, 0, 1_000));
        // No incumbent, or one at or under the bound: the bound's size.
        assert!(rule.holds(&[10.0, 10.2], None, f64::INFINITY, 0, 1_000));
        assert!(rule.holds(&[10.0, 10.2], None, 10.0, 0, 1_000));
    }

    /// One stall round (the default) ends the loop on the degenerate round with the bound where
    /// the LP had it; two stall rounds run through it to the round that moves the bound. Either
    /// way the first round is recorded as unmoved, which is what the closed-root loop reads.
    #[test]
    fn stall_rounds_run_through_a_degenerate_round() {
        let lp = degenerate_face();
        let root = lp_solve(&lp, &lp_opts());
        assert_eq!(root.status, LpStatus::Optimal);
        assert!((root.objective - 1.5).abs() < 1e-9, "{}", root.objective);
        let params = |stall_rounds: u32| RootCutParams {
            stall_rounds,
            cmir: false,
            gmi: false,
            ..RootCutParams::default()
        };
        let one = root_cut_loop_with(&lp, &root, &lp_opts(), &params(1), None, 0.0, &mut FaceCuts);
        assert_eq!(one.rounds, 1, "{:?}", one.stop);
        assert_eq!(one.stop, LoopStop::Tailoff);
        assert_eq!(one.stalled_rounds, 1);
        assert!(one.first_round_unmoved);
        assert!((one.bound_after - 1.5).abs() < 1e-9, "{}", one.bound_after);

        let two = root_cut_loop_with(&lp, &root, &lp_opts(), &params(2), None, 0.0, &mut FaceCuts);
        assert!(two.rounds >= 2, "{} rounds, {:?}", two.rounds, two.stop);
        // Handing an unmoved first round over ends the loop there whatever the stall count.
        let handed = RootCutParams {
            stop_unmoved_first: true,
            ..params(2)
        };
        let over = root_cut_loop_with(&lp, &root, &lp_opts(), &handed, None, 0.0, &mut FaceCuts);
        assert_eq!(over.rounds, 1, "{:?}", over.stop);
        // Asked for a backlog, the loop ends in a first round below the cap, with nothing added,
        // and goes on after a capped one. The degenerate round accepts one cut: a cap of one is reached, a cap of
        // two is not.
        let asked = |cap: usize| {
            let mut p = RootCutParams {
                stop_uncapped_first: true,
                ..params(2)
            };
            p.manager.max_per_round = cap;
            root_cut_loop_with(&lp, &root, &lp_opts(), &p, None, 0.0, &mut FaceCuts)
        };
        let below = asked(2);
        assert_eq!(
            (below.rounds, below.capped_rounds),
            (0, 0),
            "{:?}",
            below.stop
        );
        assert!(below.relaxation.is_none(), "a dropped loop adds no cut");
        let at = asked(1);
        assert!(at.rounds >= 2, "{} rounds, {:?}", at.rounds, at.stop);
        assert!(at.capped_rounds >= 1);
        assert!(at.bound_after < 1.5 - 1e-9, "{}", at.bound_after);
        assert!(over.first_round_unmoved);
        assert_eq!(over.stop, LoopStop::Tailoff);
        assert!(two.first_round_unmoved);
        assert!(
            (two.bound_after - 4.0 / 3.0).abs() < 1e-9,
            "the second round left the root at {}",
            two.bound_after
        );
        // The stalled first round reset the streak when the second gained, and the loop then
        // ended as the default rule's would have: on a round that adds nothing.
        assert_eq!(two.stop, LoopStop::NoCut);
    }
}
