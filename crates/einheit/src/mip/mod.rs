//! # `einheit::mip` — the branch-and-bound search
//!
//! The MILP solver, a preview: its interfaces and defaults may change between releases. A racer
//! walks the tree, and [`Options::racers`] races several over one tree on the racing fabric's
//! level 1 (one per physical core by default). A node is a **bound-delta** from its parent, never
//! a model copy; solving a node is the stateless [`reoptimize`](crate::lp::reoptimize) dual
//! warm-start on the shared root [`Model`](crate::lp::Model), from its parent's basis.
//!
//! * **Presolve** is on by default ([`Options::presolve`]): the search runs on the model
//!   `einheit::lp`'s presolve reduces in its MIP mode, which keeps the integer solutions
//!   (Achterberg, Bixby, Gu, Rothberg & Weninger 2020). Every incumbent is postsolved and
//!   verified on the original model before it counts, and `x` is reported in original space.
//! * **Branching** is a component of the plugin registry (ADR 0002 (Pluggable strategies)):
//!   [`solve`] runs the rule [`Options::brancher`] names, and without one the command line's
//!   default rule, reliability branching; `most-fractional` is the stateless baseline. Best-bound +
//!   local plunge node selection.
//! * **Never-over-prune** ([`prune`]): the one invariant. We may fail to prune (extra work) but
//!   never cut the subtree holding the true optimum beyond the documented tolerance band.
//! * **Cuts** are separated in the root cut loop, on by default ([`Options::root_cuts`]). The cuts
//!   binding when the loop ends form a pool that every node LP solves with. Inside the tree, only
//!   a plugin separator that asks for it separates cuts. Conflict analysis from node LPs runs
//!   behind [`Options::conflict_analysis`] (default off).
// * **Branching** is a component of the plugin registry (ADR 0002 (Pluggable strategies)):
//   [`solve`] runs the rule [`Options::brancher`] names, and without one the command line's
//   default rule, reliability branching; `most-fractional` is the stateless baseline (the
//   lever-gate oracle arm). Best-bound + local plunge node selection.

/// The MIP command line: what `einheit model.mps` runs on a model with integer columns and what
/// `einheit mip` runs on any model.
pub mod cli;

pub mod brancher;
pub mod clique;
pub mod conflict;
pub mod cores;
mod crew;
pub mod cuts;
mod dive;
pub mod driver;
pub mod dual_agg;
mod fabric;
pub mod fixprop;
pub mod fj;
pub mod fp;
pub mod fra;
pub mod fra_eq;
pub mod implied;
pub mod incumbent;
pub mod indicator;
pub mod job_data;
pub(crate) mod job_queue;
pub mod level2;
pub mod lexred;
mod live;
pub mod local_mip;
mod memory;
pub mod orbital;
pub mod orbitope;
pub mod parity;
pub mod plugin;
pub mod probing;
pub mod propagate;
pub mod prune;
mod pump;
pub mod redcost;
pub mod repair;
pub mod reporter;
pub mod restart;
pub(crate) mod schedule;
pub mod settings;
mod settings_v0;
mod settings_v1;
pub(crate) mod spill;
pub mod strengthen;
pub mod submip;
pub mod symmetry;
pub mod tempering;
pub mod tree;

pub use brancher::{
    BranchDir, Brancher, Branching, FleetTable, MostFractional, NodeView, ProbeHelpers,
    ProbeOutcome, ProbeTask, Pseudocost, PseudocostTable, RacerTable, Reliability,
};
pub use cores::physical_cores;
pub use crew::{Crew, CrewError, Share};
pub use driver::{solve_model, solve_node, solve_node_on, solve_reported};
pub use indicator::{Indicator, IndicatorModel};

/// The root cut loop of the last root a search solved: the root itself without a restart, the
/// last restarted search's root after one.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LastRoot {
    /// The root LP objective on the relaxation that root's tree solved (model sense).
    pub cut_bound: f64,
    /// Rounds of its cut loop whose cuts were kept.
    pub cut_rounds: u32,
    /// Clique cuts and zero-half cuts in its pool.
    pub cuts_clique: u64,
    pub cuts_zerohalf: u64,
    /// What building its clique table did.
    pub clique_table: clique::CliqueStats,
}
/// The MILP plugin SDK — [`einheit_plugin_sdk::mip`], re-exported as
/// `einheit::mip::sdk`: the traits a plugin's branching rule, heuristic, separator and
/// lazy-constraint check implement, and [`MipItems`](einheit_plugin_sdk::mip::MipItems), which adds them
/// to a plugin.
#[doc(inline)]
pub use einheit_plugin_sdk::mip as sdk;
pub use plugin::{BranchingRule, HeurTime, Heuristic, Lazy, Separator, TableBrancher};
pub use prune::PruneRule;
pub use reporter::{Familiar, Reporter, ReporterObserver, SearchEvent, Silent};
#[cfg(feature = "tui")]
pub use reporter::{Fancy, restore_terminal};

/// Solve `lp` as a MIP with the components `opts` selects. Without a
/// [`brancher`](Options::brancher) it branches with the default rule
/// ([`settings::default_brancher`], reliability branching on one pseudocost table the racers
/// share): on [`Options::default()`] it is the search `einheit mip` runs, and at the same
/// [`racers`](Options::racers) it walks the same tree. `most-fractional`
/// ([`BranchingRule::builtin`]) is the stateless baseline.
// Solve `lp` as a MIP with the components `opts` selects. Without a
// [`brancher`](Options::brancher) it branches with the default rule
// ([`settings::default_brancher`], reliability branching on one pseudocost table the racers
// share): on [`Options::default()`] it is the search `einheit mip` runs, and at the same
// [`racers`](Options::racers) it walks the same tree. `most-fractional`
// ([`BranchingRule::builtin`]) is the stateless baseline and the lever-gate oracle arm.
#[must_use]
pub fn solve(lp: &crate::lp::Model, opts: &Options) -> Solution {
    solve_reported(lp, opts, &mut Silent)
}

use crate::lp::{Driver, Options as LpOptions, PresolveMode};

/// How a MIP solve ended. The CLI prints the lowercase token (`status=optimal`, ...), which is
/// exactly what QA's independent gate (the benchmark harness's MIP gate) parses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Solved to a **proven** optimum within tolerances — the incumbent is verified feasible on
    /// the original model and no open node can beat it (we race to proven,
    /// gap = 0, never to a default residual gap).
    Optimal,
    /// Proven to have no integer-feasible point.
    Infeasible,
    /// **Proven** unbounded: the LP relaxation is unbounded AND an integer-feasible point exists
    /// (established by the zero-objective feasibility probe). An unbounded relaxation alone can
    /// also mean an integer-infeasible model — that reports [`Status::Infeasible`] (or an
    /// honest budget stop), never a guessed `Unbounded`; see [`driver`].
    Unbounded,
    /// The wall-time limit expired before the proof closed. Not a proof of anything; the best
    /// verified incumbent + remaining gap are reported honestly.
    TimeLimit,
    /// The node limit was hit before the proof closed.
    NodeLimit,
    /// The relative gap closed to [`Options::mip_gap`] before the exact proof did: the
    /// incumbent is verified feasible and proven within that gap of the optimum — and that is
    /// **all** we claim (soul: "when it cannot prove something, it says so plainly";). The
    /// field's solvers report a gap-limit stop as "optimal" under their own gap parameter — we
    /// don't: `optimal` stays reserved for the exact proof, and the benchmark harness maps this
    /// token to its solved-within-gap bar explicitly.
    GapLimit,
    /// A node LP failed to conclude (iteration cap without a time limit) — no trustworthy bound,
    /// so the search stops rather than risk an unsound prune.
    Unknown,
    /// A [`Controller`](crate::lp::Controller) in [`Options::callbacks`] asked the search to
    /// stop, or [`Options::interrupt`] was raised. Not a proof of anything; the best verified
    /// incumbent and the remaining gap are reported, and [`Solution::stopped_by`] names the
    /// controller when one asked.
    Stopped,
    /// The process reached its memory limit ([`Options::memory_limit`]) before the proof
    /// closed. Not a proof of anything; like a time-limit stop, the best verified incumbent and
    /// the remaining gap are reported.
    MemLimit,
}

impl Status {
    /// The lowercase stdout token (`status=<this>`), the binding CLI contract with `mip_gate.py`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Optimal => "optimal",
            Status::Infeasible => "infeasible",
            Status::Unbounded => "unbounded",
            Status::TimeLimit => "timelimit",
            Status::NodeLimit => "nodelimit",
            Status::GapLimit => "gaplimit",
            Status::Unknown => "unknown",
            Status::Stopped => "stopped",
            Status::MemLimit => "memlimit",
        }
    }
}

/// What the rounds before the search do with probing's two-sided results
/// (`mip.presolve.implied_strengthening`): nothing, or probing on every binary before the search
/// (`probe`), then also the binaries both sides fix to opposite values substituted out
/// (`aggregate`), then also the two coefficient passes (`full`), then also probed binaries
/// lifted into the rows a side leaves slack (`lift`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImpliedStrengthening {
    /// The racing probe as shipped; no rounds.
    #[default]
    Off,
    /// Probing before the search, every binary, iterated while a round fixes something.
    Probe,
    /// `Probe`, and probing's equivalent binaries substituted out each round.
    Aggregate,
    /// `Aggregate`, and the coefficient passes each round.
    Full,
    /// `Full`, and each round lifts probed binaries into one-sided rows they are not in
    /// ([`strengthen::lift_implied`]).
    Lift,
}

impl ImpliedStrengthening {
    /// The setting's spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Probe => "probe",
            Self::Aggregate => "aggregate",
            Self::Full => "full",
            Self::Lift => "lift",
        }
    }

    /// Whether the rounds run at all.
    #[must_use]
    pub fn on(self) -> bool {
        self != Self::Off
    }

    /// Whether the rounds substitute equivalent binaries out.
    #[must_use]
    pub fn aggregates(self) -> bool {
        matches!(self, Self::Aggregate | Self::Full | Self::Lift)
    }

    /// Whether the rounds run the coefficient passes.
    #[must_use]
    pub fn strengthens(self) -> bool {
        matches!(self, Self::Full | Self::Lift)
    }

    /// Whether the rounds lift probed binaries into rows.
    #[must_use]
    pub fn lifts(self) -> bool {
        self == Self::Lift
    }
}

/// The passes over the model's nonzeros one side of one probe may spend in the search's probing
/// (ADR 0280, probing's lift rounds with ten passes a probe side are on by default).
/// [`probing::SIDE_PASSES`] stays the budget's own default.
// Ten is the value the fit on the forge chose for the lift rounds.
pub const SEARCH_SIDE_PASSES: f64 = 10.0;

/// Options for a MIP solve. LP-side knobs ride in [`Options::lp`]; the driver forces the two
/// v1 invariants on it at entry (dual simplex, presolve off) rather than trusting the caller.
#[derive(Clone)]
pub struct Options {
    /// Wall-clock budget for the whole solve, seconds. `None` = run to the proof. Any value is
    /// accepted ([`crate::lp::deadline::time_limit`]): NaN, `+∞` and a limit too far ahead for
    /// the clock are no limit, and a negative limit is zero seconds.
    pub time_limit: Option<f64>,
    /// Cap on branch-and-bound nodes solved. `None` = unlimited.
    pub node_limit: Option<u64>,
    /// Resident memory the solve may use, in bytes. The search also stays within what the
    /// system allows — the address-space and data rlimits, the cgroup's `memory.max`, physical
    /// memory, each less an eighth in reserve — so this can lower the limit, never raise it.
    /// `None` (the default) is the system's limit alone. Read every 1024 nodes per racer: at 85 %
    /// of the limit newly stored children stop carrying a warm-start basis, at 90 % the search
    /// gives its worst open nodes to the shared pool, which writes what it cannot keep to disk
    /// ([`Options::spill`]), and when it cannot, or memory
    /// reaches 110 % of the limit all the same, it stops with [`Status::MemLimit`]. The limit it
    /// ran under is [`Solution::memory_limit`]. Linux only; elsewhere no limit is known.
    pub memory_limit: Option<u64>,
    /// When memory runs short, give the worst open nodes to the shared pool in batches instead of
    /// stopping at the memory limit; the pool keeps a few in memory, writes the rest to disk on a
    /// thread of its own and reads them back ahead, so no racer waits for a file. Default **on**
    /// (ADR 0239, racers donate batches under memory pressure and the shared pool owns the
    /// disk): a search that never reaches 90 % of its limit runs no spill code beyond one
    /// comparison per memory reading.
    pub spill: bool,
    /// The exchange between a racer's own tree and the shared node pool: while a racer
    /// waits for work, a racer with at least four batches of open nodes gives the pool a batch of
    /// [`Options::exchange_batch`] nodes drawn at random from the middle of its frontier
    /// (between its best quarter and its worst third), at most once per this many seconds; the
    /// waiting racer takes the batch whole. Racers keep their best nodes, the pool gets no hopeless
    /// ones, and no racer gives a node at every loop top. `0` (the default) keeps the single
    /// most-promising-node donation. Provisional, not fitted.
    pub exchange_interval_secs: f64,
    /// The open nodes in one exchange batch ([`Options::exchange_interval_secs`]). Provisional, not
    /// fitted.
    pub exchange_batch: usize,
    /// The directory spilled nodes are written under ([`Options::spill`]); `None` takes the user's
    /// cache directory (`$XDG_CACHE_HOME/einheit/spill`, else `$HOME/.cache/einheit/spill`). A
    /// memory-backed file system is refused, and the search then stops at the memory limit as
    /// without spilling.
    pub spill_dir: Option<std::path::PathBuf>,
    /// The most bytes spilled nodes may take on disk at once ([`Options::spill`]); `None` for no
    /// budget. Once it is spent, the pool keeps its batches in memory, and at 110 % of the memory
    /// limit the search stops as without spilling.
    pub spill_disk_limit_mib: Option<u64>,
    /// Relative MIP gap limit: stop as soon as `(incumbent − best open bound) / max(1, |incumbent|)
    /// ≤ mip_gap`, reporting [`Status::GapLimit`] with the honest residual gap. `0.0` (the default)
    /// means solve to the **exact** proof — the search behaves exactly as without the parameter. A
    /// native solver setting, like the relative-gap stop condition other MILP solvers expose, never
    /// an external kill. The stop is a *global* check beside the time/node budgets; pruning
    /// (never-over-prune) is untouched.
    // Relative MIP gap limit: stop as soon as
    // `(incumbent − best open bound) / max(1, |incumbent|) ≤ mip_gap`, reporting
    // [`Status::GapLimit`] with the honest residual gap. `0.0` (the default) means
    // solve to the **exact** proof — the search behaves exactly as without the parameter. A
    // native solver config, mirroring the field's own relative-gap stop condition (HiGHS, SCIP,
    // and CBC each expose one under their own name), never an external kill. The stop is a *global* check beside
    // the time/node budgets; pruning (never-over-prune) is untouched.
    pub mip_gap: f64,
    /// The root **feasibility pumps** ([`fp`]), run in order when the root LP is fractional and no
    /// incumbent exists yet — the no-incumbent breaker (without one the cutoff stays `+inf` and
    /// nothing prunes); each runs only while no point is known. Default: the dp4 pump alone
    /// ([`fp::PumpConfig::shipped`]); empty runs none. They are the pumps switched on
    /// with `mip.heuristics.<pump>.enabled` (`pump`, `pump_dp2`, …), in their declared order. A pump incumbent is verified
    /// on the original model exactly like any other; it can only tighten the cutoff, never change
    /// the answer.
    pub pumps: Vec<fp::PumpConfig>,
    /// A variable within this distance of an integer counts as integral (branching + snapping).
    pub int_tol: f64,
    /// Feasibility tolerance for verifying a candidate incumbent against the ORIGINAL model
    /// (bounds and row activities; see [`incumbent`]).
    pub feas_tol: f64,
    /// Enable the inline rounding dive — a primal heuristic, default **off**. While no incumbent
    /// exists, a bounded most-roundable fixing walk probes for one from the root (and periodically
    /// thereafter), so pruning can start before the tree happens to bottom out integral on its own.
    /// Candidates go through the same original-model verification as any leaf.
    // Enable the inline rounding dive — the first primal heuristic, DEFAULT OFF (the
    // carry is untouched until the lever wins its gate). While no incumbent exists, a bounded
    // most-roundable fixing walk probes for one from the root (and periodically thereafter), so
    // pruning can start before the tree happens to bottom out integral on its own. Candidates go
    // through the same original-model verification as any leaf.
    pub dive: bool,
    /// Run **fix-and-propagate** at the root ([`fixprop`]) when the root LP is fractional and no
    /// incumbent exists: fix every integer column in turn, most-integral first, propagate the
    /// rows after each fixing, flip a fixing that propagation proves impossible, and solve one LP
    /// over the continuous columns at the end. Its candidate is verified on the original model
    /// like any other. Default **on** (ADR 0138, fix-and-propagate runs by
    /// default); `false` (`mip.heuristics.fix_propagate.enabled=false`) skips it.
    pub fix_propagate: bool,
    /// Run a **sub-MIP at the root** ([`submip`]) after the root heuristics, over a neighbourhood
    /// of the root LP point: RINS around their incumbent when they found one (fix the integer
    /// columns where it agrees with the LP point, require an improvement), RENS otherwise (fix the
    /// integral LP values, box the rest to their roundings). The sub-model is solved as a MIP under
    /// a node and time budget, racing every racer, with presolve on and the parent's probing and
    /// root cut loop; its point is verified like any other. Default **off**.
    // Run a **sub-MIP at the root** ([`submip`]) after the root heuristics, over a neighbourhood
    // of the root LP point: RINS around their incumbent when they found one (fix the integer
    // columns where it agrees with the LP point, require an improvement), RENS otherwise (fix the
    // integral LP values, box the rest to their roundings). The sub-model is solved as a MIP
    // under a node and time budget, racing every racer, with presolve on and the parent's probing
    // and root cut loop; its point is verified like any other.
    // Default **off** until the MILP gate decides (lever-promotion protocol).
    pub sub_mip: bool,
    /// Adapt the sub-MIP's **fixing rate** from one sub-MIP to the next ([`submip::FixingRate`]): a
    /// neighbourhood that holds no point makes the next fix fewer integer columns and drops RENS's
    /// rounding box; one whose budget runs out without a point makes the next fix more. It matters
    /// where one racer runs many sub-MIPs, the heuristics queue's worker. `false` fixes at most
    /// [`submip::MAX_FIXED_SHARE`] every time. Default **off**.
    // Adapt the sub-MIP's **fixing rate** from one sub-MIP to the next
    // ([`submip::FixingRate`]): a neighbourhood that holds no point makes the next fix fewer
    // integer columns and drops RENS's rounding box; one whose budget runs out without a point
    // makes the next fix more. It matters where one racer runs many sub-MIPs, the heuristics
    // queue's worker. `false` fixes at most [`submip::MAX_FIXED_SHARE`] every time.
    // Default **off** until the MILP gate decides (lever-promotion protocol).
    pub sub_mip_adaptive: bool,
    /// The share of the remaining solve time a sub-MIP, a crossover or a closed-root RENS may
    /// spend, capped at [`submip::TIME_CAP`] seconds ([`submip::time_budget`]). Default
    /// [`submip::TIME_SHARE`] (`0.1`, provisional, not fitted).
    pub sub_mip_time_share: f64,
    /// The **closed-root phase**: when the root heuristics leave no incumbent and the root cut
    /// loop left the bound where the root LP had it, the lead separates again from the root's
    /// relaxation with clique and zero-half cuts as well as the shipped families, with no bound
    /// tail-off (the bound may already be closed) and the binding freeze (the loop's own point,
    /// not a re-solve with fewer cuts), for at most
    /// [`submip::CLOSED_ROOT_TIME_SHARE`] of the time left and
    /// [`submip::CLOSED_ROOT_EFFORT_LPS`] root-LP solve times; then RENS fixes at most
    /// [`submip::CLOSED_ROOT_FIXED_SHARE`] of the integer columns around that loop's point. A
    /// point it finds is verified and offered like any other. The tree keeps the root's own
    /// relaxation. Default **off** (ADR 0290, the closed-root phase is off by default).
    pub closed_root: bool,
    /// The closed-root phase's **ladder**: the phase's loop runs 1, 2, 4, ... rounds at a time,
    /// each stretch resuming from the last one's relaxation and point, and RENS runs after each
    /// stretch until it finds a point, within the phase's budget. Without it the loop runs to the
    /// budget and RENS runs once, from the last round's point. A root whose point first holds a
    /// RENS point after a few rounds gets it then rather than after the whole budget. Sub-MIPs
    /// run the phase without it. Default **on** (ADR 0190, the closed-root phase solves RENS after
    /// each stretch).
    pub closed_root_ladder: bool,
    /// The **closed-root loop**: when the root cut loop, with some shipped separator on, left the
    /// bound where the root LP had it,
    /// it runs again from its relaxation with clique and zero-half cuts as well as the shipped
    /// families and the binding freeze, within the closed-root phase's budget
    /// ([`submip::CLOSED_ROOT_TIME_SHARE`], [`submip::CLOSED_ROOT_EFFORT_LPS`]); when that loop
    /// moved the bound, its relaxation replaces the shipped one for the tree, racing probing
    /// records its conflicts for the loop's clique table, and a restart searches in the same shape.
    /// Default **on** (ADR 0186, the closed-root loop runs by default).
    pub closed_root_loop: bool,
    /// What the closed-root loop and phase read to decide whether they run
    /// ([`ClosedRootTrigger`]): the shipped loop's first round leaving the bound unmoved (the
    /// condition of ADR 0186, the closed-root loop runs by default), the shipped loop ending on
    /// its stall rounds wherever its bound stands, a closed round that accepts its full cap of
    /// cuts after a loop that moved the bound and stalled, or a stalled loop whose bound sits on
    /// the objective's lattice below the incumbent. Default **`Lattice`** (ADR 0281, the
    /// closed-root loop also runs after a stall on a lattice bound).
    pub closed_root_trigger: ClosedRootTrigger,
    /// Under [`ClosedRootTrigger::Capped`], the stalled rounds in a row that end a closed-root
    /// loop the trigger let in. Its first round took the full cap, so its families have a
    /// backlog, and on such a root the bound may follow only some rounds after the point
    /// moves. The closed loop on the first-round path keeps the shipped loop's count. Default
    /// `10`, the root's stall count in SCIP's separation loop; provisional, not fitted.
    pub closed_root_capped_stall_rounds: u32,
    /// The stalled rounds in a row that end the closed-root loop an unmoved first round let in
    /// (the first-round path). `0` keeps the shipped loop's count, which ends it on its first
    /// stalled round. On a root whose first rounds leave the bound where it is and later rounds
    /// raise it (neos-911970), a streak lets the loop reach those rounds; on neos859080, an
    /// infeasible model, the bound it raises costs the tree its proof. Default **`0`**, since
    /// ADR 0272 (the closed-root loop's streak and floor are off by default).
    pub closed_root_unmoved_stall_rounds: u32,
    /// Keep the closed-root loop's relaxation only when the search holds an incumbent as the
    /// loop ends. A raised bound prunes nothing without one, and on a model with no integer
    /// point it moves the root point every branching decision starts from: neos859080's short
    /// infeasibility proof belongs to the uncut root point. Default **off**.
    pub closed_root_needs_incumbent: bool,
    /// Under [`ClosedRootTrigger::Lattice`], the closed-root loop an unmoved first round let in
    /// also runs the capped streak ([`closed_root_capped_stall_rounds`](Self::closed_root_capped_stall_rounds))
    /// when the root bound sits on the objective's lattice below the incumbent, as the loop after
    /// a moved bound does. Off, that loop keeps the shipped loop's stall count. Default **on**
    /// (ADR 0285, separation below the root and the lattice streak are on by default).
    pub closed_root_lattice_first_round: bool,
    /// The least wall budget, in seconds, of the closed-root loop an unmoved first round let in.
    /// Its budget is [`submip::CLOSED_ROOT_EFFORT_LPS`] root-LP solve times within
    /// [`submip::CLOSED_ROOT_TIME_SHARE`] of the time left, so a root whose LP takes milliseconds
    /// gets milliseconds; this raises it, still within the share. Default **`0`**, no floor, since
    /// ADR 0272 (the closed-root loop's streak and floor are off by default).
    pub closed_root_floor_secs: f64,
    /// How the restarted root's cut loop stops when the search restarts in the closed shape
    /// after a closed-root loop that followed a shipped loop which had moved the bound
    /// ([`ClosedRootRestart`]). Only [`ClosedRootTrigger::Stalled`] and
    /// [`ClosedRootTrigger::Capped`] let such a loop in; a restart after an unmoved first
    /// round runs with no tail-off whatever this says. Default
    /// [`ClosedRootRestart::Shipped`].
    pub closed_root_restart_stop: ClosedRootRestart,
    /// **Cutoff probing**: on a thread beside the racers (between nodes with one racer), each
    /// time the incumbent improves, probe the binaries of the relaxation with the objective cutoff
    /// added as a row (`key(cᵀx) ≤ cutoff`), within [`Options::probing_budget`]. A probe set that
    /// leaves no point below the cutoff, or a relaxation under its fixings that reaches the
    /// cutoff, proves the incumbent optimal. Sub-MIPs search without it. Probing alone reasons only from the rows; with the cutoff row a fixing
    /// whose propagation drives the objective past the incumbent's value is refused, which is how a
    /// root whose LP bound sits far from the optimum can still be closed at once. Default **on**
    /// (ADR 0187, cutoff probing runs by default).
    pub probing_cutoff: bool,
    /// With [`probing_cutoff`](Self::probing_cutoff), keep the bounds a cutoff probe that did not
    /// prove the incumbent established, and apply them at every node: they hold for every point
    /// better than the incumbent. When a set fixes the restart share of the free integer columns
    /// while a root-fixing restart is due, the lead restarts on it. Default **on** (ADR 0282, the
    /// cutoff probe's fixings are kept by default).
    pub probing_cutoff_fixings: bool,
    /// Fix-and-propagate's budget per walk of undone contradictions, retries and backtracks
    /// together ([`fixprop::MAX_FLIPS`] by default, provisional and not fitted).
    pub fix_propagate_flips: usize,
    /// Whether a fix-and-propagate walk backtracks to an earlier fixing when a column contradicts
    /// at both its values, instead of ending ([`fixprop::FixPropParams::backtrack`]). Default
    /// **on**, together with [`presolve`](Self::presolve) (ADR 0142, presolve runs by default with
    /// fix-and-propagate backtracking).
    pub fix_propagate_backtrack: bool,
    /// Whether a fix-and-propagate walk first repairs a fixing that contradicts, by a WalkSAT-style
    /// walk that shifts the columns already fixed, before it undoes the fixing
    /// ([`fixprop::FixPropParams::repair`], fix-propagate-repair). Default **off**.
    pub fix_propagate_repair: bool,
    /// Where root fix-and-propagate ([`fix_propagate`](Self::fix_propagate)) walks from: the root
    /// LP's own point and basis, before the root cut loop and before the root is branched (`true`,
    /// `mip.heuristics.fix_propagate.before_cuts=true`), or the cut loop's point, after the root is processed (`false`).
    /// Before the loop, a point that prunes the root ends the search there without the loop, and a
    /// walk that finds no point walks again from the cut loop's point. Default **off**: a root that
    /// the cut loop makes integral would otherwise pay for a walk it does not need.
    // Where root fix-and-propagate ([`fix_propagate`](Self::fix_propagate)) walks from: the root
    // LP's own point and basis, before the root cut loop and before the root is branched
    // (`true`, `mip.heuristics.fix_propagate.before_cuts=true`), or the cut loop's point, after the root is processed
    // (`false`). Before the loop, a point that prunes the root ends the search there without the
    // loop, and a walk that finds no point walks again from the cut loop's point. Default **off**: on the MILP ladder's Tempo gate the earlier walk was slower overall
    // (B/A 1.0346), where a root that the cut loop makes integral now pays for a walk.
    pub fix_propagate_before_cuts: bool,
    /// Whether the lead's root LP stops once probing that races it
    /// ([`probing_race`](Self::probing_race)) has a result that restarts the search, so the
    /// restart takes effect at once instead of after the root LP. The racing probe raises a flag
    /// when its fixings pass the restart test the lead's checkpoint applies; a controller on the
    /// root LP reads it at the LP's report points. Default **on** (ADR 0188, probing races in
    /// both orders and the root LP yields to it).
    pub root_lp_yields: bool,
    /// When probing races the root, a second helper probes too, in the other order
    /// ([`probing::ProbeBudget::fewest_rows_first`]), and publishes only a result the lead will
    /// restart on: whichever probe finds such a result first decides the restart. Models whose
    /// fixings the shipped order reaches late (the binaries in the fewest rows decide them) get
    /// them from the second. Default **on** (ADR 0188, probing races in both orders and the root
    /// LP yields to it).
    pub probing_both_orders: bool,
    /// Whether a search restarted on a racing probe's result races the probes again at its own
    /// root ([`probing_race`](Self::probing_race)), on the model the restart left: what they
    /// find there is taken as the first search's probes' is, and may restart the search again,
    /// within [`max_restarts`](Self::max_restarts). It is the search's own: a search run inside
    /// it (a sub-MIP) does not take it. Default **off**: a restarted search does not probe.
    pub restart_probe_again: bool,
    /// The method the root LP is solved by: the dual simplex ([`RootLp::Dual`]), the
    /// interior-point method with crossover to an optimal basis ([`RootLp::Ipm`]), whose basis the
    /// cut loop and the tree then warm-start from with the dual simplex as before, or both raced
    /// ([`RootLp::Race`]). Default [`RootLp::Race`] (ADR 0199, the root LP races the dual simplex
    /// against the interior-point method).
    pub root_lp: RootLp,
    /// The dual simplex's head start in the raced root LP ([`RootLp::Race`]), in seconds: the
    /// interior-point method starts only once the root LP has run this long, so a root the dual
    /// simplex solves within it keeps the dual simplex's basis. Default `1` (ADR 0205, the
    /// interior-point method joins the root LP race after a one-second head start): an
    /// interior-point root won by milliseconds can start the cut loop from a vertex whose tree is
    /// many times larger.
    pub root_ipm_head_start_secs: f64,
    /// Run the **root separation loop** ([`cuts::root`]) after the root LP is optimal and before
    /// branching: separate globally valid cuts at the root point, append the selected ones, and
    /// re-solve warm, until a round adds nothing, the bound stops moving, or the round cap binds.
    /// The tree then solves the original model plus the frozen pool's rows (ADR 0056 (the node LP view is (original model + global cut pool by reference))),
    /// while incumbents are still verified against the original model alone. Default **on**,
    /// with [`aggregation_cuts`](Self::aggregation_cuts) and [`cmir_f0_max`](Self::cmir_f0_max)
    /// at `0.999` (ADR 0143, the root cut loop runs by default).
    pub root_cuts: bool,
    /// The root cut loop's stop rules ([`cuts::RootCutStops`]): its round cap, tail-off, stall
    /// rounds, pool budget, and the wall budget taken from the root LP's solve time. The defaults
    /// were fitted together (ADR 0144, the root cut loop ends on its tail-off): the loop ends on
    /// the first round below a tail-off of 1e-3, and the budgets are safety bounds. With
    /// `stall_rounds` above 1 it ends once that many rounds in a row are stalled, and with
    /// `stall_fracs` a round whose point lost a tenth of its fractional integer columns is not
    /// stalled ([`cuts::round_stalled`]).
    pub root_cut_stops: cuts::RootCutStops,
    /// Which of the cuts binding at the final root the root cut loop's freeze keeps
    /// ([`cuts::Freeze`]): `Binding` keeps all of them; `Dual` keeps those whose row dual at the
    /// final root is not zero, the cuts that carry the root bound, and the tree's relaxation
    /// leaves out the others. The root bound is the same under both. Default `Dual` (ADR 0175, the
    /// root cut loop's freeze keeps only the cuts that carry the root bound by default);
    /// `mip.cuts.root.freeze` sets it, and [`Solution::root_cuts_dual_free`] counts the cuts `Dual`
    /// retires.
    pub root_cut_freeze: cuts::Freeze,
    /// The most cuts one round of the root cut loop adds, over every family together
    /// ([`cuts::ManagerParams::max_per_round`]), and the most cuts each of the separators that
    /// derive exactly (`cmir`, `aggregation`, `gmi`) derives in a round, after the round's
    /// selection ran on their screened estimates ([`cuts::manager`]). Default `1000`
    /// ([`cuts::ManagerParams`]'s, fitted on synthetic instances with the shipped separators;
    /// ADR 0179, the root cut loop takes up to 1,000 cuts a round); `mip.cuts.root.per_round` sets
    /// it.
    pub root_cut_per_round: usize,
    /// With [`root_cuts`](Self::root_cuts), separate single-row c-MIR cuts from the model's rows
    /// (the separator `cmir`). Default **on**.
    pub cmir_cuts: bool,
    /// With [`root_cuts`](Self::root_cuts), separate Gomory mixed-integer cuts from the optimal
    /// tableau (the separator `gmi`). Default **on**.
    pub gmi_cuts: bool,
    /// With [`gmi_cuts`](Self::gmi_cuts), each root round that separates GMI cuts also moves the
    /// relaxation to up to this many other optimal vertices (by small random perturbations of the
    /// costs) and separates GMI cuts at each, keeping those that cut off their own vertex: on a
    /// degenerate optimal face one vertex has few fractional rows to cut from. `0` (default)
    /// takes none.
    pub gmi_bases: u32,
    /// With [`gmi_cuts`](Self::gmi_cuts), separate GMI cuts in the root loop's first this many
    /// rounds only ([`cuts::RootCutParams::gmi_rounds`]); `None` separates them in every round.
    /// Default **`None`**.
    pub gmi_rounds: Option<u32>,
    /// With [`root_cuts`](Self::root_cuts), the separators the root's loop runs on the model's
    /// rows (c-MIR and its covers, aggregated c-MIR, zero-half) also run **below the root**: at
    /// every this-many-th node a racer takes from the best of its frontier (never a node it
    /// reaches by plunging), the cut loop runs at the node's point under the node's bounds, and
    /// the cuts binding at its end join every racer's relaxation (`live`). The cuts are derived
    /// over the model's bounds, so they hold at every node. `0` separates at the root only.
    /// Default **`3`** (ADR 0285, separation below the root and the lattice streak are on by
    /// default).
    pub node_cut_every: u64,
    /// With [`node_cut_every`](Self::node_cut_every), the most rounds the cut loop runs at one
    /// node. Default **`3`**; provisional, not fitted.
    pub node_cut_rounds: u32,
    /// With [`node_cut_every`](Self::node_cut_every), the rows separation below the root may add
    /// to the relaxation in all, as a share of the model's rows: once they are added, nodes are
    /// no longer separated. Default **`1.0`**; provisional, not fitted.
    pub node_cut_rows_share: f64,
    /// With [`node_cut_every`](Self::node_cut_every), a row that separation below the root
    /// added leaves the relaxation once no node LP of the search has had it binding for this
    /// many nodes. A node stored with the row binding is solved on the relaxation it was stored
    /// under, which still has the row. `0` keeps every row. Default **`4000`** (ADR 0285,
    /// separation below the root and the lattice streak are on by default).
    pub node_cut_age: u64,
    /// A row of the root's frozen cut pool leaves the relaxation once no node LP of the search
    /// has had it binding for this many nodes, as a row added below the root does under
    /// [`node_cut_age`](Self::node_cut_age): the pool joins the tree as live rows, and a node
    /// stored with a row binding is solved on the relaxation it was stored under. Only when the
    /// pool holds at least [`ROOT_POOL_LEAVE_SHARE`](crate::mip::driver::ROOT_POOL_LEAVE_SHARE)
    /// of the model's rows; under that the pool stays part of the root's relaxation. Node
    /// propagation keeps reading every pool row. `0` keeps the pool for the whole search.
    /// Default **`0`**; no value is fitted yet.
    pub root_cut_age: u64,
    /// With [`root_cuts`](Self::root_cuts), [`closed_root_loop`](Self::closed_root_loop) and more
    /// than one racer, the tree starts before the closed-root loop runs: the root's point after
    /// the shipped loop is branched over the shipped loop's relaxation, its tree is handed to the
    /// other racers, and the lead runs the closed-root loop alone; its rows then join the running
    /// search as live rows, the lead reads the root's point over the newest relaxation, and a
    /// bound that reached the cutoff proves the incumbent. Node bounds without the rows are
    /// valid, only looser, until a node is solved with them. Not with
    /// [`root_cut_age`](Self::root_cut_age), the search paths, or indicator sides. Default
    /// **on** (ADR 0291, the tree starts before the closed-root loop).
    pub root_tree_early: bool,
    /// A root cut loop separates einheit's own families side by side, each on a thread of its
    /// own among the threads waiting for work as the loop starts, and takes their candidates in
    /// the order it takes them in turn, so a round's cuts are the same unless a family stops at
    /// the round's deadline, which side by side it reaches later. Applies to the root's cut
    /// loops and the closed-root phase; separation below the root stays in turn. Default **on**
    /// (ADR 0296, the root's cut families separate side by side).
    pub root_cut_parallel: bool,
    /// With more than one racer, the tree starts before the root's heuristics run: the lead
    /// hands the root's children to the other racers, then runs fix-and-propagate from the root's
    /// point, the inline plugin heuristics and the closed-root phase while they search. The
    /// heuristics' points join the search as any incumbent does. When the early tree
    /// ([`root_tree_early`](Self::root_tree_early)) already started the tree, this changes
    /// nothing. Default **off** (phase 2 of ADR 0288, the root is a task pool, and the tree is
    /// the race).
    pub root_heuristics_beside_tree: bool,
    /// The root's frozen cut pool leaves and returns per search path: a pool row leaves the node
    /// LPs below a node once this many node LPs in a row on the path had it slack, and comes back
    /// at a node whose point violates it, which is then solved again with it. Each distinct set of
    /// pool rows is its own version of the relaxation, and a node's stored basis is over its
    /// path's version. Only when the pool holds at least
    /// [`ROOT_POOL_LEAVE_SHARE`](crate::mip::driver::ROOT_POOL_LEAVE_SHARE) of the model's rows,
    /// with no lazy check and no separation below the root. Node propagation keeps reading every
    /// pool row. `0` keeps the pool in every node LP. Default **`0`**; no value is fitted yet.
    pub root_cut_path_age: u32,
    /// With [`node_cut_every`](Self::node_cut_every), a racer whose cut loop at a node adds no
    /// row lets twice as many frontier nodes pass before its next one, and returns to
    /// `node_cut_every` when a loop adds a row. A search on which separation below the root
    /// finds nothing then stops paying for it: the row budget
    /// ([`node_cut_rows_share`](Self::node_cut_rows_share)) ends separation only once rows are added, and
    /// a loop that adds none still re-solves its node's LP. Default **`true`** (ADR 0285,
    /// separation below the root and the lattice streak are on by default).
    pub node_cut_backoff: bool,
    /// With [`root_cuts`](Self::root_cuts), also separate c-MIR cuts from **aggregations** of
    /// the original rows, continuous variables complemented at their variable bounds where those
    /// are nearer ([`cuts::aggregate`]; Marchand & Wolsey 2001). Default **on** (ADR 0143, the
    /// root cut loop runs by default).
    pub aggregation_cuts: bool,
    /// With [`root_cuts`](Self::root_cuts), also derive the lifted cover cut of every base row
    /// c-MIR derives from (single rows and aggregations), as a candidate beside its c-MIR cut: a
    /// knapsack cover lifted sequence-independently (Gu, Nemhauser and Savelsbergh 2000)
    /// for a row of binaries, the lifted flow cover of Louveaux and Wolsey (2003) for one with a
    /// continuous part. The closed-root loop, its phase and a search restarted in its shape
    /// separate without them. Default **on** (ADR 0211, lifted cover cuts run outside the
    /// closed root).
    pub cover_cuts: bool,
    /// With [`cover_cuts`](Self::cover_cuts), each base row gives one cut, the more efficacious
    /// of its cover and its c-MIR cut, as SCIP and HiGHS decide; otherwise its cover is a
    /// candidate beside its c-MIR cut. Default **off**.
    pub cover_compete: bool,
    /// Single-row c-MIR runs the heuristic's complementation step (Marchand & Wolsey 2001):
    /// after the divisor search each integer column strictly inside a finite box is moved to
    /// its other bound when that raises the cut's efficacy, as the aggregated screen already
    /// does ([`cuts::MirParams::cmir_flips`]). Default **off**.
    pub cmir_flips: bool,
    /// With [`cover_cuts`](Self::cover_cuts), how a base row's cover is chosen
    /// ([`cuts::CoverChoice`]): `Value` takes items at their upper bound first, then by their
    /// contribution to the row's activity; `Knapsack` solves the knapsack relaxation for the most
    /// violated cover greedily. Default **`Value`**.
    pub cover_choice: cuts::CoverChoice,
    /// With [`aggregation_cuts`](Self::aggregation_cuts), how the aggregation complements and
    /// eliminates continuous columns ([`cuts::AggregationRules`]): `Nearest` lets a variable bound
    /// win every tie and eliminates only the farthest column complemented at a simple bound;
    /// `Signed` breaks a tie toward the side that keeps the column's coefficient nonnegative and
    /// eliminates any column off all its bounds, the farthest with a row first. Default `Signed`
    /// (ADR 0177, aggregated c-MIR uses the signed rules by default); `Nearest` stays selectable.
    pub aggregation_rules: cuts::AggregationRules,
    /// Aggregated c-MIR: rows eliminated into one start row at most
    /// ([`cuts::MirParams::aggregation_max_steps`]).
    pub aggregation_max_steps: usize,
    /// Aggregated c-MIR: cuts one start row's path may give
    /// ([`cuts::MirParams::aggregation_cuts_per_path`]).
    pub aggregation_cuts_per_path: usize,
    /// With [`root_cuts`](Self::root_cuts), how a round ranks its candidate cuts
    /// ([`cuts::CutSelection`]): `Efficacy` by efficacy alone under one parallelism bar; `Hybrid`
    /// by efficacy plus objective parallelism and integral support, the candidates that score well
    /// held to a looser parallelism bar than the rest. The closed-root loop, its phase and a
    /// search restarted in its shape rank by efficacy. Default **`Efficacy`**.
    pub cut_selection: cuts::CutSelection,
    /// With [`root_cuts`](Self::root_cuts), the largest `f0` a c-MIR cut may have, single-row
    /// and aggregated ([`cuts::MirParams::cmir_f0_max`]); GMI keeps its own symmetric window.
    /// Default `0.999` ([`cuts::MirParams`]'s); `mip.cuts.cmir.f0_max` sets it.
    pub cmir_f0_max: f64,
    /// Solve each racer's node LPs on one persistent warm-start handle
    /// ([`LpReopt`](crate::lp::LpReopt), ADR 0079 (the persistent warm-start handle moves its parts
    /// through the solver, and keys the fast path on the basis statement)): a child the racer
    /// plunges into from the parent it just solved re-solves on the handle's own column store,
    /// factorization and edge weights, and every other node restores its basis on the handle's
    /// column store. Off, every node LP is the stateless [`reoptimize`](crate::lp::reoptimize) —
    /// a rebuilt column store and a cold factorization. Default **on** (ADR 0140, the node
    /// handle runs by default); `false` is the control.
    pub node_handle: bool,
    /// At the root, a branching rule that solves child LPs to decide (reliability branching) posts
    /// them to the racers waiting for the root's first nodes, which solve them on their own handles
    /// while it reads the outcomes in order ([`brancher::ProbeHelpers`]). The decision is the one
    /// the rule takes alone. Default **off**; no effect with one racer.
    // At the root, a branching rule that solves child LPs to decide (reliability branching)
    // posts them to the racers waiting for the root's first nodes, which solve them on their own
    // handles while it reads the outcomes in order ([`brancher::ProbeHelpers`]). The decision is
    // the one the rule takes alone. Default **off** until the MILP gate decides
    // (lever-promotion protocol); no effect with one racer.
    pub strong_branching_parallel_root: bool,
    /// **Domain propagation** ([`propagate`]): before the root LP, tighten the model's bounds by
    /// activity-based propagation over all rows; before each node's LP, propagate from the rows
    /// of the node's own branching column over the node's box. A node whose box a row proves
    /// empty is pruned without an LP solve; the tightenings are the node's own bound changes, so
    /// its LP and its children see them. Default **on** (ADR 0137, domain propagation
    /// runs by default); `false` (`mip.presolve.propagation=false`) skips it.
    pub propagation: bool,
    /// **Reduced-cost fixing** ([`redcost`]): once an incumbent exists, the root LP's reduced
    /// costs bound every column for the whole search, re-derived each time the incumbent
    /// improves, and each node LP's reduced costs bound the columns of the node's subtree. The
    /// bounds are the node's own bound changes, so its children see them, and with
    /// [`propagation`](Self::propagation) on the rows propagate from them. Default **on** (ADR
    /// 0151, reduced-cost fixing runs by default); `false` (`mip.search.reduced_cost_fixing=false`) skips it.
    pub reduced_cost_fixing: bool,
    /// **The certified node bound**: a node LP's objective is checked against the Lagrangian
    /// bound of its own duals over the node's box, summed compensated on the model's data
    /// ([`redcost::Certificate`]; Neumaier & Shcherbina 2004). Where the certified bound is lower
    /// than the LP objective by more than a relative `1e-6`, it is the node's bound: a node the
    /// LP objective would prune stays open, and its children carry the lower bound. A dual
    /// infeasibility inside the LP's tolerance, on a column with a wide box, is what makes the
    /// two differ. Default **off** (the LP objective alone) until the benchmark ladder decides it;
    /// `true` (`mip.search.certified_node_bound=true`) turns it on.
    pub certified_node_bound: bool,
    /// **Conflict analysis** ([`conflict`]): a node LP that is infeasible, or whose bound reaches
    /// the cutoff, leaves a dual proof, a linear row aggregated from the relaxation's rows that the
    /// node's box breaks. The rows are shared by the racers and propagated at every node with
    /// [`propagation`](Self::propagation), and an idle row ages out. Default **on** (ADR 0277, conflict analysis beside orbital fixing is on by default);
    /// `false` (`mip.search.conflict.enabled=false`) skips it.
    pub conflict_analysis: bool,
    /// With [`conflict_analysis`](Self::conflict_analysis), a dual proof longer than conflict
    /// analysis keeps is shortened to the columns whose bounds its node changed, and refused only
    /// when still too long: every other column moves to the right-hand side at its global bound,
    /// which leaves what the row proves at its node as it was. On a model with many columns a
    /// node never touches, the whole proof is nearly always too long. Default **on** (ADR 0277, conflict analysis beside orbital fixing is on by default).
    pub conflict_shorten: bool,
    /// Conflict analysis resolves each dual proof, and each row a node's propagation broke, along
    /// the node's path by generalized resolution: continuous bounds first, a binary's reason
    /// reduced by c-MIR, to the first unique implication point (Mexi, Serrano, Berthold, Gleixner
    /// & Nordström 2025). The resolvent is learned beside the proof, and a short one over integer
    /// columns also joins the relaxation the nodes solve as a conflict row, which leaves once no
    /// node LP has had it binding for a while. Default **on** (ADR 0303, conflict rows enter the
    /// node LP by default).
    pub conflict_resolve: bool,
    /// **Root restarts** ([`restart`]): after the root's cut loop and heuristics, with an
    /// incumbent, fix columns from the root LP's reduced costs and the rows, and when at least
    /// [`restart_min_fixed_share`](Self::restart_min_fixed_share) of the free integer columns are fixed, start the
    /// search over on that model presolved again, keeping the incumbent and the root's cuts.
    /// Default **on**, with [`restart_reference`](Self::restart_reference) (ADR 0273, the root
    /// restart with its incumbent is on by default: it proves a model the search without it
    /// does not).
    pub restart: bool,
    /// The share of the root's free integer columns the root fixing must fix for a restart
    /// ([`restart::SHARE`] by default). A racing probe's restart reads
    /// [`probing_restart_min_fixed_share`](Self::probing_restart_min_fixed_share) instead.
    pub restart_min_fixed_share: f64,
    /// The share of the free integer columns a racing probe's bounds must fix for the search to
    /// restart on them ([`probing_race`](Self::probing_race); [`restart::PROBE_SHARE`] by
    /// default).
    pub probing_restart_min_fixed_share: f64,
    /// When the root restart may still fire once the tree has run for longer than the solve's
    /// first root took ([`RestartLate`]). Until then a restart discards at most a root's worth
    /// of tree and is always allowed.
    pub restart_late: RestartLate,
    /// The share of its free integer columns a restart must remove for the search it starts to
    /// restart on root fixings again. `0.0` asks for nothing.
    pub restart_min_reduction: f64,
    /// Whether a restarted search carries the incumbent as a point of its own model, for the
    /// neighbourhoods its heuristics centre on the incumbent. Default **on** (ADR 0273, the root
    /// restart with its incumbent is on by default).
    pub restart_reference: bool,
    /// Whether the root restart's reduced-cost fixing repeats until it fixes nothing new: after
    /// each round the root LP is solved again over the bounds found, and its own duals fix again.
    /// A degenerate root LP certifies only one of its dual solutions' fixings; the re-solve's
    /// solution certifies others ([`redcost`]). Default **off** until the MILP gate decides.
    pub restart_rcf_until_stable: bool,
    /// Whether the root restart may fire where the search's bound leaves no lattice value
    /// better than the incumbent but the one next below it, so that only a point at that value
    /// is missing. Off, the search keeps its tree there. Read only on an objective with a
    /// lattice. Default **on** until the MILP gate decides.
    pub restart_point_missing: bool,
    /// Whether a restarted search may restart again before it finds an incumbent better than
    /// the one it started from. Default **on** until the MILP gate decides.
    pub restart_same_incumbent: bool,
    /// Restarts per search at most ([`restart::MAX_RESTARTS`] by default).
    pub max_restarts: u32,
    /// Node-LP options. `driver` is forced to [`Driver::Dual`] and `presolve` to
    /// [`PresolveMode::Off`] by the driver (the v1 contract; see the crate docs). Its `callbacks`
    /// are cleared for node LPs: the search reports through [`callbacks`](Self::callbacks).
    pub lp: LpOptions,
    /// Observers and controllers of the search: `on_root`, `on_incumbent`, `on_nodes` (a periodic
    /// snapshot) and `on_search_end`, and `poll_search` on each snapshot. Called on a drain thread,
    /// never on the search's own; empty (the default) starts no thread.
    pub callbacks: crate::lp::Callbacks,
    /// A flag raised from outside the search to stop it, such as by a Ctrl-C handler: the search
    /// reads it where it reads a controller's request to stop, and ends with [`Status::Stopped`]
    /// and its best verified incumbent. `einheit` raises it on Ctrl-C. `None` (the default)
    /// reads nothing.
    pub interrupt: Option<&'static std::sync::atomic::AtomicBool>,
    /// The branching rule, from the plugin registry ([`plugin::brancher`], or
    /// [`BranchingRule::builtin`] for one of einheit's own). `None` (the default) branches with
    /// the entry point's own rule: [`solve`] and [`solve_reported`] use reliability branching on
    /// one pseudocost table the racers share, the rule `einheit mip` runs
    /// ([`settings::default_brancher`]); [`solve_model`] uses most-fractional.
    pub brancher: Option<BranchingRule>,
    /// Primal heuristics from the plugin registry ([`plugin::heuristic`]), each run at the root
    /// as its [`placement`](Heuristic::placement) says and at every
    /// [`node_every`](Heuristic::node_every)-th node a racer solves, with the incumbent in view.
    /// Every point one proposes is verified on the original model and against every lazy check
    /// before it may become the incumbent.
    pub heuristics: Vec<Heuristic>,
    /// Cut separators from the plugin registry ([`plugin::separator`]), called after einheit's
    /// own in every round of the root's cut loop ([`root_cuts`](Self::root_cuts)), and at every
    /// [`node_every`](Separator::node_every)-th node a racer solves. Their rows go through the
    /// same selection as einheit's own cuts; at a node the selected ones join every racer's
    /// relaxation and the node is solved again. Their validity is trusted: a row a verified point
    /// violates is refused and withdraws the search's claim of a proof, and the solution names
    /// every separator whose rows the search used ([`Solution::trusted`]). A search with a
    /// separator or a lazy check runs on the model as given: no presolve, no symmetry handling,
    /// no restarts.
    pub separators: Vec<Separator>,
    /// Lazy-constraint checks from the plugin registry ([`plugin::lazy`]): constraints the model
    /// leaves out. Every point the search would install as its incumbent is checked by each; the
    /// rows a check adds join every racer's relaxation for the rest of the solve, and a node whose
    /// point they cut off is solved again.
    pub lazy: Vec<Lazy>,
    /// This search's endpoint on the level-2 boundary (searches of the same model on other
    /// machines): its incumbents are published there, and a better one found there is verified
    /// and installed. `None` (the default) is a search on its own.
    pub level2: Option<std::sync::Arc<dyn level2::Level2>>,
    /// Run the search on the presolved model: einheit-lp's presolve in its MIP mode
    /// ([`DefaultPresolve::mip_mode`](crate::lp::presolve::DefaultPresolve::mip_mode)), which
    /// keeps every integer solution. The root LP, cuts, heuristics, branching and every node LP
    /// work on the reduced model. A candidate incumbent is postsolved through the reduction log
    /// and verified on the original model; one that fails is rejected and counted
    /// ([`Solution::postsolve_rejects`]), never installed, and a node whose point it was is
    /// left unresolved, so no proof is claimed past it. A search that ends without a proof after
    /// such a reject searches the model as given again, without presolve, on the budget left; its
    /// solution reports no presolve ([`Solution::presolved`] is `None`). Not applied to a model
    /// with indicators
    /// ([`solve_model`]), whose slack columns the MIP mode could substitute away. Default **on**,
    /// together with [`fix_propagate_backtrack`](Self::fix_propagate_backtrack) (ADR 0142, presolve runs by
    /// default with fix-and-propagate backtracking).
    pub presolve: bool,
    /// Run the presolve's pairwise dominated-column rule in the MIP mode
    /// ([`DefaultPresolve::dominated_pairs`](crate::lp::presolve::DefaultPresolve::dominated_pairs)):
    /// a column another column dominates is fixed where the dominator's bound in the moving
    /// direction is infinite or implied by one row. Read only with [`presolve`](Self::presolve)
    /// on. Default **on** (ADR 0184, the pairwise dominated-column rule runs by default).
    pub presolve_dominated_pairs: bool,
    /// The presolve's substitution keeps its row where the pivot is not implied free
    /// ([`FillRules::keep_row`](crate::lp::presolve::FillRules::keep_row)): a continuous column
    /// is substituted out of an equation and the row stays as the bound its box puts on the rest.
    /// Read only with [`presolve`](Self::presolve) on. Default **on** (ADR 0305, presolve
    /// substitution keeps its row by default); its guards are the field's, not fitted.
    pub presolve_keep_row: bool,
    /// **Clique strengthening** before the root LP ([`clique::strengthen`]): each set-packing row
    /// the merged clique table holds in a larger clique is rewritten as that clique, the
    /// set-packing rows a written clique or a set-partitioning row implies are dropped, and the
    /// literals a set-partitioning row's clique reaches past the row are fixed to 0. Only the
    /// first search rewrites: a restarted search's probing rounds read the model the restart
    /// left. Default **off**.
    pub clique_strengthening: bool,
    /// With [`clique_strengthening`](Self::clique_strengthening), keep the rewritten model only
    /// when its root LP bound is above the original's: when the rewrite fires, the original's
    /// root LP is solved too, warm-started from the rewritten one's basis (the two have the same
    /// rows and columns), and the search goes on from the original's when the bounds are equal.
    /// The rewrite's longer rows then cost no node LP on a root it does not move. Default
    /// **off**.
    pub clique_strengthening_moved: bool,
    /// Before the search, prove the model infeasible from its equations modulo 2 when they
    /// contradict each other ([`parity`]): Gaussian elimination over GF(2) on the congruences of
    /// the equations whose columns and data are all integer. A proof ends the solve `infeasible`
    /// with no LP solved; anything else leaves the search unchanged. Default **on**; `false`
    /// skips it. [`Solution::parity`] reports what it found.
    pub parity: bool,
    /// Before the search, probe the binaries ([`probing`]): fix each to 0 and to 1 in turn,
    /// propagate the rows from each, fix a binary whose one side is impossible, and keep the union
    /// of the two sides' bounds on every other column. The search starts from the tightened
    /// bounds; incumbents are still verified on the model as given. Default **off** until the
    /// MILP gate decides. [`Solution::probing`] reports what it found.
    pub probing: bool,
    /// Probing's work budget ([`probing::ProbeBudget`]): the per-side and total passes, and the
    /// probes in a row that may find nothing before it stops. The search's probe sides spend
    /// [`SEARCH_SIDE_PASSES`] passes (ADR 0280, probing's lift rounds with ten passes a probe side
    /// are on by default); the total and the stall are provisional, not fitted.
    pub probing_budget: probing::ProbeBudget,
    /// **Probing races the root** ([`probing::probe_until`]): instead of probing before the
    /// search, one racer probes every binary while the lead solves the root, and joins the search
    /// when it is done. The lead takes what probing found at its next checkpoint: after the root
    /// LP, before the tree, and at every node it pops. Bounds that fix a
    /// [`probing_restart_min_fixed_share`](Self::probing_restart_min_fixed_share) of the free integer columns restart
    /// the search on them; other bounds become global bounds every node applies; a proof of infeasibility ends
    /// the search. Probing stops when the search ends first, so it costs a search that does not
    /// need it one racer while it runs. With one racer it probes before the search, as
    /// [`probing`](Self::probing) does. Default **on** (ADR 0150, probing races the root by
    /// default); `false` searches without probing unless [`probing`](Self::probing) is on.
    pub probing_race: bool,
    /// **The heuristics queue**: costly primal heuristics stop blocking the race. Each heuristic
    /// has a placement ([`plugin::Placement`]). The inline ones (fix-and-propagate, and plugin
    /// heuristics by default) run on the lead after the root's cut loop, as without the queue.
    /// The deferred ones (the pump, the dive, the sub-MIP) run beside the racers, on the time
    /// [`heuristic_queue_time`](Self::heuristic_queue_time) names: the lead promotes the root's point and starts the
    /// tree. Racers promote the node they just solved when the queue is empty, so promotion never
    /// waits and whoever takes the points paces it, and the sub-MIP runs from each such point.
    /// Points found reach the racers as incumbents, which they pull. With one racer there is no
    /// queue, and every heuristic runs inline. Default **on** (ADR 0194, the heuristics queue runs
    /// on a worker thread by default); `false` runs every heuristic inline.
    pub heuristic_queue: bool,
    /// Where the heuristics queue's work gets its time ([`HeurTime`]): a worker thread taken from
    /// the racers ([`HeurTime::Thread`], the default under ADR 0194, the heuristics queue runs on
    /// a worker thread by default), or the racers' idle time ([`HeurTime::Idle`]). Read only with
    /// [`heuristic_queue`](Self::heuristic_queue).
    pub heuristic_queue_time: HeurTime,
    /// **Feasibility jump** ([`fj`]): the heuristics worker searches for a first point by
    /// weighted local search from the moment the search starts, beside the root LP, while no
    /// incumbent exists. Runs only on a worker of its own ([`HeurTime::Thread`]). Default **on**
    /// (ADR 0195, feasibility jump searches for a first point on the heuristics worker); `false`
    /// leaves the worker to the queue's points alone.
    pub feasibility_jump: bool,
    /// **Parallel tempering** ([`tempering`]): on a pure-binary model the heuristics worker,
    /// after feasibility jump, samples points at several constraint penalties at once and offers
    /// every feasible point that beats the best it has seen. Runs only on a worker of its own
    /// ([`HeurTime::Thread`]). Default **off**.
    pub tempering: bool,
    /// Parallel tempering's knobs ([`tempering::TemperingParams`]), the `temperature`, `penalty`
    /// and `passes` settings of the `tempering` item under `mip.heuristics.tempering`.
    pub tempering_params: tempering::TemperingParams,
    /// **Crossover** from a solution pool: the heuristics worker keeps the last few incumbents
    /// the search replaced, and after each point it takes, runs a sub-MIP that fixes the integer
    /// columns on which the incumbent and one pooled point agree. Default **on** (ADR 0198,
    /// crossover from a pool of replaced incumbents runs on the heuristics worker).
    pub crossover: bool,
    /// **Mutation** (Rothberg 2007): on the heuristics worker, after a job whose sub-MIP and
    /// crossover found no better point, a sub-MIP over a random share of the integer columns
    /// fixed at the incumbent's values ([`submip::mutation`]), the share crossover fixes at most
    /// ([`submip::MAX_FIXED_SHARE`]). Each run draws another neighbourhood. Default **on**
    /// (ADR 0276, the mutation neighbourhood is on by default: it narrows the primal gap on the
    /// seats the search caps on).
    pub mutation: bool,
    /// With [`mutation`](Self::mutation), a restarted search that has installed no incumbent of
    /// its own mutates the one it carries ([`restart_reference`](Self::restart_reference)), as
    /// its RINS centres on it. Off, the mutation waits for the restarted search's first
    /// incumbent. Default **on** (ADR 0298, the mutation widens its neighbourhood), with
    /// [`mutation_adaptive`](Self::mutation_adaptive) and
    /// [`mutation_root_stalls`](Self::mutation_root_stalls).
    pub mutation_carried: bool,
    /// The root's heuristics job also mutates the incumbent ([`mutation`](Self::mutation)),
    /// round after round while a round finds a better point. Default **off**.
    pub mutation_root: bool,
    /// With [`mutation`](Self::mutation), the share of the integer columns the mutation fixes
    /// adapts from one neighbourhood to the next, as in the published method (Rothberg 2007;
    /// adaptive large neighbourhood search, Hendel 2022): a neighbourhood searched to the end
    /// without a better point fixes [`submip::MUTATION_STEP`] less next time, down to
    /// [`submip::MUTATION_FLOOR`]; one the budget ran out on fixes that much more, up to
    /// [`submip::MUTATION_CEILING`]. It starts at [`submip::MAX_FIXED_SHARE`]. Off, every
    /// mutation fixes that share. Default **on** (ADR 0298, the mutation widens its
    /// neighbourhood).
    pub mutation_adaptive: bool,
    /// With [`mutation`](Self::mutation), the mutation sub-MIP's root cut loop runs through this
    /// many stalled rounds, any rise of the bound counting as progress, up to
    /// [`submip::MUTATION_ROOT_ROUNDS`] rounds; `0` keeps the search's own stop rule. A
    /// neighbourhood that holds a better point can need a long climb of its root bound before
    /// RENS or the tree finds the point, as on neos-3118745-obra. Default **10** (ADR 0298, the
    /// mutation widens its neighbourhood).
    pub mutation_root_stalls: u32,
    /// A restarted search keeps the solution pool of the search it restarts, its points carried
    /// to the restarted model as the incumbent is ([`restart_reference`](Self::restart_reference)),
    /// and until it installs an incumbent of its own crossover pairs them with the incumbent it
    /// carries. Off, the restarted search starts with an empty pool. Default **off** until the
    /// MILP gate decides.
    pub restart_pool: bool,
    /// **The neighbourhood rotation** of the heuristics worker's node jobs: each job searches one
    /// neighbourhood, chosen by the worker's record of each neighbourhood's success — every other job
    /// RINS while RINS succeeds about as often as the others, and otherwise the best upper
    /// confidence bound between RINS and the mutation of the incumbent; crossover runs after
    /// every job either way. Without it every job runs RINS (or RENS), then crossover, then
    /// [`mutation`](Self::mutation) when on.
    /// Default **off** until the MILP gate decides.
    pub lns_rotate: bool,
    /// **Proximity search** ([`submip::proximity`]): when a sub-MIP on the heuristics worker finds
    /// no point and an incumbent exists, the worker searches the whole model for a better point
    /// nearest the incumbent, and again from each point it finds, within one sub-MIP time budget.
    /// Default off until the MILP gate decides.
    pub proximity: bool,
    /// **Feasible rounding** ([`fra`]): at the root, on the heuristics worker, one LP over the
    /// relaxation's enlarged inner parallel set, warm from the root's basis, whose optimum rounds
    /// to a feasible point on a granular model. Default **off**.
    pub feasible_rounding: bool,
    /// With [`feasible_rounding`](Self::feasible_rounding), a model whose integer equalities empty
    /// the inner parallel set is reduced first ([`fra_eq`], Neumann & Stein 2023: Gauss–Jordan
    /// through continuous columns, the Hermite normal form's kernel basis for the rest) and rounded
    /// in the reduced space. Default **off**.
    pub feasible_rounding_equalities: bool,
    /// **Local-MIP** ([`local_mip`]): on the heuristics worker, once per new incumbent before
    /// its next queued point, an objective-driven local search from the incumbent with no LP
    /// (Lin, Zou & Cai 2024): tight, breakthrough, flip and lift moves scored on weighted rows
    /// and a weighted objective. Before feasibility jump it runs once from every column's bound
    /// nearest zero. Default **on**.
    pub local_mip: bool,
    /// With [`local_mip`](Self::local_mip), the search scores its moves on the rows alone until
    /// it holds a point that meets every row, and adds the objective's term from then on, as
    /// the published method does. Off, the objective's weight counts from the start. Default
    /// **on** (ADR 0286, Local-MIP scores the rows alone before its first point by default).
    pub local_mip_feasible_first: bool,
    /// With [`local_mip`](Self::local_mip), the escape step at a local optimum forbids only the
    /// reverse of the move just taken, as the published method does, instead of every column's
    /// tabu, so the search always moves when a candidate exists. Default **off**.
    pub local_mip_escape_last: bool,
    /// With [`local_mip`](Self::local_mip), the walk the search takes: the default one,
    /// Local-MIP 2.0's, or the one its start chooses ([`local_mip::Walk`]). Default
    /// [`local_mip::Walk::ByStart`] (ADR 0302, Local-MIP chooses its walk by its start).
    pub local_mip_walk: local_mip::Walk,
    /// With [`local_mip`](Self::local_mip), the work the search from every column's bound
    /// nearest zero may spend since it last improved, in passes over the nonzeros. Searches from
    /// an incumbent keep [`local_mip::STALL_PASSES`]. Default [`local_mip::FIRST_SEARCH_PASSES`],
    /// the first search's whole budget, so it runs until its budget (ADR 0297, the first
    /// Local-MIP search runs until its budget by default; ADR 0299, Local-MIP takes the published
    /// walk by default).
    pub local_mip_first_stall_passes: f64,
    /// With [`local_mip`](Self::local_mip), the work the search from every column's bound
    /// nearest zero may spend in all and before its first feasible point, in passes over the
    /// nonzeros. Searches from an incumbent keep [`local_mip::PASSES`]. `None` keeps
    /// [`local_mip::PASSES`] and [`local_mip::FIRST_PASSES`]. Default
    /// [`local_mip::FIRST_SEARCH_PASSES`] (ADR 0299, Local-MIP takes the published walk by
    /// default).
    pub local_mip_first_search_passes: Option<f64>,
    /// Before the search, find the model's symmetries and add Schreier–Sims cuts ([`symmetry`]):
    /// for a leader column and its orbit, `x_leader ≥ x_j` on every other member, down a chain of
    /// stabilizers. Where a row forbids a member and its leader at 1 together, the member is fixed
    /// to 0 instead. Every orbit of feasible points keeps a member, at the same objective, so the
    /// optimum value does not change; which optimal point is returned may. Incumbents are still
    /// verified on the model as given. Default **on**. A search with a lazy-constraint check or a
    /// plugin separator runs without it, because a constraint the model leaves out need not be
    /// symmetric. [`Solution::symmetry`] reports what it found.
    pub symmetry: bool,
    /// With [`symmetry`](Self::symmetry): generators that swap the columns of a matrix whole,
    /// row by row, form a full orbitope, and its packing rows are kept sorted (columns
    /// lexicographically decreasing) in place of Schreier–Sims cuts. Node propagation fixes what
    /// the order implies at every node below the root ([`orbitope`]), and the heuristics search
    /// the model with the order's triangle of zeros fixed; the model the root solves, cuts and
    /// probes keeps those columns free. Without node propagation
    /// ([`propagation`](Self::propagation)) the component stays in the chain. Default **on** under
    /// `symmetry`.
    pub symmetry_orbitopes: bool,
    /// With [`symmetry`](Self::symmetry), handle the generators no orbitope takes by
    /// **lexicographic reduction** at the nodes ([`lexred`]) instead of Schreier–Sims cuts at the
    /// root: a propagation keeping only the points lexicographically at least their image under
    /// each generator, compared in the permutation's column order (`Static`) or in the order the
    /// path branched (`Dynamic`). `None` keeps the Schreier–Sims cuts. Default **off**.
    // Default off until the MILP gate decides (lever-promotion protocol).
    pub symmetry_lexred: Option<lexred::LexOrder>,
    /// With [`symmetry`](Self::symmetry), handle the generators no orbitope takes by **orbital
    /// fixing** at the nodes ([`orbital`]) instead of Schreier–Sims cuts at the root: at each
    /// node, every orbit of the stabiliser of the path's 1-branchings that holds a 0-branching
    /// is fixed to 0 (Ostrowski et al. 2011). Which of the two handles a component is read at
    /// the root: the cuts where they move the root LP's bound, orbital fixing where they do not.
    /// [`symmetry_lexred`](Self::symmetry_lexred) wins when both are set. Default **on**.
    pub symmetry_orbital: bool,
    /// With [`symmetry_orbital`](Self::symmetry_orbital), the orbits at a node whose 1-branchings
    /// are all binaries also read the original generators that map those columns onto themselves
    /// as a set: elements of the setwise stabiliser the pointwise one leaves out, whose orbits
    /// fix more (Ostrowski et al. 2011, Theorem 3). Default **on** (ADR 0287, orbital fixing
    /// reads the generators that keep the path's 1-branchings as a set).
    pub symmetry_orbital_setwise: bool,
    /// With [`symmetry`](Self::symmetry), generators that move a column that is not binary (a
    /// continuous or general integer column, as the swaps of interchangeable blocks that each
    /// carry a load do) get a Schreier–Sims chain whose leaders are those columns: the cuts
    /// order them and no binary is cut. Those generators go to no other handling. Default
    /// **on**. Off, the generators are handled as if they moved binaries only.
    pub symmetry_leaders_not_binary: bool,
    /// Whether [`symmetry_leaders_not_binary`](Self::symmetry_leaders_not_binary) applies to a
    /// model with an objective. Off, the chain over those columns is built only on a model
    /// whose objective is zero, where no pseudocost tells two columns apart and the cuts are
    /// what orders the search; on a model with an objective those generators are handled as if
    /// they moved binaries only, which leaves them to orbital fixing. Default **off** (ADR 0277, conflict analysis beside orbital fixing is on by default):
    /// on a model with an objective, orbital fixing handles them.
    pub symmetry_leaders_with_objective: bool,
    /// Find the continuous columns that are implied integers ([`implied`]; Achterberg et al.
    /// 2020) and count them as integers in the objective lattice of the prune rule
    /// ([`PruneRule::with_implied_integers`]): a model whose objective is integral only through
    /// such columns is pruned one lattice step below the incumbent, as a model with an
    /// all-integer objective is. The optimum does not change. Default **on**.
    /// [`Solution::implied_integers`] and [`Solution::objective_lattice`] report what was found.
    pub implied_integers: bool,
    /// Before the search, after probing and symmetry handling, shrink the coefficients of integer
    /// columns in every row with one finite side down to the row's excess over its side
    /// ([`strengthen`], Savelsbergh 1994): the integer points stay, the LP relaxation shrinks,
    /// and a big-M row loses its slack. Default **on**.
    pub coefficient_strengthening: bool,
    /// Rounds before the search on what probing's two sides derived
    /// ([`ImpliedStrengthening`], `mip.presolve.implied_strengthening`): probing on every binary,
    /// then by mode the binaries both sides fix to opposite values substituted out as equal to the
    /// probed binary or its complement (equations a presolve carries in its postsolve), and
    /// one-sided rows' coefficients tightened by the rows' maximum activities under the bounds
    /// probing established ([`strengthen::strengthen`]) and by what each side implied
    /// ([`strengthen::strengthen_implied`]); round after round until a round changes nothing or
    /// [`strengthen::IMPLIED_ROUNDS`] ran. The rounds run where the model already holds a
    /// probe's result: in a search the root restart ([`restart`](Self::restart),
    /// [`restart_min_fixed_share`](Self::restart_min_fixed_share)) started on the racing probe's bounds, or in the
    /// first search when [`probing`](Self::probing) asks for probing before it. A search that
    /// substituted equivalences out does not restart again. Default **`Lift`** (ADR 0280,
    /// probing's lift rounds with ten passes a probe side are on by default).
    pub implied_strengthening: ImpliedStrengthening,
    /// The probing of [`implied_strengthening`](Self::implied_strengthening)'s rounds runs on every
    /// thread of the search's budget ([`racers`](Self::racers)): each thread probes a share of the
    /// binaries from the round's bounds, and their bounds, conflicts and implications are joined
    /// ([`probing::probe_recording_parallel_until`]). The rounds run before any racer starts, so
    /// those threads are otherwise idle. A thread sees only its own probes' fixings, so a round
    /// may establish less than the serial pass, and the rounds repeat until one finds nothing.
    /// Default **on** (ADR 0295, the probing rounds probe on every thread).
    pub implied_parallel: bool,
    /// After presolve, set every binary that a dual argument lets follow a switch equal to it
    /// ([`dual_agg`]): a binary whose one up-lock is a row `Σ a x − a_z z ≤ 0` that `z = 0` closes
    /// and `z = 1` can never bind, and whose cost never rewards it at 0. The equations are
    /// presolved away. Default **on** (ADR 0206, dual aggregation sets gated binaries equal to
    /// their switch after presolve).
    pub dual_aggregation: bool,
    /// With one racer, run the heuristics worker's work on the racer itself, as there is no
    /// queue: feasibility jump once before the first node, then, before each next node, the
    /// deferred root heuristics from the root's point and a sub-MIP and crossover from a node LP
    /// point kept at branching. A search run as a heuristic inside
    /// another runs none of them. Default **on**
    /// (ADR 0207, a one-racer search runs the worker's heuristics itself): a one-racer solve
    /// otherwise runs no sub-MIP and no crossover at all.
    pub heuristic_queue_one_racer: bool,
    /// How many node jobs the heuristics queue holds. `1` is a single slot: a racer's point is
    /// dropped while another waits. Above `1` the queue keeps its most valuable jobs: a racer
    /// never blocks on it, and a full queue drops its least valuable job, or the new one when it
    /// is worth no more. The root's job keeps a slot of its own either way. Default `64` (ADR
    /// 0240, the heuristics queue sorted by value and its worker pool are on by default).
    pub heuristic_queue_capacity: usize,
    /// Gate the node jobs by their yield: a racer posts its node's point only while the node
    /// jobs run so far number fewer than this many per incumbent they installed, plus this many.
    /// After that many jobs that found nothing posting stops, and each job that installs an
    /// incumbent lets as many more through. `0` (the default) gates nothing. The root's job is
    /// never gated. Provisional, not fitted.
    pub heuristic_queue_post_yield: usize,
    /// Post no node job while the last one found nothing against the incumbent there is now: a
    /// sub-MIP around an unchanged incumbent that just missed is not tried again until the
    /// incumbent moves. Without an incumbent every node job is posted. Default **off**.
    pub heuristic_queue_post_novelty: bool,
    /// Post a node job only from a node whose bound lies in the better half of the gap between
    /// the racer's best open bound and the incumbent: points near the frontier's best, where a
    /// neighbourhood is likeliest to hold a better point. Without an incumbent every node job is
    /// posted. Default **off**.
    pub heuristic_queue_post_promise: bool,
    /// A racer posts its node's point only while the heuristics queue holds fewer than this many
    /// jobs, read with one atomic load before the point is copied: posting follows the demand
    /// instead of every branching. `0` (the default) is 1, posting into an empty queue only, as the
    /// single slot does, or with the worker pool the workers waiting for work that no pooled node
    /// is coming for (at least 1): a free worker is what makes a node worth posting.
    pub heuristic_queue_post_below: usize,
    /// The heuristics worker pool: with a job queue ([`Options::heuristic_queue_capacity`] above 1),
    /// no thread is a dedicated worker. [`Options::heuristic_workers`] threads work the queue
    /// for good, and up to [`Options::jumpers`] racers jump to it while it
    /// holds its high band and back once it falls to its low band, so racers never change jobs
    /// otherwise and at least one always searches. A racer waiting for a node takes the root's
    /// job (and node jobs with [`Options::heuristic_pool_waiting`]), and the first one runs the start
    /// heuristics (feasibility jump, tempering) and stays as a worker. Default **on** (ADR 0240, the
    /// heuristics queue sorted by value and its worker pool are on by default).
    pub heuristic_pool: bool,
    /// Seconds between a racer's checks of the pool. Provisional, not fitted.
    pub heuristic_pool_poll_secs: f64,
    /// The queue's length, as a share of its capacity, at which a jumper leaves its tree for the
    /// queue. Provisional, not fitted.
    pub heuristic_pool_jump_high: f64,
    /// The queue's length, as a share of its capacity, at which a jumper goes back to the tree.
    /// Provisional, not fitted.
    pub heuristic_pool_jump_low: f64,
    /// The least chance of finding a better point, by the queue's value, at which a racer posts
    /// a node job to the queue sorted by value; a job below it is not built. 0, every job posted:
    /// on the synthetic tuning corpus no floor tried read below none.
    pub heuristic_queue_post_min_value: f64,
    /// In the pool, whether a racer waiting for a node also takes the queue's node jobs: on (the
    /// default), a worker without a node is a heuristics worker, never idle. Off, a waiting racer
    /// takes only the root's job and the start work, and node jobs go to the pool's members.
    /// Between jobs it checks the node pool first. Provisional, not fitted.
    pub heuristic_pool_waiting: bool,
    /// The heuristics' time budget: the share of the racers' time on the tree that each heuristic
    /// beside it may spend, scaled by its success. It covers the sub-MIP the node jobs run,
    /// Local-MIP from a new incumbent, and every plugin heuristic that runs at nodes; a racer posts
    /// a node job only while the sub-MIP's share allows one, and a job the share no longer allows
    /// is dropped. Work at the root is not charged. `0` (the default) budgets nothing.
    /// Provisional, not fitted.
    pub heuristic_budget_share: f64,
    /// The heuristics' time budget of a one-racer search that runs the queue's work itself
    /// ([`heuristic_queue_one_racer`](Self::heuristic_queue_one_racer)), used while
    /// [`heuristic_budget_share`](Self::heuristic_budget_share) is `0`: the share of the racer's
    /// time on the tree that each heuristic may spend, scaled by its success as that budget is.
    /// With several racers the heuristics workers bound the queue's share by their number; a lone
    /// racer has no worker, so without a budget each node's job runs before the next node and a
    /// sub-MIP that finds nothing can take nearly all of the search's time. `0` budgets nothing.
    /// Default `0.05`, fitted at one racer on synthetic instances by the total wall: shares from
    /// 0.005 to 1 all beat no budget there, and 0.05 beat the shares on either side of it. The
    /// budget is in wall time, so which node jobs run can differ run to run; a one-racer search
    /// that must repeat its tree exactly sets this to `0`.
    pub heuristic_budget_share_one_racer: f64,
    /// The most open nodes a racer leaving the pool takes from the node pool at once, the best
    /// bounds first, so it has work before it next touches the pool. Provisional, not fitted.
    pub heuristic_pool_take: usize,
    /// On a model with indicators ([`solve_model`]), couple each indicator side's slack to its
    /// binary: the row `s ≤ M·(1 − z)` (or `s ≤ M·z` for a side active at 0), with `M` the side's
    /// largest violation over the bounds the model's rows imply (its bounds tightened by
    /// propagating every row once), where that is finite; and, at every node,
    /// `s ≤` the largest violation over the node's box. The relaxation then holds what big-M
    /// would, and tightens with the box. Default **off** until a gate with indicators decides.
    /// [`Solution::indicator_couplings`] counts the coupled sides.
    pub indicator_coupling: bool,
    /// With [`indicator_coupling`](Self::indicator_coupling), write a side whose largest
    /// violation `M` is finite as its big-M row over the model's columns and `z`,
    /// `a·x ≤ hi + M·(1 − z)` or its mirror, with no slack and no coupling row; and a side no
    /// point of the bounds violates as nothing. Only a side with an unbounded `M` keeps its slack
    /// and its node bound. Default **off**: where an indicator's row has one column, its big-M
    /// row is a variable bound, and the root cut loop's aggregated c-MIR spends far longer on
    /// such rows than on the slack form.
    pub indicator_big_m_rows: bool,
    /// With [`root_cuts`](Self::root_cuts), on a model with indicators ([`solve_model`]), also
    /// separate hull cuts for every indicator side in the root loop ([`cuts::indicator`]): the
    /// most violated member of the side's convex-hull family over the root model's bounds, which
    /// includes the tightest big-M row and is stronger wherever the side has more than one term.
    /// Default **off** until a gate with indicators decides. [`Solution::root_cuts_indicator`]
    /// counts them.
    pub indicator_cuts: bool,
    /// With [`root_cuts`](Self::root_cuts), build the model's **clique table** ([`clique`]) —
    /// cliques of binary literals from its set-packing, set-partitioning, two-literal and
    /// implication rows, merged into larger ones — and separate clique cuts over it in the root
    /// loop ([`cuts::clique`]). With [`probing`](Self::probing), the pairs of literals probing
    /// proves conflicting join the table too ([`probing::probe_conflicts`]). Default **off**.
    /// [`Solution::root_cuts_clique`] counts the cuts, [`Solution::clique_table`] describes the
    /// table.
    // With [`root_cuts`](Self::root_cuts), build the model's **clique table** ([`clique`]) —
    // cliques of binary literals from its set-packing, set-partitioning, two-literal and
    // implication rows, merged into larger ones — and separate clique cuts over it in the root
    // loop ([`cuts::clique`]). With [`probing`](Self::probing), the pairs of literals probing
    // proves conflicting join the table too ([`probing::probe_conflicts`]). Default **off** until the MILP gate decides (lever-promotion
    // protocol). [`Solution::root_cuts_clique`] counts the cuts, [`Solution::clique_table`]
    // describes the table.
    pub clique_cuts: bool,
    /// After presolve, write in as rows the cliques of pairs of rows whose parts over the columns
    /// that are not binaries cancel ([`clique::paired_cliques`]), and presolve again: a pair of
    /// big-M rows that order two continuous columns opposite ways gives the row that lets at most
    /// one of their two binaries be 1. Default **off** until the MILP gate decides.
    /// [`Solution::paired_clique_rows`] counts the rows.
    pub clique_paired_rows: bool,
    /// With [`root_cuts`](Self::root_cuts), also separate **zero-half cuts** from combinations of
    /// the relaxation's rows ([`cuts::zerohalf`]; Caprara & Fischetti 1996). Default **off**.
    /// [`Solution::root_cuts_zerohalf`] counts them.
    // With [`root_cuts`](Self::root_cuts), also separate **zero-half cuts** from combinations of
    // the relaxation's rows ([`cuts::zerohalf`]; Caprara & Fischetti 1996). Default **off** until
    // the MILP gate decides (lever-promotion protocol). [`Solution::root_cuts_zerohalf`]
    // counts them.
    pub zero_half_cuts: bool,
    /// Separate **implied-bound cuts** below the root: the variable bounds the model's rows
    /// imply, `x ≤ u₀ + (u₁ − u₀)·y` for a row holding one binary `y`
    /// ([`cuts::implbd::VarBounds`]), offered to the node cut loop
    /// ([`node_cut_every`](Self::node_cut_every)) beside its other families. The root's loops do
    /// not read them. Default **off**.
    pub implied_bound_cuts: bool,
    /// The workers: every thread the search runs on, the racers and the heuristic workers
    /// together ([`Options::crew`]). `None` (the default, `mip.workers=auto`) is the racers and
    /// the default heuristic workers when [`racers`](Self::racers) is a count, and otherwise
    /// [`physical_cores`], one per physical core the process may run on. `Some(1)` is one racer
    /// on the calling thread, which runs the heuristics itself. The search path, and which
    /// optimal point is returned, vary from run to run, with one worker as with more: the
    /// heuristics' budgets read wall time. The optimal value does not vary.
    pub workers: Option<usize>,
    /// The racers: workers that search the tree, each on its own thread. They share the
    /// incumbent, and a racer that runs out of nodes is fed nodes the others donate. More racers
    /// need a branching rule that can be copied for each of them; one that cannot runs alone. A
    /// count, a fraction of the workers, or [`Share::Auto`] (the default): the workers the
    /// heuristic workers leave.
    pub racers: Share,
    /// The heuristic workers: workers that run the heuristics queue for good
    /// ([`heuristic_queue`](Self::heuristic_queue)). A count, a fraction of the workers, or
    /// [`Share::Auto`] (the default): the workers the racers leave when the racers are given,
    /// and otherwise one while the queue runs on threads of its own (none with one worker, with
    /// the queue off, or with the queue in the racers' idle time). The default of one is
    /// provisional, not fitted.
    pub heuristic_workers: Share,
    /// The jumpers: racers that may leave the tree for the heuristics queue while it holds its
    /// high band and come back once it falls to its low band
    /// ([`heuristic_pool_jump_high`](Self::heuristic_pool_jump_high),
    /// [`heuristic_pool_jump_low`](Self::heuristic_pool_jump_low)). A count, a fraction of the
    /// racers, or [`Share::Auto`] (the default), none: on the synthetic tuning corpus a jumper
    /// cost the tree more than its jobs returned. They need the worker pool
    /// ([`heuristic_pool`](Self::heuristic_pool)), and one racer always stays on the tree.
    pub jumpers: Share,
}

/// What the closed-root loop and phase read in the shipped root cut loop to decide whether they
/// run ([`Options::closed_root_trigger`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClosedRootTrigger {
    /// The loop's first round left the bound where the root LP had it: the shipped families
    /// raised nothing on this root.
    FirstRound,
    /// The loop ended on its stall rounds, wherever its bound stands: the shipped families have
    /// no more to give, and the closed shape's families take over.
    Stalled,
    /// The first round left the bound unmoved, as under [`ClosedRootTrigger::FirstRound`]; and
    /// after a loop that moved the bound and then ended on its stall rounds, the closed-root
    /// loop runs one round to ask whether its families have a backlog on this root. A round that
    /// accepts the full per-round cap says they do: the loop goes on, on a streak of stalled
    /// rounds of its own ([`Options::closed_root_capped_stall_rounds`]), and its relaxation is kept
    /// when it moved the bound. A first round
    /// below the cap drops the loop and leaves the root as the shipped loop had it. The phase
    /// keeps the first-round condition.
    Capped,
    /// The first round left the bound unmoved, as under [`ClosedRootTrigger::FirstRound`]; or
    /// the loop ended on its stall rounds with the root bound on the objective's lattice
    /// ([`prune::PruneRule`]) at least one step below the incumbent: the bound cannot rise at all
    /// without rising a whole step, which prunes every node the step covers. The phase keeps the
    /// first-round condition. The default (ADR 0281, the closed-root loop also runs after a
    /// stall on a lattice bound).
    #[default]
    Lattice,
}

impl ClosedRootTrigger {
    /// The lowercase token the settings take and `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ClosedRootTrigger::FirstRound => "first-round",
            ClosedRootTrigger::Stalled => "stalled",
            ClosedRootTrigger::Capped => "capped",
            ClosedRootTrigger::Lattice => "lattice",
        }
    }
}

/// The stop rule of the restarted root's cut loop after a closed-root loop that followed a
/// shipped loop which had moved the bound ([`Options::closed_root_restart_stop`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClosedRootRestart {
    /// No bound tail-off, as after a closed loop behind an unmoved first round.
    Open,
    /// The shipped loop's own tail-off and stall count. The default.
    #[default]
    Shipped,
}

impl ClosedRootRestart {
    /// The lowercase token the settings take.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ClosedRootRestart::Open => "open",
            ClosedRootRestart::Shipped => "shipped",
        }
    }
}

/// When the root restart may fire once the tree has run for longer than the solve's first root
/// took ([`Options::restart_late`]). A restart discards the tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RestartLate {
    /// At every better incumbent, however far the tree has come.
    #[default]
    Always,
    /// Only while the tree has not moved the bound above its root's: such a tree has nothing of
    /// the dual side to lose.
    Flat,
    /// Never: a restart is the root's decision alone.
    Never,
}

impl RestartLate {
    /// The lowercase token the settings take.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            RestartLate::Always => "always",
            RestartLate::Flat => "flat",
            RestartLate::Never => "never",
        }
    }
}

/// The method the root LP is solved by ([`Options::root_lp`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RootLp {
    /// The dual simplex from a cold start, the method every node LP runs.
    Dual,
    /// The interior-point method, crossed over to an optimal basis
    /// ([`crate::lp::ipm`]); the dual simplex takes over wherever the interior phase fails.
    Ipm,
    /// Both raced: the interior-point method on a thread of its own beside the dual simplex, and
    /// the first to reach the optimum is the root; the other is called off. The default.
    #[default]
    Race,
}

/// What the spill did ([`Options::spill`]): racers' donations under memory pressure and the
/// shared pool's disk, summed over the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpillReport {
    /// Open nodes racers gave to the shared pool in batches under memory pressure.
    pub spilled: u64,
    /// Open nodes racers took back from batches into their trees.
    pub read_back: u64,
    /// Open nodes a better incumbent pruned, unread in the pool or as a batch was taken in.
    pub pruned: u64,
    /// Batches the pool wrote to disk.
    pub segments: u64,
    /// Bytes the pool wrote to disk.
    pub bytes: u64,
    /// The most open nodes the pool held in batches at once.
    pub peak_nodes: u64,
    /// Batches racers gave to the pool under memory pressure.
    pub handed: u64,
    /// Donations the pool refused because its disk was behind; the racer kept those nodes and
    /// went on searching.
    pub refused: u64,
    /// Batches a racer split in halves because the system refused the buffer for their bytes;
    /// the halves were donated in their place.
    pub split: u64,
    /// Writes or reads that failed. A failed write keeps its nodes in memory; a failed read
    /// stops the search at the memory limit, since its nodes cannot be searched.
    pub errors: u64,
}

impl From<spill::SpillStats> for SpillReport {
    fn from(s: spill::SpillStats) -> Self {
        SpillReport {
            spilled: s.spilled,
            read_back: s.read_back,
            pruned: s.pruned,
            segments: s.segments,
            bytes: s.bytes,
            peak_nodes: s.peak_nodes,
            handed: s.handed,
            refused: s.refused,
            split: s.split,
            errors: s.errors,
        }
    }
}

/// What the interior-point method did on the root LP ([`RootLp::Ipm`]).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RootIpm {
    /// Interior-point iterations.
    pub iters: u32,
    /// Whether the interior phase reached its tolerance.
    pub converged: bool,
    /// Whether the dual simplex took over from scratch.
    pub fell_back: bool,
    /// The linear system the steps were solved through, `normal`, `augmented` or `column` (empty
    /// when the method did not run).
    pub system: &'static str,
    /// Wall seconds of the analysis, the iterations, and the crossover.
    pub analyze_secs: f64,
    pub iterate_secs: f64,
    pub crossover_secs: f64,
    /// Simplex iterations of the crossover's cleanup.
    pub crossover_iters: u64,
}

impl RootIpm {
    fn of(r: &crate::lp::ipm::IpmReport) -> Self {
        RootIpm {
            iters: r.iters,
            converged: r.converged,
            fell_back: r.fell_back,
            system: r.system,
            analyze_secs: r.analyze_secs,
            iterate_secs: r.iterate_secs,
            crossover_secs: r.crossover_secs,
            crossover_iters: r.crossover_iters,
        }
    }
}

impl Default for Options {
    fn default() -> Self {
        Options {
            time_limit: None,
            node_limit: None,
            memory_limit: None,
            spill: true,
            exchange_interval_secs: 0.0,
            exchange_batch: 16,
            spill_dir: None,
            spill_disk_limit_mib: None,
            mip_gap: 0.0,
            pumps: vec![fp::PumpConfig::shipped()],
            int_tol: 1e-6,
            feas_tol: 1e-6,
            dive: false,
            fix_propagate: true,
            sub_mip: false,
            sub_mip_adaptive: false,
            sub_mip_time_share: submip::TIME_SHARE,
            closed_root: false,
            closed_root_ladder: true,
            closed_root_loop: true,
            closed_root_trigger: ClosedRootTrigger::Lattice,
            closed_root_capped_stall_rounds: 10,
            closed_root_unmoved_stall_rounds: 0,
            closed_root_needs_incumbent: false,
            closed_root_lattice_first_round: true,
            closed_root_floor_secs: 0.0,
            closed_root_restart_stop: ClosedRootRestart::Shipped,
            probing_cutoff: true,
            probing_cutoff_fixings: true,
            fix_propagate_flips: fixprop::MAX_FLIPS,
            fix_propagate_backtrack: true,
            fix_propagate_repair: false,
            fix_propagate_before_cuts: false,
            root_lp: RootLp::Race,
            root_ipm_head_start_secs: 1.0,
            root_lp_yields: true,
            probing_both_orders: true,
            restart_probe_again: false,
            root_cuts: true,
            root_cut_stops: cuts::RootCutStops::default(),
            root_cut_freeze: cuts::Freeze::Dual,
            root_cut_per_round: cuts::ManagerParams::default().max_per_round,
            cmir_cuts: true,
            gmi_cuts: true,
            gmi_bases: 0,
            gmi_rounds: None,
            node_cut_every: 3,
            node_cut_rounds: 3,
            node_cut_rows_share: 1.0,
            node_cut_age: 4000,
            root_cut_age: 0,
            root_tree_early: true,
            root_cut_parallel: true,
            root_heuristics_beside_tree: false,
            root_cut_path_age: 0,
            node_cut_backoff: true,
            aggregation_cuts: true,
            cover_cuts: true,
            cover_compete: false,
            cmir_flips: false,
            cover_choice: cuts::CoverChoice::Value,
            aggregation_rules: cuts::AggregationRules::Signed,
            aggregation_max_steps: cuts::MAX_AGGREGATIONS,
            aggregation_cuts_per_path: 1,
            cut_selection: cuts::CutSelection::Efficacy,
            cmir_f0_max: cuts::MirParams::default().cmir_f0_max,
            node_handle: true,
            strong_branching_parallel_root: false,
            propagation: true,
            reduced_cost_fixing: true,
            certified_node_bound: false,
            conflict_analysis: true,
            conflict_shorten: true,
            conflict_resolve: true,
            restart: true,
            restart_min_fixed_share: restart::SHARE,
            probing_restart_min_fixed_share: restart::PROBE_SHARE,
            restart_late: RestartLate::Always,
            restart_min_reduction: 0.0,
            restart_reference: true,
            restart_rcf_until_stable: false,
            restart_point_missing: true,
            restart_same_incumbent: true,
            max_restarts: restart::MAX_RESTARTS,
            lp: LpOptions {
                driver: Driver::Dual,
                presolve: PresolveMode::Off,
                ..LpOptions::default()
            },
            callbacks: crate::lp::Callbacks::new(),
            interrupt: None,
            brancher: None,
            heuristics: Vec::new(),
            separators: Vec::new(),
            lazy: Vec::new(),
            level2: None,
            presolve: true,
            presolve_dominated_pairs: true,
            presolve_keep_row: true,
            clique_strengthening: false,
            clique_strengthening_moved: false,
            parity: true,
            probing: false,
            probing_budget: probing::ProbeBudget {
                side_passes: SEARCH_SIDE_PASSES,
                // Probing keeps and propagates its pairs, and no partition pass runs: on ex10 the
                // binary probe with the pairs finds what the pass did, sooner (ADR 0306, probing propagates its pairs in place of the partition pass).
                pairs: true,
                partition_rows: false,
                ..probing::ProbeBudget::default()
            },
            probing_race: true,
            heuristic_queue: true,
            heuristic_queue_time: HeurTime::Thread,
            feasibility_jump: true,
            tempering: false,
            tempering_params: tempering::TemperingParams::default(),
            crossover: true,
            mutation: true,
            mutation_carried: true,
            mutation_root: false,
            mutation_adaptive: true,
            mutation_root_stalls: 10,
            restart_pool: false,
            lns_rotate: false,
            proximity: false,
            feasible_rounding: false,
            feasible_rounding_equalities: false,
            local_mip: true,
            local_mip_feasible_first: true,
            local_mip_escape_last: false,
            local_mip_walk: local_mip::Walk::ByStart,
            local_mip_first_stall_passes: local_mip::FIRST_SEARCH_PASSES,
            local_mip_first_search_passes: Some(local_mip::FIRST_SEARCH_PASSES),
            symmetry: true,
            symmetry_orbitopes: true,
            symmetry_lexred: None,
            symmetry_orbital: true,
            symmetry_orbital_setwise: true,
            symmetry_leaders_not_binary: true,
            symmetry_leaders_with_objective: false,
            implied_integers: true,
            coefficient_strengthening: true,
            implied_strengthening: ImpliedStrengthening::Lift,
            implied_parallel: true,
            dual_aggregation: true,
            heuristic_queue_one_racer: true,
            heuristic_queue_capacity: 64,
            heuristic_queue_post_yield: 0,
            heuristic_queue_post_novelty: false,
            heuristic_queue_post_promise: false,
            heuristic_queue_post_below: 0,
            heuristic_pool: true,
            heuristic_pool_jump_high: 0.5,
            heuristic_pool_jump_low: 0.125,
            heuristic_queue_post_min_value: 0.0,
            heuristic_pool_waiting: true,
            heuristic_budget_share: 0.0,
            heuristic_budget_share_one_racer: 0.05,
            heuristic_pool_take: 16,
            heuristic_pool_poll_secs: 0.5,
            indicator_coupling: false,
            indicator_big_m_rows: false,
            indicator_cuts: false,
            clique_cuts: false,
            clique_paired_rows: false,
            zero_half_cuts: false,
            implied_bound_cuts: false,
            workers: None,
            racers: Share::Auto,
            heuristic_workers: Share::Auto,
            jumpers: Share::Auto,
        }
    }
}

impl Options {
    /// These options with `rule` as the branching rule ([`brancher`](Self::brancher)).
    #[must_use]
    pub fn with_brancher(mut self, rule: BranchingRule) -> Self {
        self.brancher = Some(rule);
        self
    }
}

impl std::fmt::Debug for Options {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let heuristics: Vec<&str> = self.heuristics.iter().map(Heuristic::name).collect();
        let separators: Vec<&str> = self.separators.iter().map(Separator::name).collect();
        let lazy: Vec<&str> = self.lazy.iter().map(Lazy::name).collect();
        f.debug_struct("Options")
            .field("time_limit", &self.time_limit)
            .field("node_limit", &self.node_limit)
            .field("memory_limit", &self.memory_limit)
            .field("spill", &self.spill)
            .field("spill_dir", &self.spill_dir)
            .field("spill_disk_limit_mib", &self.spill_disk_limit_mib)
            .field("mip_gap", &self.mip_gap)
            .field("pumps", &self.pumps)
            .field("int_tol", &self.int_tol)
            .field("feas_tol", &self.feas_tol)
            .field("dive", &self.dive)
            .field("fix_propagate", &self.fix_propagate)
            .field("sub_mip", &self.sub_mip)
            .field("sub_mip_adaptive", &self.sub_mip_adaptive)
            .field("sub_mip_time_share", &self.sub_mip_time_share)
            .field("closed_root", &self.closed_root)
            .field("closed_root_ladder", &self.closed_root_ladder)
            .field("closed_root_loop", &self.closed_root_loop)
            .field("closed_root_trigger", &self.closed_root_trigger)
            .field(
                "closed_root_capped_stall_rounds",
                &self.closed_root_capped_stall_rounds,
            )
            .field(
                "closed_root_unmoved_stall_rounds",
                &self.closed_root_unmoved_stall_rounds,
            )
            .field(
                "closed_root_needs_incumbent",
                &self.closed_root_needs_incumbent,
            )
            .field(
                "closed_root_lattice_first_round",
                &self.closed_root_lattice_first_round,
            )
            .field("closed_root_floor_secs", &self.closed_root_floor_secs)
            .field("closed_root_restart_stop", &self.closed_root_restart_stop)
            .field("probing_cutoff", &self.probing_cutoff)
            .field("probing_cutoff_fixings", &self.probing_cutoff_fixings)
            .field("fix_propagate_flips", &self.fix_propagate_flips)
            .field("fix_propagate_backtrack", &self.fix_propagate_backtrack)
            .field("fix_propagate_repair", &self.fix_propagate_repair)
            .field("fix_propagate_before_cuts", &self.fix_propagate_before_cuts)
            .field("root_lp", &self.root_lp)
            .field("root_ipm_head_start_secs", &self.root_ipm_head_start_secs)
            .field("root_lp_yields", &self.root_lp_yields)
            .field("probing_both_orders", &self.probing_both_orders)
            .field("restart_probe_again", &self.restart_probe_again)
            .field("root_cuts", &self.root_cuts)
            .field("root_cut_stops", &self.root_cut_stops)
            .field("root_cut_freeze", &self.root_cut_freeze)
            .field("root_cut_per_round", &self.root_cut_per_round)
            .field("cmir_cuts", &self.cmir_cuts)
            .field("gmi_cuts", &self.gmi_cuts)
            .field("gmi_rounds", &self.gmi_rounds)
            .field("gmi_bases", &self.gmi_bases)
            .field("node_cut_every", &self.node_cut_every)
            .field("node_cut_rounds", &self.node_cut_rounds)
            .field("node_cut_rows_share", &self.node_cut_rows_share)
            .field("node_cut_age", &self.node_cut_age)
            .field("root_cut_age", &self.root_cut_age)
            .field("root_tree_early", &self.root_tree_early)
            .field("root_cut_parallel", &self.root_cut_parallel)
            .field(
                "root_heuristics_beside_tree",
                &self.root_heuristics_beside_tree,
            )
            .field("root_cut_path_age", &self.root_cut_path_age)
            .field("node_cut_backoff", &self.node_cut_backoff)
            .field("aggregation_cuts", &self.aggregation_cuts)
            .field("cover_cuts", &self.cover_cuts)
            .field("cover_compete", &self.cover_compete)
            .field("cmir_flips", &self.cmir_flips)
            .field("cover_choice", &self.cover_choice)
            .field("aggregation_rules", &self.aggregation_rules)
            .field("aggregation_max_steps", &self.aggregation_max_steps)
            .field("aggregation_cuts_per_path", &self.aggregation_cuts_per_path)
            .field("cut_selection", &self.cut_selection)
            .field("cmir_f0_max", &self.cmir_f0_max)
            .field("node_handle", &self.node_handle)
            .field(
                "strong_branching_parallel_root",
                &self.strong_branching_parallel_root,
            )
            .field("propagation", &self.propagation)
            .field("reduced_cost_fixing", &self.reduced_cost_fixing)
            .field("certified_node_bound", &self.certified_node_bound)
            .field("conflict_analysis", &self.conflict_analysis)
            .field("conflict_shorten", &self.conflict_shorten)
            .field("restart", &self.restart)
            .field("restart_min_fixed_share", &self.restart_min_fixed_share)
            .field(
                "probing_restart_min_fixed_share",
                &self.probing_restart_min_fixed_share,
            )
            .field("restart_late", &self.restart_late)
            .field("restart_min_reduction", &self.restart_min_reduction)
            .field("restart_reference", &self.restart_reference)
            .field("restart_rcf_until_stable", &self.restart_rcf_until_stable)
            .field("restart_point_missing", &self.restart_point_missing)
            .field("restart_same_incumbent", &self.restart_same_incumbent)
            .field("max_restarts", &self.max_restarts)
            .field("lp", &self.lp)
            .field("callbacks", &self.callbacks)
            .field("interrupt", &self.interrupt.is_some())
            .field("brancher", &self.brancher.as_ref().map(BranchingRule::name))
            .field("heuristics", &heuristics)
            .field("separators", &separators)
            .field("lazy", &lazy)
            .field("level2", &self.level2.is_some())
            .field("presolve", &self.presolve)
            .field("clique_strengthening", &self.clique_strengthening)
            .field(
                "clique_strengthening_moved",
                &self.clique_strengthening_moved,
            )
            .field("parity", &self.parity)
            .field("probing", &self.probing)
            .field("probing_budget", &self.probing_budget)
            .field("probing_race", &self.probing_race)
            .field("heuristic_queue", &self.heuristic_queue)
            .field("heuristic_queue_time", &self.heuristic_queue_time)
            .field("clique_cuts", &self.clique_cuts)
            .field("clique_paired_rows", &self.clique_paired_rows)
            .field("zero_half_cuts", &self.zero_half_cuts)
            .field("implied_bound_cuts", &self.implied_bound_cuts)
            .field("symmetry", &self.symmetry)
            .field("symmetry_orbitopes", &self.symmetry_orbitopes)
            .field("symmetry_lexred", &self.symmetry_lexred)
            .field("symmetry_orbital", &self.symmetry_orbital)
            .field("symmetry_orbital_setwise", &self.symmetry_orbital_setwise)
            .field(
                "symmetry_leaders_not_binary",
                &self.symmetry_leaders_not_binary,
            )
            .field(
                "symmetry_leaders_with_objective",
                &self.symmetry_leaders_with_objective,
            )
            .field("implied_integers", &self.implied_integers)
            .field("coefficient_strengthening", &self.coefficient_strengthening)
            .field("implied_strengthening", &self.implied_strengthening)
            .field("implied_parallel", &self.implied_parallel)
            .field("dual_aggregation", &self.dual_aggregation)
            .field("heuristic_queue_one_racer", &self.heuristic_queue_one_racer)
            .field("heuristic_queue_capacity", &self.heuristic_queue_capacity)
            .field("heuristic_pool", &self.heuristic_pool)
            .field("heuristic_pool_poll_secs", &self.heuristic_pool_poll_secs)
            .field("heuristic_pool_jump_high", &self.heuristic_pool_jump_high)
            .field("heuristic_pool_jump_low", &self.heuristic_pool_jump_low)
            .field("heuristic_budget_share", &self.heuristic_budget_share)
            .field(
                "heuristic_budget_share_one_racer",
                &self.heuristic_budget_share_one_racer,
            )
            .field("exchange_interval_secs", &self.exchange_interval_secs)
            .field("exchange_batch", &self.exchange_batch)
            .field(
                "heuristic_queue_post_novelty",
                &self.heuristic_queue_post_novelty,
            )
            .field(
                "heuristic_queue_post_promise",
                &self.heuristic_queue_post_promise,
            )
            .field("tempering", &self.tempering)
            .field("tempering_params", &self.tempering_params)
            .field("workers", &self.workers)
            .field("racers", &self.racers)
            .field("heuristic_workers", &self.heuristic_workers)
            .field("jumpers", &self.jumpers)
            .finish()
    }
}

/// The result of a MIP solve. `objective`, `x`, `dual_bound` are in the model's **original sense
/// and original space**, with or without [`Options::presolve`].
#[derive(Debug, Clone)]
pub struct Solution {
    /// How the solve ended.
    pub status: Status,
    /// Objective of the best verified incumbent (model sense), recomputed on the ORIGINAL model
    /// from the snapped point — never the node LP's word for it. `NaN` when no incumbent exists.
    pub objective: f64,
    /// The best verified incumbent, integer values snapped exactly. Empty when none exists.
    pub x: Vec<f64>,
    /// The proven global bound (model sense): every integer-feasible point is at least this good.
    /// Equals `objective` (within the prune band) on [`Status::Optimal`].
    pub dual_bound: f64,
    /// Relative remaining gap `|objective - dual_bound| / max(1, |objective|)`; `0.0` when
    /// optimal, ≤ [`Options::mip_gap`] on a gap-limit stop, `inf` when no incumbent bounds it.
    pub gap: f64,
    /// Branch-and-bound nodes processed (the root, every node LP, and every node propagation
    /// pruned without one) — the MIP analogue of iterations;
    /// a diagnostic, never the verdict.
    pub nodes: u64,
    /// Total simplex iterations across all node LPs.
    pub lp_iters: u64,
    /// Total DSE weight recomputes across the root + node + dive LP stream (either kernel) —
    /// summed from each LP [`Solution`](crate::lp::Solution)'s `dse_recomputes`.
    pub lp_dse_recomputes: u64,
    /// Of [`lp_dse_recomputes`](Self::lp_dse_recomputes), how many the batched kernel serviced. The
    /// public counter for the narrow-reopt DSE routing bar (`LpOptions::dse_reopt_per_row_below`):
    /// with the bar armed and the model below it, every re-solve recompute takes the per-row
    /// kernel, pinning this to the root solve's share.
    // Of [`lp_dse_recomputes`](Self::lp_dse_recomputes), how many the batched kernel
    // serviced. The public non-vacuity observable for the narrow-reopt DSE routing bar
    // (`LpOptions::dse_reopt_per_row_below`): with the bar armed and the model below it, every
    // re-solve recompute takes the per-row carry kernel, pinning this to the root solve's share.
    pub lp_dse_batched_recomputes: u64,
    /// From-scratch factorizations across the root and node LPs. With
    /// [`Options::node_handle`] a plunged child re-solves on its parent's factorization, so
    /// this falls below the node count — the handle's observable.
    pub lp_refactorizes: u64,
    /// Whether the node LPs ran on the persistent handle ([`Options::node_handle`]).
    pub node_handle: bool,
    /// Whether domain propagation ran ([`Options::propagation`]).
    pub propagation: bool,
    /// Bounds the root propagation tightened before the root LP; `0` when it is off.
    pub prop_root_tightenings: u64,
    /// Set-packing rows clique strengthening rewrote as a larger clique
    /// ([`Options::clique_strengthening`]).
    pub clique_rows_extended: u64,
    /// Set-packing rows clique strengthening dropped as implied.
    pub clique_rows_dropped: u64,
    /// Binaries clique strengthening fixed from set-partitioning rows.
    pub clique_fixed: u64,
    /// The rewrite fired and was dropped for leaving the root LP's bound where it was
    /// ([`Options::clique_strengthening_moved`]).
    pub clique_reverted: bool,
    /// Bounds node propagation tightened, summed over nodes; `0` when it is off.
    pub prop_tightenings: u64,
    /// Bounds lexicographic reduction tightened at the nodes ([`Options::symmetry_lexred`]).
    pub lexred_tightenings: u64,
    /// Columns orbital fixing set to 0 at the nodes, and nodes it proved empty
    /// ([`Options::symmetry_orbital`]).
    pub orbital_fixings: u64,
    pub orbital_prunes: u64,
    /// What conflict analysis learned and used ([`Options::conflict_analysis`]); all zero when it
    /// did not run.
    pub conflict: conflict::ConflictReport,
    /// Nodes pruned by propagation without an LP solve (counted in [`nodes`](Self::nodes)).
    pub prop_prunes: u64,
    /// Whether reduced-cost fixing ran ([`Options::reduced_cost_fixing`]).
    pub reduced_cost_fixing: bool,
    /// Columns the root LP's reduced costs bound for the whole search, at the best incumbent a
    /// racer derived them from; `0` when it is off.
    pub rcf_root_tightenings: u64,
    /// Bounds node LPs' reduced costs tightened for their subtrees, summed over nodes.
    pub rcf_tightenings: u64,
    /// Nodes whose box reduced-cost fixing (and the propagation it started) proved holds nothing
    /// better than the incumbent: closed without children.
    pub rcf_prunes: u64,
    /// Node LPs whose duals could not bound the node's box (a dual on a side the box leaves
    /// unbounded), so no reduced-cost fixing ran there.
    pub rcf_refusals: u64,
    /// Nodes whose LP objective reached the cutoff but whose certified bound did not
    /// ([`Options::certified_node_bound`]): kept open instead of pruned.
    pub certified_bound_kept: u64,
    /// Nodes whose certified bound sat below their LP objective, below the cutoff: their
    /// children carry the certified bound ([`Options::certified_node_bound`]).
    pub certified_bound_lowered: u64,
    /// Root LP re-solves the root restart's repeated reduced-cost fixing took
    /// ([`Options::restart_rcf_until_stable`]).
    pub restart_rcf_rounds: u64,
    /// Times the search restarted from its root ([`Options::restart`]).
    pub restarts: u32,
    /// Integer columns the restarts' root fixings fixed, summed over the restarts.
    pub restart_fixed: u64,
    /// Continuous columns with a nonzero cost that the prune rule counts as integers
    /// ([`Options::implied_integers`]); zero with the option off.
    pub implied_integers: usize,
    /// The spacing of the lattice the objective's values lie on, as the prune rule knows it;
    /// zero when it knows none.
    pub objective_lattice: f64,
    /// Integral node points split on an indicator's column because they broke its row
    /// ([`solve_model`]): the non-vacuity observable of indicator branching. Always zero on a
    /// model without indicators.
    pub indicator_branches: u64,
    /// Incumbents installed by a primal **heuristic** (the feasibility pump today) rather than a
    /// node LP; `0` on a heuristics-off run.
    // Incumbents installed by a primal **heuristic** (the feasibility pump today) rather than a
    // node LP — the non-vacuity observable for the heuristic lever gates; `0` on a
    // heuristics-off run.
    pub heur_incumbents: u64,
    /// Points of the heuristics queue run, on its worker or on the racers' idle time
    /// ([`Options::heuristic_queue`]); `0` without the queue.
    pub heur_jobs: u64,
    /// Times a racer left its tree for the heuristics worker pool ([`Options::heuristic_pool`]).
    pub heur_pool_joins: u64,
    /// Heuristics jobs racers ran from the pool.
    pub heur_pool_jobs: u64,
    /// The most racers in the pool at once.
    pub heur_pool_peak: u64,
    /// Open nodes racers gave the shared pool in exchange batches ([`Options::exchange_interval_secs`]).
    pub node_exchanged: u64,
    /// The heuristics' time budget's account ([`Options::heuristic_budget_share`]): the racers' seconds on
    /// the tree, and the node jobs' sub-MIP's calls, seconds and incumbents found. Zero with the
    /// budget off.
    pub heur_tree_secs: f64,
    pub heur_sub_mip_calls: u64,
    pub heur_sub_mip_secs: f64,
    pub heur_sub_mip_found: u64,
    /// Why feasibility jump ended ([`Options::feasibility_jump`]): `not-run`, `found`, `work`
    /// or `stopped`.
    pub fj_stop: &'static str,
    /// Moves feasibility jump took, over its runs.
    pub fj_moves: u64,
    /// Feasibility jump's runs: it starts again from a new seed while the worker is otherwise idle.
    pub fj_runs: u64,
    /// Parallel tempering's rounds (one move offered per chain each); `0` when it did not run.
    pub tempering_rounds: u64,
    /// Feasible points parallel tempering offered that became the incumbent.
    pub tempering_points: u64,
    /// Probe sets run with the objective cutoff as a row ([`Options::probing_cutoff`]); `0` when
    /// off.
    pub cutoff_probes: u64,
    /// Bounds the last cutoff probe that did not prove the incumbent left to the nodes
    /// ([`Options::probing_cutoff_fixings`]); `0` when off.
    pub cutoff_fixings: u64,
    /// Nodes those bounds proved empty.
    pub cutoff_fix_prunes: u64,
    /// Pump LP re-solves the feasibility pump performed (diagnostic; `0` when off).
    pub fp_pumps: u64,
    /// Feasibility pumps that ended on a verified point (diagnostic; `0` when off).
    pub fp_found: u64,
    /// LP reoptimizations spent by the rounding dive; `0` when the dive is off (or never fired).
    /// Kept out of `nodes`, which stays the tree-size diagnostic (a dive is a probe, not search).
    // LP reoptimizations spent by the rounding dive; `0` when the dive is off (or never
    // fired). The lever's public non-vacuity observable — kept out of `nodes`, which stays the
    // tree-size diagnostic (a dive is a probe, not search).
    pub dive_solves: u64,
    /// Fix-and-propagate walks run ([`Options::fix_propagate`]); `0` when it is off or an
    /// incumbent existed at the root.
    pub fixprop_walks: u64,
    /// Incumbents fix-and-propagate installed.
    pub fixprop_found: u64,
    /// Integer columns fix-and-propagate fixed by choice, over its walks.
    pub fixprop_decisions: u64,
    /// Contradictions it undid, by trying a column's other value or by backtracking.
    pub fix_propagate_flips: u64,
    /// Of those, the backtracks: fixings undone to change an earlier column's value.
    pub fixprop_backtracks: u64,
    /// Contradictions the repair walk ran on ([`Options::fix_propagate_repair`]).
    pub fixprop_repairs: u64,
    /// Of those, the ones it repaired.
    pub fixprop_repaired: u64,
    /// Why the walk along the root LP's point ended (`not-run`, `time`, `root-empty`,
    /// `both-roundings`, `flip-cap`, `lp-infeasible`, `lp-unfinished`, `verify-failed`, `found`).
    pub fixprop_stop: &'static str,
    /// Why the walk along the rows' locks ended, the same tokens; `not-run` when the first walk
    /// found a point.
    pub fixprop_locks_stop: &'static str,
    /// What fix-and-propagate's walks cost: their wall, and their final LPs' solves, iterations
    /// and wall. Measurement only, present with the `stats` feature.
    #[cfg(feature = "stats")]
    pub fixprop_work: fixprop::FixPropWork,
    /// Every installed incumbent, in order: seconds since the search started, its objective, and
    /// what found it (`leaf`, `dive`, `pump`, `sub-mip`, ...). Measurement only, present with the
    /// `stats` feature.
    #[cfg(feature = "stats")]
    pub incumbent_trail: Vec<(f64, f64, &'static str)>,
    /// Thread-seconds spent running heuristics (the heuristics queue's own worker, racers in the
    /// pool, racers on a point while they waited) and waiting for work; divided by
    /// [`wall_secs`](Self::wall_secs), the average count of each. Measurement only, present with
    /// the `stats` feature.
    #[cfg(feature = "stats")]
    pub heur_secs: f64,
    #[cfg(feature = "stats")]
    pub idle_secs: f64,
    /// The root sub-MIP's neighbourhood ([`Options::sub_mip`]): `rins`, `rens`, or `none`.
    pub sub_mip_kind: &'static str,
    /// Why it ended (`not-run`, `few-fixings`, `time`, `no-point`, `verify-failed`, `found`).
    pub sub_mip_stop: &'static str,
    /// The share of the integer columns its neighbourhood fixed; `0` when it did not run.
    pub sub_mip_fixed_share: f64,
    /// Nodes the sub-MIP searched.
    pub sub_mip_nodes: u64,
    /// Sub-MIPs run, across every racer.
    pub sub_mip_runs: u64,
    /// Sub-MIPs whose neighbourhood held no point (RENS) or no better point (RINS).
    pub sub_mip_empty: u64,
    /// Sub-MIPs that found a point.
    pub sub_mip_found: u64,
    /// Sub-MIPs centred on the incumbent a restarted search carries
    /// ([`Options::restart_reference`]), over every search of the solve.
    pub sub_mip_carried: u64,
    /// Crossover sub-MIPs run ([`Options::crossover`]), and those that improved the incumbent.
    pub crossover_runs: u64,
    pub crossover_found: u64,
    /// Mutation sub-MIPs run ([`Options::mutation`]), and those that improved the incumbent.
    pub mutation_runs: u64,
    pub mutation_found: u64,
    /// Proximity sub-MIPs run ([`Options::proximity`]), and those that improved the incumbent.
    pub proximity_runs: u64,
    pub proximity_found: u64,
    /// Why feasible rounding ended ([`Options::feasible_rounding`]; `not-run`, `empty`,
    /// `lp-infeasible`, `lp-unfinished`, `rounded`), its LP's iterations, and whether its point
    /// improved the incumbent.
    pub fra_stop: &'static str,
    pub fra_lp_iters: u64,
    pub fra_found: u64,
    /// Feasible rounding with integer equalities ([`Options::feasible_rounding_equalities`]): why
    /// the reduction was refused (`none` when it ran or did not run), why its rounding ended, and
    /// whether its point improved the incumbent.
    pub fra_eq_refusal: &'static str,
    pub fra_eq_stop: &'static str,
    pub fra_eq_found: u64,
    /// Local-MIP searches run ([`Options::local_mip`]), the improving points they found, those
    /// that improved the incumbent, and the seconds the searches took.
    pub local_mip_runs: u64,
    pub local_mip_points: u64,
    pub local_mip_found: u64,
    pub local_mip_secs: f64,
    /// What the closed-root phase did ([`Options::closed_root`]): rounds its loop kept, and
    /// whether its RENS found a point. `(0, false)` when it did not run.
    pub closed_root_rounds: u32,
    pub closed_root_found: bool,
    /// Whether a root adopted the closed-root loop ([`Options::closed_root_loop`]).
    pub closed_root_loop: bool,
    /// The fixing rate the busiest racer's next sub-MIP would use
    /// ([`Options::sub_mip_adaptive`]); `0` when it never adapted.
    pub sub_mip_rate: f64,
    /// Node LPs re-solved cold because their warm start failed numerically (a singular basis, or
    /// a point the final audit rejected) — [`driver::solve_node`]. Zero on a healthy solve.
    pub node_retries: u64,
    /// Nodes left unresolved: their LP point failed the original-model check with every integer
    /// column fixed, again after a cold re-solve. Zero on a healthy solve; while one is
    /// outstanding the status is never [`Status::Optimal`] or [`Status::Infeasible`] (their
    /// subtrees were not searched), and their bound is in [`dual_bound`](Self::dual_bound).
    pub unresolved_nodes: u64,
    /// Nodes solved again over their own box because reduced-cost fixing, or what propagation
    /// derived from it, cut off their LP point.
    pub node_resolves: u64,
    /// Child LPs the brancher solved to decide branchings — strong branching under
    /// [`Reliability`]; `0` for a rule that reads only the node's LP point.
    pub sb_probes: u64,
    /// Simplex iterations of those child LPs, also counted in [`lp_iters`](Self::lp_iters).
    pub sb_iters: u64,
    /// Of [`sb_probes`](Self::sb_probes), the root child LPs racers waiting for work solved for
    /// the root's branching ([`Options::strong_branching_parallel_root`]).
    pub sb_helped_probes: u64,
    /// Unreliable candidates that [`Reliability`]'s strong-branching budget left unevaluated;
    /// `0` without a budget.
    pub sb_budget_skips: u64,
    /// Solve wall time, seconds.
    pub wall_secs: f64,
    /// The controller that stopped the search when [`status`](Self::status) is
    /// [`Status::Stopped`]; `None` otherwise.
    pub stopped_by: Option<String>,
    /// Incumbents taken from the level-2 boundary after verification.
    pub level2_imports: u64,
    /// Points from the level-2 boundary that failed verification on the original model and were
    /// dropped. Zero on a healthy boundary.
    pub level2_rejects: u64,
    /// Racers that ran ([`Options::racers`], or 1 when the brancher cannot fork), the
    /// heuristics worker not counted.
    pub racers: usize,
    /// Whether the heuristics queue ran on a worker of its own ([`HeurTime::Thread`]), on one of
    /// the [`Options::racers`] threads: `racers` plus this is the thread count the search took.
    pub heur_worker: bool,
    /// Open nodes one racer handed to another.
    pub donations: u64,
    /// The root LP's objective before any cut (model sense); `NaN` when the root LP did not
    /// conclude optimal.
    pub root_lp_bound: f64,
    /// The root LP's objective on the relaxation the tree solved — after the root cut loop when
    /// [`Options::root_cuts`] is on, else equal to [`root_lp_bound`](Self::root_lp_bound).
    pub root_cut_bound: f64,
    /// The bound the rounds' preview on the racing probe's result reached
    /// ([`Options::implied_strengthening`]), in the model's sense; NaN when none was taken.
    pub restart_preview_bound: f64,
    /// Rounds of the root cut loop whose cuts were kept; `0` when it is off.
    pub root_cut_rounds: u32,
    /// Of [`root_cut_rounds`](Self::root_cut_rounds), the rounds the loop ran after its stall rule
    /// would have ended it (`mip.cuts.root.run_on.enabled`).
    pub root_cut_run_on_rounds: u32,
    /// Cuts in the frozen pool the tree solved against (rows appended to the original model).
    pub root_cuts: u64,
    /// Of [`root_cuts`](Self::root_cuts), how many are GMI cuts (the rest are c-MIR).
    pub root_cuts_gmi: u64,
    /// GMI cuts the root loop kept from other optimal vertices of its relaxation
    /// ([`Options::gmi_bases`]), counted as they were added, whether or not the freeze kept them.
    pub root_gmi_base_cuts: u64,
    /// Of [`root_cuts`](Self::root_cuts), how many are c-MIR cuts over aggregated rows.
    pub root_cuts_agg: u64,
    /// Of [`root_cuts`](Self::root_cuts), the cuts a loop that ran on had retired and kept all
    /// the same because they carried the bound when it stalled (`mip.cuts.root.run_on.enabled`).
    pub root_cuts_stalled: u64,
    /// Of [`root_cuts`](Self::root_cuts), indicator hull cuts ([`Options::indicator_cuts`]).
    pub root_cuts_indicator: u64,
    /// Of [`root_cuts`](Self::root_cuts), clique cuts ([`Options::clique_cuts`]).
    pub root_cuts_clique: u64,
    /// Of [`root_cuts`](Self::root_cuts), zero-half cuts ([`Options::zero_half_cuts`]).
    pub root_cuts_zerohalf: u64,
    /// Cuts binding at the final root that the freeze left out of the pool because their row
    /// dual was zero ([`Options::root_cut_freeze`]); `0` under `Binding`.
    pub root_cuts_dual_free: u64,
    /// Rows of the root's frozen pool that joined the tree as live rows, which leave by age
    /// ([`Options::root_cut_age`]); `0` when the pool stayed part of the root's relaxation.
    pub root_rows_live: u64,
    /// Whether the tree started over the shipped loop's relaxation before the closed-root loop ran
    /// ([`Options::root_tree_early`]).
    pub root_tree_early: bool,
    /// Whether the tree started before the root's heuristics ran
    /// ([`Options::root_heuristics_beside_tree`]).
    pub root_heuristics_beside: bool,
    /// What building the clique table did ([`Options::clique_cuts`]); all zero when it was
    /// not built.
    pub clique_table: clique::CliqueStats,
    /// The root the search ended on: after restarts, the last restarted search's root, whose
    /// stats the fields above (the root the search started from) do not show.
    pub last_root: LastRoot,
    /// Nonzeros of the pool's cuts — what every node LP carries beyond the model's.
    pub root_cut_nnz: u64,
    /// Wall seconds the root cut loop took.
    pub root_cut_secs: f64,
    /// Wall seconds of the root LP's cold solve — the unit of the cut loop's effort budget.
    pub root_lp_secs: f64,
    /// Simplex iterations of the root LP's cold solve — the most a fix-and-propagate walk's final
    /// LP may take.
    pub root_lp_iters: u64,
    /// What the interior-point method did at the root when [`Options::root_lp`] is
    /// [`RootLp::Ipm`]; all zero on the dual simplex.
    pub root_ipm: RootIpm,
    /// Why the root cut loop ended (`nocut`, `tailoff`, `rounds`, `time`, `poolfull`,
    /// `resolve`), or `off` when it did not run.
    pub root_cut_stop: &'static str,
    /// The memory limit the search ran under, in bytes: the smaller of its address-space and
    /// resident budgets ([`Options::memory_limit`]). `None` when no limit was known.
    pub memory_limit: Option<u64>,
    /// What spilling open nodes to disk did, summed over racers ([`Options::spill`]); all zero
    /// when it is off or never needed.
    pub spill: SpillReport,
    /// The most the search trees held, field by field: each racer's high-water mark, read every
    /// 1024 of its nodes and at its end, summed over racers. The racers' marks may come from
    /// different moments, so the sum bounds what the trees held together from above.
    pub tree_memory: tree::TreeMemory,
    /// Rows and columns before and after presolve, `((rows, cols), (rows, cols))`, when
    /// [`Options::presolve`] ran; `None` otherwise.
    pub presolved: Option<((usize, usize), (usize, usize))>,
    /// Candidate incumbents that verified on the presolved model but whose postsolved point
    /// failed verification on the original model. Each was rejected, never installed. Zero on a
    /// healthy presolve, and always zero without one.
    pub postsolve_rejects: u64,
    /// Candidates whose postsolved point the original model rejected, carried onto it by
    /// re-solving their continuous columns with their integers fixed, and installed. A
    /// substitution that moves a constant into a row loosens that row's tolerance on the presolved
    /// model, so a point can pass there and break the original row by a hair.
    pub postsolve_repairs: u64,
    /// What the parity check ([`Options::parity`]) found, and the size of the system it built;
    /// [`parity::ParityReport::OFF`] when it did not run.
    pub parity: parity::ParityReport,
    /// What probing ([`Options::probing`]) did; [`probing::ProbeReport::OFF`] when it did not
    /// run.
    pub probing: probing::ProbeReport,
    /// What the symmetry handling ([`Options::symmetry`]) found and added;
    /// [`symmetry::SymmetryReport::OFF`] when it did not run.
    pub symmetry: symmetry::SymmetryReport,
    /// What coefficient strengthening changed before the search ([`Options::coefficient_strengthening`]):
    /// a restarted search reports its own pass added to the first search's.
    pub strengthened: strengthen::Strengthened,
    /// What strengthening by probing's implications changed ([`Options::implied_strengthening`]),
    /// summed over the searches a restart chains.
    pub implied_strengthened: strengthen::Strengthened,
    /// Rounds of probing and strengthening by implications that ran ([`Options::implied_strengthening`]).
    pub implied_rounds: usize,
    /// Binaries the rounds substituted out as equal to another binary or its complement
    /// ([`Options::implied_strengthening`]).
    pub implied_aggregated: usize,
    /// Rows the rounds lifted a probed binary into ([`Options::implied_strengthening`]).
    pub implied_lifted: usize,
    /// Binaries dual aggregation set equal to their switch before the search
    /// ([`Options::dual_aggregation`]).
    pub dual_aggregated: usize,
    /// Rows written into the presolved model, one per clique of a pair of rows whose parts over
    /// the columns that are not binaries cancel ([`Options::clique_paired_rows`]); zero without
    /// the option, and when the search ran on the model as given.
    pub paired_clique_rows: usize,
    /// Candidate incumbents that held on the searched model but broke an indicator
    /// ([`solve_model`]): proposed by a heuristic, which does not know the indicators, and never
    /// installed. Always zero on a model without indicators.
    pub indicator_rejects: u64,
    /// Indicator sides coupled to their binary by a row ([`Options::indicator_coupling`]): a
    /// coupling row `s ≤ M·(1 − z)` on the slack, or with [`Options::indicator_big_m_rows`] the
    /// side's big-M row. They are the sides whose largest violation over the bounds the model's
    /// rows imply is finite and positive. Zero when coupling is off.
    pub indicator_couplings: u64,
    /// Every plugin whose rows or points the search used, as `<plugin>.<item>@<version>`,
    /// sorted: separators whose rows entered, lazy checks that added rows, heuristics and
    /// components whose offered point became the incumbent, and the brancher when a plugin's.
    pub contributors: Vec<String>,
    /// The separators whose rows entered the search, as in [`contributors`](Self::contributors):
    /// their validity cannot be checked, so a claim of a proof rests on it.
    pub trusted: Vec<String>,
    /// The separator one of whose rows a verified point violated: the row was wrong, so the
    /// search claims no proof ([`Status::Unknown`] in place of optimal or infeasible).
    pub proof_withdrawn: Option<String>,
    /// Rows lazy checks added.
    pub lazy_rows: u64,
    /// Rows separators added at nodes: the plugins', and einheit's own under
    /// [`Options::node_cut_every`].
    pub node_cuts: u64,
    /// Nodes below the root at which einheit's own separators ran a cut loop
    /// ([`Options::node_cut_every`]).
    pub node_cut_loops: u64,
    /// Rows that separation below the root added and that left the relaxation again
    /// ([`Options::node_cut_age`]).
    pub node_cuts_removed: u64,
    /// Nodes solved on an older relaxation, because their stored basis had a row binding that
    /// has since left ([`Options::node_cut_age`]).
    pub node_cut_misfits: u64,
    /// Versions of the relaxation the search paths were on when the root's pool rows leave and
    /// return per path ([`Options::root_cut_path_age`]); `0` when they do not.
    pub path_versions: u64,
    /// Pool rows that left a search path's node LPs ([`Options::root_cut_path_age`]).
    pub path_rows_dropped: u64,
    /// Pool rows that came back at a node whose point violated them
    /// ([`Options::root_cut_path_age`]).
    pub path_rows_returned: u64,
    /// Nodes sent back to version 0, the whole pool, because the version with their violated rows
    /// could not be made ([`Options::root_cut_path_age`]).
    pub path_full_returns: u64,
    /// Cuts of plugin separators in the root's frozen pool.
    pub root_cuts_plugin: u64,
    /// The root relaxation was unbounded with indicators undecided: the search proved nothing,
    /// and the model is split on an indicator.
    pub(crate) root_unbounded: bool,
}
