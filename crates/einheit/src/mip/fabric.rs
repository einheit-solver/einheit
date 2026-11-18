//! **Level 1 of the racing fabric** — the state the racers of one process share.
//!
//! A racer ([`crate::mip::driver`]) owns its subtree, its brancher and its counters; everything it
//! shares with the other racers of the same search lives here, and it touches this state only
//! through monotone, order-free operations:
//!
//! * **The incumbent.** Its key (minimization key space, see [`crate::mip::driver`]) is an atomic a
//!   racer reads to refresh its cutoff; the verified point sits behind a lock that only an
//!   improvement takes. A candidate is verified on the original model *before* it is offered, and
//!   the key only ever decreases, so a racer pruning against a stale key prunes less, never more.
//!   When the search runs on a presolved model, a candidate is verified on that model, postsolved
//!   ([`Shared::to_original`]) and verified again on the original: the incumbent is always an
//!   original-space point.
//! * **The node count**, which the node limit reads.
//! * **The level-2 endpoint.** A process is one participant on level 2: an improvement installed
//!   here is published there, and level 2's best point is verified and installed here. The racers
//!   never see level 2.
//! * **The event pump** to the search's observers and controllers.
//! * **Work sharing** among several racers: a donation pool and the count of idle racers, both
//!   under one lock, so "every racer idle and the pool empty" is an exact termination test. A busy
//!   racer reads a relaxed atomic mirror of the demand once per node and takes the lock only to
//!   donate. Each racer publishes the lowest bound it holds open in its own slot; a node moving
//!   through the pool is covered at every instant (the adopter lowers its slot under the lock
//!   that removes the node), so the global bound read under that lock never over-claims. A
//!   racer holding open nodes on disk ([`crate::mip::spill`]) hands a whole segment to the pool
//!   instead: the pool's **cold tier**, which an idle racer takes after any warm node, the
//!   segment with the best bound first, and which the global bound and the termination test read
//!   as they read a pooled node.
//! * **The halt**: the first stop reason any racer reaches ends every racer. A search run as a
//!   heuristic inside another (a sub-MIP) also stops when the search it runs in halts.
//! * **The heuristics queue**: one point waiting for a heuristic, run by a worker or by a racer
//!   that would otherwise wait ([`HeurTime`]).
//! * **The memory watch** ([`crate::mip::memory`]): the limit, the gauge every racer reads against it,
//!   and the flag that, once memory is tight, stops newly stored children from carrying a basis.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use crate::lp::solution::BasisStatus;
use crate::lp::{Lp, Options as LpOptions};

use crate::mip::Options;
use crate::mip::brancher::{BranchHistory, ProbeHelpers, ProbeOutcome, ProbeTask};
use crate::mip::conflict::SharedProofs;
use crate::mip::cuts::Cut;
use crate::mip::implied::{self, ImpliedIntegers};
use crate::mip::incumbent::{self, Incumbent};
use crate::mip::indicator::Sides;
use crate::mip::level2::SharedIncumbent;
use crate::mip::lexred::LexPerm;
use crate::mip::live::{Binding, LiveRows, Version};
use crate::mip::memory::{MemoryWatch, Pressure};
use crate::mip::orbitope::PackingOrbitope;
use crate::mip::plugin::HeurTime;
use crate::mip::probing::Implications;
use crate::mip::probing::ProbeReport;
use crate::mip::propagate::{Infeasible, RowView};
use crate::mip::prune::PruneRule;
use crate::mip::pump::EventPump;
use crate::mip::redcost::Certificate;
use crate::mip::spill::{SegmentFile, SpillDir};
use crate::mip::symmetry::ChainOffer;
use crate::mip::tree::{Basis, BranchStep};

/// Why the search halted — the first reason any racer reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Halt {
    /// No open node is left anywhere: the proof is closed.
    Proven = 1,
    Time,
    Nodes,
    /// The global relative gap closed to [`Options::mip_gap`].
    Gap,
    /// A node LP ended without a conclusion.
    Unknown,
    /// A controller asked to stop.
    Stopped,
    /// The lead racer ended the search at the root, before any node was shared.
    Root,
    /// The process reached its memory limit.
    Memory,
    /// A racer panicked. The others stop, and the panic propagates from the race.
    Panicked,
}

impl Halt {
    fn from_code(c: u8) -> Option<Halt> {
        Some(match c {
            1 => Halt::Proven,
            2 => Halt::Time,
            3 => Halt::Nodes,
            4 => Halt::Gap,
            5 => Halt::Unknown,
            6 => Halt::Stopped,
            7 => Halt::Root,
            8 => Halt::Memory,
            9 => Halt::Panicked,
            _ => return None,
        })
    }
}

/// An open node handed from one racer to another. Self-contained, since the receiver has none of
/// the donor's tree: `trail` is the root-to-node list of absolute bound changes, and `branchings`
/// the positions in it of the path's branching decisions, which the receiver's tree must report
/// as the donor's did ([`crate::mip::tree::Tree::adopt`]).
pub(crate) struct Donated {
    pub(crate) trail: Vec<(usize, f64, f64)>,
    pub(crate) branchings: Vec<u32>,
    pub(crate) step: BranchStep,
    pub(crate) bound_key: f64,
    pub(crate) depth: u32,
    pub(crate) basis: Basis,
}

struct Pool {
    nodes: Vec<Donated>,
    /// Segments of spilled open nodes handed off by a racer ([`Shared::donate_segment`]): the
    /// cold tier, taken after every warm node.
    segments: Vec<SegmentFile>,
    /// Racers waiting for work.
    idle: usize,
    /// Racers doing work beside the search (probing that races the root, or a point of the
    /// heuristics queue): they hold no node, so the proof may close without them, but they take
    /// no node either.
    side: usize,
}

/// The open nodes the pool's cold tier holds.
fn cold_nodes(pool: &Pool) -> usize {
    pool.segments
        .iter()
        .map(|s| usize::try_from(s.leaves).unwrap_or(usize::MAX))
        .sum()
}

/// What a waiting racer gets: a donated node, a segment of another racer's spilled nodes, a child
/// LP of the root's branching to solve, or a point the heuristics queue holds
/// ([`HeurTime::Idle`]).
pub(crate) enum Work {
    Node(Donated),
    Segment(SegmentFile),
    Probe(Box<Claimed>),
    Heur(HeurJob),
}

/// A root child LP a waiting racer claimed: its batch, its index, the task and the options.
pub(crate) struct Claimed {
    pub(crate) ticket: u64,
    pub(crate) index: usize,
    pub(crate) task: ProbeTask,
    pub(crate) opts: LpOptions,
}

/// The root branching's posted child LPs ([`ProbeHelpers`]): one batch at a time.
#[derive(Default)]
struct Board {
    ticket: u64,
    open: bool,
    tasks: Vec<ProbeTask>,
    opts: Option<LpOptions>,
    /// The next unclaimed task.
    next: usize,
    outcomes: Vec<Option<ProbeOutcome>>,
}

/// How long a racer reading a posted batch waits for an outcome another racer is still solving
/// before it looks for an unclaimed task again.
const OUTCOME_POLL: Duration = Duration::from_millis(1);

/// How long an idle racer sleeps before it re-checks the time limit and the controllers.
const IDLE_POLL: Duration = Duration::from_millis(5);

/// Maps a point of the presolved model to the original model: the reduction log's postsolve.
pub(crate) type Postsolve<'a> = &'a (dyn Fn(&[f64]) -> Vec<f64> + Sync);

/// What found an incumbent: the search's own leaves and dives, or one of its heuristics. `--stats`
/// names it beside each installed incumbent when the `stats` feature is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Found {
    /// An integral node LP, or the re-solve of a node with every integer fixed.
    Leaf,
    /// A rounding dive below a node.
    Dive,
    /// Fix-and-propagate's walk.
    FixPropagate,
    /// The feasibility pump.
    Pump,
    /// Feasible rounding of the root's point.
    Rounding,
    /// A sub-MIP (RINS or RENS) at the root or in the tree.
    SubMip,
    /// RENS around the closed-root loop's point.
    ClosedRens,
    /// Proximity search.
    Proximity,
    /// Crossover of incumbents.
    Crossover,
    /// Feasibility jump.
    FeasibilityJump,
    /// The local MIP search around the incumbent.
    LocalMip,
    /// Parallel tempering.
    Tempering,
    /// A point a plugin or another level offered.
    Offered,
    /// The incumbent a restart carried over from the search before it.
    #[cfg(feature = "stats")]
    Carried,
}

#[cfg(feature = "stats")]
impl Found {
    /// The lowercase token `--stats` prints.
    #[must_use]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Found::Leaf => "leaf",
            Found::Dive => "dive",
            Found::FixPropagate => "fix-propagate",
            Found::Pump => "pump",
            Found::Rounding => "rounding",
            Found::SubMip => "sub-mip",
            Found::ClosedRens => "closed-rens",
            Found::Proximity => "proximity",
            Found::Crossover => "crossover",
            Found::FeasibilityJump => "feasibility-jump",
            Found::LocalMip => "local-mip",
            Found::Tempering => "tempering",
            Found::Offered => "offered",
            Found::Carried => "carried",
        }
    }
}

/// The level-1 state of one search.
pub(crate) struct Shared<'a> {
    /// The model incumbents are verified on and reported in: the input model.
    orig: &'a Lp,
    /// The postsolve from the model the racers search to [`Self::orig`], when that model is a
    /// presolved one; `None` when the racers search the original.
    post: Option<Postsolve<'a>>,
    /// Candidates that passed on the searched model and failed on the original once postsolved.
    postsolve_rejects: AtomicU64,
    /// What the children of every racer's branchings did ([`BranchHistory`]).
    history: BranchHistory,
    /// The model's indicators, when it has any: the racers then search the model with a slack
    /// column appended per indicator side ([`crate::mip::indicator`]), and a candidate is carried back
    /// to [`Self::orig`] by dropping the slacks and checked against every indicator.
    sides: Option<&'a Sides>,
    /// The packing orbitopes symmetry handling found on the searched model, which node
    /// propagation fixes by ([`crate::mip::orbitope`]).
    orbitopes: &'a [PackingOrbitope],
    /// The searched model with the orbitopes' triangle fixed ([`crate::mip::orbitope::reduced`]),
    /// when there is an orbitope: what the heuristics search before the root has a relaxation.
    reduced: Option<&'a Lp>,
    /// The relaxation the nodes solve with the orbitopes' triangle fixed: what the heuristics
    /// search once the lead has published it, after the root's cut loop.
    reduced_relaxation: OnceLock<Lp>,
    /// The permutations lexicographic reduction propagates at the nodes
    /// ([`crate::mip::lexred`]).
    lexperms: &'a [LexPerm],
    /// The generators orbital fixing reads at the nodes ([`crate::mip::orbital`]).
    orbital: &'a [Vec<u32>],
    /// The Schreier–Sims chain of those generators, when symmetry handling offered them to both
    /// handlings ([`crate::mip::symmetry::ChainOffer`]): the lead's root keeps one.
    chain: Option<&'a ChainOffer>,
    /// The handling the lead's root kept (`true`: the chain, so orbital fixing is off) and the
    /// seconds its read took; unset until the root has read it.
    chain_kept: OnceLock<(bool, f64)>,
    /// Candidates that held on the searched model and broke an indicator — expected from a
    /// heuristic, which does not know the indicators, and never installed.
    indicator_rejects: AtomicU64,
    opts: &'a Options,
    /// The prune rule of the model the racers search ([`Self::prune_rule`]).
    rule: OnceLock<PruneRule>,
    /// The implied integers of the model the racers search ([`Self::implied`]).
    implied: OnceLock<ImpliedIntegers>,
    /// `+1.0` for Minimize, `-1.0` for Maximize — `key(v) = dir * v`.
    dir: f64,
    pub(crate) start: Instant,
    /// Every installed incumbent: seconds since the start, objective, and what found it.
    /// Measurement only, present with the `stats` feature.
    #[cfg(feature = "stats")]
    pub(crate) trail: Mutex<Vec<(f64, f64, Found)>>,
    /// The incumbent's key as `f64` bits; `+inf` until the first incumbent. Written only under
    /// the `incumbent` lock, so it only ever decreases.
    inc_key: AtomicU64,
    incumbent: Mutex<Option<Incumbent>>,
    /// Nodes solved by every racer (root and probe nodes included).
    nodes: AtomicU64,
    level2_imports: AtomicU64,
    level2_rejects: AtomicU64,
    /// The event pump to [`Options::callbacks`]; `None` when there are none.
    pub(crate) pump: Option<EventPump>,

    racers: usize,
    pool: Mutex<Pool>,
    work: Condvar,
    /// The root branching's posted child LPs, and the signal that one of them is done.
    board: Mutex<Board>,
    board_done: Condvar,
    /// Idle racers minus pooled nodes, mirrored outside the lock for the busy racers' check.
    hunger: AtomicUsize,
    /// Per racer: the lowest bound key it holds open (`f64` bits), and how many open nodes.
    bounds: Box<[AtomicU64]>,
    open: Box<[AtomicUsize]>,
    donations: AtomicU64,
    /// A [`Halt`] code; 0 while the search runs.
    halt: AtomicU8,
    /// The root LP's optimal basis, published once by the lead: the warm start of a node that
    /// holds none. Node LPs differ from the root only in column bounds, so it stays dual feasible
    /// at every node.
    root_basis: OnceLock<Box<[BasisStatus]>>,
    /// Simplex iterations the lead spent on the root's LPs (the root LP and its cut rounds),
    /// published with the root basis. A helper counts them as its own for a strong-branching
    /// budget, which scales with the LP work a racer has behind it.
    root_lp_iters: OnceLock<u64>,
    /// The relaxation every node solves when the root changed the model: the original model
    /// with the bounds root propagation tightened and the frozen cut pool's rows appended,
    /// published once by the lead before any node is donated and read by shared reference (ADR
    /// 0056 (the node LP view is (original model + global cut pool by reference))). Unset, nodes
    /// solve the original model.
    relaxation: OnceLock<Lp>,
    /// The rows of the relaxation the nodes solve, transposed for propagation: built once, by
    /// the first racer that propagates a node, after the relaxation is final.
    row_view: OnceLock<RowView>,
    /// The root LP's reduced-cost certificate over the root box ([`Options::reduced_cost_fixing`]),
    /// published once by the lead: every racer re-derives the global bounds it implies whenever
    /// the incumbent improves.
    root_certificate: OnceLock<Certificate>,
    memory: MemoryWatch,
    /// The directory racers spill open nodes into ([`Options::spill`]), made by the first racer
    /// that spills; `None` inside when it was refused (a memory-backed file system, no cache
    /// directory known).
    spill_dir: OnceLock<Option<SpillDir>>,
    /// Set once a reading reaches [`crate::mip::memory::SOFT`] of the limit; never cleared. While set,
    /// newly stored children carry no basis.
    memory_tight: AtomicBool,
    /// Whether the lead's root may ask for a restart ([`Options::restart`]): the caller can
    /// run the restarted search, and has restarts left.
    restart_allowed: bool,
    /// Probe sets the cutoff prober ran ([`Options::cutoff_probing`]).
    ///
    /// [`Options::cutoff_probing`]: crate::mip::Options::cutoff_probing
    cutoff_probes: AtomicU64,
    /// Probing's result when it races the root ([`Options::probing_race`]): published once
    /// by the racer that probed.
    probe: OnceLock<RacedProbe>,
    /// Set by the lead when it takes the probe's result.
    probe_taken: AtomicBool,
    /// Set by the lead when its root adopted the closed-root loop
    /// ([`Options::closed_root_loop`](crate::mip::Options::closed_root_loop)): a restart searches in
    /// that shape.
    closed_shape: AtomicBool,
    /// The adopted closed-root loop followed a shipped loop that had moved the bound
    /// ([`Shared::set_closed_shape`]).
    closed_after_move: AtomicBool,
    /// Whether probing races this search's root, and, set by the racer that probes, whether its
    /// result will restart the search: the lead's root LP stops on it
    /// ([`Options::root_lp_yields`](crate::mip::Options::root_lp_yields)).
    probe_racing: AtomicBool,
    probe_restarts: Arc<AtomicBool>,
    /// The least key any point of the original model can have, from its objective and column
    /// bounds alone (`-inf` when a bound the objective reads is infinite): an incumbent at it is
    /// optimal ([`Self::offer`]).
    floor_key: f64,
    /// Set when the search halts, for the lead's root LP to stop on ([`Self::halted_flag`]).
    halted_flag: Arc<AtomicBool>,
    /// Whether the incumbent is feasibility jump's, which reads no objective
    /// ([`Self::incumbent_is_fj`]).
    fj_incumbent: AtomicBool,
    /// The bounds probing established, once the lead has made them global: every node applies
    /// them to its box, as it does the root's reduced-cost bounds.
    probe_bounds: OnceLock<Vec<(usize, f64, f64)>>,
    /// The heuristics queue ([`Options::heur_queue`]): one point waiting to be run.
    heur_job: Mutex<Option<HeurJob>>,
    /// Whether `heur_job` holds a point, read without the lock.
    heur_posted: AtomicBool,
    /// Wakes the heuristics worker when a point is posted.
    heur_ready: Condvar,
    /// Whether the heuristics queue runs ([`Options::heur_queue`]).
    heur_queue: bool,
    /// Whether racers that would otherwise wait run the queue's points ([`HeurTime::Idle`]),
    /// rather than a worker of its own.
    heur_idle: bool,
    /// Whether a racer runs one of the queue's points ([`HeurTime::Idle`]): they run one at a
    /// time, as on a worker.
    heur_running: AtomicBool,
    /// The halt code of the search this one runs inside as a heuristic, when it does: once that
    /// search halts, this one stops as a controller would stop it.
    outer: Option<&'a AtomicU8>,
    /// Pairs of literals probing proved conflicting before the search, for the clique table
    /// ([`crate::mip::probing::probe_conflicts`]); empty unless clique cuts asked probing for them.
    conflicts: Vec<(u32, u32)>,
    /// The rows conflict analysis learned, for every racer to read
    /// ([`Options::conflict_analysis`]).
    learned: SharedProofs,
    /// The incumbent's point in the searched model's space, kept when a sub-MIP may centre a
    /// neighbourhood on it ([`Options::sub_mip`], [`Options::heur_queue`]) or a plugin
    /// component sees it.
    search_point: Mutex<Option<Arc<Vec<f64>>>>,
    /// The incumbents the search point replaced, newest last, at most [`POOL`]: the solution pool
    /// crossover draws from ([`Self::solutions`]). Written only when the incumbent improves.
    solutions: Mutex<Vec<Arc<Vec<f64>>>>,
    /// Incumbents installed in the searched model's space, counting from 0: crossover pairs the
    /// incumbent with each pooled point once per incumbent ([`Self::solutions`]).
    search_installs: AtomicU64,
    /// Rows lazy checks and node separators added after the root ([`crate::mip::live`]).
    live: LiveRows,
    /// The node count from which the next removal of aged rows may run
    /// ([`Shared::age_live_rows`]).
    live_removal: AtomicU64,
    /// The rows of plugin separators in the search, with the separator each came from: a verified
    /// point that violates one shows the row wrong.
    trusted_rows: Mutex<Vec<(Cut, String)>>,
    /// What the solution names ([`crate::mip::Solution::contributors`], `trusted`,
    /// `proof_withdrawn`).
    credits: Mutex<Credits>,
}

/// The plugins a search used, and the one whose row a verified point violated.
#[derive(Default)]
pub(crate) struct Credits {
    pub(crate) contributors: std::collections::BTreeSet<String>,
    pub(crate) trusted: std::collections::BTreeSet<String>,
    pub(crate) withdrawn: Option<String>,
}

/// What the heuristics worker's poll of its queue found ([`Shared::poll_job`]).
pub(crate) enum Polled {
    /// The search has halted.
    Halted,
    /// A point to work.
    Job(HeurJob),
    /// Nothing within one idle poll.
    Idle,
}

/// A point promoted for heuristics ([`Options::heur_queue`]): a node LP's optimal point, and
/// for the root its basis too. The root's point runs the deferred root heuristics; any other runs
/// the sub-MIP.
pub(crate) struct HeurJob {
    pub(crate) basis: Vec<BasisStatus>,
    pub(crate) x: Vec<f64>,
    pub(crate) root: bool,
    /// The root LP's simplex iterations from a slack basis, on a root job: the bound a
    /// restriction of the root LP may take, which the worker cannot read off its own root.
    pub(crate) root_lp_iters: u64,
}

/// What probing that raced the root left: the bounds it established on the searched model, or
/// [`Infeasible`] when it proved there is no integer point, and its report.
pub(crate) struct RacedProbe {
    pub(crate) bounds: Result<Vec<(usize, f64, f64)>, Infeasible>,
    pub(crate) report: ProbeReport,
    /// Pairs of literals the probe proved conflicting, for the clique table; empty unless clique
    /// cuts asked for them ([`crate::mip::probing::probe_conflicts_until`]).
    pub(crate) conflicts: Vec<(u32, u32)>,
    /// What each side of every binary possible both ways implied, and the binaries both sides
    /// fixed to opposite values, when the rounds on probing's results are on
    /// ([`crate::mip::Options::implied_strengthening`]): the lead previews the rounds on them
    /// to decide a restart. Empty otherwise.
    pub(crate) implications: Implications,
}

impl RacedProbe {
    /// Binaries the probe's two sides fixed to opposite values.
    pub(crate) fn equivalences(&self) -> usize {
        self.implications.equivalences().len()
    }
}

impl<'a> Shared<'a> {
    /// The shared state of a search of `orig`, whose racers search the model `post` maps back to
    /// `orig` (or `orig` itself when `post` is `None`), with its clock starting now.
    #[cfg(test)]
    pub(crate) fn new(
        orig: &'a Lp,
        post: Option<Postsolve<'a>>,
        opts: &'a Options,
        dir: f64,
        racers: usize,
        memory: MemoryWatch,
    ) -> Self {
        Self::new_at(orig, post, opts, dir, racers, memory, Instant::now())
    }

    /// [`Shared::new`] with the clock counting from `start`: the instant the solve began, before
    /// any presolve, so [`Self::elapsed`] and the time limit cover the whole solve.
    pub(crate) fn new_at(
        orig: &'a Lp,
        post: Option<Postsolve<'a>>,
        opts: &'a Options,
        dir: f64,
        racers: usize,
        memory: MemoryWatch,
        start: Instant,
    ) -> Self {
        Shared {
            orig,
            post,
            postsolve_rejects: AtomicU64::new(0),
            history: BranchHistory::default(),
            sides: None,
            orbitopes: &[],
            reduced: None,
            reduced_relaxation: OnceLock::new(),
            lexperms: &[],
            orbital: &[],
            chain: None,
            chain_kept: OnceLock::new(),
            indicator_rejects: AtomicU64::new(0),
            opts,
            rule: OnceLock::new(),
            implied: OnceLock::new(),
            dir,
            start,
            #[cfg(feature = "stats")]
            trail: Mutex::new(Vec::new()),
            inc_key: AtomicU64::new(f64::INFINITY.to_bits()),
            incumbent: Mutex::new(None),
            nodes: AtomicU64::new(0),
            level2_imports: AtomicU64::new(0),
            level2_rejects: AtomicU64::new(0),
            pump: EventPump::start(&opts.callbacks),
            racers,
            pool: Mutex::new(Pool {
                nodes: Vec::new(),
                segments: Vec::new(),
                idle: 0,
                side: 0,
            }),
            work: Condvar::new(),
            board: Mutex::new(Board::default()),
            board_done: Condvar::new(),
            hunger: AtomicUsize::new(0),
            bounds: (0..racers)
                .map(|_| AtomicU64::new(f64::INFINITY.to_bits()))
                .collect(),
            open: (0..racers).map(|_| AtomicUsize::new(0)).collect(),
            donations: AtomicU64::new(0),
            halt: AtomicU8::new(0),
            root_basis: OnceLock::new(),
            root_lp_iters: OnceLock::new(),
            relaxation: OnceLock::new(),
            row_view: OnceLock::new(),
            root_certificate: OnceLock::new(),
            memory,
            spill_dir: OnceLock::new(),
            memory_tight: AtomicBool::new(false),
            restart_allowed: false,
            cutoff_probes: AtomicU64::new(0),
            probe: OnceLock::new(),
            probe_taken: AtomicBool::new(false),
            closed_shape: AtomicBool::new(false),
            closed_after_move: AtomicBool::new(false),
            probe_racing: AtomicBool::new(false),
            probe_restarts: Arc::new(AtomicBool::new(false)),
            floor_key: floor_key(orig, dir),
            halted_flag: Arc::new(AtomicBool::new(false)),
            fj_incumbent: AtomicBool::new(false),
            probe_bounds: OnceLock::new(),
            heur_job: Mutex::new(None),
            heur_posted: AtomicBool::new(false),
            heur_ready: Condvar::new(),
            heur_queue: false,
            heur_idle: false,
            heur_running: AtomicBool::new(false),
            outer: None,
            conflicts: Vec::new(),
            learned: SharedProofs::default(),
            search_point: Mutex::new(None),
            solutions: Mutex::new(Vec::new()),
            search_installs: AtomicU64::new(0),
            live: LiveRows::default(),
            live_removal: AtomicU64::new(0),
            trusted_rows: Mutex::new(Vec::new()),
            credits: Mutex::new(Credits::default()),
        }
    }

    /// Whether the search keeps the incumbent's searched-space point: a sub-MIP centres on it, and
    /// plugin components see it.
    pub(crate) fn keeps_search_point(&self) -> bool {
        self.opts.sub_mip
            || self.heur_queue
            || !self.opts.heuristics.is_empty()
            || !self.opts.separators.is_empty()
            || !self.opts.lazy.is_empty()
    }

    /// The newest version of the relaxation with the rows added after the root; `None` while none
    /// has been added.
    pub(crate) fn live(&self) -> Option<&Version> {
        self.live.newest()
    }

    /// Add `cuts` to the relaxation every racer solves from its next node on; `base` is the root's
    /// relaxation, and `removable` says whether the rows may leave again once no node LP has had
    /// them binding for [`Options::node_cut_age`](crate::mip::Options::node_cut_age) nodes.
    /// Returns how many rows had joined before these.
    pub(crate) fn add_live_rows(&self, base: &Lp, cuts: &[Cut], removable: bool) -> usize {
        self.live.push(base, cuts, removable)
    }

    /// A node LP over `version` ended with `status` on the version's live rows: mark the binding
    /// ones, and once every half age take the rows out that no node LP has had binding for
    /// `age` nodes (`base` is the root's relaxation), while the versions have room for another.
    /// Returns how many rows left.
    pub(crate) fn age_live_rows(
        &self,
        base: &Lp,
        version: &Version,
        status: &[BasisStatus],
        age: u64,
    ) -> usize {
        let now = self.nodes();
        self.live.touch(version, status, now, (age / 8).max(1));
        let due = self.live_removal.load(Ordering::Relaxed);
        if now < due
            || !self.live_room()
            || self
                .live_removal
                .compare_exchange(
                    due,
                    now + (age / 2).max(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_err()
        {
            return 0;
        }
        self.live.remove_aged(base, now, age, 1)
    }

    /// Map `basis`, stored under the era `from`, onto `to` ([`LiveRows::carry`]); `fixed` is the
    /// count of columns and root-relaxation rows.
    ///
    /// # Errors
    /// [`Binding`] when `basis` has a row nonbasic that `to` no longer carries.
    pub(crate) fn carry_basis(
        &self,
        basis: &mut Vec<BasisStatus>,
        fixed: usize,
        from: u32,
        to: &Version,
    ) -> Result<(), Binding> {
        self.live.carry(basis, fixed, from, to)
    }

    /// The last version of the era `era`.
    pub(crate) fn last_live_of(&self, era: u32) -> Option<&Version> {
        self.live.last_of(era)
    }

    /// How many rows have left the relaxation.
    pub(crate) fn live_rows_removed(&self) -> u64 {
        self.live.removed()
    }

    /// Whether the relaxation's versions leave room for another under the search's memory limit
    /// ([`crate::mip::live::room`]).
    pub(crate) fn live_room(&self) -> bool {
        crate::mip::live::room(self.live.bytes(), self.memory.limit.bytes())
    }

    /// How many rows joined after the root.
    pub(crate) fn live_rows(&self) -> usize {
        self.live.len()
    }

    /// Whether a row that joined after the first `from` cuts the searched-space point `x` off.
    pub(crate) fn live_cuts_off(&self, from: usize, x: &[f64]) -> bool {
        self.live.cuts_off_after(from, x, self.opts.feas_tol)
    }

    fn credits(&self) -> MutexGuard<'_, Credits> {
        self.credits.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Name `who` among the plugins the search used.
    pub(crate) fn credit(&self, who: &str) {
        let mut c = self.credits();
        if !c.contributors.contains(who) {
            c.contributors.insert(who.to_owned());
        }
    }

    /// Rows of the separator `who` entered the search: the claim of a proof now rests on them.
    pub(crate) fn trust(&self, who: &str, rows: &[Cut]) {
        if rows.is_empty() {
            return;
        }
        {
            let mut c = self.credits();
            c.contributors.insert(who.to_owned());
            c.trusted.insert(who.to_owned());
        }
        self.trusted_rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(rows.iter().map(|r| (r.clone(), who.to_owned())));
    }

    /// The search used a row of `who` that a verified point violates: it claims no proof.
    pub(crate) fn withdraw_proof(&self, who: &str) {
        let mut c = self.credits();
        if c.withdrawn.is_none() {
            crate::mip::reporter::note!(
                "einheit mip: a verified point violates a row of the separator `{who}`: the row \
                 is not valid, and the search claims no proof"
            );
            c.withdrawn = Some(who.to_owned());
        }
    }

    /// Check the verified searched-space point `x` against every trusted row in the search; a row
    /// it violates withdraws the proof.
    pub(crate) fn check_trusted(&self, x: &[f64]) {
        let rows = self
            .trusted_rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let tol = self.opts.feas_tol;
        if let Some((_, who)) = rows
            .iter()
            .find(|(r, _)| r.violation(x) > tol * (1.0 + r.rhs.abs()))
        {
            let who = who.clone();
            drop(rows);
            self.withdraw_proof(&who);
        }
    }

    /// What the solution names.
    pub(crate) fn take_credits(&self) -> Credits {
        std::mem::take(&mut *self.credits())
    }

    /// Keep the installed incumbent's point in the searched model's space; the point it replaces
    /// joins the solution pool, the oldest leaving it beyond [`POOL`].
    pub(crate) fn set_search_point(&self, x: Vec<f64>) {
        let old = self
            .search_point
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(Arc::new(x));
        self.search_installs.fetch_add(1, Ordering::AcqRel);
        if let Some(old) = old {
            let mut pool = self
                .solutions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if pool.len() == POOL {
                pool.remove(0);
            }
            pool.push(old);
        }
    }

    /// The solution pool, newest last, and the count of incumbents installed so far, which names
    /// the incumbent the pool is paired with.
    pub(crate) fn solutions(&self) -> (Vec<Arc<Vec<f64>>>, u64) {
        let pool = self
            .solutions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        (pool, self.search_installs.load(Ordering::Acquire))
    }

    /// The installed incumbent's point in the searched model's space, when it is kept.
    pub(crate) fn search_point(&self) -> Option<Arc<Vec<f64>>> {
        self.search_point
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The same state for a search with the heuristics queue, when `on`, its points run on the
    /// time `time` names.
    pub(crate) fn with_heur_queue(mut self, on: bool, time: HeurTime) -> Self {
        self.heur_queue = on;
        self.heur_idle = on && time == HeurTime::Idle;
        self
    }

    /// The same state for a search run as a heuristic inside the search whose halt code is
    /// `outer` ([`Shared::halt_code`]): it stops once that search halts.
    pub(crate) fn within(mut self, outer: Option<&'a AtomicU8>) -> Self {
        self.outer = outer;
        self
    }

    /// Whether this search runs as a heuristic inside another ([`Shared::within`]). Such a search
    /// runs none of a lone racer's heuristics.
    pub(crate) fn nested(&self) -> bool {
        self.outer.is_some()
    }

    /// This search's halt code, for a search run inside it to stop on ([`Shared::within`]).
    pub(crate) fn halt_code(&self) -> &AtomicU8 {
        &self.halt
    }

    /// Probing's conflicts for the clique table.
    pub(crate) fn with_conflicts(mut self, conflicts: Vec<(u32, u32)>) -> Self {
        self.conflicts = conflicts;
        self
    }

    /// The rows conflict analysis learned, shared by the racers ([`Options::conflict_analysis`]).
    pub(crate) fn learned(&self) -> &SharedProofs {
        &self.learned
    }

    /// The pairs of literals probing proved conflicting: those probing found before the search,
    /// or, when it races the root instead, those the racing probe has published so far (none
    /// until it ends). Each holds at every integer-feasible point of the searched model, so the
    /// table may take them whenever they are there.
    pub(crate) fn conflicts(&self) -> &[(u32, u32)] {
        if !self.conflicts.is_empty() {
            return &self.conflicts;
        }
        self.probe.get().map_or(&[], |p| p.conflicts.as_slice())
    }

    /// Whether the heuristics queue runs.
    #[inline]
    pub(crate) fn heur_queue(&self) -> bool {
        self.heur_queue
    }

    /// Mark the incumbent as feasibility jump's, right after it installed it.
    pub(crate) fn mark_fj_incumbent(&self) {
        self.fj_incumbent.store(true, Ordering::Release);
    }

    /// Whether the incumbent is feasibility jump's: a point found with no regard to the
    /// objective, which the root heuristics that look for a first point do not take as one.
    pub(crate) fn incumbent_is_fj(&self) -> bool {
        self.fj_incumbent.load(Ordering::Acquire)
    }

    /// Whether a point waits on the heuristics queue for its next taker.
    pub(crate) fn job_waiting(&self) -> bool {
        self.heur_posted.load(Ordering::Acquire)
    }

    /// Whether the heuristics queue runs on a worker of its own ([`HeurTime::Thread`]).
    #[inline]
    pub(crate) fn heur_worker(&self) -> bool {
        self.heur_queue && !self.heur_idle
    }

    /// The same state for a search whose root may ask for a restart, when `on`.
    pub(crate) fn with_restart(mut self, on: bool) -> Self {
        self.restart_allowed = on;
        self
    }

    /// Whether the lead's root may ask for a restart.
    #[inline]
    pub(crate) fn restart_allowed(&self) -> bool {
        self.restart_allowed
    }

    /// Publish what probing that raced the root left; `false` when another probe published first.
    pub(crate) fn publish_probe(&self, probe: RacedProbe) -> bool {
        self.probe.set(probe).is_ok()
    }

    /// Whether a raced probe has published its result: a second probe still running could no
    /// longer publish its own.
    #[inline]
    pub(crate) fn probe_published(&self) -> bool {
        self.probe.get().is_some()
    }

    /// The raced probe's result, to the first caller after it is published; `None` before, and
    /// to every later caller.
    #[inline]
    pub(crate) fn take_probe(&self) -> Option<&RacedProbe> {
        let probe = self.probe.get()?;
        (!self.probe_taken.swap(true, Ordering::AcqRel)).then_some(probe)
    }

    /// Say the lead's root adopted the closed-root loop; `after_move` when the shipped loop
    /// before it had moved the bound, so a trigger other than the first round let it in.
    pub(crate) fn set_closed_shape(&self, after_move: bool) {
        self.closed_after_move.store(after_move, Ordering::Release);
        self.closed_shape.store(true, Ordering::Release);
    }

    /// Whether the lead's root adopted the closed-root loop.
    pub(crate) fn closed_shape(&self) -> bool {
        self.closed_shape.load(Ordering::Acquire)
    }

    /// Whether the adopted closed-root loop followed a shipped loop that had moved the bound.
    pub(crate) fn closed_after_move(&self) -> bool {
        self.closed_after_move.load(Ordering::Acquire)
    }

    /// Say probing races this search's root.
    pub(crate) fn set_probe_racing(&self) {
        self.probe_racing.store(true, Ordering::Release);
    }

    /// Whether probing races this search's root.
    pub(crate) fn probe_racing(&self) -> bool {
        self.probe_racing.load(Ordering::Acquire)
    }

    /// The flag the racing probe raises when its result will restart the search, shared with the
    /// controller that stops the lead's root LP on it.
    pub(crate) fn halted_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.halted_flag)
    }

    pub(crate) fn probe_restarts(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.probe_restarts)
    }

    /// The raced probe's report, when probing raced the root and finished.
    pub(crate) fn probe_report(&self) -> Option<ProbeReport> {
        self.probe.get().map(|p| p.report)
    }

    /// Make probing's bounds global: every node applies them from now on.
    pub(crate) fn set_probe_bounds(&self, bounds: Vec<(usize, f64, f64)>) {
        let _ = self.probe_bounds.set(bounds);
    }

    /// Promote the root's point for heuristics. The queue is empty when the lead does, so the root
    /// is never dropped.
    pub(crate) fn post_root(&self, job: HeurJob) {
        *self.heur_job.lock().unwrap_or_else(PoisonError::into_inner) = Some(job);
        self.heur_posted.store(true, Ordering::Release);
        self.wake_for_job();
    }

    /// Wake whoever runs the queue's points: the worker, or a waiting racer.
    fn wake_for_job(&self) {
        if self.heur_idle {
            self.work.notify_one();
        } else {
            self.heur_ready.notify_one();
        }
    }

    /// Promote a point for heuristics when the queue is empty and its lock free; `make` builds
    /// the point only then. A racer never waits here: `false` drops the point.
    pub(crate) fn try_post(&self, make: impl FnOnce() -> HeurJob) -> bool {
        if self.heur_posted.load(Ordering::Acquire) {
            return false;
        }
        let Ok(mut slot) = self.heur_job.try_lock() else {
            return false;
        };
        if slot.is_some() {
            return false;
        }
        *slot = Some(make());
        self.heur_posted.store(true, Ordering::Release);
        drop(slot);
        self.wake_for_job();
        true
    }

    /// The queue's point for racer `me`, which waits for a node ([`HeurTime::Idle`]): the root's
    /// point always, any other only while no racer runs a point and the other racers hold fewer
    /// nodes they could spare than there are racers waiting (`idle`, `me` among them), so a node
    /// is not coming for every one of them. A racer spares every open node but the one it works
    /// on next. The racer that takes it ends it with [`Shared::end_job`].
    fn idle_job(&self, me: usize, idle: usize) -> Option<HeurJob> {
        if !self.heur_idle || !self.heur_posted.load(Ordering::Acquire) {
            return None;
        }
        let mut slot = self.heur_job.lock().unwrap_or_else(PoisonError::into_inner);
        let root = slot.as_ref()?.root;
        if !root {
            if self.heur_running.load(Ordering::Acquire) {
                return None;
            }
            let spare: usize = self
                .open
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != me)
                .map(|(_, o)| o.load(Ordering::Relaxed).saturating_sub(1))
                .sum();
            if spare >= idle {
                return None;
            }
        }
        let job = slot.take();
        self.heur_posted.store(false, Ordering::Release);
        self.heur_running.store(true, Ordering::Release);
        job
    }

    /// A racer finished the point [`Work::Heur`] gave it: it holds no point and no node, and
    /// joins the search next.
    pub(crate) fn end_job(&self) {
        self.heur_running.store(false, Ordering::Release);
        self.end_side_work();
    }

    /// The heuristics worker's next point when one is posted within one idle poll
    /// ([`Polled::Job`]), [`Polled::Idle`] when none is, and [`Polled::Halted`] once the search
    /// has halted: for a worker with work of its own to do between points.
    pub(crate) fn poll_job(&self) -> Polled {
        let mut slot = self.heur_job.lock().unwrap_or_else(PoisonError::into_inner);
        if self.halted() {
            return Polled::Halted;
        }
        if slot.is_none() {
            slot = self
                .heur_ready
                .wait_timeout(slot, IDLE_POLL)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        if self.halted() {
            return Polled::Halted;
        }
        match slot.take() {
            Some(job) => {
                self.heur_posted.store(false, Ordering::Release);
                Polled::Job(job)
            }
            None => Polled::Idle,
        }
    }

    /// The heuristics worker's next point: it waits until one is posted, and `None` once the
    /// search has halted. Only the worker waits here; a racer never does.
    pub(crate) fn wait_job(&self) -> Option<HeurJob> {
        let mut slot = self.heur_job.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if self.halted() {
                return None;
            }
            if let Some(job) = slot.take() {
                self.heur_posted.store(false, Ordering::Release);
                return Some(job);
            }
            slot = self
                .heur_ready
                .wait_timeout(slot, IDLE_POLL)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// Count one probe set of the cutoff prober ([`Options::cutoff_probing`]).
    ///
    /// [`Options::cutoff_probing`]: crate::mip::Options::cutoff_probing
    pub(crate) fn count_cutoff_probe(&self) {
        self.cutoff_probes.fetch_add(1, Ordering::Relaxed);
    }

    /// Probe sets the cutoff prober ran.
    pub(crate) fn cutoff_probes(&self) -> u64 {
        self.cutoff_probes.load(Ordering::Relaxed)
    }

    /// The global bounds probing established, once the lead made them so.
    #[inline]
    pub(crate) fn probe_bounds(&self) -> &[(usize, f64, f64)] {
        self.probe_bounds.get().map_or(&[], Vec::as_slice)
    }

    /// The same state for a search of a model with indicators `sides`, whose racers search `orig`
    /// with the indicators' rows and slacks appended.
    pub(crate) fn with_indicators(mut self, sides: &'a Sides) -> Self {
        self.sides = Some(sides);
        self
    }

    /// The model's indicators, when it has any.
    #[inline]
    pub(crate) fn sides(&self) -> Option<&'a Sides> {
        self.sides
    }

    /// The same state for a search whose node propagation fixes by `orbitopes`.
    pub(crate) fn with_orbitopes(mut self, orbitopes: &'a [PackingOrbitope]) -> Self {
        self.orbitopes = orbitopes;
        self
    }

    /// The packing orbitopes of the searched model.
    #[inline]
    pub(crate) fn orbitopes(&self) -> &'a [PackingOrbitope] {
        self.orbitopes
    }

    /// The same state for a search whose heuristics search `reduced`, the searched model with
    /// its orbitopes' triangle fixed.
    pub(crate) fn with_reduced(mut self, reduced: Option<&'a Lp>) -> Self {
        self.reduced = reduced;
        self
    }

    /// The searched model with the orbitopes' triangle fixed, when there is an orbitope.
    #[inline]
    pub(crate) fn reduced(&self) -> Option<&'a Lp> {
        self.reduced
    }

    /// Publish the relaxation the nodes solve with the orbitopes' triangle fixed (the first call
    /// wins; the lead makes it once, after the root's cut loop).
    pub(crate) fn set_reduced_relaxation(&self, lp: Lp) {
        let _ = self.reduced_relaxation.set(lp);
    }

    /// The relaxation with the orbitopes' triangle fixed, when the root published one.
    #[inline]
    pub(crate) fn reduced_relaxation(&self) -> Option<&Lp> {
        self.reduced_relaxation.get()
    }

    /// The same state for a search whose node propagation reduces by `lexperms`.
    pub(crate) fn with_lexperms(mut self, lexperms: &'a [LexPerm]) -> Self {
        self.lexperms = lexperms;
        self
    }

    /// The permutations lexicographic reduction propagates.
    #[inline]
    pub(crate) fn lexperms(&self) -> &'a [LexPerm] {
        self.lexperms
    }

    /// The same state for a search whose node propagation fixes by orbits of `orbital`.
    pub(crate) fn with_orbital(mut self, orbital: &'a [Vec<u32>]) -> Self {
        self.orbital = orbital;
        self
    }

    /// The generators orbital fixing reads: none once the root kept their chain
    /// ([`Self::keep_chain`]), since a component is handled by the chain or at the nodes, never
    /// by both.
    #[inline]
    pub(crate) fn orbital(&self) -> &'a [Vec<u32>] {
        match self.chain_kept.get() {
            Some((true, _)) => &[],
            _ => self.orbital,
        }
    }

    /// The same state for a search whose root chooses between `chain` and orbital fixing over
    /// the generators given to [`Self::with_orbital`].
    pub(crate) fn with_chain(mut self, chain: Option<&'a ChainOffer>) -> Self {
        self.chain = chain;
        self
    }

    /// The chain the root has still to choose over: `None` without an offer, or once chosen.
    pub(crate) fn chain_offer(&self) -> Option<&'a ChainOffer> {
        self.chain.filter(|_| self.chain_kept.get().is_none())
    }

    /// Record the root's choice (the first call wins; the lead makes it once, before any node
    /// is propagated): `kept` keeps the chain and turns orbital fixing off, and `secs` is what
    /// the read took.
    pub(crate) fn keep_chain(&self, kept: bool, secs: f64) {
        let _ = self.chain_kept.set((kept, secs));
    }

    /// The root's choice and the seconds its read took, once it has chosen.
    pub(crate) fn chain_kept(&self) -> Option<(bool, f64)> {
        self.chain_kept.get().copied()
    }

    /// Candidates rejected for breaking an indicator.
    pub(crate) fn indicator_rejects(&self) -> u64 {
        self.indicator_rejects.load(Ordering::Relaxed)
    }

    /// Publish the relaxation the nodes solve (the first call wins; the lead makes it once,
    /// before the root basis over it is published).
    pub(crate) fn set_relaxation(&self, lp: Lp) {
        let _ = self.relaxation.set(lp);
    }

    /// The relaxation the nodes solve, when the root published one.
    #[inline]
    pub(crate) fn relaxation(&self) -> Option<&Lp> {
        self.relaxation.get()
    }

    /// Publish the root LP's optimal basis and the simplex iterations its LPs took (the first
    /// call wins; the lead makes it once).
    pub(crate) fn publish_root(&self, basis: &[BasisStatus], lp_iters: u64) {
        let _ = self.root_basis.set(basis.into());
        let _ = self.root_lp_iters.set(lp_iters);
    }

    /// The root LP's optimal basis, once the lead has published it.
    pub(crate) fn root_basis(&self) -> Option<&[BasisStatus]> {
        self.root_basis.get().map(|b| &**b)
    }

    /// The simplex iterations of the root's LPs; `0` until the lead has published the root.
    pub(crate) fn root_lp_iters(&self) -> u64 {
        self.root_lp_iters.get().copied().unwrap_or(0)
    }

    /// Whether the racers solve their node LPs on a persistent handle.
    /// The search's branch history, sized for a model of `cols` columns ([`BranchHistory`]).
    pub(crate) fn history(&self, cols: usize) -> BranchHistory {
        self.history.ensure(cols);
        self.history.clone()
    }

    pub(crate) fn node_handle(&self) -> bool {
        self.opts.node_handle
    }

    /// The rows of `relax` — the relaxation the nodes solve, final once the root is done — for
    /// node propagation; the first caller builds them.
    pub(crate) fn row_view(&self, relax: &Lp) -> &RowView {
        self.row_view.get_or_init(|| RowView::new(relax))
    }

    /// Whether the racers propagate each node's box before its LP.
    pub(crate) fn propagation(&self) -> bool {
        self.opts.propagation
    }

    /// Whether the racers fix columns by reduced cost.
    pub(crate) fn reduced_cost_fixing(&self) -> bool {
        self.opts.reduced_cost_fixing
    }

    /// Publish the root LP's reduced-cost certificate (the first call wins; the lead makes it
    /// once, over the relaxation the nodes solve).
    pub(crate) fn set_root_certificate(&self, cert: Certificate) {
        let _ = self.root_certificate.set(cert);
    }

    /// The root LP's reduced-cost certificate, once the lead has published one.
    pub(crate) fn root_certificate(&self) -> Option<&Certificate> {
        self.root_certificate.get()
    }

    /// The prune rule of this search, whose racers search `lp`: the objective lattice over the
    /// declared integers, and over the implied integers too when
    /// [`Options::implied_integers`] asks for them. Derived once, by the first caller.
    pub(crate) fn prune_rule(&self, lp: &Lp) -> PruneRule {
        *self.rule.get_or_init(|| {
            if self.opts.implied_integers && PruneRule::reads_implied_integers(lp) {
                PruneRule::with_implied(lp, self.implied(lp))
            } else {
                PruneRule::for_model(lp)
            }
        })
    }

    /// The implied integers of `lp`, the model this search's racers search
    /// ([`implied::detect`]). Found once, by the first reader that asks; a search no reader
    /// asks pays nothing.
    pub(crate) fn implied(&self, lp: &Lp) -> &ImpliedIntegers {
        self.implied.get_or_init(|| implied::detect(lp))
    }

    /// `+1.0` for Minimize, `-1.0` for Maximize.
    pub(crate) fn dir(&self) -> f64 {
        self.dir
    }

    /// Racers in this search.
    #[inline]
    /// Racers waiting for work in the pool now.
    pub(crate) fn idle_racers(&self) -> usize {
        self.lock_pool().idle
    }

    pub(crate) fn racers(&self) -> usize {
        self.racers
    }

    pub(crate) fn elapsed(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    /// Seconds left in the global budget; `None` = no limit. `Some(<=0)` = expired.
    pub(crate) fn remaining(&self) -> Option<f64> {
        self.opts.time_limit.map(|t| t - self.elapsed())
    }

    // ---- the incumbent ----------------------------------------------------------------------

    /// The incumbent's key; `+inf` while there is none.
    #[inline]
    pub(crate) fn incumbent_key(&self) -> f64 {
        f64::from_bits(self.inc_key.load(Ordering::Acquire))
    }

    /// The incumbent's objective (model sense), if there is one.
    pub(crate) fn incumbent_objective(&self) -> Option<f64> {
        let k = self.incumbent_key();
        k.is_finite().then_some(self.dir * k)
    }

    /// A copy of the incumbent, for the result.
    pub(crate) fn incumbent(&self) -> Option<Incumbent> {
        self.lock_incumbent().clone()
    }

    fn lock_incumbent(&self) -> MutexGuard<'_, Option<Incumbent>> {
        self.incumbent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Carry `inc`, verified on the model the racers search, to the original model: postsolved
    /// and verified again there when the racers search a presolved model, as it is otherwise.
    /// `None` when the postsolved point fails, which is counted
    /// ([`Solution::postsolve_rejects`](crate::mip::Solution::postsolve_rejects)) and reported:
    /// the candidate is dropped and never reaches the incumbent.
    ///
    /// On a search with indicators the slacks are dropped instead, the point verified on the
    /// original, and every indicator checked; a candidate that breaks one is counted
    /// ([`Solution::indicator_rejects`](crate::mip::Solution::indicator_rejects)) and dropped
    /// quietly — a heuristic proposes such points in the normal course.
    pub(crate) fn to_original(&self, inc: Incumbent) -> Option<Incumbent> {
        let x = match (self.post, self.sides) {
            (Some(post), _) => post(&inc.x),
            (None, Some(sides)) => sides.strip(&inc.x),
            (None, None) => return Some(inc),
        };
        let verified = incumbent::verify(self.orig, &x, self.opts.int_tol, self.opts.feas_tol);
        if let (Some(v), Some(sides)) = (&verified, self.sides)
            && !sides.hold(&v.x, self.opts.int_tol, self.opts.feas_tol)
        {
            self.indicator_rejects.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if verified.is_none() {
            self.postsolve_rejects.fetch_add(1, Ordering::Relaxed);
            crate::mip::reporter::note!(
                "einheit mip: a candidate verified on the presolved model FAILED verification on \
                 the original model once postsolved (correctness alarm); it was rejected"
            );
        }
        verified
    }

    /// Whether the racers search a presolved model.
    pub(crate) fn presolved(&self) -> bool {
        self.post.is_some()
    }

    /// Candidates [`Self::to_original`] rejected.
    pub(crate) fn postsolve_rejects(&self) -> u64 {
        self.postsolve_rejects.load(Ordering::Relaxed)
    }

    /// Record that `found` installed an incumbent of `objective` ([`Found`]). Measurement only.
    #[cfg(feature = "stats")]
    pub(crate) fn record_found(&self, objective: f64, found: Found) {
        let at = self.start.elapsed().as_secs_f64();
        self.trail
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((at, objective, found));
    }

    /// Install a VERIFIED original-space point if it beats the incumbent; `true` when it did.
    /// `publish` sends it to level 2 (a point taken from level 2 is not sent back).
    pub(crate) fn offer(&self, inc: Incumbent, publish: bool) -> bool {
        let key = self.dir * inc.objective;
        let mut slot = self.lock_incumbent();
        if key >= self.incumbent_key() {
            return false;
        }
        if publish && let Some(l2) = &self.opts.level2 {
            l2.publish(&SharedIncumbent {
                objective: inc.objective,
                x: inc.x.clone(),
            });
        }
        *slot = Some(inc);
        self.inc_key.store(key.to_bits(), Ordering::Release);
        self.fj_incumbent.store(false, Ordering::Release);
        drop(slot);
        // No point of the model has a key below the objective's floor: one at it is optimal.
        if key <= self.floor_key {
            self.halt(Halt::Proven);
        } else {
            self.halt_within_gap(key);
        }
        true
    }

    /// The gap limit read where an incumbent lands ([`Options::mip_gap`]): with several racers,
    /// one that brings the proof within the limit halts the search at once, rather than at the
    /// next loop top of a racer, which a slow node can hold for seconds. The bound is every
    /// racer's published slot and the node pool's, which cover every open node: a racer
    /// publishes the nodes it takes before the lock that removed them is released, so the read
    /// may be low, never high. A frontier at or past the incumbent is left to close the proof.
    fn halt_within_gap(&self, key: f64) {
        if self.opts.mip_gap <= 0.0 || self.racers == 1 {
            return;
        }
        let bound = self.open_bound(self.racers, f64::INFINITY);
        let raw = key - bound;
        if bound.is_finite() && raw > 0.0 && raw / key.abs().max(1.0) <= self.opts.mip_gap {
            self.halt(Halt::Gap);
        }
    }

    /// Take level 2's best point if it beats the incumbent: verify it on the original model first
    /// and count it as imported or rejected. `true` when it was installed.
    pub(crate) fn pull_level2(&self) -> bool {
        let Some(l2) = &self.opts.level2 else {
            return false;
        };
        let Some(shared) = l2.best() else {
            return false;
        };
        if shared.x.len() != self.orig.num_cols()
            || self.dir * shared.objective >= self.incumbent_key()
        {
            return false;
        }
        let verified =
            incumbent::verify(self.orig, &shared.x, self.opts.int_tol, self.opts.feas_tol).filter(
                |inc| {
                    self.sides
                        .is_none_or(|s| s.hold(&inc.x, self.opts.int_tol, self.opts.feas_tol))
                },
            );
        match verified {
            Some(inc) => {
                #[cfg(feature = "stats")]
                let objective = inc.objective;
                let installed = self.offer(inc, false);
                if installed {
                    #[cfg(feature = "stats")]
                    self.record_found(objective, Found::Offered);
                    self.level2_imports.fetch_add(1, Ordering::Relaxed);
                }
                installed
            }
            None => {
                self.level2_rejects.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    pub(crate) fn level2_counts(&self) -> (u64, u64) {
        (
            self.level2_imports.load(Ordering::Relaxed),
            self.level2_rejects.load(Ordering::Relaxed),
        )
    }

    // ---- budgets and the halt ---------------------------------------------------------------

    /// Count `n` solved nodes; returns the total after them.
    #[inline]
    pub(crate) fn add_nodes(&self, n: u64) -> u64 {
        self.nodes.fetch_add(n, Ordering::Relaxed) + n
    }

    pub(crate) fn nodes(&self) -> u64 {
        self.nodes.load(Ordering::Relaxed)
    }

    /// Whether a controller asked to stop, [`Options::interrupt`] was raised, or the search this
    /// one runs inside halted.
    #[inline]
    pub(crate) fn stop_requested(&self) -> bool {
        self.pump.as_ref().is_some_and(EventPump::stop_requested)
            || self
                .opts
                .interrupt
                .is_some_and(|f| f.load(Ordering::Relaxed))
            || self.outer.is_some_and(|h| h.load(Ordering::Relaxed) != 0)
    }

    /// End the search for every racer with `h`, unless a reason is already recorded.
    pub(crate) fn halt(&self, h: Halt) {
        let _ = self
            .halt
            .compare_exchange(0, h as u8, Ordering::AcqRel, Ordering::Acquire);
        self.halted_flag.store(true, Ordering::Release);
        if self.racers > 1 {
            self.work.notify_all();
        }
    }

    /// Whether the search has halted. One relaxed load.
    #[inline]
    pub(crate) fn halted(&self) -> bool {
        self.halt.load(Ordering::Relaxed) != 0
    }

    /// The reason the search halted, once it has.
    pub(crate) fn halt_reason(&self) -> Option<Halt> {
        Halt::from_code(self.halt.load(Ordering::Acquire))
    }

    // ---- work sharing -----------------------------------------------------------------------

    /// Whether some idle racer waits for a node the pool does not hold. One relaxed load.
    #[inline]
    pub(crate) fn hungry(&self) -> bool {
        self.hunger.load(Ordering::Relaxed) > 0
    }

    fn lock_pool(&self) -> MutexGuard<'_, Pool> {
        self.pool.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set_hunger(&self, pool: &Pool) {
        self.hunger.store(
            pool.idle
                .saturating_sub(pool.nodes.len() + pool.segments.len()),
            Ordering::Relaxed,
        );
    }

    /// Publish racer `me`'s lowest open bound key and its open-node count. The bound must cover
    /// every node the racer holds, including one it is solving.
    #[inline]
    pub(crate) fn publish_open(&self, me: usize, bound_key: f64, open: usize) {
        self.bounds[me].store(bound_key.to_bits(), Ordering::Release);
        self.open[me].store(open, Ordering::Relaxed);
    }

    /// Racer `me` starts work beside the search before it joins it (probing that races the
    /// root). It holds no node, so the proof may close while it works: the search no longer
    /// waits for it to become idle.
    pub(crate) fn begin_side_work(&self, me: usize) {
        let mut pool = self.lock_pool();
        self.publish_open(me, f64::INFINITY, 0);
        pool.side += 1;
        drop(pool);
        // A racer waiting for work re-checks the proof.
        self.work.notify_all();
    }

    /// Side work is done ([`Shared::begin_side_work`], or a [`Work::Heur`] point); the racer
    /// joins the search next.
    pub(crate) fn end_side_work(&self) {
        let mut pool = self.lock_pool();
        pool.side -= 1;
    }

    /// Put a node in the pool for an idle racer.
    pub(crate) fn donate(&self, node: Donated) {
        let mut pool = self.lock_pool();
        pool.nodes.push(node);
        self.set_hunger(&pool);
        drop(pool);
        self.donations.fetch_add(1, Ordering::Relaxed);
        self.work.notify_one();
    }

    /// Put a segment of spilled open nodes in the pool's cold tier for an idle racer. The donor's
    /// published bound covered it until now; from here the pool does, under the same lock.
    pub(crate) fn donate_segment(&self, segment: SegmentFile) {
        let mut pool = self.lock_pool();
        pool.segments.push(segment);
        self.set_hunger(&pool);
        drop(pool);
        self.work.notify_one();
    }

    /// Racer `me` has nothing left: wait for a donated node. `None` when the search halted —
    /// by this call when every racer is idle and the pool is empty (the proof closed) or a budget
    /// or controller ended it while waiting, or by another racer.
    pub(crate) fn wait_for_work(&self, me: usize) -> Option<Work> {
        let mut pool = self.lock_pool();
        // A waiting racer holds nothing.
        self.publish_open(me, f64::INFINITY, 0);
        pool.idle += 1;
        let got = loop {
            if self.halted() {
                break None;
            }
            let best = pool
                .nodes
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.bound_key.total_cmp(&b.1.bound_key))
                .map(|(i, _)| i);
            if let Some(i) = best {
                let node = pool.nodes.swap_remove(i);
                // Cover the node in this racer's slot before the lock that removed it is released.
                self.publish_open(me, node.bound_key, 0);
                break Some(Work::Node(node));
            }
            // The cold tier, once no warm node is left: the segment with the best bound.
            let coldest = pool
                .segments
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.best.total_cmp(&b.1.best))
                .map(|(i, _)| i);
            if let Some(i) = coldest {
                let segment = pool.segments.swap_remove(i);
                let open = usize::try_from(segment.leaves).unwrap_or(usize::MAX);
                self.publish_open(me, segment.best, open);
                break Some(Work::Segment(segment));
            }
            // A child LP of the root's branching, posted while the lead decides it.
            if let Some(claimed) = self.claim_posted() {
                break Some(Work::Probe(Box::new(claimed)));
            }
            // No racer holds a node: every one waits here or works beside the search.
            if pool.idle + pool.side == self.racers {
                self.halt(Halt::Proven);
                break None;
            }
            if self.stop_requested() {
                self.halt(Halt::Stopped);
                break None;
            }
            if self.remaining().is_some_and(|r| r <= 0.0) {
                self.halt(Halt::Time);
                break None;
            }
            // A racer no node is coming for runs the heuristics queue's point instead. It holds
            // no node while it does, so the proof may close without it.
            if let Some(job) = self.idle_job(me, pool.idle) {
                pool.side += 1;
                break Some(Work::Heur(job));
            }
            self.set_hunger(&pool);
            pool = self
                .work
                .wait_timeout(pool, IDLE_POLL)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        };
        pool.idle -= 1;
        self.set_hunger(&pool);
        got
    }

    fn lock_board(&self) -> MutexGuard<'_, Board> {
        self.board.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next unclaimed task of the open batch, with its options. Called by a waiting racer
    /// under the pool lock; the board's lock is always taken after the pool's.
    pub(crate) fn claim_posted(&self) -> Option<Claimed> {
        let mut board = self.lock_board();
        if !board.open || board.next >= board.tasks.len() {
            return None;
        }
        let index = board.next;
        board.next += 1;
        Some(Claimed {
            ticket: board.ticket,
            index,
            task: board.tasks[index],
            opts: board.opts.clone().unwrap_or_default(),
        })
    }

    /// The lowest bound key open anywhere in the search, given racer `me`'s own (`own`, which
    /// covers a node it is solving). Read under the pool lock, so a node in transit is counted.
    pub(crate) fn open_bound(&self, me: usize, own: f64) -> f64 {
        if self.racers == 1 {
            return own;
        }
        let pool = self.lock_pool();
        let mut k = own;
        for (i, b) in self.bounds.iter().enumerate() {
            if i != me {
                k = k.min(f64::from_bits(b.load(Ordering::Acquire)));
            }
        }
        for n in &pool.nodes {
            k = k.min(n.bound_key);
        }
        for s in &pool.segments {
            k = k.min(s.best);
        }
        k
    }

    /// Open nodes across the search, given racer `me`'s own count.
    pub(crate) fn open_nodes(&self, me: usize, own: usize) -> usize {
        if self.racers == 1 {
            return own;
        }
        let pooled = {
            let pool = self.lock_pool();
            pool.nodes.len() + cold_nodes(&pool)
        };
        let others: usize = self
            .open
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != me)
            .map(|(_, o)| o.load(Ordering::Relaxed))
            .sum();
        own + others + pooled
    }

    /// The pool's leftovers once the racers stopped: their lowest bound key and their count.
    pub(crate) fn pooled(&self) -> (f64, usize) {
        let pool = self.lock_pool();
        let k = pool
            .nodes
            .iter()
            .map(|n| n.bound_key)
            .chain(pool.segments.iter().map(|s| s.best))
            .fold(f64::INFINITY, f64::min);
        (k, pool.nodes.len() + cold_nodes(&pool))
    }

    /// Nodes donated from one racer to another.
    pub(crate) fn donations(&self) -> u64 {
        self.donations.load(Ordering::Relaxed)
    }

    // ---- memory -----------------------------------------------------------------------------

    /// Read the process's memory against the limit, with `reserve` more bytes of address space
    /// asked for (the caller's own tree's next growth), and mark memory tight at the soft
    /// threshold; returns the grade and the share of the limit read. Stopping at
    /// [`Pressure::Full`] is the caller's move.
    pub(crate) fn check_memory(&self, reserve: u64) -> (Pressure, f64) {
        let (p, load) = self.memory.reading(reserve);
        if p != Pressure::Normal {
            self.memory_tight.store(true, Ordering::Relaxed);
        }
        (p, load)
    }

    /// The directory this search spills into, made on the first call; `None` when it is refused.
    pub(crate) fn spill_dir(&self) -> Option<&SpillDir> {
        self.spill_dir
            .get_or_init(|| {
                SpillDir::new(self.opts.spill_dir.as_deref(), self.opts.spill_disk_limit).ok()
            })
            .as_ref()
    }

    /// Whether memory has been tight: newly stored children carry no basis. One relaxed load.
    #[inline]
    pub(crate) fn memory_tight(&self) -> bool {
        self.memory_tight.load(Ordering::Relaxed)
    }

    /// Nodes a racer solves between two readings.
    pub(crate) fn memory_every(&self) -> u64 {
        self.memory.every
    }

    /// The limit, as reported: the smaller budget in bytes.
    pub(crate) fn memory_limit(&self) -> Option<u64> {
        self.memory.limit.bytes()
    }
}

impl ProbeHelpers for Shared<'_> {
    fn post(&self, tasks: &[ProbeTask], opts: &LpOptions) -> u64 {
        let ticket = {
            let mut board = self.lock_board();
            board.ticket += 1;
            board.open = true;
            board.tasks.clear();
            board.tasks.extend_from_slice(tasks);
            board.opts = Some(opts.clone());
            board.next = 0;
            board.outcomes.clear();
            board.outcomes.resize(tasks.len(), None);
            board.ticket
        };
        // Wake the racers waiting for work: they claim the tasks.
        self.work.notify_all();
        ticket
    }

    fn claim(&self, ticket: u64) -> Option<(usize, ProbeTask)> {
        let mut board = self.lock_board();
        if !board.open || board.ticket != ticket || board.next >= board.tasks.len() {
            return None;
        }
        let i = board.next;
        board.next += 1;
        Some((i, board.tasks[i]))
    }

    fn finish(&self, ticket: u64, i: usize, outcome: ProbeOutcome) {
        let mut board = self.lock_board();
        if board.ticket == ticket && i < board.outcomes.len() {
            board.outcomes[i] = Some(outcome);
        }
        drop(board);
        self.board_done.notify_all();
    }

    fn outcome(&self, ticket: u64, i: usize) -> Option<ProbeOutcome> {
        let board = self.lock_board();
        if board.ticket != ticket || i >= board.outcomes.len() {
            return None;
        }
        if let Some(o) = board.outcomes[i] {
            return Some(o);
        }
        if i >= board.next {
            return None; // unclaimed: the caller solves it
        }
        let board = self
            .board_done
            .wait_timeout(board, OUTCOME_POLL)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
        board.outcomes[i]
    }

    fn close(&self, ticket: u64) {
        let mut board = self.lock_board();
        if board.ticket == ticket {
            board.open = false;
            board.next = board.tasks.len();
        }
    }
}

/// Points the solution pool keeps besides the incumbent. Provisional, not fitted: enough for a
/// few crossovers per incumbent on the heuristics worker, which runs one sub-MIP at a time.
pub(crate) const POOL: usize = 4;

/// The least key `dir · (c·x + c₀)` takes over `lp`'s column bounds, ignoring its rows: each
/// column at the bound its key coefficient prefers. `-inf` when that bound is infinite.
fn floor_key(lp: &Lp, dir: f64) -> f64 {
    let mut key = dir * lp.obj_offset;
    for (j, &c) in lp.obj.iter().enumerate() {
        let c = dir * c;
        if c > 0.0 {
            key += c * lp.col_lower[j];
        } else if c < 0.0 {
            key += c * lp.col_upper[j];
        }
        if key.is_nan() || key == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
    }
    key
}
