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
use crate::lp::{Model, Options as LpOptions};

use crate::mip::brancher::{BranchHistory, ProbeHelpers, ProbeLedger, ProbeOutcome, ProbeTask};
use crate::mip::conflict::SharedProofs;
use crate::mip::cuts::Cut;
use crate::mip::cuts::implbd::VarBounds;
use crate::mip::implied::{self, ImpliedIntegers};
use crate::mip::incumbent::{self, Incumbent};
use crate::mip::indicator::Sides;
#[cfg(test)]
use crate::mip::job_data::JobItem;
use crate::mip::job_queue::{Posted, ValueQueue};
use crate::mip::level2::SharedIncumbent;
use crate::mip::lexred::LexPerm;
use crate::mip::live::{Binding, LiveRows, PathRows, Version};
use crate::mip::memory::{MemoryWatch, Pressure};
use crate::mip::orbitope::PackingOrbitope;
use crate::mip::plugin::HeurTime;
use crate::mip::probing::Implications;
use crate::mip::probing::ProbeReport;
use crate::mip::propagate::{Infeasible, RowView};
use crate::mip::prune::PruneRule;
use crate::mip::pump::EventPump;
use crate::mip::redcost::Certificate;
use crate::mip::reporter::HeuristicsQueue;
use crate::mip::reporter::Workers;
use crate::mip::schedule::{self, Ledger};
use crate::mip::spill::{Batch, NodeSpillIo, SpillDir, SpillStats};
use crate::mip::symmetry::ChainOffer;
use crate::mip::tree::Tree;
use crate::mip::tree::{Basis, BranchStep};
use crate::mip::{Crew, Options};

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
    /// Batches of open nodes racers donated ([`Shared::push_batch`]): in memory, on disk, or
    /// being read back by the pool's I/O thread. Taken after every warm node.
    batches: Vec<Held>,
    /// Racers waiting for work.
    idle: usize,
    /// Racers doing work beside the search (probing that races the root, or a point of the
    /// heuristics queue): they hold no node, so the proof may close without them, but they take
    /// no node either.
    side: usize,
    /// Of those, the racers running heuristics: a point of the queue or the pool's start work.
    heur: usize,
}

/// The halt of a search that runs another inside it ([`Shared::within`]): its halt code, read
/// between stages, and its halted flag, for an LP solve to stop on.
pub(crate) struct OuterHalt<'a> {
    pub(crate) code: &'a AtomicU8,
    pub(crate) flag: Arc<AtomicBool>,
}

impl OuterHalt<'_> {
    pub(crate) fn halted(&self) -> bool {
        self.code.load(Ordering::Relaxed) != 0
    }
}

/// A batch the pool holds: in memory and ready to take, written to disk by the pool's I/O
/// thread, on its way back from disk, or lost on that way.
enum Held {
    Ready(Batch),
    Disk {
        id: u64,
        best: f64,
        open: u64,
    },
    Reading {
        id: u64,
        best: f64,
        open: u64,
    },
    /// A batch that could not be read back. Its nodes are not searched, so the search stops;
    /// its bound stays in the search's bound and its nodes in the open count.
    Lost {
        best: f64,
        open: u64,
    },
}

impl Held {
    fn best(&self) -> f64 {
        match self {
            Held::Ready(b) => b.best(),
            Held::Disk { best, .. } | Held::Reading { best, .. } | Held::Lost { best, .. } => *best,
        }
    }

    fn open(&self) -> u64 {
        match self {
            Held::Ready(b) => b.open(),
            Held::Disk { open, .. } | Held::Reading { open, .. } | Held::Lost { open, .. } => *open,
        }
    }
}

/// The open nodes the pool's batches hold.
fn batched_nodes(pool: &Pool) -> usize {
    pool.batches
        .iter()
        .map(|b| usize::try_from(b.open()).unwrap_or(usize::MAX))
        .sum()
}

/// The least number of variable bounds the implied-bound table may hold, whatever the model's
/// nonzeros: a bound costs 32 bytes. Provisional, not fitted.
const VAR_BOUNDS_FLOOR: usize = 100_000;

/// What a waiting racer gets: a donated node, a batch of open nodes from the pool, a child LP of
/// the root's branching to solve, or a point the heuristics queue holds ([`HeurTime::Idle`]).
pub(crate) enum Work {
    Node(Donated),
    Batch(Batch),
    /// A tree a racer parked when it went to the heuristics pool, taken whole.
    Tree(Box<Tree>),
    Probe(Box<Claimed>),
    Heur(HeurJob),
    /// The worker pool's start: the heuristics a dedicated worker would run from its first
    /// moment (feasibility jump, parallel tempering), taken by the first waiting racer.
    Start,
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

/// The batches the pool keeps in memory, ready for a racer to take without waiting; beyond them
/// the worst go to disk, and while fewer are ready the best on disk is read back ahead.
/// Provisional, not fitted.
const L1_READY: usize = 2;

/// The share of the memory limit the pool's disk may owe, in bytes sent to its I/O thread and not
/// yet written, before the pool refuses racers' donations: one sixteenth. Provisional, not fitted.
const L1_BACKLOG: u64 = 16;

/// The backlog the pool allows without a known memory limit. Provisional, not fitted.
pub(crate) const L1_BACKLOG_BYTES: u64 = 256 << 20;

/// Whether `queued` bytes sent to the pool's I/O thread and not yet written are more than the pool
/// allows under a memory limit of `limit` bytes ([`L1_BACKLOG`], [`L1_BACKLOG_BYTES`]).
pub(crate) fn backlog_full(queued: u64, limit: Option<u64>) -> bool {
    queued > limit.map_or(L1_BACKLOG_BYTES, |b| b / L1_BACKLOG)
}

/// Maps a point of the presolved model to the original model: the reduction log's postsolve.
pub(crate) type Postsolve<'a> = &'a (dyn Fn(&[f64]) -> Vec<f64> + Sync);

/// What found an incumbent: the search's own leaves and dives, or one of its heuristics. The
/// full-screen display names it beside each new incumbent, and `--stats` beside each installed
/// incumbent when the `stats` feature is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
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
    /// A mutation of the incumbent.
    Mutation,
    /// Feasibility jump.
    FeasibilityJump,
    /// The local MIP search around the incumbent.
    LocalMip,
    /// Parallel tempering.
    Tempering,
    /// A point a plugin or another level offered.
    Offered,
    /// The incumbent a restart carried over from the search before it.
    Carried,
}

impl Found {
    /// Every source, in declaration order: `ALL[found as usize] == found`.
    const ALL: [Found; 15] = [
        Found::Leaf,
        Found::Dive,
        Found::FixPropagate,
        Found::Pump,
        Found::Rounding,
        Found::SubMip,
        Found::ClosedRens,
        Found::Proximity,
        Found::Crossover,
        Found::Mutation,
        Found::FeasibilityJump,
        Found::LocalMip,
        Found::Tempering,
        Found::Offered,
        Found::Carried,
    ];

    /// The source stored as `code` ([`Shared::found_by`]): `found as u8 + 1`, 0 for none.
    fn decode(code: u8) -> Option<Found> {
        Found::ALL.get(usize::from(code).checked_sub(1)?).copied()
    }

    /// The lowercase token the display and `--stats` print.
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
            Found::Mutation => "mutation",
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
    orig: &'a Model,
    /// The postsolve from the model the racers search to [`Self::orig`], when that model is a
    /// presolved one; `None` when the racers search the original.
    post: Option<Postsolve<'a>>,
    /// Candidates that passed on the searched model and failed on the original once postsolved.
    postsolve_rejects: AtomicU64,
    /// Postsolved candidates the original rejected that a re-solve of their continuous columns
    /// carried onto it ([`Self::to_original`]).
    postsolve_repairs: AtomicU64,
    /// What the children of every racer's branchings did ([`BranchHistory`]).
    history: BranchHistory,
    /// What strong branching has cost every racer against their other LPs ([`ProbeLedger`]).
    probe_ledger: ProbeLedger,
    /// The model's indicators, when it has any: the racers then search the model with a slack
    /// column appended per indicator side ([`crate::mip::indicator`]), and a candidate is carried back
    /// to [`Self::orig`] by dropping the slacks and checked against every indicator.
    sides: Option<&'a Sides>,
    /// The packing orbitopes symmetry handling found on the searched model, which node
    /// propagation fixes by ([`crate::mip::orbitope`]).
    orbitopes: &'a [PackingOrbitope],
    /// The searched model with the orbitopes' triangle fixed ([`crate::mip::orbitope::reduced`]),
    /// when there is an orbitope: what the heuristics search before the root has a relaxation.
    reduced: Option<&'a Model>,
    /// The relaxation the nodes solve with the orbitopes' triangle fixed: what the heuristics
    /// search once the lead has published it, after the root's cut loop.
    reduced_relaxation: OnceLock<Model>,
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
    /// What found the incumbent: `Found as u8 + 1`, 0 before the first. Written by
    /// [`Self::offer`] beside [`Self::inc_key`], read lock-free by the reporter.
    found_by: AtomicU8,
    /// The key of the last incumbent the lead told its reporter about ([`Self::unreported`]).
    reported_key: AtomicU64,
    incumbent: Mutex<Option<Incumbent>>,
    /// Nodes solved by every racer (root and probe nodes included).
    nodes: AtomicU64,
    level2_imports: AtomicU64,
    level2_rejects: AtomicU64,
    /// The event pump to [`Options::callbacks`]; `None` when there are none.
    pub(crate) pump: Option<EventPump>,

    racers: usize,
    /// The search's threads as its options resolve them ([`Options::crew`]), read once here so
    /// the pool's checks between nodes stay atomic loads.
    crew: Crew,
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
    relaxation: OnceLock<Model>,
    /// How many rows of the root's cut pool joined the tree as live rows
    /// ([`Shared::hand_root_pool_to_tree`]).
    root_rows: AtomicUsize,
    /// The root's pool and the search paths' versions ([`Shared::hand_root_pool_to_paths`]).
    path_rows: OnceLock<PathRows>,
    /// The rows of the relaxation the nodes solve, transposed for propagation: built once, by
    /// the first racer that propagates a node, after the relaxation is final.
    row_view: OnceLock<RowView>,
    /// The variable bounds the searched model's rows imply, for the node cut loop's
    /// implied-bound cuts ([`Options::implied_bound_cuts`]): built once, by the first racer
    /// that separates a node.
    var_bounds: OnceLock<VarBounds>,
    /// The root LP's reduced-cost certificate over the root box ([`Options::reduced_cost_fixing`]),
    /// published once by the lead: every racer re-derives the global bounds it implies whenever
    /// the incumbent improves.
    root_certificate: OnceLock<Certificate>,
    memory: MemoryWatch,
    /// The pool's I/O thread, which writes the batches the pool cannot keep in memory and reads
    /// them back ahead ([`Options::spill`]); started by the first batch that goes to disk, `None`
    /// inside when it was refused (a memory-backed file system, no cache directory known, no
    /// thread).
    node_spill: OnceLock<Option<NodeSpillIo>>,
    /// The best bound key among the pool's batches (`f64` bits; `+inf` when there is none), for a
    /// racer's check without the lock ([`Shared::l1_best_key`]).
    l1_best: AtomicU64,
    /// Open nodes in the pool's batches, mirrored outside the lock.
    l1_open: AtomicUsize,
    /// What the pool did with its batches: pruned unread, the most open nodes held, read failures.
    l1_stats: Mutex<SpillStats>,
    /// Set once a reading reaches [`crate::mip::memory::SOFT`] of the limit; never cleared. While set,
    /// newly stored children carry no basis.
    memory_tight: AtomicBool,
    /// Whether the lead's root may ask for a restart ([`Options::restart`]): the caller can
    /// run the restarted search, and has restarts left.
    restart_allowed: bool,
    /// Probe sets the cutoff prober ran ([`Options::probing_cutoff`]).
    ///
    /// [`Options::probing_cutoff`]: crate::mip::Options::probing_cutoff
    cutoff_probes: AtomicU64,
    /// The bounds the last cutoff probe that did not prove the incumbent established
    /// ([`Options::probing_cutoff_fixings`]), and how many times they have been replaced.
    cutoff_bounds: std::sync::RwLock<Arc<Vec<(usize, f64, f64)>>>,
    cutoff_bounds_version: AtomicU64,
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
    /// Whether this search restarts an earlier one, whose root bound raised the floor
    /// ([`Self::with_floor`]).
    restarted: bool,
    /// Set when the search halts, for the lead's root LP to stop on ([`Self::halted_flag`]).
    halted_flag: Arc<AtomicBool>,
    /// Whether the incumbent is feasibility jump's, which reads no objective
    /// ([`Self::incumbent_is_fj`]).
    fj_incumbent: AtomicBool,
    /// The bounds probing established, once the lead has made them global: every node applies
    /// them to its box, as it does the root's reduced-cost bounds.
    probe_bounds: OnceLock<Vec<(usize, f64, f64)>>,
    /// The heuristics queue ([`Options::heuristic_queue`]): one point waiting to be run.
    heur_job: Mutex<Option<HeurJob>>,
    /// Whether `heur_job` holds a point, read without the lock.
    heur_posted: AtomicBool,
    /// The node jobs, when the queue holds more than one ([`Options::heuristic_queue_capacity`]):
    /// lock-free, a racer never blocks on it, and a full queue drops its oldest job. `heur_job`
    /// then holds only the root's job.
    heur_jobs: Option<ValueQueue<HeurJob>>,
    /// Node jobs run, and those that installed an incumbent ([`Options::heuristic_queue_post_yield`]).
    node_jobs_run: AtomicUsize,
    node_jobs_paid: AtomicUsize,
    /// The incumbent's key, as bits, that the last node job found nothing against; `NaN` when the
    /// last one paid or none ran ([`Options::heuristic_queue_post_novelty`]).
    missed_at: AtomicU64,
    /// Whether racers move between the tree and the queue ([`Options::heuristic_pool`]).
    heuristic_pool: bool,
    /// Racers that left their tree for the queue, and the most at once.
    pool_members: AtomicUsize,
    /// Each node job's features and outcome, one JSON line apiece, to the file named by the
    /// `EINHEIT_JOB_LOG` variable: the corpus the queue's value is fitted on (measurement only,
    /// the `stats` feature).
    #[cfg(feature = "stats")]
    job_log: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>>,
    /// The heuristics workers and the jumpers working the queue now.
    pool_standing: AtomicUsize,
    pool_jumping: AtomicUsize,
    /// The heuristics' time budget ([`Options::heuristic_budget_share`]): the node jobs' sub-MIP, Local-MIP,
    /// then one arm per plugin heuristic in [`Options::heuristics`]' order.
    ledger: Ledger,
    /// Pool members that hold no node: counted once a member's tree is parked, and no longer
    /// before it takes nodes back, so the termination test never counts a racer that holds one.
    pool_empty: AtomicUsize,
    pool_peak: AtomicUsize,
    /// The pool's start work ([`Work::Start`]) is still waiting for a racer.
    start_pending: AtomicBool,
    /// Wakes the heuristics worker when a point is posted.
    heur_ready: Condvar,
    /// Whether the heuristics queue runs ([`Options::heuristic_queue`]).
    heuristic_queue: bool,
    /// Whether racers that would otherwise wait run the queue's points ([`HeurTime::Idle`]),
    /// rather than a worker of its own.
    heur_idle: bool,
    /// Whether a racer runs one of the queue's points ([`HeurTime::Idle`]): they run one at a
    /// time, as on a worker.
    heur_running: AtomicBool,
    /// The halt code of the search this one runs inside as a heuristic, when it does: once that
    /// search halts, this one stops as a controller would stop it.
    outer: Option<&'a AtomicU8>,
    /// The outer search's halted flag, for this search's LP solves to stop on.
    outer_flag: Option<Arc<AtomicBool>>,
    /// Pairs of literals probing proved conflicting before the search, for the clique table
    /// ([`crate::mip::probing::probe_conflicts`]); empty unless clique cuts asked probing for them.
    conflicts: Vec<(u32, u32)>,
    /// The rows conflict analysis learned, for every racer to read
    /// ([`Options::conflict_analysis`]).
    learned: SharedProofs,
    /// The incumbent's point in the searched model's space, kept when a sub-MIP may centre a
    /// neighbourhood on it ([`Options::sub_mip`], [`Options::heuristic_queue`]) or a plugin
    /// component sees it.
    search_point: Mutex<Option<Arc<Vec<f64>>>>,
    /// The incumbent a restarted search starts with, as a point of its own space: the search
    /// it restarts held it in its space, and it is carried through the restart's presolve with
    /// every column held to this model's bounds ([`Self::with_reference`]). It need not be a
    /// point of this model, whose fixings keep only better points; it is what a neighbourhood is
    /// centred on until this search installs a point of its own.
    reference: Option<Arc<Vec<f64>>>,
    /// What the solve's first root took, from the start of its search to the start of its
    /// tree: the yardstick a tree's age is read against when a restart is decided
    /// ([`crate::mip::restart::due`]). A restarted search takes it from the search it restarts;
    /// its own root, which starts from that search's cuts and incumbent, is no measure of what a
    /// root costs.
    root_time: OnceLock<Duration>,
    /// Whether a restart earlier in this solve removed too few columns for the search to
    /// restart on root fixings again ([`Options::restart_min_reduction`]). The root's fixings
    /// are still read at every better incumbent, for the proof they give when they leave no
    /// point.
    restart_spent: bool,
    /// The heuristics worker's record of which neighbourhood a node job searched and whether it
    /// found a better point ([`Options::lns_rotate`], [`LnsRecord`]).
    lns: Mutex<LnsRecord>,
    /// The share of the integer columns the next mutation fixes, as `f64` bits
    /// ([`Options::mutation_adaptive`]).
    mutation_share: AtomicU64,
    /// The key of the incumbent this search started from, when a restart started it; `inf`
    /// otherwise ([`Options::restart_same_incumbent`]).
    seed_key: f64,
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

/// A point promoted for heuristics ([`Options::heuristic_queue`]): a node LP's optimal point, and
/// for the root its basis too. The root's point runs the deferred root heuristics; any other runs
/// the sub-MIP.
pub(crate) struct HeurJob {
    pub(crate) basis: Vec<BasisStatus>,
    pub(crate) x: Vec<f64>,
    pub(crate) root: bool,
    /// The root LP's simplex iterations from a slack basis, on a root job: the bound a
    /// restriction of the root LP may take, which the worker cannot read off its own root.
    pub(crate) root_lp_iters: u64,
    /// A plugin heuristic's job: its index in [`Options::heuristics`]; `None` for the sub-MIP's.
    pub(crate) plugin: Option<u32>,
    /// The node's local column bounds, when the plugin heuristic declares them pinned.
    pub(crate) bounds: Vec<(usize, f64, f64)>,
    /// The node's depth (0 at the root), told to a plugin heuristic with the bounds.
    pub(crate) depth: u32,
    /// What the job's value was computed from ([`JobFeatures`]), kept so its outcome can be
    /// logged beside them for the value's fit (read only by the `stats` build's job log).
    #[cfg_attr(not(feature = "stats"), allow(dead_code))]
    pub(crate) features: JobFeatures,
}

/// A node job's features at post time: the node's promise, its point's integrality, the arm's
/// record, whether the incumbent is untried by the arm, the node's depth and the solve's
/// seconds so far. The queue's value is a function of them.
pub(crate) type JobFeatures = [f32; 6];

impl HeurJob {
    /// Whether the job carries `item` pinned: the items a deferred heuristic declares pinned
    /// ([`crate::mip::job_data`]) must be among these, since nothing else is copied at post time.
    #[cfg(test)]
    pub(crate) fn carries(item: JobItem) -> bool {
        matches!(
            item,
            JobItem::NodePoint | JobItem::RootPoint | JobItem::NodeBasis | JobItem::NodeBounds
        )
    }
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
        orig: &'a Model,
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
        orig: &'a Model,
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
            postsolve_repairs: AtomicU64::new(0),
            history: BranchHistory::default(),
            probe_ledger: ProbeLedger::default(),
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
            found_by: AtomicU8::new(0),
            reported_key: AtomicU64::new(f64::INFINITY.to_bits()),
            incumbent: Mutex::new(None),
            nodes: AtomicU64::new(0),
            level2_imports: AtomicU64::new(0),
            level2_rejects: AtomicU64::new(0),
            pump: EventPump::start(&opts.callbacks),
            racers,
            crew: opts.checked_crew(),
            pool: Mutex::new(Pool {
                nodes: Vec::new(),
                batches: Vec::new(),
                idle: 0,
                side: 0,
                heur: 0,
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
            root_rows: AtomicUsize::new(0),
            path_rows: OnceLock::new(),
            row_view: OnceLock::new(),
            var_bounds: OnceLock::new(),
            root_certificate: OnceLock::new(),
            memory,
            node_spill: OnceLock::new(),
            l1_best: AtomicU64::new(f64::INFINITY.to_bits()),
            l1_open: AtomicUsize::new(0),
            l1_stats: Mutex::new(SpillStats::default()),
            memory_tight: AtomicBool::new(false),
            restart_allowed: false,
            cutoff_probes: AtomicU64::new(0),
            cutoff_bounds: std::sync::RwLock::new(Arc::new(Vec::new())),
            cutoff_bounds_version: AtomicU64::new(0),
            probe: OnceLock::new(),
            probe_taken: AtomicBool::new(false),
            closed_shape: AtomicBool::new(false),
            closed_after_move: AtomicBool::new(false),
            probe_racing: AtomicBool::new(false),
            probe_restarts: Arc::new(AtomicBool::new(false)),
            floor_key: floor_key(orig, dir),
            restarted: false,
            halted_flag: Arc::new(AtomicBool::new(false)),
            fj_incumbent: AtomicBool::new(false),
            probe_bounds: OnceLock::new(),
            heur_job: Mutex::new(None),
            heur_posted: AtomicBool::new(false),
            heur_jobs: (opts.heuristic_queue_capacity > 1)
                .then(|| ValueQueue::new(opts.heuristic_queue_capacity)),
            node_jobs_run: AtomicUsize::new(0),
            node_jobs_paid: AtomicUsize::new(0),
            missed_at: AtomicU64::new(f64::NAN.to_bits()),
            heuristic_pool: false,
            pool_members: AtomicUsize::new(0),
            #[cfg(feature = "stats")]
            job_log: OnceLock::new(),
            pool_standing: AtomicUsize::new(0),
            pool_jumping: AtomicUsize::new(0),
            // Set by `with_budget` below, once the share's inputs are in place.
            ledger: Ledger::new(0.0, 0),
            pool_empty: AtomicUsize::new(0),
            pool_peak: AtomicUsize::new(0),
            start_pending: AtomicBool::new(false),
            heur_ready: Condvar::new(),
            heuristic_queue: false,
            heur_idle: false,
            heur_running: AtomicBool::new(false),
            outer: None,
            outer_flag: None,
            conflicts: Vec::new(),
            learned: SharedProofs::default(),
            search_point: Mutex::new(None),
            reference: None,
            root_time: OnceLock::new(),
            restart_spent: false,
            lns: Mutex::new(LnsRecord::default()),
            mutation_share: AtomicU64::new(crate::mip::submip::MAX_FIXED_SHARE.to_bits()),
            seed_key: f64::INFINITY,
            solutions: Mutex::new(Vec::new()),
            search_installs: AtomicU64::new(0),
            live: LiveRows::default(),
            live_removal: AtomicU64::new(0),
            trusted_rows: Mutex::new(Vec::new()),
            credits: Mutex::new(Credits::default()),
        }
        .with_budget()
    }

    /// Whether the search keeps the incumbent's searched-space point: a sub-MIP centres on it, and
    /// plugin components see it. A lone racer that runs the worker's heuristics itself keeps it as
    /// the queue does: without it every node job's sub-MIP is a RENS around the node's point with
    /// no bound to beat, which finds the incumbent again after every node.
    pub(crate) fn keeps_search_point(&self) -> bool {
        self.opts.sub_mip
            || self.heuristic_queue
            || self.lone_heuristics()
            || !self.opts.heuristics.is_empty()
            || !self.opts.separators.is_empty()
            || !self.opts.lazy.is_empty()
    }

    /// Whether the search's one racer runs the worker's heuristics itself
    /// ([`Options::heuristic_queue_one_racer`]): one racer, the queue option on but no queue, and not run
    /// inside another search.
    pub(crate) fn lone_heuristics(&self) -> bool {
        self.opts.heuristic_queue
            && self.opts.heuristic_queue_one_racer
            && self.racers == 1
            && !self.heuristic_queue
            && !self.nested()
    }

    /// The newest version of the relaxation with the rows added after the root; `None` while none
    /// has been added.
    pub(crate) fn live(&self) -> Option<&Version> {
        self.live.newest()
    }

    /// Add `cuts` to the relaxation every racer solves from its next node on; `base` is the root's
    /// relaxation, and the rows leave again once no node LP has had them binding for `age` nodes
    /// (`0`: never). Returns how many rows had joined before these.
    pub(crate) fn add_live_rows(&self, base: &Model, cuts: &[Cut], age: u64) -> usize {
        self.live.push(base, cuts, age)
    }

    /// Hand the root's frozen cut pool to the tree as live rows that leave by `age`
    /// ([`Options::root_cut_age`](crate::mip::Options::root_cut_age)): `base` is the relaxation
    /// without the pool, and its first version with `cuts` appended is the relaxation the root
    /// solved, row for row, so the root's basis is a basis of that version. Once, by the lead,
    /// before the root's basis is published.
    pub(crate) fn hand_root_pool_to_tree(&self, base: Model, cuts: &[Cut], age: u64) {
        self.set_relaxation(base);
        let base = self
            .relaxation()
            .expect("the relaxation was just published");
        self.live.push(base, cuts, age);
        self.root_rows.store(cuts.len(), Ordering::Release);
    }

    /// Hand the root's frozen cut pool to the search paths
    /// ([`Options::root_cut_path_age`](crate::mip::Options::root_cut_path_age)): `base` is the
    /// relaxation without the pool, and path version 0, `base` with every pool row, is the
    /// relaxation the root solved, row for row. Once, by the lead, before the root's basis is
    /// published.
    pub(crate) fn hand_root_pool_to_paths(&self, base: Model, cuts: Vec<Cut>) {
        self.set_relaxation(base);
        let base = self
            .relaxation()
            .expect("the relaxation was just published");
        let _ = self
            .path_rows
            .set(PathRows::new(base, cuts, crate::mip::driver::PATH_VERSIONS));
    }

    /// The root's pool and the search paths' versions, when its rows leave and return per path.
    pub(crate) fn path_rows(&self) -> Option<&PathRows> {
        self.path_rows.get()
    }

    /// Whether path versions holding `held` bytes leave room for another under the search's
    /// memory limit ([`crate::mip::live::room`]).
    pub(crate) fn path_room(&self, held: u64) -> bool {
        crate::mip::live::room(held, self.memory.limit.bytes())
    }

    /// How many rows of the root's cut pool joined the tree as live rows
    /// ([`Self::hand_root_pool_to_tree`]); `0` when the pool is part of the root's relaxation.
    pub(crate) fn root_rows(&self) -> usize {
        self.root_rows.load(Ordering::Acquire)
    }

    /// The relaxation the root's basis is over: the first version when the root's pool joined the
    /// tree as live rows, the root's relaxation otherwise (`fallback` before one is published).
    pub(crate) fn root_relaxation<'l>(&'l self, fallback: &'l Model) -> &'l Model {
        if let Some(first) = self.path_rows().and_then(|p| p.get(0)) {
            return &first.version.lp;
        }
        if self.root_rows() > 0
            && let Some(first) = self.live.first()
        {
            return &first.lp;
        }
        self.relaxation().unwrap_or(fallback)
    }

    /// A node LP over `version` ended with `status` on the version's live rows: mark the binding
    /// ones, and once every half `age` take the rows out that no node LP has had binding for their
    /// own age (`base` is the root's relaxation), while the versions have room for another. `age`
    /// is the shortest age a row may have; it sets how often marks are written and removals
    /// tried. Returns how many rows left.
    pub(crate) fn age_live_rows(
        &self,
        base: &Model,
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
        self.live.remove_aged(base, now, 1)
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

    /// The same state for a restarted search that carries the incumbent as `point`, in the
    /// searched model's space ([`Self::reference`]).
    /// The same state with the solution pool seeded from `points`, the pool of the search a
    /// restart came from as points of this search's model ([`Self::solutions`]).
    pub(crate) fn with_pool(self, points: Vec<Vec<f64>>) -> Self {
        {
            let mut pool = self
                .solutions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for x in points.into_iter().rev().take(POOL).rev() {
                pool.push(Arc::new(x));
            }
        }
        self
    }

    pub(crate) fn with_reference(mut self, point: Option<Vec<f64>>) -> Self {
        self.reference = point.map(Arc::new);
        self
    }

    /// The same state for a restarted search, with what the solve's first root took
    /// ([`Self::root_time`]).
    pub(crate) fn with_root_time(self, took: Option<Duration>) -> Self {
        if let Some(took) = took {
            let _ = self.root_time.set(took);
        }
        self
    }

    /// The same state for a search that may not restart on root fixings again
    /// ([`Self::restart_spent`]).
    pub(crate) fn with_restart_spent(mut self, spent: bool) -> Self {
        self.restart_spent = spent;
        self
    }

    /// The same state with the objective's floor raised to `key`, when given: a bound every
    /// point of this search lies at or above, such as the root bound of the search a restart
    /// came from. An incumbent at the floor is optimal ([`Self::offer`]).
    pub(crate) fn with_floor(mut self, key: Option<f64>) -> Self {
        if let Some(key) = key {
            self.floor_key = self.floor_key.max(key);
            self.restarted = true;
        }
        self
    }

    /// The same state for a search that restarts an earlier one, when `restarted`.
    pub(crate) fn with_restarted(mut self, restarted: bool) -> Self {
        self.restarted |= restarted;
        self
    }

    /// Whether this search restarts an earlier one ([`Self::with_restarted`]; a restart also
    /// hands it the earlier root's bound as its floor, [`Self::with_floor`]).
    pub(crate) fn restarted(&self) -> bool {
        self.restarted
    }

    /// The share of the integer columns the next mutation fixes ([`Options::mutation_adaptive`]).
    pub(crate) fn mutation_share(&self) -> f64 {
        f64::from_bits(self.mutation_share.load(Ordering::Relaxed))
    }

    /// A mutation fixed at `share` ended `outcome`: the next fixes
    /// [`crate::mip::submip::mutation_share_after`].
    pub(crate) fn record_mutation(&self, share: f64, outcome: crate::mip::submip::Outcome) {
        let next = crate::mip::submip::mutation_share_after(share, outcome);
        self.mutation_share.store(next.to_bits(), Ordering::Relaxed);
    }

    /// The neighbourhood a node job searches next among those `available`
    /// ([`LnsRecord::pick`]); `None` when none is.
    pub(crate) fn lns_pick(&self, available: [bool; LNS_KINDS]) -> Option<usize> {
        self.lns
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pick(available)
    }

    /// Record that a node job searched neighbourhood `kind` and whether it found a better point.
    pub(crate) fn lns_record(&self, kind: usize, won: bool) {
        self.lns
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record(kind, won);
    }

    /// Whether the chain of restarts on root fixings has ended for this solve.
    pub(crate) fn restart_spent(&self) -> bool {
        self.restart_spent
    }

    /// The same state for a search a restart started from an incumbent of key `key`
    /// ([`Self::found_since_restart`]).
    pub(crate) fn with_seed_key(mut self, key: f64) -> Self {
        self.seed_key = key;
        self
    }

    /// Whether this search holds an incumbent better than the one a restart started it from;
    /// `true` for a search no restart started.
    pub(crate) fn found_since_restart(&self) -> bool {
        self.incumbent_key() < self.seed_key
    }

    /// Record what this search's root took, unless the search carries the first root's.
    pub(crate) fn set_root_time(&self, took: Duration) {
        let _ = self.root_time.set(took);
    }

    /// What the solve's first root took, once a root has ended.
    pub(crate) fn root_time(&self) -> Option<Duration> {
        self.root_time.get().copied()
    }

    /// The carried incumbent of a restarted search in the searched model's space, when it has
    /// one: the centre of a neighbourhood while the search has installed no point of its own.
    pub(crate) fn reference(&self) -> Option<Arc<Vec<f64>>> {
        self.reference.clone()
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
        self.heuristic_queue = on;
        self.heur_idle = on && time == HeurTime::Idle;
        self.heuristic_pool = on && self.opts.heuristic_pool && self.heur_jobs.is_some();
        self.start_pending = AtomicBool::new(
            self.heuristic_pool && (self.opts.feasibility_jump || self.opts.tempering),
        );
        self.with_budget()
    }

    /// The same state with the heuristics' ledger at the share this search's shape calls for
    /// ([`Shared::budget_share`]). The ledger is rebuilt before any racer charges it, each time
    /// a builder changes what decides the share.
    fn with_budget(mut self) -> Self {
        self.ledger = Ledger::new(
            self.budget_share(),
            schedule::PLUGINS + self.opts.heuristics.len(),
        );
        self
    }

    /// The heuristics' time budget's share: [`Options::heuristic_budget_share`] when it is set,
    /// and otherwise [`Options::heuristic_budget_share_one_racer`] for a lone racer that runs the
    /// queue's work itself ([`Shared::lone_heuristics`]), which no heuristics worker bounds.
    fn budget_share(&self) -> f64 {
        if self.opts.heuristic_budget_share > 0.0 || !self.lone_heuristics() {
            self.opts.heuristic_budget_share
        } else {
            self.opts.heuristic_budget_share_one_racer
        }
    }

    /// Whether the search runs the worker pool: every thread a racer, any of them working the
    /// heuristics queue for a time, and no dedicated worker ([`Options::heuristic_pool`]).
    #[cfg(test)]
    pub(crate) fn heuristic_pool(&self) -> bool {
        self.heuristic_pool
    }

    /// Claim the pool's start work ([`Work::Start`]): `true` once, for the first racer that asks.
    fn claim_start(&self) -> bool {
        self.start_pending.swap(false, Ordering::AcqRel)
    }

    /// The jobs waiting in the node-job queue.
    pub(crate) fn queue_len(&self) -> usize {
        self.heur_jobs.as_ref().map_or(0, ValueQueue::len)
    }

    /// The heuristic workers: threads that leave the tree for the queue for good
    /// ([`Options::heuristic_workers`], resolved by [`Options::crew`]); never so many that no
    /// racer stays on the tree, which a search that runs alone because its brancher cannot be
    /// copied would otherwise allow.
    pub(crate) fn pool_workers(&self) -> usize {
        self.crew
            .heuristic_workers
            .min(self.racers.saturating_sub(1))
    }

    /// Whether a racer, between nodes, should become a heuristics worker for good: fewer racers
    /// work the queue for good than [`Shared::pool_workers`]. `true` makes it one.
    pub(crate) fn join_pool_standing(&self) -> bool {
        if !self.heuristic_pool {
            return false;
        }
        let workers = self.pool_workers();
        let joined = self
            .pool_standing
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |m| {
                (m < workers).then_some(m + 1)
            })
            .is_ok();
        if joined {
            let m = self.pool_members.fetch_add(1, Ordering::AcqRel);
            self.pool_peak.fetch_max(m + 1, Ordering::Relaxed);
        }
        joined
    }

    /// Whether a racer, between nodes, should jump from its tree to the queue: it is one of at
    /// most [`Options::jumpers`] racers that do, the queue holds at least its high band
    /// ([`Options::heuristic_pool_jump_high`]) and another racer stays on the tree. `true` makes it a
    /// jumper until [`Shared::jump_back`].
    pub(crate) fn join_pool(&self) -> bool {
        if !self.heuristic_pool
            || self.queue_len() < self.jump_band(self.opts.heuristic_pool_jump_high)
        {
            return false;
        }
        let worker = usize::from(self.heur_worker());
        let jumpers = self.crew.jumpers;
        let members = self.pool_members.load(Ordering::Acquire);
        if self.racers.saturating_sub(worker + members) <= 1 {
            return false;
        }
        let joined = self
            .pool_jumping
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |m| {
                (m < jumpers).then_some(m + 1)
            })
            .is_ok();
        if joined {
            let m = self.pool_members.fetch_add(1, Ordering::AcqRel);
            self.pool_peak.fetch_max(m + 1, Ordering::Relaxed);
        }
        joined
    }

    /// Whether a jumper with no job goes back to its tree: the queue has fallen to its low band
    /// ([`Options::heuristic_pool_jump_low`]). `true` when it left.
    pub(crate) fn jump_back(&self) -> bool {
        if self.queue_len() > self.jump_band(self.opts.heuristic_pool_jump_low) {
            return false;
        }
        self.pool_jumping.fetch_sub(1, Ordering::AcqRel);
        self.pool_members.fetch_sub(1, Ordering::AcqRel);
        true
    }

    /// A band of the queue, a share of its capacity, as a job count (at least one for the high
    /// band's use, zero allowed for the low band's).
    fn jump_band(&self, share: f64) -> usize {
        let capacity = self.opts.heuristic_queue_capacity as f64;
        (share.max(0.0) * capacity).round() as usize
    }

    /// The heuristics' time budget.
    pub(crate) fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// A pool member now holds no node (`true`), or is about to take nodes back (`false`).
    pub(crate) fn pool_member_empty(&self, empty: bool) {
        if empty {
            self.pool_empty.fetch_add(1, Ordering::AcqRel);
        } else {
            self.pool_empty.fetch_sub(1, Ordering::AcqRel);
        }
        self.work.notify_all();
    }

    /// The next job for a pool member, if the queue holds one.
    pub(crate) fn pool_job(&self) -> Option<HeurJob> {
        if self.halted() {
            return None;
        }
        self.pop_job()
    }

    /// A pool member goes back to its tree as the search halts: a worker or a jumper.
    pub(crate) fn leave_pool(&self, standing: bool) {
        let counter = if standing {
            &self.pool_standing
        } else {
            &self.pool_jumping
        };
        counter.fetch_sub(1, Ordering::AcqRel);
        self.pool_members.fetch_sub(1, Ordering::AcqRel);
    }

    /// The queue's next job for a floor member, waiting up to `within` for one to be posted;
    /// `None` when none came or the search halted.
    pub(crate) fn pool_wait_job(&self, within: Duration) -> Option<HeurJob> {
        self.heur_jobs.as_ref()?;
        let deadline = Instant::now() + within;
        loop {
            if self.halted() {
                return None;
            }
            if let Some(job) = self.pop_job() {
                return Some(job);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            // A post wakes the pool's condvar ([`Shared::wake_for_job`]); the bounded wait covers
            // a post between the pop and the wait.
            let pool = self.lock_pool();
            drop(
                self.work
                    .wait_timeout(pool, (deadline - now).min(IDLE_POLL))
                    .unwrap_or_else(PoisonError::into_inner),
            );
        }
    }

    /// Racers in the pool now, and the most at once.
    pub(crate) fn pool_counts(&self) -> (usize, usize) {
        (
            self.pool_members.load(Ordering::Acquire),
            self.pool_peak.load(Ordering::Relaxed),
        )
    }

    /// The same state for a search run as a heuristic inside the search whose halt code is
    /// `outer` ([`Shared::halt_code`]): it stops once that search halts.
    pub(crate) fn within(mut self, outer: Option<&OuterHalt<'a>>) -> Self {
        self.outer = outer.map(|o| o.code);
        self.outer_flag = outer.map(|o| Arc::clone(&o.flag));
        self.with_budget()
    }

    /// Whether this search runs as a heuristic inside another ([`Shared::within`]). Such a search
    /// runs none of a lone racer's heuristics.
    pub(crate) fn nested(&self) -> bool {
        self.outer.is_some()
    }

    /// This search's halt, for a search run inside it to stop on ([`Shared::within`]).
    pub(crate) fn as_outer(&self) -> OuterHalt<'_> {
        OuterHalt {
            code: &self.halt,
            flag: self.halted_flag(),
        }
    }

    /// The flag the search this one runs inside raises when it halts, for an LP solve here to
    /// stop on; `None` for a search run on its own.
    pub(crate) fn outer_halted_flag(&self) -> Option<Arc<AtomicBool>> {
        self.outer_flag.clone()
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
    pub(crate) fn heuristic_queue(&self) -> bool {
        self.heuristic_queue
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
            || self.heur_jobs.as_ref().is_some_and(|q| !q.is_empty())
    }

    /// Whether the heuristics queue runs on a worker of its own ([`HeurTime::Thread`]).
    #[inline]
    pub(crate) fn heur_worker(&self) -> bool {
        self.heuristic_queue && !self.heur_idle && !self.heuristic_pool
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

    /// Whether the node-job queue holds a job.
    fn queued(&self) -> bool {
        self.heur_jobs.as_ref().is_some_and(|q| !q.is_empty())
    }

    /// Wake whoever runs the queue's points: the worker, or a waiting racer.
    fn wake_for_job(&self) {
        if self.heur_idle {
            self.work.notify_one();
        } else {
            self.heur_ready.notify_one();
            if self.heuristic_pool {
                self.work.notify_one();
            }
        }
    }

    /// Post a job worth `value` (higher is better) for heuristics; `make` builds it only when it
    /// is kept. With a queue ([`Options::heuristic_queue_capacity`] above 1) the job takes an empty
    /// slot or the least valuable job's, which is dropped, and a job worth no more than every one
    /// held is dropped itself ([`ValueQueue::post`]); the racer never waits. With the single slot
    /// the job is posted when the slot is empty and its lock free. `false` when the job was not
    /// kept.
    pub(crate) fn try_post(&self, value: f64, make: impl FnOnce() -> HeurJob) -> bool {
        if let Some(queue) = &self.heur_jobs {
            let posted = queue.post(value, make);
            if posted == Posted::Dropped {
                return false;
            }
            self.wake_for_job();
            return true;
        }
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

    /// Whether a racer should post its node's point ([`Options::heuristic_queue_post_yield`]): while the
    /// node jobs run number fewer than the gate per incumbent they installed, plus the gate.
    pub(crate) fn node_jobs_wanted(&self) -> bool {
        let gate = self.opts.heuristic_queue_post_yield;
        gate == 0
            || self.node_jobs_run.load(Ordering::Relaxed)
                < gate * (self.node_jobs_paid.load(Ordering::Relaxed) + 1)
    }

    /// Whether the queue wants a node job now ([`Options::heuristic_queue_post_below`]): it holds
    /// fewer jobs than the bound, by default one, or with the pool the workers waiting for work
    /// that no pooled node is coming for. One atomic load, taken before a racer copies its point. The
    /// single slot answers its own way ([`Shared::try_post`]).
    pub(crate) fn queue_wants_job(&self) -> bool {
        if self.heur_jobs.is_none() {
            return true;
        }
        // With the pool, a worker without a node is a heuristics worker, so the free workers are
        // the demand: post while the queue holds fewer jobs than there are of them.
        let below = match self.opts.heuristic_queue_post_below {
            0 if self.heuristic_pool => self.hunger.load(Ordering::Relaxed).max(1),
            0 => 1,
            n => n,
        };
        self.queue_len() < below
    }

    /// A node job begun with the incumbent at key `inc_key` ended; `paid` when it installed an
    /// incumbent.
    pub(crate) fn node_job_done(&self, paid: bool, inc_key: f64) {
        self.node_jobs_run.fetch_add(1, Ordering::Relaxed);
        if paid {
            self.node_jobs_paid.fetch_add(1, Ordering::Relaxed);
        }
        let missed = if paid { f64::NAN } else { inc_key };
        self.missed_at.store(missed.to_bits(), Ordering::Relaxed);
    }

    /// Log a node job's features, arm and outcome ([`Shared::job_log`]); a search run inside
    /// another logs nothing.
    #[cfg(feature = "stats")]
    pub(crate) fn log_job(
        &self,
        arm: usize,
        features: &JobFeatures,
        found: bool,
        gain: f64,
        secs: f64,
    ) {
        use std::io::Write;
        if self.nested() {
            return;
        }
        let sink = self.job_log.get_or_init(|| {
            let path = std::env::var_os("EINHEIT_JOB_LOG")?;
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()?;
            Some(Mutex::new(std::io::BufWriter::new(file)))
        });
        if let Some(sink) = sink {
            let f: Vec<String> = features.iter().map(|v| format!("{v}")).collect();
            let mut w = sink.lock().unwrap_or_else(PoisonError::into_inner);
            let _ = writeln!(
                w,
                "{{\"arm\":{arm},\"f\":[{}],\"found\":{found},\"gain\":{gain},\"secs\":{secs}}}",
                f.join(",")
            );
        }
    }

    /// Whether node jobs are posted by value into the sorted queue ([`ValueQueue`]): every queue
    /// with more than one slot.
    pub(crate) fn queue_by_value(&self) -> bool {
        self.heur_jobs.is_some()
    }

    /// The least value a racer posts a node job at: [`Options::heuristic_queue_post_min_value`] as log-odds, the
    /// scale the queue's value is on.
    pub(crate) fn min_job_value(&self) -> f64 {
        let p = self.opts.heuristic_queue_post_min_value;
        if p <= 0.0 {
            f64::NEG_INFINITY
        } else {
            (p / (1.0 - p)).ln()
        }
    }

    /// Whether the last node job left the incumbent there is now untried: no incumbent, or no
    /// miss recorded against this one. The value's novelty term, whatever the rule's setting.
    pub(crate) fn node_job_novel_always(&self) -> bool {
        let inc = self.incumbent_key();
        !inc.is_finite() || self.missed_at.load(Ordering::Relaxed) != inc.to_bits()
    }

    /// Whether a node job could find something the last one did not
    /// ([`Options::heuristic_queue_post_novelty`]): always with the rule off or no incumbent yet, and
    /// otherwise unless the last node job found nothing against the incumbent there is now.
    pub(crate) fn node_job_novel(&self) -> bool {
        let inc = self.incumbent_key();
        !self.opts.heuristic_queue_post_novelty
            || !inc.is_finite()
            || self.missed_at.load(Ordering::Relaxed) != inc.to_bits()
    }

    /// The queue's most valuable job.
    fn pop_job(&self) -> Option<HeurJob> {
        let (job, _) = self.heur_jobs.as_ref()?.take()?;
        Some(job)
    }

    /// The queue's next job without waiting, for tests.
    #[cfg(test)]
    pub(crate) fn wait_job_now(&self) -> Option<HeurJob> {
        self.pop_job()
    }

    /// The queue's point for racer `me`, which waits for a node ([`HeurTime::Idle`]): the root's
    /// point always, any other only while no racer runs a point and the other racers hold fewer
    /// nodes they could spare than there are racers waiting (`idle`, `me` among them), so a node
    /// is not coming for every one of them. A racer spares every open node but the one it works
    /// on next. The racer that takes it ends it with [`Shared::end_job`].
    fn idle_job(&self, me: usize, idle: usize) -> Option<HeurJob> {
        if !(self.heur_idle || self.heuristic_pool) || !self.job_waiting() {
            return None;
        }
        if self.heur_jobs.is_some() && !self.heur_posted.load(Ordering::Acquire) {
            // In the pool, node jobs go to the members the bands send unless waiting racers may
            // take them too ([`Options::heuristic_pool_waiting`]): a racer on a long sub-MIP misses
            // the nodes the tree hands out a moment later.
            if self.heuristic_pool && !self.opts.heuristic_pool_waiting {
                return None;
            }
            // In the pool, every racer no node is coming for works the queue; otherwise they
            // run one job at a time, as one worker would.
            let one_at_a_time = !self.heuristic_pool && self.heur_running.load(Ordering::Acquire);
            if one_at_a_time || self.spare_nodes(me) >= idle {
                return None;
            }
            let job = self.pop_job()?;
            self.heur_running.store(true, Ordering::Release);
            return Some(job);
        }
        let mut slot = self.heur_job.lock().unwrap_or_else(PoisonError::into_inner);
        let root = slot.as_ref()?.root;
        if !root {
            if self.heur_running.load(Ordering::Acquire) {
                return None;
            }
            if self.spare_nodes(me) >= idle {
                return None;
            }
        }
        let job = slot.take();
        self.heur_posted.store(false, Ordering::Release);
        self.heur_running.store(true, Ordering::Release);
        job
    }

    /// The open nodes the racers other than `me` could spare: each spares every open node but the
    /// one it works on next.
    fn spare_nodes(&self, me: usize) -> usize {
        self.open
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != me)
            .map(|(_, o)| o.load(Ordering::Relaxed).saturating_sub(1))
            .sum()
    }

    /// A racer finished the point [`Work::Heur`] gave it: it holds no point and no node, and
    /// joins the search next.
    pub(crate) fn end_job(&self) {
        self.heur_running.store(false, Ordering::Release);
        self.end_start();
    }

    /// A racer finished the pool's start work ([`Work::Start`]) and joins the search next.
    pub(crate) fn end_start(&self) {
        let mut pool = self.lock_pool();
        pool.side -= 1;
        pool.heur -= 1;
    }

    /// What the search's threads do now: search the tree, run heuristics (the dedicated worker,
    /// the pool's members, and waiting racers on a point), or wait for work. Takes the pool's lock;
    /// for the progress display, not the search.
    pub(crate) fn workers(&self) -> Workers {
        let pool = self.lock_pool();
        let worker = usize::from(self.heur_worker());
        let heuristics = worker + self.pool_members.load(Ordering::Acquire) + pool.heur;
        let threads = self.racers + worker;
        Workers {
            tree: threads.saturating_sub(heuristics + pool.idle),
            heuristics,
            idle: pool.idle,
        }
    }

    /// The heuristics worker's next point when one is posted within one idle poll
    /// ([`Polled::Job`]), [`Polled::Idle`] when none is, and [`Polled::Halted`] once the search
    /// has halted: for a worker with work of its own to do between points.
    pub(crate) fn poll_job(&self) -> Polled {
        let mut slot = self.heur_job.lock().unwrap_or_else(PoisonError::into_inner);
        if self.halted() {
            return Polled::Halted;
        }
        if slot.is_none() && !self.queued() {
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
            None => self.pop_job().map_or(Polled::Idle, Polled::Job),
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
            if let Some(job) = self.pop_job() {
                return Some(job);
            }
            slot = self
                .heur_ready
                .wait_timeout(slot, IDLE_POLL)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// Count one probe set of the cutoff prober ([`Options::probing_cutoff`]).
    ///
    /// [`Options::probing_cutoff`]: crate::mip::Options::probing_cutoff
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

    /// Publish the bounds a cutoff probe established under the incumbent's cutoff
    /// ([`Options::probing_cutoff_fixings`]): every point better than the incumbent satisfies
    /// them, so they hold for the rest of the search. A later probe runs under a lower cutoff and
    /// replaces them.
    pub(crate) fn publish_cutoff_bounds(&self, bounds: Vec<(usize, f64, f64)>) {
        if let Ok(mut held) = self.cutoff_bounds.write() {
            *held = Arc::new(bounds);
            self.cutoff_bounds_version.fetch_add(1, Ordering::Release);
        }
    }

    /// How many times the cutoff probe's bounds have been published.
    #[inline]
    pub(crate) fn cutoff_bounds_version(&self) -> u64 {
        self.cutoff_bounds_version.load(Ordering::Acquire)
    }

    /// The last cutoff probe's bounds ([`Self::publish_cutoff_bounds`]).
    pub(crate) fn cutoff_bounds(&self) -> Arc<Vec<(usize, f64, f64)>> {
        self.cutoff_bounds
            .read()
            .map_or_else(|_| Arc::new(Vec::new()), |held| Arc::clone(&held))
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
    pub(crate) fn with_reduced(mut self, reduced: Option<&'a Model>) -> Self {
        self.reduced = reduced;
        self
    }

    /// The searched model with the orbitopes' triangle fixed, when there is an orbitope.
    #[inline]
    pub(crate) fn reduced(&self) -> Option<&'a Model> {
        self.reduced
    }

    /// Publish the relaxation the nodes solve with the orbitopes' triangle fixed (the first call
    /// wins; the lead makes it once, after the root's cut loop).
    pub(crate) fn set_reduced_relaxation(&self, lp: Model) {
        let _ = self.reduced_relaxation.set(lp);
    }

    /// The relaxation with the orbitopes' triangle fixed, when the root published one.
    #[inline]
    pub(crate) fn reduced_relaxation(&self) -> Option<&Model> {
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
    pub(crate) fn set_relaxation(&self, lp: Model) {
        let _ = self.relaxation.set(lp);
    }

    /// The relaxation the nodes solve, when the root published one.
    #[inline]
    pub(crate) fn relaxation(&self) -> Option<&Model> {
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

    /// The search's strong-branching ledger ([`ProbeLedger`]).
    pub(crate) fn probe_ledger(&self) -> ProbeLedger {
        self.probe_ledger.clone()
    }

    pub(crate) fn node_handle(&self) -> bool {
        self.opts.node_handle
    }

    /// The rows of `relax` — the relaxation the nodes solve, final once the root is done — for
    /// node propagation; the first caller builds them.
    pub(crate) fn row_view(&self, relax: &Model) -> &RowView {
        self.row_view.get_or_init(|| RowView::new(relax))
    }

    /// The variable bounds `lp`'s rows imply ([`VarBounds::from_rows`]), at most a share of its
    /// nonzeros: built once, by the first racer that asks.
    pub(crate) fn var_bounds(&self, lp: &Model) -> &VarBounds {
        self.var_bounds
            .get_or_init(|| VarBounds::from_rows(lp, lp.val.len().max(VAR_BOUNDS_FLOOR)))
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
    pub(crate) fn prune_rule(&self, lp: &Model) -> PruneRule {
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
    pub(crate) fn implied(&self, lp: &Model) -> &ImpliedIntegers {
        self.implied.get_or_init(|| implied::detect(lp))
    }

    /// `+1.0` for Minimize, `-1.0` for Maximize.
    pub(crate) fn dir(&self) -> f64 {
        self.dir
    }

    /// Racers waiting for work in the pool now.
    pub(crate) fn idle_racers(&self) -> usize {
        self.lock_pool().idle
    }

    /// Racers in this search.
    #[inline]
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
        if verified.is_none() && self.sides.is_none() {
            // The postsolve carries the point exactly, but the searched model judged its rows at
            // a tolerance relative to their activity, and a substitution that moved a constant
            // into a row widened that tolerance: a row of the original with activity near zero
            // can then break by more than its own tolerance. The integers are sound; re-solving
            // the continuous columns on the original with them fixed finds the point the
            // original accepts, when there is one.
            let mut lp_opts = self.opts.lp.clone();
            lp_opts.time_limit = self.remaining().map(|r| r.max(0.0)).or(lp_opts.time_limit);
            if let Some(v) = incumbent::resolve_continuous(self.orig, &x, &lp_opts).and_then(|y| {
                incumbent::verify(self.orig, &y, self.opts.int_tol, self.opts.feas_tol)
            }) {
                self.postsolve_repairs.fetch_add(1, Ordering::Relaxed);
                return Some(v);
            }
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

    /// Candidates [`Self::to_original`] repaired onto the original.
    pub(crate) fn postsolve_repairs(&self) -> u64 {
        self.postsolve_repairs.load(Ordering::Relaxed)
    }

    /// What found the incumbent, when there is one. One relaxed load: an incumbent installed
    /// at the same moment can pair a newer source with an older objective.
    pub(crate) fn found_by(&self) -> Option<Found> {
        Found::decode(self.found_by.load(Ordering::Relaxed))
    }

    /// Record that the reporter was told of the incumbent of key `key`.
    pub(crate) fn mark_reported(&self, key: f64) {
        self.reported_key.store(key.to_bits(), Ordering::Relaxed);
    }

    /// Whether the incumbent is better than the last one the reporter was told of. Only the lead
    /// reports, and it learns of another thread's incumbent at the top of its loop; one that ends
    /// the search (proved optimal at the objective's floor, or within the gap) can arrive after
    /// the lead's last look, and the search reports it once every racer has returned.
    pub(crate) fn unreported(&self) -> bool {
        self.incumbent_key() < f64::from_bits(self.reported_key.load(Ordering::Relaxed))
    }

    /// The heuristics queue now, read with relaxed loads and no lock, so a reader never waits
    /// on the racers or makes them wait ([`HeuristicsQueue`]).
    pub(crate) fn queue_status(&self) -> HeuristicsQueue {
        let (queued, capacity) = match &self.heur_jobs {
            Some(queue) => (queue.len(), queue.capacity()),
            None => (usize::from(self.heur_posted.load(Ordering::Relaxed)), 1),
        };
        HeuristicsQueue {
            on: self.heuristic_queue,
            queued,
            capacity,
            jobs_run: self.node_jobs_run.load(Ordering::Relaxed) as u64,
            jobs_paid: self.node_jobs_paid.load(Ordering::Relaxed) as u64,
        }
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
    /// `publish` sends it to level 2 (a point taken from level 2 is not sent back). `found` is
    /// what found it ([`Self::found_by`]; with the `stats` feature, `--stats`' trail).
    pub(crate) fn offer(&self, inc: Incumbent, publish: bool, found: Found) -> bool {
        let key = self.dir * inc.objective;
        #[cfg(feature = "stats")]
        let objective = inc.objective;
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
        self.found_by.store(found as u8 + 1, Ordering::Relaxed);
        self.inc_key.store(key.to_bits(), Ordering::Release);
        self.fj_incumbent.store(false, Ordering::Release);
        drop(slot);
        #[cfg(feature = "stats")]
        self.record_found(objective, found);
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
                let installed = self.offer(inc, false, Found::Offered);
                if installed {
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
                .saturating_sub(pool.nodes.len() + pool.batches.len()),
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

    /// Take up to `k` open nodes from the pool for racer `me`, the best bounds first: a racer
    /// coming back from the heuristics pool takes a batch rather than one node. Its slot covers
    /// the best of them before the lock that removed them is released.
    pub(crate) fn take_nodes(&self, me: usize, k: usize) -> Vec<Donated> {
        let mut pool = self.lock_pool();
        let n = k.min(pool.nodes.len());
        if n == 0 {
            return Vec::new();
        }
        if n < pool.nodes.len() {
            pool.nodes
                .select_nth_unstable_by(n - 1, |a, b| a.bound_key.total_cmp(&b.bound_key));
        }
        let taken: Vec<Donated> = pool.nodes.drain(..n).collect();
        let best = taken
            .iter()
            .map(|d| d.bound_key)
            .fold(f64::INFINITY, f64::min);
        self.publish_open(me, best, taken.len());
        taken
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

    /// Park racer `tree` in the pool, whole, in one lock: the racer goes to the heuristics pool
    /// and holds nothing while it is away. The racer's published bound covers the tree until it
    /// is in the pool. An empty tree is dropped. A parked tree is a batch like any other
    /// ([`Batch::Tree`]): it keeps its bases while it waits in memory.
    pub(crate) fn park_tree(&self, tree: Tree) {
        if let Some(batch) = Batch::park(Box::new(tree)) {
            self.push_batch(batch);
        }
    }

    /// The parked tree with the best bound, for racer `me` coming back from the heuristics pool;
    /// its slot covers the tree before the lock that removed it is released.
    pub(crate) fn take_parked(&self, me: usize) -> Option<Box<Tree>> {
        let mut pool = self.lock_pool();
        self.tend(&mut pool);
        let i = pool
            .batches
            .iter()
            .enumerate()
            .filter(|(_, h)| matches!(h, Held::Ready(Batch::Tree { .. })))
            .min_by(|a, b| a.1.best().total_cmp(&b.1.best()))
            .map(|(i, _)| i)?;
        let Held::Ready(Batch::Tree { tree, best, open }) = pool.batches.swap_remove(i) else {
            unreachable!("only a parked tree is taken");
        };
        self.publish_open(me, best, usize::try_from(open).unwrap_or(usize::MAX));
        self.tend(&mut pool);
        Some(tree)
    }

    /// Put a batch of open nodes in the pool. The donor's published bound covered it until now;
    /// from here the pool does, under the same lock. The pool keeps a few batches in memory for
    /// racers to take and hands the rest to its I/O thread; the caller never waits for a file.
    pub(crate) fn push_batch(&self, batch: Batch) {
        let mut pool = self.lock_pool();
        pool.batches.push(Held::Ready(batch));
        self.tend(&mut pool);
        drop(pool);
        self.work.notify_one();
    }

    /// Donate a batch a racer gave up under memory pressure, unless the pool's disk is behind:
    /// with more than [`L1_BACKLOG`] of the memory limit (or [`L1_BACKLOG_BYTES`] without one)
    /// sent to the I/O thread and not yet written, the pool refuses and hands the batch back, so
    /// the backlog cannot grow without end. The racer keeps its nodes and keeps racing; nothing
    /// waits.
    pub(crate) fn donate_batch(&self, batch: Batch) -> Result<(), Batch> {
        if let Some(io) = self.node_spill.get().and_then(Option::as_ref)
            && backlog_full(io.queued(), self.memory.limit.bytes())
        {
            return Err(batch);
        }
        self.push_batch(batch);
        Ok(())
    }

    /// Take the pool's best batch in memory whose best bound is below `below`, for racer `me`;
    /// `None` when there is none. The racer's slot covers the batch before the lock that removed
    /// it is released. A better batch still on disk is asked for, and waits its turn.
    pub(crate) fn take_batch(&self, me: usize, below: f64) -> Option<Batch> {
        let mut pool = self.lock_pool();
        self.tend(&mut pool);
        // A busy racer takes forests; a parked tree goes whole to a racer with an empty tree.
        let batch = Self::take_ready(&mut pool, below, false)?;
        let own = f64::from_bits(self.bounds[me].load(Ordering::Acquire));
        self.bounds[me].store(own.min(batch.best()).to_bits(), Ordering::Release);
        self.tend(&mut pool);
        Some(batch)
    }

    /// The best bound key among the pool's batches, in memory or on disk; `+inf` when there is
    /// none. One relaxed load, no lock.
    #[inline]
    pub(crate) fn l1_best_key(&self) -> f64 {
        f64::from_bits(self.l1_best.load(Ordering::Relaxed))
    }

    /// Whether the pool holds a batch, in memory or on disk. One relaxed load.
    #[inline]
    pub(crate) fn l1_holds_batches(&self) -> bool {
        self.l1_open.load(Ordering::Relaxed) > 0
    }

    /// Remove and return the best batch in memory below `below`; a parked tree only with `trees`.
    fn take_ready(pool: &mut Pool, below: f64, trees: bool) -> Option<Batch> {
        let i = pool
            .batches
            .iter()
            .enumerate()
            .filter(|(_, h)| match h {
                Held::Ready(Batch::Tree { .. }) => trees,
                Held::Ready(_) => true,
                _ => false,
            })
            .filter(|(_, h)| h.best() < below)
            .min_by(|a, b| a.1.best().total_cmp(&b.1.best()))
            .map(|(i, _)| i)?;
        match pool.batches.swap_remove(i) {
            Held::Ready(b) => Some(b),
            _ => unreachable!("only a ready batch is taken"),
        }
    }

    /// Keep the pool's batches in shape, under the pool lock and without waiting: collect what
    /// the I/O thread read back, prune what the incumbent closed, hand the worst batches beyond
    /// [`L1_READY`] to the thread to write, ask it to read the best batch on disk back ahead
    /// while fewer are ready, and refresh the lock-free mirrors.
    fn tend(&self, pool: &mut Pool) {
        let io = self.node_spill.get().and_then(Option::as_ref);
        if let Some(io) = io {
            for (id, read) in io.take_read() {
                let Some(i) = pool
                    .batches
                    .iter()
                    .position(|h| matches!(h, Held::Reading { id: r, .. } if *r == id))
                else {
                    continue; // pruned while it was read
                };
                let (best, open) = (pool.batches[i].best(), pool.batches[i].open());
                match read {
                    Ok(bytes) => pool.batches[i] = Held::Ready(Batch::Forest { bytes, best, open }),
                    Err(_) => {
                        // Nodes that cannot be read back cannot be searched: no proof may close
                        // without them, and the bound the search reports keeps theirs.
                        pool.batches[i] = Held::Lost { best, open };
                        self.lock_l1_stats().errors += 1;
                        self.halt(Halt::Memory);
                    }
                }
            }
        }
        // A batch whose best bound the incumbent closed holds nothing the search needs.
        let cutoff = self.incumbent_key();
        let mut pruned = 0u64;
        pool.batches.retain(|h| {
            let keep = h.best() < cutoff;
            if !keep {
                pruned += h.open();
                if let (Held::Disk { id, .. }, Some(io)) = (h, io) {
                    io.delete(*id);
                }
            }
            keep
        });
        // Beyond the forests kept ready, the worst go to disk; a parked tree keeps its bases in
        // memory until memory runs short, when it goes too, encoded on the I/O thread.
        let tight = self.memory_tight();
        let evictable = |h: &Held| match h {
            Held::Ready(Batch::Tree { .. }) => tight,
            Held::Ready(_) => true,
            _ => false,
        };
        let ready = |p: &Pool| {
            p.batches
                .iter()
                .filter(|h| matches!(h, Held::Ready(_)))
                .count()
        };
        let over = |p: &Pool| {
            let forests = p
                .batches
                .iter()
                .filter(|h| matches!(h, Held::Ready(Batch::Forest { .. })))
                .count();
            forests > L1_READY || (tight && ready(p) > L1_READY)
        };
        while over(pool) {
            let Some(io) = self.node_spill_io() else {
                break;
            };
            if io.budget_spent() {
                break;
            }
            let Some(i) = pool
                .batches
                .iter()
                .enumerate()
                .filter(|(_, h)| evictable(h))
                .max_by(|a, b| a.1.best().total_cmp(&b.1.best()))
                .map(|(i, _)| i)
            else {
                break;
            };
            let Held::Ready(batch) = pool.batches.swap_remove(i) else {
                unreachable!("only a ready batch is written");
            };
            let (best, open) = (batch.best(), batch.open());
            match io.write(batch) {
                Ok(id) => pool.batches.push(Held::Disk { id, best, open }),
                Err(batch) => {
                    pool.batches.push(Held::Ready(batch));
                    break;
                }
            }
        }
        // While fewer than that are ready, the best batch on disk is read back ahead.
        let reading = pool
            .batches
            .iter()
            .any(|h| matches!(h, Held::Reading { .. }));
        if !reading
            && ready(pool) < L1_READY
            && let Some(io) = io
            && let Some(i) = pool
                .batches
                .iter()
                .enumerate()
                .filter(|(_, h)| matches!(h, Held::Disk { .. }))
                .min_by(|a, b| a.1.best().total_cmp(&b.1.best()))
                .map(|(i, _)| i)
            && let Held::Disk { id, best, open } = pool.batches[i]
            && io.read(id)
        {
            pool.batches[i] = Held::Reading { id, best, open };
        }
        let best = pool
            .batches
            .iter()
            .map(Held::best)
            .fold(f64::INFINITY, f64::min);
        let open = batched_nodes(pool);
        self.l1_best.store(best.to_bits(), Ordering::Relaxed);
        self.l1_open.store(open, Ordering::Relaxed);
        {
            let mut st = self.lock_l1_stats();
            st.pruned += pruned;
            st.peak_nodes = st.peak_nodes.max(open as u64);
        }
        self.set_hunger(pool);
    }

    fn lock_l1_stats(&self) -> MutexGuard<'_, SpillStats> {
        self.l1_stats.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What the pool did with its batches over the search: pruned unread, the most open nodes it
    /// held, read failures, and what its I/O thread wrote.
    pub(crate) fn l1_stats(&self) -> SpillStats {
        let mut st = *self.lock_l1_stats();
        if let Some(io) = self.node_spill.get().and_then(Option::as_ref) {
            let (n, bytes, errors) = io.written();
            st.segments += n;
            st.bytes += bytes;
            st.errors += errors;
        }
        st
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
            // Once no warm node is left, the pool's best batch in memory; one on disk is read back
            // ahead and taken at a later look.
            self.tend(&mut pool);
            if let Some(batch) = Self::take_ready(&mut pool, f64::INFINITY, true) {
                let open = usize::try_from(batch.open()).unwrap_or(usize::MAX);
                self.publish_open(me, batch.best(), open);
                self.tend(&mut pool);
                break Some(match batch {
                    Batch::Tree { tree, .. } => Work::Tree(tree),
                    forest => Work::Batch(forest),
                });
            }
            // A child LP of the root's branching, posted while the lead decides it.
            if let Some(claimed) = self.claim_posted() {
                break Some(Work::Probe(Box::new(claimed)));
            }
            // No racer holds a node and the pool holds no batch, in memory or on disk: every racer
            // waits here, works beside the search, or works the heuristics pool with its tree
            // parked.
            if pool.batches.is_empty()
                && pool.idle + pool.side + self.pool_empty.load(Ordering::Acquire) == self.racers
            {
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
            // In the worker pool, the first racer that waits runs the start heuristics a dedicated
            // worker would have run (the root keeps the lead busy, so another racer is waiting).
            if self.heuristic_pool && self.claim_start() {
                pool.side += 1;
                pool.heur += 1;
                break Some(Work::Start);
            }
            // A racer no node is coming for runs the heuristics queue's point instead. It holds
            // no node while it does, so the proof may close without it.
            if let Some(job) = self.idle_job(me, pool.idle) {
                pool.side += 1;
                pool.heur += 1;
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
        if self.racers == 1 && !self.l1_holds_batches() {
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
        for b in &pool.batches {
            k = k.min(b.best());
        }
        k
    }

    /// Open nodes across the search, given racer `me`'s own count.
    pub(crate) fn open_nodes(&self, me: usize, own: usize) -> usize {
        if self.racers == 1 && !self.l1_holds_batches() {
            return own;
        }
        let pooled = {
            let pool = self.lock_pool();
            pool.nodes.len() + batched_nodes(&pool)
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
            .chain(pool.batches.iter().map(Held::best))
            .fold(f64::INFINITY, f64::min);
        (k, pool.nodes.len() + batched_nodes(&pool))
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

    /// The pool's I/O thread, started on the first call; `None` when the spill is off or its
    /// directory is refused.
    /// Have the pool's I/O thread refuse its next `n` buffers, as when the system has no memory
    /// for them (tests only).
    #[cfg(test)]
    pub(crate) fn refuse_spill_buffers(&self, n: u32) {
        if let Some(io) = self.node_spill_io() {
            io.refuse_buffers(n);
        }
    }

    fn node_spill_io(&self) -> Option<&NodeSpillIo> {
        self.node_spill
            .get_or_init(|| {
                if !self.opts.spill {
                    return None;
                }
                let dir = SpillDir::new(
                    self.opts.spill_dir.as_deref(),
                    self.opts.spill_disk_limit_mib,
                )
                .ok()?;
                NodeSpillIo::start(dir)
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
fn floor_key(lp: &Model, dir: f64) -> f64 {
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

/// The neighbourhoods a node job of the heuristics worker chooses between with
/// [`Options::lns_rotate`](crate::mip::Options::lns_rotate): the sub-MIP around the job's point
/// (RINS with an incumbent, RENS without) and the mutation of the incumbent.
pub(crate) const LNS_KINDS: usize = 2;
/// [`LNS_KINDS`]: the sub-MIP around the job's point.
pub(crate) const LNS_RINS: usize = 0;
/// [`LNS_KINDS`]: the mutation of the incumbent.
pub(crate) const LNS_MUTATION: usize = 1;

/// The weight of the exploration term in the neighbourhood choice. Provisional, not fitted: the
/// value of the published upper-confidence rule the selection follows.
const LNS_EXPLORE: f64 = 0.5;

/// Which neighbourhoods the node jobs searched and how often each found a better point: every
/// other job searches RINS while RINS succeeds about as often as the other neighbourhood
/// (or has run fewer than three times); the others go to the neighbourhood with the best upper
/// confidence bound on its success rate (Auer, Cesa-Bianchi & Fischer 2002), the rule SCIP's
/// adaptive large neighbourhood search builds on (Hendel 2022).
#[derive(Debug, Default)]
pub(crate) struct LnsRecord {
    calls: [f64; LNS_KINDS],
    wins: [f64; LNS_KINDS],
    rounds: u64,
}

impl LnsRecord {
    /// The neighbourhood the next job searches among those `available`; `None` when none is.
    pub(crate) fn pick(&mut self, available: [bool; LNS_KINDS]) -> Option<usize> {
        let rate = |k: usize| {
            if self.calls[k] > 0.0 {
                self.wins[k] / self.calls[k]
            } else {
                0.0
            }
        };
        let best_other = (0..LNS_KINDS)
            .filter(|&k| k != LNS_RINS && self.calls[k] > 0.0)
            .map(rate)
            .fold(0.0, f64::max);
        let turn = self.rounds.is_multiple_of(2);
        self.rounds += 1;
        if available[LNS_RINS]
            && turn
            && (self.calls[LNS_RINS] < 3.0
                || (rate(LNS_RINS) > 0.0 && rate(LNS_RINS) >= 0.5 * best_other))
        {
            return Some(LNS_RINS);
        }
        let total: f64 = self.calls.iter().sum();
        let mut best: Option<(usize, f64)> = None;
        for k in 0..LNS_KINDS {
            if !available[k]
                || (k == LNS_RINS && available[LNS_MUTATION] && self.calls[LNS_RINS] < 3.0)
            {
                continue;
            }
            let score = (self.wins[k] + 0.5) / (self.calls[k] + 1.0)
                + LNS_EXPLORE * ((total + 1.0).ln() / (self.calls[k] + 1.0)).sqrt();
            if best.is_none_or(|(_, b)| score > b) {
                best = Some((k, score));
            }
        }
        best.map(|(k, _)| k)
            .or(available[LNS_RINS].then_some(LNS_RINS))
    }

    /// Count one search of neighbourhood `kind`, a win when it found a better point.
    pub(crate) fn record(&mut self, kind: usize, won: bool) {
        self.calls[kind] += 1.0;
        if won {
            self.wins[kind] += 1.0;
        }
    }
}

#[cfg(test)]
mod lns_tests {
    use super::*;

    /// The first jobs alternate RINS with the others; RINS keeps every other job while it
    /// succeeds as often as the best other neighbourhood; a neighbourhood that is not available
    /// is never picked; with only RINS available it runs every job.
    #[test]
    fn rins_takes_every_other_job_while_it_succeeds() {
        let all = [true, true];
        let mut rec = LnsRecord::default();
        let mut picks = Vec::new();
        for _ in 0..6 {
            let k = rec.pick(all).unwrap();
            // RINS wins every time, the others never.
            rec.record(k, k == LNS_RINS);
            picks.push(k);
        }
        assert_eq!(picks[0], LNS_RINS);
        assert_eq!(picks[2], LNS_RINS);
        assert_eq!(picks[4], LNS_RINS);
        assert!(picks[1] != LNS_RINS && picks[3] != LNS_RINS, "{picks:?}");

        // RINS that never succeeds loses its turn once it has run three times and another
        // neighbourhood has succeeded.
        let mut rec = LnsRecord::default();
        for k in [LNS_RINS, LNS_RINS, LNS_RINS] {
            rec.record(k, false);
        }
        rec.record(LNS_MUTATION, true);
        assert_eq!(
            rec.pick(all),
            Some(LNS_MUTATION),
            "a winning mutation takes RINS's turn"
        );

        let mut rec = LnsRecord::default();
        for _ in 0..4 {
            assert_eq!(rec.pick([true, false]), Some(LNS_RINS));
        }
        assert_eq!(rec.pick([false, false]), None);
        assert_eq!(rec.pick([false, true]), Some(LNS_MUTATION));
    }
}
