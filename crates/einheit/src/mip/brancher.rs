//! Branching-variable selection — a pluggable seam (ADR 0002 (Pluggable strategies), static
//! dispatch on the node hot path).
//!
//! Three rules on one seam:
//! [`MostFractional`], the stateless baseline; [`Pseudocost`], which learns each column's bound
//! gain from the branchings already made; and [`Reliability`], which strong-branches the
//! candidates whose pseudocosts are still unreliable (Achterberg, Koch & Martin, "Branching rules
//! revisited", Operations Research Letters 33 (2005) 42–54). A rule that needs only the node's LP
//! point implements [`Brancher::select`]; one that solves child LPs to decide implements
//! [`Brancher::branch`], which sees the whole node ([`NodeView`]).
//!
//! The two learning rules keep their statistics in a [`PseudocostTable`]: a [`RacerTable`], one
//! per racer and copied when a racer's rule is forked, or a [`FleetTable`], one for the whole
//! search, shared by every racer's rule, so that what one racer learns every racer uses.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::lp::{
    BasisStatus, EdgeWeightMode, LpReopt, Model, Options as LpOptions, Solution as LpSolution,
    Status as LpStatus, StopReason, WarmStart,
};

/// Which side of a branch a child node took (— the pseudocost learning signal).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchDir {
    /// The floor child (`x_col ≤ ⌊val⌋`).
    Down,
    /// The ceiling child (`x_col ≥ ⌈val⌉`).
    Up,
}

/// Picks the variable a fractional node branches on.
pub trait Brancher {
    /// Choose among the integer columns of `lp` whose value in `x` is fractional beyond
    /// `int_tol`. Returns `(col, x[col])`, or `None` when every integer column is integral —
    /// i.e. the node's LP point is a candidate incumbent.
    fn select(&mut self, lp: &Model, x: &[f64], int_tol: f64) -> Option<(usize, f64)>;

    /// Observation hook: after a child node LP solves to Optimal, the driver reports the
    /// **realized** objective degradation of the branch that created it — `col` was pushed
    /// `dir`-ward across a rounding distance of `frac_dist` (down: `f⁻`, up: `1−f⁻` of the
    /// parent's fractional value), and the child's LP bound rose by `degradation ≥ 0` (key
    /// space). Default: ignore (stateless rules); [`Pseudocost`] learns from it.
    fn observe(&mut self, col: usize, dir: BranchDir, frac_dist: f64, degradation: f64) {
        let _ = (col, dir, frac_dist, degradation);
    }

    /// A brancher for another racer of the same search, starting from this one's state. `None`
    /// (the default) means the rule cannot be copied, and the search then runs one racer.
    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        None
    }

    /// A brancher for a restarted search ([`Options::restart`](crate::mip::Options::restart)):
    /// the same rule and settings with nothing learned, since presolve numbers the restarted
    /// model's columns afresh. `None` (the default) means the rule cannot start over, and a
    /// search with it does not restart.
    fn fresh(&self) -> Option<Box<dyn Brancher + Send>> {
        None
    }

    /// Decide how a node branches, with the whole node in hand: the relaxation it solved, its
    /// bounds, its optimal solution and the search's cutoff. A rule that looks ahead solves child
    /// LPs from here and counts them in [`NodeView::probes`]. The default is [`select`](Self::select)
    /// on the node's LP point.
    fn branch(&mut self, node: &mut NodeView<'_>) -> Branching {
        match self.select(node.lp, &node.sol.x, node.int_tol) {
            Some((col, val)) => Branching::On { col, val },
            None => Branching::Integral,
        }
    }

    /// Unreliable candidates this rule left unevaluated because its strong-branching budget or
    /// allowance was spent or running out, across the search. Read once when the racer finishes.
    /// The default is `0`, for a rule with neither.
    fn budget_skips(&self) -> u64 {
        0
    }

    /// The plugin to name when a point the rule offered becomes the incumbent, as
    /// `<plugin>.<item>@<version>`; `None` (the default) for einheit's own rules.
    fn credit(&self) -> Option<String> {
        None
    }
}

/// A fractional node as the brancher sees it when it must choose.
pub struct NodeView<'a> {
    /// The relaxation the node solved: the model, plus any cut rows appended to it.
    pub lp: &'a Model,
    /// The node's absolute bound changes `(col, lo, hi)`, root first; a later entry for the same
    /// column wins.
    pub bounds: &'a [(usize, f64, f64)],
    /// The node LP's optimal solution: its point, basis statement and objective.
    pub sol: &'a LpSolution,
    /// `+1.0` for a minimization, `-1.0` for a maximization: a child's LP bound `v` compares with
    /// [`cutoff_key`](Self::cutoff_key) as `dir · v`.
    pub dir: f64,
    /// The prune threshold, in minimization key space: a child whose LP bound reaches it holds no
    /// point better than the incumbent. `+inf` without an incumbent.
    pub cutoff_key: f64,
    /// A value within this distance of an integer counts as integral.
    pub int_tol: f64,
    /// The options the node LP was solved with, its time limit included.
    pub opts: &'a LpOptions,
    /// When the solve's time runs out. Each child LP a brancher solves gets only what is left
    /// before it, so a node with many candidates cannot spend its time limit once per child.
    pub deadline: Option<Instant>,
    /// Mean simplex iterations per LP the racer has solved so far (root and nodes).
    pub mean_lp_iters: f64,
    /// Simplex iterations of every LP this racer solved outside strong branching, the root's
    /// included; a helper racer, which never solves the root, counts the lead's. A
    /// strong-branching budget scales with it.
    pub lp_iters: u64,
    /// A persistent warm-start handle for the child LPs a brancher solves: the racer's own, used
    /// for nothing else, and new for each search, so it only ever holds this search's relaxation.
    pub handle: &'a mut LpReopt,
    /// Child LPs the brancher solved to decide, counted by the brancher.
    pub probes: u64,
    /// Simplex iterations those child LPs took, counted by the brancher.
    pub probe_iters: u64,
    /// From-scratch factorizations those child LPs took, counted by the brancher.
    pub probe_refactorizes: u64,
    /// At the root, the racers waiting for its first nodes, which can solve child LPs from the
    /// root's basis on their own handles while this one decides ([`ProbeHelpers`]); `None`
    /// below the root, with one racer, or when the search does not offer them.
    pub helpers: Option<&'a dyn ProbeHelpers>,
    /// The node's depth; the root is 0.
    pub depth: u32,
    /// The incumbent over the relaxation's columns and its objective (model sense), when the
    /// search keeps it for its components.
    pub incumbent: Option<(&'a [f64], f64)>,
    /// Where a brancher may put points it offers as incumbents; the search verifies each before
    /// it may be installed. `None` when the caller takes none.
    pub points: Option<&'a mut Vec<Vec<f64>>>,
    /// What branching on each column did to the children so far: their propagated tightenings
    /// and how many were cut off ([`BranchHistory`]). `None` when the search keeps none.
    pub history: Option<&'a BranchHistory>,
    /// What strong branching has cost the whole search against its other LPs
    /// ([`ProbeLedger`]). `None` when the search keeps none; a rule then counts its own racer's.
    pub ledger: Option<&'a ProbeLedger>,
}

/// Per column and side (`0` down, `1` up), how many children a branching created and how many of
/// them were cut off: their propagation or LP proved them empty, or their LP bound reached the
/// cutoff. The reliability rule reads it beside the pseudocosts as the cutoff term of hybrid
/// branching (Achterberg & Berthold, "Hybrid branching", CPAIOR 2009).
///
/// One history serves the whole search: cloning shares it, every racer records into it, and
/// every racer reads what all of them recorded, as a single-threaded search's history would hold
/// every node. Lock-free: counts are relaxed atomic adds. The column count is fixed by the first
/// [`ensure`](Self::ensure); a record for a column past it is dropped.
#[derive(Debug, Clone, Default)]
pub struct BranchHistory(Arc<History>);

#[derive(Debug, Default)]
struct History {
    cols: OnceLock<Box<[HistoryCol]>>,
    /// Over every column, per side: cutoffs and children.
    glob: [[AtomicU64; 2]; 2],
}

/// One column's cutoffs and children, down and up.
#[derive(Debug, Default)]
struct HistoryCol {
    cutoffs: [AtomicU32; 2],
    count: [AtomicU32; 2],
}

impl BranchHistory {
    /// Size the history for columns `0..n`, once.
    pub fn ensure(&self, n: usize) {
        let _ = self
            .0
            .cols
            .get_or_init(|| (0..n).map(|_| HistoryCol::default()).collect());
    }

    /// Record one child of a branching on column `j` toward `dir`, and whether it was cut off.
    pub fn record(&self, j: usize, dir: BranchDir, cutoff: bool) {
        let Some(c) = self.0.cols.get().and_then(|c| c.get(j)) else {
            return;
        };
        let side = usize::from(dir == BranchDir::Up);
        c.cutoffs[side].fetch_add(u32::from(cutoff), Ordering::Relaxed);
        c.count[side].fetch_add(1, Ordering::Relaxed);
        let g = &self.0.glob[side];
        g[0].fetch_add(u64::from(cutoff), Ordering::Relaxed);
        g[1].fetch_add(1, Ordering::Relaxed);
    }

    /// Children recorded, over every column and side.
    #[must_use]
    pub fn children(&self) -> u64 {
        self.0.glob[0][1].load(Ordering::Relaxed) + self.0.glob[1][1].load(Ordering::Relaxed)
    }

    /// Column `j`'s cutoff rate on `side`; the rate over every column when `j` has no child on
    /// that side, and zero before any child.
    fn rate(&self, j: usize, side: usize) -> f64 {
        if let Some(c) = self.0.cols.get().and_then(|c| c.get(j)) {
            let n = c.count[side].load(Ordering::Relaxed);
            if n > 0 {
                return f64::from(c.cutoffs[side].load(Ordering::Relaxed)) / f64::from(n);
            }
        }
        self.glob_rate(side)
    }

    fn glob_rate(&self, side: usize) -> f64 {
        let g = &self.0.glob[side];
        let n = g[1].load(Ordering::Relaxed);
        if n == 0 {
            0.0
        } else {
            g[0].load(Ordering::Relaxed) as f64 / n as f64
        }
    }
}

/// What strong branching has cost a search against its other LPs, over every racer: the simplex
/// iterations of the child LPs its branching rules solved below the root, and the iterations of
/// every other LP the racers solved. The reliability rule reads it for its strong-branching
/// allowance ([`Reliability::with_allowance`]).
///
/// One ledger serves the whole search: cloning shares it, every racer adds to it, and every racer
/// reads the sum, as a single-threaded search would count every LP. Lock-free: the counts are
/// relaxed atomic adds, so a reading can lag another racer's latest LP.
#[derive(Debug, Clone, Default)]
pub struct ProbeLedger(Arc<Ledger>);

#[derive(Debug, Default)]
struct Ledger {
    probe_iters: AtomicU64,
    lp_iters: AtomicU64,
}

/// One reading of a [`ProbeLedger`], or a rule's own counts where the search keeps no ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Effort {
    /// Simplex iterations of every strong-branching child LP below the root.
    probe_iters: u64,
    /// Simplex iterations of every other LP.
    lp_iters: u64,
}

impl ProbeLedger {
    /// Add `iters` simplex iterations of LPs outside strong branching.
    pub fn add_lp(&self, iters: u64) {
        self.0.lp_iters.fetch_add(iters, Ordering::Relaxed);
    }

    /// Add `iters` simplex iterations of one strong-branching child LP solved below the root.
    pub fn add_probe(&self, iters: u64) {
        self.0.probe_iters.fetch_add(iters, Ordering::Relaxed);
    }

    /// Simplex iterations of every strong-branching child LP below the root so far.
    #[must_use]
    pub fn probe_iters(&self) -> u64 {
        self.0.probe_iters.load(Ordering::Relaxed)
    }

    /// Simplex iterations of every LP outside strong branching so far.
    #[must_use]
    pub fn lp_iters(&self) -> u64 {
        self.0.lp_iters.load(Ordering::Relaxed)
    }

    fn read(&self) -> Effort {
        Effort {
            probe_iters: self.probe_iters(),
            lp_iters: self.lp_iters(),
        }
    }
}

/// The cutoff term's weight, against 1 on the pseudocost term: SCIP's default (Achterberg &
/// Berthold 2009).
const CUTOFF_WEIGHT: f64 = 1e-4;

/// The least average a term is normalized by: SCIP's floor, so a term whose average is still
/// near zero does not swamp the other.
const AVG_FLOOR: f64 = 0.1;

/// One child LP of a root branching: column `col` restricted to `[lo, hi]`, every other bound
/// the root's, solved from the root LP's basis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeTask {
    /// The column branched on.
    pub col: usize,
    /// The child's lower bound on it.
    pub lo: f64,
    /// The child's upper bound on it.
    pub hi: f64,
}

/// How a child LP ended: what a brancher needs to read its side of a branching.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeOutcome {
    /// The solve's status.
    pub status: LpStatus,
    /// Why an `IterationLimit` stopped (its iteration cap, the time limit, or a failure).
    pub stop_reason: StopReason,
    /// The child's objective (model sense).
    pub objective: f64,
    /// Simplex iterations it took.
    pub iters: u64,
    /// From-scratch factorizations it took.
    pub refactorizes: u64,
}

impl ProbeOutcome {
    /// A child with an empty box (`lo > hi`): infeasible without a solve.
    #[must_use]
    pub fn empty() -> Self {
        ProbeOutcome {
            status: LpStatus::Infeasible,
            stop_reason: StopReason::Concluded,
            objective: f64::INFINITY,
            iters: 0,
            refactorizes: 0,
        }
    }

    /// What `child` ended with.
    #[must_use]
    pub fn of(child: &LpSolution) -> Self {
        ProbeOutcome {
            status: child.status,
            stop_reason: child.stop_reason,
            objective: child.objective,
            iters: child.iters,
            refactorizes: child.refactorizes,
        }
    }

    /// A numerical failure: the solve gave no usable answer.
    #[must_use]
    pub fn failed(&self) -> bool {
        self.status == LpStatus::IterationLimit
            && !matches!(
                self.stop_reason,
                StopReason::TimeLimit | StopReason::IterationCap
            )
    }
}

/// Racers that would otherwise wait for the root's first nodes, offered to a brancher at the
/// root ([`NodeView::helpers`]). The brancher posts a batch of child LPs; the waiting racers claim
/// them, solve each from the root's basis on their own handle, and record how it ended. The
/// brancher claims and solves tasks too, and reads the outcomes in its own order, so its decision
/// does not depend on which racer solved what.
pub trait ProbeHelpers: Sync {
    /// Post a batch of tasks, to be solved with `opts`; returns its ticket. A new batch closes the
    /// previous one.
    fn post(&self, tasks: &[ProbeTask], opts: &LpOptions) -> u64;
    /// Claim the next unclaimed task of batch `ticket`, if one is left.
    fn claim(&self, ticket: u64) -> Option<(usize, ProbeTask)>;
    /// Record how task `i` of batch `ticket` ended.
    fn finish(&self, ticket: u64, i: usize, outcome: ProbeOutcome);
    /// How task `i` of batch `ticket` ended, once some racer recorded it. While another racer is
    /// still solving it, this waits a little before answering `None`.
    fn outcome(&self, ticket: u64, i: usize) -> Option<ProbeOutcome>;
    /// Close batch `ticket`: its unclaimed tasks are dropped.
    fn close(&self, ticket: u64);
}

/// Set `opts`' time limit to what is left before `deadline`; `false` when nothing is.
fn time_left(deadline: Option<Instant>, opts: &mut LpOptions) -> bool {
    match deadline {
        None => true,
        Some(d) => {
            let left = d.saturating_duration_since(Instant::now()).as_secs_f64();
            opts.time_limit = Some(left);
            left > 0.0
        }
    }
}

impl NodeView<'_> {
    /// Column `col`'s bounds at this node: its last bound change, else the model's.
    #[must_use]
    pub fn col_bounds(&self, col: usize) -> (f64, f64) {
        self.bounds
            .iter()
            .rev()
            .find(|b| b.0 == col)
            .map_or((self.lp.col_lower[col], self.lp.col_upper[col]), |b| {
                (b.1, b.2)
            })
    }
}

/// How a node branches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Branching {
    /// The LP point is integral: a candidate incumbent, no branching.
    Integral,
    /// Branch on `col`, fractional at `val`: `x_col ≤ ⌊val⌋` and `x_col ≥ ⌈val⌉`.
    On { col: usize, val: f64 },
    /// Only the `keep` child of `col` at `val` exists: the other was proven infeasible, or its LP
    /// bound reaches the cutoff. Creating the one child applies that bound change to the node.
    OneSide {
        col: usize,
        val: f64,
        keep: BranchDir,
    },
    /// Neither child of some column holds a point better than the incumbent: the node is done.
    Prune,
    /// The LP point is integral, but it switches on an indicator whose row it breaks, and the
    /// node has not fixed that indicator's binary column `col` ([`crate::mip::indicator`]): split
    /// `col` at `0` and `1`. The search decides this, never a brancher; it is kept out of the
    /// pseudocosts and out of strong branching, since `col` was not fractional.
    Indicator { col: usize },
}

/// Forwarding impl so a caller can lend its brancher to the solve and inspect the learned state
/// afterwards (`search_with(lp, opts, &mut pc)`).
impl<B: Brancher> Brancher for &mut B {
    fn select(&mut self, lp: &Model, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        (**self).select(lp, x, int_tol)
    }

    fn observe(&mut self, col: usize, dir: BranchDir, frac_dist: f64, degradation: f64) {
        (**self).observe(col, dir, frac_dist, degradation);
    }

    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        (**self).fork()
    }

    fn fresh(&self) -> Option<Box<dyn Brancher + Send>> {
        (**self).fresh()
    }

    fn branch(&mut self, node: &mut NodeView<'_>) -> Branching {
        (**self).branch(node)
    }

    fn budget_skips(&self) -> u64 {
        (**self).budget_skips()
    }

    fn credit(&self) -> Option<String> {
        (**self).credit()
    }
}

/// Most-fractional (a.k.a. most-infeasible) branching: the column whose fractional part is
/// closest to ½. Deterministic tie-break: lowest column index.
#[derive(Debug, Default, Clone, Copy)]
pub struct MostFractional;

impl Brancher for MostFractional {
    fn select(&mut self, lp: &Model, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        let mut best_score = int_tol; // must beat the tolerance to count as fractional at all
        for (j, &v) in x.iter().enumerate() {
            if !lp.is_integer(j) {
                continue;
            }
            let frac = v - v.floor();
            let score = frac.min(1.0 - frac); // distance to the nearest integer, in [0, 0.5]
            if score > best_score {
                best_score = score;
                best = Some((j, v));
            }
        }
        best
    }

    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        Some(Box::new(*self))
    }

    fn fresh(&self) -> Option<Box<dyn Brancher + Send>> {
        Some(Box::new(*self))
    }
}

/// Pseudocost branching — Achterberg's workhorse rule, v1 shape:
/// pure history, **average-pseudocost init** for unobserved columns, no strong-branching warmup
/// (reliability branching is the measured follow-up). Per column and side we keep the running
/// mean of the **per-unit** LP-bound degradation realized by past branches; a candidate's score
/// is the product rule `max(ψ⁻·f⁻, ε) · max(ψ⁺·f⁺, ε)` and the best score wins (deterministic
/// tie-break: lowest column index). Before any observation exists the score degrades to
/// `f⁻ · f⁺` — most-fractional-like, the right cold-start.
#[derive(Debug, Clone)]
pub struct Pseudocost<T: PseudocostTable = RacerTable> {
    table: T,
}

/// Score floor: keeps the product rule positive when one side has (or predicts) zero
/// degradation, so a one-sided column still ranks by its other side.
const PC_EPS: f64 = 1e-6;

impl Default for Pseudocost {
    /// Pseudocost branching on a [`RacerTable`]: each racer learns alone.
    fn default() -> Self {
        Pseudocost {
            table: RacerTable::default(),
        }
    }
}

impl Pseudocost<FleetTable> {
    /// Pseudocost branching on a [`FleetTable`]: every racer of the search reads and writes one
    /// table.
    #[must_use]
    pub fn fleet() -> Self {
        Pseudocost {
            table: FleetTable::default(),
        }
    }
}

impl<T: PseudocostTable> Pseudocost<T> {
    /// Total observations absorbed. On a [`FleetTable`], every racer's.
    // Total observations absorbed — the lever's non-vacuity observable. On a [`FleetTable`],
    // every racer's.
    #[must_use]
    pub fn observations(&self) -> u64 {
        self.table.observations()
    }

    fn ensure(&mut self, n: usize) {
        self.table.ensure(n);
    }

    /// The per-unit pseudocost of one side: the column's own mean, else the global mean, else
    /// 1.0 (cold start — score reduces to fractionality).
    fn psi(&self, sum: f64, n: u32, side: usize) -> f64 {
        let (glob_sum, glob_n) = self.table.glob(side);
        if n > 0 {
            sum / f64::from(n)
        } else if glob_n > 0 {
            glob_sum / glob_n as f64
        } else {
            1.0
        }
    }

    /// The predicted bound gains of branching column `j` down and up at fractional part `f_dn`.
    fn gains(&self, j: usize, f_dn: f64) -> (f64, f64) {
        let (down_sum, down_n) = self.table.col(j, 0);
        let (up_sum, up_n) = self.table.col(j, 1);
        (
            self.psi(down_sum, down_n, 0) * f_dn,
            self.psi(up_sum, up_n, 1) * (1.0 - f_dn),
        )
    }

    /// The score of column `j` with predicted gains `down` and `up` under the cutoff history: the
    /// product rule over the pseudocosts and over the cutoff rates of `history`, each normalized
    /// by its average over the columns as `x / (x + avg)`, weighted 1 and `1e-4` (the pseudocost
    /// and cutoff terms of Achterberg & Berthold 2009). Where the pseudocosts tell the columns
    /// apart they decide; where they tie, as on a model without an objective, the column whose
    /// branchings were cut off more often wins.
    fn with_cutoffs(&self, history: &BranchHistory, j: usize, down: f64, up: f64) -> f64 {
        let normalized = |x: f64, avg: f64| x / (x + avg.max(AVG_FLOOR));
        let mean = |side: usize| {
            let (sum, n) = self.table.glob(side);
            if n > 0 { sum / n as f64 } else { 1.0 }
        };
        let avg_pc = score(0.5 * mean(0), 0.5 * mean(1));
        let cut = score(history.rate(j, 0), history.rate(j, 1));
        let avg_cut = score(history.glob_rate(0), history.glob_rate(1));
        normalized(score(down, up), avg_pc) + CUTOFF_WEIGHT * normalized(cut, avg_cut)
    }

    /// Observations on column `j`'s less-observed side.
    fn reliability(&self, j: usize) -> u32 {
        self.table.col(j, 0).1.min(self.table.col(j, 1).1)
    }
}

/// Where a pseudocost rule keeps, per column and side (`0` down, `1` up), the sum and count of
/// the per-unit bound gains observed, and the same over all columns.
pub trait PseudocostTable: Send + 'static {
    /// Make room for columns `0..n`.
    fn ensure(&mut self, n: usize);
    /// Column `j`'s sum and count on `side`.
    fn col(&self, j: usize, side: usize) -> (f64, u32);
    /// The sum and count over every column on `side`.
    fn glob(&self, side: usize) -> (f64, u64);
    /// Add one per-unit observation `unit` to column `j`'s `side`. A [`RacerTable`] grows to
    /// hold `j`; a [`FleetTable`] drops an observation of a column it was not sized for, since
    /// growing would split it from the racers sharing it.
    fn add(&mut self, j: usize, side: usize, unit: f64);
    /// Observations absorbed.
    fn observations(&self) -> u64;
    /// The table another racer's rule starts from.
    #[must_use]
    fn fork(&self) -> Self;
    /// An empty table of the same kind, for a restarted search's rule.
    #[must_use]
    fn fresh(&self) -> Self;
}

/// A table of one racer's own observations. A forked rule gets a copy, and the two then learn
/// apart.
#[derive(Debug, Clone, Default)]
pub struct RacerTable {
    down_sum: Vec<f64>,
    down_n: Vec<u32>,
    up_sum: Vec<f64>,
    up_n: Vec<u32>,
    glob: [(f64, u64); 2],
    observations: u64,
}

impl PseudocostTable for RacerTable {
    fn ensure(&mut self, n: usize) {
        if self.down_sum.len() < n {
            self.down_sum.resize(n, 0.0);
            self.down_n.resize(n, 0);
            self.up_sum.resize(n, 0.0);
            self.up_n.resize(n, 0);
        }
    }

    #[inline]
    fn col(&self, j: usize, side: usize) -> (f64, u32) {
        if side == 0 {
            (self.down_sum[j], self.down_n[j])
        } else {
            (self.up_sum[j], self.up_n[j])
        }
    }

    #[inline]
    fn glob(&self, side: usize) -> (f64, u64) {
        self.glob[side]
    }

    fn add(&mut self, j: usize, side: usize, unit: f64) {
        self.ensure(j + 1);
        if side == 0 {
            self.down_sum[j] += unit;
            self.down_n[j] += 1;
        } else {
            self.up_sum[j] += unit;
            self.up_n[j] += 1;
        }
        self.glob[side].0 += unit;
        self.glob[side].1 += 1;
        self.observations += 1;
    }

    fn observations(&self) -> u64 {
        self.observations
    }

    fn fork(&self) -> Self {
        self.clone()
    }

    fn fresh(&self) -> Self {
        RacerTable::default()
    }
}

/// One table for the whole search. Forking a rule on it shares the table, so every racer's
/// observation, a strong-branching probe's included, is every racer's.
///
/// Lock-free: a count is an atomic add, and a sum adds by compare-and-swap on the `f64`'s bits.
/// Reads are relaxed, so a reader can see a sum a moment before its count; the mean it forms is
/// then off by one observation, never non-finite. The column count is fixed when the first rule
/// sizes the table, which in a search is the lead racer branching at the root, before any other
/// racer runs. A table asked for more columns than it holds is replaced by a fresh one, which
/// happens only when a rule is reused on a larger model after its search.
#[derive(Debug, Clone, Default)]
pub struct FleetTable(Arc<Fleet>);

/// The shared state behind a [`FleetTable`].
#[derive(Debug, Default)]
struct Fleet {
    cols: OnceLock<Box<[FleetCol]>>,
    glob: [FleetSum; 2],
    observations: AtomicU64,
}

/// One column's sums (as `f64` bits) and counts, down and up.
#[derive(Debug, Default)]
struct FleetCol {
    sum: [AtomicU64; 2],
    n: [AtomicU32; 2],
}

/// A sum (as `f64` bits) and its count.
#[derive(Debug, Default)]
struct FleetSum {
    sum: AtomicU64,
    n: AtomicU64,
}

/// `*a += x` on an `f64` stored as bits.
fn add_f64(a: &AtomicU64, x: f64) {
    let mut cur = a.load(Ordering::Relaxed);
    loop {
        let next = (f64::from_bits(cur) + x).to_bits();
        match a.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(seen) => cur = seen,
        }
    }
}

impl FleetTable {
    #[inline]
    fn cols(&self) -> &[FleetCol] {
        self.0.cols.get().map_or(&[], |c| &**c)
    }
}

impl PseudocostTable for FleetTable {
    fn ensure(&mut self, n: usize) {
        let cols = self
            .0
            .cols
            .get_or_init(|| (0..n).map(|_| FleetCol::default()).collect());
        if cols.len() < n {
            *self = FleetTable::default();
            let _ = self
                .0
                .cols
                .set((0..n).map(|_| FleetCol::default()).collect());
        }
    }

    #[inline]
    fn col(&self, j: usize, side: usize) -> (f64, u32) {
        let c = &self.cols()[j];
        (
            f64::from_bits(c.sum[side].load(Ordering::Relaxed)),
            c.n[side].load(Ordering::Relaxed),
        )
    }

    #[inline]
    fn glob(&self, side: usize) -> (f64, u64) {
        let g = &self.0.glob[side];
        (
            f64::from_bits(g.sum.load(Ordering::Relaxed)),
            g.n.load(Ordering::Relaxed),
        )
    }

    fn add(&mut self, j: usize, side: usize, unit: f64) {
        let Some(c) = self.cols().get(j) else {
            return;
        };
        add_f64(&c.sum[side], unit);
        c.n[side].fetch_add(1, Ordering::Relaxed);
        let g = &self.0.glob[side];
        add_f64(&g.sum, unit);
        g.n.fetch_add(1, Ordering::Relaxed);
        self.0.observations.fetch_add(1, Ordering::Relaxed);
    }

    fn observations(&self) -> u64 {
        self.0.observations.load(Ordering::Relaxed)
    }

    fn fork(&self) -> Self {
        FleetTable(Arc::clone(&self.0))
    }

    fn fresh(&self) -> Self {
        FleetTable::default()
    }
}

/// The product rule over a column's down and up gains, each floored at [`PC_EPS`].
fn score(down: f64, up: f64) -> f64 {
    down.max(PC_EPS) * up.max(PC_EPS)
}

impl<T: PseudocostTable> Brancher for Pseudocost<T> {
    fn select(&mut self, lp: &Model, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        self.ensure(lp.num_cols());
        let mut best: Option<(usize, f64)> = None;
        let mut best_score = f64::NEG_INFINITY;
        for (j, &v) in x.iter().enumerate() {
            if !lp.is_integer(j) {
                continue;
            }
            let f_dn = v - v.floor();
            if f_dn.min(1.0 - f_dn) <= int_tol {
                continue; // integral within tolerance — not a candidate
            }
            let (dn, up) = self.gains(j, f_dn);
            let s = score(dn, up);
            if s > best_score {
                best_score = s;
                best = Some((j, v));
            }
        }
        best
    }

    fn observe(&mut self, col: usize, dir: BranchDir, frac_dist: f64, degradation: f64) {
        // Per-unit credit; a degenerate (zero) degradation is a legitimate lesson, not noise.
        let unit = degradation / frac_dist.max(1e-9);
        self.table.add(col, usize::from(dir == BranchDir::Up), unit);
    }

    /// Another racer's rule, on this rule's table forked: a copy of a [`RacerTable`], the same
    /// [`FleetTable`].
    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        Some(Box::new(Pseudocost {
            table: self.table.fork(),
        }))
    }

    fn fresh(&self) -> Option<Box<dyn Brancher + Send>> {
        Some(Box::new(Pseudocost {
            table: self.table.fresh(),
        }))
    }
}

/// Reliability branching (Achterberg, Koch & Martin 2005, Algorithm 3): pseudocost branching that
/// strong-branches the candidates whose pseudocosts are unreliable.
///
/// The candidates are ranked by their pseudocost score. In that order, each candidate observed
/// fewer than [`ETA_REL`] times on either side has both child LPs solved from the node's basis for
/// at most `γ = 2γ̄` dual simplex iterations, `γ̄` the mean iterations per LP so far; the two bound
/// gains update the column's pseudocosts and replace its score. The evaluation stops after
/// [`LOOKAHEAD`] consecutive evaluations find no new best candidate, the best being the
/// highest-scored candidate whose score is final (reliable, or evaluated), and that candidate is
/// branched on, by the product rule. The values of `η_rel`, `λ` and `γ` are the paper's.
///
/// A child LP that is infeasible, or whose bound reaches the cutoff, holds no improving point and
/// is never created (the paper's footnote 3): the node keeps only the other child
/// ([`Branching::OneSide`]), or is pruned when both are empty. Only concluded child LPs decide
/// that; one stopped at its iteration limit contributes its bound gain to the score and the
/// pseudocosts.
///
/// The child LPs are solved on the racer's strong-branching handle ([`NodeView::handle`]), each
/// restored from the node's basis and priced on Dual Devex, so a restore needs no exact edge-weight
/// sweep. Without a node in hand ([`Brancher::select`]) the rule is pseudocost branching.
///
/// On a [`FleetTable`] (`Reliability::fleet`) the observation counts that decide reliability are
/// the fleet's, so a column one racer strong-branches is reliable for every racer.
///
/// A strong-branching budget ([`with_budget`](Self::with_budget), default none) bounds the child
/// LPs' simplex iterations below the root by a quotient of the racer's other LP iterations, the
/// root's included ([`NodeView::lp_iters`]). Once the budget is spent, a node evaluates no further
/// candidate, and the unreliable ones keep their pseudocost scores until the racer's own LP work
/// earns more. The root's strong branching is outside the budget: it initializes the pseudocosts
/// every later node reads. Each racer holds its own budget, as a one-racer search would.
///
/// A strong-branching allowance ([`with_allowance`](Self::with_allowance), default none) bounds
/// the child LPs' simplex iterations below the root over the whole search instead: a share of
/// the iterations of the search's other LPs, plus a fixed number that are free ([`Allowance`]).
/// While more than half of it is left, the rule decides as it does without one. Over the second
/// half the reliability threshold falls from [`ETA_REL`] to [`ETA_FLOOR`], so fewer candidates
/// are evaluated, and once it is spent a node evaluates none until the search's other LPs have
/// earned more. The root's strong branching is outside it, as it is outside the budget. The rule
/// is Achterberg's (2007, "Constraint Integer Programming", §5.7), with his values: half of the
/// node LPs' iterations, 100,000 free, and a threshold falling from 8 to 1.
pub struct Reliability<T: PseudocostTable = RacerTable> {
    pc: Pseudocost<T>,
    /// The node's bound changes plus one child's, reused across probes.
    changes: Vec<(usize, f64, f64)>,
    /// The candidates of the current node, reused across nodes.
    cands: Vec<Cand>,
    /// Child LPs solved, across the search.
    probes: u64,
    /// Strong-branching simplex iterations allowed per iteration of the racer's other LPs;
    /// `None` bounds nothing.
    budget: Option<f64>,
    /// Whether the node being decided is the root, whose probes the budget does not count.
    at_root: bool,
    /// Simplex iterations of the child LPs solved below the root: what the budget has spent,
    /// and the allowance where the search keeps no [`ProbeLedger`].
    spent: u64,
    /// Unreliable candidates the budget left unevaluated, across the search.
    skips: u64,
    /// Whether a probe starts from the previous probe's final basis of the same node
    /// ([`with_chain`](Self::with_chain)).
    chain: bool,
    /// The previous probe's final basis statement, and whether a probe of the current node may
    /// start from it.
    chain_basis: Vec<BasisStatus>,
    chain_live: bool,
    /// Whether candidates are scored with the cutoff history
    /// ([`with_cutoff_history`](Self::with_cutoff_history)).
    cutoff_history: bool,
    /// The strong-branching allowance; `None` bounds nothing.
    allowance: Option<Allowance>,
}

/// A strong-branching allowance: the simplex iterations the child LPs of a search may take
/// below the root.
///
/// With `lp` the iterations of every LP the search solved outside strong branching, the child
/// LPs below the root may have taken `share · lp + free` iterations in all. The counts are the
/// whole search's ([`NodeView::ledger`]), so one allowance holds for every racer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Allowance {
    /// Child-LP iterations allowed per iteration of the search's other LPs.
    pub share: f64,
    /// Child-LP iterations allowed whatever the other LPs took.
    pub free: u64,
}

impl Allowance {
    /// The child-LP iterations `effort` allows in all.
    fn allowed(&self, effort: &Effort) -> f64 {
        self.share * effort.lp_iters as f64 + self.free as f64
    }

    /// The reliability threshold under `effort`: [`ETA_REL`] while at least half of the
    /// allowance is left, then falling linearly to [`ETA_FLOOR`] where it is spent; `None` once
    /// it is overspent, when no candidate is evaluated.
    fn threshold(&self, effort: &Effort) -> Option<f64> {
        let (allowed, used) = (self.allowed(effort), effort.probe_iters as f64);
        if used > allowed {
            return None;
        }
        // The share of the allowance's second half that is left, in [0, 1].
        let left = if allowed > 0.0 {
            (2.0 * (allowed - used) / allowed).min(1.0)
        } else {
            0.0
        };
        Some(f64::from(ETA_FLOOR) + left * f64::from(ETA_REL - ETA_FLOOR))
    }
}

impl Default for Reliability {
    /// Reliability branching on a [`RacerTable`]: each racer learns, and strong-branches, alone.
    fn default() -> Self {
        Reliability::on(Pseudocost::default())
    }
}

impl Reliability<FleetTable> {
    /// Reliability branching on a [`FleetTable`]: every racer of the search reads and writes one
    /// table.
    #[must_use]
    pub fn fleet() -> Self {
        Reliability::on(Pseudocost::fleet())
    }
}

/// Observations on each side before a column's pseudocosts count as reliable: `η_rel` of the
/// paper, which finds 8 the best setting (its §3.3 (iv)).
pub const ETA_REL: u32 = 8;

/// Consecutive evaluations without a new best candidate after which the evaluation stops: the
/// paper's lookahead `λ`, set to 4 (its §3.3 (iii) and (iv)).
pub const LOOKAHEAD: u32 = 4;

/// The least a strong-branching allowance lowers the reliability threshold to: one observation
/// on each side (Achterberg 2007, §5.7), so a column never observed is evaluated while any
/// allowance is left.
pub const ETA_FLOOR: u32 = 1;

/// The child-LP iterations a strong-branching allowance leaves free by default (Achterberg 2007,
/// §5.7). A search whose strong branching takes fewer than this in all never meets its
/// allowance.
pub const ALLOWANCE_FREE: u64 = 100_000;

/// The default share of a strong-branching allowance, as the `sb_allowance` setting spells it:
/// half an iteration per iteration of the search's other LPs (Achterberg 2007, §5.7).
pub const ALLOWANCE_SHARE: &str = "0.5";

/// One branching candidate: column, value, current score, and whether that score is final for
/// this node (reliable pseudocosts, or already evaluated).
#[derive(Debug, Clone, Copy)]
struct Cand {
    col: usize,
    val: f64,
    score: f64,
    settled: bool,
}

/// What one child LP says about its side of a branching.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Probe {
    /// Infeasible, or its bound reaches the cutoff: the child holds no improving point.
    Empty,
    /// The child's bound rose by this much over the node's (a lower estimate when the LP stopped
    /// at its iteration limit).
    Gain(f64),
    /// No usable answer: a numerical failure.
    Unknown,
    /// The time limit ran out.
    Timeout,
}

impl<T: PseudocostTable> Reliability<T> {
    fn on(pc: Pseudocost<T>) -> Self {
        Reliability {
            pc,
            changes: Vec::new(),
            cands: Vec::new(),
            probes: 0,
            budget: None,
            at_root: false,
            spent: 0,
            skips: 0,
            chain: false,
            chain_basis: Vec::new(),
            chain_live: false,
            cutoff_history: true,
            allowance: None,
        }
    }

    /// This rule's settings on `table`, with nothing learned or spent.
    fn like(&self, table: T) -> Self {
        let mut rule = Reliability::on(Pseudocost { table });
        rule.budget = self.budget;
        rule.chain = self.chain;
        rule.cutoff_history = self.cutoff_history;
        rule.allowance = self.allowance;
        rule
    }

    /// This rule with the cutoff history in its score (`on`, the default) or the product rule
    /// over the pseudocosts alone (off). On, a candidate's score adds, at weight `1e-4`, how
    /// often the children of earlier branchings on the column were cut off, as the search records
    /// it ([`NodeView::history`]); its strong-branching gains replace only the pseudocost part.
    #[must_use]
    pub fn with_cutoff_history(mut self, on: bool) -> Self {
        self.cutoff_history = on;
        self
    }

    /// This rule with chained probes (`on`) or with every probe from the node's basis (off, the
    /// default).
    ///
    /// The child LPs of one node differ from the node's LP only in bounds, and a dual simplex
    /// basis stays dual feasible when bounds change. So a probe may start from the final basis of
    /// the node's previous probe instead of the node's own. That basis is the one the
    /// strong-branching handle already holds factored, so the probe skips the restore and its
    /// refactorization. A probe that ends optimal, infeasible or at its iteration cap leaves its
    /// basis for the next; any other end, and every new node, starts again from the node's basis.
    /// A child's optimum, and so its status and bound, do not depend on the starting basis. The
    /// path does, so a probe stopped at its iteration cap can report a different gain.
    #[must_use]
    pub fn with_chain(mut self, on: bool) -> Self {
        self.chain = on;
        self
    }

    /// This rule with a strong-branching budget: below the root, the child LPs may take at most
    /// `quotient` simplex iterations per iteration of the racer's other LPs.
    ///
    /// # Panics
    ///
    /// If `quotient` is negative or not finite.
    #[must_use]
    pub fn with_budget(mut self, quotient: f64) -> Self {
        assert!(
            quotient.is_finite() && quotient >= 0.0,
            "a strong-branching budget quotient is finite and non-negative, not {quotient}"
        );
        self.budget = Some(quotient);
        self
    }

    /// The strong-branching budget quotient; `None` without a budget.
    #[must_use]
    pub fn budget(&self) -> Option<f64> {
        self.budget
    }

    /// This rule with a strong-branching allowance: over the whole search, the child LPs below
    /// the root may take `share` simplex iterations per iteration of the search's other LPs, and
    /// `free` more ([`Allowance`]).
    ///
    /// # Panics
    ///
    /// If `share` is negative or not finite.
    #[must_use]
    pub fn with_allowance(mut self, share: f64, free: u64) -> Self {
        assert!(
            share.is_finite() && share >= 0.0,
            "a strong-branching allowance's share is finite and non-negative, not {share}"
        );
        self.allowance = Some(Allowance { share, free });
        self
    }

    /// The strong-branching allowance; `None` without one.
    #[must_use]
    pub fn allowance(&self) -> Option<Allowance> {
        self.allowance
    }

    /// What strong branching has cost against the other LPs: the search's counts where it keeps
    /// a ledger, this rule's own and its racer's otherwise.
    fn effort(&self, node: &NodeView<'_>) -> Effort {
        match node.ledger {
            Some(ledger) => ledger.read(),
            None => Effort {
                probe_iters: self.spent,
                lp_iters: node.lp_iters,
            },
        }
    }

    /// Count the `iters` simplex iterations of one child LP of `node`.
    fn count_probe(&mut self, node: &mut NodeView<'_>, iters: u64) {
        self.probes += 1;
        if !self.at_root {
            self.spent += iters;
            if let Some(ledger) = node.ledger {
                ledger.add_probe(iters);
            }
        }
        node.probes += 1;
        node.probe_iters += iters;
    }

    /// The pseudocosts learned so far.
    #[must_use]
    pub fn pseudocost(&self) -> &Pseudocost<T> {
        &self.pc
    }

    /// Child LPs solved to decide branchings, across the search.
    #[must_use]
    pub fn probes(&self) -> u64 {
        self.probes
    }

    /// Solve the child of `node` with column `col` restricted to `[lo, hi]` for at most `iters`
    /// dual simplex iterations, from the node's basis, or from the previous probe's final basis
    /// when probes are chained ([`with_chain`](Self::with_chain)).
    fn probe(
        &mut self,
        node: &mut NodeView<'_>,
        opts: &LpOptions,
        col: usize,
        lo: f64,
        hi: f64,
    ) -> Probe {
        if lo > hi {
            return Probe::Empty;
        }
        self.changes.clear();
        self.changes.extend_from_slice(node.bounds);
        self.changes.push((col, lo, hi));
        let basis = if self.chain_live {
            &self.chain_basis
        } else {
            &node.sol.var_status
        };
        let warm = WarmStart {
            basis,
            bound_changes: &self.changes,
        };
        let child = node.handle.reoptimize(node.lp, &warm, opts);
        if self.chain {
            // The child's final basis is dual feasible for every other child of this node when
            // its solve ended in phase 2: optimal, infeasible, or at its iteration cap.
            let phase2 = matches!(child.status, LpStatus::Optimal | LpStatus::Infeasible)
                || (child.status == LpStatus::IterationLimit
                    && child.stop_reason == StopReason::IterationCap);
            self.chain_live = phase2 && child.var_status.len() == node.sol.var_status.len();
            if self.chain_live {
                self.chain_basis.clear();
                self.chain_basis.extend_from_slice(&child.var_status);
            }
        }
        self.count_probe(node, child.iters);
        node.probe_refactorizes += child.refactorizes;
        let outcome = ProbeOutcome::of(&child);
        if outcome.failed() {
            // A numerical failure: the next probe starts from a fresh handle.
            node.handle.clear();
        }
        read(&outcome, node)
    }

    /// The child LP of `task` solved by this racer, from the node's basis on its handle.
    fn solve_task(
        &mut self,
        node: &mut NodeView<'_>,
        opts: &LpOptions,
        task: ProbeTask,
    ) -> ProbeOutcome {
        if task.lo > task.hi {
            return ProbeOutcome::empty();
        }
        self.changes.clear();
        self.changes.extend_from_slice(node.bounds);
        self.changes.push((task.col, task.lo, task.hi));
        let warm = WarmStart {
            basis: &node.sol.var_status,
            bound_changes: &self.changes,
        };
        let child = node.handle.reoptimize(node.lp, &warm, opts);
        self.count_probe(node, child.iters);
        node.probe_refactorizes += child.refactorizes;
        let outcome = ProbeOutcome::of(&child);
        if outcome.failed() {
            node.handle.clear();
        }
        outcome
    }

    /// Task `i` of the posted batch `ticket`: read once some racer recorded it, solving unclaimed
    /// tasks of the batch here while it waits.
    fn helped(
        &mut self,
        node: &mut NodeView<'_>,
        helpers: &dyn ProbeHelpers,
        ticket: u64,
        i: usize,
        opts: &LpOptions,
    ) -> Probe {
        loop {
            if let Some(outcome) = helpers.outcome(ticket, i) {
                return read(&outcome, node);
            }
            if let Some((j, task)) = helpers.claim(ticket) {
                let outcome = self.solve_task(node, opts, task);
                helpers.finish(ticket, j, outcome);
                continue;
            }
            if node.deadline.is_some_and(|d| Instant::now() >= d) {
                return Probe::Timeout;
            }
        }
    }
}

/// Closes a posted batch when the branching that posted it ends.
struct Closer<'h>(Option<(&'h dyn ProbeHelpers, u64)>);

impl Drop for Closer<'_> {
    fn drop(&mut self) {
        if let Some((helpers, ticket)) = self.0 {
            helpers.close(ticket);
        }
    }
}

/// What `outcome` says about its side of `node`'s branching.
fn read(outcome: &ProbeOutcome, node: &NodeView<'_>) -> Probe {
    let node_key = node.dir * node.sol.objective;
    let key = node.dir * outcome.objective;
    match outcome.status {
        LpStatus::Infeasible => Probe::Empty,
        LpStatus::Optimal if key >= node.cutoff_key => Probe::Empty,
        LpStatus::Optimal => Probe::Gain((key - node_key).max(0.0)),
        LpStatus::IterationLimit => match outcome.stop_reason {
            StopReason::TimeLimit => Probe::Timeout,
            StopReason::IterationCap if key.is_finite() => Probe::Gain((key - node_key).max(0.0)),
            _ => Probe::Unknown,
        },
        LpStatus::Unbounded => Probe::Unknown,
    }
}

impl<T: PseudocostTable> Brancher for Reliability<T> {
    fn select(&mut self, lp: &Model, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        self.pc.select(lp, x, int_tol)
    }

    fn observe(&mut self, col: usize, dir: BranchDir, frac_dist: f64, degradation: f64) {
        self.pc.observe(col, dir, frac_dist, degradation);
    }

    /// Another racer's rule, on this rule's table forked: a copy of a [`RacerTable`], the same
    /// [`FleetTable`].
    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        Some(Box::new(self.like(self.pc.table.fork())))
    }

    /// The same rule and settings on an empty table of the same kind.
    fn fresh(&self) -> Option<Box<dyn Brancher + Send>> {
        Some(Box::new(self.like(self.pc.table.fresh())))
    }

    fn budget_skips(&self) -> u64 {
        self.skips
    }

    fn branch(&mut self, node: &mut NodeView<'_>) -> Branching {
        let lp = node.lp;
        self.pc.ensure(lp.num_cols());
        let history = node.history.filter(|_| self.cutoff_history);
        // A new node: its first probe starts from its own basis.
        self.chain_live = false;
        // The budget and the allowance bind below the root; the root's own probes are outside
        // both.
        self.at_root = node.bounds.is_empty();
        let allowance = self.allowance.filter(|_| !self.at_root);
        // The observations a side needs at this node: fewer as the allowance runs out, and
        // `None` once it is spent, when every candidate keeps its pseudocost score.
        let eta = match allowance {
            Some(a) => a.threshold(&self.effort(node)),
            None => Some(f64::from(ETA_REL)),
        };
        // Candidates the allowance alone leaves unevaluated at this node.
        let mut lowered = 0;
        self.cands.clear();
        for (j, &v) in node.sol.x.iter().enumerate() {
            if !lp.is_integer(j) {
                continue;
            }
            let f_dn = v - v.floor();
            if f_dn.min(1.0 - f_dn) <= node.int_tol {
                continue;
            }
            let (dn, up) = self.pc.gains(j, f_dn);
            let score = match history {
                Some(h) => self.pc.with_cutoffs(h, j, dn, up),
                None => score(dn, up),
            };
            let observed = self.pc.reliability(j);
            let settled = eta.is_none_or(|eta| f64::from(observed) >= eta);
            lowered += u64::from(settled && observed < ETA_REL);
            self.cands.push(Cand {
                col: j,
                val: v,
                score,
                settled,
            });
        }
        if self.cands.is_empty() {
            return Branching::Integral;
        }
        self.skips += lowered;
        // Pseudocost order, best first; a stable sort keeps column order among equal scores.
        self.cands.sort_by(|a, b| b.score.total_cmp(&a.score));
        if self.cands.iter().all(|c| c.settled) {
            // Every candidate is reliable: pseudocost branching.
            let top = self.cands[0];
            return Branching::On {
                col: top.col,
                val: top.val,
            };
        }
        let mut opts = LpOptions {
            edge_weight: EdgeWeightMode::DualDevex,
            max_iters: ((2.0 * node.mean_lp_iters).ceil() as u64).max(1),
            ..node.opts.clone()
        };
        let limit = match self.budget {
            Some(q) if !self.at_root => Some(q * node.lp_iters as f64),
            _ => None,
        };
        // The best candidate whose score is final: at first the best reliable one, which the sort
        // puts first among them. LOOKAHEAD consecutive evaluations that do not beat it end the
        // evaluation.
        let mut best = self.cands.iter().position(|c| c.settled);
        let mut tries = 0;
        let mut spent_out = false;
        // At the root, with racers waiting for its first nodes, post every unreliable candidate's
        // two children in evaluation order: they solve ahead while this racer reads the outcomes in
        // order, so the lookahead decides exactly as it would one probe at a time.
        let helpers = if self.at_root && !self.chain {
            node.helpers
        } else {
            None
        };
        let mut posted: Option<(u64, Vec<usize>)> = None;
        if let Some(h) = helpers
            && time_left(node.deadline, &mut opts)
        {
            let mut tasks = Vec::new();
            let mut slot = vec![usize::MAX; self.cands.len()];
            for (i, c) in self.cands.iter().enumerate() {
                if c.settled {
                    continue;
                }
                let (lo, hi) = node.col_bounds(c.col);
                slot[i] = tasks.len();
                tasks.push(ProbeTask {
                    col: c.col,
                    lo,
                    hi: c.val.floor(),
                });
                tasks.push(ProbeTask {
                    col: c.col,
                    lo: c.val.ceil(),
                    hi,
                });
            }
            posted = Some((h.post(&tasks, &opts), slot));
        }
        // Closed on every way out, a decision or a timeout: the racers still waiting stop claiming.
        let _close = Closer(helpers.zip(posted.as_ref().map(|p| p.0)));
        for i in 0..self.cands.len() {
            if self.cands[i].settled {
                continue;
            }
            if limit.is_some_and(|l| self.spent as f64 >= l)
                || allowance.is_some_and(|a| a.threshold(&self.effort(node)).is_none())
            {
                // The budget or the allowance is spent: the rest keep their pseudocost scores.
                self.skips += self.cands[i..].iter().filter(|c| !c.settled).count() as u64;
                spent_out = true;
                break;
            }
            let Cand { col, val, .. } = self.cands[i];
            let (lo, hi) = node.col_bounds(col);
            let (fl, ce) = (val.floor(), val.ceil());
            if !time_left(node.deadline, &mut opts) {
                break;
            }
            let (down, up) = if let (Some(h), Some((ticket, slot))) = (helpers, &posted) {
                let down = self.helped(node, h, *ticket, slot[i], &opts);
                if down == Probe::Timeout {
                    break;
                }
                let up = self.helped(node, h, *ticket, slot[i] + 1, &opts);
                (down, up)
            } else {
                let down = self.probe(node, &opts, col, lo, fl);
                if down == Probe::Timeout || !time_left(node.deadline, &mut opts) {
                    break;
                }
                (down, self.probe(node, &opts, col, ce, hi))
            };
            if up == Probe::Timeout {
                break;
            }
            let f_dn = val - fl;
            if let Probe::Gain(g) = down {
                self.pc.observe(col, BranchDir::Down, f_dn, g);
            }
            if let Probe::Gain(g) = up {
                self.pc.observe(col, BranchDir::Up, 1.0 - f_dn, g);
            }
            match (down, up) {
                (Probe::Empty, Probe::Empty) => return Branching::Prune,
                (Probe::Empty, _) => {
                    return Branching::OneSide {
                        col,
                        val,
                        keep: BranchDir::Up,
                    };
                }
                (_, Probe::Empty) => {
                    return Branching::OneSide {
                        col,
                        val,
                        keep: BranchDir::Down,
                    };
                }
                _ => {}
            }
            // A side without an answer keeps its pseudocost prediction.
            let (pc_dn, pc_up) = self.pc.gains(col, f_dn);
            let side = |p: Probe, predicted: f64| match p {
                Probe::Gain(g) => g,
                _ => predicted,
            };
            let (g_dn, g_up) = (side(down, pc_dn), side(up, pc_up));
            let scored = match history {
                Some(h) => self.pc.with_cutoffs(h, col, g_dn, g_up),
                None => score(g_dn, g_up),
            };
            let c = &mut self.cands[i];
            c.score = scored;
            c.settled = true;
            if best.is_none_or(|b| self.cands[i].score > self.cands[b].score) {
                best = Some(i);
                tries = 0;
            } else {
                tries += 1;
                if tries >= LOOKAHEAD {
                    break;
                }
            }
        }
        if spent_out {
            // The best score over every candidate: strong branching's where it ran, the
            // pseudocost prediction elsewhere. With no probe at this node, pseudocost branching.
            let mut top = 0;
            for (i, c) in self.cands.iter().enumerate() {
                if c.score > self.cands[top].score {
                    top = i;
                }
            }
            best = Some(top);
        }
        // Without a final score (every probe timed out), the pseudocost ranking decides.
        let chosen = self.cands[best.unwrap_or(0)];
        Branching::On {
            col: chosen.col,
            val: chosen.val,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Driver, PresolveMode, VarType};
    use crate::model::{ModelBuilder, VarRef};

    fn three_int_lp() -> Model {
        let mut b = ModelBuilder::new();
        for name in ["a", "b", "c"] {
            b.add_var(name, 1.0, 0.0, 10.0);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 3];
        lp
    }

    /// The cutoff history: where the pseudocosts tie, the column whose earlier branchings were
    /// cut off more often scores higher; where they differ, they decide.
    #[test]
    fn the_cutoff_history_breaks_pseudocost_ties() {
        let pc = Pseudocost::default();
        let h = BranchHistory::default();
        h.ensure(4);
        for dir in [BranchDir::Down, BranchDir::Up] {
            h.record(1, dir, false);
            h.record(2, dir, true);
            h.record(3, dir, true);
            h.record(3, dir, false);
        }
        let tie = |j| pc.with_cutoffs(&h, j, 0.0, 0.0);
        assert!(tie(2) > tie(3), "always cut off beats half the time");
        assert!(tie(3) > tie(1), "half the time beats never");
        // a column with no history of its own reads the rate over the columns
        assert!(tie(0) > tie(1) && tie(0) < tie(2));
        assert!(
            pc.with_cutoffs(&h, 1, 1.0, 1.0) > pc.with_cutoffs(&h, 2, 0.5, 0.5),
            "the pseudocosts outweigh the history"
        );
        assert_eq!(h.children(), 8);
    }

    #[test]
    fn picks_closest_to_half() {
        let lp = three_int_lp();
        let got = MostFractional.select(&lp, &[1.1, 2.5, 3.9], 1e-6);
        assert_eq!(got, Some((1, 2.5)));
    }

    #[test]
    fn integral_point_selects_nothing() {
        let lp = three_int_lp();
        assert_eq!(
            MostFractional.select(&lp, &[1.0, 2.0 + 1e-9, 3.0 - 1e-9], 1e-6),
            None
        );
    }

    #[test]
    fn pseudocost_learns_to_prefer_the_impactful_column() {
        // x = [0.5, 0.4]: most-fractional would take col 0. Teach the rule that col 1 moves the
        // bound hard on both sides and col 0 barely at all — col 1 must win the next select.
        let lp = three_int_lp();
        let mut pc = Pseudocost::default();
        for _ in 0..3 {
            pc.observe(0, BranchDir::Down, 0.5, 0.001);
            pc.observe(0, BranchDir::Up, 0.5, 0.001);
            pc.observe(1, BranchDir::Down, 0.4, 5.0);
            pc.observe(1, BranchDir::Up, 0.6, 4.0);
        }
        assert_eq!(pc.observations(), 12);
        let got = pc.select(&lp, &[0.5, 0.4, 3.0], 1e-6);
        assert_eq!(
            got,
            Some((1, 0.4)),
            "history must outrank raw fractionality"
        );
    }

    #[test]
    fn pseudocost_cold_start_acts_most_fractional() {
        // No observations: score = f⁻·f⁺, maximized at frac ½ — col 1 (2.5) wins, like the
        // most-fractional carry.
        let lp = three_int_lp();
        let got = Pseudocost::default().select(&lp, &[1.1, 2.5, 3.9], 1e-6);
        assert_eq!(got, Some((1, 2.5)));
    }

    #[test]
    fn pseudocost_integral_point_selects_nothing() {
        let lp = three_int_lp();
        assert_eq!(
            Pseudocost::default().select(&lp, &[1.0, 2.0, 3.0 - 1e-9], 1e-6),
            None
        );
    }

    #[test]
    fn skips_continuous_columns() {
        let mut lp = three_int_lp();
        lp.col_type[1] = VarType::Continuous; // the most fractional value no longer counts
        let got = MostFractional.select(&lp, &[1.1, 2.5, 3.9], 1e-6);
        assert_eq!(
            got,
            Some((0, 1.1)),
            "ties beyond b: a (0.1) beats c (0.1) by index"
        );
    }

    /// One integer column `x` in `[0, 1]` held at `target` by the equality
    /// `scale · x − p + q = scale · target`, where `p, q ≥ 0` cost `cost` each: the LP puts `x` at
    /// `target` for free, and a branch moves the bound by `cost · scale · distance`.
    fn part(b: &mut ModelBuilder, i: usize, scale: f64, target: f64, cost: f64) -> VarRef {
        let x = b.add_var(format!("x{i}"), 0.0, 0.0, 1.0);
        let p = b.add_var(format!("p{i}"), cost, 0.0, f64::INFINITY);
        let q = b.add_var(format!("q{i}"), cost, 0.0, f64::INFINITY);
        let rhs = scale * target;
        b.add_constraint(
            format!("r{i}"),
            &[(x, scale), (p, -1.0), (q, 1.0)],
            rhs,
            rhs,
        );
        x
    }

    /// A model of independent parts, `(scale, target, cost)` each; only the `x` columns are
    /// integer.
    fn parts(spec: &[(f64, f64, f64)]) -> Model {
        let mut b = ModelBuilder::new();
        for (i, &(scale, target, cost)) in spec.iter().enumerate() {
            part(&mut b, i, scale, target, cost);
        }
        let mut lp = b.build().unwrap();
        for i in 0..spec.len() {
            lp.col_type[3 * i] = VarType::Integer;
        }
        lp
    }

    fn lp_opts() -> LpOptions {
        LpOptions {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..LpOptions::default()
        }
    }

    /// Branch the root of `lp` with `rule` and a cutoff of `cutoff_key`; returns the decision and
    /// the child LPs solved.
    fn branch_root(rule: &mut dyn Brancher, lp: &Model, cutoff_key: f64) -> (Branching, u64) {
        branch_at(rule, lp, cutoff_key, &[], 0)
    }

    /// Branch a node of `lp` under the bound changes `bounds` (empty: the root), for a racer whose
    /// other LPs took `lp_iters` simplex iterations.
    fn branch_at(
        rule: &mut dyn Brancher,
        lp: &Model,
        cutoff_key: f64,
        bounds: &[(usize, f64, f64)],
        lp_iters: u64,
    ) -> (Branching, u64) {
        branch_until(rule, lp, cutoff_key, bounds, lp_iters, None)
    }

    /// [`branch_at`] with the solve's deadline.
    fn branch_until(
        rule: &mut dyn Brancher,
        lp: &Model,
        cutoff_key: f64,
        bounds: &[(usize, f64, f64)],
        lp_iters: u64,
        deadline: Option<Instant>,
    ) -> (Branching, u64) {
        branch_on(rule, lp, cutoff_key, bounds, lp_iters, deadline, None)
    }

    /// [`branch_until`] in a search that keeps the strong-branching ledger `ledger`.
    fn branch_on(
        rule: &mut dyn Brancher,
        lp: &Model,
        cutoff_key: f64,
        bounds: &[(usize, f64, f64)],
        lp_iters: u64,
        deadline: Option<Instant>,
        ledger: Option<&ProbeLedger>,
    ) -> (Branching, u64) {
        let opts = lp_opts();
        let sol = crate::lp::solve(lp, &opts);
        assert_eq!(sol.status, LpStatus::Optimal);
        let mut handle = LpReopt::new();
        let mut node = NodeView {
            lp,
            bounds,
            sol: &sol,
            dir: 1.0,
            cutoff_key,
            int_tol: 1e-6,
            opts: &opts,
            deadline,
            mean_lp_iters: 50.0,
            lp_iters,
            handle: &mut handle,
            probes: 0,
            probe_iters: 0,
            probe_refactorizes: 0,
            helpers: None,
            depth: 0,
            incumbent: None,
            points: None,
            history: None,
            ledger,
        };
        let b = rule.branch(&mut node);
        (b, node.probes)
    }

    #[test]
    fn the_budget_bounds_strong_branching_below_the_root_only() {
        // The model of the test below: pseudocost picks column 0, strong branching column 3.
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        // A bound change that changes nothing (column 1 is continuous in [0, ∞)) marks a node
        // below the root without moving its LP.
        let below: &[(usize, f64, f64)] = &[(1, 0.0, f64::INFINITY)];

        // A zero budget leaves the root alone: its probes initialize the pseudocosts.
        let mut rel = Reliability::default().with_budget(0.0);
        let (b, probes) = branch_root(&mut rel, &lp, f64::INFINITY);
        assert!(matches!(b, Branching::On { col: 3, .. }), "{b:?}");
        assert_eq!((probes, rel.budget_skips()), (4, 0));

        // Below the root it allows nothing: no child LP, both candidates skipped, and the
        // pseudocost ranking decides.
        let mut rel = Reliability::default().with_budget(0.0);
        let (b, probes) = branch_at(&mut rel, &lp, f64::INFINITY, below, 1_000);
        assert!(matches!(b, Branching::On { col: 0, .. }), "{b:?}");
        assert_eq!((probes, rel.budget_skips()), (0, 2));

        // A budget the node cannot spend decides as no budget does.
        let mut rel = Reliability::default().with_budget(1e9);
        let (b, probes) = branch_at(&mut rel, &lp, f64::INFINITY, below, 1_000);
        assert!(matches!(b, Branching::On { col: 3, .. }), "{b:?}");
        assert_eq!((probes, rel.budget_skips()), (4, 0));
        let mut free = Reliability::default();
        assert_eq!(
            branch_at(&mut free, &lp, f64::INFINITY, below, 1_000),
            (b, probes)
        );

        // One iteration of budget buys the first probe pair and not the second.
        let mut rel = Reliability::default().with_budget(1.0);
        let (_, probes) = branch_at(&mut rel, &lp, f64::INFINITY, below, 1);
        assert_eq!((probes, rel.budget_skips()), (2, 1));
    }

    #[test]
    fn a_forked_rule_keeps_the_budget_and_starts_unspent() {
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let below: &[(usize, f64, f64)] = &[(1, 0.0, f64::INFINITY)];
        let mut rel = Reliability::default().with_budget(1.0);
        let _ = branch_at(&mut rel, &lp, f64::INFINITY, below, 1);
        assert_eq!(rel.budget_skips(), 1);
        let mut fork = rel.fork().expect("reliability forks");
        assert_eq!(fork.budget_skips(), 0);
        // The fork's budget is the quotient's, not what the parent has spent: the same node buys
        // it the same first pair.
        let (_, probes) = branch_at(&mut *fork, &lp, f64::INFINITY, below, 1);
        assert_eq!((probes, fork.budget_skips()), (2, 1));
    }

    /// A reading of a ledger that holds `probe` child-LP iterations below the root and `lp`
    /// iterations of other LPs.
    fn effort(probe: u64, lp: u64) -> Effort {
        Effort {
            probe_iters: probe,
            lp_iters: lp,
        }
    }

    #[test]
    fn the_threshold_falls_over_the_second_half_of_the_allowance() {
        let a = Allowance {
            share: 0.5,
            free: 100,
        };
        // Nothing spent, and anything up to half: the paper's threshold.
        assert_eq!(a.threshold(&effort(0, 0)), Some(f64::from(ETA_REL)));
        assert_eq!(a.threshold(&effort(50, 0)), Some(f64::from(ETA_REL)));
        // Past half it falls linearly, to the floor where the allowance is spent.
        let at = |used| a.threshold(&effort(used, 0)).expect("allowance left");
        assert!((at(60) - 6.6).abs() < 1e-12, "{}", at(60));
        assert!((at(75) - 4.5).abs() < 1e-12, "{}", at(75));
        assert!((at(90) - 2.4).abs() < 1e-12, "{}", at(90));
        assert_eq!(at(100), f64::from(ETA_FLOOR));
        // Spent: no candidate is evaluated.
        assert_eq!(a.threshold(&effort(101, 0)), None);
        // The other LPs earn more at the share.
        assert_eq!(a.threshold(&effort(101, 1_000)), Some(f64::from(ETA_REL)));
        assert_eq!(a.threshold(&effort(601, 1_000)), None);
    }

    #[test]
    fn the_allowance_bounds_strong_branching_below_the_root_only() {
        // The budget test's model: pseudocost picks column 0, strong branching column 3.
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let below: &[(usize, f64, f64)] = &[(1, 0.0, f64::INFINITY)];

        // An allowance of nothing leaves the root alone.
        let mut rel = Reliability::default().with_allowance(0.0, 0);
        let (b, probes) = branch_root(&mut rel, &lp, f64::INFINITY);
        assert!(matches!(b, Branching::On { col: 3, .. }), "{b:?}");
        assert_eq!((probes, rel.budget_skips()), (4, 0));

        // Below the root, an allowance of nothing is spent by the first probe pair: the second
        // candidate is skipped, and the next node solves no child LP at all.
        let mut rel = Reliability::default().with_allowance(0.0, 0);
        let (_, probes) = branch_at(&mut rel, &lp, f64::INFINITY, below, 1_000);
        assert_eq!((probes, rel.budget_skips()), (2, 1));
        let (b, probes) = branch_at(&mut rel, &lp, f64::INFINITY, below, 1_000);
        assert!(matches!(b, Branching::On { .. }), "{b:?}");
        assert_eq!((probes, rel.budget_skips()), (0, 3));

        // An allowance the node cannot spend decides as no allowance does.
        let mut rel = Reliability::default().with_allowance(0.0, ALLOWANCE_FREE);
        let (b, probes) = branch_at(&mut rel, &lp, f64::INFINITY, below, 1_000);
        assert!(matches!(b, Branching::On { col: 3, .. }), "{b:?}");
        assert_eq!((probes, rel.budget_skips()), (4, 0));
        let mut free = Reliability::default();
        assert_eq!(
            branch_at(&mut free, &lp, f64::INFINITY, below, 1_000),
            (b, probes)
        );
    }

    #[test]
    fn an_allowance_running_out_takes_fewer_observations_as_reliable() {
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let below: &[(usize, f64, f64)] = &[(1, 0.0, f64::INFINITY)];
        // Both candidates observed twice on each side: unreliable at the paper's threshold.
        let observed = |rule: &mut dyn Brancher| {
            for col in [0, 3] {
                for dir in [BranchDir::Down, BranchDir::Up] {
                    rule.observe(col, dir, 0.5, 1.0);
                    rule.observe(col, dir, 0.5, 1.0);
                }
            }
        };
        let mut free = Reliability::default();
        // Size the table before the observations land in it.
        let _ = free.select(&lp, &[0.0; 6], 1e-6);
        observed(&mut free);
        let (_, probes) = branch_at(&mut free, &lp, f64::INFINITY, below, 1_000);
        assert_eq!(probes, 4, "two observations a side are not reliable");

        // With 95 of 100 allowed iterations spent the threshold is 1.7: neither candidate is
        // evaluated, and both count as left unevaluated.
        let ledger = ProbeLedger::default();
        ledger.add_probe(95);
        let mut rel = Reliability::default().with_allowance(0.0, 100);
        let _ = rel.select(&lp, &[0.0; 6], 1e-6);
        observed(&mut rel);
        let (b, probes) = branch_on(
            &mut rel,
            &lp,
            f64::INFINITY,
            below,
            1_000,
            None,
            Some(&ledger),
        );
        assert!(matches!(b, Branching::On { .. }), "{b:?}");
        assert_eq!((probes, rel.budget_skips()), (0, 2));
        assert_eq!(ledger.probe_iters(), 95, "no child LP was solved");
    }

    #[test]
    fn every_racer_spends_from_one_allowance() {
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let below: &[(usize, f64, f64)] = &[(1, 0.0, f64::INFINITY)];
        let ledger = ProbeLedger::default();
        let mut rel = Reliability::default().with_allowance(0.0, 0);
        let mut fork = rel.fork().expect("reliability forks");
        // One racer's first probe pair spends the search's allowance.
        let (_, probes) = branch_on(&mut rel, &lp, f64::INFINITY, below, 0, None, Some(&ledger));
        assert_eq!(probes, 2);
        assert!(ledger.probe_iters() > 0);
        // The other racer's rule, which solved nothing itself, evaluates no candidate.
        let (_, probes) = branch_on(
            &mut *fork,
            &lp,
            f64::INFINITY,
            below,
            0,
            None,
            Some(&ledger),
        );
        assert_eq!((probes, fork.budget_skips()), (0, 2));

        // A fork keeps the allowance's share: where the search's other LPs have earned enough,
        // it evaluates as a rule without an allowance does.
        let rel = Reliability::default().with_allowance(1.0, 0);
        let mut fork = rel.fork().expect("reliability forks");
        let ledger = ProbeLedger::default();
        ledger.add_lp(1_000_000);
        let (_, probes) = branch_on(
            &mut *fork,
            &lp,
            f64::INFINITY,
            below,
            0,
            None,
            Some(&ledger),
        );
        assert_eq!((probes, fork.budget_skips()), (4, 0));
    }

    /// A child's final basis serves another child of the same node: started from it, the
    /// strong-branching handle skips the restore (no refactorization) and reaches the same child
    /// optimum as a probe from the node's basis.
    #[test]
    fn a_probe_from_a_sibling_basis_skips_the_refactorization() {
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let opts = lp_opts();
        let root = crate::lp::solve(&lp, &opts);
        assert_eq!(root.status, LpStatus::Optimal);
        let (lo, hi) = (lp.col_lower[3], lp.col_upper[3]);
        let down_bounds = [(3, lo, 0.0)];
        let up_bounds = [(3, 1.0, hi)];
        let mut handle = LpReopt::new();
        let down = handle.reoptimize(
            &lp,
            &WarmStart {
                basis: &root.var_status,
                bound_changes: &down_bounds,
            },
            &opts,
        );
        assert_eq!(down.status, LpStatus::Optimal);
        let chained = handle.reoptimize(
            &lp,
            &WarmStart {
                basis: &down.var_status,
                bound_changes: &up_bounds,
            },
            &opts,
        );
        assert_eq!(
            chained.refactorizes, 0,
            "the held basis needs no refactorization"
        );
        let fresh = crate::lp::reoptimize(
            &lp,
            &WarmStart {
                basis: &root.var_status,
                bound_changes: &up_bounds,
            },
            &opts,
        );
        assert_eq!(chained.status, fresh.status);
        assert!(
            (chained.objective - fresh.objective).abs() <= 1e-9 * fresh.objective.abs().max(1.0),
            "{} against {}",
            chained.objective,
            fresh.objective
        );
    }

    /// Chained probes reach the same decision and the same pseudocost gains as probes from the
    /// node's basis when every child solves to optimality, and they do chain.
    #[test]
    fn chained_probes_decide_as_probes_from_the_node_basis() {
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let mut plain = Reliability::default();
        let (b0, p0) = branch_root(&mut plain, &lp, f64::INFINITY);
        let mut chained = Reliability::default().with_chain(true);
        let (b1, p1) = branch_root(&mut chained, &lp, f64::INFINITY);
        assert_eq!(format!("{b0:?}"), format!("{b1:?}"));
        assert_eq!(p0, p1);
        assert!(
            chained.chain_live,
            "the last probe left its basis for the next"
        );
        assert!(!plain.chain_live);
        let (g0, g1) = (plain.pc.gains(3, 0.5), chained.pc.gains(3, 0.5));
        assert!(
            (g0.0 - g1.0).abs() < 1e-6 && (g0.1 - g1.1).abs() < 1e-6,
            "{g0:?} {g1:?}"
        );
    }

    #[test]
    fn strong_branching_picks_the_column_that_moves_the_bound() {
        // Column 0 sits at ½ and moves the bound by 0.01 either way; column 3 sits at 0.3 and
        // moves it by 30 down and 70 up. Cold pseudocosts score fractionality (0.25 against 0.21)
        // and pick column 0; strong branching measures both and picks column 3.
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let (pc, pc_probes) = branch_root(&mut Pseudocost::default(), &lp, f64::INFINITY);
        assert!(matches!(pc, Branching::On { col: 0, .. }), "{pc:?}");
        assert_eq!(pc_probes, 0);
        let mut rel = Reliability::default();
        let (b, probes) = branch_root(&mut rel, &lp, f64::INFINITY);
        assert!(matches!(b, Branching::On { col: 3, .. }), "{b:?}");
        assert_eq!(probes, 4, "both children of both candidates");
        // The gains seeded the pseudocosts: 30 / 0.3 down and 70 / 0.7 up per unit.
        let (down, up) = rel.pc.gains(3, 0.5);
        assert!(
            (down - 50.0).abs() < 1e-6 && (up - 50.0).abs() < 1e-6,
            "{down} {up}"
        );
    }

    /// A deadline already past stops strong branching before its first probe, although the node
    /// options still carry a time limit: each probe gets what is left before the deadline, not
    /// that limit afresh. The decision then falls back to the pseudocost scores.
    #[test]
    fn strong_branching_stops_at_the_deadline() {
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let past = Instant::now();
        let (b, probes) = branch_until(
            &mut Reliability::default(),
            &lp,
            f64::INFINITY,
            &[],
            0,
            Some(past),
        );
        assert_eq!(probes, 0, "no probe after the deadline");
        assert!(matches!(b, Branching::On { .. }), "{b:?}");
        // The same node with time left probes both candidates.
        let later = Some(Instant::now() + std::time::Duration::from_secs(60));
        let (_, probes) = branch_until(
            &mut Reliability::default(),
            &lp,
            f64::INFINITY,
            &[],
            0,
            later,
        );
        assert_eq!(probes, 4);
    }

    #[test]
    fn an_infeasible_child_keeps_only_the_other_side() {
        // x ≤ 0.6 by a row: the up child (x ≥ 1) is infeasible.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 2.0)], f64::NEG_INFINITY, 1.2);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer];
        let (b, probes) = branch_root(&mut Reliability::default(), &lp, f64::INFINITY);
        assert!(
            matches!(
                b,
                Branching::OneSide {
                    col: 0,
                    keep: BranchDir::Down,
                    ..
                }
            ),
            "{b:?}"
        );
        assert_eq!(probes, 2);
    }

    #[test]
    fn children_past_the_cutoff_prune_the_node() {
        // Both children of the one candidate raise the bound by 50; a cutoff 1 above the node's
        // bound leaves neither.
        let lp = parts(&[(10.0, 0.5, 10.0)]);
        let (b, _) = branch_root(&mut Reliability::default(), &lp, 1.0);
        assert_eq!(b, Branching::Prune);
        let (pc, _) = branch_root(&mut Pseudocost::default(), &lp, 1.0);
        assert!(matches!(pc, Branching::On { col: 0, .. }), "{pc:?}");
    }

    #[test]
    fn reliable_pseudocosts_are_not_strong_branched() {
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let mut rel = Reliability::default();
        for col in [0, 3] {
            for _ in 0..ETA_REL {
                rel.observe(col, BranchDir::Down, 0.5, 1.0);
                rel.observe(col, BranchDir::Up, 0.5, 1.0);
            }
        }
        let (b, probes) = branch_root(&mut rel, &lp, f64::INFINITY);
        assert_eq!(probes, 0);
        // Equal learned pseudocosts: the choice is the product rule's, column 0 at ½.
        assert!(matches!(b, Branching::On { col: 0, .. }), "{b:?}");
    }

    /// Other racers that solved every child of a posted batch before the brancher reads it: each
    /// task is solved at post time on this helper's own handle, from the root's basis.
    struct Eager {
        lp: Model,
        basis: Vec<BasisStatus>,
        posted: std::sync::Mutex<(u64, Vec<ProbeOutcome>)>,
    }

    impl ProbeHelpers for Eager {
        fn post(&self, tasks: &[ProbeTask], opts: &LpOptions) -> u64 {
            let mut handle = LpReopt::new();
            let outcomes = tasks
                .iter()
                .map(|t| {
                    if t.lo > t.hi {
                        return ProbeOutcome::empty();
                    }
                    let change = [(t.col, t.lo, t.hi)];
                    let warm = WarmStart {
                        basis: &self.basis,
                        bound_changes: &change,
                    };
                    ProbeOutcome::of(&handle.reoptimize(&self.lp, &warm, opts))
                })
                .collect();
            let mut posted = self.posted.lock().unwrap();
            posted.0 += 1;
            posted.1 = outcomes;
            posted.0
        }
        fn claim(&self, _ticket: u64) -> Option<(usize, ProbeTask)> {
            None
        }
        fn finish(&self, _ticket: u64, _i: usize, _outcome: ProbeOutcome) {}
        fn outcome(&self, ticket: u64, i: usize) -> Option<ProbeOutcome> {
            let posted = self.posted.lock().unwrap();
            (posted.0 == ticket).then(|| posted.1[i])
        }
        fn close(&self, _ticket: u64) {}
    }

    /// Branch the root of `lp` with `helpers` offered.
    fn branch_helped(
        rule: &mut dyn Brancher,
        lp: &Model,
        helpers: &dyn ProbeHelpers,
    ) -> (Branching, u64) {
        let opts = lp_opts();
        let sol = crate::lp::solve(lp, &opts);
        assert_eq!(sol.status, LpStatus::Optimal);
        let mut handle = LpReopt::new();
        let mut node = NodeView {
            lp,
            bounds: &[],
            sol: &sol,
            dir: 1.0,
            cutoff_key: f64::INFINITY,
            int_tol: 1e-6,
            opts: &opts,
            deadline: None,
            mean_lp_iters: 50.0,
            lp_iters: 0,
            handle: &mut handle,
            probes: 0,
            probe_iters: 0,
            probe_refactorizes: 0,
            helpers: Some(helpers),
            depth: 0,
            incumbent: None,
            points: None,
            history: None,
            ledger: None,
        };
        let b = rule.branch(&mut node);
        (b, node.probes)
    }

    fn eager(lp: &Model) -> Eager {
        let sol = crate::lp::solve(lp, &lp_opts());
        Eager {
            lp: lp.clone(),
            basis: sol.var_status,
            posted: std::sync::Mutex::new((0, Vec::new())),
        }
    }

    /// With every child solved by other racers, the root reads their outcomes in its own order and
    /// takes the decision it takes alone, solving none itself: the lookahead still stops at the
    /// fifth candidate, and an infeasible child still keeps only the other side.
    #[test]
    fn a_helped_root_decides_as_it_would_alone() {
        let mut spec = vec![(10.0, 0.5, 10.0)];
        spec.extend(std::iter::repeat_n((2.0, 0.5, 0.01), 6));
        let lp = parts(&spec);
        let (alone, probes) = branch_root(&mut Reliability::default(), &lp, f64::INFINITY);
        assert_eq!(probes, 2 * (1 + u64::from(LOOKAHEAD)));
        let (helped, own) = branch_helped(&mut Reliability::default(), &lp, &eager(&lp));
        assert_eq!(helped, alone);
        assert_eq!(own, 0, "every child was solved by another racer");

        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 2.0)], f64::NEG_INFINITY, 1.2);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer];
        let (alone, _) = branch_root(&mut Reliability::default(), &lp, f64::INFINITY);
        let (helped, own) = branch_helped(&mut Reliability::default(), &lp, &eager(&lp));
        assert_eq!(helped, alone);
        assert!(
            matches!(
                helped,
                Branching::OneSide {
                    keep: BranchDir::Down,
                    ..
                }
            ),
            "{helped:?}"
        );
        assert_eq!(own, 0);
    }

    #[test]
    fn the_evaluation_stops_after_the_lookahead() {
        // Seven candidates, all at ½ and tied on their cold scores, so they are evaluated in
        // column order. The first moves the bound by 50 each way, the rest by 0.01: after it,
        // LOOKAHEAD evaluations find no new best and the rest are never probed.
        let mut spec = vec![(10.0, 0.5, 10.0)];
        spec.extend(std::iter::repeat_n((2.0, 0.5, 0.01), 6));
        let lp = parts(&spec);
        let (b, probes) = branch_root(&mut Reliability::default(), &lp, f64::INFINITY);
        assert!(matches!(b, Branching::On { col: 0, .. }), "{b:?}");
        assert_eq!(probes, 2 * (1 + u64::from(LOOKAHEAD)));
    }

    #[test]
    fn a_fleet_table_is_one_table_for_every_fork() {
        // A fork's observation reaches the rule it was forked from on a fleet table, and only
        // there: a racer table's fork learns apart.
        let mut fleet = Pseudocost::fleet();
        fleet.ensure(4);
        let mut fork = fleet.fork().expect("forkable");
        fork.observe(1, BranchDir::Down, 0.5, 2.0);
        assert_eq!(fleet.observations(), 1);
        assert_eq!(fleet.gains(1, 0.5).0, 2.0, "4 per unit down, at ½");

        let mut racer = Pseudocost::default();
        racer.ensure(4);
        let mut fork = racer.fork().expect("forkable");
        fork.observe(1, BranchDir::Down, 0.5, 2.0);
        assert_eq!(racer.observations(), 0);
        assert_eq!(racer.gains(1, 0.5).0, 0.5, "cold: 1 per unit at ½");
    }

    #[test]
    fn one_writer_fills_both_tables_bit_for_bit() {
        let mut racer = Pseudocost::default();
        let mut fleet = Pseudocost::fleet();
        racer.ensure(3);
        fleet.ensure(3);
        for (k, (col, up, frac, gain)) in [
            (0, false, 0.3, 1.7),
            (2, true, 0.9, 0.1),
            (0, true, 0.7, 3.3),
            (1, false, 0.5, 0.0),
            (0, false, 0.25, 0.9),
        ]
        .into_iter()
        .enumerate()
        {
            let dir = if up { BranchDir::Up } else { BranchDir::Down };
            racer.observe(col, dir, frac, gain);
            fleet.observe(col, dir, frac, gain);
            for j in 0..3 {
                let (a, b) = (racer.gains(j, 0.4), fleet.gains(j, 0.4));
                assert_eq!(
                    (a.0.to_bits(), a.1.to_bits()),
                    (b.0.to_bits(), b.1.to_bits()),
                    "column {j} after observation {k}"
                );
                assert_eq!(racer.reliability(j), fleet.reliability(j));
            }
        }
        assert_eq!(racer.observations(), fleet.observations());
    }

    #[test]
    fn a_column_one_racer_made_reliable_is_not_strong_branched_by_another() {
        // Another racer's rule observes columns 0 and 3 ETA_REL times a side. On a fleet table
        // this racer then finds both reliable and probes nothing; on racer tables it still
        // strong-branches both.
        let lp = parts(&[(2.0, 0.5, 0.01), (10.0, 0.3, 10.0)]);
        let n = lp.num_cols();
        let teach = |fork: &mut Box<dyn Brancher + Send>| {
            for col in [0, 3] {
                for _ in 0..ETA_REL {
                    fork.observe(col, BranchDir::Down, 0.5, 1.0);
                    fork.observe(col, BranchDir::Up, 0.5, 1.0);
                }
            }
        };
        let mut fleet = Reliability::fleet();
        fleet.pc.ensure(n);
        teach(&mut fleet.fork().expect("forkable"));
        let (_, probes) = branch_root(&mut fleet, &lp, f64::INFINITY);
        assert_eq!(
            probes, 0,
            "the fleet's observations made both columns reliable"
        );

        let mut racer = Reliability::default();
        racer.pc.ensure(n);
        teach(&mut racer.fork().expect("forkable"));
        let (_, probes) = branch_root(&mut racer, &lp, f64::INFINITY);
        assert_eq!(probes, 4, "a racer table learns only from its own racer");
    }
}
