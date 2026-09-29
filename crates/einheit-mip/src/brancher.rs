//! Branching-variable selection — a pluggable seam (ADR 0002 (Pluggable strategies), static
//! dispatch on the node hot path).
//!
//! Three rules on one seam (Branching rules — which fractional variable to branch on in branch-and-bound; this single choice can change the search tree size by orders of magnitude.):
//! [`MostFractional`], the stateless baseline; [`Pseudocost`], which learns each column's bound
//! gain from the branchings already made; and [`Reliability`], which strong-branches the
//! candidates whose pseudocosts are still unreliable (Achterberg, Koch & Martin, "Branching rules
//! revisited", Operations Research Letters 33 (2005) 42–54). A rule that needs only the node's LP
//! point implements [`Brancher::select`]; one that solves child LPs to decide implements
//! [`Brancher::branch`], which sees the whole node ([`NodeView`]).

use einheit_lp::{EdgeWeightMode, Lp, LpReopt, Options, Solution, Status, StopReason, WarmStart};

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
    fn select(&mut self, lp: &Lp, x: &[f64], int_tol: f64) -> Option<(usize, f64)>;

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
}

/// A fractional node as the brancher sees it when it must choose.
pub struct NodeView<'a> {
    /// The relaxation the node solved: the model, plus any cut rows appended to it.
    pub lp: &'a Lp,
    /// The node's absolute bound changes `(col, lo, hi)`, root first; a later entry for the same
    /// column wins.
    pub bounds: &'a [(usize, f64, f64)],
    /// The node LP's optimal solution: its point, basis statement and objective.
    pub sol: &'a Solution,
    /// `+1.0` for a minimization, `-1.0` for a maximization: a child's LP bound `v` compares with
    /// [`cutoff_key`](Self::cutoff_key) as `dir · v`.
    pub dir: f64,
    /// The prune threshold, in minimization key space: a child whose LP bound reaches it holds no
    /// point better than the incumbent. `+inf` without an incumbent.
    pub cutoff_key: f64,
    /// A value within this distance of an integer counts as integral.
    pub int_tol: f64,
    /// The options the node LP was solved with, its time limit included.
    pub opts: &'a Options,
    /// Mean simplex iterations per LP the racer has solved so far (root and nodes).
    pub mean_lp_iters: f64,
    /// A persistent warm-start handle for the child LPs a brancher solves: the racer's own, used
    /// for nothing else, and new for each search, so it only ever holds this search's relaxation.
    pub handle: &'a mut LpReopt,
    /// Child LPs the brancher solved to decide, counted by the brancher.
    pub probes: u64,
    /// Simplex iterations those child LPs took, counted by the brancher.
    pub probe_iters: u64,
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
}

/// Forwarding impl so a caller can lend its brancher to the solve and inspect the learned state
/// afterwards (`solve_mip_with(lp, opts, &mut pc)`).
impl<B: Brancher> Brancher for &mut B {
    fn select(&mut self, lp: &Lp, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        (**self).select(lp, x, int_tol)
    }

    fn observe(&mut self, col: usize, dir: BranchDir, frac_dist: f64, degradation: f64) {
        (**self).observe(col, dir, frac_dist, degradation);
    }

    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        (**self).fork()
    }

    fn branch(&mut self, node: &mut NodeView<'_>) -> Branching {
        (**self).branch(node)
    }
}

/// Most-fractional (a.k.a. most-infeasible) branching: the column whose fractional part is
/// closest to ½. Deterministic tie-break: lowest column index.
#[derive(Debug, Default, Clone, Copy)]
pub struct MostFractional;

impl Brancher for MostFractional {
    fn select(&mut self, lp: &Lp, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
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
}

/// Pseudocost branching (Branching rules — which fractional variable to branch on in branch-and-bound; this single choice can change the search tree size by orders of magnitude.) — Achterberg's workhorse rule, v1 shape:
/// pure history, **average-pseudocost init** for unobserved columns, no strong-branching warmup
/// (reliability branching is the measured follow-up). Per column and side we keep the running
/// mean of the **per-unit** LP-bound degradation realized by past branches; a candidate's score
/// is the product rule `max(ψ⁻·f⁻, ε) · max(ψ⁺·f⁺, ε)` and the best score wins (deterministic
/// tie-break: lowest column index). Before any observation exists the score degrades to
/// `f⁻ · f⁺` — most-fractional-like, the right cold-start.
#[derive(Debug, Default, Clone)]
pub struct Pseudocost {
    down_sum: Vec<f64>,
    down_n: Vec<u32>,
    up_sum: Vec<f64>,
    up_n: Vec<u32>,
    /// Global per-unit sums/counts — the average-pseudocost init for unobserved columns.
    glob: [(f64, u64); 2],
    observations: u64,
}

/// Score floor: keeps the product rule positive when one side has (or predicts) zero
/// degradation, so a one-sided column still ranks by its other side.
const PC_EPS: f64 = 1e-6;

impl Pseudocost {
    /// Total observations absorbed — the lever's non-vacuity observable.
    #[must_use]
    pub fn observations(&self) -> u64 {
        self.observations
    }

    fn ensure(&mut self, n: usize) {
        if self.down_sum.len() < n {
            self.down_sum.resize(n, 0.0);
            self.down_n.resize(n, 0);
            self.up_sum.resize(n, 0.0);
            self.up_n.resize(n, 0);
        }
    }

    /// The per-unit pseudocost of one side: the column's own mean, else the global mean, else
    /// 1.0 (cold start — score reduces to fractionality).
    fn psi(&self, sum: f64, n: u32, side: usize) -> f64 {
        if n > 0 {
            sum / f64::from(n)
        } else if self.glob[side].1 > 0 {
            self.glob[side].0 / self.glob[side].1 as f64
        } else {
            1.0
        }
    }

    /// The predicted bound gains of branching column `j` down and up at fractional part `f_dn`.
    fn gains(&self, j: usize, f_dn: f64) -> (f64, f64) {
        (
            self.psi(self.down_sum[j], self.down_n[j], 0) * f_dn,
            self.psi(self.up_sum[j], self.up_n[j], 1) * (1.0 - f_dn),
        )
    }

    /// Observations on column `j`'s less-observed side.
    fn reliability(&self, j: usize) -> u32 {
        self.down_n[j].min(self.up_n[j])
    }
}

/// The product rule over a column's down and up gains, each floored at [`PC_EPS`].
fn score(down: f64, up: f64) -> f64 {
    down.max(PC_EPS) * up.max(PC_EPS)
}

impl Brancher for Pseudocost {
    fn select(&mut self, lp: &Lp, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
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
        self.ensure(col + 1);
        // Per-unit credit; a degenerate (zero) degradation is a legitimate lesson, not noise.
        let unit = degradation / frac_dist.max(1e-9);
        let side = usize::from(dir == BranchDir::Up);
        match dir {
            BranchDir::Down => {
                self.down_sum[col] += unit;
                self.down_n[col] += 1;
            }
            BranchDir::Up => {
                self.up_sum[col] += unit;
                self.up_n[col] += 1;
            }
        }
        self.glob[side].0 += unit;
        self.glob[side].1 += 1;
        self.observations += 1;
    }

    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        Some(Box::new(self.clone()))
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
#[derive(Default)]
pub struct Reliability {
    pc: Pseudocost,
    /// The node's bound changes plus one child's, reused across probes.
    changes: Vec<(usize, f64, f64)>,
    /// The candidates of the current node, reused across nodes.
    cands: Vec<Cand>,
    /// Child LPs solved, across the search.
    probes: u64,
}

/// Observations on each side before a column's pseudocosts count as reliable: `η_rel` of the
/// paper, which finds 8 the best setting (its §3.3 (iv)).
pub const ETA_REL: u32 = 8;

/// Consecutive evaluations without a new best candidate after which the evaluation stops: the
/// paper's lookahead `λ`, set to 4 (its §3.3 (iii) and (iv)).
pub const LOOKAHEAD: u32 = 4;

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

impl Reliability {
    /// The pseudocosts learned so far.
    #[must_use]
    pub fn pseudocost(&self) -> &Pseudocost {
        &self.pc
    }

    /// Child LPs solved to decide branchings, across the search.
    #[must_use]
    pub fn probes(&self) -> u64 {
        self.probes
    }

    /// Solve the child of `node` with column `col` restricted to `[lo, hi]` for at most `iters`
    /// dual simplex iterations, from the node's basis.
    fn probe(
        &mut self,
        node: &mut NodeView<'_>,
        opts: &Options,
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
        let warm = WarmStart {
            basis: &node.sol.var_status,
            bound_changes: &self.changes,
        };
        let child = node.handle.reoptimize(node.lp, &warm, opts);
        self.probes += 1;
        node.probes += 1;
        node.probe_iters += child.iters;
        let node_key = node.dir * node.sol.objective;
        let key = node.dir * child.objective;
        match child.status {
            Status::Infeasible => Probe::Empty,
            Status::Optimal if key >= node.cutoff_key => Probe::Empty,
            Status::Optimal => Probe::Gain((key - node_key).max(0.0)),
            Status::IterationLimit => match child.stop_reason {
                StopReason::TimeLimit => Probe::Timeout,
                StopReason::IterationCap if key.is_finite() => {
                    Probe::Gain((key - node_key).max(0.0))
                }
                _ => {
                    // A numerical failure: the next probe starts from a fresh handle.
                    node.handle.clear();
                    Probe::Unknown
                }
            },
            Status::Unbounded => Probe::Unknown,
        }
    }
}

impl Brancher for Reliability {
    fn select(&mut self, lp: &Lp, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        self.pc.select(lp, x, int_tol)
    }

    fn observe(&mut self, col: usize, dir: BranchDir, frac_dist: f64, degradation: f64) {
        self.pc.observe(col, dir, frac_dist, degradation);
    }

    /// Another racer's brancher starts from these pseudocosts.
    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        Some(Box::new(Reliability {
            pc: self.pc.clone(),
            ..Reliability::default()
        }))
    }

    fn branch(&mut self, node: &mut NodeView<'_>) -> Branching {
        let lp = node.lp;
        self.pc.ensure(lp.num_cols());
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
            self.cands.push(Cand {
                col: j,
                val: v,
                score: score(dn, up),
                settled: self.pc.reliability(j) >= ETA_REL,
            });
        }
        if self.cands.is_empty() {
            return Branching::Integral;
        }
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
        let opts = Options {
            edge_weight: EdgeWeightMode::DualDevex,
            max_iters: ((2.0 * node.mean_lp_iters).ceil() as u64).max(1),
            ..node.opts.clone()
        };
        // The best candidate whose score is final: at first the best reliable one, which the sort
        // puts first among them. LOOKAHEAD consecutive evaluations that do not beat it end the
        // evaluation.
        let mut best = self.cands.iter().position(|c| c.settled);
        let mut tries = 0;
        for i in 0..self.cands.len() {
            if self.cands[i].settled {
                continue;
            }
            let Cand { col, val, .. } = self.cands[i];
            let (lo, hi) = node.col_bounds(col);
            let (fl, ce) = (val.floor(), val.ceil());
            let down = self.probe(node, &opts, col, lo, fl);
            if down == Probe::Timeout {
                break;
            }
            let up = self.probe(node, &opts, col, ce, hi);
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
            let c = &mut self.cands[i];
            c.score = score(side(down, pc_dn), side(up, pc_up));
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
    use einheit_lp::{Driver, LpBuilder, PresolveMode, VarRef, VarType};

    fn three_int_lp() -> Lp {
        let mut b = LpBuilder::new();
        for name in ["a", "b", "c"] {
            b.add_var(name, 1.0, 0.0, 10.0);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 3];
        lp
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
    fn part(b: &mut LpBuilder, i: usize, scale: f64, target: f64, cost: f64) -> VarRef {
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
    fn parts(spec: &[(f64, f64, f64)]) -> Lp {
        let mut b = LpBuilder::new();
        for (i, &(scale, target, cost)) in spec.iter().enumerate() {
            part(&mut b, i, scale, target, cost);
        }
        let mut lp = b.build().unwrap();
        for i in 0..spec.len() {
            lp.col_type[3 * i] = VarType::Integer;
        }
        lp
    }

    fn lp_opts() -> Options {
        Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..Options::default()
        }
    }

    /// Branch the root of `lp` with `rule` and a cutoff of `cutoff_key`; returns the decision and
    /// the child LPs solved.
    fn branch_root(rule: &mut dyn Brancher, lp: &Lp, cutoff_key: f64) -> (Branching, u64) {
        let opts = lp_opts();
        let sol = einheit_lp::solve(lp, &opts);
        assert_eq!(sol.status, Status::Optimal);
        let mut handle = LpReopt::new();
        let mut node = NodeView {
            lp,
            bounds: &[],
            sol: &sol,
            dir: 1.0,
            cutoff_key,
            int_tol: 1e-6,
            opts: &opts,
            mean_lp_iters: 50.0,
            handle: &mut handle,
            probes: 0,
            probe_iters: 0,
        };
        let b = rule.branch(&mut node);
        (b, node.probes)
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

    #[test]
    fn an_infeasible_child_keeps_only_the_other_side() {
        // x ≤ 0.6 by a row: the up child (x ≥ 1) is infeasible.
        let mut b = LpBuilder::new();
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
}
