//! **Parallel tempering**: a primal heuristic for pure-binary models that samples points by
//! Metropolis–Hastings at several constraint penalties at once, with no LP (Sim, Choi & Park
//! 2026, *Solving integer linear programming with parallel tempering*, the penalty-tempering
//! variant with simulated annealing).
//!
//! Each chain samples from `exp(−E(x)/τ)` with the energy `E(x) = c·x + λ·P(x)`: the objective
//! (in minimization direction) plus `λ` times the rows' total violation `P(x)`. The objective is
//! scaled by its largest coefficient and each row by its largest coefficient, so `τ` and `λ` are
//! free of the model's units. The chains share the temperature, which halves every
//! [`HALVING_ROUNDS`] rounds, and run at penalties spaced geometrically from `λ` down to `λ/2`.
//! Every [`SWAP_EVERY`] rounds adjacent chains offer to swap states, the even pairs and the odd
//! pairs in turn (non-reversible tempering): a low-penalty chain crosses infeasible regions, a
//! high-penalty chain keeps to feasible points, and the swaps carry states between them.
//!
//! **A move** flips [`PATH`] columns drawn without replacement from the locally balanced
//! proposal: a column's weight is `√exp(−ΔE/τ)`, `ΔE` the energy change of flipping it alone.
//! Every column's `ΔE` is kept exact as the chain moves, so the proposal is exact rather than a
//! gradient's estimate; the move is accepted with the paper's Metropolis–Hastings ratio, with
//! the joint flip's energy change measured exactly in place of the sum of the single flips'.
//! A rejected move is flipped back.
//!
//! **The weights live in a sum tree**, one per chain: a draw descends it in `O(log n)`, and a
//! flip re-weighs only the columns that share a row with the flipped one, each in `O(log n)`, so
//! a move costs the flipped columns' neighbourhood rather than a pass over every column (the
//! paper evaluates every weight each move, in parallel on a GPU). The weights depend on the
//! chain's penalty and the temperature, so the tree is rebuilt whenever either changes: the
//! temperature is held for [`SWAP_EVERY`] rounds and decays between swap offers, where the
//! penalties change too, instead of every round.
//!
//! Every feasible state whose objective beats the best seen is handed to the caller, which
//! verifies it on the model as it verifies every candidate. The search stops after [`PASSES`]
//! passes over the nonzeros, or when the caller asks it to. Nothing is allocated per move.

use crate::lp::{Model, Sense};

use crate::mip::propagate::RowView;

/// Chains, one per penalty of the sequence. The paper's value.
pub const CHAINS: usize = 15;

/// Columns one move flips (MLBP-3). The paper's value.
pub const PATH: usize = 3;

/// Rounds between swap offers. The paper's value.
pub const SWAP_EVERY: u64 = 200;

/// Rounds over which the temperature halves (`γ^100000 = 0.5`). The paper's value.
pub const HALVING_ROUNDS: f64 = 100_000.0;

/// The starting temperature, in units of the largest objective coefficient. Fitted on generated
/// scheduling and siting models over {0.1, 0.2, 0.5}; the paper tunes it per class (0.2 on its
/// vertex-cover and independent-set models).
pub const TEMPERATURE: f64 = 0.1;

/// The highest penalty, in units of the largest objective coefficient per unit of scaled row
/// violation; the penalties run down to half of it. Fitted with [`TEMPERATURE`] over {1, 2, 5}; the
/// paper tunes it per class (its independent-set penalties are `(1, 2)`).
pub const PENALTY: f64 = 1.0;

/// The work budget, in passes over the model's nonzeros. Provisional, not fitted: the worker's
/// queued points wait while it runs, so it is kept to a fraction of feasibility jump's.
pub const PASSES: f64 = 256.0;

/// The least work a search may spend, in row-nonzero visits.
pub const WORK_FLOOR: u64 = 1_000_000;

/// The sampling seed, so a model gives the same search every run.
pub const SEED: u64 = 0x7e3a_9c1d_5b2f_4e81;

/// The search's knobs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemperingParams {
    /// The starting temperature ([`TEMPERATURE`]).
    pub temperature: f64,
    /// The highest penalty ([`PENALTY`]).
    pub penalty: f64,
    /// The work budget in passes over the nonzeros ([`PASSES`]).
    pub passes: f64,
}

impl Default for TemperingParams {
    fn default() -> Self {
        TemperingParams {
            temperature: TEMPERATURE,
            penalty: PENALTY,
            passes: PASSES,
        }
    }
}

/// What a search did.
#[derive(Debug, Default, Clone, Copy)]
pub struct TemperingOutcome {
    /// Rounds run (one move offered per chain each).
    pub rounds: u64,
    /// Moves accepted, over every chain.
    pub accepted: u64,
    /// Feasible points handed to the caller.
    pub points: u64,
}

/// Whether the search applies to `lp`: every column a binary (integer in `[0, 1]`), and at least
/// one row.
#[must_use]
pub fn applies(lp: &Model) -> bool {
    lp.num_rows() > 0
        && (0..lp.num_cols())
            .all(|j| lp.is_integer(j) && lp.col_lower[j] >= 0.0 && lp.col_upper[j] <= 1.0)
}

/// The model in the search's units: the scaled objective, and each row's sides and scale.
struct Scaled {
    /// The objective in minimization direction over its largest coefficient.
    cost: Vec<f64>,
    /// Row sides, `−∞`/`+∞` where absent.
    lower: Vec<f64>,
    upper: Vec<f64>,
    /// `1 / max |a_rk|` over the row.
    scale: Vec<f64>,
    /// Absolute slack under which a side counts as met: `feas_tol · max(1, |side|)`.
    tol_lower: Vec<f64>,
    tol_upper: Vec<f64>,
}

impl Scaled {
    fn new(lp: &Model, rows: &RowView, feas_tol: f64) -> Self {
        let dir = match lp.sense {
            Sense::Minimize => 1.0,
            Sense::Maximize => -1.0,
        };
        let cmax = lp.obj.iter().fold(0.0f64, |m, c| m.max(c.abs()));
        let cdiv = if cmax > 0.0 { cmax } else { 1.0 };
        let m = lp.num_rows();
        let scale = (0..m)
            .map(|r| {
                let (_, vals) = rows.row(r);
                let amax = vals.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                if amax > 0.0 { 1.0 / amax } else { 1.0 }
            })
            .collect();
        let tol = |b: f64| feas_tol * b.abs().max(1.0);
        Scaled {
            cost: lp.obj.iter().map(|c| dir * c / cdiv).collect(),
            lower: lp.row_lower.clone(),
            upper: lp.row_upper.clone(),
            scale,
            tol_lower: lp.row_lower.iter().map(|&b| tol(b)).collect(),
            tol_upper: lp.row_upper.iter().map(|&b| tol(b)).collect(),
        }
    }

    /// Row `r`'s scaled violation at activity `a`.
    #[inline]
    fn violation(&self, r: usize, a: f64) -> f64 {
        let over = (a - self.upper[r]).max(0.0);
        let under = (self.lower[r] - a).max(0.0);
        self.scale[r] * (over + under)
    }

    /// Whether row `r` holds at activity `a`, within its tolerance.
    #[inline]
    fn holds(&self, r: usize, a: f64) -> bool {
        a <= self.upper[r] + self.tol_upper[r] && a >= self.lower[r] - self.tol_lower[r]
    }
}

/// Exponents above this are re-shifted before they reach `exp`, which overflows past 709.
const SHIFT_LIMIT: f64 = 500.0;

/// A complete binary tree of nonnegative weights, each node the sum of its two children: the
/// leaves at `size..size + n`, the total at 1.
struct SumTree {
    size: usize,
    node: Vec<f64>,
}

impl SumTree {
    fn new(n: usize) -> Self {
        let size = n.max(1).next_power_of_two();
        SumTree {
            size,
            node: vec![0.0; 2 * size],
        }
    }

    #[inline]
    fn total(&self) -> f64 {
        self.node[1]
    }

    /// Set leaf `j` and re-sum its ancestors.
    #[inline]
    fn set(&mut self, j: usize, w: f64) {
        let mut i = self.size + j;
        self.node[i] = w;
        i /= 2;
        while i >= 1 {
            self.node[i] = self.node[2 * i] + self.node[2 * i + 1];
            i /= 2;
        }
    }

    /// Re-sum every inner node from the leaves.
    fn resum(&mut self) {
        for i in (1..self.size).rev() {
            self.node[i] = self.node[2 * i] + self.node[2 * i + 1];
        }
    }

    /// The leaf where the running sum of the weights passes `u`, for `u` in `[0, total)`. A
    /// branch with no weight is never taken, so rounding cannot land on a zero leaf.
    #[inline]
    fn find(&self, mut u: f64) -> usize {
        let mut i = 1;
        while i < self.size {
            let left = self.node[2 * i];
            if u < left || self.node[2 * i + 1] <= 0.0 {
                i *= 2;
            } else {
                u -= left;
                i = 2 * i + 1;
            }
        }
        i - self.size
    }
}

/// One chain's state: the point, its row activities, every column's row part of the flip energy
/// change (unscaled by the penalty), the total violation, the violated rows and the objective;
/// and the proposal's weights at the chain's penalty and temperature, as `exp(logw − shift)`.
struct Chain {
    x: Vec<bool>,
    act: Vec<f64>,
    row_delta: Vec<f64>,
    violation: f64,
    violated: usize,
    cost: f64,
    weights: SumTree,
    lambda: f64,
    tau: f64,
    shift: f64,
    /// `mark[k] == stamp` once column `k` was re-weighed after the current flip.
    mark: Vec<u32>,
    stamp: u32,
}

impl Chain {
    fn new(lp: &Model, rows: &RowView, s: &Scaled, x: Vec<bool>, work: &mut u64) -> Self {
        let (n, m) = (lp.num_cols(), lp.num_rows());
        let mut act = vec![0.0; m];
        for j in (0..n).filter(|&j| x[j]) {
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                act[lp.row_idx[k]] += lp.val[k];
            }
        }
        let mut c = Chain {
            row_delta: vec![0.0; n],
            violation: (0..m).map(|r| s.violation(r, act[r])).sum(),
            violated: (0..m).filter(|&r| !s.holds(r, act[r])).count(),
            cost: (0..n).filter(|&j| x[j]).map(|j| s.cost[j]).sum(),
            x,
            act,
            weights: SumTree::new(n),
            lambda: 0.0,
            tau: 1.0,
            shift: 0.0,
            mark: vec![0; n],
            stamp: 0,
        };
        for r in 0..m {
            c.row_terms(rows, s, r, 1.0, work);
        }
        c
    }

    /// Add `sign` times row `r`'s share of every member's flip energy change.
    #[inline]
    fn row_terms(&mut self, rows: &RowView, s: &Scaled, r: usize, sign: f64, work: &mut u64) {
        let (cols, vals) = rows.row(r);
        let a = self.act[r];
        let here = s.violation(r, a);
        for (&k, &v) in cols.iter().zip(vals) {
            let k = k as usize;
            let step = if self.x[k] { -v } else { v };
            self.row_delta[k] += sign * (s.violation(r, a + step) - here);
        }
        *work += cols.len() as u64;
    }

    /// Flip column `j`, keeping every column's flip energy change and proposal weight exact.
    fn flip(&mut self, lp: &Model, rows: &RowView, s: &Scaled, j: usize, work: &mut u64) {
        let (lo, hi) = (lp.col_ptr[j], lp.col_ptr[j + 1]);
        for k in lo..hi {
            self.row_terms(rows, s, lp.row_idx[k], -1.0, work);
        }
        let step = if self.x[j] { -1.0 } else { 1.0 };
        self.x[j] = !self.x[j];
        self.cost += step * s.cost[j];
        for k in lo..hi {
            let r = lp.row_idx[k];
            let (old, new) = (self.act[r], self.act[r] + step * lp.val[k]);
            self.violation += s.violation(r, new) - s.violation(r, old);
            match (s.holds(r, old), s.holds(r, new)) {
                (true, false) => self.violated += 1,
                (false, true) => self.violated -= 1,
                _ => {}
            }
            self.act[r] = new;
        }
        for k in lo..hi {
            self.row_terms(rows, s, lp.row_idx[k], 1.0, work);
        }
        self.reweigh(lp, rows, s, j, work);
    }

    /// Re-weigh column `j` and every column sharing a row with it, once each.
    fn reweigh(&mut self, lp: &Model, rows: &RowView, s: &Scaled, j: usize, work: &mut u64) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        let stamp = self.stamp;
        self.set_weight(s, j);
        self.mark[j] = stamp;
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let (cols, _) = rows.row(lp.row_idx[k]);
            for &c in cols {
                let c = c as usize;
                if self.mark[c] != stamp {
                    self.mark[c] = stamp;
                    self.set_weight(s, c);
                }
            }
            *work += cols.len() as u64;
        }
    }

    /// Column `j`'s proposal log-weight `−ΔE / (2τ)` at the chain's penalty and temperature.
    #[inline]
    fn log_weight(&self, s: &Scaled, j: usize) -> f64 {
        -self.delta(s, j, self.lambda) / (2.0 * self.tau)
    }

    /// Store column `j`'s weight, re-shifting the whole tree if its exponent would overflow.
    #[inline]
    fn set_weight(&mut self, s: &Scaled, j: usize) {
        let e = self.log_weight(s, j) - self.shift;
        if e > SHIFT_LIMIT {
            self.rebuild(s);
        } else {
            self.weights.set(j, e.exp());
        }
    }

    /// Recompute every weight at penalty `lambda` and temperature `tau`, shifted by the largest
    /// log-weight.
    fn retune(&mut self, s: &Scaled, lambda: f64, tau: f64) {
        self.lambda = lambda;
        self.tau = tau;
        self.rebuild(s);
    }

    fn rebuild(&mut self, s: &Scaled) {
        let n = self.x.len();
        self.shift = (0..n)
            .map(|j| self.log_weight(s, j))
            .fold(f64::NEG_INFINITY, f64::max);
        if !self.shift.is_finite() {
            self.shift = 0.0;
        }
        for j in 0..n {
            let w = (self.log_weight(s, j) - self.shift).exp();
            self.weights.node[self.weights.size + j] = w;
        }
        self.weights.resum();
    }

    /// The log of the weights' sum, rebuilding the tree first if it underflowed to zero.
    fn log_total(&mut self, s: &Scaled) -> f64 {
        let total = self.weights.total();
        if total <= 0.0 || total.is_nan() {
            self.rebuild(s);
        }
        self.shift + self.weights.total().ln()
    }

    /// Column `j`'s flip energy change at penalty `lambda`.
    #[inline]
    fn delta(&self, s: &Scaled, j: usize, lambda: f64) -> f64 {
        let obj = if self.x[j] { -s.cost[j] } else { s.cost[j] };
        obj + lambda * self.row_delta[j]
    }

    fn energy(&self, lambda: f64) -> f64 {
        self.cost + lambda * self.violation
    }
}

/// xorshift64*, seeded once per search.
struct Rng(u64);

impl Rng {
    #[inline]
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A draw in `[0, 1)`.
    #[inline]
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Draw [`PATH`] distinct columns from `c`'s weights into `picked`: each draw zeroes the drawn
/// leaf, and the drawn leaves are restored after.
fn draw(c: &mut Chain, s: &Scaled, rng: &mut Rng, picked: &mut [usize; PATH]) -> usize {
    let n = c.x.len();
    let mut taken = 0usize;
    while taken < PATH.min(n) {
        let total = c.weights.total();
        if total <= 0.0 || total.is_nan() {
            break;
        }
        let j = c.weights.find(rng.unit() * total);
        c.weights.set(j, 0.0);
        picked[taken] = j;
        taken += 1;
    }
    for &j in &picked[..taken] {
        c.set_weight(s, j);
    }
    taken
}

/// Run the search on `lp` (which [`applies`]), handing every feasible point that beats the best
/// so far to `found`, and stopping when `stop` says so.
pub fn tempering(
    lp: &Model,
    rows: &RowView,
    feas_tol: f64,
    params: TemperingParams,
    seed: u64,
    found: &mut dyn FnMut(&[f64]),
    stop: &dyn Fn() -> bool,
) -> TemperingOutcome {
    let n = lp.num_cols();
    let s = Scaled::new(lp, rows, feas_tol);
    let nnz = rows.nnz() as f64;
    let budget = ((params.passes * nnz) as u64).max(WORK_FLOOR);
    let mut work = 0u64;
    let mut rng = Rng(seed | 1);
    let mut chains: Vec<Chain> = (0..CHAINS)
        .map(|_| {
            let x = (0..n).map(|_| rng.next() >> 63 == 1).collect();
            Chain::new(lp, rows, &s, x, &mut work)
        })
        .collect();
    // Slot `i` runs at `lambdas[i]` (highest first) on chain `slot[i]`.
    let lambdas: Vec<f64> = (0..CHAINS)
        .map(|i| params.penalty * 0.5f64.powf(i as f64 / (CHAINS - 1).max(1) as f64))
        .collect();
    let mut slot: Vec<usize> = (0..CHAINS).collect();
    let decay = 0.5f64.powf(1.0 / HALVING_ROUNDS);
    let mut tau = params.temperature;
    for (i, &lambda) in lambdas.iter().enumerate() {
        chains[slot[i]].retune(&s, lambda, tau);
        work += n as u64;
    }
    let mut out = TemperingOutcome::default();
    let mut best = f64::INFINITY;
    let mut point = vec![0.0; n];
    let mut logx = [0.0; PATH];
    let mut offer = |c: &Chain, best: &mut f64, out: &mut TemperingOutcome| {
        if c.violated == 0 && c.cost < *best - 1e-12 {
            *best = c.cost;
            for (p, &b) in point.iter_mut().zip(&c.x) {
                *p = if b { 1.0 } else { 0.0 };
            }
            out.points += 1;
            found(&point);
        }
    };
    for c in &chains {
        offer(c, &mut best, &mut out);
    }
    let mut picked = [0usize; PATH];
    let mut swaps = 0u64;
    while work < budget && !stop() {
        for &chain in &slot {
            let c = &mut chains[chain];
            let lambda = c.lambda;
            let lse_x = c.log_total(&s);
            let k = draw(c, &s, &mut rng, &mut picked);
            for (l, &j) in logx.iter_mut().zip(&picked[..k]) {
                *l = c.log_weight(&s, j);
            }
            let before = c.energy(lambda);
            for &j in &picked[..k] {
                c.flip(lp, rows, &s, j, &mut work);
            }
            let lse_y = c.log_total(&s);
            let mut log_r = (before - c.energy(lambda)) / c.tau;
            for (&l, &j) in logx.iter().zip(&picked[..k]) {
                log_r += (c.log_weight(&s, j) - lse_y) - (l - lse_x);
            }
            if log_r >= 0.0 || rng.unit() < log_r.exp() {
                out.accepted += 1;
                offer(c, &mut best, &mut out);
            } else {
                for &j in picked[..k].iter().rev() {
                    c.flip(lp, rows, &s, j, &mut work);
                }
            }
        }
        out.rounds += 1;
        if out.rounds % SWAP_EVERY == 0 {
            // Even pairs (0, 1), (2, 3), … then odd pairs (1, 2), (3, 4), …, in turn.
            let first = (swaps % 2) as usize;
            for i in (first..CHAINS - 1).step_by(2) {
                let (hi, lo) = (slot[i], slot[i + 1]);
                let gap = lambdas[i] - lambdas[i + 1];
                let log_a = gap * (chains[hi].violation - chains[lo].violation) / tau;
                if log_a >= 0.0 || rng.unit() < log_a.exp() {
                    slot.swap(i, i + 1);
                }
            }
            swaps += 1;
            // The temperature decays by the epoch's rounds, and each chain takes its slot's
            // penalty.
            tau *= decay.powf(SWAP_EVERY as f64);
            for (i, &lambda) in lambdas.iter().enumerate() {
                chains[slot[i]].retune(&s, lambda, tau);
                work += n as u64;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// max x + y + z subject to x + y ≤ 1 and y + z ≤ 1, binaries: the optimum 2 at (1, 0, 1).
    fn path() -> Model {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        let z = b.add_var("z", 1.0, 0.0, 1.0);
        b.add_constraint("xy", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint("yz", &[(y, 1.0), (z, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        lp
    }

    #[test]
    fn a_flip_keeps_every_flip_energy_change_exact() {
        // After flips, each column's kept row part equals a fresh chain's.
        let lp = path();
        let rows = RowView::new(&lp);
        let s = Scaled::new(&lp, &rows, 1e-6);
        let mut work = 0;
        let mut c = Chain::new(&lp, &rows, &s, vec![false, false, false], &mut work);
        for j in [1, 0, 2, 1] {
            c.flip(&lp, &rows, &s, j, &mut work);
        }
        let fresh = Chain::new(&lp, &rows, &s, c.x.clone(), &mut work);
        for j in 0..3 {
            assert!((c.row_delta[j] - fresh.row_delta[j]).abs() < 1e-12, "{j}");
        }
        assert!((c.violation - fresh.violation).abs() < 1e-12);
        assert_eq!(c.violated, fresh.violated);
        assert!((c.cost - fresh.cost).abs() < 1e-12);
    }

    #[test]
    fn the_sum_tree_finds_the_leaf_a_running_sum_passes_and_skips_empty_ones() {
        let mut t = SumTree::new(3);
        for (j, w) in [1.0, 0.0, 3.0].into_iter().enumerate() {
            t.set(j, w);
        }
        assert_eq!(t.total(), 4.0);
        assert_eq!(t.find(0.5), 0);
        assert_eq!(t.find(1.0), 2);
        assert_eq!(t.find(3.99), 2);
        // A draw at the total (rounding past the last weight) still lands on a weighted leaf.
        assert_eq!(t.find(4.0), 2);
        t.set(2, 0.0);
        assert_eq!(t.find(0.9), 0);
    }

    #[test]
    fn a_flip_keeps_every_proposal_weight_exact() {
        // After flips, each leaf is the weight a fresh evaluation gives, and the root their sum.
        let lp = path();
        let rows = RowView::new(&lp);
        let s = Scaled::new(&lp, &rows, 1e-6);
        let mut work = 0;
        let mut c = Chain::new(&lp, &rows, &s, vec![false, true, false], &mut work);
        c.retune(&s, 1.5, 0.3);
        for j in [0, 2, 1, 0] {
            c.flip(&lp, &rows, &s, j, &mut work);
        }
        let mut sum = 0.0;
        for j in 0..3 {
            let w = (c.log_weight(&s, j) - c.shift).exp();
            let leaf = c.weights.node[c.weights.size + j];
            assert!((leaf - w).abs() <= 1e-12 * w.max(1.0), "{j}: {leaf} vs {w}");
            sum += w;
        }
        assert!((c.weights.total() - sum).abs() <= 1e-12 * sum);
    }

    #[test]
    fn the_search_finds_the_optimum_of_a_small_model() {
        let lp = path();
        assert!(applies(&lp));
        let rows = RowView::new(&lp);
        let mut best: Option<Vec<f64>> = None;
        let out = tempering(
            &lp,
            &rows,
            1e-6,
            TemperingParams::default(),
            SEED,
            &mut |x| best = Some(x.to_vec()),
            &|| false,
        );
        assert!(out.points >= 1);
        assert_eq!(best.unwrap(), vec![1.0, 0.0, 1.0]);
    }

    #[test]
    fn a_model_with_a_general_integer_or_no_rows_is_left_alone() {
        let mut lp = path();
        lp.col_upper[0] = 3.0;
        lp.col_type[0] = VarType::Integer;
        assert!(!applies(&lp));
        let mut b = ModelBuilder::new();
        b.add_var("x", 1.0, 0.0, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary];
        assert!(!applies(&lp));
    }
}
