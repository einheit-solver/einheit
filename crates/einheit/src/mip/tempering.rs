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
//! Every feasible state whose objective beats the best seen is handed to the caller, which
//! verifies it on the model as it verifies every candidate. The search stops after [`PASSES`]
//! passes over the nonzeros, or when the caller asks it to. Nothing is allocated per move.

use crate::lp::{Lp, Sense};

use crate::mip::propagate::RowView;

/// Chains, one per penalty of the sequence. The paper's value.
pub const CHAINS: usize = 15;

/// Columns one move flips (MLBP-3). The paper's value.
pub const PATH: usize = 3;

/// Rounds between swap offers. The paper's value.
pub const SWAP_EVERY: u64 = 200;

/// Rounds over which the temperature halves (`γ^100000 = 0.5`). The paper's value.
pub const HALVING_ROUNDS: f64 = 100_000.0;

/// The starting temperature, in units of the largest objective coefficient. Provisional, not
/// fitted: the paper tunes it per class (0.2 on its vertex-cover and independent-set models).
pub const TEMPERATURE: f64 = 0.2;

/// The highest penalty, in units of the largest objective coefficient per unit of scaled row
/// violation; the penalties run down to half of it. Provisional, not fitted: the paper tunes it per
/// class (its independent-set penalties are `(1, 2)`).
pub const PENALTY: f64 = 2.0;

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
pub fn applies(lp: &Lp) -> bool {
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
    fn new(lp: &Lp, rows: &RowView, feas_tol: f64) -> Self {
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

/// One chain's state: the point, its row activities, every column's row part of the flip energy
/// change (unscaled by the penalty), the total violation, the violated rows and the objective.
struct Chain {
    x: Vec<bool>,
    act: Vec<f64>,
    row_delta: Vec<f64>,
    violation: f64,
    violated: usize,
    cost: f64,
}

impl Chain {
    fn new(lp: &Lp, rows: &RowView, s: &Scaled, x: Vec<bool>, work: &mut u64) -> Self {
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

    /// Flip column `j`, keeping every column's flip energy change exact.
    fn flip(&mut self, lp: &Lp, rows: &RowView, s: &Scaled, j: usize, work: &mut u64) {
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

/// The locally balanced proposal's log-weights `−ΔE / (2τ)` into `logw`, and the log of their
/// sum.
fn log_weights(c: &Chain, s: &Scaled, lambda: f64, tau: f64, logw: &mut [f64]) -> f64 {
    let mut top = f64::NEG_INFINITY;
    for (j, w) in logw.iter_mut().enumerate() {
        *w = -c.delta(s, j, lambda) / (2.0 * tau);
        top = top.max(*w);
    }
    let sum: f64 = logw.iter().map(|w| (w - top).exp()).sum();
    top + sum.ln()
}

/// Draw [`PATH`] distinct columns by their weights in `logw` (normalizer `lse`) into `picked`.
fn draw(logw: &[f64], lse: f64, rng: &mut Rng, picked: &mut [usize; PATH]) -> usize {
    let n = logw.len();
    let mut taken = 0usize;
    let mut mass = 1.0;
    while taken < PATH.min(n) {
        let mut u = rng.unit() * mass;
        let mut choice = usize::MAX;
        for (j, &w) in logw.iter().enumerate() {
            if picked[..taken].contains(&j) {
                continue;
            }
            let p = (w - lse).exp();
            if u < p {
                choice = j;
                break;
            }
            u -= p;
            choice = j;
        }
        if choice == usize::MAX {
            break;
        }
        mass -= (logw[choice] - lse).exp();
        picked[taken] = choice;
        taken += 1;
    }
    taken
}

/// Run the search on `lp` (which [`applies`]), handing every feasible point that beats the best
/// so far to `found`, and stopping when `stop` says so.
pub fn tempering(
    lp: &Lp,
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
    let mut out = TemperingOutcome::default();
    let mut best = f64::INFINITY;
    let mut point = vec![0.0; n];
    let (mut logx, mut logy) = (vec![0.0; n], vec![0.0; n]);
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
        for (i, &lambda) in lambdas.iter().enumerate() {
            let c = &mut chains[slot[i]];
            let lse_x = log_weights(c, &s, lambda, tau, &mut logx);
            work += n as u64;
            let k = draw(&logx, lse_x, &mut rng, &mut picked);
            let before = c.energy(lambda);
            for &j in &picked[..k] {
                c.flip(lp, rows, &s, j, &mut work);
            }
            let lse_y = log_weights(c, &s, lambda, tau, &mut logy);
            work += n as u64;
            let mut log_r = (before - c.energy(lambda)) / tau;
            for &j in &picked[..k] {
                log_r += (logy[j] - lse_y) - (logx[j] - lse_x);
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
        tau *= decay;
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
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::LpBuilder;

    /// max x + y + z subject to x + y ≤ 1 and y + z ≤ 1, binaries: the optimum 2 at (1, 0, 1).
    fn path() -> Lp {
        let mut b = LpBuilder::new();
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
        let mut b = LpBuilder::new();
        b.add_var("x", 1.0, 0.0, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary];
        assert!(!applies(&lp));
    }
}
