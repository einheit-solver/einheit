//! Branching-variable selection — a pluggable seam (ADR 0002 (Pluggable strategies), static
//! dispatch on the node hot path).
//!
//! v1 carries **most-fractional** only (Branching rules — which fractional variable to branch on in branch-and-bound; this single choice can change the search tree size by orders of magnitude.): the weakest field-proven rule, but
//! the correct baseline to measure the climb from — pseudocost → reliability → strong/hybrid land
//! as the benchmark pulls them in (2026-07-10-einheit-mip-build-plan (einheit-mip build plan)).

use einheit_lp::Lp;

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
            let dn = self.psi(self.down_sum[j], self.down_n[j], 0) * f_dn;
            let up = self.psi(self.up_sum[j], self.up_n[j], 1) * (1.0 - f_dn);
            let score = dn.max(PC_EPS) * up.max(PC_EPS);
            if score > best_score {
                best_score = score;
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

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{LpBuilder, VarType};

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
}
