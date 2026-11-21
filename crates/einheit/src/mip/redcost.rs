//! **Reduced-cost fixing** — once an incumbent exists, an LP's dual solution bounds how far each
//! column can move before no point better than the incumbent is left (Crowder, Johnson & Padberg
//! 1983, *Solving large-scale zero-one linear programming problems*; Nemhauser & Wolsey 1988,
//! *Integer and Combinatorial Optimization*; Achterberg 2007, *Constraint Integer Programming*).
//!
//! In the minimization sense, with row multipliers `y` and reduced costs `d = c − Aᵀy`, every point
//! `x` of the box `l ≤ x ≤ u` that satisfies the rows `L ≤ Ax ≤ U` has
//!
//! `cᵀx = yᵀAx + dᵀx ≥ Σᵢ min(yᵢLᵢ, yᵢUᵢ) + Σⱼ min(dⱼlⱼ, dⱼuⱼ) =: 𝓛`
//!
//! for **any** `y` — the Lagrangian bound. Column `j`'s term is taken at the bound its reduced cost
//! points to, and every unit `xⱼ` moves off it raises the bound by `|dⱼ|`. So a point whose
//! objective is below the cutoff `z*` has `xⱼ ≤ lⱼ + (z* − 𝓛)/dⱼ` when `dⱼ > 0`, and
//! `xⱼ ≥ uⱼ − (z* − 𝓛)/|dⱼ|` when `dⱼ < 0`. At an optimal LP solution `𝓛` is the LP bound, and a
//! nonbasic column whose reduced cost exceeds the gap `z* − 𝓛` is fixed at its bound.
//!
//! **Validity.** The bound holds for any `y`, so [`Certificate::certify`] sums `𝓛` from the LP's
//! duals itself, compensated, instead of reading the LP's objective. Two places need care:
//! * a row dual on a side the row leaves unbounded is refused when larger than the optimality
//!   tolerance, and set to zero otherwise — any `y` is valid, so zeroing it is exact;
//! * a reduced cost on a side the box leaves unbounded is refused when larger than the optimality
//!   tolerance. A smaller one is the LP's accepted dual infeasibility; its term is taken at the LP
//!   point and its column is never tightened. There the bound is exactly as trustworthy as the LP's
//!   own optimality claim, which node pruning already relies on.
//!
//! **Where it applies.**
//! * **At the root**, globally: the root LP's certificate over the root box is kept, and every
//!   improvement of the incumbent re-derives the bounds it implies for the whole search.
//! * **At every node**, locally: the node LP's certificate over the node's box tightens the node's
//!   subtree.
//!
//! Every tightening goes through [`NodeBox::tighten`] — integer bounds rounded inward, continuous
//! bounds applied as derived — so the constraint kinds propagate from it.

use crate::lp::Model;
use crate::lp::compensated::Compensated;

use crate::mip::propagate::{Infeasible, NodeBox, Tolerances};

/// The gap `z* − 𝓛` is widened by this share of `max(1, |z*|)` before a bound is derived from it:
/// a margin over the floating-point error of `𝓛` and of the division, so a derived bound can only
/// be looser than exact arithmetic would give.
pub const GAP_MARGIN: f64 = 1e-9;

/// A reduced-cost bound certified from an LP's duals: the minimization-sense reduced cost of every
/// column and the Lagrangian bound `𝓛` over the box it was taken on. Its buffers are kept between
/// certifications, so a node allocates nothing.
#[derive(Debug, Default, Clone)]
pub struct Certificate {
    /// `dⱼ` in the minimization sense; `0` for a column whose term was taken at the LP point.
    d: Vec<f64>,
    /// The row multipliers used, in the minimization sense.
    y: Vec<f64>,
    /// `𝓛`: every point of the box that satisfies the rows has objective key at least this.
    bound: f64,
}

impl Certificate {
    /// An empty certificate; [`certify`](Self::certify) fills it.
    #[must_use]
    pub fn new() -> Self {
        Certificate {
            d: Vec::new(),
            y: Vec::new(),
            bound: f64::NEG_INFINITY,
        }
    }

    /// The Lagrangian bound `𝓛` of the last certification, as an objective key.
    #[must_use]
    pub fn bound(&self) -> f64 {
        self.bound
    }

    /// Certify the row duals `y` ([`Solution::row_duals`], in the model's sense) of an optimal
    /// solution `x` of `lp` over the box `lo`/`hi`. `dir` is `1` for a minimization and `−1` for a
    /// maximization, so `dir · objective` is the objective key; `opt_tol` is the LP's optimality
    /// tolerance. `false` when the duals cannot bound the box (see the module docs), or `y` and
    /// `x` do not match `lp`'s shape.
    ///
    /// [`Solution::row_duals`]: crate::lp::Solution::row_duals
    #[allow(clippy::too_many_arguments)]
    pub fn certify(
        &mut self,
        lp: &Model,
        dir: f64,
        y: &[f64],
        x: &[f64],
        lo: &[f64],
        hi: &[f64],
        opt_tol: f64,
    ) -> bool {
        let (n, m) = (lp.num_cols(), lp.num_rows());
        self.bound = f64::NEG_INFINITY;
        if y.len() != m || x.len() != n || lo.len() != n || hi.len() != n {
            return false;
        }
        let mut sum = Compensated::default();
        sum.add(dir * lp.obj_offset);
        self.y.clear();
        for ((&yi, &rl), &ru) in y.iter().zip(&lp.row_lower).zip(&lp.row_upper) {
            let yi = dir * yi;
            let side = if yi > 0.0 {
                rl
            } else if yi < 0.0 {
                ru
            } else {
                0.0
            };
            if side.is_finite() {
                sum.add(yi * side);
                self.y.push(yi);
            } else if yi.abs() > opt_tol {
                return false;
            } else {
                self.y.push(0.0);
            }
        }
        self.d.clear();
        self.d.resize(n, 0.0);
        let cols = lp.col_ptr.windows(2);
        for (j, (w, (&c, dj_out))) in cols.zip(lp.obj.iter().zip(&mut self.d)).enumerate() {
            let (rows, vals) = (&lp.row_idx[w[0]..w[1]], &lp.val[w[0]..w[1]]);
            let mut ay = 0.0;
            for (&i, &a) in rows.iter().zip(vals) {
                ay += a * self.y[i];
            }
            let dj = dir * c - ay;
            let at = if dj > 0.0 {
                lo[j]
            } else if dj < 0.0 {
                hi[j]
            } else {
                continue;
            };
            if at.is_finite() {
                sum.add(dj * at);
                *dj_out = dj;
            } else if dj.abs() > opt_tol {
                return false;
            } else {
                sum.add(dj * x[j]);
            }
        }
        self.bound = sum.value();
        self.bound.is_finite()
    }

    /// Tighten `nb` by the last certification against the prune threshold `cutoff` (an objective
    /// key: a point at or above it is not wanted). `nb` must hold the box the certificate was
    /// taken on: each column's bound is derived from the bound its term was taken at, which only
    /// that column's own tightening could move. Returns how many columns moved. A derived bound
    /// never passes the bound its column sits at, so no single column empties the box.
    ///
    /// # Errors
    /// [`Infeasible`] when the bound itself reaches the cutoff: no point of `nb` beats it.
    pub fn fix(&self, nb: &mut NodeBox, cutoff: f64, tol: Tolerances) -> Result<u64, Infeasible> {
        if !cutoff.is_finite() || !self.bound.is_finite() {
            return Ok(0);
        }
        let gap = cutoff - self.bound + GAP_MARGIN * cutoff.abs().max(1.0);
        if gap <= 0.0 {
            return Err(Infeasible);
        }
        let mut moved = 0;
        for (j, &dj) in self.d.iter().enumerate() {
            if dj > 0.0 {
                let h = nb.lower()[j] + gap / dj;
                if h < nb.upper()[j] && nb.tighten(j, f64::NEG_INFINITY, h, tol)? {
                    moved += 1;
                }
            } else if dj < 0.0 {
                let l = nb.upper()[j] + gap / dj;
                if l > nb.lower()[j] && nb.tighten(j, l, f64::INFINITY, tol)? {
                    moved += 1;
                }
            }
        }
        Ok(moved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Sense, VarType};
    use crate::model::ModelBuilder;

    const TOL: Tolerances = Tolerances {
        feas: 1e-6,
        int: 1e-6,
    };

    /// Columns `(obj, lo, hi, integer)` and one row `lo ≤ Σ x ≤ hi` over all of them (or the
    /// given coefficients).
    fn model(
        cols: &[(f64, f64, f64, bool)],
        coefs: &[f64],
        row: (f64, f64),
        sense: Sense,
    ) -> Model {
        let mut b = ModelBuilder::new();
        b.sense(sense);
        let v: Vec<_> = cols
            .iter()
            .enumerate()
            .map(|(j, &(c, l, h, _))| b.add_var(format!("x{j}"), c, l, h))
            .collect();
        let r: Vec<_> = v.iter().zip(coefs).map(|(&v, &a)| (v, a)).collect();
        b.add_constraint("r", &r, row.0, row.1);
        let mut lp = b.build().unwrap();
        lp.col_type = cols
            .iter()
            .map(|c| {
                if c.3 {
                    VarType::Integer
                } else {
                    VarType::Continuous
                }
            })
            .collect();
        lp
    }

    /// `min 3x + 2y + z` over `x + y + z ≥ 1`, binaries: the LP optimum is `z = 1` at 1, with
    /// the row's dual 1 and reduced costs `d = (2, 1, 0)`.
    fn covering() -> Model {
        let bin = |c| (c, 0.0, 1.0, true);
        model(
            &[bin(3.0), bin(2.0), bin(1.0)],
            &[1.0, 1.0, 1.0],
            (1.0, f64::INFINITY),
            Sense::Minimize,
        )
    }

    fn certify(cert: &mut Certificate, lp: &Model, dir: f64, y: &[f64], x: &[f64]) -> bool {
        cert.certify(lp, dir, y, x, &lp.col_lower, &lp.col_upper, 1e-7)
    }

    fn fix(cert: &Certificate, lp: &Model, cutoff: f64) -> (NodeBox, Result<u64, Infeasible>) {
        let mut nb = NodeBox::new(lp);
        nb.load(&[]);
        let r = cert.fix(&mut nb, cutoff, TOL);
        (nb, r)
    }

    #[test]
    fn the_bound_is_the_lagrangian_and_a_large_reduced_cost_fixes_its_column() {
        let lp = covering();
        let mut cert = Certificate::new();
        assert!(certify(&mut cert, &lp, 1.0, &[1.0], &[0.0, 0.0, 1.0]));
        assert!((cert.bound() - 1.0).abs() < 1e-12);
        // Incumbent y = 1 at 2: the gap is 1, so x (d = 2) must stay at 0, and y (d = 1) reaches
        // 1 only at the cutoff itself — kept, never cut.
        let (nb, r) = fix(&cert, &lp, 2.0);
        assert_eq!(r, Ok(1));
        assert_eq!((nb.lower()[0], nb.upper()[0]), (0.0, 0.0));
        assert_eq!((nb.lower()[1], nb.upper()[1]), (0.0, 1.0));
        assert_eq!((nb.lower()[2], nb.upper()[2]), (0.0, 1.0));
    }

    #[test]
    fn without_an_incumbent_nothing_moves_and_a_bound_past_the_cutoff_empties_the_box() {
        let lp = covering();
        let mut cert = Certificate::new();
        assert!(certify(&mut cert, &lp, 1.0, &[1.0], &[0.0, 0.0, 1.0]));
        assert_eq!(fix(&cert, &lp, f64::INFINITY).1, Ok(0));
        assert_eq!(fix(&cert, &lp, 0.5).1, Err(Infeasible));
    }

    #[test]
    fn any_multiplier_gives_a_valid_bound() {
        let lp = covering();
        let mut cert = Certificate::new();
        // A poor multiplier: the bound is weaker, never above the true optimum 1.
        for y in [0.0, 0.25, 0.9, 2.0, 7.0] {
            assert!(certify(&mut cert, &lp, 1.0, &[y], &[0.0, 0.0, 1.0]));
            assert!(
                cert.bound() <= 1.0 + 1e-12,
                "y = {y}: bound {}",
                cert.bound()
            );
        }
    }

    #[test]
    fn a_maximization_is_certified_in_the_minimization_sense() {
        // max 3x + 2y + z over x + y + z ≤ 1: the LP optimum is x = 1 at 3, with row dual 3 in
        // the model's sense; as a minimization of the negated objective the reduced costs are
        // (0, 1, 2).
        let bin = |c| (c, 0.0, 1.0, true);
        let lp = model(
            &[bin(3.0), bin(2.0), bin(1.0)],
            &[1.0, 1.0, 1.0],
            (f64::NEG_INFINITY, 1.0),
            Sense::Maximize,
        );
        let mut cert = Certificate::new();
        assert!(certify(&mut cert, &lp, -1.0, &[3.0], &[1.0, 0.0, 0.0]));
        assert!((cert.bound() + 3.0).abs() < 1e-12);
        // Incumbent y = 1 at 2 (key −2): z (d = 2) cannot rise to 1 without the objective
        // falling to 1; y (d = 1) reaches 1 exactly at the incumbent and is kept.
        let (nb, r) = fix(&cert, &lp, -2.0);
        assert_eq!(r, Ok(1));
        assert_eq!(nb.upper()[2], 0.0);
        assert_eq!(nb.upper()[1], 1.0);
    }

    #[test]
    fn a_row_dual_on_an_unbounded_side_is_refused_or_zeroed() {
        let lp = covering();
        let mut cert = Certificate::new();
        // A negative dual on a ≥ row points at its infinite upper side.
        assert!(!certify(&mut cert, &lp, 1.0, &[-0.5], &[0.0, 0.0, 1.0]));
        // Within the tolerance it is zeroed: the bound is then Σ min(cⱼlⱼ, cⱼuⱼ) = 0.
        assert!(certify(&mut cert, &lp, 1.0, &[-1e-9], &[0.0, 0.0, 1.0]));
        assert!(cert.bound().abs() < 1e-12);
    }

    #[test]
    fn a_reduced_cost_on_an_unbounded_side_is_refused() {
        // min x − y over x − y ≥ 0, x in [0, 10], y ≥ 0 unbounded above: with the row dual 0.5
        // y's reduced cost is −0.5, pointing at its infinite upper bound; with dual 1 it is 0.
        let lp = model(
            &[(1.0, 0.0, 10.0, false), (-1.0, 0.0, f64::INFINITY, false)],
            &[1.0, -1.0],
            (0.0, f64::INFINITY),
            Sense::Minimize,
        );
        let mut cert = Certificate::new();
        assert!(!certify(&mut cert, &lp, 1.0, &[0.5], &[0.0, 0.0]));
        assert!(certify(&mut cert, &lp, 1.0, &[1.0], &[0.0, 0.0]));
        assert!(cert.bound().abs() < 1e-12);
    }

    #[test]
    fn a_continuous_bound_is_applied_as_derived() {
        // min x + 4w over x + w ≥ 1, x in [0, 1] integer, w in [0, 10] continuous: the LP optimum
        // is x = 1 at 1, row dual 1, reduced costs (0, 3). Cutoff 2.5: w ≤ 0 + 1.5/3 = 0.5.
        let lp = model(
            &[(1.0, 0.0, 1.0, true), (4.0, 0.0, 10.0, false)],
            &[1.0, 1.0],
            (1.0, f64::INFINITY),
            Sense::Minimize,
        );
        let mut cert = Certificate::new();
        assert!(certify(&mut cert, &lp, 1.0, &[1.0], &[1.0, 0.0]));
        let (nb, r) = fix(&cert, &lp, 2.5);
        assert_eq!(r, Ok(1));
        let w = nb.upper()[1];
        assert!(
            (0.5..0.5 + 1e-8).contains(&w),
            "w's bound {w} is not the derived 0.5"
        );
    }
}
