//! **Implied-bound cuts** from variable bounds the rows imply (Savelsbergh 1994 §4; the same
//! cuts SCIP separates from its variable-bound table): a row that holds one binary `y` bounds
//! each other column it holds at each of `y`'s two values, and the two bounds give the cut
//! `x ≤ u₀ + (u₁ − u₀)·y`, which every point with `y` at 0 or 1 satisfies.
//!
//! **Where they come from.** For a row `Σ a_k x_k + c·y ≤ U` (or its `≥` side, negated), and a
//! column `x` with `a > 0` in it, `y = v` gives `a·x ≤ U − c·v − (the least the row's other
//! columns can contribute)`, read off the model's global bounds; a column with `a < 0` gives a
//! lower bound the same way, kept here as the upper bound of `−x`. A bound tighter than the
//! column's own at one value of `y` and no looser at the other is kept. On a facility model whose
//! rows aggregate `Σ_k x_ik ≤ M·y_i` this is the disaggregation `x_ik ≤ y_i`, which no aggregated
//! row states and the LP alone does not reach.
//!
//! **Where they are used.** Each bound is a cut held in a table, separated where a point violates
//! it; the table is the model's, so every cut holds at every node. At the root the cuts moved no
//! bound that mattered; below it they are offered ([`crate::mip::Options::implied_bound_cuts`])
//! to the node's cut loop beside its other families.

use crate::lp::Model;
use crate::mip::cuts::Cut;
use crate::mip::propagate::RowView;

/// One variable bound: `sign·x_col ≤ u0 + (u1 − u0)·y_bin`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct VarBound {
    col: u32,
    bin: u32,
    /// `+1` for an upper bound on the column, `−1` for a lower bound (an upper bound on `−x`).
    sign: f64,
    u0: f64,
    u1: f64,
}

/// The variable bounds the model's rows imply, one entry per (column, binary) pair a row holds.
#[derive(Debug, Default)]
pub struct VarBounds {
    bounds: Vec<VarBound>,
}

/// A bound counts as tighter than the column's own by more than this, relative to the column's
/// range: a cut that tightens by less separates nothing worth a row. Provisional, not fitted.
const TIGHTER: f64 = 1e-6;

impl VarBounds {
    /// Read the bounds off `lp`'s rows, at most `cap` of them.
    #[must_use]
    pub fn from_rows(lp: &Model, cap: usize) -> Self {
        let rows = RowView::new(lp);
        let (lo, hi) = (&lp.col_lower, &lp.col_upper);
        let binary = |j: usize| lp.is_integer(j) && lo[j] == 0.0 && hi[j] == 1.0;
        let mut bounds = Vec::new();
        'rows: for i in 0..lp.num_rows() {
            let (cols, vals) = rows.row(i);
            let bins: Vec<usize> = cols
                .iter()
                .zip(vals)
                .filter(|&(&j, _)| binary(j as usize))
                .map(|(&j, _)| j as usize)
                .collect();
            if bins.len() != 1 {
                continue;
            }
            let y = bins[0];
            // Each finite side as `Σ s·a_k x_k ≤ s·side`: `s = 1` for the upper, `−1` for the lower.
            for (s, side) in [(1.0, lp.row_upper[i]), (-1.0, -lp.row_lower[i])] {
                if !side.is_finite() {
                    continue;
                }
                // The least the row's columns other than `y` contribute, and how many of them
                // contribute without a finite floor.
                let mut floor = 0.0;
                let mut open = 0usize;
                let mut c = 0.0;
                for (&j, &a) in cols.iter().zip(vals) {
                    let (j, a) = (j as usize, s * a);
                    if j == y {
                        c = a;
                        continue;
                    }
                    let least = if a > 0.0 { a * lo[j] } else { a * hi[j] };
                    if least.is_finite() {
                        floor += least;
                    } else {
                        open += 1;
                    }
                }
                if open > 1 {
                    continue;
                }
                for (&j, &a) in cols.iter().zip(vals) {
                    let (j, a) = (j as usize, s * a);
                    if j == y {
                        continue;
                    }
                    let least = if a > 0.0 { a * lo[j] } else { a * hi[j] };
                    // The others' floor without this column; a single open column is the only
                    // one that can be bounded.
                    let rest = if least.is_finite() {
                        if open > 0 {
                            continue;
                        }
                        floor - least
                    } else {
                        floor
                    };
                    // `a·x ≤ side − c·v − rest` at `y = v`: an upper bound on `x` when `a > 0`,
                    // a lower bound when `a < 0`; both as an upper bound on `sign·x`.
                    let sign = if a > 0.0 { 1.0 } else { -1.0 };
                    let own = if sign > 0.0 { hi[j] } else { -lo[j] };
                    let at = |v: f64| ((side - c * v - rest) / a.abs()).min(own);
                    let (u0, u1) = (at(0.0), at(1.0));
                    if !u0.is_finite() || !u1.is_finite() {
                        continue;
                    }
                    let range = (hi[j] - lo[j]).abs().max(1.0);
                    if u0.min(u1) < own - TIGHTER * range && (u0 - u1).abs() > TIGHTER * range {
                        bounds.push(VarBound {
                            col: j as u32,
                            bin: y as u32,
                            sign,
                            u0,
                            u1,
                        });
                        if bounds.len() >= cap {
                            break 'rows;
                        }
                    }
                }
            }
        }
        VarBounds { bounds }
    }

    /// Bounds held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bounds.len()
    }

    /// Whether no bound is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bounds.is_empty()
    }

    /// The bounds `x` violates by an efficacy above `min_efficacy`, as cuts, the most efficacious
    /// first, at most `max` of them.
    #[must_use]
    pub fn separate(&self, x: &[f64], min_efficacy: f64, max: usize) -> Vec<Cut> {
        let mut found: Vec<(f64, &VarBound)> = self
            .bounds
            .iter()
            .filter_map(|b| {
                let (k, j) = (b.col as usize, b.bin as usize);
                let slope = b.u1 - b.u0;
                let violation = b.sign * x[k] - b.u0 - slope * x[j];
                let efficacy = violation / (1.0 + slope * slope).sqrt();
                (efficacy > min_efficacy).then_some((efficacy, b))
            })
            .collect();
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        found
            .into_iter()
            .take(max)
            .map(|(_, b)| {
                let (k, j) = (b.col as usize, b.bin as usize);
                let slope = b.u1 - b.u0;
                let (mut cols, mut coefs) = (vec![k, j], vec![b.sign, -slope]);
                if j < k {
                    cols.swap(0, 1);
                    coefs.swap(0, 1);
                }
                Cut {
                    cols,
                    coefs,
                    rhs: b.u0,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// A facility row `x1 + x2 + x3 − 10·y ≤ 0` over `x ∈ [0, 1]`: `y = 0` forces each `x` to 0,
    /// `y = 1` leaves it at 1, so each column gets `x ≤ y`. A point with `y = 0.1` and `x1 = 0.5`
    /// violates `x1 ≤ y`, which the LP's aggregated row allows.
    #[test]
    fn an_aggregated_row_gives_each_column_its_disaggregated_bound() {
        let mut b = ModelBuilder::new();
        let xs: Vec<_> = (0..3)
            .map(|k| b.add_var(format!("x{k}"), 1.0, 0.0, 1.0))
            .collect();
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        let mut terms: Vec<_> = xs.iter().map(|&x| (x, 1.0)).collect();
        terms.push((y, -10.0));
        b.add_constraint("cap", &terms, f64::NEG_INFINITY, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
        ];
        let vb = VarBounds::from_rows(&lp, usize::MAX);
        assert_eq!(vb.len(), 3);
        let cuts = vb.separate(&[0.5, 0.0, 0.0, 0.1], 1e-6, 10);
        assert_eq!(cuts.len(), 1);
        assert_eq!(cuts[0].cols, vec![0, 3]);
        assert_eq!(cuts[0].coefs, vec![1.0, -1.0]);
        assert_eq!(cuts[0].rhs, 0.0);
        // The cut holds at both integer values of `y` over the row's points.
        for (x1, yv) in [(0.0, 0.0), (1.0, 1.0), (0.3, 1.0)] {
            assert!(cuts[0].activity(&[x1, 0.0, 0.0, yv]) <= cuts[0].rhs + 1e-12);
        }
    }

    /// Every bound the table reads holds at every integer point of random small models: each
    /// cut is checked against the enumerated feasible points of models with a few binaries and
    /// integer columns standing in for the continuous ones.
    #[test]
    fn every_variable_bound_holds_at_every_feasible_point() {
        let mut seed = 0x5851_f42d_4c95_7f2du64;
        let mut next = move |k: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % k
        };
        let mut checked = 0;
        for case in 0..300 {
            let n = 3 + next(4) as usize;
            let mut b = ModelBuilder::new();
            let mut types = Vec::new();
            let mut his = Vec::new();
            let vars: Vec<_> = (0..n)
                .map(|j| {
                    let bin = j == 0 || next(3) == 0;
                    let hi = if bin { 1.0 } else { 1.0 + next(3) as f64 };
                    types.push(if bin {
                        VarType::Binary
                    } else {
                        VarType::Integer
                    });
                    his.push(hi);
                    b.add_var(format!("x{j}"), 1.0, 0.0, hi)
                })
                .collect();
            let mut rows = Vec::new();
            for r in 0..1 + next(3) {
                let mut terms = Vec::new();
                for (j, &v) in vars.iter().enumerate() {
                    if j == 0 || next(2) == 0 {
                        let a = match next(4) {
                            0 => -(1.0 + next(3) as f64),
                            _ => 1.0 + next(3) as f64,
                        };
                        terms.push((v, a));
                    }
                }
                let rhs = next(5) as f64;
                let (lo, hi) = if next(2) == 0 {
                    (f64::NEG_INFINITY, rhs)
                } else {
                    (rhs - 2.0, f64::INFINITY)
                };
                b.add_constraint(format!("r{r}"), &terms, lo, hi);
                rows.push((
                    terms
                        .iter()
                        .map(|&(v, a)| (vars.iter().position(|&w| w == v).unwrap(), a))
                        .collect::<Vec<_>>(),
                    lo,
                    hi,
                ));
            }
            let mut lp = b.build().unwrap();
            lp.col_type = types;
            let vb = VarBounds::from_rows(&lp, usize::MAX);
            // Every point of the box that meets every row.
            let mut x = vec![0.0; n];
            loop {
                let feasible = rows.iter().all(|(t, lo, hi)| {
                    let act: f64 = t.iter().map(|&(k, a)| a * x[k]).sum();
                    act >= *lo - 1e-9 && act <= *hi + 1e-9
                });
                if feasible {
                    for b in &vb.bounds {
                        let (k, j) = (b.col as usize, b.bin as usize);
                        let lhs = b.sign * x[k] - (b.u1 - b.u0) * x[j];
                        assert!(lhs <= b.u0 + 1e-9, "case {case}: {x:?} breaks {b:?}");
                        checked += 1;
                    }
                }
                let mut k = 0;
                while k < n {
                    x[k] += 1.0;
                    if x[k] <= his[k] {
                        break;
                    }
                    x[k] = 0.0;
                    k += 1;
                }
                if k == n {
                    break;
                }
            }
        }
        assert!(checked > 100, "only {checked} checks");
    }
}
