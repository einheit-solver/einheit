//! **Coefficient strengthening** (Savelsbergh 1994, *Preprocessing and probing techniques for mixed
//! integer programming problems*; Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §3.3): a
//! presolve reduction that tightens a row's coefficients on integer columns without changing its
//! integer points, so the LP relaxation shrinks. It is what takes the slack out of a big-M row.
//!
//! Take a row with one finite side, written `Σ a_j x_j ≤ b`, whose maximum activity `M` over the
//! column bounds is finite and exceeds `b` by `δ = M − b > 0`. For an integer column `k` with
//! finite bounds and `|a_k| > δ`, moving `x_k` one step off the bound that maximises its term
//! already makes the row redundant. So `a_k` shrinks to magnitude `δ`, and the side moves with it:
//! with `d = |a_k| − δ`, `a_k > 0` becomes `a_k − d` with `b − d·u_k`, and `a_k < 0` becomes
//! `a_k + d` with `b + d·l_k`. Every such change leaves `b − M` as it was, so the columns of a row
//! are strengthened independently.

use einheit_lp::Lp;

/// How much a change must move a coefficient, relative to it, to be made.
const MIN_RELATIVE_CHANGE: f64 = 1e-6;

/// What a pass changed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Strengthened {
    /// Coefficients made smaller in magnitude.
    pub coefficients: usize,
    /// Rows holding one of them.
    pub rows: usize,
}

/// `lp` with its rows' integer coefficients strengthened, or `None` when no coefficient changes.
#[must_use]
pub fn strengthen(lp: &Lp) -> Option<(Lp, Strengthened)> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    // Row-wise positions into the CSC arrays.
    let mut count = vec![0usize; m + 1];
    for &i in &lp.row_idx {
        count[i + 1] += 1;
    }
    for i in 0..m {
        count[i + 1] += count[i];
    }
    let mut fill = count.clone();
    let mut entries = vec![(0usize, 0usize); lp.row_idx.len()];
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            entries[fill[i]] = (j, k);
            fill[i] += 1;
        }
    }
    let mut out: Option<Lp> = None;
    let mut done = Strengthened::default();
    for i in 0..m {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        // The row as `Σ s·a_j x_j ≤ s·side`, with its one finite side.
        let (sign, b) = match (lo.is_finite(), hi.is_finite()) {
            (false, true) => (1.0, hi),
            (true, false) => (-1.0, -lo),
            _ => continue,
        };
        let row = &entries[count[i]..count[i + 1]];
        let mut max = 0.0f64;
        for &(j, k) in row {
            let a = sign * lp.val[k];
            let bound = if a > 0.0 {
                lp.col_upper[j]
            } else {
                lp.col_lower[j]
            };
            max += a * bound;
        }
        if !max.is_finite() {
            continue;
        }
        let excess = max - b;
        if excess <= 0.0 {
            continue; // the row is redundant; another reduction's business
        }
        let mut changed = false;
        let mut side = b;
        for &(j, k) in row {
            let a = sign * lp.val[k];
            let (l, u) = (lp.col_lower[j], lp.col_upper[j]);
            if !lp.is_integer(j) || !l.is_finite() || !u.is_finite() || l == u {
                continue;
            }
            let d = a.abs() - excess;
            if d <= MIN_RELATIVE_CHANGE * a.abs() {
                continue;
            }
            let model = out.get_or_insert_with(|| lp.clone());
            if a > 0.0 {
                model.val[k] = sign * (a - d);
                side -= d * u;
            } else {
                model.val[k] = sign * (a + d);
                side += d * l;
            }
            done.coefficients += 1;
            changed = true;
        }
        if changed {
            let model = out.as_mut().expect("a change made the copy");
            if sign > 0.0 {
                model.row_upper[i] = side;
            } else {
                model.row_lower[i] = -side;
            }
            done.rows += 1;
        }
    }
    out.map(|model| (model, done))
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::VarType;
    use einheit_model::LpBuilder;

    /// `x ≤ 100·y` with `x ∈ [0, 10]` continuous and `y` binary: the big-M shrinks to 10.
    #[test]
    fn a_big_m_shrinks_to_the_bound_it_guards() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 10.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("link", &[(x, 1.0), (y, -100.0)], f64::NEG_INFINITY, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        let (s, done) = strengthen(&lp).expect("the big-M is loose");
        assert_eq!(
            done,
            Strengthened {
                coefficients: 1,
                rows: 1
            }
        );
        let ky = s.col_ptr[1];
        assert!((s.val[ky] + 10.0).abs() < 1e-12, "{}", s.val[ky]);
        assert_eq!(s.row_upper[0], 0.0);
    }

    /// `3a + 5b ≤ 6` over binaries, excess 2: both coefficients shrink to 2 and the side to 2,
    /// `a + b ≤ 1`. The integer points `(0,0), (1,0), (0,1)` stay, `(1,1)` stays cut, and
    /// `(0.6, 0.84)`, LP-feasible before, is cut.
    #[test]
    fn a_knapsack_coefficient_shrinks_and_keeps_its_integer_points() {
        let mut b = LpBuilder::new();
        let a = b.add_var("a", 0.0, 0.0, 1.0);
        let c = b.add_var("b", 0.0, 0.0, 1.0);
        b.add_constraint("k", &[(a, 3.0), (c, 5.0)], f64::NEG_INFINITY, 6.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let (s, done) = strengthen(&lp).expect("3 and 5 exceed the excess 2");
        assert_eq!(
            done,
            Strengthened {
                coefficients: 2,
                rows: 1
            }
        );
        let act = |m: &Lp, x: [f64; 2]| -> f64 { (0..2).map(|j| m.val[m.col_ptr[j]] * x[j]).sum() };
        for x in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
            assert_eq!(
                act(&lp, x) <= lp.row_upper[0],
                act(&s, x) <= s.row_upper[0],
                "{x:?}"
            );
        }
        assert!(act(&lp, [0.6, 0.84]) <= lp.row_upper[0] + 1e-12);
        assert!(act(&s, [0.6, 0.84]) > s.row_upper[0]);
    }

    /// A `≥` row, a negative coefficient and a column off zero: `−20y + x ≥ −15` with `y`
    /// integer in `[2, 3]` and `x ∈ [0, 5]`. Every integer point keeps its side of the row.
    #[test]
    fn every_integer_point_keeps_its_side() {
        let mut b = LpBuilder::new();
        let y = b.add_var("y", 0.0, 2.0, 3.0);
        let x = b.add_var("x", 0.0, 0.0, 5.0);
        b.add_constraint("r", &[(y, -20.0), (x, 1.0)], -55.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Continuous];
        let (s, done) = strengthen(&lp).expect("the coefficient is loose");
        assert_eq!(done.coefficients, 1);
        let act = |m: &Lp, y: f64, x: f64| m.val[m.col_ptr[0]] * y + m.val[m.col_ptr[1]] * x;
        for yv in [2.0, 3.0] {
            for xi in 0..=50 {
                let xv = f64::from(xi) * 0.1;
                assert_eq!(
                    act(&lp, yv, xv) >= lp.row_lower[0] - 1e-9,
                    act(&s, yv, xv) >= s.row_lower[0] - 1e-9,
                    "y {yv} x {xv}"
                );
            }
        }
    }

    /// A row that is tight already, an equality, and a continuous column leave the model as is.
    #[test]
    fn nothing_to_strengthen_is_none() {
        let mut b = LpBuilder::new();
        let a = b.add_var("a", 0.0, 0.0, 1.0);
        let x = b.add_var("x", 0.0, 0.0, 4.0);
        b.add_constraint("tight", &[(a, 1.0), (x, 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint("eq", &[(a, 7.0), (x, 1.0)], 3.0, 3.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary, VarType::Continuous];
        assert!(strengthen(&lp).is_none());
    }
}
