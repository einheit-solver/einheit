//! **Dual aggregation**: binaries that every optimum can set equal to a switch, found by a dual
//! argument on their locks (the reduction behind SCIP's dual aggregation presolver; Achterberg,
//! Bixby, Gu, Rothberg & Weninger 2020, §4, on reductions that keep an optimal point rather than
//! every point).
//!
//! Take a row with one finite side, written `Σ a_j x_j − a_z z ≤ 0`, where `z` is binary with
//! `a_z > 0`, and every other entry has `a_j > 0` on a column with lower bound 0. With `z = 0` the
//! row forces every `x_j` to 0. With `z = 1` it holds whatever the `x_j` take whenever
//! `Σ a_j u_j ≤ a_z`: it can never bind. Now take a binary `x` of that row whose objective never
//! rewards it at 0 and whose every other row is one that raising `x` cannot break (it has no other
//! up-lock). Any optimum can raise `x` to 1 wherever `z = 1` without breaking a row or worsening the
//! objective, and `x` is 0 wherever `z = 0` already: some optimum has `x = z`.
//!
//! The pairs are returned for the caller to state as equations `x − z = 0` and presolve away, so
//! the substitution and its postsolve are presolve's own.

use crate::lp::{Model, Sense};

/// The pairs `(x, z)` that some optimum of `lp` holds equal, each `x` in one pair.
#[must_use]
pub fn dual_aggregations(lp: &Model) -> Vec<(usize, usize)> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let dir = match lp.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    let binary = |j: usize| lp.is_integer(j) && lp.col_lower[j] == 0.0 && lp.col_upper[j] == 1.0;
    // Each row's side in `≤` form: the sign that writes it as `Σ s·a x ≤ s·side`, or 0 when the
    // row has no one finite side.
    let sign: Vec<f64> = (0..m)
        .map(
            |i| match (lp.row_lower[i].is_finite(), lp.row_upper[i].is_finite()) {
                (false, true) => 1.0,
                (true, false) => -1.0,
                _ => 0.0,
            },
        )
        .collect();
    // Up-locks per column: rows that raising it can break.
    let up_locks: Vec<u32> = (0..n)
        .map(|j| {
            (lp.col_ptr[j]..lp.col_ptr[j + 1])
                .filter(|&k| {
                    let i = lp.row_idx[k];
                    sign[i] == 0.0 || sign[i] * lp.val[k] > 0.0
                })
                .count() as u32
        })
        .collect();
    // Row-wise entries.
    let mut start = vec![0usize; m + 1];
    for &i in &lp.row_idx {
        start[i + 1] += 1;
    }
    for i in 0..m {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut entries = vec![(0usize, 0.0f64); lp.row_idx.len()];
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            entries[fill[i]] = (j, lp.val[k]);
            fill[i] += 1;
        }
    }
    let mut taken = vec![false; n];
    let mut out = Vec::new();
    for i in 0..m {
        let s = sign[i];
        let side = if s > 0.0 {
            lp.row_upper[i]
        } else {
            -lp.row_lower[i]
        };
        if s == 0.0 || s * side != 0.0 {
            continue;
        }
        let row = &entries[start[i]..start[i + 1]];
        // Exactly one negative entry, a binary switch; every other entry positive on a column
        // that cannot go below 0, and their maximum activity at most the switch's weight.
        let mut switch = None;
        let mut rest_max = 0.0;
        let mut fits = true;
        for &(j, a) in row {
            let a = s * a;
            if a < 0.0 {
                if switch.is_some() || !binary(j) {
                    fits = false;
                    break;
                }
                switch = Some((j, -a));
            } else if lp.col_lower[j] != 0.0 {
                fits = false;
                break;
            } else {
                rest_max += a * lp.col_upper[j];
            }
        }
        let Some((z, weight)) = switch.filter(|_| fits) else {
            continue;
        };
        if rest_max.is_nan() || rest_max > weight {
            continue; // infinite or larger: the row can bind with the switch on
        }
        for &(j, a) in row {
            if j == z || s * a <= 0.0 || taken[j] || !binary(j) {
                continue;
            }
            // This row is its one up-lock, and the objective never rewards it at 0.
            if up_locks[j] == 1 && dir * lp.obj[j] <= 0.0 {
                taken[j] = true;
                out.push((j, z));
            }
        }
    }
    out
}

/// `lp` with the equation `x − z = 0` appended for every pair.
#[must_use]
pub fn with_equations(lp: &Model, pairs: &[(usize, usize)]) -> Model {
    let relations: Vec<(usize, usize, bool)> = pairs.iter().map(|&(x, z)| (x, z, false)).collect();
    with_relations(lp, &relations)
}

/// `lp` with one equation appended per relation `(x, z, negated)`: `x − z = 0`, or `x + z = 1`
/// when `negated` (the complement of a binary). The equations are what a presolve substitutes
/// away, carrying the relation in its postsolve.
#[must_use]
pub fn with_relations(lp: &Model, relations: &[(usize, usize, bool)]) -> Model {
    let n = lp.num_cols();
    let m = lp.num_rows();
    let pairs = relations;
    let mut per_col: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (t, &(x, z, negated)) in pairs.iter().enumerate() {
        per_col[x].push((m + t, 1.0));
        per_col[z].push((m + t, if negated { 1.0 } else { -1.0 }));
    }
    let mut out = lp.clone();
    out.col_ptr = vec![0; n + 1];
    out.row_idx = Vec::with_capacity(lp.row_idx.len() + 2 * pairs.len());
    out.val = Vec::with_capacity(lp.val.len() + 2 * pairs.len());
    for (j, extra) in per_col.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            out.row_idx.push(lp.row_idx[k]);
            out.val.push(lp.val[k]);
        }
        for &(i, v) in extra {
            out.row_idx.push(i);
            out.val.push(v);
        }
        out.col_ptr[j + 1] = out.row_idx.len();
    }
    for (t, &(_, _, negated)) in pairs.iter().enumerate() {
        let side = if negated { 1.0 } else { 0.0 };
        out.row_lower.push(side);
        out.row_upper.push(side);
        if !lp.row_names.is_empty() {
            out.row_names.push(format!("dual_agg_{t}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// A switch `z` (cost 1) gating `x1, x2` by `x1 + x2 − 2z ≤ 0`, and a cover `x1 + x2 ≥ 1`.
    fn gated(weight: f64) -> Model {
        let mut b = ModelBuilder::new();
        let x1 = b.add_var("x1", 0.0, 0.0, 1.0);
        let x2 = b.add_var("x2", 0.0, 0.0, 1.0);
        let z = b.add_var("z", 1.0, 0.0, 1.0);
        b.add_constraint(
            "gate",
            &[(x1, 1.0), (x2, 1.0), (z, -weight)],
            f64::NEG_INFINITY,
            0.0,
        );
        b.add_constraint("cover", &[(x1, 1.0), (x2, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        lp
    }

    #[test]
    fn a_gated_binary_follows_its_switch() {
        assert_eq!(dual_aggregations(&gated(2.0)), vec![(0, 2), (1, 2)]);
    }

    /// With weight 1 the gate binds at `z = 1` (both `x` cannot be 1): no pair.
    #[test]
    fn a_gate_that_binds_with_the_switch_on_aggregates_nothing() {
        assert!(dual_aggregations(&gated(1.0)).is_empty());
    }

    /// A cost on `x1` rewards it at 0, and a second up-lock on `x2` can break: neither is taken.
    #[test]
    fn a_cost_or_a_second_up_lock_keeps_the_column() {
        let mut lp = gated(2.0);
        lp.obj[0] = 1.0;
        lp.row_upper[1] = 1.0; // the cover becomes `1 ≤ x1 + x2 ≤ 1`, an up-lock on both
        assert!(dual_aggregations(&lp).is_empty());
        let mut lp = gated(2.0);
        lp.obj[0] = 1.0;
        assert_eq!(dual_aggregations(&lp), vec![(1, 2)]);
    }

    /// The equations keep the optimum: on the gated model, enumerated, the best point with
    /// `x = z` is as good as the best point overall.
    #[test]
    fn the_equations_keep_an_optimum() {
        let lp = gated(2.0);
        let pairs = dual_aggregations(&lp);
        let eq = with_equations(&lp, &pairs);
        assert_eq!(eq.num_rows(), lp.num_rows() + 2);
        let feasible = |m: &Model, x: &[f64]| {
            (0..m.num_rows()).all(|i| {
                let act: f64 = (0..m.num_cols())
                    .flat_map(|j| (m.col_ptr[j]..m.col_ptr[j + 1]).map(move |k| (j, k)))
                    .filter(|&(_, k)| m.row_idx[k] == i)
                    .map(|(j, k)| m.val[k] * x[j])
                    .sum();
                act >= m.row_lower[i] - 1e-9 && act <= m.row_upper[i] + 1e-9
            })
        };
        let best = |m: &Model| {
            (0..8u32)
                .map(|c| {
                    (0..3)
                        .map(|j| f64::from((c >> j) & 1))
                        .collect::<Vec<f64>>()
                })
                .filter(|x| feasible(m, x))
                .map(|x| x[2])
                .fold(f64::INFINITY, f64::min)
        };
        assert_eq!(best(&lp), 1.0);
        assert_eq!(best(&eq), best(&lp));
    }
}
