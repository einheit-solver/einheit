//! Incumbent verification against the **original** model — a candidate never becomes the cutoff
//! on the node LP's word alone (the racing fabric's validity gate: never over-prune, and race to a
//! proven optimum).
//!
//! The node LP reports an integral point in original space (v1 runs presolve-off). Before that
//! point may prune anything, we (1) **snap** its integer columns exactly, (2) re-check the snapped
//! point against the un-reduced instance — column bounds, every row activity, integrality by
//! construction — with our own arithmetic, and (3) recompute its objective from the original
//! `obj`/`obj_offset`. QA's outside verifier (the benchmark harness's independent MIP verifier)
//! re-derives the same check from the MPS itself, so this module is the *inner* of two
//! independent gates.

use crate::lp::Model;

/// A verified integer-feasible solution: the snapped point + its recomputed objective
/// (model sense).
#[derive(Debug, Clone)]
pub struct Incumbent {
    pub x: Vec<f64>,
    pub objective: f64,
}

/// Snap + verify `x` on the original model. `None` = the candidate failed re-verification
/// (a correctness alarm the caller counts and reports — never a silent drop).
#[must_use]
pub fn verify(lp: &Model, x: &[f64], int_tol: f64, feas_tol: f64) -> Option<Incumbent> {
    debug_assert_eq!(x.len(), lp.num_cols());

    // 1. Snap: integer columns to the nearest integer — but only within int_tol; a genuinely
    //    fractional value here means the caller mis-classified the point, so fail loudly.
    let mut snapped = x.to_vec();
    for (j, v) in snapped.iter_mut().enumerate() {
        if lp.is_integer(j) {
            let r = v.round();
            if (*v - r).abs() > int_tol {
                return None;
            }
            // `+ 0.0` turns a −0 (a slightly negative value rounded, as a postsolve leaves) into 0.
            *v = r + 0.0;
        }
    }

    // 2. Column bounds on the snapped point.
    for (j, &v) in snapped.iter().enumerate() {
        let tol = feas_tol * v.abs().max(1.0);
        if v < lp.col_lower[j] - tol || v > lp.col_upper[j] + tol {
            return None;
        }
    }

    // 3. Row activities Ax against the original ranges (CSC accumulation, our own arithmetic).
    let mut act = vec![0.0f64; lp.num_rows()];
    for (j, &v) in snapped.iter().enumerate() {
        if v == 0.0 {
            continue;
        }
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * v;
        }
    }
    // A row holds within `feas_tol` of its range, whatever its activity. A tolerance that grew with
    // the activity admitted, on a row with an activity near 4e8, a point that broke it by 162: a
    // point of no model, and on two infeasible models a reported optimum.
    for (i, &a) in act.iter().enumerate() {
        let tol = feas_tol;
        if a < lp.row_lower[i] - tol || a > lp.row_upper[i] + tol {
            return None;
        }
    }

    // 4. The objective the solver will REPORT: recomputed on the original model.
    let objective: f64 =
        lp.obj.iter().zip(&snapped).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset;

    Some(Incumbent {
        x: snapped,
        objective,
    })
}

/// `x` with its continuous columns set by an LP over `lp` with every integer column fixed at its
/// rounded value: the LP's vertex, in place of continuous values a sub-search left anywhere inside
/// the feasibility tolerance. Only when `lp`'s objective reads a continuous column, since only then
/// can that slack move the objective past the true optimum. `None` when there is nothing to polish
/// or the LP does not end optimal; the caller keeps `x`.
#[must_use]
pub fn polish(lp: &Model, x: &[f64], opts: &crate::lp::Options) -> Option<Vec<f64>> {
    let n = lp.num_cols();
    if x.len() != n || !(0..n).any(|j| !lp.is_integer(j) && lp.obj[j] != 0.0) {
        return None;
    }
    let mut fixed = lp.clone();
    for j in (0..n).filter(|&j| lp.is_integer(j)) {
        let v = x[j].round().clamp(lp.col_lower[j], lp.col_upper[j]);
        fixed.col_lower[j] = v;
        fixed.col_upper[j] = v;
    }
    solve_continuous(&fixed, n, opts)
}

/// `x` with its continuous columns re-solved on `lp` with every integer column fixed at `x`'s
/// rounded value, whatever the objective reads: a postsolved point that the original model
/// rejects by a hair can sit next to one it accepts with the same integers. A rounded value
/// outside its column's box is not moved into it, since that would be a different point; it
/// returns `None`, as does a model with no continuous column (nothing to re-solve) or an LP that
/// does not end optimal.
#[must_use]
pub fn resolve_continuous(lp: &Model, x: &[f64], opts: &crate::lp::Options) -> Option<Vec<f64>> {
    let n = lp.num_cols();
    if x.len() != n || (0..n).all(|j| lp.is_integer(j)) {
        return None;
    }
    let mut fixed = lp.clone();
    for j in (0..n).filter(|&j| lp.is_integer(j)) {
        let v = x[j].round() + 0.0;
        if !(lp.col_lower[j]..=lp.col_upper[j]).contains(&v) {
            return None;
        }
        fixed.col_lower[j] = v;
        fixed.col_upper[j] = v;
    }
    solve_continuous(&fixed, n, opts)
}

/// The LP over `fixed` (integer columns already fixed), presolved: its first `n` values when it
/// ends optimal.
fn solve_continuous(fixed: &Model, n: usize, opts: &crate::lp::Options) -> Option<Vec<f64>> {
    let o = crate::lp::Options {
        presolve: crate::lp::PresolveMode::On,
        ..opts.clone()
    };
    let sol = crate::lp::solve(fixed, &o);
    (sol.status == crate::lp::Status::Optimal).then(|| sol.x[..n].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// A slightly negative value on an integer column snaps to 0, not −0: `−1e-12` rounds to −0,
    /// which a postsolve leaves and the CLI would print as `-0`.
    #[test]
    fn a_negative_zero_snaps_to_zero() {
        let lp = knap();
        let inc = verify(&lp, &[1.0, -1e-12], 1e-6, 1e-6).expect("(1, 0) is feasible");
        assert_eq!(
            inc.x[1].to_bits(),
            0.0f64.to_bits(),
            "x[1] = {:?}",
            inc.x[1]
        );
    }

    /// A point a presolved search can return: the original row `x + 6p ≥ 0` reads `−3.4e-6` at
    /// `p = 0`, past its tolerance of `1e-6`, though `x` has room inside `x + y ∈ [−0.7500005,
    /// −0.7499985]` to reach 0. Re-solving the continuous columns with `p` fixed finds the point
    /// the original accepts; a rounded integer outside its box is not moved into it.
    #[test]
    fn a_continuous_re_solve_carries_a_point_rejected_by_a_hair_onto_the_model() {
        let mut b = ModelBuilder::new();
        let p = b.add_var("p", 0.0, 0.0, 1.0);
        let x = b.add_var("x", 0.0, f64::NEG_INFINITY, f64::INFINITY);
        let y = b.add_var("y", 0.0, -0.75000725, -0.74999175);
        b.add_constraint("from", &[(x, 1.0), (p, 6.0)], 0.0, f64::INFINITY);
        b.add_constraint("to", &[(x, 1.0), (p, 5.0)], f64::NEG_INFINITY, 0.0);
        b.add_constraint("sum", &[(x, 1.0), (y, 1.0)], -0.7500005, -0.7499985);
        let mut lp = b.build().unwrap();
        lp.col_type[p.index()] = VarType::Integer;
        let point = [0.0, -3.387e-6, -0.749997113];
        assert!(
            verify(&lp, &point, 1e-6, 1e-6).is_none(),
            "the original rejects it"
        );
        let opts = crate::lp::Options::default();
        let repaired = resolve_continuous(&lp, &point, &opts).expect("the LP is feasible");
        assert_eq!(repaired[0], 0.0, "the integer stays where it was");
        assert!(verify(&lp, &repaired, 1e-6, 1e-6).is_some(), "{repaired:?}");
        assert!(resolve_continuous(&lp, &[2.0, 0.0, -0.75], &opts).is_none());
    }

    /// A row's tolerance does not grow with its activity. The row `4e8·z − x ≥ 4e8` at `z = 1`
    /// asks `x ≤ 0`; a point with `x = 100` misses it by 100 on an activity of about `4e8`, a
    /// relative miss of `2.5e-7` that a tolerance of `1e-6 · |activity|` admitted. Such a point is
    /// not a point of the model, and two of the MIPLIB infeasible models were reported feasible
    /// on points like it.
    #[test]
    fn a_large_activity_does_not_widen_a_rows_tolerance() {
        let mut b = ModelBuilder::new();
        let z = b.add_var("z", 0.0, 0.0, 1.0);
        let x = b.add_var("x", 0.0, 0.0, 1e3);
        b.add_constraint("big", &[(z, 4e8), (x, -1.0)], 4e8, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type[z.index()] = VarType::Integer;
        assert!(verify(&lp, &[1.0, 100.0], 1e-6, 1e-6).is_none());
        assert!(verify(&lp, &[1.0, 0.0], 1e-6, 1e-6).is_some());
    }

    /// max x + y  s.t.  2x + 2y ≤ 3,  x, y binary — MIP optimum 1 at (1,0)/(0,1).
    fn knap() -> Model {
        let mut b = ModelBuilder::new();
        b.sense(crate::lp::Sense::Maximize);
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.5);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        lp
    }

    #[test]
    fn near_integral_point_snaps_and_verifies() {
        let lp = knap();
        let inc = verify(&lp, &[1.0 - 1e-8, 1e-9], 1e-6, 1e-6).expect("feasible");
        assert_eq!(inc.x, vec![1.0, 0.0]);
        assert!((inc.objective - 1.0).abs() < 1e-12);
    }

    #[test]
    fn fractional_point_is_rejected() {
        let lp = knap();
        assert!(verify(&lp, &[0.75, 0.75], 1e-6, 1e-6).is_none());
    }

    #[test]
    fn row_violation_is_rejected() {
        let lp = knap();
        // (1,1) is integral and inside the column bounds but violates the row (2 > 1.5).
        assert!(verify(&lp, &[1.0, 1.0], 1e-6, 1e-6).is_none());
    }

    /// A point inside the feasibility tolerance can read below the true optimum: `min s` with
    /// `3x + s >= 4`, `x` integer, has the optimum 1 at `x = 1, s = 1`, and `s = 0.9999995`
    /// verifies within the row's tolerance. Polishing re-solves `s` with `x` fixed and gives 1.
    #[test]
    fn polishing_sets_the_continuous_columns_at_the_lps_vertex() {
        let mut b = crate::model::ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 2.0);
        let s = b.add_var("s", 1.0, 0.0, 10.0);
        b.add_constraint("r", &[(x, 3.0), (s, 1.0)], 4.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![crate::lp::VarType::Integer, crate::lp::VarType::Continuous];
        let slack = [1.0, 0.999_999_5];
        let raw = verify(&lp, &slack, 1e-6, 1e-6).expect("inside the tolerance");
        assert!(raw.objective < 1.0, "the raw point reads below the optimum");
        let polished =
            polish(&lp, &slack, &crate::mip::Options::default().lp).expect("an LP point");
        let inc = verify(&lp, &polished, 1e-6, 1e-6).expect("the polished point verifies");
        assert!((inc.objective - 1.0).abs() < 1e-12, "{}", inc.objective);
    }
}
