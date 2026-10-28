//! Incumbent verification against the **original** model — a candidate never becomes the cutoff
//! on the node LP's word alone (The racing fabric — the heart of Einheit and the realization of the soul's "race, don't wait": the concurrency substrate every level of the solver runs on. validity gate; The MILP benchmarking methodology (the MILP counterpart of the LP benchmarking-methodology page; this specific page was never written) — covers never-over-prune correctness and racing to a proven optimum as the verdict. arm 2).
//!
//! The node LP reports an integral point in original space (v1 runs presolve-off). Before that
//! point may prune anything, we (1) **snap** its integer columns exactly, (2) re-check the snapped
//! point against the un-reduced instance — column bounds, every row activity, integrality by
//! construction — with our own arithmetic, and (3) recompute its objective from the original
//! `obj`/`obj_offset`. QA's outside verifier (the benchmark harness's independent MIP verifier)
//! re-derives the same check from the MPS itself, so this module is the *inner* of two
//! independent gates.

use einheit_lp::Lp;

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
pub fn verify(lp: &Lp, x: &[f64], int_tol: f64, feas_tol: f64) -> Option<Incumbent> {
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
    for (i, &a) in act.iter().enumerate() {
        let tol = feas_tol * a.abs().max(1.0);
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

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::VarType;
    use einheit_model::LpBuilder;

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

    /// max x + y  s.t.  2x + 2y ≤ 3,  x, y binary — MIP optimum 1 at (1,0)/(0,1).
    fn knap() -> Lp {
        let mut b = LpBuilder::new();
        b.sense(einheit_lp::Sense::Maximize);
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
}
