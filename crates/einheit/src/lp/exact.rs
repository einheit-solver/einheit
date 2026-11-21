//! **Exact re-checks** of a floating-point result, in rational arithmetic. Every `f64` is a
//! rational number, so the model's data and a solve's answer can be read exactly and the checks
//! below have no tolerance: a result passes only if it holds exactly.
//!
//! - [`certify_basis`]: whether a basis statement is an optimal basis of an LP. It recomputes the
//!   basic values `x_B = B⁻¹(−N·x_N)` and the duals `y = B⁻ᵀ·c_B` exactly and checks the basic
//!   values against their bounds and the reduced costs' signs, the basis-verification step of
//!   Applegate, Cook, Dash and Espinoza (2007), *Exact solutions to linear programming problems*.
//! - [`check_point`]: whether a point satisfies every bound, row and integrality requirement of a
//!   model exactly, and its exact objective. For a MILP this checks the point, not that it is
//!   optimal.
//!
//! Both are off the solve path and cost what exact arithmetic costs: [`certify_basis`] runs two
//! dense rational eliminations on the `m × m` basis, so it is for models with up to a few hundred
//! rows. A solve under presolve holds its basis for the reduced model; certify a solve run with
//! presolve off.

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::lp::solution::BasisStatus;
use crate::model::{Model, Sense};

/// The exact value of a finite `f64`.
fn exact(v: f64) -> BigRational {
    BigRational::from_float(v).expect("a finite f64 is a rational")
}

/// `v`, rounded to the nearest `f64` for a message.
fn approx(v: &BigRational) -> f64 {
    v.to_f64().unwrap_or(f64::NAN)
}

/// Whether `basis` is an optimal basis of `lp`, checked exactly. `basis` holds one status per
/// structural column and then one per row's logical, as [`Solution::var_status`] does, with the
/// row logical `s_i = a_i·x` boxed by the row's sides.
///
/// # Errors
/// The first condition that fails, named: the basis has the wrong length or size, it is
/// singular, a nonbasic variable sits at an infinite bound, a basic variable lies outside its
/// bounds, or a nonbasic variable's reduced cost has the sign that would improve the objective.
///
/// [`Solution::var_status`]: crate::lp::solution::Solution::var_status
pub fn certify_basis(lp: &Model, basis: &[BasisStatus]) -> Result<(), String> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    if basis.len() != n + m {
        return Err(format!(
            "the basis has {} statuses; the model has {} columns and {} rows",
            basis.len(),
            n,
            m
        ));
    }
    let basic: Vec<usize> = (0..n + m)
        .filter(|&k| basis[k] == BasisStatus::Basic)
        .collect();
    if basic.len() != m {
        return Err(format!(
            "the basis has {} basic variables; it needs one per row, {m}",
            basic.len()
        ));
    }
    let name = |k: usize| -> String {
        if k < n {
            format!("column {}", lp.col_names.get(k).map_or("?", String::as_str))
        } else {
            format!(
                "the logical of row {}",
                lp.row_names.get(k - n).map_or("?", String::as_str)
            )
        }
    };
    let bounds = |k: usize| -> (f64, f64) {
        if k < n {
            (lp.col_lower[k], lp.col_upper[k])
        } else {
            (lp.row_lower[k - n], lp.row_upper[k - n])
        }
    };

    // The nonbasic values, and the right-hand side −N·x_N of `A x − s = 0`.
    let mut rhs = vec![BigRational::zero(); m];
    for k in (0..n + m).filter(|&k| basis[k] != BasisStatus::Basic) {
        let (lo, hi) = bounds(k);
        let value = match basis[k] {
            BasisStatus::NonbasicLower if lo.is_finite() => exact(lo),
            BasisStatus::NonbasicUpper if hi.is_finite() => exact(hi),
            BasisStatus::NonbasicFree => BigRational::zero(),
            _ => return Err(format!("{} is nonbasic at an infinite bound", name(k))),
        };
        if value.is_zero() {
            continue;
        }
        if k < n {
            for e in lp.col_ptr[k]..lp.col_ptr[k + 1] {
                rhs[lp.row_idx[e]] -= exact(lp.val[e]) * &value;
            }
        } else {
            rhs[k - n] += &value;
        }
    }

    // The basis matrix, column by column: a structural's column of `A`, a logical's `−e_i`.
    let mut b = vec![vec![BigRational::zero(); m]; m];
    for (c, &k) in basic.iter().enumerate() {
        if k < n {
            for e in lp.col_ptr[k]..lp.col_ptr[k + 1] {
                b[lp.row_idx[e]][c] = exact(lp.val[e]);
            }
        } else {
            b[k - n][c] = -BigRational::one();
        }
    }

    let x_basic = solve(b.clone(), rhs).ok_or("the basis is singular")?;
    for (c, &k) in basic.iter().enumerate() {
        let (lo, hi) = bounds(k);
        let v = &x_basic[c];
        if (lo.is_finite() && *v < exact(lo)) || (hi.is_finite() && *v > exact(hi)) {
            return Err(format!(
                "{} is basic at {} outside its bounds [{lo}, {hi}]",
                name(k),
                approx(v)
            ));
        }
    }

    // The duals: Bᵀ y = c_B, with the costs of a minimization (a maximization's negated) and a
    // logical's cost 0.
    let sign = if lp.sense == Sense::Maximize {
        -BigRational::one()
    } else {
        BigRational::one()
    };
    let cost = |k: usize| -> BigRational {
        if k < n {
            &sign * exact(lp.obj[k])
        } else {
            BigRational::zero()
        }
    };
    let mut bt = vec![vec![BigRational::zero(); m]; m];
    for (i, row) in b.iter().enumerate() {
        for (c, v) in row.iter().enumerate() {
            bt[c][i] = v.clone();
        }
    }
    let c_basic: Vec<BigRational> = basic.iter().map(|&k| cost(k)).collect();
    let y = solve(bt, c_basic).ok_or("the basis is singular")?;

    // The reduced costs of the nonbasic variables against their positions.
    for k in (0..n + m).filter(|&k| basis[k] != BasisStatus::Basic) {
        let (lo, hi) = bounds(k);
        if lo == hi {
            continue; // a fixed variable has no sign condition
        }
        let d = if k < n {
            let mut d = cost(k);
            for e in lp.col_ptr[k]..lp.col_ptr[k + 1] {
                d -= exact(lp.val[e]) * &y[lp.row_idx[e]];
            }
            d
        } else {
            y[k - n].clone()
        };
        let wrong = match basis[k] {
            BasisStatus::NonbasicLower => d.is_negative(),
            BasisStatus::NonbasicUpper => d.is_positive(),
            BasisStatus::NonbasicFree => !d.is_zero(),
            BasisStatus::Basic => false,
        };
        if wrong {
            let at = match basis[k] {
                BasisStatus::NonbasicLower => "its lower bound",
                BasisStatus::NonbasicUpper => "its upper bound",
                _ => "zero, free,",
            };
            return Err(format!(
                "{} at {at} has reduced cost {}, which improves the objective",
                name(k),
                approx(&d)
            ));
        }
    }
    Ok(())
}

/// Solve `a z = rhs` exactly by Gaussian elimination; `None` when `a` is singular.
fn solve(mut a: Vec<Vec<BigRational>>, mut rhs: Vec<BigRational>) -> Option<Vec<BigRational>> {
    let m = rhs.len();
    for col in 0..m {
        let pivot = (col..m).find(|&r| !a[r][col].is_zero())?;
        a.swap(col, pivot);
        rhs.swap(col, pivot);
        let inv = a[col][col].recip();
        let (upper, lower) = a.split_at_mut(col + 1);
        let pivot_row = &upper[col];
        for (offset, row) in lower.iter_mut().enumerate() {
            if row[col].is_zero() {
                continue;
            }
            let f = &row[col] * &inv;
            for (v, p) in row[col..].iter_mut().zip(&pivot_row[col..]) {
                *v -= &f * p;
            }
            let sub = &f * &rhs[col];
            rhs[col + 1 + offset] -= sub;
        }
    }
    let mut z = vec![BigRational::zero(); m];
    for r in (0..m).rev() {
        let mut acc = rhs[r].clone();
        for c in r + 1..m {
            acc -= &a[r][c] * &z[c];
        }
        z[r] = acc / &a[r][r];
    }
    Some(z)
}

/// A point that satisfies its model exactly, with its objective.
#[derive(Debug, Clone, PartialEq)]
pub struct ExactPoint {
    /// The objective in the model's sense, the constant included, rounded to the nearest `f64`.
    pub objective: f64,
    /// The same objective exactly, as `numerator/denominator` in lowest terms.
    pub objective_exact: String,
}

/// Whether `x` satisfies every column bound, every row and every integrality requirement of `lp`
/// exactly, and its exact objective.
///
/// # Errors
/// The first requirement `x` breaks, named, however small the violation: a value of the wrong
/// length or not finite, a column outside its bounds, an integer column with a fractional
/// value, or a row whose activity lies outside its sides.
pub fn check_point(lp: &Model, x: &[f64]) -> Result<ExactPoint, String> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    if x.len() != n {
        return Err(format!(
            "the point has {} values; the model has {n} columns",
            x.len()
        ));
    }
    let col = |j: usize| lp.col_names.get(j).map_or("?", String::as_str).to_owned();
    let mut objective = exact(lp.obj_offset);
    let mut activity = vec![BigRational::zero(); m];
    for (j, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("column {} has the value {v}", col(j)));
        }
        let q = exact(v);
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        if (lo.is_finite() && q < exact(lo)) || (hi.is_finite() && q > exact(hi)) {
            return Err(format!(
                "column {} = {v} is outside its bounds [{lo}, {hi}]",
                col(j)
            ));
        }
        if lp.is_integer(j) && !q.is_integer() {
            return Err(format!(
                "integer column {} has the fractional value {v}",
                col(j)
            ));
        }
        objective += exact(lp.obj[j]) * &q;
        for e in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            activity[lp.row_idx[e]] += exact(lp.val[e]) * &q;
        }
    }
    for (i, a) in activity.iter().enumerate() {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        if (lo.is_finite() && *a < exact(lo)) || (hi.is_finite() && *a > exact(hi)) {
            return Err(format!(
                "row {} has activity {} outside its sides [{lo}, {hi}]",
                lp.row_names.get(i).map_or("?", String::as_str),
                approx(a)
            ));
        }
    }
    let reduced = objective.reduced();
    let value = approx(&reduced);
    let (top, bottom) = reduced.into_raw();
    Ok(ExactPoint {
        objective: value,
        objective_exact: format!("{top}/{bottom}"),
    })
}

/// `n` as a rational, for the tests.
#[cfg(test)]
fn int(n: i64) -> BigRational {
    BigRational::from_integer(num_bigint::BigInt::from(n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::simplex::{Options, PresolveMode, solve as lp_solve};
    use crate::lp::solution::Status;
    use crate::model::mps::parse_mps;
    use crate::model::{ModelBuilder, VarType};

    fn fixture(name: &str) -> Model {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        parse_mps(&std::fs::read_to_string(path).expect("fixture")).expect("parses")
    }

    #[test]
    fn the_optimal_basis_of_a_netlib_model_is_certified() {
        for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
            let lp = fixture(name);
            let opts = Options {
                presolve: PresolveMode::Off,
                ..Options::default()
            };
            let sol = lp_solve(&lp, &opts);
            assert_eq!(sol.status, Status::Optimal, "{name}");
            assert_eq!(certify_basis(&lp, &sol.var_status), Ok(()), "{name}");
        }
    }

    /// `min x + 2y` subject to `x + y ≥ 1`, `x, y ∈ [0, 1]`: the optimum is `x = 1`, `y = 0`.
    fn small() -> Model {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 2.0, 0.0, 1.0);
        b.add_constraint("c", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        b.build().unwrap()
    }

    #[test]
    fn a_basis_off_the_optimum_fails_on_the_condition_it_breaks() {
        use BasisStatus::{Basic, NonbasicLower, NonbasicUpper};
        let lp = small();
        assert_eq!(
            certify_basis(&lp, &[Basic, NonbasicLower, NonbasicLower]),
            Ok(())
        );
        // y basic, x at 0: feasible (y = 1), but x's reduced cost 1 − 2 = −1 improves.
        let err = certify_basis(&lp, &[NonbasicLower, Basic, NonbasicLower]).unwrap_err();
        assert!(
            err.contains("column x at its lower bound has reduced cost -1"),
            "{err}"
        );
        // x basic with y at its upper bound: x = 0 is in its box, but y's reduced cost 2 − 1 = 1
        // at the upper bound improves when y moves down.
        let err = certify_basis(&lp, &[Basic, NonbasicUpper, NonbasicLower]).unwrap_err();
        assert!(
            err.contains("column y at its upper bound has reduced cost 1"),
            "{err}"
        );
        // The row's logical basic with both columns at 0: s = 0 is below the row's side 1.
        let err = certify_basis(&lp, &[NonbasicLower, NonbasicLower, Basic]).unwrap_err();
        assert!(
            err.contains("the logical of row c is basic at 0 outside"),
            "{err}"
        );
        let err = certify_basis(&lp, &[Basic, Basic, NonbasicLower]).unwrap_err();
        assert!(err.contains("2 basic variables"), "{err}");
    }

    #[test]
    fn a_point_is_checked_exactly() {
        let mut lp = small();
        // Inside every tolerance, outside the row by 1e-12.
        let err = check_point(&lp, &[1.0 - 1e-12, 0.0]).unwrap_err();
        assert!(err.contains("row c has activity"), "{err}");
        let ok = check_point(&lp, &[1.0, 0.0]).expect("feasible");
        assert_eq!((ok.objective, ok.objective_exact.as_str()), (1.0, "1/1"));
        // An objective no f64 sum gets exactly: 0.1 + 2·0.9.
        let ok = check_point(&lp, &[0.1, 0.9]).expect("feasible");
        let (top, bottom) = (exact(0.1) + int(2) * exact(0.9)).reduced().into_raw();
        assert_eq!(ok.objective_exact, format!("{top}/{bottom}"));
        lp.col_type = vec![VarType::Integer, VarType::Continuous];
        let err = check_point(&lp, &[0.5, 0.5]).unwrap_err();
        assert!(
            err.contains("integer column x has the fractional value 0.5"),
            "{err}"
        );
    }
}
