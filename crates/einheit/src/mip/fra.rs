//! **Feasible rounding** (Neumann, Stein & Sudermann-Merx 2019, *Granularity in nonlinear
//! mixed-integer optimization*, and the MILP method of the same authors): one LP over the
//! enlarged inner parallel set of the relaxation, whose optimum rounds to a feasible point by
//! construction.
//!
//! Rounding an integer column moves it by at most ½, so a row's activity moves by at most half the
//! ℓ₁ norm of its integer coefficients, `½‖β_i‖₁`. Shrinking every row side by that much leaves
//! the **inner parallel set**: every rounding of a point inside it is feasible. Shrinking the
//! relaxation as given rarely leaves anything (a binary's box shrinks to `{½}`), so the set is
//! first enlarged in ways that admit no new integer point: each integer bound by `δ < 1`, and the
//! side of a row whose columns and coefficients are all integral up to the next multiple of the
//! coefficients' gcd `ω_i`, plus `δω_i`. The set the LP optimizes over is then
//!
//! `L_i' = ⌈L_i⌉_ω − δω_i + ½‖β_i‖₁ ≤ a_iᵀx ≤ ⌊U_i⌋_ω + δω_i − ½‖β_i‖₁ = U_i'`,
//! `y_l + ½ − δ ≤ y ≤ y_u − ½ + δ`,
//!
//! with `ω_i = 0` on a row that cannot be enlarged. The model is **granular** when that set is
//! nonempty. An equality row over two integer columns, or over an integer and a continuous one,
//! is shrunk from both sides past itself, so the set is empty and the heuristic refuses without
//! an LP.
//!
//! The LP keeps the relaxation's matrix and objective and changes only sides and bounds, so it is
//! a warm dual reoptimization from the root's basis. Its optimum's integer columns are rounded;
//! the caller sets the continuous columns by an LP with the integers fixed and verifies the point
//! on the model, as it does for every heuristic.

use crate::lp::solution::BasisStatus;
use crate::lp::{Model, Options as LpOptions, Status as LpStatus, WarmStart, reoptimize};

/// The enlargement `δ` of the integer bounds and the integral rows' sides. Below 1, so no new
/// integer point is admitted; the margin `1 − δ` absorbs an LP point's infeasibility up to the
/// LP's tolerance. The source's value.
pub const DELTA: f64 = 1.0 - 1e-4;

/// The largest coefficient magnitude a row's gcd is taken over: integers of this size are exact
/// in `f64`.
const GCD_MAX: f64 = (1u64 << 40) as f64;

/// Why a feasible rounding ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FraStop {
    /// It did not run.
    #[default]
    NotRun,
    /// A row's shrunk sides cross, an equality over integer columns among them: the set is empty
    /// and no LP was solved.
    Empty,
    /// The LP over the set proved it empty: the model is not granular at the root.
    LpInfeasible,
    /// The LP ended without an optimum: its iteration bound or the time limit.
    LpUnfinished,
    /// The optimum was rounded: a candidate for the caller to complete and verify.
    Rounded,
}

impl FraStop {
    /// The token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            FraStop::NotRun => "not-run",
            FraStop::Empty => "empty",
            FraStop::LpInfeasible => "lp-infeasible",
            FraStop::LpUnfinished => "lp-unfinished",
            FraStop::Rounded => "rounded",
        }
    }
}

/// What one feasible rounding did.
#[derive(Debug, Default)]
pub struct FraOutcome {
    /// Why it ended.
    pub stop: FraStop,
    /// Simplex iterations of its LP.
    pub lp_iters: u64,
    /// The rounded point, its integer columns integral; not yet completed or verified.
    pub point: Option<Vec<f64>>,
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The gcd of row `i`'s coefficients when every column of the row is integer and every
/// coefficient an integer, `None` otherwise.
fn row_gcd(model: &Model, cols: &[(usize, f64)]) -> Option<f64> {
    let mut g = 0u64;
    for &(j, a) in cols {
        if !model.is_integer(j) || a.fract() != 0.0 || a.abs() > GCD_MAX {
            return None;
        }
        g = gcd(g, a.abs() as u64);
    }
    (g > 0).then_some(g as f64)
}

/// `model`'s rows as `(column, coefficient)` lists.
fn row_lists(model: &Model) -> Vec<Vec<(usize, f64)>> {
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); model.num_rows()];
    for j in 0..model.num_cols() {
        for k in model.col_ptr[j]..model.col_ptr[j + 1] {
            if model.val[k] != 0.0 {
                rows[model.row_idx[k]].push((j, model.val[k]));
            }
        }
    }
    rows
}

/// Row `i`'s sides in the enlarged inner parallel set.
fn shrunk(model: &Model, i: usize, cols: &[(usize, f64)]) -> (f64, f64) {
    let half: f64 = 0.5
        * cols
            .iter()
            .filter(|&&(j, _)| model.is_integer(j))
            .map(|&(_, a)| a.abs())
            .sum::<f64>();
    let omega = row_gcd(model, cols);
    let (lo, hi) = (model.row_lower[i], model.row_upper[i]);
    let new_hi = if !hi.is_finite() {
        hi
    } else if let Some(w) = omega {
        w * (hi / w + 1e-9).floor() + DELTA * w - half
    } else {
        hi - half
    };
    let new_lo = if !lo.is_finite() {
        lo
    } else if let Some(w) = omega {
        w * (lo / w - 1e-9).ceil() - DELTA * w + half
    } else {
        lo + half
    };
    (new_lo, new_hi)
}

/// The rows whose shrunk sides cross: each empties the inner parallel set on its own.
#[must_use]
pub fn crossed_rows(model: &Model) -> Vec<usize> {
    row_lists(model)
        .iter()
        .enumerate()
        .filter(|(i, cols)| {
            let (lo, hi) = shrunk(model, *i, cols);
            lo > hi
        })
        .map(|(i, _)| i)
        .collect()
}

/// The enlarged inner parallel set of `model` as a model of the same shape: the same matrix and
/// objective, the sides and integer bounds moved as the module describes. `None` when a row's
/// sides cross, which empties the set.
#[must_use]
pub fn inner_parallel(model: &Model) -> Option<Model> {
    let n = model.num_cols();
    let rows = row_lists(model);
    let mut ips = model.clone();
    for (i, cols) in rows.iter().enumerate() {
        let (new_lo, new_hi) = shrunk(model, i, cols);
        if new_lo > new_hi {
            return None;
        }
        ips.row_lower[i] = new_lo;
        ips.row_upper[i] = new_hi;
    }
    for j in 0..n {
        if model.is_integer(j) {
            if model.col_lower[j].is_finite() {
                ips.col_lower[j] = model.col_lower[j] + 0.5 - DELTA;
            }
            if model.col_upper[j].is_finite() {
                ips.col_upper[j] = model.col_upper[j] - 0.5 + DELTA;
            }
        }
    }
    Some(ips)
}

/// Feasible rounding on `model` from its optimal basis `basis`: the LP over the enlarged inner
/// parallel set, warm from that basis under `lp_opts` (its time and iteration bounds included),
/// and its optimum's integer columns rounded to the nearest integer inside their bounds.
#[must_use]
pub fn feasible_rounding(model: &Model, basis: &[BasisStatus], lp_opts: &LpOptions) -> FraOutcome {
    let mut out = FraOutcome::default();
    let Some(ips) = inner_parallel(model) else {
        out.stop = FraStop::Empty;
        return out;
    };
    let warm = WarmStart {
        basis,
        bound_changes: &[],
    };
    let sol = reoptimize(&ips, &warm, lp_opts);
    out.lp_iters = sol.iters;
    match sol.status {
        LpStatus::Optimal => {}
        LpStatus::Infeasible => {
            out.stop = FraStop::LpInfeasible;
            return out;
        }
        LpStatus::Unbounded | LpStatus::IterationLimit => {
            out.stop = FraStop::LpUnfinished;
            return out;
        }
    }
    let n = model.num_cols();
    let point: Vec<f64> = (0..n)
        .map(|j| {
            let v = sol.x[j];
            if model.is_integer(j) {
                v.round().clamp(model.col_lower[j], model.col_upper[j])
            } else {
                v
            }
        })
        .collect();
    out.stop = FraStop::Rounded;
    out.point = Some(point);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Sense, VarType, solve as lp_solve};
    use crate::mip::incumbent;
    use crate::model::ModelBuilder;

    fn rounded(lp: &Model) -> FraOutcome {
        let opts = crate::mip::Options::default().lp;
        let root = lp_solve(lp, &opts);
        assert_eq!(root.status, LpStatus::Optimal);
        feasible_rounding(lp, &root.var_status, &opts)
    }

    /// The source's knapsack: max Σ c·y subject to Σ y ≤ m/2 over m binaries is granular for every
    /// m. The row is all-integer with gcd 1, so its side rises to ⌊m/2⌋ + δ before it shrinks by
    /// m/2, and the bounds widen to [−½ + 10⁻⁴, 1½ − 10⁻⁴]; the LP's optimum rounds to a point
    /// that verifies.
    #[test]
    fn the_cardinality_knapsack_rounds_feasibly() {
        for m in [2usize, 5, 8, 13] {
            let mut b = ModelBuilder::new();
            let cols: Vec<_> = (0..m)
                .map(|j| b.add_var(format!("y{j}"), (j % 4 + 1) as f64, 0.0, 1.0))
                .collect();
            let row: Vec<_> = cols.iter().map(|&c| (c, 1.0)).collect();
            b.add_constraint("card", &row, f64::NEG_INFINITY, (m / 2) as f64);
            let mut lp = b.build().unwrap();
            lp.sense = Sense::Maximize;
            lp.col_type = vec![VarType::Binary; m];
            let out = rounded(&lp);
            assert_eq!(out.stop, FraStop::Rounded, "m = {m}");
            let p = out.point.expect("a rounded point");
            assert!(
                incumbent::verify(&lp, &p, 1e-6, 1e-6).is_some(),
                "m = {m}: {p:?}"
            );
        }
    }

    /// Every rounding of the LP's point verifies, on random granular models: rows over general
    /// integers in [0, 9] and a continuous column, with sides loose enough for the shrink.
    #[test]
    fn every_rounding_verifies_on_random_granular_models() {
        let mut seed = 0x3162u64;
        let mut next = move |k: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % k
        };
        let mut rounded_points = 0;
        for _ in 0..200 {
            let (n, m) = (2 + next(5) as usize, 1 + next(4) as usize);
            let mut b = ModelBuilder::new();
            let cols: Vec<_> = (0..n)
                .map(|j| b.add_var(format!("y{j}"), next(9) as f64 - 4.0, 0.0, 9.0))
                .collect();
            let x = b.add_var("x", 1.0, 0.0, 20.0);
            for r in 0..m {
                let mut row: Vec<_> = cols.iter().map(|&c| (c, next(7) as f64 - 3.0)).collect();
                row.push((x, -1.0));
                // The point y = 4, x = 0 sits 6 + ½‖β‖₁ inside the side.
                let at: f64 = row.iter().take(n).map(|&(_, a)| 4.0 * a).sum();
                let slack = 6.0 + 0.5 * row.iter().take(n).map(|&(_, a)| a.abs()).sum::<f64>();
                b.add_constraint(format!("r{r}"), &row, f64::NEG_INFINITY, at + slack);
            }
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Integer; n];
            lp.col_type.push(VarType::Continuous);
            let out = rounded(&lp);
            assert_eq!(out.stop, FraStop::Rounded);
            let p = out.point.expect("a rounded point");
            assert!(incumbent::verify(&lp, &p, 1e-6, 1e-6).is_some(), "{p:?}");
            rounded_points += 1;
        }
        assert_eq!(rounded_points, 200);
    }

    /// y1 + y2 = 1 over binaries: shrunk from both sides, the row's sides cross (1 − δ + 1 above
    /// δ), so the set is empty and no LP runs.
    #[test]
    fn an_equality_over_two_integer_columns_empties_the_set() {
        let mut b = ModelBuilder::new();
        let y1 = b.add_var("y1", 1.0, 0.0, 1.0);
        let y2 = b.add_var("y2", 2.0, 0.0, 1.0);
        b.add_constraint("eq", &[(y1, 1.0), (y2, 1.0)], 1.0, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        assert!(inner_parallel(&lp).is_none());
        let out = rounded(&lp);
        assert_eq!((out.stop, out.lp_iters), (FraStop::Empty, 0));
    }
}
