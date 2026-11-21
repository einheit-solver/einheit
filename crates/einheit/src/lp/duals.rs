//! The duals of an optimal LP solve in the model's own rows and columns: one dual per row and one
//! reduced cost per column, for `--solution-file`'s JSON.
//!
//! A solve on the model as given holds them at its optimal basis. A solve under presolve holds them
//! for the reduced model only, and postsolve lifts the primal point but not the duals. For that
//! case the duals are recovered on the model as given: a basis is guessed from the lifted point
//! (the variables farthest from their bounds are basic, the others sit at their nearer bound) and
//! the simplex re-solves from it with presolve off. A point that is optimal makes that guess
//! nearly optimal, so the re-solve is short; whatever basis it ends on, its duals are optimal, and
//! every optimal dual is complementary to every optimal primal point, so the reported point keeps
//! its value.

use crate::lp::simplex::{Options, PresolveMode, WarmStart, reoptimize};
use crate::lp::solution::{BasisStatus, Solution, Status};
use crate::model::Model;

/// One dual per row and one reduced cost per column, in the model's objective sense:
/// `reduced_costs[j] = c[j] − Σᵢ a[i][j]·rows[i]`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Duals {
    /// The row duals.
    pub(crate) rows: Vec<f64>,
    /// The column reduced costs.
    pub(crate) reduced_costs: Vec<f64>,
}

/// The duals of `sol`, an optimal solve of `lp`, or `None` when `sol` is not optimal or the duals
/// cannot be recovered. `on_model` says the solve ran on `lp` as given (no presolve), so its row
/// duals are `lp`'s; otherwise they are recovered with `opts`, presolve switched off.
pub(crate) fn of(lp: &Model, sol: &Solution, opts: &Options, on_model: bool) -> Option<Duals> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    if sol.status != Status::Optimal || sol.x.len() != n {
        return None;
    }
    let y = if on_model && sol.row_duals.len() == m {
        sol.row_duals.clone()
    } else {
        let basis = guess_basis(lp, &sol.x);
        let warm = WarmStart {
            basis: &basis,
            bound_changes: &[],
        };
        let opts = Options {
            presolve: PresolveMode::Off,
            ..opts.clone()
        };
        let again = reoptimize(lp, &warm, &opts);
        if again.status != Status::Optimal || again.row_duals.len() != m {
            return None;
        }
        again.row_duals
    };
    Some(model_sense(lp, y))
}

/// The duals with the reduced costs they give. The solver reports its row duals in the model's
/// objective sense already ([`Solution::row_duals`]), a maximization's included.
fn model_sense(lp: &Model, rows: Vec<f64>) -> Duals {
    let reduced_costs = (0..lp.num_cols())
        .map(|j| {
            let ay: f64 = (lp.col_ptr[j]..lp.col_ptr[j + 1])
                .map(|k| lp.val[k] * rows[lp.row_idx[k]])
                .sum();
            lp.obj[j] - ay
        })
        .collect();
    Duals {
        rows,
        reduced_costs,
    }
}

/// A basis statement for `x`: the `m` variables (structurals, then row logicals at the row
/// activity) farthest from their nearer bound are basic, every other variable sits at its nearer
/// bound, a free one at zero. A dependent choice is repaired by the simplex's factorization.
fn guess_basis(lp: &Model, x: &[f64]) -> Vec<BasisStatus> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let mut activity = vec![0.0; m];
    for (j, &xj) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            activity[lp.row_idx[k]] += lp.val[k] * xj;
        }
    }
    let mut status = vec![BasisStatus::NonbasicLower; n + m];
    let mut ranked: Vec<(f64, usize)> = Vec::with_capacity(n + m);
    let vars = (0..n)
        .map(|j| (x[j], lp.col_lower[j], lp.col_upper[j]))
        .chain((0..m).map(|i| (activity[i], lp.row_lower[i], lp.row_upper[i])));
    for (v, (value, lo, hi)) in vars.enumerate() {
        let (below, above) = (value - lo, hi - value);
        status[v] = match (lo.is_finite(), hi.is_finite()) {
            (false, false) => BasisStatus::NonbasicFree,
            (true, false) => BasisStatus::NonbasicLower,
            (false, true) => BasisStatus::NonbasicUpper,
            (true, true) if below <= above => BasisStatus::NonbasicLower,
            (true, true) => BasisStatus::NonbasicUpper,
        };
        if lo == hi {
            continue; // fixed: never basic by choice
        }
        let room = match (lo.is_finite(), hi.is_finite()) {
            (false, false) => f64::INFINITY,
            _ => below.min(above).max(0.0),
        };
        ranked.push((room, v));
    }
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut basic = 0;
    for &(_, v) in &ranked {
        if basic == m {
            break;
        }
        status[v] = BasisStatus::Basic;
        basic += 1;
    }
    // Too few candidates (many fixed variables): fill with row logicals, which keep the basis
    // nonsingular where they enter.
    for i in 0..m {
        if basic == m {
            break;
        }
        if status[n + i] != BasisStatus::Basic {
            status[n + i] = BasisStatus::Basic;
            basic += 1;
        }
    }
    status
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::simplex::solve;
    use crate::model::Sense;
    use crate::model::mps::parse_mps;

    fn fixture(name: &str) -> Model {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        parse_mps(&std::fs::read_to_string(path).expect("fixture")).expect("parses")
    }

    /// The largest violation of dual feasibility and complementary slackness of `d` against the
    /// optimal point `x`, relative to the size of the terms: a column strictly inside its bounds
    /// has a zero reduced cost, one at its lower bound a sign that keeps it there, and likewise a
    /// row's dual against its activity.
    fn worst_violation(lp: &Model, x: &[f64], d: &Duals) -> f64 {
        let min = if lp.sense == Sense::Maximize {
            -1.0
        } else {
            1.0
        };
        let tol = 1e-6;
        let mut worst = 0.0f64;
        let mut check = |value: f64, lo: f64, hi: f64, dual: f64| {
            let dual = min * dual;
            let scale = 1.0 + value.abs().max(lo.abs().min(1e9)).max(hi.abs().min(1e9));
            let at_lo = lo.is_finite() && (value - lo).abs() <= tol * scale;
            let at_hi = hi.is_finite() && (hi - value).abs() <= tol * scale;
            let v = match (at_lo, at_hi) {
                (true, true) => 0.0,
                (true, false) => (-dual).max(0.0),
                (false, true) => dual.max(0.0),
                (false, false) => dual.abs(),
            };
            worst = worst.max(v);
        };
        for (j, &xj) in x.iter().enumerate() {
            check(xj, lp.col_lower[j], lp.col_upper[j], d.reduced_costs[j]);
        }
        let mut activity = vec![0.0; lp.num_rows()];
        for (j, &xj) in x.iter().enumerate() {
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                activity[lp.row_idx[k]] += lp.val[k] * xj;
            }
        }
        for (i, &act) in activity.iter().enumerate() {
            // A row's dual prices its activity `a·x` as a reduced cost prices a column: at the
            // row's lower side a minimization's dual is non-negative, at its upper side
            // non-positive, and zero strictly between.
            check(act, lp.row_lower[i], lp.row_upper[i], d.rows[i]);
        }
        worst
    }

    #[test]
    fn the_duals_are_optimal_with_presolve_on_and_off() {
        for name in [
            "afiro.mps",
            "adlittle.mps",
            "25fv47.mps",
            "maximize.mps",
            "degen3.mps",
        ] {
            let lp = fixture(name);
            for presolve in [PresolveMode::Off, PresolveMode::On] {
                let opts = Options {
                    presolve,
                    ..Options::default()
                };
                let sol = solve(&lp, &opts);
                assert_eq!(sol.status, Status::Optimal, "{name}");
                let d = of(&lp, &sol, &opts, presolve == PresolveMode::Off).expect("duals");
                let worst = worst_violation(&lp, &sol.x, &d);
                assert!(
                    worst <= 1e-6,
                    "{name} presolve {presolve:?}: violation {worst:.3e}"
                );
            }
        }
    }

    #[test]
    fn without_presolve_they_are_the_simplexs_own() {
        let lp = fixture("afiro.mps");
        let opts = Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let sol = solve(&lp, &opts);
        let d = of(&lp, &sol, &opts, true).expect("duals");
        assert_eq!(d.rows, sol.row_duals);
    }

    #[test]
    fn a_solve_that_is_not_optimal_has_none() {
        let lp = fixture("afiro.mps");
        let opts = Options {
            max_iters: 1,
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let sol = solve(&lp, &opts);
        assert_ne!(sol.status, Status::Optimal);
        assert!(of(&lp, &sol, &opts, true).is_none());
    }
}
