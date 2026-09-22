//! [`good_lp`] solver backend — solve a [`good_lp`] model with *lp einheit*.
//!
//! # Bridge mechanism
//!
//! `good_lp` restricts internal fields (`UnsolvedProblem`, `Expression`) to
//! `pub(crate)`, so only solvers compiled inside the `good_lp` crate can access
//! them directly. We work around this by using `good_lp`'s `lp-solvers` feature:
//! the [`good_lp::LpSolver`] adaptor serializes the model to LP-format text (via
//! the `lp-solvers` crate's `LpProblem::to_lp_file_format`), and we capture that
//! text, parse it with [`einheit::lp::lp_format::parse_lp`], and solve — the
//! same text-bridge pattern the Python backends (Pyomo, PuLP) use via MPS.
//!
//! # Scope
//!
//! This backend is **LP-only**: it solves the continuous relaxation. Integer
//! variables are silently relaxed (bound-only; integrality is dropped), matching
//! the MPS and LP format readers' behaviour. Full MIP support lives in the
//! branch-and-bound layer (future milestone).
//!
//! # Usage
//!
//! ```no_run
//! # #[cfg(feature = "good_lp")]
//! # {
//! use einheit_good_lp::einheit;
//! use good_lp::{variables, variable, SolverModel, Solution};
//!
//! variables! {
//!     vars:
//!         0 <= x <= 4;
//!         0 <= y <= 4;
//! }
//! let solution = vars
//!     .maximise(x + y)
//!     .using(einheit)
//!     .with((x + y) << 6.)
//!     .solve()
//!     .unwrap();
//!
//! assert!((solution.value(x) + solution.value(y) - 6.).abs() < 1e-6);
//! # }
//! ```
//!
//! The integration is on by default; there is no feature to enable.
//!
//! ```toml
//! [dependencies]
//! einheit-good-lp = "0.3"
//! good_lp = "1"
//! ```

#![cfg(feature = "good_lp")]

use einheit::lp::lp_format::parse_lp;
use einheit::lp::simplex::{Options, solve as lp_solve};
use einheit::lp::solution::Status;
use good_lp::solvers::SolverModel;
use good_lp::solvers::lp_solvers::LpSolver;
use good_lp::variable::UnsolvedProblem;
use lp_solvers::lp_format::LpProblem;
use lp_solvers::solvers::{Solution as LpSolversSolution, SolverTrait};
use std::collections::HashMap;

// ──────────────────────────────────────────────────────────────────────────────
// Bridge solver: receives an lp-solvers Problem, formats it to LP text, parses
// it with our reader, solves it, and returns the result.
// ──────────────────────────────────────────────────────────────────────────────

/// Internal "solver" that intercepts the lp-solvers `Problem`, formats it to LP
/// format text, and hands it to *lp einheit*.
///
/// This struct is the bridge between `good_lp`'s LP-format serialization layer
/// and our solver. Users never interact with it directly — they use [`einheit()`].
/// It is `pub` only because [`EinheitModel`] is `pub` and its type parameter
/// leaks into the public API; it carries no observable state.
#[derive(Clone, Default)]
pub struct EinheitBridge;

impl SolverTrait for EinheitBridge {
    fn run<'a, P: LpProblem<'a>>(&self, problem: &'a P) -> Result<LpSolversSolution, String> {
        // Serialize to LP format text — the only data extraction path available
        // from outside good_lp's crate.
        let lp_text = format!("{}", problem.display_lp());

        // Parse with our LP-format reader.  Parse errors become solver errors.
        let lp = parse_lp(&lp_text).map_err(|e| {
            format!(
                "einheit: LP-format parse error{}: {}",
                e.line.map(|l| format!(" at line {l}")).unwrap_or_default(),
                e.message
            )
        })?;

        // Collect variable names in order so we can build the result map.
        let col_names = lp.col_names.clone();

        let sol = lp_solve(&lp, &Options::default());

        match sol.status {
            Status::Optimal => {
                let mut results = HashMap::with_capacity(col_names.len());
                for (name, &val) in col_names.iter().zip(sol.x.iter()) {
                    results.insert(name.clone(), val as f32);
                }
                Ok(LpSolversSolution {
                    status: lp_solvers::solvers::Status::Optimal,
                    results,
                })
            }
            Status::Infeasible => Ok(LpSolversSolution {
                status: lp_solvers::solvers::Status::Infeasible,
                results: HashMap::new(),
            }),
            Status::Unbounded => Ok(LpSolversSolution {
                status: lp_solvers::solvers::Status::Unbounded,
                results: HashMap::new(),
            }),
            Status::IterationLimit => {
                Err("einheit: iteration limit reached before optimality".into())
            }
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Public entry point: `einheit` — the good_lp Solver function.
// ──────────────────────────────────────────────────────────────────────────────

/// The *lp einheit* solver for `good_lp`.
///
/// Pass this to [`good_lp::variable::UnsolvedProblem::using`] to solve a model
/// with Einheit's primal simplex. The solver routes the model through
/// `good_lp`'s LP-format serialization layer (`lp-solvers`) and parses it back
/// with Einheit's LP-format reader, so the full `good_lp` modeling API is
/// available (variables, objective, constraints, equality, bounds).
///
/// Integer variables are **relaxed to continuous** (bounds honored, integrality
/// dropped), consistent with the LP readers' behaviour. This matches the Python
/// backends (Pyomo, PuLP) which also pass the LP relaxation through einheit.
///
/// # Example
///
/// ```no_run
/// use einheit_good_lp::einheit;
/// use good_lp::{variables, variable, SolverModel, Solution};
///
/// variables! { vars: 0 <= x <= 10; 0 <= y <= 10; }
/// let sol = vars.minimise(x + 2. * y)
///               .using(einheit)
///               .with(x + y >> 4.)
///               .solve()
///               .unwrap();
/// assert!((sol.value(x) - 4.).abs() < 1e-6);
/// ```
pub fn einheit(problem: UnsolvedProblem) -> EinheitModel {
    // Delegate to good_lp's LpSolver adaptor, which builds an lp-solvers Problem
    // in its create_model call.  EinheitBridge intercepts that Problem at solve().
    problem.using(LpSolver(EinheitBridge))
}

// ──────────────────────────────────────────────────────────────────────────────
// Type aliases for the good_lp model and solution types produced by LpSolver.
// ──────────────────────────────────────────────────────────────────────────────

/// The *lp einheit* problem model.
///
/// Produced by [`einheit()`]; use the [`SolverModel`] methods to add constraints
/// and call [`.solve()`](SolverModel::solve) to run the simplex.
pub type EinheitModel = good_lp::solvers::lp_solvers::Model<EinheitBridge>;

/// A solution produced by the *lp einheit* backend.
pub type EinheitSolution = <EinheitModel as SolverModel>::Solution;

// ──────────────────────────────────────────────────────────────────────────────
// Tests
// ──────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::einheit;
    use good_lp::{Solution, SolverModel, constraint, variables};

    // Simple LP: maximise x + y s.t. x + y <= 6, 0 <= x <= 4, 0 <= y <= 4.
    // Optimum: obj = 6 (e.g. x=4, y=2 or x=2, y=4).
    #[test]
    fn maximise_bounded() {
        variables! {
            vars:
                0 <= x <= 4;
                0 <= y <= 4;
        }
        let sol = vars
            .maximise(x + y)
            .using(einheit)
            .with(constraint!(x + y <= 6))
            .solve()
            .unwrap();
        let total = sol.value(x) + sol.value(y);
        assert!((total - 6.).abs() < 1e-4, "expected obj≈6, got {total}");
    }

    // Minimisation with a >= constraint.
    // minimise x + 2y s.t. x + y >= 4, x, y >= 0.
    // Optimum: x=4, y=0, obj=4.
    #[test]
    fn minimise_with_geq() {
        variables! {
            vars:
                0 <= x;
                0 <= y;
        }
        let sol = vars
            .minimise(x + 2. * y)
            .using(einheit)
            .with(constraint!(x + y >= 4))
            .solve()
            .unwrap();
        // x + y = 4 at optimum; with min(x + 2y), y=0, x=4.
        let obj = sol.value(x) + 2. * sol.value(y);
        assert!((obj - 4.).abs() < 1e-4, "expected obj≈4, got {obj}");
    }

    // Equality constraint.
    // minimise x s.t. x + y = 3, 0 <= x <= 5, 0 <= y <= 5.
    // Optimum: x=0, y=3, obj=0.
    #[test]
    fn equality_constraint() {
        variables! {
            vars:
                0 <= x <= 5;
                0 <= y <= 5;
        }
        let sol = vars
            .minimise(x)
            .using(einheit)
            .with(constraint!(x + y == 3))
            .solve()
            .unwrap();
        assert!(
            sol.value(x).abs() < 1e-4,
            "expected x≈0, got {}",
            sol.value(x)
        );
        assert!(
            (sol.value(y) - 3.).abs() < 1e-4,
            "expected y≈3, got {}",
            sol.value(y)
        );
    }

    // Infeasible model: variable bounded [0, 3] but constrained >= 5.
    #[test]
    fn infeasible() {
        variables! { vars: 0 <= x <= 3; }
        let result = vars
            .minimise(x)
            .using(einheit)
            .with(constraint!(x >= 5))
            .solve();
        assert!(result.is_err(), "expected Err for infeasible model, got Ok");
    }

    // Unbounded model: maximise x with x >= 0 and no upper bound.
    // The objective grows without limit, so the solver must report Unbounded and the
    // good_lp adaptor must surface it as Err (no finite optimal solution exists).
    #[test]
    fn unbounded() {
        variables! { vars: 0 <= x; }
        let result = vars.maximise(x).using(einheit).solve();
        assert!(result.is_err(), "expected Err for unbounded model, got Ok");
    }
}

/// The README's examples, compiled and run as doctests.
///
/// A README is the first code a crates.io visitor sees and the last thing anything checks — it is
/// not compiled, so it can drift from the API for an entire release with nothing noticing. This
/// makes `cargo test` compile and run every ```rust block in it. `cfg(doctest)` keeps the file
/// out of the rendered documentation, where the crate's own docs already say all this.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
