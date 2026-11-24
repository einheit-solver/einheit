//! einheit, as the loops call it: a flat model solved to integrality by the MIP search, and its
//! linear relaxation solved by the LP solver with the row duals.
//!
//! - [`Engine::solve`] runs branch and bound on a flat model (indicator coupling on), with chosen
//!   columns pinned. A solve einheit stops short of a proof is an error, never an incumbent passed
//!   off as an optimum.
//! - [`Engine::relaxation`] solves the linear relaxation (every column continuous, indicators
//!   dropped) with presolve off, so the duals are the model's own rows', and returns one dual per
//!   row in the relaxation written as a **minimization**: at the optimum no column's reduced cost
//!   `c_j - Σ_r a_rj · y_r` can improve it.
//! - [`Relaxation`] keeps the last optimal basis, so a cut loop that appends rows re-solves warm:
//!   the previous basis with the new rows' logicals basic stays dual feasible, which is the start
//!   the dual simplex wants.

use crate::Status as Stop;
use crate::lp::simplex::{Options, PresolveMode, WarmStart, reoptimize, solve as solve_lp};
use crate::lp::{BasisStatus, Model, Sense, Status, VarType};
use crate::mip;

use super::{FlatModel, Row};

/// The options every solve of a form problem runs branch and bound with: the time limit, and
/// indicator coupling on.
///
/// With coupling on, an indicator side whose largest violation is finite over the bounds the
/// model's rows imply is coupled to its binary, so the relaxation holds what the big-M
/// formulation's would.
#[must_use]
pub fn mip_options(time_limit: Option<f64>) -> mip::Options {
    mip::Options {
        time_limit,
        indicator_coupling: true,
        ..mip::Options::default()
    }
}

/// How a solve ended, when it proved something.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// A proven optimum.
    Optimal,
    /// No feasible point.
    Infeasible,
    /// The objective is unbounded.
    Unbounded,
}

impl Outcome {
    /// The outcome's name: `optimal`, `infeasible` or `unbounded`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Outcome::Optimal => "optimal",
            Outcome::Infeasible => "infeasible",
            Outcome::Unbounded => "unbounded",
        }
    }
}

/// A solve's result: the outcome, and on an optimum the objective (offset included) and a value
/// per column.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    /// How it ended.
    pub outcome: Outcome,
    /// The objective in the model's sense; `None` unless optimal.
    pub objective: Option<f64>,
    /// One value per column; empty unless optimal.
    pub x: Vec<f64>,
}

impl Point {
    fn without(outcome: Outcome) -> Self {
        Point {
            outcome,
            objective: None,
            x: Vec::new(),
        }
    }
}

/// einheit stopped without proving anything (a time limit, say): how it stopped, and the
/// sentence that says so.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stopped {
    /// How the solve ended: a limit, a stop, or [`Stop::Unknown`] when the model did not build.
    pub status: Stop,
    /// What happened, in one sentence.
    pub message: String,
}

impl Stopped {
    fn unknown(message: impl Into<String>) -> Self {
        Stopped {
            status: Stop::Unknown,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// The einheit status a branch-and-bound status that proves nothing reports as.
fn stop_of(status: mip::Status) -> Stop {
    match status {
        mip::Status::TimeLimit => Stop::TimeLimit,
        mip::Status::NodeLimit => Stop::NodeLimit,
        mip::Status::GapLimit => Stop::GapLimit,
        mip::Status::MemLimit => Stop::MemoryLimit,
        mip::Status::Stopped => Stop::Stopped,
        _ => Stop::Unknown,
    }
}

/// einheit with a time limit per solve.
#[derive(Debug, Clone, Copy, Default)]
pub struct Engine {
    /// Seconds each solve may take; `None` for no limit.
    pub time_limit: Option<f64>,
}

/// `flat` with each pinned column's bounds set to its value.
#[must_use]
pub(crate) fn pinned(flat: &FlatModel, fix: &[(u32, f64)]) -> FlatModel {
    let mut out = flat.clone();
    for &(col, value) in fix {
        let column = &mut out.columns[col as usize];
        column.lb = value;
        column.ub = value;
    }
    out
}

/// `flat` with `rows` appended.
#[must_use]
pub(crate) fn with_rows(flat: &FlatModel, rows: &[Row]) -> FlatModel {
    let mut out = flat.clone();
    out.rows.extend(rows.iter().cloned());
    out
}

/// The linear relaxation of `flat` as an einheit `Model` written as a minimization: every column
/// continuous, a `max` objective negated, the indicators dropped.
fn minimization(flat: &FlatModel) -> Result<Model, String> {
    let mut relaxed = flat.clone();
    for column in &mut relaxed.columns {
        column.vtype = VarType::Continuous;
    }
    relaxed.indicators.clear();
    if relaxed.sense == Sense::Maximize {
        relaxed.sense = Sense::Minimize;
        for term in &mut relaxed.objective {
            term.1 = -term.1;
        }
        relaxed.offset = -relaxed.offset;
    }
    relaxed.to_lp("relaxation").map_err(|e| e.to_string())
}

fn lp_options() -> Options {
    Options {
        // Presolve off: the duals are the model's own rows', one per row.
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

impl Engine {
    /// Solve `flat` to integrality with the columns `fix` names pinned.
    ///
    /// # Errors
    /// [`Stopped`] when einheit stops short of a proof, or the model does not build.
    pub fn solve(&self, flat: &FlatModel, fix: &[(u32, f64)]) -> Result<Point, Stopped> {
        self.solve_with(flat, fix, Vec::new())
    }

    /// Solve `flat` to integrality with the columns `fix` names pinned, every point the search
    /// would install checked by `lazy` first: the rows they write join the search, so its optimum
    /// is the optimum of the model the checks complete.
    ///
    /// # Errors
    /// [`Stopped`] when einheit stops short of a proof, or the model does not build.
    pub(crate) fn solve_with(
        &self,
        flat: &FlatModel,
        fix: &[(u32, f64)],
        lazy: Vec<mip::Lazy>,
    ) -> Result<Point, Stopped> {
        let model = pinned(flat, fix)
            .to_model("model")
            .map_err(|e| Stopped::unknown(e.to_string()))?;
        let options = mip::Options {
            lazy,
            ..mip_options(self.time_limit)
        };
        let solution = mip::solve_model(&model, &options);
        Ok(match solution.status {
            mip::Status::Optimal => Point {
                outcome: Outcome::Optimal,
                objective: Some(solution.objective),
                x: solution.x,
            },
            mip::Status::Infeasible => Point::without(Outcome::Infeasible),
            mip::Status::Unbounded => Point::without(Outcome::Unbounded),
            other => {
                return Err(Stopped {
                    status: stop_of(other),
                    message: format!("einheit stopped without a proof: {}", other.as_str()),
                });
            }
        })
    }

    /// The linear relaxation of `flat` (columns `fix` names pinned) and, when it is optimal, one
    /// dual per row of the relaxation written as a minimization.
    ///
    /// # Errors
    /// [`Stopped`] when einheit-lp stops short of a proof, or the model does not build.
    pub fn relaxation(
        &self,
        flat: &FlatModel,
        fix: &[(u32, f64)],
    ) -> Result<(Point, Vec<f64>), Stopped> {
        let lp = minimization(&pinned(flat, fix)).map_err(Stopped::unknown)?;
        let solution = solve_lp(&lp, &lp_options());
        relaxation_point(flat, &solution)
    }
}

fn relaxation_point(
    flat: &FlatModel,
    solution: &crate::lp::Solution,
) -> Result<(Point, Vec<f64>), Stopped> {
    match solution.status {
        Status::Optimal => {
            // The solve was a minimization; the objective reads in the model's own sense.
            let objective = if flat.sense == Sense::Maximize {
                -solution.objective
            } else {
                solution.objective
            };
            Ok((
                Point {
                    outcome: Outcome::Optimal,
                    objective: Some(objective),
                    x: solution.x.clone(),
                },
                solution.row_duals.clone(),
            ))
        }
        Status::Infeasible => Ok((Point::without(Outcome::Infeasible), Vec::new())),
        Status::Unbounded => Ok((Point::without(Outcome::Unbounded), Vec::new())),
        Status::IterationLimit => Err(Stopped {
            status: match solution.stop_reason {
                crate::lp::StopReason::TimeLimit => Stop::TimeLimit,
                crate::lp::StopReason::Stopped => Stop::Stopped,
                _ => Stop::IterationLimit,
            },
            message: "einheit stopped the relaxation without a proof: iteration_limit".to_owned(),
        }),
    }
}

/// A relaxation re-solved warm as a loop appends rows to it.
#[derive(Debug, Default)]
pub(crate) struct Relaxation {
    basis: Option<Vec<BasisStatus>>,
    rows: usize,
}

impl Relaxation {
    /// Solve the relaxation of `flat`: warm from the last optimal basis when `flat` only appends
    /// rows to the model it came from, cold otherwise.
    ///
    /// # Errors
    /// As [`Engine::relaxation`].
    pub(crate) fn solve(&mut self, flat: &FlatModel, fix: &[(u32, f64)]) -> Result<Point, Stopped> {
        let lp = minimization(&pinned(flat, fix)).map_err(Stopped::unknown)?;
        let opts = lp_options();
        let solution = match &self.basis {
            Some(previous) if flat.rows.len() >= self.rows => {
                // The new rows' logicals enter basic: the basis stays dual feasible.
                let mut basis = previous.clone();
                basis.extend(std::iter::repeat_n(
                    BasisStatus::Basic,
                    flat.rows.len() - self.rows,
                ));
                let warm = WarmStart {
                    basis: &basis,
                    bound_changes: &[],
                };
                let mut warm_opts = opts.clone();
                warm_opts.driver = crate::lp::simplex::Driver::Dual;
                let solution = reoptimize(&lp, &warm, &warm_opts);
                if solution.status == Status::Optimal {
                    solution
                } else {
                    // Anything else is re-checked from scratch: a warm stop proves nothing.
                    solve_lp(&lp, &opts)
                }
            }
            _ => solve_lp(&lp, &opts),
        };
        if solution.status == Status::Optimal && !solution.var_status.is_empty() {
            self.basis = Some(solution.var_status.clone());
            self.rows = flat.rows.len();
        } else {
            self.basis = None;
        }
        relaxation_point(flat, &solution).map(|(point, _)| point)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::form::{Column, Elem};

    fn column(name: &str, lb: f64, ub: f64) -> Column {
        Column {
            name: name.to_owned(),
            var: name.to_owned(),
            key: Elem::unit(),
            lb,
            ub,
            vtype: VarType::Continuous,
        }
    }

    fn row(coeffs: Vec<(u32, f64)>, lo: f64, hi: f64) -> Row {
        Row {
            name: "r".to_owned(),
            coeffs,
            lo,
            hi,
            family: String::new(),
            key: Elem::unit(),
        }
    }

    fn model(sense: Sense, objective: Vec<(u32, f64)>, rows: Vec<Row>) -> FlatModel {
        FlatModel {
            columns: vec![
                column("x", 0.0, f64::INFINITY),
                column("y", 0.0, f64::INFINITY),
            ],
            rows,
            sense,
            objective,
            offset: 0.0,
            indicators: Vec::new(),
            secondary: Vec::new(),
        }
    }

    #[test]
    fn a_stop_short_of_a_proof_keeps_its_status() {
        // A limit or a stop is reported as itself, so a form solve's status says which; what
        // branch and bound proves never reaches here.
        assert_eq!(stop_of(mip::Status::TimeLimit), Stop::TimeLimit);
        assert_eq!(stop_of(mip::Status::NodeLimit), Stop::NodeLimit);
        assert_eq!(stop_of(mip::Status::GapLimit), Stop::GapLimit);
        assert_eq!(stop_of(mip::Status::MemLimit), Stop::MemoryLimit);
        assert_eq!(stop_of(mip::Status::Stopped), Stop::Stopped);
        assert_eq!(stop_of(mip::Status::Unknown), Stop::Unknown);
        let stopped = Stopped {
            status: Stop::TimeLimit,
            message: "einheit stopped without a proof: time_limit".to_owned(),
        };
        let error = super::super::SolveError::from(stopped);
        assert_eq!(error.status(), Stop::TimeLimit);
        assert_eq!(
            error.to_string(),
            "einheit stopped without a proof: time_limit"
        );
    }

    #[test]
    fn a_relaxations_duals_are_the_minimizations() {
        // min x + 2y s.t. x + y >= 3: y* = 1 for the row (raising the side by one costs one).
        let flat = model(
            Sense::Minimize,
            vec![(0, 1.0), (1, 2.0)],
            vec![row(vec![(0, 1.0), (1, 1.0)], 3.0, f64::INFINITY)],
        );
        let (point, duals) = Engine::default().relaxation(&flat, &[]).expect("solves");
        assert_eq!(point.outcome, Outcome::Optimal);
        assert!((point.objective.expect("optimal") - 3.0).abs() < 1e-9);
        assert_eq!(duals.len(), 1);
        assert!((duals[0] - 1.0).abs() < 1e-9, "{duals:?}");
        // max -x - 2y is the same model: the minimization's dual, the model's own objective.
        let flat = model(
            Sense::Maximize,
            vec![(0, -1.0), (1, -2.0)],
            vec![row(vec![(0, 1.0), (1, 1.0)], 3.0, f64::INFINITY)],
        );
        let (point, duals) = Engine::default().relaxation(&flat, &[]).expect("solves");
        assert!((point.objective.expect("optimal") + 3.0).abs() < 1e-9);
        assert!((duals[0] - 1.0).abs() < 1e-9, "{duals:?}");
    }

    #[test]
    fn an_appended_row_resolves_warm_to_the_cold_optimum() {
        let flat = model(
            Sense::Minimize,
            vec![(0, 1.0), (1, 1.0)],
            vec![row(vec![(0, 1.0), (1, 1.0)], 2.0, f64::INFINITY)],
        );
        let mut relaxation = Relaxation::default();
        let first = relaxation.solve(&flat, &[]).expect("solves");
        assert!((first.objective.expect("optimal") - 2.0).abs() < 1e-9);
        let cut = with_rows(&flat, &[row(vec![(0, 1.0)], 3.0, f64::INFINITY)]);
        let warm = relaxation.solve(&cut, &[]).expect("solves");
        let cold = Engine::default().relaxation(&cut, &[]).expect("solves").0;
        assert!((warm.objective.expect("optimal") - 3.0).abs() < 1e-9);
        assert_eq!(warm.objective, cold.objective);
    }
}
