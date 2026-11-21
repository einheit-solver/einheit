//! One entrypoint for every model: [`solve`] reads the model and runs the engine it needs — the
//! simplex ([`lp::solve`]) on a model without integer columns, branch and bound
//! ([`mip`](crate::mip)) on one with them or with indicators, and einheit_form's loops on a bound
//! form problem (`form`) — and returns one [`Solution`] whichever ran.
//! [`solve_with`] does the same under [`Options`].
//!
//! The engines stay reachable on their own, as `einheit::lp::solve` and `einheit::mip::solve`,
//! for a caller who wants one engine's options, variants or result in full.

use crate::lp;
#[cfg(feature = "mip")]
use crate::mip;

/// Options for [`solve_with`]: the settings both engines share, and each engine's own options.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Wall-clock budget for the solve, in seconds; `None` runs to the end. When set it replaces
    /// the `time_limit` of whichever engine section the model is solved by.
    pub time_limit: Option<f64>,
    /// Solve a model with integer columns as an LP: its continuous relaxation.
    pub relax: bool,
    /// The simplex's options, read when the model is solved as an LP.
    pub lp: lp::Options,
    /// The branch-and-bound search's options, read when the model has integer columns. The search
    /// runs the branching rule, heuristics and separators the `einheit` command runs by default.
    #[cfg(feature = "mip")]
    pub mip: mip::Options,
}

/// How a [`solve`] ended, whichever engine ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Solved to a proven optimum.
    Optimal,
    /// Proven to have no feasible point (no integer-feasible point, for a model with integer
    /// columns).
    Infeasible,
    /// Proven unbounded.
    Unbounded,
    /// A validated feasible point that is not proven optimal: a form problem solved by an
    /// algorithm that does not prove optimality, or by cuts or columns that are not einheit's own.
    Feasible,
    /// The optimum of a form problem with a declared relaxation picked: a bound on the true
    /// optimum, whose point need not be feasible for the structure.
    Bound,
    /// The simplex stopped at its iteration cap.
    IterationLimit,
    /// The time limit expired before the solve concluded.
    TimeLimit,
    /// Branch and bound stopped at its node limit.
    NodeLimit,
    /// Branch and bound closed the relative gap to its `mip_gap` before the exact proof: the
    /// incumbent is feasible and within that gap of the optimum, and that is all that is claimed.
    GapLimit,
    /// Branch and bound stopped at its memory limit.
    MemoryLimit,
    /// A controller stopped the solve.
    Stopped,
    /// The solve ended without a conclusion it can name.
    Unknown,
    /// Nothing was solved: the model has integer columns or indicators and this build has no
    /// branch and bound (the `mip` feature is off; pass [`Options::relax`] to solve the
    /// relaxation), or a form problem requires a solver einheit does not have.
    Unsupported,
}

impl Status {
    /// The status as a lowercase token, `optimal`, `time_limit`, … — the tokens the Python
    /// `einheit.solve` reports.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Optimal => "optimal",
            Status::Infeasible => "infeasible",
            Status::Unbounded => "unbounded",
            Status::Feasible => "feasible",
            Status::Bound => "bound",
            Status::IterationLimit => "iteration_limit",
            Status::TimeLimit => "time_limit",
            Status::NodeLimit => "node_limit",
            Status::GapLimit => "gap_limit",
            Status::MemoryLimit => "memory_limit",
            Status::Stopped => "stopped",
            Status::Unknown => "unknown",
            Status::Unsupported => "unsupported",
        }
    }
}

/// What a [`solve`] returned: the status, objective and point any engine reports, and the
/// engine's own solution for its details ([`lp`](Self::lp) or [`mip`](Self::mip)).
#[derive(Debug, Clone)]
pub struct Solution {
    by: By,
}

/// Which engine produced a [`Solution`], with its full result.
#[derive(Debug, Clone)]
enum By {
    Lp(Box<lp::Solution>),
    #[cfg(feature = "mip")]
    Mip(Box<mip::Solution>),
    #[cfg(feature = "form")]
    Form(Box<crate::form::Solution>),
    #[cfg(not(feature = "mip"))]
    Unsupported,
}

impl Solution {
    /// How the solve ended. Match on it before reading [`objective`](Self::objective) or
    /// [`x`](Self::x).
    #[must_use]
    pub fn status(&self) -> Status {
        match &self.by {
            By::Lp(s) => match s.status {
                lp::Status::Optimal => Status::Optimal,
                lp::Status::Infeasible => Status::Infeasible,
                lp::Status::Unbounded => Status::Unbounded,
                lp::Status::IterationLimit => match s.stop_reason {
                    lp::StopReason::IterationCap => Status::IterationLimit,
                    lp::StopReason::TimeLimit => Status::TimeLimit,
                    lp::StopReason::Stopped => Status::Stopped,
                    _ => Status::Unknown,
                },
            },
            #[cfg(feature = "mip")]
            By::Mip(s) => match s.status {
                mip::Status::Optimal => Status::Optimal,
                mip::Status::Infeasible => Status::Infeasible,
                mip::Status::Unbounded => Status::Unbounded,
                mip::Status::TimeLimit => Status::TimeLimit,
                mip::Status::NodeLimit => Status::NodeLimit,
                mip::Status::GapLimit => Status::GapLimit,
                mip::Status::MemLimit => Status::MemoryLimit,
                mip::Status::Stopped => Status::Stopped,
                mip::Status::Unknown => Status::Unknown,
            },
            #[cfg(feature = "form")]
            By::Form(s) => s.status,
            #[cfg(not(feature = "mip"))]
            By::Unsupported => Status::Unsupported,
        }
    }

    /// The objective value in the model's sense: the optimum, or after a limit stop of branch and
    /// bound the best incumbent's. `NaN` when there is none.
    #[must_use]
    pub fn objective(&self) -> f64 {
        match &self.by {
            By::Lp(s) => s.objective,
            #[cfg(feature = "mip")]
            By::Mip(s) => s.objective,
            #[cfg(feature = "form")]
            By::Form(s) => s.objective.unwrap_or(f64::NAN),
            #[cfg(not(feature = "mip"))]
            By::Unsupported => f64::NAN,
        }
    }

    /// The point, one value per column of the model; empty when there is none. For a form
    /// problem it is one value per column of the flat model the solve ended on, named in
    /// [`form`](Self::form)'s values.
    #[must_use]
    pub fn x(&self) -> &[f64] {
        match &self.by {
            By::Lp(s) => &s.x,
            #[cfg(feature = "mip")]
            By::Mip(s) => &s.x,
            #[cfg(feature = "form")]
            By::Form(s) => &s.x,
            #[cfg(not(feature = "mip"))]
            By::Unsupported => &[],
        }
    }

    /// The simplex's full solution — iterations, basis, Farkas ray — when the model was solved as
    /// an LP.
    #[must_use]
    pub fn lp(&self) -> Option<&lp::Solution> {
        match &self.by {
            By::Lp(s) => Some(s),
            _ => None,
        }
    }

    /// Branch and bound's full solution — nodes, dual bound, gap — when the model has integer
    /// columns.
    #[cfg(feature = "mip")]
    #[must_use]
    pub fn mip(&self) -> Option<&mip::Solution> {
        match &self.by {
            By::Mip(s) => Some(s),
            _ => None,
        }
    }

    /// The form solve's full result — the picks, what realized each instance, the cuts its loops
    /// added, the algorithms that ran and every note — when the model was a form problem.
    #[cfg(feature = "form")]
    #[must_use]
    pub fn form(&self) -> Option<&crate::form::Solution> {
        match &self.by {
            By::Form(s) => Some(s),
            _ => None,
        }
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for crate::lp::Model {}
    impl Sealed for crate::model::IndicatorModel {}
    #[cfg(feature = "form")]
    impl Sealed for crate::form::Problem {}
}

/// A model [`solve`] solves: a [`Model`](crate::Model), a [`model::IndicatorModel`](crate::model::IndicatorModel) (an
/// `Model` with indicators), or, with the `form` feature, a bound
/// [`form::Problem`](crate::form::Problem). Sealed: einheit implements it for these three.
pub trait Solvable: sealed::Sealed {
    #[doc(hidden)]
    fn solve_under(&self, opts: &Options) -> Solution;
}

impl Solvable for lp::Model {
    fn solve_under(&self, opts: &Options) -> Solution {
        if self.has_integer_vars() && !opts.relax {
            return Solution {
                by: branch_and_bound(self, opts),
            };
        }
        Solution {
            by: By::Lp(Box::new(lp::solve(self, &lp_options(opts)))),
        }
    }
}

impl Solvable for crate::model::IndicatorModel {
    /// Without indicators the model is its `Model`. With them it is solved by branch and bound,
    /// which enforces them, or, with [`Options::relax`], as the `Model` alone: dropping the
    /// indicators relaxes the model.
    fn solve_under(&self, opts: &Options) -> Solution {
        if self.indicators.is_empty() || opts.relax {
            return self.lp.solve_under(opts);
        }
        Solution {
            by: with_indicators(self, opts),
        }
    }
}

#[cfg(feature = "form")]
impl Solvable for crate::form::Problem {
    fn solve_under(&self, opts: &Options) -> Solution {
        let solution = match crate::form::solve(self, opts) {
            Ok(solution) => solution,
            Err(error) => crate::form::Solution::failed(self, &error),
        };
        Solution {
            by: By::Form(Box::new(solution)),
        }
    }
}

/// Solve `model` with the default options: by branch and bound when it has integer columns or
/// indicators, by the simplex otherwise; a form problem by the solver its request names, with its
/// loops ([`form::solve`](crate::form::solve)). [`solve_with`] takes options.
///
/// ```
/// use einheit::lp::{Sense, VarType};
/// use einheit::ModelBuilder;
/// use einheit::Status;
///
/// // maximize 5x + 4y  s.t.  6x + 4y ≤ 24,  x + 2y ≤ 6,  x, y ≥ 0 integer
/// let mut b = ModelBuilder::new();
/// b.sense(Sense::Maximize);
/// let x = b.add_var("x", 5.0, 0.0, f64::INFINITY);
/// let y = b.add_var("y", 4.0, 0.0, f64::INFINITY);
/// b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
/// b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
/// let mut model = b.build().unwrap();
/// model.col_type = vec![VarType::Integer; 2];
///
/// let sol = einheit::solve(&model);
/// assert_eq!(sol.status(), Status::Optimal);
/// assert!((sol.objective() - 20.0).abs() < 1e-6);
/// ```
#[must_use]
pub fn solve<M: Solvable + ?Sized>(model: &M) -> Solution {
    solve_with(model, &Options::default())
}

/// Solve `model` under `opts`: by branch and bound when it has integer columns or indicators (and
/// [`Options::relax`] is off), by the simplex otherwise; a form problem with its loops, each solve
/// under the time limit.
///
/// ```
/// use einheit::ModelBuilder;
/// use einheit::{Options, Status};
///
/// // maximize x + y  s.t.  2x + 2y ≤ 3,  x, y ≥ 0
/// let mut b = ModelBuilder::new();
/// b.sense(einheit::Sense::Maximize);
/// let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
/// let y = b.add_var("y", 1.0, 0.0, f64::INFINITY);
/// b.add_constraint("c", &[(x, 2.0), (y, 2.0)], f64::NEG_INFINITY, 3.0);
/// let model = b.build().unwrap();
///
/// let opts = Options {
///     time_limit: Some(60.0),
///     ..Options::default()
/// };
/// let sol = einheit::solve_with(&model, &opts);
/// assert_eq!(sol.status(), Status::Optimal);
/// assert!((sol.objective() - 1.5).abs() < 1e-6);
/// ```
#[must_use]
pub fn solve_with<M: Solvable + ?Sized>(model: &M, opts: &Options) -> Solution {
    model.solve_under(opts)
}

/// The simplex's options for a solve under `opts`: its section, under the shared time limit.
fn lp_options(opts: &Options) -> lp::Options {
    let mut lp_opts = opts.lp.clone();
    if opts.time_limit.is_some() {
        lp_opts.time_limit = opts.time_limit;
    }
    lp_opts
}

/// The search's options for a solve under `opts`: its section, under the shared time limit.
#[cfg(feature = "mip")]
fn mip_options(opts: &Options) -> mip::Options {
    let mut mip_opts = opts.mip.clone();
    if opts.time_limit.is_some() {
        mip_opts.time_limit = opts.time_limit;
    }
    mip_opts
}

/// Branch and bound on `model`: the search the `einheit` command runs by default
/// ([`mip::solve`]), with the search's options as `opts` sets them.
#[cfg(feature = "mip")]
fn branch_and_bound(model: &lp::Model, opts: &Options) -> By {
    By::Mip(Box::new(mip::solve(model, &mip_options(opts))))
}

/// Without the `mip` feature a model with integer columns is not solved: there is no branch and
/// bound to solve it, and its relaxation is not its answer.
#[cfg(not(feature = "mip"))]
fn branch_and_bound(_model: &lp::Model, _opts: &Options) -> By {
    By::Unsupported
}

/// Branch and bound on a model with indicators, which the search enforces: the caller's branching
/// rule, else the default rule, as [`mip::solve`] runs it.
#[cfg(feature = "mip")]
fn with_indicators(model: &crate::model::IndicatorModel, opts: &Options) -> By {
    let mut mip_opts = mip_options(opts);
    if mip_opts.brancher.is_none() {
        mip_opts.brancher = Some(mip::settings::default_brancher());
    }
    By::Mip(Box::new(mip::solve_model(model, &mip_opts)))
}

/// Without the `mip` feature a model with indicators is not solved: only branch and bound
/// enforces them.
#[cfg(not(feature = "mip"))]
fn with_indicators(_model: &crate::model::IndicatorModel, _opts: &Options) -> By {
    By::Unsupported
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelBuilder, Sense, VarType};

    /// maximize x + y  s.t.  2x + 2y ≤ 3, x, y ≥ 0: LP optimum 1.5, integer optimum 1.
    fn model(integer: bool) -> lp::Model {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
        let y = b.add_var("y", 1.0, 0.0, f64::INFINITY);
        b.add_constraint("c", &[(x, 2.0), (y, 2.0)], f64::NEG_INFINITY, 3.0);
        let mut lp = b.build().unwrap();
        if integer {
            lp.col_type = vec![VarType::Integer; 2];
        }
        lp
    }

    #[test]
    fn a_continuous_model_is_solved_by_the_simplex() {
        let sol = solve(&model(false));
        assert_eq!(sol.status(), Status::Optimal);
        assert!((sol.objective() - 1.5).abs() < 1e-9);
        assert_eq!(sol.x().len(), 2);
        assert!(sol.lp().is_some());
        #[cfg(feature = "mip")]
        assert!(sol.mip().is_none());
    }

    #[cfg(feature = "mip")]
    #[test]
    fn an_integer_model_is_solved_by_branch_and_bound() {
        let sol = solve(&model(true));
        assert_eq!(sol.status(), Status::Optimal);
        assert!((sol.objective() - 1.0).abs() < 1e-9);
        assert!(sol.mip().is_some());
        assert!(sol.lp().is_none());
    }

    #[cfg(not(feature = "mip"))]
    #[test]
    fn an_integer_model_is_refused_without_branch_and_bound() {
        let sol = solve(&model(true));
        assert_eq!(sol.status(), Status::Unsupported);
        assert!(sol.objective().is_nan());
        assert!(sol.x().is_empty());
    }

    /// `model(true)` with `x = 1 ⇒ y ≥ 1` on a binary `x`: the indicator moves the optimum.
    fn with_indicator() -> crate::model::IndicatorModel {
        let mut lp = model(true);
        lp.col_upper[0] = 1.0;
        lp.col_type[0] = VarType::Binary;
        // maximize x + y with 2x + 2y ≤ 3: integer optimum 1 (x = 1, y = 0 or x = 0, y = 1);
        // x = 1 ⇒ y ≥ 1 makes x = 1 infeasible, so y = 1.
        crate::model::IndicatorModel {
            lp,
            indicators: vec![crate::model::Indicator {
                z: 0,
                active: true,
                cols: vec![1],
                vals: vec![1.0],
                lo: 1.0,
                hi: f64::INFINITY,
            }],
        }
    }

    #[cfg(feature = "mip")]
    #[test]
    fn a_model_with_indicators_is_solved_by_branch_and_bound() {
        let model = with_indicator();
        let sol = solve(&model);
        assert_eq!(sol.status(), Status::Optimal);
        assert!((sol.objective() - 1.0).abs() < 1e-9);
        let x = sol.x();
        assert!(x[0] < 0.5 && (x[1] - 1.0).abs() < 1e-9, "{x:?}");
        assert!(sol.mip().is_some());
    }

    #[cfg(not(feature = "mip"))]
    #[test]
    fn a_model_with_indicators_is_refused_without_branch_and_bound() {
        let sol = solve(&with_indicator());
        assert_eq!(sol.status(), Status::Unsupported);
    }

    #[test]
    fn a_model_without_indicators_is_its_lp() {
        let sol = solve(&crate::model::IndicatorModel::new(model(false)));
        assert_eq!(sol.status(), Status::Optimal);
        assert!((sol.objective() - 1.5).abs() < 1e-9);
        assert!(sol.lp().is_some());
    }

    #[test]
    fn relax_solves_the_relaxation() {
        let opts = Options {
            relax: true,
            ..Options::default()
        };
        let sol = solve_with(&model(true), &opts);
        assert_eq!(sol.status(), Status::Optimal);
        assert!((sol.objective() - 1.5).abs() < 1e-9);
        assert!(sol.lp().is_some());
    }

    #[test]
    fn the_shared_time_limit_replaces_the_sections() {
        let mut opts = Options::default();
        opts.lp.time_limit = Some(7.0);
        #[cfg(feature = "mip")]
        {
            opts.mip.time_limit = Some(7.0);
        }
        // Unset, each section keeps its own limit.
        assert_eq!(lp_options(&opts).time_limit, Some(7.0));
        #[cfg(feature = "mip")]
        assert_eq!(mip_options(&opts).time_limit, Some(7.0));
        // Set, it replaces both.
        opts.time_limit = Some(2.0);
        assert_eq!(lp_options(&opts).time_limit, Some(2.0));
        #[cfg(feature = "mip")]
        assert_eq!(mip_options(&opts).time_limit, Some(2.0));
    }
}
