//! **einheit_form models**: the modeling layer of the [`einheit-form`](einheit_form) crate,
//! re-exported here, and how einheit solves what it builds.
//!
//! einheit-form builds a model, binds it to data and flattens it; it holds no solver. This module
//! adds the solver side:
//!
//! - [`bind()`] binds a model for the solver its [`SolverRequest`] names. einheit resolves the
//!   request, and the capabilities of the solver that will run it decide which formulations bind
//!   may pick: one stating an indicator only for a solver that enforces indicators, one needing
//!   lazy cuts or pricing only where einheit runs that algorithm in a loop. The result is a
//!   [`Problem`].
//! - [`crate::solve`] solves a problem as it solves an `Lp`, and [`solve`] gives the form solve's
//!   own result in full: the picks, what realized each instance, the cuts the loops added, every
//!   algorithm that ran and every degradation, said plainly.
//! - [`solve_structure`] solves one structure on its own, trying its oracles first, and
//!   [`verify`] checks a structure's realizations against its projection contract.
//!
//! **The solvers.** A request names one of einheit's own: `einheit.mip` (the default) runs branch
//! and bound with the cut loops, or the column loop when a picked formulation generates its
//! columns; `einheit.lp` solves the flat model's linear relaxation. A request for any other id is
//! reported, never silently replaced, when it is `required`; a preferred one is run by
//! `einheit.mip`, and the solution's notes say so.
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use einheit::form::{self, Binding, Data, Model, SolverRequest, Value};
//!
//! let model = Model::decode(&std::fs::read("flow.efm")?)?;
//! let data = Data::decode(&std::fs::read("flow.efd")?)?;
//! let binding = Binding {
//!     solver: SolverRequest::new("einheit.mip").set("rounds", Value::Int(20)),
//!     ..Binding::default()
//! };
//! let input = form::read_data(&model, &data)?;
//! let problem = form::bind(model, input, binding)?;
//! let sol = einheit::solve(&problem);
//! println!("{}  obj = {}", sol.status().as_str(), sol.objective());
//! # Ok(())
//! # }
//! ```

mod engine;
mod loops;
mod verify;

use std::collections::HashSet;
use std::sync::Arc;

pub use einheit_form::*;

pub use engine::{Engine, Outcome, Point, Stopped, mip_options};
pub use loops::{INSTANCE, Solution, SolveError, StructureOptions, solve_structure};
pub use verify::{Contract, Effort, Mismatch, PIN_TOL, Report, VALUE_TOL, verify};

use crate::Status;

/// What einheit's branch and bound enforces natively: a formulation stating an indicator is
/// eligible for it.
pub const ENFORCES: &[&str] = &["indicator"];

/// Solve a flat model as it stands with einheit's branch and bound, indicator coupling on
/// ([`mip_options`]): no cut or column loop runs.
///
/// # Errors
/// [`einheit_model::BuildError`] when the flat model cannot be built into a model (a crossed
/// variable box).
pub fn solve_flat(
    flat: &FlatModel,
    name: &str,
    time_limit: Option<f64>,
) -> Result<crate::mip::Solution, einheit_model::BuildError> {
    let model = flat.to_model(name)?;
    Ok(crate::mip::solve_model(&model, &mip_options(time_limit)))
}

/// How [`bind()`] binds a model: the coverage mode, the caller's picks, the registry the model's
/// algorithm references resolve in, and the solver it is bound for.
#[derive(Clone)]
pub struct Binding {
    /// Strict or demand-driven coverage.
    pub mode: BindMode,
    /// The caller's picks: instance → formulation.
    pub select: Selection,
    /// The algorithms the model may name: einheit's own and every plugin loaded.
    pub registry: Arc<algorithms::Registry>,
    /// The solver the problem asks for.
    pub solver: SolverRequest,
}

impl Default for Binding {
    fn default() -> Self {
        Binding {
            mode: BindMode::Demand,
            select: Selection::new(),
            registry: Arc::new(algorithms::Registry::with_builtins()),
            solver: SolverRequest::default(),
        }
    }
}

/// One of einheit's own solvers, as a request resolves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Solver {
    /// Branch and bound with the cut loops or the column loop: `einheit.mip`.
    Mip,
    /// The flat model's linear relaxation: `einheit.lp`.
    Lp,
}

impl Solver {
    fn id(self) -> &'static str {
        match self {
            Solver::Mip => "einheit.mip",
            Solver::Lp => "einheit.lp",
        }
    }

    /// The settings the solver reads.
    fn settings(self) -> &'static [&'static str] {
        match self {
            Solver::Mip => &["cuts", "rounds", "time_limit"],
            Solver::Lp => &["time_limit"],
        }
    }
}

/// What a request resolved to: the solver that runs it, or `None` when none may, and the sentence
/// a solution reports about the choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Resolution {
    pub(crate) solver: Option<Solver>,
    pub(crate) note: Option<String>,
}

/// Resolve `request` against einheit's own solvers.
pub(crate) fn resolve(request: &SolverRequest) -> Resolution {
    let found = match request.id.as_str() {
        "einheit.mip" => Some(Solver::Mip),
        "einheit.lp" => Some(Solver::Lp),
        _ => None,
    };
    let at = request
        .version
        .as_deref()
        .map(|v| format!(" at a version meeting {v}"))
        .unwrap_or_default();
    let fits = found.filter(|_| {
        algorithms::satisfies(crate::VERSION, request.version.as_deref()).unwrap_or(false)
    });
    match (fits, request.required) {
        (Some(solver), _) => Resolution {
            solver: Some(solver),
            note: None,
        },
        (None, true) => Resolution {
            solver: None,
            note: Some(format!(
                "the solver {}{at} is required, and einheit has no such solver; nothing was solved",
                request.id
            )),
        },
        (None, false) => Resolution {
            solver: Some(Solver::Mip),
            note: Some(format!(
                "the solver {}{at} was asked for, and einheit has no such solver; {} solved it \
                 instead",
                request.id,
                Solver::Mip.id()
            )),
        },
    }
}

/// The algorithm specs of `model` whose lazy cuts or pricing einheit runs in a loop: a separator
/// of einheit's own (a lazy separator completes the formulation, so one that missed a cut would
/// let an infeasible point through), and any pricer the registry resolves.
pub(crate) fn runnable_specs(model: &Model, registry: &algorithms::Registry) -> HashSet<String> {
    (0..u32::try_from(model.len()).unwrap_or(u32::MAX))
        .filter(|&id| model.node(id).kind == Kind::AlgorithmRef)
        .map(|id| select::ref_spec(model, id))
        .filter(|spec| {
            registry
                .separator(spec)
                .is_some_and(|s| registry.is_builtin(s.id()))
                || registry.pricer(spec).is_some()
        })
        .collect()
}

/// What `engine` can run for `model`.
fn capabilities(solver: Solver, model: &Model, registry: &algorithms::Registry) -> Capabilities {
    match solver {
        Solver::Mip => Capabilities {
            indicators: true,
            runs: runnable_specs(model, registry),
        },
        Solver::Lp => Capabilities::default(),
    }
}

/// Check `request`'s settings against the solver it resolves to: each must be one the solver
/// reads, with a value of the right kind.
fn check_settings(request: &SolverRequest, solver: Solver) -> Result<(), BindError> {
    for (key, value) in &request.settings {
        if !solver.settings().contains(&key.as_str()) {
            return Err(BindError::TypeMismatch(format!(
                "{} has no setting {key}; it reads {}",
                solver.id(),
                solver.settings().join(", ")
            )));
        }
        let fits = match key.as_str() {
            "cuts" => matches!(value, Value::Bool(_)),
            "rounds" => matches!(value, Value::Int(n) if *n >= 0),
            "time_limit" => match value {
                Value::Float(s) => *s >= 0.0,
                Value::Int(s) => *s >= 0,
                _ => false,
            },
            _ => true,
        };
        if !fits {
            return Err(BindError::TypeMismatch(format!(
                "{} setting {key} takes {}, not {value:?}",
                solver.id(),
                match key.as_str() {
                    "cuts" => "true or false",
                    "rounds" => "a count",
                    _ => "seconds",
                }
            )));
        }
    }
    Ok(())
}

/// Bind `model` to `input` for the solver `binding.solver` names.
///
/// # Errors
/// [`ProblemError::Bind`] for a fault in the model or the call (a setting the solver does not
/// read included), and [`ProblemError::Gap`] when the data does not bind.
pub fn bind(
    model: impl Into<Arc<Model>>,
    input: Input,
    binding: Binding,
) -> Result<Problem, ProblemError> {
    let model = model.into();
    let resolution = resolve(&binding.solver);
    // A required solver einheit lacks solves nothing; the problem is bound for branch and bound
    // so its picks can still be read.
    let solver = resolution.solver.unwrap_or(Solver::Mip);
    if resolution.solver.is_some() {
        check_settings(&binding.solver, solver)?;
    }
    let capabilities = capabilities(solver, &model, &binding.registry);
    Problem::bind(
        model,
        input,
        binding.mode,
        binding.select,
        binding.registry,
        binding.solver,
        capabilities,
    )
}

/// A float setting, read as seconds.
fn seconds(value: Option<&Value>) -> Option<f64> {
    match value {
        Some(Value::Float(s)) => Some(*s),
        #[allow(clippy::cast_precision_loss)]
        Some(Value::Int(s)) => Some(*s as f64),
        _ => None,
    }
}

/// Solve `problem` with the solver its request resolves to, under `options`: its time limit
/// bounds each einheit solve the loops run (else the request's `time_limit` does), and
/// [`relax`](crate::Options::relax) solves the linear relaxation whatever the request.
///
/// A required solver einheit lacks returns a solution with [`Status::Unsupported`] and the reason
/// in its notes.
///
/// # Errors
/// [`SolveError`] when a column loop's bind fails, einheit stops without a proof, or an algorithm
/// fails.
pub fn solve(problem: &Problem, options: &crate::Options) -> Result<Solution, SolveError> {
    let request = problem.solver();
    let resolution = resolve(request);
    let Some(solver) = resolution.solver else {
        return Ok(Solution::unsolved(
            problem,
            Status::Unsupported,
            resolution.note.into_iter().collect(),
        ));
    };
    let time_limit = options
        .time_limit
        .or_else(|| seconds(request.setting("time_limit")));
    let settings = loops::Settings {
        cuts: !matches!(request.setting("cuts"), Some(Value::Bool(false))),
        rounds: match request.setting("rounds") {
            Some(Value::Int(n)) => usize::try_from(*n).unwrap_or(0),
            _ => 50,
        },
        time_limit,
    };
    let mut solution = if solver == Solver::Lp || options.relax {
        loops::relaxation(problem, &settings)?
    } else {
        loops::solve(problem, &settings)?
    };
    if let Some(note) = resolution.note {
        solution.notes.insert(0, note);
    }
    Ok(solution)
}
