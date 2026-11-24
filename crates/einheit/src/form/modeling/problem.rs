//! A model bound for a solver: the [`Problem`] `einheit::form::bind` builds and `einheit::solve`
//! runs.
//!
//! einheit-form describes what is to be solved and holds no solver. A problem therefore carries
//! more than the flat model:
//!
//! - **the model and its data**, because solving may bind again: the column loop binds once per
//!   round, with the members its pricers generated so far;
//! - **the bind result** ([`Bound`]): the flat model with its indicators, the formulation picked
//!   for every structure instance, each instance's inputs, and whether each algorithm's predicates
//!   hold. [`Problem::instances`] reads it per instance, with the columns its ports are;
//! - **a solver request** ([`SolverRequest`]): which solver the model's author asks for and with
//!   which settings. The request is data: the solver reads it and says plainly what it ran;
//! - **the solver's capabilities** ([`Capabilities`]) the bind was made for, because the solver
//!   decides which formulations are eligible: one stating an indicator only where the solver
//!   enforces indicators, one needing lazy cuts or pricing only where it runs them.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

pub use crate::plugin::Value;

use crate::form::modeling::algorithms::{Inputs, Registry};
use crate::form::modeling::bind::{BindError, Bound, Input, Options, bind};
use crate::form::modeling::flatten::FlatModel;
use crate::form::modeling::gaps::{BindMode, DataGapReport};
use crate::form::modeling::instance::{PortColumns, attach_of, holds, inputs_of, port_columns};
use crate::form::modeling::ir::Model;
use crate::form::modeling::select::{Selection, ref_spec};

/// The solver a problem asks for: an id (`einheit.mip`), an optional version requirement, its
/// settings, and whether another solver may stand in.
#[derive(Debug, Clone, PartialEq)]
pub struct SolverRequest {
    /// The solver's id: `einheit.<name>` for einheit's own.
    pub id: String,
    /// A version requirement (`>=1.2, <2`), as an algorithm reference states one.
    pub version: Option<String>,
    /// The solver's settings, by name, in the order set.
    pub settings: Vec<(String, Value)>,
    /// `true`: only this solver may run the problem, and a solver that cannot is reported, never
    /// replaced. `false`: einheit's default stands in, and the solution says so.
    pub required: bool,
}

impl SolverRequest {
    /// The solver every problem is solved by unless it asks for another: einheit's branch and
    /// bound.
    pub const DEFAULT: &'static str = "einheit.mip";

    /// A preferred request for the solver `id`, with no settings.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        SolverRequest {
            id: id.into(),
            version: None,
            settings: Vec::new(),
            required: false,
        }
    }

    /// This request, required: no other solver may stand in.
    #[must_use]
    pub fn required(mut self) -> Self {
        self.required = true;
        self
    }

    /// This request with a version requirement.
    #[must_use]
    pub fn version(mut self, requirement: impl Into<String>) -> Self {
        self.version = Some(requirement.into());
        self
    }

    /// This request with the setting `key` set to `value`, replacing an earlier value.
    #[must_use]
    pub fn set(mut self, key: impl Into<String>, value: Value) -> Self {
        let key = key.into();
        self.settings.retain(|(k, _)| *k != key);
        self.settings.push((key, value));
        self
    }

    /// The setting named `key`, if set.
    #[must_use]
    pub fn setting(&self, key: &str) -> Option<&Value> {
        self.settings.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

impl Default for SolverRequest {
    fn default() -> Self {
        SolverRequest::new(SolverRequest::DEFAULT)
    }
}

/// What the solver a problem is bound for can run, which decides the formulations bind may pick.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Capabilities {
    /// Whether the solver enforces indicators natively.
    pub indicators: bool,
    /// The algorithm specs whose lazy cuts or pricing the solver runs in a loop; a formulation
    /// needing any other is not picked.
    pub runs: HashSet<String>,
}

/// Why a model did not bind into a problem.
#[derive(Debug, Clone)]
pub enum ProblemError {
    /// A fault in the model or the call.
    Bind(BindError),
    /// The data does not bind; the report says why.
    Gap(Box<DataGapReport>),
}

impl fmt::Display for ProblemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProblemError::Bind(e) => e.fmt(f),
            ProblemError::Gap(report) => report.fmt(f),
        }
    }
}

impl std::error::Error for ProblemError {}

impl From<BindError> for ProblemError {
    fn from(e: BindError) -> Self {
        ProblemError::Bind(e)
    }
}

/// A model bound to its data for one solver. See the [module docs](self).
#[derive(Clone)]
pub struct Problem {
    model: Arc<Model>,
    input: Input,
    mode: BindMode,
    select: Selection,
    registry: Arc<Registry>,
    solver: SolverRequest,
    capabilities: Capabilities,
    bound: Bound,
}

/// One picked structure instance of a [`Problem`].
#[derive(Debug, Clone)]
pub struct Instance<'p> {
    /// The instance's name.
    pub name: &'p str,
    /// The formulation picked for it.
    pub formulation: &'p str,
    /// Whether that formulation is a declared relaxation, so what is solved through it is a bound.
    pub relaxes: bool,
    /// Its inputs, as its algorithms receive them.
    pub inputs: Inputs,
    /// Which columns its ports are; the error names a port given an expression, which has none.
    pub ports: Result<PortColumns, String>,
    /// Every algorithm it names, with its role.
    pub algorithms: Vec<AlgorithmUse>,
}

/// An algorithm a structure instance names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlgorithmUse {
    /// `oracle` or `cuts` (named by the structure), `lazy` (a separator the picked formulation
    /// needs to be complete) or `pricing` (the pricer of a formulation generating its columns).
    pub role: String,
    /// The reference, `id` or `id@requirement`, as the registry resolves it.
    pub spec: String,
    /// Whether its predicates hold on the bound data; always `true` for `lazy` and `pricing`.
    pub holds: bool,
}

impl Problem {
    /// Bind `model` to `input` for a solver that can run what `capabilities` says, picking per
    /// instance what `select` names, else by bind's rule.
    ///
    /// # Errors
    /// [`ProblemError::Bind`] for a fault in the model or the call, and [`ProblemError::Gap`]
    /// when the data does not bind.
    #[allow(clippy::too_many_arguments)]
    pub fn bind(
        model: Arc<Model>,
        input: Input,
        mode: BindMode,
        select: Selection,
        registry: Arc<Registry>,
        solver: SolverRequest,
        capabilities: Capabilities,
    ) -> Result<Problem, ProblemError> {
        let options = Options {
            mode,
            select: &select,
            runs: &capabilities.runs,
            indicators: capabilities.indicators,
        };
        let bound = bound_or_gap(&model, &input, &options)?;
        Ok(Problem {
            model,
            input,
            mode,
            select,
            registry,
            solver,
            capabilities,
            bound,
        })
    }

    /// Bind the model again, under the same options, to `input`: one round of the column loop,
    /// whose input carries the members generated so far.
    ///
    /// # Errors
    /// As [`Problem::bind`].
    pub fn rebind(&self, input: &Input) -> Result<Bound, ProblemError> {
        bound_or_gap(&self.model, input, &self.options())
    }

    /// The options the problem was bound with.
    #[must_use]
    pub fn options(&self) -> Options<'_> {
        Options {
            mode: self.mode,
            select: &self.select,
            runs: &self.capabilities.runs,
            indicators: self.capabilities.indicators,
        }
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The data it was bound against.
    #[must_use]
    pub fn input(&self) -> &Input {
        &self.input
    }

    /// The algorithm registry its references resolve in.
    #[must_use]
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    /// The solver it asks for.
    #[must_use]
    pub fn solver(&self) -> &SolverRequest {
        &self.solver
    }

    /// What the solver it was bound for can run.
    #[must_use]
    pub fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// The bind result.
    #[must_use]
    pub fn bound(&self) -> &Bound {
        &self.bound
    }

    /// The flat model: columns, rows, objective and indicators.
    #[must_use]
    pub fn flat(&self) -> &FlatModel {
        &self.bound.flat
    }

    /// This problem with its flat model replaced: the same bind, picks and solver request. The
    /// lexicographic solve uses it to state one objective level at a time.
    #[must_use]
    pub(crate) fn with_flat(&self, flat: FlatModel) -> Problem {
        let mut problem = self.clone();
        problem.bound.flat = flat;
        problem
    }

    /// Every picked structure instance, in model order.
    #[must_use]
    pub fn instances(&self) -> Vec<Instance<'_>> {
        let resolved = &self.bound.resolved;
        resolved
            .picks
            .iter()
            .map(|pick| {
                let mut algorithms: Vec<AlgorithmUse> = resolved
                    .references
                    .iter()
                    .filter(|(instance, _)| *instance == pick.instance)
                    .map(|&(_, reference)| AlgorithmUse {
                        role: self
                            .model
                            .node(reference)
                            .text("role")
                            .unwrap_or("")
                            .to_owned(),
                        spec: ref_spec(&self.model, reference),
                        holds: holds(&self.bound, reference),
                    })
                    .collect();
                algorithms.extend(
                    resolved
                        .lazies
                        .iter()
                        .filter(|(instance, _)| *instance == pick.instance)
                        .map(|(_, spec)| AlgorithmUse {
                            role: "lazy".to_owned(),
                            spec: spec.clone(),
                            holds: true,
                        }),
                );
                algorithms.extend(
                    resolved
                        .pricers
                        .iter()
                        .filter(|(instance, _, _)| *instance == pick.instance)
                        .map(|(_, _, spec)| AlgorithmUse {
                            role: "pricing".to_owned(),
                            spec: spec.clone(),
                            holds: true,
                        }),
                );
                let ports = attach_of(&self.bound, &pick.instance).map_or_else(
                    || Ok(Default::default()),
                    |attach| port_columns(&self.model, attach, &self.bound.flat),
                );
                Instance {
                    name: &pick.instance,
                    formulation: &pick.formulation,
                    relaxes: pick.relaxes,
                    inputs: inputs_of(&self.bound, &pick.instance),
                    ports,
                    algorithms,
                }
            })
            .collect()
    }
}

impl fmt::Debug for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Problem")
            .field("columns", &self.bound.flat.columns.len())
            .field("rows", &self.bound.flat.rows.len())
            .field("indicators", &self.bound.flat.indicators.len())
            .field("picks", &self.bound.resolved.picks)
            .field("solver", &self.solver)
            .field("capabilities", &self.capabilities)
            .finish_non_exhaustive()
    }
}

/// Bind `model` to `input`: the bind result, or the gap report when the data does not bind.
///
/// # Errors
/// As [`Problem::bind`].
pub fn bound_or_gap(
    model: &Model,
    input: &Input,
    options: &Options<'_>,
) -> Result<Bound, ProblemError> {
    match bind(model, input, options)? {
        (_, Some(bound)) => Ok(bound),
        (report, None) => Err(ProblemError::Gap(Box::new(report))),
    }
}
