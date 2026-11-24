//! Solving a form problem — its cut and column loops, and its algorithm realizations, all on
//! einheit in process.
//!
//! [`solve`] takes a [`Problem`] bound for branch and bound (a formulation needing lazy cuts or
//! pricing is eligible there, because this path runs the loops) and solves the flat model with two
//! cut loops:
//!
//! - a **root loop**: the linear relaxation is solved and every separator of a picked instance
//!   (its `Cuts` and its lazy generators) is asked for violated inequalities, which are added,
//!   until none is found. The relaxation is re-solved warm after each round's rows. Cuts are valid
//!   for the structure's projection, so they never remove an integer point;
//! - a **lazy loop**: the model is solved to integrality and every lazy separator is asked about
//!   the integer point; a violated inequality means the point is not in the picked formulation's
//!   set, so it is added and the model re-solved.
//!
//! A picked formulation that generates its columns runs a **column loop** instead
//! ([`ColumnLoop`]): its local sets start empty and grow by pricing on einheit-lp's duals until no
//! column improves the linear relaxation.
//!
//! [`solve_structure`] solves one structure on its own, and is where **oracles** run: the first
//! `Algorithm` whose predicates hold and whose name the registry resolves is asked first. Its
//! answer is never trusted — it is checked against the structure's default formulation (the
//! claimed ports pinned, the claimed cost matched) and accepted only if it passes. Every
//! degradation is said plainly in the solution's notes.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::form::algorithms::{
    OracleRequest, OracleStatus, PortBounds, PortValues, Pricer, PricingRequest, Registry, Release,
    RowDuals, SeparationRequest, Separator,
};
use crate::form::bind::{BindError, Bound, Input, Options, SetData};
use crate::form::data::Elem;
use crate::form::demand::name;
use crate::form::flatten::{Column, FlatModel, Row};
use crate::form::gaps::{BindMode, DataGapReport};
use crate::form::instance::{
    PortColumns, attach_of, cut_row, holds, inputs_of, local_sets, port_columns,
};
use crate::form::ir::{Kind, Model};
use crate::form::problem::{Problem, ProblemError, bound_or_gap as bind_or_report};
use crate::form::select::{Pick, Selection, ref_spec};

use super::engine::{Engine, Outcome, Point, Relaxation, Stopped, with_rows};
use super::in_tree::{self, Check, Tally};
use super::runnable_specs;
use crate::Status;

/// Tolerance for an oracle's claimed cost against the default formulation's.
const TOL: f64 = 1e-6;

/// Why a model did not solve.
#[derive(Debug, Clone)]
pub enum SolveError {
    /// A fault in the model or the call.
    Bind(BindError),
    /// The data does not bind; the report says why.
    Gap(Box<DataGapReport>),
    /// einheit stopped without a proof, or a loop could not prove what it found: how it stopped,
    /// and why.
    Solver(Stopped),
    /// An algorithm failed.
    Algorithm(String),
}

impl From<BindError> for SolveError {
    fn from(e: BindError) -> Self {
        SolveError::Bind(e)
    }
}

impl From<Stopped> for SolveError {
    fn from(e: Stopped) -> Self {
        SolveError::Solver(e)
    }
}

impl From<ProblemError> for SolveError {
    fn from(e: ProblemError) -> Self {
        match e {
            ProblemError::Bind(e) => SolveError::Bind(e),
            ProblemError::Gap(report) => SolveError::Gap(report),
        }
    }
}

impl std::fmt::Display for SolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SolveError::Bind(e) => e.fmt(f),
            SolveError::Gap(report) => report.fmt(f),
            SolveError::Solver(stopped) => stopped.fmt(f),
            SolveError::Algorithm(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for SolveError {}

impl SolveError {
    /// The [`Status`] a solve that failed this way reports: the stop for a solver that stopped
    /// short of a proof, [`Status::Unknown`] otherwise.
    #[must_use]
    pub fn status(&self) -> Status {
        match self {
            SolveError::Solver(stopped) => stopped.status,
            _ => Status::Unknown,
        }
    }
}

/// A solved model, and what solved it — said plainly.
#[derive(Debug, Clone)]
pub struct Solution {
    /// [`Optimal`](Status::Optimal), [`Feasible`](Status::Feasible) (a validated point from an
    /// algorithm that does not prove optimality), [`Bound`](Status::Bound) (the optimum of a
    /// model with a declared relaxation picked), [`Infeasible`](Status::Infeasible),
    /// [`Unbounded`](Status::Unbounded), or [`Unsupported`](Status::Unsupported) when the solver
    /// the problem requires is not einheit's.
    pub status: Status,
    /// The objective, when there is a point.
    pub objective: Option<f64>,
    /// Column name → value.
    pub values: Vec<(String, f64)>,
    /// One value per column of the flat model the solve ended on; empty when there is no point.
    pub x: Vec<f64>,
    /// What bind picked.
    pub picks: Vec<Pick>,
    /// Instance → what realized it: a formulation name, or an algorithm id.
    pub realization: Vec<(String, String)>,
    /// Inequalities the cut loops added.
    pub cuts: usize,
    /// Every degradation and every choice worth knowing, one sentence each.
    pub notes: Vec<String>,
    /// Every algorithm that ran, by id, exact version and content hash.
    pub ran: Vec<Release>,
    /// The optimum of each objective level, highest priority first, for a model that states
    /// more than one priority; empty otherwise. `objective` is the first.
    pub objectives: Vec<f64>,
}

impl Solution {
    /// A problem einheit did not solve: `status` and why, with nothing found.
    pub(crate) fn unsolved(problem: &Problem, status: Status, notes: Vec<String>) -> Self {
        Solution {
            status,
            objective: None,
            values: Vec::new(),
            x: Vec::new(),
            picks: problem.bound().resolved.picks.clone(),
            realization: realization(problem.bound()),
            cuts: 0,
            notes,
            ran: Vec::new(),
            objectives: Vec::new(),
        }
    }

    /// A problem whose solve failed with `error`: the status it reports, and the error as a note.
    #[must_use]
    pub fn failed(problem: &Problem, error: &SolveError) -> Self {
        Solution::unsolved(problem, error.status(), vec![error.to_string()])
    }
}

/// How [`solve`] runs: the settings of the `einheit.mip` request.
pub(crate) struct Settings {
    /// Whether strengthening cuts run (lazy cuts always do: they complete a formulation).
    pub(crate) cuts: bool,
    /// Rounds the root cut loop and the column loop may take; the lazy cuts run inside the search.
    pub(crate) rounds: usize,
    /// Seconds each einheit solve may take.
    pub(crate) time_limit: Option<f64>,
}

/// Columns fixed at values, `(column, value)`.
pub(crate) type Pins = Vec<(u32, f64)>;

/// The columns a probe fixes in each round's flat model.
pub(crate) type PinsFor<'a> = &'a dyn Fn(&FlatModel) -> Pins;

fn bound_or_gap(model: &Model, input: &Input, options: &Options<'_>) -> Result<Bound, SolveError> {
    Ok(bind_or_report(model, input, options)?)
}

/// The status a loop's outcome reports.
fn status_of(outcome: Outcome) -> Status {
    match outcome {
        Outcome::Optimal => Status::Optimal,
        Outcome::Infeasible => Status::Infeasible,
        Outcome::Unbounded => Status::Unbounded,
    }
}

fn realization(bound: &Bound) -> Vec<(String, String)> {
    bound
        .resolved
        .picks
        .iter()
        .map(|p| (p.instance.clone(), p.formulation.clone()))
        .collect()
}

fn solution_of(
    bound: &Bound,
    flat: &FlatModel,
    result: &Point,
    cuts: usize,
    notes: &[String],
    realization: Vec<(String, String)>,
) -> Solution {
    let values = flat
        .columns
        .iter()
        .zip(&result.x)
        .map(|(c, &v)| (c.name.clone(), v))
        .collect();
    let mut status = status_of(result.outcome);
    let mut notes = notes.to_vec();
    let relaxed: Vec<&str> = bound
        .resolved
        .picks
        .iter()
        .filter(|p| p.relaxes)
        .map(|p| p.instance.as_str())
        .collect();
    if !relaxed.is_empty() && status == Status::Optimal {
        status = Status::Bound;
        notes.push(format!(
            "{}: a relaxation was picked, so this is a bound",
            relaxed.join(", ")
        ));
    }
    Solution {
        status,
        objective: result.objective,
        values,
        x: result.x.clone(),
        picks: bound.resolved.picks.clone(),
        realization,
        cuts,
        notes,
        ran: Vec::new(),
        objectives: Vec::new(),
    }
}

/// Solve `problem` on einheit, running the root and lazy cut loops, or the column loop when a
/// pick generates its columns.
///
/// # Errors
/// [`SolveError`] when a column loop's bind fails or einheit stops without a proof.
/// Whether solving `problem` runs a column-generation loop: its columns are priced in as the solve
/// goes, so a row added over today's columns would not cover them.
pub(crate) fn generates_columns(problem: &Problem) -> Result<bool, SolveError> {
    let mut notes = Vec::new();
    Ok(ColumnLoop::of(
        problem.model(),
        problem.bound(),
        problem.registry(),
        &mut notes,
    )?
    .is_some())
}

pub(crate) fn solve(problem: &Problem, settings: &Settings) -> Result<Solution, SolveError> {
    let model = problem.model();
    let bound = problem.bound();
    let registry = problem.registry();
    let engine = Engine {
        time_limit: settings.time_limit,
    };
    let mut notes = Vec::new();
    if let Some(columns) = ColumnLoop::of(model, bound, registry, &mut notes)? {
        return columns.solution(
            model,
            problem.input(),
            &problem.options(),
            registry,
            &engine,
            &|f| f.clone(),
            notes,
        );
    }
    let cut_loop = CutLoop::of(model, bound, registry, &mut notes, settings.cuts);
    let (result, added) = cut_loop.solve(
        model,
        bound,
        &bound.flat,
        &engine,
        settings.rounds,
        &[],
        &mut notes,
    )?;
    let solution = solution_of(
        bound,
        &bound.flat,
        &result,
        added,
        &notes,
        realization(bound),
    );
    Ok(cut_loop.vouched(solution, registry))
}

/// Solve `problem`'s flat model as its linear relaxation: every column continuous and the
/// indicators left out. No loop runs.
///
/// # Errors
/// [`SolveError`] when einheit-lp stops without a proof.
pub(crate) fn relaxation(problem: &Problem, settings: &Settings) -> Result<Solution, SolveError> {
    let bound = problem.bound();
    let flat = &bound.flat;
    let engine = Engine {
        time_limit: settings.time_limit,
    };
    let (result, _) = engine.relaxation(flat, &[])?;
    let mut notes = Vec::new();
    let integral = flat
        .columns
        .iter()
        .any(|c| c.vtype != crate::lp::VarType::Continuous);
    if integral || !flat.indicators.is_empty() {
        notes.push(
            "the linear relaxation was solved: integrality and indicators are left out".to_owned(),
        );
    }
    Ok(solution_of(
        bound,
        flat,
        &result,
        0,
        &notes,
        realization(bound),
    ))
}

// ---------------------------------------------------------------------- cut loops ----------

/// The separators of one bound model, and the loops that apply them.
pub(crate) struct CutLoop {
    lazy: Vec<(String, Arc<dyn Separator>)>,
    strengthen: Vec<(String, Arc<dyn Separator>)>,
}

impl CutLoop {
    /// The loop `bound`'s picks need: every lazy separator, and with `strengthen` every `Cuts`
    /// reference whose predicates hold and whose name resolves.
    #[must_use]
    pub(crate) fn of(
        model: &Model,
        bound: &Bound,
        registry: &Registry,
        notes: &mut Vec<String>,
        strengthen: bool,
    ) -> CutLoop {
        let lazy = bound
            .resolved
            .lazies
            .iter()
            .filter_map(|(instance, spec)| {
                // Bind only picks lazy formulations whose separators this path runs.
                registry.separator(spec).map(|s| (instance.clone(), s))
            })
            .collect();
        let mut extra = Vec::new();
        if strengthen {
            for (instance, reference) in &bound.resolved.references {
                let node = model.node(*reference);
                if node.text("role") != Some("cuts") {
                    continue;
                }
                let id = node.text("id").unwrap_or("");
                if !holds(bound, *reference) {
                    notes.push(format!("{instance}: cuts {id} do not apply here"));
                    continue;
                }
                match registry.separator(&ref_spec(model, *reference)) {
                    Some(found) => extra.push((instance.clone(), found)),
                    None => notes.push(format!(
                        "{instance}: cuts {id} are not available here; solved without them"
                    )),
                }
            }
        }
        CutLoop {
            lazy,
            strengthen: extra,
        }
    }

    /// `solution` with its solve log, and demoted to `feasible` if a separator that is not
    /// einheit's own strengthened it: an invalid cut could have removed the optimum.
    #[must_use]
    pub(crate) fn vouched(&self, mut solution: Solution, registry: &Registry) -> Solution {
        let mut seen = HashSet::new();
        let mut foreign: Vec<String> = Vec::new();
        for (_, separator) in self.lazy.iter().chain(&self.strengthen) {
            if let Some(release) = registry.release(separator.id())
                && seen.insert(release.clone())
            {
                solution.ran.push(release);
            }
            if !registry.is_builtin(separator.id()) && !foreign.contains(&separator.id().to_owned())
            {
                foreign.push(separator.id().to_owned());
            }
        }
        foreign.sort();
        if !foreign.is_empty() && solution.status == Status::Optimal {
            solution.status = Status::Feasible;
            solution.notes.push(format!(
                "cuts from {} are not einheit's own, so this is not a proof",
                foreign.join(", ")
            ));
        }
        solution
    }

    /// Solve `flat` (this model, perhaps with port bounds applied) with both loops: the result,
    /// and how many rows the loops added.
    ///
    /// # Errors
    /// When einheit stops without a proof, a separator fails, or a lazy separator's port has no
    /// column.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve(
        &self,
        model: &Model,
        bound: &Bound,
        flat: &FlatModel,
        engine: &Engine,
        rounds: usize,
        fix: &[(u32, f64)],
        notes: &mut Vec<String>,
    ) -> Result<(Point, usize), SolveError> {
        let mut rows: Vec<Row> = Vec::new();
        let separators: Vec<&(String, Arc<dyn Separator>)> =
            self.strengthen.iter().chain(&self.lazy).collect();
        if !separators.is_empty() {
            let mut relaxed = flat.clone();
            for column in &mut relaxed.columns {
                column.vtype = crate::lp::VarType::Continuous;
            }
            let mut warm = Relaxation::default();
            for _ in 0..rounds {
                let model_now = with_rows(&relaxed, &rows);
                // Indicators need branch and bound even on continuous columns; the relaxation
                // proper is solved by einheit-lp, warm after each round's rows.
                let result = if relaxed.indicators.is_empty() {
                    warm.solve(&model_now, fix)?
                } else {
                    engine.solve(&model_now, fix)?
                };
                if result.outcome != Outcome::Optimal {
                    break;
                }
                let found =
                    self.cuts(&separators, model, bound, flat, &result, rows.len(), notes)?;
                if found.is_empty() {
                    break;
                }
                rows.extend(found);
            }
        }
        // The lazy separators run inside the search, as its lazy-constraint checks: every point
        // it would install is checked, and the rows they write join the search, so one search
        // proves the optimum of the completed formulation.
        let tally = Arc::new(Tally::default());
        let checks = self.lazy_checks(model, bound, flat, &tally)?;
        let lazy = in_tree::lazy_checks(checks).map_err(SolveError::Algorithm)?;
        let result = engine.solve_with(&with_rows(flat, &rows), fix, lazy);
        if let Some(failure) = tally.failure() {
            return Err(SolveError::Algorithm(failure));
        }
        Ok((result?, rows.len() + tally.added()))
    }

    /// The search's lazy-constraint checks for this loop's lazy separators, over `flat`'s
    /// columns, counting into `tally`.
    ///
    /// # Errors
    /// When a lazy separator's port is given an expression, which has no column to check.
    fn lazy_checks(
        &self,
        model: &Model,
        bound: &Bound,
        flat: &FlatModel,
        tally: &Arc<Tally>,
    ) -> Result<Vec<Check>, SolveError> {
        let mut checks = Vec::new();
        for (instance, separator) in &self.lazy {
            let Some(attach) = attach_of(bound, instance) else {
                continue;
            };
            let columns = port_columns(model, attach, flat).map_err(|port| {
                SolveError::Bind(BindError::TypeMismatch(format!(
                    "{instance}: the lazy cuts of {} read port {port}, which is given an \
                     expression; give it a variable instead",
                    separator.id()
                )))
            })?;
            checks.push(Check::new(
                model.node(attach).text("struct").unwrap_or("").to_owned(),
                inputs_of(bound, instance),
                columns,
                Arc::clone(separator),
                Arc::clone(tally),
            ));
        }
        Ok(checks)
    }

    /// The violated cuts at `result`, their rows numbered on from `start`.
    #[allow(clippy::too_many_arguments)]
    fn cuts(
        &self,
        separators: &[&(String, Arc<dyn Separator>)],
        model: &Model,
        bound: &Bound,
        flat: &FlatModel,
        result: &Point,
        start: usize,
        notes: &mut Vec<String>,
    ) -> Result<Vec<Row>, SolveError> {
        let mut rows = Vec::new();
        for (instance, separator) in separators {
            let Some(attach) = attach_of(bound, instance) else {
                continue;
            };
            let columns = match port_columns(model, attach, flat) {
                Ok(columns) => columns,
                Err(port) => {
                    if self.lazy.iter().any(|(_, s)| s.id() == separator.id()) {
                        return Err(SolveError::Bind(BindError::TypeMismatch(format!(
                            "{instance}: the lazy cuts of {} read port {port}, which is given an \
                             expression; give it a variable instead",
                            separator.id()
                        ))));
                    }
                    let note = format!(
                        "{instance}: cuts {} skipped — port {port} is given an expression",
                        separator.id()
                    );
                    if !notes.contains(&note) {
                        notes.push(note);
                    }
                    continue;
                }
            };
            let point: PortValues = columns
                .iter()
                .map(|(port, keys)| {
                    let values = keys
                        .iter()
                        .map(|(key, &col)| (key.clone(), result.x[col as usize]))
                        .collect();
                    (port.clone(), values)
                })
                .collect();
            let request = SeparationRequest {
                structure: model.node(attach).text("struct").unwrap_or("").to_owned(),
                inputs: inputs_of(bound, instance),
                point,
            };
            let cuts = separator
                .separate(&request)
                .map_err(|e| SolveError::Algorithm(format!("{}: {e}", separator.id())))?;
            for cut in cuts {
                if cut.violation(&request.point) <= 1e-9 {
                    continue;
                }
                let label = format!("{instance}.{}.cut{}", separator.id(), start + rows.len());
                rows.push(cut_row(&cut, &columns, label));
            }
        }
        Ok(rows)
    }
}

// ---------------------------------------------------------------------- column loop --------

/// Column generation for the picked formulations that price their local sets.
///
/// Each round binds the model with the local members generated so far, solves its linear
/// relaxation with the duals, and asks every pricer for members whose columns improve it. It ends
/// when none does. **Phase 1** minimizes artificial slack on every row instead, so the restricted
/// model need not start feasible: its duals price the columns that reach feasibility, and if none
/// does while slack remains, the model is infeasible. The last round's model is then solved as it
/// stands. That is the optimum when no column is integer, or when the result meets the
/// relaxation's bound; otherwise it is a feasible point (branch and price is not run).
pub(crate) struct ColumnLoop {
    pricers: Vec<(String, String, Arc<dyn Pricer>)>,
}

/// What a column loop ended with: the last round's bind and model, the result, and whether the
/// result is proven.
pub(crate) struct ColumnRun {
    /// The last round's bind.
    pub bound: Bound,
    /// The last round's model, shaped.
    pub flat: FlatModel,
    /// The model solved as it stands.
    pub result: Point,
    /// Whether that result is proven.
    pub proven: bool,
}

/// The artificial model of phase 1: `flat` with one non-negative slack per direction each row may
/// be violated in, and the objective replaced by their sum.
fn artificial(flat: &FlatModel) -> FlatModel {
    let mut out = flat.clone();
    let mut extra: Vec<Vec<(u32, f64)>> = vec![Vec::new(); flat.rows.len()];
    for (r, row) in flat.rows.iter().enumerate() {
        for (finite, sign) in [(row.lo.is_finite(), 1.0), (row.hi.is_finite(), -1.0)] {
            if finite {
                out.columns.push(Column {
                    name: format!("slack{r}{}", if sign > 0.0 { '+' } else { '-' }),
                    var: String::new(),
                    key: Elem::unit(),
                    lb: 0.0,
                    ub: f64::INFINITY,
                    vtype: crate::lp::VarType::Continuous,
                });
                extra[r].push((u32::try_from(out.columns.len() - 1).expect("fits"), sign));
            }
        }
    }
    for (row, more) in out.rows.iter_mut().zip(extra) {
        row.coeffs.extend(more);
    }
    let width = u32::try_from(out.columns.len()).expect("fits");
    let first = u32::try_from(flat.columns.len()).expect("fits");
    out.objective = (first..width).map(|j| (j, 1.0)).collect();
    out.offset = 0.0;
    out.sense = crate::lp::Sense::Minimize;
    out.indicators.clear();
    out
}

/// Whether an optimal result reaches the relaxation's bound within a relative 1e-9.
fn meets(result: &Point, bound: Option<f64>) -> bool {
    match (result.outcome, result.objective, bound) {
        (Outcome::Optimal, Some(objective), Some(bound)) => {
            (objective - bound).abs() <= 1e-9 * bound.abs().max(1.0)
        }
        _ => false,
    }
}

impl ColumnLoop {
    /// The column loop `bound`'s picks need, or `None` when no pick generates columns.
    ///
    /// # Errors
    /// When the picks need both lazy cuts and generated columns.
    pub(crate) fn of(
        model: &Model,
        bound: &Bound,
        registry: &Registry,
        notes: &mut Vec<String>,
    ) -> Result<Option<ColumnLoop>, SolveError> {
        if bound.resolved.pricers.is_empty() {
            return Ok(None);
        }
        if !bound.resolved.lazies.is_empty() {
            return Err(SolveError::Bind(BindError::TypeMismatch(
                "a model whose picks need both lazy cuts and generated columns is not solved \
                 yet; pick another formulation for one of them"
                    .to_owned(),
            )));
        }
        let pricers = bound
            .resolved
            .pricers
            .iter()
            .filter_map(|(instance, formulation, spec)| {
                // Bind only picks a formulation whose pricer this path runs.
                registry
                    .pricer(spec)
                    .map(|p| (instance.clone(), formulation.clone(), p))
            })
            .collect();
        if bound
            .resolved
            .references
            .iter()
            .any(|(_, r)| model.node(*r).text("role") == Some("cuts"))
        {
            notes.push("cuts are not run beside column generation; solved without them".to_owned());
        }
        Ok(Some(ColumnLoop { pricers }))
    }

    /// Run the loop and report the result as a [`Solution`].
    ///
    /// # Errors
    /// As [`ColumnLoop::run`], and when the integer model over the generated columns has no
    /// solution without that proving the model infeasible.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solution(
        &self,
        model: &Model,
        input: &Input,
        options: &Options<'_>,
        registry: &Registry,
        engine: &Engine,
        shape: &dyn Fn(&FlatModel) -> FlatModel,
        mut notes: Vec<String>,
    ) -> Result<Solution, SolveError> {
        let run = self.run(model, input, options, engine, shape, None, 500, &mut notes)?;
        if run.result.outcome == Outcome::Infeasible && !run.proven {
            return Err(SolveError::Solver(Stopped {
                status: Status::Unknown,
                message: "the integer model over the generated columns has no solution, which \
                          does not prove the model infeasible (a column never priced could \
                          complete one), and branch and price is not run"
                    .to_owned(),
            }));
        }
        let realized = realization(&run.bound);
        let mut solution = solution_of(&run.bound, &run.flat, &run.result, 0, &notes, realized);
        solution.ran = self
            .pricers
            .iter()
            .filter_map(|(_, _, p)| registry.release(p.id()))
            .collect();
        let mut foreign: Vec<&str> = self
            .pricers
            .iter()
            .map(|(_, _, p)| p.id())
            .filter(|id| !registry.is_builtin(id))
            .collect();
        foreign.sort_unstable();
        foreign.dedup();
        if !foreign.is_empty() && solution.status == Status::Optimal {
            solution.status = Status::Feasible;
            solution.notes.push(format!(
                "columns from {}, which is not einheit's own, cannot prove that none is missing",
                foreign.join(", ")
            ));
        }
        if solution.status == Status::Optimal && !run.proven {
            solution.status = Status::Feasible;
            solution.notes.push(
                "the integer optimum over the generated columns does not meet the relaxation's \
                 bound, so it is a feasible point, not a proven optimum"
                    .to_owned(),
            );
        }
        Ok(solution)
    }

    /// Generate columns, then solve. `shape` rewrites each round's flat model (a new objective,
    /// port bounds) and `pins(flat)` fixes columns in it.
    ///
    /// # Errors
    /// When the data stops binding, einheit stops without a proof, a pricer fails or returns
    /// members for a set that is not its formulation's, or no feasible restricted model is found.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn run(
        &self,
        model: &Model,
        input: &Input,
        options: &Options<'_>,
        engine: &Engine,
        shape: &dyn Fn(&FlatModel) -> FlatModel,
        pins: Option<PinsFor<'_>>,
        rounds: usize,
        notes: &mut Vec<String>,
    ) -> Result<ColumnRun, SolveError> {
        let mut local: HashMap<String, Vec<Elem>> = HashMap::new();
        let mut feasible = false;
        let mut lp_bound: Option<f64> = None;
        let mut converged = false;
        let mut last: Option<(Bound, FlatModel, Pins)> = None;
        for _ in 0..rounds {
            let mut round_input = input.clone();
            round_input.local = local
                .iter()
                .map(|(n, m)| (n.clone(), SetData::Members(m.clone())))
                .collect();
            let bound = bound_or_gap(model, &round_input, options)?;
            let flat = shape(&bound.flat);
            let fix = pins.map(|p| p(&flat)).unwrap_or_default();
            let mut duals: Option<Vec<f64>> = None;
            if !feasible {
                let (lp, y) = engine.relaxation(&artificial(&flat), &fix)?;
                if lp.outcome != Outcome::Optimal {
                    // The pins or bounds contradict each other.
                    let result = Point {
                        outcome: Outcome::Infeasible,
                        objective: None,
                        x: Vec::new(),
                    };
                    return Ok(ColumnRun {
                        bound,
                        flat,
                        result,
                        proven: true,
                    });
                }
                if lp.objective.unwrap_or(f64::INFINITY) <= 1e-9 {
                    feasible = true;
                }
                duals = Some(y);
            }
            if feasible {
                let (lp, y) = engine.relaxation(&flat, &fix)?;
                if lp.outcome != Outcome::Optimal {
                    return Ok(ColumnRun {
                        bound,
                        flat,
                        result: lp,
                        proven: true,
                    });
                }
                lp_bound = lp.objective;
                duals = Some(y);
            }
            let duals = duals.expect("one relaxation ran");
            let added = self.price(model, &bound, &flat, &duals, &mut local)?;
            if !added {
                if !feasible {
                    // Slack remains and no column removes it.
                    let result = Point {
                        outcome: Outcome::Infeasible,
                        objective: None,
                        x: Vec::new(),
                    };
                    return Ok(ColumnRun {
                        bound,
                        flat,
                        result,
                        proven: true,
                    });
                }
                converged = true;
                last = Some((bound, flat, fix));
                break;
            }
            last = Some((bound, flat, fix));
        }
        if !feasible {
            return Err(SolveError::Solver(Stopped {
                status: Status::Unknown,
                message: format!(
                    "the column loop found no feasible restricted model in {rounds} rounds"
                ),
            }));
        }
        let (bound, flat, fix) = last.expect("one round ran");
        if !converged {
            notes.push(format!(
                "the column loop stopped after {rounds} rounds, before converging"
            ));
        }
        let result = engine.solve(&flat, &fix)?;
        // Without integer columns the model is its relaxation, which the loop solved. With them
        // the model over the generated columns is a restriction: its optimum is proven only when
        // it meets the relaxation's bound, and it being unbounded makes the model unbounded.
        let integral = flat
            .columns
            .iter()
            .any(|c| c.vtype != crate::lp::VarType::Continuous);
        let proven = converged
            && (!integral || result.outcome == Outcome::Unbounded || meets(&result, lp_bound));
        Ok(ColumnRun {
            bound,
            flat,
            result,
            proven,
        })
    }

    /// Ask every pricer for new members; add them to `local`. `true` if any was new.
    fn price(
        &self,
        model: &Model,
        bound: &Bound,
        flat: &FlatModel,
        duals: &[f64],
        local: &mut HashMap<String, Vec<Elem>>,
    ) -> Result<bool, SolveError> {
        let mut added = false;
        for (instance, formulation, pricer) in &self.pricers {
            let prefix = format!("{instance}.{formulation}.");
            let mut by_family: RowDuals = HashMap::new();
            for (row, &dual) in flat.rows.iter().zip(duals) {
                if let Some(family) = row.family.strip_prefix(&prefix) {
                    by_family
                        .entry(family.to_owned())
                        .or_default()
                        .insert(row.key.clone(), dual);
                }
            }
            let owned = local_sets(model, &prefix);
            let members = owned
                .iter()
                .map(|n| {
                    let full = format!("{prefix}{n}");
                    (n.clone(), local.get(&full).cloned().unwrap_or_default())
                })
                .collect();
            let Some(attach) = attach_of(bound, instance) else {
                continue;
            };
            let request = PricingRequest {
                structure: model.node(attach).text("struct").unwrap_or("").to_owned(),
                inputs: inputs_of(bound, instance),
                duals: by_family,
                members,
            };
            let response = pricer
                .price(&request)
                .map_err(|e| SolveError::Algorithm(format!("{}: {e}", pricer.id())))?;
            for (set, new) in response.members {
                if !owned.contains(&set) {
                    let have = if owned.is_empty() {
                        "none".to_owned()
                    } else {
                        owned.join(", ")
                    };
                    return Err(SolveError::Bind(BindError::TypeMismatch(format!(
                        "{} returned members for {}, which is not a local set of \
                         {instance}.{formulation} ({have})",
                        pricer.id(),
                        crate::form::bind::py_repr(&set)
                    ))));
                }
                let target = local.entry(format!("{prefix}{set}")).or_default();
                let mut seen: HashSet<Elem> = target.iter().cloned().collect();
                for member in new {
                    if seen.insert(member.clone()) {
                        target.push(member);
                        added = true;
                    }
                }
            }
        }
        Ok(added)
    }
}

// ---------------------------------------------------------------------- one structure ------

/// How [`solve_structure`] runs.
pub struct StructureOptions<'a> {
    /// The structure's default formulation, which checks an oracle's answer.
    pub default: &'a str,
    /// Bounds on the instance's ports, by port and key.
    pub ports: Option<&'a PortBounds>,
    /// A formulation to solve it with; `None` tries the algorithms first.
    pub select: Option<&'a str>,
    /// Whether algorithms are tried first.
    pub algorithms: bool,
    /// Whether strengthening cuts run.
    pub cuts: bool,
    /// Seconds each einheit solve may take.
    pub time_limit: Option<f64>,
}

/// The instance every one-structure model attaches its structure as.
pub const INSTANCE: &str = "s";

/// `flat` with the given port bounds applied to the instance's port columns.
fn bounded(flat: &FlatModel, ports: Option<&PortBounds>) -> FlatModel {
    let mut out = flat.clone();
    let Some(ports) = ports else {
        return out;
    };
    let prefix = format!("{INSTANCE}.");
    for column in &mut out.columns {
        let port = column.var.strip_prefix(&prefix).unwrap_or(&column.var);
        if let Some(&(lo, hi)) = ports.get(port).and_then(|b| b.get(&column.key)) {
            column.lb = column.lb.max(lo);
            column.ub = column.ub.min(hi);
        }
    }
    out
}

/// Solve one structure on its own: `model` attaches it as instance `s` with its cost ports in the
/// objective, `input` holds its data, `options.ports` bounds its ports.
///
/// Algorithms are tried first (unless `options.algorithms` is off or a formulation is selected):
/// the first whose predicates hold and whose name resolves; its answer is accepted only if the
/// default formulation confirms it. Otherwise the formulations solve it.
///
/// # Errors
/// As [`form::solve`](super::solve).
pub fn solve_structure(
    model: &Model,
    input: &Input,
    registry: &Registry,
    options: &StructureOptions<'_>,
) -> Result<Solution, SolveError> {
    let engine = Engine {
        time_limit: options.time_limit,
    };
    let mut notes = Vec::new();
    if options.algorithms
        && options.select.is_none()
        && let Some(answer) = try_algorithms(model, input, registry, options, &engine, &mut notes)?
    {
        return Ok(answer);
    }
    let choice: Selection = options
        .select
        .map(|s| HashMap::from([(INSTANCE.to_owned(), s.to_owned())]))
        .unwrap_or_default();
    let runs = runnable_specs(model, registry);
    let bind_options = Options {
        mode: BindMode::Demand,
        select: &choice,
        runs: &runs,
        indicators: true,
    };
    let bound = bound_or_gap(model, input, &bind_options)?;
    if let Some(columns) = ColumnLoop::of(model, &bound, registry, &mut notes)? {
        let shape = |f: &FlatModel| bounded(f, options.ports);
        return columns.solution(
            model,
            input,
            &bind_options,
            registry,
            &engine,
            &shape,
            notes,
        );
    }
    let flat = bounded(&bound.flat, options.ports);
    let cut_loop = CutLoop::of(model, &bound, registry, &mut notes, options.cuts);
    let (result, added) = cut_loop.solve(model, &bound, &flat, &engine, 50, &[], &mut notes)?;
    Ok(solution_of(
        &bound,
        &flat,
        &result,
        added,
        &notes,
        realization(&bound),
    ))
}

fn try_algorithms(
    model: &Model,
    input: &Input,
    registry: &Registry,
    options: &StructureOptions<'_>,
    engine: &Engine,
    notes: &mut Vec<String>,
) -> Result<Option<Solution>, SolveError> {
    let choice = HashMap::from([(INSTANCE.to_owned(), options.default.to_owned())]);
    let none = HashSet::new();
    let bind_options = Options {
        mode: BindMode::Demand,
        select: &choice,
        runs: &none,
        indicators: false,
    };
    let bound = bound_or_gap(model, input, &bind_options)?;
    let flat = bounded(&bound.flat, options.ports);
    let Some(attach) = attach_of(&bound, INSTANCE) else {
        return Ok(None);
    };
    let columns = match port_columns(model, attach, &flat) {
        Ok(columns) => columns,
        Err(port) => {
            notes.push(format!(
                "{INSTANCE}: algorithms skipped — port {port} is given an expression"
            ));
            return Ok(None);
        }
    };
    for (instance, reference) in &bound.resolved.references {
        let node = model.node(*reference);
        if node.text("role") != Some("oracle") {
            continue;
        }
        let id = node.text("id").unwrap_or("");
        if !holds(&bound, *reference) {
            notes.push(format!(
                "{instance}: algorithm {id} does not apply to this data"
            ));
            continue;
        }
        let Some(oracle) = registry.oracle(&ref_spec(model, *reference)) else {
            let at = node
                .text("version")
                .map(|v| format!(" at a version meeting {v}"))
                .unwrap_or_default();
            notes.push(format!(
                "{instance}: algorithm {id} is not available here{at}; the formulations stand in"
            ));
            continue;
        };
        let bounds: PortBounds = columns
            .iter()
            .map(|(port, keys)| {
                let entries = keys
                    .iter()
                    .map(|(key, &col)| {
                        let c = &flat.columns[col as usize];
                        (key.clone(), (c.lb, c.ub))
                    })
                    .collect();
                (port.clone(), entries)
            })
            .collect();
        let request = OracleRequest {
            structure: model.node(attach).text("struct").unwrap_or("").to_owned(),
            inputs: inputs_of(&bound, instance),
            ports: bounds,
        };
        let response = match oracle.solve(&request) {
            Ok(response) => response,
            Err(message) => {
                notes.push(format!(
                    "{instance}: algorithm {id} answered inapplicable ({message})"
                ));
                continue;
            }
        };
        if response.status != OracleStatus::Optimal {
            let why = if response.message.is_empty() {
                String::new()
            } else {
                format!(" ({})", response.message)
            };
            notes.push(format!(
                "{instance}: algorithm {id} answered {}{why}",
                response.status.as_str()
            ));
            continue;
        }
        let Some(checked) = validate(model, attach, &flat, &columns, &response.ports, engine)?
        else {
            notes.push(format!(
                "{instance}: algorithm {id} returned a point the default formulation refutes; \
                 rejected"
            ));
            continue;
        };
        // The boundary checks the point and its cost, not that it is optimal: only einheit's own
        // oracles may claim a proven optimum, anything else yields a validated feasible point.
        let proven = oracle.exact() && registry.is_builtin(oracle.id());
        let values = flat
            .columns
            .iter()
            .zip(&checked.x)
            .map(|(c, &v)| (c.name.clone(), v))
            .collect();
        return Ok(Some(Solution {
            status: if proven {
                Status::Optimal
            } else {
                Status::Feasible
            },
            objective: checked.objective,
            values,
            x: checked.x.clone(),
            picks: bound.resolved.picks.clone(),
            realization: vec![(instance.clone(), id.to_owned())],
            cuts: 0,
            notes: notes.clone(),
            ran: registry.release(oracle.id()).into_iter().collect(),
            objectives: Vec::new(),
        }));
    }
    Ok(None)
}

/// The trust boundary: the default formulation with the oracle's non-cost ports pinned must be
/// feasible, and its optimal cost there must be the cost the oracle claims.
fn validate(
    model: &Model,
    attach: u32,
    flat: &FlatModel,
    columns: &PortColumns,
    claimed: &PortValues,
    engine: &Engine,
) -> Result<Option<Point>, SolveError> {
    let costs: HashSet<String> = model
        .children(attach)
        .iter()
        .filter(|&&c| {
            model.node(c).kind == Kind::Port && model.node(c).text("port_kind") == Some("cost")
        })
        .map(|&c| name(model, c).rsplit('.').next().unwrap_or("").to_owned())
        .collect();
    let mut pins = Vec::new();
    for (port, keys) in columns {
        if costs.contains(port) {
            continue;
        }
        let Some(values) = claimed.get(port) else {
            return Ok(None);
        };
        let same_keys =
            values.len() == keys.len() && keys.keys().all(|key| values.contains_key(key));
        if !same_keys {
            return Ok(None);
        }
        for (key, &col) in keys {
            pins.push((col, values[key]));
        }
    }
    pins.sort_unstable_by_key(|&(c, _)| c);
    let result = engine.solve(flat, &pins)?;
    if result.outcome != Outcome::Optimal {
        return Ok(None);
    }
    for port in &costs {
        let empty = HashMap::new();
        let claimed = claimed.get(port).unwrap_or(&empty);
        for (key, &col) in columns.get(port).unwrap_or(&HashMap::new()) {
            let Some(&cost) = claimed.get(key) else {
                return Ok(None);
            };
            if (result.x[col as usize] - cost).abs() > TOL * cost.abs().max(1.0) {
                return Ok(None);
            }
        }
    }
    Ok(Some(result))
}
