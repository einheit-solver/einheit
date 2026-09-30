//! Flattening — a model read against its data, every binder expanded into columns and rows.
//!
//! The layout is deterministic and is the same one the Python frontend produces, entry for entry
//! and bit for bit, so that one artifact has one flat model whoever flattens it:
//!
//! - **columns**: every `VarDecl` in node order, each over its whole index set in member order;
//!   a binary column's box is clamped to `[0, 1]`;
//! - **rows**: the constraint roots in order, a family's rows in its domain's member order, each
//!   `lo ≤ Σ coef·x ≤ hi` with coefficients sorted by column, exact zeros dropped, `-0.0` written
//!   `0.0`. A row whose terms all cancel is kept;
//! - **indicators**: a constraint whose body is an `Indicator` is `x[col] = active ⇒ row`, named
//!   and ordered as rows are. Its condition is a binary column (`active` true) or one minus one
//!   (`active` false); the constant 1 makes it an ordinary row, the constant 0 drops it;
//! - **member order**: a leaf keeps its data order, a product nests its factors left to right, a
//!   union keeps first occurrences, a filter and an intersection keep the order they restrict;
//! - **arithmetic**: a coefficient is accumulated in walk order, a division `a / b` is computed as
//!   `a · (1 / b)`, and a sum starts from `0.0` — the same operations in the same order, which is
//!   what makes the two flatteners agree to the last bit rather than to a tolerance.
//!
//! With structures, a **selection** first picks one formulation per attached instance — the
//! caller's pick where given; else the first eligible formulation whose `when=` predicates hold;
//! else the `default` if eligible; else the first eligible one. A formulation is eligible when
//! every optional input it reads is present, it needs no lazy cuts, and the consumer enforces the
//! indicators it states ([`flatten_enforcing`]), and a declared relaxation
//! (`relaxes`) never is: it bounds the structure, so it is flattened only when asked for, and
//! [`Flattened::relaxed`] says so. Only what the picks leave is flattened: every plain statement,
//! each instance's ports, and the picked formulation's statements, recursively. An unpicked
//! formulation contributes no column, no row, and no data demand.
//!
//! An environment is the stack of enclosing binder values, innermost **last**; de Bruijn index `k`
//! reads entry `len − 1 − k`. Each entry carries the set it ranges over, which is what resolves a
//! projection's axis. A set node that references only its `d` innermost binders is memoised by its
//! last `d` entries, so a parametric filter runs once per value of the binder it depends on.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

use einheit_lp::{BuildError, Lp, LpBuilder, Sense, VarType};
use einheit_mip::{Indicator as MipIndicator, MipModel};

use crate::data::{Data, Elem, Entry};
use crate::ir::{Atom, Attr, Kind, Model};

/// Why a model and its data do not flatten.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlattenError {
    /// The data file was bound for another model.
    ForeignData {
        /// The fingerprint of the model being flattened.
        model: String,
        /// The fingerprint the data file names.
        data: String,
    },
    /// The data does not cover the model (a missing set or entry, or an element outside its set).
    Gap(String),
    /// An expression is not linear once its data is bound.
    Nonlinear(String),
    /// The model is malformed in a way its schema cannot express (a name used twice, say).
    Model(String),
    /// A selection names an instance or a formulation the model does not have.
    Selection(String),
    /// The objective pushes an epigraph cost port against its sense, so it would not be tight.
    CostPortSign(String),
}

impl fmt::Display for FlattenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FlattenError::ForeignData { model, data } => write!(
                f,
                "the data file was bound for model {data}, not for this model ({model})"
            ),
            FlattenError::Gap(m) => write!(f, "the data does not cover the model: {m}"),
            FlattenError::Nonlinear(m) => write!(f, "not linear: {m}"),
            FlattenError::Model(m) => write!(f, "malformed model: {m}"),
            FlattenError::Selection(m) => write!(f, "bad selection: {m}"),
            FlattenError::CostPortSign(port) => write!(
                f,
                "the objective pushes cost port {port} against its sense, so it would not be tight"
            ),
        }
    }
}

impl std::error::Error for FlattenError {}

/// One decision variable of the flat model.
#[derive(Debug, Clone, PartialEq)]
pub struct Column {
    /// `x[u,v]`, or `x` for a scalar.
    pub name: String,
    /// The declaration's name.
    pub var: String,
    /// Lower bound.
    pub lb: f64,
    /// Upper bound.
    pub ub: f64,
    /// Continuous, integer or binary.
    pub vtype: VarType,
}

/// One constraint `lo ≤ Σ coef·x[col] ≤ hi`.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// `conserve[a]`, or the constraint's name, or `c<position>` when it has none.
    pub name: String,
    /// `(column, coefficient)`, sorted by column, no exact zeros.
    pub coeffs: Vec<(u32, f64)>,
    /// Lower bound (may be `-inf`).
    pub lo: f64,
    /// Upper bound (may be `inf`).
    pub hi: f64,
}

/// `x[column] = active ⇒ row`: a row that holds only where a binary column takes its active
/// value. A solver enforces it natively; without a bound it has no linear form.
#[derive(Debug, Clone, PartialEq)]
pub struct Indicator {
    /// The binary column that switches the row.
    pub column: u32,
    /// `true`: the row holds where the column is 1; `false`: where it is 0.
    pub active: bool,
    /// The row it switches.
    pub row: Row,
}

/// Why a flat model does not become an einheit [`Lp`].
#[derive(Debug, Clone, PartialEq)]
pub enum ToLpError {
    /// The builder refused the model (a crossed variable box, say).
    Build(BuildError),
    /// The model states indicators, which an [`Lp`] cannot hold ([`FlatModel::to_model`] carries
    /// them).
    Indicators(usize),
}

impl fmt::Display for ToLpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ToLpError::Build(e) => write!(f, "{e}"),
            ToLpError::Indicators(n) => write!(
                f,
                "the model states {n} indicator constraints, which an LP cannot hold"
            ),
        }
    }
}

impl std::error::Error for ToLpError {}

/// A bound, fully expanded model.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatModel {
    /// The columns.
    pub columns: Vec<Column>,
    /// The rows.
    pub rows: Vec<Row>,
    /// The objective sense (minimize when the model states no objective).
    pub sense: Sense,
    /// `(column, coefficient)` of the objective, sorted by column, no exact zeros.
    pub objective: Vec<(u32, f64)>,
    /// The objective's constant term.
    pub offset: f64,
    /// The indicators, in statement order.
    pub indicators: Vec<Indicator>,
}

impl FlatModel {
    /// The flat model as an einheit [`Lp`], integrality included.
    ///
    /// # Errors
    /// [`ToLpError::Build`] when a declared variable box is crossed (`lb > ub`), and
    /// [`ToLpError::Indicators`] when the model states an indicator, which an [`Lp`] cannot hold
    /// ([`to_model`](Self::to_model) carries them).
    pub fn to_lp(&self, name: &str) -> Result<Lp, ToLpError> {
        if !self.indicators.is_empty() {
            return Err(ToLpError::Indicators(self.indicators.len()));
        }
        self.rows_lp(name).map_err(ToLpError::Build)
    }

    /// The flat model as an einheit-mip [`MipModel`]: the rows as an [`Lp`], with integrality, and
    /// the indicators over its columns, which einheit-mip enforces ([`einheit_mip::solve_model`]).
    ///
    /// # Errors
    /// [`BuildError`] when a declared variable box is crossed (`lb > ub`).
    pub fn to_model(&self, name: &str) -> Result<MipModel, BuildError> {
        let lp = self.rows_lp(name)?;
        let indicators = self
            .indicators
            .iter()
            .map(|i| MipIndicator {
                z: i.column as usize,
                active: i.active,
                cols: i.row.coeffs.iter().map(|&(c, _)| c as usize).collect(),
                vals: i.row.coeffs.iter().map(|&(_, v)| v).collect(),
                lo: i.row.lo,
                hi: i.row.hi,
            })
            .collect();
        Ok(MipModel { lp, indicators })
    }

    /// The rows, objective and integrality as an [`Lp`], the indicators left out.
    fn rows_lp(&self, name: &str) -> Result<Lp, BuildError> {
        let mut builder = LpBuilder::new().named(name);
        builder.sense(self.sense).objective_offset(self.offset);
        let mut objective = vec![0.0; self.columns.len()];
        for &(col, coef) in &self.objective {
            objective[col as usize] = coef;
        }
        let refs: Vec<_> = self
            .columns
            .iter()
            .zip(&objective)
            .map(|(c, &obj)| builder.add_var(c.name.clone(), obj, c.lb, c.ub))
            .collect();
        let mut coeffs = Vec::new();
        for row in &self.rows {
            coeffs.clear();
            coeffs.extend(row.coeffs.iter().map(|&(col, v)| (refs[col as usize], v)));
            builder.add_constraint(row.name.clone(), &coeffs, row.lo, row.hi);
        }
        let mut lp = builder.build()?;
        lp.col_type = self.columns.iter().map(|c| c.vtype).collect();
        Ok(lp)
    }

    /// The objective at `x` (one value per column).
    #[must_use]
    pub fn objective_value(&self, x: &[f64]) -> f64 {
        self.offset
            + self
                .objective
                .iter()
                .map(|&(col, coef)| coef * x[col as usize])
                .sum::<f64>()
    }
}

/// Instance name → the formulation it is flattened with.
pub type Selection = HashMap<String, String>;

/// A flat model and the formulation picked for every attached instance, in model order.
#[derive(Debug, Clone, PartialEq)]
pub struct Flattened {
    /// The flat model.
    pub flat: FlatModel,
    /// `(instance, formulation)` for every attached instance — what the flattening chose.
    pub picks: Vec<(String, String)>,
    /// The instances flattened at a declared relaxation: the model bounds the structure there
    /// rather than encoding it, so its optimum is a bound.
    pub relaxed: Vec<String>,
}

/// Flatten `model` against `data`, every attached instance at its default formulation.
///
/// # Errors
/// [`FlattenError`] when the data was bound for another model, does not cover this one, or makes
/// an expression nonlinear.
pub fn flatten(model: &Model, data: &Data) -> Result<FlatModel, FlattenError> {
    flatten_with(model, data, &Selection::new()).map(|f| f.flat)
}

/// Flatten `model` against `data` with the formulations `select` picks, for a consumer that
/// enforces no indicator.
///
/// # Errors
/// As [`flatten`], and [`FlattenError::Selection`] when `select` names an instance or a
/// formulation the model does not have.
pub fn flatten_with(
    model: &Model,
    data: &Data,
    select: &Selection,
) -> Result<Flattened, FlattenError> {
    flatten_enforcing(model, data, select, &[])
}

/// Flatten `model` against `data` with the formulations `select` picks, for a consumer that
/// enforces the constraint kinds `enforces` names natively (`"indicator"`): a formulation stating
/// one it does not is never picked.
///
/// # Errors
/// As [`flatten_with`].
pub fn flatten_enforcing(
    model: &Model,
    data: &Data,
    select: &Selection,
    enforces: &[&str],
) -> Result<Flattened, FlattenError> {
    if data.model != model.fingerprint() {
        return Err(FlattenError::ForeignData {
            model: model.fingerprint().to_owned(),
            data: data.model.clone(),
        });
    }
    let mut ev = Evaluator::new(model);
    ev.check_closed_declarations()?;
    ev.check_names()?;
    // Every supplied leaf is loaded first: the picks depend on the data, through the predicates.
    ev.load(data)?;
    let present = |leaf: u32| {
        let name = model.node(leaf).text("name").unwrap_or("");
        data.entries.contains_key(name)
    };
    let resolved = resolve(
        model,
        select,
        &mut |p| ev.truth(p, &mut Vec::new()),
        &present,
        enforces.contains(&"indicator"),
    )?;
    let mut roots = resolved.statements.clone();
    roots.extend(&resolved.ports);
    roots.extend(&resolved.predicates);
    let order = model.reachable(&roots);
    ev.check(data, &order)?;
    let columns = ev.build_columns(&order)?;
    let (rows, indicators, sense, objective) = ev.emit(&resolved.statements, &columns)?;
    let (coeffs, offset) = match objective {
        Some(Scalar::Lin(form)) => (sorted_terms(&form.terms), form.constant),
        Some(Scalar::Num(v)) => (Vec::new(), v),
        None => (Vec::new(), 0.0),
    };
    let flat = FlatModel {
        columns,
        rows,
        sense,
        objective: coeffs,
        offset: offset + 0.0,
        indicators,
    };
    ev.check_cost_ports(&resolved.ports, &flat)?;
    Ok(Flattened {
        flat,
        picks: resolved.picks,
        relaxed: resolved.relaxed,
    })
}

/// What a selection leaves: the statements and ports to flatten, the predicates read to make the
/// picks (their data is demanded), and each pick.
struct Resolved {
    statements: Vec<u32>,
    ports: Vec<u32>,
    predicates: Vec<u32>,
    picks: Vec<(String, String)>,
    relaxed: Vec<String>,
}

/// What a formulation's algorithm reference asks of its consumer, as a report says it.
fn algorithm_need(model: &Model, reference: u32) -> String {
    let node = model.node(reference);
    let id = node.text("id").unwrap_or("");
    match node.text("role") {
        Some("pricing") => format!("the pricing of {id}"),
        _ => format!("the lazy cuts of {id}"),
    }
}

/// A formulation's children by role: statements, applicability predicates, and the algorithms
/// it needs run (lazy separators, pricers) — every `AlgorithmRef` among them.
struct Parts {
    statements: Vec<u32>,
    predicates: Vec<u32>,
    lazies: Vec<u32>,
    /// Whether a statement is an indicator, which only a consumer enforcing them runs.
    indicators: bool,
}

/// Whether `statement` (a constraint or a family) has an indicator as its body.
fn states_indicator(model: &Model, statement: u32) -> bool {
    let body = match model.node(statement).kind {
        Kind::Constraint => model.children(statement).first(),
        Kind::ConstraintFam => model.children(statement).get(1),
        _ => None,
    };
    body.is_some_and(|&b| model.node(b).kind == Kind::Indicator)
}

/// The optional `ParamDecl`s `statements` read — not through a nested `StructAttach`, whose own
/// selection weighs what its formulations read.
fn optional_inputs(model: &Model, statements: &[u32]) -> Vec<u32> {
    let mut seen = HashSet::new();
    let mut found = Vec::new();
    let mut stack: Vec<u32> = statements.iter().rev().copied().collect();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = model.node(id);
        if node.kind == Kind::StructAttach {
            continue;
        }
        if node.kind == Kind::ParamDecl && matches!(node.attr("optional"), Some(Attr::Bool(true))) {
            found.push(id);
        }
        stack.extend(model.children(id).iter().rev());
    }
    found
}

fn parts(model: &Model, formulation: u32) -> Parts {
    let mut split = Parts {
        statements: Vec::new(),
        predicates: Vec::new(),
        lazies: Vec::new(),
        indicators: false,
    };
    for &child in model.children(formulation) {
        match model.node(child).kind {
            Kind::Constraint | Kind::ConstraintFam | Kind::StructAttach => {
                split.statements.push(child);
                split.indicators |= states_indicator(model, child);
            }
            Kind::Rel => split.predicates.push(child),
            Kind::AlgorithmRef => split.lazies.push(child),
            _ => {}
        }
    }
    split
}

/// Resolve every attached instance to one formulation, by the frontend's static policy:
///
/// 1. the selection's pick, where given, whatever its predicates say — refused only when it
///    needs lazy cuts or generates its columns, since this reader runs no cut or column loop;
/// 2. else the first eligible formulation, in declaration order, whose predicates all hold —
///    one without predicates is only ever picked by name;
/// 3. else the default, if eligible;
/// 4. else the first eligible formulation;
/// 5. else the instance is refused, with what each exact formulation lacks.
///
/// Eligible: every optional input it reads is present (`present`), it needs no algorithm this
/// reader would have to run, the consumer enforces the indicators it states (`native`), and it is
/// not a declared relaxation. `holds` evaluates a predicate on the bound data.
fn resolve(
    model: &Model,
    select: &Selection,
    holds: &mut dyn FnMut(u32) -> Result<bool, FlattenError>,
    present: &dyn Fn(u32) -> bool,
    native: bool,
) -> Result<Resolved, FlattenError> {
    struct Walk<'a, 'h> {
        model: &'a Model,
        select: &'a Selection,
        holds: &'h mut dyn FnMut(u32) -> Result<bool, FlattenError>,
        present: &'a dyn Fn(u32) -> bool,
        native: bool,
        used: HashSet<String>,
        out: Resolved,
    }

    impl Walk<'_, '_> {
        fn visit(&mut self, id: u32) -> Result<(), FlattenError> {
            let model = self.model;
            let node = model.node(id);
            if node.kind != Kind::StructAttach {
                self.out.statements.push(id);
                return Ok(());
            }
            let instance = node.text("name").unwrap_or("").to_owned();
            let mut forms: Vec<(&str, u32)> = Vec::new();
            let mut relaxations: Vec<&str> = Vec::new();
            let mut default = None;
            for &child in model.attach_parts(id) {
                let part = model.node(child);
                match part.kind {
                    Kind::Formulation => {
                        let name = part.text("name").unwrap_or("");
                        forms.push((name, child));
                        if matches!(part.attr("relaxes"), Some(Attr::Bool(true))) {
                            relaxations.push(name);
                        } else if matches!(part.attr("default"), Some(Attr::Bool(true))) {
                            default = Some(name);
                        }
                    }
                    Kind::Port => self.out.ports.push(child),
                    Kind::AlgorithmRef => {
                        self.out.predicates.extend(model.children(child));
                    }
                    _ => {}
                }
            }
            let default = default
                .or_else(|| {
                    forms
                        .iter()
                        .map(|(n, _)| *n)
                        .find(|n| !relaxations.contains(n))
                })
                .ok_or_else(|| {
                    FlattenError::Model(format!("{instance} has no exact formulation"))
                })?;
            let split: Vec<(&str, u32, Parts)> = forms
                .iter()
                .map(|&(n, f)| (n, f, parts(model, f)))
                .collect();
            for (_, _, piece) in &split {
                self.out.predicates.extend(&piece.predicates);
            }
            let picked = if let Some(wanted) = self.select.get(&instance) {
                self.used.insert(instance.clone());
                let Some((name, _, piece)) = split.iter().find(|(n, _, _)| n == wanted) else {
                    return Err(FlattenError::Selection(format!(
                        "instance {instance} has no formulation {wanted}"
                    )));
                };
                if let Some(&first) = piece.lazies.first() {
                    return Err(FlattenError::Selection(format!(
                        "{instance}.{name} needs {}, which this reader cannot run",
                        algorithm_need(model, first)
                    )));
                }
                if piece.indicators && !self.native {
                    return Err(FlattenError::Selection(format!(
                        "{instance}.{name} states indicator constraints, which this consumer \
                         cannot enforce"
                    )));
                }
                *name
            } else {
                // Eligible: every optional input it reads is present, and it needs no algorithm
                // (this reader runs no cut or column loop).
                let lacks: Vec<Vec<String>> = split
                    .iter()
                    .map(|(_, _, piece)| {
                        let mut missing: Vec<String> = optional_inputs(model, &piece.statements)
                            .into_iter()
                            .filter(|&leaf| !(self.present)(leaf))
                            .map(|leaf| model.node(leaf).text("name").unwrap_or("").to_owned())
                            .collect();
                        missing.extend(piece.lazies.iter().map(|&r| algorithm_need(model, r)));
                        if piece.indicators && !self.native {
                            missing.push("indicator constraints".to_owned());
                        }
                        missing
                    })
                    .collect();
                // A relaxation only bounds the structure: picked when asked for, never else.
                let usable: Vec<bool> = split
                    .iter()
                    .zip(&lacks)
                    .map(|((n, _, _), l)| l.is_empty() && !relaxations.contains(n))
                    .collect();
                let mut preferred = None;
                for (k, (name, _, piece)) in split.iter().enumerate() {
                    if *name == default || piece.predicates.is_empty() || !usable[k] {
                        continue;
                    }
                    let mut all = true;
                    for &p in &piece.predicates {
                        if !(self.holds)(p)? {
                            all = false;
                            break;
                        }
                    }
                    if all {
                        preferred = Some(*name);
                        break;
                    }
                }
                let default_eligible = split
                    .iter()
                    .position(|(n, _, _)| *n == default)
                    .is_some_and(|k| usable[k]);
                let available = split
                    .iter()
                    .enumerate()
                    .find(|(k, _)| usable[*k])
                    .map(|(_, (n, _, _))| *n);
                match (preferred, default_eligible, available) {
                    (Some(name), _, _) => name,
                    (None, true, _) => default,
                    (None, false, Some(name)) => name,
                    (None, false, None) => {
                        let needs: Vec<String> = split
                            .iter()
                            .zip(&lacks)
                            .filter(|((n, _, _), _)| !relaxations.contains(n))
                            .map(|((n, _, _), l)| format!("{n} needs {}", l.join(", ")))
                            .collect();
                        return Err(FlattenError::Selection(format!(
                            "no formulation of {instance} is eligible ({})",
                            needs.join("; ")
                        )));
                    }
                }
            };
            if relaxations.contains(&picked) {
                self.out.relaxed.push(instance.clone());
            }
            self.out.picks.push((instance, picked.to_owned()));
            let chosen = split
                .iter()
                .find(|(n, _, _)| *n == picked)
                .map(|(_, _, piece)| piece.statements.clone())
                .unwrap_or_default();
            for child in chosen {
                self.visit(child)?;
            }
            Ok(())
        }
    }

    let mut walk = Walk {
        model,
        select,
        holds,
        present,
        native,
        used: HashSet::new(),
        out: Resolved {
            statements: Vec::new(),
            ports: Vec::new(),
            predicates: Vec::new(),
            picks: Vec::new(),
            relaxed: Vec::new(),
        },
    };
    for &root in model.roots() {
        walk.visit(root)?;
    }
    let mut unknown: Vec<&str> = select
        .keys()
        .filter(|k| !walk.used.contains(*k))
        .map(String::as_str)
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Err(FlattenError::Selection(format!(
            "no attached instance {}",
            unknown.join(", ")
        )));
    }
    Ok(walk.out)
}

// ------------------------------------------------------------------------- the evaluator ------

/// An evaluated set: members in order, plus a membership index.
#[derive(Debug)]
struct ESet {
    items: Vec<Elem>,
    members: HashSet<Elem>,
}

impl ESet {
    fn of(items: Vec<Elem>) -> Rc<ESet> {
        let members = items.iter().cloned().collect();
        Rc::new(ESet { items, members })
    }
}

/// An affine form `constant + Σ coef·column`.
#[derive(Debug, Clone, Default)]
struct LinForm {
    constant: f64,
    terms: HashMap<u32, f64>,
}

/// The value of a scalar node: a number, or an affine form over columns.
#[derive(Debug, Clone)]
enum Scalar {
    Num(f64),
    Lin(Rc<LinForm>),
}

/// An in-place running sum `Σ factor·value`, in the order values arrive.
#[derive(Default)]
struct Accumulator {
    form: LinForm,
}

impl Accumulator {
    fn add(&mut self, value: &Scalar, factor: f64) {
        match value {
            Scalar::Num(v) => self.form.constant += v * factor,
            Scalar::Lin(f) => {
                self.form.constant += f.constant * factor;
                for (&col, &coef) in &f.terms {
                    *self.form.terms.entry(col).or_insert(0.0) += coef * factor;
                }
            }
        }
    }

    fn result(self) -> Scalar {
        if self.form.terms.is_empty() {
            Scalar::Num(self.form.constant)
        } else {
            Scalar::Lin(Rc::new(self.form))
        }
    }
}

fn scale(value: &Scalar, factor: f64) -> Scalar {
    match value {
        Scalar::Num(v) => Scalar::Num(v * factor),
        Scalar::Lin(f) => Scalar::Lin(Rc::new(LinForm {
            constant: f.constant * factor,
            terms: f.terms.iter().map(|(&c, &v)| (c, v * factor)).collect(),
        })),
    }
}

type Env = Vec<(Elem, u32)>;

struct ParamTable {
    name: String,
    values: HashMap<Elem, f64>,
    has_default: bool,
}

struct Evaluator<'m> {
    model: &'m Model,
    depths: Vec<usize>,
    leaf_sets: HashMap<u32, Rc<ESet>>,
    params: HashMap<u32, ParamTable>,
    columns: HashMap<u32, HashMap<Elem, u32>>,
    set_memo: HashMap<(u32, Env), Rc<ESet>>,
    closed_memo: HashMap<u32, Scalar>,
    defaults: HashMap<u32, Scalar>,
}

fn gap<T>(message: String) -> Result<T, FlattenError> {
    Err(FlattenError::Gap(message))
}

fn is_element(kind: Kind) -> bool {
    matches!(kind, Kind::IndexSym | Kind::ElementRef | Kind::Project)
}

impl<'m> Evaluator<'m> {
    fn new(model: &'m Model) -> Self {
        // Children precede parents in the canonical table, so one forward pass sees every child's
        // depth before its parent's.
        let mut depths = vec![0usize; model.len()];
        for id in 0..model.len() {
            let id32 = u32::try_from(id).expect("fits");
            let node = model.node(id32);
            depths[id] = if node.kind == Kind::IndexSym {
                match node.attr("debruijn") {
                    Some(Attr::Int(k)) => usize::try_from(*k).map_or(0, |k| k + 1),
                    _ => 0,
                }
            } else {
                let binds = node.kind.spec().binds;
                model
                    .children(id32)
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| {
                        let d = depths[c as usize];
                        if binds && i >= 1 {
                            d.saturating_sub(1)
                        } else {
                            d
                        }
                    })
                    .max()
                    .unwrap_or(0)
            };
        }
        Evaluator {
            model,
            depths,
            leaf_sets: HashMap::new(),
            params: HashMap::new(),
            columns: HashMap::new(),
            set_memo: HashMap::new(),
            closed_memo: HashMap::new(),
            defaults: HashMap::new(),
        }
    }

    /// A declaration means one thing everywhere it is used, so its index set, a subset's parent
    /// and a parameter's default reference no enclosing binder. The frontend refuses anything
    /// else at construction; a file written by hand is checked here.
    fn check_closed_declarations(&self) -> Result<(), FlattenError> {
        for id in self.ids() {
            let node = self.model.node(id);
            let slots = match node.kind {
                Kind::VarDecl | Kind::SetSubset => 1,
                Kind::ParamDecl => self.model.children(id).len(),
                _ => continue,
            };
            let open = self.model.children(id)[..slots]
                .iter()
                .any(|&c| self.depths[c as usize] != 0);
            if open {
                return Err(FlattenError::Model(format!(
                    "declaration {} depends on an enclosing binder",
                    self.name(id)
                )));
            }
        }
        Ok(())
    }

    fn name(&self, id: u32) -> &'m str {
        self.model.node(id).text("name").unwrap_or("")
    }

    fn ids(&self) -> impl Iterator<Item = u32> + use<> {
        0..u32::try_from(self.model.len()).expect("fits")
    }

    // ---------------------------------------------------------------- leaves --------------

    /// Every declaration owns its name: data is keyed by it.
    fn check_names(&self) -> Result<(), FlattenError> {
        let mut owners: HashMap<&str, u32> = HashMap::new();
        for id in self.ids() {
            let node = self.model.node(id);
            if !matches!(
                node.kind,
                Kind::SetDecl | Kind::SetSubset | Kind::ParamDecl | Kind::VarDecl | Kind::Port
            ) {
                continue;
            }
            let name = self.name(id);
            if *owners.entry(name).or_insert(id) != id {
                return Err(FlattenError::Model(format!(
                    "two declarations are named {name}"
                )));
            }
        }
        Ok(())
    }

    /// Load every leaf the data file supplies; what is missing is judged by [`Self::check`],
    /// once the selection says what is demanded.
    fn load(&mut self, data: &Data) -> Result<(), FlattenError> {
        for id in self.ids() {
            let node = self.model.node(id);
            let name = self.name(id);
            match node.kind {
                Kind::SetDecl | Kind::SetSubset => match data.entries.get(name) {
                    Some(Entry::Set(members)) => {
                        let mut seen = HashSet::with_capacity(members.len());
                        let unique = members.iter().filter(|m| seen.insert(*m)).cloned();
                        self.leaf_sets.insert(id, ESet::of(unique.collect()));
                    }
                    Some(Entry::Param(_)) => return gap(format!("{name} is a set, not a table")),
                    None => {}
                },
                Kind::ParamDecl => {
                    let values: HashMap<Elem, f64> = match data.entries.get(name) {
                        Some(Entry::Param(values)) => values.iter().cloned().collect(),
                        Some(Entry::Set(_)) => return gap(format!("{name} is a table, not a set")),
                        None => HashMap::new(),
                    };
                    let has_default = self.model.children(id).len() == 2;
                    let table = ParamTable {
                        name: name.to_owned(),
                        values,
                        has_default,
                    };
                    self.params.insert(id, table);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Everything the selection leaves demanded must be covered and consistent.
    fn check(&mut self, data: &Data, order: &[u32]) -> Result<(), FlattenError> {
        for &id in order {
            let node = self.model.node(id);
            let name = self.name(id);
            match node.kind {
                Kind::SetDecl | Kind::SetSubset if !data.entries.contains_key(name) => {
                    return gap(format!("set {name} has no data"));
                }
                Kind::ParamDecl => {
                    let int = node.text("dtype") == Some("int");
                    let table = &self.params[&id];
                    if int
                        && table
                            .values
                            .values()
                            .any(|v| !v.is_finite() || v.fract() != 0.0)
                    {
                        return gap(format!(
                            "{name} is an int parameter with a non-integral value"
                        ));
                    }
                }
                _ => {}
            }
        }
        for &id in order {
            let node = self.model.node(id);
            if node.kind == Kind::SetSubset {
                let parent = self.set_(self.model.children(id)[0], &mut Vec::new())?;
                let members = Rc::clone(&self.leaf_sets[&id]);
                if let Some(outside) = members.items.iter().find(|m| !parent.members.contains(m)) {
                    return gap(format!(
                        "{outside} of {} is outside its parent",
                        self.name(id)
                    ));
                }
            } else if node.kind == Kind::ParamDecl {
                let domain = self.set_(self.model.children(id)[0], &mut Vec::new())?;
                let table = &self.params[&id];
                if let Some(key) = table.values.keys().find(|k| !domain.members.contains(*k)) {
                    return gap(format!("{}[{key}] is outside its index set", table.name));
                }
            }
        }
        Ok(())
    }

    fn build_columns(&mut self, order: &[u32]) -> Result<Vec<Column>, FlattenError> {
        let mut columns = Vec::new();
        for &id in order {
            let node = self.model.node(id);
            if !matches!(node.kind, Kind::VarDecl | Kind::Port) {
                continue;
            }
            let domain = self.set_(self.model.children(id)[0], &mut Vec::new())?;
            let var = self.name(id).to_owned();
            let vtype = match node.text("vtype") {
                Some("int") => VarType::Integer,
                Some("bin") => VarType::Binary,
                _ => VarType::Continuous,
            };
            let (mut lb, mut ub) = (
                node.float("lb").unwrap_or(0.0),
                node.float("ub").unwrap_or(f64::INFINITY),
            );
            if vtype == VarType::Binary {
                // The frontend's max(lb, 0.0) / min(ub, 1.0): the first argument wins a tie.
                if 0.0 > lb {
                    lb = 0.0;
                }
                if 1.0 < ub {
                    ub = 1.0;
                }
            }
            let mut table = HashMap::with_capacity(domain.items.len());
            for elem in &domain.items {
                table.insert(elem.clone(), u32::try_from(columns.len()).expect("fits"));
                let name = if elem.is_unit() {
                    var.clone()
                } else {
                    format!("{var}[{elem}]")
                };
                columns.push(Column {
                    name,
                    var: var.clone(),
                    lb,
                    ub,
                    vtype,
                });
            }
            self.columns.insert(id, table);
        }
        Ok(columns)
    }

    // ---------------------------------------------------------------- statements ----------

    /// An epigraph cost port is tight only when the objective pushes it the way its sense says:
    /// a `min` port down (coefficient ≥ 0 when minimizing, ≤ 0 when maximizing), a `max` port up.
    fn check_cost_ports(&self, ports: &[u32], flat: &FlatModel) -> Result<(), FlattenError> {
        for &port in ports {
            let node = self.model.node(port);
            if node.text("port_kind") != Some("cost") {
                continue;
            }
            let down = node.text("sense") != Some("max");
            let need = if down == (flat.sense == Sense::Minimize) {
                1.0
            } else {
                -1.0
            };
            // Every element of an indexed cost port, the one column of a scalar port.
            for &col in self.columns[&port].values() {
                let coef = flat
                    .objective
                    .iter()
                    .find(|&&(c, _)| c == col)
                    .map_or(0.0, |&(_, v)| v);
                if coef * need < 0.0 {
                    // Name the column: for an indexed port, that is the element pushed wrongly.
                    return Err(FlattenError::CostPortSign(
                        flat.columns[col as usize].name.clone(),
                    ));
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn emit(
        &mut self,
        roots: &[u32],
        columns: &[Column],
    ) -> Result<(Vec<Row>, Vec<Indicator>, Sense, Option<Scalar>), FlattenError> {
        let mut rows = Vec::new();
        let mut indicators = Vec::new();
        let mut sense = Sense::Minimize;
        let mut objective = None;
        let mut position = 0usize;
        let mut env = Vec::new();
        for &root in roots {
            let node = self.model.node(root);
            let children = self.model.children(root);
            if node.kind == Kind::Objective {
                if node.text("sense") == Some("max") {
                    sense = Sense::Maximize;
                }
                objective = Some(self.scalar(children[0], &mut env)?);
                continue;
            }
            let base = node
                .text("name")
                .map_or_else(|| format!("c{position}"), str::to_owned);
            position += 1;
            match node.kind {
                Kind::Constraint => {
                    let body = children[0];
                    self.statement(body, &mut env, base, columns, &mut rows, &mut indicators)?;
                }
                Kind::ConstraintFam => {
                    let domain = self.set_(children[0], &mut env)?;
                    for elem in &domain.items {
                        env.push((elem.clone(), children[0]));
                        let name = format!("{base}[{elem}]");
                        let done = self.statement(
                            children[1],
                            &mut env,
                            name,
                            columns,
                            &mut rows,
                            &mut indicators,
                        );
                        env.pop();
                        done?;
                    }
                }
                other => {
                    return Err(FlattenError::Model(format!(
                        "{} is not a statement",
                        other.name()
                    )));
                }
            }
        }
        Ok((rows, indicators, sense, objective))
    }

    /// One constraint body at one element: a row, or an indicator.
    fn statement(
        &mut self,
        body: u32,
        env: &mut Env,
        name: String,
        columns: &[Column],
        rows: &mut Vec<Row>,
        indicators: &mut Vec<Indicator>,
    ) -> Result<(), FlattenError> {
        if self.model.node(body).kind != Kind::Indicator {
            rows.push(self.row(body, env, name)?);
            return Ok(());
        }
        let &[condition, relation] = self.model.children(body) else {
            return Err(FlattenError::Model("an indicator has two children".into()));
        };
        let condition = self.scalar(condition, env)?;
        let row = self.row(relation, env, name)?;
        match switch(&condition, columns, &row.name)? {
            Switch::Always => rows.push(row),
            Switch::Never => {}
            Switch::On { column, active } => indicators.push(Indicator {
                column,
                active,
                row,
            }),
        }
        Ok(())
    }

    fn row(&mut self, rel: u32, env: &mut Env, name: String) -> Result<Row, FlattenError> {
        let node = self.model.node(rel);
        let [lhs, rhs] = self.model.children(rel) else {
            return Err(FlattenError::Model("a relation has two sides".into()));
        };
        let left = self.scalar(*lhs, env)?;
        let right = self.scalar(*rhs, env)?;
        let mut total = Accumulator::default();
        total.add(&left, 1.0);
        total.add(&right, -1.0);
        let bound = -total.form.constant + 0.0;
        let (lo, hi) = match node.text("op") {
            Some("le") => (f64::NEG_INFINITY, bound),
            Some("ge") => (bound, f64::INFINITY),
            Some("eq") => (bound, bound),
            other => {
                return Err(FlattenError::Model(format!(
                    "a constraint cannot state {other:?}"
                )));
            }
        };
        Ok(Row {
            name,
            coeffs: sorted_terms(&total.form.terms),
            lo,
            hi,
        })
    }

    // ---------------------------------------------------------------- sets ----------------

    fn set_(&mut self, id: u32, env: &mut Env) -> Result<Rc<ESet>, FlattenError> {
        let depth = self.depths[id as usize];
        let key = (id, env[env.len() - depth..].to_vec());
        if let Some(hit) = self.set_memo.get(&key) {
            return Ok(Rc::clone(hit));
        }
        let result = self.eval_set(id, env)?;
        self.set_memo.insert(key, Rc::clone(&result));
        Ok(result)
    }

    fn eval_set(&mut self, id: u32, env: &mut Env) -> Result<Rc<ESet>, FlattenError> {
        let node = self.model.node(id);
        let children = self.model.children(id);
        match node.kind {
            Kind::SetDecl | Kind::SetSubset => Ok(Rc::clone(&self.leaf_sets[&id])),
            Kind::SetProduct => {
                let mut combos: Vec<Vec<Elem>> = vec![Vec::new()];
                for &factor in children {
                    let members = self.set_(factor, env)?;
                    let mut next = Vec::with_capacity(combos.len() * members.items.len());
                    for combo in &combos {
                        for m in &members.items {
                            let mut extended = combo.clone();
                            extended.push(m.clone());
                            next.push(extended);
                        }
                    }
                    combos = next;
                }
                Ok(ESet::of(
                    combos.into_iter().map(|c| Elem::Tuple(c.into())).collect(),
                ))
            }
            Kind::SetFilter => {
                let (domain, pred) = (children[0], children[1]);
                let parent = self.set_(domain, env)?;
                let mut kept = Vec::new();
                for elem in &parent.items {
                    env.push((elem.clone(), domain));
                    let verdict = self.truth(pred, env);
                    env.pop();
                    if verdict? {
                        kept.push(elem.clone());
                    }
                }
                Ok(ESet::of(kept))
            }
            Kind::SetUnion | Kind::SetIntersect => {
                let mut operands = Vec::with_capacity(children.len());
                for &c in children {
                    operands.push(self.set_(c, env)?);
                }
                let (first, rest) = operands.split_first().expect("at least two operands");
                let items: Vec<Elem> = if node.kind == Kind::SetUnion {
                    let mut seen = HashSet::new();
                    operands
                        .iter()
                        .flat_map(|o| o.items.iter())
                        .filter(|e| seen.insert(*e))
                        .cloned()
                        .collect()
                } else {
                    first
                        .items
                        .iter()
                        .filter(|e| rest.iter().all(|o| o.members.contains(*e)))
                        .cloned()
                        .collect()
                };
                Ok(ESet::of(items))
            }
            other => Err(FlattenError::Model(format!(
                "{} is not a set",
                other.name()
            ))),
        }
    }

    fn traces_to(&self, mut set: u32, ancestor: u32) -> bool {
        loop {
            if set == ancestor {
                return true;
            }
            let node = self.model.node(set);
            if matches!(node.kind, Kind::SetSubset | Kind::SetFilter) {
                set = self.model.children(set)[0];
            } else {
                return false;
            }
        }
    }

    fn product_of(&self, mut set: u32) -> Option<u32> {
        loop {
            match self.model.node(set).kind {
                Kind::SetProduct => return Some(set),
                Kind::SetSubset | Kind::SetFilter => set = self.model.children(set)[0],
                _ => return None,
            }
        }
    }

    // ---------------------------------------------------------------- elements ------------

    fn elem(&mut self, id: u32, env: &mut Env) -> Result<(Elem, u32), FlattenError> {
        let node = self.model.node(id);
        let children = self.model.children(id);
        match node.kind {
            Kind::IndexSym => {
                let Some(Attr::Int(k)) = node.attr("debruijn") else {
                    return Err(FlattenError::Model(
                        "a binder occurrence has no index".into(),
                    ));
                };
                let k = usize::try_from(*k).expect("validated at decode");
                Ok(env[env.len() - 1 - k].clone())
            }
            Kind::ElementRef => {
                let (target, lit) = (children[0], children[1]);
                let key = match self.model.node(lit).attr("key") {
                    Some(Attr::Text(s)) => Elem::Text(Rc::from(s.as_str())),
                    Some(Attr::Int(i)) => Elem::Int(*i),
                    Some(Attr::Tuple(atoms)) => Elem::Tuple(
                        atoms
                            .iter()
                            .map(|a| match a {
                                Atom::Text(s) => Elem::Text(Rc::from(s.as_str())),
                                Atom::Int(i) => Elem::Int(*i),
                            })
                            .collect::<Vec<_>>()
                            .into(),
                    ),
                    _ => return Err(FlattenError::Model("an element literal has no key".into())),
                };
                let members = self.set_(target, env)?;
                if !members.members.contains(&key) {
                    return gap(format!("the literal {key} is not a member of its set"));
                }
                Ok((key, target))
            }
            Kind::Project => {
                let (value, set) = self.elem(children[0], env)?;
                let product = self.product_of(set);
                let (Some(product), Elem::Tuple(parts)) = (product, &value) else {
                    return Err(FlattenError::Model("a projection of a non-product".into()));
                };
                let Some(Attr::Tuple(axes)) = self.model.node(product).attr("axes") else {
                    return Err(FlattenError::Model("a product without axes".into()));
                };
                let axis = node.text("axis").unwrap_or("");
                let Some(position) = axes
                    .iter()
                    .position(|a| matches!(a, Atom::Text(s) if s == axis))
                else {
                    return Err(FlattenError::Model(format!("no axis {axis}")));
                };
                Ok((
                    parts[position].clone(),
                    self.model.children(product)[position],
                ))
            }
            other => Err(FlattenError::Model(format!(
                "{} is not an element",
                other.name()
            ))),
        }
    }

    /// The index key of an access, checked against the declaration's index set.
    fn access_key(&mut self, id: u32, env: &mut Env) -> Result<Elem, FlattenError> {
        let children = self.model.children(id);
        let (decl, index) = (children[0], &children[1..]);
        let index_set = self.model.children(decl)[0];
        let mut values = Vec::with_capacity(index.len());
        let mut single_type = None;
        for &child in index {
            let (value, set) = self.elem(child, env)?;
            values.push(value);
            single_type = Some(set);
        }
        let key = match (values.len(), single_type) {
            (1, Some(t)) if self.traces_to(t, index_set) => values.pop().expect("one value"),
            _ => Elem::Tuple(values.into()),
        };
        let domain = self.set_(index_set, &mut Vec::new())?;
        if !domain.members.contains(&key) {
            return gap(format!(
                "{}[{key}] is outside its index set",
                self.name(decl)
            ));
        }
        Ok(key)
    }

    // ---------------------------------------------------------------- scalars -------------

    fn scalar(&mut self, id: u32, env: &mut Env) -> Result<Scalar, FlattenError> {
        if self.depths[id as usize] == 0 {
            if let Some(hit) = self.closed_memo.get(&id) {
                return Ok(hit.clone());
            }
            let value = self.eval_scalar(id, &mut Vec::new())?;
            self.closed_memo.insert(id, value.clone());
            return Ok(value);
        }
        self.eval_scalar(id, env)
    }

    fn eval_scalar(&mut self, id: u32, env: &mut Env) -> Result<Scalar, FlattenError> {
        let node = self.model.node(id);
        let children = self.model.children(id);
        match node.kind {
            Kind::Const => match node.attr("value") {
                Some(Attr::Float(v)) => Ok(Scalar::Num(*v)),
                #[allow(clippy::cast_precision_loss)]
                Some(Attr::Int(v)) => Ok(Scalar::Num(*v as f64)),
                _ => Err(FlattenError::Model("a constant without a value".into())),
            },
            Kind::ParamAccess => {
                let decl = children[0];
                let key = self.access_key(id, env)?;
                let table = &self.params[&decl];
                if let Some(&v) = table.values.get(&key) {
                    return Ok(Scalar::Num(v));
                }
                if table.has_default {
                    return self.default(decl);
                }
                gap(format!("{}[{key}] has no value and no default", table.name))
            }
            Kind::VarAccess => {
                let key = self.access_key(id, env)?;
                let col = self.columns[&children[0]][&key];
                Ok(Scalar::Lin(Rc::new(LinForm {
                    constant: 0.0,
                    terms: HashMap::from([(col, 1.0)]),
                })))
            }
            Kind::Arith => self.arith(id, env),
            Kind::Sum => {
                let (domain_id, body) = (children[0], children[1]);
                let domain = self.set_(domain_id, env)?;
                let mut total = Accumulator::default();
                for elem in &domain.items {
                    env.push((elem.clone(), domain_id));
                    let value = self.scalar(body, env);
                    env.pop();
                    total.add(&value?, 1.0);
                }
                Ok(total.result())
            }
            other => Err(FlattenError::Model(format!(
                "{} is not a scalar",
                other.name()
            ))),
        }
    }

    fn default(&mut self, decl: u32) -> Result<Scalar, FlattenError> {
        if let Some(hit) = self.defaults.get(&decl) {
            return Ok(hit.clone());
        }
        let value = self.scalar(self.model.children(decl)[1], &mut Vec::new())?;
        if matches!(value, Scalar::Lin(_)) {
            return Err(FlattenError::Nonlinear(
                "a parameter default depends on a decision variable".into(),
            ));
        }
        self.defaults.insert(decl, value.clone());
        Ok(value)
    }

    fn arith(&mut self, id: u32, env: &mut Env) -> Result<Scalar, FlattenError> {
        let op = self.model.node(id).text("op").unwrap_or("");
        if matches!(op, "add" | "sub") {
            // Walk the left spine of `a + b − c + …` iteratively, as the frontend does.
            let mut terms: Vec<(u32, f64)> = Vec::new();
            // The left operand of a `-` keeps its sign, so only right operands can be negated.
            let mut current = id;
            loop {
                let node = self.model.node(current);
                let cur_op = node.text("op");
                if node.kind != Kind::Arith || !matches!(cur_op, Some("add" | "sub")) {
                    terms.push((current, 1.0));
                    break;
                }
                let children = self.model.children(current);
                let (left, right) = (children[0], children[1]);
                terms.push((right, if cur_op == Some("add") { 1.0 } else { -1.0 }));
                current = left;
            }
            let mut total = Accumulator::default();
            for &(child, factor) in terms.iter().rev() {
                let value = self.scalar(child, env)?;
                total.add(&value, factor);
            }
            return Ok(total.result());
        }
        let children = self.model.children(id).to_vec();
        let mut values = Vec::with_capacity(children.len());
        for c in children {
            values.push(self.scalar(c, env)?);
        }
        match (op, values.as_slice()) {
            ("neg", [v]) => Ok(scale(v, -1.0)),
            ("mul", [Scalar::Num(a), b]) => Ok(scale(b, *a)),
            ("mul", [a, Scalar::Num(b)]) => Ok(scale(a, *b)),
            ("mul", _) => Err(FlattenError::Nonlinear(
                "a product of two expressions that both depend on decision variables".into(),
            )),
            ("div", [_, Scalar::Lin(_)]) => Err(FlattenError::Nonlinear(
                "a division by an expression that depends on decision variables".into(),
            )),
            ("div", [_, Scalar::Num(b)]) if *b == 0.0 => Err(FlattenError::Nonlinear(
                "a bound expression divides by zero".into(),
            )),
            ("div", [a, Scalar::Num(b)]) => Ok(scale(a, 1.0 / *b)),
            _ => Err(FlattenError::Model(format!("unknown arithmetic {op}"))),
        }
    }

    // ---------------------------------------------------------------- predicates ----------

    fn truth(&mut self, id: u32, env: &mut Env) -> Result<bool, FlattenError> {
        let node = self.model.node(id);
        if node.kind != Kind::Rel {
            return Err(FlattenError::Model("a predicate must be a relation".into()));
        }
        let op = node.text("op").unwrap_or("");
        let children = self.model.children(id);
        let (lhs, rhs) = (children[0], children[1]);
        if is_element(self.model.node(lhs).kind) {
            let (left, _) = self.elem(lhs, env)?;
            let (right, _) = self.elem(rhs, env)?;
            let same = left == right;
            return Ok(if op == "eq" { same } else { !same });
        }
        let (Scalar::Num(left), Scalar::Num(right)) =
            (self.scalar(lhs, env)?, self.scalar(rhs, env)?)
        else {
            return Err(FlattenError::Nonlinear(
                "a filter predicate depends on a decision variable".into(),
            ));
        };
        Ok(match op {
            "eq" => left == right,
            "ne" => left != right,
            "le" => left <= right,
            "lt" => left < right,
            "ge" => left >= right,
            "gt" => left > right,
            _ => return Err(FlattenError::Model(format!("unknown relation {op}"))),
        })
    }
}

/// An indicator's condition, read.
enum Switch {
    /// The constant 1: the row always holds.
    Always,
    /// The constant 0: the row never has to.
    Never,
    /// A binary column, and the value that switches the row on.
    On { column: u32, active: bool },
}

/// An indicator's condition as a [`Switch`]: a binary column `z` (active at 1), `1 - z` (active at
/// 0), or a constant 0 or 1. Anything else is not a binary condition.
fn switch(condition: &Scalar, columns: &[Column], name: &str) -> Result<Switch, FlattenError> {
    let (constant, terms) = match condition {
        Scalar::Num(v) => (*v, Vec::new()),
        Scalar::Lin(form) => (form.constant, sorted_terms(&form.terms)),
    };
    match terms.as_slice() {
        [] if constant == 1.0 => return Ok(Switch::Always),
        [] if constant == 0.0 => return Ok(Switch::Never),
        &[(column, coef)] => {
            let c = &columns[column as usize];
            let binary = c.vtype != VarType::Continuous && c.lb >= 0.0 && c.ub <= 1.0;
            if binary && constant == 0.0 && coef == 1.0 {
                return Ok(Switch::On {
                    column,
                    active: true,
                });
            }
            if binary && constant == 1.0 && coef == -1.0 {
                return Ok(Switch::On {
                    column,
                    active: false,
                });
            }
        }
        _ => {}
    }
    Err(FlattenError::Model(format!(
        "the condition of indicator {name} is not binary: it must be a binary variable z or 1 - z"
    )))
}

fn sorted_terms(terms: &HashMap<u32, f64>) -> Vec<(u32, f64)> {
    let mut sorted: Vec<(u32, f64)> = terms
        .iter()
        .filter(|&(_, &v)| v != 0.0)
        .map(|(&c, &v)| (c, v + 0.0))
        .collect();
    sorted.sort_unstable_by_key(|&(c, _)| c);
    sorted
}
