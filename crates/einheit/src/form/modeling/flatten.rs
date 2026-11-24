//! The flat model — a bound model with every binder expanded: columns, rows, one objective.
//!
//! This is what einheit solves. Its layout is deterministic:
//!
//! - **columns**: every `VarDecl` and `Port` the selection leaves, in canonical node order, each
//!   over its whole index set in member order; a binary column's box is clamped to `[0, 1]`;
//! - **rows**: the constraint roots in order, a family's rows in its domain's member order, each
//!   `lo ≤ Σ coef·x ≤ hi` with coefficients sorted by column, exact zeros dropped, `-0.0` written
//!   `0.0`. A row whose terms all cancel is kept: it is either trivially satisfied or it makes the
//!   model infeasible, and dropping the second kind would change the answer;
//! - **indicators**: a constraint whose body is an `Indicator` is `x[col] = active ⇒ row`, named
//!   and ordered as rows are. Its condition is a binary column (`active` true) or one minus one
//!   (`active` false); the constant 1 makes it an ordinary row, the constant 0 drops it;
//! - **member order**: a leaf keeps its data order, a product nests its factors left to right, a
//!   union keeps first occurrences, a filter and an intersection keep the order they restrict.
//!
//! [`bind()`](crate::form::bind::bind) produces it from a model and the frontend's data; [`flatten`] and its
//! siblings do the same from a data file, for a consumer that runs no cut or column loop.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::model::{BuildError, ModelBuilder};
use crate::model::{Indicator as ModelIndicator, IndicatorModel, Sense, VarType};

use crate::form::modeling::bind::{
    BindError, Input, Leaf, Options, ParamData, SetData, bind, leaves,
};
use crate::form::modeling::data::{Data, Elem, Entry};
use crate::form::modeling::gaps::{BindMode, DtypeViolation};
use crate::form::modeling::ir::Model;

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
    /// The column's element of the declaration's index set; `()` for a scalar.
    pub key: Elem,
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
    /// The constraint or family the row comes from, by its full name; empty for a cut or a row
    /// read from a flat file.
    pub family: String,
    /// The row's element in its family; `()` for a single constraint.
    pub key: Elem,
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

/// Why a flat model does not become an einheit [`Model`](crate::model::Model).
#[derive(Debug, Clone, PartialEq)]
pub enum ToLpError {
    /// The builder refused the model (a crossed variable box, say).
    Build(BuildError),
    /// The model states indicators, which a [`Model`](crate::model::Model) cannot hold ([`FlatModel::to_model`] carries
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
    /// The objective levels below the first, highest priority first: a lexicographic objective
    /// optimizes `sense`/`objective`/`offset`, then each of these with the levels above it held at
    /// their optima. Empty for a model with one objective priority.
    pub secondary: Vec<ObjectiveLevel>,
}

/// One lexicographic objective level below the first ([`FlatModel::secondary`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectiveLevel {
    /// The level's priority (higher levels are optimized first).
    pub priority: i64,
    /// The level's sense.
    pub sense: Sense,
    /// `(column, coefficient)`, sorted by column, no exact zeros.
    pub objective: Vec<(u32, f64)>,
    /// The constant term.
    pub offset: f64,
}

impl FlatModel {
    /// The flat model as an einheit [`Model`](crate::model::Model), integrality included.
    ///
    /// # Errors
    /// [`ToLpError::Build`] when a declared variable box is crossed (`lb > ub`), and
    /// [`ToLpError::Indicators`] when the model states an indicator, which a [`Model`](crate::model::Model) cannot hold
    /// ([`to_model`](Self::to_model) carries them).
    pub fn to_lp(&self, name: &str) -> Result<crate::model::Model, ToLpError> {
        if !self.indicators.is_empty() {
            return Err(ToLpError::Indicators(self.indicators.len()));
        }
        self.rows_lp(name).map_err(ToLpError::Build)
    }

    /// The flat model as an `einheit::model` [`IndicatorModel`]: the rows as a [`Model`](crate::model::Model), with
    /// integrality, and the indicators over its columns, which a solver that enforces indicators
    /// reads.
    ///
    /// # Errors
    /// [`BuildError`] when a declared variable box is crossed (`lb > ub`).
    pub fn to_model(&self, name: &str) -> Result<IndicatorModel, BuildError> {
        let lp = self.rows_lp(name)?;
        let indicators = self
            .indicators
            .iter()
            .map(|i| ModelIndicator {
                z: i.column as usize,
                active: i.active,
                cols: i.row.coeffs.iter().map(|&(c, _)| c as usize).collect(),
                vals: i.row.coeffs.iter().map(|&(_, v)| v).collect(),
                lo: i.row.lo,
                hi: i.row.hi,
            })
            .collect();
        Ok(IndicatorModel { lp, indicators })
    }

    /// The rows, objective and integrality as a [`Model`](crate::model::Model), the indicators left out.
    fn rows_lp(&self, name: &str) -> Result<crate::model::Model, BuildError> {
        let mut builder = ModelBuilder::new().named(name);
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
pub use crate::form::modeling::select::Selection;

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
/// one it does not is never picked. No cut or column loop runs, so a formulation needing lazy cuts
/// or generating its columns is never picked either.
///
/// # Errors
/// As [`flatten_with`].
pub fn flatten_enforcing(
    model: &Model,
    data: &Data,
    select: &Selection,
    enforces: &[&str],
) -> Result<Flattened, FlattenError> {
    let input = read_data(model, data)?;
    let runs = HashSet::new();
    let options = Options {
        mode: BindMode::Demand,
        select,
        runs: &runs,
        indicators: enforces.contains(&"indicator"),
    };
    let (report, bound) = bind(model, &input, &options).map_err(|e| match e {
        BindError::NameCollision(m) | BindError::Model(m) => FlattenError::Model(m),
        BindError::TypeMismatch(m) => FlattenError::Selection(m),
        BindError::Nonlinear(m) | BindError::ZeroDivision(m) => FlattenError::Nonlinear(m),
        BindError::CostPortSign(m) => FlattenError::CostPortSign(m),
    })?;
    let Some(bound) = bound else {
        if let Some((instance, forms)) = report.unrealizable.first() {
            let needs: Vec<String> = forms
                .iter()
                .map(|(n, lacks)| format!("{n} needs {}", lacks.join(", ")))
                .collect();
            return Err(FlattenError::Selection(format!(
                "no formulation of {instance} is eligible ({})",
                needs.join("; ")
            )));
        }
        return Err(FlattenError::Gap(report.summary()));
    };
    let picks = bound
        .resolved
        .picks
        .iter()
        .map(|p| (p.instance.clone(), p.formulation.clone()))
        .collect();
    let relaxed = bound
        .resolved
        .picks
        .iter()
        .filter(|p| p.relaxes)
        .map(|p| p.instance.clone())
        .collect();
    Ok(Flattened {
        flat: bound.flat,
        picks,
        relaxed,
    })
}

/// A data file read as a frontend reads a caller's data: every entry under the leaf it names, an
/// entry of the wrong shape or a non-integral value of an `int` parameter a dtype violation.
/// `data` read as bind's input for `model`: every set and parameter it holds, by name, with the
/// dtype violations its entries carry.
///
/// # Errors
/// [`FlattenError::ForeignData`] when the data file was written for another model, and the error
/// for an entry that cannot be read.
pub fn read_data(model: &Model, data: &Data) -> Result<Input, FlattenError> {
    if data.model != model.fingerprint() {
        return Err(FlattenError::ForeignData {
            model: model.fingerprint().to_owned(),
            data: data.model.clone(),
        });
    }
    input_of(model, data)
}

fn input_of(model: &Model, data: &Data) -> Result<Input, FlattenError> {
    let mut input = Input::default();
    let leaves: HashMap<String, Leaf> = leaves(model)
        .into_iter()
        .map(|l| (l.name.clone(), l))
        .collect();
    let mut names: Vec<&String> = data.entries.keys().collect();
    names.sort_unstable();
    for name in names {
        input.names.push(name.clone());
        let entry = &data.entries[name];
        let Some(leaf) = leaves.get(name) else {
            continue;
        };
        let violation = |expected: &str| DtypeViolation {
            leaf: name.clone(),
            key: None,
            value: "a data-file entry".to_owned(),
            expected: expected.to_owned(),
        };
        match (leaf.kind, entry) {
            ("set" | "subset", Entry::Set(members)) => {
                input
                    .sets
                    .insert(name.clone(), SetData::Members(members.clone()));
            }
            ("param", Entry::Param(values)) => {
                let mut table = ParamData::default();
                for (key, value) in values {
                    let integral = value.is_finite() && value.fract() == 0.0;
                    if leaf.dtype == "int" && !integral {
                        input
                            .dtype_errors
                            .entry(name.clone())
                            .or_default()
                            .push(DtypeViolation {
                                leaf: name.clone(),
                                key: Some(key.clone()),
                                value: format!("{value:?}"),
                                expected: "a int value".to_owned(),
                            });
                        table.invalid.push(key.clone());
                    } else {
                        table.entries.push((key.clone(), *value));
                    }
                }
                input.params.insert(name.clone(), table);
            }
            ("set" | "subset", Entry::Param(_)) => {
                input.sets.insert(name.clone(), SetData::Malformed);
                let v = violation("an iterable of elements");
                input.dtype_errors.entry(name.clone()).or_default().push(v);
            }
            (_, _) => {
                let v = violation("a mapping from index to value");
                input.dtype_errors.entry(name.clone()).or_default().push(v);
                input.params.insert(name.clone(), ParamData::default());
            }
        }
    }
    Ok(input)
}
