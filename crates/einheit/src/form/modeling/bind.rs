//! Bind — instance data checked against a model's demands, then expanded.
//!
//! Order follows the DAG: leaves first, then the obligations on them, then the statements that
//! depend on both.
//!
//! 1. **Names.** Data is keyed by declaration name, so every declaration must own its name. Two
//!    declarations sharing one is a model bug ([`BindError::NameCollision`]), not a data gap.
//! 2. **Leaves.** Every supplied `SetDecl`/`SetSubset`/`ParamDecl` arrives already read into the
//!    data vocabulary by the frontend ([`Input`]), with the dtype violations it found.
//! 3. **Selection.** One realization per attached instance ([`crate::form::modeling::select`]); the picks depend
//!    on the data through the formulations' predicates.
//! 4. **Obligations on the leaves.** Every subset member must lie in its evaluated parent; every
//!    supplied parameter entry must be keyed inside the parameter's index set.
//! 5. **The walk.** Every statement is expanded over its binder domains. This is where literal
//!    `S[key]` references and access indices are checked, and where demand-driven mode learns which
//!    parameter entries are *touched*.
//! 6. **Strict coverage.** In strict mode, every demanded parameter must cover its whole declared
//!    index set, touched or not.
//!
//! Demand-driven mode reads and walks only what the picks leave; strict mode reads every leaf
//! *any* realization demands, so data that binds strictly binds under every selection. Every step
//! records rather than stops, so the report names every gap in one pass, and a clean pass has
//! already produced the flat model.
//!
//! **Local sets** (`local`) belong to a formulation that generates its columns: their members are
//! generated while solving, passed in [`Input::local`], and never supplied as data.

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::model::Sense;

use crate::form::modeling::data::Elem;
use crate::form::modeling::demand::{axes_of, flag, ids, name};
use crate::form::modeling::eval::{ESet, Evaluator, Ordered, ParamTable, Scalar, sorted_terms};
use crate::form::modeling::flatten::{FlatModel, ObjectiveLevel};
use crate::form::modeling::gaps::{BindMode, DataGapReport, DtypeViolation, MembershipKind};
use crate::form::modeling::ir::{Kind, Model};
use crate::form::modeling::select::{Consumer, Resolved, Selection, resolve};

/// Why a bind could not run — a fault in the model or the call, not a gap in the data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    /// Two declarations share a name, so data keyed by it would be ambiguous.
    NameCollision(String),
    /// The call does not fit the model: a selection naming what is not there or what this
    /// consumer cannot run, data supplied for a generated set.
    TypeMismatch(String),
    /// An expression is not linear once its data is bound.
    Nonlinear(String),
    /// A bound expression divides by zero.
    ZeroDivision(String),
    /// The objective pushes an epigraph cost port against its sense, so it would not be tight.
    CostPortSign(String),
    /// The model is malformed in a way its schema cannot express.
    Model(String),
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BindError::NameCollision(m)
            | BindError::TypeMismatch(m)
            | BindError::Nonlinear(m)
            | BindError::ZeroDivision(m)
            | BindError::CostPortSign(m)
            | BindError::Model(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for BindError {}

/// A string as Python's `repr` writes it — the quoting the frontend's messages have always used.
#[must_use]
pub fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if u32::from(c) < 0x20 || u32::from(c) == 0x7f => {
                out.push_str(&format!("\\x{:02x}", u32::from(c)));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// What a data leaf is, and how the frontend reads a value supplied for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Leaf {
    /// The declaration's name — the key its data is supplied under.
    pub name: String,
    /// `set`, `subset` or `param`.
    pub kind: &'static str,
    /// For a set: the axes of the product underneath it (`None` for a set not built on one). For
    /// a parameter: the axes of its index set (`None` when it has none).
    pub axes: Option<Vec<String>>,
    /// A parameter's dtype (`float` or `int`); empty for a set.
    pub dtype: String,
    /// Whether a parameter is a scalar: its index set is the unit set.
    pub scalar: bool,
    /// Whether a set's members are generated while solving, never supplied.
    pub local: bool,
}

/// Every data leaf of `model`, in model order.
#[must_use]
pub fn leaves(model: &Model) -> Vec<Leaf> {
    let mut found = Vec::new();
    for id in ids(model) {
        let node = model.node(id);
        let leaf = match node.kind {
            Kind::SetDecl => Leaf {
                name: name(model, id).to_owned(),
                kind: "set",
                axes: None,
                dtype: String::new(),
                scalar: false,
                local: flag(model, id, "local"),
            },
            Kind::SetSubset => {
                let axes = axes_of(model, id);
                Leaf {
                    name: name(model, id).to_owned(),
                    kind: "subset",
                    axes: (!axes.is_empty()).then_some(axes),
                    dtype: String::new(),
                    scalar: false,
                    local: flag(model, id, "local"),
                }
            }
            Kind::ParamDecl => {
                let index = model.children(id)[0];
                let axes = axes_of(model, index);
                let scalar = model.node(index).kind == Kind::SetProduct && axes.is_empty();
                Leaf {
                    name: name(model, id).to_owned(),
                    kind: "param",
                    axes: (!axes.is_empty()).then_some(axes),
                    dtype: node.text("dtype").unwrap_or("float").to_owned(),
                    scalar,
                    local: false,
                }
            }
            _ => continue,
        };
        found.push(leaf);
    }
    found
}

/// A set leaf's data as the frontend read it.
#[derive(Debug, Clone, PartialEq)]
pub enum SetData {
    /// Its members, in order, each once.
    Members(Vec<Elem>),
    /// Supplied, but not as members of the vocabulary: the set is not bound at all, so a
    /// constraint family cannot silently skip the element the data meant to include. Its dtype
    /// violations say why.
    Malformed,
}

/// A parameter leaf's data as the frontend read it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParamData {
    /// Its entries, in order, each key once.
    pub entries: Vec<(Elem, f64)>,
    /// Keys supplied with a value outside the dtype — neither missing nor defaulted.
    pub invalid: Vec<Elem>,
}

/// The data of one bind, read by the frontend into the data vocabulary.
#[derive(Debug, Clone, Default)]
pub struct Input {
    /// Every name the caller supplied data under, in the order supplied.
    pub names: Vec<String>,
    /// The supplied set leaves, by name.
    pub sets: HashMap<String, SetData>,
    /// The supplied parameter leaves, by name.
    pub params: HashMap<String, ParamData>,
    /// The dtype violations the frontend found, by leaf name, in the order found.
    pub dtype_errors: HashMap<String, Vec<DtypeViolation>>,
    /// The members generated so far for local sets, by name; a local set it does not name is
    /// empty.
    pub local: HashMap<String, SetData>,
}

/// How a bind runs.
pub struct Options<'a> {
    /// Strict or demand-driven coverage.
    pub mode: BindMode,
    /// The caller's picks, by instance.
    pub select: &'a Selection,
    /// The algorithm specs whose lazy cuts or pricing the caller runs in a loop; without one no
    /// formulation needing it is picked.
    pub runs: &'a HashSet<String>,
    /// Whether the solver enforces indicators natively.
    pub indicators: bool,
}

/// What an algorithm receives for one of its instance's inputs.
pub use einheit_plugin_sdk::form::InputValue;

/// A model bound to data: the flat model it expands to, and what bind learned on the way.
#[derive(Debug, Clone)]
pub struct Bound {
    /// The flat model.
    pub flat: FlatModel,
    /// What the selection left and picked.
    pub resolved: Resolved,
    /// Per parameter, how many of the entries bind used came from its default.
    pub defaulted: Vec<(String, usize)>,
    /// Every demanded set's members as bound, in model order — generated members excluded.
    pub sets: Vec<(String, Vec<Elem>)>,
    /// Every demanded parameter's supplied entries as bound, in model order.
    pub params: Vec<(String, Vec<(Elem, f64)>)>,
    /// Per picked instance that names an algorithm, its inputs by name — what the algorithm
    /// receives.
    pub inputs: Vec<(String, Vec<(String, InputValue)>)>,
    /// Per algorithm reference of a picked instance, whether its predicates hold.
    pub holds: Vec<(u32, bool)>,
}

/// Bind `input` to `model`: the gap report, and the bound model when it has no gap.
///
/// # Errors
/// [`BindError`] for a fault in the model or the call — never for a gap in the data, which the
/// report names.
pub fn bind(
    model: &Model,
    input: &Input,
    options: &Options<'_>,
) -> Result<(DataGapReport, Option<Bound>), BindError> {
    let data_names = owned_names(model)?;
    let owned: Vec<&str> = ids(model)
        .filter(|&id| {
            matches!(model.node(id).kind, Kind::SetDecl | Kind::SetSubset)
                && flag(model, id, "local")
        })
        .map(|id| name(model, id))
        .collect();
    let mut supplied: Vec<&str> = owned
        .iter()
        .copied()
        .filter(|n| input.names.iter().any(|s| s == n))
        .collect();
    if !supplied.is_empty() {
        supplied.sort_unstable();
        supplied.dedup();
        return Err(BindError::TypeMismatch(format!(
            "{} belong to a formulation: their members are generated while solving, never \
             supplied as data",
            supplied.join(", ")
        )));
    }
    check_closed_declarations(model)?;

    // The data as the model sees it: what the caller supplied, and every local set's members.
    let mut present: HashSet<&str> = input.names.iter().map(String::as_str).collect();
    present.extend(owned.iter().copied());
    let empty = SetData::Members(Vec::new());
    let set_data = |leaf: &str| -> Option<&SetData> {
        if owned.contains(&leaf) {
            Some(input.local.get(leaf).unwrap_or(&empty))
        } else {
            input.sets.get(leaf)
        }
    };

    let mut ev = Evaluator::new(model);
    let mut leaf_order: Vec<u32> = Vec::new();
    for id in ids(model) {
        let node = model.node(id);
        let leaf = name(model, id);
        match node.kind {
            Kind::SetDecl | Kind::SetSubset => {
                if let Some(SetData::Members(members)) = set_data(leaf) {
                    let mut seen = HashSet::with_capacity(members.len());
                    let unique: Vec<Elem> = members
                        .iter()
                        .filter(|m| seen.insert(*m))
                        .cloned()
                        .collect();
                    ev.leaf_sets.insert(id, ESet::of(unique));
                    leaf_order.push(id);
                }
            }
            Kind::ParamDecl => {
                let data = input.params.get(leaf);
                let mut table = ParamTable {
                    name: leaf.to_owned(),
                    entries: Vec::new(),
                    index: HashMap::new(),
                    has_default: model.children(id).len() == 2,
                    invalid: HashSet::new(),
                };
                if let Some(data) = data {
                    for (key, value) in &data.entries {
                        match table.index.get(key) {
                            Some(&at) => table.entries[at].1 = *value,
                            None => {
                                table.index.insert(key.clone(), table.entries.len());
                                table.entries.push((key.clone(), *value));
                            }
                        }
                    }
                    table.invalid.extend(data.invalid.iter().cloned());
                }
                ev.params.insert(id, table);
            }
            _ => {}
        }
    }

    let consumer = Consumer {
        runs: options.runs,
        native: options.indicators,
    };
    let is_present = |leaf: u32| present.contains(name(model, leaf));
    let picked = {
        let ev = &mut ev;
        resolve(
            model,
            options.select,
            &mut |p| ev.holds(p),
            &is_present,
            &consumer,
        )?
    };
    let mut roots = picked.statements.clone();
    roots.extend(&picked.ports);
    roots.extend(&picked.predicates);
    let flattened = model.reachable(&roots);
    // An optional input may be absent: whatever no pick reads is not a gap, in either mode.
    let reads: HashSet<u32> = flattened.iter().copied().collect();
    let order: Vec<u32> = match options.mode {
        BindMode::Strict => ids(model)
            .filter(|&id| {
                let absent = model.node(id).kind == Kind::ParamDecl
                    && flag(model, id, "optional")
                    && !present.contains(name(model, id))
                    && !reads.contains(&id);
                !absent
            })
            .collect(),
        BindMode::Demand => flattened.clone(),
    };
    let demanded: HashSet<u32> = order.iter().copied().collect();

    let dtype_errors: Vec<DtypeViolation> = order
        .iter()
        .filter(|&&id| {
            matches!(
                model.node(id).kind,
                Kind::SetDecl | Kind::SetSubset | Kind::ParamDecl
            )
        })
        .flat_map(|&id| {
            input
                .dtype_errors
                .get(name(model, id))
                .into_iter()
                .flatten()
                .cloned()
        })
        .collect();
    let missing_sets: Vec<String> = order
        .iter()
        .filter(|&&id| {
            matches!(model.node(id).kind, Kind::SetDecl | Kind::SetSubset)
                && !present.contains(name(model, id))
        })
        .map(|&id| name(model, id).to_owned())
        .collect();
    check_subsets(&mut ev, &order)?;
    check_param_keys(&mut ev, &order)?;

    let columns = ev.build_columns(&flattened)?;
    let (rows, indicators, levels) = ev.emit(&picked.statements, &columns)?;

    if options.mode == BindMode::Strict {
        strict_coverage(&mut ev, &order)?;
    }

    let mut missing_params: Vec<(String, Vec<Elem>)> = Vec::new();
    for &id in &order {
        if model.node(id).kind != Kind::ParamDecl {
            continue;
        }
        let leaf = name(model, id);
        let keys = ev
            .missing
            .get(&id)
            .map(|o: &Ordered| o.keys.clone())
            .unwrap_or_default();
        // A parameter supplied nowhere, with no default, is listed whenever its need cannot be
        // ruled out: its index set is missing, or a missing set may hide the accesses that touch
        // it. An agent then fetches it in the same round instead of discovering it one bind later.
        let absent = !present.contains(leaf) && model.children(id).len() == 1;
        let unknowable =
            ev.closed_set(model.children(id)[0])?.is_none() || !missing_sets.is_empty();
        if !keys.is_empty() || (absent && unknowable) {
            missing_params.push((leaf.to_owned(), keys));
        }
    }

    let unused: Vec<String> = input
        .names
        .iter()
        .filter(|n| !data_names.contains(n.as_str()) && !owned.contains(&n.as_str()))
        .cloned()
        .collect();
    let report = DataGapReport {
        mode: options.mode,
        missing_sets,
        missing_params,
        membership_errors: ev.violations.clone(),
        dtype_errors,
        unused,
        unrealizable: picked.unrealizable.clone(),
    };
    if !report.ok() {
        return Ok((report, None));
    }

    let terms = |value: &Scalar| match value {
        Scalar::Lin(form) => (sorted_terms(&form.terms), form.constant + 0.0),
        Scalar::Num(v) => (Vec::new(), v + 0.0),
        Scalar::Poison => (Vec::new(), 0.0),
    };
    let mut levels = levels.into_iter();
    let (sense, coeffs, offset) = match levels.next() {
        Some(first) => {
            let (coeffs, offset) = terms(&first.value);
            (first.sense, coeffs, offset)
        }
        None => (Sense::Minimize, Vec::new(), 0.0),
    };
    let secondary = levels
        .map(|level| {
            let (objective, offset) = terms(&level.value);
            ObjectiveLevel {
                priority: level.priority,
                sense: level.sense,
                objective,
                offset,
            }
        })
        .collect();
    let flat = FlatModel {
        columns,
        rows,
        sense,
        objective: coeffs,
        offset,
        indicators,
        secondary,
    };
    check_cost_ports(&ev, &picked.ports, &flat)?;

    let defaulted = ev
        .defaulted
        .iter()
        .map(|(decl, keys)| (name(model, *decl).to_owned(), keys.len()))
        .collect();
    // Generated members are never data: the data file holds only what the caller supplied.
    let sets = leaf_order
        .iter()
        .filter(|id| demanded.contains(*id) && !flag(model, **id, "local"))
        .map(|&id| (name(model, id).to_owned(), ev.leaf_sets[&id].items.clone()))
        .collect();
    let params = ids(model)
        .filter(|id| demanded.contains(id) && model.node(*id).kind == Kind::ParamDecl)
        .map(|id| {
            let table = &ev.params[&id];
            (table.name.clone(), table.entries.clone())
        })
        .collect();
    let (inputs, holds) = algorithm_views(&mut ev, &picked)?;
    Ok((
        report,
        Some(Bound {
            flat,
            resolved: picked,
            defaulted,
            sets,
            params,
            inputs,
            holds,
        }),
    ))
}

/// The data-leaf names of the model; refuses a name two declarations share.
fn owned_names(model: &Model) -> Result<HashSet<&str>, BindError> {
    let mut owner: HashMap<&str, u32> = HashMap::new();
    let mut data_names = HashSet::new();
    for id in ids(model) {
        let kind = model.node(id).kind;
        if !matches!(
            kind,
            Kind::SetDecl | Kind::SetSubset | Kind::ParamDecl | Kind::VarDecl | Kind::Port
        ) {
            continue;
        }
        let leaf = name(model, id);
        let seen = *owner.entry(leaf).or_insert(id);
        if seen != id {
            return Err(BindError::NameCollision(format!(
                "two declarations are both named {} ({} and {}); instance data is keyed by \
                 name, so a name must be unique",
                py_repr(leaf),
                model.node(seen).kind.name(),
                kind.name()
            )));
        }
        if matches!(kind, Kind::SetDecl | Kind::SetSubset | Kind::ParamDecl) {
            data_names.insert(leaf);
        }
    }
    Ok(data_names)
}

/// A declaration means one thing everywhere it is used, so its index set, a subset's parent and a
/// parameter's default reference no enclosing binder. The frontend refuses anything else at
/// construction; a file written by hand is checked here.
fn check_closed_declarations(model: &Model) -> Result<(), BindError> {
    let depths = crate::form::modeling::eval::free_depths(model);
    for id in ids(model) {
        let slots = match model.node(id).kind {
            Kind::VarDecl | Kind::SetSubset => 1,
            Kind::ParamDecl => model.children(id).len(),
            _ => continue,
        };
        if model.children(id)[..slots]
            .iter()
            .any(|&c| depths[c as usize] != 0)
        {
            return Err(BindError::Model(format!(
                "declaration {} depends on an enclosing binder",
                name(model, id)
            )));
        }
    }
    Ok(())
}

fn check_subsets(ev: &mut Evaluator<'_>, order: &[u32]) -> Result<(), BindError> {
    let model = ev.model;
    for &id in order {
        if model.node(id).kind != Kind::SetSubset {
            continue;
        }
        let Some(members) = ev.leaf_sets.get(&id).cloned() else {
            continue;
        };
        let parent_id = model.children(id)[0];
        let Some(parent) = ev.closed_set(parent_id)? else {
            continue;
        };
        for elem in &members.items {
            if !parent.members.contains(elem) {
                let source = name(model, id).to_owned();
                ev.violate(MembershipKind::Subset, parent_id, elem.clone(), source);
            }
        }
    }
    Ok(())
}

fn check_param_keys(ev: &mut Evaluator<'_>, order: &[u32]) -> Result<(), BindError> {
    let model = ev.model;
    for &id in order {
        let Some(table) = ev.params.get(&id) else {
            continue;
        };
        let keys: Vec<Elem> = table.entries.iter().map(|(k, _)| k.clone()).collect();
        let source = table.name.clone();
        let index_set = model.children(id)[0];
        let Some(domain) = ev.closed_set(index_set)? else {
            continue;
        };
        for key in keys {
            if !domain.members.contains(&key) {
                ev.violate(MembershipKind::ParamKey, index_set, key, source.clone());
            }
        }
    }
    Ok(())
}

fn strict_coverage(ev: &mut Evaluator<'_>, order: &[u32]) -> Result<(), BindError> {
    let model = ev.model;
    for &id in order {
        let Some(table) = ev.params.get(&id) else {
            continue;
        };
        if table.has_default {
            continue;
        }
        let Some(domain) = ev.closed_set(model.children(id)[0])? else {
            continue;
        };
        let table = &ev.params[&id];
        let uncovered: Vec<Elem> = domain
            .items
            .iter()
            .filter(|k| table.get(k).is_none() && !table.invalid.contains(*k))
            .cloned()
            .collect();
        let missing = ev.missing.entry(id).or_default();
        for key in uncovered {
            missing.insert(key);
        }
    }
    Ok(())
}

/// The message of a cost port pushed against its sense.
fn cost_port_message(label: &str, port_sense: Option<&str>) -> String {
    let max = port_sense == Some("max");
    let port = if max { "max" } else { "min" };
    // A violation is always the wrong way for the port: a min port pushed up, a max port down.
    let direction = if max { "down" } else { "up" };
    let side = if max { "below" } else { "above" };
    format!(
        "the objective pushes cost port {} {direction}: a {} port only bounds its cost from \
         {side}, so this objective would not make it tight — flip the coefficient's sign or the \
         port's sense",
        py_repr(label),
        py_repr(port)
    )
}

/// An epigraph cost port is tight only when the objective pushes it the way its sense says: a
/// `min` port down (coefficient ≥ 0 when minimizing, ≤ 0 when maximizing), a `max` port up — on
/// every element of an indexed one.
fn check_cost_ports(ev: &Evaluator<'_>, ports: &[u32], flat: &FlatModel) -> Result<(), BindError> {
    check_cost_ports_at(ev, ports, flat.sense, &flat.objective)?;
    for level in &flat.secondary {
        check_cost_ports_at(ev, ports, level.sense, &level.objective)?;
    }
    Ok(())
}

/// [`check_cost_ports`] against one objective level.
fn check_cost_ports_at(
    ev: &Evaluator<'_>,
    ports: &[u32],
    sense: Sense,
    objective: &[(u32, f64)],
) -> Result<(), BindError> {
    let model = ev.model;
    let objective: HashMap<u32, f64> = objective.iter().copied().collect();
    for &port in ports {
        let node = model.node(port);
        if node.text("port_kind") != Some("cost") {
            continue;
        }
        let port_sense = node.text("sense");
        let down = port_sense != Some("max");
        let need = if down == (sense == Sense::Minimize) {
            1.0
        } else {
            -1.0
        };
        let Some(table) = ev.columns.get(&port) else {
            continue;
        };
        // In column order, which is the port's member order.
        let mut by_column: Vec<(&Elem, u32)> = table.iter().map(|(k, &c)| (k, c)).collect();
        by_column.sort_unstable_by_key(|&(_, c)| c);
        for (key, column) in by_column {
            if objective.get(&column).copied().unwrap_or(0.0) * need < 0.0 {
                let port_name = name(model, port);
                let label = if key.is_unit() {
                    port_name.to_owned()
                } else {
                    format!("{port_name}[{key}]")
                };
                return Err(BindError::CostPortSign(cost_port_message(
                    &label, port_sense,
                )));
            }
        }
    }
    Ok(())
}

/// What every algorithm of a picked instance receives: the instance's inputs, and whether each
/// reference's predicates hold.
#[allow(clippy::type_complexity)]
fn algorithm_views(
    ev: &mut Evaluator<'_>,
    picked: &Resolved,
) -> Result<(Vec<(String, Vec<(String, InputValue)>)>, Vec<(u32, bool)>), BindError> {
    let model = ev.model;
    let mut named: HashSet<&str> = HashSet::new();
    named.extend(picked.references.iter().map(|(i, _)| i.as_str()));
    named.extend(picked.lazies.iter().map(|(i, _)| i.as_str()));
    named.extend(picked.pricers.iter().map(|(i, _, _)| i.as_str()));
    let mut inputs = Vec::new();
    for pick in &picked.picks {
        if !named.contains(pick.instance.as_str()) {
            continue;
        }
        let attach = pick.node;
        let names: Vec<String> = match model.node(attach).attr("inputs") {
            Some(crate::form::modeling::ir::Attr::Tuple(atoms)) => atoms
                .iter()
                .map(|a| match a {
                    crate::form::modeling::ir::Atom::Text(s) => s.clone(),
                    crate::form::modeling::ir::Atom::Int(i) => i.to_string(),
                })
                .collect(),
            _ => Vec::new(),
        };
        let children = model.children(attach);
        let arguments = &children[children.len() - names.len()..];
        let mut values = Vec::with_capacity(names.len());
        for (input, &argument) in names.into_iter().zip(arguments) {
            values.push((input, input_value(ev, argument)?));
        }
        inputs.push((pick.instance.clone(), values));
    }
    let mut holds = Vec::with_capacity(picked.references.len());
    for &(_, reference) in &picked.references {
        let mut all = true;
        for &p in model.children(reference) {
            if !ev.holds(p)? {
                all = false;
                break;
            }
        }
        holds.push((reference, all));
    }
    Ok((inputs, holds))
}

fn input_value(ev: &mut Evaluator<'_>, id: u32) -> Result<InputValue, BindError> {
    let model = ev.model;
    let kind = model.node(id).kind;
    if matches!(
        kind,
        Kind::SetDecl
            | Kind::SetProduct
            | Kind::SetSubset
            | Kind::SetFilter
            | Kind::SetUnion
            | Kind::SetIntersect
    ) {
        let members = ev.closed_set(id)?;
        return Ok(InputValue::Set(
            members.map(|m| m.items.clone()).unwrap_or_default(),
        ));
    }
    if kind == Kind::ParamDecl {
        let index_id = model.children(id)[0];
        let index = ev.closed_set(index_id)?;
        let mut values: Vec<(Elem, f64)> = Vec::new();
        if let Some(index) = index {
            let has_default = ev.params.get(&id).is_some_and(|t| t.has_default);
            for key in &index.items {
                let supplied = ev.params.get(&id).and_then(|t| t.get(key));
                if let Some(v) = supplied {
                    values.push((key.clone(), v));
                } else if has_default && let Scalar::Num(v) = ev.default(id)? {
                    values.push((key.clone(), v));
                }
            }
        }
        let index_node = model.node(index_id);
        if index_node.kind == Kind::SetProduct && model.children(index_id).is_empty() {
            // A scalar parameter: its one value.
            let unit = Elem::unit();
            return Ok(InputValue::Number(
                values.into_iter().find(|(k, _)| *k == unit).map(|(_, v)| v),
            ));
        }
        return Ok(InputValue::Table(values));
    }
    Ok(InputValue::Number(
        match ev.scalar(id, &mut Vec::new())? {
            Scalar::Num(v) => Some(v),
            _ => None,
        },
    ))
}
