//! One picked structure instance of a bound model: its node, its inputs, which columns its ports
//! are, and the rows its cuts become.
//!
//! A structure's algorithms speak in its **ports** (a port name, a key, a value); the solver
//! works on the flat model's **columns**. These functions translate between the two, for the
//! loops `einheit::form` runs: a point read as port values for a separator, a cut over ports
//! written as a row over columns.

use std::collections::HashMap;

use crate::form::modeling::algorithms::{Cut, Inputs};
use crate::form::modeling::bind::Bound;
use crate::form::modeling::data::Elem;
use crate::form::modeling::demand::name;
use crate::form::modeling::flatten::{FlatModel, Row};
use crate::form::modeling::ir::{Atom, Attr, Kind, Model, Node};

/// Port name (unprefixed) → key → column, for one attached instance.
pub type PortColumns = HashMap<String, HashMap<Elem, u32>>;

/// The `StructAttach` node of the picked instance named `instance`.
#[must_use]
pub fn attach_of(bound: &Bound, instance: &str) -> Option<u32> {
    bound
        .resolved
        .picks
        .iter()
        .find(|p| p.instance == instance)
        .map(|p| p.node)
}

fn names(attr: Option<&Attr>) -> Vec<String> {
    match attr {
        Some(Attr::Tuple(atoms)) => atoms
            .iter()
            .map(|a| match a {
                Atom::Text(s) => s.clone(),
                Atom::Int(i) => i.to_string(),
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// A `StructAttach`'s given ports → the argument each reads as, in declaration order.
fn port_arguments(model: &Model, attach: u32) -> Vec<(String, u32)> {
    let node = model.node(attach);
    let ports = names(node.attr("ports"));
    let inputs = names(node.attr("inputs")).len();
    let children = model.children(attach);
    let end = children.len() - inputs;
    ports
        .into_iter()
        .zip(children[end - node_ports(node)..end].iter().copied())
        .collect()
}

fn node_ports(node: &Node) -> usize {
    names(node.attr("ports")).len()
}

/// Port name (unprefixed) → key → column, for one attached instance: an own port's columns, or
/// those of the model variable a given port reads as.
///
/// # Errors
/// The name of a port given any other expression, which has no columns of its own.
pub fn port_columns(model: &Model, attach: u32, flat: &FlatModel) -> Result<PortColumns, String> {
    let prefix = format!("{}.", name(model, attach));
    let mut by_var: HashMap<String, String> = HashMap::new();
    for &child in model.attach_parts(attach) {
        if model.node(child).kind == Kind::Port {
            let full = name(model, child);
            by_var.insert(
                full.to_owned(),
                full.strip_prefix(&prefix).unwrap_or(full).to_owned(),
            );
        }
    }
    for (port, argument) in port_arguments(model, attach) {
        let mut node = argument;
        if model.node(node).kind == Kind::VarAccess && model.children(node).len() == 1 {
            node = model.children(node)[0]; // a scalar variable, read as itself
        }
        if !matches!(model.node(node).kind, Kind::VarDecl | Kind::Port) {
            return Err(port);
        }
        by_var.insert(name(model, node).to_owned(), port);
    }
    let mut columns: PortColumns = by_var
        .values()
        .map(|port| (port.clone(), HashMap::new()))
        .collect();
    for (j, column) in flat.columns.iter().enumerate() {
        if let Some(port) = by_var.get(&column.var) {
            columns
                .get_mut(port)
                .expect("every port has a table")
                .insert(column.key.clone(), u32::try_from(j).expect("fits"));
        }
    }
    Ok(columns)
}

/// The inputs the picked instance named `instance` hands its algorithms, by input name.
#[must_use]
pub fn inputs_of(bound: &Bound, instance: &str) -> Inputs {
    Inputs(
        bound
            .inputs
            .iter()
            .find(|(i, _)| i == instance)
            .map(|(_, values)| values.iter().cloned().collect())
            .unwrap_or_default(),
    )
}

/// Whether the predicates of the algorithm reference `reference` hold on the bound data.
#[must_use]
pub fn holds(bound: &Bound, reference: u32) -> bool {
    bound
        .holds
        .iter()
        .find(|(r, _)| *r == reference)
        .is_some_and(|(_, h)| *h)
}

/// `cut`, an inequality over ports, written as a row over the columns `columns` maps them to and
/// named `label`. A term on a port key with no column is dropped.
#[must_use]
pub fn cut_row(cut: &Cut, columns: &PortColumns, label: String) -> Row {
    let mut coeffs: HashMap<u32, f64> = HashMap::new();
    for (port, key, coef) in &cut.coeffs {
        if let Some(&col) = columns.get(port).and_then(|keys| keys.get(key)) {
            *coeffs.entry(col).or_insert(0.0) += coef;
        }
    }
    let mut sorted: Vec<(u32, f64)> = coeffs.into_iter().filter(|&(_, v)| v != 0.0).collect();
    sorted.sort_unstable_by_key(|&(c, _)| c);
    Row {
        name: label,
        coeffs: sorted,
        lo: cut.lo,
        hi: cut.hi,
        family: String::new(),
        key: Elem::unit(),
    }
}

/// The local sets named under `prefix` (one instance's formulation, `inst.form.`), by their name
/// inside it, sorted.
#[must_use]
pub fn local_sets(model: &Model, prefix: &str) -> Vec<String> {
    let mut found: Vec<String> = (0..u32::try_from(model.len()).unwrap_or(u32::MAX))
        .filter(|&id| {
            matches!(model.node(id).kind, Kind::SetDecl | Kind::SetSubset)
                && matches!(model.node(id).attr("local"), Some(Attr::Bool(true)))
        })
        .filter_map(|id| name(model, id).strip_prefix(prefix).map(str::to_owned))
        .collect();
    found.sort();
    found.dedup();
    found
}
