//! Static demand analysis — what data a model needs, answered before any data exists.
//!
//! Because the DAG is total, "what must be supplied?" is a walk over the model, not a guess. The
//! walk collects, per data leaf:
//!
//! - every **set** leaf (`SetDecl`, `SetSubset`) — its elements are demanded;
//! - every **parameter**, with its index set, dtype, whether it has a default, and whether some
//!   access ranges over the *whole* index set (`full`) or only a restriction of it (`partial` — a
//!   filter, a literal, a subset). In demand-driven mode a `partial` parameter needs only the
//!   touched entries; in strict mode every demanded parameter needs all of them;
//! - every **obligation** — a literal `S[key]` whose membership bind will check, and every
//!   `subset` edge bind will check member by member.
//!
//! With structures, a leaf only some realizations read is demanded only if one of them is picked.
//! Each set and parameter therefore carries `realizations`: empty when the model demands it
//! whatever is picked, otherwise the `instance:formulation` pairs that read it.
//!
//! The model file holds exactly the nodes reachable from the roots, in canonical order, so every
//! node of a decoded [`Model`] is part of the model.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use crate::form::modeling::data::Elem;
use crate::form::modeling::ir::{Atom, Attr, Kind, Model};

/// A set whose elements must be supplied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetDemand {
    /// The set's name.
    pub name: String,
    /// `set` or `subset`.
    pub kind: &'static str,
    /// The axis names a member must carry; empty for a set not built on a product.
    pub axes: Vec<String>,
    /// For a subset, the set its members must belong to.
    pub parent: Option<String>,
    /// `instance:formulation` pairs that read it; empty when it is demanded whatever is picked.
    pub realizations: Vec<String>,
}

/// A parameter whose values must be supplied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamDemand {
    /// The parameter's name.
    pub name: String,
    /// Its index set, described.
    pub index: String,
    /// The axis names of its index set.
    pub axes: Vec<String>,
    /// `float` or `int`.
    pub dtype: String,
    /// Whether it has a default.
    pub has_default: bool,
    /// `full` when some access ranges over the whole index set, else `partial`.
    pub coverage: &'static str,
    /// `instance:formulation` pairs that read it; empty when it is demanded whatever is picked.
    pub realizations: Vec<String>,
    /// It may be absent: the formulations that read it are then not eligible.
    pub optional: bool,
}

/// A membership bind will check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Obligation {
    /// `element_ref` or `subset`.
    pub kind: &'static str,
    /// The set membership is checked against.
    pub set: String,
    /// The literal key, for an `element_ref`.
    pub element: Option<Elem>,
    /// The subset whose every member is checked, for a `subset` edge.
    pub subset: Option<String>,
}

/// The whole demand of a model: what to fetch before binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataDemand {
    /// The demanded sets, in model order.
    pub sets: Vec<SetDemand>,
    /// The demanded parameters, in model order.
    pub params: Vec<ParamDemand>,
    /// The memberships bind will check.
    pub obligations: Vec<Obligation>,
}

/// The node ids of a model, in canonical order.
pub(crate) fn ids(model: &Model) -> impl Iterator<Item = u32> + use<> {
    0..u32::try_from(model.len()).expect("a model's node count fits u32")
}

/// A node's `name` attribute, or the empty string.
pub fn name(model: &Model, id: u32) -> &str {
    model.node(id).text("name").unwrap_or("")
}

/// Whether attribute `key` of node `id` is `true`.
pub(crate) fn flag(model: &Model, id: u32, key: &str) -> bool {
    matches!(model.node(id).attr(key), Some(Attr::Bool(true)))
}

/// The demand of a model, in canonical node order.
#[must_use]
pub fn analyze_demand(model: &Model) -> DataDemand {
    let full = fully_accessed(model);
    let only = conditional(model);
    let mut demand = DataDemand {
        sets: Vec::new(),
        params: Vec::new(),
        obligations: Vec::new(),
    };
    for id in ids(model) {
        if flag(model, id, "local") {
            continue; // generated while solving, never data: nothing to fetch
        }
        let node = model.node(id);
        let realizations = only.get(&id).cloned().unwrap_or_default();
        match node.kind {
            Kind::SetDecl => demand.sets.push(SetDemand {
                name: name(model, id).to_owned(),
                kind: "set",
                axes: Vec::new(),
                parent: None,
                realizations,
            }),
            Kind::SetSubset => {
                let parent = describe(model, model.children(id)[0]);
                demand.sets.push(SetDemand {
                    name: name(model, id).to_owned(),
                    kind: "subset",
                    axes: axes_of(model, id),
                    parent: Some(parent.clone()),
                    realizations,
                });
                demand.obligations.push(Obligation {
                    kind: "subset",
                    set: parent,
                    element: None,
                    subset: Some(name(model, id).to_owned()),
                });
            }
            Kind::ParamDecl => {
                let index = model.children(id)[0];
                demand.params.push(ParamDemand {
                    name: name(model, id).to_owned(),
                    index: describe(model, index),
                    axes: axes_of(model, index),
                    dtype: node.text("dtype").unwrap_or("float").to_owned(),
                    has_default: model.children(id).len() == 2,
                    coverage: if full.contains(&id) {
                        "full"
                    } else {
                        "partial"
                    },
                    realizations,
                    optional: flag(model, id, "optional"),
                });
            }
            Kind::ElementRef => {
                let (target, lit) = (model.children(id)[0], model.children(id)[1]);
                demand.obligations.push(Obligation {
                    kind: "element_ref",
                    set: describe(model, target),
                    element: Some(element_key(model, lit)),
                    subset: None,
                });
            }
            _ => {}
        }
    }
    demand
}

/// A stable text description of a set expression — the name a report uses for it.
///
/// A declared set is its name; a derived set is written as a call over its operands —
/// `product(tail=Nodes, head=Nodes)`, `filter(Arcs)`, `union(A, B)`; the unit set is `product()`.
#[must_use]
pub fn describe(model: &Model, set: u32) -> String {
    let node = model.node(set);
    let children = model.children(set);
    let list = |sep: &str| {
        children
            .iter()
            .map(|&c| describe(model, c))
            .collect::<Vec<_>>()
            .join(sep)
    };
    match node.kind {
        Kind::SetDecl | Kind::SetSubset => name(model, set).to_owned(),
        Kind::SetProduct => {
            let axes = axes_of(model, set);
            let parts: Vec<String> = axes
                .iter()
                .zip(children)
                .map(|(a, &c)| format!("{a}={}", describe(model, c)))
                .collect();
            format!("product({})", parts.join(", "))
        }
        Kind::SetFilter => format!("filter({})", describe(model, children[0])),
        Kind::SetUnion => format!("union({})", list(", ")),
        Kind::SetIntersect => format!("intersect({})", list(", ")),
        other => format!("<{}>", other.name()),
    }
}

/// The `SetProduct` in `set`'s ancestor chain, if any — the source of axis names.
#[must_use]
pub fn product_of(model: &Model, mut set: u32) -> Option<u32> {
    loop {
        match model.node(set).kind {
            Kind::SetProduct => return Some(set),
            Kind::SetSubset | Kind::SetFilter => set = model.children(set)[0],
            _ => return None,
        }
    }
}

/// Whether `set` is `ancestor` or a restriction of it (a subset or filter chain).
#[must_use]
pub fn traces_to(model: &Model, mut set: u32, ancestor: u32) -> bool {
    loop {
        if set == ancestor {
            return true;
        }
        if matches!(model.node(set).kind, Kind::SetSubset | Kind::SetFilter) {
            set = model.children(set)[0];
        } else {
            return false;
        }
    }
}

/// The axis names of the product underneath `set`, or none.
#[must_use]
pub fn axes_of(model: &Model, set: u32) -> Vec<String> {
    let Some(product) = product_of(model, set) else {
        return Vec::new();
    };
    match model.node(product).attr("axes") {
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

/// The element an `ElementLit` names.
#[must_use]
pub fn element_key(model: &Model, lit: u32) -> Elem {
    let atom = |a: &Atom| match a {
        Atom::Text(s) => Elem::Text(Arc::from(s.as_str())),
        Atom::Int(i) => Elem::Int(*i),
    };
    match model.node(lit).attr("key") {
        Some(Attr::Text(s)) => Elem::Text(Arc::from(s.as_str())),
        Some(Attr::Int(i)) => Elem::Int(*i),
        Some(Attr::Tuple(atoms)) => Elem::Tuple(atoms.iter().map(atom).collect::<Vec<_>>().into()),
        _ => Elem::unit(),
    }
}

/// Leaves only some realizations read, with the sorted `instance:formulation` pairs that do.
///
/// The *core* is everything reachable without entering a formulation: plain statements, the
/// objective, every top-level instance's ports, and every applicability predicate (read to make
/// the pick). A leaf in the core is always demanded. Any other leaf is demanded by the
/// formulations that reach it — and, through nesting, by every formulation enclosing them; an
/// instance attached inside a formulation belongs to that formulation, ports and predicates
/// included. A leaf only an algorithm's predicates read is labelled with the algorithm.
fn conditional(model: &Model) -> HashMap<u32, Vec<String>> {
    let mut core_roots: Vec<u32> = Vec::new();
    let mut labelled: Vec<(String, u32)> = Vec::new();
    let mut stack: Vec<(u32, Option<String>)> = model.roots().iter().map(|&r| (r, None)).collect();
    let claim = |id: u32,
                 label: &Option<String>,
                 core: &mut Vec<u32>,
                 labelled: &mut Vec<(String, u32)>| match label {
        None => core.push(id),
        Some(l) => labelled.push((l.clone(), id)),
    };
    while let Some((id, enclosing)) = stack.pop() {
        if model.node(id).kind != Kind::StructAttach {
            claim(id, &enclosing, &mut core_roots, &mut labelled);
            continue;
        }
        let instance = name(model, id).to_owned();
        for &child in model.attach_parts(id) {
            let part = model.node(child);
            match part.kind {
                Kind::Formulation => {
                    let label = format!("{instance}:{}", name(model, child));
                    for &piece in model.children(child) {
                        match model.node(piece).kind {
                            // A predicate is read to make the pick.
                            Kind::Rel => claim(piece, &enclosing, &mut core_roots, &mut labelled),
                            Kind::StructAttach => stack.push((piece, Some(label.clone()))),
                            Kind::AlgorithmRef => {}
                            _ => {
                                labelled.push((label.clone(), piece));
                                if let Some(outer) = &enclosing {
                                    labelled.push((outer.clone(), piece));
                                }
                            }
                        }
                    }
                }
                Kind::Port => claim(child, &enclosing, &mut core_roots, &mut labelled),
                Kind::AlgorithmRef => {
                    let id = part.text("id").unwrap_or("");
                    labelled.push((format!("{instance}:{id}"), child));
                }
                _ => {}
            }
        }
        // An argument is a reference, not a demand: whatever reads it demands it.
    }
    let core: HashSet<u32> = model.reachable(&core_roots).into_iter().collect();
    let mut readers: HashMap<u32, BTreeSet<String>> = HashMap::new();
    for (label, root) in labelled {
        for id in model.reachable(&[root]) {
            if !core.contains(&id) {
                readers.entry(id).or_default().insert(label.clone());
            }
        }
    }
    readers
        .into_iter()
        .map(|(id, labels)| (id, labels.into_iter().collect()))
        .collect()
}

/// The `ParamDecl` ids some access reaches over the parameter's whole index set.
///
/// An access covers the whole index set when its index is a binder ranging over exactly that set
/// (or, for a product index, one binder per axis ranging over exactly that factor). The walk
/// carries the stack of enclosing binder domains, innermost first, which is what resolves an
/// `IndexSym`'s de Bruijn index to the set it ranges over.
fn fully_accessed(model: &Model) -> HashSet<u32> {
    let mut full = HashSet::new();
    let mut stack: Vec<(u32, Rc<Vec<u32>>)> = model
        .roots()
        .iter()
        .map(|&r| (r, Rc::new(Vec::new())))
        .collect();
    let mut seen: HashSet<(u32, Vec<u32>)> = HashSet::new();
    while let Some((id, domains)) = stack.pop() {
        if !seen.insert((id, domains.to_vec())) {
            continue;
        }
        let node = model.node(id);
        let children = model.children(id);
        if node.kind == Kind::ParamAccess && covers(model, children, &domains) {
            full.insert(children[0]);
        }
        let binds = node.kind.spec().binds;
        let inner = if binds {
            let mut deeper = vec![children[0]];
            deeper.extend(domains.iter());
            Some(Rc::new(deeper))
        } else {
            None
        };
        for (i, &child) in children.iter().enumerate() {
            let scope = match &inner {
                Some(d) if i >= 1 => Rc::clone(d),
                _ => Rc::clone(&domains),
            };
            stack.push((child, scope));
        }
    }
    full
}

/// Whether an access's index ranges over its declaration's whole index set; `domains` is the
/// stack of enclosing binder domains, innermost first.
fn covers(model: &Model, children: &[u32], domains: &[u32]) -> bool {
    let (decl, index) = (children[0], &children[1..]);
    let index_set = model.children(decl)[0];
    let binder_domain = |occurrence: u32| {
        let node = model.node(occurrence);
        if node.kind != Kind::IndexSym {
            return None;
        }
        match node.attr("debruijn") {
            Some(Attr::Int(k)) => usize::try_from(*k)
                .ok()
                .and_then(|k| domains.get(k).copied()),
            _ => None,
        }
    };
    if index.is_empty() {
        return true; // a scalar has one entry, and the access touches it
    }
    if index.len() == 1 && binder_domain(index[0]) == Some(index_set) {
        return true;
    }
    let target = model.node(index_set);
    if target.kind != Kind::SetProduct || model.children(index_set).len() != index.len() {
        return false;
    }
    index
        .iter()
        .zip(model.children(index_set))
        .all(|(&component, &factor)| binder_domain(component) == Some(factor))
}
