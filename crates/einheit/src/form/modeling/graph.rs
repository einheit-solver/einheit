//! The hash-consed DAG every model is built in: interning, binder abstraction, binder hygiene,
//! canonical order, the fingerprint, the model file's encoder, and splicing a structure's template
//! into a model.
//!
//! **Interning.** A node is `(kind, children, attributes)`, and structurally equal nodes are one
//! node: shared subexpressions are physically shared, so demand analysis is linear in the DAG.
//! Attribute values are compared by type and, for a float, by bit pattern, so `true`, `1` and
//! `1.0` stay three different values and `0.0` and `-0.0` two. A node is checked against its
//! kind's schema when it is interned, so a malformed node cannot exist.
//!
//! **Binders.** A binder-owning node (`SetFilter`, `Sum`, `ConstraintFam`) ranges over its child
//! 0, and an occurrence is an `IndexSym` holding its de Bruijn index. A body is built with a *free*
//! symbol (`IndexSym{free: uid}`) and closed by [`Graph::abstract_over`] when its binder is
//! created, so models that differ only in binder names intern to the same nodes.
//!
//! **Canonical order.** Interning numbers nodes in construction order. [`Graph::reachable`] is the
//! deterministic post-order walk from the roots that a model file numbers its nodes by, so the file
//! and its fingerprint depend on the model's shape alone.
//!
//! The file layout and its decoder are [`crate::form::modeling::ir`]; this module writes what that one reads.

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::hash::{Hash, Hasher};

use sha2::{Digest, Sha256};

use crate::form::modeling::cbor::{self, Value};
use crate::form::modeling::ir::{
    ArtifactError, Atom, Attr, FORMAT_VERSION, Kind, Model, SELF_DESCRIBE, hex,
};

/// Why a node or a model cannot be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    /// A node that breaks its kind's schema, or a value outside the attribute vocabulary.
    Schema(String),
    /// A binder symbol used outside the expression that binds it, or an index that dangles.
    Hygiene(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::Schema(m) | GraphError::Hygiene(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for GraphError {}

fn schema<T>(message: impl Into<String>) -> Result<T, GraphError> {
    Err(GraphError::Schema(message.into()))
}

/// One interned node.
#[derive(Debug, Clone)]
struct GNode {
    kind: Kind,
    first: u32,
    len: u32,
    /// Sorted by name.
    attrs: Vec<(String, Attr)>,
}

/// An arena of interned nodes. Every model is built in one.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    nodes: Vec<GNode>,
    children: Vec<u32>,
    /// Structural hash → the nodes with it.
    index: HashMap<u64, Vec<u32>>,
    next_uid: i64,
}

fn hash_attr(value: &Attr, h: &mut DefaultHasher) {
    match value {
        Attr::Text(s) => {
            0u8.hash(h);
            s.hash(h);
        }
        Attr::Int(i) => {
            1u8.hash(h);
            i.hash(h);
        }
        Attr::Float(f) => {
            2u8.hash(h);
            f.to_bits().hash(h);
        }
        Attr::Bool(b) => {
            3u8.hash(h);
            b.hash(h);
        }
        Attr::Tuple(atoms) => {
            4u8.hash(h);
            atoms.hash(h);
        }
    }
}

/// Equal as the IR means it: same type, and a float by bit pattern.
fn same_attr(a: &Attr, b: &Attr) -> bool {
    match (a, b) {
        (Attr::Float(x), Attr::Float(y)) => x.to_bits() == y.to_bits(),
        (Attr::Text(x), Attr::Text(y)) => x == y,
        (Attr::Int(x), Attr::Int(y)) => x == y,
        (Attr::Bool(x), Attr::Bool(y)) => x == y,
        (Attr::Tuple(x), Attr::Tuple(y)) => x == y,
        _ => false,
    }
}

fn structural_hash(kind: Kind, children: &[u32], attrs: &[(String, Attr)]) -> u64 {
    let mut h = DefaultHasher::new();
    kind.hash(&mut h);
    children.hash(&mut h);
    for (name, value) in attrs {
        name.hash(&mut h);
        hash_attr(value, &mut h);
    }
    h.finish()
}

/// Check `(kind, children, attrs)` against the kind's schema; `attrs` sorted by name.
fn validate(kind: Kind, n_children: usize, attrs: &[(String, Attr)]) -> Result<(), GraphError> {
    let spec = kind.spec();
    if n_children < spec.min || spec.max.is_some_and(|max| n_children > max) {
        let upper = spec.max.map_or_else(|| "any".to_owned(), |m| m.to_string());
        return schema(format!(
            "{} takes {}..{upper} children, got {n_children}",
            kind.name(),
            spec.min
        ));
    }
    if attrs.windows(2).any(|w| w[0].0 == w[1].0) {
        return schema(format!("{} has duplicate attribute names", kind.name()));
    }
    for (name, value) in attrs {
        if let Attr::Float(f) = value
            && f.is_nan()
        {
            return schema(format!(
                "attribute {name} cannot be NaN — it equals nothing, not even itself"
            ));
        }
    }
    if kind == Kind::IndexSym {
        let names: Vec<&str> = attrs.iter().map(|(n, _)| n.as_str()).collect();
        if names == ["free"] || names == ["debruijn"] {
            return Ok(());
        }
        let got = if names.is_empty() {
            "(none)".to_owned()
        } else {
            names.join(", ")
        };
        return schema(format!(
            "IndexSym needs exactly one of 'free' / 'debruijn', got: {got}"
        ));
    }
    let missing: Vec<&str> = spec
        .required
        .iter()
        .copied()
        .filter(|r| !attrs.iter().any(|(n, _)| n == r))
        .collect();
    if !missing.is_empty() {
        return schema(format!(
            "{} is missing required attribute(s): {}",
            kind.name(),
            missing.join(", ")
        ));
    }
    let unknown: Vec<&str> = attrs
        .iter()
        .map(|(n, _)| n.as_str())
        .filter(|n| !spec.required.contains(n) && !spec.optional.contains(n))
        .collect();
    if !unknown.is_empty() {
        return schema(format!(
            "{} has unknown attribute(s): {}",
            kind.name(),
            unknown.join(", ")
        ));
    }
    Ok(())
}

/// An attribute value as CBOR.
#[must_use]
pub fn attr_value(value: &Attr) -> Value {
    match value {
        Attr::Text(s) => Value::Text(s.clone()),
        Attr::Int(i) => Value::Int(*i),
        Attr::Float(f) => Value::Float(*f),
        Attr::Bool(b) => Value::Bool(*b),
        Attr::Tuple(atoms) => Value::Array(
            atoms
                .iter()
                .map(|a| match a {
                    Atom::Text(s) => Value::Text(s.clone()),
                    Atom::Int(i) => Value::Int(*i),
                })
                .collect(),
        ),
    }
}

/// The body of a model file: `["einheit_form", FORMAT_VERSION, nodes, roots]`.
pub const BODY_TAG: &str = "einheit_form";

/// The kinds whose `name` attribute a structure owns, so splicing prefixes it with the instance.
const OWNED_NAMES: [Kind; 8] = [
    Kind::SetDecl,
    Kind::SetSubset,
    Kind::ParamDecl,
    Kind::VarDecl,
    Kind::Port,
    Kind::Constraint,
    Kind::ConstraintFam,
    Kind::StructAttach,
];

impl Graph {
    /// An empty graph.
    #[must_use]
    pub fn new() -> Self {
        Graph::default()
    }

    /// The number of nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the graph has no nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Node `id`'s kind.
    #[must_use]
    pub fn kind(&self, id: u32) -> Kind {
        self.nodes[id as usize].kind
    }

    /// Node `id`'s children.
    #[must_use]
    pub fn children(&self, id: u32) -> &[u32] {
        let node = &self.nodes[id as usize];
        &self.children[node.first as usize..(node.first + node.len) as usize]
    }

    /// Node `id`'s attributes, sorted by name.
    #[must_use]
    pub fn attrs(&self, id: u32) -> &[(String, Attr)] {
        &self.nodes[id as usize].attrs
    }

    /// Node `id`'s attribute `name`, if it carries it.
    #[must_use]
    pub fn attr(&self, id: u32, name: &str) -> Option<&Attr> {
        self.attrs(id)
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v)
    }

    /// Node `id`'s text attribute `name`.
    #[must_use]
    pub fn text(&self, id: u32, name: &str) -> Option<&str> {
        match self.attr(id, name) {
            Some(Attr::Text(s)) => Some(s),
            _ => None,
        }
    }

    /// The id of the node `(kind, children, attrs)`, creating it only when it is new.
    ///
    /// # Errors
    /// [`GraphError::Schema`] when the node breaks its kind's schema, a child is not a node, or an
    /// attribute is NaN.
    pub fn intern(
        &mut self,
        kind: Kind,
        children: &[u32],
        mut attrs: Vec<(String, Attr)>,
    ) -> Result<u32, GraphError> {
        if let Some(&c) = children.iter().find(|&&c| c as usize >= self.nodes.len()) {
            return schema(format!(
                "{} has child {c}, which is not a node",
                kind.name()
            ));
        }
        attrs.sort_by(|a, b| a.0.cmp(&b.0));
        validate(kind, children.len(), &attrs)?;
        let hash = structural_hash(kind, children, &attrs);
        if let Some(bucket) = self.index.get(&hash) {
            for &id in bucket {
                let node = &self.nodes[id as usize];
                if node.kind == kind
                    && self.children(id) == children
                    && node.attrs.len() == attrs.len()
                    && node
                        .attrs
                        .iter()
                        .zip(&attrs)
                        .all(|((n1, v1), (n2, v2))| n1 == n2 && same_attr(v1, v2))
                {
                    return Ok(id);
                }
            }
        }
        let id = u32::try_from(self.nodes.len()).expect("a graph holds fewer than 2^32 nodes");
        let first = u32::try_from(self.children.len()).expect("the child arena fits u32");
        self.children.extend_from_slice(children);
        self.nodes.push(GNode {
            kind,
            first,
            len: u32::try_from(children.len()).expect("fits"),
            attrs,
        });
        self.index.entry(hash).or_default().push(id);
        Ok(id)
    }

    /// An identity for a new free binder symbol.
    pub fn fresh_uid(&mut self) -> i64 {
        let uid = self.next_uid;
        self.next_uid += 1;
        uid
    }

    /// The open occurrence of binder symbol `uid`, as a body is built.
    pub fn free_sym(&mut self, uid: i64) -> u32 {
        self.intern(
            Kind::IndexSym,
            &[],
            vec![("free".to_owned(), Attr::Int(uid))],
        )
        .expect("an IndexSym with `free` is well formed")
    }

    /// The closed occurrence bound by the `debruijn`-th enclosing binder (0: the innermost).
    pub fn bound_sym(&mut self, debruijn: i64) -> u32 {
        self.intern(
            Kind::IndexSym,
            &[],
            vec![("debruijn".to_owned(), Attr::Int(debruijn))],
        )
        .expect("an IndexSym with `debruijn` is well formed")
    }

    /// Close `body` over free symbol `uid`: the binder about to be created is the innermost one,
    /// so an occurrence under `j` further binders inside `body` becomes index `j`. Occurrences
    /// already bound keep their indices.
    pub fn abstract_over(&mut self, body: u32, uid: i64) -> u32 {
        let mut memo = HashMap::new();
        self.abstract_at(body, uid, 0, &mut memo)
    }

    fn abstract_at(
        &mut self,
        body: u32,
        uid: i64,
        depth: i64,
        memo: &mut HashMap<(u32, i64), u32>,
    ) -> u32 {
        if let Some(&done) = memo.get(&(body, depth)) {
            return done;
        }
        let kind = self.kind(body);
        if kind == Kind::IndexSym
            && matches!(self.attr(body, "free"), Some(Attr::Int(u)) if *u == uid)
        {
            let bound = self.bound_sym(depth);
            memo.insert((body, depth), bound);
            return bound;
        }
        let binds = kind.spec().binds;
        let old: Vec<u32> = self.children(body).to_vec();
        let mut rebuilt = Vec::with_capacity(old.len());
        let mut changed = false;
        for (i, &child) in old.iter().enumerate() {
            let inner = if binds && i >= 1 { depth + 1 } else { depth };
            let new = self.abstract_at(child, uid, inner, memo);
            changed |= new != child;
            rebuilt.push(new);
        }
        let result = if changed {
            let attrs = self.attrs(body).to_vec();
            self.intern(kind, &rebuilt, attrs)
                .expect("a node rebuilt with new children of the same arity is well formed")
        } else {
            body
        };
        memo.insert((body, depth), result);
        result
    }

    /// Every node reachable from `roots`, children first, in the deterministic post-order a model
    /// file numbers its nodes by: a root's children left to right, each subtree before the next.
    #[must_use]
    pub fn reachable(&self, roots: &[u32]) -> Vec<u32> {
        let mut order = Vec::new();
        let mut seen = vec![false; self.nodes.len()];
        let mut stack: Vec<(u32, bool)> = roots.iter().rev().map(|&r| (r, false)).collect();
        while let Some((id, expanded)) = stack.pop() {
            let at = id as usize;
            if expanded {
                if !seen[at] {
                    seen[at] = true;
                    order.push(id);
                }
                continue;
            }
            if seen[at] {
                continue;
            }
            stack.push((id, true));
            for &child in self.children(id).iter().rev() {
                if !seen[child as usize] {
                    stack.push((child, false));
                }
            }
        }
        order
    }

    /// Refuse an occurrence under `roots` that is still free (a symbol escaped the expression
    /// that should bind it) or whose index points past every enclosing binder.
    ///
    /// # Errors
    /// [`GraphError::Hygiene`] naming the occurrence.
    pub fn check_hygiene(&self, roots: &[u32]) -> Result<(), GraphError> {
        let mut stack: Vec<(u32, i64)> = roots.iter().map(|&r| (r, 0)).collect();
        let mut seen = std::collections::HashSet::new();
        while let Some(state) = stack.pop() {
            if !seen.insert(state) {
                continue;
            }
            let (id, depth) = state;
            let kind = self.kind(id);
            if kind == Kind::IndexSym {
                if let Some(Attr::Int(uid)) = self.attr(id, "free") {
                    return Err(GraphError::Hygiene(format!(
                        "binder symbol #{uid} escaped its scope: it is still free at a statement \
                         root. Every symbol from `set.element()` must be the binder of a sum, \
                         filter, or family that encloses every use of it."
                    )));
                }
                match self.attr(id, "debruijn") {
                    Some(Attr::Int(k)) if *k < depth => continue,
                    Some(Attr::Int(k)) => {
                        return Err(GraphError::Hygiene(format!(
                            "dangling binder occurrence: de Bruijn index {k} at binder depth \
                             {depth}"
                        )));
                    }
                    _ => {
                        return Err(GraphError::Hygiene(
                            "IndexSym carries no de Bruijn index".to_owned(),
                        ));
                    }
                }
            }
            let binds = kind.spec().binds;
            for (i, &child) in self.children(id).iter().enumerate() {
                stack.push((child, if binds && i >= 1 { depth + 1 } else { depth }));
            }
        }
        Ok(())
    }

    /// The uids of every open binder symbol under `roots`, sorted; empty for a closed sub-DAG.
    #[must_use]
    pub fn free_symbols(&self, roots: &[u32]) -> Vec<i64> {
        let mut uids = BTreeSet::new();
        for id in self.reachable(roots) {
            if self.kind(id) == Kind::IndexSym
                && let Some(Attr::Int(uid)) = self.attr(id, "free")
            {
                uids.insert(*uid);
            }
        }
        uids.into_iter().collect()
    }

    /// For each node of `order` (children first), how many enclosing binders it references.
    #[must_use]
    pub fn free_depths(&self, order: &[u32]) -> HashMap<u32, i64> {
        let mut depths = HashMap::with_capacity(order.len());
        for &id in order {
            let kind = self.kind(id);
            if kind == Kind::IndexSym {
                let d = match self.attr(id, "debruijn") {
                    Some(Attr::Int(k)) => k + 1,
                    _ => 0,
                };
                depths.insert(id, d);
                continue;
            }
            let binds = kind.spec().binds;
            let mut deepest = 0;
            for (i, child) in self.children(id).iter().enumerate() {
                let mut d = depths.get(child).copied().unwrap_or(0);
                if binds && i >= 1 {
                    d -= 1;
                }
                deepest = deepest.max(d);
            }
            depths.insert(id, deepest);
        }
        depths
    }

    /// The body of the sub-DAG under `roots` as CBOR: its nodes in canonical order.
    #[must_use]
    pub fn body_value(&self, roots: &[u32]) -> Value {
        let order = self.reachable(roots);
        let mut local = vec![0i64; self.nodes.len()];
        for (i, &id) in order.iter().enumerate() {
            local[id as usize] = i64::try_from(i).expect("fits");
        }
        let nodes = order
            .iter()
            .map(|&id| {
                Value::Array(vec![
                    Value::Text(self.kind(id).name().to_owned()),
                    Value::Array(
                        self.children(id)
                            .iter()
                            .map(|&c| Value::Int(local[c as usize]))
                            .collect(),
                    ),
                    Value::Map(
                        self.attrs(id)
                            .iter()
                            .map(|(n, v)| (Value::Text(n.clone()), attr_value(v)))
                            .collect(),
                    ),
                ])
            })
            .collect();
        Value::Array(vec![
            Value::Text(BODY_TAG.to_owned()),
            Value::Int(FORMAT_VERSION),
            Value::Array(nodes),
            Value::Array(
                roots
                    .iter()
                    .map(|&r| Value::Int(local[r as usize]))
                    .collect(),
            ),
        ])
    }

    /// The canonical bytes of the sub-DAG under `roots` — what the fingerprint hashes.
    #[must_use]
    pub fn encode_body(&self, roots: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        cbor::encode(&self.body_value(roots), &mut out);
        out
    }

    /// The SHA-256 (hex) of the canonical body: the same for models that differ only in binder
    /// names or in nodes the roots do not reach.
    #[must_use]
    pub fn fingerprint(&self, roots: &[u32]) -> String {
        hex(&Sha256::digest(self.encode_body(roots)))
    }

    /// The model file of the sub-DAG under `roots`, its header naming `producer`.
    #[must_use]
    pub fn encode_model(&self, roots: &[u32], producer: &str) -> Vec<u8> {
        let body = self.encode_body(roots);
        let fingerprint = hex(&Sha256::digest(&body));
        let header = Value::Map(vec![
            (Value::Text("body".to_owned()), Value::Bytes(body)),
            (
                Value::Text("producer".to_owned()),
                Value::Text(producer.to_owned()),
            ),
            (
                Value::Text("fingerprint".to_owned()),
                Value::Text(fingerprint),
            ),
        ]);
        let mut out = Vec::new();
        cbor::encode(&Value::Tag(SELF_DESCRIBE, Box::new(header)), &mut out);
        out
    }

    /// The decoded model of the sub-DAG under `roots`, its nodes numbered by
    /// [`reachable`](Self::reachable).
    ///
    /// # Errors
    /// [`GraphError::Hygiene`] when a binder symbol under `roots` is still open.
    pub fn to_model(&self, roots: &[u32], producer: &str) -> Result<Model, GraphError> {
        self.check_hygiene(roots)?;
        Model::decode(&self.encode_model(roots, producer))
            .map_err(|e| GraphError::Schema(e.to_string()))
    }

    /// A model file read back into a graph: its nodes at the same ids, and its roots.
    ///
    /// # Errors
    /// [`ArtifactError`] unless the file is canonical and intact, and every declaration's index
    /// set, subset parent and default is closed.
    pub fn decode(bytes: &[u8]) -> Result<(Graph, Vec<u32>), ArtifactError> {
        Graph::from_model(&Model::decode(bytes)?)
    }

    /// A decoded model as a graph: its nodes at the same ids, and its roots.
    ///
    /// # Errors
    /// [`ArtifactError`] when a declaration's index set, subset parent or default references a
    /// binder.
    pub fn from_model(model: &Model) -> Result<(Graph, Vec<u32>), ArtifactError> {
        let mut graph = Graph::new();
        for id in 0..u32::try_from(model.len()).expect("fits") {
            let node = model.node(id);
            let got = graph
                .intern(node.kind, model.children(id), node.attrs().to_vec())
                .map_err(|e| ArtifactError(format!("node {id}: {e}")))?;
            if got != id {
                return Err(ArtifactError(format!(
                    "node {id} repeats node {got}: the table is not interned"
                )));
            }
        }
        let order: Vec<u32> = (0..u32::try_from(graph.len()).expect("fits")).collect();
        let depths = graph.free_depths(&order);
        for &id in &order {
            let slots: &[u32] = match graph.kind(id) {
                Kind::VarDecl | Kind::SetSubset => &graph.children(id)[..1],
                Kind::ParamDecl => graph.children(id),
                _ => continue,
            };
            if slots
                .iter()
                .any(|c| depths.get(c).copied().unwrap_or(0) > 0)
            {
                return Err(ArtifactError(format!(
                    "declaration {:?} depends on a binder",
                    graph.text(id, "name").unwrap_or("")
                )));
            }
        }
        Ok((graph, model.roots().to_vec()))
    }

    /// Copy the sub-DAG under `roots` from `source` into this graph for structure instance
    /// `instance`, and return where each copied node landed.
    ///
    /// `replace` maps a source node (an input's leaf, a port given a variable) to the node of this
    /// graph standing in for it. `inline` maps a scalar input's `ParamDecl`, and `substitute` a
    /// scalar `Port`, to an expression of this graph that replaces every access to it. Every other
    /// name the structure owns is prefixed with `instance`. Binder occurrences are de Bruijn
    /// indices and the fragments are closed, so they copy unchanged.
    ///
    /// # Errors
    /// [`GraphError::Schema`] when a replacement is not a node of this graph.
    pub fn splice(
        &mut self,
        source: &Graph,
        roots: &[u32],
        instance: &str,
        replace: &HashMap<u32, u32>,
        inline: &HashMap<u32, u32>,
        substitute: &HashMap<u32, u32>,
    ) -> Result<HashMap<u32, u32>, GraphError> {
        let mut copied: HashMap<u32, u32> = HashMap::new();
        for id in source.reachable(roots) {
            if let Some(&to) = replace.get(&id) {
                copied.insert(id, to);
                continue;
            }
            let kind = source.kind(id);
            let children = source.children(id);
            if kind == Kind::ParamAccess
                && let Some(&expr) = inline.get(&children[0])
            {
                copied.insert(id, expr);
                continue;
            }
            if kind == Kind::VarAccess
                && let Some(&expr) = substitute.get(&children[0])
            {
                copied.insert(id, expr);
                continue;
            }
            let mut attrs = source.attrs(id).to_vec();
            if OWNED_NAMES.contains(&kind) {
                for (name, value) in &mut attrs {
                    if name == "name"
                        && let Attr::Text(s) = value
                    {
                        *s = format!("{instance}.{s}");
                    }
                }
            }
            let mapped: Vec<u32> = children.iter().map(|c| copied[c]).collect();
            copied.insert(id, self.intern(kind, &mapped, attrs)?);
        }
        Ok(copied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> Attr {
        Attr::Text(s.to_owned())
    }

    #[test]
    fn structurally_equal_nodes_are_one_node_and_typed_values_stay_apart() {
        let mut g = Graph::new();
        let a = g.intern(Kind::Const, &[], vec![("value".into(), Attr::Float(1.0))]);
        let b = g.intern(Kind::Const, &[], vec![("value".into(), Attr::Float(1.0))]);
        assert_eq!(a, b);
        let int = g.intern(Kind::Const, &[], vec![("value".into(), Attr::Int(1))]);
        let boolean = g.intern(Kind::Const, &[], vec![("value".into(), Attr::Bool(true))]);
        let negative_zero = g.intern(Kind::Const, &[], vec![("value".into(), Attr::Float(-0.0))]);
        let zero = g.intern(Kind::Const, &[], vec![("value".into(), Attr::Float(0.0))]);
        let ids = [
            a.unwrap(),
            int.unwrap(),
            boolean.unwrap(),
            zero.unwrap(),
            negative_zero.unwrap(),
        ];
        let distinct: BTreeSet<u32> = ids.into_iter().collect();
        assert_eq!(distinct.len(), 5);
    }

    #[test]
    fn a_node_outside_its_schema_is_refused() {
        let mut g = Graph::new();
        assert!(matches!(
            g.intern(Kind::SetDecl, &[], vec![]),
            Err(GraphError::Schema(m)) if m.contains("missing required")
        ));
        assert!(matches!(
            g.intern(Kind::SetDecl, &[], vec![("name".into(), text("N")), ("x".into(), Attr::Int(1))]),
            Err(GraphError::Schema(m)) if m.contains("unknown attribute")
        ));
        assert!(matches!(
            g.intern(
                Kind::Const,
                &[],
                vec![("value".into(), Attr::Float(f64::NAN))]
            ),
            Err(GraphError::Schema(_))
        ));
        assert!(g.intern(Kind::IndexSym, &[], vec![]).is_err());
    }

    #[test]
    fn alpha_equivalent_sums_are_one_node() {
        let mut g = Graph::new();
        let set = g
            .intern(Kind::SetDecl, &[], vec![("name".into(), text("N"))])
            .unwrap();
        let x = g
            .intern(
                Kind::VarDecl,
                &[set],
                vec![
                    ("name".into(), text("x")),
                    ("vtype".into(), text("cont")),
                    ("lb".into(), Attr::Float(0.0)),
                    ("ub".into(), Attr::Float(f64::INFINITY)),
                ],
            )
            .unwrap();
        let sum = |g: &mut Graph| {
            let uid = g.fresh_uid();
            let sym = g.free_sym(uid);
            let access = g.intern(Kind::VarAccess, &[x, sym], vec![]).unwrap();
            let body = g.abstract_over(access, uid);
            g.intern(Kind::Sum, &[set, body], vec![]).unwrap()
        };
        let (first, second) = (sum(&mut g), sum(&mut g));
        assert_eq!(first, second);
        assert!(g.free_symbols(&[first]).is_empty());
        g.check_hygiene(&[first]).unwrap();
    }

    #[test]
    fn an_escaped_symbol_is_refused_at_the_root() {
        let mut g = Graph::new();
        let uid = g.fresh_uid();
        let sym = g.free_sym(uid);
        assert_eq!(g.free_symbols(&[sym]), vec![uid]);
        assert!(matches!(
            g.check_hygiene(&[sym]),
            Err(GraphError::Hygiene(_))
        ));
    }

    #[test]
    fn only_the_three_scoping_kinds_bind_and_every_arity_is_coherent() {
        let binders: Vec<Kind> = Kind::ALL.into_iter().filter(|k| k.spec().binds).collect();
        assert_eq!(binders, [Kind::SetFilter, Kind::Sum, Kind::ConstraintFam]);
        for kind in Kind::ALL {
            let spec = kind.spec();
            assert!(
                spec.max.is_none_or(|max| max >= spec.min),
                "{}",
                kind.name()
            );
            // A binder ranges over child 0, outside its own scope: it needs a domain and a body.
            if spec.binds {
                assert!(spec.min >= 2, "{}", kind.name());
            }
        }
    }

    #[test]
    fn a_model_round_trips_through_its_file() {
        let mut g = Graph::new();
        let unit = g
            .intern(
                Kind::SetProduct,
                &[],
                vec![("axes".into(), Attr::Tuple(vec![]))],
            )
            .unwrap();
        let c = g
            .intern(
                Kind::ParamDecl,
                &[unit],
                vec![("name".into(), text("C")), ("dtype".into(), text("real"))],
            )
            .unwrap();
        let access = g.intern(Kind::ParamAccess, &[c], vec![]).unwrap();
        let objective = g
            .intern(
                Kind::Objective,
                &[access],
                vec![("sense".into(), text("min"))],
            )
            .unwrap();
        let bytes = g.encode_model(&[objective], "test");
        let (back, roots) = Graph::decode(&bytes).unwrap();
        assert_eq!(back.encode_model(&roots, "test"), bytes);
        assert_eq!(back.fingerprint(&roots), g.fingerprint(&[objective]));
    }
}
