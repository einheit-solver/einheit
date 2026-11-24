//! The model file, decoded into a flat node arena and validated against the closed kind set.
//!
//! A model file is `55799({"body": bytes, "producer": text, "fingerprint": text})`, where the body
//! is the canonical encoding of `["einheit_form", FORMAT_VERSION, nodes, roots]` and each node is
//! `[kind, [child ids…], {attr: value}]`. The kind set is closed and its schema is the language
//! specification: every frontend emits exactly these kinds, and a change to the set or to a kind's
//! shape is a new format version.
//!
//! [`Model::decode`] accepts only a canonical, intact file — the checks are what make the
//! fingerprint mean "this model": the SHA-256 of the body must match the header; the body must be
//! deterministic CBOR of this format version; every node must fit its kind's arity and attributes;
//! a child must precede its parent; the table must be exactly the deterministic post-order walk
//! from the roots (so nothing unreachable and no alternative numbering); no node may repeat; and
//! every binder occurrence must point inside an enclosing binder.

use std::collections::HashSet;
use std::fmt;

use sha2::{Digest, Sha256};

use crate::form::modeling::cbor::{self, Value};

/// The self-describe tag that opens every file (RFC 8949 §3.4.6).
pub const SELF_DESCRIBE: u64 = 55799;

/// The format version this reader understands.
pub const FORMAT_VERSION: i64 = 10;

/// The closed set of node kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum Kind {
    SetDecl,
    ParamDecl,
    VarDecl,
    ElementLit,
    SetProduct,
    SetSubset,
    SetFilter,
    SetUnion,
    SetIntersect,
    ElementRef,
    Project,
    IndexSym,
    ParamAccess,
    VarAccess,
    Const,
    Arith,
    Rel,
    Sum,
    Indicator,
    ConstraintFam,
    Constraint,
    Objective,
    StructDecl,
    StructAttach,
    Port,
    Formulation,
    AlgorithmRef,
}

/// A kind's schema: arity bounds, attribute contract, and whether it owns a binder.
#[derive(Debug, Clone, Copy)]
pub struct Spec {
    /// Fewest children.
    pub min: usize,
    /// Most children; `None` for any number.
    pub max: Option<usize>,
    /// Attributes every node of the kind carries.
    pub required: &'static [&'static str],
    /// Attributes a node of the kind may carry.
    pub optional: &'static [&'static str],
    /// Whether the kind binds a symbol over its child 0; its scope is children 1 onward.
    pub binds: bool,
}

const fn spec(
    min: usize,
    max: Option<usize>,
    required: &'static [&'static str],
    optional: &'static [&'static str],
    binds: bool,
) -> Spec {
    Spec {
        min,
        max,
        required,
        optional,
        binds,
    }
}

impl Kind {
    /// Every kind, in the order the specification lists them.
    pub const ALL: [Kind; 27] = [
        Kind::SetDecl,
        Kind::ParamDecl,
        Kind::VarDecl,
        Kind::ElementLit,
        Kind::SetProduct,
        Kind::SetSubset,
        Kind::SetFilter,
        Kind::SetUnion,
        Kind::SetIntersect,
        Kind::ElementRef,
        Kind::Project,
        Kind::IndexSym,
        Kind::ParamAccess,
        Kind::VarAccess,
        Kind::Const,
        Kind::Arith,
        Kind::Rel,
        Kind::Sum,
        Kind::Indicator,
        Kind::ConstraintFam,
        Kind::Constraint,
        Kind::Objective,
        Kind::StructDecl,
        Kind::StructAttach,
        Kind::Port,
        Kind::Formulation,
        Kind::AlgorithmRef,
    ];

    /// The kind's name in a file.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Kind::SetDecl => "SetDecl",
            Kind::ParamDecl => "ParamDecl",
            Kind::VarDecl => "VarDecl",
            Kind::ElementLit => "ElementLit",
            Kind::SetProduct => "SetProduct",
            Kind::SetSubset => "SetSubset",
            Kind::SetFilter => "SetFilter",
            Kind::SetUnion => "SetUnion",
            Kind::SetIntersect => "SetIntersect",
            Kind::ElementRef => "ElementRef",
            Kind::Project => "Project",
            Kind::IndexSym => "IndexSym",
            Kind::ParamAccess => "ParamAccess",
            Kind::VarAccess => "VarAccess",
            Kind::Const => "Const",
            Kind::Arith => "Arith",
            Kind::Rel => "Rel",
            Kind::Sum => "Sum",
            Kind::Indicator => "Indicator",
            Kind::ConstraintFam => "ConstraintFam",
            Kind::Constraint => "Constraint",
            Kind::Objective => "Objective",
            Kind::StructDecl => "StructDecl",
            Kind::StructAttach => "StructAttach",
            Kind::Port => "Port",
            Kind::Formulation => "Formulation",
            Kind::AlgorithmRef => "AlgorithmRef",
        }
    }

    /// The kind a file names `name`, if any.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.name() == name)
    }

    /// The kind's schema.
    #[must_use]
    pub fn spec(self) -> Spec {
        match self {
            Kind::SetDecl => spec(0, Some(0), &["name"], &["local"], false),
            Kind::ParamDecl => spec(1, Some(2), &["dtype", "name"], &["optional"], false),
            Kind::VarDecl => spec(1, Some(1), &["lb", "name", "ub", "vtype"], &[], false),
            Kind::ElementLit => spec(0, Some(0), &["key"], &[], false),
            Kind::SetProduct => spec(0, None, &["axes"], &[], false),
            Kind::SetSubset => spec(1, Some(1), &["name"], &["local"], false),
            Kind::SetFilter | Kind::Sum => spec(2, Some(2), &[], &[], true),
            Kind::SetUnion | Kind::SetIntersect => spec(2, None, &[], &[], false),
            Kind::ElementRef => spec(2, Some(2), &[], &[], false),
            Kind::Project => spec(1, Some(1), &["axis"], &[], false),
            Kind::IndexSym => spec(0, Some(0), &["debruijn"], &[], false),
            Kind::ParamAccess | Kind::VarAccess => spec(1, None, &[], &[], false),
            Kind::Const => spec(0, Some(0), &["value"], &[], false),
            Kind::Arith => spec(1, None, &["op"], &[], false),
            Kind::Rel => spec(2, Some(2), &["op"], &[], false),
            // (condition, relation): the relation holds wherever the binary condition is 1.
            Kind::Indicator => spec(2, Some(2), &[], &[], false),
            Kind::ConstraintFam => spec(2, Some(2), &[], &["name"], true),
            Kind::Constraint => spec(1, Some(1), &[], &["name"], false),
            // `priority` orders lexicographic levels (higher first, 0 when absent); `weight`
            // scales the objective within its level (1 when absent).
            Kind::Objective => spec(1, Some(1), &["sense"], &["priority", "weight"], false),
            Kind::StructDecl => spec(1, None, &["name"], &[], false),
            Kind::StructAttach => spec(1, None, &["inputs", "name", "ports", "struct"], &[], false),
            Kind::Port => spec(
                1,
                Some(1),
                &["lb", "name", "port_kind", "ub", "vtype"],
                &["sense"],
                false,
            ),
            Kind::Formulation => spec(1, None, &["name"], &["default", "relaxes"], false),
            Kind::AlgorithmRef => spec(0, None, &["id", "role"], &["version"], false),
        }
    }
}

/// One component of a tuple attribute.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Atom {
    /// A text component.
    Text(String),
    /// An integer component.
    Int(i64),
}

/// An attribute value.
#[derive(Debug, Clone, PartialEq)]
pub enum Attr {
    /// Text.
    Text(String),
    /// An integer.
    Int(i64),
    /// A float (never NaN).
    Float(f64),
    /// A boolean.
    Bool(bool),
    /// A tuple of text and integer components.
    Tuple(Vec<Atom>),
}

/// One node: its kind, a span into [`Model`]'s child arena, and its attributes by name.
#[derive(Debug, Clone)]
pub struct Node {
    /// The node's kind.
    pub kind: Kind,
    first_child: u32,
    child_count: u32,
    attrs: Vec<(String, Attr)>,
}

impl Node {
    /// Attribute `name`, if the node carries it.
    #[must_use]
    pub fn attr(&self, name: &str) -> Option<&Attr> {
        self.attrs.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    /// Text attribute `name`.
    #[must_use]
    pub fn text(&self, name: &str) -> Option<&str> {
        match self.attr(name) {
            Some(Attr::Text(s)) => Some(s),
            _ => None,
        }
    }

    /// Float attribute `name`.
    #[must_use]
    pub fn float(&self, name: &str) -> Option<f64> {
        match self.attr(name) {
            Some(Attr::Float(f)) => Some(*f),
            _ => None,
        }
    }
    /// Every attribute, by name.
    #[must_use]
    pub fn attrs(&self) -> &[(String, Attr)] {
        &self.attrs
    }
}

/// A file that is not a canonical, intact einheit_form artifact of this version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactError(pub String);

impl fmt::Display for ArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ArtifactError {}

impl From<cbor::CborError> for ArtifactError {
    fn from(e: cbor::CborError) -> Self {
        ArtifactError(format!("not canonical CBOR: {e}"))
    }
}

fn bad<T>(message: impl Into<String>) -> Result<T, ArtifactError> {
    Err(ArtifactError(message.into()))
}

/// A decoded model: the node arena in canonical order, and its statement roots.
#[derive(Debug, Clone)]
pub struct Model {
    nodes: Vec<Node>,
    children: Vec<u32>,
    roots: Vec<u32>,
    fingerprint: String,
    producer: String,
}

impl Model {
    /// Decode and validate a model file.
    ///
    /// # Errors
    /// [`ArtifactError`] unless the file is canonical, intact, and of [`FORMAT_VERSION`].
    pub fn decode(bytes: &[u8]) -> Result<Model, ArtifactError> {
        let Value::Tag(SELF_DESCRIBE, header) = cbor::decode(bytes)? else {
            return bad("a model file opens with the self-describe tag 55799");
        };
        let keys: Vec<Option<&str>> = header
            .as_map()
            .unwrap_or_default()
            .iter()
            .map(|(k, _)| k.as_text())
            .collect();
        if keys != [Some("body"), Some("producer"), Some("fingerprint")] {
            return bad("the header holds exactly body, producer and fingerprint");
        }
        let (Some(Value::Bytes(body)), Some(producer), Some(fingerprint)) = (
            header.get("body"),
            header.get("producer").and_then(Value::as_text),
            header.get("fingerprint").and_then(Value::as_text),
        ) else {
            return bad("the header's body is bytes and its producer and fingerprint are text");
        };
        let digest = hex(&Sha256::digest(body));
        if digest != fingerprint {
            return bad("the fingerprint does not match the body — the file was altered");
        }
        let mut model = Model::from_body(&cbor::decode(body)?)?;
        model.fingerprint = digest;
        model.producer = producer.to_owned();
        Ok(model)
    }

    fn from_body(body: &Value) -> Result<Model, ArtifactError> {
        let [tag, version, nodes, roots] = body.as_array().unwrap_or_default() else {
            return bad("the body is [format, version, nodes, roots]");
        };
        if tag.as_text() != Some("einheit_form") {
            return bad("not an einheit_form model");
        }
        if *version != Value::Int(FORMAT_VERSION) {
            return bad(format!(
                "format version {version:?}; this reader understands {FORMAT_VERSION}"
            ));
        }
        let (Some(records), Some(roots)) = (nodes.as_array(), roots.as_array()) else {
            return bad("nodes and roots are arrays");
        };
        let mut model = Model {
            nodes: Vec::with_capacity(records.len()),
            children: Vec::new(),
            roots: Vec::with_capacity(roots.len()),
            fingerprint: String::new(),
            producer: String::new(),
        };
        let mut seen = HashSet::with_capacity(records.len());
        for (position, record) in records.iter().enumerate() {
            let node = model.record(record, position)?;
            if !seen.insert(identity(&node, model.children_of_node(&node))) {
                return bad(format!("node {position} repeats an earlier node"));
            }
            model.nodes.push(node);
        }
        let count = model.nodes.len();
        for root in roots {
            match root {
                Value::Int(r) if usize::try_from(*r).is_ok_and(|r| r < count) => {
                    model
                        .roots
                        .push(u32::try_from(*r).expect("a node id fits u32"));
                }
                _ => return bad(format!("root {root:?} is not a node id")),
            }
        }
        if model.post_order() != (0..u32::try_from(count).expect("fits")).collect::<Vec<_>>() {
            return bad("the node table is not the canonical post-order of the roots");
        }
        model.check_binders()?;
        Ok(model)
    }

    fn record(&mut self, record: &Value, position: usize) -> Result<Node, ArtifactError> {
        let [kind, children, attrs] = record.as_array().unwrap_or_default() else {
            return bad(format!("node {position} is not [kind, children, attrs]"));
        };
        let Some(kind) = kind.as_text().and_then(Kind::from_name) else {
            return bad(format!("node {position} has an unknown kind {kind:?}"));
        };
        let Some(children) = children.as_array() else {
            return bad(format!("node {position}'s children are not an array"));
        };
        let spec = kind.spec();
        if children.len() < spec.min || spec.max.is_some_and(|max| children.len() > max) {
            return bad(format!(
                "node {position}: {} cannot take {} children",
                kind.name(),
                children.len()
            ));
        }
        let first_child = u32::try_from(self.children.len()).expect("the arena fits u32");
        for child in children {
            match child {
                Value::Int(c) if usize::try_from(*c).is_ok_and(|c| c < position) => {
                    self.children.push(u32::try_from(*c).expect("fits"));
                }
                _ => return bad(format!("node {position}'s child {child:?} is not earlier")),
            }
        }
        let Some(entries) = attrs.as_map() else {
            return bad(format!("node {position}'s attributes are not a map"));
        };
        let mut parsed = Vec::with_capacity(entries.len());
        for (name, value) in entries {
            let Some(name) = name.as_text() else {
                return bad(format!("node {position} has a non-text attribute name"));
            };
            if !spec.required.contains(&name) && !spec.optional.contains(&name) {
                return bad(format!(
                    "node {position}: {} has unknown attribute(s): {name}",
                    kind.name()
                ));
            }
            parsed.push((name.to_owned(), attr(value, position)?));
        }
        for required in spec.required {
            if !parsed.iter().any(|(n, _)| n == required) {
                return bad(format!("node {position}: {} lacks {required}", kind.name()));
            }
        }
        Ok(Node {
            kind,
            first_child,
            child_count: u32::try_from(children.len()).expect("fits"),
            attrs: parsed,
        })
    }

    /// The deterministic post-order walk from the roots — the canonical numbering.
    fn post_order(&self) -> Vec<u32> {
        self.reachable(&self.roots)
    }

    /// Every node reachable from `roots`, children first, in the deterministic post-order both
    /// sides of the format use: a root's children left to right, each subtree before the next.
    #[must_use]
    pub fn reachable(&self, roots: &[u32]) -> Vec<u32> {
        let mut order = Vec::with_capacity(self.nodes.len());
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

    /// Every binder occurrence must point inside an enclosing binder.
    fn check_binders(&self) -> Result<(), ArtifactError> {
        let mut stack: Vec<(u32, i64)> = self.roots.iter().map(|&r| (r, 0)).collect();
        let mut seen = HashSet::new();
        while let Some(state) = stack.pop() {
            if !seen.insert(state) {
                continue;
            }
            let (id, depth) = state;
            let node = self.node(id);
            if node.kind == Kind::IndexSym {
                match node.attr("debruijn") {
                    Some(Attr::Int(k)) if (0..depth).contains(k) => continue,
                    _ => return bad(format!("binder occurrence {id} dangles at depth {depth}")),
                }
            }
            let binds = node.kind.spec().binds;
            for (i, &child) in self.children(id).iter().enumerate() {
                stack.push((child, if binds && i >= 1 { depth + 1 } else { depth }));
            }
        }
        Ok(())
    }

    fn children_of_node(&self, node: &Node) -> &[u32] {
        let start = node.first_child as usize;
        &self.children[start..start + node.child_count as usize]
    }

    /// The node with id `id`.
    #[must_use]
    pub fn node(&self, id: u32) -> &Node {
        &self.nodes[id as usize]
    }

    /// The children of node `id`.
    #[must_use]
    pub fn children(&self, id: u32) -> &[u32] {
        self.children_of_node(self.node(id))
    }

    /// A `StructAttach`'s own children — its ports and realizations — without its arguments.
    ///
    /// The arguments come last: one per given port, then one per input, as the `ports` and
    /// `inputs` attributes name them. They are references into the model, never parts of the
    /// instance, so a reader walking the instance skips them.
    #[must_use]
    pub fn attach_parts(&self, id: u32) -> &[u32] {
        let node = self.node(id);
        let count = |name: &str| match node.attr(name) {
            Some(Attr::Tuple(items)) => items.len(),
            _ => 0,
        };
        let children = self.children_of_node(node);
        let tail = (count("ports") + count("inputs")).min(children.len());
        &children[..children.len() - tail]
    }

    /// The number of nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the model has no nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The statement roots, in model order.
    #[must_use]
    pub fn roots(&self) -> &[u32] {
        &self.roots
    }

    /// The SHA-256 (hex) of the canonical body — the model's identity.
    #[must_use]
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Who wrote the file, e.g. `einheit_form 0.1.0`.
    #[must_use]
    pub fn producer(&self) -> &str {
        &self.producer
    }
}

fn attr(value: &Value, position: usize) -> Result<Attr, ArtifactError> {
    Ok(match value {
        Value::Text(s) => Attr::Text(s.clone()),
        Value::Int(i) => Attr::Int(*i),
        Value::Float(f) => Attr::Float(*f),
        Value::Bool(b) => Attr::Bool(*b),
        Value::Array(items) => {
            let mut atoms = Vec::with_capacity(items.len());
            for item in items {
                atoms.push(match item {
                    Value::Text(s) => Atom::Text(s.clone()),
                    Value::Int(i) => Atom::Int(*i),
                    _ => return bad(format!("node {position} has a tuple holding {item:?}")),
                });
            }
            Attr::Tuple(atoms)
        }
        _ => {
            return bad(format!(
                "node {position} has an attribute holding {value:?}"
            ));
        }
    })
}

/// What makes two nodes the same node: kind, children, and attributes (floats by bit pattern).
fn identity(node: &Node, children: &[u32]) -> (Kind, Vec<u32>, Vec<u8>) {
    let entries = node
        .attrs
        .iter()
        .map(|(name, value)| {
            let v = match value {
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
            };
            (Value::Text(name.clone()), v)
        })
        .collect();
    let mut encoded = Vec::new();
    cbor::encode(&Value::Map(entries), &mut encoded);
    (node.kind, children.to_vec(), encoded)
}

/// Lowercase hex of `bytes`.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}
