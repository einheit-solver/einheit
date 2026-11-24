//! A model built in Rust as a Python program builds one: sets, parameters, variables, rows,
//! objectives and structure instances, interned into a [`Graph`].
//!
//! Every operation builds the node the Python surface builds for the same statement, so a model
//! written either way has the same file and the same fingerprint. Nothing is evaluated: a sum is
//! one node however large its set will be, and its body is built once, on a fresh binder symbol,
//! then closed over it.
//!
//! ```
//! use einheit::form::builder::{Builder, DType, VarType};
//!
//! # fn main() -> Result<(), einheit::form::BuildError> {
//! let mut m = Builder::new();
//! let items = m.set("Items")?;
//! let value = m.param("v", items, DType::Real)?;
//! let weight = m.param("w", items, DType::Int)?;
//! let capacity = m.scalar_param("C", DType::Real)?;
//! let pick = m.var("x", items, VarType::Bin, 0.0, f64::INFINITY)?;
//! let load = m.sum(items, |m, i| {
//!     let (w, x) = (m.param_at(weight, &[i])?, m.var_at(pick, &[i])?);
//!     Ok(m.mul(w, x))
//! })?;
//! let fits = m.le(load, capacity);
//! m.add(fits, Some("capacity"))?;
//! let total = m.sum(items, |m, i| {
//!     let (v, x) = (m.param_at(value, &[i])?, m.var_at(pick, &[i])?);
//!     Ok(m.mul(v, x))
//! })?;
//! m.maximize(total)?;
//! let model = m.model()?;
//! # let _ = model;
//! # Ok(())
//! # }
//! ```

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::form::modeling::graph::{Graph, GraphError};
use crate::form::modeling::ir::{ArtifactError, Atom, Attr, Kind, Model};

/// Why a model cannot be built as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildError {
    /// A node outside its kind's schema, or a binder symbol out of its scope.
    Graph(GraphError),
    /// One name for two declarations, or two instances.
    NameCollision(String),
    /// An operand of the wrong kind: an index over the wrong set, a strict relation as a row.
    TypeMismatch(String),
    /// An objective that pushes a cost port the wrong way.
    CostPortSign(String),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuildError::Graph(e) => write!(f, "{e}"),
            BuildError::NameCollision(m)
            | BuildError::TypeMismatch(m)
            | BuildError::CostPortSign(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for BuildError {}

impl From<GraphError> for BuildError {
    fn from(e: GraphError) -> Self {
        BuildError::Graph(e)
    }
}

fn mismatch<T>(message: impl Into<String>) -> Result<T, BuildError> {
    Err(BuildError::TypeMismatch(message.into()))
}

/// A set-valued node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Set(pub u32);

/// An element-valued node: a binder symbol, a literal member, or an axis of one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Element {
    /// The node.
    pub node: u32,
    /// The set it ranges over.
    pub set: u32,
    uid: Option<i64>,
}

/// A scalar expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Expr(pub u32);

/// A relation: a row's body, or a filter's predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rel(pub u32);

/// A parameter's declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Param(pub u32);

/// A variable's declaration, or a structure instance's port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Var(pub u32);

/// A row, a family of rows, an instance, or the objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Statement(pub u32);

/// A variable's type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarType {
    /// Continuous.
    Cont,
    /// Integer.
    Int,
    /// Binary.
    Bin,
}

impl VarType {
    fn name(self) -> &'static str {
        match self {
            VarType::Cont => "cont",
            VarType::Int => "int",
            VarType::Bin => "bin",
        }
    }
}

/// What bind checks a parameter's values against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// Any number.
    Real,
    /// Whole numbers.
    Int,
}

impl DType {
    fn name(self) -> &'static str {
        match self {
            DType::Real => "real",
            DType::Int => "int",
        }
    }
}

fn text(s: &str) -> Attr {
    Attr::Text(s.to_owned())
}

/// A structure on its own, read from its file: its declaration in a graph of its own, and where
/// each of its parts lives there.
#[derive(Debug, Clone)]
pub struct Template {
    graph: Graph,
    decl: u32,
    name: String,
    inputs: Vec<(String, u32)>,
    ports: Vec<(String, u32)>,
    formulations: Vec<u32>,
    references: Vec<u32>,
}

impl Template {
    /// A structure's file — the model file whose one root is its `StructDecl` — read as a
    /// template.
    ///
    /// # Errors
    /// [`ArtifactError`] unless the file is canonical and its one root a `StructDecl`.
    pub fn decode(bytes: &[u8]) -> Result<Template, ArtifactError> {
        let (graph, roots) = Graph::decode(bytes)?;
        let [decl] = roots[..] else {
            return Err(ArtifactError("a structure's file has one root".to_owned()));
        };
        Template::from_decl(graph, decl)
    }

    /// The structure whose `StructDecl` is `decl` in `graph`.
    ///
    /// # Errors
    /// [`ArtifactError`] unless `decl` is a `StructDecl` of inputs, ports, formulations and
    /// algorithm references.
    pub fn from_decl(graph: Graph, decl: u32) -> Result<Template, ArtifactError> {
        if graph.kind(decl) != Kind::StructDecl {
            return Err(ArtifactError(
                "a structure's file has a StructDecl as its root".to_owned(),
            ));
        }
        let mut template = Template {
            name: graph.text(decl, "name").unwrap_or_default().to_owned(),
            decl,
            inputs: Vec::new(),
            ports: Vec::new(),
            formulations: Vec::new(),
            references: Vec::new(),
            graph,
        };
        for &part in template.graph.children(decl) {
            let named = || {
                template
                    .graph
                    .text(part, "name")
                    .unwrap_or_default()
                    .to_owned()
            };
            match template.graph.kind(part) {
                Kind::SetDecl | Kind::SetSubset | Kind::ParamDecl => {
                    let name = named();
                    template.inputs.push((name, part));
                }
                Kind::Port => {
                    let name = named();
                    template.ports.push((name, part));
                }
                Kind::Formulation => template.formulations.push(part),
                Kind::AlgorithmRef => template.references.push(part),
                other => {
                    return Err(ArtifactError(format!(
                        "a StructDecl holds inputs, ports, formulations and algorithm \
                         references, not a {}",
                        other.name()
                    )));
                }
            }
        }
        Ok(template)
    }

    /// The structure's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether input leaf `leaf` is a scalar: a parameter over the unit set.
    pub(crate) fn is_scalar_input(&self, leaf: u32) -> bool {
        let g = &self.graph;
        g.kind(leaf) == Kind::ParamDecl && {
            let index = g.children(leaf)[0];
            g.kind(index) == Kind::SetProduct && g.children(index).is_empty()
        }
    }

    /// The structure's file: the model file whose one root is its declaration.
    #[must_use]
    pub fn to_bytes(&self, producer: &str) -> Vec<u8> {
        self.graph.encode_model(&[self.decl], producer)
    }

    /// The fingerprint of the structure's file.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        self.graph.fingerprint(&[self.decl])
    }

    /// The structure's graph and its declaration.
    #[must_use]
    pub fn graph(&self) -> (&Graph, u32) {
        (&self.graph, self.decl)
    }
}

/// A structure attached to a model: the instance's own inputs and ports, in the model's terms.
#[derive(Debug, Clone)]
pub struct Instance {
    /// The `StructAttach` node.
    pub statement: Statement,
    inputs: Vec<(String, u32)>,
    ports: Vec<(String, u32)>,
}

impl Instance {
    /// Input `name`'s leaf: a set input as a [`Set`].
    #[must_use]
    pub fn set(&self, name: &str) -> Option<Set> {
        self.input(name).map(Set)
    }

    /// Input `name`'s leaf: a parameter input as a [`Param`].
    #[must_use]
    pub fn param(&self, name: &str) -> Option<Param> {
        self.input(name).map(Param)
    }

    fn input(&self, name: &str) -> Option<u32> {
        self.inputs
            .iter()
            .find(|(n, _)| n == name)
            .map(|&(_, id)| id)
    }

    /// Port `name`, as a variable.
    #[must_use]
    pub fn port(&self, name: &str) -> Option<Var> {
        self.ports
            .iter()
            .find(|(n, _)| n == name)
            .map(|&(_, id)| Var(id))
    }
}

/// What an attachment gives one of a structure's inputs or ports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Arg {
    /// A set of the model, for a set input.
    Set(Set),
    /// A parameter of the model, for a parameter input.
    Param(Param),
    /// A number, for a scalar input.
    Number(f64),
    /// An expression of the model: for a scalar input, data only; for a scalar port, anything.
    Expr(Expr),
    /// A variable of the model, for a port over the same set.
    Var(Var),
}

/// What an attachment's arguments do to the template.
#[derive(Debug, Default)]
struct Binding {
    /// An input's leaf, or a port given a variable, → the node standing in for it.
    replace: HashMap<u32, u32>,
    /// A scalar input's `ParamDecl` → the expression replacing every access to it.
    inline: HashMap<u32, u32>,
    /// A scalar port given an expression → that expression.
    substitute: HashMap<u32, u32>,
    /// A given port's name → the node the `StructAttach` records as its argument, in
    /// declaration order.
    arguments: Vec<(String, u32)>,
    /// The port bounds a given argument does not already imply.
    bounds: Vec<PortBound>,
}

/// A given port's declared bounds, where its argument can reach past them.
#[derive(Debug)]
struct PortBound {
    port: String,
    argument: Arg,
    index: Option<Set>,
    lb: Option<f64>,
    ub: Option<f64>,
}

/// The interval `node` lies in for every value of its variables within their bounds: interval
/// arithmetic over constants and variables; anything that depends on data is unbounded, since
/// no data is bound yet.
fn implied_range(graph: &Graph, node: u32) -> (f64, f64) {
    const UNKNOWN: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
    let number = |id: u32, attr: &str| match graph.attr(id, attr) {
        Some(Attr::Float(v)) => *v,
        #[allow(clippy::cast_precision_loss)]
        Some(Attr::Int(v)) => *v as f64,
        _ => f64::NAN,
    };
    match graph.kind(node) {
        Kind::Const => {
            let v = number(node, "value");
            (v, v)
        }
        Kind::VarAccess => {
            let decl = graph.children(node)[0];
            (number(decl, "lb"), number(decl, "ub"))
        }
        Kind::Arith => {
            let children = graph.children(node);
            let parts: Vec<(f64, f64)> =
                children.iter().map(|&c| implied_range(graph, c)).collect();
            match graph.text(node, "op").unwrap_or_default() {
                "neg" => (-parts[0].1, -parts[0].0),
                "add" => (parts[0].0 + parts[1].0, parts[0].1 + parts[1].1),
                "sub" => (parts[0].0 - parts[1].1, parts[0].1 - parts[1].0),
                "mul" => times(parts[0], parts[1]),
                "div" if parts[1].0 == parts[1].1 && parts[1].0 != 0.0 => {
                    let r = 1.0 / parts[1].0;
                    times(parts[0], (r, r))
                }
                _ => UNKNOWN,
            }
        }
        _ => UNKNOWN,
    }
}

/// The product of two intervals; `0 · ∞` is 0, since a variable fixed at zero contributes
/// nothing however wide the other side.
fn times(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for p in [a.0, a.1] {
        for q in [b.0, b.1] {
            let v = if p == 0.0 || q == 0.0 { 0.0 } else { p * q };
            low = low.min(v);
            high = high.max(v);
        }
    }
    (low, high)
}

/// A model under construction.
#[derive(Debug, Clone, Default)]
pub struct Builder {
    graph: Graph,
    constraints: Vec<u32>,
    objectives: Vec<u32>,
    declared: HashMap<String, u32>,
    instances: HashSet<String>,
}

const DECLARATIONS: [Kind; 5] = [
    Kind::SetDecl,
    Kind::SetSubset,
    Kind::ParamDecl,
    Kind::VarDecl,
    Kind::Port,
];

impl Builder {
    /// An empty model.
    #[must_use]
    pub fn new() -> Self {
        Builder::default()
    }

    /// The graph the model is built in.
    #[must_use]
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub(crate) fn intern(
        &mut self,
        kind: Kind,
        children: &[u32],
        attrs: Vec<(String, Attr)>,
    ) -> u32 {
        self.graph
            .intern(kind, children, attrs)
            .expect("the builder interns only well-formed nodes")
    }

    pub(crate) fn declare(
        &mut self,
        name: &str,
        kind: Kind,
        children: &[u32],
        attrs: Vec<(String, Attr)>,
    ) -> Result<u32, BuildError> {
        let node = self.graph.intern(kind, children, attrs)?;
        let owner = *self.declared.entry(name.to_owned()).or_insert(node);
        if owner != node {
            return Err(BuildError::NameCollision(format!(
                "'{name}' is already declared as a {}; instance data is keyed by name, so a \
                 name must identify one declaration",
                self.graph.kind(owner).name()
            )));
        }
        Ok(node)
    }

    pub(crate) fn require_closed(&self, node: u32, role: &str) -> Result<(), BuildError> {
        if self.graph.free_symbols(&[node]).is_empty() {
            Ok(())
        } else {
            Err(BuildError::Graph(GraphError::Hygiene(format!(
                "{role} depends on a binder symbol; a declaration must mean the same thing \
                 everywhere it is used, so it cannot vary with an enclosing sum or family"
            ))))
        }
    }

    // ------------------------------------------------------------------ sets ----------------

    /// A root set: a data leaf whose members arrive at bind.
    ///
    /// # Errors
    /// When `name` is already declared.
    pub fn set(&mut self, name: &str) -> Result<Set, BuildError> {
        self.declare(name, Kind::SetDecl, &[], vec![("name".into(), text(name))])
            .map(Set)
    }

    /// A set whose members are data, each a member of `parent`.
    ///
    /// # Errors
    /// When `name` is already declared, or `parent` depends on a binder symbol.
    pub fn subset(&mut self, parent: Set, name: &str) -> Result<Set, BuildError> {
        self.require_closed(parent.0, &format!("the parent of subset '{name}'"))?;
        self.declare(
            name,
            Kind::SetSubset,
            &[parent.0],
            vec![("name".into(), text(name))],
        )
        .map(Set)
    }

    /// The product of `axes`, each named; with no axes, the unit set `{()}`.
    pub fn product(&mut self, axes: &[(&str, Set)]) -> Set {
        let children: Vec<u32> = axes.iter().map(|(_, s)| s.0).collect();
        let names = Attr::Tuple(
            axes.iter()
                .map(|(n, _)| Atom::Text((*n).to_owned()))
                .collect(),
        );
        Set(self.intern(Kind::SetProduct, &children, vec![("axes".into(), names)]))
    }

    /// The unit set `{()}`: the index set of every scalar.
    pub fn unit(&mut self) -> Set {
        self.product(&[])
    }

    /// The union of `sets`.
    ///
    /// # Errors
    /// With fewer than two sets.
    pub fn union(&mut self, sets: &[Set]) -> Result<Set, BuildError> {
        self.nary(Kind::SetUnion, sets, "union")
    }

    /// The intersection of `sets`.
    ///
    /// # Errors
    /// With fewer than two sets.
    pub fn intersect(&mut self, sets: &[Set]) -> Result<Set, BuildError> {
        self.nary(Kind::SetIntersect, sets, "intersection")
    }

    fn nary(&mut self, kind: Kind, sets: &[Set], what: &str) -> Result<Set, BuildError> {
        if sets.len() < 2 {
            return mismatch(format!("a set {what} needs at least two operands"));
        }
        let children: Vec<u32> = sets.iter().map(|s| s.0).collect();
        Ok(Set(self.intern(kind, &children, Vec::new())))
    }

    /// A fresh binder symbol ranging over `set`.
    pub fn element(&mut self, set: Set) -> Element {
        let uid = self.graph.fresh_uid();
        Element {
            node: self.graph.free_sym(uid),
            set: set.0,
            uid: Some(uid),
        }
    }

    /// The member `key` of `set`, an obligation checked at bind.
    pub fn member(&mut self, set: Set, key: Attr) -> Element {
        let lit = self.intern(Kind::ElementLit, &[], vec![("key".into(), key)]);
        Element {
            node: self.intern(Kind::ElementRef, &[set.0, lit], Vec::new()),
            set: set.0,
            uid: None,
        }
    }

    /// The members of `set` for which `pred` holds: one node, built once on a fresh symbol.
    ///
    /// # Errors
    /// When `pred` fails, or reads a decision variable.
    pub fn filter(
        &mut self,
        set: Set,
        pred: impl FnOnce(&mut Self, Element) -> Result<Rel, BuildError>,
    ) -> Result<Set, BuildError> {
        let symbol = self.element(set);
        let rel = pred(self, symbol)?;
        if self
            .graph
            .reachable(&[rel.0])
            .iter()
            .any(|&n| self.graph.kind(n) == Kind::VarAccess)
        {
            return mismatch(
                "a filter predicate cannot depend on a decision variable — which elements a set \
                 holds is decided by data, never by the solve",
            );
        }
        let body = self
            .graph
            .abstract_over(rel.0, symbol.uid.expect("a fresh symbol"));
        Ok(Set(self.intern(
            Kind::SetFilter,
            &[set.0, body],
            Vec::new(),
        )))
    }

    /// Element `e` projected onto `axis` of its set's product: a member of that axis's factor.
    ///
    /// # Errors
    /// When `e`'s set is not built on a product, or the product has no axis `axis`.
    pub fn project(&mut self, e: Element, axis: &str) -> Result<Element, BuildError> {
        let Some(product) = self.product_of(e.set) else {
            return mismatch(format!(
                "cannot project axis '{axis}': this element's set is not built on a product"
            ));
        };
        let axes: Vec<String> = match self.graph.attr(product, "axes") {
            Some(Attr::Tuple(names)) => names
                .iter()
                .map(|a| match a {
                    Atom::Text(t) => t.clone(),
                    other => format!("{other:?}"),
                })
                .collect(),
            _ => Vec::new(),
        };
        let Some(k) = axes.iter().position(|a| a == axis) else {
            return mismatch(format!(
                "unknown axis '{axis}'; the product's axes are {axes:?}"
            ));
        };
        let factor = self.graph.children(product)[k];
        let node = self.intern(Kind::Project, &[e.node], vec![("axis".into(), text(axis))]);
        Ok(Element {
            node,
            set: factor,
            uid: None,
        })
    }

    /// The number of members of `set`: `Σ 1` over it, for an applicability predicate.
    pub fn card(&mut self, set: Set) -> Expr {
        let one = self.constant(1.0);
        Expr(self.intern(Kind::Sum, &[set.0, one.0], Vec::new()))
    }

    /// A set whose members a pricing algorithm generates while solving, never data: a root set,
    /// or with `parent` a subset of it.
    ///
    /// # Errors
    /// When `name` is already declared, or `parent` depends on a binder symbol.
    pub fn local_set(&mut self, name: &str, parent: Option<Set>) -> Result<Set, BuildError> {
        let attrs = vec![
            ("name".into(), text(name)),
            ("local".into(), Attr::Bool(true)),
        ];
        match parent {
            None => self.declare(name, Kind::SetDecl, &[], attrs).map(Set),
            Some(p) => {
                self.require_closed(p.0, &format!("the parent of local set '{name}'"))?;
                self.declare(name, Kind::SetSubset, &[p.0], attrs).map(Set)
            }
        }
    }

    // ------------------------------------------------------------------ declarations --------

    /// A parameter over `index`.
    ///
    /// # Errors
    /// When `name` is already declared, or `index` depends on a binder symbol.
    pub fn param(&mut self, name: &str, index: Set, dtype: DType) -> Result<Param, BuildError> {
        self.param_decl(name, index, dtype, None, false)
    }

    /// A parameter over `index` whose missing entries read `default`, an expression of other
    /// parameters and constants.
    ///
    /// # Errors
    /// As [`param`](Self::param), or when `default` reads a variable or a binder symbol.
    pub fn param_with_default(
        &mut self,
        name: &str,
        index: Set,
        dtype: DType,
        default: Expr,
    ) -> Result<Param, BuildError> {
        self.param_decl(name, index, dtype, Some(default), false)
    }

    /// A parameter over `index` the data may leave out altogether.
    ///
    /// # Errors
    /// As [`param`](Self::param).
    pub fn optional_param(
        &mut self,
        name: &str,
        index: Set,
        dtype: DType,
    ) -> Result<Param, BuildError> {
        self.param_decl(name, index, dtype, None, true)
    }

    fn param_decl(
        &mut self,
        name: &str,
        index: Set,
        dtype: DType,
        default: Option<Expr>,
        optional: bool,
    ) -> Result<Param, BuildError> {
        self.require_closed(index.0, &format!("the index set of parameter '{name}'"))?;
        let mut children = vec![index.0];
        if let Some(d) = default {
            self.require_closed(d.0, &format!("the default of parameter '{name}'"))?;
            if self
                .graph
                .reachable(&[d.0])
                .iter()
                .any(|&n| self.graph.kind(n) == Kind::VarAccess)
            {
                return mismatch(format!(
                    "the default of parameter '{name}' depends on a decision variable"
                ));
            }
            children.push(d.0);
        }
        let mut attrs = vec![
            ("name".into(), text(name)),
            ("dtype".into(), text(dtype.name())),
        ];
        if optional {
            attrs.push(("optional".into(), Attr::Bool(true)));
        }
        self.declare(name, Kind::ParamDecl, &children, attrs)
            .map(Param)
    }

    /// A scalar parameter, read where it is used.
    ///
    /// # Errors
    /// When `name` is already declared.
    pub fn scalar_param(&mut self, name: &str, dtype: DType) -> Result<Expr, BuildError> {
        let unit = self.unit();
        let p = self.param(name, unit, dtype)?;
        self.param_at(p, &[])
    }

    /// A decision variable over `index` with constant bounds.
    ///
    /// # Errors
    /// When `name` is already declared, or `index` depends on a binder symbol.
    pub fn var(
        &mut self,
        name: &str,
        index: Set,
        vtype: VarType,
        lb: f64,
        ub: f64,
    ) -> Result<Var, BuildError> {
        self.require_closed(index.0, &format!("the index set of variable '{name}'"))?;
        self.declare(
            name,
            Kind::VarDecl,
            &[index.0],
            vec![
                ("name".into(), text(name)),
                ("vtype".into(), text(vtype.name())),
                ("lb".into(), Attr::Float(lb)),
                ("ub".into(), Attr::Float(ub)),
            ],
        )
        .map(Var)
    }

    /// A scalar decision variable, read where it is used.
    ///
    /// # Errors
    /// As [`var`](Self::var).
    pub fn scalar_var(
        &mut self,
        name: &str,
        vtype: VarType,
        lb: f64,
        ub: f64,
    ) -> Result<Expr, BuildError> {
        let unit = self.unit();
        let v = self.var(name, unit, vtype, lb, ub)?;
        self.var_at(v, &[])
    }

    /// A structure's port over `index`: a variable a parent may couple through, or with `cost`
    /// (`"min"` or `"max"`) an epigraph cost port.
    ///
    /// # Errors
    /// When `name` is already declared.
    pub(crate) fn port(
        &mut self,
        name: &str,
        index: Set,
        vtype: VarType,
        lb: f64,
        ub: f64,
        cost: Option<&str>,
    ) -> Result<Var, BuildError> {
        let mut attrs = vec![
            ("name".into(), text(name)),
            (
                "port_kind".into(),
                text(if cost.is_some() { "cost" } else { "var" }),
            ),
            ("vtype".into(), text(vtype.name())),
            ("lb".into(), Attr::Float(lb)),
            ("ub".into(), Attr::Float(ub)),
        ];
        if let Some(sense) = cost {
            attrs.push(("sense".into(), text(sense)));
        }
        self.declare(name, Kind::Port, &[index.0], attrs).map(Var)
    }

    // ------------------------------------------------------------------ expressions ---------

    /// The constant `value`.
    pub fn constant(&mut self, value: f64) -> Expr {
        Expr(self.intern(Kind::Const, &[], vec![("value".into(), Attr::Float(value))]))
    }

    /// Parameter `p` at `index`: one element over its index set, one per axis of a product, or
    /// none for a scalar.
    ///
    /// # Errors
    /// When an element does not range over its index set or axis.
    pub fn param_at(&mut self, p: Param, index: &[Element]) -> Result<Expr, BuildError> {
        let children = self.index_children(p.0, index)?;
        Ok(Expr(self.intern(Kind::ParamAccess, &children, Vec::new())))
    }

    /// Variable `v` at `index`, as [`param_at`](Self::param_at) reads a parameter.
    ///
    /// # Errors
    /// As [`param_at`](Self::param_at).
    pub fn var_at(&mut self, v: Var, index: &[Element]) -> Result<Expr, BuildError> {
        let children = self.index_children(v.0, index)?;
        Ok(Expr(self.intern(Kind::VarAccess, &children, Vec::new())))
    }

    pub(crate) fn traces_to(&self, set: u32, ancestor: u32) -> bool {
        let mut current = set;
        loop {
            if current == ancestor {
                return true;
            }
            match self.graph.kind(current) {
                Kind::SetSubset | Kind::SetFilter => current = self.graph.children(current)[0],
                _ => return false,
            }
        }
    }

    pub(crate) fn product_of(&self, set: u32) -> Option<u32> {
        let mut current = set;
        loop {
            match self.graph.kind(current) {
                Kind::SetProduct => return Some(current),
                Kind::SetSubset | Kind::SetFilter => current = self.graph.children(current)[0],
                _ => return None,
            }
        }
    }

    fn index_children(&self, decl: u32, index: &[Element]) -> Result<Vec<u32>, BuildError> {
        let name = self.graph.text(decl, "name").unwrap_or_default().to_owned();
        let index_set = self.graph.children(decl)[0];
        if let [one] = index
            && self
                .product_of(index_set)
                .is_none_or(|_| self.traces_to(one.set, index_set))
        {
            if !self.traces_to(one.set, index_set) {
                return mismatch(format!(
                    "index of '{name}' does not range over its index set"
                ));
            }
            return Ok(vec![decl, one.node]);
        }
        let Some(product) = self.product_of(index_set) else {
            return mismatch(format!(
                "'{name}' is indexed by a plain set; pass a single element"
            ));
        };
        let factors = self.graph.children(product);
        if index.len() != factors.len() {
            return mismatch(format!(
                "'{name}' is indexed by a {}-axis product; got {} indices",
                factors.len(),
                index.len()
            ));
        }
        for (component, &factor) in index.iter().zip(factors) {
            if !self.traces_to(component.set, factor) {
                return mismatch(format!("an index of '{name}' does not range over its axis"));
            }
        }
        let mut children = vec![decl];
        children.extend(index.iter().map(|e| e.node));
        Ok(children)
    }

    fn arith(&mut self, op: &str, children: &[u32]) -> Expr {
        Expr(self.intern(Kind::Arith, children, vec![("op".into(), text(op))]))
    }

    /// `a + b`.
    pub fn add_expr(&mut self, a: Expr, b: Expr) -> Expr {
        self.arith("add", &[a.0, b.0])
    }

    /// `a - b`.
    pub fn sub(&mut self, a: Expr, b: Expr) -> Expr {
        self.arith("sub", &[a.0, b.0])
    }

    /// `a * b`.
    pub fn mul(&mut self, a: Expr, b: Expr) -> Expr {
        self.arith("mul", &[a.0, b.0])
    }

    /// `a / b`.
    pub fn div(&mut self, a: Expr, b: Expr) -> Expr {
        self.arith("div", &[a.0, b.0])
    }

    /// `-a`.
    pub fn neg(&mut self, a: Expr) -> Expr {
        self.arith("neg", &[a.0])
    }

    fn rel(&mut self, op: &str, a: u32, b: u32) -> Rel {
        Rel(self.intern(Kind::Rel, &[a, b], vec![("op".into(), text(op))]))
    }

    /// `a <= b`.
    pub fn le(&mut self, a: Expr, b: Expr) -> Rel {
        self.rel("le", a.0, b.0)
    }

    /// `a >= b`.
    pub fn ge(&mut self, a: Expr, b: Expr) -> Rel {
        self.rel("ge", a.0, b.0)
    }

    /// `a == b`.
    pub fn eq(&mut self, a: Expr, b: Expr) -> Rel {
        self.rel("eq", a.0, b.0)
    }

    /// `a < b`: a filter's or an applicability predicate, never a row.
    pub fn lt(&mut self, a: Expr, b: Expr) -> Rel {
        self.rel("lt", a.0, b.0)
    }

    /// `a > b`: a filter's or an applicability predicate, never a row.
    pub fn gt(&mut self, a: Expr, b: Expr) -> Rel {
        self.rel("gt", a.0, b.0)
    }

    /// `a != b`: a filter's or an applicability predicate, never a row.
    pub fn ne(&mut self, a: Expr, b: Expr) -> Rel {
        self.rel("ne", a.0, b.0)
    }

    /// `condition = 1 ⇒ rel`, for a binary `condition`: an indicator, which a formulation states
    /// and the consumer enforces.
    ///
    /// # Errors
    /// When `rel` is not a relation.
    pub fn implies(&mut self, condition: Expr, rel: Rel) -> Result<Rel, BuildError> {
        if self.graph.kind(rel.0) != Kind::Rel {
            return mismatch("implies() takes a relation: a <= b, a >= b or a == b");
        }
        Ok(Rel(self.intern(
            Kind::Indicator,
            &[condition.0, rel.0],
            Vec::new(),
        )))
    }

    /// `a == b` over elements: a filter's predicate.
    pub fn same(&mut self, a: Element, b: Element) -> Rel {
        self.rel("eq", a.node, b.node)
    }

    /// `a != b` over elements: a filter's predicate.
    pub fn differ(&mut self, a: Element, b: Element) -> Rel {
        self.rel("ne", a.node, b.node)
    }

    /// `Σ body` over `set`: one node, the body built once on a fresh symbol.
    ///
    /// # Errors
    /// When `body` fails.
    pub fn sum(
        &mut self,
        set: Set,
        body: impl FnOnce(&mut Self, Element) -> Result<Expr, BuildError>,
    ) -> Result<Expr, BuildError> {
        let symbol = self.element(set);
        let built = body(self, symbol)?;
        self.sum_of(symbol, built, None)
    }

    /// `Σ body` over binder `symbol`, ranging over `over` (a restriction of its set), or over its
    /// own set.
    ///
    /// # Errors
    /// When `symbol` is not a fresh binder, or `over` is not a restriction of its set.
    pub fn sum_of(
        &mut self,
        symbol: Element,
        body: Expr,
        over: Option<Set>,
    ) -> Result<Expr, BuildError> {
        let (domain, uid) = self.binder(symbol, over, "a sum")?;
        let closed = self.graph.abstract_over(body.0, uid);
        Ok(Expr(self.intern(Kind::Sum, &[domain, closed], Vec::new())))
    }

    fn binder(
        &self,
        symbol: Element,
        over: Option<Set>,
        role: &str,
    ) -> Result<(u32, i64), BuildError> {
        let Some(uid) = symbol.uid else {
            return mismatch(format!(
                "the binder of {role} must be a symbol from `element`"
            ));
        };
        match over {
            None => Ok((symbol.set, uid)),
            Some(s) if self.traces_to(s.0, symbol.set) => Ok((s.0, uid)),
            Some(_) => mismatch(format!(
                "the binder of {role} does not range over the given set"
            )),
        }
    }

    // ------------------------------------------------------------------ statements ----------

    fn require_row(&self, rel: Rel) -> Result<(), BuildError> {
        if self.graph.kind(rel.0) == Kind::Indicator {
            return self.require_row(Rel(self.graph.children(rel.0)[1]));
        }
        if self.graph.kind(rel.0) != Kind::Rel {
            return mismatch("a row's body is a relation: a <= b, a >= b or a == b");
        }
        let op = self.graph.text(rel.0, "op").unwrap_or_default();
        if !matches!(op, "le" | "ge" | "eq") {
            return mismatch(format!(
                "a constraint cannot state the strict relation '{op}': a strict inequality has \
                 no closed feasible region; use <=, >= or =="
            ));
        }
        if self.graph.children(rel.0).iter().any(|&c| {
            matches!(
                self.graph.kind(c),
                Kind::IndexSym | Kind::ElementRef | Kind::Project
            )
        }) {
            return mismatch(
                "a constraint relates scalar expressions; an element comparison belongs in a \
                 filter predicate",
            );
        }
        Ok(())
    }

    /// A family of rows: `body` holds for every member of `set`.
    ///
    /// # Errors
    /// When `body` fails, or is not a non-strict relation of scalars.
    pub fn forall(
        &mut self,
        set: Set,
        name: Option<&str>,
        body: impl FnOnce(&mut Self, Element) -> Result<Rel, BuildError>,
    ) -> Result<Statement, BuildError> {
        let symbol = self.element(set);
        let rel = body(self, symbol)?;
        self.family(symbol, rel, name)
    }

    /// A family of rows over binder `symbol`: `rel` holds for every member of its set.
    ///
    /// # Errors
    /// When `symbol` is not a fresh binder, or `rel` is not a non-strict relation of scalars.
    pub fn family(
        &mut self,
        symbol: Element,
        rel: Rel,
        name: Option<&str>,
    ) -> Result<Statement, BuildError> {
        self.require_row(rel)?;
        let (domain, uid) = self.binder(symbol, None, "a constraint family")?;
        let closed = self.graph.abstract_over(rel.0, uid);
        let attrs = name.map_or_else(Vec::new, |n| vec![("name".into(), text(n))]);
        Ok(Statement(self.intern(
            Kind::ConstraintFam,
            &[domain, closed],
            attrs,
        )))
    }

    /// A row stating `rel`, not yet added anywhere: a formulation's statement.
    ///
    /// # Errors
    /// When `rel` is strict, relates elements, or leaves a binder symbol open.
    pub fn row(&mut self, rel: Rel, name: Option<&str>) -> Result<Statement, BuildError> {
        self.require_row(rel)?;
        let attrs = name.map_or_else(Vec::new, |n| vec![("name".into(), text(n))]);
        let node = self.intern(Kind::Constraint, &[rel.0], attrs);
        self.graph.check_hygiene(&[node])?;
        Ok(Statement(node))
    }

    /// A row stating `rel`, added to the model.
    ///
    /// # Errors
    /// When `rel` is strict, relates elements, or leaves a binder symbol open.
    pub fn add(&mut self, rel: Rel, name: Option<&str>) -> Result<Statement, BuildError> {
        self.require_row(rel)?;
        let attrs = name.map_or_else(Vec::new, |n| vec![("name".into(), text(n))]);
        let node = self.intern(Kind::Constraint, &[rel.0], attrs);
        self.graph.check_hygiene(&[node])?;
        self.constraints.push(node);
        Ok(Statement(node))
    }

    /// A family built by [`forall`](Self::forall), added to the model.
    ///
    /// # Errors
    /// When it leaves a binder symbol open.
    pub fn add_family(&mut self, family: Statement) -> Result<Statement, BuildError> {
        self.graph.check_hygiene(&[family.0])?;
        self.constraints.push(family.0);
        Ok(family)
    }

    /// The objective: minimize `expr`, replacing every objective stated before.
    ///
    /// # Errors
    /// When `expr` leaves a binder symbol open, or pushes a cost port the wrong way.
    pub fn minimize(&mut self, expr: Expr) -> Result<Statement, BuildError> {
        self.objectives.clear();
        self.objective(expr, "min", None)
    }

    /// The objective: maximize `expr`, replacing every objective stated before.
    ///
    /// # Errors
    /// As [`minimize`](Self::minimize).
    pub fn maximize(&mut self, expr: Expr) -> Result<Statement, BuildError> {
        self.objectives.clear();
        self.objective(expr, "max", None)
    }

    /// Add `weight · expr` to the objective level `priority`, minimized. Levels are optimized
    /// lexicographically, highest priority first, each with the levels above it held at their
    /// optima; the objectives of one level are summed with their weights.
    ///
    /// # Errors
    /// As [`minimize`](Self::minimize).
    pub fn minimize_at(
        &mut self,
        expr: Expr,
        priority: i64,
        weight: f64,
    ) -> Result<Statement, BuildError> {
        self.objective(expr, "min", Some((priority, weight)))
    }

    /// As [`minimize_at`](Self::minimize_at), maximized.
    ///
    /// # Errors
    /// As [`minimize`](Self::minimize).
    pub fn maximize_at(
        &mut self,
        expr: Expr,
        priority: i64,
        weight: f64,
    ) -> Result<Statement, BuildError> {
        self.objective(expr, "max", Some((priority, weight)))
    }

    fn objective(
        &mut self,
        expr: Expr,
        sense: &str,
        rank: Option<(i64, f64)>,
    ) -> Result<Statement, BuildError> {
        let mut attrs = vec![("sense".into(), text(sense))];
        if let Some((priority, weight)) = rank {
            attrs.push(("priority".into(), Attr::Int(priority)));
            attrs.push(("weight".into(), Attr::Float(weight)));
        }
        let node = self.intern(Kind::Objective, &[expr.0], attrs);
        self.graph.check_hygiene(&[node])?;
        let weight = rank.map_or(1.0, |(_, w)| w);
        self.check_port_signs(expr.0, (sense == "min") == (weight >= 0.0))?;
        self.objectives.push(node);
        Ok(Statement(node))
    }

    /// Refuse an objective whose constant coefficient pushes a cost port the way it does not
    /// bound: a `min` port down, a `max` port up.
    fn check_port_signs(&self, root: u32, minimizing: bool) -> Result<(), BuildError> {
        let mut found: HashMap<u32, HashSet<i8>> = HashMap::new();
        let mut stack = vec![(root, 1i8)];
        let g = &self.graph;
        let constant_sign = |id: u32| -> Option<i8> {
            match (g.kind(id), g.attr(id, "value")) {
                (Kind::Const, Some(Attr::Float(v))) => Some(if *v > 0.0 {
                    1
                } else if *v < 0.0 {
                    -1
                } else {
                    0
                }),
                _ => None,
            }
        };
        while let Some((id, sign)) = stack.pop() {
            let children = g.children(id);
            match g.kind(id) {
                Kind::VarAccess => {
                    let decl = children[0];
                    if g.kind(decl) == Kind::Port && g.text(decl, "port_kind") == Some("cost") {
                        found.entry(decl).or_default().insert(sign);
                    }
                }
                Kind::Sum => stack.push((children[1], sign)),
                Kind::Arith => match g.text(id, "op").unwrap_or_default() {
                    "add" => stack.extend(children.iter().map(|&c| (c, sign))),
                    "sub" => {
                        stack.push((children[0], sign));
                        stack.push((children[1], -sign));
                    }
                    "neg" => stack.push((children[0], -sign)),
                    op @ ("mul" | "div") => {
                        let (left, right) = (children[0], children[1]);
                        if let Some(s) = constant_sign(right) {
                            stack.push((left, sign * s));
                        }
                        if op == "mul"
                            && let Some(s) = constant_sign(left)
                        {
                            stack.push((right, sign * s));
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        for (port, signs) in found {
            let port_min = g.text(port, "sense") != Some("max");
            let need = if port_min == minimizing { 1 } else { -1 };
            if signs.contains(&-need) {
                let name = g.text(port, "name").unwrap_or_default();
                let (sense, direction, side) = if port_min {
                    ("min", "up", "above")
                } else {
                    ("max", "down", "below")
                };
                return Err(BuildError::CostPortSign(format!(
                    "the objective pushes cost port '{name}' {direction}: a '{sense}' port only \
                     bounds its cost from {side}, so this objective would not make it tight — \
                     flip the coefficient's sign or the port's sense"
                )));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ structures ----------

    /// Attach `template` as instance `name`, given nothing: each input becomes the instance's
    /// own data leaf, named `<name>.<input>`, and each port the instance's own variable.
    ///
    /// # Errors
    /// When an instance of that name is attached already, or the instance declares a name the
    /// model already does.
    pub fn attach(&mut self, template: &Template, name: &str) -> Result<Instance, BuildError> {
        let (instance, rows) = self.attach_with(template, name, &[])?;
        for row in rows {
            self.constraints.push(row.0);
        }
        Ok(instance)
    }

    /// Attach `template` as instance `name`, given `args`: what is given is substituted — an
    /// input reads the set, parameter or number given, a port the variable (or, scalar, the
    /// expression) given — and what is omitted is exposed, as for [`attach`](Self::attach).
    /// The `StructAttach` is added to the model; the returned rows are a given port's declared
    /// bounds where its argument can reach past them, for the caller to add where the
    /// attachment lives.
    ///
    /// # Errors
    /// When an argument is not of its input's or port's kind or shape, an instance of that name
    /// is attached already, or the instance declares a name the model already does.
    pub fn attach_with(
        &mut self,
        template: &Template,
        name: &str,
        args: &[(&str, Arg)],
    ) -> Result<(Instance, Vec<Statement>), BuildError> {
        let (instance, rows) = self.attach_node(template, name, args)?;
        self.constraints.push(instance.statement.0);
        Ok((instance, rows))
    }

    /// [`attach_with`](Self::attach_with), leaving the `StructAttach` for the caller to place: a
    /// formulation holds a nested instance as one of its statements.
    pub(crate) fn attach_node(
        &mut self,
        template: &Template,
        name: &str,
        args: &[(&str, Arg)],
    ) -> Result<(Instance, Vec<Statement>), BuildError> {
        if !self.instances.insert(name.to_owned()) {
            return Err(BuildError::NameCollision(format!(
                "an instance named '{name}' is already attached; a selection names instances, \
                 so each needs its own name"
            )));
        }
        let binding = self.bind_arguments(template, name, args)?;
        let parts = template.graph.children(template.decl).to_vec();
        let copied = self.graph.splice(
            &template.graph,
            &parts,
            name,
            &binding.replace,
            &binding.inline,
            &binding.substitute,
        )?;
        let given = |port: &str| binding.arguments.iter().any(|(n, _)| n == port);
        let mut children: Vec<u32> = template
            .ports
            .iter()
            .filter(|(n, _)| !given(n))
            .map(|(_, p)| copied[p])
            .collect();
        children.extend(template.formulations.iter().map(|f| copied[f]));
        children.extend(template.references.iter().map(|r| copied[r]));
        children.extend(binding.arguments.iter().map(|&(_, node)| node));
        children.extend(
            template
                .inputs
                .iter()
                .map(|(_, leaf)| binding.inline.get(leaf).copied().unwrap_or(copied[leaf])),
        );
        let attrs = vec![
            ("name".into(), text(name)),
            ("struct".into(), text(&template.name)),
            (
                "ports".into(),
                Attr::Tuple(
                    binding
                        .arguments
                        .iter()
                        .map(|(n, _)| Atom::Text(n.clone()))
                        .collect(),
                ),
            ),
            (
                "inputs".into(),
                Attr::Tuple(
                    template
                        .inputs
                        .iter()
                        .map(|(n, _)| Atom::Text(n.clone()))
                        .collect(),
                ),
            ),
        ];
        let node = self.graph.intern(Kind::StructAttach, &children, attrs)?;
        for decl in self.graph.reachable(&[node]) {
            if DECLARATIONS.contains(&self.graph.kind(decl)) {
                let declared = self.graph.text(decl, "name").unwrap_or_default().to_owned();
                let owner = *self.declared.entry(declared.clone()).or_insert(decl);
                if owner != decl {
                    return Err(BuildError::NameCollision(format!(
                        "attaching '{name}' declares '{declared}', which the model already \
                         declares"
                    )));
                }
            }
        }
        let rows = self.port_bounds(name, &binding.bounds)?;
        let instance = Instance {
            statement: Statement(node),
            inputs: template
                .inputs
                .iter()
                .map(|(n, leaf)| {
                    (
                        n.clone(),
                        binding.inline.get(leaf).copied().unwrap_or(copied[leaf]),
                    )
                })
                .collect(),
            ports: template
                .ports
                .iter()
                .map(|(n, port)| {
                    let at = binding
                        .arguments
                        .iter()
                        .find(|(g, _)| g == n)
                        .map_or(copied[port], |&(_, node)| node);
                    (n.clone(), at)
                })
                .collect(),
        };
        Ok((instance, rows))
    }

    /// Check `args` against the template's declared inputs and ports, and map each given one to
    /// what stands in for it.
    fn bind_arguments(
        &mut self,
        template: &Template,
        instance: &str,
        args: &[(&str, Arg)],
    ) -> Result<Binding, BuildError> {
        let source = &template.graph;
        let structure = &template.name;
        for (n, _) in args {
            if !template.inputs.iter().any(|(i, _)| i == n)
                && !template.ports.iter().any(|(p, _)| p == n)
            {
                return mismatch(format!("{structure} has no input or port {n}"));
            }
        }
        let arg = |n: &str| args.iter().find(|(a, _)| *a == n).map(|(_, v)| *v);
        let mut binding = Binding::default();
        for (name, leaf) in &template.inputs {
            let Some(given) = arg(name) else {
                continue;
            };
            let leaf = *leaf;
            match (source.kind(leaf), given) {
                (Kind::SetDecl | Kind::SetSubset, Arg::Set(set)) => {
                    self.require_argument_closed(set.0, structure, name)?;
                    if source.kind(leaf) == Kind::SetSubset {
                        let parent = source.children(leaf)[0];
                        let spliced = self.graph.splice(
                            source,
                            &[parent],
                            instance,
                            &binding.replace,
                            &binding.inline,
                            &HashMap::new(),
                        )?[&parent];
                        if !self.traces_to(set.0, spliced) {
                            return mismatch(format!(
                                "{structure}.{name} must be a subset of its declared parent \
                                 (given the other set arguments)"
                            ));
                        }
                    }
                    binding.replace.insert(leaf, set.0);
                }
                (Kind::ParamDecl, given) if template.is_scalar_input(leaf) => {
                    let expr = match given {
                        Arg::Number(v) => self.constant(v).0,
                        Arg::Expr(e) => {
                            self.require_argument_closed(e.0, structure, name)?;
                            if self
                                .graph
                                .reachable(&[e.0])
                                .iter()
                                .any(|&n| self.graph.kind(n) == Kind::VarAccess)
                            {
                                return mismatch(format!(
                                    "{structure}.{name} is data; it cannot read a decision \
                                     variable"
                                ));
                            }
                            e.0
                        }
                        _ => {
                            return mismatch(format!(
                                "{structure}.{name} takes a number or an expression"
                            ));
                        }
                    };
                    binding.inline.insert(leaf, expr);
                }
                (Kind::ParamDecl, Arg::Param(p)) => {
                    let index = source.children(leaf)[0];
                    let spliced = self.graph.splice(
                        source,
                        &[index],
                        instance,
                        &binding.replace,
                        &binding.inline,
                        &HashMap::new(),
                    )?[&index];
                    if !self.traces_to(spliced, self.graph.children(p.0)[0]) {
                        return mismatch(format!(
                            "{structure}.{name}'s index set must cover the structure's (given \
                             the set arguments)"
                        ));
                    }
                    if source.text(leaf, "dtype") == Some("int")
                        && self.graph.text(p.0, "dtype") != Some("int")
                    {
                        return mismatch(format!("{structure}.{name} takes an int parameter"));
                    }
                    binding.replace.insert(leaf, p.0);
                }
                (Kind::ParamDecl, _) => {
                    return mismatch(format!(
                        "{structure}.{name} takes a parameter of this model"
                    ));
                }
                _ => return mismatch(format!("{structure}.{name} takes a set of this model")),
            }
        }
        for (name, port) in &template.ports {
            if let Some(given) = arg(name) {
                self.bind_port(template, instance, name, *port, given, &mut binding)?;
            }
        }
        Ok(binding)
    }

    fn require_argument_closed(
        &self,
        node: u32,
        structure: &str,
        name: &str,
    ) -> Result<(), BuildError> {
        if self.graph.free_symbols(&[node]).is_empty() {
            Ok(())
        } else {
            mismatch(format!(
                "{structure}.{name} cannot depend on a binder symbol"
            ))
        }
    }

    /// Substitute port `name` by `given`: a variable of the model, or (scalar) an expression.
    fn bind_port(
        &mut self,
        template: &Template,
        instance: &str,
        name: &str,
        port: u32,
        given: Arg,
        binding: &mut Binding,
    ) -> Result<(), BuildError> {
        let source = &template.graph;
        let place = format!("{}.{name}", template.name);
        if source.text(port, "port_kind") == Some("cost") {
            return mismatch(format!(
                "{place} is a cost port: it stays the instance's own, read off the handle, \
                 because the objective's sign check reads the port itself"
            ));
        }
        let float = |g: &Graph, id: u32, attr: &str| match g.attr(id, attr) {
            Some(Attr::Float(v)) => *v,
            Some(Attr::Int(v)) => *v as f64,
            _ => f64::NAN,
        };
        let (lb, ub) = (float(source, port, "lb"), float(source, port, "ub"));
        let integer = source.text(port, "vtype") != Some("cont");
        let index = source.children(port)[0];
        let scalar = source.kind(index) == Kind::SetProduct && source.children(index).is_empty();
        let (low, high, bound_index) = match given {
            Arg::Var(var) => {
                let spliced = self.graph.splice(
                    source,
                    &[index],
                    instance,
                    &binding.replace,
                    &binding.inline,
                    &HashMap::new(),
                )?[&index];
                if self.graph.children(var.0)[0] != spliced {
                    return mismatch(format!(
                        "{place} is indexed over its own set: give a variable indexed over \
                         exactly that set (given the set arguments)"
                    ));
                }
                if integer && self.graph.text(var.0, "vtype") == Some("cont") {
                    return mismatch(format!("{place} is integer; it takes an integer variable"));
                }
                binding.replace.insert(port, var.0);
                binding.arguments.push((name.to_owned(), var.0));
                (
                    float(&self.graph, var.0, "lb"),
                    float(&self.graph, var.0, "ub"),
                    Some(Set(spliced)),
                )
            }
            Arg::Expr(e) => {
                if !scalar {
                    return mismatch(format!(
                        "{place} is indexed: it takes a variable of this model"
                    ));
                }
                if !self.graph.free_symbols(&[e.0]).is_empty() {
                    return mismatch(format!("{place} cannot depend on a binder symbol"));
                }
                if integer && !self.integer_variable(e.0) {
                    return mismatch(format!("{place} is integer; it takes an integer variable"));
                }
                binding.substitute.insert(port, e.0);
                binding.arguments.push((name.to_owned(), e.0));
                let (low, high) = implied_range(&self.graph, e.0);
                (low, high, None)
            }
            _ => {
                return mismatch(format!(
                    "{place} is a port: give it a variable of this model, or an expression if \
                     it is scalar, or leave it out to read it off the handle"
                ));
            }
        };
        let need_lb = (lb > low).then_some(lb);
        let need_ub = (ub < high).then_some(ub);
        if need_lb.is_some() || need_ub.is_some() {
            binding.bounds.push(PortBound {
                port: name.to_owned(),
                argument: given,
                index: bound_index,
                lb: need_lb,
                ub: need_ub,
            });
        }
        Ok(())
    }

    fn integer_variable(&self, node: u32) -> bool {
        self.graph.kind(node) == Kind::VarAccess
            && matches!(
                self.graph.text(self.graph.children(node)[0], "vtype"),
                Some("int" | "bin")
            )
    }

    /// A given port's declared bounds, as rows, where its argument can reach past them.
    fn port_bounds(
        &mut self,
        instance: &str,
        bounds: &[PortBound],
    ) -> Result<Vec<Statement>, BuildError> {
        let mut rows = Vec::new();
        for bound in bounds {
            let label = format!("{instance}.{}", bound.port);
            for (side, value) in [("lb", bound.lb), ("ub", bound.ub)] {
                let Some(value) = value else {
                    continue;
                };
                let row_name = format!("{label}.{side}");
                match bound.argument {
                    Arg::Var(var) => {
                        let index = bound.index.expect("a variable port has an index");
                        let e = self.element(index);
                        let at = self.var_at(var, &[e])?;
                        let v = self.constant(value);
                        let rel = if side == "lb" {
                            self.ge(at, v)
                        } else {
                            self.le(at, v)
                        };
                        rows.push(self.family(e, rel, Some(&row_name))?);
                    }
                    Arg::Expr(expr) => {
                        let v = self.constant(value);
                        let rel = if side == "lb" {
                            self.ge(expr, v)
                        } else {
                            self.le(expr, v)
                        };
                        rows.push(self.row(rel, Some(&row_name))?);
                    }
                    _ => unreachable!("only a port given a variable or an expression is bound"),
                }
            }
        }
        Ok(rows)
    }

    // ------------------------------------------------------------------ the model -----------

    /// The statement roots: rows, families and instances as added, then the objectives.
    #[must_use]
    pub fn roots(&self) -> Vec<u32> {
        let mut roots = self.constraints.clone();
        roots.extend(&self.objectives);
        roots
    }

    /// The model's fingerprint.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        self.graph.fingerprint(&self.roots())
    }

    /// The model file, its header naming `producer`.
    #[must_use]
    pub fn to_bytes(&self, producer: &str) -> Vec<u8> {
        self.graph.encode_model(&self.roots(), producer)
    }

    /// The model, decoded as a reader decodes its file.
    ///
    /// # Errors
    /// When a binder symbol is still open.
    pub fn model(&self) -> Result<Model, BuildError> {
        Ok(self.graph.to_model(
            &self.roots(),
            concat!("einheit-form ", env!("CARGO_PKG_VERSION")),
        )?)
    }
}
