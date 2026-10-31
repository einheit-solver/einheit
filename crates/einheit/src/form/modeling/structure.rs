//! A structure written in Rust as a Python class writes one: its inputs and ports, its
//! formulations, and the algorithms it names, interned into a template — the structure's own
//! file — that a model attaches.
//!
//! Every operation builds the node the Python surface builds for the same declaration, so a
//! structure written either way has the same file and the same fingerprint. A formulation is
//! written through a [`Formulation`], which names what it creates `<formulation>.<name>` and
//! collects its statements in order, as Python's `Formulation` does.
//!
//! ```
//! use einheit::form::builder::{DType, VarType};
//! use einheit::form::structure::{Mark, Role, Sense, Structure};
//!
//! # fn main() -> Result<(), einheit::form::BuildError> {
//! let mut s = Structure::new("Knapsack");
//! let items = s.set_input("items")?;
//! let value = s.param_input("value", items, DType::Real, None, false)?;
//! let weight = s.param_input("weight", items, DType::Int, None, false)?;
//! let capacity = s.scalar_input("capacity", DType::Int, None, false)?;
//! let pick = s.var_port("pick", items, VarType::Bin, 0.0, 1.0)?;
//! let total = s.cost_port("total", Sense::Max)?;
//! s.formulation("mip", Mark::default_formulation(), |f| {
//!     let load = f.sum(items, |m, i| {
//!         let (w, x) = (m.param_at(weight, &[i])?, m.var_at(pick, &[i])?);
//!         Ok(m.mul(w, x))
//!     })?;
//!     let fits = f.le(load, capacity);
//!     f.add(fits, Some("capacity"))?;
//!     let worth = f.sum(items, |m, i| {
//!         let (v, x) = (m.param_at(value, &[i])?, m.var_at(pick, &[i])?);
//!         Ok(m.mul(v, x))
//!     })?;
//!     f.charge(total, worth, None)
//! })?;
//! s.reference("dp", "einheit.knapsack_dp", Role::Oracle, None, |m| {
//!     let limit = m.constant(100_000.0);
//!     Ok(vec![m.le(capacity, limit)])
//! })?;
//! let template = s.finish()?;
//! # let _ = template;
//! # Ok(())
//! # }
//! ```

use std::ops::{Deref, DerefMut};

use crate::form::modeling::builder::{
    Arg, BuildError, Builder, DType, Element, Expr, Instance, Param, Rel, Set, Template, Var,
    VarType,
};
use crate::form::modeling::ir::{Attr, Kind};

fn schema<T>(message: impl Into<String>) -> Result<T, BuildError> {
    Err(BuildError::TypeMismatch(message.into()))
}

fn text(s: &str) -> Attr {
    Attr::Text(s.to_owned())
}

/// Which way a cost port bounds its cost: from above (`Min`, `port ≥ cost`) or below (`Max`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sense {
    /// `port ≥ cost`: tight where the objective minimizes the port.
    Min,
    /// `port ≤ value`: tight where the objective maximizes the port.
    Max,
}

impl Sense {
    fn name(self) -> &'static str {
        match self {
            Sense::Min => "min",
            Sense::Max => "max",
        }
    }
}

/// What an algorithm a structure names does with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Solves the structure given its port bounds.
    Oracle,
    /// Separates valid inequalities over its ports.
    Cuts,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::Oracle => "oracle",
            Role::Cuts => "cuts",
        }
    }
}

/// How a formulation is marked: the default, a relaxation, or neither.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mark {
    /// The guaranteed fallback, picked whenever no preference holds.
    pub default: bool,
    /// A bound rather than an encoding: its projection contains the structure's.
    pub relaxes: bool,
}

impl Mark {
    /// The default formulation.
    #[must_use]
    pub fn default_formulation() -> Mark {
        Mark {
            default: true,
            relaxes: false,
        }
    }

    /// A formulation that is neither the default nor a relaxation.
    #[must_use]
    pub fn plain() -> Mark {
        Mark::default()
    }

    /// A declared relaxation.
    #[must_use]
    pub fn relaxation() -> Mark {
        Mark {
            default: false,
            relaxes: true,
        }
    }
}

/// A formulation as traced: its node, and what the structure's checks read.
#[derive(Debug, Clone)]
struct Traced {
    name: String,
    mark: Mark,
    statements: Vec<u32>,
    predicates: Vec<u32>,
    lazies: Vec<u32>,
    local_sets: usize,
    pricers: usize,
}

/// A structure under construction.
#[derive(Debug)]
pub struct Structure {
    b: Builder,
    name: String,
    inputs: Vec<u32>,
    ports: Vec<u32>,
    formulations: Vec<Traced>,
    references: Vec<(String, u32)>,
}

impl Structure {
    /// An empty structure named `name`.
    #[must_use]
    pub fn new(name: &str) -> Self {
        Structure {
            b: Builder::new(),
            name: name.to_owned(),
            inputs: Vec::new(),
            ports: Vec::new(),
            formulations: Vec::new(),
            references: Vec::new(),
        }
    }

    /// The builder the structure's expressions are written with: for `when=` predicates.
    pub fn builder(&mut self) -> &mut Builder {
        &mut self.b
    }

    /// A set input.
    ///
    /// # Errors
    /// When `name` is declared already.
    pub fn set_input(&mut self, name: &str) -> Result<Set, BuildError> {
        let set = self.b.set(name)?;
        self.inputs.push(set.0);
        Ok(set)
    }

    /// A subset input of the set input `parent`.
    ///
    /// # Errors
    /// When `name` is declared already.
    pub fn subset_input(&mut self, name: &str, parent: Set) -> Result<Set, BuildError> {
        let set = self.b.subset(parent, name)?;
        self.inputs.push(set.0);
        Ok(set)
    }

    /// A subset input of the product of set inputs `axes`, each named.
    ///
    /// # Errors
    /// When `name` is declared already.
    pub fn product_subset_input(
        &mut self,
        name: &str,
        axes: &[(&str, Set)],
    ) -> Result<Set, BuildError> {
        let product = self.b.product(axes);
        self.subset_input(name, product)
    }

    /// A parameter input over the set input `index`: with a `default` for missing entries, or
    /// `optional` (absent altogether), or neither.
    ///
    /// # Errors
    /// When `name` is declared already, or both a default and `optional` are given.
    pub fn param_input(
        &mut self,
        name: &str,
        index: Set,
        dtype: DType,
        default: Option<f64>,
        optional: bool,
    ) -> Result<Param, BuildError> {
        let p = self.param_decl(name, index, dtype, default, optional)?;
        self.inputs.push(p.0);
        Ok(p)
    }

    /// A scalar input, read where it is used.
    ///
    /// # Errors
    /// As [`param_input`](Self::param_input).
    pub fn scalar_input(
        &mut self,
        name: &str,
        dtype: DType,
        default: Option<f64>,
        optional: bool,
    ) -> Result<Expr, BuildError> {
        let unit = self.b.unit();
        let p = self.param_decl(name, unit, dtype, default, optional)?;
        self.inputs.push(p.0);
        self.b.param_at(p, &[])
    }

    fn param_decl(
        &mut self,
        name: &str,
        index: Set,
        dtype: DType,
        default: Option<f64>,
        optional: bool,
    ) -> Result<Param, BuildError> {
        match (default, optional) {
            (Some(_), true) => schema(format!(
                "parameter '{name}' is optional or has a default, not both: an optional one is \
                 either given whole or absent"
            )),
            (Some(d), false) => {
                let d = self.b.constant(d);
                self.b.param_with_default(name, index, dtype, d)
            }
            (None, true) => self.b.optional_param(name, index, dtype),
            (None, false) => self.b.param(name, index, dtype),
        }
    }

    /// A port variable over the set input `index`.
    ///
    /// # Errors
    /// When `name` is declared already.
    pub fn var_port(
        &mut self,
        name: &str,
        index: Set,
        vtype: VarType,
        lb: f64,
        ub: f64,
    ) -> Result<Var, BuildError> {
        let v = self.b.port(name, index, vtype, lb, ub, None)?;
        self.ports.push(v.0);
        Ok(v)
    }

    /// A scalar port variable, read where it is used.
    ///
    /// # Errors
    /// When `name` is declared already.
    pub fn scalar_port(
        &mut self,
        name: &str,
        vtype: VarType,
        lb: f64,
        ub: f64,
    ) -> Result<Expr, BuildError> {
        let unit = self.b.unit();
        let v = self.b.port(name, unit, vtype, lb, ub, None)?;
        self.ports.push(v.0);
        self.b.var_at(v, &[])
    }

    /// A scalar epigraph cost port, read where it is used.
    ///
    /// # Errors
    /// When `name` is declared already.
    pub fn cost_port(&mut self, name: &str, sense: Sense) -> Result<Expr, BuildError> {
        let unit = self.b.unit();
        let v = self.b.port(
            name,
            unit,
            VarType::Cont,
            f64::NEG_INFINITY,
            f64::INFINITY,
            Some(sense.name()),
        )?;
        self.ports.push(v.0);
        self.b.var_at(v, &[])
    }

    /// An epigraph cost port per member of the set input `index`.
    ///
    /// # Errors
    /// When `name` is declared already.
    pub fn indexed_cost_port(
        &mut self,
        name: &str,
        index: Set,
        sense: Sense,
    ) -> Result<Var, BuildError> {
        let v = self.b.port(
            name,
            index,
            VarType::Cont,
            f64::NEG_INFINITY,
            f64::INFINITY,
            Some(sense.name()),
        )?;
        self.ports.push(v.0);
        Ok(v)
    }

    /// A formulation named `name`, written by `body`.
    ///
    /// # Errors
    /// When `body` fails, or the formulation states nothing.
    pub fn formulation(
        &mut self,
        name: &str,
        mark: Mark,
        body: impl FnOnce(&mut Formulation<'_>) -> Result<(), BuildError>,
    ) -> Result<(), BuildError> {
        self.formulation_when(name, mark, |_| Ok(Vec::new()), body)
    }

    /// A formulation preferred where every predicate `when` builds holds on the bound data.
    ///
    /// # Errors
    /// As [`formulation`](Self::formulation), or when a predicate reads a decision variable or
    /// a binder symbol.
    pub fn formulation_when(
        &mut self,
        name: &str,
        mark: Mark,
        when: impl FnOnce(&mut Builder) -> Result<Vec<Rel>, BuildError>,
        body: impl FnOnce(&mut Formulation<'_>) -> Result<(), BuildError>,
    ) -> Result<(), BuildError> {
        let mut f = Formulation {
            b: &mut self.b,
            name: name.to_owned(),
            statements: Vec::new(),
            lazies: Vec::new(),
            pricers: Vec::new(),
            local_sets: 0,
        };
        body(&mut f)?;
        let Formulation {
            statements,
            lazies,
            pricers,
            local_sets,
            ..
        } = f;
        if statements.is_empty() {
            return schema(format!("{}.{name} states nothing", self.name));
        }
        let owner = format!("{}.{name}", self.name);
        let predicates = self.predicates(&owner, when)?;
        let pricing = pricers.len();
        let mut refs = Vec::new();
        for (id, role, version) in lazies.iter().chain(pricers.iter()) {
            refs.push(self.reference_node(id, role, version.as_deref(), &[]));
        }
        self.formulations.push(Traced {
            name: name.to_owned(),
            mark,
            statements,
            predicates,
            lazies: refs,
            local_sets,
            pricers: pricing,
        });
        Ok(())
    }

    fn predicates(
        &mut self,
        owner: &str,
        when: impl FnOnce(&mut Builder) -> Result<Vec<Rel>, BuildError>,
    ) -> Result<Vec<u32>, BuildError> {
        let rels = when(&mut self.b)?;
        let g = self.b.graph();
        for rel in &rels {
            if g.kind(rel.0) != Kind::Rel {
                return schema(format!(
                    "{owner}'s when= must give relations over the inputs"
                ));
            }
            if !g.free_symbols(&[rel.0]).is_empty() {
                return schema(format!("{owner}'s when= cannot depend on a binder symbol"));
            }
            if g.reachable(&[rel.0])
                .iter()
                .any(|&n| g.kind(n) == Kind::VarAccess)
            {
                return schema(format!(
                    "{owner}'s when= reads a decision variable; applicability is decided by data"
                ));
            }
        }
        Ok(rels.into_iter().map(|r| r.0).collect())
    }

    fn reference_node(
        &mut self,
        id: &str,
        role: &str,
        version: Option<&str>,
        predicates: &[u32],
    ) -> u32 {
        let mut attrs = vec![("id".into(), text(id)), ("role".into(), text(role))];
        if let Some(v) = version {
            attrs.push(("version".into(), text(v)));
        }
        self.b.intern(Kind::AlgorithmRef, predicates, attrs)
    }

    /// An algorithm the structure names, as its attribute `attr`: used where every predicate
    /// `when` builds holds and the registry resolves `id` at a version meeting `version`.
    ///
    /// # Errors
    /// When `id` is not namespaced, or a predicate reads a decision variable or a binder symbol.
    pub fn reference(
        &mut self,
        attr: &str,
        id: &str,
        role: Role,
        version: Option<&str>,
        when: impl FnOnce(&mut Builder) -> Result<Vec<Rel>, BuildError>,
    ) -> Result<(), BuildError> {
        check_id(id)?;
        let owner = format!("{} {id}", self.name);
        let predicates = self.predicates(&owner, when)?;
        let node = self.reference_node(id, role.name(), version, &predicates);
        self.references.push((attr.to_owned(), node));
        Ok(())
    }

    /// The structure, checked as a Python class is when it is defined.
    ///
    /// # Errors
    /// When it has no formulation, more than one default, only relaxations, or a formulation
    /// breaks a rule of its kind (the default prefers nothing, needs no lazy cuts and generates
    /// no columns; a relaxation is never preferred; local sets go with a pricer).
    pub fn finish(self) -> Result<Library, BuildError> {
        let name = &self.name;
        if self.formulations.is_empty() {
            return schema(format!(
                "{name} declares no formulation — every structure carries at least one MIP \
                 formulation, the fallback anything else it offers degrades to (R5)"
            ));
        }
        let defaults: Vec<&Traced> = self
            .formulations
            .iter()
            .filter(|f| f.mark.default)
            .collect();
        if defaults.len() > 1 {
            return schema(format!(
                "{name} marks {} formulations as the default",
                defaults.len()
            ));
        }
        let Some(first_exact) = self.formulations.iter().find(|f| !f.mark.relaxes) else {
            return schema(format!(
                "{name} declares only relaxations — a structure needs one exact formulation"
            ));
        };
        let default = defaults
            .first()
            .map_or_else(|| first_exact.name.clone(), |f| f.name.clone());
        let mut b = self.b;
        let mut nodes = Vec::new();
        for f in &self.formulations {
            let is_default = f.name == default;
            if is_default
                && (!f.predicates.is_empty() || f.lazies.len() > f.pricers || f.mark.relaxes)
            {
                return schema(format!(
                    "{name}.{} is the default — picked whenever no when= preference holds — so \
                     it is exact, states no when= and needs no lazy cuts",
                    f.name
                ));
            }
            if f.mark.relaxes && !f.predicates.is_empty() {
                return schema(format!(
                    "{name}.{} is a relaxation, which selection never prefers — it states no \
                     when=",
                    f.name
                ));
            }
            if (f.local_sets > 0) != (f.pricers > 0) {
                return schema(format!(
                    "{name}.{}: a local set is populated only by a pricing algorithm, so a \
                     formulation declares both (f.local_set and f.price) or neither",
                    f.name
                ));
            }
            if is_default && f.pricers > 0 {
                return schema(format!(
                    "{name}.{} is the default, which every consumer can realize — it generates \
                     no columns",
                    f.name
                ));
            }
            let mut attrs = vec![("name".into(), text(&f.name))];
            if is_default {
                attrs.push(("default".into(), Attr::Bool(true)));
            }
            if f.mark.relaxes {
                attrs.push(("relaxes".into(), Attr::Bool(true)));
            }
            let mut children = f.statements.clone();
            children.extend(&f.predicates);
            children.extend(&f.lazies);
            nodes.push(b.intern(Kind::Formulation, &children, attrs));
        }
        let mut children = self.inputs.clone();
        children.extend(&self.ports);
        children.extend(nodes);
        children.extend(self.references.iter().map(|&(_, r)| r));
        let decl = b.intern(
            Kind::StructDecl,
            &children,
            vec![("name".into(), text(name))],
        );
        let graph = b.graph().clone();
        let template = Template::from_decl(graph, decl)
            .map_err(|e| BuildError::TypeMismatch(e.to_string()))?;
        Ok(Library {
            template,
            references: self.references.into_iter().map(|(a, _)| a).collect(),
        })
    }
}

/// A structure as the library defines it: its template, and the attribute name of each algorithm
/// it names, in declaration order, which a Python subclass overrides or adds to.
#[derive(Debug, Clone)]
pub struct Library {
    /// The structure's template.
    pub template: Template,
    /// Each algorithm reference's attribute name, in the declaration's order.
    pub references: Vec<String>,
}

fn check_id(id: &str) -> Result<(), BuildError> {
    match id.split_once('.') {
        Some((namespace, name)) if !namespace.is_empty() && !name.is_empty() => Ok(()),
        _ => Err(BuildError::TypeMismatch(format!(
            "an algorithm id is namespaced, like 'einheit.knapsack_dp'; got '{id}'"
        ))),
    }
}

/// A formulation under construction: a builder scoped to one realization. What it creates is
/// named `<formulation>.<name>`; its statements are kept in the order they are added.
#[derive(Debug)]
pub struct Formulation<'s> {
    b: &'s mut Builder,
    name: String,
    statements: Vec<u32>,
    lazies: Vec<(String, &'static str, Option<String>)>,
    pricers: Vec<(String, &'static str, Option<String>)>,
    local_sets: usize,
}

impl Deref for Formulation<'_> {
    type Target = Builder;

    fn deref(&self) -> &Builder {
        self.b
    }
}

impl DerefMut for Formulation<'_> {
    fn deref_mut(&mut self) -> &mut Builder {
        self.b
    }
}

impl Formulation<'_> {
    fn local(&self, name: &str) -> String {
        format!("{}.{name}", self.name)
    }

    /// A variable private to this formulation, over `index`.
    ///
    /// # Errors
    /// When the name is declared already.
    pub fn var(
        &mut self,
        name: &str,
        index: Set,
        vtype: VarType,
        lb: f64,
        ub: f64,
    ) -> Result<Var, BuildError> {
        let local = self.local(name);
        self.b.var(&local, index, vtype, lb, ub)
    }

    /// A scalar variable private to this formulation.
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
        let local = self.local(name);
        self.b.scalar_var(&local, vtype, lb, ub)
    }

    /// A row stating `rel` (a relation, or an indicator of one), added to this formulation.
    ///
    /// # Errors
    /// When `rel` is strict, relates elements, or leaves a binder symbol open.
    pub fn add(&mut self, rel: Rel, name: Option<&str>) -> Result<(), BuildError> {
        let local = name.map(|n| self.local(n));
        let row = self.b.row(rel, local.as_deref())?;
        self.statements.push(row.0);
        Ok(())
    }

    /// A family of rows, `body` for every member of `set`, added to this formulation.
    ///
    /// # Errors
    /// When `body` fails, or is not a non-strict relation of scalars.
    pub fn forall(
        &mut self,
        set: Set,
        name: Option<&str>,
        body: impl FnOnce(&mut Builder, Element) -> Result<Rel, BuildError>,
    ) -> Result<(), BuildError> {
        let local = name.map(|n| self.local(n));
        let family = self.b.forall(set, local.as_deref(), body)?;
        self.statements.push(family.0);
        Ok(())
    }

    /// A set this formulation owns, whose members a pricing algorithm generates: with `axes`, a
    /// subset of their product.
    ///
    /// # Errors
    /// When the name is declared already.
    pub fn local_set(&mut self, name: &str, axes: &[(&str, Set)]) -> Result<Set, BuildError> {
        let parent = (!axes.is_empty()).then(|| self.b.product(axes));
        let local = self.local(name);
        self.local_sets += 1;
        self.b.local_set(&local, parent)
    }

    /// Generate this formulation's local sets with the pricing algorithm `id`.
    ///
    /// # Errors
    /// When `id` is not namespaced.
    pub fn price(&mut self, id: &str, version: Option<&str>) -> Result<(), BuildError> {
        check_id(id)?;
        self.pricers
            .push((id.to_owned(), "pricing", version.map(str::to_owned)));
        Ok(())
    }

    /// Complete this formulation with the lazy separator `id`.
    ///
    /// # Errors
    /// When `id` is not namespaced.
    pub fn lazy(&mut self, id: &str, version: Option<&str>) -> Result<(), BuildError> {
        check_id(id)?;
        self.lazies
            .push((id.to_owned(), "lazy", version.map(str::to_owned)));
        Ok(())
    }

    /// Enforce a scalar cost port's epigraph: `port ≥ cost` for a `min` port, `≤` for `max`;
    /// named `charge` unless `name` says otherwise.
    ///
    /// # Errors
    /// When `port` is not a scalar cost port.
    pub fn charge(&mut self, port: Expr, cost: Expr, name: Option<&str>) -> Result<(), BuildError> {
        let g = self.b.graph();
        let decl = (g.kind(port.0) == Kind::VarAccess).then(|| g.children(port.0)[0]);
        let Some(decl) =
            decl.filter(|&d| g.kind(d) == Kind::Port && g.text(d, "port_kind") == Some("cost"))
        else {
            return schema("charge() takes a scalar cost port and its cost expression");
        };
        let max = g.text(decl, "sense") == Some("max");
        let rel = if max {
            self.b.le(port, cost)
        } else {
            self.b.ge(port, cost)
        };
        self.add(rel, Some(name.unwrap_or("charge")))
    }

    /// Enforce an indexed cost port's epigraph per member: `port[t] ≥ cost(t)` for a `min` port,
    /// `≤` for `max`, a family over the port's set.
    ///
    /// # Errors
    /// When `port` is not an indexed cost port, or `cost` fails.
    pub fn charge_each(
        &mut self,
        port: Var,
        name: Option<&str>,
        cost: impl FnOnce(&mut Builder, Element) -> Result<Expr, BuildError>,
    ) -> Result<(), BuildError> {
        let g = self.b.graph();
        if g.kind(port.0) != Kind::Port || g.text(port.0, "port_kind") != Some("cost") {
            return schema("charge() takes a cost port (Port.cost())");
        }
        let max = g.text(port.0, "sense") == Some("max");
        let domain = Set(g.children(port.0)[0]);
        self.forall(domain, Some(name.unwrap_or("charge")), |m, t| {
            let at = m.var_at(port, &[t])?;
            let c = cost(m, t)?;
            Ok(if max { m.le(at, c) } else { m.ge(at, c) })
        })
    }

    /// Attach `template` inside this formulation as `<formulation>.<name>`, given `args`; its
    /// instance and the rows its given ports need are this formulation's statements.
    ///
    /// # Errors
    /// As [`Builder::attach_with`].
    pub fn attach(
        &mut self,
        template: &Template,
        name: &str,
        args: &[(&str, Arg)],
    ) -> Result<Instance, BuildError> {
        let local = self.local(name);
        let (instance, rows) = self.b.attach_node(template, &local, args)?;
        self.statements.push(instance.statement.0);
        self.statements.extend(rows.iter().map(|r| r.0));
        Ok(instance)
    }
}
