//! Selection — one realization per attached instance, and the model it leaves to flatten.
//!
//! A model with structures is a *hyper-model*: each `StructAttach` carries every formulation of
//! its instance. Binding picks one per instance, by a static policy that is the same in every
//! consumer:
//!
//! 1. the caller's choice, where given — whatever its predicates say (on a formulation, `when=` is
//!    a preference; every formulation is valid on every instance), refused only if it needs lazy
//!    cuts, pricing or indicators this consumer cannot run; the optional inputs it reads become
//!    required;
//! 2. otherwise the first **eligible** formulation, in declaration order, that states a `when=`
//!    whose predicates all hold — a formulation with no `when=` states no preference;
//! 3. otherwise the default, if it is eligible;
//! 4. otherwise the first eligible formulation in declaration order;
//! 5. otherwise none: the instance is **unrealizable** on this data, and says what each
//!    formulation lacks.
//!
//! A formulation is eligible when every optional input it reads is present, the consumer can run
//! its lazy cuts and pricing, it enforces the indicators the formulation states, and the
//! formulation is not a declared relaxation (`relaxes`), which bounds the structure and is picked
//! only when asked for.
//!
//! What the picks leave is flattened: every plain statement, each instance's ports, and the picked
//! formulation's statements, recursing into instances attached inside it. Every instance's
//! predicates, though, are read to make the pick, so the data they read is always demanded. Every
//! pick carries its reason (`selected`, `when`, `default`, `available`).

use std::collections::{HashMap, HashSet};

use crate::form::modeling::bind::{BindError, py_repr};
use crate::form::modeling::demand::{flag, name};
use crate::form::modeling::gaps::Unrealizable;
use crate::form::modeling::ir::{Attr, Kind, Model};

/// Instance name → the formulation it is flattened with.
pub type Selection = HashMap<String, String>;

/// One instance's realization and why it was picked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pick {
    /// The instance's name.
    pub instance: String,
    /// The formulation picked.
    pub formulation: String,
    /// `selected` (the caller's choice), `when` (its predicates hold), `default`, or `available`
    /// (the default is not eligible; this is the first formulation that is).
    pub reason: &'static str,
    /// The instance's `StructAttach`.
    pub node: u32,
    /// The formulation is a declared relaxation: what is solved through it is a bound.
    pub relaxes: bool,
}

/// What a selection leaves, and each pick.
#[derive(Debug, Clone, Default)]
pub struct Resolved {
    /// The statements to flatten, in model order.
    pub statements: Vec<u32>,
    /// Every picked instance's ports.
    pub ports: Vec<u32>,
    /// Every predicate read to make the picks — the data they read is demanded.
    pub predicates: Vec<u32>,
    /// The picks, in model order.
    pub picks: Vec<Pick>,
    /// `(instance, separator spec)` for every lazy cut generator the picks require.
    pub lazies: Vec<(String, String)>,
    /// `(instance, AlgorithmRef)` for every oracle and cut generator of a picked instance.
    pub references: Vec<(String, u32)>,
    /// `(instance, formulation, pricing spec)` for every picked formulation generating columns.
    pub pricers: Vec<(String, String, String)>,
    /// Instances no formulation of which is eligible: per exact formulation, what it lacks.
    pub unrealizable: Vec<Unrealizable>,
}

/// What the consumer can do, and what the data holds — the inputs of the policy.
pub struct Consumer<'a> {
    /// The algorithm specs (`id` or `id@requirement`) whose lazy cuts or pricing it runs.
    pub runs: &'a HashSet<String>,
    /// Whether it enforces indicators natively.
    pub native: bool,
}

/// An `AlgorithmRef` as a reference spec: its id, with `@requirement` if it has one.
#[must_use]
pub fn ref_spec(model: &Model, reference: u32) -> String {
    let node = model.node(reference);
    let id = node.text("id").unwrap_or("");
    match node.text("version") {
        Some(version) => format!("{id}@{version}"),
        None => id.to_owned(),
    }
}

/// Whether `statement` (a constraint or a family) has an indicator as its body.
#[must_use]
pub fn states_indicator(model: &Model, statement: u32) -> bool {
    let body = match model.node(statement).kind {
        Kind::Constraint => model.children(statement).first(),
        Kind::ConstraintFam => model.children(statement).get(1),
        _ => None,
    };
    body.is_some_and(|&b| model.node(b).kind == Kind::Indicator)
}

/// The optional `ParamDecl`s `statements` read, in walk order — not through a nested
/// `StructAttach`, whose own selection weighs what its formulations read.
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
        if node.kind == Kind::ParamDecl && flag(model, id, "optional") {
            found.push(id);
        }
        stack.extend(model.children(id).iter().rev());
    }
    found
}

/// A formulation's children, by role.
struct Parts {
    statements: Vec<u32>,
    predicates: Vec<u32>,
    lazies: Vec<String>,
    pricers: Vec<String>,
    /// Whether a statement is an indicator — which only a consumer enforcing indicators runs.
    indicators: bool,
}

fn parts(model: &Model, formulation: u32) -> Parts {
    let mut split = Parts {
        statements: Vec::new(),
        predicates: Vec::new(),
        lazies: Vec::new(),
        pricers: Vec::new(),
        indicators: false,
    };
    for &child in model.children(formulation) {
        match model.node(child).kind {
            Kind::Constraint | Kind::ConstraintFam | Kind::StructAttach => {
                split.statements.push(child);
                split.indicators |= states_indicator(model, child);
            }
            Kind::Rel => split.predicates.push(child),
            Kind::AlgorithmRef => {
                let spec = ref_spec(model, child);
                if model.node(child).text("role") == Some("pricing") {
                    split.pricers.push(spec);
                } else {
                    split.lazies.push(spec);
                }
            }
            _ => {}
        }
    }
    split
}

/// Resolve every `StructAttach` under the model's roots to one formulation.
///
/// `holds(predicate)` evaluates a predicate on the bound data; `present(param)` says whether an
/// optional parameter's data is there.
///
/// # Errors
/// [`BindError::TypeMismatch`] when `select` names an instance or a formulation the model does
/// not have, or picks one this consumer cannot run; any error `holds` returns.
pub fn resolve(
    model: &Model,
    select: &Selection,
    holds: &mut dyn FnMut(u32) -> Result<bool, BindError>,
    present: &dyn Fn(u32) -> bool,
    consumer: &Consumer<'_>,
) -> Result<Resolved, BindError> {
    let mut walk = Walk {
        model,
        select,
        holds,
        present,
        consumer,
        used: HashSet::new(),
        out: Resolved::default(),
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
        return Err(BindError::TypeMismatch(format!(
            "the selection names no attached instance {}",
            unknown.join(", ")
        )));
    }
    Ok(walk.out)
}

struct Walk<'a, 'h> {
    model: &'a Model,
    select: &'a Selection,
    holds: &'h mut dyn FnMut(u32) -> Result<bool, BindError>,
    present: &'a dyn Fn(u32) -> bool,
    consumer: &'a Consumer<'a>,
    used: HashSet<String>,
    out: Resolved,
}

impl Walk<'_, '_> {
    /// What keeps a formulation from being eligible — absent optional inputs, and lazy cuts,
    /// pricing or indicators this consumer cannot run.
    fn lacks(&self, piece: &Parts) -> Vec<String> {
        let model = self.model;
        let capable = |spec: &String| self.consumer.runs.contains(spec);
        let mut missing: Vec<String> = optional_inputs(model, &piece.statements)
            .into_iter()
            .filter(|&leaf| !(self.present)(leaf))
            .map(|leaf| name(model, leaf).to_owned())
            .collect();
        missing.extend(
            piece
                .lazies
                .iter()
                .filter(|s| !capable(s))
                .map(|s| format!("the lazy cuts of {s}")),
        );
        missing.extend(
            piece
                .pricers
                .iter()
                .filter(|s| !capable(s))
                .map(|s| format!("the pricing of {s}")),
        );
        if piece.indicators && !self.consumer.native {
            missing.push("indicator constraints".to_owned());
        }
        missing
    }

    fn visit(&mut self, id: u32) -> Result<(), BindError> {
        let model = self.model;
        if model.node(id).kind != Kind::StructAttach {
            self.out.statements.push(id);
            return Ok(());
        }
        let instance = name(model, id).to_owned();
        let mut forms: Vec<(String, u32)> = Vec::new();
        let mut relaxations: HashSet<String> = HashSet::new();
        let mut default: Option<String> = None;
        for &child in model.attach_parts(id) {
            let part = model.node(child);
            match part.kind {
                Kind::Formulation => {
                    let form = name(model, child).to_owned();
                    if matches!(part.attr("relaxes"), Some(Attr::Bool(true))) {
                        relaxations.insert(form.clone());
                    } else if matches!(part.attr("default"), Some(Attr::Bool(true))) {
                        default = Some(form.clone());
                    }
                    forms.push((form, child));
                }
                Kind::Port => self.out.ports.push(child),
                Kind::AlgorithmRef => {
                    self.out.references.push((instance.clone(), child));
                    self.out.predicates.extend(model.children(child));
                }
                _ => {}
            }
        }
        let Some((first, _)) = forms.first() else {
            return Err(BindError::Model(format!("{instance} has no formulation")));
        };
        let default = default.unwrap_or_else(|| {
            forms
                .iter()
                .map(|(n, _)| n)
                .find(|n| !relaxations.contains(*n))
                .unwrap_or(first)
                .clone()
        });
        let split: Vec<(String, Parts)> = forms
            .iter()
            .map(|(n, f)| (n.clone(), parts(model, *f)))
            .collect();
        for (_, piece) in &split {
            self.out.predicates.extend(&piece.predicates);
        }
        let piece_of = |wanted: &str| split.iter().position(|(n, _)| n == wanted);

        let picked: usize;
        let reason: &'static str;
        if let Some(wanted) = self.select.get(&instance) {
            self.used.insert(instance.clone());
            let Some(at) = piece_of(wanted) else {
                let names: Vec<&str> = forms.iter().map(|(n, _)| n.as_str()).collect();
                return Err(BindError::TypeMismatch(format!(
                    "instance {} has no formulation {}; it has {}",
                    py_repr(&instance),
                    py_repr(wanted),
                    names.join(", ")
                )));
            };
            let piece = &split[at].1;
            let runs = self.consumer.runs;
            let missing: Vec<&str> = piece
                .lazies
                .iter()
                .filter(|s| !runs.contains(*s))
                .map(String::as_str)
                .collect();
            if !missing.is_empty() {
                return Err(BindError::TypeMismatch(format!(
                    "{instance}.{wanted} needs the lazy cuts of {}, which this consumer cannot \
                     run — solve it with a cut loop, or pick another formulation",
                    missing.join(", ")
                )));
            }
            if piece.indicators && !self.consumer.native {
                return Err(BindError::TypeMismatch(format!(
                    "{instance}.{wanted} states indicator constraints, which this consumer cannot \
                     enforce — solve it with a solver that does, or pick another formulation"
                )));
            }
            let unpriced: Vec<&str> = piece
                .pricers
                .iter()
                .filter(|s| !runs.contains(*s))
                .map(String::as_str)
                .collect();
            if !unpriced.is_empty() {
                return Err(BindError::TypeMismatch(format!(
                    "{instance}.{wanted} generates its columns with {}, which this consumer \
                     cannot run — solve it with solve(), or pick another formulation",
                    unpriced.join(", ")
                )));
            }
            (picked, reason) = (at, "selected");
        } else {
            let lacks: Vec<Vec<String>> = split.iter().map(|(_, p)| self.lacks(p)).collect();
            // A relaxation only bounds the structure, so it is picked when asked for and never
            // else.
            let eligible: Vec<bool> = split
                .iter()
                .zip(&lacks)
                .map(|((n, _), l)| !relaxations.contains(n) && l.is_empty())
                .collect();
            let mut preferred = None;
            for (k, (form, piece)) in split.iter().enumerate() {
                if *form == default || piece.predicates.is_empty() || !eligible[k] {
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
                    preferred = Some(k);
                    break;
                }
            }
            let at_default = piece_of(&default).expect("the default is a formulation");
            let available = eligible.iter().position(|&e| e);
            match (preferred, eligible[at_default], available) {
                (Some(k), _, _) => (picked, reason) = (k, "when"),
                (None, true, _) => (picked, reason) = (at_default, "default"),
                (None, false, Some(k)) => (picked, reason) = (k, "available"),
                (None, false, None) => {
                    let exact = split
                        .iter()
                        .zip(lacks)
                        .filter(|((n, _), _)| !relaxations.contains(n))
                        .map(|((n, _), l)| (n.clone(), l))
                        .collect();
                    self.out.unrealizable.push((instance, exact));
                    return Ok(());
                }
            }
        }
        let (form, piece) = &split[picked];
        self.out.picks.push(Pick {
            instance: instance.clone(),
            formulation: form.clone(),
            reason,
            node: id,
            relaxes: relaxations.contains(form),
        });
        self.out
            .lazies
            .extend(piece.lazies.iter().map(|s| (instance.clone(), s.clone())));
        self.out.pricers.extend(
            piece
                .pricers
                .iter()
                .map(|s| (instance.clone(), form.clone(), s.clone())),
        );
        for &child in &piece.statements {
            self.visit(child)?;
        }
        Ok(())
    }
}
