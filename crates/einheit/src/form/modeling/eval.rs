//! The evaluator — the model read against bound data, one binder environment at a time.
//!
//! Bind and flatten are one walk. Expanding the statement roots over their binder domains is what
//! tells demand-driven bind which parameter entries are *touched*, and it is also exactly the work
//! that produces the flat rows, so the walk does both.
//!
//! **Environments.** A binder occurrence is a de Bruijn index, so an environment is the stack of
//! enclosing binder values, innermost **last**: index `k` reads entry `len − 1 − k`. Each entry is
//! `(element, set)`: the value, and the set it ranges over, which is what resolves a `Project` to
//! an axis position.
//!
//! **Memoisation follows the free depth.** A node that references only its `d` innermost binders
//! has the same value in every environment that agrees on those `d` entries, so a set's memo key
//! is `(node, last d entries)` and a closed scalar is evaluated once.
//!
//! **Gaps never stop the walk.** A value that cannot be computed — a missing set, a missing entry,
//! an element outside its set — is recorded as a gap and replaced by poison, which every operation
//! propagates. The walk carries on, so one bind reports every gap rather than the first. Nothing
//! poisoned reaches a flat model: a report with any gap fails the bind.
//!
//! **Arithmetic** is the frontend's, operation for operation: a coefficient is accumulated in walk
//! order, `a / b` is `a · (1 / b)`, a sum starts from `0.0`, and the left spine of a long `+`/`−`
//! chain is walked iteratively.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::form::modeling::bind::BindError;
use crate::form::modeling::data::Elem;
use crate::form::modeling::demand::{describe, element_key, name, product_of, traces_to};
use crate::form::modeling::flatten::{Column, Indicator, Row};
use crate::form::modeling::gaps::{MembershipKind, MembershipViolation};
use crate::form::modeling::ir::{Atom, Attr, Kind, Model};
use crate::model::{Sense, VarType};

/// An evaluated set: its members in their deterministic order, plus a membership index.
#[derive(Debug)]
pub(crate) struct ESet {
    pub(crate) items: Vec<Elem>,
    pub(crate) members: HashSet<Elem>,
}

impl ESet {
    pub(crate) fn of(items: Vec<Elem>) -> Rc<ESet> {
        let members = items.iter().cloned().collect();
        Rc::new(ESet { items, members })
    }
}

/// A set's value: its members, or `None` when it depends on a gap.
pub(crate) type SetVal = Option<Rc<ESet>>;

/// An affine form `constant + Σ coef·column`.
#[derive(Debug, Clone, Default)]
pub(crate) struct LinForm {
    pub(crate) constant: f64,
    pub(crate) terms: HashMap<u32, f64>,
}

/// The value of a scalar node: a number, an affine form over columns, or poison.
#[derive(Debug, Clone)]
pub(crate) enum Scalar {
    Num(f64),
    Lin(Rc<LinForm>),
    Poison,
}

/// An in-place running sum `Σ factor·value`, in the order values arrive.
#[derive(Default)]
pub(crate) struct Accumulator {
    pub(crate) form: LinForm,
    poisoned: bool,
}

impl Accumulator {
    pub(crate) fn add(&mut self, value: &Scalar, factor: f64) {
        match value {
            // Keep going: the remaining terms may carry further gaps worth reporting.
            Scalar::Poison => self.poisoned = true,
            Scalar::Num(v) => self.form.constant += v * factor,
            Scalar::Lin(f) => {
                self.form.constant += f.constant * factor;
                for (&col, &coef) in &f.terms {
                    *self.form.terms.entry(col).or_insert(0.0) += coef * factor;
                }
            }
        }
    }

    pub(crate) fn result(self) -> Scalar {
        if self.poisoned {
            Scalar::Poison
        } else if self.form.terms.is_empty() {
            Scalar::Num(self.form.constant)
        } else {
            Scalar::Lin(Rc::new(self.form))
        }
    }
}

/// One lexicographic level of the objective: its priority, its sense, and the weighted sum of the
/// objectives stated at that priority.
pub(crate) struct Level {
    pub(crate) priority: i64,
    pub(crate) sense: Sense,
    pub(crate) value: Scalar,
}

/// Group `(priority, weight, sense, value)` objectives into levels, highest priority first. A
/// level takes the sense of its first objective in statement order; an objective of the other
/// sense enters it negated, so `max f` beside `min g` at one priority is `min g − f`.
fn levels(objectives: Vec<(i64, f64, Sense, Scalar)>) -> Vec<Level> {
    let mut priorities: Vec<i64> = objectives.iter().map(|o| o.0).collect();
    priorities.sort_unstable_by(|a, b| b.cmp(a));
    priorities.dedup();
    priorities
        .into_iter()
        .map(|priority| {
            let members: Vec<&(i64, f64, Sense, Scalar)> =
                objectives.iter().filter(|o| o.0 == priority).collect();
            let sense = members[0].2;
            let value = if let [(_, weight, _, value)] = members.as_slice() {
                if *weight == 1.0 {
                    value.clone()
                } else {
                    scale(value, *weight)
                }
            } else {
                let mut sum = Accumulator::default();
                for (_, weight, own, value) in &members {
                    let sign = if *own == sense { 1.0 } else { -1.0 };
                    sum.add(value, weight * sign);
                }
                sum.result()
            };
            Level {
                priority,
                sense,
                value,
            }
        })
        .collect()
}

fn scale(value: &Scalar, factor: f64) -> Scalar {
    match value {
        Scalar::Poison => Scalar::Poison,
        Scalar::Num(v) => Scalar::Num(v * factor),
        Scalar::Lin(f) => Scalar::Lin(Rc::new(LinForm {
            constant: f.constant * factor,
            terms: f.terms.iter().map(|(&c, &v)| (c, v * factor)).collect(),
        })),
    }
}

fn compare(left: f64, right: f64, op: &str) -> Result<bool, BindError> {
    Ok(match op {
        "eq" => left == right,
        "ne" => left != right,
        "le" => left <= right,
        "lt" => left < right,
        "ge" => left >= right,
        "gt" => left > right,
        _ => {
            return Err(BindError::Model(format!(
                "unknown relation {}",
                crate::form::modeling::bind::py_repr(op)
            )));
        }
    })
}

pub(crate) type Env = Vec<(Elem, u32)>;

/// A parameter's supplied entries, in the order they arrived.
pub(crate) struct ParamTable {
    pub(crate) name: String,
    pub(crate) entries: Vec<(Elem, f64)>,
    pub(crate) index: HashMap<Elem, usize>,
    pub(crate) has_default: bool,
    /// Keys supplied with a value outside the dtype — reported as dtype violations, so neither
    /// missing nor defaulted.
    pub(crate) invalid: HashSet<Elem>,
}

impl ParamTable {
    pub(crate) fn get(&self, key: &Elem) -> Option<f64> {
        self.index.get(key).map(|&i| self.entries[i].1)
    }
}

/// An insertion-ordered set of keys.
#[derive(Default)]
pub(crate) struct Ordered {
    pub(crate) keys: Vec<Elem>,
    seen: HashSet<Elem>,
}

impl Ordered {
    pub(crate) fn insert(&mut self, key: Elem) {
        if self.seen.insert(key.clone()) {
            self.keys.push(key);
        }
    }
}

/// Reads a model against bound leaf data, recording every gap it meets.
pub(crate) struct Evaluator<'m> {
    pub(crate) model: &'m Model,
    depths: Vec<usize>,
    /// Supplied data of every `SetDecl`/`SetSubset` that has usable data.
    pub(crate) leaf_sets: HashMap<u32, Rc<ESet>>,
    pub(crate) params: HashMap<u32, ParamTable>,
    /// Per `VarDecl`/`Port`, its column per element of its index set.
    pub(crate) columns: HashMap<u32, HashMap<Elem, u32>>,
    /// Per `ParamDecl`, the keys touched with neither data nor default, in the order met.
    pub(crate) missing: HashMap<u32, Ordered>,
    /// Per `ParamDecl` (in the order first defaulted), the keys a default covered.
    pub(crate) defaulted: Vec<(u32, HashSet<Elem>)>,
    pub(crate) violations: Vec<MembershipViolation>,
    seen_violations: HashSet<MembershipViolation>,
    set_memo: HashMap<(u32, Env), SetVal>,
    closed_memo: HashMap<u32, Scalar>,
    defaults: HashMap<u32, Scalar>,
}

/// The node kinds whose value is an element rather than a number.
pub(crate) fn is_element(kind: Kind) -> bool {
    matches!(kind, Kind::IndexSym | Kind::ElementRef | Kind::Project)
}

impl<'m> Evaluator<'m> {
    pub(crate) fn new(model: &'m Model) -> Self {
        Evaluator {
            model,
            depths: free_depths(model),
            leaf_sets: HashMap::new(),
            params: HashMap::new(),
            columns: HashMap::new(),
            missing: HashMap::new(),
            defaulted: Vec::new(),
            violations: Vec::new(),
            seen_violations: HashSet::new(),
            set_memo: HashMap::new(),
            closed_memo: HashMap::new(),
            defaults: HashMap::new(),
        }
    }

    // ---------------------------------------------------------------- gaps ----------------

    pub(crate) fn violate(&mut self, kind: MembershipKind, set: u32, elem: Elem, source: String) {
        let violation = MembershipViolation {
            kind,
            set: describe(self.model, set),
            element: elem,
            source,
        };
        if self.seen_violations.insert(violation.clone()) {
            self.violations.push(violation);
        }
    }

    // ---------------------------------------------------------------- sets ----------------

    pub(crate) fn set_(&mut self, id: u32, env: &mut Env) -> Result<SetVal, BindError> {
        let depth = self.depths[id as usize];
        let key = (id, env[env.len() - depth..].to_vec());
        if let Some(hit) = self.set_memo.get(&key) {
            return Ok(hit.clone());
        }
        let result = self.eval_set(id, env)?;
        self.set_memo.insert(key, result.clone());
        Ok(result)
    }

    /// A closed set (one that references no binder).
    pub(crate) fn closed_set(&mut self, id: u32) -> Result<SetVal, BindError> {
        self.set_(id, &mut Vec::new())
    }

    fn eval_set(&mut self, id: u32, env: &mut Env) -> Result<SetVal, BindError> {
        let model = self.model;
        let node = model.node(id);
        let children = model.children(id);
        match node.kind {
            Kind::SetDecl | Kind::SetSubset => Ok(self.leaf_sets.get(&id).cloned()),
            Kind::SetProduct => {
                let mut combos: Vec<Vec<Elem>> = vec![Vec::new()];
                for &factor in children {
                    let Some(members) = self.set_(factor, env)? else {
                        return Ok(None);
                    };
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
                Ok(Some(ESet::of(
                    combos.into_iter().map(|c| Elem::Tuple(c.into())).collect(),
                )))
            }
            Kind::SetFilter => {
                let (domain, pred) = (children[0], children[1]);
                let Some(parent) = self.set_(domain, env)? else {
                    return Ok(None);
                };
                if let Some((members, op, bound, on_right)) = self.counted_membership(pred) {
                    return self.filter_by_membership(&parent, members, op, bound, on_right);
                }
                let mut kept = Vec::new();
                for elem in &parent.items {
                    env.push((elem.clone(), domain));
                    let verdict = self.truth(pred, env);
                    env.pop();
                    // A predicate that depends on a gap keeps the element, so the walk below still
                    // visits it and reports what else it is missing. The gap fails the bind anyway.
                    if verdict?.unwrap_or(true) {
                        kept.push(elem.clone());
                    }
                }
                Ok(Some(ESet::of(kept)))
            }
            Kind::SetUnion | Kind::SetIntersect => {
                let mut operands = Vec::with_capacity(children.len());
                for &c in children {
                    let Some(operand) = self.set_(c, env)? else {
                        return Ok(None);
                    };
                    operands.push(operand);
                }
                let Some((first, rest)) = operands.split_first() else {
                    return Err(BindError::Model("a set operation has no operand".into()));
                };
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
                Ok(Some(ESet::of(items)))
            }
            other => Err(BindError::Model(format!(
                "{} is not a set expression",
                other.name()
            ))),
        }
    }

    /// Recognise `card({b ∈ B : b = a}) <op> k` — set difference and membership as they compose
    /// (`A - B`, `a.within(B)`) — with `B` closed. Returns `(B, op, k, count_on_right)`.
    ///
    /// The count is 1 when `a ∈ B` and 0 otherwise (a set's members are distinct), so such a
    /// filter needs one hashed lookup per element instead of a scan of `B` per element.
    fn counted_membership(&self, pred: u32) -> Option<(u32, &'m str, f64, bool)> {
        let model = self.model;
        let node = model.node(pred);
        if node.kind != Kind::Rel {
            return None;
        }
        let op = node.text("op")?;
        let (left, right) = (model.children(pred)[0], model.children(pred)[1]);
        for (count_id, bound_id, on_right) in [(left, right, false), (right, left, true)] {
            let (count, bound) = (model.node(count_id), model.node(bound_id));
            if count.kind != Kind::Sum || bound.kind != Kind::Const {
                continue;
            }
            let (inner_id, body_id) = (model.children(count_id)[0], model.children(count_id)[1]);
            let body = model.node(body_id);
            let one = match body.attr("value") {
                Some(Attr::Float(v)) => *v == 1.0,
                Some(Attr::Int(v)) => *v == 1,
                _ => false,
            };
            if body.kind != Kind::Const || !one {
                continue;
            }
            if model.node(inner_id).kind != Kind::SetFilter {
                continue;
            }
            let (members, eq_id) = (model.children(inner_id)[0], model.children(inner_id)[1]);
            let eq = model.node(eq_id);
            if eq.kind != Kind::Rel || eq.text("op") != Some("eq") {
                continue;
            }
            let sides = model.children(eq_id);
            let mut depths = HashSet::new();
            let all_binders = sides.iter().all(|&s| {
                let side = model.node(s);
                if side.kind != Kind::IndexSym {
                    return false;
                }
                if let Some(Attr::Int(k)) = side.attr("debruijn") {
                    depths.insert(*k);
                }
                true
            });
            if !all_binders || depths != HashSet::from([0, 1]) {
                continue;
            }
            if self.depths[members as usize] != 0 {
                continue; // B depends on the element: no single set to hash
            }
            let value = match bound.attr("value") {
                Some(Attr::Float(v)) => *v,
                #[allow(clippy::cast_precision_loss)]
                Some(Attr::Int(v)) => *v as f64,
                _ => continue,
            };
            return Some((members, op, value, on_right));
        }
        None
    }

    fn filter_by_membership(
        &mut self,
        parent: &Rc<ESet>,
        members: u32,
        op: &str,
        bound: f64,
        on_right: bool,
    ) -> Result<SetVal, BindError> {
        let Some(hashed) = self.closed_set(members)? else {
            // A gap in B keeps every element, as the per-element walk would.
            return Ok(Some(Rc::clone(parent)));
        };
        let mut kept = Vec::new();
        for elem in &parent.items {
            let count = if hashed.members.contains(elem) {
                1.0
            } else {
                0.0
            };
            let keep = if on_right {
                compare(bound, count, op)?
            } else {
                compare(count, bound, op)?
            };
            if keep {
                kept.push(elem.clone());
            }
        }
        Ok(Some(ESet::of(kept)))
    }

    // ---------------------------------------------------------------- elements ------------

    /// An element-valued node: its value and the set it belongs to; `None` on a gap.
    pub(crate) fn elem(
        &mut self,
        id: u32,
        env: &mut Env,
    ) -> Result<Option<(Elem, u32)>, BindError> {
        let model = self.model;
        let node = model.node(id);
        let children = model.children(id);
        match node.kind {
            Kind::IndexSym => {
                let Some(Attr::Int(k)) = node.attr("debruijn") else {
                    return Err(BindError::Model("a binder occurrence has no index".into()));
                };
                let k = usize::try_from(*k)
                    .ok()
                    .filter(|&k| k < env.len())
                    .ok_or_else(|| BindError::Model("a binder occurrence dangles".into()))?;
                Ok(Some(env[env.len() - 1 - k].clone()))
            }
            Kind::ElementRef => {
                let (target, lit) = (children[0], children[1]);
                let key = element_key(model, lit);
                let Some(members) = self.set_(target, env)? else {
                    return Ok(None);
                };
                if !members.members.contains(&key) {
                    let source = describe(model, target);
                    self.violate(MembershipKind::ElementRef, target, key, source);
                    return Ok(None);
                }
                Ok(Some((key, target)))
            }
            Kind::Project => {
                let Some((value, set)) = self.elem(children[0], env)? else {
                    return Ok(None);
                };
                let product = product_of(model, set);
                let (Some(product), Elem::Tuple(parts)) = (product, &value) else {
                    return Err(BindError::Model(format!(
                        "cannot project {value}: its set is not a product"
                    )));
                };
                let Some(Attr::Tuple(axes)) = model.node(product).attr("axes") else {
                    return Err(BindError::Model("a product without axes".into()));
                };
                let axis = node.text("axis").unwrap_or("");
                let Some(position) = axes
                    .iter()
                    .position(|a| matches!(a, Atom::Text(s) if s == axis))
                else {
                    return Err(BindError::Model(format!("no axis {axis}")));
                };
                Ok(Some((
                    parts[position].clone(),
                    model.children(product)[position],
                )))
            }
            other => Err(BindError::Model(format!(
                "{} is not an element expression",
                other.name()
            ))),
        }
    }

    /// The index key of a `ParamAccess`/`VarAccess`, checked against its declaration's index set.
    ///
    /// One index child whose set is (a restriction of) the index set is the element itself; one
    /// index child per product axis is a tuple; none is the unit set's `()`.
    fn access_key(&mut self, id: u32, env: &mut Env) -> Result<Option<Elem>, BindError> {
        let model = self.model;
        let children = model.children(id);
        let (decl, index) = (children[0], &children[1..]);
        let index_set = model.children(decl)[0];
        let mut values = Vec::with_capacity(index.len());
        let mut single_type = None;
        for &child in index {
            let Some((value, set)) = self.elem(child, env)? else {
                return Ok(None);
            };
            values.push(value);
            single_type = Some(set);
        }
        let key = match (values.len(), single_type) {
            (1, Some(t)) if traces_to(model, t, index_set) => values.pop().expect("one value"),
            _ => Elem::Tuple(values.into()),
        };
        let Some(domain) = self.closed_set(index_set)? else {
            return Ok(None);
        };
        if !domain.members.contains(&key) {
            let source = name(model, decl).to_owned();
            self.violate(MembershipKind::IndexDomain, index_set, key, source);
            return Ok(None);
        }
        Ok(Some(key))
    }

    // ---------------------------------------------------------------- scalars -------------

    pub(crate) fn scalar(&mut self, id: u32, env: &mut Env) -> Result<Scalar, BindError> {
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

    fn eval_scalar(&mut self, id: u32, env: &mut Env) -> Result<Scalar, BindError> {
        let model = self.model;
        let node = model.node(id);
        let children = model.children(id);
        match node.kind {
            Kind::Const => match node.attr("value") {
                Some(Attr::Float(v)) => Ok(Scalar::Num(*v)),
                #[allow(clippy::cast_precision_loss)]
                Some(Attr::Int(v)) => Ok(Scalar::Num(*v as f64)),
                other => Err(BindError::Model(format!("a Const holds {other:?}"))),
            },
            Kind::ParamAccess => self.param(id, env),
            Kind::VarAccess => {
                let Some(key) = self.access_key(id, env)? else {
                    return Ok(Scalar::Poison);
                };
                let Some(col) = self.columns.get(&children[0]).and_then(|t| t.get(&key)) else {
                    return Ok(Scalar::Poison);
                };
                Ok(Scalar::Lin(Rc::new(LinForm {
                    constant: 0.0,
                    terms: HashMap::from([(*col, 1.0)]),
                })))
            }
            Kind::Arith => self.arith(id, env),
            Kind::Sum => {
                let (domain_id, body) = (children[0], children[1]);
                let Some(domain) = self.set_(domain_id, env)? else {
                    return Ok(Scalar::Poison);
                };
                let mut total = Accumulator::default();
                for elem in &domain.items {
                    env.push((elem.clone(), domain_id));
                    let value = self.scalar(body, env);
                    env.pop();
                    total.add(&value?, 1.0);
                }
                Ok(total.result())
            }
            other => Err(BindError::Model(format!(
                "{} is not a scalar expression",
                other.name()
            ))),
        }
    }

    fn param(&mut self, id: u32, env: &mut Env) -> Result<Scalar, BindError> {
        let decl = self.model.children(id)[0];
        let Some(key) = self.access_key(id, env)? else {
            return Ok(Scalar::Poison);
        };
        let Some(table) = self.params.get(&decl) else {
            return Ok(Scalar::Poison);
        };
        if let Some(v) = table.get(&key) {
            return Ok(Scalar::Num(v));
        }
        if table.invalid.contains(&key) {
            return Ok(Scalar::Poison);
        }
        if table.has_default {
            let value = self.default(decl)?;
            if !matches!(value, Scalar::Poison) {
                match self.defaulted.iter_mut().find(|(d, _)| *d == decl) {
                    Some((_, keys)) => {
                        keys.insert(key);
                    }
                    None => self.defaulted.push((decl, HashSet::from([key]))),
                }
            }
            return Ok(value);
        }
        self.missing.entry(decl).or_default().insert(key);
        Ok(Scalar::Poison)
    }

    /// A parameter's default — a closed expression, evaluated once.
    pub(crate) fn default(&mut self, decl: u32) -> Result<Scalar, BindError> {
        if let Some(hit) = self.defaults.get(&decl) {
            return Ok(hit.clone());
        }
        let value = self.scalar(self.model.children(decl)[1], &mut Vec::new())?;
        if matches!(value, Scalar::Lin(_)) {
            return Err(BindError::Nonlinear(
                "a parameter default depends on a decision variable".into(),
            ));
        }
        self.defaults.insert(decl, value.clone());
        Ok(value)
    }

    fn arith(&mut self, id: u32, env: &mut Env) -> Result<Scalar, BindError> {
        let model = self.model;
        let op = model.node(id).text("op").unwrap_or("");
        if matches!(op, "add" | "sub") {
            // A long `a + b + c + …` is a left-deep chain; walk its spine iteratively. The left
            // operand of a `-` keeps its sign, so only right operands can be negated.
            let mut terms: Vec<(u32, f64)> = Vec::new();
            let mut current = id;
            loop {
                let node = model.node(current);
                let cur_op = node.text("op");
                if node.kind != Kind::Arith || !matches!(cur_op, Some("add" | "sub")) {
                    terms.push((current, 1.0));
                    break;
                }
                let children = model.children(current);
                terms.push((children[1], if cur_op == Some("add") { 1.0 } else { -1.0 }));
                current = children[0];
            }
            let mut total = Accumulator::default();
            for &(child, factor) in terms.iter().rev() {
                let value = self.scalar(child, env)?;
                total.add(&value, factor);
            }
            return Ok(total.result());
        }
        let mut values = Vec::with_capacity(2);
        for &c in model.children(id) {
            values.push(self.scalar(c, env)?);
        }
        match (op, values.as_slice()) {
            ("neg", [v]) => Ok(scale(v, -1.0)),
            ("mul" | "div", [Scalar::Poison, _] | [_, Scalar::Poison]) => Ok(Scalar::Poison),
            ("mul", [Scalar::Num(a), b]) => Ok(scale(b, *a)),
            ("mul", [a, Scalar::Num(b)]) => Ok(scale(a, *b)),
            ("mul", _) => Err(BindError::Nonlinear(
                "a product of two expressions that both depend on decision variables".into(),
            )),
            ("div", [_, Scalar::Lin(_)]) => Err(BindError::Nonlinear(
                "a division by an expression that depends on decision variables".into(),
            )),
            ("div", [_, Scalar::Num(b)]) if *b == 0.0 => Err(BindError::ZeroDivision(
                "a bound expression divides by zero".into(),
            )),
            ("div", [a, Scalar::Num(b)]) => Ok(scale(a, 1.0 / *b)),
            _ => Err(BindError::Model(format!(
                "unknown arithmetic op {}",
                crate::form::modeling::bind::py_repr(op)
            ))),
        }
    }

    // ---------------------------------------------------------------- predicates ----------

    /// A `Rel` read as a predicate over data (a filter body); `None` when it depends on a gap.
    pub(crate) fn truth(&mut self, id: u32, env: &mut Env) -> Result<Option<bool>, BindError> {
        let model = self.model;
        let node = model.node(id);
        if node.kind != Kind::Rel {
            return Err(BindError::Model(format!(
                "a predicate must be a Rel, got {}",
                node.kind.name()
            )));
        }
        let op = node.text("op").unwrap_or("");
        let (lhs, rhs) = (model.children(id)[0], model.children(id)[1]);
        if is_element(model.node(lhs).kind) {
            let left = self.elem(lhs, env)?;
            let right = self.elem(rhs, env)?;
            let (Some((left, _)), Some((right, _))) = (left, right) else {
                return Ok(None);
            };
            let same = left == right;
            return Ok(Some(if op == "eq" { same } else { !same }));
        }
        let left = self.scalar(lhs, env)?;
        let right = self.scalar(rhs, env)?;
        match (left, right) {
            (Scalar::Poison, _) | (_, Scalar::Poison) => Ok(None),
            (Scalar::Num(l), Scalar::Num(r)) => compare(l, r, op).map(Some),
            _ => Err(BindError::Nonlinear(
                "a filter predicate depends on a decision variable".into(),
            )),
        }
    }

    /// A closed predicate holds on the bound data (a gap reads as not holding).
    pub(crate) fn holds(&mut self, predicate: u32) -> Result<bool, BindError> {
        Ok(self.truth(predicate, &mut Vec::new())? == Some(true))
    }

    // ---------------------------------------------------------------- flattening ----------

    /// One column per element of every `VarDecl`'s and `Port`'s index set in `order`. A port is
    /// a variable like any other once a realization is picked.
    pub(crate) fn build_columns(&mut self, order: &[u32]) -> Result<Vec<Column>, BindError> {
        let model = self.model;
        let mut columns = Vec::new();
        for &id in order {
            let node = model.node(id);
            if !matches!(node.kind, Kind::VarDecl | Kind::Port) {
                continue;
            }
            let Some(domain) = self.closed_set(model.children(id)[0])? else {
                continue; // its index set is missing — reported as a gap, never a column
            };
            let var = name(model, id).to_owned();
            let vtype = match node.text("vtype") {
                Some("int") => VarType::Integer,
                Some("bin") => VarType::Binary,
                _ => VarType::Continuous,
            };
            let (mut lb, mut ub) = (float_attr(node.attr("lb"))?, float_attr(node.attr("ub"))?);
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
                let label = if elem.is_unit() {
                    var.clone()
                } else {
                    format!("{var}[{elem}]")
                };
                columns.push(Column {
                    name: label,
                    var: var.clone(),
                    key: elem.clone(),
                    lb,
                    ub,
                    vtype,
                });
            }
            self.columns.insert(id, table);
        }
        Ok(columns)
    }

    /// Expand every statement root: the rows, the indicators, and the objective levels, highest
    /// priority first.
    #[allow(clippy::type_complexity)]
    pub(crate) fn emit(
        &mut self,
        roots: &[u32],
        columns: &[Column],
    ) -> Result<(Vec<Row>, Vec<Indicator>, Vec<Level>), BindError> {
        let model = self.model;
        let mut rows = Vec::new();
        let mut indicators = Vec::new();
        let mut objectives: Vec<(i64, f64, Sense, Scalar)> = Vec::new();
        let mut position = 0usize;
        let mut env = Vec::new();
        for &root in roots {
            let node = model.node(root);
            let children = model.children(root);
            if node.kind == Kind::Objective {
                let sense = if node.text("sense") == Some("max") {
                    Sense::Maximize
                } else {
                    Sense::Minimize
                };
                let priority = match node.attr("priority") {
                    Some(Attr::Int(p)) => *p,
                    _ => 0,
                };
                let weight = match node.attr("weight") {
                    Some(Attr::Float(w)) => *w,
                    Some(Attr::Int(w)) => *w as f64,
                    _ => 1.0,
                };
                let value = self.scalar(children[0], &mut env)?;
                objectives.push((priority, weight, sense, value));
                continue;
            }
            let base = node
                .text("name")
                .map_or_else(|| format!("c{position}"), str::to_owned);
            position += 1;
            match node.kind {
                Kind::Constraint => {
                    let out = (&mut rows, &mut indicators);
                    self.statement(children[0], &mut env, &base, (&base, None), columns, out)?;
                }
                Kind::ConstraintFam => {
                    let Some(domain) = self.closed_set(children[0])? else {
                        continue;
                    };
                    for elem in &domain.items {
                        env.push((elem.clone(), children[0]));
                        let label = format!("{base}[{elem}]");
                        let out = (&mut rows, &mut indicators);
                        let member = (base.as_str(), Some(elem));
                        let done =
                            self.statement(children[1], &mut env, &label, member, columns, out);
                        env.pop();
                        done?;
                    }
                }
                other => {
                    return Err(BindError::Model(format!(
                        "{} is not a statement",
                        other.name()
                    )));
                }
            }
        }
        Ok((rows, indicators, levels(objectives)))
    }

    /// One constraint body at one element: a row, or an indicator. `member` is the family and
    /// key of a family's element, or the constraint's own name and no key.
    fn statement(
        &mut self,
        body: u32,
        env: &mut Env,
        name: &str,
        member: (&str, Option<&Elem>),
        columns: &[Column],
        out: (&mut Vec<Row>, &mut Vec<Indicator>),
    ) -> Result<(), BindError> {
        let (rows, indicators) = out;
        let (family, key) = (
            member.0.to_owned(),
            member.1.cloned().unwrap_or_else(Elem::unit),
        );
        let model = self.model;
        if model.node(body).kind != Kind::Indicator {
            if let Some(mut row) = self.row(body, env, name)? {
                row.family = family;
                row.key = key;
                rows.push(row);
            }
            return Ok(());
        }
        let (condition, relation) = (model.children(body)[0], model.children(body)[1]);
        let condition = self.scalar(condition, env)?;
        let row = self.row(relation, env, name)?;
        let (false, Some(mut row)) = (matches!(condition, Scalar::Poison), row) else {
            return Ok(());
        };
        row.family = family;
        row.key = key;
        match switch(&condition, columns, name)? {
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

    fn row(&mut self, rel: u32, env: &mut Env, name: &str) -> Result<Option<Row>, BindError> {
        let model = self.model;
        let node = model.node(rel);
        let (lhs, rhs) = (model.children(rel)[0], model.children(rel)[1]);
        let left = self.scalar(lhs, env)?;
        let right = self.scalar(rhs, env)?;
        if matches!(left, Scalar::Poison) || matches!(right, Scalar::Poison) {
            return Ok(None);
        }
        let mut total = Accumulator::default();
        total.add(&left, 1.0);
        total.add(&right, -1.0);
        // `+ 0.0` turns a -0.0 into 0.0: one spelling of zero.
        let bound = -total.form.constant + 0.0;
        let (lo, hi) = match node.text("op") {
            Some("le") => (f64::NEG_INFINITY, bound),
            Some("ge") => (bound, f64::INFINITY),
            Some("eq") => (bound, bound),
            other => {
                return Err(BindError::Model(format!(
                    "a constraint cannot use the strict relation {}",
                    crate::form::modeling::bind::py_repr(other.unwrap_or(""))
                )));
            }
        };
        Ok(Some(Row {
            name: name.to_owned(),
            coeffs: sorted_terms(&total.form.terms),
            lo,
            hi,
            family: String::new(),
            key: Elem::unit(),
        }))
    }
}

/// For each node, how many enclosing binders it references. Children precede parents in the
/// canonical table, so one forward pass sees every child's depth before its parent's.
pub(crate) fn free_depths(model: &Model) -> Vec<usize> {
    let mut depths = vec![0usize; model.len()];
    for id in crate::form::modeling::demand::ids(model) {
        let node = model.node(id);
        depths[id as usize] = if node.kind == Kind::IndexSym {
            match node.attr("debruijn") {
                Some(Attr::Int(k)) => usize::try_from(*k).map_or(0, |k| k + 1),
                _ => 0,
            }
        } else {
            let binds = node.kind.spec().binds;
            model
                .children(id)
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
    depths
}

fn float_attr(value: Option<&Attr>) -> Result<f64, BindError> {
    match value {
        Some(Attr::Float(v)) => Ok(*v),
        #[allow(clippy::cast_precision_loss)]
        Some(Attr::Int(v)) => Ok(*v as f64),
        other => Err(BindError::Model(format!(
            "a variable bound holds {other:?}"
        ))),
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
fn switch(condition: &Scalar, columns: &[Column], name: &str) -> Result<Switch, BindError> {
    let (constant, terms) = match condition {
        Scalar::Num(v) => (*v, Vec::new()),
        Scalar::Lin(form) => (form.constant, sorted_terms(&form.terms)),
        Scalar::Poison => (f64::NAN, Vec::new()),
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
    Err(BindError::Model(format!(
        "the condition of indicator {name} is not binary: it must be a binary variable z or 1 - z"
    )))
}

/// A form's terms sorted by column, exact zeros dropped and `-0.0` written `0.0`.
pub(crate) fn sorted_terms(terms: &HashMap<u32, f64>) -> Vec<(u32, f64)> {
    let mut sorted: Vec<(u32, f64)> = terms
        .iter()
        .filter(|&(_, &v)| v != 0.0)
        .map(|(&c, &v)| (c, v + 0.0))
        .collect();
    sorted.sort_unstable_by_key(|&(c, _)| c);
    sorted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Model {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/form/fixtures")
            .join(name)
            .join("model.efm");
        Model::decode(&std::fs::read(path).expect("fixture file")).expect("a valid model")
    }

    #[test]
    fn a_closed_subtrahend_is_hashed_not_scanned() {
        // `A - B` is `{a ∈ A : card({b ∈ B : b = a}) = 0}`: the filter must take the hashed path,
        // one lookup per element, not the per-element scan of B.
        let model = fixture("difference");
        let ev = Evaluator::new(&model);
        let filters: Vec<u32> = crate::form::modeling::demand::ids(&model)
            .filter(|&id| model.node(id).kind == Kind::SetFilter)
            .collect();
        let hashed = filters
            .iter()
            .filter(|&&f| ev.counted_membership(model.children(f)[1]).is_some())
            .count();
        assert!(hashed >= 1, "the difference fixture holds a difference");
    }

    #[test]
    fn a_filter_reading_its_element_elsewhere_is_scanned() {
        // A plain filter predicate (no count of equal members) has no single set to hash.
        let model = fixture("flow");
        let ev = Evaluator::new(&model);
        for id in crate::form::modeling::demand::ids(&model) {
            if model.node(id).kind == Kind::SetFilter {
                assert!(ev.counted_membership(model.children(id)[1]).is_none());
            }
        }
    }
}
