//! The data-gap report — bind's machine-readable verdict on a data set.
//!
//! The report is the agent-facing loop surface: model → report → fetch what it names → bind
//! again. Every field is a plain value keyed by the **declaration names** a caller already used to
//! supply data, never by node ids and never as prose to be parsed. Four kinds of gap:
//!
//! - **missing sets** — a demanded set with no data at all;
//! - **missing parameter entries** — per parameter, the exact keys bind needed and found neither
//!   in the data nor covered by a default;
//! - **membership violations** — an element that is not where the model says it must be: a
//!   literal `N["hub"]` outside `N`, a subset member outside its parent, an index outside the
//!   domain it indexes, a parameter entry keyed outside its index set;
//! - **dtype violations** — a value outside the data vocabulary, found by the frontend that read
//!   the caller's data and reported here when the picks demand that leaf.
//!
//! `unused` is informational and never fails a bind: data under a name no demanded declaration
//! carries. `unrealizable` names every attached instance no formulation of which is eligible.

use std::fmt;

use crate::form::modeling::data::Elem;

/// How bind judges parameter coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindMode {
    /// Every demanded parameter covers its whole declared index set.
    Strict,
    /// Only the entries the model's statements touch must be covered.
    Demand,
}

impl BindMode {
    /// The mode's name: `strict` or `demand`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            BindMode::Strict => "strict",
            BindMode::Demand => "demand",
        }
    }

    /// The mode a name stands for.
    #[must_use]
    pub fn from_name(name: &str) -> Option<BindMode> {
        match name {
            "strict" => Some(BindMode::Strict),
            "demand" => Some(BindMode::Demand),
            _ => None,
        }
    }
}

/// Which membership a violation broke.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MembershipKind {
    /// A literal `S[key]` outside `S`.
    ElementRef,
    /// A member of a declared subset outside its parent.
    Subset,
    /// An index outside the domain of the declaration it indexes.
    IndexDomain,
    /// A supplied parameter entry keyed outside the parameter's index set.
    ParamKey,
}

impl MembershipKind {
    /// The kind's name in the report.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            MembershipKind::ElementRef => "element_ref",
            MembershipKind::Subset => "subset",
            MembershipKind::IndexDomain => "index_domain",
            MembershipKind::ParamKey => "param_key",
        }
    }
}

/// An element found outside the set the model obliges it to belong to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MembershipViolation {
    /// Which membership was broken.
    pub kind: MembershipKind,
    /// The set the element was checked against, as [`crate::form::modeling::demand::describe`] names it.
    pub set: String,
    /// The element.
    pub element: Elem,
    /// The declaration the element came from: the subset, parameter or variable name, or the set
    /// a literal referenced.
    pub source: String,
}

/// A supplied value outside the data vocabulary.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DtypeViolation {
    /// The declaration the value was supplied for.
    pub leaf: String,
    /// The parameter key the value sits under; `None` for a set element or a whole table.
    pub key: Option<Elem>,
    /// How the frontend shows the offending value (its `repr`).
    pub value: String,
    /// What was expected instead.
    pub expected: String,
}

/// One unrealizable instance: per exact formulation, what keeps it from being eligible.
pub type Unrealizable = (String, Vec<(String, Vec<String>)>);

/// Everything bind found wrong with a data set, in one pass.
#[derive(Debug, Clone, PartialEq)]
pub struct DataGapReport {
    /// The mode bind ran in.
    pub mode: BindMode,
    /// Demanded sets with no data, in model order.
    pub missing_sets: Vec<String>,
    /// Per parameter (in model order), the keys neither supplied nor defaulted. Empty when the
    /// parameter's index set itself is missing: the keys are unknowable until it arrives.
    pub missing_params: Vec<(String, Vec<Elem>)>,
    /// Membership violations, each once, in the order the walk met them.
    pub membership_errors: Vec<MembershipViolation>,
    /// Dtype violations of the demanded leaves.
    pub dtype_errors: Vec<DtypeViolation>,
    /// Supplied names no declaration of the model carries.
    pub unused: Vec<String>,
    /// Instances whose every formulation lacks something.
    pub unrealizable: Vec<Unrealizable>,
}

impl DataGapReport {
    /// Whether the data binds: no gap of any kind (`unused` does not count).
    #[must_use]
    pub fn ok(&self) -> bool {
        self.missing_sets.is_empty()
            && self.missing_params.is_empty()
            && self.membership_errors.is_empty()
            && self.dtype_errors.is_empty()
            && self.unrealizable.is_empty()
    }

    /// The uncovered keys of `param`; empty when it has none.
    #[must_use]
    pub fn missing(&self, param: &str) -> &[Elem] {
        self.missing_params
            .iter()
            .find(|(name, _)| name == param)
            .map_or(&[], |(_, keys)| keys.as_slice())
    }

    /// A one-paragraph summary for a person; the fields are the details.
    #[must_use]
    pub fn summary(&self) -> String {
        let mode = self.mode.as_str();
        if self.ok() {
            return format!("data binds ({mode} mode)");
        }
        let mut parts: Vec<String> = Vec::new();
        if !self.missing_sets.is_empty() {
            parts.push(format!("missing sets: {}", self.missing_sets.join(", ")));
        }
        for (name, keys) in &self.missing_params {
            let shown: Vec<String> = keys.iter().take(3).map(|k| format!("[{k}]")).collect();
            let shown = shown.join(", ");
            let more = if keys.len() > 3 {
                format!(" (+{} more)", keys.len() - 3)
            } else {
                String::new()
            };
            if shown.is_empty() {
                parts.push(format!("missing {name}{more}"));
            } else {
                parts.push(format!("missing {name}: {shown}{more}"));
            }
        }
        if !self.membership_errors.is_empty() {
            parts.push(format!(
                "{} membership violation(s)",
                self.membership_errors.len()
            ));
        }
        if !self.dtype_errors.is_empty() {
            parts.push(format!("{} dtype violation(s)", self.dtype_errors.len()));
        }
        for (instance, forms) in &self.unrealizable {
            let needs: Vec<String> = forms
                .iter()
                .map(|(name, lacks)| format!("{name} needs {}", lacks.join(", ")))
                .collect();
            parts.push(format!(
                "no formulation of {instance} is eligible ({})",
                needs.join("; ")
            ));
        }
        format!("data does not bind ({mode} mode) — {}", parts.join("; "))
    }
}

impl fmt::Display for DataGapReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary())
    }
}
