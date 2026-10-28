//! What an algorithm exchanges with einheit: a structure instance's inputs, its ports' bounds or
//! values, the duals of a formulation's rows, and the answers.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// A set element: a text or integer key, or a tuple with one component per product axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Elem {
    /// A text key.
    Text(Arc<str>),
    /// An integer key.
    Int(i64),
    /// A member of a product set; the unit set's one member is the empty tuple.
    Tuple(Arc<[Elem]>),
}

impl Elem {
    /// The unit set's member, `()`.
    #[must_use]
    pub fn unit() -> Elem {
        Elem::Tuple(Arc::from(Vec::new()))
    }

    /// Whether this is the empty tuple `()`.
    #[must_use]
    pub fn is_unit(&self) -> bool {
        matches!(self, Elem::Tuple(parts) if parts.is_empty())
    }
}

impl fmt::Display for Elem {
    /// The key text inside a flat row or column name: `x[u,v]`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Elem::Text(s) => f.write_str(s),
            Elem::Int(i) => write!(f, "{i}"),
            Elem::Tuple(parts) => {
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{part}")?;
                }
                Ok(())
            }
        }
    }
}

/// What an algorithm receives for one of its instance's inputs.
#[derive(Debug, Clone, PartialEq)]
pub enum InputValue {
    /// A set input: its members.
    Set(Vec<Elem>),
    /// A parameter input: its table over its index set, defaults applied.
    Table(Vec<(Elem, f64)>),
    /// A scalar input (or a scalar parameter): its value, if it has one.
    Number(Option<f64>),
}

/// Port name → key → `(lower bound, upper bound)`.
pub type PortBounds = HashMap<String, HashMap<Elem, (f64, f64)>>;
/// Port name → key → value.
pub type PortValues = HashMap<String, HashMap<Elem, f64>>;
/// Row family (the constraint's name inside the formulation) → key → dual.
pub type RowDuals = HashMap<String, HashMap<Elem, f64>>;

/// A structure instance's input data by input name, as bind read it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Inputs(pub HashMap<String, InputValue>);

impl Inputs {
    /// Set input `name`'s members.
    ///
    /// # Errors
    /// When the instance has no set input `name`.
    pub fn set(&self, name: &str) -> Result<&[Elem], String> {
        match self.0.get(name) {
            Some(InputValue::Set(members)) => Ok(members),
            _ => Err(format!("the structure has no set input {name}")),
        }
    }

    /// Parameter input `name`'s table over its index set.
    ///
    /// # Errors
    /// When the instance has no parameter input `name`.
    pub fn table(&self, name: &str) -> Result<HashMap<&Elem, f64>, String> {
        match self.0.get(name) {
            Some(InputValue::Table(entries)) => Ok(entries.iter().map(|(k, v)| (k, *v)).collect()),
            _ => Err(format!("the structure has no parameter input {name}")),
        }
    }

    /// Scalar input `name`'s value.
    ///
    /// # Errors
    /// When the instance has no scalar input `name`, or it has no value.
    pub fn scalar(&self, name: &str) -> Result<f64, String> {
        match self.0.get(name) {
            Some(InputValue::Number(Some(v))) => Ok(*v),
            _ => Err(format!(
                "the structure has no value for scalar input {name}"
            )),
        }
    }
}

/// Solve one structure: its inputs' data and the bounds its ports must respect.
#[derive(Debug, Clone)]
pub struct OracleRequest {
    /// The structure's name.
    pub structure: String,
    /// Its inputs.
    pub inputs: Inputs,
    /// The bounds of every port, by key.
    pub ports: PortBounds,
}

/// How an oracle answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OracleStatus {
    /// Port values for an optimum (a proven one when the oracle is exact).
    Optimal,
    /// No point respects the bounds.
    Infeasible,
    /// The oracle does not apply to this instance.
    Inapplicable,
}

impl OracleStatus {
    /// The status as the model's solve log names it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            OracleStatus::Optimal => "optimal",
            OracleStatus::Infeasible => "infeasible",
            OracleStatus::Inapplicable => "inapplicable",
        }
    }
}

/// An oracle's answer: every port's value, cost ports included, when optimal.
#[derive(Debug, Clone)]
pub struct OracleResponse {
    /// How it answered.
    pub status: OracleStatus,
    /// The port values.
    pub ports: PortValues,
    /// Why, for an answer that is not optimal.
    pub message: String,
}

impl OracleResponse {
    /// An optimum: every port's value.
    #[must_use]
    pub fn optimal(ports: PortValues) -> Self {
        OracleResponse {
            status: OracleStatus::Optimal,
            ports,
            message: String::new(),
        }
    }

    /// No point respects the bounds, and why.
    #[must_use]
    pub fn infeasible(message: &str) -> Self {
        OracleResponse {
            status: OracleStatus::Infeasible,
            ports: PortValues::new(),
            message: message.to_owned(),
        }
    }

    /// The oracle does not apply to this instance, and why.
    #[must_use]
    pub fn inapplicable(message: &str) -> Self {
        OracleResponse {
            status: OracleStatus::Inapplicable,
            ports: PortValues::new(),
            message: message.to_owned(),
        }
    }
}

/// `lo ≤ Σ coef · port[key] ≤ hi`, valid for every point of the structure's projection.
#[derive(Debug, Clone, PartialEq)]
pub struct Cut {
    /// `(port, key, coefficient)`.
    pub coeffs: Vec<(String, Elem, f64)>,
    /// Lower side (may be `-inf`).
    pub lo: f64,
    /// Upper side (may be `inf`).
    pub hi: f64,
}

impl Cut {
    /// How far `point` violates the cut; 0 when it holds.
    #[must_use]
    pub fn violation(&self, point: &PortValues) -> f64 {
        let activity: f64 = self
            .coeffs
            .iter()
            .map(|(port, key, coef)| {
                coef * point
                    .get(port)
                    .and_then(|values| values.get(key))
                    .copied()
                    .unwrap_or(0.0)
            })
            .sum();
        (self.lo - activity).max(activity - self.hi).max(0.0)
    }
}

/// Separate a point: the structure's inputs and the port values to cut off.
#[derive(Debug, Clone)]
pub struct SeparationRequest {
    /// The structure's name.
    pub structure: String,
    /// Its inputs.
    pub inputs: Inputs,
    /// The point, by port and key.
    pub point: PortValues,
}

/// Price one formulation's columns.
///
/// The duals are those of the relaxation written as a **minimization**. A generated column enters
/// no objective and starts at zero with no upper bound, so it improves the relaxation exactly
/// when `Σ coef · dual > 0` over the rows it appears in.
#[derive(Debug, Clone)]
pub struct PricingRequest {
    /// The structure's name.
    pub structure: String,
    /// Its inputs.
    pub inputs: Inputs,
    /// The duals of the formulation's rows, by family (its name inside the formulation) and key.
    pub duals: RowDuals,
    /// Local set name (inside the formulation) → its members so far.
    pub members: HashMap<String, Vec<Elem>>,
}

/// New members for the formulation's local sets, by name, in the order found; none means none
/// improves.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PricingResponse {
    /// `(local set, new members)`.
    pub members: Vec<(String, Vec<Elem>)>,
}
