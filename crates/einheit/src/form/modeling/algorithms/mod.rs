//! Algorithms for structures — oracles, separators and pricers — and the registry that names
//! them.
//!
//! A structure's algorithm realizations are **references** in the model (`AlgorithmRef(id,
//! role)`), resolved here by string when a model is solved. An unresolvable reference is never an
//! error: the structure's formulations stand in, so the model still solves.
//!
//! - An **oracle** receives the structure's bound inputs and its port bounds and returns port
//!   values satisfying the structure (cost ports included), or says it is infeasible or not
//!   applicable. Nothing it returns is trusted: the solve checks every answer against the
//!   structure's default formulation before using it.
//! - A **separator** receives the inputs and a point (port values) and returns inequalities over
//!   the ports, valid for the structure's projection.
//! - A **pricer** receives the inputs and the duals of one formulation's rows in its linear
//!   relaxation, and returns new members for the formulation's local sets.
//!
//! Every algorithm is an item of the plugin registry, of one of the three kinds `einheit-form-abi`
//! defines, and is called through its kind's C function table, einheit's own included: the nine
//! built-ins ([`builtin`]) are items of the plugin `einheit`, written with `einheit-form-sdk`, and
//! a model names one as `einheit.<name>`; a loaded plugin's is `<plugin>.<item>`, and its version
//! is its plugin's. The [`Registry`] resolves a reference to a handle behind the traits below,
//! which carry what the solve log records besides the call.

pub mod builtin;
mod registry;
mod table;

pub use einheit_plugin_sdk::form::{
    Cut, Inputs, OracleRequest, OracleResponse, OracleStatus, PortBounds, PortValues,
    PricingRequest, PricingResponse, RowDuals, SeparationRequest,
};
pub use registry::{Algorithm, Registry, Release, check_requirement, satisfies, split_spec};

/// An oracle resolved by name: solves a structure given its port bounds.
pub trait Oracle: Send + Sync {
    /// Its id, e.g. `einheit.knapsack_dp`: `einheit.<name>` for einheit's own, `<plugin>.<item>`
    /// for a plugin's.
    fn id(&self) -> &str;
    /// Its version: its plugin's.
    fn version(&self) -> &str;
    /// Whether its table declares an optimal answer a proven optimum (else a validated feasible
    /// point). The solve trusts it only from einheit's own.
    fn exact(&self) -> bool;
    /// Solve one structure.
    ///
    /// # Errors
    /// When the algorithm fails; the solve degrades to the formulations, as for an inapplicable
    /// answer.
    fn solve(&self, request: &OracleRequest) -> Result<OracleResponse, String>;
}

/// A separator resolved by name: returns valid inequalities over a structure's ports.
pub trait Separator: Send + Sync {
    /// Its id.
    fn id(&self) -> &str;
    /// Its version.
    fn version(&self) -> &str;
    /// The inequalities `request.point` violates, or any valid ones.
    ///
    /// # Errors
    /// When the algorithm fails.
    fn separate(&self, request: &SeparationRequest) -> Result<Vec<Cut>, String>;
}

/// A pricer resolved by name: generates the columns of one formulation.
pub trait Pricer: Send + Sync {
    /// Its id.
    fn id(&self) -> &str;
    /// Its version.
    fn version(&self) -> &str;
    /// New members that improve the relaxation.
    ///
    /// # Errors
    /// When the algorithm fails.
    fn price(&self, request: &PricingRequest) -> Result<PricingResponse, String>;
}
