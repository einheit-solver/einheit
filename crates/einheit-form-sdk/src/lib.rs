//! **Write einheit_form's algorithms in Rust.** An oracle that solves a structure, a separator
//! that cuts a point off a structure's projection, or a pricer that generates a formulation's
//! columns is an item of a plugin, built with [`einheit_plugin_sdk::Plugin`] and exported with
//! [`einheit_plugin_sdk::export_plugin!`] like any other; this crate adds the three kinds
//! ([`FormItems`]) and turns their traits into the function tables of [`einheit_form_abi`]. A
//! plugin author writes no `unsafe` code, and never sees the CBOR the calls carry.
//!
//! A knapsack heuristic as an oracle, in outline:
//!
//! ```
//! use einheit_form_sdk::{FormItems, Oracle, OracleRequest, OracleResponse, PortValues};
//! use einheit_plugin_sdk::{Error, Plugin};
//!
//! /// Takes items by value per weight while they fit.
//! struct Greedy;
//!
//! impl Oracle for Greedy {
//!     fn solve(&self, request: &OracleRequest) -> Result<OracleResponse, Error> {
//!         let items = request.inputs.set("items")?;
//!         # let _ = items;
//!         let ports = PortValues::new(); // every port's value, `take` and the cost port
//!         Ok(OracleResponse::optimal(ports))
//!     }
//! }
//!
//! fn plugin() -> Plugin {
//!     Plugin::new("packing", "0.1.0").form_oracle("greedy", false, |_| Ok(Greedy))
//! }
//! einheit_plugin_sdk::export_plugin!(plugin);
//! ```
//!
//! A model then names it as `packing.greedy`, with a version requirement on the plugin's version
//! if it wants one (`packing.greedy@>=0.1`). An oracle that is not einheit's own is never taken as
//! a proof: its optimal answer, checked against the structure's formulation, is a feasible point.

#![warn(missing_docs)]

pub mod cbor;
mod export;
pub mod payload;
mod types;

pub use einheit_form_abi as abi;
use einheit_plugin_sdk::{Config, Error, Plugin};
pub use types::{
    Cut, Elem, InputValue, Inputs, OracleRequest, OracleResponse, OracleStatus, PortBounds,
    PortValues, PricingRequest, PricingResponse, RowDuals, SeparationRequest,
};

/// Solves one structure given its inputs and the bounds of its ports. One per solve, called from
/// any thread.
pub trait Oracle: Send + Sync + 'static {
    /// Solve one structure: every port's value at an optimum, cost ports included, or why not.
    ///
    /// # Errors
    /// The solve reports the error and degrades to the structure's formulations.
    fn solve(&self, request: &OracleRequest) -> Result<OracleResponse, Error>;
}

/// Writes inequalities over a structure's ports, valid for every point of its projection, that
/// cut off a point. One per solve, called from any thread.
pub trait Separator: Send + Sync + 'static {
    /// The inequalities `request.point` violates.
    ///
    /// # Errors
    /// The solve reports the error and stops.
    fn separate(&self, request: &SeparationRequest) -> Result<Vec<Cut>, Error>;
}

/// Generates the columns of one formulation from the duals of its linear relaxation. One per
/// solve, called from any thread.
pub trait Pricer: Send + Sync + 'static {
    /// New members for the formulation's local sets that improve the relaxation; none when none
    /// does.
    ///
    /// # Errors
    /// The solve reports the error and stops.
    fn price(&self, request: &PricingRequest) -> Result<PricingResponse, Error>;
}

/// The three kinds of einheit_form's algorithms, as items of a [`Plugin`]. Each `create` builds the
/// item from its settings each time a solve selects it; a setting added after the item belongs to
/// it.
pub trait FormItems: Sized {
    /// Add an oracle named `name`. `exact` declares its optimal answers proven optima; einheit
    /// takes that as a proof only from its own items.
    #[must_use]
    fn form_oracle<O: Oracle>(
        self,
        name: &str,
        exact: bool,
        create: impl Fn(&Config) -> Result<O, Error> + Send + Sync + 'static,
    ) -> Self;

    /// Add a separator named `name`.
    #[must_use]
    fn form_separator<S: Separator>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<S, Error> + Send + Sync + 'static,
    ) -> Self;

    /// Add a pricer named `name`.
    #[must_use]
    fn form_pricer<P: Pricer>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<P, Error> + Send + Sync + 'static,
    ) -> Self;
}

impl FormItems for Plugin {
    fn form_oracle<O: Oracle>(
        self,
        name: &str,
        exact: bool,
        create: impl Fn(&Config) -> Result<O, Error> + Send + Sync + 'static,
    ) -> Self {
        export::oracle(
            self,
            name,
            exact,
            Box::new(move |c| create(c).map(|o| Box::new(o) as _)),
        )
    }

    fn form_separator<S: Separator>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<S, Error> + Send + Sync + 'static,
    ) -> Self {
        export::separator(
            self,
            name,
            Box::new(move |c| create(c).map(|s| Box::new(s) as _)),
        )
    }

    fn form_pricer<P: Pricer>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<P, Error> + Send + Sync + 'static,
    ) -> Self {
        export::pricer(
            self,
            name,
            Box::new(move |c| create(c).map(|p| Box::new(p) as _)),
        )
    }
}

type Factory<T> = Box<dyn Fn(&Config) -> Result<Box<T>, Error> + Send + Sync>;
