//! # einheit-form — the einheit_form modeling layer
//!
//! An einheit_form model is written once, with no instance data, as a DAG over a closed set of
//! node kinds; it is serialized to a canonical, fingerprinted file, and its data travels beside it
//! in a data file. This crate builds and reads models, binds them to data, picks a formulation per
//! structure instance and flattens the result into an einheit model, integrality and indicators
//! included. It holds no solver: `einheit::form` binds a model for a solver
//! ([`Problem`]) and `einheit::solve` solves it.
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = einheit::form::Model::decode(&std::fs::read("flow.efm")?)?;
//! let data = einheit::form::Data::decode(&std::fs::read("flow.efd")?)?;
//! let flat = einheit::form::flatten(&model, &data)?;
//! let lp = flat.to_lp("flow")?;
//! # let _ = lp;
//! # Ok(())
//! # }
//! ```
//!
//! - [`cbor`] — the deterministic CBOR the files are written in, decoded strictly.
//! - [`ir`] — the model file: the closed kind set, the node arena, the validation that makes the
//!   fingerprint mean "this model".
//! - [`data`] — the data file.
//! - [`graph`] — the hash-consed DAG models are built in: interning, binders, hygiene, the
//!   canonical order and the encoder; [`builder`] — a model built in Rust as a Python program
//!   builds one; [`twin`] — the files' JSON twins.
//! - [`bind`](mod@bind) — the model read against a frontend's data: the [`DataGapReport`] and,
//!   when it has no gap, the flat model, through [`select`]ion, the evaluator and [`demand`].
//! - [`flatten`](mod@flatten) — the flat model's types, and the model flattened against a data
//!   file.
//! - [`problem`] — a model bound for a solver: the [`Problem`] with its [`SolverRequest`], and
//!   [`instance`] — one picked structure instance's ports, inputs and cuts, as a solver reads them.
//! - [`algorithms`] — oracles, separators and pricers for structures, and the registry that
//!   names them.

pub mod algorithms;
pub mod bind;
pub mod builder;
pub use einheit_plugin_sdk::form::cbor;
pub mod data;
pub mod demand;
mod eval;
pub mod flatten;
pub mod gaps;
pub mod graph;
pub mod instance;
pub mod ir;
pub mod library;
pub mod problem;
pub mod select;
pub mod structure;
pub mod twin;

pub use bind::{
    BindError, Bound, Input, InputValue, Leaf, Options, ParamData, SetData, leaves, py_repr,
};
pub use builder::{BuildError, Builder};
pub use data::{Data, Elem, Entry, encode_data};
pub use demand::{DataDemand, Obligation, ParamDemand, SetDemand, analyze_demand};
pub use flatten::{
    Column, FlatModel, FlattenError, Flattened, Indicator, ObjectiveLevel, Row, Selection,
    ToLpError, flatten, flatten_enforcing, flatten_with, read_data,
};
pub use gaps::{BindMode, DataGapReport, DtypeViolation, MembershipKind, MembershipViolation};
pub use graph::{Graph, GraphError};
pub use ir::{ArtifactError, FORMAT_VERSION, Kind, Model};
pub use problem::{
    AlgorithmUse, Capabilities, Instance, Problem, ProblemError, SolverRequest, Value,
};
pub use select::{Pick, Resolved};
