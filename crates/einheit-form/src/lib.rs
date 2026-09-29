//! # einheit-form — the Rust reader of the einheit_form artifact
//!
//! An einheit_form model is written once, with no instance data, as a DAG over a closed set of
//! node kinds; it is serialized to a canonical, fingerprinted file, and its data travels beside it
//! in a data file. This crate reads both without any frontend runtime and flattens them into an
//! einheit [`Lp`](einheit_lp::Lp) — integrality included — that `einheit-mip` solves.
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = einheit_form::Model::decode(&std::fs::read("flow.efm")?)?;
//! let data = einheit_form::Data::decode(&std::fs::read("flow.efd")?)?;
//! let flat = einheit_form::flatten(&model, &data)?;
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
//! - [`flatten`](mod@flatten) — the model read against its data, into columns and rows laid out
//!   exactly as the frontend lays them out.

pub mod cbor;
pub mod data;
pub mod flat_file;
pub mod flatten;
pub mod ir;

pub use data::{Data, Elem, Entry};
pub use flatten::{
    Column, FlatModel, FlattenError, Flattened, Indicator, Row, Selection, ToLpError, flatten,
    flatten_enforcing, flatten_with,
};
pub use ir::{ArtifactError, FORMAT_VERSION, Kind, Model};
