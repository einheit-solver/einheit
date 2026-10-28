//! `einheit.form._core` — the native half of the `einheit.form` Python package, built into the
//! `einheit._einheit` extension module.
//!
//! The modeling layer is `einheit::form` (the einheit-form crate, which einheit re-exports and
//! solves); this module is how the Python package reaches it:
//!
//! - `Model` — a model file decoded by the core: its data leaves, its demand, and bind, which
//!   answers with a `DataGapReport` and, when the data binds, the flat model;
//! - `Graph` — the arena Python builds every model in, which `einheit.form.graph.Graph`
//!   subclasses with handles; `cbor_dumps` / `cbor_loads`, `encode_data` and `data_json` — the
//!   files' encoders;
//! - `Model.problem` — a model bound for a solver, the `Problem` `einheit.solve` solves with its
//!   loops; `Model.solve_structure` and `Model.verify` — one structure's oracles, and the
//!   projection-contract harness, on einheit in process;
//! - `load_plugin` — a plugin library whose algorithms every later solve can name;
//! - `library_structures`, `library_template` and `library_sample` — the structure library,
//!   written in the core, and its samplers.

mod convert;
mod graph;
mod library;
mod model;
mod plugins;
mod report;

use pyo3::prelude::*;

/// Fill `m`, the module Python imports as `einheit.form._core`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("FORMAT_VERSION", einheit::form::FORMAT_VERSION)?;
    m.add(
        "KINDS",
        einheit::form::Kind::ALL
            .map(einheit::form::Kind::name)
            .to_vec(),
    )?;
    m.add_class::<model::Model>()?;
    m.add_class::<model::Problem>()?;
    m.add_class::<graph::Graph>()?;
    m.add_function(wrap_pyfunction!(graph::cbor_dumps, m)?)?;
    m.add_function(wrap_pyfunction!(graph::cbor_loads, m)?)?;
    m.add_function(wrap_pyfunction!(graph::encode_data, m)?)?;
    m.add_function(wrap_pyfunction!(graph::data_json, m)?)?;
    m.add_function(wrap_pyfunction!(library::library_structures, m)?)?;
    m.add_function(wrap_pyfunction!(library::library_template, m)?)?;
    m.add_function(wrap_pyfunction!(library::library_sample, m)?)?;
    m.add_function(wrap_pyfunction!(model::algorithms, m)?)?;
    m.add_function(wrap_pyfunction!(model::check_requirement, m)?)?;
    m.add_function(wrap_pyfunction!(plugins::load_plugin, m)?)?;
    m.add_function(wrap_pyfunction!(plugins::loaded_plugins, m)?)?;
    m.add_function(wrap_pyfunction!(model::solve_flat_model, m)?)?;
    m.add_class::<report::DataGapReport>()?;
    m.add_class::<report::MembershipViolation>()?;
    m.add_class::<report::DtypeViolation>()?;
    m.add_class::<report::DataDemand>()?;
    m.add_class::<report::SetDemand>()?;
    m.add_class::<report::ParamDemand>()?;
    m.add_class::<report::Obligation>()?;
    Ok(())
}
