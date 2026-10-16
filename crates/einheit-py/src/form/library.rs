//! The structure library from Python: each structure's template file and the attribute names of
//! the algorithms it names, and its sampler. `einheit_form.library` builds a Python class over
//! each template, which a user subclasses and attaches as any other structure.

use einheit::form::library::{self, Rng, SampleValue};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList};

use crate::form::convert::elem_to_py;

/// A library error — a structure or sampler asked for something it does not take — as
/// einheit_form's `SchemaError`.
fn value_error(e: impl std::fmt::Display) -> PyErr {
    let message = e.to_string();
    Python::attach(|py| {
        match py
            .import("einheit.form.errors")
            .and_then(|m| m.getattr("SchemaError"))
            .and_then(|c| c.call1((message.clone(),)))
        {
            Ok(instance) => PyErr::from_value(instance),
            Err(_) => PyValueError::new_err(message),
        }
    })
}

/// Every structure of the library: `(name, reference attribute names)`, in the package's order.
#[pyfunction]
pub(crate) fn library_structures() -> PyResult<Vec<(String, Vec<String>)>> {
    library::NAMES
        .iter()
        .map(|&name| {
            let built = library::structure(name).map_err(value_error)?;
            Ok((name.to_owned(), built.references.clone()))
        })
        .collect()
}

/// The library structure `name`'s own file, its header naming `producer`.
#[pyfunction]
pub(crate) fn library_template<'py>(
    py: Python<'py>,
    name: &str,
    producer: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let built = library::structure(name).map_err(value_error)?;
    Ok(PyBytes::new(py, &built.template.to_bytes(producer)))
}

/// A number as Python reads sampled data: an `int` when it is whole and finite.
fn number<'py>(py: Python<'py>, v: f64) -> PyResult<Bound<'py, PyAny>> {
    #[allow(clippy::cast_possible_truncation)]
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 9.0e15 {
        Ok(PyInt::new(py, v as i64).into_any())
    } else {
        Ok(PyFloat::new(py, v).into_any())
    }
}

/// A sampled instance of the library structure `name`, drawn from `seed`: input name → a list
/// of members, a dict of entries, or a number. `options` are the structure's sampler options.
#[pyfunction]
pub(crate) fn library_sample<'py>(
    py: Python<'py>,
    name: &str,
    seed: u64,
    options: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut given: Vec<(String, f64)> = Vec::new();
    for (key, value) in options.iter() {
        let key: String = key.extract()?;
        let v = if value.is_instance_of::<PyBool>() {
            if value.extract::<bool>()? { 1.0 } else { 0.0 }
        } else {
            value.extract::<f64>()?
        };
        given.push((key, v));
    }
    let borrowed: Vec<(&str, f64)> = given.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let sample = library::sample(name, &mut Rng::new(seed), &borrowed).map_err(value_error)?;
    let out = PyDict::new(py);
    for (input, value) in &sample {
        let v: Bound<'py, PyAny> = match value {
            SampleValue::Set(members) => {
                let list = PyList::empty(py);
                for m in members {
                    list.append(elem_to_py(py, m)?)?;
                }
                list.into_any()
            }
            SampleValue::Table(entries) => {
                let dict = PyDict::new(py);
                for (k, v) in entries {
                    dict.set_item(elem_to_py(py, k)?, number(py, *v)?)?;
                }
                dict.into_any()
            }
            SampleValue::Scalar(v) => number(py, *v)?,
        };
        out.set_item(input, v)?;
    }
    Ok(out)
}
