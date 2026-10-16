//! Values across the boundary: elements both ways, and the core's errors as einheit_form's
//! exception types.

use std::sync::Arc;

use einheit::form::{BindError, Elem};
use pyo3::exceptions::{PyTypeError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

/// An element as Python holds it: a `str`, an `int`, or a tuple of elements.
pub(crate) fn elem_to_py<'py>(py: Python<'py>, elem: &Elem) -> PyResult<Bound<'py, PyAny>> {
    Ok(match elem {
        Elem::Text(s) => PyString::new(py, s).into_any(),
        Elem::Int(i) => i.into_pyobject(py)?.into_any(),
        Elem::Tuple(parts) => {
            let items = parts
                .iter()
                .map(|p| elem_to_py(py, p))
                .collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, items)?.into_any()
        }
    })
}

/// An element as JSON holds it: a tuple becomes a list, recursively.
pub(crate) fn elem_to_json<'py>(py: Python<'py>, elem: &Elem) -> PyResult<Bound<'py, PyAny>> {
    Ok(match elem {
        Elem::Tuple(parts) => {
            let items = parts
                .iter()
                .map(|p| elem_to_json(py, p))
                .collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any()
        }
        other => elem_to_py(py, other)?,
    })
}

/// A Python element, already read into the vocabulary by `einheit_form.data`.
pub(crate) fn elem_from_py(value: &Bound<'_, PyAny>) -> PyResult<Elem> {
    if let Ok(s) = value.cast::<PyString>() {
        return Ok(Elem::Text(Arc::from(s.to_str()?)));
    }
    if let Ok(t) = value.cast::<PyTuple>() {
        let parts = t
            .iter()
            .map(|p| elem_from_py(&p))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(Elem::Tuple(parts.into()));
    }
    if value.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err("a bool is not an element"));
    }
    value
        .extract::<i64>()
        .map(Elem::Int)
        .map_err(|_| PyTypeError::new_err(format!("{value} is not an element")))
}

/// An einheit_form exception class, by name.
fn error_class<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("einheit.form.errors")?.getattr(name)
}

/// A core error as the einheit_form exception a Python caller catches.
pub(crate) fn bind_error(py: Python<'_>, error: &BindError) -> PyErr {
    let (class, message) = match error {
        BindError::NameCollision(m) => ("NameCollisionError", m),
        BindError::TypeMismatch(m) => ("TypeMismatchError", m),
        BindError::Nonlinear(m) => ("NonlinearError", m),
        BindError::CostPortSign(m) => ("CostPortSignError", m),
        BindError::Model(m) => ("EinheitFormError", m),
        BindError::ZeroDivision(m) => return PyZeroDivisionError::new_err(m.clone()),
    };
    match error_class(py, class).and_then(|c| c.call1((message.clone(),))) {
        Ok(instance) => PyErr::from_value(instance),
        Err(e) => e,
    }
}

/// An artifact the core refuses, as einheit_form's `ArtifactError`.
pub(crate) fn artifact_error(py: Python<'_>, message: String) -> PyErr {
    match py
        .import("einheit.form.codec")
        .and_then(|m| m.getattr("ArtifactError"))
        .and_then(|c| c.call1((message.clone(),)))
    {
        Ok(instance) => PyErr::from_value(instance),
        Err(_) => PyValueError::new_err(message),
    }
}
