//! The model graph as a Python class, and the files' encoders: Python builds every model in a
//! [`Graph`] of the core, through `einheit_form.graph.Graph`, which subclasses it with handles.
//!
//! An attribute value crosses as its Python type: a `bool` is never an `int` and an `int` never a
//! `float`, so `True`, `1` and `1.0` intern to three nodes, as they must.

use std::collections::HashMap;

use einheit::form::cbor::{self, Value};
use einheit::form::graph::{Graph as CoreGraph, GraphError};
use einheit::form::ir::{Atom, Attr, Kind};
use einheit::form::{Elem, twin};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyMapping, PySet, PyString, PyTuple,
};

use crate::form::convert::{artifact_error, elem_from_py};

fn error(py: Python<'_>, module: &str, class: &str, message: String) -> PyErr {
    match py
        .import(module)
        .and_then(|m| m.getattr(class))
        .and_then(|c| c.call1((message.clone(),)))
    {
        Ok(instance) => PyErr::from_value(instance),
        Err(e) => e,
    }
}

fn graph_error(py: Python<'_>, e: GraphError) -> PyErr {
    match e {
        GraphError::Schema(m) => error(py, "einheit.form.errors", "SchemaError", m),
        GraphError::Hygiene(m) => error(py, "einheit.form.errors", "BinderHygieneError", m),
    }
}

fn schema(py: Python<'_>, message: impl Into<String>) -> PyErr {
    graph_error(py, GraphError::Schema(message.into()))
}

fn cbor_error(py: Python<'_>, message: impl Into<String>) -> PyErr {
    error(py, "einheit.form.cbor", "CborError", message.into())
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .name()
        .map_or_else(|_| "object".to_owned(), |n| n.to_string())
}

/// A Python attribute value in the IR's vocabulary.
fn attr_from_py(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Attr> {
    if value.is_instance_of::<PyBool>() {
        return Ok(Attr::Bool(value.extract()?));
    }
    if value.is_instance_of::<PyInt>() {
        return value.extract::<i64>().map(Attr::Int).map_err(|_| {
            schema(
                py,
                format!("attribute integer {value} does not fit 64 bits"),
            )
        });
    }
    if value.is_instance_of::<PyFloat>() {
        let f: f64 = value.extract()?;
        if f.is_nan() {
            return Err(schema(
                py,
                "an attribute cannot be NaN — it equals nothing, not even itself",
            ));
        }
        return Ok(Attr::Float(f));
    }
    if let Ok(s) = value.cast::<PyString>() {
        return Ok(Attr::Text(s.to_str()?.to_owned()));
    }
    if let Ok(items) = value.cast::<PyTuple>() {
        let mut atoms = Vec::with_capacity(items.len());
        for item in items.iter() {
            if item.is_instance_of::<PyBool>() {
                return Err(schema(
                    py,
                    "a tuple attribute holds text and integers, not a bool",
                ));
            }
            if let Ok(s) = item.cast::<PyString>() {
                atoms.push(Atom::Text(s.to_str()?.to_owned()));
            } else if item.is_instance_of::<PyInt>() {
                atoms.push(Atom::Int(item.extract()?));
            } else {
                return Err(schema(
                    py,
                    format!(
                        "a tuple attribute holds text and integers, not {}",
                        type_name(&item)
                    ),
                ));
            }
        }
        return Ok(Attr::Tuple(atoms));
    }
    Err(schema(
        py,
        format!(
            "attribute values must be str/int/float/bool or a tuple of them, got {} — anything \
             with semantics belongs in a child node, never in an attribute",
            type_name(value)
        ),
    ))
}

fn attr_to_py<'py>(py: Python<'py>, value: &Attr) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Attr::Text(s) => PyString::new(py, s).into_any(),
        Attr::Int(i) => i.into_pyobject(py)?.into_any(),
        Attr::Float(f) => PyFloat::new(py, *f).into_any(),
        Attr::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Attr::Tuple(atoms) => {
            let items = atoms
                .iter()
                .map(|a| match a {
                    Atom::Text(s) => Ok(PyString::new(py, s).into_any()),
                    Atom::Int(i) => Ok(i.into_pyobject(py)?.into_any()),
                })
                .collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, items)?.into_any()
        }
    })
}

fn ids(values: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    values
        .try_iter()?
        .map(|v| v.and_then(|v| v.extract::<u32>()))
        .collect()
}

fn id_map(map: &Bound<'_, PyAny>) -> PyResult<HashMap<u32, u32>> {
    let mut out = HashMap::new();
    for item in map.cast::<PyMapping>()?.items()?.iter() {
        let (k, v): (u32, u32) = item.extract()?;
        out.insert(k, v);
    }
    Ok(out)
}

/// The core's model graph: the arena every einheit_form model is interned in.
#[pyclass(subclass, module = "einheit.form._core")]
#[derive(Default)]
pub(crate) struct Graph {
    pub(crate) inner: CoreGraph,
}

impl Graph {
    fn check(&self, py: Python<'_>, id: u32) -> PyResult<()> {
        if (id as usize) < self.inner.len() {
            Ok(())
        } else {
            Err(schema(py, format!("{id} is not a node of this graph")))
        }
    }
}

#[pymethods]
impl Graph {
    #[new]
    fn new() -> Self {
        Graph::default()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// The id of the node `(kind, children, attrs)`, created only when it is new.
    fn _intern(
        &mut self,
        py: Python<'_>,
        kind: &str,
        children: &Bound<'_, PyAny>,
        attrs: &Bound<'_, PyAny>,
    ) -> PyResult<u32> {
        let Some(kind) = Kind::from_name(kind) else {
            return Err(schema(py, format!("{kind} is not a node kind")));
        };
        let children = ids(children)?;
        let mut parsed = Vec::new();
        if !attrs.is_none() {
            for item in attrs.cast::<PyMapping>()?.items()?.iter() {
                let (name, value): (String, Bound<'_, PyAny>) = item.extract()?;
                parsed.push((name, attr_from_py(py, &value)?));
            }
        }
        self.inner
            .intern(kind, &children, parsed)
            .map_err(|e| graph_error(py, e))
    }

    /// Node `id` as `(kind, children, attrs)`, its attributes sorted by name.
    fn _raw<'py>(
        &self,
        py: Python<'py>,
        id: u32,
    ) -> PyResult<(&'static str, Bound<'py, PyTuple>, Bound<'py, PyTuple>)> {
        self.check(py, id)?;
        let children = PyTuple::new(py, self.inner.children(id))?;
        let attrs = self
            .inner
            .attrs(id)
            .iter()
            .map(|(n, v)| PyTuple::new(py, [PyString::new(py, n).into_any(), attr_to_py(py, v)?]))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((
            self.inner.kind(id).name(),
            children,
            PyTuple::new(py, attrs)?,
        ))
    }

    /// An identity for a new free binder symbol.
    fn fresh_uid(&mut self) -> i64 {
        self.inner.fresh_uid()
    }

    /// The open occurrence of binder symbol `uid`.
    fn _free_sym(&mut self, uid: i64) -> u32 {
        self.inner.free_sym(uid)
    }

    /// The occurrence bound by the `debruijn`-th enclosing binder.
    fn _bound_sym(&mut self, debruijn: i64) -> u32 {
        self.inner.bound_sym(debruijn)
    }

    /// `body` closed over free symbol `uid`.
    fn _abstract(&mut self, py: Python<'_>, body: u32, uid: i64) -> PyResult<u32> {
        self.check(py, body)?;
        Ok(self.inner.abstract_over(body, uid))
    }

    /// Every node reachable from `roots`, in canonical post-order.
    fn _reachable(&self, py: Python<'_>, roots: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
        let roots = ids(roots)?;
        for &r in &roots {
            self.check(py, r)?;
        }
        Ok(self.inner.reachable(&roots))
    }

    /// Refuse an open or dangling binder occurrence under `roots`.
    fn _check_hygiene(&self, py: Python<'_>, roots: &Bound<'_, PyAny>) -> PyResult<()> {
        let roots = ids(roots)?;
        self.inner
            .check_hygiene(&roots)
            .map_err(|e| graph_error(py, e))
    }

    /// The uids of every open binder symbol under `roots`.
    fn _free_symbols<'py>(
        &self,
        py: Python<'py>,
        roots: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PySet>> {
        let roots = ids(roots)?;
        PySet::new(py, self.inner.free_symbols(&roots))
    }

    /// The canonical body of the sub-DAG under `roots`.
    fn _encode_body<'py>(
        &self,
        py: Python<'py>,
        roots: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.inner.encode_body(&ids(roots)?)))
    }

    /// The SHA-256 (hex) of the canonical body under `roots`.
    fn _fingerprint(&self, roots: &Bound<'_, PyAny>) -> PyResult<String> {
        Ok(self.inner.fingerprint(&ids(roots)?))
    }

    /// The model file of the sub-DAG under `roots`.
    fn _encode_model<'py>(
        &self,
        py: Python<'py>,
        roots: &Bound<'_, PyAny>,
        producer: &str,
    ) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(
            py,
            &self.inner.encode_model(&ids(roots)?, producer),
        ))
    }

    /// The JSON twin of the model file of the sub-DAG under `roots`.
    fn _model_json(&self, roots: &Bound<'_, PyAny>, producer: &str) -> PyResult<String> {
        Ok(twin::model_json(&self.inner, &ids(roots)?, producer))
    }

    /// Read a model file into this empty graph; returns its roots.
    fn _load(&mut self, py: Python<'_>, data: &[u8]) -> PyResult<Vec<u32>> {
        if !self.inner.is_empty() {
            return Err(schema(py, "a model file loads into an empty graph"));
        }
        let (graph, roots) =
            CoreGraph::decode(data).map_err(|e| artifact_error(py, e.to_string()))?;
        self.inner = graph;
        Ok(roots)
    }

    /// Copy the sub-DAG under `roots` from `source` into this graph for instance `instance`.
    #[allow(clippy::too_many_arguments)]
    fn _splice(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        source: &Bound<'_, Graph>,
        roots: &Bound<'_, PyAny>,
        instance: &str,
        replace: &Bound<'_, PyAny>,
        inline: &Bound<'_, PyAny>,
        substitute: &Bound<'_, PyAny>,
    ) -> PyResult<HashMap<u32, u32>> {
        let roots = ids(roots)?;
        let (replace, inline, substitute) =
            (id_map(replace)?, id_map(inline)?, id_map(substitute)?);
        let source_graph = if slf.is(source) {
            slf.borrow().inner.clone()
        } else {
            source.borrow().inner.clone()
        };
        slf.borrow_mut()
            .inner
            .splice(
                &source_graph,
                &roots,
                instance,
                &replace,
                &inline,
                &substitute,
            )
            .map_err(|e| graph_error(py, e))
    }
}

// ---------------------------------------------------------------------- CBOR for Python -----

fn value_from_py(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    tagged: &Bound<'_, PyAny>,
) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(value.extract()?));
    }
    if value.is_instance_of::<PyInt>() {
        return value
            .extract::<i64>()
            .map(Value::Int)
            .map_err(|_| cbor_error(py, format!("integer {value} does not fit 64 bits")));
    }
    if value.is_instance_of::<PyFloat>() {
        let f: f64 = value.extract()?;
        if f.is_nan() {
            return Err(cbor_error(py, "NaN has no place in the artifact"));
        }
        return Ok(Value::Float(f));
    }
    if let Ok(s) = value.cast::<PyString>() {
        return Ok(Value::Text(s.to_str()?.to_owned()));
    }
    if let Ok(b) = value.cast::<PyBytes>() {
        return Ok(Value::Bytes(b.as_bytes().to_vec()));
    }
    if value.is_instance(tagged)? {
        let tag: u64 = value.getattr("tag")?.extract()?;
        let inner = value_from_py(py, &value.getattr("value")?, tagged)?;
        return Ok(Value::Tag(tag, Box::new(inner)));
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        return Ok(Value::Array(
            value
                .try_iter()?
                .map(|v| value_from_py(py, &v?, tagged))
                .collect::<PyResult<_>>()?,
        ));
    }
    if let Ok(map) = value.cast::<PyMapping>() {
        let mut entries: Vec<(Vec<u8>, Value, Value)> = Vec::new();
        for item in map.items()?.iter() {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item.extract()?;
            let key = value_from_py(py, &k, tagged)?;
            let mut encoded = Vec::new();
            cbor::encode(&key, &mut encoded);
            entries.push((encoded, key, value_from_py(py, &v, tagged)?));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        if entries.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(cbor_error(py, "a map has two keys with the same encoding"));
        }
        return Ok(Value::Map(
            entries.into_iter().map(|(_, k, v)| (k, v)).collect(),
        ));
    }
    Err(cbor_error(
        py,
        format!(
            "{} is outside the artifact's CBOR vocabulary",
            type_name(value)
        ),
    ))
}

fn value_to_py<'py>(
    py: Python<'py>,
    value: &Value,
    as_key: bool,
    tagged: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        Value::Bytes(b) => PyBytes::new(py, b).into_any(),
        Value::Text(s) => PyString::new(py, s).into_any(),
        Value::Array(items) => {
            let items = items
                .iter()
                .map(|v| value_to_py(py, v, as_key, tagged))
                .collect::<PyResult<Vec<_>>>()?;
            if as_key {
                PyTuple::new(py, items)?.into_any()
            } else {
                PyList::new(py, items)?.into_any()
            }
        }
        Value::Map(entries) => {
            let dict = PyDict::new(py);
            for (k, v) in entries {
                dict.set_item(
                    value_to_py(py, k, true, tagged)?,
                    value_to_py(py, v, as_key, tagged)?,
                )?;
            }
            dict.into_any()
        }
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Null => py.None().into_bound(py),
        Value::Float(f) => PyFloat::new(py, *f).into_any(),
        Value::Tag(tag, inner) => tagged.call1((*tag, value_to_py(py, inner, as_key, tagged)?))?,
    })
}

/// The deterministic CBOR encoding of a Python value.
#[pyfunction]
pub(crate) fn cbor_dumps<'py>(
    py: Python<'py>,
    value: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let tagged = py.import("einheit.form.cbor")?.getattr("Tagged")?;
    let parsed = value_from_py(py, value, &tagged)?;
    let mut out = Vec::new();
    cbor::encode(&parsed, &mut out);
    Ok(PyBytes::new(py, &out))
}

/// One deterministically encoded item, as a Python value: arrays as lists, except inside a map
/// key, where they are tuples so the key is hashable.
#[pyfunction]
pub(crate) fn cbor_loads<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    let tagged = py.import("einheit.form.cbor")?.getattr("Tagged")?;
    let value = cbor::decode(data).map_err(|e| cbor_error(py, e.to_string()))?;
    value_to_py(py, &value, false, &tagged)
}

// ---------------------------------------------------------------------- the data file --------

type DataTables = (Vec<(String, Vec<Elem>)>, Vec<(String, Vec<(Elem, f64)>)>);

fn data_tables(sets: &Bound<'_, PyAny>, params: &Bound<'_, PyAny>) -> PyResult<DataTables> {
    let mut set_rows = Vec::new();
    for item in sets.cast::<PyMapping>()?.items()?.iter() {
        let (name, members): (String, Bound<'_, PyAny>) = item.extract()?;
        let members = members
            .try_iter()?
            .map(|m| elem_from_py(&m?))
            .collect::<PyResult<Vec<_>>>()?;
        set_rows.push((name, members));
    }
    let mut param_rows = Vec::new();
    for item in params.cast::<PyMapping>()?.items()?.iter() {
        let (name, table): (String, Bound<'_, PyAny>) = item.extract()?;
        let mut entries = Vec::new();
        for entry in table.cast::<PyMapping>()?.items()?.iter() {
            let (key, value): (Bound<'_, PyAny>, f64) = entry.extract()?;
            entries.push((elem_from_py(&key)?, value));
        }
        param_rows.push((name, entries));
    }
    Ok((set_rows, param_rows))
}

/// The data file for a bind of the model with fingerprint `model_fingerprint`.
#[pyfunction]
pub(crate) fn encode_data<'py>(
    py: Python<'py>,
    model_fingerprint: &str,
    sets: &Bound<'_, PyAny>,
    params: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let (sets, params) = data_tables(sets, params)?;
    if params.iter().flat_map(|(_, t)| t).any(|(_, v)| v.is_nan()) {
        return Err(cbor_error(py, "NaN has no place in the artifact"));
    }
    Ok(PyBytes::new(
        py,
        &einheit::form::encode_data(model_fingerprint, &sets, &params),
    ))
}

/// The JSON twin of that data file.
#[pyfunction]
pub(crate) fn data_json(
    model_fingerprint: &str,
    sets: &Bound<'_, PyAny>,
    params: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let (sets, params) = data_tables(sets, params)?;
    Ok(twin::data_json(model_fingerprint, &sets, &params))
}
