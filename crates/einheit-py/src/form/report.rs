//! The data-gap report and the data demand, as Python reads them.
//!
//! Each class is frozen and holds Python values built once from the core's answer, so a field
//! reads as a plain tuple, `str` or `int`, and an element as einheit_form writes one. `to_dict`
//! is the JSON shape an agent consumes; `to_json` writes it.

use einheit::form::{
    DataDemand as CoreDemand, DataGapReport as CoreReport, DtypeViolation as CoreDtype,
    MembershipViolation as CoreMembership,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::form::convert::{elem_to_json, elem_to_py};

fn json_dumps(py: Python<'_>, value: &Bound<'_, PyAny>, indent: Option<usize>) -> PyResult<String> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("indent", indent)?;
    py.import("json")?
        .getattr("dumps")?
        .call((value,), Some(&kwargs))?
        .extract()
}

fn strings<'py>(py: Python<'py>, items: &[String]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, items.iter().map(|s| PyString::new(py, s)))
}

/// `repr` of a stored value.
fn shown(value: &Py<PyAny>, py: Python<'_>) -> PyResult<String> {
    Ok(value.bind(py).repr()?.to_string())
}

/// An element found outside the set the model obliges it to belong to.
#[pyclass(frozen, module = "einheit.form._core")]
pub(crate) struct MembershipViolation {
    /// `element_ref`, `subset`, `index_domain` or `param_key`.
    #[pyo3(get)]
    kind: String,
    /// The set the element was checked against.
    #[pyo3(get)]
    set: String,
    #[pyo3(get)]
    element: Py<PyAny>,
    /// The declaration the element came from.
    #[pyo3(get)]
    source: String,
    json_element: Py<PyAny>,
}

impl MembershipViolation {
    fn of(py: Python<'_>, v: &CoreMembership) -> PyResult<Self> {
        Ok(MembershipViolation {
            kind: v.kind.as_str().to_owned(),
            set: v.set.clone(),
            element: elem_to_py(py, &v.element)?.unbind(),
            source: v.source.clone(),
            json_element: elem_to_json(py, &v.element)?.unbind(),
        })
    }
}

#[pymethods]
impl MembershipViolation {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", &self.kind)?;
        d.set_item("set", &self.set)?;
        d.set_item("element", self.json_element.bind(py))?;
        d.set_item("source", &self.source)?;
        Ok(d)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<bool> {
        let Ok(other) = other.cast::<MembershipViolation>() else {
            return Ok(false);
        };
        let other = other.get();
        Ok(self.kind == other.kind
            && self.set == other.set
            && self.source == other.source
            && self.element.bind(py).eq(other.element.bind(py))?)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "MembershipViolation(kind={:?}, set={:?}, element={}, source={:?})",
            self.kind,
            self.set,
            shown(&self.element, py)?,
            self.source
        ))
    }
}

/// A supplied value outside the data vocabulary.
#[pyclass(frozen, module = "einheit.form._core")]
pub(crate) struct DtypeViolation {
    /// The declaration the value was supplied for.
    #[pyo3(get)]
    leaf: String,
    /// The parameter key the value sits under; `None` for a set element or a whole table.
    #[pyo3(get)]
    key: Py<PyAny>,
    /// `repr` of the offending value.
    #[pyo3(get)]
    value: String,
    #[pyo3(get)]
    expected: String,
    json_key: Py<PyAny>,
}

impl DtypeViolation {
    fn of(py: Python<'_>, v: &CoreDtype) -> PyResult<Self> {
        let (key, json_key) = match &v.key {
            Some(k) => (elem_to_py(py, k)?.unbind(), elem_to_json(py, k)?.unbind()),
            None => (py.None(), py.None()),
        };
        Ok(DtypeViolation {
            leaf: v.leaf.clone(),
            key,
            value: v.value.clone(),
            expected: v.expected.clone(),
            json_key,
        })
    }
}

#[pymethods]
impl DtypeViolation {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("leaf", &self.leaf)?;
        d.set_item("key", self.json_key.bind(py))?;
        d.set_item("value", &self.value)?;
        d.set_item("expected", &self.expected)?;
        Ok(d)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<bool> {
        let Ok(other) = other.cast::<DtypeViolation>() else {
            return Ok(false);
        };
        let other = other.get();
        Ok(self.leaf == other.leaf
            && self.value == other.value
            && self.expected == other.expected
            && self.key.bind(py).eq(other.key.bind(py))?)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "DtypeViolation(leaf={:?}, key={}, value={:?}, expected={:?})",
            self.leaf,
            shown(&self.key, py)?,
            self.value,
            self.expected
        ))
    }
}

/// Everything bind found wrong with a data set, in one pass.
///
/// Every field is keyed by the declaration names a caller used to supply data. `ok` says whether
/// the data binds; `unused` (data under a name no declaration carries) never fails a bind.
#[pyclass(frozen, module = "einheit.form._core")]
pub(crate) struct DataGapReport {
    /// `strict` or `demand`.
    #[pyo3(get)]
    mode: String,
    /// Demanded sets with no data.
    #[pyo3(get)]
    missing_sets: Py<PyTuple>,
    /// Per parameter (in model order), the keys neither supplied nor defaulted; empty when the
    /// parameter's index set itself is missing.
    #[pyo3(get)]
    missing_params: Py<PyTuple>,
    #[pyo3(get)]
    membership_errors: Py<PyTuple>,
    #[pyo3(get)]
    dtype_errors: Py<PyTuple>,
    /// Supplied names no declaration of the model carries.
    #[pyo3(get)]
    unused: Py<PyTuple>,
    /// Instances whose every formulation lacks something: per formulation, what it lacks.
    #[pyo3(get)]
    unrealizable: Py<PyTuple>,
    /// Whether the data binds: no gap of any kind (`unused` does not count).
    #[pyo3(get)]
    ok: bool,
    summary: String,
    json_missing: Py<PyDict>,
}

impl DataGapReport {
    pub(crate) fn of(py: Python<'_>, report: &CoreReport) -> PyResult<Self> {
        let missing_params = PyTuple::new(
            py,
            report
                .missing_params
                .iter()
                .map(|(name, keys)| -> PyResult<Bound<'_, PyTuple>> {
                    let keys = keys
                        .iter()
                        .map(|k| elem_to_py(py, k))
                        .collect::<PyResult<Vec<_>>>()?;
                    PyTuple::new(
                        py,
                        [
                            PyString::new(py, name).into_any(),
                            PyTuple::new(py, keys)?.into_any(),
                        ],
                    )
                })
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        let json_missing = PyDict::new(py);
        for (name, keys) in &report.missing_params {
            let keys = keys
                .iter()
                .map(|k| elem_to_json(py, k))
                .collect::<PyResult<Vec<_>>>()?;
            json_missing.set_item(name, PyList::new(py, keys)?)?;
        }
        let membership = report
            .membership_errors
            .iter()
            .map(|v| Py::new(py, MembershipViolation::of(py, v)?))
            .collect::<PyResult<Vec<_>>>()?;
        let dtype = report
            .dtype_errors
            .iter()
            .map(|v| Py::new(py, DtypeViolation::of(py, v)?))
            .collect::<PyResult<Vec<_>>>()?;
        let unrealizable = report
            .unrealizable
            .iter()
            .map(|(instance, forms)| -> PyResult<Bound<'_, PyTuple>> {
                let forms = forms
                    .iter()
                    .map(|(name, lacks)| -> PyResult<Bound<'_, PyTuple>> {
                        PyTuple::new(
                            py,
                            [
                                PyString::new(py, name).into_any(),
                                strings(py, lacks)?.into_any(),
                            ],
                        )
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                PyTuple::new(
                    py,
                    [
                        PyString::new(py, instance).into_any(),
                        PyTuple::new(py, forms)?.into_any(),
                    ],
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(DataGapReport {
            mode: report.mode.as_str().to_owned(),
            missing_sets: strings(py, &report.missing_sets)?.unbind(),
            missing_params: missing_params.unbind(),
            membership_errors: PyTuple::new(py, membership)?.unbind(),
            dtype_errors: PyTuple::new(py, dtype)?.unbind(),
            unused: strings(py, &report.unused)?.unbind(),
            unrealizable: PyTuple::new(py, unrealizable)?.unbind(),
            ok: report.ok(),
            summary: report.summary(),
            json_missing: json_missing.unbind(),
        })
    }
}

#[pymethods]
impl DataGapReport {
    /// The notebook's view: `einheit_form.display.report_html`.
    fn _repr_html_(slf: &Bound<'_, Self>) -> PyResult<String> {
        slf.py()
            .import("einheit.form.display")?
            .getattr("report_html")?
            .call1((slf,))?
            .extract()
    }

    /// The uncovered keys of `param`; empty when it has none.
    fn missing<'py>(&self, py: Python<'py>, param: &str) -> PyResult<Bound<'py, PyAny>> {
        for entry in self.missing_params.bind(py).iter() {
            let pair = entry.cast::<PyTuple>()?;
            if pair.get_item(0)?.extract::<String>()? == param {
                return pair.get_item(1);
            }
        }
        Ok(PyTuple::empty(py).into_any())
    }

    /// A one-paragraph summary for a person; read `to_dict` for the details.
    fn summary(&self) -> String {
        self.summary.clone()
    }

    /// The JSON shape of the report — what an agent consumes.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("ok", self.ok)?;
        d.set_item("mode", &self.mode)?;
        d.set_item(
            "missing_sets",
            PyList::new(py, self.missing_sets.bind(py).iter())?,
        )?;
        d.set_item("missing_params", self.json_missing.bind(py).copy()?)?;
        let membership = self
            .membership_errors
            .bind(py)
            .iter()
            .map(|v| v.cast::<MembershipViolation>()?.get().to_dict(py))
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item("membership_errors", PyList::new(py, membership)?)?;
        let dtype = self
            .dtype_errors
            .bind(py)
            .iter()
            .map(|v| v.cast::<DtypeViolation>()?.get().to_dict(py))
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item("dtype_errors", PyList::new(py, dtype)?)?;
        d.set_item("unused", PyList::new(py, self.unused.bind(py).iter())?)?;
        let unrealizable = PyDict::new(py);
        for entry in self.unrealizable.bind(py).iter() {
            let pair = entry.cast::<PyTuple>()?;
            let forms = PyDict::new(py);
            for form in pair.get_item(1)?.cast::<PyTuple>()?.iter() {
                let form = form.cast::<PyTuple>()?;
                let lacks = PyList::new(py, form.get_item(1)?.cast::<PyTuple>()?.iter())?;
                forms.set_item(form.get_item(0)?, lacks)?;
            }
            unrealizable.set_item(pair.get_item(0)?, forms)?;
        }
        d.set_item("unrealizable", unrealizable)?;
        Ok(d)
    }

    #[pyo3(signature = (*, indent = None))]
    fn to_json(&self, py: Python<'_>, indent: Option<usize>) -> PyResult<String> {
        json_dumps(py, self.to_dict(py)?.as_any(), indent)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<bool> {
        let Ok(other) = other.cast::<DataGapReport>() else {
            return Ok(false);
        };
        let other = other.get();
        let same = |a: &Py<PyTuple>, b: &Py<PyTuple>| a.bind(py).eq(b.bind(py));
        Ok(self.mode == other.mode
            && same(&self.missing_sets, &other.missing_sets)?
            && same(&self.missing_params, &other.missing_params)?
            && same(&self.membership_errors, &other.membership_errors)?
            && same(&self.dtype_errors, &other.dtype_errors)?
            && same(&self.unused, &other.unused)?
            && same(&self.unrealizable, &other.unrealizable)?)
    }

    fn __repr__(&self) -> String {
        format!("<DataGapReport: {}>", self.summary)
    }
}

/// A set whose elements must be supplied.
#[pyclass(frozen, module = "einheit.form._core")]
pub(crate) struct SetDemand {
    #[pyo3(get)]
    name: String,
    /// `set` or `subset`.
    #[pyo3(get)]
    kind: String,
    /// The axis names a member must carry; empty for a set not built on a product.
    #[pyo3(get)]
    axes: Py<PyTuple>,
    /// For a subset, the set its members must belong to.
    #[pyo3(get)]
    parent: Option<String>,
    /// `instance:formulation` pairs that read it; empty when it is demanded whatever is picked.
    #[pyo3(get)]
    realizations: Py<PyTuple>,
}

#[pymethods]
impl SetDemand {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("name", &self.name)?;
        d.set_item("kind", &self.kind)?;
        d.set_item("axes", PyList::new(py, self.axes.bind(py).iter())?)?;
        d.set_item("parent", &self.parent)?;
        d.set_item(
            "realizations",
            PyList::new(py, self.realizations.bind(py).iter())?,
        )?;
        Ok(d)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "SetDemand(name={:?}, kind={:?}, axes={}, parent={:?}, realizations={})",
            self.name,
            self.kind,
            self.axes.bind(py).repr()?,
            self.parent,
            self.realizations.bind(py).repr()?
        ))
    }
}

/// A parameter whose values must be supplied.
#[pyclass(frozen, module = "einheit.form._core")]
pub(crate) struct ParamDemand {
    #[pyo3(get)]
    name: String,
    /// Its index set, described.
    #[pyo3(get)]
    index: String,
    #[pyo3(get)]
    axes: Py<PyTuple>,
    /// `float` or `int`.
    #[pyo3(get)]
    dtype: String,
    #[pyo3(get)]
    has_default: bool,
    /// `full` when some access ranges over the whole index set, else `partial`.
    #[pyo3(get)]
    coverage: String,
    #[pyo3(get)]
    realizations: Py<PyTuple>,
    /// It may be absent: the formulations that read it are then not eligible.
    #[pyo3(get)]
    optional: bool,
}

#[pymethods]
impl ParamDemand {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("name", &self.name)?;
        d.set_item("index", &self.index)?;
        d.set_item("axes", PyList::new(py, self.axes.bind(py).iter())?)?;
        d.set_item("dtype", &self.dtype)?;
        d.set_item("has_default", self.has_default)?;
        d.set_item("coverage", &self.coverage)?;
        d.set_item(
            "realizations",
            PyList::new(py, self.realizations.bind(py).iter())?,
        )?;
        d.set_item("optional", self.optional)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "ParamDemand(name={:?}, index={:?}, dtype={:?}, coverage={:?})",
            self.name, self.index, self.dtype, self.coverage
        )
    }
}

/// A membership bind will check.
#[pyclass(frozen, module = "einheit.form._core")]
pub(crate) struct Obligation {
    /// `element_ref` or `subset`.
    #[pyo3(get)]
    kind: String,
    /// The set membership is checked against.
    #[pyo3(get)]
    set: String,
    /// The literal key, for an `element_ref`.
    #[pyo3(get)]
    element: Py<PyAny>,
    /// The subset whose every member is checked, for a `subset` edge.
    #[pyo3(get)]
    subset: Option<String>,
    json_element: Py<PyAny>,
}

#[pymethods]
impl Obligation {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", &self.kind)?;
        d.set_item("set", &self.set)?;
        d.set_item("element", self.json_element.bind(py))?;
        d.set_item("subset", &self.subset)?;
        Ok(d)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Obligation(kind={:?}, set={:?}, element={}, subset={:?})",
            self.kind,
            self.set,
            shown(&self.element, py)?,
            self.subset
        ))
    }
}

/// The whole demand of a model: what to fetch before binding.
#[pyclass(frozen, module = "einheit.form._core")]
pub(crate) struct DataDemand {
    #[pyo3(get)]
    sets: Py<PyTuple>,
    #[pyo3(get)]
    params: Py<PyTuple>,
    #[pyo3(get)]
    obligations: Py<PyTuple>,
}

impl DataDemand {
    pub(crate) fn of(py: Python<'_>, demand: &CoreDemand) -> PyResult<Self> {
        let sets = demand
            .sets
            .iter()
            .map(|s| {
                Py::new(
                    py,
                    SetDemand {
                        name: s.name.clone(),
                        kind: s.kind.to_owned(),
                        axes: strings(py, &s.axes)?.unbind(),
                        parent: s.parent.clone(),
                        realizations: strings(py, &s.realizations)?.unbind(),
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        let params = demand
            .params
            .iter()
            .map(|p| {
                Py::new(
                    py,
                    ParamDemand {
                        name: p.name.clone(),
                        index: p.index.clone(),
                        axes: strings(py, &p.axes)?.unbind(),
                        dtype: p.dtype.clone(),
                        has_default: p.has_default,
                        coverage: p.coverage.to_owned(),
                        realizations: strings(py, &p.realizations)?.unbind(),
                        optional: p.optional,
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        let obligations = demand
            .obligations
            .iter()
            .map(|o| {
                let (element, json_element) = match &o.element {
                    Some(e) => (elem_to_py(py, e)?.unbind(), elem_to_json(py, e)?.unbind()),
                    None => (py.None(), py.None()),
                };
                Py::new(
                    py,
                    Obligation {
                        kind: o.kind.to_owned(),
                        set: o.set.clone(),
                        element,
                        subset: o.subset.clone(),
                        json_element,
                    },
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(DataDemand {
            sets: PyTuple::new(py, sets)?.unbind(),
            params: PyTuple::new(py, params)?.unbind(),
            obligations: PyTuple::new(py, obligations)?.unbind(),
        })
    }
}

#[pymethods]
impl DataDemand {
    /// The notebook's view: `einheit_form.display.demand_html`.
    fn _repr_html_(slf: &Bound<'_, Self>) -> PyResult<String> {
        slf.py()
            .import("einheit.form.display")?
            .getattr("demand_html")?
            .call1((slf,))?
            .extract()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let sets = self
            .sets
            .bind(py)
            .iter()
            .map(|s| s.cast::<SetDemand>()?.get().to_dict(py))
            .collect::<PyResult<Vec<_>>>()?;
        let params = self
            .params
            .bind(py)
            .iter()
            .map(|p| p.cast::<ParamDemand>()?.get().to_dict(py))
            .collect::<PyResult<Vec<_>>>()?;
        let obligations = self
            .obligations
            .bind(py)
            .iter()
            .map(|o| o.cast::<Obligation>()?.get().to_dict(py))
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item("sets", PyList::new(py, sets)?)?;
        d.set_item("params", PyList::new(py, params)?)?;
        d.set_item("obligations", PyList::new(py, obligations)?)?;
        Ok(d)
    }

    #[pyo3(signature = (*, indent = None))]
    fn to_json(&self, py: Python<'_>, indent: Option<usize>) -> PyResult<String> {
        json_dumps(py, self.to_dict(py)?.as_any(), indent)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "DataDemand(sets={}, params={}, obligations={})",
            self.sets.bind(py).len(),
            self.params.bind(py).len(),
            self.obligations.bind(py).len()
        ))
    }
}
