//! A model file decoded by the core, and the calls the Python package makes on it: its data
//! leaves, its demand, and bind.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use einheit::form::{
    BindMode, DtypeViolation as CoreDtype, Input, InputValue, Kind, Model as CoreModel, Options,
    ParamData, SetData, analyze_demand, leaves,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::form::convert::{artifact_error, bind_error, elem_from_py, elem_to_py};
use crate::form::report::{DataDemand, DataGapReport};

/// A set leaf as Python read it: its members, or `None` when one is outside the vocabulary.
type PySet<'py> = Option<Vec<Bound<'py, PyAny>>>;

/// A parameter leaf as Python read it: its entries, and the keys whose value is outside its dtype.
type PyParam<'py> = (Vec<(Bound<'py, PyAny>, f64)>, Vec<Bound<'py, PyAny>>);

/// A dtype violation as Python found it: `(leaf, key, shown value, expected)`.
type PyViolation<'py> = (String, Option<Bound<'py, PyAny>>, String, String);

/// A port's bounds as Python passed them: `(key, (lower, upper))` per element.
type PyPortBounds<'py> = Vec<(Bound<'py, PyAny>, (f64, f64))>;

/// One sample's data as Python read it: the names, sets, parameters and dtype violations.
type PySample<'py> = (
    Vec<String>,
    HashMap<String, PySet<'py>>,
    HashMap<String, PyParam<'py>>,
    Vec<PyViolation<'py>>,
);

/// A model file, decoded and validated by the core.
#[pyclass(frozen, module = "einheit.form._core")]
pub(crate) struct Model {
    inner: Arc<CoreModel>,
}

fn set_data(members: PySet<'_>) -> PyResult<SetData> {
    Ok(match members {
        Some(items) => SetData::Members(
            items
                .iter()
                .map(elem_from_py)
                .collect::<PyResult<Vec<_>>>()?,
        ),
        None => SetData::Malformed,
    })
}

fn sets_of(raw: HashMap<String, PySet<'_>>) -> PyResult<HashMap<String, SetData>> {
    raw.into_iter()
        .map(|(name, members)| Ok((name, set_data(members)?)))
        .collect()
}

#[pymethods]
impl Model {
    #[new]
    fn new(py: Python<'_>, file: &[u8]) -> PyResult<Self> {
        let inner = CoreModel::decode(file).map_err(|e| artifact_error(py, e.to_string()))?;
        Ok(Model {
            inner: Arc::new(inner),
        })
    }

    /// The SHA-256 (hex) of the canonical body.
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint().to_owned()
    }

    /// Every data leaf, in model order: `(name, kind, axes, dtype, scalar, local)`.
    fn leaves<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let rows = leaves(&self.inner)
            .into_iter()
            .map(|leaf| -> PyResult<Bound<'py, PyTuple>> {
                let axes = match &leaf.axes {
                    Some(axes) => {
                        PyTuple::new(py, axes.iter().map(|a| PyString::new(py, a)))?.into_any()
                    }
                    None => py.None().into_bound(py),
                };
                PyTuple::new(
                    py,
                    [
                        PyString::new(py, &leaf.name).into_any(),
                        PyString::new(py, leaf.kind).into_any(),
                        axes,
                        PyString::new(py, &leaf.dtype).into_any(),
                        leaf.scalar.into_pyobject(py)?.to_owned().into_any(),
                        leaf.local.into_pyobject(py)?.to_owned().into_any(),
                    ],
                )
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, rows)
    }

    /// The spec (`id` or `id@requirement`) of every algorithm reference, in model order, each
    /// once.
    fn specs(&self) -> Vec<String> {
        let model = &self.inner;
        let mut seen = HashSet::new();
        (0..u32::try_from(model.len()).unwrap_or(u32::MAX))
            .filter(|&id| model.node(id).kind == Kind::AlgorithmRef)
            .map(|id| einheit::form::select::ref_spec(model, id))
            .filter(|spec| seen.insert(spec.clone()))
            .collect()
    }

    /// What data the model needs, before any exists.
    fn demand(&self, py: Python<'_>) -> PyResult<DataDemand> {
        DataDemand::of(py, &analyze_demand(&self.inner))
    }

    /// Bind read data: `(report, bound)`, `bound` being `None` when the report has a gap.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, names, sets, params, violations, local, mode, select, runs, indicators))]
    fn bind<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
        sets: HashMap<String, PySet<'py>>,
        params: HashMap<String, PyParam<'py>>,
        violations: Vec<PyViolation<'py>>,
        local: HashMap<String, PySet<'py>>,
        mode: &str,
        select: HashMap<String, String>,
        runs: HashSet<String>,
        indicators: bool,
    ) -> PyResult<(DataGapReport, Option<Bound<'py, PyDict>>)> {
        let mode = BindMode::from_name(mode)
            .ok_or_else(|| PyValueError::new_err(format!("no bind mode {mode:?}")))?;
        let mut input = Input {
            names,
            sets: sets_of(sets)?,
            local: sets_of(local)?,
            ..Input::default()
        };
        for (name, (entries, invalid)) in params {
            let entries = entries
                .iter()
                .map(|(k, v)| Ok((elem_from_py(k)?, *v)))
                .collect::<PyResult<Vec<_>>>()?;
            let invalid = invalid
                .iter()
                .map(elem_from_py)
                .collect::<PyResult<Vec<_>>>()?;
            input.params.insert(name, ParamData { entries, invalid });
        }
        for (leaf, key, value, expected) in violations {
            let key = key.as_ref().map(elem_from_py).transpose()?;
            input
                .dtype_errors
                .entry(leaf.clone())
                .or_default()
                .push(CoreDtype {
                    leaf,
                    key,
                    value,
                    expected,
                });
        }
        let options = Options {
            mode,
            select: &select,
            runs: &runs,
            indicators,
        };
        let (report, bound) = einheit::form::bind::bind(&self.inner, &input, &options)
            .map_err(|e| bind_error(py, &e))?;
        let report = DataGapReport::of(py, &report)?;
        let Some(bound) = bound else {
            return Ok((report, None));
        };
        Ok((report, Some(bound_dict(py, &bound)?)))
    }

    /// Bind read data for the solver `solver` names: the problem `einheit.solve` solves. Raises
    /// `DataGapError` when the data does not bind, and the bind's error for a fault in the model
    /// or the call (a setting the solver does not read included).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, names, sets, params, violations, mode, select, solver, version, required, settings))]
    fn problem<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
        sets: HashMap<String, PySet<'py>>,
        params: HashMap<String, PyParam<'py>>,
        violations: Vec<PyViolation<'py>>,
        mode: &str,
        select: HashMap<String, String>,
        solver: String,
        version: Option<String>,
        required: bool,
        settings: Vec<(String, Bound<'py, PyAny>)>,
    ) -> PyResult<Problem> {
        let mode = BindMode::from_name(mode)
            .ok_or_else(|| PyValueError::new_err(format!("no bind mode {mode:?}")))?;
        let input = input_of(names, sets, params, violations)?;
        let mut request = einheit::form::SolverRequest::new(solver);
        if let Some(version) = version {
            request = request.version(version);
        }
        if required {
            request = request.required();
        }
        for (key, value) in settings {
            request = request.set(key.clone(), setting_value(&key, &value)?);
        }
        let binding = einheit::form::Binding {
            mode,
            select,
            registry: crate::form::plugins::snapshot(),
            solver: request,
        };
        let inner = einheit::form::bind(Arc::clone(&self.inner), input, binding)
            .map_err(|e| solve_error(py, e.into()))?;
        Ok(Problem { inner })
    }

    /// Cross-check every realization of the one-structure model this file holds on every
    /// sample: `(samples, solves, reaches, slices, bounds, mismatches)`, a mismatch being
    /// `(sample, direction, what)`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (*, samples, formulations, relaxing, ports, costs, directions, slices, seed, time_limit))]
    fn verify(
        &self,
        py: Python<'_>,
        samples: Vec<PySample<'_>>,
        formulations: Vec<String>,
        relaxing: HashSet<String>,
        ports: HashSet<String>,
        costs: HashMap<String, String>,
        directions: usize,
        slices: usize,
        seed: u64,
        time_limit: Option<f64>,
    ) -> PyResult<(
        usize,
        usize,
        usize,
        usize,
        usize,
        Vec<(usize, Vec<(String, i64)>, String)>,
    )> {
        let inputs = samples
            .into_iter()
            .map(|(names, sets, params, violations)| input_of(names, sets, params, violations))
            .collect::<PyResult<Vec<_>>>()?;
        let contract = einheit::form::Contract {
            formulations: &formulations,
            relaxing: &relaxing,
            ports: &ports,
            costs: &costs,
        };
        let effort = einheit::form::Effort {
            directions,
            slices,
            seed,
            time_limit,
        };
        let report = einheit::form::verify(
            &self.inner,
            &inputs,
            &crate::form::plugins::snapshot(),
            &contract,
            effort,
        )
        .map_err(|e| solve_error(py, e))?;
        Ok((
            report.samples,
            report.solves,
            report.reaches,
            report.slices,
            report.bounds,
            report
                .mismatches
                .into_iter()
                .map(|m| (m.sample, m.direction, m.what))
                .collect(),
        ))
    }

    /// Solve the one-structure model this file holds (the structure attached as `s`).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, names, sets, params, violations, default, ports, select, algorithms, cuts, time_limit))]
    fn solve_structure<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
        sets: HashMap<String, PySet<'py>>,
        params: HashMap<String, PyParam<'py>>,
        violations: Vec<PyViolation<'py>>,
        default: &str,
        ports: Option<HashMap<String, PyPortBounds<'py>>>,
        select: Option<String>,
        algorithms: bool,
        cuts: bool,
        time_limit: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let input = input_of(names, sets, params, violations)?;
        let ports = ports
            .map(|ports| {
                ports
                    .into_iter()
                    .map(|(port, entries)| {
                        let bounds = entries
                            .iter()
                            .map(|(k, b)| Ok((elem_from_py(k)?, *b)))
                            .collect::<PyResult<HashMap<_, _>>>()?;
                        Ok((port, bounds))
                    })
                    .collect::<PyResult<einheit::form::algorithms::PortBounds>>()
            })
            .transpose()?;
        let options = einheit::form::StructureOptions {
            default,
            ports: ports.as_ref(),
            select: select.as_deref(),
            algorithms,
            cuts,
            time_limit,
        };
        let solution = einheit::form::solve_structure(
            &self.inner,
            &input,
            &crate::form::plugins::snapshot(),
            &options,
        )
        .map_err(|e| solve_error(py, e))?;
        solution_dict(py, &solution)
    }
}

/// A model bound to its data for one solver: what `einheit.solve` solves.
#[pyclass(frozen, module = "einheit.form._core")]
pub(crate) struct Problem {
    inner: einheit::form::Problem,
}

#[pymethods]
impl Problem {
    /// The solver it asks for: `(id, version requirement, required)`.
    #[getter]
    fn solver(&self) -> (String, Option<String>, bool) {
        let request = self.inner.solver();
        (
            request.id.clone(),
            request.version.clone(),
            request.required,
        )
    }

    /// Whether the solver it was bound for enforces indicators natively.
    #[getter]
    fn indicators(&self) -> bool {
        self.inner.capabilities().indicators
    }

    /// The bind result, as `Model.bind` returns it.
    fn bound<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        bound_dict(py, self.inner.bound())
    }

    /// Solve it as `einheit::solve` does: a stop short of a proof, a failed algorithm and a
    /// required solver einheit lacks are statuses, with the reason in the notes; nothing raises.
    #[pyo3(signature = (*, time_limit, relax))]
    fn solve<'py>(
        &self,
        py: Python<'py>,
        time_limit: Option<f64>,
        relax: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let options = einheit::Options {
            time_limit,
            relax,
            ..einheit::Options::default()
        };
        let solution = py.detach(|| einheit::solve_with(&self.inner, &options));
        let form = solution
            .form()
            .expect("a form problem's solution is a form solution");
        solution_dict(py, form)
    }
}

/// A solver setting's Python value as the request holds it: a bool, an int, a float or a string.
fn setting_value(key: &str, value: &Bound<'_, PyAny>) -> PyResult<einheit::form::Value> {
    use pyo3::types::{PyBool, PyFloat, PyInt};
    if value.is_instance_of::<PyBool>() {
        Ok(einheit::form::Value::Bool(value.extract()?))
    } else if value.is_instance_of::<PyInt>() {
        Ok(einheit::form::Value::Int(value.extract()?))
    } else if value.is_instance_of::<PyFloat>() {
        Ok(einheit::form::Value::Float(value.extract()?))
    } else if value.is_instance_of::<PyString>() {
        Ok(einheit::form::Value::Str(value.extract()?))
    } else {
        Err(PyValueError::new_err(format!(
            "setting {key} takes a bool, an int, a float or a string, not {}",
            value.get_type().name()?
        )))
    }
}

fn elems<'py>(py: Python<'py>, items: &[einheit::form::Elem]) -> PyResult<Bound<'py, PyList>> {
    PyList::new(
        py,
        items
            .iter()
            .map(|e| elem_to_py(py, e))
            .collect::<PyResult<Vec<_>>>()?,
    )
}

fn entries<'py>(
    py: Python<'py>,
    items: &[(einheit::form::Elem, f64)],
) -> PyResult<Bound<'py, PyList>> {
    PyList::new(
        py,
        items
            .iter()
            .map(|(k, v)| -> PyResult<_> { (elem_to_py(py, k)?, *v).into_pyobject(py) })
            .collect::<PyResult<Vec<_>>>()?,
    )
}

fn row<'py>(py: Python<'py>, r: &einheit::form::Row) -> PyResult<Bound<'py, PyTuple>> {
    let coeffs = PyList::new(py, r.coeffs.iter().map(|&(c, v)| (c, v)))?;
    PyTuple::new(
        py,
        [
            PyString::new(py, &r.name).into_any(),
            coeffs.into_any(),
            r.lo.into_pyobject(py)?.into_any(),
            r.hi.into_pyobject(py)?.into_any(),
            PyString::new(py, &r.family).into_any(),
            elem_to_py(py, &r.key)?,
        ],
    )
}

fn vtype(v: einheit::lp::VarType) -> &'static str {
    match v {
        einheit::lp::VarType::Integer => "int",
        einheit::lp::VarType::Binary => "bin",
        _ => "cont",
    }
}

/// A bound model as plain Python values the package wraps.
fn bound_dict<'py>(py: Python<'py>, bound: &einheit::form::Bound) -> PyResult<Bound<'py, PyDict>> {
    let flat = &bound.flat;
    let columns = flat
        .columns
        .iter()
        .map(|c| -> PyResult<Bound<'py, PyTuple>> {
            PyTuple::new(
                py,
                [
                    PyString::new(py, &c.name).into_any(),
                    PyString::new(py, &c.var).into_any(),
                    elem_to_py(py, &c.key)?,
                    c.lb.into_pyobject(py)?.into_any(),
                    c.ub.into_pyobject(py)?.into_any(),
                    PyString::new(py, vtype(c.vtype)).into_any(),
                ],
            )
        })
        .collect::<PyResult<Vec<_>>>()?;
    let rows = flat
        .rows
        .iter()
        .map(|r| row(py, r))
        .collect::<PyResult<Vec<_>>>()?;
    let indicators = flat
        .indicators
        .iter()
        .map(|i| (i.column, i.active, row(py, &i.row)?).into_pyobject(py))
        .collect::<PyResult<Vec<_>>>()?;
    let sense = if flat.sense == einheit::lp::Sense::Maximize {
        "max"
    } else {
        "min"
    };
    let secondary = flat
        .secondary
        .iter()
        .map(|level| {
            (
                level.priority,
                if level.sense == einheit::lp::Sense::Maximize {
                    "max"
                } else {
                    "min"
                },
                PyList::new(py, level.objective.iter().map(|&(c, v)| (c, v)))?,
                level.offset,
            )
                .into_pyobject(py)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let flat_tuple = (
        PyList::new(py, columns)?,
        PyList::new(py, rows)?,
        sense,
        PyList::new(py, flat.objective.iter().map(|&(c, v)| (c, v)))?,
        flat.offset,
        PyList::new(py, indicators)?,
        PyList::new(py, secondary)?,
    );
    let resolved = &bound.resolved;
    let d = PyDict::new(py);
    d.set_item("flat", flat_tuple)?;
    d.set_item(
        "picks",
        PyList::new(
            py,
            resolved.picks.iter().map(|p| {
                (
                    p.instance.as_str(),
                    p.formulation.as_str(),
                    p.reason,
                    p.node,
                    p.relaxes,
                )
            }),
        )?,
    )?;
    d.set_item(
        "lazies",
        PyList::new(
            py,
            resolved
                .lazies
                .iter()
                .map(|(i, s)| (i.as_str(), s.as_str())),
        )?,
    )?;
    d.set_item(
        "references",
        PyList::new(
            py,
            resolved.references.iter().map(|(i, r)| (i.as_str(), *r)),
        )?,
    )?;
    d.set_item(
        "pricers",
        PyList::new(
            py,
            resolved
                .pricers
                .iter()
                .map(|(i, f, s)| (i.as_str(), f.as_str(), s.as_str())),
        )?,
    )?;
    d.set_item(
        "defaulted",
        PyList::new(py, bound.defaulted.iter().map(|(n, k)| (n.as_str(), *k)))?,
    )?;
    let sets = bound
        .sets
        .iter()
        .map(|(n, m)| (n.as_str(), elems(py, m)?).into_pyobject(py))
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("sets", PyList::new(py, sets)?)?;
    let params = bound
        .params
        .iter()
        .map(|(n, e)| (n.as_str(), entries(py, e)?).into_pyobject(py))
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("params", PyList::new(py, params)?)?;
    let inputs = PyDict::new(py);
    for (instance, values) in &bound.inputs {
        let by_name = PyDict::new(py);
        for (name, value) in values {
            let value = match value {
                InputValue::Set(members) => elems(py, members)?.into_any(),
                InputValue::Table(table) => {
                    let t = PyDict::new(py);
                    for (k, v) in table {
                        t.set_item(elem_to_py(py, k)?, *v)?;
                    }
                    t.into_any()
                }
                InputValue::Number(v) => v.into_pyobject(py)?.into_any(),
            };
            by_name.set_item(name, value)?;
        }
        inputs.set_item(instance, by_name)?;
    }
    d.set_item("inputs", inputs)?;
    d.set_item(
        "holds",
        PyList::new(py, bound.holds.iter().map(|&(r, h)| (r, h)))?,
    )?;
    Ok(d)
}

/// The read data of a solve, as bind takes it.
fn input_of(
    names: Vec<String>,
    sets: HashMap<String, PySet<'_>>,
    params: HashMap<String, PyParam<'_>>,
    violations: Vec<PyViolation<'_>>,
) -> PyResult<Input> {
    let mut input = Input {
        names,
        sets: sets_of(sets)?,
        ..Input::default()
    };
    for (name, (entries, invalid)) in params {
        let entries = entries
            .iter()
            .map(|(k, v)| Ok((elem_from_py(k)?, *v)))
            .collect::<PyResult<Vec<_>>>()?;
        let invalid = invalid
            .iter()
            .map(elem_from_py)
            .collect::<PyResult<Vec<_>>>()?;
        input.params.insert(name, ParamData { entries, invalid });
    }
    for (leaf, key, value, expected) in violations {
        let key = key.as_ref().map(elem_from_py).transpose()?;
        input
            .dtype_errors
            .entry(leaf.clone())
            .or_default()
            .push(CoreDtype {
                leaf,
                key,
                value,
                expected,
            });
    }
    Ok(input)
}

/// A solve's error as the einheit_form exception a caller catches.
fn solve_error(py: Python<'_>, error: einheit::form::SolveError) -> PyErr {
    use einheit::form::SolveError;
    let raise = |class: &str, message: String| match py
        .import("einheit.form.errors")
        .and_then(|m| m.getattr(class))
        .and_then(|c| c.call1((message.clone(),)))
    {
        Ok(instance) => PyErr::from_value(instance),
        Err(e) => e,
    };
    match error {
        SolveError::Bind(e) => bind_error(py, &e),
        SolveError::Gap(report) => match DataGapReport::of(py, &report).and_then(|r| {
            py.import("einheit.form.errors")?
                .getattr("DataGapError")?
                .call1((Py::new(py, r)?,))
        }) {
            Ok(instance) => PyErr::from_value(instance),
            Err(e) => e,
        },
        SolveError::Solver(stopped) => raise("SolverError", stopped.message),
        SolveError::Algorithm(m) => raise("AlgorithmError", m),
    }
}

/// A solution as plain Python values; a pick's node is its position in the model file.
fn solution_dict<'py>(
    py: Python<'py>,
    solution: &einheit::form::Solution,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("status", solution.status.as_str())?;
    d.set_item("objective", solution.objective)?;
    d.set_item(
        "values",
        PyList::new(py, solution.values.iter().map(|(n, v)| (n.as_str(), *v)))?,
    )?;
    d.set_item(
        "picks",
        PyList::new(
            py,
            solution.picks.iter().map(|p| {
                (
                    p.instance.as_str(),
                    p.formulation.as_str(),
                    p.reason,
                    p.node,
                    p.relaxes,
                )
            }),
        )?,
    )?;
    d.set_item(
        "realization",
        PyList::new(
            py,
            solution
                .realization
                .iter()
                .map(|(i, r)| (i.as_str(), r.as_str())),
        )?,
    )?;
    d.set_item("cuts", solution.cuts)?;
    d.set_item("objectives", PyList::new(py, &solution.objectives)?)?;
    d.set_item("notes", PyList::new(py, &solution.notes)?)?;
    d.set_item(
        "ran",
        PyList::new(
            py,
            solution.ran.iter().map(|r| {
                (
                    r.id.as_str(),
                    r.version.as_str(),
                    r.content_hash.as_str(),
                    r.builtin,
                )
            }),
        )?,
    )?;
    Ok(d)
}

/// The id, version and kind of every algorithm a solve can name — einheit's own and every
/// loaded plugin's — sorted by id.
#[pyfunction]
pub(crate) fn algorithms() -> Vec<(String, String, &'static str)> {
    let registry = crate::form::plugins::snapshot();
    registry
        .ids()
        .into_iter()
        .filter_map(|id| {
            let kind = match registry.resolve(&id)? {
                einheit::form::algorithms::Algorithm::Oracle(_) => "oracle",
                einheit::form::algorithms::Algorithm::Separator(_) => "separator",
                einheit::form::algorithms::Algorithm::Pricer(_) => "pricer",
            };
            let version = registry.release(&id)?.version;
            Some((id, version, kind))
        })
        .collect()
}

/// Refuse a version requirement that does not parse.
#[pyfunction]
pub(crate) fn check_requirement(requirement: &str) -> PyResult<()> {
    einheit::form::algorithms::check_requirement(requirement).map_err(PyValueError::new_err)
}

/// A Python element tuple's members, as the flat model's key.
type PyKey<'py> = Bound<'py, PyAny>;

/// `(name, coefficients, lo, hi, family, key)`.
type PyRow<'py> = (String, Vec<(u32, f64)>, f64, f64, String, PyKey<'py>);

fn row_of(raw: PyRow<'_>) -> PyResult<einheit::form::Row> {
    let (name, coeffs, lo, hi, family, key) = raw;
    Ok(einheit::form::Row {
        name,
        coeffs,
        lo,
        hi,
        family,
        key: elem_from_py(&key)?,
    })
}

/// Solve a flat model with einheit-mip, indicator coupling on — or its linear relaxation
/// (every column continuous, indicators dropped) with einheit-lp: `(status, objective, x,
/// duals)`, the duals one per row of the relaxation written as a minimization (empty unless a
/// relaxation was solved to optimality).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (*, columns, rows, sense, objective, offset, indicators, relax, time_limit))]
pub(crate) fn solve_flat_model(
    py: Python<'_>,
    columns: Vec<(String, String, PyKey<'_>, f64, f64, String)>,
    rows: Vec<PyRow<'_>>,
    sense: &str,
    objective: Vec<(u32, f64)>,
    offset: f64,
    indicators: Vec<(u32, bool, PyRow<'_>)>,
    relax: bool,
    time_limit: Option<f64>,
) -> PyResult<(String, Option<f64>, Vec<f64>, Vec<f64>)> {
    let columns = columns
        .into_iter()
        .map(|(name, var, key, lb, ub, vtype)| {
            Ok(einheit::form::Column {
                name,
                var,
                key: elem_from_py(&key)?,
                lb,
                ub,
                vtype: match vtype.as_str() {
                    "int" => einheit::lp::VarType::Integer,
                    "bin" => einheit::lp::VarType::Binary,
                    _ => einheit::lp::VarType::Continuous,
                },
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let flat = einheit::form::FlatModel {
        columns,
        rows: rows.into_iter().map(row_of).collect::<PyResult<_>>()?,
        sense: if sense == "max" {
            einheit::lp::Sense::Maximize
        } else {
            einheit::lp::Sense::Minimize
        },
        objective,
        offset,
        indicators: indicators
            .into_iter()
            .map(|(column, active, row)| {
                Ok(einheit::form::Indicator {
                    column,
                    active,
                    row: row_of(row)?,
                })
            })
            .collect::<PyResult<_>>()?,
        secondary: Vec::new(),
    };
    let engine = einheit::form::Engine { time_limit };
    let (point, duals) = if relax {
        engine.relaxation(&flat, &[])
    } else {
        engine.solve(&flat, &[]).map(|p| (p, Vec::new()))
    }
    .map_err(|e| solve_error(py, einheit::form::SolveError::from(e)))?;
    Ok((
        point.outcome.as_str().to_owned(),
        point.objective,
        point.x,
        duals,
    ))
}
