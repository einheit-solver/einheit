//! PyO3 bindings exposing [Einheit](einheit)'s LP solver to Python as the `einheit`
//! package.
//!
//! A **thin, well-typed wrapper** over the public `einheit::lp` API (issue #21): parse
//! an [MPS](einheit::lp::mps) string into an `Lp`, `solve` it, and read the status,
//! objective, and primal solution off a `Solution` (the names the Python API exposes; the
//! Rust items are the `PyLp` / `solve` / `PySolution` definitions below). The Rust surface
//! stays the source of truth — this layer only marshals types across the FFI boundary and
//! keeps the Python API Pythonic (snake_case methods, plain `list[float]`, exceptions).
//!
//! The compiled module is `einheit._einheit`; the hand-written `einheit/__init__.py`
//! re-exports it as the public `einheit` package (so `import einheit` works and the
//! type stubs apply). See `crates/einheit-py/python/einheit/`.

use einheit::lp::builder::{BuildError, LpBuilder as RustLpBuilder, Sense, VarRef as RustVarRef};
use einheit::lp::lp_format::parse_lp as rust_parse_lp;
use einheit::lp::model::Lp as RustLp;
use einheit::lp::mps::parse_mps as rust_parse_mps;
use einheit::lp::simplex::{Driver, EdgeWeightMode, Options, PresolveMode, solve as rust_solve};
use einheit::lp::solution::Status;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A linear program: what [`parse_mps`] / [`parse_lp`] / [`LpBuilder`] produce and
/// [`solve`] consumes (exposed to Python as `einheit.Lp`).
///
/// An opaque, read-only handle over the Rust [`einheit::lp::model::Lp`] — construct it
/// with [`parse_mps`], [`parse_lp`], or an [`LpBuilder`], inspect its shape, and hand it
/// to [`solve`].
#[pyclass(name = "Lp", frozen, module = "einheit")]
struct PyLp {
    inner: RustLp,
}

#[pymethods]
impl PyLp {
    /// Number of variables (columns) `n`.
    #[getter]
    fn num_cols(&self) -> usize {
        self.inner.num_cols()
    }

    /// Number of constraints (rows) `m`.
    #[getter]
    fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }

    /// Number of structural nonzeros in the constraint matrix `A`.
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// Instance name (from the MPS `NAME` record), informational only.
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// Variable (column) names, length `num_cols`, index-aligned with a solve's
    /// [`solve`] primal vector `x`. The bridge external modeling layers (Pyomo, PuLP)
    /// use to map `x[j]` back to their own variable by the MPS column label.
    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.inner.col_names.clone()
    }

    /// Constraint (row) names, length `num_rows`, index-aligned with the rows of `A`.
    #[getter]
    fn row_names(&self) -> Vec<String> {
        self.inner.row_names.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "Lp(name={:?}, num_rows={}, num_cols={}, nnz={})",
            self.inner.name,
            self.inner.num_rows(),
            self.inner.num_cols(),
            self.inner.nnz(),
        )
    }
}

/// The result of a [`solve`]: a status plus, when optimal, the primal solution (exposed
/// to Python as `einheit.Solution`).
///
/// Mirrors the Rust [`einheit::lp::solution::Solution`]. `status` is the lower-case wire
/// string (`"optimal"`, `"infeasible"`, `"unbounded"`, `"iteration_limit"`); `objective`
/// and `x` are meaningful only when `status == "optimal"` (objective is `NaN` and `x` is
/// empty otherwise). `farkas_ray` is non-`None` only when `status == "infeasible"` and the
/// dual driver ran.
#[pyclass(name = "Solution", frozen, module = "einheit")]
struct PySolution {
    #[pyo3(get)]
    status: String,
    #[pyo3(get)]
    objective: f64,
    #[pyo3(get)]
    x: Vec<f64>,
    #[pyo3(get)]
    iterations: u64,
    /// Farkas / dual infeasibility certificate (#141).
    ///
    /// Non-`None` only when the **dual driver** concludes `status == "infeasible"`. The
    /// vector `y` (length `m`) proves the primal is infeasible: `yᵀA ≤ 0 < yᵀb`. `None`
    /// under the primal driver and for any non-infeasible status.
    #[pyo3(get)]
    farkas_ray: Option<Vec<f64>>,
}

#[pymethods]
impl PySolution {
    /// `True` iff the solve reached a proven optimum (`status == "optimal"`).
    #[getter]
    fn is_optimal(&self) -> bool {
        self.status == Status::Optimal.as_str()
    }

    fn __repr__(&self) -> String {
        format!(
            "Solution(status={:?}, objective={}, iterations={}, n={})",
            self.status,
            self.objective,
            self.iterations,
            self.x.len(),
        )
    }
}

/// An opaque handle to a variable inside an [`LpBuilder`] (exposed to Python as
/// `einheit.VarRef`).
///
/// Returned by [`LpBuilder.add_var`](LpBuilder) and passed back into
/// [`LpBuilder.add_constraint`](LpBuilder) to name the variable's coefficient. The handle
/// is column-index `j` in the [`Lp`] that [`LpBuilder.build`](LpBuilder) will produce —
/// inspect it with `.index` if needed, and thread it back into the builder for constraints.
#[pyclass(name = "VarRef", frozen, module = "einheit")]
struct PyVarRef {
    inner: RustVarRef,
}

#[pymethods]
impl PyVarRef {
    /// The variable's column index ``j`` in the built [`Lp`] (``0 … n-1``).
    ///
    /// Stable once the variable is added — adding more variables does not shift earlier
    /// indices.
    #[getter]
    fn index(&self) -> usize {
        self.inner.index()
    }

    fn __repr__(&self) -> String {
        format!("VarRef(index={})", self.inner.index())
    }
}

/// A fluent builder for constructing an [`Lp`] programmatically (exposed to Python as
/// `einheit.LpBuilder`).
///
/// Add variables (each returns a [`VarRef`]), add constraints that reference those
/// variables via their [`VarRef`] handles, set the objective sense and any constant
/// offset, then call [`build`](LpBuilder.build) to get an [`Lp`] ready for [`solve`].
///
/// ```python
/// import einheit, math
///
/// b = einheit.LpBuilder("demo")
/// b.sense("maximize")
/// x = b.add_var("x", 3.0, 0.0, math.inf)
/// y = b.add_var("y", 2.0, 0.0, math.inf)
/// b.add_constraint("c1", [(x, 1.0), (y, 1.0)], -math.inf, 4.0)
/// b.add_constraint("c2", [(x, 1.0), (y, 3.0)], -math.inf, 6.0)
/// lp  = b.build()
/// sol = einheit.solve(lp)
/// assert sol.is_optimal
/// assert abs(sol.objective - 12.0) < 1e-6
/// ```
///
/// [`build`](LpBuilder.build) raises `ValueError` if a constraint references a
/// [`VarRef`] from a *different* builder, or if any variable or constraint has
/// ``lower > upper`` (an empty interval).
#[pyclass(name = "LpBuilder", module = "einheit")]
struct PyLpBuilder {
    inner: RustLpBuilder,
}

#[pymethods]
impl PyLpBuilder {
    /// Create a new, empty builder.
    ///
    /// `name` is the optional instance name (informational; appears as `Lp.name` after
    /// [`build`](LpBuilder.build)). Default is an empty string.
    #[new]
    #[pyo3(signature = (name = ""))]
    fn new(name: &str) -> Self {
        PyLpBuilder {
            inner: RustLpBuilder::new().named(name),
        }
    }

    /// Set the objective sense.
    ///
    /// `sense` must be ``"minimize"`` (default) or ``"maximize"``. Raises `ValueError`
    /// on any other string. Returns `None`; mutates the builder in place.
    fn sense(&mut self, sense: &str) -> PyResult<()> {
        let s = match sense {
            "minimize" => Sense::Minimize,
            "maximize" => Sense::Maximize,
            other => {
                return Err(PyValueError::new_err(format!(
                    "sense must be \"minimize\" or \"maximize\", got {other:?}"
                )));
            }
        };
        self.inner.sense(s);
        Ok(())
    }

    /// Set the constant objective term ``c₀`` (added to ``cᵀx``; default ``0``).
    ///
    /// Returns `None`; mutates the builder in place.
    fn objective_offset(&mut self, offset: f64) {
        self.inner.objective_offset(offset);
    }

    /// Add a variable and return its opaque [`VarRef`].
    ///
    /// Parameters:
    ///   name: Column label (appears in ``Lp.col_names``).
    ///   obj: Objective coefficient.
    ///   lower: Lower bound; use ``-math.inf`` for no lower bound.
    ///   upper: Upper bound; use ``math.inf`` for no upper bound.
    ///
    /// Variables are numbered ``0, 1, …`` in the order they are added.
    fn add_var(&mut self, name: &str, obj: f64, lower: f64, upper: f64) -> PyVarRef {
        let vref = self.inner.add_var(name, obj, lower, upper);
        PyVarRef { inner: vref }
    }

    /// Add a ranged constraint ``lower ≤ Σ coeff·var ≤ upper``.
    ///
    /// Parameters:
    ///   name: Row label (appears in ``Lp.row_names``).
    ///   coeffs: List of ``(VarRef, float)`` pairs — one per nonzero column in this row.
    ///   lower: Constraint lower bound; use ``-math.inf`` for a ``≤`` (upper-bounded) row.
    ///   upper: Constraint upper bound; use ``math.inf`` for a ``≥`` (lower-bounded) row.
    ///
    /// Equality constraints set ``lower == upper``. An empty `coeffs` list is valid (a
    /// constant constraint). Returns `None`; mutates the builder in place.
    ///
    /// A [`VarRef`] produced by a *different* builder is accepted silently here but causes
    /// [`build`](LpBuilder.build) to raise ``ValueError``.
    fn add_constraint(
        &mut self,
        name: &str,
        coeffs: Vec<(Py<PyVarRef>, f64)>,
        lower: f64,
        upper: f64,
        py: Python<'_>,
    ) -> PyResult<()> {
        // Unpack Python (PyVarRef, float) pairs into (RustVarRef, f64).
        let rust_coeffs: Vec<(RustVarRef, f64)> = coeffs
            .iter()
            .map(|(pyref, coeff)| {
                let vref = pyref.borrow(py);
                (vref.inner, *coeff)
            })
            .collect();
        self.inner.add_constraint(name, &rust_coeffs, lower, upper);
        Ok(())
    }

    /// Validate and pack the accumulated variables and constraints into an [`Lp`].
    ///
    /// Raises `ValueError` on:
    ///   - a constraint that references a [`VarRef`] from a *different* builder, or
    ///   - any variable or constraint whose ``lower > upper`` (an empty interval).
    ///
    /// After a successful call the builder is reset to empty; calling `build` again
    /// produces an empty model.
    fn build(&mut self) -> PyResult<PyLp> {
        // Move `inner` out, leaving an empty builder in its place so the PyO3 object
        // stays valid. This mirrors Rust's `build(self)` consume-and-reset contract.
        let builder = std::mem::replace(&mut self.inner, RustLpBuilder::new());
        builder
            .build()
            .map(|inner| PyLp { inner })
            .map_err(build_error_to_py)
    }
}

/// Convert a [`BuildError`] to a Python `ValueError`.
fn build_error_to_py(e: BuildError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Parse an MPS-format model into an [`PyLp`] (Python `einheit.Lp`).
///
/// `text` is the full MPS file contents. Raises `ValueError` if the model does not parse.
#[pyfunction]
fn parse_mps(text: &str) -> PyResult<PyLp> {
    rust_parse_mps(text)
        .map(|inner| PyLp { inner })
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Parse a CPLEX / Gurobi **LP-format** model into an [`PyLp`] (Python `einheit.Lp`).
///
/// `text` is the full LP-format file contents. Raises `ValueError` if the model does not
/// parse. Produces the same [`PyLp`] as [`parse_mps`] — the two readers are
/// interchangeable; choose whichever format you have.
#[pyfunction]
fn parse_lp(text: &str) -> PyResult<PyLp> {
    rust_parse_lp(text)
        .map(|inner| PyLp { inner })
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Solve `lp` and return its [`PySolution`] (Python `einheit.Solution`).
///
/// All keyword arguments default to `None`, which passes through to
/// [`Options::default()`](einheit::lp::simplex::Options) — the Python surface always
/// tracks the Rust default without hardcoding any value here. Pass an explicit value
/// to override:
///
/// - `max_iters` — cap simplex iterations; returns `"iteration_limit"` when hit.
/// - `driver` — `"primal"` (the Rust default) or `"dual"`.
/// - `presolve` — `True` forces presolve on; `False` forces it off; `None` (default) uses
///   the tier-gated `Auto` heuristic (presolve on for models with ≥ 2 000 rows).
/// - `edge_weight` — `"dantzig"` (the Rust default) or `"steepest"`.
///
/// Raises `ValueError` on an unrecognized `driver` or `edge_weight` string. The solve
/// releases the GIL so other Python threads make progress while the CPU-bound simplex runs.
#[pyfunction]
#[pyo3(signature = (lp, *, max_iters=None, driver=None, presolve=None, edge_weight=None))]
fn solve(
    py: Python<'_>,
    lp: &PyLp,
    max_iters: Option<u64>,
    driver: Option<&str>,
    presolve: Option<bool>,
    edge_weight: Option<&str>,
) -> PyResult<PySolution> {
    let mut opts = Options::default();
    if let Some(cap) = max_iters {
        opts.max_iters = cap;
    }
    if let Some(d) = driver {
        opts.driver = match d {
            "primal" => Driver::Primal,
            "dual" => Driver::Dual,
            other => {
                return Err(PyValueError::new_err(format!(
                    "driver must be \"primal\" or \"dual\", got {other:?}"
                )));
            }
        };
    }
    if let Some(p) = presolve {
        opts.presolve = if p {
            PresolveMode::On
        } else {
            PresolveMode::Off
        };
    }
    if let Some(ew) = edge_weight {
        opts.edge_weight = match ew {
            "dantzig" => EdgeWeightMode::DualDantzig,
            "steepest" => EdgeWeightMode::DualSteepestEdge,
            other => {
                return Err(PyValueError::new_err(format!(
                    "edge_weight must be \"dantzig\" or \"steepest\", got {other:?}"
                )));
            }
        };
    }
    // The simplex is pure CPU with no Python callbacks — drop the GIL for the solve.
    let sol = py.detach(|| rust_solve(&lp.inner, &opts));
    Ok(PySolution {
        status: sol.status.as_str().to_owned(),
        objective: sol.objective,
        x: sol.x,
        iterations: sol.iters,
        farkas_ray: sol.farkas_ray,
    })
}

/// The compiled extension module `einheit._einheit`. The hand-written package
/// `einheit/__init__.py` re-exports these names as the public `einheit` API.
#[pymodule]
fn _einheit(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", einheit::VERSION)?;
    m.add_class::<PyLp>()?;
    m.add_class::<PySolution>()?;
    m.add_class::<PyVarRef>()?;
    m.add_class::<PyLpBuilder>()?;
    m.add_function(wrap_pyfunction!(parse_mps, m)?)?;
    m.add_function(wrap_pyfunction!(parse_lp, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    Ok(())
}
