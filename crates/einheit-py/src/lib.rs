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

use einheit::lp::lp_format::parse_lp as rust_parse_lp;
use einheit::lp::model::Lp as RustLp;
use einheit::lp::mps::parse_mps as rust_parse_mps;
use einheit::lp::simplex::{Options, solve as rust_solve};
use einheit::lp::solution::Status;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A linear program: what [`parse_mps`] / [`parse_lp`] produce and [`solve`] consumes
/// (exposed to Python as `einheit.Lp`).
///
/// An opaque, read-only handle over the Rust [`einheit::lp::model::Lp`] — construct it
/// with [`parse_mps`] or [`parse_lp`], inspect its shape, and hand it to [`solve`].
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
/// empty otherwise).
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
/// `max_iters` caps simplex iterations before returning a `"iteration_limit"` status
/// (defaults to the Rust solver's default). The solve releases the GIL so other Python
/// threads make progress while the (single-threaded, CPU-bound) simplex runs.
#[pyfunction]
#[pyo3(signature = (lp, *, max_iters=None))]
fn solve(py: Python<'_>, lp: &PyLp, max_iters: Option<u64>) -> PySolution {
    let mut opts = Options::default();
    if let Some(cap) = max_iters {
        opts.max_iters = cap;
    }
    // The simplex is pure CPU with no Python callbacks — drop the GIL for the solve.
    let sol = py.detach(|| rust_solve(&lp.inner, &opts));
    PySolution {
        status: sol.status.as_str().to_owned(),
        objective: sol.objective,
        x: sol.x,
        iterations: sol.iters,
    }
}

/// The compiled extension module `einheit._einheit`. The hand-written package
/// `einheit/__init__.py` re-exports these names as the public `einheit` API.
#[pymodule]
fn _einheit(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", einheit::VERSION)?;
    m.add_class::<PyLp>()?;
    m.add_class::<PySolution>()?;
    m.add_function(wrap_pyfunction!(parse_mps, m)?)?;
    m.add_function(wrap_pyfunction!(parse_lp, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    Ok(())
}
