//! PyO3 bindings exposing [Einheit](einheit)'s LP solver to Python as the `einheit`
//! package.
//!
//! A **thin, well-typed wrapper** over the public `einheit::lp` API: parse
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
use einheit::lp::simplex::{
    Callbacks, Control, Controller, Driver, EdgeWeightMode, LpReopt as RustLpReopt, Observer,
    Options, PresolveMode, Progress as RustProgress, WarmStart as RustWarmStart,
    reoptimize as rust_reoptimize, solve as rust_solve,
};
use einheit::lp::solution::{BasisStatus, Status};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Mutex;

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
    /// Farkas / dual infeasibility certificate.
    ///
    /// Non-`None` only when the **dual driver** concludes `status == "infeasible"`. The
    /// vector `y` (length `m`) proves the primal is infeasible: `yᵀA ≤ 0 < yᵀb`. `None`
    /// under the primal driver and for any non-infeasible status.
    #[pyo3(get)]
    farkas_ray: Option<Vec<f64>>,
    /// **Per-variable basis statement**, length `n + m` (structurals then logicals), as the
    /// strings `"basic"` / `"lower"` / `"upper"` / `"free"`.
    ///
    /// This is what [`reoptimize`] takes back as its warm start: hand a child node the parent's
    /// `basis` and its bound changes, and the dual simplex resumes from that basis instead of
    /// re-solving cold. Exposed so a *Python-side* branch-and-bound can drive the same warm
    /// re-solve loop a real MIP search performs.
    #[pyo3(get)]
    basis: Vec<String>,
    /// Refactorizations performed during the solve — the LU-rebuild count, which is the cost term
    /// that dominates SHORT warm re-solves (a re-solve of a handful of pivots amortizes a rebuild
    /// far worse than a cold solve of thousands).
    #[pyo3(get)]
    refactorizations: u64,
    /// Solve-only wall seconds, as the solver itself measured it — excludes parse and setup, so it
    /// is the apples-to-apples counterpart of the field's in-process timers.
    #[pyo3(get)]
    wall_secs: f64,
    /// **Why the solve stopped**, as the lower-case wire string (`"concluded"`,
    /// `"iteration_cap"`, `"time_limit"`, `"singular_basis"`, `"early_abandon"`,
    /// `"infeasible_point"`, `"stopped"` (a controller ended the solve), `"unattributed"`).
    ///
    /// `status` alone cannot say: a solve that exhausts `time_limit` and one that exhausts
    /// `max_iters` both report `status == "iteration_limit"`, and a caller measuring node
    /// throughput needs to tell a deadline it set from a solve that genuinely would not converge.
    /// A numerical exit (`"singular_basis"`, `"infeasible_point"`) is a third thing again, and
    /// reading it as a budget is exactly the mistake this field exists to prevent.
    #[pyo3(get)]
    stop_reason: String,
    /// The controller that stopped the solve, when `stop_reason` is `"stopped"`; `None`
    /// otherwise.
    #[pyo3(get)]
    stopped_by: Option<String>,
    /// The pricer a warm child on the handle ran (`"devex"` / `"steepest"` / `"dantzig"`);
    /// `None` on a cold solve.
    #[pyo3(get)]
    pricer: Option<String>,
    /// The warm child's pivot-budget abort: the pivots the aborted Devex child discarded
    /// before the node was re-entered on steepest-edge; `None` when no abort happened.
    #[pyo3(get)]
    budget_abort: Option<u64>,
    /// The warm child's τ-cost abort: the pivots the aborted steepest-edge child discarded
    /// before the node was re-entered on Devex; `None` when no abort happened.
    #[pyo3(get)]
    tau_abort: Option<u64>,
}

/// Validate a caller-supplied wall deadline in seconds.
///
/// A non-positive or non-finite limit is rejected rather than clamped: a caller passing `0.0` or
/// `NaN` means something went wrong upstream, and silently treating it as "no limit" would hand
/// back an unbounded solve to code that asked for a bounded one — the opposite of what it wanted.
fn check_time_limit(seconds: Option<f64>) -> PyResult<Option<f64>> {
    match seconds {
        None => Ok(None),
        Some(t) if t.is_finite() && t > 0.0 => Ok(Some(t)),
        Some(t) => Err(PyValueError::new_err(format!(
            "time_limit must be a finite number of seconds greater than zero, got {t}"
        ))),
    }
}

/// Map a Rust [`BasisStatus`] to the string the Python surface uses (and back, below).
fn basis_to_str(b: BasisStatus) -> &'static str {
    match b {
        BasisStatus::Basic => "basic",
        BasisStatus::NonbasicLower => "lower",
        BasisStatus::NonbasicUpper => "upper",
        BasisStatus::NonbasicFree => "free",
    }
}

fn basis_from_str(s: &str) -> PyResult<BasisStatus> {
    Ok(match s {
        "basic" => BasisStatus::Basic,
        "lower" => BasisStatus::NonbasicLower,
        "upper" => BasisStatus::NonbasicUpper,
        "free" => BasisStatus::NonbasicFree,
        other => {
            return Err(PyValueError::new_err(format!(
                "basis entries must be \"basic\" / \"lower\" / \"upper\" / \"free\", got {other:?}"
            )));
        }
    })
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

/// One progress report handed to Python callbacks (exposed as `einheit.Progress`).
///
/// Made at every refactorization of a running simplex phase and once at the end of each phase,
/// never per pivot.
#[pyclass(name = "Progress", frozen, module = "einheit")]
struct PyProgress {
    /// The running phase: `"primal phase 1"`, `"dual phase 1"`, `"dual phase 2"`,
    /// `"primal phase 2"` or `"cleanup"`.
    #[pyo3(get)]
    phase: &'static str,
    /// Why the report was made: `"refactorization"` or `"phase_end"`.
    #[pyo3(get)]
    event: &'static str,
    /// Simplex pivots so far.
    #[pyo3(get)]
    iters: u64,
    /// The current point's objective; `nan` in the dual phase 1.
    #[pyo3(get)]
    objective: f64,
    /// The sum of basic bound violations.
    #[pyo3(get)]
    primal_infeasibility: f64,
    /// The sum of wrong-signed reduced costs; `nan` where the loop keeps none.
    #[pyo3(get)]
    dual_infeasibility: f64,
    /// Seconds since the solver was built for the model.
    #[pyo3(get)]
    elapsed: f64,
}

#[pymethods]
impl PyProgress {
    fn __repr__(&self) -> String {
        format!(
            "Progress(phase={:?}, event={:?}, iters={}, objective={})",
            self.phase, self.event, self.iters, self.objective
        )
    }
}

impl From<&RustProgress> for PyProgress {
    fn from(p: &RustProgress) -> Self {
        PyProgress {
            phase: p.phase.label(),
            event: match p.event {
                einheit::lp::ProgressEvent::Refactorization => "refactorization",
                einheit::lp::ProgressEvent::PhaseEnd => "phase_end",
                _ => "other",
            },
            iters: p.iters,
            objective: p.objective,
            primal_infeasibility: p.primal_infeasibility,
            dual_infeasibility: p.dual_infeasibility,
            elapsed: p.elapsed.as_secs_f64(),
        }
    }
}

/// A Python object as a solve's observer and controller. Its optional methods are called with a
/// [`PyProgress`] under the GIL: `on_progress(progress)`, and `poll(progress)`, whose result stops
/// the solve when truthy (a string names the controller, `True` reports it as `"python"`). The
/// first exception a method raises stops the solve and is raised from `solve`.
struct PyCallbacks {
    target: Py<PyAny>,
    error: Mutex<Option<PyErr>>,
    /// The name the first stop gave; `"python"` when `poll` returned `True`.
    stopped_by: std::sync::OnceLock<String>,
}

impl PyCallbacks {
    fn call(&self, method: &str, p: &RustProgress) -> Option<Py<PyAny>> {
        Python::attach(|py| {
            let target = self.target.bind(py);
            if !target.hasattr(method).unwrap_or(false) {
                return None;
            }
            match target.call_method1(method, (PyProgress::from(p),)) {
                Ok(v) => Some(v.unbind()),
                Err(e) => {
                    let mut slot = self.error.lock().expect("callback error slot");
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    None
                }
            }
        })
    }

    fn failed(&self) -> bool {
        self.error.lock().expect("callback error slot").is_some()
    }
}

impl Observer for PyCallbacks {
    fn on_progress(&self, p: &RustProgress) {
        self.call("on_progress", p);
    }
}

impl Controller for PyCallbacks {
    fn name(&self) -> &str {
        // Asked only after `poll` asked to stop, which sets the name.
        self.stopped_by.get().map_or("python", String::as_str)
    }

    fn poll(&self, p: &RustProgress) -> Control {
        if self.failed() {
            return Control::Stop;
        }
        let Some(result) = self.call("poll", p) else {
            return if self.failed() {
                Control::Stop
            } else {
                Control::Continue
            };
        };
        Python::attach(|py| {
            let result = result.bind(py);
            if let Ok(name) = result.extract::<String>() {
                if name.is_empty() {
                    return Control::Continue;
                }
                let _ = self.stopped_by.set(name);
                Control::Stop
            } else if result.is_truthy().unwrap_or(false) {
                let _ = self.stopped_by.set("python".to_string());
                Control::Stop
            } else {
                Control::Continue
            }
        })
    }
}

/// Solve `lp` and return its [`PySolution`] (Python `einheit.Solution`).
///
/// All keyword arguments default to `None`, which passes through to
/// [`Options::default()`](einheit::lp::simplex::Options) — the Python surface always
/// tracks the Rust default without hardcoding any value here. Pass an explicit value
/// to override:
///
/// - `max_iters` — cap simplex iterations; returns `"iteration_limit"` when hit.
/// - `driver` — `"dual"` (the Rust default) or `"primal"`.
/// - `presolve` — `True` forces presolve on; `False` forces it off; `None` (default) keeps
///   the Rust default, which is on.
/// - `edge_weight` — `"steepest"` (the Rust default, dual steepest-edge) or `"dantzig"`.
///
/// Raises `ValueError` on an unrecognized `driver` or `edge_weight` string. The solve
/// releases the GIL so other Python threads make progress while the CPU-bound simplex runs.
#[pyfunction]
#[pyo3(signature = (lp, *, max_iters=None, time_limit=None, driver=None, presolve=None, edge_weight=None, callbacks=None))]
#[allow(clippy::too_many_arguments)]
fn solve(
    py: Python<'_>,
    lp: &PyLp,
    max_iters: Option<u64>,
    time_limit: Option<f64>,
    driver: Option<&str>,
    presolve: Option<bool>,
    edge_weight: Option<&str>,
    callbacks: Option<Py<PyAny>>,
) -> PyResult<PySolution> {
    let mut opts = Options::default();
    // Python callbacks: one bridge object as both observer and controller. None leaves the
    // callbacks empty, so the solve never takes the GIL at a report point.
    let bridge = callbacks.map(|target| {
        std::sync::Arc::new(PyCallbacks {
            target,
            error: Mutex::new(None),
            stopped_by: std::sync::OnceLock::new(),
        })
    });
    if let Some(b) = &bridge {
        let mut set = Callbacks::new();
        set.add_observer(b.clone());
        set.add_controller(b.clone());
        opts.callbacks = set;
    }
    if let Some(cap) = max_iters {
        opts.max_iters = cap;
    }
    opts.time_limit = check_time_limit(time_limit)?;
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
    // Drop the GIL for the solve; Python callbacks re-take it at each report.
    // Wall is measured HERE, around the solve only: the model is already parsed, so this is the
    // solve-only quantity, symmetric with `highspy`'s perf_counter around `run()`.
    let (sol, wall) = py.detach(|| {
        let t0 = std::time::Instant::now();
        let sol = rust_solve(&lp.inner, &opts);
        (sol, t0.elapsed().as_secs_f64())
    });
    if let Some(b) = &bridge
        && let Some(err) = b.error.lock().expect("callback error slot").take()
    {
        return Err(err);
    }
    Ok(PySolution {
        status: sol.status.as_str().to_owned(),
        objective: sol.objective,
        x: sol.x,
        iterations: sol.iters,
        farkas_ray: sol.farkas_ray,
        basis: sol
            .var_status
            .iter()
            .map(|b| basis_to_str(*b).to_owned())
            .collect(),
        refactorizations: sol.refactorizes,
        wall_secs: wall,
        stop_reason: sol.stop_reason.as_str().to_owned(),
        stopped_by: sol.stopped_by.clone(),
        pricer: None,
        budget_abort: None,
        tau_abort: None,
    })
}

/// Re-solve `lp` under a child node's bounds by **dual warm start** from a parent basis.
///
/// This is the entry a branch-and-bound search uses on every branch, and the one a cold-start
/// benchmark never exercises: after a bound change the parent basis is still *dual* feasible, so
/// the dual simplex resumes from it — typically in a handful of iterations — instead of rebuilding
/// from an all-slack start. Exposed to Python so the warm-re-solve tier can drive einheit
/// symmetrically with `highspy` and `pywraplp`, which are incremental in-process.
///
/// - `basis` — the parent's [`Solution.basis`], length `n + m`.
/// - `bound_changes` — the node's **absolute** bounds as `(col, lo, hi)` triples, overriding `lp`'s.
/// - `time_limit` — wall deadline in seconds, the guard rail for a re-solve that will not converge.
///   A deadline and an iteration cap both report `status == "iteration_limit"`, so read
///   `stop_reason` to tell them apart.
///
/// The driver is pinned to dual (warm start's entry requirement) and presolve is **not** applied:
/// the caller owns the model space, as a branch-and-bound driver does. Use `float("inf")`
/// / `float("-inf")` for infinite bounds. Raises `ValueError` on a malformed basis string, a wrong
/// basis length, or an out-of-range column index.
/// The warm-start arguments every warm entry validates the same way: one statement per
/// structural and logical variable, and bound changes on structural columns only.
fn warm_args(
    lp: &RustLp,
    basis: &[String],
    bound_changes: &[(usize, f64, f64)],
    max_iters: Option<u64>,
    time_limit: Option<f64>,
    reopt_pivot_budget: bool,
    reopt_pivot_budget_ratio: Option<f64>,
) -> PyResult<(Vec<BasisStatus>, Options)> {
    let ntot = lp.num_cols() + lp.num_rows();
    if basis.len() != ntot {
        return Err(PyValueError::new_err(format!(
            "basis must have one entry per structural + logical variable (n + m = {ntot}), got {}",
            basis.len()
        )));
    }
    let n = lp.num_cols();
    if let Some(&(col, _, _)) = bound_changes.iter().find(|&&(c, _, _)| c >= n) {
        return Err(PyValueError::new_err(format!(
            "bound_changes column {col} is out of range (the model has {n} columns)"
        )));
    }
    let statuses: Vec<BasisStatus> = basis
        .iter()
        .map(|s| basis_from_str(s))
        .collect::<PyResult<_>>()?;
    let mut opts = Options {
        driver: Driver::Dual,
        reopt_pivot_budget,
        ..Options::default()
    };
    if let Some(ratio) = reopt_pivot_budget_ratio {
        if !ratio.is_finite() || ratio < 0.0 {
            return Err(PyValueError::new_err(format!(
                "reopt_pivot_budget_ratio must be finite and >= 0, got {ratio}"
            )));
        }
        opts.reopt_pivot_budget_ratio = ratio;
    }
    if let Some(cap) = max_iters {
        opts.max_iters = cap;
    }
    opts.time_limit = check_time_limit(time_limit)?;
    Ok((statuses, opts))
}

fn warm_solution(sol: einheit::lp::solution::Solution, wall: f64) -> PySolution {
    PySolution {
        status: sol.status.as_str().to_owned(),
        objective: sol.objective,
        x: sol.x,
        iterations: sol.iters,
        farkas_ray: sol.farkas_ray,
        basis: sol
            .var_status
            .iter()
            .map(|b| basis_to_str(*b).to_owned())
            .collect(),
        refactorizations: sol.refactorizes,
        wall_secs: wall,
        stop_reason: sol.stop_reason.as_str().to_owned(),
        stopped_by: sol.stopped_by.clone(),
        pricer: sol.reopt_pricer.map(|p| {
            match p {
                einheit::lp::simplex::EdgeWeightMode::DualDantzig => "dantzig",
                einheit::lp::simplex::EdgeWeightMode::DualSteepestEdge => "steepest",
                einheit::lp::simplex::EdgeWeightMode::DualDevex => "devex",
            }
            .to_owned()
        }),
        budget_abort: sol.reopt_budget_abort,
        tau_abort: sol.reopt_tau_abort,
    }
}

#[pyfunction]
#[pyo3(signature = (lp, basis, bound_changes, *, max_iters=None, time_limit=None))]
fn reoptimize(
    py: Python<'_>,
    lp: &PyLp,
    basis: Vec<String>,
    bound_changes: Vec<(usize, f64, f64)>,
    max_iters: Option<u64>,
    time_limit: Option<f64>,
) -> PyResult<PySolution> {
    let (statuses, opts) = warm_args(
        &lp.inner,
        &basis,
        &bound_changes,
        max_iters,
        time_limit,
        false,
        None,
    )?;
    let (sol, wall) = py.detach(|| {
        let warm = RustWarmStart {
            basis: &statuses,
            bound_changes: &bound_changes,
        };
        let t0 = std::time::Instant::now();
        let sol = rust_reoptimize(&lp.inner, &warm, &opts);
        (sol, t0.elapsed().as_secs_f64())
    });
    Ok(warm_solution(sol, wall))
}

/// The persistent warm-start handle: `reoptimize` with one solver kept alive across calls. A
/// child warm-started from the basis the handle already holds — a plunge from the node it just
/// solved — skips the internal-form rebuild and the cold factorize and continues on the parent's
/// LU and steepest-edge weights, as a branch-and-bound's LP engine does. Same arguments and the
/// same `Solution` as `reoptimize`; `refactorizations == 0` on such a child is the observable.
#[pyclass(name = "LpReopt", module = "einheit", unsendable)]
struct PyLpReopt {
    lp: Py<PyLp>,
    inner: RustLpReopt,
}

#[pymethods]
impl PyLpReopt {
    #[new]
    fn new(lp: Py<PyLp>) -> Self {
        Self {
            lp,
            inner: RustLpReopt::new(),
        }
    }

    /// Whether a previous call's solver is held (the next call on its basis is the fast path).
    #[getter]
    fn is_warm(&self) -> bool {
        self.inner.is_warm()
    }

    /// Tell the handle the dive's root pivot count — the Devex child's pivot budget when
    /// `reopt_pivot_budget` is on (scaled by `reopt_pivot_budget_ratio`). Without it no budget
    /// is armed.
    fn set_root_pivots(&mut self, pivots: u64) {
        self.inner.set_root_pivots(pivots);
    }

    /// Drop the held solver; the next call rebuilds from scratch.
    fn clear(&mut self) {
        self.inner.clear();
    }

    #[pyo3(signature = (basis, bound_changes, *, max_iters=None, time_limit=None, reopt_pivot_budget=false, reopt_pivot_budget_ratio=None))]
    // the Python signature IS the argument list: every knob a warm re-solve exposes is a keyword,
    // and grouping them behind a struct would hide them from `help()` and from the caller.
    #[allow(clippy::too_many_arguments)]
    fn reoptimize(
        &mut self,
        py: Python<'_>,
        basis: Vec<String>,
        bound_changes: Vec<(usize, f64, f64)>,
        max_iters: Option<u64>,
        time_limit: Option<f64>,
        reopt_pivot_budget: bool,
        reopt_pivot_budget_ratio: Option<f64>,
    ) -> PyResult<PySolution> {
        let lp = self.lp.get();
        let (statuses, opts) = warm_args(
            &lp.inner,
            &basis,
            &bound_changes,
            max_iters,
            time_limit,
            reopt_pivot_budget,
            reopt_pivot_budget_ratio,
        )?;
        let handle = &mut self.inner;
        let (sol, wall) = py.detach(|| {
            let warm = RustWarmStart {
                basis: &statuses,
                bound_changes: &bound_changes,
            };
            let t0 = std::time::Instant::now();
            let sol = handle.reoptimize(&lp.inner, &warm, &opts);
            (sol, t0.elapsed().as_secs_f64())
        });
        Ok(warm_solution(sol, wall))
    }
}

/// The compiled extension module `einheit._einheit`. The hand-written package
/// `einheit/__init__.py` re-exports these names as the public `einheit` API.
#[pymodule]
fn _einheit(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", einheit::VERSION)?;
    // The build the module was compiled from (`git describe --tags --long --dirty --always`, or
    // `unknown`) and its commit. The version is written once per release, so it cannot tell two
    // builds of one cycle apart; a harness that checks this module against a binary compares these.
    m.add("__build__", einheit::BUILD)?;
    m.add("__build_commit__", einheit::BUILD_COMMIT)?;
    m.add_class::<PyLp>()?;
    m.add_class::<PySolution>()?;
    m.add_class::<PyProgress>()?;
    m.add_class::<PyVarRef>()?;
    m.add_class::<PyLpBuilder>()?;
    m.add_class::<PyLpReopt>()?;
    m.add_function(wrap_pyfunction!(parse_mps, m)?)?;
    m.add_function(wrap_pyfunction!(parse_lp, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(reoptimize, m)?)?;
    Ok(())
}
