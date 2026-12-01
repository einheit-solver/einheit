//! PyO3 bindings exposing [Einheit](einheit)'s LP and MILP solvers to Python as the `einheit`
//! package.
//!
//! A **thin, well-typed wrapper** over the public `einheit::lp` and `einheit::mip` APIs: parse
//! an [MPS](einheit::mps) string into a `Model`, `solve` it, and read the status,
//! objective, and primal solution off a `Solution` (the names the Python API exposes; the
//! Rust items are the `PyLp` / `solve` / `PySolution` definitions below). The Rust surface
//! stays the source of truth — this layer only marshals types across the FFI boundary and
//! keeps the Python API Pythonic (snake_case methods, plain `list[float]`, exceptions).
//!
//! The compiled module is `einheit._einheit`; the hand-written `einheit/__init__.py`
//! re-exports it as the public `einheit` package (so `import einheit` works and the
//! type stubs apply). See `crates/einheit-py/python/einheit/`.

use einheit::Model as RustLp;
use einheit::VarType;
use einheit::lp::simplex::{
    Driver, EdgeWeightMode, LpReopt as RustLpReopt, Options, PresolveMode, ReoptDualForm,
    WarmStart as RustWarmStart, reoptimize as rust_reoptimize, solve as rust_solve,
};
use einheit::lp::solution::{BasisStatus, Status};
use einheit::lp_format::parse_lp as rust_parse_lp;
use einheit::model::check_matrix_values;
use einheit::mps::parse_mps as rust_parse_mps;
use einheit::{BuildError, ModelBuilder as RustLpBuilder, Sense, VarRef as RustVarRef};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

mod form;
mod plugins;

/// A linear program: what [`parse_mps`] / [`parse_lp`] / [`ModelBuilder`] produce and
/// [`solve`] consumes (exposed to Python as `einheit.Model`).
///
/// An opaque, read-only handle over the Rust [`einheit::Model`] — construct it
/// with [`parse_mps`], [`parse_lp`], or a [`ModelBuilder`], inspect its shape, and hand it
/// to [`solve`].
#[pyclass(name = "Model", frozen, module = "einheit")]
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

    /// `True` when any column is integer or binary: [`solve`] then runs branch and bound, unless
    /// it is asked to `relax`.
    #[getter]
    fn has_integer_vars(&self) -> bool {
        self.inner.has_integer_vars()
    }

    fn __repr__(&self) -> String {
        format!(
            "Model(name={:?}, num_rows={}, num_cols={}, nnz={})",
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
    /// `"infeasible_point"`, `"refactor_churn"`, `"stopped"` (a controller ended the solve), `"unattributed"`).
    ///
    /// `status` alone cannot say: a solve that exhausts `time_limit` and one that exhausts
    /// `max_iters` both report `status == "iteration_limit"`, and a caller measuring node
    /// throughput needs to tell a deadline it set from a solve that genuinely would not converge.
    /// A numerical exit (`"singular_basis"`, `"infeasible_point"`, `"refactor_churn"`) is a third thing again, and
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
    /// The form a warm child on the handle was re-solved in: `"primal"` (the model as given, the
    /// dual simplex from the parent's basis) or `"dual"` (the small-basis child on the model's LP
    /// dual); `None` on a cold solve and on `reoptimize`.
    #[pyo3(get)]
    reopt_form: Option<String>,
    /// The dive's first child, when the handle raced both forms on it: the pivots the other form
    /// spent; `None` on every other solve.
    #[pyo3(get)]
    reopt_race: Option<u64>,
    /// Beside `reopt_race`: the work the other form spent in the race; `None` on every other
    /// solve.
    #[pyo3(get)]
    reopt_race_work: Option<u64>,
    /// The dual steepest-edge weight of each row at the end of an LP solve, beside `basic_vars`:
    /// what `LpReopt.set_root_edge_weights` takes. Only for a dual-simplex solve with
    /// `presolve=False`, which ran on the model as given; `None` otherwise.
    #[pyo3(get)]
    dse_weights: Option<Vec<f64>>,
    /// The variable basic in each row at the end of an LP solve (an index into the `n + m`
    /// structurals then logicals), beside `dse_weights`; empty whenever `dse_weights` is `None`.
    #[pyo3(get)]
    basic_vars: Vec<usize>,
    /// The backend that solved, by qualified name: `"simplex"` unless `solve` named a
    /// plugin's backend.
    #[pyo3(get)]
    backend: String,
    /// The backend's plugin as `"name@version"`, so a result can be traced to the code that
    /// produced it.
    #[pyo3(get)]
    plugin: String,
    /// Branch-and-bound nodes processed; `None` for an LP solve.
    #[pyo3(get)]
    nodes: Option<u64>,
    /// The proven bound on the optimum (model sense) a MIP solve reached; `None` for an LP solve.
    #[pyo3(get)]
    dual_bound: Option<f64>,
    /// The relative gap between `objective` and `dual_bound`: `0.0` when optimal, `inf` with no
    /// incumbent; `None` for an LP solve.
    #[pyo3(get)]
    gap: Option<f64>,
}

/// The built-in simplex's qualified name.
const BUILTIN_BACKEND: &str = "simplex";

/// einheit's own plugin as `name@version`.
fn builtin_plugin() -> String {
    format!("einheit@{}", einheit::VERSION)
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

/// An opaque handle to a variable inside a [`ModelBuilder`] (exposed to Python as
/// `einheit.VarRef`).
///
/// Returned by [`ModelBuilder.add_var`](ModelBuilder) and passed back into
/// [`ModelBuilder.add_constraint`](ModelBuilder) to name the variable's coefficient. The handle
/// is column-index `j` in the [`Model`] that [`ModelBuilder.build`](ModelBuilder) will produce —
/// inspect it with `.index` if needed, and thread it back into the builder for constraints.
#[pyclass(name = "VarRef", frozen, module = "einheit")]
struct PyVarRef {
    inner: RustVarRef,
}

#[pymethods]
impl PyVarRef {
    /// The variable's column index ``j`` in the built [`Model`] (``0 … n-1``).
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

/// A fluent builder for constructing a [`Model`] programmatically (exposed to Python as
/// `einheit.ModelBuilder`).
///
/// Add variables (each returns a [`VarRef`]), add constraints that reference those
/// variables via their [`VarRef`] handles, set the objective sense and any constant
/// offset, then call [`build`](ModelBuilder.build) to get a [`Model`] ready for [`solve`].
///
/// ```python
/// import einheit, math
///
/// b = einheit.ModelBuilder("demo")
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
/// [`build`](ModelBuilder.build) raises `ValueError` if a constraint references a
/// [`VarRef`] from a *different* builder, or if any variable or constraint has
/// ``lower > upper`` (an empty interval).
#[pyclass(name = "ModelBuilder", module = "einheit")]
struct PyLpBuilder {
    inner: RustLpBuilder,
    /// The columns `add_var` declared integer, with their type, applied by `build`.
    integer: Vec<(usize, VarType)>,
}

#[pymethods]
impl PyLpBuilder {
    /// Create a new, empty builder.
    ///
    /// `name` is the optional instance name (informational; appears as `Model.name` after
    /// [`build`](ModelBuilder.build)). Default is an empty string.
    #[new]
    #[pyo3(signature = (name = ""))]
    fn new(name: &str) -> Self {
        PyLpBuilder {
            inner: RustLpBuilder::new().named(name),
            integer: Vec::new(),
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
    ///   name: Column label (appears in ``Model.col_names``).
    ///   obj: Objective coefficient.
    ///   lower: Lower bound; use ``-math.inf`` for no lower bound.
    ///   upper: Upper bound; use ``math.inf`` for no upper bound.
    ///   integer: Restrict the variable to integer values (binary when its bounds are
    ///     ``[0, 1]``). A model with an integer variable is solved by branch and bound.
    ///
    /// Variables are numbered ``0, 1, …`` in the order they are added.
    #[pyo3(signature = (name, obj, lower, upper, *, integer = false))]
    fn add_var(&mut self, name: &str, obj: f64, lower: f64, upper: f64, integer: bool) -> PyVarRef {
        let vref = self.inner.add_var(name, obj, lower, upper);
        if integer {
            let kind = if lower == 0.0 && upper == 1.0 {
                VarType::Binary
            } else {
                VarType::Integer
            };
            self.integer.push((vref.index(), kind));
        }
        PyVarRef { inner: vref }
    }

    /// Add a ranged constraint ``lower ≤ Σ coeff·var ≤ upper``.
    ///
    /// Parameters:
    ///   name: Row label (appears in ``Model.row_names``).
    ///   coeffs: List of ``(VarRef, float)`` pairs — one per nonzero column in this row.
    ///   lower: Constraint lower bound; use ``-math.inf`` for a ``≤`` (upper-bounded) row.
    ///   upper: Constraint upper bound; use ``math.inf`` for a ``≥`` (lower-bounded) row.
    ///
    /// Equality constraints set ``lower == upper``. An empty `coeffs` list is valid (a
    /// constant constraint). Returns `None`; mutates the builder in place.
    ///
    /// A [`VarRef`] produced by a *different* builder is accepted silently here but causes
    /// [`build`](ModelBuilder.build) to raise ``ValueError``.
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

    /// Validate and pack the accumulated variables and constraints into a [`Model`].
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
        let integer = std::mem::take(&mut self.integer);
        let mut inner = builder.build().map_err(build_error_to_py)?;
        if !integer.is_empty() {
            // `col_type` may be empty for an all-continuous model; give it one entry per column.
            let n = inner.num_cols();
            inner.col_type.resize(n, VarType::Continuous);
            for (j, kind) in integer {
                inner.col_type[j] = kind;
            }
        }
        Ok(PyLp { inner })
    }
}

/// Convert a [`BuildError`] to a Python `ValueError`.
fn build_error_to_py(e: BuildError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Parse an MPS-format model into an [`PyLp`] (Python `einheit.Model`).
///
/// `text` is the full MPS file contents. Raises `ValueError` if the model does not parse.
#[pyfunction]
fn parse_mps(text: &str) -> PyResult<PyLp> {
    rust_parse_mps(text)
        .map(|inner| PyLp { inner })
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Parse a CPLEX / Gurobi **LP-format** model into an [`PyLp`] (Python `einheit.Model`).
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
/// A model with integer or binary columns ([`PyLp::has_integer_vars`]) is solved by **branch and
/// bound**, the search `einheit model.mps` runs — a preview whose interfaces and defaults may
/// change. `relax=True` solves its continuous relaxation instead. A MIP solve reads `time_limit`,
/// `presolve` (the MIP search's presolve), `observers`, `controllers`, `plugin_settings` and:
///
/// - `node_limit` — stop after this many branch-and-bound nodes (`"node_limit"`).
/// - `mip_gap` — stop once the relative gap is at most this, in `[0, 1)` (`"gap_limit"`; only the
///   exact proof is `"optimal"`).
/// - `workers` — every thread the search runs on; one per physical core by default. With one,
///   the search is the same run to run.
/// - `racers` — workers that search the tree: a count, a fraction of the workers, or `"auto"`,
///   what the heuristic workers leave.
/// - `heuristic_workers` — workers that run the heuristics queue: a count, a fraction of the
///   workers, or `"auto"`, what the racers leave when they are given and otherwise one.
/// - `jumpers` — racers that visit the heuristics queue while it is full: a count, a fraction of
///   the racers, or `"auto"`, none. Thread options that do not add up raise `ValueError`.
/// - `brancher`, `heuristics`, `separators`, `lazy` — the search's components by name, as the
///   strategies select them: einheit's own (`"reliability"`, `"pump"`, `"gmi"`) or a plugin's, a list
///   here replacing the default set as the `mip.*.<name>.enabled` switches do.
///   `plugin_settings` sets a selected component's settings, keyed by the name it was selected
///   by (`{"reliability": {"chain": False}}`).
///
/// A MIP's `status` is `"optimal"`, `"infeasible"`, `"unbounded"`, `"time_limit"`,
/// `"node_limit"`, `"gap_limit"`, `"memory_limit"`, `"stopped"` or `"unknown"`; on a limit stop
/// `objective` and `x` are the best verified incumbent (`NaN` and empty when there is none), and
/// `nodes`, `dual_bound` and `gap` say how far the proof got. The LP-only arguments (`max_iters`,
/// `driver`, `edge_weight`, `backend`, `dual_pricer`) are refused on a MIP solve, and the MIP-only
/// ones on an LP solve, with `ValueError`.
///
/// On an LP solve, all keyword arguments default to `None`, which passes through to
/// [`Options::default()`](einheit::lp::simplex::Options) — the Python surface always
/// tracks the Rust default without hardcoding any value here. Pass an explicit value
/// to override:
///
/// - `max_iters` — cap simplex iterations; returns `"iteration_limit"` when hit.
/// - `driver` — `"dual"` (the Rust default) or `"primal"`.
/// - `presolve` — `True` forces presolve on; `False` forces it off; `None` (default) keeps
///   the Rust default, which is on.
/// - `edge_weight` — `"steepest"` (the Rust default, dual steepest-edge) or `"dantzig"`.
/// - `backend` — a plugin's LP backend by name (`"my-plugin.fast"`); `None` is the built-in
///   simplex. A plugin backend solves the model as given: the options above are the built-in
///   simplex's, and only the limits reach it.
/// - `observers`, `controllers` — plugin observers and controllers by name, in order.
/// - `dual_pricer` — the dual simplex's leaving-row rule by name: einheit's own (`"steepest"`,
///   `"devex"`, `"dantzig"`) or a plugin's (`"my-plugin.rule"`). It and `edge_weight` choose the
///   same thing, so naming both is refused.
/// - `primal_pricer`, `ratio_test` — the primal loops' entering-variable rule and ratio test by
///   name: einheit's own (`"devex"`, `"dantzig"`; `"harris"`, `"standard"`) or a plugin's.
/// - `plugin_settings` — `{item: {key: value}}` by qualified item name, each item's settings for
///   this call, starting from its defaults.
///
/// Plugin names come from the libraries installed packages provide (loaded by the `einheit`
/// package). Raises `ValueError` on an unrecognized `driver` or `edge_weight` string, an unknown
/// plugin part, a setting a plugin does not declare or of the wrong type, or a constraint matrix
/// entry above `1e15` in absolute value (a coefficient too large to solve against), before the
/// solve starts. The solve releases the GIL so other Python threads make progress while the CPU-bound
/// simplex runs.
#[pyfunction]
#[pyo3(signature = (lp, *, max_iters=None, time_limit=None, driver=None, presolve=None, edge_weight=None, backend=None, observers=None, controllers=None, plugin_settings=None, dual_pricer=None, primal_pricer=None, ratio_test=None, relax=false, node_limit=None, mip_gap=None, workers=None, racers=None, heuristic_workers=None, jumpers=None, brancher=None, heuristics=None, separators=None, lazy=None))]
// the Python signature IS the argument list: every knob a solve exposes is a keyword, and
// grouping them behind a struct would hide them from `help()` and from the caller.
#[allow(clippy::too_many_arguments)]
fn solve(
    py: Python<'_>,
    lp: &PyLp,
    max_iters: Option<u64>,
    time_limit: Option<f64>,
    driver: Option<&str>,
    presolve: Option<bool>,
    edge_weight: Option<&str>,
    backend: Option<&str>,
    observers: Option<Vec<String>>,
    controllers: Option<Vec<String>>,
    plugin_settings: Option<Bound<'_, PyDict>>,
    dual_pricer: Option<&str>,
    primal_pricer: Option<&str>,
    ratio_test: Option<&str>,
    relax: bool,
    node_limit: Option<u64>,
    mip_gap: Option<f64>,
    workers: Option<usize>,
    racers: Option<Bound<'_, PyAny>>,
    heuristic_workers: Option<Bound<'_, PyAny>>,
    jumpers: Option<Bound<'_, PyAny>>,
    brancher: Option<String>,
    heuristics: Option<Vec<String>>,
    separators: Option<Vec<String>>,
    lazy: Option<Vec<String>>,
) -> PyResult<PySolution> {
    // A coefficient above the solvable magnitude is refused before any solve, as the CLI does.
    check_matrix_values(&lp.inner).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mip_only = [
        ("node_limit", node_limit.is_some()),
        ("mip_gap", mip_gap.is_some()),
        ("workers", workers.is_some()),
        ("racers", racers.is_some()),
        ("heuristic_workers", heuristic_workers.is_some()),
        ("jumpers", jumpers.is_some()),
        ("brancher", brancher.is_some()),
        ("heuristics", heuristics.is_some()),
        ("separators", separators.is_some()),
        ("lazy", lazy.is_some()),
    ];
    if lp.inner.has_integer_vars() && !relax {
        let lp_only = [
            ("max_iters", max_iters.is_some()),
            ("driver", driver.is_some()),
            ("edge_weight", edge_weight.is_some()),
            ("backend", backend.is_some()),
            ("dual_pricer", dual_pricer.is_some()),
            ("primal_pricer", primal_pricer.is_some()),
            ("ratio_test", ratio_test.is_some()),
        ];
        if let Some((name, _)) = lp_only.iter().find(|(_, set)| *set) {
            return Err(PyValueError::new_err(format!(
                "{name} is a setting of the LP solve, and this model has integer columns, so it \
                 is solved by branch and bound; pass relax=True to solve its continuous \
                 relaxation"
            )));
        }
        let mip = Mip {
            time_limit,
            presolve,
            node_limit,
            mip_gap,
            workers,
            racers: share("racers", racers.as_ref())?,
            heuristic_workers: share("heuristic_workers", heuristic_workers.as_ref())?,
            jumpers: share("jumpers", jumpers.as_ref())?,
            components: einheit::mip::settings::Components {
                brancher,
                heuristics,
                separators,
                lazy: lazy.unwrap_or_default(),
                observers: observers.unwrap_or_default(),
                controllers: controllers.unwrap_or_default(),
                settings: plugins::texts(plugin_settings.as_ref())?,
            },
        };
        return solve_branch_and_bound(py, lp, mip);
    }
    if let Some((name, _)) = mip_only.iter().find(|(_, set)| *set) {
        let why = if relax {
            "relax=True solves the continuous relaxation"
        } else {
            "this model has no integer columns"
        };
        return Err(PyValueError::new_err(format!(
            "{name} is a setting of the MIP solve, and {why}, which is an LP solve"
        )));
    }
    if dual_pricer.is_some() && edge_weight.is_some() {
        return Err(PyValueError::new_err(
            "edge_weight and dual_pricer both choose the dual pricing rule; name one",
        ));
    }
    let mut opts = Options::default();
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
    // The end-of-solve edge weights index the model the simplex ran on, which is the caller's
    // only without presolve.
    let raw = opts.presolve == PresolveMode::Off;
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
    // Plugin parts, selected by name from the libraries installed packages provide: observers
    // and controllers join the callbacks, and a plugin backend replaces the built-in solve.
    // Every name and setting is checked before the solve starts.
    let mut plugin_backend = None;
    if backend.is_some()
        || observers.is_some()
        || controllers.is_some()
        || plugin_settings.is_some()
        || dual_pricer.is_some()
        || primal_pricer.is_some()
        || ratio_test.is_some()
    {
        let registry = plugins::snapshot();
        let configs = plugins::configs(&registry, plugin_settings.as_ref())?;
        let names = |v: &Option<Vec<String>>| -> Vec<String> { v.clone().unwrap_or_default() };
        let (obs, ctl) = (names(&observers), names(&controllers));
        let obs: Vec<&str> = obs.iter().map(String::as_str).collect();
        let ctl: Vec<&str> = ctl.iter().map(String::as_str).collect();
        let selected = registry
            .callbacks_with(&obs, &ctl, &configs)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        opts.callbacks.extend(selected);
        if let Some(name) = dual_pricer {
            let factory = registry
                .dual_pricer(name, &configs)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            opts.dual_pricer = Some(factory);
        }
        if let Some(name) = primal_pricer {
            let factory = registry
                .primal_pricer(name, &configs)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            opts.primal_pricer = Some(factory);
        }
        if let Some(name) = ratio_test {
            let factory = registry
                .ratio_test(name, &configs)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            opts.primal_ratio_rule = Some(factory);
        }
        if let Some(name) = backend {
            let qualified = registry
                .resolve_backend(name)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if qualified != BUILTIN_BACKEND {
                plugin_backend = Some((registry, qualified, configs));
            }
        }
    }
    // Drop the GIL for the solve; nothing in it calls back into Python.
    // Wall is measured HERE, around the solve only: the model is already parsed, so this is the
    // solve-only quantity, symmetric with `highspy`'s perf_counter around `run()`.
    let (solved, wall) = py.detach(|| {
        let t0 = std::time::Instant::now();
        let solved = match &plugin_backend {
            Some((registry, name, configs)) => registry
                .solve_with(name, &lp.inner, &opts, configs)
                .map(|s| (s.solution, s.backend, s.plugin)),
            None => Ok((
                rust_solve(&lp.inner, &opts),
                BUILTIN_BACKEND.to_owned(),
                builtin_plugin(),
            )),
        };
        (solved, t0.elapsed().as_secs_f64())
    });
    let (sol, backend, plugin) = solved.map_err(|e| PyValueError::new_err(e.to_string()))?;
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
        reopt_form: None,
        reopt_race: None,
        reopt_race_work: None,
        dse_weights: if raw { sol.dse_weights.clone() } else { None },
        basic_vars: if raw && sol.dse_weights.is_some() {
            sol.basic_vars.clone()
        } else {
            Vec::new()
        },
        backend,
        plugin,
        nodes: None,
        dual_bound: None,
        gap: None,
    })
}

/// The arguments a MIP solve reads.
struct Mip {
    time_limit: Option<f64>,
    presolve: Option<bool>,
    node_limit: Option<u64>,
    mip_gap: Option<f64>,
    workers: Option<usize>,
    racers: einheit::mip::Share,
    heuristic_workers: einheit::mip::Share,
    jumpers: einheit::mip::Share,
    components: einheit::mip::settings::Components,
}

/// A thread option's value: an `int` count, a `float` fraction from 0 to 1, or `"auto"`.
fn share(name: &str, value: Option<&Bound<'_, PyAny>>) -> PyResult<einheit::mip::Share> {
    use einheit::mip::Share;
    let Some(v) = value else {
        return Ok(Share::Auto);
    };
    let bad = || {
        PyValueError::new_err(format!(
            "{name} must be a count, a fraction from 0 to 1, or \"auto\""
        ))
    };
    if v.is_instance_of::<pyo3::types::PyBool>() {
        return Err(bad());
    }
    if let Ok(n) = v.extract::<usize>() {
        return Ok(Share::Count(n));
    }
    if let Ok(f) = v.extract::<f64>() {
        return if (0.0..=1.0).contains(&f) {
            Ok(Share::Fraction(f))
        } else {
            Err(bad())
        };
    }
    match v.extract::<String>() {
        Ok(text) if text == "auto" => Ok(Share::Auto),
        _ => Err(bad()),
    }
}

/// Branch and bound on `lp` — the search `einheit model.mps` runs, with the components the
/// arguments name. Every name and setting is checked before the search starts.
fn solve_branch_and_bound(py: Python<'_>, lp: &PyLp, args: Mip) -> PyResult<PySolution> {
    use einheit::mip;

    let mut opts = mip::Options {
        time_limit: check_time_limit(args.time_limit)?,
        node_limit: args.node_limit,
        ..mip::Options::default()
    };
    if let Some(g) = args.mip_gap {
        if !(0.0..1.0).contains(&g) {
            return Err(PyValueError::new_err(format!(
                "mip_gap must be a relative gap in [0, 1), got {g}"
            )));
        }
        opts.mip_gap = g;
    }
    if args.workers == Some(0) {
        return Err(PyValueError::new_err("workers must be at least 1"));
    }
    opts.workers = args.workers;
    opts.racers = args.racers;
    opts.heuristic_workers = args.heuristic_workers;
    opts.jumpers = args.jumpers;
    if let Some(p) = args.presolve {
        opts.presolve = p;
    }
    let mut registry = plugins::fresh()?;
    einheit::mip::settings::configure(&mut registry, &args.components, &mut opts)
        .map_err(PyValueError::new_err)?;
    // The thread options must add up before the search starts.
    opts.crew()
        .map_err(|why| PyValueError::new_err(why.to_string()))?;
    // Drop the GIL for the search; nothing in it calls back into Python.
    let sol = py.detach(|| einheit::mip::solve(&lp.inner, &opts));
    drop(registry);
    let stop_reason = match sol.status {
        mip::Status::Optimal | mip::Status::Infeasible | mip::Status::Unbounded => "concluded",
        status => mip_status(status),
    };
    Ok(PySolution {
        status: mip_status(sol.status).to_owned(),
        objective: sol.objective,
        x: sol.x,
        iterations: sol.lp_iters,
        farkas_ray: None,
        basis: Vec::new(),
        refactorizations: sol.lp_refactorizes,
        wall_secs: sol.wall_secs,
        stop_reason: stop_reason.to_owned(),
        stopped_by: sol.stopped_by,
        pricer: None,
        budget_abort: None,
        tau_abort: None,
        reopt_form: None,
        reopt_race: None,
        reopt_race_work: None,
        dse_weights: None,
        basic_vars: Vec::new(),
        backend: BUILTIN_BACKEND.to_owned(),
        plugin: builtin_plugin(),
        nodes: Some(sol.nodes),
        dual_bound: Some(sol.dual_bound),
        gap: Some(sol.gap),
    })
}

/// A MIP status as the Python surface spells it, in the style of the LP's `"iteration_limit"`.
fn mip_status(status: einheit::mip::Status) -> &'static str {
    use einheit::mip;
    match status {
        mip::Status::Optimal => "optimal",
        mip::Status::Infeasible => "infeasible",
        mip::Status::Unbounded => "unbounded",
        mip::Status::TimeLimit => "time_limit",
        mip::Status::NodeLimit => "node_limit",
        mip::Status::GapLimit => "gap_limit",
        mip::Status::MemLimit => "memory_limit",
        mip::Status::Stopped => "stopped",
        mip::Status::Unknown => "unknown",
    }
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
        reopt_form: sol.reopt_form.map(|f| {
            match f {
                einheit::lp::solution::ReoptForm::Primal => "primal",
                einheit::lp::solution::ReoptForm::Dual => "dual",
            }
            .to_owned()
        }),
        reopt_race: sol.reopt_race,
        reopt_race_work: sol.reopt_race_work,
        dse_weights: None,
        basic_vars: Vec::new(),
        backend: BUILTIN_BACKEND.to_owned(),
        plugin: builtin_plugin(),
        nodes: None,
        dual_bound: None,
        gap: None,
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
    check_matrix_values(&lp.inner).map_err(|e| PyValueError::new_err(e.to_string()))?;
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

    /// Tell the handle the root solve's dual steepest-edge weights, `Solution.dse_weights` and
    /// `Solution.basic_vars` of a `presolve=False` solve: `row_weights[r]` is row `r`'s weight
    /// and `basic_vars[r]` the variable basic there. The small-basis child (a warm child the
    /// handle re-solves on the model's LP dual) seeds its primal steepest-edge frame from them;
    /// without them it starts from unit weights.
    fn set_root_edge_weights(
        &mut self,
        row_weights: Vec<f64>,
        basic_vars: Vec<usize>,
    ) -> PyResult<()> {
        let lp = self.lp.get();
        let ntot = lp.inner.num_cols() + lp.inner.num_rows();
        if row_weights.len() != basic_vars.len() {
            return Err(PyValueError::new_err(format!(
                "row_weights and basic_vars must have the same length, got {} and {}",
                row_weights.len(),
                basic_vars.len()
            )));
        }
        if let Some(&v) = basic_vars.iter().find(|&&v| v >= ntot) {
            return Err(PyValueError::new_err(format!(
                "basic_vars entry {v} is out of range (n + m = {ntot})"
            )));
        }
        if let Some(&w) = row_weights.iter().find(|w| !w.is_finite() || **w < 0.0) {
            return Err(PyValueError::new_err(format!(
                "row_weights must be finite and >= 0, got {w}"
            )));
        }
        self.inner
            .set_root_edge_weights(&row_weights, &basic_vars, ntot);
        Ok(())
    }

    /// Drop the held solver; the next call rebuilds from scratch.
    fn clear(&mut self) {
        self.inner.clear();
    }

    #[pyo3(signature = (basis, bound_changes, *, max_iters=None, time_limit=None, reopt_pivot_budget=false, reopt_pivot_budget_ratio=None, dual_form=None, dual_steepest_edge=false))]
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
        dual_form: Option<&str>,
        dual_steepest_edge: bool,
    ) -> PyResult<PySolution> {
        let lp = self.lp.get();
        let (statuses, mut opts) = warm_args(
            &lp.inner,
            &basis,
            &bound_changes,
            max_iters,
            time_limit,
            reopt_pivot_budget,
            reopt_pivot_budget_ratio,
        )?;
        // `lp.simplex.dive.dual_form.mode`, as the CLI's dive takes it: `auto` races the forms
        // on a tall model's first child (the default), `on` re-solves on the LP dual, `off` never.
        if let Some(form) = dual_form {
            opts.reopt_dual_form = match form {
                "auto" => ReoptDualForm::Auto,
                "on" => ReoptDualForm::On,
                "off" => ReoptDualForm::Off,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "dual_form must be \"auto\", \"on\" or \"off\", got {other:?}"
                    )));
                }
            };
        }
        // `lp.simplex.dive.dual_form.steepest_edge`: the small-basis child prices on the mirror
        // of the dual steepest edge, seeded from `set_root_edge_weights`.
        opts.reopt_dual_steepest_edge = dual_steepest_edge;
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
    // The Cargo profile the module was built with: `dist` for a wheel or a benchmarked module.
    m.add("__build_profile__", einheit::BUILD_PROFILE)?;
    // The profile-guided optimization profile: `none`, or `fnv64:` and the profile's hash.
    m.add("__build_pgo__", einheit::BUILD_PGO)?;
    m.add_class::<PyLp>()?;
    m.add_class::<PySolution>()?;
    m.add_class::<PyVarRef>()?;
    m.add_class::<PyLpBuilder>()?;
    m.add_class::<PyLpReopt>()?;
    m.add_function(wrap_pyfunction!(parse_mps, m)?)?;
    m.add_function(wrap_pyfunction!(parse_lp, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(reoptimize, m)?)?;
    m.add_function(wrap_pyfunction!(plugins::load_plugin, m)?)?;
    m.add_function(wrap_pyfunction!(plugins::installed_plugins, m)?)?;
    m.add_function(wrap_pyfunction!(plugins::check_project, m)?)?;
    m.add_function(wrap_pyfunction!(plugins::plugins, m)?)?;
    // The native half of `einheit.form`: one extension module carries both packages, so einheit
    // is linked into the process once. It is registered under its package path, so
    // `from einheit.form import _core` finds it once `einheit._einheit` has been imported.
    let py = m.py();
    let core = PyModule::new(py, "einheit.form._core")?;
    form::register(&core)?;
    m.add("_form_core", &core)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("einheit.form._core", &core)?;
    Ok(())
}
