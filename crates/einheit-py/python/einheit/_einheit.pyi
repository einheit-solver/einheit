"""Type stubs for the compiled ``einheit._einheit`` extension (PyO3).

Hand-maintained to mirror the Rust bindings in ``crates/einheit-py/src/lib.rs`` so
basedpyright sees a typed surface for the native module. Keep in sync with that file.
"""

from typing import final

__version__: str
__build__: str
"""The build this module was compiled from: ``git describe --tags --long --dirty --always`` of the
checkout, or ``"unknown"`` outside a git checkout. ``__version__`` is written once per release and
cannot tell two builds of one release cycle apart; this can."""
__build_commit__: str
"""The full commit hash behind ``__build__``, or ``"unknown"``."""
__build_pgo__: str
"""The profile-guided optimization profile the module was built with: ``"none"``, or ``"fnv64:"``
and a hash of the ``.profdata`` file."""
__build_profile__: str
"""The Cargo profile the module was built with: ``"dist"`` for a wheel or a benchmarked module,
``"release"`` for the fast development profile."""

@final
class Model:
    """A linear program: produced by :func:`parse_mps`, :func:`parse_lp`, or
    :class:`ModelBuilder`.

    Opaque, read-only handle over the Rust model. Construct with :func:`parse_mps`
    (MPS format), :func:`parse_lp` (CPLEX / Gurobi LP format), or
    :meth:`ModelBuilder.build` — all three produce the same canonical representation,
    consumed by :func:`solve`.
    """

    @property
    def num_cols(self) -> int:
        """Number of variables (columns) ``n``."""

    @property
    def num_rows(self) -> int:
        """Number of constraints (rows) ``m``."""

    @property
    def nnz(self) -> int:
        """Number of structural nonzeros in the constraint matrix ``A``."""

    @property
    def name(self) -> str:
        """Instance name (from the MPS ``NAME`` record), informational only."""

    @property
    def col_names(self) -> list[str]:
        """Variable (column) names, index-aligned with a solve's primal ``x``."""

    @property
    def row_names(self) -> list[str]:
        """Constraint (row) names, index-aligned with the rows of ``A``."""

    @property
    def has_integer_vars(self) -> bool:
        """``True`` when any column is integer or binary: :func:`solve` then runs branch and
        bound, unless it is asked to ``relax``."""

    def __repr__(self) -> str: ...

class Solution:
    """The result of a :func:`solve`: a status plus, when optimal, the primal solution."""

    @property
    def status(self) -> str:
        """Wire status.

        An LP solve: ``"optimal"``, ``"infeasible"``, ``"unbounded"`` or ``"iteration_limit"``.
        A MIP solve: ``"optimal"``, ``"infeasible"``, ``"unbounded"``, ``"time_limit"``,
        ``"node_limit"``, ``"gap_limit"`` (proven within ``mip_gap``, never called optimal),
        ``"memory_limit"``, ``"stopped"`` (a controller stopped it) or ``"unknown"``.
        """

    @property
    def objective(self) -> float:
        """Objective value in the model's original sense.

        An LP solve: the optimum, ``NaN`` unless optimal. A MIP solve: the best verified
        incumbent, also on a limit stop; ``NaN`` when there is none.
        """

    @property
    def x(self) -> list[float]:
        """Primal values, length ``n``: the optimum of an LP, or a MIP's best verified
        incumbent; empty when there is none."""

    @property
    def iterations(self) -> int:
        """Simplex iterations performed (over every node LP, for a MIP solve)."""

    @property
    def nodes(self) -> int | None:
        """Branch-and-bound nodes processed; ``None`` for an LP solve."""

    @property
    def dual_bound(self) -> float | None:
        """The proven bound on the optimum (model sense) a MIP solve reached; ``None`` for an
        LP solve."""

    @property
    def gap(self) -> float | None:
        """The relative gap between :attr:`objective` and :attr:`dual_bound`: ``0.0`` when
        optimal, ``inf`` with no incumbent; ``None`` for an LP solve."""

    @property
    def basis(self) -> list[str]:
        """Per-variable basis statement, length ``n + m`` (structurals then logicals).

        Entries are ``"basic"`` / ``"lower"`` / ``"upper"`` / ``"free"``. Hand this back to
        :func:`reoptimize` as a child node's warm start.
        """

    @property
    def refactorizations(self) -> int:
        """LU rebuilds during the solve — the cost term that dominates SHORT warm re-solves."""

    @property
    def wall_secs(self) -> float:
        """Solve-only wall seconds (the model is already parsed, so parse is excluded)."""

    @property
    def stop_reason(self) -> str:
        """Why the solve stopped.

        One of ``"concluded"``, ``"iteration_cap"``, ``"time_limit"``, ``"singular_basis"``,
        ``"early_abandon"``, ``"infeasible_point"``, ``"refactor_churn"``, ``"stopped"`` (a
        controller ended the solve), ``"unattributed"``. A MIP solve reports ``"concluded"``
        for a proof and its :attr:`status` otherwise.

        :attr:`status` alone cannot say: a solve that exhausts ``time_limit`` and one that
        exhausts ``max_iters`` both report ``"iteration_limit"``, and a caller measuring node
        throughput needs to tell a deadline it set from a solve that genuinely would not
        converge. A numerical exit (``"singular_basis"``, ``"infeasible_point"``,
        ``"refactor_churn"``) is a third thing again.
        """

    @property
    def stopped_by(self) -> str | None:
        """The controller that stopped the solve when :attr:`stop_reason` is ``"stopped"``."""

    @property
    def backend(self) -> str:
        """The backend that solved, by qualified name: ``"simplex"`` unless
        :func:`solve` named a plugin's backend."""

    @property
    def plugin(self) -> str:
        """The backend's plugin as ``"name@version"``."""

    @property
    def pricer(self) -> str | None:
        """The pricer a warm child on :class:`LpReopt` ran — ``"devex"``, ``"steepest"`` or
        ``"dantzig"`` — and ``None`` on a cold solve."""

    @property
    def budget_abort(self) -> int | None:
        """The warm child's pivot-budget abort (``reopt_pivot_budget``): the pivots the aborted
        Devex child discarded before the node was re-entered on steepest-edge, ``None`` when no
        abort happened."""

    @property
    def tau_abort(self) -> int | None:
        """The warm child's τ-cost abort: the pivots the aborted steepest-edge child discarded
        before the node was re-entered on Devex, ``None`` when no abort happened."""

    @property
    def reopt_form(self) -> str | None:
        """The form a warm child on :class:`LpReopt` was re-solved in: ``"primal"`` (the model as
        given, the dual simplex from the parent's basis) or ``"dual"`` (the small-basis child on
        the model's LP dual); ``None`` on a cold solve and on :func:`reoptimize`."""

    @property
    def reopt_race(self) -> int | None:
        """On the dive's first child, when the handle raced both forms on it: the pivots the other
        form spent; ``None`` on every other solve."""

    @property
    def reopt_race_work(self) -> int | None:
        """Beside :attr:`reopt_race`: the work the other form spent in the race; ``None`` on every
        other solve."""

    @property
    def dse_weights(self) -> list[float] | None:
        """The dual steepest-edge weight of each row at the end of an LP solve, beside
        :attr:`basic_vars`: what :meth:`LpReopt.set_root_edge_weights` takes. Only for a
        dual-simplex solve with ``presolve=False``, which ran on the model as given; ``None``
        otherwise."""

    @property
    def basic_vars(self) -> list[int]:
        """The variable basic in each row at the end of an LP solve (an index into the ``n + m``
        structurals then logicals), beside :attr:`dse_weights`; empty whenever
        :attr:`dse_weights` is ``None``."""

    @property
    def is_optimal(self) -> bool:
        """``True`` iff the solve reached a proven optimum."""

    @property
    def farkas_ray(self) -> list[float] | None:
        """Farkas / dual infeasibility certificate.

        Non-``None`` only when the **dual driver** concludes ``status == "infeasible"``.
        The vector ``y`` (length ``m``) proves the primal is infeasible: ``yᵀA ≤ 0 < yᵀb``.
        ``None`` under the primal driver and for any non-infeasible status.
        """

    def __repr__(self) -> str: ...

@final
class VarRef:
    """Opaque handle to a variable inside an :class:`ModelBuilder`.

    Returned by :meth:`ModelBuilder.add_var` and passed back into
    :meth:`ModelBuilder.add_constraint` to name the variable's coefficient. The index is
    the variable's column position ``j`` in the :class:`Model` that
    :meth:`ModelBuilder.build` will produce.
    """

    @property
    def index(self) -> int:
        """Column index ``j`` of this variable in the built :class:`Model` (``0 … n-1``)."""

    def __repr__(self) -> str: ...

class ModelBuilder:
    """Fluent builder for constructing an :class:`Model` programmatically.

    Add variables (each returns a :class:`VarRef`), add constraints that reference
    those variables, optionally set the objective sense and a constant offset, then
    call :meth:`build` to get an :class:`Model` ready for :func:`solve`.

    Example::

        import einheit, math

        b = einheit.ModelBuilder("demo")
        b.sense("maximize")
        x = b.add_var("x", 3.0, 0.0, math.inf)
        y = b.add_var("y", 2.0, 0.0, math.inf)
        b.add_constraint("c1", [(x, 1.0), (y, 1.0)], -math.inf, 4.0)
        b.add_constraint("c2", [(x, 1.0), (y, 3.0)], -math.inf, 6.0)
        lp  = b.build()
        sol = einheit.solve(lp)
        assert sol.is_optimal and abs(sol.objective - 12.0) < 1e-6
    """

    def __init__(self, name: str = "") -> None:
        """Create a new, empty builder.

        ``name`` is the optional instance name (informational; appears as
        :attr:`Model.name` after :meth:`build`).
        """

    def sense(self, sense: str) -> None:
        """Set the objective sense: ``"minimize"`` (default) or ``"maximize"``.

        Raises ``ValueError`` for any other string.
        """

    def objective_offset(self, offset: float) -> None:
        """Set the constant objective term ``c₀`` added to ``cᵀx`` (default ``0``)."""

    def add_var(
        self, name: str, obj: float, lower: float, upper: float, *, integer: bool = False
    ) -> VarRef:
        """Add a variable and return its opaque :class:`VarRef`.

        Parameters:
            name: Column label (appears in :attr:`Model.col_names`).
            obj: Objective coefficient.
            lower: Lower bound; use ``-math.inf`` for no lower bound.
            upper: Upper bound; use ``math.inf`` for no upper bound.
            integer: Restrict the variable to integer values (binary when its bounds are
                ``[0, 1]``). A model with an integer variable is solved by branch and bound.

        Variables are numbered ``0, 1, …`` in the order they are added.
        """

    def add_constraint(
        self,
        name: str,
        coeffs: list[tuple[VarRef, float]],
        lower: float,
        upper: float,
    ) -> None:
        """Add a ranged constraint ``lower ≤ Σ coeff·var ≤ upper``.

        Parameters:
            name: Row label (appears in :attr:`Model.row_names`).
            coeffs: List of ``(VarRef, float)`` pairs — one per nonzero column.
            lower: Constraint lower bound; use ``-math.inf`` for a ``≤`` row.
            upper: Constraint upper bound; use ``math.inf`` for a ``≥`` row.

        Equality constraints set ``lower == upper``. A :class:`VarRef` from a
        *different* builder is accepted silently here but causes :meth:`build` to
        raise ``ValueError``.
        """

    def build(self) -> Model:
        """Validate and pack the accumulated variables and constraints into an :class:`Model`.

        Raises ``ValueError`` on:
          - a constraint that references a :class:`VarRef` from a *different* builder,
          - any variable or constraint whose ``lower > upper`` (an empty interval).

        After a successful call the builder is reset to empty.
        """

def parse_mps(text: str) -> Model:
    """Parse an MPS-format model into an :class:`Model`. Raises ``ValueError`` on a bad model."""

def parse_lp(text: str) -> Model:
    """Parse a CPLEX / Gurobi LP-format model into an :class:`Model`.

    Raises ``ValueError`` on a bad model. Produces the same :class:`Model` as
    :func:`parse_mps` — the two readers are interchangeable.
    """

def solve(
    lp: Model,
    *,
    max_iters: int | None = None,
    time_limit: float | None = None,
    driver: str | None = None,
    presolve: bool | None = None,
    edge_weight: str | None = None,
    backend: str | None = None,
    observers: list[str] | None = None,
    controllers: list[str] | None = None,
    plugin_settings: dict[str, dict[str, bool | int | float | str]] | None = None,
    dual_pricer: str | None = None,
    primal_pricer: str | None = None,
    ratio_test: str | None = None,
    relax: bool = False,
    node_limit: int | None = None,
    mip_gap: float | None = None,
    workers: int | None = None,
    racers: int | float | str | None = None,
    heuristic_workers: int | float | str | None = None,
    jumpers: int | float | str | None = None,
    brancher: str | None = None,
    heuristics: list[str] | None = None,
    separators: list[str] | None = None,
    lazy: list[str] | None = None,
) -> Solution:
    """Solve ``lp`` and return its :class:`Solution`.

    A model with integer or binary columns (:attr:`Model.has_integer_vars`) is solved by **branch
    and bound** — a preview whose interfaces and defaults may change — unless ``relax`` is true,
    which solves its continuous relaxation. A MIP solve reads ``time_limit``, ``presolve`` (the
    MIP search's presolve), ``observers``, ``controllers``, ``plugin_settings`` and the MIP-only
    arguments below; the LP-only ``max_iters``, ``driver``, ``edge_weight``, ``backend``,
    ``dual_pricer``, ``primal_pricer`` and ``ratio_test`` raise ``ValueError`` on it, as the
    MIP-only arguments do on an LP solve.

    A model with a constraint matrix entry above ``1e15`` in absolute value raises
    ``ValueError`` before the solve starts: a coefficient that large leaves no precision for
    the rest of its row, so no answer on it could be trusted. Rescale the model.

    All keyword arguments default to ``None``, which defers to the Rust
    ``Options::default()`` — no Python-side values are hardcoded, so the Python
    surface tracks any future Rust default change automatically.

    Parameters:
        max_iters: Cap simplex iterations; ``"iteration_limit"`` status when hit.
        time_limit: Wall deadline in seconds. Also reports ``"iteration_limit"`` when hit, so
            read :attr:`Solution.stop_reason` to tell the two apart. Must be finite and
            greater than zero; ``None`` (the default) means no deadline.
        driver: ``"primal"`` or ``"dual"``. ``None`` uses the Rust default.
        presolve: ``True`` / ``False``. ``None`` uses the Rust default.
        edge_weight: ``"dantzig"`` or ``"steepest"`` (dual steepest-edge pricing).
            ``None`` uses the Rust default.
        backend: A plugin's LP backend by name, such as ``"my-plugin.fast"``. ``None`` is the
            built-in simplex. A plugin backend solves the model as given: the options above
            belong to the built-in simplex, and only the limits reach it.
        observers: Plugin observers by name, in order.
        controllers: Plugin controllers by name, in order.
        plugin_settings: ``{item: {key: value}}`` by qualified item name, each item's settings
            for this call, starting from its defaults. On a MIP solve, the item is a selected
            component named as it was selected (``{"reliability": {"chain": False}}``).
        dual_pricer: The dual simplex's leaving-row rule by name: einheit's own
            (``"steepest"``, ``"devex"``, ``"dantzig"``) or a plugin's (``"my-plugin.rule"``).
            Naming it together with ``edge_weight`` is refused, since both choose the rule.
        primal_pricer: The primal loops' entering-variable rule by name: einheit's own
            (``"devex"``, the default, ``"dantzig"``) or a plugin's.
        ratio_test: The primal loops' ratio test by name: einheit's own (``"harris"``, the
            default, ``"standard"``) or a plugin's.
        relax: Solve a model with integer columns as its continuous relaxation.
        node_limit: MIP: stop after this many branch-and-bound nodes (``"node_limit"``).
        mip_gap: MIP: stop once the relative gap is at most this, in ``[0, 1)``
            (``"gap_limit"``).
        workers: MIP: every thread the search runs on; one per physical core by default.
            With one, the search is the same run to run.
        racers: MIP: workers that search the tree: a count, a fraction of the workers, or
            ``"auto"``, what the heuristic workers leave.
        heuristic_workers: MIP: workers that run the heuristics queue: a count, a fraction of
            the workers, or ``"auto"``, what the racers leave when given and otherwise one.
        jumpers: MIP: racers that visit the heuristics queue while it is full: a count, a
            fraction of the racers, or ``"auto"``, none. Thread options that do not add up
            raise ``ValueError``.
        brancher: MIP: the branching rule by name, einheit's own (``"reliability"``, the
            default, ``"pseudocost"``, ``"most-fractional"``) or a plugin's.
        heuristics: MIP: the primal heuristics by name (``"fix_propagate"``, ``"pump"``,
            ``"dive"``, ``"sub_mip"``, or a plugin's).
        separators: MIP: the root cut loop's separators by name (``"cmir"``,
            ``"aggregation"``, ``"gmi"``, ``"indicator"``, ``"clique"``, ``"zero_half"``, or a
            plugin's).
        lazy: MIP: lazy-constraint checks by name, a plugin's.

    The plugin names come from the plugins installed in the user plugin folder; the ``einheit``
    package loads the ones a solve names before it runs (see :func:`einheit.plugins`).

    Raises ``ValueError`` on an unrecognised ``driver`` or ``edge_weight`` string, an unknown
    plugin part, or a setting a plugin does not declare or of the wrong type, before the solve
    starts.
    Releases the GIL while the CPU-bound simplex runs.
    """

def reoptimize(
    lp: Model,
    basis: list[str],
    bound_changes: list[tuple[int, float, float]],
    *,
    max_iters: int | None = None,
    time_limit: float | None = None,
) -> Solution:
    """Re-solve ``lp`` under a child node's bounds by **dual warm start** from a parent basis.

    The entry a branch-and-bound search takes on every branch, and the one a cold-start
    benchmark never exercises: after a bound change the parent basis is still dual feasible,
    so the dual simplex resumes from it — typically in a handful of iterations — rather than
    rebuilding from an all-slack start.

    Parameters:
        basis: the parent's :attr:`Solution.basis`, length ``n + m``.
        bound_changes: the node's **absolute** bounds as ``(col, lo, hi)``, overriding ``lp``'s.
            Use ``float("inf")`` / ``float("-inf")`` for infinite sides.
        max_iters: cap simplex iterations; ``None`` uses the Rust default.
        time_limit: wall deadline in seconds, the guard rail for a re-solve that will not
            converge. Reports ``"iteration_limit"`` when hit, so read
            :attr:`Solution.stop_reason` to tell a deadline from a genuine iteration cap.

    The driver is pinned to dual (warm start's entry requirement) and presolve is **not**
    applied — the caller owns the model space, as a branch-and-bound driver does.

    Raises ``ValueError`` on a malformed basis string, a wrong basis length, or an
    out-of-range column index. Releases the GIL while the CPU-bound simplex runs.
    """

class LpReopt:
    """The persistent warm-start handle: :func:`reoptimize` with one solver kept alive.

    A child warm-started from the basis the handle already holds — a plunge from the node it
    just solved — skips the solver's internal-form rebuild and the cold factorize and continues
    on the parent's LU and steepest-edge weights, as a branch-and-bound's LP engine does. Any
    other basis restores and factorizes exactly as :func:`reoptimize` does. Same arguments,
    same :class:`Solution`; ``refactorizations == 0`` on such a child is the observable.
    One handle per model: it is bound to ``lp`` at construction.
    """

    def __init__(self, lp: Model) -> None: ...
    @property
    def is_warm(self) -> bool:
        """Whether a previous call's solver is held: the next call on its basis is fast."""

    def clear(self) -> None:
        """Drop the held solver; the next call rebuilds from scratch."""

    def set_root_pivots(self, pivots: int) -> None:
        """Tell the handle the dive's root pivot count — the Devex child's pivot budget when
        ``reopt_pivot_budget`` is on. Without it no budget is armed."""

    def set_root_edge_weights(self, row_weights: list[float], basic_vars: list[int]) -> None:
        """Tell the handle the root solve's dual steepest-edge weights, :attr:`Solution.dse_weights`
        and :attr:`Solution.basic_vars` of a ``presolve=False`` solve. The small-basis child (a
        warm child re-solved on the model's LP dual) seeds its primal steepest-edge frame from
        them; without them it starts from unit weights. Raises ``ValueError`` when the lists
        differ in length, a variable is out of range or a weight is negative or not finite."""

    def reoptimize(
        self,
        basis: list[str],
        bound_changes: list[tuple[int, float, float]],
        *,
        max_iters: int | None = None,
        time_limit: float | None = None,
        reopt_pivot_budget: bool = False,
        reopt_pivot_budget_ratio: float | None = None,
        dual_form: str | None = None,
        dual_steepest_edge: bool = False,
    ) -> Solution:
        """Re-solve the handle's model under a child node's bounds from ``basis``.

        See :func:`reoptimize` for the parameters and the errors; the handle adds the reuse
        and ``reopt_pivot_budget``: with it on, a child priced on Devex gets a pivot budget
        equal to the root's count (:meth:`set_root_pivots`) times ``reopt_pivot_budget_ratio``
        (finite and ``>= 0``; ``None`` keeps the Rust default), and is re-entered on
        steepest-edge when it spends it; :attr:`Solution.budget_abort` and
        :attr:`Solution.pricer` say what happened. ``dual_form`` is the setting
        ``lp.simplex.dive.dual_form.mode``: ``"auto"`` (``None`` keeps it, the default) races the
        model as given against its LP dual on a tall model's first child, ``"on"`` re-solves on
        the LP dual, ``"off"`` never; :attr:`Solution.reopt_form` says which ran.
        ``dual_steepest_edge`` is ``lp.simplex.dive.dual_form.steepest_edge``: the child on the
        LP dual prices on the mirror of the dual steepest edge, seeded from
        :meth:`set_root_edge_weights` (off by default: it prices on the inherited Devex frame,
        which reads no root weights). Releases the GIL while the CPU-bound simplex runs.
        """

def _load_plugin(path: str) -> tuple[str, str]:
    """Load the plugin library at ``path`` once; returns its name and version. Internal:
    :func:`einheit.load_plugin` wraps it."""

def _installed_plugins() -> tuple[list[tuple[str | None, str, str | None]], list[str]]:
    """The user plugin folder's plugins as ``(name, library, version)``, without loading any, and
    the warnings for what it holds but cannot offer. Internal: the ``einheit`` package reads it."""

def _check_project() -> str | None:
    """Why the project file's plugin list refuses what is installed, or ``None``. Internal."""

def _plugins() -> list[dict[str, object]]:
    """Every loaded plugin as a dict. Internal: :func:`einheit.plugins` wraps it."""
