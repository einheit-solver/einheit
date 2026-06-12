"""Type stubs for the compiled ``einheit._einheit`` extension (PyO3).

Hand-maintained to mirror the Rust bindings in ``crates/einheit-py/src/lib.rs`` so
basedpyright sees a typed surface for the native module. Keep in sync with that file.
"""

from typing import final

__version__: str

@final
class Lp:
    """A linear program: produced by :func:`parse_mps` or :func:`parse_lp`.

    Opaque, read-only handle over the Rust model. Construct with :func:`parse_mps`
    (MPS format) or :func:`parse_lp` (CPLEX / Gurobi LP format) — both produce the
    same canonical representation, consumed by :func:`solve`.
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

    def __repr__(self) -> str: ...

@final
class Solution:
    """The result of a :func:`solve`: a status plus, when optimal, the primal solution."""

    @property
    def status(self) -> str:
        """Wire status: "optimal" | "infeasible" | "unbounded" | "iteration_limit"."""

    @property
    def objective(self) -> float:
        """Optimal objective value in the model's original sense (``NaN`` unless optimal)."""

    @property
    def x(self) -> list[float]:
        """Primal values, length ``n`` (empty unless optimal)."""

    @property
    def iterations(self) -> int:
        """Simplex iterations performed."""

    @property
    def is_optimal(self) -> bool:
        """``True`` iff the solve reached a proven optimum."""

    def __repr__(self) -> str: ...

def parse_mps(text: str) -> Lp:
    """Parse an MPS-format model into an :class:`Lp`. Raises ``ValueError`` on a bad model."""

def parse_lp(text: str) -> Lp:
    """Parse a CPLEX / Gurobi LP-format model into an :class:`Lp`.

    Raises ``ValueError`` on a bad model. Produces the same :class:`Lp` as
    :func:`parse_mps` — the two readers are interchangeable.
    """

def solve(lp: Lp, *, max_iters: int | None = None) -> Solution:
    """Solve ``lp`` and return its :class:`Solution`.

    ``max_iters`` caps simplex iterations (defaults to the Rust solver's default). The
    solve releases the GIL while the CPU-bound simplex runs.
    """
