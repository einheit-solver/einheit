"""Einheit — a racing LP/MIP solver, exposed to Python over its Rust core.

Thin wrapper over the compiled ``einheit._einheit`` extension (PyO3). Parse a model,
solve it, and read the result::

    import einheit

    # from an MPS file
    lp  = einheit.parse_mps(open("afiro.mps").read())
    # or from a CPLEX / Gurobi LP-format file
    # lp = einheit.parse_lp(open("model.lp").read())

    sol = einheit.solve(lp)
    if sol.is_optimal:
        print(sol.objective, sol.x)

The native module is the source of truth; this package just re-exports its public
names so ``import einheit`` works and the bundled type stubs apply.
"""

from einheit._einheit import (
    Lp,
    Solution,
    __version__,
    parse_lp,
    parse_mps,
    solve,
)

__all__ = ["Lp", "Solution", "__version__", "parse_lp", "parse_mps", "solve"]
