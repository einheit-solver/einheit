"""Einheit — a racing LP/MIP solver, exposed to Python over its Rust core.

Thin wrapper over the compiled ``einheit._einheit`` extension (PyO3). Parse an MPS
model, solve it, and read the result::

    import einheit

    lp = einheit.parse_mps(open("afiro.mps").read())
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
    parse_mps,
    solve,
)

__all__ = ["Lp", "Solution", "__version__", "parse_mps", "solve"]
