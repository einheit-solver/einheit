"""Einheit — a linear programming solver, exposed to Python over its Rust core.

Thin wrapper over the compiled ``einheit._einheit`` extension (PyO3). Parse a model,
solve it, and read the result::

    import einheit

    # from an MPS file
    lp  = einheit.parse_mps(open("afiro.mps").read())
    # or from a CPLEX / Gurobi LP-format file
    # lp = einheit.parse_lp(open("model.lp").read())
    # or build programmatically
    # b = einheit.LpBuilder("demo"); x = b.add_var("x", 1.0, 0.0, 10.0)
    # b.add_constraint("c1", [(x, 1.0)], 0.0, 5.0); lp = b.build()

    sol = einheit.solve(lp)                       # dual driver, Rust defaults
    # sol = einheit.solve(lp, driver="primal")     # primal driver
    # sol = einheit.solve(lp, presolve=False)       # without presolve
    if sol.is_optimal:
        print(sol.objective, sol.x)

The native module is the source of truth; this package just re-exports its public
names so ``import einheit`` works and the bundled type stubs apply.
"""

from einheit._einheit import (
    Lp,
    LpBuilder,
    LpReopt,
    Progress,
    Solution,
    VarRef,
    __build__,
    __build_commit__,
    __version__,
    parse_lp,
    parse_mps,
    reoptimize,
    solve,
)

__all__ = [
    "Lp",
    "LpBuilder",
    "LpReopt",
    "Progress",
    "Solution",
    "VarRef",
    "__build__",
    "__build_commit__",
    "__version__",
    "parse_lp",
    "parse_mps",
    "reoptimize",
    "solve",
]
