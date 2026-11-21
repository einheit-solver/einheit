"""Einheit — a linear and mixed-integer programming solver, exposed to Python over its Rust core.

Thin wrapper over the compiled ``einheit._einheit`` extension (PyO3). Parse a model,
solve it, and read the result::

    import einheit

    # from an MPS file
    lp  = einheit.parse_mps(open("afiro.mps").read())
    # or from a CPLEX / Gurobi LP-format file
    # lp = einheit.parse_lp(open("model.lp").read())
    # or build programmatically
    # b = einheit.ModelBuilder("demo"); x = b.add_var("x", 1.0, 0.0, 10.0)
    # b.add_constraint("c1", [(x, 1.0)], 0.0, 5.0); lp = b.build()

    sol = einheit.solve(lp)                       # dual driver, Rust defaults
    # a model with integer columns is solved by branch and bound (a preview):
    # sol = einheit.solve(mip, time_limit=60, mip_gap=1e-4); print(sol.nodes, sol.gap)
    # sol = einheit.solve(mip, relax=True)         # its continuous relaxation
    # sol = einheit.solve(lp, driver="primal")     # primal driver
    # sol = einheit.solve(lp, presolve=False)       # without presolve
    if sol.is_optimal:
        print(sol.objective, sol.x)

Plugins are shared libraries installed with ``cargo einheit install``; a solve selects their parts
by name::

    sol = einheit.solve(
        lp, backend="my-plugin.fast", plugin_settings={"my-plugin.fast": {"depth": 3}}
    )
    print(einheit.plugins())

The native module is the source of truth; this package just re-exports its public
names so ``import einheit`` works and the bundled type stubs apply.
"""

from einheit._einheit import (
    LpReopt,
    Model,
    ModelBuilder,
    Solution,
    VarRef,
    __build__,
    __build_commit__,
    __build_pgo__,
    __build_profile__,
    __version__,
    parse_lp,
    parse_mps,
    reoptimize,
)
from einheit._plugins import (
    ItemInfo,
    PluginError,
    PluginInfo,
    PluginWarning,
    PreviewWarning,
    Setting,
    configure_plugins,
    load_plugin,
    plugins,
    solve,
)

__all__ = [
    "ItemInfo",
    "LpReopt",
    "Model",
    "ModelBuilder",
    "PluginError",
    "PluginInfo",
    "PluginWarning",
    "PreviewWarning",
    "Setting",
    "Solution",
    "VarRef",
    "__build__",
    "__build_commit__",
    "__build_pgo__",
    "__build_profile__",
    "__version__",
    "configure_plugins",
    "load_plugin",
    "parse_lp",
    "parse_mps",
    "plugins",
    "reoptimize",
    "solve",
]
