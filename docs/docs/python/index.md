# Python bindings

Einheit exposes its LP solver to Python through a thin [PyO3](https://pyo3.rs) extension
module. The native solver runs as compiled Rust; Python just drives it.

Three ways to use it:

- **Native API** — `import einheit`, call `parse_mps` + `solve` directly.
- **PuLP backend** — solve a PuLP model with `prob.solve(EinheitSolver())`.
- **Pyomo backend** — `pyo.SolverFactory("einheit").solve(m)`.

See [Install](install.md) to get the package, [Native API](native-api.md) for the core
interface, and [PuLP](pulp.md) / [Pyomo](pyomo.md) for the modeling-language backends.

## Scope and gaps

Einheit solves **linear programs** today.  Integer / binary variables, SOS constraints,
and quadratic terms are not yet supported; a model that contains them is **rejected with a
clear error** rather than silently relaxed.  Dual variables and reduced costs are not yet
surfaced by the bindings (issue #22 / #23).  See
[Limitations & roadmap](../limitations-and-roadmap.md) for the full picture.
