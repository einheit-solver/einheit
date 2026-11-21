---
title: Native Python API
description: parse_mps, parse_lp, ModelBuilder, solve, and the Model / Solution objects.
sidebar:
  order: 3
---

The `einheit` package exposes the LP solver directly — no modelling layer, no extra dependencies.

## Quick start

```python
import einheit

lp = einheit.parse_mps(open("afiro.mps").read())
print(f"rows={lp.num_rows}, cols={lp.num_cols}, nnz={lp.nnz}")

sol = einheit.solve(lp)   # releases the GIL while the simplex runs

if sol.is_optimal:
    print("objective:", sol.objective)
    print("iterations:", sol.iterations)
    for name, value in zip(lp.col_names, sol.x):   # sol.x aligns with lp.col_names
        if abs(value) > 1e-9:
            print(f"  {name} = {value}")
else:
    print("status:", sol.status)
```

## Readers

### `parse_mps(text: str) -> Model`

Parse an [MPS](/formats/mps/) model. Raises `ValueError` on a bad model.

### `parse_lp(text: str) -> Model`

Parse a [CPLEX / Gurobi LP-format](/formats/lp/) model. Raises `ValueError` on a bad model.

Both produce the same `Model` — the two readers are interchangeable, so nothing downstream needs to
know which one ran.

## `solve`

```python
def solve(
    lp: Model,
    *,
    max_iters: int | None = None,
    time_limit: float | None = None,    # seconds
    driver: str | None = None,          # "primal" | "dual"
    presolve: bool | None = None,
    edge_weight: str | None = None,     # "dantzig" | "steepest"
) -> Solution
```

Every keyword defaults to `None`, which **defers to the Rust `Options::default()`**. No Python-side
default is hardcoded, so the binding tracks a future Rust default change automatically.

Raises `ValueError` on a `time_limit` that is not finite and positive, and on an unrecognised `driver` or `edge_weight` string. Releases the GIL while the
CPU-bound simplex runs, so it does not block other Python threads.

```python
sol = einheit.solve(lp, max_iters=1000)
if sol.status == "iteration_limit":
    print("hit the cap after", sol.iterations, "iterations")
```

## `Model`

An opaque, read-only handle over the Rust model.

| Property | Type | Notes |
| --- | --- | --- |
| `num_cols` | `int` | Number of variables `n`. |
| `num_rows` | `int` | Number of constraints `m`. |
| `nnz` | `int` | Structural nonzeros in `A`. |
| `name` | `str` | Instance name; informational. |
| `col_names` | `list[str]` | Index-aligned with a solve's `x`. |
| `row_names` | `list[str]` | Index-aligned with the rows of `A`. |

## `Solution`

| Property | Type | Notes |
| --- | --- | --- |
| `status` | `str` | `"optimal"` \| `"infeasible"` \| `"unbounded"` \| `"iteration_limit"`. |
| `objective` | `float` | The optimum in the model's **original** sense. `NaN` unless optimal. |
| `x` | `list[float]` | Primal values, length `n`. Empty unless optimal. |
| `iterations` | `int` | Simplex iterations performed. |
| `is_optimal` | `bool` | `True` iff the solve reached a **proven** optimum. |
| `farkas_ray` | `list[float] \| None` | Infeasibility certificate `y` (length `m`) with `yᵀA ≤ 0 < yᵀb`. Non-`None` only when the **dual** driver concludes `"infeasible"`. |
| `basis` | `list[str]` | The final basis, length `n + m`. Hand it to [`reoptimize`](#warm-start-reoptimize-and-lpreopt) as a child's warm start. |
| `stop_reason` | `str` | Why the loop stopped: `"concluded"`, `"iteration_cap"`, `"time_limit"`, `"singular_basis"` and others. Read this before treating `"iteration_limit"` as a timeout. |
| `refactorizations` | `int` | Basis refactorizations performed. |
| `wall_secs` | `float` | Solve-only wall time, on the solver's own clock. |
| `pricer` | `str \| None` | The pricer a warm child actually ran. `None` on a cold solve. |
| `budget_abort` | `int \| None` | The pivot budget a warm re-solve aborted at, when one did. |
| `reopt_form` | `str \| None` | The form an `LpReopt` child was re-solved in: `"primal"` (the model as given) or `"dual"` (the model's LP dual). `None` on a cold solve and on `reoptimize`. |
| `reopt_race` | `int \| None` | On the first child of a tall model, which `LpReopt` re-solves in both forms: the pivots the other form spent. `None` on every other solve. |
| `reopt_race_work` | `int \| None` | Beside `reopt_race`: the work the other form spent. |
| `dse_weights` | `list[float] \| None` | Each row's dual steepest-edge weight at the end of a dual-simplex solve with `presolve=False`. Pass it to `LpReopt.set_root_edge_weights`. `None` otherwise. |
| `basic_vars` | `list[int]` | The variable basic in each row (an index into the `n + m` structurals then logicals), beside `dse_weights`. Empty when `dse_weights` is `None`. |

:::caution[`"iteration_limit"` is not a proof, and not only a cap]
It is the status for every non-concluding exit — the two caps, but also a numerical one such as an
unrepairable basis, and a solve that reached an optimum and then failed the final feasibility audit.
`stop_reason` says which. Check `is_optimal` rather than assuming a non-error return means an
answer.
:::

## `ModelBuilder`

Construct a model programmatically. Add variables (each returns an opaque `VarRef`), reference them
in constraints, then build.

```python
import einheit, math

b = einheit.ModelBuilder("demo")
b.sense("maximize")                      # "minimize" (default) | "maximize"
b.objective_offset(0.0)                  # the constant term c₀

x = b.add_var("x", 3.0, 0.0, math.inf)   # name, objective coeff, lower, upper
y = b.add_var("y", 2.0, 0.0, math.inf)

b.add_constraint("c1", [(x, 1.0), (y, 1.0)], -math.inf, 4.0)   # lower ≤ Σ coeff·var ≤ upper
b.add_constraint("c2", [(x, 1.0), (y, 3.0)], -math.inf, 6.0)

lp = b.build()
sol = einheit.solve(lp)
assert sol.is_optimal and abs(sol.objective - 12.0) < 1e-6
```

### Methods

| Method | Notes |
| --- | --- |
| `ModelBuilder(name="")` | Optional instance name; becomes `Model.name`. |
| `sense(str)` | `"minimize"` (default) or `"maximize"`. `ValueError` otherwise. |
| `objective_offset(float)` | The constant term `c₀` added to `cᵀx`. Default `0`. |
| `add_var(name, obj, lower, upper) -> VarRef` | Use `±math.inf` for a missing bound. Variables are numbered in addition order. |
| `add_constraint(name, coeffs, lower, upper)` | `coeffs` is a list of `(VarRef, float)` pairs, one per nonzero. `lower == upper` is an equality; `-inf`/`inf` give `≤`/`≥`. |
| `build() -> Model` | Validate and pack into CSC. Resets the builder to empty. |

`VarRef.index` is the variable's column position `j` in the built `Model`.

`build()` raises `ValueError` on:

- a constraint referencing a `VarRef` from a **different** builder (accepted silently at
  `add_constraint`, reported at `build`, so one misuse fails the whole build rather than panicking
  mid-construction);
- any variable or constraint whose `lower > upper` — an empty interval is malformed input, not an
  infeasible model.

## Warm start: `reoptimize` and `LpReopt`

Re-solve under changed column bounds from a parent basis. This is what a branch-and-bound code
calls at every node, and what you call when your own loop changes bounds.

```python
def reoptimize(
    lp: Model,
    basis: list[str],                              # the parent's Solution.basis, length n + m
    bound_changes: list[tuple[int, float, float]], # absolute (col, lo, hi), overriding lp's
    *,
    max_iters: int | None = None,
    time_limit: float | None = None,
) -> Solution
```

After a bound change the parent basis is still dual feasible, so the dual simplex resumes from it,
typically in a handful of iterations, rather than rebuilding from an all-slack start.

The driver is pinned to **dual** — warm start's entry requirement — and **presolve is not applied**:
the caller owns the model space. Use `float("inf")` and `float("-inf")` for infinite bound sides.
Raises `ValueError` on a malformed or wrong-length basis string, or an out-of-range column index.

`LpReopt(lp)` is the same thing with one solver kept alive across calls. A child warm-started from
the basis the handle already holds — a plunge from the node it just solved — skips the internal-form
rebuild and the cold factorize; any other basis restores and factorizes exactly as `reoptimize`
does.

| Member | What it does |
| --- | --- |
| `LpReopt(lp)` | Bind a handle to one model. |
| `reoptimize(basis, bound_changes, *, max_iters=None, time_limit=None, reopt_pivot_budget=False, reopt_pivot_budget_ratio=None, dual_form=None, dual_steepest_edge=False)` | Warm re-solve, with the same arguments and `Solution` as the module-level `reoptimize`. `reopt_pivot_budget` gives a child priced on Devex a pivot budget of the root's pivot count times `reopt_pivot_budget_ratio`. `dual_form` is the setting `lp.simplex.warm_start.dual_form`: `"auto"` (the default) re-solves a tall model's first child in both forms and keeps the faster one, `"on"` re-solves on the model's LP dual, and `"off"` never does. `dual_steepest_edge` is `lp.simplex.warm_start.dual_steepest_edge`: a child on the LP dual prices on steepest edge, seeded from `set_root_edge_weights`. |
| `is_warm` | Property: `True` when a solver from a previous call is held, so the next call on its basis takes the fast path. |
| `clear()` | Drop the held solver; the next call rebuilds from scratch. |
| `set_root_pivots(pivots)` | Set the root pivot count that `reopt_pivot_budget` scales. Without it no budget is set. |
| `set_root_edge_weights(row_weights, basic_vars)` | Pass the root solve's `dse_weights` and `basic_vars` (from a `presolve=False` solve). A child on the LP dual that prices on steepest edge starts from them; without them it starts from unit weights. |

A `time_limit` that is hit reports `"iteration_limit"`, so read `Solution.stop_reason` to tell a
deadline from a genuine iteration cap.

## Integer models

`solve` on a model with integer or binary columns runs the [MILP solver](/python/mip/), a
preview, and `solve(lp, relax=True)` solves the continuous relaxation with the LP solver. The MIP
arguments and the MIP fields of `Solution` are described in [MILP from Python](/python/mip/).

## What is not exposed

- **Duals and reduced costs.**
- **The other ~80 solver options.** Use the [CLI](/cli/lp/) or the
  [Rust library](/library/embedding/).
