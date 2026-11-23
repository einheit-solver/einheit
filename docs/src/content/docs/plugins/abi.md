---
title: The plugin ABI
description: The C interface between einheit and a plugin library — the entry function, the descriptor, versioning, the function tables, memory and thread rules — for plugins written in C, C++ or any language that exports C functions.
sidebar:
  order: 9
---

einheit and a plugin library communicate through a C interface. A Rust plugin written with
`einheit-plugin-sdk` uses it without seeing it. This page is for plugins written in another
language, and for anyone who needs the exact rules.

The C header is `include/einheit_plugin.h` in the `einheit-plugin-sdk` crate. It is generated from
the crate's Rust definitions, so the two always agree. Every type and constant below is declared
there with its documentation. The guides for [C](/plugins/c/) and [C++](/plugins/cpp/) build on it,
and [Building and packaging](/plugins/building/) describes the CMake package that installs it.

## The entry function

A plugin library exports one function:

```c
EH_PLUGIN_EXPORT const EhPlugin *einheit_plugin_entry(void);
```

The header declares it; `EH_PLUGIN_EXPORT` marks it as exported when the rest of the library is
built with hidden visibility. It returns a descriptor that stays valid while the library is loaded, and the same descriptor on
every call. einheit calls it once, when it loads the library.

## The descriptor

`EhPlugin` holds:

| Field | Meaning |
| --- | --- |
| `size` | `sizeof(EhPlugin)` as the plugin was compiled |
| `abi_major`, `abi_minor` | the ABI version the plugin was built for: `EH_ABI_MAJOR`, `EH_ABI_MINOR` |
| `name`, `version` | the plugin's name and version |
| `items`, `n_items` | its items (`EhItem`) |

Each `EhItem` has a `kind`, a `name`, a `table` for its kind, the settings it declares (`settings`,
`n_settings`), and a `data` pointer the plugin owns, which einheit passes back to the table's
`create`. Item names are unique within a plugin, whatever their kind.

| Kind | Table | Required functions |
| --- | --- | --- |
| `"lp-backend"` | `EhLpBackendTable` | `create`, `destroy`, `solve` |
| `"observer"` | `EhObserverTable` | `create`, `destroy` |
| `"controller"` | `EhControllerTable` | `create`, `destroy` |
| `"dual-pricer"` | `EhDualPricerTable` | `create`, `destroy`, `choose` |
| `"primal-pricer"` | `EhPrimalPricerTable` | `create`, `destroy`, `choose` |
| `"ratio-test"` | `EhRatioTestTable` | `create`, `destroy`, `choose` |
| `"mip-brancher"` | `EhMipBrancherTable` | `create`, `destroy`, `branch` |
| `"mip-heuristic"` | `EhMipHeuristicTable` | `create`, `destroy`, `run` |
| `"mip-separator"` | `EhMipSeparatorTable` | `create`, `destroy`, `separate` |
| `"mip-lazy"` | `EhMipLazyTable` | `create`, `destroy`, `check` |

An observer's events, a controller's polls, a dual pricer's `requests`, `start`, `resume`,
`phase_start`, `update` and `refactorized`, a primal pricer's `requests`, `start` and `update`, and
a ratio test's `reset` and `on_step` are optional: a null function is not called. An item
of a kind einheit does not know is kept and listed, and never called.

## Versioning

einheit loads a plugin only when its `abi_major` equals `EH_ABI_MAJOR`. While the major version is
0, the minor version must match too.

Every descriptor, item, table and struct passed across starts with its `size` in bytes. A later
minor version only appends fields, so a reader can tell which fields a shorter struct has. einheit
refuses a struct smaller than the version it reads.

## Strings

`EhStr` is a pointer and a length. It is UTF-8 and is not NUL-terminated. A string of length 0 may
have a null pointer. Plugin and item names, and setting keys, use lower-case ASCII letters, digits,
`-` and `_`, and start with a letter.

## Calls, status codes and errors

A function that can fail returns an `EhStatus`: `EH_OK`, `EH_ERROR`, or `EH_INVALID` for an argument
out of range. It reports why through the `EhError` it is given, by calling `error->set(error->host,
message)` at most once; einheit copies the message before `set` returns.

Nothing may unwind across the boundary. A C++ plugin catches every exception in each exported
function and returns `EH_ERROR`.

## Memory

- **Views in.** Every pointer a plugin receives (the model, a progress report, a solution, the
  settings) is valid until the call returns. Copy what you keep.
- **Sinks out.** A backend writes its solution through the `EhSolutionSink` einheit gives it. Each
  setter copies its arguments before it returns. `set_x` and `set_row_duals` return `EH_INVALID`
  for a vector of the wrong length.
- **No frees across the boundary.** einheit never frees plugin memory, and a plugin never frees
  einheit's. The descriptor and everything it points to belong to the plugin and must stay valid
  while the library is loaded.
- **State.** `create` writes a pointer to the item's new state; `destroy` frees it. einheit calls
  `destroy` exactly once for each state it created.

The `native` fields (`EhNative`) and the sink's `put_native` are for einheit's own parts, which are
compiled into einheit's binary. A plugin library ignores them and never calls `put_native`.

## Threads

- An **observer** or a **controller** may be called from several threads at once, on the same
  state. Make its state thread-safe.
- A **backend**'s state is used by one thread at a time. `EhSolveCtx::threads` is how many threads
  the backend may use, its own included.
- A **dual pricer**'s, a **primal pricer**'s and a **ratio test**'s state belongs to one solve
  and is used by one thread at a time.

## Settings

An item declares its settings as `EhSettingSpec` values: a key, a one-sentence help text, a kind
(`EH_VALUE_BOOL`, `EH_VALUE_INT`, `EH_VALUE_FLOAT`, `EH_VALUE_STR` or `EH_VALUE_CHOICE` with a list of
choices) and a default. einheit checks every value a run sets against its kind. Each `create`
receives an `EhConfig` holding every key the item declares, at its default unless the run set it.
A run sets them under the strategy the item fills: `lp.<plugin>.<item>.<key>` for a backend,
`lp.simplex.method.dual.pricing.<plugin>.<item>.<key>` for a dual pricer,
`lp.simplex.method.primal.pricing.…` for a primal pricer, `lp.simplex.method.primal.ratio_test.…`
for a ratio test, and `observers.…` and `controllers.…` for observers and controllers. [Plugin settings](/plugins/settings/#where-a-run-sets-them)
lists the strategies of every kind.

## Solving: the backend's view of a run

`solve(state, lp, ctx, out, error)` receives:

- `lp`, an `EhLp`: minimize or maximize `obj · x + obj_offset` subject to
  `row_lower <= A x <= row_upper` and `col_lower <= x <= col_upper`, with `A` stored by column
  (`col_ptr` has `n_cols + 1` entries, `row_idx` and `val` have `nnz`). Infinite bounds are IEEE
  infinities. `col_type` holds `EH_COL_CONTINUOUS`, `EH_COL_INTEGER` or `EH_COL_BINARY`.
- `ctx`, an `EhSolveCtx`: the time limit (infinite for none), the iteration limit (`UINT64_MAX` for
  none), the thread budget, and `report`, which passes an `EhProgress` to the run's observers and
  returns `EH_STOP` when a controller asks to stop.
- `out`, the sink. Call `set_status` with an `EH_STATUS_*` and an `EH_STOP_*` value; a backend that
  returns `EH_OK` without a status is treated as failed. `set_x` and `set_row_duals` return
  `EH_INVALID` for a vector of the wrong length or with a non-finite value, and keep nothing.

## Pricing: the dual pricer's view of a solve

einheit creates a dual pricer for each solve of the built-in dual simplex that selects it, and
calls it as follows:

1. `requests(state)` once, after `create`. It returns a bit set of what the pricer needs at each
   pivot. `EH_REQUEST_TAU` asks for `τ = B⁻¹ρ`, the FTRAN of the leaving row's BTRAN image
   `ρ = B⁻ᵀe_r`, which costs one extra FTRAN per pivot. A pricer that asks for nothing does not
   pay for it.
2. `start(state, n_rows)` once, before the first choice. On a warm re-solve through a persistent
   warm-start handle (`LpReopt`, or `mip.heuristics.dive.enabled`), einheit instead keeps the state the previous solve
   used and calls `resume(state, n_rows, same_basis)`. `same_basis` is 1 when the solve enters on
   the basis the previous solve left on, so weights kept for that basis are still current, and 0
   when the basis was restored from another statement. A table without `resume` gets `start`.
3. `phase_start(state, phase)` as dual phase 1 (`EH_PHASE_DUAL_1`) or dual phase 2
   (`EH_PHASE_DUAL_2`) begins.
4. `choose(state, view, row, error)` for each leaving row. `view` is an `EhLeavingView`: for each
   of the `n_rows` basis rows, the primal infeasibility of its basic variable past the feasibility
   tolerance, or `0` for a row that may not leave. Write the chosen row to `row`, or `EH_NO_ROW`
   when no row may leave.
5. `update(state, pivot)` after each pivot. `pivot` is an `EhDualPivot`: the leaving row `row`,
   the entering column `column` (`α = B⁻¹a_q`, so the pivot element is `column[row]`), the exact
   `rho_norm2` (`‖ρ‖²`), and `tau` when the pricer requested it and no refactorization fell
   between forming it and the pivot; otherwise `tau` is null. Every vector is indexed by basis row
   and taken before the pivot.
6. `refactorized(state)` after each refactorization of the basis from scratch: the same basis, a
   fresh factorization.

The pricer owns the whole choice of the leaving row: the built-in pricers' positive-edge
preference, which favours rows whose pivot makes progress, does not apply to it. The dual simplex
keeps the solve correct whatever the pricer does. A row whose infeasibility is
`0`, an index out of range, `EH_NO_ROW` while a row may leave, or a call that returns an error is
replaced by the row with the largest infeasibility. When the anti-cycling rule takes over after a
long run of degenerate pivots, it chooses the row itself without calling `choose`. A warm re-solve
that runs on the model's LP dual (`lp.simplex.dive.dual_form.mode`) runs the primal simplex there,
where no dual pricer applies.

## The MIP kinds

:::caution[Preview]
The MIP plugin kinds are part of the MILP preview. Their tables may change in any release.
:::

The four kinds of the MILP search are declared in `einheit_mip_plugin.h`, in the
`einheit-plugin-sdk` crate. It is generated from the Rust definitions in its `mip::abi` module and includes
`einheit_plugin.h`. The kinds use the same descriptor, versioning, strings, errors, memory rules
and settings as the others.

**The context.** Every call receives an `EhMipCtx`: the model `lp` the search runs on, the
`racer` making the call (0 is the lead), the `nodes` solved so far, the `incumbent` over the
model's columns and its `incumbent_objective` (null and NaN when there is none), the seconds
`remaining` (infinite without a time limit), and `offer_point(host, x, len)`. `offer_point` returns
`EH_INVALID` unless `len` is the model's number of columns and every value is finite; einheit
copies the point and checks it after the call returns.

**An LP for a heuristic.** In a heuristic's `run`, `EhMipCtx::solve_lp(host, changes, result)`
solves the model's LP with the changes in an `EhLpChanges` applied: column bounds (`cols`, as
`EhBound`), row sides (`rows`, as `EhRowSides`), an optional objective with one entry per column,
an iteration limit (`max_iters`, 0 for none) and a time limit (`time_limit`, infinite for none).
It starts from the basis of the LP that produced the call's point, with that LP's bounds: the
root's, or the node's. It writes the status (`EH_LP_OPTIMAL`, `EH_LP_INFEASIBLE`,
`EH_LP_UNBOUNDED`, `EH_LP_LIMIT`), the objective, the iterations and, when `result.x` is not null,
the optimal point into the caller's `EhLpResult`. It returns `EH_INVALID` when a change names a
column or row out of range, has a NaN side or a lower side above an upper one, or an objective
entry is not finite. The racer's own LP is not changed. For every other kind, `solve_lp` is null.

**The node of a heuristic's call.** In a heuristic's `run`, `EhMipCtx::node_depth` is the depth of
the node the call is made at, and `node_bounds` (`n_node_bounds` entries, as `EhBound`) its bound
changes from the model's bounds, root first, with a later entry for the same column winning: the
list a brancher gets in `EhMipNode::bounds` for that node. At the root, and in every other kind of
call, the depth is 0 and the list is empty. The fields follow `solve_lp` at the end of the struct,
so a plugin built before them reads the context as before.

**Rows.** A separator and a lazy-constraint check write rows through an `EhRowSink`:
`add_row(host, cols, vals, len, lower, upper)` adds `lower <= Σ vals[k] · x[cols[k]] <= upper`, an
infinite side being absent. It copies the row before it returns, and returns `EH_INVALID`, keeping
nothing, when a column is out of range or repeated, a coefficient or a finite side is not finite,
both sides are infinite, or `lower > upper`.

**Calls from several racers.** The tables of heuristics, separators and lazy-constraint checks
have a `calls` field. With `EH_CALLS_SERIAL`, einheit holds a lock around every call of the state.
With `EH_CALLS_CONCURRENT`, calls can come from several racers at once, and the item protects its
own state. A brancher has one state per racer and is called from that racer's thread only.

| Table | Fields besides `size`, `create` and `destroy` |
| --- | --- |
| `EhMipBrancherTable` | `branch(state, ctx, node, out, error)`: decide for the `EhMipNode`, writing to the `EhBranch` `out`, which einheit sets to `EH_BRANCH_DEFAULT` first. `fork(state, forked, error)`, optional: a state for another racer. `observe(state, col, dir, distance, gain)`, optional: after a child LP solved; `dir` is `EH_DOWN` or `EH_UP`. |
| `EhMipHeuristicTable` | `calls`; `at_root`: `EH_ROOT_INLINE`, `EH_ROOT_DEFER` or `EH_ROOT_NEVER`; `node_every`, 0 for never; `run(state, ctx, x, len, error)`; `kind`: `EH_HEUR_DEFERRED` or `EH_HEUR_LOCAL`; `pinned` and `live`, masks of `EH_JOB_*` bits with no bit in both. |
| `EhMipSeparatorTable` | `calls`; `node_every`, 0 for the root only; `separate(state, ctx, x, len, rows, error)`. |
| `EhMipLazyTable` | `calls`; `check(state, ctx, x, len, rows, error)`. |

An `EhMipNode` holds the node's `depth`, its LP point `x` with `n_x` entries, its `objective`, its
bound changes `bounds` (`n_bounds` of `EhBound`: `col`, `lower`, `upper`, root first, a later entry
for the same column winning), and the integrality tolerance `int_tol`. To branch, set
`out->kind = EH_BRANCH_ON`, `out->col` and `out->value`.

What einheit does with each answer is on the kind's page:
[Brancher](/plugins/kinds/brancher/), [Primal heuristic](/plugins/kinds/heuristic/),
[Cut separator](/plugins/kinds/separator/) and [Lazy-constraint check](/plugins/kinds/lazy/).

## Checks einheit makes

When it loads a plugin, einheit checks the ABI version, the size of the descriptor and of every
item, setting and table, that every name is valid, that every setting's default fits its kind, and
that every function a kind requires is present. On every call it checks the size of each struct the
plugin passes back and the length of each vector a backend returns. It refuses a backend's answer
with an unknown status or stop reason, and an optimum without a finite objective and a value for
every column; the run reports the backend's failure instead. A plugin that passes these
checks can still corrupt memory or return a wrong answer: loading a plugin is a decision to trust
it.
