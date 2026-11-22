---
title: MIP plugins
description: What the four MILP plugin kinds have in common — the context every call receives, the model a plugin sees, the points and rows einheit checks, and how a result names the plugins it depends on. A preview.
sidebar:
  order: 1
---

:::caution[Preview]
The MIP plugin kinds are part of the MILP preview. Their Rust traits, C tables and settings may
change in any release, and a plugin built for one preview release may be refused by the next.
:::

The [MILP search](/milp/) adds four plugin kinds. A MIP plugin is a plugin like any other: a
shared library that einheit loads at run time, and one library can hold items of every kind.

| Kind | ABI kind name | When it is called | What it does |
| --- | --- | --- | --- |
| [Brancher](/plugins/kinds/brancher/) | `mip-brancher` | Once per node whose LP point is fractional. | Chooses the column to branch on. |
| [Primal heuristic](/plugins/kinds/heuristic/) | `mip-heuristic` | At the root and at every *n*-th node a racer solves, as the item declares. | Offers integer-feasible points. |
| [Cut separator](/plugins/kinds/separator/) | `mip-separator` | In every round of the root cut loop, and at every *n*-th node a racer solves, as the item declares. | Writes rows that cut off the LP point. |
| [Lazy-constraint check](/plugins/kinds/lazy/) | `mip-lazy` | At every point the search would accept as its new best point. | Writes the model's rows that the point violates. |

Observers and controllers also work with the MILP search: they receive its root, incumbent,
periodic and final reports. See [Observer](/plugins/kinds/observer/) and
[Controller](/plugins/kinds/controller/).

## What every call receives

Every call of the four kinds receives a context: `Ctx` in Rust, `EhMipCtx` in C.

| Field | Meaning |
| --- | --- |
| `lp` | The model the search runs on. Every point and row a call exchanges is over its columns. |
| `racer` | The racer making the call; 0 is the lead, which solves the root. |
| `nodes` | Nodes solved so far, by every racer. |
| `incumbent` | The best point and its objective, in the model's sense; absent when there is none (in C, a null pointer and NaN). |
| `remaining` | Seconds left in the solve; absent (infinite in C) when the solve has no time limit. |
| `offer_point` | Offers a point, one finite value per column. |
| `solve_lp` | Solves a changed copy of the model's LP from the basis of the LP that produced the call's point. Only a heuristic's call can solve; see [Primal heuristic](/plugins/kinds/heuristic/#solve-an-lp). |
| `node_depth`, `node_bounds` | In a heuristic's call, the depth of the node it is called at and the node's bound changes from the model's bounds, root first; 0 and empty at the root and in every other kind of call. |

Any call of these four kinds can **offer a point**, not only a heuristic. The search checks the
point after the call returns, as below.

## The model a plugin sees

- **With a separator or a lazy-constraint check selected**, the search runs on the model's columns
  as given: presolve, symmetry handling and restarts are off for that run. Each of them assumes the
  model holds every constraint, which a lazy-constraint check denies, and presolve would renumber
  the columns the rows refer to.
- **With only branchers and heuristics**, presolve stays on, and their model is the **presolved**
  model, whose columns can differ from the file's. einheit maps their points and decisions back. A
  plugin that needs the original columns runs with `mip.presolve.enabled=false`.
- **In both cases the rows can differ from the file's.**
  [Coefficient strengthening](/milp/presolve/#coefficient-strengthening) rewrites coefficients and
  sides of rows over integer columns before the search. It keeps the columns and every integer
  point, so a point or a row over the columns means what it meant before. A plugin that names a
  row's side, as a heuristic's `solve_lp` can, reads the rewritten row; it runs with
  `mip.presolve.coefficient_strengthening=false` when it needs the rows as written.

## What einheit checks

A plugin's code runs inside einheit, so load only plugins you trust. On top of that, the search
applies these rules to whatever a plugin returns:

- **Points are verified.** A point offered by a heuristic, by any other call, or found by the
  search, is checked against the model's rows, bounds and integrality, and against every
  lazy-constraint check, before it can become the best point. A point that fails is dropped.
- **Rows are checked for form.** A row is refused when a column is out of range or repeated, a
  coefficient or a finite side is not finite, neither side is finite, `lower > upper`, or every
  coefficient is zero.
- **Separator rows are checked against verified points.** A separator's row that the current best
  point violates is refused. If a row already in the search is violated by a point verified
  later, the row was invalid, and the search **withdraws its claim of a proof**: it reports
  neither `optimal` nor `infeasible`, its dual bound becomes unbounded, it still returns its best
  point, and it names the separator.
- **Every result names its sources.** The solution lists every plugin whose rows or points the
  search used, and separately the separators whose rows it took on trust.

An invalid separator row that no verified point contradicts can still cut off the optimum. The
solution then names the separator the result depends on. A run that uses no plugin separator
reports `optimal` with the same meaning as a run without plugins.

Rows from a lazy-constraint check are not taken on trust in this sense: they define the model.

## How a result names its plugins

On the command line the sources are printed after the status:

```text
status=optimal
objective=52
plugins.contributed=tsp.subtours@0.1.0
```

| Line | Meaning |
| --- | --- |
| `plugins.contributed=` | Every plugin item whose rows or points the result used, as `<plugin>.<item>@<version>`: separators whose rows entered, lazy-constraint checks that added rows, and items whose offered point became the best point. |
| `plugins.trusted=` | The separators whose rows entered the search. The proof rests on them. |
| `plugins.proof_withdrawn=` | The separator whose row a verified point violated. |

A Rust program reads them as `mip::Solution::contributors`, `trusted` and `proof_withdrawn`.

## Select a MIP plugin

Load the library as described in [Loading plugins](/plugins/loading/). Then name its items in the
MILP settings:

| Setting | Selects | Default |
| --- | --- | --- |
| `mip.branching.use` | the branching rule; one name | `"reliability"` |
| `mip.heuristics."<plugin>.<item>".enabled` | a primal heuristic | `false` |
| `mip.cuts."<plugin>.<item>".enabled` | a cut separator | `false` |
| `mip.lazy."<plugin>.<item>".enabled` | a lazy-constraint check | `false` |

Each plugin item has its own switch, and runs beside einheit's own components, which keep theirs.
To add a plugin heuristic and keep the default heuristics:

```toml
[mip.heuristics."my-plugin.round"]
enabled = true
```

An item's settings sit beside its switch, under its strategy and its qualified name. See
[Plugin settings](/plugins/settings/), and [Solver settings](/cli/config/#selecting-components) for
einheit's own components.

## Write a MIP plugin

- In **Rust**, with the `mip` module of the crate `einheit-plugin-sdk`. See
  [Writing a plugin in Rust](/plugins/writing/#write-a-mip-item).
- In **C**, against the header `einheit_mip_plugin.h`, which the SDK's CMake package installs as
  `einheit::mip_plugin_c`. See [Writing a plugin in C](/plugins/c/#mip-items) and
  [The plugin ABI](/plugins/abi/#the-mip-kinds).
- In **C++**, `einheit/plugin.hpp` has no MIP classes. A C++ plugin can implement a MIP kind
  against the C header.
