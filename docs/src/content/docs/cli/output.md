---
title: Output & statistics
description: The LP report, the solution outputs, every stats.* key and what it tells you, and the behaviour fingerprint.
sidebar:
  order: 4
---

## Terminal and plain output

`einheit` shows a solve in one of two forms:

- **On a terminal**, a readable summary: the model's size, each phase with its time, and the
  result, in colour.
- **Anywhere else** (a pipe, a file, a script), the plain report below,
  which scripts parse.

```console
$ einheit afiro.mps
einheit 0.5.0-rc.15  afiro.mps

  Model      27 rows   32 columns   83 nonzeros            read 0.30 ms
  Presolve   6 rows   9 columns   26 nonzeros              0.34 ms
  Solve      dual simplex · 3 iterations                   0.44 ms

  ✔ Optimal  objective -464.753142857143
             total 0.78 ms
```

While the simplex runs, the Solve row is a live status line, redrawn in place and replaced by the
final row when the solve ends. It shows the running phase, the pivots so far, the objective and the
infeasibility the phase is driving to zero (`-` where the phase does not track it), and the time.
A snapshot, part way through 25fv47:

```text
  Solve      dual phase 2 · 2,727 it · obj 5454.14 · inf 1463046  110.4 ms
```

Under the dual simplex the objective is the dual objective, which approaches the optimum from the
other side. The line leaves the objective out when the solve may run on the LP dual
(`simplex.dualize`), since that objective is the dual form's, not the model's. The line appears
only on a terminal: `--display pretty` into a pipe prints the summary without it. A solve
that reports no progress shows no line: a `--dive`'s warm re-solves, and the dual form solved
by the primal loop (`simplex.dualize_loop = "primal"`).

`--display plain` prints the plain report on a terminal too, and `--display pretty` prints the
summary into a pipe (without colour). Colour is also off when `NO_COLOR` is set or `TERM=dumb`.
The `sol.*`, `fp.*` and `stats.*` blocks follow either form unchanged.

## The LP report

Off a terminal, or with `--display plain`, `einheit lp` prints a line-oriented report that
deliberately mirrors HiGHS's, so the same log-parsing tooling reads both:

```console
$ einheit lp afiro.mps
Running einheit-lp 0.5.0-rc.15
Model status: Optimal
Objective value: -464.753142857143
Simplex iterations: 3
```

| Line | Notes |
| --- | --- |
| `Running einheit-lp <version>` | Names the **engine**, not the binary. `einheit lp` runs the `einheit-lp` engine, and the banner is half a parsing contract. |
| `Model status: <status>` | `Optimal`, `Infeasible`, `Unbounded`, or `Iteration limit`. |
| `Objective value: <value>` | The optimum in the model's **original** sense, to 12 decimals. **Only printed when the status is `Optimal`**, because no other status has an optimal objective value. |
| `Simplex iterations: <n>` | Pivots taken. |

`Iteration limit` covers both resource caps — `--max-iters` and `--time-limit`. It means "no answer
within the budget", never a claim about the model.

## Solutions

Two options report the solution. Both report values only when the status is `Optimal`. Any other
status has no solution to report: a solve stopped by a limit holds an unfinished iterate, and when
presolve ran, that iterate is not in the model's own columns.

### `--solution`

Prints the primal point on stdout after the report, one `sol.NAME=value` line per column, in the
model's own column order:

```console
$ einheit lp afiro.mps --solution
Running einheit-lp 0.5.0-rc.15
Model status: Optimal
Objective value: -464.753142857143
Simplex iterations: 3
sol.X01=80
sol.X02=25.5
sol.X03=54.5
…
```

### `--solution-file PATH`

Writes the solution to `PATH`. The format follows the extension: a path ending in `.json` gets
JSON, any other path gets `.sol` text. `--solution-format sol|json` overrides the extension.

The `.sol` format is a `#` comment header followed by one `name value` line per column:

```text
# Solution for AFIRO, written by einheit 0.5.0-rc.15
# Model status: Optimal
# Objective value = -464.7531428571428
X01 80
X02 25.5
X03 54.5
…
```

The file prints each value with as many digits as it takes to read back the same `f64`, so the
objective carries more digits than the report's 12 decimals.

The JSON format adds the iteration count and the row activities, `A x` for each row. Columns and
rows are keyed by name:

```text
{
  "solver": "einheit 0.5.0-rc.15",
  "model": "AFIRO",
  "status": "Optimal",
  "objective": -464.7531428571428,
  "iterations": 3,
  "columns": {
    "X01": 80,
    "X02": 25.5,
    …
  },
  "rows": {
    "R09": 0,
    "R10": 0,
    …
  }
}
```

When the status is not `Optimal`, the file is still written with the status. The `.sol` file has
only its header lines, and the JSON file has `null` for `objective`, `columns` and `rows`.

Dual values and reduced costs are not reported.

## `--stats`

Appends a `stats.*=value` block to **stdout**, one key per line, after the report. The `=` separator
and the `stats.` prefix keep these distinct from the `Key: value` report lines, so a regular
expression written for one never matches the other.

Every key is numeric **except `stats.composition` and `stats.node_shape_route`**; a
`stats.<key>=<number>` regex skips those two, which is deliberate — they are there to be read, not
aggregated.

### Composition and routing

```text
stats.composition=(einheit_lp::basis::sparse_lu::SparseLu, einheit_lp::pricing::Devex,
                   einheit_lp::ratio_test::Standard, einheit_lp::orchestrator::Serial,
                   einheit_lp::dual_pricing::DualSteepestEdge,
                   einheit_lp::dual_ratio_test::DualBfrtScreenedRatio,
                   einheit_lp::dual_phase1::BoundFlipPhase1)
stats.node_shape_route=off        # off | carry | crash
stats.net_2entry_share=0.6562     # the detector's two raw-model signals
stats.net_max_row_degree=9
stats.adaptive.dse_batch=0        # only when an adaptive route actually ran
```

`stats.composition` names the seven strategy positions that produced this answer — basis, primal
pricer, primal ratio test, orchestrator, dual pricer, dual ratio test, dual phase 1. It is printed
first because it heads the block it describes. The library exposes the same string without running a
solve as `carry_composition()`; see [Entry points](/library/entry-points/#reflection).

`stats.adaptive.*` reports what each **adaptive route** decided for this model, and a line appears
only when that route actually ran — `stats.adaptive.dse_batch` is `1` for the batched kernel and `0`
for the per-row kernel. That is how a solve's per-instance decisions stay readable off the artifact
rather than reconstructed from the command line. See
[Adaptive routes](/lp/adaptive/).

### Core counters

```text
stats.iters=13
stats.wall_secs=0.000179
```

### Refactorization

```text
stats.refactorizes=3               # total, including the initial factorize
stats.residual_refactorizes=0      # forced by the drift signal
stats.eta_budget_refactorizes=1    # forced by the count budget
stats.other_refactorizes=0         # everything else, incl. the synthetic clock
stats.singular_repairs=0           # rank-completion repairs (an overlay, not a trigger)
stats.xb_resyncs=0
stats.lu_fill_peak=17              # nnz(L)+nnz(U) peak over rebuilds
stats.lu_fill_sum=22
```

The trigger partition is `refactorizes == 1 + residual + eta_budget + other`.
`eta_budget_refactorizes` is the headline for factorization-update work — it counts full from-scratch
rebuilds forced by budget exhaustion or a singular update.

### Solve routing and update scheme

```text
stats.col_ftran_sparse_routes=0    # entering-column FTRANs taking the sparse route
stats.adj_guard_relaxed_patches=1  # patches the older, stricter guard would have declined
stats.append_updates=0             # append-scheme firings (0 under the default)
stats.packed_updates=17            # packed-scheme firings (0 under update_scheme carry or append)
stats.chuzr_set_scans=0            # candidate-set CHUZR scans (0 under the default)
```

### Dual steepest edge

```text
stats.dse_rechooses=0              # CHUZR re-choices from a rejected cheap weight
stats.dse_recomputes=3             # exact whole-vector recomputes
stats.dse_batched_recomputes=3     # of those, how many used the blocked kernel
stats.dse_refactor_sweeps=0        # sustain sweeps across a rebuild
stats.positive_edge_overrides=1    # pivots where the compatibility filter overrode DSE
```

### Ratio test and phase 1

```text
stats.dual_cycle_breaks=0              # visited-basis taboo fires
stats.bound_flips=1                    # total bound flips
stats.bound_flip_steps=1               # long-step pivots
stats.bound_flip_phase1_fell_back=false
stats.bound_flip_handoff_iters=13
```

### Start construction

```text
stats.crash_seated=0        # structural columns the crash seated (0 = it never fired)
stats.crash_abandoned=0     # 1 = a singular crash basis was abandoned to the all-logical start
```

### Per-phase breakdown

```text
stats.phase1.iters=13        stats.phase1.wall_secs=0.000071      stats.phase1.refactorizes=2
stats.dual_loop.iters=0      stats.dual_loop.wall_secs=0.000004   stats.dual_loop.refactorizes=0
stats.primal2.iters=13       stats.primal2.wall_secs=0.000047     stats.primal2.refactorizes=1
```

:::caution[Read this mapping carefully — the names are not literal]
Which loop each bucket counts depends on the driver **and** the phase-1 mode:

- **Primal driver** — `phase1` = primal phase 1; `dual_loop` = 0; `primal2` = primal phase 2.
- **Dual + cost-shift phase 1** — `phase1` = the cost-shift setup; `dual_loop` = the dual phase-2
  loop; `primal2` = the short primal cleanup after the shift is stripped.
- **Dual + bound-flip phase 1 (the default)** — `phase1` spans the *whole* bound-flip phase 1, so it
  **overlaps** the other two; `dual_loop` = the synthetic-bounds dual phase 2; and
  **`primal2` = the true-bounds dual phase 2** — a *dual* loop, not a primal one. The primal cleanup
  it can run afterwards is a no-op unless that dual loop reached optimal.

Under the default, a stall showing all the work in `primal2` with `dual_loop=0` is the **dual**
loop grinding, not a primal phase.
:::

### Presolve footprint

Emitted **only when presolve actually ran** — absent under `presolve.mode = "off"`, and absent under
`presolve.mode = "auto"` on a model below the row threshold.

```text
stats.presolve.rows_before=27      stats.presolve.rows_after=21
stats.presolve.cols_before=32      stats.presolve.cols_after=30
stats.presolve.nnz_before=83       stats.presolve.nnz_after=73
stats.presolve.fixed_columns=0     stats.presolve.passes=2
```

### Feature-gated keys

A build with the `stats` Cargo feature adds more: validation-BTRAN density, the bound-flipping ratio
test's breakpoint accounting, and CHUZR sweep timing. See
[Cargo features](/install/features/#stats).

## `--fingerprint`

Appends a behaviour fingerprint on stdout, **independent of `--stats`**, in its own `fp.` namespace:

```text
fp.status=Optimal
fp.obj_bits=13871086852301127680   # objective f64 bits — pinned to the BIT, printed decimal
fp.x_fnv=…                         # FNV-1a hash of the primal vector
fp.bv_fnv=…                        # FNV-1a hash of the basic-variable list
fp.x_len=32
fp.bv_len=27
fp.scaling_applied=1               # did the scaler produce a non-identity scaling?
```

This exists so two binaries can be compared field-for-field. The objective is pinned to the **bit**
rather than printed to 12 decimals, because a 12-decimal print would miss a last-ulp reassociation —
which is exactly the drift a byte-identity check must catch.

:::note[Use it with `presolve.mode = "off"`]
Under presolve the reported `x` is post-solved into original coordinates while `basic_vars` is the
*reduced* basis, so the pair is only coherent with presolve off. That is also the configuration a
correctness comparison wants for other reasons.
:::

`fp.scaling_applied` is the non-vacuity signal for scaling: without it, a `scaling.enabled` run whose
conditioning gate declined would trivially "preserve the optimum" and make a same-optimum check
meaningless. It is exact under `presolve.mode = "off"` and a proxy otherwise.

## MILP

Mixed-integer optimization support is experimental and coming soon; its output contract will be
documented when it ships. See [MILP support](/milp/).
