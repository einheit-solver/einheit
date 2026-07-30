---
title: Output & statistics
description: The LP report, every stats.* key and what it tells you, and the behaviour fingerprint.
sidebar:
  order: 4
---

## The LP report

`einheit lp` prints a line-oriented report that deliberately mirrors HiGHS's, so the same
log-parsing tooling reads both:

```console
$ einheit lp afiro.mps
Running einheit-lp 0.0.0
Model status: Optimal
Objective value: -464.753142857143
Simplex iterations: 13
```

| Line | Notes |
| --- | --- |
| `Running einheit-lp <version>` | Names the **engine**, not the binary. `einheit lp` runs the `einheit-lp` engine, and the banner is half a parsing contract. |
| `Model status: <status>` | `Optimal`, `Infeasible`, `Unbounded`, or `Iteration limit`. |
| `Objective value: <value>` | The optimum in the model's **original** sense, to 12 decimals. **Only printed when the status is `Optimal`** — there is nothing honest to print otherwise. |
| `Simplex iterations: <n>` | Pivots taken. |

`Iteration limit` covers both resource caps — `--max-iters` and `--time-limit`. It means "no answer
within the budget", never a claim about the model.

## `--stats`

Appends a `stats.*=value` block to **stdout**, one key per line, after the report. The `=` separator
and the `stats.` prefix keep these distinct from the `Key: value` report lines, so harness regexes
for one never match the other.

Every key is numeric **except `stats.composition` and `stats.node_shape_route`**; a
`stats.<key>=<number>` regex simply skips those two, which is deliberate — they are there to be read,
not aggregated.

### Composition and routing

```text
stats.composition=(einheit_lp::basis::sparse_lu::SparseLu, einheit_lp::pricing::Devex,
                   einheit_lp::ratio_test::Standard, einheit_lp::orchestrator::Serial,
                   einheit_lp::dual_pricing::DualSteepestEdge,
                   einheit_lp::dual_ratio_test::DualBfrtRatio,
                   einheit_lp::dual_phase1::BoundFlipPhase1)
stats.node_shape_route=off        # off | carry | crash
stats.net_2entry_share=0.6562     # the detector's two raw-model signals
stats.net_max_row_degree=9
stats.tuned=0                     # 0 = einheit, 1 = tuned einheit (--tuned)
stats.predict.dse_batch=0         # only when a predictor actually routed
```

`stats.composition` names the seven strategy positions that produced this answer — basis, primal
pricer, primal ratio test, orchestrator, dual pricer, dual ratio test, dual phase 1. A racing solver
runs several compositions over its life, so a result that does not name the one that produced it is
half a measurement. Printed first, because it heads the block it describes.

`stats.tuned` names **which einheit** ran: `0` is plain einheit (the hand-picked constant
configuration — the go-to lane), `1` is tuned einheit with the per-instance predictors armed. It is
printed on every run, and separately from any unit's route, because the two facts differ: a
benchmark row is labeled from the lane, and the lane stays readable even on a run where every
predictor happened to be pinned off. `stats.predict.dse_batch` then reports what a unit actually
decided (`1` = the batched kernel, `0` = the per-row carry) and appears only when one ran. See
[Which einheit are you running?](/einheit/config/#which-einheit-are-you-running).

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

So under the default, a stall showing all the work in `primal2` with `dual_loop=0` is the **dual**
loop grinding, not a primal phase. This has caught people out.
:::

### Presolve footprint

Emitted **only when presolve actually ran** — absent under `--presolve off`, and absent under
`--presolve auto` on a model below the row threshold.

```text
stats.presolve.rows_before=27      stats.presolve.rows_after=21
stats.presolve.cols_before=32      stats.presolve.cols_after=30
stats.presolve.nnz_before=83       stats.presolve.nnz_after=73
stats.presolve.fixed_columns=0     stats.presolve.passes=2
```

### Feature-gated keys

A build with the `stats` Cargo feature adds more: validation-BTRAN density, the bound-flipping ratio
test's breakpoint accounting, and CHUZR sweep timing. See
[Cargo features](/einheit/config/features/#stats).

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

:::note[Use it with `--presolve off`]
Under presolve the reported `x` is post-solved into original coordinates while `basic_vars` is the
*reduced* basis, so the pair is only coherent with presolve off. That is also the configuration a
correctness comparison wants for other reasons.
:::

`fp.scaling_applied` is the non-vacuity signal for scaling: without it, a `--scale` run whose
conditioning gate declined would trivially "preserve the optimum" and make a same-optimum check
meaningless. It is exact under `--presolve off` and a proxy otherwise.

## The MIP contract

`einheit mip` prints a different, equally pinned contract — see
[einheit mip](/einheit/cli/mip/#the-output-contract). The two are deliberately **not** unified: the
LP report is parsed with the same regexes as HiGHS's, and the MIP contract is parsed by an
independent verification gate.
