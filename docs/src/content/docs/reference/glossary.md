---
title: Glossary
description: The project's vocabulary — carry, ship-gate, byte-identical, non-vacuity, and the rest.
sidebar:
  order: 1
---

Einheit names things so a team can reason about them at speed. Several of those names show up
throughout the configuration reference, and they are not standard LP terminology.

## Project vocabulary

**Carry**
: The configuration that ships — the composition every challenger has to beat. "The carry runs the
dual with steepest edge" means that is what `Options::default()` selects. Also used as a verb: a
lever is *armed in the carry* when its default is on. A challenger is built default-off beside the
carry and replaces it only by winning a measured gate.

**Lever**
: A single change believed to buy performance — a pricing rule, a routing decision, a presolve
reduction. Levers are built behind a selector, default-off, and measured before any default flip.

**Ship-gate**
: The measurement that decides whether a lever becomes the default: a wall-clock comparison against
the **shipped carry** over a fixed cross-section of instances. Win-language is only allowed once
this is green. Wall time is the verdict — an iteration win that does not cash out to wall time is
not a win.

**Build-gate**
: A different question from the ship-gate: *is this worth building at all?* A genuinely different
approach cannot be scored fairly by the ship-gate, because everything downstream — scaling, pricing
schedules, the ratio test — is tuned to the incumbent's shape, so a new shape always measures worse
inside the incumbent's pipeline. It earns a build on a forward argument instead.

**Approach**
: A whole alternative configuration raced beside the carry, rather than a lever swapped into it. It
is run with `solve_as` as a composition, or registered as a [backend](/plugins/) and selected by
name. See also [Start bases & method routing](/lp/routing/).

**ABBA**
: An A/B/B/A measurement order — run the baseline, then the lever, then the lever, then the baseline
— so a drift in machine conditions across the run shows up as disagreement between the paired arms
rather than as a fake win.

## Correctness vocabulary

**Byte-identical**
: A change that produces bit-for-bit the same floats along bit-for-bit the same pivot path. Purely a
performance question — there is nothing to verify beyond "did it get faster".

**Same-optimum / path change**
: A change that reassociates arithmetic or re-routes a decision, so the *pivot path* differs and the
solve may stop at a different — equally valid — optimal vertex. The objective value matches to
tolerance. Verified by a **same-optimum oracle** rather than a bit comparison.

**Same-optimum oracle**
: The gate for a path-changing lever: the objective matches the lever-off arm within tolerance, and
the returned point is feasible and internally consistent. It is what makes "the answer is the same"
a checkable claim when the vertex may legitimately differ.

**Non-vacuity**
: Proof that the thing under test **actually fired**. Most `stats.*` counters exist for this: a
lever that silently no-ops will trivially pass a same-optimum check, so a green gate on a run where
the counter reads `0` means nothing at all. Whenever this reference points at a counter as "the
non-vacuity observable", that is what it is for.

**Fingerprint**
: A compact behaviour signature of a solve — the objective pinned to the **bit** plus hashes of the
vertex and basis — so two binaries can be compared field-for-field. See
[`--fingerprint`](/cli/output/#--fingerprint).

## Solver terminology

**FTRAN / BTRAN**
: The two triangular solves against the basis factorization. FTRAN solves `B x = b` (forward);
BTRAN solves `Bᵀ y = c` (backward, "transposed"). Each simplex iteration does at least one of each.

**CHUZR / CHUZC**
: Choose-row and choose-column — the leaving-variable and entering-variable selection steps. The
dual prices on CHUZR (which row leaves), the primal on CHUZC (which column enters).

**Hyper-sparse**
: A triangular solve whose right-hand side and result are so sparse that visiting only the
*reachable* entries beats sweeping all `m`. The routing decision — sparse or dense — is per call and
based on an estimate of the result's density.

**Eta file**
: The product-form record of per-pivot updates layered over the base factorization, so the basis does
not have to be refactorized every iteration. It grows until a rebuild trigger fires.

**Refactorize**
: Rebuild the factorization from scratch, discarding the eta file. Triggered by drift, by a synthetic
work clock on accumulated fill, or by a hard count budget.

**Markowitz pivoting**
: The pivot-ordering rule for a sparse LU: among numerically acceptable pivots, prefer the one whose
elimination creates the least fill.

**Fill**
: Nonzeros the factorization creates that were not in the original matrix — `nnz(L) + nnz(U)` beyond
`nnz(B)`. Fill is the dominant per-pivot cost, which is why presolve reductions that *look* like a
win can lose on wall time.

**Degeneracy**
: A basis where a basic variable sits exactly at a bound, so a pivot can take a zero-length step. A
degenerate LP can stall for thousands of iterations without improving the objective — which is what
the positive-edge filter and cost perturbation exist to break.

**Presolve / postsolve**
: Reductions applied before the solve, and the mapping that lifts the reduced solution back to the
original variable space afterwards. Every reduction has to record how to undo itself.

**Warm start**
: Re-solving after a small change (typically a bound change) starting from the previous basis instead
of from scratch. Only the dual driver accepts a warm start, because a dual-feasible basis needs no
phase 1.

**Farkas ray**
: A certificate of infeasibility — a vector `y` with `yᵀA ≤ 0 < yᵀb`, which proves no feasible point
exists. Produced when the dual driver concludes `Infeasible`.

**Relaxation**
: The LP you get by dropping integrality — solving an integer model as if its integer columns were
continuous. `einheit lp` on an integer file does exactly this, deliberately.

**Shifted geometric mean (SGM)**
: The aggregate used to compare solvers across a suite. A geometric mean with a shift added to each
value, so a handful of very fast instances cannot dominate the aggregate the way a plain arithmetic
mean lets slow ones do.
