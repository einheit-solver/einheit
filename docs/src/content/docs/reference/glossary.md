---
title: Glossary
description: Terms used in the einheit documentation — carry, byte-identical, path change, and standard LP solver terminology.
sidebar:
  order: 1
---

Some terms in this documentation are einheit's own names rather than standard LP terminology. They
are defined here, followed by the standard solver terms the reference uses.

## einheit terms

**Carry**
: The shipped configuration: the composition `Options::default()` selects. The name appears in the
API as the `Carry` composition type and `carry_composition()`, and in
`stats.node_shape_route=carry`. One setting uses it differently: `factorization.update_scheme =
"carry"` selects bump retriangularization, the update scheme that was the default before the packed
scheme replaced it.

**Approach**
: A whole alternative configuration that sits beside the shipped one, rather than a single strategy
swapped into it. It is run with `solve_as` as a composition, or registered as a
[backend](/plugins/) and selected by name. See also [Start bases & method routing](/lp/routing/).

## Correctness vocabulary

**Byte-identical**
: A change that produces bit-for-bit the same floats along bit-for-bit the same pivot path. Purely a
performance question — there is nothing to verify beyond "did it get faster".

**Same-optimum / path change**
: A change that reassociates arithmetic or re-routes a decision, so the *pivot path* differs and the
solve may stop at a different — equally valid — optimal vertex. The objective value matches to
tolerance. Verified by a **same-optimum check** rather than a bit comparison.

**Same-optimum check**
: The test for a path-changing option: the objective matches the run with the option off within
tolerance, and the returned point is feasible and internally consistent. It is what makes "the
answer is the same" a checkable claim when the vertex may legitimately differ.

**Non-vacuity**
: Evidence that the code under test **actually ran**. Most `stats.*` counters exist for this: an
option that silently does nothing trivially passes a same-optimum check, so a comparison where the
counter reads `0` shows nothing at all.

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
