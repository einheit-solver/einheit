---
title: Limitations & roadmap
description: What ships today, what does not, and what is being raced — the honest picture.
sidebar:
  order: 2
---

This page tracks the shipped code, not aspirations. "Benchmark-driven, or it didn't happen" applies
to the documentation too.

## What ships today

### The LP engine

- **Model** — linear programs in two-sided ranged-row / bounded-column form, stored column-major.
- **Readers** — [MPS](/einheit/formats/mps/) and [CPLEX LP](/einheit/formats/lp/), both capturing
  integrality.
- **Dual simplex** — the default driver: bound-flipping phase 1, dual steepest-edge pricing with a
  divergence-triggered weight refresh and a sustain schedule, a bound-flipping (long-step) ratio
  test, and a positive-edge degeneracy filter.
- **Primal simplex** — a full second driver with Devex and Dantzig pricing, standard / Harris /
  Expand ratio tests. Selectable, and used as an independent cross-check.
- **Sparse LU** — Markowitz threshold pivoting, per-pivot updates rather than rebuilds,
  hyper-sparse triangular solves with per-call routing, and three rebuild triggers.
- **Presolve** — an aggressive reduction set with a per-instance safety gate that reverts to a
  conservative reduction where the aggressive one does not pay.
- **Scaling** — iterated geometric mean, gated on whether the result is actually well conditioned.
- **Warm start** — `reoptimize` re-solves under changed bounds from a parent basis.
- **Certificates** — a Farkas ray on a dual-driver infeasibility conclusion.

### The MIP engine

- **Single-racer branch and bound** — one worker, no concurrency fabric.
- **Branching** — most-fractional (default) or pseudocost.
- **Node selection** — best-bound with a local plunge.
- **Heuristics** — a root feasibility pump and a rounding dive, both default-off.
- **Budgets** — time, node, and relative-gap limits, each with its own honest status token.
- **Never over-prune** — the one invariant: the search may fail to prune (extra work) but never cuts
  the subtree holding the true optimum beyond the documented tolerance band.

### Interfaces

A unified [CLI](/einheit/cli/) with auto-detection, a [Rust library](/einheit/library/embedding/),
and [Python bindings](/einheit/python/) with PuLP and Pyomo backends.

## What does not ship

### MIP

- **No cuts.** No Gomory, no cover, no clique — nothing.
- **No conflict analysis.**
- **No MIP presolve.** The LP presolve is not MIP-sound (its column substitution eliminates
  variables branch and bound must branch on), so the whole search runs on the original model. A
  MIP-safe presolve with postsolve is a later, measurement-pulled ingredient.
- **No racing fabric.** The concurrency that gives the project its name is not built yet. Today's
  branch and bound is a clean correctness baseline for it.

### LP

- **No interior-point method.** Simplex only.
- **No parallel simplex.** The orchestrator seam exists with one implementation, `Serial`.

### Bindings

- **No MIP from Python.** The bindings cover the LP engine; a model with integrality is rejected
  rather than silently relaxed.
- **No duals or reduced costs** surfaced to Python.
- **Only four solver options** are plumbed through `einheit.solve`. Use the CLI or the Rust library
  for the rest.

## Currently parked

**The node-shape method race.** A structural crash basis plus a network-likeness selector, built to
race the dual carry on network-like models. The flip was **refused** on held-out falsification and
both fields stay default-off. The machinery is real and selectable — see
[Start construction & routing](/einheit/config/routing/) — but it is not a recommendation.

This is the intended lifecycle rather than a failure: an approach that does not win stays in tree as
a deliberate investment, refined and re-raced, rather than being deleted or quietly shipped.

## How things get promoted

A change becomes a default only by winning a measured gate against the shipped configuration —
wall-clock, on a fixed cross-section, with the baseline being what actually ships rather than a
local build. Until then it lives behind a selector, default-off, with an explicit off-switch
reserved for the day it flips.

That is why so much of the [configuration reference](/einheit/config/cheatsheet/) is `false`: those
are not abandoned experiments, they are challengers mid-race.

## Interface stability

The public surface — `einheit_lp::{model, mps, lp_format, simplex, solution}` — is stable across
these changes. New strategies arrive as new selector variants and new `Options` fields, not as
signature changes, and `Options::default()` composes them so existing callers keep tracking the
shipped configuration for free.

The two output contracts (the LP report and the MIP `key=value` block) are pinned, because external
tooling parses them.
