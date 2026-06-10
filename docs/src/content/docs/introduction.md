---
title: Introduction
description: What lp einheit solves, and the two ways to use it — the lp-einheit CLI and the einheit::lp Rust library.
---

**lp einheit** is the sparse linear-programming (LP) solver at the heart of
[Einheit](https://github.com/Dniskk/einheit), a high-performance mixed-integer programming (MIP)
solver. It reads a linear program from an [MPS file](../input-format/), solves it with a
bounded-variable primal [simplex method](https://en.wikipedia.org/wiki/Simplex_algorithm), and
reports the optimum — or a proof that the problem is infeasible or unbounded.

These pages are the **outward-facing** documentation: how to install and run the solver, how to call
it as a Rust library, what input it accepts, and what it does and does not yet do. For the full
type-level reference, see the **API reference (rustdoc)** in the sidebar.

## What it solves

A linear program in the standard computational form

```text
optimize  cᵀx + c₀
subject to  row_lower ≤ A x ≤ row_upper
            col_lower ≤   x ≤ col_upper
```

— every constraint is a two-sided **ranged row** and every variable a **bounded column**, so `≤`,
`≥`, `=`, ranged rows, and every bound kind collapse to the same shape. The objective is minimized or
maximized according to the file's `OBJSENSE`.

:::caution[LP relaxation only (for now)]
lp einheit solves the *continuous* relaxation: integer variables in the input are read but their
integrality is **dropped** — an integer column is treated as a bounded continuous one.
Branch-and-bound integrality lives in the surrounding Einheit solver. See
[limitations & roadmap](../limitations-and-roadmap/).
:::

## Two ways to use it

- **As a command-line tool** — `lp-einheit instance.mps` parses, solves, and prints a compact,
  HiGHS-style report. See [Install & CLI usage](../install-and-cli/).
- **As a Rust library** — `use einheit::lp::{mps, simplex};` to parse and solve in-process and get a
  structured `Solution`. See [Library API](../library-api/).

## Status

lp einheit is early. The shipped core is a validated problem model, an MPS parser, and a two-phase
primal simplex; the dual driver, warm-start, sparse LU factorization, and advanced pricing are
planned. [Limitations & roadmap](../limitations-and-roadmap/) is the honest picture.
