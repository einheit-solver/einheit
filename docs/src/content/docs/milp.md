---
title: MILP support
description: Mixed-integer optimization in einheit — experimental work in progress, coming soon.
sidebar:
  order: 0
---

Mixed-integer programming support is **coming soon**.

The engine is an experimental work in progress and is not documented yet. When it ships, this page
will carry its documentation: the CLI surface, the library API, the option reference, and the status
contract.

## What you can do today

- **Solve the LP relaxation.** `einheit lp model.mps` ignores integrality markers and solves the
  continuous relaxation of any MPS or LP file. The relaxation is a well-defined solve of the same
  model; see [The LP solver](/einheit/lp/).
- **Read integer models faithfully.** Both input readers capture integer, binary, and bound-derived
  integrality markers into the model. See [MPS](/einheit/formats/mps/#integrality) and
  [CPLEX LP](/einheit/formats/lp/#integrality).
