---
title: Guides
description: Step-by-step guides to common tasks with einheit — writing a model, limiting and stopping a solve, logging, extending the MILP search with your own code, and writing plugins.
sidebar:
  order: 1
---

Each guide answers one question and walks through it with an example that is built and run on
every change. The guides link to the reference pages for the full detail of each option and
interface.

## Modeling

How a real problem becomes a model einheit can solve.

| Guide | What it covers |
| --- | --- |
| [Fundamentals](/guides/modeling/) | Decision variables, an objective, constraints, and what makes a program linear. |
| [Product mix](/guides/modeling/product-mix/) | The smallest complete model. |
| [The diet problem](/guides/modeling/diet/) | A model whose data is kept apart from its formulation. |
| [Transportation](/guides/modeling/transportation/) | Variables indexed over pairs. |
| [Blending](/guides/modeling/blending/) | A percentage requirement written as a linear constraint. |
| [Staff scheduling](/guides/modeling/staff-scheduling/) (preview) | Whole-number variables, the linear relaxation, the dual bound and the gap. |
| [Facility location](/guides/modeling/facility-location/) (preview) | A yes/no decision that switches a quantity on. |
| [Project selection](/guides/modeling/project-selection/) (preview) | Rules between yes/no decisions written as linear rows. |
| [Model with einheit.form](/guides/modeling/einheit-form/) (preview) | A model written once with no data, bound to data for a solver, and solved with `einheit.solve`. |

## Solving

| Guide | What it covers |
| --- | --- |
| [Set a time limit or a gap](/guides/solving/limits/) | Stop a MILP search early with a time, gap, node or memory limit, and read what it reports. |
| [Why did my solve stop?](/guides/solving/why-did-my-solve-stop/) | Tell a proof from a stop, find out which limit or failure ended an LP solve, and what to change. |
| [Re-solve an LP after changing it](/guides/solving/re-solve/) | Change column bounds and re-solve from the previous basis with `reoptimize`. |

## Logging and monitoring

| Guide | What it covers |
| --- | --- |
| [Produce custom logs](/guides/monitoring/custom-logs/) | Write a solve's progress in your own format, from a Rust program, the command line or Python. |
| [Stop a solve on your own condition](/guides/monitoring/stop-a-solve/) | End a solve when your program decides to, such as on a cancel request. |

## Extending the MILP search

These guides use the MILP solver's plugin kinds, which are a preview.

| Guide | What it covers |
| --- | --- |
| [Add a lazy constraint](/guides/milp/lazy-constraints/) | Enforce constraints that are too many to write into the model, such as subtour elimination for a TSP. |
| [Add your own cutting planes](/guides/milp/cutting-planes/) | Tighten the relaxation with valid inequalities you know for your problem. |
| [Plug in your own branching rule](/guides/milp/branching-rule/) | Choose the column the search branches on. |
| [Feed the search your own solutions](/guides/milp/heuristic/) | Offer integer-feasible points from a heuristic of your own. |

## Writing plugins

| Guide | What it covers |
| --- | --- |
| [Write, build and load your first plugin](/guides/plugins/first-plugin/) | Create a plugin crate with one observer, build it, and load it into the `einheit` command. |
| [Give your plugin settings](/guides/plugins/settings/) | Declare, read and set an item's settings. |
| [Replace the LP solver with your own](/guides/plugins/lp-backend/) | Run LP solves with another solver, wrapped as an LP backend. |
