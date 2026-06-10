---
title: Install & CLI usage
description: Build lp einheit from source and run the lp-einheit CLI on an MPS file — output format and exit codes.
---

## Build from source

lp einheit is not yet published to crates.io. Build it from the
[repository](https://github.com/Dniskk/einheit) with a recent Rust toolchain (edition 2024,
Rust 1.96+):

```console
$ git clone https://github.com/Dniskk/einheit
$ cd einheit
$ cargo build --release -p lp-einheit
```

The optimized binary lands at `target/release/lp-einheit`. (A debug build —
`cargo build -p lp-einheit` — also works and is fine for small instances, just slower.)

You can also run it without installing, straight from the workspace:

```console
$ cargo run --release -p lp-einheit -- instance.mps
```

## Running the solver

The CLI takes a single argument: the path to an [MPS file](../input-format/).

```console
$ lp-einheit afiro.mps
Running lp-einheit 0.0.0
Model status: Optimal
Objective value: -464.7531428571
Simplex iterations: 42
```

The output is line-oriented and deliberately mirrors the format
[HiGHS](https://highs.dev/) prints, so the same log-parsing tooling reads both:

- `Running lp-einheit <version>` — banner with the crate version.
- `Model status: <status>` — one of `Optimal`, `Infeasible`, `Unbounded`, or `Iteration limit`.
- `Objective value: <value>` — the optimum in the model's original sense, printed to 12 decimal
  places. **Only printed when the status is `Optimal`.**
- `Simplex iterations: <n>` — how many simplex pivots the solve took.

### Exit status

| Situation | Exit code |
| --- | --- |
| Solve ran to a conclusion (optimal / infeasible / unbounded / iteration limit) | `0` (success) |
| No argument given, file unreadable, or the MPS failed to parse | non-zero (failure), with a message on stderr |

A non-`Optimal` *solve* (e.g. a genuinely infeasible model) is **not** an error — it exits `0` and
reports the status. Only usage and input errors fail. For example:

```console
$ lp-einheit
usage: lp-einheit <instance.mps>

$ lp-einheit missing.mps
lp-einheit: cannot read missing.mps: No such file or directory (os error 2)

$ lp-einheit broken.mps
lp-einheit: MPS parse error (line 3): unknown row sense `X` (expected N/L/G/E)
```

Parse errors are **line-tagged** so you can find the offending record quickly.
