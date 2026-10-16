---
title: Callbacks in a Rust program
description: Watch a solve's progress with an observer, and stop a solve early with a controller, from a Rust program that uses einheit as a library.
sidebar:
  order: 2
---

A solve reports its progress to the callbacks set on `Options::callbacks`. This page describes
them for a Rust program that uses einheit as a library, with closures and types compiled into the
program. A plugin supplies the same two kinds; see [Observer](/plugins/kinds/observer/) and
[Controller](/plugins/kinds/controller/). The reports and their timing are the same either way.

There are two kinds:

- An **observer** reads each report. A solve takes the same pivots to the same answer with or
  without observers.
- A **controller** reads each report and can stop the solve.

With no callbacks set, which is the default, the solve makes no reports.

## When reports are made

A report is made at two kinds of point:

| Event | When |
| --- | --- |
| `ProgressEvent::Refactorization` | each time the basis is refactorized from scratch while a simplex phase runs, typically every few dozen to few hundred pivots |
| `ProgressEvent::PhaseEnd` | once at the end of each phase that ran |

Reports are never made per pivot. A warm re-solve (`reoptimize`, `LpReopt`) makes no reports.

Each report is a `Progress` value:

| Field | Meaning |
| --- | --- |
| `phase` | the running phase: `PrimalPhase1`, `DualPhase1`, `DualPhase2`, `PrimalPhase2` or `Cleanup` |
| `event` | `Refactorization` or `PhaseEnd` |
| `iters` | simplex pivots so far; never decreases within a solve |
| `objective` | the objective of the current point, in the sense of the model the simplex runs on; `NaN` in `DualPhase1` |
| `primal_infeasibility` | the sum of bound violations of the basic variables |
| `dual_infeasibility` | the sum of wrong-signed reduced costs; `NaN` where the running loop keeps none |
| `elapsed` | time since the solver was built for the model |

After presolve, `objective` is the reduced model's objective, which equals the original model's at
the optimum.

## Add an observer

Any closure `Fn(&Progress) + Send + Sync` is an observer:

```rust
use einheit::lp::simplex::{Callbacks, Options, Progress, solve};

let options = Options {
    callbacks: Callbacks::new().observe(|p: &Progress| {
        eprintln!("{:>8} pivots  {}  objective {:.6}", p.iters, p.phase, p.objective);
    }),
    ..Options::default()
};
let solution = solve(&lp, &options);
```

For an observer with state, implement `Observer` on a type. Observers take `&self` and must be
`Send + Sync`, because the solves an `Options` value is cloned into share them. Keep state behind a
`Mutex` or an atomic:

```rust
use std::sync::Mutex;
use einheit::lp::simplex::{Observer, Progress};

#[derive(Default)]
struct Trace(Mutex<Vec<(u64, f64)>>);

impl Observer for Trace {
    fn on_progress(&self, p: &Progress) {
        self.0.lock().unwrap().push((p.iters, p.objective));
    }
}
```

Use `Callbacks::add_observer` with an `Arc` to keep a handle to the observer after the solve.

## Stop a solve with a controller

A controller has a name and answers each report with `Control::Continue` or `Control::Stop`:

```rust
use std::time::Duration;
use einheit::lp::simplex::{Callbacks, Control, Controller, Options, Progress, solve};

/// Stops once the solve has used its budget of wall time.
struct Budget(Duration);

impl Controller for Budget {
    fn name(&self) -> &str {
        "budget"
    }

    fn poll(&self, p: &Progress) -> Control {
        if p.elapsed >= self.0 { Control::Stop } else { Control::Continue }
    }
}

let options = Options {
    callbacks: Callbacks::new().control(Budget(Duration::from_secs(5))),
    ..Options::default()
};
let solution = solve(&lp, &options);
```

A stopped solve ends at its next loop iteration, the same way an expired `time_limit` ends it. It
returns:

- `status`: `Status::IterationLimit`
- `stop_reason`: `StopReason::Stopped` (`"stopped"` on the wire)
- `stopped_by`: the name of the controller that asked to stop

Controllers are polled after the observers, in the order they were added. When several ask to stop
at the same report, the first one added is named. A stop asked for at the last report of a solve
that then finishes is not reported: the solve concluded, and `stopped_by` is `None`.

A controller can only end a solve early. It cannot change the path the solve takes.

## Tracing

With the `tracing` Cargo feature, einheit has a built-in observer, `tracing`, that
re-emits every event as a [`tracing`](https://docs.rs/tracing) event under the target `einheit`:

| Event | Level | Fields |
| --- | --- | --- |
| `solve_start` | `INFO` | `backend`, `rows`, `cols`, `nonzeros` |
| `progress` | `DEBUG` | `phase`, `kind`, `iters`, `objective`, `primal_infeasibility`, `dual_infeasibility`, `elapsed_secs` |
| `solve_end` | `INFO` | `status`, `stop_reason`, `objective`, `iters` |

Select it by name, from a program through the registry or on the command line:

```rust
let callbacks = einheit::plugin::Registry::builtin().callbacks(&["tracing"], &[])?;
```

```console
$ einheit lp model.mps --set observers.use=tracing
```

Install a `tracing` subscriber, for example `tracing-subscriber` with JSON output, to receive the
events. `on_solve_start` and `on_solve_end` are called when a solve runs through the registry or
the command line; a bare `solve` call makes progress reports only.

## Cost

With no callbacks, a solve checks one `Option` at each refactorization and each phase end. With
callbacks, it builds a report at those points from values the solver already holds. A stop sets the
same deadline a time limit sets, so a solve that is never stopped does no extra work in its loops.
