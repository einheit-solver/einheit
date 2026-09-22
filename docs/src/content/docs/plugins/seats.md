---
title: Replacing one seat
description: Put your own strategy type in one seat of the built-in simplex and select it by name, with every other seat chosen by the settings.
sidebar:
  order: 6
---

A composition of the built-in simplex has nine **seats**, one per replaceable strategy: the basis
factorization, the primal pricing and ratio test, the orchestrator, the dual pricer, the dual
ratio test, the dual phase 1, the scaler and the presolver. See
[Entry points](/library/entry-points/) for the seat traits.

An LP backend replaces the whole solver. A seat plugin replaces one seat and leaves the rest of the
built-in simplex, and every setting that chooses the other seats, as it is.

:::caution[Unstable]
The seat traits change as the solver changes. Registering a seat needs the `unstable-seats` Cargo
feature, and a seat plugin should depend on the exact einheit version it was built against, for
example `einheit = { version = "=0.4.0", features = ["unstable-seats"] }`.
:::

## Register a seat

Implement the seat's trait and `Strategy` on your type, then register it with the `SeatFns`
constructor for that seat:

```rust
use einheit::lp::simplex::SeatFns;

fn register(&self, r: &mut Registrar<'_>) {
    r.seat("my-pricer", SeatFns::dual_pricer::<MyPricer>());
}
```

| Constructor | Seat |
| --- | --- |
| `SeatFns::basis::<T>()` | basis factorization |
| `SeatFns::pricing::<T>()` | primal entering rule |
| `SeatFns::ratio_test::<T>()` | primal leaving rule |
| `SeatFns::orchestrator::<T>()` | per-pivot orchestrator |
| `SeatFns::dual_pricer::<T>()` | dual leaving-row rule |
| `SeatFns::dual_ratio_test::<T>()` | dual ratio test |
| `SeatFns::dual_phase1::<T>()` | dual phase 1 |
| `SeatFns::scaler::<T>()` | scaler |
| `SeatFns::presolver::<T>()` | presolver |

Each constructor compiles your type against every built-in choice of the other runtime-selected
seats, so the solve is fully compiled for your type with no dynamic dispatch per pivot. The cost is
build time: a dual pricer adds 6 compiled variants of the solver, a dual phase 1 adds 9, and a
basis, a primal rule or an orchestrator adds 18. The scaler and the presolver add none.

## Select a seat

Name the seat with `lp.seat`:

```toml
[lp]
seat = "my-plugin.my-pricer"
```

```console
$ einheit lp model.mps --set lp.seat=my-plugin.my-pricer
```

A program selects one with `Registry::solve_seat(name, &lp, &options)`, or calls the `SeatFns`
directly: `(seat.solve)(&lp, &options)` runs the library pipeline with the seat replaced.

One seat per run. To replace several seats, compose them as a type with `compose!` and register
the result as an [LP backend](/plugins/writing/) that calls `solve_as`.

## Settings that conflict with a seat

A setting that chooses what the seat replaces would be ignored, so the run is refused:

| Seat | Refused settings |
| --- | --- |
| dual pricer | `dual_simplex.pricing` |
| dual ratio test | `dual_simplex.ratio_test.bound_flip`, `dual_simplex.ratio_test.movability_screen` |
| dual phase 1 | `dual_simplex.phase1.method` |
| primal pricing | `primal_simplex.pricer` |
| basis | every `factorization.*` setting |
| presolver | every `presolve.*` setting except `presolve.mode` |

`lp.seat` with a plugin `lp.backend`, and `lp.seat` with `--dive`, are refused as well.
