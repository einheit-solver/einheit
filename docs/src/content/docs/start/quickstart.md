---
title: Quick start
description: Solve an LP and a MIP from the command line, from Rust, and from Python.
sidebar:
  order: 3
---

Three interfaces, the same solver underneath. Pick one.

## From the command line

The binary takes an instance and, optionally, a subcommand. With no subcommand it decides LP vs MIP
**from the parsed model** — whether any column is marked integer or binary.

```console
$ einheit afiro.mps
Running einheit-lp 0.0.0
Model status: Optimal
Objective value: -464.753142857143
Simplex iterations: 13
```

A model with integer markers lands in the MIP engine instead, with its own `key=value` contract:

```console
$ einheit knap8.mps --stats
status=optimal
objective=20
stats.nodes=1
stats.wall_secs=0.000124083
stats.gap=0
stats.lp_iters=1
stats.dive_solves=0
stats.dual_bound=20
stats.heur_incumbents=0
stats.fp_pumps=0
fp.obj_bits=4626322717216342016
```

Force the engine when you want the other reading — `einheit lp` on an integer model solves its
**relaxation**, which is a legitimate thing to ask for:

```console
$ einheit lp knap8.mps
Running einheit-lp 0.0.0
Model status: Optimal
Objective value: 20.000000000000
Simplex iterations: 1

$ einheit mip knap8.mps --time-limit 60 --solution
status=optimal
objective=20
sol.x0=1
sol.x1=1
...
```

Both formats are chosen by file extension: `.lp` is read as [CPLEX LP](/einheit/formats/lp/),
anything else (including `.mps`) as [MPS](/einheit/formats/mps/).

Next: [the `einheit` command](/einheit/cli/), [`einheit lp` flags](/einheit/cli/lp/),
[`einheit mip` flags](/einheit/cli/mip/).

## From Rust

```rust
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, solve};
use einheit_lp::solution::Status;

let text = std::fs::read_to_string("afiro.mps")?;
let lp = parse_mps(&text).expect("valid MPS");

let sol = solve(&lp, &Options::default());

match sol.status {
    Status::Optimal => println!("optimum = {:.6} in {} iterations", sol.objective, sol.iters),
    Status::Infeasible => println!("infeasible"),
    Status::Unbounded => println!("unbounded"),
    Status::IterationLimit => println!("no answer within the resource caps"),
}
# Ok::<(), std::io::Error>(())
```

`solve` never returns an error type and never panics on a well-formed model: every outcome is a
`Status`. `Options::default()` **is** the shipped configuration — see
[How configuration works](/einheit/config/).

Next: [Embedding einheit-lp](/einheit/library/embedding/).

## From Python

```python
import einheit

lp = einheit.parse_mps(open("afiro.mps").read())
sol = einheit.solve(lp)

if sol.is_optimal:
    print("objective:", sol.objective)
    for name, value in zip(lp.col_names, sol.x):
        if abs(value) > 1e-9:
            print(f"  {name} = {value}")
else:
    print("status:", sol.status)
```

The simplex releases the GIL while it runs. There is also a fluent `LpBuilder`, and drop-in
backends for PuLP and Pyomo:

```python
import pulp
from einheit.pulp import EinheitSolver

prob = pulp.LpProblem("demo", pulp.LpMaximize)
x = pulp.LpVariable("x", lowBound=0)
y = pulp.LpVariable("y", lowBound=0)
prob += 3 * x + 2 * y
prob += x + y <= 4
prob += x + 3 * y <= 6
prob.solve(EinheitSolver(msg=False))
```

Next: [Python bindings](/einheit/python/).

## Then what?

The single most useful page for anyone past their first solve is
[How configuration works](/einheit/config/) — it explains the one rule that makes the rest of the
option surface readable: **`Options::default()` is the shipped configuration, and an individual
type's `Default` almost never is.**
