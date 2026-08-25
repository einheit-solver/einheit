---
title: Quick start
description: Solve an LP from the command line, from Rust, and from Python.
sidebar:
  order: 3
---

import { Tabs, TabItem } from '@astrojs/starlight/components';

The same solver, three ways in. Pick one.

<Tabs>
  <TabItem label="Command line">
    The binary takes an instance and, optionally, a subcommand. With no subcommand it decides LP vs
    MIP **from the parsed model** — whether any column is marked integer or binary.

    ```console
    $ einheit afiro.mps
    Running einheit-lp 0.0.0
    Model status: Optimal
    Objective value: -464.753142857143
    Simplex iterations: 13
    ```

    Force the engine when you want the other reading — `einheit lp` on an integer model solves its
    **relaxation**:

    ```console
    $ einheit lp knap8.mps
    Running einheit-lp 0.0.0
    Model status: Optimal
    Objective value: 20.000000000000
    Simplex iterations: 1
    ```

    The format is chosen by file extension: `.lp` is read as [CPLEX LP](/einheit/formats/lp/),
    anything else (including `.mps`) as [MPS](/einheit/formats/mps/).

    Next: [the `einheit` command](/einheit/cli/) and [`einheit lp` flags](/einheit/cli/lp/).
  </TabItem>
  <TabItem label="Rust">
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

    `solve` returns no error type and does not panic on a well-formed model: every outcome is a
    `Status`. `Options::default()` **is** the shipped configuration — see
    [How configuration works](/einheit/start/configuration/).

    Next: [Embedding einheit-lp](/einheit/library/embedding/).
  </TabItem>
  <TabItem label="Python">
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
  </TabItem>
</Tabs>

## Then what?

For anyone past their first solve, the most useful page is
[How configuration works](/einheit/start/configuration/) — it explains the one rule that makes the
rest of the option surface readable: **`Options::default()` is the shipped configuration, and an
individual type's `Default` almost never is.**
