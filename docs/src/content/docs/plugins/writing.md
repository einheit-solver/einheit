---
title: Writing a plugin in Rust
description: Write an einheit plugin in Rust with einheit-plugin-sdk — an LP backend, a dual pricer, observers, controllers, the MILP kinds and settings — and build it as a library einheit loads.
sidebar:
  order: 3
---

A Rust plugin is a library crate built as a `cdylib`. It uses
[`einheit-plugin-sdk`](https://docs.rs/einheit-plugin-sdk), which turns ordinary Rust types into the
[plugin ABI](/plugins/abi/), so the plugin contains no `unsafe` code.

## Set up the crate

```sh
cargo new --lib my-plugin
cd my-plugin
cargo add einheit-plugin-sdk
```

Set the crate type in `Cargo.toml`. `cdylib` is the library einheit loads; `rlib` lets the crate's
own tests use it.

```toml
[lib]
crate-type = ["cdylib", "rlib"]
```

## Describe the plugin

A plugin is a `Plugin` value: a name, a version, the settings it declares and its items. Export it
with `export_plugin!`. Built as a library, the crate's `einheit_plugin_entry` function returns this
plugin; linked into a program, the plugin is part of `Registry::builtin()`:

```rust
use einheit_plugin_sdk::{Plugin, Setting};

fn plugin() -> Plugin {
    Plugin::new("my-plugin", env!("CARGO_PKG_VERSION"))
        .observer("log", |_config| Ok(Log))
        .controller("budget", |config| Ok(Budget::from(config)))
        .setting(Setting::int("max_iterations", 10_000, "Stop after this many iterations."))
        .lp_backend("fast", &[], |_config| Ok(Fast))
}

einheit_plugin_sdk::export_plugin!(plugin);
```

The name is the prefix of every item: this plugin's parts are `my-plugin.log`, `my-plugin.budget`
and `my-plugin.fast`. Use the crate's name. `plugin()` runs once, the first time einheit reads the
library.

A `setting` belongs to the item added just before it: here `max_iterations` is the budget
controller's, and a run sets it as `controllers.my-plugin.budget.max_iterations`. Each item takes a
function that creates it from its settings. einheit calls it each time a run selects the item:
once per solve for a backend, once per run for an observer or a controller. Return an `Err` to
refuse; einheit stops the run with the message and the item's name.

## Write an observer

An observer implements `Observer`. Every event has a default that does nothing, so implement the
ones you need:

```rust
use einheit_plugin_sdk::{Observer, Progress, SolutionView};

struct Log;

impl Observer for Log {
    fn on_progress(&self, p: &Progress) {
        eprintln!("{:>8} iterations  {}", p.iterations, p.phase.label());
    }

    fn on_solve_end(&self, s: &SolutionView<'_>) {
        eprintln!("ended {} with objective {}", s.status.as_str(), s.objective);
    }
}
```

einheit may call an observer from several threads at once, so the methods take `&self`. Keep state
behind a `Mutex` or an atomic. When reports are made and what they contain is described in
[Callbacks in a Rust program](/plugins/callbacks/#when-reports-are-made).

## Write a controller

A controller implements `Controller` and answers each progress report with `Control::Continue` or
`Control::Stop`:

```rust
use einheit_plugin_sdk::{Config, Control, Controller, Progress};

struct Budget {
    max_iterations: u64,
}

impl From<&Config> for Budget {
    fn from(config: &Config) -> Self {
        let max = config.int("max_iterations").unwrap_or(10_000);
        Self { max_iterations: u64::try_from(max).unwrap_or(0) }
    }
}

impl Controller for Budget {
    fn poll(&self, p: &Progress) -> Control {
        if p.iterations >= self.max_iterations { Control::Stop } else { Control::Continue }
    }
}
```

A stopped solve reports `stop_reason = "stopped"` and names the controller, here
`my-plugin.budget`.

## Write an LP backend

A backend implements `LpBackend`. einheit creates one per solve and calls `solve` from one thread:

```rust
use einheit_plugin_sdk::{
    Error, LpBackend, LpView, SolutionOut, SolveCtx, Status, StopReason,
};

struct Fast;

impl LpBackend for Fast {
    fn solve(
        &mut self,
        lp: &LpView<'_>,
        ctx: &SolveCtx<'_>,
        out: &mut SolutionOut<'_>,
    ) -> Result<(), Error> {
        let x = vec![0.0; lp.n_cols];          // your algorithm here
        out.set_x(&x)?;
        out.set_objective(lp.obj_offset);
        out.set_status(Status::Optimal, StopReason::Concluded);
        Ok(())
    }
}
```

`LpView` is the model: the objective, the bounds, the column types, and the constraint matrix
stored by column (`col_ptr`, `row_idx`, `val`). Infinite bounds are `f64::INFINITY` and its
negative. The view borrows einheit's arrays for the call; copy what you keep.

Write the solution through `out`. Set the status always; set the point with `set_x` (one value per
column) and the row duals with `set_row_duals` (one per row) when you have them. A vector of the
wrong length is refused.

`SolveCtx` carries the run's limits (`time_limit`, `iteration_limit`) and its thread budget
(`threads`). Use it to report progress, which the run's observers see and its controllers answer:

```rust
use einheit_plugin_sdk::{Control, Phase, Progress, ProgressEvent};

let progress = Progress {
    phase: Phase::Other,
    event: ProgressEvent::Periodic,
    iterations: 100,
    objective: 12.5,
    primal_infeasibility: 0.0,
    dual_infeasibility: 0.0,
    elapsed: 0.3,
};
if ctx.report(&progress) == Control::Stop {
    out.set_status(Status::Stopped, StopReason::Controller);
    return Ok(());
}
```

A backend solves the model it is given. The built-in simplex's presolve and scaling do not run in
front of it. The `&[]` passed to `lp_backend` says the backend reads none of einheit's own
settings; a run that sets one is refused while the backend is selected. Name the tables it does
read, as they sit under `lp.simplex`, if it honours them: `&["presolve"]` reads
`lp.simplex.presolve.*`.

### Solve with einheit's own simplex

A backend can call einheit's simplex with different settings. Depend on `einheit` as well, copy the
view into a model with `einheit::plugin::lp_from_view`, and write the result with
`einheit::plugin::write_solution`:

```rust
use einheit::lp::Options;

let model = einheit::plugin::lp_from_view(lp);
let solution = einheit::lp::solve(&model, &Options::default());
einheit::plugin::write_solution(&solution, out)
```

## Write a dual pricer

A dual pricer chooses the leaving row inside the built-in dual simplex. Everything else in the
solve — presolve, scaling, the ratio test, the factorization — is einheit's. A pricer implements
`DualPricer` and is added with `dual_pricer`:

```rust
use einheit_plugin_sdk::{DualPivot, DualPricer, Plugin};

/// The row with the largest infeasibility relative to a running count of how often it left.
#[derive(Default)]
struct Relative {
    left: Vec<f64>,
}

impl DualPricer for Relative {
    fn start(&mut self, rows: usize) {
        self.left = vec![1.0; rows];
    }

    fn choose_leaving(&mut self, infeasibility: &[f64]) -> Option<usize> {
        (0..infeasibility.len())
            .filter(|&i| infeasibility[i] > 0.0)
            .max_by(|&a, &b| {
                (infeasibility[a] / self.left[a]).total_cmp(&(infeasibility[b] / self.left[b]))
            })
    }

    fn update(&mut self, pivot: &DualPivot<'_>) {
        self.left[pivot.row] += 1.0;
    }
}

fn plugin() -> Plugin {
    Plugin::new("my-plugin", env!("CARGO_PKG_VERSION"))
        .dual_pricer("relative", |_config| Ok(Relative::default()))
}
```

einheit creates a pricer for each solve and calls it from one thread: `start` once, then
`choose_leaving` for each leaving row and `update` after each pivot. `infeasibility[i]` is the
primal infeasibility past tolerance of the basic variable of row `i`, and `0.0` for a row that may
not leave. Return a row whose infeasibility is positive, or `None` when there is none.

`update` receives the leaving row, the entering column `α = B⁻¹a_q` (the pivot element is
`column[row]`) and the exact `‖ρ‖²` of the leaving row's BTRAN image `ρ = B⁻ᵀe_r`. A pricer that
keeps steepest-edge weights also needs `τ = B⁻¹ρ`. It costs one extra FTRAN per pivot, so einheit
computes it only for a pricer that asks:

```rust
use einheit_plugin_sdk::PricerRequests;

fn requests(&self) -> PricerRequests {
    PricerRequests { tau: true }
}
```

`pivot.tau` then holds it, except after a pivot where a refactorization fell between forming it
and the pivot. The example plugin's `steepest-edge` pricer uses it for the Forrest–Goldfarb weight
update.

Three more events reach the pricer, each with a default that does nothing:

- `resume(rows, same_basis)` replaces `start` on a warm re-solve through a persistent warm-start
  handle: einheit keeps the pricer of the previous solve. `same_basis` is `true` when the solve
  enters on the basis that solve left on, so weights kept for it are still current. The default
  calls `start`.
- `phase_start(phase)` as dual phase 1 or dual phase 2 begins.
- `refactorized()` after the basis is refactorized from scratch.

The pricer owns the whole choice: the built-in pricers' positive-edge preference does not apply to
it. einheit keeps the solve correct whatever the pricer picks: a row that may not leave, or `None`
while one may, is replaced by the row with the largest infeasibility. A pricer changes the path
and the time to the optimum, never the optimum. A run selects it with
`lp.simplex.method.dual.pricing.use = "my-plugin.relative"`; see
[Selecting plugins](/plugins/selecting/#choose-the-dual-pricer).

## Write a MIP item

:::caution[Preview]
The MIP plugin kinds are part of the MILP preview. Their Rust traits and settings may change in
any release.
:::

The `mip` module of `einheit-plugin-sdk` adds the four kinds of the MILP search to `Plugin`, through
the trait `MipItems`:

| Method | Trait the item implements |
| --- | --- |
| `mip_brancher(name, create)` | `Brancher`: `branch`, and optionally `observe` and `fork` |
| `mip_heuristic(name, at_root, node_every, create)` | `Heuristic`: `run` |
| `mip_heuristic_with(name, at_root, node_every, data, create)` | `Heuristic`: `run`, with the job data it declares |
| `mip_separator(name, node_every, create)` | `Separator`: `separate` |
| `mip_lazy(name, create)` | `LazyCheck`: `check` |

```rust
use einheit_plugin_sdk::mip::{AtRoot, MipItems};
use einheit_plugin_sdk::{Plugin, Setting};

fn plugin() -> Plugin {
    Plugin::new("my-plugin", env!("CARGO_PKG_VERSION"))
        .mip_brancher("max-cost", |config| Ok(MaxCost::new(config)))
        .setting(Setting::bool("log", false, "Print each branching decision."))
        .mip_heuristic("round-down", AtRoot::Inline, 0, |_| Ok(RoundDown))
        .mip_separator("cover", 0, |_| Ok(Cover))
        .mip_lazy("subtours", |_| Ok(Subtours))
}
```

`create` builds the item from its settings each time a run selects it. Heuristics, separators and
lazy-constraint checks are created once per solve and called from every racer at once, so they
take `&self` and must be `Send + Sync`. A brancher is created once per racer and takes
`&mut self`. Each call receives a `Ctx`: the model, the best point, the time left, and
`offer_point`. What each kind receives and may return is on its page:
[Brancher](/plugins/kinds/brancher/), [Primal heuristic](/plugins/kinds/heuristic/),
[Cut separator](/plugins/kinds/separator/) and [Lazy-constraint check](/plugins/kinds/lazy/).
What the search checks about every point and row is in [MIP plugins](/plugins/mip/).

## Errors and panics

Return `Err(Error)` from a factory or from `solve` to fail with a message; einheit reports it with
the item's name. A panic in a factory or in `solve` is caught at the boundary and reported the same
way. A panic in an observer event, a controller poll, or a dual pricer's `start` or `update` is
printed to standard error and the call is dropped, since those calls cannot fail; a panic in
`choose_leaving` leaves that choice to einheit. A panic in a MIP item's `branch`, `run`,
`separate` or `check` is reported as that call's error, and a panic in a brancher's `observe` is
printed and dropped. No panic crosses into einheit.

## Build and load

Install the crate into the user plugin folder, and select its parts by name:

```sh
cargo einheit install --path .
einheit lp model.mps --set lp.use=my-plugin.fast
```

Or build it and name the library by path:

```sh
cargo build --release
einheit lp model.mps --set plugins.path=target/release --set lp.use=my-plugin.fast
```

See [Loading plugins](/plugins/loading/) for the plugin path and [Selecting plugins](/plugins/selecting/)
for choosing parts and setting their settings.

A plugin built for one version of the plugin ABI is refused by an einheit that reads another:
rebuild it against the SDK version that matches your einheit.

## Add a plugin to your own program

A program that uses einheit as a library can compile a plugin crate into itself instead of loading
it. Add the crate as a dependency and name it once, so Rust links it:

```sh
cargo add my-plugin
```

```rust
use my_plugin as _; // links the crate; nothing else in the program needs to name it

let registry = einheit::plugin::Registry::builtin(); // holds my-plugin's parts
```

`Registry::builtin()` holds the plugin of every linked crate that exports its plugin with
`export_plugin!`. Rust leaves out a dependency the code never names, so without the `use` line the
plugin is missing. Export one plugin per crate.

A plugin defined in the program itself is added with an entry function from `plugin_entry!`:

```rust
use einheit::plugin::Registry;

einheit_plugin_sdk::plugin_entry!(fn my_entry = plugin);

let registry = Registry::builtin().with(my_entry())?;
```

To build the plugin at run time, pass the `Plugin` value to `add_plugin`. Its item factories may
capture values from your program:

```rust
let mut registry = Registry::builtin();
registry.add_plugin(plugin())?;
```

The plugin goes through the same function tables as a loaded library, and a run selects its items
by name. For a MIP item, start from `einheit::mip::plugin::registry()`, which also holds einheit's
own MIP parts; [MILP from Rust](/library/mip/#plugins-from-rust) has a branching rule built this
way.

## An example to copy

The `einheit-example-plugin` crate in the einheit repository has an item of seven kinds, one module
each: an LP backend, a dual pricer, an observer, a controller with a setting, a brancher with a
setting, a primal heuristic and a cut separator. Its tests run the LP items through a registry. The
`tsp` plugin in `crates/einheit/tests/tsp-plugin` has a lazy-constraint check. See
[Examples](/plugins/examples/), and each kind's page for the code and a run.
