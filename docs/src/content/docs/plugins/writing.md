---
title: Writing a plugin
description: Implement Plugin, register an LP backend, observers, controllers or extension items, and read the plugin's settings.
sidebar:
  order: 3
---

A plugin is a type that implements `einheit::plugin::Plugin`. Add `einheit` to the crate, then
implement three methods.

```sh
cargo add einheit
```

```rust
use einheit::plugin::{Plugin, Registrar};

pub struct MyPlugin;

impl Plugin for MyPlugin {
    fn name(&self) -> &'static str {
        "my-plugin"
    }

    fn version(&self) -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    fn register(&self, r: &mut Registrar<'_>) {
        // add parts here
    }
}

/// The value a program adds to its registry.
pub fn plugin() -> MyPlugin {
    MyPlugin
}
```

`name` is the prefix of every part the plugin registers. Use the crate's name.

## Register an LP backend

An LP backend implements `LpBackend`: it takes a model and a `SolveCtx` and returns a `Solution`.

```rust
use einheit::lp::simplex::{Carry, WithDualPricer, solve_as};
use einheit::lp::{DualDantzig, Lp, Solution};
use einheit::plugin::{LpBackend, SolveCtx};

/// The built-in simplex with Dantzig's rule for the dual pricer.
struct DantzigSimplex;

impl LpBackend for DantzigSimplex {
    fn solve(&mut self, lp: &Lp, ctx: &SolveCtx<'_>) -> Solution {
        solve_as::<WithDualPricer<Carry, DualDantzig>>(lp, ctx.options)
    }
}
```

Register it with a factory. The registry calls the factory each time the backend is used, with the
plugin's settings:

```rust
fn register(&self, r: &mut Registrar<'_>) {
    r.lp_backend("dantzig", |_config| Box::new(DantzigSimplex));
}
```

The backend is now `my-plugin.dantzig`.

`SolveCtx` carries:

| Field | Meaning |
| --- | --- |
| `options` | The run's `Options`: tolerances, limits, and the callbacks. |
| `config` | The plugin's settings. |
| `threads` | How many threads the backend may use. |

A backend should report progress to `ctx.options.callbacks` and stop when a controller asks, if it
can. It returns its `Solution` in the space of the model it was given.

### Warm re-solves

Branch and bound re-solves a model many times from a parent's basis. A backend that can do this
returns a `WarmResolve` from `warm`. The default returns `None`, and such a backend can still solve
single LPs. The built-in backend returns the simplex's `LpReopt`.

## Register an observer or a controller

Observers and controllers are described in [Observers and controllers](/plugins/callbacks/). A
plugin registers a factory for each; the registry builds them when a caller selects them by name:

```rust
use std::sync::Arc;
use einheit::lp::Progress;

fn register(&self, r: &mut Registrar<'_>) {
    r.observer("log", |_config| Arc::new(|p: &Progress| eprintln!("{} pivots", p.iters)));
}
```

A caller builds the callbacks for a solve from their names:

```rust
let callbacks = registry.callbacks(&["my-plugin.log"], &["my-plugin.budget"])?;
let options = Options { callbacks, ..Options::default() };
```

Observers passed through the registry's `solve` also receive `on_solve_start` before the backend
runs and `on_solve_end` with its solution.

## Register an extension item

A crate can define a kind of part of its own, as a trait, and let plugins supply it. A plugin
registers an item of that kind with `extension`, and a caller looks it up with the same type:

```rust
pub trait Greeting: Send + Sync {
    fn greet(&self) -> String;
}

// in a plugin's register:
r.extension::<dyn Greeting>("hello", Arc::new(Hello));

// in the caller:
let greeting = registry.extension::<dyn Greeting>("my-plugin.hello")?;
```

## Settings

A plugin declares its settings in `register`, each with a type, a default and one sentence of
help:

```rust
use einheit::plugin::{SettingKind, SettingSpec, Value};

fn register(&self, r: &mut Registrar<'_>) {
    r.setting(SettingSpec::new("depth", SettingKind::Int, Value::Int(1), "How deep to look."));
    r.setting(SettingSpec::new(
        "mode",
        SettingKind::Choice(&["quick", "thorough"]),
        Value::Str("quick".into()),
        "How to look.",
    ));
    // ...
}
```

The kinds are `Bool`, `Int`, `Float`, `Str` and `Choice`. Each factory receives the plugin's
settings as a `PluginConfig`, with every declared setting at its default unless a run set it. Read
a value with `config.get("depth")`.

On the command line the settings are `[plugins.my-plugin]` in a settings file, or
`--set plugins.my-plugin.depth=3`; see [Selecting plugins](/plugins/selecting/). A program sets
them with `Registry::configure_text` (checked against the declarations) or `Registry::configure`
(replaces them as given).

## Which einheit settings a backend reads

The command line refuses a built-in simplex setting that the selected backend does not read. A
backend registered with `lp_backend` reads none. A backend that reads some, for example because it
calls the built-in simplex with the run's options, declares their tables:

```rust
r.lp_backend_reading(&["simplex", "presolve"], "hybrid", |_| Box::new(Hybrid));
```

`&["*"]` reads every setting.

## Testing a plugin

Build a registry in a test and solve through it:

```rust
#[test]
fn backend_reaches_the_optimum() {
    let registry = Registry::builtin().with(MyPlugin).unwrap();
    let solved = registry.solve("my-plugin.dantzig", &lp, &Options::default()).unwrap();
    assert_eq!(solved.solution.status, Status::Optimal);
}
```
