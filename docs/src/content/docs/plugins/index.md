---
title: Plugins
description: What an einheit plugin is, which parts it can supply, and how a part is selected by name.
sidebar:
  order: 1
---

A plugin is a Rust crate that adds parts to einheit. A part is selected by name at run time, so a
program or a build of the `einheit` command can use parts that einheit itself does not ship.

## What a plugin can supply

| Part | What it does | Page |
| --- | --- | --- |
| LP backend | Solves a whole LP in place of the built-in simplex. | [Writing a plugin](/plugins/writing/) |
| Observer | Watches a solve's progress. It cannot change the solve. | [Observers and controllers](/plugins/callbacks/) |
| Controller | Watches a solve's progress and can stop it. | [Observers and controllers](/plugins/callbacks/) |
| Seat | Replaces one strategy of the built-in simplex, such as the dual pricer. | [Replacing one seat](/plugins/seats/) |
| An extension item | A part of a kind that another crate defines. | [Writing a plugin](/plugins/writing/) |

## Names

Every part has a qualified name, `<plugin>.<item>`. The plugin name is, by convention, the crate's
name. einheit's own parts use the plugin name `einheit`: the built-in simplex is the backend
`einheit.simplex`.

A name without a plugin, such as `simplex`, is accepted when exactly one plugin has a part of that
kind with that name. If several plugins have one, the lookup fails and lists the qualified names to
choose from.

Plugin and item names use lower-case ASCII letters, digits, `-` and `_`, and start with a letter.

Python code can watch and stop a solve too; see [Python callbacks and plugins](/python/plugins/).

## Registering is not selecting

Adding a plugin to a registry makes its parts available. It does not change what a solve does. A
part runs only when a caller names it, for example as the backend of a solve or in the list of
observers.

## The registry

`einheit::plugin::Registry` holds the plugins. `Registry::builtin()` starts with einheit's own
parts, and `with` adds a plugin:

```rust
use einheit::plugin::Registry;

let registry = Registry::builtin().with(my_plugin::plugin())?;
let solved = registry.solve("my-plugin.fast", &lp, &options)?;
println!("{} from {}", solved.backend, solved.plugin); // my-plugin.fast from my-plugin@0.1.0
```

A registry refuses a plugin, and stays unchanged, when:

- another plugin already has its name,
- it registers two parts of the same kind with the same name, or
- a plugin or item name is not valid.

## Trust

einheit does not check an answer a plugin backend returns. Using a plugin means trusting it. Every
solve run through the registry reports the backend's qualified name and its plugin as
`name@version` in `Solved`, so a result can be traced to the code that produced it.

## Using plugins from the command line

`einheit plugin add <crate>` rebuilds the `einheit` binary with a plugin compiled in; see
[Building einheit with plugins](/plugins/installing/). A program that links plugins itself can
also run the `einheit` command with them by calling
`einheit::cli::main_with(registry, &args)` from its `main`:

```rust
use einheit::plugin::Registry;
use std::process::ExitCode;

fn main() -> ExitCode {
    let registry = Registry::builtin().with(my_plugin::plugin()).expect("plugin registers");
    let args: Vec<String> = std::env::args().skip(1).collect();
    einheit::cli::main_with(registry, &args)
}
```

`--version` then names the linked plugins, for example `0.4.0 (plugins: my-plugin@0.1.0)`.
