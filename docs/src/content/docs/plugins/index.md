---
title: Plugins
description: What an einheit plugin is, which parts it can supply, how einheit loads it, and how a part is selected by name.
sidebar:
  order: 1
---

A plugin is a shared library that adds parts to einheit. einheit loads it at run time, so a plugin
works with the `einheit` command and with the libraries as they are installed, without rebuilding
them. A plugin can be written in [Rust](/plugins/writing/) with the
[`einheit-plugin-sdk`](https://docs.rs/einheit-plugin-sdk) crate, in [C](/plugins/c/) or
[C++](/plugins/cpp/) with the SDK's [CMake package](/plugins/building/), or in any language that can
export C functions, against the [plugin ABI](/plugins/abi/). The C++ layer covers the four LP
kinds.

## What a plugin can supply

| Part | What it does | ABI kind name |
| --- | --- | --- |
| [LP backend](/plugins/kinds/lp-backend/) | Solves a whole LP in place of the built-in simplex. | `lp-backend` |
| [Dual pricer](/plugins/kinds/dual-pricer/) | Chooses the leaving row inside the built-in dual simplex. | `dual-pricer` |
| [Primal pricer](/plugins/kinds/primal-pricer/) | Chooses the entering variable inside the built-in primal simplex. | `primal-pricer` |
| [Ratio test](/plugins/kinds/ratio-test/) | Chooses the leaving row inside the built-in primal simplex. | `ratio-test` |
| [Observer](/plugins/kinds/observer/) | Watches a solve's progress. It cannot change the solve. | `observer` |
| [Controller](/plugins/kinds/controller/) | Watches a solve's progress and can stop it. | `controller` |
| [Brancher](/plugins/kinds/brancher/) | Chooses the column to branch on at a node of the MILP search. | `mip-brancher` |
| [Primal heuristic](/plugins/kinds/heuristic/) | Offers integer-feasible points to the MILP search. | `mip-heuristic` |
| [Cut separator](/plugins/kinds/separator/) | Adds cutting planes to the MILP search's relaxation. | `mip-separator` |
| [Lazy-constraint check](/plugins/kinds/lazy/) | Rejects a candidate point of the MILP search and adds the rows it violates. | `mip-lazy` |

Each kind's page says what einheit calls it with, what it may return, what einheit guarantees
whatever it returns, and how a run selects it, and shows an example in every language that has
one. [Examples](/plugins/examples/) lists them all.

The four MIP kinds are part of the [MILP solver](/milp/), a preview; [MIP plugins](/plugins/mip/)
describes what they share. A plugin can also declare [settings](/plugins/settings/), which a run
sets by name. Of the strategies inside the built-in simplex, a plugin can replace the dual pricer;
a simplex that differs in more than that is supplied as a whole LP backend.

## Names

A plugin's part has a qualified name, `<plugin>.<item>`, such as `my-plugin.fast`. einheit's own
parts have no plugin name: the built-in simplex is the backend `simplex`, its dual pricers are
`steepest`, `devex` and `dantzig`, and the built-in observer is `tracing`. The MILP solver's own
branching rules and cut separators are listed in [Solver settings](/cli/config/#selecting-components).
No plugin may be named like one of them.

A name without a plugin, such as `fast`, names einheit's own part of that name if there is one,
and otherwise the part of that kind and name when exactly one loaded plugin has it. If several
plugins have one, the lookup fails and lists the qualified names to choose from.

Plugin and item names use lower-case ASCII letters, digits, `-` and `_`, and start with a letter.

## Installing a plugin

A plugin is installed into the user plugin folder with `cargo einheit install`, and every einheit
host finds it there by name, with no path:

```console
$ cargo install cargo-einheit
$ cargo einheit install my-plugin
$ einheit lp model.mps --set lp.use=my-plugin.fast
```

See [Loading plugins](/plugins/loading/) for the folder and the other places einheit looks, and
[Distributing a plugin](/plugins/distributing/) for publishing one.

## Loading is not selecting

Loading a plugin makes its parts available. It does not change what a solve does. A part runs only
when a run names it, as the backend, in the list of observers or controllers, or in one of the
MILP search's strategies. See [Loading plugins](/plugins/loading/), [Selecting plugins](/plugins/selecting/)
and, from Python, [Plugins in Python](/plugins/python/).

## How einheit's own parts relate

einheit's own parts are written with the same SDK and enter through the same function tables as a
loaded plugin's. A plugin can do everything a built-in part of the same kind can.

## Trust

Loading a library runs its code, and einheit does not check an answer a plugin backend returns.
Load only plugins you trust. einheit checks what it can when it loads a plugin and on every call:
the ABI version, the size of every table, every name, the presence of each required function, and
the length of every vector a backend returns. Every solve reports the backend's qualified name and
its plugin as `name@version`, so a result can be traced to the code that produced it.

## Use plugins from a Rust program

`einheit::plugin::Registry` holds the plugins. `Registry::builtin()` starts with einheit's own
parts, and `load` adds a plugin library:

```rust
use einheit::plugin::Registry;

let mut registry = Registry::builtin();
registry.load("plugins/libmy_plugin.so")?;
let solved = registry.solve("my-plugin.fast", &lp, &options)?;
println!("{} from {}", solved.backend, solved.plugin); // my-plugin.fast from my-plugin@0.1.0
```

A program can also compile a Rust plugin into itself and add it with `Registry::add`; see
[Writing a plugin](/plugins/writing/#add-a-plugin-to-your-own-program).

A registry refuses a plugin, and stays unchanged, when:

- the plugin was built for another plugin ABI version,
- another plugin already has its name,
- it has two parts of the same kind with the same name, or
- a plugin, item or setting name is not valid.
