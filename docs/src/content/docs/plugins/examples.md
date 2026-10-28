---
title: Examples
description: The example plugins for every plugin kind in Rust, C and C++ — where each lives, what it shows, and how to build and run it.
sidebar:
  order: 2
---

Every plugin kind has an example in Rust and in C. The four LP kinds also have one in C++. Each
kind's page renders its examples from the files in the einheit repository, beside the output of a
run. A CI job runs every example and checks that output on every change.

## The examples by kind

| Kind | Rust | C | C++ |
| --- | --- | --- | --- |
| [LP backend](/plugins/kinds/lp-backend/) | `einheit-example-plugin.dantzig`: the built-in simplex with Dantzig's rule | `c-box.box`: a model without rows, each column at the bound its cost favours | `cpp-box.box`: the same as `c-box.box` |
| [Dual pricer](/plugins/kinds/dual-pricer/) | `einheit-example-plugin.steepest-edge`: dual steepest edge, with `τ` | `c-box.largest`: the most infeasible row | `cpp-box.largest`: the same as `c-box.largest` |
| [Observer](/plugins/kinds/observer/) | `einheit-example-plugin.log`: a line per LP report and per better MILP point | `c-counter.count`: counts the progress reports | `cpp-counter.count`: the same as `c-counter.count` |
| [Controller](/plugins/kinds/controller/) | `einheit-example-plugin.pivot-budget`: stops after `max_pivots` pivots | `c-counter.stop`: stops after `after` iterations | `cpp-counter.stop`: the same as `c-counter.stop` |
| [Brancher](/plugins/kinds/brancher/) | `einheit-example-plugin.max-cost`: the fractional column with the largest cost | `c-mip.max-cost`: the same rule | none |
| [Primal heuristic](/plugins/kinds/heuristic/) | `einheit-example-plugin.round-down`: rounds the LP point down | `c-mip.round-down`: the same rule | none |
| [Cut separator](/plugins/kinds/separator/) | `einheit-example-plugin.cover`: knapsack cover inequalities | `c-mip.cover`: the same cuts | none |
| [Lazy-constraint check](/plugins/kinds/lazy/) | `tsp.subtours`: subtour elimination for a TSP | `c-mip.subtours`: the same rows | none |

There are no C++ examples of the MIP kinds because `einheit/plugin.hpp` covers the four LP kinds
only. A C++ plugin can implement a MIP kind against the C header `einheit_mip_plugin.h`.

## Where they are

| Plugin | Language | Directory | Kinds |
| --- | --- | --- | --- |
| `einheit-example-plugin` | Rust | `crates/einheit-example-plugin` | LP backend, dual pricer, observer, controller, brancher, primal heuristic, cut separator |
| `tsp` | Rust | `crates/einheit-mip/tests/tsp-plugin` | lazy-constraint check |
| `c-counter` | C | `crates/einheit-plugin-abi/examples/c-counter` | observer, controller |
| `c-box` | C | `crates/einheit-plugin-abi/examples/c-box` | LP backend, dual pricer |
| `c-mip` | C | `crates/einheit-plugin-abi/examples/c-mip` | brancher, primal heuristic, cut separator, lazy-constraint check |
| `cpp-counter` | C++ | `crates/einheit-plugin-abi/examples/cpp-counter` | observer, controller |
| `cpp-box` | C++ | `crates/einheit-plugin-abi/examples/cpp-box` | LP backend, dual pricer |

`c-counter` and `cpp-box` are also selected from Python once installed into a plugin folder; see
[Building and packaging](/plugins/building/#install-the-plugin).

The models the examples run on are in `crates/einheit-plugin-abi/examples/models` (`two-rows.mps`,
`box.mps`), `crates/einheit/examples/knapsack.lp`, and
`crates/einheit-mip/tests/tsp-plugin/tsp6.lp`.

## Build and run them

Clone the repository and build `einheit` and the Rust plugins from its root:

```console
$ git clone https://github.com/einheit-solver/einheit
$ cd einheit
$ cargo build -p einheit -p einheit-example-plugin
$ cargo build --manifest-path crates/einheit-mip/tests/tsp-plugin/Cargo.toml
```

The Rust libraries are `target/debug/libeinheit_example_plugin.so` and
`crates/einheit-mip/tests/tsp-plugin/target/debug/libeinheit_tsp_plugin.so`. The `tsp` plugin is a
workspace of its own, so it has its own `target` directory.

The C and C++ plugins build with the SDK's CMake project, which builds its examples when it is
the top-level project. It needs CMake 3.25 or newer, a C11 compiler and a C++20 compiler:

```console
$ cmake -S crates/einheit-plugin-abi -B build
$ cmake --build build
```

Each library is then `build/examples/<plugin>/<plugin>.so`. To build the examples against an
installed SDK instead, as a plugin author does, configure `crates/einheit-plugin-abi/examples`
with `CMAKE_PREFIX_PATH` set to the install prefix; see
[Building and packaging](/plugins/building/).

The pages show the library names Linux uses. On macOS the suffix is `.dylib` in place of `.so`.
The commands run from the directory that holds the model; put the full path to each library in
`plugins.path`.

The MILP examples run with `--racers 1`. With one racer the search takes the same path on every
run, so it prints the same lines as the page.
