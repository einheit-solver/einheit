---
title: Install
description: Build the einheit CLI from source, or install the Python bindings.
sidebar:
  order: 2
---

Einheit is not yet published to crates.io or PyPI. Everything is built from the
[repository](https://github.com/Dniskk/einheit).

## The CLI

You need a recent Rust toolchain (edition 2024).

```sh
git clone https://github.com/Dniskk/einheit
cd einheit
cargo build --release -p einheit
```

The optimised binary lands at `target/release/einheit`. A debug build (`cargo build -p einheit`)
also works and is fine for small models — just far slower, because the hot loops rely on
optimisation.

You can run it without installing:

```sh
cargo run --release -p einheit -- lp instance.mps
```

:::caution[Building inside this repository]
Contributors must route builds through [pueue](https://github.com/Nukesor/pueue) so parallel
worktrees never compile at once — `pueue add -- just rust-build` rather than a bare `cargo build`.
This does not apply to you if you are simply consuming the solver.
:::

### Optional build features

Every measurement feature is **off** in a default release build and compiles out entirely — there is
no runtime cost for instrumentation you did not ask for. Turn one on only when you are profiling:

```sh
cargo build --release -p einheit --features stats
```

See [Cargo features](/einheit/config/features/) for the full list.

## The Python bindings

Pre-built wheels attach to every [GitHub Release](https://github.com/Dniskk/einheit/releases) — no
Rust toolchain required, the compiled solver is bundled in the wheel.

```sh
# Replace <tag> with a release tag, e.g. v0.1.0.
pip install einheit \
  --find-links https://github.com/Dniskk/einheit/releases/expanded_assets/<tag>
```

The PuLP and Pyomo backends ship inside the wheel but need their own libraries:

```sh
pip install "einheit[pulp]"
pip install "einheit[pyomo]"
pip install "einheit[pulp,pyomo]"
```

Full detail, including building from source with maturin, is on
[Install the Python bindings](/einheit/python/install/).

## The Rust library

Add the umbrella crate by path (it vendors the LP and MIP engines):

```toml
[dependencies]
einheit = { path = "../einheit/crates/einheit" }
```

Or depend on the engine crate directly if you do not want the CLI:

```toml
[dependencies]
einheit-lp = { path = "../einheit/crates/einheit-lp" }
```

See [Embedding einheit-lp](/einheit/library/embedding/).

## Verify the install

```console
$ einheit --version
einheit 0.0.0

$ einheit lp crates/einheit-lp/tests/fixtures/afiro.mps
Running einheit-lp 0.0.0
Model status: Optimal
Objective value: -464.753142857143
Simplex iterations: 13
```

`afiro`'s published Netlib optimum is `-464.7531428571`, so a matching objective is a good smoke
test that the build is sound.
