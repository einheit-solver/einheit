---
title: Install the Python bindings
description: Wheels from GitHub Releases, the modelling-library extras, and building from source with maturin.
sidebar:
  order: 2
---

## Pre-built wheels

Wheels for Linux x86-64, macOS arm64, and Windows x86-64 attach to every
[GitHub Release](https://github.com/einheit-solver/einheit/releases). No Rust toolchain required — the
compiled solver core is bundled inside the wheel.

```sh
# Replace <tag> with the release tag, e.g. v0.1.0.
pip install einheit \
  --find-links https://github.com/einheit-solver/einheit/releases/expanded_assets/<tag>
```

### Modelling-library extras

The PuLP and Pyomo backends ship *inside* the wheel, but need their respective libraries at runtime.
Install them via extras:

```sh
pip install "einheit[pulp]"
pip install "einheit[pyomo]"
pip install "einheit[pulp,pyomo]"
```

## Build from source

Needs a Rust toolchain (edition 2024) and [maturin](https://www.maturin.rs).

```sh
git clone https://github.com/einheit-solver/einheit
cd einheit/crates/einheit-py
uv run maturin develop   # compile + editable-install into the uv env
uv run pytest            # run the binding test suite
```

From the repository root, the `just` recipes wrap the same steps:

```sh
just python-build   # editable install into the uv dev env
just python-test    # build + run pytest
just python-wheel   # release wheel into crates/einheit-py/target/wheels/
```

:::note[The `extension-module` feature]
The wheel build turns on PyO3's `extension-module` feature, which leaves the CPython symbols
unresolved for the host interpreter to supply. That is correct for a wheel and **fatal for a bare
`cargo build`** — so the feature is off by default and maturin enables it. This is also why the
workspace build does not use `--all-features`.
:::

## Verify

```python
import einheit
print(einheit.__version__)

lp = einheit.parse_mps(open("afiro.mps").read())
sol = einheit.solve(lp)
assert sol.is_optimal
print(sol.objective)   # -464.753142857143
```
