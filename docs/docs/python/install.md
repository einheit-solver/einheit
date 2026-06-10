# Install the Python bindings

## Pre-built wheels (recommended)

Pre-built wheels for Linux x86\_64, macOS arm64, and Windows x86\_64 attach to every
[GitHub Release](https://github.com/Dniskk/einheit/releases).  No Rust toolchain
required — the compiled solver core is bundled inside the wheel.

```sh
# Replace <tag> with the release tag, e.g. v0.1.0.
pip install einheit \
  --find-links https://github.com/Dniskk/einheit/releases/expanded_assets/<tag>
```

### Optional extras

The PuLP and Pyomo backends are included in the wheel but require their respective
libraries.  Install them via the package extras:

```sh
pip install "einheit[pulp]"   # installs PuLP alongside einheit
pip install "einheit[pyomo]"  # installs Pyomo alongside einheit
pip install "einheit[pulp,pyomo]"  # both
```

## Build from source

Building from source requires a Rust toolchain (edition 2024, Rust 1.96+) and
[maturin](https://www.maturin.rs).

```sh
git clone https://github.com/Dniskk/einheit
cd einheit/crates/einheit-py
uv run maturin develop   # compile + editable-install into the uv env
uv run pytest            # run the test suite
```

From the repo root:

```sh
just python-build   # editable install into the uv dev env
just python-test    # build + run pytest
just python-wheel   # release wheel into crates/einheit-py/target/wheels/
```

## Verify the install

```python
import einheit
print(einheit.__version__)
```
