#!/usr/bin/env bash
# Puts this tree's native module into crates/einheit-py's environment, for the recipes and scripts
# that then run `uv run --no-sync` there. `--no-sync` is the point: a plain `uv run` syncs the
# project first, and syncing a maturin project is a release build of the whole extension, which
# is how one CI job used to build the module twice.
#
#   (default)  a release build, as maturin's PEP 517 backend makes it: for suites that solve a lot
#   --debug    a debug build with `maturin develop`: a faster compile, for runs that solve little
#
# EINHEIT_PY_WHEEL, when set, names a wheel already built from this tree (a CI job can build it
# once per run), and that wheel is installed instead of building anything.
#
# Needs uv, and cargo unless EINHEIT_PY_WHEEL is set.
set -euo pipefail

mode=release
case "${1:-}" in
    "") ;;
    --debug) mode=debug ;;
    *)
        echo "usage: $0 [--debug]" >&2
        exit 2
        ;;
esac

cd "$(dirname "$0")/../crates/einheit-py"

# `maturin develop` installs the dev group with `uv pip install --group`, which uv takes from 0.6.7
# on. The project's `required-version` says so too, but a uv older than that setting only warns
# about it, and maturin then fails without saying why. Check the uv this shell resolves.
required_uv=0.6.7
found_uv=$(uv --version | awk '{print $2}')
if [ "$(printf '%s\n%s\n' "$required_uv" "$found_uv" | sort -V | head -n 1)" != "$required_uv" ]; then
    echo "error: uv $found_uv is first on PATH ($(command -v uv)); building einheit-py needs uv $required_uv or newer." >&2
    echo "       Upgrade it, or put a newer uv first on PATH (\`which -a uv\` lists them)." >&2
    exit 1
fi

# The dependencies and the dev tools, not the project: installing the project is the build.
uv sync --quiet --inexact --no-install-project

if [ -n "${EINHEIT_PY_WHEEL:-}" ]; then
    uv pip install --quiet --no-deps --reinstall "$EINHEIT_PY_WHEEL"
elif [ "$mode" = debug ]; then
    uv run --no-sync maturin develop --quiet
else
    # Rebuilt every time: `uv sync` alone keeps a wheel built from older Rust.
    uv sync --quiet --inexact --reinstall-package einheit
fi
