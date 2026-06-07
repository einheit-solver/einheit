# Einheit task runner — one entrypoint for common workflows.
# Install just: https://github.com/casey/just  (e.g. `brew install just`)
#
# Run `just` (or `just --list`) to see every recipe.
# `just code-hygiene` reproduces the CI "Code hygiene" pipeline locally; each of its
# jobs (rust-formatting, rust-linting, rust-testing, spelling, rust-dependencies,
# python-linting, python-typing) is also its own recipe, named to match the CI job.
# Language-specific recipes are prefixed `rust-*` / `python-*`; `spelling` spans both.
#
# Toolchain note: the hygiene recipes assume the dev tools CI uses are installed
# locally (taplo, typos, cargo-nextest, cargo-deny, cargo-machete, and uv for the
# Python harness). Run `just setup` once to install the git hooks and check for them.

# Default recipe: list everything.
default:
    @just --list

# --- Rust: build & run ---------------------------------------------------

# Build the whole workspace.
rust-build:
    cargo build --workspace --all-features

# Run the einheit binary (none yet — added with the CLI). Forwards ARGS.
rust-run *ARGS:
    cargo run -p einheit -- {{ARGS}}

# Format all Rust + TOML in place. Convenience, not a CI job.
rust-fmt:
    cargo fmt --all
    taplo fmt

# --- Code hygiene (one recipe per CI job) --------------------------------

# CI job "rust-formatting": check formatting without writing.
rust-formatting:
    cargo fmt --all --check
    taplo fmt --check

# CI job "rust-linting": clippy (deny warnings) + unused-dep + rustdoc.
rust-linting:
    cargo clippy --all-targets --all-features -- -D warnings
    cargo machete
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --workspace

# CI job "rust-testing": tests and doctests.
rust-testing:
    cargo nextest run --workspace --all-features
    cargo test --doc --workspace --all-features

# CI job "rust-dependencies": advisories, licenses, and bans.
rust-dependencies:
    cargo deny check

# CI job "spelling": spell-check code, docs, and the wiki (spans all languages).
spelling:
    typos

# CI job "python-linting": ruff lint + format check on the benchmark harness (uv).
python-linting:
    cd benchmarks && uv run ruff check .
    cd benchmarks && uv run ruff format --check .

# CI job "python-typing": basedpyright type-check on the benchmark harness (uv).
python-typing:
    cd benchmarks && uv run basedpyright

# Format + autofix the Python harness in place. Convenience, not a CI job.
python-fmt:
    cd benchmarks && uv run ruff check --fix .
    cd benchmarks && uv run ruff format .

# Run the whole Code hygiene pipeline locally, in CI order.
code-hygiene: rust-formatting rust-linting rust-testing spelling rust-dependencies python-linting python-typing

# --- Benchmarks (run on this machine, not in CI) -------------------------

# Install + pin the reference solvers (macOS) and fetch the quick instances.
bench-setup:
    ./benchmarks/setup-macos.sh
    uv run --project benchmarks bench --root benchmarks setup-instances --suite quick

# Quick benchmark suite: HiGHS vs SCIP on small instances (seconds).
bench-quick:
    uv run --project benchmarks bench --root benchmarks run --suite quick

# Full benchmark suite.
bench-full:
    uv run --project benchmarks bench --root benchmarks setup-instances --suite full
    uv run --project benchmarks bench --root benchmarks run --suite full

# Re-print a saved results file, e.g. `just bench-report benchmarks/results/quick-….jsonl`.
bench-report FILE:
    uv run --project benchmarks bench report {{FILE}}

# --- Setup ---------------------------------------------------------------

# Install the prek git hooks and report any missing dev tools.
setup:
    @command -v prek >/dev/null 2>&1 && prek install || echo "prek not found — install it: https://github.com/j178/prek"
    @echo "Checking dev tools used by recipes…"
    @for t in taplo typos cargo-nextest cargo-deny cargo-machete uv; do \
        command -v $t >/dev/null 2>&1 && echo "  ok   $t" || echo "  MISS $t"; \
    done
