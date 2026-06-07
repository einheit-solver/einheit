# Einheit task runner — one entrypoint for common workflows.
# Install just: https://github.com/casey/just  (e.g. `brew install just`)
#
# Run `just` (or `just --list`) to see every recipe.
# `just code-hygiene` reproduces the CI "Code hygiene" pipeline locally; each of
# its jobs (formatting, linting, testing, spelling, dependencies) is also its own
# recipe, named to match the corresponding CI job.
#
# Toolchain note: the hygiene recipes assume the dev tools CI uses are installed
# locally (taplo, typos, cargo-nextest, cargo-deny, cargo-machete).
# Run `just setup` once to install the git hooks and check for them.

# Default recipe: list everything.
default:
    @just --list

# --- Build & run ---------------------------------------------------------

# Build the whole workspace.
build:
    cargo build --workspace --all-features

# Run the einheit binary (none yet — added with the CLI). Forwards ARGS.
run *ARGS:
    cargo run -p einheit -- {{ARGS}}

# Format all code in place (Rust + TOML). Convenience, not a CI job.
fmt:
    cargo fmt --all
    taplo fmt

# --- Code hygiene (one recipe per CI job) --------------------------------

# CI job "formatting": check formatting without writing.
formatting:
    cargo fmt --all --check
    taplo fmt --check

# CI job "linting": clippy (deny warnings) + unused-dep + rustdoc.
linting:
    cargo clippy --all-targets --all-features -- -D warnings
    cargo machete
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --workspace

# CI job "testing": tests and doctests.
testing:
    cargo nextest run --workspace --all-features
    cargo test --doc --workspace --all-features

# CI job "spelling": spell-check code, docs, and the wiki.
spelling:
    typos

# CI job "dependencies": advisories, licenses, and bans.
dependencies:
    cargo deny check

# Run the whole Code hygiene pipeline locally, in CI order.
code-hygiene: formatting linting testing spelling dependencies

# --- Benchmarks ----------------------------------------------------------
# Wired up by #3 (feat(bench)). Until then these are placeholders.

# Quick benchmark suite (small instances, fast feedback).
bench-quick:
    @echo "bench-quick: benchmark harness lands with #3 (feat(bench))."

# Full benchmark suite (the regression-gate run).
bench-full:
    @echo "bench-full: benchmark harness lands with #3 (feat(bench))."

# --- Setup ---------------------------------------------------------------

# Install the prek git hooks and report any missing dev tools.
setup:
    @command -v prek >/dev/null 2>&1 && prek install || echo "prek not found — install it: https://github.com/j178/prek"
    @echo "Checking dev tools used by recipes…"
    @for t in taplo typos cargo-nextest cargo-deny cargo-machete; do \
        command -v $t >/dev/null 2>&1 && echo "  ok   $t" || echo "  MISS $t"; \
    done
