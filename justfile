# Einheit task runner — the PUBLIC entrypoint. This file mirrors verbatim into the public
# repo (einheit-solver/einheit) and must work standalone against the mirrored tree: crates/,
# docs/, Cargo.toml/.lock, rust-toolchain.toml, rustfmt.toml, deny.toml, .config/nextest.toml,
# scripts/gated-features.sh — nothing else. Install just: https://github.com/casey/just
#
# Run `just` (or `just --list`) to see every recipe.
# `just code-hygiene` reproduces the public CI pipeline locally; each of its jobs
# (rust-formatting, rust-linting, rust-testing, gated-features, rust-dependencies,
# einheit-py-linting, einheit-py-typing) is also its own recipe, named to match the CI job.
# Language-specific recipes are prefixed `rust-*` / `einheit-py-*`.
#
# `spelling` and `workflow-lint` are also here (self-contained, useful) but are NOT part of
# `code-hygiene` or public CI — see their own comments.
#
# Toolchain note: the hygiene recipes assume the CI tools are installed locally (taplo, typos,
# actionlint, cargo-nextest, cargo-deny, cargo-machete, and uv for the Python bindings). No
# `just setup` here — that installs the development repo's own internal hook chain and has
# nothing to offer a public checkout; see CONTRIBUTING.md for what to install by hand.
#
# THE DEV REPO ONLY: `import? 'dev.justfile'` below pulls in the development-only recipes —
# the benchmark harness, and everything touching the parts of the project that are not
# published here. The `?` makes it a silent no-op in this tree — `dev.justfile` is not part of
# what's published, so it is simply absent in a public checkout and every recipe below is all
# there is. One file, no copy, no drift.
import? 'dev.justfile'

# Default recipe: list everything.
default:
    @just --list

# --- Rust: build & run ---------------------------------------------------

# Build the whole workspace.
#
# `--all-features` is intentionally NOT used: einheit-py's `extension-module` feature
# makes PyO3 leave libpython unresolved (correct for maturin wheel builds, which pass
# `-undefined dynamic_lookup`; fatal for a bare `cargo build` on macOS arm64). We enumerate
# the one workspace feature that matters instead.
#
# sccache is used WHEN PRESENT, never required: the dev repo relies on it to share
# dependency-crate object code across the team's parallel worktrees, but a public checkout
# has no such worktree fleet and must not fail this recipe just because sccache isn't
# installed. One recipe, both trees — same command, sccache is free money if you have it.
rust-build:
    #!/usr/bin/env bash
    set -euo pipefail
    if command -v sccache >/dev/null 2>&1; then export RUSTC_WRAPPER=sccache; fi
    cargo build --workspace -F einheit-good-lp/good_lp

# Run the einheit CLI (`einheit [lp|mip] <instance>`). Forwards ARGS.
# e.g. `just rust-run lp crates/einheit-lp/tests/fixtures/afiro.mps --stats`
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
# `-F einheit-good-lp/good_lp` instead of `--all-features` — see rust-build comment.
# sccache used when present, never required — see rust-build comment. `cargo machete` doesn't
# invoke rustc, so it's left unwrapped either way.
rust-linting:
    #!/usr/bin/env bash
    set -euo pipefail
    if command -v sccache >/dev/null 2>&1; then export RUSTC_WRAPPER=sccache; fi
    cargo clippy --all-targets -F einheit-good-lp/good_lp -- -D warnings
    cargo machete
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -F einheit-good-lp/good_lp --workspace

# CI job "rust-gated-features": compile every gated measurement feature on its own, then
# prove the gates gate — each feature's output marker present in an all-features binary and
# ABSENT from a default one, so pure-measurement instrumentation costs zero cycles when off.
# Recompiles the workspace under eleven feature sets, so it is slow; run it when you touch
# gated code.
gated-features:
    scripts/gated-features.sh

# CI job "rust-testing": tests and doctests, default nextest profile (never the dev repo's
# `nightly` profile — that lane depends on a private instance cache that does not mirror).
# `-F einheit-good-lp/good_lp` instead of `--all-features` — see rust-build comment.
# sccache used when present, never required — see rust-build comment.
rust-testing:
    #!/usr/bin/env bash
    set -euo pipefail
    if command -v sccache >/dev/null 2>&1; then export RUSTC_WRAPPER=sccache; fi
    cargo nextest run --workspace -F einheit-good-lp/good_lp
    cargo test --doc --workspace -F einheit-good-lp/good_lp

# CI job "rust-dependencies": advisories, licenses, and bans.
rust-dependencies:
    cargo deny check

# Spell-check the crate sources, docs, and this justfile. Self-contained (typos needs nothing
# outside the checked-out tree), but not part of public CI or `code-hygiene` — the dev repo's
# spelling job also covers the wiki, so it stays a dev-side gate; this is here purely as a
# convenience for anyone editing the public tree.
spelling:
    typos

# Lint .github/workflows/*.yml (syntax, schema, shellcheck of run: blocks). Self-contained, but
# — like `spelling` — not part of `code-hygiene`: the public tree ships exactly one workflow
# file, so this is a convenience for editing it, not a gated CI job of its own.
workflow-lint:
    actionlint

# CI job "einheit-py-linting": ruff lint + format check on the PyO3 bindings (uv).
einheit-py-linting:
    cd crates/einheit-py && uv run ruff check .
    cd crates/einheit-py && uv run ruff format --check .

# CI job "einheit-py-typing": basedpyright type-check on the PyO3 bindings (uv).
einheit-py-typing:
    cd crates/einheit-py && uv run basedpyright

# Format + autofix the PyO3 bindings package in place. Convenience, not a CI job.
einheit-py-fmt:
    cd crates/einheit-py && uv run ruff check --fix .
    cd crates/einheit-py && uv run ruff format .

# Build the PyO3 bindings into the package's uv env (editable). Needs a Rust toolchain.
python-build:
    cd crates/einheit-py && uv run maturin develop

# Build the bindings, then run their pytest suite. Not a hygiene CI job (it compiles Rust);
# run it locally.
python-test: python-build
    cd crates/einheit-py && uv run pytest

# Build a release wheel (bundled Rust + Python) via maturin. The wheel lands in
# crates/einheit-py/target/wheels/ and can be installed with `pip install --find-links`.
python-wheel:
    cd crates/einheit-py && uv run maturin build --release --features extension-module

# Run the public CI pipeline locally, in CI order.
code-hygiene: rust-formatting rust-linting rust-testing gated-features rust-dependencies einheit-py-linting einheit-py-typing

# --- Docs (outward-facing user docs: Astro Starlight site + rustdoc API) -----
#
# The published site is an **Astro Starlight** site under docs/ (source in
# docs/src/content/docs/), built to docs/dist/. The autogenerated **rustdoc** API reference
# (rooted at einheit — einheit::lp + einheit::mip, dark-themed) is copied into docs/public/api/
# before the build, so Astro emits it verbatim at /api/ and both halves ship under one origin.
# Build output is gitignored (docs/dist/, docs/public/api/, docs/.astro/) — only source is committed.
#
# Tools: Node + pnpm (the Starlight site); a Rust toolchain (the rustdoc half).
# The site needs a server — `just docs-dev` for authoring (hot reload), `just docs-preview`
# to serve exactly what `just docs` produced. Both serve under the /einheit/ base path,
# matching GitHub Pages, so every link is exercised as it ships.
#
# Entrypoints:
#   just docs-install   install the site's npm dependencies (once per clone)
#   just docs-stage-api stage target/doc into docs/public/api (build only if absent)
#   just docs-dev       start the dev server with hot reload   → http://localhost:4321/einheit/
#   just docs           build the full site (rustdoc + Starlight) into docs/dist/
#   just docs-preview   serve the built site                    → http://localhost:4321/einheit/
#   just docs-check     type-check the site (astro check)

# Install the docs site's npm dependencies. Run once per clone (and after a package.json change).
docs-install:
    pnpm install --dir docs

# Build the rustdoc API reference (warning-clean; einheit::lp + einheit::mip + the CLI), wearing
# the docs site's design — see docs/rustdoc/theme.html for what that injects and why. The path is
# absolute because rustdoc resolves it against its own working directory, not the justfile's.
docs-api:
    #!/bin/sh
    set -e
    # Cargo fingerprints the FLAGS, not the files they point at, so editing the theme alone leaves
    # the fingerprint unchanged and `cargo doc` reprints "Finished" while shipping the previous
    # theme — a silent stale build that looks exactly like a theme that did not work. Touching the
    # crate root is the cheap, honest way to make the rebuild real; documenting the whole reference
    # takes about six seconds.
    touch {{justfile_directory()}}/crates/einheit/src/lib.rs
    RUSTDOCFLAGS="-D warnings --default-theme dark \
        --html-in-header {{justfile_directory()}}/docs/rustdoc/theme.html \
        --html-before-content {{justfile_directory()}}/docs/rustdoc/bar.html" \
        cargo doc --no-deps -p einheit

# Stage the two faces the rustdoc theme asks for beside the generated reference.
#
# Copies rather than references: rustdoc pages cannot reach the Astro site's hashed font assets,
# so the theme's @font-face points at a stable path under the staged reference and this puts the
# files there. A checkout that does not carry a given file just gets the fallback stack — which is
# what the `|| true` is for, and it is a real case rather than a swallowed error: the variable face
# is excluded from the published mirror on licence grounds, and the mono comes from the docs site's
# node_modules, which a fresh clone has not installed yet.
docs-api-fonts:
    #!/bin/sh
    set -e
    mkdir -p docs/public/api/fonts
    cp docs/src/fonts/Satoshi-Variable.woff2 \
        docs/public/api/fonts/satoshi-variable.woff2 2>/dev/null || true
    files=docs/node_modules/@fontsource/ibm-plex-mono/files
    cp "$files/ibm-plex-mono-latin-400-normal.woff2" \
        docs/public/api/fonts/ibm-plex-mono-400.woff2 2>/dev/null || true
    cp "$files/ibm-plex-mono-latin-500-normal.woff2" \
        docs/public/api/fonts/ibm-plex-mono-500.woff2 2>/dev/null || true

# Build the full published site (Starlight guides + rustdoc API) into docs/dist/.
# The rustdoc is staged into docs/public/api/ FIRST so Astro copies it into the output verbatim.
docs: docs-api
    rm -rf docs/public/api
    mkdir -p docs/public
    cp -R target/doc docs/public/api
    just docs-api-fonts
    pnpm --dir docs run build

# Stage the rustdoc into docs/public/api, building it first only when absent. `just docs-dev`
# depends on this, so the dev server always serves /api/ — on a fresh clone the first start
# pays one cargo doc; later starts are a copy. The staged copy can go stale as code changes:
# refresh it with `just docs` (which rebuilds rustdoc from scratch).
docs-stage-api:
    #!/bin/sh
    set -e
    if [ ! -f target/doc/einheit/index.html ]; then
        just docs-api
    fi
    rm -rf docs/public/api
    mkdir -p docs/public
    cp -R target/doc docs/public/api
    just docs-api-fonts

# Start the docs dev server with hot reload (http://localhost:4321/einheit/).
# Authoring loop: edit a page under docs/src/content/docs/ and the browser updates.
# The rustdoc API reference is staged into docs/public/api/ first (built only if absent), so
# /api/ resolves. After editing Rust doc comments, run `just docs` once to refresh it.
docs-dev: docs-stage-api
    pnpm --dir docs run dev

# Serve the BUILT site (http://localhost:4321/einheit/) — what `just docs` produced, rustdoc
# included. Use this to check the real output; use docs-dev to author.
docs-preview:
    pnpm --dir docs run preview

# Type-check the docs site (astro check): frontmatter schema, component props, broken slugs.
docs-check:
    pnpm --dir docs run check

# --- Build hygiene -------------------------------------------------------

# Force a rebuild of our own crates (both debug + release profiles), leaving dependencies alone.
#
# WHY: this is a targeted rebuild-forcer, not a contamination fix. Dependencies are expensive to
# rebuild and rarely the problem, so `cargo clean` on the whole target dir is the wrong hammer;
# this cleans only einheit-lp (the solver), einheit-mip, and einheit (the CLI binary).
#
# WHEN: a solve/test behaves as though an old binary is running and you want to rule the build
# out before diagnosing further.
clean-lp:
    cargo clean -p einheit-lp
    cargo clean -p einheit-lp --release
    cargo clean -p einheit-mip
    cargo clean -p einheit-mip --release
    cargo clean -p einheit
    cargo clean -p einheit --release
