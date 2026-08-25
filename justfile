# Einheit task runner — one entrypoint for common workflows.
# Install just: https://github.com/casey/just  (e.g. `brew install just`)
#
# Run `just` (or `just --list`) to see every recipe.
# `just code-hygiene` reproduces the CI "Code hygiene" pipeline locally; each of its
# jobs (rust-formatting, rust-linting, rust-testing, spelling, rust-dependencies,
# labs-linting, labs-typing) is also its own recipe, named to match the CI job.
# Language-specific recipes are prefixed `rust-*` / `labs-*` / `einheit-py-*`; `spelling` spans all.
#
# Toolchain note: the hygiene recipes assume the dev tools CI uses are installed
# locally (taplo, typos, actionlint, cargo-nextest, cargo-deny, cargo-machete, and uv
# for labs/). Run `just setup` once to install the git hooks and check for them.
# `sccache` (prebuilt binary, e.g. `brew install sccache`) is also required — rust-build/
# rust-linting/rust-testing wrap their workspace compiles in it (#953) to share dependency-crate
# object code across the team's parallel `.claude/worktrees/*`; not required for CI (untouched)
# or for the `-p einheit --release` bench-* recipes (nothing there to cache).

# Default recipe: list everything.
default:
    @just --list

# --- Rust: build & run ---------------------------------------------------

# Build the whole workspace. Run through pueue (`pueue add -- just rust-build`) so two
# worktrees never compile at once (8 GB box memory safety) — see CLAUDE.md / the /pueue skill.
#
# `--all-features` is intentionally NOT used: einheit-py's `extension-module` feature
# makes PyO3 leave libpython unresolved (correct for maturin wheel builds, which pass
# `-undefined dynamic_lookup`; fatal for a bare `cargo build` on macOS arm64 — #403).
# We enumerate the one workspace feature that matters instead.
#
# RUSTC_WRAPPER=sccache (#953) is scoped to THIS recipe and rust-linting/rust-testing below —
# never to the `-p einheit --release` bench-* recipes further down. The solver crates have zero
# external deps (nothing to cache), so wrapping its ABBA build would only add overhead and risk
# benchmark-provenance noise. The workspace build's ~20 dependency crates (pyo3, good_lp, microlp,
# …) are what a fresh worktree actually pays to recompile, and what sccache caches across them —
# measured ~9-12% faster cold on a shared-cache worktree (see wiki/log/).
rust-build:
    RUSTC_WRAPPER=sccache cargo build --workspace -F einheit-good-lp/good_lp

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
# Run through pueue (8 GB box) so the three compiles don't overlap another worktree's
# build — see CLAUDE.md / the /pueue skill.
# `-F einheit-good-lp/good_lp` instead of `--all-features` — see rust-build comment.
# RUSTC_WRAPPER=sccache scoping — see rust-build comment above (#953). `cargo machete` doesn't
# invoke rustc, so it's left unwrapped.
rust-linting:
    RUSTC_WRAPPER=sccache cargo clippy --all-targets -F einheit-good-lp/good_lp -- -D warnings && cargo machete && RUSTC_WRAPPER=sccache RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -F einheit-good-lp/good_lp --workspace

# CI job "rust-gated-features" (#1516): compile every gated measurement feature on its own, then
# prove the gates gate — each feature's output marker present in an all-features binary and ABSENT
# from a default one. `stats` is the feature every new counter is supposed to live behind and it
# silently stopped compiling, because nothing ever built it.
#
# NOT in prek (minutes, not seconds — `ci-workflows` §"Mirror the fast ones"), so run it here when
# you touch gated code, through pueue: `pueue add -- just gated-features`. It recompiles the
# workspace under eleven feature sets and would contaminate a teammate's timing run if run bare.
# Deliberately unwrapped by sccache and DEBUG-only on its two link steps: it must never write
# `target/release/`, the slot teammates copy timing binaries out of.
gated-features:
    scripts/gated-features.sh

# CI job "rust-testing": tests and doctests. Run through pueue for serialization.
# `-F einheit-good-lp/good_lp` instead of `--all-features` — see rust-build comment.
# RUSTC_WRAPPER=sccache scoping — see rust-build comment above (#953).
rust-testing:
    RUSTC_WRAPPER=sccache cargo nextest run --workspace -F einheit-good-lp/good_lp && RUSTC_WRAPPER=sccache cargo test --doc --workspace -F einheit-good-lp/good_lp

# The #563 refactor behavior-identity gate (`refactor_behavior_identity.rs`). Runs the FULL
# fingerprint check — CI tier + the slow hard tier (degen3/25fv47/80bau3b/greenbea) + the
# cache-only broad-9 mediums — via `--run-ignored all`. The mediums resolve from the MAIN checkout's
# cache even when you run from a worktree, and a cache the gate cannot find is a FAILURE, not a skip
# (`EINHEIT_GATE_ALLOW_MISSING_INSTANCES=1` waives that explicitly, at the cost of coverage).
# This is math's green light per refactor chunk: a GREEN run proves the module split changed no
# solver behavior (bit-identical objective/iters/refactorize-cadence/fill/final-vertex). The hard
# tier is where the gate's teeth are — the small CI fixtures are too well-conditioned to move under
# a subtle path change, so always run THIS (not just the fast `cargo nextest`) before merging a chunk.
refactor-gate:
    cargo nextest run -p einheit-lp --run-ignored all -E 'test(behavior_identical) | test(goldens_match_published)'

# The SAME gate plus the CI gates — what you run to SIGN a branch, not merely to check it.
#
# Coverage needs no flag here: a missing instance FAILS by default (see `check` in
# refactor_behavior_identity.rs), and the gate finds the main checkout's cache from inside any
# worktree on its own. What this recipe adds is the other half of a signature — behavior-identity
# says nothing about the CI gates, and cert 279 green-lit a branch that was failing `rust-linting`
# under `-D warnings` and would have reddened main. A green HERE attests behavior-identical AND
# CI-clean.
#
# Still your job, because no recipe can check it: compare the log's `N tests run` against what you
# expected. nextest does exit 4 on a zero-match filter, but that is easy to lose in a pipeline that
# only reads the tail — cert 272 went green on an `-E test(refactor_behavior)` that matched nothing
# (the real names end `_behavior_identical`).
#
# Heavy: run THROUGH pueue. Note pueue re-shells its joined argv, so a `-E 'test(a) | test(b)'`
# filter loses its quotes and dies on the parens — put the invocation in a script file.
refactor-gate-cert: rust-formatting rust-linting refactor-gate

# The non-vacuity Miri gate (`scripts/miri-gate.sh`). Wraps `cargo +nightly miri test` and FAILS
# loudly unless the run actually EXECUTED tests clean under the interpreter: exit 0 + no compile/arg
# error + >= --min-tests libtest passes + zero failures + no `Undefined Behavior`. This is the UB
# arm of the #1023 unchecked-index conversion gate — it closes the "green-by-not-running" hole that
# let two vacuous Miri runs (a bash -c quote-eat no-op; a missing `--` arg error) pass as Success.
# ALWAYS pass an explicit `--min-tests N` matching the tests the invocation should run, so a
# mis-invoked Miri fails the floor instead of passing empty. Heavy — run THROUGH pueue.
# Usage: just miri-gate --min-tests N -- <cargo miri test args (with the inner `--` before filters)>
miri-gate *ARGS:
    scripts/miri-gate.sh {{ARGS}}

# CI job "rust-dependencies": advisories, licenses, and bans.
rust-dependencies:
    cargo deny check

# CI job "spelling": spell-check code, docs, and the wiki (spans all languages).
spelling:
    typos

# CI job "workflow-lint": lint .github/workflows/*.yml (syntax, schema, shellcheck of run: blocks).
# Mirrored by the prek `actionlint` hook — the primary guard against an unparsable workflow (#787).
workflow-lint:
    actionlint

# CI job "labs-linting": ruff lint + format check on labs/ — the benchmark harness, the
# per-experiment probes, forge and adaptive are ONE uv project, so this is one run.
labs-linting:
    cd labs && uv run ruff check .
    cd labs && uv run ruff format --check .

# CI job "labs-typing": basedpyright over labs/ — `standard` for the harness, STRICT for
# src/forge + src/adaptive (labs/pyproject.toml pins both).
#
# The extras are NOT optional here: several harness runners import highspy / ortools at module
# scope, and without them installed basedpyright reports reportMissingImports and the job fails on
# code that is fine. A local venv synced with `--all-extras` hides that — hence the explicit flags,
# so the local run and CI check the same thing.
labs-typing:
    cd labs && uv run --extra cross-solver --extra roundtrip basedpyright

# CI job "labs-testing": the whole labs pytest suite, minus the solver-marked tests (those need a
# built einheit and run in CI's forge-roundtrip). The four solver-lib test files run in their own
# processes — highspy and OR-Tools segfault when co-loaded into one interpreter (#972).
labs-testing:
    #!/usr/bin/env bash
    set -euo pipefail
    cd labs
    isolated=(tests/benchmark/test_mip_gate.py tests/benchmark/test_mip_verify.py \
              tests/benchmark/test_node_lp.py tests/benchmark/test_milp_suite.py)
    for f in "${isolated[@]}"; do uv run --extra cross-solver pytest "$f" -ra -m "not solver"; done
    ignore=(); for f in "${isolated[@]}"; do ignore+=("--ignore=$f"); done
    uv run --extra cross-solver pytest tests/ "${ignore[@]}" -ra -m "not solver"

# Format + autofix labs/ in place. Convenience, not a CI job.
labs-fmt:
    cd labs && uv run ruff check --fix .
    cd labs && uv run ruff format .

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

# Build the bindings, then run their pytest suite. Not a hygiene CI job (it compiles
# Rust); run it locally or in a dedicated bindings-test workflow.
python-test: python-build
    cd crates/einheit-py && uv run pytest

# Build a release wheel (bundled Rust + Python) via maturin. The wheel lands in
# crates/einheit-py/target/wheels/ and can be installed with `pip install --find-links`.
# Mirrors the publish-wheels CI job; needs a Rust toolchain.
python-wheel:
    cd crates/einheit-py && uv run maturin build --release --features extension-module

# Run the whole Code hygiene pipeline locally, in CI order.
code-hygiene: rust-formatting rust-linting rust-testing spelling workflow-lint rust-dependencies labs-linting labs-typing einheit-py-linting einheit-py-typing

# --- Docs (outward-facing user docs: Astro Starlight site + rustdoc API) -----
#
# The published site is an **Astro Starlight** site under docs/ (source in
# docs/src/content/docs/), built to docs/dist/. The autogenerated **rustdoc** API reference
# (rooted at einheit — einheit::lp + einheit::mip, dark-themed) is copied into docs/public/api/
# before the build, so Astro emits it verbatim at /api/ and both halves ship under one origin.
# Build output is gitignored (docs/dist/, docs/public/api/, docs/.astro/) — only source is committed.
# (The internal Obsidian wiki/ is a separate, internal knowledge base — not this.)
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

# Build the rustdoc API reference (warning-clean; einheit::lp + einheit::mip + the CLI), themed
# dark-first to match the Starlight site's dark default.
docs-api:
    RUSTDOCFLAGS="-D warnings --default-theme dark" \
        cargo doc --no-deps -p einheit

# Build the full published site (Starlight guides + rustdoc API) into docs/dist/.
# The rustdoc is staged into docs/public/api/ FIRST so Astro copies it into the output verbatim.
docs: docs-api
    rm -rf docs/public/api
    mkdir -p docs/public
    cp -R target/doc docs/public/api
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

# --- Web (marketing landing page + design playground) --------------------
#
# A pnpm workspace under web/ (its own lockfile, biome + turbo — separate from
# docs/ and from the Rust workspace):
#   web/packages/landing      the public landing page (Vite + React + TanStack Router + Tailwind)
#   web/packages/playground   the design playground it is iterated in
#
# The playground is where visual direction is decided: `/` lists dated
# explorations, `/gallery` renders the REAL landing primitives from
# web/packages/landing/src/components/ui so the component library is never a
# copy that drifts. Both packages read ONE token block —
# web/packages/landing/src/index.css — so a palette change lands everywhere at
# once. (The internal Obsidian wiki/ and the Starlight docs/ are separate.)
#
# Both need a long-running server: per CLAUDE.md an agent NEVER starts one —
# run these yourself.
#
# Entrypoints:
#   just web-install      install the workspace's npm dependencies (once per clone)
#   just web-dev          run landing + playground together    → :5173 and :5175
#   just web-landing      landing only                          → http://localhost:5173
#   just web-playground   playground only                       → http://localhost:5175
#   just web-build        production build of both
#   just web-check        biome lint/format check + tsc typecheck

# Install the web workspace's npm dependencies. Run once per clone (and after a package.json change).
web-install:
    pnpm --dir web install

# Run BOTH dev servers (landing :5173, playground :5175) via turbo.
web-dev:
    pnpm --dir web dev

# Start only the landing page (http://localhost:5173).
web-landing:
    pnpm --dir web --filter @einheit/landing dev

# Start only the design playground (http://localhost:5175).
web-playground:
    pnpm --dir web --filter @einheit/playground dev

# Production build of both packages into their dist/ (gitignored).
web-build:
    pnpm --dir web build

# Lint + format check (biome) and type-check (tsc -b) the web workspace.
# The playground is excluded from linting on purpose — explorations are scratch.
web-check:
    pnpm --dir web lint
    pnpm --dir web typecheck

# --- Benchmarks (run on this machine, not in CI) -------------------------

# Dispatches to the per-OS installer — Homebrew on macOS, pacman on Arch-family Linux — both of
# which end by writing labs/solvers.lock through the shared write-solvers-lock.sh. On any
# other platform, install HiGHS and SCIP yourself and run `labs/write-solvers-lock.sh
# manual`; the instance fetch is platform-agnostic either way.
# Install + pin the reference solvers and fetch the quick + medium instances.
bench-setup:
    #!/usr/bin/env bash
    set -euo pipefail
    case "$(uname -s)" in
        Darwin) ./labs/setup-macos.sh ;;
        Linux)  ./labs/setup-arch.sh ;;
        *)      echo "unsupported platform $(uname -s) — install HiGHS + SCIP by hand, then" \
                     "run labs/write-solvers-lock.sh manual" >&2; exit 1 ;;
    esac
    uv run --project labs bench --root labs setup-instances --suite quick
    uv run --project labs bench --root labs setup-instances --suite medium

# Quick benchmark suite: HiGHS vs SCIP on small instances (seconds).
bench-quick:
    uv run --project labs bench --root labs run --suite quick

# Quick suite including lp einheit: build it release, then run HiGHS vs SCIP vs `einheit lp`.
bench-lp-quick:
    cargo build --release -p einheit
    EINHEIT_BIN="{{justfile_directory()}}/target/release/einheit" \
        uv run --project labs bench --root labs run --suite quick

# Medium tier: mid-size Netlib LPs (1-15 s each, ~2-5 min total) — selected by
# size/difficulty only, never by where einheit-lp wins (benchmark-integrity rule).
# 30s/solver time-limit, 3 repeats. Run bench-setup first to fetch instances.
bench-lp-medium:
    cargo build --release -p einheit
    EINHEIT_BIN="{{justfile_directory()}}/target/release/einheit" \
        uv run --project labs bench --root labs run \
        --suite medium --repeats 3 --time-limit 30

# Hard tier: large Netlib LPs (solve time >> startup) — HiGHS vs SCIP vs `einheit lp`.
# The real goal-verdict measurement: einheit-lp's dense-B⁻¹ v1 takes seconds to minutes
# here and may time out (expected, recorded honestly). 120s/solver limit, 3 repeats.
bench-lp-hard:
    cargo build --release -p einheit
    EINHEIT_BIN="{{justfile_directory()}}/target/release/einheit" \
        uv run --project labs bench --root labs run \
        --suite hard --repeats 3 --time-limit 120

# ABBA-interleaved (A/B/B/A) primal / dual / dual+DSE / carry / HiGHS over the FULL broad-9, printing
# the within-run B/A SGM verdict. EVERY tier runs the full broad-9; the tier only sets the ABBA cycle
# count (#727): `decisive` (default) runs more cycles for a tighter SGM in the ≤5-10 min window;
# `full`/`milestone` reproduce the historical 3-cycle run. It refuses to start if the box is busy
# (a competing pueue task biases the walls — #695); pass --allow-busy-box to the script to override.
# Examples:
#   just bench-decisive                  # the fast lever gate (default tier=decisive, ~2.7 min)
#   just bench-decisive full             # the legacy 3-cycle broad-9 run
#   just bench-decisive decisive 12      # decisive tier, 12 cycles (override the tier budget)
# A false-Infeasible is a FAIL (never a win). Builds release first; run under pueue to serialize
# against other heavy work. The cache is main-checkout-only, so its absolute path resolves from the
# shared git dir.
# Decisive-tier lever ABBA (#727) — THE routine "is this lever a win?" gate, ≤5-10 min.
bench-decisive TIER="decisive" REPEATS="":
    cargo build --release -p einheit
    uv run --project labs python \
        labs/src/benchmark/broad_dual_dse_sgm.py \
        --bin {{justfile_directory()}}/target/release/einheit \
        --highs "$(command -v highs)" \
        --instances-dir "$(dirname "$(git rev-parse --git-common-dir)")/labs/cache/instances" \
        --tier {{TIER}} \
        {{ if REPEATS != "" { "--repeats " + REPEATS } else { "" } }}

# Back-compat alias (#197/#727): full broad-9 ABBA = `bench-decisive full {{REPEATS}}`.
bench-broad-dual-dse REPEATS="3": (bench-decisive "full" REPEATS)

# Full benchmark suite.
bench-full:
    uv run --project labs bench --root labs setup-instances --suite full
    uv run --project labs bench --root labs run --suite full

# Re-print a saved results file, e.g. `just bench-report labs/results/quick-….jsonl`.
bench-report FILE:
    uv run --project labs bench report {{FILE}}


# --- Cross-section duration-tier suites (one-axis redesign) --------------
# One axis = duration: the racing ladder Dash ⊂ Stride ⊂ Sprint ⊂ Cruise ⊂ Tempo ⊂ Marathon. Every
# tier runs the same four coverage legs (sparse / dense / node / degenerate); the committed membership
# lives in labs/data/suites.toml. Sprint is THE per-lever gate (within-run B/A wall SGM vs the
# carry); Marathon is the field standing. The decision tree is in wiki/benchmarking/suites.md.
# These build release first and resolve the (main-checkout-only) cache off the shared git dir, so they
# work from a worktree. Run under pueue (single slot) so the timing box is clean.

# Cross-section lever ABBA over a duration tier (stride|sprint|cruise|tempo). A=carry, B=carry +
# LEVER_ARGS (same binary + flags; for a separate lever BUILD call suite_abba.py with --lever-bin).
# LEVER_ARGS is forwarded verbatim after a `--` sentinel, so --flag values pass through cleanly.
#   just bench-suite sprint                                      # carry-vs-carry self-ABBA (sizes the tier)
#   just bench-suite sprint "--u-back-colscatter" colscat        # a flag-lever vs the carry on Sprint
#   just bench-suite sprint "--phase1-strategy adaptive" p1adap  # a flag+value lever
bench-suite TIER="sprint" LEVER_ARGS="" LABEL="lever":
    cargo build --release -p einheit
    uv run --project labs python labs/src/benchmark/suite_abba.py \
        --carry-bin {{justfile_directory()}}/target/release/einheit \
        --lever-bin {{justfile_directory()}}/target/release/einheit \
        --cache-dir "$(dirname "$(git rev-parse --git-common-dir)")/labs/cache" \
        --tier {{TIER}} --label {{LABEL}} \
        {{ if LEVER_ARGS != "" { "-- " + LEVER_ARGS } else { "" } }}

# Thin per-tier aliases (each forwards LEVER_ARGS / LABEL to bench-suite).
bench-stride LEVER_ARGS="" LABEL="lever": (bench-suite "stride" LEVER_ARGS LABEL)
bench-sprint LEVER_ARGS="" LABEL="lever": (bench-suite "sprint" LEVER_ARGS LABEL)
bench-cruise LEVER_ARGS="" LABEL="lever": (bench-suite "cruise" LEVER_ARGS LABEL)
bench-tempo  LEVER_ARGS="" LABEL="lever": (bench-suite "tempo"  LEVER_ARGS LABEL)

# Marathon standing — the cross-section field comparison (hours; goal-check windows only).
#
# Presolve defaults to ON: that is the end-to-end pipeline view every booked perf-log row uses, and
# the only mode with no field asymmetry (CBC is irreducibly presolve-ON, #719/#659). Pass "off" for
# the cold-engine view — a different question, and not comparable to the booked rows.
bench-marathon REPEATS="3" PRESOLVE="on":
    cargo build --release -p einheit
    uv run --project labs python labs/src/benchmark/suite_standing.py \
        --bin {{justfile_directory()}}/target/release/einheit \
        --highs "$(command -v highs)" \
        --cache-dir "$(dirname "$(git rev-parse --git-common-dir)")/labs/cache" \
        --presolve-mode {{PRESOLVE}} \
        --repeats {{REPEATS}}

# Fetch one CIRCUIT suite (the eval-only family, ADR 0051) into its own cache directory.
# The Circuit NEVER gates: it books to wiki/research/performance/lp/validation-log.md, never to a
# standing ledger. See wiki/benchmarking/lp/validation-suites.md.
bench-circuit-fetch SUITE="netlib":
    uv run --project labs bench --root {{justfile_directory()}}/labs setup-instances --eval-suite {{SUITE}}

# Cross-solver standing on one CIRCUIT suite — einheit vs the field on a set the field publishes on.
# Evaluation only; no lever is promoted, refused or tuned on what this reports.
# Run through pueue on a silent box; the per-instance cap comes from the suite's committed `cap_s`.
bench-circuit SUITE="netlib" REPEATS="3" PRESOLVE="on":
    cargo build --release -p einheit
    uv run --project labs python labs/src/benchmark/eval_standing.py \
        --suite {{SUITE}} \
        --bin {{justfile_directory()}}/target/release/einheit \
        --highs "$(command -v highs)" \
        --soplex "$(command -v soplex)" \
        --presolve {{PRESOLVE}} \
        --repeats {{REPEATS}} \
        --json-out {{justfile_directory()}}/labs/results/circuit-{{SUITE}}.json

# Regenerate the dense (Thicket) cache: strip integrality from the MIPLIB relaxations to pure LP.
bench-prep-dense:
    #!/usr/bin/env bash
    set -euo pipefail
    cache="$(dirname "$(git rev-parse --git-common-dir)")/labs/cache"
    names=$(uv run --project labs python -c \
        "import sys; sys.path.insert(0, 'benchmarks'); import suites_manifest as m; \
         print(','.join(m.leg_pool(m.load(), 'dense')))")
    uv run --project labs python labs/src/benchmark/strip_integrality.py \
        "$cache/miplib" "$cache/thicket-stripped" "$names"

# Regenerate the node-LP cache: gate the 240-pool to the frozen subset, then bake per-node LPs.
bench-prep-node:
    #!/usr/bin/env bash
    set -euo pipefail
    cache="$(dirname "$(git rev-parse --git-common-dir)")/labs/cache"
    cargo build --release -p einheit
    bin="{{justfile_directory()}}/target/release/einheit"
    uv run --project labs python labs/src/benchmark/node_lp_gate.py \
        --pool-file labs/data/miplib2017-benchmark-set.txt --mip-dir "$cache/miplib" \
        --bin "$bin" --highs "$(command -v highs)" \
        --work-dir "$cache/node-lp-work" --out "$cache/node-lp/subset.json"
    uv run --project labs python labs/src/benchmark/node_lp_gen.py \
        --mip-dir "$cache/miplib" --out-dir "$cache/node-lp" \
        --subset-file "$cache/node-lp/subset.json"


# --- Build hygiene -------------------------------------------------------

# Force a rebuild of our own crates (both debug + release profiles), leaving dependencies alone.
#
# WHY: this is a targeted rebuild-forcer, not a contamination fix. Dependencies are expensive to
# rebuild and rarely the problem, so `cargo clean` on the whole target dir is the wrong hammer;
# this cleans only einheit-lp (the solver), einheit-mip, and einheit (the CLI binary).
#
# WHEN: after switching branches *inside* one worktree, or when a solve/test behaves as though an
# old binary is running and you want to rule the build out before diagnosing further.
#
# NOT a cross-worktree concern. Every worktree compiles into its OWN `target/` — `.cargo/config.toml`
# sets no `target-dir` redirect — so a build on branch A cannot leave artifacts that branch B links
# against. (This comment previously claimed the opposite, describing a shared-target setup that no
# longer exists; the recipe outlived the config change that justified it. #1298.)
clean-lp:
    cargo clean -p einheit-lp
    cargo clean -p einheit-lp --release
    cargo clean -p einheit-mip
    cargo clean -p einheit-mip --release
    cargo clean -p einheit
    cargo clean -p einheit --release

# --- Setup ---------------------------------------------------------------

# Install the prek git hooks + the MOC merge driver, and report any missing dev tools.
setup:
    @command -v prek >/dev/null 2>&1 && prek install || echo "prek not found — install it: https://github.com/j178/prek"
    @bash scripts/install-git-hooks.sh
    @echo "Checking dev tools used by recipes…"
    @for t in taplo typos actionlint cargo-nextest cargo-deny cargo-machete uv sccache; do \
        command -v $t >/dev/null 2>&1 && echo "  ok   $t" || echo "  MISS $t"; \
    done
