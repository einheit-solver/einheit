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
# locally (taplo, typos, actionlint, cargo-nextest, cargo-deny, cargo-machete, and uv
# for the Python harness). Run `just setup` once to install the git hooks and check for them.
# `sccache` (prebuilt binary, e.g. `brew install sccache`) is also required — rust-build/
# rust-linting/rust-testing wrap their workspace compiles in it (#953) to share dependency-crate
# object code across the team's parallel `.claude/worktrees/*`; not required for CI (untouched)
# or for the `-p einheit-lp --release` bench-* recipes (nothing there to cache).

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
# never to the `-p einheit-lp --release` bench-* recipes further down. einheit-lp itself has zero
# external deps (nothing to cache), so wrapping its ABBA build would only add overhead and risk
# benchmark-provenance noise. The workspace build's ~20 dependency crates (pyo3, good_lp, microlp,
# …) are what a fresh worktree actually pays to recompile, and what sccache caches across them —
# measured ~9-12% faster cold on a shared-cache worktree (see wiki/log/).
rust-build:
    RUSTC_WRAPPER=sccache cargo build --workspace -F einheit-good-lp/good_lp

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
# Run through pueue (8 GB box) so the three compiles don't overlap another worktree's
# build — see CLAUDE.md / the /pueue skill.
# `-F einheit-good-lp/good_lp` instead of `--all-features` — see rust-build comment.
# RUSTC_WRAPPER=sccache scoping — see rust-build comment above (#953). `cargo machete` doesn't
# invoke rustc, so it's left unwrapped.
rust-linting:
    RUSTC_WRAPPER=sccache cargo clippy --all-targets -F einheit-good-lp/good_lp -- -D warnings && cargo machete && RUSTC_WRAPPER=sccache RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -F einheit-good-lp/good_lp --workspace

# CI job "rust-testing": tests and doctests. Run through pueue for serialization.
# `-F einheit-good-lp/good_lp` instead of `--all-features` — see rust-build comment.
# RUSTC_WRAPPER=sccache scoping — see rust-build comment above (#953).
rust-testing:
    RUSTC_WRAPPER=sccache cargo nextest run --workspace -F einheit-good-lp/good_lp && RUSTC_WRAPPER=sccache cargo test --doc --workspace -F einheit-good-lp/good_lp

# The #563 refactor behavior-identity gate (`refactor_behavior_identity.rs`). Runs the FULL
# fingerprint check — CI tier + the slow hard tier (degen3/25fv47/80bau3b/greenbea) + the
# cache-only broad-9 mediums (skipped if the benchmark cache is absent) — via `--run-ignored all`.
# This is math's green light per refactor chunk: a GREEN run proves the module split changed no
# solver behavior (bit-identical objective/iters/refactorize-cadence/fill/final-vertex). The hard
# tier is where the gate's teeth are — the small CI fixtures are too well-conditioned to move under
# a subtle path change, so always run THIS (not just the fast `cargo nextest`) before merging a chunk.
refactor-gate:
    cargo nextest run -p einheit-lp --run-ignored all -E 'test(behavior_identical) | test(goldens_match_published)'

# The SAME gate in CERT mode — what you run to SIGN a branch, not merely to check it. Two gaps in
# `refactor-gate` make it unsafe as a cert, both found the hard way on the #1027 flat-CSC cert:
#
#   1. A cache-only instance it cannot find is SKIPPED and the run still reports PASS — a vacuous
#      green wearing the same colour as a real one (cert 279 skipped 5 of 12 that way).
#      `EINHEIT_GATE_REQUIRE_INSTANCES=1` makes each skip a hard failure, so "the cache wasn't
#      there" fails instead of passing. The gate also now finds the MAIN checkout's cache from
#      inside a worktree by itself — no symlink needed; `EINHEIT_BENCH_CACHE=/abs/instances/dir`
#      overrides the discovery.
#   2. Behavior-identity says nothing about the CI gates. Cert 279 green-lit a branch that was
#      failing `rust-linting` (a clippy `-D warnings` error) and would have reddened main. So this
#      recipe runs fmt + clippy TOO: a green here attests behavior-identical AND CI-clean.
#
# Still your job, because no recipe can check it: compare the log's `N tests run` against what you
# expected. A filter that matches zero tests is also a green (cert 272 died that way — an
# `-E test(refactor_behavior)` that matched nothing; the real names end `_behavior_identical`).
#
# Heavy: run THROUGH pueue. Note pueue re-shells its joined argv, so a `-E 'test(a) | test(b)'`
# filter loses its quotes and dies on the parens — put the invocation in a script file.
refactor-gate-cert: rust-formatting rust-linting
    EINHEIT_GATE_REQUIRE_INSTANCES=1 cargo nextest run -p einheit-lp --run-ignored all -E 'test(behavior_identical) | test(goldens_match_published)'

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
code-hygiene: rust-formatting rust-linting rust-testing spelling workflow-lint rust-dependencies python-linting python-typing einheit-py-linting einheit-py-typing

# --- Docs (outward-facing user docs: mkdocs-material guides + rustdoc API) ---
#
# Builds the published site into docs/site/ : the mkdocs-material guide (with
# the Python bindings section via mkdocstrings), with the autogenerated rustdoc
# API reference (rooted at einheit::lp, dark-themed) copied under docs/site/api/.
# Build output is gitignored (docs/site/) — only the source is committed.
# (The internal Obsidian wiki/ is a separate, internal knowledge base — not this.)
#
# Tools: Python + uv (the mkdocs site); CI installs Python via actions/setup-python.
# use_directory_urls: false in mkdocs.yml means the built site opens over file://
# with no server needed — just open docs/site/index.html in a browser.

# Build the rustdoc API reference (warning-clean, einheit::lp), themed dark-first to match mkdocs.
docs-api:
    RUSTDOCFLAGS="-D warnings --default-theme dark" \
        cargo doc --no-deps -p einheit

# Build the full published site (mkdocs-material guides + rustdoc API) into docs/site/.
docs: docs-api
    cd docs && uv run mkdocs build
    rm -rf docs/site/api
    cp -R target/doc docs/site/api

# Open the built docs in the default browser directly over file://.
# Builds first if docs/site/index.html is missing. Use `just docs` to force a rebuild.
# use_directory_urls:false means all assets and links work over file:// with no server.
# macOS: open(1); Linux: xdg-open; Windows: start.
docs-open:
    #!/usr/bin/env sh
    if [ ! -f docs/site/index.html ]; then
        just docs
    fi
    case "$(uname -s)" in
        Darwin) open docs/site/index.html ;;
        Linux)  xdg-open docs/site/index.html ;;
        CYGWIN*|MINGW*|MSYS*) start docs/site/index.html ;;
        *) echo "Open docs/site/index.html in your browser." ;;
    esac

# --- Benchmarks (run on this machine, not in CI) -------------------------

# Install + pin the reference solvers (macOS) and fetch the quick + medium instances.
bench-setup:
    ./benchmarks/setup-macos.sh
    uv run --project benchmarks bench --root benchmarks setup-instances --suite quick
    uv run --project benchmarks bench --root benchmarks setup-instances --suite medium

# Quick benchmark suite: HiGHS vs SCIP on small instances (seconds).
bench-quick:
    uv run --project benchmarks bench --root benchmarks run --suite quick

# Quick suite including lp einheit: build it release, then run HiGHS vs SCIP vs einheit-lp.
bench-lp-quick:
    cargo build --release -p einheit-lp
    EINHEIT_LP_BIN="{{justfile_directory()}}/target/release/einheit-lp" \
        uv run --project benchmarks bench --root benchmarks run --suite quick

# Medium tier: mid-size Netlib LPs (1-15 s each, ~2-5 min total) — selected by
# size/difficulty only, never by where einheit-lp wins (benchmark-integrity rule).
# 30s/solver time-limit, 3 repeats. Run bench-setup first to fetch instances.
bench-lp-medium:
    cargo build --release -p einheit-lp
    EINHEIT_LP_BIN="{{justfile_directory()}}/target/release/einheit-lp" \
        uv run --project benchmarks bench --root benchmarks run \
        --suite medium --repeats 3 --time-limit 30

# Hard tier: large Netlib LPs (solve time >> startup) — HiGHS vs SCIP vs einheit-lp.
# The real goal-verdict measurement: einheit-lp's dense-B⁻¹ v1 takes seconds to minutes
# here and may time out (expected, recorded honestly). 120s/solver limit, 3 repeats.
bench-lp-hard:
    cargo build --release -p einheit-lp
    EINHEIT_LP_BIN="{{justfile_directory()}}/target/release/einheit-lp" \
        uv run --project benchmarks bench --root benchmarks run \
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
    cargo build --release -p einheit-lp
    uv run --project benchmarks python \
        benchmarks/broad_dual_dse_sgm.py \
        --bin {{justfile_directory()}}/target/release/einheit-lp \
        --highs "$(command -v highs)" \
        --instances-dir "$(dirname "$(git rev-parse --git-common-dir)")/benchmarks/cache/instances" \
        --tier {{TIER}} \
        {{ if REPEATS != "" { "--repeats " + REPEATS } else { "" } }}

# Back-compat alias (#197/#727): full broad-9 ABBA = `bench-decisive full {{REPEATS}}`.
bench-broad-dual-dse REPEATS="3": (bench-decisive "full" REPEATS)

# Full benchmark suite.
bench-full:
    uv run --project benchmarks bench --root benchmarks setup-instances --suite full
    uv run --project benchmarks bench --root benchmarks run --suite full

# Re-print a saved results file, e.g. `just bench-report benchmarks/results/quick-….jsonl`.
bench-report FILE:
    uv run --project benchmarks bench report {{FILE}}


# --- Cross-section duration-tier suites (one-axis redesign) --------------
# One axis = duration: the racing ladder Dash ⊂ Stride ⊂ Sprint ⊂ Cruise ⊂ Tempo ⊂ Marathon. Every
# tier runs the same four coverage legs (sparse / dense / node / degenerate); the committed membership
# lives in benchmarks/data/suites.toml. Sprint is THE per-lever gate (within-run B/A wall SGM vs the
# carry); Marathon is the field standing. The decision tree is in wiki/benchmarking/suites.md.
# These build release first and resolve the (main-checkout-only) cache off the shared git dir, so they
# work from a worktree. Run under pueue (single slot) so the timing box is clean.

# Cross-section lever gate over a duration tier (dash|stride|sprint|cruise|tempo). A=carry, B=carry +
# LEVER_ARGS (same binary + flags; for a separate lever BUILD call suite_abba.py with --lever-bin).
# LEVER_ARGS is forwarded verbatim after a `--` sentinel, so --flag values pass through cleanly.
#   just bench-suite sprint                                      # carry-vs-carry self-ABBA (sizes the tier)
#   just bench-suite sprint "--u-back-colscatter" colscat        # a flag-lever vs the carry on Sprint
#   just bench-suite sprint "--phase1-strategy adaptive" p1adap  # a flag+value lever
bench-suite TIER="sprint" LEVER_ARGS="" LABEL="lever":
    cargo build --release -p einheit-lp
    uv run --project benchmarks python benchmarks/suite_abba.py \
        --carry-bin {{justfile_directory()}}/target/release/einheit-lp \
        --lever-bin {{justfile_directory()}}/target/release/einheit-lp \
        --cache-dir "$(dirname "$(git rev-parse --git-common-dir)")/benchmarks/cache" \
        --tier {{TIER}} --label {{LABEL}} \
        {{ if LEVER_ARGS != "" { "-- " + LEVER_ARGS } else { "" } }}

# Thin per-tier aliases (each forwards LEVER_ARGS / LABEL to bench-suite).
bench-dash   LEVER_ARGS="" LABEL="lever": (bench-suite "dash"   LEVER_ARGS LABEL)
bench-stride LEVER_ARGS="" LABEL="lever": (bench-suite "stride" LEVER_ARGS LABEL)
bench-sprint LEVER_ARGS="" LABEL="lever": (bench-suite "sprint" LEVER_ARGS LABEL)
bench-cruise LEVER_ARGS="" LABEL="lever": (bench-suite "cruise" LEVER_ARGS LABEL)
bench-tempo  LEVER_ARGS="" LABEL="lever": (bench-suite "tempo"  LEVER_ARGS LABEL)

# Marathon standing — the cross-section field comparison (hours; goal-check windows only).
bench-marathon REPEATS="3":
    cargo build --release -p einheit-lp
    uv run --project benchmarks python benchmarks/suite_standing.py \
        --bin {{justfile_directory()}}/target/release/einheit-lp \
        --highs "$(command -v highs)" \
        --cache-dir "$(dirname "$(git rev-parse --git-common-dir)")/benchmarks/cache" \
        --repeats {{REPEATS}}

# Regenerate the dense (Thicket) cache: strip integrality from the MIPLIB relaxations to pure LP.
bench-prep-dense:
    #!/usr/bin/env bash
    set -euo pipefail
    cache="$(dirname "$(git rev-parse --git-common-dir)")/benchmarks/cache"
    names=$(uv run --project benchmarks python -c \
        "import sys; sys.path.insert(0, 'benchmarks'); import suites_manifest as m; \
         print(','.join(m.leg_pool(m.load(), 'dense')))")
    uv run --project benchmarks python benchmarks/strip_integrality.py \
        "$cache/miplib" "$cache/thicket-stripped" "$names"

# Regenerate the node-LP cache: gate the 240-pool to the frozen subset, then bake per-node LPs.
bench-prep-node:
    #!/usr/bin/env bash
    set -euo pipefail
    cache="$(dirname "$(git rev-parse --git-common-dir)")/benchmarks/cache"
    cargo build --release -p einheit-lp
    bin="{{justfile_directory()}}/target/release/einheit-lp"
    uv run --project benchmarks python benchmarks/node_lp_gate.py \
        --pool-file benchmarks/data/miplib2017-benchmark-set.txt --mip-dir "$cache/miplib" \
        --bin "$bin" --highs "$(command -v highs)" \
        --work-dir "$cache/node-lp-work" --out "$cache/node-lp/subset.json"
    uv run --project benchmarks python benchmarks/node_lp_gen.py \
        --mip-dir "$cache/miplib" --out-dir "$cache/node-lp" \
        --subset-file "$cache/node-lp/subset.json"


# --- Build hygiene -------------------------------------------------------

# Evict einheit-lp from the shared CARGO_TARGET_DIR (both debug + release profiles).
#
# WHY: all worktrees share one target/ (see .cargo/config.toml).
# That is a memory + disk win on the 8 GB box, but it means a build from branch A can
# leave stale artifacts that branch B links against. Symptom: a test binary silently
# links an OLD struct layout (e.g. missing a field added on a sibling branch), causing
# mysterious panics or wrong behaviour that `cargo test` alone won't catch because it
# sees a "fresh" build hash.
#
# WORKAROUND: run this recipe when switching branch focus OR when a solve/test behaves
# as though an old binary is running. It cleans ONLY einheit-lp (the solver crate) in
# both profiles — dependencies are expensive to rebuild and rarely stale; touching them
# is unnecessary.
#
# DETECTION: there is no branch → artifact provenance fingerprinting. The heuristic is:
# if a test fails in a way that looks like a struct-layout mismatch, run `just clean-lp`
# before diagnosing further.
clean-lp:
    cargo clean -p einheit-lp
    cargo clean -p einheit-lp --release

# --- Setup ---------------------------------------------------------------

# Install the prek git hooks + the MOC merge driver, and report any missing dev tools.
setup:
    @command -v prek >/dev/null 2>&1 && prek install || echo "prek not found — install it: https://github.com/j178/prek"
    @bash scripts/install-git-hooks.sh
    @echo "Checking dev tools used by recipes…"
    @for t in taplo typos actionlint cargo-nextest cargo-deny cargo-machete uv sccache; do \
        command -v $t >/dev/null 2>&1 && echo "  ok   $t" || echo "  MISS $t"; \
    done
