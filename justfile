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

# Build the whole workspace. Serialized through the shared build lock so two
# worktrees never compile at once (8 GB box memory safety).
#
# `--all-features` is intentionally NOT used: einheit-py's `extension-module` feature
# makes PyO3 leave libpython unresolved (correct for maturin wheel builds, which pass
# `-undefined dynamic_lookup`; fatal for a bare `cargo build` on macOS arm64 — #403).
# We enumerate the one workspace feature that matters instead.
rust-build:
    scripts/with-build-lock.sh 'cargo build --workspace -F einheit-good-lp/good_lp'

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
# Serialized through the shared build lock (8 GB box) — the whole recipe runs
# under one lock acquisition so the three compiles stay atomic vs other worktrees.
# `-F einheit-good-lp/good_lp` instead of `--all-features` — see rust-build comment.
rust-linting:
    scripts/with-build-lock.sh 'cargo clippy --all-targets -F einheit-good-lp/good_lp -- -D warnings && cargo machete && RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -F einheit-good-lp/good_lp --workspace'

# CI job "rust-testing": tests and doctests. Serialized through the build lock.
# `-F einheit-good-lp/good_lp` instead of `--all-features` — see rust-build comment.
rust-testing:
    scripts/with-build-lock.sh 'cargo nextest run --workspace -F einheit-good-lp/good_lp && cargo test --doc --workspace -F einheit-good-lp/good_lp'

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
code-hygiene: rust-formatting rust-linting rust-testing spelling rust-dependencies python-linting python-typing einheit-py-linting einheit-py-typing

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

# Quick suite including lp einheit: build it release, then run HiGHS vs SCIP vs lp-einheit.
bench-lp-quick:
    ./scripts/with-build-lock.sh 'cargo build --release -p lp-einheit'
    EINHEIT_LP_BIN="{{justfile_directory()}}/target/release/lp-einheit" \
        uv run --project benchmarks bench --root benchmarks run --suite quick

# Medium tier: mid-size Netlib LPs (1-15 s each, ~2-5 min total) — selected by
# size/difficulty only, never by where lp-einheit wins (benchmark-integrity rule).
# 30s/solver time-limit, 3 repeats. Run bench-setup first to fetch instances.
bench-lp-medium:
    ./scripts/with-build-lock.sh 'cargo build --release -p lp-einheit'
    EINHEIT_LP_BIN="{{justfile_directory()}}/target/release/lp-einheit" \
        uv run --project benchmarks bench --root benchmarks run \
        --suite medium --repeats 3 --time-limit 30

# Hard tier: large Netlib LPs (solve time >> startup) — HiGHS vs SCIP vs lp-einheit.
# The real goal-verdict measurement: lp-einheit's dense-B⁻¹ v1 takes seconds to minutes
# here and may time out (expected, recorded honestly). 120s/solver limit, 3 repeats.
bench-lp-hard:
    ./scripts/with-build-lock.sh 'cargo build --release -p lp-einheit'
    EINHEIT_LP_BIN="{{justfile_directory()}}/target/release/lp-einheit" \
        uv run --project benchmarks bench --root benchmarks run \
        --suite hard --repeats 3 --time-limit 120

# Broad-set dual / dual+DSE factor-2 validation (#197) — THE honest scoreboard.
# ABBA-interleaved (A/B/B/A) primal / dual / dual+DSE / HiGHS over the broad 9 Netlib LPs,
# reporting BOTH wall and iteration SGM per tier, with a false-Infeasible counted as a FAIL
# (never a win). Builds release, runs under the bench lock. The dual+DSE arm needs the #139
# `--edge-weight steepest` flag; the 2x2 presolve mode (`--presolve-matrix`) needs #15's einheit
# `--presolve` flag — both degrade gracefully until they land. Pass --presolve-matrix or --only via
# REPEATS-style args by editing the recipe, or call the script directly. The cache is
# main-checkout-only, so we resolve its absolute path from the shared git dir.
bench-broad-dual-dse REPEATS="3":
    ./scripts/with-build-lock.sh 'cargo build --release -p lp-einheit'
    ./scripts/with-bench-lock.sh 'uv run --project benchmarks python \
        benchmarks/broad_dual_dse_sgm.py \
        --bin {{justfile_directory()}}/target/release/lp-einheit \
        --highs "$(command -v highs)" \
        --instances-dir "$(dirname "$(git rev-parse --git-common-dir)")/benchmarks/cache/instances" \
        --repeats {{REPEATS}}'

# Full benchmark suite.
bench-full:
    uv run --project benchmarks bench --root benchmarks setup-instances --suite full
    uv run --project benchmarks bench --root benchmarks run --suite full

# Re-print a saved results file, e.g. `just bench-report benchmarks/results/quick-….jsonl`.
bench-report FILE:
    uv run --project benchmarks bench report {{FILE}}

# Run CMD under the global benchmark lock so manual profiling/timing runs don't
# contaminate a concurrent bench-* run.  Pass --wait to block instead of fail fast.
# Example: just bench-exec '/usr/bin/time lp-einheit afiro.mps'
bench-exec CMD:
    ./scripts/with-bench-lock.sh {{CMD}}

# Run CMD under the global release-BUILD lock (#342): two concurrent `cargo build
# --release` of this workspace plus a pegged solve is a swap storm. Blocks until the
# lock frees (a queued build, not a failed one). The bench-lp-* recipes use it
# automatically; use this for any manual release build while agents are active.
# Example: just build-exec 'cargo build --release -p lp-einheit'
build-exec CMD:
    ./scripts/with-build-lock.sh {{CMD}}

# --- Job queue (jobq) ----------------------------------------------------
#
# MANDATORY: ALL CPU-heavy work MUST go through the jobq.
# Never call scripts/with-build-lock.sh directly — the single -w1 consumer IS
# the serialization.  Never run bare cargo build — it clobbers the shared
# target/release slot mid-flight of a teammate's ABBA timing run.
#
# SETUP (one-time, user starts the worker — agents must NOT start it):
#   just jobq-worker-bg           # background; logs → /tmp/jobq-worker.log
#
# AGENT PATTERN (two turns, no asking):
#   Turn 1 — pass the ENTIRE command as one quoted string:
#     JID=$(just jobq-enqueue 'cargo build --release -p lp-einheit')
#     JID=$(just jobq-enqueue 'qmd update && qmd embed')
#   Turn 2 (later) — wait for the result:
#     just jobq-wait $JID           # exits with the build's exit code
#
# The DB is user-scoped: ${EINHEIT_DATA_DIR:-$HOME/.einheit}/jobq.db — shared
# across every worktree and clone. Override with $EINHEIT_JOBQ_DB.

# Start the Huey consumer worker (foreground; run in a separate terminal).
# Single worker (-w 1) means all jobs run sequentially — build-XOR-bench for free.
# Agents MUST NOT call this recipe; only the user starts the worker.
jobq-worker:
    @echo "Starting jobq worker (foreground) — Ctrl-C to stop."
    @echo "DB: ${EINHEIT_JOBQ_DB:-${EINHEIT_DATA_DIR:-$HOME/.einheit}/jobq.db}"
    uv run --project benchmarks huey_consumer bench.jobq.huey -w 1

# Background variant — logs to /tmp/jobq-worker.log.
jobq-worker-bg:
    @echo "Starting jobq worker in background — logs: /tmp/jobq-worker.log"
    uv run --project benchmarks huey_consumer bench.jobq.huey -w 1 -q \
        > /tmp/jobq-worker.log 2>&1 &

# Enqueue ANY shell command and print the job ID.
# CMD is shell-quoted via just's quote() so &&, pipes, spaces, and embedded
# quotes all survive unchanged.  Optional KIND label (default: other).
# Examples:
#   just jobq-enqueue 'cargo build --release -p lp-einheit'
#   just jobq-enqueue 'qmd update && qmd embed'
#   just jobq-enqueue 'python /abs/path/bench.py --repeats 4' bench
#   just jobq-enqueue "python bench.py --reason \"my reason\"" bench
jobq-enqueue CMD kind="other":
    uv run --project benchmarks jobq enqueue {{quote(CMD)}} --kind {{quote(kind)}}

# Status table of active (queued/running) jobs, or detail for one job by ID.
jobq-status *ID:
    uv run --project benchmarks jobq status {{ID}}

# List all jobs including completed ones.
jobq-list:
    uv run --project benchmarks jobq list --all

# Block until job ID completes; exit with the job's exit code.
# Example: just jobq-wait <id>
jobq-wait ID:
    uv run --project benchmarks jobq wait {{ID}}

# Cancel (revoke) a pending job by ID.
jobq-cancel ID:
    uv run --project benchmarks jobq cancel {{ID}}

# Wait for all pending jobs to finish.
jobq-drain:
    uv run --project benchmarks jobq drain

# Print captured stdout/stderr for a job.  Add -f to follow a running job live.
# Example: just jobq-logs <id>        # print all output so far
#          just jobq-logs -f <id>     # follow live (Ctrl-C to stop)
jobq-logs *ARGS:
    uv run --project benchmarks jobq logs {{ARGS}}

# Recover a wedged/stale queue WITHOUT the worker — safe to run any time.
# Marks orphaned (worker-died) and stale-version tasks as failed so they stop
# showing as 'queued'.  Re-enqueue any jobs you still need.
# Pass --dry-run to preview without writing.
jobq-doctor *ARGS:
    uv run --project benchmarks jobq doctor {{ARGS}}



# Rebuild the bench-ledger SQLite cache + ledger.sql dump from the JSON sidecars (merge-safe truth).
# Run after a `git merge` that brought in new sidecars, or if the .db is stale/conflicted.
bench-ledger-rebuild:
    uv run --project benchmarks bench-ledger rebuild

# Set a run's verdict/status after the fact (#398): bench-ledger-verdict <id> --verdict "..." --status verified
bench-ledger-verdict *ARGS:
    uv run --project benchmarks bench-ledger update-verdict {{ARGS}}

# Regenerate the "## From the ledger" section of performance-log.md from the ledger (#407 closes #397).
# Non-destructive: only the marked section is rewritten; the hand-maintained history stays intact.
bench-ledger-perf-log:
    uv run --project benchmarks bench-ledger gen-perf-log

# --- Dashboard -----------------------------------------------------------

# Install dashboard Node dependencies (run once, or after dashboard/package.json changes).
dashboard-install:
    pnpm --dir dashboard install

# Start the dashboard dev server (user-run: never-start-servers rule — run this yourself).
# Requires `just dashboard-install` first. Opens at http://localhost:3000.
dashboard: dashboard-install
    pnpm --dir dashboard dev

# Build the dashboard for production (output: dashboard/.next/).
dashboard-build: dashboard-install
    pnpm --dir dashboard build

# Start the production build (user-run: never-start-servers rule — run this yourself).
# Requires `just dashboard-build` first.
dashboard-start:
    pnpm --dir dashboard start

# --- Build hygiene -------------------------------------------------------

# Evict lp-einheit from the shared CARGO_TARGET_DIR (both debug + release profiles).
#
# WHY: all worktrees share one target/ (see .cargo/config.toml and with-build-lock.sh).
# That is a memory + disk win on the 8 GB box, but it means a build from branch A can
# leave stale artifacts that branch B links against. Symptom: a test binary silently
# links an OLD struct layout (e.g. missing a field added on a sibling branch), causing
# mysterious panics or wrong behaviour that `cargo test` alone won't catch because it
# sees a "fresh" build hash.
#
# WORKAROUND: run this recipe when switching branch focus OR when a solve/test behaves
# as though an old binary is running. It cleans ONLY lp-einheit (the solver crate) in
# both profiles — dependencies are expensive to rebuild and rarely stale; touching them
# is unnecessary.
#
# DETECTION: with-build-lock.sh does NOT currently fingerprint branch → artifact
# provenance (a future enhancement could stamp the branch/commit into the lock file and
# warn on mismatch). Until then, the heuristic is: if a test fails in a way that looks
# like a struct-layout mismatch, run `just clean-lp` before diagnosing further.
clean-lp:
    cargo clean -p lp-einheit
    cargo clean -p lp-einheit --release

# --- Setup ---------------------------------------------------------------

# Install the prek git hooks and report any missing dev tools.
setup:
    @command -v prek >/dev/null 2>&1 && prek install || echo "prek not found — install it: https://github.com/j178/prek"
    @echo "Checking dev tools used by recipes…"
    @for t in taplo typos cargo-nextest cargo-deny cargo-machete uv; do \
        command -v $t >/dev/null 2>&1 && echo "  ok   $t" || echo "  MISS $t"; \
    done
