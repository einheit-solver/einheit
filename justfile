# Einheit task runner — the PUBLIC entrypoint. This file mirrors verbatim into the public
# repo (einheit-solver/einheit) and must work standalone against the mirrored tree: crates/,
# docs/, Cargo.toml/.lock, rust-toolchain.toml, rustfmt.toml, deny.toml, .config/nextest.toml,
# scripts/gated-features.sh, scripts/einheit-py-module.sh — nothing else. Install just: https://github.com/casey/just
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
    cargo build --workspace -F einheit/good_lp

# Run the einheit CLI (`einheit [lp|mip] <instance>`). Forwards ARGS.
# e.g. `just rust-run lp crates/einheit/tests/fixtures/afiro.mps --stats`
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
# `-F einheit/good_lp` instead of `--all-features` — see rust-build comment.
# sccache used when present, never required — see rust-build comment. `cargo machete` doesn't
# invoke rustc, so it's left unwrapped either way.
rust-linting:
    #!/usr/bin/env bash
    set -euo pipefail
    if command -v sccache >/dev/null 2>&1; then export RUSTC_WRAPPER=sccache; fi
    cargo clippy --all-targets -F einheit/good_lp -- -D warnings
    # The same lint with debug assertions off, into an ISOLATED target dir so it never invalidates
    # the everyday `target/release/` build. The dev profile above has `debug_assertions` on, so a `cfg(debug_assertions)`
    # caller keeps its callee alive and `dead_code` cannot fire there.
    CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}-release-lint" \
      cargo clippy --release --all-targets -F einheit/good_lp -- -D warnings
    cargo machete
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -F einheit/good_lp --workspace

# CI job "rust-gated-features": compile every gated measurement feature on its own, then
# prove the gates gate — each feature's output marker present in an all-features binary and
# ABSENT from a default one, so pure-measurement instrumentation costs zero cycles when off.
# Recompiles the workspace under eleven feature sets, so it is slow; run it when you touch
# gated code.
gated-features:
    scripts/gated-features.sh

# CI job "rust-testing": tests and doctests, default nextest profile.
# `-F einheit/good_lp` instead of `--all-features` — see rust-build comment.
# sccache used when present, never required — see rust-build comment.
rust-testing:
    #!/usr/bin/env bash
    set -euo pipefail
    if command -v sccache >/dev/null 2>&1; then export RUSTC_WRAPPER=sccache; fi
    cargo nextest run --workspace -F einheit/good_lp
    cargo test --doc --workspace -F einheit/good_lp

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

# CI job "einheit-py-linting": ruff lint + format check on the PyO3 bindings (uv). Neither this
# nor the typing recipe builds the native module: `--no-install-project` installs only the tools and
# the dependencies, and `--inexact` leaves an already-built module installed.
einheit-py-linting:
    cd crates/einheit-py && uv sync --no-install-project --inexact -q
    cd crates/einheit-py && uv run --no-sync ruff check .
    cd crates/einheit-py && uv run --no-sync ruff format --check .

# CI job "einheit-py-typing": basedpyright type-check on the PyO3 bindings (uv).
einheit-py-typing:
    cd crates/einheit-py && uv sync --no-install-project --inexact -q
    cd crates/einheit-py && uv run --no-sync basedpyright

# Format + autofix the PyO3 bindings package in place. Convenience, not a CI job.
einheit-py-fmt:
    cd crates/einheit-py && uv sync --no-install-project --inexact -q
    cd crates/einheit-py && uv run --no-sync ruff check --fix .
    cd crates/einheit-py && uv run --no-sync ruff format .

# Build the PyO3 bindings into the package's uv env, a debug build. Needs a Rust toolchain.
python-build:
    bash scripts/einheit-py-module.sh --debug

# Build the bindings, then run their pytest suite. Not a hygiene CI job (it compiles Rust);
# run it locally.
python-test: python-build
    cd crates/einheit-py && uv run --no-sync pytest

# Build a release wheel (bundled Rust + Python) via maturin, with the shipping `dist` profile. The wheel lands in
# crates/einheit-py/target/wheels/ and can be installed with `pip install --find-links`.
python-wheel:
    cd crates/einheit-py && uv sync --no-install-project --inexact -q
    cd crates/einheit-py && uv run --no-sync maturin build --profile dist --features extension-module

# Run the public CI pipeline locally, in CI order.
code-hygiene: rust-formatting rust-linting rust-testing gated-features rust-dependencies einheit-py-linting einheit-py-typing

# --- Docs (outward-facing user docs: Astro Starlight site incl. the API reference) -----
#
# The published site is an **Astro Starlight** site under docs/ (source in
# docs/src/content/docs/), built to docs/dist/. The API reference is part of it rather than a
# second document beside it: `starlight-rustdoc` (docs/plugins/) reads rustdoc's JSON for the
# engine crates and renders a page per module on injected routes, so /api/ has the site's header,
# sidebar, theme and — the point — its single Pagefind index.
# Build output is gitignored (docs/dist/, docs/.astro/, target/doc/) — only source is committed.
#
# Tools: Node + pnpm (the site); a PINNED NIGHTLY toolchain for the JSON emit alone. rustdoc's
# JSON is an unstable, versioned format: the plugin refuses a `format_version` it was not written
# against, and docs/rustdoc-toolchain is what keeps that version from moving on its own.
#
# Entrypoints:
#   just docs-install   install the site's npm dependencies (once per clone)
#   just docs-api-json  emit rustdoc JSON for the engine crates
#   just docs-cli-reference  generate the CLI option reference page from the binary's option table
#   just docs-check-mip-options  check the MILP options page's defaults against the MIP option table
#   just docs-dev       start the dev server with hot reload   → http://localhost:4321/
#   just docs           build the full site into docs/dist/
#   just docs-preview   serve the built site                    → http://localhost:4321/
#   just docs-check     type-check the site (astro check)
#   just docs-examples  run the Modeling examples and check their published output
#   just docs-plugin-examples  run the plugin examples and check their published output

# Install the docs site's npm dependencies. Run once per clone (and after a package.json change).
docs-install:
    pnpm install --dir docs

# Emit rustdoc's JSON for the crate the reference is built from. The plugin mounts the `lp`,
# `model`, `mip` and `plugin` modules of `einheit`'s JSON, which is what makes the pages say
# `einheit::lp::Options`.
docs-api-json:
    #!/bin/sh
    set -e
    toolchain=$(cat {{justfile_directory()}}/docs/rustdoc-toolchain)
    out={{justfile_directory()}}/target/rustdoc-json
    mkdir -p "$out"
    cargo "+$toolchain" rustdoc -p einheit --lib -- -Z unstable-options --output-format json
    # OUT OF `target/doc/`, deliberately. rustdoc writes the JSON there, and `cargo doc` -- which
    # `rust-linting` runs -- owns that directory and clears it. Leaving the JSON where it lands
    # means an ordinary lint deletes the docs site's input, and the site then fails at startup with
    # an ENOENT that reads like a docs error. The site reads it from `target/rustdoc-json/`.
    mv {{justfile_directory()}}/target/doc/einheit.json "$out/"

# Generate the CLI option reference page from the option tables `einheit lp` and `einheit mip`
# parse with, so the published page lists exactly the options the binary accepts. Build output
# like the rustdoc JSON: gitignored, regenerated on every docs build.
docs-cli-reference:
    cargo run -q -p einheit --example cli_reference > {{justfile_directory()}}/docs/src/content/docs/cli/reference.md

# Check the hand-written MILP options page (milp/options.mdx) against the `einheit mip` option
# table: every field an option sets has a row, and the row shows `MipOptions::default()`'s value.
# The page is curated prose, so it is checked rather than generated.
docs-check-mip-options:
    cargo run -q -p einheit --example cli_reference -- --check-options {{justfile_directory()}}/docs/src/content/docs/milp/options.mdx

# Run every Modeling-section example in both languages and check the output the site publishes.
#
# WHY THIS EXISTS. The pages under docs/src/content/docs/guides/modeling/ do not contain code -- they
# render the example FILES verbatim (`?raw` imports of crates/einheit-py/examples/ and
# crates/einheit/examples/) next to a transcript of what those files printed. That keeps
# the snippet and the file from drifting, but nothing stops the OUTPUT going stale when a default
# changes: the page would then show code that is current beside an answer that is not. This is the
# check that catches it. Each example also asserts its own answer, so a wrong number fails here
# twice -- once in the example, once in the diff.
#
# Rebuilds the Python extension first, because an example solved by a stale `einheit` module is
# not evidence about this tree. Needs a Rust toolchain and uv.
#
# Run the Modeling examples in both languages and check their published output.
docs-examples: docs-plugin-examples
    #!/usr/bin/env bash
    set -euo pipefail
    root="{{justfile_directory()}}"
    out="$root/docs/src/content/docs/guides/modeling/_output"
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT

    for m in product_mix diet transportation blending; do
        cargo run -q -p einheit --features good_lp --example "good_lp_$m" > "$tmp/$m.good-lp.txt"
    done

    bash "$root/scripts/einheit-py-module.sh" --debug
    cd "$root/crates/einheit-py"
    for m in product_mix diet transportation blending; do
        uv run --no-sync python "examples/$m.py" > "$tmp/$m.pyomo.txt"
    done

    # The three models with a unique optimum agree byte for byte, and their pages say so in
    # as many words. Transportation is deliberately absent: it has alternative optima, the two
    # layers return different ones, and that difference is the subject of its page.
    for m in product_mix diet blending; do
        diff -u "$tmp/$m.good-lp.txt" "$tmp/$m.pyomo.txt"
    done

    # Every transcript on the site is the output of the run just made.
    for pair in product_mix:product-mix diet:diet blending:blending; do
        diff -u "$out/${pair##*:}.txt" "$tmp/${pair%%:*}.pyomo.txt"
    done
    diff -u "$out/transportation.good-lp.txt" "$tmp/transportation.good-lp.txt"
    diff -u "$out/transportation.pyomo.txt" "$tmp/transportation.pyomo.txt"

    # The three integer models run in Pyomo and PuLP, because the good_lp backend solves linear
    # programs only. Each one's data has a unique integer optimum and the examples print nothing
    # that depends on the search's path, so both layers print the same bytes on every run, and
    # their pages say so.
    for m in staff_scheduling facility_location project_selection; do
        uv run --no-sync python "examples/$m.py" > "$tmp/$m.pyomo.txt"
        uv run --no-sync python "examples/${m}_pulp.py" > "$tmp/$m.pulp.txt"
        diff -u "$tmp/$m.pyomo.txt" "$tmp/$m.pulp.txt"
        diff -u "$out/${m//_/-}.txt" "$tmp/$m.pyomo.txt"
    done

    # The use cases' models, in PuLP only: each one's printed plan is the same on every optimal
    # plan, so the bytes do not depend on the search's path.
    for m in vehicle_routing virtual_power_plant gate_assignment; do
        uv run --no-sync python "examples/${m}_pulp.py" > "$tmp/$m.pulp.txt"
        diff -u "$out/${m//_/-}.txt" "$tmp/$m.pulp.txt"
    done

    echo "modeling examples: 17 runs, output matches the published transcripts"

    # The MILP pages: the command line on the knapsack model (the preview notice included, so
    # stderr is captured too), and the Rust example. The knapsack's optimum is unique, so the
    # command line prints the same point whatever the racers do; the Rust example runs one racer,
    # so the node count it prints is the same on every run.
    cd "$root"
    docs="$root/docs/src/content/docs"
    knapsack="$root/crates/einheit/examples/knapsack.lp"
    cargo run -q -p einheit -- "$knapsack" > "$tmp/knapsack.cli.txt" 2>&1
    cargo run -q -p einheit -- "$knapsack" --solution \
        --set cli.preview_notice=false > "$tmp/knapsack.cli-solution.txt"
    cargo run -q -p einheit --example mip_knapsack > "$tmp/mip-knapsack.rust.txt"
    # The custom-logs guide's observer: one racer, so its log is the same on every run.
    cargo run -q -p einheit --example custom_log > "$tmp/custom-log.rust.txt"
    # The limits guide: the example, and the command line with a node limit. One racer, so each
    # search stops at the same node every time.
    cargo run -q -p einheit --example mip_limits > "$tmp/mip-limits.rust.txt"
    cargo run -q -p einheit -- mip "$knapsack" --workers 1 --node-limit 3 \
        --set cli.preview_notice=false --stats \
        | grep -E '^(status|objective|stats\.(dual_bound|gap|nodes))=' > "$tmp/mip-limits.cli.txt"
    # The stop-a-solve guide's controller.
    cargo run -q -p einheit --example stop_solve > "$tmp/stop-solve.rust.txt"
    # The why-did-my-solve-stop guide: four models, each ending with a different status. One
    # racer, so the node-limited search stops at the same point every time.
    cargo run -q -p einheit --example solve_status > "$tmp/solve-status.rust.txt"
    # The re-solve guide: a warm and a cold re-solve of adlittle after one bound change.
    cargo run -q -p einheit --example lp_resolve > "$tmp/lp-resolve.rust.txt"
    cd "$root/crates/einheit-py"
    uv run --no-sync python examples/mip_knapsack.py > "$tmp/mip-knapsack.python.txt"
    uv run --no-sync python examples/mip_knapsack_pulp.py > "$tmp/mip-knapsack.pulp.txt"
    uv run --no-sync python examples/mip_knapsack_pyomo.py > "$tmp/mip-knapsack.pyomo.txt"
    # The MILP Python page says the two modelling layers print the same thing.
    diff -u "$tmp/mip-knapsack.pulp.txt" "$tmp/mip-knapsack.pyomo.txt"
    cp "$tmp/mip-knapsack.pulp.txt" "$tmp/mip-knapsack.layers.txt"
    # Each transcript sits beside the page that renders it: the command line's under cli/, the
    # Rust example's under library/, the Python examples' under python/.
    for t in cli/knapsack.cli cli/knapsack.cli-solution library/mip-knapsack.rust \
        python/mip-knapsack.python python/mip-knapsack.layers; do
        diff -u "$docs/${t%%/*}/_output/${t#*/}.txt" "$tmp/${t#*/}.txt"
    done
    for t in monitoring/custom-log.rust monitoring/stop-solve.rust solving/mip-limits.rust \
        solving/mip-limits.cli solving/solve-status.rust solving/lp-resolve.rust; do
        diff -u "$docs/guides/${t%%/*}/_output/${t#*/}.txt" "$tmp/${t#*/}.txt"
    done
    echo "milp examples: 12 runs, output matches the published transcripts"

    # The einheit.form guide: the Python example, then `einheit form solve` on the model file and
    # the data file it writes. The knapsack's optimum is unique, so both print the same point.
    cd "$root/crates/einheit-py"
    uv run --no-sync python -W ignore::UserWarning examples/form_knapsack.py "$tmp" \
        > "$tmp/form-knapsack.python.txt"
    cd "$root"
    cargo run -q -p einheit -- form solve "$tmp/pack.efm" "$tmp/pack.efd" \
        > "$tmp/form-knapsack.cli.txt"
    for t in form-knapsack.python form-knapsack.cli; do
        diff -u "$docs/guides/modeling/_output/$t.txt" "$tmp/$t.txt"
    done
    echo "einheit.form examples: 2 runs, output matches the published transcripts"

# The pages under docs/src/content/docs/plugins/ render the example FILES and, beside each, the transcript of a run; this is what keeps
# the transcript the output of the code next to it. The Rust plugins build with cargo; the C and
# C++ plugins build with the SDK's CMake project into target/plugin-examples. Needs a Rust
# toolchain, CMake 3.25 or newer, a C11 and a C++20 compiler.
#
# Every MILP run uses one racer, so the search takes one path and prints the same lines each time.
#
# Run every plugin example and check the output the Plugins pages publish (`write`: rewrite it).
docs-plugin-examples mode="check":
    #!/usr/bin/env bash
    set -euo pipefail
    root="{{justfile_directory()}}"
    out="$root/docs/src/content/docs/plugins/_output"
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    case "$(uname -s)" in Darwin) so=dylib ;; *) so=so ;; esac

    cd "$root"
    cargo build -q -p einheit -p einheit-example-plugin
    cargo build -q --manifest-path crates/einheit/tests/tsp-plugin/Cargo.toml \
        --target-dir target/tsp-plugin
    cmake -S crates/einheit-plugin-sdk -B target/plugin-examples -DCMAKE_BUILD_TYPE=Debug >/dev/null
    cmake --build target/plugin-examples >/dev/null

    einheit="$root/target/debug/einheit"
    models="$root/crates/einheit-plugin-sdk/examples/models"
    knapsack="$root/crates/einheit/examples/knapsack.lp"
    tsp6="$root/crates/einheit/tests/tsp-plugin/tsp6.lp"
    rust="plugins.path=$root/target/debug/libeinheit_example_plugin.$so"
    tsp="plugins.path=$root/target/tsp-plugin/debug/libeinheit_tsp_plugin.$so"
    ex="$root/target/plugin-examples/examples"
    c_counter="plugins.path=$ex/c-counter/c-counter.$so"
    cpp_counter="plugins.path=$ex/cpp-counter/cpp-counter.$so"
    c_box="plugins.path=$ex/c-box/c-box.$so"
    cpp_box="plugins.path=$ex/cpp-box/cpp-box.$so"
    c_mip="plugins.path=$ex/c-mip/c-mip.$so"
    mip=(--workers 1 --set cli.preview_notice=false)
    # The lines of `--stats` a page discusses; the rest are the solver's diagnostics.
    lp_stats='^(Model status|Objective value|stats\.(composition|iters)=)'
    cut_stats='^(status|objective|plugins\.|stats\.(nodes|root_lp_bound|root_cut_bound|root_cuts_plugin)=)'
    run() { local name="$1"; shift; "$@" > "$tmp/$name.txt" 2>&1; }

    # The six LP kinds: the backend and the pricers and ratio test on the two-row model and the box, the
    # observers and controllers on the two-row model.
    x=einheit-example-plugin
    run lp-backend.rust "$einheit" lp "$models/two-rows.mps" --solution --set "$rust" --set lp.use=$x.dantzig
    run lp-backend.c "$einheit" lp "$models/box.mps" --solution --set "$c_box" --set lp.use=c-box.box --set lp.c-box.box.tie=upper
    run lp-backend.cpp "$einheit" lp "$models/box.mps" --solution --set "$cpp_box" --set lp.use=cpp-box.box --set lp.cpp-box.box.tie=upper
    run dual-pricer.rust sh -c "'$einheit' lp '$models/two-rows.mps' --stats --set '$rust' --set lp.simplex.method.dual.pricing.use=$x.steepest-edge | grep -E '$lp_stats'"
    run dual-pricer.c sh -c "'$einheit' lp '$models/two-rows.mps' --stats --set '$c_box' --set lp.simplex.method.dual.pricing.use=c-box.largest | grep -E '$lp_stats'"
    run dual-pricer.cpp sh -c "'$einheit' lp '$models/two-rows.mps' --stats --set '$cpp_box' --set lp.simplex.method.dual.pricing.use=cpp-box.largest | grep -E '$lp_stats'"
    run primal-pricer.rust sh -c "'$einheit' lp '$models/two-rows.mps' --stats --set '$rust' --set lp.simplex.method.use=primal --set lp.simplex.method.primal.pricing.use=$x.devex | grep -E '$lp_stats'"
    run ratio-test.rust sh -c "'$einheit' lp '$models/two-rows.mps' --stats --set '$rust' --set lp.simplex.method.use=primal --set lp.simplex.method.primal.ratio_test.use=$x.textbook | grep -E '$lp_stats'"
    run observer.rust "$einheit" lp "$models/two-rows.mps" --set "$rust" --set observers.use=$x.log
    run observer.rust-mip "$einheit" mip "$knapsack" "${mip[@]}" --set "$rust" --set observers.use=$x.log
    run observer.c "$einheit" lp "$models/two-rows.mps" --set "$c_counter" --set observers.use=c-counter.count
    run observer.cpp "$einheit" lp "$models/two-rows.mps" --set "$cpp_counter" --set observers.use=cpp-counter.count
    run controller.rust "$einheit" lp "$models/two-rows.mps" --set "$rust" --set controllers.use=$x.pivot-budget --set controllers.$x.pivot-budget.max_pivots=1
    run controller.c "$einheit" lp "$models/two-rows.mps" --set "$c_counter" --set controllers.use=c-counter.stop --set controllers.c-counter.stop.after=1
    run controller.cpp "$einheit" lp "$models/two-rows.mps" --set "$cpp_counter" --set controllers.use=cpp-counter.stop --set controllers.cpp-counter.stop.after=1

    # The four MILP kinds: the knapsack, and the six-city TSP for the lazy-constraint check.
    run brancher.rust "$einheit" mip "$knapsack" "${mip[@]}" --set "$rust" --set mip.branching.use=$x.max-cost --set mip.branching.$x.max-cost.log=true
    run brancher.c "$einheit" mip "$knapsack" "${mip[@]}" --set "$c_mip" --set mip.branching.use=c-mip.max-cost --set mip.branching.c-mip.max-cost.log=true
    # einheit's own default heuristics and separators off, so a plugin's runs alone.
    no_heur=(--set mip.heuristics.fix_propagate.enabled=false --set mip.heuristics.pump_dp4.enabled=false)
    no_cuts="--set mip.cuts.cmir.enabled=false --set mip.cuts.aggregation.enabled=false --set mip.cuts.gmi.enabled=false"
    run heuristic.rust "$einheit" mip "$knapsack" "${mip[@]}" --set "$rust" "${no_heur[@]}" --set mip.heuristics.$x.round-down.enabled=true
    run heuristic.c "$einheit" mip "$knapsack" "${mip[@]}" --set "$c_mip" "${no_heur[@]}" --set mip.heuristics.c-mip.round-down.enabled=true
    run separator.none sh -c "'$einheit' mip '$knapsack' --workers 1 --set cli.preview_notice=false --stats $no_cuts | grep -E '$cut_stats'"
    run separator.rust sh -c "'$einheit' mip '$knapsack' --workers 1 --set cli.preview_notice=false --stats --set '$rust' $no_cuts --set mip.cuts.$x.cover.enabled=true | grep -E '$cut_stats'"
    run separator.c sh -c "'$einheit' mip '$knapsack' --workers 1 --set cli.preview_notice=false --stats --set '$c_mip' $no_cuts --set mip.cuts.c-mip.cover.enabled=true | grep -E '$cut_stats'"
    run lazy.none "$einheit" mip "$tsp6" "${mip[@]}"
    run lazy.rust "$einheit" mip "$tsp6" "${mip[@]}" --set "$tsp" --set mip.lazy.tsp.subtours.enabled=true
    run lazy.c "$einheit" mip "$tsp6" "${mip[@]}" --set "$c_mip" --set mip.lazy.c-mip.subtours.enabled=true

    # The brancher prints no plugin name, so the Rust and the C brancher, which make the same
    # decisions, print the same lines.
    diff -u "$tmp/brancher.rust.txt" "$tmp/brancher.c.txt"

    n=$(ls "$tmp" | wc -l | tr -d ' ')
    if [ "{{mode}}" = write ]; then
        mkdir -p "$out"
        cp "$tmp"/*.txt "$out/"
        echo "plugin examples: $n transcripts written to $out"
        exit 0
    fi
    for t in "$tmp"/*.txt; do
        diff -u "$out/$(basename "$t")" "$t"
    done
    # A transcript no run produces is a page showing output nothing checks.
    for t in "$out"/*.txt; do
        [ -e "$tmp/$(basename "$t")" ] || { echo "$t: no run produces it"; exit 1; }
    done
    echo "plugin examples: $n runs, output matches the published transcripts"

# Build the full published site into docs/dist/.
docs: docs-api-json docs-cli-reference
    pnpm --dir docs run build

# Start the docs dev server with hot reload (http://localhost:4321/).
# Authoring loop: edit a page under docs/src/content/docs/ and the browser updates.
# The rustdoc API reference is staged into docs/public/api/ first (built only if absent), so
# /api/ resolves. After editing Rust doc comments, run `just docs` once to refresh it.
docs-dev: docs-api-json docs-cli-reference
    pnpm --dir docs run dev

# Serve the BUILT site (http://localhost:4321/) — what `just docs` produced, rustdoc
# included. Use this to check the real output; use docs-dev to author.
docs-preview:
    pnpm --dir docs run preview

# Type-check the docs site (astro check): frontmatter schema, component props, broken slugs.
docs-check: docs-api-json docs-cli-reference docs-check-mip-options
    node --experimental-strip-types docs/plugins/starlight-rustdoc/check.ts
    pnpm --dir docs run check

# --- Build hygiene -------------------------------------------------------

# Force a rebuild of our own crates (both debug + release profiles), leaving dependencies alone.
#
# WHY: this is a targeted rebuild-forcer, not a contamination fix. Dependencies are expensive to
# rebuild and rarely the problem, so `cargo clean` on the whole target dir is the wrong hammer;
# this cleans only the `einheit` crate (the solvers and both binaries).
#
# WHEN: a solve/test behaves as though an old binary is running and you want to rule the build
# out before diagnosing further.
clean-lp:
    cargo clean -p einheit
    cargo clean -p einheit --release
    cargo clean -p einheit --profile dist
