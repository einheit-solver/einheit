#!/usr/bin/env bash
# Build every gated measurement feature, and prove the gates actually gate.
#
# WHY THIS EXISTS
# ---------------
# `stats` is the feature the project's instrumentation-gating convention: pure-measurement counters and profiling must compile out of a default release build entirely (zero cost when off, not merely a cheap branch) — gate the scan itself, not just the increment. designates for all new pure-measurement instrumentation, and it
# silently stopped compiling on `main`: the presolve-infeasible `Solution { … }` literal was
# duplicated between the library and the CLI, the library's copy gained each new `stats`-gated field
# and the CLI's did not. Nothing in CI or prek ever compiled a gated feature, so the rot was invisible
# until someone tried to add a counter and hit an unrelated-looking error in `cli/lp.rs`. Every other
# feature here sits in exactly the same position.
#
# A second, quieter failure motivated the non-vacuity half. A probe was built with
# `--features einheit-lp/stats` — which enables the *library's* feature but NOT the `einheit` crate's
# own, so every `#[cfg(feature = "stats")]` block in `cli/lp.rs` compiled out and the binary printed no
# stats at all. The build succeeded; the measurement round-trip was wasted. The correct form is
# `--features stats`, forwarded by `einheit` to `einheit-lp`. Asserting that the correct form really
# produces the output — and that a default build really does not — pins that ground truth, so a session
# that sees no output knows the flag shape was wrong rather than doubting the code.
#
# WHAT IT CHECKS
# --------------
#   Phase 1 — every feature COMPILES, each on its own: `cargo check -p einheit --all-targets
#             --features <f>`. `--all-targets` because gated code lives in tests and bins too (the
#             rot was in a bin). Per-feature rather than all-at-once so the error names the
#             feature. Every failure is collected; the run does not stop at the first.
#   Phase 2 — every feature with a distinguishable printed observable is NON-VACUOUS: its marker
#             appears in a binary built with all features on, and is ABSENT from a default build.
#             The absence half mechanizes the project's instrumentation-gating convention: pure-measurement counters and profiling must compile out of a default release build entirely (zero cost when off, not merely a cheap branch) — gate the scan itself, not just the increment. §"Instrumentation must compile out of release"
#             for these features — the bar is zero cycles when off, and a string that is not in the
#             binary cannot cost cycles.
#
# Some features are compile-checked only, and cannot be covered by phase 2:
#   * `solve-fma-count` — exposes an API (`SparseLu::fma_count`), printing nothing, so there is no
#     string to look for.
#   * `solve-bench`     — exposes an API (`SparseLu::ftran_col_forced`) for `solve_bench`, printing
#     nothing, so there is no string to look for.
#   * `lane2-profile`   — shares its output line with `ftran-profile`
#     (`#[cfg(any(feature = "ftran-profile", feature = "lane2-profile"))]`), so a marker found in the
#     all-features binary does not attribute to it. Its compile is checked; its wiring is not.
#   * `hoist-probe`     — its number rides `iter-profile`'s existing `invert` line as one more
#     `key=value` pair, and the key is printed either way (`0` when the probe is not built), so no
#     string appears or disappears with it. Compile-checked only; its non-vacuity is the `0` — a
#     `hoist_scalar=0` in a run that reports `alloc_scalar>0` means the probe was not built.
#
# NOT MIRRORED IN PREK, deliberately. Eleven `cargo check`s plus two link steps is minutes, not
# seconds — the same reason the heavy test jobs are CI-only (`ci-workflows` §"Mirror the fast ones").
# Run it locally through pueue when you touch gated code: `just gated-features` (see the justfile),
# never bare — it recompiles the workspace and would contaminate a teammate's timing run.
#
# Phase 2 builds are DEBUG on purpose: they never write `target/release/`, which is the slot
# teammates copy timing binaries out of.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 64

# Every gated measurement feature the `einheit` crate forwards. Keep in sync with the `[features]`
# tables in `crates/einheit/Cargo.toml`, `crates/einheit-lp/Cargo.toml` and
# `crates/einheit-mip/Cargo.toml` (whose `stats` the umbrella's `stats` forwards beside
# einheit-lp's); phase 0 below fails if they drift apart or if this list falls behind.
FEATURES=(
  btran-profile
  dse-trip-probe
  dual-residual-probe
  ftran-profile
  hoist-probe
  ipm-trace
  iter-profile
  lane2-profile
  phase1-probe
  presolve-profile
  solve-bench
  solve-fma-count
  stats
  ustruct-probe
  wide-bump-probe
)

# Features the manifests declare that are NOT measurement gates, so phase 0 does not ask for them
# in FEATURES. `cli` builds the `einheit` binary and its argument parser (on by default, off for a
# library user); `default` is the list that turns it on; `mip` adds the MILP engine (einheit-mip,
# `einheit::mip` and the CLI's branch and bound, on by default); `form` adds the einheit_form
# modeling layer (`einheit::form` and `einheit form`, on by default); `tracing` adds the built-in
# `einheit.tracing` observer. Named one by one: a new feature still has to be classified here or in FEATURES, or
# phase 0 fails.
NOT_GATES=(
  cli
  default
  form
  mip
  tracing
)

# `feature=marker` — a string the feature's output contains, present in the binary ONLY when the
# feature is on. Verified both ways by phase 2, so a wrong marker fails loudly rather than passing
# vacuously.
MARKERS=(
  "btran-profile=K_HYPER_BTRAN"
  "dse-trip-probe=dse-trip-probe trip"
  "dual-residual-probe=dual.residual iter="
  "ftran-profile=ftran-profile: dse_recompute_nanos="
  "ipm-trace=ipm-trace: iterate "
  "iter-profile=iter-profile: "
  "phase1-probe=phase1-probe entry: fixed "
  "presolve-profile=presolve-profile: runs="
  "stats=stats.validation_btran_count="
  "stats=stats.fixprop_lp_iters="
  "ustruct-probe=ustruct-probe: leg="
  "wide-bump-probe=wide-bump-probe: guard_mult="
)

FAIL=0
note() { printf '%s\n' "$*"; }

# ---------------------------------------------------------------- phase 0: the list is complete
note "===== phase 0: FEATURES matches the manifests ====="
# Read the `[features]` tables with awk, not Python's `tomllib`: the self-hosted runners' `python3`
# predates 3.11, so `import tomllib` is a `ModuleNotFoundError` there while working fine locally —
# a check that only fails on one of the two machines it runs on. The tables are flat
# `name = [...]` / `name = []` lines, so no TOML parser is needed.
# `einheit` forwards each `einheit-lp` measurement feature under the same name; anything only the
# library declares cannot be selected on the binary at all, which is its own bug — hence the union.
manifest_features() {
  awk '
    /^\[features\]/ { inside = 1; next }
    /^\[/           { inside = 0 }
    inside && /^[A-Za-z0-9_-]+[[:space:]]*=/ { sub(/[[:space:]]*=.*/, ""); print }
  ' "$1"
}
MANIFEST_FEATURES=$(
  { manifest_features crates/einheit/Cargo.toml
    manifest_features crates/einheit-lp/Cargo.toml
    manifest_features crates/einheit-mip/Cargo.toml
  } | sort -u | grep -vxF -f <(printf '%s\n' "${NOT_GATES[@]}")
)
if [ -z "$MANIFEST_FEATURES" ]; then
  note "FATAL: could not read the manifests"
  exit 65
fi
DECLARED=$(printf '%s\n' "${FEATURES[@]}" | sort)
if [ "$MANIFEST_FEATURES" != "$DECLARED" ]; then
  note "RED: this script's FEATURES list has drifted from the manifests."
  note "--- manifests ---"; printf '%s\n' "$MANIFEST_FEATURES"
  note "--- this script ---"; printf '%s\n' "$DECLARED"
  note "Add the new feature to FEATURES (and to MARKERS if it prints anything)."
  FAIL=1
else
  note "ok: ${#FEATURES[@]} features, list matches"
fi

# ---------------------------------------------------------------- phase 1: each feature compiles
note "===== phase 1: each gated feature compiles ====="
BROKEN=()
for f in "${FEATURES[@]}"; do
  if cargo check -p einheit --all-targets --features "$f" > "/tmp/gated-$f.log" 2>&1; then
    note "ok   $f"
  else
    note "RED  $f"
    tail -25 "/tmp/gated-$f.log"
    BROKEN+=("$f")
    FAIL=1
  fi
done
[ ${#BROKEN[@]} -gt 0 ] && note "features that do NOT compile: ${BROKEN[*]}"

# ---------------------------------------------------------------- phase 2: the gates gate
note "===== phase 2: markers present with the features on, absent by default ====="
ALL=$(IFS=,; echo "${FEATURES[*]}")
if ! cargo build -p einheit --features "$ALL" > /tmp/gated-build-all.log 2>&1; then
  note "RED: the all-features build failed (a pair of features may conflict)"
  tail -30 /tmp/gated-build-all.log
  FAIL=1
else
  cp "${CARGO_TARGET_DIR:-target}/debug/einheit" /tmp/einheit-gated-all || exit 66
  if ! cargo build -p einheit > /tmp/gated-build-default.log 2>&1; then
    note "RED: the default build failed"
    tail -30 /tmp/gated-build-default.log
    FAIL=1
  else
    cp "${CARGO_TARGET_DIR:-target}/debug/einheit" /tmp/einheit-gated-default || exit 67
    strings /tmp/einheit-gated-all > /tmp/gated-strings-all.txt
    strings /tmp/einheit-gated-default > /tmp/gated-strings-default.txt
    for entry in "${MARKERS[@]}"; do
      f="${entry%%=*}"; marker="${entry#*=}"
      # `grep -F` on a FILE, never on a pipe: `grep -q` on a producer exits at the first match and
      # SIGPIPEs the producer, which `pipefail` then reports as a failed pipeline — a guard that
      # fires on success (the `pueue` skill's pitfall table).
      if grep -qF -- "$marker" /tmp/gated-strings-all.txt; then
        note "ok   $f present with the feature on"
      else
        note "RED  $f marker MISSING from the all-features binary: '$marker'"
        note "     either the feature stopped emitting it, or this marker string is stale."
        FAIL=1
      fi
      if grep -qF -- "$marker" /tmp/gated-strings-default.txt; then
        note "RED  $f marker PRESENT in a DEFAULT build: '$marker'"
        note "     the instrumentation is not gated — the project's instrumentation-gating convention: pure-measurement counters and profiling must compile out of a default release build entirely (zero cost when off, not merely a cheap branch) — gate the scan itself, not just the increment. requires it compile out."
        FAIL=1
      else
        note "ok   $f absent by default"
      fi
    done
  fi
fi

note "===== gated-features FAIL=$FAIL ====="
exit "$FAIL"
