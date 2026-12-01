//! The pinned `einheit mip` CLI contract, exercised on the real binary (`CARGO_BIN_EXE`) — the
//! same surface QA's independent gate (the benchmark harness's MIP gate) parses: `status=`/`objective=`
//! always, `--stats` adds `stats.*` + a DECIMAL `fp.obj_bits`, `--solution` dumps name-keyed
//! `sol.<var>=` lines in original-model space.
//!
//! The instance carries a MARKER INTORG block, so it is also what's auto-detection routes to
//! the MIP engine — the `einheit` binary's own tests own that half.

#![cfg(feature = "mip")]

use std::collections::HashMap;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `einheit mip`: the MIP command line on the real binary.
fn einheit_mip() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_einheit"));
    cmd.arg("mip");
    cmd
}

/// min −3x − 2y  s.t.  3x + 4y ≤ 6,  x, y integer in [0, 1] (MARKER block + explicit UP bounds).
/// LP relaxation −4.5 (x=1, y=3/4); MIP optimum −3 at (1, 0).
const TINY_MPS: &str = "\
NAME tiny
ROWS
 N COST
 L CAP
COLUMNS
 M1 'MARKER' 'INTORG'
 X COST -3.0 CAP 3.0
 Y COST -2.0 CAP 4.0
 M2 'MARKER' 'INTEND'
RHS
 R CAP 6.0
BOUNDS
 UP B X 1.0
 UP B Y 1.0
ENDATA
";

/// Materialize the instance at a path **unique to this call**.
///
/// It used to be one shared `tiny.mps` per process, written by all four call sites below. libtest
/// runs these tests on parallel threads, so one thread's `fs::write` — truncate, then write — was
/// observable by another thread's freshly spawned `einheit` as an empty file, and the assertion
/// that fired was `out.status.success()` with `MPS parse error: empty model (no rows or columns)`
/// behind it. It only bit under load, so a single run of this binary was green and a loaded
/// `cargo test --workspace` was not: measured 2 failures in 40 loaded runs on an unmodified tree.
/// A per-call filename removes the shared mutable file rather than narrowing the window.
fn write_instance() -> std::path::PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("einheit-mip-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("tiny-{}.mps", SEQ.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&path, TINY_MPS).unwrap();
    path
}

fn run(args: &[&str]) -> HashMap<String, String> {
    let path = write_instance();

    let out = einheit_mip()
        .arg(&path)
        .args(args)
        .output()
        .expect("binary runs");
    assert!(
        out.status.success(),
        "exit failure: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// Raw stdout/stderr + success, for the cases that must assert on a REJECTION.
fn raw(args: &[&str]) -> (bool, String) {
    let path = write_instance();
    let out = einheit_mip()
        .arg(&path)
        .args(args)
        .output()
        .expect("binary runs");
    let merged = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), merged)
}

/// **`mip.branching.use` is load-bearing for gates, not ergonomics** (milp): it is the lever-OFF
/// oracle arm of the pseudocost correctness gate and the A arm of the reliability-branching
/// ABBA. Renamed, dropped, or quietly re-defaulted, both go vacuous **and print green**. So pin all
/// three of the ways it could rot:
///
/// 1. **every value is accepted** and reaches a correct optimum — the setting is not dropped;
/// 2. **an invalid value is rejected** — the setting is really read, and the flag it replaced is
///    refused with the setting named rather than swallowed into the instance path;
/// 3. **the default is `reliability`** — the carry (ADR 0141, reliability
///    branching is the default). This is the re-default
///    guard: the ABBA's A arm is the default, so a silent flip to another rule would compare that
///    rule against itself and report a beautiful 1.00×.
#[test]
fn branching_rule_setting_survives_intact() {
    // (1) every documented value accepted, each correct; only reliability solves child LPs to
    // decide (its root is fractional, so it strong-branches there). Root cuts off: the loop's
    // c-MIR cut closes this root, which would leave no branching decision to probe. Local-MIP
    // off: its point can end the search before the root branches, with the same result.
    // Coefficient strengthening off: it rewrites the capacity row to that cut, with the same
    // effect on the root.
    let mf = run(&[
        "--set",
        "mip.branching.use=most-fractional",
        "--set",
        "mip.cuts.root.enabled=false",
        "--set",
        "mip.heuristics.local_mip.enabled=false",
        "--set",
        "mip.presolve.coefficient_strengthening=false",
        "--stats",
    ]);
    let pc = run(&[
        "--set",
        "mip.branching.use=pseudocost",
        "--set",
        "mip.cuts.root.enabled=false",
        "--set",
        "mip.heuristics.local_mip.enabled=false",
        "--set",
        "mip.presolve.coefficient_strengthening=false",
        "--stats",
    ]);
    let rel = run(&[
        "--set",
        "mip.branching.use=reliability",
        "--set",
        "mip.cuts.root.enabled=false",
        "--set",
        "mip.heuristics.local_mip.enabled=false",
        "--set",
        "mip.presolve.coefficient_strengthening=false",
        "--stats",
    ]);
    for (name, kv) in [
        ("most-fractional", &mf),
        ("pseudocost", &pc),
        ("reliability", &rel),
    ] {
        assert_eq!(kv["status"], "optimal", "{name} did not prove optimality");
        let obj: f64 = kv["objective"].parse().unwrap();
        assert!((obj - (-3.0)).abs() < 1e-9, "{name}: objective = {obj}");
        let probes: u64 = kv["stats.sb_probes"].parse().unwrap();
        assert_eq!(probes > 0, name == "reliability", "{name}: {probes} probes");
    }

    // (2) the setting is genuinely read — a bad value is a loud failure, not a swallowed argument.
    for bad in ["strong", "most_fractional", ""] {
        let set = format!("mip.branching.use={bad}");
        let (ok, out) = raw(&["--set", &set]);
        assert!(!ok, "{set:?} was accepted");
        assert!(out.contains("mip.branching.use"), "{set:?}: {out}");
    }
    // The flag it replaced is refused, and the refusal names the setting.
    let (ok, out) = raw(&["--brancher", "pseudocost"]);
    assert!(
        !ok && out.contains("--set mip.branching.use="),
        "--brancher: {out}"
    );

    // (3) the DEFAULT is reliability (the carry) — the re-default guard. Only reliability
    // strong-branches, so equal probe counts tell it from the other two. One racer on both
    // sides, so the two runs walk the same tree.
    let dflt = run(&["--stats", "--set", "mip.workers=1"]);
    let rel = run(&[
        "--set",
        "mip.branching.use=reliability",
        "--stats",
        "--set",
        "mip.workers=1",
    ]);
    assert_eq!(
        dflt["fp.obj_bits"], rel["fp.obj_bits"],
        "the default no longer matches mip.branching.use=reliability"
    );
    assert_eq!(
        dflt["stats.sb_probes"], rel["stats.sb_probes"],
        "the default strong-branches differently from mip.branching.use=reliability"
    );
    assert_eq!(
        dflt["stats.nodes"], rel["stats.nodes"],
        "the default explores a different tree than mip.branching.use=reliability — the carry \
         default may have been silently flipped, which would make an ABBA compare an arm to itself"
    );
}

#[test]
fn always_prints_status_and_objective() {
    let kv = run(&[]);
    assert_eq!(kv["status"], "optimal");
    let obj: f64 = kv["objective"].parse().unwrap();
    assert!((obj - (-3.0)).abs() < 1e-9, "objective = {obj}");
    // Without the flags, neither stats.* nor sol.* may appear.
    assert!(!kv.keys().any(|k| k.starts_with("stats.")));
    assert!(!kv.keys().any(|k| k.starts_with("sol.")));
}

#[test]
fn stats_block_carries_decimal_obj_bits() {
    // Local-MIP off: with its point the cutoff probe can prove this model before the root LP
    // ends, and the test reads a search that solved its root.
    let kv = run(&["--stats", "--set", "mip.heuristics.local_mip.enabled=false"]);
    // fp.obj_bits is DECIMAL (the LP-binary convention) and must round-trip to the objective.
    let bits: u64 = kv["fp.obj_bits"].parse().expect("decimal u64");
    let obj: f64 = kv["objective"].parse().unwrap();
    assert_eq!(f64::from_bits(bits), obj);
    assert!(kv["stats.nodes"].parse::<u64>().unwrap() >= 1);
    let gap: f64 = kv["stats.gap"].parse().unwrap();
    assert_eq!(gap, 0.0, "gap is exactly 0 on optimal");
    let dual: f64 = kv["stats.dual_bound"].parse().unwrap();
    assert!((dual - obj).abs() < 1e-9);
    assert!(kv.contains_key("stats.wall_secs") && kv.contains_key("stats.lp_iters"));
}

#[test]
fn solution_lines_are_name_keyed_original_space() {
    let kv = run(&["--solution"]);
    // Name-keyed (the MPS column names, not indices), integer values snapped exactly.
    assert_eq!(kv["sol.X"], "1");
    assert_eq!(kv["sol.Y"], "0");
}

#[test]
fn time_limit_flag_reaches_the_solver_config() {
    // The shape: the cap is a solver CONFIG PARAMETER — the binary itself reports the
    // budget stop as a status token, no external process kill involved.
    let kv = run(&["--time-limit", "0.000000001"]);
    assert!(
        kv["status"] == "timelimit" || kv["status"] == "optimal",
        "unexpected status {}",
        kv["status"]
    );
    // On this instance the root LP is microseconds; whichever way the race with the clock goes,
    // the answer is never wrong: an optimal claim must carry the true optimum.
    if kv["status"] == "optimal" {
        let obj: f64 = kv["objective"].parse().unwrap();
        assert!((obj - (-3.0)).abs() < 1e-9);
    }
}

#[test]
fn mip_gap_flag_reaches_the_solver_and_reports_gaplimit_honestly() {
    // the gap limit is a native solver config. On this instance the exact proof must
    // branch past an incumbent-with-open-bound state, so a 50% gap stops there; either way the
    // answer is never wrong and a gaplimit status carries a within-limit residual gap.
    let kv = run(&["--mip-gap", "0.5", "--stats"]);
    assert!(
        kv["status"] == "gaplimit" || kv["status"] == "optimal",
        "unexpected status {}",
        kv["status"]
    );
    let obj: f64 = kv["objective"].parse().unwrap();
    // Minimize: the incumbent may sit within the band ABOVE the optimum −3, never below it.
    assert!(obj >= -3.0 - 1e-9, "impossible: beats the optimum ({obj})");
    assert!(
        obj <= -3.0 + 0.5 * 3.0 + 1e-9,
        "outside the 50% band ({obj})"
    );
    if kv["status"] == "gaplimit" {
        let gap: f64 = kv["stats.gap"].parse().unwrap();
        assert!(gap > 0.0 && gap <= 0.5 + 1e-12, "dishonest gap {gap}");
    }
}

#[test]
fn stats_block_carries_the_node_stream_dse_counters() {
    // the narrow-reopt routing bar's non-vacuity observables are part of the pinned
    // contract — both keys present and consistent (batched is a share of the total).
    let kv = run(&["--stats"]);
    let total: u64 = kv["stats.lp_dse_recomputes"].parse().expect("u64");
    let batched: u64 = kv["stats.lp_dse_batched_recomputes"].parse().expect("u64");
    assert!(batched <= total, "batched {batched} exceeds total {total}");
}

#[test]
fn dse_reopt_bar_setting_is_parsed_not_swallowed() {
    // The lever-gate wiring rule: a valid value accepted, a missing/invalid one REJECTED —
    // proving the setting is genuinely read (a renamed/dropped one fails quietly otherwise).
    let kv = run(&["--set", "mip.lp.node.dse_per_row_below=600", "--stats"]);
    assert_eq!(kv["status"], "optimal");
    let obj: f64 = kv["objective"].parse().unwrap();
    assert!((obj - (-3.0)).abs() < 1e-9, "routing changed the answer");

    let path = write_instance();
    for bad in [
        &["--set", "mip.lp.node.dse_per_row_below="][..],
        &["--set", "mip.lp.node.dse_per_row_below=0"][..],
        &["--set", "mip.lp.node.dse_per_row_below=abc"][..],
    ] {
        let out = einheit_mip()
            .arg(&path)
            .args(bad)
            .output()
            .expect("binary runs");
        assert!(!out.status.success(), "{bad:?} must be rejected");
    }
}

#[test]
fn mip_gap_flag_rejects_out_of_range_values() {
    let path = write_instance();
    for bad in ["1.5", "-0.1", "1.0", "nan"] {
        let out = einheit_mip()
            .arg(&path)
            .args(["--mip-gap", bad])
            .output()
            .expect("binary runs");
        assert!(!out.status.success(), "--mip-gap {bad} must be rejected");
    }
}

/// `--mps-format` reaches the parser rather than being accepted and ignored.
///
/// This pair used to live in the umbrella's `mps_format_cli.rs`, which looped over both
/// subcommands. The MIP arm moved here with the engine — dropping it would have quietly retired
/// the only check that this binary parses the flag at all.
///
/// The threading half is what makes this more than a smoke test, and it works because the shared
/// fixture is FREE-format: `free` and `auto` read it, and `fixed` must fail *in the parser*. If
/// all three succeeded, the value would be reaching nothing. (A first draft of this test asserted
/// all three succeed and was wrong — the failure it produced is the signal, not a defect.)
#[test]
fn mps_format_is_parsed_not_swallowed() {
    let path = write_instance();

    let attempt = |value: &str| {
        einheit_mip()
            .arg(&path)
            .args(["--mps-format", value])
            .output()
            .expect("binary runs")
    };

    for value in ["free", "auto"] {
        let out = attempt(value);
        assert!(
            out.status.success(),
            "--mps-format {value} should read the free-format fixture: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // `fixed` on a free-format model must fail, and fail as a PARSE — not as an unknown flag.
    let fixed = attempt("fixed");
    assert!(
        !fixed.status.success(),
        "--mps-format fixed must fail on a free-format instance — succeeding means the value \
         never reached the parser"
    );
    let stderr = String::from_utf8_lossy(&fixed.stderr).into_owned();
    assert!(
        !stderr.contains("unknown flag"),
        "the failure must be the parse, not the flag: {stderr}"
    );

    // An invalid value is rejected by name, proving the flag itself was recognized.
    let bad = attempt("loose");
    assert!(
        !bad.status.success(),
        "an invalid --mps-format must be rejected — accepting it means it was swallowed"
    );
    let stderr = String::from_utf8_lossy(&bad.stderr).into_owned();
    assert!(
        stderr.contains("free|fixed|auto"),
        "the rejection names the valid values, proving the flag was recognized rather than \
         treated as an unknown argument: {stderr}"
    );
}

/// `--workers auto` (or `mip.workers=auto`) runs one thread per physical core the process may run
/// on, and says so on `stats.racers` and `stats.heur_worker` (a heuristics worker takes one racer's
/// thread); a count is taken as given; zero and junk are refused.
#[test]
fn workers_option_and_setting_take_a_count_or_auto() {
    let threads = |out: &std::collections::HashMap<String, String>| {
        let racers: usize = out["stats.racers"].parse().unwrap();
        racers + usize::from(out["stats.heur_worker"] == "on")
    };
    let auto = run(&["--workers", "auto", "--stats"]);
    assert_eq!(auto["status"], "optimal");
    assert_eq!(
        threads(&auto),
        einheit::mip::physical_cores(),
        "auto must run the physical-core count"
    );
    let three = run(&["--workers", "3", "--stats"]);
    assert_eq!(threads(&three), 3);
    assert_eq!(three["objective"], auto["objective"]);
    for bad in ["0", "many"] {
        let set = format!("mip.workers={bad}");
        let (ok, text) = raw(&["--set", &set]);
        assert!(!ok, "{set} must be refused, got: {text}");
        let (ok, text) = raw(&["--workers", bad]);
        assert!(!ok, "--workers {bad} must be refused, got: {text}");
    }
}

/// `mip.cuts.root.enabled` reaches the solver: on the tiny instance the c-MIR cut `x + y ≤ 1`
/// (divisor 4 on the complemented capacity row) closes the root to the optimum, and `--stats`
/// reports the loop. `on` runs the loop as `true` does; with `false` it does not run and the two
/// root bounds agree. Coefficient strengthening is off in every run: it rewrites the capacity row
/// to that cut before the root LP, which leaves the loop nothing to close.
#[test]
fn root_cuts_setting_runs_the_loop_and_reports_it() {
    let word = run(&[
        "--set",
        "mip.cuts.root.enabled=on",
        "--set",
        "mip.presolve.coefficient_strengthening=false",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    let on = run(&[
        "--set",
        "mip.cuts.root.enabled=true",
        "--set",
        "mip.presolve.coefficient_strengthening=false",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    assert_eq!(word["stats.root_cut_bound"], on["stats.root_cut_bound"]);
    assert_eq!(word["stats.root_cuts"], on["stats.root_cuts"]);
    assert_eq!(on["status"], "optimal");
    let obj: f64 = on["objective"].parse().unwrap();
    assert!((obj - (-3.0)).abs() < 1e-9, "objective = {obj}");
    let lp_bound: f64 = on["stats.root_lp_bound"].parse().unwrap();
    let cut_bound: f64 = on["stats.root_cut_bound"].parse().unwrap();
    assert!((lp_bound - (-4.5)).abs() < 1e-9, "root LP bound {lp_bound}");
    assert!(
        (cut_bound - (-3.0)).abs() < 1e-9,
        "root cut bound {cut_bound}"
    );
    assert!(on["stats.root_cuts"].parse::<u64>().unwrap() >= 1);
    assert!(on["stats.root_cut_rounds"].parse::<u32>().unwrap() >= 1);
    assert_eq!(on["stats.nodes"], "1", "the closed root needs no branching");

    let off = run(&[
        "--set",
        "mip.cuts.root.enabled=false",
        "--set",
        "mip.presolve.coefficient_strengthening=false",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    assert_eq!(off["stats.root_cut_rounds"], "0");
    assert_eq!(off["stats.root_cuts"], "0");
    assert_eq!(off["stats.root_lp_bound"], off["stats.root_cut_bound"]);
}

/// The root cut loop's stop rules reach the loop: with the round cap at 0 the loop keeps no cut
/// on the tiny instance it otherwise closes in one round, and a value no rule can take is
/// refused rather than swallowed.
#[test]
fn root_cut_stop_settings_reach_the_loop() {
    // Presolve off: it closes the tiny instance before the root LP the loop works on.
    // Coefficient strengthening off for the same reason.
    let capped = run(&[
        "--set",
        "mip.presolve.enabled=false",
        "--set",
        "mip.presolve.coefficient_strengthening=false",
        "--set",
        "mip.cuts.root.enabled=true",
        "--set",
        "mip.cuts.root.rounds=0",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    assert_eq!(capped["status"], "optimal");
    assert_eq!(capped["stats.root_cut_rounds"], "0");
    assert_eq!(
        capped["stats.root_lp_bound"],
        capped["stats.root_cut_bound"]
    );
    let open = run(&[
        "--set",
        "mip.presolve.enabled=false",
        "--set",
        "mip.presolve.coefficient_strengthening=false",
        "--set",
        "mip.cuts.root.enabled=true",
        "--set",
        "mip.cuts.root.pool_share=inf",
        "--set",
        "mip.cuts.root.effort_factor=100",
        "--set",
        "mip.cuts.root.floor_secs=1",
        "--set",
        "mip.cuts.root.time_share=0.5",
        "--set",
        "mip.cuts.root.tailoff=0",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    assert_eq!(open["status"], "optimal");
    assert!(open["stats.root_cut_rounds"].parse::<u32>().unwrap() >= 1);
    for bad in [
        ["--set", "mip.cuts.root.rounds=-1"],
        ["--set", "mip.cuts.root.tailoff=-0.1"],
        ["--set", "mip.cuts.root.effort_factor=inf"],
        ["--set", "mip.cuts.root.floor_secs=x"],
    ] {
        let (ok, text) = raw(&bad);
        assert!(!ok, "{bad:?} must be refused, got: {text}");
    }
}

/// `mip.cuts.cmir.f0_max` reaches the root loop's c-MIR limit and `--stats` reports it; a value outside
/// `(0.5, 1)` or junk is refused.
#[test]
fn cmir_f0_max_setting_reaches_the_options_and_is_reported() {
    let shipped = run(&[
        "--set",
        "mip.cuts.root.enabled=true",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    let lowered = run(&[
        "--set",
        "mip.cuts.root.enabled=true",
        "--set",
        "mip.cuts.cmir.f0_max=0.99",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    assert_eq!(lowered["stats.cmir_f0_max"], "0.99");
    assert_eq!(lowered["objective"], shipped["objective"]);
    for bad in ["1", "0.4", "high"] {
        let set = format!("mip.cuts.cmir.f0_max={bad}");
        let (ok, text) = raw(&["--set", &set]);
        assert!(!ok, "{set} must be refused, got: {text}");
    }
}

/// `mip.cuts.aggregation.rules` reaches the options and `--stats` reports it: `nearest` and `signed`
/// as asked, the same optimum either way, anything else refused.
#[test]
fn cut_aggregation_rules_setting_reaches_the_options_and_is_reported() {
    let nearest = run(&[
        "--set",
        "mip.cuts.root.enabled=true",
        "--set",
        "mip.cuts.aggregation.rules=nearest",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    assert_eq!(nearest["stats.aggregation_rules"], "nearest");
    let signed = run(&[
        "--set",
        "mip.cuts.root.enabled=true",
        "--set",
        "mip.cuts.aggregation.rules=signed",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    assert_eq!(signed["stats.aggregation_rules"], "signed");
    assert_eq!(signed["objective"], nearest["objective"]);
    for bad in ["sign", "on", ""] {
        let set = format!("mip.cuts.aggregation.rules={bad}");
        let (ok, text) = raw(&["--set", &set]);
        assert!(!ok, "{set} must be refused, got: {text}");
    }
}

/// `mip.presolve.enabled=on` runs the search on the presolved model and reports it; `off` searches
/// the original; `default` is what an unset setting does; anything else is refused. The optimum and the
/// name-keyed point do not change.
#[test]
fn presolve_setting_reaches_the_search_and_reports_it() {
    let on = run(&[
        "--set",
        "mip.presolve.enabled=true",
        "--set",
        "mip.workers=1",
        "--stats",
        "--solution",
    ]);
    assert_eq!(on["status"], "optimal");
    let obj: f64 = on["objective"].parse().unwrap();
    assert!((obj - (-3.0)).abs() < 1e-9, "objective = {obj}");
    assert_eq!(on["stats.presolve"], "on");
    assert!(on["stats.presolve_rows"].starts_with("1>"));
    assert!(on["stats.presolve_cols"].starts_with("2>"));
    assert_eq!(on["stats.postsolve_rejects"], "0");
    assert_eq!(on["sol.X"], "1");
    let off = run(&[
        "--set",
        "mip.presolve.enabled=false",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    assert_eq!(off["stats.presolve"], "off");
    assert!(!off.contains_key("stats.presolve_rows"));
    assert_eq!(off["objective"], on["objective"]);
    // `default` is the unset behaviour, whichever way the default points.
    let named = run(&[
        "--set",
        "mip.presolve.enabled=default",
        "--set",
        "mip.workers=1",
        "--stats",
    ]);
    let unset = run(&["--set", "mip.workers=1", "--stats"]);
    assert_eq!(named["stats.presolve"], unset["stats.presolve"]);
    assert_eq!(
        named.get("stats.presolve_rows"),
        unset.get("stats.presolve_rows")
    );
    assert_eq!(named["objective"], on["objective"]);
    assert_eq!(unset["objective"], on["objective"]);
    let (ok, out) = raw(&["--set", "mip.presolve.enabled=sometimes"]);
    assert!(!ok, "mip.presolve.enabled=sometimes must be refused: {out}");
}

/// `--memory-limit` reaches the search, and a search at its limit stops with the `memlimit` token
/// and its stats rather than failing an allocation.
#[test]
fn memory_limit_flag_stops_with_memlimit_and_reports_the_limit() {
    if !cfg!(target_os = "linux") {
        return; // usage is read from /proc; elsewhere no limit is known
    }
    // 1 MiB of resident memory: any process is past it, so the first reading stops the search
    // (the root is fractional, so there is a node loop to read in). Cutoff probing off: its probes
    // prove the root walk's point optimal before the node loop starts.
    let kv = run(&[
        "--memory-limit",
        "1",
        "--set",
        "mip.workers=1",
        "--set",
        "mip.probing.cutoff=false",
        // No restart: the restarted model can close at its root, before a node loop reads memory.
        "--set",
        "mip.restart.enabled=false",
        "--stats",
    ]);
    assert_eq!(kv["status"], "memlimit");
    assert_eq!(kv["stats.memory_limit_mib"], "1");
    // Without the flag, the system's limit applies and the instance solves.
    let kv = run(&["--stats"]);
    assert_eq!(kv["status"], "optimal");
    let mib: u64 = kv["stats.memory_limit_mib"].parse().unwrap();
    assert!(mib > 1, "physical memory is known: {mib} MiB");
}

#[test]
fn memory_limit_flag_rejects_a_non_count() {
    for bad in ["0", "-1", "1.5", "lots"] {
        let (ok, out) = raw(&["--memory-limit", bad]);
        assert!(!ok, "--memory-limit {bad} must be rejected: {out}");
        assert!(out.contains("--memory-limit"), "{out}");
    }
}

/// The settings tree selects the search's components by name, and refuses before the model is
/// read: an unknown name, an unknown setting, and a setting of a component its strategy does not
/// select. The model path here does not exist, so a refusal that came after reading would say so.
#[test]
fn the_settings_tree_refuses_before_the_model_is_read() {
    let missing = std::env::temp_dir().join("einheit-mip-no-such-model.mps");
    let refuse = |args: &[&str]| {
        let out = einheit_mip()
            .arg(&missing)
            .args(args)
            .output()
            .expect("binary runs");
        assert!(!out.status.success(), "{args:?} was accepted");
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            !err.contains("cannot read"),
            "{args:?} read the model first: {err}"
        );
        err
    };
    let err = refuse(&["--set", "mip.branching.use=strong"]);
    assert!(
        err.contains("`mip.branching.use`") && err.contains("reliability"),
        "{err}"
    );
    let err = refuse(&["--set", "mip.lazy.acme.subtours.enabled=true"]);
    assert!(err.contains("`mip.lazy`"), "{err}");
    let err = refuse(&["--set", "mip.cuts.acme.nope.enabled=true"]);
    assert!(err.contains("`mip.cuts`"), "{err}");
    // A multi-select strategy's list is gone, and its refusal names the switches.
    let err = refuse(&["--set", "mip.heuristics.use=pump"]);
    assert!(err.contains("each component has its own switch"), "{err}");
    let err = refuse(&["--set", "mip.branching.reliability.nope=1"]);
    assert!(err.contains("nope"), "{err}");
    // The statistics table is the strategy's, read by the selected rule.
    let err = refuse(&["--set", "mip.branching.pseudocost.table=racer"]);
    assert!(err.contains("is now `mip.branching.table`"), "{err}");
    let err = refuse(&[
        "--set",
        "mip.branching.use=most-fractional",
        "--set",
        "mip.branching.table=racer",
    ]);
    assert!(err.contains("keeps a statistics table"), "{err}");
    let err = refuse(&["--set", "mip.nodes.use=x"]);
    assert!(err.contains("unknown setting"), "{err}");
    let err = refuse(&["--plugin", "/no/such/plugin.dylib"]);
    assert!(err.contains("could not be loaded"), "{err}");
}

/// A file sets what `--set` does, and a set separator list decides the separators.
#[test]
fn a_settings_file_selects_what_set_selects() {
    let by_tree = run(&[
        "--set",
        "mip.branching.use=pseudocost",
        "--set",
        "mip.workers=1",
        "--set",
        "mip.lp.root.use=dual",
        "--stats",
    ]);
    assert_eq!(by_tree["stats.sb_probes"], "0");
    let racer = run(&[
        "--set",
        "mip.branching.use=pseudocost",
        "--set",
        "mip.branching.table=racer",
        "--stats",
    ]);
    assert_eq!(racer["stats.pseudocost_table"], "racer");

    let dir = std::env::temp_dir().join(format!("einheit-mip-config-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("mip.toml");
    std::fs::write(
        &file,
        "[mip.branching]\nuse = \"pseudocost\"\ntable = \"racer\"\n",
    )
    .unwrap();
    let from_file = run(&["--config", file.to_str().unwrap(), "--stats"]);
    assert_eq!(from_file["stats.pseudocost_table"], "racer");
    assert_eq!(from_file["stats.sb_probes"], "0");
    std::fs::remove_dir_all(&dir).ok();

    // No separator at all: the root cut loop finds nothing to add.
    let none = run(&[
        "--set",
        "mip.cuts.cmir.enabled=false",
        "--set",
        "mip.cuts.aggregation.enabled=false",
        "--set",
        "mip.cuts.gmi.enabled=false",
        "--stats",
    ]);
    assert_eq!(none["stats.root_cuts"], "0");
}

/// `--racers` and `--heuristic-workers` split the workers: given together they set the workers,
/// and a split that does not add up, or jumpers that would leave no racer on the tree, is refused
/// before the search starts, naming the values.
#[test]
fn the_thread_options_must_add_up() {
    let threads = |out: &std::collections::HashMap<String, String>| {
        let racers: usize = out["stats.racers"].parse().unwrap();
        racers + usize::from(out["stats.heur_worker"] == "on")
    };
    let split = run(&["--racers", "2", "--heuristic-workers", "1", "--stats"]);
    assert_eq!(split["status"], "optimal");
    assert_eq!(
        threads(&split),
        3,
        "two racers and one heuristic worker are three workers"
    );
    let share = run(&["--workers", "4", "--racers", "0.75", "--stats"]);
    assert_eq!(threads(&share), 4);
    for (args, why) in [
        (
            &[
                "--workers",
                "8",
                "--racers",
                "6",
                "--heuristic-workers",
                "3",
            ][..],
            "6 racers and 3 heuristic workers do not sum to the 8 workers",
        ),
        (
            &["--workers", "4", "--racers", "5"][..],
            "5 racers is more than the 4 workers",
        ),
        (
            &["--workers", "4", "--jumpers", "3"][..],
            "3 jumpers leave none of the 3 racers on the tree",
        ),
        (
            &["--racers", "0.5", "--heuristic-workers", "0.25"][..],
            "must sum to 1",
        ),
    ] {
        let (ok, text) = raw(args);
        assert!(!ok, "{args:?} must be refused, got: {text}");
        assert!(text.contains(why), "{args:?}: {text}");
    }
}
