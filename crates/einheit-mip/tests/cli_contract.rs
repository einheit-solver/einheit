//! The pinned `einheit-mip` CLI contract, exercised on the real binary (`CARGO_BIN_EXE`) — the
//! same surface QA's independent gate (`benchmarks/mip_gate.py`) parses: `status=`/`objective=`
//! always, `--stats` adds `stats.*` + a DECIMAL `fp.obj_bits`, `--solution` dumps name-keyed
//! `sol.<var>=` lines in original-model space.

use std::collections::HashMap;
use std::process::Command;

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

fn run(args: &[&str]) -> HashMap<String, String> {
    let dir = std::env::temp_dir().join(format!("einheit-mip-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.mps");
    std::fs::write(&path, TINY_MPS).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_einheit-mip"))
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
    let kv = run(&["--stats"]);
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
    // The #952 shape: the cap is a solver CONFIG PARAMETER — the binary itself reports the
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
