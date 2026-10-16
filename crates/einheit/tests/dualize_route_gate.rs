//! The dualize route's plumbing gate — the instance-adaptive form choice.
//!
//! What this gate is for. The route changes which *form* the solve runs on and must not change
//! the answer; an unarmed solve records no route at all; an explicit `lp.simplex.dualize` pin stands the
//! route down; and while the tree is the pre-fit placeholder the CLI refuses to arm it, so a
//! placeholder can never be mistaken for a decision. With the tree fitted, a tall probe (a
//! road-attribute regression at the forge's sprint rung, inside the fitted leaf's support box)
//! routes `dual` at the direct
//! optimum and a square one routes `primal`.

use std::path::PathBuf;
use std::process::Command;

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("einheit-lp");
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

fn run_lp(fixture: &str, args: &[&str]) -> (String, String, bool) {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp")
        .arg(fixture_path(fixture))
        .arg("--stats")
        .arg("--set")
        .arg("lp.simplex.presolve.mode=on");
    for a in args {
        cmd.arg(a);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"));
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.success(),
    )
}

#[test]
fn the_route_is_off_by_default_and_records_nothing() {
    let (out, err, ok) = run_lp("afiro.mps", &[]);
    assert!(ok, "{err}");
    assert!(
        !out.contains("stats.adaptive.dualize="),
        "an unarmed solve printed a route:\n{out}"
    );
    assert!(out.contains("stats.dualized=0"));
}

#[test]
fn the_explicit_off_arm_records_nothing() {
    let (out, err, ok) = run_lp("afiro.mps", &["--set", "lp.simplex.adaptive.dualize=false"]);
    assert!(ok, "{err}");
    assert!(!out.contains("stats.adaptive.dualize="), "{out}");
}

#[test]
fn arming_the_route_on_the_placeholder_tree_is_refused() {
    if einheit_lp::adaptive::instance::DUALIZE_FITTED {
        return; // the fitted-tree assertions replace this one
    }
    let (_, err, ok) = run_lp("afiro.mps", &["--set", "lp.simplex.adaptive.dualize=true"]);
    assert!(!ok, "the placeholder tree must not be armable");
    assert!(err.contains("pre-fit placeholder"), "{err}");
}

#[test]
fn an_explicit_dualize_pin_stands_the_route_down() {
    // `lp.simplex.dualize = "on"` with the route asked for: the pin wins, the solve runs on the dual, and no
    // route decision is recorded (Some(false) is an explicit stand-down, not a route).
    let (out, err, ok) = run_lp(
        "afiro.mps",
        &[
            "--set",
            "lp.simplex.adaptive.dualize=true",
            "--set",
            "lp.simplex.dualize=on",
        ],
    );
    assert!(ok, "{err}");
    assert!(out.contains("stats.dualized=1"), "{out}");
    assert!(!out.contains("stats.adaptive.dualize="), "{out}");
}

#[test]
fn a_dive_never_runs_on_the_dual_form() {
    // `--dive` needs a node file; an empty one is enough to reach the guard, which fires before
    // the file is read. The pin is refused; the route stands down silently (no route printed).
    let dir =
        std::env::temp_dir().join(format!("einheit-dualize-route-gate-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let nodes = dir.join("nodes.txt");
    std::fs::write(&nodes, "").expect("write nodes");
    let nodes_arg = nodes.to_string_lossy().into_owned();
    let (_, err, ok) = run_lp(
        "afiro.mps",
        &[
            "--set",
            "lp.simplex.presolve.mode=off",
            "--dive",
            &nodes_arg,
            "--set",
            "lp.simplex.dualize=on",
        ],
    );
    assert!(!ok, "a dualized root cannot feed a dive");
    assert!(err.contains("cannot run on the dual form"), "{err}");
    let (out, err, ok) = run_lp(
        "afiro.mps",
        &[
            "--set",
            "lp.simplex.presolve.mode=off",
            "--dive",
            &nodes_arg,
            "--set",
            "lp.simplex.adaptive.dualize=false",
        ],
    );
    assert!(ok, "{err}");
    assert!(!out.contains("stats.adaptive.dualize="), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The tall probe: `dualize-tall-probe.mps`, a road-attribute regression minted by the forge
/// at its sprint rung (1,952 rows by 324 columns after presolve), the shape the tree routes to
/// the dual form and the fence admits.
const TALL: &str = "dualize-tall-probe.mps";

#[test]
fn a_tall_probe_routes_dual_and_reaches_the_direct_optimum() {
    if !einheit_lp::adaptive::instance::DUALIZE_FITTED {
        return;
    }
    let (direct, err, ok) = run_lp(TALL, &[]);
    assert!(ok, "{err}");
    let (routed, err, ok) = run_lp(TALL, &["--set", "lp.simplex.adaptive.dualize=true"]);
    assert!(ok, "{err}");
    assert!(routed.contains("stats.adaptive.dualize=dual"), "{routed}");
    assert!(
        routed.contains("stats.dualized=1"),
        "the route was recorded but not taken:\n{routed}"
    );
    let obj = |o: &str| {
        o.lines()
            .find_map(|l| l.strip_prefix("Objective value:"))
            .map(|v| v.trim().parse::<f64>().unwrap())
            .unwrap_or_else(|| panic!("no objective in:\n{o}"))
    };
    let (a, b) = (obj(&direct), obj(&routed));
    assert!(
        (a - b).abs() <= 1e-6 * a.abs().max(1.0),
        "direct {a} vs routed {b}"
    );
}

#[test]
fn a_square_probe_routes_primal_and_solves_as_given() {
    if !einheit_lp::adaptive::instance::DUALIZE_FITTED {
        return;
    }
    let (out, err, ok) = run_lp("afiro.mps", &["--set", "lp.simplex.adaptive.dualize=true"]);
    assert!(ok, "{err}");
    assert!(out.contains("stats.adaptive.dualize=primal"), "{out}");
    assert!(out.contains("stats.dualized=0"), "{out}");
}
