//! The dualize route's plumbing gate — the instance-adaptive form choice.
//!
//! What this gate is for. The route changes which *form* the solve runs on and must not change
//! the answer; an unarmed solve records no route at all; an explicit `--dualize` pin stands the
//! route down; and while the tree is the pre-fit placeholder the CLI refuses to arm it, so a
//! placeholder can never be mistaken for a decision. The fitted-tree assertions (which cells route
//! `dual`, same optimum on a `dual` route) join this file when the tree is fitted.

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
        .arg("--presolve")
        .arg("on");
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
    let (out, err, ok) = run_lp("afiro.mps", &["--no-adaptive-dualize"]);
    assert!(ok, "{err}");
    assert!(!out.contains("stats.adaptive.dualize="), "{out}");
}

#[test]
fn arming_the_route_on_the_placeholder_tree_is_refused() {
    if einheit_lp::adaptive::instance::DUALIZE_FITTED {
        return; // the fitted-tree assertions replace this one
    }
    let (_, err, ok) = run_lp("afiro.mps", &["--adaptive-dualize"]);
    assert!(!ok, "the placeholder tree must not be armable");
    assert!(err.contains("pre-fit placeholder"), "{err}");
}

#[test]
fn an_explicit_dualize_pin_stands_the_route_down() {
    // `--dualize on` with the route asked for: the pin wins, the solve runs on the dual, and no
    // route decision is recorded (Some(false) is an explicit stand-down, not a route).
    let (out, err, ok) = run_lp("afiro.mps", &["--adaptive-dualize", "--dualize", "on"]);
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
        &["--presolve", "off", "--dive", &nodes_arg, "--dualize", "on"],
    );
    assert!(!ok, "a dualized root cannot feed a dive");
    assert!(err.contains("cannot run on the dual form"), "{err}");
    let (out, err, ok) = run_lp(
        "afiro.mps",
        &[
            "--presolve",
            "off",
            "--dive",
            &nodes_arg,
            "--no-adaptive-dualize",
        ],
    );
    assert!(ok, "{err}");
    assert!(!out.contains("stats.adaptive.dualize="), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}
