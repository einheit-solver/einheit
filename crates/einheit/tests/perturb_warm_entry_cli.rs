//! **flag-pinning — `lp.simplex.method.dual.perturbation.warm_entry` is parsed, and demonstrably fires.** The trap for a
//! race-arm flag is the usual one: a renamed or swallowed flag does not crash, it silently runs the
//! carry in both arms and the ABBA reads a beautiful 1.00×. The arm lives on the *warm* entry, so
//! the fixture is a `--dive` replay: a cold solve never reaches the entry point at all.
//!
//! Pinned on the real binary: the no-flag dive declines the entry perturbation on every child
//! (`dive.perturb_warm_entry_declined` = the re-solve count, `…_applied=0`), the flag inverts that
//! pair, `--no-…` is accepted and reads as the carry, and every node's objective matches across
//! the three arms.

use std::path::PathBuf;
use std::process::Command;

/// min −x − y  s.t.  x + y ≤ 1.5,  x + y ≥ 0.2,  x, y ∈ [0, 1].  Root optimum −1.5.
const LP: &str = "\
NAME DIVE
ROWS
 N COST
 L CAP
 G MIN
COLUMNS
 X COST -1.0 CAP 1.0
 X MIN 1.0
 Y COST -1.0 CAP 1.0
 Y MIN 1.0
RHS
 RHS CAP 1.5
 RHS MIN 0.2
BOUNDS
 UP BND X 1.0
 UP BND Y 1.0
ENDATA
";

/// Both children are the kind the gate exists for: each caps both columns a hair below 1, so the
/// parent basis violates one bound by `1e-4` — inside the near-optimal census, so the carry
/// declines the entry perturbation and the armed arm does not. `x + y ≤ 1.5` still binds at both,
/// so both stay Optimal at −1.5. A node whose bounds move visibly is perturbed on BOTH arms and
/// would make this test pass while comparing a solve against itself.
const DIVE: &str = "\
0 0 0.9999   1 0 0.9999
0 0 0.9998   1 0 0.9998
";

fn write(tag: &str, ext: &str, body: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "einheit-warm-perturb-cli-{}-{tag}.{ext}",
        std::process::id()
    ));
    std::fs::write(&p, body).expect("fixture written");
    p
}

fn run_dive(model: &PathBuf, dive: &PathBuf, args: &[&str]) -> (String, bool) {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp")
        .arg(model)
        .arg("--stats")
        .arg("--set")
        .arg("lp.simplex.presolve.mode=off")
        // the perturbation itself, so the arm under test is its *timing* and not whether the
        // perturbation runs at all.
        .arg("--set")
        .arg("lp.simplex.method.dual.perturbation.enabled=true")
        .arg("--dive")
        .arg(dive);
    for a in args {
        cmd.arg(a);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"));
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        out.status.success(),
    )
}

fn stat(stdout: &str, key: &str) -> u64 {
    let prefix = format!("{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("{key} missing from stdout:\n{stdout}"))
        .parse()
        .unwrap_or_else(|e| panic!("{key} is not an integer: {e}"))
}

/// Every `dive.node.K.objective` line, in node order.
fn node_objectives(stdout: &str) -> Vec<f64> {
    stdout
        .lines()
        .filter(|l| l.starts_with("dive.node.") && l.contains(".objective="))
        .map(|l| {
            l.rsplit_once('=')
                .expect("objective line has a value")
                .1
                .parse()
                .expect("objective is a number")
        })
        .collect()
}

#[test]
fn perturb_warm_entry_flag_is_parsed_and_fires() {
    let model = write("model", "mps", LP);
    let dive = write("dive", "txt", DIVE);

    let (carry, ok) = run_dive(&model, &dive, &[]);
    assert!(ok, "the no-flag dive must succeed:\n{carry}");
    let resolves = stat(&carry, "dive.resolves");
    assert_eq!(resolves, 2, "{carry}");
    assert_eq!(
        (
            stat(&carry, "dive.perturb_warm_entry_applied"),
            stat(&carry, "dive.perturb_warm_entry_declined"),
        ),
        (0, resolves),
        "the compiled default must be OFF — the carry's entry gate declines on every near-optimal \
         child:\n{carry}"
    );

    let (armed, ok) = run_dive(
        &model,
        &dive,
        &[
            "--set",
            "lp.simplex.method.dual.perturbation.warm_entry=true",
        ],
    );
    assert!(ok, "the armed dive must succeed:\n{armed}");
    assert_eq!(
        (
            stat(&armed, "dive.perturb_warm_entry_applied"),
            stat(&armed, "dive.perturb_warm_entry_declined"),
        ),
        (resolves, 0),
        "--set lp.simplex.method.dual.perturbation.warm_entry=true must invert the pair, or every wall read on this arm is \
         carry-vs-carry:\n{armed}"
    );

    let (off, ok) = run_dive(
        &model,
        &dive,
        &[
            "--set",
            "lp.simplex.method.dual.perturbation.warm_entry=false",
        ],
    );
    assert!(ok, "the explicit off-switch must be accepted:\n{off}");
    assert_eq!(
        (
            stat(&off, "dive.perturb_warm_entry_applied"),
            stat(&off, "dive.perturb_warm_entry_declined"),
        ),
        (0, resolves)
    );

    let base = node_objectives(&carry);
    assert_eq!(base.len(), 2, "both children are Optimal:\n{carry}");
    for (name, s) in [("armed", &armed), ("off", &off)] {
        let got = node_objectives(s);
        assert_eq!(got.len(), base.len(), "{name}: node count differs:\n{s}");
        for (k, (a, b)) in base.iter().zip(&got).enumerate() {
            assert!(
                (a - b).abs() <= 1e-6 * (1.0 + a.abs()),
                "{name}: node {} objective {b} differs from the carry's {a}",
                k + 1
            );
        }
    }

    let _ = std::fs::remove_file(&model);
    let _ = std::fs::remove_file(&dive);
}
