//! CLI gate for the instance-adaptive **FT-chain route** (`lp.simplex.factorization.update.scheme = "auto"`): armed it
//! records the class it chose and reaches the carry's optimum, an explicit
//! a fixed `lp.simplex.factorization.update.scheme` disarms it, and an explicit pin on either routed knob
//! (`lp.simplex.factorization.rebuild.fill_clock`, `lp.simplex.factorization.update.scheme`) stands it down. Where the recorded class deviates from the
//! carry, the counter that class names must move — a route is a firing canary only.

use std::path::PathBuf;
use std::process::Command;

const POOL: &[&str] = &["afiro.mps", "adlittle.mps", "25fv47.mps", "greenbea.mps"];

const ROUTE_KEY: &str = "stats.adaptive.ft_chain";

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

fn run_lp(fixture: &str, args: &[&str]) -> (String, bool) {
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
        out.status.success(),
    )
}

fn stat_opt(stdout: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .map(str::to_owned)
}

fn stat_u64(stdout: &str, key: &str) -> u64 {
    stat_opt(stdout, key)
        .unwrap_or_else(|| panic!("{key} missing from stdout:\n{stdout}"))
        .parse()
        .unwrap_or_else(|e| panic!("{key}: not an integer: {e}"))
}

fn objective(stdout: &str) -> f64 {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("Objective value: "))
        .unwrap_or_else(|| panic!("objective missing from stdout:\n{stdout}"))
        .trim()
        .parse()
        .expect("objective parses")
}

#[test]
fn armed_it_records_a_class_reaches_the_same_optimum_and_a_deviation_moves_its_counter() {
    for fixture in POOL {
        let (carry, ok_a) = run_lp(fixture, &[]);
        let (armed, ok_b) = run_lp(
            fixture,
            &["--set", "lp.simplex.factorization.update.scheme=auto"],
        );
        assert!(ok_a && ok_b, "{fixture}: a solve failed:\n{carry}\n{armed}");
        let class = stat_u64(&armed, ROUTE_KEY);
        assert!(class <= 2, "{fixture}: unknown class {class}");
        let (a, b) = (objective(&carry), objective(&armed));
        let rel = (a - b).abs() / a.abs().max(1.0);
        assert!(
            rel <= 1e-7,
            "{fixture}: routed class {class} reached a different optimum ({a} vs {b}, rel {rel:e})"
        );
        match class {
            0 => {
                assert_eq!(
                    stat_u64(&armed, "stats.refactorizes"),
                    stat_u64(&carry, "stats.refactorizes"),
                    "{fixture}: the carry class must run the shipped schedule exactly"
                );
                assert_eq!(stat_u64(&armed, "stats.append_updates"), 0, "{fixture}");
            }
            1 => assert_ne!(
                stat_u64(&armed, "stats.refactorizes"),
                stat_u64(&carry, "stats.refactorizes"),
                "{fixture}: routed clock-off without changing the refactorize count"
            ),
            _ => assert!(
                stat_u64(&armed, "stats.append_updates") > 0,
                "{fixture}: routed append without a single append update"
            ),
        }
    }
}

#[test]
fn the_route_can_be_disarmed_explicitly() {
    let (out, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.factorization.update.scheme=auto",
            "--set",
            "lp.simplex.factorization.update.scheme=packed",
        ],
    );
    assert!(ok, "greenbea: solve failed:\n{out}");
    assert_eq!(
        stat_opt(&out, ROUTE_KEY),
        None,
        "--set lp.simplex.factorization.update.scheme=packed left the route armed"
    );
}

#[test]
fn an_explicit_pin_on_either_routed_knob_stands_the_route_down() {
    for pin in [
        &["--set", "lp.simplex.factorization.rebuild.fill_clock=off"][..],
        &["--set", "lp.simplex.factorization.rebuild.fill_clock=2.0"][..],
        &["--set", "lp.simplex.factorization.update.scheme=carry"][..],
        &["--set", "lp.simplex.factorization.update.scheme=append"][..],
    ] {
        let mut args = vec!["--set", "lp.simplex.factorization.update.scheme=auto"];
        args.extend_from_slice(pin);
        let (out, ok) = run_lp("adlittle.mps", &args);
        assert!(ok, "adlittle {pin:?}: solve failed:\n{out}");
        assert_eq!(
            stat_opt(&out, ROUTE_KEY),
            None,
            "{pin:?} did not stand the route down — an explicit pin on a routed knob must outrank \
             the unit"
        );
    }
    // …and the pins themselves still land: the scheme pin engages the append kernel.
    let (out, ok) = run_lp(
        "adlittle.mps",
        &[
            "--set",
            "lp.simplex.factorization.update.scheme=auto",
            "--set",
            "lp.simplex.factorization.update.scheme=append",
        ],
    );
    assert!(ok, "adlittle: solve failed:\n{out}");
    assert!(stat_u64(&out, "stats.append_updates") > 0);
}
