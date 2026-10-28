//! `einheit form`: the command line flattens and solves einheit-form's cross-language fixtures,
//! files written by the modeling frontend, and prints its JSON report.

#![cfg(all(feature = "cli", feature = "form"))]

use std::path::PathBuf;
use std::process::Command;

fn dir_named(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../einheit-form/tests/fixtures")
        .join(name)
}

#[test]
fn the_command_line_solves_a_fixture() {
    let dir = dir_named("knapsack");
    let output = Command::new(env!("CARGO_BIN_EXE_einheit"))
        .args(["form", "solve"])
        .arg(dir.join("model.efm"))
        .arg(dir.join("data.efd"))
        .output()
        .expect("runs");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    assert!(stdout.contains("\"status\": \"optimal\""), "{stdout}");
    assert!(stdout.contains("\"objective\": 29.5"), "{stdout}");
}

#[test]
fn the_command_line_solves_a_model_with_indicators() {
    let dir = dir_named("implication-native");
    let output = Command::new(env!("CARGO_BIN_EXE_einheit"))
        .args(["form", "solve"])
        .arg(dir.join("model.efm"))
        .arg(dir.join("data.efd"))
        .output()
        .expect("runs");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    assert!(stdout.contains("\"status\": \"optimal\""), "{stdout}");
    assert!(stdout.contains("\"objective\": 6.0"), "{stdout}");
}

#[test]
fn the_command_line_couples_an_indicator_whose_rows_bound_it() {
    // `cardinality-native` bounds each `v[i]` by rows of one column, not by its bounds: its eight
    // sides (two per `v[i] = 0`) are coupled from the bounds the rows imply. `implication-native`'s
    // rows grow without limit, so nothing is coupled.
    for (fixture, couplings, optimum) in [
        ("cardinality-native", 8, 9.0),
        ("implication-native", 0, 6.0),
    ] {
        let dir = dir_named(fixture);
        let output = Command::new(env!("CARGO_BIN_EXE_einheit"))
            .args(["form", "solve"])
            .arg(dir.join("model.efm"))
            .arg(dir.join("data.efd"))
            .output()
            .expect("runs");
        assert!(output.status.success(), "{output:?}");
        let stdout = String::from_utf8(output.stdout).expect("utf-8");
        assert!(
            stdout.contains("\"status\": \"optimal\""),
            "{fixture}: {stdout}"
        );
        assert!(
            stdout.contains(&format!("\"objective\": {optimum:?}")),
            "{fixture}: {stdout}"
        );
        assert!(
            stdout.contains(&format!("\"indicator_couplings\": {couplings}}}")),
            "{fixture}: {stdout}"
        );
    }
}

#[test]
fn a_selected_relaxation_is_reported_as_a_bound() {
    // Unasked, the reader never flattens the declared relaxation; asked for it, the optimum it
    // reports is a bound on the structure, and the status says so.
    let dir = dir_named("relaxation");
    let run = |select: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_einheit"))
            .args(["form", "solve"])
            .arg(dir.join("model.efm"))
            .arg(dir.join("data.efd"))
            .args(select)
            .output()
            .expect("runs");
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout).expect("utf-8")
    };
    let unasked = run(&[]);
    assert!(unasked.contains("\"status\": \"optimal\""), "{unasked}");
    assert!(unasked.contains("\"h\": \"doubled\""), "{unasked}");
    let relaxed = run(&["--select", "h=loose"]);
    assert!(relaxed.contains("\"status\": \"bound\""), "{relaxed}");
    assert!(relaxed.contains("\"objective\": 10.0"), "{relaxed}");
}

#[test]
fn the_command_line_takes_a_selection_and_reports_its_picks() {
    let dir = dir_named("distance-split");
    let output = Command::new(env!("CARGO_BIN_EXE_einheit"))
        .args(["form", "solve"])
        .arg(dir.join("model.efm"))
        .arg(dir.join("data.efd"))
        .args(["--select", "d.via_abs.abs=split"])
        .output()
        .expect("runs");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf-8");
    assert!(stdout.contains("\"d.via_abs.abs\": \"split\""), "{stdout}");
    assert!(stdout.contains("\"objective\": 5.0"), "{stdout}");
}
