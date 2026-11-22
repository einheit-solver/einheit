//! The `einheit` command surface: help on every command, and the solution outputs.
//!
//! Driven through the real binary, so what is pinned is what a user types.

use std::path::PathBuf;
use std::process::{Command, Output};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn einheit(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_einheit"))
        .args(args)
        .output()
        .expect("spawn einheit")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("einheit-cli-surface-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

// ---------------------------------------------------------------------------------------------
// Help
// ---------------------------------------------------------------------------------------------

/// `--help` works on the subcommand as well as the root, exits 0, and prints to stdout.
#[test]
fn every_command_answers_help() {
    for args in [
        &["--help"][..],
        &["-h"],
        &["lp", "--help"],
        &["lp", "-h"],
        &["help", "lp"],
    ] {
        let out = einheit(args);
        assert!(
            out.status.success(),
            "einheit {args:?}: {}",
            text(&out.stderr)
        );
        let help = text(&out.stdout);
        assert!(help.contains("Usage: einheit"), "einheit {args:?}:\n{help}");
        assert!(help.contains("--time-limit"), "einheit {args:?}:\n{help}");
    }
}

/// `--help` lists the run-level options and the two settings inputs; `-h`
/// lists the common ones and points at `einheit config`.
#[test]
fn long_help_lists_every_option_and_short_help_the_common_ones() {
    let long = text(&einheit(&["lp", "--help"]).stdout);
    for expected in [
        "Solver settings:",
        "--config <PATH>",
        "--set <KEY=VALUE>",
        "--time-limit",
        "--solution-format",
        "einheit config",
    ] {
        assert!(
            long.contains(expected),
            "`{expected}` missing from --help:\n{long}"
        );
    }
    let short = text(&einheit(&["lp", "-h"]).stdout);
    assert!(short.contains("--solution-file"), "{short}");
    assert!(short.contains("--set"), "{short}");
    assert!(!short.contains("--dse-exact-on-accept"), "{short}");
    assert!(short.contains("einheit config"), "{short}");
}

#[test]
fn version_names_the_binary() {
    let out = einheit(&["--version"]);
    assert!(out.status.success());
    assert!(
        text(&out.stdout).starts_with("einheit "),
        "{}",
        text(&out.stdout)
    );
}

/// `--version` names the Cargo profile the binary was built with, which the benchmark harness reads
/// to refuse anything but the shipping profile. Tests build in the dev/test profile (`debug`) or,
/// under `--release`/`--profile`, in that profile's directory; either way the line names one.
#[test]
fn version_names_the_build_profile() {
    let out = einheit(&["--version"]);
    let stdout = text(&out.stdout);
    let profile = stdout
        .lines()
        .find_map(|l| l.strip_prefix("profile: "))
        .unwrap_or_else(|| panic!("{stdout}"));
    assert_eq!(profile, einheit::BUILD_PROFILE, "{stdout}");
    assert!(!profile.is_empty() && profile != "unknown", "{stdout}");
}

/// `--version` names the profile-guided optimization profile, which the benchmark harness reads to
/// refuse comparing a profiled binary with an unprofiled one. A test build is never profiled.
#[test]
fn version_names_the_pgo_profile() {
    let out = einheit(&["--version"]);
    let stdout = text(&out.stdout);
    let pgo = stdout
        .lines()
        .find_map(|l| l.strip_prefix("pgo: "))
        .unwrap_or_else(|| panic!("{stdout}"));
    assert_eq!(pgo, einheit::BUILD_PGO, "{stdout}");
    assert!(pgo == "none" || pgo.starts_with("fnv64:"), "{stdout}");
}

/// `--version` names the plugin ABI version the binary loads, which `cargo einheit` reads.
#[test]
fn version_names_the_plugin_abi() {
    let out = einheit(&["--version"]);
    let stdout = text(&out.stdout);
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix("plugin ABI: "))
        .unwrap_or_else(|| panic!("{stdout}"));
    let (major, minor) = line.split_once('.').unwrap();
    assert!(
        major.parse::<u32>().is_ok() && minor.parse::<u32>().is_ok(),
        "{line}"
    );
}

/// A misspelt flag is refused with a suggestion, before the model is read.
#[test]
fn a_misspelt_flag_gets_a_suggestion() {
    let out = einheit(&["lp", "/nonexistent/m.mps", "--timelimit", "5"]);
    assert!(!out.status.success());
    let err = text(&out.stderr);
    assert!(err.contains("unexpected argument '--timelimit'"), "{err}");
    assert!(err.contains("--time-limit"), "{err}");
    assert!(
        !err.contains("/nonexistent/m.mps"),
        "the model was read: {err}"
    );
}

// ---------------------------------------------------------------------------------------------
// Solutions
// ---------------------------------------------------------------------------------------------

fn objective(stdout: &str) -> f64 {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("Objective value: "))
        .expect("no objective line")
        .trim()
        .parse()
        .unwrap()
}

/// `--solution` prints one line per ORIGINAL column of an optimal solve.
#[test]
fn solution_lines_cover_every_column_of_an_optimal_solve() {
    let afiro = fixture("afiro.mps");
    let out = einheit(&["lp", afiro.to_str().unwrap(), "--solution"]);
    let stdout = text(&out.stdout);
    assert!(stdout.contains("Model status: Optimal"), "{stdout}");
    assert_eq!(stdout.lines().filter(|l| l.starts_with("sol.")).count(), 32);
}

/// A solve that stops on a limit has no solution to print.
///
/// Postsolve maps the point back to the model's columns only on `Optimal`. Under presolve a
/// limit-stopped solve still holds the REDUCED model's point — nine values on afiro, where presolve
/// keeps 9 of 32 columns — and `--solution` used to print them labelled with the first nine
/// original column names.
#[test]
fn a_limit_stopped_solve_prints_no_solution() {
    let afiro = fixture("afiro.mps");
    let out = einheit(&[
        "lp",
        afiro.to_str().unwrap(),
        "--max-iters",
        "2",
        "--solution",
    ]);
    let stdout = text(&out.stdout);
    assert!(stdout.contains("Model status: Iteration limit"), "{stdout}");
    let lines: Vec<&str> = stdout.lines().filter(|l| l.starts_with("sol.")).collect();
    assert!(
        lines.is_empty(),
        "values printed for a limit-stopped solve: {lines:?}"
    );
}

/// `.sol`: a comment header, then `name value` for every column, agreeing with the report.
#[test]
fn a_sol_file_carries_every_column_and_the_objective() {
    let afiro = fixture("afiro.mps");
    let path = scratch("afiro.sol");
    let out = einheit(&[
        "lp",
        afiro.to_str().unwrap(),
        "--solution-file",
        path.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let file = std::fs::read_to_string(&path).unwrap();
    assert!(file.contains("# Model status: Optimal\n"), "{file}");
    let header = file
        .lines()
        .find_map(|l| l.strip_prefix("# Objective value = "))
        .expect("no objective header");
    let reported = objective(&text(&out.stdout));
    assert!((header.parse::<f64>().unwrap() - reported).abs() <= 1e-9 * reported.abs().max(1.0));
    let values: Vec<&str> = file.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(values.len(), 32, "{file}");
    assert!(values.iter().all(|l| l.split(' ').count() == 2), "{file}");
    let _ = std::fs::remove_file(&path);
}

/// JSON, chosen by the extension: columns and row activities keyed by name, and the row duals
/// and reduced costs of the optimal solve (recovered on the model, since presolve runs by default).
#[test]
fn a_json_file_carries_columns_and_row_activities() {
    let afiro = fixture("afiro.mps");
    let path = scratch("afiro.json");
    let out = einheit(&[
        "lp",
        afiro.to_str().unwrap(),
        "--solution-file",
        path.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let file = std::fs::read_to_string(&path).unwrap();
    assert!(file.starts_with("{\n  \"solver\": \"einheit "), "{file}");
    assert!(file.contains("\"status\": \"Optimal\""), "{file}");
    assert!(file.contains("\"iterations\": "), "{file}");
    // Each entry of the four objects sits on its own line, indented four spaces: the columns and
    // the reduced costs (32 each), the row activities and the duals (27 each).
    let entries = file.lines().filter(|l| l.starts_with("    \"")).count();
    assert_eq!(
        entries,
        2 * (32 + 27),
        "32 columns and 27 rows, twice:\n{file}"
    );
    assert!(file.contains("\"duals\": {"), "{file}");
    assert!(file.contains("\"reduced_costs\": {"), "{file}");
    let _ = std::fs::remove_file(&path);
}

/// Without a solution the file is still written, with the status and no values.
#[test]
fn a_solution_file_for_a_limit_stopped_solve_has_the_status_only() {
    let afiro = fixture("afiro.mps");
    let sol = scratch("limit.sol");
    let json = scratch("limit.json");
    for path in [&sol, &json] {
        let out = einheit(&[
            "lp",
            afiro.to_str().unwrap(),
            "--max-iters",
            "2",
            "--solution-file",
            path.to_str().unwrap(),
        ]);
        assert!(out.status.success(), "{}", text(&out.stderr));
    }
    let file = std::fs::read_to_string(&sol).unwrap();
    assert!(file.contains("# Model status: Iteration limit"), "{file}");
    assert_eq!(
        file.lines().filter(|l| !l.starts_with('#')).count(),
        0,
        "{file}"
    );
    let file = std::fs::read_to_string(&json).unwrap();
    assert!(file.contains("\"columns\": null"), "{file}");
    assert!(file.contains("\"objective\": null"), "{file}");
    assert!(file.contains("\"duals\": null"), "{file}");
    let _ = std::fs::remove_file(&sol);
    let _ = std::fs::remove_file(&json);
}

/// `--solution-format` overrides the extension.
#[test]
fn the_format_flag_overrides_the_extension() {
    let afiro = fixture("afiro.mps");
    let path = scratch("afiro.out");
    let out = einheit(&[
        "lp",
        afiro.to_str().unwrap(),
        "--solution-file",
        path.to_str().unwrap(),
        "--solution-format",
        "json",
    ]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(std::fs::read_to_string(&path).unwrap().starts_with('{'));
    let _ = std::fs::remove_file(&path);
}

// ---------------------------------------------------------------------------------------------
// Solver settings: --config, --set, einheit config
// ---------------------------------------------------------------------------------------------

/// Presolve's own footprint; the structure scan's `stats.presolve.row_nnz_*` print on every solve.
fn presolve_ran(stdout: &str) -> bool {
    stdout
        .lines()
        .any(|l| l.starts_with("stats.presolve.rows_before="))
}

/// `--set` changes a setting: presolve off leaves no presolve footprint in the stats.
#[test]
fn set_changes_a_setting() {
    let afiro = fixture("afiro.mps");
    let on = einheit(&["lp", afiro.to_str().unwrap(), "--stats"]);
    assert!(presolve_ran(&text(&on.stdout)), "the default presolves");
    let off = einheit(&[
        "lp",
        afiro.to_str().unwrap(),
        "--stats",
        "--set",
        "lp.simplex.presolve.mode=off",
    ]);
    assert!(off.status.success(), "{}", text(&off.stderr));
    assert!(!presolve_ran(&text(&off.stdout)), "{}", text(&off.stdout));
}

/// A config file changes the same setting, and a later `--set` overrides it.
#[test]
fn a_config_file_changes_settings_and_set_overrides_it() {
    let afiro = fixture("afiro.mps");
    let path = scratch("presolve-off.toml");
    std::fs::write(&path, "[lp.simplex.presolve]\nmode = \"off\"\n").unwrap();
    let off = einheit(&[
        "lp",
        afiro.to_str().unwrap(),
        "--stats",
        "--config",
        path.to_str().unwrap(),
    ]);
    assert!(off.status.success(), "{}", text(&off.stderr));
    assert!(!presolve_ran(&text(&off.stdout)));
    let on = einheit(&[
        "lp",
        afiro.to_str().unwrap(),
        "--stats",
        "--config",
        path.to_str().unwrap(),
        "--set",
        "lp.simplex.presolve.mode=on",
    ]);
    assert!(presolve_ran(&text(&on.stdout)), "the later --set wins");
    let _ = std::fs::remove_file(&path);
}

/// An unknown setting stops the run before the model is read, with a suggestion.
#[test]
fn an_unknown_setting_is_refused_before_the_model_is_read() {
    let out = einheit(&[
        "lp",
        "/nonexistent/m.mps",
        "--set",
        "lp.simplex.method.dual.pricng=devex",
    ]);
    assert_eq!(out.status.code(), Some(2));
    let err = text(&out.stderr);
    assert!(
        err.contains("did you mean `lp.simplex.method.dual.pricing.use`"),
        "{err}"
    );
    assert!(!err.contains("cannot read"), "the model was read: {err}");
}

/// A key the configuration tree replaced is refused with the key it is now, from `--set` and
/// from a file alike, so an old settings file or benchmark arm stops instead of solving with the
/// default.
#[test]
fn a_replaced_key_names_its_new_key() {
    let out = einheit(&[
        "lp",
        "/nonexistent/m.mps",
        "--set",
        "dual_simplex.pricing=devex",
    ]);
    assert_eq!(out.status.code(), Some(2));
    let err = text(&out.stderr);
    assert!(
        err.contains("`dual_simplex.pricing` is now `lp.simplex.method.dual.pricing.use`"),
        "{err}"
    );
    assert!(!err.contains("cannot read"), "the model was read: {err}");

    let path = std::env::temp_dir().join(format!("einheit-old-keys-{}.toml", std::process::id()));
    std::fs::write(&path, "[simplex]\ndriver = \"primal\"\n").unwrap();
    let out = einheit(&[
        "lp",
        "/nonexistent/m.mps",
        "--config",
        path.to_str().unwrap(),
    ]);
    let _ = std::fs::remove_file(&path);
    assert_eq!(out.status.code(), Some(2));
    let err = text(&out.stderr);
    assert!(
        err.contains("`simplex.driver` is now `lp.simplex.method.use`"),
        "{err}"
    );
}

/// A setting of a component its strategy does not select is refused before the model is read,
/// naming the setting, the component and the selection.
#[test]
fn a_setting_of_an_unselected_component_is_refused() {
    let out = einheit(&[
        "lp",
        "/nonexistent/m.mps",
        "--set",
        "lp.simplex.method.use=primal",
        "--set",
        "lp.simplex.method.dual.ratio_test.long_step=false",
    ]);
    assert_eq!(out.status.code(), Some(2));
    let err = text(&out.stderr);
    assert!(
        err.contains(
            "`lp.simplex.method.dual.ratio_test.long_step` is a setting of `dual`, and \
             `lp.simplex.method.use` selects `primal`"
        ),
        "{err}"
    );
    assert!(!err.contains("cannot read"), "the model was read: {err}");
}

/// `einheit config` prints every setting commented out; with `--set` the changed one is live.
#[test]
fn einheit_config_prints_the_settings() {
    let out = einheit(&["config"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let toml = text(&out.stdout);
    for table in [
        "[lp.simplex.dualize]",
        "[lp.simplex.method]",
        "[lp.simplex.presolve]",
        "[lp.simplex.method.dual.pricing.steepest]",
        "[lp.simplex.factorization]",
    ] {
        assert!(toml.contains(table), "{table} missing:\n{toml}");
    }
    assert!(toml.lines().any(|l| l.starts_with("# use = ")), "{toml}");
    let live = text(
        &einheit(&[
            "config",
            "--set",
            "lp.simplex.method.dual.pricing.use=devex",
        ])
        .stdout,
    );
    assert!(live.lines().any(|l| l == "use = \"devex\""), "{live}");
}

// ---------------------------------------------------------------------------------------------
// Display: the plain report when piped, a readable summary on request
// ---------------------------------------------------------------------------------------------

/// Piped (as every test and the benchmark harness run it), the report is the four HiGHS-style
/// lines and nothing else: the harness parses them with the same regexes it parses HiGHS with.
#[test]
fn piped_output_is_the_plain_report() {
    let afiro = fixture("afiro.mps");
    for args in [&[][..], &["--display", "auto"], &["--display", "plain"]] {
        let mut argv = vec!["lp", afiro.to_str().unwrap()];
        argv.extend_from_slice(args);
        let out = einheit(&argv);
        let stdout = text(&out.stdout);
        let lines: Vec<&str> = stdout.lines().collect();
        assert_eq!(lines.len(), 4, "{args:?}:\n{stdout}");
        assert!(lines[0].starts_with("Running einheit-lp "), "{stdout}");
        assert_eq!(lines[1], "Model status: Optimal");
        assert_eq!(lines[2], "Objective value: -464.753142857143");
        assert!(lines[3].starts_with("Simplex iterations: "), "{stdout}");
    }
}

/// `--display pretty` shows the model, its size and the result in place of the plain report; away
/// from a terminal it carries no colour codes.
#[test]
fn pretty_display_summarises_the_solve() {
    let afiro = fixture("afiro.mps");
    let out = einheit(&["lp", afiro.to_str().unwrap(), "--display", "pretty"]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let stdout = text(&out.stdout);
    for expected in [
        "afiro.mps",
        "27 rows",
        "32 columns",
        "Optimal",
        "-464.753142857143",
    ] {
        assert!(stdout.contains(expected), "`{expected}` missing:\n{stdout}");
    }
    assert!(
        !stdout.contains('\x1b'),
        "colour codes in a pipe:\n{stdout}"
    );
    assert!(!stdout.contains("Model status:"), "{stdout}");
}

/// The machine blocks still follow the pretty summary, unchanged.
#[test]
fn machine_blocks_follow_the_pretty_summary() {
    let afiro = fixture("afiro.mps");
    let out = einheit(&[
        "lp",
        afiro.to_str().unwrap(),
        "--display",
        "pretty",
        "--solution",
        "--stats",
    ]);
    let stdout = text(&out.stdout);
    assert_eq!(stdout.lines().filter(|l| l.starts_with("sol.")).count(), 32);
    assert!(stdout.contains("stats.iters="), "{stdout}");
}

/// A limit-stopped solve reads as one in the summary, with the reason.
#[test]
fn pretty_display_names_a_limit() {
    let afiro = fixture("afiro.mps");
    let out = einheit(&[
        "lp",
        afiro.to_str().unwrap(),
        "--display",
        "pretty",
        "--max-iters",
        "2",
    ]);
    let stdout = text(&out.stdout);
    assert!(stdout.contains("Iteration limit"), "{stdout}");
    assert!(stdout.contains("iteration cap reached"), "{stdout}");
}

/// A former algorithm flag is refused, and the refusal names the setting that replaced it.
#[test]
fn a_former_flag_is_refused_with_its_setting() {
    let afiro = fixture("afiro.mps");
    for (argv, hint) in [
        (
            vec!["--presolve", "off"],
            "`--presolve` is now the solver setting `lp.simplex.presolve.mode`",
        ),
        (
            vec!["--no-scale"],
            "pass `--set lp.simplex.scaling.enabled=false`",
        ),
        (
            vec!["--dse-abandon"],
            "pass `--set lp.simplex.method.dual.pricing.steepest.fallback=VALUE`",
        ),
    ] {
        let mut args = vec!["lp", afiro.to_str().unwrap()];
        args.extend(argv.iter().copied());
        let out = einheit(&args);
        assert_eq!(out.status.code(), Some(2), "{argv:?} was accepted");
        let err = text(&out.stderr);
        assert!(err.contains(hint), "{argv:?}:\n{err}");
    }
}
