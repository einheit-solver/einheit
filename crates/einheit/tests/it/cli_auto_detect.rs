//! **— the unified `einheit` entrypoint, exercised on the real binary.**
//!
//! The acceptance surface, all on `CARGO_BIN_EXE_einheit`:
//!
//! * auto-detection **both ways** — a continuous model with no subcommand reaches the LP engine, an
//!   integer model with no subcommand reaches the MIP engine (or, in a build without the `mip`
//!   feature, is refused);
//! * the **force override** — `einheit lp` on an integer model solves the relaxation (a fractional
//!   optimum the MIP engine would have branched away), and `einheit mip` on a continuous model is
//!   still a legal MIP solve;
//! * the two output contracts stay **separate** (LP's HiGHS-style `Key: value` report vs MIP's
//!   pinned `key=value`), because that is what tells us which engine actually ran.
//!
//! The engine is identified by its contract, never by a banner string: the LP report carries
//! `Model status:` and the MIP contract carries `status=`, and no invocation may emit both.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// min −3x − 2y  s.t.  3x + 4y ≤ 6,  x, y ∈ [0, 1] **continuous** — no MARKER block.
/// Optimum −4.5 at (1, 3/4).
const CONTINUOUS_MPS: &str = "\
NAME cont
ROWS
 N COST
 L CAP
COLUMNS
 X COST -3.0 CAP 3.0
 Y COST -2.0 CAP 4.0
RHS
 R CAP 6.0
BOUNDS
 UP B X 1.0
 UP B Y 1.0
ENDATA
";

/// The same model with both columns inside a MARKER INTORG/INTEND block.
/// LP relaxation −4.5; integer optimum −3 at (1, 0).
const INTEGER_MPS: &str = "\
NAME intg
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

fn write_fixture(name: &str, body: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("einheit-cli-auto-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, body).unwrap();
    path
}

fn einheit(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_einheit"))
        .args(args)
        .output()
        .expect("the einheit binary runs")
}

/// Run and return stdout, asserting a successful exit.
fn stdout_of(args: &[&str]) -> String {
    let out = einheit(args);
    assert!(
        out.status.success(),
        "einheit {args:?} exited non-zero\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8 stdout")
}

/// Which engine produced this stdout, read off the *contract* rather than any banner text.
#[derive(Debug, PartialEq, Eq)]
enum Engine {
    Model,
    // Recognized in every build: asserting output is LP-shaped means nothing if the alternative
    // is unrepresentable, and a build without `mip` never produces it.
    #[cfg_attr(not(feature = "mip"), allow(dead_code))]
    Mip,
}

#[track_caller]
fn engine_of(stdout: &str) -> Engine {
    let lp = stdout.contains("Model status:");
    let mip = stdout.lines().any(|l| l.starts_with("status="));
    match (lp, mip) {
        (true, false) => Engine::Model,
        (false, true) => Engine::Mip,
        _ => panic!("output matches neither contract exclusively:\n{stdout}"),
    }
}

#[track_caller]
fn lp_objective(stdout: &str) -> f64 {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("Objective value:"))
        .unwrap_or_else(|| panic!("no LP objective line:\n{stdout}"))
        .trim()
        .parse()
        .expect("f64 objective")
}

#[cfg_attr(not(feature = "mip"), allow(dead_code))]
#[track_caller]
fn mip_objective(stdout: &str) -> f64 {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("objective="))
        .unwrap_or_else(|| panic!("no MIP objective line:\n{stdout}"))
        .trim()
        .parse()
        .expect("f64 objective")
}

fn arg(p: &Path) -> &str {
    p.to_str().expect("utf-8 fixture path")
}

// ---------------------------------------------------------------------------------------------
// Auto-detection, both ways.
// ---------------------------------------------------------------------------------------------

#[test]
fn auto_routes_a_continuous_model_to_the_lp_engine() {
    let path = write_fixture("cont.mps", CONTINUOUS_MPS);
    let out = stdout_of(&[arg(&path)]);
    assert_eq!(engine_of(&out), Engine::Model);
    assert!((lp_objective(&out) - (-4.5)).abs() < 1e-9, "{out}");
}

/// An integer model reaches branch and bound: the integer optimum −3, not the relaxation's −4.5.
#[cfg(feature = "mip")]
#[test]
fn auto_solves_an_integer_model_by_branch_and_bound() {
    let path = write_fixture("intg.mps", INTEGER_MPS);
    let out = stdout_of(&[arg(&path)]);
    assert_eq!(engine_of(&out), Engine::Mip);
    assert!(out.contains("status=optimal"), "{out}");
    assert!((mip_objective(&out) - (-3.0)).abs() < 1e-9, "{out}");
}

/// Without the `mip` feature an integer model is CLASSIFIED and then reported — never silently
/// relaxed.
///
/// The relaxation's optimum (-4.5) is not this model's optimum (-3), so a binary that quietly
/// solved the relaxation here would print a number that looks like an answer and is not one.
/// That is the failure this asserts against, which is why it checks stdout carries no objective
/// at all rather than merely checking the exit code.
#[cfg(not(feature = "mip"))]
#[test]
fn auto_reports_an_integer_model_rather_than_relaxing_it() {
    let path = write_fixture("intg.mps", INTEGER_MPS);
    let out = einheit(&[arg(&path)]);
    assert!(
        !out.status.success(),
        "an integer model must not be solved here"
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stdout.contains("Model status:") && !stdout.contains("status="),
        "no objective may be printed for a model this binary cannot solve:\n{stdout}"
    );

    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("error:"),
        "the refusal must read as an error, not a note — scripts grep for this: {err}"
    );
    assert!(
        err.contains("REFUSING"),
        "and must say plainly that it declined rather than failed to manage it: {err}"
    );
    assert!(
        err.contains("without the `mip` feature"),
        "it must say this build has no MILP engine: {err}"
    );
    assert!(
        !err.contains("einheit-mip"),
        "and must not send the user to a binary the release does not contain: {err}"
    );
    assert!(
        err.contains("einheit lp"),
        "and the way to ask for the relaxation on purpose: {err}"
    );
}

/// Detection reads the *parsed* model, so it is not fooled by an integer marker that the reader
/// never turns into an integer column — here, one inside an MPS comment line.
#[test]
fn auto_is_not_fooled_by_a_marker_in_a_comment() {
    let mut body = String::from("* MARKER INTORG in a comment\n");
    body.push_str(CONTINUOUS_MPS);
    let path = write_fixture("commented.mps", &body);
    assert_eq!(engine_of(&stdout_of(&[arg(&path)])), Engine::Model);
}

// ---------------------------------------------------------------------------------------------
// The force override — an explicit subcommand always wins.
// ---------------------------------------------------------------------------------------------

/// `einheit lp` on an integer model solves the **relaxation**: −4.5, the fractional optimum the MIP
/// engine branches away from. This is the acceptance case that proves the override is real —
/// auto-detection would have answered −3.
#[test]
fn explicit_lp_on_an_integer_model_solves_the_relaxation() {
    let path = write_fixture("intg.mps", INTEGER_MPS);
    let out = stdout_of(&["lp", arg(&path)]);
    assert_eq!(engine_of(&out), Engine::Model);
    assert!(
        (lp_objective(&out) - (-4.5)).abs() < 1e-9,
        "relaxation objective is not -4.5:\n{out}"
    );
}

/// The mirror: `einheit mip` on a continuous model is a legal MIP solve — branch and bound with no
/// integer column to branch on, which is the root LP and its answer.
#[cfg(feature = "mip")]
#[test]
fn explicit_mip_on_a_continuous_model_is_a_mip_solve() {
    let path = write_fixture("cont.mps", CONTINUOUS_MPS);
    let out = stdout_of(&["mip", arg(&path)]);
    assert_eq!(engine_of(&out), Engine::Mip);
    assert!((mip_objective(&out) - (-4.5)).abs() < 1e-9, "{out}");
}

/// Without the `mip` feature, `einheit mip` says why it does not work in this build rather than
/// being an unknown argument.
#[cfg(not(feature = "mip"))]
#[test]
fn the_mip_subcommand_says_this_build_has_no_mip_feature() {
    let path = write_fixture("cont.mps", CONTINUOUS_MPS);
    let out = einheit(&["mip", arg(&path)]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("error:"), "{err}");
    assert!(err.contains("without the `mip` feature"), "{err}");
    assert!(!err.contains("einheit-mip"), "{err}");
}

// ---------------------------------------------------------------------------------------------
// Flag namespaces survive the move, and auto mode carries them through.
// ---------------------------------------------------------------------------------------------

#[test]
fn lp_flags_are_reachable_under_the_lp_subcommand() {
    let path = write_fixture("cont.mps", CONTINUOUS_MPS);
    let out = stdout_of(&[
        "lp",
        arg(&path),
        "--set",
        "lp.simplex.method.use=primal",
        "--set",
        "lp.simplex.presolve.mode=off",
        "--stats",
        "--fingerprint",
    ]);
    assert_eq!(engine_of(&out), Engine::Model);
    assert!(out.contains("stats.iters="), "no --stats block:\n{out}");
    assert!(out.contains("fp.obj_bits="), "no --fingerprint:\n{out}");
}

/// In auto mode the flags belong to whichever namespace the detection picked — the instance is
/// located past a value-flag's value, and the whole command line is then handed to that parser.
#[test]
fn auto_mode_hands_the_flags_to_the_detected_namespace() {
    let lp = write_fixture("cont.mps", CONTINUOUS_MPS);
    let out = stdout_of(&["--set", "lp.simplex.presolve.mode=off", arg(&lp), "--stats"]);
    assert_eq!(engine_of(&out), Engine::Model);
    assert!(out.contains("stats.wall_secs="), "{out}");
}

// ---------------------------------------------------------------------------------------------
// Failure modes: refuse to guess rather than solve the wrong thing.
// ---------------------------------------------------------------------------------------------

#[test]
fn no_arguments_prints_usage_and_fails() {
    let out = einheit(&[]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("Usage: einheit [OPTIONS] <INSTANCE>"), "{err}");
    assert!(
        err.contains("lp"),
        "the usage must name the subcommand: {err}"
    );
}

#[test]
fn help_says_what_happens_to_integer_models() {
    let out = stdout_of(&["--help"]);
    assert!(out.contains("einheit lp"), "{out}");
    // clap wraps the long help to the terminal width, so a phrase can straddle a line break.
    let flat = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let says = if cfg!(feature = "mip") {
        "solved by branch and bound"
    } else {
        "this build has no `mip` feature"
    };
    assert!(
        flat.contains(says),
        "help must say what happens to integer models: {out}"
    );
    if cfg!(feature = "mip") {
        assert!(flat.contains("MILP is a preview"), "{out}");
        assert!(flat.contains("einheit mip --help"), "{out}");
    }
    assert!(!out.contains("einheit-mip"), "{out}");
}

#[test]
fn auto_mode_without_an_instance_is_an_error() {
    let out = einheit(&["--stats"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("<INSTANCE>"), "{err}");
}

/// A flag's VALUE is never taken for the instance, even when it names an existing model file.
///
/// Auto mode once found the instance by scanning the command line against a hand-kept list of
/// value-taking flags, and `--presolve-dump` was missing from it. Its value — an existing
/// continuous model here — was then classified in place of the real instance, and the integer
/// model named after it had its relaxation solved. The scan now reads the option table, so the
/// integer model is classified: the MIP parser takes it (and refuses `--presolve-dump`, an LP
/// option), or a build without `mip` refuses it.
#[test]
fn auto_mode_classifies_the_instance_not_a_flag_value() {
    let dump = write_fixture("dump-target.mps", CONTINUOUS_MPS);
    let mip = write_fixture("mip.mps", INTEGER_MPS);
    let out = einheit(&["--presolve-dump", arg(&dump), arg(&mip)]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success(),
        "the integer model's relaxation was solved:\n{stdout}"
    );
    if cfg!(feature = "mip") {
        assert!(err.contains("unknown flag \"--presolve-dump\""), "{err}");
    } else {
        assert!(err.contains("REFUSING"), "{err}");
    }
    assert!(!stdout.contains("Model status:"), "{stdout}");
}

/// The parser rejects an unrecognized flag as a FLAG rather than swallowing it as the instance
/// path. The message still names the flag, which is what the campaign gate's `--fingerprint`
/// capability probe greps for on an older binary.
#[test]
fn a_missing_instance_is_an_error_not_a_guess() {
    let out = einheit(&["lp", "/definitely/not/here.mps"]);
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("cannot read"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// ---------------------------------------------------------------------------------------------
// The solution file of a MIP solve.
// ---------------------------------------------------------------------------------------------

/// The value a `.sol` file gives `name`.
#[cfg(feature = "mip")]
#[track_caller]
fn sol_value(text: &str, name: &str) -> f64 {
    text.lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no `{name}` line:\n{text}"))
        .parse()
        .expect("f64 value")
}

/// `--solution-file` reaches the MIP search wherever `einheit --help` lists it: before the
/// instance, after it, and under `einheit mip`.
///
/// `einheit --help` is `einheit lp`'s option table, and an integer model is handed to the MIP
/// search's own parser. That parser had no `--solution-file`, so `einheit --solution-file x.sol
/// model.mps` on an integer model failed with `unknown flag "--solution-file"`.
#[cfg(feature = "mip")]
#[test]
fn an_integer_model_writes_its_solution_file() {
    let mip = write_fixture("sol-intg.mps", INTEGER_MPS);
    for (i, shape) in ["flag first", "flag last", "mip subcommand"]
        .iter()
        .enumerate()
    {
        let file = write_fixture(&format!("intg-{i}.sol"), "");
        let args: Vec<&str> = match i {
            0 => vec!["--solution-file", arg(&file), arg(&mip)],
            1 => vec![arg(&mip), "--solution-file", arg(&file)],
            _ => vec!["mip", arg(&mip), "--solution-file", arg(&file)],
        };
        let out = stdout_of(&args);
        assert!(out.contains("status=optimal"), "{shape}: {out}");
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(
            text.contains("# Model status: optimal\n"),
            "{shape}: {text}"
        );
        assert!(text.contains("# Objective value = -3\n"), "{shape}: {text}");
        assert!(
            (sol_value(&text, "X") - 1.0).abs() < 1e-6,
            "{shape}: {text}"
        );
        assert!(sol_value(&text, "Y").abs() < 1e-6, "{shape}: {text}");
    }
}

/// A `.json` path, or `--solution-format json`, gets the JSON form.
#[cfg(feature = "mip")]
#[test]
fn an_integer_model_writes_a_json_solution_file() {
    let mip = write_fixture("json-intg.mps", INTEGER_MPS);
    let by_extension = write_fixture("intg.json", "");
    let by_flag = write_fixture("intg-json.sol", "");
    stdout_of(&[arg(&mip), "--solution-file", arg(&by_extension)]);
    stdout_of(&[
        arg(&mip),
        "--solution-file",
        arg(&by_flag),
        "--solution-format",
        "json",
    ]);
    for file in [by_extension, by_flag] {
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains("\"status\": \"optimal\""), "{text}");
        assert!(text.contains("\"objective\": -3,"), "{text}");
        assert!(text.contains("\"columns\": {"), "{text}");
    }
}

/// A market-split model (Cornuéjols & Dawande 1998) as an optimization: binaries `x` hit the
/// targets `b` with the least total slack. `x = 0` is feasible, so the search has an incumbent
/// at once, and the LP bound sits at `0` while no point reaches it, so the proof takes far longer
/// than the test waits. The coefficients come from a fixed LCG.
#[cfg(all(feature = "mip", unix))]
fn market_split_mps(rows: usize, cols: usize) -> String {
    let mut seed: u64 = 0x5eed;
    let mut next = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % 100
    };
    let a: Vec<Vec<u64>> = (0..rows)
        .map(|_| (0..cols).map(|_| next()).collect())
        .collect();
    let mut mps = String::from("NAME msplit\nROWS\n N COST\n");
    for i in 0..rows {
        mps.push_str(&format!(" E R{i}\n"));
    }
    mps.push_str("COLUMNS\n M1 'MARKER' 'INTORG'\n");
    for j in 0..cols {
        for (i, row) in a.iter().enumerate() {
            mps.push_str(&format!(" X{j} R{i} {}\n", row[j]));
        }
    }
    mps.push_str(" M2 'MARKER' 'INTEND'\n");
    for i in 0..rows {
        mps.push_str(&format!(" SP{i} COST 1 R{i} 1\n SM{i} COST 1 R{i} -1\n"));
    }
    mps.push_str("RHS\n");
    for (i, row) in a.iter().enumerate() {
        mps.push_str(&format!(" B R{i} {}\n", row.iter().sum::<u64>() / 2));
    }
    mps.push_str("BOUNDS\n");
    for j in 0..cols {
        mps.push_str(&format!(" UP BND X{j} 1\n"));
    }
    mps.push_str("ENDATA\n");
    mps
}

/// Ctrl-C stops the search the way a limit does: it prints the result with status `stopped` and
/// writes the best incumbent to `--solution-file`. Without the handler SIGINT ended the process
/// and the file was never written.
#[cfg(all(feature = "mip", unix))]
#[test]
fn ctrl_c_writes_the_best_incumbent_to_the_solution_file() {
    use std::io::Read as _;
    use std::time::{Duration, Instant};

    let model = write_fixture("msplit.mps", &market_split_mps(5, 40));
    let file = write_fixture("msplit.sol", "");
    std::fs::remove_file(&file).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_einheit"))
        .args([arg(&model), "--solution-file", arg(&file)])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("the einheit binary runs");
    // Long enough for the handler to be installed and the search to hold an incumbent.
    std::thread::sleep(Duration::from_secs(3));
    assert!(
        child.try_wait().unwrap().is_none(),
        "the search ended before it was interrupted; the model is too easy"
    );
    let sent = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .expect("kill runs");
    assert!(sent.success());
    let deadline = Instant::now() + Duration::from_secs(60);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() > deadline {
            child.kill().unwrap();
            panic!("the search did not stop within 60 s of Ctrl-C");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let (mut stdout, mut stderr) = (String::new(), String::new());
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut stdout)
        .unwrap();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    assert!(status.success(), "{status:?}\nstderr:\n{stderr}");
    assert!(
        stdout.contains("status=stopped"),
        "{stdout}\nstderr:\n{stderr}"
    );
    assert!(stderr.contains("interrupted"), "{stderr}");
    let objective = mip_objective(&stdout);
    assert!(objective.is_finite(), "no incumbent: {stdout}");
    let text = std::fs::read_to_string(&file).expect("the solution file was written");
    assert!(text.contains("# Model status: stopped\n"), "{text}");
    assert!(
        text.contains(&format!("# Objective value = {objective}\n")),
        "{text}"
    );
    for j in 0..40 {
        let x = sol_value(&text, &format!("X{j}"));
        assert!(x.abs() < 1e-6 || (x - 1.0).abs() < 1e-6, "X{j} = {x}");
    }
}
