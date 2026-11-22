//! **The MILP preview through `einheit`**, on the real binary: the MIP search's own options with
//! no subcommand, the preview notice and its suppression, `einheit mip --help`, `einheit config`'s
//! `mip.*` keys, and the same search whether `einheit` detects the integer model or `einheit mip`
//! is asked for.

#![cfg(feature = "mip")]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The notice a MIP solve prints on stderr.
const NOTICE: &str = "einheit: MILP is a preview — interfaces and defaults may change.";

/// min −3x − 2y  s.t.  3x + 4y ≤ 6,  x, y ∈ {0, 1}. Relaxation −4.5; integer optimum −3 at (1, 0).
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

/// A file under a directory of this test process's own, so parallel test binaries never share one.
/// The progress table prints the path, so the directory's name must not say `einheit-mip`.
fn fixture(name: &str, body: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("einheit-milp-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, body).unwrap();
    path
}

fn run(bin: &Path, args: &[&str]) -> Output {
    Command::new(bin)
        .args(args)
        .output()
        .expect("the binary runs")
}

fn einheit(args: &[&str]) -> Output {
    run(Path::new(env!("CARGO_BIN_EXE_einheit")), args)
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[track_caller]
fn ok(out: &Output) -> (String, String) {
    let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
    assert!(
        out.status.success(),
        "exit {:?}\n{stdout}\n{stderr}",
        out.status
    );
    (stdout, stderr)
}

fn arg(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

/// `key=value` off the MIP contract.
#[track_caller]
fn value<'a>(stdout: &'a str, key: &str) -> &'a str {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
        .unwrap_or_else(|| panic!("no `{key}=` line:\n{stdout}"))
}

/// The threads a solve's `--stats` reports: its racers, plus the heuristics worker, which takes
/// one racer's thread.
fn threads(stdout: &str) -> usize {
    let racers: usize = value(stdout, "stats.racers").parse().unwrap();
    racers + usize::from(value(stdout, "stats.heur_worker") == "on")
}

/// The MIP search's own options reach its parser with no subcommand: `einheit lp`'s table has no
/// `--node-limit` or `mip.*` keys, and an LP parse would refuse every one.
#[test]
fn the_search_options_work_without_a_subcommand() {
    let path = fixture("opts.mps", INTEGER_MPS);
    let (stdout, _) = ok(&einheit(&[
        "--node-limit",
        "1000",
        arg(&path),
        "--set",
        "mip.racers=1",
        "--set",
        "mip.branching.use=most-fractional",
        "--stats",
    ]));
    assert_eq!(value(&stdout, "status"), "optimal");
    assert_eq!(value(&stdout, "objective").parse::<f64>().unwrap(), -3.0);
    assert_eq!(value(&stdout, "stats.racers"), "1");
}

/// A MIP solve prints the notice on stderr, once, and never on stdout, which carries the contract.
#[test]
fn a_mip_solve_prints_the_preview_notice_on_stderr() {
    let path = fixture("notice.mps", INTEGER_MPS);
    for argv in [vec![arg(&path)], vec!["mip", arg(&path)]] {
        let (stdout, stderr) = ok(&einheit(&argv));
        assert_eq!(stderr.matches(NOTICE).count(), 1, "{argv:?}: {stderr}");
        assert!(!stdout.contains("preview"), "{argv:?}: {stdout}");
    }
}

/// Nothing a MIP solve prints names `einheit-mip`, a binary the release no longer contains: not the
/// notes, the progress table, its summary or the HUD. Each display is asked for by name, since with
/// stderr on a pipe `auto` prints none, and each must name the command it ran under instead.
#[test]
fn no_output_names_the_deleted_einheit_mip_binary() {
    let path = fixture("names.mps", INTEGER_MPS);
    for (argv, says) in [
        (
            vec!["mip", arg(&path), "--output", "familiar"],
            "einheit mip: optimal",
        ),
        (
            vec![arg(&path), "--output", "familiar"],
            "einheit mip: optimal",
        ),
        // Local-MIP off: the HUD names the command in its frames, and with Local-MIP's point the
        // cutoff probe can prove this model before the root LP ends, so that no frame is drawn.
        (
            vec![
                "mip",
                arg(&path),
                "--output",
                "fancy",
                "--color",
                "never",
                "--set",
                "mip.heuristics.local_mip.enabled=false",
            ],
            "einheit mip",
        ),
    ] {
        let (stdout, stderr) = ok(&einheit(&argv));
        assert!(
            stderr.contains(says),
            "{argv:?} must say `{says}`: {stderr}"
        );
        assert!(!stderr.contains("einheit-mip"), "{argv:?}: {stderr}");
        assert!(!stdout.contains("einheit-mip"), "{argv:?}: {stdout}");
    }
}

/// An LP solve prints no notice: it is the MILP engine's.
#[test]
fn an_lp_solve_prints_no_notice() {
    let path = fixture("relax.mps", INTEGER_MPS);
    let (_, stderr) = ok(&einheit(&["lp", arg(&path)]));
    assert!(!stderr.contains(NOTICE), "{stderr}");
}

/// `cli.preview_notice = false` turns the notice off, from `--set` and from a `--config` file.
#[test]
fn the_notice_is_suppressed_by_the_setting() {
    let path = fixture("quiet.mps", INTEGER_MPS);
    let config = fixture("quiet.toml", "[cli]\npreview_notice = false\n");
    for argv in [
        vec![arg(&path), "--set", "cli.preview_notice=false"],
        vec!["mip", arg(&path), "--config", arg(&config)],
    ] {
        let (stdout, stderr) = ok(&einheit(&argv));
        assert!(!stderr.contains(NOTICE), "{argv:?}: {stderr}");
        assert_eq!(value(&stdout, "status"), "optimal", "{argv:?}");
    }
    // A value that is not a bool is refused, not read as "on".
    let out = einheit(&[arg(&path), "--set", "cli.preview_notice=no"]);
    assert!(!out.status.success());
    assert!(
        text(&out.stderr).contains("takes true or false"),
        "{}",
        text(&out.stderr)
    );
}

/// An LP setting on a MIP solve is refused with the reason, not ignored: the search does not read
/// the `lp.*` tree.
#[test]
fn an_lp_setting_on_a_mip_solve_is_refused() {
    let path = fixture("lpkey.mps", INTEGER_MPS);
    let out = einheit(&[arg(&path), "--set", "lp.simplex.presolve.mode=off"]);
    assert!(!out.status.success());
    let err = text(&out.stderr);
    assert!(err.contains("does not read the `lp.*`"), "{err}");
    assert!(err.contains("einheit lp"), "{err}");
    assert!(
        !text(&out.stdout).contains("status="),
        "{}",
        text(&out.stdout)
    );
}

/// A continuous model: min −x  s.t.  x ≤ 4.
const CONTINUOUS_MPS: &str =
    "NAME c\nROWS\n N COST\n L CAP\nCOLUMNS\n X COST -1.0 CAP 1.0\nRHS\n R CAP 4.0\nENDATA\n";

/// `-c`/`--config` and `-s`/`--set` reach the MIP search in every spelling, through `einheit mip`
/// and through `einheit` on an integer model, and a search option's `mip.*` setting takes effect:
/// the threads `--stats` reports are the ones the setting asked for.
#[test]
fn config_and_set_reach_the_mip_search() {
    let path = fixture("settings.mps", INTEGER_MPS);
    let config = fixture("racers.toml", "[mip]\nracers = 3\n");
    let (p, c) = (arg(&path), arg(&config));
    let glued_config = format!("--config={c}");
    for argv in [
        vec!["mip", p, "-c", c, "--stats"],
        vec!["mip", p, &glued_config, "--stats"],
        vec![p, "-c", c, "--stats"],
        vec![p, "-s", "mip.racers=3", "--stats"],
        vec!["mip", p, "-smip.racers=3", "--stats"],
        vec![p, "--set=mip.racers=3", "--stats"],
        // Settings, and `--racers` with its setting, apply left to right.
        vec![p, "--racers", "1", "-s", "mip.racers=3", "--stats"],
        vec![p, "-s", "mip.racers=1", "--racers", "3", "--stats"],
        vec![p, "--set", "mip.racers=1", "-s", "mip.racers=3", "--stats"],
        vec![p, "-s", "mip.racers=1", "--set", "mip.racers=3", "--stats"],
    ] {
        let (stdout, _) = ok(&einheit(&argv));
        assert_eq!(value(&stdout, "status"), "optimal", "{argv:?}");
        assert_eq!(threads(&stdout), 3, "{argv:?}");
    }
    let out = einheit(&[p, "-s", "mip.racers=0"]);
    assert!(!out.status.success());
    assert!(
        text(&out.stderr).contains("`mip.racers`"),
        "{}",
        text(&out.stderr)
    );
}

/// A flag a `mip.*` setting replaced is refused, with the setting to use named, both under
/// `einheit mip` and when `einheit` picks the MIP search from the model: a command line from
/// before the move stops on its first run instead of solving with the default.
#[test]
fn a_former_search_flag_is_refused_with_its_setting_named() {
    let path = fixture("former.mps", INTEGER_MPS);
    for argv in [
        vec!["mip", arg(&path), "--presolve", "off"],
        vec![arg(&path), "--probing", "off"],
        vec!["mip", arg(&path), "--root-cuts", "off"],
        vec!["mip", arg(&path), "--brancher", "pseudocost"],
    ] {
        let out = einheit(&argv);
        assert!(!out.status.success(), "{argv:?} was accepted");
        let err = text(&out.stderr);
        assert!(
            err.contains("is now the solver setting `mip.") && err.contains("--set mip."),
            "{argv:?}: {err}"
        );
        assert!(
            !err.contains("cannot read"),
            "{argv:?} read the model: {err}"
        );
    }
}

/// One settings file holds both engines' settings: `einheit lp` reads its `lp.*` keys and leaves
/// the `[mip]` table alone, and a MIP solve reads its `mip.*` keys and leaves the `[lp]` table
/// alone.
#[test]
fn one_file_serves_both_engines() {
    let int = fixture("both.mps", INTEGER_MPS);
    let cont = fixture("both-cont.mps", CONTINUOUS_MPS);
    let both = fixture(
        "both.toml",
        "[lp.simplex.presolve]\nmode = \"off\"\n\n[mip]\nracers = 3\n",
    );
    let (stdout, _) = ok(&einheit(&["mip", arg(&int), "-c", arg(&both), "--stats"]));
    assert_eq!(threads(&stdout), 3);
    let (stdout, _) = ok(&einheit(&[arg(&int), "-c", arg(&both), "--stats"]));
    assert_eq!(threads(&stdout), 3);
    ok(&einheit(&["lp", arg(&cont), "-c", arg(&both)]));
    ok(&einheit(&[arg(&cont), "-c", arg(&both)]));
    // `einheit lp` read its key: `einheit config` prints it live, and a bad value is refused.
    let (stdout, _) = ok(&einheit(&["config", "-c", arg(&both)]));
    assert!(stdout.lines().any(|l| l == "mode = \"off\""), "{stdout}");
    let bad = fixture(
        "both-bad.toml",
        "[lp.simplex.presolve]\nmode = \"nonsense\"\n\n[mip]\nracers = 3\n",
    );
    let out = einheit(&["lp", arg(&cont), "-c", arg(&bad)]);
    assert!(!out.status.success());
    assert!(
        text(&out.stderr).contains("lp.simplex.presolve.mode"),
        "{}",
        text(&out.stderr)
    );
    // The MIP solve leaves the `[lp]` table, a bad value included, to `einheit lp`.
    ok(&einheit(&["mip", arg(&int), "-c", arg(&bad)]));
    // An `mip.*` `--set` on an LP solve is refused, naming the engine that reads it.
    let out = einheit(&["lp", arg(&cont), "-s", "mip.racers=3"]);
    assert!(!out.status.success());
    assert!(
        text(&out.stderr).contains("setting of the MIP search"),
        "{}",
        text(&out.stderr)
    );
}

/// `einheit mip --help` and `-h` print the search's options under their headings; no arguments
/// print the help on stderr and fail.
#[test]
fn mip_help_lists_the_search_options() {
    for flag in ["--help", "-h"] {
        let (stdout, _) = ok(&einheit(&["mip", flag]));
        assert!(
            stdout.contains("Usage: einheit mip [OPTIONS] <INSTANCE>"),
            "{stdout}"
        );
        assert!(stdout.contains("Parallelism:"), "{stdout}");
        assert!(stdout.contains("--node-limit <N>"), "{stdout}");
    }
    let out = einheit(&["mip"]);
    assert!(!out.status.success());
    assert!(
        text(&out.stderr).contains("Usage: einheit mip"),
        "{}",
        text(&out.stderr)
    );
}

/// `--help` lists `mip`.
#[test]
fn help_lists_mip() {
    let (help, _) = ok(&einheit(&["--help"]));
    assert!(
        help.lines().any(|l| l.trim_start().starts_with("mip ")),
        "{help}"
    );
}

/// `einheit config` prints the `mip.*` keys after the LP tree, every line a comment, so the file
/// still loads back to the defaults.
#[test]
fn config_prints_the_mip_keys_commented() {
    let (stdout, _) = ok(&einheit(&["config"]));
    for line in [
        "# [cli]",
        "# [mip]",
        "# [mip.branching]",
        "# [mip.cuts.\"<plugin>.<item>\"]",
        "# [mip.heuristics.\"<plugin>.<item>\"]",
        "# [mip.lazy.\"<plugin>.<item>\"]",
        "# [mip.heuristics.pump_dp4]",
    ] {
        assert!(stdout.lines().any(|l| l == line), "no `{line}`:\n{stdout}");
    }
    assert!(
        stdout.lines().any(|l| l.starts_with("# preview_notice = ")),
        "no `preview_notice`:\n{stdout}"
    );
    let tail = &stdout[stdout.find("# [cli]").unwrap()..];
    assert!(
        tail.lines().all(|l| l.is_empty() || l.starts_with('#')),
        "a live mip line would not load into `einheit lp --config`:\n{tail}"
    );
    for line in ["# [mip.probing]", "# racers = \"auto\"", "# rounds = "] {
        assert!(
            stdout.lines().any(|l| l.starts_with(line)),
            "no `{line}`:\n{stdout}"
        );
    }
    let file = fixture("printed.toml", &stdout);
    let cont = fixture("cont.mps", CONTINUOUS_MPS);
    ok(&einheit(&["lp", arg(&cont), "--config", arg(&file)]));
}

/// `einheit config` prints the `mip.*` settings a `--set` or a `--config` file gave as live lines
/// under live table headers, so the printed file reproduces the MIP run. It once refused a
/// `mip.*` `--set` as `einheit lp` does and dropped a file's `[mip]` table without a word.
#[test]
fn config_prints_the_mip_settings_a_run_gave_live() {
    let mip = |table: &toml::Table, key: &str| table["mip"][key].clone();
    let (stdout, _) = ok(&einheit(&["config", "--set", "mip.racers=1"]));
    let printed: toml::Table = stdout.parse().expect("the printed file is TOML");
    assert_eq!(mip(&printed, "racers").as_integer(), Some(1), "{stdout}");
    assert!(stdout.lines().any(|l| l == "[mip]"), "{stdout}");

    let file = fixture(
        "mip-settings.toml",
        "[mip]\nracers = 2\n\n[mip.branching]\nuse = \"pseudocost\"\n",
    );
    let (stdout, _) = ok(&einheit(&["config", "--config", arg(&file)]));
    let printed: toml::Table = stdout.parse().expect("the printed file is TOML");
    assert_eq!(mip(&printed, "racers").as_integer(), Some(2), "{stdout}");
    assert_eq!(
        printed["mip"]["branching"]["use"].as_str(),
        Some("pseudocost"),
        "{stdout}"
    );
    // The printed file reproduces itself, and both engines load it.
    let again = fixture("mip-printed.toml", &stdout);
    let (reprinted, _) = ok(&einheit(&["config", "--config", arg(&again)]));
    assert_eq!(reprinted, stdout);
    let int = fixture("mip-printed.mps", INTEGER_MPS);
    let (solved, _) = ok(&einheit(&["mip", arg(&int), "-c", arg(&again), "--stats"]));
    assert_eq!(threads(&solved), 2);
    let cont = fixture("mip-printed-cont.mps", CONTINUOUS_MPS);
    ok(&einheit(&["lp", arg(&cont), "-c", arg(&again)]));

    // Left to right: the file after the `--set` wins.
    let (stdout, _) = ok(&einheit(&[
        "config",
        "--set",
        "mip.racers=1",
        "--config",
        arg(&file),
    ]));
    let printed: toml::Table = stdout.parse().expect("the printed file is TOML");
    assert_eq!(mip(&printed, "racers").as_integer(), Some(2), "{stdout}");

    // A value the search refuses is refused here, before anything is printed.
    let out = einheit(&["config", "--set", "mip.racers=many"]);
    assert!(!out.status.success());
    assert!(out.stdout.is_empty(), "{}", text(&out.stdout));
    assert!(
        text(&out.stderr).contains("racers"),
        "{}",
        text(&out.stderr)
    );
}

/// The test instance cache's copy of `rel` (`EINHEIT_TEST_CACHE`, this checkout's, then the main
/// checkout's, since a worktree does not carry the gitignored cache).
fn cached(rel: &str) -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut candidates = Vec::new();
    if let Some(root) = std::env::var_os("EINHEIT_TEST_CACHE") {
        candidates.push(PathBuf::from(root).join(rel));
    }
    candidates.push(manifest.join("tests/cache").join(rel));
    if let Ok(out) = Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .current_dir(&manifest)
        .output()
        && let Some(main) = PathBuf::from(text(&out.stdout).trim()).parent()
    {
        candidates.push(main.join("crates/einheit/tests/cache").join(rel));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// `einheit model.mps` on an integer model runs the same search as `einheit mip model.mps`: on
/// gr4x6 (MIPLIB 2017, optimum 202.35) at one racer, the same status, objective, node count and
/// simplex iterations. The first reads the model to choose the engine and hands it over; the
/// second reads it in the MIP parser.
#[test]
fn the_detected_and_the_forced_mip_run_the_same_search() {
    let Some(path) = cached("node-lp-work/gr4x6.mps") else {
        let note = "node-lp-work/gr4x6.mps not found in the test instance cache — run `cargo run \
                    -p einheit --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    // One racer: with several, the node count varies run to run.
    let argv = [arg(&path), "--set", "mip.racers=1", "--stats"];
    let (ours, _) = ok(&einheit(&argv));
    let forced: Vec<&str> = std::iter::once("mip").chain(argv).collect();
    let (theirs, _) = ok(&einheit(&forced));
    for key in [
        "status",
        "objective",
        "stats.nodes",
        "stats.lp_iters",
        "fp.obj_bits",
    ] {
        assert_eq!(value(&ours, key), value(&theirs, key), "{key}");
    }
    assert_eq!(value(&ours, "status"), "optimal");
    assert!((value(&ours, "objective").parse::<f64>().unwrap() - 202.35).abs() < 1e-6);
}

/// An MPS file with an `INDICATORS` section (MIPLIB 2017's `oocsp-racks030f7cci` has one) is read
/// and searched with the indicator enforced, with and without the `mip` subcommand: `min −x + 7z`,
/// `z = 0 ⇒ x ≤ 4`, optimum `−4`. Ignoring the indicator would give `−10`.
#[test]
fn an_indicators_section_is_read_and_enforced() {
    let body = "\
NAME IND
ROWS
 N COST
 L CAP
 L IND
COLUMNS
 X COST -1 CAP 1
 X IND 1
 M1 'MARKER' 'INTORG'
 Z COST 7
 M2 'MARKER' 'INTEND'
RHS
 RHS CAP 10 IND 4
BOUNDS
 UP B X 10
 UP B Z 1
INDICATORS
 IF IND Z 0
ENDATA
";
    let path = fixture("indicator.mps", body);
    for args in [vec!["mip", arg(&path)], vec![arg(&path)]] {
        let (stdout, _) = ok(&einheit(&args));
        assert_eq!(value(&stdout, "status"), "optimal", "{args:?}\n{stdout}");
        let obj: f64 = value(&stdout, "objective").parse().unwrap();
        assert!(
            (obj + 4.0).abs() < 1e-6,
            "{args:?}: objective {obj}\n{stdout}"
        );
    }
}
