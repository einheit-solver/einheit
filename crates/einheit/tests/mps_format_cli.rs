//! **`--mps-format` CLI plumbing** — the usage strings advertised the flag and `VALUE_FLAGS`
//! listed it, but neither subcommand's parser had a match arm for it, so the binary exited with
//! `unknown flag '--mps-format'`. wired the library (`parse_mps_with`) and the docs but not
//! the CLI arms.
//!
//! Same shape as `dual_pin_cli.rs`, per the lever-gate flag-pin rule:
//!
//!   * both subcommands **accept** all three values and the run succeeds;
//!   * an invalid value **exits non-zero** — only rejecting a bad value proves the parser saw the
//!     flag at all (a swallowed flag still succeeds, consuming its value as a path);
//!   * the value is **threaded to the parser**, not merely accepted: an instance readable only
//!     fixed-column (a row name containing a blank, the `forplan` class) parses under
//!     `fixed` and `auto` but fails under `free` — accepted-and-inert would pass all three.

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

/// The fixed-only instance: row names `DEDO3 1R` / `DEDO3 2R` and column names `X 1` / `X 2`
/// contain blanks, so free-form tokenisation collapses them and the parse fails; the fixed column
/// positions read them exactly.
const BLANK_IN_NAME: &str = "\
NAME          BLANKY
ROWS
 N  COST
 E  DEDO3 1R
 E  DEDO3 2R
COLUMNS
    X 1       COST      1.0            DEDO3 1R  1.0
    X 1       DEDO3 2R  1.0
    X 2       COST      2.0            DEDO3 2R  1.0
RHS
    RHS       DEDO3 1R  4.0            DEDO3 2R  6.0
ENDATA
";

/// One file per (pid, tag): tests run on parallel threads in one process, so a pid-only name is
/// shared state — the `mip_cli_contract` shared-file race, avoided by keying on the test too.
fn write_blanky(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "einheit-mps-format-cli-{}-{tag}.mps",
        std::process::id()
    ));
    std::fs::write(&p, BLANK_IN_NAME).expect("fixture written");
    p
}

fn run(subcommand: &str, instance: &PathBuf, extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_einheit"))
        .arg(subcommand)
        .arg(instance)
        .args(extra)
        .output()
        .expect("einheit runs")
}

/// The MIP half of this moved out with its engine — `einheit-mip`'s own `cli_contract` test
/// carries the identical accept/reject pair against that binary, so the coverage moved rather
/// than being dropped.
#[test]
fn the_lp_subcommand_accepts_all_three_values_and_rejects_an_invalid_one() {
    let afiro = fixture_path("afiro.mps");
    for subcommand in ["lp"] {
        for value in ["free", "fixed", "auto"] {
            let out = run(subcommand, &afiro, &["--mps-format", value]);
            assert!(
                out.status.success(),
                "einheit {subcommand} --mps-format {value} should be accepted: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let bad = run(subcommand, &afiro, &["--mps-format", "loose"]);
        assert!(
            !bad.status.success(),
            "einheit {subcommand} must REJECT an invalid --mps-format value — accepting it means \
             the value was swallowed instead of parsed"
        );
        let stderr = String::from_utf8_lossy(&bad.stderr).into_owned();
        assert!(
            stderr.contains("free|fixed|auto"),
            "the rejection names the valid values, proving the flag itself was recognized \
             (an `unexpected argument` rejection is the defect): {stderr}"
        );
        assert!(
            !stderr.contains("unexpected argument"),
            "`unexpected argument` means the parser never saw --mps-format at all: {stderr}"
        );
    }
}

#[test]
fn the_value_is_threaded_to_the_parser_not_merely_accepted() {
    let blanky = write_blanky("threading");
    // Readable only fixed-column: `fixed` and `auto` (which falls back) parse it...
    for value in ["fixed", "auto"] {
        let out = run("lp", &blanky, &["--mps-format", value]);
        assert!(
            out.status.success(),
            "--mps-format {value} should parse the fixed-only instance: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    // ...and `free` must FAIL on it with a parse error. If all three succeed, the flag is
    // accepted but inert — the value never reached `parse_mps_with`.
    let free = run("lp", &blanky, &["--mps-format", "free"]);
    assert!(
        !free.status.success(),
        "--mps-format free must fail on a fixed-only instance — succeeding means the value \
         was not threaded to the parser"
    );
    let stderr = String::from_utf8_lossy(&free.stderr).into_owned();
    assert!(
        !stderr.contains("unexpected argument"),
        "the failure must be the parse, not the flag: {stderr}"
    );
    let _ = std::fs::remove_file(&blanky);
}
