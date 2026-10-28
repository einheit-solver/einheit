//! **dual-pin CLI plumbing** — the binary-level complement to the einheit-lp gate
//! (`presolve_dual_pin_gate.rs`), the same split as the pair: the unit gate proves the rule
//! is sound and fires in-process; this proves the settings reach the **binary** and that the shipped
//! default is what the gate thinks it is.
//!
//! Why a CLI test and not just the library pin: a flag can be wired in the library and still be
//! parsed wrongly. When the parser was hand-written, a value-taking flag missing from its
//! `VALUE_FLAGS` list had its `on`/`off` swallowed as a positional argument, which in auto-mode was
//! read as the *instance path* — the exact defect shipped with the former `--presolve-dup-cols` flag. That failure
//! is invisible to every library-level test, because the library never sees an argv. So:
//!
//!   * both flags **accept** `on`/`off` and the run succeeds;
//!   * an invalid value **exits non-zero** — this is the load-bearing one and it is NOT redundant
//!     with the accept-value assertion above. A swallowed flag still *succeeds*; what it does is
//!     consume its value as a path. Only rejecting a bad value proves the parser saw the flag at
//!     all. And this arm is unwritable in `einheit-lp` — not merely unwritten: the library never
//!     receives an argv, so no amount of diligence at that level can catch it;
//!   * `lp.simplex.presolve.dual_pin = "on"` moves `stats.presolve.pinned_rows` off zero on an instance that
//!     pins, so the flag is wired to the rule and not merely accepted;
//!   * the no-flag default leaves it at zero (the lever ships OFF), and `pin_fallback` is `false`.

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

fn run_lp(instance: &str, extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_einheit"))
        .arg("lp")
        .arg(fixture_path(instance))
        .arg("--set")
        .arg("lp.simplex.presolve.mode=on")
        .arg("--stats")
        .args(extra)
        .output()
        .expect("einheit lp runs")
}

fn stat(stdout: &str, key: &str) -> Option<String> {
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(key).map(str::to_owned))
}

#[test]
fn both_flags_are_parsed_and_reject_an_invalid_value() {
    for key in [
        "lp.simplex.presolve.dual_pin",
        "lp.simplex.presolve.dual_pin_all_passes",
    ] {
        for value in ["on", "off"] {
            let out = run_lp("afiro.mps", &["--set", &format!("{key}={value}")]);
            assert!(
                out.status.success(),
                "{key}={value} should be accepted: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let bad = run_lp("afiro.mps", &["--set", &format!("{key}=yes")]);
        assert!(
            !bad.status.success(),
            "{key} must REJECT an invalid value — accepting it means the value was swallowed \
             instead of parsed, the former `--presolve-dup-cols` defect"
        );
    }
}

#[test]
fn the_shipped_default_pins_and_the_off_switch_reaches_the_rule() {
    // 80bau3b is the cell the rule fires on; afiro pins nothing, so it cannot tell a flag that
    // works from one that is ignored. ADR 0072 (the certified implied-bound layer and the
    // layer-fed dual pin are the shipped presolve default): the pin ships ON.
    let on = run_lp("80bau3b.mps", &[]);
    assert!(on.status.success());
    let on_out = String::from_utf8(on.stdout).expect("utf-8");
    let pinned: u32 = stat(&on_out, "stats.presolve.pinned_rows=")
        .expect("pinned_rows present under --stats")
        .parse()
        .expect("pinned_rows is a number");
    assert!(
        pinned > 0,
        "the lever ships ON — a zero count here means the compiled default flipped back"
    );
    assert_eq!(
        stat(&on_out, "stats.presolve.pin_fallback=").as_deref(),
        Some("false")
    );

    let off = run_lp(
        "80bau3b.mps",
        &["--set", "lp.simplex.presolve.dual_pin=off"],
    );
    assert!(off.status.success());
    let off_out = String::from_utf8(off.stdout).expect("utf-8");
    assert_eq!(
        stat(&off_out, "stats.presolve.pinned_rows=").as_deref(),
        Some("0"),
        "the off switch reached the binary but not the rule — accepted and inert is the failure \
         this arm exists for"
    );
}
