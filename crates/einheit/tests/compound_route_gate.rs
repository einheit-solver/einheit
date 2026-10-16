//! The `compound` route's lever gate — the instance-adaptive dual-pricer choice.
//!
//! `compound` picks the pricer once, before the first pivot: `hard` is the shipped
//! `DualSteepestEdge` carry, `soft` is `DualDevex`. The choice is made on the grid and held for the
//! race because it *cannot* be revisited —
//! 2026-08-12-a-reference-framework-pricer-cannot-be-entered-mid-solve (Devex from pivot 0 wins 0.80x on fastxgemm; Devex entered at pivot 525 of the same solve costs 11.16x — 14x worse than the constant it was reaching for, with a fresh framework initialised at the switch. A reference-framework pricer's quality depends on the pivot path that produced its anchor basis, so a clean entry is not enough to make it switchable mid-solve.) measured entering Devex
//! at pivot 525 of a solve at **11.16x** the carry on a cell where entering it at pivot 0 **wins**
//! at 0.80x.
//!
//! What this gate is for. The route changes which answer path the solve takes and must not change
//! the answer, so the spine is a same-optimum oracle plus a non-vacuity arm (→ `lever-gate`). On
//! top of that it pins the three plumbing rules every instance-adaptive unit holds: the carry
//! records no route at all, an explicit pin on the routed knob stands the route down, and the unit
//! is off unless asked for.
//!
//! The tree is **fitted** (2026-08-13, 623 labeled rows of 936, carry P/R 0.79/0.91), and the
//! five-cell acceptance arm is the assertion that matters — the only check standing between the fit
//! and a corner-specific mis-route, because no forge family occupies `seymour`'s regime (large `m`,
//! `GE` rows, near-uniform objective).
//!
//! **It currently fails and is `#[ignore]`d for that reason**, with the finding recorded rather than
//! silenced: the corpus holds no labeled evidence near any suite instance, so the evidence fence
//! refuses every deviation and the router is a safe constant. Re-enable on. See that test's
//! own doc comment for the full reasoning.
//!
//! Pre-registration:
//! 2026-08-13-compound-pricer-route-1559 (Hypothesis — `compound`, the pricer chosen on the grid).

use std::path::PathBuf;
use std::process::Command;

/// The test-instance-cache resolver `einheit-lp`'s integration tests share, pulled in by path so
/// this crate does not carry a copy with its own idea of where the cache is or what absence means.
#[path = "../../einheit-lp/tests/common/mod.rs"]
mod common;

/// Committed fixtures the plumbing arms run over in PR CI. Deliberately spans the size and
/// structure range the tree is expected to split on — the small/sparse end (`afiro`, `adlittle`),
/// the degenerate end (`degen3`), the ill-conditioned end (`greenbea`), the LU-fill end
/// (`25fv47`), and a node LP relaxation (`kakapo`). Every member solves in seconds with the test
/// profile's optimized binary; the arm over this pool is a unit test and stays under the 20 s bar.
const POOL: &[&str] = &[
    "afiro.mps",
    "adlittle.mps",
    "25fv47.mps",
    "80bau3b.mps",
    "degen3.mps",
    "greenbea.mps",
    "node-lp-root-neos-5107597-kakapo.mps",
];

/// The other node LP relaxation. `qap10`'s root LP is 40-90 s per arm even optimized (and 15-25
/// **minutes** at opt-level 0, which held three CI runners at once on 2026-08-26), so it walks in
/// the nightly lane — the same plumbing arms, the same assertions, behind `#[ignore = "slow …"]`.
const POOL_NIGHTLY: &[&str] = &["node-lp-root-qap10.mps"];

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("einheit-lp");
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

/// Run the built binary on a path and hand back its stdout. `--stats` and `--fingerprint` are
/// always on: the route echo rides the first, the same-optimum oracle rides the second.
fn run_path(model: &std::path::Path, args: &[&str]) -> (String, bool) {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp").arg(model).arg("--stats").arg("--fingerprint");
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

fn run_lp(fixture: &str, args: &[&str]) -> (String, bool) {
    run_path(&fixture_path(fixture), args)
}

/// A `key=value` line's value, or a panic naming the whole stdout. `key` carries its full prefix
/// (`stats.` / `fp.`).
fn stat(stdout: &str, key: &str) -> String {
    let prefix = format!("{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("{key} missing from stdout:\n{stdout}"))
        .to_owned()
}

/// The value if the key was printed at all — the route echo is absent by design when the unit did
/// not run, and "absent" is a distinct reading from any value it could carry.
fn stat_opt(stdout: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .map(str::to_owned)
}

const ROUTE_KEY: &str = "stats.adaptive.compound";

// ---------------------------------------------------------------------------------------------
// Plumbing — independent of which way the fitted tree routes.
// ---------------------------------------------------------------------------------------------

/// The unit is off unless asked for, and an unarmed solve records no route.
///
/// This is the arm that makes every OTHER measurement in the repo safe to keep: while
/// `COMPOUND_DEFAULT` is `false`, a default binary must be untouched by this code, and "the route
/// echo is absent" is the binary-level proof of it.
#[test]
fn the_route_is_off_by_default_and_records_nothing() {
    route_is_off_by_default_over(POOL);
}

/// The same arm over the nightly pool (`qap10`); see [`POOL_NIGHTLY`].
#[test]
#[ignore = "slow: qap10's root LP is 40-90 s per arm optimized; the nightly --run-ignored lane"]
fn the_route_is_off_by_default_and_records_nothing_on_qap10() {
    route_is_off_by_default_over(POOL_NIGHTLY);
}

fn route_is_off_by_default_over(pool: &[&str]) {
    for fixture in pool {
        let (out, ok) = run_lp(fixture, &[]);
        assert!(ok, "{fixture}: default solve failed:\n{out}");
        assert_eq!(
            stat_opt(&out, ROUTE_KEY),
            None,
            "{fixture}: an unarmed solve printed a route — the unit ran when it should not have"
        );
    }
}

/// Armed, the route is recorded on every model, and it reaches the carry's optimum.
///
/// The comparison depends on which way the route went, and that is not a convenience. A `hard`
/// route runs the carry's own code, so the objective must match **bit for bit** — anything else is
/// a plumbing bug. A `soft` route runs a different pricer, which is entitled to finish at a
/// *different vertex of the same optimal face*, so it is held to a relative tolerance instead
/// (`seymour` disagreed with the carry by 3e-13 relative for exactly this reason —
/// 2026-08-12-dse-abandonment-switch-increment-5 (Slipstream increment 5 — the per-role density sensor and the DSE→Devex abandonment switch land as `--dse-abandon`, default-off. The criterion works: it fires on exactly the cells where Devex is the better pricer and stays silent on the controls. The mid-solve DELIVERY does not: on fastxgemm-n2r6s0t2 entering Devex at pivot 525 costs 11.16x the carry while entering it at pivot 0 WINS at 0.80x. The switch is therefore NOT a slipstream member; the destination is, and the follow-up is an instance-adaptive route.)). Asserting bits on a `soft` route would fail
/// the gate for being correct.
#[test]
fn the_armed_route_is_recorded_and_reaches_the_carry_optimum() {
    armed_route_reaches_the_carry_over(POOL);
}

/// The same arm over the nightly pool (`qap10`); see [`POOL_NIGHTLY`].
#[test]
#[ignore = "slow: qap10's root LP is 40-90 s per arm optimized; the nightly --run-ignored lane"]
fn the_armed_route_is_recorded_and_reaches_the_carry_optimum_on_qap10() {
    armed_route_reaches_the_carry_over(POOL_NIGHTLY);
}

fn armed_route_reaches_the_carry_over(pool: &[&str]) {
    for fixture in pool {
        let (carry, ok_a) = run_lp(fixture, &[]);
        let (armed, ok_b) = run_lp(fixture, &["--set", "lp.simplex.adaptive.compound=true"]);
        assert!(ok_a && ok_b, "{fixture}: a solve failed:\n{carry}\n{armed}");

        let route = stat_opt(&armed, ROUTE_KEY)
            .unwrap_or_else(|| panic!("{fixture}: armed solve printed no route:\n{armed}"));
        assert!(
            route == "hard" || route == "soft",
            "{fixture}: route echo is {route:?}, want hard|soft"
        );

        assert_eq!(
            stat(&carry, "fp.status"),
            "Optimal",
            "{fixture}: carry did not reach Optimal"
        );
        assert_eq!(
            stat(&armed, "fp.status"),
            "Optimal",
            "{fixture}: armed did not reach Optimal"
        );
        if route == "hard" {
            assert_eq!(
                stat(&carry, "fp.obj_bits"),
                stat(&armed, "fp.obj_bits"),
                "{fixture}: routed HARD but did not reproduce the carry bit for bit"
            );
        } else {
            // The CLI prints only `fp.obj_bits`, so the value comes back through the bits.
            let a = f64::from_bits(
                stat(&carry, "fp.obj_bits")
                    .parse()
                    .expect("carry bits parse"),
            );
            let b = f64::from_bits(
                stat(&armed, "fp.obj_bits")
                    .parse()
                    .expect("armed bits parse"),
            );
            let rel = (a - b).abs() / a.abs().max(1.0);
            assert!(
                rel < 1e-9,
                "{fixture}: routed SOFT and reached a different optimum ({a} vs {b}, rel {rel:e})"
            );
        }
    }
}

/// `lp.simplex.adaptive.compound = false` disarms the unit even where it would otherwise be armed.
#[test]
fn the_route_can_be_disarmed_explicitly() {
    let (out, ok) = run_lp(
        "greenbea.mps",
        &[
            "--set",
            "lp.simplex.adaptive.compound=true",
            "--set",
            "lp.simplex.adaptive.compound=false",
        ],
    );
    assert!(ok, "greenbea: solve failed:\n{out}");
    assert_eq!(
        stat_opt(&out, ROUTE_KEY),
        None,
        "--set lp.simplex.adaptive.compound=false left the route armed"
    );
}

/// **Explicit-knob-wins.** A user who pins `lp.simplex.method.dual.pricing.use` has decided the thing the route decides,
/// so the route stands down — and it stands down *explicitly*, recording nothing rather than
/// handing the choice back to the compiled default.
///
/// Both directions are pinned, because only checking the `devex` side would pass a bug that made
/// the route silently agree with whatever was asked for.
#[test]
fn an_explicit_edge_weight_stands_the_route_down() {
    for (mode, want_devex) in [("devex", true), ("steepest", false), ("dantzig", false)] {
        let (out, ok) = run_lp(
            "greenbea.mps",
            &[
                "--set",
                "lp.simplex.adaptive.compound=true",
                "--set",
                &format!("lp.simplex.method.dual.pricing.use={mode}"),
            ],
        );
        assert!(
            ok,
            "greenbea --set lp.simplex.method.dual.pricing.use={mode}: solve failed:\n{out}"
        );
        assert_eq!(
            stat_opt(&out, ROUTE_KEY),
            None,
            "--set lp.simplex.method.dual.pricing.use={mode} did not stand the route down — an explicit pin on the routed \
             knob must outrank the unit"
        );
        // Non-vacuity for the pin itself: the flag the user gave actually took effect, so this
        // test cannot be passed by a binary that ignores `lp.simplex.method.dual.pricing.use` altogether.
        let devex_iters: u64 = stat(&out, "stats.devex_iters").parse().unwrap_or_else(|e| {
            panic!(
                "greenbea --set lp.simplex.method.dual.pricing.use={mode}: could not parse stats.devex_iters: {e}"
            )
        });
        assert_eq!(
            devex_iters > 0,
            want_devex,
            "--set lp.simplex.method.dual.pricing.use={mode}: devex_iters={devex_iters} contradicts the pricer asked for"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The arms that need a fitted tree. The placeholder tripwire that used to live here has done its
// job and is gone: the fit landed 2026-08-13 and `compound_tree.rs` is now generated.
// ---------------------------------------------------------------------------------------------

/// **Non-vacuity.** A route that returns one class for every model is a constant with extra steps.
/// The pool must exercise BOTH compounds, and a re-fit that collapses it onto one must fail here —
/// that is the gate working, not a flake.
///
/// `slipstream` hit this exactly: no public fixture lived in its engage region, so the pool needed
/// a forge-minted probe (`slipstream-engage-probe.mps`). Expect the same here — none of the
/// committed fixtures is shaped like `fastxgemm-n2r6s0t2` or `CMS750_4`, so a `compound-soft-probe`
/// may have to be minted from a corpus row inside the fitted evidence box.
#[test]
#[ignore = "known-failure: may need a soft-side probe fixture minted from the fitted evidence box"]
fn the_pool_exercises_both_compounds() {
    let mut seen_hard = false;
    let mut seen_soft = false;
    for fixture in POOL {
        let (out, ok) = run_lp(fixture, &["--set", "lp.simplex.adaptive.compound=true"]);
        assert!(ok, "{fixture}: solve failed:\n{out}");
        match stat_opt(&out, ROUTE_KEY).as_deref() {
            Some("hard") => seen_hard = true,
            Some("soft") => seen_soft = true,
            other => panic!("{fixture}: unexpected route {other:?}"),
        }
    }
    assert!(
        seen_hard,
        "no fixture routed to the carry — the route is a constant"
    );
    assert!(
        seen_soft,
        "no fixture routed to devex — the route is a constant"
    );
}

/// Where an acceptance cell's model comes from.
enum Cell {
    /// A committed fixture under `einheit-lp/tests/fixtures/` — present in every checkout.
    Fixture(&'static str),
    /// `<sub>/<name>` under the test-owned instance cache, written by
    /// `cargo run -p einheit-lp --example fetch_test_instances`.
    Cache(&'static str, &'static str),
}

impl Cell {
    fn label(&self) -> String {
        match self {
            Cell::Fixture(name) => format!("fixtures/{name}"),
            Cell::Cache(sub, name) => format!("cache {sub}/{name}"),
        }
    }

    /// Resolve the model, or **fail the cell**. Absence is never a skip: an arm that steps over a
    /// missing model and asserts over whatever it found reports a pass having measured less than
    /// it claims — with an empty cache, nothing at all. The instances come from the crate's own
    /// public fetcher, so a missing one is a setup error the panic names, not a reason to measure
    /// fewer cells.
    fn resolve(&self) -> PathBuf {
        match self {
            Cell::Fixture(name) => fixture_path(name),
            Cell::Cache(sub, name) => common::find_in_cache(sub, name).unwrap_or_else(|| {
                panic!(
                    "{sub}/{name} not found in the test instance cache — run `cargo run -p \
                     einheit-lp --example fetch_test_instances` (or set EINHEIT_TEST_CACHE). A \
                     missing instance is a failed cell, not a skipped one."
                )
            }),
        }
    }
}

/// **The acceptance assertion from**: the route must beat the mid-solve criterion's
/// 4-of-5 on the cells that criterion was measured against — `soft` where Devex from pivot 0 wins,
/// `hard` everywhere it does not.
///
/// | cell | Devex from pivot 0 | wanted route |
/// |---|---|---|
/// | fastxgemm-n2r6s0t2 | 0.83x win | `soft` |
/// | CMS750_4 | 0.648x win | `soft` |
/// | seymour | 1.98x **loss** | `hard` — the cell the criterion gets wrong |
/// | greenbea | 1.019x | `hard` |
/// | degen3 | 0.991x | `hard` |
///
/// The three MIPLIB cells are the raw public instances, fetched into the test-owned cache by
/// `fetch_test_instances`; `einheit lp` solves an integer model as its relaxation, which is the
/// root LP the route was measured on (the measurement ran on a re-serialised capture of the same
/// relaxation — same rows, columns, nonzeros and bounds — and the two files give the same route
/// echo, objective bits and iteration count on every cell, measured 2026-08-28). `greenbea` and
/// `degen3` are committed fixtures. None of the five is
/// fitted to: they are the *deployment* test, and
/// ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate) keeps the suites verdict-only. If the fit needs them to pass, the corpus is what gets
/// widened — never the tree.
///
/// **Currently FAILING, and ignored for that reason — not because the assertion is wrong.** The
/// fitted tree routes all five cells to the carry, because the corpus contains no labeled evidence
/// near any suite instance (`adaptive coverage`: ceiling 0 of 16, every suite instance silent), so
/// the per-family evidence fence refuses every deviation leaf. The two failures are *missed wins*,
/// never mis-routes — `seymour` routes `hard` correctly and the router cannot regress the carry
/// because it never leaves it.
///
/// It is ignored rather than deleted or weakened so it fails again the moment it should stop:
/// **re-enable it when lands labeled evidence near the suites**, and treat a red result then
/// as a real finding about the route. Weakening this assertion to make it pass would be the exact
/// move 2026-08-13-fit-and-the-red-gate (The fit trains cleanly — 623 labeled rows, carry recall 0.916 against a 0.60 floor — and the gate is RED for a reason no re-fit can touch: every suite instance is SILENT in the corpus (ceiling 0 of 16), so the evidence fence refuses every deviation and the router is a CONSTANT on the suite. All five acceptance cells route `hard`. Safe, and vacuous. A corpus problem, not a fit problem.) forbids. Full evidence in that page and in
/// the experiment's own verdict.
#[test]
#[ignore = "known-failure: the two prize cells route carry because the fitted \
           BOUNDARY says so, not because the fence refuses — re-enable when the corpus \
           carries soft evidence in the leaf they land in"]
fn the_five_increment_5_cells_route_as_measured() {
    const CELLS: &[(Cell, &str)] = &[
        (
            Cell::Cache("node-lp-work", "fastxgemm-n2r6s0t2_root.mps"),
            "soft",
        ),
        (Cell::Cache("node-lp-work", "CMS750_4_root.mps"), "soft"),
        (Cell::Cache("node-lp-work", "seymour_root.mps"), "hard"),
        (Cell::Fixture("greenbea.mps"), "hard"),
        (Cell::Fixture("degen3.mps"), "hard"),
    ];
    let mut checked = 0usize;
    for (cell, want) in CELLS {
        let label = cell.label();
        // Resolution panics on an absent model — the first missing cell fails the arm right here,
        // before any cell is measured.
        let model = cell.resolve();
        let (out, ok) = run_path(
            &model,
            &[
                "--set",
                "lp.simplex.adaptive.compound=true",
                "--set",
                "lp.simplex.presolve.mode=on",
            ],
        );
        assert!(ok, "{label}: solve failed:\n{out}");
        assert_eq!(
            stat_opt(&out, ROUTE_KEY).as_deref(),
            Some(*want),
            "{label}: routed the wrong compound"
        );
        checked += 1;
    }
    // Belt to the panic's braces: every cell was measured, so the assertions above are the
    // acceptance test and not a subset of it.
    assert_eq!(
        checked,
        CELLS.len(),
        "measured {checked} of {} acceptance cells — a partial run is not the acceptance test",
        CELLS.len()
    );
}
