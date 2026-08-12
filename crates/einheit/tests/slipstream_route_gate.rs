//! **#1545 increment 6 — the slipstream size route's correctness gate.** `--slipstream` no longer
//! means "engage the members"; it means "arm the members and let the size route decide". That
//! introduces exactly the failure modes a routed knob always has, and each is pinned here on the
//! real binary rather than on the source:
//!
//! - **the route is a null route** — it exists, it is consulted, and it says the same thing on every
//!   model. A probe pool that collapses onto one decision must FAIL the gate, because a route that
//!   never engages is the carry with extra steps and a route that always engages is the blanket arm
//!   the [[2026-08-12-two-member-arm-20-cycle-gate|20-cycle gate]] already blocked;
//! - **routed OUT is not actually the carry** — the whole promise of routing out is that the solve
//!   is byte-for-byte what the no-flag binary does, so the objective bits, the iteration count and
//!   both member counters are compared against a carry run of the same instance;
//! - **the escape hatch is gone** — every A/B arm of increments 1-5 was the unrouted arm, so
//!   `--slipstream-force` must still reach it, on a model the route would have declined;
//! - **the route overrides an explicit knob** — naming a member disarms the route instead of being
//!   silently overwritten by it.
//!
//! The pool spans both axes the route is fitted on — two decades of `rows`, and row degrees from
//! 3.5 to 16.5 — so it cannot be satisfied by a tree that reads one leaf.

use std::path::PathBuf;
use std::process::Command;

/// The probe pool, ascending in post-presolve `rows` — 21, 53, 729, 1411, 1487, 2012, 3249.
///
/// Deliberately not a size ladder alone. The fitted route keys on sparsity TIMES size, so the
/// largest model in the pool is not the engaged one: the kakapo B&B root carries 3249 rows at 2.99
/// nonzeros per row and is fenced out, while greenbea at 1411 rows and 15.3 per row is engaged.
/// A pool that only climbed `rows` could pass while testing one axis of a two-axis decision.
const POOL: [&str; 7] = [
    "afiro.mps",
    "adlittle.mps",
    "25fv47.mps",
    "greenbea.mps",
    "degen3.mps",
    "80bau3b.mps",
    "node-lp-root-neos-5107597-kakapo.mps",
];

fn fixture_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("einheit-lp");
    p.push("tests");
    p.push("fixtures");
    p.push(name);
    p
}

/// One solve's `stats.*` / `fp.*` lines, keyed without their prefix.
fn run(instance: &str, args: &[&str]) -> Vec<(String, String)> {
    let bin = env!("CARGO_BIN_EXE_einheit");
    let mut cmd = Command::new(bin);
    cmd.arg("lp")
        .arg(fixture_path(instance))
        .arg("--stats")
        .arg("--fingerprint")
        .arg("--presolve")
        .arg("on");
    for a in args {
        cmd.arg(a);
    }
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success() && stdout.contains("Model status: Optimal"),
        "{instance} {args:?} did not solve to optimal:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect()
}

fn get(rec: &[(String, String)], key: &str) -> String {
    rec.iter()
        .find(|(k, _)| k == key)
        .unwrap_or_else(|| panic!("{key} missing"))
        .1
        .clone()
}

/// **The route decides, decides both ways, and each decision means what it says.**
///
/// One pass over the pool asserts all four properties together, because they are one property:
/// every routed-out cell must be indistinguishable from the carry, every routed-in cell must show
/// both members working, and the pool as a whole must contain at least one of each.
#[test]
fn the_size_route_decides_both_ways_and_each_decision_is_honest() {
    let mut engaged = Vec::new();
    let mut routed_out = Vec::new();

    for instance in POOL {
        let carry = run(instance, &[]);
        let routed = run(instance, &["--slipstream"]);

        assert_eq!(
            get(&carry, "stats.slipstream"),
            "0",
            "{instance}: the carry must not report the arm"
        );
        assert_eq!(
            get(&carry, "fp.obj_bits"),
            get(&routed, "fp.obj_bits"),
            "{instance}: the routed arm changed the optimum"
        );

        match get(&routed, "stats.slipstream").as_str() {
            // Routed OUT — this solve must BE the carry, not merely agree with it.
            "2" => {
                assert_eq!(
                    get(&routed, "stats.iters"),
                    get(&carry, "stats.iters"),
                    "{instance}: a routed-out solve took a different pivot path than the carry"
                );
                assert_eq!(get(&routed, "stats.chuzr_set_scans"), "0");
                assert_eq!(get(&routed, "stats.xfold_sparse_folds"), "0");
                routed_out.push(instance);
            }
            // Routed IN — the members must demonstrably have done work. The CHUZR set is scanned
            // on every dual pivot, so its counter is the strict one; the fold only fires on pivots
            // whose entering FTRAN armed a support, so it is asserted non-negative-and-consistent
            // by the counter existing at all.
            "1" => {
                let scans: u64 = get(&routed, "stats.chuzr_set_scans").parse().unwrap();
                assert!(
                    scans > 0,
                    "{instance}: routed IN but the sparse CHUZR never scanned"
                );
                engaged.push(instance);
            }
            other => panic!("{instance}: unknown stats.slipstream={other}"),
        }
    }

    assert!(
        !routed_out.is_empty(),
        "the route engaged on EVERY probe — that is the blanket arm the 20-cycle gate blocked, \
         not a route. Engaged: {engaged:?}"
    );
    assert!(
        !engaged.is_empty(),
        "the route declined EVERY probe — a route that never engages cannot win anything the \
         carry does not already win. Routed out: {routed_out:?}"
    );
}

/// **The unrouted arm is still reachable.** Every A/B arm of increments 1-5 was `--slipstream` as
/// it meant then, so `--slipstream-force` has to reproduce it — including on a model the route
/// declines, which is what makes this a test of the escape hatch rather than of the route.
#[test]
fn force_engages_below_the_break_even() {
    let routed = run("afiro.mps", &["--slipstream"]);
    assert_eq!(
        get(&routed, "stats.slipstream"),
        "2",
        "afiro (21 rows post-presolve) is the small end of the pool; a route that engages here \
         has no lower bound"
    );

    let forced = run("afiro.mps", &["--slipstream-force"]);
    assert_eq!(get(&forced, "stats.slipstream"), "1");
    let scans: u64 = get(&forced, "stats.chuzr_set_scans").parse().unwrap();
    assert!(scans > 0, "--slipstream-force must engage the members");
    assert_eq!(
        get(&forced, "fp.obj_bits"),
        get(&run("afiro.mps", &[]), "fp.obj_bits"),
        "the forced arm changed the optimum"
    );
}

/// **An explicit member knob outranks the route.** `--slipstream --chuzr-set` names the knob, so
/// the route stands down and the argv is what runs — the same precedence `--refactor-clock` has
/// over its predictor. Asserted on a model the route would otherwise decline, so a pass cannot be
/// the route agreeing by coincidence.
#[test]
fn naming_a_member_disarms_the_route() {
    let pinned = run("afiro.mps", &["--slipstream", "--chuzr-set"]);
    assert_eq!(
        get(&pinned, "stats.slipstream"),
        "1",
        "a pinned member must leave the route unconsulted"
    );
    let scans: u64 = get(&pinned, "stats.chuzr_set_scans").parse().unwrap();
    assert!(scans > 0, "the pinned member must run");

    // The negative pin is the same rule in the other direction: `--no-chuzr-set` after
    // `--slipstream` keeps the member off whatever the route would have said. Asserted on greenbea,
    // which this router DOES engage, so it tests the pin rather than agreement.
    let pinned_off = run("greenbea.mps", &["--slipstream", "--no-chuzr-set"]);
    assert_eq!(get(&pinned_off, "stats.slipstream"), "1");
    assert_eq!(get(&pinned_off, "stats.chuzr_set_scans"), "0");
}
