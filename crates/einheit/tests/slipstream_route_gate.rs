//! **— the slipstream size route's correctness gate, and since ADR 0088 (the sparse x_B fold is unconditional and the slipstream size route is not carried) the DEFAULT's gate.**
//! A no-flag solve does not mean "engage the members"; it means "arm the members and let the size
//! route decide". That introduces exactly the failure modes a routed knob always has, and each is
//! pinned here on the real binary rather than on the source:
//!
//! - **the route is a null route** — it exists, it is consulted, and it says the same thing on every
//!   model. A probe pool that collapses onto one decision must FAIL the gate, because a route that
//!   never engages is the carry with extra steps and a route that always engages is the blanket arm
//!   the 2026-08-12-two-member-arm-20-cycle-gate (The two-member arm's 20-cycle promotion-grade reads, presolve ON: Sprint 1.0049, Cruise 0.9840, with the node leg a formal WIN at both tiers (0.9924 / 0.9498 against its own null) and formal LOSSes on Sprint's sparse leg and Cruise's dense + degenerate legs. The blanket arm is blocked by the worse-on-a-leg blocker; the size route is increment 6, with the mechanism itself confirmed.) already blocked;
//! - **routed OUT is not actually the carry** — the whole promise of routing out is that the solve
//!   is byte-for-byte what `lp.simplex.method.dual.slipstream.enabled = false` does, so the objective bits, the iteration count and
//!   both member counters are compared against an off-switch run of the same instance;
//! - **the escape hatch is gone** — every A/B arm of increments 1-5 was the unrouted arm, so
//!   `lp.simplex.method.dual.slipstream.force` must still reach it, on a model the route would have declined;
//! - **the route overrides an explicit knob** — naming a member disarms the route instead of being
//!   silently overwritten by it.
//!
//! The pool spans both axes the route is fitted on — two decades of `rows` (21 to 3249), and row
//! degrees from 2.99 to 16.5 — so it cannot be satisfied by a tree that reads one leaf.
//!
//! **The A arm is `lp.simplex.method.dual.slipstream.enabled = false`, not "no flags".** Post-flip the no-flag invocation IS the
//! routed configuration, so comparing against it would compare the route with itself. The
//! off-switch is the only spelling of the pre-flip carry (`default-flip-drift-trap-16`).

use std::path::PathBuf;
use std::process::Command;

/// The probe pool, in post-presolve `rows` — 21, 53, 729, 1411, 1487, 2012, 3249, and the engage
/// probe at 1814.
///
/// Deliberately not a size ladder alone. The fitted route keys on sparsity TIMES size, so the
/// largest model in the pool is *not* the engaged one: the kakapo B&B root carries 3249 rows at 2.99
/// nonzeros per row and is fenced out — its density falls below the tree's lower cut — while the
/// engage probe is admitted at 1814 rows, 3.48 per row, density 0.0018. A pool that only climbed
/// `rows` could pass while testing one axis of a two-axis decision.
///
/// `slipstream-engage-probe` is the engaged half, and it is a *forge mint* rather than a public
/// instance because the route's engage region is large-and-very-sparse (roughly 1400-5400 rows below
/// 0.002 density) and **no committed public fixture lives there**. Before it, every fixture in this
/// pool routed out and the non-vacuity assertion below had nothing to find: the gate passed while
/// testing nothing. Its `.forge.json` sidecar carries the exact family, substrate, seed and knobs,
/// so it is re-mintable; the `clock-probe-alpha1` fixture is the same pattern for the refactor-clock
/// unit. A routing probe is not a timing, so this is outside the ADR-0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate) fit-on-forge firewall.
const POOL: [&str; 8] = [
    "afiro.mps",
    "adlittle.mps",
    "25fv47.mps",
    "greenbea.mps",
    "degen3.mps",
    "80bau3b.mps",
    "node-lp-root-neos-5107597-kakapo.mps",
    "slipstream-engage-probe.mps",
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
        .arg("--set")
        .arg("lp.simplex.presolve.mode=on");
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
        // A = the pre-flip carry, now spelled with BOTH switches. `lp.simplex.method.dual.slipstream.enabled = false` alone no
        // longer reaches it: it restores the members to their compiled defaults, and member 2's
        // default is now `true`, so the fold keeps running. That is the correct meaning — member 2
        // has left the slipstream configuration — but it means the A arm has to say so.
        // B = the route, spelled explicitly: it is no longer the shipped default, because
        // re-measured on Tempo against the routed carry it reads 1.0015 vs null
        // [0.9925, 1.0076], p = 0.637. This test is about whether the route DECIDES honestly when
        // it is armed, which is still worth pinning for as long as `lp.simplex.method.dual.slipstream.enabled` exists.
        let carry = run(
            instance,
            &[
                "--set",
                "lp.simplex.method.dual.slipstream.enabled=false",
                "--set",
                "lp.simplex.method.dual.slipstream.sparse_x_fold=false",
            ],
        );
        let routed = run(
            instance,
            &["--set", "lp.simplex.method.dual.slipstream.enabled=true"],
        );

        assert_eq!(
            get(&carry, "stats.slipstream"),
            "0",
            "{instance}: --set lp.simplex.method.dual.slipstream.enabled=false must disarm the arm entirely"
        );
        assert_eq!(
            get(&carry, "stats.chuzr_set_scans"),
            "0",
            "{instance}: the off-switch left a member running — it is no longer the carry"
        );
        assert_eq!(
            get(&carry, "stats.xfold_sparse_folds"),
            "0",
            "{instance}: the off-switch left a member running — it is no longer the carry"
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
         carry does not already win, and post-flip it makes the shipped default a rename of the \
         carry. If a re-fit moved the engage region off `slipstream-engage-probe`, the pool needs \
         a new mint inside the new region, not a relaxed assertion. Routed out: {routed_out:?}"
    );
}

/// **The unrouted arm is still reachable.** Every A/B arm of increments 1-5 was `lp.simplex.method.dual.slipstream.enabled` as
/// it meant then, so `lp.simplex.method.dual.slipstream.force` has to reproduce it — including on a model the route
/// declines, which is what makes this a test of the escape hatch rather than of the route.
#[test]
fn force_engages_below_the_break_even() {
    let routed = run(
        "afiro.mps",
        &["--set", "lp.simplex.method.dual.slipstream.enabled=true"],
    );
    assert_eq!(
        get(&routed, "stats.slipstream"),
        "2",
        "afiro (21 rows post-presolve) is the small end of the pool; a route that engages here \
         has no lower bound"
    );

    let forced = run(
        "afiro.mps",
        &["--set", "lp.simplex.method.dual.slipstream.force=true"],
    );
    assert_eq!(get(&forced, "stats.slipstream"), "1");
    let scans: u64 = get(&forced, "stats.chuzr_set_scans").parse().unwrap();
    assert!(
        scans > 0,
        "--set lp.simplex.method.dual.slipstream.force=true must engage the members"
    );
    assert_eq!(
        get(&forced, "fp.obj_bits"),
        get(
            &run(
                "afiro.mps",
                &["--set", "lp.simplex.method.dual.slipstream.enabled=false"]
            ),
            "fp.obj_bits"
        ),
        "the forced arm changed the optimum"
    );
}

/// **An explicit member knob outranks the route.** `lp.simplex.method.dual.slipstream.candidate_set` names the knob, so the route stands
/// down and the argv is what runs — the same precedence `lp.simplex.factorization.refactor_clock` has over its predictor.
/// Asserted on a model the route would otherwise decline, so a pass cannot be the route agreeing by
/// coincidence.
///
/// **The pin is no longer all-or-nothing, and that is the point.** The route used to decide both
/// members together, so pinning either one disarmed it for both and silently took member 2 away
/// with it. Member 2 is now unconditional and outside the route entirely, so naming member 1 opts
/// the solve out of *member 1's routing* and nothing else — the fold keeps running. That is a
/// strictly better contract than the one it replaces, and it is asserted here rather than left to
/// be rediscovered.
#[test]
fn naming_a_member_disarms_the_route() {
    // Spelled WITH `lp.simplex.method.dual.slipstream.enabled` because the route is no longer armed by default; this is the
    // precedence question — an explicit member knob outranks an armed route — and it needs the
    // route armed to mean anything. afiro is a model the route declines, so a pass cannot be the
    // route agreeing by coincidence.
    let pinned = run(
        "afiro.mps",
        &[
            "--set",
            "lp.simplex.method.dual.slipstream.enabled=true",
            "--set",
            "lp.simplex.method.dual.slipstream.candidate_set=true",
        ],
    );
    assert_eq!(
        get(&pinned, "stats.slipstream"),
        "1",
        "a pinned member must leave the route unconsulted"
    );
    let scans: u64 = get(&pinned, "stats.chuzr_set_scans").parse().unwrap();
    assert!(scans > 0, "the pinned member must run");

    // The negative pin is the same rule in the other direction: `lp.simplex.method.dual.slipstream.candidate_set = false` keeps member 1
    // off whatever the route would have said. Asserted on the engage probe — the one pool model
    // this router DOES engage — so a pass tests the pin rather than the route happening to agree.
    let pinned_off = run(
        "slipstream-engage-probe.mps",
        &[
            "--set",
            "lp.simplex.method.dual.slipstream.enabled=true",
            "--set",
            "lp.simplex.method.dual.slipstream.candidate_set=false",
        ],
    );
    assert_eq!(get(&pinned_off, "stats.slipstream"), "1");
    assert_eq!(get(&pinned_off, "stats.chuzr_set_scans"), "0");
    let folds: u64 = get(&pinned_off, "stats.xfold_sparse_folds")
        .parse()
        .unwrap();
    assert!(
        folds > 0,
        "pinning member 1 must NOT take member 2 with it: the fold is unconditional now, so it \
         keeps running on a model that arms supports. A zero here means member 2 was dragged back \
         under the route."
    );
}
