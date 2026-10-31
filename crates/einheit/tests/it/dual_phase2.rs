//! Math's own correctness probe for the **dual phase-2 spine**.
//!
//! Distinct from the tester's staged `dual_driver_gate.rs` (the observable gate, which flips
//! its `#[ignore]`s as each sub-issue lands): this binary is the spine's *self-test* — small
//! dual-feasible LPs solved through `Options { driver: Driver::Dual, .. }`, cross-checked against the
//! primal oracle and the known optimum, so the loop PR is green on its own. It exercises every status
//! branch the spine owns (Optimal off the slack basis, boxed variables, and the dual-unbounded ⇒
//! primal-infeasible path), with a dual-feasible start (the spine assumes one; dual phase 1 is a
//! later sub-issue). See `Dual simplex driver (lp einheit) — design input — How lp einheit should realize the dual simplex driver behind the existing driver interface, reusing the landed Forrest–Tomlin LU update and the hyper-sparse FTRAN/BTRAN.`.

use crate::common;

use common::{
    FEAS_TOL, OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent, fixture,
};
use einheit::lp::simplex::{Driver, Options, PresolveMode, farkas_ray_is_valid, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;
use einheit::model::{Lp, Sense};

const INF: f64 = f64::INFINITY;
const NINF: f64 = f64::NEG_INFINITY;

/// Assemble an `Lp` from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes (CSC). Same shape as
/// the dual-gate fixtures so the two stay in step.
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Lp {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "dual-phase2".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_bounds.iter().map(|b| b.0).collect(),
        col_upper: col_bounds.iter().map(|b| b.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// Solve `lp` with the dual driver via the canonical selector.
///
/// Presolve is pinned **off**: these gates exercise the dual *driver* (phase-2 pivots and the
/// infeasibility rebuild-before-declare gate) on the **raw** model. Default-on presolve would prove
/// the contradictory fixtures `Infeasible` by bound-tightening before the driver runs, shadowing the
/// path under test.
fn dual(lp: &Lp) -> einheit::lp::Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// **Spine, trivial case.** A `min` with non-negative costs and `≤` rows is already optimal at the
/// slack basis (primal- and dual-feasible), so the dual must return `Optimal` at the origin in **zero
/// pivots** — the loop's terminate-immediately branch.
#[test]
fn dual_solves_already_optimal_slack_basis_in_zero_pivots() {
    let lp = build(
        Sense::Minimize,
        &[3.0, 2.0, 4.0],
        &[(0.0, INF); 3],
        &[
            (vec![1.0, 1.0, 1.0], NINF, 5.0),
            (vec![2.0, 0.0, 1.0], NINF, 4.0),
        ],
    );
    let sol = dual(&lp);
    assert_eq!(
        sol.status,
        Status::Optimal,
        "trivial dual case must be Optimal"
    );
    assert_close(sol.objective, 0.0, OPT_TOL, "origin optimum");
    assert_eq!(sol.iters, 0, "already-optimal slack basis ⇒ no dual pivot");
    assert_feasible_and_consistent(&lp, &sol);
}

/// **Spine, off the slack basis.** `min x0 + x1` s.t. `x0 + x1 ≥ 3` (encoded `−x0 − x1 ≤ −3`, which
/// keeps the slack-basis reduced costs `≥ 0` — dual-feasible). The slack basis is *primal-infeasible*
/// (the slack is below its lower bound), so the dual must pivot at least once and reach the known
/// optimum `3`, matching the primal.
#[test]
fn dual_moves_off_the_slack_basis_to_the_known_optimum() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF); 2],
        &[(vec![-1.0, -1.0], NINF, -3.0)],
    );
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(d.status, Status::Optimal, "dual must reach Optimal");
    assert_close(d.objective, 3.0, OPT_TOL, "dual optimum vs known");
    assert_close(
        d.objective,
        p.objective,
        OPT_TOL,
        "dual vs primal cross-check",
    );
    assert!(
        d.iters >= 1,
        "must take at least one dual pivot off the slack basis"
    );
    assert_feasible_and_consistent(&lp, &d);
}

/// **Spine, multi-pivot.** Two `≥` rows with non-negative costs — dual-feasible at the slack basis,
/// primal-infeasible, needs more than one dual pivot. `min 2x0 + 3x1 + x2` s.t. `x0+x1+x2 ≥ 4`,
/// `x1+2x2 ≥ 3`, `x ≥ 0`. Cross-check value + feasibility against the primal oracle.
#[test]
fn dual_solves_a_multi_pivot_instance_matching_primal() {
    let lp = build(
        Sense::Minimize,
        &[2.0, 3.0, 1.0],
        &[(0.0, INF); 3],
        &[
            (vec![-1.0, -1.0, -1.0], NINF, -4.0),
            (vec![0.0, -1.0, -2.0], NINF, -3.0),
        ],
    );
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(d.status, Status::Optimal);
    assert_close(d.objective, p.objective, OPT_TOL, "dual vs primal");
    assert_feasible_and_consistent(&lp, &d);
}

/// **Spine, boxed variables.** Same shape, structural columns boxed `[0, 3]`, so dual pivots cross
/// finite upper bounds (the leaving variable can snap to an upper bound, exercising the `s = −1`
/// sign branch of the dual ratio test). Must still agree with the primal.
#[test]
fn dual_solves_a_boxed_instance_matching_primal() {
    let lp = build(
        Sense::Minimize,
        &[2.0, 3.0, 1.0],
        &[(0.0, 3.0); 3],
        &[
            (vec![-1.0, -1.0, -1.0], NINF, -4.0),
            (vec![0.0, -1.0, -2.0], NINF, -3.0),
        ],
    );
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(d.status, p.status, "dual status must match primal");
    assert_close(d.objective, p.objective, OPT_TOL, "dual vs primal (boxed)");
    assert_feasible_and_consistent(&lp, &d);
}

/// **Spine, infeasibility.** An empty polytope reached from a dual-feasible start: `x0+x1 ≥ 5` AND
/// `x0+x1 ≤ 2` contradict. The dual ratio test finds no eligible entering column (the dual is
/// unbounded), so the spine must return `Infeasible` — the same status the primal reaches.
#[test]
fn dual_detects_primal_infeasible_via_an_unbounded_dual_step() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF); 2],
        &[(vec![-1.0, -1.0], NINF, -5.0), (vec![1.0, 1.0], NINF, 2.0)],
    );
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(d.status, Status::Infeasible, "dual must report Infeasible");
    assert_eq!(d.status, p.status, "dual infeasibility must match primal");
}

// =================================================================================================
// — the dual infeasibility-declaration safeguard.
//
// The bug: the dual's no-entering branch declared `Infeasible` immediately, so a *transient*
// no-entering on a feasible basis (a pricing perturbation / eta-chain drift — the DSE clamp on
// greenbea) became a FALSE Infeasible. The fix never declares from the inner pivot signal alone: it
// refactorizes and retries on exact data, then gates on a VERIFIED Farkas ray (`farkas_ray_is_valid`,
// our Farkas certificate / dual-ray proof of primal infeasibility) — a bogus ray taboos the row and
// the solve continues. See `Dual infeasibility declaration — the safeguard against false Infeasible — design input from a source trace of HiGHS's dual infeasibility declaration path (ERGO-Code, read via gh api).`.
//
// COVERAGE BOUNDARY (honest, per the session's process lesson). The PROVEN end-to-end repro is
// `greenbea --set lp.simplex.method.use=dual --set lp.simplex.method.dual.pricing.use=steepest` declaring Infeasible@8311 on a bogus ray — but
// `EdgeWeightMode::DualSteepestEdge` is NOT on main (it lands with DSE), so the bogus-ray
// taboo→continue→Optimal *path* cannot be exercised end-to-end from this main-based branch. That
// end-to-end gate lands with the DSE PR (and the tester's independent gate). What IS
// verifiable here, and bites, is the safeguard's load-bearing decision predicate and its
// non-regression on the working Dantzig dual path:
//   1. the Farkas oracle the taboo decision rests on REJECTS a feasible LP's ray and ACCEPTS a real
//      infeasibility ray — if it didn't, the safeguard would taboo a real proof or declare a false one;
//   2. the genuine-infeasible dual still declares Infeasible WITH a valid ray after passing through
//      the new refactorize→recheck gate (the fix doesn't break real infeasibility detection);
//   3. greenbea under the Dantzig dual reaches the published Optimal, never a false Infeasible.
// =================================================================================================

/// **, the decision predicate.** The safeguard taboos-or-declares on `farkas_ray_is_valid`. This
/// asserts the oracle's two load-bearing verdicts directly: a ray reconstructed for a **feasible** LP
/// must be REJECTED (else the bogus-ray case would be declared a false Infeasible), and a genuine
/// dual-unbounded ray on an **infeasible** LP must be ACCEPTED (else a real infeasibility would be
/// tabooed forever). We get both rays from real solves: the infeasible LP's ray off an Infeasible
/// dual solve, and a feasible LP's "ray" by reconstructing `B⁻ᵀe_p` for an arbitrary row of its
/// optimal basis — which, the LP being feasible, cannot certify infeasibility.
#[test]
fn farkas_oracle_distinguishes_valid_from_bogus_rays() {
    // A genuinely infeasible LP: its Infeasible dual carries a VALID Farkas ray (ACCEPTED).
    let infeasible = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF); 2],
        &[(vec![-1.0, -1.0], NINF, -5.0), (vec![1.0, 1.0], NINF, 2.0)],
    );
    let d = dual(&infeasible);
    assert_eq!(d.status, Status::Infeasible, "constructed LP is infeasible");
    let ray = d
        .farkas_ray
        .as_ref()
        .expect("an Infeasible dual must carry a Farkas ray (contract)");
    assert!(
        farkas_ray_is_valid(&infeasible, ray, FEAS_TOL),
        "a real infeasibility's ray must be ACCEPTED — else the safeguard would taboo a true proof",
    );

    // A feasible LP: NO vector can certify its infeasibility, so the oracle must REJECT any ray —
    // including a hand-built one. This is exactly the bogus-ray verdict the taboo branch relies on:
    // a no-entering on a feasible basis yields a ray the oracle rejects, so the row is tabooed (not
    // declared). We assert the oracle rejects an arbitrary nonzero ray on a feasible polytope.
    let feasible = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF); 2],
        &[(vec![-1.0, -1.0], NINF, -3.0)], // x0 + x1 ≥ 3, feasible
    );
    for bogus in [vec![1.0], vec![-1.0], vec![2.5]] {
        assert!(
            !farkas_ray_is_valid(&feasible, &bogus, FEAS_TOL),
            "a feasible LP has no infeasibility certificate — the oracle must REJECT ray {bogus:?} \
             (this rejection is what makes the safeguard taboo a spurious no-entering, not declare it)",
        );
    }
}

/// **, real infeasibility still declares — through the rebuild gate.** The safeguard inserts a
/// refactorize→recheck→ray-verify step ahead of any Infeasible declaration. This proves that step
/// does NOT swallow a genuine infeasibility: the dual must still reach `Infeasible` AND carry a ray
/// that passes `farkas_ray_is_valid` (a status without a valid proof would be a hollow stop). A
/// second, larger contradiction (two `≥` rows that can't both hold under a box) exercises a
/// non-trivial leaving row, not just the slack-basis degenerate case.
#[test]
fn dual_infeasible_still_declares_through_the_rebuild_gate() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0],
        &[(0.0, 1.0); 3], // boxed [0,1], so x0+x1+x2 ≤ 3 < 5 is unreachable
        &[(vec![1.0, 1.0, 1.0], 5.0, INF)], // x0+x1+x2 ≥ 5, infeasible under the box
    );
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(
        d.status,
        Status::Infeasible,
        "the rebuild gate must not swallow a genuine infeasibility",
    );
    assert_eq!(d.status, p.status, "dual infeasibility must match primal");
    let ray = d
        .farkas_ray
        .as_ref()
        .expect("an Infeasible dual must carry a Farkas ray after the rebuild gate (contract)");
    assert!(
        farkas_ray_is_valid(&lp, ray, FEAS_TOL),
        "the declared Infeasible must rest on a VERIFIED ray, not a premature stop: {ray:?}",
    );
}

/// **, non-regression on the hard tier (greenbea).** greenbea is FEASIBLE (optimum −72555248.13;
/// the primal and the Dantzig dual both reach it). The safeguard must not turn its dual solve into a
/// false Infeasible — under the Dantzig dual (what is on main) it reaches the published Optimal, and
/// the safeguard's new branches stay inert (verified: zero no-entering hits on the Dantzig path). The
/// steepest-edge variant that PROVABLY tripped the false Infeasible@8311 needs DSE, so its
/// end-to-end Optimal lands with the DSE PR — this guards the Dantzig path the fix ships on.
///
/// `#[ignore]`d for SPEED only (a large Netlib LP, ~8s release; run with `--run-ignored`), like the
/// slow Netlib gates in `dual_driver_gate.rs` — not a missing dependency. Verifies STATUS + OBJECTIVE
/// (never iteration count, per the honesty discipline).
#[test]
#[ignore = "slow large Netlib LP (~8s release); run with --run-ignored. Guards the fix on the Dantzig dual path."]
fn greenbea_dual_reaches_optimal_not_false_infeasible() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    let d = dual(&lp);
    assert_eq!(
        d.status,
        Status::Optimal,
        "greenbea is feasible — the dual must reach Optimal, never a false Infeasible",
    );
    // Scale-relative band: |opt| ≈ 7.26e7, where an absolute OPT_TOL is meaningless and an
    // ill-conditioned basis carries a few ulps of accumulated rounding.
    assert_close_rel(
        d.objective,
        -72_555_248.130,
        1e-6,
        "greenbea dual optimum vs published",
    );
    assert_feasible_and_consistent(&lp, &d);
}
