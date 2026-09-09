//! Math's own correctness probe for **dual phase 1** — cost-shifting to dual feasibility
//! and the lazy Farkas ray.
//!
//! Distinct from the tester's staged `dual_driver_gate.rs` (the observable gate): this binary
//! is the cold-root self-test. It drives **real LPs that are NOT dual-feasible at the slack basis**
//! through `Options { driver: Driver::Dual, .. }` — so dual phase 1 must run cost-shifting first —
//! and cross-checks value + feasibility against the primal oracle, plus checks the Farkas certificate
//! on infeasible cold roots. See `Dual phase 1 + Farkas ray (lp einheit) — design input — Status: landed. Dual phase 1 and the Farkas ray are implemented; phase 1 makes the cold all-logical basis dual-feasible by cost shifting.`.

mod common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, fixture};
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Driver, DualConfig, Options, PresolveMode, farkas_ray_is_valid, solve};
use einheit_lp::solution::Status;

/// Solve `lp` with the dual driver (cold root ⇒ dual phase 1 runs).
///
/// Presolve is pinned **off**: these gates exercise the dual driver's cold phase-1
/// cost-shifting on the **raw** model. Default-on presolve would reduce the model first, changing
/// which path the cold dual runs (and shadowing it entirely on the structurally-infeasible cases).
fn dual(lp: &einheit_lp::model::Lp) -> einheit_lp::Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// **Cold root, real LP.** afiro is a genuine Netlib LP whose all-logical basis is **not**
/// dual-feasible — so the Dual driver must run phase-1 cost-shifting before phase 2. It must reach
/// the same known optimum the primal does (−464.7531428571), feasible and consistent. This is the
/// measurement unlock: the cold Dual driver solving from scratch.
#[test]
fn dual_phase1_solves_afiro_cold_to_known_optimum() {
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse");
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(
        d.status,
        Status::Optimal,
        "cold dual must reach Optimal on afiro"
    );
    assert_close(
        d.objective,
        -464.753_142_857_1,
        OPT_TOL,
        "afiro optimum (cold dual)",
    );
    assert_close(
        d.objective,
        p.objective,
        OPT_TOL,
        "cold dual vs primal on afiro",
    );
    assert_feasible_and_consistent(&lp, &d);
}

/// **Cold root, second real LP.** adlittle — another cold (dual-infeasible-at-slack) Netlib LP; the
/// dual must agree with the primal optimum after phase 1.
#[test]
fn dual_phase1_solves_adlittle_cold_matching_primal() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse");
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(
        d.status,
        Status::Optimal,
        "cold dual must reach Optimal on adlittle"
    );
    assert_close(
        d.objective,
        p.objective,
        OPT_TOL,
        "cold dual vs primal on adlittle",
    );
    assert_feasible_and_consistent(&lp, &d);
}

/// **Cost shift is removed (true optimum, not the shifted one).** A `min` with a **negative** cost
/// on a lower-bounded-but-upper-bounded variable: the slack basis is dual-infeasible (the negative
/// reduced cost), so phase 1 engages. Because the variable has a finite upper bound, phase 1 should
/// fix it by a **bound flip** (free), and the recovered optimum must be the *true* one — proving the
/// shift/flip is unwound, not baked into the answer.
///
/// `min −2 x0 + x1` s.t. `x0 + x1 ≤ 5`, `x0 ∈ [0, 3]`, `x1 ≥ 0`. Optimum: push `x0` to 3 (its best
/// value under the negative cost), `x1 = 0` ⇒ objective `−6`.
#[test]
fn dual_phase1_removes_the_shift_and_returns_the_true_optimum() {
    use einheit_lp::model::{Lp, Sense};
    let lp = Lp {
        name: "shift-unwind".into(),
        sense: Sense::Minimize,
        obj: vec![-2.0, 1.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 1, 2],
        row_idx: vec![0, 0],
        val: vec![1.0, 1.0],
        col_lower: vec![0.0, 0.0],
        col_upper: vec![3.0, f64::INFINITY],
        row_lower: vec![f64::NEG_INFINITY],
        row_upper: vec![5.0],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into()],
    };
    let d = dual(&lp);
    let p = solve(&lp, &Options::default());
    assert_eq!(d.status, Status::Optimal);
    assert_close(
        d.objective,
        -6.0,
        OPT_TOL,
        "true optimum after the shift is removed",
    );
    assert_close(d.objective, p.objective, OPT_TOL, "cold dual vs primal");
    assert_feasible_and_consistent(&lp, &d);
}

/// **Farkas certificate on a cold infeasible LP.** `x0 + x1 ≥ 5` and `x0 + x1 ≤ 2` contradict. The
/// dual must return `Infeasible` (a proof, never a cap-hit), carry a `farkas_ray`, and that ray must
/// pass [`farkas_ray_is_valid`] (`yᵀA ≤ 0 < yᵀb` via the box-interval test) — the Gate-3 oracle.
#[test]
fn dual_phase1_infeasible_carries_a_valid_farkas_ray() {
    use einheit_lp::model::{Lp, Sense};
    let lp = Lp {
        name: "cold-infeasible".into(),
        sense: Sense::Minimize,
        obj: vec![1.0, 1.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 2, 4],
        row_idx: vec![0, 1, 0, 1],
        val: vec![-1.0, 1.0, -1.0, 1.0],
        col_lower: vec![0.0, 0.0],
        col_upper: vec![f64::INFINITY, f64::INFINITY],
        row_lower: vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
        row_upper: vec![-5.0, 2.0],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into(), "c1".into()],
    };
    let d = dual(&lp);
    assert_eq!(
        d.status,
        Status::Infeasible,
        "dual must prove infeasibility"
    );
    let ray = d
        .farkas_ray
        .as_ref()
        .expect("an Infeasible dual must carry a Farkas ray");
    assert!(
        farkas_ray_is_valid(&lp, ray, OPT_TOL),
        "the Farkas ray must certify infeasibility (box-interval test): {ray:?}"
    );
}

/// **The optimal path carries no ray (zero-cost contract).** A feasible cold LP must return
/// `farkas_ray == None` — the certificate is only ever formed on a dual `Infeasible`.
#[test]
fn dual_phase1_optimal_solve_has_no_farkas_ray() {
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse");
    let d = dual(&lp);
    assert_eq!(d.status, Status::Optimal);
    assert!(
        d.farkas_ray.is_none(),
        "an Optimal solve must not carry a Farkas ray"
    );
}

/// **The cold hard-tier — the measurement unlock.** The Dual driver, starting from the cold
/// all-logical basis (dual phase 1 runs), must reach the published optima the primal already passes
/// on the hard Netlib tier — the same known-optimum assertion, via the dual. Slow; `#[ignore]`d like
/// the other hard-Netlib tests (`--run-ignored all`). This is what makes researcher's real
/// dual-vs-primal SGM measurement on greenbea possible (the factor-2 verification).
#[test]
#[ignore = "slow large Netlib LPs; run with --run-ignored all to gate the cold dual hard tier"]
fn dual_phase1_solves_the_cold_hard_tier_to_known_optima() {
    // The same accepted optima the primal hard-tier tests assert (solve_factorization.rs):
    // 25fv47 5501.8458883, 80bau3b 987224.19241, greenbea −72555248.130.
    let tier: &[(&str, f64)] = &[
        ("25fv47.mps", 5_501.845_888_3),
        ("80bau3b.mps", 987_224.192_41),
        ("greenbea.mps", -72_555_248.130),
    ];
    for &(name, opt) in tier {
        let lp = parse_mps(&fixture(name)).unwrap_or_else(|_| panic!("{name} must parse"));
        let d = dual(&lp);
        let p = solve(&lp, &Options::default());
        assert_eq!(
            d.status,
            Status::Optimal,
            "{name}: cold dual must reach Optimal"
        );
        // Relative tolerance: these run through long eta chains on ill-conditioned bases.
        let scale = 1e-6 * (1.0 + opt.abs());
        assert!(
            (d.objective - opt).abs() <= scale,
            "{name}: cold dual optimum {} vs known {opt}",
            d.objective
        );
        assert!(
            (d.objective - p.objective).abs() <= scale,
            "{name}: cold dual {} vs primal {}",
            d.objective,
            p.objective
        );
        assert_feasible_and_consistent(&lp, &d);
    }
}

// --- Bound-flip dual phase 1 ---------------------------------------------------------

use einheit_lp::simplex::DualPhase1Mode;

/// Solve `lp` with the dual driver using the **bound-flip** phase 1 — the synthetic-bound
/// subproblem at the true costs, no cost shift, no post-handoff primal cleanup.
fn dual_bf(lp: &einheit_lp::model::Lp) -> einheit_lp::Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            dual_phase1: DualPhase1Mode::BoundFlip,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// **Bound-flip phase 1, cold real LPs.** The structural fix must reach the SAME optima the
/// cost-shift dual and the primal oracle do — value is existential here (a wrong-optimum bug passes
/// every status gate, so we assert the objective). Covers afiro/adlittle (cold Netlib). Passes with
/// the bound-flip dual-infeasibility correction in place: the bound swap alone leaves `x_B = 0` inside every
/// synthetic box (CHUZR finds nothing — afiro → 0), so the flip injects each nonbasic dual
/// infeasibility into `x_B` as the synthetic primal infeasibility the dual loop drives out. (The hard
/// tier, `#[ignore]`d below, still hits a phase-2 dual-drift wrong-optimum on the longer handoff.)
#[test]
fn dual_bound_flip_matches_primal_on_cold_lps() {
    for name in ["afiro.mps", "adlittle.mps"] {
        let lp = parse_mps(&fixture(name)).unwrap_or_else(|_| panic!("{name} must parse"));
        let bf = dual_bf(&lp);
        let p = solve(&lp, &Options::default());
        assert_eq!(
            bf.status,
            Status::Optimal,
            "{name}: bound-flip dual must reach Optimal"
        );
        assert_close(bf.objective, p.objective, OPT_TOL, name);
        assert_feasible_and_consistent(&lp, &bf);
    }
}

/// **Bound-flip preserves the true optimum on the negative-cost finite-upper case.** The same LP the
/// cost-shift test uses (`min −2x0 + x1`, `x0 ∈ [0,3]`): the bound-flip phase 1 parks `x0` at synthetic
/// Upper (its cost is negative), then on restore must keep it on Upper (true `hi = 3`) — recovering
/// the true `−6`, not a synthetic value.
#[test]
fn dual_bound_flip_returns_the_true_optimum() {
    use einheit_lp::model::{Lp, Sense};
    let lp = Lp {
        name: "bf-true-opt".into(),
        sense: Sense::Minimize,
        obj: vec![-2.0, 1.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 1, 2],
        row_idx: vec![0, 0],
        val: vec![1.0, 1.0],
        col_lower: vec![0.0, 0.0],
        col_upper: vec![3.0, f64::INFINITY],
        row_lower: vec![f64::NEG_INFINITY],
        row_upper: vec![5.0],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into()],
    };
    let bf = dual_bf(&lp);
    assert_eq!(bf.status, Status::Optimal);
    assert_close(bf.objective, -6.0, OPT_TOL, "bound-flip true optimum");
    assert_feasible_and_consistent(&lp, &bf);
}

/// **Bound-flip proves infeasibility too.** The same contradictory LP — `x0 + x1 ≥ 5` and `≤ 2` — must
/// still be proven `Infeasible` through the bound-flip path (the synthetic subproblem hands a
/// dual-feasible basis to the true-bounds phase 2, which surfaces the infeasibility with a ray).
#[test]
fn dual_bound_flip_infeasible_is_still_proven() {
    use einheit_lp::model::{Lp, Sense};
    let lp = Lp {
        name: "bf-infeasible".into(),
        sense: Sense::Minimize,
        obj: vec![1.0, 1.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 2, 4],
        row_idx: vec![0, 1, 0, 1],
        val: vec![-1.0, 1.0, -1.0, 1.0],
        col_lower: vec![0.0, 0.0],
        col_upper: vec![f64::INFINITY, f64::INFINITY],
        row_lower: vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
        row_upper: vec![-5.0, 2.0],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into(), "c1".into()],
    };
    let bf = dual_bf(&lp);
    assert_eq!(
        bf.status,
        Status::Infeasible,
        "bound-flip dual must prove infeasibility"
    );
}

/// **Bound-flip on the cold hard tier — the acceptance.** The bound-flip dual must reach the
/// same published optima on the hard Netlib tier (greenbea is the headline: its cost-shift handoff
/// pays a ~44% primal cleanup that this path eliminates). Slow; `#[ignore]`d like the cost-shift twin.
#[test]
#[ignore = "slow large Netlib LPs; run with --run-ignored all to gate the bound-flip cold dual hard tier"]
fn dual_bound_flip_solves_the_cold_hard_tier_to_known_optima() {
    let tier: &[(&str, f64)] = &[
        ("25fv47.mps", 5_501.845_888_3),
        ("80bau3b.mps", 987_224.192_41),
        ("greenbea.mps", -72_555_248.130),
    ];
    for &(name, opt) in tier {
        let lp = parse_mps(&fixture(name)).unwrap_or_else(|_| panic!("{name} must parse"));
        let bf = dual_bf(&lp);
        assert_eq!(
            bf.status,
            Status::Optimal,
            "{name}: bound-flip cold dual must reach Optimal"
        );
        let scale = 1e-6 * (1.0 + opt.abs());
        assert!(
            (bf.objective - opt).abs() <= scale,
            "{name}: bound-flip cold dual optimum {} vs known {opt}",
            bf.objective
        );
        assert_feasible_and_consistent(&lp, &bf);
    }
}

// --- anti-degeneracy cost perturbation -------------------------------------------------

/// Solve `lp` with the dual driver and **cost perturbation on**.
fn dual_perturb(lp: &einheit_lp::model::Lp) -> einheit_lp::Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            dual: DualConfig {
                perturb: true,
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// **Perturbation is removed (true optimum, not the perturbed one).** With `dual_perturb` on, the dual
/// perturbs the costs toward dual feasibility to break degeneracy, then strips the perturbation and
/// re-optimizes at the **true** costs. The recovered optimum must equal the primal oracle's — value is
/// existential (a wrong directed sign or an unstripped perturbation lands a wrong optimum that passes
/// every status gate). Covers afiro/adlittle (cold Netlib, where the cold root is primal-infeasible
/// enough to clear the near-optimal gate, so perturbation actually engages).
#[test]
fn dual_perturbation_is_removed_and_returns_the_true_optimum() {
    for name in ["afiro.mps", "adlittle.mps"] {
        let lp = parse_mps(&fixture(name)).unwrap_or_else(|_| panic!("{name} must parse"));
        let d = dual_perturb(&lp);
        let p = solve(&lp, &Options::default());
        assert_eq!(
            d.status,
            Status::Optimal,
            "{name}: perturbed dual must reach Optimal"
        );
        assert_close(d.objective, p.objective, OPT_TOL, name);
        assert_feasible_and_consistent(&lp, &d);
    }
}

/// **Perturbation preserves the infeasibility verdict.** The directed-sign perturbation keeps the
/// perturbed problem dual-feasible, and the strip-before-declare pillar means a contradictory LP is
/// still proven `Infeasible` (never a false status on a still-perturbed basis). Same contradictory LP
/// the phase-1 ray test uses.
#[test]
fn dual_perturbation_still_proves_infeasibility() {
    use einheit_lp::model::{Lp, Sense};
    let lp = Lp {
        name: "perturb-infeasible".into(),
        sense: Sense::Minimize,
        obj: vec![1.0, 1.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 2, 4],
        row_idx: vec![0, 1, 0, 1],
        val: vec![-1.0, 1.0, -1.0, 1.0],
        col_lower: vec![0.0, 0.0],
        col_upper: vec![f64::INFINITY, f64::INFINITY],
        row_lower: vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
        row_upper: vec![-5.0, 2.0],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into(), "c1".into()],
    };
    let d = dual_perturb(&lp);
    assert_eq!(
        d.status,
        Status::Infeasible,
        "perturbed dual must still prove infeasibility"
    );
}
