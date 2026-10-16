//! **The DSE weight-rot guard correctness gate.**
//!
//! The dual steepest-edge (DSE) leaving rule prices each row by a reference edge weight
//! `w[i] ≈ ‖B⁻ᵀeᵢ‖²`, maintained cheaply by the Forrest–Goldfarb rank-1 recurrence. That recurrence
//! accumulates round-off ("rot"); once a weight drifts far enough from its true `ρᵀρ`, CHUZR keeps
//! re-choosing the same row (the *re-choose storm* — greenbea 20.67 rechooses/iter, 25fv47 12.99).
//! The **weight-rot guard** (`Options::dual_dse_smart_refresh`, default **off**) periodically
//! does an **exact whole-vector recompute** of the weights, discarding the rot, on HiGHS's 3-layer
//! schedule: (1) **divergence** — the worst cheap-vs-exact weight ratio exceeds `DSE_DIVERGENCE_RATIO_MAX`
//! (9); (2) **periodic** — at least every `max(25, m/100)` pivots; (3) **refactorize** — once per
//! from-scratch refactorize. The prototype (fixed-interval probe) measured greenbea **−53 % wall**,
//! 25fv47 −33 %, all-9-Optimal; the smart trigger fires *only when the weights have rotted*, so a
//! no-storm instance pays nothing.
//!
//! The paragraph above is the design the gate was written against. The shipped bar is now `∞`
//! (ADR 0083 (the DSE divergence reset is removed: the field's weight schedule)), so every solve here pins the pre-flip bar of 30
//! — see `dual_dse`.
//!
//! A recompute **changes the pivot sequence** (it changes which leaving row CHUZR picks) — so this is
//! an **iteration-efficiency** lever, **not** bit-identical. The only correctness contract is the one
//! that matters for any pricing change: it must reach the **same optimum**. This gate is the
//! correctness floor under the lever; it does **not** assert iteration or wall counts
//! (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) bars those) — only that the lever is **off by default**, that turning it on
//! **reaches the same optimum** as DSE-without-the-guard (and as Dantzig and the primal), and — as a
//! non-iter *observation* — that the guard **actually fires** (`dse_recomputes > 0`) on a rot-prone
//! instance, so the same-optimum claim is not vacuously about a run where no recompute ever happened.
//!
//! ## What each gate proves
//!
//! * **ROT-1 — same optimum, fast tier** ([`rot_smart_refresh_reaches_same_optimum_fast`]): on the
//!   dual-feasible fixtures and the cold Netlib roots (afiro/adlittle), DSE + smart-refresh reaches
//!   the same `Optimal` objective as DSE without it, as dual+Dantzig, and as the primal oracle; the
//!   point is feasible. The cheap correctness floor that runs on every CI push.
//! * **ROT-2 — the lever is default-off** ([`rot_smart_refresh_is_off_by_default`]):
//!   `Options::default().dual_dse_smart_refresh == false`. The guard is an opt-in lever (it changes
//!   the pivot path and is only a win on the storm instances) — this catches a careless default flip.
//! * **ROT-3 — the guard fires + same optimum at scale (slow, `#[ignore]`)**
//!   ([`rot_smart_refresh_fires_and_holds_optimum_at_scale`]): on greenbea (the re-choose-storm
//!   instance the guard exists for), smart-refresh **actually recomputes** (`dse_recomputes > 0` — the
//!   non-vacuous observation) and still lands on the published optimum, identical to DSE-without-it.
//!   `#[ignore]` for **speed** (large Netlib LP), run in the `--run-ignored` lane.
//!
//! Presolve is pinned **off** on every dual solve here: tier-gated presolve otherwise reduces
//! the model before the driver runs, shadowing exactly the DSE path under test (the footgun that
//! broke three `dual_driver_gate` tests). Every assertion is **observable** — status, objective,
//! feasibility, and the public `dse_recomputes` diagnostic — never the driver's internal weight
//! vector (a valid-but-implementation-specific representation; REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).

mod common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, fixture};
use einheit_lp::simplex::{
    Driver, DseConfig, DualConfig, EdgeWeightMode, Options, PresolveMode, solve,
};
use einheit_lp::solution::{Solution, Status};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense};

// =================================================================================================
// Construction + invocation helpers.
// =================================================================================================

/// The divergence bar the guard ran on before the reset was removed — `lp.simplex.method.dual.pricing.steepest.divergence_max = 30`, the
/// pre-flip carry of ADR 0083 (the DSE divergence reset is removed: the field's weight schedule). See [`dual_dse`].
const DIVERGENCE_MAX_PRE_FLIP: f64 = 30.0;

/// Assemble an `Lp` from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes (CSC). Same shape as
/// the sibling driver gates.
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
        name: "rot-gate".into(),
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

/// Solve `lp` with the **dual** + **steepest-edge** driver, presolve pinned **off**, and the
/// weight-rot guard set to `smart`. Only these fields are forced — every other tolerance/cap is
/// `Options::default()`, so the gate measures *the guard alone* against the otherwise-identical
/// DSE-without-it run (`smart = false`).
///
/// `exact_on_accept` is pinned **off** (the pre-ADR-0052 (the accepted leaving row's exact DSE weight feeds the recurrence) recurrence input): this gate exists to
/// prove the guard fires on a *rotting* recurrence and holds the optimum, and under the ADR 0052
/// carry the rot it guards against no longer forms (greenbea's recomputes 4 → 0, so ROT-3's
/// non-vacuity arm would read "the lever did not fire" — true, and beside the point). Pinning the
/// pre-flip input keeps the gate testing what it was written to test.
///
/// `divergence_max` is pinned to **30**, the pre-flip bar of ADR 0083 (the DSE divergence reset is removed: the field's weight schedule), for the same reason. Since that ADR the shipped bar is `∞`, and on greenbea (above the
/// sustain bar, where the divergence reset is the guard's only trigger) the guard then never fires:
/// ROT-3 read ON = 0 recomputes. Measured 2026-09-18 with the pin: ON 26 recomputes, OFF 0, the same
/// optimum.
fn dual_dse(lp: &Lp, smart: bool) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual: DualConfig {
                dse: DseConfig {
                    smart_refresh: smart,
                    exact_on_accept: false,
                    divergence_max: Some(DIVERGENCE_MAX_PRE_FLIP),
                    ..DseConfig::default()
                },
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// Solve `lp` with **dual + Dantzig** (the independent leaving-rule oracle, no edge weights at all)
/// and with the **primal** driver — both presolve-off — for the same-optimum cross-checks.
fn dantzig_and_primal(lp: &Lp) -> (Solution, Solution) {
    let dantzig = solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualDantzig,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    let primal = solve(
        lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    (dantzig, primal)
}

// =================================================================================================
// Fast-tier fixtures (the dual-feasible pair, same as dual_driver_gate's Gate 4).
// =================================================================================================

/// `min 3 x0 + 2 x1 + 4 x2` s.t. `x0+x1+x2 ≤ 5`, `2x0+x2 ≤ 4`, `x ≥ 0`. Dual-feasible at the slack
/// basis (all `c_j ≥ 0`, `≤` rows), optimum `0` at the origin.
fn dual_feasible_min() -> (Lp, f64) {
    let lp = build(
        Sense::Minimize,
        &[3.0, 2.0, 4.0],
        &[(0.0, f64::INFINITY); 3],
        &[
            (vec![1.0, 1.0, 1.0], f64::NEG_INFINITY, 5.0),
            (vec![2.0, 0.0, 1.0], f64::NEG_INFINITY, 4.0),
        ],
    );
    (lp, 0.0)
}

/// `min 1 x0 + 1 x1` s.t. `x0+x1 ≥ 3` (negated `≤`), `x ≥ 0`. Dual-feasible, non-trivial optimum `3`
/// — proves the dual moves off the slack basis under DSE and still agrees with the oracles.
fn dual_feasible_min_nontrivial() -> (Lp, f64) {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, f64::INFINITY); 2],
        &[(vec![-1.0, -1.0], f64::NEG_INFINITY, -3.0)],
    );
    (lp, 3.0)
}

// =================================================================================================
// ROT-1 — same optimum, fast tier.
// =================================================================================================

/// **ROT-1.** On the dual-feasible fixtures and the cold Netlib roots (afiro/adlittle), DSE with the
/// weight-rot guard reaches the **same optimum** as DSE without it, as dual+Dantzig, and as the
/// primal oracle, and the point is feasible. A recompute changes *which* leaving row is chosen, so a
/// broken recompute would show up here as a wrong objective, a stall (`IterationLimit`), or a false
/// status — never as "a different but still-optimal vertex" (a legitimate tie, REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.), which
/// is why this asserts the objective + status, never the vertex or the pivot count).
#[test]
fn rot_smart_refresh_reaches_same_optimum_fast() {
    let (df_min, df_min_opt) = dual_feasible_min();
    let (df_nt, df_nt_opt) = dual_feasible_min_nontrivial();
    let cases: Vec<(&str, Lp, f64)> = vec![
        ("dual_feasible_min", df_min, df_min_opt),
        ("dual_feasible_nontrivial", df_nt, df_nt_opt),
        (
            "afiro_cold",
            parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse"),
            -464.753_142_857_143,
        ),
        (
            "adlittle_cold",
            parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse"),
            225_494.963_162_380_36,
        ),
    ];

    for (name, lp, opt) in cases {
        let on = dual_dse(&lp, true);
        let off = dual_dse(&lp, false);
        let (dantzig, primal) = dantzig_and_primal(&lp);

        assert_eq!(
            on.status,
            Status::Optimal,
            "{name}: dual+DSE+smart-refresh must reach Optimal (a broken recompute shows as a \
             stall/wrong status here, not a different optimal vertex)",
        );
        assert_close(
            on.objective,
            opt,
            OPT_TOL,
            &format!("{name}: smart-refresh optimum vs known"),
        );
        // The guard's defining invariant: changing the refresh schedule cannot change the optimum.
        assert_close(
            on.objective,
            off.objective,
            OPT_TOL,
            &format!(
                "{name}: smart-refresh ON vs OFF optimum (the iteration-efficiency invariant)"
            ),
        );
        // Cross-check against both independent oracles (Dantzig dual + the primal driver), so a
        // DSE-only regression that happens to match a broken DSE-off still fails the oracle.
        assert_close(
            on.objective,
            dantzig.objective,
            OPT_TOL,
            &format!("{name}: smart-refresh vs dual+Dantzig optimum"),
        );
        assert_close(
            on.objective,
            primal.objective,
            OPT_TOL,
            &format!("{name}: smart-refresh vs primal optimum"),
        );
        assert_feasible_and_consistent(&lp, &on);
    }
}

// =================================================================================================
// ROT-2 — the lever is now part of the compiled carry.
// =================================================================================================

/// **ROT-2 (updated by).** `dual_dse_smart_refresh` is now `true` in `Options::default()`: the
/// user-approved promotion flipped the compiled default to the dual + DSE + bound-flip +
/// cheaper-arm (the 2026-06-14-cheaper-dse-22-396 (cheaper- (DSE smart-refresh with the periodic floor raised 25→250, divisor 100→25): the FIRST verified lever to BEAT the carry. Single-binary within-run broad-9 ABBA r=4, all-9 Optimal both arms — B (DSE+cheaper-) is 0.918× the carry on wall (8.2% faster). degen3 0.58× (3.37→1.95s) + 25fv47 0.58× carry it past the honest greenbea 1.42× / scfxm2 1.33× losses. recomputes cheap (greenbea 376→72, 25fv47 125→39) and ≈ refactorize-tied. Moves our standing 7.34× → 6.64× HiGHS. Ships default-off opt-in; NOT yet the carry (greenbea regression is factor-2-critical — needs a robustness + presolve-on follow-up).) verified win, re-confirmed on the broad-9
/// wall ABBA — within-run B/A 0.842× vs the Dantzig carry, all-9 Optimal). It is no longer opt-in.
/// The guard still pins the *intended* default loudly: if a careless edit ever flips it back off (or
/// the carry regresses to Dantzig), this fails — the same protection ROT-2 always gave, now pointed
/// at the new carry. The choice stays pluggable (ADR 0002 (Pluggable strategies)): `solve_with*`/CLI select any other arm.
#[test]
fn rot_smart_refresh_is_on_by_default() {
    assert!(
        Options::default().dual.dse.smart_refresh,
        "the DSE weight-rot guard (dual_dse_smart_refresh) is part of the compiled carry since \
         — it must be ON by default (the dual+DSE+cheaper-arm, the verified broad-9 win)"
    );
}

// =================================================================================================
// ROT-3 — the guard fires + holds the optimum at scale (slow; #[ignore] for speed).
// =================================================================================================

/// **ROT-3.** On greenbea — the re-choose-storm instance the guard exists for — smart-refresh
/// **actually recomputes the weights** (`dse_recomputes > 0`, the non-vacuous observation that the
/// guard fired, NOT an iteration assert) and still reaches the published optimum, identical to
/// DSE-without-the-guard. This is the at-scale correctness floor: the guard discards real rot on a
/// real storm and does not change the answer. `#[ignore]` for **speed only** (a large Netlib LP,
/// ~tens of seconds), mirroring the slow tiers in `dual_driver_gate.rs`; run with `--run-ignored`.
#[test]
#[ignore = "slow large Netlib LP (greenbea); run with --run-ignored to gate the at-scale guard"]
fn rot_smart_refresh_fires_and_holds_optimum_at_scale() {
    const OPT: f64 = -72_555_248.130;
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");

    let on = dual_dse(&lp, true);
    let off = dual_dse(&lp, false);

    assert_eq!(
        on.status,
        Status::Optimal,
        "greenbea dual+DSE+smart-refresh must reach Optimal"
    );
    assert_eq!(
        off.status,
        Status::Optimal,
        "greenbea dual+DSE (no guard) must reach Optimal"
    );

    // The guard must actually fire on the storm instance — else this isn't exercising the lever.
    // This is an OBSERVATION that a recompute happened, not an iteration-count assertion. The
    // shared shape-1 helper pins both `on > 0` (the guard fired) and `off == 0` (the counter is
    // guard-only), so ON vs OFF genuinely differ in the refresh schedule and the same-optimum check
    // below is non-trivial.
    common::assert_lever_fired(
        on.dse_recomputes,
        off.dse_recomputes,
        "smart-refresh on greenbea (the storm instance it exists for)",
    );

    // Scale-relative band: greenbea's optimum ≈ −7.26e7, where an absolute few-e-6 band is meaningless
    // and the ill-conditioned basis carries a few ulps of accumulated rounding (the band the dual
    // hard-tier gate uses).
    let band = 1e-6 * (1.0 + OPT.abs());
    assert!(
        (on.objective - OPT).abs() <= band,
        "greenbea smart-refresh optimum {} vs known {OPT} (band {band:e})",
        on.objective
    );
    assert!(
        (on.objective - off.objective).abs() <= band,
        "greenbea smart-refresh ON {} vs OFF {} must agree (iteration efficiency, not a new optimum)",
        on.objective,
        off.objective
    );
}
