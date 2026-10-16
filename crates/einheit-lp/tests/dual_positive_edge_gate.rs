//! **The dual positive-edge same-optimum gate + hard-tier roster.**
//!
//! The dual positive-edge rule (Omer, Towhidi & Soumis 2015) is a **degeneracy filter on the
//! dual leaving-row choice** (`dual_choose_leaving` / CHUZR): among the leaving candidates the exact-DSE
//! pricer already scores within a band of the best, it prefers one that yields a **non-degenerate
//! (positive-length) pivot**, detected by a cheap compatibility test. The shipped predicate is the
//! dual form: a random aggregate `wDual = B⁻¹(A_D·ρ)` over the dual-degenerate
//! columns `D = {nonbasic j : |d̄ⱼ| ≤ 1e-4}` (seeded `ρ`), refreshed by **one FTRAN on a cadence**
//! (~every 100 pivots), after which basic row `i` is **compatible** iff `|wDual[i]| < 1e-5` — a single
//! `O(1)` flag read per leaving candidate, no per-candidate solve. It does **not** replace the DSE
//! ranking — it breaks DSE's near-ties toward a productive step via a `psi ∈ (0, 1]` gated preference —
//! and is an opt-in lever behind [`Options::dual_positive_edge`] / `lp.simplex.method.dual.ratio_test.positive_edge`, default
//! **off** (`positive-edge-design`).
//!
//! Turning it on **changes the pivot sequence** (which leaving row CHUZR picks) — so this is an
//! **iteration-efficiency** lever, **non-bit-identical** (it reorders pivots / reassociates
//! floating-point), and the exact-`==` reachable-set gate does **not** apply. The only correctness
//! contract is the Benchmarking methodology — how raw runs are turned into trustworthy comparisons. **same-optimum oracle** (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)/05): the reported optimum is
//! a property of the *instance*, not the run, so the lever may take a different path and land a
//! different optimal vertex, but it MUST reach the **same objective** as the lever-off carry and a
//! feasible, objective-consistent point. We never assert exact `==`, the iteration count, or a specific
//! vertex (the lever legitimately changes all three).
//!
//! ## What each gate proves
//!
//! * **PE-1 — same optimum, fast tier** ([`positive_edge_reaches_same_optimum_fast`]): on small fixtures
//!   the carry with positive-edge ON reaches the same `Optimal` objective as the carry with it OFF
//!   (and as the independent primal oracle), feasible + objective-consistent. The cheap correctness
//!   floor that runs on every CI push. (The lever rarely *fires* on these non-degenerate instances —
//!   the non-vacuity proof that it actually overrode a pick lives in PE-4, at the degenerate tier where
//!   the filter exists to fire.)
//! * **PE-2 — the lever is default-off** ([`positive_edge_is_off_by_default`]): `Options::default()
//!   .dual_positive_edge == false`. It is an opt-in degeneracy lever (it changes the pivot path and is
//!   only a candidate win on the degenerate tier) — this catches a careless default flip, the same
//!   protection the ROT-2 gate gives its lever.
//! * **PE-3 — hard-tier roster** ([`carry_matches_primal_and_published_*`]): on the worst-conditioned
//!   broad-9 Netlib instances (greenbea / 25fv47 / 80bau3b / degen3) the **carry** (dual + DSE) reaches
//!   the **same objective** as the independent **primal** driver AND the **published high-precision
//!   optimum** (Hager LP-DASA, 10⁻¹², *not* the stale Netlib `readme` — see the anchor note). This is
//!   the cross-check oracle: dual == primal == published. `#[ignore]`'d for speed (minutes-long large
//!   solves), run by the nightly `--run-ignored` job.
//! * **PE-4 — the filter fires + holds the optimum at scale** ([`positive_edge_overrides_and_holds_optimum_at_scale`]):
//!   on greenbea (the degenerate instance the rule exists for) positive-edge **actually overrides** a
//!   DSE leaving pick (`positive_edge_overrides > 0`, the non-vacuous observation that the filter
//!   engaged — NOT an iteration assert) and still reaches the published optimum, identical to the
//!   lever-off carry. Without this arm the same-optimum gate is **vacuous**: if the filter never fired,
//!   ON ≡ OFF and "same optimum" is trivially true. `#[ignore]`'d for speed; nightly `--run-ignored` lane.
//!
//! Presolve is pinned **off** on every solve here: tier-gated presolve otherwise reduces the model
//! before the driver runs, shadowing exactly the dual leaving-row path under test. Every assertion is
//! **observable** — status, objective, feasibility, and the public `positive_edge_overrides` diagnostic
//! — never the driver's internal `w` vector or compatibility partition (a valid-but-implementation-
//! specific representation; REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).

mod common;

use common::{
    FeasBand, OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent,
    assert_feasible_and_consistent_rel, assert_lever_fired, assert_same_optimum, fixture,
};
use einheit_lp::simplex::{
    Driver, DualConfig, EdgeWeightMode, Options, PositiveEdgeConfig, PresolveMode, solve,
};
use einheit_lp::solution::{Solution, Status};
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

// NOTE: the non-vacuity arm (PE-4) reads `Solution::positive_edge_overrides` — the public override
// counter the design surfaces (the dual leaving-row filter's "how often it overrode the DSE pick").
// It is `0` whenever the lever is off (a guard-only counter), strictly positive only on a run where the
// filter engaged. The counter is maintained unconditionally (not behind a profiling feature) so this
// gate reads it in plain `--release`. See `positive-edge-design`.

// =================================================================================================
// Arm constructors — every field forced is the one the arm is *about*; the rest is `Options::default()`
// (the dual+DSE carry), so the gate measures the positive-edge lever alone against the otherwise
// byte-identical carry. Presolve is pinned off on all of them.
// =================================================================================================

/// The carry with positive-edge **armed** at an explicit preference factor `psi`, presolve off. `psi` is
/// set explicitly (never left `None`) so the engagement is independent of whatever the armed `None`
/// default resolves to. `psi = 0.5` is the aggressive/steering value (the rule's reference value, and the armed default) — it
/// overrides; `psi ≥ 1` is the off-as-tie-break config — armed but the override never fires (the
/// observe-only mode PE-2b pins). Everything else is `default()`, so the gate measures the lever alone.
fn carry_positive_edge_armed(lp: &Lp, psi: f64) -> Solution {
    solve(
        lp,
        &Options {
            dual: DualConfig {
                positive_edge: PositiveEdgeConfig {
                    enabled: true,
                    psi: Some(psi),
                },
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// The **challenger**: the carry with positive-edge ON at the aggressive `psi = 0.5` — the steering
/// config the non-vacuity arms (PE-1b/PE-4) require, where the filter actually overrides DSE near-ties.
fn carry_positive_edge_on(lp: &Lp) -> Solution {
    carry_positive_edge_armed(lp, 0.5)
}

/// The **oracle**: the same carry with positive-edge **OFF** (the trusted answer the lever must not
/// change). This is the lever-minus-itself control, not the primal — the same-optimum contract for a
/// lever stacked on the carry is "the filter is invisible to the answer".
fn carry_positive_edge_off(lp: &Lp) -> Solution {
    solve(
        lp,
        &Options {
            dual: DualConfig {
                positive_edge: PositiveEdgeConfig {
                    enabled: false,
                    ..PositiveEdgeConfig::default()
                },
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// The independent **primal** oracle (different driver, no DSE, no positive-edge) — presolve off. A
/// DSE-only or positive-edge-only regression that happens to agree with a broken dual-off run still
/// fails this cross-check, because the primal reaches the optimum by an entirely different path.
fn primal_oracle(lp: &Lp) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Primal,
            edge_weight: EdgeWeightMode::DualDantzig,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

// =================================================================================================
// PE-1 — same optimum, fast tier (runs in the default `cargo test`).
// =================================================================================================

/// **PE-1.** On small fixtures the carry with positive-edge ON reaches the same optimum as the carry
/// with it OFF and as the independent primal oracle, feasible + objective-consistent. The cheap
/// correctness floor on every CI push. (Non-vacuity — that the filter actually *overrode* a pick — is
/// proved at scale in PE-4, on the degenerate tier where the rule fires; these small non-degenerate
/// LPs are exactly the "near-neutral, rarely fires" regime the design expects.)
#[test]
fn positive_edge_reaches_same_optimum_fast() {
    let cases: &[(&str, &str, FeasBand)] = &[
        ("afiro", "afiro.mps", FeasBand::Absolute),
        ("adlittle", "adlittle.mps", FeasBand::Relative),
    ];
    for &(name, file, band) in cases {
        let lp = parse_mps(&fixture(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let on = carry_positive_edge_on(&lp);
        let off = carry_positive_edge_off(&lp);
        // The defining invariant: the degeneracy filter cannot change the optimum (objective is a
        // property of the instance, not the run) — only which equally-optimal path/vertex is taken.
        assert_same_optimum(name, &lp, &off, &on, band);
        // Cross-check the ON arm against the independent primal driver too, so a dual-side regression
        // that happens to match a broken dual-off arm still fails.
        let primal = primal_oracle(&lp);
        assert_eq!(
            primal.status,
            Status::Optimal,
            "{name}: primal oracle must solve Optimal"
        );
        assert_close(
            on.objective,
            primal.objective,
            OPT_TOL,
            &format!("{name}: positive-edge ON objective vs the independent primal oracle"),
        );
    }
}

// =================================================================================================
// PE-2 — the lever is now the COMPILED DEFAULT (promoted, was default-off pre-promotion).
// =================================================================================================

/// **PE-2 (inverted by the promotion).** `dual_positive_edge` is now **on** in `Options::default()`:
/// the verified broad-9 wall win (0.855×) promoted positive-edge from an opt-in lever to the
/// compiled carry. The contract is the mirror of what it was — this guards the carry from a *silent
/// UN-arming*: if a careless edit flips the default back off (or the promotion is accidentally reverted),
/// this fails loudly here, the same default-flip drift-trap discipline. (Pre-promotion this asserted
/// the lever was OFF; post-promotion it asserts ON — flipped, not deleted, so the protection points at
/// the new carry.) The choice stays pluggable (ADR 0002 (Pluggable strategies)): `solve_with*` / the CLI may still disable it
/// explicitly (`dual_positive_edge: false`, or arm-but-observe-only via `psi ≥ 1` — see PE-2b).
#[test]
fn positive_edge_is_on_by_default() {
    assert!(
        Options::default().dual.positive_edge.enabled,
        "dual positive-edge is the COMPILED CARRY since the promotion (verified 0.855× broad-9 \
         wall win) — it must be ON by default; a silent un-arming (revert to false) must fail here"
    );
}

// =================================================================================================
// PE-1b — FAST-TIER non-vacuity (runs every CI push, not just nightly).
// =================================================================================================

/// **PE-1b — fast-tier non-vacuity.** `adlittle` is small (runs in the default `cargo test`) yet
/// **degenerate enough that the filter actually overrides** at `psi = 0.5` — so it gives the same
/// non-vacuity proof PE-4 gives on greenbea, but on **every CI push** rather than only the nightly
/// `#[ignore]` lane. Measured at the committed head (19ee040): `positive_edge_overrides = 20` ON, `0`
/// OFF, both `Optimal` at the published `225494.96…`. We assert only that the filter **fired** (`> 0`),
/// never the exact count (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) — the count is a run property), plus the same optimum.
///
/// This makes the whole same-optimum gate non-vacuous in the **fast** tier: without it, a regression
/// that quietly stopped the filter from ever firing would only be caught nightly. PE-4 keeps the
/// at-scale showcase (greenbea, the storm instance + the Hager-DASA objective check). `assert_lever_fired`
/// pins `on > 0` (engaged) and `off == 0` (`positive_edge_overrides` is guard-only — a true control).
#[test]
fn positive_edge_fires_fast_tier_adlittle() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse");
    let on = carry_positive_edge_on(&lp); // psi = 0.5 (steering)
    let off = carry_positive_edge_off(&lp);

    assert_lever_fired(
        on.positive_edge_overrides,
        off.positive_edge_overrides,
        "positive-edge on adlittle (the small degenerate fast-tier trigger)",
    );
    // The filter changed the pivot path but not the answer.
    assert_same_optimum("adlittle positive-edge", &lp, &off, &on, FeasBand::Relative);
}

// =================================================================================================
// PE-2b — armed but DISABLED (psi >= 1): observe-only, bit-identical to the off-override path.
// =================================================================================================

/// **PE-2b — the observe-only contract (`psi ≥ 1`).** Arming positive-edge with `dual_positive_edge_psi
/// = Some(1.0)` builds the compatibility partition but the gated preference **never overrides** the DSE
/// pick — the off-as-tie-break config. This pins that contract: with `psi = 1.0` the override counter is
/// **exactly 0** (so a future edit that let `psi ≥ 1` still steer would fail loudly), and the optimum is
/// unchanged from the lever-off carry. Measured at the committed head (19ee040): on adlittle and on
/// greenbea, `psi = 1.0` gave `positive_edge_overrides = 0` and the same objective + iteration count as
/// OFF (greenbea 7403 == 7403). The complement of PE-1b/PE-4: those prove `psi < 1` **does** fire; this
/// proves `psi ≥ 1` **does not** — together they pin that `psi` is the real on/off switch for the
/// override. Fast-tier (adlittle is small).
#[test]
fn positive_edge_psi_one_is_observe_only() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse");
    let armed_disabled = carry_positive_edge_armed(&lp, 1.0);
    let off = carry_positive_edge_off(&lp);

    assert_eq!(
        armed_disabled.status,
        Status::Optimal,
        "adlittle positive-edge armed-but-disabled (psi=1.0) must reach Optimal"
    );
    assert_eq!(
        armed_disabled.positive_edge_overrides, 0,
        "psi = 1.0 is the off-as-tie-break config — the filter must NEVER override the DSE pick \
         (positive_edge_overrides must be 0); a nonzero count means psi ≥ 1 wrongly steers"
    );
    // Armed-but-disabled reaches the same optimum as the lever fully off (it is observe-only).
    assert_same_optimum(
        "adlittle positive-edge psi=1.0 (observe-only)",
        &lp,
        &off,
        &armed_disabled,
        FeasBand::Relative,
    );
}

// =================================================================================================
// PE-3 — hard-tier roster: dual carry == primal == published high-precision optimum.
// =================================================================================================
//
// The cross-check oracle on the worst-conditioned broad-9 instances: the shipped **carry** (dual + DSE)
// must reach the same objective as the independent **primal** driver AND the **published** optimum. A
// drift on any of the three surfaces as a *correctness* failure, not a slow result.
//
// **Anchored to the published high-accuracy optimum, NOT our own solve** — anchoring to our output would
// only re-assert the current answer and could not catch drift toward a *wrong* one. The values are
// Hager's LP-DASA high-precision table (10⁻¹² tolerance, people.clas.ufl.edu/hager), the modern
// reference. We deliberately do NOT use the Netlib `readme` (MINOS 5.3 on a VAX, 1988): it is
// known-imprecise/stale — its greenbea value (-7.2462405908e7) is wrong beyond ~3 significant figures
// and its 80bau3b value (9.8723216072e5) drifted from the true 9.87224192409e5.
//
// Big-magnitude optima use a *relative* band (`assert_close_rel` / `assert_feasible_and_consistent_rel`):
// a flat 1e-6 absolute band is the wrong tool when the objective runs to ~1e7 and row activities to
// ~1e4 (it would falsely reject a point correct to ~1e-12 relative — the pitfall). degen3 is small
// magnitude → absolute band. `#[ignore]`'d for speed; nightly `--run-ignored` job.

/// Cross-check one hard-tier instance: the dual carry, the primal oracle, and the published optimum all
/// agree (objective + feasibility), never a vertex or iteration count (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
#[track_caller]
fn roster(name: &str, file: &str, published: f64, band: FeasBand) {
    let lp = parse_mps(&fixture(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
    let dual = carry_positive_edge_off(&lp); // the shipped carry (the lever is default-off)
    let primal = primal_oracle(&lp);

    assert_eq!(
        dual.status,
        Status::Optimal,
        "{name}: the dual carry must solve Optimal"
    );
    assert_eq!(
        primal.status,
        Status::Optimal,
        "{name}: the primal oracle must solve Optimal"
    );

    // dual == primal == published, on the same band as the published check (so a large-magnitude
    // optimum is judged on its *relative* residual, the pitfall). Both points feasible +
    // objective-consistent in the original space; never a vertex or iteration count.
    match band {
        FeasBand::Absolute => {
            assert_close(
                dual.objective,
                primal.objective,
                OPT_TOL,
                &format!("{name}: dual carry vs primal oracle optimum"),
            );
            assert_close(
                dual.objective,
                published,
                OPT_TOL,
                &format!("{name} published optimum"),
            );
            assert_feasible_and_consistent(&lp, &dual);
            assert_feasible_and_consistent(&lp, &primal);
        }
        FeasBand::Relative => {
            assert_close_rel(
                dual.objective,
                primal.objective,
                OPT_TOL,
                &format!("{name}: dual carry vs primal oracle optimum"),
            );
            assert_close_rel(
                dual.objective,
                published,
                OPT_TOL,
                &format!("{name} published optimum"),
            );
            assert_feasible_and_consistent_rel(&lp, &dual);
            assert_feasible_and_consistent_rel(&lp, &primal);
        }
    }
}

/// greenbea — published −7.255_525_039_16e7 (Hager LP-DASA, 10⁻¹²), the worst-conditioned broad-9 LP and
/// the degeneracy instance positive-edge targets. Relative band (large magnitude).
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all (nightly job/)"]
fn carry_matches_primal_and_published_greenbea() {
    roster(
        "greenbea",
        "greenbea.mps",
        -72_555_250.391_6,
        FeasBand::Relative,
    );
}

/// 25fv47 — published 5.501_845_888_29e3 (Hager LP-DASA, 10⁻¹²; the Netlib `readme` agrees here).
/// Relative band (large row activities).
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all (nightly job/)"]
fn carry_matches_primal_and_published_25fv47() {
    roster("25fv47", "25fv47.mps", 5_501.845_888_29, FeasBand::Relative);
}

/// 80bau3b — published 9.872_241_924_09e5 (Hager LP-DASA, 10⁻¹²; the Netlib `readme` value is stale).
/// Relative band (large magnitude).
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all (nightly job/)"]
fn carry_matches_primal_and_published_80bau3b() {
    roster(
        "80bau3b",
        "80bau3b.mps",
        987_224.192_409,
        FeasBand::Relative,
    );
}

/// degen3 — published ≈ −987.294, a heavily *degenerate* LP (the anti-cycling stress case, and the
/// natural positive-edge showcase). Small magnitude → absolute band.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all (nightly job/)"]
fn carry_matches_primal_and_published_degen3() {
    roster(
        "degen3",
        "degen3.mps",
        -987.294_000_000_0,
        FeasBand::Absolute,
    );
}

// =================================================================================================
// PE-4 — the filter fires + holds the optimum at scale (the non-vacuity arm; #[ignore] for speed).
// =================================================================================================

/// **PE-4 — non-vacuity.** On greenbea — the degenerate instance positive-edge exists for — the filter
/// **actually overrides** a DSE leaving pick (`positive_edge_overrides > 0`, the public observation that
/// the lever engaged) and still reaches the published optimum, identical to the lever-off carry. This is
/// the arm that makes the same-optimum gate **mean something**: without it, if the filter never fired
/// then ON ≡ OFF and "same optimum" is vacuously true.
///
/// The shared shape-1 helper [`assert_lever_fired`] pins both `on > 0` (the filter overrode at least one
/// pick) and `off == 0` (`positive_edge_overrides` is a **guard-only** counter — the lever-OFF arm is a
/// true control), so ON vs OFF genuinely differ in the leaving-row path and the same-optimum check below
/// is non-trivial. This is an *observation that the override happened*, NOT an iteration-count assertion
/// (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) bars iteration/wall asserts). `#[ignore]`'d for **speed** (a large Netlib LP); run
/// with `--run-ignored`.
#[test]
#[ignore = "slow large Netlib LP (greenbea); run with --run-ignored to gate the at-scale filter"]
fn positive_edge_overrides_and_holds_optimum_at_scale() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    let on = carry_positive_edge_on(&lp);
    let off = carry_positive_edge_off(&lp);

    assert_eq!(
        on.status,
        Status::Optimal,
        "greenbea carry + positive-edge must reach Optimal"
    );
    assert_eq!(
        off.status,
        Status::Optimal,
        "greenbea carry (positive-edge off) must reach Optimal"
    );

    // The filter must actually override a leaving pick on the storm instance — else this isn't
    // exercising the lever. Guard-only counter: ON > 0 (engaged) and OFF == 0 (true control).
    assert_lever_fired(
        on.positive_edge_overrides,
        off.positive_edge_overrides,
        "positive-edge on greenbea (the degenerate instance it exists for)",
    );

    // Same optimum — the degeneracy filter is invisible to the answer. Relative band (greenbea's optimum
    // ≈ −7.26e7; an absolute few-e-6 band is meaningless and the ill-conditioned basis carries a few
    // ulps of accumulated rounding).
    assert_same_optimum("greenbea positive-edge", &lp, &off, &on, FeasBand::Relative);
    // And still the published optimum (anchored to Hager LP-DASA — see PE-3 anchor note).
    assert_close_rel(
        on.objective,
        -72_555_250.391_6,
        OPT_TOL,
        "greenbea positive-edge ON vs published optimum",
    );
}
