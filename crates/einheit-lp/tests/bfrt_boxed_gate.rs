//! **The BFRT bound-flipping-ratio-test correctness gate.**
//!
//! The bound-flipping ratio test (`Options::bound_flip_ratio`, default **on** since) is the dual phase-2
//! *long step*: instead of stopping at the smallest breakpoint, the dual step walks *through* the
//! breakpoints of **boxed** nonbasics, flipping each to its opposite bound, until the accumulated
//! primal motion covers the leaving variable's bound-to-bound delta — one CHUZR + one aggregated
//! flip-FTRAN drives many flips plus the single real pivot. It is a **batched efficiency on boxed
//! LPs**, not a different optimum (Maros/Koberstein; HiGHS its final ratio-test pass).
//!
//! measured it as a real **boxed-LP win** with a **`greenbea` regression**; re-measured it
//! on the **PE + dense-LU-scatter-fuse carry** and promoted it to the **compiled default** — a verified
//! broad-9 wall win (within-run B/A 0.958×, ~4.2% faster, all-9 Optimal), greenbea the sole regressor
//! (1.22×) but rock-steady, shipped **UNGATED** (the boxed-fraction auto-gate was falsified). The lever
//! stays pluggable (ADR 0002 (Pluggable strategies): `lp.simplex.method.dual.ratio_test.bound_flip = false` turns it off). This gate is the correctness floor
//! under the lever; it does **not** assert iteration counts (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) bars wall/iter asserts) —
//! only that the lever is **on by default**, that turning it on **reaches the same optimum** as the
//! standard ratio test on a boxed LP that genuinely flips, and that its load-bearing **bit-identity
//! guard** (empty flip set ⇒ defer to the standard test) holds on a constructed 0 %-boxed LP.
//!
//! **update (composes with the PE carry; the "0 %-boxed ⇒ inert" claim is FALSIFIED).** Every solve
//! here forces only `driver/presolve/bound_flip_ratio` and inherits `..Options::default()` — which since
//! IS the shipped **dual + DSE + bound-flip + + positive-edge** carry. So these arms already test
//! BFRT *composed with the PE carry*. And measured that BFRT is **not** inert on the
//! 0 %-*structurally*-boxed instances: `degen3`/`25fv47` take real long steps on the PE carry
//! (`bound_flip_steps` 382 / 45 — measured at f5080f8) and still hit the published optimum. BFRT-5 guards
//! that. (The corollary: the structural boxed fraction does not predict BFRT engagement — the falsified
//! premise that killed the `bound_flip_ratio_auto` boxed-fraction gate.)
//!
//! ## What each gate proves
//!
//! * **BFRT-1 — boxed win is real + same-optimum** ([`bfrt_boxed_flip_reaches_same_optimum`]): on a
//!   small boxed LP constructed to **flip** (the long step crosses ≥1 boxed breakpoint —
//!   `bound_flips > 0`), BFRT-on reaches the same `Optimal` objective as BFRT-off **and** as the
//!   primal oracle, and the returned point is feasible. The flip-count assertion guarantees the test
//!   exercises the long-step path (not a vacuous degenerate-to-standard run).
//! * **BFRT-2 — the bit-identity guard holds** ([`bfrt_zero_boxed_defers_to_standard_test`]): on a
//!   0 %-boxed LP (no boxed nonbasics ⇒ no breakpoint can flip), BFRT-on takes **zero** flips
//!   (`bound_flips == 0`) and returns the **same status and objective** as BFRT-off. This is the
//!   load-bearing guard (`dual_ratio_test_bfrt`: `if flips.is_empty() { defer to dual_ratio_test }`)
//!   that keeps the 0 %-boxed instances (`degen3`/`25fv47`) on the exact standard path.
//! * **BFRT-3 — the lever is the compiled default** ([`bfrt_is_on_by_default`]): `Options::default()`
//!   has `bound_flip_ratio == true` since the promotion. A one-line guard that catches a careless
//!   revert silently dropping the verified broad-9 wall win, mirroring the carry-identity stamp.
//! * **BFRT-4 — the at-scale boxed win (slow, `#[ignore]`)**
//!   ([`bfrt_80bau3b_same_optimum_at_scale`]): the real measured win — `80bau3b` (~30 % boxed) under
//!   BFRT-on genuinely flips (`bound_flips > 0`) and hits its published optimum, identical to BFRT-off
//!   and the primal. `#[ignore]` for **speed** (large Netlib LP, ~tens of seconds), mirroring the
//!   slow tiers in `dual_driver_gate.rs` / `solve_factorization.rs`; run in the `--run-ignored` lane.
//! * **BFRT-5 — the long step fires + holds the optimum on the 0 %-structurally-boxed instances
//!   (slow, `#[ignore]`)** ([`bfrt_zero_structural_boxed_long_step_same_optimum_at_scale`]): the
//!   correction — on `degen3` and `25fv47` (0 % *structurally* boxed, yet the biggest long-step firers)
//!   BFRT-on the PE carry takes **real long steps** (`bound_flip_steps > 0`) and reaches the published
//!   optimum, identical to BFRT-off and the primal. This is the **non-vacuity** proof that BFRT engages
//!   on the instances found it wins on, and the **compose-with-PE-carry** confirmation. The counter
//!   asserted is `bound_flip_steps` (the BFRT long-step count) — NOT `bound_flips` (which conflates the
//!   dual phase-1 bound flips). `#[ignore]` for speed; `--run-ignored` lane.
//!
//! Presolve is pinned **off** on every dual solve here: tier-gated presolve otherwise reduces
//! the boxed structure before the driver runs, shadowing exactly the BFRT path under test (the same
//! footgun that broke three `dual_driver_gate` tests). Every assertion is **observable** — status,
//! objective, feasibility, and the public `bound_flips`/`bound_flip_steps` diagnostics — never the
//! dual's internal eta/flip representation.

mod common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, fixture};
use einheit_lp::simplex::{Driver, DualConfig, DualRatioConfig, Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense};

// =================================================================================================
// Construction helpers.
// =================================================================================================

/// Assemble an `Lp` from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes (CSC). Same shape as
/// the `dual_driver_gate.rs` / `expand_ratio_test_gate.rs` builders — a boxed column is one with a
/// **finite** `(lo, hi)` and `lo < hi`, the only kind BFRT can flip.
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
        name: "bfrt-gate".into(),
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

/// Solve `lp` with the **dual** driver, presolve pinned **off**, and BFRT set to `on`. Only
/// these three fields are forced — every other tolerance/cap is `Options::default()`, so the gate
/// measures *the BFRT lever alone* against the otherwise-identical standard-test run (`on = false`).
fn dual_solve(lp: &Lp, on: bool) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            dual: DualConfig {
                ratio: DualRatioConfig {
                    bound_flip: on,
                    ..DualRatioConfig::default()
                },
                ..DualConfig::default()
            },
            ..Options::default()
        },
    )
}

/// Solve `lp` with the **dual** driver, presolve off, **BFRT off**, and the **large-alpha**
/// pivot-quality band armed (`pivot_growth = Some(tau)`). BFRT-off is required — `pivot_growth` is
/// disabled under BFRT — so this is the *only* configuration that routes CHUZC through
/// `dual_choose_entering_large_alpha`. `dual_ratio_test` calls that function every CHUZC while the
/// band is armed (whether it returns a pick or defers), so this config guarantees its converted
/// `iget` sites execute — the coverage no BFRT/standard test provides.
fn dual_solve_large_alpha(lp: &Lp, tau: f64) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            dual: DualConfig {
                ratio: DualRatioConfig {
                    bound_flip: false,
                    pivot_growth: Some(tau),
                    movability_screen: false,
                    small_pivot_rel: DualRatioConfig::default().small_pivot_rel,
                    crossing_cap: false,
                    g1_absorb_skip: false,
                },
                ..DualConfig::default()
            },
            ..Options::default()
        },
    )
}

// =================================================================================================
// Fixtures.
// =================================================================================================

/// **A small boxed LP that BFRT genuinely flips.** A *dual-feasible* start (a `min` with
/// **non-negative** costs and a single `≥` row written as a negated `≤`, so every slack-basis reduced
/// cost is `c_j ≥ 0` — no phase 1) with **all four structural variables boxed `[0, 1]`**:
///
/// `min  x0 + 2 x1 + 3 x2 + 4 x3`   s.t.   `x0 + x1 + x2 + x3 ≥ 2.5`,   `x ∈ [0, 1]⁴`.
///
/// The driver must drive the `≥` row's slack out with a large primal swing; the dual step walks the
/// boxed breakpoints smallest-cost-first, **flipping** the two cheapest boxed vars to their upper
/// bound before the third var enters — a measured `bound_flips = 2` in a single `bound_flip_step`.
/// The optimum is the greedy fill of the cheapest capacity: `x0 = x1 = 1`, `x2 = 0.5`, `x3 = 0`, for
/// `1 + 2 + 1.5 = 4.5`. The value is unambiguous; the *vertex* may tie, so the gate asserts the
/// objective, never the point (LPs have optimal-face ties — asserting `x` would be a false failure).
fn boxed_flip_min() -> (Lp, f64) {
    let lp = build(
        Sense::Minimize,
        &[1.0, 2.0, 3.0, 4.0],
        &[(0.0, 1.0); 4],
        &[(vec![-1.0, -1.0, -1.0, -1.0], f64::NEG_INFINITY, -2.5)],
    );
    (lp, 4.5)
}

/// **A 0 %-boxed LP — the bit-identity-guard fixture.** Every structural variable is **one-sided**
/// (`[0, ∞)`), so *no* nonbasic has a finite opposite bound to flip to: `boxed_flip_side` returns
/// `None` for all of them and the BFRT walk's flip set is always empty. A dual-feasible `min` (the
/// same shape as `dual_driver_gate::dual_feasible_asym3`): `min x0 + 2 x1 + 3 x2` s.t. three negated
/// `≥` rows, `x ≥ 0`. Optimum `6`. On this **constructed** instance BFRT-on MUST behave bit-identically
/// to the standard test (the `flips.is_empty()` defer): it is the empty-flip-set path in miniature.
///
/// **NB — this is *not* "the `degen3`/`25fv47` path".** measured that real `degen3`/`25fv47` —
/// 0 %-*structurally*-boxed, yet — DO take BFRT long steps on the PE carry (`bound_flip_steps` 382 / 45):
/// their flippable breakpoints come from the broader problem (logical/range structure, the dual phase-1
/// bound-flip handling), not from boxed *structural* columns. So the structural boxed fraction does NOT
/// predict whether BFRT engages — the falsified premise behind the dropped `bound_flip_ratio_auto` gate.
/// This synthetic fixture guards the genuine empty-flip-set defer; BFRT-5 guards the real long-step path
/// on the 0 %-structurally-boxed instances.
fn zero_boxed_min() -> (Lp, f64) {
    let lp = build(
        Sense::Minimize,
        &[1.0, 2.0, 3.0],
        &[(0.0, f64::INFINITY); 3],
        &[
            (vec![-2.0, -1.0, 0.0], f64::NEG_INFINITY, -4.0),
            (vec![0.0, -1.0, -3.0], f64::NEG_INFINITY, -3.0),
            (vec![-1.0, 0.0, -2.0], f64::NEG_INFINITY, -5.0),
        ],
    );
    (lp, 6.0)
}

// =================================================================================================
// BFRT-0 — staging guarantee: the fixtures solve to their stated optima via the PRIMAL oracle,
// independent of the dual driver and of BFRT. A wrong fixture fails here, today, before any BFRT
// assertion can be misread as a BFRT bug.
// =================================================================================================

/// The hand-computed optima of both fixtures are correct under the free primal oracle — so when the
/// BFRT gates below assert "same optimum", the only variable in play is the dual + BFRT path, never a
/// wrongly-stated fixture value.
#[test]
fn bfrt_fixtures_solve_to_known_optima_under_primal() {
    for (lp, opt) in [boxed_flip_min(), zero_boxed_min()] {
        let sol = solve(&lp, &Options::default());
        assert_eq!(
            sol.status,
            Status::Optimal,
            "fixture must be Optimal under the primal oracle: {}",
            lp.name
        );
        assert_close(
            sol.objective,
            opt,
            OPT_TOL,
            "fixture known optimum (primal)",
        );
        assert_feasible_and_consistent(&lp, &sol);
    }
}

// =================================================================================================
// BFRT-1 — the boxed win is real and same-optimum.
// =================================================================================================

/// **BFRT-1.** On a boxed LP constructed to flip, the long step genuinely fires
/// (`bound_flips > 0`, `bound_flip_steps > 0` — this guards against a vacuous run where BFRT
/// degenerated to the standard pivot and proved nothing), reaches `Optimal`, and lands on the **same
/// objective** as both the standard ratio test (BFRT-off) and the primal oracle. The point is
/// feasible. Value, never vertex (optimal-face ties).
#[test]
fn bfrt_boxed_flip_reaches_same_optimum() {
    let (lp, opt) = boxed_flip_min();

    let off = dual_solve(&lp, false);
    let on = dual_solve(&lp, true);
    let primal = solve(&lp, &Options::default());

    // The long step actually fired — otherwise "same optimum" is vacuously true and the gate would
    // pass even if BFRT were a no-op.
    assert!(
        on.bound_flips > 0 && on.bound_flip_steps > 0,
        "BFRT must flip on this boxed fixture (else the gate is vacuous): \
         bound_flips={}, bound_flip_steps={}",
        on.bound_flips,
        on.bound_flip_steps
    );
    // The standard test takes no flips by construction (the counter is BFRT-only).
    assert_eq!(
        off.bound_flips, 0,
        "standard ratio test must report zero flips"
    );

    assert_eq!(on.status, Status::Optimal, "BFRT-on must reach Optimal");
    assert_eq!(off.status, Status::Optimal, "BFRT-off must reach Optimal");

    assert_close(on.objective, opt, OPT_TOL, "BFRT-on optimum vs known");
    assert_close(
        on.objective,
        off.objective,
        OPT_TOL,
        "BFRT-on optimum vs standard ratio test (the batched-efficiency invariant: same value)",
    );
    assert_close(
        on.objective,
        primal.objective,
        OPT_TOL,
        "BFRT-on optimum vs primal oracle (cross-check)",
    );
    assert_feasible_and_consistent(&lp, &on);
}

// =================================================================================================
// /— the large-alpha pivot-quality path (BFRT-off + pivot_growth) reaches the same optimum
// AND covers its converted `iget` sites (the coverage fixture the ratio-test iget batch requires).
// =================================================================================================

/// **/.** With BFRT off and `pivot_growth` armed, CHUZC routes through
/// `dual_choose_entering_large_alpha` (the Harris band + stable-pivot floor). This is the **only**
/// configuration that executes that function's converted unchecked indices — so it is the
/// coverage fixture the ratio-test iget batch's Miri set requires (qa gate). The band is a
/// pivot-quality *relaxation* — it never changes the optimum — so the value must match both the exact
/// standard test (BFRT off, `pivot_growth` off) and the primal oracle.
#[test]
fn large_alpha_pivot_growth_reaches_same_optimum() {
    let (lp, opt) = boxed_flip_min();

    let large_alpha = dual_solve_large_alpha(&lp, 1e-7);
    let standard = dual_solve(&lp, false); // BFRT off + pivot_growth off — the exact smallest-ratio test
    let primal = solve(&lp, &Options::default());

    assert_eq!(
        large_alpha.status,
        Status::Optimal,
        "large-alpha (pivot_growth) path must reach Optimal",
    );
    assert_close(
        large_alpha.objective,
        opt,
        OPT_TOL,
        "large-alpha optimum vs known",
    );
    assert_close(
        large_alpha.objective,
        standard.objective,
        OPT_TOL,
        "large-alpha is a pivot-quality relaxation — same optimum as the exact standard test",
    );
    assert_close(
        large_alpha.objective,
        primal.objective,
        OPT_TOL,
        "large-alpha optimum vs primal oracle (cross-check)",
    );
    assert_feasible_and_consistent(&lp, &large_alpha);
}

// =================================================================================================
// BFRT-2 — the bit-identity guard (empty flip set ⇒ defer to the standard test).
// =================================================================================================

/// **BFRT-2 (load-bearing).** On a 0 %-boxed LP there is no boxed nonbasic to flip, so the BFRT walk
/// always produces an **empty** flip set and the `flips.is_empty()` guard must defer to the standard
/// smallest-ratio test. Observable consequence: BFRT-on takes **zero** flips and returns the **same
/// status and objective** as BFRT-off. This is the guarantee that turning the lever on cannot perturb
/// the 0 %-boxed instances (`degen3`/`25fv47`) onto a different — possibly non-converging — path.
#[test]
fn bfrt_zero_boxed_defers_to_standard_test() {
    let (lp, opt) = zero_boxed_min();

    let off = dual_solve(&lp, false);
    let on = dual_solve(&lp, true);

    // The guard's defining signature: not a single flip is taken on a 0 %-boxed instance.
    assert_eq!(
        on.bound_flips, 0,
        "0 %-boxed instance must take zero BFRT flips (the empty-flip-set defer)"
    );
    assert_eq!(
        on.bound_flip_steps, 0,
        "0 %-boxed instance must take zero BFRT long-steps"
    );

    // ...and deferring to the standard test means the outcome is identical to BFRT-off.
    assert_eq!(
        on.status, off.status,
        "BFRT-on status must match BFRT-off on a 0 %-boxed instance"
    );
    assert_eq!(on.status, Status::Optimal, "must reach Optimal");
    assert_close(on.objective, opt, OPT_TOL, "0 %-boxed optimum vs known");
    assert_close(
        on.objective,
        off.objective,
        OPT_TOL,
        "BFRT-on must reach the same optimum as BFRT-off when no flip is possible (bit-identity)",
    );
    assert_feasible_and_consistent(&lp, &on);
}

// =================================================================================================
// BFRT-3 — the lever is the compiled default (promotion).
// =================================================================================================

/// **BFRT-3.** `bound_flip_ratio` is `true` in `Options::default()` since the promotion: the
/// long-step bound-flipping dual ratio test is now part of the shipped carry, a verified broad-9 wall
/// win (within-run B/A 0.958×, ~4.2% faster, all-9 Optimal) on top of the PE + dense-LU-scatter-fuse
/// carry. greenbea is the sole regressor (1.22×) but rock-steady; it is shipped UNGATED — the
/// boxed-fraction auto-gate was falsified by measurement (BFRT wins biggest on the 0%-boxed
/// czprob/degen3/25fv47). This guard now fails loudly if a careless revert ever turns BFRT back off
/// for everyone, mirroring the carry-identity stamp in `dse_carry_promotion_gate.rs`.
#[test]
fn bfrt_is_on_by_default() {
    assert!(
        Options::default().dual.ratio.bound_flip,
        "BFRT (bound_flip_ratio) must be ON by default since the promotion — a revert to false \
         silently drops a verified ~4-6% broad-9 wall win from the shipped carry"
    );
}

// =================================================================================================
// BFRT-4 — the at-scale boxed win (slow; #[ignore] for speed, run in the --run-ignored lane).
// =================================================================================================

/// **BFRT-4.** The real measured win: `80bau3b` (~30 % boxed) under BFRT-on genuinely flips
/// (`bound_flips > 0`) and reaches its published optimum, identical to the standard ratio test and to
/// the primal. This is the at-scale confirmation that the long step preserves correctness on a real
/// Netlib boxed instance — not just the synthetic fixture. `#[ignore]` for **speed only** (a large LP
/// through a long eta chain), mirroring the slow Netlib tiers in `dual_driver_gate.rs` /
/// `solve_factorization.rs`; run with `--run-ignored`.
#[test]
#[ignore = "slow large boxed Netlib LP (80bau3b); run with --run-ignored to gate the at-scale BFRT win"]
fn bfrt_80bau3b_same_optimum_at_scale() {
    const OPT: f64 = 987_224.192_41;
    let lp = parse_mps(&fixture("80bau3b.mps")).expect("80bau3b.mps must parse");

    let off = dual_solve(&lp, false);
    let on = dual_solve(&lp, true);
    let primal = solve(&lp, &Options::default());

    assert_eq!(
        on.status,
        Status::Optimal,
        "80bau3b BFRT-on must reach Optimal"
    );
    assert_eq!(
        off.status,
        Status::Optimal,
        "80bau3b BFRT-off must reach Optimal"
    );

    // The long step must actually fire on the ~30 %-boxed instance — else this is not the win path.
    assert!(
        on.bound_flips > 0,
        "BFRT must flip on the ~30 %-boxed 80bau3b (else not exercising the win): bound_flips={}",
        on.bound_flips
    );

    // Scale-relative band: 80bau3b's optimum ≈ 9.87e5, where an absolute few-e-6 band is meaningless
    // and the ill-conditioned basis carries a few ulps of accumulated rounding (same band the dual
    // hard-tier gate uses).
    let band = 1e-6 * (1.0 + OPT.abs());
    for (label, obj) in [
        ("BFRT-on", on.objective),
        ("BFRT-off", off.objective),
        ("primal", primal.objective),
    ] {
        assert!(
            (obj - OPT).abs() <= band,
            "80bau3b {label} optimum {obj} vs known {OPT} (band {band:e})"
        );
    }
    // The batched-efficiency invariant at scale: BFRT changes the path, not the value.
    assert!(
        (on.objective - off.objective).abs() <= band,
        "80bau3b BFRT-on {} vs BFRT-off {} must agree (same optimum, batched efficiency)",
        on.objective,
        off.objective
    );
}

// =================================================================================================
// BFRT-5 — the long step fires + holds the optimum on the 0 %-STRUCTURALLY-boxed instances.
// The falsified-premise correction: degen3/25fv47 are 0 % structurally boxed yet take the biggest BFRT
// long steps on the PE carry (measured bound_flip_steps 382 / 45 at f5080f8). Slow; #[ignore].
// =================================================================================================

/// **BFRT-5.** On `degen3` and `25fv47` — 0 % *structurally* boxed, yet the biggest BFRT
/// long-step firers on the broad-9 — BFRT-on the PE carry takes **real long steps**
/// (`bound_flip_steps > 0`, the non-vacuity proof that BFRT engages on the instances found it wins
/// on) and reaches the **published optimum**, identical to BFRT-off and the primal oracle. Two things at
/// once: (a) the **compose-with-the-PE-carry** confirmation — `..Options::default()` here is the shipped
/// dual+DSE+PE carry, so this proves BFRT preserves the optimum stacked on it; (b) the **falsified-premise
/// correction** — BFRT is NOT inert on the 0 %-structurally-boxed instances, so a boxed-fraction gate
/// (the dropped `bound_flip_ratio_auto`) would have wrongly turned it off here.
///
/// Asserts `bound_flip_steps` (the BFRT long-step count) — NOT `bound_flips`, which conflates the dual
/// **phase-1** bound flips with the BFRT long-step flips (`bound_flips` is non-zero in more cases and
/// would make a weaker non-vacuity claim). Objective, never vertex/iters (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). `#[ignore]`
/// for speed (large Netlib LPs); `--run-ignored` lane. Published optima: degen3 −987.294 (small ⇒
/// absolute band), 25fv47 5501.8458883 (moderate ⇒ scale-relative band).
#[test]
#[ignore = "slow Netlib LPs (degen3 + 25fv47); run with --run-ignored to gate the 0%-boxed long-step path"]
fn bfrt_zero_structural_boxed_long_step_same_optimum_at_scale() {
    // (instance, published optimum, absolute band tolerance) — degen3 small-magnitude (absolute OPT_TOL),
    // 25fv47 moderate (scale-relative band, the pitfall at ~5.5e3).
    let cases: &[(&str, f64, f64)] = &[
        ("degen3.mps", -987.294, OPT_TOL),
        ("25fv47.mps", 5501.8458883, 1e-6 * (1.0 + 5501.8458883)),
    ];

    for &(file, opt, band) in cases {
        let lp = parse_mps(&fixture(file)).unwrap_or_else(|e| panic!("{file}: {e}"));

        let off = dual_solve(&lp, false);
        let on = dual_solve(&lp, true);
        let primal = solve(&lp, &Options::default());

        assert_eq!(
            on.status,
            Status::Optimal,
            "{file} BFRT-on must reach Optimal"
        );
        assert_eq!(
            off.status,
            Status::Optimal,
            "{file} BFRT-off must reach Optimal"
        );
        assert_eq!(
            primal.status,
            Status::Optimal,
            "{file} primal must reach Optimal"
        );

        // The non-vacuity: the long step FIRES on this 0%-structurally-boxed instance (else this
        // arm proves nothing, and the falsified-premise correction it encodes would be vacuous). The
        // BFRT-specific counter — NOT bound_flips (which also counts phase-1 flips).
        assert!(
            on.bound_flip_steps > 0,
            "{file}: BFRT must take long steps on the PE carry (the finding — 0% structurally boxed \
             yet a big long-step firer): bound_flip_steps={}",
            on.bound_flip_steps
        );
        // ...and BFRT-off takes none (the counter is BFRT-only).
        assert_eq!(
            off.bound_flip_steps, 0,
            "{file}: BFRT-off must take zero long steps (the counter is BFRT-only)"
        );

        // Same optimum: BFRT-on == BFRT-off == primal == published, on the per-instance band.
        for (label, obj) in [
            ("BFRT-on", on.objective),
            ("BFRT-off", off.objective),
            ("primal", primal.objective),
        ] {
            assert!(
                (obj - opt).abs() <= band,
                "{file} {label} optimum {obj} vs published {opt} (band {band:e})"
            );
        }
        assert!(
            (on.objective - off.objective).abs() <= band,
            "{file} BFRT-on {} vs BFRT-off {} must agree (same optimum, batched efficiency on the PE carry)",
            on.objective,
            off.objective
        );
    }
}
