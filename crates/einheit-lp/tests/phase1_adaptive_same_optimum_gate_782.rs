//! **#782 — the correctness gate for the phase-1 ADAPTIVE handoff lever (#781).**
//!
//! The phase-1 ADAPTIVE lever (`math`, #781) is the pluggable `Phase1Strategy` policy: it lowers the
//! BoundFlip→cost-shift post-handoff abandon window from `Conservative` = `max(ntot, 20_000)` (the
//! shipped carry) to `Adaptive` = `max(ntot, 5_000)`. It changes the answer PATH (WHEN bound-flip
//! abandons its post-handoff grind and hands off to the robust cost-shifting phase 1) but must not change
//! the ANSWER, so the #482 exact-`==` reachable-set gate does not apply on the degenerate set; this is
//! the `lever-gate` skill's two-arm same-optimum gate ([[methodology]] oracle, REQ-CORRECT-01/05).
//!
//! ## What ① actually does — two regimes (MEASURED, presolve-off carry, `phase1_diag` 2026-06-28)
//!
//! * **FIRES (abandon-earlier) on the degenerate set** — `qap10` / `sct2` / `neos-5107597-kakapo` /
//!   `csched007`. Each FALLS BACK under BOTH strategies (the post-handoff loop grinds past both windows),
//!   and Adaptive abandons the wasted bound-flip pass EARLIER: `bound_flip_handoff_iters` 20000 → 5970
//!   (qap10) / 8036 (sct2) / 9612 (kakapo) / 5000 (csched007). The objective is preserved (Category-B
//!   same-optimum — the path moves, the optimum holds within [`OPT_TOL`]). These FIRE — they are NOT the
//!   stale "#721 >285k grind" targets, NOR "converge under the floor ⇒ inert": both reads are wrong. They
//!   fall back by construction (#721's fallback was built for them), and the misleading `primal2≈70`
//!   number is the POST-reset cost-shift cleanup (driver.rs:66 sets `iters=0` on the fallback) — the real
//!   abandoned pass is in `bound_flip_handoff_iters`, which survives the reset.
//! * **INERT (byte-identical) on Flats** — `Conservative ≡ Adaptive` on all 9 broad-9 (math-measured):
//!   the post-handoff loop completes below the window, so neither abandons → exact-`==`.
//!
//! ## Gate structure — two tiers per `/lever-gate`
//!
//! * **Same-optimum (within `OPT_TOL`) on the FIRING set** + a non-vacuity proof that ① engaged: the
//!   firing arms (`*_adaptive_fires_earlier`) assert both strategies fall back AND Adaptive's
//!   `bound_flip_handoff_iters` is strictly smaller (it sheds the wasted pass), then assert the same
//!   optimum and cross-check the field-published LP optimum (so the gate can't pass on two
//!   mutually-agreeing-but-wrong solves). Reads the #781 observables `bound_flip_phase1_fell_back` +
//!   `bound_flip_handoff_iters` on [`Solution`].
//! * **Exact-`==` byte-identity on the INERT (Flats) set** (`*_inert_byte_identical`) — valid only where
//!   ① is provably inert; the #563 refactor-gate fingerprint over the full hard tier is the
//!   AUTHORITATIVE byte-identity proof, this per-instance arm a sanity layer.
//! * **A floor watchdog on `25fv47`** (`fv25fv47_floor_watchdog`) — the one Flats member where the floor,
//!   not `ntot`, binds (post-handoff 2833 > ntot 2392): inert at the shipped 5000 floor, but a seam-starve
//!   arm proves it WOULD abandon below ~2833 (so the inert assertion is non-hollow).
//!
//! ## Fast vs nightly
//!
//! The real roots are slow solves, so their arms are `#[ignore]`'d (nightly `--run-ignored all`,
//! #521/#522). A fast **synthetic** degenerate transportation miniature + `afiro` inert control run in PR
//! CI (via the #739 seam, since the real 5000 floor can't trip the miniature's ~55-iter grind). The
//! `csched007` arm is cache-only (the gitignored stripped Thicket instance) and skips when absent.

mod common;

use common::{
    FeasBand, OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent,
    assert_lever_fired, assert_metric_strictly_greater, assert_same_optimum, fixture,
};
use einheit_lp::model::{Lp, Sense};
use einheit_lp::simplex::{
    DebugSeams, Driver, DseConfig, DualConfig, DualPhase1Mode, EdgeWeightMode, Options,
    Phase1Strategy, PresolveMode, solve,
};
use einheit_lp::solution::Solution;

// =================================================================================================
// Caps — generous, correctness-only (mirrors `root_lp_convergence_721`).
// =================================================================================================

/// The node-LP gate's solvability budget (`labs/src/benchmark/cross_solver_suite.py` `MAX_ITERS`) — generous
/// enough that the field solves all three roots in ≤ ~32k iters, so a genuine same-optimum is what the
/// gate sees, not an iteration-headroom artefact. Both arms here fall back to cost-shift, which solves
/// each root in ≤ ~22k iters.
const GATE_MAX_ITERS: u64 = 200_000;

/// A generous wall cap for the GREEN correctness arms (> the gate's 120 s): these arms gate on
/// *correctness* (Optimal at the known optimum), not on the field's wall — a wall regression is the
/// node-LP standing's concern (#695), never a reason to keep this gate RED.
const GREEN_TIME_LIMIT_S: f64 = 600.0;

// `Phase1Strategy::Adaptive`'s decision-of-record floor (#781) is 5000 — `abandon_window(ntot) =
// max(ntot, 5000)` vs Conservative's `max(ntot, 20000)`. The binding Flats constraint is 25fv47's
// post-handoff envelope (2833 < 5000, 1.77× margin), so Flats stays byte-identical. The real arms drive
// the policy directly via `solve_adaptive`; the seam (`solve_arm`) is used only for the synthetic
// miniature and the 25fv47 deliberate-starve, so there is no `ADAPTIVE_FLOOR` constant to keep in sync.

/// The tightened floor for the **synthetic** miniature (`boxdegen10`). Its post-handoff grind is only
/// ~55 iters (the real ~8–10k band would never trip on it — the same-optimum arm would go *vacuous*,
/// ON ≡ OFF, both completing bound-flip), so the synthetic uses a proportionally-tight floor that the
/// ~55-iter grind clears, forcing the same handoff path on a fast fixture. Mirrors `root_lp_convergence`'s
/// #721 `SMALL_FLOOR` (10): far below the grind, far below `max_iters`, so it is the *internal*
/// early-abandon — not a genuine user cap. The synthetic exercises the handoff **mechanism** in PR CI;
/// the real roots above test the actual production floor.
const SYNTH_TIGHT_FLOOR: u64 = 10;

// =================================================================================================
// Cross-checked LP-relaxation optima (the #721 captures — field-agreeing to ~1e-12 relative,
// presolve-off, `labs/src/benchmark/cross_solver_suite.py` adapters; see `root_lp_convergence_721`).
// =================================================================================================

/// `neos-5107597-kakapo` root-LP optimum — exactly zero ⇒ absolute band.
const KAKAPO_OPT: f64 = 0.0;
/// `qap10` root-LP optimum (HiGHS needs ~32k iters) ⇒ relative band.
const QAP10_OPT: f64 = 332.566_227_653_671;
/// `sct2` root-LP optimum ⇒ relative band.
const SCT2_OPT: f64 = -231.116_963_819_466_6;

// =================================================================================================
// Arms — the two solves the gate compares.
// =================================================================================================

/// Solve `lp` under the **dual + DSE carry**, presolve **off** (the node-LP engine measures the
/// presolve-off relaxation — `root_lp_convergence_721`), with the adaptive phase-1 post-handoff window.
///
/// The #739 exact-window **seam** (`bound_flip_abandon_floor`): `Some(f)` pins the post-handoff abandon
/// window to EXACTLY `f` (ignores `ntot`), unlike the real policy's `max(ntot, floor)`. Used ONLY where
/// the real policy can't exercise the mechanism: the [`SYNTH_TIGHT_FLOOR`] miniature (the real 5000 floor
/// never trips a ~55-iter grind) and the `25fv47` deliberate-starve. `None` is the production carry. The
/// REAL-policy solves use [`solve_carry`] / [`solve_adaptive`] below.
fn solve_arm(lp: &Lp, abandon_floor: Option<u64>) -> Solution {
    solve(lp, &gate_opts(Phase1Strategy::Conservative, abandon_floor))
}

/// Build the gate's `Options`: the **dual + DSE carry**, presolve **off** (the node-LP engine measures
/// the presolve-off relaxation — `root_lp_convergence_721`), generous caps; `phase1_strategy` selects the
/// policy and `abandon_floor` optionally overrides the window via the #739 seam. Every other knob is the
/// compiled default (`Options::default()` — dual + DSE + BFRT + positive-edge).
fn gate_opts(phase1_strategy: Phase1Strategy, abandon_floor: Option<u64>) -> Options {
    Options {
        driver: Driver::Dual,
        edge_weight: EdgeWeightMode::DualSteepestEdge,
        dual_phase1: DualPhase1Mode::BoundFlip,
        phase1_strategy,
        debug: DebugSeams {
            bound_flip_abandon_floor: abandon_floor,
            ..DebugSeams::default()
        },
        presolve: PresolveMode::Off,
        max_iters: GATE_MAX_ITERS,
        time_limit: Some(GREEN_TIME_LIMIT_S),
        // Control-variable pin: this gate's SUBJECT is the Phase1Strategy abandon window, which
        // needs the degenerate grind to exist. The #844 sustain schedule (default-on since its
        // promotion) REMOVES sct2's grind outright — phase-1 converges at 2987 where the pre-#844
        // schedule ground to the abandon (4.13 s → 1.01 s, same optimum; see the dse-sustain-844
        // run pages). Pinning sustain off here keeps the abandon mechanism testable on its
        // original fixtures; the sustain win itself is gated in `dse_sustain_gate.rs`.
        dual: DualConfig {
            dse: DseConfig {
                sustain: false,
                ..DseConfig::default()
            },
            ..DualConfig::default()
        },
        ..Options::default()
    }
}

/// **The shipped carry** under the gate config — `Phase1Strategy::Conservative` (window `max(ntot,
/// 20_000)`), no seam override. The lever-OFF oracle for every same-optimum / inert arm.
fn solve_carry(lp: &Lp) -> Solution {
    solve(lp, &gate_opts(Phase1Strategy::Conservative, None))
}

/// **The REAL #781 lever** — `Phase1Strategy::Adaptive` (window `max(ntot, 5_000)`), no seam override.
/// The lever-ON challenger. Distinct from `solve_arm(lp, Some(5000))` (the seam's exact-`5000` window):
/// on an instance with `ntot > 5000` the policy window is `ntot`, not 5000, so the inert/abandon arms
/// must use THIS to test the shipped policy faithfully.
fn solve_adaptive(lp: &Lp) -> Solution {
    solve(lp, &gate_opts(Phase1Strategy::Adaptive, None))
}

/// Parse a frozen root-LP fixture (the #721 captures — reused, never regenerated).
fn root_lp(fixture_name: &str) -> Lp {
    einheit_lp::mps::parse_mps(&fixture(fixture_name))
        .unwrap_or_else(|e| panic!("{fixture_name} must parse as a pure LP: {e:?}"))
}

/// A heavily **primal-degenerate** boxed transportation LP (the fast synthetic analogue of the
/// degenerate roots — same `boxed_degenerate_transportation` construction as `root_lp_convergence`'s
/// #721 sibling): an `n×n` assignment polytope, *uniform* cost (every cell `1.0`), all cells boxed
/// `[0,1]`, every row/column summing to `1`. The uniform cost makes the optimum a whole face (massive
/// alternative optima), so the bound-flip true-bounds restore lands a vertex from which the
/// post-handoff dual loop walks many degenerate zero-length pivots before certifying optimality — the
/// #721 grind in miniature. Optimum is exactly `n`.
fn boxed_degenerate_transportation(n: usize) -> Lp {
    let cells = n * n;
    let obj = vec![1.0; cells];
    let mut col_ptr = vec![0usize; cells + 1];
    let mut row_idx = Vec::with_capacity(2 * cells);
    let mut val = Vec::with_capacity(2 * cells);
    for i in 0..n {
        for j in 0..n {
            row_idx.push(i); // supply row i
            val.push(1.0);
            row_idx.push(n + j); // demand row n+j
            val.push(1.0);
            col_ptr[i * n + j + 1] = row_idx.len();
        }
    }
    Lp {
        name: format!("boxdegen{n}"),
        sense: Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; cells],
        col_upper: vec![1.0; cells],
        row_lower: vec![1.0; 2 * n],
        row_upper: vec![1.0; 2 * n],
        col_type: Vec::new(),
        col_names: (0..cells).map(|k| format!("x{k}")).collect(),
        row_names: (0..2 * n).map(|i| format!("c{i}")).collect(),
    }
}

// =================================================================================================
// What ① actually does (MEASURED on this build, presolve-off carry — `phase1_diag` 2026-06-28):
//   * FIRES (abandon-earlier) on the degenerate set — qap10 / sct2 / kakapo / csched007. Each FALLS
//     BACK under BOTH strategies (the post-handoff loop grinds past both windows), and Adaptive abandons
//     the wasted bound-flip pass EARLIER: handoff_iters 20000 → 5970 (qap10) / 8036 (sct2) / 9612
//     (kakapo) / 5000 (csched007). The objective is preserved exactly (332.566227653652 / -231.116…
//     / 0.0 under both), so it is a Category-B same-optimum, not bit-identical (handoff_iters + the
//     cost-shift retry path differ). NB the stale "#721 >285k grind ⇒ these are ① targets" *and* the
//     "primal2≈70 ⇒ they converge under the floor ⇒ inert" reads are BOTH wrong: they fall back by
//     construction (#721's fallback was built for them), and `primal2` is the POST-reset cost-shift
//     cleanup (driver.rs:66 sets iters=0); the real abandoned pass lives in `bound_flip_handoff_iters`.
//   * INERT (byte-identical) on Flats — Conservative ≡ Adaptive on all 9 broad-9 (math-measured): the
//     post-handoff loop completes below the window, so neither abandons → exact-`==`.
//
// So the gate is two-tier per /lever-gate: same-optimum (within OPT_TOL) on the FIRING set, exact-`==`
// byte-identity on the INERT (Flats) set, each with a non-vacuity proof (the firing arms assert the
// handoff_iters drop; the inert arms assert no fall-back + bit-identity).

/// **Bit-identity oracle for an INERT (Flats) instance.** With ① a no-op, Conservative and Adaptive
/// must produce a byte-identical solve: neither falls back, same status, **bit-identical** objective
/// (`to_bits`), same iteration + refactorize counts. This is the `/lever-gate` exact-`==` tier (valid
/// only where the lever is provably inert). The #563 refactor-gate fingerprint over the full hard tier
/// is the AUTHORITATIVE byte-identity proof; this per-instance arm is a sanity layer on top — if they
/// ever disagree, the fingerprint wins (flag it).
#[track_caller]
fn assert_inert_byte_identical(name: &str, carry: &Solution, adaptive: &Solution) {
    assert!(
        !carry.bound_flip_phase1_fell_back && !adaptive.bound_flip_phase1_fell_back,
        "{name}: ① must be INERT here — neither strategy may fall back (the post-handoff loop completes \
         below the window). carry fell_back={}, adaptive fell_back={}",
        carry.bound_flip_phase1_fell_back,
        adaptive.bound_flip_phase1_fell_back,
    );
    assert_eq!(
        carry.status, adaptive.status,
        "{name}: status must match (Conservative ≡ Adaptive)"
    );
    assert_eq!(
        carry.objective.to_bits(),
        adaptive.objective.to_bits(),
        "{name}: objective must be BIT-identical (Conservative ≡ Adaptive on an inert instance) — \
         {} vs {}",
        carry.objective,
        adaptive.objective,
    );
    assert_eq!(
        carry.iters, adaptive.iters,
        "{name}: iters must match (byte-identical solve)"
    );
    assert_eq!(
        carry.refactorizes, adaptive.refactorizes,
        "{name}: refactorizes must match (byte-identical solve)"
    );
}

/// **Abandon-earlier FIRING arm** for a degenerate instance: assert ① genuinely changed the path
/// (non-vacuity) AND preserved the optimum (same-optimum). Both strategies fall back; the discriminator
/// is that Adaptive abandons the wasted bound-flip grind earlier (`handoff_iters` strictly smaller).
#[track_caller]
fn assert_fires_earlier_same_optimum(name: &str, lp: &Lp, carry: &Solution, adaptive: &Solution) {
    assert!(
        carry.bound_flip_phase1_fell_back && adaptive.bound_flip_phase1_fell_back,
        "{name}: both strategies must fall back (the post-handoff loop grinds past both windows). \
         carry fell_back={}, adaptive fell_back={}",
        carry.bound_flip_phase1_fell_back,
        adaptive.bound_flip_phase1_fell_back,
    );
    // Non-vacuity: Adaptive's abandon window (`max(ntot, 5000)`) is strictly below Conservative's
    // (`max(ntot, 20000)`) — it sheds the wasted bound-flip pass. If this fails, ① is inert here
    // (engages-but-changes-nothing) — a finding, not a flake.
    assert_metric_strictly_greater(
        carry.bound_flip_handoff_iters,
        adaptive.bound_flip_handoff_iters,
        &format!("{name}: Adaptive abandons the bound-flip grind earlier than Conservative"),
    );
    // Same optimum (Category-B: the path moves, the optimum is preserved within OPT_TOL).
    assert_same_optimum(name, lp, carry, adaptive, FeasBand::Relative);
}

// =================================================================================================
// === FAST PR-CI tier ===
// =================================================================================================

/// **Same-optimum (fast).** On the synthetic degenerate transportation miniature the adaptive challenger
/// (tight seam floor → cost-shift handoff) and the carry (bound-flip completes) reach the same optimum
/// (`n`). The seam (exact-`SYNTH_TIGHT_FLOOR`) is the one legitimate non-policy knob: the real 5000 floor
/// can't trip a ~55-iter grind, so the miniature exercises the handoff MECHANISM in PR CI.
#[test]
fn synthetic_adaptive_reaches_same_optimum() {
    let lp = boxed_degenerate_transportation(10);
    let oracle = solve_arm(&lp, None); // carry: production floor, bound-flip completes (~55 iters)
    let challenger = solve_arm(&lp, Some(SYNTH_TIGHT_FLOOR)); // tight floor → cost-shift handoff
    assert_same_optimum("boxdegen10", &lp, &oracle, &challenger, FeasBand::Absolute);
    assert_close(
        challenger.objective,
        10.0,
        OPT_TOL,
        "boxdegen10 optimum (n = 10)",
    );
    assert_feasible_and_consistent(&lp, &challenger);
}

/// **Non-vacuity — guard-only (fast, the strongest proof).** On the synthetic miniature the carry
/// completes bound-flip below the floor (no fallback) while the tight floor forces the cost-shift handoff
/// — so the fall-back flag is set ONLY in the challenger. `assert_lever_fired` pins both that the lever
/// engaged and that the OFF arm is a true control, so `synthetic_adaptive_reaches_same_optimum` is
/// comparing two genuinely different executions, not a vacuous ON≡OFF.
#[test]
fn synthetic_adaptive_fires_guard_only() {
    let lp = boxed_degenerate_transportation(10);
    let oracle = solve_arm(&lp, None); // carry: bound-flip completes, NO fallback
    let challenger = solve_arm(&lp, Some(SYNTH_TIGHT_FLOOR)); // tight floor → cost-shift handoff
    assert_lever_fired(
        u64::from(challenger.bound_flip_phase1_fell_back),
        u64::from(oracle.bound_flip_phase1_fell_back),
        "phase-1 adaptive BoundFlip→cost-shift handoff on boxdegen10",
    );
}

/// **Inert control (fast).** A well-conditioned miniature (`afiro`) whose bound-flip post-handoff loop
/// completes far below the window: ① must be byte-identical (no fallback under either strategy). Guards
/// against an over-tight floor silently re-routing a well-conditioned solve.
#[test]
fn afiro_adaptive_inert_byte_identical() {
    let lp = parse_lp_fixture("afiro.mps");
    assert_inert_byte_identical("afiro", &solve_carry(&lp), &solve_adaptive(&lp));
}

// =================================================================================================
// === HARD tier (#[ignore], nightly --run-ignored all) ===
// =================================================================================================

/// **FIRING — `qap10`.** ① abandons the bound-flip grind earlier (handoff_iters 20000→5970) and lands
/// the same optimum, cross-checked against the field-published `332.566…`.
#[test]
#[ignore = "slow degenerate root LP (#782/#721); run with --run-ignored all (nightly #521/#522)"]
fn qap10_adaptive_fires_earlier() {
    let lp = root_lp("node-lp-root-qap10.mps");
    let carry = solve_carry(&lp);
    let adaptive = solve_adaptive(&lp);
    assert_fires_earlier_same_optimum("qap10", &lp, &carry, &adaptive);
    assert_close_rel(
        adaptive.objective,
        QAP10_OPT,
        OPT_TOL,
        "qap10 root-LP optimum",
    );
}

/// **FIRING — `sct2`.** handoff_iters 20000→8036; cross-checked against `-231.117…`.
#[test]
#[ignore = "slow degenerate root LP (#782/#721); run with --run-ignored all (nightly #521/#522)"]
fn sct2_adaptive_fires_earlier() {
    let lp = root_lp("node-lp-root-sct2.mps");
    let carry = solve_carry(&lp);
    let adaptive = solve_adaptive(&lp);
    assert_fires_earlier_same_optimum("sct2", &lp, &carry, &adaptive);
    assert_close_rel(
        adaptive.objective,
        SCT2_OPT,
        OPT_TOL,
        "sct2 root-LP optimum",
    );
}

/// **FIRING — `neos-5107597-kakapo`.** handoff_iters 20000→9612; optimum exactly `0.0`.
#[test]
#[ignore = "slow degenerate root LP (#782/#721); run with --run-ignored all (nightly #521/#522)"]
fn kakapo_adaptive_fires_earlier() {
    let lp = root_lp("node-lp-root-neos-5107597-kakapo.mps");
    let carry = solve_carry(&lp);
    let adaptive = solve_adaptive(&lp);
    assert_fires_earlier_same_optimum("kakapo", &lp, &carry, &adaptive);
    assert_close(
        adaptive.objective,
        KAKAPO_OPT,
        OPT_TOL,
        "kakapo root-LP optimum",
    );
}

/// **FIRING — `csched007` (the Thicket pole, cache-only).** ① abandons at 5000 vs Conservative's 20000.
/// math-measured: handoff_iters 20000→5000, objective moves ~3e-8 (same optimum within OPT_TOL). The
/// stripped Thicket instance is gitignored, so this skips gracefully when the cache is unpopulated
/// (PR CI) and runs in nightly/local. Reports the abandon-iter delta as the empirical seal on the page.
#[test]
#[ignore = "cache-only Thicket instance (#782/#781); run with --run-ignored all (nightly #521/#522)"]
fn csched007_adaptive_fires_earlier() {
    let Some(lp) = optional_cache_lp("thicket-stripped/csched007.mps") else {
        eprintln!(
            "csched007 cache fixture absent (gitignored); skipping the Thicket-pole firing arm"
        );
        return;
    };
    let carry = solve_carry(&lp);
    let adaptive = solve_adaptive(&lp);
    eprintln!(
        "csched007 ① — fell_back carry {}/adaptive {}; handoff_iters carry {}/adaptive {}; obj carry \
         {}/adaptive {}",
        carry.bound_flip_phase1_fell_back,
        adaptive.bound_flip_phase1_fell_back,
        carry.bound_flip_handoff_iters,
        adaptive.bound_flip_handoff_iters,
        carry.objective,
        adaptive.objective,
    );
    assert_fires_earlier_same_optimum("csched007", &lp, &carry, &adaptive);
}

/// **Floor watchdog — `25fv47`, the only Flats member where the floor (not ntot) binds.** The window is
/// `max(ntot, floor)`; `25fv47` is the unique Flats member whose post-handoff loop (2833) exceeds its own
/// `ntot` (2392), so its Adaptive window is `max(2392, 5000) = 5000 ≥ 2833` → INERT (1.77× margin), but
/// it WOULD abandon if the floor dropped below ~2833. Every other Flats member is ntot-protected at any
/// floor (greenbea ntot 7797 ≫ 3322). **Non-hollow:** the second arm starves the window via the seam
/// (`Some(2000) < 2833`) and asserts it DOES abandon — proving 25fv47 is genuinely floor-sensitive (so
/// the inert assertion is not vacuous). #563 fingerprint remains the authoritative byte-identity proof.
#[test]
#[ignore = "slow broad-9 medium (#782); run with --run-ignored all (nightly #521/#522)"]
fn fv25fv47_floor_watchdog() {
    let lp = parse_lp_fixture("25fv47.mps");
    let adaptive = solve_adaptive(&lp); // window max(2392, 5000) = 5000 ≥ 2833 → inert
    assert!(
        !adaptive.bound_flip_phase1_fell_back,
        "25fv47 must be byte-identical under Adaptive (window 5000 ≥ post-handoff 2833, 1.77× margin) — \
         it must NOT abandon. If RED: the floor dropped ≤ 2833 → NOT byte-identical on the binding Flats \
         member (cross-check the #563 fingerprint)."
    );
    let starved = solve_arm(&lp, Some(2000)); // seam window 2000 < 2833 → must abandon
    assert!(
        starved.bound_flip_phase1_fell_back,
        "25fv47 must abandon when its window (2000) < its post-handoff 2833 — it is the binding Flats \
         member (2833 > ntot 2392). If this does NOT fire, the watchdog is hollow (the fixture no longer \
         grinds past 2833)."
    );
    assert_same_optimum("25fv47", &lp, &adaptive, &starved, FeasBand::Relative);
}

/// **Inert control — a REAL Flats member (`greenbea`, ntot 7797 ≫ post-handoff 3322).** Byte-identical
/// for ANY floor (window `max(7797, floor)` ≥ 3322 always), so it can NOT catch a too-low floor — it
/// only asserts ① leaves a well-protected Flats member UNCHANGED. The floor watchdog lives on 25fv47.
#[test]
#[ignore = "slow broad-9 medium (#782); run with --run-ignored all (nightly #521/#522)"]
fn greenbea_adaptive_inert_byte_identical() {
    let lp = parse_lp_fixture("greenbea.mps");
    assert_inert_byte_identical("greenbea", &solve_carry(&lp), &solve_adaptive(&lp));
}

// =================================================================================================
// Fixture helpers.
// =================================================================================================

/// Parse an always-present fixture under `tests/fixtures/` (afiro, greenbea, 25fv47, …).
fn parse_lp_fixture(name: &str) -> Lp {
    einheit_lp::mps::parse_mps(&fixture(name))
        .unwrap_or_else(|e| panic!("{name} must parse as a pure LP: {e:?}"))
}

/// Parse a cache-only (gitignored) instance under `labs/cache/`, or `None` if absent — so a
/// cache-dependent arm skips gracefully in PR CI rather than failing.
fn optional_cache_lp(rel: &str) -> Option<Lp> {
    // Was crate-relative only, so in a worktree (no gitignored cache) this ALWAYS returned None
    // and the arm silently skipped — a real vacuous pass, not a graceful one (#1291).
    // A malformed `rel` is a programming error, not an absent instance — panic rather than
    // returning None, which the caller would read as "cache absent, skip gracefully".
    let (sub, name) = rel
        .split_once('/')
        .unwrap_or_else(|| panic!("optional_cache_lp expects '<subdir>/<file>', got {rel:?}"));
    let path = common::find_in_cache(sub, name)?;
    let text = std::fs::read_to_string(&path).ok()?;
    Some(
        einheit_lp::mps::parse_mps(&text)
            .unwrap_or_else(|e| panic!("{} must parse as a pure LP: {e:?}", path.display())),
    )
}
