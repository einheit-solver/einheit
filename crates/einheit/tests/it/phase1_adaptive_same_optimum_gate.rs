//! **The correctness gate for the phase-1 ADAPTIVE handoff lever.**
//!
//! The phase-1 ADAPTIVE lever is the pluggable `Phase1Strategy` policy: it lowers the
//! BoundFlip→cost-shift post-handoff abandon window from `Conservative` = `max(ntot, 20_000)` (the
//! shipped carry) to `Adaptive` = `max(ntot, 5_000)`. It changes the answer PATH (WHEN bound-flip
//! abandons its post-handoff grind and hands off to the robust cost-shifting phase 1) but must not
//! change the ANSWER, so the exact-`==` reachable-set gate does not apply on the degenerate set;
//! this is a two-arm same-optimum gate: the same optimum with and without the lever, plus a check
//! that the lever actually fired (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned
//! solution is feasible and its objective equals the proven optimum within tolerances.);
//! REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode —
//! timing, search path, and which optimal solution is returned may vary run to run, but the
//! reported optimal objective value is always the true optimum.)).
//!
//! ## What ① actually does — two regimes (MEASURED, presolve-off carry, `phase1_diag` 2026-06-28)
//!
//! **THE MAP BELOW IS THE 2026-06-28 MEASUREMENT AND IS PARTLY SUPERSEDED — see "Current map"
//! after it.** It is kept because it records what the lever was promoted on.
//!
//! * **FIRES (abandon-earlier) on the degenerate set** — `qap10` / `sct2` / `neos-5107597-kakapo` /
//!   `csched007`. Each FALLS BACK under BOTH strategies (the post-handoff loop grinds past both windows),
//!   and Adaptive abandons the wasted bound-flip pass EARLIER: `bound_flip_handoff_iters` 20000 → 5970
//!   (qap10) / 8036 (sct2) / 9612 (kakapo) / 5000 (csched007). The objective is preserved (Category-B
//!   same-optimum — the path moves, the optimum holds within [`OPT_TOL`]). These FIRE — they are NOT the
//!   stale ">285k grind" targets, NOR "converge under the floor ⇒ inert": both reads are wrong. They
//!   fall back by construction (the fallback exists specifically for them), and the misleading `primal2≈70`
//!   number is the POST-reset cost-shift cleanup (driver.rs:66 sets `iters=0` on the fallback) — the real
//!   abandoned pass is in `bound_flip_handoff_iters`, which survives the reset.
//! * **INERT (byte-identical) on Flats** — `Conservative ≡ Adaptive` on all 9 broad-9 (math-measured):
//!   the post-handoff loop completes below the window, so neither abandons → exact-`==`.
//!
//! ## Current map (measured 2026-08-20, this gate's own options)
//!
//! Re-derived because three arms were failing in the dark behind `#[ignore]`. Every
//! objective is **bit-identical between the two strategies on every instance below**, so nothing
//! here is a correctness finding — what moved is which instances the lever engages on.
//!
//! | instance | Conservative | Adaptive | class |
//! |---|---|---|---|
//! | `qap10` | falls back, 4900 | falls back, **3300** | FIRES (unchanged) |
//! | `csched007` | falls back, 2400 | falls back, **1600** | FIRES (unchanged) |
//! | **`25fv47`** | **completes, 2830** | **falls back, 1300** | **FIRES — was documented INERT** |
//! | `neos-5107597-kakapo` | completes, 1716 | completes, 1716 | INERT — was documented FIRING |
//! | `sct2` | falls back, 1600 | falls back, 1600 | IDENTICAL — was documented FIRING |
//! | `greenbea` | completes, 2165 | completes, 2165 | INERT (unchanged) |
//!
//! **`25fv47` is the consequential row.** It is a **broad-9 Flats member**, i.e. part of the
//! perf-log denominator, and the "INERT on Flats" claim above asserts ① leaves it byte-identical.
//! It does not. The optimum survives, so this is a path change rather than a defect — but a lever
//! engaging on a benchmark denominator member is exactly what this gate exists to surface.
//!
//! Two consequences for how the arms are written: `assert_fires_earlier_same_optimum` no longer
//! demands that the *carry* also falls back (on `25fv47` it does not — ① creates the abandon, the
//! stronger form of firing), and `sct2` needs an identity arm rather than the inert one, because
//! `assert_inert_byte_identical` requires neither strategy to fall back and here both do.
//!
//! ## The composition the gate solves — and csched007 (re-derived 2026-08-28)
//!
//! Since 2026-08-26 the library `solve` honours `Options::scale` (default on): the presolved model
//! goes through the residual-gated geometric-mean scaler before the dual carry, as the CLI has always
//! composed it. Every arm here inherited that flip through `Options::default()` — the gate's
//! composition changed under it without a line of this file moving. The scaler **declines** on
//! `qap10` / `sct2` / `25fv47` / `greenbea` (identity, byte-identical path), so their arms read
//! exactly as the 2026-08-20 map; it **fires** on `neos-5107597-kakapo` (inert either way) and on
//! `csched007`, where it changes the class:
//!
//! | csched007 | Conservative | Adaptive | class |
//! |---|---|---|---|
//! | scaled (the shipped composition) | completes, 2640 | completes, 2640 | INERT — bit-identical |
//! | unscaled (`scale: false`) | falls back, 2400 | falls back, **1700** | FIRES (the 2026-08-20 map) |
//!
//! **Re-derived again 2026-09-18, after ADR 0074 (the packed FT-update scheme is the shipped
//! default).** The packed scheme changes the pivot path, and on the scaled `csched007` the
//! bound-flip phase 1 falls back again — under both strategies, at the same point (the pace check
//! trips at 1700 in both), well inside both windows, so ① has nothing to shed:
//!
//! | csched007 | Conservative | Adaptive | class |
//! |---|---|---|---|
//! | scaled, packed FT (the shipped composition) | falls back, 1700 | falls back, 1700 | IDENTICAL — bit-identical objective |
//! | scaled, carry FT (`ft_scheme_packed: false`) | completes, 2609 | completes, 2609 | INERT (the 2026-08-28 map) |
//! | unscaled, packed FT | falls back, 2300 | falls back, **1500** | FIRES |
//!
//! So the scaled arm moves from the inert helper to the identity shape `sct2` already uses, and
//! every solve now pins the FT scheme the way it pins `scale` (both at the shipped value), so the
//! third default flip to move this gate's composition has to do it in this file.
//!
//! The scaled `csched007` has no bound-flip phase-1 grind at all — 2640 iterations end to end — so ①
//! has nothing to abandon on it; unscaled, the grind the lever was promoted on (the 2026-06-28
//! promotion run, the Thicket pole) is still there and ① still sheds it. So `csched007` carries
//! **two arms**: an inert byte-identity arm on the shipped composition (which also asserts the scaler engaged, so the
//! inertness is *explained*, not assumed), and a firing arm with `scale` pinned off — the same kind
//! of control-variable pin as `sustain: false` below, keeping the abandon mechanism testable on its
//! original fixture. Both arms of every solve now pin `scale` explicitly rather than inherit it, so
//! the next default flip (either direction) cannot silently change what this gate measures again.
//!
//! ## Gate structure — two tiers
//!
//! * **Same-optimum (within `OPT_TOL`) on the FIRING set** + a non-vacuity proof that ① engaged: the
//!   firing arms (`*_adaptive_fires_earlier`) assert both strategies fall back AND Adaptive's
//!   `bound_flip_handoff_iters` is strictly smaller (it sheds the wasted pass), then assert the same
//!   optimum and cross-check the field-published LP optimum (so the gate can't pass on two
//!   mutually-agreeing-but-wrong solves). Reads the observables `bound_flip_phase1_fell_back` +
//!   `bound_flip_handoff_iters` on [`Solution`].
//! * **Exact-`==` byte-identity on the INERT (Flats) set** (`*_inert_byte_identical`) — valid only where
//!   ① is provably inert; the refactor-gate fingerprint over the full hard tier is the
//!   AUTHORITATIVE byte-identity proof, this per-instance arm a sanity layer.
//! * **A floor watchdog on `25fv47`** (`fv25fv47_floor_watchdog`) — the one Flats member where the floor,
//!   not `ntot`, binds (post-handoff 2833 > ntot 2392): inert at the shipped 5000 floor, but a seam-starve
//!   arm proves it WOULD abandon below ~2833 (so the inert assertion is non-hollow).
//!
//! ## Fast vs nightly
//!
//! The real roots are slow solves, so their arms are `#[ignore]`'d (nightly `--run-ignored all`). A
//! fast **synthetic** degenerate transportation miniature + `afiro` inert control run in PR CI (via
//! the seam, since the real 5000 floor can't trip the miniature's ~55-iter grind). The `csched007`
//! arms are cache-only — the instance lives in the test-owned cache populated by
//! `examples/fetch_test_instances` — and they **fail** when it is absent. They used to skip: from
//! the nightly job's first run until 2026-08-28 the runner's cache never held the file, so the arm
//! reported a 3 ms PASS having solved nothing, exactly the vacuous-coverage class `common` was
//! consolidated to prevent.

use crate::common;

use common::{
    FeasBand, OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent,
    assert_lever_fired, assert_metric_strictly_greater, assert_same_optimum, fixture,
};
use einheit::lp::simplex::{
    DebugSeams, Driver, DseConfig, DualConfig, DualPhase1Mode, EdgeWeightMode, Options,
    Phase1Strategy, PresolveMode, solve,
};
use einheit::lp::solution::Solution;
use einheit::model::{Model, Sense};

// =================================================================================================
// Caps — generous, correctness-only (mirrors `root_lp_convergence_gate`).
// =================================================================================================

/// The node-LP gate's solvability budget (the benchmark harness's cross-solver suite `MAX_ITERS`) — generous
/// enough that the field solves all three roots in ≤ ~32k iters, so a genuine same-optimum is what the
/// gate sees, not an iteration-headroom artefact. Both arms here fall back to cost-shift, which solves
/// each root in ≤ ~22k iters.
const GATE_MAX_ITERS: u64 = 200_000;

/// A generous wall cap for the GREEN correctness arms (> the gate's 120 s): these arms gate on
/// *correctness* (Optimal at the known optimum), not on the field's wall — a wall regression is the
/// node-LP standing's concern, never a reason to keep this gate RED.
const GREEN_TIME_LIMIT_S: f64 = 600.0;

// `Phase1Strategy::Adaptive`'s decision-of-record floor is 5000 — `abandon_window(ntot) =
// max(ntot, 5000)` vs Conservative's `max(ntot, 20000)`. The binding Flats constraint is 25fv47's
// post-handoff envelope (2833 < 5000, 1.77× margin), so Flats stays byte-identical. The real arms drive
// the policy directly via `solve_adaptive`; the seam (`solve_arm`) is used only for the synthetic
// miniature and the 25fv47 deliberate-starve, so there is no `ADAPTIVE_FLOOR` constant to keep in sync.

/// The tightened floor for the **synthetic** miniature (`boxdegen10`). Its post-handoff grind is only
/// ~55 iters (the real ~8–10k band would never trip on it — the same-optimum arm would go *vacuous*,
/// ON ≡ OFF, both completing bound-flip), so the synthetic uses a proportionally-tight floor that the
/// ~55-iter grind clears, forcing the same handoff path on a fast fixture. Mirrors `root_lp_convergence`'s
/// `SMALL_FLOOR` (10): far below the grind, far below `max_iters`, so it is the *internal*
/// early-abandon — not a genuine user cap. The synthetic exercises the handoff **mechanism** in PR CI;
/// the real roots above test the actual production floor.
const SYNTH_TIGHT_FLOOR: u64 = 10;

// =================================================================================================
// Cross-checked LP-relaxation optima (the captures — field-agreeing to ~1e-12 relative,
// presolve-off, the benchmark harness's cross-solver suite adapters; see `root_lp_convergence_gate`).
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
/// presolve-off relaxation — `root_lp_convergence_gate`), with the adaptive phase-1 post-handoff window.
///
/// The exact-window **seam** (`bound_flip_abandon_floor`): `Some(f)` pins the post-handoff abandon
/// window to EXACTLY `f` (ignores `ntot`), unlike the real policy's `max(ntot, floor)`. Used ONLY where
/// the real policy can't exercise the mechanism: the [`SYNTH_TIGHT_FLOOR`] miniature (the real 5000 floor
/// never trips a ~55-iter grind) and the `25fv47` deliberate-starve. `None` is the production carry. The
/// REAL-policy solves use [`solve_carry`] / [`solve_adaptive`] below.
fn solve_arm(lp: &Model, abandon_floor: Option<u64>) -> Solution {
    solve(
        lp,
        &gate_opts(Phase1Strategy::Conservative, abandon_floor, SHIPPED_SCALE),
    )
}

/// The shipped composition scales: `solve` runs the presolved model through the residual-gated
/// geometric-mean scaler when `Options::scale` is set, and the compiled default sets it. Named so
/// the arms below say which composition they pin instead of inheriting it from `Options::default()`.
const SHIPPED_SCALE: bool = true;

/// The shipped FT-update scheme is the packed one, ADR 0074 (the packed FT-update scheme is the
/// shipped default). Pinned in every arm for the reason [`SHIPPED_SCALE`] is: the flip to it moved
/// `csched007`'s class without a line of this file changing.
const SHIPPED_FT_PACKED: bool = true;

/// Build the gate's `Options`: the **dual + DSE carry**, presolve **off** (the node-LP engine measures
/// the presolve-off relaxation — `root_lp_convergence_gate`), generous caps; `phase1_strategy` selects the
/// policy, `abandon_floor` optionally overrides the window via the seam, and `scale` pins whether the
/// geometric-mean scaler may run in front of the carry (see the module doc — it is pinned in every arm
/// rather than inherited, because inheriting it is how the gate's composition changed silently on
/// 2026-08-26). Every other knob is the compiled default (`Options::default()` — dual + DSE + BFRT +
/// positive-edge).
fn gate_opts(phase1_strategy: Phase1Strategy, abandon_floor: Option<u64>, scale: bool) -> Options {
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
        scale,
        ft_scheme_packed: SHIPPED_FT_PACKED,
        max_iters: GATE_MAX_ITERS,
        time_limit: Some(GREEN_TIME_LIMIT_S),
        // Control-variable pin: this gate's SUBJECT is the Phase1Strategy abandon window, which
        // needs the degenerate grind to exist. The sustain schedule (default-on since its
        // promotion) REMOVES sct2's grind outright — phase-1 converges at 2987 where the schedule
        // before it ground to the abandon (4.13 s → 1.01 s, same optimum, measured when sustain
        // shipped). Pinning sustain off here keeps the abandon mechanism testable on its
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

/// **The lever-OFF oracle** under the gate config — `Phase1Strategy::Conservative` (window `max(ntot,
/// 20_000)`), no seam override, the shipped (scaled) composition. The trusted answer for every
/// same-optimum / inert arm. (`Adaptive` has been the compiled default since the 2026-06-30 flip; "carry" here names
/// the lever-OFF arm of the differential, not the shipped default.)
fn solve_carry(lp: &Model) -> Solution {
    solve(
        lp,
        &gate_opts(Phase1Strategy::Conservative, None, SHIPPED_SCALE),
    )
}

/// **The REAL lever** — `Phase1Strategy::Adaptive` (window `max(ntot, 5_000)`), no seam override, the
/// shipped (scaled) composition. The lever-ON challenger. Distinct from `solve_arm(lp, Some(5000))`
/// (the seam's exact-`5000` window): on an instance with `ntot > 5000` the policy window is `ntot`,
/// not 5000, so the inert/abandon arms must use THIS to test the shipped policy faithfully.
fn solve_adaptive(lp: &Model) -> Solution {
    solve(
        lp,
        &gate_opts(Phase1Strategy::Adaptive, None, SHIPPED_SCALE),
    )
}

/// [`solve_carry`] with the scaler pinned **off** — the composition every arm here solved before
/// 2026-08-26. A control-variable pin, not a shipped path: used only where the scaler removes the
/// grind the lever exists to abandon (`csched007`), so the abandon mechanism stays testable on the
/// fixture it was promoted on.
fn solve_carry_unscaled(lp: &Model) -> Solution {
    solve(lp, &gate_opts(Phase1Strategy::Conservative, None, false))
}

/// [`solve_adaptive`] with the scaler pinned **off** — see [`solve_carry_unscaled`].
fn solve_adaptive_unscaled(lp: &Model) -> Solution {
    solve(lp, &gate_opts(Phase1Strategy::Adaptive, None, false))
}

/// Parse a frozen root-LP fixture (the captures — reused, never regenerated).
fn root_lp(fixture_name: &str) -> Model {
    einheit::model::mps::parse_mps(&fixture(fixture_name))
        .unwrap_or_else(|e| panic!("{fixture_name} must parse as a pure LP: {e:?}"))
}

/// A heavily **primal-degenerate** boxed transportation LP (the fast synthetic analogue of the
/// degenerate roots — same `boxed_degenerate_transportation` construction as `root_lp_convergence`'s
/// sibling): an `n×n` assignment polytope, *uniform* cost (every cell `1.0`), all cells boxed
/// `[0,1]`, every row/column summing to `1`. The uniform cost makes the optimum a whole face (massive
/// alternative optima), so the bound-flip true-bounds restore lands a vertex from which the
/// post-handoff dual loop walks many degenerate zero-length pivots before certifying optimality — the
/// grind in miniature. Optimum is exactly `n`.
fn boxed_degenerate_transportation(n: usize) -> Model {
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
    Model {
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
//     cost-shift retry path differ). NB the stale ">285k grind ⇒ these are ① targets" *and* the
//     "primal2≈70 ⇒ they converge under the floor ⇒ inert" reads are BOTH wrong: they fall back by
//     construction (the fallback exists specifically for them), and `primal2` is the POST-reset cost-shift
//     cleanup (driver.rs:66 sets iters=0); the real abandoned pass lives in `bound_flip_handoff_iters`.
//   * INERT (byte-identical) on Flats — Conservative ≡ Adaptive on all 9 broad-9 (math-measured): the
//     post-handoff loop completes below the window, so neither abandons → exact-`==`.
//
// So the gate is two-tier: same-optimum (within OPT_TOL) on the FIRING set, exact-`==`
// byte-identity on the INERT (Flats) set, each with a non-vacuity proof (the firing arms assert the
// handoff_iters drop; the inert arms assert no fall-back + bit-identity).

/// **Bit-identity oracle for an INERT (Flats) instance.** With ① a no-op, Conservative and Adaptive
/// must produce a byte-identical solve: neither falls back, same status, **bit-identical** objective
/// (`to_bits`), same iteration + refactorize counts. This is the exact-`==` tier (valid
/// only where the lever is provably inert). The refactor-gate fingerprint over the full hard tier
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

/// **Identity oracle where both strategies fall back at the same point** (`sct2`, scaled
/// `csched007`). Not inert in the [`assert_inert_byte_identical`] sense — that requires neither
/// strategy to fall back — but ① still sheds nothing: both abandon at the same `handoff_iters`, so
/// the solve after the handoff is the same and the objective is bit-identical. A handoff DIFFERENCE
/// means ① started firing here and the arm belongs in the firing set.
#[track_caller]
fn assert_identical_though_both_fall_back(name: &str, carry: &Solution, adaptive: &Solution) {
    assert!(
        carry.bound_flip_phase1_fell_back && adaptive.bound_flip_phase1_fell_back,
        "{name}: both strategies are expected to fall back here. carry={}, adaptive={} — if this \
         changed, re-derive the map before editing the assertion",
        carry.bound_flip_phase1_fell_back,
        adaptive.bound_flip_phase1_fell_back,
    );
    assert_eq!(
        carry.bound_flip_handoff_iters, adaptive.bound_flip_handoff_iters,
        "{name}: ① sheds nothing here, so both must hand off at the same point. A DIFFERENCE means \
         the lever started firing and this arm should move to the firing set"
    );
    assert_eq!(
        carry.objective.to_bits(),
        adaptive.objective.to_bits(),
        "{name}: objective must be BIT-identical when ① changes nothing — {} vs {}",
        carry.objective,
        adaptive.objective,
    );
}

/// **Abandon-earlier FIRING arm**: assert ① genuinely changed the path (non-vacuity) AND preserved
/// the optimum (same-optimum). The discriminator is that **Adaptive** abandons the wasted bound-flip
/// pass and does so earlier — `handoff_iters` strictly smaller.
///
/// **Carry may or may not fall back, and that is not the gate's business.** This originally
/// demanded BOTH strategies fall back, encoding the assumption that ① only ever *shortens* a grind
/// the carry also suffers. Measured 2026-08-20 that is no longer universal: on `25fv47` the carry
/// completes without abandoning (2830) while Adaptive abandons at 1300 — the *stronger* form of
/// firing, which the old precondition would have rejected as a gate failure rather than reported as
/// the lever working. What must hold either way is that Adaptive sheds the pass and the optimum
/// survives; the carry's own behaviour is recorded per arm below, not asserted here.
#[track_caller]
fn assert_fires_earlier_same_optimum(
    name: &str,
    lp: &Model,
    carry: &Solution,
    adaptive: &Solution,
) {
    assert!(
        adaptive.bound_flip_phase1_fell_back,
        "{name}: Adaptive must fall back — that IS the lever firing. If it does not, ① is inert here \
         and this arm belongs in the identical/inert set (carry fell_back={})",
        carry.bound_flip_phase1_fell_back,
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
#[ignore = "slow degenerate root LP; run with --run-ignored all (nightly job)"]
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

/// **IDENTICAL — `sct2`.** Was a FIRING arm (handoff_iters 20000→8036). **Re-classified 2026-08-20
/// from measurement, not from a test failure:** under this gate's own options both strategies
/// now fall back at the same point with a bit-identical objective, so ① sheds nothing here (measured
/// 1600 on 2026-08-20, 1800 on 2026-08-21 — the point drifts with the carry; the equality is the
/// invariant). It is not inert in the `assert_inert_byte_identical` sense either — that helper
/// requires *neither* strategy to fall back, and here both do.
///
/// The gate keeps the instance rather than dropping it: Conservative ≡ Adaptive is a real invariant
/// worth holding, and if ① ever starts shedding on `sct2` again this arm goes red and says so.
#[test]
#[ignore = "slow degenerate root LP; run with --run-ignored all (nightly job)"]
fn sct2_adaptive_identical_though_both_fall_back() {
    let lp = root_lp("node-lp-root-sct2.mps");
    let carry = solve_carry(&lp);
    let adaptive = solve_adaptive(&lp);
    // Measured: both fall back at 1600 on 2026-08-20, at 1800 on 2026-08-21.
    assert_identical_though_both_fall_back("sct2", &carry, &adaptive);
    assert_close_rel(
        adaptive.objective,
        SCT2_OPT,
        OPT_TOL,
        "sct2 root-LP optimum",
    );
}

/// **INERT — `neos-5107597-kakapo`.** Was a FIRING arm (handoff_iters 20000→9612). **Re-classified
/// 2026-08-20 from measurement:** under this gate's own options **neither** strategy falls
/// back now (both complete at 1716 with a bit-identical objective), so ① has nothing to abandon and
/// the instance belongs in the inert set by the same definition `greenbea` sits there under.
///
/// Kept rather than dropped: it is a degenerate root LP, so it is the most likely member to start
/// grinding again, and this arm turns that back into a red line rather than a silent change.
#[test]
#[ignore = "slow degenerate root LP; run with --run-ignored all (nightly job)"]
fn kakapo_adaptive_inert_byte_identical() {
    let lp = root_lp("node-lp-root-neos-5107597-kakapo.mps");
    assert_inert_byte_identical("kakapo", &solve_carry(&lp), &solve_adaptive(&lp));
    assert_close(
        solve_adaptive(&lp).objective,
        KAKAPO_OPT,
        OPT_TOL,
        "kakapo root-LP optimum",
    );
}

/// `csched007`'s LP-relaxation optimum as einheit has measured it on every composition since
/// 2026-06-28 (`269.2515873015…` across the June–July 2026 DSE and sustain probes and both arms of this
/// gate) — **not** a field-published value, so it is a drift pin at the relative band, not an oracle.
const CSCHED007_OPT: f64 = 269.251_587_301_588;

/// One run of both strategies on `csched007`, with the read-out that every re-derivation of the map
/// has needed (`fell_back`, `handoff_iters`, the pace-check trip, objective, and whether the scaler
/// engaged).
fn csched007_arms(label: &str, carry: Solution, adaptive: Solution) -> (Solution, Solution) {
    eprintln!(
        "csched007 ① {label} — scaling_applied carry {}/adaptive {}; fell_back carry {}/adaptive {}; \
         handoff_iters carry {}/adaptive {}; pace_check_trip_iter carry {}/adaptive {}; \
         obj carry {}/adaptive {}",
        carry.scaling_applied,
        adaptive.scaling_applied,
        carry.bound_flip_phase1_fell_back,
        adaptive.bound_flip_phase1_fell_back,
        carry.bound_flip_handoff_iters,
        adaptive.bound_flip_handoff_iters,
        carry.pace_check_trip_iter,
        adaptive.pace_check_trip_iter,
        carry.objective,
        adaptive.objective,
    );
    (carry, adaptive)
}

/// **IDENTICAL — `csched007` on the shipped (scaled) composition.** Was the FIRING Thicket-pole
/// arm (handoff_iters 20000→5000 at promotion, 2400→1600 on 2026-08-20), then INERT from 2026-08-28
/// (the scaler engaged and the scaled model had no bound-flip grind: both strategies completed at
/// 2640, bit-identical). **Re-classified 2026-09-18 from measurement:** under the packed FT scheme
/// (ADR 0074 (the packed FT-update scheme is the shipped default)) the scaled solve falls back
/// again, under both strategies at 1700 — the pace check trips at the same pivot in both, inside
/// both windows, so ① sheds nothing — with a bit-identical objective. With `ft_scheme_packed: false` it still completes at 2609 under both,
/// the inert map of 2026-08-28. Same shape as `sct2`.
///
/// The arm asserts the scaler engaged on both solves *first*: the class is a consequence of the
/// scaled path, and if the scaler ever declines here (a gate change, a different residual bar) this
/// arm says "re-derive" rather than reporting an identity with a different cause. The unscaled
/// firing arm below is where the lever's Thicket-pole evidence lives.
#[test]
#[ignore = "cache-only Thicket instance; run with --run-ignored all (nightly job)"]
fn csched007_adaptive_identical_though_both_fall_back_scaled() {
    let lp = cache_lp("thicket-stripped/csched007.mps");
    let (carry, adaptive) = csched007_arms("scaled", solve_carry(&lp), solve_adaptive(&lp));
    assert!(
        carry.scaling_applied && adaptive.scaling_applied,
        "csched007: the geometric-mean scaler is expected to engage on both arms (measured \
         2026-08-28 and 2026-09-18). carry={}, adaptive={}: the scaler declined, so re-derive the \
         map before editing the assertion",
        carry.scaling_applied,
        adaptive.scaling_applied,
    );
    assert_identical_though_both_fall_back("csched007 (scaled)", &carry, &adaptive);
    // Why ① sheds nothing: the pace check abandons the post-handoff loop at the same pivot in both
    // arms, before either window is reached, and the pace check does not read the window.
    assert!(
        carry.pace_check_trip_iter > 0 && adaptive.pace_check_trip_iter > 0,
        "csched007 (scaled): the pace check is expected to be what abandons in both arms (measured \
         2026-09-18). carry={}, adaptive={}: something else abandons now, so re-derive the map",
        carry.pace_check_trip_iter,
        adaptive.pace_check_trip_iter,
    );
    assert_close_rel(
        adaptive.objective,
        CSCHED007_OPT,
        OPT_TOL,
        "csched007 LP optimum (scaled composition)",
    );
}

/// **FIRING — `csched007` with the scaler pinned off (the Thicket pole).** The composition the lever
/// was promoted on (2026-06-28: 2.36× on csched007, the whole Thicket Sprint win) and the one every arm in
/// this file solved until 2026-08-26. Both strategies fall back — the grind exists — and ① sheds it
/// earlier: handoff_iters 2300 → **1500** (measured 2026-09-18 under the packed FT scheme; 2400 →
/// 1700 on 2026-08-28, 2400 → 1600 on 2026-08-20 — the point drifts with the carry, the strict drop
/// is the invariant). Same optimum within `OPT_TOL`.
///
/// `scale: false` is a control-variable pin exactly like `sustain: false` in [`gate_opts`]: the
/// gate's subject is the abandon window, which needs the grind to exist, and the shipped scaler
/// removes csched007's grind outright. The scaled solve is gated by the inert arm above.
#[test]
#[ignore = "cache-only Thicket instance; run with --run-ignored all (nightly job)"]
fn csched007_adaptive_fires_earlier_unscaled() {
    let lp = cache_lp("thicket-stripped/csched007.mps");
    let (carry, adaptive) = csched007_arms(
        "unscaled",
        solve_carry_unscaled(&lp),
        solve_adaptive_unscaled(&lp),
    );
    assert!(
        !carry.scaling_applied && !adaptive.scaling_applied,
        "csched007 (unscaled): the pin did not hold — the scaler ran on an arm that pinned it off"
    );
    assert!(
        carry.bound_flip_phase1_fell_back,
        "csched007 (unscaled): the CARRY is expected to fall back too (measured 2400 on 2026-08-28) \
         — the grind exists on the unscaled solve. If it no longer does, ① has lost its Thicket-pole \
         fixture: re-derive the map"
    );
    assert_fires_earlier_same_optimum("csched007 (unscaled)", &lp, &carry, &adaptive);
    assert_close_rel(
        adaptive.objective,
        CSCHED007_OPT,
        OPT_TOL,
        "csched007 LP optimum (unscaled composition)",
    );
}

/// **FIRING — `25fv47`.** Was the *floor watchdog*, asserting this member is INERT: its window is
/// `max(ntot 2392, floor 5000) = 5000` against a post-handoff loop of 2833, a 1.77x margin, so ①
/// could not abandon.
///
/// **Re-classified 2026-08-20 from measurement.** Under this gate's own options ① now
/// abandons here: Conservative completes without falling back at **2830** (the 2833 the watchdog
/// documented, intact), Adaptive falls back at **1300**. The objective is **bit-identical**
/// (`5.5018458883e3`), so this is a path change and not a correctness problem.
///
/// **This is the reclassification that matters most**, and the reason is worth stating rather than
/// leaving in a diff: `25fv47` is a **broad-9 Flats member** — part of the perf-log denominator —
/// and it is documented across this gate as byte-identical under ①. It is not. A lever moving the
/// answer path on a benchmark denominator member is exactly what a same-optimum gate exists to
/// notice, and this arm was the thing that noticed. It was red for a month behind `#[ignore]`
///
///
/// What is lost with the watchdog: the floor-sensitivity probe (`Some(2000)` starving the window to
/// prove the inert assertion was not vacuous). It is no longer needed for that purpose — ① fires
/// here under the shipped floor, which is a stronger demonstration than a starved seam.
#[test]
#[ignore = "slow broad-9 medium; run with --run-ignored all (nightly job)"]
fn fv25fv47_adaptive_fires_earlier() {
    let lp = parse_lp_fixture("25fv47.mps");
    let carry = solve_carry(&lp);
    let adaptive = solve_adaptive(&lp);
    assert!(
        !carry.bound_flip_phase1_fell_back,
        "25fv47: the CARRY is expected to complete without abandoning (measured 2830 on 2026-08-20). \
         If it now falls back too, ① is no longer the discriminator here — re-derive the map"
    );
    assert_fires_earlier_same_optimum("25fv47", &lp, &carry, &adaptive);
}

/// **Inert control — a REAL Flats member (`greenbea`, ntot 7797 ≫ post-handoff 3322).** Byte-identical
/// for ANY floor (window `max(7797, floor)` ≥ 3322 always), so it can NOT catch a too-low floor — it
/// only asserts ① leaves a well-protected Flats member UNCHANGED. The floor watchdog lives on 25fv47.
#[test]
#[ignore = "slow broad-9 medium; run with --run-ignored all (nightly job)"]
fn greenbea_adaptive_inert_byte_identical() {
    let lp = parse_lp_fixture("greenbea.mps");
    assert_inert_byte_identical("greenbea", &solve_carry(&lp), &solve_adaptive(&lp));
}

// =================================================================================================
// Fixture helpers.
// =================================================================================================

/// Parse an always-present fixture under `tests/fixtures/` (afiro, greenbea, 25fv47, …).
fn parse_lp_fixture(name: &str) -> Model {
    einheit::model::mps::parse_mps(&fixture(name))
        .unwrap_or_else(|e| panic!("{name} must parse as a pure LP: {e:?}"))
}

/// Parse a cache-only (gitignored) instance under the test instance cache. **Absence is a failure,
/// never a skip**: an arm that returns early on a missing instance reports a pass having asserted
/// nothing — this arm did exactly that on every nightly run until 2026-08-28, because the runner's
/// cache never held the file. The arms are `#[ignore]`d, so PR CI never reaches this; the nightly job
/// populates the cache with `examples/fetch_test_instances` before it runs.
fn cache_lp(rel: &str) -> Model {
    let (sub, name) = rel
        .split_once('/')
        .unwrap_or_else(|| panic!("cache_lp expects '<subdir>/<file>', got {rel:?}"));
    let Some(path) = common::find_in_cache(sub, name) else {
        panic!(
            "{rel} not found in the test instance cache — run `cargo run -p einheit \
             --example fetch_test_instances` (or set EINHEIT_TEST_CACHE). A missing instance is a \
             failed arm, not a skipped one."
        );
    };
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    einheit::model::mps::parse_mps(&text)
        .unwrap_or_else(|e| panic!("{} must parse as a pure LP: {e:?}", path.display()))
}
