//! **The EXPAND/Harris correctness & numerical gate (STAGED).**
//!
//! `` adds the **EXPAND** scheme (Gill, Murray, Saunders & Wright 1989) behind the
//! [`RatioTest`] seam (ADR 0002 (Pluggable strategies)): an *expanding* working tolerance — larger than `feas_tol` and
//! growing a touch each iteration — paired with a bounded feasibility **shift** so a returned
//! solution is still feasible to within `feas_tol` (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.)), plus a periodic reset. Unlike
//! the shipped [`Harris`], whose window is exactly `feas_tol` and is iteration-flat on our
//! tier, EXPAND admits longer steps / larger pivots **and** guarantees a strictly positive step
//! each iteration, which is what breaks degeneracy cycles without falling back to slow Bland.
//!
//! ## What this gate asserts (correctness, never speed)
//!
//! 1. **Seam contract (unit, generic over any `RatioTest`).** Whatever rule plugs into the seam —
//!    `Standard`, `Harris`, or the new `Expand` — it must: never select a non-blocking row; keep
//!    the post-step basis feasible to within `feas_tol` (with EXPAND's documented bounded slack);
//!    report `Unbounded` only when no row blocks; and handle the entering bound-flip, near-zero
//!    pivot, degenerate-tie, and negative-direction cases correctly. These are the adversarial
//!    numerical cases a ratio test breaks on.
//! 2. **Same optimum as the exact oracle (integration).** EXPAND solves every reference instance
//!    to the *same* known optimum as `Standard` (the exact min-ratio oracle) — observable RESULTS
//!    only (objective + feasibility), per REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.) (no ordering/timing assumptions).
//! 3. **Anti-cycling / termination (integration).** On a deliberately highly-degenerate LP, EXPAND
//!    terminates at the known optimum and does not stall — the expanding tolerance forces progress.
//!
//! ## Staging
//!
//! `` is not implemented yet, so there is no `Expand` rule to call. Until it lands this file:
//!   * runs the **seam-contract unit cases against `Standard` AND `Harris`** (both must already
//!     satisfy every invariant — they are the oracle scaffold the same assertions will hold the
//!     `Expand` rule to), and
//!   * keeps the integration cross-checks **`#[ignore]`** and parameterised on a `RATIO` rule that
//!     is `Harris` today (proving the harness + fixtures are sound) and flips to `Expand` in one
//!     line the moment lands. Search this file for `TODO`.
//!
//! Honest scope note: with `RATIO = Harris` the integration cross-check is iteration-flat (Harris
//! ≈ Standard on our tier — that is *why* exists), so it proves *correctness equivalence and
//! that the harness works*, not the iteration win. The iteration-count DROP is a **perf** claim the
//! researcher measures on data; this gate guards that the drop is never bought with a wrong
//! answer or a lost-feasibility solution. When lands, the `iters` cross-check below also
//! records that EXPAND's count is `<=` Standard's (a regression guard, not the headline number).

use crate::common;

use common::{OPT_TOL, assert_close, assert_close_rel, assert_feasible_and_consistent, fixture};
use einheit::lp::Devex;
use einheit::lp::basis::SparseLu;
use einheit::lp::ratio_test::{
    Expand, Harris, LeaveAt, RatioOutcome, RatioTest, RatioView, Standard,
};
use einheit::lp::simplex::{Options, solve_with_ratio_test};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;
use einheit::model::{Lp, Sense};

const INF: f64 = f64::INFINITY;
const FEAS: f64 = 1e-7;

// =================================================================================================
// Layer 1 — seam-contract unit cases, generic over any RatioTest rule.
//
// These run against EVERY rule the seam offers. They are the invariants the new `Expand` rule must
// also satisfy; today they pin `Standard` (the exact oracle) and `Harris`. When lands,
// add `&Expand::new()` (or whatever the constructor is) to `rules()` — one line — and the same
// invariants gate EXPAND for free.
// =================================================================================================

/// The rules under test. TODO: append the `Expand` rule here once it exists.
fn rules() -> Vec<(&'static str, Box<dyn RatioTest>)> {
    vec![
        ("Standard", Box::new(Standard)),
        ("Harris", Box::new(Harris::new())),
        ("Expand", Box::new(Expand::new())),
    ]
}

/// A `dir = +1` entering view (basic var `i` moves by `−col[i]·t`).
fn view<'a>(
    col: &'a [f64],
    value: &'a [f64],
    lower: &'a [f64],
    upper: &'a [f64],
    entering_flip: f64,
) -> RatioView<'a> {
    RatioView {
        col,
        basic_value: value,
        basic_lower: lower,
        basic_upper: upper,
        dir: 1.0,
        entering_flip,
        feas_tol: FEAS,
    }
}

/// **No rule fabricates a leave when nothing blocks.** All basic vars rise toward `+∞` uppers, so
/// every rule must report `Unbounded` — a false `Step` here is a lost `Unbounded` status
/// (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".)).
#[test]
fn every_rule_reports_unbounded_when_no_row_blocks() {
    let col = [-1.0, -2.0];
    let v = view(&col, &[0.0, 0.0], &[0.0, 0.0], &[INF, INF], INF);
    for (name, rule) in rules() {
        assert_eq!(
            rule.choose(&v),
            RatioOutcome::Unbounded,
            "{name}: must report Unbounded when no basic row blocks"
        );
    }
}

/// **Near-zero pivot is non-blocking for every rule.** A motion rate below `feas_tol` cannot block
/// within a useful step; pivoting on it would amplify round-off into a near-singular basis. Every
/// rule must treat it as non-blocking (here the only row, so `Unbounded`).
#[test]
fn every_rule_treats_sub_feasibility_pivot_as_non_blocking() {
    let tiny = 1e-12; // |delta| = 1e-12 < feas (1e-7)
    let col = [-tiny];
    let value = [0.0];
    let lower = [0.0];
    let upper = [tiny];
    let v = view(&col, &value, &lower, &upper, INF);
    for (name, rule) in rules() {
        assert_eq!(
            rule.choose(&v),
            RatioOutcome::Unbounded,
            "{name}: a sub-feasibility pivot must not block (near-singular-basis guard)"
        );
    }
}

/// **Entering bound-flip caps the step for every rule.** A basic row blocks at t=5 but the entering
/// variable hits its own opposite bound at t=2 first ⇒ a no-pivot bound flip (`leave: None`) at
/// t=2. EXPAND must respect the *exact* entering flip (it is a bound cap, not a relaxed breakpoint).
#[test]
fn every_rule_caps_at_the_entering_bound_flip() {
    let col = [-1.0];
    let v = view(&col, &[0.0], &[0.0], &[5.0], 2.0);
    for (name, rule) in rules() {
        match rule.choose(&v) {
            RatioOutcome::Step { t, leave } => {
                assert!(
                    (t - 2.0).abs() < 1e-9,
                    "{name}: the entering flip caps the step at 2, got {t}"
                );
                assert!(leave.is_none(), "{name}: a bound flip has no leaving row");
            }
            other => panic!("{name}: expected a bound-flip step, got {other:?}"),
        }
    }
}

/// **Negative direction blocks on the lower bound for every rule.** dir=−1 drives the basic var
/// *down* toward its lower bound; the leave must be reported `LeaveAt::Lower`. Guards the sign
/// handling EXPAND's shift must not corrupt.
#[test]
fn every_rule_blocks_on_lower_bound_in_negative_direction() {
    let col = [-2.0];
    let v = RatioView {
        col: &col,
        basic_value: &[3.0],
        basic_lower: &[1.0],
        basic_upper: &[INF],
        dir: -1.0,
        entering_flip: INF,
        feas_tol: FEAS,
    };
    for (name, rule) in rules() {
        match rule.choose(&v) {
            RatioOutcome::Step { t, leave } => {
                assert!((t - 1.0).abs() < 1e-9, "{name}: x falls 3→1 ⇒ t=1, got {t}");
                assert_eq!(
                    leave.unwrap().2,
                    LeaveAt::Lower,
                    "{name}: a downward move leaves at the lower bound"
                );
            }
            other => panic!("{name}: expected a step, got {other:?}"),
        }
    }
}

/// **The chosen leave is always a genuinely blocking row, and the step is feasibility-bounded.**
/// The seam's hardest contract (trait doc): a rule may pick *which* valid row leaves, but the row
/// must actually block and the returned step must keep the basis feasible to within `feas_tol`
/// (plus EXPAND's documented bounded relaxation). We verify this directly: for a random
/// non-degenerate box the chosen row's TRUE breakpoint must be within a tolerance band of the
/// returned step, and the step must not overrun the exact min ratio by more than the rule's
/// relaxation. This is the property an `Expand` rule with a buggy/unbounded shift would violate.
#[test]
fn chosen_leave_is_blocking_and_step_is_feasibility_bounded() {
    // A small deterministic LCG; we assert a *property*, never a fixed pivot order (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
    let mut state = 0x_2926_0029_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f64) / (1u64 << 31) as f64 // in [0,1)
    };

    // Each rule may overrun the exact min ratio only by its documented working tolerance: Standard a
    // hair of TIE_TOL slack, Harris its `feas_tol` window, and EXPAND `feas_tol + δ` with `δ < feas_tol`
    // (so `< 2·feas_tol`). Assert against EXPAND's documented maximum overrun — `2·feas_tol`, with a
    // `+ feas_tol` headroom for the floating breakpoint arithmetic — NOT a loose `1e-3`. This is the
    // load-bearing EXPAND check: a runaway shift that overran a bound by even `1e-4` (1000× the
    // δ < 1e-7 guarantee — an infeasible solution) must FAIL here. A larger band would let it pass.
    let relax_band = 3.0 * FEAS;

    for _ in 0..200 {
        let m = 2 + (next() * 6.0) as usize; // 2..=7 basic rows
        // Build a feasible, non-degenerate setup: all basic values strictly inside finite boxes,
        // moving up (dir=+1, col<0) so each row blocks at its (positive) upper breakpoint.
        let col: Vec<f64> = (0..m).map(|_| -(0.05 + next() * 2.0)).collect();
        let value: Vec<f64> = (0..m).map(|_| next() * 0.5).collect();
        let lower = vec![0.0; m];
        let upper: Vec<f64> = (0..m).map(|i| value[i] + 0.5 + next() * 5.0).collect();
        let v = view(&col, &value, &lower, &upper, INF);

        // The exact min ratio (the oracle floor every rule's step must be ≥ 0 and ≤ this + relax).
        let mut t_exact = INF;
        for i in 0..m {
            let delta = -col[i]; // dir=+1: delta = −dir·col[i]
            let t = (upper[i] - value[i]) / delta;
            if t < t_exact {
                t_exact = t;
            }
        }

        for (name, rule) in rules() {
            match rule.choose(&v) {
                RatioOutcome::Step { t, leave } => {
                    assert!(t >= -1e-12, "{name}: step must be ≥ 0, got {t}");
                    assert!(
                        t <= t_exact + relax_band,
                        "{name}: step {t} overruns the exact min ratio {t_exact} by more than the \
                         relaxation band {relax_band} — a lost-feasibility (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.)) overrun"
                    );
                    if let Some((row, pivot, at)) = leave {
                        // The chosen row must genuinely block: its TRUE breakpoint is within the
                        // relaxation band of the returned step, and its pivot is the reported one.
                        let delta = -col[row]; // dir=+1
                        let t_row = (upper[row] - value[row]) / delta;
                        assert!(
                            (t_row - t).abs() <= relax_band + 1e-9,
                            "{name}: chosen row {row} true breakpoint {t_row} is not the step {t}"
                        );
                        assert_eq!(at, LeaveAt::Upper, "{name}: upward move leaves at upper");
                        assert!(
                            (pivot - col[row]).abs() < 1e-12,
                            "{name}: reported pivot {pivot} ≠ col[{row}] {}",
                            col[row]
                        );
                        // The numerical heart of Harris/EXPAND: the chosen pivot is never a tiny one
                        // when a larger admissible pivot exists within the window.
                        assert!(
                            col[row].abs() >= FEAS,
                            "{name}: chosen pivot {} is below the feasibility floor",
                            col[row].abs()
                        );
                    }
                }
                RatioOutcome::Unbounded => {
                    panic!("{name}: a finite-box setup must block, got Unbounded")
                }
            }
        }
    }
}

/// **Degenerate tie — every rule preserves feasibility and picks a sound pivot.** Two rows block at
/// exactly the same step but with different pivot magnitudes (the classic degenerate vertex). Every
/// rule must take the same (zero-or-tiny) step and never select the sub-feasibility row. EXPAND's
/// expanding tolerance must not turn this into an infeasible overrun.
#[test]
fn every_rule_handles_a_degenerate_tie_soundly() {
    // Both rows already AT their upper bound (degenerate: true step 0), pivots 1 and 5.
    let col = [-1.0, -5.0];
    let value = [1.0, 5.0];
    let lower = [0.0, 0.0];
    let upper = [1.0, 5.0];
    let v = view(&col, &value, &lower, &upper, INF);
    for (name, rule) in rules() {
        match rule.choose(&v) {
            RatioOutcome::Step { t, leave } => {
                // The step is at most the rule's relaxation past zero — never a large infeasible jump.
                assert!(
                    (0.0..=1e-3).contains(&t),
                    "{name}: degenerate tie step {t} must be ~0 (≤ relaxation), not a big jump"
                );
                if let Some((row, _, _)) = leave {
                    assert!(
                        row == 0 || row == 1,
                        "{name}: leave is one of the two tied rows"
                    );
                }
            }
            other => panic!("{name}: expected a step at a degenerate vertex, got {other:?}"),
        }
    }
}

// =================================================================================================
// Layer 2 — integration cross-checks (full solves). #[ignore] + staged on the `RATIO` rule.
//
// TODO: change `ratio()` to return the `Expand` rule. Until then it is `Harris`, which proves
// the harness + fixtures are sound and that the seam-swapped solve still hits every known optimum.
// =================================================================================================

/// The ratio-test rule the integration cross-checks drive (: now `Expand`).
fn ratio() -> impl RatioTest + Clone {
    Expand::new()
}

/// Solve `lp` with the staged ratio rule (default `SparseLu` basis + `Devex` pricing) and the
/// exact `Standard` oracle, and assert: same status, same optimum (to `tol_*`), and a genuinely
/// feasible primal point for the staged rule. Returns `(staged_iters, standard_iters)` so the
/// caller can record the iteration cross-check once EXPAND lands.
fn cross_check(lp: &Lp, opt: f64, relative: bool) -> (u64, u64) {
    let m = lp.num_rows();
    let opts = Options::default();

    let staged = solve_with_ratio_test(lp, &opts, SparseLu::new(m), Devex::new(), ratio());
    let oracle = solve_with_ratio_test(lp, &opts, SparseLu::new(m), Devex::new(), Standard);

    assert_eq!(
        staged.status, oracle.status,
        "staged ratio rule and the Standard oracle must agree on the solve status"
    );
    assert_eq!(
        staged.status,
        Status::Optimal,
        "instance is feasible and bounded — must reach Optimal under the staged rule"
    );
    if relative {
        assert_close_rel(
            staged.objective,
            opt,
            OPT_TOL,
            "staged-rule optimum (relative)",
        );
    } else {
        assert_close(staged.objective, opt, OPT_TOL, "staged-rule optimum");
    }
    // The returned point must be genuinely feasible — EXPAND's relaxed acceptance must NOT leak an
    // infeasible solution out (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.)). This is the load-bearing EXPAND correctness check.
    assert_feasible_and_consistent(lp, &staged);

    (staged.iters, oracle.iters)
}

/// afiro — small, fast; runs unignored as the live smoke that the staged seam solves to optimum.
#[test]
fn staged_ratio_solves_afiro_to_optimum() {
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse");
    let (staged_iters, std_iters) = cross_check(&lp, -464.753_142_857_143, false);
    // Iteration cross-check (regression guard, not the headline). Deliberately a *generous* band, NOT
    // a strict `<=`: measured EXPAND-vs-Standard iters are mixed — fewer on 25fv47 (7079 vs 7121) and
    // 80bau3b (8471 vs 9076) but MORE on greenbea (33881 vs 31724). EXPAND's expanding tolerance is a
    // robustness/anti-cycling device, not a per-instance iteration win (that is the researcher's SGM
    // claim), so a strict `<=` here would be a *false* correctness assertion that fails on
    // greenbea. afiro is flat anyway (17 = 17); the band only catches a pathological blow-up.
    assert!(
        staged_iters <= std_iters * 2 + 50,
        "staged rule used {staged_iters} iters vs Standard {std_iters} — unexpected blow-up"
    );
}

/// adlittle — small Netlib, fast enough to run unignored.
#[test]
fn staged_ratio_solves_adlittle_to_optimum() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse");
    cross_check(&lp, 225_494.963_162_38, false);
}

/// 25fv47 — hard Netlib; same optimum under the staged rule as the exact oracle.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to gate the EXPAND ratio rule"]
fn staged_ratio_solves_25fv47_to_optimum() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47.mps must parse");
    cross_check(&lp, 5_501.845_888_3, false);
}

/// 80bau3b — hard Netlib (the one instance where Harris moved iters +0.5%); EXPAND must still hit
/// the known optimum with a feasible point.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to gate the EXPAND ratio rule"]
fn staged_ratio_solves_80bau3b_to_optimum() {
    let lp = parse_mps(&fixture("80bau3b.mps")).expect("80bau3b.mps must parse");
    cross_check(&lp, 987_224.192_41, false);
}

/// greenbea — the hard-tier heavyweight (also the eta-cliff / false-`Unbounded` canary). EXPAND's
/// expanding tolerance must not reintroduce a false `Unbounded`, and must reach the relative
/// optimum with a feasible point. This is the EXPAND gate's headline correctness case.
#[test]
#[ignore = "slow large Netlib LP (~60s release); run with --run-ignored all to gate the EXPAND ratio rule"]
fn staged_ratio_solves_greenbea_to_optimum() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    cross_check(&lp, -72_555_248.130, true);
}

// =================================================================================================
// Layer 3 — anti-cycling / termination on a deliberately degenerate LP (synthetic, deterministic).
// =================================================================================================

/// Build a small, **highly degenerate** LP: many constraints pass through the same vertex so the
/// naive exact ratio test takes a run of zero-length steps. EXPAND's expanding tolerance must force
/// a strictly positive step and terminate at the optimum without stalling (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.)/04). The
/// optimum is known by construction.
///
/// Construction: minimise `−Σ x_j` over `x ∈ [0, 1]^n` with `n` "diagonal" rows `x_j ≤ 1` plus
/// `n` redundant rows `x_j + x_{j+1} ≤ 2` (always slack at the optimum) — the all-ones vertex is
/// optimal with objective `−n`, and the redundant rows create degenerate ties along the way.
fn degenerate_box_lp(n: usize) -> (Lp, f64) {
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    // Diagonal upper-bound rows x_j ≤ 1 (as ≤ rows, lower −∞).
    for j in 0..n {
        let mut c = vec![0.0; n];
        c[j] = 1.0;
        rows.push((c, f64::NEG_INFINITY, 1.0));
    }
    // Redundant pairwise rows x_j + x_{j+1} ≤ 2 (slack at all-ones — the degeneracy source).
    for j in 0..n {
        let mut c = vec![0.0; n];
        c[j] = 1.0;
        c[(j + 1) % n] = 1.0;
        rows.push((c, f64::NEG_INFINITY, 2.0));
    }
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
    let lp = Lp {
        name: "degenerate-box".into(),
        sense: Sense::Minimize,
        obj: vec![-1.0; n], // minimise −Σx ⇒ push every x_j to its upper bound 1
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; n],
        col_upper: vec![1.0; n],
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    };
    (lp, -(n as f64)) // optimum at all-ones
}

/// **Anti-cycling / termination on a degenerate LP.** The staged rule must reach the known optimum
/// (`−n`) with a feasible point and without hitting the iteration cap (a cap-hit here would be a
/// stall — REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported correctly, distinct from "no solution found within limits".) "limit, not a false optimum"). Runs against the exact `Standard` oracle
/// too, so the case is proven solvable; EXPAND is the rule whose anti-cycling this guards.
#[test]
fn staged_ratio_terminates_on_a_degenerate_lp() {
    let (lp, opt) = degenerate_box_lp(16);
    let m = lp.num_rows();
    let opts = Options::default();

    let staged = solve_with_ratio_test(&lp, &opts, SparseLu::new(m), Devex::new(), ratio());
    assert_ne!(
        staged.status,
        Status::IterationLimit,
        "staged rule stalled on the degenerate LP (hit the iteration cap) — anti-cycling failed"
    );
    assert_eq!(
        staged.status,
        Status::Optimal,
        "degenerate LP is feasible and bounded — must solve to Optimal"
    );
    assert_close(staged.objective, opt, OPT_TOL, "degenerate-LP optimum");
    assert_feasible_and_consistent(&lp, &staged);
}
