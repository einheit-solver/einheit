//! **Every coefficient presolve computes carries a running error bound, and every zero-test is
//! taken against it — never against an absolute constant.**
//!
//! Equality substitution folds a pivot column out of every other row it touches: each fold adds
//! `delta = −c·(b/a_p)` to the dep's coefficient in that row. A coefficient built from `K` such
//! terms of magnitude up to `M` carries round-off of order `K·u·M`, so a sum that cancels
//! **exactly** in the model's decimal data does not come back as `0` — it comes back as a residual
//! that is tiny relative to `M` and arbitrarily large in absolute terms, and a later substitution
//! transports it, scaled by `c/a_p`, into rows whose own magnitudes say nothing about it. The
//! carry dropped a folded coefficient only below an absolute `1e-14`, kept the residual as a real
//! coefficient, and the singleton-row fold then divided the row's right-hand side by it.
//!
//! **Where it came from** (#1995). Mészáros `problematic/iprob`: 3000 doubleton equations
//! `aᵢ·x₁ + xᵢ = 1` over free columns and one dense row `Σ wᵢ·xᵢ = 1` whose weights are built so
//! that `Σ wᵢaᵢ = 0` exactly — the model is `0 = 1 − Σ wᵢ`, infeasible, and our own simplex proves
//! it so with presolve off (as do HiGHS and CLP). With presolve on the chain folded the whole model
//! into that one row, its hub coefficient read `~1e-10` after terms of order `1e5` were summed, the
//! hub was fixed at `~1e13`, and presolve reported **`Optimal` in zero simplex iterations** with a
//! point violating 2383 rows by up to `9e6`.
//!
//! **The fix.** Every coefficient and right-hand side in the working form carries a first-order
//! running bound on its absolute error (`u·|result|` per operation plus the operands' bounds,
//! propagated through every quotient, product and sum of the fold); a folded coefficient, a fresh
//! fill, a singleton row's coefficient and an empty row's right-hand side are each read as zero
//! when `|value| ≤ 2 × bound`. The empty row a dropped residual leaves behind is then judged by
//! the existing empty-row rule: excluded `0` → `Infeasible`. Under the rescan drain, iprob's
//! aggregator substitutes *through* the dense row once it has shrunk to 22 entries and the
//! residual arrives five pivots later in a row of scale `1` as `2.5e-9·x = 3.2e7` — a floor
//! relative to the row's own scale cannot see that, the transported bound can; the `iprob` arm
//! covers both drains.
//!
//! **Why the gate is synthetic, and why twenty-four members.** `iprob` lives in the gitignored test
//! cache, so the mechanism is rebuilt in-code at the magnitudes that bit: doubletons over free
//! columns onto one hub, folding into one dense row whose weights cancel exactly in decimal. The
//! closing weight `W[10]` is `−Σ_{i≠10} Wᵢ·Aᵢ` computed in exact rational arithmetic (`A[10] = 1`),
//! so the decimal sum is zero by construction; in `f64` the sequential fold leaves
//! `2.3e-10 … 9.3e-10` depending on the order (checked over twelve orders), which is **four orders
//! above the absolute floor and sixteen below the row's scale** — exactly the band the carry
//! misread. The chain is twenty-four long because the shipped aggregator substitutes through any
//! equality row whose fill stays under its per-row cap of 20: a dense row of ≤ 21 entries is itself
//! a pivot row, the cancellation is then routed through a row of scale `~1`, and the absolute floor
//! catches it there *by accident* — a twelve-member chain is `Infeasible` on the carry for the
//! wrong reason. `iprob`'s 3000-entry row is refused by that cap, so the doubletons drive it; with
//! 24 members the dense row is refused too (23 fills > 20) and the synthetic follows iprob's route.
//! Against the carry this file's `an_exact_…` arm reports `Optimal` (verified on the pre-fix tree).
//!
//! * `an_exact_cancellation_leaves_an_infeasible_model_not_an_optimal_one` — the incident's
//!   mechanism: presolve concludes `Infeasible`, the production path agrees with the presolve-off
//!   oracle.
//! * `the_residual_the_data_leaves_sits_between_the_two_floors` — non-vacuity: the fold residual
//!   these constants leave is above the absolute floor (the carry would have kept it) and far
//!   below the row-scale floor (the fix drops it), in both fold orders.
//! * `a_consistent_chain_still_solves_and_postsolves_to_a_feasible_point` — the feasible twin
//!   (right-hand side consistent with the cancellation): `Optimal`, and the postsolved point
//!   satisfies every original row.
//! * `a_genuine_small_coefficient_is_not_dropped` — the other side: when the weights do NOT
//!   cancel, the hub coefficient survives and the unique optimum is reached, matching the
//!   presolve-off oracle and the hand value. The row-scale floor narrows nothing real.
//! * `iprob_is_proved_infeasible_with_presolve_on` — the incident itself, from the test cache
//!   (`cargo run -p einheit-lp --example fetch_test_instances`), a sub-second solve, under the
//!   shipped cursor drain (the in-row residual) and the rescan drain (the transported one, which
//!   the carry answered with a *second, different* wrong optimum, `2906.15` against `3562.32`).

mod common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, cache_dirs};
use einheit_lp::model::{Lp, Sense};
use einheit_lp::mps::parse_mps;
use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::Status;

const INF: f64 = f64::INFINITY;

/// Presolve's absolute fill floor (`FILL_TOL` in `presolve.rs`). Mirrored here so the
/// non-vacuity arm pins the band the incident sat in; if the constant moves, re-read this gate
/// rather than re-baselining it.
const SHIPPED_FILL_TOL: f64 = 1e-14;
/// The relative size a running error bound can reach on a fold of this length — `K·u` with
/// `K = 24` is `2.7e-15`; the arm below asks the residual to sit under a thousand times that of
/// the row's scale, i.e. inside the band the bound covers, while the genuine-coefficient arm
/// sits six orders outside it.
const BOUND_BAND_REL: f64 = 1e-11;

/// Doubleton coefficients on the hub: row `i+1` is `A[i]·x0 + x_{i+1} = 1`. Every `|A[i]| < 10`,
/// so with the unit coefficient on `x_{i+1}` both members clear the `0.1` threshold-Markowitz
/// floor and the least-fill preference eliminates `x_{i+1}` (two rows) rather than the hub
/// (twenty-four). `A[10] = 1` is the closing column.
const A: [f64; 24] = [
    0.953, 0.373, 4.84, 0.275, 6.32, 0.873, 0.392, 0.735, 1.25, 0.912, 1.0, 0.393, 6.78, 5.59,
    0.604, 5.84, 0.774, 0.86, 8.22, 5.52, 3.97, 0.694, 0.402, 3.94,
];
/// Dense-row weights: `W[10] = −Σ_{i≠10} W[i]·A[i]` exactly (denominator 1000), so `Σ W·A = 0` in
/// decimal. The magnitudes (`1e2 … 5e6`) are iprob's: large enough that the `f64` fold residual
/// clears the absolute floor by four orders.
const W: [f64; 24] = [
    392.0,
    13800.0,
    97300.0,
    368000.0,
    75500.0,
    347000.0,
    48400.0,
    873.0,
    68800.0,
    100000.0,
    -5295429.831,
    550000.0,
    275.0,
    53200.0,
    252000.0,
    62800.0,
    207000.0,
    495000.0,
    6820.0,
    23600.0,
    7850.0,
    327000.0,
    798000.0,
    344000.0,
];

/// The hub chain: column 0 is the hub `x0`, columns `1..=24` the chain members, all free.
/// Row 0 is the dense row `Σ W[i]·x_{i+1} = rhs0`; row `i+1` is `A[i]·x0 + x_{i+1} = 1`.
/// `closing_shift` is added to `W[10]` — `0.0` keeps the exact cancellation, anything else leaves
/// a genuine hub coefficient of `−closing_shift` in the reduced dense row.
fn hub_chain(rhs0: f64, closing_shift: f64, obj_on_x1: f64) -> Lp {
    let k = A.len();
    let n = k + 1;
    let mut col_ptr = vec![0usize];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    // column 0: the hub, in every doubleton row.
    for (i, &a) in A.iter().enumerate() {
        row_idx.push(i + 1);
        val.push(a);
    }
    col_ptr.push(row_idx.len());
    // columns 1..=k: the dense row, then the member's own doubleton.
    for (i, &w) in W.iter().enumerate() {
        row_idx.push(0);
        val.push(if i == 10 { w + closing_shift } else { w });
        row_idx.push(i + 1);
        val.push(1.0);
        col_ptr.push(row_idx.len());
    }
    let mut obj = vec![0.0; n];
    obj[1] = obj_on_x1;
    let mut row_lower = vec![1.0; k + 1];
    let mut row_upper = vec![1.0; k + 1];
    row_lower[0] = rhs0;
    row_upper[0] = rhs0;
    Lp {
        name: "hub-chain-1995".into(),
        sense: Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![-INF; n],
        col_upper: vec![INF; n],
        row_lower,
        row_upper,
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..=k).map(|i| format!("r{i}")).collect(),
    }
}

fn shipped_presolve_status(lp: &Lp) -> PresolveStatus {
    DefaultPresolve::shipped().presolve(lp).status
}

fn solve_with(lp: &Lp, presolve: PresolveMode) -> einheit_lp::solution::Solution {
    solve(
        lp,
        &Options {
            presolve,
            ..Options::default()
        },
    )
}

/// The dense-row hub coefficient the substitution chain leaves, folded in the given order —
/// `Σ −(W[i]·A[i])` accumulated sequentially, which is what `fold_dep_into_row` computes when
/// member `i+1` is eliminated through its doubleton and the dep `x0` lands in row 0.
fn folded_hub_coefficient(order: impl Iterator<Item = usize>) -> (f64, f64) {
    let mut coef = 0.0f64;
    let mut scale = 0.0f64;
    for i in order {
        let delta = -(W[i] * A[i]);
        scale = scale.max(delta.abs());
        coef += delta;
    }
    (coef, scale)
}

#[test]
fn the_residual_the_data_leaves_sits_between_the_two_floors() {
    for (label, (coef, scale)) in [
        ("forward", folded_hub_coefficient(0..A.len())),
        ("reverse", folded_hub_coefficient((0..A.len()).rev())),
    ] {
        assert!(
            coef.abs() >= 100.0 * SHIPPED_FILL_TOL,
            "{label}: the fold residual {coef:e} is not above the absolute floor — the arm would \
             be vacuous, because the carry's FILL_TOL would already have dropped it"
        );
        assert!(
            coef.abs() <= BOUND_BAND_REL * scale,
            "{label}: the fold residual {coef:e} is not inside the running error bound's band \
             ({:e}) — the fix would not drop it",
            BOUND_BAND_REL * scale
        );
    }
}

#[test]
fn an_exact_cancellation_leaves_an_infeasible_model_not_an_optimal_one() {
    // iprob's right-hand side: `1`, against a dense row whose weights sum to `−1.05e6`.
    let lp = hub_chain(1.0, 0.0, 0.0);

    // The oracle first: the raw model is infeasible, and the simplex says so.
    let oracle = solve_with(&lp, PresolveMode::Off);
    assert_eq!(
        oracle.status,
        Status::Infeasible,
        "the presolve-off oracle must prove the hub chain infeasible"
    );

    // Presolve reaches the same conclusion by reduction alone — the row the chain folds into is
    // left EMPTY (its hub coefficient is round-off, not a coefficient) with `0 ∉ [lo, hi]`.
    assert_eq!(
        shipped_presolve_status(&lp),
        PresolveStatus::Infeasible,
        "presolve kept the cancellation residual as a coefficient and reduced an infeasible model \
         to a solved one (the #1995 false Optimal)"
    );

    // ...and the production path agrees with the oracle: presolve changes speed, never the answer.
    let with_presolve = solve_with(&lp, PresolveMode::On);
    assert_eq!(
        with_presolve.status,
        Status::Infeasible,
        "presolve-on returned {:?} (objective {}) on a model the presolve-off oracle proves \
         infeasible",
        with_presolve.status,
        with_presolve.objective
    );
}

#[test]
fn a_consistent_chain_still_solves_and_postsolves_to_a_feasible_point() {
    // The same cancellation with a CONSISTENT right-hand side: `Σ W·x = Σ W`, satisfied by
    // `x_{i+1} = 1 − A[i]·x0` for every `x0`. Zero cost keeps it bounded.
    let rhs0: f64 = W.iter().sum();
    let lp = hub_chain(rhs0, 0.0, 0.0);

    let oracle = solve_with(&lp, PresolveMode::Off);
    assert_eq!(
        oracle.status,
        Status::Optimal,
        "oracle must solve the consistent chain"
    );

    let with_presolve = solve_with(&lp, PresolveMode::On);
    assert_eq!(
        with_presolve.status,
        Status::Optimal,
        "presolve-on disagreed with the oracle on the consistent chain"
    );
    assert_close(
        with_presolve.objective,
        oracle.objective,
        OPT_TOL,
        "presolve-on objective vs the no-presolve oracle",
    );
    // The postsolved point must satisfy the ORIGINAL rows — the property the false Optimal broke.
    assert_feasible_and_consistent(&lp, &with_presolve);
}

#[test]
fn a_genuine_small_coefficient_is_not_dropped() {
    // Shift the closing weight by `s`: the reduced dense row is now `−s·x0 = rhs0 − Σ W'`, a real
    // coefficient (`s / scale ≈ 2e-4`, seven orders above the bound's band). Choose `rhs0` so the
    // unique solution is `x0 = 5`; minimize `x1 = 1 − A[0]·x0 = 1 − 4.765`.
    let s = 1000.0;
    let sum_w_shifted: f64 = W.iter().sum::<f64>() + s;
    let rhs0 = sum_w_shifted - 5.0 * s;
    let lp = hub_chain(rhs0, s, 1.0);
    let expected = 1.0 - 5.0 * A[0];

    let oracle = solve_with(&lp, PresolveMode::Off);
    assert_eq!(
        oracle.status,
        Status::Optimal,
        "oracle must solve the shifted chain"
    );
    assert_close(
        oracle.objective,
        expected,
        OPT_TOL,
        "oracle vs the hand value",
    );

    assert_ne!(
        shipped_presolve_status(&lp),
        PresolveStatus::Infeasible,
        "presolve dropped a GENUINE hub coefficient as cancellation and proved a feasible model \
         infeasible — the running error bound is too loose"
    );
    let with_presolve = solve_with(&lp, PresolveMode::On);
    assert_eq!(
        with_presolve.status,
        Status::Optimal,
        "presolve-on disagreed with the oracle on the shifted chain"
    );
    assert_close(
        with_presolve.objective,
        expected,
        OPT_TOL,
        "presolve-on objective vs the hand value",
    );
    assert_feasible_and_consistent(&lp, &with_presolve);
}

/// The incident. `iprob` is cheap and deterministic (a sub-second solve either way), so it is
/// pinned beside the mechanism. Absent from the cache it is skipped with a note — or fails, under
/// `EINHEIT_GATE_REQUIRE_INSTANCES`, the arm the certification tier runs with.
#[test]
fn iprob_is_proved_infeasible_with_presolve_on() {
    let path = cache_dirs("meszaros")
        .into_iter()
        .map(|d| d.join("problematic").join("iprob.mps"))
        .find(|p| p.is_file());
    let Some(path) = path else {
        let note = "meszaros/problematic/iprob.mps not found in the test instance cache — run \
                    `cargo run -p einheit-lp --example fetch_test_instances` (or set \
                    EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let text = std::fs::read_to_string(&path).expect("read iprob");
    let lp = parse_mps(&text).expect("iprob must parse");
    assert_eq!(
        (lp.num_rows(), lp.num_cols()),
        (3001, 3001),
        "iprob's shape"
    );

    let oracle = solve_with(&lp, PresolveMode::Off);
    assert_eq!(
        oracle.status,
        Status::Infeasible,
        "the presolve-off oracle proves iprob infeasible (HiGHS and CLP agree)"
    );
    assert_eq!(
        shipped_presolve_status(&lp),
        PresolveStatus::Infeasible,
        "presolve reduced iprob to 0x0 and called it solved (#1995)"
    );
    let with_presolve = solve_with(&lp, PresolveMode::On);
    assert_eq!(
        with_presolve.status,
        Status::Infeasible,
        "presolve-on returned {:?} (objective {}) on iprob",
        with_presolve.status,
        with_presolve.objective
    );
    // The transported case: the rescan drain re-examines the dense row after every substitution,
    // the aggregator substitutes through it at 22 entries, and the residual lands five pivots
    // later in a row of scale 1. The carry answered `Optimal 2906.15` here — a different wrong
    // optimum from the cursor drain's `3562.32`.
    assert_eq!(
        DefaultPresolve::shipped()
            .drain_cursor(false)
            .presolve(&lp)
            .status,
        PresolveStatus::Infeasible,
        "under the rescan drain presolve reduced iprob to a solved model (the transported \
         residual, #1995)"
    );
}
