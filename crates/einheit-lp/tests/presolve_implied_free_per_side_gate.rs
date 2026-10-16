//! **per-side implied-free admission — correctness gate.** The lever
//! ([`FillRules::implied_free_per_side`] / `lp.simplex.presolve.implied_free_per_side`) judges each side of
//! a substitution pivot's box on its own: a side is implied when the deps' activity bounds it at
//! least as tightly as the explicit bound, *or* the explicit bound on that side is infinite and
//! needs nothing. The two-sided carry refused any candidate whose deps' activity was unbounded on
//! either end — including the end whose explicit bound is itself infinite — which is exactly the
//! shape of an **implied-free column singleton with a cost** (Andersen & Andersen 1995): in
//! `aᵀx − n + p = b` with `a ≥ 0`, `x ≥ 0`, `b < 0`, the rest's activity is `[0, ∞)`, so
//! `n ≥ −b > 0` is implied and `n`'s upper side is explicitly infinite. Admitting it substitutes
//! `n` out with its row (the cost transfers to the deps), and the column `p` left with no rows is
//! fixed by the empty-column rule the same flag arms. Admitting more substitutions changes *which
//! reduced model the solver sees* — a same-optimum semantics change, so it earns the two-arm
//! lever gate:
//!
//! * **Same-optimum** — the per-side reduction reaches the identical optimum end-to-end
//!   (`presolve → solve(reduced, presolve OFF) → objective`), on the CI-fast fixture in both
//!   objective senses and (nightly, cache-only) on maros-r7 against its published optimum.
//! * **Non-vacuity** — on a fixture the two-sided carry leaves untouched (the fixture asserts it
//!   does), the per-side form substitutes the singleton, drops its row, fixes the emptied column,
//!   and reports `per_side_pivots > 0`; the carry reports `0`.
//! * **Default pinning** — `default()` stays two-sided; `shipped()` carries the per-side form and
//!   `shipped().implied_free_per_side(false)` (`lp.simplex.presolve.implied_free_two_sided`) is the
//!   pre-flip carry; the fixture distinguishes the two, so an ABBA's A arm cannot silently become
//!   the lever.

use einheit_lp::presolve::{DefaultPresolve, ImpliedLayer, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::Status;
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense};

mod common;
use common::find_in_cache;

const INF: f64 = f64::INFINITY;
const OPT_TOL: f64 = 1e-6;

/// Dense rows `lo ≤ coeffs·x ≤ hi` + per-column boxes → CSC `Lp` (the same local helper shape as
/// `presolve_doubleton_uncapped_gate.rs`).
/// The row-local per-side predicate in isolation: the pre-flip carry (layer off, pin off) —
/// the layer admits a singleton on its own per-side reading and the pin turns rows into
/// equations, either of which would mask what this gate measures.
fn carry_base() -> DefaultPresolve {
    DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .dual_pin(false)
}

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
        name: "implied-free-per-side-gate".into(),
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

/// The one-sided fixture — an L1-fit row with a negative right-hand side beside a long row that
/// no arm can substitute:
///
/// ```text
/// r0: x − n + p = −5        (all columns ≥ 0, unbounded above)
/// r1: x         + y + z = 3
/// min n + p + y + z
/// ```
///
/// In `r0` the rest's activity is `[0, ∞)`, so `n ≥ 5` is implied and `n`'s explicit upper bound
/// is `∞`: the per-side test admits `n` (implied lower `5 ≥ 0`, implied upper `∞ ≤ ∞`) where the
/// two-sided test refuses it (`act_max = ∞`). Every other candidate in either row has a
/// `+1` coefficient and a finite lower bound facing an unbounded activity, so nothing else is
/// admissible in either arm, and `r1` survives both. `x` lives in both rows and every singleton
/// carries a cost, so the zero-cost slack absorption has nothing to take and `r0` stays an
/// equality for the substitution pass. Optimum `8`: `n = 5 + x + p`, so the objective is
/// `5 + x + 2p + (y + z) = 8 + 2p`, minimised at `p = 0` (any `x ∈ [0, 3]`).
fn one_sided_lp(sense: Sense) -> Lp {
    let sign = match sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    build(
        sense,
        &[0.0, sign, sign, sign, sign],
        &[
            (0.0, INF), // x
            (0.0, INF), // n  (coefficient −1 in r0)
            (0.0, INF), // p  (coefficient +1 in r0)
            (0.0, INF), // y
            (0.0, INF), // z
        ],
        &[
            (vec![1.0, -1.0, 1.0, 0.0, 0.0], -5.0, -5.0), // r0
            (vec![1.0, 0.0, 0.0, 1.0, 1.0], 3.0, 3.0),    // r1
        ],
    )
}

/// The reduced model's `(rows, cols, nnz)` shape and the lever's firing count.
fn shape(p: &DefaultPresolve, lp: &Lp) -> ((usize, usize, usize), u32) {
    let res = p.presolve(lp);
    (
        (res.model.num_rows(), res.model.num_cols(), res.model.nnz()),
        res.per_side_pivots,
    )
}

/// Solve to the optimum through a presolver, the solver's own presolve OFF, objective in original
/// space (the reduced objective carries the fold offset).
fn optimum_via(p: &DefaultPresolve, lp: &Lp) -> f64 {
    let res = p.presolve(lp);
    assert_eq!(
        res.status,
        PresolveStatus::Reduced,
        "fixture must reduce, not conclude"
    );
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(&res.model, &opts);
    assert_eq!(
        sol.status,
        Status::Optimal,
        "reduced model must solve to Optimal"
    );
    sol.objective
}

/// **Non-vacuity + same-optimum on the one-sided fixture, both senses.** The two-sided carry
/// leaves both rows in place (proving the fixture genuinely needs the per-side reading); the
/// per-side form substitutes `n`, drops `r0`, fixes the emptied `p` (at its lower bound under a
/// positive cost in either sense), and counts the admission; both arms land the optimum.
#[test]
fn per_side_admits_the_implied_free_singleton_and_stays_same_optimum() {
    for (sense, optimum) in [(Sense::Minimize, 8.0), (Sense::Maximize, -8.0)] {
        let lp = one_sided_lp(sense);
        let carry = carry_base().implied_free_per_side(false);
        let lever = carry_base();

        let ((carry_rows, carry_cols, _), carry_fired) = shape(&carry, &lp);
        let ((lever_rows, lever_cols, _), lever_fired) = shape(&lever, &lp);
        assert_eq!(
            (carry_rows, carry_cols, carry_fired),
            (2, 5, 0),
            "{sense:?}: the two-sided carry must leave the fixture untouched (non-vacuity)"
        );
        assert_eq!(
            (lever_rows, lever_cols),
            (1, 3),
            "{sense:?}: per side must substitute n out of r0 and fix the emptied p"
        );
        assert_eq!(
            lever_fired, 1,
            "{sense:?}: exactly one pivot is admitted by the per-side reading alone"
        );

        let carry_opt = optimum_via(&carry, &lp);
        let lever_opt = optimum_via(&lever, &lp);
        assert!(
            (carry_opt - optimum).abs() < OPT_TOL,
            "{sense:?}: carry optimum {carry_opt} != {optimum}"
        );
        assert!(
            (lever_opt - optimum).abs() < OPT_TOL,
            "{sense:?}: per-side optimum {lever_opt} != {optimum}"
        );
    }
}

/// **The emptied column is fixed at the bound its cost favours, and an infinite favoured bound
/// leaves it alone.** With `p`'s box `[−2, ∞)` the transferred cost (`+2`) still favours the
/// lower bound, so `p = −2` and the optimum is `8 + 2·(−2) = 4` (`n = 5 + x + p = 3 + x ≥ 0`
/// stays implied: the rest's activity is `[−2, ∞)`). With `n` carrying cost `−1` and `p` cost
/// `0.5`, `p`'s transferred cost is `−0.5` and its favoured bound is `+∞` — the model is unbounded
/// along `n = 5 + x + p`, so presolve leaves the emptied column in the model and the simplex
/// gives the verdict.
#[test]
fn the_empty_column_rule_respects_the_favoured_bound() {
    let mut lp = one_sided_lp(Sense::Minimize);
    lp.col_lower[2] = -2.0;
    let lever = carry_base();
    let ((rows, cols, _), fired) = shape(&lever, &lp);
    assert_eq!((rows, cols, fired), (1, 3, 1));
    let opt = optimum_via(&lever, &lp);
    assert!((opt - 4.0).abs() < OPT_TOL, "optimum {opt} != 4");

    let mut unbounded = one_sided_lp(Sense::Minimize);
    unbounded.obj[1] = -1.0; // n
    unbounded.obj[2] = 0.5; // p — a cost, so the zero-cost slack absorption leaves it alone
    let res = lever.presolve(&unbounded);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(
        (
            res.model.num_rows(),
            res.model.num_cols(),
            res.per_side_pivots
        ),
        (1, 4, 1),
        "n is substituted; the emptied p, favouring +inf, must stay in the model"
    );
    let sol = solve(
        &res.model,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    assert_eq!(
        sol.status,
        Status::Unbounded,
        "the simplex, not presolve, gives the unbounded verdict"
    );
}

/// **Default pinning.** `default()` stays the two-sided carry (explicit `false` is byte-identical
/// to it); `shipped()` carries the per-side form — explicit `true` is byte-identical to
/// `shipped()`, and `shipped().implied_free_per_side(false)` (the CLI's
/// `lp.simplex.presolve.implied_free_two_sided`) is the pre-flip carry, which the fixture distinguishes.
#[test]
fn flag_off_is_the_carry() {
    let lp = one_sided_lp(Sense::Minimize);
    assert_eq!(
        shape(&DefaultPresolve::default(), &lp),
        shape(
            &DefaultPresolve::default().implied_free_per_side(false),
            &lp
        ),
        "explicit false must be byte-identical to the default"
    );
    assert_eq!(
        shape(&carry_base(), &lp),
        shape(&carry_base().implied_free_per_side(true), &lp),
        "shipped() with explicit true must be byte-identical to shipped()"
    );
    let (shipped_shape, shipped_fired) = shape(&carry_base(), &lp);
    let (carry_shape, carry_fired) = shape(&carry_base().implied_free_per_side(false), &lp);
    assert_ne!(
        shipped_shape, carry_shape,
        "the flip's non-vacuity pin: the pre-flip carry must differ from shipped() here"
    );
    assert_eq!((shipped_fired, carry_fired), (1, 0));
}

fn maros_r7() -> Lp {
    let path = find_in_cache("instances", "maros-r7.mps").unwrap_or_else(|| {
        panic!(
            "maros-r7.mps is not in the test instance cache — run \
             `cargo run -p einheit-lp --example fetch_test_instances` (or point \
             EINHEIT_TEST_CACHE at a populated cache); a missing instance fails this arm, it \
             never skips it"
        )
    });
    let text = std::fs::read_to_string(&path).expect("maros-r7 reads");
    parse_mps(&text).expect("maros-r7 parses")
}

/// **The incident cell (nightly, cache-only).** maros-r7's 3136 equality rows each carry a
/// `(−1, +1)` pair of cost-1 column singletons over all-positive dense columns; the 984 rows with
/// a negative right-hand side make their `−1` singleton implied free. Per side: the 984 rows go,
/// their 984 substituted singletons and 984 emptied partners with them — `2152 × 7440`, the
/// field's own reduction before its dominated-column pass — at the published optimum
/// `1497185.1665`. The two-sided carry reduces nothing on this model.
#[test]
#[ignore = "cache-only instance (Netlib maros-r7); nightly --run-ignored all"]
fn maros_r7_per_side_reaches_the_fields_reduction_at_the_published_optimum() {
    let lp = maros_r7();
    // The dominated-column rule — ADR 0071 (the dominated-column rule is the shipped presolve default) — rides on top of this one: it takes 835 more columns
    // once the substitutions have transferred their costs, so both arms switch it off here and
    // the arm measures the per-side reach alone.
    let carry = carry_base()
        .implied_free_per_side(false)
        .dominated_cols(false);
    let lever = carry_base().dominated_cols(false);
    let ((carry_rows, carry_cols, _), carry_fired) = shape(&carry, &lp);
    assert_eq!(
        (carry_rows, carry_cols, carry_fired),
        (3136, 9408, 0),
        "the two-sided carry reduces nothing on maros-r7"
    );
    let ((rows, cols, _), fired) = shape(&lever, &lp);
    assert_eq!(
        (rows, cols),
        (2152, 7440),
        "per side must take the 984 rows"
    );
    assert_eq!(
        fired, 984,
        "every admitted pivot is a per-side admission here"
    );

    const PUBLISHED: f64 = 1_497_185.166_5;
    for p in [&carry, &lever] {
        let opt = optimum_via(p, &lp);
        assert!(
            ((opt - PUBLISHED) / PUBLISHED).abs() < 1e-8,
            "optimum {opt} is not the published {PUBLISHED}"
        );
    }
}
