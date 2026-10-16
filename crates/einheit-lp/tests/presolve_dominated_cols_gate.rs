//! **dominated columns — correctness gate.** The lever (`DefaultPresolve::dominated_cols` /
//! `lp.simplex.presolve.dominated_cols = "on" | "off"`) fixes a column whose reduced cost cannot change sign over
//! the implied row-dual box at the bound that sign favours (Achterberg, Bixby, Gu, Rothberg &
//! Weninger 2020 §4.4; Andersen & Andersen 1995). The box is read off one-sided columns' dual
//! constraints, so the rule has two ways to be wrong that the fixture arms pin:
//!
//! * **Same-optimum + non-vacuity** — a strongly dominated column (cost 3 where a cost-2 singleton
//!   does the same job) is fixed at its lower bound and the optimum is unchanged, in both
//!   objective senses; the carry leaves it in place, so the fixture proves the rule fired.
//! * **A witness never dominates itself** — the L1-fit pair `−n + p` in an equality row pins
//!   `y ∈ [−3, 1]` *through* `n` and `p`; read against its own bound `p`'s reduced cost `1 − y`
//!   would look non-negative and `p` would be fixed at 0 on a model whose optimum needs `p = 3`.
//!   The rule must leave that model untouched.
//! * **Default pinning** — `default()` stays off; `shipped()` carries the rule and
//!   `shipped().dominated_cols(false)` (`lp.simplex.presolve.dominated_cols = "off"`) is the pre-flip carry.
//! * **The incident cell (nightly, cache-only)** — maros-r7 reaches the field's `2152 × 6605`
//!   (835 dominated columns after the per-side substitutions) at the published optimum.

use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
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
        name: "dominated-cols-gate".into(),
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

/// The strongly dominated fixture:
///
/// ```text
/// r0: x + y + s ≥ 1     (all columns ≥ 0, unbounded above)
/// r1: y + z     ≥ 1
/// min 3x + 4y + 2s + 3z
/// ```
///
/// `r0` is a `≥` row, so `y_0 ≥ 0`; the singleton `s` (coefficient 1, cost 2, no upper bound)
/// pins `y_0 ≤ 2` and `z` pins `y_1 ≤ 3`; `y`'s own constraint `y_0 + y_1 ≤ 4` pins `y_1 ≤ 4`
/// (looser than `z`'s) and `y_0 ≤ 4` (looser than `s`'s). `x`'s reduced cost `3 − y_0 ≥ 1` on
/// the whole box: strongly dominated, fixed at 0 (it can only ever do what `s` does at a higher
/// price). `y` reads `4 − y_0 − y_1 ≥ −1`; `z` reads `3 − y_1` against `y_1 ≤ 4`; `s` reads its
/// own cost against the row-type box only (it witnessed the bound it would need) — none of them
/// is dominated. Optimum `4` (`y = 1`, everything else 0) either way; the costs are what keep
/// exactly one column dominated: `z` at cost 5 would be — correctly — dominated by `y` too, and
/// the cascade (a singleton row, a redundant row, two emptied columns) would fold the whole model.
fn dominated_lp(sense: Sense) -> Lp {
    let sign = match sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    build(
        sense,
        &[3.0 * sign, 4.0 * sign, 2.0 * sign, 3.0 * sign],
        &[(0.0, INF), (0.0, INF), (0.0, INF), (0.0, INF)],
        &[
            (vec![1.0, 1.0, 1.0, 0.0], 1.0, INF), // r0
            (vec![0.0, 1.0, 0.0, 1.0], 1.0, INF), // r1
        ],
    )
}

/// The self-witness fixture:
///
/// ```text
/// r0: x − n + p = 5      x ∈ [0, 2], n ≥ 0, p ≥ 0
/// min 0.1x + 3n + p
/// ```
///
/// `p` pins `y ≤ 1`, `n` pins `y ≥ −3`; `x` is boxed and pins nothing (its small cost keeps it
/// out of the zero-cost slack absorption). Read against the bound it witnessed itself, `p`'s
/// reduced cost `1 − y` would be non-negative on all of `y ≤ 1` and `p` would be fixed at 0 — but
/// `p = 5 − x + n ≥ 3`, so the optimum `3.2` (`x = 2`, `n = 0`, `p = 3`) needs it. Against the
/// row-type box (an equality's dual is free) nothing is dominated and the model must survive
/// the rule untouched. The arm runs on the strict presolver (doubleton-only substitution), so
/// the per-side implied-free rule — which would rightly substitute `p` out of a 3-term row on
/// `shipped()` — cannot reach it first and only this rule can remove anything.
fn self_witness_lp() -> Lp {
    build(
        Sense::Minimize,
        &[0.1, 3.0, 1.0],
        &[(0.0, 2.0), (0.0, INF), (0.0, INF)],
        &[(vec![1.0, -1.0, 1.0], 5.0, 5.0)],
    )
}

/// The reduced model's `(rows, cols)` shape and the lever's firing count.
fn shape(p: &DefaultPresolve, lp: &Lp) -> ((usize, usize), u32) {
    let res = p.presolve(lp);
    (
        (res.model.num_rows(), res.model.num_cols()),
        res.dominated_columns,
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

/// **Non-vacuity + same-optimum, both senses.** The carry keeps `x`; the rule fixes it (one
/// column, one firing); both arms land the optimum.
#[test]
fn a_dominated_column_is_fixed_and_the_optimum_stays() {
    for (sense, optimum) in [(Sense::Minimize, 4.0), (Sense::Maximize, -4.0)] {
        let lp = dominated_lp(sense);
        let carry = DefaultPresolve::shipped().dominated_cols(false);
        let lever = DefaultPresolve::shipped();
        let ((carry_rows, carry_cols), carry_fired) = shape(&carry, &lp);
        let ((lever_rows, lever_cols), lever_fired) = shape(&lever, &lp);
        assert_eq!(
            (carry_rows, carry_cols, carry_fired),
            (2, 4, 0),
            "{sense:?}: the carry must leave the fixture untouched (non-vacuity)"
        );
        assert_eq!(
            (lever_rows, lever_cols, lever_fired),
            (2, 3, 1),
            "{sense:?}: the rule must fix exactly the dominated x"
        );
        let carry_opt = optimum_via(&carry, &lp);
        let lever_opt = optimum_via(&lever, &lp);
        assert!(
            (carry_opt - optimum).abs() < OPT_TOL,
            "{sense:?}: carry optimum {carry_opt} != {optimum}"
        );
        assert!(
            (lever_opt - optimum).abs() < OPT_TOL,
            "{sense:?}: lever optimum {lever_opt} != {optimum}"
        );
    }
}

/// **A witness never dominates itself.** The rule must leave the self-witness model untouched
/// and its optimum at 3.
#[test]
fn a_witness_never_reads_its_own_bound() {
    let lp = self_witness_lp();
    let lever = DefaultPresolve::default().dominated_cols(true);
    let ((rows, cols), fired) = shape(&lever, &lp);
    assert_eq!(
        (rows, cols, fired),
        (1, 3, 0),
        "nothing in the self-witness model is dominated"
    );
    let opt = optimum_via(&lever, &lp);
    assert!((opt - 3.2).abs() < OPT_TOL, "optimum {opt} != 3.2");
}

/// **Default pinning.** `default()` stays off (explicit `false` is byte-identical to it);
/// `shipped()` carries the rule — explicit `true` is byte-identical to `shipped()`, and
/// `shipped().dominated_cols(false)` (`lp.simplex.presolve.dominated_cols = "off"`) is the pre-flip carry,
/// which the fixture distinguishes.
#[test]
fn flag_off_is_the_carry() {
    let lp = dominated_lp(Sense::Minimize);
    assert_eq!(
        shape(&DefaultPresolve::default(), &lp),
        shape(&DefaultPresolve::default().dominated_cols(false), &lp),
        "explicit false must be byte-identical to the default"
    );
    assert_eq!(
        shape(&DefaultPresolve::shipped(), &lp),
        shape(&DefaultPresolve::shipped().dominated_cols(true), &lp),
        "shipped() with explicit true must be byte-identical to shipped()"
    );
    let (shipped_shape, shipped_fired) = shape(&DefaultPresolve::shipped(), &lp);
    let (carry_shape, carry_fired) = shape(&DefaultPresolve::shipped().dominated_cols(false), &lp);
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

/// **The incident cell (nightly, cache-only).** After the per-side substitutions every remaining
/// row of maros-r7 still pins its dual to `[−1, 1]` through its two cost-1 singletons, and 835
/// of the dense zero-cost columns — whose transferred cost now covers their remaining
/// coefficients — are weakly dominated: the field's own `2152 × 6605`, at the published optimum.
#[test]
#[ignore = "cache-only instance (Netlib maros-r7); nightly --run-ignored all"]
fn maros_r7_reaches_the_fields_column_count_at_the_published_optimum() {
    let lp = maros_r7();
    let carry = DefaultPresolve::shipped().dominated_cols(false);
    let lever = DefaultPresolve::shipped();
    let ((carry_rows, carry_cols), carry_fired) = shape(&carry, &lp);
    assert_eq!((carry_rows, carry_cols, carry_fired), (2152, 7440, 0));
    let ((rows, cols), fired) = shape(&lever, &lp);
    assert_eq!((rows, cols), (2152, 6605), "the field's column count");
    assert_eq!(fired, 835, "every one of the field's dominated columns");

    const PUBLISHED: f64 = 1_497_185.166_5;
    for p in [&carry, &lever] {
        let opt = optimum_via(p, &lp);
        assert!(
            ((opt - PUBLISHED) / PUBLISHED).abs() < 1e-8,
            "optimum {opt} is not the published {PUBLISHED}"
        );
    }
}
