//! **The presolve's MIP mode — correctness gate.** `DefaultPresolve::mip_mode(int_tol, feas_tol)` makes the
//! reduction preserve a model's integer solutions, not only its LP optimum (Achterberg, Bixby, Gu,
//! Rothberg & Weninger, "Presolve reductions in mixed integer programming", INFORMS J. Computing
//! 32 (2020)). Each arm below is a small model on which the LP presolve, applied as it stands to
//! an integer column, changes the integer answer or the reduction it makes; the MIP mode must not.
//! Each arm also runs the LP presolve on the same model, so the fixture shows the rule would fire
//! and the mode is what stops it.
//!
//! * **Rounding (§4.2).** A bound derived for an integer column is rounded inward, and an integer
//!   column whose box holds no integer proves the model infeasible. A derived bound is widened
//!   first by what its arithmetic and the row's feasibility tolerance allow, so a big-M row's
//!   round-off cannot cut a feasible integer point.
//! * **Substitution (§4.5).** An integer column is the pivot of an equality substitution only when
//!   every other member is integer and every ratio to its coefficient is integral.
//! * **Slack absorption.** An integer zero-cost singleton column is never absorbed into its row.
//!   A search's point may miss the absorbed row by the feasibility tolerance or more: postsolve
//!   seats the column on its nearer bound and holds the point to no tolerance of its own, and
//!   verifying the result on the original model decides. An LP's point is still held to its box.
//! * **Implied-free singletons.** An integer column is never substituted out of an inequality.
//! * **Duplicate columns (§6.3).** A pair with an integer member merges only when every value of
//!   the merged column splits back into integral parts: two integer columns at an integral ratio
//!   with no holes in their image, into an integer column; an integer and a continuous column
//!   whose continuous range covers the integer's gaps, into a continuous column. Postsolve splits
//!   the merged value integrally.
//! * **The LP-duality rules (§7.5).** The dual pin and the dominated-column rule derive the
//!   row-dual box from the continuous columns' dual constraints only. The box then bounds the duals
//!   of the LP left when the integers are fixed at an optimum, and both rules keep an optimum.
//! * **Simple probing (§7.2).** An equation that one integer member with a unit box splits exactly
//!   in half, with its right-hand side at the midpoint, puts every other member on a bound; each is
//!   substituted onto that member. Off the half, off the midpoint, or with a continuous member as
//!   the split, nothing is probed.
//! * **Dominated integer twins (§6.4).** Of two identical integer columns, the costlier one is
//!   fixed at its lower bound when a row forbids both moving up (or the cheaper one has no upper
//!   bound). Equal costs, no such row, or a continuous pair: nothing is fixed.
//! * **Dominated columns (§6.4, the pairwise form).** A column that another column dominates (costs
//!   no less, helps no row more) is fixed at its bound when the other's bound in the moving
//!   direction is infinite or implied by a row. A bound no row implies, a column heavier in a row,
//!   or an integer column over a continuous one: nothing is fixed.
//! * **Pure LPs.** A model with no integer column presolves byte-identically with the mode on.

#![cfg(feature = "mip")]

use einheit::lp::presolve::{
    DefaultPresolve, ImpliedLayer, PresolveResult, PresolveStatus, Presolver, round_integer_bounds,
};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::mip::incumbent::verify;
use einheit::model::mps::parse_mps;
use einheit::model::{Model, Sense, VarType};

use crate::common;
use common::fixture;

const INF: f64 = f64::INFINITY;
const INT_TOL: f64 = 1e-6;
const FEAS_TOL: f64 = 1e-6;

/// Dense rows `lo ≤ coeffs·x ≤ hi`, per-column boxes and types → CSC `Model`.
fn build(
    sense: Sense,
    obj: &[f64],
    cols: &[(f64, f64, VarType)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Model {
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
    Model {
        name: "presolve-mip-mode-gate".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: cols.iter().map(|c| c.0).collect(),
        col_upper: cols.iter().map(|c| c.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: cols.iter().map(|c| c.2).collect(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

fn mip() -> DefaultPresolve {
    DefaultPresolve::shipped().mip_mode(INT_TOL, FEAS_TOL)
}

/// The original-space point: the reduced model's LP optimum (none needed once presolve has
/// removed every column) replayed through the reduction log.
fn solve_through(lp: &Model, res: &PresolveResult) -> Vec<f64> {
    assert!(
        matches!(res.status, PresolveStatus::Reduced),
        "{:?}",
        res.status
    );
    let reduced_x = if res.model.num_cols() == 0 {
        Vec::new()
    } else {
        let opts = Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let sol = solve(&res.model, &opts);
        assert_eq!(sol.status, Status::Optimal);
        sol.x
    };
    let x = res.reductions.postsolve(&reduced_x);
    assert_eq!(x.len(), lp.num_cols());
    x
}

#[test]
fn integer_bounds_are_rounded_inward() {
    assert_eq!(round_integer_bounds(0.2, 3.9, INT_TOL), (1.0, 3.0));
    assert_eq!(
        round_integer_bounds(2.999_999_9, 3.000_000_1, INT_TOL),
        (3.0, 3.0)
    );
    assert_eq!(round_integer_bounds(-INF, 2.5, INT_TOL), (-INF, 2.0));
    let (lo, hi) = round_integer_bounds(0.2, 0.8, INT_TOL);
    assert!(hi < lo, "a box with no integer rounds empty");

    // max x s.t. 2x ≤ 7, x ∈ [0, 10]: the singleton row gives x ≤ 3.5, which an integer x reads
    // as x ≤ 3.
    let lp = build(
        Sense::Maximize,
        &[1.0],
        &[(0.0, 10.0, VarType::Integer)],
        &[(vec![2.0], -INF, 7.0)],
    );
    let x = solve_through(&lp, &mip().presolve(&lp));
    assert_eq!(x, vec![3.0]);
    // The LP presolve keeps the fractional bound, and the column goes to it.
    let x = solve_through(&lp, &DefaultPresolve::shipped().presolve(&lp));
    assert_eq!(x, vec![3.5]);
}

#[test]
fn a_derived_integer_bound_is_widened_before_it_is_rounded() {
    // max x s.t. 0.1x + 1e10·y ≤ 1e10 + 0.3, x ∈ [0, 100] and y ∈ [1, 5] integer. At y = 1 the
    // row allows x = 3 exactly, and 3 is the optimum. But 1e10 + 0.3 is stored as
    // 10000000000.29999923…, so the derived bound computes as x ≤ 2.9999923: seven parts in a
    // million below 3, beyond `int_tol`. Rounded as computed it would read x ≤ 2 and cut the
    // optimum. Widened by the row's allowance first, x = 3 stays.
    let lp = build(
        Sense::Maximize,
        &[1.0, 0.0],
        &[(0.0, 100.0, VarType::Integer), (1.0, 5.0, VarType::Integer)],
        &[(vec![0.1, 1e10], -INF, 1e10 + 0.3)],
    );
    let x = solve_through(&lp, &mip().presolve(&lp));
    assert!(x[0] > 2.5, "the row's integer point x = 3 was cut: {x:?}");
}

#[test]
fn an_integer_column_with_no_integer_in_its_box_is_infeasible() {
    // 2x = 3 fixes x at 1.5, which an integer x cannot take.
    let lp = build(
        Sense::Minimize,
        &[1.0],
        &[(0.0, 10.0, VarType::Integer)],
        &[(vec![2.0], 3.0, 3.0)],
    );
    assert_eq!(mip().presolve(&lp).status, PresolveStatus::Infeasible);
    assert_ne!(
        DefaultPresolve::shipped().presolve(&lp).status,
        PresolveStatus::Infeasible
    );
    // An input box that holds no integer is caught before any rule runs.
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[
            (0.2, 0.8, VarType::Integer),
            (0.0, 1.0, VarType::Continuous),
        ],
        &[(vec![1.0, 1.0], 0.0, 2.0)],
    );
    assert_eq!(mip().presolve(&lp).status, PresolveStatus::Infeasible);
}

#[test]
fn an_integer_pivot_over_a_continuous_member_is_refused() {
    // x + y − w = 3 with x ∈ [−10, 100] integer and y, w ∈ [0, 11] continuous. The row implies
    // x ∈ [−8, 14], inside x's box, and integral, so rounding keeps x implied free: x is the
    // one implied-free pivot, and its coefficient is the row's least with integral ratios.
    // Substituting it out replaces an integer column by 3 − y + w, which a point of the reduced
    // model need not make integral (y = 0.5, w = 0 gives x = 2.5). No other column is implied
    // free, so with x kept the MIP mode substitutes nothing. x carries a small cost so it is not
    // a zero-cost slack, and the LP arm runs without the dominated-column rule, so the
    // substitution is the only rule that can remove x there.
    let lp = build(
        Sense::Maximize,
        &[0.01, 1.0, -0.5],
        &[
            (-10.0, 100.0, VarType::Integer),
            (0.0, 11.0, VarType::Continuous),
            (0.0, 11.0, VarType::Continuous),
        ],
        &[(vec![1.0, 1.0, -1.0], 3.0, 3.0)],
    );
    let res = mip().presolve(&lp);
    // y, a continuous singleton of the equation, may leave through it; nothing else may.
    assert_eq!(
        res.reductions.substituted_columns(),
        res.equation_singletons as usize
    );
    assert!(
        (0..res.model.num_cols()).any(|j| res.model.is_integer(j)),
        "x stays in the model"
    );
    let res = DefaultPresolve::shipped()
        .dominated_cols(false)
        .presolve(&lp);
    assert_eq!(
        res.reductions.substituted_columns(),
        1,
        "the LP presolve substitutes x out"
    );
    assert!(!(0..res.model.num_cols()).any(|j| res.model.is_integer(j)));
}

#[test]
fn an_integer_pivot_with_integral_ratios_is_substituted() {
    // max 2x + 3y + z s.t. x + y = 1 and x + z ≤ 1.5, x, y binary, z ∈ [0, 1]. x = 1 − y is an
    // integral combination of an integer, so the MIP mode substitutes it out: the optimum
    // y = 1, x = 0, z = 1 postsolves integral.
    let lp = build(
        Sense::Maximize,
        &[2.0, 3.0, 1.0],
        &[
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Continuous),
        ],
        &[
            (vec![1.0, 1.0, 0.0], 1.0, 1.0),
            (vec![1.0, 0.0, 1.0], -INF, 1.5),
        ],
    );
    let res = mip().presolve(&lp);
    assert_eq!(res.reductions.substituted_columns(), 1);
    let x = solve_through(&lp, &res);
    assert_eq!(x, vec![0.0, 1.0, 1.0]);
}

#[test]
fn an_integer_pivot_with_a_fractional_ratio_is_refused() {
    // 2x + 3y = 6 over integers: neither 3/2 nor 2/3 is integral, so neither column may replace
    // the other (x = 3 − 1.5y takes fractional values at odd y). The LP presolve substitutes one.
    let lp = build(
        Sense::Maximize,
        &[1.0, 1.0],
        &[(0.0, 10.0, VarType::Integer), (0.0, 10.0, VarType::Integer)],
        &[(vec![2.0, 3.0], 6.0, 6.0)],
    );
    assert_eq!(mip().presolve(&lp).reductions.substituted_columns(), 0);
    assert_eq!(
        DefaultPresolve::shipped()
            .presolve(&lp)
            .reductions
            .substituted_columns(),
        1,
        "the LP presolve substitutes a pivot"
    );
}

#[test]
fn an_integer_pivot_with_a_fractional_right_hand_side_is_refused() {
    // x + y = 0.5 over free integers: the ratio is integral, but x = 0.5 − y is fractional at
    // every integer y, so the row has no integer point, and substituting it away would leave a
    // reduced model whose integer points map to none of the original's. The columns are free, so
    // no bound propagation fires, and a free integer singleton is never substituted: the
    // doubleton substitution is the only rule that can remove either column.
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(-INF, INF, VarType::Integer), (-INF, INF, VarType::Integer)],
        &[(vec![1.0, 1.0], 0.5, 0.5)],
    );
    assert_eq!(mip().presolve(&lp).reductions.substituted_columns(), 0);
}

#[test]
fn an_integer_pivot_beyond_the_ratios_resolution_is_refused() {
    // x + y = 1e10 + 0.5 over free integers: the right-hand side is stored exactly, and its
    // fractional part is 0.5, but a tolerance relative to 1e10 would call it integral. The row has
    // no integer point, so substituting x = 1e10 + 0.5 − y would leave x half-integral.
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(-INF, INF, VarType::Integer), (-INF, INF, VarType::Integer)],
        &[(vec![1.0, 1.0], 1e10 + 0.5, 1e10 + 0.5)],
    );
    assert_eq!(mip().presolve(&lp).reductions.substituted_columns(), 0);
}

#[test]
fn an_integer_pivot_over_a_right_hand_side_folding_has_blurred_is_refused() {
    // x + y + 1e16·w = 1e16 + 3.5 with w fixed at 1: the right-hand side is stored as 1e16 + 4
    // (the spacing of f64 there is 2), so folding w out leaves x + y = 4, integral to the last
    // bit, while the model as written says 3.5. The folded side's error bound is about 3, which
    // cannot tell 4 from 3.5, so the integer pivot is refused.
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0, 0.0],
        &[
            (-INF, INF, VarType::Integer),
            (-INF, INF, VarType::Integer),
            (1.0, 1.0, VarType::Continuous),
        ],
        &[(vec![1.0, 1.0, 1e16], 1e16 + 3.5, 1e16 + 3.5)],
    );
    assert_eq!(mip().presolve(&lp).reductions.substituted_columns(), 0);
}

#[test]
fn only_a_pivot_of_the_least_magnitude_is_substituted() {
    // max x + y + z s.t. x − 2y = 0 and x + z ≤ 5, x ∈ [0, 10] and y ∈ [0, 5] integer, z ∈ [0, 10].
    // x = 2y keeps x integral; y = x/2 does not (x = 1). y is the least-fill pivot (it sits in no
    // other row), so the LP presolve substitutes y; the MIP mode must substitute x instead.
    let lp = build(
        Sense::Maximize,
        &[1.0, 1.0, 1.0],
        &[
            (0.0, 10.0, VarType::Integer),
            (0.0, 5.0, VarType::Integer),
            (0.0, 10.0, VarType::Continuous),
        ],
        &[
            (vec![1.0, -2.0, 0.0], 0.0, 0.0),
            (vec![1.0, 0.0, 1.0], -INF, 5.0),
        ],
    );
    let kept = |res: &PresolveResult| res.model.col_names.clone();
    // Without the dual pin, which would make x + z ≤ 5 an equation and substitute z out as well.
    let res = mip().dual_pin(false).presolve(&lp);
    assert_eq!(res.reductions.substituted_columns(), 1);
    assert!(
        kept(&res).contains(&"x1".to_string()) && !kept(&res).contains(&"x0".to_string()),
        "the MIP mode keeps y and substitutes x = 2y: {:?}",
        kept(&res)
    );
    let x = solve_through(&lp, &res);
    assert_eq!(x[0], 2.0 * x[1], "x = 2y postsolves integral: {x:?}");
    let res = DefaultPresolve::shipped()
        .dominated_cols(false)
        .presolve(&lp);
    assert!(
        !kept(&res).contains(&"x1".to_string()),
        "the LP presolve substitutes y out: {:?}",
        kept(&res)
    );
}

#[test]
fn an_integer_column_is_never_an_implied_free_singleton() {
    // 2 ≤ x + y + s ≤ 10 and x + y + t ≤ 20, x, y ∈ [0, 4], s ∈ [−6, 10] integer, t ∈ [0, 20];
    // min x + y + s. s is a costed singleton column whose box the row implies ([−6, 10],
    // integral, so rounding keeps it implied), so the free-singleton rule binds the row at its
    // lower side and substitutes s = 2 − x − y out: an integer column replaced by a combination
    // of continuous ones. The rule runs as its own gate runs it: implied layer, dual pin and
    // dominated-column rule off, so it is the only rule that can remove s.
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0, 0.0],
        &[
            (0.0, 4.0, VarType::Continuous),
            (0.0, 4.0, VarType::Continuous),
            (-6.0, 10.0, VarType::Integer),
            (0.0, 20.0, VarType::Continuous),
        ],
        &[
            (vec![1.0, 1.0, 1.0, 0.0], 2.0, 10.0),
            (vec![1.0, 1.0, 0.0, 1.0], -INF, 20.0),
        ],
    );
    let isolated = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .dual_pin(false)
        .dominated_cols(false)
        .free_singleton(true);
    assert_eq!(
        isolated
            .mip_mode(INT_TOL, FEAS_TOL)
            .presolve(&lp)
            .free_singletons,
        0
    );
    assert_eq!(
        isolated.presolve(&lp).free_singletons,
        1,
        "the LP presolve substitutes s out"
    );
}

#[test]
fn an_integer_slack_is_never_absorbed() {
    // max x + y s.t. x + y + s = 1.5 and x + y ≤ 1.2, x, y ∈ [0, 1], s ∈ [0, 1] integer with no
    // cost. With s integer, x + y is 1.5 or 0.5, so the optimum is 0.5. Absorbing s widens the
    // first row to x + y ∈ [0.5, 1.5], an interval s cannot produce inside, which admits
    // x + y = 1.2 with s = 0.3. Propagation leaves s its whole box, so only the absorption rule
    // can reach it.
    let lp = build(
        Sense::Maximize,
        &[1.0, 1.0, 0.0],
        &[
            (0.0, 1.0, VarType::Continuous),
            (0.0, 1.0, VarType::Continuous),
            (0.0, 1.0, VarType::Integer),
        ],
        &[
            (vec![1.0, 1.0, 1.0], 1.5, 1.5),
            (vec![1.0, 1.0, 0.0], -INF, 1.2),
        ],
    );
    let absorbing = DefaultPresolve::shipped().absorb_slack_cols(true);
    let res = absorbing.mip_mode(INT_TOL, FEAS_TOL).presolve(&lp);
    assert_eq!(res.reductions.absorbed_columns(), 0);
    assert!(
        (0..res.model.num_cols()).any(|j| res.model.is_integer(j)),
        "s stays in the model"
    );
    let res = absorbing.presolve(&lp);
    assert_eq!(
        res.reductions.absorbed_columns(),
        1,
        "the LP presolve absorbs s"
    );
    let x = solve_through(&lp, &res);
    assert!((x[0] + x[1] - 1.2).abs() < 1e-9, "{x:?}");
    assert!((x[2] - 0.3).abs() < 1e-9, "s postsolves to 0.3: {x:?}");
}

/// `max x0 + x1` with `x2 − x0 − x1 = 0` and `x0 + 2·x1 ≤ 8`, `x0, x1 ∈ [0, 5]`, and `x2` a
/// zero-cost column pinned to `3` within `3·10⁻⁶`: the shape a modelling layer leaves when it
/// fixes a quantity to a value within the feasibility tolerance. Presolve absorbs `x2` into its
/// row, which becomes `x0 + x1 ∈ [2.999997, 3.000003]`.
fn pinned_slack() -> Model {
    build(
        Sense::Maximize,
        &[1.0, 1.0, 0.0],
        &[
            (0.0, 5.0, VarType::Continuous),
            (0.0, 5.0, VarType::Continuous),
            (2.999_997, 3.000_003, VarType::Continuous),
        ],
        &[
            (vec![-1.0, -1.0, 1.0], 0.0, 0.0),
            (vec![1.0, 2.0, 0.0], -INF, 8.0),
        ],
    )
}

/// The reduced point with `x0 = 1` and `x1 = sum − 1`, on a reduction that absorbed `x2` and
/// kept the other two columns.
fn pinned_slack_point(res: &PresolveResult, sum: f64) -> Vec<f64> {
    assert_eq!(res.reductions.absorbed_columns(), 1, "x2 is absorbed");
    assert_eq!(res.model.num_cols(), 2, "x0 and x1 stay");
    let mut reduced = vec![0.0; 2];
    reduced[reduced_col(res, "x0")] = 1.0;
    reduced[reduced_col(res, "x1")] = sum - 1.0;
    reduced
}

#[test]
fn a_point_from_a_search_inside_the_tolerance_postsolves_onto_the_absorbed_columns_bound() {
    // x0 + x1 = 2.9999965 misses the absorbed row's slot by 5·10⁻⁷: inside the feasibility
    // tolerance a search accepts a point at, and more than the 4·10⁻⁷ an LP's point is held to.
    let lp = pinned_slack();
    let res = mip().presolve(&lp);
    let reduced = pinned_slack_point(&res, 2.999_996_5);
    assert!(
        verify(&res.model, &reduced, INT_TOL, FEAS_TOL).is_some(),
        "the reduced model accepts the point"
    );
    let x = res.reductions.postsolve(&reduced);
    assert_eq!(x[2], 2.999_997, "x2 sits on its lower bound: {x:?}");
    assert!(
        verify(&lp, &x, INT_TOL, FEAS_TOL).is_some(),
        "the original model accepts the postsolved point: {x:?}"
    );
}

#[test]
fn a_point_beyond_the_tolerance_is_rejected_on_both_models() {
    // x0 + x1 = 2.999995 misses the slot by 2·10⁻⁶. A row holds within the feasibility tolerance of
    // its range whatever its activity, so the reduced row (activity near 3) and the original row
    // (activity near 0) both reject the miss: the reduction cannot widen the tolerance a point is
    // held to. Postsolve still returns the point, and the original's verification rejects it.
    let lp = pinned_slack();
    let res = mip().presolve(&lp);
    let reduced = pinned_slack_point(&res, 2.999_995);
    assert!(
        verify(&res.model, &reduced, INT_TOL, FEAS_TOL).is_none(),
        "the reduced model rejects the point"
    );
    let x = res.reductions.postsolve(&reduced);
    assert_eq!(x[2], 2.999_997, "x2 sits on its lower bound: {x:?}");
    assert!(
        verify(&lp, &x, INT_TOL, FEAS_TOL).is_none(),
        "the original model rejects the postsolved point: {x:?}"
    );
}

/// Without the MIP mode the point is an LP solve's, feasible to the simplex's tolerance, and a
/// miss of 5·10⁻⁷ means the reduction is wrong: postsolve still says so.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "absorbed term")]
fn an_lps_point_off_the_absorbed_row_still_trips_postsolve() {
    let lp = pinned_slack();
    let res = DefaultPresolve::shipped().presolve(&lp);
    let reduced = pinned_slack_point(&res, 2.999_996_5);
    let _ = res.reductions.postsolve(&reduced);
}

/// The duplicate-column rule without its row-count floor, so a two-row fixture reaches it, and
/// without the dual rules, which would otherwise fix or pin the merged column away before its split
/// could be read.
fn floorless() -> DefaultPresolve {
    DefaultPresolve::shipped()
        .dup_cols_min_rows(Some(0))
        .dual_pin(false)
        .dominated_cols(false)
}

/// The reduced model's column named `name`.
fn reduced_col(res: &PresolveResult, name: &str) -> usize {
    res.model
        .col_names
        .iter()
        .position(|n| n == name)
        .unwrap_or_else(|| panic!("{name} is not in the reduced model"))
}

/// Postsolve the reduced point that gives the merged column `name` the value `z` and every other
/// surviving column zero.
fn split(res: &PresolveResult, name: &str, z: f64) -> Vec<f64> {
    let mut reduced = vec![0.0; res.model.num_cols()];
    reduced[reduced_col(res, name)] = z;
    res.reductions.postsolve(&reduced)
}

/// Two columns `x0`, `x1` proportional in every row and in the cost (`x1`'s column is `ratio`
/// times `x0`'s), beside a continuous `x2` that keeps the two rows from folding away.
fn twins(ratio: f64, x0: (f64, f64, VarType), x1: (f64, f64, VarType)) -> Model {
    build(
        Sense::Minimize,
        &[-1.0, -ratio, 1.0],
        &[x0, x1, (0.0, 10.0, VarType::Continuous)],
        &[
            (vec![1.0, ratio, 1.0], -INF, 3.5),
            (vec![2.0, 2.0 * ratio, -1.0], -INF, 7.0),
        ],
    )
}

#[test]
fn integer_twins_at_unit_ratio_merge_into_an_integer_column() {
    // x0 + x1 over x0, x1 ∈ [0, 2] integer takes every integer in [0, 4]: z = x0 + x1 is an
    // integer column, and z = 3 splits into x0 = 2, x1 = 1.
    let lp = twins(
        1.0,
        (0.0, 2.0, VarType::Integer),
        (0.0, 2.0, VarType::Integer),
    );
    let res = floorless().mip_mode(INT_TOL, FEAS_TOL).presolve(&lp);
    assert_eq!(res.reductions.merged_columns(), 1);
    assert!(res.model.is_integer(reduced_col(&res, "x0")));
    assert_eq!(split(&res, "x0", 3.0)[..2], [2.0, 1.0]);
}

#[test]
fn integer_twins_with_a_gapped_image_are_refused() {
    // x1's column is 3 times x0's: z = x0 + 3·x1 over binaries takes 0, 1, 3 and 4, so its value
    // 2 splits into no integers. The LP presolve merges the pair.
    let lp = twins(
        3.0,
        (0.0, 1.0, VarType::Integer),
        (0.0, 1.0, VarType::Integer),
    );
    let res = floorless().mip_mode(INT_TOL, FEAS_TOL).presolve(&lp);
    assert_eq!(res.reductions.merged_columns(), 0);
    let res = floorless().presolve(&lp);
    assert_eq!(
        res.reductions.merged_columns(),
        1,
        "the LP presolve merges the twins"
    );
}

#[test]
fn integer_twins_at_an_integral_inverse_ratio_merge_with_roles_swapped() {
    // x1's column is half x0's, so z = x0 + x1/2 is not integer-valued; with the roles swapped,
    // z = x1 + 2·x0 over binaries takes every integer in [0, 3]. x1 is kept, and z = 2 splits
    // into x0 = 1, x1 = 0 (a continuous split would give x0 = 1/2, x1 = 1).
    let lp = twins(
        0.5,
        (0.0, 1.0, VarType::Integer),
        (0.0, 1.0, VarType::Integer),
    );
    let res = floorless().mip_mode(INT_TOL, FEAS_TOL).presolve(&lp);
    assert_eq!(res.reductions.merged_columns(), 1);
    assert!(res.model.is_integer(reduced_col(&res, "x1")));
    assert_eq!(split(&res, "x1", 2.0)[..2], [1.0, 0.0]);
}

#[test]
fn an_integer_and_a_continuous_twin_merge_into_a_continuous_column() {
    // x + y with x ∈ [0, 3] integer and y ∈ [0, 1] continuous takes every value in [0, 4], so the
    // pair merges into a continuous column, whichever of the two is kept. z = 2.5 splits into the
    // integer 2 and the continuous 0.5.
    let lp = twins(
        1.0,
        (0.0, 3.0, VarType::Integer),
        (0.0, 1.0, VarType::Continuous),
    );
    let res = floorless().mip_mode(INT_TOL, FEAS_TOL).presolve(&lp);
    assert_eq!(res.reductions.merged_columns(), 1);
    assert!(
        !res.model.is_integer(reduced_col(&res, "x0")),
        "the kept integer x0 now stands for a continuous sum"
    );
    assert_eq!(split(&res, "x0", 2.5)[..2], [2.0, 0.5]);

    let lp = twins(
        1.0,
        (0.0, 1.0, VarType::Continuous),
        (0.0, 3.0, VarType::Integer),
    );
    let res = floorless().mip_mode(INT_TOL, FEAS_TOL).presolve(&lp);
    assert_eq!(res.reductions.merged_columns(), 1);
    assert!(!res.model.is_integer(reduced_col(&res, "x0")));
    assert_eq!(split(&res, "x0", 2.5)[..2], [0.5, 2.0]);
}

#[test]
fn an_integer_and_a_short_continuous_twin_are_refused() {
    // x + y with x ∈ [0, 3] integer and y ∈ [0, 0.5] continuous misses (0.5, 1), (1.5, 2) and
    // (2.5, 3), whichever of the two comes first. The LP presolve merges both pairs.
    for (x0, x1) in [
        (
            (0.0, 3.0, VarType::Integer),
            (0.0, 0.5, VarType::Continuous),
        ),
        (
            (0.0, 0.5, VarType::Continuous),
            (0.0, 3.0, VarType::Integer),
        ),
    ] {
        let lp = twins(1.0, x0, x1);
        let res = floorless().mip_mode(INT_TOL, FEAS_TOL).presolve(&lp);
        assert_eq!(res.reductions.merged_columns(), 0, "{x0:?} {x1:?}");
        let res = floorless().presolve(&lp);
        assert_eq!(res.reductions.merged_columns(), 1, "{x0:?} {x1:?}");
    }
}

#[test]
fn the_dominated_column_rule_reads_no_integer_dual_constraint() {
    // min 2x + 3z s.t. x + z ≥ 1.5, x ≥ 0 integer, z ≥ 0. Over x's dual constraint y ≤ 2, z's
    // reduced cost 3 − y is at least 1, so the LP rule fixes z = 0, and then x ≥ 1.5 rounds to
    // x ≥ 2: cost 4. The integer optimum is x = 1, z = 0.5, cost 3.5 — x's dual constraint does
    // not bound the dual of a model in which x must be integral. The MIP mode reads z's dual
    // constraint only. It bounds y ≤ 3, so x's reduced cost 2 − y can reach −1 and x is not
    // fixed; z's own constraint is not read for z, so nothing bounds y for z and z is not fixed.
    let lp = build(
        Sense::Minimize,
        &[2.0, 3.0],
        &[
            (0.0, INF, VarType::Integer),
            (0.0, INF, VarType::Continuous),
        ],
        &[(vec![1.0, 1.0], 1.5, INF)],
    );
    let res = mip().presolve(&lp);
    assert_eq!(res.dominated_columns, 0);
    assert_eq!(res.model.num_cols(), 2, "both columns stay");
    let res = DefaultPresolve::shipped().presolve(&lp);
    assert!(
        res.dominated_columns > 0,
        "the LP presolve fixes z as dominated"
    );
}

#[test]
fn an_integer_column_dominated_over_the_continuous_dual_box_is_fixed() {
    // min 3x + 2z s.t. x + z ≥ 1.5, x ∈ [0, 10] integer, z ≥ 0. z's dual constraint bounds the
    // row's dual by y ≤ 2, so x's reduced cost 3 − y is at least 1 and x is fixed at 0. The
    // integer optimum is x = 0, z = 1.5, cost 3.
    let lp = build(
        Sense::Minimize,
        &[3.0, 2.0],
        &[
            (0.0, 10.0, VarType::Integer),
            (0.0, INF, VarType::Continuous),
        ],
        &[(vec![1.0, 1.0], 1.5, INF)],
    );
    let res = mip().presolve(&lp);
    assert!(res.dominated_columns > 0, "x is fixed as dominated");
    assert_eq!(solve_through(&lp, &res), vec![0.0, 1.5]);
}

#[test]
fn an_integer_column_every_row_lets_fall_is_fixed_at_its_lower_bound() {
    // min x − y s.t. x + y ≤ 4, x, y ∈ [0, 3] integer. Lowering x only relaxes the row and lowers
    // the cost, so x is fixed at 0 with no dual constraint read at all (the row's dual is ≤ 0 by
    // its type): the combinatorial dual fixing of §4.4. The integer optimum is x = 0, y = 3.
    let lp = build(
        Sense::Minimize,
        &[1.0, -1.0],
        &[(0.0, 3.0, VarType::Integer), (0.0, 3.0, VarType::Integer)],
        &[(vec![1.0, 1.0], -INF, 4.0)],
    );
    let res = mip().presolve(&lp);
    assert!(res.dominated_columns > 0, "x is fixed as dominated");
    assert_eq!(solve_through(&lp, &res), vec![0.0, 3.0]);
}

#[test]
fn the_dual_pin_reads_no_integer_dual_constraint() {
    // min 2x − v s.t. x − v ≥ 0.5, x, v ≥ 0 integer. v's dual constraint pins the row's dual at
    // y ≥ 1, so the LP rule makes the row the equation x − v = 0.5, which no integers satisfy.
    // The integer optimum is x = 1, v = 0 with the row slack. With no continuous column the MIP
    // mode's dual box is the row type's alone, and nothing is pinned.
    let lp = build(
        Sense::Minimize,
        &[2.0, -1.0],
        &[(0.0, INF, VarType::Integer), (0.0, INF, VarType::Integer)],
        &[(vec![1.0, -1.0], 0.5, INF)],
    );
    let res = mip().presolve(&lp);
    assert_eq!(res.pinned_rows, 0);
    // A wrong pin proves the model infeasible, and the presolve then withdraws every pin and
    // reduces again: the fallback flag is what shows a pin was attempted.
    assert!(!res.pin_fallback, "no pin was attempted and withdrawn");
    assert_ne!(res.status, PresolveStatus::Infeasible);
    let res = DefaultPresolve::shipped().presolve(&lp);
    assert!(res.pinned_rows > 0, "the LP presolve pins the row");
}

#[test]
fn a_row_a_continuous_column_proves_tight_is_pinned() {
    // min 2x − v s.t. x − v ≥ 0.5, x ∈ [0, 10] integer, v ≥ 0 continuous. v's dual constraint
    // bounds the row's dual by y ≥ 1, so every optimum has the row tight and it becomes the
    // equation x − v = 0.5. The integer optimum x = 1, v = 0.5 (cost 1.5) survives.
    let lp = build(
        Sense::Minimize,
        &[2.0, -1.0],
        &[
            (0.0, 10.0, VarType::Integer),
            (0.0, INF, VarType::Continuous),
        ],
        &[(vec![1.0, -1.0], 0.5, INF)],
    );
    let res = mip().presolve(&lp);
    assert!(res.pinned_rows > 0, "the row is pinned");
    assert_eq!(solve_through(&lp, &res), vec![1.0, 0.5]);
}

/// `a·x − y1 − y2 = rhs` with `x` of type `x_type` in [0, 1], `y1` integer in [0, 2] and `y2`
/// continuous in [0, 1], every column with a cost so that none is a zero-cost slack.
fn probing_row(a: f64, rhs: f64, x_type: VarType) -> Model {
    build(
        Sense::Maximize,
        &[-0.5, 1.0, -1.0],
        &[
            (0.0, 1.0, x_type),
            (0.0, 2.0, VarType::Integer),
            (0.0, 1.0, VarType::Continuous),
        ],
        &[(vec![a, -1.0, -1.0], rhs, rhs)],
    )
}

#[test]
fn an_equation_a_binary_splits_in_half_is_probed() {
    // 3x − y1 − y2 = 0: the activity range is [−3, 3], x's term spans 3 of its 6 and the
    // right-hand side is the midpoint. x = 0 forces y1 = y2 = 0 and x = 1 forces y1 = 2, y2 = 1,
    // so y1 = 2x and y2 = x: both are substituted onto x, and y1 stays integral.
    let lp = probing_row(3.0, 0.0, VarType::Integer);
    let res = mip().presolve(&lp);
    assert_eq!(res.probed_columns, 2);
    let x = solve_through(&lp, &res);
    assert_eq!(x[1], 2.0 * x[0], "y1 = 2x: {x:?}");
    assert_eq!(x[2], x[0], "y2 = x: {x:?}");
    // The LP presolve does not probe: without integrality, x = 1/2 lets y1 and y2 move apart.
    assert_eq!(DefaultPresolve::shipped().presolve(&lp).probed_columns, 0);
}

#[test]
fn an_equation_its_pivot_does_not_split_in_half_is_not_probed() {
    // 2x − y1 − y2 = −0.5: the right-hand side is the midpoint of the range [−3, 2], but x's term
    // spans 2 of its 5, not half. x = 0 leaves y1 + y2 = 0.5, with neither on a bound.
    let res = mip().presolve(&probing_row(2.0, -0.5, VarType::Integer));
    assert_eq!(res.probed_columns, 0);
}

#[test]
fn an_equation_off_its_midpoint_is_not_probed() {
    // 3x − y1 − y2 = 1e-7: x splits the range [−3, 3] in half, and the right-hand side is 1e-7 off
    // its midpoint. That is inside the feasibility tolerance, so propagation leaves x unfixed, and
    // outside the probing tolerance, so nothing is probed. Further off, propagation would fix x.
    let res = mip().presolve(&probing_row(3.0, 1e-7, VarType::Integer));
    assert_eq!(res.probed_columns, 0);
}

#[test]
fn a_split_off_by_more_than_the_rows_allowance_is_not_probed() {
    // 1e9·x − y1 − y2 = −0.25 with y1 ≤ 5e8, y2 ≤ 5e8 + 0.5: the right-hand side is the midpoint
    // of the range [−(1e9 + 0.5), 1e9], but x's term spans 0.5 less than half of it. So x fixes
    // nothing exactly: x = 0 leaves y1 + y2 = 0.25 and x = 1 leaves y1 + y2 = 1e9 + 0.25, each a
    // band of width 0.25, and the optimum (y2 − y1 at its greatest) sits inside the x = 1 band,
    // at y1 = 5e8 − 0.25. Putting y1 and y2 on their bounds would violate the row by 0.25, far past
    // its feasibility allowance, though 0.5 is within 1e-9 of the activity magnitude.
    let lp = build(
        Sense::Maximize,
        &[0.0, -1.0, 1.0],
        &[
            (0.0, 1.0, VarType::Integer),
            (0.0, 5e8, VarType::Continuous),
            (0.0, 5e8 + 0.5, VarType::Continuous),
        ],
        &[(vec![1e9, -1.0, -1.0], -0.25, -0.25)],
    );
    assert_eq!(mip().presolve(&lp).probed_columns, 0);
}

#[test]
fn a_split_a_right_hand_side_folding_has_blurred_is_not_probed() {
    // 3x − y1 − y2 + 1e16·w = 1e16 + 0.5 with w fixed at 1. The side's 0.5 is below 1e16's
    // resolution, so once w's term is folded the row reads 3x − y1 − y2 = 0, the midpoint of its
    // range [−3, 3]. But the fold leaves the side an error bound of several units, far past the
    // row's allowance, so whether x splits the row exactly is not known.
    let lp = build(
        Sense::Maximize,
        &[-0.5, 1.0, -1.0, 0.0],
        &[
            (0.0, 1.0, VarType::Integer),
            (0.0, 2.0, VarType::Integer),
            (0.0, 1.0, VarType::Continuous),
            (1.0, 1.0, VarType::Continuous),
        ],
        &[(vec![3.0, -1.0, -1.0, 1e16], 1e16 + 0.5, 1e16 + 0.5)],
    );
    assert_eq!(mip().presolve(&lp).probed_columns, 0);
}

#[test]
fn a_continuous_split_is_not_probed() {
    // The same equation with x continuous: x = 1/2 with y1 = 1.5, y2 = 0 satisfies it, so y1 and
    // y2 are not affine in x.
    let res = mip().presolve(&probing_row(3.0, 0.0, VarType::Continuous));
    assert_eq!(res.probed_columns, 0);
}

/// Two identical columns `x0`, `x1` of type `twin`, in both rows of a two-row set partition, with
/// costs `c0`, `c1`; `x2` and `x3` complete the rows. `sides` is `(lo, hi)` for both rows, and
/// `sign` multiplies every coefficient.
fn twin_partition(c0: f64, c1: f64, twin: VarType, sides: (f64, f64), sign: f64) -> Model {
    build(
        Sense::Minimize,
        &[c0, c1, 4.0, 4.0],
        &[
            (0.0, 1.0, twin),
            (0.0, 1.0, twin),
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Integer),
        ],
        &[
            (vec![sign, sign, sign, 0.0], sides.0, sides.1),
            (vec![sign, sign, 0.0, sign], sides.0, sides.1),
        ],
    )
}

#[test]
fn a_costlier_integer_twin_is_fixed_at_its_lower_bound() {
    // x0 and x1 cover the same rows of x0 + x1 + x2 = 1, x0 + x1 + x3 = 1, and x1 costs more:
    // moving x1's unit onto x0 is always cheaper, and the partition forbids both at 1, so x1 = 0.
    // The same model written as −x0 − x1 − x2 = −1 exercises the rows' lower side.
    for sign in [1.0, -1.0] {
        let lp = twin_partition(2.0, 3.0, VarType::Integer, (sign, sign), sign);
        let res = mip().presolve(&lp);
        assert_eq!(res.dominated_twins, 1, "sign {sign}");
        assert_eq!(solve_through(&lp, &res), vec![1.0, 0.0, 0.0, 0.0]);
        assert_eq!(DefaultPresolve::shipped().presolve(&lp).dominated_twins, 0);
    }
}

#[test]
fn of_two_equal_cost_twins_one_is_fixed() {
    // x0 and x1 cost the same, so moving one's unit onto the other keeps the cost: some optimum
    // has either at 0. One is fixed and the other kept. Each fixing the other would leave
    // x2 = x3 = 1, cost 8 against 3.
    let lp = twin_partition(3.0, 3.0, VarType::Integer, (1.0, 1.0), 1.0);
    let res = mip().presolve(&lp);
    assert_eq!(res.dominated_twins, 1);
    let x = solve_through(&lp, &res);
    assert_eq!((x[0] + x[1], x[2], x[3]), (1.0, 0.0, 0.0), "{x:?}");
}

#[test]
fn a_fixed_twin_says_the_presolve_kept_one_optimum_and_not_all() {
    // With equal costs the optimum that uses the fixed twin is dropped, and the result says so;
    // a caller that keeps only some of the reduced model's points for a reason of its own (an
    // order on symmetric columns) reads it before carrying that restriction over. A presolve
    // that reduces nothing keeps every optimum.
    let lp = twin_partition(3.0, 3.0, VarType::Integer, (1.0, 1.0), 1.0);
    let res = mip().presolve(&lp);
    assert_eq!(res.dominated_twins, 1);
    assert!(!res.keeps_every_optimum());
    assert!(
        einheit::lp::presolve::IdentityPresolve
            .presolve(&lp)
            .keeps_every_optimum()
    );
}

#[test]
fn a_twin_no_row_confines_is_not_fixed() {
    // The rows allow x0 = x1 = 1 (their upper side is 3), and x0 has a finite upper bound, so
    // "x1 at its lower bound or x0 at its upper" forces neither.
    let res = mip().presolve(&twin_partition(2.0, 3.0, VarType::Integer, (1.0, 3.0), 1.0));
    assert_eq!(res.dominated_twins, 0);
}

#[test]
fn a_conflict_inside_the_rows_round_off_fixes_nothing() {
    // x0 + x1 + y1 − s − y2 ≤ 2 − 2.5e-6 with y1 ≥ 1e11, s ≤ 3e-6 and y2 ≤ 1e11: the rest's least
    // activity is −3e-6, so x0 = x1 = 1 fits with 0.5e-6 to spare. Summed in floating point, the
    // −3e-6 is lost beside 1e11 and the rest reads 0, which would call x0 = x1 = 1 a conflict and
    // fix the costlier x1 at 0, losing the optimum −3 for −2. The sums' error bound, about 1e-4
    // here, keeps the test from firing. The dual rules are off, so the twin rule alone decides; a
    // redundant second row keeps y1, s and y2 from being absorbed as zero-cost singletons first.
    let lp = build(
        Sense::Minimize,
        &[-2.0, -1.0, 0.0, 0.0, 0.0],
        &[
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Integer),
            (1e11, 2e11, VarType::Continuous),
            (0.0, 3e-6, VarType::Continuous),
            (0.0, 1e11, VarType::Continuous),
        ],
        &[
            (vec![1.0, 1.0, 1.0, -1.0, -1.0], -INF, 2.0 - 2.5e-6),
            (vec![0.0, 0.0, 1.0, 1.0, 1.0], -INF, 1e12),
        ],
    );
    let presolve = mip().dual_pin(false).dominated_cols(false);
    let res = presolve.presolve(&lp);
    assert_eq!(res.dominated_twins, 0);
    let x = solve_through(&lp, &res);
    assert_eq!((x[0], x[1]), (1.0, 1.0), "{x:?}");
}

#[test]
fn a_continuous_twin_is_not_fixed_as_dominated() {
    let res = mip().presolve(&twin_partition(
        2.0,
        3.0,
        VarType::Continuous,
        (1.0, 1.0),
        1.0,
    ));
    assert_eq!(res.dominated_twins, 0);
}

/// min 3x1 + 2x2 + 5s + 2x3 over binaries, s.t. `x1 + x2 + s = 1` (s's only row), `x1 + x3 = 1`
/// and `x2 + x3 ≤ 1`, with `s` of type `s_type` and coefficient `a_s`, and the first row's other
/// coefficients `a`. The third row keeps x2 and x3 from being singletons themselves.
fn singleton_partition(a: f64, a_s: f64, s_type: VarType, rhs: f64) -> Model {
    build(
        Sense::Minimize,
        &[3.0, 2.0, 5.0, 2.0],
        &[
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, s_type),
            (0.0, 1.0, VarType::Integer),
        ],
        &[
            (vec![a, a, a_s, 0.0], rhs, rhs),
            (vec![1.0, 0.0, 0.0, 1.0], 1.0, 1.0),
            (vec![0.0, 1.0, 0.0, 1.0], -INF, 1.0),
        ],
    )
}

#[test]
fn a_binary_singleton_is_substituted_out_of_its_partition_row() {
    // s = 1 − x1 − x2 is integral at every integer x, so s leaves: its box makes the row
    // x1 + x2 ≤ 1, and its cost 5 moves onto x1 and x2 (objective 5 − 2x1 − 3x2 + 2x3). The
    // optimum x1 = 1 (cost 3) survives only with the cost moved: without it nothing rewards x1,
    // and x3 = 1 with s = 1 in postsolve would cost 7.
    let lp = singleton_partition(1.0, 1.0, VarType::Integer, 1.0);
    let res = mip().presolve(&lp);
    assert_eq!(res.equation_singletons, 1);
    let x = solve_through(&lp, &res);
    assert_eq!(x, vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        DefaultPresolve::shipped().presolve(&lp).equation_singletons,
        0
    );
}

#[test]
fn a_singleton_at_a_fractional_ratio_is_not_substituted() {
    // 3x1 + 3x2 + 2s = 3: s = (3 − 3x1 − 3x2)/2 is 1.5 at x = 0, so s's integrality is not
    // implied and the integer s stays. A continuous s is substituted from the same row.
    let res = mip().presolve(&singleton_partition(3.0, 2.0, VarType::Integer, 3.0));
    assert_eq!(res.equation_singletons, 0);
    let lp = singleton_partition(3.0, 2.0, VarType::Continuous, 3.0);
    let res = mip().presolve(&lp);
    assert_eq!(res.equation_singletons, 1);
    let x = solve_through(&lp, &res);
    assert!(
        (3.0 * x[0] + 3.0 * x[1] + 2.0 * x[2] - 3.0).abs() < 1e-9,
        "{x:?}"
    );
}

#[test]
fn a_singleton_beside_a_continuous_member_is_not_substituted() {
    // The partition row with a continuous y in place of x2: s = 1 − x1 − y is fractional wherever
    // y is. y also sits in `y + x3 ≤ 1`, so it is no singleton of its own.
    let lp = build(
        Sense::Minimize,
        &[3.0, 2.0, 5.0, 2.0],
        &[
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Continuous),
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Integer),
        ],
        &[
            (vec![1.0, 1.0, 1.0, 0.0], 1.0, 1.0),
            (vec![1.0, 0.0, 0.0, 1.0], 1.0, 1.0),
            (vec![0.0, 1.0, 0.0, 1.0], -INF, 1.0),
        ],
    );
    assert_eq!(mip().presolve(&lp).equation_singletons, 0);
}

/// min 3x0 + 4x1 + 5x2 − 10x3 − 10x4 + x5 + x6 over binaries, s.t. `A: x0 + x1 + x2` in
/// `a_sides`, `B: b·(x0, x1, x2) + x3 + x4 = b_rhs`, and `x3 + x5 ≤ 1`, `x4 + x6 ≤ 1`, which keep
/// x3 and x4 from being singletons of B.
fn containment(a_sides: (f64, f64), b: [f64; 3], b_rhs: f64) -> Model {
    build(
        Sense::Minimize,
        &[3.0, 4.0, 5.0, -10.0, -10.0, 1.0, 1.0],
        &[(0.0, 1.0, VarType::Integer); 7],
        &[
            (
                vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                a_sides.0,
                a_sides.1,
            ),
            (vec![b[0], b[1], b[2], 1.0, 1.0, 0.0, 0.0], b_rhs, b_rhs),
            (vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0], -INF, 1.0),
            (vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0], -INF, 1.0),
        ],
    )
}

/// The objective of `x` under `lp`.
fn objective(lp: &Model, x: &[f64]) -> f64 {
    lp.obj.iter().zip(x).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset
}

#[test]
fn a_row_containing_an_equation_loses_its_support() {
    // B − A is x3 + x4 = 0, so x3 = x4 = 0 however cheap they are, and the optimum is x0 = 1 at 3.
    // Without the shift of B's side by A's, the rewritten row would read x3 + x4 = 1.
    let lp = containment((1.0, 1.0), [1.0, 1.0, 1.0], 1.0);
    let res = mip().presolve(&lp);
    assert_eq!(res.cancelled_rows, 1);
    let x = solve_through(&lp, &res);
    assert_eq!(objective(&lp, &x), 3.0, "{x:?}");
    assert_eq!(DefaultPresolve::shipped().presolve(&lp).cancelled_rows, 0);
}

#[test]
fn an_inequality_is_never_subtracted() {
    // With A the range −1 ≤ x0 + x1 + x2 ≤ 1, x0 = x1 = x2 = 0 leaves B to x3 + x4 = 1, and the
    // optimum is −10. Subtracting A at its finite lower side as if it were an equation would
    // rewrite B to x3 + x4 = 2 and report −20.
    let lp = containment((-1.0, 1.0), [1.0, 1.0, 1.0], 1.0);
    let res = mip().presolve(&lp);
    assert_eq!(res.cancelled_rows, 0);
    let x = solve_through(&lp, &res);
    assert!((objective(&lp, &x) + 10.0).abs() < 1e-9, "{x:?}");
}

#[test]
fn a_row_off_the_equations_multiple_is_not_rewritten() {
    // 2x0 + 2x1 + x2 + x3 + x4 = 2 holds A's support at (2, 2, 1), no one multiple of (1, 1, 1):
    // subtracting A at any scale would leave an entry, so B is not rewritten.
    let lp = containment((1.0, 1.0), [2.0, 2.0, 1.0], 2.0);
    assert_eq!(mip().presolve(&lp).cancelled_rows, 0);
}

#[test]
fn a_row_missing_part_of_the_support_is_not_rewritten() {
    // B holds x0 and x1 of A's support but not x2, which sits in its own second row, so A's
    // rarest column is x0 and B is a candidate. Subtracting A would add x2 to B.
    let lp = build(
        Sense::Minimize,
        &[3.0, 4.0, 5.0, -10.0, -10.0, 1.0, 1.0],
        &[(0.0, 1.0, VarType::Integer); 7],
        &[
            (vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], 1.0, 1.0),
            (vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0], 1.0, 1.0),
            (vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], -INF, 1.0),
            (vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0], -INF, 1.0),
            (vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0], -INF, 1.0),
        ],
    );
    assert_eq!(mip().presolve(&lp).cancelled_rows, 0);
}

/// A setup pattern: produce `x ≥ 100` under `x ≤ 480·y`, with `y ≤ u` and `u` an integer in
/// `[0, 2]`. `y` has type `y_type`, bounds `[0, y_hi]` and cost `c_y`; `u` costs `c_u` and `x`
/// costs 1. Propagation rounds `u` up to 1 but leaves it live, so `y ≤ u` stays a row, and `u`'s
/// integrality keeps the dual pin from reading its dual constraint.
fn setup(c_u: f64, c_y: f64, y_hi: f64, y_type: VarType) -> Model {
    build(
        Sense::Minimize,
        &[c_u, c_y, 1.0],
        &[
            (0.0, 2.0, VarType::Integer),
            (0.0, y_hi, y_type),
            (0.0, INF, VarType::Continuous),
        ],
        &[
            (vec![-1.0, 1.0, 0.0], -INF, 0.0),
            (vec![0.0, -480.0, 1.0], -INF, 0.0),
            (vec![0.0, 0.0, 1.0], 100.0, INF),
        ],
    )
}

#[test]
fn a_zero_cost_column_pins_its_one_blocking_row() {
    // y costs nothing, and only y ≤ u blocks it from rising: raising y to u keeps x ≤ 480·y
    // feasible, so some optimum has y = u, and the row becomes an equation. Propagation caps y at
    // 2, the bound y ≤ u itself implies, which does not stop the move. The optimum, u = 1 with
    // x = 100, survives.
    let lp = setup(5.0, 0.0, INF, VarType::Continuous);
    let res = mip().presolve(&lp);
    assert_eq!(res.lock_pinned_rows, 1);
    let x = solve_through(&lp, &res);
    assert!((objective(&lp, &x) - 105.0).abs() < 1e-9, "{x:?}");
    assert_eq!(DefaultPresolve::shipped().presolve(&lp).lock_pinned_rows, 0);
}

#[test]
fn a_column_whose_cost_opposes_the_move_pins_nothing() {
    // min −u + y + x with y ≤ 10·u, x ≤ y, x ≥ 1, u an integer in [0, 2], x integer and y ≥ 2:
    // the optimum is u = 2, y = 2, x = 1 at 1, with y ≤ 10·u slack. y costs 1, so raising it is
    // not free; pinning y = 10·u would report 10 (u = 1, y = 10). Lowering y stops at its own
    // bound 2 before x ≤ y is tight, so that row is not pinned either. y's bound, not implied by
    // any row, also keeps the dual pin off x ≤ y.
    let lp = build(
        Sense::Minimize,
        &[-1.0, 1.0, 1.0],
        &[
            (0.0, 2.0, VarType::Integer),
            (2.0, INF, VarType::Continuous),
            (0.0, INF, VarType::Integer),
        ],
        &[
            (vec![-10.0, 1.0, 0.0], -INF, 0.0),
            (vec![0.0, -1.0, 1.0], -INF, 0.0),
            (vec![0.0, 0.0, 1.0], 1.0, INF),
        ],
    );
    let res = mip().presolve(&lp);
    assert_eq!(res.lock_pinned_rows, 0);
    let x = solve_through(&lp, &res);
    assert!((objective(&lp, &x) - 1.0).abs() < 1e-9, "{x:?}");
}

#[test]
fn a_column_bounded_short_of_its_row_pins_nothing() {
    // With y ≤ 0.5 and u rewarded (cost −10), the optimum takes u = 2 with y anywhere in
    // [100/480, 0.5], at 80. y reaches its bound before y ≤ u is tight (the row allows y up to 2),
    // so the row is not pinned; pinning it would need u = y ≤ 0.5 against u ≥ 1, an infeasible
    // model.
    let lp = setup(-10.0, 0.0, 0.5, VarType::Continuous);
    let res = mip().presolve(&lp);
    assert_eq!(res.lock_pinned_rows, 0);
    let x = solve_through(&lp, &res);
    assert!((objective(&lp, &x) - 80.0).abs() < 1e-9, "{x:?}");
}

#[test]
fn a_column_bounded_short_of_its_row_by_a_tolerance_pins_nothing() {
    // y costs nothing and lies in [2 − 5·10⁻⁶, 2 − 10⁻⁶]; its one up-lock is u + y ≤ 2 with the
    // binary u fixed at 0, so the row implies y ≤ 2 and y stops 10⁻⁶ short of it. Pinning the
    // row would ask y = 2 against y ≤ 2 − 10⁻⁶, a box crossed by more than presolve's own
    // infeasibility tolerance: a feasible model reported infeasible. Every y in the box is
    // optimal.
    let lp = build(
        Sense::Minimize,
        &[0.0, 0.0],
        &[
            (0.0, 0.0, VarType::Integer),
            (2.0 - 5e-6, 2.0 - 1e-6, VarType::Continuous),
        ],
        &[
            (vec![0.0, 1.0], -2.0, INF),
            (vec![0.0, 1.0], -INF, 2.0),
            (vec![1.0, 1.0], -INF, 2.0),
        ],
    );
    let res = mip().presolve(&lp);
    assert_eq!(res.lock_pinned_rows, 0);
    let x = solve_through(&lp, &res);
    assert!((2.0 - 5e-6..=2.0 - 1e-6).contains(&x[1]), "{x:?}");
}

#[test]
fn an_integer_column_pins_nothing() {
    // An integer y can only move by whole units, which need not make its blocking row tight.
    let lp = setup(5.0, 0.0, INF, VarType::Integer);
    assert_eq!(mip().presolve(&lp).lock_pinned_rows, 0);
}

/// max 4x0 + 2x1 + 2x2 + x3 − 0.1y over binaries and `y ∈ [y_lo, 0]` continuous, s.t.
/// `q: x0 + q1·x1 ≤ b_q`, `r: x0 + x1 + x2 + y ≤ b_r` and `x0 + x3 ≤ 1`, which keeps x0 and x1 from
/// being identical. `y`'s cost keeps the slack absorption from folding it into `r`'s side.
fn packing_pair(q1: f64, b_q: f64, b_r: f64, y_lo: f64) -> Model {
    build(
        Sense::Maximize,
        &[4.0, 2.0, 2.0, 1.0, -0.1],
        &[
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Integer),
            (0.0, 1.0, VarType::Integer),
            (y_lo, 0.0, VarType::Continuous),
        ],
        &[
            (vec![1.0, q1, 0.0, 0.0, 0.0], -INF, b_q),
            (vec![1.0, 1.0, 1.0, 0.0, 1.0], -INF, b_r),
            (vec![1.0, 0.0, 0.0, 1.0, 0.0], -INF, 1.0),
        ],
    )
}

#[test]
fn a_packing_row_inside_another_is_dropped() {
    // x0 + x1 ≤ 1 lies inside x0 + x1 + x2 + y ≤ 1 with y ≤ 0 fixed at 0, which implies it, so
    // it is dropped. The optimum, x0 = 1 at 4, survives.
    let lp = packing_pair(1.0, 1.0, 1.0, 0.0);
    let res = mip().presolve(&lp);
    assert_eq!(res.implied_rows, 1);
    let x = solve_through(&lp, &res);
    assert!((objective(&lp, &x) - 4.0).abs() < 1e-9, "{x:?}");
    assert_eq!(DefaultPresolve::shipped().presolve(&lp).implied_rows, 0);
}

#[test]
fn a_row_its_container_does_not_imply_is_kept() {
    // Each variant breaks one condition, and dropping q would admit x0 = x1 = 1:
    // - q's coefficient on x1 (2) exceeds r's (1): q forbids x1 = 1 where r allows it;
    // - r's side (2) exceeds q's (1);
    // - r's extra member y reaches −1, below 0, so r allows x0 + x1 = 2.
    for (q1, b_q, b_r, y_lo) in [
        (2.0, 2.0, 2.0, 0.0),
        (1.0, 1.0, 2.0, 0.0),
        (1.0, 1.0, 1.0, -1.0),
    ] {
        let lp = packing_pair(q1, b_q, b_r, y_lo);
        let res = mip().presolve(&lp);
        assert_eq!(res.implied_rows, 0, "{q1} {b_q} {b_r} {y_lo}");
    }
}

#[test]
fn a_row_with_a_member_outside_its_container_is_kept() {
    // q = x0 + x1 + x3 ≤ 1 holds x3, which r = x0 + x1 + x2 ≤ 1 does not: r says nothing about
    // x3, so q is kept. The third row, x2 + x3 ≤ 1, lies inside neither.
    let lp = build(
        Sense::Maximize,
        &[4.0, 2.0, 2.0, 1.0],
        &[(0.0, 1.0, VarType::Integer); 4],
        &[
            (vec![1.0, 1.0, 0.0, 1.0], -INF, 1.0),
            (vec![1.0, 1.0, 1.0, 0.0], -INF, 1.0),
            (vec![0.0, 0.0, 1.0, 1.0], -INF, 1.0),
        ],
    );
    assert_eq!(mip().presolve(&lp).implied_rows, 0);
}

/// min c0·x0 + c1·x1 + c_y·y over `x0 ∈ [0, u0]`, `x1 ∈ [0, 1]` of type `x_type` and `y ∈ [0, y_hi]`
/// of type `y_type`, s.t. `a0·x0 + x1 − y ≤ 0`, written as `−a0·x0 − x1 + y ≥ 0` when `ge`.
/// `sign = −1` writes the model in `−x0`, `−x1`: the boxes and the row's coefficients negate, so
/// the rule meets the columns' lower bounds. The dual
/// rules are off in the tests that use it, so the pairwise rule alone decides. The optima quoted
/// are the reduced model's LP optimum replayed (`solve_through`); `c_y = −10` puts y at 1 there.
#[allow(clippy::too_many_arguments)]
fn dominance_pair(
    c: (f64, f64, f64),
    u0: f64,
    a0: f64,
    x_type: (VarType, VarType),
    y: (f64, VarType),
    sign: f64,
    ge: bool,
) -> Model {
    let boxed = |hi: f64, t: VarType| {
        if sign > 0.0 {
            (0.0, hi, t)
        } else {
            (-hi, 0.0, t)
        }
    };
    let row = if ge {
        (vec![-sign * a0, -sign, 1.0], 0.0, INF)
    } else {
        (vec![sign * a0, sign, -1.0], -INF, 0.0)
    };
    build(
        Sense::Minimize,
        &[sign * c.0, sign * c.1, c.2],
        &[boxed(u0, x_type.0), boxed(1.0, x_type.1), (0.0, y.0, y.1)],
        &[row],
    )
}

/// The pairwise rule alone: it is off by default, so these tests turn it on, and the dual rules
/// off.
fn pairs_only() -> DefaultPresolve {
    mip()
        .dominated_pairs(true)
        .dual_pin(false)
        .dominated_cols(false)
}

/// Is the column named `name` still in the reduced model?
fn kept(res: &PresolveResult, name: &str) -> bool {
    res.model.col_names.iter().any(|n| n == name)
}

#[test]
fn a_column_dominated_by_one_its_row_bounds_is_fixed() {
    // x0 is cheaper than x1 and identical to it in x0 + x1 − y ≤ 0, and the row caps x0 at y ≤ 1,
    // its own bound: moving x1's value onto x0 keeps every row and bound and lowers the cost, so
    // x1 = 0. The optimum is y = 1, x0 = 1 at −12. With the costs swapped, x0 is the one fixed.
    // The model in −x0, −x1 exercises the lower bounds. (y may be fixed at 1 too: raising it
    // with the kept column also keeps the row and lowers the cost.)
    let cont = (VarType::Continuous, VarType::Continuous);
    for (sign, ge) in [(1.0, false), (-1.0, false), (1.0, true), (-1.0, true)] {
        for (c0, c1, fixed) in [(-2.0, -1.0, 1), (-1.0, -2.0, 0)] {
            let y = (1.0, VarType::Integer);
            let lp = dominance_pair((c0, c1, -10.0), 1.0, 1.0, cont, y, sign, ge);
            let res = pairs_only().presolve(&lp);
            let what = format!("sign {sign} ge {ge} costs {c0} {c1}");
            assert!(res.dominated_pairs >= 1, "{what}");
            assert!(!kept(&res, &format!("x{fixed}")), "{what}");
            assert!(kept(&res, &format!("x{}", 1 - fixed)), "{what}");
            let x = solve_through(&lp, &res);
            assert_eq!(x[fixed], 0.0, "{what}: {x:?}");
            assert!((objective(&lp, &x) + 12.0).abs() < 1e-9, "{what}: {x:?}");
            assert_eq!(DefaultPresolve::shipped().presolve(&lp).dominated_pairs, 0);
            // Off by default, in the MIP mode too.
            assert_eq!(mip().presolve(&lp).dominated_pairs, 0, "{what}");
        }
    }
}

#[test]
fn a_dominator_its_rows_do_not_bound_fixes_nothing() {
    // x0 ≤ 0.6, below the 1 the row allows it: moving x1's value onto x0 can break x0's bound,
    // and the optimum needs x1 = 0.4 (y = 1, x0 = 0.6, at −11.6; x1 fixed at 0 would leave −11.2).
    let cont = (VarType::Continuous, VarType::Continuous);
    for (sign, ge) in [(1.0, false), (-1.0, false), (1.0, true), (-1.0, true)] {
        let y = (1.0, VarType::Integer);
        let lp = dominance_pair((-2.0, -1.0, -10.0), 0.6, 1.0, cont, y, sign, ge);
        let res = pairs_only().presolve(&lp);
        assert!(kept(&res, "x1"), "sign {sign} ge {ge}");
        let x = solve_through(&lp, &res);
        assert!(
            (objective(&lp, &x) + 11.6).abs() < 1e-9,
            "sign {sign} ge {ge}: {x:?}"
        );
    }
}

#[test]
fn a_cheaper_column_heavier_in_a_row_dominates_nothing() {
    // 2x0 + x1 − y ≤ 0: x0 is cheaper (−1.5 against −1) but takes twice x1's share of the row, so
    // x1 is the better use of it. The optimum is y = 1, x1 = 1 at −11; x1 fixed at 0 would leave
    // x0 = 0.5 at −10.75.
    let cont = (VarType::Continuous, VarType::Continuous);
    for (sign, ge) in [(1.0, false), (-1.0, false), (1.0, true), (-1.0, true)] {
        let y = (1.0, VarType::Integer);
        let lp = dominance_pair((-1.5, -1.0, -10.0), 1.0, 2.0, cont, y, sign, ge);
        let res = pairs_only().presolve(&lp);
        assert!(kept(&res, "x1"), "sign {sign} ge {ge}");
        let x = solve_through(&lp, &res);
        assert!(
            (objective(&lp, &x) + 11.0).abs() < 1e-9,
            "sign {sign} ge {ge}: {x:?}"
        );
    }
}

#[test]
fn a_column_unequal_to_another_in_a_two_sided_row_dominates_nothing() {
    // 1 ≤ 2x0 + x1 − y + 1 ≤ 1.5 (a ranged row, so coefficients must be equal): x0 is cheaper
    // (−1.5 against −1) but takes twice x1's share. The optimum is y = 1, x1 = 1, x0 = 0.25 at
    // −11.375; x1 fixed at 0 would leave x0 = 0.75 at −11.125.
    let lp = build(
        Sense::Minimize,
        &[-1.5, -1.0, -10.0],
        &[
            (0.0, 1.0, VarType::Continuous),
            (0.0, 1.0, VarType::Continuous),
            (0.0, 1.0, VarType::Integer),
        ],
        &[(vec![2.0, 1.0, -1.0], 0.0, 0.5)],
    );
    let res = pairs_only().presolve(&lp);
    assert!(kept(&res, "x1"));
    let x = solve_through(&lp, &res);
    assert!((objective(&lp, &x) + 11.375).abs() < 1e-9, "{x:?}");
}

#[test]
fn a_column_missing_from_a_row_its_dominator_uses_is_not_fixed() {
    // x0 + x1 − y ≤ 0 and x0 + x2 + x3 ≤ 0.6: x0 is cheaper than x1 and equal in the first row,
    // but it also uses the second, which x1 is not in, so moving x1's value onto x0 can break that
    // row. The first row is no longer than the second, so x1 is among x0's candidates. The optimum
    // is y = 1, x0 = 0.6, x1 = 0.4 at −11.6; x1 fixed at 0 would leave −11.2.
    let lp = build(
        Sense::Minimize,
        &[-2.0, -1.0, 1.0, 1.0, -10.0],
        &[
            (0.0, 1.0, VarType::Continuous),
            (0.0, 1.0, VarType::Continuous),
            (0.0, 1.0, VarType::Continuous),
            (0.0, 1.0, VarType::Continuous),
            (0.0, 1.0, VarType::Integer),
        ],
        &[
            (vec![1.0, 1.0, 0.0, 0.0, -1.0], -INF, 0.0),
            (vec![1.0, 0.0, 1.0, 1.0, 0.0], -INF, 0.6),
        ],
    );
    let res = pairs_only().presolve(&lp);
    assert!(kept(&res, "x1"));
    let x = solve_through(&lp, &res);
    assert!((objective(&lp, &x) + 11.6).abs() < 1e-9, "{x:?}");
}

#[test]
fn coefficients_known_only_to_the_rows_allowance_dominate_nothing() {
    // x0 + x1 − y ≤ 0 as in the first fixture, where x1 would be fixed, plus a row at 1e10 scale
    // and side 0: its coefficients' conversion error bounds, 1.1e-6 each, exceed the row's 1e-6
    // allowance over a unit move. The row holds x0 and x1 alike, x0 alone (which it helps), or x1
    // alone (which uses it). Each time the rule refuses to fix x1.
    for big in [
        vec![1e10, 1e10, -1e10, 0.0],
        vec![-1e10, 0.0, 1e10, 0.0],
        vec![0.0, 1e10, -1e10, 0.0],
    ] {
        let what = format!("{big:?}");
        let lp = build(
            Sense::Minimize,
            &[-2.0, -1.0, 0.001, -10.0],
            &[
                (0.0, 1.0, VarType::Continuous),
                (0.0, 1.0, VarType::Continuous),
                (0.0, 5.0, VarType::Continuous),
                (0.0, 1.0, VarType::Integer),
            ],
            &[(vec![1.0, 1.0, 0.0, -1.0], -INF, 0.0), (big, -INF, 0.0)],
        );
        let res = pairs_only().presolve(&lp);
        assert!(kept(&res, "x1"), "{what}");
    }
}

#[test]
fn an_integer_column_dominates_no_continuous_one() {
    // min x0 + 1.1·x1 s.t. x0 + x1 ≥ 1.5 and x0 + x1 ≤ 10, x0 integer, x1 continuous. x0 costs
    // less and the second row implies its bound, but moving x1's value onto x0 would make x0
    // fractional: the integer optimum is x0 = 1, x1 = 0.5 at 1.55, and x1 fixed at 0 would leave
    // x0 = 2 at 2. The LP replay cannot see that (x0 = 1.5 at 1.5 either way), so the test reads
    // x1's survival.
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.1],
        &[
            (0.0, INF, VarType::Integer),
            (0.0, INF, VarType::Continuous),
        ],
        &[(vec![1.0, 1.0], 1.5, INF), (vec![1.0, 1.0], -INF, 10.0)],
    );
    let res = pairs_only().presolve(&lp);
    assert!(kept(&res, "x1"));
    let x = solve_through(&lp, &res);
    assert!((objective(&lp, &x) - 1.5).abs() < 1e-9, "{x:?}");
}

/// Everything a presolve returns, rendered so that two runs compare bit for bit (`{:?}` on an
/// `f64` prints the shortest string that round-trips). The log records which mode produced it,
/// which says where its points will come from and nothing about the reduction: that one field is
/// rendered as the LP presolve's.
fn render(res: &PresolveResult) -> String {
    let log = format!("{:?}", res.reductions);
    assert_eq!(
        log.matches("mip_mode: ").count(),
        1,
        "the log renders its mode once"
    );
    format!(
        "{:?} {:?} {} passes={} pinned={} fallback={} per_side={} dominated={} free={}",
        res.status,
        res.model,
        log.replace("mip_mode: true", "mip_mode: false"),
        res.passes,
        res.pinned_rows,
        res.pin_fallback,
        res.per_side_pivots,
        res.dominated_columns,
        res.free_singletons,
    )
}

#[test]
fn a_pure_lp_presolves_byte_identically_with_the_mode_on() {
    let mut checked = 0;
    for name in [
        "afiro.mps",
        "adlittle.mps",
        "25fv47.mps",
        "80bau3b.mps",
        "greenbea.mps",
        "degen3.mps",
        "sections.mps",
        "node-lp-root-qap10.mps",
        "node-lp-root-sct2.mps",
        "node-lp-root-neos-5107597-kakapo.mps",
    ] {
        let lp = parse_mps(&fixture(name)).expect("fixture parses");
        if (0..lp.num_cols()).any(|j| lp.is_integer(j)) {
            continue;
        }
        let off = render(&DefaultPresolve::shipped().presolve(&lp));
        let on = render(&mip().presolve(&lp));
        assert!(
            off == on,
            "{name}: the MIP mode changed a pure LP's presolve"
        );
        checked += 1;
    }
    assert!(checked >= 8, "only {checked} pure-LP fixtures checked");
}

#[test]
fn the_mode_off_is_the_lp_presolve_on_an_integer_model() {
    // The mode is opt-in: without it, a model's integer columns change nothing the LP presolve
    // does, so its LP-relaxation solves keep today's reduction. The reduced model carries the
    // surviving columns' types, which is the one field allowed to differ. 25fv47 with every other
    // column marked integer stands in for a MIP.
    let relaxed = parse_mps(&fixture("25fv47.mps")).expect("fixture parses");
    let mut lp = relaxed.clone();
    lp.col_type = (0..lp.num_cols())
        .map(|j| {
            if j % 2 == 0 {
                VarType::Integer
            } else {
                VarType::Continuous
            }
        })
        .collect();
    assert!((0..lp.num_cols()).any(|j| lp.is_integer(j)));
    let untyped = |mut res: PresolveResult| {
        res.model.col_type = Vec::new();
        render(&res)
    };
    assert_eq!(
        untyped(DefaultPresolve::shipped().presolve(&lp)),
        untyped(DefaultPresolve::shipped().presolve(&relaxed)),
    );
}

/// **Substitution that keeps its row.** On a fixed-charge network's node LP (the fixture
/// `node-lp-fcn-berlin-80-cuts`) the shipped substitution leaves equations whose continuous pivot
/// is not implied free. With `keep_row_substitution` such a pivot is substituted out and its row
/// stays as the bound the pivot's box puts on the rest: the model loses columns, and the reduced
/// LP's optimum, postsolved, is the shipped presolve's optimum and meets every original row and
/// box.
#[test]
fn a_substitution_that_keeps_its_row_keeps_the_lp_optimum() {
    let lp = parse_mps(&fixture("node-lp-fcn-berlin-80-cuts.mps")).expect("the fixture parses");
    let shipped = mip().presolve(&lp);
    let kept = mip().keep_row_substitution(true).presolve(&lp);
    assert!(
        kept.model.num_cols() < shipped.model.num_cols(),
        "the rule substitutes a column the shipped rule keeps ({} against {})",
        kept.model.num_cols(),
        shipped.model.num_cols()
    );
    let objective = |x: &[f64]| lp.obj.iter().zip(x).map(|(c, v)| c * v).sum::<f64>();
    let x_shipped = solve_through(&lp, &shipped);
    let x_kept = solve_through(&lp, &kept);
    let (a, b) = (objective(&x_kept), objective(&x_shipped));
    assert!(
        (a - b).abs() <= 1e-7 * b.abs().max(1.0),
        "the LP optimum moved: {a} against {b}"
    );
    let tol = 1e-6;
    for (j, &v) in x_kept.iter().enumerate() {
        assert!(
            v >= lp.col_lower[j] - tol && v <= lp.col_upper[j] + tol,
            "column {j}: {v} outside [{}, {}]",
            lp.col_lower[j],
            lp.col_upper[j]
        );
    }
    let mut act = vec![0.0; lp.num_rows()];
    for (j, &v) in x_kept.iter().enumerate() {
        for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[p]] += lp.val[p] * v;
        }
    }
    for (i, a) in act.iter().enumerate() {
        let scale = 1.0f64.max(a.abs());
        assert!(
            *a >= lp.row_lower[i] - tol * scale && *a <= lp.row_upper[i] + tol * scale,
            "row {i}: {a} outside [{}, {}]",
            lp.row_lower[i],
            lp.row_upper[i]
        );
    }
}
