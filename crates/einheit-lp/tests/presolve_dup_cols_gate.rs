//! **Duplicate-column merge — correctness gate.** HiGHS rule 13's *column* half
//! ([`DefaultPresolve::dup_cols`] / `lp.simplex.presolve.dup_cols`): same-support proportional column pairs
//! whose objectives are proportional by the same scalar fold into one combined direction with
//! Minkowski-summed bounds (greenbea carries ~160 such pairs;
//! `greenbea-presolve-951-vs-1851-mining`). Same-optimum class, two-arm gate:
//!
//! * **Same-optimum** — both arms reach the identical optimum end-to-end on a crafted
//!   duplicate-column fixture and the fixture roster.
//! * **Postsolve totality** — the ON arm's postsolved point is feasible for the ORIGINAL model
//!   (bounds + rows) and reproduces the objective: the bound fold is a Minkowski sum, so the
//!   split must always land inside both original boxes. This is the half the row gate does not
//!   need and the risky half of this rule.
//! * **Non-vacuity** — on the crafted fixture the ON arm must merge strictly more columns than
//!   the OFF arm (which provably merges none), observable via `merged_columns`.
//! * **Default pinning (post-flip, ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor))** — the no-flag `shipped()` config IS the merge-ON
//!   arm above the `DUP_COLS_MIN_ROWS` floor, equals the OFF arm bit-for-bit below it (the floor
//!   is load-bearing), and `dup_cols(false)` stays reachable as the A arm of history.

use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode};
use einheit_lp::solution::Status;
use einheit_lp::{Devex, SparseLu, simplex};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense, VarType};

mod common;
use common::fixture;

const OPT_TOL: f64 = 1e-6;
const FEAS_TOL: f64 = 1e-6;
const INF: f64 = f64::INFINITY;

/// Solve one arm end-to-end and hand back `(cols_after, merged_columns, objective, postsolved x)`.
fn arm(lp: &Lp, on: bool) -> (usize, usize, f64, Vec<f64>) {
    let result = DefaultPresolve::shipped()
        .dup_cols(on)
        .dup_cols_min_rows(Some(0))
        .presolve(lp);
    assert!(matches!(result.status, PresolveStatus::Reduced));
    let reduced = &result.model;
    let stats = result.stats(lp);
    let (obj, reduced_x) = if reduced.num_rows() == 0 {
        (reduced.obj_offset - lp.obj_offset, Vec::new())
    } else {
        let opts = Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let sol = simplex::solve_with_pricing(
            reduced,
            &opts,
            SparseLu::new(reduced.num_rows()),
            Devex::new(),
        );
        assert_eq!(sol.status, Status::Optimal);
        (sol.objective - lp.obj_offset, sol.x)
    };
    let x_full = result.reductions.postsolve(&reduced_x);
    (reduced.num_cols(), stats.merged_columns, obj, x_full)
}

/// Assert `x` is feasible for the ORIGINAL model and reproduces `obj` — the postsolve-totality
/// half of the gate. `Lp` is CSC, so row activities accumulate column-wise.
fn assert_original_feasible(lp: &Lp, x: &[f64], obj: f64, label: &str) {
    assert_eq!(x.len(), lp.num_cols(), "{label}: postsolve width");
    let mut activity = vec![0.0f64; lp.num_rows()];
    let mut cx = lp.obj_offset;
    for (j, &xj) in x.iter().enumerate() {
        assert!(
            xj >= lp.col_lower[j] - FEAS_TOL * (1.0 + lp.col_lower[j].abs())
                && xj <= lp.col_upper[j] + FEAS_TOL * (1.0 + lp.col_upper[j].abs()),
            "{label}: x[{j}]={xj} outside [{}, {}]",
            lp.col_lower[j],
            lp.col_upper[j],
        );
        cx += lp.obj[j] * xj;
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            activity[lp.row_idx[k]] += lp.val[k] * xj;
        }
    }
    for (i, &act) in activity.iter().enumerate() {
        let scale = 1.0 + act.abs();
        assert!(
            act >= lp.row_lower[i] - FEAS_TOL * scale && act <= lp.row_upper[i] + FEAS_TOL * scale,
            "{label}: row {i} activity {act} outside [{}, {}]",
            lp.row_lower[i],
            lp.row_upper[i],
        );
    }
    let obj_full = cx - lp.obj_offset;
    assert!(
        (obj_full - obj).abs() <= OPT_TOL * (1.0 + obj.abs()),
        "{label}: postsolved objective {obj_full} != solved objective {obj}",
    );
}

/// Two duplicate-column twin groups (one scaled by 2, one by −1) beside a genuine column, over
/// inequality/range rows only — no equality rows, so the aggregator/doubleton machinery cannot
/// consume the twins before the merge sees them.
///
/// The model deliberately carries a **large objective offset** (`obj_offset = 12_345`) and a
/// **fixed column with a large cost** (`x5 ∈ [7, 7]`, `c5 = 100` → presolve folds `700` into the
/// reduced model's offset). Both feed `reduced.obj_offset`, so any helper that double-counts the
/// offset (the `sol.objective + reduced.obj_offset - lp.obj_offset` lineage this gate once
/// carried, caught via an OFF-arm greenbea failure) lands ~13k off and REDS here instead of
/// passing on a negligible-offset roster.
fn duplicate_column_lp() -> Lp {
    let n = 6;
    // Twin A: col1 = 2·col0 with c1 = 2·c0. Twin B: col3 = −col2 with c3 = −c2. x5 is fixed.
    let obj = vec![1.0, 2.0, 1.5, -1.5, 1.0, 100.0];
    let col_lower = vec![0.0, 0.0, 0.0, 0.0, 0.0, 7.0];
    let col_upper = vec![10.0, 10.0, 10.0, 10.0, 10.0, 7.0];
    // rows × cols coefficient grid (m = 3):
    //          x0   x1(=2·x0)  x2   x3(=−x2)  x4    x5(fixed 7)
    // r0:      1.0  2.0        0    0         1.0   1.0          [3, INF)
    // r1:      2.0  4.0        1.0  -1.0      0     0            [2, 20]
    // r2:      0    0          1.0  -1.0      3.0   0            [1, INF)
    let grid: [[f64; 6]; 3] = [
        [1.0, 2.0, 0.0, 0.0, 1.0, 1.0],
        [2.0, 4.0, 1.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -1.0, 3.0, 0.0],
    ];
    let row_lower = vec![3.0, 2.0, 1.0];
    let row_upper = vec![INF, 20.0, INF];
    let m = grid.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, row) in grid.iter().enumerate() {
            if row[j] != 0.0 {
                row_idx.push(i);
                val.push(row[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "duplicate-column-twins".to_string(),
        sense: Sense::Minimize,
        obj,
        obj_offset: 12_345.0,
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        col_type: Vec::<VarType>::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    }
}

#[test]
fn dup_cols_merge_twins_and_reach_the_same_optimum() {
    let lp = duplicate_column_lp();
    let (cols_off, merged_off, obj_off, x_off) = arm(&lp, false);
    let (cols_on, merged_on, obj_on, x_on) = arm(&lp, true);
    assert_eq!(merged_off, 0, "the OFF arm must merge nothing");
    assert!(
        merged_on >= 2,
        "non-vacuity: both twin groups must fold (merged_columns={merged_on})"
    );
    assert!(
        cols_on < cols_off,
        "the merge must shrink the reduced model (off={cols_off}, on={cols_on})"
    );
    assert!(
        (obj_off - obj_on).abs() <= OPT_TOL * (1.0 + obj_off.abs()),
        "same optimum: off={obj_off} on={obj_on}"
    );
    assert_original_feasible(&lp, &x_off, obj_off, "fixture OFF");
    assert_original_feasible(&lp, &x_on, obj_on, "fixture ON");
}

#[test]
fn dup_cols_reach_the_same_optimum_on_the_roster() {
    for name in [
        "afiro.mps",
        "adlittle.mps",
        "maximize.mps",
        "node-lp-root-sct2.mps",
    ] {
        let lp = parse_mps(&fixture(name)).unwrap();
        let (_, _, obj_off, x_off) = arm(&lp, false);
        let (_, merged_on, obj_on, x_on) = arm(&lp, true);
        assert!(
            (obj_off - obj_on).abs() <= OPT_TOL * (1.0 + obj_off.abs()),
            "{name}: same optimum: off={obj_off} on={obj_on} (merged={merged_on})"
        );
        assert_original_feasible(&lp, &x_off, obj_off, &format!("{name} OFF"));
        assert_original_feasible(&lp, &x_on, obj_on, &format!("{name} ON"));
    }
}

/// **Default pinning, post-flip (ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor))** — the no-flag shipped config IS the merge-ON arm,
/// and the `DUP_COLS_MIN_ROWS` floor is load-bearing on both sides of it:
/// * on a SMALL model (this fixture, m = 3) the no-flag config must equal the OFF arm
///   bit-for-bit — the floor keeps the rule away from the sub-10 ms solves whose node-leg loss
///   it was set for;
/// * with the floor pinned to 0 the same no-flag semantics merge (the rule is ON, not absent);
/// * `dup_cols(false)` remains the reachable A arm of history (drift-trap escape hatch).
#[test]
fn shipped_default_is_the_merge_on_arm_above_the_floor() {
    let lp = duplicate_column_lp();
    let noflag = DefaultPresolve::shipped().presolve(&lp);
    let off = DefaultPresolve::shipped().dup_cols(false).presolve(&lp);
    assert_eq!(
        noflag.model.val, off.model.val,
        "below the floor the no-flag config must be byte-identical to the OFF arm (ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor)'s \
         floor is load-bearing)"
    );
    let noflag_floor0 = DefaultPresolve::shipped()
        .dup_cols_min_rows(Some(0))
        .presolve(&lp);
    assert!(
        noflag_floor0.model.num_cols() < off.model.num_cols(),
        "with the floor at 0 the no-flag shipped config must MERGE — the flip is real, the \
         fixture is only below its floor"
    );
    let on_floor0 = DefaultPresolve::shipped()
        .dup_cols(true)
        .dup_cols_min_rows(Some(0))
        .presolve(&lp);
    assert_eq!(
        noflag_floor0.model.val, on_floor0.model.val,
        "no-flag must be byte-identical to the explicit ON arm at the same floor"
    );
}
