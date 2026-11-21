//! **Sustain size-gate override — correctness gate.** The `sustain_min_rows` Option seam
//! (`lp.simplex.method.dual.pricing.steepest.sustain_min_rows = N`) overrides
//! `DSE_SUSTAIN_MIN_ROWS` (600). The arm: non-vacuity (bar=0 activates sustain on a sub-600 solve —
//! the public `dse_recomputes` counter drops) + same-optimum. The lever itself was measured and
//! refused; the seam ships default-`None` as a constructible axis.

use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::{Model, Sense};

const OPT_TOL: f64 = 1e-6;

/// A sub-600-row band LP that runs long enough to schedule several recomputes.
fn band_lp(n: usize) -> Model {
    let m = n;
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for i in 0..m {
            let d = i.abs_diff(j);
            if d <= 3 {
                row_idx.push(i);
                val.push(if d == 0 { 4.0 } else { 1.0 });
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Model {
        name: "sustain-bar-gate".into(),
        sense: Sense::Minimize,
        obj: (0..n).map(|j| 1.0 + (j % 7) as f64 * 0.1).collect(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; n],
        col_upper: vec![f64::INFINITY; n],
        row_lower: vec![1.0; m],
        row_upper: vec![f64::INFINITY; m],
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

fn solve_at(lp: &Model, bar: Option<usize>) -> einheit::lp::solution::Solution {
    let mut opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    opts.dual.dse.sustain_min_rows = bar;
    solve(lp, &opts)
}

/// **Non-vacuity + same-optimum.** bar=0 activates sustain on this sub-600 solve: the recompute
/// count strictly drops (refactorize-tied + periodic layers disabled) while the optimum holds.
#[test]
fn bar_zero_activates_sustain_below_600_and_holds_the_optimum() {
    let lp = band_lp(120);
    let carry = solve_at(&lp, None);
    let active = solve_at(&lp, Some(0));

    assert_eq!(carry.status, Status::Optimal);
    assert_eq!(active.status, Status::Optimal);
    assert!(
        active.dse_recomputes < carry.dse_recomputes,
        "bar=0 must cut recomputes on a sub-600 solve ({} !< {})",
        active.dse_recomputes,
        carry.dse_recomputes
    );
    assert!(
        (active.objective - carry.objective).abs() < OPT_TOL * (1.0 + carry.objective.abs()),
        "same-optimum: {} vs {}",
        active.objective,
        carry.objective
    );
}
