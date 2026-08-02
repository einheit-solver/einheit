//! **x_B resync-margin seam — correctness gate.** The `xb_resync_margin` Option seam
//! (`--xb-resync-margin N`) overrides `XB_RESYNC_MARGIN` (50): the long-chain guard recomputes the
//! basic values from scratch on every pivot whose eta count is within `margin` of the eta budget.
//!
//! Three arms, the house shape: **default pinning** (`None` is the byte-identical carry),
//! **non-vacuity in both directions** (a wide margin makes the guard fire far more often, a zero
//! margin silences it entirely — read off the public `stats.xb_resyncs` counter), and
//! **same-optimum** across all of them.
//!
//! The gate matters more than usual here. The guard is not decoration: incremental `x_B` drift near
//! the end of a long eta chain corrupts the ratio test into a *false* `Infeasible`/`Unbounded` on an
//! ill-conditioned budget-capped solve (#186). So the seam's whole risk is that a cheaper cadence
//! buys wall by giving up an answer — which is the one trade the soul forbids. A wall number for
//! this knob is meaningless without the optimum assertion beside it.

use einheit_lp::model::{Lp, Sense};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::Status;

const OPT_TOL: f64 = 1e-6;

/// A banded LP whose chains run long enough for the eta count to walk into a wide margin window.
fn band_lp(n: usize) -> Lp {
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
    Lp {
        name: "xb-resync-margin-gate".into(),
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

fn solve_at(lp: &Lp, margin: Option<usize>) -> einheit_lp::solution::Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        xb_resync_margin: margin,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Default pinning.** `None` and an explicit 50 are the same run, bit for bit — so the seam ships
/// byte-identical to the pre-seam carry and the compiled const stays the production value.
#[test]
fn explicit_default_margin_is_the_carry() {
    let lp = band_lp(160);
    let carry = solve_at(&lp, None);
    let explicit = solve_at(&lp, Some(50));
    assert_eq!(carry.iters, explicit.iters);
    assert_eq!(carry.xb_resyncs, explicit.xb_resyncs);
    assert_eq!(carry.objective.to_bits(), explicit.objective.to_bits());
}

/// **Non-vacuity, upward.** A margin as wide as the budget drives the guard's threshold down to its
/// `RESIDUAL_CHECK_MIN_ETAS` floor, so it fires on essentially every pivot past the fourth eta —
/// strictly more often than the carry, and the optimum is unchanged.
#[test]
fn wide_margin_fires_the_guard_far_more_and_holds_the_optimum() {
    let lp = band_lp(160);
    let carry = solve_at(&lp, None);
    let wide = solve_at(&lp, Some(100_000));

    assert_eq!(carry.status, Status::Optimal);
    assert_eq!(wide.status, Status::Optimal);
    assert!(
        wide.xb_resyncs > carry.xb_resyncs,
        "a budget-wide margin must resync more often than the carry ({} !> {})",
        wide.xb_resyncs,
        carry.xb_resyncs
    );
    assert!(
        (wide.objective - carry.objective).abs() < OPT_TOL * (1.0 + carry.objective.abs()),
        "same-optimum: {} vs {}",
        wide.objective,
        carry.objective
    );
}

/// **Non-vacuity, downward — the direction the lever actually proposes.** `margin = 0` puts the
/// threshold at the eta budget itself, which a forced rebuild always reaches first, so the margin
/// window never opens: `xb_resyncs` is exactly zero. The optimum still has to hold.
#[test]
fn zero_margin_silences_the_guard_and_holds_the_optimum() {
    let lp = band_lp(160);
    let carry = solve_at(&lp, None);
    let off = solve_at(&lp, Some(0));

    assert_eq!(off.status, Status::Optimal);
    assert_eq!(
        off.xb_resyncs, 0,
        "margin 0 must open no margin window (got {})",
        off.xb_resyncs
    );
    assert!(
        (off.objective - carry.objective).abs() < OPT_TOL * (1.0 + carry.objective.abs()),
        "same-optimum: {} vs {}",
        off.objective,
        carry.objective
    );
}
