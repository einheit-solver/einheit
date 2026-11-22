//! **x_B resync-margin seam — correctness gate.** The `resync_margin_pivots` Option seam
//! (`lp.simplex.resync.margin.pivots = N`) overrides `XB_RESYNC_MARGIN` (**10** since ADR 0028 — cut the x_B resync margin 50 → 10 — so 50 reaches the
//! pre-flip carry): the long-chain guard recomputes the basic values from scratch on every pivot
//! whose eta count is within `margin` of the eta budget.
//!
//! The arms: **non-vacuity in both directions** (a wide margin makes the guard fire far more often,
//! a zero margin silences it entirely — read off the public `stats.xb_resyncs` counter) and
//! **same-optimum** across them.
//!
//! ## The fixture size is load-bearing, and it was not
//!
//! ADR 0028 (cut the x_B resync margin 50 → 10) touched this file, and the pin kept asserting
//! `None ≡ Some(50)`. It stayed green because the fixture was `band_lp(160)`, where the guard does
//! not fire **at any margin** — so the pin could not distinguish 10 from 50, and the zero-margin
//! test was asserting `0` against a carry that was already `0`. Measured:
//!
//! | n | `None` | `0` | `10` | `50` | `100000` |
//! |---:|---:|---:|---:|---:|---:|
//! | 160 | 0 | 0 | 0 | 0 | 137 |
//! | 400 | 0 | 0 | 0 | 0 | 353 |
//! | **800** | **20** | **0** | **20** | **100** | 717 |
//!
//! Everything here runs at **800**, and the zero-margin arm asserts the guard fires under the
//! compiled default, so a fixture that stops distinguishing the arms fails loudly instead of
//! passing quietly.
//!
//! The gate matters more than usual here. The guard is not decoration: incremental `x_B` drift near
//! the end of a long eta chain corrupts the ratio test into a *false* `Infeasible`/`Unbounded` on an
//! ill-conditioned budget-capped solve. So the seam's whole risk is that a cheaper cadence
//! buys wall by giving up an answer — which is the one trade the soul forbids. A wall number for
//! this knob is meaningless without the optimum assertion beside it.

use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::{Model, Sense};

const OPT_TOL: f64 = 1e-6;

/// A banded LP whose chains run long enough for the eta count to walk into a wide margin window.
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

/// The smallest band size at which the long-chain guard actually fires under the compiled default.
/// At 160 and 400 rows it never does, at any margin — see the module doc's table.
const GUARD_FIRING_ROWS: usize = 800;

fn solve_at(lp: &Model, margin: Option<usize>) -> einheit::lp::solution::Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        resync_margin_pivots: margin,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Non-vacuity, upward.** A margin as wide as the budget drives the guard's threshold down to its
/// `RESIDUAL_CHECK_MIN_ETAS` floor, so it fires on essentially every pivot past the fourth eta —
/// strictly more often than the carry, and the optimum is unchanged.
#[test]
fn wide_margin_fires_the_guard_far_more_and_holds_the_optimum() {
    let lp = band_lp(GUARD_FIRING_ROWS);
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
///
/// This one needs the firing fixture as much as the pin does: at 160 rows the carry's own count is
/// already `0`, so "margin 0 silences the guard" would assert nothing.
#[test]
fn zero_margin_silences_the_guard_and_holds_the_optimum() {
    let lp = band_lp(GUARD_FIRING_ROWS);
    let carry = solve_at(&lp, None);
    let off = solve_at(&lp, Some(0));

    assert_eq!(off.status, Status::Optimal);
    assert!(
        carry.xb_resyncs > 0,
        "the fixture must fire the guard under the compiled default, or silencing it asserts \
         nothing (got {})",
        carry.xb_resyncs
    );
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
