//! Ratio test — the pluggable leaving-variable rule (ADR 0002).
//!
//! Once [`pricing`](crate::pricing) has chosen the **entering** variable `q` and its direction, the
//! ratio test decides how far `q` can move before a basic variable hits a bound — the **step
//! length** — and which basic variable **leaves** the basis (or whether `q` simply flips to its own
//! opposite bound, a no-pivot bound flip). It is, with pricing, one of the two levers on iteration
//! count, and the main source of numerical trouble: pivoting on a tiny `|α_i|` compounds into a
//! near-singular basis the [`basis`](crate::basis) factorization can no longer rebuild.
//!
//! The driver depends on the [`RatioTest`] trait, not a fixed rule, and is **statically dispatched**
//! over it on the hot path (ADR 0002, zero-cost), mirroring the [`Pricing`](crate::pricing::Pricing)
//! seam (Dantzig/Devex). The baseline rule ships:
//!
//! - [`Standard`] — exact minimum ratio with a **largest-pivot tiebreak**: pass 1 finds the minimum
//!   blocking step `t_max`; pass 2 picks, among the rows tied within a tiny relative slack of
//!   `t_max`, the one with the biggest `|α_i|`. This is the prior milestone 1–3 behaviour, now
//!   behind the seam, and the correctness **oracle** (any min-ratio row is a valid leave, so the
//!   tiebreak never changes the optimum). The [Harris two-pass test] lands on top of this seam.
//!
//! [Harris two-pass test]: https://github.com/Dniskk/einheit/issues/16
//!
//! ## Semantics, not policy
//!
//! The ratio test only chooses *among valid leaving rows*; it never changes the optimum (correctness
//! REQ-CORRECT-05). The driver snaps the leaving variable exactly onto its bound after the step. The
//! entering variable's own opposite-bound flip (a bound *cap*, not a basic breakpoint) is handled
//! here; long-step bound flipping through *basic* breakpoints is a separate, later technique and is
//! **not** done here.

/// The bound a leaving variable is snapped to as it goes nonbasic. Mirrors the driver's notion so a
/// ratio-test rule can report the leaving side without depending on the driver's internals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeaveAt {
    /// The basic variable left at its lower bound (the entering move drove it down).
    Lower,
    /// The basic variable left at its upper bound (the entering move drove it up).
    Upper,
}

/// Per-iteration inputs a [`RatioTest`] rule reads: the entering column's FTRAN image `col = B⁻¹a_q`
/// (length `m`, one entry per basis row), the current value and finite/`±∞` box of each basic
/// variable, and the move direction. The driver fills this each pivot from its own state; the rule
/// borrows it read-only and allocates nothing.
///
/// For basis row `i`, `col[i]` is the pivot magnitude `α_i` if that row blocks: as the entering
/// variable moves by `+1` in `dir`, the basic variable in row `i` moves by `−dir·col[i]`. The
/// blocking bound is the upper bound when that motion is *positive* and the lower bound when it is
/// *negative*.
pub struct RatioView<'a> {
    /// `col[i] = (B⁻¹ a_q)[i]` — the entering column resolved against the basis. Length `m`.
    pub col: &'a [f64],
    /// `basic_value[i]` — current value of the variable basic in row `i`. Length `m`.
    pub basic_value: &'a [f64],
    /// `basic_lower[i]` / `basic_upper[i]` — the box of the variable basic in row `i` (`±∞` allowed).
    pub basic_lower: &'a [f64],
    /// See [`basic_lower`](Self::basic_lower).
    pub basic_upper: &'a [f64],
    /// The entering direction: `+1` if `q` increases from its bound, `−1` if it decreases.
    pub dir: f64,
    /// The step at which the entering variable hits its *own* opposite bound (`+∞` if that bound is
    /// infinite). Caps the step as a bound flip — if it binds first, no basic variable leaves.
    pub entering_flip: f64,
    /// Primal feasibility tolerance `ε_feas`. A `|−dir·col[i]| ≤ ε_feas` motion is treated as zero
    /// (the row cannot block).
    pub feas_tol: f64,
}

impl RatioView<'_> {
    /// The signed rate `d x_B[i] / dt = −dir·col[i]` at which the row-`i` basic variable moves as
    /// the entering variable advances.
    #[inline]
    fn delta(&self, i: usize) -> f64 {
        -self.dir * self.col[i]
    }
}

/// The leaving choice a [`RatioTest`] returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RatioOutcome {
    /// No bound stops the entering variable — the LP is unbounded along this edge.
    Unbounded,
    /// Move the entering variable by `t`. `leave` is the blocking basis row, the pivot magnitude in
    /// that row, and the bound it snaps to — or `None` when the entering variable's own bound flip
    /// bound the step (no basis change).
    Step {
        /// The step length (≥ 0).
        t: f64,
        /// `Some((row, pivot, at))` for a basis change, `None` for a bound flip.
        leave: Option<(usize, f64, LeaveAt)>,
    },
}

/// The leaving-variable rule (ADR 0002 pluggable strategy). Implementors choose *which valid
/// blocking row leaves*; they must never select a row that is not actually blocking, and the step
/// they return must keep the basis feasible to within [`RatioView::feas_tol`].
pub trait RatioTest {
    /// Choose the step length and leaving variable for the entering move described by `view`.
    fn choose(&self, view: &RatioView) -> RatioOutcome;
}

/// Resolve a blocking row's target bound and leaving side from its motion rate and box. Returns
/// `None` when the row cannot block in this direction (the relevant bound is `±∞`). So the rules
/// agree on *which* bound a row runs into; only the *selection* differs.
#[inline]
fn target_bound(view: &RatioView, i: usize) -> Option<(f64, LeaveAt)> {
    let delta = view.delta(i);
    if delta > 0.0 {
        let hi = view.basic_upper[i];
        hi.is_finite().then_some((hi, LeaveAt::Upper))
    } else {
        let lo = view.basic_lower[i];
        lo.is_finite().then_some((lo, LeaveAt::Lower))
    }
}

// ---------------------------------------------------------------------------------------------
// Standard — exact minimum ratio with a largest-pivot tiebreak. The baseline / oracle.
// ---------------------------------------------------------------------------------------------

/// Relative slack within which two steps count as tied, so [`Standard`] can break the tie on the
/// largest pivot (stability) rather than first-blocking-row. Small enough not to move the step
/// materially, large enough to absorb degeneracy round-off (ratio-test, lp-numerics).
const TIE_TOL: f64 = 1e-9;

/// The exact minimum-ratio test with a **largest-pivot tiebreak** — the milestone 1–3 baseline and
/// the correctness oracle. Pass 1 finds the smallest blocking step `t_max`; pass 2 chooses, among
/// the rows whose ratio is within `TIE_TOL` of `t_max`, the one with the biggest `|α_i|`. The
/// tiebreak keeps the basis the LU sees well-conditioned without ever changing the optimum (any
/// min-ratio row is a valid leave).
#[derive(Debug, Default, Clone, Copy)]
pub struct Standard;

impl RatioTest for Standard {
    fn choose(&self, view: &RatioView) -> RatioOutcome {
        let feas = view.feas_tol;

        // Pass 1: the minimum blocking step, capped by the entering variable's own bound flip.
        let mut t_max = view.entering_flip;
        for i in 0..view.col.len() {
            if view.delta(i).abs() <= feas {
                continue;
            }
            let Some((bound, _)) = target_bound(view, i) else {
                continue;
            };
            let t = ((bound - view.basic_value[i]) / view.delta(i)).max(0.0);
            if t < t_max {
                t_max = t;
            }
        }

        if !t_max.is_finite() {
            return RatioOutcome::Unbounded;
        }

        // If the entering variable's bound flip is (within slack) the binding event, q flips bounds
        // — no row leaves, no pivot, the cheapest and most stable outcome.
        let slack = TIE_TOL * (1.0 + t_max.abs());
        if view.entering_flip <= t_max + slack {
            return RatioOutcome::Step {
                t: t_max,
                leave: None,
            };
        }

        // Pass 2: among rows that block within `slack` of `t_max`, take the largest pivot.
        let leave = largest_pivot_within(view, t_max, slack);
        RatioOutcome::Step { t: t_max, leave }
    }
}

/// Among the basis rows that block within `slack` of `t_max`, return the one with the largest pivot
/// magnitude (row, signed pivot, leaving side), or `None` if none block. The selection that turns "a
/// valid min-ratio row" into "the *best-conditioned* min-ratio row".
#[inline]
fn largest_pivot_within(view: &RatioView, t_max: f64, slack: f64) -> Option<(usize, f64, LeaveAt)> {
    let feas = view.feas_tol;
    let mut leave: Option<(usize, f64, LeaveAt)> = None;
    let mut best_pivot = 0.0_f64;
    for i in 0..view.col.len() {
        if view.delta(i).abs() <= feas {
            continue;
        }
        let Some((bound, at)) = target_bound(view, i) else {
            continue;
        };
        let t = ((bound - view.basic_value[i]) / view.delta(i)).max(0.0);
        if t <= t_max + slack && view.col[i].abs() > best_pivot {
            best_pivot = view.col[i].abs();
            leave = Some((i, view.col[i], at));
        }
    }
    leave
}

#[cfg(test)]
mod tests {
    use super::*;

    const INF: f64 = f64::INFINITY;
    const FEAS: f64 = 1e-7;

    /// Build a view for a `dir = +1` entering move (basic var `i` moves by `−col[i]·t`).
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

    #[test]
    fn unbounded_when_no_row_blocks() {
        // dir=+1, col<0 ⇒ basic vars increase toward +∞ (upper); all uppers are +∞ ⇒ nothing blocks.
        let col = [-1.0, -2.0];
        let v = view(&col, &[0.0, 0.0], &[0.0, 0.0], &[INF, INF], INF);
        assert_eq!(Standard.choose(&v), RatioOutcome::Unbounded);
    }

    #[test]
    fn standard_takes_exact_min_ratio_row() {
        // Row 0 blocks at t=1, row 1 at t=2. Min ratio is row 0 (both move up toward their uppers).
        let col = [-1.0, -1.0];
        let value = [0.0, 0.0];
        let lower = [0.0, 0.0];
        let upper = [1.0, 2.0];
        let v = view(&col, &value, &lower, &upper, INF);
        match Standard.choose(&v) {
            RatioOutcome::Step { t, leave } => {
                assert!((t - 1.0).abs() < 1e-12, "min ratio is 1, got {t}");
                assert_eq!(leave.unwrap().0, 0, "row 0 is the exact min-ratio leave");
            }
            other => panic!("expected a step, got {other:?}"),
        }
    }

    #[test]
    fn standard_tiebreak_prefers_larger_pivot() {
        // Both rows block at exactly t=1, but row 1 has the larger pivot. The tiebreak must pick it.
        let col = [-1.0, -5.0];
        let value = [0.0, 0.0];
        let lower = [0.0, 0.0];
        let upper = [1.0, 5.0]; // row0: 1/1=1, row1: 5/5=1 — tied
        let v = view(&col, &value, &lower, &upper, INF);
        match Standard.choose(&v) {
            RatioOutcome::Step { leave, .. } => {
                assert_eq!(leave.unwrap().0, 1, "largest pivot (row 1) wins the tie");
            }
            other => panic!("expected a step, got {other:?}"),
        }
    }

    #[test]
    fn sub_feasibility_pivot_is_non_blocking() {
        // A basic row whose motion rate is below the feasibility tolerance cannot block within any
        // useful step — treated as non-blocking (here: unbounded, the only row, entering flip +∞).
        let tiny = 1e-12; // |delta| = 1e-12 < feas (1e-7)
        let col = [-tiny];
        let value = [0.0];
        let lower = [0.0];
        let upper = [tiny];
        let v = view(&col, &value, &lower, &upper, INF);
        assert_eq!(Standard.choose(&v), RatioOutcome::Unbounded);
    }

    #[test]
    fn entering_bound_flip_binds_first_is_a_no_pivot_flip() {
        // A basic row blocks at t=5, but the entering variable hits its own opposite bound at t=2
        // first. Standard must report a bound flip (leave: None) at t=2.
        let col = [-1.0];
        let value = [0.0];
        let lower = [0.0];
        let upper = [5.0];
        let v = view(&col, &value, &lower, &upper, 2.0);
        match Standard.choose(&v) {
            RatioOutcome::Step { t, leave } => {
                assert!((t - 2.0).abs() < 1e-12, "flip caps the step at 2, got {t}");
                assert!(leave.is_none(), "a bound flip has no leaving row");
            }
            other => panic!("expected a bound-flip step, got {other:?}"),
        }
    }

    #[test]
    fn negative_direction_blocks_on_the_lower_bound() {
        // dir=−1: delta = −dir·col = +col. To drive a basic var *down* toward its lower bound we
        // need delta<0, i.e. col<0.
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
        match Standard.choose(&v) {
            RatioOutcome::Step { t, leave } => {
                // delta = (−1)·(−2) = … x falls 3→1 ⇒ t = (1−3)/(−2) = 1.
                assert!((t - 1.0).abs() < 1e-12, "lower-bound block at t=1, got {t}");
                assert_eq!(leave.unwrap().2, LeaveAt::Lower);
            }
            other => panic!("expected a step, got {other:?}"),
        }
    }
}
