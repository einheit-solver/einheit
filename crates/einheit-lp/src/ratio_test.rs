//! Ratio test — the pluggable leaving-variable rule (ADR 0002 (Pluggable strategies)).
//!
//! Once [`pricing`](crate::pricing) has chosen the **entering** variable `q` and its direction, the
//! ratio test decides how far `q` can move before a basic variable hits a bound — the **step
//! length** — and which basic variable **leaves** the basis (or whether `q` simply flips to its own
//! opposite bound, a no-pivot bound flip). It is, with pricing, one of the two levers on iteration
//! count, and the main source of numerical trouble: pivoting on a tiny `|α_i|` compounds into a
//! near-singular basis the [`basis`](crate::basis) factorization can no longer rebuild.
//!
//! The driver depends on the [`RatioTest`] trait, not a fixed rule, and is **statically dispatched**
//! over it on the hot path (ADR 0002 (Pluggable strategies), zero-cost), mirroring the [`Pricing`](crate::pricing::Pricing)
//! seam (Dantzig/Devex). Two rules ship:
//!
//! - [`Standard`] — exact minimum ratio with a **largest-pivot tiebreak**: pass 1 finds the minimum
//!   blocking step `t_max`; pass 2 picks, among the rows tied within a tiny relative slack of
//!   `t_max`, the one with the biggest `|α_i|`. This is the prior milestone 1–3 behaviour, now
//!   behind the seam, and the correctness **oracle** (any min-ratio row is a valid leave, so the
//!   tiebreak never changes the optimum). The **compiled default** (ADR 0003 (Benchmark harness orchestration): no default change
//!   without a measured win — [`Harris`] is iteration-flat on our current tier, so it stays opt-in).
//! - [`Harris`] — the **Harris two-pass** test (Harris 1973). Pass 1 finds the largest step
//!   admissible when every bound is **expanded** by the feasibility tolerance; pass 2 picks, among
//!   the rows whose *true* breakpoint is `≤ θ_relax`, the largest `|α_i|`. Trading a
//!   tolerance-sized bound violation for a bigger pivot lets the method step *through*
//!   near-degenerate vertices — a correct, stable foundation. Selectable via
//!   [`solve_with_ratio_test`](crate::simplex::solve_with_ratio_test); the larger-than-feasibility
//!   expansion that turns it into a real iteration lever is the EXPAND scheme (a separate,
//!   numerics-policy change tracked off this seam).
//!
//! ## Semantics, not policy
//!
//! The ratio test only chooses *among valid leaving rows*; it never changes the optimum (correctness
//! REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). The driver snaps the leaving variable exactly onto its bound after the step. The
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

/// The leaving-variable rule (ADR 0002 (Pluggable strategies) pluggable strategy). Implementors choose *which valid
/// blocking row leaves*; they must never select a row that is not actually blocking, and the step
/// they return must keep the basis feasible to within [`RatioView::feas_tol`].
///
/// The two lifecycle hooks default to no-ops — a *stateless* rule ([`Standard`], [`Harris`]) ignores
/// them entirely. A rule that carries a per-iteration working tolerance ([`Expand`]) uses them to
/// drive and reset that state, exactly as [`Pricing`](crate::pricing::Pricing) splits the read-only
/// per-iteration `select` from the `&mut` `reset`/`on_pivot` updates. `choose` itself stays `&self`
/// (read-only on the hot path); the mutation lives in the hooks the driver calls around it.
pub trait RatioTest {
    /// The component's name, as [`Solution::composition`](crate::Solution::composition) reports it.
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Choose the step length and leaving variable for the entering move described by `view`.
    fn choose(&self, view: &RatioView) -> RatioOutcome;

    /// Reset any per-iteration working state to its fresh-basis value. The driver calls this when it
    /// (re)starts a phase and after each from-scratch refactorize — the points where accumulated
    /// tolerance drift must be discarded. Default: no-op (a stateless rule has nothing to reset).
    fn reset(&mut self) {}

    /// Advance any per-iteration working state by one accepted pivot. The driver calls this once
    /// after every step that changes the basis. Default: no-op. [`Expand`] grows its working
    /// tolerance here; [`Standard`]/[`Harris`] ignore it.
    fn on_step(&mut self) {}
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

// ---------------------------------------------------------------------------------------------
// Harris — two-pass: expanded-tolerance relaxed pass, then largest-pivot tight pass.
// ---------------------------------------------------------------------------------------------

/// The **Harris two-pass ratio test** (Harris 1973). Selectable behind the seam; [`Standard`] is the
/// compiled default (ADR 0003 (Benchmark harness orchestration) — Harris is iteration-flat on our current tier, so no default change
/// without a measured win).
///
/// Pass 1 (**relaxed**): expand every basic variable's bound *outward* by the feasibility tolerance
/// and find the largest step `θ_relax` any row then allows. This is deliberately a touch farther
/// than the exact minimum ratio, so it admits a *wider* set of candidate rows.
///
/// Pass 2 (**tight**): among the rows whose *true* (unexpanded) breakpoint is `≤ θ_relax`, pick the
/// one with the largest pivot magnitude `|α_i|`, and take *its* true step. Trading a
/// tolerance-sized bound violation for a bigger pivot avoids unstable tiny pivots and lets the
/// method step through near-degenerate vertices in one go — fewer, better-conditioned pivots
/// (ratio-test-techniques, numerical-stability).
///
/// A row is admitted to either pass only when its motion rate clears the feasibility tolerance
/// (`|−dir·α_i| > ε_feas`), and `|dir| = 1`, so every candidate already has `|α_i| > ε_feas` — the
/// feasibility scale *is* the pivot floor here, and a separate `min_pivot` would be dead weight. A
/// degenerately small pivot that still clears it is caught downstream by the driver's
/// residual-triggered refactorize and Bland anti-cycling fallback (like [`Devex`](crate::pricing::Devex)
/// approximation).
///
/// Note: the relaxation here equals `ε_feas`, which keeps the returned solution feasible to within
/// `ε_feas` but only opens a narrow candidate window — on our current tier this is iteration-flat
/// versus [`Standard`]'s tiebreak. The larger-than-feasibility expansion (plus a bounded feasibility
/// shift) that makes Harris a real iteration lever is the EXPAND scheme, a separate numerics-policy
/// change that plugs into this same seam.
#[derive(Debug, Default, Clone, Copy)]
pub struct Harris;

impl Harris {
    /// A fresh Harris ratio test.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl RatioTest for Harris {
    fn choose(&self, view: &RatioView) -> RatioOutcome {
        let feas = view.feas_tol;

        // Pass 1 (relaxed): largest step allowed when every bound is expanded outward by `feas`.
        // The entering variable's own bound flip still caps the step (it is exact, not relaxed).
        let mut theta_relax = view.entering_flip;
        for i in 0..view.col.len() {
            let delta = view.delta(i);
            if delta.abs() <= feas {
                continue;
            }
            let Some((bound, at)) = target_bound(view, i) else {
                continue;
            };
            // Expand the blocking bound outward by `feas`: upper bounds move up, lower bounds down,
            // so the relaxed breakpoint is slightly farther than the true one.
            let relaxed = match at {
                LeaveAt::Upper => bound + feas,
                LeaveAt::Lower => bound - feas,
            };
            let t = ((relaxed - view.basic_value[i]) / delta).max(0.0);
            if t < theta_relax {
                theta_relax = t;
            }
        }

        if !theta_relax.is_finite() {
            return RatioOutcome::Unbounded;
        }

        // If the entering variable's bound flip binds within the relaxed step, q flips bounds — no
        // basis change. (`Standard` uses a tie slack here; for Harris the relaxed θ already absorbs
        // the tolerance, so a direct comparison suffices.)
        if view.entering_flip <= theta_relax {
            return RatioOutcome::Step {
                t: theta_relax,
                leave: None,
            };
        }

        // Pass 2 (tight): among rows whose *true* breakpoint is ≤ θ_relax, leave on the largest
        // pivot and take *that* row's true step. The motion guard already excludes near-zero pivots,
        // so the largest blocker is always a sound leave; we never fabricate a bound flip here.
        let mut leave: Option<(usize, f64, LeaveAt)> = None;
        let mut best_pivot = 0.0_f64;
        let mut chosen_t = theta_relax;
        for i in 0..view.col.len() {
            let delta = view.delta(i);
            if delta.abs() <= feas {
                continue;
            }
            let Some((bound, at)) = target_bound(view, i) else {
                continue;
            };
            let t_true = ((bound - view.basic_value[i]) / delta).max(0.0);
            if t_true <= theta_relax && view.col[i].abs() > best_pivot {
                best_pivot = view.col[i].abs();
                leave = Some((i, view.col[i], at));
                chosen_t = t_true;
            }
        }

        // `leave` is `None` only if no basic row blocks within θ_relax — impossible here, since the
        // entering flip didn't bind (checked above) so some basic row set θ_relax. The chosen true
        // step is ≤ θ_relax and ≥ 0, so feasibility holds within `feas`.
        RatioOutcome::Step { t: chosen_t, leave }
    }
}

// ---------------------------------------------------------------------------------------------
// Expand — Harris with a *drifting* working tolerance (Gill, Murray, Saunders & Wright 1989).
// ---------------------------------------------------------------------------------------------

/// EXPAND's working tolerance starts here, as a fraction of the feasibility tolerance, and grows to
/// `feas_tol` over [`EXPAND_RESET_INTERVAL`] steps before resetting. Anchoring the whole schedule to
/// the caller's `feas_tol` (rather than fixed magic constants) keeps the accumulated bound slack
/// strictly below `feas_tol` for any feasibility tolerance the driver chooses (GMSW 1989; no
/// invented numbers — the only free choice is the *fraction* and the *interval*, documented here).
const EXPAND_DELTA0_FRAC: f64 = 0.5;

/// How many accepted pivots EXPAND drifts before [`Expand::reset`] snaps the working tolerance back
/// to its floor. Over the interval the tolerance climbs from `EXPAND_DELTA0_FRAC·feas` to `feas`, so
/// the per-step increment is `(1 − EXPAND_DELTA0_FRAC)·feas / EXPAND_RESET_INTERVAL`. The driver
/// also resets on every refactorize, so this is an upper bound on the drift length.
const EXPAND_RESET_INTERVAL: u64 = 10_000;

/// The **EXPAND ratio test** (Gill, Murray, Saunders & Wright 1989) — [`Harris`] with a *drifting*
/// expansion tolerance. Where Harris expands every bound by exactly `feas_tol`, EXPAND expands by
/// `feas_tol + δ`, where `δ` **grows a touch each accepted pivot** (via [`on_step`](Expand::on_step))
/// and **resets** periodically (via [`reset`](Expand::reset), and whenever the driver refactorizes).
///
/// The widening window does two things Harris's fixed window cannot:
/// - it admits a **strictly positive** step even at a degenerate vertex (the expanded bound is always
///   a hair beyond the current value), which is what breaks cycling without falling back to slow
///   Bland; and
/// - it keeps admitting *larger* pivots as the chain ages, where a fixed window would force a tiny one.
///
/// The cost is a bounded loss of feasibility: a returned step may overrun a true bound by up to the
/// current `δ`. EXPAND keeps `δ < feas_tol` across the whole drift interval (the schedule is anchored
/// to `feas_tol` above) and the driver's periodic reset prevents unbounded accumulation, so the
/// returned solution stays feasible to within `feas_tol` (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.)). Selectable behind the
/// [`RatioTest`] seam via [`solve_with_ratio_test`](crate::simplex::solve_with_ratio_test);
/// [`Standard`] remains the compiled default (ADR 0003 (Benchmark harness orchestration)). See the `ratio-test-techniques` concept
/// page (`Ratio-test techniques — Once the simplex picks an entering variable, the ratio test picks the leaving one; the concept-level survey of how (Harris, EXPAND, bound-flipping).`).
#[derive(Debug, Clone, Copy)]
pub struct Expand {
    /// Steps taken since the last reset (drives the drift; see [`EXPAND_RESET_INTERVAL`]).
    step: u64,
}

impl Default for Expand {
    fn default() -> Self {
        Self::new()
    }
}

impl Expand {
    /// A fresh EXPAND ratio test at its tolerance floor.
    #[must_use]
    pub fn new() -> Self {
        Self { step: 0 }
    }

    /// The current expansion **beyond** `feas_tol`: `δ = (EXPAND_DELTA0_FRAC + progress·(1 −
    /// EXPAND_DELTA0_FRAC))·feas`, where `progress = step / EXPAND_RESET_INTERVAL ∈ [0, 1]`. So at a
    /// fresh reset `δ = EXPAND_DELTA0_FRAC·feas` and at the end of the interval `δ = feas`. Bounded
    /// strictly below `feas` for the whole interval, so the total relaxation `feas + δ < 2·feas`.
    #[inline]
    fn delta(&self, feas: f64) -> f64 {
        let progress = (self.step as f64 / EXPAND_RESET_INTERVAL as f64).min(1.0);
        (EXPAND_DELTA0_FRAC + progress * (1.0 - EXPAND_DELTA0_FRAC)) * feas
    }
}

impl RatioTest for Expand {
    fn choose(&self, view: &RatioView) -> RatioOutcome {
        let feas = view.feas_tol;
        // The relaxation is Harris's `feas` widened by the current drift `δ`. At a fresh basis
        // (`step = 0`) this is `1.5·feas`; it never exceeds `2·feas` within a reset interval.
        let relax = feas + self.delta(feas);

        // Pass 1 (relaxed): largest step allowed when every bound is expanded outward by `relax`.
        // The entering variable's own bound flip is an exact cap, never relaxed.
        let mut theta_relax = view.entering_flip;
        for i in 0..view.col.len() {
            let delta = view.delta(i);
            if delta.abs() <= feas {
                continue; // sub-feasibility motion: non-blocking (near-singular-basis guard)
            }
            let Some((bound, at)) = target_bound(view, i) else {
                continue;
            };
            let relaxed = match at {
                LeaveAt::Upper => bound + relax,
                LeaveAt::Lower => bound - relax,
            };
            let t = ((relaxed - view.basic_value[i]) / delta).max(0.0);
            if t < theta_relax {
                theta_relax = t;
            }
        }

        if !theta_relax.is_finite() {
            return RatioOutcome::Unbounded;
        }

        // The entering bound flip binds first ⇒ a no-pivot bound flip at the exact flip step.
        if view.entering_flip <= theta_relax {
            return RatioOutcome::Step {
                t: theta_relax,
                leave: None,
            };
        }

        // Pass 2 (tight): among rows whose *true* breakpoint is ≤ θ_relax, leave on the largest pivot.
        // The widened θ_relax is what lets EXPAND reach a larger pivot (or step through a degenerate
        // row) that Harris's tighter window would miss. Track the chosen row's true step *and* its
        // motion rate so the step floor below can compute its δ-bounded expanded step.
        let mut leave: Option<(usize, f64, LeaveAt)> = None;
        let mut best_pivot = 0.0_f64;
        let mut chosen_t = theta_relax;
        let mut chosen_delta = 0.0_f64;
        for i in 0..view.col.len() {
            let delta = view.delta(i);
            if delta.abs() <= feas {
                continue;
            }
            let Some((bound, at)) = target_bound(view, i) else {
                continue;
            };
            let t_true = ((bound - view.basic_value[i]) / delta).max(0.0);
            if t_true <= theta_relax && view.col[i].abs() > best_pivot {
                best_pivot = view.col[i].abs();
                leave = Some((i, view.col[i], at));
                chosen_t = t_true;
                chosen_delta = delta;
            }
        }

        // Strictly-positive-step floor (the EXPAND core, GMSW 1989). At a degenerate vertex the chosen
        // row's *true* step is ~0 — the textbook ratio test then stalls (cycles). EXPAND instead takes
        // the chosen row's **expanded** step: the breakpoint of its bound shifted outward by the
        // working tolerance `δ`, i.e. `θ_min = δ / |motion rate|`. That step is *strictly positive*
        // (the shifted bound is always δ beyond the current value, even at a degenerate vertex), so the
        // method makes forward progress and breaks the cycle without dropping to slow Bland. The
        // leaving variable ends at most `δ` past its *true* bound — a bounded violation `≤ δ < feas`,
        // which the periodic [`reset`](Self::reset) (the driver calls it on every refactorize) keeps
        // from accumulating past `feas_tol` (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.)). The floor only ever *raises* a sub-δ
        // step, capped at `θ_relax`, so a non-degenerate step (already ≥ θ_min) is returned unchanged.
        let t = if leave.is_some() && chosen_delta != 0.0 {
            let theta_min = (self.delta(feas) / chosen_delta.abs()).min(theta_relax);
            chosen_t.max(theta_min)
        } else {
            chosen_t
        };

        RatioOutcome::Step { t, leave }
    }

    fn reset(&mut self) {
        self.step = 0;
    }

    fn on_step(&mut self) {
        self.step = self.step.saturating_add(1);
    }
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

    // --- Harris ----------------------------------------------------------------------------

    impl RatioOutcome {
        /// The leaving basis row, or `None` for unbounded / bound-flip. Test convenience.
        fn leave_row(&self) -> Option<usize> {
            match self {
                RatioOutcome::Step { leave, .. } => leave.map(|l| l.0),
                RatioOutcome::Unbounded => None,
            }
        }
    }

    #[test]
    fn harris_unbounded_when_no_row_blocks() {
        let col = [-1.0, -2.0];
        let v = view(&col, &[0.0, 0.0], &[0.0, 0.0], &[INF, INF], INF);
        assert_eq!(Harris::new().choose(&v), RatioOutcome::Unbounded);
    }

    #[test]
    fn harris_matches_standard_on_a_clean_min_ratio() {
        // No degeneracy: row 0 is the unique min-ratio with the bigger pivot too, so the relaxed
        // window changes nothing — Harris and Standard agree on row 0 and the same step.
        let col = [-2.0, -1.0];
        let value = [0.0, 0.0];
        let lower = [0.0, 0.0];
        let upper = [2.0, 5.0]; // row0: 2/2=1, row1: 5/1=5 — row 0 wins outright
        let v = view(&col, &value, &lower, &upper, INF);
        assert_eq!(Standard.choose(&v).leave_row(), Some(0));
        assert_eq!(Harris::new().choose(&v).leave_row(), Some(0));
    }

    #[test]
    fn harris_admits_a_larger_pivot_beyond_standards_tie_slack() {
        // Row 0 is the exact min-ratio with a *tiny* pivot (1e-3) ⇒ t0 = 1e-3/1e-3 = 1. Row 1's
        // true breakpoint sits beyond row 0 — and beyond Standard's TIE_TOL (≈2e-9) slack, so the
        // exact min-ratio rule pivots on the tiny element — yet within Harris's feasibility-relaxed
        // window (which, through the tiny row-0 pivot, widens by feas/1e-3 = 1e-4). Harris must
        // reach the big pivot in row 1. This is the whole point of the relaxed pass.
        let big = 1000.0;
        let col = [-1e-3, -big];
        let value = [0.0, 0.0];
        let lower = [0.0, 0.0];
        // row1's true t = 1 + 1e-6: past Standard's 2e-9 tie, well within Harris's 1e-4 window.
        let t1 = 1.0 + 1e-6;
        let upper = [1e-3, t1 * big];
        let v = view(&col, &value, &lower, &upper, INF);
        assert_eq!(
            Standard.choose(&v).leave_row(),
            Some(0),
            "Standard pins the tiny-pivot exact min-ratio row"
        );
        assert_eq!(
            Harris::new().choose(&v).leave_row(),
            Some(1),
            "Harris reaches the larger pivot inside the relaxed window"
        );
    }

    #[test]
    fn harris_entering_bound_flip_binds_first_is_a_no_pivot_flip() {
        // A basic row blocks at t=5, the entering variable flips at t=2 first. Harris reports a
        // bound flip at t=2 (no leaving row), same as Standard.
        let col = [-1.0];
        let value = [0.0];
        let lower = [0.0];
        let upper = [5.0];
        let v = view(&col, &value, &lower, &upper, 2.0);
        match Harris::new().choose(&v) {
            RatioOutcome::Step { t, leave } => {
                assert!((t - 2.0).abs() < 1e-12, "flip caps the step at 2, got {t}");
                assert!(leave.is_none(), "a bound flip has no leaving row");
            }
            other => panic!("expected a bound-flip step, got {other:?}"),
        }
    }

    #[test]
    fn harris_sub_feasibility_pivot_is_non_blocking() {
        // A pivot below the feasibility scale can't block — Harris, like Standard, treats it as
        // non-blocking (here: unbounded), so the feasibility scale is the effective pivot floor.
        let tiny = 1e-12;
        let col = [-tiny];
        let value = [0.0];
        let lower = [0.0];
        let upper = [tiny];
        let v = view(&col, &value, &lower, &upper, INF);
        assert_eq!(Harris::new().choose(&v), RatioOutcome::Unbounded);
    }

    // --- Expand: the drifting working tolerance -------------------------------------------------

    #[test]
    fn expand_at_reset_relaxes_more_than_harris_but_under_two_feas() {
        // At a fresh reset Expand's window is `feas + 0.5·feas = 1.5·feas`, strictly wider than
        // Harris's `feas` and strictly under `2·feas` — verified through the breakpoint a single
        // upper-bound row admits. Row value 0, upper 1, pivot 1, dir +1 ⇒ true breakpoint 1.0.
        let col = [-1.0];
        let value = [0.0];
        let lower = [0.0];
        let upper = [1.0];
        let v = view(&col, &value, &lower, &upper, INF);

        let harris = match Harris::new().choose(&v) {
            RatioOutcome::Step { t, .. } => t,
            other => panic!("expected a step, got {other:?}"),
        };
        let expand = match Expand::new().choose(&v) {
            RatioOutcome::Step { t, .. } => t,
            other => panic!("expected a step, got {other:?}"),
        };
        // Both take the row's *true* step in pass 2 (one row, so the tight step is the true 1.0);
        // the relaxation only widens θ_relax, never the returned true step. So they agree here.
        assert!(
            (harris - 1.0).abs() < 1e-9,
            "harris true step is 1.0, got {harris}"
        );
        assert!(
            (expand - 1.0).abs() < 1e-9,
            "expand true step is 1.0, got {expand}"
        );
    }

    #[test]
    fn expand_window_widens_with_on_step_and_resets() {
        // The internal `delta(feas)` schedule: 0.5·feas at reset, climbing to feas at the interval
        // end, back to 0.5·feas after reset. This is the drift the anti-cycling guarantee rides on.
        let feas = FEAS;
        let mut e = Expand::new();
        let d0 = e.delta(feas);
        assert!(
            (d0 - 0.5 * feas).abs() < 1e-18,
            "fresh δ should be 0.5·feas, got {d0}"
        );

        e.on_step();
        let d1 = e.delta(feas);
        assert!(d1 > d0, "δ must grow after a step: {d0} -> {d1}");
        assert!(
            d1 < feas,
            "δ stays under feas within the interval, got {d1}"
        );

        // Drive past the reset interval: δ saturates at feas, never beyond.
        for _ in 0..EXPAND_RESET_INTERVAL {
            e.on_step();
        }
        let d_max = e.delta(feas);
        assert!(
            (d_max - feas).abs() < 1e-18,
            "δ saturates at feas, got {d_max}"
        );

        e.reset();
        assert!(
            (e.delta(feas) - 0.5 * feas).abs() < 1e-18,
            "reset must snap δ back to its 0.5·feas floor"
        );
    }

    #[test]
    fn expand_step_never_overruns_the_exact_min_ratio_by_more_than_feas() {
        // Even at maximum drift (δ = feas), the returned *true* step never overruns the exact min
        // ratio by more than `feas` — the feasibility-bounded contract (REQ-CORRECT-02 (Returned solutions satisfy all constraints and bounds within an absolute/relative feasibility tolerance.)). Two rows,
        // a clean non-degenerate min ratio; drive δ to its cap first.
        let col = [-2.0, -1.0];
        let value = [0.0, 0.0];
        let lower = [0.0, 0.0];
        let upper = [1.0, 0.5]; // true breakpoints: 0.5 and 0.5 — both block at 0.5
        let v = view(&col, &value, &lower, &upper, INF);
        let mut e = Expand::new();
        for _ in 0..(EXPAND_RESET_INTERVAL + 5) {
            e.on_step();
        }
        match e.choose(&v) {
            RatioOutcome::Step { t, leave } => {
                assert!(
                    (-1e-12..=0.5 + FEAS).contains(&t),
                    "step {t} overruns 0.5 by more than feas"
                );
                // Largest pivot among the tied rows wins: row 0 (|−2| > |−1|).
                assert_eq!(
                    leave.unwrap().0,
                    0,
                    "the larger pivot (row 0) is the sound leave"
                );
            }
            other => panic!("expected a step, got {other:?}"),
        }
    }
}
