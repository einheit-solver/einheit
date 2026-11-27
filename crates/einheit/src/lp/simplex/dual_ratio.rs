//! The **dual ratio test** carved out of the dual driver: the smallest-ratio test
//! with the large-alpha pivot-quality band and the bound-flipping (BFRT) long
//! step, plus the boxed-flip helpers the BFRT drives. Additional `impl Solver` methods, moved
//! verbatim; the dual driver in [`super::dual`] calls the ratio tests through `pub(super)`.
//!
//! The per-CHUZC hot loops here index `alpha`/`d`/`status`/`x`/`lo`/`hi` through the
//! debug-checked [`IndexUnchecked`] accessors — every index is in range by construction (a nonbasic
//! variable id `< ntot`, a basis row `< m`, a pivot-row support entry, a breakpoint slot `< len`),
//! so the release build drops the per-element bounds check while debug/CI keeps the `debug_assert`.

use super::*;

/// Router ceiling: the BFRT takes the lazy-heap path while the consumed-fraction EWMA sits at or
/// below this (the tail-dominated regime, where only a few percent of breakpoints are consumed);
/// above it, one bulk sort is faster (the long-flip regime). Both paths are bit-identical in
/// output, so this only routes cost.
// Router ceiling: the BFRT takes the lazy-heap arm while the consumed-fraction EWMA
// sits at or below this (the tail-dominated regime, measured 1.5–3.4% consumed on the Sprint
// heavies); above it, one bulk sort wins (csched007's ~72%-consumed long-flip regime — its
// heap-always ABBA cell read 1.13). Both arms are bit-identical in output, so this only routes
// wall cost.
const K_BFRT_HEAP_FRAC_MAX: f64 = 0.25;
/// The pre-heap absorption stop's coverage margin ([`DualRatioConfig::absorb_first_group_before_sort`]): the
/// first group's `Σ |α|·width` summed in array order must cover `total_delta` by this relative
/// amount before the stop is decided without the walk, so the walk's own sorted-order sum —
/// which differs from it by at most the reordering error, under `k·ε` ≈ `1e-11` at a hundred
/// thousand non-negative terms — covers it too. Not fitted: a bound on rounding, two orders of
/// magnitude above it. A sum inside the margin (the exact ties of a 0/1 model) runs the walk.
const K_BFRT_G1_ABSORB_MARGIN: f64 = 1e-8;

/// EWMA decay for the consumed-fraction regime estimate (a handful of calls re-learns
/// the regime after a phase change).
const K_BFRT_FRAC_DECAY: f64 = 0.8;
use crate::lp::unchecked::IndexUnchecked;

/// The tie width from which the crossing cap applies
/// (`lp.simplex.method.dual.ratio_test.crossing_cap`): the number of breakpoints inside the default
/// tie band at the smallest ratio. Sixteen is a mechanism constant — a tied-candidate storm is
/// ~100-way, a generic degenerate vertex two- or four-way — and was not tuned.
// The tie width from which the crossing cap applies (`lp.simplex.method.dual.ratio_test.crossing_cap`): the number of
// breakpoints inside the carry's tie band at the smallest ratio. Sixteen is a mechanism
// constant — the tied-candidate storm is ~100-way, a generic degenerate vertex two- or
// four-way — chosen before any suite cell was read and not tuned on one.
pub(super) const CROSSING_CAP_TIE_WIDTH: usize = 16;

/// Below this absolute pivot magnitude the relative small-pivot floor scans the row for its
/// largest entry; at or above it the chosen pivot is accepted without a scan — see
/// `small_pivot_bar`.
pub(crate) const SMALL_PIVOT_SCAN_BAR: f64 = 1e-2;

/// Below this magnitude, in units of its row's largest nonbasic entry when that entry exceeds 1,
/// a chosen pivot is checked against its entering column before it is taken
/// (`unresolved_pivot_bar`). In absolute terms it is the pivot tolerance's top tier: past twenty
/// updates no smaller pivot is admitted at all. Read against the row's scale, it also reaches a
/// pivot that clears the tier only because its row is large.
pub(crate) const UNRESOLVED_PIVOT_SCAN_BAR: f64 = 1e-6;

/// A pivot element at or below this share of its entering column's largest entry is below the
/// column's resolution: `2⁸` machine epsilons, the round-off of the solve that formed the column
/// with a margin for the entries it accumulates.
const PIVOT_RESOLUTION: f64 = 256.0 * f64::EPSILON;

impl<'a> Solver<'a> {
    /// **The dual ratio test's pivot tolerance** (`Ta`): a candidate's `|α_pj|` must exceed it to
    /// bound the step. Escalates with the number of updates since the last refactorize — `1e-9`
    /// under 10, `3e-8` under 20, `1e-6` beyond — because a long eta chain makes the projected row
    /// less trustworthy and a near-zero pivot taken late in it is how a basis goes singular. With
    /// wrong-signed reduced costs entering first at breakpoint 0, a flat guard is not enough: the
    /// ratio-0 group is exactly where tiny pivots collect.
    // **The dual ratio test's pivot tolerance** (HiGHS's candidate-admission step's
    // `Ta`): a candidate's `|α_pj|` must exceed it to bound the step. Escalates with the number
    // of updates since the last refactorize — `1e-9` under 10, `3e-8` under 20, `1e-6` beyond —
    // because a long eta chain makes the projected row less trustworthy and a near-zero pivot
    // taken late in it is how a basis goes singular (dano3mip: `α_pq = −1.02e-7` at update ~180
    // against the carry's flat `1e-7` guard, a singular basis, and a 275 s repair). With
    // wrong-signed reduced costs now entering first at breakpoint 0, the flat guard was no
    // longer enough: the ratio-0 group is exactly where tiny pivots collect.
    fn dual_pivot_tolerance(&self) -> f64 {
        let updates = self.core.basis_fact.eta_count();
        let ta: f64 = if updates < 10 {
            1e-9
        } else if updates < 20 {
            3e-8
        } else {
            1e-6
        };
        // The relative small-pivot floor's retry pass raises the admission floor to the row's
        // relative bar (`0.0` outside a retry — `max` is then the identity).
        ta.max(self.dual.pivot_floor.get())
    }

    /// **The relative small-pivot floor** ([`DualRatioConfig::small_pivot_rel`]): `Some(bar)` when
    /// the ratio test's chosen pivot `q` must be refused — its `|α_pq|` sits at or below
    /// `rel · max_j |α_pj|` over the row's nonbasic entries — else `None`. A refusal is counted;
    /// the caller re-runs its pass with the admission floor raised to `bar`, which excludes every
    /// candidate the floor refuses in one go, so the retry's pick clears the bar by construction
    /// (or the row has no entering).
    ///
    /// **Lazy, so the hot path pays nothing.** The row's largest entry is scanned only when the
    /// chosen pivot is below [`SMALL_PIVOT_SCAN_BAR`] (`1e-2`): a larger pivot could be refused
    /// only by a row whose largest entry exceeds `1e-2 / rel = 1e7`, which no scaled model's
    /// pivotal row reaches outside the very ray regime whose pivots are tiny anyway. So a
    /// healthy pivot costs one compare per ratio test — no per-candidate accumulation — and the
    /// O(support) scan runs once per rare event. The scale is the whole row's largest nonbasic
    /// entry, not the largest *eligible* one (fixed entries included — the packed row's own
    /// scale): a row whose only eligible entries are numerical dust beside genuine wrong-signed
    /// entries is exactly the unbounded-ray row this exists for.
    #[inline]
    pub(super) fn small_pivot_bar(&self, q: Option<usize>, alpha: &[f64]) -> Option<f64> {
        let q = q?;
        // The last-resort relaxation: once the dual has decided the floor is what is standing
        // between it and an answer, every pivot is admissible for the rest of the solve
        // (`DualSimplex::small_pivot_relaxed`). A plain `Cell` read on an already-cold path.
        if self.dual.small_pivot_relaxed.get() {
            return None;
        }
        let rel = self.core.opts.dual.ratio.small_pivot_rel?;
        let pivot = alpha.iget(q).abs();
        if pivot >= SMALL_PIVOT_SCAN_BAR {
            return None;
        }
        self.small_pivot_scan(q, pivot, rel, alpha)
    }

    /// The pivotal row's largest nonbasic `|α_pj|`, over the live support when the projection
    /// left it sparse (off-support entries are exactly 0).
    fn nonbasic_row_max(&self, alpha: &[f64]) -> f64 {
        let nonbasic_mag = |j: usize| -> f64 {
            if let VarStatus::Nonbasic(_) = self.core.status.iget(j) {
                alpha.iget(j).abs()
            } else {
                0.0
            }
        };
        let sparse_alpha =
            !self.core.alpha_dense && self.core.alpha_touched.len() * 4 <= self.core.ntot;
        if sparse_alpha {
            self.core
                .alpha_touched
                .iter()
                .fold(0.0_f64, |m, &j| m.max(nonbasic_mag(j as usize)))
        } else {
            (0..self.core.ntot).fold(0.0_f64, |m, j| m.max(nonbasic_mag(j)))
        }
    }

    /// The scale [`unresolved_pivot_bar`](Self::unresolved_pivot_bar) reads a pivot of
    /// `|α_pq|` against: its row's largest nonbasic entry when the pivot is at or above
    /// [`UNRESOLVED_PIVOT_SCAN_BAR`] and under [`SMALL_PIVOT_SCAN_BAR`], where only a row larger
    /// than 1 can make it small; 1 otherwise, so a healthy pivot costs one compare and no scan.
    #[inline]
    pub(super) fn unresolved_scan_scale(&self, alpha_q: f64, alpha: &[f64]) -> f64 {
        let pivot = alpha_q.abs();
        if !(UNRESOLVED_PIVOT_SCAN_BAR..SMALL_PIVOT_SCAN_BAR).contains(&pivot)
            || !self.core.opts.dual.ratio.unresolved_pivot
        {
            return 1.0;
        }
        self.nonbasic_row_max(alpha)
    }

    /// The rare half of [`small_pivot_bar`](Self::small_pivot_bar): the row scan and the
    /// refusal. Cold and out of line so the hot compare above is all the loop carries.
    #[cold]
    #[inline(never)]
    #[cfg_attr(not(feature = "iter-profile"), allow(unused_variables))] // `q` names the trace line
    fn small_pivot_scan(&self, q: usize, pivot: f64, rel: f64, alpha: &[f64]) -> Option<f64> {
        // The row's largest nonbasic |α_pj|, over the live support when the projection left it
        // sparse (off-support entries are exactly 0).
        let row_max = self.nonbasic_row_max(alpha);
        let bar = rel * row_max;
        if pivot > bar {
            return None;
        }
        self.dual
            .small_pivot_rejects
            .set(self.dual.small_pivot_rejects.get() + 1);
        #[cfg(feature = "iter-profile")]
        {
            use std::sync::OnceLock;
            static ON: OnceLock<bool> = OnceLock::new();
            if *ON.get_or_init(|| std::env::var_os("EINHEIT_ITER_TRACE").is_some()) {
                eprintln!(
                    "small.pivot.reject iter={} q={q} alpha={:.3e} row_max={row_max:.3e} bar={bar:.3e}",
                    self.core.iters,
                    alpha.iget(q),
                );
            }
        }
        Some(bar)
    }

    /// **A pivot below the resolution of its entering column**
    /// ([`DualRatioConfig::unresolved_pivot`]): `Some(bar)` when the chosen pivot
    /// `(p, q)` must be refused because the entering column's FTRAN image holds an entry
    /// `1 / PIVOT_RESOLUTION` times its pivot element or larger. Such a pivot element has no
    /// correct digit: the solve that produced it resolves the column to about machine epsilon
    /// times its largest entry. The caller re-runs its ratio test with the admission floor raised
    /// to `bar`, the refused pivot's row reading, as for the relative floor.
    ///
    /// Only a pivot under [`UNRESOLVED_PIVOT_SCAN_BAR`] times `row_scale` is checked
    /// (`row_scale` from [`unresolved_scan_scale`](Self::unresolved_scan_scale), at least 1), so a
    /// healthy pivot costs one compare and the extra FTRAN runs on pivots that are small in
    /// absolute terms or against their row. A pivot that clears the absolute bar only because its
    /// row is large is read too: after an earlier tiny pivot left the basis nearly singular, one
    /// such pivot of `1.3e-6` by its row came out `5.7e-6`, of the opposite sign, by a column
    /// whose largest entry was `1.1e9`.
    #[inline]
    pub(super) fn unresolved_pivot_bar(
        &mut self,
        p: usize,
        q: usize,
        alpha_q: f64,
        row_scale: f64,
    ) -> Option<f64> {
        if alpha_q.abs() >= UNRESOLVED_PIVOT_SCAN_BAR * row_scale.max(1.0)
            || !self.core.opts.dual.ratio.unresolved_pivot
        {
            return None;
        }
        self.unresolved_pivot_scan(p, q, alpha_q.abs())
    }

    /// The rare half of [`unresolved_pivot_bar`](Self::unresolved_pivot_bar): the FTRAN and the
    /// refusal.
    #[cold]
    #[inline(never)]
    fn unresolved_pivot_scan(&mut self, p: usize, q: usize, pivot: f64) -> Option<f64> {
        let col = self.core.ftran_col(q);
        self.core.charge(self.core.m); // the max over the column
        let scale = col.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let unresolved = col[p].abs() <= PIVOT_RESOLUTION * scale;
        self.core.recycle_col(col);
        if !unresolved {
            return None;
        }
        self.dual.unresolved_pivot_rejects += 1;
        Some(pivot)
    }

    /// The relative floor's **retry pass** for the standard test: re-run
    /// [`dual_ratio_test`](Self::dual_ratio_test) with the admission floor raised to `bar`, then
    /// lower it again. Cold and out of line — it runs once per refusal, never on the healthy path,
    /// and keeping it out of the loop body leaves the ratio test's own codegen untouched.
    #[cold]
    #[inline(never)]
    pub(super) fn dual_ratio_test_retry(
        &self,
        bar: f64,
        leave_at: NonbasicAt,
        delta_p: f64,
        alpha: &[f64],
        d: &[f64],
    ) -> Option<(usize, f64, f64)> {
        self.dual.pivot_floor.set(bar);
        let retry = self.dual_ratio_test(leave_at, delta_p, alpha, d);
        self.dual.pivot_floor.set(0.0);
        retry
    }

    /// The relative floor's **retry pass** for the BFRT — the same shape as
    /// [`dual_ratio_test_retry`](Self::dual_ratio_test_retry) over
    /// [`dual_ratio_test_bfrt`](Self::dual_ratio_test_bfrt).
    #[cold]
    #[inline(never)]
    pub(super) fn dual_ratio_test_bfrt_retry(
        &self,
        bar: f64,
        leave_at: NonbasicAt,
        delta_p: f64,
        alpha: &[f64],
        d: &[f64],
    ) -> Option<(usize, Vec<(usize, NonbasicAt)>)> {
        self.dual.pivot_floor.set(bar);
        let retry = self.dual_ratio_test_bfrt(leave_at, delta_p, alpha, d);
        self.dual.pivot_floor.set(0.0);
        retry
    }

    /// The **dual ratio test** (spine): given the bound the leaving variable snaps to, the
    /// signed primal infeasibility `delta_p = bound_p − x_p`, the leaving row's pivotal row `α_pj`,
    /// and the reduced costs `d̄_j`, choose the entering variable `q` that bounds the dual step while
    /// keeping every reduced cost valid-signed (dual feasibility).
    ///
    /// **Eligibility & sign (bounded-variable dual).** As the leaving variable is driven to its
    /// violated bound the dual step `θ_D ≥ 0` grows; each nonbasic `d̄_j` moves by `−θ_D·s·α_pj`,
    /// where `s = +1` if `p` leaves **at its lower bound** (it was below, must rise) and `s = −1` if at
    /// its **upper** (was above, must fall). A nonbasic `j` is **eligible** iff that motion drives its
    /// reduced cost toward (not away from) the zero that would break dual feasibility:
    /// - `j` at its **lower** bound (`d̄_j ≥ 0`) is eligible iff `s·α_pj < 0` (so `d̄_j` falls to 0);
    /// - `j` at its **upper** bound (`d̄_j ≤ 0`) is eligible iff `s·α_pj > 0` (so `d̄_j` rises to 0);
    /// - a **free** nonbasic (`d̄_j = 0`) is immediately blocking — its ratio is 0 (it would go
    ///   infeasible at once), so it enters first if present.
    ///
    /// The entering `q` is the eligible `j` with the **smallest ratio** `|d̄_j / α_pj|` — the first
    /// reduced cost to reach 0. Among ties we keep the **largest |α_pj|** (the stable pivot, mirroring
    /// the primal [`Standard`] tiebreak). The returned `(q, dir, t)` is the entering variable, its
    /// primal direction, and the primal step `t = |delta_p / α_pq|` that snaps `x_p` exactly onto its
    /// bound. `None` ⇒ no eligible column ⇒ dual unbounded ⇒ primal infeasible.
    ///
    /// **:** `alpha` must be the pivot row [`project_pivot_row`](SimplexCore::project_pivot_row) just
    /// filled — when the sparse scatter produced it (`alpha_dense == false`) the scan walks only the
    /// recorded `alpha_touched` support instead of all `ntot` entries, bit-identically (see the
    /// branch comment in the body; the same gating the reduced-cost update uses).
    pub(super) fn dual_ratio_test(
        &self,
        leave_at: NonbasicAt,
        delta_p: f64,
        alpha: &[f64],
        d: &[f64],
    ) -> Option<(usize, f64, f64)> {
        let feas = self.core.opts.feasibility_tol;
        let pivot_tol = self.dual_pivot_tolerance();
        let dual_tol = self.core.opts.optimality_tol;
        // s: the sign the dual step applies through the pivotal row (see the doc above).
        let s = match leave_at {
            NonbasicAt::Lower => 1.0,
            NonbasicAt::Upper => -1.0,
            NonbasicAt::Zero => unreachable!("a leaving basic snaps to a finite bound, never Zero"),
        };

        // Under Bland anti-cycling, break ratio ties by **lowest column index** (the first `j`
        // reaching the minimum ratio), not by largest pivot — the entering half of the dual Bland rule
        // that, with the lowest-index leaving row, guarantees termination.
        let bland = self.dual_bland_active();

        // large-alpha: a wider Harris pivot-quality band, off the Bland path (Bland's lowest-index
        // rule must stand). Two passes over the same candidate set — find `t_min`/`maxα`, then enter the
        // largest-pivot candidate within the relative band `τ·(1+t_min)` that clears the stable-pivot
        // floor `min(0.1·maxα, 1)`. Falls through to the exact single-pass test when no such candidate
        // beats the plain minimum (so it never *weakens* the pick).
        if let Some(tau) = self.core.opts.dual.ratio.pivot_growth
            && !bland
            && let Some(q) = self.dual_choose_entering_large_alpha(s, alpha, d, tau)
        {
            let signed = delta_p / -alpha.iget(q);
            let dir = if signed >= 0.0 { 1.0 } else { -1.0 };
            return Some((q, dir, signed.abs()));
        }

        let mut best: Option<(usize, f64, f64, f64)> = None; // (j, ratio, |α_pj|, margin)
        // The crossing cap is a BFRT-collect form (it needs the breakpoint list to read the tie's
        // width); the standard test runs the carry's full-tolerance windows whatever the flag.
        let crossing_cap = false;
        let screens_fixed = self.dual.caps.screens_fixed;
        let mut clamps = 0u64;
        // when the sparse scatter filled `alpha`, its live support is exactly
        // `alpha_touched` — off-support entries are exactly `0.0` (the invariant the
        // reduced-cost update relies on) and the `|a| ≤ feas` guard would skip them anyway, so
        // the candidate set is unchanged. `alpha_touched` ascends in `j` (the scatter is sorted
        // by `(j, rank)` key), so the incumbent-keeping tiebreaks — largest-pivot and the Bland
        // lowest-index rule — resolve identically to the full ascending sweep:
        // bit-identical entering choice, O(|support|) instead of O(ntot).
        //
        // The dense sweep stays valid for ANY `alpha` (zeros are guard-skipped), so the walk is
        // gated on the RESULT support actually being sparse: ρ's support can pass the projection's
        // `DENSITY_DEN` switch while fanning out to a fat `alpha_touched` (degen3: ~half of ntot),
        // where the walk's indirection loses to the branch-predictable sweep (~+1% measured).
        // `4` (≤ 25% support) mirrors the projection's density-switch spirit. Pure perf gate —
        // both sides are bit-identical.
        let sparse_alpha =
            !self.core.alpha_dense && self.core.alpha_touched.len() * 4 <= self.core.ntot;
        if sparse_alpha {
            for &j in &self.core.alpha_touched {
                let j = j as usize;
                dual_consider_entering(
                    &self.core.status,
                    &self.core.lo,
                    &self.core.hi,
                    d,
                    feas,
                    pivot_tol,
                    dual_tol,
                    s,
                    bland,
                    j,
                    alpha.iget(j),
                    screens_fixed,
                    crossing_cap,
                    &mut clamps,
                    &mut best,
                );
            }
        } else {
            // Dense pivot row (or fat scatter support): sweep all ntot.
            for (j, &a) in alpha.iter().enumerate() {
                dual_consider_entering(
                    &self.core.status,
                    &self.core.lo,
                    &self.core.hi,
                    d,
                    feas,
                    pivot_tol,
                    dual_tol,
                    s,
                    bland,
                    j,
                    a,
                    screens_fixed,
                    crossing_cap,
                    &mut clamps,
                    &mut best,
                );
            }
        }

        self.dual
            .crossing_cap_clamps
            .set(self.dual.crossing_cap_clamps.get() + clamps);
        let (q, _ratio, _pivot, _margin) = best?;
        // Primal step: x_p must move by delta_p, and x_B[p] changes by −dir·α_pq·t under a step of
        // length t in direction dir of the entering variable. So dir·t = delta_p / (−α_pq); split
        // into a non-negative length and a sign.
        let signed = delta_p / -alpha.iget(q);
        let dir = if signed >= 0.0 { 1.0 } else { -1.0 };
        let t = signed.abs();
        Some((q, dir, t))
    }

    /// **large-alpha entering selection — HiGHS's Harris pivot-quality pass.** Returns the entering
    /// `q` chosen by the *relaxed* rule, or `None` to defer to the exact smallest-ratio test (no candidate
    /// improves on it). Two passes over the eligible nonbasics in the pivotal row (same eligibility/sign
    /// as [`dual_consider_entering`]):
    ///
    /// 1. **Find `t_min` and `maxα`** — the global minimum breakpoint ratio and the largest pivot
    ///    magnitude among eligible candidates.
    /// 2. **Pick the largest pivot inside the Harris band.** Among candidates whose ratio is within
    ///    `tau·(1 + t_min)` of `t_min` (a *bounded* dual-infeasibility, Harris's relaxation), enter
    ///    the one with the largest `|α_pj|` **provided** it clears the stable-pivot floor
    ///    `min(0.1·maxα, 1)`. A near-zero pivot is never chosen even if it has the smallest ratio —
    ///    exactly the trade this option exists to make on degenerate rows.
    ///
    /// Returns `None` when the band's best pivot is the same column the exact test would pick (the
    /// floor admits nothing larger), so the relaxation is a strict *option*, never a regression:
    /// the caller keeps its exact path and the result is bit-identical when the band finds no
    /// better pivot.
    // 2. **Pick the largest pivot inside the Harris band.** Among candidates whose ratio is within
    //    `tau·(1 + t_min)` of `t_min` (a *bounded* dual-infeasibility, Harris's relaxation), enter the
    //    one with the largest `|α_pj|` **provided** it clears the stable-pivot floor `min(0.1·maxα, 1)`
    //    (the same stability floor HiGHS applies in its own Harris band). A near-zero pivot is never chosen even if it has the smallest
    //    ratio — exactly the trade the lever exists to make on degenerate rows.
    //
    // Returns `None` when the band's best pivot is the same column the exact test would pick (the floor
    // admits nothing larger), so the relaxation is a strict *option*, never a regression: the caller
    // keeps its exact path and the result is bit-identical when the lever finds no better pivot.
    fn dual_choose_entering_large_alpha(
        &self,
        s: f64,
        alpha: &[f64],
        d: &[f64],
        tau: f64,
    ) -> Option<usize> {
        let pivot_tol = self.dual_pivot_tolerance();
        let dual_tol = self.core.opts.optimality_tol;
        // Pass 1: collect eligible candidates `(j, ratio, |α|)`, tracking `t_min` and `maxα`.
        let mut cands: Vec<(usize, f64, f64)> = Vec::new();
        let mut t_min = f64::INFINITY;
        let mut max_alpha = 0.0_f64;
        let mut push = |j: usize, a: f64| {
            let VarStatus::Nonbasic(at) = self.core.status.iget(j) else {
                return;
            };
            if a.abs() <= pivot_tol {
                return;
            }
            let sa = s * a;
            let eligible = match at {
                NonbasicAt::Lower => sa < 0.0,
                NonbasicAt::Upper => sa > 0.0,
                NonbasicAt::Zero => true,
            };
            if !eligible {
                return;
            }
            let ratio = dual_breakpoint_ratio(at, d.iget(j), sa, dual_tol);
            let pivot = a.abs();
            t_min = t_min.min(ratio);
            max_alpha = max_alpha.max(pivot);
            cands.push((j, ratio, pivot));
        };
        let sparse_alpha =
            !self.core.alpha_dense && self.core.alpha_touched.len() * 4 <= self.core.ntot;
        if sparse_alpha {
            for &j in &self.core.alpha_touched {
                push(j as usize, alpha.iget(j as usize));
            }
        } else {
            for (j, &a) in alpha.iter().enumerate() {
                push(j, a);
            }
        }
        if cands.is_empty() {
            return None; // no eligible entering — caller's single pass returns the same `None`
        }

        // Pass 2: the stable-pivot floor and the Harris band off `t_min`.
        let floor = (0.1 * max_alpha).min(1.0);
        let band = t_min + tau * (1.0 + t_min);
        // Among candidates in the band whose pivot clears the floor, take the largest pivot (lowest
        // index breaks an exact pivot tie, for determinism). If none clears the floor, defer.
        let mut best: Option<(usize, f64)> = None; // (j, |α|)
        for &(j, ratio, pivot) in &cands {
            if ratio <= band && pivot >= floor {
                match best {
                    Some((_, bp)) if pivot <= bp => {}
                    _ => best = Some((j, pivot)),
                }
            }
        }
        best.map(|(j, _)| j)
    }

    /// **bound-flipping ratio test (BFRT) — the dual long step.** The drop-in replacement for
    /// [`dual_ratio_test`](Self::dual_ratio_test) when [`DualRatioConfig::bound_flip`] is on. Same inputs;
    /// returns the entering `(q, dir, t)` **plus a flip set** `(j, new_side)` of *boxed* nonbasics to
    /// move to their opposite bound. On a non-boxed instance the flip set is always empty and the
    /// returned entering variable is **identical** to the standard test (BFRT degrades to it exactly),
    /// so this is inert on `degen3`/`25fv47`.
    ///
    /// **The algorithm (Maros/Koberstein; HiGHS's final ratio-test pass).** The standard test stops
    /// at the **smallest** breakpoint `t_j = |d̄_j / (s·α_pj)|` — the first nonbasic whose reduced cost
    /// would hit zero. BFRT walks the breakpoints **smallest-first** and, at each **boxed** nonbasic,
    /// **flips it** to its opposite bound instead of stopping: the flip is a primal-value jump of
    /// `±width_j` that absorbs `|α_pj|·width_j` of the leaving variable's required primal motion
    /// `|delta_p|`, *and* lets the dual step keep growing (the flipped variable is dual-feasible again on
    /// its new side). Accumulate that absorbed motion over the flipped boxed vars until it would cover
    /// `|delta_p|`; the breakpoint at which coverage is reached is the genuine **entering** variable (it
    /// does *not* flip — it enters the basis), and every boxed var crossed strictly before it flips.
    ///
    /// A **non-boxed** breakpoint (free or one-sided: no finite opposite bound) **cannot flip**, so the
    /// step stops there — that variable enters. This is exactly why the reach is the boxed fraction.
    ///
    /// **Stability.** Within the final (stopping) breakpoint the entering variable is chosen by **largest
    /// `|α_pj|`** (the dual analog of our Markowitz largest-pivot tiebreak); a near-zero pivot is skipped
    /// by the same `|α| ≤ feas` guard as the standard test. Under Bland the long step is disabled (we
    /// fall back to the single smallest-ratio pivot) so the lowest-index anti-cycling guarantee holds.
    ///
    /// Returns `(q, flip_set)` — the entering variable and the boxed nonbasics to flip — or `None`
    /// exactly when the standard test would (no eligible entering variable — the dual no-entering signal
    /// the safeguard handles). The caller applies the flips, refreshes `x_B`, then computes the
    /// pivot's `(dir, t)` from the **residual** leaving-row motion (the flips have already absorbed part
    /// of `delta_p`), so the step length is never taken against the pre-flip `delta_p`.
    pub(super) fn dual_ratio_test_bfrt(
        &self,
        leave_at: NonbasicAt,
        delta_p: f64,
        alpha: &[f64],
        d: &[f64],
    ) -> Option<(usize, Vec<(usize, NonbasicAt)>)> {
        let feas = self.core.opts.feasibility_tol;
        let pivot_tol = self.dual_pivot_tolerance();
        let dual_tol = self.core.opts.optimality_tol;
        let s = match leave_at {
            NonbasicAt::Lower => 1.0,
            NonbasicAt::Upper => -1.0,
            NonbasicAt::Zero => unreachable!("a leaving basic snaps to a finite bound, never Zero"),
        };

        // Bland disables the long step: a single smallest-ratio pivot (lowest-index tiebreak) is what
        // guarantees termination. Reuse the standard test verbatim — no flips.
        if self.dual_bland_active() {
            let (q, _dir, _t) = self.dual_ratio_test(leave_at, delta_p, alpha, d)?;
            return Some((q, Vec::new()));
        }

        // 1. Collect every eligible breakpoint `(j, ratio, |α|)` in the pivotal row — same eligibility
        //    and sign rules as `dual_consider_entering`, but we keep ALL of them (not just the min) to
        //    walk smallest-first. `total_delta = |delta_p|` is the leaving variable's full primal motion
        //    the flips + final pivot must jointly absorb.
        #[cfg(feature = "iter-profile")]
        let ip_t0 = std::time::Instant::now();
        let total_delta = delta_p.abs();
        let mut breakpoints: Vec<(usize, f64, f64)> = Vec::new(); // (j, ratio, |α_pj|)
        // the standard test's incumbent, maintained inline over the identical candidate
        // walk (same guards, same ascending-`j` order, same ratio/pivot expressions), so the
        // empty-flip deferral below returns it in O(1) instead of re-scanning the row — the
        // fallback re-test measured 9.6% of csched007's wall on 85% of its pivots.
        // The take-rule is `dual_consider_entering`'s with `bland`
        // hard-false: BFRT already early-returned to the standard test under Bland above, so
        // this closure never runs there.
        let mut std_best: Option<(usize, f64, f64, f64)> = None; // (j, ratio, |α_pj|, margin)
        let crossing_cap = self.core.opts.dual.ratio.crossing_cap;
        let mut clamps = 0u64;
        // walk-skip: the smallest collected ratio — the walk's first-group anchor,
        // tracked here so the pre-walk band check below needs no sort. Same bits as the sorted
        // head (ratios are `.abs()`-nonnegative, so `<` and `total_cmp` agree).
        let mut t_min = f64::INFINITY;
        // fixed for the solve; read once here rather than through `self` per candidate.
        let screens_fixed = self.dual.caps.screens_fixed;
        let mut collect = |j: usize, a: f64| {
            // The pivot-tolerance test reads the row already in hand and refuses most of a dense
            // row's entries, so it runs before the status gather; both only return, so the order
            // changes no candidate.
            if a.abs() <= pivot_tol {
                return; // below the pivot tolerance (near-singular guard, `Ta`)
            }
            let VarStatus::Nonbasic(at) = self.core.status.iget(j) else {
                return;
            };
            // census (feature `stats`): the pivot row's usable nonbasic support, and how much
            // of it is FIXED. Counted BEFORE the screen deliberately, so the census still reports the
            // population that was *present* even when the screen refuses it. That ordering is what
            // makes the firing observable work: screen ON reads `bfrt_scanned_fixed > 0` (fixed
            // candidates were there) with `bfrt_bp_fixed == 0` (none admitted), which no vacuous
            // fixture can fake. The `lo == hi` read is per-candidate scan work, so the whole scan
            // sits inside the gate, not merely the increment.
            #[cfg(feature = "stats")]
            {
                self.dual
                    .bfrt_scanned_total
                    .set(self.dual.bfrt_scanned_total.get() + 1);
                if self.core.lo.iget(j) == self.core.hi.iget(j) {
                    self.dual
                        .bfrt_scanned_fixed
                        .set(self.dual.bfrt_scanned_fixed.get() + 1);
                }
            }
            let sa = s * a;
            let eligible = match at {
                NonbasicAt::Lower => sa < 0.0,
                NonbasicAt::Upper => sa > 0.0,
                NonbasicAt::Zero => true,
            };
            if !eligible {
                return;
            }
            // movability screen: a FIXED nonbasic (`lo == hi`) cannot move, so it imposes no
            // dual sign condition — its reduced cost may take any sign at optimality — and the ratio
            // it would contribute bounds the step against a wall that is not there. The flag is
            // fixed for the solve, so the branch is perfectly predicted. It runs after the sign
            // test, which needs no bound read and refuses about half the row; both only return.
            if screens_fixed && self.core.lo.iget(j) == self.core.hi.iget(j) {
                return;
            }
            let ratio = dual_breakpoint_ratio(at, d.iget(j), sa, dual_tol);
            let pivot = a.abs();
            // the carry's full-tolerance crossing allowance; the cap re-budgets it in a second
            // pass over the collected list when the tie turns out to be wide (below).
            let margin = feas;
            let take = match std_best {
                None => true,
                Some((_, best_ratio, best_pivot, best_margin)) => dual_tie_take(
                    ratio,
                    pivot,
                    margin,
                    best_ratio,
                    best_pivot,
                    best_margin,
                    feas,
                    true,
                ),
            };
            if take {
                std_best = Some((j, ratio, pivot, margin));
            }
            if ratio < t_min {
                t_min = ratio;
            }
            // census (feature `stats`): this candidate was ADMITTED to the list. If it is
            // fixed, HiGHS's fixed-variable exclusion would have kept it out entirely.
            #[cfg(feature = "stats")]
            if self.core.lo.iget(j) == self.core.hi.iget(j) {
                self.dual
                    .bfrt_bp_fixed
                    .set(self.dual.bfrt_bp_fixed.get() + 1);
                // Split structural from logical: `j >= n` is a row's slack, so a fixed one is an
                // equality row. The remainder are fixed STRUCTURAL columns (`FX` bounds, or fixes
                // presolve propagated) — a second population the equality-row census cannot see, and
                // the reason 80bau3b reads a non-zero share despite having no equality rows at all.
                if j >= self.core.n {
                    self.dual
                        .bfrt_bp_fixed_logical
                        .set(self.dual.bfrt_bp_fixed_logical.get() + 1);
                }
            }
            breakpoints.push((j, ratio, pivot));
        };
        let sparse_alpha =
            !self.core.alpha_dense && self.core.alpha_touched.len() * 4 <= self.core.ntot;
        // probe: the arm and its trip count, recorded before the walk so an early exit
        // inside `collect` cannot under-report what the loop was asked to visit.
        #[cfg(feature = "iter-profile")]
        {
            let (arm, visited) = if sparse_alpha {
                (&self.dual.collect_sparse_arm, self.core.alpha_touched.len())
            } else {
                (&self.dual.collect_dense_arm, self.core.ntot)
            };
            arm.set(arm.get() + 1);
            self.dual
                .collect_visited
                .set(self.dual.collect_visited.get() + visited as u64);
        }
        if sparse_alpha {
            for &j in &self.core.alpha_touched {
                let j = j as usize;
                collect(j, alpha.iget(j));
            }
        } else {
            for (j, &a) in alpha.iter().enumerate() {
                collect(j, a);
            }
        }
        #[cfg(feature = "iter-profile")]
        self.dual
            .ip_collect_nanos
            .set(self.dual.ip_collect_nanos.get() + ip_t0.elapsed().as_nanos() as u64);
        #[cfg(feature = "iter-profile")]
        let ip_t1 = std::time::Instant::now();
        // census (feature `stats`): did a FIXED variable take the minimum ratio? `std_best` is
        // the standard test's incumbent — the smallest-ratio pick with the largest-pivot tiebreak — so
        // this is exactly the case where the spurious wall bound the dual step and changed the
        // entering choice. Share measures wasted list length; this measures behaviour.
        #[cfg(feature = "stats")]
        if let Some((jb, _, _, _)) = std_best
            && self.core.lo.iget(jb) == self.core.hi.iget(jb)
        {
            self.dual
                .bfrt_fixed_won
                .set(self.dual.bfrt_fixed_won.get() + 1);
            if jb >= self.core.n {
                self.dual
                    .bfrt_fixed_won_logical
                    .set(self.dual.bfrt_fixed_won_logical.get() + 1);
            }
        }
        if breakpoints.is_empty() {
            return None; // no eligible entering — the dual no-entering signal
        }
        // The crossing cap, on WIDE ties only: count the breakpoints inside the carry's
        // tie band at the smallest ratio; a tie of `CROSSING_CAP_TIE_WIDTH` or more is the
        // tied-candidate storm's kind (neos-957323's child: ~100-way), where a passed candidate's
        // crossing accumulates across the tie past the perturbation. There the standard incumbent
        // is recomputed over the collected list — `j` ascending, so the carry's tie-breaks hold —
        // with each candidate budgeted by what remains of its tolerance after the distance it has
        // already crossed. A narrower tie keeps the carry's incumbent: the unconditional cap cost
        // the all-degenerate Mészáros `gen` problems pivots and a looser final dual, because it
        // traded the larger-pivot incumbent for a smaller-pivot candidate on two- and four-way ties
        // where nothing accumulates.
        if crossing_cap {
            let band = t_min + feas * (1.0 + t_min);
            let width = breakpoints.iter().filter(|&&(_, r, _)| r <= band).count();
            if width >= CROSSING_CAP_TIE_WIDTH {
                self.dual
                    .crossing_cap_wide_ties
                    .set(self.dual.crossing_cap_wide_ties.get() + 1);
                let mut capped: Option<(usize, f64, f64, f64)> = None;
                for &(j, ratio, pivot) in &breakpoints {
                    let VarStatus::Nonbasic(at) = self.core.status.iget(j) else {
                        continue;
                    };
                    let margin = dual_crossing_margin(
                        dual_sign_distance(at, d.iget(j)),
                        feas,
                        true,
                        &mut clamps,
                    );
                    let take = match capped {
                        None => true,
                        Some((_, best_ratio, best_pivot, best_margin)) => {
                            // The budget DOES override the carry's largest-pivot preference,
                            // on purpose: measured 2026-09-02, a form that respected it
                            // (reduced margins only against a no-larger pivot) left gen4
                            // bit-identical to the carry AND left the storm standing (149k →
                            // 132k pivots) — the prize and the harm are one mechanism.
                            dual_tie_take(
                                ratio,
                                pivot,
                                margin,
                                best_ratio,
                                best_pivot,
                                best_margin,
                                feas,
                                true,
                            )
                        }
                    };
                    if take {
                        capped = Some((j, ratio, pivot, margin));
                    }
                }
                std_best = capped;
            }
        }
        self.dual
            .crossing_cap_clamps
            .set(self.dual.crossing_cap_clamps.get() + clamps);
        // probe (feature `stats`): total vs consumed sizes the lazy order's removed tail
        // (the probe that motivated the heap form below). Compiles out of release.
        #[cfg(feature = "stats")]
        {
            self.dual.bfrt_calls.set(self.dual.bfrt_calls.get() + 1);
            self.dual
                .bfrt_bp_total
                .set(self.dual.bfrt_bp_total.get() + breakpoints.len() as u64);
        }

        // **HiGHS-band counterfactual (measurement only).** Replay HiGHS's group-0 band on this
        // very breakpoint list, so the flip-step count ratio can be attributed to the band shape
        // rather than guessed at. HiGHS's own candidate-admission step sets
        // `work_theta = minⱼ (|d̄ⱼ| + Td)/|αⱼ|` and admits
        // `{j : rⱼ ≤ work_theta}` into group 0; if that group alone already carries the leaving
        // variable's whole primal motion — or holds a non-boxed member, whose range is unbounded
        // and so forces the same break — HiGHS's own long-step selection ends with a
        // single group and an EMPTY flip range. The scan is O(k) and compiles out with the feature.
        #[cfg(feature = "iter-profile")]
        let (hb_g0_stop, hb_g0_nonboxed, hb_g0_size, ours_g0_size) = {
            let mut work_theta = f64::INFINITY;
            for &(_, r, ap) in &breakpoints {
                let relaxed = r + feas / ap;
                if relaxed < work_theta {
                    work_theta = relaxed;
                }
            }
            let ours_bound = t_min + feas * (1.0 + t_min);
            let (mut hb_size, mut ours_size) = (0u64, 0u64);
            let mut hb_absorb = 0.0_f64;
            let mut hb_nonboxed = false;
            for &(j, r, ap) in &breakpoints {
                if r <= ours_bound {
                    ours_size += 1;
                }
                if r <= work_theta {
                    hb_size += 1;
                    if self.boxed_flip_side(j).is_none() {
                        hb_nonboxed = true;
                        hb_absorb = f64::INFINITY;
                    } else {
                        hb_absorb += ap * self.box_width(j);
                    }
                }
            }
            (
                hb_nonboxed || hb_absorb >= total_delta,
                hb_nonboxed,
                hb_size,
                ours_size,
            )
        };

        // 2. Walk breakpoints smallest-ratio first. The probe measured a 96.6–98.5%
        //    sorted-but-unconsumed tail on the tail-dominated heavies (~3–8 of ~90–260 consumed
        //    per pivot), so the full sort is replaced by a **lazy partial order**: heapify O(k),
        //    pop exactly what the walk and its band lookahead need. The heap's total key —
        //    ratio by `total_cmp`, ties by index — reproduces the retired stable sort's order
        //    bit-for-bit (collection ascends `j`), so the walk below sees the identical prefix
        //    and every pick is byte-identical (the refactor-gate class). An exhausted
        //    walk (csched007's long flip runs) pops everything — the sort's cost, no worse.
        // router: both arms produce the bit-identical ascending order (the debug
        // differential below proves the heap arm against the sort arm every call), so the choice
        // is answer-neutral — pick by the consumed-fraction regime. Low EWMA ⇒ lazy heap (the
        // ~97%-tail heavies); high ⇒ one bulk sort (csched007's ~72%-consumed long-flip runs,
        // where per-pop overhead loses — its first ABBA cell read 1.13 under heap-always).
        let bp_total = breakpoints.len();
        // walk-skip pre-check: the walk stops at its FIRST group whenever that group holds
        // a non-boxed member — and a first-group stop takes no flips, so its entering pick is
        // discarded in favour of the fused deferral below. Both facts are decidable from the
        // unsorted breakpoints in one O(k) pass: band membership (`ratio ≤ t_min + band`, the
        // walk's exact expressions) and boxed-ness are per-element predicates, so the whole
        // heapify/sort + group walk is skippable byte-identically (measured 64% of csched007
        // walks, 21–39% on the heavies). Only the non-boxed cause is
        // decidable order-free: an absorption stop compares a sum the walk accumulates in sorted
        // order, so those calls keep the walk. `consumed` gets the identical band count the walk
        // would report, so the router EWMA sees the same fraction. Debug builds run the full walk
        // instead and assert this prediction against it (the differential net).
        // the first group's bound is the band bound tightened to the group's own
        // `Td`-bounded reach — the walk's exact expression (`group_bound` below), so the
        // prediction and the walk agree member for member.
        let g1_band = t_min + feas * (1.0 + t_min);
        let g1_bound = breakpoints
            .iter()
            .filter(|&&(_, r, _)| r <= g1_band)
            .fold(g1_band, |m, &(_, r, ap)| m.min(r + feas / ap));
        // The same pass sums the first group's `|α|·width` in array order for the absorption
        // stop below while every member seen is boxed: once a non-boxed member is seen the stop
        // is not asked, so the sum is only ever read over an all-boxed group, member for member
        // the sum a second pass would take.
        let absorb_on = self.core.opts.dual.ratio.absorb_first_group_before_sort;
        let mut g1_end = 0usize;
        let mut g1_nonboxed = false;
        let mut g1_absorb = 0.0_f64;
        for &(j, r, ap) in &breakpoints {
            if r <= g1_bound {
                g1_end += 1;
                if !g1_nonboxed {
                    if self.boxed_flip_side(j).is_none() {
                        g1_nonboxed = true;
                    } else if absorb_on {
                        g1_absorb += ap * self.box_width(j);
                    }
                }
            }
        }
        let g1_skip = !cfg!(debug_assertions) && g1_nonboxed;
        // **The first group's absorption stop, before the heap** (`absorb_first_group_before_sort`, default
        // on): with every member boxed, the walk stops at this group iff the group's
        // `Σ |α|·width` (summed in sorted order, from zero absorbed) covers `total_delta`; the
        // same sum in array order (taken in the pass above) decides it whenever it covers by the
        // margin, since the two differ by at most the reordering error. A decided stop takes no
        // flips and its entering is discarded for the deferred standard pick, exactly as the
        // non-boxed skip — so the heapify and the walk are skipped the same way, `consumed` the
        // same band count.
        // Predicted in every build (the observable); skipped in release only, so debug builds
        // run the walk and assert the prediction below.
        let g1_absorb_pred =
            absorb_on && !g1_nonboxed && g1_absorb >= total_delta * (1.0 + K_BFRT_G1_ABSORB_MARGIN);
        if g1_absorb_pred {
            self.dual
                .bfrt_g1_absorb_skips
                .set(self.dual.bfrt_g1_absorb_skips.get() + 1);
        }
        let g1_skip = g1_skip || (!cfg!(debug_assertions) && g1_absorb_pred);
        // walk-skip probe (feature `stats`): a skipped call is a first-group stop — by its
        // non-boxed member, or by absorption decided before the heap — the walk's own
        // stop-site counter never runs for it.
        #[cfg(feature = "stats")]
        if g1_skip {
            let cnt = if g1_nonboxed {
                &self.dual.bfrt_g1_nonboxed
            } else {
                &self.dual.bfrt_g1_absorb
            };
            cnt.set(cnt.get() + 1);
        }
        let use_heap = self.dual.bfrt_frac_ewma.get() <= K_BFRT_HEAP_FRAC_MAX;
        // The heap arm's debug reference = the sort arm itself (the retired carry order).
        #[cfg(debug_assertions)]
        let reference: Vec<(usize, f64, f64)> = {
            let mut r = breakpoints.clone();
            r.sort_by(|a, b| a.1.total_cmp(&b.1));
            r
        };
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<BfrtBp>> =
            std::collections::BinaryHeap::new();
        // `ordered` is the ascending prefix the walk reads: lazily popped under the heap arm,
        // the whole sorted array under the sort arm (same slices, same group logic either way).
        // A-skipped call builds neither — it flows straight to the empty-flip deferral.
        let mut ordered: Vec<(usize, f64, f64)> = Vec::new();
        if !g1_skip {
            if use_heap {
                heap.extend(
                    breakpoints
                        .drain(..)
                        .map(|bp| std::cmp::Reverse(BfrtBp(bp))),
                );
            } else {
                breakpoints.sort_by(|a, b| a.1.total_cmp(&b.1));
                ordered = std::mem::take(&mut breakpoints);
            }
        }

        // 3. Accumulate absorbed primal motion `Σ |α_pj|·width_j` over flipped BOXED vars until it
        //    reaches `total_delta`. A non-boxed breakpoint cannot flip and ends the walk immediately.
        let mut flips: Vec<(usize, NonbasicAt)> = Vec::new();
        let mut absorbed = 0.0_f64;
        let mut entering: Option<usize> = None;
        // pivot-quality backoff (the same group backoff HiGHS runs): the walk's flipped groups,
        // as `(ordered range, flips index where the group's flips begin)`, so the stopping group
        // can be backed off to an earlier one whose largest pivot clears the stability floor.
        let mut groups: Vec<((usize, usize), usize)> = Vec::new();
        // The stopping group's range in `ordered`; `None` until the walk stops (or exhausts).
        let mut stop_group: Option<(usize, usize)> = None;
        // An exhausted walk consumed everything (both arms); a skipped call consumed
        // exactly the first band group — the same count the walk would have reported.
        let mut consumed = if g1_skip { g1_end } else { bp_total };
        let mut idx = 0;
        // The condition is deliberately loop-invariant: the skip decision is made once,
        // before the walk; the walk itself always exits via `break`.
        #[allow(clippy::while_immutable_condition)]
        while !g1_skip {
            // Pop the group head (the globally next-smallest breakpoint) when the prefix is
            // spent; under the sort arm the prefix IS the whole array, so spent means done.
            if idx == ordered.len() {
                match heap.pop() {
                    Some(std::cmp::Reverse(BfrtBp(bp))) => ordered.push(bp),
                    None => {
                        // Every breakpoint consumed — the long-step tail below decides.
                        // walk-skip probe: an exhausted walk needed the full order.
                        #[cfg(feature = "stats")]
                        self.dual
                            .bfrt_multi_group
                            .set(self.dual.bfrt_multi_group.get() + 1);
                        break;
                    }
                }
            }
            // The stopping group: all breakpoints whose ratio ties this one (relative band). The
            // entering variable, if the walk stops in this group, is its largest-|α| member.
            let group_ratio = ordered.iget(idx).1;
            let band = feas * (1.0 + group_ratio);
            // Band lookahead: under the heap arm, pop every breakpoint inside the band —
            // exactly the members the sorted array's `position(> group_ratio + band)` boundary
            // delimits, which is what the sort arm computes directly.
            let band_end = if use_heap {
                while let Some(std::cmp::Reverse(BfrtBp(top))) = heap.peek() {
                    if top.1 > group_ratio + band {
                        break;
                    }
                    let Some(std::cmp::Reverse(BfrtBp(bp))) = heap.pop() else {
                        unreachable!("peek saw an element");
                    };
                    ordered.push(bp);
                }
                ordered.len()
            } else {
                ordered[idx..]
                    .iter()
                    .position(|bp| bp.1 > group_ratio + band)
                    .map_or(ordered.len(), |off| idx + off)
            };
            // tighten the band group to its `Td`-bounded reach (the same tie-group
            // tightening HiGHS runs): the group's bound is the least `ratio_k + feas/|α_k|`
            // over the band members, so every member the entering passes crosses its sign by at
            // most `feas` on the reduced-cost axis — the relative band alone let a member overshoot
            // by `feas·(1 + ratio)·|α|`, which on traininstance2's node was 1484 manufactured
            // infeasibilities the recompute repair then flipped. The head always qualifies (its own
            // relaxed ratio exceeds its ratio), so the walk always advances; members the
            // tightening leaves out stay in `ordered` as the next group's prefix (the heap arm
            // popped them inside this band, and the next head's band contains them).
            let group_bound = ordered[idx..band_end]
                .iter()
                .fold(group_ratio + band, |m, &(_, r, ap)| m.min(r + feas / ap));
            let group_end = ordered[idx..band_end]
                .iter()
                .position(|bp| bp.1 > group_bound)
                .map_or(band_end, |off| idx + off);

            // Largest-|α| candidate in this group (the stability pick if the walk stops here).
            let (best_j, _) = ordered[idx..group_end]
                .iter()
                .map(|&(j, _, ap)| (j, ap))
                .fold((usize::MAX, 0.0_f64), |(bj, bp), (j, ap)| {
                    if ap > bp { (j, ap) } else { (bj, bp) }
                });

            // Is every breakpoint in this group a boxed nonbasic we could flip past? If even one is
            // non-boxed, the walk MUST stop at this group (the non-boxed var has no opposite bound).
            let all_boxed = ordered[idx..group_end]
                .iter()
                .all(|&(j, _, _)| self.boxed_flip_side(j).is_some());

            // The additional primal motion flipping the WHOLE group would absorb.
            let group_absorb: f64 = ordered[idx..group_end]
                .iter()
                .map(|&(j, _, ap)| ap * self.box_width(j))
                .sum();

            if !all_boxed || absorbed + group_absorb >= total_delta {
                // walk-skip probe: which class stopped this walk (see the field docs).
                #[cfg(feature = "stats")]
                {
                    let cnt = if idx != 0 {
                        &self.dual.bfrt_multi_group
                    } else if !all_boxed {
                        &self.dual.bfrt_g1_nonboxed
                    } else {
                        &self.dual.bfrt_g1_absorb
                    };
                    cnt.set(cnt.get() + 1);
                }
                // Stop here: the largest-|α| member of this group is the entering variable
                // (subject to the pivot-quality backoff below).
                entering = Some(best_j);
                stop_group = Some((idx, group_end));
                consumed = group_end;
                break;
            }

            // Flip the whole group and keep extending the step.
            #[cfg(feature = "iter-profile")]
            self.dual
                .ip_groups_flipped
                .set(self.dual.ip_groups_flipped.get() + 1);
            groups.push(((idx, group_end), flips.len()));
            for &(j, _, _) in &ordered[idx..group_end] {
                if let Some(new_at) = self.boxed_flip_side(j) {
                    flips.push((j, new_at));
                    absorbed += alpha.iget(j).abs() * self.box_width(j);
                }
            }
            idx = group_end;
        }

        // 4. If the walk consumed every breakpoint without covering `total_delta`, the last group is the
        //    entering group (the long step reaches as far as the flips allow): its largest-|α| member
        //    enters and is removed from the speculative flip set. `breakpoints` is non-empty here (the
        //    empty case returned `None` above), so `last()` always yields.
        // Differential net (debug builds, suite-wide): the heap arm's lazily-materialized
        // prefix must equal the sort arm's prefix element-for-element, indices AND bits — the
        // whole answer-neutrality claim, checked at every call the heap arm serves.
        #[cfg(debug_assertions)]
        if use_heap {
            for (k, (got, want)) in ordered.iter().zip(reference.iter()).enumerate() {
                assert!(
                    got.0 == want.0 && got.1.to_bits() == want.1.to_bits(),
                    "lazy order diverged at prefix pos {k}: got (j={}, r={}), want (j={}, r={})",
                    got.0,
                    got.1,
                    want.0,
                    want.1
                );
            }
        }
        // walk-skip differential net (debug builds run the full walk instead of skipping):
        // a predicted first-group non-boxed stop must be exactly what the walk did — no flips,
        // and the consumed prefix equal to the pre-check's band count (which pins the EWMA
        // fraction the release skip feeds). Asserted on every call the prediction fires for.
        #[cfg(debug_assertions)]
        if g1_nonboxed {
            assert!(
                flips.is_empty() && consumed == g1_end,
                "walk-skip prediction diverged: flips={} consumed={consumed} band={g1_end}",
                flips.len()
            );
        }
        // the pre-heap absorption stop's differential net: a predicted first-group absorption
        // stop must be exactly what the walk did — stopped at the first group, no flips, the
        // consumed prefix the pre-check's band count.
        #[cfg(debug_assertions)]
        if g1_absorb_pred {
            assert!(
                flips.is_empty() && consumed == g1_end && stop_group == Some((0, g1_end)),
                "pre-heap absorption stop diverged: flips={} consumed={consumed} band={g1_end} stop={stop_group:?}",
                flips.len()
            );
        }
        // router feedback: fold this call's consumed fraction into the regime EWMA (the
        // stopping group's end, or everything on an exhausted walk — identical semantics in
        // both arms). Deterministic; answer-neutral (it only picks the cheaper arm next call).
        let frac = consumed as f64 / bp_total as f64;
        self.dual.bfrt_frac_ewma.set(
            K_BFRT_FRAC_DECAY * self.dual.bfrt_frac_ewma.get() + (1.0 - K_BFRT_FRAC_DECAY) * frac,
        );
        // probe (feature `stats`): consumed-vs-total across both arms.
        #[cfg(feature = "stats")]
        self.dual
            .bfrt_bp_consumed
            .set(self.dual.bfrt_bp_consumed.get() + consumed as u64);
        if let (None, Some(&(last_j, last_ratio, _))) = (entering, ordered.last()) {
            // Exhausted: the last flipped group is the entering group — pop it off the flip set
            // (its members were speculatively flipped) and read its range back. The walk pushed
            // every group it flipped, so an exhausted walk always has one to pop; the band
            // recomputation is the retired carry's form, kept as the fallback if it did not.
            if let Some(((gs, ge), fstart)) = groups.pop() {
                flips.truncate(fstart);
                stop_group = Some((gs, ge));
            } else {
                let band = feas * (1.0 + last_ratio);
                let start = ordered
                    .iter()
                    .position(|bp| bp.1 >= last_ratio - band)
                    .unwrap_or(0);
                flips.retain(|&(j, _)| ordered[start..].iter().all(|&(bj, _, _)| bj != j));
                stop_group = Some((start, ordered.len()));
            }
            entering = Some(last_j);
        }

        // pivot-quality backoff — the same backoff HiGHS runs. A near-zero pivot is never
        // chosen even where it is the smallest ratio: the entering group must hold a pivot that
        // clears `min(0.1·max|α|, 1)` over the walked candidates, else the step backs off to the
        // previous group — un-flipping it and entering its largest-|α| member — until one does
        // (the group carrying `max|α|` always qualifies). The carry had no floor here: with
        // wrong-signed reduced costs now priced at breakpoint 0 and entering FIRST, a ratio-0
        // group of tiny pivots would otherwise be taken blind (dano3mip: one such pivot reached a
        // singular basis whose repair cost 250 s). Backing off trades the bounded dual
        // infeasibility of the skipped group for a stable pivot — exactly the trade HiGHS makes,
        // and the skipped group's members are repaired by the recompute-time correction.
        if let Some((gs, ge)) = stop_group {
            let walked_max = ordered[..ge]
                .iter()
                .fold(0.0_f64, |m, &(_, _, ap)| m.max(ap));
            let floor = (0.1 * walked_max).min(1.0);
            let largest = |range: (usize, usize)| -> (usize, f64) {
                ordered[range.0..range.1]
                    .iter()
                    .map(|&(j, _, ap)| (j, ap))
                    .fold((usize::MAX, 0.0_f64), |(bj, bp), (j, ap)| {
                        if ap > bp { (j, ap) } else { (bj, bp) }
                    })
            };
            let (mut q, mut qa) = largest((gs, ge));
            while qa < floor {
                let Some((range, fstart)) = groups.pop() else {
                    break;
                };
                flips.truncate(fstart);
                let (j, ap) = largest(range);
                q = j;
                qa = ap;
            }
            entering = Some(q);
        }

        // The entering variable never flips (it enters the basis).
        if let Some(q) = entering {
            flips.retain(|&(j, _)| j != q);
        }
        #[cfg(feature = "iter-profile")]
        {
            use std::sync::OnceLock;
            static ON: OnceLock<bool> = OnceLock::new();
            if *ON.get_or_init(|| std::env::var_os("EINHEIT_ITER_TRACE").is_some())
                && let Some(q) = entering
                && let Some((gs, ge)) = stop_group
            {
                let (qr, qa) = ordered
                    .iter()
                    .find(|bp| bp.0 == q)
                    .map_or((f64::NAN, f64::NAN), |bp| (bp.1, bp.2));
                let passed = ordered[..ge].iter().filter(|bp| bp.1 < qr).count();
                eprintln!(
                    "bfrt.walk iter={} q={q} q_ratio={qr:.3e} q_alpha={qa:.3e} t_min={t_min:.3e} bp_total={bp_total} consumed={consumed} group=[{gs},{ge}) flips={} passed={passed} groups_backed={}",
                    self.core.iters,
                    flips.len(),
                    groups.len(),
                );
            }
        }

        // HiGHS-band counterfactual, recorded now that our own flip set is final. `flip_hb_stop` —
        // our walk flipped where HiGHS's wider group 0 would not have — is the removable share.
        #[cfg(feature = "iter-profile")]
        {
            let d = &self.dual;
            d.ip_hb_calls.set(d.ip_hb_calls.get() + 1);
            d.ip_g0_hb_sum.set(d.ip_g0_hb_sum.get() + hb_g0_size);
            d.ip_g0_ours_sum.set(d.ip_g0_ours_sum.get() + ours_g0_size);
            if hb_g0_stop {
                d.ip_hb_g0_stop.set(d.ip_hb_g0_stop.get() + 1);
            }
            if hb_g0_nonboxed {
                d.ip_hb_g0_nonboxed.set(d.ip_hb_g0_nonboxed.get() + 1);
            }
            if !flips.is_empty() {
                d.ip_ours_flipped.set(d.ip_ours_flipped.get() + 1);
                if hb_g0_stop {
                    d.ip_flip_hb_stop.set(d.ip_flip_hb_stop.get() + 1);
                }
            }
        }

        // **Bit-identity guard.** When no flip was taken, the long step degenerated to a single pivot —
        // the entering choice MUST match the standard smallest-ratio test exactly (same tiebreak, same
        // pivot), or a 0 %-boxed instance (`degen3`/`25fv47`) would silently take a *different* — and
        // possibly non-converging — path. The walk's group/band tiebreak is not guaranteed identical to
        // `dual_consider_entering`'s running-incumbent rule, so defer to the standard pick whenever the
        // flip set is empty. (With flips, the long step legitimately changes the entering variable; that
        // path is validated by the same-optimum gate.)
        #[cfg(feature = "iter-profile")]
        self.dual
            .ip_walk_nanos
            .set(self.dual.ip_walk_nanos.get() + ip_t1.elapsed().as_nanos() as u64);
        if flips.is_empty() {
            #[cfg(feature = "iter-profile")]
            let ip_t2 = std::time::Instant::now();
            // under the default config the deferral is the incumbent the collect already
            // maintained — no re-scan. A non-default large-alpha config (`pivot_growth`) keeps the
            // full re-test: its Harris band is not replayed by the inline incumbent.
            let q = if self.core.opts.dual.ratio.pivot_growth.is_none() {
                // The collect's incumbent replays `dual_consider_entering` bit-for-bit over the
                // same candidates in the same order, so the picks can never differ — asserted
                // against the genuine re-test on every debug-build call (the differential net).
                #[cfg(debug_assertions)]
                {
                    let re_test = self
                        .dual_ratio_test(leave_at, delta_p, alpha, d)
                        .map(|r| r.0);
                    assert_eq!(
                        std_best.map(|b| b.0),
                        re_test,
                        "fused fallback diverged from the standard ratio test"
                    );
                }
                std_best.map(|b| b.0)
            } else {
                self.dual_ratio_test(leave_at, delta_p, alpha, d)
                    .map(|r| r.0)
            };
            #[cfg(feature = "iter-profile")]
            {
                self.dual
                    .ip_rtfb_nanos
                    .set(self.dual.ip_rtfb_nanos.get() + ip_t2.elapsed().as_nanos() as u64);
                self.dual
                    .ip_rtfb_calls
                    .set(self.dual.ip_rtfb_calls.get() + 1);
            }
            let q = q?;
            return Some((q, Vec::new()));
        }

        Some((
            entering.expect("non-empty breakpoints yield an entering var"),
            flips,
        ))
    }

    /// The opposite-bound side variable `k` would flip to in a BFRT long step, or `None` if it
    /// is **not boxed** (no finite opposite bound to flip to: free, one-sided, or fixed). A boxed
    /// nonbasic at its lower bound flips to upper and vice versa; the flip changes its primal value by
    /// `±(hi − lo)` while it stays nonbasic.
    fn boxed_flip_side(&self, k: usize) -> Option<NonbasicAt> {
        if !(self.core.lo.iget(k).is_finite()
            && self.core.hi.iget(k).is_finite()
            && self.core.lo.iget(k) < self.core.hi.iget(k))
        {
            return None; // not boxed — cannot flip
        }
        match self.core.status.iget(k) {
            VarStatus::Nonbasic(NonbasicAt::Lower) => Some(NonbasicAt::Upper),
            VarStatus::Nonbasic(NonbasicAt::Upper) => Some(NonbasicAt::Lower),
            _ => None, // a free `Zero` seat or a basic var never flips in BFRT
        }
    }

    /// The box width `hi − lo` of variable `k` (`0` if not finitely boxed). The primal motion
    /// a single bound flip of `k` injects into the leaving row is `α_pk · width`.
    fn box_width(&self, k: usize) -> f64 {
        if self.core.lo.iget(k).is_finite() && self.core.hi.iget(k).is_finite() {
            (self.core.hi.iget(k) - self.core.lo.iget(k)).max(0.0)
        } else {
            0.0
        }
    }

    /// Apply a BFRT flip set: move each boxed nonbasic `(j, new_at)` to its opposite bound and
    /// fold the resulting primal-value changes into `x_B` through **one** aggregated FTRAN. A flip is a
    /// primal-value change on a variable that stays **nonbasic**, so the basis matrix `B` is unchanged
    /// (no factor update, no eta) — the only work is `col_BFRT = B⁻¹·Σⱼ(Δxⱼ·aⱼ)` and `x_B −= col_BFRT`.
    /// The maintained reduced costs `d̄` are **not** touched: they depend on `y = B⁻ᵀc_B`, which a flip
    /// does not change. The same batching HiGHS applies to its own flip set: `k` flips, one solve.
    ///
    /// Returns `false` if any flip would target a non-finite bound (a guard that should never fire —
    /// `dual_ratio_test_bfrt` only emits flips for finitely-boxed vars — so the caller treats it as a
    /// drift signal and falls back to a single pivot); `true` on a clean apply.
    pub(super) fn apply_bound_flips(&mut self, flips: &[(usize, NonbasicAt)]) -> bool {
        if flips.is_empty() {
            return true;
        }
        // Aggregate Σⱼ Δxⱼ·aⱼ into one RHS, where Δxⱼ = value(new_at) − x[j].
        // pooled buffers. This used to allocate two `vec![0.0; m]` per call — two mallocs and
        // two O(m) memsets on every bound-flip step, where HiGHS reuses a reusable sparse workspace. `bfrt_rhs` is
        // restored to all-zero by clearing exactly the rows the previous call touched.
        let mut rhs = std::mem::take(&mut self.core.bfrt_rhs);
        let mut touched = std::mem::take(&mut self.core.bfrt_touched);
        for &r in &touched {
            rhs[r] = 0.0;
        }
        touched.clear();
        debug_assert!(
            rhs.iter().all(|&v| v == 0.0),
            "bfrt_rhs must be all-zero on entry — the touched list missed a row"
        );
        let mut deltas: Vec<(usize, NonbasicAt, f64)> = Vec::with_capacity(flips.len());
        for &(j, new_at) in flips {
            let new_val = self.core.nonbasic_value(j, new_at);
            if !new_val.is_finite() {
                // Hand the pooled buffers back before bailing, with `touched` describing exactly
                // the rows written so far so the next call still starts from all-zero.
                self.core.bfrt_rhs = rhs;
                self.core.bfrt_touched = touched;
                return false; // guard: never flip onto an infinite bound
            }
            let dx = new_val - self.core.x.iget(j);
            if dx == 0.0 {
                // already on that side (degenerate) — nothing to inject
                #[cfg(feature = "iter-profile")]
                self.dual
                    .ip_degen_flips
                    .set(self.dual.ip_degen_flips.get() + 1);
                continue;
            }
            let (col_rows, col_vals) = self.core.col_csc.col(j);
            for (&row, &val) in col_rows.iter().zip(col_vals) {
                let row = row as usize;
                let slot = rhs.iget_mut(row);
                if *slot == 0.0 {
                    touched.push(row);
                }
                *slot += val * dx;
            }
            deltas.push((j, new_at, new_val));
        }
        if deltas.is_empty() {
            self.core.bfrt_rhs = rhs;
            self.core.bfrt_touched = touched;
            return true;
        }
        // the aggregate's work: the flipped columns' entries it summed.
        self.core.charge(touched.len() + deltas.len());
        // The aggregated RHS's nonzero count and the FTRAN call count — the fold's own size, so a
        // flip-step count difference can be separated from a per-step cost difference.
        #[cfg(feature = "iter-profile")]
        {
            self.dual
                .ip_flip_rows
                .set(self.dual.ip_flip_rows.get() + touched.len() as u64);
            self.dual
                .ip_flip_ftrans
                .set(self.dual.ip_flip_ftrans.get() + 1);
        }
        // One FTRAN: col_BFRT = B⁻¹·rhs, then x_B −= col_BFRT (the basic values absorb the flips).
        //
        // **sparse arm.** The aggregate of a handful of flipped columns is typically very
        // sparse, yet the carry forces a DENSE `O(m)` solve plus a dense `O(m)` fold — which is why
        // this stage measures 3.5-12.9x HiGHS's own BFRT-solve count, where a reusable sparse workspace carries the
        // sparsity. Route it the way `ftran_col` already routes the entering column, and fold over
        // the support instead of `0..m`. Falls back to the dense path when the routing declines, so
        // the carry shape is reachable and unchanged.
        let route_sparse = self.core.opts.ftran_col_routing
            && self.core.long_step_flip_sparse
            && self.core.basis_fact.col_route_sparse(touched.len());
        let mut col_bfrt = std::mem::take(&mut self.core.bfrt_col);
        if route_sparse {
            // `SparseVec` has no `Default`; `zeros(0)` allocates nothing, so this swap is free.
            let mut rhs_sp = std::mem::replace(
                &mut self.core.bfrt_rhs_sp,
                crate::lp::basis::SparseVec::zeros(0),
            );
            let mut out_sp = std::mem::replace(
                &mut self.core.bfrt_col_sp,
                crate::lp::basis::SparseVec::zeros(0),
            );
            rhs_sp.clear();
            for &r in &touched {
                let v = rhs.iget(r);
                if v != 0.0 {
                    rhs_sp.push(r, v);
                }
            }
            self.core
                .orchestrator
                .ftran_sparse(&*self.core.basis_fact, &rhs_sp, &mut out_sp);
            // the fold walks the solve's support.
            self.core.charge(out_sp.index.len());
            for &i in &out_sp.index {
                let i = i as usize;
                let c = out_sp.values.iget(i);
                if c != 0.0 {
                    *self.core.x.iget_mut(self.core.basis.iget(i)) -= c;
                    if self.dual.chuzr_viol_enabled {
                        self.chuzr_note_row(i);
                    }
                }
            }
            self.core.bfrt_rhs_sp = rhs_sp;
            self.core.bfrt_col_sp = out_sp;
        } else {
            self.core
                .orchestrator
                .ftran(&*self.core.basis_fact, &rhs, &mut col_bfrt);
            // the dense fold walks every row (a separate candidate pass walks them again).
            let passes = if !self.dual.chuzr_gap_fused && self.dual.chuzr_viol_enabled {
                2
            } else {
                1
            };
            self.core.charge(passes * col_bfrt.len());
            if self.dual.chuzr_gap_fused {
                // the maintained sweep's fused fold — the same update with each row's
                // signed gap re-derived in the same pass (see `apply_step`).
                let feas = self.core.opts.feasibility_tol;
                // The merit-cutoff list queues the touched rows inline (see `apply_step`).
                let queue = self.dual.chuzr_list_enabled && !self.dual.chuzr_list_dense;
                for (i, &c) in col_bfrt.iter().enumerate() {
                    let b = self.core.basis.iget(i);
                    let xv = self.core.x.iget(b) - c;
                    self.core.x.iset(b, xv);
                    let gap = super::dual::chuzr_gap(
                        xv,
                        self.core.lo.iget(b),
                        self.core.hi.iget(b),
                        feas,
                    );
                    self.dual.chuzr_viol.iset(i, gap);
                    if queue
                        && c != 0.0
                        && self.dual.chuzr_list_mark.iget(i) & super::dual::CHUZR_DIRTY == 0
                    {
                        let mark = self.dual.chuzr_list_mark.iget(i) | super::dual::CHUZR_DIRTY;
                        self.dual.chuzr_list_mark.iset(i, mark);
                        self.dual.chuzr_dirty.push(i as u32);
                    }
                }
            } else {
                for (i, &c) in col_bfrt.iter().enumerate() {
                    *self.core.x.iget_mut(self.core.basis.iget(i)) -= c;
                }
                // the folded rows join the CHUZR candidate set (membership only — superset
                // semantics; a separate gated pass so the disabled carry pays nothing above).
                if self.dual.chuzr_viol_enabled {
                    for (i, &c) in col_bfrt.iter().enumerate() {
                        if c != 0.0 {
                            self.chuzr_note_row(i);
                        }
                    }
                }
            }
        }
        // Commit the nonbasic flips (value + side) now that x_B reflects them.
        for &(j, new_at, new_val) in &deltas {
            self.core.status.iset(j, VarStatus::Nonbasic(new_at));
            self.core.x.iset(j, new_val);
        }
        // hand the pooled buffers back. `touched` carries this call's written rows so the
        // next entry can restore all-zero in O(touched) instead of O(m).
        self.core.bfrt_rhs = rhs;
        self.core.bfrt_col = col_bfrt;
        self.core.bfrt_touched = touched;
        true
    }
}

/// The BFRT breakpoint `(j, ratio, |α_pj|)` under the lazy-order total key: ratio by
/// `total_cmp`, ties by index `j` — exactly the retired stable sort's order (collection ascends
/// `j`; ratios are `|·|.max(0.0)`, so no ±0/NaN ambiguity). Min-heap via `Reverse`.
struct BfrtBp((usize, f64, f64));

impl PartialEq for BfrtBp {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for BfrtBp {}
impl PartialOrd for BfrtBp {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BfrtBp {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .1
            .total_cmp(&other.0.1)
            .then(self.0.0.cmp(&other.0.0))
    }
}
