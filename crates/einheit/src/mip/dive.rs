//! Inline rounding dive — the first primal heuristic (; Branch-and-bound search — how Einheit walks the branch-and-bound tree on the racing fabric. "heuristics — diving
//! inline").
//!
//! The v1 search finds incumbents only at integral LP leaves, so on instances whose relaxation
//! stays fractional for a long time (binkar10_1, enlight_hard in the first honest standing) the
//! cutoff sits at `+inf` for the whole budget and **no pruning ever happens** — pure enumeration.
//! One bounded dive converts that pathology into pruning power: from a fractional LP point, walk
//! down fixing the *most roundable* fractional integer column — in a **zero-lock direction**
//! where one exists (variable locks, Achterberg: rounding a column in a direction no row can
//! resist can never break feasibility), else to its nearest in-domain integer — dual-warm-start
//! reoptimizing each step (the same [`reoptimize`] machinery the plunge path uses). An infeasible
//! fixing gets **one flip-retry** on the opposite side before the walk gives up. The dive ends at
//! an integral point (a candidate incumbent), a dead fixing, or budget expiry.
//!
//! Boundaries, deliberate:
//! * A dive is a **probe, not search**: its fixings never enter the tree, its LP solves are
//!   accounted separately (`dive_solves` — the non-vacuity observable), and it can only ever
//!   *offer* a candidate — the candidate goes through the same [`incumbent::verify`]
//!   original-model gate as any leaf, so never-over-prune (The MILP benchmarking methodology (the MILP counterpart of the LP benchmarking-methodology page; this specific page was never written) — covers never-over-prune correctness and racing to a proven optimum as the verdict.) is untouched by
//!   construction.
//! * Termination is structural: each step tightens one integer column's domain past its
//!   fractional value (branching-style, one side — binaries this is a fixing), so a column's
//!   integer domain strictly shrinks every time the walk touches it and the walk is bounded by
//!   the total integer domain width, at most two LP solves per step (the flip-retry); the
//!   caller's remaining wall budget bounds every step's LP on top.
//! * Any non-Optimal step (infeasible half, iteration/time stop) **aborts the dive honestly** —
//!   a heuristic must never spend the racer's budget chasing a dead branch.

use crate::lp::solution::BasisStatus;
use crate::lp::{Lp, Options as LpOptions, Status as LpStatus, WarmStart, reoptimize};
use crate::mip::incumbent::{self, Incumbent};
use std::time::Instant;

/// What a dive did: its LP-work accounting plus the verified candidate, if the walk reached one.
pub(crate) struct DiveOutcome {
    /// LP reoptimizations the dive spent (the public `dive_solves` observable).
    pub lp_solves: u64,
    /// Simplex iterations across those solves.
    pub lp_iters: u64,
    /// DSE recomputes across those solves (either kernel) + the batched kernel's share — folded
    /// into the search's node-stream totals ([`Solution::lp_dse_recomputes`](crate::mip::Solution)).
    pub dse_recomputes: u64,
    pub dse_batched_recomputes: u64,
    /// The verified integer-feasible point, when the dive bottomed out integral.
    pub incumbent: Option<Incumbent>,
}

/// Effective bounds of `col` under `base_trail` + `fixings` (in-order, later wins), falling back
/// to the model bounds — the same replay semantics [`crate::lp::WarmStart::bound_changes`] uses.
fn effective_bounds(
    lp: &Lp,
    base_trail: &[(usize, f64, f64)],
    fixings: &[(usize, f64, f64)],
    col: usize,
) -> (f64, f64) {
    let mut lo = lp.col_lower[col];
    let mut hi = lp.col_upper[col];
    for &(c, l, h) in base_trail.iter().chain(fixings.iter()) {
        if c == col {
            (lo, hi) = (l, h);
        }
    }
    (lo, hi)
}

/// The most roundable fractional integer column of `x`: smallest distance to the nearest integer
/// among columns fractional beyond `int_tol`; ties break to the lowest index (deterministic).
/// `None` = the point is integral within tolerance.
fn most_roundable(lp: &Lp, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64, f64)> = None; // (col, val, score)
    for (j, &v) in x.iter().enumerate() {
        if !lp.is_integer(j) {
            continue;
        }
        let frac = v - v.floor();
        let score = frac.min(1.0 - frac);
        if score > int_tol && best.is_none_or(|(_, _, s)| score < s) {
            best = Some((j, v, score));
        }
    }
    best.map(|(j, v, _)| (j, v))
}

/// Per-column **variable locks** (Achterberg): `down[j]` counts rows that moving `x_j` DOWN can
/// violate, `up[j]` rows that moving it UP can. A negative coefficient in a `≥`-bounded row locks
/// downward movement, etc. Rounding a variable in a direction with **zero locks can never break
/// any row** — the canonical cheap feasibility signal a naive nearest-rounding dive lacks (on
/// binkar10_1/enlight_hard the naive walk aborted infeasible on every attempt).
pub(crate) fn variable_locks(lp: &Lp) -> (Vec<u32>, Vec<u32>) {
    let n = lp.num_cols();
    let mut down = vec![0u32; n];
    let mut up = vec![0u32; n];
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            let a = lp.val[k];
            let has_lower = lp.row_lower[i].is_finite();
            let has_upper = lp.row_upper[i].is_finite();
            // Moving x_j down decreases the activity when a > 0 (threatens the row's lower
            // bound), increases it when a < 0 (threatens the upper bound); mirrored for up.
            if (a > 0.0 && has_lower) || (a < 0.0 && has_upper) {
                down[j] += 1;
            }
            if (a > 0.0 && has_upper) || (a < 0.0 && has_lower) {
                up[j] += 1;
            }
        }
    }
    (down, up)
}

/// Run one bounded rounding dive from a solved fractional point.
///
/// * `relax` — the relaxation the dive's LPs solve (the searched model, or the searched model
///   plus the frozen root cut pool); `basis` is a statement over it.
/// * `lp` — the searched model (the original, or the presolved one, whose verified end point the
///   driver carries to the original): locks, integrality, and the verification of the end point.
/// * `base_trail` — the node's root→node bound deltas (empty at the root); the dive's fixings are
///   appended after it so the replayed LP is exactly the node's subproblem plus the fixings.
/// * `basis` / `start_x` — the entry point's optimal basis and primal point (warm-start locality:
///   each step re-starts from the previous step's basis).
/// * `remaining` — the caller's remaining global wall budget; each step's LP gets what is left of
///   it, and an expired budget ends the dive (never a panic — clamped at 0 like the node loop).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rounding_dive(
    relax: &Lp,
    lp: &Lp,
    lp_opts: &LpOptions,
    base_trail: &[(usize, f64, f64)],
    basis: &[BasisStatus],
    start_x: &[f64],
    int_tol: f64,
    feas_tol: f64,
    remaining: Option<f64>,
) -> DiveOutcome {
    let started = Instant::now();
    let mut out = DiveOutcome {
        lp_solves: 0,
        lp_iters: 0,
        dse_recomputes: 0,
        dse_batched_recomputes: 0,
        incumbent: None,
    };
    let (down_locks, up_locks) = variable_locks(lp);
    let mut fixings: Vec<(usize, f64, f64)> = Vec::new();
    let mut x: Vec<f64> = start_x.to_vec();
    let mut cur_basis: Vec<BasisStatus> = basis.to_vec();

    loop {
        let Some((col, val)) = most_roundable(lp, &x, int_tol) else {
            // Integral point: verify on the ORIGINAL model — the only gate to incumbenthood.
            out.incumbent = incumbent::verify(lp, &x, int_tol, feas_tol);
            return out;
        };

        let (lo, hi) = effective_bounds(lp, base_trail, &fixings, col);
        let (ilo, ihi) = (lo.ceil(), hi.floor());
        if ilo > ihi {
            return out; // empty integer domain — the entry point was already doomed here
        }
        // Direction: a zero-lock side first (rounding there can never break a row), else nearest.
        // The other side is the one flip-retry if the first fixing goes infeasible.
        let fl = val.floor().clamp(ilo, ihi);
        let ce = val.ceil().clamp(ilo, ihi);
        let primary = if down_locks[col] == 0 {
            fl
        } else if up_locks[col] == 0 {
            ce
        } else if val - val.floor() < 0.5 {
            fl
        } else {
            ce
        };
        let secondary = if primary == fl { ce } else { fl };

        let mut advanced = false;
        for (attempt, &r) in [primary, secondary].iter().enumerate() {
            if attempt == 1 && secondary == primary {
                break; // clamping collapsed both sides to one value — nothing left to flip to
            }
            // Budget: what is left of the caller's global budget after the dive's own spending.
            let left = remaining.map(|r| (r - started.elapsed().as_secs_f64()).max(0.0));
            if left == Some(0.0) {
                return out;
            }
            // Tighten ONE bound past the fractional value (branching-style), never hard-fix
            // `lo = hi`: rounding down keeps `[lo, r]`, up keeps `[r, hi]` — the LP retains the
            // slack to move the column further, which is what lets a walk on general-integer
            // columns survive where a point-fixing walk dies. On binaries the two are identical.
            let delta = if r <= val { (lo, r) } else { (r, hi) };
            fixings.push((col, delta.0, delta.1));
            let trail: Vec<(usize, f64, f64)> =
                base_trail.iter().chain(fixings.iter()).copied().collect();
            let warm = WarmStart {
                basis: &cur_basis,
                bound_changes: &trail,
            };
            let sol = {
                let mut o = lp_opts.clone();
                o.time_limit = left;
                reoptimize(relax, &warm, &o)
            };
            out.lp_solves += 1;
            out.lp_iters += sol.iters;
            out.dse_recomputes += sol.dse_recomputes;
            out.dse_batched_recomputes += sol.dse_batched_recomputes;
            match sol.status {
                LpStatus::Optimal => {
                    x = sol.x;
                    cur_basis = sol.var_status;
                    advanced = true;
                    break;
                }
                // Infeasible fixing: undo it and let the flip-retry (attempt 1) try the other
                // side once. Any OTHER stop (iteration/time, unbounded) aborts the whole dive.
                LpStatus::Infeasible => {
                    fixings.pop();
                }
                _ => return out,
            }
        }
        if !advanced {
            return out; // both sides infeasible — the walk is dead, abort honestly
        }
    }
}
