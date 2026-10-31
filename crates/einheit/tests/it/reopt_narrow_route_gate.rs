//! **The narrow-reopt DSE routing gate** (The lever-gate protocol — the correctness gate every non-bit-identical lever needs: a same-optimum oracle plus a non-vacuity arm proving the lever actually fired.): `Options::dse_reopt_per_row_below`
//! routes the DSE weight recompute of a warm [`reoptimize`] re-solve to the **per-row** carry
//! kernel when the model is narrow (`m < bar`), leaving the batched default everywhere else.
//! The two kernels compute the same `‖B⁻ᵀeᵢ‖²` within ≤1 ulp (the `dse_recompute_batched_gate`
//! kernel oracle owns that), so the routing flip is same-optimum, never byte-identical — except
//! where the rule does NOT fire, which must be **exactly** the carry (same code path, hint never
//! written), and is pinned byte-wise below.
//!
//! Arms, per the lever-gate skill:
//! 1. **Same-optimum** — a routed warm re-solve lands the cold node solve's optimum.
//! 2. **Non-vacuity** — on the public counters: the routed arm's `dse_batched_recomputes` is
//!    pinned to 0 with `dse_recomputes > 0` (the recompute ran, per-row serviced); the default
//!    arm's `dse_batched_recomputes == dse_recomputes > 0` pins that the no-flag carry is still
//!    the batched default (the A-arm-drift trap — if the default moves, this gate must notice).
//! 3. **Boundary** — `m < bar` fires, `m ≥ bar` does not; the not-fired side and the cold-solve
//!    path are byte-identical to the carry.
//!
//! Recomputes are forced with the shipped `dual.dse.recompute_interval = Some(1)` probe seam so
//! the tiny fixture fires the kernel on every pivot — without it a 2-row warm solve may run zero
//! recomputes and arm 1 would be vacuous (the gate-green-can-mean-preconditions-absent trap).

use crate::common;

use common::{FeasBand, assert_same_optimum};
use einheit::lp::{Driver, Lp, Options, Sense, Solution, Status, WarmStart, reoptimize, solve};
use einheit::model::LpBuilder;

/// Dual carry + the fixed-interval recompute probe (fire on every pivot) — both arms share it, so
/// the only difference between them is the routing bar under test.
fn forced_opts(bar: Option<usize>) -> Options {
    let mut o = Options {
        driver: Driver::Dual,
        // Pinned to the carry FT scheme: this gate's A arm is "every recompute batched", and
        // under the packed default (ADR 0074 — the packed FT-update scheme is the shipped
        // default) a recompute that fires mid-chain is per-row serviced (the blocked kernel
        // walks the carry's U frames, which the packed sequence leaves after the first update),
        // so the interval-1 probe's recomputes would read per-row for a reason that is not the
        // narrow-route rule under test.
        ft_scheme_packed: false,
        ..Options::default()
    };
    o.dual.dse.recompute_interval = Some(1);
    o.dse_reopt_per_row_below = bar;
    o
}

/// The classic branching testbed (mirrors `reoptimize_gate`):
/// max 5x + 4y  s.t.  6x + 4y ≤ 24,  x + 2y ≤ 6,  x, y ∈ [0, 10] — LP optimum (3, 1.5), obj 21.
fn branching_lp() -> Lp {
    let mut b = LpBuilder::new().named("NARROW_REOPT_GATE");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 10.0);
    let y = b.add_var("y", 4.0, 0.0, 10.0);
    b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
    b.build().expect("branching model is valid")
}

/// Cold-solve `lp` with `bounds` applied on a copy — the same-optimum oracle arm.
fn cold_with_bounds(lp: &Lp, bounds: &[(usize, f64, f64)], opts: &Options) -> Solution {
    let mut node = lp.clone();
    for &(j, lo, hi) in bounds {
        node.col_lower[j] = lo;
        node.col_upper[j] = hi;
    }
    solve(&node, opts)
}

/// Solve the root and warm-start the `y ≤ 1` child (the floor branch of the fractional y = 1.5)
/// under `bar`, returning the child solution. The child forces real dual pivots, so the
/// interval-1 probe fires recomputes inside the warm solve.
fn warm_child(bar: Option<usize>) -> (Lp, Vec<(usize, f64, f64)>, Solution) {
    let lp = branching_lp();
    let root = solve(&lp, &forced_opts(None));
    assert_eq!(root.status, Status::Optimal, "root LP must solve");
    let bounds = vec![(1usize, 0.0, 1.0)];
    let warm = WarmStart {
        basis: &root.var_status,
        bound_changes: &bounds,
    };
    let sol = reoptimize(&lp, &warm, &forced_opts(bar));
    (lp, bounds, sol)
}

/// Arm 1 + 2: below the bar the re-solve recomputes per-row (batched pinned to 0, recomputes
/// nonzero) and still lands the cold node optimum; the unrouted default arm proves the no-flag
/// carry is still batched (A-arm drift trap) so the comparison is not a lever against itself.
#[test]
fn below_the_bar_routes_per_row_and_holds_the_optimum() {
    let (lp, bounds, routed) = warm_child(Some(600)); // m = 2 < 600 — the rule fires
    let (_, _, carry) = warm_child(None);

    // Non-vacuity, both directions. The carry arm: every recompute batched-serviced (the shipped
    // default), and at least one fired (the interval probe worked — precondition, not assumption).
    assert!(
        carry.dse_recomputes > 0,
        "no DSE recompute fired in the warm solve — the gate would be vacuous"
    );
    assert_eq!(
        carry.dse_batched_recomputes, carry.dse_recomputes,
        "the no-flag reoptimize carry is no longer the batched default — the A arm drifted"
    );
    // The routed arm: recomputes still fire, none batched — the rule engaged and per-row serviced.
    assert!(
        routed.dse_recomputes > 0,
        "the routed arm ran zero recomputes — same-optimum would be vacuous"
    );
    assert_eq!(
        routed.dse_batched_recomputes, 0,
        "below the bar every re-solve recompute must take the per-row kernel"
    );

    // Arm 1: the routed warm child lands the cold node solve's optimum.
    let cold = cold_with_bounds(&lp, &bounds, &forced_opts(None));
    assert_same_optimum("y≤1 child, routed", &lp, &cold, &routed, FeasBand::Absolute);
}

/// Arm 3 (boundary): at `m ≥ bar` the rule must NOT fire and the solve is byte-identical to the
/// carry — same pivot count, same objective bits, same batched-serviced recomputes. `m < bar` is
/// strict: bar = m leaves the carry untouched; bar = m+1 fires.
#[test]
fn at_or_above_the_bar_is_byte_identical_carry() {
    let (_, _, carry) = warm_child(None);
    for bar in [1usize, 2] {
        // m = 2: 2 < 1 and 2 < 2 are both false
        let (_, _, kept) = warm_child(Some(bar));
        assert_eq!(kept.status, carry.status, "bar {bar}: status moved");
        assert_eq!(
            kept.objective.to_bits(),
            carry.objective.to_bits(),
            "bar {bar}: the not-fired side must be the exact carry (objective bits moved)"
        );
        assert_eq!(kept.iters, carry.iters, "bar {bar}: pivot count moved");
        assert_eq!(
            kept.dse_batched_recomputes, carry.dse_batched_recomputes,
            "bar {bar}: recompute routing moved without the rule firing"
        );
    }
    // …and bar = m+1 = 3 DOES fire (the strict-< boundary from the other side).
    let (_, _, fired) = warm_child(Some(3));
    assert!(fired.dse_recomputes > 0);
    assert_eq!(
        fired.dse_batched_recomputes, 0,
        "bar 3 on m = 2 must fire (strict <)"
    );
}

/// Cold solves never read the bar: `solve` with the option armed is byte-identical to the default
/// cold solve, batched recomputes included. The option is a reoptimize-entry rule, nothing else.
#[test]
fn cold_solves_ignore_the_bar() {
    let lp = branching_lp();
    let a = solve(&lp, &forced_opts(None));
    let b = solve(&lp, &forced_opts(Some(600)));
    assert_eq!(a.status, Status::Optimal);
    assert_eq!(b.objective.to_bits(), a.objective.to_bits());
    assert_eq!(b.iters, a.iters);
    assert_eq!(b.dse_recomputes, a.dse_recomputes);
    assert_eq!(
        b.dse_batched_recomputes, a.dse_batched_recomputes,
        "a cold solve consulted the reopt-only routing bar"
    );
    assert!(
        a.dse_batched_recomputes > 0,
        "the cold control never recomputed — the identity assertion would be vacuous"
    );
}
