//! **Sampled col-class density observation — mechanism gate.**
//!
//! The entering-column FTRAN routes sparse only while the class's density EWMA sits at or below
//! its ceiling. The estimator cannot be fed the whole result on every dense-routed solve — the
//! O(m) support count is 10-20% of a dense solve, and paying it per call was measured at +3-11%
//! wall on the never-firing cells — so the shipped carry strides **in time**: every eighth
//! dense-routed solve, all of the result.
//!
//! That is what makes the gate sticky, and the estimator's asymmetry is what makes the stickiness
//! expensive. It rises by halving the gap — one fully dense result takes it from 0 to 0.50, past
//! the 0.15 ceiling in a single step — and falls by a 0.95 decay, so returning from 1.0 takes 37
//! consecutive sparse observations. Under the carry those 37 must be spread over 296 consecutive
//! dense-routed solves without one dense result in between; one at `d = 0.16` jumps to 0.58 and
//! costs another 27 to undo. A class that parks therefore tends to stay parked for the rest of the
//! solve. On a
//! 105,209-row model 21.7% of entering-column results are sparse enough to route sparse and only
//! 12.4% of pivots did — about 43% of the available sparse routes lost, with the `x_B` fold and
//! the DSE weight sweep both inheriting the decision.
//!
//! `Options::col_obs_sampled` strides **in space** instead: every call, a one-in-eight sample of
//! the result. Same scan budget, eight times the observations.
//!
//! These tests pin that difference as behaviour — the routing decision itself, read through
//! `col_route_sparse` — rather than as a property of the estimator's internals. The wall verdict
//! belongs to the lever's experiment folder, never here.

use einheit_lp::basis::{Basis, BasisColumns, SparseLu};

const M: usize = 512;

struct DiagBasis(usize);
impl BasisColumns for DiagBasis {
    fn len(&self) -> usize {
        self.0
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        f(i, 1.0);
    }
}

/// A factorized basis with the observation scheme armed or not. Only the estimator is exercised
/// here, so the basis itself is the cheapest nonsingular one.
fn basis(sampled: bool) -> SparseLu {
    let mut lu = SparseLu::new(M);
    assert!(lu.refactorize(&DiagBasis(M)), "identity basis nonsingular");
    lu.set_col_obs_sampled(sampled);
    lu
}

/// A result vector of the given density, spread evenly so that neither a fixed stride nor a
/// rotated one can see an unrepresentative slice.
fn result(density: f64) -> Vec<f64> {
    let mut v = vec![0.0; M];
    if density <= 0.0 {
        return v;
    }
    let step = (1.0 / density).max(1.0) as usize;
    for (i, x) in v.iter_mut().enumerate() {
        if i % step == 0 {
            *x = 1.0;
        }
    }
    v
}

/// A seed small enough that the per-call input gate never binds, so `col_route_sparse` reports the
/// CLASS decision and nothing else.
const SPARSE_SEED_NNZ: usize = 4;

/// **The lever, stated as the routing decision it changes.**
///
/// Park both arms on a dense regime, then turn the regime sparse for a number of dense-routed
/// solves that is enough for the sampled scheme to observe its way out and not enough for the
/// time-strided carry. The carry must still be declining the sparse route; the sampled arm must
/// have re-armed it.
#[test]
fn the_sampled_scheme_unparks_a_class_the_carry_leaves_parked() {
    let carry = basis(false);
    let sampled = basis(true);

    // Park: long enough that BOTH arms are above the ceiling, so the comparison below is about
    // un-parking and not about a difference in how fast they parked.
    let dense = result(1.0);
    for _ in 0..200 {
        carry.observe_col_result(&dense);
        sampled.observe_col_result(&dense);
    }
    assert!(
        !carry.col_route_sparse(SPARSE_SEED_NNZ),
        "the carry must be parked after a dense regime — otherwise this test proves nothing"
    );
    assert!(
        !sampled.col_route_sparse(SPARSE_SEED_NNZ),
        "the sampled arm must be parked after a dense regime — otherwise this test proves nothing"
    );

    // The regime turns sparse, for 64 dense-routed solves.
    //
    // The estimator is asymmetric on purpose: it RISES by halving the gap (`d <- (d + rho)/2` when
    // `rho > d`) and FALLS by a 0.95 decay. So one fully dense observation takes it from 0 to 0.50
    // — past the 0.15 ceiling in a single step — and both arms sit at ~1.0 after a long dense
    // regime regardless of how many times they observed it. There is no "one arm parked harder"
    // asymmetry to control for.
    //
    // Coming back down is the slow direction: from 1.0 it takes 37 consecutive sparse
    // observations (`0.95^37 = 0.149`). Both arms need the same 37; the carry needs them spread
    // over `37 * 8 = 296` consecutive dense-routed solves, the sampled arm over 37. 64 calls sits
    // between the two.
    let sparse = result(0.0);
    for _ in 0..64 {
        carry.observe_col_result(&sparse);
        sampled.observe_col_result(&sparse);
    }

    assert!(
        sampled.col_route_sparse(SPARSE_SEED_NNZ),
        "the sampled scheme observed sixty-four sparse results and must have un-parked"
    );
    assert!(
        !carry.col_route_sparse(SPARSE_SEED_NNZ),
        "the time-strided carry saw only eight of those sixty-four results and must still be \
         parked — if this fires, the stride no longer gates un-parking and the lever has no prize"
    );
}

/// **Non-vacuity, and the observation-rate claim.** The sampled scheme feeds the estimator on
/// every dense-routed solve; the carry on every eighth. Both are read off the same counter.
#[test]
fn the_sampled_scheme_observes_every_call_and_the_carry_one_in_eight() {
    let carry = basis(false);
    let sampled = basis(true);
    let dense = result(1.0);
    const CALLS: u64 = 64;
    for _ in 0..CALLS {
        carry.observe_col_result(&dense);
        sampled.observe_col_result(&dense);
    }
    assert_eq!(
        sampled.col_obs_feed_count(),
        CALLS,
        "the sampled scheme must feed the estimator once per dense-routed solve"
    );
    assert_eq!(
        carry.col_obs_feed_count(),
        CALLS / 8,
        "the carry must feed the estimator once per eight dense-routed solves"
    );
}

/// **The default is the carry.** A basis nobody armed must observe on the shipped cadence — the
/// flag-pinning discipline, so a silently-flipped default cannot hide behind a passing gate.
#[test]
fn the_default_is_the_time_strided_carry() {
    let mut lu = SparseLu::new(M);
    assert!(lu.refactorize(&DiagBasis(M)), "identity basis nonsingular");
    let dense = result(1.0);
    for _ in 0..64 {
        lu.observe_col_result(&dense);
    }
    assert_eq!(
        lu.col_obs_feed_count(),
        8,
        "an unarmed basis must observe one dense-routed solve in eight"
    );
}

/// **The sampled estimate tracks the true density.** A one-in-eight spatial sample of a result
/// that is half nonzero must read as about half, not as parked or as empty — otherwise the
/// scheme buys its observation rate by measuring the wrong thing.
#[test]
fn a_sampled_observation_reads_the_density_that_is_there() {
    let half = result(0.5);
    let nnz = half.iter().filter(|v| **v != 0.0).count();
    assert!(
        (nnz as f64 / M as f64 - 0.5).abs() < 0.01,
        "the fixture must actually be half dense, not {nnz} of {M}"
    );

    // 0.5 is far above the 0.15 ceiling, so a scheme that reads the density correctly parks; one
    // that systematically under-reads a strided sample would not.
    let sampled = basis(true);
    for _ in 0..64 {
        sampled.observe_col_result(&half);
    }
    assert!(
        !sampled.col_route_sparse(SPARSE_SEED_NNZ),
        "a half-dense regime must park the class under the sampled scheme too"
    );

    // ...and the converse: a genuinely sparse regime must NOT park it.
    let sparse = basis(true);
    let thin = result(0.01);
    for _ in 0..64 {
        sparse.observe_col_result(&thin);
    }
    assert!(
        sparse.col_route_sparse(SPARSE_SEED_NNZ),
        "a 1%-dense regime must leave the class routing sparse under the sampled scheme"
    );
}
