//! **The dual stops when it rebuilds the factorization on most pivots.**
//!
//! A packing LP whose row `i` is scaled by `10^(i mod 13)`, solved by the dual with scaling off,
//! ran to the 1,000,000-pivot cap: the factorization was rebuilt on two pivots in three (the
//! alpha cross-check reading cancellation between rows twelve orders apart as eta drift, or the
//! recompute's repairs flipping columns on every rebuild), and the loop circled. Over every
//! window of 500 pivots the dual now counts its rebuilds, and a window that rebuilt on one pivot
//! in four ends the solve as a numerical failure (`StopReason::RefactorChurn`), in a few hundred
//! pivots instead of a million. The same model unscaled (`10^0` on every row) still solves in
//! under fifty pivots and never trips the guard.

use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::{Status, StopReason};
use einheit::model::{Model, ModelBuilder, Sense};

/// `m` packing rows over `n` columns in `[0, 1]`, row `i` scaled by `10^(i mod (pow + 1))`.
fn packing(seed: u64, n: usize, m: usize, pow: i32) -> Model {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut b = ModelBuilder::new().named("PACKING");
    b.sense(Sense::Maximize);
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), 1.0 + 9.0 * next(), 0.0, 1.0))
        .collect();
    for i in 0..m {
        let factor = if pow > 0 {
            10f64.powi((i as i32) % (pow + 1))
        } else {
            1.0
        };
        let mut terms = Vec::new();
        for &v in &vars {
            if next() < 0.25 {
                terms.push((v, factor * (0.5 + 4.5 * next())));
            }
        }
        if terms.is_empty() {
            terms.push((vars[i % n], factor));
        }
        let rhs = factor * (1.0 + 4.0 * next());
        b.add_constraint(format!("r{i}"), &terms, f64::NEG_INFINITY, rhs);
    }
    b.build().expect("the packing model is valid")
}

fn unscaled(presolve: PresolveMode) -> Options {
    Options {
        scale: false,
        presolve,
        // far below the default cap: a spinning solve must have been stopped well before it
        max_iters: 20_000,
        ..Options::default()
    }
}

/// The six solves that spun to the cap (seeds 1, 2, 4, 5 and 6 with presolve on, seed 4 with it
/// off) each end as a numerical failure within a few windows. Release builds only: on these rows
/// a debug build stops earlier, on the alpha seam assertion of the update.
#[test]
#[cfg(not(debug_assertions))]
fn a_dual_that_rebuilds_on_most_pivots_stops_as_a_numerical_failure() {
    use einheit::lp::simplex::REFACTOR_CHURN_WINDOW;

    let spinning = [
        (1u64, PresolveMode::On),
        (2, PresolveMode::On),
        (4, PresolveMode::On),
        (5, PresolveMode::On),
        (6, PresolveMode::On),
        (4, PresolveMode::Off),
    ];
    for (seed, presolve) in spinning {
        let sol = solve(&packing(seed, 40, 60, 12), &unscaled(presolve));
        assert_eq!(
            (sol.status, sol.stop_reason),
            (Status::IterationLimit, StopReason::RefactorChurn),
            "seed {seed}, {presolve:?}: {} pivots, {} rebuilds",
            sol.iters,
            sol.refactorizes
        );
        assert!(
            sol.iters <= 10 * REFACTOR_CHURN_WINDOW,
            "seed {seed}, {presolve:?}: stopped only after {} pivots",
            sol.iters
        );
    }
}

/// The unscaled twins solve to their optimum in a few dozen pivots: the guard never stops a
/// solve that is converging.
#[test]
fn a_converging_dual_never_trips_the_guard() {
    for seed in 1..=6u64 {
        for presolve in [PresolveMode::On, PresolveMode::Off] {
            let sol = solve(&packing(seed, 40, 60, 0), &unscaled(presolve));
            assert_eq!(sol.status, Status::Optimal, "seed {seed}, {presolve:?}");
            assert_ne!(sol.stop_reason, StopReason::RefactorChurn);
        }
    }
}

/// Neither does a row-scaled model the dual does solve: with presolve off, seeds 5 and 6 reach
/// their optimum in about forty pivots. Release builds only, as above.
#[test]
#[cfg(not(debug_assertions))]
fn a_converging_row_scaled_dual_never_trips_the_guard() {
    for seed in [5u64, 6] {
        let sol = solve(&packing(seed, 40, 60, 12), &unscaled(PresolveMode::Off));
        assert_eq!(sol.status, Status::Optimal, "seed {seed}");
    }
}
