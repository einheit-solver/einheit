//! The lead's root LP stops for a racing probe's restart (`root_lp_yields`), probing's order
//! (`ProbeBudget::fewest_rows_first`), and a second racing probe in the other order
//! (`probing_both_orders`).
//!
//! Arms:
//! * with any of the options, or all of them, the search proves the same optimum as the carry, at one racer
//!   and at four (where probing races the root);
//! * blocking probing in either order runs and keeps the optimum.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// max Σ x_i over a chain of implications x_{i+1} ≤ x_i and a cover row: probing x_0 = 0 fixes
/// the whole chain, so the model has a probe that restarts.
fn chain() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let n = 12;
    let x: Vec<_> = (0..n)
        .map(|i| b.add_var(format!("x{i}"), 1.0 + (i % 3) as f64, 0.0, 1.0))
        .collect();
    for i in 0..n - 1 {
        b.add_constraint(
            format!("imp{i}"),
            &[(x[i + 1], 1.0), (x[i], -1.0)],
            f64::NEG_INFINITY,
            0.0,
        );
    }
    let row: Vec<_> = x.iter().map(|&c| (c, 2.0)).collect();
    b.add_constraint("cap", &row, f64::NEG_INFINITY, 15.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

fn opts(racers: usize, yields: bool, fewest: bool, both: bool) -> mip::Options {
    let mut o = mip::Options {
        workers: Some(racers),
        root_lp_yields: yields,
        probing_both_orders: both,
        ..mip::Options::default()
    };
    o.probing_budget.fewest_rows_first = fewest;
    o
}

#[test]
fn every_option_keeps_the_optimum() {
    let lp = chain();
    for racers in [1, 4] {
        let carry = mip::solve(&lp, &opts(racers, false, false, false));
        assert_eq!(carry.status, mip::Status::Optimal, "carry, {racers} racers");
        for (yields, fewest, both) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (true, false, true),
            (true, true, true),
        ] {
            let sol = mip::solve(&lp, &opts(racers, yields, fewest, both));
            assert_eq!(
                sol.status,
                mip::Status::Optimal,
                "{yields} {fewest} {both}, {racers} racers"
            );
            assert!(
                (sol.objective - carry.objective).abs() <= 1e-9,
                "{yields} {fewest} {both}, {racers} racers: {} vs {}",
                sol.objective,
                carry.objective
            );
        }
    }
}

#[test]
fn blocking_probing_in_either_order_keeps_the_optimum() {
    let lp = chain();
    let probe = |fewest| {
        let mut o = mip::Options {
            workers: Some(1),
            probing: true,
            probing_race: false,
            ..mip::Options::default()
        };
        o.probing_budget.fewest_rows_first = fewest;
        mip::solve(&lp, &o)
    };
    let (most, fewest) = (probe(false), probe(true));
    assert!(most.probing.ran && fewest.probing.ran);
    assert_eq!(most.objective, fewest.objective);
}
