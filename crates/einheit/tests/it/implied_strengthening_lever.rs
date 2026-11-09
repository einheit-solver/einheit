//! Strengthening by probing's implications (`mip::Options::implied_strengthening`): on a model
//! whose big-M rows are loose but whose capacity rows bound each flow once its facility is open,
//! probing's up side implies the tighter bound, the pass writes it into the big-M coefficient,
//! and the search proves the same optimum as without it, at one racer and several; the point it
//! returns is feasible for the model as given.

#![cfg(feature = "mip")]

use einheit::lp::{Lp, VarType};
use einheit::mip;
use einheit::mip::ImpliedStrengthening;
use einheit::mip::incumbent;
use einheit::model::LpBuilder;

/// Three facilities of capacity 7, four customers with demands 3, 4, 2, 5 served by flows
/// `x[j][k] ∈ [0, 10]`: `Σ_k x[j][k] ≥ d_j`, `Σ_j x[j][k] ≤ 7·y[k]`, a loose link
/// `x[j][k] ≤ 10·y[k]` that the capacity row makes `x[j][k] ≤ 7·y[k]` once probing bounds the
/// flow at 7, and a night row `x[j][k] ≤ 5 + 100·z[k]` whose `z[k] = 1` side only another pair of
/// rows bounds, so only the implied pass tightens it.
fn facilities() -> Lp {
    let demand = [3.0, 4.0, 2.0, 5.0];
    let open = [5.0, 6.0, 7.0];
    let mut b = LpBuilder::new();
    let x: Vec<Vec<_>> = (0..4)
        .map(|j| {
            (0..3)
                .map(|k| {
                    b.add_var(
                        format!("x{j}_{k}"),
                        0.1 * (1 + (j + 2 * k) % 3) as f64,
                        0.0,
                        10.0,
                    )
                })
                .collect()
        })
        .collect();
    let y: Vec<_> = (0..3)
        .map(|k| b.add_var(format!("y{k}"), open[k], 0.0, 1.0))
        .collect();
    // A rewarded night shift `z[k]` that, through `w[k]`, caps the facility's flow at 3.
    let z: Vec<_> = (0..3)
        .map(|k| b.add_var(format!("z{k}"), -0.5, 0.0, 1.0))
        .collect();
    let w: Vec<_> = (0..3)
        .map(|k| b.add_var(format!("w{k}"), 0.0, 0.0, 1.0))
        .collect();
    // `e[k]` is a copy of `y[k]` that only propagation through `u[k]` and `v[k]` reveals.
    let e: Vec<_> = (0..3)
        .map(|k| b.add_var(format!("e{k}"), 0.2, 0.0, 1.0))
        .collect();
    let u: Vec<_> = (0..3)
        .map(|k| b.add_var(format!("u{k}"), 0.0, 0.0, 1.0))
        .collect();
    let v: Vec<_> = (0..3)
        .map(|k| b.add_var(format!("v{k}"), 0.0, 0.0, 1.0))
        .collect();
    for (j, &d) in demand.iter().enumerate() {
        let terms: Vec<_> = (0..3).map(|k| (x[j][k], 1.0)).collect();
        b.add_constraint(format!("demand{j}"), &terms, d, f64::INFINITY);
    }
    for k in 0..3 {
        let mut terms: Vec<_> = (0..4).map(|j| (x[j][k], 1.0)).collect();
        terms.push((y[k], -7.0));
        b.add_constraint(format!("cap{k}"), &terms, f64::NEG_INFINITY, 0.0);
        for (j, xj) in x.iter().enumerate() {
            b.add_constraint(
                format!("link{j}_{k}"),
                &[(xj[k], 1.0), (y[k], -10.0)],
                f64::NEG_INFINITY,
                0.0,
            );
            // `z[k] = 1` implies `x[j][k] ≤ 3` only through two rows (`w[k] ≥ z[k]`, then the
            // night row), so no single row implies this one and presolve keeps it; its `z = 1`
            // side is slack by 97, which only the implied pass sees: it becomes `x + 2z ≤ 5`.
            b.add_constraint(
                format!("night{j}_{k}"),
                &[(xj[k], 1.0), (z[k], -100.0)],
                f64::NEG_INFINITY,
                5.0,
            );
        }
        b.add_constraint(
            format!("shift{k}"),
            &[(w[k], 1.0), (z[k], -1.0)],
            0.0,
            f64::INFINITY,
        );
        // `e[k] = y[k]` stated by no row: `y = 1` forces `u = 1` then `e = 1`, `y = 0` forces
        // `v = 1` then `e = 0`. Probing finds it and the round substitutes `e[k]` out.
        b.add_constraint(
            format!("eq_a{k}"),
            &[(y[k], 1.0), (u[k], -1.0)],
            f64::NEG_INFINITY,
            0.0,
        );
        b.add_constraint(
            format!("eq_b{k}"),
            &[(u[k], 1.0), (e[k], -1.0)],
            f64::NEG_INFINITY,
            0.0,
        );
        b.add_constraint(
            format!("eq_c{k}"),
            &[(y[k], 1.0), (v[k], 1.0)],
            1.0,
            f64::INFINITY,
        );
        b.add_constraint(
            format!("eq_d{k}"),
            &[(v[k], 1.0), (e[k], 1.0)],
            f64::NEG_INFINITY,
            1.0,
        );
        let mut terms: Vec<_> = (0..4).map(|j| (x[j][k], 1.0)).collect();
        terms.push((w[k], 4.0));
        b.add_constraint(format!("nightcap{k}"), &terms, f64::NEG_INFINITY, 7.0);
    }
    let mut lp = b.build().unwrap();
    let mut types = vec![VarType::Continuous; 12];
    types.extend([VarType::Binary; 18]);
    lp.col_type = types;
    lp
}

fn opts(racers: usize, implied: ImpliedStrengthening) -> mip::Options {
    mip::Options {
        racers,
        // The rounds run in a restarted search or when probing before the search is asked for;
        // the test asks for it, so the rounds run on the first search, deterministically.
        probing: true,
        probing_race: false,
        implied_strengthening: implied,
        ..mip::Options::default()
    }
}

#[test]
fn the_pass_fires_and_the_optimum_holds() {
    let lp = facilities();
    let off = mip::solve(&lp, &opts(1, ImpliedStrengthening::Off));
    assert_eq!(off.status, mip::Status::Optimal);
    assert_eq!(off.implied_strengthened.coefficients, 0);
    assert_eq!(off.strengthened.coefficients, 0);
    assert_eq!(off.implied_aggregated, 0);
    for racers in [1, 3] {
        let on = mip::solve(&lp, &opts(racers, ImpliedStrengthening::Full));
        assert_eq!(on.status, mip::Status::Optimal, "{racers} racers");
        assert!(
            (on.objective - off.objective).abs() < 1e-9,
            "{racers} racers: {} against {}",
            on.objective,
            off.objective
        );
        assert!(
            incumbent::verify(&lp, &on.x, 1e-6, 1e-6).is_some(),
            "the point is feasible for the model as given"
        );
        // Non-vacuity: the activity pass takes the link rows' M (10 → 7) once probing bounds
        // the flows, and the implied pass the night rows' (−100 → −2).
        assert!(
            on.strengthened.coefficients >= 1
                && on.implied_strengthened.coefficients >= 1
                && on.implied_rounds >= 1,
            "{racers} racers: {:?}, {:?}, {} rounds",
            on.strengthened,
            on.implied_strengthened,
            on.implied_rounds
        );
        assert!(
            on.implied_aggregated >= 3,
            "{racers} racers: {} binaries substituted out",
            on.implied_aggregated
        );
    }
}
