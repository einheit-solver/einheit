//! Strengthening by probing's implications (`mip::Options::implied_strengthening`): on a model
//! whose big-M rows are loose but whose capacity rows bound each flow once its facility is open,
//! probing's up side implies the tighter bound, the pass writes it into the big-M coefficient,
//! and the search proves the same optimum as without it, at one racer and several; the point it
//! returns is feasible for the model as given.

#![cfg(feature = "mip")]

use einheit::lp::{Model, VarType};
use einheit::mip;
use einheit::mip::ImpliedStrengthening;
use einheit::mip::incumbent;
use einheit::model::ModelBuilder;

/// Three facilities of capacity 7, four customers with demands 3, 4, 2, 5 served by flows
/// `x[j][k] ∈ [0, 10]`: `Σ_k x[j][k] ≥ d_j`, `Σ_j x[j][k] ≤ 7·y[k]`, a loose link
/// `x[j][k] ≤ 10·y[k]` that the capacity row makes `x[j][k] ≤ 7·y[k]` once probing bounds the
/// flow at 7, and a night row `x[j][k] ≤ 5 + 100·z[k]` whose `z[k] = 1` side only another pair of
/// rows bounds, so only the implied pass tightens it.
fn facilities() -> Model {
    let demand = [3.0, 4.0, 2.0, 5.0];
    let open = [5.0, 6.0, 7.0];
    let mut b = ModelBuilder::new();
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
        workers: Some(racers),
        // The rounds run in a restarted search or when probing before the search is asked for;
        // the test asks for it, so the rounds run on the first search, deterministically.
        probing: true,
        probing_race: false,
        implied_strengthening: implied,
        // The pass before the search off: `strengthened` then counts the rounds' own activity
        // pass, which the arm without the rounds must leave at zero.
        coefficient_strengthening: false,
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

/// `n` binaries `x` with profits, and-rows `x_a + x_b − w ≤ 1` over pairs (taking both costs
/// `w`), and blockers `y` with a profit of their own, each excluding a few `x` through rows
/// `y + x_i ≤ 1`. A blocker at 1 forces its `x` to 0, which leaves the and-rows over two of them
/// slack by 1: the lifting step puts the blocker into those rows.
fn blocked_pairs(seed: u64) -> Model {
    let mut state = seed | 1;
    let mut draw = |k: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % k
    };
    let n = 6 + draw(3) as usize;
    let mut b = ModelBuilder::new();
    let x: Vec<_> = (0..n)
        .map(|i| b.add_var(format!("x{i}"), -(2.0 + draw(5) as f64), 0.0, 1.0))
        .collect();
    let mut columns = n;
    for a in 0..n {
        for c in a + 1..n {
            if draw(3) != 0 {
                continue;
            }
            let w = b.add_var(format!("w{a}_{c}"), 1.0 + draw(6) as f64, 0.0, 1.0);
            columns += 1;
            b.add_constraint(
                format!("and{a}_{c}"),
                &[(x[a], 1.0), (x[c], 1.0), (w, -1.0)],
                f64::NEG_INFINITY,
                1.0,
            );
        }
    }
    for k in 0..3 {
        let y = b.add_var(format!("y{k}"), -(3.0 + draw(6) as f64), 0.0, 1.0);
        columns += 1;
        for &xi in &x {
            if draw(2) == 0 {
                b.add_constraint(
                    format!("block{k}"),
                    &[(y, 1.0), (xi, 1.0)],
                    f64::NEG_INFINITY,
                    1.0,
                );
            }
        }
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; columns];
    lp
}

/// The lifting step of the rounds (`ImpliedStrengthening::Lift`): over random models of
/// blocked pairs it lifts rows, and the search proves the optimum it proves without the rounds,
/// at one racer and three, with a point feasible for the model as given.
#[test]
fn lifting_fires_and_the_optimum_holds() {
    let mut lifted = 0;
    for model in 0..40u64 {
        let lp = blocked_pairs(0x9e37_79b9_7f4a_7c15 ^ (model * 0x0001_0001));
        let off = mip::solve(&lp, &opts(1, ImpliedStrengthening::Off));
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        assert_eq!(off.implied_lifted, 0);
        for racers in [1, 3] {
            let on = mip::solve(&lp, &opts(racers, ImpliedStrengthening::Lift));
            let what = format!("model {model}, {racers} racers");
            assert_eq!(on.status, mip::Status::Optimal, "{what}");
            assert!(
                (on.objective - off.objective).abs() < 1e-9,
                "{what}: {} with lifting against {}",
                on.objective,
                off.objective
            );
            assert!(
                incumbent::verify(&lp, &on.x, 1e-6, 1e-6).is_some(),
                "{what}"
            );
            lifted += on.implied_lifted;
        }
    }
    assert!(
        lifted >= 40,
        "the rounds lifted {lifted} rows over 40 models"
    );
}

/// The lifting step in a search that races its probe: the lead previews the rounds when the
/// probe's record lifts rows, though it fixes nothing, and the preview's bound ends the search
/// or restarts it. Over the same models the optimum is the one without the rounds, and the
/// preview is read on some of them.
#[test]
fn a_racing_probe_that_lifts_rows_is_previewed_and_the_optimum_holds() {
    let mut previews = 0;
    for model in 0..40u64 {
        let lp = blocked_pairs(0x9e37_79b9_7f4a_7c15 ^ (model * 0x0001_0001));
        let off = mip::solve(&lp, &opts(1, ImpliedStrengthening::Off));
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        let on = mip::solve(
            &lp,
            &mip::Options {
                workers: Some(3),
                implied_strengthening: ImpliedStrengthening::Lift,
                ..mip::Options::default()
            },
        );
        assert_eq!(on.status, mip::Status::Optimal, "model {model}");
        assert!(
            (on.objective - off.objective).abs() < 1e-9,
            "model {model}: {} with a racing probe and lifting against {}",
            on.objective,
            off.objective
        );
        assert!(
            incumbent::verify(&lp, &on.x, 1e-6, 1e-6).is_some(),
            "model {model}"
        );
        previews += usize::from(on.restart_preview_bound.is_finite());
    }
    assert!(previews > 0, "no search previewed the rounds");
}

/// The rounds' probing on every thread of the budget (`mip::Options::implied_parallel`): over the
/// lifting step's models and the facilities model, at one and four racers, the optimum is the one
/// without the rounds, the point verifies, and the rounds ran on several threads where the search
/// had them.
#[test]
fn the_rounds_probed_on_several_threads_keep_the_optimum() {
    let mut models: Vec<Model> = (0..12u64)
        .map(|m| blocked_pairs(0x9e37_79b9_7f4a_7c15 ^ (m * 0x0001_0001)))
        .collect();
    models.push(facilities());
    let mut rounds = 0;
    for (k, lp) in models.iter().enumerate() {
        let off = mip::solve(lp, &opts(1, ImpliedStrengthening::Off));
        assert_eq!(off.status, mip::Status::Optimal, "model {k}");
        for racers in [1, 4] {
            let on = mip::solve(
                lp,
                &mip::Options {
                    implied_parallel: true,
                    ..opts(racers, ImpliedStrengthening::Lift)
                },
            );
            assert_eq!(
                on.status,
                mip::Status::Optimal,
                "model {k}, {racers} racers"
            );
            assert!(
                (on.objective - off.objective).abs() < 1e-9,
                "model {k}, {racers} racers: {} with the rounds on {racers} threads against {}",
                on.objective,
                off.objective
            );
            assert!(
                incumbent::verify(lp, &on.x, 1e-6, 1e-6).is_some(),
                "model {k}, {racers} racers"
            );
            if racers > 1 {
                rounds += on.implied_rounds;
            }
        }
    }
    assert!(rounds > 0, "the rounds never ran on several threads");
}
