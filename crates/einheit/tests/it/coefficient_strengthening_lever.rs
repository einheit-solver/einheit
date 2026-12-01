//! Coefficient strengthening before the search (`mip::Options::coefficient_strengthening`, on by
//! default): the pass shrinks a big-M row's coefficient and the search proves the same optimum as
//! without it; a row whose excess over its side is rounding stays as written; and on a battery of
//! random small models with decimal data the search with the pass reports what the search
//! without it reports, with presolve and without.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::incumbent;
use einheit::model::ModelBuilder;

use crate::common::decimal::{Lcg, decimal_model};

/// The search with the pass set to `on`, everything else at its default. One racer: the battery
/// compares two searches of one model, and one racer keeps each of them on one path.
fn opts(on: bool, presolve: bool) -> mip::Options {
    mip::Options {
        workers: Some(1),
        presolve,
        coefficient_strengthening: on,
        // A restart (the cutoff probe's bounds restart this model) runs probing's rounds, whose
        // own activity pass counts in `strengthened` too; off, the count is this pass's alone.
        implied_strengthening: mip::ImpliedStrengthening::Off,
        ..mip::Options::default()
    }
}

/// Four facilities with a fixed cost each and a flow `x[k] ∈ [0, 8]` behind a loose link
/// `x[k] ≤ 100·y[k]`; the flows cover a demand of 20. The pass takes each 100 to 8.
fn fixed_charge() -> Model {
    let fixed = [7.0, 5.0, 9.0, 6.0];
    let unit = [1.0, 2.0, 0.5, 1.5];
    let mut b = ModelBuilder::new();
    let x: Vec<_> = (0..4)
        .map(|k| b.add_var(format!("x{k}"), unit[k], 0.0, 8.0))
        .collect();
    let y: Vec<_> = (0..4)
        .map(|k| b.add_var(format!("y{k}"), fixed[k], 0.0, 1.0))
        .collect();
    for k in 0..4 {
        b.add_constraint(
            format!("link{k}"),
            &[(x[k], 1.0), (y[k], -100.0)],
            f64::NEG_INFINITY,
            0.0,
        );
    }
    let terms: Vec<_> = x.iter().map(|&v| (v, 1.0)).collect();
    b.add_constraint("demand", &terms, 20.0, f64::INFINITY);
    let mut lp = b.build().unwrap();
    let mut types = vec![VarType::Continuous; 4];
    types.extend([VarType::Binary; 4]);
    lp.col_type = types;
    lp
}

/// Maximize `3a + 3b + c` over binaries with `0.1a + 0.2b ≤ 0.3` and `2a + 2b + 3c ≤ 5.5`. In
/// binary floating point `0.1 + 0.2` exceeds `0.3` by one rounding error, so the first row's
/// maximum activity is above its side by `5.6e-17`: the row is redundant, `(1, 1, 0)` is
/// feasible, and the optimum is 6. The second row keeps the root fractional.
fn tenths() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let a = b.add_var("a", 3.0, 0.0, 1.0);
    let c = b.add_var("b", 3.0, 0.0, 1.0);
    let d = b.add_var("c", 1.0, 0.0, 1.0);
    b.add_constraint("tenths", &[(a, 0.1), (c, 0.2)], f64::NEG_INFINITY, 0.3);
    b.add_constraint(
        "cap",
        &[(a, 2.0), (c, 2.0), (d, 3.0)],
        f64::NEG_INFINITY,
        5.5,
    );
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 3];
    lp
}

#[test]
fn the_pass_is_the_default() {
    assert!(mip::Options::default().coefficient_strengthening);
}

#[test]
fn the_pass_fires_on_a_big_m_row_and_the_optimum_holds() {
    let lp = fixed_charge();
    for presolve in [false, true] {
        let off = mip::solve(&lp, &opts(false, presolve));
        let on = mip::solve(&lp, &opts(true, presolve));
        assert_eq!(off.status, mip::Status::Optimal, "presolve {presolve}");
        assert_eq!(on.status, mip::Status::Optimal, "presolve {presolve}");
        assert!(
            (on.objective - off.objective).abs() < 1e-9,
            "presolve {presolve}: {} against {}",
            on.objective,
            off.objective
        );
        assert!(
            incumbent::verify(&lp, &on.x, 1e-6, 1e-6).is_some(),
            "presolve {presolve}: the point holds on the model as given"
        );
        assert_eq!(off.strengthened.coefficients, 0, "presolve {presolve}");
    }
    // Non-vacuity, on the model as written: the four big-Ms are what the pass changes.
    let on = mip::solve(&lp, &opts(true, false));
    assert!(
        on.strengthened.coefficients >= 4 && on.strengthened.rows >= 4,
        "{:?}",
        on.strengthened
    );
}

/// The pin of a wrong answer: without the tolerance on a row's excess the pass rewrote the
/// tenths row to coefficients of `5.6e-17`, the LP read the rewritten row as `a + b ≤ 1.5`, and
/// the search on the model as written reported 4 as the optimum.
#[test]
fn a_row_whose_excess_is_rounding_does_not_cut_off_the_optimum() {
    let lp = tenths();
    for presolve in [false, true] {
        let off = mip::solve(&lp, &opts(false, presolve));
        assert_eq!(off.status, mip::Status::Optimal, "presolve {presolve}");
        assert!((off.objective - 6.0).abs() < 1e-9, "presolve {presolve}");
        let on = mip::solve(&lp, &opts(true, presolve));
        assert_eq!(on.status, mip::Status::Optimal, "presolve {presolve}");
        assert!(
            (on.objective - 6.0).abs() < 1e-9,
            "presolve {presolve}: the pass moved the optimum to {}",
            on.objective
        );
    }
    // Non-vacuity: the pass does run on this model, on the capacity row and on it alone.
    let on = mip::solve(&lp, &opts(true, false));
    assert_eq!(
        (on.strengthened.coefficients, on.strengthened.rows),
        (3, 1),
        "the capacity row's three coefficients"
    );
}

/// The toy models other tests count nodes, probes, pump LPs and cut rounds on. The pass rewrites
/// their rows until the root LP is integral, which is why those tests set it off; here each
/// keeps its optimum with it.
fn toys() -> Vec<(&'static str, Model, f64)> {
    let build =
        |maximize: bool, costs: &[f64], upper: f64, row: &[f64], lo: f64, hi: f64, ty: VarType| {
            let mut b = ModelBuilder::new();
            if maximize {
                b.sense(Sense::Maximize);
            }
            let vars: Vec<_> = costs
                .iter()
                .enumerate()
                .map(|(j, &c)| b.add_var(format!("x{j}"), c, 0.0, upper))
                .collect();
            let terms: Vec<_> = vars.iter().zip(row).map(|(&v, &a)| (v, a)).collect();
            b.add_constraint("row", &terms, lo, hi);
            let mut lp = b.build().unwrap();
            lp.col_type = vec![ty; costs.len()];
            lp
        };
    let inf = f64::INFINITY;
    vec![
        // max 3x + 2y, 3x + 4y ≤ 6: the pump's, the plugins' and the driver's knapsack.
        (
            "knapsack",
            build(
                true,
                &[3.0, 2.0],
                1.0,
                &[3.0, 4.0],
                -inf,
                6.0,
                VarType::Binary,
            ),
            3.0,
        ),
        // max x + y, 2x + 2y ≤ 3: the root walk's.
        (
            "half knapsack",
            build(
                true,
                &[1.0, 1.0],
                1.0,
                &[2.0, 2.0],
                -inf,
                3.0,
                VarType::Binary,
            ),
            1.0,
        ),
        // min −x − 2y, x + y ≤ 3.5 over integers in [0, 3]: the general-integer case.
        (
            "general integer",
            build(
                false,
                &[-1.0, -2.0],
                3.0,
                &[1.0, 1.0],
                -inf,
                3.5,
                VarType::Integer,
            ),
            -6.0,
        ),
        // min x + y, x + y ≥ 1.5 over integers in [0, 2]: the dive's cover.
        (
            "cover",
            build(
                false,
                &[1.0, 1.0],
                2.0,
                &[1.0, 1.0],
                1.5,
                inf,
                VarType::Integer,
            ),
            2.0,
        ),
    ]
}

#[test]
fn the_toy_models_keep_their_optimum() {
    let mut rewritten = 0;
    for (name, lp, want) in toys() {
        for presolve in [false, true] {
            for on in [false, true] {
                let got = mip::solve(&lp, &opts(on, presolve));
                let what = format!("{name}, pass {on}, presolve {presolve}");
                assert_eq!(got.status, mip::Status::Optimal, "{what}");
                assert!(
                    (got.objective - want).abs() < 1e-9,
                    "{what}: {} against {want}",
                    got.objective
                );
                if on && !presolve {
                    rewritten += usize::from(got.strengthened.coefficients > 0);
                }
            }
        }
    }
    // Non-vacuity: the two binary knapsacks are rewritten (`x + y ≤ 1`).
    assert!(
        rewritten >= 2,
        "the pass rewrote {rewritten} of the toy models"
    );
}

/// What a battery saw, for its non-vacuity checks.
#[derive(Default)]
struct Seen {
    /// Models the pass changed a coefficient on, in the search of the model as written.
    fired: usize,
    /// Models with a one-sided row whose excess is rounding.
    rounding: usize,
    /// Models both searches proved.
    optimal: usize,
    /// Models without a continuous column, held to their enumerated optimum as well.
    enumerated: usize,
}

/// Solve `count` random models four ways (the pass off and on, without presolve and with it)
/// and hold every search to the answer of the search without the pass and without presolve.
/// Every model that fails is reported, up to twenty, so one run names the whole finding.
fn battery(seed: u64, count: usize) -> Seen {
    let mut rng = Lcg(seed);
    let mut seen = Seen::default();
    let mut wrong: Vec<String> = Vec::new();
    for index in 0..count {
        let (lp, rounding_row, enumerated) = decimal_model(&mut rng);
        seen.rounding += usize::from(rounding_row);
        let oracle = mip::solve(&lp, &opts(false, false));
        // The planted point is feasible and every column is boxed, so the model has an optimum.
        if oracle.status != mip::Status::Optimal {
            wrong.push(format!(
                "model {index}: the search without the pass ends {:?}",
                oracle.status
            ));
            continue;
        }
        seen.optimal += 1;
        // The differential holds the other three searches to this one; the enumeration holds
        // this one to the truth, where a wrong answer all four share would otherwise pass.
        if let Some(want) = enumerated {
            seen.enumerated += 1;
            if (oracle.objective - want).abs() > 1e-6 * want.abs().max(1.0) {
                wrong.push(format!(
                    "model {index}: the search without the pass reports {} against the \
                     enumerated {want}",
                    oracle.objective
                ));
            }
        }
        for (on, presolve) in [(true, false), (false, true), (true, true)] {
            let got = mip::solve(&lp, &opts(on, presolve));
            let what = format!("model {index}, pass {on}, presolve {presolve}");
            let scale = oracle.objective.abs().max(1.0);
            if got.status != mip::Status::Optimal {
                wrong.push(format!("{what}: ends {:?}", got.status));
            } else if (got.objective - oracle.objective).abs() > 1e-6 * scale {
                wrong.push(format!(
                    "{what}: {} against {}",
                    got.objective, oracle.objective
                ));
            } else if incumbent::verify(&lp, &got.x, 1e-6, 1e-6).is_none() {
                wrong.push(format!("{what}: the point fails the model as given"));
            }
            if on && !presolve {
                seen.fired += usize::from(got.strengthened.coefficients > 0);
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} findings in {count} models:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(20)].join("\n")
    );
    eprintln!(
        "{count} models: the pass fired on {}, {} hold a row whose excess is rounding, {} are \
         held to an enumerated optimum",
        seen.fired, seen.rounding, seen.enumerated
    );
    seen
}

/// The first 2,500 models of this stream hold both wrong answers the battery found when the
/// default was flipped: model 400 (the pass rewrote a row whose excess was rounding) and model
/// 2192 (a lifted cover cut read the rounding in a rewritten row's side as a margin).
#[test]
fn the_search_with_the_pass_reports_what_the_search_without_it_reports() {
    let seen = battery(0x00c0_ffee, 2_500);
    // Non-vacuity: the battery holds models the pass rewrites and models whose rows it must
    // leave alone, in numbers that do not depend on one draw.
    assert_eq!(seen.optimal, 2_500);
    assert!(seen.fired >= 600, "the pass fired on {} models", seen.fired);
    assert!(
        seen.rounding >= 120,
        "{} models hold a row whose excess is rounding",
        seen.rounding
    );
    assert!(
        seen.enumerated >= 300,
        "{} models are held to an enumerated optimum",
        seen.enumerated
    );
}

#[test]
#[ignore = "thirty thousand models; nightly --run-ignored all"]
fn the_search_with_the_pass_reports_what_the_search_without_it_reports_at_scale() {
    let seen = battery(0x5eed_c0ef, 30_000);
    assert!(
        seen.fired >= 7_500,
        "the pass fired on {} models",
        seen.fired
    );
    assert!(
        seen.rounding >= 1_500,
        "{} models hold a row whose excess is rounding",
        seen.rounding
    );
}
