//! Lever gate for the root feasibility pump — the two arms of the correctness gate for a
//! non-bit-identical lever: a **same-optimum oracle** (a heuristic incumbent may change the search
//! path, never the answer) and a **non-vacuity arm** (a public observable — `heur_incumbents` /
//! `fp_pumps` — proves the pump actually fired and installed).

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// max 3x + 2y  s.t.  3x + 4y ≤ 6,  x, y binary — fractional root (x=1, y=3/4), optimum 3 at
/// (1, 0). The pump's trajectory on it: round → (1,1) infeasible → distance-LP reproduces the
/// root vertex → cycle-break flips the fractional coord → (1,0) verifies. A whole-pipeline
/// exercise (rounding, pump LP, cycle detection, perturbation, original-model verify) on 2 vars.
fn knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, 1.0);
    let y = b.add_var("y", 2.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], f64::NEG_INFINITY, 6.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2];
    lp
}

/// min −x − 2y  s.t.  x + y ≤ 3.5,  x, y ∈ [0, 3] integer — the general-integer case, optimum −6.
fn general_integer() -> Model {
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", -1.0, 0.0, 3.0);
    let y = b.add_var("y", -2.0, 0.0, 3.0);
    b.add_constraint("cap", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 3.5);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];
    lp
}

fn on() -> mip::Options {
    mip::Options {
        // The classic pump rounding to nearest: the propagation rounding (its default) cracks the
        // knapsack before any pump LP, and these tests count the pump LPs.
        pumps: vec![mip::fp::PumpConfig {
            rounding: mip::fp::PumpRounding::Nearest,
            ..mip::fp::PumpConfig::default()
        }],
        // Fix-and-propagate off: it runs first at the root and would install the knapsack's
        // incumbent before the pump, and these tests count what the pump does.
        fix_propagate: false,
        // Root cuts off: the loop closes the knapsack's root, and the pump needs a fractional one.
        root_cuts: false,
        // The heuristics queue off: on it the pump runs beside the racers, and the tree closes
        // the knapsack before a racer takes the root's point; these tests count the pump's work.
        heuristic_queue: false,
        // Coefficient strengthening off: it rewrites the knapsack's row to `x + y ≤ 1`, whose
        // root LP is integral, and the pump needs a fractional one.
        coefficient_strengthening: false,
        ..mip::Options::default()
    }
}

#[test]
fn same_optimum_oracle_pump_never_changes_the_answer() {
    // Arm 1: ON and OFF must land on the SAME proven optimum — a heuristic incumbent may only
    // reshape the path (pruning earlier), never the reported answer.
    for lp in [knapsack(), general_integer()] {
        // Root cuts and coefficient strengthening off in both arms, as `on` has them. Feasibility
        // jump and Local-MIP off: they run on the heuristics worker, which `on` has no queue for,
        // and would hand this arm a point early.
        let off = mip::solve(
            &lp,
            &mip::Options {
                // The pump is on by default; the arm without it turns it off.
                pumps: vec![],
                root_cuts: false,
                coefficient_strengthening: false,
                feasibility_jump: false,
                local_mip: false,
                ..mip::Options::default()
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        let on = mip::solve(
            &lp,
            &on().with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(off.status, mip::Status::Optimal);
        assert_eq!(on.status, mip::Status::Optimal);
        assert!(
            (on.objective - off.objective).abs() < 1e-9,
            "pump changed the answer: ON {} vs OFF {}",
            on.objective,
            off.objective
        );
        assert!((on.dual_bound - off.dual_bound).abs() < 1e-9);
        // The pump can only ADD pruning power: never more nodes than the blind run.
        assert!(
            on.nodes <= off.nodes,
            "pump run took MORE nodes ({} vs {})",
            on.nodes,
            off.nodes
        );
    }
}

#[test]
fn non_vacuity_pump_fires_and_installs_on_the_knapsack() {
    // Arm 2: the public observables prove the lever actually ran. On the knapsack the root is
    // fractional with no incumbent, so the pump MUST fire; its trajectory (see `knapsack` docs)
    // reaches the true optimum (1, 0), so it must also install.
    let sol = mip::solve(
        &knapsack(),
        &on().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!(sol.fp_pumps >= 1, "pump never re-solved a distance LP");
    assert_eq!(
        sol.heur_incumbents, 1,
        "pump found no incumbent on an instance it provably cracks"
    );
    // The pump incumbent is a real feasible point, never better than the true optimum.
    assert!((sol.objective - 3.0).abs() < 1e-9);
}

#[test]
fn off_is_inert() {
    // Off (no pump): the observables are hard zero — the lever costs nothing off.
    // Fix-and-propagate, feasibility jump and Local-MIP off: each installs an incumbent
    // `heur_incumbents` counts.
    let sol = mip::solve(
        &knapsack(),
        &mip::Options {
            pumps: vec![],
            fix_propagate: false,
            feasibility_jump: false,
            local_mip: false,
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.heur_incumbents, 0);
    assert_eq!(sol.fp_pumps, 0);
}

#[test]
fn pump_respects_an_expired_time_budget() {
    // A pump under an already-expired budget must return without claiming anything; the solve
    // exits as the honest TimeLimit it is.
    let opts = mip::Options {
        pumps: vec![mip::fp::PumpConfig::default()],
        time_limit: Some(1e-9),
        ..mip::Options::default()
    };
    let sol = mip::solve(
        &knapsack(),
        &opts
            .clone()
            .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::TimeLimit);
}

#[test]
fn integer_infeasible_model_yields_no_pump_incumbent() {
    // 0.4 ≤ x ≤ 0.6, x binary: no integer point exists. The pump must burn its budget and find
    // nothing (a heuristic can never manufacture feasibility), and the proof still closes.
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 0.0, 1.0);
    b.add_constraint("band", &[(x, 1.0)], 0.4, 0.6);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary];

    let sol = mip::solve(
        &lp,
        &on().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Infeasible);
    assert_eq!(sol.heur_incumbents, 0);
}

#[test]
fn every_pump_variant_fires_and_never_changes_the_answer() {
    // Each pump variant beside the classic one lands on the optimum the search without the pump
    // proves (same-optimum oracle), and runs the pump on the knapsack, whose root it reaches
    // fractional with no incumbent (non-vacuity).
    for (lp, fires) in [(knapsack(), true), (general_integer(), false)] {
        let off = mip::solve(
            &lp,
            &mip::Options {
                // The pump is on by default; the arm without it turns it off.
                pumps: vec![],
                root_cuts: false,
                // As `on` has it: both arms search the model as written.
                coefficient_strengthening: false,
                feasibility_jump: false,
                ..mip::Options::default()
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        for loss in [
            mip::fp::PumpVariant::Dp2,
            mip::fp::PumpVariant::Dp3,
            mip::fp::PumpVariant::Dp4,
            mip::fp::PumpVariant::Exp,
            mip::fp::PumpVariant::PenaltyAdd,
            mip::fp::PumpVariant::PenaltyMul,
        ] {
            let on = mip::solve(
                &lp,
                &mip::Options {
                    pumps: vec![mip::fp::PumpConfig::of(loss)],
                    ..on()
                }
                .with_brancher(mip::BranchingRule::most_fractional()),
            );
            assert_eq!(on.status, mip::Status::Optimal, "{loss:?}");
            assert!(
                !fires || on.fp_pumps >= 1,
                "{loss:?}: the pump never solved a pump LP"
            );
            assert!(
                (on.objective - off.objective).abs() < 1e-9,
                "{loss:?} changed the answer: {} vs {}",
                on.objective,
                off.objective
            );
        }
    }
}

#[test]
fn the_round_budget_caps_the_pump_lps() {
    // On the knapsack the first pump LP reproduces the fractional root vertex (its blend weight
    // is all objective), so a one-round pump solves exactly one LP; the default budget
    // cracks it (`non_vacuity_pump_fires_and_installs_on_the_knapsack`).
    for loss in [
        mip::fp::PumpVariant::Classic,
        mip::fp::PumpVariant::Dp4,
        mip::fp::PumpVariant::PenaltyMul,
    ] {
        let sol = mip::solve(
            &knapsack(),
            &mip::Options {
                // Rounding to nearest: the propagation rounding cracks the knapsack before any
                // pump LP.
                pumps: vec![mip::fp::PumpConfig {
                    rounds: 1,
                    rounding: mip::fp::PumpRounding::Nearest,
                    ..mip::fp::PumpConfig::of(loss)
                }],
                ..on()
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(sol.status, mip::Status::Optimal);
        assert_eq!(sol.fp_pumps, 1, "{loss:?}");
    }
}

#[test]
fn the_propagation_rounding_finds_the_knapsack_point_without_a_pump_lp() {
    // The knapsack's root is (1, 3/4). Rounded to nearest, (1, 1) breaks the row and the pump
    // needs LPs. Propagated, x = 1 leaves 4y ≤ 3, which fixes the binary y at 0, and the rounding
    // (1, 0) is the optimum before any pump LP (non-vacuity of the setting).
    let near = mip::solve(
        &knapsack(),
        &on().with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert!(near.fp_pumps >= 1);
    for variant in [mip::fp::PumpVariant::Classic, mip::fp::PumpVariant::Dp2] {
        let sol = mip::solve(
            &knapsack(),
            &mip::Options {
                pumps: vec![mip::fp::PumpConfig {
                    rounding: mip::fp::PumpRounding::Propagate,
                    ..mip::fp::PumpConfig::of(variant)
                }],
                ..on()
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(sol.status, mip::Status::Optimal, "{variant:?}");
        assert_eq!(sol.fp_found, 1, "{variant:?}");
        assert_eq!(sol.fp_pumps, 0, "{variant:?}");
        assert!((sol.objective - 3.0).abs() < 1e-9, "{variant:?}");
    }
}

#[test]
fn the_propagation_rounding_never_changes_the_answer() {
    // Same-optimum oracle on both models, the general-integer one included.
    for lp in [knapsack(), general_integer()] {
        let off = mip::solve(
            &lp,
            &mip::Options {
                // The pump is on by default; the arm without it turns it off.
                pumps: vec![],
                root_cuts: false,
                // As `on` has it: both arms search the model as written.
                coefficient_strengthening: false,
                feasibility_jump: false,
                ..mip::Options::default()
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        let on = mip::solve(
            &lp,
            &mip::Options {
                pumps: vec![mip::fp::PumpConfig {
                    rounding: mip::fp::PumpRounding::Propagate,
                    ..mip::fp::PumpConfig::default()
                }],
                ..on()
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(on.status, mip::Status::Optimal);
        assert!((on.objective - off.objective).abs() < 1e-9);
    }
}
