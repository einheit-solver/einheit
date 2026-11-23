use super::*;
use crate::lp::simplex;
use crate::model::{ModelBuilder, Sense, mps};

fn fixture(name: &str) -> Model {
    let path = format!("{}/tests/fixtures/{name}.mps", env!("CARGO_MANIFEST_DIR"));
    mps::parse_mps(&std::fs::read_to_string(&path).expect("fixture")).expect("parse")
}

fn no_crossover() -> IpmOptions {
    IpmOptions {
        crossover: false,
        ..IpmOptions::default()
    }
}

/// The interior-point method agrees with the dual simplex on `lp`, with and without crossover,
/// and the crossover's result is a basic solution.
fn agrees_with_simplex(lp: &Model, rel_tol: f64) {
    agrees_with_simplex_on(lp, rel_tol, &[KktChoice::Normal, KktChoice::Augmented]);
}

fn agrees_with_simplex_on(lp: &Model, rel_tol: f64, systems: &[KktChoice]) {
    let reference = simplex::solve(lp, &Options::default());
    assert_eq!(reference.status, Status::Optimal);
    let scale = 1.0 + reference.objective.abs();

    // Without crossover an iterate that stalls short of the tolerance is not claimed optimal: the
    // simplex takes over, so either way the answer must match.
    let interior = solve(lp, &Options::default(), &no_crossover());
    assert_eq!(interior.status, Status::Optimal);
    assert!(interior.ipm.is_some());
    assert!(
        (interior.objective - reference.objective).abs() <= rel_tol * scale,
        "interior {} vs simplex {}",
        interior.objective,
        reference.objective
    );

    for &system in systems {
        let opts = IpmOptions {
            system,
            ..IpmOptions::default()
        };
        let crossed = solve(lp, &Options::default(), &opts);
        assert_eq!(crossed.status, Status::Optimal);
        let rep = crossed.ipm.as_ref().expect("report");
        assert!(rep.converged && !rep.fell_back, "{system:?}: {rep:?}");
        assert!(
            (crossed.objective - reference.objective).abs() <= 1e-9 * scale,
            "{system:?}: crossover {} vs simplex {}",
            crossed.objective,
            reference.objective
        );
    }
}

#[test]
fn a_two_variable_maximization() {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
    let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
    b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
    let lp = b.build().unwrap();
    let sol = solve_model(&lp, &Options::default(), &no_crossover());
    assert_eq!(sol.status, Status::Optimal);
    assert!((sol.objective - 12.0).abs() < 1e-6, "{}", sol.objective);
    agrees_with_simplex(&lp, 1e-7);
}

#[test]
fn boxed_free_and_ranged() {
    // min x - 2y + z  s.t.  1 <= x + y <= 3,  y - z = 0.5,  0 <= x <= 2,  -1 <= y <= 1,  z free
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 0.0, 2.0);
    let y = b.add_var("y", -2.0, -1.0, 1.0);
    let z = b.add_var("z", 1.0, f64::NEG_INFINITY, f64::INFINITY);
    b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 1.0, 3.0);
    b.add_constraint("e", &[(y, 1.0), (z, -1.0)], 0.5, 0.5);
    let lp = b.build().unwrap();
    // Presolve solves this model outright, so drive the interior-point method on it directly.
    let sol = solve_model(&lp, &Options::default(), &no_crossover());
    assert_eq!(sol.status, Status::Optimal);
    assert!((sol.objective + 1.5).abs() < 1e-7, "{}", sol.objective);
    let sol = solve_model(&lp, &Options::default(), &IpmOptions::default());
    assert_eq!(sol.status, Status::Optimal);
    assert!((sol.objective + 1.5).abs() < 1e-9, "{}", sol.objective);
    assert!(
        sol.ipm
            .as_ref()
            .is_some_and(|r| r.converged && !r.fell_back)
    );
}

#[test]
fn an_infeasible_model_falls_back_and_is_certified() {
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", 1.0, 0.0, f64::INFINITY);
    let y = b.add_var("y", 1.0, 0.0, f64::INFINITY);
    b.add_constraint("a", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
    b.add_constraint("b", &[(x, 1.0), (y, 1.0)], 2.0, f64::INFINITY);
    let lp = b.build().unwrap();
    let sol = solve_model(&lp, &Options::default(), &IpmOptions::default());
    assert_eq!(sol.status, Status::Infeasible);
}

#[test]
fn an_unbounded_model_falls_back_and_is_certified() {
    let mut b = ModelBuilder::new();
    let x = b.add_var("x", -1.0, 0.0, f64::INFINITY);
    let y = b.add_var("y", 0.0, 0.0, f64::INFINITY);
    b.add_constraint("a", &[(x, 1.0), (y, -1.0)], f64::NEG_INFINITY, 1.0);
    let lp = b.build().unwrap();
    let sol = solve_model(&lp, &Options::default(), &IpmOptions::default());
    assert_eq!(sol.status, Status::Unbounded);
}

#[test]
fn netlib_afiro() {
    agrees_with_simplex(&fixture("afiro"), 1e-7);
}

#[test]
fn netlib_adlittle() {
    agrees_with_simplex(&fixture("adlittle"), 1e-7);
}

#[test]
fn netlib_25fv47() {
    agrees_with_simplex(&fixture("25fv47"), 1e-6);
}

#[test]
fn netlib_degen3() {
    agrees_with_simplex(&fixture("degen3"), 1e-6);
}

#[test]
fn netlib_greenbea() {
    // The augmented system's regularized pivots stall greenbea's primal residual near 1e-5
    // (columns drifting to 3e8 along the optimal face); the cost model picks the normal
    // equations here, and the forced augmented system is the open weakness, not the default.
    agrees_with_simplex_on(&fixture("greenbea"), 1e-6, &[KktChoice::Normal]);
}

#[test]
fn netlib_80bau3b() {
    agrees_with_simplex(&fixture("80bau3b"), 1e-6);
}

/// Under its small static regularization the augmented system's factorization breaks down near
/// the optimum on the `qap10` root: its pivots cancel and lose their sign, and the iterations end
/// in a NaN. A run that breaks down is run again under the raised regularization.
#[test]
fn a_broken_down_augmented_run_converges_under_the_raised_regularization() {
    let opts = IpmOptions {
        system: KktChoice::Augmented,
        ..no_crossover()
    };
    let sol = solve(&fixture("node-lp-root-qap10"), &Options::default(), &opts);
    let rep = sol.ipm.as_ref().expect("report");
    assert!(rep.converged && !rep.fell_back, "{rep:?}");
    assert!(rep.regularization_escalated, "never escalated");
}

#[test]
fn a_maximization_fixture() {
    agrees_with_simplex(&fixture("maximize"), 1e-7);
}

#[test]
fn the_primal_warm_entry_finishes_from_an_optimal_basis_without_pivots() {
    let lp = fixture("afiro");
    let opts = Options {
        presolve: simplex::PresolveMode::Off,
        scale: false,
        ..Options::default()
    };
    let cold = simplex::solve(&lp, &opts);
    assert_eq!(cold.status, Status::Optimal);
    let warm = simplex::WarmStart {
        basis: &cold.var_status,
        bound_changes: &[],
    };
    let again = simplex::reoptimize_primal(&lp, &warm, &opts);
    assert_eq!(again.status, Status::Optimal);
    assert_eq!(again.iters, 0);
    assert!((again.objective - cold.objective).abs() <= 1e-9 * (1.0 + cold.objective.abs()));
    // From the all-logical statement it still reaches the same optimum.
    let n = lp.num_cols();
    let slack: Vec<_> = (0..n + lp.num_rows())
        .map(|k| {
            if k < n {
                crate::lp::solution::BasisStatus::NonbasicLower
            } else {
                crate::lp::solution::BasisStatus::Basic
            }
        })
        .collect();
    let warm = simplex::WarmStart {
        basis: &slack,
        bound_changes: &[],
    };
    let from_slack = simplex::reoptimize_primal(&lp, &warm, &opts);
    assert_eq!(from_slack.status, Status::Optimal);
    assert!((from_slack.objective - cold.objective).abs() <= 1e-9 * (1.0 + cold.objective.abs()));
}

#[test]
fn the_raced_primal_push_agrees_with_simplex() {
    // The crossover before the complementary start, still selectable: the guess against the
    // primal push alone.
    let opts = IpmOptions {
        crossover_complementary: false,
        ..IpmOptions::default()
    };
    for name in [
        "afiro", "adlittle", "25fv47", "degen3", "80bau3b", "maximize",
    ] {
        let lp = fixture(name);
        let reference = simplex::solve(&lp, &Options::default());
        let sol = solve(&lp, &Options::default(), &opts);
        assert_eq!(sol.status, Status::Optimal, "{name}");
        let scale = 1.0 + reference.objective.abs();
        assert!(
            (sol.objective - reference.objective).abs() <= 1e-9 * scale,
            "{name}: raced push {} vs simplex {}",
            sol.objective,
            reference.objective
        );
    }
}

#[test]
fn the_complementary_crossover_agrees_with_simplex() {
    let opts = IpmOptions {
        crossover_complementary: true,
        ..IpmOptions::default()
    };
    let mut pushed = 0;
    for name in [
        "afiro", "adlittle", "25fv47", "degen3", "greenbea", "80bau3b", "maximize",
    ] {
        let lp = fixture(name);
        let reference = simplex::solve(&lp, &Options::default());
        assert_eq!(reference.status, Status::Optimal);
        let scale = 1.0 + reference.objective.abs();
        let sol = solve(&lp, &Options::default(), &opts);
        assert_eq!(sol.status, Status::Optimal, "{name}");
        let rep = sol.ipm.as_ref().expect("report");
        assert!(rep.converged && !rep.fell_back, "{name}: {rep:?}");
        assert!(
            (sol.objective - reference.objective).abs() <= 1e-9 * scale,
            "{name}: complementary crossover {} vs simplex {}",
            sol.objective,
            reference.objective
        );
        pushed += rep.crossover_superbasics + rep.crossover_pushes as usize;
    }
    // The pushes ran: some fixture started with variables off their bounds or exchanged.
    assert!(pushed > 0);
}

#[test]
fn a_losing_normal_equations_split_allocates_no_factor() {
    // chain-probe-append: the normal equations are analyzed (their pattern is within budget) and
    // lose to the augmented system. Only the winner may allocate its factor; the loser's can be
    // far larger than anything the solve uses (support10's: 12.6 GB, past an 8 GiB cap).
    let lp = fixture("chain-probe-append");
    let form = IpmForm::of(&lp);
    let before = super::cholesky::NUMERIC_BUILDS.with(std::cell::Cell::get);
    let kkt = KktSolver::new(&form, KktChoice::Auto);
    let built = super::cholesky::NUMERIC_BUILDS.with(std::cell::Cell::get) - before;
    assert_eq!(kkt.kind(), "augmented");
    assert_eq!(built, 1, "factors allocated: {built}");
}

/// A model whose rows are all inequalities, far more rows than columns: the shape the
/// column-space normal equations are for.
fn tall_inequalities() -> Model {
    let mut b = ModelBuilder::new();
    let n = 12;
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), 1.0 + (j % 3) as f64, 0.0, 10.0))
        .collect();
    for i in 0..200 {
        let row: Vec<_> = (0..4)
            .map(|t| (vars[(i * 7 + t * 5) % n], 1.0 + ((i + t) % 4) as f64))
            .collect();
        b.add_constraint(format!("r{i}"), &row, 1.0 + (i % 5) as f64, f64::INFINITY);
    }
    b.build().unwrap()
}

#[test]
fn the_column_space_system_solves_an_all_inequality_model() {
    let lp = tall_inequalities();
    let form = IpmForm::of(&lp);
    assert_eq!(KktSolver::new(&form, KktChoice::Column).kind(), "column");
    // The automatic choice takes it: its matrix is 12 x 12 against 200 x 200.
    assert_eq!(KktSolver::new(&form, KktChoice::Auto).kind(), "column");
    agrees_with_simplex_on(&lp, 1e-7, &[KktChoice::Column, KktChoice::Normal]);
}

#[test]
fn the_column_space_system_falls_back_on_an_equality_row() {
    // 25fv47 has equality rows, so the forced column-space system is the normal equations.
    let lp = fixture("25fv47");
    let form = IpmForm::of(&lp);
    assert_eq!(KktSolver::new(&form, KktChoice::Column).kind(), "normal");
    agrees_with_simplex_on(&lp, 1e-6, &[KktChoice::Column]);
}

#[test]
fn a_normal_equations_system_switches_to_the_augmented_system_once() {
    let form = IpmForm::of(&fixture("25fv47"));
    let mut kkt = KktSolver::new(&form, KktChoice::Normal);
    let mut switched = false;
    assert!(switch_to_augmented(&form, &mut kkt, &mut switched));
    assert_eq!(kkt.kind(), "augmented");
    // Once only, and never away from the augmented system.
    assert!(!switch_to_augmented(&form, &mut kkt, &mut switched));
    let mut aug = KktSolver::new(&form, KktChoice::Augmented);
    let mut fresh = false;
    assert!(!switch_to_augmented(&form, &mut aug, &mut fresh));
}

/// A controller on the options stops the interior-point iterations at its first poll: the solve
/// ends unconcluded, `Stopped`, naming the controller, without crossover or a simplex fallback.
/// Before the iterations polled the controllers only the deadline could stop them, so a caller
/// racing the method against another could not call it off.
#[test]
fn a_controller_stops_the_iterations() {
    struct Halt;
    impl simplex::Controller for Halt {
        fn name(&self) -> &str {
            "halt"
        }
        fn poll(&self, _progress: &simplex::Progress) -> simplex::Control {
            simplex::Control::Stop
        }
    }
    let lp = fixture("afiro");
    let opts = Options {
        callbacks: simplex::Callbacks::new().control(Halt),
        ..Options::default()
    };
    let sol = solve_model(&lp, &opts, &IpmOptions::default());
    assert_eq!(sol.status, Status::IterationLimit);
    assert_eq!(sol.stop_reason, StopReason::Stopped);
    assert_eq!(sol.stopped_by.as_deref(), Some("halt"));
    let report = sol.ipm.expect("the interior report");
    assert!(!report.converged && !report.fell_back);
}

/// Iterations that stop short of the tolerance and hand their best iterate to the crossover say
/// so: `handed_off` is set beside `converged`, and a run that reached its tolerance reads
/// `handed_off` false. Before the flag a handed-off run read exactly as a converged one.
#[test]
fn a_handoff_to_the_crossover_is_reported_as_one() {
    let lp = fixture("afiro");
    // A tolerance of zero is never met, so the iterations stall near the optimum and hand off.
    let unreachable = IpmOptions {
        tolerance: 0.0,
        ..IpmOptions::default()
    };
    let sol = solve_model(&lp, &Options::default(), &unreachable);
    assert_eq!(sol.status, Status::Optimal);
    let report = sol.ipm.expect("the interior report");
    assert!(
        report.handed_off && report.converged && !report.fell_back,
        "{report:?}"
    );

    let sol = solve_model(&lp, &Options::default(), &IpmOptions::default());
    let report = sol.ipm.expect("the interior report");
    assert!(report.converged && !report.handed_off, "{report:?}");
}

/// After the mid-solve switch to the augmented system, the report's system measures describe the
/// augmented system that ended the run, as `system` does, not the normal equations it started on:
/// the same numbers as a run on the augmented system from the start.
#[test]
fn the_system_measures_describe_the_system_that_ended_the_run() {
    let lp = fixture("dualize-tall-probe");
    let forced = |system| {
        let opts = IpmOptions {
            system,
            ..IpmOptions::default()
        };
        solve(&lp, &Options::default(), &opts)
            .ipm
            .expect("the interior report")
    };
    let switched = forced(KktChoice::Normal);
    let augmented = forced(KktChoice::Augmented);
    // The premise: this model's normal equations stall and the run switches.
    assert_eq!(switched.system, "augmented", "{switched:?}");
    assert_eq!(
        (
            switched.normal_nnz,
            switched.factor_nnz,
            switched.factor_flops.to_bits(),
            switched.dense_columns
        ),
        (
            augmented.normal_nnz,
            augmented.factor_nnz,
            augmented.factor_flops.to_bits(),
            augmented.dense_columns
        ),
    );
}

/// A run repeated under the raised regularization counts the steps of both runs in `iters`, as
/// `correctors` counts both runs' correctors: the escalated solve's `iters` is the broken-down
/// run's plus the retry's, each measured on its own.
#[test]
fn iters_counts_both_runs_of_an_escalated_solve() {
    let opts = IpmOptions {
        system: KktChoice::Augmented,
        ..no_crossover()
    };
    let seen = std::cell::Cell::new(None);
    simplex::solve_pipeline(
        &fixture("node-lp-root-qap10"),
        &Options::default(),
        |model, o| {
            let sol = solve_model(model, o, &opts);
            let started = Instant::now();
            let form = IpmForm::of(model);
            // The broken-down run, on its own report.
            let mut first = IpmReport::default();
            let mut kkt = KktSolver::new(&form, KktChoice::Augmented);
            let outcome = iterate(&form, &mut kkt, &opts, None, o, started, &mut first);
            assert!(
                matches!(outcome, Iterate::BrokeDown),
                "the premise: the first run breaks down"
            );
            // The retry under the raised regularization, on a report of its own.
            let mut retry = IpmReport::default();
            let mut kkt = KktSolver::new(&form, KktChoice::Augmented);
            assert!(kkt.escalate_regularization());
            let _ = iterate(&form, &mut kkt, &opts, None, o, started, &mut retry);
            seen.set(Some((
                sol.ipm.clone().expect("report"),
                first.iters,
                retry.iters,
            )));
            sol
        },
    );
    let (report, first, retry) = seen.take().expect("the pipeline ran the inner solve");
    assert!(report.regularization_escalated, "{report:?}");
    assert_eq!(report.iters, first + retry, "{report:?}");
}

/// A handed-off run reports the measures of the iterate the crossover received, the best one, not
/// of the last iterate it checked.
#[test]
fn a_handoff_reports_the_measures_of_the_iterate_it_handed_off() {
    let lp = fixture("afiro");
    let opts = IpmOptions {
        tolerance: 0.0,
        ..IpmOptions::default()
    };
    let report = solve_model(&lp, &Options::default(), &opts)
        .ipm
        .expect("the interior report");
    assert!(report.handed_off, "{report:?}");
    let form = IpmForm::of(&lp);
    let mut kkt = KktSolver::new(&form, opts.system);
    let mut scratch = IpmReport::default();
    let outcome = iterate(
        &form,
        &mut kkt,
        &opts,
        None,
        &Options::default(),
        Instant::now(),
        &mut scratch,
    );
    let Iterate::HandedOff(_, (pinf, dinf, gap)) = outcome else {
        panic!("the iterations must hand off at a tolerance of zero");
    };
    assert_eq!(
        (report.primal_infeas, report.dual_infeas, report.gap),
        (pinf, dinf, gap)
    );
    assert!(pinf.max(dinf).max(gap) <= HANDOFF_TOL);
}

/// Iterations that run out of `max_iters` took `max_iters` steps, and `iters` says so.
#[test]
fn iters_counts_every_step_when_the_iterations_run_out() {
    let opts = IpmOptions {
        max_iters: 3,
        ..no_crossover()
    };
    let report = solve_model(&fixture("afiro"), &Options::default(), &opts)
        .ipm
        .expect("the interior report");
    assert!(!report.converged && report.fell_back, "{report:?}");
    assert_eq!(report.iters, 3);
}

/// The iterate the last step leaves is checked for convergence: with `max_iters` set to exactly
/// the steps a run needs to converge, the run converges on that iterate instead of giving up on it
/// (the check used to stop one pass short).
#[test]
fn the_iterate_after_the_last_step_is_checked_for_convergence() {
    let lp = fixture("afiro");
    let full = solve_model(&lp, &Options::default(), &no_crossover())
        .ipm
        .expect("the interior report");
    assert!(full.converged && !full.handed_off, "{full:?}");
    let steps = full.iters;
    let opts = IpmOptions {
        max_iters: steps,
        ..no_crossover()
    };
    let report = solve_model(&lp, &Options::default(), &opts)
        .ipm
        .expect("the interior report");
    assert!(
        report.converged && !report.handed_off && !report.fell_back,
        "{steps} steps: {report:?}"
    );
    assert_eq!(report.iters, steps);
}

/// A fallback runs on what the deadline leaves, not on the caller's whole limit: the crossover's
/// failed cleanup used to fall back under `plain(opts)`, which kept the full `time_limit`, so a
/// solve could run for about twice its limit.
#[test]
fn a_fallback_gets_the_time_that_remains() {
    let opts = Options {
        time_limit: Some(60.0),
        ..Options::default()
    };
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    let o = fallback_options(&opts, Some(deadline));
    let left = o.time_limit.expect("a deadline leaves a limit");
    assert!(left <= 5.0 && left > 4.0, "{left}");
    assert_eq!(fallback_options(&opts, None).time_limit, None);
    // The rest is `plain`'s: presolve and scaling off, the dual driver.
    assert!(!o.scale);
}

/// A factor the system has no memory for ends the interior phase and the dual simplex solves the
/// model, with the refusal on the report. Before this the refused request aborted the process.
#[test]
fn a_refused_factor_hands_the_solve_to_the_dual_simplex() {
    let lp = fixture("afiro");
    let reference = simplex::solve(&lp, &Options::default());
    for system in [KktChoice::Normal, KktChoice::Augmented] {
        let opts = IpmOptions {
            system,
            ..IpmOptions::default()
        };
        super::cholesky::refuse_allocations(u32::MAX);
        let sol = solve(&lp, &Options::default(), &opts);
        super::cholesky::refuse_allocations(0);
        assert_eq!(sol.status, Status::Optimal, "{system:?}");
        assert!(
            (sol.objective - reference.objective).abs() <= 1e-9 * (1.0 + reference.objective.abs())
        );
        let rep = sol.ipm.as_ref().expect("report");
        assert!(rep.factor_refused && rep.fell_back, "{system:?}: {rep:?}");
        assert_eq!(rep.iters, 0, "{system:?}: no step without a factor");
    }
}
