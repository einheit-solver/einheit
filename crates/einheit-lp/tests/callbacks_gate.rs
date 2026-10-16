//! **The callbacks gate** — `Options::callbacks` reports a solve without changing it, and a
//! controller can stop it.
//!
//! Two arms per solve path:
//!
//! * **Same solve** — the solution with an observer set is bit-identical to the solution without it:
//!   status, objective bits, pivot and refactorization counts, and the FNV-1a hashes of the
//!   primal point, the basis and the row duals (the CLI's `--fingerprint` hashing). A report only
//!   reads the solver's state; an observer that moved one pivot would move these.
//! * **Non-vacuity** — the observer fired: at least one refactorization report, exactly one
//!   phase-end report per phase that ran, in the driver's phase order, the last report a phase
//!   end; the pivot count never decreases and ends at the solution's; the last report's
//!   objective is the solution's.
//!
//! The paths are the ones a caller reaches: the library `solve` (presolve → scaling → the dual
//! carry), the primal driver, the cost-shifting dual phase 1, `solve_with_pricing` on the raw
//! model (the CLI's inner solve), and the dual form. A warm re-solve on the persistent handle
//! reports nothing.
//!
//! The controller arms: a controller that never stops leaves the solve bit-identical; one that
//! stops at its first report ends the solve with `IterationLimit`, `StopReason::Stopped` and its
//! name, having taken fewer pivots than the full solve; the first of two stopping controllers is
//! the one named.

use std::sync::{Arc, Mutex};

use einheit_lp::basis::SparseLu;
use einheit_lp::pricing::Devex;
use einheit_lp::simplex::{
    self, Callbacks, Control, Controller, DualPhase1Mode, PresolveMode, Progress, ProgressEvent,
    ProgressPhase,
};
use einheit_lp::{
    Driver, Lp, LpReopt, Options, Sense, Solution, Status, StopReason, WarmStart, fnv1a_f64s,
    fnv1a_usizes,
};
use einheit_model::LpBuilder;
use einheit_model::mps::parse_mps;

fn fixture(name: &str) -> Lp {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("tests/fixtures");
    path.push(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
    parse_mps(&text).unwrap_or_else(|e| panic!("parse {name}: {e:?}"))
}

/// Everything a solve's identity is judged on — the same fields the CLI fingerprint hashes, plus
/// the counts a changed pivot path would move.
fn fingerprint(s: &Solution) -> (Status, u64, u64, u64, u64, u64, u64) {
    (
        s.status,
        s.objective.to_bits(),
        s.iters,
        s.refactorizes,
        fnv1a_f64s(&s.x),
        fnv1a_usizes(&s.basic_vars),
        fnv1a_f64s(&s.row_duals),
    )
}

/// `opts` with an observer that records every report.
fn recording(opts: &Options) -> (Options, Arc<Mutex<Vec<Progress>>>) {
    let log = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&log);
    let observed = Options {
        callbacks: Callbacks::new().observe(move |p: &Progress| sink.lock().unwrap().push(*p)),
        ..opts.clone()
    };
    (observed, log)
}

/// Solve with and without the observer through `run`; assert the two solutions are identical and
/// return the observed solution with its reports.
fn solve_both(opts: &Options, run: impl Fn(&Options) -> Solution) -> (Solution, Vec<Progress>) {
    let plain = run(opts);
    let (observed_opts, log) = recording(opts);
    let observed = run(&observed_opts);
    assert_eq!(
        fingerprint(&plain),
        fingerprint(&observed),
        "the observer changed the solve"
    );
    let reports = log.lock().unwrap().clone();
    (observed, reports)
}

/// The non-vacuity checks every cold solve's reports must pass; returns the phase-end sequence.
fn check_reports(sol: &Solution, reports: &[Progress]) -> Vec<ProgressPhase> {
    assert_eq!(sol.status, Status::Optimal);
    assert!(!reports.is_empty(), "the observer never fired");
    for w in reports.windows(2) {
        assert!(
            w[1].iters >= w[0].iters,
            "iterations went back: {} then {}",
            w[0].iters,
            w[1].iters
        );
        assert!(w[1].elapsed >= w[0].elapsed, "elapsed went back");
    }
    let last = reports.last().unwrap();
    assert_eq!(
        last.event,
        ProgressEvent::PhaseEnd,
        "the last report ends a phase"
    );
    assert_eq!(last.iters, sol.iters + sol.phase1_abandoned_iters);
    let tol = 1e-9 * sol.objective.abs().max(1.0);
    assert!(
        (last.objective - sol.objective).abs() <= tol,
        "last report's objective {} vs the solution's {}",
        last.objective,
        sol.objective
    );
    // a refactorization report belongs to the phase that then ends: every phase that reported
    // periodically also reports its end, and no phase ends twice in a row.
    let ends: Vec<ProgressPhase> = reports
        .iter()
        .filter(|p| p.event == ProgressEvent::PhaseEnd)
        .map(|p| p.phase)
        .collect();
    let mut running = None;
    for p in reports {
        match p.event {
            ProgressEvent::Refactorization => {
                if let Some(r) = running {
                    assert_eq!(p.phase, r, "a phase changed without a phase-end report");
                }
                running = Some(p.phase);
            }
            ProgressEvent::PhaseEnd => {
                if let Some(r) = running {
                    assert_eq!(p.phase, r, "a phase ended that was not running");
                }
                running = None;
            }
            _ => unreachable!("no other event exists"),
        }
    }
    ends
}

/// The library `solve` — presolve, scaling and the dual carry — reports its phases in order and
/// is unchanged by the observer.
#[test]
fn the_carry_reports_its_phases_and_solves_the_same() {
    let lp = fixture("25fv47.mps");
    let (sol, reports) = solve_both(&Options::default(), |o| simplex::solve(&lp, o));
    let ends = check_reports(&sol, &reports);
    assert_eq!(ends[0], ProgressPhase::DualPhase1, "phases: {ends:?}");
    assert!(
        ends.contains(&ProgressPhase::DualPhase2),
        "phases: {ends:?}"
    );
    assert!(
        ends.iter().all(|p| matches!(
            p,
            ProgressPhase::DualPhase1 | ProgressPhase::DualPhase2 | ProgressPhase::Cleanup
        )),
        "a primal-driver phase on the dual carry: {ends:?}"
    );
    let refactors = reports
        .iter()
        .filter(|p| p.event == ProgressEvent::Refactorization)
        .count();
    assert!(
        refactors > 0,
        "no refactorization report on a {}-pivot solve",
        sol.iters
    );
    // a dual-loop report reads the maintained reduced costs: the dual phase 2 ends dual feasible.
    let dual2_end = reports
        .iter()
        .find(|p| p.event == ProgressEvent::PhaseEnd && p.phase == ProgressPhase::DualPhase2)
        .unwrap();
    assert!(dual2_end.primal_infeasibility == 0.0, "{dual2_end:?}");
    assert!(dual2_end.objective.is_finite(), "{dual2_end:?}");
    // the dual phase 1 sits on artificial bounds, so it reports no objective.
    assert!(
        reports
            .iter()
            .filter(|p| p.phase == ProgressPhase::DualPhase1)
            .all(|p| p.objective.is_nan())
    );
}

/// The primal driver runs its own two phases, in order.
#[test]
fn the_primal_driver_reports_both_phases() {
    let lp = fixture("25fv47.mps");
    let opts = Options {
        driver: Driver::Primal,
        ..Options::default()
    };
    let (sol, reports) = solve_both(&opts, |o| simplex::solve(&lp, o));
    let ends = check_reports(&sol, &reports);
    assert_eq!(
        ends,
        [ProgressPhase::PrimalPhase1, ProgressPhase::PrimalPhase2],
        "phases"
    );
    // phase 1 prices the infeasibility objective, so it reports no dual infeasibility; phase 2
    // ends optimal, so the pricing it ended on found none.
    assert!(
        reports
            .iter()
            .filter(|p| p.phase == ProgressPhase::PrimalPhase1)
            .all(|p| p.dual_infeasibility.is_nan())
    );
    let last = reports.last().unwrap();
    assert_eq!(last.phase, ProgressPhase::PrimalPhase2);
    assert_eq!(last.primal_infeasibility, 0.0);
}

/// The cost-shifting dual phase 1 is pivot-free and still reports its end, before the dual
/// phase 2.
#[test]
fn the_cost_shift_phase1_reports_its_end() {
    let lp = fixture("25fv47.mps");
    let opts = Options {
        dual_phase1: DualPhase1Mode::CostShift,
        ..Options::default()
    };
    let (sol, reports) = solve_both(&opts, |o| simplex::solve(&lp, o));
    let ends = check_reports(&sol, &reports);
    assert_eq!(
        ends[..2],
        [ProgressPhase::DualPhase1, ProgressPhase::DualPhase2],
        "phases: {ends:?}"
    );
}

/// The CLI's inner solve: `solve_with_pricing` on the raw model, no presolve, no scaling.
#[test]
fn solve_with_pricing_reports() {
    let lp = fixture("25fv47.mps");
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let (sol, reports) = solve_both(&opts, |o| {
        simplex::solve_with_pricing(&lp, o, SparseLu::new(lp.num_rows()), Devex::new())
    });
    check_reports(&sol, &reports);
}

/// On the dual form the reports are the dual form's: its objective ends at the negated primal
/// objective less the primal's constant.
#[test]
fn the_dual_form_reports_its_own_objective() {
    let lp = fixture("dualize-tall-probe.mps");
    assert_eq!(lp.sense, Sense::Minimize);
    let opts = Options {
        dualize: true,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let (sol, reports) = solve_both(&opts, |o| simplex::solve(&lp, o));
    assert_eq!(sol.status, Status::Optimal);
    assert!(sol.dualized, "the probe did not run on the dual form");
    let last = reports.last().expect("the observer never fired");
    assert_eq!(last.event, ProgressEvent::PhaseEnd);
    let tol = 1e-9 * sol.objective.abs().max(1.0);
    assert!(
        (-last.objective + lp.obj_offset - sol.objective).abs() <= tol,
        "dual form's last objective {} vs the primal's {}",
        last.objective,
        sol.objective
    );
}

/// A warm re-solve on the persistent handle reports nothing, and a cold solve with the same
/// options does.
#[test]
fn a_warm_resolve_is_silent() {
    let mut b = LpBuilder::new().named("PROGRESS_WARM");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 10.0);
    let y = b.add_var("y", 4.0, 0.0, 10.0);
    b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
    let lp = b.build().unwrap();
    let base = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let (opts, log) = recording(&base);
    let root = simplex::solve(&lp, &opts);
    assert_eq!(root.status, Status::Optimal);
    let cold = log.lock().unwrap().len();
    assert!(cold > 0, "the cold root did not report");
    let bounds = [(1usize, 0.0, 1.0)];
    let warm = WarmStart {
        basis: &root.var_status,
        bound_changes: &bounds,
    };
    let child = LpReopt::new().reoptimize(&lp, &warm, &opts);
    assert_eq!(child.status, Status::Optimal);
    let stateless = simplex::reoptimize(&lp, &warm, &opts);
    assert_eq!(stateless.status, Status::Optimal);
    assert_eq!(log.lock().unwrap().len(), cold, "a warm re-solve reported");
}

/// `Callbacks`' `Debug` counts the observers and names the controllers, so `Options` stays
/// printable.
#[test]
fn options_with_callbacks_print() {
    let opts = Options {
        callbacks: Callbacks::new()
            .observe(|_: &Progress| {})
            .control(StopAfter::new("budget", 1)),
        ..Options::default()
    };
    assert!(format!("{opts:?}").contains(r#"Callbacks { observers: 1, controllers: ["budget"] }"#));
    assert_eq!(ProgressPhase::DualPhase2.to_string(), "dual phase 2");
}

/// A controller that asks to stop from its `after`-th report on, counting the reports it saw.
struct StopAfter {
    name: &'static str,
    after: usize,
    seen: Mutex<usize>,
}

impl StopAfter {
    fn new(name: &'static str, after: usize) -> Self {
        Self {
            name,
            after,
            seen: Mutex::new(0),
        }
    }
}

impl Controller for StopAfter {
    fn name(&self) -> &str {
        self.name
    }

    fn poll(&self, _progress: &Progress) -> Control {
        let mut seen = self.seen.lock().unwrap();
        *seen += 1;
        if *seen >= self.after {
            Control::Stop
        } else {
            Control::Continue
        }
    }
}

/// A controller that never stops leaves the solve bit-identical: polling reads, it does not write.
#[test]
fn a_controller_that_continues_changes_nothing() {
    let lp = fixture("25fv47.mps");
    let opts = Options::default();
    let plain = simplex::solve(&lp, &opts);
    let polled = simplex::solve(
        &lp,
        &Options {
            callbacks: Callbacks::new().control(StopAfter::new("never", usize::MAX)),
            ..opts.clone()
        },
    );
    assert_eq!(fingerprint(&plain), fingerprint(&polled));
    assert_eq!(polled.stop_reason, StopReason::Concluded);
    assert_eq!(polled.stopped_by, None);
}

/// A controller that stops at its first report ends the solve early, the way a time limit does,
/// and the solution names it. Non-vacuity: the full solve takes more pivots than the stopped one.
#[test]
fn a_controller_stops_the_solve_and_is_named() {
    let lp = fixture("25fv47.mps");
    let opts = Options::default();
    let full = simplex::solve(&lp, &opts);
    assert_eq!(full.status, Status::Optimal);
    let stopped = simplex::solve(
        &lp,
        &Options {
            callbacks: Callbacks::new().control(StopAfter::new("first-report", 1)),
            ..opts.clone()
        },
    );
    assert_eq!(stopped.status, Status::IterationLimit);
    assert_eq!(stopped.stop_reason, StopReason::Stopped);
    assert_eq!(stopped.stopped_by.as_deref(), Some("first-report"));
    assert!(
        stopped.iters < full.iters,
        "the stop did not end the solve early: {} vs {} pivots",
        stopped.iters,
        full.iters
    );
}

/// With two controllers asking to stop at the same report, the first added is the one named.
#[test]
fn the_first_stopping_controller_is_named() {
    let lp = fixture("25fv47.mps");
    let stopped = simplex::solve(
        &lp,
        &Options {
            callbacks: Callbacks::new()
                .control(StopAfter::new("a", 1))
                .control(StopAfter::new("b", 1)),
            ..Options::default()
        },
    );
    assert_eq!(stopped.stop_reason, StopReason::Stopped);
    assert_eq!(stopped.stopped_by.as_deref(), Some("a"));
}

/// The primal driver sees the stop too: its loops check the same deadline.
#[test]
fn a_controller_stops_the_primal_driver() {
    let lp = fixture("25fv47.mps");
    let opts = Options {
        driver: Driver::Primal,
        ..Options::default()
    };
    let full = simplex::solve(&lp, &opts);
    let stopped = simplex::solve(
        &lp,
        &Options {
            callbacks: Callbacks::new().control(StopAfter::new("primal", 1)),
            ..opts.clone()
        },
    );
    assert_eq!(stopped.stop_reason, StopReason::Stopped);
    assert!(stopped.iters < full.iters);
}
