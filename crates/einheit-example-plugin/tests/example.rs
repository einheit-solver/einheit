//! The example plugin through a registry, as the `einheit` command uses it.

use einheit::lp::mps::parse_mps;
use einheit::lp::{Lp, Options, Status, StopReason};
use einheit::plugin::Registry;

fn fixture(name: &str) -> Lp {
    let path = format!(
        "{}/../einheit-lp/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    parse_mps(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn the_backend_reaches_the_builtin_optimum() {
    let lp = fixture("afiro.mps");
    let registry = Registry::builtin()
        .with(einheit_example_plugin::plugin())
        .unwrap();
    let solved = registry
        .solve("einheit-example-plugin.dantzig", &lp, &Options::default())
        .unwrap();
    let builtin = einheit::lp::solve(&lp, &Options::default());
    assert_eq!(solved.solution.status, Status::Optimal);
    assert!((solved.solution.objective - builtin.objective).abs() < 1e-6);
    assert!(solved.solution.composition.contains("DualDantzig"));
}

#[test]
fn the_pivot_budget_reads_its_setting_and_stops_the_solve() {
    let lp = fixture("25fv47.mps");
    let mut registry = Registry::builtin()
        .with(einheit_example_plugin::plugin())
        .unwrap();
    registry
        .configure_text("einheit-example-plugin", [("max_pivots", "1")])
        .unwrap();
    let callbacks = registry.callbacks(&[], &["pivot-budget"]).unwrap();
    let options = Options {
        callbacks,
        ..Options::default()
    };
    let solved = registry.solve("einheit.simplex", &lp, &options).unwrap();
    assert_eq!(solved.solution.stop_reason, StopReason::Stopped);
    assert_eq!(
        solved.solution.stopped_by.as_deref(),
        Some("einheit-example-plugin.pivot-budget")
    );
}

#[test]
fn the_seat_puts_dantzig_in_the_builtin_simplex() {
    let lp = fixture("afiro.mps");
    let registry = Registry::builtin()
        .with(einheit_example_plugin::plugin())
        .unwrap();
    let solved = registry
        .solve_seat("dantzig-pricer", &lp, &Options::default())
        .unwrap();
    assert_eq!(solved.solution.status, Status::Optimal);
    assert!(solved.solution.composition.contains("DualDantzig"));
    assert_eq!(
        solved.backend,
        "einheit.simplex with einheit-example-plugin.dantzig-pricer"
    );
}
