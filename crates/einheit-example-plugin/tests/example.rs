//! The example plugin through a registry. The plugin is added in-process with `plugin_entry!`,
//! through the same C function tables a loaded library uses; loading a real library is tested by
//! `einheit-plugin`'s `load_library` test.

use einheit::lp::{Model, Options, Status, StopReason};
use einheit::mps::parse_mps;
use einheit::plugin::{Registry, RegistryError};

fn fixture(name: &str) -> Model {
    let path = format!(
        "{}/../einheit/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    );
    parse_mps(&std::fs::read_to_string(path).unwrap()).unwrap()
}

einheit_plugin_sdk::plugin_entry!(fn entry = einheit_example_plugin::plugin);

fn registry() -> Registry {
    let mut registry = Registry::builtin();
    let info = registry.add(entry()).unwrap();
    assert_eq!(info.name, "einheit-example-plugin");
    registry
}

#[test]
fn the_backend_reaches_the_builtin_optimum() {
    let lp = fixture("afiro.mps");
    let solved = registry()
        .solve("einheit-example-plugin.dantzig", &lp, &Options::default())
        .unwrap();
    let builtin = einheit::lp::solve(&lp, &Options::default());
    assert_eq!(solved.solution.status, Status::Optimal);
    assert!((solved.solution.objective - builtin.objective).abs() < 1e-6);
    assert_eq!(solved.solution.x.len(), lp.num_cols());
    assert_eq!(
        solved.plugin,
        format!("einheit-example-plugin@{}", einheit::VERSION)
    );
}

#[test]
fn the_pivot_budget_reads_its_setting_and_stops_the_builtin_simplex() {
    let lp = fixture("25fv47.mps");
    let mut registry = registry();
    registry
        .configure_text("einheit-example-plugin.pivot-budget", [("max_pivots", "1")])
        .unwrap();
    let callbacks = registry.callbacks(&[], &["pivot-budget"]).unwrap();
    let options = Options {
        callbacks,
        ..Options::default()
    };
    let solved = registry.solve("simplex", &lp, &options).unwrap();
    assert_eq!(solved.solution.stop_reason, StopReason::Stopped);
    assert_eq!(
        solved.solution.stopped_by.as_deref(),
        Some("einheit-example-plugin.pivot-budget")
    );
}

#[test]
fn the_observer_watches_a_solve_without_changing_it() {
    let lp = fixture("afiro.mps");
    let registry = registry();
    let plain = registry.solve("simplex", &lp, &Options::default()).unwrap();
    let options = Options {
        callbacks: registry
            .callbacks(&["einheit-example-plugin.log"], &[])
            .unwrap(),
        ..Options::default()
    };
    let watched = registry.solve("simplex", &lp, &options).unwrap();
    assert_eq!(watched.solution.iters, plain.solution.iters);
    assert_eq!(
        watched.solution.objective.to_bits(),
        plain.solution.objective.to_bits()
    );
}

#[test]
fn a_setting_of_the_wrong_type_is_refused() {
    let mut registry = registry();
    let err = registry
        .configure_text(
            "einheit-example-plugin.pivot-budget",
            [("max_pivots", "many")],
        )
        .unwrap_err();
    assert!(err.contains("wants an integer"), "{err}");
}

#[test]
fn adding_the_same_plugin_twice_is_refused() {
    // This test names the crate, so `Registry::builtin()` already holds the plugin and adding it
    // again is a no-op (`linked.rs`); a registry that did not start from the linked plugins
    // refuses the second copy.
    let mut registry = Registry::empty();
    registry.add(entry()).unwrap();
    let err = registry.add(entry()).unwrap_err();
    assert!(
        matches!(err, RegistryError::DuplicatePlugin { .. }),
        "{err}"
    );
}

/// The plugin's dual pricer runs inside the built-in dual simplex, chosen by name, and the solve
/// reaches the built-in optimum and reports the pricer it ran.
#[test]
fn the_dual_pricer_runs_inside_the_builtin_dual_simplex() {
    let registry = registry();
    let pricer = registry
        .dual_pricer("steepest-edge", &std::collections::BTreeMap::new())
        .unwrap();
    assert_eq!(pricer.name(), "einheit-example-plugin.steepest-edge");
    for name in ["afiro.mps", "adlittle.mps", "25fv47.mps", "degen3.mps"] {
        let lp = fixture(name);
        let builtin = einheit::lp::solve(&lp, &Options::default());
        let options = Options {
            dual_pricer: Some(pricer.clone()),
            ..Options::default()
        };
        let sol = einheit::lp::solve(&lp, &options);
        assert_eq!(sol.status, Status::Optimal, "{name}");
        assert!(
            (sol.objective - builtin.objective).abs() <= 1e-6 * (1.0 + builtin.objective.abs()),
            "{name}: {} against {}",
            sol.objective,
            builtin.objective
        );
        assert!(
            sol.composition
                .contains("einheit-example-plugin.steepest-edge"),
            "{}",
            sol.composition
        );
    }
}

/// The plugin's primal pricer and ratio test run inside the built-in primal simplex and reach the
/// optimum the built-in solve reaches.
#[test]
fn the_primal_pricer_and_ratio_test_run_inside_the_builtin_primal_simplex() {
    use einheit::lp::Driver;
    let registry = registry();
    let none = std::collections::BTreeMap::new();
    // A bare `devex` is einheit's own, so the plugin's is named in full.
    let pricer = registry
        .primal_pricer("einheit-example-plugin.devex", &none)
        .unwrap();
    let ratio = registry.ratio_test("textbook", &none).unwrap();
    assert_eq!(pricer.name(), "einheit-example-plugin.devex");
    assert_eq!(ratio.name(), "einheit-example-plugin.textbook");
    for name in ["afiro.mps", "adlittle.mps", "25fv47.mps", "degen3.mps"] {
        let lp = fixture(name);
        let builtin = einheit::lp::solve(&lp, &Options::default());
        let options = Options {
            driver: Driver::Primal,
            primal_pricer: Some(pricer.clone()),
            primal_ratio_rule: Some(ratio.clone()),
            ..Options::default()
        };
        let sol = einheit::lp::solve(&lp, &options);
        assert_eq!(sol.status, Status::Optimal, "{name}");
        assert!(
            (sol.objective - builtin.objective).abs() <= 1e-6 * (1.0 + builtin.objective.abs()),
            "{name}: {} against {}",
            sol.objective,
            builtin.objective
        );
        assert!(
            sol.composition.contains("einheit-example-plugin.devex")
                && sol.composition.contains("einheit-example-plugin.textbook"),
            "{}",
            sol.composition
        );
    }
}

/// The plugin's dual pricer on a persistent warm-start handle: a down-branch dive whose every node
/// reaches the optimum a cold built-in solve of that node reaches. The handle carries the
/// pricer's weights from node to node through `resume`.
#[test]
fn the_dual_pricer_holds_across_a_warm_dive() {
    use einheit::lp::simplex::{PresolveMode, ReoptDualForm};
    use einheit::lp::{LpReopt, WarmStart};
    let registry = registry();
    let pricer = registry
        .dual_pricer("steepest-edge", &std::collections::BTreeMap::new())
        .unwrap();
    for name in ["afiro.mps", "adlittle.mps", "25fv47.mps"] {
        let lp = fixture(name);
        let opts = Options {
            presolve: PresolveMode::Off,
            // the dual-form child runs the primal on the LP dual, where no dual pricer applies.
            reopt_dual_form: ReoptDualForm::Off,
            dual_pricer: Some(pricer.clone()),
            ..Options::default()
        };
        let cold_opts = Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let mut parent = einheit::lp::solve(&lp, &opts);
        assert_eq!(parent.status, Status::Optimal, "{name} root");
        let mut handle = LpReopt::new();
        let mut bounds: Vec<(usize, f64, f64)> = Vec::new();
        for depth in 0..5 {
            let Some((j, xj)) = (0..lp.num_cols())
                .map(|j| (j, parent.x[j]))
                .filter(|&(j, xj)| xj > 1e-6 && lp.col_lower[j] <= xj / 2.0)
                .max_by(|a, b| a.1.total_cmp(&b.1))
            else {
                break;
            };
            bounds.retain(|&(k, _, _)| k != j);
            bounds.push((j, lp.col_lower[j], xj / 2.0));
            let warm = handle.reoptimize(
                &lp,
                &WarmStart {
                    basis: &parent.var_status,
                    bound_changes: &bounds,
                },
                &opts,
            );
            let mut node = lp.clone();
            for &(k, lo, hi) in &bounds {
                node.col_lower[k] = lo;
                node.col_upper[k] = hi;
            }
            let cold = einheit::lp::solve(&node, &cold_opts);
            assert_eq!(warm.status, cold.status, "{name} node {depth}");
            if cold.status != Status::Optimal {
                break;
            }
            assert!(
                (warm.objective - cold.objective).abs() <= 1e-6 * (1.0 + cold.objective.abs()),
                "{name} node {depth}: {} against {}",
                warm.objective,
                cold.objective
            );
            assert!(
                warm.composition
                    .contains("einheit-example-plugin.steepest-edge"),
                "{}",
                warm.composition
            );
            parent = warm;
        }
    }
}
