//! **Loading a plugin library** — the registry loads a real shared library through the C ABI:
//! its backend, observer and controller run when named, its settings are typed, its errors reach
//! the caller, and a second copy or a file that is not a plugin is refused.
//!
//! The library is `tests/fixture-plugin`, built here with a nested `cargo build` into its own
//! target directory, so it never contends with the build running this test.

use crate::common;
use einheit::lp::{Options, Sense, Status, StopReason};
use einheit::model::ModelBuilder;
use einheit::plugin::{Registry, RegistryError};
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

/// The fixture plugin's library, built once per test run.
fn library() -> &'static PathBuf {
    static LIBRARY: OnceLock<PathBuf> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixture-plugin");
        let target = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/plugin-fixture");
        // Held for the rest of the test: no other test's build replaces the library while this
        // one loads, copies or runs it.
        common::hold_plugin_target(&target);
        let status = Command::new(env!("CARGO"))
            .args(["build", "--quiet", "--offline", "--manifest-path"])
            .arg(dir.join("Cargo.toml"))
            .arg("--target-dir")
            .arg(&target)
            .status()
            .expect("cargo runs");
        assert!(status.success(), "the fixture plugin builds");
        let file = format!(
            "{}einheit_fixture_plugin{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        );
        target.join("debug").join(file)
    })
}

fn registry() -> Registry {
    let mut registry = Registry::builtin();
    let info = registry.load(library()).unwrap();
    assert_eq!(info.to_string(), "fixture@0.1.0");
    registry
}

/// Maximize `x + 2y` over the box `[0, 3] x [0, 5]`.
fn model() -> einheit::lp::Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, 3.0);
    let y = b.add_var("y", 2.0, 0.0, 5.0);
    b.add_constraint("cap", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 10.0);
    b.build().unwrap()
}

#[test]
fn a_loaded_backend_solves_through_the_sink() {
    let solved = registry()
        .solve("fixture.upper", &model(), &Options::default())
        .unwrap();
    assert_eq!(solved.solution.status, Status::Optimal);
    assert_eq!(solved.solution.x, [3.0, 5.0]);
    assert!((solved.solution.objective - 13.0).abs() < 1e-12);
    assert_eq!(solved.solution.iters, 1);
    assert_eq!(solved.plugin, "fixture@0.1.0");
}

#[test]
fn a_loaded_controller_stops_a_loaded_backend_through_report() {
    let mut registry = registry();
    registry
        .configure_text("fixture.stop", [("stop_at", "1")])
        .unwrap();
    let options = Options {
        callbacks: registry
            .callbacks(&["fixture.quiet"], &["fixture.stop"])
            .unwrap(),
        ..Options::default()
    };
    let solved = registry.solve("fixture.upper", &model(), &options).unwrap();
    assert_eq!(solved.solution.stop_reason, StopReason::Stopped);
    assert_eq!(solved.solution.stopped_by.as_deref(), Some("fixture.stop"));
}

#[test]
fn a_loaded_controller_stops_the_builtin_simplex() {
    // A model the simplex takes many reports to solve: a box model is solved by presolve alone,
    // and a solve that makes no report never asks its controllers.
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/25fv47.mps");
    let lp = einheit::model::mps::parse_mps(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut registry = registry();
    registry
        .configure_text("fixture.stop", [("stop_at", "0")])
        .unwrap();
    let options = Options {
        callbacks: registry.callbacks(&[], &["fixture.stop"]).unwrap(),
        ..Options::default()
    };
    let solved = registry.solve("simplex", &lp, &options).unwrap();
    assert_eq!(solved.solution.stopped_by.as_deref(), Some("fixture.stop"));
}

#[test]
fn a_loaded_backends_error_reaches_the_caller() {
    let err = registry()
        .solve("fixture.broken", &model(), &Options::default())
        .unwrap_err();
    assert_eq!(
        err,
        RegistryError::Solve {
            backend: "fixture.broken".into(),
            reason: "the fixture backend always fails".into(),
        }
    );
}

#[test]
fn a_loaded_plugins_settings_are_typed_and_belong_to_items() {
    let mut registry = registry();
    let keys = |registry: &Registry, item: &str| -> Vec<String> {
        registry
            .settings(item)
            .iter()
            .map(|s| s.key.clone())
            .collect()
    };
    assert_eq!(keys(&registry, "fixture.stop"), ["stop_at"]);
    assert_eq!(keys(&registry, "fixture.upper"), ["mode"]);
    assert!(keys(&registry, "fixture.quiet").is_empty());
    assert!(
        registry
            .configure_text("fixture.upper", [("mode", "c")])
            .unwrap_err()
            .contains("wants one of: a, b")
    );
    assert!(
        registry
            .configure_text("fixture.stop", [("stop_at", "x")])
            .unwrap_err()
            .contains("wants an integer")
    );
    assert!(
        registry
            .configure_text("fixture.upper", [("stop_at", "1")])
            .unwrap_err()
            .contains("has no setting `stop_at`")
    );
}

#[test]
fn a_second_copy_and_a_file_that_is_not_a_plugin_are_refused() {
    let mut registry = registry();
    assert!(matches!(
        registry.load(library()),
        Err(RegistryError::DuplicatePlugin { .. })
    ));
    let not_a_library = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let refused = registry.load(&not_a_library);
    let Err(RegistryError::Load { reason, .. }) = refused else {
        panic!("a file that is not a library must be refused at load: {refused:?}");
    };
    // The dynamic loader's own reason names the file on every platform; a reason without it is
    // the loader's generic message with the cause dropped, which leaves a user nothing to fix.
    assert!(
        reason.contains("Cargo.toml"),
        "the refusal does not carry the dynamic loader's reason: {reason}"
    );
}
