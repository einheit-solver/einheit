//! **The plugin registry gate** — a plugin written with the SDK enters the registry through the C
//! function tables, its backend, observer and controller are selected by name alone, and einheit's
//! own parts take the same path.
//!
//! Arms:
//! * the built-in `simplex` through the registry is bit-identical to `lp::solve`, with
//!   every diagnostic of its solution intact;
//! * a plugin's backend runs when named, reports its plugin, and reaches the same optimum;
//! * observers and controllers are created by name, see the solve start, its progress and its end
//!   in that order, and a named controller stops the solve;
//! * names: qualified, a unique short name, an ambiguous short name refused with its candidates, an
//!   unknown name refused with what is registered;
//! * refusals: a duplicate plugin, a duplicate item and an invalid name each refuse the plugin and
//!   leave the registry unchanged;
//! * a plugin's settings reach its items; an item that cannot be created is reported by name.

use std::sync::Mutex;

use einheit::lp::{Model, Options, Solution, Status, StopReason, VarType, fnv1a_f64s};
use einheit::model::mps::parse_mps;
use einheit::plugin::sdk::{
    Config, Control, Controller, Error, LpBackend, LpView, Observer, Plugin, Progress, Setting,
    SolutionOut, SolutionView, SolveCtx, SolveInfo, Value,
};
use einheit::plugin::{Kind, Registry, RegistryError};

fn fixture(name: &str) -> Model {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("tests/fixtures");
    path.push(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
    parse_mps(&text).unwrap_or_else(|e| panic!("parse {name}: {e:?}"))
}

fn identity(s: &Solution) -> (Status, u64, u64, u64) {
    (s.status, s.objective.to_bits(), s.iters, fnv1a_f64s(&s.x))
}

/// Solves with the built-in simplex through a copy of the model, as a plugin in its own library
/// does.
struct CopySolve;

impl LpBackend for CopySolve {
    fn solve(
        &mut self,
        lp: &LpView<'_>,
        _ctx: &SolveCtx<'_>,
        out: &mut SolutionOut<'_>,
    ) -> Result<(), Error> {
        let model = einheit::plugin::lp_from_view(lp);
        let solution = einheit::lp::solve(&model, &Options::default());
        einheit::plugin::write_solution(&solution, out)
    }
}

/// Events the journal observer saw, in order.
static JOURNAL: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// The settings the `copy` backend was last created with.
static SEEN: Mutex<Option<Config>> = Mutex::new(None);

struct Journal;

impl Observer for Journal {
    fn on_solve_start(&self, info: &SolveInfo<'_>) {
        JOURNAL
            .lock()
            .unwrap()
            .push(format!("start {}", info.backend));
    }
    fn on_progress(&self, _: &Progress) {
        JOURNAL.lock().unwrap().push("progress".into());
    }
    fn on_solve_end(&self, s: &SolutionView<'_>) {
        JOURNAL.lock().unwrap().push(format!("end {:?}", s.status));
    }
}

struct StopAtOnce;

impl Controller for StopAtOnce {
    fn poll(&self, _: &Progress) -> Control {
        Control::Stop
    }
}

fn test_plugin() -> Plugin {
    Plugin::new("test-plugin", "0.1.0")
        .lp_backend("copy", &[], |_| Ok(CopySolve))
        // Only `a_plugins_settings_reach_its_items` selects this one, so tests running in parallel
        // never overwrite what it records.
        .lp_backend("record", &[], |config| {
            *SEEN.lock().unwrap() = Some(config.clone());
            Ok(CopySolve)
        })
        .setting(Setting::int("depth", 1, "How deep to look."))
        .lp_backend("refuses", &[], |_| -> Result<CopySolve, Error> {
            Err("this backend cannot be created".into())
        })
        .observer("journal", |_| Ok(Journal))
        .controller("stop", |_| Ok(StopAtOnce))
}
einheit::plugin::sdk::plugin_entry!(fn test_entry = test_plugin);

/// A second plugin whose backend has the same short name, to make `copy` ambiguous.
fn twin() -> Plugin {
    Plugin::new("twin", "1.0.0").lp_backend("copy", &[], |_| Ok(CopySolve))
}
einheit::plugin::sdk::plugin_entry!(fn twin_entry = twin);

#[test]
fn the_builtin_backend_is_the_library_solve() {
    let lp = fixture("afiro.mps");
    let registry = Registry::builtin();
    let solved = registry.solve("simplex", &lp, &Options::default()).unwrap();
    let direct = einheit::lp::solve(&lp, &Options::default());
    assert_eq!(identity(&solved.solution), identity(&direct));
    // The built-in part hands its solution over whole: the diagnostics a C struct does not carry
    // survive the boundary.
    assert_eq!(solved.solution.composition, direct.composition);
    assert_eq!(solved.solution.refactorizes, direct.refactorizes);
    assert_eq!(solved.solution.basic_vars, direct.basic_vars);
    assert_eq!(solved.backend, "simplex");
    assert_eq!(
        solved.plugin,
        format!("einheit@{}", einheit::plugin::VERSION)
    );
    assert_eq!(registry.added_plugins().count(), 0);
}

#[test]
fn a_plugin_backend_runs_when_named() {
    let lp = fixture("afiro.mps");
    let registry = Registry::builtin().with(test_entry()).unwrap();
    let solved = registry
        .solve("test-plugin.copy", &lp, &Options::default())
        .unwrap();
    let carry = einheit::lp::solve(&lp, &Options::default());
    assert_eq!(solved.solution.status, Status::Optimal);
    assert!((solved.solution.objective - carry.objective).abs() <= 1e-9);
    assert_eq!(fnv1a_f64s(&solved.solution.x), fnv1a_f64s(&carry.x));
    // Row duals pass only when they are the model's own: under presolve the solve keeps the
    // reduced model's.
    let model_duals = carry.row_duals.len() == lp.num_rows();
    assert_eq!(
        solved.solution.row_duals.len(),
        if model_duals { lp.num_rows() } else { 0 }
    );
    assert_eq!(solved.plugin, "test-plugin@0.1.0");
    let added: Vec<String> = registry.added_plugins().map(ToString::to_string).collect();
    assert_eq!(added, ["test-plugin@0.1.0"]);
}

/// A hand-built `Model` may leave `col_type` empty to mean every column continuous, while the ABI
/// promises a component `n_cols` column types. The component reads all of them, as `lp_from_view`
/// does: a view built over the empty vector's pointer would read `n_cols` bytes from no allocation.
#[test]
fn a_model_with_no_column_types_reaches_a_plugin_as_all_continuous() {
    let mut lp = fixture("afiro.mps");
    assert!(lp.col_type.iter().all(|&t| t == VarType::Continuous));
    lp.col_type = Vec::new();
    let registry = Registry::builtin().with(test_entry()).unwrap();
    let solved = registry
        .solve("test-plugin.copy", &lp, &Options::default())
        .unwrap();
    let carry = einheit::lp::solve(&lp, &Options::default());
    assert_eq!(solved.solution.status, Status::Optimal);
    assert_eq!(
        solved.solution.objective.to_bits(),
        carry.objective.to_bits()
    );
}

#[test]
fn observers_see_start_progress_end_and_a_controller_stops() {
    let lp = fixture("25fv47.mps");
    let registry = Registry::builtin().with(test_entry()).unwrap();

    let callbacks = registry.callbacks(&["journal"], &[]).unwrap();
    let options = Options {
        callbacks,
        ..Options::default()
    };
    JOURNAL.lock().unwrap().clear();
    let solved = registry.solve("simplex", &lp, &options).unwrap();
    assert_eq!(solved.solution.status, Status::Optimal);
    let events = JOURNAL.lock().unwrap().clone();
    assert_eq!(events.first().unwrap(), "start simplex");
    assert_eq!(events.last().unwrap(), "end Optimal");
    assert!(
        events.iter().any(|e| e == "progress"),
        "no progress: {events:?}"
    );

    let callbacks = registry.callbacks(&[], &["test-plugin.stop"]).unwrap();
    let options = Options {
        callbacks,
        ..Options::default()
    };
    let stopped = registry.solve("simplex", &lp, &options).unwrap();
    assert_eq!(stopped.solution.stop_reason, StopReason::Stopped);
    assert_eq!(
        stopped.solution.stopped_by.as_deref(),
        Some("test-plugin.stop")
    );
}

#[test]
fn names_resolve_qualified_short_ambiguous_and_unknown() {
    let registry = Registry::builtin().with(test_entry()).unwrap();
    assert_eq!(registry.resolve_backend("simplex").unwrap(), "simplex");
    assert_eq!(
        registry.resolve_backend("copy").unwrap(),
        "test-plugin.copy"
    );

    let registry = registry.with(twin_entry()).unwrap();
    assert_eq!(
        registry.resolve_backend("copy"),
        Err(RegistryError::Ambiguous {
            kind: Kind::Backend,
            name: "copy".into(),
            candidates: vec!["test-plugin.copy".into(), "twin.copy".into()],
        })
    );
    assert_eq!(registry.resolve_backend("twin.copy").unwrap(), "twin.copy");
    let unknown = registry.resolve_backend("nope").unwrap_err();
    assert_eq!(
        unknown,
        RegistryError::Unknown {
            kind: Kind::Backend,
            name: "nope".into(),
            available: vec![
                "simplex".into(),
                "test-plugin.copy".into(),
                "test-plugin.record".into(),
                "test-plugin.refuses".into(),
                "twin.copy".into()
            ],
        }
    );
    assert!(unknown.to_string().contains("registered: simplex"));
}

fn impostor() -> Plugin {
    Plugin::new("einheit", "0.0.1").lp_backend("other", &[], |_| Ok(CopySolve))
}
einheit::plugin::sdk::plugin_entry!(fn impostor_entry = impostor);

fn duplicated() -> Plugin {
    Plugin::new("dup", "0.0.1")
        .lp_backend("a", &[], |_| Ok(CopySolve))
        .lp_backend("b", &[], |_| Ok(CopySolve))
        .lp_backend("a", &[], |_| Ok(CopySolve))
}
einheit::plugin::sdk::plugin_entry!(fn duplicated_entry = duplicated);

fn badly_named() -> Plugin {
    Plugin::new("Bad", "0.0.1").lp_backend("a", &[], |_| Ok(CopySolve))
}
einheit::plugin::sdk::plugin_entry!(fn badly_named_entry = badly_named);

// Named like the built-in simplex, whose settings are `lp.simplex.…`: this plugin's item `presolve`
// would put its settings at `lp.simplex.presolve.…`, the built-in's presolve table.
fn named_like_a_builtin() -> Plugin {
    Plugin::new("simplex", "0.0.1").lp_backend("presolve", &[], |_| Ok(CopySolve))
}
einheit::plugin::sdk::plugin_entry!(fn named_like_a_builtin_entry = named_like_a_builtin);

fn dotted_item() -> Plugin {
    Plugin::new("ok", "0.0.1").lp_backend("no.dots", &[], |_| Ok(CopySolve))
}
einheit::plugin::sdk::plugin_entry!(fn dotted_item_entry = dotted_item);

#[test]
fn refused_plugins_leave_the_registry_unchanged() {
    let mut registry = Registry::builtin();
    let before = format!("{registry:?}");

    assert_eq!(
        registry.add(impostor_entry()),
        Err(RegistryError::DuplicatePlugin {
            plugin: "einheit".into()
        })
    );
    assert_eq!(
        registry.add(named_like_a_builtin_entry()),
        Err(RegistryError::ReservedName {
            plugin: "simplex".into()
        })
    );
    assert_eq!(
        registry.add(duplicated_entry()),
        Err(RegistryError::DuplicateItem {
            kind: Kind::Backend,
            name: "dup.a".into()
        })
    );
    assert!(matches!(
        registry.add(badly_named_entry()),
        Err(RegistryError::InvalidName { .. })
    ));
    assert!(matches!(
        registry.add(dotted_item_entry()),
        Err(RegistryError::InvalidPlugin { .. })
    ));
    assert_eq!(format!("{registry:?}"), before);
}

#[test]
fn a_plugins_settings_reach_its_items() {
    let lp = fixture("afiro.mps");
    let mut registry = Registry::builtin().with(test_entry()).unwrap();
    registry
        .configure_text("test-plugin.record", [("depth", "3")])
        .unwrap();
    registry
        .solve("test-plugin.record", &lp, &Options::default())
        .unwrap();
    let seen = SEEN.lock().unwrap().clone().unwrap();
    assert_eq!(seen.get("depth"), Some(&Value::Int(3)));
}

#[test]
fn an_item_that_cannot_be_created_is_reported_by_name() {
    let lp = fixture("afiro.mps");
    let registry = Registry::builtin().with(test_entry()).unwrap();
    let err = registry
        .solve("test-plugin.refuses", &lp, &Options::default())
        .unwrap_err();
    assert_eq!(
        err,
        RegistryError::Create {
            name: "test-plugin.refuses".into(),
            reason: "this backend cannot be created".into(),
        }
    );
}
