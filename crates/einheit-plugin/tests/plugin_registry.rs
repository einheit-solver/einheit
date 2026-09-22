//! **The plugin registry gate** — a plugin defined outside einheit registers a backend, an
//! observer, a controller and an item of its own kind, and each is selected by name alone.
//!
//! Arms:
//! * the built-in `einheit.simplex` through the registry is bit-identical to `lp::solve`;
//! * a plugin's backend (the simplex with a Dantzig dual pricer, composed as a type) runs when
//!   named, reports its plugin, and reaches the same optimum;
//! * observers and controllers are built by name, see the solve start, its progress and its end
//!   in that order, and a named controller stops the solve;
//! * names: qualified, a unique short name, an ambiguous short name refused with its candidates, an
//!   unknown name refused with what is registered;
//! * refusals: a duplicate plugin, a duplicate item and an invalid name each refuse the plugin and
//!   leave the registry unchanged;
//! * a plugin's settings reach its factories; an extension kind round-trips.

use std::sync::{Arc, Mutex};

use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Carry, WithDualPricer, solve_as};
use einheit_lp::{
    Control, Controller, DualDantzig, Lp, Observer, Options, Progress, Solution, SolveInfo, Status,
    StopReason, fnv1a_f64s,
};
use einheit_plugin::{
    Kind, LpBackend, Plugin, PluginConfig, Registrar, Registry, RegistryError, SolveCtx, Value,
};

fn fixture(name: &str) -> Lp {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../einheit-lp/tests/fixtures");
    path.push(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
    parse_mps(&text).unwrap_or_else(|e| panic!("parse {name}: {e:?}"))
}

fn identity(s: &Solution) -> (Status, u64, u64, u64) {
    (s.status, s.objective.to_bits(), s.iters, fnv1a_f64s(&s.x))
}

/// The carry with its dual pricer replaced by Dantzig's rule, as a whole backend.
struct DantzigBackend;

impl LpBackend for DantzigBackend {
    fn solve(&mut self, lp: &Lp, ctx: &SolveCtx<'_>) -> Solution {
        solve_as::<WithDualPricer<Carry, DualDantzig>>(lp, ctx.options)
    }
}

/// Events an observer saw, in order.
#[derive(Default)]
struct Journal(Mutex<Vec<String>>);

impl Observer for Journal {
    fn on_solve_start(&self, info: &SolveInfo<'_>) {
        self.0
            .lock()
            .unwrap()
            .push(format!("start {}", info.backend));
    }
    fn on_progress(&self, _: &Progress) {
        self.0.lock().unwrap().push("progress".into());
    }
    fn on_solve_end(&self, s: &Solution) {
        self.0.lock().unwrap().push(format!("end {:?}", s.status));
    }
}

struct StopAtOnce;

impl Controller for StopAtOnce {
    fn name(&self) -> &str {
        "test-plugin.stop"
    }
    fn poll(&self, _: &Progress) -> Control {
        Control::Stop
    }
}

/// A kind of item this test defines, the way `einheit-mip` defines a brancher kind.
trait Greeting: Send + Sync {
    fn greet(&self) -> String;
}

struct Hello(String);

impl Greeting for Hello {
    fn greet(&self) -> String {
        format!("hello {}", self.0)
    }
}

struct TestPlugin {
    journal: Arc<Journal>,
    seen_config: Arc<Mutex<Option<PluginConfig>>>,
}

impl Plugin for TestPlugin {
    fn name(&self) -> &'static str {
        "test-plugin"
    }
    fn version(&self) -> &'static str {
        "0.1.0"
    }
    fn register(&self, r: &mut Registrar<'_>) {
        let seen = Arc::clone(&self.seen_config);
        r.lp_backend("dantzig", move |config| {
            *seen.lock().unwrap() = Some(config.clone());
            Box::new(DantzigBackend)
        });
        let journal = Arc::clone(&self.journal);
        r.observer("journal", move |_| journal.clone());
        r.controller("stop", |_| Arc::new(StopAtOnce));
        r.extension::<dyn Greeting>("hello", Arc::new(Hello("plugin".into())));
    }
}

fn test_plugin() -> (TestPlugin, Arc<Journal>, Arc<Mutex<Option<PluginConfig>>>) {
    let journal = Arc::new(Journal::default());
    let seen = Arc::new(Mutex::new(None));
    (
        TestPlugin {
            journal: Arc::clone(&journal),
            seen_config: Arc::clone(&seen),
        },
        journal,
        seen,
    )
}

/// A second plugin whose backend has the same short name, to make `dantzig` ambiguous.
struct Twin;

impl Plugin for Twin {
    fn name(&self) -> &'static str {
        "twin"
    }
    fn version(&self) -> &'static str {
        "1.0.0"
    }
    fn register(&self, r: &mut Registrar<'_>) {
        r.lp_backend("dantzig", |_| Box::new(DantzigBackend));
    }
}

#[test]
fn the_builtin_backend_is_the_library_solve() {
    let lp = fixture("afiro.mps");
    let registry = Registry::builtin();
    let solved = registry
        .solve("einheit.simplex", &lp, &Options::default())
        .unwrap();
    let direct = einheit_lp::solve(&lp, &Options::default());
    assert_eq!(identity(&solved.solution), identity(&direct));
    assert_eq!(solved.backend, "einheit.simplex");
    assert_eq!(
        solved.plugin,
        format!("einheit@{}", einheit_plugin::VERSION)
    );
    assert_eq!(registry.added_plugins().count(), 0);
}

#[test]
fn a_plugin_backend_runs_when_named() {
    let lp = fixture("afiro.mps");
    let (plugin, _, _) = test_plugin();
    let registry = Registry::builtin().with(plugin).unwrap();
    let solved = registry
        .solve("test-plugin.dantzig", &lp, &Options::default())
        .unwrap();
    let carry = einheit_lp::solve(&lp, &Options::default());
    assert_eq!(solved.solution.status, Status::Optimal);
    assert!((solved.solution.objective - carry.objective).abs() <= 1e-6);
    assert!(solved.solution.composition.contains("DualDantzig"));
    assert_eq!(solved.plugin, "test-plugin@0.1.0");
    let added: Vec<String> = registry.added_plugins().map(ToString::to_string).collect();
    assert_eq!(added, ["test-plugin@0.1.0"]);
}

#[test]
fn observers_see_start_progress_end_and_a_controller_stops() {
    let lp = fixture("25fv47.mps");
    let (plugin, journal, _) = test_plugin();
    let registry = Registry::builtin().with(plugin).unwrap();

    let callbacks = registry.callbacks(&["journal"], &[]).unwrap();
    let options = Options {
        callbacks,
        ..Options::default()
    };
    let solved = registry.solve("simplex", &lp, &options).unwrap();
    assert_eq!(solved.solution.status, Status::Optimal);
    let events = journal.0.lock().unwrap().clone();
    assert_eq!(events.first().unwrap(), "start einheit.simplex");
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
    let stopped = registry.solve("einheit.simplex", &lp, &options).unwrap();
    assert_eq!(stopped.solution.stop_reason, StopReason::Stopped);
    assert_eq!(
        stopped.solution.stopped_by.as_deref(),
        Some("test-plugin.stop")
    );
}

#[test]
fn names_resolve_qualified_short_ambiguous_and_unknown() {
    let (plugin, _, _) = test_plugin();
    let registry = Registry::builtin().with(plugin).unwrap();
    assert_eq!(
        registry.resolve_backend("simplex").unwrap(),
        "einheit.simplex"
    );
    assert_eq!(
        registry.resolve_backend("dantzig").unwrap(),
        "test-plugin.dantzig"
    );

    let registry = registry.with(Twin).unwrap();
    assert_eq!(
        registry.resolve_backend("dantzig"),
        Err(RegistryError::Ambiguous {
            kind: Kind::Backend,
            name: "dantzig".into(),
            candidates: vec!["test-plugin.dantzig".into(), "twin.dantzig".into()],
        })
    );
    assert_eq!(
        registry.resolve_backend("twin.dantzig").unwrap(),
        "twin.dantzig"
    );
    let unknown = registry.resolve_backend("nope").unwrap_err();
    assert_eq!(
        unknown,
        RegistryError::Unknown {
            kind: Kind::Backend,
            name: "nope".into(),
            available: vec![
                "einheit.simplex".into(),
                "test-plugin.dantzig".into(),
                "twin.dantzig".into()
            ],
        }
    );
    assert!(unknown.to_string().contains("registered: einheit.simplex"));
}

struct Named(&'static str, &'static [&'static str]);

impl Plugin for Named {
    fn name(&self) -> &'static str {
        self.0
    }
    fn version(&self) -> &'static str {
        "0.0.1"
    }
    fn register(&self, r: &mut Registrar<'_>) {
        for item in self.1 {
            r.lp_backend(item, |_| Box::new(DantzigBackend));
        }
    }
}

#[test]
fn refused_plugins_leave_the_registry_unchanged() {
    let mut registry = Registry::builtin();
    let before = format!("{registry:?}");

    assert_eq!(
        registry.add(&Named("einheit", &["other"])),
        Err(RegistryError::DuplicatePlugin {
            plugin: "einheit".into()
        })
    );
    assert_eq!(
        registry.add(&Named("dup", &["a", "b", "a"])),
        Err(RegistryError::DuplicateItem {
            kind: Kind::Backend,
            name: "dup.a".into()
        })
    );
    assert!(matches!(
        registry.add(&Named("Bad", &["a"])),
        Err(RegistryError::InvalidName { .. })
    ));
    assert!(matches!(
        registry.add(&Named("ok", &["no.dots"])),
        Err(RegistryError::InvalidName { .. })
    ));
    assert_eq!(format!("{registry:?}"), before);
}

#[test]
fn a_plugins_settings_reach_its_factories() {
    let lp = fixture("afiro.mps");
    let (plugin, _, seen) = test_plugin();
    let mut registry = Registry::builtin().with(plugin).unwrap();
    registry.configure(
        "test-plugin",
        PluginConfig::new().with("depth", Value::Int(3)),
    );
    registry
        .solve("test-plugin.dantzig", &lp, &Options::default())
        .unwrap();
    let seen = seen.lock().unwrap().clone().unwrap();
    assert_eq!(seen.get("depth"), Some(&Value::Int(3)));
}

#[test]
fn an_extension_kind_round_trips() {
    let (plugin, _, _) = test_plugin();
    let registry = Registry::builtin().with(plugin).unwrap();
    let hello = registry.extension::<dyn Greeting>("hello").unwrap();
    assert_eq!(hello.greet(), "hello plugin");
    let same = registry
        .extension::<dyn Greeting>("test-plugin.hello")
        .unwrap();
    assert_eq!(same.greet(), "hello plugin");
    assert!(matches!(
        registry.extension::<dyn Greeting>("missing"),
        Err(RegistryError::Unknown { .. })
    ));
    assert_eq!(
        registry.names(Kind::Extension(std::any::type_name::<dyn Greeting>())),
        ["test-plugin.hello"]
    );
}
