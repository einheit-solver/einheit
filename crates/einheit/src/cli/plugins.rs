//! The plugin selection a run makes: which plugin libraries it loads, which backend solves it,
//! which observers and controllers watch it, and each plugin's settings — all checked against the
//! registry before the model is read.

use std::path::PathBuf;

use crate::lp::simplex::Callbacks;
use crate::plugin::Registry;

use super::flags::Settings;

/// The backend einheit uses when a run names none.
pub(crate) const BUILTIN_BACKEND: &str = "simplex";

/// What a run selected from the registry.
pub(crate) struct Selection {
    /// The backend's qualified name.
    pub(crate) backend: String,
    /// The observers and controllers `observers.enabled` and `controllers.enabled` named.
    pub(crate) callbacks: Callbacks,
    /// The plugin dual pricer `lp.simplex.method.dual.pricing.use` named, if it named one.
    pub(crate) dual_pricer: Option<crate::lp::DualPricerFactory>,
    /// The plugin primal pricer `lp.simplex.method.primal.pricing.use` named, if it named one.
    pub(crate) primal_pricer: Option<crate::lp::PrimalPricerFactory>,
    /// The plugin ratio test `lp.simplex.method.primal.ratio_test.use` named, if it named one.
    pub(crate) ratio_test: Option<crate::lp::RatioTestFactory>,
}

impl Selection {
    /// Whether the run uses the built-in simplex, whose own pipeline (presolve, scaling, the
    /// dual form, `--stats`, `--dive`) the CLI drives itself.
    pub(crate) fn is_builtin(&self) -> bool {
        self.backend == BUILTIN_BACKEND
    }
}

/// Load the plugin libraries `EINHEIT_PLUGIN_PATH` lists, in order. Refused with the path named
/// when one cannot be loaded or is not a plugin.
pub(crate) fn load_env(registry: &mut Registry) -> Result<(), String> {
    load_paths(registry, &crate::plugin::plugin_path_var())
}

/// Load the plugin libraries `plugins.path` lists, in order.
pub(crate) fn load_settings(registry: &mut Registry, s: &Settings) -> Result<(), String> {
    let paths: Vec<PathBuf> = s.plugin_paths.iter().map(PathBuf::from).collect();
    load_paths(registry, &paths)
}

fn load_paths(registry: &mut Registry, paths: &[PathBuf]) -> Result<(), String> {
    for path in paths {
        for library in crate::plugin::libraries(path) {
            registry.load(&library).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Offer the plugins installed in the user plugin folder, unless `plugins.discover` is off,
/// leaving out those `plugins.disable` names. Call after the libraries named by path are loaded,
/// so a path wins over the folder.
pub(crate) fn offer_installed(registry: &mut Registry, s: &Settings) {
    if !s.plugin_discover {
        return;
    }
    if let Some(dir) = crate::plugin::discover::plugin_dir() {
        registry.offer_folder(&dir);
    }
    registry.withdraw(&s.plugin_disable);
}

/// Load the installed plugins `names` select, then check the project file's plugin list.
/// Warnings about installed plugins that were left out go to standard error, prefixed `prefix`.
pub(crate) fn load_selected<'n>(
    registry: &mut Registry,
    names: impl IntoIterator<Item = &'n str>,
    project: Option<&crate::plugin::discover::Project>,
    prefix: &str,
) -> Result<(), String> {
    let loaded = registry.load_for(names).map_err(|e| e.to_string());
    let checked = loaded.and_then(|()| project.map_or(Ok(()), |p| registry.check_required(p)));
    for warning in registry.take_warnings() {
        eprintln!("{prefix}: warning: {warning}");
    }
    checked
}

/// Load every installed plugin, for a listing. Warnings go to standard error.
pub(crate) fn load_all(registry: &mut Registry, prefix: &str) {
    registry.load_offered();
    for warning in registry.take_warnings() {
        eprintln!("{prefix}: warning: {warning}");
    }
}

/// Whether the backend reading `reads` reads the einheit setting `key`. A backend names the
/// built-in simplex's tables as they sit under `lp.simplex` (`presolve`, `method.dual`), or `*`.
fn reads_key(reads: &[String], key: &str) -> bool {
    let key = key
        .strip_prefix(super::config::BUILTIN_PREFIX)
        .unwrap_or(key);
    reads.iter().any(|table| {
        table == "*"
            || key == table
            || key
                .strip_prefix(table.as_str())
                .is_some_and(|rest| rest.starts_with('.'))
    })
}

/// Configure every plugin the settings name and resolve the selection. Refused with a message
/// naming the key when a plugin, a setting, a part or a combination is not valid.
pub(crate) fn select(registry: &mut Registry, s: &Settings) -> Result<Selection, String> {
    use crate::plugin::Kind;
    let names = s
        .backend
        .iter()
        .chain(&s.observers)
        .chain(&s.controllers)
        .chain(&s.dual_pricer)
        .chain(&s.primal_pricer)
        .chain(&s.ratio_test)
        .map(String::as_str);
    load_selected(registry, names, s.project.as_ref(), "einheit lp")?;
    // The items each strategy selects, by qualified name: a setting may only be given for one of them.
    let backend_named = s.backend.as_deref().unwrap_or(BUILTIN_BACKEND);
    let backend_item = registry
        .resolve(Kind::Backend, backend_named)
        .map_err(|e| format!("`lp.use`: {e}"))?;
    let resolve_all = |kind: Kind, names: &[String], key: &str| -> Result<Vec<String>, String> {
        names
            .iter()
            .map(|n| {
                registry
                    .resolve(kind, n)
                    .map_err(|e| format!("`{key}`: {e}"))
            })
            .collect()
    };
    let observer_items = resolve_all(Kind::Observer, &s.observers, "observers.use")?;
    let controller_items = resolve_all(Kind::Controller, &s.controllers, "controllers.use")?;
    let pricer_key = format!("{}.use", super::config::PRICER_STRATEGY);
    let pricer_item = s
        .dual_pricer
        .as_deref()
        .map(|n| {
            registry
                .resolve(Kind::DualPricer, n)
                .map_err(|e| format!("`{pricer_key}`: {e}"))
        })
        .transpose()?;
    let primal_key = format!("{}.use", super::config::PRIMAL_PRICER_STRATEGY);
    let primal_item = s
        .primal_pricer
        .as_deref()
        .map(|n| {
            registry
                .resolve(Kind::PrimalPricer, n)
                .map_err(|e| format!("`{primal_key}`: {e}"))
        })
        .transpose()?;
    let ratio_key = format!("{}.use", super::config::RATIO_TEST_STRATEGY);
    let ratio_item = s
        .ratio_test
        .as_deref()
        .map(|n| {
            registry
                .resolve(Kind::RatioTest, n)
                .map_err(|e| format!("`{ratio_key}`: {e}"))
        })
        .transpose()?;

    // Each item's values, grouped, in the order given (a later value for a key wins).
    let mut items: Vec<(&str, &str)> = Vec::new();
    for v in &s.plugin_values {
        let selected = match v.strategy.as_str() {
            "lp" => backend_item == v.item,
            "observers" => observer_items.contains(&v.item),
            "controllers" => controller_items.contains(&v.item),
            super::config::PRIMAL_PRICER_STRATEGY => {
                primal_item.as_deref() == Some(v.item.as_str())
            }
            super::config::RATIO_TEST_STRATEGY => ratio_item.as_deref() == Some(v.item.as_str()),
            _ => pricer_item.as_deref() == Some(v.item.as_str()),
        };
        if !selected {
            return Err(format!(
                "`{strategy}.{item}.{key}` sets a setting of `{item}`, which this run does not \
                 select in `{strategy}.use`",
                strategy = v.strategy,
                item = v.item,
                key = v.key
            ));
        }
        if !items.contains(&(v.strategy.as_str(), v.item.as_str())) {
            items.push((&v.strategy, &v.item));
        }
    }
    for (strategy, item) in items {
        let values = s
            .plugin_values
            .iter()
            .filter(|v| v.strategy == strategy && v.item == item)
            .map(|v| (v.key.as_str(), v.text.as_str()));
        registry
            .configure_text(item, values)
            .map_err(|why| format!("`{strategy}.{item}`: {why}"))?;
    }

    let backend = backend_item;
    let reads = registry
        .backend_reads(&backend)
        .map_err(|e| format!("`lp.use`: {e}"))?;
    if let Some(key) = s.keys_set.iter().find(|k| !reads_key(&reads, k)) {
        return Err(format!(
            "`{key}` is a setting of the built-in simplex, and the selected backend \
             `{backend}` does not read it; remove it or select `{BUILTIN_BACKEND}`"
        ));
    }
    if backend != BUILTIN_BACKEND {
        if s.stats {
            return Err(format!(
                "`--stats` prints the built-in simplex's counters; the selected backend is \
                 `{backend}`"
            ));
        }
        if s.dive.is_some() {
            return Err(format!(
                "`--dive` runs the built-in simplex's warm re-solves; the selected backend is \
                 `{backend}`"
            ));
        }
    }

    let observers: Vec<&str> = s.observers.iter().map(String::as_str).collect();
    let controllers: Vec<&str> = s.controllers.iter().map(String::as_str).collect();
    let callbacks = registry
        .callbacks(&observers, &controllers)
        .map_err(|e| format!("`observers.use` / `controllers.use`: {e}"))?;
    let dual_pricer = pricer_item
        .map(|item| {
            registry
                .dual_pricer(&item, &std::collections::BTreeMap::new())
                .map_err(|e| format!("`{pricer_key}`: {e}"))
        })
        .transpose()?;
    let primal_pricer = primal_item
        .map(|item| {
            registry
                .primal_pricer(&item, &std::collections::BTreeMap::new())
                .map_err(|e| format!("`{primal_key}`: {e}"))
        })
        .transpose()?;
    let ratio_test = ratio_item
        .map(|item| {
            registry
                .ratio_test(&item, &std::collections::BTreeMap::new())
                .map_err(|e| format!("`{ratio_key}`: {e}"))
        })
        .transpose()?;
    Ok(Selection {
        backend,
        callbacks,
        dual_pricer,
        primal_pricer,
        ratio_test,
    })
}

#[cfg(test)]
mod tests {
    use super::{BUILTIN_BACKEND, reads_key, select};
    use crate::cli::config;
    use crate::cli::flags::Settings;
    use crate::lp::{Options, Sense, Status};
    use crate::model::ModelBuilder;
    use crate::plugin::Registry;
    use crate::plugin::sdk::{
        Config, DualPricer, Error, LpBackend, LpView, Observer, Plugin, PrimalPricer, RatioChoice,
        RatioTest, RatioView, Setting, SolutionOut, SolveCtx, Status as SdkStatus, StopReason,
        Value,
    };
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The settings the `fast` backend was last created with.
    static SEEN: Mutex<Option<Config>> = Mutex::new(None);

    /// A backend that reports the model infeasible without looking at it.
    struct Fast;

    impl LpBackend for Fast {
        fn solve(
            &mut self,
            _lp: &LpView<'_>,
            _ctx: &SolveCtx<'_>,
            out: &mut SolutionOut<'_>,
        ) -> Result<(), Error> {
            out.set_status(SdkStatus::Infeasible, StopReason::Concluded);
            Ok(())
        }
    }

    struct Quiet;
    impl Observer for Quiet {}

    /// The settings the `lowest` pricer was last created with.
    static PRICER_SEEN: Mutex<Option<Config>> = Mutex::new(None);

    /// A dual pricer that takes the lowest row that may leave.
    struct Lowest;

    impl DualPricer for Lowest {
        fn choose_leaving(&mut self, infeasibility: &[f64]) -> Option<usize> {
            infeasibility.iter().position(|&d| d > 0.0)
        }
    }

    /// The settings the `first` primal pricer was last created with.
    static PRIMAL_SEEN: Mutex<Option<Config>> = Mutex::new(None);
    /// Choices the `first` pricer and the `min` ratio test made.
    static PRIMAL_CHOICES: AtomicUsize = AtomicUsize::new(0);
    static RATIO_CHOICES: AtomicUsize = AtomicUsize::new(0);

    /// A primal pricer that takes the lowest variable that may enter.
    struct First;

    impl PrimalPricer for First {
        fn choose_entering(&mut self, reduced_cost: &[f64]) -> Option<usize> {
            PRIMAL_CHOICES.fetch_add(1, Ordering::Relaxed);
            reduced_cost.iter().position(|&d| d != 0.0)
        }
    }

    /// The exact minimum-ratio test, first row on a tie.
    struct Min;

    impl RatioTest for Min {
        fn choose(&mut self, view: &RatioView<'_>) -> RatioChoice {
            RATIO_CHOICES.fetch_add(1, Ordering::Relaxed);
            let mut best = (view.entering_flip, RatioChoice::Flip);
            for i in 0..view.column.len() {
                let delta = -view.dir * view.column[i];
                if delta.abs() <= view.feas_tol {
                    continue;
                }
                let bound = if delta > 0.0 {
                    view.basic_upper[i]
                } else {
                    view.basic_lower[i]
                };
                let t = ((bound - view.basic_value[i]) / delta).max(0.0);
                if t < best.0 {
                    best = (t, RatioChoice::Row(i));
                }
            }
            if best.0.is_infinite() {
                RatioChoice::Unbounded
            } else {
                best.1
            }
        }
    }

    /// A primal pricer whose every pick is one that may not enter.
    struct Wrong;

    impl PrimalPricer for Wrong {
        fn choose_entering(&mut self, reduced_cost: &[f64]) -> Option<usize> {
            reduced_cost
                .iter()
                .position(|&d| d == 0.0)
                .or(Some(usize::MAX - 7))
        }
    }

    /// A ratio test that always calls the move unbounded.
    struct Endless;

    impl RatioTest for Endless {
        fn choose(&mut self, _view: &RatioView<'_>) -> RatioChoice {
            RatioChoice::Unbounded
        }
    }

    fn test_plugin() -> Plugin {
        Plugin::new("test", "0.1.0")
            .lp_backend("fast", &[], |config| {
                *SEEN.lock().unwrap() = Some(config.clone());
                Ok(Fast)
            })
            .setting(Setting::int("depth", 1, "How deep to look."))
            .setting(Setting::choice(
                "mode",
                &["quick", "thorough"],
                "quick",
                "How to look.",
            ))
            .lp_backend("reads-method", &["method"], |_| Ok(Fast))
            .observer("log", |_| Ok(Quiet))
            .dual_pricer("lowest", |config| {
                *PRICER_SEEN.lock().unwrap() = Some(config.clone());
                Ok(Lowest)
            })
            .setting(Setting::float(
                "floor",
                0.0,
                "Ignore rows below this infeasibility.",
            ))
            .primal_pricer("first", |config| {
                *PRIMAL_SEEN.lock().unwrap() = Some(config.clone());
                Ok(First)
            })
            .setting(Setting::int("skip", 0, "Variables to skip."))
            .primal_pricer("wrong", |_| Ok(Wrong))
            .ratio_test("min", |_| Ok(Min))
            .ratio_test("endless", |_| Ok(Endless))
    }

    /// max 3x + 2y  s.t.  x + y <= 4,  x + 3y <= 6,  y <= 1.5  →  12 at (4, 0).
    fn small_lp() -> crate::lp::Model {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
        let y = b.add_var("y", 2.0, 0.0, 1.5);
        b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
        b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
        b.build().unwrap()
    }

    /// The primal simplex on `lp` with `options`' primal components, presolve off so the loop runs.
    fn primal_solve(lp: &crate::lp::Model, options: Options) -> crate::lp::Solution {
        crate::lp::solve(
            lp,
            &Options {
                driver: crate::lp::Driver::Primal,
                presolve: crate::lp::PresolveMode::Off,
                ..options
            },
        )
    }

    crate::plugin::sdk::plugin_entry!(fn test_entry = test_plugin);

    fn registry() -> Registry {
        Registry::builtin().with(test_entry()).unwrap()
    }

    fn settings(file: &str) -> Settings {
        let mut s = Settings::default();
        let mut applied = Vec::new();
        config::apply_toml(&mut s, file, &mut applied).unwrap();
        s.keys_set = applied;
        s
    }

    #[test]
    fn the_default_selection_is_the_builtin_simplex_with_no_callbacks() {
        let mut registry = registry();
        let selection = select(&mut registry, &Settings::default()).unwrap();
        assert_eq!(selection.backend, BUILTIN_BACKEND);
        assert!(selection.is_builtin());
        assert!(selection.callbacks.is_empty());
    }

    #[test]
    fn a_file_selects_a_backend_observers_and_item_settings() {
        let mut registry = registry();
        let s = settings(
            r#"
            [lp]
            use = "fast"
            [lp."test.fast"]
            depth = 3
            [observers]
            use = ["log"]
            "#,
        );
        let selection = select(&mut registry, &s).unwrap();
        assert_eq!(selection.backend, "test.fast");
        assert!(!selection.callbacks.is_empty());
        let mut b = ModelBuilder::new();
        b.sense(Sense::Minimize);
        b.add_var("x", 1.0, 0.0, 1.0);
        let lp = b.build().unwrap();
        let solved = registry
            .solve(&selection.backend, &lp, &Options::default())
            .unwrap();
        assert_eq!(solved.solution.status, Status::Infeasible);
        let config = SEEN.lock().unwrap().clone().unwrap();
        assert_eq!(config.get("depth"), Some(&Value::Int(3)));
        assert_eq!(config.get("mode"), Some(&Value::Str("quick".into())));
    }

    #[test]
    fn set_takes_the_same_keys_as_a_file() {
        let mut s = Settings::default();
        let mut applied = Vec::new();
        for a in [
            "lp.use=test.fast",
            "observers.use=log, test.log",
            "lp.test.fast.mode=thorough",
            "plugins.path=/opt/a.so, /opt/plugins",
        ] {
            config::apply_set(&mut s, a, &mut applied).unwrap();
        }
        assert_eq!(s.backend.as_deref(), Some("test.fast"));
        assert_eq!(s.observers, ["log", "test.log"]);
        assert_eq!(s.plugin_paths, ["/opt/a.so", "/opt/plugins"]);
        assert_eq!(
            s.plugin_values,
            [crate::cli::flags::PluginValue {
                strategy: "lp".into(),
                item: "test.fast".into(),
                key: "mode".into(),
                text: "thorough".into(),
            }]
        );
    }

    #[test]
    fn item_settings_are_checked_against_the_item() {
        let mut registry = registry();
        let fast = "[lp]\nuse = \"test.fast\"\n[lp.\"test.fast\"]\n";
        for (file, want) in [
            (
                format!("{fast}depth = \"deep\""),
                "`depth` wants an integer",
            ),
            (
                format!("{fast}mode = \"fast\""),
                "wants one of: quick, thorough",
            ),
            (
                format!("{fast}width = 2"),
                "has no setting `width`; it has: depth, mode",
            ),
            (
                "[lp.\"test.fast\"]\ndepth = 2".to_string(),
                "which this run does not select in `lp.use`",
            ),
            (
                "[observers.\"test.log\"]\nlevel = 2".to_string(),
                "which this run does not select in `observers.use`",
            ),
            (
                "[lp]\nuse = \"slow\"".to_string(),
                "no backend is named `slow`",
            ),
            (
                "[observers]\nuse = [\"loud\"]".to_string(),
                "no observer is named `loud`",
            ),
        ] {
            let err = select(&mut registry, &settings(&file)).err().unwrap();
            assert!(err.contains(want), "{file}: {err}");
        }
    }

    #[test]
    fn keys_the_tree_replaced_are_refused_with_the_new_key() {
        for (file, want) in [
            (
                "[lp]\nbackend = \"test.fast\"",
                "`lp.backend` is now `lp.use`",
            ),
            (
                "[observers]\nenabled = [\"log\"]",
                "`observers.enabled` is now `observers.use`",
            ),
            ("[plugins.test]\ndepth = 3", "`lp.test.<item>.depth`"),
        ] {
            let mut s = Settings::default();
            let mut applied = Vec::new();
            let err = config::apply_toml(&mut s, file, &mut applied).unwrap_err();
            assert!(err.contains(want), "{file}: {err}");
        }
    }

    #[test]
    fn a_setting_the_backend_does_not_read_is_refused() {
        let mut registry = registry();
        let s = settings("[lp]\nuse = \"test.fast\"\n[lp.simplex.presolve]\nmode = \"off\"");
        let err = select(&mut registry, &s).err().unwrap();
        assert!(err.contains("`lp.simplex.presolve.mode`"), "{err}");
        assert!(err.contains("`test.fast` does not read it"), "{err}");

        // The same setting is fine on the built-in simplex, and a backend that reads its table.
        let s = settings("[lp.simplex.presolve]\nmode = \"off\"");
        select(&mut registry, &s).unwrap();
        let s = settings("[lp]\nuse = \"reads-method\"\n[lp.simplex.method]\nuse = \"primal\"");
        select(&mut registry, &s).unwrap();
    }

    #[test]
    fn stats_and_dive_are_refused_on_a_plugin_backend() {
        let mut registry = registry();
        let mut s = settings("[lp]\nuse = \"test.fast\"");
        s.stats = true;
        assert!(select(&mut registry, &s).err().unwrap().contains("--stats"));
        s.stats = false;
        s.dive = Some("nodes.txt".into());
        assert!(select(&mut registry, &s).err().unwrap().contains("--dive"));
    }

    /// `einheit config` prints the selection and item settings as a file that loads back to them.
    #[test]
    fn printed_plugin_settings_load_to_the_same_selection() {
        let registry = registry();
        let s = settings(
            "[lp]\nuse = \"test.fast\"\n[observers]\nuse = [\"test.log\"]\n\
             [plugins]\npath = [\"/opt/plugins\"]\n[lp.\"test.fast\"]\ndepth = 5",
        );
        let printed = config::render_plugins(&s, &registry);
        assert!(printed.contains("[lp.\"test.fast\"]"), "{printed}");
        assert!(printed.contains("# mode = \"quick\""), "{printed}");
        let back = settings(&printed);
        assert_eq!(back.backend, s.backend);
        assert_eq!(back.observers, s.observers);
        assert_eq!(back.plugin_paths, s.plugin_paths);
        assert_eq!(back.plugin_values, s.plugin_values);
    }

    #[test]
    fn a_backend_reads_a_table_and_its_keys() {
        let method = ["method".to_string()];
        assert!(reads_key(&method, "lp.simplex.method.use"));
        assert!(reads_key(&method, "lp.simplex.method.dual.pricing.use"));
        assert!(!reads_key(&method, "lp.simplex.methods"));
        assert!(!reads_key(&method, "lp.simplex.presolve.mode"));
        assert!(reads_key(&["*".to_string()], "lp.simplex.presolve.mode"));
    }

    #[test]
    fn a_directory_of_plugins_loads_its_libraries_in_name_order() {
        let dir = std::env::temp_dir().join(format!("einheit-plugin-dir-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let suffix = std::env::consts::DLL_SUFFIX;
        for name in [
            format!("b{suffix}"),
            format!("a{suffix}"),
            "notes.txt".to_string(),
        ] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let found = crate::plugin::libraries(&dir);
        let names: Vec<String> = found
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, [format!("a{suffix}"), format!("b{suffix}")]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A plugin's dual pricer selected in the tree, with its setting, runs inside the built-in
    /// dual simplex: the solve reaches the optimum and names the pricer.
    #[test]
    fn a_plugin_dual_pricer_is_selected_in_the_tree_and_runs_in_the_dual_simplex() {
        let mut registry = registry();
        let s = settings(
            r#"
            [lp.simplex.method.dual.pricing]
            use = "test.lowest"
            [lp.simplex.method.dual.pricing."test.lowest"]
            floor = 0.5
            "#,
        );
        let selection = select(&mut registry, &s).unwrap();
        let pricer = selection.dual_pricer.expect("the pricer is selected");
        assert_eq!(pricer.name(), "test.lowest");
        assert_eq!(
            PRICER_SEEN.lock().unwrap().clone().unwrap().get("floor"),
            Some(&Value::Float(0.5))
        );
        // max 3x + 2y  s.t.  x + y <= 4,  x + 3y <= 6  →  12 at (4, 0).
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 3.0, 0.0, f64::INFINITY);
        let y = b.add_var("y", 2.0, 0.0, f64::INFINITY);
        b.add_constraint("c1", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
        b.add_constraint("c2", &[(x, 1.0), (y, 3.0)], f64::NEG_INFINITY, 6.0);
        let lp = b.build().unwrap();
        let sol = crate::lp::solve(
            &lp,
            &Options {
                dual_pricer: Some(pricer),
                ..Options::default()
            },
        );
        assert_eq!(sol.status, Status::Optimal);
        assert!((sol.objective - 12.0).abs() < 1e-9);
        assert!(
            sol.composition.contains("test.lowest"),
            "{}",
            sol.composition
        );
    }

    /// `--set` takes the same keys; a built-in pricer's name selects no plugin, and a plugin
    /// pricer's setting is refused unless that pricer is selected.
    #[test]
    fn the_pricer_slot_takes_set_and_refuses_an_unselected_pricers_setting() {
        let mut registry = registry();
        let mut s = Settings::default();
        let mut applied = Vec::new();
        for a in [
            "lp.simplex.method.dual.pricing.use=test.lowest",
            "lp.simplex.method.dual.pricing.test.lowest.floor=1",
        ] {
            config::apply_set(&mut s, a, &mut applied).unwrap();
        }
        assert_eq!(s.dual_pricer.as_deref(), Some("test.lowest"));
        assert!(select(&mut registry, &s).unwrap().dual_pricer.is_some());

        let mut s = Settings::default();
        config::apply_set(
            &mut s,
            "lp.simplex.method.dual.pricing.use=dantzig",
            &mut applied,
        )
        .unwrap();
        assert!(s.dual_pricer.is_none());
        assert_eq!(s.opts.edge_weight, crate::lp::EdgeWeightMode::DualDantzig);
        config::apply_set(
            &mut s,
            "lp.simplex.method.dual.pricing.test.lowest.floor=1",
            &mut applied,
        )
        .unwrap();
        let why = select(&mut registry, &s).err().unwrap();
        assert!(why.contains("does not select"), "{why}");

        let mut s = Settings::default();
        config::apply_set(
            &mut s,
            "lp.simplex.method.dual.pricing.use=test.nope",
            &mut applied,
        )
        .unwrap();
        let why = select(&mut registry, &s).err().unwrap();
        assert!(why.contains("lp.simplex.method.dual.pricing.use"), "{why}");
    }

    /// A plugin's primal pricer and ratio test, selected in the tree with a setting, run inside
    /// the built-in primal simplex: the solve reaches the optimum, both are asked, and the
    /// composition names them.
    #[test]
    fn a_plugin_primal_pricer_and_ratio_test_are_selected_and_run_in_the_primal_simplex() {
        let mut registry = registry();
        let s = settings(
            r#"
            [lp.simplex.method.primal.pricing]
            use = "test.first"
            [lp.simplex.method.primal.pricing."test.first"]
            skip = 2
            [lp.simplex.method.primal.ratio_test]
            use = "test.min"
            "#,
        );
        let selection = select(&mut registry, &s).unwrap();
        let pricer = selection.primal_pricer.expect("the pricer is selected");
        let ratio = selection.ratio_test.expect("the ratio test is selected");
        assert_eq!(pricer.name(), "test.first");
        assert_eq!(ratio.name(), "test.min");
        assert_eq!(
            PRIMAL_SEEN.lock().unwrap().clone().unwrap().get("skip"),
            Some(&Value::Int(2))
        );
        let (pricer_before, ratio_before) = (
            PRIMAL_CHOICES.load(Ordering::Relaxed),
            RATIO_CHOICES.load(Ordering::Relaxed),
        );
        let sol = primal_solve(
            &small_lp(),
            Options {
                primal_pricer: Some(pricer),
                primal_ratio_rule: Some(ratio),
                ..Options::default()
            },
        );
        assert_eq!(sol.status, Status::Optimal);
        assert!((sol.objective - 12.0).abs() < 1e-9, "{}", sol.objective);
        assert!(PRIMAL_CHOICES.load(Ordering::Relaxed) > pricer_before);
        assert!(RATIO_CHOICES.load(Ordering::Relaxed) > ratio_before);
        assert!(
            sol.composition.contains("test.first") && sol.composition.contains("test.min"),
            "{}",
            sol.composition
        );
    }

    /// A pick that may not enter and a ratio test that calls every move unbounded are replaced by
    /// einheit's own choices, so the solve still reaches the optimum and does not report the
    /// bounded model unbounded.
    #[test]
    fn a_plugins_invalid_primal_picks_are_replaced() {
        let registry = registry();
        let none = std::collections::BTreeMap::new();
        let sol = primal_solve(
            &small_lp(),
            Options {
                primal_pricer: Some(registry.primal_pricer("test.wrong", &none).unwrap()),
                primal_ratio_rule: Some(registry.ratio_test("test.endless", &none).unwrap()),
                ..Options::default()
            },
        );
        assert_eq!(sol.status, Status::Optimal);
        assert!((sol.objective - 12.0).abs() < 1e-9, "{}", sol.objective);
    }

    /// einheit's own primal pricers and ratio tests resolve by name to the primal simplex's own
    /// types, which reach the same optimum as the defaults.
    #[test]
    fn einheits_own_primal_components_resolve_by_name() {
        let registry = registry();
        let none = std::collections::BTreeMap::new();
        for (pricer, ratio) in [("dantzig", "standard"), ("devex", "harris")] {
            let pricer = registry.primal_pricer(pricer, &none).unwrap();
            let ratio = registry.ratio_test(ratio, &none).unwrap();
            let sol = primal_solve(
                &small_lp(),
                Options {
                    primal_pricer: Some(pricer),
                    primal_ratio_rule: Some(ratio),
                    ..Options::default()
                },
            );
            assert_eq!(sol.status, Status::Optimal);
            assert!((sol.objective - 12.0).abs() < 1e-9);
        }
    }

    /// `--set` takes the primal strategies' keys: a plugin's item by its qualified name, one of
    /// einheit's own through the option table, a plugin setting only for the selected item, and
    /// the ratio test's former leaf key refused with its new name.
    #[test]
    fn the_primal_strategies_take_set_and_refuse_the_former_ratio_test_key() {
        let mut registry = registry();
        let mut applied = Vec::new();
        let mut s = Settings::default();
        for a in [
            "lp.simplex.method.primal.pricing.use=test.first",
            "lp.simplex.method.primal.pricing.test.first.skip=1",
            "lp.simplex.method.primal.ratio_test.use=test.min",
        ] {
            config::apply_set(&mut s, a, &mut applied).unwrap();
        }
        assert_eq!(s.primal_pricer.as_deref(), Some("test.first"));
        assert_eq!(s.ratio_test.as_deref(), Some("test.min"));
        let selection = select(&mut registry, &s).unwrap();
        assert!(selection.primal_pricer.is_some() && selection.ratio_test.is_some());

        let mut s = Settings::default();
        config::apply_set(
            &mut s,
            "lp.simplex.method.primal.ratio_test.use=standard",
            &mut applied,
        )
        .unwrap();
        assert!(s.ratio_test.is_none());
        assert_eq!(
            s.opts.primal_ratio_test,
            crate::lp::simplex::PrimalRatioTest::Standard
        );
        config::apply_set(
            &mut s,
            "lp.simplex.method.primal.pricing.test.first.skip=1",
            &mut applied,
        )
        .unwrap();
        let why = select(&mut registry, &s).err().unwrap();
        assert!(why.contains("does not select"), "{why}");

        let why = config::apply_set(
            &mut Settings::default(),
            "lp.simplex.method.primal.ratio_test=harris",
            &mut applied,
        )
        .err()
        .unwrap();
        assert!(
            why.contains("lp.simplex.method.primal.ratio_test.use"),
            "{why}"
        );
    }
}
