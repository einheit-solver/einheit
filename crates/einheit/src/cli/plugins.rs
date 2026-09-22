//! The plugin selection a run makes: which backend solves it, which observers and controllers
//! watch it, and each plugin's settings — all checked against the registry before the model is
//! read.

use einheit_lp::simplex::{Callbacks, SeatFns, SeatKind};
use einheit_plugin::Registry;

use super::flags::Settings;

/// The backend einheit uses when a run names none.
pub(crate) const BUILTIN_BACKEND: &str = "einheit.simplex";

/// What a run selected from the registry.
pub(crate) struct Selection {
    /// The backend's qualified name.
    pub(crate) backend: String,
    /// The observers and controllers `observers.enabled` and `controllers.enabled` named.
    pub(crate) callbacks: Callbacks,
    /// `lp.seat`: the seat's qualified name and the functions that run it.
    pub(crate) seat: Option<(String, SeatFns)>,
}

/// The settings that choose what a seat replaces: with that seat taken by a plugin type they
/// would be ignored, so the run is refused instead. A key ending in `.` covers its whole table.
fn seat_conflicts(kind: SeatKind) -> &'static [&'static str] {
    match kind {
        SeatKind::DualPricer => &["dual_simplex.pricing"],
        SeatKind::DualRatioTest => &[
            "dual_simplex.ratio_test.bound_flip",
            "dual_simplex.ratio_test.movability_screen",
        ],
        SeatKind::DualPhase1 => &["dual_simplex.phase1.method"],
        SeatKind::Pricing => &["primal_simplex.pricer"],
        SeatKind::Basis => &["factorization."],
        SeatKind::Presolver => &["presolve."],
        _ => &[],
    }
}

/// Whether `key` is one of `conflicts`. `presolve.mode` stays: it says whether the presolver
/// runs, not which one.
fn conflicts_with(conflicts: &[&str], key: &str) -> bool {
    key != "presolve.mode"
        && conflicts.iter().any(|c| {
            if c.ends_with('.') {
                key.starts_with(c)
            } else {
                key == *c
            }
        })
}

impl Selection {
    /// Whether the run uses the built-in simplex, whose own pipeline (presolve, scaling, the
    /// dual form, `--stats`, `--dive`) the CLI drives itself.
    pub(crate) fn is_builtin(&self) -> bool {
        self.backend == BUILTIN_BACKEND
    }
}

/// Whether the backend reading `reads` reads the einheit setting `key`.
fn reads_key(reads: &[&str], key: &str) -> bool {
    reads.iter().any(|table| {
        *table == "*"
            || key == *table
            || key
                .strip_prefix(*table)
                .is_some_and(|rest| rest.starts_with('.'))
    })
}

/// Configure every plugin the settings name and resolve the selection. Refused with a message
/// naming the key when a plugin, a setting, a part or a combination is not valid.
pub(crate) fn select(registry: &mut Registry, s: &Settings) -> Result<Selection, String> {
    // Each plugin's values, grouped, in the order given (a later value for a key wins).
    let mut plugins: Vec<&str> = Vec::new();
    for (plugin, _, _) in &s.plugin_values {
        if !plugins.contains(&plugin.as_str()) {
            plugins.push(plugin);
        }
    }
    for plugin in plugins {
        let values = s
            .plugin_values
            .iter()
            .filter(|(p, _, _)| p == plugin)
            .map(|(_, k, v)| (k.as_str(), v.as_str()));
        registry.configure_text(plugin, values)?;
    }

    let asked = s.backend.as_deref().unwrap_or(BUILTIN_BACKEND);
    let backend = registry
        .resolve_backend(asked)
        .map_err(|e| format!("`lp.backend`: {e}"))?;
    let reads = registry
        .backend_reads(&backend)
        .map_err(|e| format!("`lp.backend`: {e}"))?;
    if let Some(key) = s.keys_set.iter().find(|k| !reads_key(reads, k)) {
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

    let seat = match &s.seat {
        None => None,
        Some(name) => {
            if backend != BUILTIN_BACKEND {
                return Err(format!(
                    "`lp.seat` replaces a seat of the built-in simplex; the selected backend is \
                     `{backend}`"
                ));
            }
            if s.dive.is_some() {
                return Err(
                    "`--dive` runs the built-in simplex's warm re-solves, which take \
                            no plugin seat; remove `lp.seat`"
                        .to_string(),
                );
            }
            let (qualified, fns) = registry.seat(name).map_err(|e| format!("`lp.seat`: {e}"))?;
            let conflicts = seat_conflicts(fns.kind);
            if let Some(key) = s.keys_set.iter().find(|k| conflicts_with(conflicts, k)) {
                return Err(format!(
                    "`{key}` chooses the {} that `lp.seat = \"{qualified}\"` replaces; remove one",
                    fns.kind.name().replace('_', " ")
                ));
            }
            Some((qualified, fns))
        }
    };

    let observers: Vec<&str> = s.observers.iter().map(String::as_str).collect();
    let controllers: Vec<&str> = s.controllers.iter().map(String::as_str).collect();
    let callbacks = registry
        .callbacks(&observers, &controllers)
        .map_err(|e| format!("`observers.enabled` / `controllers.enabled`: {e}"))?;
    Ok(Selection {
        backend,
        callbacks,
        seat,
    })
}

#[cfg(test)]
mod tests {
    use super::{BUILTIN_BACKEND, reads_key, select};
    use crate::cli::config;
    use crate::cli::flags::Settings;
    use einheit_lp::{Lp, Progress, Solution};
    use einheit_plugin::{
        LpBackend, Plugin, PluginConfig, Registrar, Registry, SettingKind, SettingSpec, SolveCtx,
        Value,
    };
    use std::sync::{Arc, Mutex};

    /// A backend that solves with the built-in simplex and records the settings it was built with.
    struct Fast;

    impl LpBackend for Fast {
        fn solve(&mut self, lp: &Lp, ctx: &SolveCtx<'_>) -> Solution {
            einheit_lp::solve(lp, ctx.options)
        }
    }

    struct Test(Arc<Mutex<Option<PluginConfig>>>);

    impl Plugin for Test {
        fn name(&self) -> &'static str {
            "test"
        }
        fn version(&self) -> &'static str {
            "0.1.0"
        }
        fn register(&self, r: &mut Registrar<'_>) {
            let seen = Arc::clone(&self.0);
            r.lp_backend("fast", move |config| {
                *seen.lock().unwrap() = Some(config.clone());
                Box::new(Fast)
            });
            r.lp_backend_reading(&["simplex"], "reads-simplex", |_| Box::new(Fast));
            r.observer("log", |_| Arc::new(|_: &Progress| {}));
            r.setting(SettingSpec::new(
                "depth",
                SettingKind::Int,
                Value::Int(1),
                "How deep to look.",
            ));
            r.setting(SettingSpec::new(
                "mode",
                SettingKind::Choice(&["quick", "thorough"]),
                Value::Str("quick".into()),
                "How to look.",
            ));
        }
    }

    fn registry() -> (Registry, Arc<Mutex<Option<PluginConfig>>>) {
        let seen = Arc::new(Mutex::new(None));
        (
            Registry::builtin().with(Test(Arc::clone(&seen))).unwrap(),
            seen,
        )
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
        let (mut registry, _) = registry();
        let selection = select(&mut registry, &Settings::default()).unwrap();
        assert_eq!(selection.backend, BUILTIN_BACKEND);
        assert!(selection.is_builtin());
        assert!(selection.callbacks.is_empty());
    }

    #[test]
    fn a_file_selects_a_backend_observers_and_plugin_settings() {
        let (mut registry, seen) = registry();
        let s = settings(
            r#"
            [lp]
            backend = "fast"
            [observers]
            enabled = ["log"]
            [plugins.test]
            depth = 3
            "#,
        );
        let selection = select(&mut registry, &s).unwrap();
        assert_eq!(selection.backend, "test.fast");
        assert!(!selection.callbacks.is_empty());
        registry.backend(&selection.backend).unwrap();
        let config = seen.lock().unwrap().clone().unwrap();
        assert_eq!(config.get("depth"), Some(&Value::Int(3)));
        assert_eq!(config.get("mode"), Some(&Value::Str("quick".into())));
    }

    #[test]
    fn set_takes_the_same_keys_as_a_file() {
        let mut s = Settings::default();
        let mut applied = Vec::new();
        for a in [
            "lp.backend=test.fast",
            "observers.enabled=log, test.log",
            "plugins.test.mode=thorough",
        ] {
            config::apply_set(&mut s, a, &mut applied).unwrap();
        }
        assert_eq!(s.backend.as_deref(), Some("test.fast"));
        assert_eq!(s.observers, ["log", "test.log"]);
        assert_eq!(
            s.plugin_values,
            [(
                "test".to_string(),
                "mode".to_string(),
                "thorough".to_string()
            )]
        );
    }

    #[test]
    fn plugin_settings_are_checked_against_the_plugin() {
        let (mut registry, _) = registry();
        for (file, want) in [
            (
                "[plugins.test]\ndepth = \"deep\"",
                "`plugins.test.depth`: wants an integer",
            ),
            (
                "[plugins.test]\nmode = \"fast\"",
                "wants one of: quick, thorough",
            ),
            (
                "[plugins.test]\nwidth = 2",
                "unknown setting; `test` has: depth, mode",
            ),
            ("[plugins.nope]\nx = 1", "no plugin is named `nope`"),
            ("[lp]\nbackend = \"slow\"", "no backend is named `slow`"),
            (
                "[observers]\nenabled = [\"loud\"]",
                "no observer is named `loud`",
            ),
        ] {
            let err = select(&mut registry, &settings(file)).err().unwrap();
            assert!(err.contains(want), "{file}: {err}");
        }
    }

    #[test]
    fn a_setting_the_backend_does_not_read_is_refused() {
        let (mut registry, _) = registry();
        let s = settings("[lp]\nbackend = \"test.fast\"\n[presolve]\nmode = \"off\"");
        let err = select(&mut registry, &s).err().unwrap();
        assert!(err.contains("`presolve.mode`"), "{err}");
        assert!(err.contains("`test.fast` does not read it"), "{err}");

        // The same setting is fine on the built-in simplex, and a backend that reads its table.
        let s = settings("[presolve]\nmode = \"off\"");
        select(&mut registry, &s).unwrap();
        let s = settings("[lp]\nbackend = \"reads-simplex\"\n[simplex]\ndriver = \"primal\"");
        select(&mut registry, &s).unwrap();
    }

    #[test]
    fn stats_and_dive_are_refused_on_a_plugin_backend() {
        let (mut registry, _) = registry();
        let mut s = settings("[lp]\nbackend = \"test.fast\"");
        s.stats = true;
        assert!(select(&mut registry, &s).err().unwrap().contains("--stats"));
        s.stats = false;
        s.dive = Some("nodes.txt".into());
        assert!(select(&mut registry, &s).err().unwrap().contains("--dive"));
    }

    /// `einheit config` prints the selection and plugin settings as a file that loads back to them.
    #[test]
    fn printed_plugin_settings_load_to_the_same_selection() {
        let (registry, _) = registry();
        let s = settings(
            "[lp]\nbackend = \"test.fast\"\n[observers]\nenabled = [\"test.log\"]\n\
             [plugins.test]\ndepth = 5",
        );
        let printed = config::render_plugins(&s, &registry);
        assert!(printed.contains("# mode = \"quick\""), "{printed}");
        let back = settings(&printed);
        assert_eq!(back.backend, s.backend);
        assert_eq!(back.observers, s.observers);
        assert_eq!(
            back.plugin_values,
            [("test".to_string(), "depth".to_string(), "5".to_string())]
        );
    }

    /// A registry whose plugin puts Dantzig's rule in the dual pricer seat.
    #[cfg(feature = "unstable-seats")]
    fn seat_registry() -> Registry {
        struct Seats;
        impl Plugin for Seats {
            fn name(&self) -> &'static str {
                "seats"
            }
            fn version(&self) -> &'static str {
                "0.1.0"
            }
            fn register(&self, r: &mut Registrar<'_>) {
                r.seat(
                    "dantzig",
                    einheit_lp::simplex::SeatFns::dual_pricer::<einheit_lp::DualDantzig>(),
                );
                r.seat(
                    "gm",
                    einheit_lp::simplex::SeatFns::scaler::<einheit_lp::GeometricMean>(),
                );
            }
        }
        Registry::builtin().with(Seats).unwrap()
    }

    #[cfg(feature = "unstable-seats")]
    #[test]
    fn a_seat_is_selected_and_its_conflicts_refused() {
        let mut registry = seat_registry();
        let selection = select(&mut registry, &settings("[lp]\nseat = \"dantzig\"")).unwrap();
        let (name, fns) = selection.seat.unwrap();
        assert_eq!(name, "seats.dantzig");
        assert_eq!(fns.kind, einheit_lp::simplex::SeatKind::DualPricer);

        for (file, want) in [
            (
                "[lp]\nseat = \"dantzig\"\n[dual_simplex]\npricing = \"devex\"",
                "`dual_simplex.pricing` chooses the dual pricer",
            ),
            (
                "[lp]\nseat = \"dantzig\"\nbackend = \"test.fast\"",
                "no backend is named",
            ),
            ("[lp]\nseat = \"nope\"", "no seat is named `nope`"),
        ] {
            let err = select(&mut registry, &settings(file)).err().unwrap();
            assert!(err.contains(want), "{file}: {err}");
        }
        // A setting outside the seat's reach is fine beside it; so is presolve.mode.
        select(
            &mut registry,
            &settings("[lp]\nseat = \"dantzig\"\n[presolve]\nmode = \"off\""),
        )
        .unwrap();
        let mut s = settings("[lp]\nseat = \"dantzig\"");
        s.dive = Some("nodes.txt".into());
        assert!(select(&mut registry, &s).err().unwrap().contains("--dive"));
    }

    /// The command line end to end with a seat: the solve runs with the seat's type.
    #[cfg(feature = "unstable-seats")]
    #[test]
    fn main_with_runs_a_seat() {
        let model = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../einheit-lp/tests/fixtures/afiro.mps"
        );
        for seat in ["seats.dantzig", "seats.gm"] {
            let args: Vec<String> = ["lp", model, "--set", &format!("lp.seat={seat}")]
                .iter()
                .map(|a| (*a).to_string())
                .collect();
            let code = crate::cli::main_with(seat_registry(), &args);
            assert_eq!(
                format!("{code:?}"),
                format!("{:?}", std::process::ExitCode::SUCCESS),
                "{seat}"
            );
        }
    }

    #[test]
    fn reads_key_matches_a_table_and_its_subtables() {
        assert!(reads_key(&["simplex"], "simplex.driver"));
        assert!(!reads_key(&["simplex"], "simplex_x.driver"));
    }

    /// The command line end to end: a plugin backend solves a model; refusals exit non-zero before
    /// the model is read.
    #[test]
    fn main_with_runs_a_plugin_backend() {
        let (reg, seen) = registry();
        let model = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../einheit-lp/tests/fixtures/afiro.mps"
        );
        let args: Vec<String> = [
            "lp",
            model,
            "--set",
            "lp.backend=test.fast",
            "--set",
            "plugins.test.depth=7",
        ]
        .iter()
        .map(|a| (*a).to_string())
        .collect();
        let code = crate::cli::main_with(reg, &args);
        assert_eq!(
            format!("{code:?}"),
            format!("{:?}", std::process::ExitCode::SUCCESS)
        );
        let config = seen.lock().unwrap().clone().unwrap();
        assert_eq!(config.get("depth"), Some(&Value::Int(7)));

        let (reg, _) = registry();
        let args: Vec<String> = ["lp", "/does/not/exist.mps", "--set", "lp.backend=nope"]
            .iter()
            .map(|a| (*a).to_string())
            .collect();
        let code = crate::cli::main_with(reg, &args);
        assert_eq!(
            format!("{code:?}"),
            format!("{:?}", std::process::ExitCode::FAILURE)
        );
    }

    #[test]
    fn a_table_covers_its_keys_and_subtables_only() {
        assert!(reads_key(&["*"], "dual_simplex.pricing"));
        assert!(reads_key(&["presolve"], "presolve.mode"));
        assert!(reads_key(
            &["dual_simplex"],
            "dual_simplex.ratio_test.bound_flip"
        ));
        assert!(!reads_key(&["dual"], "dual_simplex.pricing"));
        assert!(!reads_key(&[], "presolve.mode"));
    }
}
