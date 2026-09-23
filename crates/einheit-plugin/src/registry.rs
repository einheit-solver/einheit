//! The registry: every plugin's items by kind and qualified name.

use super::backend::{LpBackend, SimplexBackend, SolveCtx, Solved};
use super::config::{PluginConfig, SettingSpec};
use super::name::{Kind, RegistryError, check};
use einheit_lp::simplex::SeatFns;
use einheit_lp::{Callbacks, Controller, Lp, Observer, Options, SolveInfo};
use std::any::{Any, TypeId, type_name};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

/// A crate's contribution to einheit: a name, a version, and the items it registers.
pub trait Plugin {
    /// The plugin's name, by convention its crate's name. Every item it registers is named
    /// `<name>.<item>`. Lower-case letters, digits, `-` and `_`, starting with a letter.
    fn name(&self) -> &'static str;

    /// The plugin's version, reported beside every solve it takes part in; usually
    /// `env!("CARGO_PKG_VERSION")`.
    fn version(&self) -> &'static str;

    /// Register the plugin's items.
    fn register(&self, registrar: &mut Registrar<'_>);
}

/// A plugin's name and version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginInfo {
    /// The plugin's name.
    pub name: &'static str,
    /// The plugin's version.
    pub version: &'static str,
}

impl fmt::Display for PluginInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.name, self.version)
    }
}

type BackendFactory = Arc<dyn Fn(&PluginConfig) -> Box<dyn LpBackend> + Send + Sync>;

/// A registered backend: how to build it, and which einheit settings tables it reads.
#[derive(Clone)]
struct BackendEntry {
    factory: BackendFactory,
    reads: &'static [&'static str],
}
type ObserverFactory = Arc<dyn Fn(&PluginConfig) -> Arc<dyn Observer> + Send + Sync>;
type ControllerFactory = Arc<dyn Fn(&PluginConfig) -> Arc<dyn Controller> + Send + Sync>;

/// One registered item: its plugin and how to build it.
#[derive(Clone)]
struct Entry<T> {
    plugin: &'static str,
    value: T,
}

/// Every item of one kind, by qualified name.
struct Items<T> {
    kind: Kind,
    by_name: BTreeMap<String, Entry<T>>,
}

impl<T: Clone> Items<T> {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            by_name: BTreeMap::new(),
        }
    }

    fn insert(&mut self, plugin: &'static str, item: &str, value: T) -> Result<(), RegistryError> {
        check(item)?;
        let name = format!("{plugin}.{item}");
        if self.by_name.contains_key(&name) {
            return Err(RegistryError::DuplicateItem {
                kind: self.kind,
                name,
            });
        }
        self.by_name.insert(name, Entry { plugin, value });
        Ok(())
    }

    /// Resolve `name`: a qualified name exactly, or a bare item name when exactly one plugin has
    /// it. Returns the qualified name and the entry.
    fn resolve(&self, name: &str) -> Result<(&str, &Entry<T>), RegistryError> {
        if let Some((qualified, entry)) = self.by_name.get_key_value(name) {
            return Ok((qualified, entry));
        }
        if !name.contains('.') {
            let suffix = format!(".{name}");
            let matches: Vec<(&String, &Entry<T>)> = self
                .by_name
                .iter()
                .filter(|(q, _)| q.ends_with(&suffix))
                .collect();
            match matches.as_slice() {
                [(qualified, entry)] => return Ok((qualified.as_str(), entry)),
                [] => {}
                _ => {
                    return Err(RegistryError::Ambiguous {
                        kind: self.kind,
                        name: name.to_owned(),
                        candidates: matches.iter().map(|(q, _)| (*q).clone()).collect(),
                    });
                }
            }
        }
        Err(RegistryError::Unknown {
            kind: self.kind,
            name: name.to_owned(),
            available: self.by_name.keys().cloned().collect(),
        })
    }
}

/// Every plugin's items. Start from [`Registry::builtin`] (einheit's own parts) and add plugins
/// with [`with`](Self::with). Nothing registered runs until a caller selects it by name.
pub struct Registry {
    plugins: Vec<PluginInfo>,
    configs: BTreeMap<&'static str, PluginConfig>,
    /// The settings each plugin declares, in declaration order.
    specs: BTreeMap<&'static str, Vec<SettingSpec>>,
    backends: Items<BackendEntry>,
    observers: Items<ObserverFactory>,
    controllers: Items<ControllerFactory>,
    seats: Items<SeatFns>,
    /// Items of kinds other crates define, by (kind type, qualified name). Each value is an
    /// `Arc<T>` for the kind's type `T`.
    extensions: BTreeMap<(TypeId, String), Entry<Arc<dyn Any + Send + Sync>>>,
    extension_kinds: BTreeMap<TypeId, &'static str>,
}

/// The name einheit's own parts register under.
const BUILTIN: &str = "einheit";

/// The built-in simplex's name.
const BUILTIN_SIMPLEX: &str = "einheit.simplex";

/// The built-in simplex reads every einheit setting.
const SIMPLEX_READS: &[&str] = &["*"];

/// einheit's own parts, registered like any plugin's.
struct Builtin;

impl Plugin for Builtin {
    fn name(&self) -> &'static str {
        BUILTIN
    }

    fn version(&self) -> &'static str {
        crate::VERSION
    }

    fn register(&self, r: &mut Registrar<'_>) {
        r.lp_backend_reading(SIMPLEX_READS, "simplex", |_config| {
            Box::new(SimplexBackend::new())
        });
        #[cfg(feature = "tracing")]
        r.observer("tracing", |_config| {
            Arc::new(super::tracing_observer::TracingObserver)
        });
    }
}

impl Registry {
    /// A registry with no plugins at all, not even einheit's own parts.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            plugins: Vec::new(),
            configs: BTreeMap::new(),
            specs: BTreeMap::new(),
            backends: Items::new(Kind::Backend),
            observers: Items::new(Kind::Observer),
            controllers: Items::new(Kind::Controller),
            seats: Items::new(Kind::Seat),
            extensions: BTreeMap::new(),
            extension_kinds: BTreeMap::new(),
        }
    }

    /// A registry holding einheit's own parts, as the plugin `einheit`: the backend
    /// `einheit.simplex`.
    #[must_use]
    pub fn builtin() -> Self {
        Self::empty()
            .with(Builtin)
            .expect("einheit's own parts register cleanly")
    }

    /// This registry plus `plugin`'s items. Refused, with the registry unchanged, when the
    /// plugin's name is invalid or taken, or when it registers an invalid or duplicate item.
    pub fn with(mut self, plugin: impl Plugin) -> Result<Self, RegistryError> {
        self.add(&plugin)?;
        Ok(self)
    }

    /// Add `plugin`'s items. Refused, with nothing added, when the plugin's name is invalid or
    /// taken, or when it registers an invalid or duplicate item.
    pub fn add(&mut self, plugin: &dyn Plugin) -> Result<(), RegistryError> {
        let name = plugin.name();
        check(name)?;
        if self.plugins.iter().any(|p| p.name == name) {
            return Err(RegistryError::DuplicatePlugin {
                plugin: name.to_owned(),
            });
        }
        // Register into a scratch registry first, so a refused plugin leaves nothing behind.
        let mut scratch = Registry::empty();
        let mut registrar = Registrar {
            plugin: name,
            registry: &mut scratch,
            error: None,
        };
        plugin.register(&mut registrar);
        if let Some(error) = registrar.error {
            return Err(error);
        }
        for (k, v) in scratch.backends.by_name {
            self.backends.by_name.insert(k, v);
        }
        for (k, v) in scratch.observers.by_name {
            self.observers.by_name.insert(k, v);
        }
        for (k, v) in scratch.controllers.by_name {
            self.controllers.by_name.insert(k, v);
        }
        for (k, v) in scratch.seats.by_name {
            self.seats.by_name.insert(k, v);
        }
        self.extensions.extend(scratch.extensions);
        self.extension_kinds.extend(scratch.extension_kinds);
        if let Some(specs) = scratch.specs.remove(name) {
            let mut defaults = PluginConfig::new();
            for spec in &specs {
                defaults.set(spec.key, spec.default.clone());
            }
            self.configs.insert(name, defaults);
            self.specs.insert(name, specs);
        }
        self.plugins.push(PluginInfo {
            name,
            version: plugin.version(),
        });
        Ok(())
    }

    /// Set the settings `plugin`'s item factories read. Replaces any earlier settings, the
    /// declared defaults included.
    pub fn configure(&mut self, plugin: &'static str, config: PluginConfig) {
        self.configs.insert(plugin, config);
    }

    /// The settings `plugin` declares, in declaration order; empty for an unknown plugin.
    #[must_use]
    pub fn settings(&self, plugin: &str) -> &[SettingSpec] {
        self.specs.get(plugin).map_or(&[], Vec::as_slice)
    }

    /// Set `plugin`'s settings from text values, as a settings file or `--set` gives them: each
    /// key must be one the plugin declares, and each value must parse as the setting's kind. A
    /// setting not given keeps its default. Refused, with nothing changed, on the first key or
    /// value that fails; the message names it.
    pub fn configure_text<'k>(
        &mut self,
        plugin: &str,
        values: impl IntoIterator<Item = (&'k str, &'k str)>,
    ) -> Result<(), String> {
        let Some(info) = self.plugins.iter().find(|p| p.name == plugin) else {
            let names: Vec<&str> = self.plugins.iter().map(|p| p.name).collect();
            return Err(format!(
                "no plugin is named `{plugin}`; linked: {}",
                names.join(", ")
            ));
        };
        let name = info.name;
        let specs = self.settings(name).to_vec();
        let mut config = self.configs.get(name).cloned().unwrap_or_default();
        for (key, text) in values {
            let Some(spec) = specs.iter().find(|s| s.key == key) else {
                let keys: Vec<&str> = specs.iter().map(|s| s.key).collect();
                return Err(if keys.is_empty() {
                    format!("`plugins.{name}.{key}`: the plugin `{name}` has no settings")
                } else {
                    format!(
                        "`plugins.{name}.{key}`: unknown setting; `{name}` has: {}",
                        keys.join(", ")
                    )
                });
            };
            let value = spec
                .kind
                .parse(text)
                .map_err(|why| format!("`plugins.{name}.{key}`: {why}"))?;
            config.set(key, value);
        }
        self.configs.insert(name, config);
        Ok(())
    }

    /// The einheit settings tables the backend `name` reads: `["*"]` for every setting (the
    /// built-in simplex), empty for a backend that reads none of einheit's settings.
    pub fn backend_reads(&self, name: &str) -> Result<&'static [&'static str], RegistryError> {
        self.backends.resolve(name).map(|(_, e)| e.value.reads)
    }

    /// The registered plugins, in the order they were added; einheit's own first when the
    /// registry started from [`builtin`](Self::builtin).
    pub fn plugins(&self) -> impl Iterator<Item = &PluginInfo> {
        self.plugins.iter()
    }

    /// The plugins other than einheit's own.
    pub fn added_plugins(&self) -> impl Iterator<Item = &PluginInfo> {
        self.plugins.iter().filter(|p| p.name != BUILTIN)
    }

    /// Every registered item's qualified name of `kind`, sorted.
    #[must_use]
    pub fn names(&self, kind: Kind) -> Vec<String> {
        match kind {
            Kind::Backend => self.backends.by_name.keys().cloned().collect(),
            Kind::Observer => self.observers.by_name.keys().cloned().collect(),
            Kind::Controller => self.controllers.by_name.keys().cloned().collect(),
            Kind::Seat => self.seats.by_name.keys().cloned().collect(),
            Kind::Setting => self
                .specs
                .iter()
                .flat_map(|(p, specs)| specs.iter().map(move |s| format!("{p}.{}", s.key)))
                .collect(),
            Kind::Extension(ty) => self
                .extensions
                .keys()
                .filter(|(id, _)| self.extension_kinds.get(id) == Some(&ty))
                .map(|(_, name)| name.clone())
                .collect(),
        }
    }

    fn config(&self, plugin: &str) -> &PluginConfig {
        static EMPTY: std::sync::OnceLock<PluginConfig> = std::sync::OnceLock::new();
        self.configs
            .get(plugin)
            .unwrap_or_else(|| EMPTY.get_or_init(PluginConfig::new))
    }

    fn info(&self, plugin: &str) -> &PluginInfo {
        self.plugins
            .iter()
            .find(|p| p.name == plugin)
            .expect("every entry's plugin is registered")
    }

    /// The qualified name `name` resolves to among the backends.
    pub fn resolve_backend(&self, name: &str) -> Result<String, RegistryError> {
        self.backends.resolve(name).map(|(q, _)| q.to_owned())
    }

    /// Build the backend `name` with its plugin's settings.
    pub fn backend(&self, name: &str) -> Result<Box<dyn LpBackend>, RegistryError> {
        let (_, entry) = self.backends.resolve(name)?;
        Ok((entry.value.factory)(self.config(entry.plugin)))
    }

    /// Solve `lp` on the backend `name` under `options`. The observers in `options.callbacks`
    /// are told the solve started and ended, around the backend's own progress reports.
    pub fn solve(&self, name: &str, lp: &Lp, options: &Options) -> Result<Solved, RegistryError> {
        let (qualified, entry) = self.backends.resolve(name)?;
        let config = self.config(entry.plugin);
        let mut backend = (entry.value.factory)(config);
        options.callbacks.solve_started(&SolveInfo::new(
            qualified,
            lp.num_rows(),
            lp.num_cols(),
            lp.nnz(),
        ));
        let solution = backend.solve(lp, &SolveCtx::new(options, config));
        options.callbacks.solve_ended(&solution);
        Ok(Solved {
            solution,
            backend: qualified.to_owned(),
            plugin: self.info(entry.plugin).to_string(),
        })
    }

    /// The seat `name`: its qualified name, and the functions that run it.
    pub fn seat(&self, name: &str) -> Result<(String, SeatFns), RegistryError> {
        self.seats
            .resolve(name)
            .map(|(q, e)| (q.to_owned(), e.value))
    }

    /// Solve `lp` with the built-in simplex and the seat `name` in its seat, under `options`: the
    /// library pipeline ([`einheit_lp::solve`]) with one seat replaced. Observers are told the
    /// solve started and ended, as [`solve`](Self::solve) tells them.
    pub fn solve_seat(
        &self,
        name: &str,
        lp: &Lp,
        options: &Options,
    ) -> Result<Solved, RegistryError> {
        let (qualified, entry) = self.seats.resolve(name)?;
        options.callbacks.solve_started(&SolveInfo::new(
            BUILTIN_SIMPLEX,
            lp.num_rows(),
            lp.num_cols(),
            lp.nnz(),
        ));
        let solution = (entry.value.solve)(lp, options);
        options.callbacks.solve_ended(&solution);
        Ok(Solved {
            solution,
            backend: format!("{BUILTIN_SIMPLEX} with {qualified}"),
            plugin: self.info(entry.plugin).to_string(),
        })
    }

    /// The observers and controllers named, built with their plugins' settings, in the order
    /// given.
    pub fn callbacks(
        &self,
        observers: &[&str],
        controllers: &[&str],
    ) -> Result<Callbacks, RegistryError> {
        let mut callbacks = Callbacks::new();
        for name in observers {
            let (_, entry) = self.observers.resolve(name)?;
            callbacks.add_observer((entry.value)(self.config(entry.plugin)));
        }
        for name in controllers {
            let (_, entry) = self.controllers.resolve(name)?;
            callbacks.add_controller((entry.value)(self.config(entry.plugin)));
        }
        Ok(callbacks)
    }

    /// The item `name` of the extension kind `T`, registered with
    /// [`Registrar::extension`].
    pub fn extension<T: ?Sized + Send + Sync + 'static>(
        &self,
        name: &str,
    ) -> Result<Arc<T>, RegistryError> {
        let id = TypeId::of::<T>();
        let kind = Kind::Extension(type_name::<T>());
        let of_kind: Vec<&String> = self
            .extensions
            .keys()
            .filter(|(i, _)| *i == id)
            .map(|(_, n)| n)
            .collect();
        let qualified = if of_kind.iter().any(|n| *n == name) {
            name.to_owned()
        } else {
            let suffix = format!(".{name}");
            let matches: Vec<&&String> = if name.contains('.') {
                Vec::new()
            } else {
                of_kind.iter().filter(|n| n.ends_with(&suffix)).collect()
            };
            match matches.as_slice() {
                [one] => (**one).clone(),
                [] => {
                    return Err(RegistryError::Unknown {
                        kind,
                        name: name.to_owned(),
                        available: of_kind.into_iter().cloned().collect(),
                    });
                }
                _ => {
                    return Err(RegistryError::Ambiguous {
                        kind,
                        name: name.to_owned(),
                        candidates: matches.into_iter().map(|n| (*n).clone()).collect(),
                    });
                }
            }
        };
        let entry = &self.extensions[&(id, qualified)];
        let value = entry
            .value
            .downcast_ref::<Arc<T>>()
            .expect("an extension is stored as an Arc of its kind's type");
        Ok(Arc::clone(value))
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::builtin()
    }
}

impl fmt::Debug for Registry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let plugins: Vec<String> = self.plugins.iter().map(ToString::to_string).collect();
        f.debug_struct("Registry")
            .field("plugins", &plugins)
            .field("backends", &self.names(Kind::Backend))
            .field("observers", &self.names(Kind::Observer))
            .field("controllers", &self.names(Kind::Controller))
            .finish_non_exhaustive()
    }
}

/// What a plugin registers its items through. Each method names the item without the plugin;
/// the registry qualifies it. A refused item (an invalid or duplicate name) refuses the whole
/// plugin when [`Registry::add`] returns.
pub struct Registrar<'a> {
    plugin: &'static str,
    registry: &'a mut Registry,
    error: Option<RegistryError>,
}

impl Registrar<'_> {
    /// The name of the plugin registering.
    #[must_use]
    pub fn plugin(&self) -> &'static str {
        self.plugin
    }

    fn record(&mut self, result: Result<(), RegistryError>) {
        if let Err(e) = result
            && self.error.is_none()
        {
            self.error = Some(e);
        }
    }

    /// Register an LP backend that reads none of einheit's own settings. `factory` builds a fresh
    /// backend for each use from the plugin's settings.
    pub fn lp_backend(
        &mut self,
        item: &str,
        factory: impl Fn(&PluginConfig) -> Box<dyn LpBackend> + Send + Sync + 'static,
    ) {
        self.lp_backend_reading(&[], item, factory);
    }

    /// Register an LP backend that reads the einheit settings under the tables in `reads` (e.g.
    /// `["simplex", "presolve"]`; `["*"]` for all). The command line refuses an einheit setting
    /// the selected backend does not read, so a run cannot set something that would be ignored.
    pub fn lp_backend_reading(
        &mut self,
        reads: &'static [&'static str],
        item: &str,
        factory: impl Fn(&PluginConfig) -> Box<dyn LpBackend> + Send + Sync + 'static,
    ) {
        let entry = BackendEntry {
            factory: Arc::new(factory),
            reads,
        };
        let r = self.registry.backends.insert(self.plugin, item, entry);
        self.record(r);
    }

    /// Register a strategy type in one of the nine seats, built with the [`SeatFns`] constructor
    /// for that seat. A caller selects it by name for one solve; every other seat stays the
    /// built-in simplex's. The seat traits change as the solver changes, so this is behind the
    /// `unstable-seats` feature, and a seat plugin should pin the exact einheit version.
    #[cfg(feature = "unstable-seats")]
    pub fn seat(&mut self, item: &str, seat: SeatFns) {
        let r = self.registry.seats.insert(self.plugin, item, seat);
        self.record(r);
    }

    /// Declare one of the plugin's settings. Its default is in the plugin's settings until a caller
    /// sets it.
    pub fn setting(&mut self, spec: SettingSpec) {
        let r = check(spec.key).and_then(|()| {
            let specs = self.registry.specs.entry(self.plugin).or_default();
            if specs.iter().any(|s| s.key == spec.key) {
                return Err(RegistryError::DuplicateItem {
                    kind: Kind::Setting,
                    name: format!("{}.{}", self.plugin, spec.key),
                });
            }
            specs.push(spec);
            Ok(())
        });
        self.record(r);
    }

    /// Register an observer. `factory` builds it from the plugin's settings when a caller
    /// selects it.
    pub fn observer(
        &mut self,
        item: &str,
        factory: impl Fn(&PluginConfig) -> Arc<dyn Observer> + Send + Sync + 'static,
    ) {
        let r = self
            .registry
            .observers
            .insert(self.plugin, item, Arc::new(factory));
        self.record(r);
    }

    /// Register a controller. `factory` builds it from the plugin's settings when a caller
    /// selects it.
    pub fn controller(
        &mut self,
        item: &str,
        factory: impl Fn(&PluginConfig) -> Arc<dyn Controller> + Send + Sync + 'static,
    ) {
        let r = self
            .registry
            .controllers
            .insert(self.plugin, item, Arc::new(factory));
        self.record(r);
    }

    /// Register an item of a kind another crate defines: the kind is the type `T` (usually a
    /// trait object, e.g. a factory trait), and callers look the item up with
    /// [`Registry::extension::<T>`](Registry::extension).
    pub fn extension<T: ?Sized + Send + Sync + 'static>(&mut self, item: &str, value: Arc<T>) {
        let r = check(item).and_then(|()| {
            let id = TypeId::of::<T>();
            let name = format!("{}.{item}", self.plugin);
            let key = (id, name.clone());
            if self.registry.extensions.contains_key(&key) {
                return Err(RegistryError::DuplicateItem {
                    kind: Kind::Extension(type_name::<T>()),
                    name,
                });
            }
            self.registry.extensions.insert(
                key,
                Entry {
                    plugin: self.plugin,
                    value: Arc::new(value) as Arc<dyn Any + Send + Sync>,
                },
            );
            self.registry.extension_kinds.insert(id, type_name::<T>());
            Ok(())
        });
        self.record(r);
    }
}
