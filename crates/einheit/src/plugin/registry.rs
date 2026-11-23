//! The registry: every plugin's items by kind and qualified name.

use super::abi::{self, RawItem, RawPlugin};
use super::builtin::BUILTIN;
use super::config::{PluginConfig, SettingSpec};
use super::name::{Kind, RegistryError, intern};
use crate::lp::{Callbacks, Model, Options, Solution, SolveInfo};
use einheit_plugin_sdk::Entry;
use einheit_plugin_sdk::abi::{
    EH_KIND_CONTROLLER, EH_KIND_DUAL_PRICER, EH_KIND_LP_BACKEND, EH_KIND_OBSERVER,
    EH_KIND_PRIMAL_PRICER, EH_KIND_RATIO_TEST,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::plugin::discover::{self, Installed, Project};

/// The environment variable listing plugin libraries, or directories of them, separated as the
/// platform separates `PATH`.
pub const PLUGIN_PATH_VAR: &str = "EINHEIT_PLUGIN_PATH";

/// The paths [`PLUGIN_PATH_VAR`] lists, empty entries left out.
#[must_use]
pub fn plugin_path_var() -> Vec<PathBuf> {
    std::env::var_os(PLUGIN_PATH_VAR)
        .map(|v| {
            std::env::split_paths(&v)
                .filter(|p| !p.as_os_str().is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// The plugin libraries under `path`: the file itself, or every file in the directory whose name
/// ends in the platform's library suffix (`.so`, `.dylib`, `.dll`), in name order. A directory
/// that cannot be read holds none.
#[must_use]
pub fn libraries(path: &Path) -> Vec<PathBuf> {
    if !path.is_dir() {
        return vec![path.to_path_buf()];
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(path)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(std::env::consts::DLL_SUFFIX))
        })
        .collect();
    found.sort();
    found
}

/// A plugin's name and version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginInfo {
    /// The plugin's name.
    pub name: String,
    /// The plugin's version.
    pub version: String,
}

impl fmt::Display for PluginInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.name, self.version)
    }
}

/// A solve run through the registry: the solution, and which backend and plugin produced it.
#[derive(Debug, Clone)]
pub struct Solved {
    /// The backend's solution.
    pub solution: Solution,
    /// The backend's qualified name, e.g. `acme.fast`, or `simplex` for the built-in simplex.
    pub backend: String,
    /// The backend's plugin as `name@version`.
    pub plugin: String,
}

/// One registered item: its plugin and the item.
#[derive(Clone)]
struct Registered<T> {
    plugin: String,
    value: T,
}

/// An item's qualified name: `<plugin>.<item>`, or the bare item name for einheit's own parts.
fn qualified(plugin: &str, item: &str) -> String {
    if plugin == BUILTIN {
        item.to_owned()
    } else {
        format!("{plugin}.{item}")
    }
}

/// Every item of one kind, by qualified name.
struct Items<T> {
    kind: Kind,
    by_name: BTreeMap<String, Registered<T>>,
}

impl<T> Items<T> {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            by_name: BTreeMap::new(),
        }
    }

    /// Resolve `name`: a qualified name or one of einheit's own (unqualified) names exactly, or
    /// a bare item name when exactly one plugin has it. Returns the qualified name and the entry.
    fn resolve(&self, name: &str) -> Result<(&str, &Registered<T>), RegistryError> {
        if let Some((qualified, entry)) = self.by_name.get_key_value(name) {
            return Ok((qualified, entry));
        }
        if !name.contains('.') {
            let suffix = format!(".{name}");
            let matches: Vec<(&String, &Registered<T>)> = self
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
/// with [`load`](Self::load) (a plugin library) or [`add`](Self::add) (a plugin compiled into
/// this program). Nothing added runs until a caller selects it by name.
///
/// einheit's own parts and every plugin enter the same way: through the plugin C ABI's function
/// tables, so a loaded plugin can do everything a built-in part can.
pub struct Registry {
    plugins: Vec<PluginInfo>,
    configs: BTreeMap<String, PluginConfig>,
    /// The settings each item declares, by qualified item name, in declaration order.
    specs: BTreeMap<String, Vec<SettingSpec>>,
    backends: Items<Arc<RawItem>>,
    observers: Items<Arc<RawItem>>,
    controllers: Items<Arc<RawItem>>,
    pricers: Items<Arc<RawItem>>,
    primal_pricers: Items<Arc<RawItem>>,
    ratio_tests: Items<Arc<RawItem>>,
    /// Items of kinds this crate does not call, by kind: another crate of the program calls them
    /// through [`foreign`](Registry::foreign), and a listing shows them.
    foreign: BTreeMap<&'static str, Items<Arc<RawItem>>>,
    /// The plugins of linked plugin crates, as `(name, version)`: adding one of them again is a
    /// no-op rather than a duplicate.
    linked: Vec<(String, String)>,
    /// Installed plugins offered by [`offer`](Registry::offer) and not loaded yet.
    offered: Vec<Installed>,
    /// The library each loaded plugin came from, by plugin name.
    sources: BTreeMap<String, PathBuf>,
    /// What loading offered plugins left out, for the caller to show.
    warnings: Vec<String>,
}

/// An item of a kind this crate does not call, for the crate that defines the kind
/// ([`Registry::foreign`]): its function table, its data and the settings it is created with.
/// The defining crate reads the table as its kind's definition lays it out.
#[derive(Clone)]
pub struct ForeignItem {
    pub(crate) name: String,
    plugin: PluginInfo,
    pub(crate) item: Arc<RawItem>,
    pub(crate) config: PluginConfig,
}

impl ForeignItem {
    /// The item's qualified name: `<plugin>.<item>`, or the bare item name for einheit's own.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The item's plugin.
    #[must_use]
    pub fn plugin(&self) -> &PluginInfo {
        &self.plugin
    }

    /// Whether the item is one of einheit's own parts.
    #[must_use]
    pub fn builtin(&self) -> bool {
        self.plugin.name == BUILTIN
    }

    /// The item's kind.
    #[must_use]
    pub fn kind(&self) -> &str {
        &self.item.kind
    }

    /// The item's function table, as its plugin gave it: valid for the rest of the process.
    #[must_use]
    pub fn table(&self) -> *const c_void {
        self.item.table()
    }

    /// The item's settings: the declared defaults with the run's values applied.
    #[must_use]
    pub fn config(&self) -> &PluginConfig {
        &self.config
    }
}

impl fmt::Debug for ForeignItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForeignItem")
            .field("name", &self.name)
            .field("plugin", &self.plugin.to_string())
            .field("kind", &self.item.kind)
            .finish_non_exhaustive()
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
            pricers: Items::new(Kind::DualPricer),
            primal_pricers: Items::new(Kind::PrimalPricer),
            ratio_tests: Items::new(Kind::RatioTest),
            foreign: BTreeMap::new(),
            linked: Vec::new(),
            offered: Vec::new(),
            sources: BTreeMap::new(),
            warnings: Vec::new(),
        }
    }

    /// A registry holding einheit's own parts, as the plugin `einheit`: the backend
    /// `simplex`, and with the `tracing` feature the observer `tracing`.
    #[must_use]
    ///
    /// It also holds the plugin of every plugin crate linked into this program
    /// ([`einheit_plugin_sdk::linked`]): a dependency that exports its plugin with
    /// `export_plugin!` and that the program's code names (`use my_plugin as _;` is enough). One
    /// that the registry refuses is left out and named in [`warnings`](Self::warnings).
    pub fn builtin() -> Self {
        let mut registry = Self::empty()
            .with(super::builtin::entry())
            .expect("einheit's own parts register cleanly");
        for entry in einheit_plugin_sdk::linked() {
            match abi::read_entry(entry, "a linked plugin crate").and_then(|raw| {
                let key = (raw.name.clone(), raw.version.clone());
                registry.insert(raw).map(|_| key)
            }) {
                Ok(key) => registry.linked.push(key),
                Err(e) => registry
                    .warnings
                    .push(format!("a linked plugin crate is left out: {e}")),
            }
        }
        registry
    }

    /// This registry plus the plugin `entry` describes. Refused, with the registry unchanged, as
    /// [`add`](Self::add) refuses.
    pub fn with(mut self, entry: Entry) -> Result<Self, RegistryError> {
        self.add(entry)?;
        Ok(self)
    }

    /// Add the plugin `entry` describes: a plugin compiled into this program
    /// ([`einheit_plugin_sdk::plugin_entry!`]). Refused, with nothing added, when the plugin
    /// breaks the plugin ABI, its name is taken, or it has an invalid or duplicate item.
    ///
    /// Adding a plugin the registry already holds because its crate is linked into this program
    /// ([`builtin`](Self::builtin)) returns it and changes nothing.
    pub fn add(&mut self, entry: Entry) -> Result<PluginInfo, RegistryError> {
        let raw = abi::read_entry(entry, "a plugin compiled into this program")?;
        if self
            .linked
            .iter()
            .any(|(name, version)| *name == raw.name && *version == raw.version)
        {
            return Ok(PluginInfo {
                name: raw.name,
                version: raw.version,
            });
        }
        self.insert(raw)
    }

    /// Add `plugin`, built by this program at run time: its items may capture data, as an item
    /// of a [`plugin_entry!`](einheit_plugin_sdk::plugin_entry) cannot. Refused, with nothing
    /// added, as [`add`](Self::add) refuses.
    pub fn add_plugin(
        &mut self,
        plugin: einheit_plugin_sdk::Plugin,
    ) -> Result<PluginInfo, RegistryError> {
        let raw = abi::read_built(plugin)?;
        self.insert(raw)
    }

    /// Load the plugin library at `path` and add its plugin. The library stays loaded for the
    /// rest of the process. Refused, with nothing added, as [`add`](Self::add) refuses, or when
    /// the library cannot be loaded or has no `einheit_plugin_entry`.
    ///
    /// Loading a library runs its code: load only plugins you trust.
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<PluginInfo, RegistryError> {
        let path = path.as_ref();
        let raw = abi::load(path)?;
        let info = self.insert(raw)?;
        self.sources.insert(info.name.clone(), path.to_path_buf());
        // A plugin loaded by path is no longer one to load from the folder.
        self.offered
            .retain(|p| p.name.as_deref() != Some(info.name.as_str()));
        Ok(info)
    }

    /// einheit's own parts, the plugins installed in the user plugin folder
    /// ([`discover::plugin_dir`]) and the libraries `EINHEIT_PLUGIN_PATH` lists, every one of them
    /// loaded. A library the folder holds that cannot be loaded is left out and named in
    /// [`warnings`](Self::warnings); one the variable names refuses the registry. A program that
    /// wants only what it links and names starts from [`builtin`](Self::builtin) instead.
    ///
    /// Loading a library runs its code: install only plugins you trust.
    ///
    /// # Errors
    /// When a library `EINHEIT_PLUGIN_PATH` names cannot be loaded.
    pub fn discover() -> Result<Self, RegistryError> {
        let mut registry = Self::builtin();
        for path in plugin_path_var() {
            for library in libraries(&path) {
                registry.load(&library)?;
            }
        }
        if let Some(dir) = discover::plugin_dir() {
            registry.offer_folder(&dir);
        }
        registry.load_offered();
        Ok(registry)
    }

    /// Offer every plugin installed in the folder `dir` ([`discover::installed`]); what the folder
    /// holds but cannot offer goes to [`warnings`](Self::warnings).
    pub fn offer_folder(&mut self, dir: &Path) {
        let (found, warnings) = discover::installed(dir);
        self.warnings.extend(warnings);
        for plugin in found {
            self.offer(plugin);
        }
    }

    /// Offer an installed plugin without loading it: [`load_for`](Self::load_for) loads it when a
    /// name selects it, [`load_offered`](Self::load_offered) when a listing needs every plugin. A
    /// plugin already loaded, or already offered, under the same name keeps its place: a library
    /// named by path wins over the folder.
    pub fn offer(&mut self, plugin: Installed) {
        if let Some(name) = &plugin.name
            && (self.plugins.iter().any(|p| &p.name == name)
                || self.offered.iter().any(|p| p.name.as_ref() == Some(name)))
        {
            return;
        }
        self.offered.push(plugin);
    }

    /// The installed plugins offered and not loaded yet.
    pub fn offered(&self) -> impl Iterator<Item = &Installed> {
        self.offered.iter()
    }

    /// Leave the offered plugins named in `plugins` out: they are never loaded from the folder.
    pub fn withdraw(&mut self, plugins: &[String]) {
        self.offered
            .retain(|p| p.name.as_ref().is_none_or(|n| !plugins.contains(n)));
    }

    /// Load the offered plugins that the item names `names` could select: for `<plugin>.<item>`,
    /// the plugin of that name; for a bare name that is not one of einheit's own, every offered
    /// plugin, since any may have it. Libraries copied into the folder without a directory of
    /// their own are loaded whenever a name needs a plugin, since their names are not known.
    ///
    /// # Errors
    /// When the plugin a qualified name selects cannot be loaded. Other offered plugins that fail
    /// are left out and named in [`warnings`](Self::warnings).
    pub fn load_for<'n>(
        &mut self,
        names: impl IntoIterator<Item = &'n str>,
    ) -> Result<(), RegistryError> {
        let mut wanted: Vec<&str> = Vec::new();
        let mut all = false;
        for name in names {
            match name.split_once('.') {
                Some((plugin, _)) => {
                    if !self.plugins.iter().any(|p| p.name == plugin) {
                        wanted.push(plugin);
                    }
                }
                None => all |= !self.specs.contains_key(name),
            }
        }
        if all {
            self.load_offered();
            return Ok(());
        }
        for plugin in wanted {
            if let Some(i) = self
                .offered
                .iter()
                .position(|p| p.name.as_deref() == Some(plugin))
            {
                let offered = self.offered.remove(i);
                self.load_installed(&offered)?;
            } else if self.offered.iter().any(|p| p.name.is_none()) {
                let loose: Vec<Installed> = self
                    .offered
                    .iter()
                    .filter(|p| p.name.is_none())
                    .cloned()
                    .collect();
                self.offered.retain(|p| p.name.is_some());
                for p in loose {
                    if let Err(e) = self.load_installed(&p) {
                        self.warnings.push(e.to_string());
                    }
                }
            }
        }
        Ok(())
    }

    /// Load every offered plugin. One that cannot be loaded is left out and named in
    /// [`warnings`](Self::warnings).
    pub fn load_offered(&mut self) {
        for plugin in std::mem::take(&mut self.offered) {
            if let Err(e) = self.load_installed(&plugin) {
                self.warnings.push(e.to_string());
            }
        }
    }

    /// Load an installed plugin's library, warning when it changed since it was installed, and
    /// refusing it when it is not the plugin its directory names.
    fn load_installed(&mut self, plugin: &Installed) -> Result<(), RegistryError> {
        if let Some(want) = plugin.manifest.as_ref().and_then(|m| m.sha256.as_deref())
            && discover::sha256(&plugin.library).is_ok_and(|have| have != want)
        {
            self.warnings.push(format!(
                "the plugin library `{}` changed after it was installed",
                plugin.library.display()
            ));
        }
        let raw = abi::load(&plugin.library)?;
        if let Some(name) = &plugin.name
            && &raw.name != name
        {
            return Err(RegistryError::InvalidPlugin {
                plugin: name.clone(),
                reason: format!(
                    "the library `{}` is the plugin `{}`, and its directory names `{name}`",
                    plugin.library.display(),
                    raw.name
                ),
            });
        }
        let info = self.insert(raw)?;
        self.sources.insert(info.name, plugin.library.clone());
        Ok(())
    }

    /// Check the plugins `project` requires: each must be loaded or offered, at a version its
    /// requirement accepts. An offered plugin without a manifest is loaded to read its version.
    ///
    /// # Errors
    /// Naming the first plugin missing or at another version, and the command that installs it.
    pub fn check_required(&mut self, project: &Project) -> Result<(), String> {
        let file = project.path.display();
        for req in &project.require {
            let mut version = self
                .plugins
                .iter()
                .find(|p| p.name == req.plugin)
                .map(|p| p.version.clone());
            if version.is_none()
                && let Some(i) = self
                    .offered
                    .iter()
                    .position(|p| p.name.as_ref() == Some(&req.plugin))
            {
                version = match self.offered[i].version() {
                    Some(v) => Some(v.to_owned()),
                    None => {
                        let offered = self.offered.remove(i);
                        self.load_installed(&offered).map_err(|e| e.to_string())?;
                        self.plugins
                            .iter()
                            .find(|p| p.name == req.plugin)
                            .map(|p| p.version.clone())
                    }
                };
            }
            let wants = req
                .version
                .as_ref()
                .map(|v| format!(" {v}"))
                .unwrap_or_default();
            match version {
                None => {
                    return Err(format!(
                        "`{file}` requires the plugin `{}`{wants}, which is not installed; run \
                         `cargo einheit sync` to install it",
                        req.plugin
                    ));
                }
                Some(v) if !req.accepts(&v) => {
                    return Err(format!(
                        "`{file}` requires the plugin `{}`{wants}, and the installed one is {v}; \
                         run `cargo einheit sync` to install the version it requires",
                        req.plugin
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// What offering and loading installed plugins left out, oldest first; taking them empties
    /// the list.
    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
    }

    /// What offering and loading installed plugins left out, oldest first.
    #[must_use]
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// The library the plugin `plugin` was loaded from; `None` for einheit's own parts and a
    /// plugin compiled into this program.
    #[must_use]
    pub fn source(&self, plugin: &str) -> Option<&Path> {
        self.sources.get(plugin).map(PathBuf::as_path)
    }

    /// Add the parts `entry` describes to einheit's own: a crate of this program that holds more
    /// of einheit's parts registers them here, under the plugin `einheit`, so they are named
    /// without a plugin as the built-in simplex is. Refused, with nothing added, as
    /// [`add`](Self::add) refuses, when the entry's plugin is not named `einheit`, or when one of
    /// its items is named like one already registered.
    pub fn extend_builtin(&mut self, entry: Entry) -> Result<(), RegistryError> {
        let raw = abi::read_entry(entry, "einheit's own parts")?;
        if raw.name != BUILTIN {
            return Err(RegistryError::InvalidPlugin {
                plugin: raw.name,
                reason: format!("only the plugin `{BUILTIN}` extends einheit's own parts"),
            });
        }
        if !self.plugins.iter().any(|p| p.name == BUILTIN) {
            self.insert(raw)?;
            return Ok(());
        }
        for item in &raw.items {
            if self.specs.contains_key(&item.name)
                || self.plugins.iter().any(|p| p.name == item.name)
            {
                return Err(RegistryError::DuplicateItem {
                    kind: kind_of(&item.kind),
                    name: item.name.clone(),
                });
            }
        }
        self.check_items(&raw)?;
        self.insert_items(raw.name, raw.items);
        Ok(())
    }

    fn insert(&mut self, raw: RawPlugin) -> Result<PluginInfo, RegistryError> {
        if self.plugins.iter().any(|p| p.name == raw.name) {
            return Err(RegistryError::DuplicatePlugin { plugin: raw.name });
        }
        // einheit's own parts are named without their plugin, so `lp.simplex.…` holds the
        // built-in simplex's settings; a plugin of that name would put its items' settings there.
        if self.configs.contains_key(&raw.name) {
            return Err(RegistryError::ReservedName { plugin: raw.name });
        }
        self.check_items(&raw)?;
        let plugin = raw.name.clone();
        self.insert_items(raw.name, raw.items);
        let info = PluginInfo {
            name: plugin,
            version: raw.version,
        };
        self.plugins.push(info.clone());
        Ok(info)
    }

    /// Refuse a plugin whose items repeat a name, or an item that repeats a setting's key.
    fn check_items(&self, raw: &RawPlugin) -> Result<(), RegistryError> {
        // Item names are unique within a plugin, whatever their kind: an item's qualified name is
        // where its settings are kept and how a run names them.
        let mut seen: Vec<&str> = Vec::new();
        for item in &raw.items {
            if seen.contains(&item.name.as_str()) {
                return Err(RegistryError::DuplicateItem {
                    kind: kind_of(&item.kind),
                    name: qualified(&raw.name, &item.name),
                });
            }
            seen.push(&item.name);
            let mut keys: Vec<&str> = Vec::new();
            for spec in &item.settings {
                if keys.contains(&spec.key.as_str()) {
                    return Err(RegistryError::DuplicateItem {
                        kind: Kind::Setting,
                        name: format!("{}.{}", qualified(&raw.name, &item.name), spec.key),
                    });
                }
                keys.push(&spec.key);
            }
        }
        Ok(())
    }

    /// Register `items` of the plugin `plugin`, checked by [`check_items`](Self::check_items).
    fn insert_items(&mut self, plugin: String, items: Vec<RawItem>) {
        for item in items {
            let qualified = qualified(&plugin, &item.name);
            let mut defaults = PluginConfig::new();
            for spec in &item.settings {
                defaults.set(spec.key.clone(), spec.default.clone());
            }
            self.configs.insert(qualified.clone(), defaults);
            self.specs.insert(qualified.clone(), item.settings.clone());
            let entry = Registered {
                plugin: plugin.clone(),
                value: Arc::new(item),
            };
            let items = match entry.value.kind.as_str() {
                EH_KIND_LP_BACKEND => &mut self.backends,
                EH_KIND_OBSERVER => &mut self.observers,
                EH_KIND_CONTROLLER => &mut self.controllers,
                EH_KIND_DUAL_PRICER => &mut self.pricers,
                EH_KIND_PRIMAL_PRICER => &mut self.primal_pricers,
                EH_KIND_RATIO_TEST => &mut self.ratio_tests,
                other => {
                    let kind = intern(other);
                    self.foreign
                        .entry(kind)
                        .or_insert_with(|| Items::new(Kind::Other(kind)))
                }
            };
            items.by_name.insert(qualified, entry);
        }
    }

    /// Set the settings the item `item` (a qualified name) is created with. Replaces any earlier
    /// settings, the declared defaults included.
    pub fn configure(&mut self, item: &str, config: PluginConfig) {
        self.configs.insert(item.to_owned(), config);
    }

    /// The settings the item `item` (a qualified name) declares, in declaration order; empty for
    /// an unknown item.
    #[must_use]
    pub fn settings(&self, item: &str) -> &[SettingSpec] {
        self.specs.get(item).map_or(&[], Vec::as_slice)
    }

    /// Set the item `item`'s settings from text values, as a settings file or `--set` gives them:
    /// each key must be one the item declares, and each value must parse as the setting's kind. A
    /// setting not given keeps its value. Refused, with nothing changed, on the first key or value
    /// that fails; the message names it.
    pub fn configure_text<'k>(
        &mut self,
        item: &str,
        values: impl IntoIterator<Item = (&'k str, &'k str)>,
    ) -> Result<(), String> {
        let base = self.configs.get(item).cloned().unwrap_or_default();
        let config = self.parse_onto(item, base, values)?;
        self.configs.insert(item.to_owned(), config);
        Ok(())
    }

    /// The item `item`'s settings at their declared defaults with the text `values` applied,
    /// checked as [`configure_text`](Self::configure_text) checks them, without changing the
    /// registry. Pass the result to [`solve_with`](Self::solve_with) or
    /// [`callbacks_with`](Self::callbacks_with) to use these settings for one call.
    pub fn item_config<'k>(
        &self,
        item: &str,
        values: impl IntoIterator<Item = (&'k str, &'k str)>,
    ) -> Result<PluginConfig, String> {
        let mut defaults = PluginConfig::new();
        for spec in self.settings(item) {
            defaults.set(spec.key.clone(), spec.default.clone());
        }
        self.parse_onto(item, defaults, values)
    }

    fn parse_onto<'k>(
        &self,
        item: &str,
        mut config: PluginConfig,
        values: impl IntoIterator<Item = (&'k str, &'k str)>,
    ) -> Result<PluginConfig, String> {
        if !self.specs.contains_key(item) {
            let names: Vec<&str> = self.specs.keys().map(String::as_str).collect();
            return Err(format!(
                "no plugin item is named `{item}`; loaded: {}",
                names.join(", ")
            ));
        }
        let specs = self.settings(item);
        for (key, text) in values {
            let Some(spec) = specs.iter().find(|s| s.key == key) else {
                let keys: Vec<&str> = specs.iter().map(|s| s.key.as_str()).collect();
                return Err(if keys.is_empty() {
                    format!("`{item}` has no settings, so `{key}` is not one")
                } else {
                    format!(
                        "`{item}` has no setting `{key}`; it has: {}",
                        keys.join(", ")
                    )
                });
            };
            let value = spec
                .kind
                .parse(text)
                .map_err(|why| format!("`{item}`'s setting `{key}` {why}"))?;
            config.set(key, value);
        }
        Ok(config)
    }

    /// The einheit settings tables the backend `name` reads: `["*"]` for every setting (the
    /// built-in simplex), empty for a backend that reads none of einheit's settings.
    pub fn backend_reads(&self, name: &str) -> Result<Vec<String>, RegistryError> {
        self.backends
            .resolve(name)
            .map(|(_, e)| e.value.reads.clone())
    }

    /// The plugins, in the order they were added; einheit's own first when the registry started
    /// from [`builtin`](Self::builtin).
    pub fn plugins(&self) -> impl Iterator<Item = &PluginInfo> {
        self.plugins.iter()
    }

    /// The plugins other than einheit's own.
    pub fn added_plugins(&self) -> impl Iterator<Item = &PluginInfo> {
        self.plugins.iter().filter(|p| p.name != BUILTIN)
    }

    /// Every item's qualified name of `kind`, sorted.
    #[must_use]
    pub fn names(&self, kind: Kind) -> Vec<String> {
        match kind {
            Kind::Backend => self.backends.by_name.keys().cloned().collect(),
            Kind::Observer => self.observers.by_name.keys().cloned().collect(),
            Kind::Controller => self.controllers.by_name.keys().cloned().collect(),
            Kind::DualPricer => self.pricers.by_name.keys().cloned().collect(),
            Kind::PrimalPricer => self.primal_pricers.by_name.keys().cloned().collect(),
            Kind::RatioTest => self.ratio_tests.by_name.keys().cloned().collect(),
            Kind::Setting => self
                .specs
                .iter()
                .flat_map(|(item, specs)| specs.iter().map(move |s| format!("{item}.{}", s.key)))
                .collect(),
            Kind::Other(kind) => self
                .foreign
                .get(kind)
                .map(|items| items.by_name.keys().cloned().collect())
                .unwrap_or_default(),
        }
    }

    /// The qualified names of the items whose kind this crate does not call, by kind.
    #[must_use]
    pub fn other_items(&self) -> BTreeMap<String, Vec<String>> {
        self.foreign
            .iter()
            .map(|(kind, items)| ((*kind).to_owned(), items.by_name.keys().cloned().collect()))
            .collect()
    }

    /// The item `item`'s settings: `overrides`' entry for it when there is one, else the registry's.
    fn config_in<'a>(
        &'a self,
        item: &str,
        overrides: &'a BTreeMap<String, PluginConfig>,
    ) -> &'a PluginConfig {
        static EMPTY: std::sync::OnceLock<PluginConfig> = std::sync::OnceLock::new();
        overrides
            .get(item)
            .or_else(|| self.configs.get(item))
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

    /// The qualified name `name` resolves to among the items of `kind`: a backend, an observer,
    /// a controller, a dual pricer, a primal pricer or a ratio test.
    pub fn resolve(&self, kind: Kind, name: &str) -> Result<String, RegistryError> {
        let items = match kind {
            Kind::Backend => &self.backends,
            Kind::Observer => &self.observers,
            Kind::Controller => &self.controllers,
            Kind::DualPricer => &self.pricers,
            Kind::PrimalPricer => &self.primal_pricers,
            Kind::RatioTest => &self.ratio_tests,
            Kind::Other(other) => match self.foreign.get(other) {
                Some(items) => items,
                None => {
                    return Err(RegistryError::Unknown {
                        kind,
                        name: name.to_owned(),
                        available: Vec::new(),
                    });
                }
            },
            Kind::Setting => {
                return Err(RegistryError::Unknown {
                    kind,
                    name: name.to_owned(),
                    available: Vec::new(),
                });
            }
        };
        items.resolve(name).map(|(q, _)| q.to_owned())
    }

    /// The dual pricer `name`, as the factory a solve's [`Options::dual_pricer`] takes: a fresh
    /// pricer for every solve, created with the item's settings (`configs`' entry for it when
    /// there is one, else the registry's).
    ///
    /// einheit's own pricers (`steepest`, `devex`, `dantzig`) are handed over as the dual
    /// simplex's own types, which it runs inline exactly as the `edge_weight` selector would. A
    /// plugin's pricer is created once here, so a pricer that cannot be created is refused before
    /// the solve; the dual simplex then calls each solve's pricer through its table. A later
    /// creation that fails leaves the choice to the dual simplex's largest-infeasibility rule and
    /// prints why.
    pub fn dual_pricer(
        &self,
        name: &str,
        configs: &BTreeMap<String, PluginConfig>,
    ) -> Result<crate::lp::DualPricerFactory, RegistryError> {
        let (qualified, entry) = self.pricers.resolve(name)?;
        if entry.plugin == BUILTIN {
            return Ok(match qualified {
                "steepest" => crate::lp::DualPricerFactory::new(qualified, || {
                    Box::new(crate::lp::DualSteepestEdge::default())
                }),
                "devex" => crate::lp::DualPricerFactory::new(qualified, || {
                    Box::new(crate::lp::DualDevex::default())
                }),
                _ => crate::lp::DualPricerFactory::new(qualified, || {
                    Box::new(crate::lp::DualDantzig)
                }),
            });
        }
        let config = self.config_in(qualified, configs).clone();
        let item = Arc::clone(&entry.value);
        drop(abi::dual_pricer(&item, &config, qualified)?);
        let owned = qualified.to_owned();
        Ok(crate::lp::DualPricerFactory::new(
            qualified,
            move || match abi::dual_pricer(&item, &config, &owned) {
                Ok(pricer) => Box::new(pricer) as Box<dyn crate::lp::DualPricer>,
                Err(why) => {
                    eprintln!("einheit: {why}; the dual simplex chooses by largest infeasibility");
                    Box::new(NoChoice(owned.clone()))
                }
            },
        ))
    }

    /// The primal pricer `name`, as the factory a solve's [`Options::primal_pricer`] takes: a
    /// fresh pricer for every solve, created with the item's settings (`configs`' entry for it
    /// when there is one, else the registry's).
    ///
    /// einheit's own pricers, `devex` and `dantzig` (also as `einheit.devex`), are the primal
    /// simplex's own types and no items of the registry: the plugin `einheit` already has dual
    /// pricers of those names, and a plugin's item names are unique whatever their kind. A
    /// plugin's pricer is created once here, so a pricer that cannot be created is refused before
    /// the solve. A later creation that fails leaves the choice to Devex and prints why.
    ///
    /// [`Options::primal_pricer`]: crate::lp::simplex::Options::primal_pricer
    pub fn primal_pricer(
        &self,
        name: &str,
        configs: &BTreeMap<String, PluginConfig>,
    ) -> Result<crate::lp::PrimalPricerFactory, RegistryError> {
        match name.strip_prefix("einheit.").unwrap_or(name) {
            "devex" => {
                return Ok(crate::lp::PrimalPricerFactory::new("devex", || {
                    Box::new(crate::lp::Devex::new())
                }));
            }
            "dantzig" => {
                return Ok(crate::lp::PrimalPricerFactory::new("dantzig", || {
                    Box::new(crate::lp::Dantzig)
                }));
            }
            _ => {}
        }
        let (qualified, entry) = self.primal_pricers.resolve(name)?;
        let config = self.config_in(qualified, configs).clone();
        let item = Arc::clone(&entry.value);
        drop(abi::primal_pricer(&item, &config, qualified)?);
        let owned = qualified.to_owned();
        Ok(crate::lp::PrimalPricerFactory::new(
            qualified,
            move || match abi::primal_pricer(&item, &config, &owned) {
                Ok(pricer) => Box::new(pricer) as Box<dyn crate::lp::Pricing + Send>,
                Err(why) => {
                    eprintln!("einheit: {why}; the primal simplex prices with Devex");
                    Box::new(crate::lp::Devex::new())
                }
            },
        ))
    }

    /// The ratio test `name`, as the factory a solve's [`Options::primal_ratio_rule`] takes: a
    /// fresh ratio test for every solve, created with the item's settings, as
    /// [`primal_pricer`](Self::primal_pricer) does. einheit's own, `harris` and `standard`, are
    /// the primal simplex's own types, named as the pricers are; a later creation of a plugin's
    /// that fails leaves the choice to the Harris test and prints why.
    ///
    /// [`Options::primal_ratio_rule`]: crate::lp::simplex::Options::primal_ratio_rule
    pub fn ratio_test(
        &self,
        name: &str,
        configs: &BTreeMap<String, PluginConfig>,
    ) -> Result<crate::lp::RatioTestFactory, RegistryError> {
        match name.strip_prefix("einheit.").unwrap_or(name) {
            "harris" => {
                return Ok(crate::lp::RatioTestFactory::new("harris", || {
                    Box::new(crate::lp::Harris)
                }));
            }
            "standard" => {
                return Ok(crate::lp::RatioTestFactory::new("standard", || {
                    Box::new(crate::lp::Standard)
                }));
            }
            _ => {}
        }
        let (qualified, entry) = self.ratio_tests.resolve(name)?;
        let config = self.config_in(qualified, configs).clone();
        let item = Arc::clone(&entry.value);
        drop(abi::ratio_test(&item, &config, qualified)?);
        let owned = qualified.to_owned();
        Ok(crate::lp::RatioTestFactory::new(
            qualified,
            move || match abi::ratio_test(&item, &config, &owned) {
                Ok(test) => Box::new(test) as Box<dyn crate::lp::RatioTest + Send>,
                Err(why) => {
                    eprintln!("einheit: {why}; the primal simplex takes the Harris ratio test");
                    Box::new(crate::lp::Harris)
                }
            },
        ))
    }

    /// Solve `lp` on the backend `name` under `options`. The observers in `options.callbacks` are
    /// told the solve started and ended, around the backend's own progress reports; its
    /// controllers are asked at each report.
    pub fn solve(
        &self,
        name: &str,
        lp: &Model,
        options: &Options,
    ) -> Result<Solved, RegistryError> {
        self.solve_with(name, lp, options, &BTreeMap::new())
    }

    /// [`solve`](Self::solve) with the settings of the items in `configs` (by qualified name) taken from there
    /// instead of the registry, for this call only (see [`item_config`](Self::item_config)).
    pub fn solve_with(
        &self,
        name: &str,
        lp: &Model,
        options: &Options,
        configs: &BTreeMap<String, PluginConfig>,
    ) -> Result<Solved, RegistryError> {
        let (qualified, entry) = self.backends.resolve(name)?;
        let config = self.config_in(qualified, configs);
        options.callbacks.solve_started(&SolveInfo::new(
            qualified,
            lp.num_rows(),
            lp.num_cols(),
            lp.nnz(),
        ));
        let solution = abi::solve(&entry.value, config, qualified, lp, options, 1)?;
        options.callbacks.solve_ended(&solution);
        Ok(Solved {
            solution,
            backend: qualified.to_owned(),
            plugin: self.info(&entry.plugin).to_string(),
        })
    }

    /// The observers and controllers named, created with their plugins' settings, in the order
    /// given.
    pub fn callbacks(
        &self,
        observers: &[&str],
        controllers: &[&str],
    ) -> Result<Callbacks, RegistryError> {
        self.callbacks_with(observers, controllers, &BTreeMap::new())
    }

    /// [`callbacks`](Self::callbacks) with the settings of the items in `configs` taken from
    /// there instead of the registry, for this call only.
    pub fn callbacks_with(
        &self,
        observers: &[&str],
        controllers: &[&str],
        configs: &BTreeMap<String, PluginConfig>,
    ) -> Result<Callbacks, RegistryError> {
        let mut callbacks = Callbacks::new();
        for name in observers {
            let (qualified, entry) = self.observers.resolve(name)?;
            callbacks.add_observer(abi::observer(
                &entry.value,
                self.config_in(qualified, configs),
                qualified,
            )?);
        }
        for name in controllers {
            let (qualified, entry) = self.controllers.resolve(name)?;
            callbacks.add_controller(abi::controller(
                &entry.value,
                self.config_in(qualified, configs),
                qualified,
            )?);
        }
        Ok(callbacks)
    }

    /// The item `name` of the kind `kind`, a kind this crate does not call, created with the
    /// registry's settings for it: for the crate that defines the kind, which calls its table.
    /// `name` resolves as for every kind.
    pub fn foreign(&self, kind: &'static str, name: &str) -> Result<ForeignItem, RegistryError> {
        self.foreign_with(kind, name, &BTreeMap::new())
    }

    /// [`foreign`](Self::foreign) with the settings of the items in `configs` taken from there
    /// instead of the registry.
    pub fn foreign_with(
        &self,
        kind: &'static str,
        name: &str,
        configs: &BTreeMap<String, PluginConfig>,
    ) -> Result<ForeignItem, RegistryError> {
        let Some(items) = self.foreign.get(kind) else {
            return Err(RegistryError::Unknown {
                kind: Kind::Other(kind),
                name: name.to_owned(),
                available: Vec::new(),
            });
        };
        let (qualified, entry) = items.resolve(name)?;
        Ok(ForeignItem {
            name: qualified.to_owned(),
            plugin: self.info(&entry.plugin).clone(),
            item: Arc::clone(&entry.value),
            config: self.config_in(qualified, configs).clone(),
        })
    }
}

/// A dual pricer that could not be created: it never chooses, so the dual simplex takes the
/// largest infeasibility at every pivot.
struct NoChoice(String);

impl crate::lp::DualPricer for NoChoice {
    fn name(&self) -> &str {
        &self.0
    }

    fn choose_leaving(&mut self, _view: &crate::lp::LeavingView<'_>) -> Option<usize> {
        None
    }
}

/// The registry kind of an ABI item kind.
fn kind_of(kind: &str) -> Kind {
    match kind {
        EH_KIND_LP_BACKEND => Kind::Backend,
        EH_KIND_OBSERVER => Kind::Observer,
        EH_KIND_CONTROLLER => Kind::Controller,
        EH_KIND_DUAL_PRICER => Kind::DualPricer,
        EH_KIND_PRIMAL_PRICER => Kind::PrimalPricer,
        EH_KIND_RATIO_TEST => Kind::RatioTest,
        other => Kind::Other(intern(other)),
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
            .field("dual_pricers", &self.names(Kind::DualPricer))
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod pricer_tests {
    use super::*;
    use crate::lp::simplex::{EdgeWeightMode, solve};

    fn fixture(name: &str) -> Model {
        let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        crate::model::mps::parse_mps(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    /// einheit's own Dantzig pricer through its C table — the path a loaded pricer takes — takes
    /// the inline Dantzig's pivots: the table carries everything the rule needs. Positive-edge off
    /// on both sides: it prefers among the inline pricers' candidates only.
    #[test]
    fn the_builtin_dantzig_through_its_table_takes_the_inline_pivots() {
        let registry = Registry::builtin();
        let (qualified, entry) = registry.pricers.resolve("dantzig").unwrap();
        assert_eq!(qualified, "dantzig");
        let item = Arc::clone(&entry.value);
        let config = registry.config_in("dantzig", &BTreeMap::new()).clone();
        let through_table = crate::lp::DualPricerFactory::new("einheit.dantzig-table", move || {
            Box::new(abi::dual_pricer(&item, &config, "einheit.dantzig-table").unwrap())
        });
        for name in ["afiro.mps", "adlittle.mps", "25fv47.mps"] {
            let lp = fixture(name);
            let mut inline = Options {
                edge_weight: EdgeWeightMode::DualDantzig,
                ..Options::default()
            };
            inline.dual.positive_edge.enabled = false;
            let mut table = Options {
                dual_pricer: Some(through_table.clone()),
                ..Options::default()
            };
            table.dual.positive_edge.enabled = false;
            let a = solve(&lp, &inline);
            let b = solve(&lp, &table);
            assert_eq!(a.status, b.status, "{name}");
            assert_eq!(a.iters, b.iters, "{name}: iterations");
            assert_eq!(a.objective.to_bits(), b.objective.to_bits(), "{name}");
            assert!(b.composition.contains("einheit.dantzig-table"));
        }
    }
}
