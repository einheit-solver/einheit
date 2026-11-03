//! The registry — an algorithm reference resolved by its string.
//!
//! A reference names an algorithm by id, optionally with a version requirement: `id` or
//! `id@requirement`. The id of one of einheit's own is `einheit.<name>`; a plugin's is
//! `<plugin>.<item>`, and its version is its plugin's. The registry holds einheit's own algorithms
//! and those of the plugins added to it, every one an item of the plugin registry called through
//! its kind's table, and resolves a reference to the one it names when its version meets the
//! requirement. An id it does not know, a version the requirement refuses and an item that cannot
//! be created degrade the same way: the reference does not resolve, and the structure's
//! formulations stand in.
//!
//! Every algorithm that runs is logged as a [`Release`] — id, exact version, content hash — so a
//! run is reproducible from the model file, which names only the reference.

use std::path::Path;
use std::sync::Arc;

use crate::plugin::{ForeignItem, PluginInfo};
use einheit_plugin_sdk::Plugin;
use einheit_plugin_sdk::form::abi::{
    EH_KIND_FORM_ORACLE, EH_KIND_FORM_PRICER, EH_KIND_FORM_SEPARATOR,
};
use sha2::{Digest, Sha256};

use super::table::{Named, TableOracle, TablePricer, TableSeparator};
use super::{Oracle, Pricer, Separator, builtin};

/// The plugin einheit's own parts are items of: a model names them `einheit.<name>`, the plugin
/// registry by `<name>` alone.
const BUILTIN: &str = "einheit";

/// A resolved algorithm, created and ready to call.
#[derive(Clone)]
pub enum Algorithm {
    /// Solves a structure given its port bounds.
    Oracle(Arc<dyn Oracle>),
    /// Separates a point.
    Separator(Arc<dyn Separator>),
    /// Generates a formulation's columns.
    Pricer(Arc<dyn Pricer>),
}

impl Algorithm {
    /// The algorithm's id.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Algorithm::Oracle(a) => a.id(),
            Algorithm::Separator(a) => a.id(),
            Algorithm::Pricer(a) => a.id(),
        }
    }

    /// The algorithm's version.
    #[must_use]
    pub fn version(&self) -> &str {
        match self {
            Algorithm::Oracle(a) => a.version(),
            Algorithm::Separator(a) => a.version(),
            Algorithm::Pricer(a) => a.version(),
        }
    }
}

/// What ran for a reference: the algorithm's id, its exact version, a hash of its content, and
/// whether it is einheit's own.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Release {
    /// The id.
    pub id: String,
    /// The exact version: its plugin's.
    pub version: String,
    /// SHA-256 (hex) of what ran: its id, its version, and the plugin it came from (`einheit-form
    /// <version>` for einheit's own, `<plugin>@<version>` for a plugin's).
    pub content_hash: String,
    /// Whether einheit's own code ran — the only kind whose answers are trusted as proofs: an
    /// exact oracle's optimum, a separator's validity, a pricer's completeness.
    pub builtin: bool,
}

/// Algorithms by id: einheit's own and every plugin added.
pub struct Registry {
    plugins: crate::plugin::Registry,
}

impl Default for Registry {
    /// A registry holding no algorithm. The plugin name `einheit` is still taken, by a plugin with
    /// no items: whatever is added later can never pass for einheit's own.
    fn default() -> Self {
        let mut plugins = crate::plugin::Registry::empty();
        plugins
            .extend_builtin(reserved())
            .expect("an empty plugin registers cleanly");
        Registry { plugins }
    }
}

einheit_plugin_sdk::plugin_entry!(fn reserved = no_algorithms);

/// The plugin `einheit` with no algorithm.
fn no_algorithms() -> Plugin {
    Plugin::new(BUILTIN, env!("CARGO_PKG_VERSION"))
}

impl Registry {
    /// A registry holding einheit's own algorithms.
    ///
    /// # Panics
    /// When einheit's own algorithms do not register, which their tests rule out.
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut plugins = crate::plugin::Registry::empty();
        plugins
            .extend_builtin(builtin::entry())
            .expect("einheit's own algorithms register cleanly");
        Registry { plugins }
    }

    /// Add `plugin`, built by this program: its items may capture data.
    ///
    /// # Errors
    /// When the plugin breaks the plugin ABI, its name is taken, or an item is invalid.
    pub fn add_plugin(&mut self, plugin: Plugin) -> Result<PluginInfo, String> {
        self.plugins.add_plugin(plugin).map_err(|e| e.to_string())
    }

    /// Load the plugin library at `path` and add its plugin. Loading a library runs its code:
    /// load only plugins you trust.
    ///
    /// # Errors
    /// When the library cannot be loaded, or its plugin is refused as for
    /// [`add_plugin`](Self::add_plugin).
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<PluginInfo, String> {
        self.plugins.load(path).map_err(|e| e.to_string())
    }

    /// The item an id names in the plugin registry, of the kind `kind`.
    fn item(&self, kind: &'static str, id: &str) -> Option<ForeignItem> {
        if !id.contains('.') {
            return None;
        }
        let name = id.strip_prefix("einheit.").unwrap_or(id);
        let item = self.plugins.foreign(kind, name).ok()?;
        (item.builtin() == id.starts_with("einheit.")).then_some(item)
    }

    fn named(id: &str, item: &ForeignItem) -> Named {
        Named {
            id: id.to_owned(),
            version: item.plugin().version.clone(),
        }
    }

    /// The algorithm `spec` (`id` or `id@requirement`) names, created, if its version meets the
    /// requirement.
    #[must_use]
    pub fn resolve(&self, spec: &str) -> Option<Algorithm> {
        let (id, requirement) = split_spec(spec);
        let meets =
            |item: &ForeignItem| satisfies(&item.plugin().version, requirement).unwrap_or(false);
        if let Some(item) = self.item(EH_KIND_FORM_ORACLE, id) {
            return meets(&item)
                .then(|| TableOracle::new(Self::named(id, &item), item).ok())
                .flatten()
                .map(|a| Algorithm::Oracle(Arc::new(a)));
        }
        if let Some(item) = self.item(EH_KIND_FORM_SEPARATOR, id) {
            return meets(&item)
                .then(|| TableSeparator::new(Self::named(id, &item), item).ok())
                .flatten()
                .map(|a| Algorithm::Separator(Arc::new(a)));
        }
        let item = self.item(EH_KIND_FORM_PRICER, id)?;
        meets(&item)
            .then(|| TablePricer::new(Self::named(id, &item), item).ok())
            .flatten()
            .map(|a| Algorithm::Pricer(Arc::new(a)))
    }

    /// The oracle `spec` names.
    #[must_use]
    pub fn oracle(&self, spec: &str) -> Option<Arc<dyn Oracle>> {
        match self.resolve(spec)? {
            Algorithm::Oracle(a) => Some(a),
            _ => None,
        }
    }

    /// The separator `spec` names.
    #[must_use]
    pub fn separator(&self, spec: &str) -> Option<Arc<dyn Separator>> {
        match self.resolve(spec)? {
            Algorithm::Separator(a) => Some(a),
            _ => None,
        }
    }

    /// The pricer `spec` names.
    #[must_use]
    pub fn pricer(&self, spec: &str) -> Option<Arc<dyn Pricer>> {
        match self.resolve(spec)? {
            Algorithm::Pricer(a) => Some(a),
            _ => None,
        }
    }

    /// The item `id` names, of any of the three kinds.
    fn any_item(&self, id: &str) -> Option<ForeignItem> {
        [
            EH_KIND_FORM_ORACLE,
            EH_KIND_FORM_SEPARATOR,
            EH_KIND_FORM_PRICER,
        ]
        .into_iter()
        .find_map(|kind| self.item(kind, id))
    }

    /// Whether the algorithm with id `id` is einheit's own.
    #[must_use]
    pub fn is_builtin(&self, id: &str) -> bool {
        self.any_item(id).is_some_and(|item| item.builtin())
    }

    /// The release of the algorithm `id`.
    #[must_use]
    pub fn release(&self, id: &str) -> Option<Release> {
        let item = self.any_item(id)?;
        let plugin = item.plugin();
        let builtin = item.builtin();
        let provenance = if builtin {
            format!("einheit-form {}", env!("CARGO_PKG_VERSION"))
        } else {
            format!("{}@{}", plugin.name, plugin.version)
        };
        let digest = Sha256::digest(format!("{id}\n{}\n{provenance}", plugin.version).as_bytes());
        Some(Release {
            id: id.to_owned(),
            version: plugin.version.clone(),
            content_hash: crate::form::modeling::ir::hex(&digest),
            builtin,
        })
    }

    /// Every algorithm's id, sorted.
    #[must_use]
    pub fn ids(&self) -> Vec<String> {
        let items = self.plugins.other_items();
        let mut ids: Vec<String> = [
            EH_KIND_FORM_ORACLE,
            EH_KIND_FORM_SEPARATOR,
            EH_KIND_FORM_PRICER,
        ]
        .into_iter()
        .flat_map(|kind| items.get(kind).cloned().unwrap_or_default())
        .map(|name| {
            if name.contains('.') {
                name
            } else {
                format!("{BUILTIN}.{name}")
            }
        })
        .collect();
        ids.sort_unstable();
        ids
    }

    /// The plugins added, einheit's own first.
    pub fn plugins(&self) -> impl Iterator<Item = &PluginInfo> {
        self.plugins.plugins()
    }
}

/// `(id, requirement)` from a reference spec.
#[must_use]
pub fn split_spec(spec: &str) -> (&str, Option<&str>) {
    match spec.split_once('@') {
        Some((id, requirement)) => (id, Some(requirement)),
        None => (spec, None),
    }
}

/// A version for requirement matching: the numeric core and the pre-release identifiers of a
/// version like `1.2.3-rc.1`, empty for a release. Ordered by semver precedence, so a pre-release
/// sorts below its release (`0.6.0-rc.2 < 0.6.0`) and numeric identifiers compare as numbers.
#[derive(Debug, PartialEq, Eq)]
struct Version {
    core: (u64, u64, u64),
    pre: Vec<Ident>,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Ident {
    // Declared first: semver orders a numeric identifier below an alphanumeric one.
    Number(u64),
    Text(String),
}

impl Version {
    fn release(core: (u64, u64, u64)) -> Self {
        Self {
            core,
            pre: Vec::new(),
        }
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.core
            .cmp(&other.core)
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                (false, false) => self.pre.cmp(&other.pre),
            })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn parse_version(text: &str) -> Result<Version, String> {
    let bad = || format!("{text:?} is not a version like 1.2.3 or 1.2.3-rc.1");
    let (core, pre) = match text.split_once('-') {
        Some((core, pre)) => (core, Some(pre)),
        None => (text, None),
    };
    let parts: Vec<&str> = core.split('.').collect();
    if parts.is_empty()
        || parts.len() > 3
        || parts
            .iter()
            .any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err(bad());
    }
    let number = |k: usize| -> Result<u64, String> {
        parts
            .get(k)
            .map_or(Ok(0), |p| p.parse::<u64>().map_err(|_| bad()))
    };
    let core = (number(0)?, number(1)?, number(2)?);
    let Some(pre) = pre else {
        return Ok(Version::release(core));
    };
    // A pre-release names a full `X.Y.Z`; `1.2-rc.1` has no release it is a candidate for.
    if parts.len() != 3 {
        return Err(bad());
    }
    let pre = pre
        .split('.')
        .map(|id| {
            if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                Err(bad())
            } else if id.bytes().all(|b| b.is_ascii_digit()) {
                id.parse::<u64>().map(Ident::Number).map_err(|_| bad())
            } else {
                Ok(Ident::Text(id.to_owned()))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Version { core, pre })
}

/// Refuse a version requirement that does not parse: comma-separated clauses like `>=1.2`, `<2`,
/// `==1.0.0`, `^1.2` (same major, at least 1.2) or `~1.2` (same minor), or `*`.
///
/// # Errors
/// The clause that does not parse.
pub fn check_requirement(requirement: &str) -> Result<(), String> {
    satisfies("0.0.0", Some(requirement)).map(|_| ())
}

/// Whether `version` meets `requirement` (`None` or `*`: any version).
///
/// # Errors
/// When the requirement or the version does not parse.
pub fn satisfies(version: &str, requirement: Option<&str>) -> Result<bool, String> {
    let Some(requirement) = requirement
        .map(str::trim)
        .filter(|r| !r.is_empty() && *r != "*")
    else {
        return Ok(true);
    };
    let have = parse_version(version)?;
    for clause in requirement.split(',') {
        let clause = clause.trim();
        let (op, text) = ["==", ">=", "<=", "!=", ">", "<", "^", "~"]
            .iter()
            .find_map(|op| clause.strip_prefix(op).map(|rest| (*op, rest.trim())))
            .unwrap_or(("==", clause));
        let want = parse_version(text)
            .map_err(|_| format!("{clause:?} is not a version clause like >=1.2 or ^1.0"))?;
        let ok = match op {
            "^" => {
                let (major, minor, _) = want.core;
                let upper = if major > 0 {
                    (major + 1, 0, 0)
                } else {
                    (0, minor + 1, 0)
                };
                want <= have && have < Version::release(upper)
            }
            "~" => {
                let (major, minor, _) = want.core;
                want <= have && have < Version::release((major, minor + 1, 0))
            }
            ">=" => have >= want,
            "<=" => have <= want,
            ">" => have > want,
            "<" => have < want,
            "!=" => have != want,
            _ => have == want,
        };
        if !ok {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requirements_read_as_the_frontend_wrote_them() {
        assert_eq!(satisfies("1.2.3", None), Ok(true));
        assert_eq!(satisfies("1.2.3", Some("*")), Ok(true));
        assert_eq!(satisfies("1.2.3", Some(">=1.2")), Ok(true));
        assert_eq!(satisfies("1.2.3", Some(">=1.2, <1.2.3")), Ok(false));
        assert_eq!(satisfies("1.9.0", Some("^1.2")), Ok(true));
        assert_eq!(satisfies("2.0.0", Some("^1.2")), Ok(false));
        assert_eq!(satisfies("0.3.1", Some("^0.3")), Ok(true));
        assert_eq!(satisfies("0.4.0", Some("^0.3")), Ok(false));
        assert_eq!(satisfies("1.2.9", Some("~1.2")), Ok(true));
        assert_eq!(satisfies("1.3.0", Some("~1.2")), Ok(false));
        assert_eq!(satisfies("1.0.0", Some("1.0")), Ok(true));
        assert!(check_requirement(">=x").is_err());
    }

    #[test]
    fn a_pre_release_version_meets_requirements_by_semver_precedence() {
        // A candidate build carries a pre-release version, and a reference pinned to it exactly
        // must resolve: before the parse read the suffix, every pinned reference failed on one.
        assert_eq!(satisfies("0.6.0-rc.2", Some("==0.6.0-rc.2")), Ok(true));
        assert_eq!(satisfies("0.6.0-rc.2", Some("==0.6.0-rc.1")), Ok(false));
        assert_eq!(satisfies("0.6.0-rc.2", Some(">=0.5")), Ok(true));
        assert_eq!(satisfies("0.6.0-rc.2", Some("<0.6.0")), Ok(true));
        assert_eq!(satisfies("0.6.0", Some(">0.6.0-rc.2")), Ok(true));
        assert_eq!(satisfies("0.6.0-rc.10", Some(">0.6.0-rc.2")), Ok(true));
        assert_eq!(satisfies("0.6.0-rc.2", Some(">0.6.0-alpha.1")), Ok(true));
        assert!(check_requirement("==1.2-rc.1").is_err());
        assert!(check_requirement("==1.2.3-").is_err());
        assert!(
            satisfies("0.6.0-rc..2", None).is_ok(),
            "no requirement reads no version"
        );
        assert!(satisfies("0.6.0-rc..2", Some("*")).is_ok());
        assert!(satisfies("0.6.0-rc..2", Some(">=0.5")).is_err());
    }

    #[test]
    fn a_reference_resolves_only_within_its_requirement() {
        let registry = Registry::with_builtins();
        assert!(registry.oracle("einheit.knapsack_dp").is_some());
        assert!(
            registry
                .oracle(&format!(
                    "einheit.knapsack_dp@=={}",
                    env!("CARGO_PKG_VERSION")
                ))
                .is_some()
        );
        assert!(registry.oracle("einheit.knapsack_dp@>=99").is_none());
        assert!(registry.separator("einheit.knapsack_dp").is_none());
        assert!(registry.oracle("acme.knapsack").is_none());
        let release = registry.release("einheit.knapsack_dp").expect("registered");
        assert!(release.builtin);
        assert_eq!(release.content_hash.len(), 64);
    }
}
