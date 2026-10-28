//! **einheit-plugin-discover** — finding plugins without a path: the user plugin folder, and a
//! project's plugin list.
//!
//! An installed plugin lives in its own directory of the user plugin folder ([`plugin_dir`]),
//! named after the plugin: its library and a [`Manifest`], `plugin.toml`, written by the tool
//! that installed it. A library copied into the folder by hand works too, in a directory of its
//! own or directly in the folder. [`installed`] lists them without loading any library;
//! `einheit-plugin`'s registry offers them and loads a library only when a run names its plugin.
//!
//! A project names the plugins it uses, with versions, in its project file ([`find_project`]):
//! `einheit.toml`, or the `[tool.einheit]` table of `pyproject.toml`.
//!
//! ```toml
//! [plugins]
//! require = { my-plugin = "1.2", tsp-cuts = { git = "https://example.org/tsp-cuts", tag = "v0.3.0" } }
//! ```

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use einheit_plugin_abi::{EH_ABI_MAJOR, EH_ABI_MINOR};

/// The environment variable naming einheit's own data directory. When it is set, the user plugin
/// folder is its `plugins` directory.
pub const HOME_VAR: &str = "EINHEIT_HOME";

/// The file in a plugin's directory that describes it.
pub const MANIFEST: &str = "plugin.toml";

/// The project file read before `pyproject.toml`.
pub const PROJECT_FILE: &str = "einheit.toml";

/// The plugin ABI version this einheit reads, as a manifest writes it: `major.minor`.
#[must_use]
pub fn abi_version() -> String {
    format!("{EH_ABI_MAJOR}.{EH_ABI_MINOR}")
}

/// The user plugin folder: `$EINHEIT_HOME/plugins` when [`HOME_VAR`] is set, otherwise
/// `einheit/plugins` in the platform's data directory — `$XDG_DATA_HOME` or `~/.local/share` on
/// Linux, `~/Library/Application Support` on macOS, `%APPDATA%` on Windows. `None` when no home
/// directory is known.
#[must_use]
pub fn plugin_dir() -> Option<PathBuf> {
    plugin_dir_from(|name| std::env::var_os(name))
}

/// [`plugin_dir`] with the environment read through `var`.
fn plugin_dir_from(var: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    let var = |name: &str| var(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(home) = var(HOME_VAR) {
        return Some(home.join("plugins"));
    }
    let data = if cfg!(windows) {
        var("APPDATA")
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|h| h.join("Library").join("Application Support"))
    } else {
        var("XDG_DATA_HOME").or_else(|| var("HOME").map(|h| h.join(".local").join("share")))
    };
    data.map(|d| d.join("einheit").join("plugins"))
}

/// What `plugin.toml` records about an installed plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// The plugin's name, which is also its directory's name.
    pub name: String,
    /// The plugin's version.
    pub version: String,
    /// The plugin ABI version the library was built for, `major.minor`.
    pub abi: String,
    /// Where it came from: `<crate>@<version>`, a git or path source, or the file it was copied
    /// from.
    pub source: String,
    /// The library's file name, in the plugin's directory.
    pub library: String,
    /// The library's SHA-256 when it was installed, in lower-case hex.
    pub sha256: Option<String>,
}

impl Manifest {
    /// Read the manifest at `path`.
    ///
    /// # Errors
    /// When the file cannot be read, is not TOML, or lacks a field.
    pub fn read(path: &Path) -> Result<Self, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("`{}`: {e}", path.display()))?;
        Self::parse(&text).map_err(|why| format!("`{}`: {why}", path.display()))
    }

    /// Parse a manifest's text.
    ///
    /// # Errors
    /// When the text is not TOML, or lacks a field.
    pub fn parse(text: &str) -> Result<Self, String> {
        let table: toml::Table = text.parse().map_err(|e: toml::de::Error| e.to_string())?;
        let field = |key: &str| -> Result<String, String> {
            table
                .get(key)
                .and_then(toml::Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("`{key}` is missing or not a string"))
        };
        Ok(Self {
            name: field("name")?,
            version: field("version")?,
            abi: field("abi")?,
            source: field("source")?,
            library: field("library")?,
            sha256: table
                .get("sha256")
                .and_then(toml::Value::as_str)
                .map(str::to_owned),
        })
    }

    /// The manifest as `plugin.toml` holds it.
    #[must_use]
    pub fn to_toml(&self) -> String {
        let mut out = String::new();
        for (key, value) in [
            ("name", Some(&self.name)),
            ("version", Some(&self.version)),
            ("abi", Some(&self.abi)),
            ("source", Some(&self.source)),
            ("library", Some(&self.library)),
            ("sha256", self.sha256.as_ref()),
        ] {
            if let Some(value) = value {
                let _ = writeln!(out, "{key} = {}", toml::Value::String(value.clone()));
            }
        }
        out
    }
}

/// A plugin found in the user plugin folder, not yet loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Installed {
    /// The plugin's name: its directory's name. `None` for a library copied directly into the
    /// folder, whose name is known only once it is loaded.
    pub name: Option<String>,
    /// The library.
    pub library: PathBuf,
    /// Its manifest, when the tool that installed it wrote one.
    pub manifest: Option<Manifest>,
}

impl Installed {
    /// The version its manifest records.
    #[must_use]
    pub fn version(&self) -> Option<&str> {
        self.manifest.as_ref().map(|m| m.version.as_str())
    }
}

/// Whether `path` names a file with the platform's library suffix (`.so`, `.dylib`, `.dll`).
fn is_library(path: &Path) -> bool {
    path.is_file()
        && path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(std::env::consts::DLL_SUFFIX))
}

/// Every plugin in the folder `dir`, by name, then the libraries copied directly into it, without
/// loading any. A directory whose manifest cannot be read, records another name or another plugin
/// ABI version, or names a missing library, is left out with a warning; so is one with no
/// manifest and not exactly one library. A folder that does not exist holds nothing.
#[must_use]
pub fn installed(dir: &Path) -> (Vec<Installed>, Vec<String>) {
    let mut found = Vec::new();
    let mut warnings = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (found, warnings);
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();
    let mut loose = Vec::new();
    for path in paths {
        if path.is_dir() {
            match installed_in(&path) {
                Ok(Some(plugin)) => found.push(plugin),
                Ok(None) => {}
                Err(why) => warnings.push(why),
            }
        } else if is_library(&path) {
            loose.push(Installed {
                name: None,
                library: path,
                manifest: None,
            });
        }
    }
    found.extend(loose);
    (found, warnings)
}

/// The plugin in its directory `dir`; `None` for a directory holding no library and no manifest.
fn installed_in(dir: &Path) -> Result<Option<Installed>, String> {
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_owned();
    let at = |why: String| format!("the installed plugin `{}`: {why}", dir.display());
    let manifest_path = dir.join(MANIFEST);
    if manifest_path.is_file() {
        let manifest = Manifest::read(&manifest_path).map_err(&at)?;
        if manifest.name != name {
            return Err(at(format!(
                "its {MANIFEST} names the plugin `{}`, and its directory is `{name}`",
                manifest.name
            )));
        }
        if manifest.abi != abi_version() {
            return Err(at(format!(
                "it was built for plugin ABI {}, and this einheit reads {}; run `cargo einheit \
                 update` to rebuild it",
                manifest.abi,
                abi_version()
            )));
        }
        let library = dir.join(&manifest.library);
        if !library.is_file() {
            return Err(at(format!("its library `{}` is missing", manifest.library)));
        }
        return Ok(Some(Installed {
            name: Some(name),
            library,
            manifest: Some(manifest),
        }));
    }
    let libraries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| at(e.to_string()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| is_library(p))
        .collect();
    match libraries.as_slice() {
        [] => Ok(None),
        [library] => Ok(Some(Installed {
            name: Some(name),
            library: library.clone(),
            manifest: None,
        })),
        _ => Err(at(format!(
            "it holds {} libraries and no {MANIFEST} saying which is the plugin",
            libraries.len()
        ))),
    }
}

/// Check a plugin name: lower-case ASCII letters, digits, `-` and `_`, starting with a letter.
///
/// # Errors
/// Naming the name and the rule.
pub fn check_name(name: &str) -> Result<(), String> {
    let mut chars = name.chars();
    let valid = chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
    if valid {
        Ok(())
    } else {
        Err(format!(
            "`{name}` is not a valid name: use lower-case letters, digits, `-` and `_`, starting \
             with a letter"
        ))
    }
}

/// The SHA-256 of the file at `path`, in lower-case hex.
///
/// # Errors
/// When the file cannot be read.
pub fn sha256(path: &Path) -> std::io::Result<String> {
    use sha2::Digest as _;
    let bytes = std::fs::read(path)?;
    let digest = sha2::Sha256::digest(&bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

/// One plugin a project requires.
#[derive(Debug, Clone, PartialEq)]
pub struct Requirement {
    /// The plugin's name.
    pub plugin: String,
    /// The versions it accepts, when the project names one.
    pub version: Option<semver::VersionReq>,
    /// The entry as the project file gives it: a version string, or a table with `version`,
    /// `git`, `tag`, `branch`, `rev` or `path`, which the installer reads.
    pub spec: toml::Value,
}

impl Requirement {
    /// Whether `version` satisfies the requirement. A version that is not semantic satisfies
    /// only a requirement without a version.
    #[must_use]
    pub fn accepts(&self, version: &str) -> bool {
        self.version
            .as_ref()
            .is_none_or(|req| semver::Version::parse(version).is_ok_and(|v| req.matches(&v)))
    }
}

/// A project file: its settings, and the plugins it requires.
#[derive(Debug, Clone, PartialEq)]
pub struct Project {
    /// The file: `einheit.toml`, or a `pyproject.toml` with a `[tool.einheit]` table.
    pub path: PathBuf,
    /// Its settings, in the layout of a `--config` file, without `plugins.require`.
    pub settings: toml::Table,
    /// The plugins it requires, by name.
    pub require: Vec<Requirement>,
}

/// The project file that applies in `start`: the nearest `einheit.toml`, or `pyproject.toml`
/// with a `[tool.einheit]` table, in `start` or a directory above it. Within one directory,
/// `einheit.toml` is read before `pyproject.toml`.
///
/// # Errors
/// When the file found cannot be read or parsed, or its plugin list is malformed.
pub fn find_project(start: &Path) -> Result<Option<Project>, String> {
    for dir in start.ancestors() {
        let own = dir.join(PROJECT_FILE);
        if own.is_file() {
            return read_project(&own).map(Some);
        }
        let py = dir.join("pyproject.toml");
        if py.is_file() {
            let text =
                std::fs::read_to_string(&py).map_err(|e| format!("`{}`: {e}", py.display()))?;
            let table: toml::Table = text
                .parse()
                .map_err(|e: toml::de::Error| format!("`{}`: {e}", py.display()))?;
            if let Some(einheit) = table
                .get("tool")
                .and_then(|t| t.get("einheit"))
                .and_then(toml::Value::as_table)
            {
                return project(py, einheit.clone()).map(Some);
            }
        }
    }
    Ok(None)
}

/// Read the project file `path`: an `einheit.toml`, or a `pyproject.toml` whose `[tool.einheit]`
/// table is the project's.
///
/// # Errors
/// When the file cannot be read or parsed, or its plugin list is malformed.
pub fn read_project(path: &Path) -> Result<Project, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("`{}`: {e}", path.display()))?;
    let mut table: toml::Table = text
        .parse()
        .map_err(|e: toml::de::Error| format!("`{}`: {e}", path.display()))?;
    if path.file_name().is_some_and(|n| n == "pyproject.toml") {
        table = table
            .get("tool")
            .and_then(|t| t.get("einheit"))
            .and_then(toml::Value::as_table)
            .cloned()
            .unwrap_or_default();
    }
    project(path.to_path_buf(), table)
}

fn project(path: PathBuf, mut settings: toml::Table) -> Result<Project, String> {
    let at = |why: String| format!("`{}`: {why}", path.display());
    let mut require = Vec::new();
    if let Some(plugins) = settings
        .get_mut("plugins")
        .and_then(toml::Value::as_table_mut)
        && let Some(list) = plugins.remove("require")
    {
        let toml::Value::Table(list) = list else {
            return Err(at(
                "`plugins.require` is a table of plugin names and versions".to_owned(),
            ));
        };
        for (plugin, spec) in list {
            check_name(&plugin).map_err(at)?;
            let version = match &spec {
                toml::Value::String(v) => Some(v.as_str()),
                toml::Value::Table(t) => match t.get("version") {
                    None => None,
                    Some(toml::Value::String(v)) => Some(v.as_str()),
                    Some(_) => {
                        return Err(at(format!(
                            "`plugins.require.{plugin}.version` is a string"
                        )));
                    }
                },
                _ => {
                    return Err(at(format!(
                        "`plugins.require.{plugin}` is a version or a table"
                    )));
                }
            };
            let version = version
                .map(|v| {
                    semver::VersionReq::parse(v).map_err(|e| {
                        at(format!(
                            "`plugins.require.{plugin}`: `{v}` is not a version: {e}"
                        ))
                    })
                })
                .transpose()?;
            require.push(Requirement {
                plugin,
                version,
                spec,
            });
        }
        if plugins.is_empty() {
            settings.remove("plugins");
        }
    }
    Ok(Project {
        path,
        settings,
        require,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory under the system's temporary directory.
    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "einheit-discover-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn library_name(stem: &str) -> String {
        format!(
            "{}{stem}{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        )
    }

    fn manifest(name: &str, abi: &str) -> Manifest {
        Manifest {
            name: name.to_owned(),
            version: "1.2.3".to_owned(),
            abi: abi.to_owned(),
            source: format!("{name}@1.2.3"),
            library: library_name(name),
            sha256: None,
        }
    }

    #[test]
    fn a_manifest_reads_back_what_it_wrote() {
        let mut m = manifest("acme", &abi_version());
        m.sha256 = Some("ab".repeat(32));
        assert_eq!(Manifest::parse(&m.to_toml()).unwrap(), m);
        let why = Manifest::parse("name = \"acme\"").unwrap_err();
        assert!(why.contains("`version`"), "{why}");
    }

    #[test]
    fn the_folder_lists_plugins_by_directory_and_loose_libraries_last() {
        let dir = scratch("folder");
        // With a manifest.
        let acme = dir.join("acme");
        std::fs::create_dir(&acme).unwrap();
        let m = manifest("acme", &abi_version());
        std::fs::write(acme.join(MANIFEST), m.to_toml()).unwrap();
        std::fs::write(acme.join(&m.library), b"").unwrap();
        // Copied by hand into a directory of its own.
        let hand = dir.join("by-hand");
        std::fs::create_dir(&hand).unwrap();
        std::fs::write(hand.join(library_name("whatever")), b"").unwrap();
        // Copied directly into the folder, beside a file that is not a library.
        std::fs::write(dir.join(library_name("loose")), b"").unwrap();
        std::fs::write(dir.join("notes.txt"), b"").unwrap();
        // An empty directory holds nothing.
        std::fs::create_dir(dir.join("empty")).unwrap();

        let (found, warnings) = installed(&dir);
        assert!(warnings.is_empty(), "{warnings:?}");
        let names: Vec<Option<&str>> = found.iter().map(|p| p.name.as_deref()).collect();
        assert_eq!(names, [Some("acme"), Some("by-hand"), None]);
        assert_eq!(found[0].version(), Some("1.2.3"));
        assert_eq!(found[0].library, acme.join(&m.library));
        assert!(found[1].manifest.is_none());
        assert_eq!(found[2].library, dir.join(library_name("loose")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_plugin_the_folder_cannot_use_is_left_out_with_a_warning() {
        let dir = scratch("refused");
        for (name, m, why) in [
            ("old", manifest("old", "0.0"), "built for plugin ABI 0.0"),
            (
                "renamed",
                manifest("other", &abi_version()),
                "names the plugin `other`",
            ),
            ("gone", manifest("gone", &abi_version()), "is missing"),
        ] {
            let d = dir.join(name);
            std::fs::create_dir(&d).unwrap();
            std::fs::write(d.join(MANIFEST), m.to_toml()).unwrap();
            if name != "gone" {
                std::fs::write(d.join(&m.library), b"").unwrap();
            }
            let (found, warnings) = installed(&dir);
            assert!(found.is_empty(), "{found:?}");
            assert!(
                warnings.iter().any(|w| w.contains(why)),
                "{name}: {warnings:?}"
            );
            std::fs::remove_dir_all(&d).unwrap();
        }
        let two = dir.join("two");
        std::fs::create_dir(&two).unwrap();
        std::fs::write(two.join(library_name("a")), b"").unwrap();
        std::fs::write(two.join(library_name("b")), b"").unwrap();
        let (found, warnings) = installed(&dir);
        assert!(found.is_empty());
        assert!(warnings[0].contains("2 libraries"), "{warnings:?}");
        assert!(installed(&dir.join("nowhere")).0.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn einheit_home_sets_the_plugin_folder() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| std::ffi::OsString::from(v))
            }
        };
        assert_eq!(
            plugin_dir_from(env(&[(HOME_VAR, "/opt/einheit"), ("HOME", "/home/u")])),
            Some(PathBuf::from("/opt/einheit/plugins"))
        );
        // An empty variable is unset.
        let home = plugin_dir_from(env(&[
            (HOME_VAR, ""),
            ("HOME", "/home/u"),
            ("APPDATA", "/home/u"),
        ]))
        .unwrap();
        assert!(home.ends_with("einheit/plugins"), "{}", home.display());
        assert!(home.starts_with("/home/u"), "{}", home.display());
        assert_eq!(plugin_dir_from(env(&[])), None);
    }

    #[test]
    fn the_nearest_project_file_applies_and_einheit_toml_comes_first() {
        let root = scratch("project");
        let deep = root.join("a").join("b");
        std::fs::create_dir_all(&deep).unwrap();
        assert_eq!(find_project(&deep).unwrap(), None);

        std::fs::write(
            root.join("pyproject.toml"),
            "[project]\nname = \"x\"\n[tool.einheit.plugins]\nrequire = { acme = \"1.2\" }\n\
             [tool.einheit.lp.simplex.presolve]\nmode = \"off\"\n",
        )
        .unwrap();
        let p = find_project(&deep).unwrap().unwrap();
        assert_eq!(p.path, root.join("pyproject.toml"));
        assert_eq!(p.require.len(), 1);
        assert!(p.require[0].accepts("1.4.0"));
        assert!(!p.require[0].accepts("2.0.0"));
        assert!(!p.require[0].accepts("not a version"));
        // `plugins.require` is the project's, not a setting; the rest are settings.
        assert!(p.settings.get("plugins").is_none());
        assert!(p.settings.get("lp").is_some());

        // A pyproject.toml without `[tool.einheit]` is not a project file.
        std::fs::write(deep.join("pyproject.toml"), "[project]\nname = \"y\"\n").unwrap();
        assert_eq!(
            find_project(&deep).unwrap().unwrap().path,
            root.join("pyproject.toml")
        );

        // einheit.toml beside pyproject.toml is read first.
        std::fs::write(
            root.join(PROJECT_FILE),
            "[plugins]\ndisable = [\"x\"]\nrequire = { acme = { git = \"https://example.org/acme\" } }\n",
        )
        .unwrap();
        let p = find_project(&deep).unwrap().unwrap();
        assert_eq!(p.path, root.join(PROJECT_FILE));
        assert_eq!(p.require[0].version, None);
        assert!(p.require[0].accepts("0.0.1"));
        assert!(p.require[0].spec.get("git").is_some());
        assert!(p.settings["plugins"].get("disable").is_some());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_malformed_plugin_list_is_refused() {
        let root = scratch("malformed");
        let file = root.join(PROJECT_FILE);
        for (text, why) in [
            (
                "[plugins]\nrequire = [\"acme\"]\n",
                "is a table of plugin names",
            ),
            ("[plugins.require]\nacme = 3\n", "is a version or a table"),
            (
                "[plugins.require]\nacme = \"one\"\n",
                "`one` is not a version",
            ),
            ("[plugins.require]\nAcme = \"1\"\n", "not a valid name"),
        ] {
            std::fs::write(&file, text).unwrap();
            let err = read_project(&file).unwrap_err();
            assert!(err.contains(why), "{text}: {err}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn sha256_is_lower_case_hex() {
        let dir = scratch("sha");
        let f = dir.join("f");
        std::fs::write(&f, b"abc").unwrap();
        assert_eq!(
            sha256(&f).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
