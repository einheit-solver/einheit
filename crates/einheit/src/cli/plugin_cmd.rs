//! `einheit plugin` — build an `einheit` binary with plugins compiled in.
//!
//! Rust has no stable ABI, so plugins are not loaded at run time: they are crates compiled into the
//! binary. The plugin list (`plugins.toml`) names them. `add` and `remove` edit the list, generate
//! a small binary crate whose `main` registers every listed plugin and calls
//! [`main_with`](super::main_with), and run `cargo install` on it, which replaces the `einheit`
//! binary. The list is the single source of truth, so the order plugins were added in does not
//! matter, and a failed build or check restores the previous list and leaves the installed binary
//! as it was.
//!
//! A listed plugin crate must export `pub fn plugin() -> impl einheit::plugin::Plugin`.
//!
//! Where things live:
//!
//! - the list: `$XDG_CONFIG_HOME/einheit/plugins.toml` (default `~/.config/einheit/`);
//! - the generated crate and its build directory: `$XDG_DATA_HOME/einheit/build/` (default
//!   `~/.local/share/einheit/`), kept between runs so a rebuild compiles only what changed;
//! - `EINHEIT_PLUGIN_HOME`, when set, holds both instead;
//! - the install root: the directory above the running binary's `bin/`, unless `--root` is given.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use crate::plugin::Registry;

/// Where a crate comes from, as a Cargo dependency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Source {
    /// A crates.io version requirement.
    Version(String),
    /// A git repository, optionally at a branch or a revision.
    Git {
        url: String,
        branch: Option<String>,
        rev: Option<String>,
    },
    /// A local directory.
    Path(PathBuf),
}

impl Source {
    /// The dependency's inline table, without the braces' contents that are not the source.
    fn inline(&self) -> String {
        match self {
            Source::Version(v) => format!("version = {v:?}"),
            Source::Git { url, branch, rev } => {
                let mut s = format!("git = {url:?}");
                if let Some(b) = branch {
                    let _ = write!(s, ", branch = {b:?}");
                }
                if let Some(r) = rev {
                    let _ = write!(s, ", rev = {r:?}");
                }
                s
            }
            Source::Path(p) => format!("path = {:?}", p.display().to_string()),
        }
    }

    fn read(table: &toml::Table, what: &str) -> Result<Self, String> {
        let text = |k: &str| {
            table
                .get(k)
                .and_then(toml::Value::as_str)
                .map(str::to_string)
        };
        match (text("version"), text("git"), text("path")) {
            (Some(v), None, None) => Ok(Source::Version(v)),
            (None, Some(url), None) => Ok(Source::Git {
                url,
                branch: text("branch"),
                rev: text("rev"),
            }),
            (None, None, Some(p)) => Ok(Source::Path(PathBuf::from(p))),
            _ => Err(format!(
                "{what}: give exactly one of `version`, `git` or `path`"
            )),
        }
    }
}

/// The plugin list: every plugin crate, and optionally where `einheit` itself comes from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PluginList {
    /// Where the generated crate takes `einheit` from; `None` is this binary's version on
    /// crates.io.
    pub(crate) einheit: Option<Source>,
    /// The plugin crates by name. Sorted, so the generated crate does not depend on the order
    /// plugins were added in.
    pub(crate) plugins: BTreeMap<String, Source>,
}

impl PluginList {
    /// Parse a `plugins.toml`.
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let table: toml::Table = text.parse().map_err(|e: toml::de::Error| e.to_string())?;
        let mut list = PluginList::default();
        for (key, value) in &table {
            match (key.as_str(), value) {
                ("einheit", toml::Value::Table(t)) => {
                    list.einheit = Some(Source::read(t, "[einheit]")?);
                }
                ("plugins", toml::Value::Table(t)) => {
                    for (name, v) in t {
                        let toml::Value::Table(src) = v else {
                            return Err(format!("[plugins.{name}] must be a table"));
                        };
                        let source = Source::read(src, &format!("[plugins.{name}]"))?;
                        list.plugins.insert(name.clone(), source);
                    }
                }
                _ => {
                    return Err(format!(
                        "unknown entry `{key}`; expected [einheit] or [plugins.*]"
                    ));
                }
            }
        }
        Ok(list)
    }

    /// The list as `plugins.toml` text; [`parse`](Self::parse) reads it back to the same list.
    pub(crate) fn render(&self) -> String {
        let mut out = String::from(
            "# The plugins compiled into `einheit`. Edit it with `einheit plugin add` and\n\
             # `einheit plugin remove`, which rebuild the binary; after editing by hand, run\n\
             # `einheit plugin rebuild`.\n",
        );
        if let Some(e) = &self.einheit {
            let _ = writeln!(out, "\n[einheit]\n{}", source_lines(e));
        }
        for (name, source) in &self.plugins {
            let _ = writeln!(out, "\n[plugins.{name}]\n{}", source_lines(source));
        }
        out
    }
}

/// A source as `key = value` lines.
fn source_lines(source: &Source) -> String {
    source.inline().replace(", ", "\n")
}

/// The running binary's cargo features, which a rebuild must keep: a `stats` build rebuilt
/// without `stats` would silently stop printing counters. `cli` is always on.
const FEATURES: &[(&str, bool)] = &[
    ("btran-profile", cfg!(feature = "btran-profile")),
    ("dse-trip-probe", cfg!(feature = "dse-trip-probe")),
    ("dual-residual-probe", cfg!(feature = "dual-residual-probe")),
    ("ftran-profile", cfg!(feature = "ftran-profile")),
    ("hoist-probe", cfg!(feature = "hoist-probe")),
    ("iter-profile", cfg!(feature = "iter-profile")),
    ("lane2-profile", cfg!(feature = "lane2-profile")),
    ("phase1-probe", cfg!(feature = "phase1-probe")),
    ("presolve-profile", cfg!(feature = "presolve-profile")),
    ("solve-fma-count", cfg!(feature = "solve-fma-count")),
    ("stats", cfg!(feature = "stats")),
    ("tracing", cfg!(feature = "tracing")),
    ("unstable-seats", cfg!(feature = "unstable-seats")),
    ("ustruct-probe", cfg!(feature = "ustruct-probe")),
    ("wide-bump-probe", cfg!(feature = "wide-bump-probe")),
];

/// The features the generated crate enables on `einheit`.
fn enabled_features() -> Vec<&'static str> {
    std::iter::once("cli")
        .chain(FEATURES.iter().filter(|(_, on)| *on).map(|(f, _)| *f))
        .collect()
}

/// A crate name as a Rust path segment.
fn ident(name: &str) -> String {
    name.replace('-', "_")
}

/// The generated crate's `Cargo.toml`.
pub(crate) fn manifest(list: &PluginList, features: &[&str]) -> String {
    let einheit = list
        .einheit
        .clone()
        .unwrap_or_else(|| Source::Version(format!("={}", crate::VERSION)));
    let features: Vec<String> = features.iter().map(|f| format!("{f:?}")).collect();
    let mut out = String::from(
        r#"# Generated by `einheit plugin` from plugins.toml; rewritten on every rebuild.
[package]
name = "einheit-with-plugins"
version = "0.0.0"
edition = "2024"
publish = false

[[bin]]
name = "einheit"
path = "src/main.rs"

[dependencies]
"#,
    );
    let _ = writeln!(
        out,
        "einheit = {{ {}, default-features = false, features = [{}] }}",
        einheit.inline(),
        features.join(", ")
    );
    for (name, source) in &list.plugins {
        let _ = writeln!(out, "{name} = {{ {} }}", source.inline());
    }
    // The release profile einheit ships with: a plugin binary is as fast as the plain one.
    out.push_str(
        "\n[profile.release]\n\
         opt-level = 3\n\
         lto = \"fat\"\n\
         codegen-units = 1\n\
         \n\
         # Not part of any enclosing workspace.\n\
         [workspace]\n",
    );
    out
}

/// The generated crate's `main.rs`: register every plugin, then run the CLI.
pub(crate) fn main_rs(list: &PluginList) -> String {
    let mut out = String::from(
        "// Generated by `einheit plugin` from plugins.toml; rewritten on every rebuild.\n\
         use std::process::ExitCode;\n\
         \n\
         fn main() -> ExitCode {\n\
         \x20   let mut registry = einheit::plugin::Registry::builtin();\n",
    );
    for name in list.plugins.keys() {
        let _ = writeln!(
            out,
            "    if let Err(e) = registry.add(&{}::plugin()) {{\n\
             \x20       eprintln!(\"einheit: the plugin crate `{name}` was refused: {{e}}\");\n\
             \x20       return ExitCode::from(2);\n\
             \x20   }}",
            ident(name)
        );
    }
    out.push_str(
        "    let args: Vec<String> = std::env::args().skip(1).collect();\n\
         \x20   einheit::cli::main_with(registry, &args)\n\
         }\n",
    );
    out
}

/// The files and directories `einheit plugin` uses.
pub(crate) struct Paths {
    pub(crate) list: PathBuf,
    pub(crate) build: PathBuf,
}

impl Paths {
    /// From the environment: `EINHEIT_PLUGIN_HOME`, else the XDG directories.
    pub(crate) fn from_env() -> Result<Self, String> {
        if let Some(home) = std::env::var_os("EINHEIT_PLUGIN_HOME") {
            let home = PathBuf::from(home);
            return Ok(Paths {
                list: home.join("plugins.toml"),
                build: home.join("build"),
            });
        }
        let dir = |xdg: &str, fallback: &str| -> Result<PathBuf, String> {
            match std::env::var_os(xdg) {
                Some(d) if !d.is_empty() => Ok(PathBuf::from(d).join("einheit")),
                _ => std::env::var_os("HOME")
                    .map(|h| PathBuf::from(h).join(fallback).join("einheit"))
                    .ok_or_else(|| format!("neither {xdg} nor HOME is set")),
            }
        };
        Ok(Paths {
            list: dir("XDG_CONFIG_HOME", ".config")?.join("plugins.toml"),
            build: dir("XDG_DATA_HOME", ".local/share")?.join("build"),
        })
    }

    fn load(&self) -> Result<PluginList, String> {
        match std::fs::read_to_string(&self.list) {
            Ok(text) => {
                PluginList::parse(&text).map_err(|why| format!("{}: {why}", self.list.display()))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(PluginList::default()),
            Err(e) => Err(format!("{}: {e}", self.list.display())),
        }
    }

    fn save(&self, list: &PluginList) -> Result<(), String> {
        if let Some(dir) = self.list.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        std::fs::write(&self.list, list.render())
            .map_err(|e| format!("{}: {e}", self.list.display()))
    }
}

/// The steps that build and check a binary; the real ones run cargo and the new binary, tests
/// substitute their own.
pub(crate) trait Builder {
    /// Build and install the crate in `dir` into `root`.
    fn install(&self, dir: &Path, root: &Path) -> Result<(), String>;
    /// Run the installed binary's `plugin check`.
    fn check(&self, root: &Path) -> Result<(), String>;
}

/// `cargo install` and the installed binary.
struct Cargo;

impl Builder for Cargo {
    fn install(&self, dir: &Path, root: &Path) -> Result<(), String> {
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let status = Command::new(cargo)
            .arg("install")
            .arg("--path")
            .arg(dir)
            .arg("--root")
            .arg(root)
            .arg("--force")
            .env("CARGO_TARGET_DIR", dir.join("target"))
            .status()
            .map_err(|e| format!("cannot run cargo: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err("the build failed; the output above says why".to_string())
        }
    }

    fn check(&self, root: &Path) -> Result<(), String> {
        let status = Command::new(root.join("bin").join("einheit"))
            .args(["plugin", "check"])
            .status()
            .map_err(|e| format!("cannot run the new binary: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err("the new binary's `einheit plugin check` failed".to_string())
        }
    }
}

/// Write the generated crate for `list` into `dir`.
fn generate(dir: &Path, list: &PluginList) -> Result<(), String> {
    let src = dir.join("src");
    std::fs::create_dir_all(&src).map_err(|e| format!("{}: {e}", src.display()))?;
    let write = |path: PathBuf, text: String| {
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))
    };
    write(dir.join("Cargo.toml"), manifest(list, &enabled_features()))?;
    write(src.join("main.rs"), main_rs(list))
}

/// Make `next` the plugin list and the installed binary. On a failed build the previous list is
/// restored and the installed binary is unchanged; on a failed check the previous list is
/// restored and rebuilt.
pub(crate) fn apply(
    paths: &Paths,
    previous: &PluginList,
    next: &PluginList,
    root: &Path,
    builder: &dyn Builder,
) -> Result<(), String> {
    paths.save(next)?;
    let built = generate(&paths.build, next).and_then(|()| builder.install(&paths.build, root));
    if let Err(why) = built {
        paths.save(previous)?;
        generate(&paths.build, previous)?;
        return Err(format!("{why}; the plugin list is unchanged"));
    }
    if let Err(why) = builder.check(root) {
        paths.save(previous)?;
        generate(&paths.build, previous)
            .and_then(|()| builder.install(&paths.build, root))
            .map_err(|again| {
                format!("{why}; restoring the previous binary also failed: {again}")
            })?;
        return Err(format!(
            "{why}; the previous plugin list and binary are restored"
        ));
    }
    Ok(())
}

/// The install root: `--root`, else the directory above the running binary's `bin/`.
fn install_root(given: Option<&String>) -> Result<PathBuf, String> {
    if let Some(root) = given {
        return Ok(PathBuf::from(root));
    }
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this binary: {e}"))?;
    let bin = exe.parent().ok_or("this binary has no directory")?;
    if bin.file_name().is_some_and(|n| n == "bin") {
        Ok(bin.parent().ok_or("`bin/` has no parent")?.to_path_buf())
    } else {
        Err(format!(
            "this binary is in {}, not in a `bin/` directory cargo can install into; pass --root",
            bin.display()
        ))
    }
}

/// The `einheit plugin` subcommand.
pub(crate) fn command() -> clap::Command {
    use clap::{Arg, ArgAction, Command};
    let source_args = [
        Arg::new("version-req")
            .long("version")
            .value_name("REQ")
            .help("A crates.io version requirement, e.g. `0.2`"),
        Arg::new("git")
            .long("git")
            .value_name("URL")
            .conflicts_with_all(["version-req", "path"])
            .help("A git repository"),
        Arg::new("branch")
            .long("branch")
            .requires("git")
            .help("The git branch"),
        Arg::new("rev")
            .long("rev")
            .requires("git")
            .help("The git revision"),
        Arg::new("path")
            .long("path")
            .value_name("DIR")
            .conflicts_with("version-req")
            .help("A local crate directory"),
    ];
    let common = [
        Arg::new("root")
            .long("root")
            .value_name("DIR")
            .help("Install into DIR/bin instead of beside this binary"),
        Arg::new("einheit-path")
            .long("einheit-path")
            .value_name("DIR")
            .help("Build against the einheit crate in DIR (a local checkout) instead of crates.io"),
    ];
    Command::new("plugin")
        .about("Build einheit with plugins compiled in: add, remove, list, check, rebuild")
        .subcommand_required(true)
        .subcommand(
            Command::new("add")
                .about("Add a plugin crate to the list and rebuild einheit with it")
                .arg(Arg::new("crate").required(true).value_name("CRATE"))
                .args(source_args)
                .args(common.clone()),
        )
        .subcommand(
            Command::new("remove")
                .about("Remove a plugin crate from the list and rebuild einheit without it")
                .arg(Arg::new("crate").required(true).value_name("CRATE"))
                .args(common.clone()),
        )
        .subcommand(
            Command::new("rebuild")
                .about("Rebuild einheit from the plugin list, e.g. after editing it or upgrading")
                .args(common),
        )
        .subcommand(Command::new("list").about("Print the plugin list and what this binary links"))
        .subcommand(
            Command::new("check")
                .about("Check that this binary links every plugin on the list")
                .arg(Arg::new("quiet").long("quiet").action(ArgAction::SetTrue)),
        )
}

/// Run `einheit plugin …`.
pub(crate) fn run(matches: &clap::ArgMatches, registry: &Registry) -> ExitCode {
    let result = Paths::from_env().and_then(|paths| dispatch(matches, registry, &paths, &Cargo));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("einheit plugin: {why}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(
    matches: &clap::ArgMatches,
    registry: &Registry,
    paths: &Paths,
    builder: &dyn Builder,
) -> Result<(), String> {
    let text = |m: &clap::ArgMatches, id: &str| m.get_one::<String>(id).cloned();
    let previous = paths.load()?;
    match matches.subcommand() {
        Some(("add", m)) => {
            let name = text(m, "crate").expect("required");
            let source = if let Some(url) = text(m, "git") {
                Source::Git {
                    url,
                    branch: text(m, "branch"),
                    rev: text(m, "rev"),
                }
            } else if let Some(path) = text(m, "path") {
                let path = std::fs::canonicalize(&path).map_err(|e| format!("{path}: {e}"))?;
                Source::Path(path)
            } else {
                Source::Version(text(m, "version-req").unwrap_or_else(|| "*".to_string()))
            };
            let mut next = previous.clone();
            set_einheit(&mut next, text(m, "einheit-path"))?;
            next.plugins.insert(name, source);
            let root = install_root(m.get_one("root"))?;
            apply(paths, &previous, &next, &root, builder)
        }
        Some(("remove", m)) => {
            let name = text(m, "crate").expect("required");
            let mut next = previous.clone();
            if next.plugins.remove(&name).is_none() {
                return Err(format!("`{name}` is not on the plugin list"));
            }
            set_einheit(&mut next, text(m, "einheit-path"))?;
            let root = install_root(m.get_one("root"))?;
            apply(paths, &previous, &next, &root, builder)
        }
        Some(("rebuild", m)) => {
            let mut next = previous.clone();
            set_einheit(&mut next, text(m, "einheit-path"))?;
            let root = install_root(m.get_one("root"))?;
            apply(paths, &previous, &next, &root, builder)
        }
        Some(("list", _)) => {
            print!("{}", list_report(&previous, registry, &paths.list));
            Ok(())
        }
        Some(("check", m)) => {
            let missing = missing(&previous, registry);
            if !m.get_flag("quiet") {
                print!("{}", list_report(&previous, registry, &paths.list));
            }
            if missing.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "this binary does not link {}; run `einheit plugin rebuild`",
                    missing.join(", ")
                ))
            }
        }
        _ => unreachable!("clap requires a known subcommand"),
    }
}

/// Record `--einheit-path`, when given.
fn set_einheit(list: &mut PluginList, path: Option<String>) -> Result<(), String> {
    if let Some(path) = path {
        let path = std::fs::canonicalize(&path).map_err(|e| format!("{path}: {e}"))?;
        list.einheit = Some(Source::Path(path));
    }
    Ok(())
}

/// A plugin is linked when the registry has a plugin whose name is the crate's name, with `-` and
/// `_` treated alike.
fn linked<'r>(crate_name: &str, registry: &'r Registry) -> Option<&'r crate::plugin::PluginInfo> {
    registry
        .added_plugins()
        .find(|p| ident(p.name) == ident(crate_name))
}

/// The listed crates this binary does not link.
fn missing(list: &PluginList, registry: &Registry) -> Vec<String> {
    list.plugins
        .keys()
        .filter(|name| linked(name, registry).is_none())
        .cloned()
        .collect()
}

/// `einheit plugin list`: every listed crate, and whether this binary links it.
fn list_report(list: &PluginList, registry: &Registry, file: &Path) -> String {
    let mut out = format!("plugin list: {}\n", file.display());
    if list.plugins.is_empty() {
        out.push_str("  (empty)\n");
    }
    for (name, source) in &list.plugins {
        let state = match linked(name, registry) {
            Some(info) => format!("linked as {info}"),
            None => "NOT linked in this binary".to_string(),
        };
        let _ = writeln!(out, "  {name}  {{ {} }}  {state}", source.inline());
    }
    let unlisted: Vec<String> = registry
        .added_plugins()
        .filter(|p| !list.plugins.keys().any(|n| ident(n) == ident(p.name)))
        .map(ToString::to_string)
        .collect();
    if !unlisted.is_empty() {
        let _ = writeln!(out, "linked but not listed: {}", unlisted.join(", "));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn list() -> PluginList {
        let mut l = PluginList::default();
        l.plugins
            .insert("zeta-plugin".into(), Source::Version("0.2".into()));
        l.plugins.insert(
            "alpha".into(),
            Source::Git {
                url: "https://example.com/a.git".into(),
                branch: Some("main".into()),
                rev: None,
            },
        );
        l.plugins
            .insert("local".into(), Source::Path(PathBuf::from("/src/local")));
        l
    }

    #[test]
    fn the_list_round_trips_through_its_file() {
        let mut l = list();
        l.einheit = Some(Source::Path(PathBuf::from("/src/einheit/crates/einheit")));
        assert_eq!(PluginList::parse(&l.render()).unwrap(), l);
        assert_eq!(PluginList::parse("").unwrap(), PluginList::default());
        assert!(PluginList::parse("[plugins.x]\nversion = \"1\"\npath = \"/p\"").is_err());
        assert!(PluginList::parse("[other]\n").is_err());
    }

    /// The generated crate is the same whatever order the plugins were added in.
    #[test]
    fn the_generated_crate_does_not_depend_on_add_order() {
        let mut a = PluginList::default();
        let mut b = PluginList::default();
        for (n, v) in [("x", "1"), ("y", "2"), ("z", "3")] {
            a.plugins.insert(n.into(), Source::Version(v.into()));
        }
        for (n, v) in [("z", "3"), ("x", "1"), ("y", "2")] {
            b.plugins.insert(n.into(), Source::Version(v.into()));
        }
        assert_eq!(main_rs(&a), main_rs(&b));
        assert_eq!(manifest(&a, &["cli"]), manifest(&b, &["cli"]));
    }

    #[test]
    fn the_generated_crate_registers_every_plugin_and_pins_einheit() {
        let l = list();
        let m = manifest(&l, &["cli", "stats"]);
        assert!(m.contains(&format!(
            "einheit = {{ version = \"={}\", default-features = false, features = [\"cli\", \"stats\"] }}",
            crate::VERSION
        )));
        assert!(m.contains("zeta-plugin = { version = \"0.2\" }"));
        assert!(m.contains("alpha = { git = \"https://example.com/a.git\", branch = \"main\" }"));
        assert!(m.contains("local = { path = \"/src/local\" }"));
        assert!(m.contains("lto = \"fat\""));
        assert!(m.contains("[workspace]"));
        let main = main_rs(&l);
        assert!(main.contains("registry.add(&alpha::plugin())"));
        assert!(main.contains("registry.add(&zeta_plugin::plugin())"));
        assert!(main.contains("einheit::cli::main_with(registry, &args)"));
        // alphabetical: alpha, local, zeta-plugin
        let (a, z) = (
            main.find("alpha::").unwrap(),
            main.find("zeta_plugin::").unwrap(),
        );
        assert!(a < z);
    }

    /// The feature table names every feature of the `einheit` crate but `default` and `cli`, so a
    /// feature added to the crate cannot be silently dropped by a rebuild.
    #[test]
    fn the_feature_table_covers_every_crate_feature() {
        let manifest =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
        let table: toml::Table = manifest.parse().unwrap();
        let mut declared: Vec<&str> = table["features"]
            .as_table()
            .unwrap()
            .keys()
            .map(String::as_str)
            .filter(|f| *f != "default" && *f != "cli")
            .collect();
        declared.sort_unstable();
        let mut listed: Vec<&str> = FEATURES.iter().map(|(f, _)| *f).collect();
        listed.sort_unstable();
        assert_eq!(listed, declared);
    }

    /// A builder that records calls and fails on request.
    struct Fake {
        fail_install: bool,
        fail_check: bool,
        calls: RefCell<Vec<String>>,
    }

    impl Builder for Fake {
        fn install(&self, dir: &Path, _root: &Path) -> Result<(), String> {
            let main = std::fs::read_to_string(dir.join("src/main.rs")).unwrap();
            self.calls
                .borrow_mut()
                .push(format!("install:{}", main.matches("::plugin()").count()));
            if self.fail_install {
                Err("boom".into())
            } else {
                Ok(())
            }
        }
        fn check(&self, _root: &Path) -> Result<(), String> {
            self.calls.borrow_mut().push("check".into());
            if self.fail_check {
                // Only the first check fails, as a fresh binary would after the restore.
                Err("missing".into())
            } else {
                Ok(())
            }
        }
    }

    fn scratch(tag: &str) -> Paths {
        let dir =
            std::env::temp_dir().join(format!("einheit-plugin-cmd-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Paths {
            list: dir.join("plugins.toml"),
            build: dir.join("build"),
        }
    }

    #[test]
    fn a_successful_apply_saves_the_list_and_builds_it() {
        let paths = scratch("ok");
        let fake = Fake {
            fail_install: false,
            fail_check: false,
            calls: RefCell::default(),
        };
        apply(
            &paths,
            &PluginList::default(),
            &list(),
            Path::new("/r"),
            &fake,
        )
        .unwrap();
        assert_eq!(paths.load().unwrap(), list());
        assert_eq!(*fake.calls.borrow(), ["install:3", "check"]);
    }

    #[test]
    fn a_failed_build_restores_the_previous_list() {
        let paths = scratch("build");
        let fake = Fake {
            fail_install: true,
            fail_check: false,
            calls: RefCell::default(),
        };
        let err = apply(
            &paths,
            &PluginList::default(),
            &list(),
            Path::new("/r"),
            &fake,
        )
        .unwrap_err();
        assert!(err.contains("the plugin list is unchanged"), "{err}");
        assert_eq!(paths.load().unwrap(), PluginList::default());
        // The generated crate is back to the previous list too.
        let main = std::fs::read_to_string(paths.build.join("src/main.rs")).unwrap();
        assert_eq!(main.matches("::plugin()").count(), 0);
    }

    #[test]
    fn a_failed_check_restores_and_rebuilds_the_previous_binary() {
        let paths = scratch("check");
        let fake = Fake {
            fail_install: false,
            fail_check: true,
            calls: RefCell::default(),
        };
        let err = apply(
            &paths,
            &PluginList::default(),
            &list(),
            Path::new("/r"),
            &fake,
        )
        .unwrap_err();
        assert!(err.contains("restored"), "{err}");
        assert_eq!(paths.load().unwrap(), PluginList::default());
        assert_eq!(*fake.calls.borrow(), ["install:3", "check", "install:0"]);
    }

    #[test]
    fn check_reports_listed_crates_the_binary_does_not_link() {
        let l = list();
        let missing = missing(&l, &Registry::builtin());
        assert_eq!(missing, ["alpha", "local", "zeta-plugin"]);
    }
}
