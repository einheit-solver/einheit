//! **cargo-einheit** — installs Einheit plugins.
//!
//! ```text
//! cargo einheit install <crate>[@<version>]        a crate on crates.io
//! cargo einheit install <crate> --git <url> [--tag <tag> | --branch <branch> | --rev <rev>]
//! cargo einheit install --path <dir>               a local crate
//! cargo einheit install --file <library>           a library built elsewhere
//! cargo einheit list                               the installed plugins
//! cargo einheit update [<plugin>...]               rebuild them, all by default
//! cargo einheit remove <plugin>...                 delete them
//! cargo einheit sync                               install what the project file requires
//! ```
//!
//! `install` builds the crate's `cdylib` with cargo and copies it into the user plugin folder as
//! `<plugin>/`, beside a `plugin.toml` naming the plugin, its version, the plugin ABI version it
//! was built for, where it came from and the library's SHA-256. Every Einheit host — the `einheit`
//! command, the Python package and `Registry::discover` — then finds the plugin by name, with no
//! path. A library built for another plugin ABI version than the `einheit` on `PATH` reads is
//! refused before it is installed.

mod build;
mod descriptor;
mod source;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use einheit_plugin_sdk::discover::{self as discover, Manifest};

use crate::source::Source;

const USAGE: &str = "\
Install Einheit plugins into the user plugin folder.

Usage:
  cargo einheit install <crate>[@<version>]
  cargo einheit install <crate> --git <url> [--tag <tag> | --branch <branch> | --rev <rev>]
  cargo einheit install --path <dir>
  cargo einheit install --file <library>
  cargo einheit list
  cargo einheit update [<plugin>...]
  cargo einheit remove <plugin>...
  cargo einheit sync

The folder is $EINHEIT_HOME/plugins when EINHEIT_HOME is set, and einheit/plugins in the
platform's data directory otherwise.";

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // Run as `cargo einheit …`, cargo passes the subcommand's name first.
    if args.first().is_some_and(|a| a == "einheit") {
        args.remove(0);
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("cargo einheit: error: {why}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let Some((command, rest)) = args.split_first() else {
        println!("{USAGE}");
        return Ok(());
    };
    match command.as_str() {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "-V" | "--version" => {
            println!("cargo-einheit {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "install" => {
            let source = Source::from_args(rest)?;
            install(&source, None).map(|_| ())
        }
        "list" => list(),
        "update" => update(rest),
        "remove" => {
            if rest.is_empty() {
                return Err("name the plugins to remove".to_owned());
            }
            rest.iter().try_for_each(|name| remove(name))
        }
        "sync" => sync(),
        other => Err(format!("unknown command `{other}`\n\n{USAGE}")),
    }
}

/// The user plugin folder.
fn folder() -> Result<PathBuf, String> {
    discover::plugin_dir()
        .ok_or_else(|| format!("no user plugin folder: set {} or HOME", discover::HOME_VAR))
}

/// The plugin ABI version the `einheit` on `PATH` loads, from the `plugin ABI:` line of its
/// `--version`; this crate's own when no `einheit` answers.
fn target_abi() -> (String, &'static str) {
    let from_einheit = std::process::Command::new("einheit")
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .find_map(|l| l.strip_prefix("plugin ABI: ").map(str::to_owned))
        });
    match from_einheit {
        Some(abi) => (abi, "the `einheit` on PATH"),
        None => (discover::abi_version(), "this cargo-einheit"),
    }
}

/// A scratch directory for one install, removed when dropped.
struct Work(PathBuf);

impl Work {
    fn new() -> Result<Self, String> {
        let dir = std::env::temp_dir().join(format!(
            "cargo-einheit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).map_err(|e| format!("`{}`: {e}", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Build and install the plugin `source` names. When `expect` is given, the built plugin must
/// have that name. Returns the installed manifest.
fn install(source: &Source, expect: Option<&str>) -> Result<Manifest, String> {
    let work = Work::new()?;
    let built = build::build(source, &work.0)?;
    let desc = descriptor::read(&built.library)?;
    discover::check_name(&desc.name)?;
    if let Some(want) = expect
        && desc.name != want
    {
        return Err(format!(
            "the crate built the plugin `{}`, and the project file asks for `{want}`; name the \
             crate with `crate = \"…\"` in its entry",
            desc.name
        ));
    }
    let (abi, whose) = target_abi();
    if desc.abi != abi {
        return Err(format!(
            "`{}` {} was built for plugin ABI {}, and {whose} reads {abi}; install a version of \
             the plugin built against the plugin SDK of your einheit's release",
            desc.name, desc.version, desc.abi
        ));
    }
    let folder = folder()?;
    let library_name = built
        .library
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("the built library has no file name")?
        .to_owned();
    let manifest = Manifest {
        name: desc.name.clone(),
        version: desc.version.clone(),
        abi: desc.abi.clone(),
        source: source.record(if built.version.is_empty() {
            &desc.version
        } else {
            &built.version
        }),
        library: library_name.clone(),
        sha256: Some(discover::sha256(&built.library).map_err(|e| e.to_string())?),
    };
    place(&folder, &manifest, &built.library)?;
    println!(
        "installed {} {} ({}) in {}",
        manifest.name,
        manifest.version,
        manifest.source,
        folder.join(&manifest.name).display()
    );
    Ok(manifest)
}

/// Write the plugin into `folder/<name>/`, replacing what was there: the new directory is filled
/// beside the old one and moved into its place.
fn place(folder: &Path, manifest: &Manifest, library: &Path) -> Result<(), String> {
    let io = |what: &Path, e: std::io::Error| format!("`{}`: {e}", what.display());
    std::fs::create_dir_all(folder).map_err(|e| io(folder, e))?;
    let staging = folder.join(format!(".{}.installing", manifest.name));
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging).map_err(|e| io(&staging, e))?;
    std::fs::copy(library, staging.join(&manifest.library)).map_err(|e| io(library, e))?;
    std::fs::write(staging.join(discover::MANIFEST), manifest.to_toml())
        .map_err(|e| io(&staging, e))?;
    let dest = folder.join(&manifest.name);
    if dest.exists() {
        std::fs::remove_dir_all(&dest).map_err(|e| io(&dest, e))?;
    }
    std::fs::rename(&staging, &dest).map_err(|e| io(&dest, e))
}

fn list() -> Result<(), String> {
    let folder = folder()?;
    let (found, warnings) = discover::installed(&folder);
    for w in &warnings {
        eprintln!("cargo einheit: warning: {w}");
    }
    if found.is_empty() {
        println!("no plugins installed in {}", folder.display());
        return Ok(());
    }
    for plugin in found {
        match (&plugin.name, &plugin.manifest) {
            (Some(name), Some(m)) => {
                println!("{name} {} (plugin ABI {}, {})", m.version, m.abi, m.source);
            }
            (Some(name), None) => println!("{name} (copied in by hand)"),
            (None, _) => println!("{} (copied in by hand)", plugin.library.display()),
        }
    }
    Ok(())
}

fn update(names: &[String]) -> Result<(), String> {
    let folder = folder()?;
    let (found, _) = discover::installed(&folder);
    let mut done = 0;
    for name in names {
        if !found.iter().any(|p| p.name.as_ref() == Some(name)) {
            return Err(format!("no plugin `{name}` is installed"));
        }
    }
    for plugin in &found {
        let (Some(name), Some(manifest)) = (&plugin.name, &plugin.manifest) else {
            continue;
        };
        if !names.is_empty() && !names.contains(name) {
            continue;
        }
        let source = Source::from_record(&manifest.source).ok_or_else(|| {
            format!(
                "`{name}` records its source as `{}`, which cargo einheit cannot rebuild",
                manifest.source
            )
        })?;
        install(&source, Some(name))?;
        done += 1;
    }
    if done == 0 {
        println!("nothing to update in {}", folder.display());
    }
    Ok(())
}

fn remove(name: &str) -> Result<(), String> {
    let dir = folder()?.join(name);
    if !dir.is_dir() {
        return Err(format!("no plugin `{name}` is installed"));
    }
    std::fs::remove_dir_all(&dir).map_err(|e| format!("`{}`: {e}", dir.display()))?;
    println!("removed {name}");
    Ok(())
}

fn sync() -> Result<(), String> {
    let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
    let project = discover::find_project(&cwd)?.ok_or_else(|| {
        "no project file here or above: einheit.toml, or pyproject.toml with [tool.einheit]"
            .to_owned()
    })?;
    let dir = project
        .path
        .parent()
        .map_or_else(|| cwd.clone(), Path::to_path_buf);
    let folder = folder()?;
    let (found, _) = discover::installed(&folder);
    for req in &project.require {
        let installed = found
            .iter()
            .find(|p| p.name.as_deref() == Some(req.plugin.as_str()))
            .and_then(discover::Installed::version);
        if let Some(version) = installed
            && req.accepts(version)
        {
            println!("{} {version} is installed", req.plugin);
            continue;
        }
        let source = Source::from_requirement(&req.plugin, &req.spec, &dir)?;
        let manifest = install(&source, Some(&req.plugin))?;
        if !req.accepts(&manifest.version) {
            return Err(format!(
                "`{}` requires `{}` {}, and its source built {}",
                project.path.display(),
                req.plugin,
                req.version
                    .as_ref()
                    .map(ToString::to_string)
                    .unwrap_or_default(),
                manifest.version
            ));
        }
    }
    Ok(())
}
