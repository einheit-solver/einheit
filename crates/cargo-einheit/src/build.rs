//! Building a plugin crate's library with cargo.
//!
//! A crate on crates.io or in a git repository is fetched by a throwaway package that depends on
//! it (`cargo metadata` resolves and downloads it, and says where its source is). The crate is then
//! built as its own package, `cargo build --release --lib`, into a target directory of the
//! installer's, and its `cdylib` is the plugin library. A crate from crates.io is copied out of
//! cargo's registry first, so the build writes nothing there.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::source::Source;

/// A built plugin library and the crate version it was built from.
#[derive(Debug)]
pub(crate) struct Built {
    pub(crate) library: PathBuf,
    /// The crate's version as cargo resolved it.
    pub(crate) version: String,
}

/// The cargo to run: the one that started this subcommand, else `cargo` on `PATH`.
pub(crate) fn cargo() -> PathBuf {
    std::env::var_os("CARGO").map_or_else(|| PathBuf::from("cargo"), PathBuf::from)
}

/// Build the plugin library `source` names, working in `work`. A built library (`--file`) is
/// returned as it is.
pub(crate) fn build(source: &Source, work: &Path) -> Result<Built, String> {
    let manifest = match source {
        Source::File(file) => {
            return Ok(Built {
                library: file.clone(),
                version: String::new(),
            });
        }
        Source::Path { dir } => dir.join("Cargo.toml"),
        Source::Registry { .. } | Source::Git { .. } => fetch(source, work)?,
    };
    let target = work.join("target");
    let out = Command::new(cargo())
        .args([
            "build",
            "--release",
            "--lib",
            "--message-format=json-render-diagnostics",
        ])
        .arg("--manifest-path")
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("cargo could not be run: {e}"))?;
    if !out.status.success() {
        return Err(format!("`{}` did not build", manifest.display()));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let package = package_name(&manifest)?;
    cdylib(&stdout, &package)
        .ok_or_else(|| {
            format!(
                "the crate `{package}` builds no `cdylib`; a plugin crate sets `crate-type = \
                 [\"cdylib\", \"rlib\"]` under `[lib]`"
            )
        })
        .map(|(library, version)| Built { library, version })
}

/// Download the crate `source` names, and return the manifest to build it from.
fn fetch(source: &Source, work: &Path) -> Result<PathBuf, String> {
    let krate = source
        .krate()
        .expect("a registry or git source names its crate");
    let dependency = source
        .dependency()
        .expect("a registry or git source has a dependency line");
    let fetcher = work.join("fetch");
    std::fs::create_dir_all(fetcher.join("src")).map_err(|e| e.to_string())?;
    std::fs::write(
        fetcher.join("Cargo.toml"),
        format!(
            "[package]\nname = \"einheit-plugin-fetch\"\nversion = \"0.0.0\"\nedition = \
             \"2024\"\npublish = false\n\n[workspace]\n\n[dependencies]\n{dependency}\n"
        ),
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(fetcher.join("src").join("lib.rs"), "").map_err(|e| e.to_string())?;
    let out = Command::new(cargo())
        .args(["metadata", "--format-version", "1", "--manifest-path"])
        .arg(fetcher.join("Cargo.toml"))
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("cargo could not be run: {e}"))?;
    if !out.status.success() {
        return Err(format!("the crate `{krate}` could not be fetched"));
    }
    let metadata: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("cargo metadata: {e}"))?;
    let manifest = metadata["packages"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|p| p["name"] == krate)
        .and_then(|p| p["manifest_path"].as_str())
        .map(PathBuf::from)
        .ok_or_else(|| format!("cargo resolved no crate named `{krate}`"))?;
    if !matches!(source, Source::Registry { .. }) {
        return Ok(manifest);
    }
    // A registry crate is self-contained: copy it out of cargo's registry and build the copy.
    let from = manifest.parent().expect("a manifest has a directory");
    let to = work.join("src");
    copy_dir(from, &to).map_err(|e| format!("copying `{}`: {e}", from.display()))?;
    Ok(to.join("Cargo.toml"))
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let dest = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &dest)?;
        } else {
            std::fs::copy(entry.path(), dest)?;
        }
    }
    Ok(())
}

/// The package name of the manifest at `manifest`.
fn package_name(manifest: &Path) -> Result<String, String> {
    let text =
        std::fs::read_to_string(manifest).map_err(|e| format!("`{}`: {e}", manifest.display()))?;
    let table: toml::Table = text
        .parse()
        .map_err(|e: toml::de::Error| format!("`{}`: {e}", manifest.display()))?;
    table
        .get("package")
        .and_then(|p| p.get("name"))
        .and_then(toml::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("`{}` names no package", manifest.display()))
}

/// The `cdylib` that cargo's JSON messages `stdout` report for the package `package`, and the
/// package's version.
fn cdylib(stdout: &str, package: &str) -> Option<(PathBuf, String)> {
    let mut found = None;
    for line in stdout.lines() {
        let Ok(message) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if message["reason"] != "compiler-artifact" {
            continue;
        }
        let kinds = message["target"]["kind"].as_array();
        if !kinds.is_some_and(|k| k.iter().any(|k| k == "cdylib")) {
            continue;
        }
        let Some((name, version)) = message["package_id"]
            .as_str()
            .and_then(|id| id.rsplit_once('#'))
            .and_then(|(_, tail)| tail.split_once('@'))
            .or_else(|| {
                // A package id whose fragment holds only the version: the name is the last path
                // segment before it.
                let id = message["package_id"].as_str()?;
                let (head, version) = id.rsplit_once('#')?;
                Some((head.rsplit('/').next()?, version))
            })
        else {
            continue;
        };
        if name != package {
            continue;
        }
        let library = message["filenames"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(serde_json::Value::as_str)
            .find(|f| f.ends_with(std::env::consts::DLL_SUFFIX))
            .map(PathBuf::from);
        if let Some(library) = library {
            found = Some((library, version.to_owned()));
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cdylib_of_the_package_is_found_in_cargos_messages() {
        let so = format!("/t/release/libacme{}", std::env::consts::DLL_SUFFIX);
        let rlib = "/t/release/libacme.rlib";
        let messages = [
            r#"{"reason":"compiler-artifact","package_id":"registry+https://github.com/rust-lang/crates.io-index#serde@1.0.0","target":{"kind":["lib"]},"filenames":["/t/libserde.rlib"]}"#.to_owned(),
            format!(
                r#"{{"reason":"compiler-artifact","package_id":"path+file:///w/acme\u00230.3.1","target":{{"kind":["cdylib","rlib"]}},"filenames":["{so}","{rlib}"]}}"#
            ),
            r#"{"reason":"build-finished","success":true}"#.to_owned(),
            "not json".to_owned(),
        ]
        .join("\n");
        assert_eq!(
            cdylib(&messages, "acme"),
            Some((PathBuf::from(&so), "0.3.1".to_owned()))
        );
        assert_eq!(cdylib(&messages, "other"), None);
        let named = format!(
            r#"{{"reason":"compiler-artifact","package_id":"git+https://x/y#acme@0.4.0","target":{{"kind":["cdylib"]}},"filenames":["{so}"]}}"#
        );
        assert_eq!(cdylib(&named, "acme").unwrap().1, "0.4.0");
    }
}
