//! **`cargo einheit` installs a plugin** — the fixture plugin crate (`einheit-plugin`'s
//! `tests/fixture-plugin`) is built from its directory into a temporary `EINHEIT_HOME`, listed,
//! replaced, refused for another plugin ABI version, installed from a built library, synced from a
//! project file, rebuilt and removed.
//!
//! The `einheit` on `PATH` is a stand-in script that prints the `plugin ABI:` line, so the test
//! never depends on an installed einheit.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use einheit_plugin_discover::{self as discover, MANIFEST, Manifest};

fn fixture_crate() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../einheit-plugin/tests/fixture-plugin")
}

/// A scratch `EINHEIT_HOME`, a `bin/` holding the stand-in `einheit`, and a `work/` directory.
struct Scene {
    root: PathBuf,
}

impl Scene {
    fn new(tag: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("cargo-einheit-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("bin")).unwrap();
        std::fs::create_dir_all(root.join("work")).unwrap();
        let scene = Self { root };
        scene.einheit_reads(&discover::abi_version());
        scene
    }

    /// Make the stand-in `einheit` report the plugin ABI version `abi`.
    fn einheit_reads(&self, abi: &str) {
        let script = self.root.join("bin").join("einheit");
        std::fs::write(
            &script,
            format!("#!/bin/sh\necho \"einheit 0.0.0\"\necho \"plugin ABI: {abi}\"\n"),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn plugins(&self) -> PathBuf {
        self.root.join("home").join("plugins")
    }

    fn work(&self) -> PathBuf {
        self.root.join("work")
    }

    fn run(&self, args: &[&str]) -> (bool, String, String) {
        let path = format!(
            "{}:{}",
            self.root.join("bin").display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let out = Command::new(env!("CARGO_BIN_EXE_cargo-einheit"))
            .arg("einheit")
            .args(args)
            .current_dir(self.work())
            .env("EINHEIT_HOME", self.root.join("home"))
            .env("PATH", path)
            .env("CARGO_NET_OFFLINE", "true")
            .output()
            .expect("cargo-einheit runs");
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    fn manifest(&self) -> Manifest {
        Manifest::read(&self.plugins().join("fixture").join(MANIFEST)).unwrap()
    }
}

impl Drop for Scene {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn path_arg(p: &Path) -> String {
    p.display().to_string()
}

#[test]
fn a_crate_is_built_installed_listed_replaced_and_removed() {
    let scene = Scene::new("path");
    let dir = path_arg(&fixture_crate());
    let (ok, stdout, stderr) = scene.run(&["install", "--path", &dir]);
    assert!(ok, "{stdout}\n{stderr}");
    assert!(stdout.contains("installed fixture 0.1.0"), "{stdout}");

    let manifest = scene.manifest();
    assert_eq!(manifest.version, "0.1.0");
    assert_eq!(manifest.abi, discover::abi_version());
    assert!(manifest.source.starts_with("path:"), "{}", manifest.source);
    let library = scene.plugins().join("fixture").join(&manifest.library);
    assert_eq!(
        manifest.sha256.as_deref(),
        Some(discover::sha256(&library).unwrap().as_str())
    );
    // The registry's own listing sees exactly this plugin.
    let (found, warnings) = discover::installed(&scene.plugins());
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(found.len(), 1);

    let (ok, stdout, _) = scene.run(&["list"]);
    assert!(ok);
    assert!(stdout.contains("fixture 0.1.0 (plugin ABI"), "{stdout}");

    // A library built elsewhere installs from its file, replacing the first install.
    let copy = scene.work().join(&manifest.library);
    std::fs::copy(&library, &copy).unwrap();
    let (ok, stdout, stderr) = scene.run(&["install", "--file", &path_arg(&copy)]);
    assert!(ok, "{stdout}\n{stderr}");
    assert!(scene.manifest().source.starts_with("file:"));
    assert!(
        !scene.plugins().join(".fixture.installing").exists(),
        "the staging directory is gone"
    );

    let (ok, stdout, _) = scene.run(&["remove", "fixture"]);
    assert!(ok, "{stdout}");
    assert!(!scene.plugins().join("fixture").exists());
    let (ok, _, stderr) = scene.run(&["remove", "fixture"]);
    assert!(!ok);
    assert!(
        stderr.contains("no plugin `fixture` is installed"),
        "{stderr}"
    );
}

#[test]
fn a_library_for_another_abi_version_is_refused_and_nothing_is_installed() {
    let scene = Scene::new("abi");
    scene.einheit_reads("0.0");
    let (ok, _, stderr) = scene.run(&["install", "--path", &path_arg(&fixture_crate())]);
    assert!(!ok);
    assert!(
        stderr.contains("the `einheit` on PATH reads 0.0"),
        "{stderr}"
    );
    assert!(!scene.plugins().join("fixture").exists());

    // A file that is not a plugin library is refused too.
    let junk = scene
        .work()
        .join(format!("libjunk{}", std::env::consts::DLL_SUFFIX));
    std::fs::write(&junk, b"no").unwrap();
    let (ok, _, stderr) = scene.run(&["install", "--file", &path_arg(&junk)]);
    assert!(!ok);
    assert!(stderr.contains("libjunk"), "{stderr}");
}

#[test]
fn sync_installs_what_the_project_requires_and_update_rebuilds_it() {
    let scene = Scene::new("sync");
    std::fs::write(
        scene.work().join("einheit.toml"),
        format!(
            "[plugins]\nrequire = {{ fixture = {{ path = {:?}, version = \"0.1\" }} }}\n",
            path_arg(&fixture_crate())
        ),
    )
    .unwrap();
    let (ok, stdout, stderr) = scene.run(&["sync"]);
    assert!(ok, "{stdout}\n{stderr}");
    assert!(stdout.contains("installed fixture 0.1.0"), "{stdout}");

    // Already satisfied: nothing is rebuilt.
    let (ok, stdout, _) = scene.run(&["sync"]);
    assert!(ok);
    assert!(stdout.contains("fixture 0.1.0 is installed"), "{stdout}");

    let (ok, stdout, stderr) = scene.run(&["update"]);
    assert!(ok, "{stdout}\n{stderr}");
    assert!(stdout.contains("installed fixture 0.1.0"), "{stdout}");
    let (ok, _, stderr) = scene.run(&["update", "acme"]);
    assert!(!ok);
    assert!(stderr.contains("no plugin `acme` is installed"), "{stderr}");
}

#[test]
fn usage_errors_name_the_problem() {
    let scene = Scene::new("usage");
    let (ok, stdout, _) = scene.run(&[]);
    assert!(ok);
    assert!(stdout.contains("cargo einheit install"), "{stdout}");
    let (ok, _, stderr) = scene.run(&["frobnicate"]);
    assert!(!ok);
    assert!(stderr.contains("unknown command `frobnicate`"), "{stderr}");
    let (ok, _, stderr) = scene.run(&["sync"]);
    assert!(!ok);
    assert!(stderr.contains("no project file"), "{stderr}");
}
