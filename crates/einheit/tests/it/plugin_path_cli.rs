//! **The command line loads plugin libraries** — from `plugins.path` and from
//! `EINHEIT_PLUGIN_PATH`, a file or a directory, and selects a loaded backend by name; a library
//! that cannot be loaded stops the run with its path; `einheit plugin` names its replacement.
//!
//! The library is `einheit-plugin`'s fixture plugin, built here with a nested `cargo build` into
//! its own target directory.

use crate::common;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::OnceLock;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The fixture plugin's library, built once per test run.
fn library() -> &'static PathBuf {
    static LIBRARY: OnceLock<PathBuf> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let crates = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let manifest = crates.join("einheit/tests/fixture-plugin/Cargo.toml");
        let target = crates.join("../target/plugin-fixture");
        // Held for the rest of the test: no other test's build replaces the library while this
        // one loads, copies or runs it.
        common::hold_plugin_target(&target);
        let status = Command::new(env!("CARGO"))
            .args(["build", "--quiet", "--offline", "--manifest-path"])
            .arg(&manifest)
            .arg("--target-dir")
            .arg(&target)
            .status()
            .expect("cargo runs");
        assert!(status.success(), "the fixture plugin builds");
        target.join("debug").join(format!(
            "{}einheit_fixture_plugin{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        ))
    })
}

fn einheit(args: &[&str], plugin_path_env: Option<&str>) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_einheit"));
    cmd.args(args).env_remove("EINHEIT_PLUGIN_PATH");
    if let Some(path) = plugin_path_env {
        cmd.env("EINHEIT_PLUGIN_PATH", path);
    }
    cmd.output().expect("einheit runs")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Maximize `x + 2y` over the box `[0, 3] x [0, 5]` with `x + y <= 10`: the fixture backend puts
/// every column at its upper bound, so its point is `(3, 5)` and its objective 13.
const BOX_MPS: &str = "NAME          BOX
OBJSENSE
    MAX
ROWS
 N  obj
 L  cap
COLUMNS
    x         obj       1.0          cap       1.0
    y         obj       2.0          cap       1.0
RHS
    rhs       cap       10.0
BOUNDS
 UP bnd       x         3.0
 UP bnd       y         5.0
ENDATA
";

#[test]
fn plugins_path_loads_a_library_and_the_backend_is_selected_by_name() {
    let lib = library().display().to_string();
    let dir = std::env::temp_dir().join(format!("einheit-plugin-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("box.mps");
    std::fs::write(&model, BOX_MPS).unwrap();
    let model = model.display().to_string();
    let out = einheit(
        &[
            "lp",
            &model,
            "--solution",
            "--set",
            &format!("plugins.path={lib}"),
            "--set",
            "lp.use=fixture.upper",
        ],
        None,
    );
    let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
    assert!(out.status.success(), "{stdout}\n{stderr}");
    // The fixture backend's signature: one iteration, every column at its upper bound.
    assert!(stdout.contains("Objective value: 13"), "{stdout}");
    assert!(stdout.contains("Simplex iterations: 1"), "{stdout}");
    assert!(stdout.contains("sol.x=3"), "{stdout}");
    assert!(stdout.contains("sol.y=5"), "{stdout}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_environment_loads_a_directory_and_version_names_the_plugin() {
    let dir = library().parent().unwrap().display().to_string();
    let out = einheit(&["--version"], Some(&dir));
    let stdout = text(&out.stdout);
    assert!(out.status.success(), "{stdout}");
    assert!(stdout.contains("plugins: fixture@0.1.0"), "{stdout}");
}

#[test]
fn a_library_that_cannot_be_loaded_stops_the_run_with_its_path() {
    let model = fixture("afiro.mps").display().to_string();
    let out = einheit(
        &["lp", &model, "--set", "plugins.path=/no/such/libplugin.so"],
        None,
    );
    let stderr = text(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("/no/such/libplugin.so"), "{stderr}");
    assert!(stderr.contains("could not be loaded"), "{stderr}");
}

#[test]
fn the_plugin_subcommand_names_its_replacement() {
    let out = einheit(&["plugin", "add", "some-crate"], None);
    let stderr = text(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("plugins.path"), "{stderr}");
    assert!(stderr.contains("EINHEIT_PLUGIN_PATH"), "{stderr}");
}
