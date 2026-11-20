//! **The command line finds installed plugins without a path** — a plugin in the user plugin
//! folder (`EINHEIT_HOME/plugins`) is selected by name, `plugins.discover = false` and
//! `plugins.disable` leave it out, a project file's settings apply and its plugin list is checked,
//! and a broken library in the folder costs nothing until a run selects it.
//!
//! The library is `einheit-plugin`'s fixture plugin, built here with a nested `cargo build` into
//! its own target directory.

use crate::common;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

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
        target
            .join("debug")
            .join(file_name("einheit_fixture_plugin"))
    })
}

fn file_name(stem: &str) -> String {
    format!(
        "{}{stem}{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    )
}

/// Maximize `x + 2y` over the box `[0, 3] x [0, 5]` with `x + y <= 10`: the fixture backend puts
/// every column at its upper bound, so its objective is 13 where the simplex's is also 13 — the
/// fixture's signature is its single iteration.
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

/// A scratch directory holding `home/plugins/fixture/` (the installed fixture plugin, version
/// 0.1.0, with a broken plugin beside it), a `work/` directory to run in, and `work/box.mps`.
struct Scene {
    root: PathBuf,
}

impl Scene {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "einheit-installed-cli-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let plugins = root.join("home").join("plugins");
        let own = plugins.join("fixture");
        std::fs::create_dir_all(&own).unwrap();
        std::fs::copy(library(), own.join(file_name("einheit_fixture_plugin"))).unwrap();
        std::fs::write(
            own.join("plugin.toml"),
            format!(
                "name = \"fixture\"\nversion = \"0.1.0\"\nabi = \"{}\"\nsource = \"path\"\n\
                 library = \"{}\"\n",
                plugin_abi_version(),
                file_name("einheit_fixture_plugin")
            ),
        )
        .unwrap();
        let broken = plugins.join("broken");
        std::fs::create_dir_all(&broken).unwrap();
        std::fs::write(broken.join(file_name("broken")), b"not a library").unwrap();
        let work = root.join("work");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::write(work.join("box.mps"), BOX_MPS).unwrap();
        Self { root }
    }

    fn work(&self) -> PathBuf {
        self.root.join("work")
    }

    fn project(&self, text: &str) {
        std::fs::write(self.work().join("einheit.toml"), text).unwrap();
    }

    fn run(&self, args: &[&str]) -> (bool, String, String) {
        let out: Output = Command::new(env!("CARGO_BIN_EXE_einheit"))
            .args(args)
            .current_dir(self.work())
            .env("EINHEIT_HOME", self.root.join("home"))
            .env_remove("EINHEIT_PLUGIN_PATH")
            .output()
            .expect("einheit runs");
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }
}

impl Drop for Scene {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// The plugin ABI version this einheit reads, as `plugin.toml` records it.
fn plugin_abi_version() -> String {
    let header = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../einheit-plugin-sdk/src/abi.rs"),
    )
    .unwrap();
    let constant = |name: &str| {
        header
            .lines()
            .find_map(|l| l.strip_prefix(&format!("pub const {name}: u32 = ")))
            .and_then(|v| v.strip_suffix(';'))
            .unwrap()
            .to_owned()
    };
    format!("{}.{}", constant("EH_ABI_MAJOR"), constant("EH_ABI_MINOR"))
}

#[test]
fn an_installed_plugin_is_selected_by_name_with_no_path() {
    let scene = Scene::new("select");
    let (ok, stdout, stderr) = scene.run(&["lp", "box.mps", "--set", "lp.use=fixture.upper"]);
    assert!(ok, "{stdout}\n{stderr}");
    assert!(stdout.contains("Objective value: 13"), "{stdout}");
    assert!(stdout.contains("Simplex iterations: 1"), "{stdout}");
    // The broken plugin beside it was never loaded, so nothing warned about it.
    assert!(!stderr.contains("broken"), "{stderr}");
}

#[test]
fn discover_false_and_disable_leave_the_folder_out() {
    let scene = Scene::new("off");
    for set in ["plugins.discover=false", "plugins.disable=fixture"] {
        let (ok, stdout, stderr) = scene.run(&[
            "lp",
            "box.mps",
            "--set",
            set,
            "--set",
            "lp.use=fixture.upper",
        ]);
        assert!(!ok, "{set}: {stdout}");
        assert!(
            stderr.contains("no backend is named `fixture.upper`"),
            "{set}: {stderr}"
        );
    }
}

#[test]
fn the_project_file_selects_and_its_plugin_list_is_checked() {
    let scene = Scene::new("project");
    // The project's settings apply with no flag; its MIP table is the MIP search's.
    scene.project(
        "[plugins]\nrequire = { fixture = \"0.1\" }\n[lp]\nuse = \"fixture.upper\"\n\
         [mip.branching]\nuse = \"pseudocost\"\n",
    );
    let (ok, stdout, stderr) = scene.run(&["lp", "box.mps"]);
    assert!(ok, "{stdout}\n{stderr}");
    assert!(stdout.contains("Simplex iterations: 1"), "{stdout}");

    // A flag overrides the project file: a backend no plugin has is refused unless `--set`
    // replaces it.
    scene.project("[lp]\nuse = \"acme.fast\"\n");
    let (ok, _, stderr) = scene.run(&["lp", "box.mps"]);
    assert!(!ok);
    assert!(
        stderr.contains("no backend is named `acme.fast`"),
        "{stderr}"
    );
    let (ok, stdout, stderr) = scene.run(&["lp", "box.mps", "--set", "lp.use=simplex"]);
    assert!(ok, "{stdout}\n{stderr}");

    // The MIP search reads the same file: its plugin list, its MIP table, and not its LP table.
    scene.project(
        "[plugins]\nrequire = { fixture = \"0.1\" }\n[lp]\nuse = \"acme.fast\"\n\
         [mip.branching]\nuse = \"pseudocost\"\n",
    );
    let (ok, stdout, stderr) = scene.run(&["mip", "box.mps"]);
    assert!(ok, "{stdout}\n{stderr}");

    // A version the installed plugin does not satisfy refuses the run before the model is read.
    scene.project("[plugins]\nrequire = { fixture = \"0.2\" }\n");
    let (ok, _, stderr) = scene.run(&["lp", "box.mps"]);
    assert!(!ok);
    assert!(stderr.contains("the installed one is 0.1.0"), "{stderr}");
    assert!(stderr.contains("cargo einheit sync"), "{stderr}");

    // A plugin that is not installed at all, for either engine.
    scene.project("[plugins]\nrequire = { acme = \"1\" }\n");
    for engine in ["lp", "mip"] {
        let (ok, _, stderr) = scene.run(&[engine, "box.mps"]);
        assert!(!ok, "{engine}");
        assert!(
            stderr.contains("`acme` ^1, which is not installed"),
            "{engine}: {stderr}"
        );
    }

    // An unknown setting in the project file is refused, naming the file.
    scene.project("[lp]\nfast = true\n");
    let (ok, _, stderr) = scene.run(&["lp", "box.mps"]);
    assert!(!ok);
    assert!(stderr.contains("einheit.toml"), "{stderr}");
}

#[test]
fn a_broken_installed_plugin_warns_only_when_a_run_needs_every_plugin() {
    let scene = Scene::new("broken");
    // `einheit config` lists every installed plugin's parts, so it loads them all: the broken one
    // is named in a warning, and the listing still has the fixture's backend.
    let (ok, stdout, stderr) = scene.run(&["config"]);
    assert!(ok, "{stdout}\n{stderr}");
    assert!(stdout.contains("fixture.upper"), "{stdout}");
    assert!(
        stderr.contains("warning") && stderr.contains("broken"),
        "{stderr}"
    );

    // Selecting the broken plugin by name stops the run.
    let (ok, _, stderr) = scene.run(&["lp", "box.mps", "--set", "lp.use=broken.fast"]);
    assert!(!ok);
    assert!(stderr.contains("could not be loaded"), "{stderr}");
}
