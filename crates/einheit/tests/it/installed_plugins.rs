//! **Installed plugins** — a registry finds the fixture plugin in a user plugin folder with no
//! path given, loads its library only when a name selects it, leaves out what it cannot load, and
//! checks a project's plugin list against what is installed.
//!
//! The library is `tests/fixture-plugin`, built here with a nested `cargo build` as
//! `load_library.rs` builds it.

use crate::common;
use einheit::plugin::discover::{self, Installed, Manifest, Project, Requirement};
use einheit::plugin::{Kind, Registry, RegistryError};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The fixture plugin's library, built once per test run.
fn library() -> &'static PathBuf {
    static LIBRARY: OnceLock<PathBuf> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixture-plugin");
        let target = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/plugin-fixture");
        // Held for the rest of the test: no other test's build replaces the library while this
        // one loads, copies or runs it.
        common::hold_plugin_target(&target);
        let status = Command::new(env!("CARGO"))
            .args(["build", "--quiet", "--offline", "--manifest-path"])
            .arg(dir.join("Cargo.toml"))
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

/// A fresh plugin folder for one test.
fn folder(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("einheit-installed-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Install the fixture library in `dir` as the plugin directory `name`, with a manifest when
/// `version` is given, as the installer writes it.
fn install(dir: &Path, name: &str, version: Option<&str>) -> PathBuf {
    let own = dir.join(name);
    std::fs::create_dir_all(&own).unwrap();
    let lib = own.join(file_name("einheit_fixture_plugin"));
    std::fs::copy(library(), &lib).unwrap();
    if let Some(version) = version {
        let manifest = Manifest {
            name: name.to_owned(),
            version: version.to_owned(),
            abi: discover::abi_version(),
            source: format!("einheit-fixture-plugin@{version}"),
            library: file_name("einheit_fixture_plugin"),
            sha256: Some(discover::sha256(&lib).unwrap()),
        };
        std::fs::write(own.join(discover::MANIFEST), manifest.to_toml()).unwrap();
    }
    lib
}

fn project(require: &[(&str, Option<&str>)]) -> Project {
    Project {
        path: PathBuf::from("einheit.toml"),
        settings: toml::Table::new(),
        require: require
            .iter()
            .map(|(plugin, version)| Requirement {
                plugin: (*plugin).to_owned(),
                version: version.map(|v| semver::VersionReq::parse(v).unwrap()),
                spec: toml::Value::String(version.unwrap_or("*").to_owned()),
            })
            .collect(),
    }
}

#[test]
fn a_qualified_name_loads_its_installed_plugin_and_nothing_else() {
    let dir = folder("qualified");
    let lib = install(&dir, "fixture", Some("0.1.0"));
    // A second directory whose library is not a plugin: never loaded, since no name selects it.
    std::fs::create_dir(dir.join("broken")).unwrap();
    std::fs::write(
        dir.join("broken").join(file_name("broken")),
        b"not a library",
    )
    .unwrap();

    let mut registry = Registry::builtin();
    registry.offer_folder(&dir);
    assert_eq!(registry.offered().count(), 2);
    assert!(
        registry
            .names(Kind::Backend)
            .iter()
            .all(|n| !n.starts_with("fixture."))
    );

    registry.load_for(["fixture.upper", "simplex"]).unwrap();
    assert!(
        registry
            .names(Kind::Backend)
            .contains(&"fixture.upper".to_owned())
    );
    assert_eq!(registry.source("fixture"), Some(lib.as_path()));
    // `broken` is still only offered, and nothing warned.
    assert_eq!(registry.offered().count(), 1);
    assert!(registry.warnings().is_empty(), "{:?}", registry.warnings());

    // Selecting the broken plugin by name is refused, naming its library.
    let err = registry.load_for(["broken.anything"]).unwrap_err();
    assert!(matches!(err, RegistryError::Load { .. }), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_bare_name_or_a_listing_loads_every_installed_plugin_and_skips_what_fails() {
    let dir = folder("bare");
    install(&dir, "fixture", None);
    std::fs::create_dir(dir.join("broken")).unwrap();
    std::fs::write(
        dir.join("broken").join(file_name("broken")),
        b"not a library",
    )
    .unwrap();

    // One of einheit's own names needs no plugin.
    let mut registry = Registry::builtin();
    registry.offer_folder(&dir);
    registry.load_for(["simplex"]).unwrap();
    assert_eq!(registry.offered().count(), 2);

    // A bare name that is not einheit's own may be any plugin's.
    registry.load_for(["upper"]).unwrap();
    assert_eq!(registry.offered().count(), 0);
    assert_eq!(
        registry.resolve(Kind::Backend, "upper").unwrap(),
        "fixture.upper"
    );
    let warnings = registry.take_warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("broken"), "{warnings:?}");
    assert!(registry.warnings().is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_library_that_is_not_the_plugin_its_directory_names_is_refused() {
    let dir = folder("renamed");
    install(&dir, "acme", None);
    let mut registry = Registry::builtin();
    registry.offer_folder(&dir);
    let err = registry.load_for(["acme.upper"]).unwrap_err();
    assert!(err.to_string().contains("is the plugin `fixture`"), "{err}");
    assert!(
        registry
            .names(Kind::Backend)
            .iter()
            .all(|n| !n.starts_with("fixture."))
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_library_named_by_path_wins_over_the_folder_and_disable_withdraws_one() {
    let dir = folder("path-wins");
    install(&dir, "fixture", Some("9.9.9"));
    let mut registry = Registry::builtin();
    registry.load(library()).unwrap();
    registry.offer_folder(&dir);
    assert_eq!(registry.offered().count(), 0);
    assert_eq!(registry.source("fixture"), Some(library().as_path()));

    let mut registry = Registry::builtin();
    registry.offer_folder(&dir);
    registry.withdraw(&["fixture".to_owned()]);
    assert_eq!(registry.offered().count(), 0);
    let err = registry
        .resolve(Kind::Backend, "fixture.upper")
        .unwrap_err();
    assert!(matches!(err, RegistryError::Unknown { .. }), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_library_changed_after_install_loads_with_a_warning() {
    let dir = folder("changed");
    install(&dir, "fixture", Some("0.1.0"));
    let manifest_path = dir.join("fixture").join(discover::MANIFEST);
    let mut manifest = Manifest::read(&manifest_path).unwrap();
    manifest.sha256 = Some("0".repeat(64));
    std::fs::write(&manifest_path, manifest.to_toml()).unwrap();

    let mut registry = Registry::builtin();
    registry.offer_folder(&dir);
    registry.load_for(["fixture.upper"]).unwrap();
    let warnings = registry.take_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("changed after it was installed")),
        "{warnings:?}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_project_requires_its_plugins_installed_at_versions_it_accepts() {
    let dir = folder("required");
    install(&dir, "fixture", Some("0.1.0"));
    let fresh = || {
        let mut registry = Registry::builtin();
        registry.offer_folder(&dir);
        registry
    };

    fresh()
        .check_required(&project(&[("fixture", Some("0.1"))]))
        .unwrap();
    let why = fresh()
        .check_required(&project(&[("fixture", Some("0.2"))]))
        .unwrap_err();
    assert!(why.contains("the installed one is 0.1.0"), "{why}");
    assert!(why.contains("cargo einheit sync"), "{why}");
    let why = fresh()
        .check_required(&project(&[("acme", None)]))
        .unwrap_err();
    assert!(why.contains("`acme`, which is not installed"), "{why}");

    // Without a manifest, the library is loaded to read the version it reports.
    let bare = folder("required-bare");
    install(&bare, "fixture", None);
    let mut registry = Registry::builtin();
    registry.offer_folder(&bare);
    registry
        .check_required(&project(&[("fixture", Some("=0.1.0"))]))
        .unwrap();
    assert_eq!(registry.offered().count(), 0);
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::remove_dir_all(&bare).unwrap();
}

#[test]
fn installed_lists_the_folder_without_loading_it() {
    let dir = folder("listed");
    install(&dir, "fixture", Some("0.1.0"));
    let (found, warnings) = discover::installed(&dir);
    assert!(warnings.is_empty(), "{warnings:?}");
    let [Installed { name, manifest, .. }] = found.as_slice() else {
        panic!("{found:?}");
    };
    assert_eq!(name.as_deref(), Some("fixture"));
    assert_eq!(manifest.as_ref().unwrap().version, "0.1.0");
    std::fs::remove_dir_all(&dir).unwrap();
}
