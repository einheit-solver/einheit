//! **Loading a plugin library** — the algorithm registry loads a real shared library through the C
//! ABI, and a model names its oracle by string: the call crosses the boundary as CBOR both ways,
//! and the answer of an oracle that is not einheit's own is a feasible point, however exact it
//! declares itself.
//!
//! The library is `tests/form/fixture-plugin`, built here with a nested `cargo build`
//! into its own target directory, so it never contends with the build running this test.

#![cfg(feature = "form")]

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use einheit::Status;
use einheit::form::algorithms::Registry;
use einheit::form::bind::{Input, ParamData, SetData};
use einheit::form::{Data, Entry, Model, StructureOptions, solve_structure};
use einheit::plugin::PluginInfo;

/// The fixture plugin's target directory.
fn target() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/form-plugin-fixture")
}

/// The fixture plugin's library, built once per test process.
fn library() -> &'static PathBuf {
    static LIBRARY: OnceLock<PathBuf> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/form/fixture-plugin");
        let status = Command::new(env!("CARGO"))
            .args(["build", "--quiet", "--offline", "--manifest-path"])
            .arg(dir.join("Cargo.toml"))
            .arg("--target-dir")
            .arg(target())
            .status()
            .expect("cargo runs");
        assert!(status.success(), "the fixture plugin builds");
        let file = format!(
            "{}einheit_form_fixture_plugin{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        );
        target().join("debug").join(file)
    })
}

/// Builds the fixture plugin and loads it into `registry`, holding a lock on a file in the target
/// directory across both.
///
/// nextest runs each test in its own process, so the file's tests build into the same target
/// directory at once. Cargo serializes the builds, but a build that finds the library out of date
/// replaces it by removing the file and linking the new one, and a process loading it in between
/// finds no file. Under the lock no build overlaps another process's load, and a library once
/// loaded stays mapped whatever then happens to the file.
fn load(registry: &mut Registry) -> Result<PluginInfo, String> {
    std::fs::create_dir_all(target()).expect("the target directory");
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(target().join("test-load.lock"))
        .expect("the lock file opens");
    lock.lock().expect("the lock is taken");
    registry.load(library())
}

fn fixture(name: &str) -> (Model, Input) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/form/fixtures")
        .join(name);
    let model = Model::decode(&std::fs::read(dir.join("model.efm")).expect("model"))
        .expect("a valid model");
    let data = Data::decode(&std::fs::read(dir.join("data.efd")).expect("data")).expect("data");
    let mut input = Input::default();
    let mut names: Vec<&String> = data.entries.keys().collect();
    names.sort();
    for name in names {
        input.names.push(name.clone());
        match &data.entries[name] {
            Entry::Set(members) => {
                input
                    .sets
                    .insert(name.clone(), SetData::Members(members.clone()));
            }
            Entry::Param(entries) => {
                input.params.insert(
                    name.clone(),
                    ParamData {
                        entries: entries.clone(),
                        invalid: Vec::new(),
                    },
                );
            }
        }
    }
    (model, input)
}

fn options() -> StructureOptions<'static> {
    StructureOptions {
        default: "mip",
        ports: None,
        select: None,
        algorithms: true,
        cuts: true,
        time_limit: None,
    }
}

#[test]
fn a_loaded_oracle_answers_and_is_not_trusted_as_a_proof() {
    let mut registry = Registry::default();
    let info = load(&mut registry).expect("loads");
    assert_eq!(
        (info.name.as_str(), info.version.as_str()),
        ("acme", "0.1.0")
    );
    let oracle = registry.oracle("acme.knapsack_dp").expect("resolves");
    assert!(oracle.exact(), "it declares itself exact");
    assert!(!registry.is_builtin("acme.knapsack_dp"));

    let (model, input) = fixture("knapsack-acme");
    let solution = solve_structure(&model, &input, &registry, &options()).expect("solves");
    assert_eq!(solution.status, Status::Feasible, "{:?}", solution.notes);
    assert!((solution.objective.expect("a point") - 10.0).abs() < 1e-9);
    assert_eq!(
        solution.realization,
        [("s".to_owned(), "acme.knapsack_dp".to_owned())]
    );
    let ran = &solution.ran[0];
    assert_eq!(
        (ran.id.as_str(), ran.version.as_str(), ran.builtin),
        ("acme.knapsack_dp", "0.1.0", false)
    );
}

#[test]
fn a_loaded_plugin_stands_beside_einheits_own() {
    let mut registry = Registry::with_builtins();
    load(&mut registry).expect("loads");
    // The model's first oracle is einheit's own, which resolves now, and proves.
    let (model, input) = fixture("knapsack-acme");
    let solution = solve_structure(&model, &input, &registry, &options()).expect("solves");
    assert_eq!(solution.status, Status::Optimal);
    assert_eq!(solution.realization[0].1, "einheit.knapsack_dp");
    assert!(registry.ids().contains(&"acme.knapsack_dp".to_owned()));
}
