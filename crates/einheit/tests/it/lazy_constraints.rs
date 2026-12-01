//! **The lazy-constraint gate** — a DFJ tour solves in one einheit-mip run, its subtour rows added
//! by a lazy-constraint plugin as the search finds the subtours, and reaches the optimum the
//! external loop reaches (solve, find the subtours, add their rows, solve again).
//!
//! Arms:
//! * in-process, the plugin built here and called through its C table: one racer and four racers
//!   reach the external loop's optimum on every instance, and add rows (non-vacuity);
//! * the plugin as a library, loaded from `tests/tsp-plugin` and selected by name on the command
//!   line, reaches the same optimum and names itself in the output;
//! * a heuristic's subtour, feasible for the degree rows, is never installed;
//! * a lazy check that fails leaves the search without a proof.

#![cfg(feature = "mip")]

#[path = "../tsp-plugin/src/subtours.rs"]
mod subtours;

use crate::common;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::cuts::{Cut, with_cuts};
use einheit::mip::plugin::{self, Heuristic, Lazy};
use einheit::model::ModelBuilder;
use einheit_plugin_sdk::mip::{AtRoot, Ctx, LazyCheck, MipItems, Rows};
use einheit_plugin_sdk::{Error, Plugin};

/// `einheit mip`: the MIP command line on the real binary.
fn einheit_mip() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_einheit"));
    cmd.arg("mip");
    cmd
}

/// A symmetric TSP over `n` cities placed by a fixed generator: a binary column per edge and a
/// degree row per city. Returns the model and each column's endpoints.
fn tsp(n: usize, seed: u64) -> (Model, Vec<(usize, usize)>) {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 33) % 1000) as f64
    };
    let pts: Vec<(f64, f64)> = (0..n).map(|_| (next(), next())).collect();
    let mut b = ModelBuilder::new();
    b.sense(Sense::Minimize);
    let mut edges = Vec::new();
    let mut cols = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let d = ((pts[i].0 - pts[j].0).powi(2) + (pts[i].1 - pts[j].1).powi(2))
                .sqrt()
                .round();
            cols.push(b.add_var(format!("x{i}_{j}"), d, 0.0, 1.0));
            edges.push((i, j));
        }
    }
    for city in 0..n {
        let row: Vec<_> = edges
            .iter()
            .zip(&cols)
            .filter(|((a, c), _)| *a == city || *c == city)
            .map(|(_, &v)| (v, 1.0))
            .collect();
        b.add_constraint(format!("deg{city}"), &row, 2.0, 2.0);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; edges.len()];
    (lp, edges)
}

/// The components the chosen edges of `x` form, as city lists.
fn components(n: usize, edges: &[(usize, usize)], x: &[f64]) -> Vec<Vec<usize>> {
    let mut comp: Vec<usize> = (0..n).collect();
    fn find(c: &mut [usize], mut v: usize) -> usize {
        while c[v] != v {
            v = c[v];
        }
        v
    }
    for (&(a, b), &v) in edges.iter().zip(x) {
        if v > 0.5 {
            let (ra, rb) = (find(&mut comp, a), find(&mut comp, b));
            comp[ra] = rb;
        }
    }
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut root_of = Vec::new();
    for v in 0..n {
        let r = find(&mut comp, v);
        match root_of.iter().position(|&x| x == r) {
            Some(k) => out[k].push(v),
            None => {
                root_of.push(r);
                out.push(vec![v]);
            }
        }
    }
    out
}

/// The external loop: solve, add a subtour row per component, solve again, until one tour.
fn external_loop(lp: &Model, n: usize, edges: &[(usize, usize)]) -> (f64, u32) {
    let mut model = lp.clone();
    let opts = mip::Options {
        workers: Some(1),
        ..mip::Options::default()
    };
    for round in 1.. {
        let sol = mip::solve(
            &model,
            &opts
                .clone()
                .with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(sol.status, mip::Status::Optimal, "the loop's round {round}");
        let comps = components(n, edges, &sol.x);
        if comps.len() == 1 {
            return (sol.objective, round);
        }
        let rows: Vec<Cut> = comps
            .iter()
            .map(|c| {
                let cols: Vec<usize> = edges
                    .iter()
                    .enumerate()
                    .filter(|(_, (a, z))| c.contains(a) && c.contains(z))
                    .map(|(j, _)| j)
                    .collect();
                Cut {
                    coefs: vec![1.0; cols.len()],
                    cols,
                    rhs: c.len() as f64 - 1.0,
                }
            })
            .collect();
        model = with_cuts(&model, &rows);
    }
    unreachable!()
}

/// The check `tsp.subtours`, from a plugin built here: called through its C table, as a loaded
/// library's would be.
fn subtour_check() -> Lazy {
    let mut registry = plugin::registry();
    registry
        .add_plugin(Plugin::new("tsp", "0.1.0").mip_lazy("subtours", |_| Ok(subtours::Subtours)))
        .unwrap();
    plugin::lazy(&registry, "tsp.subtours").unwrap()
}

fn opts(racers: usize) -> mip::Options {
    mip::Options {
        workers: Some(racers),
        lazy: vec![subtour_check()],
        ..mip::Options::default()
    }
}

#[test]
fn a_dfj_tour_in_one_run_reaches_the_external_loops_optimum() {
    for (n, seed) in [(8, 1), (10, 7), (12, 42), (14, 2026)] {
        let (lp, edges) = tsp(n, seed);
        let (z, rounds) = external_loop(&lp, n, &edges);
        for racers in [1, 4] {
            let sol = mip::solve(
                &lp,
                &opts(racers).with_brancher(mip::BranchingRule::most_fractional()),
            );
            assert_eq!(sol.status, mip::Status::Optimal, "n={n} racers={racers}");
            assert!(
                (sol.objective - z).abs() < 1e-6,
                "n={n} racers={racers}: one run {} vs the loop's {z}",
                sol.objective
            );
            // The tour it returns is one tour.
            assert_eq!(components(n, &edges, &sol.x).len(), 1, "n={n}");
            // Non-vacuity: the degree rows alone hold subtours, so the check added rows.
            if rounds > 1 {
                assert!(sol.lazy_rows > 0, "n={n} racers={racers}");
                assert_eq!(sol.contributors, ["tsp.subtours@0.1.0"]);
            }
        }
    }
}

/// Offers a pair of disjoint cycles, feasible for the degree rows, while there is no incumbent.
struct Subtour(Vec<f64>);

impl einheit_plugin_sdk::mip::Heuristic for Subtour {
    fn run(&self, ctx: &Ctx<'_>, _x: &[f64]) -> Result<(), Error> {
        if ctx.incumbent().is_none() {
            ctx.offer_point(&self.0)?;
        }
        Ok(())
    }
}

fn subtour_heuristic(x: Vec<f64>) -> Heuristic {
    let mut registry = plugin::registry();
    registry
        .add_plugin(Plugin::new("test", "0.1.0").mip_heuristic(
            "subtour",
            AtRoot::Inline,
            0,
            move |_| Ok(Subtour(x.clone())),
        ))
        .unwrap();
    plugin::heuristic(&registry, "subtour").unwrap()
}

#[test]
fn a_heuristics_subtour_is_never_installed() {
    let n = 8;
    let (lp, edges) = tsp(n, 3);
    let (z, _) = external_loop(&lp, n, &edges);
    // Two 4-cycles: 0-1-2-3-0 and 4-5-6-7-4.
    let cycle = |c: &[usize]| -> Vec<(usize, usize)> {
        (0..c.len())
            .map(|k| {
                let (a, b) = (c[k], c[(k + 1) % c.len()]);
                (a.min(b), a.max(b))
            })
            .collect()
    };
    let chosen: Vec<(usize, usize)> = [cycle(&[0, 1, 2, 3]), cycle(&[4, 5, 6, 7])].concat();
    let x: Vec<f64> = edges
        .iter()
        .map(|e| if chosen.contains(e) { 1.0 } else { 0.0 })
        .collect();
    let sol = mip::solve(
        &lp,
        &mip::Options {
            workers: Some(1),
            // Off so the subtour is the first point offered.
            fix_propagate: false,
            // The pump off too: on by default, it would supply a root point.
            pumps: vec![],
            heuristics: vec![subtour_heuristic(x)],
            ..opts(1)
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - z).abs() < 1e-6, "{} vs {z}", sol.objective);
    assert!(
        !sol.contributors
            .iter()
            .any(|c| c.starts_with("test.subtour"))
    );
    assert_eq!(components(n, &edges, &sol.x).len(), 1);
}

/// A check that fails at every call.
struct Broken;

impl LazyCheck for Broken {
    fn check(&self, _: &Ctx<'_>, _: &[f64], _: &mut Rows<'_>) -> Result<(), Error> {
        Err("this check cannot run".into())
    }
}

#[test]
fn a_failing_lazy_check_leaves_no_proof() {
    let (lp, _) = tsp(6, 9);
    let mut registry = plugin::registry();
    registry
        .add_plugin(Plugin::new("test", "0.1.0").mip_lazy("broken", |_| Ok(Broken)))
        .unwrap();
    let sol = mip::solve(
        &lp,
        &mip::Options {
            workers: Some(1),
            lazy: vec![plugin::lazy(&registry, "broken").unwrap()],
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_ne!(sol.status, mip::Status::Optimal);
    assert!(!sol.objective.is_finite(), "no point passed the check");
}

/// The plugin library, built once per test run into its own target directory.
fn library() -> &'static PathBuf {
    static LIBRARY: OnceLock<PathBuf> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/tsp-plugin");
        let target = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/tsp-plugin");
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
        assert!(status.success(), "the tsp plugin builds");
        let file = format!(
            "{}einheit_tsp_plugin{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        );
        target.join("debug").join(file)
    })
}

#[test]
fn a_loaded_lazy_plugin_solves_the_tour_from_the_command_line() {
    let n = 12;
    let (lp, edges) = tsp(n, 42);
    let (z, rounds) = external_loop(&lp, n, &edges);
    assert!(rounds > 1, "the instance needs subtour rows");
    let dir = std::env::temp_dir().join(format!("einheit-tsp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("tour.mps");
    std::fs::write(&model, einheit::model::mps::write_mps(&lp)).unwrap();
    let out = einheit_mip()
        .arg(&model)
        .arg("--plugin")
        .arg(library())
        .args([
            "--set",
            "mip.lazy.tsp.subtours.enabled=true",
            "--set",
            "mip.workers=2",
            "--stats",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value = |key: &str| {
        stdout
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{key}=")))
            .unwrap_or_else(|| panic!("no `{key}` in\n{stdout}"))
            .to_owned()
    };
    assert_eq!(value("status"), "optimal");
    let objective: f64 = value("objective").parse().unwrap();
    assert!((objective - z).abs() < 1e-6, "{objective} vs {z}");
    assert!(value("stats.lazy_rows").parse::<u64>().unwrap() > 0);
    assert_eq!(value("plugins.contributed"), "tsp.subtours@0.1.0");
    std::fs::remove_dir_all(&dir).ok();
}

/// The six-city tour the MIP plugin page of the docs solves: two triangles without the check,
/// one tour with it, at the costs the page prints.
#[test]
fn the_documented_six_city_tour_solves_as_the_docs_say() {
    let model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/tsp-plugin/tsp6.lp");
    let run = |lazy: bool| {
        let mut cmd = einheit_mip();
        cmd.arg(&model);
        if lazy {
            cmd.arg("--plugin")
                .arg(library())
                .args(["--set", "mip.lazy.tsp.subtours.enabled=true"]);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    assert_eq!(
        run(true),
        "status=optimal\nobjective=52\nplugins.contributed=tsp.subtours@0.1.0\n"
    );
    assert_eq!(run(false), "status=optimal\nobjective=24\n");
}
