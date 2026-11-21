//! **An unscaled optimum is read again with its rows scaled.** With scaling off (or declined by
//! the scaler), the simplex judges each row's dual at the absolute optimality tolerance. A row
//! whose entries are near `1e9` carries a dual near `1e-9` times the others, so a wrong sign on it
//! hides below the tolerance, and the solve can stop `Optimal` at a feasible vertex below the
//! maximum. The pipeline reads the final basis again with each row divided by the geometric mean of
//! its entries; a vertex that fails that reading is solved again with geometric-mean scaling.
//!
//! The models: random packing problems (maximize, rows `≤ rhs`) whose row `i` is multiplied by
//! `10^(i mod (pow + 1))`. Scaling the rows does not move the optimum, so the model at `pow = 0` is
//! the reference.

use einheit::lp::simplex::{Driver, Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::write_mps;
use einheit::model::{Model, ModelBuilder, Sense};
use std::process::Command;

fn packing_lp(seed: u64, n: usize, m: usize, scale_pow: i32) -> Model {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut b = ModelBuilder::new().named("packing");
    b.sense(Sense::Maximize);
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), 1.0 + 9.0 * next(), 0.0, 1.0))
        .collect();
    for i in 0..m {
        let factor = 10f64.powi((i as i32) % (scale_pow + 1));
        let mut terms = Vec::new();
        for &v in &vars {
            if next() < 0.25 {
                terms.push((v, factor * (0.5 + 4.5 * next())));
            }
        }
        if terms.is_empty() {
            terms.push((vars[i % n], factor));
        }
        let rhs = factor * (1.0 + 4.0 * next());
        b.add_constraint(format!("r{i}"), &terms, f64::NEG_INFINITY, rhs);
    }
    b.build().unwrap()
}

fn unscaled(driver: Driver, presolve: PresolveMode) -> Options {
    Options {
        driver,
        presolve,
        scale: false,
        ..Options::default()
    }
}

/// Rows scaled by up to `1e9`, scaling off: both drivers, presolve off and on, return the
/// unscaled model's optimum. Before the check, seed 2 stopped `Optimal` at 19.035 (primal) and
/// 13.821 (dual) against 19.400.
#[test]
fn a_wide_row_scale_spread_unscaled_returns_the_optimum() {
    for seed in [1u64, 2, 4, 6] {
        let reference = solve(&packing_lp(seed, 40, 60, 0), &Options::default());
        assert_eq!(reference.status, Status::Optimal);
        let lp = packing_lp(seed, 40, 60, 9);
        for driver in [Driver::Primal, Driver::Dual] {
            for presolve in [PresolveMode::Off, PresolveMode::On] {
                let s = solve(&lp, &unscaled(driver, presolve));
                assert_eq!(
                    s.status,
                    Status::Optimal,
                    "seed {seed} {driver:?} {presolve:?}"
                );
                let rel =
                    (s.objective - reference.objective).abs() / (1.0 + reference.objective.abs());
                assert!(
                    rel <= 1e-6,
                    "seed {seed} {driver:?} {presolve:?}: objective {} against the optimum {} \
                     (re-solved scaled: {})",
                    s.objective,
                    reference.objective,
                    s.rescaled_after_row_check
                );
            }
        }
    }
}

/// The check re-solves only what it must: a model whose rows are all of one magnitude is never
/// re-solved, and on the wide-spread seed whose unscaled vertex was wrong it is.
#[test]
fn the_check_fires_only_on_a_vertex_it_cannot_certify() {
    for seed in 1..=6u64 {
        for driver in [Driver::Primal, Driver::Dual] {
            let s = solve(
                &packing_lp(seed, 40, 60, 0),
                &unscaled(driver, PresolveMode::Off),
            );
            assert_eq!(s.status, Status::Optimal);
            assert!(
                !s.rescaled_after_row_check,
                "seed {seed} {driver:?} at one magnitude"
            );
        }
    }
    let s = solve(
        &packing_lp(2, 40, 60, 9),
        &unscaled(Driver::Dual, PresolveMode::Off),
    );
    assert!(
        s.rescaled_after_row_check,
        "the vertex 13.821 must be read again"
    );
}

/// The CLI composes its own scaled solve, and reads the same check: the wide-spread seed written
/// as MPS and solved by `einheit lp` with scaling off returns the optimum on both drivers.
#[test]
fn the_cli_reads_the_check_too() {
    let reference = solve(&packing_lp(2, 40, 60, 0), &Options::default());
    let path = std::env::temp_dir().join(format!(
        "einheit-row-scaled-check-{}.mps",
        std::process::id()
    ));
    std::fs::write(&path, write_mps(&packing_lp(2, 40, 60, 9))).unwrap();
    for method in ["dual", "primal"] {
        let out = Command::new(env!("CARGO_BIN_EXE_einheit"))
            .arg("lp")
            .arg(&path)
            .args(["--set", "lp.simplex.scaling.enabled=false"])
            .args(["--set", "lp.simplex.presolve.mode=off"])
            .args(["--set", &format!("lp.simplex.method.use={method}")])
            .output()
            .expect("the einheit binary runs");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{method}: {stdout}");
        let objective: f64 = stdout
            .lines()
            .find_map(|l| l.strip_prefix("Objective value: "))
            .unwrap_or_else(|| panic!("{method}: no objective line in\n{stdout}"))
            .trim()
            .parse()
            .expect("the objective parses");
        let rel = (objective - reference.objective).abs() / (1.0 + reference.objective.abs());
        assert!(
            rel <= 1e-6,
            "{method}: objective {objective} against the optimum {}",
            reference.objective
        );
    }
    let _ = std::fs::remove_file(&path);
}
