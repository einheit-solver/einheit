//! Re-solve an LP after changing a column's bounds: Netlib's `adlittle` solved once, then re-solved
//! with its largest column capped at half its value, warm from the first solve's basis and cold
//! from scratch.
//!
//! The docs site's guide "Re-solve an LP after changing it" renders this file and the output it
//! prints.
//!
//! ```text
//! cargo run -p einheit --example lp_resolve
//! ```

use einheit::lp::Driver;
use einheit::lp::simplex::{Options, PresolveMode, WarmStart, reoptimize, solve};

fn main() {
    let lp = einheit::model::parse_mps(include_str!("../tests/fixtures/adlittle.mps"))
        .expect("the model is well formed");

    // A warm start enters through the dual simplex, and its basis must describe the model as given:
    // the first solve runs without presolve, which would solve a smaller model.
    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    };

    let first = solve(&lp, &opts);
    println!(
        "first solve       status={} objective={:.4} iterations={}",
        first.status.as_str(),
        first.objective,
        first.iters
    );

    // The change: the column with the largest value may take at most half of it. Bounds are
    // absolute: (column, lower, upper).
    let (col, value) = first
        .x
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("the model has columns");
    let change = [(col, lp.col_lower[col], value / 2.0)];
    println!(
        "change            {} <= {:.4}",
        lp.col_names[col],
        value / 2.0
    );

    // Warm: start from the first solve's basis.
    let warm = reoptimize(
        &lp,
        &WarmStart {
            basis: &first.var_status,
            bound_changes: &change,
        },
        &opts,
    );
    println!(
        "warm re-solve     status={} objective={:.4} iterations={}",
        warm.status.as_str(),
        warm.objective,
        warm.iters
    );

    // Cold: the same change written into a copy of the model, solved from scratch.
    let mut changed = lp.clone();
    changed.col_upper[col] = value / 2.0;
    let cold = solve(&changed, &opts);
    println!(
        "cold re-solve     status={} objective={:.4} iterations={}",
        cold.status.as_str(),
        cold.objective,
        cold.iters
    );

    // Both re-solves reach the same optimum.
    assert!((warm.objective - cold.objective).abs() <= 1e-9 * cold.objective.abs().max(1.0));
}
