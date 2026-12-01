//! A 0-1 knapsack solved with `einheit::solve`: pack the most value into a 13 kg backpack.
//!
//! The docs site's MILP Rust page renders this file and the output it prints.
//!
//! ```text
//! cargo run -p einheit --example mip_knapsack
//! ```

use einheit::ModelBuilder;
use einheit::lp::{Sense, VarType};
use einheit::{Options, Status};

fn main() {
    // (name, value, weight in kg)
    let items = [
        ("tent", 12.0, 5.0),
        ("stove", 9.0, 4.0),
        ("lantern", 7.0, 3.0),
        ("rope", 4.0, 2.0),
        ("camera", 15.0, 7.0),
        ("books", 6.0, 3.0),
    ];

    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let take: Vec<_> = items
        .iter()
        .map(|&(name, value, _)| b.add_var(name, value, 0.0, 1.0))
        .collect();
    let weight: Vec<_> = take
        .iter()
        .zip(&items)
        .map(|(&v, &(_, _, w))| (v, w))
        .collect();
    b.add_constraint("capacity", &weight, f64::NEG_INFINITY, 13.0);
    let mut lp = b.build().expect("the model is well formed");
    // Every column is a yes-or-no decision.
    lp.col_type = vec![VarType::Binary; items.len()];

    let mut opts = Options::default();
    // One racer, so the node count printed below is the same on every run.
    opts.mip.workers = Some(1);
    // The model has integer columns, so this is branch and bound with the components the
    // `einheit` command runs by default.
    let sol = einheit::solve_with(&lp, &opts);

    assert_eq!(sol.status(), Status::Optimal);
    assert!((sol.objective() - 29.0).abs() < 1e-6);
    let search = sol.mip().expect("the model has integer columns");

    println!("status     {}", sol.status().as_str());
    println!("objective  {}", sol.objective());
    println!("dual bound {}", search.dual_bound);
    println!("gap        {}", search.gap);
    println!("nodes      {}", search.nodes);
    for (&(name, _, _), x) in items.iter().zip(sol.x()) {
        if *x > 0.5 {
            println!("pack       {name}");
        }
    }
}
