//! Limits on a MILP search: the knapsack in `knapsack.lp` solved to optimality, with a node limit,
//! and with a relative gap, and what each solve reports.
//!
//! The docs site's guide "Set a time limit or a gap" renders this file and the output it prints.
//!
//! ```text
//! cargo run -p einheit --example mip_limits
//! ```

use einheit::{Options, Status};

fn main() {
    let lp = einheit::parse_lp(include_str!("knapsack.lp")).expect("the model is well formed");

    let mut base = Options::default();
    // One racer, so the search takes one path and the output is the same on every run. A time
    // limit is set the same way, as `time_limit = Some(seconds)`; its stopping point depends on
    // the machine, so this example does not print one.
    base.mip.workers = Some(1);

    let mut node_limit = base.clone();
    node_limit.mip.node_limit = Some(3);

    let mut gap = base.clone();
    gap.mip.mip_gap = 0.05;

    for (name, opts) in [
        ("none", &base),
        ("node_limit=3", &node_limit),
        ("mip_gap=0.05", &gap),
    ] {
        let sol = einheit::solve_with(&lp, opts);
        let search = sol.mip().expect("the model has integer columns");
        println!(
            "{name:<13} status={:<10} objective={} dual_bound={:.4} gap={:.4} nodes={}",
            sol.status().as_str(),
            sol.objective(),
            search.dual_bound,
            search.gap,
            search.nodes
        );
        // Every status but `optimal` is a stop before the proof: the point is the best found, and
        // the dual bound says how far from optimal it can be.
        if sol.status() == Status::Optimal {
            assert!((sol.objective() - 29.0).abs() < 1e-6);
        }
    }
}
