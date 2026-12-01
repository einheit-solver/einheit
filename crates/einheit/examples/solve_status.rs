//! Why a solve stopped: four small models, each ending with a different status, and what each
//! solve reports beside it.
//!
//! The docs site's guide "Why did my solve stop?" renders this file and the output it prints.
//!
//! ```text
//! cargo run -p einheit --example solve_status
//! ```

use einheit::{Options, Status};

/// No point satisfies both rows: `x + y + z` is at most 1, but `x + 2y + 3z >= 4` needs more.
const INFEASIBLE: &str = "\
Minimize
 obj: x + y + z
Subject To
 c1: x + y + z <= 1
 c2: x + 2 y + 3 z >= 4
Bounds
 x <= 1
 y <= 1
 z <= 1
End
";

/// `x` and `y` can grow together without limit, and every unit of either improves the objective.
const UNBOUNDED: &str = "\
Maximize
 obj: x + y
Subject To
 c1: x - y <= 2
End
";

fn main() {
    let knapsack = einheit::parse_lp(include_str!("knapsack.lp")).expect("well formed");
    let infeasible = einheit::parse_lp(INFEASIBLE).expect("well formed");
    let unbounded = einheit::parse_lp(UNBOUNDED).expect("well formed");

    // One racer, so the search takes one path and the output is the same on every run.
    let mut opts = Options::default();
    opts.mip.workers = Some(1);

    // A cap of one simplex iteration on the knapsack's relaxation stops the LP before its optimum.
    let mut capped = opts.clone();
    capped.relax = true;
    capped.lp.max_iters = 1;
    capped.lp.presolve = einheit::lp::PresolveMode::Off;

    let mut node_limit = opts.clone();
    node_limit.mip.node_limit = Some(3);

    for (name, model, o) in [
        ("infeasible", &infeasible, &opts),
        ("unbounded", &unbounded, &opts),
        ("lp, max_iters=1", &knapsack, &capped),
        ("mip, node_limit=3", &knapsack, &node_limit),
    ] {
        let sol = einheit::solve_with(model, o);
        print!("{name:<18} status={:<16}", sol.status().as_str());
        if let Some(lp) = sol.lp() {
            // The LP's own status keeps one value for every stop before a conclusion; its stop
            // reason names which one it was.
            print!(" lp.stop_reason={}", lp.stop_reason.as_str());
        }
        if let Some(search) = sol.mip() {
            print!(
                " objective={} dual_bound={} gap={:.2}",
                sol.objective(),
                search.dual_bound,
                search.gap
            );
        }
        println!();
        // Only `optimal`, `infeasible` and `unbounded` are proofs; every other status is a stop.
        let proof = matches!(
            sol.status(),
            Status::Optimal | Status::Infeasible | Status::Unbounded
        );
        assert_eq!(proof, name == "infeasible" || name == "unbounded");
    }
}
