//! **/warm-vs-cold node probe.** Drive a synthetic branching chain on a real instance and
//! measure the [`reoptimize`] warm path against a cold re-solve of the identical node bounds — the
//! acceptance measurement of the LP↔B&B contract ("warm reopt measurably faster than a cold resolve
//! on a MIPLIB-easy node") and the honest per-node observables that go with it (iters, phase-1 skip,
//! singular repairs).
//!
//! Chain construction mimics a plunge: solve the root, pick the most-fractional structural (by
//! distance to the nearest integer; ties → lowest index), branch **down** (`x_j ≤ ⌊v⌋`; up if the
//! floor child is infeasible), warm-start the child from the parent's statement, repeat to `depth`.
//! Every node is cross-checked **same-optimum** against its cold arm — a mismatch aborts loudly.
//!
//! Usage: `cargo run --release --example reopt_probe -- <instance.mps> [depth]`
//!
//! Pure measurement tooling — not part of the solver. Prints a machine-readable block to stdout.

use std::time::Instant;

use einheit::lp::{Driver, Model, Options, Solution, Status, WarmStart, reoptimize, solve};
use einheit::model::mps;

fn dual_opts() -> Options {
    Options {
        driver: Driver::Dual,
        ..Options::default()
    }
}

/// Most-fractional structural variable of `sol`, or `None` when the point is integral (on the
/// probe's synthetic definition: every structural is treated as integer-constrained).
fn most_fractional(sol: &Solution) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64, f64)> = None; // (j, value, distance)
    for (j, &v) in sol.x.iter().enumerate() {
        let dist = (v - v.round()).abs();
        if dist > 1e-6 && best.is_none_or(|(_, _, d)| dist > d) {
            best = Some((j, v, dist));
        }
    }
    best.map(|(j, v, _)| (j, v))
}

fn cold_with_bounds(lp: &Model, bounds: &[(usize, f64, f64)], opts: &Options) -> Solution {
    let mut node = lp.clone();
    for &(j, lo, hi) in bounds {
        node.col_lower[j] = lo;
        node.col_upper[j] = hi;
    }
    solve(&node, opts)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: reopt_probe <instance.mps> [depth]");
    let depth: usize = args.next().map_or(8, |d| d.parse().expect("depth"));

    let text = std::fs::read_to_string(&path).expect("read instance");
    let lp = mps::parse_mps(&text).expect("parse MPS");
    let opts = dual_opts();

    let t0 = Instant::now();
    let root = solve(&lp, &opts);
    let root_wall = t0.elapsed().as_secs_f64();
    assert_eq!(root.status, Status::Optimal, "root relaxation must solve");
    println!(
        "reopt-probe: root status=optimal obj={:.10e} iters={} wall_s={:.6}",
        root.objective, root.iters, root_wall
    );

    let mut parent = root;
    let mut bounds: Vec<(usize, f64, f64)> = Vec::new();
    let (mut warm_wall, mut cold_wall) = (0.0f64, 0.0f64);
    let (mut warm_iters, mut cold_iters) = (0u64, 0u64);
    let mut nodes = 0usize;

    for level in 0..depth {
        let Some((j, v)) = most_fractional(&parent) else {
            println!("reopt-probe: chain integral at level {level} — stopping");
            break;
        };
        // Branch down; if the floor child is infeasible, take the up child instead (keeps the
        // chain alive — both directions exercise the same warm machinery). The node's CURRENT box
        // for x_j is its accumulated override when one exists (bounds are absolute, so a fresh
        // branch replaces it and must not resurrect the root box).
        let (lo0, hi0) = bounds
            .iter()
            .find(|&&(k, _, _)| k == j)
            .map_or((lp.col_lower[j], lp.col_upper[j]), |&(_, lo, hi)| (lo, hi));
        let down = (j, lo0, v.floor());
        let up = (j, v.ceil(), hi0);
        for (attempt, b) in [down, up].into_iter().enumerate() {
            let mut node_bounds = bounds.clone();
            node_bounds.retain(|&(k, _, _)| k != j);
            node_bounds.push(b);

            let t = Instant::now();
            let warm_sol = reoptimize(
                &lp,
                &WarmStart {
                    basis: &parent.var_status,
                    bound_changes: &node_bounds,
                },
                &opts,
            );
            let w = t.elapsed().as_secs_f64();

            let t = Instant::now();
            let cold_sol = cold_with_bounds(&lp, &node_bounds, &opts);
            let c = t.elapsed().as_secs_f64();

            assert_eq!(
                warm_sol.status, cold_sol.status,
                "status mismatch at level {level} on x{j}"
            );
            if warm_sol.status == Status::Optimal {
                let denom = 1.0 + cold_sol.objective.abs();
                assert!(
                    ((warm_sol.objective - cold_sol.objective) / denom).abs() < 1e-8,
                    "objective mismatch at level {level}: warm {} vs cold {}",
                    warm_sol.objective,
                    cold_sol.objective
                );
                nodes += 1;
                warm_wall += w;
                cold_wall += c;
                warm_iters += warm_sol.iters;
                cold_iters += cold_sol.iters;
                println!(
                    "reopt-probe: node level={level} branch=x{j}{} warm_iters={} cold_iters={} \
                     warm_s={:.6} cold_s={:.6} phase1_skip={} singular_repairs={}",
                    if attempt == 0 { "-down" } else { "-up" },
                    warm_sol.iters,
                    cold_sol.iters,
                    w,
                    c,
                    (warm_sol.phases.phase1.iters == 0 && warm_sol.phases.primal2.iters == 0),
                    warm_sol.singular_repairs,
                );
                bounds = node_bounds;
                parent = warm_sol;
                break;
            }
            if attempt == 1 {
                println!("reopt-probe: both children infeasible at level {level} — stopping");
                return summary(nodes, warm_iters, cold_iters, warm_wall, cold_wall);
            }
        }
    }
    summary(nodes, warm_iters, cold_iters, warm_wall, cold_wall);
}

fn summary(nodes: usize, warm_iters: u64, cold_iters: u64, warm_wall: f64, cold_wall: f64) {
    println!(
        "reopt-probe: SUMMARY nodes={nodes} warm_iters={warm_iters} cold_iters={cold_iters} \
         warm_wall_s={warm_wall:.6} cold_wall_s={cold_wall:.6} wall_ratio={:.3}",
        if cold_wall > 0.0 {
            warm_wall / cold_wall
        } else {
            f64::NAN
        }
    );
}
