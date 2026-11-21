//! Check the root cut loop's pool against a known feasible point of a real instance.
//!
//! A cut that removes an integer-feasible point is a wrong answer waiting to happen, and the
//! random batteries in `tests/it/root_cuts.rs` only see the model shapes their generator draws. This
//! runs the loop on a real instance and evaluates every pooled cut at a point known to be
//! feasible — any solver's solution file (`name value` per line; absent names are 0) — so a real
//! model's structure is in the check.
//!
//! ```text
//! cargo run --release -p einheit --example root_cut_validity -- <instance.mps> <point.sol> \
//!     [--reference] [--pool-nnz-share S] [--aggregation] [--aggregation-rules nearest|signed]
//!     [--max-rounds N] [--tailoff F] [--incumbent Z|point] [--rcf-passes K] [--clique]
//!     [--zero-half] [--per-round N] [--probing-passes P]
//! ```
//!
//! `--clique` adds clique cuts over the model's clique table, `--zero-half` zero-half cuts, and
//! `--per-round N` sets the most cuts a round adds. `--probing-passes P` probes the model first at
//! that budget: the loop then runs on the probed bounds, the clique table takes probing's
//! conflicts, and `point.outside_probed_box` counts the point's columns outside the probed bounds,
//! which must be none for a feasible point.
//!
//! `--reference` derives GMI cuts in rational arithmetic instead of the loop's dyadic arithmetic;
//! the two must give the same pool, bit for bit, which `pool.fingerprint` shows (a hash over every
//! pooled cut's columns, coefficient bits and right-hand side bits). `--pool-nnz-share` sets the
//! pool's nonzero budget (`inf` lifts it). `--aggregation` adds the aggregated c-MIR separator,
//! and `--aggregation-rules` sets how it complements and eliminates continuous columns.
//! `--max-rounds` sets the round cap, and `--tailoff` the relative bound gain below which the loop
//! stops (`0` never stops on it). The loop runs without a deadline, so the pool depends on the
//! model alone. Prints one `key=value` line per fact; `violated=0` is the verdict.
//!
//! `--incumbent Z` (or `--incumbent point`, the point's own objective) reads what an incumbent of
//! objective `Z` does to the root before and between loops: `--rcf-passes K` passes (default 3),
//! each fixing by reduced cost against `Z` from the last relaxation's duals (the root LP's, then
//! the loop's), propagating those bounds through the rows, re-solving the tightened model and
//! running the loop on it. A pass prints its fixings, its bounds and how many of the point's
//! columns fall outside the box: none may when the point is better than `Z`, and then every cut
//! must hold at it too.

use einheit::lp::{
    Driver, Model, Options, PresolveMode, Sense, Solution, Status, fnv1a_f64s, solve,
};
use einheit::mip::PruneRule;
use einheit::mip::clique::CliqueTable;
use einheit::mip::cuts::{AggregationRules, Derivation, RootCutParams, root_cut_loop};
use einheit::mip::probing::{ProbeBudget, ProbeReport, probe_conflicts};
use einheit::mip::propagate::{Propagator, RowView, Tolerances};
use einheit::mip::redcost::Certificate;
use einheit::model::mps;
use std::collections::HashMap;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut params = RootCutParams::default();
    let mut positional = Vec::new();
    let mut incumbent: Option<String> = None;
    let mut rcf_passes = 3u32;
    let (mut clique, mut probing_passes): (bool, Option<f64>) = (false, None);
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--reference" => params.derivation = Derivation::Rational,
            "--aggregation" => params.aggregation = true,
            "--aggregation-rules" => {
                params.aggregation_rules = match it.next().map(String::as_str) {
                    Some("nearest") => AggregationRules::Nearest,
                    Some("signed") => AggregationRules::Signed,
                    _ => {
                        eprintln!("--aggregation-rules needs nearest or signed");
                        return ExitCode::FAILURE;
                    }
                };
            }
            "--max-rounds" => {
                let Some(v) = it.next().and_then(|v| v.parse::<u32>().ok()) else {
                    eprintln!("--max-rounds needs a count");
                    return ExitCode::FAILURE;
                };
                params.max_rounds = v;
            }
            "--tailoff" => {
                let Some(v) = it.next().and_then(|v| v.parse::<f64>().ok()) else {
                    eprintln!("--tailoff needs a number");
                    return ExitCode::FAILURE;
                };
                params.tailoff = v;
            }
            "--incumbent" => incumbent = it.next().cloned(),
            "--rcf-passes" => {
                let Some(v) = it.next().and_then(|v| v.parse::<u32>().ok()) else {
                    eprintln!("--rcf-passes needs a count");
                    return ExitCode::FAILURE;
                };
                rcf_passes = v;
            }
            "--pool-nnz-share" => {
                let Some(v) = it.next().and_then(|v| v.parse::<f64>().ok()) else {
                    eprintln!("--pool-nnz-share needs a number");
                    return ExitCode::FAILURE;
                };
                params.pool_nnz_share = v;
            }
            "--clique" => clique = true,
            "--zero-half" => params.zero_half = true,
            "--per-round" => {
                let Some(v) = it.next().and_then(|v| v.parse::<usize>().ok()) else {
                    eprintln!("--per-round needs a count");
                    return ExitCode::FAILURE;
                };
                params.manager.max_per_round = v;
            }
            "--probing-passes" => {
                let Some(v) = it.next().and_then(|v| v.parse::<f64>().ok()) else {
                    eprintln!("--probing-passes needs a number");
                    return ExitCode::FAILURE;
                };
                probing_passes = Some(v);
            }
            _ => positional.push(a.clone()),
        }
    }
    if positional.len() != 2 {
        eprintln!(
            "usage: root_cut_validity <instance.mps> <point.sol> [--reference] \
             [--pool-nnz-share S] [--aggregation] [--aggregation-rules nearest|signed] \
             [--max-rounds N] [--tailoff F] [--incumbent Z|point] [--rcf-passes K] [--clique] \
             [--zero-half] [--per-round N] [--probing-passes P]"
        );
        return ExitCode::FAILURE;
    }
    let args = [String::new(), positional[0].clone(), positional[1].clone()];
    let text = std::fs::read_to_string(&args[1]).expect("read the instance");
    let lp = mps::parse_mps(&text).expect("parse the instance");
    let mut value: HashMap<&str, f64> = HashMap::new();
    let sol = std::fs::read_to_string(&args[2]).expect("read the point");
    for line in sol.lines() {
        let mut it = line.split_whitespace();
        if let (Some(name), Some(v)) = (it.next(), it.next())
            && let Ok(v) = v.parse::<f64>()
        {
            value.insert(name, v);
        }
    }
    let x: Vec<f64> = lp
        .col_names
        .iter()
        .map(|n| value.get(n.as_str()).copied().unwrap_or(0.0))
        .collect();

    // The point itself: its objective and how feasible it is on the original model.
    let objective: f64 = lp.obj.iter().zip(&x).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset;
    let mut act = vec![0.0f64; lp.num_rows()];
    for (j, &v) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * v;
        }
    }
    let row_violation = (0..lp.num_rows())
        .map(|i| (lp.row_lower[i] - act[i]).max(act[i] - lp.row_upper[i]))
        .fold(0.0f64, f64::max);
    println!("point.objective={objective}");
    println!("point.row_violation={row_violation:e}");

    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    // Probing first, when asked: its bounds hold at every feasible point, and its conflicts join
    // the clique table.
    let mut conflicts = Vec::new();
    let lp = match probing_passes {
        Some(p) => {
            let tol = einheit::mip::propagate::Tolerances {
                feas: 1e-6,
                int: 1e-6,
            };
            let budget = ProbeBudget {
                total_passes: p,
                ..ProbeBudget::default()
            };
            let mut report = ProbeReport::OFF;
            let probed = match probe_conflicts(&lp, tol, &budget, &mut report, &mut conflicts) {
                Ok(m) => m.unwrap_or_else(|| lp.clone()),
                Err(_) => {
                    println!("probing=infeasible");
                    return ExitCode::SUCCESS;
                }
            };
            let outside = (0..lp.num_cols())
                .filter(|&j| x[j] < probed.col_lower[j] - 1e-6 || x[j] > probed.col_upper[j] + 1e-6)
                .count();
            println!(
                "probing.fixed={} probing.conflicts={} point.outside_probed_box={outside}",
                report.fixed,
                conflicts.len()
            );
            probed
        }
        None => lp,
    };
    let table = clique.then(|| CliqueTable::with_conflicts(&lp, true, &conflicts));
    if let Some(t) = &table {
        let s = t.stats();
        println!(
            "table.cliques={} table.equivalent={} table.conflicts={}",
            s.cliques, s.equivalent, s.conflicts
        );
        // The point satisfies every clique of the table, and its classes' members agree.
        let literals = t.literals() as u32;
        let at = |l: u32| einheit::mip::clique::value(&x, l);
        let classes_broken = (0..literals)
            .filter(|&l| (at(l) - at(t.representative(l))).abs() > 1e-6)
            .count();
        let cliques_broken = (0..t.len())
            .filter(|&c| t.clique(c).iter().map(|&l| at(l)).sum::<f64>() > 1.0 + 1e-6)
            .count();
        println!("point.classes_broken={classes_broken} point.cliques_broken={cliques_broken}");
    }
    params.cliques = table.as_ref();
    let root = solve(&lp, &opts);
    if root.status != Status::Optimal {
        println!("root.status={:?}", root.status);
        return ExitCode::SUCCESS;
    }
    if let Some(z) = incumbent {
        let z = if z == "point" {
            objective
        } else if let Ok(z) = z.parse::<f64>() {
            z
        } else {
            eprintln!("--incumbent needs an objective value or `point`");
            return ExitCode::FAILURE;
        };
        incumbent_read(&lp, &x, &root, &opts, &params, z, rcf_passes);
        return ExitCode::SUCCESS;
    }
    let run = root_cut_loop(&lp, &root, &opts, &params, None, 0.0);
    println!("model.nnz={}", lp.nnz());
    println!("root.lp_bound={}", run.bound_before);
    println!("root.cut_bound={}", run.bound_after);
    println!("pool.cuts={}", run.pool.len());
    println!("pool.gmi={}", run.pool_gmi);
    println!("pool.aggregated={}", run.pool_aggregated);
    println!("pool.clique={}", run.pool_clique);
    println!("pool.zero_half={}", run.pool_zero_half);
    println!("loop.separated={}", run.separated);
    println!("loop.rounds={}", run.rounds);
    println!("loop.secs={}", run.secs);
    println!("loop.stop={}", run.stop.as_str());
    let nnz: usize = run.pool.cuts().iter().map(|c| c.cols.len()).sum();
    println!("pool.nnz={nnz}");
    let mut words: Vec<f64> = Vec::with_capacity(2 * nnz + 2 * run.pool.len());
    for cut in run.pool.cuts() {
        words.push(cut.cols.len() as f64);
        words.extend(cut.cols.iter().map(|&j| j as f64));
        words.extend(&cut.coefs);
        words.push(cut.rhs);
    }
    println!("pool.fingerprint={:016x}", fnv1a_f64s(&words));
    // A cut counts as violated beyond the point's own feasibility noise, scaled by the cut.
    let mut violated = 0usize;
    let mut worst = f64::NEG_INFINITY;
    for cut in run.pool.cuts() {
        let v = cut.violation(&x);
        let scale = cut
            .coefs
            .iter()
            .zip(&cut.cols)
            .map(|(a, &j)| (a * x[j]).abs())
            .fold(cut.rhs.abs(), f64::max)
            .max(1.0);
        worst = worst.max(v / scale);
        if v > 1e-6 * scale {
            violated += 1;
        }
    }
    println!("pool.worst_relative_violation={worst:e}");
    println!("violated={violated}");
    ExitCode::SUCCESS
}

/// The `--incumbent` read: `passes` rounds of reduced-cost fixing against `z`, propagation, a
/// re-solve of the tightened model and the loop on it (see the module docs).
fn incumbent_read(
    lp: &Model,
    x: &[f64],
    root: &Solution,
    opts: &Options,
    params: &RootCutParams,
    z: f64,
    passes: u32,
) {
    let dir = match lp.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    let cutoff = PruneRule::for_model(lp).cutoff(dir * z);
    let tol = Tolerances {
        feas: 1e-6,
        int: 1e-6,
    };
    let rows = RowView::new(lp);
    let mut prop = Propagator::new(lp, &rows);
    let mut cert = Certificate::new();
    let n = lp.num_cols();
    println!("incumbent={z}");
    println!("root.lp_bound={}", root.objective);
    let mut model = lp.clone();
    // The relaxation whose duals the next pass certifies: the root LP's, then each loop's.
    let mut relax: (Model, Solution) = (lp.clone(), root.clone());
    for pass in 0..passes {
        let (rlp, rsol) = &relax;
        if !cert.certify(
            rlp,
            dir,
            &rsol.row_duals,
            &rsol.x,
            prop.lower(),
            prop.upper(),
            opts.optimality_tol,
        ) {
            println!("pass{pass}.certify=refused");
            return;
        }
        let before = prop.nb.tightenings;
        let Ok(columns) = cert.fix(&mut prop.nb, cutoff, tol) else {
            println!("pass{pass}.pruned=true");
            return;
        };
        let by_rcf = prop.nb.tightenings - before;
        let propagated = prop.propagate(lp, tol, u64::MAX);
        println!("pass{pass}.rcf_columns={columns}");
        println!("pass{pass}.rcf_bound_changes={by_rcf}");
        if propagated.is_err() {
            println!("pass{pass}.pruned=true");
            return;
        }
        let (lo, hi) = (prop.lower(), prop.upper());
        let prop_changes = prop.nb.tightenings - before - by_rcf;
        let fixed = (0..n).filter(|&j| lo[j] == hi[j]).count();
        let fixed_int = (0..n)
            .filter(|&j| lo[j] == hi[j] && lp.is_integer(j))
            .count();
        let outside = (0..n)
            .filter(|&j| x[j] < lo[j] - 1e-6 || x[j] > hi[j] + 1e-6)
            .count();
        println!("pass{pass}.prop_bound_changes={prop_changes}");
        println!("pass{pass}.fixed_columns={fixed}");
        println!("pass{pass}.fixed_integer_columns={fixed_int}");
        println!("pass{pass}.point_outside_box={outside}");
        model.col_lower.copy_from_slice(lo);
        model.col_upper.copy_from_slice(hi);
        let sol = solve(&model, opts);
        if sol.status != Status::Optimal {
            println!("pass{pass}.lp_status={:?}", sol.status);
            return;
        }
        println!("pass{pass}.lp_bound={}", sol.objective);
        let run = root_cut_loop(&model, &sol, opts, params, None, 0.0);
        let violated = run
            .pool
            .cuts()
            .iter()
            .filter(|c| c.violation(x) > 1e-6 * c.rhs.abs().max(1.0))
            .count();
        println!("pass{pass}.cut_bound={}", run.bound_after);
        println!("pass{pass}.pool_cuts={}", run.pool.len());
        println!("pass{pass}.rounds={}", run.rounds);
        println!("pass{pass}.stop={}", run.stop.as_str());
        println!("pass{pass}.violated_at_point={violated}");
        relax = run.relaxation.unwrap_or_else(|| (model.clone(), sol));
    }
}
