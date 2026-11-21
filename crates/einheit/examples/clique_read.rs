//! Read what the clique table holds on a real instance, and whether any of its cliques is violated
//! at the root point.
//!
//! The model is prepared as the search prepares it: the MIP-mode presolve, root propagation, and,
//! with `--probing-passes P`, probing at that budget. Then the clique table is built unmerged and
//! merged, and at two points — the root LP's, and the one the root cut loop ends at without clique
//! or zero-half cuts — it reports how many table cliques are violated, what the clique separator
//! finds, and the exact search's heaviest clique of the fractional literals' conflict graph. When
//! that search completes over every fractional literal with a heaviest clique of value at most 1, no
//! clique of fractional literals is violated at that point, whatever the separator; a clique with
//! a literal at 1 is violated exactly when it holds a positive neighbour of it, which
//! `one_pairs` counts.
//!
//! On the merged table it also counts what a presolve could read off the graph: pairs of
//! representatives adjacent together with their complements (`u + v = 1`, so `v` is the
//! complement of `u`) that the table's own classes left, and literals adjacent to both literals
//! of some column (always 0). The table's classes of equivalent literals are `equivalent`.
//!
//! ```text
//! cargo run --release -p einheit --example clique_read -- <instance.mps> \
//!     [--probing-passes P] [--nodes N]
//! ```
//!
//! Prints one `key=value` line per fact.

use einheit::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit::lp::{Driver, Model, Options, PresolveMode, Solution, Status, solve};
use einheit::mip::clique::CliqueTable;
use einheit::mip::cuts::clique::{EXACT_VERTICES, max_weight_clique, separate_clique};
use einheit::mip::cuts::zerohalf::{separate_zero_half, zero_half_read};
use einheit::mip::cuts::{RootCutParams, RowView as CutRows, root_cut_loop};
use einheit::mip::probing::{ProbeBudget, ProbeReport, probe_conflicts};
use einheit::mip::propagate::{Propagator, RowView, Tolerances};
use einheit::model::mps;
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut path = None;
    let mut passes: Option<f64> = None;
    let mut nodes = 1_000_000u64;
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--probing-passes" => passes = it.next().and_then(|v| v.parse().ok()),
            "--nodes" => {
                if let Some(v) = it.next().and_then(|v| v.parse().ok()) {
                    nodes = v;
                }
            }
            _ => path = Some(a.clone()),
        }
    }
    let Some(path) = path else {
        eprintln!("usage: clique_read <instance.mps> [--probing-passes P] [--nodes N]");
        return ExitCode::FAILURE;
    };
    let text = std::fs::read_to_string(&path).expect("read the instance");
    let lp = mps::parse_mps(&text).expect("parse the instance");
    let tol = Tolerances {
        feas: 1e-6,
        int: 1e-6,
    };
    let presolved = DefaultPresolve::shipped()
        .mip_mode(tol.int, tol.feas)
        .presolve(&lp);
    if presolved.status == PresolveStatus::Infeasible {
        println!("presolve=infeasible");
        return ExitCode::SUCCESS;
    }
    let mut model = presolved.model;
    println!(
        "model.rows={} model.cols={}",
        model.num_rows(),
        model.num_cols()
    );
    // Root propagation, as the search runs it before the root LP.
    {
        let rows = RowView::new(&model);
        let mut prop = Propagator::new(&model, &rows);
        prop.load(&[]);
        prop.seed_all_rows();
        if prop
            .propagate(&model, tol, 10 * rows.nnz() as u64 + 1_000)
            .is_err()
        {
            println!("propagation=infeasible");
            return ExitCode::SUCCESS;
        }
        let mut trail = Vec::new();
        prop.own_tightenings(&mut trail);
        println!("propagation.tightened={}", trail.len());
        for (j, lo, hi) in trail {
            model.col_lower[j] = lo;
            model.col_upper[j] = hi;
        }
    }
    let mut conflicts: Vec<(u32, u32)> = Vec::new();
    if let Some(p) = passes {
        let budget = ProbeBudget {
            total_passes: p,
            ..ProbeBudget::default()
        };
        let mut report = ProbeReport::OFF;
        match probe_conflicts(&model, tol, &budget, &mut report, &mut conflicts) {
            Ok(Some(m)) => model = m,
            Ok(None) => {}
            Err(_) => {
                println!("probing=infeasible");
                return ExitCode::SUCCESS;
            }
        }
        println!(
            "probing.probed={} probing.fixed={} probing.tightened={} probing.conflicts={}",
            report.probed,
            report.fixed,
            report.tightened,
            conflicts.len()
        );
    }

    // The rows' table, unmerged and merged, and with probing's conflicts when it probed.
    let mut tables = vec![(false, false), (true, false)];
    if passes.is_some() {
        tables.push((true, true));
    }
    for &(merge, with) in &tables {
        let t = CliqueTable::with_conflicts(&model, merge, if with { &conflicts } else { &[] });
        let s = t.stats();
        let mut sizes = [0usize; 5];
        for c in 0..t.len() {
            let k = t.clique(c).len();
            sizes[match k {
                2 => 0,
                3 => 1,
                4..=7 => 2,
                8..=15 => 3,
                _ => 4,
            }] += 1;
        }
        println!(
            "table.merged={merge} conflicts={} equivalent={} cliques={} row_cliques={} extended={} \
             dominated={} entries={} \
             largest={} sizes(2/3/4-7/8-15/16+)={sizes:?} secs={:.4}",
            s.conflicts,
            s.equivalent,
            s.cliques,
            s.row_cliques,
            s.extended,
            s.dominated,
            s.entries,
            s.largest,
            s.secs
        );
    }
    let table = CliqueTable::with_conflicts(&model, true, &conflicts);
    graph_facts(&table);

    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let root = solve(&model, &opts);
    if root.status != Status::Optimal {
        println!("root.status={:?}", root.status);
        return ExitCode::SUCCESS;
    }
    println!("root.lp_bound={}", root.objective);
    read_point("root", &model, &table, &root.x, nodes);
    let run = root_cut_loop(
        &model,
        &root,
        &opts,
        &RootCutParams {
            aggregation: true,
            ..RootCutParams::default()
        },
        None,
        0.0,
    );
    println!(
        "loop.bound={} loop.rounds={} loop.cuts={} loop.stop={}",
        run.bound_after,
        run.rounds,
        run.pool.len(),
        run.stop.as_str()
    );
    let x: &Solution = match &run.relaxation {
        Some((_, sol)) => sol,
        None => &root,
    };
    read_point("loop", &model, &table, &x.x, nodes);
    ExitCode::SUCCESS
}

/// What the table, the separator and the exact search find at the point `x`.
fn read_point(tag: &str, model: &Model, table: &CliqueTable, x: &[f64], nodes: u64) {
    let n = model.num_cols();
    let x = &x[..n];
    let fractional = (0..n)
        .filter(|&j| einheit::mip::clique::is_binary(model, j) && x[j] > 1e-6 && x[j] < 1.0 - 1e-6)
        .count();
    // Each representative at its class's largest member, as the separator reads the point.
    let (values, _) = table.literal_values(x);
    let val = |l: u32| values[l as usize];
    let (mut violated, mut heaviest) = (0usize, 0.0f64);
    for c in 0..table.len() {
        let w: f64 = table.clique(c).iter().map(|&l| val(l)).sum();
        heaviest = heaviest.max(w);
        if w > 1.0 + 1e-6 {
            violated += 1;
        }
    }
    // Literals at 1 with a positive neighbour: each such pair is a violated clique.
    let mut one_pairs = 0usize;
    for u in 0..table.literals() as u32 {
        if val(u) < 1.0 - 1e-6 {
            continue;
        }
        let positive = table.cliques_of(u).iter().any(|&c| {
            table
                .clique(c as usize)
                .iter()
                .any(|&v| v != u && val(v) > 1e-6)
        });
        one_pairs += usize::from(positive);
    }
    let started = Instant::now();
    let cuts = separate_clique(table, x, 1e-4, 50, None);
    let sep_secs = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let exact = max_weight_clique(table, &values, 0.0, nodes, EXACT_VERTICES, 1_000);
    let exact_secs = started.elapsed().as_secs_f64();
    // Zero-half on the model's rows at the same point: what its preprocessing leaves, and the
    // cuts it derives with no efficacy floor and with the loop's.
    let rows = CutRows::new(model);
    let zh = zero_half_read(model, &rows, x);
    let zh_any = separate_zero_half(model, &rows, x, 0.0, 1_000, None).len();
    let zh_cuts = separate_zero_half(model, &rows, x, 1e-4, 50, None).len();
    println!(
        "{tag}.zerohalf_sides={} {tag}.zerohalf_odd_sides={} {tag}.zerohalf_odd_columns={} \
         {tag}.zerohalf_cuts_any={zh_any} {tag}.zerohalf_cuts={zh_cuts}",
        zh.sides, zh.odd_sides, zh.odd_columns
    );
    println!(
        "{tag}.fractional_binaries={fractional} {tag}.one_pairs={one_pairs} {tag}.table_violated={violated} \
         {tag}.table_heaviest={heaviest:.6} {tag}.separator_cuts={} {tag}.separator_secs={sep_secs:.4} \
         {tag}.exact_weight={:.6} {tag}.exact_size={} {tag}.exact_violated={} \
         {tag}.exact_vertices={} {tag}.exact_all_vertices={} {tag}.exact_nodes={} \
         {tag}.exact_complete={} {tag}.exact_secs={:.4}",
        cuts.len(),
        exact.weight,
        exact.best.len(),
        exact.violated.len(),
        exact.vertices,
        exact.all_vertices,
        exact.nodes,
        exact.complete,
        exact_secs
    );
}

/// Pairs of literals the graph proves complementary, and literals it proves 0.
fn graph_facts(table: &CliqueTable) {
    let literals = table.literals();
    let mut mark = vec![u32::MAX; literals];
    let mut complementary: std::collections::HashSet<(u32, u32)> = Default::default();
    let mut zero = 0usize;
    for u in 0..literals as u32 {
        // u's neighbours, marked with u.
        for &c in table.cliques_of(u) {
            for &v in table.clique(c as usize) {
                if v != u {
                    mark[v as usize] = u;
                }
            }
        }
        let mut is_zero = false;
        for &c in table.cliques_of(u) {
            for &v in table.clique(c as usize) {
                if v == u {
                    continue;
                }
                is_zero |= mark[(v ^ 1) as usize] == u;
                if u < v && table.adjacent(u ^ 1, v ^ 1) {
                    complementary.insert((u, v));
                }
            }
        }
        zero += usize::from(is_zero);
    }
    println!(
        "graph.complementary_pairs={} graph.zero_literals={zero}",
        complementary.len()
    );
}
