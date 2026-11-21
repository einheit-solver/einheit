//! **Presolve reduction footprint.** Runs the shipped presolve once on an MPS file and prints what
//! it removed: rows, columns and nonzeros before and after, the integer columns before and after,
//! the per-rule counts, the fixpoint passes and the presolve wall.
//!
//! Usage: `cargo run --release --example presolve_footprint -- <instance.mps> [--mip INT_TOL]
//! [--feas FEAS_TOL] [--no-absorb] [--write OUT.mps]`
//!
//! `--no-absorb` turns the zero-cost slack absorption off; `--write` writes the reduced model.
//!
//! `--mip INT_TOL` runs the MIP mode (`DefaultPresolve::mip_mode`): the reduction that preserves
//! the integer solutions, with `INT_TOL` the integrality tolerance and `FEAS_TOL` (default `1e-6`)
//! the feasibility tolerance. Without it the model's integer markers are read but the LP presolve
//! runs, as it does for an LP-relaxation solve.
//!
//! Pure measurement tooling, not part of the solver. Prints one `key=value` line to stdout.

use std::time::Instant;

use einheit::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit::model::mps;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: presolve_footprint <instance.mps> [--mip INT_TOL]");
    let mut mip: Option<f64> = None;
    let mut feas = 1e-6;
    let mut absorb = true;
    let mut write: Option<String> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--mip" => {
                let v = args.next().expect("--mip needs an integrality tolerance");
                mip = Some(v.parse().expect("--mip takes a number"));
            }
            "--feas" => {
                let v = args.next().expect("--feas needs a feasibility tolerance");
                feas = v.parse().expect("--feas takes a number");
            }
            "--no-absorb" => absorb = false,
            "--write" => write = Some(args.next().expect("--write needs a path")),
            other => panic!("unknown argument {other:?}"),
        }
    }
    let text = std::fs::read_to_string(&path).expect("read the instance");
    let lp = mps::parse_mps_with(&text, mps::MpsFormat::Auto).expect("parse the instance");
    let presolver = match mip {
        Some(tol) => DefaultPresolve::shipped().mip_mode(tol, feas),
        None => DefaultPresolve::shipped(),
    }
    .absorb_slack_cols(absorb);
    let ints = |m: &einheit::lp::Model| (0..m.num_cols()).filter(|&j| m.is_integer(j)).count();
    let start = Instant::now();
    let res = presolver.presolve(&lp);
    let secs = start.elapsed().as_secs_f64();
    let mode = mip.map_or_else(|| "lp".to_string(), |t| format!("mip:{t}"));
    if res.status == PresolveStatus::Infeasible {
        println!("instance={path} mode={mode} status=infeasible secs={secs:.4}");
        return;
    }
    if let Some(out) = &write {
        std::fs::write(out, mps::write_mps(&res.model)).expect("write the reduced model");
    }
    let s = res.stats(&lp);
    println!(
        "instance={path} mode={mode} status=reduced secs={secs:.4} rows={}>{} cols={}>{} \
         nnz={}>{} ints={}>{} fixed={} subst={} merged={} absorbed={} dominated={} pinned={} \
         probed={} twins={} single={} cancel={} lockpin={} implied={} pairs={} passes={}",
        s.rows_before,
        s.rows_after,
        s.cols_before,
        s.cols_after,
        s.nnz_before,
        s.nnz_after,
        ints(&lp),
        ints(&res.model),
        s.fixed_columns,
        res.reductions.substituted_columns(),
        s.merged_columns,
        s.absorbed_columns,
        s.dominated_columns,
        s.pinned_rows,
        s.probed_columns,
        s.dominated_twins,
        s.equation_singletons,
        s.cancelled_rows,
        s.lock_pinned_rows,
        s.implied_rows,
        s.dominated_pairs,
        s.passes,
    );
}
