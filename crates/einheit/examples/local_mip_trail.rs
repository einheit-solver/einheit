//! Local-MIP alone on one model, from every column's bound nearest zero: what the search finds
//! and when, with no LP and no tree beside it.
//!
//! `cargo run --profile dist -p einheit --example local_mip_trail -- <model.mps> [passes] [seeds] [first-passes] [escape-last] [feasible-first] [published]`
//! prints, per seed, one line for each point the search hands over (seconds, objective in the
//! model's sense, whether it verifies) and one line for the search's outcome. The prune rule is
//! the model's with its implied integers, so the target is the next lattice value where the
//! objective has one.
use einheit::mip::local_mip::{Budget, PASSES, SEED, Walk, local_mip};
use einheit::mip::propagate::RowView;
use einheit::mip::prune::PruneRule;
use einheit::model::mps;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("an MPS path");
    let passes: f64 = args
        .next()
        .map_or(PASSES, |s| s.parse().expect("a pass budget"));
    let seeds: u64 = args.next().map_or(1, |s| s.parse().expect("a seed count"));
    let defaults = Budget::default();
    let first_passes: f64 = args.next().map_or(defaults.first_passes, |s| {
        s.parse().expect("a first-point pass budget")
    });
    let escape_last = args.next().is_some_and(|s| s == "1" || s == "true");
    let feasible_first = args.next().is_some_and(|s| s == "1" || s == "true");
    let walk = match args.next().as_deref() {
        Some("1" | "true" | "published") => Walk::Published,
        Some("2" | "by-start") => Walk::ByStart,
        _ => Walk::Default,
    };
    let text = if path.ends_with(".gz") {
        let out = std::process::Command::new("gzip")
            .args(["-dc", &path])
            .output()
            .unwrap();
        String::from_utf8(out.stdout).unwrap()
    } else {
        std::fs::read_to_string(&path).unwrap()
    };
    let lp = mps::parse_mps(&text).unwrap();
    let rows = RowView::new(&lp);
    let rule = PruneRule::with_implied_integers(&lp);
    let start: Vec<f64> = (0..lp.num_cols())
        .map(|j| 0.0f64.max(lp.col_lower[j]).min(lp.col_upper[j]))
        .collect();
    println!(
        "{} rows, {} columns, {} nonzeros, lattice {}",
        lp.num_rows(),
        lp.num_cols(),
        rows.nnz(),
        rule.granularity
    );
    for k in 0..seeds {
        let seed = SEED ^ k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let t = Instant::now();
        let out = local_mip(
            &lp,
            &rows,
            &rule,
            &start,
            1e-6,
            1e-4,
            seed,
            Budget {
                passes,
                first_passes,
                stall_passes: defaults.stall_passes.max(first_passes),
                escape_last,
                feasible_first,
                walk,
            },
            &mut |x| {
                let objective =
                    lp.obj.iter().zip(x).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset;
                let ok = einheit::mip::incumbent::verify(&lp, x, 1e-6, 1e-6).is_some();
                println!(
                    "seed {k}: {:8.3} s objective {objective} verified {ok}",
                    t.elapsed().as_secs_f64()
                );
            },
            &|_| false,
        );
        println!(
            "seed {k}: {:?} after {:.2} s: {} steps, {} moves, {} local optima, {} points, {} visits",
            out.stop,
            t.elapsed().as_secs_f64(),
            out.steps,
            out.moves,
            out.weight_steps,
            out.improvements,
            out.work
        );
    }
}
