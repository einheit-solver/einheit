//! Feasibility jump from given start points on one model: whether a point another method produced
//! (one value per column, one per line, in the model's column order) is repaired into a feasible
//! one.
//!
//! `cargo run --release -p einheit --example fj_from_start -- <model.mps> <passes> <start-files>`
//! prints one line per start: the rows it violates, then the jump's stop, moves, the fewest rows
//! left violated, the time, whether the point verifies, and its objective in the model's sense.
use einheit::mip::fj::{SEED, feasibility_jump_from};
use einheit::mip::propagate::RowView;
use einheit::model::mps;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("an MPS path");
    let passes: f64 = args
        .next()
        .expect("a pass budget")
        .parse()
        .expect("a pass budget");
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
    for start_path in args {
        let start: Vec<f64> = std::fs::read_to_string(&start_path)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse().expect("a number per line"))
            .collect();
        assert_eq!(
            start.len(),
            lp.num_cols(),
            "{start_path}: one value per column"
        );
        let t = Instant::now();
        let out = feasibility_jump_from(&lp, &rows, 1e-6, SEED, passes, start, &|| false);
        let ok = out
            .point
            .as_ref()
            .is_some_and(|x| einheit::mip::incumbent::verify(&lp, x, 1e-6, 1e-6).is_some());
        let objective = out.point.as_ref().map_or(f64::NAN, |x| {
            lp.obj.iter().zip(x).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset
        });
        println!(
            "{start_path}: {:?} moves {} fewest violated {} secs {:.2} verified {ok} objective {objective}",
            out.stop,
            out.moves,
            out.fewest_violated,
            t.elapsed().as_secs_f64()
        );
    }
}
