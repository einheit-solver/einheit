//! Feasibility jump from several seeds on one model: whether a seed portfolio finds a first
//! point where the shipped seed does not.
//!
//! `cargo run --release -p einheit-mip --example fj_seeds -- <model.mps> [seeds] [passes]`
//! prints one line per seed: the stop, the moves, the fewest rows left violated, the time, and
//! whether the point verifies, with its objective in the model's sense.
use einheit::mip::fj::{SEED, feasibility_jump_within};
use einheit::mip::propagate::RowView;
use einheit::model::mps;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("an MPS path");
    let seeds: u64 = args.next().map_or(8, |s| s.parse().expect("a seed count"));
    let passes: f64 = args
        .next()
        .map_or(1024.0, |s| s.parse().expect("a pass budget"));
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
    for k in 0..seeds {
        let seed = SEED ^ k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let t = Instant::now();
        let out = feasibility_jump_within(&lp, &rows, 1e-6, seed, passes, &|| false);
        let ok = out
            .point
            .as_ref()
            .is_some_and(|x| einheit::mip::incumbent::verify(&lp, x, 1e-6, 1e-6).is_some());
        let objective = out.point.as_ref().map_or(f64::NAN, |x| {
            lp.obj.iter().zip(x).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset
        });
        println!(
            "seed {k}: {:?} moves {} fewest violated {} secs {:.2} verified {ok} objective {objective}",
            out.stop,
            out.moves,
            out.fewest_violated,
            t.elapsed().as_secs_f64()
        );
    }
}
