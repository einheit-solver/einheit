//! The feasibility pump's propagation rounding applied to fractional points another method
//! produced: whether rounding with propagation turns them into feasible points where rounding to
//! nearest does not.
//!
//! `cargo run --release -p einheit --example propagate_round -- <model.mps> <point-files>`
//! reads each file (one value per column, one per line, in the model's column order) and prints
//! one line per file: whether nearest rounding verifies, whether the propagation rounding
//! verifies, and the latter's objective in the model's sense.
use einheit::mip::fp::propagation_round;
use einheit::mip::incumbent::verify;
use einheit::model::mps;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("an MPS path");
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
    for point_path in args {
        let x: Vec<f64> = std::fs::read_to_string(&point_path)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse().expect("a number per line"))
            .collect();
        assert_eq!(x.len(), lp.num_cols(), "{point_path}: one value per column");
        let nearest: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(j, &v)| if lp.is_integer(j) { v.round() } else { v })
            .collect();
        let nearest_ok = verify(&lp, &nearest, 1e-6, 1e-6).is_some();
        let rounded = propagation_round(&lp, &x, 1e-6, 1e-6);
        let ok = rounded
            .as_ref()
            .is_some_and(|r| verify(&lp, r, 1e-6, 1e-6).is_some());
        let objective = rounded.as_ref().filter(|_| ok).map_or(f64::NAN, |r| {
            lp.obj.iter().zip(r).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset
        });
        println!("{point_path}: nearest {nearest_ok} propagated {ok} objective {objective}");
    }
}
