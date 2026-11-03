//! Read what the integer-equality reduction of feasible rounding does on a real instance
//! (`einheit::mip::fra_eq`, Neumann & Stein 2023): how many equality rows a continuous column
//! absorbs, how many integer-only rows the Hermite normal form takes and how many `η` it leaves,
//! when the reduced inner parallel set is empty, which rows cross and what they hold, and
//! otherwise whether the rounded point verifies on the model, and at what objective.
//!
//! ```text
//! cargo run --release -p einheit-mip --example fra_eq_read -- <instance.mps>
//! ```
//!
//! Prints one `key=value` line per fact.

use einheit::mip::{fra, fra_eq, incumbent};

fn main() {
    let path = std::env::args().nth(1).expect("an MPS path");
    let text = std::fs::read_to_string(&path).expect("readable");
    let lp = einheit::model::mps::parse_mps(&text).expect("parses");
    let eqs = (0..lp.num_rows())
        .filter(|&i| lp.row_lower[i] == lp.row_upper[i])
        .count();
    println!(
        "rows={} cols={} equalities={eqs}",
        lp.num_rows(),
        lp.num_cols()
    );
    println!("fra_crossed={}", fra::crossed_rows(&lp).len());
    let red = match fra_eq::reduce(&lp) {
        Ok(r) => r,
        Err(e) => {
            println!("refusal={}", e.as_str());
            return;
        }
    };
    let eta = red.kernel.first().map_or(0, Vec::len);
    println!(
        "kept={} lattice_cols={} eta={eta} reduced_rows={} reduced_nnz={}",
        red.kept.len(),
        red.lattice_cols.len(),
        red.model.num_rows(),
        red.model.nnz()
    );
    let crossed = fra::crossed_rows(&red.model);
    println!("reduced_crossed={}", crossed.len());
    let out = fra_eq::feasible_rounding(&lp, &einheit::mip::Options::default().lp);
    println!("stop={}", out.stop.as_str());
    if let Some(x) = out.point {
        let ok = incumbent::verify(&lp, &x, 1e-6, 1e-6);
        println!(
            "verified={} objective={}",
            ok.is_some(),
            ok.map_or(f64::NAN, |i| i.objective)
        );
    }
    for &i in crossed.iter().take(5) {
        let mut terms = Vec::new();
        for j in 0..red.model.num_cols() {
            for k in red.model.col_ptr[j]..red.model.col_ptr[j + 1] {
                if red.model.row_idx[k] == i {
                    let kind = if red.model.is_integer(j) { "i" } else { "c" };
                    terms.push(format!("{}{kind}{j}", red.model.val[k]));
                }
            }
        }
        println!(
            "crossed_row={i} lo={} hi={} terms={}",
            red.model.row_lower[i],
            red.model.row_upper[i],
            terms.join(",")
        );
    }
}
