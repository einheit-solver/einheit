//! Product mix: how much of each product to make when the products compete for
//! the same limited resources.
//!
//! A workshop builds desks and bookcases. Both pass through carpentry and
//! finishing, and both stations have a fixed number of hours per week. Each
//! product earns a known profit per unit. The question is how many of each to
//! build.
//!
//! Run it:
//!
//! ```sh
//! cargo run -p einheit --features good_lp --example good_lp_product_mix
//! ```
//!
//! The documentation page that embeds this file is at
//! <https://docs.einheit.tech/guides/modeling/product-mix/>.

use einheit::good_lp::einheit;
use good_lp::{Solution, SolverModel, constraint, variables};

/// Profit per desk, in currency units.
const DESK_PROFIT: f64 = 160.0;
/// Profit per bookcase, in currency units.
const BOOKCASE_PROFIT: f64 = 90.0;

/// Carpentry hours consumed per desk and per bookcase.
const CARPENTRY_PER_DESK: f64 = 3.0;
const CARPENTRY_PER_BOOKCASE: f64 = 2.0;
/// Finishing hours consumed per desk and per bookcase.
const FINISHING_PER_DESK: f64 = 2.0;
const FINISHING_PER_BOOKCASE: f64 = 1.0;

/// Hours available per week at each station.
const CARPENTRY_HOURS: f64 = 300.0;
const FINISHING_HOURS: f64 = 180.0;

fn main() {
    // One variable per product: how many units to build this week. Both are
    // continuous and non-negative — a fractional desk is work in progress.
    variables! {
        vars:
            desks >= 0.0;
            bookcases >= 0.0;
    }

    let solution = vars
        .maximise(DESK_PROFIT * desks + BOOKCASE_PROFIT * bookcases)
        .using(einheit)
        .with(constraint!(
            CARPENTRY_PER_DESK * desks + CARPENTRY_PER_BOOKCASE * bookcases <= CARPENTRY_HOURS
        ))
        .with(constraint!(
            FINISHING_PER_DESK * desks + FINISHING_PER_BOOKCASE * bookcases <= FINISHING_HOURS
        ))
        .solve()
        .expect("the model is feasible and bounded");

    let d = solution.value(desks);
    let b = solution.value(bookcases);
    let profit = DESK_PROFIT * d + BOOKCASE_PROFIT * b;

    println!("build");
    println!("  {:<22}{d:>10.2}", "desks");
    println!("  {:<22}{b:>10.2}", "bookcases");
    println!("resource use");
    println!(
        "  {:<22}{:>10.2} of {CARPENTRY_HOURS:.0}",
        "carpentry hours",
        CARPENTRY_PER_DESK * d + CARPENTRY_PER_BOOKCASE * b
    );
    println!(
        "  {:<22}{:>10.2} of {FINISHING_HOURS:.0}",
        "finishing hours",
        FINISHING_PER_DESK * d + FINISHING_PER_BOOKCASE * b
    );
    println!("profit");
    println!("  {:<22}{profit:>10.2}", "total");

    // The example is also its own check: these are the values the page publishes.
    assert!((d - 60.0).abs() < 1e-3, "desks: {d}");
    assert!((b - 60.0).abs() < 1e-3, "bookcases: {b}");
    assert!((profit - 15_000.0).abs() < 1e-2, "profit: {profit}");
}
