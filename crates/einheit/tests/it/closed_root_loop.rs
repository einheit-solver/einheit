//! The closed-root loop (`closed_root_loop`): a root cut loop that left the bound where the root
//! LP had it runs again with clique and zero-half cuts, and its relaxation replaces the shipped
//! one when it moved the bound.
//!
//! Arms:
//! * on a clique of five binaries written as its ten edges, with only c-MIR of the shipped families, the shipped loop finds
//!   nothing; the closed-root loop's clique cut moves the bound, is adopted, and the search proves
//!   the same optimum as without it.

#![cfg(feature = "mip")]

use einheit::lp::{Lp, Sense, VarType};
use einheit::mip;
use einheit::model::LpBuilder;

/// max x0 + x1 + x2 + x3 + x4 over the ten pairwise conflicts of five binaries, a clique written
/// as its edges: the LP sets every column to ½ (bound 2.5), the clique
/// cut Σ x ≤ 1 closes it at 1.
fn five_clique() -> Lp {
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let x: Vec<_> = (0..5)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, 1.0))
        .collect();
    for i in 0..5 {
        for j in i + 1..5 {
            b.add_constraint(
                format!("e{i}{j}"),
                &[(x[i], 1.0), (x[j], 1.0)],
                f64::NEG_INFINITY,
                1.0,
            );
        }
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 5];
    lp
}

fn opts(closed_root_loop: bool, shipped_cuts: bool) -> mip::Options {
    mip::Options {
        // One racer, no presolve and no probing: the root is the model as given.
        racers: 1,
        presolve: false,
        probing_race: false,
        // Only c-MIR of the shipped families: it finds nothing on these two-column rows, so the
        // shipped loop leaves the bound where the root LP has it. With no shipped separator at
        // all the closed-root loop does not run.
        cut_cmir: true,
        cut_gmi: shipped_cuts,
        cut_aggregation: shipped_cuts,
        closed_root_loop,
        ..mip::Options::default()
    }
}

#[test]
fn a_stalled_root_adopts_the_closed_loop_and_keeps_the_optimum() {
    let lp = five_clique();
    let off = mip::solve(&lp, &opts(false, false));
    let on = mip::solve(&lp, &opts(true, false));
    assert_eq!(off.status, mip::Status::Optimal);
    assert_eq!(on.status, mip::Status::Optimal);
    assert!((off.objective - 1.0).abs() < 1e-9 && (on.objective - 1.0).abs() < 1e-9);
    assert!(
        (off.root_cut_bound - off.root_lp_bound).abs() < 1e-9,
        "the shipped loop must find nothing here: {} vs {}",
        off.root_cut_bound,
        off.root_lp_bound
    );
    assert!(on.closed_root_loop, "the closed-root loop was adopted");
    assert!(
        on.root_cut_bound < on.root_lp_bound - 1e-6,
        "its clique cut moved the bound: {} vs {}",
        on.root_cut_bound,
        on.root_lp_bound
    );
    assert!(!off.closed_root_loop);
}
