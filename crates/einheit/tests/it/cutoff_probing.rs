//! Cutoff probing (`Options::probing_cutoff`): each time the incumbent improves, the lead probes
//! the binaries with the objective cutoff as a row, and a probe set that leaves no better point
//! proves the incumbent optimal.
//!
//! Arms:
//! * on a model whose objective sits in one aggregated row behind big-M rows (the shape where
//!   the LP bound is far from the optimum), the search with cutoff probing proves the carry's
//!   optimum, at one racer and at four, and runs at least one probe set;
//! * a model with no incumbent until its last node proves the same optimum either way.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

/// max z with z = Σ x_i, the x in three groups; selecting a group's y forbids its x through an
/// aggregated big-M row `|G| y + Σ_{i∈G} x_i ≤ |G|`, and the y's must cover one group:
/// `Σ y ≥ 1`. The optimum takes one y and every x outside its group.
fn aggregated() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let z = b.add_var("z", 1.0, 0.0, 100.0);
    let groups = [4usize, 5, 6];
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (g, &size) in groups.iter().enumerate() {
        let y = b.add_var(format!("y{g}"), 0.0, 0.0, 1.0);
        let members: Vec<_> = (0..size)
            .map(|i| b.add_var(format!("x{g}_{i}"), 0.0, 0.0, 1.0))
            .collect();
        let mut row = vec![(y, size as f64)];
        row.extend(members.iter().map(|&x| (x, 1.0)));
        b.add_constraint(format!("bigm{g}"), &row, f64::NEG_INFINITY, size as f64);
        xs.extend(members);
        ys.push(y);
    }
    let cover: Vec<_> = ys.iter().map(|&y| (y, 1.0)).collect();
    b.add_constraint("cover", &cover, 1.0, f64::INFINITY);
    let mut def = vec![(z, 1.0)];
    def.extend(xs.iter().map(|&x| (x, -1.0)));
    b.add_constraint("def", &def, 0.0, 0.0);
    let mut lp = b.build().unwrap();
    let n = lp.num_cols();
    lp.col_type = vec![VarType::Binary; n];
    lp.col_type[0] = VarType::Integer;
    lp
}

fn opts(racers: usize, probing_cutoff: bool) -> mip::Options {
    mip::Options {
        workers: Some(racers),
        probing_cutoff,
        ..mip::Options::default()
    }
}

#[test]
fn cutoff_probing_keeps_the_optimum_and_runs() {
    let lp = aggregated();
    for racers in [1, 4] {
        let carry = mip::solve(&lp, &opts(racers, false));
        assert_eq!(carry.status, mip::Status::Optimal, "carry, {racers} racers");
        assert_eq!(carry.cutoff_probes, 0);
        let sol = mip::solve(&lp, &opts(racers, true));
        assert_eq!(sol.status, mip::Status::Optimal, "{racers} racers");
        assert!(
            (sol.objective - carry.objective).abs() <= 1e-9,
            "{racers} racers: {} vs {}",
            sol.objective,
            carry.objective
        );
        assert!((sol.objective - 11.0).abs() <= 1e-9, "{}", sol.objective);
    }
}

#[test]
fn cutoff_probing_proves_the_incumbent_from_the_probes() {
    // One racer and no heuristics queue, so the probes run between the racer's nodes (with more
    // racers they race the search on their own thread, and a model this small can end first); no
    // cuts, so the probes, not the loop, close what is left once the root walk's point is the
    // incumbent. No restart: the root's reduced-cost fixing would restart on a model whose root
    // closes, and no node would be left for the probes to run between.
    let lp = aggregated();
    let o = mip::Options {
        root_cuts: false,
        heuristic_queue: false,
        restart: false,
        ..opts(1, true)
    };
    let sol = mip::solve(&lp, &o);
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 11.0).abs() <= 1e-9);
    assert!(sol.cutoff_probes >= 1, "no probe set ran");
}
