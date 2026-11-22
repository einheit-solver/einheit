//! Lexicographic reduction at the nodes (`mip::Options::symmetry_lexred`): on models whose
//! columns come in interchangeable blocks, the generators no orbitope takes are propagated as
//! `x ⪰_lex γ(x)` at every node, in the static or the dynamic order, and the search proves the
//! same optimum as without them, at one racer and several; the point it returns is feasible for
//! the model as given, and the reduction really moves bounds.

#![cfg(feature = "mip")]

use einheit::lp::{Model, VarType};
use einheit::mip;
use einheit::mip::incumbent;
use einheit::mip::lexred::LexOrder;
use einheit::model::ModelBuilder;

/// Colour the 5-cycle with at most `colours` interchangeable colours: `x[v][c]`, `w[c]` colour
/// used, plus a cost on the colours used.
fn five_cycle(colours: usize) -> Model {
    let mut b = ModelBuilder::new();
    let x: Vec<Vec<_>> = (0..5)
        .map(|v| {
            (0..colours)
                .map(|c| b.add_var(format!("x{v}_{c}"), 0.0, 0.0, 1.0))
                .collect()
        })
        .collect();
    let w: Vec<_> = (0..colours)
        .map(|c| b.add_var(format!("w{c}"), 1.0, 0.0, 1.0))
        .collect();
    for (v, row) in x.iter().enumerate() {
        let terms: Vec<_> = row.iter().map(|&u| (u, 1.0)).collect();
        b.add_constraint(format!("v{v}"), &terms, 1.0, 1.0);
    }
    for v in 0..5 {
        let u = (v + 1) % 5;
        for c in 0..colours {
            b.add_constraint(
                format!("e{v}_{c}"),
                &[(x[v][c], 1.0), (x[u][c], 1.0), (w[c], -1.0)],
                f64::NEG_INFINITY,
                0.0,
            );
        }
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 5 * colours + colours];
    lp
}

/// Identical machines with a sequence-dependent twist: `x[j][k]` job `j` on machine `k`, every
/// job once, machine capacity 2 jobs, machine `k` open costs `y[k]`, and a coupling row per
/// machine `Σ_j s_j x[j][k] ≤ 5 y[k]` with job sizes that leave the LP fractional.
fn machines(jobs: usize, machines: usize) -> Model {
    let mut b = ModelBuilder::new();
    let x: Vec<Vec<_>> = (0..jobs)
        .map(|j| {
            (0..machines)
                .map(|k| b.add_var(format!("x{j}_{k}"), 0.0, 0.0, 1.0))
                .collect()
        })
        .collect();
    let y: Vec<_> = (0..machines)
        .map(|k| b.add_var(format!("y{k}"), 1.0, 0.0, 1.0))
        .collect();
    for (j, row) in x.iter().enumerate() {
        let terms: Vec<_> = row.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint(format!("job{j}"), &terms, 1.0, 1.0);
    }
    let sizes = [3.0, 2.0, 2.0, 3.0, 1.0, 4.0, 2.0, 3.0];
    for k in 0..machines {
        let mut terms: Vec<_> = (0..jobs)
            .map(|j| (x[j][k], sizes[j % sizes.len()]))
            .collect();
        terms.push((y[k], -5.0));
        b.add_constraint(format!("load{k}"), &terms, f64::NEG_INFINITY, 0.0);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; jobs * machines + machines];
    lp
}

fn opts(racers: usize, lexred: Option<LexOrder>) -> mip::Options {
    mip::Options {
        racers,
        symmetry: true,
        // The orbitope fixing would take the interchangeable blocks; the reduction under test
        // gets every generator.
        symmetry_orbitopes: false,
        // Orbital fixing off: the chain arm reads the chain's cuts and fixings, and with orbital
        // fixing on the root may hand the generators to it.
        symmetry_orbital: false,
        symmetry_lexred: lexred,
        // The closed-root loop on its shipped stops (a streak of 1, no floor): with the default
        // streak and floor its root differs, and the tree this test reads the reduction's
        // tightenings on goes with it.
        closed_root_unmoved_stall_rounds: 0,
        closed_root_floor_secs: 0.0,
        ..mip::Options::default()
    }
}

fn check(lp: &Model, optimum: f64) {
    let mut moved = false;
    for racers in [1, 3] {
        let off = mip::solve(
            lp,
            &mip::Options {
                symmetry: false,
                ..opts(racers, None)
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        let chain = mip::solve(
            lp,
            &opts(racers, None).with_brancher(mip::BranchingRule::most_fractional()),
        );
        let fixed = mip::solve(
            lp,
            &opts(racers, Some(LexOrder::Static))
                .with_brancher(mip::BranchingRule::most_fractional()),
        );
        let dynamic = mip::solve(
            lp,
            &opts(racers, Some(LexOrder::Dynamic))
                .with_brancher(mip::BranchingRule::most_fractional()),
        );
        for (arm, sol) in [
            ("off", &off),
            ("chain", &chain),
            ("static", &fixed),
            ("dynamic", &dynamic),
        ] {
            assert_eq!(sol.status, mip::Status::Optimal, "{arm}, {racers} racers");
            assert!(
                (sol.objective - optimum).abs() < 1e-9,
                "{arm}, {racers} racers: {}",
                sol.objective
            );
            assert!(
                incumbent::verify(lp, &sol.x, 1e-6, 1e-6).is_some(),
                "{arm}'s point is feasible for the model as given"
            );
        }
        // The chain adds cuts; the reduction adds none and takes every generator.
        assert!(
            chain.symmetry.cuts + chain.symmetry.fixed >= 1,
            "{:?}",
            chain.symmetry
        );
        for sol in [&fixed, &dynamic] {
            assert!(sol.symmetry.generators >= 1, "{:?}", sol.symmetry);
            assert_eq!(
                sol.symmetry.lexred, sol.symmetry.generators,
                "{:?}",
                sol.symmetry
            );
            assert_eq!(sol.symmetry.cuts, 0, "{:?}", sol.symmetry);
            assert_eq!(sol.symmetry.fixed, 0, "{:?}", sol.symmetry);
        }
        moved |= fixed.lexred_tightenings + dynamic.lexred_tightenings > 0;
    }
    assert!(moved, "the reduction never moved a bound");
}

/// The 5-cycle needs three colours.
#[test]
fn colouring_keeps_its_optimum_under_lexicographic_reduction() {
    check(&five_cycle(4), 3.0);
}

/// Eight jobs of total size 20 on five machines of load 5: four machines.
#[test]
fn machines_keep_their_optimum_under_lexicographic_reduction() {
    check(&machines(8, 5), 4.0);
}

/// Under the static order the root is reduced too: on the colouring, `x ⪰ γ(x)` for the colour
/// swaps fixes the first vertex's later colours at the root where the swap is a transposition of
/// two colours, so the root bound or the node count moves against the chain-free search.
#[test]
fn the_static_order_reduces_at_the_root() {
    let lp = five_cycle(4);
    let sol = mip::solve(
        &lp,
        &mip::Options {
            racers: 1,
            node_limit: Some(1),
            ..opts(1, Some(LexOrder::Static))
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert!(sol.symmetry.lexred >= 1, "{:?}", sol.symmetry);
}
