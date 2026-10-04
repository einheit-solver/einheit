//! Symmetry handling (`MipOptions::symmetry`): on models whose columns come in interchangeable
//! blocks, the search finds the symmetry, adds its Schreier–Sims cuts, and proves the same optimum
//! as without them, at one racer and several; the point it returns is feasible for the model as
//! given.

use einheit_lp::{Lp, LpBuilder, VarType};
use einheit_mip::{MipOptions, MipStatus, incumbent, solve_mip};

/// Bin packing: items of `sizes` into `bins` identical bins of `cap`, `x[i][b]` item `i` in bin
/// `b`, `y[b]` bin `b` used, minimise the bins used.
fn bins(sizes: &[f64], bins: usize, cap: f64) -> Lp {
    let mut b = LpBuilder::new();
    let x: Vec<Vec<_>> = (0..sizes.len())
        .map(|i| {
            (0..bins)
                .map(|k| b.add_var(format!("x{i}_{k}"), 0.0, 0.0, 1.0))
                .collect()
        })
        .collect();
    let y: Vec<_> = (0..bins)
        .map(|k| b.add_var(format!("y{k}"), 1.0, 0.0, 1.0))
        .collect();
    for (i, row) in x.iter().enumerate() {
        let terms: Vec<_> = row.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint(format!("item{i}"), &terms, 1.0, 1.0);
    }
    for k in 0..bins {
        let mut terms: Vec<_> = (0..sizes.len()).map(|i| (x[i][k], sizes[i])).collect();
        terms.push((y[k], -cap));
        b.add_constraint(format!("cap{k}"), &terms, f64::NEG_INFINITY, 0.0);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; sizes.len() * bins + bins];
    lp
}

/// Colour the 5-cycle with at most four interchangeable colours: `x[v][c]`, `w[c]` colour used.
fn five_cycle(colours: usize) -> Lp {
    let mut b = LpBuilder::new();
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

fn opts(racers: usize, symmetry: bool) -> MipOptions {
    MipOptions {
        racers,
        symmetry,
        ..MipOptions::default()
    }
}

fn check(lp: &Lp, optimum: f64) {
    for racers in [1, 3] {
        let off = solve_mip(lp, &opts(racers, false));
        let on = solve_mip(lp, &opts(racers, true));
        for (arm, sol) in [("off", &off), ("on", &on)] {
            assert_eq!(sol.status, MipStatus::Optimal, "{arm}, {racers} racers");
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
        assert!(on.symmetry.generators >= 1, "{:?}", on.symmetry);
        assert!(on.symmetry.fixed >= 1, "{:?}", on.symmetry);
        assert_eq!(off.symmetry.generators, 0);
    }
}

/// Six items of sizes 4, 4, 3, 3, 2, 2 into four bins of 6: three bins suffice.
#[test]
fn bin_packing_keeps_its_optimum() {
    check(&bins(&[4.0, 4.0, 3.0, 3.0, 2.0, 2.0], 4, 6.0), 3.0);
}

/// The 5-cycle needs three colours.
#[test]
fn colouring_keeps_its_optimum() {
    check(&five_cycle(4), 3.0);
}

/// The 5-cycle colouring's LP relaxation stands at 2 with every colour at 1/4. The leaders'
/// fixings put vertex 0 on one colour and its neighbour on another, which that point violates, so
/// the root bound rises; the cuts alone would leave it at 2.
#[test]
fn the_fixings_move_the_root_bound() {
    let lp = five_cycle(4);
    let root = |symmetry: bool| {
        let sol = solve_mip(
            &lp,
            &MipOptions {
                node_limit: Some(1),
                ..opts(1, symmetry)
            },
        );
        sol.root_lp_bound
    };
    let (off, on) = (root(false), root(true));
    assert!(
        (off - 2.0).abs() < 1e-9,
        "the relaxation stands at 2: {off}"
    );
    assert!(on > off + 1e-6, "on {on} against off {off}");
}

/// Distinct bin capacities leave nothing to find, and the search says so.
#[test]
fn distinct_bins_find_no_symmetry() {
    let mut lp = bins(&[4.0, 3.0, 2.0], 3, 6.0);
    // Bin k's capacity row gets a distinct y coefficient.
    for (k, cap) in [6.0, 7.0, 8.0].into_iter().enumerate() {
        let y = 9 + k;
        for e in lp.col_ptr[y]..lp.col_ptr[y + 1] {
            lp.val[e] = -cap;
        }
    }
    let sol = solve_mip(&lp, &opts(1, true));
    assert_eq!(sol.status, MipStatus::Optimal);
    assert_eq!(sol.symmetry.generators, 0, "{:?}", sol.symmetry);
    assert_eq!(sol.symmetry.cuts, 0);
}
