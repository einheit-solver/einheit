//! Symmetry handling (`mip::Options::symmetry`): on models whose columns come in interchangeable
//! blocks, the search finds the symmetry, adds its Schreier–Sims cuts or, where the blocks form a
//! full orbitope (`symmetry_orbitopes`), fixes its packing rows, and proves the same optimum as
//! without them, at one racer and several; the point it returns is feasible for the model as
//! given.

#![cfg(feature = "mip")]

use einheit::lp::{Model, VarType};
use einheit::mip;
use einheit::mip::incumbent;
use einheit::model::ModelBuilder;

/// Bin packing: items of `sizes` into `bins` identical bins of `cap`, `x[i][b]` item `i` in bin
/// `b`, `y[b]` bin `b` used, minimise the bins used.
fn bins(sizes: &[f64], bins: usize, cap: f64) -> Model {
    let mut b = ModelBuilder::new();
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

fn opts(racers: usize, symmetry: bool) -> mip::Options {
    mip::Options {
        workers: Some(racers),
        symmetry,
        // Orbital fixing off: these arms read the chain's fixings and cuts, and with orbital
        // fixing on the root may hand the generators to it. `chain_or_orbital` is the arm that
        // offers both.
        symmetry_orbital: false,
        ..mip::Options::default()
    }
}

/// Items of `weights` and `profits` onto `machines` identical machines of capacity `cap`, each
/// item on at most one: `x[i][k]` item `i` on machine `k`, minimise the profit left out. The item
/// rows are packing rows, so the machine swaps form a packing orbitope over them.
fn knapsacks(weights: &[f64], profits: &[f64], machines: usize, cap: f64) -> Model {
    let mut b = ModelBuilder::new();
    let x: Vec<Vec<_>> = (0..weights.len())
        .map(|i| {
            (0..machines)
                .map(|k| b.add_var(format!("x{i}_{k}"), -profits[i], 0.0, 1.0))
                .collect()
        })
        .collect();
    for (i, row) in x.iter().enumerate() {
        let terms: Vec<_> = row.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint(format!("item{i}"), &terms, f64::NEG_INFINITY, 1.0);
    }
    for k in 0..machines {
        let terms: Vec<_> = x.iter().zip(weights).map(|(row, &w)| (row[k], w)).collect();
        b.add_constraint(format!("cap{k}"), &terms, f64::NEG_INFINITY, cap);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; weights.len() * machines];
    lp
}

/// Symmetry on with the Schreier–Sims chain alone, the orbitope fixing off.
fn chain_only(racers: usize) -> mip::Options {
    mip::Options {
        symmetry_orbitopes: false,
        ..opts(racers, true)
    }
}

fn check(lp: &Model, optimum: f64) {
    for racers in [1, 3] {
        let off = mip::solve(
            lp,
            &opts(racers, false).with_brancher(mip::BranchingRule::most_fractional()),
        );
        let on = mip::solve(
            lp,
            &opts(racers, true).with_brancher(mip::BranchingRule::most_fractional()),
        );
        let chain = mip::solve(
            lp,
            &chain_only(racers).with_brancher(mip::BranchingRule::most_fractional()),
        );
        // The chain and orbital fixing both offered the generators: the root keeps one.
        let either = mip::solve(
            lp,
            &chain_or_orbital(racers).with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_ne!(
            either.symmetry.choice,
            mip::symmetry::ChainChoice::NotRead,
            "{:?}",
            either.symmetry
        );
        // The handling as it runs with no option named.
        let default = mip::solve(
            lp,
            &mip::Options {
                workers: Some(racers),
                ..mip::Options::default()
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert!(default.symmetry.generators >= 1, "{:?}", default.symmetry);
        for (arm, sol) in [
            ("off", &off),
            ("on", &on),
            ("chain", &chain),
            ("chain or orbital", &either),
            ("default", &default),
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
        assert!(on.symmetry.generators >= 1, "{:?}", on.symmetry);
        // The interchangeable bins and colours form a full orbitope. The component goes to the
        // orbitope when its root fixing fixes at least as many columns as the component's own
        // chain, and to the chain otherwise; on these models the chain fixes more (7 and 9
        // against the orbitope's few), so the orbitope is passed over and the chain's fixings
        // and cuts stand. Either way exactly one handling takes the component.
        assert_eq!(
            on.symmetry.orbitopes + on.symmetry.orbitopes_passed,
            1,
            "{:?}",
            on.symmetry
        );
        if on.symmetry.orbitopes == 1 {
            assert!(on.symmetry.orbitope_fixed >= 1, "{:?}", on.symmetry);
            assert_eq!(on.symmetry.cuts, 0, "{:?}", on.symmetry);
        } else {
            assert_eq!(on.symmetry.orbitope_fixed, 0, "{:?}", on.symmetry);
            assert!(on.symmetry.fixed >= 1, "{:?}", on.symmetry);
        }
        assert!(chain.symmetry.fixed >= 1, "{:?}", chain.symmetry);
        assert_eq!(chain.symmetry.orbitopes, 0);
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

/// Ten items on three interchangeable machines: the packing orbitope takes the component (its
/// triangle fixes as many columns as the component's chain), orbitopal fixing sorts the machines
/// at the nodes, the heuristics search the model with the triangle fixed, and the optimum is the
/// one found without symmetry handling and with the chain alone. The point returned is feasible
/// for the model as given, whose columns the triangle never bounds.
#[test]
fn an_orbitope_keeps_the_optimum() {
    let weights = [7.0, 6.0, 6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 2.0];
    let profits = [10.0, 9.0, 8.0, 8.0, 7.0, 6.0, 5.0, 5.0, 4.0, 3.0];
    let lp = knapsacks(&weights, &profits, 3, 11.0);
    for racers in [1, 3] {
        let solve = |o: mip::Options| {
            mip::solve(&lp, &o.with_brancher(mip::BranchingRule::most_fractional()))
        };
        let off = solve(opts(racers, false));
        let on = solve(opts(racers, true));
        let chain = solve(chain_only(racers));
        // Without node propagation there is no orbitopal fixing, and the chain keeps the
        // component.
        let unpropagated = solve(mip::Options {
            propagation: false,
            ..opts(racers, true)
        });
        for (arm, sol) in [
            ("off", &off),
            ("on", &on),
            ("chain", &chain),
            ("unpropagated", &unpropagated),
        ] {
            assert_eq!(sol.status, mip::Status::Optimal, "{arm}, {racers} racers");
            assert!(
                (sol.objective - off.objective).abs() < 1e-9,
                "{arm}, {racers} racers: {} against {}",
                sol.objective,
                off.objective
            );
            assert!(
                incumbent::verify(&lp, &sol.x, 1e-6, 1e-6).is_some(),
                "{arm}'s point is feasible for the model as given"
            );
        }
        // Three machines: the triangle is the first item's two other machines and the second
        // item's third.
        assert_eq!(
            (
                on.symmetry.orbitopes,
                on.symmetry.orbitope_fixed,
                on.symmetry.cuts
            ),
            (1, 3, 0),
            "{:?}",
            on.symmetry
        );
        assert_eq!(chain.symmetry.orbitopes, 0, "{:?}", chain.symmetry);
        assert_eq!(
            unpropagated.symmetry.orbitopes, 0,
            "{:?}",
            unpropagated.symmetry
        );
        assert!(
            unpropagated.symmetry.generators >= 1,
            "{:?}",
            unpropagated.symmetry
        );
    }
}

/// The 5-cycle colouring's LP relaxation stands at 2 with every colour at 1/4. The leaders'
/// fixings put vertex 0 on one colour and its neighbour on another, which that point violates, so
/// the root bound rises; the cuts alone would leave it at 2.
#[test]
fn the_fixings_move_the_root_bound() {
    let lp = five_cycle(4);
    let root = |symmetry: bool| {
        let sol = mip::solve(
            &lp,
            &mip::Options {
                node_limit: Some(1),
                // The chain's fixings are under test: the orbitope fixing would replace them.
                symmetry_orbitopes: false,
                ..opts(1, symmetry)
            }
            .with_brancher(mip::BranchingRule::most_fractional()),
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

/// Symmetry on with the chain and orbital fixing both offered the generators, the orbitope
/// fixing off: the search's root keeps one of the two.
fn chain_or_orbital(racers: usize) -> mip::Options {
    mip::Options {
        symmetry_orbital: true,
        ..chain_only(racers)
    }
}

/// The 5-cycle colouring's chain moves the root LP's bound off 2 (`the_fixings_move_the_root_bound`),
/// so the root keeps the chain: its cuts and fixings are in the relaxation, the bound the root
/// reports is the one with them, and no generator is left to orbital fixing.
#[test]
fn the_root_keeps_a_chain_that_moves_its_bound() {
    let lp = five_cycle(4);
    for racers in [1, 3] {
        let sol = mip::solve(
            &lp,
            &chain_or_orbital(racers).with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(sol.status, mip::Status::Optimal);
        assert!((sol.objective - 3.0).abs() < 1e-6, "{}", sol.objective);
        assert_eq!(
            sol.symmetry.choice,
            mip::symmetry::ChainChoice::Chain,
            "{:?}",
            sol.symmetry
        );
        assert_eq!(sol.symmetry.orbital, 0, "{:?}", sol.symmetry);
        assert!(sol.symmetry.fixed > 0, "{:?}", sol.symmetry);
        assert_eq!(sol.orbital_fixings, 0);
        assert!(
            sol.root_lp_bound > 2.0 + 1e-6,
            "the root's bound carries the chain: {}",
            sol.root_lp_bound
        );
        assert!(incumbent::verify(&lp, &sol.x, 1e-6, 1e-6).is_some());
    }
}

/// Bin packing's relaxation stands at the items' total size over the capacity wherever the
/// items sit, so the chain's fixings leave the root LP's bound where it was: the root writes no
/// chain, and the generators stay with orbital fixing at the nodes.
#[test]
fn the_root_leaves_a_chain_that_moves_nothing_to_orbital_fixing() {
    let lp = bins(&[4.0, 3.0, 3.0, 2.0, 2.0], 4, 6.0);
    for racers in [1, 3] {
        let off = mip::solve(
            &lp,
            &opts(racers, false).with_brancher(mip::BranchingRule::most_fractional()),
        );
        let sol = mip::solve(
            &lp,
            &chain_or_orbital(racers).with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(sol.status, mip::Status::Optimal);
        assert!(
            (sol.objective - off.objective).abs() < 1e-6,
            "{} against {}",
            sol.objective,
            off.objective
        );
        assert_eq!(
            sol.symmetry.choice,
            mip::symmetry::ChainChoice::Orbital,
            "{:?}",
            sol.symmetry
        );
        assert!(sol.symmetry.orbital > 0, "{:?}", sol.symmetry);
        // The chain has fixings (the item rows forbid a pair), so the choice was read.
        assert!(sol.symmetry.read_secs > 0.0, "{:?}", sol.symmetry);
        assert_eq!(
            (sol.symmetry.cuts, sol.symmetry.fixed),
            (0, 0),
            "{:?}",
            sol.symmetry
        );
        assert!(
            (sol.root_lp_bound - off.root_lp_bound).abs() < 1e-6,
            "{} against {}",
            sol.root_lp_bound,
            off.root_lp_bound
        );
        assert!(incumbent::verify(&lp, &sol.x, 1e-6, 1e-6).is_some());
    }
}

/// Five identical items on one machine that holds two: every item swaps with every other, and
/// no row forbids two of them together, so the chain is cuts without a fixing. Cuts alone leave
/// the root LP's bound where it is (the optimum constant on the orbit meets each with equality),
/// so the generators go to orbital fixing without a read.
#[test]
fn a_chain_without_fixings_goes_to_orbital_fixing_unread() {
    let lp = knapsacks(&[3.0; 5], &[2.0; 5], 1, 7.0);
    for racers in [1, 3] {
        let off = mip::solve(
            &lp,
            &opts(racers, false).with_brancher(mip::BranchingRule::most_fractional()),
        );
        let sol = mip::solve(
            &lp,
            &chain_or_orbital(racers).with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert_eq!(sol.status, mip::Status::Optimal);
        assert!((sol.objective - off.objective).abs() < 1e-9);
        assert!((sol.objective + 4.0).abs() < 1e-9, "{}", sol.objective);
        assert!(sol.symmetry.generators >= 1, "{:?}", sol.symmetry);
        assert_eq!(
            sol.symmetry.choice,
            mip::symmetry::ChainChoice::Orbital,
            "{:?}",
            sol.symmetry
        );
        assert_eq!(sol.symmetry.read_secs, 0.0, "{:?}", sol.symmetry);
        assert!(sol.symmetry.orbital > 0, "{:?}", sol.symmetry);
    }
}

/// Bin packing with a continuous load per bin, minimising the largest load: `x[i][k]` item `i`
/// in bin `k`, `load[k]` the size bin `k` holds, `top` above every load.
fn loaded_bins(sizes: &[f64], bins: usize) -> Model {
    let mut b = ModelBuilder::new();
    let x: Vec<Vec<_>> = (0..sizes.len())
        .map(|i| {
            (0..bins)
                .map(|k| b.add_var(format!("x{i}_{k}"), 0.0, 0.0, 1.0))
                .collect()
        })
        .collect();
    let total: f64 = sizes.iter().sum();
    let load: Vec<_> = (0..bins)
        .map(|k| b.add_var(format!("load{k}"), 0.0, 0.0, total))
        .collect();
    let top = b.add_var("top", 1.0, 0.0, total);
    for (i, row) in x.iter().enumerate() {
        let terms: Vec<_> = row.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint(format!("item{i}"), &terms, 1.0, 1.0);
    }
    for k in 0..bins {
        let mut terms: Vec<_> = (0..sizes.len()).map(|i| (x[i][k], sizes[i])).collect();
        terms.push((load[k], -1.0));
        b.add_constraint(format!("load{k}"), &terms, 0.0, 0.0);
        b.add_constraint(
            format!("top{k}"),
            &[(load[k], 1.0), (top, -1.0)],
            f64::NEG_INFINITY,
            0.0,
        );
    }
    let mut lp = b.build().unwrap();
    let n = sizes.len() * bins;
    lp.col_type = (0..n + bins + 1)
        .map(|j| {
            if j < n {
                VarType::Binary
            } else {
                VarType::Continuous
            }
        })
        .collect();
    lp
}

/// The bin swaps of a packing with a continuous load per bin move the loads with the items'
/// binaries. With `symmetry_leaders_not_binary` the chain orders the loads: its leaders are
/// loads, no binary is fixed, no generator goes to orbital fixing even when it is on, and the
/// optimum is the one without symmetry handling. Presolve is off so the loads are columns of
/// the searched model.
#[test]
fn a_symmetry_that_moves_continuous_columns_keeps_its_optimum() {
    let lp = loaded_bins(&[7.0, 6.0, 5.0, 4.0, 4.0, 3.0, 2.0], 3);
    for racers in [1, 3] {
        let plain = |symmetry: bool, orbital: bool, leaders: bool| {
            mip::Options {
                presolve: false,
                symmetry_orbital: orbital,
                // The chain is under test: an orbitope over the items' rows would take the
                // swaps.
                symmetry_orbitopes: false,
                symmetry_leaders_not_binary: leaders,
                // The model has an objective, and the chain over its loads is under test.
                symmetry_leaders_with_objective: true,
                ..opts(racers, symmetry)
            }
            .with_brancher(mip::BranchingRule::most_fractional())
        };
        let off = mip::solve(&lp, &plain(false, false, false));
        assert_eq!(off.status, mip::Status::Optimal);
        // 31 over three bins: 11 is the least largest load.
        assert!((off.objective - 11.0).abs() < 1e-6, "{}", off.objective);
        // Without the option the loads lead nothing: the symmetry is handled over its binaries.
        let binaries = mip::solve(&lp, &plain(true, false, false));
        assert_eq!(binaries.status, mip::Status::Optimal);
        assert!((binaries.objective - off.objective).abs() < 1e-6);
        assert!(binaries.symmetry.generators >= 2, "{:?}", binaries.symmetry);
        assert_eq!(
            binaries.symmetry.leaders_not_binary, 0,
            "{:?}",
            binaries.symmetry
        );
        for orbital in [false, true] {
            let on = mip::solve(&lp, &plain(true, orbital, true));
            assert_eq!(on.status, mip::Status::Optimal, "orbital {orbital}");
            assert!(
                (on.objective - off.objective).abs() < 1e-6,
                "orbital {orbital}: {} against {}",
                on.objective,
                off.objective
            );
            assert!(incumbent::verify(&lp, &on.x, 1e-6, 1e-6).is_some());
            assert_eq!(
                (on.symmetry.leaders, on.symmetry.leaders_not_binary),
                (2, 2),
                "{:?}",
                on.symmetry
            );
            assert_eq!(
                (on.symmetry.cuts, on.symmetry.fixed, on.symmetry.orbital),
                (3, 0, 0),
                "{:?}",
                on.symmetry
            );
            assert_eq!(on.orbital_fixings, 0);
        }
    }
}

/// `symmetry_leaders_with_objective` off keeps the chain over the loads for a model without an
/// objective only. With the largest load as the objective no load leads and the bin swaps are
/// handled over their binaries; with the objective zeroed the loads lead as before. The answer
/// is the carry's in both.
#[test]
fn the_chain_over_other_columns_can_be_kept_for_models_without_an_objective() {
    let with_objective = loaded_bins(&[7.0, 6.0, 5.0, 4.0, 4.0, 3.0, 2.0], 3);
    let mut without = with_objective.clone();
    without.obj = vec![0.0; without.num_cols()];
    for racers in [1, 3] {
        let arm = |keep: bool| {
            mip::Options {
                presolve: false,
                symmetry_orbitopes: false,
                symmetry_orbital: true,
                symmetry_leaders_with_objective: keep,
                ..opts(racers, true)
            }
            .with_brancher(mip::BranchingRule::most_fractional())
        };
        let carry = mip::solve(&with_objective, &arm(true));
        assert_eq!(carry.symmetry.leaders_not_binary, 2, "{:?}", carry.symmetry);
        let sol = mip::solve(&with_objective, &arm(false));
        assert_eq!(sol.status, mip::Status::Optimal);
        assert!(
            (sol.objective - carry.objective).abs() < 1e-6,
            "{} against {}",
            sol.objective,
            carry.objective
        );
        assert_eq!(sol.symmetry.leaders_not_binary, 0, "{:?}", sol.symmetry);
        assert!(sol.symmetry.generators >= 2, "{:?}", sol.symmetry);
        let free = mip::solve(&without, &arm(false));
        assert_eq!(free.status, mip::Status::Optimal);
        assert_eq!(free.symmetry.leaders_not_binary, 2, "{:?}", free.symmetry);
        assert_eq!(free.symmetry.orbital, 0, "{:?}", free.symmetry);
    }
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
    let sol = mip::solve(
        &lp,
        &opts(1, true).with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert_eq!(sol.symmetry.generators, 0, "{:?}", sol.symmetry);
    assert_eq!(sol.symmetry.cuts, 0);
}

/// Items of `sizes` onto `machines` identical machines; machine `k` buys `y[k]` modules of
/// capacity `cap` each, a general integer, and the modules bought are minimised. The machine
/// swaps move each machine's binaries with its module count.
fn modules(sizes: &[f64], machines: usize, cap: f64) -> Model {
    let mut b = ModelBuilder::new();
    let x: Vec<Vec<_>> = (0..sizes.len())
        .map(|i| {
            (0..machines)
                .map(|k| b.add_var(format!("x{i}_{k}"), 0.0, 0.0, 1.0))
                .collect()
        })
        .collect();
    let most = (sizes.iter().sum::<f64>() / cap).ceil() + 1.0;
    let y: Vec<_> = (0..machines)
        .map(|k| b.add_var(format!("y{k}"), 1.0, 0.0, most))
        .collect();
    for (i, row) in x.iter().enumerate() {
        let terms: Vec<_> = row.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint(format!("item{i}"), &terms, 1.0, 1.0);
    }
    for k in 0..machines {
        let mut terms: Vec<_> = (0..sizes.len()).map(|i| (x[i][k], sizes[i])).collect();
        terms.push((y[k], -cap));
        b.add_constraint(format!("cap{k}"), &terms, f64::NEG_INFINITY, 0.0);
    }
    let mut lp = b.build().unwrap();
    let n = sizes.len() * machines;
    lp.col_type = (0..n + machines)
        .map(|j| {
            if j < n {
                VarType::Binary
            } else {
                VarType::Integer
            }
        })
        .collect();
    lp
}

/// Symmetric general integers under orbital fixing: a branch that narrows a module count
/// without fixing it is a restriction the machine swaps do not keep, so the search holds the
/// column when it reads the orbits below. Over random module models the optimum with orbital
/// fixing is the optimum without symmetry handling, at one racer and three (where nodes are
/// donated between racers and must keep their path's branchings) and under two branching
/// rules, and orbital fixing fixes columns on some of them.
#[test]
fn orbital_fixing_keeps_the_optimum_over_symmetric_general_integers() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut draw = |k: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % k
    };
    let (mut fixed, mut orbital) = (0, 0);
    for model in 0..60 {
        let items = 5 + draw(3) as usize;
        let sizes: Vec<f64> = (0..items).map(|_| 1.0 + draw(7) as f64).collect();
        let lp = modules(&sizes, 3, 4.0 + draw(4) as f64);
        let off = mip::solve(&lp, &opts(1, false));
        assert_eq!(off.status, mip::Status::Optimal, "model {model}");
        for racers in [1, 3] {
            for most_fractional in [false, true] {
                // The machine swaps move the module counts, which are not binary: with the
                // default they would be ordered by the chain and never reach orbital fixing.
                let mut o = mip::Options {
                    symmetry_leaders_not_binary: false,
                    ..chain_or_orbital(racers)
                };
                if most_fractional {
                    o = o.with_brancher(mip::BranchingRule::most_fractional());
                }
                let on = mip::solve(&lp, &o);
                let what = format!("model {model}, {racers} racers, {sizes:?}");
                assert_eq!(on.status, mip::Status::Optimal, "{what}");
                assert!(
                    (on.objective - off.objective).abs() < 1e-6,
                    "{what}: {} with orbital fixing against {}",
                    on.objective,
                    off.objective
                );
                assert!(
                    incumbent::verify(&lp, &on.x, 1e-6, 1e-6).is_some(),
                    "{what}"
                );
                fixed += on.orbital_fixings;
                orbital += u64::from(on.symmetry.orbital > 0);
            }
        }
    }
    assert!(orbital > 0, "no model's generators went to orbital fixing");
    assert!(fixed > 0, "orbital fixing fixed no column");
}

/// Orbital fixing that also reads the generators keeping the path's 1-branchings as a set
/// ([`mip::Options::symmetry_orbital_setwise`]) keeps the optimum: over random bin-packing
/// models whose bins are binaries, with and without it, at one racer and three and under two
/// branching rules, the optimum is the one without symmetry handling, and the setwise arm fixes
/// columns.
#[test]
fn setwise_orbital_fixing_keeps_the_optimum_over_symmetric_binaries() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut draw = |k: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % k
    };
    let (mut pointwise, mut setwise) = (0u64, 0u64);
    for model in 0..40 {
        let items = 5 + draw(3) as usize;
        let sizes: Vec<f64> = (0..items).map(|_| 1.0 + draw(5) as f64).collect();
        let mut lp = modules(&sizes, 4, 6.0 + draw(4) as f64);
        let n = lp.num_cols();
        for j in n - 4..n {
            lp.col_type[j] = VarType::Binary;
            lp.col_upper[j] = 1.0;
        }
        let off = mip::solve(&lp, &opts(1, false));
        for racers in [1, 3] {
            for most_fractional in [false, true] {
                for sw in [false, true] {
                    let mut o = mip::Options {
                        symmetry_leaders_not_binary: false,
                        symmetry_orbital_setwise: sw,
                        ..chain_or_orbital(racers)
                    };
                    if most_fractional {
                        o = o.with_brancher(mip::BranchingRule::most_fractional());
                    }
                    let on = mip::solve(&lp, &o);
                    let what = format!("model {model}, {racers} racers, setwise {sw}, {sizes:?}");
                    assert_eq!(on.status, off.status, "{what}");
                    if off.status != mip::Status::Optimal {
                        continue;
                    }
                    assert!(
                        (on.objective - off.objective).abs() < 1e-6,
                        "{what}: {} against {}",
                        on.objective,
                        off.objective
                    );
                    assert!(
                        incumbent::verify(&lp, &on.x, 1e-6, 1e-6).is_some(),
                        "{what}"
                    );
                    if sw {
                        setwise += on.orbital_fixings;
                    } else {
                        pointwise += on.orbital_fixings;
                    }
                }
            }
        }
    }
    // The two arms' trees differ, so their fixing counts do not compare; the unit tests pin a
    // fixing only the setwise generators find. Here the arm has to have run.
    assert!(
        setwise > 0,
        "the setwise arm fixed no column (pointwise {pointwise})"
    );
}
