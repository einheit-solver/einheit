//! **The cut-separator gate** — a plugin's separator runs in the root's cut loop and at nodes,
//! its rows going through the same selection as einheit's own cuts, and an invalid row cannot make
//! the search claim an optimum it did not prove.
//!
//! Arms:
//! * a valid separator (knapsack covers) leaves the optimum unchanged, at the root and at nodes,
//!   and its rows enter (non-vacuity);
//! * the separator's rows are named in the solution's trust: the claim says what it rests on;
//! * an invalid row a verified point violates withdraws the proof: the search reports no optimum,
//!   names the separator, and still returns the verified point;
//! * a row with a column out of range or a value that is not finite is refused at the boundary.

#![cfg(feature = "mip")]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::plugin::{self, Heuristic, Separator};
use einheit::model::ModelBuilder;
use einheit_plugin_sdk::mip::{AtRoot, Ctx, MipItems, Rows};
use einheit_plugin_sdk::{Error, Plugin};

/// max Σ v x  s.t.  Σ w x ≤ C, x binary: `n` items from a fixed generator, C half the weight.
fn knapsack(n: usize, seed: u64) -> Model {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 33) % 90 + 10
    };
    let items: Vec<(f64, f64)> = (0..n).map(|_| (next() as f64, next() as f64)).collect();
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let cols: Vec<_> = items
        .iter()
        .enumerate()
        .map(|(j, &(v, _))| b.add_var(format!("x{j}"), v, 0.0, 1.0))
        .collect();
    let row: Vec<_> = cols
        .iter()
        .zip(&items)
        .map(|(&c, &(_, w))| (c, w))
        .collect();
    let cap = (items.iter().map(|i| i.1).sum::<f64>() / 2.0).floor();
    b.add_constraint("cap", &row, f64::NEG_INFINITY, cap);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// The optimum of a knapsack by dynamic programming over integer weights, and an optimal point.
fn optimum(lp: &Model) -> (f64, Vec<f64>) {
    let n = lp.num_cols();
    let w: Vec<usize> = (0..n).map(|j| lp.val[lp.col_ptr[j]] as usize).collect();
    let cap = lp.row_upper[0] as usize;
    let mut best = vec![vec![0.0f64; cap + 1]; n + 1];
    for j in 0..n {
        for c in 0..=cap {
            best[j + 1][c] = best[j][c];
            if w[j] <= c {
                best[j + 1][c] = best[j + 1][c].max(best[j][c - w[j]] + lp.obj[j]);
            }
        }
    }
    let mut x = vec![0.0; n];
    let mut c = cap;
    for j in (0..n).rev() {
        if best[j + 1][c] != best[j][c] {
            x[j] = 1.0;
            c -= w[j];
        }
    }
    (best[n][cap], x)
}

/// Knapsack covers: the items the point takes most of, in that order, until their weight
/// exceeds the capacity; at most `|cover| - 1` of them fit. Written when the point violates it.
struct Covers;

impl einheit_plugin_sdk::mip::Separator for Covers {
    fn separate(&self, ctx: &Ctx<'_>, x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error> {
        let lp = ctx.lp();
        // The capacity row is row 0; the weights are its coefficients.
        let n = lp.n_cols;
        let w: Vec<f64> = (0..n)
            .map(|j| {
                (lp.col_ptr[j]..lp.col_ptr[j + 1])
                    .find(|&k| lp.row_idx[k] == 0)
                    .map_or(0.0, |k| lp.val[k])
            })
            .collect();
        let cap = lp.row_upper[0];
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| x[b].partial_cmp(&x[a]).unwrap().then(a.cmp(&b)));
        let (mut cover, mut weight) = (Vec::new(), 0.0);
        for j in order {
            cover.push(j);
            weight += w[j];
            if weight > cap {
                break;
            }
        }
        if weight <= cap {
            return Ok(());
        }
        let lhs: f64 = cover.iter().map(|&j| x[j]).sum();
        if lhs > cover.len() as f64 - 1.0 + 1e-6 {
            rows.at_most(&cover, &vec![1.0; cover.len()], cover.len() as f64 - 1.0)?;
        }
        Ok(())
    }
}

fn separator(
    name: &str,
    node_every: u64,
    make: fn() -> Box<dyn einheit_plugin_sdk::mip::Separator>,
) -> Separator {
    struct Boxed(Box<dyn einheit_plugin_sdk::mip::Separator>);
    impl einheit_plugin_sdk::mip::Separator for Boxed {
        fn separate(&self, ctx: &Ctx<'_>, x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error> {
            self.0.separate(ctx, x, rows)
        }
    }
    let mut registry = plugin::registry();
    registry
        .add_plugin(
            Plugin::new("test", "0.1.0")
                .mip_separator(name, node_every, move |_| Ok(Boxed(make()))),
        )
        .unwrap();
    plugin::separator(&registry, name).unwrap()
}

fn base() -> mip::Options {
    // One racer: the arms compare runs and count rows.
    mip::Options {
        workers: Some(1),
        // The rows below the root are the plugin's: einheit's own node loop would add rows the
        // plugin's claim does not rest on.
        node_cut_every: 0,
        ..mip::Options::default()
    }
}

#[test]
fn a_valid_separator_keeps_the_optimum_at_the_root_and_at_nodes() {
    let mut entered = 0;
    for seed in [1, 5, 9, 13] {
        let lp = knapsack(24, seed);
        let (z, _) = optimum(&lp);
        let plain = mip::solve(
            &lp,
            &base().with_brancher(mip::BranchingRule::most_fractional()),
        );
        assert!((plain.objective - z).abs() < 1e-6);
        for every in [0, 1] {
            let sol = mip::solve(
                &lp,
                &mip::Options {
                    separators: vec![separator("covers", every, || Box::new(Covers))],
                    ..base()
                }
                .with_brancher(mip::BranchingRule::most_fractional()),
            );
            assert_eq!(
                sol.status,
                mip::Status::Optimal,
                "seed {seed} every {every}"
            );
            assert!(
                (sol.objective - z).abs() < 1e-6,
                "seed {seed} every {every}: {} vs {z}",
                sol.objective
            );
            let rows = sol.root_cuts_plugin + sol.node_cuts;
            entered += rows;
            if rows > 0 {
                // The claim names what it rests on.
                assert_eq!(sol.trusted, ["test.covers@0.1.0"]);
                assert!(sol.contributors.contains(&"test.covers@0.1.0".to_owned()));
            }
            assert!(sol.proof_withdrawn.is_none());
        }
    }
    assert!(
        entered > 0,
        "no cover entered on any instance: the arm proves nothing"
    );
}

/// Writes `x[j] <= 0` for the items in `OPTIMAL_ITEMS`, items the knapsack's optimum takes: invalid
/// rows that cut the optimum off.
struct Forbid;

static OPTIMAL_ITEMS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

impl einheit_plugin_sdk::mip::Separator for Forbid {
    fn separate(&self, _ctx: &Ctx<'_>, _x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error> {
        for &j in OPTIMAL_ITEMS.lock().unwrap().iter() {
            rows.at_most(&[j], &[1.0], 0.0)?;
        }
        Ok(())
    }
}

/// Offers one point while there is no incumbent.
struct Offer(Vec<f64>);

impl einheit_plugin_sdk::mip::Heuristic for Offer {
    fn run(&self, ctx: &Ctx<'_>, _x: &[f64]) -> Result<(), Error> {
        if ctx.incumbent().is_none() {
            ctx.offer_point(&self.0)?;
        }
        Ok(())
    }
}

fn offer(x: Vec<f64>) -> Heuristic {
    let mut registry = plugin::registry();
    registry
        .add_plugin(Plugin::new("test", "0.1.0").mip_heuristic(
            "offer",
            AtRoot::Inline,
            0,
            move |_| Ok(Offer(x.clone())),
        ))
        .unwrap();
    plugin::heuristic(&registry, "offer").unwrap()
}

#[test]
fn an_invalid_row_a_verified_point_violates_withdraws_the_proof() {
    let lp = knapsack(20, 3);
    let (z, x) = optimum(&lp);
    // One item of the optimum forbidden: the root stays fractional, so the search reaches its root
    // heuristics instead of closing at the root.
    *OPTIMAL_ITEMS.lock().unwrap() = (0..x.len()).filter(|&j| x[j] > 0.5).take(1).collect();
    let forbid = separator("forbid", 0, || Box::new(Forbid));
    // einheit's own separators off: the plugin's rows are the only cuts.
    let base = || mip::Options {
        cmir_cuts: false,
        aggregation_cuts: false,
        gmi_cuts: false,
        ..base()
    };

    // Trusted and never contradicted, the invalid rows give a wrong optimum: the claim then rests
    // on them, and the solution says so.
    let trusted = mip::solve(
        &lp,
        &mip::Options {
            separators: vec![forbid.clone()],
            ..base()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert!(trusted.objective < z - 1e-6, "the rows cut the optimum off");
    assert_eq!(trusted.trusted, ["test.forbid@0.1.0"]);

    // A verified point that violates them shows them invalid: no proof is claimed, the separator
    // is named, and the verified point is the answer.
    let sol = mip::solve(
        &lp,
        &mip::Options {
            separators: vec![forbid],
            heuristics: vec![offer(x)],
            // Off so the offered point is the first incumbent.
            fix_propagate: false,
            // The pump off too: on by default, it would supply a root point.
            pumps: vec![],
            ..base()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_ne!(sol.status, mip::Status::Optimal);
    assert_eq!(sol.proof_withdrawn.as_deref(), Some("test.forbid@0.1.0"));
    assert!((sol.objective - z).abs() < 1e-6, "{} vs {z}", sol.objective);
}

static REFUSED: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicU64 = AtomicU64::new(0);

/// Writes rows the boundary refuses: a column past the model's, a NaN, crossed sides.
struct Malformed;

impl einheit_plugin_sdk::mip::Separator for Malformed {
    fn separate(&self, ctx: &Ctx<'_>, _x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error> {
        CALLS.fetch_add(1, Ordering::Relaxed);
        let n = ctx.lp().n_cols;
        let refused = rows.at_most(&[n], &[1.0], 0.0).is_err()
            && rows.at_most(&[0], &[f64::NAN], 0.0).is_err()
            && rows.add(&[0], &[1.0], 2.0, 1.0).is_err()
            && rows.at_most(&[0, 0], &[1.0, 1.0], 1.0).is_err();
        REFUSED.store(refused, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn a_malformed_row_is_refused_at_the_boundary() {
    let lp = knapsack(16, 11);
    let (z, _) = optimum(&lp);
    let sol = mip::solve(
        &lp,
        &mip::Options {
            separators: vec![separator("malformed", 0, || Box::new(Malformed))],
            ..base()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert!(CALLS.load(Ordering::Relaxed) > 0, "the separator ran");
    assert!(
        REFUSED.load(Ordering::Relaxed),
        "every malformed row was refused"
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - z).abs() < 1e-6);
    assert_eq!(sol.root_cuts_plugin, 0);
    assert!(sol.trusted.is_empty());
}
