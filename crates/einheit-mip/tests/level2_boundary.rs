//! **The level-2 boundary gate** — searches of one model share verified incumbents through a
//! [`Loopback`] hub.
//!
//! Arms:
//! * a point already on the hub is verified and imported, and the search still proves the optimum;
//! * a point that fails verification on the original model is rejected and never installed;
//! * a search publishes its incumbents, and a second search reads them;
//! * two searches racing on two threads with different branchers reach the same optimum.

use std::sync::Arc;

use einheit_lp::{Lp, LpBuilder, Sense, VarType};
use einheit_mip::level2::{Level2, Loopback, SharedIncumbent};
use einheit_mip::{MipOptions, MipStatus, Pseudocost, solve_mip, solve_mip_with};

/// max 5a + 4b + 3c + 2d  s.t.  2a + 3b + c + 4d ≤ 5,  binaries. The tests read the optimum off a
/// plain solve.
fn knapsack() -> Lp {
    let mut b = LpBuilder::new();
    b.sense(Sense::Maximize);
    let w = [2.0, 3.0, 1.0, 4.0];
    let v = [5.0, 4.0, 3.0, 2.0];
    let vars: Vec<_> = (0..4)
        .map(|j| b.add_var(format!("x{j}"), v[j], 0.0, 1.0))
        .collect();
    let row: Vec<_> = vars.iter().zip(w).map(|(&x, w)| (x, w)).collect();
    b.add_constraint("cap", &row, f64::NEG_INFINITY, 5.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 4];
    lp
}

/// `with_hub`'s options without the hub.
fn without_hub() -> MipOptions {
    MipOptions {
        root_cuts: false,
        ..MipOptions::default()
    }
}

fn with_hub(hub: &Loopback) -> MipOptions {
    MipOptions {
        level2: Some(Arc::new(hub.endpoint())),
        // Root cuts off: the loop closes the knapsack's root, and the search must reach the node
        // that reads the hub.
        root_cuts: false,
        ..MipOptions::default()
    }
}

#[test]
fn a_point_on_the_hub_is_verified_and_imported() {
    let lp = knapsack();
    let plain = solve_mip(&lp, &without_hub());
    let hub = Loopback::new(false);
    hub.publish(&SharedIncumbent {
        objective: plain.objective,
        x: plain.x.clone(),
    });
    let sol = solve_mip(&lp, &with_hub(&hub));
    assert_eq!(sol.status, MipStatus::Optimal);
    assert_eq!(sol.level2_imports, 1);
    assert_eq!(sol.level2_rejects, 0);
    assert!((sol.objective - plain.objective).abs() < 1e-9);
    assert!(sol.nodes <= plain.nodes);
}

#[test]
fn an_invalid_point_on_the_hub_is_rejected() {
    let lp = knapsack();
    let plain = solve_mip(&lp, &without_hub());
    let hub = Loopback::new(false);
    // Every item taken: over capacity, with a tempting objective.
    hub.publish(&SharedIncumbent {
        objective: 14.0,
        x: vec![1.0; 4],
    });
    let sol = solve_mip(&lp, &with_hub(&hub));
    assert_eq!(sol.status, MipStatus::Optimal);
    assert_eq!(sol.level2_imports, 0);
    assert!(sol.level2_rejects >= 1);
    assert!((sol.objective - plain.objective).abs() < 1e-9);
}

#[test]
fn a_search_publishes_and_another_reads() {
    let lp = knapsack();
    let hub = Loopback::new(false);
    let first = solve_mip(&lp, &with_hub(&hub));
    let shared = hub
        .best()
        .expect("the first search published its incumbent");
    assert!((shared.objective - first.objective).abs() < 1e-9);
    let second = solve_mip(&lp, &with_hub(&hub));
    assert_eq!(second.level2_imports, 1);
    assert!((second.objective - first.objective).abs() < 1e-9);
}

#[test]
fn two_racing_searches_agree() {
    let lp = Arc::new(knapsack());
    let hub = Loopback::new(false);
    let a = {
        let (lp, opts) = (Arc::clone(&lp), with_hub(&hub));
        std::thread::spawn(move || solve_mip(&lp, &opts))
    };
    let b = {
        let (lp, opts) = (Arc::clone(&lp), with_hub(&hub));
        std::thread::spawn(move || solve_mip_with(&lp, &opts, Pseudocost::default()))
    };
    let (a, b) = (a.join().unwrap(), b.join().unwrap());
    assert_eq!(
        (a.status, b.status),
        (MipStatus::Optimal, MipStatus::Optimal)
    );
    assert!((a.objective - b.objective).abs() < 1e-9);
}
