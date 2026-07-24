//! **#1203 increment 2 — the node-shape selector, correctness + carry-tax gate.** With
//! [`Options::node_shape_select`] on, the [`solve`] entry classifies the model with
//! [`node_shape_route`] (2-entry-column share ≥ 0.70 AND max constraint-row degree ≤ 10, on the RAW
//! pre-presolve model) and routes a network-like model to **primal + start-crash**, everything else to
//! the **dual carry**. A pure *routing* choice — the same optimum whichever side runs it — so the gate
//! is same-optimum + non-vacuity, plus the **carry-tax guard**: the selector must route every
//! non-network shape (the whole Sprint/Cruise cross-section) to the carry, never a false-positive tax.
//!
//! Four arms:
//! - **detector non-vacuity**: `node_shape_route` returns `Crash` on a network LP and `Carry` on a
//!   dense-row / non-network LP (the classifier fires both ways);
//! - **pure-routing same-optimum**: `solve` with the selector on reaches the dual carry's optimum,
//!   whether it routes to crash or carry, and stamps the decision on `Solution::node_shape_route`;
//! - **the carry-tax guard**: on the Netlib cross-section fixtures (afiro … greenbea/25fv47/80bau3b)
//!   the detector routes to `Carry` — a `Crash` route there would be a false-positive carry-tax. Runs
//!   the O(nnz) detector directly, so even the large fixtures are fast (no solve);
//! - **default pin**: selector off ⇒ route `Off` and the carry is byte-untouched.

mod common;

use common::{FeasBand, assert_same_optimum, fixture};
use einheit_lp::model::{Lp, Sense};
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, PresolveMode, node_shape_metrics, node_shape_route, solve};
use einheit_lp::solution::{NodeShapeRoute, Status};

/// Solve with the selector armed (presolve off so the routing reads the raw fixture as-is).
fn selected(lp: &Lp) -> einheit_lp::solution::Solution {
    solve(
        lp,
        &Options {
            presolve: PresolveMode::Off,
            node_shape_select: true,
            ..Options::default()
        },
    )
}

/// The shipped dual carry (selector off), presolve off — the same-optimum oracle.
fn carry(lp: &Lp) -> einheit_lp::solution::Solution {
    solve(
        lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// A **network / difference-constraint LP** — a path graph of `n` nodes (2-entry ±1 columns, every
/// row degree ≤ 2). The detector must route this to **Crash** (share 1.0, max row degree ≤ 2).
fn network_lp(n: usize) -> Lp {
    let m = n - 1;
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        if j >= 1 {
            row_idx.push(j - 1);
            val.push(1.0);
        }
        if j < m {
            row_idx.push(j);
            val.push(-1.0);
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "node-shape-gate-network".into(),
        sense: Sense::Minimize,
        obj: (0..n).map(|j| j as f64).collect(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; n],
        col_upper: vec![10.0; n],
        row_lower: vec![f64::NEG_INFINITY; m],
        row_upper: vec![1.0; m],
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// The **network-like-but-crash-hostile** shape (the `rmatr100-p10` lesson): a **star / hub** graph.
/// Every column is a pure 2-entry ±1 edge from a central hub node (row 0) to a leaf node — so the
/// 2-entry share is 1.0 (maximally "network-like" by that signal alone) — yet the **hub row has
/// degree `n`**. The detector must route this to **Carry**: the max-row-degree clause is precisely
/// what rejects the 28×-crash-loss family a single dense coupling row creates (rmatr100-p10 has
/// share 0.97 but a degree-100 row).
fn star_lp(n: usize) -> Lp {
    // Column j: (+1 in the hub row 0, −1 in leaf row j+1). Rows: hub + n leaves = n+1.
    let m = n + 1;
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        row_idx.push(0); // the hub row — every column touches it
        val.push(1.0);
        row_idx.push(j + 1); // this column's own leaf row
        val.push(-1.0);
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "node-shape-gate-star".into(),
        sense: Sense::Minimize,
        obj: (0..n).map(|j| 1.0 + j as f64).collect(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; n],
        col_upper: vec![10.0; n],
        // Hub row bounded (a real coupling constraint), leaf rows one-sided.
        row_lower: vec![f64::NEG_INFINITY; m],
        row_upper: [vec![f64::from(u32::try_from(n).unwrap())], vec![1.0; n]].concat(),
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// **Detector non-vacuity — the classifier fires both ways.** A pure network routes to `Crash`; the
/// same network with one dense coupling row routes to `Carry` (max-row-degree clause). Also pins the
/// metrics so a threshold drift is caught.
#[test]
fn detector_routes_network_to_crash_and_dense_row_to_carry() {
    let net = network_lp(64);
    let (share, maxdeg) = node_shape_metrics(&net);
    // The path graph's two boundary columns are 1-entry, so the share is (n-2)/n ≈ 0.97 — still well
    // above the 0.70 threshold.
    assert!(
        share > 0.95,
        "network fixture 2-entry share {share} should be ~1.0"
    );
    assert!(
        maxdeg <= 2,
        "network fixture max row degree {maxdeg} should be ≤ 2"
    );
    assert_eq!(
        node_shape_route(&net),
        NodeShapeRoute::Crash,
        "a pure difference-constraint network must route to the crash"
    );

    let star = star_lp(64);
    let (sshare, smax) = node_shape_metrics(&star);
    assert!(
        sshare > 0.99,
        "star fixture 2-entry share {sshare} should be ~1.0 (all edges)"
    );
    assert!(
        smax >= 64,
        "star fixture hub row degree {smax} should be ~n"
    );
    assert_eq!(
        node_shape_route(&star),
        NodeShapeRoute::Carry,
        "a single dense hub row must veto the crash despite share ~1.0 (the rmatr100-p10 lesson)"
    );
}

/// **Pure-routing same-optimum (crash route).** With the selector on, the network LP is routed to
/// primal+crash and reaches the dual carry's optimum; the decision is stamped `Crash`.
#[test]
fn selector_routing_to_crash_holds_the_optimum() {
    let lp = network_lp(96);
    let sel = selected(&lp);
    let car = carry(&lp);
    assert_eq!(
        sel.node_shape_route,
        NodeShapeRoute::Crash,
        "network LP routes to crash"
    );
    assert!(
        sel.crash_seated > 0,
        "the crash must have actually run on the routed solve"
    );
    assert_same_optimum("network-96", &lp, &car, &sel, FeasBand::Absolute);
}

/// **Pure-routing same-optimum (carry route).** The star LP is routed to the carry — the route is
/// stamped `Carry`, the crash never runs (`crash_seated == 0`), and the optimum matches the carry.
#[test]
fn selector_routing_to_carry_holds_the_optimum() {
    let lp = star_lp(96);
    let sel = selected(&lp);
    let car = carry(&lp);
    assert_eq!(
        sel.node_shape_route,
        NodeShapeRoute::Carry,
        "star LP routes to carry"
    );
    assert_eq!(
        sel.crash_seated, 0,
        "the carry route must not run the crash"
    );
    assert_same_optimum("star-96", &lp, &car, &sel, FeasBand::Absolute);
}

/// **The carry-tax guard.** On the Netlib cross-section fixtures — the sparse/dense/degenerate legs of
/// the Sprint/Cruise suites — the detector MUST route to `Carry`. A `Crash` route on any of these is a
/// false-positive carry-tax (the charter's parking condition). Runs the O(nnz) detector directly, so
/// even greenbea/25fv47/80bau3b are fast (no solve).
#[test]
fn carry_tax_guard_netlib_cross_section_all_route_to_carry() {
    // The real Sprint/Cruise cross-section instances (sparse/dense/degenerate legs). NOT the tiny
    // `maximize.mps` CLI fixture — that one IS a small network LP (share 1.0), so it legitimately
    // routes to crash and is not a carry-tax case.
    for name in [
        "afiro.mps",
        "adlittle.mps",
        "25fv47.mps",
        "80bau3b.mps",
        "greenbea.mps",
        "degen3.mps",
    ] {
        let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        let route = node_shape_route(&lp);
        let (share, maxdeg) = node_shape_metrics(&lp);
        assert_eq!(
            route,
            NodeShapeRoute::Carry,
            "{name} is a Sprint/Cruise cross-section instance — the selector must route it to the \
             carry (share {share:.2}, max row degree {maxdeg}); a Crash route is a carry-tax"
        );
    }
}

/// **Default pin (carry sacrosanct).** The selector is default-off; off, `solve` stamps `Off` and runs
/// the dual carry byte-identically (same objective bits + iters as the plain carry). This keeps the A
/// arm of the race pinned (the default-flip drift trap): a silent default flip cannot make the routed
/// and carry arms the same solver.
#[test]
fn default_off_is_route_off_and_byte_identical_carry() {
    assert!(
        !Options::default().node_shape_select,
        "#1203 inc2: the node-shape selector is default-off (carry sacrosanct)"
    );
    let lp = network_lp(64); // even on a network LP, the disarmed selector does NOT crash it
    let off = carry(&lp);
    assert_eq!(
        off.node_shape_route,
        NodeShapeRoute::Off,
        "disarmed selector => route Off"
    );
    assert_eq!(
        off.crash_seated, 0,
        "disarmed selector must never run the crash"
    );
    // The disarmed path is byte-identical to an explicit plain carry solve.
    let plain = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    assert_eq!(off.objective.to_bits(), plain.objective.to_bits());
    assert_eq!(off.iters, plain.iters);
    assert_eq!(off.status, Status::Optimal);
}
