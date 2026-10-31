//! **A warm-started node concludes on the point it certifies** — noswot's captured node.
//!
//! One branch-and-bound node of MIPLIB's noswot, warm-started from its parent's basis over 41
//! root-to-node bound changes, ran 23 dual pivots to a loop-`Optimal` and then failed the final
//! feasibility audit (`StopReason::InfeasiblePoint`), while the same node solved cold read
//! `Optimal` at -42.615959661823865 in 100 dual pivots. The node is sound; the warm path handed
//! the audit a point it should never have called optimal. This gate replays the captured node:
//! the warm start must conclude `Optimal` at the cold optimum.
//!
//! The instance is `node-lp-work/noswot.mps` in the test cache, fetched by
//! `cargo run -p einheit --example fetch_test_instances`.

use crate::common;

use common::{assert_close_rel, find_in_cache};
use einheit::lp::solution::BasisStatus;
use einheit::lp::{
    Driver, Options, PresolveMode, Status, StopReason, WarmStart, reoptimize, solve,
};
use einheit::model::mps::parse_mps;

/// The node's bound changes, root first: `(column, lower, upper)`.
const TRAIL: &[(usize, f64, f64)] = &[
    (51, 0.0, 9.0),
    (2, 0.0, 0.0),
    (42, 0.0, 0.0),
    (7, 1.0, 1.0),
    (50, 1.0, 1.0),
    (69, 0.0, 0.0),
    (61, 1.0, 100_000.0),
    (52, 1.0, 1.0),
    (3, 0.0, 0.0),
    (17, 0.0, 0.0),
    (54, 1.0, 1.0),
    (63, 0.0, 3.0),
    (91, 1.0, 100_000.0),
    (30, 1.0, 1.0),
    (1, 0.0, 0.0),
    (32, 0.0, 0.0),
    (15, 0.0, 0.0),
    (33, 1.0, 1.0),
    (18, 1.0, 1.0),
    (20, 0.0, 0.0),
    (28, 0.0, 0.0),
    (21, 0.0, 0.0),
    (60, 1.0, 1.0),
    (40, 1.0, 1.0),
    (29, 1.0, 1.0),
    (14, 0.0, 0.0),
    (9, 0.0, 0.0),
    (8, 0.0, 0.0),
    (78, 0.0, 0.0),
    (23, 1.0, 1.0),
    (76, 0.0, 0.0),
    (11, 0.0, 0.0),
    (45, 1.0, 1.0),
    (12, 0.0, 0.0),
    (25, 0.0, 0.0),
    (26, 0.0, 0.0),
    (65, 1.0, 100_000.0),
    (74, 1.0, 1.0),
    (43, 1.0, 1.0),
    (6, 0.0, 0.0),
    (27, 1.0, 1.0),
];

/// The parent's basis, one digit per variable (structurals, then logicals): 0 basic, 1 at lower,
/// 2 at upper.
const BASIS: &str = "1222112122122122121122010220211121000110112101110010101000001000010002000010202000010001000111012000000001011111000110010100111022202000020002020010100000000001000000000000101000000110002222000000000010101001101010101000010010001010202220002100202101000001000000000100002200202020202000000101022022000000010022";

/// The cold optimum of the node.
const NODE_OPTIMUM: f64 = -42.615_959_661_823_86;

fn node_options() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

fn parent_basis() -> Vec<BasisStatus> {
    BASIS
        .bytes()
        .map(|b| match b {
            b'0' => BasisStatus::Basic,
            b'1' => BasisStatus::NonbasicLower,
            _ => BasisStatus::NonbasicUpper,
        })
        .collect()
}

#[test]
fn noswot_captured_node_warm_start_is_optimal() {
    let Some(path) = find_in_cache("node-lp-work", "noswot.mps") else {
        // Absent from the cache it is skipped with a note — or fails, under
        // EINHEIT_GATE_REQUIRE_INSTANCES, where a skip would hide a missing fixture.
        let note = "node-lp-work/noswot.mps not found in the test instance cache — run `cargo run \
                    -p einheit --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    let basis = parent_basis();
    assert_eq!(basis.len(), lp.num_cols() + lp.num_rows());
    let opts = node_options();

    // The reference: the node with its bounds applied, solved cold.
    let mut node_lp = lp.clone();
    for &(c, lo, hi) in TRAIL {
        node_lp.col_lower[c] = lo;
        node_lp.col_upper[c] = hi;
    }
    let cold = solve(&node_lp, &opts);
    assert_eq!(cold.status, Status::Optimal, "noswot node, cold dual solve");
    assert_close_rel(
        cold.objective,
        NODE_OPTIMUM,
        1e-9,
        "noswot node cold objective",
    );

    // The claim: the warm start from the parent's basis concludes on the same optimum.
    let warm = reoptimize(
        &lp,
        &WarmStart {
            basis: &basis,
            bound_changes: TRAIL,
        },
        &opts,
    );
    assert_eq!(
        warm.stop_reason,
        StopReason::Concluded,
        "the warm start ended {:?} after {} pivots (objective {})",
        warm.status,
        warm.iters,
        warm.objective
    );
    assert_eq!(warm.status, Status::Optimal, "noswot node, warm dual start");
    assert_close_rel(
        warm.objective,
        NODE_OPTIMUM,
        1e-9,
        "noswot node warm objective",
    );
    assert!(warm.iters > 0, "non-vacuity: the warm start pivoted");
}
