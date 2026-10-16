//! **The entry-time warm perturbation** — `DualConfig::perturb_warm_at_entry` applies the dual cost
//! perturbation at a warm re-solve's entry **unconditionally**. The carry gates that call on the
//! child's distance from optimality: a near-optimal child declines it, so a short re-solve pays
//! neither the strip nor the primal cleanup, and a wrong decline is repaired at the first recompute
//! that exposes the drift. Which of the two is right is a wall question the ladder decides; this
//! gate pins that the arm exists, is off by default, fires when armed, and never moves an optimum.
//!
//! * **PWE-1 — the compiled default** ([`perturb_warm_at_entry_default_is_off`]): pins
//!   `Options::default().dual.perturb_warm_at_entry == false`. The carry gates.
//! * **PWE-2 — the arms diverge, and the optimum holds**
//!   ([`the_armed_entry_perturbation_fires_and_holds_the_optimum`]): on a near-optimal warm child —
//!   the case the carry's gate declines — the carry declines and does not perturb, the armed arm
//!   perturbs and never declines, and both return the cold node's optimum. This is the non-vacuity
//!   arm: a child the carry perturbs anyway makes the two arms the same solve, and a gate that
//!   asserted only "the flag parses" could not tell the two apart.
//! * **PWE-3 — never on a cold solve** ([`both_counters_are_zero_on_every_cold_solve`]): a cold
//!   solve does not reach the warm entry point, so both counters are `0` with the arm armed or not.

use einheit_lp::simplex::PresolveMode;
use einheit_lp::{Driver, Lp, Options, Sense, Solution, Status, WarmStart, reoptimize, solve};
use einheit_model::LpBuilder;

/// The dual carry with presolve pinned off (the warm entry never presolves anyway) and the
/// perturbation itself pinned ON, so the arm under test is the *timing* gate and not whether the
/// perturbation runs at all — `effective_dual_perturb` would otherwise depend on the pricer.
fn dual_opts(warm_entry: bool) -> Options {
    let mut opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    opts.dual.perturb = true;
    opts.dual.perturb_warm_at_entry = warm_entry;
    opts
}

/// `min Σ x_i` over the cyclic cover `x_i + x_{i+1 mod m} ≥ 1`, `x ≥ 0`, odd `m`: the root optimum
/// is every `x_i = ½`, on a basis with every structural basic.
fn cyclic_cover(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("CYCLIC_COVER");
    b.sense(Sense::Minimize);
    let xs: Vec<_> = (0..m)
        .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    for i in 0..m {
        b.add_constraint(
            format!("c{i}"),
            &[(xs[i], 1.0), (xs[(i + 1) % m], 1.0)],
            1.0,
            f64::INFINITY,
        );
    }
    b.build().expect("valid")
}

const M: usize = 51;
/// The child the gate exists for: `x₀`'s lower bound is lifted a hair above its basic value, so
/// the parent basis violates exactly one bound by `1e-4`. That is inside the near-optimal
/// census — fewer than 1000 infeasibilities, worst under `1e-3` — so the carry declines the
/// perturbation here and the armed arm does not. A node whose bounds move by a visible amount
/// (fixing columns to 1, say) is perturbed on **both** arms and makes them the same solve; a gate
/// built on one of those would pass while testing nothing.
const NODE: [(usize, f64, f64); 1] = [(0, 0.5 + 1e-4, f64::INFINITY)];

/// The same node solved cold, for the optimum both warm arms must reach.
fn cold_node(lp: &Lp, opts: &Options) -> f64 {
    let mut node = lp.clone();
    for &(j, lo, hi) in &NODE {
        node.col_lower[j] = lo;
        node.col_upper[j] = hi;
    }
    let s = solve(&node, opts);
    assert_eq!(s.status, Status::Optimal);
    s.objective
}

/// Root solve → one warm child at `NODE`, under the given arm.
fn warm_child(lp: &Lp, warm_entry: bool) -> Solution {
    let opts = dual_opts(warm_entry);
    let root = solve(lp, &opts);
    assert_eq!(root.status, Status::Optimal, "the root solve is the parent");
    reoptimize(
        lp,
        &WarmStart {
            basis: &root.var_status,
            bound_changes: &NODE,
        },
        &opts,
    )
}

/// **PWE-1.**
#[test]
fn perturb_warm_at_entry_default_is_off() {
    assert!(
        !Options::default().dual.perturb_warm_at_entry,
        "the entry-time warm perturbation is a default-off race arm — the carry gates the entry \
         call on the child's distance from optimality"
    );
}

/// **PWE-2.**
#[test]
fn the_armed_entry_perturbation_fires_and_holds_the_optimum() {
    let lp = cyclic_cover(M);
    let node_obj = cold_node(&lp, &dual_opts(false));

    let carry = warm_child(&lp, false);
    let armed = warm_child(&lp, true);

    assert_eq!(carry.status, Status::Optimal);
    assert_eq!(armed.status, Status::Optimal);
    assert_eq!(
        (
            carry.perturb_warm_entry_applied,
            carry.perturb_warm_entry_declined
        ),
        (0, 1),
        "the carry's gate must DECLINE on this child — if it perturbs here the two arms are the \
         same solve and the rest of this test proves nothing"
    );
    assert_eq!(
        (
            armed.perturb_warm_entry_applied,
            armed.perturb_warm_entry_declined
        ),
        (1, 0),
        "the armed arm perturbs the same child unconditionally"
    );
    for (name, s) in [("carry", &carry), ("armed", &armed)] {
        assert!(
            (s.objective - node_obj).abs() < 1e-9,
            "{name} child {} vs cold node {node_obj}",
            s.objective
        );
    }
}

/// **PWE-3.**
#[test]
fn both_counters_are_zero_on_every_cold_solve() {
    let lp = cyclic_cover(M);
    // a cold solve never enters the warm path, armed or not.
    for warm_entry in [false, true] {
        let cold = solve(&lp, &dual_opts(warm_entry));
        assert_eq!(cold.status, Status::Optimal);
        assert_eq!(
            (
                cold.perturb_warm_entry_applied,
                cold.perturb_warm_entry_declined
            ),
            (0, 0),
            "a cold solve never reaches the warm entry point (arm={warm_entry})"
        );
    }
}
