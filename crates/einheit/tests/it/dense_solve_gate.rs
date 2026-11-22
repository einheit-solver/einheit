//! **The lean dense FTRAN — correctness gate.** With `SparseLu::set_dense_solve_lean(true)` the
//! packed scheme's dense FTRAN runs the same passes with the same arithmetic in the same order
//! — seed, the `L` forward pass, the FT etas, the `U` back pass — and leaves three things out:
//! the `L` pass tests only the rows that hold entries, the `U` pass stores each result once
//! (straight into the caller's output at `piv_col[r]`), and the final copy is gone. The claim
//! is byte-identity, so the gate asserts bit-equality (objective bits, iteration counts,
//! refactorize counts) against the carry's dense path, and that the lean path fired.
//!
//! * **DSL-2** ([`the_lean_path_is_bit_identical_to_the_carry`]): on every fixture the lean arm
//!   returns the carry's bits and ran dense solves — a fixture whose FTRANs never route dense
//!   would leave the gate vacuous, so each fixture must report at least one.
//! * **DSL-3** ([`the_lean_path_holds_under_devex_and_the_gather_sweep`]): the same under the
//!   Devex pricer and the other leaving-row sweep shape.
//! * **DSL-4** ([`the_lean_path_holds_on_a_tall_root`]): on a MIPLIB root from the test instance
//!   cache (`seymour_root`) the lean arm is exact and ran dense solves.

use crate::common;

use common::{find_in_cache, fixture};
use einheit::lp::SparseLu;
use einheit::lp::simplex::{ChuzrSweep, EdgeWeightMode, Options, PresolveMode, solve_with_basis};
use einheit::lp::solution::{Solution, Status};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

const FIXTURES: &[&str] = &[
    "afiro.mps",
    "adlittle.mps",
    "25fv47.mps",
    "degen3.mps",
    "80bau3b.mps",
    "greenbea.mps",
    "node-lp-root-sct2.mps",
    "node-lp-mcsched-s0-d10.mps",
    "ran14x18-disj-8.mps",
];

fn base() -> Options {
    Options {
        presolve: PresolveMode::Off,
        slipstream_by_size: false,
        ..Options::default()
    }
}

fn solve_arm(lp: &Model, lean: bool, extra: impl FnOnce(&mut Options)) -> Solution {
    let mut opts = base();
    extra(&mut opts);
    let basis = SparseLu::new(lp.num_rows());
    basis.set_dense_solve_lean(lean);
    solve_with_basis(lp, &opts, basis)
}

#[track_caller]
fn assert_bit_identical(name: &str, carry: &Solution, lever: &Solution) {
    assert_eq!(carry.status, lever.status, "{name}: status diverged");
    assert_eq!(
        carry.objective.to_bits(),
        lever.objective.to_bits(),
        "{name}: objective bits diverged — the lean dense FTRAN changed a solve"
    );
    assert_eq!(carry.iters, lever.iters, "{name}: iteration count diverged");
    assert_eq!(
        carry.refactorizes, lever.refactorizes,
        "{name}: refactorize count diverged"
    );
}

fn load(name: &str) -> Model {
    parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"))
}

#[test]
fn the_lean_path_is_bit_identical_to_the_carry() {
    for name in FIXTURES {
        let lp = load(name);
        let carry = solve_arm(&lp, false, |_| {});
        assert_eq!(
            carry.status,
            Status::Optimal,
            "{name}: the carry must solve"
        );
        assert_eq!(carry.dense_solve_lean_solves, 0);
        let lean = solve_arm(&lp, true, |_| {});
        assert_bit_identical(name, &carry, &lean);
        assert!(
            lean.dense_solve_lean_solves > 0,
            "{name}: no FTRAN routed dense — the gate would be vacuous on this fixture"
        );
    }
}

#[test]
fn the_lean_path_holds_under_devex_and_the_gather_sweep() {
    for name in ["25fv47.mps", "80bau3b.mps", "node-lp-mcsched-s0-d10.mps"] {
        let lp = load(name);
        let devex = |o: &mut Options| o.edge_weight = EdgeWeightMode::DualDevex;
        let gather = |o: &mut Options| o.row_choice_sweep = ChuzrSweep::Gather;
        let carry = solve_arm(&lp, false, devex);
        assert_eq!(carry.status, Status::Optimal, "{name}/devex: must solve");
        assert_bit_identical(
            &format!("{name}/devex"),
            &carry,
            &solve_arm(&lp, true, devex),
        );
        let carry = solve_arm(&lp, false, gather);
        assert_eq!(carry.status, Status::Optimal, "{name}/gather: must solve");
        assert_bit_identical(
            &format!("{name}/gather"),
            &carry,
            &solve_arm(&lp, true, gather),
        );
    }
}

#[test]
fn the_lean_path_holds_on_a_tall_root() {
    let name = "seymour_root";
    let Some(path) = find_in_cache("node-lp-work", &format!("{name}.mps")) else {
        let note = format!(
            "node-lp-work/{name}.mps not found in the test instance cache — run \
             `cargo run -p einheit --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)"
        );
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("{note}; skipping");
        return;
    };
    let lp =
        parse_mps(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}")))
            .unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let carry = solve_arm(&lp, false, |_| {});
    assert_eq!(
        carry.status,
        Status::Optimal,
        "{name}: the carry must solve"
    );
    let lean = solve_arm(&lp, true, |_| {});
    assert_bit_identical(name, &carry, &lean);
    assert!(
        lean.dense_solve_lean_solves > 0,
        "{name}: no dense solve on a tall root"
    );
}
