//! **The row-wise accumulate PRICE correctness gate.**
//!
//! `Options::price_accumulate` forms the pivot row `α = ρᵀ[A | −I]` row-wise by plain
//! accumulation (the same row-wise PRICE shape HiGHS runs): a touched-bitset arm while `ρ` is hyper-sparse, an
//! untracked dense-α fold up to `PRICE_COL_DENSITY` (0.75), the column sweep above. Each `α_j` is
//! summed in row order rather than the column's storage order, so the arm is **not
//! bit-identical** to the carry's rank-ordered scatter — tie-adjacent ratio-test picks may flip
//! (Category-B). The correctness contract is **same optimum**, never iteration/wall counts
//! (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Every assertion here is observable: status, objective, feasibility, and the
//! public `price_accumulate_projections` counter.
//!
//! * **PA-2 — same optimum + fires** ([`price_accumulate_fires_and_reaches_same_optimum`]): on
//!   25fv47 (whose ρ comes back dense — both the tracked and the untracked arm are exercised, and
//!   the sweep above 0.75) and adlittle the lever forms projections (`price_accumulate_projections
//!   > 0` on, `== 0` off — guard-only) and reaches the same optimum, feasible.
//! * **PA-3 — greenbea (slow, `#[ignore]`)** ([`price_accumulate_holds_optimum_at_scale`]): 88% of
//!   its columns are stored unsorted (the case the rank-order contract was written for), so a
//!   row-order sum re-associates the most here. `--run-ignored` lane.
//!
//! Presolve is pinned **off** on every solve here, so the gate measures the projection alone.

use crate::common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Solution;
use einheit::model::Model;
use einheit::model::mps::parse_mps;

/// The dual+DSE carry (`Options::default()`), presolve pinned off, toggling only the projection.
fn dual(lp: &Model, price_accumulate: bool) -> Solution {
    solve(
        lp,
        &Options {
            price_accumulate,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

fn gate(name: &str, band: FeasBand) {
    let lp = parse_mps(&fixture(name)).unwrap_or_else(|e| panic!("{name} must parse: {e:?}"));
    let carry = dual(&lp, false);
    let armed = dual(&lp, true);
    assert_same_optimum(name, &lp, &carry, &armed, band);
    assert_lever_fired(
        armed.price_accumulate_projections,
        carry.price_accumulate_projections,
        &format!("{name}: row-wise accumulate projections"),
    );
}

/// **PA-2.** Same optimum + fires on the storm fixture and a small one.
#[test]
fn price_accumulate_fires_and_reaches_same_optimum() {
    gate("25fv47.mps", FeasBand::Relative);
    gate("adlittle.mps", FeasBand::Relative);
}

/// **PA-3.** greenbea — unsorted column storage on 88% of its columns; the re-association case.
#[test]
#[ignore = "slow (greenbea, two full dual solves); --run-ignored lane"]
fn price_accumulate_holds_optimum_at_scale() {
    gate("greenbea.mps", FeasBand::Relative);
}
