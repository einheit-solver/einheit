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
//! * **PA-1 — the compiled default** ([`price_accumulate_default_is_pinned`]): ON since ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75)
//!   (Cruise 0.9241); a flip back lands here deliberately, `lp.simplex.method.dual.price_accumulate = false` stays the
//!   pre-flip carry.
//! * **PA-2 — same optimum + fires** ([`price_accumulate_fires_and_reaches_same_optimum`]): on
//!   25fv47 (whose ρ comes back dense — both the tracked and the untracked arm are exercised, and
//!   the sweep above 0.75) and adlittle the lever forms projections (`price_accumulate_projections
//!   > 0` on, `== 0` off — guard-only) and reaches the same optimum, feasible.
//! * **PA-3 — greenbea (slow, `#[ignore]`)** ([`price_accumulate_holds_optimum_at_scale`]): 88% of
//!   its columns are stored unsorted (the case the rank-order contract was written for), so a
//!   row-order sum re-associates the most here. `--run-ignored` lane.
//!
//! Presolve is pinned **off** on every solve here, so the gate measures the projection alone.

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::Solution;
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

/// The dual+DSE carry (`Options::default()`), presolve pinned off, toggling only the projection.
fn dual(lp: &Lp, price_accumulate: bool) -> Solution {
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

/// **PA-1.** The shipped default is `true` (ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75) — Cruise 0.9241, Sprint 0.9456, 22/22 same
/// optimum). A flip back lands here deliberately; `lp.simplex.method.dual.price_accumulate = false` is the pre-flip carry.
#[test]
fn price_accumulate_default_is_pinned() {
    assert!(
        Options::default().price_accumulate,
        "price_accumulate is part of the compiled carry since ADR 0055 (row-wise PRICE by plain accumulation, the column sweep only above 0.75) — it must be ON by default \
         (the verified Cruise ship-gate win); the rank-ordered arms stay selectable"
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
