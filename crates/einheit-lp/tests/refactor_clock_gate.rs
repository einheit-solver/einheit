//! **synthetic-clock refactorize trigger — correctness gate.** The clock (eta-nnz vs
//! base-fill rebuild condition beside the eta-count budget) is **the compiled default at α = 2**
//! since ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default); [`SparseLu::refactor_clock_off`] / `lp.simplex.factorization.refactor_clock = "off"` reach the disarmed
//! pre-carry (the A arm of history). More/earlier rebuilds change the FT-update chains → a
//! different (legitimately moving) pivot path, so the flip earned the two-arm same-optimum +
//! non-vacuity gate + the Sprint ABBA (B/A 0.9362); the wall verdict lives in the experiment,
//! never here.

mod common;

use common::{FeasBand, assert_same_optimum, fixture};
use einheit_lp::basis::SparseLu;
use einheit_lp::simplex::{Options, PresolveMode, solve_with_basis};
use einheit_lp::solution::{Solution, Status};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense};

/// The three arms: `None` = the no-flag default (clocked at α=2 since ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)),
/// `Some(Some(a))` = an explicit ratio, `Some(None)` = disarmed (the pre-carry).
fn solve_arm(lp: &Lp, clock: Option<Option<f64>>) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let basis = match clock {
        Some(Some(a)) => SparseLu::new(lp.num_rows()).refactor_clock(a),
        Some(None) => SparseLu::new(lp.num_rows()).refactor_clock_off(),
        None => SparseLu::new(lp.num_rows()),
    };
    solve_with_basis(lp, &opts, basis)
}

/// A banded LP big enough to run a real eta chain between rebuilds.
fn band_lp(n: usize) -> Lp {
    let m = n;
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for i in 0..m {
            let d = i.abs_diff(j);
            if d <= 2 {
                row_idx.push(i);
                val.push(if d == 0 { 3.0 } else { 1.0 });
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "refactor-clock-gate-band".into(),
        sense: Sense::Minimize,
        obj: vec![1.0; n],
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; n],
        col_upper: vec![f64::INFINITY; n],
        row_lower: vec![1.0; m],
        row_upper: vec![f64::INFINITY; m],
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// **Non-vacuity + same-optimum.** A tight clock (α = 0.05: rebuild once the eta file carries 5%
/// of the base fill) must force strictly more rebuilds than the DISARMED pre-carry — the
/// public `refactorizes` counter is the observable — while the objective stays that carry's
/// optimum.
#[test]
fn tight_clock_fires_and_holds_the_optimum() {
    let lp = band_lp(60);
    let disarmed = solve_arm(&lp, Some(None));
    let clocked = solve_arm(&lp, Some(Some(0.05)));

    assert_eq!(disarmed.status, Status::Optimal);
    assert_eq!(clocked.status, Status::Optimal);
    assert!(
        clocked.refactorizes > disarmed.refactorizes,
        "alpha=0.05 must force strictly more rebuilds than the disarmed carry ({} !> {}) — \
         otherwise the same-optimum arm is vacuous",
        clocked.refactorizes,
        disarmed.refactorizes
    );
    assert_same_optimum("band-60", &lp, &disarmed, &clocked, FeasBand::Absolute);
}

/// **Default-pinning (ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)).** The no-flag default must behave exactly as an explicit α = 2 —
/// identical status/objective/iterations/rebuilds — so a silent re-default cannot make the ABBA's
/// two arms the same lever (the default-flip drift trap).
#[test]
fn no_flag_default_is_the_alpha_2_clock() {
    let lp = band_lp(60);
    let default_arm = solve_arm(&lp, None);
    let explicit = solve_arm(&lp, Some(Some(2.0)));
    assert_eq!(default_arm.status, explicit.status);
    assert_eq!(
        default_arm.objective.to_bits(),
        explicit.objective.to_bits()
    );
    assert_eq!(default_arm.iters, explicit.iters);
    assert_eq!(default_arm.refactorizes, explicit.refactorizes);
}

/// **Same-optimum, fast roster**: the shipped clocked default vs the disarmed pre-carry.
#[test]
fn clock_reaches_same_optimum_on_the_fast_roster() {
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let disarmed = solve_arm(&lp, Some(None));
        let clocked = solve_arm(&lp, None);
        assert_same_optimum(name, &lp, &disarmed, &clocked, FeasBand::Absolute);
    }
}

/// **Same-optimum, hard tier** (nightly `--run-ignored all`): the ill-conditioned instances where
/// a rebuild-cadence change would actually show. Relative band (greenbea's ~1e4 row activities).
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn clock_holds_the_optimum_at_scale() {
    for name in ["25fv47.mps", "greenbea.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let disarmed = solve_arm(&lp, Some(None));
        let clocked = solve_arm(&lp, None);
        assert_eq!(
            disarmed.status,
            Status::Optimal,
            "{name}: the disarmed carry must be Optimal"
        );
        assert_same_optimum(name, &lp, &disarmed, &clocked, FeasBand::Relative);
    }
}
