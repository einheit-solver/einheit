//! **primal start-construction (crash) — correctness gate.** With [`Options::start_crash`] on
//! under the [`Driver::Primal`] driver, the solve replaces the all-logical starting basis with a
//! nonsingular structural crash basis (a network spanning forest + Hellerman–Rarick singleton
//! cascade) before the first factorization. The crash changes the starting vertex and so the pivot
//! path, but must
//! never change the answer — a same-optimum path change (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)), not byte-identity — so it
//! uses the two-arm same-optimum + non-vacuity gate, not the exact-`==` reachable-set test.
//!
//! The two arms:
//! - **same-optimum**: primal+crash (challenger) reaches the primal-no-crash oracle's optimum, and
//!   the standard shipped carry's (dual) optimum, within `OPT_TOL`, on a feasible point;
//! - **non-vacuity**: the guard-only [`Solution::crash_seated`] counter is `> 0` with the crash on
//!   and exactly `0` with it off — proving the construction genuinely fired and seated a nonzero
//!   number of structural columns.
//!
//! Default-off + primal-only (the node-shape method race, charter): the dual carry never reads
//! the flag, pinned here. The node-ladder wall verdict lives in the `node-shape-race-1203`
//! experiment, never in this gate.

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::simplex::{Driver, Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense};

/// Solve with the **primal** driver and the crash on/off (presolve off so the roster models are
/// solved as-is and the crash sees the raw structural columns). This is the lever's own A/B: OFF is
/// the primal-alone oracle, ON is primal+crash.
fn primal_arm(lp: &Lp, crash: bool) -> Solution {
    let opts = Options {
        driver: Driver::Primal,
        presolve: PresolveMode::Off,
        start_crash: crash,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// The **standard shipped carry** (dual driver, default composition), presolve off — the definitive
/// same-optimum oracle the charter names ("primal+start must reach the standard oracle's optimum").
fn dual_carry(lp: &Lp) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// A **network / difference-constraint LP** — the exact shape the crash targets (`x_i − x_j`
/// columns, ±1 incidence). A path graph of `n` nodes with `n−1` difference constraints; the crash's
/// forest + singleton cascade builds the spanning-tree basis, so `crash_seated` is guaranteed `> 0`.
/// Small enough for PR CI, structural enough that the crash genuinely fires.
fn difference_constraint_lp(n: usize) -> Lp {
    // Variables x_0..x_{n-1}, cost = index (a non-degenerate objective). Constraints
    // x_{i+1} − x_i ≤ 1 for i in 0..n-1 (row i has +1 in col i+1, −1 in col i). Bounds 0 ≤ x ≤ 10.
    let m = n - 1;
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        // Column j appears in row j-1 (as +1, the x_{i+1} term) and row j (as −1, the x_i term).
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
        name: "start-crash-gate-diffcon".into(),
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

/// **Same-optimum, fast roster.** The primal-no-crash oracle vs the primal+crash challenger on the
/// small Netlib set: the crash changes the pivot path; the optimum may not move.
#[test]
fn crash_reaches_same_optimum_on_the_fast_roster() {
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = primal_arm(&lp, false);
        let challenger = primal_arm(&lp, true);
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Absolute);
        // And it must reach the *shipped carry's* optimum too (the standard oracle).
        assert_same_optimum(name, &lp, &dual_carry(&lp), &challenger, FeasBand::Absolute);
    }
}

/// **Non-vacuity + same-optimum on the network shape.** On the difference-constraint LP the crash
/// must genuinely seat structural columns — the guard-only [`Solution::crash_seated`] counter is
/// `> 0` with the crash on and exactly `0` off — while the optimum holds.
#[test]
fn crash_fires_and_holds_the_optimum_on_a_difference_constraint_lp() {
    let lp = difference_constraint_lp(64);
    let off = primal_arm(&lp, false);
    let on = primal_arm(&lp, true);
    assert_eq!(off.status, Status::Optimal);
    assert_eq!(on.status, Status::Optimal);
    assert_lever_fired(
        on.crash_seated as u64,
        off.crash_seated as u64,
        "primal start-construction crash on a difference-constraint LP",
    );
    assert_same_optimum("diffcon-64", &lp, &off, &on, FeasBand::Absolute);
    // The standard carry agrees on the optimum.
    assert_same_optimum("diffcon-64", &lp, &dual_carry(&lp), &on, FeasBand::Absolute);
}

/// **Non-vacuity + rank-safety at scale (a large network).** A 2000-node difference-constraint LP:
/// the crash must build a large spanning-forest basis (`crash_seated` in the hundreds+), reach the
/// carry's optimum, and — critically — do so with **zero singular repairs**, i.e. the
/// construction is nonsingular *by construction* (a rank-deficient crash basis is the ~4 s
/// exact-repair regression this whole design exists to avoid). Fast because network LPs solve fast.
#[test]
fn crash_is_rank_safe_and_holds_optimum_at_scale() {
    let lp = difference_constraint_lp(2000);
    let off = primal_arm(&lp, false);
    let on = primal_arm(&lp, true);
    assert_eq!(off.status, Status::Optimal);
    assert_eq!(on.status, Status::Optimal);
    assert_lever_fired(
        on.crash_seated as u64,
        off.crash_seated as u64,
        "primal start-construction crash on a 2000-node difference-constraint LP",
    );
    assert_eq!(
        on.singular_repairs, 0,
        "the crash construction must be nonsingular BY CONSTRUCTION — a singular repair here \
         means the seating went rank-deficient (the ~4 s exact-repair regression this avoids)"
    );
    assert_same_optimum("diffcon-2000", &lp, &off, &on, FeasBand::Absolute);
    assert_same_optimum(
        "diffcon-2000",
        &lp,
        &dual_carry(&lp),
        &on,
        FeasBand::Absolute,
    );
}

/// **Default-pinning (carry sacrosanct).** The no-flag default must NOT crash — `start_crash` is
/// off by default, and even an explicit `lp.simplex.method.primal.start_crash` is **primal-only**: the dual carry ignores
/// it (`crash_seated == 0`), so the shipped default can never silently gain a crash. This pins the A
/// arm of the node-shape race (the default-flip drift trap).
#[test]
fn default_and_dual_carry_never_crash() {
    assert!(
        !Options::default().start_crash,
        ": the primal start-construction crash is default-off (carry sacrosanct)"
    );
    let lp = difference_constraint_lp(48);
    // The shipped default (dual carry) never crashes.
    let carry = dual_carry(&lp);
    assert_eq!(
        carry.crash_seated, 0,
        "the dual carry must never run the crash construction"
    );
    // An explicit start_crash under the DUAL driver is ignored (primal-only) — the dual carry stays
    // byte-untouched, and the counter proves the branch was not taken.
    let dual_with_flag = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            start_crash: true,
            ..Options::default() // driver stays Dual
        },
    );
    assert_eq!(
        dual_with_flag.crash_seated, 0,
        "start_crash under the dual driver must be a no-op (the crash is primal-only)"
    );
    assert_eq!(
        dual_with_flag.objective.to_bits(),
        carry.objective.to_bits(),
        "start_crash must not perturb the dual carry — byte-identical objective"
    );
    assert_eq!(
        dual_with_flag.iters, carry.iters,
        "dual carry iters unchanged by the flag"
    );
    // The no-flag primal is also crash-free (the OFF arm of the lever's own A/B).
    let primal_off = primal_arm(&lp, false);
    assert_eq!(
        primal_off.crash_seated, 0,
        "primal without --set lp.simplex.method.primal.start_crash=true must never crash (the A arm of the ABBA)"
    );
}

// NOTE — the crash is a *primal-driver* start-construction, so its correctness at scale is gated on
// **network shapes** (`difference_constraint_lp`, fast under the primal) rather than the large
// ill-conditioned Netlib LPs (25fv47/greenbea) where the *primal driver itself* is pathologically
// slow (the dual carry's turf). Correctness on the **real node-LP corpus** (the cached ladder)
// is validated by the node-shape-race-1203 ABBA harness, which asserts every arm reaches the same
// optimum and the crash arm fires zero singular repairs across the whole ladder — that is the
// node-instance same-optimum coverage the charter's gate calls for.
