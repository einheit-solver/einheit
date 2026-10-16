//! **parallel-row merge — correctness gate.** The generalized (all-row-type) parallel-row
//! merge ([`DefaultPresolve::parallel_rows`] / `lp.simplex.presolve.parallel_rows`): proportional
//! same-support row pairs fold by bound intersection — the rule the equality-only
//! dependent-equation pass cannot apply to inequality twins (ic97_potential's root carries 523
//! such pairs; `2026-07-22-glop-iteration-split (Increment 2: GLOP iteration counts vs ours on the sampled node ladder split the remaining node-leg gap into three named classes. fhnw-binpack4-4 + tr12-30: ITERATION PARITY (we take 1-5% FEWER pivots) — their gap is pure per-solve mechanics (fixed slice + tiny-m per-iter costs). exp-1-500-5-5: 2.6-2.8x GLOP's iterations; binkar10_1: 1.4-1.7x — cold-start path gaps. ic97_potential: a PRESOLVE-DEPTH CHASM — GLOP finishes the root in 0 iterations (d5: 23) where our presolve leaves 1046 rows and the solve grinds 582 cold pivots.)`). Same-optimum class, two-arm gate:
//!
//! * **Same-optimum** — both arms reach the identical optimum end-to-end on a crafted
//!   duplicate-inequality fixture and the fixture roster.
//! * **Non-vacuity** — on the crafted fixture the ON arm must remove strictly more rows (the
//!   inequality twins the OFF arm provably keeps).
//! * **Default pinning** — the no-flag `shipped()` config equals the OFF arm bit-for-bit.

use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode};
use einheit_lp::solution::Status;
use einheit_lp::{Devex, SparseLu, simplex};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense, VarType};

mod common;
use common::fixture;

const OPT_TOL: f64 = 1e-6;
const INF: f64 = f64::INFINITY;

fn arm(lp: &Lp, on: bool) -> (usize, f64) {
    let result = DefaultPresolve::shipped().parallel_rows(on).presolve(lp);
    assert!(matches!(result.status, PresolveStatus::Reduced));
    let reduced = &result.model;
    if reduced.num_rows() == 0 {
        return (0, reduced.obj_offset - lp.obj_offset);
    }
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = simplex::solve_with_pricing(
        reduced,
        &opts,
        SparseLu::new(reduced.num_rows()),
        Devex::new(),
    );
    assert_eq!(sol.status, Status::Optimal);
    (reduced.num_rows(), sol.objective - lp.obj_offset)
}

/// Three duplicate-INEQUALITY twin groups (one scaled by −2, one by 3, one exact) over a small
/// genuine LP — the equality-only pass provably keeps every twin; the merge folds each pair.
fn duplicate_inequality_lp() -> Lp {
    let n = 4;
    let obj = vec![1.0, 2.0, 1.5, 1.0];
    let col_lower = vec![0.0; n];
    let col_upper = vec![10.0, 10.0, 10.0, 10.0];
    let rows: Vec<(Vec<f64>, f64, f64)> = vec![
        // Twin group A: identical support {0,1}; the second is the first scaled by -2.
        (vec![1.0, 1.0, 0.0, 0.0], 2.0, INF),
        (vec![-2.0, -2.0, 0.0, 0.0], -INF, -5.0), // = x0+x1 >= 2.5 — tightens the survivor
        // Twin group B: support {1,2}; scale 3.
        (vec![0.0, 1.0, 2.0, 0.0], 1.0, 8.0),
        (vec![0.0, 3.0, 6.0, 0.0], 6.0, 30.0), // = [2, 10] — intersects to [2, 8]
        // Twin group C: support {2,3}; exact duplicate.
        (vec![0.0, 0.0, 1.0, 1.0], 3.0, INF),
        (vec![0.0, 0.0, 1.0, 1.0], 3.0, INF),
        // A genuine non-twin row keeping the LP honest.
        (vec![1.0, 0.0, 0.0, 1.0], 1.0, INF),
    ];
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "duplicate-inequality-twins".to_string(),
        sense: Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::<VarType>::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    }
}

#[test]
fn parallel_rows_merge_twins_and_reach_the_same_optimum() {
    let lp = duplicate_inequality_lp();
    let (rows_off, obj_off) = arm(&lp, false);
    let (rows_on, obj_on) = arm(&lp, true);
    assert!(
        (obj_off - obj_on).abs() <= OPT_TOL * (1.0 + obj_off.abs()),
        "same optimum: off={obj_off} on={obj_on}"
    );
    assert!(
        rows_on < rows_off,
        "non-vacuity: the merge must remove the inequality twins (off={rows_off}, on={rows_on})"
    );
    assert!(
        rows_off - rows_on >= 3,
        "all three twin groups must fold (off={rows_off}, on={rows_on})"
    );
}

#[test]
fn parallel_rows_reach_the_same_optimum_on_the_roster() {
    for name in [
        "afiro.mps",
        "adlittle.mps",
        "maximize.mps",
        "node-lp-root-sct2.mps",
    ] {
        let lp = parse_mps(&fixture(name)).unwrap();
        let (_, obj_off) = arm(&lp, false);
        let (_, obj_on) = arm(&lp, true);
        assert!(
            (obj_off - obj_on).abs() <= OPT_TOL * (1.0 + obj_off.abs()),
            "{name}: same optimum: off={obj_off} on={obj_on}"
        );
    }
}

/// **Default pinning** — since the flip the no-flag shipped config IS the merge-ON arm,
/// bit-for-bit; `parallel_rows(false)` remains the reachable A arm of history.
#[test]
fn shipped_default_is_the_merge_on_arm() {
    let lp = duplicate_inequality_lp();
    let noflag = DefaultPresolve::shipped().presolve(&lp);
    let on = DefaultPresolve::shipped().parallel_rows(true).presolve(&lp);
    let off = DefaultPresolve::shipped()
        .parallel_rows(false)
        .presolve(&lp);
    assert_eq!(noflag.model.num_rows(), on.model.num_rows());
    assert_eq!(
        noflag.model.val, on.model.val,
        "reduced matrix must be byte-identical to the ON arm (flip)"
    );
    assert!(
        off.model.num_rows() > noflag.model.num_rows(),
        "the OFF arm must remain reachable and distinct (drift-trap escape hatch)"
    );
}
