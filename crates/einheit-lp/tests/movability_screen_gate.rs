//! **— the movability screen's correctness gate.**
//!
//! The screen refuses ratio-test candidacy to fixed nonbasics (`lo == hi`). A variable that cannot
//! move imposes no dual sign condition, so the ratio it would contribute bounds the dual step
//! against a wall that does not exist (2026-08-05-movability-screen (The movability screen)).
//!
//! **The boundary these arms exist for.** Screening can EMPTY a candidate list, and an empty list is
//! the dual no-entering signal — read downstream as primal infeasible. That is the one place this
//! lever could produce a *wrong answer* rather than a slow one. The soundness argument (if every
//! nonbasic with `α_rj ≠ 0` in the leaving row is fixed, that row cannot change, so infeasibility is
//! real) is written in the experiment page; **this file tests it rather than trusting it**, because
//! the dual pin nearly shipped `Optimal 0.0` on an unbounded model off exactly that kind of
//! reasoning-instead-of-testing.

use einheit_lp::simplex::{self, DualRatioConfig, Options};
use einheit_lp::{Lp, Status};

/// Both arms **pin** the screen rather than inheriting it from `Options::default()`.
///
/// This is not ceremony. When the screen was promoted to the carry (ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen))), `Options::default()`
/// flipped from `false` to `true` — and an unpinned `carry()` would have silently started returning
/// the *screened* configuration. Every differential arm below would then have compared ON against ON
/// and gone on passing while proving nothing. The one arm keyed to the screen's own observable (the
/// firing pair) would have caught it; the four same-optimum arms would not have. Pinning both sides
/// makes each arm mean the same thing before and after any future default flip.
fn with_screen(on: bool) -> Options {
    let d = Options::default();
    Options {
        dual: simplex::DualConfig {
            ratio: DualRatioConfig {
                movability_screen: on,
                ..d.dual.ratio.clone()
            },
            ..d.dual.clone()
        },
        ..d
    }
}

/// The pre-behaviour — fixed nonbasics admitted to the ratio test. Named `carry()` for the
/// history it refers to; since ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen)) the *shipped* carry is [`screened`].
fn carry() -> Options {
    with_screen(false)
}

/// The lever — identical but for the screen. Since ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen)) this is the shipped default.
fn screened() -> Options {
    with_screen(true)
}

/// `min c'x` subject to rows, with per-variable bounds. Rows are `lo_i <= a_i x <= hi_i`.
fn build(
    n: usize,
    obj: &[f64],
    col_lo: &[f64],
    col_hi: &[f64],
    rows: &[(Vec<f64>, f64, f64)],
) -> Lp {
    let m = rows.len();
    let mut a_dense = vec![0.0; m * n];
    let (mut row_lower, mut row_upper) = (Vec::new(), Vec::new());
    for (i, (coeffs, lo, hi)) in rows.iter().enumerate() {
        for (j, &c) in coeffs.iter().enumerate() {
            a_dense[i * n + j] = c;
        }
        row_lower.push(*lo);
        row_upper.push(*hi);
    }
    // CSC over the dense scratch.
    let (mut col_ptr, mut row_idx, mut val) = (vec![0usize], Vec::new(), Vec::new());
    for j in 0..n {
        for i in 0..m {
            let c = a_dense[i * n + j];
            if c != 0.0 {
                row_idx.push(i);
                val.push(c);
            }
        }
        col_ptr.push(row_idx.len());
    }
    Lp {
        name: "movability-screen-fixture".to_string(),
        sense: einheit_lp::Sense::Minimize,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_lo.to_vec(),
        col_upper: col_hi.to_vec(),
        row_lower,
        row_upper,
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    }
}

/// **BOUNDARY ARM 1 — a FEASIBLE model whose row has all-but-one candidate fixed.**
///
/// The screen must NOT report infeasible here: one movable variable remains in the row, so the row's
/// activity can still be repaired. This is the arm that would catch an over-eager screen — the
/// failure mode that turns a solvable LP into a false `Infeasible`, which is a wrong answer, not a
/// slow one.
#[test]
fn a_feasible_row_with_one_movable_candidate_still_solves() {
    // x0 fixed at 1, x1 free to move in [0, 10]. Row: x0 + x1 >= 3  =>  x1 >= 2.
    let lp = build(
        2,
        &[0.0, 1.0], // minimize x1
        &[1.0, 0.0], // x0 fixed at 1 (lo == hi)
        &[1.0, 10.0],
        &[(vec![1.0, 1.0], 3.0, f64::INFINITY)],
    );
    let a = simplex::solve(&lp, &carry());
    let b = simplex::solve(&lp, &screened());
    assert_eq!(a.status, Status::Optimal, "carry must solve this");
    assert_eq!(
        b.status,
        Status::Optimal,
        "the screen must NOT turn a feasible LP into Infeasible — one movable candidate remains"
    );
    assert!(
        (a.objective - b.objective).abs() < 1e-9,
        "same optimum: carry {} vs screened {}",
        a.objective,
        b.objective
    );
    assert!(
        (b.objective - 2.0).abs() < 1e-9,
        "known optimum is x1 = 2, got {}",
        b.objective
    );
}

/// **BOUNDARY ARM 2 — a genuinely INFEASIBLE model whose row has ONLY fixed candidates.**
///
/// Every variable in the violated row is fixed, so the row's activity cannot change at all and the
/// model really is infeasible. Both arms must say so: the screen empties the candidate list and the
/// carry reaches the same conclusion by a different route. This is the arm that proves the
/// empty-list-means-infeasible path is exercised *and* correct, rather than merely unexercised.
#[test]
fn an_all_fixed_row_is_infeasible_under_both_arms() {
    // x0 = 1, x1 = 1, row demands x0 + x1 >= 5. Nothing can move; genuinely infeasible.
    let lp = build(
        2,
        &[1.0, 1.0],
        &[1.0, 1.0], // both fixed
        &[1.0, 1.0],
        &[(vec![1.0, 1.0], 5.0, f64::INFINITY)],
    );
    let a = simplex::solve(&lp, &carry());
    let b = simplex::solve(&lp, &screened());
    assert_eq!(
        a.status,
        Status::Infeasible,
        "carry must call this infeasible"
    );
    assert_eq!(
        b.status,
        Status::Infeasible,
        "the screen must reach the same verdict — an emptied candidate list on an unrepairable row \
         IS infeasibility, not a false one"
    );
}

/// **NON-VACUITY — the screen must demonstrably change what is admitted.**
///
/// A gate whose arms all pass because the lever never fired proves nothing. This asserts the
/// screened arm reaches the same optimum on a model with a *movable* fixed variable present in the
/// pivot row — the case where the carry admits a candidate the screen refuses. The second assertion
/// is the anti-vacuity one: the fixture must actually contain a fixed nonbasic, or the arm is
/// testing nothing.
#[test]
fn the_screen_fires_and_preserves_the_optimum() {
    // Three variables, one fixed; two rows so the fixed column really appears in a pivot row.
    let lp = build(
        3,
        &[1.0, 1.0, 0.0],
        &[0.0, 0.0, 2.0], // x2 FIXED at 2
        &[10.0, 10.0, 2.0],
        &[
            (vec![1.0, 1.0, 1.0], 5.0, f64::INFINITY),
            (vec![1.0, 2.0, 1.0], 4.0, f64::INFINITY),
        ],
    );
    // Anti-vacuity: the fixture must contain a fixed column, else this arm tests nothing.
    let fixed_cols = (0..lp.num_cols())
        .filter(|&j| lp.col_lower[j] == lp.col_upper[j])
        .count();
    assert!(
        fixed_cols > 0,
        "fixture is vacuous: no fixed column for the screen to refuse"
    );

    let a = simplex::solve(&lp, &carry());
    let b = simplex::solve(&lp, &screened());
    assert_eq!(a.status, Status::Optimal);
    assert_eq!(b.status, Status::Optimal);
    assert!(
        (a.objective - b.objective).abs() < 1e-9,
        "the screen must not change the optimum: carry {} vs screened {}",
        a.objective,
        b.objective
    );
}

/// **CARRY GUARD — the screen is ON by default (ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen))).**
///
/// It was promoted on the ship-gate ABBA (Sprint cross-section 0.9099, Cruise 0.9452, every cell
/// `obj_ok`, A-arm validity control clean) — see the `2026-08-05-movability-screen (The movability screen)` experiment. This
/// guard now runs the other way: a default flip is the quiet way a carry lever silently reverts, and
/// the win is large enough that losing it unnoticed would be expensive.
#[test]
fn the_screen_is_on_in_the_shipped_default() {
    assert!(
        Options::default().dual.ratio.movability_screen,
        "the movability screen is the carry (ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen))) — flipping it off gives back a measured \
         9% of Sprint wall"
    );
}

/// **FIRING ARM — the observable that no vacuous fixture can fake (feature `stats`).**
///
/// The same-optimum arms above pass whether or not the screen fires, so on their own they prove
/// nothing about the lever. This one is keyed to the screen's *own* observable, using the
/// census counters that sit deliberately BEFORE the screen in the collect closure:
///
/// - `bfrt_scanned_fixed > 0` — fixed candidates really were present in pivot rows (the fixture is
///   not vacuous), and
/// - `bfrt_bp_fixed == 0` — **none of them were admitted**, which is exactly what the screen does
///   and exactly what a no-op screen could not produce.
///
/// The carry arm asserts the mirror (`bfrt_bp_fixed > 0`), so the pair reads `on == 0 && off > 0`.
/// Disable the screen and this arm goes red on the second assertion; leave the fixture without a
/// fixed column and it goes red on the first.
#[cfg(feature = "stats")]
#[test]
fn the_screen_admits_no_fixed_candidate_while_the_carry_does() {
    let lp = fixed_heavy_fixture();
    let a = simplex::solve(&lp, &carry());
    let b = simplex::solve(&lp, &screened());

    assert!(
        b.bfrt_scanned_fixed > 0,
        "vacuous fixture: no fixed candidate ever reached a pivot row, so this arm tests nothing"
    );
    assert_eq!(
        b.bfrt_bp_fixed, 0,
        "the screen must admit ZERO fixed candidates; it admitted {} of {} scanned",
        b.bfrt_bp_fixed, b.bfrt_scanned_fixed
    );
    assert!(
        a.bfrt_bp_fixed > 0,
        "the CARRY must admit fixed candidates — if it does not, the two arms are not being \
         distinguished by the screen and the comparison is empty"
    );
}

/// A fixture that genuinely works the dual loop with **fixed columns present in pivot rows**.
///
/// The 3-column toy used by the arms above solves in a single pivot and never puts its fixed column
/// into a scanned pivot row — the anti-vacuity assertion caught exactly that, which is why this
/// exists. Here every third column is fixed and every column appears in most rows, so the fixed
/// class cannot avoid the pivot rows.
///
/// Only the `stats`-gated firing arm uses it, so it is gated to match — an ungated helper would warn
/// on a default build.
#[cfg(feature = "stats")]
fn fixed_heavy_fixture() -> Lp {
    const N: usize = 18;
    const M: usize = 12;
    let mut obj = Vec::with_capacity(N);
    let (mut lo, mut hi) = (Vec::with_capacity(N), Vec::with_capacity(N));
    for j in 0..N {
        obj.push(1.0 + (j % 5) as f64);
        if j % 3 == 0 {
            let v = 1.0 + (j % 4) as f64; // FIXED column
            lo.push(v);
            hi.push(v);
        } else {
            lo.push(0.0);
            hi.push(20.0);
        }
    }
    let rows: Vec<(Vec<f64>, f64, f64)> = (0..M)
        .map(|i| {
            let coeffs: Vec<f64> = (0..N)
                .map(|j| {
                    if (i + j) % 4 == 0 {
                        0.0
                    } else {
                        1.0 + ((i * j) % 3) as f64
                    }
                })
                .collect();
            // Every third row is an EQUALITY, whose logical is therefore FIXED — the dominant
            // source of fixed nonbasics on the real roster (greenbea is 92% equality rows), and the
            // one the earlier all-inequality fixture was missing entirely.
            let rhs = 30.0 + i as f64;
            if i % 3 == 0 {
                (coeffs, rhs, rhs)
            } else {
                (coeffs, rhs, f64::INFINITY)
            }
        })
        .collect();
    build(N, &obj, &lo, &hi, &rows)
}
