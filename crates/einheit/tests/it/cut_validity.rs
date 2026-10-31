//! The cut-validity gate, arm 1 (The lever-gate protocol — the correctness gate every non-bit-identical lever needs: a same-optimum oracle plus a non-vacuity arm proving the lever actually fired.): **a cut must never remove an
//! integer-feasible point** — checked in EXACT arithmetic. Every f64 is a dyadic rational, so
//! rationalizing the derived cut's coefficients and the candidate points makes the validity claim
//! decidable, not approximate: no tolerance can hide a cut that shaves the true optimum.
//!
//! Battery: deterministic pseudo-random single rows (pure-integer exhaustively enumerated;
//! mixed-integer with continuous coordinates at box corners and interior samples). The battery
//! also asserts its own **non-vacuity** — a generator that silently rejected every row, or that
//! only emitted never-violated cuts, would pass a bare validity sweep while testing nothing (the
//! vacuous-canary lesson), so we require both cuts produced AND separating cuts observed.

#![cfg(feature = "mip")]

use einheit::lp::{Lp, VarType};
use einheit::mip::cuts::{BaseRow, MirParams};
use einheit::model::LpBuilder;
use num_rational::BigRational;
use num_traits::Zero;

/// Tiny deterministic LCG — no wall clock, no `rand` dep; the battery is reproducible bit-for-bit.
struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    /// Uniform in `0..n`.
    fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }

    /// A "nice" fractional f64 in `(-bound, bound)` on a 1/16 grid — representable exactly, so
    /// the rational check is over the very numbers the separator saw.
    fn coef(&mut self, bound: i32) -> f64 {
        let grid = i64::from(self.below((bound as u32) * 32)) - i64::from(bound) * 16;
        grid as f64 / 16.0
    }
}

fn rat(f: f64) -> BigRational {
    BigRational::from_float(f).expect("finite f64")
}

/// Exact `Σ coefs·x − rhs ≤ 0`?
fn holds_exactly(cols: &[usize], coefs: &[f64], rhs: f64, x: &[f64]) -> bool {
    let mut acc = BigRational::zero();
    for (&j, &c) in cols.iter().zip(coefs) {
        acc += rat(c) * rat(x[j]);
    }
    acc <= rat(rhs)
}

fn boxed_lp(bounds: &[(f64, f64)], int_mask: &[bool]) -> Lp {
    let mut b = LpBuilder::new();
    for (i, &(lo, hi)) in bounds.iter().enumerate() {
        b.add_var(format!("v{i}"), 0.0, lo, hi);
    }
    let mut lp = b.build().unwrap();
    for (j, &is_int) in int_mask.iter().enumerate() {
        if is_int {
            lp.col_type[j] = VarType::Integer;
        }
    }
    lp
}

/// Enumerate every point of the battery grid for one instance: integer coordinates exhaustively,
/// continuous coordinates over {lo, hi, and two interior 1/4-grid samples} (the cut and row are
/// checked pointwise-exactly; the grid is the test's coverage knob, not a soundness assumption).
fn grid_points(bounds: &[(f64, f64)], int_mask: &[bool]) -> Vec<Vec<f64>> {
    let mut points: Vec<Vec<f64>> = vec![Vec::new()];
    for (j, &(lo, hi)) in bounds.iter().enumerate() {
        let coords: Vec<f64> = if int_mask[j] {
            let (l, h) = (lo as i64, hi as i64);
            (l..=h).map(|v| v as f64).collect()
        } else {
            vec![lo, lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.75, hi]
        };
        points = points
            .into_iter()
            .flat_map(|p| {
                coords.iter().map(move |&c| {
                    let mut q = p.clone();
                    q.push(c);
                    q
                })
            })
            .collect();
    }
    points
}

#[test]
fn mir_cuts_never_remove_a_feasible_grid_point_exact() {
    let mut rng = Lcg(0x999_1024);
    let params = MirParams::default();
    let mut cuts_produced = 0u32;
    let mut separating_cuts = 0u32;

    for _case in 0..400 {
        // 2–4 variables, each an integer box [0, 1..=4] or a continuous box [0, 1..=4].
        let n = 2 + rng.below(3) as usize;
        let mut bounds = Vec::with_capacity(n);
        let mut int_mask = Vec::with_capacity(n);
        for _ in 0..n {
            bounds.push((0.0, f64::from(1 + rng.below(4))));
            int_mask.push(rng.below(3) != 0); // ~2/3 integer
        }
        let lp = boxed_lp(&bounds, &int_mask);

        // One random ≤ row over all n columns, fractional 1/16-grid coefficients + RHS.
        let cols: Vec<usize> = (0..n).collect();
        let coefs: Vec<f64> = (0..n).map(|_| rng.coef(3)).collect();
        if coefs.iter().all(|&c| c == 0.0) {
            continue;
        }
        let rhs = rng.coef(6);

        // A separation point: random fractional coordinates inside the boxes.
        let x_star: Vec<f64> = bounds
            .iter()
            .map(|&(lo, hi)| lo + (hi - lo) * f64::from(rng.below(16)) / 16.0 + (hi - lo) / 32.0)
            .collect();

        let Some(base) = BaseRow::from_le_row(&lp, &cols, &coefs, rhs, &x_star) else {
            continue;
        };
        let Some(cut) = base.mir_cut(&lp, &params) else {
            continue;
        };
        cuts_produced += 1;
        if cut.violation(&x_star) > 0.0 {
            separating_cuts += 1;
        }

        // THE claim, exactly: every grid point of the box that satisfies the base row (exactly,
        // rationally) also satisfies the cut (exactly, rationally) — integrality only required of
        // the integer-masked coordinates, which the grid enumerates exhaustively.
        for p in grid_points(&bounds, &int_mask) {
            if holds_exactly(&cols, &coefs, rhs, &p)
                && !holds_exactly(&cut.cols, &cut.coefs, cut.rhs, &p)
            {
                panic!(
                    "MIR cut removes a base-feasible point:\n  row  {coefs:?} ≤ {rhs}\n  \
                     cut  {cut:?}\n  point {p:?}\n  bounds {bounds:?} int {int_mask:?}"
                );
            }
        }
    }

    // Non-vacuity of the battery itself: the sweep must have really exercised the generator.
    assert!(
        cuts_produced >= 50,
        "battery vacuous: only {cuts_produced} cuts produced"
    );
    assert!(
        separating_cuts >= 20,
        "battery never separates: {separating_cuts} of {cuts_produced} cuts cut off x*"
    );
}

/// The pool-level assertion the search will carry: a verified incumbent must respect every
/// pooled cut (ADR 0056 (the node LP view is (original model + global cut pool by reference)) — a violation names the bad cut).
#[test]
fn pool_respected_by_integer_optimum() {
    use einheit::mip::cuts::CutPool;
    let lp = boxed_lp(&[(0.0, 10.0), (0.0, 10.0)], &[true, false]);
    let base = BaseRow::from_le_row(&lp, &[0, 1], &[1.0, -1.0], 2.5, &[2.5, 0.0]).expect("bounded");
    let cut = base.mir_cut(&lp, &MirParams::default()).expect("in band");
    let mut pool = CutPool::new();
    pool.push(cut);
    pool.freeze();
    assert!(pool.is_frozen());
    // (2, 0) is integer-feasible for y − s ≤ 2.5 and must survive y − 2s ≤ 2.
    assert!(pool.respected_by(&[2.0, 0.0], 1e-9));
    // the fractional root point is legitimately cut off
    assert!(!pool.respected_by(&[2.5, 0.0], 1e-9));
}
