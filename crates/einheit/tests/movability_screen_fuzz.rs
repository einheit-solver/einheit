//! **— the movability screen's randomized differential fuzz (`lever-gate` arm 3).**
//!
//! The screen *reasons about the model* — it decides candidacy from `lo == hi` — and `lever-gate`
//! requires a randomized differential sweep for exactly that class of rule. Fixture arms prove the
//! cases you thought of; this proves the ones you did not.
//!
//! **What is compared.** For every generated LP, the carry and the screened arm must agree on
//! **status**, and on **objective** when both are `Optimal`. A disagreement is a wrong answer, not a
//! slow one — the screen may change *which* optimum is reached, never *what* the optimal value is,
//! and it must never turn a feasible model infeasible (nor an infeasible one feasible).
//!
//! **The generator deliberately targets the screen's blast radius**: fixed structural columns, fixed
//! logicals from equality rows, rows whose candidates are *entirely* fixed (the empty-candidate-list
//! boundary), and unbounded and infeasible shapes.
//!
//! Run the long sweep with `--ignored`; the default sweep stays CI-sized.

use einheit::lp::simplex::{self, DualRatioConfig, Options};
use einheit::lp::{Lp, Status};

/// Both arms **pin** the screen instead of inheriting it from `Options::default()`.
///
/// A differential fuzz is only evidence while its two arms actually differ. When ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen)) flipped
/// the default to `true`, an unpinned `carry()` would have returned the screened configuration too,
/// and this sweep would have compared a configuration against itself — reporting "no divergence"
/// across thousands of LPs while testing nothing at all. That failure is silent and reads exactly
/// like success, which is what makes it worth a named helper.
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

fn carry() -> Options {
    with_screen(false)
}

fn screened() -> Options {
    with_screen(true)
}

/// xorshift64* — a deterministic generator so any failure is reproducible from its seed alone.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    fn chance(&mut self, pct: usize) -> bool {
        self.below(100) < pct
    }
    /// A small integer coefficient, never zero.
    fn coeff(&mut self) -> f64 {
        let m = 1 + self.below(4);
        if self.chance(35) {
            -(m as f64)
        } else {
            m as f64
        }
    }
}

/// Generate one LP whose shape stresses the screen.
fn gen_lp(seed: u64) -> Lp {
    let mut r = Rng(seed | 1);
    let n = 3 + r.below(10);
    let m = 2 + r.below(8);

    let mut obj = Vec::with_capacity(n);
    let (mut col_lo, mut col_hi) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        obj.push(r.coeff());
        if r.chance(30) {
            // FIXED structural column — the population the equality census cannot see.
            let v = r.below(5) as f64;
            col_lo.push(v);
            col_hi.push(v);
        } else if r.chance(15) {
            // Free column: no bound at all, so the dual step can be unbounded.
            col_lo.push(f64::NEG_INFINITY);
            col_hi.push(f64::INFINITY);
        } else {
            col_lo.push(0.0);
            col_hi.push(1.0 + r.below(20) as f64);
        }
    }

    let mut a_dense = vec![0.0; m * n];
    let (mut row_lower, mut row_upper) = (Vec::with_capacity(m), Vec::with_capacity(m));
    for i in 0..m {
        // A row whose entries all sit on FIXED columns is the empty-candidate-list boundary: the
        // screen refuses every candidate in it, so the list empties and the no-entering signal fires.
        let all_fixed_row = r.chance(12);
        let mut any = false;
        for j in 0..n {
            let fixed_col = col_lo[j] == col_hi[j];
            let take = if all_fixed_row {
                fixed_col && r.chance(80)
            } else {
                r.chance(55)
            };
            if take {
                a_dense[i * n + j] = r.coeff();
                any = true;
            }
        }
        if !any {
            a_dense[i * n + r.below(n)] = r.coeff(); // never an empty row
        }
        let rhs = r.below(30) as f64;
        if r.chance(35) {
            // EQUALITY row -> its logical is FIXED (the dominant source on the real roster).
            row_lower.push(rhs);
            row_upper.push(rhs);
        } else if r.chance(50) {
            row_lower.push(rhs);
            row_upper.push(f64::INFINITY);
        } else {
            row_lower.push(f64::NEG_INFINITY);
            row_upper.push(rhs);
        }
    }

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
        name: format!("fuzz-{seed}"),
        sense: einheit::lp::Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_lo,
        col_upper: col_hi,
        row_lower,
        row_upper,
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    }
}

/// The differential sweep itself. Returns `(status_agreements, firing_split)` so the caller can
/// report **how much of the corpus actually exercised the screen** — a fuzz that never fires is a
/// fuzz that proves nothing, and the count is reported rather than assumed.
fn sweep(seeds: std::ops::Range<u64>) -> (usize, usize) {
    let (mut checked, mut fired) = (0usize, 0usize);
    for seed in seeds {
        let lp = gen_lp(seed);
        let a = simplex::solve(&lp, &carry());
        let b = simplex::solve(&lp, &screened());

        assert_eq!(
            a.status, b.status,
            "seed {seed}: STATUS DIVERGED — carry {:?} vs screened {:?}. A screen may change which \
             optimum is reached, never whether one exists.",
            a.status, b.status
        );
        if a.status == Status::Optimal {
            let scale = a.objective.abs().max(1.0);
            assert!(
                (a.objective - b.objective).abs() <= 1e-6 * scale,
                "seed {seed}: OBJECTIVE DIVERGED — carry {} vs screened {}",
                a.objective,
                b.objective
            );
        }
        checked += 1;
        // Firing split: did this model even contain something for the screen to refuse?
        if (0..lp.num_cols()).any(|j| lp.col_lower[j] == lp.col_upper[j])
            || (0..lp.num_rows()).any(|i| lp.row_lower[i] == lp.row_upper[i])
        {
            fired += 1;
        }
    }
    (checked, fired)
}

#[test]
fn differential_sweep_ci_sized() {
    let (checked, fired) = sweep(1..600);
    eprintln!("fuzz: {checked} LPs checked, {fired} contained a fixed nonbasic source");
    assert!(
        fired * 4 >= checked,
        "corpus is too weak to be evidence: only {fired} of {checked} models contained a fixed \
         column or equality row for the screen to act on"
    );
}

#[test]
#[ignore = "manual: long differential sweep — run explicitly for the gate"]
fn differential_sweep_long() {
    let (checked, fired) = sweep(1..8000);
    eprintln!("fuzz LONG: {checked} LPs checked, {fired} contained a fixed nonbasic source");
    assert!(fired * 4 >= checked, "corpus too weak: {fired}/{checked}");
}
