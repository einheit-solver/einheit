//! **append Forrest-Tomlin-update scheme — the cert-each-arm correctness gate** (the pattern:
//! the challenger scheme is certified against the `DenseInverse` oracle through genuine update
//! chains, beside the carry whose own certification is the existing `sparse_equivalence` /
//! `uleg_diagonal_structure` suites).
//!
//! The scheme ([`Options::ft_scheme_append`]) replaces the carry's bump-retriangularization FT
//! update with the same Forrest-Tomlin update HiGHS runs — sequence-end delete/append, `pivot·α` as the new
//! pivot, the pivotal row's partial BTRAN as a product-form eta — AND swaps the four solves' U
//! legs to sequence-order scatters. NOT bit-identical to the carry even at a fresh factor (the
//! scatter U legs reassociate the FP sums), so the gate is the two-arm same-optimum +
//! non-vacuity shape (The lever-gate protocol — the correctness gate every non-bit-identical lever needs: a same-optimum oracle plus a non-vacuity arm proving the lever actually fired.), never byte identity:
//!
//! * **Transcription oracle** — random well-conditioned bases driven through real update chains
//!   (including forced re-pivots of *appended* columns — the tombstone/appended-store paths a
//!   uniform chain rarely hits), the factorization checked after **every** committed update
//!   against a fresh [`DenseInverse`] of the tracked basis, on all four solve entries
//!   (dense/sparse × FTRAN/BTRAN, the sparse arms through both routed paths).
//! * **Same-optimum** — the solver-level roster, scheme on vs the carry oracle, plus the
//!   `#[ignore]`d hard tier (greenbea/25fv47) for the nightly.
//! * **Non-vacuity** — the guard-only counter [`Solution::append_updates`] (`on > 0 && off ==
//!   0`), proving the Options→basis routing genuinely engaged — a same-optimum pass with the
//!   scheme silently unrouted would be two identical carries agreeing.
//! * **Default pin** — the no-flag default is the carry, bit-identical to an explicit
//!   `carry` arm, and an unknown scheme name fails loudly (the flag-wiring arm: a renamed or
//!   swallowed selector must not silently time the carry).
//!
//! Wall says nothing here — the chain-curve micro-gate and the Sprint ship-gate live in the
//! `ft-scheme-append-1156` experiment.

// Dense matrix helpers index a buffer by an explicit row/column counter — the index *is* the
// math (`a[j*m + i]`), so the range loop reads truer than an iterator adapter.
#![allow(clippy::needless_range_loop)]

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::basis::{Basis, BasisColumns, DenseInverse, SparseLu, SparseVec};
use einheit_lp::model::Lp;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};

/// A genuine nonzero in the dense reference (the `sparse_equivalence` support threshold).
const DENSE_NONZERO: f64 = 1e-10;

/// Cross-factorization tolerance: the scheme's chained factorization vs a **fresh**
/// `DenseInverse` of the tracked basis — two different factorizations, an eta chain of
/// accumulated round-off between them (the `sparse_equivalence` cross-check precedent).
const CHAIN_REL_TOL: f64 = 1e-7;

/// Tiny deterministic LCG (mirrors the other einheit-lp test binaries).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + u * (hi - lo)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// Dense `m×m` basis that is also a [`BasisColumns`] view (column-major store).
struct DenseBasis {
    m: usize,
    a: Vec<f64>, // a[j*m + i] = B[i][j]
}
impl DenseBasis {
    fn zeros(m: usize) -> Self {
        Self {
            m,
            a: vec![0.0; m * m],
        }
    }
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[j * self.m + i] = v;
    }
}
impl BasisColumns for DenseBasis {
    fn len(&self) -> usize {
        self.m
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        for r in 0..self.m {
            let v = self.a[i * self.m + r];
            if v != 0.0 {
                f(r, v);
            }
        }
    }
}

/// A well-conditioned random basis: unit diagonal + a few small off-diagonal entries per column
/// (diagonal-dominant, so it and its update chains stay nonsingular and U carries genuine
/// off-diagonal fill — the `uleg_diagonal_structure` fixture).
fn random_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for j in 0..m {
        b.set(j, j, 1.0);
        let extra = rng.below(4) as usize;
        for _ in 0..extra {
            let i = rng.below(m as u64) as usize;
            if i != j {
                b.set(i, j, rng.uniform(-0.3, 0.3));
            }
        }
    }
    b
}

fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// An append-armed factorization (the challenger arm).
fn ap_lu(m: usize) -> SparseLu {
    SparseLu::new(m)
        .ft_scheme_by_name("append")
        .expect("'append' is a valid scheme name")
}

/// Support + scale-relative value match of a sparse result against the oracle's dense reference
/// (the `sparse_equivalence` two-property contract at the cross-factorization tolerance).
#[track_caller]
fn assert_sparse_matches(got: &SparseVec, dense: &[f64], what: &str) {
    let m = dense.len();
    let bound = CHAIN_REL_TOL * (1.0 + norm_inf(dense));
    let mut in_index = vec![false; m];
    for &i in &got.index {
        in_index[i as usize] = true;
    }
    for (i, &d) in dense.iter().enumerate() {
        if d.abs() > DENSE_NONZERO {
            assert!(
                in_index[i],
                "{what}: dense nonzero at {i} (= {d:e}) missing from the sparse support"
            );
        }
    }
    let mut worst = 0.0_f64;
    for i in 0..m {
        worst = worst.max((got.values[i] - dense[i]).abs());
    }
    assert!(
        worst <= bound,
        "{what}: ‖sparse − dense‖∞ = {worst:e} exceeds {bound:e} (m = {m})"
    );
}

/// Check all four solve entries of the scheme's factorization against a fresh [`DenseInverse`]
/// oracle of the tracked basis: dense FTRAN/BTRAN on a random dense RHS (scale-relative), and the
/// sparse pair on a 2-nnz RHS (the reachability path; support + value vs the oracle's dense
/// answer).
#[track_caller]
fn assert_matches_oracle(hf: &SparseLu, tracked: &DenseBasis, rng: &mut Rng, what: &str) {
    let m = tracked.m;
    let mut oracle = DenseInverse::neg_identity(m);
    assert!(
        oracle.refactorize(tracked),
        "{what}: the tracked basis must invert"
    );
    let bound = CHAIN_REL_TOL;
    // Dense FTRAN + BTRAN.
    let rhs: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
    let mut got = vec![0.0; m];
    let mut want = vec![0.0; m];
    hf.ftran(&rhs, &mut got);
    oracle.ftran(&rhs, &mut want);
    let tol = bound * (1.0 + norm_inf(&want));
    for i in 0..m {
        assert!(
            (got[i] - want[i]).abs() <= tol,
            "{what}: dense FTRAN diverged at {i}: {} vs {} (tol {tol:e})",
            got[i],
            want[i]
        );
    }
    hf.btran(&rhs, &mut got);
    oracle.btran(&rhs, &mut want);
    let tol = bound * (1.0 + norm_inf(&want));
    for i in 0..m {
        assert!(
            (got[i] - want[i]).abs() <= tol,
            "{what}: dense BTRAN diverged at {i}: {} vs {} (tol {tol:e})",
            got[i],
            want[i]
        );
    }
    // Sparse FTRAN + BTRAN on a 2-nnz RHS (the reachability path; the routed dense fallback is
    // covered by the dense pair above through the same `Basis` entries).
    let mut dense_seed = vec![0.0; m];
    dense_seed[rng.below(m as u64) as usize] = rng.uniform(-5.0, 5.0);
    dense_seed[rng.below(m as u64) as usize] = rng.uniform(-5.0, 5.0);
    let mut srhs = SparseVec::zeros(m);
    srhs.scatter_from_dense(&dense_seed);
    let mut sout = SparseVec::zeros(m);
    hf.ftran_sparse(&srhs, &mut sout);
    oracle.ftran(&dense_seed, &mut want);
    assert_sparse_matches(&sout, &want, &format!("{what}: sparse FTRAN"));
    hf.btran_sparse(&srhs, &mut sout);
    oracle.btran(&dense_seed, &mut want);
    assert_sparse_matches(&sout, &want, &format!("{what}: sparse BTRAN"));
}

/// One accepted scheme update against the tracked basis: FTRAN the entering column through the
/// scheme's own factorization (the pivot image the driver would hand it), accept when the pivot
/// is usable, mirror the replacement into the tracked dense basis. Returns whether it took.
fn try_update(hf: &mut SparseLu, tracked: &mut DenseBasis, rng: &mut Rng, leaving: usize) -> bool {
    let m = tracked.m;
    let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let mut d = vec![0.0; m];
    hf.ftran(&q, &mut d);
    if d[leaving].abs() <= 1e-3 {
        return false;
    }
    let q_sparse: Vec<(usize, f64)> = q
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v != 0.0)
        .map(|(i, &v)| (i, v))
        .collect();
    if !hf.update(leaving, &d, &q_sparse) {
        return false;
    }
    for (i, &v) in q.iter().enumerate() {
        tracked.set(i, leaving, v);
    }
    true
}

/// **The transcription oracle, uniform chains.** Random bases through update chains with random
/// leaving positions, the factorization checked against a fresh `DenseInverse` of the tracked
/// basis after EVERY committed update (a violating update is pinned to its step). Non-vacuity:
/// updates genuinely took, and the scheme counter advanced in lockstep.
#[test]
fn append_chain_matches_the_dense_inverse_oracle() {
    let mut rng = Rng(0x_1156_0A5E_C0DE_2026u64);
    let mut total_updates = 0u64;
    for _ in 0..80u32 {
        let m = 12 + rng.below(28) as usize;
        let mut tracked = random_basis(&mut rng, m);
        let mut hf = ap_lu(m);
        assert!(hf.refactorize(&tracked), "random basis must factor");
        assert_matches_oracle(&hf, &tracked, &mut rng, "fresh factor");
        let chain = 3 + rng.below(6) as usize;
        let mut committed = 0u64;
        for _ in 0..chain {
            let leaving = rng.below(m as u64) as usize;
            if try_update(&mut hf, &mut tracked, &mut rng, leaving) {
                committed += 1;
                assert_matches_oracle(&hf, &tracked, &mut rng, "after an update");
            }
        }
        assert_eq!(
            hf.append_update_count(),
            committed,
            "the scheme counter must count exactly the committed updates"
        );
        total_updates += committed;
    }
    assert!(
        total_updates > 0,
        "no update ever took — the kernel was never exercised (vacuous oracle pass)"
    );
}

/// **Re-pivoting appended columns.** Leaving positions drawn from a 3-position subset force rows
/// to re-pivot — deleting a column that is itself an *appended* column (position ≥ m), the
/// tombstone + appended-store paths a uniform chain rarely reaches. Oracle-checked after every
/// update; non-vacuity asserts a genuine appended-column deletion happened (more committed
/// updates than distinct leaving positions ⇒ some column deleted was appended by an earlier
/// update in the chain).
#[test]
fn append_repivots_appended_columns() {
    let mut rng = Rng(0x_1156_4EA7_7057_2026u64);
    let mut chains_with_repivot = 0u32;
    for _ in 0..40u32 {
        let m = 10 + rng.below(20) as usize;
        let mut tracked = random_basis(&mut rng, m);
        let mut hf = ap_lu(m);
        assert!(hf.refactorize(&tracked), "random basis must factor");
        let mut committed = 0u64;
        for _ in 0..8 {
            let leaving = rng.below(3) as usize; // a 3-position subset ⇒ forced re-pivots
            if try_update(&mut hf, &mut tracked, &mut rng, leaving) {
                committed += 1;
                assert_matches_oracle(&hf, &tracked, &mut rng, "after a subset update");
            }
        }
        if committed > 3 {
            chains_with_repivot += 1;
        }
    }
    assert!(
        chains_with_repivot > 0,
        "no chain committed more updates than its leaving subset — the appended-column \
         deletion path was never exercised (vacuous)"
    );
}

/// **A refused update leaves the factorization untouched.** Feed an entering column that is an
/// exact copy of another current basis column: its FTRAN image is (numerically) a unit vector
/// with ~0 at the leaving position, so the update must return `false` — and the factorization
/// must still solve the OLD basis exactly as before (oracle-checked), then recover through a
/// refactorize.
#[test]
fn append_refused_update_leaves_the_factorization_untouched() {
    let mut rng = Rng(0x_1156_BA11_07C0_2026u64);
    let mut refused = 0u32;
    for _ in 0..20u32 {
        let m = 8 + rng.below(12) as usize;
        let mut tracked = random_basis(&mut rng, m);
        let mut hf = ap_lu(m);
        assert!(hf.refactorize(&tracked), "random basis must factor");
        // The duplicate column: basis column `src` re-entered at position `leaving ≠ src`.
        let src = 0usize;
        let leaving = 1usize;
        let dup: Vec<f64> = (0..m).map(|r| tracked.a[src * m + r]).collect();
        let mut d = vec![0.0; m];
        hf.ftran(&dup, &mut d);
        let dup_sparse: Vec<(usize, f64)> = dup
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0.0)
            .map(|(i, &v)| (i, v))
            .collect();
        if d[leaving].abs() > 1e-9 {
            continue; // conditioning made the duplicate image non-degenerate; skip this basis
        }
        assert!(
            !hf.update(leaving, &d, &dup_sparse),
            "a duplicate column (singular replacement) must be refused"
        );
        refused += 1;
        // Untouched: the factorization still answers for the OLD basis.
        assert_matches_oracle(&hf, &tracked, &mut rng, "after the refused update");
        // And a refactorize on a genuinely replaced basis recovers.
        let ok = try_update(&mut hf, &mut tracked, &mut rng, leaving);
        if ok {
            assert_matches_oracle(&hf, &tracked, &mut rng, "after the recovery update");
        }
        assert!(
            hf.refactorize(&tracked),
            "recovery refactorize must succeed"
        );
        assert_matches_oracle(&hf, &tracked, &mut rng, "after the recovery refactorize");
    }
    assert!(
        refused > 0,
        "no update was ever refused — the bail path was never exercised (vacuous)"
    );
}

/// Solve with the scheme on/off (presolve off so the roster models are solved as-is).
fn solve_arm(lp: &Lp, append: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        ft_scheme_append: append,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Same-optimum + non-vacuity, fast roster**: the carry (the oracle) vs the scheme. The scheme
/// legitimately changes the pivot path (scatter U legs reassociate); the optimum may not move.
/// The guard-only counter proves the Options→basis routing engaged (`on > 0 && off == 0`).
#[test]
fn append_reaches_same_optimum_on_the_fast_roster() {
    let mut fired_somewhere = false;
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Absolute);
        assert_eq!(
            oracle.append_updates, 0,
            "{name}: the carry arm must never run the scheme kernel"
        );
        fired_somewhere |= challenger.append_updates > 0;
    }
    assert!(
        fired_somewhere,
        "the scheme kernel never fired across the roster — the same-optimum pass is vacuous \
         (two identical carries agreeing)"
    );
}

/// **Default pin.** The no-flag default is the carry — bit-identical to an explicit carry arm —
/// so a silent re-default cannot make an ABBA's two arms the same lever; the selector rejects an
/// unknown name (the flag-wiring arm), and both scheme names resolve to themselves.
#[test]
fn no_flag_default_is_the_carry() {
    assert!(
        !Options::default().ft_scheme_append,
        ": the append scheme must stay a default-off race arm"
    );
    assert_eq!(SparseLu::new(4).ft_scheme_name(), "carry");
    assert_eq!(
        SparseLu::new(4)
            .ft_scheme_by_name("append")
            .expect("valid name")
            .ft_scheme_name(),
        "append"
    );
    assert_eq!(
        SparseLu::new(4)
            .ft_scheme_by_name("carry")
            .expect("valid name")
            .ft_scheme_name(),
        "carry"
    );
    assert!(
        SparseLu::new(4).ft_scheme_by_name("bogus").is_none(),
        "an unknown scheme name must fail loudly, never silently time the carry"
    );
    // End-to-end: the no-flag default solve is bit-identical to the explicit carry arm.
    let lp = parse_mps(&fixture("adlittle.mps")).expect("parse fixture");
    let default_arm = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    let explicit_carry = solve_arm(&lp, false);
    assert_eq!(default_arm.status, explicit_carry.status);
    assert_eq!(
        default_arm.objective.to_bits(),
        explicit_carry.objective.to_bits()
    );
    assert_eq!(default_arm.iters, explicit_carry.iters);
    assert_eq!(default_arm.append_updates, 0);
}

/// **Hard tier** — the ill-conditioned heavies under long eta chains and mid-solve
/// refactorizes. Slow large Netlib solves; nightly `--run-ignored all`.
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn append_holds_the_optimum_at_scale() {
    for name in ["greenbea.mps", "25fv47.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_eq!(challenger.status, Status::Optimal, "{name}");
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Relative);
        assert_lever_fired(
            challenger.append_updates,
            oracle.append_updates,
            &format!("append scheme on {name}"),
        );
    }
}
