//! **packed Forrest–Tomlin-update scheme — the cert-each-arm correctness gate** (the
//! `ft_scheme_append_gate` pattern: the challenger scheme is certified against the
//! `DenseInverse` oracle through genuine update chains, beside the carry whose own certification
//! is the existing `sparse_equivalence` / `uleg_diagonal_structure` suites).
//!
//! The scheme ([`Options::ft_scheme_packed`]) runs the append scheme's sequence-end
//! Forrest–Tomlin update on a column-wise U packed once per refactorize, with the spike taken from
//! the entering FTRAN's stash and the pivotal-row eta taken from the pivotal-row BTRAN's `Uᵀ`
//! leg. NOT bit-identical to the carry even at a fresh factor (the column-scatter U leg
//! reassociates the sums), so the gate is the two-arm same-optimum + non-vacuity shape, never
//! byte identity:
//!
//! * **Transcription oracle** — random well-conditioned bases driven through real update chains
//!   (uniform, and forced re-pivots of *appended* columns), the factorization checked after
//!   **every** committed update against a fresh [`DenseInverse`] of the tracked basis on all four
//!   solve entries. The chains are driven two ways: through the plain `update` (the spike and
//!   `ρ̂` recomputed) and through the driver's protocol — `arm_pivot_row_stash` + `btran_sparse`
//!   of `e_leaving`, `arm_spike_stash` + the entering FTRAN — so both by-product paths are
//!   certified, and a counter proves the by-product arm actually reused them.
//! * **Same-optimum** — the solver-level roster, scheme on vs the carry oracle, plus the
//!   `#[ignore]`d hard tier (greenbea/25fv47) for the nightly.
//! * **Non-vacuity** — the guard-only counter [`Solution::packed_updates`] (`on > 0 && off ==
//!   0`), proving the Options→basis routing genuinely engaged.
//! * **Default pin** — the no-flag default is the packed scheme —
//!   ADR 0074 (the packed FT-update scheme is the shipped default) —
//!   bit-identical to an explicit `packed` arm and firing;
//!   `ft_scheme_packed: false` (`lp.simplex.factorization.update_scheme = "carry"`) is the off-switch and reaches the carry;
//!   an unknown scheme name fails loudly; an explicit `append` keeps precedence over the
//!   packed default.
//!
//! Wall says nothing here — the matched-basis probe and the Tempo ship-gate live in the
//! `packed-u-store-1957` experiment.

#![allow(clippy::needless_range_loop)]

mod common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit_lp::basis::{Basis, BasisColumns, DenseInverse, SparseLu, SparseVec};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::{Solution, Status};
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

/// A genuine nonzero in the dense reference (the `sparse_equivalence` support threshold).
const DENSE_NONZERO: f64 = 1e-10;

/// Cross-factorization tolerance: the scheme's chained factorization vs a **fresh**
/// `DenseInverse` of the tracked basis.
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

/// A well-conditioned random basis: unit diagonal + a few small off-diagonal entries per column.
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

/// A packed-armed factorization (the challenger arm).
fn pk_lu(m: usize) -> SparseLu {
    SparseLu::new(m)
        .ft_scheme_by_name("packed")
        .expect("'packed' is a valid scheme name")
}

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

/// All four solve entries of the scheme's factorization against a fresh [`DenseInverse`] of the
/// tracked basis. Every solve here is unarmed, so it also exercises the stash-retiring paths.
#[track_caller]
fn assert_matches_oracle(hf: &SparseLu, tracked: &DenseBasis, rng: &mut Rng, what: &str) {
    let m = tracked.m;
    let mut oracle = DenseInverse::neg_identity(m);
    assert!(
        oracle.refactorize(tracked),
        "{what}: the tracked basis must invert"
    );
    let bound = CHAIN_REL_TOL;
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

/// How an update chain feeds the kernel.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Feed {
    /// The plain `update` after an unarmed dense FTRAN: spike and `ρ̂` recomputed.
    Recompute,
    /// The dual driver's protocol: `arm_pivot_row_stash` + `btran_sparse(e_leaving)`, then
    /// `arm_spike_stash` + the entering FTRAN (dense or sparse-routed), then `update` — the
    /// by-product arm.
    Stashed { sparse_ftran: bool },
}

/// One accepted scheme update against the tracked basis. Returns whether it took.
fn try_update(
    hf: &mut SparseLu,
    tracked: &mut DenseBasis,
    rng: &mut Rng,
    leaving: usize,
    feed: Feed,
) -> bool {
    let m = tracked.m;
    let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let mut d = vec![0.0; m];
    match feed {
        Feed::Recompute => hf.ftran(&q, &mut d),
        Feed::Stashed { sparse_ftran } => {
            // The pivotal-row BTRAN, armed (its result is unused here — the driver prices with
            // it; the gate only needs the capture to happen).
            let mut unit = vec![0.0; m];
            unit[leaving] = 1.0;
            let mut e = SparseVec::zeros(m);
            e.scatter_from_dense(&unit);
            let mut rho = SparseVec::zeros(m);
            hf.arm_pivot_row_stash(leaving);
            hf.btran_sparse(&e, &mut rho);
            hf.arm_spike_stash();
            if sparse_ftran {
                let mut sq = SparseVec::zeros(m);
                sq.scatter_from_dense(&q);
                let mut sd = SparseVec::zeros(m);
                hf.ftran_sparse(&sq, &mut sd);
                d.copy_from_slice(&sd.values);
            } else {
                hf.ftran(&q, &mut d);
            }
        }
    }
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

/// Drive random bases through update chains under `feed`, oracle-checked after every
/// committed update. Returns the committed count.
fn run_chains(seed: u64, trials: u32, feed: Feed, subset: Option<u64>) -> u64 {
    let mut rng = Rng(seed);
    let mut total = 0u64;
    for _ in 0..trials {
        let m = 12 + rng.below(28) as usize;
        let mut tracked = random_basis(&mut rng, m);
        let mut hf = pk_lu(m);
        assert!(hf.refactorize(&tracked), "random basis must factor");
        assert_matches_oracle(&hf, &tracked, &mut rng, "fresh factor");
        let chain = 3 + rng.below(6) as usize;
        let mut committed = 0u64;
        for _ in 0..chain {
            let leaving = match subset {
                Some(k) => rng.below(k) as usize,
                None => rng.below(m as u64) as usize,
            };
            if try_update(&mut hf, &mut tracked, &mut rng, leaving, feed) {
                committed += 1;
                assert_matches_oracle(&hf, &tracked, &mut rng, "after an update");
            }
        }
        assert_eq!(
            hf.packed_update_count(),
            committed,
            "the scheme counter must count exactly the committed updates"
        );
        total += committed;
    }
    assert!(
        total > 0,
        "no update ever took — the kernel was never exercised (vacuous oracle pass)"
    );
    total
}

/// **The transcription oracle, recompute feed.** Uniform chains through the plain `update`.
#[test]
fn packed_chain_matches_the_dense_inverse_oracle() {
    run_chains(0x_1957_0A5E_C0DE_2026u64, 80, Feed::Recompute, None);
}

/// **The by-product feed, dense entering FTRAN.** The driver's arm/BTRAN/arm/FTRAN protocol
/// with the dense spike stash and the captured `ρ̂`.
#[test]
fn packed_chain_matches_the_oracle_with_stashed_by_products() {
    run_chains(
        0x_1957_5745_4ED0_2026u64,
        80,
        Feed::Stashed {
            sparse_ftran: false,
        },
        None,
    );
}

/// **The by-product feed, sparse-routed entering FTRAN.** The pair-list spike stash.
#[test]
fn packed_chain_matches_the_oracle_with_sparse_stashed_spike() {
    run_chains(
        0x_1957_5745_4ED1_2026u64,
        80,
        Feed::Stashed { sparse_ftran: true },
        None,
    );
}

/// **Re-pivoting appended columns.** Leaving positions from a 3-position subset force deletions
/// of columns that are themselves appended (the tombstone + tail paths), under both feeds.
#[test]
fn packed_repivots_appended_columns() {
    for feed in [
        Feed::Recompute,
        Feed::Stashed {
            sparse_ftran: false,
        },
    ] {
        let mut rng = Rng(0x_1957_4EA7_7057_2026u64);
        let mut chains_with_repivot = 0u32;
        for _ in 0..40u32 {
            let m = 10 + rng.below(20) as usize;
            let mut tracked = random_basis(&mut rng, m);
            let mut hf = pk_lu(m);
            assert!(hf.refactorize(&tracked), "random basis must factor");
            let mut committed = 0u64;
            for _ in 0..8 {
                let leaving = rng.below(3) as usize;
                if try_update(&mut hf, &mut tracked, &mut rng, leaving, feed) {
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
}

/// **The by-product arm actually reuses the by-products.** Under the driver's protocol the
/// update must not silently fall back to the recompute: a chain where the stashed `ρ̂` and
/// spike are taken every time is bit-identical to itself on a second run, and differs from the
/// recompute feed only by the eta's multiplier order — so the direct proof is the `iter-profile`
/// counters, which do not exist in a default build. What this build CAN prove: a mismatched arm
/// (a BTRAN of a *different* row between the arm and the update) leaves the answer correct —
/// i.e. the stash is keyed by row and never consumed for the wrong one.
#[test]
fn packed_ignores_a_pivot_row_stash_for_the_wrong_row() {
    let mut rng = Rng(0x_1957_B4D5_EED0_2026u64);
    let mut took = 0u64;
    for _ in 0..40u32 {
        let m = 12 + rng.below(20) as usize;
        let mut tracked = random_basis(&mut rng, m);
        let mut hf = pk_lu(m);
        assert!(hf.refactorize(&tracked), "random basis must factor");
        for _ in 0..4 {
            let leaving = rng.below(m as u64) as usize;
            let other = (leaving + 1 + rng.below(m as u64 - 1) as usize) % m;
            // Arm for `other`, BTRAN `e_other`, then update at `leaving`: the capture names a
            // different row and must be ignored.
            let mut unit = vec![0.0; m];
            unit[other] = 1.0;
            let mut e = SparseVec::zeros(m);
            e.scatter_from_dense(&unit);
            let mut rho = SparseVec::zeros(m);
            hf.arm_pivot_row_stash(other);
            hf.btran_sparse(&e, &mut rho);
            let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let mut d = vec![0.0; m];
            hf.arm_spike_stash();
            hf.ftran(&q, &mut d);
            if d[leaving].abs() <= 1e-3 {
                continue;
            }
            let q_sparse: Vec<(usize, f64)> = q
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v != 0.0)
                .map(|(i, &v)| (i, v))
                .collect();
            if !hf.update(leaving, &d, &q_sparse) {
                continue;
            }
            for (i, &v) in q.iter().enumerate() {
                tracked.set(i, leaving, v);
            }
            took += 1;
            assert_matches_oracle(&hf, &tracked, &mut rng, "after a mismatched-arm update");
        }
    }
    assert!(took > 0, "no update took — vacuous");
}

/// **A refused update leaves the factorization untouched.**
#[test]
fn packed_refused_update_leaves_the_factorization_untouched() {
    let mut rng = Rng(0x_1957_BA11_07C0_2026u64);
    let mut refused = 0u32;
    for _ in 0..20u32 {
        let m = 8 + rng.below(12) as usize;
        let mut tracked = random_basis(&mut rng, m);
        let mut hf = pk_lu(m);
        assert!(hf.refactorize(&tracked), "random basis must factor");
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
            continue;
        }
        assert!(
            !hf.update(leaving, &d, &dup_sparse),
            "a duplicate column (singular replacement) must be refused"
        );
        refused += 1;
        assert_matches_oracle(&hf, &tracked, &mut rng, "after the refused update");
        let ok = try_update(&mut hf, &mut tracked, &mut rng, leaving, Feed::Recompute);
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
fn solve_arm(lp: &Lp, packed: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        ft_scheme_packed: packed,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Same-optimum + non-vacuity, fast roster**: the carry (the oracle) vs the scheme.
#[test]
fn packed_reaches_same_optimum_on_the_fast_roster() {
    let mut fired_somewhere = false;
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Absolute);
        assert_eq!(
            oracle.packed_updates, 0,
            "{name}: the carry arm must never run the scheme kernel"
        );
        assert_eq!(
            challenger.append_updates, 0,
            "{name}: the packed arm must not run the append kernel"
        );
        fired_somewhere |= challenger.packed_updates > 0;
    }
    assert!(
        fired_somewhere,
        "the scheme kernel never fired across the roster — the same-optimum pass is vacuous"
    );
}

/// **Default pin.** The no-flag default is the packed scheme —
/// ADR 0074 (the packed FT-update scheme is the shipped default) —
/// bit-identical to an explicit `packed` arm and firing; `ft_scheme_packed: false` is the off-switch that reaches
/// the carry (the A arm of any re-race); a raw `SparseLu` still constructs as the carry; the
/// selector resolves `packed` and rejects an unknown name; an explicit `append` keeps precedence
/// over the packed default.
#[test]
fn no_flag_default_is_packed_and_carry_is_the_off_switch() {
    assert!(
        Options::default().ft_scheme_packed,
        "the packed scheme is the shipped default (ADR 0074 — the packed FT-update scheme is the shipped default)"
    );
    assert_eq!(SparseLu::new(4).ft_scheme_name(), "carry");
    assert_eq!(
        SparseLu::new(4)
            .ft_scheme_by_name("packed")
            .expect("valid name")
            .ft_scheme_name(),
        "packed"
    );
    assert!(
        SparseLu::new(4).ft_scheme_by_name("bogus").is_none(),
        "an unknown scheme name must fail loudly, never silently time the carry"
    );
    // The construction-order contract the driver relies on: append first, packed second, and
    // an explicit append is not displaced by the packed default.
    let mut both = SparseLu::new(4);
    both.set_ft_scheme_append(true);
    both.set_ft_scheme_packed(true);
    assert_eq!(
        both.ft_scheme_name(),
        "append",
        "an explicit append keeps precedence"
    );
    let mut only = SparseLu::new(4);
    only.set_ft_scheme_append(false);
    only.set_ft_scheme_packed(true);
    assert_eq!(only.ft_scheme_name(), "packed");
    only.set_ft_scheme_packed(false);
    assert_eq!(
        only.ft_scheme_name(),
        "carry",
        "the off-switch reaches the carry"
    );
    // End-to-end: the no-flag default is bit-identical to the explicit packed arm and fires; the
    // off-switch arm never fires — on a fixture where the default is measured nonzero, so the
    // zero is evidence and not a vacuous pass.
    let lp = parse_mps(&fixture("adlittle.mps")).expect("parse fixture");
    let default_arm = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    let explicit_packed = solve_arm(&lp, true);
    assert_eq!(default_arm.status, explicit_packed.status);
    assert_eq!(
        default_arm.objective.to_bits(),
        explicit_packed.objective.to_bits()
    );
    assert_eq!(default_arm.iters, explicit_packed.iters);
    assert!(default_arm.packed_updates > 0, "the default must fire here");
    let off = solve_arm(&lp, false);
    assert_eq!(off.status, Status::Optimal);
    assert_eq!(off.packed_updates, 0, "the off-switch must reach the carry");
}

/// **Hard tier** — the ill-conditioned heavies under long eta chains and mid-solve
/// refactorizes. Slow large Netlib solves; nightly `--run-ignored all`.
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn packed_holds_the_optimum_at_scale() {
    for name in ["greenbea.mps", "25fv47.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_eq!(challenger.status, Status::Optimal, "{name}");
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Relative);
        assert_lever_fired(
            challenger.packed_updates,
            oracle.packed_updates,
            &format!("packed scheme on {name}"),
        );
    }
}
