//! The **flat-CSC INVERT kernel** (Phase 1) — a challenger [`InvertKernel`] backend that
//! factors the basis on a **flat compressed-sparse working store** instead of the incumbent
//! [`MarkowitzInvert`]'s `Vec<Vec<(usize, f64)>>` active submatrix.
//!
//! **Why.** The incumbent pays two cache costs the profiling isolated: the
//! Vec-of-Vecs **pointer-chase** (each active row is a separate heap allocation the pivot search and
//! elimination chase through, plus a fresh `Vec` per eliminated row per step) and the O(rowlen)
//! **column probe** (`rows[i].iter().find(c == pc)` over that chased memory, driven by the lazy
//! `col_rows` over-approximation).
//!
//! **What Phase 1 changes is the row store, and only that.** The active submatrix moves into one
//! flat CSR arena ([`FlatRows`]) that the elimination rewrites in place, so the pointer-chase and
//! the per-step allocation churn are gone and the column probe — still O(rowlen) — scans contiguous
//! memory instead of a heap box. The column side is untouched: `col_rows` stays a
//! `Vec<Vec<usize>>`. Flattening it to a true column-major CSC view, the one that would let the
//! pivot column be read directly instead of probed, is the byte-identical follow-up, and it is also
//! the data-structure prerequisite for the Phase-2 nucleus/Bump kernel (the ~m^0.9 scaling). Phase
//! 1 on its own is a **byte-identical** constant-factor layout change.
//!
//! **The bar: byte-identical** (order-preserving) output to the shipped kernel, which every
//! factorization-backend rewrite must clear. The flat kernel reproduces the exact pivot sequence +
//! elimination arithmetic + stored order of the Markowitz kernel, so the refactor fingerprint and
//! the bit-identical-LU differential test hold. It was tested in **exact** Markowitz mode
//! (`search_limit = None`), which was the shipped search when this kernel was built; the candidate
//! cap of 8 that ships today is layout-dependent and was outside that test's scope.
//!
//! **Not the default, and never was.** Selected at basis construction via `EINHEIT_FACTORIZE`
//! (`markowitz` / `flat_csc` / `bump`). The shipped backend is `bump`, the peel+bump kernel that
//! won the three-way race (ADR 0016 (The default INVERT backend is the peel+bump kernel)); this
//! kernel's byte-identity contract stays defined against `markowitz`, which is a
//! lineage-vs-lineage claim rather than a claim about the default. The selection is a **cold**
//! per-refactorize `Box<dyn>` dispatch — the FTRAN/BTRAN hot path never dispatches through it
//! (ADR 0004 (Hot-path zero-overhead policy)).
//!
//! [`FlatRows`]: super::FlatRows
// **What Phase 1 changes is the row store, and only that.** The active submatrix moves into one
// flat CSR arena ([`FlatRows`]) that the elimination rewrites in place, so the pointer-chase and the
// per-step allocation churn are gone and the column probe — still O(rowlen) — scans contiguous
// memory instead of a heap box. The column side is untouched: `col_rows` stays a `Vec<Vec<usize>>`.
// Flattening it to a true column-major CSC view, the one that would let the pivot column be read
// directly instead of probed, is the byte-identical follow-up, and it is also the data-structure
// prerequisite for the Phase-2 nucleus/Bump kernel (the ~m^0.9 scaling). Phase 1 on its own is a
// **byte-identical** constant-factor layout change; whether it cashes to wall is the Sprint B/A's
// question, not a claim made here.
//
// **The bar: byte-identical** (order-preserving) output to the shipped kernel, which every
// factorization-backend rewrite must clear. The flat kernel reproduces the incumbent's exact
// pivot sequence + elimination arithmetic + stored order, so the refactor fingerprint and the
// bit-identical-LU differential test hold and the ship-gate scores it as a pure speed lever — no
// racing charter, no pivot-order change. It was
// gated in **exact** Markowitz mode (`search_limit = None`), which was the shipped search when
// this kernel was built; the candidate cap of 8 that ships today is layout-dependent and was out
// of that gate's scope.

use super::factorize::{BumpInvert, FactorArrays, InvertKernel, MarkowitzInvert, flat_csc_invert};
use crate::lp::basis::BasisColumns;
use std::sync::OnceLock;

/// Which from-scratch INVERT backend the basis constructs behind the [`InvertKernel`] seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FactorizeBackend {
    /// The Markowitz lineage — bucketed exact Markowitz on the `Vec<Vec>` active submatrix. The
    /// earlier default, kept selectable as the byte-identity reference of the `flat_csc` contract.
    // The Markowitz lineage — bucketed exact Markowitz on the `Vec<Vec>` active submatrix. The
    // pre-carry, kept selectable (the A arm of everything measured under it, and the
    // byte-identity reference of the `flat_csc` contract).
    Markowitz,
    /// The Phase-1 flat-CSC store swap, byte-identical to [`Markowitz`], selectable.
    ///
    /// [`Markowitz`]: FactorizeBackend::Markowitz
    FlatCsc,
    /// The peel+bump kernel (the same two-phase build shape) — **the shipped default** since
    /// ADR 0016 (The default INVERT backend is the peel+bump kernel). Same optimum as the Markowitz
    /// lineage, but not byte-identical: the peel reorders singleton pivots.
    // The peel+bump kernel (the same two-phase build shape) — **the shipped default** since ADR 0016 (The default INVERT backend is the peel+bump kernel)
    // (ship-gate won: Sprint-ON B/A 0.9076). Same-optimum vs the Markowitz lineage (NOT
    // byte-identical: the peel reorders singleton pivots).
    Bump,
}

impl FactorizeBackend {
    /// The process-wide backend, read once from `EINHEIT_FACTORIZE` (default [`Bump`] —
    /// ADR 0016 (The default INVERT backend is the peel+bump kernel); `markowitz` selects the
    /// earlier kernel). The env override selects a kernel without a rebuild — one binary, cold read
    /// at the first basis construction, cached.
    ///
    /// [`Bump`]: FactorizeBackend::Bump
    // The process-wide backend, read once from `EINHEIT_FACTORIZE` (default [`Bump`] — ADR 0016 (The default INVERT backend is the peel+bump kernel)
    // flipped the compiled default after the ship-gate win; `markowitz` selects the previous
    // carry lineage). The env override is how a cross-process cert selects each arm and how a
    // racing ABBA flips the lever — one binary, cold read at the first basis construction, cached.
    pub(super) fn from_env() -> Self {
        static BACKEND: OnceLock<FactorizeBackend> = OnceLock::new();
        *BACKEND.get_or_init(|| match std::env::var("EINHEIT_FACTORIZE") {
            Ok(v) if v.eq_ignore_ascii_case("flat_csc") || v.eq_ignore_ascii_case("flatcsc") => {
                FactorizeBackend::FlatCsc
            }
            Ok(v) if v.eq_ignore_ascii_case("markowitz") => FactorizeBackend::Markowitz,
            _ => FactorizeBackend::Bump,
        })
    }
}

/// Construct the from-scratch INVERT kernel for a new basis, per the process backend selector. Called
/// once per `SparseLu` construction (cold); the returned `Box<dyn>` is dispatched once per
/// refactorize, never on the solve hot path.
pub(super) fn select_invert_kernel() -> Box<dyn InvertKernel + Send> {
    match FactorizeBackend::from_env() {
        FactorizeBackend::Markowitz => Box::new(MarkowitzInvert),
        FactorizeBackend::FlatCsc => Box::new(FlatCscInvert::new()),
        FactorizeBackend::Bump => Box::new(BumpInvert::default()),
    }
}

/// Construct a kernel **by selector name** (the `EINHEIT_FACTORIZE` vocabulary), for the explicit
/// [`SparseLu::invert_backend`](super::SparseLu::invert_backend) seam — per-instance selection that
/// the once-per-process env read cannot express. `None` on an unknown name.
pub(super) fn kernel_by_name(name: &str) -> Option<Box<dyn InvertKernel + Send>> {
    if name.eq_ignore_ascii_case("markowitz") {
        Some(Box::new(MarkowitzInvert))
    } else if name.eq_ignore_ascii_case("flat_csc") || name.eq_ignore_ascii_case("flatcsc") {
        Some(Box::new(FlatCscInvert::new()))
    } else if name.eq_ignore_ascii_case("bump") {
        Some(Box::new(BumpInvert::default()))
    } else {
        None
    }
}

/// The flat-CSC INVERT backend (Phase 1).
///
/// A self-contained [`InvertKernel`] backend: `FlatCscInvert::invert` factors the basis on its own
/// flat CSR arena (`flat_csc_invert`), **byte-identical** to [`MarkowitzInvert`] (the same pivot
/// sequence, elimination arithmetic, and off-diagonal split) and selected **default-off** via
/// `EINHEIT_FACTORIZE=flat_csc`. It owns its working store; it writes only the `FactorArrays`
/// output view. Correctness is proved by bit-identical output to the Markowitz kernel (the
/// `diff_gate` below + the two-kernel refactor test).
// A self-contained [`InvertKernel`] backend: `FlatCscInvert::invert` factors the basis on its own
// flat CSR arena (`flat_csc_invert`), **byte-identical** to the [`MarkowitzInvert`] carry (the same
// pivot sequence, elimination arithmetic, and off-diagonal split) and selected **default-off**
// via `EINHEIT_FACTORIZE=flat_csc`. It owns its working store; it writes only the `FactorArrays`
// output view. Correctness is proved by bit-identical output to the shipped carry (the `diff_gate`
// below + the two-arm refactor-gate).
#[derive(Debug, Default)]
pub(super) struct FlatCscInvert {
    _private: (),
}

impl FlatCscInvert {
    pub(super) fn new() -> Self {
        Self { _private: () }
    }
}

impl InvertKernel for FlatCscInvert {
    fn name(&self) -> &'static str {
        "flat_csc"
    }

    fn invert(
        &mut self,
        m: usize,
        cols: &dyn BasisColumns,
        search_limit: Option<usize>,
        tau: f64,
        out: &mut FactorArrays<'_>,
    ) -> bool {
        // The flat-CSC row arena + bucketed Markowitz search live in `factorize::flat_csc_invert`
        // (beside the shared `MarkowitzInvert` machinery it reuses); this backend is the seam type
        // the `EINHEIT_FACTORIZE` selector constructs. Byte-identical to the carry, default-off.
        flat_csc_invert(m, cols, search_limit, tau, out)
    }
}

#[cfg(test)]
mod diff_gate {
    //! **The bit-identical factor-array differential gate** (the sharpest gate a
    //! factorization-backend rewrite faces). `FlatCscInvert` changes **only `invert`**
    //! (FTRAN/BTRAN/ft_update are the shared concrete code), so its `FactorArrays` output is the
    //! *sole* delta vs the incumbent `MarkowitzInvert`. This module runs **both** kernels on the
    //! same [`BasisColumns`] and asserts the 7 outputs
    //! (`piv_row`/`piv_col`/`row_step`/`col_step`/`l_cols`/`u_rows`/`diag`) are equal
    //! **bit-for-bit** — a mismatch localizes the bug *to `invert`* directly, instead of surfacing
    //! far downstream as a fingerprint drift.
    //!
    //! The flat kernel is the **real** flat-CSR-arena `flat_csc_invert` (not a delegate), so this gate
    //! has teeth: the first byte of drift the flat store introduces turns exactly one of these RED at
    //! the exact adversarial basis that fires the broken invariant. The corpus deliberately spans the
    //! invariant triggers the contract lists: well-conditioned fill, ill-conditioned threshold
    //! pivoting, near-singular fallback, high-fill cancellation-to-`0.0`, ultra-sparse, and genuinely
    //! singular bases.

    use super::super::FlatRows;
    use super::super::PIVOT_THRESHOLD;
    use super::super::factorize::{FactorArrays, InvertKernel, MarkowitzInvert};
    use super::FlatCscInvert;
    use crate::lp::basis::BasisColumns;

    /// Deterministic LCG (the crate-wide fixture generator), so the corpus is reproducible run to run.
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

    /// A column-major dense `m×m` basis that is its own [`BasisColumns`] view (the LU refactorizes
    /// straight out of `a`). Column `j` occupies `a[j*m .. j*m+m]`.
    struct DenseBasis {
        m: usize,
        a: Vec<f64>,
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

    /// Owns the 7 factor-array backing stores so a [`FactorArrays`] view can borrow them, matching the
    /// pre-cleared contract (`row_step`/`col_step` sized `m`; the rest empty).
    struct FactorBacking {
        piv_row: Vec<usize>,
        piv_col: Vec<usize>,
        row_step: Vec<usize>,
        col_step: Vec<usize>,
        l_cols: FlatRows,
        u_rows: FlatRows,
        diag: Vec<f64>,
    }
    impl FactorBacking {
        fn new(m: usize) -> Self {
            Self {
                piv_row: Vec::new(),
                piv_col: Vec::new(),
                row_step: vec![0; m],
                col_step: vec![0; m],
                l_cols: FlatRows::new(),
                u_rows: FlatRows::new(),
                diag: Vec::new(),
            }
        }
        fn view(&mut self) -> FactorArrays<'_> {
            FactorArrays {
                piv_row: &mut self.piv_row,
                piv_col: &mut self.piv_col,
                row_step: &mut self.row_step,
                col_step: &mut self.col_step,
                l_cols: &mut self.l_cols,
                u_rows: &mut self.u_rows,
                diag: &mut self.diag,
            }
        }
    }

    /// Assert two `FlatRows` are equal row-by-row, bit-for-bit (respecting `len`, ignoring relocation
    /// garbage past each row's payload).
    #[track_caller]
    fn assert_flatrows_eq(a: &FlatRows, b: &FlatRows, what: &str, arr: &str) {
        let ra = a.len.len();
        assert_eq!(ra, b.len.len(), "{what}: {arr} row count differs");
        for k in 0..ra {
            let (ai, av) = a.row(k);
            let (bi, bv) = b.row(k);
            assert_eq!(ai, bi, "{what}: {arr}[{k}] index slice differs");
            assert_eq!(
                av.len(),
                bv.len(),
                "{what}: {arr}[{k}] value length differs"
            );
            for (e, (&x, &y)) in av.iter().zip(bv).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{what}: {arr}[{k}] value[{e}] differs: {x:e} vs {y:e}"
                );
            }
        }
    }

    /// The outcome of one differential comparison, for the corpus-level non-vacuity tally: whether the
    /// basis factored (`singular == false`) and, if so, how many **off-diagonal** U nonzeros it
    /// produced (the fill the byte-identity comparison actually inspected).
    #[derive(Clone, Copy)]
    struct Verdict {
        singular: bool,
        offdiag_nnz: usize,
    }

    /// Run **both** kernels on `basis` in exact Markowitz mode (`search_limit = None`) and assert
    /// every factor-array output is bit-identical. `search_limit = None` is deliberate:
    /// byte-identity is layout-independent only in exact mode (the cap-8 pick depends on bucket
    /// order — out of scope). Returns a [`Verdict`] so the caller can prove the corpus is
    /// non-vacuous (exercises both singular and nonsingular paths, with real fill).
    // Run **both** kernels on `basis` in exact Markowitz mode (`search_limit = None`, the shipped
    // carry) and assert every factor-array output is bit-identical. `search_limit = None` is
    // deliberate: byte-identity is layout-independent only in exact mode (the cap-8 pick depends on
    // bucket order, — out of scope). Returns a [`Verdict`] so the caller can prove the corpus is
    // non-vacuous (exercises both singular and nonsingular paths, with real fill).
    #[track_caller]
    fn assert_kernels_agree(basis: &DenseBasis, what: &str) -> Verdict {
        let m = basis.len();

        let mut mk_out = FactorBacking::new(m);
        let mut mk = MarkowitzInvert;
        let ok_mk = mk.invert(m, basis, None, PIVOT_THRESHOLD, &mut mk_out.view());

        let mut fl_out = FactorBacking::new(m);
        let mut fl = FlatCscInvert::new();
        let ok_fl = fl.invert(m, basis, None, PIVOT_THRESHOLD, &mut fl_out.view());

        assert_eq!(
            ok_mk, ok_fl,
            "{what}: singular verdict disagreement (markowitz={ok_mk}, flat_csc={ok_fl})"
        );
        if !ok_mk {
            // A singular basis leaves the arrays partial/undefined — the bool verdict is the contract.
            return Verdict {
                singular: true,
                offdiag_nnz: 0,
            };
        }

        assert_eq!(mk_out.piv_row, fl_out.piv_row, "{what}: piv_row differs");
        assert_eq!(mk_out.piv_col, fl_out.piv_col, "{what}: piv_col differs");
        assert_eq!(mk_out.row_step, fl_out.row_step, "{what}: row_step differs");
        assert_eq!(mk_out.col_step, fl_out.col_step, "{what}: col_step differs");
        assert_eq!(
            mk_out.diag.len(),
            fl_out.diag.len(),
            "{what}: diag length differs"
        );
        for (k, (&x, &y)) in mk_out.diag.iter().zip(&fl_out.diag).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{what}: diag[{k}] differs: {x:e} vs {y:e}"
            );
        }
        assert_flatrows_eq(&mk_out.u_rows, &fl_out.u_rows, what, "u_rows");
        assert_flatrows_eq(&mk_out.l_cols, &fl_out.l_cols, what, "l_cols");

        // Off-diagonal U nnz = Σ u_rows[k].len (u_rows is strictly off-diagonal).
        let offdiag_nnz = (0..mk_out.u_rows.len.len())
            .map(|k| mk_out.u_rows.row(k).0.len())
            .sum();
        Verdict {
            singular: false,
            offdiag_nnz,
        }
    }

    /// Well-conditioned diagonal-dominant basis with genuine off-diagonal U fill (Inv 4/6).
    fn well_conditioned(rng: &mut Rng, m: usize) -> DenseBasis {
        let mut b = DenseBasis::zeros(m);
        for j in 0..m {
            b.set(j, j, 1.0);
            for _ in 0..rng.below(4) {
                let i = rng.below(m as u64) as usize;
                if i != j {
                    b.set(i, j, rng.uniform(-0.3, 0.3));
                }
            }
        }
        b
    }

    /// Ill-conditioned: entries span many magnitudes so the relative admissibility threshold
    /// `|a| ≥ τ·col_max` rejects some candidates (Inv 3), exercising the pivot-selection edge.
    fn ill_conditioned(rng: &mut Rng, m: usize) -> DenseBasis {
        let mut b = DenseBasis::zeros(m);
        for j in 0..m {
            b.set(j, j, rng.uniform(0.5, 2.0));
            for _ in 0..1 + rng.below(4) {
                let i = rng.below(m as u64) as usize;
                if i != j {
                    let scale = 10f64.powi(rng.below(9) as i32 - 4); // 1e-4 .. 1e4
                    b.set(i, j, rng.uniform(-1.0, 1.0) * scale);
                }
            }
        }
        b
    }

    /// Near-singular: a diagonal-dominant basis with one nearly-dependent column (a tiny-pivot column
    /// forcing the largest-magnitude fallback ladder, Inv 2).
    fn near_singular(rng: &mut Rng, m: usize) -> DenseBasis {
        let mut b = well_conditioned(rng, m);
        let c = rng.below(m as u64) as usize;
        // Make column c a near-copy of column (c+1)%m plus a whisper of noise.
        let d = (c + 1) % m;
        for i in 0..m {
            let v = b.a[d * m + i] + rng.uniform(-1e-11, 1e-11);
            b.set(i, c, v);
        }
        b
    }

    /// High-fill: dense-ish columns so elimination creates heavy fill and occasional exact
    /// cancellation-to-`0.0` drops (Inv 4).
    fn high_fill(rng: &mut Rng, m: usize) -> DenseBasis {
        let mut b = DenseBasis::zeros(m);
        for j in 0..m {
            b.set(j, j, rng.uniform(2.0, 4.0)); // strong diagonal keeps it nonsingular
            for i in 0..m {
                if i != j && rng.below(2) == 0 {
                    b.set(i, j, rng.uniform(-1.0, 1.0));
                }
            }
        }
        b
    }

    /// Ultra-sparse: pure identity with a couple of off-diagonal singletons (mostly zero-fill /
    /// singleton pivots).
    fn ultra_sparse(rng: &mut Rng, m: usize) -> DenseBasis {
        let mut b = DenseBasis::zeros(m);
        for j in 0..m {
            b.set(j, j, rng.uniform(0.5, 1.5));
        }
        for _ in 0..1 + rng.below(3) {
            let j = rng.below(m as u64) as usize;
            let i = rng.below(m as u64) as usize;
            if i != j {
                b.set(i, j, rng.uniform(-0.5, 0.5));
            }
        }
        b
    }

    /// Genuinely singular: two identical columns → a row goes empty mid-elimination → `invert`
    /// returns `false` (Inv 2 empty-live-row). Both kernels must agree on the verdict.
    fn singular_dup_col(rng: &mut Rng, m: usize) -> DenseBasis {
        let mut b = well_conditioned(rng, m);
        let c = rng.below(m as u64) as usize;
        let d = (c + 1) % m;
        for i in 0..m {
            let v = b.a[d * m + i];
            b.set(i, c, v); // exact duplicate column
        }
        b
    }

    /// Genuinely singular: a wholly zero column (an immediately unpivotable position).
    fn singular_zero_col(rng: &mut Rng, m: usize) -> DenseBasis {
        let mut b = well_conditioned(rng, m);
        let c = rng.below(m as u64) as usize;
        for i in 0..m {
            b.set(i, c, 0.0);
        }
        b
    }

    /// **The differential gate.** Over a broad adversarial corpus, `FlatCscInvert` must produce
    /// bit-identical factor arrays to `MarkowitzInvert`. The flat kernel no longer delegates, so this
    /// is a real head-to-head: the first byte the flat store shifts turns it RED.
    ///
    /// **Non-vacuity guard.** The corpus is worthless if it silently degenerates to all-trivial bases
    /// (all singular, or all identity with no fill) — then the bit-for-bit comparison holds vacuously.
    /// So we tally the verdicts and assert the corpus actually exercised **both** the singular verdict
    /// *and* many nonsingular factorizations that produced **real off-diagonal U fill** — the content
    /// the byte-identity comparison inspects.
    #[test]
    fn flat_csc_is_bit_identical_to_markowitz() {
        let mut rng = Rng(0x_1027_F1A7_C5C0_2026u64);
        let mut singular = 0usize;
        let mut nonsingular = 0usize;
        let mut total_offdiag = 0usize;
        // Scoped so the closure's mutable borrow of the counters ends before we read them below.
        {
            let mut tally = |v: Verdict| {
                if v.singular {
                    singular += 1;
                } else {
                    nonsingular += 1;
                    total_offdiag += v.offdiag_nnz;
                }
            };
            for _ in 0..300u32 {
                let m = 6 + rng.below(34) as usize;
                tally(assert_kernels_agree(
                    &well_conditioned(&mut rng, m),
                    "well_conditioned",
                ));
                tally(assert_kernels_agree(
                    &ill_conditioned(&mut rng, m),
                    "ill_conditioned",
                ));
                tally(assert_kernels_agree(
                    &near_singular(&mut rng, m),
                    "near_singular",
                ));
                tally(assert_kernels_agree(&high_fill(&mut rng, m), "high_fill"));
                tally(assert_kernels_agree(
                    &ultra_sparse(&mut rng, m),
                    "ultra_sparse",
                ));
                tally(assert_kernels_agree(
                    &singular_dup_col(&mut rng, m),
                    "singular_dup_col",
                ));
                tally(assert_kernels_agree(
                    &singular_zero_col(&mut rng, m),
                    "singular_zero_col",
                ));
            }
        }
        assert!(
            singular > 0,
            "corpus produced no singular basis — the singular-verdict agreement arm is vacuous"
        );
        assert!(
            nonsingular > 100,
            "corpus produced too few factorizations ({nonsingular}) — the bit-identity arm is thin"
        );
        assert!(
            total_offdiag > 1000,
            "corpus produced only {total_offdiag} off-diagonal U nonzeros — the byte-identity \
             comparison held largely vacuously (needs genuine fill to be meaningful)"
        );
    }
}
