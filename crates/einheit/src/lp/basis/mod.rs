//! Basis factorization — the pluggable [`Basis`] seam and its implementations.
//!
//! Every [`simplex`](crate::lp::simplex) iteration solves two linear systems against the basis matrix
//! `B` (the columns of `[A | −I]` for the basic variables): **FTRAN** `B x = b` (forward) and
//! **BTRAN** `Bᵀ y = c` (backward). We maintain a factorization of `B` and *update* it cheaply
//! after each pivot rather than refactoring from scratch every step.
//!
//! ## The seam (ADR 0002 (Pluggable strategies))
//!
//! [`Basis`] is the strategy interface: a `BasisColumns` view of the current basic columns plus
//! FTRAN / BTRAN / a per-pivot `update` / a full `refactorize`. The driver is generic over it, so
//! the implementation is **statically dispatched** on the hot path (no trait-object cost) yet
//! swappable. Two implementations ship:
//!
//! - [`DenseInverse`] — the milestone 1–2 baseline: an explicit dense `B⁻¹` with a product-form
//!   (eta) update. `O(m²)` storage and per-pivot cost; correct but slow on real `m`.
//! - [`SparseLu`] — the milestone 3 sparse factorization (this module's reason to exist): a
//!   **Markowitz threshold-pivoting** sparse LU with sparse `L`/`U`, a **product-form eta file**
//!   for the per-pivot update, and **periodic / residual-triggered refactorize**. Phase 1 keeps
//!   the *simplest correct* update (eta/PFI); Forrest–Tomlin and hyper-sparsity are Phase 2.
//!
//! The basis factorization is the inner loop's bottleneck: every simplex iteration solves two
//! systems against the basis, so its data layout and its numerics decide the cost of an iteration.

mod sparse_lu;

/// The shipped synthetic-clock α
/// (ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)). Re-exported
/// crate-internally so [`crate::lp::adaptive::instance::RefactorClockRoute::Carry`] resolves to
/// *the compiled default itself* rather than to a copy of its number — if the default ever moves,
/// the router's default class moves with it.
// The shipped synthetic-clock α (ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)). Re-exported crate-internally so
// [`crate::lp::adaptive::instance::RefactorClockRoute::Carry`] resolves to *the compiled default itself* rather
// than to a copy of its number — if the default ever moves, the router's carry class moves with
// it instead of silently becoming a lever.
pub(crate) use sparse_lu::DEFAULT_REFACTOR_CLOCK_ALPHA;
pub(crate) use sparse_lu::FactorConfig;
pub use sparse_lu::SparseLu;

// ---------------------------------------------------------------------------------------------
// SparseVec — the dual-form working vector for hyper-sparse FTRAN/BTRAN (hyper-sparsity).
// ---------------------------------------------------------------------------------------------

/// A vector held in **dual form**: a dense `values` array (length `m`, O(1) random access) plus a
/// compact `index` list of its support — the positions where `values` is (logically) nonzero. This
/// is the same approach as HiGHS's reusable sparse workspace: the dense side keeps scatter/gather
/// and the next consumer's random reads O(1), while `index` lets a caller iterate *only* the
/// nonzeros when the result is far sparser than `m` (the hyper-sparse case the Devex pivot row hits
/// on the large LPs — `ρ` is 98–99 % zeros on `80bau3b`/`greenbea`).
///
/// ## The contract (and the trap)
///
/// `values[i]` is meaningful **only for `i ∈ index`**; positions not in `index` are held at `0.0`.
/// The invariant a producer maintains: every entry it writes a nonzero into is pushed to `index`,
/// and [`clear`](SparseVec::clear) resets **only** the `index`'d entries before emptying `index` —
/// it is never an `O(m)` memset, or the whole result-side win is erased (the point is `O(nnz)`
/// work, not `O(m)`). `index` may carry a position whose value rounds to exactly `0.0` (an
/// explicit/cancelled zero); consumers tolerate that, so the support is an *upper bound* on the true
/// nonzeros, never a missed one.
#[derive(Debug, Clone)]
pub struct SparseVec {
    /// Dense values, length `m`. Authoritative **only** at the positions listed in `index`; every
    /// other position is held at `0.0`.
    pub values: Vec<f64>,
    /// The support: the positions of `values` a producer wrote into. `u32` (halves footprint vs
    /// `usize`, streams better, aligns with the `u32` CSC column store; `m` never exceeds `u32`).
    pub index: Vec<u32>,
    /// **Dense-marked**: a producer that wrote `values` whole (a dense solve) and whose consumer
    /// reads `values` densely may mark the vector dense instead of listing its support — `index`
    /// stays empty, `dense_support` carries the count, and [`clear`](Self::clear) zeroes
    /// `values` whole. Every other reader of `index` must go through
    /// [`support_len`](Self::support_len) or [`is_dense`](Self::is_dense).
    pub dense: bool,
    /// The support's size while dense-marked (`0` otherwise).
    pub dense_support: usize,
}

impl SparseVec {
    /// A zero vector sized for `m` positions: a dense all-zero `values` and an empty support.
    #[must_use]
    pub fn zeros(m: usize) -> Self {
        Self {
            values: vec![0.0; m],
            index: Vec::new(),
            dense: false,
            dense_support: 0,
        }
    }

    /// Whether the vector is dense-marked (its support is a count, not a list).
    #[must_use]
    pub fn is_dense(&self) -> bool {
        self.dense
    }

    /// The support's size — the listed positions, or the dense-marked count.
    #[must_use]
    pub fn support_len(&self) -> usize {
        if self.dense {
            self.dense_support
        } else {
            self.index.len()
        }
    }

    /// Mark the vector dense with `support` nonzeros: `values` holds the whole result and
    /// `index` lists nothing. The caller has already zeroed every entry under the sparse
    /// zero tolerance, exactly as a listing pass would have left them.
    pub(crate) fn mark_dense(&mut self, support: usize) {
        debug_assert!(self.index.is_empty());
        self.dense = true;
        self.dense_support = support;
    }

    /// Length `m` (the dense dimension), regardless of how many entries are in the support.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the dense dimension is `0`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Number of entries in the support (an upper bound on the true nonzero count — see the type
    /// contract; an explicit zero may sit in `index`).
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.index.len()
    }

    /// Reset to the zero vector by clearing **only** the `index`'d positions, then emptying the
    /// support. `O(nnz)`, never `O(m)` — the invariant that keeps the hyper-sparse win (zeroing all
    /// `m` entries every solve would dominate the `O(nnz)` solve itself).
    pub fn clear(&mut self) {
        if self.dense {
            self.values.fill(0.0);
            self.dense = false;
            self.dense_support = 0;
            return;
        }
        for &i in &self.index {
            self.values[i as usize] = 0.0;
        }
        self.index.clear();
    }

    /// Density `nnz / m` — the signal the adaptive sparse-vs-dense switch reads. `0.0` for an empty
    /// vector (`m == 0`).
    #[must_use]
    pub fn density(&self) -> f64 {
        if self.values.is_empty() {
            0.0
        } else {
            self.support_len() as f64 / self.values.len() as f64
        }
    }

    /// Whether the vector is sparse enough (`density < threshold`) to take the hyper-sparse path.
    /// Keeping the test here puts the adaptive switch in one place (hyper-sparsity).
    #[must_use]
    pub fn is_sparse(&self, threshold: f64) -> bool {
        self.density() < threshold
    }

    /// Push position `i` into the support and set its value, assuming `i` is **not** already in the
    /// support (the caller owns that invariant — the sparse solves visit each reachable position
    /// exactly once). Debug-asserts `i < m`.
    #[inline]
    pub(crate) fn push(&mut self, i: usize, v: f64) {
        debug_assert!(i < self.values.len());
        debug_assert!(!self.dense, "push into a dense-marked vector");
        self.values[i] = v;
        self.index.push(i as u32);
    }

    /// Rebuild the support from a dense vector: clear, then scatter every entry of `dense` whose
    /// magnitude exceeds the structural-zero tolerance into `values`/`index`. The bridge used by
    /// the default sparse impl (solve dense, then read the support out) and by tests building an
    /// oracle/expected vector. `dense.len()` must equal `m`.
    pub fn scatter_from_dense(&mut self, dense: &[f64]) {
        debug_assert_eq!(dense.len(), self.values.len());
        self.clear();
        for (i, &v) in dense.iter().enumerate() {
            if v.abs() > SPARSE_ZERO_TOL {
                self.push(i, v);
            }
        }
    }
}

/// Magnitude below which a scattered value counts as a structural zero and is left out of the
/// support. Matches the support tolerance the equivalence gate uses (milestone-4-scope), so the
/// dense oracle and the sparse path agree on what "nonzero" means.
pub(crate) const SPARSE_ZERO_TOL: f64 = 1e-12;

// Density-switch thresholds, mirrored from HiGHS's own factorization constants (hyper-sparsity). Take the
// hyper-sparse (reachability) path only when the *expected* result density is below the threshold;
// above it the dense `0..m` sweep wins and the bookkeeping of the sparse path is pure overhead
// (`25fv47`'s ~77 % BTRAN density takes the dense path, `80bau3b`/`greenbea`'s ~0–2 % the sparse).

/// FTRAN hyper-sparse density threshold (the same threshold HiGHS holds its own FTRAN to).
pub(crate) const K_HYPER_FTRAN: f64 = 0.10;
/// BTRAN hyper-sparse density threshold (the same threshold HiGHS holds its own BTRAN to).
pub(crate) const K_HYPER_BTRAN: f64 = 0.15;
/// Per-call **input**-density gate for the entering-column (`col_aq`) FTRAN class: the
/// reachability path is offered only when the seed itself is this sparse (the same input-density
/// gate HiGHS applies — the strict half of the class's two-signal gate).
pub(crate) const K_HYPER_COL_INPUT: f64 = 0.05;
/// `col_aq`-class **result**-density ceiling, the class-EWMA half of the two-signal gate: more
/// permissive than the τ-class [`K_HYPER_FTRAN`] because the strict per-call input gate above
/// carries half the protection. An offline simulation of this pair routed almost every solve the
/// way an oracle would.
// `col_aq`-class **result**-density ceiling, the class-EWMA half of the two-signal gate
// (the same class-EWMA gate HiGHS applies): more permissive than the τ-class [`K_HYPER_FTRAN`] because
// the strict per-call input gate above carries half the protection. The offline gate
// simulation measured this pair at ≤0.1% regret across the
// heavy cells, where the τ-shape single-threshold gate left a third of the oracle win unclaimed.
pub(crate) const K_HYPER_COL_CLASS: f64 = 0.15;

/// The default sparse solve: gather `rhs` to a dense buffer, run `solve` (the implementation's dense
/// FTRAN/BTRAN), and scatter the support back into `out`. Always correct — it *is* the dense solve —
/// so it is the oracle the specialized reachability path is checked against (the equivalence gate,
/// milestone-4-scope). It allocates two `m`-length scratch buffers; that is fine because this path
/// is the fallback / reference, never the hot path (a specialized `Basis` overrides the sparse
/// methods to avoid both the allocation and the `O(m)` sweep).
fn default_sparse_solve(
    out: &mut SparseVec,
    rhs: &SparseVec,
    solve: impl FnOnce(&[f64], &mut [f64]),
) {
    let m = out.values.len();
    debug_assert_eq!(rhs.values.len(), m);
    // Gather the RHS into a dense buffer. `rhs.values` is already dense and zero off its support, so
    // a clone is the dense form; clone keeps it independent of the caller's buffer.
    let dense_in = rhs.values.clone();
    let mut dense_out = vec![0.0; m];
    solve(&dense_in, &mut dense_out);
    out.scatter_from_dense(&dense_out);
}

/// A read-only view of the current basis: for each basis position `i` (a row of `B`), the
/// nonzeros of the basic variable's column in `[A | −I]`, as `(row, value)`.
///
/// The driver owns the column store and the `basis[i]` → variable map; it hands the factorizer
/// this view to (re)build `B` without copying the matrix.
pub trait BasisColumns {
    /// Number of basis positions (== number of rows `m`).
    fn len(&self) -> usize;
    /// Whether the basis is empty (`m == 0`).
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Visit the nonzeros `(row, value)` of the column basic in position `i`.
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64));
    /// The column basic in position `i` as its stored `(rows, values)` runs, when the source
    /// holds them contiguously — the same entries [`column`](Self::column) visits, in the same
    /// order, explicit zeros included. `None` (the default) when the source has no such runs,
    /// and the consumer falls back to the callback.
    fn column_slices(&self, _i: usize) -> Option<(&[u32], &[f64])> {
        None
    }
}

/// The basis-factorization strategy (ADR 0002 (Pluggable strategies)): FTRAN / BTRAN against a maintained factorization
/// of `B`, a cheap per-pivot `update`, and a from-scratch `refactorize`.
///
/// Two solve forms share the same factors: the **dense** [`ftran`](Basis::ftran)/[`btran`](Basis::btran)
/// (dense-in / dense-out, the always-correct path and the oracle) and the **hyper-sparse**
/// [`ftran_sparse`](Basis::ftran_sparse)/[`btran_sparse`](Basis::btran_sparse), which take and return
/// the dual-form [`SparseVec`] and do `O(nnz touched)` work when the result is far sparser than `m`
/// (hyper-sparsity). The sparse pair has a **default implementation** that wraps the dense solve and
/// scatters the support out, so every `Basis` answers it correctly; [`SparseLu`] overrides it with a
/// reachability (Gilbert–Peierls) solve and an internal density-threshold switch back to the dense
/// sweep. The driver owns the working buffers and passes them in, so a solve never allocates on the
/// hot path once warmed.
pub trait Basis {
    /// The component's name, as [`Solution::composition`](crate::lp::Solution::composition) reports it.
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Rebuild the factorization from scratch for the given basis columns. Returns `false` if the
    /// basis is numerically singular (no usable pivot) — the driver must not let that happen, but
    /// we report it rather than panic.
    fn refactorize(&mut self, cols: &dyn BasisColumns) -> bool;

    /// **basis repair.** When [`refactorize`](Basis::refactorize) reports the basis singular,
    /// return the rank-completion pivots — one `(position, row)` pair per missing rank — so the driver
    /// can restore full rank: evict the redundant basic column at **basis position** `position` and
    /// install the logical `−e_row` (which pivots the otherwise-unpivotable **row** `row`) in its
    /// place. Both sets are computed by the same deterministic **exact** elimination, so the pairing is
    /// stable. An empty result means the basis is actually full-rank (a false singular the *exact*
    /// analysis factors fine), or the factorization offers no singularity analysis (the default) — in
    /// either case the driver stops safely as before, so only [`SparseLu`] need implement it.
    ///
    /// Pairing the *redundant column* with the *missing row* (not, naïvely, the dependent row's own
    /// position) is what makes the repair correct: evicting an arbitrary column would destroy a pivot
    /// some other row needs (the `dependent_rows`-evict-own-position attempt left the basis singular).
    ///
    /// `deadline` bounds the O(m³) exact elimination against the solve's resource cap: armed
    /// and reached, the analysis returns `None` — the driver treats that exactly like an unrepairable
    /// singular and stops with the resource-limit status. `Some(vec)` is a completed analysis (an
    /// empty `vec` = actually full-rank / no analysis offered). A `None` deadline, or one never
    /// reached, yields the byte-identical result of the unbounded search. The default offers no
    /// analysis, so it ignores the deadline and returns `Some(empty)`.
    fn dependent_pivots(
        &self,
        cols: &dyn BasisColumns,
        deadline: Option<std::time::Instant>,
    ) -> Option<Vec<(usize, usize)>> {
        let _ = (cols, deadline);
        Some(Vec::new())
    }

    /// **Escalate the factorization's threshold-pivoting tolerance on numerical trouble** (HiGHS
    /// its reinvert-on-numerical-trouble rule). The driver calls this when its α cross-check fires
    /// within a few updates of a rebuild — the factor disagrees with itself before eta drift could
    /// explain it, so the next from-scratch factorization should admit only more stable pivots.
    /// Returns the tolerance now in force. A *hint*: only a threshold-pivoting factorization has
    /// anything to escalate, so the default is a no-op returning `0.0`; [`SparseLu`] escalates
    /// `τ` 0.1 → 0.5 (×5, capped) and reads it at every rebuild.
    fn escalate_pivot_threshold_hint(&self) -> f64 {
        0.0
    }

    /// **instance-adaptive DSE-recompute hint.** Route the DSE-weight recompute through the batched
    /// B⁻ᵀ row-norms kernel (`true`, the shipped default) or the per-row BTRAN recompute (`false`)
    /// — the seam [`crate::lp::adaptive::instance::dse_batch`] applies its per-instance decision
    /// through here when the unit is armed
    /// ([`Options::adaptive_dse_batch_enabled`](crate::lp::simplex::Options::adaptive_dse_batch_enabled)).
    /// A *hint* because only an implementation with the batched kernel has anything to route: the
    /// default is a no-op, so impls without the kernel ([`DenseInverse`]) honestly ignore it rather
    /// than emulate a knob they don't have. [`SparseLu`] forwards to its
    /// `set_dse_recompute_batched` setter.
    // **instance-adaptive DSE-recompute hint.** Route the DSE-weight recompute through the
    // batched B⁻ᵀ row-norms kernel (`true`, the shipped default) or the per-row BTRAN carry
    // (`false`) — the seam [`crate::lp::adaptive::instance::dse_batch`] applies its per-instance
    // decision through here when the unit is armed
    // ([`Options::adaptive_dse_batch_enabled`](crate::lp::simplex::Options::adaptive_dse_batch_enabled)).
    // A *hint* because only an implementation with the batched kernel has anything to route:
    // the default is a no-op, so impls without the kernel ([`DenseInverse`]) honestly ignore it
    // rather than emulate a knob they don't have. [`SparseLu`] forwards to its
    // `set_dse_recompute_batched` setter.
    fn set_dse_recompute_batched_hint(&self, batched: bool) {
        let _ = batched;
    }

    /// **instance-adaptive refactorize-clock hint.** Set the synthetic refactorize clock's α for
    /// this solve — `Some(α)` refactorizes once the eta file's accumulated multiplier nnz exceeds
    /// `α × base fill`, `None` disarms the clock back to the eta-count budget and the residual
    /// trigger. The seam [`crate::lp::adaptive::instance::refactor_clock`] applies its per-instance decision
    /// through here when the unit is armed
    /// ([`Options::adaptive_refactor_clock_enabled`](crate::lp::simplex::Options::adaptive_refactor_clock_enabled)).
    /// A *hint* because only an implementation with a synthetic clock has anything to set: the
    /// default is a no-op, so impls without one ([`DenseInverse`]) honestly ignore it rather than
    /// emulate a knob they don't have. [`SparseLu`] forwards to its α setter.
    fn set_refactor_clock_hint(&self, alpha: Option<f64>) {
        let _ = alpha;
    }

    /// FTRAN: solve `B x = rhs`, writing `x` into `out` (length `m`).
    fn ftran(&self, rhs: &[f64], out: &mut [f64]);

    /// FTRAN from a **sparse right-hand side** given as `(row, value)` pairs — the entering
    /// column's few nonzeros, a sparse BTRAN result feeding a dense-result solve — writing the
    /// dense `x` into `out` (length `m`). Same answer as [`ftran`](Basis::ftran) on the scattered
    /// vector, bit for bit. The default scatters the pairs into a dense buffer and calls
    /// `ftran`; an implementation that seeds its own work vector directly ([`SparseLu`]'s lean
    /// packed path) overrides it and skips the `m`-length permutation gather a dense seed pays.
    fn ftran_seeded(&self, seeds: &mut dyn Iterator<Item = (u32, f64)>, out: &mut [f64]) {
        let mut rhs = vec![0.0; out.len()];
        for (row, v) in seeds {
            rhs[row as usize] = v;
        }
        self.ftran(&rhs, out);
    }

    /// BTRAN: solve `Bᵀ y = rhs`, writing `y` into `out` (length `m`).
    fn btran(&self, rhs: &[f64], out: &mut [f64]);

    /// Hyper-sparse FTRAN: solve `B x = rhs` for a (typically sparse) `rhs`, writing `x` into `out`
    /// in dual form ([`SparseVec`]: dense values + the support `index`). `out` is `clear`ed first,
    /// so the caller may reuse a buffer across solves without an `O(m)` reset.
    ///
    /// The default implementation scatters `rhs` to a dense buffer, calls the dense
    /// [`ftran`](Basis::ftran), and reads the support back out — always correct, the same answer the
    /// dense path gives (it *is* the dense path), so it serves as the oracle. An implementation that
    /// can exploit sparsity (e.g. [`SparseLu`]) overrides this with a reachability solve and decides
    /// **internally** whether the sparse path or a dense sweep is cheaper for the observed density
    /// (the adaptive switch lives here, not in the caller).
    fn ftran_sparse(&self, rhs: &SparseVec, out: &mut SparseVec) {
        default_sparse_solve(out, rhs, |dense_in, dense_out| {
            self.ftran(dense_in, dense_out)
        });
    }

    /// Class-routed FTRAN for the **entering-column** (`col_aq`) solve class: same contract
    /// as [`ftran_sparse`](Basis::ftran_sparse), but an implementation that keeps per-class
    /// result-density estimates (the same per-class density estimate HiGHS keeps) routes this call on the col class's
    /// **own** estimate instead of the shared/τ-class one — class mixing in a single estimator is
    /// the measured misroute mechanism the per-class split removes. The default forwards to
    /// `ftran_sparse`.
    fn ftran_sparse_col(&self, rhs: &SparseVec, out: &mut SparseVec) {
        self.ftran_sparse(rhs, out);
    }

    /// Hyper-sparse FTRAN for a consumer that reads `out.values` densely and needs the support
    /// only as a count (the DSE weight update's τ): a basis may mark a dense result dense
    /// (`SparseVec::mark_dense`) instead of listing it. Pass-through by default.
    fn ftran_sparse_dense_ok(&self, rhs: &SparseVec, out: &mut SparseVec) {
        self.ftran_sparse(rhs, out);
    }

    /// Hyper-sparse BTRAN: solve `Bᵀ y = rhs` for a (typically sparse) `rhs`, writing `y` into `out`
    /// in dual form. Same contract and default-impl shape as [`ftran_sparse`](Basis::ftran_sparse).
    fn btran_sparse(&self, rhs: &SparseVec, out: &mut SparseVec) {
        default_sparse_solve(out, rhs, |dense_in, dense_out| {
            self.btran(dense_in, dense_out)
        });
    }

    /// **batched DSE-recompute.** Fill `out[i] = ‖B⁻ᵀ e_i‖²` (the exact squared row-norms of
    /// `B⁻¹` — the DSE reference weights, unfloored) for all `i` in `0..m` in ONE pass, and return
    /// `true`. The default returns `false` (no batched kernel) so the caller keeps the per-row BTRAN
    /// loop; [`SparseLu`] overrides it with a cache-blocked multi-RHS pass — but only when its
    /// batched routing is armed (default off), so the shipped path is unchanged.
    /// Arm the next FTRAN to stash its pre-U intermediate (`R^-1 L^-1 P a_q`) for the
    /// FT update, which otherwise recomputes it from the raw column. Advisory: an implementation
    /// may ignore it, and a stash is only ever consumed by the update immediately following the
    /// solve that produced it. Default: no-op.
    fn arm_spike_stash(&self) {}

    fn btran_row_norms(&self, _out: &mut [f64]) -> bool {
        false
    }

    /// Update the factorization after the basic variable in position `leaving` is replaced by the
    /// entering column. `ftran_col` is the entering column's **pre-pivot FTRAN image** `B⁻¹ a_q`
    /// (so `ftran_col[leaving]` is the pivot); `entering_col` is the **raw** sparse column `a_q`
    /// (original row indices), which a Forrest–Tomlin update needs to form the spike `L⁻¹ P a_q`.
    /// A product-form (eta) update only needs `ftran_col` and ignores `entering_col`.
    ///
    /// Returns `false` if the pivot is too small to use (numerically singular update); the driver
    /// should refactorize and retry, or treat the basis as singular.
    fn update(&mut self, leaving: usize, ftran_col: &[f64], entering_col: &[(usize, f64)]) -> bool;

    /// [`update`](Self::update) with the **pivotal row's BTRAN image** `ρ = B⁻ᵀe_leaving` when the
    /// caller has it (the dual simplex — CHUZR's selection BTRAN leaves ρ live, so this is free).
    /// The append scheme consumes `(aq-image, ρ)` — the PF eta is ρ itself — while the default
    /// bump-retriangularization scheme ignores ρ; a factorization that implements only the default
    /// scheme (or a caller without a valid ρ, e.g. the primal loops) routes through plain `update`.
    /// `ρ` must be the pivotal row of `B⁻¹` for the **same basis `B` the update is applied to** —
    /// valid across a mid-iteration refactorize (same `B`, fresh factors), never across a pivot.
    // [`update`](Self::update) with the **pivotal row's BTRAN image** `ρ = B⁻ᵀe_leaving` when the
    // caller has it (the dual spine — CHUZR's selection BTRAN leaves ρ live, so this is
    // free). The append scheme (the same Forrest-Tomlin update HiGHS runs) consumes `(aq-image, ρ)` — the PF eta is ρ itself —
    // while the carry's bump-retriangularization scheme ignores ρ; a factorization that
    // implements only the carry scheme (or a caller without a valid ρ, e.g. the primal loops)
    // routes through plain `update`. `ρ` must be the pivotal row of `B⁻¹` for the **same basis
    // `B` the update is applied to** — valid across a mid-iteration refactorize (same `B`,
    // fresh factors), never across a pivot.
    fn update_with_pivot_row(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        entering_col: &[(usize, f64)],
        _pivotal_row: &SparseVec,
    ) -> bool {
        self.update(leaving, ftran_col, entering_col)
    }

    /// [`update`](Self::update) with the entering column in the **column store's own form**: two
    /// parallel slices, `rows` (`u32` row indices) and `vals`, always the same length.
    ///
    /// This is what the driver calls. The store is flat CSC — `4 + 8` bytes an entry, no
    /// per-column indirection — so handing it to a factorization as `(usize, f64)` pairs would
    /// mean gathering `nnz(a_q)` entries into a scratch buffer on **every pivot**, for the sole
    /// purpose of changing a layout. The default implementation does exactly that gather and
    /// delegates, so an implementor that only has [`update`](Self::update) keeps working
    /// unchanged; an implementor that can read the two slices overrides this and the gather never
    /// happens.
    fn update_csc(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        rows: &[u32],
        vals: &[f64],
    ) -> bool {
        let aq: Vec<(usize, f64)> = rows
            .iter()
            .zip(vals)
            .map(|(&r, &v)| (r as usize, v))
            .collect();
        self.update(leaving, ftran_col, &aq)
    }

    /// [`update_with_pivot_row`](Self::update_with_pivot_row) in the column store's own two-slice
    /// form, for the same reason [`update_csc`](Self::update_csc) exists.
    fn update_with_pivot_row_csc(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        rows: &[u32],
        vals: &[f64],
        pivotal_row: &SparseVec,
    ) -> bool {
        let aq: Vec<(usize, f64)> = rows
            .iter()
            .zip(vals)
            .map(|(&r, &v)| (r as usize, v))
            .collect();
        self.update_with_pivot_row(leaving, ftran_col, &aq, pivotal_row)
    }

    /// Whether the factorization wants a refactorize before the next pivot (eta file grown past
    /// its budget, or accuracy/age limit). The driver checks this each iteration.
    fn needs_refactorize(&self) -> bool;

    /// Ask for a rebuild before the next pivot on evidence the factorization cannot see itself —
    /// the driver's periodic `x_B` resync measuring drift above the quiet bar
    /// (`Options::rebuild_on_drift`). Cleared by the refactorize it causes. Nothing for a
    /// factorization without an eta chain.
    fn request_refactorize(&self) {}

    /// Move the eta-count budget (`eta_budget`) after construction — the driver raises it to a
    /// memory guard when the drift-triggered rebuild is armed; `None` leaves it where it is.
    fn set_eta_budget_hint(&self, _k: Option<usize>) {}

    /// Arm the eta-walk work clock (`Options::rebuild_work_clock`): rebuild once the solves' visited
    /// nodes since the last rebuild exceed `rho` times the fresh factor's nonzeros (its fill plus
    /// the `m` diagonal entries). `None` disarms.
    /// Nothing for a factorization without the clock.
    fn set_work_clock_hint(&self, _rho: Option<f64>) {}

    /// Rebuilds the work clock ordered since the factorization was built (its firing observable).
    fn work_clock_refactorizes(&self) -> u64 {
        0
    }

    /// Arm the amortized refactorize clock (`Options::rebuild_amortized_clock`): rebuild when the forward
    /// solves' work in the update part of the factor reaches the rebuild's own work. A no-op for a
    /// basis without update-part tick counts.
    fn set_amortized_clock_hint(&self, _on: bool) {}

    /// Rebuilds the amortized clock ordered (`0` when it is disarmed or unsupported).
    fn amortized_clock_refactorizes(&self) -> u64 {
        0
    }

    /// The work the factorization has done since it was built, in deterministic units: each
    /// solve leg's visited nodes (a dense solve counts its `m` rows), each update's eta and spike
    /// entries, each rebuild's factor nonzeros plus `m`. Monotone and never reset, so a caller
    /// reads differences; the same solve sequence reads the same count on every run. The
    /// simplex adds its own passes over vectors and the matrix to it
    /// ([`Solution::work`](crate::lp::Solution::work)). A factorization that does not count reports
    /// `0`, and then only those passes are counted.
    fn work(&self) -> u64 {
        0
    }

    /// Number of product-form updates accumulated since the last refactorize. The driver uses it to
    /// skip its residual check while the chain is too short to have drifted. Defaults to `0` for
    /// factorizations without an eta chain (e.g. the dense inverse).
    fn eta_count(&self) -> usize {
        0
    }

    /// The eta-chain budget: the maximum number of product-form updates before `needs_refactorize`
    /// forces a rebuild. The driver uses it to set the x_B long-chain resync threshold relative to
    /// the budget instead of as a fixed constant — so the guard fires only in the last few pivots
    /// before a forced rebuild (where drift is worst), not halfway through the chain. Defaults to
    /// `usize::MAX` for factorizations without a count cap (e.g. the dense inverse), which keeps
    /// their threshold effectively infinite (the guard never fires, since `eta_count` always
    /// returns 0 for those).
    /// How many hyper-sparse solves the **cancel** sent to the dense sweep (the reachability pass
    /// overran its budget). `0` for an implementation without the device, and by default, since the
    /// default never arms it.
    // The eta-chain budget: the maximum number of product-form updates before
    // `needs_refactorize` forces a rebuild. The driver uses it to set the x_B long-chain
    // resync threshold relative to the budget instead of as a fixed constant — so the guard
    // fires only in the last few pivots before a forced rebuild (where drift is worst), not
    // halfway through the chain. Defaults to `usize::MAX` for factorizations without a count
    // cap (e.g. the dense inverse), which keeps their threshold effectively infinite (the guard
    // never fires, since `eta_count` always returns 0 for those).
    // How many hyper-sparse solves the **cancel** sent to the dense sweep (the reachability
    // pass overran its budget). `0` for an implementation without the device, and for the
    // carry, which never arms it.
    fn hyper_cancels(&self) -> u64 {
        0
    }

    /// Second triangles the per-triangle routing sent dense (`0` without the device or with it
    /// disarmed, which is the default).
    // Second triangles the per-triangle routing sent dense (`0` without the device or with it
    // disarmed, which is the carry).
    fn hyper_triangle_dense_legs(&self) -> u64 {
        0
    }

    /// Solve legs the packed sparse kernels ordered by the mark-walk emit (`0` without the seam or
    /// with it disarmed, which is the default).
    // Solve legs the packed sparse kernels ordered by the mark-walk emit (`0` without the
    // seam or with it disarmed, which is the carry).
    fn solve_mark_walk_emits(&self) -> u64 {
        0
    }

    /// Inversions the single-pass build ran (`0` without the seam or with it disarmed, which is the
    /// default).
    // Inversions the single-pass build ran (`0` without the seam or with it disarmed, which is
    // the carry).
    fn invert_single_pass_inverts(&self) -> u64 {
        0
    }

    /// Dense FTRANs the lean dense path ran (`0` without the seam or with it disarmed, which is the
    /// default).
    /// Dense FTRANs seeded from a sparse right-hand side by [`ftran_seeded`](Basis::ftran_seeded)'s
    /// direct path; `0` where the default scatter-then-solve ran.
    // Dense FTRANs the lean dense path ran (`0` without the seam or with it disarmed, which is
    // the carry).
    // Dense FTRANs seeded from a sparse right-hand side by [`ftran_seeded`](Basis::ftran_seeded)'s
    // direct path (the non-vacuity observable); `0` where the default scatter-then-solve ran.
    fn dense_solve_seeded_solves(&self) -> u64 {
        0
    }

    fn dense_solve_lean_solves(&self) -> u64 {
        0
    }

    fn eta_budget(&self) -> usize {
        usize::MAX
    }

    /// Live nonzeros in the base triangular factors of the current factorization (`nnz(L) + nnz(U)`),
    /// the **fill** the pivot ordering controls. The LU-ordering characterization samples this
    /// after each refactorize to measure factor density vs the reduced-matrix density. Defaults to `0`
    /// for factorizations that carry no explicit sparse factors (e.g. the dense inverse). Read-only.
    fn base_lu_nnz(&self) -> usize {
        0
    }

    /// Feed the entering-column class's density estimator on **every** dense-routed solve,
    /// from a strided sample of the result, instead of on every `K_COL_OBS_STRIDE`-th solve from
    /// the whole of it. The scan budget is identical — `m/STRIDE` positions per call either way —
    /// so this re-allocates the same cost rather than adding one.
    ///
    /// It exists because striding *in time* is what makes the class gate sticky. The estimator
    /// rises by halving the gap and falls by a 0.95 decay, so one dense result parks the class in a
    /// single step and 37 consecutive sparse observations are needed to return — which the default
    /// strided observation can only collect over 296 consecutive dense-routed solves, and observing
    /// every call collects over 37.
    ///
    /// Default no-op, and `false` gives bit-identical results to the default.
    // It exists because striding *in time* is what makes the class gate sticky. The estimator
    // rises by halving the gap and falls by a 0.95 decay, so one dense result parks the class in
    // a single step and 37 consecutive sparse observations are needed to return — which the carry
    // can only collect over 296 consecutive dense-routed solves, and observing every call
    // collects over 37.
    //
    // Default no-op, and `false` is byte-identical to the carry.
    fn set_col_obs_sampled(&mut self, on: bool) {
        let _ = on;
    }

    /// Opt into the column-scatter dense FTRAN U-back-solve (the same shape HiGHS's own FTRAN U-solve uses) instead of
    /// the shipped row dot-product. Default no-op (only [`SparseLu`] has the two forms); the driver
    /// calls it once from [`Options`](crate::lp::simplex::Options) at construction. NOT bit-identical when
    /// on (reassociates the FP sum → can flip a ratio-test tie — math-gated, oracle-gated).
    fn set_u_back_colscatter(&mut self, on: bool) {
        let _ = on;
    }

    /// Opt into the append FT-update scheme (sequence-end delete/append + product-form pivotal-row
    /// etas — zero U fill per update) in place of the default bump retriangularization. Swaps the
    /// per-pivot update kernel and the four solves' U legs together. Default no-op (only
    /// [`SparseLu`] carries both schemes); the driver calls it once from
    /// [`Options`](crate::lp::simplex::Options) at construction. When on, results are not
    /// bit-identical even at a fresh factor (sequence-order scatter U legs reassociate the FP
    /// sums), but the optimum is the same. Default off.
    // Opt into the append FT-update scheme (the same Forrest-Tomlin update HiGHS runs: sequence-end delete/append +
    // product-form pivotal-row etas — zero U fill per update) in place of the carry's bump
    // retriangularization. Swaps the per-pivot update kernel AND the four solves' U legs together
    // (a whole-configuration race arm, ADR 0009 (Racing an approach: the build-gate vs the ship-gate)). Default no-op (only [`SparseLu`] carries both
    // schemes); the driver calls it once from [`Options`](crate::lp::simplex::Options) at
    // construction. NOT bit-identical when on, even at a fresh factor (sequence-order scatter U
    // legs reassociate the FP sums) — same-optimum-gated, default off, carry sacrosanct.
    fn set_ft_scheme_append(&mut self, on: bool) {
        let _ = on;
    }

    /// **Packed FT-update scheme** — arm the packed-store Forrest–Tomlin update (the append
    /// scheme's sequence-end algebra on a column-wise U packed once per refactorize, the spike and
    /// the pivotal-row partial BTRAN taken from the solves that already computed them). Swaps the
    /// update kernel and the four solves' U legs together. Default no-op (only [`SparseLu`] carries
    /// it); the driver calls it once from [`Options`](crate::lp::simplex::Options) at construction,
    /// after the append setter; it lands only on a scheme nothing else claimed, so an explicitly
    /// named `append` keeps precedence. Not bit-identical to the bump scheme, but reaches the same
    /// optimum. The shipped default since
    /// ADR 0074 (the packed FT-update scheme is the shipped default).
    // **Packed FT-update scheme** — arm the packed-store Forrest–Tomlin update (the append
    // scheme's sequence-end algebra on a column-wise U packed once per refactorize, the spike
    // and the pivotal-row partial BTRAN taken from the solves that already computed them).
    // Swaps the update kernel AND the four solves' U legs together. Default no-op (only
    // [`SparseLu`] carries it); the driver calls it once from
    // [`Options`](crate::lp::simplex::Options) at construction, after the append setter; it lands
    // only on a scheme nothing else claimed, so an explicitly named `append` keeps precedence.
    // NOT bit-identical to the carry — same-optimum-gated. The shipped default since
    // ADR 0074 (the packed FT-update scheme is the shipped default).
    fn set_ft_scheme_packed(&mut self, on: bool) {
        let _ = on;
    }

    /// Arm the next BTRAN to capture its `Uᵀ`-leg partial `U⁻ᵀe_row` for the packed FT
    /// update, whose row eta is exactly that vector (the caller is about to BTRAN the unit
    /// vector `e_row`, the pivotal row). Advisory: an implementation may ignore it, and a
    /// capture is consumed only by an update naming the same leaving row before any other BTRAN
    /// or refactorize. Default: no-op.
    fn arm_pivot_row_stash(&self, row: usize) {
        let _ = row;
    }

    /// **Commit B** — arm the column-driven FT-update delete bookkeeping (drop the leaving column
    /// via the maintained `u_col_adj` instead of scanning every above-window row). Default no-op
    /// (only [`SparseLu`] carries the variant); the driver calls it once from
    /// [`Options`](crate::lp::simplex::Options) at construction. **Byte-identical** when on
    /// (per-row content preserved); default off.
    // **Commit B** — arm the column-driven FT-update delete bookkeeping (drop the leaving
    // column via the maintained `u_col_adj` instead of scanning every above-window row). Default
    // no-op (only [`SparseLu`] carries the variant); the driver calls it once from
    // [`Options`](crate::lp::simplex::Options) at construction. **Byte-identical** when on (per-row
    // content preserved); default off, carry sacrosanct.
    fn set_ft_update_column_u(&mut self, on: bool) {
        let _ = on;
    }

    /// **consumption-aware adjacency guard** — arm the relaxed live-nnz patch guard used by the FT
    /// commit when [`set_ft_update_column_u`](Self::set_ft_update_column_u) is also on (the
    /// column-driven delete is the every-update consumer it is tuned for). Default no-op (only
    /// [`SparseLu`] carries the guard); the driver calls it once from
    /// [`Options`](crate::lp::simplex::Options) at construction. **No effect** unless the
    /// column-driven delete is on, so the default path keeps the shipped `× 3` guard byte-for-byte;
    /// default off.
    // **consumption-aware adjacency guard** — arm the relaxed live-nnz patch guard used by the
    // FT commit when [`set_ft_update_column_u`](Self::set_ft_update_column_u) is also on (the
    // column-driven delete is the every-update consumer it is tuned for). Default no-op (only
    // [`SparseLu`] carries the guard); the driver calls it once from
    // [`Options`](crate::lp::simplex::Options) at construction. **No effect** unless the column-driven
    // delete is on, so the carry path keeps the shipped `× 3` guard byte-for-byte; default off.
    fn set_adj_guard_consumption(&mut self, on: bool) {
        let _ = on;
    }

    /// **The anchored column store** — label the maintained `u_col_adj` by base row id instead of
    /// U-position, so the FT commit's class-3 relabel sweep disappears and the patch becomes
    /// width-independent. Default no-op (only [`SparseLu`] carries the store); the driver calls it
    /// once from [`Options`](crate::lp::simplex::Options) at construction. **Bit-identical** when
    /// on; default off.
    // **The anchored column store** — label the maintained `u_col_adj` by base row id
    // instead of U-position, so the FT commit's class-3 relabel sweep disappears and the patch
    // becomes width-independent. Default no-op (only [`SparseLu`] carries the store); the driver
    // calls it once from [`Options`](crate::lp::simplex::Options) at construction. **Bit-identical**
    // when on; default off, carry sacrosanct.
    fn set_u_anchor(&mut self, on: bool) {
        let _ = on;
    }

    /// **The shifted-row append rides the elimination's walk** — the FT update gathers the bump
    /// window twice (elim reads `spike[u_perm[k]]` at every position, then the append pass re-reads
    /// the same positions to test one nonzero); this collects the nonzeros in the first walk and
    /// deletes the second. Default no-op (only [`SparseLu`] runs an FT update); the driver calls it
    /// once from [`Options`](crate::lp::simplex::Options) at construction. **Bit-identical** when
    /// on; default off.
    // **The shifted-row append rides the elimination's walk** — the FT update gathers the
    // bump window twice (elim reads `spike[u_perm[k]]` at every position, then the append pass
    // re-reads the same positions to test one nonzero); this collects the nonzeros in the first
    // walk and deletes the second. Default no-op (only [`SparseLu`] runs an FT update); the driver
    // calls it once from [`Options`](crate::lp::simplex::Options) at construction. **Bit-identical**
    // when on; default off, carry sacrosanct.
    fn set_ft_shift_rides_elim(&mut self, on: bool) {
        let _ = on;
    }

    /// How many FT updates took the shifted-row append off elim's list. Defaults to `0` for
    /// implementations without an FT update, so a test can check the option fired (`on > 0 && off
    /// == 0`). Surfaced on [`Solution::shift_elim_updates`](crate::lp::solution::Solution).
    // How many FT updates took the shifted-row append off elim's list. Defaults to `0`
    // for implementations without an FT update — the guard-only counter shape the lever gate's
    // non-vacuity arm asserts on (`on > 0 && off == 0`). Surfaced on
    // [`Solution::shift_elim_updates`](crate::lp::solution::Solution).
    fn shift_elim_update_count(&self) -> u64 {
        0
    }

    /// How many shifted-row spike nonzeros were appended off elim's list — the coverage
    /// half of the non-vacuity pair. Surfaced on
    /// [`Solution::shift_elim_entries`](crate::lp::solution::Solution).
    fn shift_elim_entry_count(&self) -> u64 {
        0
    }

    /// How many class-routed entering-column FTRANs ([`ftran_sparse_col`]) took the
    /// sparse reachability path. Defaults to `0` for implementations without a class router — the
    /// guard-only counter shape the routing gate's non-vacuity arm asserts on (`on > 0 && off == 0`).
    /// Surfaced on [`Solution::col_ftran_sparse_routes`](crate::lp::solution::Solution).
    ///
    /// [`ftran_sparse_col`]: Basis::ftran_sparse_col
    /// How many per-pivot updates ran the append FT update scheme. Defaults to `0` (the default
    /// scheme, and any factorization without the append scheme), so a test can check the scheme
    /// fired (`on > 0 && off == 0`). Surfaced on
    /// [`Solution::append_updates`](crate::lp::solution::Solution).
    // [`ftran_sparse_col`]: Basis::ftran_sparse_col
    // How many per-pivot updates ran the append the FT update scheme. Defaults to `0`
    // (the carry, and any factorization without the scheme) — the guard-only counter shape the
    // scheme gate's non-vacuity arm asserts on (`on > 0 && off == 0`). Surfaced on
    // [`Solution::append_updates`](crate::lp::solution::Solution).
    fn append_update_count(&self) -> u64 {
        0
    }

    /// How many per-pivot updates ran the packed FT-update scheme. Defaults to `0` — the
    /// guard-only counter the packed gate's non-vacuity arm asserts on. Surfaced on
    /// [`Solution::packed_updates`](crate::lp::solution::Solution).
    fn packed_update_count(&self) -> u64 {
        0
    }

    /// How many per-pivot updates committed under the anchored column store. Defaults to
    /// `0` (any factorization without the store) — the guard-only counter shape the gate's
    /// non-vacuity arm asserts on. Surfaced on
    /// [`Solution::anchor_updates`](crate::lp::solution::Solution). Since the ADR 0036 (the maintained column store is labelled by anchor, not by U-position) flip the store is
    /// the DEFAULT, so the polarity inverts: the assertion is `default > 0`, and `== 0` under `lp.simplex.factorization.update.column_driven.anchor = false`.
    fn anchor_update_count(&self) -> u64 {
        0
    }

    /// Cumulative count of [`btran_sparse`](Basis::btran_sparse) calls that took the sparse
    /// reachability path. Paired with a caller-side count of a named BTRAN class, the difference
    /// says how many calls of that class the router sent **dense** — which is not the same
    /// question as how many of them *could* have gone sparse. Defaults to 0 (no router).
    fn sparse_btran_count(&self) -> u64 {
        0
    }

    /// How many times the entering-column class's density estimator has been fed from a
    /// **dense-routed** solve. The non-vacuity observable for the observation scheme: under the
    /// shipped time-strided scheme it is `dense_routed / K_COL_OBS_STRIDE`; under the sampled
    /// scheme it is `dense_routed`. Defaults to 0 (no estimator).
    fn col_obs_feed_count(&self) -> u64 {
        0
    }

    fn sparse_col_ftran_count(&self) -> u64 {
        0
    }

    /// How many FT commits the consumption-aware guard patched where the shipped `× 3` guard would
    /// have declined (the paired config's firing counter). Defaults to `0` (the default guard, and
    /// any factorization without the guard); `> 0` only when the paired `column_driven_update +
    /// column_driven_consumption_guard` config actually rescued a wide bump. Surfaced on
    /// [`Solution::adj_guard_relaxed_patches`](crate::lp::solution::Solution).
    // How many FT commits the consumption-aware guard patched where the shipped `× 3`
    // guard would have declined (the paired-config non-vacuity observable). Defaults to `0` (the
    // carry, and any factorization without the guard); `> 0` only when the paired
    // `column_driven_update + column_driven_consumption_guard` config actually rescued a wide bump. Surfaced on
    // [`Solution::adj_guard_relaxed_patches`](crate::lp::solution::Solution).
    fn adj_guard_relaxed_count(&self) -> u64 {
        0
    }

    /// Core-level route query for the entering-column class: would a col-class solve with an
    /// `rhs_nnz`-nonzero seed take the sparse reachability path? Lets the caller keep the **dense**
    /// route on its exact default shape (no dual-form scatter, no extra copy, which would cost time
    /// on models where the sparse path never fires) and enter
    /// [`ftran_sparse_col`](Basis::ftran_sparse_col) only when it will actually route sparse. Must
    /// agree with `ftran_sparse_col`'s internal predicate. Defaults to `false` (no router).
    // Core-level route query for the entering-column class: would a col-class solve
    // with an `rhs_nnz`-nonzero seed take the sparse reachability path? Lets the caller keep the
    // **dense** route on the carry's exact shape (no dual-form scatter, no extra copy — the first
    // ABBA measured that fallback overhead at +3–11% wall on the never-firing cells) and enter
    // [`ftran_sparse_col`](Basis::ftran_sparse_col) only when it will actually route sparse.
    // Must agree with `ftran_sparse_col`'s internal predicate. Defaults to `false` (no router).
    fn col_route_sparse(&self, rhs_nnz: usize) -> bool {
        let _ = rhs_nnz;
        false
    }

    /// Estimator feed for a **dense-routed** col-class solve: give the class's result-density
    /// estimator the dense image so a parked class can still observe its regime (and un-park when
    /// results turn sparse). Implementations subsample the O(m) support count so the dense route
    /// stays cheap. Default no-op.
    // Estimator feed for a **dense-routed** col-class solve: give the class's
    // result-density estimator the dense image so a parked class can still observe its regime
    // (and un-park when results turn sparse). Implementations subsample the O(m) support count so
    // the dense route stays carry-cheap. Default no-op.
    fn observe_col_result(&self, result: &[f64]) {
        let _ = result;
    }
}

// ---------------------------------------------------------------------------------------------
// Dense inverse — the milestone 1–2 baseline, moved behind the seam unchanged in semantics.
// ---------------------------------------------------------------------------------------------

/// Explicit dense `B⁻¹`, row-major `m×m`, with a product-form (eta) update each pivot.
///
/// The *simplest correct* factorization (the baseline): `O(m²)` storage and
/// per-pivot work. Kept as the reference implementation behind [`Basis`] — [`SparseLu`] is the
/// performance path; this stands as an oracle and a fallback for tiny `m`.
pub struct DenseInverse {
    m: usize,
    /// `binv[i*m + j]` — row-major inverse.
    binv: Vec<f64>,
}

impl DenseInverse {
    /// A dense inverse sized for `m` rows, initialized to the inverse of the all-logical starting
    /// basis (`−I`, whose inverse is `−I`).
    #[must_use]
    pub fn neg_identity(m: usize) -> Self {
        let mut binv = vec![0.0; m * m];
        for i in 0..m {
            binv[i * m + i] = -1.0;
        }
        Self { m, binv }
    }
}

impl Basis for DenseInverse {
    fn refactorize(&mut self, cols: &dyn BasisColumns) -> bool {
        // Build B dense (column-major in a row-major buffer) and invert by Gauss–Jordan with
        // partial pivoting. Only used by tiny instances / as a resync; not a hot path.
        let m = self.m;
        debug_assert_eq!(cols.len(), m);
        // a[i*m + j] = B[i][j]
        let mut a = vec![0.0; m * m];
        for j in 0..m {
            cols.column(j, &mut |row, val| a[row * m + j] = val);
        }
        let Some(inv) = gauss_jordan_inverse(&a, m) else {
            return false;
        };
        self.binv = inv;
        true
    }

    fn ftran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        for (i, oi) in out.iter_mut().enumerate() {
            let row = &self.binv[i * m..(i + 1) * m];
            *oi = row.iter().zip(rhs).map(|(&b, &vj)| b * vj).sum();
        }
    }

    fn btran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        out.iter_mut().for_each(|y| *y = 0.0);
        for (i, &ci) in rhs.iter().enumerate() {
            if ci != 0.0 {
                let row = &self.binv[i * m..(i + 1) * m];
                for (yj, &bij) in out.iter_mut().zip(row) {
                    *yj += bij * ci;
                }
            }
        }
    }

    fn update(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        _entering_col: &[(usize, f64)],
    ) -> bool {
        // The dense inverse updates from the FTRAN image alone (product form); the raw column an FT
        // update would need is unused here.
        let p = ftran_col[leaving];
        if p == 0.0 {
            return false;
        }
        let m = self.m;
        let pr = leaving * m;
        let inv_p = 1.0 / p;
        for x in &mut self.binv[pr..pr + m] {
            *x *= inv_p;
        }
        let pivot_row: Vec<f64> = self.binv[pr..pr + m].to_vec();
        for (i, &factor) in ftran_col.iter().enumerate() {
            if i == leaving || factor == 0.0 {
                continue;
            }
            let ir = i * m;
            for (x, &pj) in self.binv[ir..ir + m].iter_mut().zip(&pivot_row) {
                *x -= factor * pj;
            }
        }
        true
    }

    fn needs_refactorize(&self) -> bool {
        // The dense inverse carries no eta file; it never asks to refactorize on its own.
        false
    }
}

/// Invert an `m×m` row-major matrix by Gauss–Jordan with partial pivoting. `None` if singular.
fn gauss_jordan_inverse(a: &[f64], m: usize) -> Option<Vec<f64>> {
    let mut work = a.to_vec();
    let mut inv = vec![0.0; m * m];
    for i in 0..m {
        inv[i * m + i] = 1.0;
    }
    for col in 0..m {
        // Partial pivot: largest magnitude in this column at or below the diagonal.
        let mut piv = col;
        let mut best = work[col * m + col].abs();
        for r in (col + 1)..m {
            let v = work[r * m + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best == 0.0 {
            return None;
        }
        if piv != col {
            for j in 0..m {
                work.swap(col * m + j, piv * m + j);
                inv.swap(col * m + j, piv * m + j);
            }
        }
        let d = work[col * m + col];
        let inv_d = 1.0 / d;
        for j in 0..m {
            work[col * m + j] *= inv_d;
            inv[col * m + j] *= inv_d;
        }
        for r in 0..m {
            if r == col {
                continue;
            }
            let f = work[r * m + col];
            if f == 0.0 {
                continue;
            }
            for j in 0..m {
                work[r * m + j] -= f * work[col * m + j];
                inv[r * m + j] -= f * inv[col * m + j];
            }
        }
    }
    Some(inv)
}
