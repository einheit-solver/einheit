//! Sparse LU basis factorization — the milestone 3 replacement for the dense `B⁻¹`.
//!
//! Factors the `m×m` basis `B` as `P B Q = L U` (unit-lower `L`, upper `U`) by **right-looking
//! Gaussian elimination with Markowitz pivoting**: at each step pick the remaining nonzero that
//! minimizes the Markowitz fill estimate `(r−1)(c−1)` subject to a **threshold stability test**
//! (`|a| ≥ τ · max-in-column`) so the pivot is never tiny.
//!
//! The factors are stored in **elimination order** rather than as explicit permutation matrices —
//! step `k` records its pivot's original `(row, col)`, the L multipliers (sub-column), and the U
//! pivot row. Triangular solves walk that order, so no permutation bookkeeping leaks into the
//! solve loops.
//!
//! Per-pivot the simplex replaces one basis column; Phase 1 takes the *simplest correct* update —
//! a **product-form (eta) file** layered on the LU (`B_new⁻¹ = E⁻¹ B⁻¹`) — and **refactorizes**
//! periodically (eta budget) or on residual growth to reclaim sparsity and accuracy. Forrest–Tomlin
//! and hyper-sparsity are Phase 2.

use super::{Basis, BasisColumns};
// Re-import the `basis`-module items the split submodules reference as `super::…`: the
// monolithic `sparse_lu.rs` was a direct child of `basis`, so `super::SparseVec` / `super::K_HYPER_*`
// resolved to `basis`; the submodules are now grandchildren, so these names are pulled into this
// module's namespace to keep those byte-identical `super::…` paths resolving (now to `sparse_lu`).
use super::{K_HYPER_BTRAN, K_HYPER_COL_CLASS, K_HYPER_COL_INPUT, K_HYPER_FTRAN, SparseVec};

/// From-scratch LU factorization — the bucketed Markowitz pivot search + the `factorize_with` /
/// `dependent_pivots_impl` driver methods, carved out of `SparseLu`. Byte-identical move.
mod factorize;
mod flat_csc;
use factorize::InvertKernel;

/// The `iter-profile` basis dump: `refactorize` writes the basis it is handed to a file when
/// `EINHEIT_BASIS_DUMP` names a directory, for matched-basis replay of the factorization.
#[cfg(feature = "iter-profile")]
mod basis_dump;

/// Forrest–Tomlin update + factor-structure rebuilds (`ft_update`, `build_transpose_adj`,
/// `rebuild_u_col_adj`, the off-diagonal invariant), carved out of `SparseLu`
/// The `FtEtaFile` type stays here (shared with the solves). Byte-identical move.
mod ft_update;

/// The triangular solves (dense + hyper-sparse FTRAN/BTRAN, `reach_dfs`/`push_frame`) and the
/// bounds-check accessor (`solve_get`/`solve_get_mut`), carved out of `SparseLu`  — the
/// hot path, kept in one module so the DFS closures inline. `Reach`/`Frame`/`FlatRows` stay here
/// (struct-field / shared types). Byte-identical move.
mod solve;

/// The `Basis` trait impl for `SparseLu` — the pluggable seam (ADR 0002 (Pluggable strategies)) the driver dispatches
/// through, thin wiring over the `pub(super)` internals in `factorize`/`solve`/`ft_update`.
/// Byte-identical move.
mod basis_impl;

/// The **append FT-update scheme** — an alternative to the default bump retriangularization: delete
/// the pivotal row/column, append the spike column at the sequence end, `pivot·α` as the new pivot,
/// ρ̂ = `U⁻ᵀe_p` as a product-form eta. Zero U fill per update. Default off ([`FtScheme::Carry`]);
/// its own solve legs (sequence-order U legs), sharing L, the seed, and the eta-application loop
/// shapes with the default scheme.
// The **append FT-update scheme** (dual-store phase 3) — the raced challenger
// beside the carry's bump retriangularization: delete the pivotal row/column, append the spike
// column at the sequence end, `pivot·α` as the new pivot, ρ̂ = `U⁻ᵀe_p` as a product-form eta.
// Zero U fill per update. Default-off ([`FtScheme::Carry`]); its own solve arms (sequence-order
// U legs), sharing L, the seed, and the eta-application loop shapes with the carry.
mod append;

/// The **packed FT-update scheme** — the append scheme's sequence-end semantics on a
/// column-wise U that is packed once at refactorize and only ever swap-deleted from or appended
/// to, with the spike taken from the entering FTRAN's stash and the pivotal row's partial BTRAN
/// taken from the pivotal-row BTRAN's own `Uᵀ` leg. The shipped default at the `Options` level
/// since ADR 0074 (the packed FT-update scheme is the shipped default);
/// a raw `SparseLu` constructs as [`FtScheme::Carry`].
mod packed;
use packed::PackedCols;

/// Threshold-pivoting tolerance `τ`: a candidate pivot is rejected unless its magnitude is at least
/// `τ` times the largest magnitude in its column of the active submatrix. `0.1` is the classic
/// Suhl/Suhl–Suhl & most simplex-LU default — a sparsity/stability balance that keeps multipliers
/// `≤ 1/τ = 10`.
const PIVOT_THRESHOLD: f64 = 0.1;

/// **Escalation of `τ` on numerical trouble** (the same escalation shape HiGHS's own factorization
/// holds its threshold constants to: a change factor of 5, a max of 0.5, a default of 0.1). Each
/// firing of the driver's
/// α cross-check within a few updates of a rebuild multiplies `τ` by the factor, capped at the max:
/// 0.1 → 0.5 in one step. **Provisional**: HiGHS's constants, adopted unfitted.
const PIVOT_THRESHOLD_CHANGE_FACTOR: f64 = 5.0;
const PIVOT_THRESHOLD_MAX: f64 = 0.5;

/// A pivot smaller than this (after the threshold test, in absolute terms) is treated as a
/// structural zero — the basis is singular. Distinct from `τ`, which is *relative*.
const ZERO_PIVOT: f64 = 1e-12;

/// Default eta-budget cap: the count at which the eta chain is force-rebuilt regardless of the
/// driver's residual trigger. The residual-triggered refactorize is the primary *correctness*
/// control, but the cap is **not** a free backstop — it matters for *speed* on ill-conditioned
/// bases. A longer chain drifts `B^-1` harder, so the dual ratio test takes worse pivots, and the
/// residual check catches the drift only *after* the bad pivots are taken; the cap is what bounds
/// the drift early. Well-conditioned bases do amortize the factorize at a higher cap, so raising
/// this is a conditioning-aware / per-instance change, not a global bump.
// Default eta-budget cap: the count at which the eta chain is force-rebuilt regardless of the
// driver's residual trigger. The residual-triggered refactorize is the primary *correctness*
// control, but the cap is **not** a free backstop — it is load-bearing for *speed* on
// ill-conditioned bases. Measured: raising it 200→500 is a 29.6% broad-9 wall LOSS. A longer chain
// drifts `B^-1` harder, so the dual ratio-test takes worse pivots — greenbea +28% iters, 25fv47
// +59% iters with its residual trigger thrashing on the drifted dense LU (the residual check
// catches the drift only *after* the bad pivots are taken, so the cap, not the residual trigger,
// is what bounds the drift early). Well-conditioned bases do amortize the factorize bucket at a
// higher cap, but the ill-conditioned tier sinks the geomean. Raising this is therefore a
// conditioning-aware / per-instance change, not a global bump.
const DEFAULT_ETA_BUDGET: usize = 200;
/// The amortized refactorize clock's ceiling: it defers the count budget no further than the eta
/// chain's memory guard.
const ETA_CHAIN_GUARD: usize = crate::lp::simplex::ETA_CHAIN_GUARD;

/// Default synthetic-clock ratio
/// (ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)): refactorize when
/// the eta file's accumulated multiplier nnz exceeds `α ×` the base fill. The count budget above
/// and the residual trigger stay as the safety layers; `refactor_clock_off` disarms the clock and
/// leaves the count budget alone.
// Default synthetic-clock ratio (ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)): refactorize when the eta file's accumulated
// multiplier nnz exceeds `α ×` the base fill. Promoted by the ship-gate (Sprint-ON B/A 0.9362 at
// α=2; the sweep's aggregate-best — 25fv47 −16% iterations at zero extra rebuilds). The count
// budget above and the residual trigger stay as the safety layers; `refactor_clock_off` disarms
// back to the pre-count-only carry (the A arm of history).
pub(crate) const DEFAULT_REFACTOR_CLOCK_ALPHA: f64 = 2.0;

/// Default Markowitz candidate cap of 8 (the `min` against the live candidate count is implicit:
/// fewer than 8 live candidates just exhausts the buckets). Stability is byte-identical to the
/// exact search (the τ-threshold predicate and the largest-magnitude fallback are unchanged — the
/// cap only stops the *fill-merit* search early among already-threshold-passing pivots), and the
/// exact mode's full-bucket level scans are slow at large `m`.
// Default Markowitz candidate cap — the same cap of 8 HiGHS uses (the `min` against the live
// candidate count is implicit: fewer than 8 live candidates just exhausts the buckets). Math-signed as the Part 2 default:
// stability is byte-identical to the exact search (the τ-threshold predicate and the
// largest-magnitude fallback are unchanged — the cap only stops the *fill-merit* search early
// among already-threshold-passing pivots), it is HiGHS's shipped form, and the exact mode's
// full-bucket level scans lose at large `m` (brazil3: ~2.22 ms/iter exact vs ~0.78 capped).
// Measured: 3-Netlib SGM ×0.711 vs the pre-sweep (exact mode: ×0.848).
const DEFAULT_SEARCH_LIMIT: usize = 8;

/// **U-row relocation growth factor.** When an FT update grows a `U` row past its arena slot the
/// row relocates to the arena tail and claims `growth ×` the needed capacity. At `1` that is an
/// exact fit, so the row is full again immediately and the *next* append relocates too — every
/// append copies the whole row and the arena accrues `O(k²)` garbage over `k` appends. At `2` the
/// row claims geometric headroom: relocations fall to `O(log k)` and both the copying and the
/// garbage go linear.
///
/// Purely a layout choice — entry values and order are untouched, so every setting is
/// **bit-identical** in results.
// **U-row relocation growth factor** (ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry)). When an FT update grows a `U` row past its arena
// slot the row relocates to the arena tail and claims `growth ×` the needed capacity. At `1` that
// is an exact fit, so the row is full again immediately and the *next* append relocates too —
// every append copies the whole row and the arena accrues `O(k²)` garbage over `k` appends. At
// `2` the row claims geometric headroom: relocations fall to `O(log k)` and both the copying and
// the garbage go linear. 25fv47 pays 78154 relocations over 2767 updates at `1`, and 10751 at `2`.
//
// Purely a layout choice — entry values and order are untouched, so every setting is
// **bit-identical** in results. Promoted from the `1` carry on Sprint 0.9965 / Cruise 0.9939
// wall ratios, with the same optimum on every cell.
const U_ROW_GROWTH_DEFAULT: u32 = 2;

/// The **Forrest–Tomlin row-eta file** — the "R matrix" of the FT [`update`](Basis::update) chain,
/// living in **elimination-step space**. The factorization is `B = Pᵀ L R U`: `L` is the base
/// factor (untouched by updates), `R` the product of these row etas, `U` the evolving upper factor.
///
/// Each FT update replaces `U`'s leaving column with the spike, cyclically permutes the bump range
/// `[s, t]`, and eliminates the single residual bump row at step `target` (`= t`); the forward
/// multipliers from that elimination are one row eta.
///
/// Application (ordering is load-bearing):
/// FTRAN runs the row etas **forward, before** the `U` back-solve — `y[target] -= Σ f·y[src]` over
/// the eta's `(src, f)` multipliers. BTRAN runs them **reversed and transposed, after** the `Uᵀ`
/// solve — `y[src] -= f·y[target]`. Every `src` is an earlier elimination step (`src < target`).
///
/// Stored flat: `target[e]` is eta `e`'s bump-row step, and its `(src, f)` multipliers are
/// row `e` of the [`FlatRows`] arena — the dense solves walk every eta of the chain twice per
/// iteration, so the file streams instead of chasing one heap pointer per eta. Rows are append-only
/// (an update π-relabels indices in place but never grows an existing eta), so the arena carries no
/// relocation garbage and the π-relabel can sweep `mults.idx` whole.
struct FtEtaFile {
    /// The bump row's elimination step (`= t`) per eta. FTRAN reads it; BTRAN writes it.
    target: Vec<u32>,
    /// `(src, f)` forward-elimination multipliers (`src < target`) that cleared the bump row's
    /// sub-diagonal against the already-upper rows above it. Row `e` belongs to eta `e`.
    mults: FlatRows,
    /// Running multiplier nnz across all etas (the synthetic-clock numerator) —
    /// algorithm-essential decision state, O(1) maintained by [`push`](Self::push), reset by
    /// [`clear`](Self::clear).
    nnz: usize,
}

impl SparseLu {
    /// One solve leg reached `nodes` nodes: tick the eta-walk work clock (always on — the count
    /// is decision state, one add per leg; the clock itself is armed by `set_work_clock_hint`).
    #[inline]
    pub(super) fn walk_tick(&self, nodes: usize) {
        self.walk_work.set(self.walk_work.get() + nodes as u64);
        self.work_tick(nodes);
    }

    /// One forward solve walked the update part of the factor: the row etas (`eta_count` of them
    /// holding `eta_nnz` entries) and the appended `U` columns (`appended` of them, `applied`
    /// entries walked under a nonzero multiplier). Ticked with the field's weights; counted only
    /// while the amortized clock is armed.
    #[inline]
    pub(super) fn update_tick(
        &self,
        eta_count: usize,
        eta_nnz: usize,
        appended: usize,
        applied: usize,
    ) {
        if self.rebuild_amortized_clock.get() {
            let t = 20 * eta_count + 5 * eta_nnz + 10 * appended + 15 * applied;
            self.update_ticks.set(self.update_ticks.get() + t as u64);
        }
    }

    /// Add `units` to the factorization's work count ([`Basis::work`]): one add, never reset.
    ///
    /// [`Basis::work`]: crate::lp::basis::Basis::work
    #[inline]
    pub(super) fn work_tick(&self, units: usize) {
        self.work_done.set(self.work_done.get() + units as u64);
    }

    /// Measurement (the work clock's fill read): one solve walked the eta file and `U` with the
    /// fill the updates added since the rebuild — add both to the per-solve sums.
    #[cfg(feature = "ftran-profile")]
    #[inline]
    pub(super) fn st_walk_bump(&self) {
        self.st_walk_calls.set(self.st_walk_calls.get() + 1);
        self.st_walk_fill_sum
            .set(self.st_walk_fill_sum.get() + self.st_u_fill_added.get());
        self.st_walk_eta_sum
            .set(self.st_walk_eta_sum.get() + self.ft_etas.nnz() as u64);
    }

    /// Measurement: after an FT update, the fill `U` has gained since the rebuild.
    #[cfg(feature = "ftran-profile")]
    pub(super) fn st_u_fill_refresh(&self) {
        let now = self.u_rows.total_nnz() as u64;
        self.st_u_fill_added
            .set(now.saturating_sub(self.st_u_base_nnz.get()));
    }

    /// Measurement: a fresh factor — record its `U` fill as the base, nothing added yet.
    #[cfg(feature = "ftran-profile")]
    pub(super) fn st_u_fill_reset(&self) {
        self.st_u_base_nnz.set(self.u_rows.total_nnz() as u64);
        self.st_u_fill_added.set(0);
    }
}

impl FtEtaFile {
    fn new() -> Self {
        Self {
            target: Vec::new(),
            mults: FlatRows::new(),
            nnz: 0,
        }
    }

    fn len(&self) -> usize {
        self.target.len()
    }

    fn is_empty(&self) -> bool {
        self.target.is_empty()
    }

    fn clear(&mut self) {
        self.target.clear();
        self.mults.clear();
        self.nnz = 0;
    }

    /// Append one row eta (its multipliers in stored order).
    fn push(&mut self, target: usize, mults: &[(usize, f64)]) {
        self.target.push(target as u32);
        self.mults.push_row(mults);
        self.nnz += mults.len();
    }

    /// Total multiplier nnz accumulated since the last rebuild — the synthetic clock's
    /// work-unit numerator (O(1) maintained; every FTRAN/BTRAN streams these entries, so this IS
    /// the marginal per-solve cost the eta chain has added).
    #[inline]
    fn nnz(&self) -> usize {
        self.nnz
    }
}

/// CSR-style flat sparse-row storage: one contiguous `u32` index arena + one `f64` value arena,
/// rows addressed by per-row `(offset, len)` descriptors. Replaces `Vec<Vec<(usize, f64)>>` on the
/// solve hot paths: half-width indices and no per-row heap allocation or pointer chase — the
/// four dense triangular solves and the Gilbert–Peierls walks stream the arenas sequentially.
///
/// Index and value entries of a row sit at `idx[off..off+len]` / `val[off..off+len]`, in the same
/// entry order the nested-`Vec` layout kept, so every float op runs in the same order on the same
/// values — bit-identical to the layout it replaces.
///
/// **Arena invariant** (unchecked pass): `off.len() == len.len() == cap.len()`, and for every
/// row `k`: `len[k] <= cap[k]` and `off[k] + cap[k] <= idx.len() == val.len()`. Every constructor
/// and mutator preserves it (`push_row`/`append_entry`/`replace_row` reposition `off`/`cap` exactly
/// at the arena tail they extend; `truncate_row` only shrinks `len`; `move_descriptor` copies a
/// descriptor that already satisfies it). The accessors therefore index the arenas **unchecked** in
/// release (the pattern: a `debug_assert!` on the row id at entry, the interior arithmetic
/// in-range by this invariant) — these are the innermost loads of the factorize kernels and the
/// triangular solves, where a bounds check per element is pure overhead.
struct FlatRows {
    idx: Vec<u32>,
    val: Vec<f64>,
    off: Vec<u32>,
    len: Vec<u32>,
    /// Slot capacity per row (`cap[k] ≥ len[k]`): the arena space reserved at `off[k]`. A fresh
    /// build has `cap == len`; an FT update may shrink a row in place (capacity stays) or grow it —
    /// within `cap` in place, past it by relocating the row to the arena tail (the old slot becomes
    /// garbage until the next `clear`). Descriptors move freely; payloads never overlap.
    cap: Vec<u32>,
    /// **Position sidecar** — the bump kernel's, enabled by [`enable_pos`](Self::enable_pos): for
    /// the entry at arena slot `t`, `pos[t]` is its index in its column's live mirror list
    /// (`ColMirror`, the factorize kernel's column→rows adjacency kept exact). Empty unless
    /// enabled, parallel to `idx` while it is; only the kernel's tombstoned row update
    /// (`rewrite_row_tomb`) maintains it, so the solve-path mutators (`append_entry`,
    /// `remove_entry`, `replace_row`) never touch it.
    pos: Vec<u32>,
    /// **Relocation growth factor** — how much capacity a row claims when it outgrows its slot.
    /// `1` reserves an exact fit, so the row is full again immediately and the *next* append
    /// relocates too, copying the whole row every time: growth is `O(row)` per append and the
    /// arena accumulates `O(k²)` garbage over `k` appends. `≥ 2` reserves geometric headroom, so
    /// relocations fall to `O(log k)` and both the copying and the garbage become linear.
    ///
    /// HiGHS's own row-space relocation does the latter (relocate with doubled space), and the FT update is
    /// where it shows: our `pivot_ftupd` measures 11–42× its own per-call growth budget.
    ///
    /// **The default is `2` — geometric headroom.** Purely a layout choice: entry values and order
    /// are untouched, so every setting is bit-identical in results; `1` gives the exact-fit
    /// behaviour.
    // **The default is `2` — geometric headroom, the shipped carry since ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry).** Purely a
    // layout choice: entry values and order are untouched, so every setting is bit-identical in
    // results; `1` recovers the pre-ADR-0031 exact-fit behaviour byte-for-byte.
    growth: u32,
    /// Relocation count — the non-vacuity canary for [`growth`](Self::growth), and the direct
    /// measure of the mechanism. Pure measurement: the field does not exist in a default release
    /// build, so the bar is zero cycles, not a cheap branch.
    #[cfg(feature = "iter-profile")]
    relocations: u64,
}

impl Default for FlatRows {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(unsafe_code)] // unchecked indexing on a hot path: ADR 0004 (Hot-path zero-overhead policy)
impl FlatRows {
    fn new() -> Self {
        Self {
            idx: Vec::new(),
            val: Vec::new(),
            off: Vec::new(),
            len: Vec::new(),
            cap: Vec::new(),
            pos: Vec::new(),
            growth: U_ROW_GROWTH_DEFAULT,
            #[cfg(feature = "iter-profile")]
            relocations: 0,
        }
    }

    /// Drop all rows and entries; arenas keep their capacity for the next build.
    fn clear(&mut self) {
        self.idx.clear();
        self.val.clear();
        self.off.clear();
        self.len.clear();
        self.cap.clear();
        self.pos.clear();
    }

    /// Append a row at the arena tail from `(index, value)` pairs, preserving entry order.
    fn push_row(&mut self, entries: &[(usize, f64)]) {
        self.off.push(self.idx.len() as u32);
        self.len.push(entries.len() as u32);
        self.cap.push(entries.len() as u32);
        for &(i, v) in entries {
            self.idx.push(i as u32);
            self.val.push(v);
        }
    }

    /// Append one `(index, value)` entry to row `k`, preserving the row's entry order. Grows in
    /// place when the slot has spare capacity; otherwise relocates the row's payload to the arena
    /// tail, claiming [`growth`](Self::growth)× the needed size as headroom.
    fn append_entry(&mut self, k: usize, i: usize, v: f64) {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        // SAFETY: `k` asserted above; descriptor reads are in range by the arena invariant.
        let (off, len, cap) = unsafe {
            (
                *self.off.get_unchecked(k) as usize,
                *self.len.get_unchecked(k) as usize,
                *self.cap.get_unchecked(k) as usize,
            )
        };
        if len < cap {
            // SAFETY: `off + cap <= idx.len()` (arena invariant) and `len < cap`.
            unsafe {
                *self.idx.get_unchecked_mut(off + len) = i as u32;
                *self.val.get_unchecked_mut(off + len) = v;
            }
        } else {
            // Relocate to the tail: copy the payload, then push the new entry.
            #[cfg(feature = "iter-profile")]
            {
                self.relocations += 1;
            }
            let new_off = self.idx.len();
            self.idx.extend_from_within(off..off + len);
            self.val.extend_from_within(off..off + len);
            self.idx.push(i as u32);
            self.val.push(v);
            // Claim `growth ×` headroom past the live length. At `growth == 1` this is an exact
            // fit and the row relocates again on its next append (the shipped carry); above that,
            // the slack is physically reserved so the `off + cap <= idx.len()` invariant holds.
            let new_cap = (len + 1) * self.growth as usize;
            if new_cap > len + 1 {
                self.idx.resize(new_off + new_cap, 0);
                self.val.resize(new_off + new_cap, 0.0);
            }
            self.off[k] = new_off as u32;
            self.cap[k] = new_cap as u32;
        }
        self.len[k] = (len + 1) as u32;
    }

    /// Replace row `k`'s contents from `(index, value)` pairs. Reuses the slot when the new row
    /// fits its capacity; otherwise the row moves to the arena tail.
    fn replace_row(&mut self, k: usize, entries: &[(usize, f64)]) {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        let n = entries.len();
        if n > self.cap[k] as usize {
            // Same growth policy as `append_entry`: `growth == 1` is the exact-fit carry.
            let new_cap = n * self.growth as usize;
            self.off[k] = self.idx.len() as u32;
            self.cap[k] = new_cap as u32;
            self.idx.resize(self.idx.len() + new_cap, 0);
            self.val.resize(self.val.len() + new_cap, 0.0);
        }
        let off = self.off[k] as usize;
        for (e, &(i, v)) in entries.iter().enumerate() {
            // SAFETY: `e < n <= cap[k]` and `off + cap[k] <= idx.len()` (arena invariant).
            unsafe {
                *self.idx.get_unchecked_mut(off + e) = i as u32;
                *self.val.get_unchecked_mut(off + e) = v;
            }
        }
        self.len[k] = n as u32;
    }

    /// Enable the position sidecar over the current arena — one zeroed slot per arena slot. The
    /// bump kernel fills it while it builds the live column mirror and keeps it current through
    /// its tombstoned row update (`rewrite_row_tomb`); nothing else writes it.
    fn enable_pos(&mut self) {
        self.pos.clear();
        self.pos.resize(self.idx.len(), 0);
    }

    /// Row `k`'s column-mirror positions, parallel to [`row`](Self::row)'s index slice.
    #[inline]
    fn row_pos(&self, k: usize) -> &[u32] {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        debug_assert_eq!(
            self.pos.len(),
            self.idx.len(),
            "position sidecar not enabled"
        );
        // SAFETY: `k` asserted above; `off + len <= idx.len() == pos.len()` by the arena
        // invariant and the sidecar's parallel sizing.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            self.pos.get_unchecked(off..end)
        }
    }

    /// [`row_pos`](Self::row_pos), mutable — the mirror's swap-delete redirects the moved entry's
    /// row through it.
    #[inline]
    fn row_pos_mut(&mut self, k: usize) -> &mut [u32] {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        debug_assert_eq!(
            self.pos.len(),
            self.idx.len(),
            "position sidecar not enabled"
        );
        // SAFETY: as `row_pos`.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            self.pos.get_unchecked_mut(off..end)
        }
    }

    /// The row's index and value slices, zipped by the caller.
    #[inline]
    fn row(&self, k: usize) -> (&[u32], &[f64]) {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        // SAFETY: `k` asserted above; `off + len <= idx.len() == val.len()` by the arena invariant.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            (
                self.idx.get_unchecked(off..end),
                self.val.get_unchecked(off..end),
            )
        }
    }

    /// Total live nonzero count over all rows: `Σ len[k]`. (`val.len()` over-counts — it includes
    /// relocation garbage from in-place grows; the `len` descriptors are authoritative.) Read-only,
    /// for the LU-fill characterization; never on a solve hot path.
    fn total_nnz(&self) -> usize {
        self.len.iter().map(|&l| l as usize).sum()
    }

    /// The row's index slice only (structure walks: reachability, adjacency builds).
    #[inline]
    fn row_idx(&self, k: usize) -> &[u32] {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        // SAFETY: `k` asserted above; `off + len <= idx.len()` by the arena invariant.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            self.idx.get_unchecked(off..end)
        }
    }

    /// Mutable index slice + shared value slice (the post-factorization step remap).
    #[inline]
    fn row_idx_mut(&mut self, k: usize) -> &mut [u32] {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        // SAFETY: `k` asserted above; `off + len <= idx.len()` by the arena invariant.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            self.idx.get_unchecked_mut(off..end)
        }
    }

    /// Mutable index and value slices (in-place compaction / relabel of one row).
    #[inline]
    fn row_mut(&mut self, k: usize) -> (&mut [u32], &mut [f64]) {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        // SAFETY: `k` asserted above; `off + len <= idx.len() == val.len()` by the arena
        // invariant. `idx` and `val` are distinct fields, so the two mutable borrows split.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            (
                self.idx.get_unchecked_mut(off..end),
                self.val.get_unchecked_mut(off..end),
            )
        }
    }

    /// Shrink row `k` to `new_len` entries (the prefix; capacity is retained).
    #[inline]
    fn truncate_row(&mut self, k: usize, new_len: usize) {
        debug_assert!(k < self.len.len(), "row {k} out of bounds");
        debug_assert!(new_len <= self.len[k] as usize);
        // SAFETY: `k` asserted above; shrinking `len` preserves the arena invariant.
        unsafe {
            *self.len.get_unchecked_mut(k) = new_len as u32;
        }
    }

    /// Point descriptor `dest` at row `src`'s payload (the FT cyclic rotation moves descriptors,
    /// never payloads). `src`'s descriptor is left as-is; the caller overwrites or abandons it.
    #[inline]
    fn move_descriptor(&mut self, dest: usize, src: usize) {
        self.off[dest] = self.off[src];
        self.len[dest] = self.len[src];
        self.cap[dest] = self.cap[src];
    }

    /// Remove row `k`'s (single) entry with index `i`, shifting the tail left — entry order and
    /// slot capacity are retained. Returns whether an entry was removed. Linear probe (rows carry
    /// distinct indices, so the first match is the only one) — the append scheme's
    /// delete-pivotal-row/column primitive, bounded by the row's live length.
    fn remove_entry(&mut self, k: usize, i: usize) -> bool {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        let off = self.off[k] as usize;
        let n = self.len[k] as usize;
        let i = i as u32;
        let Some(p) = self.idx[off..off + n].iter().position(|&c| c == i) else {
            return false;
        };
        self.idx.copy_within(off + p + 1..off + n, off + p);
        self.val.copy_within(off + p + 1..off + n, off + p);
        self.len[k] = (n - 1) as u32;
        true
    }

    /// Remove row `k`'s (single) entry with index `i` by **swap-with-last** — `O(probe)`, no
    /// tail shift; the row's entry order is not preserved. For stores whose consumers scatter to
    /// distinct targets (the packed scheme's row store), where intra-row order never reaches the
    /// arithmetic. Returns whether an entry was removed.
    fn remove_entry_swap(&mut self, k: usize, i: usize) -> bool {
        debug_assert!(k < self.off.len(), "row {k} out of bounds");
        let off = self.off[k] as usize;
        let n = self.len[k] as usize;
        let i = i as u32;
        let Some(p) = self.idx[off..off + n].iter().position(|&c| c == i) else {
            return false;
        };
        let last = off + n - 1;
        self.idx[off + p] = self.idx[last];
        self.val[off + p] = self.val[last];
        self.len[k] = (n - 1) as u32;
        true
    }

    /// An **empty** arena pre-sized for `lens.len()` rows, row `k` reserving `lens[k]` slots at a
    /// contiguous offset (so a two-pass CSR build — count nonzeros, then scatter — fills each row
    /// with [`append_entry`](Self::append_entry) at zero relocation). Every row starts `len = 0`;
    /// the payload arena is sized to `Σ lens` and zero-initialized. The flat-CSC INVERT builds
    /// its active submatrix this way, so a row's entries land in the column-ascending order the
    /// scatter visits them (byte-identical to the incumbent's `Vec<Vec>` build).
    /// [`with_row_lens`](Self::with_row_lens) **in place**: the same descriptors, over arenas
    /// that keep their capacity across builds. The payload is sized, never zeroed — every slot
    /// in `[off, off + len)` is written by `append_entry` before it is read, and nothing reads
    /// past `len` — so a re-build costs the descriptor pass and no allocation once the arenas
    /// have grown to the largest build seen.
    fn reset_with_row_lens(&mut self, lens: &[usize]) {
        let total: usize = lens.iter().sum();
        self.idx.resize(total, 0);
        self.val.resize(total, 0.0);
        self.off.clear();
        self.len.clear();
        self.cap.clear();
        self.pos.clear();
        let mut acc = 0u32;
        for &l in lens {
            self.off.push(acc);
            self.len.push(0);
            self.cap.push(l as u32);
            acc += l as u32;
        }
        #[cfg(feature = "iter-profile")]
        {
            self.relocations = 0;
        }
    }

    fn with_row_lens(lens: &[usize]) -> Self {
        let m = lens.len();
        let total: usize = lens.iter().sum();
        let mut off = Vec::with_capacity(m);
        let mut acc = 0u32;
        for &l in lens {
            off.push(acc);
            acc += l as u32;
        }
        Self {
            idx: vec![0; total],
            val: vec![0.0; total],
            off,
            len: vec![0; m],
            cap: lens.iter().map(|&l| l as u32).collect(),
            pos: Vec::new(),
            growth: U_ROW_GROWTH_DEFAULT,
            #[cfg(feature = "iter-profile")]
            relocations: 0,
        }
    }

    /// The live entry count of row `k` (its `len` descriptor).
    #[inline]
    fn row_len(&self, k: usize) -> usize {
        debug_assert!(k < self.len.len(), "row {k} out of bounds");
        // SAFETY: `k` asserted above.
        unsafe { *self.len.get_unchecked(k) as usize }
    }

    /// The value of row `k`'s entry in column `col`, or `None` if the row holds no live entry there.
    /// A linear probe over the row's contiguous payload (the flat-CSC replacement for the incumbent's
    /// `rows[i].iter().find(c == col)` pointer-chased scan); rows carry distinct columns, so the first
    /// match is the only one.
    #[inline]
    fn get(&self, k: usize, col: usize) -> Option<f64> {
        let (ix, vx) = self.row(k);
        let col = col as u32;
        // SAFETY: `position` returns `p < ix.len() == vx.len()` (the `row` slices share one length).
        ix.iter()
            .position(|&c| c == col)
            .map(|p| unsafe { *vx.get_unchecked(p) })
    }
}

/// A flat arena of `m` growable **`u32` lists** — the column side of the flat-CSC store, and
/// the value-free sibling of [`FlatRows`].
///
/// It replaces a `Vec<Vec<usize>>` of per-column row-id lists, and the point is that it is strictly
/// **narrower** than what it replaces on both axes: `u32` payload instead of `usize` (4 B/entry
/// against 8), and a 12-byte `(off, len, cap)` descriptor instead of a 24-byte `Vec` header — with
/// `m` separate heap allocations collapsed into one arena. That direction matters. The settled
/// rule is that in this kernel an auxiliary per-entry
/// structure only pays if the work it saves exceeds the bytes it streams, and both passes lost
/// by *widening* the scanned footprint to buy back an already-pruned probe. This carries no values
/// and buys back nothing; it simply streams half the bytes over the same walk.
///
/// **Order-preserving, hence bit-identical.** Entries keep the exact order the nested-`Vec` layout
/// appended them in, so the Markowitz search visits candidates in the same sequence, picks the same
/// `(score, row, col)` argmin, and the elimination sees the same rows in the same order.
///
/// Growth mirrors [`FlatRows`]: [`push`](Self::push) fills spare capacity in place and otherwise
/// relocates the list's payload to the arena tail (the vacated slot is garbage until the next
/// [`clear`](Self::clear)), so a list can grow without disturbing its neighbours.
///
/// **Arena invariant** (unchecked pass), mirroring [`FlatRows`]: for every list `k`,
/// `len[k] <= cap[k]` and `off[k] + cap[k] <= idx.len()`; every constructor and mutator preserves
/// it, so the accessors index the arena unchecked in release (the pattern).
#[derive(Default)]
struct FlatLists {
    idx: Vec<u32>,
    off: Vec<u32>,
    len: Vec<u32>,
    cap: Vec<u32>,
}

#[allow(unsafe_code)] // unchecked indexing on a hot path: ADR 0004 (Hot-path zero-overhead policy)
impl FlatLists {
    /// [`with_lens`](Self::with_lens) **in place**: the arena keeps its capacity across builds
    /// and is sized, never zeroed — a list's slots are written by `push` before they are read.
    fn reset_with_lens(&mut self, lens: &[usize], slack: usize) {
        self.off.clear();
        self.cap.clear();
        self.len.clear();
        let mut acc = 0u32;
        for &l in lens {
            self.off.push(acc);
            let c = l + slack;
            self.cap.push(c as u32);
            self.len.push(0);
            acc += c as u32;
        }
        self.idx.resize(acc as usize, 0);
    }

    /// `lens.len()` **empty** lists, list `k` reserving `lens[k]` slots at a contiguous offset — so a
    /// count-then-scatter build fills every list with [`push`](Self::push) at **zero relocation**.
    /// Sizing this correctly is the whole point: from zero capacity the *first* push to each of the
    /// `m` lists relocates, which is precisely the arena-management tax that sank's pass-1.
    ///
    /// `slack` extra slots are given to each list, so the first few fill entries a column receives
    /// also land in place rather than relocating.
    fn with_lens(lens: &[usize], slack: usize) -> Self {
        let n = lens.len();
        let mut off = Vec::with_capacity(n);
        let mut cap = Vec::with_capacity(n);
        let mut acc = 0u32;
        for &l in lens {
            off.push(acc);
            let c = l + slack;
            cap.push(c as u32);
            acc += c as u32;
        }
        Self {
            idx: vec![0; acc as usize],
            off,
            len: vec![0; n],
            cap,
        }
    }

    /// Append `v` to list `k`, preserving order. Uses spare slot capacity when there is any;
    /// otherwise relocates the payload to the arena tail with one entry of headroom, so a list that
    /// grows repeatedly does not relocate on every push.
    fn push(&mut self, k: usize, v: u32) {
        debug_assert!(k < self.off.len(), "list {k} out of bounds");
        // SAFETY: `k` asserted above; descriptor reads are in range by the arena invariant.
        let (off, len, cap) = unsafe {
            (
                *self.off.get_unchecked(k) as usize,
                *self.len.get_unchecked(k) as usize,
                *self.cap.get_unchecked(k) as usize,
            )
        };
        if len < cap {
            // SAFETY: `off + cap <= idx.len()` (arena invariant) and `len < cap`.
            unsafe {
                *self.idx.get_unchecked_mut(off + len) = v;
            }
        } else {
            let new_off = self.idx.len();
            self.idx.extend_from_within(off..off + len);
            self.idx.push(v);
            // One slot of headroom beyond what we just wrote, amortizing repeated growth.
            self.idx.push(0);
            self.off[k] = new_off as u32;
            self.cap[k] = (len + 2) as u32;
        }
        self.len[k] = (len + 1) as u32;
    }

    /// List `k`'s live entries.
    #[inline]
    fn list(&self, k: usize) -> &[u32] {
        debug_assert!(k < self.off.len(), "list {k} out of bounds");
        // SAFETY: `k` asserted above; `off + len <= idx.len()` by the arena invariant.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            self.idx.get_unchecked(off..end)
        }
    }
}

/// Which **FT-update scheme** a [`SparseLu`] runs (dual-store phase 3) — the pluggable
/// racing seam for the per-pivot basis update, selected at construction and fixed for the solve.
///
/// - [`Carry`](FtScheme::Carry) (a raw `SparseLu`'s construction default;
///   `lp.simplex.factorization.update.scheme = "carry"` at the solver level): the bump
///   retriangularization ([`ft_update`](SparseLu::ft_update)) — cyclic `[s, t]` column permutation,
///   single-row elimination, row-eta file, `u_perm` frame reconciliation. Its updates inject
///   chain-monotone U fill.
/// - [`Append`](FtScheme::Append): the append-form FT update — delete the pivotal row/column from
///   the U stores, append the spike column at the **end of the pivot sequence** (append-only
///   positions + tombstones, no rotation), new pivot `pivot·α`, and the pivotal row's partial BTRAN
///   `ρ̂ = U⁻ᵀe_p` externalized as a product-form eta (`−ρ̂·pivot`). **Zero U fill per update**;
///   the trade is a growing eta stream, bounded by the same eta budget / synthetic clock. Not
///   bit-identical to the default scheme even at a fresh factor (its U legs run sequence-order
///   column/row scatters — a different FP association), but it reaches the same optimum.
/// - [`Packed`](FtScheme::Packed): the same update algebra and sequence bookkeeping as `Append`,
///   on a **packed** column store (`pk_cols`) that is built once per refactorize and only ever
///   swap-deleted from or appended to — no sorted-insert maintenance — with the spike taken from
///   the entering FTRAN's stash and the pivotal-row eta taken from the pivotal-row BTRAN's own
///   `Uᵀ` leg, so the update does no triangular solve of its own. Same-optimum-gated like
///   `Append`; see the `packed` module. **The shipped default** at the `Options` level since
///   ADR 0074 (the packed FT-update scheme is the shipped default);
///   a raw `SparseLu` still constructs as `Carry` and is switched by `set_ft_scheme_packed`.
// - [`Carry`](FtScheme::Carry) (a raw `SparseLu`'s construction default; `lp.simplex.factorization.update.scheme = "carry"`
//   at the solver level): the bump retriangularization
//   ([`ft_update`](SparseLu::ft_update)) — cyclic `[s, t]` column permutation, single-row
//   elimination, row-eta file, `u_perm` frame reconciliation. Its updates inject the
//   chain-monotone U fill the probes measured as the whole U-leg premium.
// - [`Append`](FtScheme::Append): the append-form FT update, as in HiGHS —
//   delete the pivotal row/column from the U stores, append the spike column at the **end of the
//   pivot sequence** (append-only positions + tombstones, no rotation), new pivot `pivot·α`,
//   and the pivotal row's partial BTRAN `ρ̂ = U⁻ᵀe_p` externalized as a product-form eta
//   (`−ρ̂·pivot`). **Zero U fill per update**; the trade is a growing eta stream, bounded by the
//   same eta budget / synthetic clock. NOT bit-identical to the carry even at a fresh factor
//   (its U legs run sequence-order column/row scatters — a different FP association), so it is
//   same-optimum-gated, never fingerprint-gated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FtScheme {
    /// The shipped bump-retriangularization Forrest–Tomlin update (the default).
    // The shipped bump-retriangularization Forrest–Tomlin update (the carry).
    Carry,
    /// The append scheme (the same Forrest-Tomlin update HiGHS runs): sequence-end delete/append + product-form
    /// pivotal-row etas.
    Append,
    /// The packed scheme: the append algebra on a packed, swap-delete column store with the two
    /// solve by-products (spike, pivotal-row partial BTRAN) reused instead of recomputed.
    Packed,
}

/// Tombstone marker in [`SparseLu::ap_seq_rows`]: a deleted (superseded) pivot-sequence position.
/// The solves skip it; positions are append-only, so no live index ever equals it (`m + updates ≪
/// u32::MAX`).
const AP_TOMBSTONE: u32 = u32::MAX;

/// Every setting of a [`SparseLu`] that a caller may choose at construction: what
/// [`SparseLu::new`] runs is [`SparseLu::shipped`], and [`SparseLu::with_config`] builds one from
/// any value of it. The command line builds its factorization this way, so each factorization
/// setting it exposes is a field here, and [`SparseLu::config`] reads the same fields back.
///
/// `with_config` and `config` each name every field without `..`, and a test pins the shipped
/// value of each and checks that a non-default value round-trips. A new construction-time setting
/// therefore cannot reach the command line without its shipped value being pinned. The settings
/// the simplex driver applies from its own options (the update scheme, the column-scatter
/// back-solve, the sampled density observation) are fields of
/// [`Options`](crate::lp::simplex::Options), pinned there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FactorConfig {
    /// The Markowitz pivot search's candidate cap; `None` is the exact search.
    pub(crate) search_limit: Option<usize>,
    /// The count of basis updates that forces a rebuild.
    pub(crate) eta_budget: usize,
    /// The result density below which a forward solve is routed hyper-sparse.
    pub(crate) hyper_ftran: f64,
    /// The result density below which a backward solve is routed hyper-sparse.
    pub(crate) hyper_btran: f64,
    /// The adjacency guard's ratio, numerator and denominator.
    pub(crate) adj_guard: (usize, usize),
    /// The growth factor of a relocated row of U.
    pub(crate) u_row_growth: u32,
    /// Whether the update reuses the entering solve's intermediate result.
    pub(crate) spike_reuse: bool,
    /// Whether that reuse keeps the intermediate result's support.
    pub(crate) spike_reuse_sparse: bool,
    /// Whether the update clears its spike over the support only.
    pub(crate) spike_sparse_clear: bool,
    /// Whether the update's spike gathers walk the support only.
    pub(crate) spike_scan_sparse: bool,
    /// Whether a cold rebuild keeps the column adjacency warm.
    pub(crate) adj_warm_on_cold: bool,
    /// Whether the above-window update path walks only the touched rows.
    pub(crate) abover_touched_only: bool,
    /// Whether the column-driven update anchors its delete bookkeeping.
    pub(crate) column_driven_anchor: bool,
    /// Whether the update shifts eliminated entries inside the elimination.
    pub(crate) shift_in_elimination: bool,
    /// The factorization kernel's name.
    pub(crate) invert_backend: &'static str,
    /// The refactorization clock's fill factor; `None` is the disarmed clock.
    pub(crate) refactor_clock: Option<f64>,
    /// Whether each backward solve is routed by a per-call cost estimate.
    pub(crate) btran_cost_model: bool,
    /// Whether the triangular solves multiply by stored reciprocal pivots.
    pub(crate) recip_pivots: bool,
    /// The hyper-sparse cancel's fraction; `None` is the compiled default.
    pub(crate) hyper_cancel: Option<f64>,
    /// The hyper-sparse triangle's fraction; `None` is the compiled default.
    pub(crate) hyper_triangle: Option<f64>,
    /// Whether a sparse solve orders its reached set by a mark walk.
    pub(crate) mark_walk: bool,
    /// Whether a sparse solve's reachability search runs in place.
    pub(crate) reach_in_place: bool,
    /// Whether a sparse solve's legs run in the order their nodes are reached.
    pub(crate) key_order: bool,
    /// Whether the factorization is built in a single pass.
    pub(crate) invert_single_pass: bool,
    /// Whether the factorization keeps its working storage between rebuilds.
    pub(crate) invert_persist: bool,
    /// Whether a dense forward solve touches only the entries that carry a value.
    pub(crate) dense_lean: bool,
    /// Whether the elimination's column statistics are repaired column-wise.
    pub(crate) invert_col_repair: bool,
    /// Whether the weight recompute runs the blocked kernel.
    pub(crate) dse_recompute_batched: bool,
    /// The right-hand sides per pass of the blocked weight recompute.
    pub(crate) dse_batch_tile: usize,
}

/// Sparse LU factorization of the basis with a product-form update file.
///
/// `B = Pᵀ L U Qᵀ`, captured by the elimination-order arrays below; the `Eta` file carries the
/// per-pivot updates since the last refactorize.
pub struct SparseLu {
    m: usize,

    // --- the LU. `L` is indexed by **base step** (`0..m`, the fixed L elimination order); the U
    //     row store is indexed by **U-position** (its own elimination order, rotated by FT updates)
    //     but its column *entries* / `piv_col` / `col_step` are **base ids** — π-invariant,
    //     so an FT update never relabels them. `u_perm[i]` maps a U-position to its base row. ---
    /// Original basis row chosen as pivot at base step `b`.
    piv_row: Vec<usize>,
    /// **Base-indexed**: original basis column owned by base row `b` (`piv_col[b]`). The
    /// entering variable reuses the leaving variable's slot, so this is π-invariant under an FT update.
    piv_col: Vec<usize>,
    /// `row_step[orig_row] = b` — the base step at which `orig_row` was the pivot row.
    row_step: Vec<usize>,
    /// **Base-indexed**: `col_step[orig_col] = b`, the base row owning `orig_col`. π-invariant.
    col_step: Vec<usize>,
    /// L multipliers below the pivot at base step `b`: `(base step of the eliminated row,
    /// multiplier)`. Unit diagonal is implicit. Flat CSR — static between refactorizes
    /// (FT updates never touch `L`).
    l_cols: FlatRows,
    /// U pivot row at **U-position** `i`: off-diagonal `(base column id, value)` pairs (the
    /// diagonal lives in [`diag`](Self::diag) only; entries are base ids). Flat CSR; FT
    /// updates rewrite the bump rows' content and rotate descriptors, but the base column entries are
    /// π-invariant (no relabel). The solves visit U-positions via [`u_perm`](Self::u_perm).
    u_rows: FlatRows,
    /// Diagonal pivot value at U-position `i` (the U-position's own pivot). Position-indexed —
    /// maintained by the FT update's bump/rotation, read as `diag[i]` at U-position `i`.
    diag: Vec<f64>,

    // --- transpose adjacency for the hyper-sparse back-solves (column views) ---
    // The forward solves walk the row views (`l_cols`/`u_rows`) directly: their fill propagates
    // along the stored edge `k → step`, so a reachability DFS over the row view is correct. The
    // **back** solves' fill propagates the other way (`step → k`), so they need the *transpose*
    // (column) view — "which steps reference column-step `s`". We build these once after each
    // refactorize (and never touch the Markowitz loop, which the perf pass owns). Only the structure
    // is stored; the numeric values stay in the row views.
    /// `u_col_adj.row(bc)` = the U-positions `i` with base column `bc ∈ u_rows[i]` — U's column
    /// view, **base-column indexed with U-position rows**. It is the FTRAN U-back-solve
    /// reachability graph and the dense colscatter's column source. Under an FT chain it is kept
    /// current across an FT chain by the **incremental commit-patch** (`adj_rebuilds → 0`):
    /// each `ft_update` maintains it in place through the rewrite (base frame — base columns
    /// are π-invariant, so the patch is class-4 `remove` + class-3 U-position `decrement` +
    /// `clear_col(bump_base)` + class-2/5 `insert_sorted`, no column rotation). A consumption-hot
    /// gate + a cost guard fall back to a lazy invalidate + on-demand rebuild when patching would not
    /// pay. **Flat CSR, reused buffers**: rebuilds into retained buffers with zero
    /// steady-state allocation and a deterministic per-column edge order (U-position ascending); a
    /// debug differential check asserts the patch equals a fresh rebuild after every commit.
    u_col_adj: std::cell::RefCell<FlatAdj>,
    /// Whether `u_col_adj` matches the current (possibly FT-rewritten) `U`.
    u_col_adj_valid: std::cell::Cell<bool>,
    /// Scratch cursors for [`FlatAdj`]'s two-pass rebuild (one per column-step) — retained here so
    /// the rebuild allocates nothing at steady state.
    u_col_adj_cur: std::cell::RefCell<Vec<u32>>,
    /// Consumption signal for the incremental commit patch: `true` iff a sparse FTRAN read
    /// `u_col_adj` since the last FT commit. The patch pays per **update**, the lazy rebuild per
    /// **consumption** — patching a structure nothing will read before the next update is pure
    /// loss, so the commit patches only a hot structure and invalidates otherwise.
    // Consumption signal for the incremental commit patch: `true` iff a sparse FTRAN
    // read `u_col_adj` since the last FT commit. The patch pays per **update**, the lazy rebuild
    // per **consumption** — patching a structure nothing will read before the next update is
    // pure loss (measured +10–17% wall on the rare-consumption cells when patched
    // unconditionally), so the commit patches only a hot structure and invalidates otherwise.
    u_col_adj_hot: std::cell::Cell<bool>,
    /// Opt-in: run the dense FTRAN U-back-solve as a column-scatter instead of the
    /// shipped row dot-product over `u_rows` — the same shape HiGHS's own FTRAN U-solve uses, which pipelines
    /// (independent stores) instead of fighting the dot-product's serial reduction chain — a
    /// 2.2–3.9× spike over the dot-product. Since (dual-store phase 2) the column source is
    /// the **maintained** [`FlatAdj`] value lane (`u_col_adj`) — exact across FT updates
    /// via the five-class commit patch, no per-(update, solve) rebuild. Default `false` (the
    /// shipped path is byte-for-byte unchanged). NOT bit-identical when on (the column-major
    /// accumulation reassociates the sum → ≤1ulp/step, can flip a ratio-test tie — math-gated,
    /// oracle-gated). Set from `Options::u_back_column_scatter` at construction.
    u_back_column_scatter: bool,
    /// `l_col_adj[s]` = the steps `k` with `s ∈ l_cols[k]` — L's column view (Lᵀ super-diagonal), the
    /// BTRAN Lᵀ-back-solve reachability graph (`s → k`).
    l_col_adj: Vec<Vec<usize>>,

    /// Whether the LU arrays hold a complete factorization. `false` before the first refactorize
    /// or after one failed (a singular basis), so the solves never index a partial factorization.
    factorized: bool,

    // --- Forrest–Tomlin update file (since last refactorize) ---
    /// Forrest–Tomlin row etas (the "R matrix"), in application order. `B = Pᵀ L R U` with `R` the
    /// product of these. Applied inside the step-space LU solves (FTRAN before `U`, BTRAN after `Uᵀ`).
    ft_etas: FtEtaFile,
    /// **U-position → base-row order array**. An FT update permutes only the U/column side;
    /// `L` (`l_cols`, `piv_row`) and the base-indexed U stores (`u_rows` entries, `piv_col`,
    /// `col_step`, the FT etas) stay in the **base (L) frame**, which is π-invariant — so the U-side
    /// permutation lives *only* here. `u_perm[i]` is the base row solved at U elimination position
    /// `i`; the whole solve stays in the base frame (`out[u_perm[i]]`) with **no gather** — the U
    /// legs merely visit positions `i` in order and index `out`/`diag` accordingly. Identity after a
    /// refactorize (no FT updates yet).
    u_perm: Vec<usize>,
    /// Inverse of [`u_perm`](Self::u_perm): `u_perm_inv[base] = i` with `u_perm[i] = base`. The
    /// solves use it to map a base-frame support / seed to its U-position (the sparse reach order, the
    /// dense bump-row's U-position sort) and the FT update to find the leaving column's U-position.
    /// Maintained alongside `u_perm`.
    u_perm_inv: Vec<usize>,
    /// Dense accumulator for the FT update's single bump pivot row, length `m`. Only the bump row is
    /// densified (the rest of the `[s, t]` range is a sparse relabel), so the update is `O(bump nnz)`
    /// not `O(span²)` — the difference between FT being a win or a regression on large-bump instances
    /// like greenbea. Reused across updates; always returned to all-zero.
    ft_acc: Vec<f64>,
    /// The FT update's remaining per-pivot buffers, pooled on the `ft_acc` pattern
    /// (taken at entry, handed back at every exit — the hot cadence allocates nothing):
    /// the dense spike (cleared to zeros on take — the same memset the fresh alloc paid; the
    /// saving is malloc/free plus the swapped-out buffer's drop), the bump-row support /
    /// shifted-diagonal / eta-multiplier / bump-row builders (`clear()`ed on take), and the
    /// `[s, t]` `u_perm` window snapshot. (dropped the U-frame gather and the `piv_col`
    /// snapshot: the spike stays base-framed and `piv_col` is π-invariant, so neither exists.)
    ft_spike: Vec<f64>,
    ft_acc_support: Vec<usize>,
    ft_shifted_meta: Vec<(usize, f64)>,
    ft_mults: Vec<(usize, f64)>,
    ft_bump_row: Vec<(usize, f64)>,
    ft_old_u_perm: Vec<usize>,
    // --- the append FT-update scheme (active only under `FtScheme::Append`) ---
    /// Which FT-update scheme this instance runs. [`FtScheme::Carry`] (the default) leaves every
    /// `ap_*` field empty and all carry paths byte-identical; [`FtScheme::Append`] routes the
    /// per-pivot update to [`ap_update`](Self::ap_update) and the four solves to the sequence-order
    /// arms in the `append` module.
    ft_scheme: FtScheme,
    /// **Commit B** — when `true`, the default FT update ([`ft_update`](Self::ft_update)) drops the
    /// leaving column from the above-bump rows by enumerating the maintained column store
    /// (`u_col_adj[bump_base]`) instead of scanning every above-window row. Default `false` (the
    /// row-driven scan ships); byte-identical when on. Set via [`set_ft_update_column_u`].
    ///
    /// [`set_ft_update_column_u`]: crate::lp::basis::Basis::set_ft_update_column_u
    // **Commit B** — when `true`, the carry FT update ([`ft_update`](Self::ft_update)) drops
    // the leaving column from the above-bump rows by enumerating the maintained column store
    // (`u_col_adj[bump_base]`) instead of scanning every above-window row. Default `false` (the
    // row-driven scan ships); byte-identical when on. Set via [`set_ft_update_column_u`].
    column_driven_update: bool,
    /// **The ANCHORED column store** (increment 1) — when `true`, `u_col_adj`'s per-column
    /// lists carry **base row ids** (*anchors*) instead of U-positions, are **unordered**, and delete
    /// by swap-with-last. A base row id is π-invariant, so the FT commit's class-3 relabel sweep —
    /// a `decrement` with a binary search per entry over the whole bump window's nnz — has nothing
    /// to rewrite and disappears. That is the chain the increment turns on: the sweep is what made
    /// patching expensive, the expense is why the width guard declined and invalidated the store,
    /// and a cold store is why the above-window pass falls back to the row-driven scan on 69% of
    /// degen3's updates. With the sweep gone the patch is width-independent and always runs, so the
    /// store never goes cold and the column-driven pass fires every update.
    ///
    /// **Bit-identical when on.** The store's *contents* are unchanged (same edge set, same
    /// values); only the label frame and the intra-list order move, and neither reaches the
    /// arithmetic: the colscatter U back-solve scatters to distinct rows (order-independent), and
    /// the sparse U reachability sorts `topo` before the numeric pass, so only the reachable *set*
    /// matters. Default `false`; the sorted U-position store stays the default.
    // **Bit-identical when on.** The store's *contents* are unchanged (same edge set, same values);
    // only the label frame and the intra-list order move, and neither reaches the arithmetic: the
    // colscatter U back-solve scatters to distinct rows (order-independent), and the sparse U
    // reachability sorts `topo` before the numeric pass, so only the reachable *set* matters.
    // Default `false`; the incumbent sorted U-position store stays the shipped carry.
    // The same U-position lookup indirection HiGHS keeps.
    column_driven_anchor: bool,
    /// Cumulative count of FT updates that committed under the anchored discipline — a **public
    /// firing counter**, present in a default release build (`> 0` only when
    /// [`column_driven_anchor`](Self::column_driven_anchor) is on and the update reached the commit).
    // Cumulative count of FT updates that committed under the anchored discipline — the lever's
    // **public non-vacuity observable**, present in a default release build (`> 0` only when
    // [`column_driven_anchor`](Self::column_driven_anchor) is on and the update reached the commit).
    anchor_updates: std::cell::Cell<u64>,
    /// **consumption-aware adjacency guard** — when `true` AND [`column_driven_update`] is on, the FT
    /// commit's patch-vs-invalidate decision uses the relaxed live-nnz guard (`window_nnz ×
    /// [ADJ_GUARD_CONSUMPTION_NUM/DEN] ≤ live nnz(U)`) instead of the shipped `window_nnz × 3 ≤
    /// arena idx.len()`. Rationale: under the column-driven delete the store is consumed *every*
    /// update, so a wide-bump decline forces a per-update fallback (not just an occasional rebuild)
    /// — patch far more aggressively, and trade on **live** nnz so the guard is self-capping (the
    /// arena inflates with insert headroom under patching → a multiple on it runs away). Default
    /// `false`; **no effect** unless [`column_driven_update`] is also on, so the default path stays
    /// byte-for-byte the shipped guard. Set via [`set_adj_guard_consumption`].
    ///
    /// [`column_driven_update`]: Self::column_driven_update
    /// [`set_adj_guard_consumption`]: crate::lp::basis::Basis::set_adj_guard_consumption
    // **consumption-aware adjacency guard** — when `true` AND [`column_driven_update`] is on,
    // the FT commit's patch-vs-invalidate decision uses the relaxed live-nnz guard
    // (`window_nnz × [ADJ_GUARD_CONSUMPTION_NUM/DEN] ≤ live nnz(U)`) instead of the shipped
    // `window_nnz × 3 ≤ arena idx.len()`. Rationale (probe): under the column-driven delete
    // the store is consumed *every* update, so a wide-bump decline forces a per-update fallback (not
    // just an occasional rebuild) — patch far more aggressively, and trade on **live** nnz so the
    // guard is self-capping (the arena inflates with insert headroom under patching → a multiple on
    // it runs away). Default `false`; **no effect** unless [`column_driven_update`] is also on, so the
    // carry path stays byte-for-byte the shipped guard. Set via [`set_adj_guard_consumption`].
    column_driven_consumption_guard: bool,
    /// Scratch for the Commit B column-driven drop: the leaving column's row list, captured
    /// from `u_col_adj[bump_base]` before the commit empties it. Pooled.
    ft_col_drop: Vec<u32>,
    /// **Commit B non-vacuity counter** — FT updates whose above-window delete bookkeeping took
    /// the column-driven path (`> 0` only when the opt-in is on AND the store was valid; the firing
    /// canary the gate's non-vacuity arm asserts on).
    col_u_updates: std::cell::Cell<u64>,
    /// **consumption-aware guard non-vacuity counter** — FT commits where the relaxed live-nnz
    /// guard patched a bump the shipped `× 3`-on-arena guard would have declined (`> 0` only when
    /// [`column_driven_consumption_guard`](Self::column_driven_consumption_guard) + [`column_driven_update`](Self::column_driven_update)
    /// are on AND a genuinely wide bump was rescued; the firing canary the gate asserts on).
    adj_guard_relaxed_patches: std::cell::Cell<u64>,
    /// **wide-bump patch-economics probe** (feature `wide-bump-probe`). The adjacency
    /// guard multiple, read once from `EINHEIT_UCOLADJ_GUARD_MULT` at construction (default `3.0` —
    /// the shipped `window_nnz × 3 ≤ nnz(U)`). A probe run sweeps it to force-patch (`0`) or
    /// force-decline (large), so the patch cost is timed across the full bump-width range the
    /// shipped guard never patches; the store stays byte-identical to a rebuild at every multiple.
    #[cfg(feature = "wide-bump-probe")]
    probe_guard_mult: f64,
    /// Per-band bump-width histogram + rebuild/read/staleness aggregates, dumped at `Drop`.
    #[cfg(feature = "wide-bump-probe")]
    wbp: std::cell::RefCell<WideBumpProbe>,
    /// The **pivot sequence**: `ap_seq_rows[pos]` = the U pivot-row id (base elimination step,
    /// `0..m`) pivotal at sequence position `pos`, or [`AP_TOMBSTONE`] for a deleted position.
    /// Positions `0..m` are the base factorization (identity at refactorize); each update
    /// tombstones one position and appends one. Row ids never change — only positions move — so
    /// `piv_row`/`piv_col`/`row_step`/`col_step` all stay **frozen** under this scheme (no cyclic
    /// relabel, no `u_perm` composition; `u_perm` stays identity).
    ap_seq_rows: Vec<u32>,
    /// Pivot value per sequence position (parallel to [`ap_seq_rows`](Self::ap_seq_rows); equals
    /// `diag` over the base positions at refactorize, `pivot·α` for appended spike columns).
    /// Tombstoned positions keep their stale value — never read (the solves skip the tombstone).
    ap_seq_pivots: Vec<f64>,
    /// `ap_row_pos[row] = pos` — the live sequence position whose pivot row is `row` (the HiGHS
    /// `u_pivot_lookup`). Every row id `0..m` is always live (the m live positions' pivot rows are
    /// a bijection onto `0..m`), so this is total.
    ap_row_pos: Vec<u32>,
    /// Column stores of the **appended** spike columns, row `pos − m` holding column at sequence
    /// position `pos ≥ m` as `(row id, value)` off-pivot entries. Base positions (`< m`) read the
    /// maintained dual store `u_col_adj` instead (the value lane IS column `s` of U);
    /// the scheme's deletions keep both stores exact, and no update ever rewrites a value
    /// (zero-fill: delete + append only).
    ap_spike_cols: FlatRows,
    /// Count of committed append updates — the scheme's firing counter
    /// ([`append_update_count`](Self::append_update_count): `> 0` only when the scheme actually
    /// took an update; the default scheme never bumps it).
    // Count of committed append updates — the scheme gate's non-vacuity observable
    // ([`append_update_count`](Self::append_update_count): `> 0` only when the scheme actually
    // took an update; the carry never bumps it).
    ap_updates: std::cell::Cell<u64>,
    // --- the packed FT-update scheme (active only under `FtScheme::Packed`; shares the
    //     `ap_seq_rows` / `ap_seq_pivots` / `ap_row_pos` sequence arrays and `u_rows` as its row
    //     store with the append scheme) ---
    /// The packed column-wise U: one column per sequence position (`0..m` packed at refactorize,
    /// appended columns at the tail), off-pivot entries as `(pivot row id, value)`. Entries are
    /// removed by swap-with-last and never re-packed between refactorizations.
    pk_cols: PackedCols,
    /// The pivot row a BTRAN was armed to capture its `Uᵀ`-leg partial for
    /// ([`Basis::arm_pivot_row_stash`]), or [`packed::PK_NONE`]. Consumed by the next BTRAN.
    pk_rho_arm: std::cell::Cell<u32>,
    /// The pivot row whose partial BTRAN `ρ̂ = U⁻ᵀe_r` currently sits in
    /// [`pk_rho_hat`](Self::pk_rho_hat), or [`packed::PK_NONE`]. Retired by every unarmed BTRAN,
    /// every update, and every refactorize; the update consumes it only when it names the
    /// leaving row.
    pk_rho_seed: std::cell::Cell<u32>,
    /// `(row, ρ̂_row)` over the partial BTRAN's nonzero support.
    pk_rho_hat: std::cell::RefCell<Vec<(u32, f64)>>,
    /// Count of committed packed updates — the scheme gate's non-vacuity observable
    /// ([`packed_update_count`](Self::packed_update_count)).
    pk_updates: std::cell::Cell<u64>,
    /// Pooled `(row, value)` pairs of the appended column, built per update.
    pk_col_buf: Vec<(u32, f64)>,
    /// Non-vacuity of the two by-product reuses: how often the update took the stashed spike /
    /// the stashed `ρ̂` versus recomputing. Measurement only.
    #[cfg(feature = "iter-profile")]
    pk_spike_hits: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pk_spike_misses: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pk_rho_hits: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    pk_rho_misses: std::cell::Cell<u64>,

    /// Eta-file budget: refactorize once the file reaches this many updates. Bounding the eta chain
    /// keeps FTRAN/BTRAN accurate — drift in the chain misleads the ratio test and can drive the
    /// basis numerically singular.
    eta_budget: std::cell::Cell<usize>,
    /// A rebuild the driver asked for on measured drift ([`Basis::request_refactorize`]);
    /// cleared by the refactorize it causes.
    drift_rebuild: std::cell::Cell<bool>,
    /// The eta-walk work clock's `RHO` (`None` disarmed): rebuild when [`walk_work`](Self::walk_work)
    /// exceeds `RHO × (base_fill + m)`. Algorithm-essential decision state, like the count budget.
    work_clock_rho: std::cell::Cell<Option<f64>>,
    /// Nodes the hyper-sparse solves' reaches have visited since the last rebuild (a dense leg
    /// counts `m`) — the work every solve pays on top of the base factor, in deterministic
    /// counts. One length read per leg; reset by the rebuild.
    walk_work: std::cell::Cell<u64>,
    /// The amortized refactorize clock (`Options::rebuild_amortized_clock`, on by default): armed, a
    /// chain at the count budget runs on while [`update_ticks`](Self::update_ticks) is below
    /// [`build_ticks`](Self::build_ticks), up to `ETA_CHAIN_GUARD`. Algorithm-essential decision
    /// state.
    rebuild_amortized_clock: std::cell::Cell<bool>,
    /// Ticks the forward solves spent in the update part of the factor since the last rebuild.
    update_ticks: std::cell::Cell<u64>,
    /// The last rebuild's own work in the same ticks.
    build_ticks: std::cell::Cell<u64>,
    /// Rebuilds that ended a chain the amortized clock had run past the count budget.
    amortized_trips: std::cell::Cell<u64>,
    /// Rebuilds the work clock ordered (diagnostics; `stats.work_clock_refactorizes`).
    work_clock_trips: std::cell::Cell<u64>,
    /// **The work this factorization has done since it was built**, in deterministic units
    /// ([`Basis::work`](crate::lp::basis::Basis::work)): every solve leg's visited nodes (a dense
    /// solve counts `m`), every update's eta and spike entries, every rebuild's factor nonzeros
    /// plus `m`. Never reset — a reader takes differences. Algorithm-essential state, not
    /// instrumentation: the small-basis route's race prices its rounds by it.
    work_done: std::cell::Cell<u64>,
    /// **Hyper-sparse routing thresholds** — the result-density above which a solve takes the dense
    /// `0..m` sweep instead of the reachability path. Compiled defaults are `K_HYPER_FTRAN` /
    /// `K_HYPER_BTRAN`, mirrored from HiGHS's own FTRAN/BTRAN switch points.
    ///
    /// They are a **sweep seam** because the mirror is not obviously sound: HiGHS maintains the
    /// result count *through* the solve (a reusable sparse workspace, no separate scatter/sort passes), while
    /// measured our reachability machinery at an effective **10-15x the per-touched-nonzero cost**
    /// of a streaming sweep. A break-even copied from a cheaper implementation sits too high for an
    /// expensive one, so the honest default is the one that measures best here — which nobody had
    /// checked. Set via [`hyper_ftran`](Self::hyper_ftran) / [`hyper_btran`](Self::hyper_btran).
    hyper_ftran: f64,
    /// **Reuse the entering FTRAN's pre-U intermediate in the FT update.** The update needs `R^-1
    /// L^-1 P a_q`, which the entering FTRAN has already computed on its way to `B^-1 a_q`; without
    /// reuse the update redoes the L solve and the eta pass from the raw column. **Default `true`
    /// since
    /// ADR 0030 (the FT update reuses the entering FTRAN's intermediate instead of recomputing it)**;
    /// results are bit-identical. `lp.simplex.factorization.spike.reuse = false` restores the
    /// recompute.
    // **Reuse the entering FTRAN's pre-U intermediate in the FT update.** The update needs
    // `R^-1 L^-1 P a_q`, which the entering FTRAN has already computed on its way to `B^-1 a_q`;
    // the carry throws it away and redoes the L solve and the eta pass from the raw column. HiGHS
    // never does: the FT update receives `aq` already solved. **Default `true` since ADR 0030 (the FT update reuses the entering FTRAN's intermediate instead of recomputing it)** —
    // promoted on a verified Sprint 0.9777 / Cruise 0.9850, every leg winning, results
    // bit-identical. `lp.simplex.factorization.spike.reuse = false` restores the recompute.
    ft_spike_reuse: bool,
    /// The stashed intermediate, and whether it is live. `armed` is set by
    /// [`Basis::arm_spike_stash`] before the entering solve; the dense FTRAN consumes the arm,
    /// stashes, and marks valid. **Every other solve clears both**, so a stash can only ever be
    /// consumed by the update that immediately follows the solve it came from.
    spike_stash: std::cell::RefCell<Vec<f64>>,
    /// The sparse route's stash: `(step, value)` pairs over the solve's support. The dense
    /// route hands over a whole buffer the update can swap in; the sparse route's `out` is only
    /// defined on its support (the caller zeroes just what it reads), so it hands over the support
    /// itself and the update scatters it.
    spike_stash_sparse: std::cell::RefCell<Vec<(u32, f64)>>,
    /// Which of the two stashes is live.
    spike_stash_is_sparse: std::cell::Cell<bool>,
    /// **Also stash from the SPARSE-routed entering FTRAN.** Default `false`: a sparse-routed
    /// solve's recompute is already cheap — its `L` walk covers only the reachable set — while
    /// `ft_update` still pays the `O(m)` clear to stage the scatter, so the stash does not pay for
    /// itself on its own.
    // **Also stash from the SPARSE-routed entering FTRAN.** Default `false`: measured at
    // Sprint **1.0073** against the ADR 0030 (the FT update reuses the entering FTRAN's intermediate instead of recomputing it) carry and refused. It takes the hit rate to 100% on
    // every cell (80bau3b 0% -> 100%), but a sparse-routed solve's recompute was already cheap —
    // its `L` walk covers only the reachable set — while `ft_update` still pays the `O(m)` clear
    // to stage the scatter. Kept as a seam; the node leg wants it (0.9424 Sprint / 0.9604 Cruise).
    ft_spike_reuse_sparse: bool,
    /// **The positions currently nonzero in [`ft_spike`](Self::ft_spike).** The update stages its
    /// scatter by zeroing the pooled spike buffer, which by default is an `O(m)` `clear` +
    /// `resize`. When the previous support is known, zeroing exactly those positions is `O(nnz)`.
    /// The sparse stash removes the `L` walk but still pays the clear, so clearing only the
    /// previous support is what makes the whole update path `O(nnz)`; the two options are therefore
    /// switched as a **pair**, never separately.
    ///
    /// Invalid means "unknown" — the dense-swap and recompute paths leave the buffer's support
    /// untracked and the clear falls back to `O(m)`. Never read empty as "already zero".
    // **The positions currently nonzero in [`ft_spike`](Self::ft_spike).** The update
    // stages its scatter by zeroing the pooled spike buffer, which the carry does with an `O(m)`
    // `clear` + `resize`. When the previous support is known, zeroing exactly those positions is
    // `O(nnz)` — and that is the half named as the reason the sparse stash alone lost: it removes
    // the `L` walk but still pays the clear, so *"the real fix is to clear only the previous
    // support and make the whole update path `O(nnz)`"*. The two are therefore raced as a
    // **pair**, never separately.
    ft_spike_prev_support: std::cell::RefCell<Vec<u32>>,
    /// Whether [`ft_spike_prev_support`](Self::ft_spike_prev_support) describes the pooled spike.
    ft_spike_prev_valid: std::cell::Cell<bool>,
    /// seam: use the support-only clear. Paired with
    /// [`ft_spike_reuse_sparse`](Self::ft_spike_reuse_sparse); neither wins alone.
    ft_spike_sparse_clear: bool,
    /// **seam — the update's two remaining `O(m)` spike scans ride the support.** Both the
    /// bump-extent scan (`s..m`, finding `t`) and the column-driven injection (`0..s`) gather
    /// `spike[u_perm[pos]]` at every position to test one nonzero; measured on the ADR 0033 (the FT update's spike path rides the support, and the sparse stash is un-refused) carry
    /// the spike is **0.3–2.0% dense**, so 98%+ of both scans reads structural zero. Iterating
    /// [`ft_spike_prev_support`](Self::ft_spike_prev_support) and mapping each base id through
    /// `u_perm_inv` visits exactly the nonzeros. Same coverage as the ADR 0033 (the FT update's spike path rides the support, and the sparse stash is un-refused) pair — the support
    /// is only known on the sparse-stash arm — so 97% of 80bau3b's updates and ~15–20% elsewhere.
    ft_spike_scan_sparse: bool,
    /// **seam — rebuild `u_col_adj` at update entry when it is stale**, so the cheap column-driven
    /// above-window path is actually taken. One declined wide bump can leave the store cold for
    /// tens of updates, and every cold update pays the row-driven rewrite of all `s` above-window
    /// rows to edit ~2% of them. One rebuild costs about as much as three row scans, so a rebuild
    /// pays off when the store would otherwise stay cold longer than that.
    // **seam — rebuild `u_col_adj` at update entry when it is stale**, so the cheap
    // column-driven above-window path is actually taken. Measured on the ADR 0034 (the FT update's two remaining spike scans ride the support) carry, one
    // declined wide bump leaves the store cold for **22-50 updates** (degen3: 41 declines produce
    // 2038 cold updates), and every cold update pays the row-driven rewrite of all `s` above-window
    // rows to edit ~2% of them. `abover` is 39-43% of the FT update on the three heavies whose
    // store goes cold, against **15%** on 80bau3b, whose sparse solves keep it warm. One rebuild
    // costs 7.1-31.8 us against a row scan of 4.2-11.5 us per update — break-even ~3 updates,
    // measured warm run 8-20.
    adj_warm_on_cold: bool,
    /// **seam — the row-driven above-window pass writes only the rows that change.** By default the
    /// pass rebuilds every above-window row element by element, though only a few percent of them
    /// change, so most of the pass copies a row back onto itself. Locating the leaving column with
    /// a read-only scan and removing it with one `copy_within` leaves the untouched rows read-only.
    /// Bit-identical: removing one element while preserving order is what the compaction loop
    /// computes, and `truncate_row` to an unchanged length is a no-op. Unlike
    /// [`adj_warm_on_cold`](Self::adj_warm_on_cold), this needs no `u_col_adj` at all.
    // **seam — the row-driven above-window pass writes only the rows that change.** The carry
    // rebuilds every above-window row element by element to edit **2.8%** of them (degen3: 49 785 of
    // 1 764 551 rows visited; greenbea **1.2%**), so 97%+ of the pass is a row copied back onto
    // itself. Locating the leaving column with a read-only scan and removing it with one
    // `copy_within` leaves the untouched rows read-only. Bit-identical: removing one element while
    // preserving order is what the compaction loop computes, and `truncate_row` to an unchanged
    // length is a no-op. Unlike [`adj_warm_on_cold`](Self::adj_warm_on_cold) — measured a 1.6-2.2x
    // FT-update regression — this needs no `u_col_adj` at all.
    abover_touched_only: bool,
    /// pooled scratch: the injection's `(U-position, anchor, value)` triples, sorted ascending by
    /// U-position so the appends and the class-2 adjacency inserts land in exactly the default
    /// order. The anchor rides along because the column store's label frame may want either.
    // pooled scratch: the injection's `(U-position, anchor, value)` triples, sorted ascending
    // by U-position so the appends and the class-2 adjacency inserts land in exactly the carry's
    // order. The anchor rides along because the column store's label frame may want either.
    ft_inject_buf: std::cell::RefCell<Vec<(u32, u32, f64)>>,
    /// **seam — the shifted-row append rides the elimination's own walk.** The FT update walks the
    /// bump window `[s+1, t]` twice: the elimination reads `spike[u_perm[k]]` at every position,
    /// and the append pass then re-gathers the identical positions to test one nonzero. The spike
    /// is typically **0.3–2.0% dense**, so the second walk reads structural zero 98%+ of the time —
    /// and unlike the [`ft_spike_scan_sparse`](Self::ft_spike_scan_sparse) pair it needs no support
    /// to be armed, because elim runs on **every** update. Default `false`; the window gather stays
    /// the default.
    // **seam — the shifted-row append rides the elimination's own walk.** The FT update walks
    // the bump window `[s+1, t]` twice: the elimination reads `spike[u_perm[k]]` at every position,
    // and the append pass then re-gathers the identical positions to test one nonzero. The spike is
    // **0.3–2.0% dense**, so the second walk reads structural zero 98%+ of the time — and unlike the
    // [`ft_spike_scan_sparse`](Self::ft_spike_scan_sparse) pair it needs no support to be armed,
    // because elim runs on **every** update. Default `false`; the window gather stays the carry.
    shift_in_elimination: bool,
    /// pooled scratch: the shifted rows' `(U-position, anchor, value)` triples, collected by the
    /// elimination in ascending U-position — the default's exact append and class-2 insert order.
    // pooled scratch: the shifted rows' `(U-position, anchor, value)` triples, collected by
    // the elimination in ascending U-position — the carry's exact append and class-2 insert order.
    ft_shift_nz: Vec<(u32, u32, f64)>,
    /// Cumulative count of FT updates whose shifted-row append read elim's list — a **public firing
    /// counter**, present in a default release build (`> 0` only when
    /// [`shift_in_elimination`](Self::shift_in_elimination) is on and the update reached the commit).
    // Cumulative count of FT updates whose shifted-row append read elim's list — the lever's
    // **public non-vacuity observable**, present in a default release build (`> 0` only when
    // [`shift_in_elimination`](Self::shift_in_elimination) is on and the update reached the commit).
    shift_elim_updates: std::cell::Cell<u64>,
    /// Cumulative shifted-row spike nonzeros appended off elim's list. The update counter above
    /// proves the *branch* ran; this proves it had something to do — an FT chain whose bumps are
    /// all one position wide would fire the branch on every update and still cover nothing.
    /// Accumulated once per update (`+= len`), never per entry, so the cost is one add per update.
    // Cumulative shifted-row spike nonzeros appended off elim's list. The update counter
    // above proves the *branch* ran; this proves it had something to do — an FT chain whose bumps
    // are all one position wide would fire the branch on every update and still cover nothing.
    // Accumulated once per update (`+= len`), never per entry, so the timed arm pays one add.
    shift_elim_entries: std::cell::Cell<u64>,
    /// Firing counters: sparse clears taken, positions zeroed, and the `m` the default would have
    /// zeroed instead. Pure measurement — absent from a default release build.
    // non-vacuity: sparse clears taken, positions zeroed, and the `m` the carry would have
    // zeroed instead. Pure measurement — absent from a default release build.
    #[cfg(feature = "iter-profile")]
    spike_clear_sparse_hits: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    spike_clear_zeroed: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    spike_clear_would_zero: std::cell::Cell<u64>,
    /// **The consumption guard's ratio, seamed.** `window_nnz × num ≤ live × den` decides whether
    /// an FT commit *patches* the column adjacency or *invalidates* it; an invalidation forces the
    /// next update onto the `abover` above-window scan, which touches hundreds of rows to edit a
    /// handful. The shipped `7/5` (K = 1.4) is a hand-picked pair whose firing rate was never
    /// swept. Defaults keep the integer comparison byte-for-byte.
    // **The consumption guard's ratio, seamed.** `window_nnz × num ≤ live × den` decides
    // whether an FT commit *patches* the column adjacency or *invalidates* it; an invalidation
    // forces the next update onto the `abover` above-window scan, which the sub-split measures at
    // **1.9–4.6% of wall** touching 350–550 rows to edit 8–17. The shipped `7/5` (K = 1.4) is a
    // hand-picked pair from whose *firing rate* was never swept. Defaults keep the integer
    // comparison byte-for-byte.
    adj_guard_num: usize,
    adj_guard_den: usize,
    spike_stash_armed: std::cell::Cell<bool>,
    spike_stash_valid: std::cell::Cell<bool>,
    /// Non-vacuity: how often the update took the stash vs recomputed. Measurement only.
    #[cfg(feature = "iter-profile")]
    spike_reuse_hits: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    spike_reuse_misses: std::cell::Cell<u64>,
    hyper_btran: f64,
    /// **synthetic clock** (compiled default `Some(DEFAULT_REFACTOR_CLOCK_ALPHA)` — ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)):
    /// `Some(α)` additionally refactorizes when the accumulated eta-file nnz exceeds `α ×
    /// base_fill` — work units, not wall clocks, so the trigger is deterministic. `None` (via
    /// [`refactor_clock_off`](Self::refactor_clock_off)) leaves only the count budget. Dense
    /// instances hit the clock early (frequent refreshes); hyper-sparse chains hit it late (long
    /// chains).
    ///
    /// A `Cell` because the **instance-adaptive refactorize-clock** seam
    /// ([`Basis::set_refactor_clock_hint`](crate::lp::basis::Basis::set_refactor_clock_hint)) writes it
    /// through `&self` at the solve entry, exactly as the DSE-batch hint writes its own. `Cell` is
    /// `repr(transparent)`, so `needs_refactorize`'s read is the same load it was as a plain field.
    // **synthetic clock** (compiled default `Some(DEFAULT_REFACTOR_CLOCK_ALPHA)` — ADR
    // 0017): `Some(α)` additionally refactorizes when the accumulated eta-file nnz exceeds
    // `α × base_fill` — work units, not wall clocks, so the trigger is deterministic. `None`
    // (via [`refactor_clock_off`](Self::refactor_clock_off)) is the pre-count-budget-only
    // carry. Dense instances hit the clock early (frequent refreshes); hyper-sparse chains hit
    // it late (long chains).
    refactor_clock_alpha: std::cell::Cell<Option<f64>>,
    /// `nnz(L)+nnz(U)` cached at the end of the last successful from-scratch factorization — the
    /// synthetic clock's denominator (a fresh-rebuild cost estimate in the same work units).
    /// Cached because [`base_lu_nnz`](Self::base_lu_nnz) is an O(m) sum, too heavy per pivot.
    base_fill: usize,
    /// Markowitz candidate cap for the bucketed pivot search:
    /// `None` (the default) is the **exact** bucketed search — provably the same pivot an
    /// exhaustive sweep picks under the pinned tie-break, certified by the debug per-step argmin
    /// assert (exact-mode-only by design). `Some(n)` accepts the best threshold-stable pivot
    /// after `n` candidates from count level 2 up (`DEFAULT_SEARCH_LIMIT = 8` is the reviewed
    /// cap, opt-in via [`with_search_limit`](Self::with_search_limit) until a fix for that
    /// class lands).
    search_limit: Option<usize>,
    /// **Threshold-pivoting tolerance `τ` for the next from-scratch factorization** — starts at
    /// [`PIVOT_THRESHOLD`] (0.1) and is **escalated by the driver on numerical trouble** (HiGHS
    /// its reinvert-on-numerical-trouble rule: ×5 per firing up to 0.5, only when the trouble fires
    /// within a few updates of a rebuild — a fresh factor that already disagrees with itself is an
    /// unstable factor, not eta drift). A larger `τ` admits fewer pivots (multipliers ≤ 1/τ), buying
    /// stability with fill. Read at every `factorize_with` and by the exact rank-completion repair;
    /// a `Cell` because the driver escalates through `&self` on the `Basis` seam. Never lowered
    /// within a solve; each `SparseLu` starts a solve at the default.
    pivot_threshold: std::cell::Cell<f64>,
    /// The pluggable **from-scratch INVERT kernel** (Phase 0, ADR 0002 (Pluggable strategies)).
    /// Default [`MarkowitzInvert`](factorize::MarkowitzInvert) for a raw `SparseLu`. A **cold**
    /// seam: `refactorize` dispatches through it once per rebuild, filling the elimination-order
    /// factor arrays; the FTRAN/BTRAN hot path never touches the kernel, so the trait object costs
    /// nothing where it matters ([`InvertKernel`](factorize::InvertKernel); byte-identical by the
    /// factorize-byte-identity contract). `+ Send` so a factored basis can still move between
    /// workers.
    // The pluggable **from-scratch INVERT kernel** (Phase 0, ADR 0002 (Pluggable strategies)). Default
    // [`MarkowitzInvert`](factorize::MarkowitzInvert) — the shipped carry. A **cold** seam:
    // `refactorize` dispatches through it once per rebuild, filling the elimination-order factor
    // arrays; the FTRAN/BTRAN hot path never touches the kernel, so the trait object costs nothing
    // where it matters ([`InvertKernel`](factorize::InvertKernel); byte-identical by the
    // factorize-byte-identity contract). `+ Send` so a factored basis can still move between workers.
    kernel: Box<dyn InvertKernel + Send>,

    // --- scratch buffers, reused across solves to avoid hot-path allocation ---
    /// Dense work vector for the triangular solves, length `m`.
    work: std::cell::RefCell<Vec<f64>>,
    /// Dense scratch for the hyper-sparse solves' scatter step, length `m`. Separate from `work`
    /// (which the inner `lu_ftran`/`lu_btran` own) so the sparse entry can scatter without colliding
    /// with the dense solve's own `RefCell` borrow.
    sparse_work: std::cell::RefCell<Vec<f64>>,
    /// Reachability scratch for the hyper-sparse (Gilbert–Peierls) solves, sized `m` once. Holds the
    /// per-step marker, the DFS stack, and the topological-order output — see [`Reach`]. Behind a
    /// `RefCell` so the `&self` sparse solves can borrow it mutably without an allocation per call.
    reach: std::cell::RefCell<Reach>,
    /// Scratch for the RHS step-seed list `ftran_sparse`/`btran_sparse` build (the entry permutes the
    /// RHS support into step space). Reused across solves so the m-BTRAN DSE weight-recompute storm
    /// (`recompute_dse_weights` → `btran_leaving_row` ×m) pays no per-call allocation — the same
    /// hot-path-allocation discipline as `work`/`sparse_work`/`reach`.
    step_seeds_buf: std::cell::RefCell<Vec<usize>>,
    /// Scratch for the step-indexed solution support `lu_ftran_sparse`/`lu_btran_sparse` return into
    /// the `ftran_sparse`/`btran_sparse` entry (the support drives the dense→sparse scatter-out).
    step_support_buf: std::cell::RefCell<Vec<usize>>,
    /// Scratch for the intermediate-solve support that `lu_ftran_sparse`/`lu_btran_sparse` carry
    /// between their two triangular passes (the L-support → U seed / the Uᵀ-support → Lᵀ seed),
    /// previously a per-call `reach.topo.clone()`. Distinct from `reach` (held borrowed alongside it)
    /// the way `sparse_work` is distinct from `work`.
    solve_support_buf: std::cell::RefCell<Vec<usize>>,

    // --- path observability ---
    /// Number of `ftran_sparse` calls that took the **sparse reachability path** (not the dense
    /// fallback). The FT-chain activation gate asserts this advances under an active eta file —
    /// the property delivers; also a cheap instrumentation hook for profiling runs.
    sparse_ftran_hits: std::cell::Cell<u64>,
    /// Same for `btran_sparse` (the Devex pivot-row BTRAN is the dominant consumer).
    sparse_btran_hits: std::cell::Cell<u64>,
    /// Same for `ftran_sparse_col` — the entering-column class's sparse-path activations.
    /// The class-routing gate's non-vacuity observable: `> 0` only when the col router actually
    /// took the reachability path.
    sparse_col_ftran_hits: std::cell::Cell<u64>,
    /// Dense-FTRAN U back-solves that took the column-scatter path (over the maintained dual
    /// store). The colscatter firing counter: `> 0` only when the opt-in actually routed.
    // Dense-FTRAN U back-solves that took the column-scatter arm (over the maintained
    // dual store). The colscatter gate's non-vacuity observable: `> 0` only when the opt-in
    // actually routed.
    colscatter_ftran_hits: std::cell::Cell<u64>,
    /// Dense-routed col-class solve counter — drives the [`K_COL_OBS_STRIDE`] subsampled
    /// estimator observation in [`Basis::observe_col_result`].
    ///
    /// [`Basis::observe_col_result`]: crate::lp::basis::Basis::observe_col_result
    col_obs_tick: std::cell::Cell<u64>,

    /// Observe the col-class density estimator on EVERY dense-routed solve, from a strided sample
    /// of the result, rather than on every [`K_COL_OBS_STRIDE`]-th solve from all of it. Same scan
    /// budget (`m/K_COL_OBS_STRIDE` positions per call either way); `false` is the default.
    // Observe the col-class density estimator on EVERY dense-routed solve, from a strided sample
    // of the result, rather than on every [`K_COL_OBS_STRIDE`]-th solve from all of it. Same scan
    // budget (`m/K_COL_OBS_STRIDE` positions per call either way); `false` — the default — is the
    // carry.
    density_sampling: bool,

    /// Times the col-class density estimator was actually fed from a dense-routed solve — the
    /// firing counter for both observation schemes: under the default strided scheme it is
    /// `dense_routed / K_COL_OBS_STRIDE`, under the sampled scheme it is `dense_routed`.
    // Times the col-class density estimator was actually fed from a dense-routed solve. The
    // non-vacuity observable for both observation schemes: under the carry it is
    // `dense_routed / K_COL_OBS_STRIDE`, under the sampled scheme it is `dense_routed`.
    col_obs_feeds: std::cell::Cell<u64>,

    /// **FMA-count probe (feature `solve-fma-count`).** Running count of the multiply-adds the
    /// triangular solves execute — bumped `+= row.len()` per outer step (exactly the inner
    /// `acc -= val·x` operations). Reset/read around a single solve by `basis_probe` to compare the
    /// DENSE sweep's FMAs against the hyper-sparse REACHABLE minimum: the "6× more FMAs" question
    /// (dense over-processing of structural zeros vs. per-FMA kernel speed). Compiles out of a default
    /// release build.
    #[cfg(feature = "solve-fma-count")]
    fma_count: std::cell::Cell<u64>,

    // --- result-density estimators (the comment's "Phase-2 refinement") ---
    /// EWMA of the FTRAN **result** density (`support / m`), updated after every `ftran_sparse`
    /// regardless of path. A long FT chain inflates the result support toward dense even for a
    /// 1-nnz RHS — where the reachability bookkeeping costs more than the dense sweep it replaces —
    /// and only the *result* sees that, not the input. Chained solves take the sparse path only
    /// while this predicts a sparse result; the no-chain path is ungated.
    // EWMA of the FTRAN **result** density (`support / m`), updated after every `ftran_sparse`
    // regardless of path. A long FT chain inflates the result support toward dense even for a
    // 1-nnz RHS — where the reachability bookkeeping costs more than the dense sweep it replaces
    // (measured ×1.32 SGM without this guard) — and only the *result* sees that, not the input.
    // Chained solves take the sparse path only while this predicts a sparse result; the no-chain
    // path is ungated (its win is established).
    ftran_density: std::cell::Cell<f64>,
    /// Same for the BTRAN result density.
    btran_density: std::cell::Cell<f64>,
    /// EWMA of the **entering-column** (`col_aq`) FTRAN result density — the per-class
    /// estimator behind [`Basis::ftran_sparse_col`], fed by every col-class solve regardless of
    /// path and never shared with the τ-class [`ftran_density`](Self::ftran_density): mixing the
    /// two classes in one estimator is the measured misroute mechanism (the dense-running class
    /// blanket-forces the sparse-running one dense). The same per-class density estimate HiGHS keeps.
    ///
    /// [`Basis::ftran_sparse_col`]: crate::lp::basis::Basis::ftran_sparse_col
    col_density: std::cell::Cell<f64>,

    /// **BTRAN profiling (feature `btran-profile`).** Per-call BTRAN result-density histogram + the
    /// routing decision, to characterize the BTRAN density distribution and how often the fixed
    /// `K_HYPER_BTRAN = 0.15` mis-routes (chose dense when the result was actually sparse).
    // **STEP-1 profiling (feature `btran-profile`).** Per-call BTRAN result-density histogram +
    // the routing decision, to characterize the carry's BTRAN density distribution and how often the
    // fixed `K_HYPER_BTRAN = 0.15` mis-routes (chose dense when the result was actually sparse).
    #[cfg(feature = "btran-profile")]
    btran_profile: std::cell::RefCell<BtranProfile>,

    /// **τ-FTRAN profiling (feature `ftran-profile`).** Per-call τ=B⁻¹ρ result-density histogram +
    /// the routing decision — the symmetric sibling of [`btran_profile`](Self::btran_profile) for
    /// the DSE `dse_form_tau` → `ftran_sparse` leg. Sizes the per-pivot τ cost: how dense τ
    /// actually is on hard models, and how often the `K_HYPER_FTRAN` FT-chain guard mis-routes a
    /// sparse τ dense.
    // **τ-FTRAN profiling (feature `ftran-profile`).** Per-call τ=B⁻¹ρ result-density histogram +
    // the routing decision — the symmetric sibling of [`btran_profile`](Self::btran_profile) for the
    // DSE `dse_form_tau` → `ftran_sparse` leg. Sizes the per-pivot τ-tax: how dense τ actually is on the
    // hard tier, and how often the `K_HYPER_FTRAN` FT-chain guard mis-routes a sparse τ dense.
    #[cfg(feature = "ftran-profile")]
    ftran_profile: std::cell::RefCell<BtranProfile>,

    /// **dense-LU constant-factor profiling (feature `ftran-profile`).** Total nanoseconds spent in
    /// the dense `lu_ftran`/`lu_btran` triangular solves (the ~85% structural per-pivot bulk
    /// attributed) — the denominator for the scatter-back share below.
    #[cfg(feature = "ftran-profile")]
    dense_solve_nanos: std::cell::Cell<u64>,
    /// Total nanoseconds spent in the **permutation scatter-back + FT-gather** passes of those
    /// dense solves (the two-pass `work[k]=out[k]` copy + `out[piv[k]]=work[k]` scatter at the end of
    /// `lu_ftran`/`lu_btran`, plus the `u_perm` FT-gather round-trip). `scatter_nanos / dense_solve_nanos`
    /// is the constant-factor overhead a HiGHS-style fused permutation would remove — the prize-size.
    #[cfg(feature = "ftran-profile")]
    scatter_nanos: std::cell::Cell<u64>,
    /// **final-copy isolation (feature `ftran-profile`).** Of `scatter_nanos`, the portion spent in
    /// the **every-solve** final `copy_from_slice(work → out)` only (excludes the eta-active `u_perm`
    /// gather round-trip, which `scatter_nanos` also sums). Disambiguates a genuinely misleading
    /// conflated metric: it proved the every-solve copy is only 1.2-2.2% of dense wall (too cheap)
    /// and the bulk of `scatter_nanos` is the eta-active-only gather (banked-wash territory).
    #[cfg(feature = "ftran-profile")]
    final_copy_nanos: std::cell::Cell<u64>,
    /// **seed-gather isolation (feature `ftran-profile`).** The every-solve permutation seed
    /// `out[k] = rhs[piv_row[k]]` (FTRAN) / `rhs[piv_col[k]]` (BTRAN) at the top of each dense solve —
    /// a random-read gather firing both legs regardless of FT state. The highest-reach un-mined
    /// every-solve component (7-12% of dense wall); a bit-identical gather→scatter flip washed.
    #[cfg(feature = "ftran-profile")]
    seed_nanos: std::cell::Cell<u64>,
    /// **every-solve dense-LU component audit (feature `ftran-profile`).** Nanoseconds spent in the
    /// **triangular-solve arithmetic loops** of the dense `lu_ftran`/`lu_btran`, split into the L-leg
    /// (forward `L`-solve in FTRAN / forward `Uᵀ`-solve in BTRAN) and the U-leg (back `U`-solve in FTRAN /
    /// back `Lᵀ`-solve in BTRAN) plus the FT row-eta (`R⁻¹`) application. These are the ~85% structural
    /// bulk attributed but never split internally — the audit that tells us whether a high-reach
    /// constant-factor brick lives in the arithmetic vs the (now-spent) permutation/scratch passes.
    #[cfg(feature = "ftran-profile")]
    l_leg_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    u_leg_nanos: std::cell::Cell<u64>,
    /// Feature `ftran-profile`. Nanoseconds the colscatter U-solve spends in an
    /// on-demand `rebuild_u_col_adj` (a cold start / a patch-declined window — since the
    /// store is commit-patch maintained, so this is the exception, not once per (update, solve)
    /// window). Split out of `u_leg_nanos` so the scatter-loop time (the win) is measured
    /// separately from the maintenance tax. Plus a call counter to size rebuild frequency.
    #[cfg(feature = "ftran-profile")]
    uleg_rebuild_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    uleg_rebuild_calls: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    ft_eta_nanos: std::cell::Cell<u64>,
    /// **ft_update per-pivot alloc profiling (feature `ftran-profile`).** Total nanoseconds spent in
    /// `ft_update` (the Forrest–Tomlin update, one per non-refactorize pivot) — the denominator for the
    /// alloc share below.
    #[cfg(feature = "ftran-profile")]
    ft_update_nanos: std::cell::Cell<u64>,
    /// Total nanoseconds spent **allocating** the per-pivot `ft_update` scratch — the
    /// `vec![0.0; m]` spike (and the conditional `gathered` Vec when an FT eta chain is active). This is
    /// exactly the malloc/free a hoisted clear-and-reuse buffer would remove (NOT the O(m) zeroing, which
    /// happens either way). `ft_alloc_nanos / ft_update_nanos` sizes whether the hoist could cash —
    /// the "allocs too cheap to cash" question for the solve scratch buffers, measured.
    #[cfg(feature = "ftran-profile")]
    ft_alloc_nanos: std::cell::Cell<u64>,

    /// **FT-update phase decomposition (feature `iter-profile`).** Total nanoseconds per
    /// `ft_update` phase, printed at drop — sizes which phase owns the per-pivot FT-update cost:
    /// the spike solve (L-solve + `u_perm` gather + R-eta application), the bump
    /// extent+elimination, the row-store commit (adjacency patches + row compaction/relabel +
    /// descriptor rotation), the permutation relabels (the loop-split target), the bump-row write,
    /// and the prior-eta π-relabel + push (`ftp_eta_idx` counts the relabeled indices).
    // **FT-update phase decomposition (feature `iter-profile`).** Total nanoseconds per
    // `ft_update` phase, printed at drop — sizes which phase owns the per-pivot FT-update cost
    // (12.5–16% of wall) before any lever is built: the spike solve
    // (L-solve + `u_perm` gather + R-eta application), the bump extent+elimination, the
    // row-store commit (adjacency patches + row compaction/relabel + descriptor rotation), the
    // permutation relabels (the loop-split target), the bump-row write, and the prior-eta
    // π-relabel + push (`ftp_eta_idx` counts the relabeled indices — the O(chain-nnz) suspicion).
    #[cfg(feature = "iter-profile")]
    ftp_spike_nanos: std::cell::Cell<u64>,
    /// The two halves of the shifted-row block, which `commit` bundles: the spike appends
    /// plus the adjacency `insert_sorted` (`shiftapp`), and the descriptor rotation itself
    /// (`rotate`). They need different fixes, so they need different clocks.
    #[cfg(feature = "iter-profile")]
    ftp_shiftapp_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_rotate_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_elim_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_commit_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_perm_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_adjpatch_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_abover_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_abover_rows: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_abover_edited: std::cell::Cell<u64>,
    /// **sizing probe.** The two spike scans that `abover`/`elim` hide: the bump-extent scan
    /// (`s..m`, inside `elim`) and the column-driven spike injection (`0..s`, inside `abover`). Each
    /// carries its own nanos plus the scan length it walked and the work it actually found, so the
    /// removable fraction is read off the ratio rather than argued from the shape.
    #[cfg(feature = "iter-profile")]
    ftp_bumpext_nanos: std::cell::Cell<u64>,
    /// `Σ (m − s)` — the bump-extent scan's length, against which its found nonzeros are the prize.
    #[cfg(feature = "iter-profile")]
    ftp_bumpext_len: std::cell::Cell<u64>,
    /// Nanos in the column-driven `0..s` spike injection alone (a strict subset of `abover`).
    #[cfg(feature = "iter-profile")]
    ftp_inject_nanos: std::cell::Cell<u64>,
    /// `Σ s` over the column-driven updates — the injection scan's length.
    #[cfg(feature = "iter-profile")]
    ftp_inject_len: std::cell::Cell<u64>,
    /// `Σ` entries the injection scan actually appended (the `v != 0.0` hits).
    #[cfg(feature = "iter-profile")]
    ftp_inject_nz: std::cell::Cell<u64>,
    /// Updates entering the above-window block on the column-driven branch (the convertible ones).
    #[cfg(feature = "iter-profile")]
    ftp_coldriven: std::cell::Cell<u64>,
    /// Updates whose spike support is known at scan time (the sparse-stash arm, ADR 0033 (the FT update's spike path rides the support, and the sparse stash is un-refused)) — the
    /// coverage ceiling for riding the support instead of scanning.
    #[cfg(feature = "iter-profile")]
    ftp_support_avail: std::cell::Cell<u64>,
    /// Firing counter: updates that actually took the support-driven branch. Zero with the option
    /// off; timings alone cannot tell a fast path from an unentered one.
    // non-vacuity: updates that actually took the support-driven branch. Zero with the lever
    // off; a gate that reads only the timings cannot tell a fast path from an unentered one.
    #[cfg(feature = "iter-profile")]
    ftp_scan_sparse_hits: std::cell::Cell<u64>,
    /// **sizing probe** — on-demand `u_col_adj` rebuilds and what they cost. The column-driven
    /// above-window path is only taken when the store is valid at update entry, so this is the
    /// price of the alternative to the row-driven scan (`abover`) it replaces.
    /// updates entering `ft_update` with the store stale (they pay the row-driven scan) and
    /// invalidations the guard caused while the store was valid (a declined wide bump). Every cold
    /// run starts at a decline or a refactorize, so `cold_entry / declines` is how many updates one
    /// rebuild would buy — the number that decides between a forced rebuild and an amortized one.
    /// Firing counter: above-window rows whose **compaction rewrite** the touched-only pass avoided
    /// — i.e. rows holding no leaving-column entry. A few percent of them still take a spike
    /// append, as they do by default; what is skipped is the element-by-element rebuild, not every
    /// write. Zero with the option off. `abover_edited` alone cannot prove the seam ran — it counts
    /// the same rows either way.
    // **sizing probe** — on-demand `u_col_adj` rebuilds and what they cost. The column-driven
    // above-window path is only taken when the store is valid at update entry, so this is the price
    // of the alternative to the row-driven scan (`abover`) it replaces.
    // updates entering `ft_update` with the store stale (they pay the row-driven scan) and
    // invalidations the guard caused while the store was valid (a declined wide bump). Every cold
    // run starts at a decline or a refactorize, so `cold_entry / declines` is how many updates one
    // rebuild would buy — the number that decides between a forced rebuild and an amortized one.
    // non-vacuity: above-window rows whose **compaction rewrite** the touched-only pass
    // avoided — i.e. rows holding no leaving-column entry. A few percent of them still take a spike
    // append, which the carry also did; what is skipped is the element-by-element rebuild, not
    // every write. Zero with the lever off. `abover_edited` alone cannot prove the seam ran — it
    // counts the same rows either way.
    #[cfg(feature = "iter-profile")]
    ftp_abover_skipped: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_adj_cold_entry: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_adj_declines: std::cell::Cell<u64>,
    /// Σ window nonzeros the anchored store did **not** relabel — the class-3 sweep's exact edge
    /// count, measured on the configuration that skips it. This is the mechanism's own size: `0` by
    /// default, and with the anchored store on it is the number of binary-searched label rewrites
    /// deleted.
    // Σ window nonzeros the anchored store did **not** relabel — the class-3 sweep's exact edge
    // count, measured on the arm that skips it. This is the mechanism's own size: `0` under the
    // carry, and under the lever it is the number of binary-searched label rewrites deleted.
    #[cfg(feature = "iter-profile")]
    ftp_class3_skipped: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_adj_rebuilds: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_adj_rebuild_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_bumprow_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_eta_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_eta_idx: std::cell::Cell<u64>,
    #[cfg(feature = "iter-profile")]
    ftp_updates: std::cell::Cell<u64>,

    /// **τ-share sizing (feature `ftran-profile`).** Nanoseconds spent in the two permutation
    /// scatter passes a GLOP-style `RightSolveForTau` permutation-share would eliminate: the sparse
    /// **BTRAN scatter-out** (step→original via `piv_row`, `btran_sparse` tail) plus the sparse
    /// **τ-FTRAN seed-in** (original→step via `row_step`, `ftran_sparse` head). This is an UPPER bound
    /// on the prize — it sums *every* BTRAN's scatter-out, not just the accepted pricing BTRAN whose
    /// `ρ` feeds `dse_form_tau`. Compared against `tau_ftran_nanos` (the whole-τ-FTRAN timer) it
    /// tells us whether the shareable surface clears the bar before any share is built. Pairs with the
    /// seed-flip wash (reordering one such pass was already <0.5%).
    #[cfg(feature = "ftran-profile")]
    tau_share_nanos: std::cell::Cell<u64>,

    /// **sparse-path leg decomposition (feature `ftran-profile`).** Per-leg nanos of the
    /// hyper-sparse FTRAN (`lu_ftran_sparse`) plus the on-demand `u_col_adj` rebuild it triggers —
    /// the per-call-constant decomposition behind the falsification (fired reachability
    /// solves cost more than the dense sweeps they replace). Legs: L reach DFS · L sort+numeric ·
    /// FT gather+etas · the lazy adjacency rebuild (count + nanos, on-demand site only —
    /// refactorize-time rebuilds are amortized and not counted here) · U reach DFS · U
    /// sort+numeric. Dumped at `Drop` with the other `ftran-profile` lines.
    /// **The packed sparse solves' per-leg split** (feature `ftran-profile`): the live hyper-sparse
    /// kernels (`pk_lu_ftran_sparse` / `pk_lu_btran_sparse`, the packed FT scheme) timed leg by
    /// leg — reach DFS, the sort of the reached set, the numeric pass, the eta walk, the stash,
    /// the support hand-over — plus the reached-node counts, so a per-call constant can be
    /// attributed to a leg rather than to the call. Nanoseconds and counts; dumped at `Drop`.
    #[cfg(feature = "ftran-profile")]
    pk_f_calls: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_l_reach: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_l_sort: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_l_num: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_eta: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_stash: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_u_reach: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_u_sort: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_u_num: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_out: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_l_nodes: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_u_nodes: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_f_dense_legs: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_calls: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_u_reach: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_u_sort: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_u_num: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_rho: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_eta: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_l_reach: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_l_sort: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_l_num: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_out: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_u_nodes: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_l_nodes: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    pk_b_dense_legs: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_calls: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_l_reach_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_l_num_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_eta_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_adj_rebuilds: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_adj_rebuild_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_u_reach_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_u_num_nanos: std::cell::Cell<u64>,
    /// cancel probe: where the budget fired (L or U leg), the marked steps at the cancel, and on
    /// completed τ sparse solves the structural support against its numeric (`> 1e-12`) count.
    #[cfg(feature = "ftran-profile")]
    sp_cancel_l: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_calls: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_u_sort_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_adj_live: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_u_nnz: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_seeds: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_after_l: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_after_eta: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_after_u: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_numeric: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_eta_count: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_eta_nnz: std::cell::Cell<u64>,
    /// Measurement (the work clock's fill read): `nnz(U)` at the last rebuild, the fill the FT
    /// updates have added to `U` since, and the per-solve sums of that fill and of the eta
    /// multipliers over every FTRAN/BTRAN — what a solve streams on top of the base factor.
    #[cfg(feature = "ftran-profile")]
    st_u_base_nnz: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_u_fill_added: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_walk_calls: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_walk_fill_sum: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    st_walk_eta_sum: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_u_entries: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_u_zero_entries: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_u_zero_nodes: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_cancel_u: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_cancel_steps: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_struct_sum: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_numeric_sum: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_struct_over_bar: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    sp_numeric_under_bar: std::cell::Cell<u64>,

    /// **STEP-2 scaffolding.** When set, `btran_sparse` routes via the per-call
    /// `btran_route_dense` cost model instead of the fixed `K_HYPER_BTRAN` density threshold.
    /// **Default `false`** — the shipped path is byte-for-byte unchanged. Flipping this on changes the
    /// routing decision, which can change `‖ρ‖²` → pivot order (NOT bit-identical — math-gated). Left
    /// off and unwired to a driver flag until the STEP-1 profile calibrates the cost constants and the
    /// pivot-order impact is handshaked with the math engineer; toggled in tests + the PROVE harness.
    btran_cost_model: std::cell::Cell<bool>,
    /// **The hyper-sparse cancel** (`Some(fraction)`): every input-sparse FTRAN/BTRAN attempts the
    /// reachability pass under a budget of `fraction · m` marked steps and falls back to the dense
    /// sweep when its closure turns out dense, and the chain/class density estimates stop gating
    /// the sparse path. `None` (the default) keeps the estimate-gated routing with no budget. The
    /// published value of the fraction is 0.05.
    // **The hyper-sparse cancel** (`Some(fraction)`): every input-sparse FTRAN/BTRAN attempts the
    // reachability pass under a budget of `fraction · m` marked steps and falls back to the
    // dense sweep when its closure turns out dense, and the chain/class density estimates stop
    // gating the sparse path. `None` (the carry) keeps the estimate-gated routing with no
    // budget. The same per-triangle device the field applies, at its published 0.05.
    hyper_cancel: std::cell::Cell<Option<f64>>,
    /// Solves the cancel sent to the dense sweep — the option's firing counter.
    // Solves the cancel sent to the dense sweep — the lever's firing observable.
    hyper_cancels: std::cell::Cell<u64>,
    /// **Per-triangle routing.** `Some(f)`: every input-sparse solve takes the reachability path
    /// for its first triangle (FTRAN's `L`, BTRAN's `Uᵀ`) and decides the second on what that leg
    /// found — the base-frame dense sweep when the first leg's support exceeds `f·m`, the
    /// reachability pass otherwise. The chain and class density estimates that route a whole solve
    /// dense are dropped while it is armed; the input-density gates stay. `None` is the default.
    // **Per-triangle routing.** `Some(f)`: every input-sparse solve takes the reachability
    // path for its first triangle (FTRAN's `L`, BTRAN's `Uᵀ`) and decides the second on what
    // that leg found — the base-frame dense sweep when the first leg's support exceeds `f·m`,
    // the reachability pass otherwise — the way the field routes each triangle on its own
    // count. The chain and class density estimates that route a whole solve dense are dropped
    // while it is armed; the input-density gates stay. `None` is the carry.
    hyper_triangle: std::cell::Cell<Option<f64>>,
    /// Second legs the per-triangle routing sent dense — the option's firing counter.
    // Second legs the per-triangle routing sent dense — the lever's firing observable.
    hyper_triangle_dense_legs: std::cell::Cell<u64>,
    /// **seam — the packed sparse solves order their reached set by a mark-walk** instead of a
    /// sort: each reached key (a step for an L leg, a sequence position for a U leg) is marked in a
    /// two-level bitset and the set words are walked upward, which emits exactly the sequence
    /// `sort_unstable_by_key` would — keys are unique — at `O(reached + keys / 4096)` against the
    /// sort's `O(n log n)`. Byte-identical: the numeric passes run in the same order. **Default
    /// `true`** —
    /// ADR 0095 (the packed sparse solves order their reached set by a mark-walk and reach in place).
    /// `lp.simplex.solves.mark_walk = false` / [`set_solve_mark_walk`](Self::set_solve_mark_walk)
    /// restores the sort.
    // **seam — the packed sparse solves order their reached set by a mark-walk** instead of a
    // sort: each reached key (a step for an L leg, a sequence position for a U leg) is marked in
    // a two-level bitset and the set words are walked upward, which emits exactly the sequence
    // `sort_unstable_by_key` would — keys are unique — at `O(reached + keys / 4096)` against
    // the sort's `O(n log n)`. Byte-identical: the numeric passes run in the same order.
    // **Default `true`** — ADR 0095 (the packed sparse solves order their reached set by a
    // mark-walk and reach in place): promoted 2026-09-14 on a Tempo cross-section of 0.9855
    // at identical pivot paths on 39/39 cells. `lp.simplex.solves.mark_walk = false` /
    // [`set_solve_mark_walk`](Self::set_solve_mark_walk) reaches the sort.
    solve_mark_walk: std::cell::Cell<bool>,
    /// **seam — the packed sparse solves' reach DFS walks each node's packed run in place** through
    /// a cursor instead of copying the run into a scratch buffer per frame. The reached set is
    /// identical (same children, same order), and its finish order feeds the same sort or
    /// mark-walk. **Default `true`** —
    /// ADR 0095 (the packed sparse solves order their reached set by a mark-walk and reach in place),
    /// together with the mark-walk. `lp.simplex.solves.reach_in_place = false` /
    /// [`set_solve_reach_in_place`](Self::set_solve_reach_in_place) restores the copying pass.
    // **seam — the packed sparse solves' reach DFS walks each node's packed run in place**
    // through a cursor instead of copying the run into a scratch buffer per frame. The reached
    // set is identical (same children, same order), and its finish order feeds the same sort
    // or mark-walk. **Default `true`** — ADR 0095 (the packed sparse solves order their reached
    // set by a mark-walk and reach in place), promoted with the mark-walk.
    // `lp.simplex.solves.reach_in_place = false` / [`set_solve_reach_in_place`](Self::set_solve_reach_in_place)
    // reaches the copying pass.
    solve_reach_in_place: std::cell::Cell<bool>,
    /// **seam — the packed sparse FTRAN and BTRAN solve each leg in the order it is reached**
    /// ([`solve_in_key_order`](Self::solve_in_key_order)): the reached nodes wait in a key-ordered
    /// bitset and are solved in the leg's own order (least step first for the FTRAN's L, greatest
    /// position first for its U, least position first for the BTRAN's Uᵀ, greatest step first for
    /// its Lᵀ), with no depth-first pass and no ordering pass. Same reached set, same order, same values as the
    /// reach-then-order solve. **Default `true`**. `lp.simplex.solves.key_order = false` /
    /// [`set_solve_key_order`](Self::set_solve_key_order) restores the reachability pass.
    solve_key_order: std::cell::Cell<bool>,
    /// Legs the mark-walk ordered (a reached set of at least `MARK_WALK_MIN_NODES` under
    /// [`solve_mark_walk`](Self::solve_mark_walk)) — the seam's firing observable, `0` disarmed.
    solve_mark_walk_emits: std::cell::Cell<u64>,
    /// **seam — the inversion's single-pass build** (the bump kernel's; see its doc): the flat
    /// build reads the basis columns' stored runs, the peel finds a column singleton's row by the
    /// xor of its live rows and reads the column store as its adjacency. Handed to the kernel on
    /// every refactorize. **Default `true`** —
    /// ADR 0096 (the inversion builds its working set in one pass and keeps it across inverts).
    /// `lp.simplex.factorization.invert.single_pass = false` /
    /// [`set_invert_single_pass`](Self::set_invert_single_pass) restores the callback build.
    // **seam — the inversion's single-pass build** (the bump kernel's; see its doc): the
    // flat build reads the basis columns' stored runs, the peel finds a column singleton's
    // row by the xor of its live rows and reads the column store as its adjacency. Handed to
    // the kernel on every refactorize. **Default `true`** — ADR 0096 (the inversion builds its
    // working set in one pass and keeps it across inverts): promoted 2026-09-14 on a Tempo
    // cross-section of 0.9964 at identical pivot paths on 39/39 cells.
    // `lp.simplex.factorization.invert.single_pass = false` / [`set_invert_single_pass`](Self::set_invert_single_pass)
    // reaches the callback build.
    invert_single_pass: std::cell::Cell<bool>,
    /// **seam — the inversion's working set persists across inverts** (the bump kernel's; see its
    /// doc): sized in place instead of allocated, first-touched and freed per call. **Default
    /// `true`** —
    /// ADR 0096 (the inversion builds its working set in one pass and keeps it across inverts),
    /// together with the single-pass build. `lp.simplex.factorization.invert.persist = false` /
    /// [`set_invert_persist`](Self::set_invert_persist) restores the per-call allocation.
    // **seam — the inversion's working set persists across inverts** (the bump kernel's; see
    // its doc): sized in place instead of allocated, first-touched and freed per call.
    // **Default `true`** — ADR 0096 (the inversion builds its working set in one pass and keeps
    // it across inverts), promoted with the single-pass build. `lp.simplex.factorization.invert.persist = false` /
    // [`set_invert_persist`](Self::set_invert_persist) reaches the per-call allocation.
    invert_persist: std::cell::Cell<bool>,
    /// **seam — the elimination's column-statistics repair reads the live column mirror** (the bump
    /// kernel's `ColMirror`; see its doc): a dirty column's max from its own contiguous values,
    /// `O(count)`, instead of every row flag and every live row per dirty step (the row walk).
    /// **Default `true`** —
    /// ADR 0098 (the elimination's column-statistics repair walks the dirty columns' adjacency);
    /// the results are bit-identical to the row walk. `lp.simplex.factorization.invert.col_repair =
    /// false` / [`set_invert_col_repair`](Self::set_invert_col_repair) restores the row walk.
    // **seam — the elimination's column-statistics repair reads the live column mirror** (the
    // bump kernel's `ColMirror`; see its doc): a dirty column's max from its own contiguous
    // values, `O(count)`, instead of every row flag and every live row per dirty step (the row
    // walk) or a row lookup per listed row (the first form of the seam, whose presence check
    // was 73–89 % of every dense-basis rebuild). **Default `true`** — ADR 0098 (the
    // elimination's column-statistics repair walks the dirty columns' adjacency): promoted
    // 2026-09-14 on a Tempo cross-section of 0.9945 at identical pivot paths on 39/39 cells; the
    // live mirror keeps the seam's bits. `lp.simplex.factorization.invert.col_repair = false` /
    // [`set_invert_col_repair`](Self::set_invert_col_repair) reaches the row walk.
    invert_col_repair: std::cell::Cell<bool>,
    /// **seam — the dense FTRAN touches only what carries a value** (`pk_lu_ftran`): the `L`
    /// forward pass visits the rows that hold entries (`l_nonempty`, built once per factorization —
    /// the FT update never changes `L`), and the `U` back pass writes each result once, straight
    /// into the caller's output at `piv_col[r]`, instead of into the accumulator (never read again
    /// at `r`) and a work buffer copied out at the end. Every arithmetic operation stays in its
    /// order, so the result is bit-identical. **Default `true`** —
    /// ADR 0099 (the dense FTRAN touches only what carries a value). `lp.simplex.solves.dense_lean
    /// = false` / [`set_dense_solve_lean`](Self::set_dense_solve_lean) restores the two-store form
    /// with its final copy and the listing fallback.
    // **seam — the dense FTRAN touches only what carries a value** (`pk_lu_ftran`): the `L`
    // forward pass visits the rows that hold entries (`l_nonempty`, built once per
    // factorization — the FT update never changes `L`), and the `U` back pass writes each result
    // once, straight into the caller's output at `piv_col[r]`, instead of into the accumulator
    // (never read again at `r`) and a work buffer copied out at the end. Every arithmetic
    // operation stays in its order, so the result is the carry's bits. **Default `true`** —
    // ADR 0099 (the dense FTRAN touches only what carries a value): promoted 2026-09-14 on a
    // Tempo cross-section of 0.9889 at identical pivot paths on 39/39 cells.
    // `lp.simplex.solves.dense_lean = false` / [`set_dense_solve_lean`](Self::set_dense_solve_lean) reaches
    // the carry's two-store form with its final copy and the listing fallback.
    dense_solve_lean: std::cell::Cell<bool>,
    /// Dense FTRANs the lean path ran (the seam's firing counter; `0` with the seam off).
    // Dense FTRANs the lean path ran (the seam's firing observable; `0` under the carry).
    dense_solve_lean_solves: std::cell::Cell<u64>,
    /// Dense FTRANs the lean path seeded from a **sparse right-hand side** — the entering column's
    /// few nonzeros, the τ solve's sparse ρ — scattered into the work vector instead of gathered
    /// through `piv_row` over all `m` rows. The non-vacuity observable of the sparse seed.
    dense_solve_seeded_solves: std::cell::Cell<u64>,
    /// Whether [`work`](Self::work) is all-zero: the lean dense FTRAN's U pass zeroes each row as
    /// it reads it, so the vector comes back clean and the next sparse seed writes only its
    /// nonzeros. Every other borrower of `work` clears the flag; a seeded solve that finds it
    /// cleared zeroes the vector first — correctness never rests on the flag, only the cost does.
    work_clean: std::cell::Cell<bool>,
    /// Scratch for a seeded FTRAN that cannot take the lean packed path (another scheme, the
    /// non-lean solve): the seeds are scattered here, the dense solve reads it, and the touched
    /// positions are zeroed again — kept support-clean like `work` under the lean path.
    seed_work: std::cell::RefCell<Vec<f64>>,
    /// The positions `seed_work` was written at, for the zeroing above.
    seed_touched: std::cell::RefCell<Vec<u32>>,
    /// The steps `k` whose `L` column holds at least one entry, ascending — the lean dense
    /// FTRAN's `L` pass walks these instead of `0..m`. Rebuilt with the transpose adjacency
    /// after every factorization.
    l_nonempty: Vec<u32>,
    /// **Reciprocal pivots.** When set, every triangular solve finalizes a U pivot as
    /// `acc * inv_diag[i]` instead of `acc / diag[i]`. The back-solve's rows chain through memory
    /// (row `i` gathers the value row `i+1` just finalized), so the divide's latency sits on the
    /// critical path of every row while a multiply is a quarter of it. Not bit-identical to the
    /// division (`x * (1/d)` can differ from `x / d` in the last place), so it ships default-off
    /// behind its own gate. `inv_diag` is maintained only while this is set — refreshed from
    /// `diag` at every refactorize and at the two places an update writes a pivot.
    recip_pivots: std::cell::Cell<bool>,
    /// `1 / diag[i]` per U-position, valid only while `recip_pivots` is set (see there).
    inv_diag: std::cell::RefCell<Vec<f64>>,

    /// **batched DSE-recompute routing.** When set, [`recompute_dse_weights`] refreshes every exact
    /// edge weight through the one-pass blocked
    /// [`btran_row_norms_batched`](Self::btran_row_norms_batched) kernel instead of `m` sequential
    /// single-RHS BTRANs. **Default `true`** — a raw `SparseLu` is armed; the per-row recompute is
    /// the explicit opt-out. The blocked pass reassociates each RHS's `‖ρ‖²` (≤1 ulp), so it is not
    /// bit-identical, but it reaches the same optimum.
    // **batched DSE-recompute routing.** When set, [`recompute_dse_weights`] refreshes every
    // exact edge weight through the one-pass blocked [`btran_row_norms_batched`](Self::btran_row_norms_batched)
    // kernel instead of `m` sequential single-RHS BTRANs. **Default `true`** (the Sprint-ON flip)
    // — a raw `SparseLu` is armed; the per-row carry is the explicit opt-out. The blocked pass
    // reassociates each RHS's `‖ρ‖²` (≤1 ulp), so it is NOT bit-identical — gated same-optimum +
    // Sprint ABBA, not the fingerprint.
    dse_recompute_batched: std::cell::Cell<bool>,
    /// Reusable `m·`[`DSE_BATCH_LANES`] working block for [`btran_row_norms_batched`](Self::btran_row_norms_batched)
    /// (allocated on first batched recompute; empty and free when the routing is off).
    dse_batch_block: std::cell::RefCell<Vec<f64>>,
    /// Tile width (unit-RHS lanes per blocked pass) for the batched recompute — the sizing knob
    /// (`lp.simplex.method.dual.pricing.steepest.batch_tile`, default [`DSE_BATCH_LANES`]). Dispatched to a const-generic kernel, so
    /// only the compiled-in widths are reachable; any other value falls back to the default.
    dse_batch_tile: std::cell::Cell<usize>,

    /// **exact-retry diagnostics.** How many times a **capped** (cap8) Markowitz factorization
    /// reported singular and was re-tried with **exact** search — a false-singular recovered, the basis
    /// having full rank (the cap's worse pivot order drove fill/cancellation to numerical zero). Surfaced
    /// via [`SparseLu::exact_retries`] so a gate can assert the retry demonstrably fired on 25fv47-cap8.
    exact_retries: u32,
}

/// EWMA decay for the result-density estimators: `d ← 0.95·d + 0.05·(support/m)`. A handful of
/// solves re-learns the regime after a refactorize clears the chain.
const K_DENSITY_DECAY: f64 = 0.95;

/// Dense-routed col-class observation stride: the core-level dense route feeds the `col_density`
/// estimator only every this-many dense-routed solves, because the O(m) support count it needs is
/// 10–20% of a dense solve's cost — paid on every call it would re-create the fallback cost the
/// core-level route exists to remove. Sparse-routed solves observe on every call (their support is
/// free).
// Dense-routed col-class observation stride: the core-level dense route feeds the
// `col_density` estimator only every this-many dense-routed solves, because the O(m) support
// count it needs is 10–20% of a dense solve's cost — paid on every call it would re-create the
// fallback tax the core-level route exists to remove (the first ABBA: +3–11% wall on the
// never-firing cells). Sparse-routed solves observe on every call (their support is free).
const K_COL_OBS_STRIDE: u64 = 8;

/// **batched DSE-recompute default tile width** — the number of unit-`e_i` RHS solved together
/// in one cache-blocked transposed pass ([`SparseLu::btran_row_norms_batched`]) when
/// `lp.simplex.method.dual.pricing.steepest.batch_tile` is not overridden. The factor (`L`/`U`/etas) is streamed once per tile instead
/// of once per row, and the `B`-lane inner loops vectorize. Larger `B` streams the factor fewer times
/// but grows the working block (`m·B` f64); the sweet spot keeps the block cache-resident. Tuned by
/// the tile-size sweep; re-measure if the cache changes. The runtime knob dispatches over
/// {4, 8, 16, 32, 64}; any other value falls back here.
///
/// **32 lanes**: at `m ≈ 1–1.5k` the `m·32` f64 block (~360 KB) stays L2-resident while streaming
/// the factor ~⌈m/32⌉× instead of `m`×; 64 spills out of L2.
// **Tuned to 32** by the sweep (per-call recompute p50, batched ON, the Sprint heavies): 32 cut the
// kernel 3.6–5.1× vs the per-row carry and beat 16 and 64 on all three (25fv47 / greenbea / degen3)
// — at `m ≈ 1–1.5k` the `m·32` f64 block (~360 KB) stays L2-resident while streaming the factor
// ~⌈m/32⌉× instead of `m`×; 64 spills and gives it back.
const DSE_BATCH_LANES: usize = 32;

/// Near-empty BTRAN input threshold (STEP-2): an `rhs` with `nnz ≤ K_NEAR_EMPTY` is the
/// unit-`e_p` DSE-validation class the FT-chain blanket-force was wrongly sweeping dense (greenbea:
/// 25.3% of all BTRANs). `1` = strictly the unit `e_p` — the tightest, safest choice that captures
/// the measured misroute without touching the genuinely-dense regime.
const K_NEAR_EMPTY_BTRAN: usize = 1;

/// **Per-call BTRAN routing override.** Returns `true` to route the **dense** `0..m` sweep, `false`
/// to take the hyper-sparse Gilbert–Peierls reachability path. `carry_dense` is the routing the
/// **default** would choose for this call (the fixed `K_HYPER_BTRAN` threshold + FT-chain guard);
/// this override only changes it for the **near-empty** input class.
///
/// **The override is surgical: it only reroutes the near-empty seeds.** Without it, the FT-chain
/// blanket-force sweeps the unit-`e_p` DSE-validation BTRANs (`rhs_nnz = 1`, near-empty *result*)
/// dense once the running result-density EWMA passes 0.15. A 1-nnz seed's reachability frontier is
/// genuinely tight, so it belongs on the sparse path regardless of the EWMA. Above the near-empty
/// class we **defer to the EWMA decision**: a pure input-nnz cost model misroutes BTRANs whose
/// input is modest but whose result is dense, which the EWMA routes correctly.
///
/// Gated behind `SparseLu::btran_cost_model` (default off); NOT bit-identical (re-routing changes the
/// FP reassociation of `‖ρ‖²` → DSE accept/reject → pivot order), so opt-in and math-gated.
// **STEP-2 — per-call BTRAN routing override.** Returns `true` to route the **dense** `0..m`
// sweep, `false` to take the hyper-sparse Gilbert–Peierls reachability path. `carry_dense` is the
// routing the **shipped carry** would choose for this call (the fixed `K_HYPER_BTRAN` threshold +
// FT-chain guard); this override only changes it for the **near-empty** input class.
// **The override is surgical: it only reroutes the near-empty seeds.** The measured finding is
// that the dense-route waste is the FT-chain blanket-force sweeping the unit-`e_p` DSE-validation
// BTRANs (`rhs_nnz = 1`, near-empty *result*) dense once the running result-density EWMA passes
// 0.15 — greenbea 25.3% of all BTRANs. A 1-nnz seed's reachability frontier is genuinely tight on
// the hard tier (PROVE-verified), so it belongs on the sparse path regardless of the EWMA. Above
// the near-empty class we **defer to the carry's EWMA decision** — the first STEP-2 attempt
// replaced that with a pure input-nnz cost model and regressed `25fv47` 1.37× wall (its
// genuinely-dense BTRANs have modest input nnz but ~70%-dense results; the EWMA correctly routes
// them dense, the input-nnz predictor wrongly routed them sparse). Restoring the carry decision
// above the threshold keeps `25fv47` on its correct dense routing while still cashing the greenbea
// near-empty win (broad-9 ABBA: greenbea 0.857×).
#[inline]
#[must_use]
fn btran_route_dense(rhs_nnz: usize, carry_dense: bool, m: usize) -> bool {
    if m == 0 {
        return true;
    }
    // Clause 1 — near-empty input (the unit-`e_p` class the carry blanket-forces dense): route SPARSE
    // unconditionally. This is the measured misroute and the only call class STEP-2 reroutes.
    if rhs_nnz <= K_NEAR_EMPTY_BTRAN {
        return false;
    }
    // Clause 2 — everything else: defer to the carry's exact routing (protects `25fv47`'s dense BTRANs).
    carry_dense
}

/// **STEP-1 profiling (feature `btran-profile`).** A per-call BTRAN result-density histogram
/// split by the routing decision, plus the mis-route count (the pathology: the fixed
/// `K_HYPER_BTRAN = 0.15` estimator forces a call dense even though its *actual* result is sparse
/// enough to take the cheaper reachability path). Result density `support/m` is bucketed into 20
/// bins of width 0.05. Dumped to stderr at `Drop`. Zero cost in the default build (the field, the
/// recording, and the dump are all behind `#[cfg(feature = "btran-profile")]`).
#[cfg(any(feature = "btran-profile", feature = "ftran-profile"))]
#[derive(Default)]
struct BtranProfile {
    /// density bucket [b·0.05, (b+1)·0.05) → count, for calls ROUTED SPARSE
    sparse_hist: [u64; 20],
    /// density bucket → count, for calls ROUTED DENSE
    dense_hist: [u64; 20],
    /// of the dense-routed calls, how many had actual `support/m < K_HYPER_BTRAN` (mis-routed — the
    /// reachability path would have been cheaper). This is the signal.
    misrouted_dense: u64,
    /// total BTRAN calls seen
    total: u64,
}

#[cfg(any(feature = "btran-profile", feature = "ftran-profile"))]
impl BtranProfile {
    /// `hyper_threshold` is the leg's hyper-sparse routing gate (`K_HYPER_BTRAN` for the BTRAN leg,
    /// `K_HYPER_FTRAN` for the τ-FTRAN leg) — a dense-routed call whose actual density is below it was
    /// mis-routed (the reachability path would have been cheaper; the signal).
    #[inline]
    fn record(&mut self, support: usize, m: usize, routed_dense: bool, hyper_threshold: f64) {
        self.total += 1;
        let dens = support as f64 / m as f64;
        let bucket = ((dens / 0.05) as usize).min(19);
        if routed_dense {
            self.dense_hist[bucket] += 1;
            if dens < hyper_threshold {
                self.misrouted_dense += 1;
            }
        } else {
            self.sparse_hist[bucket] += 1;
        }
    }
}

/// Dump a [`BtranProfile`] density histogram to stderr at solve end, labelled by `tag`
/// (`"btran-profile"` / `"ftran-profile"`) with the leg's hyper-sparse routing threshold `kname`/`k`.
#[cfg(any(feature = "btran-profile", feature = "ftran-profile"))]
fn dump_density_profile(tag: &str, p: &BtranProfile, kname: &str, k: f64) {
    if p.total == 0 {
        return;
    }
    let sparse_total: u64 = p.sparse_hist.iter().sum();
    let dense_total: u64 = p.dense_hist.iter().sum();
    eprintln!(
        "{tag}: total={} sparse_routed={} dense_routed={} misrouted_dense={} ({kname}={k})",
        p.total, sparse_total, dense_total, p.misrouted_dense,
    );
    eprintln!("{tag}: bucket[lo,hi) sparse_routed dense_routed");
    for b in 0..20 {
        let lo = b as f64 * 0.05;
        let hi = lo + 0.05;
        if p.sparse_hist[b] == 0 && p.dense_hist[b] == 0 {
            continue;
        }
        eprintln!(
            "{tag}: [{lo:.2},{hi:.2}) {} {}",
            p.sparse_hist[b], p.dense_hist[b]
        );
    }
}

#[cfg(any(
    feature = "btran-profile",
    feature = "ftran-profile",
    feature = "iter-profile",
    feature = "ustruct-probe"
))]
impl Drop for SparseLu {
    fn drop(&mut self) {
        // the FINAL U-factor (and L-factor) row-length distribution — the structural metric that
        // decides whether a loop-shape / constant-factor U-leg lever can bite. `u_rows[k]` is U's row k
        // off-diagonals, so its length is the count of FMAs the U-back-solve does per step.
        // Hyper-sparse 1-4-entry rows = a serial-reduction chain too short to be worth restructuring
        // (NO-GO); a long-row tail = real chain to break. Walks the stores once at solve end
        // (never the hot path); compiles out of the default build.
        #[cfg(feature = "ustruct-probe")]
        if self.factorized {
            let m = self.m;
            // Histogram buckets by row length: 0, 1, 2, 3, 4, 5-8, 9-16, 17-32, 33-64, 65+.
            const EDGES: [usize; 9] = [0, 1, 2, 3, 4, 8, 16, 32, 64];
            let bucket = |len: usize| -> usize {
                match len {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3 => 3,
                    4 => 4,
                    5..=8 => 5,
                    9..=16 => 6,
                    17..=32 => 7,
                    33..=64 => 8,
                    _ => 9,
                }
            };
            let dump = |label: &str, len_of: &dyn Fn(usize) -> usize| {
                let mut hist = [0usize; 10];
                let mut total = 0usize;
                let mut max_len = 0usize;
                for k in 0..m {
                    let len = len_of(k);
                    hist[bucket(len)] += 1;
                    total += len;
                    max_len = max_len.max(len);
                }
                let mean = total as f64 / m.max(1) as f64;
                // Render: m, nnz, mean, max, then each bucket count. Edges echo for parsing.
                eprintln!(
                    "ustruct-probe: leg={label} m={m} nnz={total} mean_rowlen={mean:.4} \
                     max_rowlen={max_len} hist_edges=[0,1,2,3,4,5-8,9-16,17-32,33-64,65+] \
                     hist=[{},{},{},{},{},{},{},{},{},{}]",
                    hist[0],
                    hist[1],
                    hist[2],
                    hist[3],
                    hist[4],
                    hist[5],
                    hist[6],
                    hist[7],
                    hist[8],
                    hist[9],
                );
                let _ = EDGES; // edges documented in the printed label
            };
            // U: row k off-diagonal count (the FMA count of the U-back-solve at step k).
            dump("U", &|k| self.u_rows.row_idx(k).len());
            // L: column k entry count (the L-leg's per-step work; the forward-solve mirror).
            dump("L", &|k| self.l_cols.row_idx(k).len());
        }
        // wide-bump patch-economics probe: the per-band bump-width histogram + the whole-solve
        // rebuild/read/staleness aggregates. One header line + one line per non-empty band; parse the
        // `key=value` fields. `rebuild_ns_per_edge` × `mean_win_nnz` is the rebuild a band's decline
        // would force; `patch_ns_per_update` is what patching it costs — their crossover is the guard.
        #[cfg(feature = "wide-bump-probe")]
        {
            let p = self.wbp.borrow();
            let reb_per_edge = if p.rebuild_nnz_u > 0 {
                p.rebuild_nanos as f64 / p.rebuild_nnz_u as f64
            } else {
                0.0
            };
            let ins_per_call = if p.class5_inserts > 0 {
                p.class5_nanos as f64 / p.class5_inserts as f64
            } else {
                0.0
            };
            eprintln!(
                "wide-bump-probe: guard_mult={} updates={} cold_updates={} store_reads={} \
                 cold_reads={} cold_read_frac={:.4} rebuild_calls={} rebuild_nanos={} \
                 rebuild_nnz_u={} rebuild_ns_per_edge={reb_per_edge:.5} \
                 insert_ns_per_call={ins_per_call:.4} band_edges=[0.1,0.2,0.333,0.5,0.75,1.0,inf]",
                self.probe_guard_mult,
                p.updates_total,
                p.cold_updates,
                p.store_reads,
                p.cold_reads,
                if p.store_reads > 0 {
                    p.cold_reads as f64 / p.store_reads as f64
                } else {
                    0.0
                },
                p.rebuild_calls,
                p.rebuild_nanos,
                p.rebuild_nnz_u,
            );
            for b in 0..WBP_NBANDS {
                if p.count[b] == 0 {
                    continue;
                }
                let mean_win = p.win_nnz[b] as f64 / p.count[b] as f64;
                let mean_bw = p.bump_width[b] as f64 / p.count[b] as f64;
                let mean_nnzu = p.nnz_u[b] as f64 / p.count[b] as f64;
                let mean_live = p.live_nnz[b] as f64 / p.count[b] as f64;
                let patch_per_upd = if p.patched[b] > 0 {
                    p.patch_nanos[b] as f64 / p.patched[b] as f64
                } else {
                    0.0
                };
                let patch_per_edge = if p.patched_win_nnz[b] > 0 {
                    p.patch_nanos[b] as f64 / p.patched_win_nnz[b] as f64
                } else {
                    0.0
                };
                let win_over_live = if mean_live > 0.0 {
                    mean_win / mean_live
                } else {
                    0.0
                };
                let count = p.count[b];
                let patched = p.patched[b];
                let inserts = p.inserts[b];
                eprintln!(
                    "wide-bump-probe: band={b} count={count} patched={patched} \
                     mean_win_nnz={mean_win:.1} mean_live_nnz={mean_live:.1} \
                     win_over_live={win_over_live:.4} mean_bump_width={mean_bw:.1} \
                     mean_arena_nnz={mean_nnzu:.1} patch_ns_per_update={patch_per_upd:.1} \
                     patch_ns_per_edge={patch_per_edge:.4} inserts={inserts}"
                );
            }
        }
        #[cfg(feature = "btran-profile")]
        dump_density_profile(
            "btran-profile",
            &self.btran_profile.borrow(),
            "K_HYPER_BTRAN",
            super::K_HYPER_BTRAN,
        );
        #[cfg(feature = "ftran-profile")]
        dump_density_profile(
            "ftran-profile",
            &self.ftran_profile.borrow(),
            "K_HYPER_FTRAN",
            super::K_HYPER_FTRAN,
        );
        // dense-LU constant-factor: the permutation scatter-back + FT-gather share of the dense
        // solve. A large share is the prize a HiGHS-style fused permutation would remove.
        #[cfg(feature = "ftran-profile")]
        {
            let dense = self.dense_solve_nanos.get();
            let scatter = self.scatter_nanos.get();
            let final_copy = self.final_copy_nanos.get();
            let seed = self.seed_nanos.get();
            if dense > 0 {
                // split the conflated `scatter_nanos` into the every-solve final copy vs the
                // eta-active gather, and size the every-solve permutation seed separately.
                eprintln!(
                    "ftran-profile: dense_solve_nanos={dense} scatter_nanos={scatter} \
                     final_copy_nanos={final_copy} seed_nanos={seed} scatter_share={:.4} \
                     final_copy_share={:.4} seed_share={:.4}",
                    scatter as f64 / dense as f64,
                    final_copy as f64 / dense as f64,
                    seed as f64 / dense as f64,
                );
                // every-solve dense-LU component shares: the arithmetic legs (L-leg + U-leg) vs the
                // FT-eta application vs the residual scatter, all over the dense-solve wall. The legs are
                // the ~85% attributed; this splits them to find a high-reach brick (or confirm the
                // arithmetic is matched-to-HiGHS with no slack and the lane's leverage is elsewhere).
                let l_leg = self.l_leg_nanos.get();
                let u_leg = self.u_leg_nanos.get();
                let ft_eta = self.ft_eta_nanos.get();
                eprintln!(
                    "ftran-profile: l_leg_nanos={l_leg} u_leg_nanos={u_leg} ft_eta_nanos={ft_eta} \
                     l_leg_share={:.4} u_leg_share={:.4} ft_eta_share={:.4}",
                    l_leg as f64 / dense as f64,
                    u_leg as f64 / dense as f64,
                    ft_eta as f64 / dense as f64,
                );
                // the lazy-rebuild maintenance tax of the colscatter U-solve (excluded from
                // u_leg_nanos above). rebuild_share over dense-solve wall + calls = how badly the
                // per-pivot rebuild swamps the scatter win → the case for a bounded FT-bump patch.
                let reb = self.uleg_rebuild_nanos.get();
                let reb_calls = self.uleg_rebuild_calls.get();
                if reb_calls > 0 {
                    eprintln!(
                        "ftran-profile: uleg_rebuild_nanos={reb} uleg_rebuild_calls={reb_calls} \
                         uleg_rebuild_share={:.4}",
                        reb as f64 / dense as f64,
                    );
                }
                // nnz(L) vs nnz(U) of the final factorization — the discriminator. If the U-leg/L-leg
                // WALL ratio tracks the nnz(U)/nnz(L) ratio, the U-leg is expensive purely because U is
                // denser (irreducible arithmetic, matched-to-HiGHS); if the wall ratio far exceeds the nnz
                // ratio, the U-leg loop has a structural inefficiency (a fusable/reorderable brick).
                let nnz_l = self.l_cols.total_nnz();
                let nnz_u = self.u_rows.total_nnz();
                eprintln!(
                    "ftran-profile: nnz_l={nnz_l} nnz_u={nnz_u} nnz_u_over_l={:.4}",
                    nnz_u as f64 / nnz_l.max(1) as f64,
                );
            }
            // τ-share sizing: the two sparse permutation scatter passes a GLOP RightSolveForTau
            // permutation-share would eliminate (BTRAN step→original un-permute + τ-FTRAN original→step
            // seed). Absolute nanos; divide by the simplex `tau_ftran_nanos` print to get the prize as a
            // share of the whole τ-FTRAN. UPPER bound (sums every BTRAN's un-permute, not just the
            // accepted pricing BTRAN that feeds dse_form_tau).
            let tau_share = self.tau_share_nanos.get();
            if tau_share > 0 {
                eprintln!("ftran-profile: tau_share_nanos={tau_share}");
            }
            // the sparse-path per-call-constant decomposition (per-leg totals; divide by
            // sp_calls for per-call). `adj_rebuild` is the lazy on-demand `u_col_adj` rebuild —
            // the suspected dominant leg (O(nnz U) + m inner-Vec churn, once per (update,
            // sparse-call) window).
            // the packed sparse kernels' per-leg split (the live hyper-sparse route under the
            // packed FT scheme; `sp_*` above is the older reach kernel's).
            if self.pk_f_calls.get() > 0 {
                eprintln!(
                    "ftran-profile: pk_ftran calls={} l_reach={} l_sort={} l_num={} eta={} stash={} \
                     u_reach={} u_sort={} u_num={} out={} l_nodes={} u_nodes={} dense_legs={}",
                    self.pk_f_calls.get(),
                    self.pk_f_l_reach.get(),
                    self.pk_f_l_sort.get(),
                    self.pk_f_l_num.get(),
                    self.pk_f_eta.get(),
                    self.pk_f_stash.get(),
                    self.pk_f_u_reach.get(),
                    self.pk_f_u_sort.get(),
                    self.pk_f_u_num.get(),
                    self.pk_f_out.get(),
                    self.pk_f_l_nodes.get(),
                    self.pk_f_u_nodes.get(),
                    self.pk_f_dense_legs.get(),
                );
            }
            if self.pk_b_calls.get() > 0 {
                eprintln!(
                    "ftran-profile: pk_btran calls={} u_reach={} u_sort={} u_num={} rho={} eta={} \
                     l_reach={} l_sort={} l_num={} out={} u_nodes={} l_nodes={} dense_legs={}",
                    self.pk_b_calls.get(),
                    self.pk_b_u_reach.get(),
                    self.pk_b_u_sort.get(),
                    self.pk_b_u_num.get(),
                    self.pk_b_rho.get(),
                    self.pk_b_eta.get(),
                    self.pk_b_l_reach.get(),
                    self.pk_b_l_sort.get(),
                    self.pk_b_l_num.get(),
                    self.pk_b_out.get(),
                    self.pk_b_u_nodes.get(),
                    self.pk_b_l_nodes.get(),
                    self.pk_b_dense_legs.get(),
                );
            }
            let spc = self.sp_calls.get();
            if spc > 0 {
                eprintln!(
                    "ftran-profile: sp_calls={spc} l_reach={} l_num={} eta={} adj_rebuilds={} \
                     adj_rebuild={} u_reach={} u_num={}",
                    self.sp_l_reach_nanos.get(),
                    self.sp_l_num_nanos.get(),
                    self.sp_eta_nanos.get(),
                    self.sp_adj_rebuilds.get(),
                    self.sp_adj_rebuild_nanos.get(),
                    self.sp_u_reach_nanos.get(),
                    self.sp_u_num_nanos.get(),
                );
            }
            eprintln!(
                "ftran-profile: sp_u_entries={} sp_u_zero_entries={} sp_u_zero_nodes={}",
                self.sp_u_entries.get(),
                self.sp_u_zero_entries.get(),
                self.sp_u_zero_nodes.get()
            );
            eprintln!(
                "ftran-profile: u_sort={} adj_live_sum={} u_nnz_sum={}",
                self.sp_u_sort_nanos.get(),
                self.st_adj_live.get(),
                self.st_u_nnz.get()
            );
            eprintln!(
                "ftran-profile: stages calls={} seeds={} after_l={} after_eta={} after_u={} numeric={} eta_count={} eta_nnz={}",
                self.st_calls.get(),
                self.st_seeds.get(),
                self.st_after_l.get(),
                self.st_after_eta.get(),
                self.st_after_u.get(),
                self.st_numeric.get(),
                self.st_eta_count.get(),
                self.st_eta_nnz.get()
            );
            eprintln!(
                "ftran-profile: walk calls={} fill_sum={} eta_sum={} u_base_nnz_last={}",
                self.st_walk_calls.get(),
                self.st_walk_fill_sum.get(),
                self.st_walk_eta_sum.get(),
                self.st_u_base_nnz.get()
            );
            eprintln!(
                "ftran-profile: sp_cancel_l={} sp_cancel_u={} sp_cancel_steps={} sp_struct_sum={} \
                 sp_numeric_sum={} sp_struct_over_bar={} sp_numeric_under_bar={}",
                self.sp_cancel_l.get(),
                self.sp_cancel_u.get(),
                self.sp_cancel_steps.get(),
                self.sp_struct_sum.get(),
                self.sp_numeric_sum.get(),
                self.sp_struct_over_bar.get(),
                self.sp_numeric_under_bar.get(),
            );
            // the per-pivot ft_update alloc share — the malloc/free a hoisted spike/gathered
            // buffer would remove (NOT the O(m) zeroing). A tiny share = the "too cheap to cash"
            // regime confirmed; a large share = the hoist could cash.
            let ft_upd = self.ft_update_nanos.get();
            let ft_alloc = self.ft_alloc_nanos.get();
            if ft_upd > 0 {
                eprintln!(
                    "ftran-profile: ft_update_nanos={ft_upd} ft_alloc_nanos={ft_alloc} \
                     ft_alloc_share={:.4}",
                    ft_alloc as f64 / ft_upd as f64,
                );
            }
        }
        // Packed-scheme by-product reuse: how often the update took the stashed spike / the
        // stashed pivotal-row partial rather than recomputing them.
        #[cfg(feature = "iter-profile")]
        if self.pk_updates.get() > 0 {
            eprintln!(
                "iter-profile: packed updates={} spike_hits={} spike_misses={} rho_hits={} \
                 rho_misses={} eta_nnz={}",
                self.pk_updates.get(),
                self.pk_spike_hits.get(),
                self.pk_spike_misses.get(),
                self.pk_rho_hits.get(),
                self.pk_rho_misses.get(),
                self.ft_etas.nnz(),
            );
        }
        // FT-update phase decomposition (nanos totals; ÷ updates for per-update).
        // `eta_idx` = prior-eta indices π-relabeled across the solve (the O(chain-nnz) tell).
        #[cfg(feature = "iter-profile")]
        {
            let upd = self.ftp_updates.get();
            if upd > 0 {
                eprintln!(
                    "iter-profile: ftp updates={upd} spike={} elim={} commit={} perm={} \
                     bumprow={} eta={} eta_idx={} adjpatch={} abover={} abover_rows={} \
                     abover_edited={} u_row_growth={} u_row_relocs={} \
                     spike_reuse_hits={} spike_reuse_misses={} shiftapp={} rotate={} \
                     spike_clear_sparse_hits={} spike_clear_zeroed={} spike_clear_would_zero={} \
                     bumpext={} bumpext_len={} inject={} inject_len={} inject_nz={} \
                     coldriven={} support_avail={} scan_sparse_hits={} \
                     adj_rebuilds={} adj_rebuild_ns={} adj_cold_entry={} adj_declines={} abover_skipped={} \
                     anchor_updates={} class3_skipped={} \
                     shift_elim_updates={} shift_elim_entries={}",
                    self.ftp_spike_nanos.get(),
                    self.ftp_elim_nanos.get(),
                    self.ftp_commit_nanos.get(),
                    self.ftp_perm_nanos.get(),
                    self.ftp_bumprow_nanos.get(),
                    self.ftp_eta_nanos.get(),
                    self.ftp_eta_idx.get(),
                    self.ftp_adjpatch_nanos.get(),
                    self.ftp_abover_nanos.get(),
                    self.ftp_abover_rows.get(),
                    self.ftp_abover_edited.get(),
                    self.u_rows.growth,
                    self.u_rows.relocations,
                    self.spike_reuse_hits.get(),
                    self.spike_reuse_misses.get(),
                    self.ftp_shiftapp_nanos.get(),
                    self.ftp_rotate_nanos.get(),
                    self.spike_clear_sparse_hits.get(),
                    self.spike_clear_zeroed.get(),
                    self.spike_clear_would_zero.get(),
                    self.ftp_bumpext_nanos.get(),
                    self.ftp_bumpext_len.get(),
                    self.ftp_inject_nanos.get(),
                    self.ftp_inject_len.get(),
                    self.ftp_inject_nz.get(),
                    self.ftp_coldriven.get(),
                    self.ftp_support_avail.get(),
                    self.ftp_scan_sparse_hits.get(),
                    self.ftp_adj_rebuilds.get(),
                    self.ftp_adj_rebuild_nanos.get(),
                    self.ftp_adj_cold_entry.get(),
                    self.ftp_adj_declines.get(),
                    self.ftp_abover_skipped.get(),
                    self.anchor_updates.get(),
                    self.ftp_class3_skipped.get(),
                    self.shift_elim_updates.get(),
                    self.shift_elim_entries.get(),
                );
            }
        }
        // INVERT phase clock: where a from-scratch LU rebuild's nanos go. `calls` is the
        // non-vacuity read (it must match `stats.refactorizes`; zero means the instrumented kernel
        // never ran); `alloc` is a strict subset of `setup + peel + bumpinit`, so the phase totals
        // sum to `invert` on their own and `alloc / invert` is the hoist's exact prize.
        // adds the pivot-search anatomy: `search_nanos` is a strict subset of `elim` (the
        // search-vs-arithmetic split), and `search_levels / search_calls` is the count-bucket levels
        // walked per bump step — the statistic that says whether the search is O(m)-shaped. Its own
        // non-vacuity read is `search_calls == steps − peeled`.
        #[cfg(feature = "iter-profile")]
        {
            let snap = factorize::invert_profile::snapshot();
            let line = snap
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!("iter-profile: invert {line}");
        }
    }
}

/// One in-progress DFS frame: a node on the stack plus a **cursor** into its child run in
/// [`Reach::child_buf`]. The cursor is what makes the traversal true `O(nnz)`: a node's child list
/// is materialized **once** (when the node is pushed) and then walked left-to-right via `cursor`,
/// rather than re-scanned from the start on every descent (the former `O(deg²)`-per-node cost).
/// The U-column adjacency as a slotted descriptor arena (the [`FlatRows`] pattern, index-only):
/// `row(s)` lists the steps `k` with `s ∈ u_rows[k]`, ascending `k`. Two maintenance modes: the
/// full two-pass rebuild (refactorize / stale fallback) and the **incremental commit patch** — five
/// bounded edge-class updates the FT commit applies so the structure stays valid across updates and
/// the per-(update, sparse-window) rebuild never runs on the hot path. Per-column `len`/`cap`
/// descriptors let a mid-list insert/remove shift within the slot (lists average 3–8 entries, so
/// shifts are trivially cheap) and grow by tail relocation, exactly like
/// [`FlatRows::append_entry`].
/// **(dual-store phase 1)**: the arena carries a parallel **value lane** — `val[i]` is
/// `U[idx[i]][s]` for the entry at arena position `i`, i.e. `row(s)`/`row_vals(s)` together are the
/// **column `s` of U** (off-diagonals; the diagonal lives in `diag[]`). One descriptor set
/// (`off`/`len`/`cap`) indexes both lanes; label rewrites (`decrement`) and descriptor moves
/// (`rotate_cols`) never touch payloads, so only insert/remove/rebuild move the value lane. The
/// solves still consume the index lane only — the value lane's consumer is phase 2.
/// **consumption-aware adjacency guard** ratio `K = NUM/DEN = 1.4`: when the column-driven delete
/// consumes `u_col_adj` every update ([`column_driven_update`](SparseLu::column_driven_update) +
/// [`column_driven_consumption_guard`](SparseLu::column_driven_consumption_guard)), patch a bump iff `window_nnz × 1.4
/// ≤ live nnz(U)`, i.e. `window_nnz × NUM ≤ live × DEN`. Patches up to `wOL ≈ 0.71` (the break-even
/// band) and declines only the near-full bumps — a wash to patch and the arena-bloat source.
/// Integer form keeps the guard exact and branch-cheap.
/// **U-column-adjacency relocation growth factor.** When an insert/append outgrows a column's arena
/// slot the list relocates to the tail and claims `ADJ_GROWTH ×` its new length — the same
/// geometric policy `U_ROW_GROWTH_DEFAULT` sets for U rows. An exact-fit-plus-one policy (`cap = n + 2`)
/// would relocate on every second insert into the same column, so `k` consecutive edges into
/// one column would cost `O(k²)` copies. Layout only: values and order untouched, bit-identical
/// results.
// One in-progress DFS frame: a node on the stack plus a **cursor** into its child run in
// [`Reach::child_buf`]. The cursor is what makes the traversal true `O(nnz)`: a node's child list
// is materialized **once** (when the node is pushed) and then walked left-to-right via `cursor`,
// rather than re-scanned from the start on every descent (the former `O(deg²)`-per-node cost).
// The U-column adjacency as a slotted descriptor arena (the [`FlatRows`] pattern,
// index-only): `row(s)` lists the steps `k` with `s ∈ u_rows[k]`, ascending `k`. Two maintenance
// modes: the full two-pass rebuild (refactorize / stale fallback) and the **incremental commit
// patch** — five bounded edge-class updates the FT commit applies so the structure stays valid
// across updates and the per-(update, sparse-window) rebuild (79–95% of the whole sparse path's
// cost before) never runs on the hot path. Per-column `len`/`cap` descriptors let a
// mid-list insert/remove shift within the slot (lists average 3–8 entries, so shifts are
// trivially cheap) and grow by tail relocation, exactly like [`FlatRows::append_entry`].
// **(dual-store phase 1)**: the arena carries a parallel **value lane** — `val[i]` is
// `U[idx[i]][s]` for the entry at arena position `i`, i.e. `row(s)`/`row_vals(s)` together are
// the **column `s` of U** (off-diagonals; the diagonal lives in `diag[]`). One descriptor
// set (`off`/`len`/`cap`) indexes both lanes; label rewrites (`decrement`) and descriptor moves
// (`rotate_cols`) never touch payloads, so only insert/remove/rebuild move the value lane. The
// solves still consume the index lane only — the value lane's consumer is phase 2.
// **consumption-aware adjacency guard** ratio `K = NUM/DEN = 1.4`: when the column-driven
// delete consumes `u_col_adj` every update ([`column_driven_update`](SparseLu::column_driven_update) +
// [`column_driven_consumption_guard`](SparseLu::column_driven_consumption_guard)), patch a bump iff
// `window_nnz × 1.4 ≤ live nnz(U)`, i.e. `window_nnz × NUM ≤ live × DEN`. Patches up to `wOL ≈ 0.71`
// (the break-even band) and declines only the near-full bumps — a wash to patch and the
// arena-bloat source. Integer form keeps the guard exact and branch-cheap; `1.4` is central in the
// probe's per-instance break-even (rebuild ns/edge ÷ patch ns/edge ∈ [1.1, 1.4] on the heavies,
// `< 1` on the small dense cells).
// **U-column-adjacency relocation growth factor.** When an insert/append outgrows a column's arena
// slot the list relocates to the tail and claims `ADJ_GROWTH ×` its new length — the geometric
// policy [`FlatRows`] took for U rows in ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry) (`U_ROW_GROWTH_DEFAULT`). The exact-fit-plus-one
// policy it replaces (`cap = n + 2`) relocated on every second insert into the same column, so `k`
// consecutive edges into one column cost `O(k²)` copies — the mechanism behind the anchored store's
// 205 ms `shiftapp` on mushroom-best's 8124-nnz spike column (measured via profiling). Layout only:
// values and order untouched, bit-identical results.
const ADJ_GROWTH: usize = 2;

const ADJ_GUARD_CONSUMPTION_NUM: usize = 7;
const ADJ_GUARD_CONSUMPTION_DEN: usize = 5;

#[derive(Default)]
struct FlatAdj {
    /// Edge targets (the steps `k`), slotted arena (relocated slots leave garbage until `clear`).
    idx: Vec<u32>,
    /// The value lane: `val[i] = U[idx[i]][s]` for the entry at position `i`.
    val: Vec<f64>,
    /// Per-column slot offset into `idx`/`val`, length `m` once built.
    off: Vec<u32>,
    /// Per-column live length (`row(s)` = `idx[off[s]..off[s] + len[s]]`).
    len: Vec<u32>,
    /// Per-column slot capacity (`cap[s] ≥ len[s]`); a fresh rebuild has `cap == len`.
    cap: Vec<u32>,
    /// Running total live edge count — the invariant `live == Σ len[s]` (= the live
    /// off-diagonal nnz of `U` when the store is valid, since the patch keeps `u_col_adj` equal to a
    /// rebuild of `u_rows`). Maintained O(1) at every `len[s]` change so the consumption-aware guard
    /// can trade on live nnz — the regime-robust denominator — without an `O(m)` `total_nnz` scan on
    /// the hot path (the arena `idx.len()` inflates with insert headroom and cannot serve). A fresh
    /// [`clear`](Self::clear)/`rebuild_u_col_adj` resets it; `decrement` leaves it unchanged.
    live: usize,
}

impl FlatAdj {
    /// The steps `k` referencing column-step `s`, ascending.
    #[inline]
    fn row(&self, s: usize) -> &[u32] {
        let off = self.off[s] as usize;
        &self.idx[off..off + self.len[s] as usize]
    }

    /// Column `s`'s values, aligned with [`row`](Self::row) (`row_vals(s)[i] = U[row(s)[i]][s]`).
    /// Consumed by the colscatter U back-solve and the debug differential gate.
    #[inline]
    fn row_vals(&self, s: usize) -> &[f64] {
        let off = self.off[s] as usize;
        &self.val[off..off + self.len[s] as usize]
    }

    /// Drop the structure (a refactorize rebuilds from scratch); retains the buffers' capacity.
    fn clear(&mut self) {
        self.idx.clear();
        self.val.clear();
        self.off.clear();
        self.len.clear();
        self.cap.clear();
        self.live = 0; // no live edges after a clear
    }

    /// Sorted-insert `(k, v)` into column `s`'s list. In place (shift the tail right) while the
    /// slot has spare capacity; otherwise relocate the list to the arena tail with one slot of
    /// headroom. `k` must not already be present. (incremental patch, base-frame:
    /// `s` is a base column, `k` a U-position row label.)
    fn insert_sorted(&mut self, s: usize, k: u32, v: f64) {
        let off = self.off[s] as usize;
        let n = self.len[s] as usize;
        let pos = self.idx[off..off + n].partition_point(|&x| x < k);
        debug_assert!(
            pos == n || self.idx[off + pos] != k,
            "duplicate adjacency edge"
        );
        if n < self.cap[s] as usize {
            self.idx.copy_within(off + pos..off + n, off + pos + 1);
            self.idx[off + pos] = k;
            self.val.copy_within(off + pos..off + n, off + pos + 1);
            self.val[off + pos] = v;
        } else {
            // Relocate to the arena tail with **geometric** headroom (`ADJ_GROWTH ×` the new
            // length — the same policy `FlatRows::append_entry` took in ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry)). The former
            // exact-fit-plus-one (`cap = n + 2`) made every second insert into the same column
            // relocate and copy the whole list: `O(k²)` copies over `k` inserts, which is exactly
            // what a dense spike column receiving thousands of class-2 edges per FT update paid
            // (mushroom-best: 205 ms of `shiftapp` on 285 updates). Values and order untouched —
            // bit-identical.
            let new_off = self.idx.len();
            let new_cap = (n + 1) * ADJ_GROWTH;
            self.idx.extend_from_within(off..off + pos);
            self.idx.push(k);
            self.idx.extend_from_within(off + pos..off + n);
            self.idx.resize(new_off + new_cap, 0); // headroom (dead until in-place inserts use it)
            self.val.extend_from_within(off..off + pos);
            self.val.push(v);
            self.val.extend_from_within(off + pos..off + n);
            self.val.resize(new_off + new_cap, 0.0);
            self.off[s] = new_off as u32;
            self.cap[s] = new_cap as u32;
        }
        self.len[s] += 1;
        self.live += 1; // one edge added
    }

    /// Remove `k` from column `s`'s list (shift the tail left; capacity retained).
    fn remove(&mut self, s: usize, k: u32) {
        let off = self.off[s] as usize;
        let n = self.len[s] as usize;
        let pos = self.idx[off..off + n].partition_point(|&x| x < k);
        debug_assert!(
            pos < n && self.idx[off + pos] == k,
            "adjacency edge not present"
        );
        self.idx.copy_within(off + pos + 1..off + n, off + pos);
        self.val.copy_within(off + pos + 1..off + n, off + pos);
        self.len[s] -= 1;
        self.live -= 1; // one edge removed
    }

    /// Rewrite the U-position row label `k` to `k − 1` in column `s`'s list. Sortedness is the
    /// caller's argument: at the FT commit every window row in `[s+1, t]` decrements together and no
    /// label `s` remains (the class-4 removals ran first), so no ordering can break.
    fn decrement(&mut self, s: usize, k: u32) {
        let off = self.off[s] as usize;
        let n = self.len[s] as usize;
        let pos = self.idx[off..off + n].partition_point(|&x| x < k);
        debug_assert!(
            pos < n && self.idx[off + pos] == k,
            "adjacency edge not present"
        );
        self.idx[off + pos] = k - 1;
    }

    /// Empty column `s`'s list (capacity retained — a successor reuses the slot).
    fn clear_col(&mut self, s: usize) {
        self.live -= self.len[s] as usize; // whole list's edges leave
        self.len[s] = 0;
    }

    // --- the ANCHORED discipline's two primitives (increment 1) ---------------------------
    //
    // Under [`SparseLu::column_driven_anchor`] a list's labels are **base row ids**, which the bump permutation
    // never moves, so the list carries no order worth maintaining: its only consumers are a scatter
    // to distinct rows and a reachability DFS whose `topo` is sorted before the numeric pass. Append
    // and swap-with-last replace the sorted insert/remove, and the whole class-3 relabel sweep
    // (`decrement` over the window's nnz) disappears because there is nothing to relabel.

    /// Append `(k, v)` at the tail of column `s`'s list — the anchored store's unordered insert.
    /// Grows in place while the slot has spare capacity, else relocates to the arena tail with one
    /// headroom slot (the same policy [`insert_sorted`](Self::insert_sorted) uses, so the arena
    /// economics are unchanged and only the ordering discipline differs).
    fn push(&mut self, s: usize, k: u32, v: f64) {
        let off = self.off[s] as usize;
        let n = self.len[s] as usize;
        debug_assert!(
            !self.idx[off..off + n].contains(&k),
            "duplicate adjacency edge"
        );
        if n < self.cap[s] as usize {
            self.idx[off + n] = k;
            self.val[off + n] = v;
        } else {
            // Geometric headroom on relocation (see `insert_sorted`): the anchored store's dense
            // spike is where the exact-fit policy went quadratic.
            let new_off = self.idx.len();
            let new_cap = (n + 1) * ADJ_GROWTH;
            self.idx.extend_from_within(off..off + n);
            self.idx.push(k);
            self.idx.resize(new_off + new_cap, 0);
            self.val.extend_from_within(off..off + n);
            self.val.push(v);
            self.val.resize(new_off + new_cap, 0.0);
            self.off[s] = new_off as u32;
            self.cap[s] = new_cap as u32;
        }
        self.len[s] += 1;
        self.live += 1;
    }

    /// Remove label `k` from column `s`'s list by moving the **last** entry into its place. Order
    /// is not preserved — that is the point: the default store's order-preserving `copy_within`
    /// exists only to keep the sorted invariant the anchored store does not have.
    // Remove label `k` from column `s`'s list by moving the **last** entry into its place. Order is
    // not preserved — that is the point: the carry's order-preserving `copy_within` exists only to
    // keep the sorted invariant the anchored store does not have.
    fn remove_swap(&mut self, s: usize, k: u32) {
        let off = self.off[s] as usize;
        let n = self.len[s] as usize;
        let Some(pos) = self.idx[off..off + n].iter().position(|&x| x == k) else {
            debug_assert!(false, "adjacency edge not present");
            return;
        };
        let last = off + n - 1;
        self.idx[off + pos] = self.idx[last];
        self.val[off + pos] = self.val[last];
        self.len[s] -= 1;
        self.live -= 1;
    }
}

/// **wide-bump patch-economics probe state** (feature `wide-bump-probe`). Every committed FT
/// update is bucketed by the ratio `window_nnz / nnz(U)` — the quantity the guard trades on —
/// and the class-3/4/1b adjacency sweep is timed per band; alongside are the whole-solve
/// rebuild/read/staleness aggregates that price the *invalidation* a decline forces. Dumped in
/// `Drop`; the whole struct + its scans compile out of a default build.
#[cfg(feature = "wide-bump-probe")]
#[derive(Default)]
struct WideBumpProbe {
    /// Committed updates whose ratio lands in each band (patched or declined).
    count: [u64; WBP_NBANDS],
    /// Σ `window_nnz` per band (the class-3 sweep edge count — the width-dependent patch term).
    win_nnz: [u64; WBP_NBANDS],
    /// Σ bump width in rows (`t − s`, the descriptor-rotation term's base frame removed).
    bump_width: [u64; WBP_NBANDS],
    /// Σ `nnz(U)` **arena** length (`idx.len()`, the guard's O(1) denominator — drifts up with
    /// insert headroom between rebuilds; ÷count = the band's mean arena length).
    nnz_u: [u64; WBP_NBANDS],
    /// Σ **live** `nnz(U)` (`u_rows.total_nnz()`, the edges a rebuild actually processes — the
    /// regime-robust denominator the bands are bucketed on; ÷count = the band's mean live nnz).
    live_nnz: [u64; WBP_NBANDS],
    /// Patched updates per band (`patch_nanos`/`patched` = per-update sweep cost).
    patched: [u64; WBP_NBANDS],
    /// Σ `window_nnz` over PATCHED updates only (`patch_nanos`/`patched_win_nnz` = per-edge cost).
    patched_win_nnz: [u64; WBP_NBANDS],
    /// Σ class-4 remove + class-3 decrement + class-1b clear nanos over patched updates in the band.
    patch_nanos: [u64; WBP_NBANDS],
    /// Σ class-2 + class-5 sorted-insert calls per band (the width-INDEPENDENT spike-inject term).
    inserts: [u64; WBP_NBANDS],
    /// Whole-solve class-5 bump-row insert nanos + call count (÷ = per-insert ns, bounds `inserts`).
    class5_nanos: u64,
    class5_inserts: u64,
    /// On-demand `rebuild_u_col_adj` calls / nanos / Σ live nnz(U) processed (the invalidation cost).
    rebuild_calls: u64,
    rebuild_nanos: u64,
    rebuild_nnz_u: u64,
    /// Store reads (colscatter U back-solve + sparse-reachability U solve) and the fraction that hit
    /// a cold store (triggered a rebuild) — the read cadence + staleness the amortization turns on.
    store_reads: u64,
    cold_reads: u64,
    /// Committed FT updates total, and those that entered with the store already invalid (the
    /// column-driven Commit B delete fell back to the row scan — the staleness window).
    updates_total: u64,
    cold_updates: u64,
}

/// ratio-band upper edges for `window_nnz / nnz(U)`. The guard patches ratio ≤ 1/3
/// (bands 0–2) and declines the rest (bands 3–6), so the economics crossover sits at a band edge.
#[cfg(feature = "wide-bump-probe")]
const WBP_BAND_EDGES: [f64; 6] = [0.1, 0.2, 1.0 / 3.0, 0.5, 0.75, 1.0];
#[cfg(feature = "wide-bump-probe")]
const WBP_NBANDS: usize = 7;
#[cfg(feature = "wide-bump-probe")]
fn wbp_band(window_nnz: usize, nnz_u: usize) -> usize {
    if nnz_u == 0 {
        return 0;
    }
    let r = window_nnz as f64 / nnz_u as f64;
    WBP_BAND_EDGES
        .iter()
        .position(|&e| r < e)
        .unwrap_or(WBP_NBANDS - 1)
}

struct Frame {
    /// The step this frame is exploring.
    node: usize,
    /// Offset of this frame's child run in [`Reach::child_buf`] (`child_buf[base..]` while it is the
    /// top frame — children are appended on push and truncated back to `base` on pop, so the top
    /// frame's run is always the buffer's tail).
    base: usize,
    /// How many of this frame's children have been consumed. The next child to consider is
    /// `child_buf[base + cursor]`.
    cursor: usize,
}

/// Workspace for the depth-first reachability used by the hyper-sparse triangular solves
/// (Gilbert–Peierls). The buffers are sized `m` once at construction and reused every solve;
/// the marker is reset in `O(touched)` (only the steps a solve actually visits), never `O(m)`.
struct Reach {
    /// `marker[k] == epoch` iff step `k` has already been pushed in the current DFS. A monotone
    /// epoch counter avoids an `O(m)` clear between solves: bumping `epoch` invalidates every old
    /// mark at once.
    marker: Vec<u32>,
    /// Current DFS epoch. Bumped at the start of each reachability pass.
    epoch: u32,
    /// Explicit DFS stack of in-progress frames so the traversal is iterative (no recursion blowup on
    /// deep factors). A node stays on the stack until all its children are explored, then moves to
    /// `topo`. Each frame carries a cursor into its child run so the child list is scanned
    /// once total, not once per descent.
    stack: Vec<Frame>,
    /// Materialized child runs for the frames currently on `stack`, laid out as contiguous tails:
    /// the top frame's children occupy `child_buf[stack.last().base..]`. Appended on push, truncated
    /// to the frame's `base` on pop — so its length never exceeds the sum of the live frames' degrees
    /// (bounded by the longest root-to-leaf path's fan-out, not the whole matrix).
    child_buf: Vec<usize>,
    /// Reachable steps the DFS found, in finish order. The numeric solve reorders them (ascending for
    /// a forward solve, descending for a back solve) — see [`SparseLu::lu_ftran_sparse`] /
    /// [`SparseLu::lu_btran_sparse`].
    topo: Vec<usize>,
    /// Two-level bitset scratch for the mark-walk emit ([`SparseLu::emit_ascending`]): `bits`
    /// holds one bit per key, `top` one bit per word of `bits`. Zero between calls — the walk
    /// clears every word it reads — and grown, never shrunk, to the largest key space seen.
    bits: Vec<u64>,
    top: Vec<u64>,
}

impl Reach {
    fn new(m: usize) -> Self {
        Self {
            marker: vec![0; m],
            epoch: 0,
            stack: Vec::new(),
            child_buf: Vec::with_capacity(m),
            topo: Vec::with_capacity(m),
            bits: vec![0; m.div_ceil(64)],
            top: vec![0; m.div_ceil(64).div_ceil(64)],
        }
    }

    /// Begin a new reachability pass: bump the epoch (invalidating all old marks) and empty the
    /// output. Handles `epoch` wraparound by re-zeroing the markers the one time it laps `u32::MAX`.
    fn begin(&mut self) {
        self.topo.clear();
        self.stack.clear();
        self.child_buf.clear();
        if self.epoch == u32::MAX {
            self.marker.iter_mut().for_each(|x| *x = 0);
            self.epoch = 0;
        }
        self.epoch += 1;
    }

    /// Whether step `k` has been visited in the current pass.
    #[inline]
    fn seen(&self, k: usize) -> bool {
        self.marker[k] == self.epoch
    }

    /// Mark step `k` visited in the current pass.
    #[inline]
    fn mark(&mut self, k: usize) {
        self.marker[k] = self.epoch;
    }
}

impl SparseLu {
    /// A factorization sized for `m` rows, in the singular/empty state — the driver must
    /// [`refactorize`](Basis::refactorize) before the first solve. For the all-logical starting
    /// basis the driver refactorizes against `−I`, which this handles like any other basis.
    ///
    /// Uses the default eta-budget backstop (`DEFAULT_ETA_BUDGET`). The driver's *residual-
    /// triggered* refactorize is the primary accuracy control; this count cap is only a worst-case
    /// ceiling on the eta chain (memory + a hard stop if the residual check somehow lags).
    ///
    /// The Markowitz pivot search runs in **capped bucketed** mode (`search_limit =
    /// Some(DEFAULT_SEARCH_LIMIT)` = 8): on dense bumps the exact search causes more fill. The
    /// **exact** bucketed mode ([`with_exact_search`](Self::with_exact_search),
    /// `lp.simplex.factorization.markowitz_limit = "exact"`) remains the oracle/debug
    /// configuration; both modes pick threshold-stable pivots — they differ only in fill-merit
    /// tie-break, never in stability.
    // The Markowitz pivot search runs in **capped bucketed** mode (`search_limit =
    // Some(DEFAULT_SEARCH_LIMIT)` = 8, the same cap HiGHS applies to its own candidate count) — promoted
    // 2026-08-20 after winning the Cruise gate 0.9401 as a same-binary ABBA: on dense bumps the
    // exact search is fill-ADVERSE (maros-r7: fill peak 219,810 exact vs 139,581 capped, wall
    // 1.49×), and the June-2026 counter-evidence (25fv47 3.6× fill explosion) died with
    // the pre-ADR-0016 (The default INVERT backend is the peel+bump kernel) bump kernel — on the flat_csc carry 25fv47 reads ~1.01–1.07× with FEWER
    // iterations. The **exact** bucketed mode ([`with_exact_search`](Self::with_exact_search),
    // `lp.simplex.factorization.markowitz_limit = "exact"`) remains the oracle/debug configuration and the A arm of any
    // re-race; both modes pick threshold-stable pivots — they differ only in fill-merit
    // tie-break, never in stability.
    #[must_use]
    pub fn new(m: usize) -> Self {
        Self::with_eta_budget(m, DEFAULT_ETA_BUDGET)
    }

    /// What a factorization built by [`new`](Self::new) runs, read by the command line so that
    /// `einheit config` prints the shipped value of each factorization setting instead of a
    /// second copy of it.
    pub(crate) fn shipped() -> FactorConfig {
        Self::new(0).config()
    }

    /// The construction-time settings this factorization runs with.
    pub(crate) fn config(&self) -> FactorConfig {
        FactorConfig {
            search_limit: self.search_limit,
            eta_budget: self.eta_budget.get(),
            hyper_ftran: self.hyper_ftran,
            hyper_btran: self.hyper_btran,
            adj_guard: (self.adj_guard_num, self.adj_guard_den),
            u_row_growth: self.u_rows.growth,
            spike_reuse: self.ft_spike_reuse,
            spike_reuse_sparse: self.ft_spike_reuse_sparse,
            spike_sparse_clear: self.ft_spike_sparse_clear,
            spike_scan_sparse: self.ft_spike_scan_sparse,
            adj_warm_on_cold: self.adj_warm_on_cold,
            abover_touched_only: self.abover_touched_only,
            column_driven_anchor: self.column_driven_anchor,
            shift_in_elimination: self.shift_in_elimination,
            invert_backend: self.kernel.name(),
            refactor_clock: self.refactor_clock_alpha.get(),
            btran_cost_model: self.btran_cost_model.get(),
            recip_pivots: self.recip_pivots.get(),
            hyper_cancel: self.hyper_cancel.get(),
            hyper_triangle: self.hyper_triangle.get(),
            mark_walk: self.solve_mark_walk.get(),
            reach_in_place: self.solve_reach_in_place.get(),
            key_order: self.solve_key_order.get(),
            invert_single_pass: self.invert_single_pass.get(),
            invert_persist: self.invert_persist.get(),
            dense_lean: self.dense_solve_lean.get(),
            invert_col_repair: self.invert_col_repair.get(),
            dse_recompute_batched: self.dse_recompute_batched.get(),
            dse_batch_tile: self.dse_batch_tile.get(),
        }
    }

    /// A factorization sized for `m` rows that runs `config`. Each setting goes through the
    /// builder or setter that owns it, so its clamps apply; `None` when `invert_backend` names no
    /// kernel.
    pub(crate) fn with_config(m: usize, config: &FactorConfig) -> Option<Self> {
        let FactorConfig {
            search_limit,
            eta_budget,
            hyper_ftran,
            hyper_btran,
            adj_guard: (adj_num, adj_den),
            u_row_growth,
            spike_reuse,
            spike_reuse_sparse,
            spike_sparse_clear,
            spike_scan_sparse,
            adj_warm_on_cold,
            abover_touched_only,
            column_driven_anchor,
            shift_in_elimination,
            invert_backend,
            refactor_clock,
            btran_cost_model,
            recip_pivots,
            hyper_cancel,
            hyper_triangle,
            mark_walk,
            reach_in_place,
            key_order,
            invert_single_pass,
            invert_persist,
            dense_lean,
            invert_col_repair,
            dse_recompute_batched,
            dse_batch_tile,
        } = *config;
        let lu = Self::new(m)
            .markowitz_cap(search_limit)
            .eta_budget(eta_budget)
            .hyper_ftran(hyper_ftran)
            .hyper_btran(hyper_btran)
            .adj_guard_ratio(adj_num, adj_den)
            .u_row_growth(u_row_growth)
            .ft_spike_reuse(spike_reuse)
            .ft_spike_reuse_sparse(spike_reuse_sparse)
            .ft_spike_sparse_clear(spike_sparse_clear)
            .ft_spike_scan_sparse(spike_scan_sparse)
            .adj_warm_on_cold(adj_warm_on_cold)
            .abover_touched_only(abover_touched_only)
            .column_driven_anchor(column_driven_anchor)
            .shift_in_elimination(shift_in_elimination)
            .invert_backend(invert_backend)?;
        lu.set_refactor_clock_alpha(refactor_clock);
        lu.set_btran_cost_model(btran_cost_model);
        lu.set_recip_pivots(recip_pivots);
        lu.set_hyper_cancel(hyper_cancel);
        lu.set_hyper_triangle(hyper_triangle);
        lu.set_solve_mark_walk(mark_walk);
        lu.set_solve_reach_in_place(reach_in_place);
        lu.set_solve_key_order(key_order);
        lu.set_invert_single_pass(invert_single_pass);
        lu.set_invert_persist(invert_persist);
        lu.set_dense_solve_lean(dense_lean);
        lu.set_invert_col_repair(invert_col_repair);
        lu.set_dse_recompute_batched(dse_recompute_batched);
        lu.set_dse_batch_tile(dse_batch_tile);
        Some(lu)
    }

    /// A factorization sized for `m` rows with an explicit eta-budget backstop `k` (the count cap
    /// at which [`needs_refactorize`](Basis::needs_refactorize) forces a rebuild regardless of the
    /// residual trigger). Primarily a testing seam: it lets a test vary the chain length and assert
    /// the optimum is unchanged across budgets. `k` is clamped to at least 1.
    #[must_use]
    pub fn with_eta_budget(m: usize, k: usize) -> Self {
        Self {
            m,
            piv_row: Vec::new(),
            piv_col: Vec::new(),
            row_step: vec![0; m],
            col_step: vec![0; m],
            l_cols: FlatRows::new(),
            u_rows: FlatRows::new(),
            diag: Vec::new(),
            u_col_adj: std::cell::RefCell::new(FlatAdj::default()),
            u_col_adj_cur: std::cell::RefCell::new(Vec::new()),
            u_col_adj_hot: std::cell::Cell::new(false),
            u_col_adj_valid: std::cell::Cell::new(false),
            u_back_column_scatter: false,
            l_col_adj: Vec::new(),
            factorized: false,
            ft_etas: FtEtaFile::new(),
            u_perm: (0..m).collect(),
            u_perm_inv: (0..m).collect(),
            ft_acc: vec![0.0; m],
            ft_spike: Vec::new(),
            ft_acc_support: Vec::new(),
            ft_shifted_meta: Vec::new(),
            ft_mults: Vec::new(),
            ft_bump_row: Vec::new(),
            ft_old_u_perm: Vec::new(),
            ft_scheme: FtScheme::Carry,
            column_driven_update: false,
            column_driven_consumption_guard: false,
            column_driven_anchor: false,
            anchor_updates: std::cell::Cell::new(0),
            ft_col_drop: Vec::new(),
            col_u_updates: std::cell::Cell::new(0),
            adj_guard_relaxed_patches: std::cell::Cell::new(0),
            #[cfg(feature = "wide-bump-probe")]
            probe_guard_mult: std::env::var("EINHEIT_UCOLADJ_GUARD_MULT")
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(3.0),
            #[cfg(feature = "wide-bump-probe")]
            wbp: std::cell::RefCell::new(WideBumpProbe::default()),
            ap_seq_rows: Vec::new(),
            ap_seq_pivots: Vec::new(),
            ap_row_pos: Vec::new(),
            ap_spike_cols: FlatRows::new(),
            ap_updates: std::cell::Cell::new(0),
            pk_cols: PackedCols::new(),
            pk_rho_arm: std::cell::Cell::new(packed::PK_NONE),
            pk_rho_seed: std::cell::Cell::new(packed::PK_NONE),
            pk_rho_hat: std::cell::RefCell::new(Vec::new()),
            pk_updates: std::cell::Cell::new(0),
            pk_col_buf: Vec::new(),
            #[cfg(feature = "iter-profile")]
            pk_spike_hits: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            pk_spike_misses: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            pk_rho_hits: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            pk_rho_misses: std::cell::Cell::new(0),
            eta_budget: std::cell::Cell::new(k.max(1)),
            drift_rebuild: std::cell::Cell::new(false),
            work_clock_rho: std::cell::Cell::new(None),
            walk_work: std::cell::Cell::new(0),
            rebuild_amortized_clock: std::cell::Cell::new(false),
            update_ticks: std::cell::Cell::new(0),
            build_ticks: std::cell::Cell::new(0),
            amortized_trips: std::cell::Cell::new(0),
            work_clock_trips: std::cell::Cell::new(0),
            work_done: std::cell::Cell::new(0),
            hyper_ftran: K_HYPER_FTRAN,
            ft_spike_reuse: true,
            spike_stash: std::cell::RefCell::new(Vec::new()),
            spike_stash_sparse: std::cell::RefCell::new(Vec::new()),
            spike_stash_is_sparse: std::cell::Cell::new(false),
            // +/ ADR 0033 (the FT update's spike path rides the support, and the sparse stash is un-refused): promoted as a pair. The stash carries the win
            // (Sprint 0.9960 alone); the clear adds the dense leg and 0.17% on Cruise.
            ft_spike_reuse_sparse: true,
            ft_spike_prev_support: std::cell::RefCell::new(Vec::new()),
            ft_spike_prev_valid: std::cell::Cell::new(false),
            ft_spike_sparse_clear: true,
            // ADR 0034 (the FT update's two remaining spike scans ride the support): Sprint 0.9967, Cruise 0.9906, both p<0.001 against their own nulls.
            ft_spike_scan_sparse: true,
            // default off until the ship-gate says otherwise.
            adj_warm_on_cold: false,
            // ADR 0035 (the above-window pass writes only the rows that change): Sprint 0.9864, Cruise 0.9881, both p<0.001 against their own nulls.
            abover_touched_only: true,
            ft_inject_buf: std::cell::RefCell::new(Vec::new()),
            // default off until the ship-gate says otherwise; the window gather is the carry.
            shift_in_elimination: false,
            ft_shift_nz: Vec::new(),
            shift_elim_updates: std::cell::Cell::new(0),
            shift_elim_entries: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            spike_clear_sparse_hits: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            spike_clear_zeroed: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            spike_clear_would_zero: std::cell::Cell::new(0),
            adj_guard_num: ADJ_GUARD_CONSUMPTION_NUM,
            adj_guard_den: ADJ_GUARD_CONSUMPTION_DEN,
            spike_stash_armed: std::cell::Cell::new(false),
            spike_stash_valid: std::cell::Cell::new(false),
            #[cfg(feature = "iter-profile")]
            spike_reuse_hits: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            spike_reuse_misses: std::cell::Cell::new(0),
            hyper_btran: K_HYPER_BTRAN,
            refactor_clock_alpha: std::cell::Cell::new(Some(DEFAULT_REFACTOR_CLOCK_ALPHA)),
            base_fill: 0,
            search_limit: Some(DEFAULT_SEARCH_LIMIT),
            pivot_threshold: std::cell::Cell::new(PIVOT_THRESHOLD),
            kernel: flat_csc::select_invert_kernel(),
            work: std::cell::RefCell::new(vec![0.0; m]),
            sparse_work: std::cell::RefCell::new(vec![0.0; m]),
            dense_solve_seeded_solves: std::cell::Cell::new(0),
            work_clean: std::cell::Cell::new(false),
            seed_work: std::cell::RefCell::new(vec![0.0; m]),
            seed_touched: std::cell::RefCell::new(Vec::new()),
            reach: std::cell::RefCell::new(Reach::new(m)),
            step_seeds_buf: std::cell::RefCell::new(Vec::new()),
            step_support_buf: std::cell::RefCell::new(Vec::new()),
            solve_support_buf: std::cell::RefCell::new(Vec::new()),
            sparse_ftran_hits: std::cell::Cell::new(0),
            sparse_btran_hits: std::cell::Cell::new(0),
            sparse_col_ftran_hits: std::cell::Cell::new(0),
            colscatter_ftran_hits: std::cell::Cell::new(0),
            col_obs_tick: std::cell::Cell::new(0),
            #[cfg(feature = "solve-fma-count")]
            fma_count: std::cell::Cell::new(0),
            ftran_density: std::cell::Cell::new(0.0),
            btran_density: std::cell::Cell::new(0.0),
            density_sampling: false,
            col_obs_feeds: std::cell::Cell::new(0),
            col_density: std::cell::Cell::new(0.0),
            #[cfg(feature = "btran-profile")]
            btran_profile: std::cell::RefCell::new(BtranProfile::default()),
            #[cfg(feature = "ftran-profile")]
            ftran_profile: std::cell::RefCell::new(BtranProfile::default()),
            #[cfg(feature = "ftran-profile")]
            dense_solve_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            scatter_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            final_copy_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            seed_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            l_leg_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            u_leg_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            uleg_rebuild_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            uleg_rebuild_calls: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            ft_eta_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            ft_update_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            ft_alloc_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_spike_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_shiftapp_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_rotate_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_elim_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_commit_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_perm_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_adjpatch_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_abover_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_abover_rows: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_abover_edited: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_bumpext_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_bumpext_len: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_inject_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_inject_len: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_inject_nz: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_coldriven: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_support_avail: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_scan_sparse_hits: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_abover_skipped: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_adj_cold_entry: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_adj_declines: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_class3_skipped: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_adj_rebuilds: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_adj_rebuild_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_bumprow_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_eta_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_eta_idx: std::cell::Cell::new(0),
            #[cfg(feature = "iter-profile")]
            ftp_updates: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            tau_share_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_calls: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_l_reach: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_l_sort: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_l_num: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_eta: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_stash: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_u_reach: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_u_sort: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_u_num: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_out: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_l_nodes: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_u_nodes: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_f_dense_legs: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_calls: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_u_reach: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_u_sort: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_u_num: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_rho: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_eta: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_l_reach: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_l_sort: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_l_num: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_out: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_u_nodes: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_l_nodes: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            pk_b_dense_legs: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_calls: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_l_reach_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_l_num_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_eta_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_adj_rebuilds: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_adj_rebuild_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_u_reach_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_u_num_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_cancel_l: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_calls: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_u_sort_nanos: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_adj_live: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_u_nnz: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_seeds: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_after_l: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_after_eta: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_after_u: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_numeric: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_eta_count: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_eta_nnz: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_u_base_nnz: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_u_fill_added: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_walk_calls: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_walk_fill_sum: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            st_walk_eta_sum: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_u_entries: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_u_zero_entries: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_u_zero_nodes: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_cancel_u: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_cancel_steps: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_struct_sum: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_numeric_sum: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_struct_over_bar: std::cell::Cell::new(0),
            #[cfg(feature = "ftran-profile")]
            sp_numeric_under_bar: std::cell::Cell::new(0),
            btran_cost_model: std::cell::Cell::new(false),
            hyper_cancel: std::cell::Cell::new(None),
            hyper_cancels: std::cell::Cell::new(0),
            hyper_triangle: std::cell::Cell::new(None),
            hyper_triangle_dense_legs: std::cell::Cell::new(0),
            // ADR 0095 (the packed sparse solves order their reached set by a mark-walk and reach
            // in place): promoted 2026-09-14 on a Tempo cross-section of 0.9855 at identical
            // pivot paths on 39/39 cells.
            solve_mark_walk: std::cell::Cell::new(true),
            solve_reach_in_place: std::cell::Cell::new(true),
            solve_key_order: std::cell::Cell::new(true),
            solve_mark_walk_emits: std::cell::Cell::new(0),
            // ADR 0096 (the inversion builds its working set in one pass and keeps it across
            // inverts): promoted 2026-09-14 on a Tempo cross-section of 0.9964 at identical pivot
            // paths on 39/39 cells.
            invert_single_pass: std::cell::Cell::new(true),
            invert_persist: std::cell::Cell::new(true),
            // ADR 0098 (the elimination's column-statistics repair walks the dirty columns'
            // adjacency): promoted 2026-09-14 on a Tempo cross-section of 0.9945 at identical
            // pivot paths on 39/39 cells.
            invert_col_repair: std::cell::Cell::new(true),
            // ADR 0099 (the dense FTRAN touches only what carries a value): promoted 2026-09-14
            // on a Tempo cross-section of 0.9889 at identical pivot paths on 39/39 cells.
            dense_solve_lean: std::cell::Cell::new(true),
            dense_solve_lean_solves: std::cell::Cell::new(0),
            l_nonempty: Vec::new(),
            recip_pivots: std::cell::Cell::new(false),
            inv_diag: std::cell::RefCell::new(Vec::new()),
            dse_recompute_batched: std::cell::Cell::new(true),
            dse_batch_block: std::cell::RefCell::new(Vec::new()),
            dse_batch_tile: std::cell::Cell::new(DSE_BATCH_LANES),
            exact_retries: 0,
        }
    }

    /// Fold a solve's observed result density into an estimator. **Asymmetric**: a denser-than-
    /// estimated result pulls the estimate halfway up immediately (one dense surprise after a
    /// refactorize should park the chained sparse path within a solve or two — the warmup was a
    /// measurable ~2% drag with a symmetric EWMA), while sparser results decay it slowly
    /// ([`K_DENSITY_DECAY`]) so one lucky solve doesn't re-engage a losing path.
    /// leg-timer boundary (feature `ftran-profile`): add `since`'s elapsed nanos to `cell`
    /// and return a fresh `Instant` for the next leg.
    #[cfg(feature = "ftran-profile")]
    fn sp_bump(cell: &std::cell::Cell<u64>, since: std::time::Instant) -> std::time::Instant {
        cell.set(cell.get() + since.elapsed().as_nanos() as u64);
        std::time::Instant::now()
    }

    #[inline]
    fn observe_density(cell: &std::cell::Cell<f64>, support: usize, m: usize) {
        let obs = support as f64 / m as f64;
        let d = cell.get();
        let next = if obs > d {
            0.5 * (d + obs)
        } else {
            K_DENSITY_DECAY * d + (1.0 - K_DENSITY_DECAY) * obs
        };
        cell.set(next);
    }

    /// Cumulative count of `ftran_sparse` calls that took the sparse reachability path (its
    /// activation observable — the FT-chain gate asserts it advances under a non-empty eta file).
    #[must_use]
    pub fn sparse_ftran_count(&self) -> u64 {
        self.sparse_ftran_hits.get()
    }

    /// Cumulative count of dense FTRAN U back-solves that took the column-scatter path — the
    /// colscatter firing counter (`> 0` only when the opt-in routed).
    // Cumulative count of dense FTRAN U back-solves that took the column-scatter arm
    // — the colscatter gate's non-vacuity observable (`> 0` only when the opt-in routed).
    #[must_use]
    pub fn colscatter_ftran_count(&self) -> u64 {
        self.colscatter_ftran_hits.get()
    }

    /// **Commit B** — cumulative count of FT updates whose above-window delete bookkeeping took
    /// the column-driven path (the non-vacuity observable: `> 0` only when `column_driven_update` is on
    /// AND the maintained store was valid at the update).
    #[must_use]
    pub fn col_u_update_count(&self) -> u64 {
        self.col_u_updates.get()
    }

    /// **Anchored column store** — cumulative count of FT updates committed under the anchored
    /// discipline (the option's firing counter: `> 0` only when `column_driven_anchor` is on).
    // **Anchored column store** — cumulative count of FT updates committed under the anchored
    // discipline (the lever's non-vacuity observable: `> 0` only when `column_driven_anchor` is on).
    #[must_use]
    pub fn anchor_update_count(&self) -> u64 {
        self.anchor_updates.get()
    }

    /// Cumulative count of `ftran_sparse_col` calls that took the sparse reachability path — the
    /// class-routing gate's non-vacuity observable (`> 0` only when the col router fired).
    #[must_use]
    pub fn sparse_col_ftran_count(&self) -> u64 {
        self.sparse_col_ftran_hits.get()
    }

    /// Cumulative count of `btran_sparse` calls that took the sparse reachability path.
    #[must_use]
    pub fn sparse_btran_count(&self) -> u64 {
        self.sparse_btran_hits.get()
    }

    /// **Cost-model seam.** Enable the per-call BTRAN sparse-vs-dense cost model in place of the
    /// fixed `K_HYPER_BTRAN` density threshold. **Default off** — the shipped path is byte-for-byte
    /// unchanged. Enabling it changes the routing decision, which can change `‖ρ‖²` → pivot order,
    /// so it is not bit-identical; this seam exists for tests — see the private `btran_route_dense`
    /// for the per-call decision.
    /// Arm (`Some(fraction)`) or disarm (`None`, the default) the hyper-sparse cancel — see the
    /// field's doc. The budget floors at 16 marked steps so a tiny `m` still gets a real attempt.
    // **STEP-2 seam.** Enable the per-call BTRAN sparse-vs-dense cost model in place of the
    // fixed `K_HYPER_BTRAN` density threshold. **Default off** — the shipped path is byte-for-byte
    // unchanged. Enabling it changes the routing decision, which can change `‖ρ‖²` → pivot order, so
    // it is NOT bit-identical and stays math-gated; this seam exists for tests and the PROVE harness
    // (and, eventually, a driver flag) — see the private `btran_route_dense` for the per-call decision.
    // Arm (`Some(fraction)`) or disarm (`None`, the carry) the hyper-sparse cancel — see the
    // field's doc. The budget floors at 16 marked steps so a tiny `m` still gets a real attempt.
    pub fn set_hyper_cancel(&self, fraction: Option<f64>) {
        self.hyper_cancel.set(fraction);
    }

    /// Arm (`Some(fraction)`) or disarm (`None`, the default) the per-triangle routing — see the
    /// field's doc.
    // Arm (`Some(fraction)`) or disarm (`None`, the carry) the per-triangle routing — see the
    // field's doc.
    pub fn set_hyper_triangle(&self, fraction: Option<f64>) {
        self.hyper_triangle.set(fraction);
    }

    /// Whether the per-triangle routing is armed, and at which fraction of `m`.
    #[must_use]
    pub fn hyper_triangle(&self) -> Option<f64> {
        self.hyper_triangle.get()
    }

    /// Arm or disarm the mark-walk ordering of the packed sparse solves' reached set — see the
    /// field's doc.
    pub fn set_solve_mark_walk(&self, on: bool) {
        self.solve_mark_walk.set(on);
    }

    /// Arm or disarm the in-place reach DFS of the packed sparse solves — see the field's doc.
    pub fn set_solve_reach_in_place(&self, on: bool) {
        self.solve_reach_in_place.set(on);
    }

    /// Arm or disarm the key-ordered solve of the packed sparse FTRAN and BTRAN — see the field's
    /// doc.
    pub fn set_solve_key_order(&self, on: bool) {
        self.solve_key_order.set(on);
    }

    /// Arm or disarm the inversion's single-pass build — see the field's doc.
    pub fn set_invert_single_pass(&self, on: bool) {
        self.invert_single_pass.set(on);
    }

    /// Arm or disarm the inversion's persistent working set — see the field's doc.
    pub fn set_invert_persist(&self, on: bool) {
        self.invert_persist.set(on);
    }

    /// Arm or disarm the elimination's column-wise statistics repair — see the field's doc.
    pub fn set_invert_col_repair(&self, on: bool) {
        self.invert_col_repair.set(on);
    }

    /// Arm or disarm the lean dense FTRAN — see the field's doc.
    pub fn set_dense_solve_lean(&self, on: bool) {
        self.dense_solve_lean.set(on);
    }

    /// Dense FTRANs the lean path ran — see [`set_dense_solve_lean`](Self::set_dense_solve_lean).
    #[must_use]
    pub fn dense_solve_lean_solves(&self) -> u64 {
        self.dense_solve_lean_solves.get()
    }

    /// Dense FTRANs the lean path seeded from a sparse right-hand side (a scatter of its
    /// nonzeros, not the `piv_row` gather) — see
    /// [`Basis::ftran_seeded`](crate::lp::basis::Basis::ftran_seeded).
    #[must_use]
    pub fn dense_solve_seeded_solves(&self) -> u64 {
        self.dense_solve_seeded_solves.get()
    }

    /// Whether the hyper-sparse cancel is armed, and at which fraction of `m`.
    #[must_use]
    pub fn hyper_cancel(&self) -> Option<f64> {
        self.hyper_cancel.get()
    }

    /// Arm or disarm the reciprocal pivots (`recip_pivots`). Arming refreshes `inv_diag` from
    /// the current factor, so it may be called before or after the first `refactorize`.
    pub fn set_recip_pivots(&self, on: bool) {
        self.recip_pivots.set(on);
        if on {
            self.refresh_inv_diag();
        }
    }

    /// Whether the reciprocal pivots are armed.
    #[must_use]
    pub fn recip_pivots(&self) -> bool {
        self.recip_pivots.get()
    }

    /// Rebuild `inv_diag` from `diag` (a no-op while the reciprocal pivots are disarmed).
    pub(super) fn refresh_inv_diag(&self) {
        if !self.recip_pivots.get() {
            return;
        }
        let mut inv = self.inv_diag.borrow_mut();
        inv.clear();
        inv.extend(self.diag.iter().map(|&d| 1.0 / d));
    }

    /// The cancel budget in marked steps for the current `m` (`usize::MAX` when disarmed).
    #[inline]
    pub(super) fn cancel_budget(&self) -> usize {
        match self.hyper_cancel.get() {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            Some(f) => ((f * self.m as f64) as usize).max(16),
            None => usize::MAX,
        }
    }

    pub fn set_btran_cost_model(&self, on: bool) {
        self.btran_cost_model.set(on);
    }

    /// Whether the BTRAN cost-model routing is currently enabled (default `false`).
    #[must_use]
    pub fn btran_cost_model_enabled(&self) -> bool {
        self.btran_cost_model.get()
    }

    /// The threshold-pivoting tolerance the next from-scratch factorization will use (0.1 until
    /// escalated — see [`escalate_pivot_threshold`](Self::escalate_pivot_threshold)).
    #[must_use]
    pub fn pivot_threshold(&self) -> f64 {
        self.pivot_threshold.get()
    }

    /// **Escalate the threshold-pivoting tolerance on numerical trouble** (HiGHS
    /// its reinvert-on-numerical-trouble rule): `τ ← min(τ · PIVOT_THRESHOLD_CHANGE_FACTOR,
    /// PIVOT_THRESHOLD_MAX)`. Returns the new value; a no-op (returning the current value) once at
    /// the cap. Called by the driver when its α cross-check fires within a few updates of a
    /// rebuild — the factor itself is unstable, so the next one is built more conservatively.
    /// One-way within a solve.
    pub fn escalate_pivot_threshold(&self) -> f64 {
        let cur = self.pivot_threshold.get();
        let next = (cur * PIVOT_THRESHOLD_CHANGE_FACTOR).min(PIVOT_THRESHOLD_MAX);
        self.pivot_threshold.set(next);
        next
    }

    /// **seam.** Route the DSE-weight recompute through the blocked `btran_row_norms_batched`
    /// kernel instead of `m` per-row BTRANs. The blocked pass reassociates each RHS's `‖ρ‖²` (≤1
    /// ulp), so it is not bit-identical, but it reaches the same optimum.
    // **seam.** Route the DSE-weight recompute through the blocked
    // `btran_row_norms_batched` kernel instead of `m` per-row
    // BTRANs. **Default off** — the shipped per-row path is unchanged. The blocked pass reassociates
    // each RHS's `‖ρ‖²` (≤1 ulp) → NOT bit-identical; stays same-optimum-gated + Sprint-ABBA'd.
    pub fn set_dse_recompute_batched(&self, on: bool) {
        self.dse_recompute_batched.set(on);
    }

    /// Whether the batched DSE-recompute routing is currently enabled (default `false`).
    #[must_use]
    pub fn dse_recompute_batched_enabled(&self) -> bool {
        self.dse_recompute_batched.get()
    }

    /// **sizing knob.** Set the batched-recompute tile width (unit-RHS lanes per blocked pass).
    /// Dispatched to a const-generic kernel over {4, 8, 16, 32, 64}; any other value falls back to
    /// the compiled default (`DSE_BATCH_LANES`). Pure performance — the answer is tile-width-invariant.
    pub fn set_dse_batch_tile(&self, lanes: usize) {
        self.dse_batch_tile.set(lanes);
    }

    /// Live nonzeros in the **base** triangular factors `L` and `U` of the current factorization
    /// (`nnz(L) + nnz(U)`, the L unit diagonal implicit and so uncounted). This is the **fill**
    /// metric for characterizing the LU ordering: a sparser reduced matrix (e.g. presolve-on
    /// `ganges`) can still produce denser factors when the Markowitz order mishandles a dense row,
    /// and that fill is what the per-pivot solve cost tracks.
    /// Excludes the Forrest-Tomlin update's eta file (a separate update structure) — this is the
    /// fill the *ordering* controls. Read-only `O(m)`; never on a solve hot path.
    #[must_use]
    pub fn base_lu_nnz(&self) -> usize {
        self.l_cols.total_nnz() + self.u_rows.total_nnz()
    }

    /// **measurement: the level-schedule DEPTH of `L`** — the longest path in the dependency
    /// DAG that the BTRAN's back-`Lᵀ` solve walks.
    ///
    /// That solve runs `for k in (0..m).rev()`, a **total order the mathematics does not require**:
    /// `out[k]` depends only on `out[step]` for `step ∈ l_cols[k]` (all `step > k`), not on every
    /// later row. This returns the depth of that DAG, which is what actually bounds the solve's
    /// critical path.
    ///
    /// The reading:
    /// - `depth ≈ m` — the chain is genuinely serial; the loop's order is forced and there is no
    ///   parallelism to recover.
    /// - `depth ≪ m` — the serial loop leaves up to `m / depth` unexploited. That ratio is an
    ///   **upper bound on the mechanism**, not on solve time: a wavefront pays scheduling overhead
    ///   and loses locality, and the measured per-row cost is already ~one dependent miss latency.
    ///
    /// Read-only `O(nnz(L))`; tooling only, never on a solve path.
    // - `depth ≪ m` — the serial loop leaves up to `m / depth` unexploited. That ratio is an
    //   **upper bound on the mechanism**, not on wall: a wavefront pays scheduling overhead and
    //   loses locality, and the measured per-row cost is already ~one dependent miss latency.
    #[must_use]
    pub fn l_level_depth(&self) -> usize {
        let m = self.m;
        if m == 0 {
            return 0;
        }
        let mut level = vec![0u32; m];
        // Descending is the solve's own order, so every `step > k` is already levelled when `k` is
        // reached — one pass, no worklist.
        for k in (0..m).rev() {
            let (ix, _) = self.l_cols.row(k);
            let mut best = 0u32;
            for &step in ix {
                best = best.max(level[step as usize] + 1);
            }
            level[k] = best;
        }
        level.iter().copied().max().unwrap_or(0) as usize + 1
    }

    /// **FMA-count probe (feature `solve-fma-count`).** Read the running solve-FMA counter.
    /// Measurement tooling for `basis_probe`; compiles out of a default release build.
    #[cfg(feature = "solve-fma-count")]
    #[must_use]
    pub fn fma_count(&self) -> u64 {
        self.fma_count.get()
    }

    /// **FMA-count probe (feature `solve-fma-count`).** Zero the solve-FMA counter (call before a
    /// solve, then read [`fma_count`](Self::fma_count) after to get that solve's FMA count).
    #[cfg(feature = "solve-fma-count")]
    pub fn reset_fma_count(&self) {
        self.fma_count.set(0);
    }

    /// **FMA-count probe.** Add `n` multiply-adds to the running counter (one per solve inner
    /// `acc -= val·x`). Called once per outer step with the step's inner-loop length.
    #[cfg(feature = "solve-fma-count")]
    #[inline]
    fn bump_fma(&self, n: usize) {
        self.fma_count.set(self.fma_count.get() + n as u64);
    }

    /// STEP-2 conditioning canary (debug-assertions only). Recomputes the dense `O(m)` BTRAN of
    /// `rhs` and asserts the just-produced sparse result `out` matches it on the two-property
    /// `sparse_equivalence` contract: (1) every genuine dense nonzero (`|v| > 1e-10`) is carried in
    /// `out.index`, and (2) `‖sparse − dense‖∞ ≤ 1e-9·(1 + ‖dense‖∞)`. A trip here is a real bug
    /// (the reroute lost a row or drifted past round-off), not benign nondeterminism — STOP, don't
    /// ship. Cheap to leave in: PROVE-only, and only when the cost model is enabled.
    #[cfg(debug_assertions)]
    fn assert_sparse_btran_matches_dense(
        &self,
        rhs: &super::SparseVec,
        out: &super::SparseVec,
        m: usize,
    ) {
        let mut dense = vec![0.0f64; m];
        self.btran(&rhs.values, &mut dense);
        let dense_inf = dense.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
        let tol = 1e-9 * (1.0 + dense_inf);
        // (1) no genuine dense nonzero is missing from the sparse support.
        for (i, &v) in dense.iter().enumerate() {
            if v.abs() > 1e-10 {
                debug_assert!(
                    out.index.iter().any(|&j| j as usize == i),
                    "STEP-2 canary: dense nonzero at row {i} (={v:e}) missing from sparse BTRAN \
                     support — the reroute dropped a row"
                );
            }
        }
        // (2) scale-relative value agreement on the sparse support (a different topological sum order
        // is expected; >1e-9 drift is not). `out.values` is full-length `m`, authoritative at the
        // `index` positions — index it by the row, not by the support slot.
        for &row in &out.index {
            let row = row as usize;
            let diff = (out.values[row] - dense[row]).abs();
            debug_assert!(
                diff <= tol,
                "STEP-2 canary: sparse BTRAN row {row} = {} diverged from dense {} by {diff:e} \
                 (tol {tol:e}) — conditioning drift, not benign reassociation",
                out.values[row],
                dense[row]
            );
        }
    }

    /// A factorization with an explicit Markowitz candidate cap: accept the best threshold-stable
    /// pivot once `limit` candidate columns/rows have been examined (a
    /// Markowitz candidate limit, as in HiGHS). [`new`](Self::new) runs this capped search at
    /// `DEFAULT_SEARCH_LIMIT` = 8 (the shipped default since 2026-08-20); this seam sets an
    /// explicit non-default cap for measurement. `limit` is clamped to at least 1.
    #[must_use]
    pub fn with_search_limit(m: usize, limit: usize) -> Self {
        let mut lu = Self::new(m);
        lu.search_limit = Some(limit.max(1));
        lu
    }

    /// A factorization with the **exact** bucketed Markowitz search — provably the same pivot an
    /// exhaustive sweep picks under the pinned `(score, row, col)` tie-break, certified in debug
    /// builds by the per-step exhaustive-argmin assert (`assert_exact_pick`, exact-mode-only per
    /// the sign-off: under a cap the pick legitimately differs from the global argmin). The
    /// oracle/debug configuration; the capped default deviates from it only in fill-merit
    /// tie-break among equally threshold-stable pivots, never in stability.
    #[must_use]
    pub fn with_exact_search(m: usize) -> Self {
        let mut lu = Self::new(m);
        lu.search_limit = None;
        lu
    }

    /// Set the Markowitz candidate cap on an **already-constructed** factorization, so the search
    /// mode can be varied independently of whatever else construction fixed (an eta budget, say).
    /// `None` is the exact bucketed search; `Some(l)` caps at `l.max(1)` candidates.
    ///
    /// The two associated constructors above each pin one axis at `new`-time, which makes the
    /// eta-budget × search-mode cross-product unbuildable — exactly the matrix the re-gate has
    /// to walk to tell a cap defect apart from an FP-stream lottery. Chainable so a caller reads as
    /// one expression: `SparseLu::with_eta_budget(m, k).markowitz_cap(Some(8))`.
    #[must_use]
    pub fn markowitz_cap(mut self, limit: Option<usize>) -> Self {
        self.search_limit = limit.map(|l| l.max(1));
        self
    }

    /// **Chainable eta-budget override**, the second constructible axis (mirrors
    /// [`markowitz_cap`](Self::markowitz_cap) so eta-budget × search-mode stays a buildable
    /// cross-product). The eta budget trades refactorize cost against basis drift; measured
    /// only the UPWARD direction (200→500, a 29.6% loss) and the floor below 200 was never asked —
    /// while and have since made refactorizes materially cheaper, moving the optimum
    /// down. `k` is clamped to ≥ 1 exactly as construction does.
    #[must_use]
    pub fn eta_budget(self, k: usize) -> Self {
        self.eta_budget.set(k.max(1));
        self
    }

    /// **Chainable hyper-sparse FTRAN routing threshold** (compiled default `K_HYPER_FTRAN`, 0.10).
    /// Clamped to `[0, 1]`: `0` forces every FTRAN dense, `1` offers the reachability path to every
    /// call. See the field docs for why this is a seam rather than a settled constant.
    pub fn hyper_ftran(mut self, density: f64) -> Self {
        self.hyper_ftran = density.clamp(0.0, 1.0);
        self
    }

    /// **Chainable hyper-sparse BTRAN routing threshold** (compiled default `K_HYPER_BTRAN`, 0.15).
    /// Same clamp and the same reasoning as [`hyper_ftran`](Self::hyper_ftran).
    pub fn hyper_btran(mut self, density: f64) -> Self {
        self.hyper_btran = density.clamp(0.0, 1.0);
        self
    }

    /// **Chainable consumption-guard ratio** (default `7/5`, K = 1.4). Lower `num` patches
    /// the adjacency more aggressively, so fewer commits invalidate the store and fewer later
    /// updates fall back to the `abover` scan; higher `num` declines more. Both clamped to `≥ 1`.
    #[must_use]
    pub fn adj_guard_ratio(mut self, num: usize, den: usize) -> Self {
        self.adj_guard_num = num.max(1);
        self.adj_guard_den = den.max(1);
        self
    }

    /// **Chainable support-only spike clear** (default `false`). Zero exactly the previous
    /// support instead of the whole `m`-length pooled buffer. Bit-identical: the buffer ends up in
    /// the same state either way, only the number of stores differs. Pair it with
    /// [`ft_spike_reuse_sparse`](Self::ft_spike_reuse_sparse) — the refused-alone verdict
    /// named this clear as the missing half.
    #[must_use]
    pub fn ft_spike_sparse_clear(mut self, on: bool) -> Self {
        self.ft_spike_sparse_clear = on;
        self
    }

    /// **Chainable touched-only above-window pass** (default `true` since ADR 0035 (the above-window pass writes only the rows that change)). Skip the row rewrite
    /// on above-window rows that neither hold the leaving column nor gain a spike entry — 97%+ of
    /// them. Bit-identical.
    #[must_use]
    pub fn abover_touched_only(mut self, on: bool) -> Self {
        self.abover_touched_only = on;
        self
    }

    /// **Chainable warm-on-cold adjacency rebuild** (default `false`). Rebuild `u_col_adj`
    /// at FT-update entry when it is stale, so the column-driven above-window path is taken instead
    /// of the row-driven rewrite of every above-window row. Inert unless `column_driven_update` is on —
    /// that path is its only consumer.
    #[must_use]
    pub fn adj_warm_on_cold(mut self, on: bool) -> Self {
        self.adj_warm_on_cold = on;
        self
    }

    /// **Chainable anchored column store** (default `false`) — see [`column_driven_anchor`](Self::column_driven_anchor).
    /// Bit-identical when on; the sorted U-position store stays the default.
    // **Chainable anchored column store** (default `false`) — see [`column_driven_anchor`](Self::column_driven_anchor).
    // Bit-identical when on; the incumbent sorted U-position store stays the carry.
    #[must_use]
    pub fn column_driven_anchor(mut self, on: bool) -> Self {
        self.column_driven_anchor = on;
        self
    }

    /// **Chainable shifted-row append off elim's walk** (default `false`). The elimination already
    /// visits every U-position in the bump window and already loads the spike entry there; this
    /// makes the append pass read that result instead of gathering the window a second time.
    /// Bit-identical: elim collects in ascending U-position, which is the default append order.
    // **Chainable shifted-row append off elim's walk** (default `false`). The elimination
    // already visits every U-position in the bump window and already loads the spike entry there;
    // this makes the append pass read that result instead of gathering the window a second time.
    // Bit-identical: elim collects in ascending U-position, which is the carry's append order.
    #[must_use]
    pub fn shift_in_elimination(mut self, on: bool) -> Self {
        self.shift_in_elimination = on;
        self
    }

    /// Cumulative FT updates whose shifted-row append read elim's list — the non-vacuity
    /// observable, present in a default release build.
    #[must_use]
    pub fn shift_elim_update_count(&self) -> u64 {
        self.shift_elim_updates.get()
    }

    /// Cumulative shifted-row spike nonzeros appended off elim's list — the coverage half of
    /// the non-vacuity pair: `> 0` proves the bump windows carried entries to append.
    #[must_use]
    pub fn shift_elim_entry_count(&self) -> u64 {
        self.shift_elim_entries.get()
    }

    /// **Chainable support-driven spike scans** (default `true` since
    /// ADR 0034 (the FT update's two remaining spike scans ride the support)). Replaces the
    /// update's two remaining `O(m)` gathers over `spike[u_perm[·]]` — the bump-extent scan and the
    /// column-driven injection — with a walk of the spike's own support. Bit-identical: the
    /// injection's pairs are sorted back into ascending U-position, so both `u_rows` and the
    /// class-2 adjacency inserts see the same sequence. Inert unless the sparse spike stash armed
    /// the support.
    // **Chainable support-driven spike scans** (default `true` since ADR 0034 (the FT update's two remaining spike scans ride the support)). Replaces the update's two
    // remaining `O(m)` gathers over `spike[u_perm[·]]` — the bump-extent scan and the column-driven
    // injection — with a walk of the spike's own support. Bit-identical: the injection's pairs are
    // sorted back into ascending U-position, so both `u_rows` and the class-2 adjacency inserts see
    // the carry's exact sequence. Inert unless the sparse spike stash armed the support.
    #[must_use]
    pub fn ft_spike_scan_sparse(mut self, on: bool) -> Self {
        self.ft_spike_scan_sparse = on;
        self
    }

    /// **Chainable sparse-route spike stash** (default `false`).
    // **Chainable sparse-route spike stash** (default `false`, refused at Sprint 1.0073).
    #[must_use]
    pub fn ft_spike_reuse_sparse(mut self, on: bool) -> Self {
        self.ft_spike_reuse_sparse = on;
        self
    }

    /// **Chainable FT-update spike reuse** (default `true` since ADR 0030 (the FT update reuses the entering FTRAN's intermediate instead of recomputing it)).
    ///
    /// The FT update needs `R^-1 L^-1 P a_q`. The entering FTRAN computes exactly that vector on
    /// its way to `B^-1 a_q` and then discards it, so without this option the update pays the L
    /// solve and the eta pass twice per pivot — plus an `O(m)` zeroing to stage the second one.
    /// With this on, the dense entering FTRAN stashes its pre-U intermediate and the update swaps
    /// it in.
    ///
    /// Not a shape change: the same vector by the same arithmetic in the same order (both walk `L`
    /// ascending and the etas in file order). Only the sparse-routed entering solves still
    /// recompute, and they fall back safely.
    // The FT update needs `R^-1 L^-1 P a_q`. The entering FTRAN computes exactly that vector on
    // its way to `B^-1 a_q` and then discards it, so the carry pays the L solve and the eta pass
    // twice per pivot — plus an `O(m)` zeroing to stage the second one. With this on, the dense
    // entering FTRAN stashes its pre-U intermediate and the update swaps it in.
    #[must_use]
    pub fn ft_spike_reuse(mut self, on: bool) -> Self {
        self.ft_spike_reuse = on;
        self
    }

    /// **Chainable U-row relocation growth factor** (default `2`, the `U_ROW_GROWTH_DEFAULT`
    /// constant).
    ///
    /// When an FT update grows a `U` row past its arena slot, the row relocates to the arena tail.
    /// At `1` it claims an exact fit, so it is full again immediately and the *next* append
    /// relocates too — every append copies the whole row, and the arena accrues `O(k^2)` garbage
    /// over `k` appends. At `>= 2` the row claims geometric headroom: relocations drop to
    /// `O(log k)` and both the copying and the garbage go linear. HiGHS reserves and doubles the
    /// same way, and its factor update measures 11-42x cheaper than our `pivot_ftupd` per call.
    ///
    /// Purely a layout choice — entry values and order are untouched, so every setting is
    /// bit-identical in results. Clamped to `[1, 8]`.
    // **Chainable U-row relocation growth factor** (default `2`, the
    // `U_ROW_GROWTH_DEFAULT` constant — the shipped carry since ADR 0031 (U-row growth 2 and the sparse BFRT flip route become the carry)).
    //
    // Purely a layout choice — entry values and order are untouched, so every setting is
    // bit-identical in results. Clamped to `[1, 8]`; `1` leaves the carry byte-for-byte.
    #[must_use]
    pub fn u_row_growth(mut self, factor: u32) -> Self {
        self.u_rows.growth = factor.clamp(1, 8);
        self
    }

    /// **Chainable synthetic-clock refactorize trigger override** (the compiled default is
    /// `α = 2` since ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default)): refactorize when the accumulated eta-file multiplier nnz exceeds
    /// `α × base_fill` (the fill cached at the last rebuild). Work units, not wall clocks:
    /// deterministic, O(1) per pivot. The count budget ([`eta_budget`](Self::eta_budget)) and the
    /// residual trigger stay as the safety layers. `α` must be positive and finite (clamped
    /// defensively); [`refactor_clock_off`](Self::refactor_clock_off) disarms entirely.
    #[must_use]
    pub fn refactor_clock(self, alpha: f64) -> Self {
        self.set_refactor_clock_alpha(Some(alpha));
        self
    }

    /// **Disarm the synthetic clock** — refactorize on the count budget and the residual trigger
    /// only, as before
    /// ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default). Now that the
    /// clock is the default, this is the only way to reach that behaviour.
    // **Disarm the synthetic clock** — the count-budget-only pre-carry, the A arm of
    // everything measured before ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default) (gate wiring: the only way to reach that arm now that
    // the clock is the default — the `--no-*`-family rule).
    #[must_use]
    pub fn refactor_clock_off(self) -> Self {
        self.set_refactor_clock_alpha(None);
        self
    }

    /// Set the synthetic clock's α through `&self` — the one write site both the chainable
    /// builders and the [`Basis::set_refactor_clock_hint`](crate::lp::basis::Basis::set_refactor_clock_hint)
    /// routing seam go through, so the positivity clamp cannot be bypassed by one of them.
    pub(crate) fn set_refactor_clock_alpha(&self, alpha: Option<f64>) {
        self.refactor_clock_alpha
            .set(alpha.map(|a| a.max(f64::MIN_POSITIVE)));
    }

    /// **Chainable explicit INVERT-backend selection**, bypassing the process-wide
    /// `EINHEIT_FACTORIZE` selector (a measurement/test seam beside
    /// [`markowitz_cap`](Self::markowitz_cap)/[`eta_budget`](Self::eta_budget)). The env selector
    /// is read **once per process** (`OnceLock`), so a harness that wants to find a basis under the
    /// default kernel and then time another kernel at that same basis cannot express both through
    /// the env; this combinator pins the kernel per instance. `name` speaks the selector's
    /// vocabulary (`markowitz` / `flat_csc` / `bump`, ASCII-case-insensitive); `None` on an unknown
    /// name so a typo fails loudly instead of silently running the default.
    // **Chainable explicit INVERT-backend selection**, bypassing the process-wide
    // `EINHEIT_FACTORIZE` selector (a measurement/test seam beside
    // [`markowitz_cap`](Self::markowitz_cap)/[`eta_budget`](Self::eta_budget)). The env selector
    // is read **once per process** (`OnceLock`), so a harness that wants the matched-basis
    // discipline — find the basis under the shipped carry, then time a challenger kernel at that
    // SAME basis — cannot express both arms through the env; this combinator pins the kernel per
    // instance. `name` speaks the selector's vocabulary (`markowitz` / `flat_csc` / `bump`,
    // ASCII-case-insensitive); `None` on an unknown name so a typo fails loudly instead of
    // silently timing the carry.
    #[must_use]
    pub fn invert_backend(mut self, name: &str) -> Option<Self> {
        self.kernel = flat_csc::kernel_by_name(name)?;
        Some(self)
    }

    /// The selector name of the INVERT backend this instance carries (`markowitz` / `flat_csc` /
    /// `bump`) — what a test reads to assert that an instance really holds the kernel it asked for,
    /// and that the no-flag default is still the default. Cold reflection; never on a solve path.
    // The selector name of the INVERT backend this instance carries (`markowitz` / `flat_csc` /
    // `bump`) — the two-arm certs' non-vacuity observable: a gate asserts the arm it built really
    // holds the kernel it asked for (and that the no-flag default is still the carry, the
    // default-pinning arm). Cold reflection; never on a solve path.
    #[must_use]
    pub fn invert_backend_name(&self) -> &'static str {
        self.kernel.name()
    }

    /// **Chainable FT-update scheme selection** by name (`carry` / `append`,
    /// ASCII-case-insensitive; `None` on an unknown name so a typo fails loudly instead of silently
    /// running the default — the [`invert_backend`](Self::invert_backend) discipline). The scheme
    /// is fixed at construction: it swaps the per-pivot update kernel and the four solves' U legs
    /// together, so it cannot be switched mid-solve.
    // **Chainable FT-update scheme selection** by name (`carry` / `append`,
    // ASCII-case-insensitive; `None` on an unknown name so a typo fails loudly instead of
    // silently timing the carry — the [`invert_backend`](Self::invert_backend) discipline).
    // The scheme is fixed at construction: it swaps the per-pivot update kernel AND the four
    // solves' U legs together (a whole-configuration race arm, ADR 0009 (Racing an approach: the build-gate vs the ship-gate)), so mid-solve switching
    // is not a thing.
    #[must_use]
    pub fn ft_scheme_by_name(mut self, name: &str) -> Option<Self> {
        self.ft_scheme = if name.eq_ignore_ascii_case("carry") {
            FtScheme::Carry
        } else if name.eq_ignore_ascii_case("append") {
            FtScheme::Append
        } else if name.eq_ignore_ascii_case("packed") {
            FtScheme::Packed
        } else {
            return None;
        };
        Some(self)
    }

    /// The selector name of the FT-update scheme this instance runs (`carry` / `append` /
    /// `packed`) — the scheme gate's default-pinning observable (the no-flag default must read
    /// `carry`). Cold; never on a solve path.
    #[must_use]
    pub fn ft_scheme_name(&self) -> &'static str {
        match self.ft_scheme {
            FtScheme::Carry => "carry",
            FtScheme::Append => "append",
            FtScheme::Packed => "packed",
        }
    }

    /// Cumulative count of committed **packed-scheme** updates — the packed gate's
    /// non-vacuity observable: `> 0` only when the packed scheme actually took an update.
    #[must_use]
    pub fn packed_update_count(&self) -> u64 {
        self.pk_updates.get()
    }

    /// Cumulative count of committed **append-scheme** updates — the scheme's firing counter: `> 0`
    /// only when the append scheme actually took an update (the default scheme never bumps it).
    // Cumulative count of committed **append-scheme** updates — the scheme gate's
    // non-vacuity observable: `> 0` only when the append scheme actually took an update
    // (the carry never bumps it), the guard-only counter shape.
    #[must_use]
    pub fn append_update_count(&self) -> u64 {
        self.ap_updates.get()
    }

    /// Count of exact-retries: capped-mode factorizations that reported singular and were
    /// recovered by re-factoring with exact Markowitz (a false singular from the cap's pivot order).
    /// Always `0` in exact mode. A test can assert this advances on the 25fv47-cap8 repro.
    #[must_use]
    pub fn exact_retries(&self) -> u32 {
        self.exact_retries
    }
}

#[cfg(test)]
mod btran_cost_model_tests {
    //! Unit tests for the surgical BTRAN routing override [`btran_route_dense`]. The contract: a
    //! **near-empty** input (`rhs_nnz ≤ K_NEAR_EMPTY_BTRAN`, the unit-`e_p` class the EWMA would
    //! blanket-force dense) is rerouted SPARSE unconditionally; **every other call defers to the
    //! EWMA decision** (`carry_dense`) so a genuinely-dense BTRAN stays on its dense routing. The
    //! crux test is `near_empty_seed_routes_sparse_regardless_of_carry`: the misrouted seed flips
    //! to sparse even when the EWMA says dense; `dense_call_defers_to_carry` is its guard — a
    //! non-near-empty call is routed exactly as the EWMA would route it.
    // STEP-2 — unit tests for the surgical BTRAN routing override [`btran_route_dense`]. The
    // contract: a **near-empty** input (`rhs_nnz ≤ K_NEAR_EMPTY_BTRAN`, the unit-`e_p` class the carry
    // blanket-forces dense) is rerouted SPARSE unconditionally; **every other call defers to the
    // carry's decision** (`carry_dense`) so the genuinely-dense regime — `25fv47`'s ~70%-dense BTRANs
    // — stays on its correct dense routing. The crux test is
    // `near_empty_seed_routes_sparse_regardless_of_carry`: the misrouted seed flips to sparse even
    // when the carry says dense; `dense_call_defers_to_carry` is its guard — a non-near-empty call is
    // routed exactly as the carry would.
    use super::{K_NEAR_EMPTY_BTRAN, btran_route_dense};

    #[test]
    fn empty_basis_routes_dense() {
        // m == 0: nothing to solve, the dense branch returns immediately. Never index an empty LU.
        assert!(btran_route_dense(0, false, 0));
    }

    #[test]
    fn near_empty_seed_routes_sparse_regardless_of_carry() {
        // THE STEP-2 FIX: a near-empty unit-`e_p` seed (rhs_nnz = K_NEAR_EMPTY_BTRAN) takes the SPARSE
        // path even when the carry would route it DENSE (the FT-chain blanket-force the profile
        // caught — greenbea 25.3% of all BTRANs). The override flips exactly this class.
        assert!(!btran_route_dense(K_NEAR_EMPTY_BTRAN, true, 2400));
        // ...and of course also when the carry already agrees on sparse.
        assert!(!btran_route_dense(K_NEAR_EMPTY_BTRAN, false, 2400));
    }

    #[test]
    fn dense_call_defers_to_carry() {
        // THE 25fv47 GUARD: a NON-near-empty input is routed EXACTLY as the carry would — the override
        // never touches it. So a genuinely-dense BTRAN the carry routes dense STAYS dense (this is what
        // the first STEP-2 cut got wrong, regressing 25fv47 1.37× by routing these sparse).
        let nnz = K_NEAR_EMPTY_BTRAN + 1;
        assert!(btran_route_dense(nnz, true, 2400)); // carry dense → stays dense
        assert!(!btran_route_dense(nnz, false, 2400)); // carry sparse → stays sparse
    }

    #[test]
    fn override_only_widens_never_narrows() {
        // The override must never route MORE dense than the carry: for every (nnz, carry) it returns
        // `false` (sparse) whenever the carry would, and only ADDS sparse routings (the near-empty
        // class). I.e. `route_dense ⟹ carry_dense`. This is the "never more conservative than the
        // carry" property tester's oracle gate asserts at the solve level.
        let m = 2000;
        for &carry in &[false, true] {
            for nnz in 0..=m {
                let routed = btran_route_dense(nnz, carry, m);
                if routed {
                    assert!(
                        carry,
                        "override routed dense at nnz {nnz} where the carry would route sparse \
                         (carry={carry}) — it must only ADD sparse routings, never remove them"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod drift_rebuild_tests {
    use super::SparseLu;
    use crate::lp::basis::Basis;

    /// A rebuild asked for on drift is a rebuild the driver sees at its next check, and the
    /// eta-budget hint moves the count budget the way the builder does.
    #[test]
    fn a_requested_rebuild_is_seen_and_the_hint_moves_the_budget() {
        let lu = SparseLu::new(3);
        assert!(
            !lu.needs_refactorize(),
            "a fresh factorization asks for nothing"
        );
        lu.request_refactorize();
        assert!(
            lu.needs_refactorize(),
            "the request is the next check's answer"
        );
        assert_eq!(Basis::eta_budget(&lu), super::DEFAULT_ETA_BUDGET);
        lu.set_eta_budget_hint(Some(4000));
        assert_eq!(Basis::eta_budget(&lu), 4000);
        lu.set_eta_budget_hint(None);
        assert_eq!(
            Basis::eta_budget(&lu),
            4000,
            "`None` leaves the budget where it is"
        );
    }
}

#[cfg(test)]
mod uleg_diagonal_layout_tests {
    //! **The separated-diagonal U-leg layout invariant guard (the in-crate structural net).**
    //!
    //! makes the dense + sparse U-solve back-loops **branchless** by storing U's diagonal pivot
    //! **separately** from the off-diagonal entries: `diag[k]` holds the pivot at step `k`, and
    //! `u_rows[k]` is the **strictly off-diagonal** part of U's row `k` (no `step == k` entry). The
    //! loops then drop the per-element `if step != k` test that previously loaded-then-skipped the
    //! diagonal every row of every solve (perf: the U-leg is 3–4× the L-leg despite ≤ nnz —
    //! structural, not arithmetic).
    //!
    //! The change is **bit-identical** because the diagonal lived **redundantly** in both `diag[k]`
    //! and `u_rows[k]` before, and every consumer already skipped the `u_rows` copy. Removing it from
    //! `u_rows` therefore changes no arithmetic — *provided* the invariant actually holds at the
    //! layout level. The producers (refactorize `push_row`, `ft_update`'s bump `replace_row`) and the
    //! one consumer that read the diagonal back **out** of `u_rows` (`ft_update`'s diag recovery) all
    //! had to change together; a slip in any one is a **silent corruption** an end-to-end same-optimum
    //! test cannot see — the result is still a valid basis solve, just on a path the optimum hides
    //! (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).
    //!
    //! **Why this can't be an integration test.** The invariant is about the *intermediate storage
    //! layout* of the private `u_rows` / `diag` fields, not the solve output. The companion
    //! integration guard (`tests/it/uleg_diagonal_structure.rs`) cross-checks the **values** the dense
    //! U-leg produces against a `DenseInverse` oracle through a non-identity FT chain; this in-crate
    //! module is the **structural** net that observes the layout directly — the producers really do
    //! exclude the diagonal, after a refactorize **and** after every FT update over the bump range.
    //!
    //! **Mutation-validated** (the trust gate): re-introducing the diagonal into the stored row in
    //! either producer — `refactorize` pushing the full `u_row` (not `u_row_offdiag`), or `ft_update`'s
    //! `bump_row` keeping the `c == t` diagonal entry — turns these RED. (See the test docstrings for
    //! the exact mutation each one catches.)

    use super::{Basis, BasisColumns, SparseLu, ZERO_PIVOT};

    /// Deterministic LCG — the same generator the `sparse_equivalence` / `lu_fused_scatter_direction`
    /// harnesses use, so fixtures are reproducible run to run (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.): we assert on the
    /// structural invariant, never on a particular nondeterministic path).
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

    /// A column-major dense `m×m` basis that also serves as the [`BasisColumns`] view, so the LU and
    /// the oracle refactorize from identical data.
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
    /// Diagonal-dominant so it (and its FT updates) stay nonsingular and U has genuine off-diagonal
    /// fill (otherwise `u_rows[k]` would be empty and the invariant trivially holds — vacuous).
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

    /// Replace column `leaving` of the tracked dense basis with `q` — keeps the dense reference equal
    /// to the basis `B'` the factorization now represents after an FT update.
    fn replace_column(bp: &mut DenseBasis, leaving: usize, q: &[f64]) {
        for (i, &v) in q.iter().enumerate() {
            bp.set(i, leaving, v);
        }
    }

    /// **The invariant.** For every elimination step `k`:
    ///  - `u_rows[k]` is **strictly off-diagonal** — it contains no entry at column-step `k`; and
    ///  - `diag[k]` holds the pivot, which must be **usable** (`|diag[k]| > ZERO_PIVOT`).
    ///
    /// Returns the total off-diagonal nnz observed, so the caller can assert non-vacuity (the
    /// invariant is meaningless if U has no off-diagonal entries to keep separate from the diagonal).
    #[track_caller]
    fn assert_offdiag_invariant(lu: &SparseLu, what: &str) -> usize {
        let m = lu.m;
        assert_eq!(lu.diag.len(), m, "{what}: diag length must equal m");
        // `u_rows` is descriptor-indexed by step; `len` carries one entry per step after a build.
        assert_eq!(
            lu.u_rows.len.len(),
            m,
            "{what}: u_rows must hold one row per elimination step"
        );
        let mut offdiag_nnz = 0usize;
        for k in 0..m {
            let pivot = lu.diag[k];
            assert!(
                pivot.abs() > ZERO_PIVOT,
                "{what}: diag[{k}] = {pivot:e} is not a usable pivot — the diagonal must live in \
                 diag[], nonzero (a zero here means the pivot was lost, not just moved out of u_rows)"
            );
            // `u_rows[k]` entries are base column ids; U-position `k`'s diagonal is base
            // `u_perm[k]`, so no off-diagonal entry may equal it.
            let diag_base = lu.u_perm[k];
            let (ix, vx) = lu.u_rows.row(k);
            for (&cb, &val) in ix.iter().zip(vx) {
                assert_ne!(
                    cb as usize, diag_base,
                    "{what}: u_rows[{k}] contains its own diagonal entry (col == u_perm[{k}] = \
                     {diag_base}, val = {val:e}) — requires u_rows to be STRICTLY OFF-DIAGONAL. \
                     The diagonal must live in diag[{k}] ONLY. A producer (refactorize push_row / \
                     ft_update bump replace_row) left the pivot in the stored row; the branchless \
                     U-solve loops then double-count it, a silent valid-but-wrong solve the optimum \
                     hides (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.))."
                );
                offdiag_nnz += 1;
            }
        }
        offdiag_nnz
    }

    /// **layout invariant — fresh refactorize.** Over many random well-conditioned bases, the
    /// freshly built factorization must store U's diagonal in `diag[]` only: `u_rows[k]` is strictly
    /// off-diagonal and `diag[k]` is a usable pivot. Catches a `refactorize` that pushes the full
    /// `u_row` (diagonal included) into `u_rows` instead of `u_row_offdiag`.
    ///
    /// Mutation-validate: in `refactorize`, swap `self.u_rows.push_row(&u_row_offdiag)` back to
    /// `self.u_rows.push_row(&u_row)` → RED on the first basis with off-diagonal fill.
    #[test]
    fn refactorize_stores_diagonal_separately() {
        let mut rng = Rng(0x_0626_5EAF_0DEC_2026u64);
        let mut total_offdiag = 0usize;
        for _ in 0..200u32 {
            let m = 12 + rng.below(28) as usize;
            let bp = random_basis(&mut rng, m);
            let mut lu = SparseLu::new(m);
            assert!(
                lu.refactorize(&bp),
                "random diagonal-dominant basis must factor"
            );
            total_offdiag += assert_offdiag_invariant(&lu, "after refactorize");
        }
        assert!(
            total_offdiag > 0,
            "no off-diagonal U entry was ever observed — the invariant held only vacuously; the \
             fixtures must produce genuine U fill for the diagonal-exclusion to mean anything"
        );
    }

    /// **layout invariant — held through an FT chain.** The invariant must survive Forrest–Tomlin
    /// updates: `ft_update`'s bump `replace_row` must write the new bump pivot row **off-diagonal only**
    /// (the diagonal `acc[t]` → `diag[t]`), and the relabelled descriptors over the bump range must not
    /// reintroduce a `step == k` entry. We assert the invariant after **every** update (not just at the
    /// end) so a single bump that violates it is caught at the exact step it happens.
    ///
    /// Mutation-validate: in `ft_update`, change the `bump_row` filter `if c != t && v != 0.0` back to
    /// `if v != 0.0` (keep the diagonal entry `c == t`) → RED at the first FT update that takes.
    #[test]
    fn ft_chain_preserves_diagonal_separation() {
        let mut rng = Rng(0x_0626_F7E7_AC7A_2026u64);
        let mut total_etas = 0usize;
        let mut total_offdiag = 0usize;
        for _ in 0..120u32 {
            let m = 16 + rng.below(28) as usize;
            let mut bp = random_basis(&mut rng, m);
            let mut lu = SparseLu::new(m);
            assert!(
                lu.refactorize(&bp),
                "random diagonal-dominant basis must factor"
            );
            assert_offdiag_invariant(&lu, "before any FT update");

            // Apply updates one at a time, asserting the invariant after each so a violating bump is
            // pinned to its step (asserting only at the end would let a transient slip self-cancel).
            let chain = 3 + rng.below(6) as usize;
            let mut applied = 0;
            for _ in 0..chain {
                let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let mut d = vec![0.0; m];
                lu.ftran(&q, &mut d);
                let leaving = rng.below(m as u64) as usize;
                if d[leaving].abs() <= 1e-3 {
                    continue;
                }
                let q_sparse: Vec<(usize, f64)> = q
                    .iter()
                    .enumerate()
                    .filter(|&(_, &v)| v != 0.0)
                    .map(|(i, &v)| (i, v))
                    .collect();
                if lu.update(leaving, &d, &q_sparse) {
                    replace_column(&mut bp, leaving, &q);
                    applied += 1;
                    total_offdiag +=
                        assert_offdiag_invariant(&lu, "after an FT update (bump replace_row)");
                }
            }
            total_etas += applied;
        }
        assert!(
            total_etas > 0,
            "no FT update ever took — the bump producer (ft_update replace_row) and the diag-recovery \
             consumer were never exercised; the FT-chain arm of the invariant would be vacuous"
        );
        assert!(
            total_offdiag > 0,
            "FT updates took but left no off-diagonal U fill to inspect — the invariant held only \
             vacuously through the chain"
        );
    }
}

#[cfg(test)]
mod factor_config_tests {
    use super::*;

    /// The shipped value of every construction-time setting, destructured without `..`: a new
    /// field fails to compile here until its shipped value is written down, and a changed default
    /// fails until this test is changed with it.
    #[test]
    fn the_shipped_factorization_is_pinned() {
        let FactorConfig {
            search_limit,
            eta_budget,
            hyper_ftran,
            hyper_btran,
            adj_guard,
            u_row_growth,
            spike_reuse,
            spike_reuse_sparse,
            spike_sparse_clear,
            spike_scan_sparse,
            adj_warm_on_cold,
            abover_touched_only,
            column_driven_anchor,
            shift_in_elimination,
            invert_backend,
            refactor_clock,
            btran_cost_model,
            recip_pivots,
            hyper_cancel,
            hyper_triangle,
            mark_walk,
            reach_in_place,
            key_order,
            invert_single_pass,
            invert_persist,
            dense_lean,
            invert_col_repair,
            dse_recompute_batched,
            dse_batch_tile,
        } = SparseLu::shipped();
        assert_eq!(search_limit, Some(8));
        assert_eq!(eta_budget, 200);
        assert_eq!(hyper_ftran, 0.1);
        assert_eq!(hyper_btran, 0.15);
        assert_eq!(adj_guard, (7, 5));
        assert_eq!(u_row_growth, 2);
        assert!(spike_reuse);
        assert!(spike_reuse_sparse);
        assert!(spike_sparse_clear);
        assert!(spike_scan_sparse);
        assert!(!adj_warm_on_cold);
        assert!(abover_touched_only);
        assert!(!column_driven_anchor);
        assert!(!shift_in_elimination);
        assert_eq!(invert_backend, "bump");
        assert_eq!(refactor_clock, Some(2.0));
        assert!(!btran_cost_model);
        assert!(!recip_pivots);
        assert_eq!(hyper_cancel, None);
        assert_eq!(hyper_triangle, None);
        assert!(mark_walk);
        assert!(reach_in_place);
        assert!(key_order);
        assert!(invert_single_pass);
        assert!(invert_persist);
        assert!(dense_lean);
        assert!(invert_col_repair);
        assert!(dse_recompute_batched);
        assert_eq!(dse_batch_tile, 32);
    }

    /// A configuration with every setting moved off its shipped value reads back unchanged: each
    /// field reaches the factorization through `with_config` and is read from it by `config`, so a
    /// field wired in only one direction fails here.
    #[test]
    fn every_setting_reaches_the_factorization_and_reads_back() {
        let shipped = SparseLu::shipped();
        let moved = FactorConfig {
            search_limit: None,
            eta_budget: 64,
            hyper_ftran: 0.25,
            hyper_btran: 0.3,
            adj_guard: (3, 2),
            u_row_growth: 4,
            spike_reuse: !shipped.spike_reuse,
            spike_reuse_sparse: !shipped.spike_reuse_sparse,
            spike_sparse_clear: !shipped.spike_sparse_clear,
            spike_scan_sparse: !shipped.spike_scan_sparse,
            adj_warm_on_cold: !shipped.adj_warm_on_cold,
            abover_touched_only: !shipped.abover_touched_only,
            column_driven_anchor: !shipped.column_driven_anchor,
            shift_in_elimination: !shipped.shift_in_elimination,
            invert_backend: "markowitz",
            refactor_clock: None,
            btran_cost_model: !shipped.btran_cost_model,
            recip_pivots: !shipped.recip_pivots,
            hyper_cancel: Some(0.5),
            hyper_triangle: Some(0.25),
            mark_walk: !shipped.mark_walk,
            reach_in_place: !shipped.reach_in_place,
            key_order: !shipped.key_order,
            invert_single_pass: !shipped.invert_single_pass,
            invert_persist: !shipped.invert_persist,
            dense_lean: !shipped.dense_lean,
            invert_col_repair: !shipped.invert_col_repair,
            dse_recompute_batched: !shipped.dse_recompute_batched,
            dse_batch_tile: 8,
        };
        let lu = SparseLu::with_config(4, &moved).expect("markowitz is a kernel");
        assert_eq!(lu.config(), moved);
        let lu = SparseLu::with_config(4, &shipped).expect("the shipped kernel exists");
        assert_eq!(lu.config(), shipped);
    }

    /// An unknown kernel name builds nothing.
    #[test]
    fn an_unknown_kernel_builds_nothing() {
        let config = FactorConfig {
            invert_backend: "no-such-kernel",
            ..SparseLu::shipped()
        };
        assert!(SparseLu::with_config(4, &config).is_none());
    }
}
