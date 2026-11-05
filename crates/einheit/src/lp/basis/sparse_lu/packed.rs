//! **The packed FT-update scheme** — the Forrest–Tomlin update (Forrest & Tomlin 1972) in its
//! sequence-end form on a **packed, column-wise U**, the same store shape HiGHS's factorization
//! runs. It shares the [`append`](super::append) scheme's algebra and sequence bookkeeping and
//! changes three things that scheme's per-leg profile priced as its whole cost:
//!
//! 1. **The column store is packed once per refactorize and never re-packed.** Every column
//!    (base or appended) is a contiguous `(pivot row id, value)` run in one index lane and one
//!    value lane ([`PackedCols`]). A deleted entry is removed by swap-with-last, an appended
//!    column lands at the arena tail; no sorted insert, no per-update patching of a maintained
//!    adjacency, no rebuild between refactorizations. The row-wise copy is `u_rows` itself,
//!    appended to and swap-deleted from the same way.
//! 2. **The spike is the entering FTRAN's own intermediate.** The update takes `R⁻¹L⁻¹a_q` from
//!    the spike stash (the entering FTRAN's pre-U vector — dense or sparse route) instead of
//!    re-solving `L` and re-applying the eta file from the raw column; the sparse stash is already
//!    the `(row, value)` pair list the appended column needs, so the update never densifies it.
//! 3. **The pivotal-row eta is the pivotal-row BTRAN's own partial.** With `ρ̂ = U⁻ᵀe_r` the eta
//!    multipliers are `f_j = −ρ̂_j·d_p` (`j ≠ r`), and `ρ̂` is exactly the state of the dual
//!    simplex's CHUZR BTRAN after its `Uᵀ` leg and before the transposed etas. The driver arms
//!    that BTRAN ([`Basis::arm_pivot_row_stash`]); the packed BTRAN arms capture the partial
//!    (support and values) and the update consumes it when it names the leaving row. Only an
//!    unarmed path (a primal driver, an intervening BTRAN) falls back to the append scheme's
//!    reach solve.
//!
//! The update is therefore `O(nnz(row r) · |column| + nnz(column r) · |row| + nnz(spike) +
//! nnz(ρ̂))`, with no triangular solve and no `O(m)` pass on the sparse-stash arm.
//!
//! ## The solves
//!
//! FTRAN: the permutation seed, the `L` forward solve and the eta file forward are the default
//! scheme's loops; the U back-solve walks the **sequence positions descending**, finalizes `x_r =
//! y_r / d_pos` and, **only when `x_r ≠ 0`**, scatters the packed column down — the zero test is
//! what the row-oriented dot-product U leg cannot have, and on a dense factor it skips the columns
//! whose `x` is zero. BTRAN: `Uᵀ` forward over the sequence ascending with the same zero test over
//! `u_rows`, the etas reversed and transposed, the `Lᵀ` back-solve. The hyper-sparse arms reach
//! over the packed columns (FTRAN) and the row store (BTRAN), keep the default cancel budget and
//! per-triangle routing, and sort their reach by sequence position.
//!
//! Not bit-identical to the bump scheme even at a fresh factor (column scatters reassociate the
//! sums), so the scheme is tested for the same optimum (`ft_scheme_packed_gate`), never for
//! identical bits. The shipped default since
//! ADR 0074 (the packed FT-update scheme is the shipped default);
//! `lp.simplex.factorization.update_scheme = "carry"` selects the bump scheme.
//!
//! [`Basis::arm_pivot_row_stash`]: crate::lp::basis::Basis::arm_pivot_row_stash
// FTRAN: the permutation seed, the `L` forward solve and the eta file forward are the carry's
// loops; the U back-solve walks the **sequence positions descending**, finalizes `x_r =
// y_r / d_pos` and, **only when `x_r ≠ 0`**, scatters the packed column down — the zero test
// is what the row-oriented dot-product U leg cannot have, and on a dense-factor cell it skips the
// ~80 % of columns whose `x` is zero. BTRAN: `Uᵀ` forward over the sequence ascending with the
// same zero test over `u_rows`, the etas reversed and transposed, the `Lᵀ` back-solve. The
// hyper-sparse arms reach over the packed columns (FTRAN) and the row store (BTRAN), keep the
// carry's cancel budget and per-triangle routing, and sort their reach by sequence position.
//
// NOT bit-identical to the carry even at a fresh factor (column scatters reassociate the sums),
// so the scheme is same-optimum-gated (`ft_scheme_packed_gate`), never fingerprint-gated. The
// shipped default since ADR 0074 (the packed FT-update scheme is the shipped default):
// promoted on a verified Tempo B/A 0.9340 / Sprint 0.8994 with every leg winning and the same
// optimum on every cell; `lp.simplex.factorization.update_scheme = "carry"` is the pre-flip carry.

use super::solve::MARK_WALK_MIN_NODES;
use super::*;
use crate::lp::unchecked::IndexUnchecked;

/// "No row" marker for the packed scheme's pivotal-row stash cells (`m ≪ u32::MAX`).
pub(super) const PK_NONE: u32 = u32::MAX;

/// The packed column-wise U store: column `pos` (a sequence position) is the contiguous run
/// `idx[start[pos]..end[pos]]` / `val[..]` of `(pivot row id, value)` off-pivot entries. Base
/// columns `0..m` are packed back-to-back at refactorize (a two-pass counting build over the row
/// store); appended columns are pushed at the arena tail. Deletion is swap-with-last inside the
/// run, so `end[pos]` only ever shrinks and `start` never moves — nothing is re-packed until the
/// next refactorize clears the whole store.
///
/// **Arena invariant** (unchecked accesses): `start.len() == end.len()`, `start[pos] <= end[pos]
/// <= idx.len() == val.len()` for every column. Every mutator preserves it.
pub(super) struct PackedCols {
    idx: Vec<u32>,
    val: Vec<f64>,
    start: Vec<u32>,
    end: Vec<u32>,
}

#[allow(unsafe_code)] // unchecked indexing on a hot path: ADR 0004 (Hot-path zero-overhead policy)
impl PackedCols {
    pub(super) fn new() -> Self {
        Self {
            idx: Vec::new(),
            val: Vec::new(),
            start: Vec::new(),
            end: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.idx.clear();
        self.val.clear();
        self.start.clear();
        self.end.clear();
    }

    /// The column's index and value runs.
    #[inline]
    fn col(&self, pos: usize) -> (&[u32], &[f64]) {
        debug_assert!(pos < self.start.len(), "column {pos} out of bounds");
        // SAFETY: `pos` asserted above; `start <= end <= idx.len() == val.len()` by the invariant.
        unsafe {
            let s = *self.start.get_unchecked(pos) as usize;
            let e = *self.end.get_unchecked(pos) as usize;
            (self.idx.get_unchecked(s..e), self.val.get_unchecked(s..e))
        }
    }

    /// The column's index run only (structure walks).
    #[inline]
    fn col_idx(&self, pos: usize) -> &[u32] {
        debug_assert!(pos < self.start.len(), "column {pos} out of bounds");
        // SAFETY: as in `col`.
        unsafe {
            let s = *self.start.get_unchecked(pos) as usize;
            let e = *self.end.get_unchecked(pos) as usize;
            self.idx.get_unchecked(s..e)
        }
    }

    /// Append a column at the arena tail.
    fn push_col(&mut self, entries: &[(u32, f64)]) {
        let s = self.idx.len() as u32;
        self.start.push(s);
        for &(i, v) in entries {
            self.idx.push(i);
            self.val.push(v);
        }
        self.end.push(self.idx.len() as u32);
    }

    /// Remove column `pos`'s entry for `row` by swap-with-last. Returns whether one was removed.
    fn remove_swap(&mut self, pos: usize, row: u32) -> bool {
        debug_assert!(pos < self.start.len(), "column {pos} out of bounds");
        let s = self.start[pos] as usize;
        let e = self.end[pos] as usize;
        let Some(p) = self.idx[s..e].iter().position(|&i| i == row) else {
            return false;
        };
        self.idx[s + p] = self.idx[e - 1];
        self.val[s + p] = self.val[e - 1];
        self.end[pos] = (e - 1) as u32;
        true
    }

    /// Empty column `pos` (its run becomes dead arena space until the next refactorize).
    fn truncate(&mut self, pos: usize) {
        debug_assert!(pos < self.start.len(), "column {pos} out of bounds");
        self.end[pos] = self.start[pos];
    }

    fn len(&self) -> usize {
        self.start.len()
    }

    /// Live entry count, `Σ (end − start)`. Cold: its only caller is
    /// [`SparseLu::pk_debug_assert_consistent`], which is `#[cfg(debug_assertions)]`, so this is
    /// gated the same way — otherwise it is dead in every release build and `dead_code` fires
    /// there while a dev-profile clippy stays green.
    #[cfg(debug_assertions)]
    fn total_nnz(&self) -> usize {
        self.start
            .iter()
            .zip(&self.end)
            .map(|(&s, &e)| (e - s) as usize)
            .sum()
    }
}

/// The right-hand side a lean dense FTRAN starts from — see
/// [`SparseLu::pk_lu_ftran_lean_from`].
pub(super) enum LeanSeed<'a> {
    /// A dense row-space vector, gathered through `piv_row` into step space (the default seed).
    // A dense row-space vector, gathered through `piv_row` into step space (the carry's seed).
    Dense(&'a [f64]),
    /// `(row, value)` pairs — the right-hand side's nonzeros, scattered into an all-zero work
    /// vector.
    Sparse(&'a mut dyn Iterator<Item = (u32, f64)>),
}

impl SparseLu {
    /// Rebuild the packed scheme's state over a fresh factor: the identity sequence (pivots =
    /// `diag`), the packed column store transposed from `u_rows` (column `c` = base step `c`,
    /// entries in ascending row order), no appended columns, and both stashes retired. No-op
    /// under the other schemes.
    pub(super) fn pk_reset_after_refactorize(&mut self) {
        if self.ft_scheme != FtScheme::Packed {
            return;
        }
        let m = self.m;
        self.ap_seq_rows.clear();
        self.ap_seq_rows.extend(0..m as u32);
        self.ap_seq_pivots.clear();
        self.ap_seq_pivots.extend_from_slice(&self.diag);
        self.ap_row_pos.clear();
        self.ap_row_pos.extend(0..m as u32);
        self.pk_rho_arm.set(PK_NONE);
        self.pk_rho_seed.set(PK_NONE);
        // Two-pass counting build into the retained lanes: count per column, prefix-sum the
        // starts, scatter row-ascending. Zero steady-state allocation once warm.
        let cols = &mut self.pk_cols;
        cols.clear();
        cols.start.resize(m, 0);
        cols.end.resize(m, 0);
        for j in 0..m {
            for &c in self.u_rows.row_idx(j) {
                cols.end[c as usize] += 1;
            }
        }
        let mut acc = 0u32;
        for c in 0..m {
            cols.start[c] = acc;
            acc += cols.end[c];
            cols.end[c] = cols.start[c]; // the fill cursor
        }
        cols.idx.resize(acc as usize, 0);
        cols.val.resize(acc as usize, 0.0);
        for j in 0..m {
            let (ix, vx) = self.u_rows.row(j);
            for (&c, &v) in ix.iter().zip(vx) {
                let cur = &mut cols.end[c as usize];
                cols.idx[*cur as usize] = j as u32;
                cols.val[*cur as usize] = v;
                *cur += 1;
            }
        }
        #[cfg(debug_assertions)]
        self.pk_debug_assert_consistent();
    }

    /// One **packed-scheme** basis update — the append scheme's delete / append / eta commit on
    /// the packed store, with the spike and `ρ̂` taken from the solve by-products when they are
    /// live. Returns `false` (factorization untouched) when the new pivot `d_p·α` is unusable.
    pub(super) fn pk_update(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        aq_rows: &[u32],
        aq_vals: &[f64],
    ) -> bool {
        let m = self.m;
        debug_assert!(
            self.factorized,
            "packed update against an unfactorized basis"
        );
        let r = self.col_step[leaving];
        let q_pos = self.ap_row_pos[r] as usize;
        let d_p = self.ap_seq_pivots[q_pos];
        let alpha = ftran_col[leaving];
        let d_new = d_p * alpha;
        if d_new.abs() <= ZERO_PIVOT {
            // The stashes describe a factor this refused update leaves unchanged, but the driver
            // refactorizes on a refusal; retire them so nothing stale can be consumed.
            self.pk_rho_seed.set(PK_NONE);
            self.spike_stash_valid.set(false);
            return false;
        }

        // --- the pivotal-row eta: f_j = −ρ̂_j·d_p over ρ̂'s support, j ≠ r. From the pivotal-row
        //     BTRAN's captured `Uᵀ` partial when it names this row; the append scheme's reach
        //     solve otherwise. ---
        let mut mults = std::mem::take(&mut self.ft_mults);
        if self.pk_rho_seed.get() == r as u32 {
            mults.clear();
            let stash = self.pk_rho_hat.borrow();
            for &(j, v) in stash.iter() {
                if j as usize != r {
                    mults.push((j as usize, -v * d_p));
                }
            }
            #[cfg(feature = "iter-profile")]
            self.pk_rho_hits.set(self.pk_rho_hits.get() + 1);
        } else {
            self.ap_pivotal_row_etas(r, d_p, &mut mults);
            #[cfg(feature = "iter-profile")]
            self.pk_rho_misses.set(self.pk_rho_misses.get() + 1);
        }
        self.pk_rho_seed.set(PK_NONE);

        // --- the appended column: the spike's off-pivot support as (row, value) pairs. ---
        let mut col = std::mem::take(&mut self.pk_col_buf);
        col.clear();
        if self.ft_spike_reuse && self.spike_stash_valid.get() {
            if self.spike_stash_is_sparse.get() {
                let stash = self.spike_stash_sparse.borrow();
                col.extend(stash.iter().copied().filter(|&(k, _)| k as usize != r));
            } else {
                let stash = self.spike_stash.borrow();
                debug_assert_eq!(stash.len(), m, "stash length must match m");
                for (k, &v) in stash.iter().enumerate() {
                    if v != 0.0 && k != r {
                        col.push((k as u32, v));
                    }
                }
            }
            #[cfg(feature = "iter-profile")]
            self.pk_spike_hits.set(self.pk_spike_hits.get() + 1);
        } else {
            // The recompute: seed in base step space, forward-solve L, push through the eta file
            // (the carry `ft_update`'s exact preamble), then read the support out.
            #[cfg(feature = "iter-profile")]
            self.pk_spike_misses.set(self.pk_spike_misses.get() + 1);
            let mut spike = std::mem::take(&mut self.ft_spike);
            // the recompute walks every row, as a dense solve does.
            self.work_tick(m);
            spike.clear();
            spike.resize(m, 0.0);
            for (&row, &v) in aq_rows.iter().zip(aq_vals) {
                spike[self.row_step[row as usize]] = v;
            }
            for k in 0..m {
                let yk = spike[k];
                if yk != 0.0 {
                    let (ix, vx) = self.l_cols.row(k);
                    for (&step, &mult) in ix.iter().zip(vx) {
                        spike[step as usize] -= mult * yk;
                    }
                }
            }
            for e in 0..self.ft_etas.len() {
                let target = self.ft_etas.target[e] as usize;
                let mut acc = spike[target];
                let (ix, vx) = self.ft_etas.mults.row(e);
                for (&src, &f) in ix.iter().zip(vx) {
                    acc -= f * spike[src as usize];
                }
                spike[target] = acc;
            }
            for (k, &v) in spike.iter().enumerate() {
                if v != 0.0 && k != r {
                    col.push((k as u32, v));
                }
            }
            self.ft_spike = spike;
        }
        self.spike_stash_valid.set(false);
        self.spike_stash_armed.set(false);
        // the update's work: the row eta and the spike column it writes.
        self.work_tick(mults.len() + col.len());

        // --- COMMIT (all mutation from here) ---

        // Delete the pivotal ROW `r` from every column containing it (row `r`'s own row view
        // enumerates exactly those columns), then empty the row view.
        for e in 0..self.u_rows.row_len(r) {
            let c = self.u_rows.row_idx(r)[e] as usize;
            let pos_c = self.ap_row_pos[c] as usize;
            let ok = self.pk_cols.remove_swap(pos_c, r as u32);
            debug_assert!(ok, "column store missing the pivotal-row entry");
        }
        self.u_rows.truncate_row(r, 0);

        // Delete the pivotal COLUMN (position `q_pos`) from every row view it appears in, then
        // empty its run and tombstone the position.
        {
            let cols = &self.pk_cols;
            let rows = &mut self.u_rows;
            for &j in cols.col_idx(q_pos) {
                let ok = rows.remove_entry_swap(j as usize, r);
                debug_assert!(ok, "row {j} is missing its entry for column {r}");
            }
        }
        self.pk_cols.truncate(q_pos);
        self.ap_seq_rows[q_pos] = AP_TOMBSTONE;

        // Append the spike column at the sequence end: pivot row `r`, pivot `d_p·α`, off-pivot
        // entries into the column store AND each row's view.
        let new_pos = self.ap_seq_rows.len();
        debug_assert_eq!(self.pk_cols.len(), new_pos, "column store misaligned");
        self.ap_seq_rows.push(r as u32);
        self.ap_seq_pivots.push(d_new);
        self.ap_row_pos[r] = new_pos as u32;
        self.pk_cols.push_col(&col);
        for &(j, v) in &col {
            self.u_rows.append_entry(j as usize, r, v);
        }

        // The product-form eta (the shared file — application loops identical to the carry's).
        self.ft_etas.push(r, &mults);
        self.pk_updates.set(self.pk_updates.get() + 1);

        self.ft_mults = mults;
        self.pk_col_buf = col;

        #[cfg(debug_assertions)]
        self.pk_debug_assert_consistent();
        true
    }

    /// Capture `ρ̂` after a BTRAN's `Uᵀ` leg when the BTRAN was armed: the nonzero `(row, value)`
    /// pairs over `rows`, tagged with the armed pivot row. Consumes the arm.
    #[inline]
    fn pk_capture_rho(&self, out: &[f64], rows: impl Iterator<Item = usize>) {
        let arm = self.pk_rho_arm.get();
        if arm == PK_NONE {
            return;
        }
        self.pk_rho_arm.set(PK_NONE);
        let mut stash = self.pk_rho_hat.borrow_mut();
        stash.clear();
        for r in rows {
            let v = out[r];
            if v != 0.0 {
                stash.push((r as u32, v));
            }
        }
        self.pk_rho_seed.set(arm);
    }

    // --- the scheme's solve arms -----------------------------------------------------------------

    /// Dense packed FTRAN: solve `B x = rhs` (`x = U'⁻¹ R⁻¹ L⁻¹ P rhs`), writing the
    /// original-column-indexed result into `out`. Stashes the pre-U intermediate when armed.
    pub(super) fn pk_lu_ftran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        debug_assert!(rhs.len() >= m, "pk_lu_ftran: rhs shorter than m");
        debug_assert!(out.len() >= m, "pk_lu_ftran: out shorter than m");
        debug_assert!(self.piv_row.len() >= m && self.piv_col.len() >= m);
        if !self.factorized {
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        if self.dense_solve_lean.get() {
            self.pk_lu_ftran_lean(rhs, out);
            return;
        }
        // a dense solve walks every row: `m` units of the factorization's work count.
        self.work_tick(m);
        #[cfg(feature = "ftran-profile")]
        let solve_t0 = std::time::Instant::now();
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        for k in 0..m {
            // SAFETY: `k < m`; `piv_row[k] ∈ 0..m` by construction; lengths pinned at entry.
            out.iset(k, rhs.iget(self.piv_row.iget(k)));
        }
        #[cfg(feature = "ftran-profile")]
        self.seed_nanos
            .set(self.seed_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        #[cfg(feature = "ftran-profile")]
        let l_t0 = std::time::Instant::now();
        for k in 0..m {
            let yk = out.iget(k);
            if yk != 0.0 {
                let (ix, vx) = self.l_cols.row(k);
                for (&step, &mult) in ix.iter().zip(vx) {
                    // SAFETY: factor step in `0..m` by construction.
                    *out.iget_mut(step as usize) -= mult * yk;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.l_leg_nanos
            .set(self.l_leg_nanos.get() + l_t0.elapsed().as_nanos() as u64);
        #[cfg(feature = "ftran-profile")]
        let e_t0 = std::time::Instant::now();
        for e in 0..self.ft_etas.len() {
            let target = self.ft_etas.target.iget(e) as usize;
            let mut acc = out.iget(target);
            let (ix, vx) = self.ft_etas.mults.row(e);
            for (&src, &f) in ix.iter().zip(vx) {
                acc -= f * out.iget(src as usize);
            }
            out.iset(target, acc);
        }
        #[cfg(feature = "ftran-profile")]
        self.ft_eta_nanos
            .set(self.ft_eta_nanos.get() + e_t0.elapsed().as_nanos() as u64);
        // Spike stash (the carry's protocol): `out[..m]` is `R⁻¹L⁻¹P rhs` in the base frame.
        if self.spike_stash_armed.get() {
            self.spike_stash_armed.set(false);
            let mut st = self.spike_stash.borrow_mut();
            st.clear();
            st.extend_from_slice(&out[..m]);
            self.spike_stash_is_sparse.set(false);
            self.spike_stash_valid.set(true);
        } else {
            self.spike_stash_valid.set(false);
        }
        // U back-solve in descending sequence order over the packed columns, with the zero test.
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let mut work = self.work.borrow_mut();
        self.work_clean.set(false);
        let cols = &self.pk_cols;
        // the amortized clock's update ticks, as the lean pass counts them.
        let mut applied = 0usize;
        for pos in (0..self.ap_seq_rows.len()).rev() {
            let r = self.ap_seq_rows.iget(pos);
            if r == AP_TOMBSTONE {
                continue;
            }
            let r = r as usize;
            // SAFETY: `r < m` (a live pivot row id); `pos < ap_seq_pivots.len()` (parallel).
            let x = out.iget(r);
            if x != 0.0 {
                let x = x / self.ap_seq_pivots.iget(pos);
                out.iset(r, x);
                work.iset(self.piv_col.iget(r), x);
                let (ix, vx) = cols.col(pos);
                if pos >= m {
                    applied += ix.len();
                }
                for (&j, &v) in ix.iter().zip(vx) {
                    *out.iget_mut(j as usize) -= v * x;
                }
            } else {
                work.iset(self.piv_col.iget(r), 0.0);
            }
        }
        self.update_tick(
            self.ft_etas.len(),
            self.ft_etas.nnz(),
            self.ap_seq_rows.len().saturating_sub(m),
            applied,
        );
        #[cfg(feature = "ftran-profile")]
        self.u_leg_nanos
            .set(self.u_leg_nanos.get() + u_t0.elapsed().as_nanos() as u64);
        #[cfg(feature = "ftran-profile")]
        let s_t0 = std::time::Instant::now();
        out[..m].copy_from_slice(&work[..m]);
        #[cfg(feature = "ftran-profile")]
        {
            drop(work);
            let dt = s_t0.elapsed().as_nanos() as u64;
            self.scatter_nanos.set(self.scatter_nanos.get() + dt);
            self.final_copy_nanos.set(self.final_copy_nanos.get() + dt);
            self.dense_solve_nanos
                .set(self.dense_solve_nanos.get() + solve_t0.elapsed().as_nanos() as u64);
        }
    }

    /// Dense packed BTRAN: solve `Bᵀ y = rhs`, writing the original-row-indexed result into
    /// `out`. Captures `ρ̂` after the `Uᵀ` leg when armed.
    /// The lean dense FTRAN (`SparseLu::set_dense_solve_lean`): the same passes as
    /// [`pk_lu_ftran`](Self::pk_lu_ftran) — seed through `piv_row`, the `L` forward pass, the FT
    /// etas, the `U` back pass — with every arithmetic operation in the same order, and three
    /// things left out. The accumulator is the work buffer, seeded from `rhs`; the `L` pass walks
    /// `l_nonempty` (the steps whose `L` column holds an entry) instead of testing every row; and
    /// the `U` pass writes each result once, into the caller's `out` at `piv_col[r]` — the
    /// accumulator's entry at `r` is never read again inside the pass (a column's entries are the
    /// rows above it, read at their own positions), and every live row's position is visited
    /// exactly once, so `out` is written whole and the final copy has nothing left to do.
    pub(super) fn pk_lu_ftran_lean(&self, rhs: &[f64], out: &mut [f64]) {
        debug_assert!(rhs.len() >= self.m, "pk_lu_ftran_lean: rhs shorter than m");
        self.pk_lu_ftran_lean_from(LeanSeed::Dense(rhs), out);
    }

    /// The lean dense FTRAN from either seed. A [`LeanSeed::Dense`] right-hand side is gathered
    /// through `piv_row` into the step-space work vector as before; a [`LeanSeed::Sparse`] one —
    /// the entering column's few nonzeros, the τ solve's sparse ρ — is **scattered**
    /// (`acc[row_step[row]] = value`) into a work vector that is already all-zero, so the seed
    /// costs the right-hand side's nonzeros and not `m` random reads. The U pass below zeroes
    /// each row as it reads it (every live row is read exactly once, as its own pivot, and never
    /// again), which is what leaves the work vector clean for the next sparse seed at no cost; a
    /// vector found dirty is zeroed whole first. The work vector's contents at the start of the
    /// L pass are the same either way, so the two seeds are bit-identical from there.
    pub(super) fn pk_lu_ftran_lean_from(&self, seed: LeanSeed<'_>, out: &mut [f64]) {
        let m = self.m;
        debug_assert!(out.len() >= m, "pk_lu_ftran_lean: out shorter than m");
        if !self.factorized {
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        self.dense_solve_lean_solves
            .set(self.dense_solve_lean_solves.get() + 1);
        // a dense solve walks every row: `m` units of the factorization's work count.
        self.work_tick(m);
        #[cfg(feature = "ftran-profile")]
        let solve_t0 = std::time::Instant::now();
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        let mut acc = self.work.borrow_mut();
        match seed {
            LeanSeed::Dense(rhs) => {
                for k in 0..m {
                    // SAFETY: `k < m`; `piv_row[k] ∈ 0..m` by construction; lengths pinned at entry.
                    acc.iset(k, rhs.iget(self.piv_row.iget(k)));
                }
            }
            LeanSeed::Sparse(seeds) => {
                self.dense_solve_seeded_solves
                    .set(self.dense_solve_seeded_solves.get() + 1);
                if !self.work_clean.get() {
                    acc[..m].iter_mut().for_each(|a| *a = 0.0);
                }
                debug_assert!(
                    acc[..m].iter().all(|&a| a == 0.0),
                    "the lean work vector must be all-zero before a sparse seed"
                );
                for (row, v) in seeds {
                    // SAFETY: `row < m` (a basis row); `row_step[row] ∈ 0..m` by construction.
                    acc.iset(self.row_step.iget(row as usize), v);
                }
            }
        }
        // whichever seed: the passes rewrite the vector and the U pass leaves it clean again;
        // until then it is dirty.
        self.work_clean.set(false);
        #[cfg(feature = "ftran-profile")]
        self.seed_nanos
            .set(self.seed_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        #[cfg(feature = "ftran-profile")]
        let l_t0 = std::time::Instant::now();
        for &ku in &self.l_nonempty {
            let k = ku as usize;
            let yk = acc.iget(k);
            if yk != 0.0 {
                let (ix, vx) = self.l_cols.row(k);
                for (&step, &mult) in ix.iter().zip(vx) {
                    *acc.iget_mut(step as usize) -= mult * yk;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.l_leg_nanos
            .set(self.l_leg_nanos.get() + l_t0.elapsed().as_nanos() as u64);
        #[cfg(feature = "ftran-profile")]
        let e_t0 = std::time::Instant::now();
        for e in 0..self.ft_etas.len() {
            let target = self.ft_etas.target.iget(e) as usize;
            let mut a = acc.iget(target);
            let (ix, vx) = self.ft_etas.mults.row(e);
            for (&src, &f) in ix.iter().zip(vx) {
                a -= f * acc.iget(src as usize);
            }
            acc.iset(target, a);
        }
        #[cfg(feature = "ftran-profile")]
        self.ft_eta_nanos
            .set(self.ft_eta_nanos.get() + e_t0.elapsed().as_nanos() as u64);
        if self.spike_stash_armed.get() {
            self.spike_stash_armed.set(false);
            let mut st = self.spike_stash.borrow_mut();
            st.clear();
            st.extend_from_slice(&acc[..m]);
            self.spike_stash_is_sparse.set(false);
            self.spike_stash_valid.set(true);
        } else {
            self.spike_stash_valid.set(false);
        }
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let cols = &self.pk_cols;
        // entries of the appended (update) columns walked under a nonzero multiplier — the
        // amortized clock's tick; positions at or past `m` are the updates' appended columns.
        let mut applied = 0usize;
        for pos in (0..self.ap_seq_rows.len()).rev() {
            let r = self.ap_seq_rows.iget(pos);
            if r == AP_TOMBSTONE {
                continue;
            }
            let r = r as usize;
            let x = acc.iget(r);
            // `r` is read here as its own pivot and never again in this pass: zeroing it now (a
            // store into the line just loaded) is what leaves the work vector all-zero at the end.
            acc.iset(r, 0.0);
            if x != 0.0 {
                let x = x / self.ap_seq_pivots.iget(pos);
                out.iset(self.piv_col.iget(r), x);
                let (ix, vx) = cols.col(pos);
                if pos >= m {
                    applied += ix.len();
                }
                for (&j, &v) in ix.iter().zip(vx) {
                    *acc.iget_mut(j as usize) -= v * x;
                }
            } else {
                out.iset(self.piv_col.iget(r), 0.0);
            }
        }
        self.update_tick(
            self.ft_etas.len(),
            self.ft_etas.nnz(),
            self.ap_seq_rows.len().saturating_sub(m),
            applied,
        );
        debug_assert!(
            acc[..m].iter().all(|&a| a == 0.0),
            "the lean U pass must leave the work vector all-zero"
        );
        self.work_clean.set(true);
        #[cfg(feature = "ftran-profile")]
        {
            drop(acc);
            self.u_leg_nanos
                .set(self.u_leg_nanos.get() + u_t0.elapsed().as_nanos() as u64);
            self.dense_solve_nanos
                .set(self.dense_solve_nanos.get() + solve_t0.elapsed().as_nanos() as u64);
        }
    }

    pub(super) fn pk_lu_btran(&self, rhs: &[f64], out: &mut [f64]) {
        // any solve other than the armed dense FTRAN retires the spike stash.
        self.spike_stash_armed.set(false);
        self.spike_stash_valid.set(false);
        let m = self.m;
        debug_assert!(rhs.len() >= m, "pk_lu_btran: rhs shorter than m");
        debug_assert!(out.len() >= m, "pk_lu_btran: out shorter than m");
        if !self.factorized {
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        // a dense solve walks every row: `m` units of the factorization's work count.
        self.work_tick(m);
        #[cfg(feature = "ftran-profile")]
        let solve_t0 = std::time::Instant::now();
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        for k in 0..m {
            out.iset(k, rhs.iget(self.piv_col.iget(k)));
        }
        #[cfg(feature = "ftran-profile")]
        self.seed_nanos
            .set(self.seed_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        // `Uᵀ` forward solve in ascending sequence order over the row store, zero test per row.
        #[cfg(feature = "ftran-profile")]
        let l_t0 = std::time::Instant::now();
        for pos in 0..self.ap_seq_rows.len() {
            let r = self.ap_seq_rows.iget(pos);
            if r == AP_TOMBSTONE {
                continue;
            }
            let r = r as usize;
            let x = out.iget(r);
            if x != 0.0 {
                let x = x / self.ap_seq_pivots.iget(pos);
                out.iset(r, x);
                let (ix, vx) = self.u_rows.row(r);
                for (&c, &v) in ix.iter().zip(vx) {
                    *out.iget_mut(c as usize) -= v * x;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.l_leg_nanos
            .set(self.l_leg_nanos.get() + l_t0.elapsed().as_nanos() as u64);
        // An unarmed BTRAN retires the pivotal-row stash; an armed one refreshes it.
        self.pk_rho_seed.set(PK_NONE);
        self.pk_capture_rho(out, 0..m);
        #[cfg(feature = "ftran-profile")]
        let e_t0 = std::time::Instant::now();
        for e in (0..self.ft_etas.len()).rev() {
            let yt = out.iget(self.ft_etas.target.iget(e) as usize);
            if yt != 0.0 {
                let (ix, vx) = self.ft_etas.mults.row(e);
                for (&src, &f) in ix.iter().zip(vx) {
                    *out.iget_mut(src as usize) -= f * yt;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.ft_eta_nanos
            .set(self.ft_eta_nanos.get() + e_t0.elapsed().as_nanos() as u64);
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let mut work = self.work.borrow_mut();
        self.work_clean.set(false);
        for k in (0..m).rev() {
            let mut acc = out.iget(k);
            let (ix, vx) = self.l_cols.row(k);
            for (&step, &mult) in ix.iter().zip(vx) {
                acc -= mult * out.iget(step as usize);
            }
            out.iset(k, acc);
            work.iset(self.piv_row.iget(k), acc);
        }
        #[cfg(feature = "ftran-profile")]
        self.u_leg_nanos
            .set(self.u_leg_nanos.get() + u_t0.elapsed().as_nanos() as u64);
        #[cfg(feature = "ftran-profile")]
        let s_t0 = std::time::Instant::now();
        out[..m].copy_from_slice(&work[..m]);
        #[cfg(feature = "ftran-profile")]
        {
            drop(work);
            let dt = s_t0.elapsed().as_nanos() as u64;
            self.scatter_nanos.set(self.scatter_nanos.get() + dt);
            self.final_copy_nanos.set(self.final_copy_nanos.get() + dt);
            self.dense_solve_nanos
                .set(self.dense_solve_nanos.get() + solve_t0.elapsed().as_nanos() as u64);
        }
    }

    /// The reached steps of an L leg in ascending step order — the sort, or the mark-walk emit
    /// under [`solve_mark_walk`](Self::solve_mark_walk); the same sequence either way.
    #[inline]
    fn pk_order_steps(&self, reach: &mut Reach) {
        if self.solve_mark_walk.get() {
            if reach.topo.len() >= MARK_WALK_MIN_NODES {
                self.solve_mark_walk_emits
                    .set(self.solve_mark_walk_emits.get() + 1);
            }
            Self::emit_ascending(reach, self.m, |k| k, |k| k);
        } else {
            reach.topo.sort_unstable();
        }
    }

    /// The reached rows of a U leg in ascending sequence position — the sort, or the mark-walk
    /// emit over the live sequence under [`solve_mark_walk`](Self::solve_mark_walk).
    #[inline]
    fn pk_order_positions(&self, reach: &mut Reach) {
        if self.solve_mark_walk.get() {
            if reach.topo.len() >= MARK_WALK_MIN_NODES {
                self.solve_mark_walk_emits
                    .set(self.solve_mark_walk_emits.get() + 1);
            }
            Self::emit_ascending(
                reach,
                self.ap_seq_rows.len(),
                |r| self.ap_row_pos[r] as usize,
                |pos| self.ap_seq_rows[pos] as usize,
            );
        } else {
            reach.topo.sort_unstable_by_key(|&r| self.ap_row_pos[r]);
        }
    }

    /// Hyper-sparse packed FTRAN LU core (the [`lu_ftran_sparse`](Self::lu_ftran_sparse)
    /// contract, cancel budget included): step-space seeds pre-scattered into `out`,
    /// reachability + sequence-order numeric passes, support returned. Returns `false` on a
    /// cancel with `out` restored to all-zero over what it touched.
    pub(super) fn pk_lu_ftran_sparse(
        &self,
        out: &mut [f64],
        rhs_steps: &[usize],
        support: &mut Vec<usize>,
        budget: usize,
    ) -> bool {
        #[cfg(feature = "ftran-profile")]
        self.st_walk_bump();
        // Under this scheme the sparse route stashes whenever it is armed: the update consumes
        // the pair list directly, so there is no `O(m)` clear to trade against (the reason the
        // carry keeps its sparse stash default-off). An unarmed sparse solve retires the stash.
        if !self.spike_stash_armed.get() {
            self.spike_stash_valid.set(false);
        }
        #[cfg(feature = "ftran-profile")]
        self.pk_f_calls.set(self.pk_f_calls.get() + 1);
        #[cfg(feature = "ftran-profile")]
        let mut pk_t = std::time::Instant::now();
        let mut reach = self.reach.borrow_mut();
        // Under the key-ordered solve the L leg is solved as it is reached, ascending step order.
        let key_order = self.solve_key_order.get();
        let l_cols = &self.l_cols;
        let l_ok = if key_order {
            Self::solve_in_key_order(
                &mut reach,
                self.m,
                false,
                rhs_steps.iter().copied(),
                |k| k,
                |k| k,
                budget,
                |k, q| {
                    // A node solved to an exact zero updates nothing below it, so its children
                    // are not reached through it: a child no nonzero node reaches keeps its entry
                    // value, zero off the seeds, and the values are those of the full closure.
                    let yk = out[k];
                    if yk != 0.0 {
                        let (ix, vx) = l_cols.row(k);
                        for (&step, &mult) in ix.iter().zip(vx) {
                            *out.iget_mut(step as usize) -= mult * yk;
                            q.push(step as usize);
                        }
                    }
                },
            )
        } else if self.solve_reach_in_place.get() {
            Self::reach_dfs_slices(
                &mut reach,
                rhs_steps.iter().copied(),
                |k| self.l_cols.row_idx(k),
                budget,
            )
        } else {
            Self::reach_dfs_budget(
                &mut reach,
                rhs_steps.iter().copied(),
                |k, push| {
                    for &step in self.l_cols.row_idx(k) {
                        push(step as usize);
                    }
                },
                budget,
            )
        };
        if !l_ok {
            // The key-ordered solve has written to what it reached; the reachability pass has not.
            for &k in &reach.topo {
                out[k] = 0.0;
            }
            for &k in rhs_steps {
                out[k] = 0.0;
            }
            return false;
        }
        self.walk_tick(reach.topo.len());
        #[cfg(feature = "ftran-profile")]
        self.pk_f_l_nodes
            .set(self.pk_f_l_nodes.get() + reach.topo.len() as u64);
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_f_l_reach.set(self.pk_f_l_reach.get() + dt);
            pk_t = std::time::Instant::now();
        }
        if !key_order {
            self.pk_order_steps(&mut reach);
            #[cfg(feature = "ftran-profile")]
            {
                let dt = pk_t.elapsed().as_nanos() as u64;
                self.pk_f_l_sort.set(self.pk_f_l_sort.get() + dt);
                pk_t = std::time::Instant::now();
            }
            for idx in 0..reach.topo.len() {
                let k = reach.topo[idx];
                let yk = out[k];
                if yk != 0.0 {
                    let (ix, vx) = self.l_cols.row(k);
                    for (&step, &mult) in ix.iter().zip(vx) {
                        *out.iget_mut(step as usize) -= mult * yk;
                    }
                }
            }
        }
        let mut l_support = self.solve_support_buf.borrow_mut();
        l_support.clear();
        l_support.extend_from_slice(&reach.topo);
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_f_l_num.set(self.pk_f_l_num.get() + dt);
            pk_t = std::time::Instant::now();
        }
        // The eta file forward, membership accumulating (the carry's block; one frame).
        if !self.ft_etas.is_empty() {
            reach.begin();
            for &k in l_support.iter() {
                reach.mark(k);
            }
            for e in 0..self.ft_etas.len() {
                let target = self.ft_etas.target[e] as usize;
                let (ix, vx) = self.ft_etas.mults.row(e);
                let mut hit = reach.seen(target);
                if !hit {
                    hit = ix.iter().any(|&src| reach.seen(src as usize));
                }
                if !hit {
                    continue;
                }
                let mut acc = out[target];
                for (&src, &f) in ix.iter().zip(vx) {
                    acc -= f * out[src as usize];
                }
                out[target] = acc;
                if !reach.seen(target) {
                    reach.mark(target);
                    l_support.push(target);
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_f_eta.set(self.pk_f_eta.get() + dt);
            pk_t = std::time::Instant::now();
        }
        // Sparse spike stash: the pair list over the L/eta support.
        if self.spike_stash_armed.get() {
            self.spike_stash_armed.set(false);
            let mut sp = self.spike_stash_sparse.borrow_mut();
            sp.clear();
            for &k in l_support.iter() {
                let v = out[k];
                if v != 0.0 {
                    sp.push((k as u32, v));
                }
            }
            self.spike_stash_is_sparse.set(true);
            self.spike_stash_valid.set(true);
        }
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_f_stash.set(self.pk_f_stash.get() + dt);
            pk_t = std::time::Instant::now();
        }
        // Per-triangle routing: a dense L support takes the dense U sweep (the dense arm's own
        // loop; `out` is zero off `l_support`, its entry state).
        // entries of the appended (update) columns walked under a nonzero multiplier, for the
        // amortized clock (positions at or past `m` are the updates' appended columns).
        let mut applied = 0usize;
        let appended = self.ap_seq_rows.len().saturating_sub(self.m);
        if let Some(frac) = self.hyper_triangle.get()
            && l_support.len() as f64 > frac * self.m as f64
        {
            self.hyper_triangle_dense_legs
                .set(self.hyper_triangle_dense_legs.get() + 1);
            #[cfg(feature = "ftran-profile")]
            self.pk_f_dense_legs.set(self.pk_f_dense_legs.get() + 1);
            let cols = &self.pk_cols;
            for pos in (0..self.ap_seq_rows.len()).rev() {
                let r = self.ap_seq_rows[pos];
                if r == AP_TOMBSTONE {
                    continue;
                }
                let r = r as usize;
                let x = out[r];
                if x != 0.0 {
                    let x = x / self.ap_seq_pivots[pos];
                    out[r] = x;
                    let (ix, vx) = cols.col(pos);
                    if pos >= self.m {
                        applied += ix.len();
                    }
                    for (&j, &v) in ix.iter().zip(vx) {
                        *out.iget_mut(j as usize) -= v * x;
                    }
                }
            }
            support.clear();
            support.extend((0..self.m).filter(|&b| out[b] != 0.0));
            self.update_tick(self.ft_etas.len(), self.ft_etas.nnz(), appended, applied);
            return true;
        }
        // U back-solve over the reached set, descending sequence order: fill propagates down a
        // column (pivot row → the column's off-pivot rows), so row `r`'s children are its live
        // column's entries.
        let cols = &self.pk_cols;
        // Under the key-ordered solve the U leg is solved as it is reached, descending position.
        let m_rows = self.m;
        let u_ok = if key_order {
            let (row_pos, seq_rows, pivots) =
                (&self.ap_row_pos, &self.ap_seq_rows, &self.ap_seq_pivots);
            Self::solve_in_key_order(
                &mut reach,
                seq_rows.len(),
                true,
                l_support.iter().copied(),
                |r| row_pos[r] as usize,
                |pos| seq_rows[pos] as usize,
                budget,
                |r, q| {
                    let pos = row_pos[r] as usize;
                    let x = out[r] / pivots[pos];
                    out[r] = x;
                    // an exact zero reaches nothing below it, as on the L leg.
                    if x != 0.0 {
                        let (ix, vx) = cols.col(pos);
                        if pos >= m_rows {
                            applied += ix.len();
                        }
                        for (&j, &v) in ix.iter().zip(vx) {
                            *out.iget_mut(j as usize) -= v * x;
                            q.push(j as usize);
                        }
                    }
                },
            )
        } else if self.solve_reach_in_place.get() {
            Self::reach_dfs_slices(
                &mut reach,
                l_support.iter().copied(),
                |r| cols.col_idx(self.ap_row_pos[r] as usize),
                budget,
            )
        } else {
            Self::reach_dfs_budget(
                &mut reach,
                l_support.iter().copied(),
                |r, push| {
                    for &j in cols.col_idx(self.ap_row_pos[r] as usize) {
                        push(j as usize);
                    }
                },
                budget,
            )
        };
        if !u_ok {
            for &k in l_support.iter() {
                out[k] = 0.0;
            }
            if key_order {
                for &k in &reach.topo {
                    out[k] = 0.0;
                }
            }
            return false;
        }
        self.walk_tick(reach.topo.len());
        #[cfg(feature = "ftran-profile")]
        self.pk_f_u_nodes
            .set(self.pk_f_u_nodes.get() + reach.topo.len() as u64);
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_f_u_reach.set(self.pk_f_u_reach.get() + dt);
            pk_t = std::time::Instant::now();
        }
        if key_order {
            // Solved in descending position; the support is listed ascending, as the sort leaves it.
            reach.topo.reverse();
        } else {
            self.pk_order_positions(&mut reach);
            #[cfg(feature = "ftran-profile")]
            {
                let dt = pk_t.elapsed().as_nanos() as u64;
                self.pk_f_u_sort.set(self.pk_f_u_sort.get() + dt);
                pk_t = std::time::Instant::now();
            }
            for idx in (0..reach.topo.len()).rev() {
                let r = reach.topo[idx];
                let pos = self.ap_row_pos[r] as usize;
                let x = out[r] / self.ap_seq_pivots[pos];
                out[r] = x;
                if x != 0.0 {
                    let (ix, vx) = cols.col(pos);
                    if pos >= m_rows {
                        applied += ix.len();
                    }
                    for (&j, &v) in ix.iter().zip(vx) {
                        *out.iget_mut(j as usize) -= v * x;
                    }
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_f_u_num.set(self.pk_f_u_num.get() + dt);
            pk_t = std::time::Instant::now();
        }
        support.clear();
        support.extend_from_slice(&reach.topo);
        self.update_tick(self.ft_etas.len(), self.ft_etas.nnz(), appended, applied);
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_f_out.set(self.pk_f_out.get() + dt);
            pk_t = std::time::Instant::now();
        }
        true
    }

    /// Hyper-sparse packed BTRAN LU core (the [`lu_btran_sparse`](Self::lu_btran_sparse)
    /// contract, cancel budget included). Captures `ρ̂` after the `Uᵀ` leg when armed.
    pub(super) fn pk_lu_btran_sparse(
        &self,
        out: &mut [f64],
        rhs_steps: &[usize],
        support: &mut Vec<usize>,
        budget: usize,
    ) -> bool {
        #[cfg(feature = "ftran-profile")]
        self.st_walk_bump();
        self.spike_stash_armed.set(false);
        self.spike_stash_valid.set(false);
        #[cfg(feature = "ftran-profile")]
        self.pk_b_calls.set(self.pk_b_calls.get() + 1);
        #[cfg(feature = "ftran-profile")]
        let mut pk_t = std::time::Instant::now();
        let mut reach = self.reach.borrow_mut();
        // `Uᵀ` forward solve over the reached set, ascending sequence order: fill propagates
        // along a row view (pivot row → the later columns containing it). Under the key-ordered
        // solve each row is solved as it is reached.
        let key_order = self.solve_key_order.get();
        let (row_pos, seq_rows, pivots, u_rows) = (
            &self.ap_row_pos,
            &self.ap_seq_rows,
            &self.ap_seq_pivots,
            &self.u_rows,
        );
        let u_ok = if key_order {
            Self::solve_in_key_order(
                &mut reach,
                seq_rows.len(),
                false,
                rhs_steps.iter().copied(),
                |r| row_pos[r] as usize,
                |pos| seq_rows[pos] as usize,
                budget,
                |r, q| {
                    let sk = out[r] / pivots[row_pos[r] as usize];
                    out[r] = sk;
                    let (ix, vx) = u_rows.row(r);
                    if sk != 0.0 {
                        for (&c, &v) in ix.iter().zip(vx) {
                            *out.iget_mut(c as usize) -= v * sk;
                            q.push(c as usize);
                        }
                    } else {
                        for &c in ix {
                            q.push(c as usize);
                        }
                    }
                },
            )
        } else if self.solve_reach_in_place.get() {
            Self::reach_dfs_slices(
                &mut reach,
                rhs_steps.iter().copied(),
                |k| self.u_rows.row_idx(k),
                budget,
            )
        } else {
            Self::reach_dfs_budget(
                &mut reach,
                rhs_steps.iter().copied(),
                |k, push| {
                    for &c in self.u_rows.row_idx(k) {
                        push(c as usize);
                    }
                },
                budget,
            )
        };
        if !u_ok {
            // The arm survives a cancel: the dense fallback the caller runs captures instead.
            // The key-ordered solve has written to what it reached; the reach pass has not.
            for &b in &reach.topo {
                out[b] = 0.0;
            }
            for &b in rhs_steps {
                out[b] = 0.0;
            }
            return false;
        }
        self.walk_tick(reach.topo.len());
        #[cfg(feature = "ftran-profile")]
        self.pk_b_u_nodes
            .set(self.pk_b_u_nodes.get() + reach.topo.len() as u64);
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_b_u_reach.set(self.pk_b_u_reach.get() + dt);
            pk_t = std::time::Instant::now();
        }
        if !key_order {
            self.pk_order_positions(&mut reach);
            #[cfg(feature = "ftran-profile")]
            {
                let dt = pk_t.elapsed().as_nanos() as u64;
                self.pk_b_u_sort.set(self.pk_b_u_sort.get() + dt);
                pk_t = std::time::Instant::now();
            }
            for idx in 0..reach.topo.len() {
                let r = reach.topo[idx];
                let pos = self.ap_row_pos[r] as usize;
                let sk = out[r] / self.ap_seq_pivots[pos];
                out[r] = sk;
                if sk != 0.0 {
                    let (ix, vx) = self.u_rows.row(r);
                    for (&c, &v) in ix.iter().zip(vx) {
                        *out.iget_mut(c as usize) -= v * sk;
                    }
                }
            }
        }
        let mut u_support = self.solve_support_buf.borrow_mut();
        u_support.clear();
        u_support.extend_from_slice(&reach.topo);
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_b_u_num.set(self.pk_b_u_num.get() + dt);
            pk_t = std::time::Instant::now();
        }
        // An unarmed BTRAN retires the pivotal-row stash; an armed one refreshes it.
        self.pk_rho_seed.set(PK_NONE);
        self.pk_capture_rho(out, u_support.iter().copied());
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_b_rho.set(self.pk_b_rho.get() + dt);
            pk_t = std::time::Instant::now();
        }
        // The etas reversed + transposed, membership accumulating.
        if !self.ft_etas.is_empty() {
            reach.begin();
            for &k in u_support.iter() {
                reach.mark(k);
            }
            for e in (0..self.ft_etas.len()).rev() {
                let target = self.ft_etas.target[e] as usize;
                if !reach.seen(target) {
                    continue;
                }
                let yt = out[target];
                if yt == 0.0 {
                    continue;
                }
                let (ix, vx) = self.ft_etas.mults.row(e);
                for (&src, &f) in ix.iter().zip(vx) {
                    let src = src as usize;
                    out[src] -= f * yt;
                    if !reach.seen(src) {
                        reach.mark(src);
                        u_support.push(src);
                    }
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_b_eta.set(self.pk_b_eta.get() + dt);
            pk_t = std::time::Instant::now();
        }
        // `Lᵀ` back-solve: per-triangle routing, else reachability over the L column view.
        if let Some(frac) = self.hyper_triangle.get()
            && u_support.len() as f64 > frac * self.m as f64
        {
            self.hyper_triangle_dense_legs
                .set(self.hyper_triangle_dense_legs.get() + 1);
            #[cfg(feature = "ftran-profile")]
            self.pk_b_dense_legs.set(self.pk_b_dense_legs.get() + 1);
            for k in (0..self.m).rev() {
                let mut acc = out[k];
                let (ix, vx) = self.l_cols.row(k);
                for (&step, &mult) in ix.iter().zip(vx) {
                    acc -= mult * out.iget(step as usize);
                }
                out[k] = acc;
            }
            support.clear();
            support.extend((0..self.m).filter(|&k| out[k] != 0.0));
            return true;
        }
        // Under the key-ordered solve each step is solved as it is reached, greatest first: a
        // step's value pulls from later steps only, all solved before it.
        let (l_cols, l_col_adj) = (&self.l_cols, &self.l_col_adj);
        let l_ok = if key_order {
            Self::solve_in_key_order(
                &mut reach,
                self.m,
                true,
                u_support.iter().copied(),
                |k| k,
                |k| k,
                budget,
                |k, q| {
                    let mut acc = out[k];
                    let (ix, vx) = l_cols.row(k);
                    for (&step, &mult) in ix.iter().zip(vx) {
                        acc -= mult * out.iget(step as usize);
                    }
                    out[k] = acc;
                    for &j in &l_col_adj[k] {
                        q.push(j);
                    }
                },
            )
        } else if self.solve_reach_in_place.get() {
            Self::reach_dfs_slices(
                &mut reach,
                u_support.iter().copied(),
                |s| self.l_col_adj[s].as_slice(),
                budget,
            )
        } else {
            Self::reach_dfs_budget(
                &mut reach,
                u_support.iter().copied(),
                |s, push| {
                    for &k in &self.l_col_adj[s] {
                        push(k);
                    }
                },
                budget,
            )
        };
        if !l_ok {
            for &b in u_support.iter() {
                out[b] = 0.0;
            }
            if key_order {
                for &b in &reach.topo {
                    out[b] = 0.0;
                }
            }
            return false;
        }
        self.walk_tick(reach.topo.len());
        #[cfg(feature = "ftran-profile")]
        self.pk_b_l_nodes
            .set(self.pk_b_l_nodes.get() + reach.topo.len() as u64);
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_b_l_reach.set(self.pk_b_l_reach.get() + dt);
            pk_t = std::time::Instant::now();
        }
        if key_order {
            // Solved greatest step first; the support is listed ascending, as the sort leaves it.
            reach.topo.reverse();
        } else {
            self.pk_order_steps(&mut reach);
            #[cfg(feature = "ftran-profile")]
            {
                let dt = pk_t.elapsed().as_nanos() as u64;
                self.pk_b_l_sort.set(self.pk_b_l_sort.get() + dt);
                pk_t = std::time::Instant::now();
            }
            for idx in (0..reach.topo.len()).rev() {
                let k = reach.topo[idx];
                let mut acc = out[k];
                let (ix, vx) = self.l_cols.row(k);
                for (&step, &mult) in ix.iter().zip(vx) {
                    acc -= mult * out.iget(step as usize);
                }
                out[k] = acc;
            }
        }
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_b_l_num.set(self.pk_b_l_num.get() + dt);
            pk_t = std::time::Instant::now();
        }
        support.clear();
        support.extend_from_slice(&reach.topo);
        #[cfg(feature = "ftran-profile")]
        {
            let dt = pk_t.elapsed().as_nanos() as u64;
            self.pk_b_out.set(self.pk_b_out.get() + dt);
            pk_t = std::time::Instant::now();
        }
        true
    }

    /// **Scheme structural invariants** (debug builds; after every refactorize and committed
    /// update): the live positions' pivot rows are a bijection onto `0..m` with `ap_row_pos` their
    /// exact inverse; every row-view entry names a live column pivotal **later** than its row and
    /// is mirrored **bitwise** in that column's packed run; the two sides carry the same entry
    /// count.
    #[cfg(debug_assertions)]
    pub(super) fn pk_debug_assert_consistent(&self) {
        let m = self.m;
        let mut live = 0usize;
        for (pos, &r) in self.ap_seq_rows.iter().enumerate() {
            if r == AP_TOMBSTONE {
                assert_eq!(
                    self.pk_cols.col_idx(pos).len(),
                    0,
                    "tombstoned position {pos} still holds entries"
                );
                continue;
            }
            live += 1;
            assert_eq!(
                self.ap_row_pos[r as usize] as usize, pos,
                "ap_row_pos is not the inverse of the live sequence at position {pos}"
            );
        }
        assert_eq!(live, m, "live sequence positions must number exactly m");
        assert_eq!(self.pk_cols.len(), self.ap_seq_rows.len());
        let full_mirror = m <= 256;
        let mut row_entries = 0usize;
        for j in 0..m {
            let (ix, vx) = self.u_rows.row(j);
            row_entries += ix.len();
            for (&c, &v) in ix.iter().zip(vx) {
                let c = c as usize;
                let pos_c = self.ap_row_pos[c] as usize;
                assert_eq!(
                    self.ap_seq_rows[pos_c] as usize, c,
                    "row {j} references column {c}, which is not live"
                );
                assert!(
                    self.ap_row_pos[j] < pos_c as u32,
                    "triangularity violated: row {j} (pos {}) inside column {c} (pos {pos_c})",
                    self.ap_row_pos[j]
                );
                if full_mirror {
                    let (cix, cvx) = self.pk_cols.col(pos_c);
                    assert!(
                        cix.iter()
                            .zip(cvx)
                            .any(|(&jj, &vv)| jj as usize == j && vv.to_bits() == v.to_bits()),
                        "row-view entry (row {j}, column {c}) missing from the packed store"
                    );
                }
            }
        }
        assert_eq!(
            row_entries,
            self.pk_cols.total_nnz(),
            "row view and packed store disagree on the total entry count"
        );
    }
}
