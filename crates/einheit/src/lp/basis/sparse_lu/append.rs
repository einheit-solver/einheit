//! **The append FT-update scheme** — an alternative to the default bump retriangularization. It
//! implements the Forrest–Tomlin update (Forrest & Tomlin 1972) in an append-only form. It adopts
//! sequence-end semantics — an append-only pivot sequence + tombstone lookup — rather than a
//! hand-derived bounded-window hybrid.
//!
//! ## The scheme
//!
//! Per update, with `p` the leaving row (U-frame row id `r = col_step[leaving]`), `d_p` the old
//! pivot and `α = (B⁻¹a_q)_p` the simplex pivot element:
//!
//! 1. **Delete** the pivotal row `r` from every column store and the pivotal column (pivot row
//!    `r`) from every row store — pure removals, no elimination arithmetic.
//! 2. **Append** the spike `s = F⁻¹L⁻¹a_q` (the entering column pushed through `L` and the
//!    accumulated eta file — the same partial FTRAN the default `ft_update` computes) as a new
//!    column at the **end of the pivot sequence**, pivot value `d_p·α`, off-pivot entries `s_j` (`j
//!    ≠ r`; `s_r` is absorbed by the eta below).
//! 3. **Externalize** the pivotal row as a product-form eta: with `ρ̂ = U⁻ᵀe_r` (the *partial*
//!    BTRAN — after the `Uᵀ` leg only), append the eta `target = r`, multipliers `f_j = −ρ̂_j·d_p`
//!    to the shared [`FtEtaFile`]. Its application loops are **identical** to the default scheme's
//!    forward / reversed-transposed eta loops; only what fills the eta differs.
//!
//! The identity `E·U' = Û` (elementary row-eta `E = I + e_r gᵀ`, `g_j = −d_p·ρ̂_j`; `U'` the
//! deleted-and-appended factor; `Û` the column-replaced one) makes this exact — **U never gains
//! fill from an update**. The default bump retriangularization is what injects chain-monotone fill
//! into U; the trade is a growing eta stream, bounded by the same eta budget / synthetic clock.
//!
//! ## Frames (what stays frozen)
//!
//! Row ids are **base elimination steps** (`0..m`) forever: a deleted pivot row re-enters as the
//! appended column's pivot, so the live columns' pivot rows are always a bijection onto `0..m` and
//! only **sequence positions** grow (`m + updates`, tombstones marking the dead ones). Nothing is
//! ever relabelled: `piv_row`/`piv_col`/`row_step`/`col_step` stay frozen, `u_perm` stays identity
//! (never composed), and the entering variable keeps the leaving variable's basis identity exactly
//! as the default scheme's bookkeeping does. The **column stores** are the maintained dual store
//! (`u_col_adj` + value lane) for base positions and [`SparseLu::ap_spike_cols`] for appended ones;
//! the **row store** is `u_rows` itself, its entry ids readable as *column pivot-row ids* (base
//! column `s` has pivot row `s`, so the base entries are already in that vocabulary — the
//! live-column bijection keeps the id space unambiguous).
//!
//! ## ρ̂ is computed at update time (a deliberate design deviation from HiGHS's own approach)
//!
//! HiGHS records ρ̂ as a pack **inside** its own BTRAN call (between the `Uᵀ` and eta-file legs) and consumes
//! it at the update — zero extra work, but the pack is *factorization-level* state: a mid-iteration
//! refactorize (the drift guard's recovery) invalidates it even though the full `ρ = B⁻ᵀe_p`
//! stays valid. Increment 2 instead computes ρ̂ inside the update with a hyper-sparse `Uᵀ`-leg
//! solve seeded `e_r` ([`SparseLu::ap_pivotal_row_etas`]) — always against the current `U`, so the
//! staleness class is structurally absent, and the scheme lives entirely behind plain
//! [`Basis::update`](crate::lp::basis::Basis::update) (both simplex drivers and every property test
//! reach it with no driver plumbing). The BTRAN-pack form is the recorded follow-up optimization
//! once the micro-gate sizes the update's cost.
//!
//! Not bit-identical to the default scheme even at a fresh factor (the U legs run sequence-order
//! column/row scatters — a different FP association), so the scheme is tested for the same optimum
//! (`ft_scheme_append_gate`), never for identical bits.
// **The append FT-update scheme** (dual-store phase 3) — the raced challenger
// beside the carry's bump retriangularization. It implements the Forrest–Tomlin update (Forrest &
// Tomlin 1972) in an append-only form, the same approach HiGHS takes. It adopts sequence-end
// semantics — an append-only pivot sequence + tombstone lookup — rather than a hand-derived
// bounded-window hybrid.
//
// 2. **Append** the spike `s = F⁻¹L⁻¹a_q` (the entering column pushed through `L` and the
//    accumulated eta file — the same partial FTRAN the carry's `ft_update` computes) as a new
//    column at the **end of the pivot sequence**, pivot value `d_p·α`, off-pivot entries `s_j`
//    (`j ≠ r`; `s_r` is absorbed by the eta below).
//
// 3. **Externalize** the pivotal row as a product-form eta: with `ρ̂ = U⁻ᵀe_r` (the *partial*
//    BTRAN — after the `Uᵀ` leg only, the same partial-BTRAN pack HiGHS forms mid-solve), append the eta
//    `target = r`, multipliers `f_j = −ρ̂_j·d_p` to the shared [`FtEtaFile`]. Its application
//    loops are **identical** to the carry's (HiGHS's FT apply loops ≡ our forward / reversed-
//    transposed eta loops); only what fills the eta differs.
//
// The identity `E·U' = Û` (elementary row-eta `E = I + e_r gᵀ`, `g_j = −d_p·ρ̂_j`; `U'` the
// deleted-and-appended factor; `Û` the column-replaced one) makes this exact — **U never gains
// fill from an update**. The carry's bump retriangularization is what injects the chain-monotone
// fill the probes measured as the entire U-leg premium (1.76×/2.49×/3.6× at K=1/25/~170);
// the trade is a growing eta stream, bounded by the same eta budget / synthetic clock.
//
// Row ids are **base elimination steps** (`0..m`) forever: a deleted pivot row re-enters as the
// appended column's pivot, so the live columns' pivot rows are always a bijection onto `0..m` and
// only **sequence positions** grow (`m + updates`, tombstones marking the dead ones). Nothing is
// ever relabelled: `piv_row`/`piv_col`/`row_step`/`col_step` stay frozen, `u_perm` stays identity
// (never composed), and the entering variable keeps the leaving variable's basis identity exactly
// as the carry's bookkeeping does. The **column stores** are the maintained dual store
// (`u_col_adj` + value lane) for base positions and [`SparseLu::ap_spike_cols`] for appended
// ones; the **row store** is `u_rows` itself, its entry ids readable as *column pivot-row ids*
// (base column `s` has pivot row `s`, so the base entries are already in that vocabulary — the
// live-column bijection keeps the id space unambiguous).
//
// NOT bit-identical to the carry even at a fresh factor (the U legs run sequence-order
// column/row scatters — a different FP association), so the scheme is same-optimum-gated
// (`ft_scheme_append_gate`), never fingerprint-gated.

use super::*;
use crate::lp::unchecked::IndexUnchecked;

impl SparseLu {
    /// Reset the scheme's sequence state after a successful from-scratch factorization: positions
    /// `0..m` are the base factor (identity sequence, pivots = `diag`), no appended columns, no
    /// tombstones. No-op under the default scheme (the `ap_*` state stays empty).
    // Reset the scheme's sequence state after a successful from-scratch factorization: positions
    // `0..m` are the base factor (identity sequence, pivots = `diag`), no appended columns, no
    // tombstones. No-op under the carry scheme (the `ap_*` state stays empty).
    pub(super) fn ap_reset_after_refactorize(&mut self) {
        if self.ft_scheme != FtScheme::Append {
            return;
        }
        let m = self.m;
        self.ap_seq_rows.clear();
        self.ap_seq_rows.extend(0..m as u32);
        self.ap_seq_pivots.clear();
        self.ap_seq_pivots.extend_from_slice(&self.diag);
        self.ap_row_pos.clear();
        self.ap_row_pos.extend(0..m as u32);
        self.ap_spike_cols.clear();
    }

    /// The off-pivot entries of the live column at sequence position `pos`: the maintained dual
    /// store's column (base position — `pos` doubles as the column step, since base columns never
    /// move) or the appended-column arena (position `≥ m`). `adj` is the caller-held borrow of
    /// `u_col_adj` (one borrow per solve, not per step).
    #[inline]
    fn ap_col<'a>(&'a self, adj: &'a FlatAdj, pos: usize) -> (&'a [u32], &'a [f64]) {
        if pos < self.m {
            (adj.row(pos), adj.row_vals(pos))
        } else {
            self.ap_spike_cols.row(pos - self.m)
        }
    }

    /// One **append-scheme** basis update: replace the basis column of the variable leaving at row
    /// `leaving` with the raw entering column, by sequence-end delete/append plus a product-form
    /// pivotal-row eta — zero U fill, no elimination arithmetic. Returns `false` (factorization
    /// untouched) when the new pivot `d_p·α` is numerically unusable; the driver then refactorizes,
    /// exactly as with the default scheme.
    ///
    /// `ftran_col` is the entering column's full FTRAN image (`α = ftran_col[leaving]`);
    /// `aq_rows`/`aq_vals` the raw `a_q` — the same input surface as the default `ft_update`, so
    /// the scheme slots behind the unchanged [`Basis::update`](crate::lp::basis::Basis::update)
    /// seam.
    // One **append-scheme** basis update: replace the basis column of the variable
    // leaving at row `leaving` with the raw entering column, by sequence-end delete/append plus a
    // product-form pivotal-row eta — zero U fill, no elimination arithmetic. Returns `false`
    // (factorization untouched) when the new pivot `d_p·α` is numerically unusable; the driver
    // then refactorizes, exactly as with the carry.
    //
    // `ftran_col` is the entering column's full FTRAN image (`α = ftran_col[leaving]`);
    // `aq_rows`/`aq_vals` the raw `a_q` — the same input surface as the carry's `ft_update`, so the
    // scheme slots behind the unchanged [`Basis::update`](crate::lp::basis::Basis::update) seam.
    pub(super) fn ap_update(
        &mut self,
        leaving: usize,
        ftran_col: &[f64],
        aq_rows: &[u32],
        aq_vals: &[f64],
    ) -> bool {
        let m = self.m;
        debug_assert!(
            self.factorized,
            "append update against an unfactorized basis"
        );
        debug_assert!(
            self.u_col_adj_valid.get(),
            "the append scheme requires the maintained column store (built at refactorize, \
             kept exact by the scheme's own deletions)"
        );
        let r = self.col_step[leaving];
        let q_pos = self.ap_row_pos[r] as usize;
        let d_p = self.ap_seq_pivots[q_pos];
        let alpha = ftran_col[leaving];
        let d_new = d_p * alpha;
        if d_new.abs() <= ZERO_PIVOT {
            return false; // unusable new pivot — the driver refactorizes (the carry's idiom)
        }

        // --- ρ̂ etas (read-only phase): f_j = −ρ̂_j·d_p over ρ̂ = U⁻ᵀe_r's support, j ≠ r. ---
        let mut mults = std::mem::take(&mut self.ft_mults);
        self.ap_pivotal_row_etas(r, d_p, &mut mults);

        // --- spike s = F⁻¹ L⁻¹ P a_q (read-only phase — the carry ft_update's exact preamble:
        //     seed in base step space, forward-solve L, push through the accumulated etas). ---
        let mut spike = std::mem::take(&mut self.ft_spike);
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
        // The spike's off-pivot support (`s_r` is absorbed by the eta — the E·U' = Û identity —
        // and the pivot slot carries `d_p·α` instead). O(m) scan, the same order the carry's
        // bump-extent scan pays.
        let mut supp = std::mem::take(&mut self.ft_acc_support);
        supp.clear();
        for (j, &v) in spike.iter().enumerate() {
            if v != 0.0 && j != r {
                supp.push(j);
            }
        }

        // Scheme-internal transcription contract (debug builds): ρ̂ᵀs must reproduce the pivot α
        // (the ADR 0020 (the alpha cross-check is the dual spine's drift signal) identity read through the update's own inputs — with ρ̂_r = 1/d_p and
        // f_j = −ρ̂_j·d_p, ρ̂ᵀs = (s_r − Σ f_j·s_j)/d_p). Binds the freshly computed ρ̂, the spike,
        // and the caller's α to the SAME basis in one shot; scoped past numerically degenerate
        // pivots, where both readings are cancellation noise (the seam finding).
        #[cfg(debug_assertions)]
        {
            let mut dot = spike[r];
            for &(j, f) in &mults {
                dot -= f * spike[j];
            }
            let alpha_row = dot / d_p;
            if alpha.abs().min(alpha_row.abs()) > 1e-9 {
                let band = 1e-5 * alpha.abs().max(alpha_row.abs());
                debug_assert!(
                    (alpha_row - alpha).abs() <= band,
                    "append contract violated: rho-hat^T s = {alpha_row} vs alpha = {alpha}"
                );
            }
        }

        // --- COMMIT (all mutation from here; the bails above left the factorization untouched) ---

        // **The invariant that makes this scheme safe under the ANCHORED column store.**
        // Two mutations below read `u_col_adj` in the carry's frame: the pivotal-row delete calls
        // `FlatAdj::remove`, a binary search that assumes the sorted invariant the anchored store
        // drops, and the pivotal-column delete feeds an adjacency label straight to `u_rows` as a
        // U-position. Both are correct **iff** `u_perm` is the identity — which it is under this
        // scheme, because `ap_update` never composes a permutation and `ft_update` (the only writer
        // that would) never runs here. That is a real coupling between two independent seams, so
        // assert it rather than leave it to a comment: if a future change ever lets a permutation
        // reach this path, this fires instead of silently corrupting a column list.
        debug_assert!(
            !self.column_driven_anchor || self.u_perm.iter().enumerate().all(|(i, &b)| i == b),
            ": the append scheme's u_col_adj mutations assume label == U-position == base, \
             which holds only while u_perm is the identity — it is not, and the anchored store is on"
        );

        // Delete the pivotal ROW `r` from every column containing it (row `r`'s own row view
        // enumerates exactly those columns), then empty the row view — row `r` re-enters below as
        // the appended column's pivot with no later columns referencing it yet.
        for e in 0..self.u_rows.row_len(r) {
            let c = self.u_rows.row_idx(r)[e] as usize;
            let pos_c = self.ap_row_pos[c] as usize;
            if pos_c < m {
                debug_assert_eq!(pos_c, c, "base columns never move");
                self.u_col_adj.borrow_mut().remove(c, r as u32);
            } else {
                let ok = self.ap_spike_cols.remove_entry(pos_c - m, r);
                debug_assert!(ok, "column store missing the pivotal-row entry");
            }
        }
        self.u_rows.truncate_row(r, 0);

        // Delete the pivotal COLUMN (pivot row `r`, position `q_pos`) from every row view it
        // appears in, then empty its store and tombstone the position.
        if q_pos < m {
            debug_assert_eq!(q_pos, r, "base columns never move");
            let adj = self.u_col_adj.borrow();
            for e in 0..adj.row(r).len() {
                let j = adj.row(r)[e] as usize;
                drop_entry(&mut self.u_rows, j, r);
            }
            drop(adj);
            self.u_col_adj.borrow_mut().clear_col(r);
        } else {
            let app = q_pos - m;
            for e in 0..self.ap_spike_cols.row_len(app) {
                let j = self.ap_spike_cols.row_idx(app)[e] as usize;
                drop_entry(&mut self.u_rows, j, r);
            }
            self.ap_spike_cols.truncate_row(app, 0);
        }
        self.ap_seq_rows[q_pos] = AP_TOMBSTONE;

        // Append the spike column at the sequence end: pivot row `r`, pivot `d_p·α`, off-pivot
        // entries `s_j` — written to the appended-column arena AND to each row's view (both sides
        // stay exact; no value is ever rewritten under this scheme).
        let new_pos = self.ap_seq_rows.len();
        debug_assert_eq!(
            self.ap_spike_cols.off.len(),
            new_pos - m,
            "appended arena misaligned"
        );
        self.ap_seq_rows.push(r as u32);
        self.ap_seq_pivots.push(d_new);
        self.ap_row_pos[r] = new_pos as u32;
        let mut col = std::mem::take(&mut self.ft_bump_row);
        col.clear();
        col.extend(supp.iter().map(|&j| (j, spike[j])));
        self.ap_spike_cols.push_row(&col);
        for &(j, v) in &col {
            self.u_rows.append_entry(j, r, v);
        }

        // The product-form eta (the shared file — application loops identical to the carry's).
        self.ft_etas.push(r, &mults);
        self.ap_updates.set(self.ap_updates.get() + 1);

        // Hand every pooled buffer back (the discipline — the hot cadence allocates nothing
        // once warm).
        self.ft_mults = mults;
        self.ft_spike = spike;
        self.ft_acc_support = supp;
        self.ft_bump_row = col;

        #[cfg(debug_assertions)]
        self.ap_debug_assert_consistent();
        true
    }

    /// Compute the pivotal-row eta multipliers `f_j = −ρ̂_j·d_p` (`j ≠ r`) from
    /// `ρ̂ = U⁻ᵀe_r`, by a hyper-sparse `Uᵀ`-leg solve seeded `e_r`: reachability over the row
    /// views from `r` (every reached row is pivotal at position `≥ row_pos[r]` — the earlier
    /// prefix is structurally zero, which is also why `ρ̂_r = 1/d_p` exactly), then the ascending-
    /// sequence scatter over the reached set only. `O(nnz touched)`; allocation-free (the solve
    /// scratch pools).
    pub(super) fn ap_pivotal_row_etas(&self, r: usize, d_p: f64, mults: &mut Vec<(usize, f64)>) {
        let mut reach = self.reach.borrow_mut();
        let mut work = self.sparse_work.borrow_mut();
        Self::reach_dfs(&mut reach, std::iter::once(r), |k, push| {
            for &c in self.u_rows.row_idx(k) {
                push(c as usize);
            }
        });
        reach.topo.sort_unstable_by_key(|&j| self.ap_row_pos[j]);
        // `sparse_work` carries no all-zero guarantee (the routed dense fallbacks leave their full
        // result in it by design) — zero exactly the slots this solve will touch, then seed.
        for &j in reach.topo.iter() {
            work[j] = 0.0;
        }
        work[r] = 1.0;
        for idx in 0..reach.topo.len() {
            let j = reach.topo[idx];
            let pos = self.ap_row_pos[j] as usize;
            let sj = work[j] / self.ap_seq_pivots[pos];
            work[j] = sj;
            if sj != 0.0 {
                let (ix, vx) = self.u_rows.row(j);
                for (&c, &v) in ix.iter().zip(vx) {
                    work[c as usize] -= v * sj;
                }
            }
        }
        mults.clear();
        for &j in reach.topo.iter() {
            let v = work[j];
            work[j] = 0.0; // restore the shared scratch to all-zero
            if j != r && v != 0.0 {
                mults.push((j, -v * d_p));
            }
        }
    }

    // --- the scheme's solve arms -----------------------------------------------------------------
    //
    // L, the permutation seeds, the fused original-index scatters, and the eta-application loops
    // are the carry's exact shapes; only the U legs differ — sequence-order scatters over the
    // dual/appended column stores (FTRAN, descending) and the row views (BTRAN, ascending), with
    // tombstone skips and `ap_seq_pivots` as the diagonal. No `u_perm` gathers anywhere: the
    // scheme never permutes the U side, so everything lives in one (base-step) frame.
    //
    // **Unchecked accesses**: every index below is a base row id (`< m`, by
    // factorization construction — the same writer-side invariant `solve.rs` documents), a
    // sequence position (`< ap_seq_rows.len()`, the loop bound), or `piv_row`/`piv_col[k]` with
    // `k < m`; the entry `debug_assert!`s pin the buffer lengths once per solve.

    /// Dense scheme FTRAN: solve `B x = rhs` under the append factorization
    /// (`x = U'⁻¹ F⁻¹ L⁻¹ P rhs`), writing the original-column-indexed result into `out`.
    pub(super) fn ap_lu_ftran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        debug_assert!(rhs.len() >= m, "ap_lu_ftran: rhs shorter than m");
        debug_assert!(out.len() >= m, "ap_lu_ftran: out shorter than m");
        debug_assert!(self.piv_row.len() >= m && self.piv_col.len() >= m);
        if !self.factorized {
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        debug_assert!(self.u_col_adj_valid.get());
        // a dense solve walks every row: `m` units of the factorization's work count.
        self.work_tick(m);
        #[cfg(feature = "ftran-profile")]
        let solve_t0 = std::time::Instant::now();
        // Permutation seed (the carry's exact shape).
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        for k in 0..m {
            // SAFETY: `k < m`; `piv_row[k] ∈ 0..m` by construction; lengths pinned at entry.
            out.iset(k, rhs.iget(self.piv_row.iget(k)));
        }
        #[cfg(feature = "ftran-profile")]
        self.seed_nanos
            .set(self.seed_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        // L forward solve (the carry's exact loop).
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
        // The product-form etas, forward (the carry's exact loop — no `u_perm` gather around it:
        // the scheme's frames coincide).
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
        // U back-solve in **descending sequence order** (the same shape HiGHS's own FTRAN U-solve uses): finalize
        // `x_r = out[r]/d_pos`, scatter down the column — every off-pivot row of a column is
        // pivotal earlier, so descending positions finalize each row before anything reads it,
        // and the fused original-column scatter (`work[piv_col[r]]`) rides the finalization.
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let mut work = self.work.borrow_mut();
        self.work_clean.set(false);
        let adj = self.u_col_adj.borrow();
        for pos in (0..self.ap_seq_rows.len()).rev() {
            let r = self.ap_seq_rows.iget(pos);
            if r == AP_TOMBSTONE {
                continue;
            }
            let r = r as usize;
            // SAFETY: `r < m` (a live pivot row id); `pos < ap_seq_pivots.len()` (parallel array).
            let x = out.iget(r);
            if x != 0.0 {
                let x = x / self.ap_seq_pivots.iget(pos);
                out.iset(r, x);
                work.iset(self.piv_col.iget(r), x);
                let (ix, vx) = self.ap_col(&adj, pos);
                for (&j, &v) in ix.iter().zip(vx) {
                    *out.iget_mut(j as usize) -= v * x;
                }
            } else {
                work.iset(self.piv_col.iget(r), 0.0);
            }
        }
        drop(adj);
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

    /// Dense scheme BTRAN: solve `Bᵀ y = rhs` (`y = Pᵀ L⁻ᵀ F⁻ᵀ U'⁻ᵀ Qᵀ rhs`), writing the
    /// original-row-indexed result into `out`.
    pub(super) fn ap_lu_btran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        debug_assert!(rhs.len() >= m, "ap_lu_btran: rhs shorter than m");
        debug_assert!(out.len() >= m, "ap_lu_btran: out shorter than m");
        if !self.factorized {
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        // a dense solve walks every row: `m` units of the factorization's work count.
        self.work_tick(m);
        #[cfg(feature = "ftran-profile")]
        let solve_t0 = std::time::Instant::now();
        // Column-space permutation seed (the carry's exact shape).
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        for k in 0..m {
            out.iset(k, rhs.iget(self.piv_col.iget(k)));
        }
        #[cfg(feature = "ftran-profile")]
        self.seed_nanos
            .set(self.seed_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        // `Uᵀ` forward solve in **ascending sequence order** (the same shape HiGHS's own BTRAN U-solve uses): finalize
        // `s_r = out[r]/d_pos`, scatter along the row view — the scatter targets (column pivot-row
        // ids) are all pivotal later, so ascending positions finalize before anything reads.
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
        // The product-form etas, reversed + transposed (the carry's exact loop; no `u_perm`
        // scatter after — one frame).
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
        // `Lᵀ` back-solve with the fused original-row scatter (the carry's exact loop).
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

    /// Hyper-sparse scheme FTRAN LU core (the [`lu_ftran_sparse`](Self::lu_ftran_sparse) sibling,
    /// same contract): step-space seeds pre-scattered into `out`, reachability + sequence-order
    /// numeric passes, support returned.
    pub(super) fn ap_lu_ftran_sparse(
        &self,
        out: &mut [f64],
        rhs_steps: &[usize],
        support: &mut Vec<usize>,
    ) {
        debug_assert!(self.u_col_adj_valid.get());
        let mut reach = self.reach.borrow_mut();
        // L reach + numeric (the carry's exact blocks).
        Self::reach_dfs(&mut reach, rhs_steps.iter().copied(), |k, push| {
            for &step in self.l_cols.row_idx(k) {
                push(step as usize);
            }
        });
        reach.topo.sort_unstable();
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
        let mut l_support = self.solve_support_buf.borrow_mut();
        l_support.clear();
        l_support.extend_from_slice(&reach.topo);
        // The product-form etas forward, membership accumulating (the carry's block, without the
        // `u_perm` gather prologue — the frames coincide under this scheme).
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
        // U back-solve over the reached set, descending sequence order: fill propagates down a
        // column (pivot row → the column's off-pivot rows), so the reachability children of row
        // `r` are its live column's entries.
        let adj = self.u_col_adj.borrow();
        Self::reach_dfs(&mut reach, l_support.iter().copied(), |r, push| {
            let (ix, _) = self.ap_col(&adj, self.ap_row_pos[r] as usize);
            for &j in ix {
                push(j as usize);
            }
        });
        reach.topo.sort_unstable_by_key(|&r| self.ap_row_pos[r]);
        for idx in (0..reach.topo.len()).rev() {
            let r = reach.topo[idx];
            let pos = self.ap_row_pos[r] as usize;
            let x = out[r] / self.ap_seq_pivots[pos];
            out[r] = x;
            if x != 0.0 {
                let (ix, vx) = self.ap_col(&adj, pos);
                for (&j, &v) in ix.iter().zip(vx) {
                    *out.iget_mut(j as usize) -= v * x;
                }
            }
        }
        drop(adj);
        support.clear();
        support.extend_from_slice(&reach.topo);
    }

    /// Hyper-sparse scheme BTRAN LU core (the [`lu_btran_sparse`](Self::lu_btran_sparse) sibling,
    /// same contract).
    pub(super) fn ap_lu_btran_sparse(
        &self,
        out: &mut [f64],
        rhs_steps: &[usize],
        support: &mut Vec<usize>,
    ) {
        let mut reach = self.reach.borrow_mut();
        // `Uᵀ` forward solve over the reached set, ascending sequence order: fill propagates along
        // a row view (pivot row → the later columns containing it), the same edge enumeration as
        // the carry — only the processing order and the pivot array differ.
        Self::reach_dfs(&mut reach, rhs_steps.iter().copied(), |k, push| {
            for &c in self.u_rows.row_idx(k) {
                push(c as usize);
            }
        });
        reach.topo.sort_unstable_by_key(|&r| self.ap_row_pos[r]);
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
        let mut u_support = self.solve_support_buf.borrow_mut();
        u_support.clear();
        u_support.extend_from_slice(&reach.topo);
        // The product-form etas reversed + transposed, membership accumulating (the carry's
        // block; no `u_perm` scatter after).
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
        // `Lᵀ` back-solve by reachability over the L column view (the carry's exact blocks).
        Self::reach_dfs(&mut reach, u_support.iter().copied(), |s, push| {
            for &k in &self.l_col_adj[s] {
                push(k);
            }
        });
        reach.topo.sort_unstable();
        for idx in (0..reach.topo.len()).rev() {
            let k = reach.topo[idx];
            let mut acc = out[k];
            let (ix, vx) = self.l_cols.row(k);
            for (&step, &mult) in ix.iter().zip(vx) {
                acc -= mult * out.iget(step as usize);
            }
            out[k] = acc;
        }
        support.clear();
        support.extend_from_slice(&reach.topo);
    }

    /// **Scheme structural invariants** (debug builds; run after every committed update): the live
    /// positions' pivot rows are a bijection onto `0..m` with `ap_row_pos` their exact inverse;
    /// every row-view entry names a live column pivotal **later** than its row (triangularity in
    /// sequence order — exactly what the delete-pivotal-row step preserves) and is mirrored
    /// **bitwise** in that column's store; and the two sides carry the same entry count (with the
    /// per-entry containment, a bijection — no orphaned column entry either).
    #[cfg(debug_assertions)]
    pub(super) fn ap_debug_assert_consistent(&self) {
        let m = self.m;
        let mut live = 0usize;
        for (pos, &r) in self.ap_seq_rows.iter().enumerate() {
            if r == AP_TOMBSTONE {
                continue;
            }
            live += 1;
            assert_eq!(
                self.ap_row_pos[r as usize] as usize, pos,
                "ap_row_pos is not the inverse of the live sequence at position {pos}"
            );
        }
        assert_eq!(live, m, "live sequence positions must number exactly m");
        // The per-entry bitwise mirror scan is O(nnz × column length) — exhaustive on the
        // property-test sizes, quadratic pain on a debug hard-tier heavy; the liveness /
        // triangularity / totals checks below stay on at every size.
        let full_mirror = m <= 256;
        let adj = self.u_col_adj.borrow();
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
                    let (cix, cvx) = self.ap_col(&adj, pos_c);
                    assert!(
                        cix.iter()
                            .zip(cvx)
                            .any(|(&jj, &vv)| jj as usize == j && vv.to_bits() == v.to_bits()),
                        "row-view entry (row {j}, column {c}) missing from the column store"
                    );
                }
            }
        }
        let mut col_entries = 0usize;
        for (pos, &r) in self.ap_seq_rows.iter().enumerate() {
            if r == AP_TOMBSTONE {
                continue;
            }
            col_entries += self.ap_col(&adj, pos).0.len();
        }
        assert_eq!(
            row_entries, col_entries,
            "row view and column stores disagree on the total entry count"
        );
    }
}

/// Remove row `j`'s entry with index `i` from a [`FlatRows`] store, asserting it exists (the
/// scheme's row/column mirror invariant — a missing entry is a corrupted store, never a benign
/// miss). Free fn so a caller holding a disjoint field borrow can still reach `u_rows` mutably.
fn drop_entry(rows: &mut FlatRows, j: usize, i: usize) {
    let ok = rows.remove_entry(j, i);
    debug_assert!(ok, "row {j} is missing its entry for column {i}");
}
