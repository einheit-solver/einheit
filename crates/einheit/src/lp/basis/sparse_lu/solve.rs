//! The **triangular solves** carved out of `SparseLu`  — the hot path: the dense
//! `lu_ftran`/`lu_btran` and the hyper-sparse `lu_ftran_sparse`/`lu_btran_sparse` (Gilbert–Peierls
//! reachability) back/forward solves, plus the `reach_dfs` DFS + `push_frame` they drive. Kept in
//! ONE module so the DFS child-expansion closures inline within the file (perf boundary
//! review). The bounds-check accessor (`solve_get`/`solve_get_mut`, the crate's first
//! `unsafe` — ADR 0004 (Hot-path zero-overhead policy)) lives here with its only callers. The `Reach`/
//! `Frame` types stay in [`super`] (they are `SparseLu` struct-field types); this module reaches
//! them + the `#[inline]` `FlatRows` row accessors via `use super::*`. Move-only, bit-identical.

use super::*;
use crate::lp::unchecked::IndexUnchecked;

/// A packed run's entry type as a node index — the row views and the packed column store hold
/// `u32`, the L column adjacency `usize`.
pub(super) trait RunIdx: Copy {
    fn idx(self) -> usize;
}

/// The pending set of [`SparseLu::solve_in_key_order`]: a node's key in the two-level bitset.
pub(super) struct KeyQueue<'r, K> {
    bits: &'r mut Vec<u64>,
    top: &'r mut Vec<u64>,
    key: &'r K,
    /// Nodes ever pushed: the reached set's size so far, the budget's count.
    marked: usize,
}

impl<K: Fn(usize) -> usize> KeyQueue<'_, K> {
    /// Add `node` to the pending set unless it is already in it.
    #[inline]
    pub(super) fn push(&mut self, node: usize) {
        let k = (self.key)(node);
        let w = k >> 6;
        let bit = 1u64 << (k & 63);
        let x = self.bits.iget(w);
        if x & bit == 0 {
            self.bits.iset(w, x | bit);
            *self.top.iget_mut(w >> 6) |= 1u64 << (w & 63);
            self.marked += 1;
        }
    }
}

impl RunIdx for u32 {
    #[inline]
    fn idx(self) -> usize {
        self as usize
    }
}

impl RunIdx for usize {
    #[inline]
    fn idx(self) -> usize {
        self
    }
}

/// Below this many reached nodes [`SparseLu::emit_ascending`] keeps the sort: its small-input
/// path and the walk both cost tens of nanoseconds there, and the sort has no scratch to grow.
/// A machine cost crossover, not a solver parameter — the order emitted is the same either way.
pub(super) const MARK_WALK_MIN_NODES: usize = 32;

/// **hot-path bounds-check elision (ADR 0004 (Hot-path zero-overhead policy)).** Read `solution[i]`
/// with the bounds check elided in a release build, kept in a debug build. The L/U triangular-solve
/// inner loops (`lu_ftran`/`lu_btran` and their sparse variants) index the working solution vector
/// by a *factor step* `i` read out of `l_cols`/`u_rows`/`diag` — a data-dependent index LLVM cannot
/// prove in-bounds, so the bounds check **survives** and runs **per FMA** in the solver's hottest
/// loop (the dense back-solve). Bit-identical (same value, no reassociation), checked by the
/// `DenseInverse` oracle + the solve-property tests.
///
/// # Safety
/// `i` MUST be `< solution.len()`. Every step index stored in the factor (`l_cols`/`u_rows` column
/// lists, `piv_row`/`piv_col`, the `ft_etas` `src`/`target`) is in `0..m` by factorization
/// construction — `refactorize`/`ft_update` only ever push step indices in `0..m`, and `solution` is
/// always the `m`-length working buffer. The debug build re-checks this on every access; the
/// `#[cfg(debug_assertions)]` structural invariant guards the factor itself. (The writer-side
/// invariant is reviewed; ADR 0004 (Hot-path zero-overhead policy) records the contract.)
// **hot-path bounds-check elision (ADR 0004 (Hot-path zero-overhead policy)).** Read `solution[i]` with the bounds check
// elided in a release build, kept in a debug build. The L/U triangular-solve inner loops
// (`lu_ftran`/`lu_btran` and their sparse variants) index the working solution vector by a *factor
// step* `i` read out of `l_cols`/`u_rows`/`diag` — a data-dependent index LLVM cannot prove
// in-bounds, so the bounds check **survives** and runs **per FMA** in the solver's single hottest
// loop (the dense back-solve, 43–57 % of dense-solve wall). This is the lever an audit proved
// by disassembly. Profiled under the lever-promotion protocol; bit-identical (same value, no
// reassociation), gated by the `DenseInverse` oracle + the solve-property tests.
#[inline(always)]
fn solve_get(solution: &[f64], i: usize) -> f64 {
    // route the accessor through the crate-wide `IndexUnchecked` trait — byte-identical
    // in release (`*get_unchecked(i)`), `debug_assert!(i < len)` in debug (same panic-on-OOB guard).
    // SAFETY: `i` is a factor step in `0..m` by construction and `solution.len() == m`
    // (see the doc-comment invariant; re-checked in debug builds).
    solution.iget(i)
}

/// Mutable sibling of [`solve_get`] for the read-modify-write solve sites
/// (`solution[i] -= …`). Same invariant and the same debug-checked / release-unchecked split.
///
/// # Safety
/// `i` MUST be `< solution.len()` — see [`solve_get`] for the factorization invariant.
#[inline(always)]
fn solve_get_mut(solution: &mut [f64], i: usize) -> &mut f64 {
    // same generalization as [`solve_get`] — `iget_mut` is byte-identical in release
    // (`get_unchecked_mut(i)`) and debug-checked (`debug_assert!(i < len)`).
    // SAFETY: `i` is a factor step in `0..m` by construction and `solution.len() == m`.
    solution.iget_mut(i)
}

impl SparseLu {
    /// Apply the LU part only: solve `(L U) z = rhs`, writing into `out`. (Used by FTRAN before the
    /// eta file is applied.)
    pub(super) fn lu_ftran(&self, rhs: &[f64], out: &mut [f64]) {
        #[cfg(feature = "ftran-profile")]
        self.st_walk_bump();
        let m = self.m;
        self.walk_tick(m);
        // **precondition — established ONCE, cited by every unchecked access below.**
        // Sprinkling a separate `// SAFETY:` argument over ~15 sites in one kernel produces 15 things
        // a reviewer must independently believe; pinning the buffer lengths here reduces that to one,
        // and makes it *checked* in debug rather than asserted in prose. Every index in this function
        // is then either a loop counter `k < m` or a factor step index, which
        // [`solve_get`]'s documented invariant already puts in `0..m` by construction.
        debug_assert!(rhs.len() >= m, "lu_ftran: rhs shorter than m");
        debug_assert!(out.len() >= m, "lu_ftran: out shorter than m");
        debug_assert!(self.piv_row.len() >= m, "lu_ftran: piv_row shorter than m");
        debug_assert!(self.piv_col.len() >= m, "lu_ftran: piv_col shorter than m");
        debug_assert!(self.diag.len() >= m, "lu_ftran: diag shorter than m");
        if !self.factorized {
            // No complete factorization (a singular basis the driver must recover from). Return a
            // zero solution rather than index a partial LU — never undefined behavior in release.
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        // dense-solve wall attribution (feature `ftran-profile`): time the whole solve.
        #[cfg(feature = "ftran-profile")]
        let solve_t0 = std::time::Instant::now();
        // Forward solve L y = P·rhs, in elimination order. y lives in `out` indexed by step.
        // time the every-solve permutation seed (a random-read gather over `rhs`).
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        for k in 0..m {
            // SAFETY (all three): `k < m`, and `piv_row[k]` is a row index in `0..m` by
            // factorization construction — the entry precondition pins all three lengths at `>= m`.
            out.iset(k, rhs.iget(self.piv_row.iget(k)));
        }
        #[cfg(feature = "ftran-profile")]
        self.seed_nanos
            .set(self.seed_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        // time the L-leg arithmetic loop (the forward elimination).
        #[cfg(feature = "ftran-profile")]
        let l_t0 = std::time::Instant::now();
        for k in 0..m {
            // SAFETY: `k < m` and `out.len() >= m` (entry precondition).
            let yk = out.iget(k);
            if yk != 0.0 {
                let (ix, vx) = self.l_cols.row(k);
                #[cfg(feature = "solve-fma-count")]
                self.bump_fma(ix.len());
                for (&step, &mult) in ix.iter().zip(vx) {
                    *solve_get_mut(out, step as usize) -= mult * yk;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.l_leg_nanos
            .set(self.l_leg_nanos.get() + l_t0.elapsed().as_nanos() as u64);
        // **base-frame stores.** The L output already lives in the base (L) step frame and
        // stays there through the whole solve — the U-side stores (`u_rows` entries, the FT eta
        // targets/sources) are base column ids, so the U leg reads/writes `out` at base indices
        // directly and the old O(m) base→U gather pass is gone. The U back-solve visits U-positions
        // via the order array `u_perm` (identity until an FT update permutes the U side).
        // Apply the Forrest–Tomlin row etas (R⁻¹) forward, between the L and U solves: each
        // `y[target] -= Σ f·y[src]`. `B⁻¹ = U⁻¹ R⁻¹ L⁻¹ P`, so this is the `R⁻¹` factor in step space
        // No-op when there are no FT updates.
        #[cfg(feature = "ftran-profile")]
        let e_t0 = std::time::Instant::now();
        for e in 0..self.ft_etas.len() {
            // SAFETY: `e < ft_etas.len()`; `target`/`src` are step indices in `0..m` written by
            // `ft_update`, which is the same writer-side invariant `solve_get` documents.
            let target = self.ft_etas.target.iget(e) as usize;
            let mut acc = out.iget(target);
            let (ix, vx) = self.ft_etas.mults.row(e);
            #[cfg(feature = "solve-fma-count")]
            self.bump_fma(ix.len());
            for (&src, &f) in ix.iter().zip(vx) {
                acc -= f * out.iget(src as usize);
            }
            out.iset(target, acc);
        }
        #[cfg(feature = "ftran-profile")]
        self.ft_eta_nanos
            .set(self.ft_eta_nanos.get() + e_t0.elapsed().as_nanos() as u64);
        // **spike stash.** `out[..m]` is now `R^-1 L^-1 P rhs` in the base frame — bit-for-bit
        // the vector `ft_update` rebuilds from the raw column (same L walk, same eta file, same
        // order). Hand it over instead of letting the update redo it. Consuming the arm here means
        // a sparse-routed or unarmed solve leaves nothing behind, so the update falls back.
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
        // Back solve U (Qᵀ x) = y in elimination order (descending U-position `i`), writing the
        // finalized `x` at the **base** index `b = u_perm[i]` (so `out` never leaves the base frame)
        // and — **Fuse the permutation scatter** — at the original column `piv_col[i]` in `work`.
        // Each `out[b]` is final the moment it is computed (its off-diagonals reference higher
        // U-positions, already done this loop), so later iterations read it directly. Byte-identical
        // (same arithmetic, same order — only the index frame moved). One final
        // `copy_from_slice` lands the original-indexed result in the caller's `out`.
        // time the U-leg arithmetic loop (the back-solve + the fused per-element scatter store).
        #[cfg(feature = "ftran-profile")]
        let mut rebuild_dt: u64 = 0;
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let mut work = self.work.borrow_mut();
        self.work_clean.set(false);
        if self.u_back_column_scatter {
            // COLUMN-SCATTER form (the same shape HiGHS's own FTRAN U-solve uses). The shipped loop below is a row
            // DOT-PRODUCT (`acc = out[k] - Σ val·out[step]`) whose `acc` reduction is a serial
            // loop-carried dependency (no ILP). This form instead processes column `k` descending,
            // finalizes `xk = out[k]/diag[k]` (all contributions from columns `>k` have already been
            // scattered in), then scatters `out[row] -= U[row,k]·xk` to the rows `row < k` — independent
            // stores that pipeline. NOT bit-identical: each `out[row]` now sums its contributions in
            // column-major (descending-k) order vs the dot-product's row-major order → ≤1ulp/step
            // reassociation → can flip a ratio-test tie (math-gated, oracle-gated, broad-9 ABBA).
            //
            // (dual-store phase 2): the column source is the MAINTAINED dual store — the
            // `u_col_adj` value lane the five-class commit patch keeps exact across FT updates
            // — not the retired lazy per-commit-invalidated transpose. Same content, same
            // ascending-row order per column, so this swap is byte-identical to the old source;
            // the on-demand rebuild below now runs only when the store went genuinely stale (a
            // cold start / a patch-declined window), not once per (update, solve) window.
            // wide-bump-probe: this colscatter U back-solve is a store consumer — count it as a
            // read, and if it finds the store cold, count the rebuild it forces (the invalidation a
            // declined wide bump paid for).
            #[cfg(feature = "wide-bump-probe")]
            let wbp_cold = !self.u_col_adj_valid.get();
            if !self.u_col_adj_valid.get() {
                drop(work);
                #[cfg(feature = "ftran-profile")]
                let r_t0 = std::time::Instant::now();
                #[cfg(feature = "wide-bump-probe")]
                let wbp_rt0 = std::time::Instant::now();
                self.rebuild_u_col_adj();
                #[cfg(feature = "wide-bump-probe")]
                {
                    let mut p = self.wbp.borrow_mut();
                    p.rebuild_calls += 1;
                    p.rebuild_nanos += wbp_rt0.elapsed().as_nanos() as u64;
                    p.rebuild_nnz_u += self.u_rows.total_nnz() as u64;
                }
                #[cfg(feature = "ftran-profile")]
                {
                    rebuild_dt = r_t0.elapsed().as_nanos() as u64;
                    self.uleg_rebuild_nanos
                        .set(self.uleg_rebuild_nanos.get() + rebuild_dt);
                    self.uleg_rebuild_calls
                        .set(self.uleg_rebuild_calls.get() + 1);
                }
                work = self.work.borrow_mut();
                self.work_clean.set(false);
            }
            #[cfg(feature = "wide-bump-probe")]
            {
                let mut p = self.wbp.borrow_mut();
                p.store_reads += 1;
                if wbp_cold {
                    p.cold_reads += 1;
                }
            }
            self.colscatter_ftran_hits
                .set(self.colscatter_ftran_hits.get() + 1);
            let adj = self.u_col_adj.borrow();
            let recip = self.recip_pivots.get();
            let inv_diag = self.inv_diag.borrow();
            for i in (0..m).rev() {
                let b = self.u_perm[i];
                let xk = if recip {
                    out[b] * inv_diag[i]
                } else {
                    out[b] / self.diag[i]
                };
                out[b] = xk; // finalized; remaining columns read it via the scatter below
                work[self.piv_col[b]] = xk; // fused permutation scatter (piv_col is base-indexed)
                if xk != 0.0 {
                    // `u_col_adj` is base-column indexed, its rows are U-positions; scatter to
                    // each referencing row's base index `u_perm[row]`. Under the anchored store the
                    // label already IS that base index, so the gather goes away. Both forms scatter
                    // to distinct rows, so intra-list order never reaches the arithmetic — this stays
                    // bit-identical whichever frame is live. Branch outside the loop.
                    let (ix, vx) = (adj.row(b), adj.row_vals(b));
                    if self.column_driven_anchor {
                        for (&row, &uik) in ix.iter().zip(vx) {
                            out[row as usize] -= uik * xk;
                        }
                    } else {
                        for (&row, &uik) in ix.iter().zip(vx) {
                            out[self.u_perm[row as usize]] -= uik * xk;
                        }
                    }
                }
            }
            drop(adj);
            // consumption signal: the dense colscatter is a store consumer — arm the commit
            // patch so the store stays maintained across the update stream (the law: cache
            // maintenance gates on consumption).
            self.u_col_adj_hot.set(true);
        } else {
            // reciprocal pivots: the loop-invariant switch is hoisted; the loop body's
            // `if recip` is unswitched by the optimizer into two loops.
            let recip = self.recip_pivots.get();
            let inv_diag = self.inv_diag.borrow();
            for i in (0..m).rev() {
                // SAFETY (this loop): `i < m` by the range; `u_perm`/`diag`/`piv_col` are length
                // `>= m`; `b = u_perm[i]` and `piv_col[i]` are in `0..m` by factorization
                // construction; `u_rows[i]` entries are base column ids in `0..m`.
                let b = self.u_perm.iget(i);
                let mut acc = out.iget(b);
                let (ix, vx) = self.u_rows.row(i);
                #[cfg(feature = "solve-fma-count")]
                self.bump_fma(ix.len());
                // `u_rows[i]` is off-diagonals only → branchless. Entries are base ids,
                // read `out` at the base index directly.
                for (&cb, &val) in ix.iter().zip(vx) {
                    acc -= val * solve_get(out, cb as usize);
                }
                let xk = if recip {
                    acc * inv_diag[i]
                } else {
                    acc / self.diag.iget(i)
                };
                out.iset(b, xk); // keep in the base frame for the remaining iterations' reads
                work.iset(self.piv_col.iget(b), xk); // …and scatter to the original column (piv_col is base-indexed), fused
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.u_leg_nanos.set(
            self.u_leg_nanos.get() + u_t0.elapsed().as_nanos() as u64 - rebuild_dt, // exclude rebuild
        );
        // The only standalone scatter cost left post-is this one O(m) copy_from_slice.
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

    /// Apply the LU part transposed: solve `(L U)ᵀ w = rhs`, writing into `out`. (Used by BTRAN
    /// after the eta file is applied in reverse.)
    pub(super) fn lu_btran(&self, rhs: &[f64], out: &mut [f64]) {
        #[cfg(feature = "ftran-profile")]
        self.st_walk_bump();
        self.walk_tick(self.m);
        // any solve other than the armed dense FTRAN retires the spike stash, so a stale
        // intermediate can never reach the update.
        self.spike_stash_armed.set(false);
        self.spike_stash_valid.set(false);

        let m = self.m;
        if !self.factorized {
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        // dense-solve wall attribution (feature `ftran-profile`): time the whole solve.
        #[cfg(feature = "ftran-profile")]
        let solve_t0 = std::time::Instant::now();
        // (L U)ᵀ = Uᵀ Lᵀ. Solve Uᵀ s = Qᵀ·rhs (forward), then Lᵀ w = s (back).
        // `s` lives in `out` in the **base** frame throughout — the U leg visits U-positions
        // via `u_perm` and reads/writes `out` at base indices, so the old U→base scatter is gone.
        // time the every-solve permutation seed (mirror of `lu_ftran`).
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        // seed at base indices directly — `piv_col` is base-indexed, so base row `b` owns
        // original column `piv_col[b]`. (Order over `b` is immaterial; every base row is seeded.)
        for b in 0..m {
            out[b] = rhs[self.piv_col[b]];
        }
        #[cfg(feature = "ftran-profile")]
        self.seed_nanos
            .set(self.seed_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        // Forward Uᵀ s = d: Uᵀ is lower-triangular in step order. Process step k ascending; the
        // diagonal is diag[k], the off-diagonals u_rows[j][k] for j<k feed earlier-solved s[j].
        // We scatter each solved s[k] forward to the rows that reference column-step k.
        // the BTRAN L-leg is this forward Uᵀ-solve (mirror of FTRAN's L-solve).
        #[cfg(feature = "ftran-profile")]
        let l_t0 = std::time::Instant::now();
        let recip = self.recip_pivots.get();
        let inv_diag = self.inv_diag.borrow();
        for k in 0..m {
            let b = self.u_perm[k];
            let sk = if recip {
                out[b] * inv_diag[k]
            } else {
                out[b] / self.diag[k]
            };
            out[b] = sk;
            if sk != 0.0 {
                // u_rows[k] holds entries (col, val) in U's row k → in Uᵀ these are column k's
                // entries, contributing to s at later U-positions. Entries are base column
                // ids, so scatter to the base index directly.
                // `u_rows[k]` is off-diagonals only → branchless (no per-element diagonal test).
                let (ix, vx) = self.u_rows.row(k);
                #[cfg(feature = "solve-fma-count")]
                self.bump_fma(ix.len());
                for (&cb, &val) in ix.iter().zip(vx) {
                    *solve_get_mut(out, cb as usize) -= val * sk;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.l_leg_nanos
            .set(self.l_leg_nanos.get() + l_t0.elapsed().as_nanos() as u64);
        // Apply the Forrest–Tomlin row etas transposed (R⁻ᵀ), between the Uᵀ and Lᵀ solves, in
        // **reverse** order: `(B⁻¹)ᵀ = Pᵀ L⁻ᵀ R⁻ᵀ U⁻ᵀ`, and `R⁻ᵀ` of one row eta scatters its single
        // `target` row back over its `src` columns — `s[src] -= f·s[target]`.
        #[cfg(feature = "ftran-profile")]
        let e_t0 = std::time::Instant::now();
        for e in (0..self.ft_etas.len()).rev() {
            let yt = out[self.ft_etas.target[e] as usize];
            if yt != 0.0 {
                let (ix, vx) = self.ft_etas.mults.row(e);
                #[cfg(feature = "solve-fma-count")]
                self.bump_fma(ix.len());
                for (&src, &f) in ix.iter().zip(vx) {
                    out[src as usize] -= f * yt;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.ft_eta_nanos
            .set(self.ft_eta_nanos.get() + e_t0.elapsed().as_nanos() as u64);
        // no U→base scatter — `out` is already in the base frame (the forward Uᵀ leg wrote
        // finalized values at `u_perm[k]`, the etas above ran on base indices), so the Lᵀ back-solve
        // reads it directly.
        // Back Lᵀ w = s: Lᵀ is upper-triangular in step order. l_cols[k] holds (step, mult) with
        // step > k (rows eliminated by pivot k) → in Lᵀ these are row k's super-diagonal entries.
        // **Fuse the permutation scatter** (mirror of `lu_ftran`): each `out[k]` is finalized from
        // `out[step>k]` (already done), so place it at its original row index in `work` the moment it's
        // final, dropping the standalone snapshot pass. Byte-identical; one final `copy_from_slice`.
        // the BTRAN U-leg is this back Lᵀ-solve (mirror of FTRAN's U back-solve) + the fused scatter.
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let mut work = self.work.borrow_mut();
        self.work_clean.set(false);
        for k in (0..m).rev() {
            let mut acc = out[k];
            let (ix, vx) = self.l_cols.row(k);
            #[cfg(feature = "solve-fma-count")]
            self.bump_fma(ix.len());
            for (&step, &mult) in ix.iter().zip(vx) {
                acc -= mult * solve_get(out, step as usize);
            }
            out[k] = acc; // keep step-indexed for the remaining iterations' reads
            work[self.piv_row[k]] = acc; // …and scatter to the original row index, fused
        }
        #[cfg(feature = "ftran-profile")]
        self.u_leg_nanos
            .set(self.u_leg_nanos.get() + u_t0.elapsed().as_nanos() as u64);
        // The only standalone scatter cost left post-is this one O(m) copy_from_slice.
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

    /// **batched DSE-recompute kernel.** Compute all `m` squared row-norms of `B⁻¹` (`norms[i] =
    /// ‖B⁻ᵀ e_i‖²`, the exact DSE reference weights) in ONE cache-blocked transposed solve per tile
    /// of [`DSE_BATCH_LANES`] unit RHS — the factor is streamed once per tile instead of once per
    /// row. Replaces the `m` sequential single-RHS `btran_leaving_row` BTRANs with `⌈m/B⌉` passes
    /// whose `B`-lane inner loops vectorize.
    ///
    /// Mechanically the dense [`lu_btran`](Self::lu_btran) run over `B` lanes: `(LU)ᵀ = UᵀLᵀ`,
    /// forward `Uᵀ s = Qᵀ e_i` then back `Lᵀ w = s`, the FT row etas transposed+reversed and the
    /// `u_perm` U→base scatter between them. The squared norm is **permutation-invariant**, so the
    /// pass never un-permutes step→original: `‖ρ‖² = Σ_k block[k][lane]²` over the step-indexed
    /// solution — cheaper than the per-row path, which un-permutes every RHS.
    ///
    /// **Not bit-identical to the per-row recompute** ([`SparseLu::set_dse_recompute_batched`]):
    /// the per-row path routes each near-empty unit-`e_i` BTRAN via the hyper-sparse
    /// Gilbert–Peierls path (or dense, per the density EWMA); the blocked pass reassociates every
    /// RHS into one dense traversal order → `‖ρ‖²` differs by ≤1 ulp. Benign: the weights carry a
    /// `DSE_MIN_WEIGHT` floor and are recompute-to-exact, and the optimum is the same. Writes the
    /// **raw** `‖ρ‖²` (the caller applies `DSE_MIN_WEIGHT`).
    // Mechanically the dense [`lu_btran`](Self::lu_btran) run over `B` lanes: `(LU)ᵀ = UᵀLᵀ`,
    // forward `Uᵀ s = Qᵀ e_i` then back `Lᵀ w = s`, the FT row etas transposed+reversed and the
    // `u_perm` U→base scatter between them. The squared norm is **permutation-invariant**, so the
    // pass never un-permutes step→original: `‖ρ‖² = Σ_k block[k][lane]²` over the step-indexed
    // solution — cheaper than the per-call carry, which un-permutes every RHS.
    // **batched DSE-recompute kernel.** Compute all `m` squared row-norms of `B⁻¹`
    // (`norms[i] = ‖B⁻ᵀ e_i‖²`, the exact DSE reference weights) in ONE cache-blocked transposed
    // solve per tile of [`DSE_BATCH_LANES`] unit RHS — the factor is streamed once per tile instead
    // of once per row. Replaces the `m` sequential single-RHS `btran_leaving_row` BTRANs (the
    // DSE-recompute storm, ~21–28% of ON wall on the Sprint heavies) with `⌈m/B⌉` passes whose
    // `B`-lane inner loops vectorize.
    //
    // **NOT bit-identical to the per-row carry** (the shipped default, [`SparseLu::set_dse_recompute_batched`]):
    // the carry routes each near-empty unit-`e_i` BTRAN via the hyper-sparse Gilbert–Peierls path
    // (or dense, per the density EWMA); the blocked pass reassociates every RHS into one dense
    // traversal order → `‖ρ‖²` differs by ≤1 ulp. Benign: the weights
    // carry a `DSE_MIN_WEIGHT` floor and are recompute-to-exact. Gated same-optimum + Sprint ABBA,
    // not the fingerprint. Writes the **raw** `‖ρ‖²` (the caller applies `DSE_MIN_WEIGHT`).
    pub(super) fn btran_row_norms_batched(&self, norms: &mut [f64]) {
        // Dispatch to the const-generic kernel on the runtime tile width (`lp.simplex.method.dual.pricing.steepest.batch_tile`,
        // default [`DSE_BATCH_LANES`]) — the const-generic `B` keeps the inner lane loops on
        // fixed-size stack arrays that the compiler vectorizes. The branch fires once per recompute
        // (rare), so it is off the pivot hot path.
        match self.dse_batch_tile.get() {
            4 => self.btran_row_norms_batched_impl::<4>(norms),
            16 => self.btran_row_norms_batched_impl::<16>(norms),
            32 => self.btran_row_norms_batched_impl::<32>(norms),
            64 => self.btran_row_norms_batched_impl::<64>(norms),
            _ => self.btran_row_norms_batched_impl::<DSE_BATCH_LANES>(norms),
        }
    }

    /// The const-generic core of [`btran_row_norms_batched`](Self::btran_row_norms_batched): the tile
    /// width `B` is a compile-time constant so the `B`-lane inner loops run on fixed-size stack
    /// arrays (`[f64; B]`) the compiler keeps in vector registers.
    fn btran_row_norms_batched_impl<const B: usize>(&self, norms: &mut [f64]) {
        let recip = self.recip_pivots.get();
        let m = self.m;
        debug_assert_eq!(norms.len(), m, "row-norms output must be length m");
        if m == 0 {
            return;
        }
        if !self.factorized {
            // No complete factorization — mirror the dense solves' zero-solution fallback.
            norms[..m].iter_mut().for_each(|w| *w = 0.0);
            return;
        }
        let has_etas = !self.ft_etas.is_empty();
        let mut block = self.dse_batch_block.borrow_mut();
        block.clear();
        block.resize(m * B, 0.0);

        // **blocked Gilbert-Peierls.** The dense pass below runs THREE O(m) loops per tile
        // (forward Uᵀ, back Lᵀ, norm sum) and therefore costs O(m²) however sparse the basis is —
        // the per-row arm it replaced is O(m·support), which is the whole of the measured 32%/26%/17%
        // it loses by on cells whose support is 0.3–3% of m. The fix is not to route between the two
        // kernels (three separate density bars were refused: Cruise 1.0062, 1.0618, and
        // a forge-fitted bar that inverted on the held-out stream) but to give the blocked pass the
        // reachability the per-row path already uses.
        //
        // ONE union DFS serves the whole tile — B lanes share the traversal, so this is up to `B×`
        // cheaper than doing per-row reachability, which is why it can beat BOTH arms rather than
        // splitting the difference. Where the solve is genuinely dense the reachable set is all of
        // `0..m` and this degenerates to the loops below, so the dense wins are preserved by
        // construction and no constant is fitted anywhere.
        //
        // Scoped to `!has_etas` deliberately: with an active eta file the support must be carried
        // through the transposed-and-reversed eta leg, and a mis-tracked support there would silently
        // drop a weight update. The recompute is refactorize-tied, so the eta file is usually empty
        // exactly when this fires; the dense pass below remains the fallback and stays the carry.
        if !has_etas {
            self.btran_row_norms_blocked_sparse::<B>(norms, &mut block);
            return;
        }

        let mut i0 = 0usize;
        while i0 < m {
            let lanes = B.min(m - i0);
            // a dense tile walks every row, as a dense solve does: `m` units of work.
            self.work_tick(m);
            // Clear the tile (the previous tile left the block dirty), then seed lane `l` with the
            // unit `e_{i0+l}` in step space: `Qᵀ e_i` puts 1.0 at step `col_step[i0+l]`.
            block[..m * B].fill(0.0);
            for l in 0..lanes {
                // `col_step` is base-indexed, so it names the base row of column `i0+l`
                // directly — seed the unit `e_{i0+l}` there.
                let base_row = self.col_step[i0 + l];
                block[base_row * B + l] = 1.0;
            }

            // --- Forward Uᵀ s = d: sₖ = block[b]/diag[k] at base index `b = u_perm[k]`, scatter
            // −val·sₖ to the base column ids in u_rows[k]. A row whose whole B-lane is still zero
            // contributes nothing (0/diag = 0, then −val·0), so skip it — this keeps the pass off an
            // O(m²) division-of-zero floor on a hyper-sparse solution. Base-indexed block. ---
            for k in 0..m {
                let b = self.u_perm[k];
                let base = b * B;
                if !block[base..base + B].iter().any(|&x| x != 0.0) {
                    continue;
                }
                // reciprocal pivots: one divide per row either way here, so the block lane
                // multiplies by the reciprocal it computes itself (bit-identical to the
                // maintained `inv_diag`, which is the same `1.0 / diag`).
                let dk = self.diag[k];
                let dk_inv = 1.0 / dk;
                let mut src = [0.0f64; B];
                for l in 0..B {
                    let v = if recip {
                        block[base + l] * dk_inv
                    } else {
                        block[base + l] / dk
                    };
                    block[base + l] = v;
                    src[l] = v;
                }
                let (ix, vx) = self.u_rows.row(k);
                for (&cb, &val) in ix.iter().zip(vx) {
                    let sb = cb as usize * B;
                    let tgt = &mut block[sb..sb + B];
                    for l in 0..B {
                        tgt[l] -= val * src[l];
                    }
                }
            }

            if has_etas {
                // FT row etas transposed + reversed (`R⁻ᵀ`): block[src] −= f·block[target], in reverse
                // eta order, capturing block[target] first (mirrors `lu_btran`).
                for e in (0..self.ft_etas.len()).rev() {
                    let tb = self.ft_etas.target[e] as usize * B;
                    let mut tval = [0.0f64; B];
                    tval.copy_from_slice(&block[tb..tb + B]);
                    let (ix, vx) = self.ft_etas.mults.row(e);
                    for (&src, &f) in ix.iter().zip(vx) {
                        let sb = src as usize * B;
                        let tgt = &mut block[sb..sb + B];
                        for l in 0..B {
                            tgt[l] -= f * tval[l];
                        }
                    }
                }
                // no U→base scatter — the block is already base-indexed (the forward Uᵀ leg
                // wrote at base positions, the etas ran on base indices), so the Lᵀ back-solve reads
                // it directly.
            }

            // --- Back Lᵀ w = s: acc = block[k]; acc −= mult·block[step] for (step, mult) in
            // l_cols[k] (step > k, already finalized). Fill propagates step→k, so every step is live;
            // no skip (mirrors `lu_btran`'s dense back-solve). L is base-framed — block indices are
            // base steps throughout. ---
            for k in (0..m).rev() {
                let base = k * B;
                let mut acc = [0.0f64; B];
                acc.copy_from_slice(&block[base..base + B]);
                let (ix, vx) = self.l_cols.row(k);
                for (&step, &mult) in ix.iter().zip(vx) {
                    let sb = step as usize * B;
                    let src = &block[sb..sb + B];
                    for l in 0..B {
                        acc[l] -= mult * src[l];
                    }
                }
                block[base..base + B].copy_from_slice(&acc);
            }

            // --- Row norm: permutation-invariant, so sum squares of the solution directly.:
            // the block is base-indexed throughout (the carry scattered U→base *before* this sum, so
            // it too accumulated in base order `0..m`) — sum in the same base order to stay
            // byte-identical. ---
            norms[i0..i0 + lanes].fill(0.0);
            for k in 0..m {
                let row = &block[k * B..k * B + B];
                for l in 0..lanes {
                    norms[i0 + l] += row[l] * row[l];
                }
            }
            i0 += B;
        }
    }

    /// **blocked Gilbert–Peierls row-norms** — the eta-free half of
    /// [`btran_row_norms_batched`](Self::btran_row_norms_batched), restricted to the steps a tile can
    /// actually reach instead of sweeping `0..m` three times.
    ///
    /// Per tile: one **union** `reach_dfs` over the tile's `B` unit seeds for the forward `Uᵀ` leg,
    /// then a second from that support for the back `Lᵀ` leg (the same two graphs the per-row sparse
    /// BTRAN walks: U-positions expanding through `u_rows`, then `l_col_adj`), and the norm sum runs
    /// over the `Lᵀ` support only — every other entry is structurally zero. The tile is cleared by
    /// zeroing just that support, so the O(m·B) `fill` is gone too.
    ///
    /// Values match the dense pass up to floating-point reassociation, exactly as the per-row
    /// hyper-sparse path matches the dense one (only dead steps are skipped; the per-step arithmetic
    /// is identical). A `debug_assertions` cross-check against the dense kernel guards that claim
    /// live, because a wrong DSE weight is silent — it mis-prices a row rather than failing.
    fn btran_row_norms_blocked_sparse<const B: usize>(&self, norms: &mut [f64], block: &mut [f64]) {
        let recip = self.recip_pivots.get();
        let m = self.m;
        let mut reach = self.reach.borrow_mut();
        // Support of the previous tile — the only entries that can be dirty.
        let mut dirty: Vec<u32> = Vec::new();
        let mut u_support: Vec<usize> = Vec::new();

        let mut i0 = 0usize;
        while i0 < m {
            let lanes = B.min(m - i0);
            for &b in &dirty {
                let base = b as usize * B;
                block[base..base + B].fill(0.0);
            }
            dirty.clear();
            for l in 0..lanes {
                let base_row = self.col_step[i0 + l];
                block[base_row * B + l] = 1.0;
            }

            // --- forward Uᵀ over the union-reachable U-positions, ascending (same order the dense
            // loop visits them in, so the arithmetic per step is identical). ---
            Self::reach_dfs(
                &mut reach,
                (0..lanes).map(|l| self.u_perm_inv[self.col_step[i0 + l]]),
                |i, push| {
                    for &cb in self.u_rows.row_idx(i) {
                        push(self.u_perm_inv[cb as usize]);
                    }
                },
            );
            reach.topo.sort_unstable();
            // the tile's union reach, as one solve leg's visited nodes.
            self.work_tick(reach.topo.len());
            u_support.clear();
            for idx in 0..reach.topo.len() {
                let i = reach.topo[idx];
                let b = self.u_perm[i];
                let base = b * B;
                let dk = self.diag[i];
                let dk_inv = 1.0 / dk;
                let mut src = [0.0f64; B];
                let mut any = false;
                for l in 0..B {
                    let v = if recip {
                        block[base + l] * dk_inv
                    } else {
                        block[base + l] / dk
                    };
                    block[base + l] = v;
                    src[l] = v;
                    any |= v != 0.0;
                }
                u_support.push(b);
                if !any {
                    continue;
                }
                let (ix, vx) = self.u_rows.row(i);
                for (&cb, &val) in ix.iter().zip(vx) {
                    let sb = cb as usize * B;
                    let tgt = &mut block[sb..sb + B];
                    for l in 0..B {
                        tgt[l] -= val * src[l];
                    }
                }
            }

            // --- back Lᵀ over the steps reachable from the Uᵀ support, descending. ---
            Self::reach_dfs(&mut reach, u_support.iter().copied(), |s, push| {
                for &k in &self.l_col_adj[s] {
                    push(k);
                }
            });
            reach.topo.sort_unstable();
            self.work_tick(reach.topo.len());
            for idx in (0..reach.topo.len()).rev() {
                let k = reach.topo[idx];
                let base = k * B;
                let mut acc = [0.0f64; B];
                acc.copy_from_slice(&block[base..base + B]);
                let (ix, vx) = self.l_cols.row(k);
                for (&step, &mult) in ix.iter().zip(vx) {
                    let sb = step as usize * B;
                    let src = &block[sb..sb + B];
                    for l in 0..B {
                        acc[l] -= mult * src[l];
                    }
                }
                block[base..base + B].copy_from_slice(&acc);
            }

            // --- norm over the Lᵀ support only; everything else is structurally zero. The sum is
            // permutation-invariant, so no un-permute is needed (as in the dense pass). ---
            norms[i0..i0 + lanes].fill(0.0);
            for &k in &reach.topo {
                let row = &block[k * B..k * B + B];
                for l in 0..lanes {
                    norms[i0 + l] += row[l] * row[l];
                }
            }
            // The Lᵀ support is a superset of the Uᵀ support (it is seeded from it), so it alone
            // names every entry this tile could have written.
            dirty.clear();
            dirty.extend(reach.topo.iter().map(|&k| k as u32));
            i0 += B;
        }
    }

    // --- hyper-sparse (Gilbert–Peierls reachability) triangular solves -------------------------
    //
    // The dense `lu_ftran`/`lu_btran` sweep all `m` steps. When the solution touches only `k ≪ m`
    // steps (the hyper-sparse case — the Devex pivot row on `80bau3b`/`greenbea`), that is `O(m)`
    // work for `O(k)` output. Gilbert–Peierls instead does a depth-first reachability pass from the
    // RHS support to find exactly the steps that can be nonzero, then a numeric solve over only
    // those. Work becomes `O(nnz touched)`. These produce the **same** values as the dense path up
    // to floating-point reassociation (the equivalence gate's scale-relative tolerance, not
    // bit-for-bit), since the per-step arithmetic is identical — only the dead steps are skipped.

    /// Depth-first reachability over a step graph whose children of step `k` are given by
    /// `children(k)` (a callback yielding each successor step). Seeds the DFS from `seeds` and fills
    /// `reach.topo` with the set of reachable steps (order unspecified — the numeric caller sorts).
    ///
    /// **Cursor-based, true `O(nnz)`.** Each pushed node materializes its child list **once** into
    /// [`Reach::child_buf`] and is then walked left-to-right via a per-frame cursor, so every edge
    /// is examined exactly once. (The previous form re-ran `children(node)` from the start on every
    /// descent — the closure could not early-out — costing `O(deg(node)²)` per node, which hurt on
    /// the denser frontiers the cost model wants to route sparse.) The traversal order is
    /// **identical** to the old code: still "descend the first not-yet-seen child," so `topo`'s
    /// finish order is byte-for-byte the same, not merely the same set.
    // **Cursor-based, true `O(nnz)`.** Each pushed node materializes its child list **once**
    // into [`Reach::child_buf`] and is then walked left-to-right via a per-frame cursor, so every
    // edge is examined exactly once. (The previous form re-ran `children(node)` from the start on
    // every descent — the closure could not early-out — costing `O(deg(node)²)` per node, which bit
    // on the denser hard-tier frontiers the cost model wants to route sparse.) The traversal order
    // is **identical** to the old code: still "descend the first not-yet-seen child," so `topo`'s
    // finish order is byte-for-byte the same, not merely the same set.
    pub(super) fn reach_dfs(
        reach: &mut Reach,
        seeds: impl Iterator<Item = usize>,
        children: impl Fn(usize, &mut dyn FnMut(usize)),
    ) {
        let completed = Self::reach_dfs_budget(reach, seeds, children, usize::MAX);
        debug_assert!(
            completed,
            "an unbounded reachability pass cannot be cancelled"
        );
    }

    /// [`reach_dfs`](Self::reach_dfs) with a **cancel budget** — the hyper-sparse cancel:
    /// the pass gives up, returning `false`, the moment more than `budget` steps have been
    /// marked (on the stack or already in `topo`), so a seed whose closure turns out dense costs
    /// at most `budget` DFS steps before the caller falls back to the dense sweep. Every step's
    /// edges are still examined at most once, so the abandoned work is bounded by the budget's
    /// fan-out, never by the factor. `usize::MAX` is the unbudgeted pass; `topo` is meaningful
    /// only when `true` is returned.
    pub(super) fn reach_dfs_budget(
        reach: &mut Reach,
        seeds: impl Iterator<Item = usize>,
        children: impl Fn(usize, &mut dyn FnMut(usize)),
        budget: usize,
    ) -> bool {
        reach.begin();
        for s in seeds {
            if reach.seen(s) {
                continue;
            }
            Self::push_frame(reach, s, &children);
            if reach.topo.len() + reach.stack.len() > budget {
                return false;
            }
            // Iterative DFS: walk the top frame's materialized children via its cursor, descending
            // the first unseen one; pop (and emit to `topo`) once the cursor exhausts the run.
            while !reach.stack.is_empty() {
                // Copy the top frame's fields out by value so no borrow of `reach` is held while we
                // re-borrow `reach.child_buf` / `reach.seen` / push the next frame below.
                let top = reach.stack.len() - 1;
                let node = reach.stack[top].node;
                let base = reach.stack[top].base;
                // Advance the cursor past already-seen children to the next descendable child.
                let mut next: Option<usize> = None;
                let mut cur = reach.stack[top].cursor;
                while base + cur < reach.child_buf.len() {
                    let c = reach.child_buf[base + cur];
                    cur += 1;
                    if !reach.seen(c) {
                        next = Some(c);
                        break;
                    }
                }
                // Record how far we consumed (the top frame may move once we push, so write first).
                reach.stack[top].cursor = cur;
                match next {
                    Some(c) => {
                        Self::push_frame(reach, c, &children);
                        if reach.topo.len() + reach.stack.len() > budget {
                            return false;
                        }
                    }
                    None => {
                        // Fully explored: pop, emit, and free this frame's child run (it is the
                        // buffer's tail, so a truncate to `base` reclaims it in O(1)).
                        reach.stack.pop();
                        reach.child_buf.truncate(base);
                        reach.topo.push(node);
                    }
                }
            }
        }
        true
    }

    /// Mark `node` seen, materialize its children into [`Reach::child_buf`] (the new tail run), and
    /// push the frame. Factored out so both the seed entry and a descent use the identical path.
    #[inline]
    fn push_frame(
        reach: &mut Reach,
        node: usize,
        children: &impl Fn(usize, &mut dyn FnMut(usize)),
    ) {
        reach.mark(node);
        let base = reach.child_buf.len();
        children(node, &mut |c| reach.child_buf.push(c));
        reach.stack.push(Frame {
            node,
            base,
            cursor: 0,
        });
    }

    /// [`reach_dfs_budget`](Self::reach_dfs_budget) over runs walked **in place**: `children`
    /// returns each node's run as a slice and the frame keeps a cursor into it, so no child list
    /// is copied. The reached set and the order the children are examined in are identical to
    /// the copying pass; `topo` is the finish order, the same input the sort or the mark-walk
    /// then orders. Same budget contract.
    pub(super) fn reach_dfs_slices<'c, C: RunIdx + 'c>(
        reach: &mut Reach,
        seeds: impl Iterator<Item = usize>,
        children: impl Fn(usize) -> &'c [C],
        budget: usize,
    ) -> bool {
        reach.begin();
        for s in seeds {
            if reach.seen(s) {
                continue;
            }
            reach.mark(s);
            reach.stack.push(Frame {
                node: s,
                base: 0,
                cursor: 0,
            });
            if reach.topo.len() + reach.stack.len() > budget {
                return false;
            }
            while !reach.stack.is_empty() {
                let top = reach.stack.len() - 1;
                let node = reach.stack[top].node;
                let run = children(node);
                let mut cur = reach.stack[top].cursor;
                let mut next: Option<usize> = None;
                while cur < run.len() {
                    let c = run.iget(cur).idx();
                    cur += 1;
                    if !reach.seen(c) {
                        next = Some(c);
                        break;
                    }
                }
                reach.stack[top].cursor = cur;
                match next {
                    Some(c) => {
                        reach.mark(c);
                        reach.stack.push(Frame {
                            node: c,
                            base: 0,
                            cursor: 0,
                        });
                        if reach.topo.len() + reach.stack.len() > budget {
                            return false;
                        }
                    }
                    None => {
                        reach.stack.pop();
                        reach.topo.push(node);
                    }
                }
            }
        }
        true
    }

    /// A triangular leg solved in the order its nodes are reached, with no depth-first pass:
    /// the seeds' keys go into the two-level bitset ([`Reach::bits`] / [`Reach::top`]), the
    /// least key (or, `descending`, the greatest) is taken next, and `visit` solves that node and
    /// pushes each child through the [`KeyQueue`]. Every edge of a triangular factor goes one way
    /// in key order, so a child's key is always past the node's and the walk finishes each node
    /// after every node that feeds it: the reached set and the order its nodes are solved in are
    /// those of the reachability pass followed by the sort, and so is every value. `reach.topo`
    /// holds the reached nodes in the order solved.
    ///
    /// Same budget contract as [`reach_dfs_budget`](Self::reach_dfs_budget): more than `budget`
    /// reached nodes returns `false`, with `reach.topo` holding every node reached so far (solved
    /// or pending) for the caller to zero, and the bitset zero again.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_in_key_order<K, U, V>(
        reach: &mut Reach,
        keys: usize,
        descending: bool,
        seeds: impl Iterator<Item = usize>,
        key: K,
        unkey: U,
        budget: usize,
        mut visit: V,
    ) -> bool
    where
        K: Fn(usize) -> usize,
        U: Fn(usize) -> usize,
        V: FnMut(usize, &mut KeyQueue<'_, K>),
    {
        let words = keys.div_ceil(64);
        let tops = words.div_ceil(64);
        if reach.bits.len() < words {
            reach.bits.resize(words, 0);
        }
        if reach.top.len() < tops {
            reach.top.resize(tops, 0);
        }
        let Reach {
            bits, top, topo, ..
        } = reach;
        topo.clear();
        let mut q = KeyQueue {
            bits,
            top,
            key: &key,
            marked: 0,
        };
        for s in seeds {
            q.push(s);
        }
        let mut ok = q.marked <= budget;
        let mut t = if descending { tops } else { 0 };
        while ok {
            // The next nonempty top word in walk order.
            let tw = if descending {
                if t == 0 {
                    break;
                }
                let tw = q.top.iget(t - 1);
                if tw == 0 {
                    t -= 1;
                    continue;
                }
                tw
            } else {
                if t == tops {
                    break;
                }
                let tw = q.top.iget(t);
                if tw == 0 {
                    t += 1;
                    continue;
                }
                tw
            };
            let ti = if descending { t - 1 } else { t };
            let wb = if descending {
                63 - tw.leading_zeros() as usize
            } else {
                tw.trailing_zeros() as usize
            };
            let w = (ti << 6) | wb;
            let x = q.bits.iget(w);
            debug_assert_ne!(x, 0, "a set top bit marks a nonzero word");
            let b = if descending {
                63 - x.leading_zeros() as usize
            } else {
                x.trailing_zeros() as usize
            };
            let rest = x & !(1u64 << b);
            q.bits.iset(w, rest);
            if rest == 0 {
                q.top.iset(ti, tw & !(1u64 << wb));
            }
            let node = unkey((w << 6) | b);
            topo.push(node);
            visit(node, &mut q);
            ok = q.marked <= budget;
        }
        if ok {
            return true;
        }
        // The cancel: hand every pending node to the caller and leave the bitset zero.
        for ti in 0..tops {
            let mut tw = q.top.iget(ti);
            if tw == 0 {
                continue;
            }
            q.top.iset(ti, 0);
            while tw != 0 {
                let w = (ti << 6) + tw.trailing_zeros() as usize;
                tw &= tw - 1;
                let mut x = q.bits.iget(w);
                q.bits.iset(w, 0);
                while x != 0 {
                    let b = x.trailing_zeros() as usize;
                    x &= x - 1;
                    topo.push(unkey((w << 6) | b));
                }
            }
        }
        false
    }

    /// Rewrites `reach.topo` — the DFS's finish order — into ascending `key` order, the sequence
    /// `sort_unstable_by_key(key)` produces. Every reached node's key is marked in the two-level
    /// bitset ([`Reach::bits`] / [`Reach::top`]) and the set words are walked upward, the walk
    /// clearing as it goes so the scratch is zero on exit; `unkey` maps a key back to its node.
    /// Keys are unique per node (a step, or a live sequence position), so the walk emits exactly
    /// the sorted sequence with no tie to break. `O(n + keys / 4096)` for `n` reached nodes,
    /// touching only the words that hold a key, against the sort's `O(n log n)`; below
    /// [`MARK_WALK_MIN_NODES`] the sort is kept.
    pub(super) fn emit_ascending(
        reach: &mut Reach,
        keys: usize,
        key: impl Fn(usize) -> usize,
        unkey: impl Fn(usize) -> usize,
    ) {
        let n = reach.topo.len();
        if n < MARK_WALK_MIN_NODES {
            reach.topo.sort_unstable_by_key(|&node| key(node));
            return;
        }
        let words = keys.div_ceil(64);
        let tops = words.div_ceil(64);
        if reach.bits.len() < words {
            reach.bits.resize(words, 0);
        }
        if reach.top.len() < tops {
            reach.top.resize(tops, 0);
        }
        for &node in &reach.topo {
            let k = key(node);
            *reach.bits.iget_mut(k >> 6) |= 1u64 << (k & 63);
            *reach.top.iget_mut(k >> 12) |= 1u64 << ((k >> 6) & 63);
        }
        reach.topo.clear();
        for t in 0..tops {
            let mut tw = reach.top.iget(t);
            if tw == 0 {
                continue;
            }
            reach.top.iset(t, 0);
            while tw != 0 {
                let w = (t << 6) + tw.trailing_zeros() as usize;
                tw &= tw - 1;
                let mut x = reach.bits.iget(w);
                reach.bits.iset(w, 0);
                let base = w << 6;
                while x != 0 {
                    let b = x.trailing_zeros() as usize;
                    x &= x - 1;
                    reach.topo.push(unkey(base + b));
                }
            }
        }
        debug_assert_eq!(
            reach.topo.len(),
            n,
            "the mark-walk emit lost or duplicated a node"
        );
        debug_assert!(
            reach.topo.windows(2).all(|w| key(w[0]) < key(w[1])),
            "the mark-walk emit is not the ascending key order"
        );
    }

    /// Sparse `(L U) z = rhs` (FTRAN's LU part), writing the step-indexed solution into `out` (length
    /// `m`) and returning the support (the reachable steps). `out` must be zero on entry at every
    /// position this returns; the caller zeroes only what it later reads. The seed support `rhs_steps`
    /// is the RHS in **step space** (already permuted by `row_step`), with the values pre-scattered
    /// into `out`.
    pub(super) fn lu_ftran_sparse(
        &self,
        out: &mut [f64],
        rhs_steps: &[usize],
        support: &mut Vec<usize>,
        budget: usize,
    ) -> bool {
        // this route can stash too (below, after the eta pass) — but any *unarmed* sparse
        // solve still retires whatever is held, so only the armed entering solve leaves a stash.
        if !(self.spike_stash_armed.get() && self.ft_spike_reuse_sparse) {
            self.spike_stash_armed.set(false);
            self.spike_stash_valid.set(false);
        }

        let mut reach = self.reach.borrow_mut();
        // per-leg timers (compile out with the feature): boundaries at each leg end.
        #[cfg(feature = "ftran-profile")]
        self.sp_calls.set(self.sp_calls.get() + 1);
        #[cfg(feature = "ftran-profile")]
        let mut sp_t = std::time::Instant::now();

        // --- L forward solve: y[step] -= mult·y[k] for (step,mult) in l_cols[k]. Reachable set over
        // edges k→step. ---
        let l_ok = Self::reach_dfs_budget(
            &mut reach,
            rhs_steps.iter().copied(),
            |k, push| {
                for &step in self.l_cols.row_idx(k) {
                    push(step as usize);
                }
            },
            budget,
        );
        if !l_ok {
            #[cfg(feature = "ftran-profile")]
            {
                self.sp_cancel_l.set(self.sp_cancel_l.get() + 1);
                self.sp_cancel_steps.set(
                    self.sp_cancel_steps.get() + (reach.topo.len() + reach.stack.len()) as u64,
                );
            }
            // the cancel, before any arithmetic: only the seeds are live in `out`.
            for &k in rhs_steps {
                out[k] = 0.0;
            }
            return false;
        }
        #[cfg(feature = "ftran-profile")]
        {
            sp_t = Self::sp_bump(&self.sp_l_reach_nanos, sp_t);
        }
        // Process in ascending step order (a valid topological order for the forward solve — every
        // edge goes k→step with step>k). Sorting the *reachable* set keeps this O(nnz log nnz),
        // still far below the O(m) dense sweep on hyper-sparse instances.
        reach.topo.sort_unstable();
        for idx in 0..reach.topo.len() {
            let k = reach.topo[idx];
            let yk = out[k];
            if yk != 0.0 {
                let (ix, vx) = self.l_cols.row(k);
                #[cfg(feature = "solve-fma-count")]
                self.bump_fma(ix.len());
                for (&step, &mult) in ix.iter().zip(vx) {
                    *solve_get_mut(out, step as usize) -= mult * yk;
                }
            }
        }
        // The L-solve support is everything reachable from the RHS — the seed for the U back-solve.
        // Reused scratch (a per-call `reach.topo.clone()` before): distinct `RefCell` from `reach`,
        // held borrowed alongside it the way `sparse_work` is distinct from `work`.
        let mut l_support = self.solve_support_buf.borrow_mut();
        l_support.clear();
        l_support.extend_from_slice(&reach.topo);
        #[cfg(feature = "ftran-profile")]
        {
            self.st_calls.set(self.st_calls.get() + 1);
            self.st_seeds
                .set(self.st_seeds.get() + rhs_steps.len() as u64);
            self.st_after_l
                .set(self.st_after_l.get() + l_support.len() as u64);
            self.st_eta_count
                .set(self.st_eta_count.get() + self.ft_etas.len() as u64);
            self.st_eta_nnz
                .set(self.st_eta_nnz.get() + self.ft_etas.nnz() as u64);
        }
        #[cfg(feature = "ftran-profile")]
        {
            sp_t = Self::sp_bump(&self.sp_l_num_nanos, sp_t);
        }

        // --- Forrest–Tomlin chain: the dense FTRAN applies the FT row etas forward between
        // the L and U passes — mirror that sparsely. The etas are base-indexed and `out` is
        // in the base frame, so the L→U value conversion is gone; the support stays base.
        if !self.ft_etas.is_empty() {
            // Row etas forward, in eta order (an eta's `src` may be an earlier eta's `target`, so
            // membership must accumulate as we walk): `out[target] -= Σ f·out[src]`. An eta whose
            // target and sources are all outside the support is a structural no-op (every operand
            // reads 0.0 — exactly what the dense loop computes there); otherwise apply the same
            // arithmetic as the dense path and the target joins the support.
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
                #[cfg(feature = "solve-fma-count")]
                self.bump_fma(ix.len());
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
            sp_t = Self::sp_bump(&self.sp_eta_nanos, sp_t);
        }

        // **sparse spike stash.** `out` over `l_support` is now `R⁻¹L⁻¹P rhs` — the same
        // vector the dense route stashes, and the same one `ft_update` would rebuild. Hand over the
        // support rather than the buffer: outside `l_support` this `out` is not defined (the caller
        // only zeroes what it reads), so a wholesale copy would carry garbage.
        if self.spike_stash_armed.get() && self.ft_spike_reuse_sparse {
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
        self.st_after_eta
            .set(self.st_after_eta.get() + l_support.len() as u64);
        // --- U back solve: out[k] = (out[k] - Σ_{step≠k} val·out[step]) / diag[k] for
        // (step,val) in u_rows[k]. In the back solve out[k] depends on out[step] (step>k), so fill
        // propagates step→k — the *transpose* of the row view. Reachability over u_col_adj (column
        // view: s → {k : s ∈ u_rows[k]}, a superset of the true edges under an active chain —
        // every FT commit invalidates it, and the first sparse FTRAN after the update pays this
        // full O(nnz U) rebuild on demand) from the L-support gives U's fill; process descending. ---
        // **Per-triangle routing — the second leg decided on the first leg's count.** The L
        // leg's support (after the etas) is what the U back-solve will fill from; when it is
        // already dense the reachability pass would mark most of `m` and sort it, and the dense
        // sweep over the base-frame `out` is the cheaper U leg. `out` is base-indexed and zero
        // everywhere off `l_support`, which is exactly the dense loop's entry state, so the sweep
        // is the dense path's own U leg; the support it returns is the numeric one.
        if let Some(frac) = self.hyper_triangle.get()
            && l_support.len() as f64 > frac * self.m as f64
        {
            self.hyper_triangle_dense_legs
                .set(self.hyper_triangle_dense_legs.get() + 1);
            let recip = self.recip_pivots.get();
            let inv_diag = self.inv_diag.borrow();
            for i in (0..self.m).rev() {
                let b = self.u_perm[i];
                let mut acc = out[b];
                let (ix, vx) = self.u_rows.row(i);
                for (&cb, &val) in ix.iter().zip(vx) {
                    acc -= val * solve_get(out, cb as usize);
                }
                out[b] = if recip {
                    acc * inv_diag[i]
                } else {
                    acc / self.diag[i]
                };
            }
            support.clear();
            support.extend((0..self.m).filter(|&b| out[b] != 0.0));
            #[cfg(feature = "ftran-profile")]
            {
                let _ = Self::sp_bump(&self.sp_u_num_nanos, sp_t);
            }
            return true;
        }
        // wide-bump-probe: the sparse-reachability U solve is the other store consumer — count
        // the read and any cold-store rebuild it forces (same accounting as the colscatter path).
        #[cfg(feature = "wide-bump-probe")]
        let wbp_cold_sp = !self.u_col_adj_valid.get();
        if !self.u_col_adj_valid.get() {
            #[cfg(feature = "wide-bump-probe")]
            let wbp_rt0 = std::time::Instant::now();
            self.rebuild_u_col_adj();
            #[cfg(feature = "wide-bump-probe")]
            {
                let mut p = self.wbp.borrow_mut();
                p.rebuild_calls += 1;
                p.rebuild_nanos += wbp_rt0.elapsed().as_nanos() as u64;
                p.rebuild_nnz_u += self.u_rows.total_nnz() as u64;
            }
            #[cfg(feature = "ftran-profile")]
            {
                self.sp_adj_rebuilds.set(self.sp_adj_rebuilds.get() + 1);
                sp_t = Self::sp_bump(&self.sp_adj_rebuild_nanos, sp_t);
            }
        }
        #[cfg(feature = "wide-bump-probe")]
        {
            let mut p = self.wbp.borrow_mut();
            p.store_reads += 1;
            if wbp_cold_sp {
                p.cold_reads += 1;
            }
        }
        // mark the adjacency HOT — a consumption since the last update licenses the next
        // FT commit to patch it through the rewrite instead of invalidating (patching pays per
        // update, so only a structure something reads is worth maintaining).
        self.u_col_adj_hot.set(true);
        let u_adj = self.u_col_adj.borrow();
        // `u_col_adj` is base-column indexed and its rows are U-positions. The L-support is in
        // the base frame; seed the reach at the matching U-positions (`u_perm_inv`) and expand a
        // U-position `i` through its base column `u_perm[i]`. The reach set is U-positions.
        // The anchored store labels its rows by base id, so an edge is expanded through
        // `u_perm_inv` to reach the U-position the reach graph is built on — HiGHS pays the same
        // lookup on the same edge (`u_pivot_lookup`). Order within a list is irrelevant either way:
        // `reach.topo` is sorted before the numeric pass, so only the reachable SET is observable.
        // Two closures, one branch outside the DFS — never one inside its edge loop.
        let u_ok = if self.column_driven_anchor {
            Self::reach_dfs_budget(
                &mut reach,
                l_support.iter().map(|&b| self.u_perm_inv[b]),
                |i, push| {
                    for &b in u_adj.row(self.u_perm[i]) {
                        push(self.u_perm_inv[b as usize]);
                    }
                },
                budget,
            )
        } else {
            Self::reach_dfs_budget(
                &mut reach,
                l_support.iter().map(|&b| self.u_perm_inv[b]),
                |i, push| {
                    for &k in u_adj.row(self.u_perm[i]) {
                        push(k as usize);
                    }
                },
                budget,
            )
        };
        drop(u_adj);
        if !u_ok {
            #[cfg(feature = "ftran-profile")]
            {
                self.sp_cancel_u.set(self.sp_cancel_u.get() + 1);
                self.sp_cancel_steps.set(
                    self.sp_cancel_steps.get() + (reach.topo.len() + reach.stack.len()) as u64,
                );
            }
            // the cancel, after the L leg: everything the L solve and the etas wrote sits on
            // `l_support` (the eta targets were pushed onto it), so zeroing it restores `out`.
            // A spike stashed above is the L leg's alone and stays valid — the dense sweep the
            // caller runs now would stash the same vector.
            for &k in l_support.iter() {
                out[k] = 0.0;
            }
            return false;
        }
        #[cfg(feature = "ftran-profile")]
        {
            sp_t = Self::sp_bump(&self.sp_u_reach_nanos, sp_t);
        }
        reach.topo.sort_unstable();
        #[cfg(feature = "ftran-profile")]
        {
            sp_t = Self::sp_bump(&self.sp_u_sort_nanos, sp_t);
            let adj = self.u_col_adj.borrow();
            self.st_adj_live
                .set(self.st_adj_live.get() + adj.live as u64);
            self.st_u_nnz
                .set(self.st_u_nnz.get() + self.u_rows.total_nnz() as u64);
        }
        let recip = self.recip_pivots.get();
        let inv_diag = self.inv_diag.borrow();
        // Descending U-position is the valid topological order for the back solve.
        for idx in (0..reach.topo.len()).rev() {
            let i = reach.topo[idx];
            let b = self.u_perm[i];
            let mut acc = out[b];
            // `u_rows[i]` is off-diagonals only → branchless. Base entries.
            let (ix, vx) = self.u_rows.row(i);
            #[cfg(feature = "ftran-profile")]
            {
                self.sp_u_entries
                    .set(self.sp_u_entries.get() + ix.len() as u64);
                self.sp_u_zero_entries.set(
                    self.sp_u_zero_entries.get() + vx.iter().filter(|&&v| v == 0.0).count() as u64,
                );
                self.sp_u_zero_nodes
                    .set(self.sp_u_zero_nodes.get() + u64::from(out[b] == 0.0));
            }
            #[cfg(feature = "solve-fma-count")]
            self.bump_fma(ix.len());
            for (&cb, &val) in ix.iter().zip(vx) {
                acc -= val * solve_get(out, cb as usize);
            }
            out[b] = if recip {
                acc * inv_diag[i]
            } else {
                acc / self.diag[i]
            };
        }
        support.clear();
        // Return the support in the base frame (the caller scatters via base-indexed `piv_col`).
        support.extend(reach.topo.iter().map(|&i| self.u_perm[i]));
        #[cfg(feature = "ftran-profile")]
        {
            self.st_after_u
                .set(self.st_after_u.get() + support.len() as u64);
            self.st_numeric.set(
                self.st_numeric.get() + support.iter().filter(|&&b| out[b] != 0.0).count() as u64,
            );
        }
        #[cfg(feature = "ftran-profile")]
        {
            let _ = Self::sp_bump(&self.sp_u_num_nanos, sp_t);
        }
        true
    }

    /// Sparse `(L U)ᵀ w = rhs` (BTRAN's LU part), writing the step-indexed solution into `out` and
    /// returning its support. `(L U)ᵀ = Uᵀ Lᵀ`: forward solve `Uᵀ s = rhs` then back solve
    /// `Lᵀ w = s`, mirroring [`lu_btran`](Self::lu_btran). `rhs_steps` is the RHS in step space
    /// (permuted by `col_step`), values pre-scattered into `out`.
    pub(super) fn lu_btran_sparse(
        &self,
        out: &mut [f64],
        rhs_steps: &[usize],
        support: &mut Vec<usize>,
        budget: usize,
    ) -> bool {
        // any solve other than the armed dense FTRAN retires the spike stash, so a stale
        // intermediate can never reach the update.
        self.spike_stash_armed.set(false);
        self.spike_stash_valid.set(false);

        let mut reach = self.reach.borrow_mut();

        // --- Forward Uᵀ s = d: sₖ = d/diag at base index `b = u_perm[i]`, then scatter to the base
        // column ids in u_rows[i]. Nodes are U-positions; the base seeds (`rhs_steps`, in the
        // base frame under Z) map in via `u_perm_inv`, and a U-position `i` expands through its base
        // column entries (`u_perm_inv[cb]`). ---
        // `u_rows[i]` is off-diagonals only → every entry is a genuine off-diagonal edge.
        let u_ok = Self::reach_dfs_budget(
            &mut reach,
            rhs_steps.iter().map(|&b| self.u_perm_inv[b]),
            |i, push| {
                for &cb in self.u_rows.row_idx(i) {
                    push(self.u_perm_inv[cb as usize]);
                }
            },
            budget,
        );
        if !u_ok {
            // the cancel, before any arithmetic: only the seeds are live in `out`.
            for &b in rhs_steps {
                out[b] = 0.0;
            }
            return false;
        }
        reach.topo.sort_unstable();
        let recip = self.recip_pivots.get();
        let inv_diag = self.inv_diag.borrow();
        for idx in 0..reach.topo.len() {
            let i = reach.topo[idx];
            let b = self.u_perm[i];
            let sk = if recip {
                out[b] * inv_diag[i]
            } else {
                out[b] / self.diag[i]
            };
            out[b] = sk;
            if sk != 0.0 {
                let (ix, vx) = self.u_rows.row(i);
                #[cfg(feature = "solve-fma-count")]
                self.bump_fma(ix.len());
                for (&cb, &val) in ix.iter().zip(vx) {
                    *solve_get_mut(out, cb as usize) -= val * sk;
                }
            }
        }
        // Reused scratch (a per-call `reach.topo.clone()` before): distinct `RefCell` from `reach`,
        // held borrowed alongside it the way `sparse_work` is distinct from `work`. The support is
        // carried in the base frame (the eta and Lᵀ legs are base-indexed).
        let mut u_support = self.solve_support_buf.borrow_mut();
        u_support.clear();
        u_support.extend(reach.topo.iter().map(|&i| self.u_perm[i]));

        // --- Forrest–Tomlin chain: the dense BTRAN applies the row etas reversed+transposed
        // between the Uᵀ and Lᵀ passes — mirror that sparsely. The etas are base-indexed and
        // `out`/`u_support` are already in the base frame, so the U→base scatter is gone.
        if !self.ft_etas.is_empty() {
            // Etas reversed: `out[src] -= f·out[target]` — the sources join the support when the
            // target carries a nonzero (the dense loop's own `yt != 0.0` guard; a zero target
            // contributes nothing). Walk descending so a later eta's target can be fed by an
            // earlier-walked one, with membership accumulating.
            reach.begin();
            for &k in u_support.iter() {
                reach.mark(k);
            }
            for e in (0..self.ft_etas.len()).rev() {
                let target = self.ft_etas.target[e] as usize;
                if !reach.seen(target) {
                    continue; // out[target] is structurally zero — the dense loop's no-op case
                }
                let yt = out[target];
                if yt == 0.0 {
                    continue; // numerically zero — same skip as the dense path
                }
                let (ix, vx) = self.ft_etas.mults.row(e);
                #[cfg(feature = "solve-fma-count")]
                self.bump_fma(ix.len());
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

        // --- Back Lᵀ w = s: w[k] = s[k] - Σ mult·w[step] for (step,mult) in l_cols[k] (step>k). Fill
        // propagates step→k — the transpose of the row view. Reachability over l_col_adj (column
        // view: s → {k : s ∈ l_cols[k]}) from the Uᵀ-support; process descending. ---
        // **Per-triangle routing** (mirror of the FTRAN switch): the Uᵀ leg's support decides
        // the Lᵀ leg. `out` is step-indexed and zero off `u_support` — the dense Lᵀ loop's entry
        // state — so the sweep is the dense path's own back leg.
        if let Some(frac) = self.hyper_triangle.get()
            && u_support.len() as f64 > frac * self.m as f64
        {
            self.hyper_triangle_dense_legs
                .set(self.hyper_triangle_dense_legs.get() + 1);
            for k in (0..self.m).rev() {
                let mut acc = out[k];
                let (ix, vx) = self.l_cols.row(k);
                for (&step, &mult) in ix.iter().zip(vx) {
                    acc -= mult * solve_get(out, step as usize);
                }
                out[k] = acc;
            }
            support.clear();
            support.extend((0..self.m).filter(|&k| out[k] != 0.0));
            return true;
        }
        let l_ok = Self::reach_dfs_budget(
            &mut reach,
            u_support.iter().copied(),
            |s, push| {
                for &k in &self.l_col_adj[s] {
                    push(k);
                }
            },
            budget,
        );
        if !l_ok {
            // the cancel, after the U leg: the U solve and the etas wrote only `u_support`
            // positions (the eta sources were pushed onto it).
            for &b in u_support.iter() {
                out[b] = 0.0;
            }
            return false;
        }
        reach.topo.sort_unstable();
        for idx in (0..reach.topo.len()).rev() {
            let k = reach.topo[idx];
            let mut acc = out[k];
            let (ix, vx) = self.l_cols.row(k);
            #[cfg(feature = "solve-fma-count")]
            self.bump_fma(ix.len());
            for (&step, &mult) in ix.iter().zip(vx) {
                acc -= mult * solve_get(out, step as usize);
            }
            out[k] = acc;
        }
        support.clear();
        support.extend_from_slice(&reach.topo);
        true
    }
}

#[cfg(test)]
mod seam_tests {
    //! The two solve-kernel seams pinned at the mechanism: the mark-walk emit is the sorted
    //! order for every reached-set size and key map, and the in-place reach is the copying
    //! reach's set, in its finish order, with its cancel verdicts.
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn shuffled(&mut self, n: usize) -> Vec<usize> {
            let mut v: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = self.below(i + 1);
                v.swap(i, j);
            }
            v
        }
    }

    #[test]
    fn the_key_ordered_solve_matches_reach_then_order() {
        // A random triangular graph over `n` nodes whose edges all run up the key order (or,
        // descending, down it), keys a permutation of the nodes. The key-ordered solve must reach
        // the set the depth-first pass reaches, solve it in the order the sort gives, and compute
        // the same forward substitution bit for bit; past the budget both refuse.
        let n = 3000;
        let mut rng = Lcg(11);
        let perm = rng.shuffled(n);
        let mut inv = vec![0usize; n];
        for (node, &k) in perm.iter().enumerate() {
            inv[k] = node;
        }
        for descending in [false, true] {
            // children[node]: (child, multiplier), every child's key past the node's in walk order.
            let mut children: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            for node in 0..n {
                for _ in 0..(rng.next() % 4) {
                    let k = perm[node];
                    let span = if descending { k } else { n - 1 - k };
                    if span == 0 {
                        continue;
                    }
                    let step = 1 + (rng.next() as usize % span.min(40));
                    let ck = if descending { k - step } else { k + step };
                    let mult = (rng.next() % 1000) as f64 / 997.0 - 0.5;
                    children[node].push((inv[ck], mult));
                }
            }
            let mut reach = Reach::new(n);
            for trial in 0..40 {
                let seeds: Vec<usize> = (0..1 + trial % 7)
                    .map(|_| rng.next() as usize % n)
                    .collect();
                let mut y0 = vec![0.0f64; n];
                for (i, &s) in seeds.iter().enumerate() {
                    y0[s] = 1.0 + i as f64;
                }
                // Reference: reach, order by key, substitute.
                let idx: Vec<Vec<usize>> = children
                    .iter()
                    .map(|c| c.iter().map(|&(j, _)| j).collect())
                    .collect();
                assert!(SparseLu::reach_dfs_slices(
                    &mut reach,
                    seeds.iter().copied(),
                    |k| idx[k].as_slice(),
                    usize::MAX
                ));
                let mut expect = reach.topo.clone();
                expect.sort_unstable_by_key(|&node| perm[node]);
                if descending {
                    expect.reverse();
                }
                let mut y_ref = y0.clone();
                for &node in &expect {
                    let v = y_ref[node];
                    for &(j, m) in &children[node] {
                        y_ref[j] -= m * v;
                    }
                }
                // Key-ordered.
                let mut y = y0.clone();
                let ok = SparseLu::solve_in_key_order(
                    &mut reach,
                    n,
                    descending,
                    seeds.iter().copied(),
                    |node| perm[node],
                    |k| inv[k],
                    usize::MAX,
                    |node, q| {
                        let v = y[node];
                        for &(j, m) in &children[node] {
                            y[j] -= m * v;
                            q.push(j);
                        }
                    },
                );
                assert!(ok);
                assert_eq!(reach.topo, expect, "descending={descending} trial={trial}");
                assert!(
                    y.iter()
                        .zip(&y_ref)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "values differ, descending={descending} trial={trial}"
                );
                // The budget: both refuse exactly when the reached set is larger than it.
                let size = expect.len();
                for budget in [size.saturating_sub(1), size] {
                    let dfs = SparseLu::reach_dfs_slices(
                        &mut reach,
                        seeds.iter().copied(),
                        |k| idx[k].as_slice(),
                        budget,
                    );
                    let keyed = SparseLu::solve_in_key_order(
                        &mut reach,
                        n,
                        descending,
                        seeds.iter().copied(),
                        |node| perm[node],
                        |k| inv[k],
                        budget,
                        |node, q| {
                            for &(j, _) in &children[node] {
                                q.push(j);
                            }
                        },
                    );
                    assert_eq!(dfs, keyed, "budget {budget} of {size}");
                    assert!(
                        reach.bits.iter().all(|&w| w == 0) && reach.top.iter().all(|&w| w == 0),
                        "the solve left its scratch dirty"
                    );
                }
            }
        }
    }

    #[test]
    fn the_mark_walk_emits_the_sorted_order_for_every_size_and_key_map() {
        let keys = 5000;
        let mut rng = Lcg(7);
        // node → key is a permutation of the key space; `inv` maps a key back to its node.
        let perm = rng.shuffled(keys);
        let mut inv = vec![0usize; keys];
        for (node, &k) in perm.iter().enumerate() {
            inv[k] = node;
        }
        let mut reach = Reach::new(keys);
        for &n in &[0usize, 1, 2, 31, 32, 33, 63, 64, 65, 100, 1000, 4999, 5000] {
            for identity in [true, false] {
                let mut nodes = rng.shuffled(keys);
                nodes.truncate(n);
                reach.begin();
                reach.topo.extend_from_slice(&nodes);
                let mut expect = nodes.clone();
                if identity {
                    expect.sort_unstable();
                    SparseLu::emit_ascending(&mut reach, keys, |k| k, |k| k);
                } else {
                    expect.sort_unstable_by_key(|&node| perm[node]);
                    SparseLu::emit_ascending(&mut reach, keys, |node| perm[node], |k| inv[k]);
                }
                assert_eq!(reach.topo, expect, "n={n} identity={identity}");
                assert!(
                    reach.bits.iter().all(|&w| w == 0) && reach.top.iter().all(|&w| w == 0),
                    "the walk left its scratch dirty at n={n}"
                );
            }
        }
    }

    #[test]
    fn the_in_place_reach_is_the_copying_reach_set_order_and_cancel() {
        let m = 3000;
        let mut rng = Lcg(11);
        // A random strictly-triangular structure: node `i`'s run names larger nodes only.
        let adj: Vec<Vec<u32>> = (0..m)
            .map(|i| {
                let degree = rng.below(5);
                let mut run: Vec<u32> = (0..degree)
                    .map(|_| (i + 1 + rng.below(m - i)) as u32)
                    .filter(|&c| (c as usize) < m)
                    .collect();
                run.sort_unstable();
                run.dedup();
                run
            })
            .collect();
        let mut copying = Reach::new(m);
        let mut in_place = Reach::new(m);
        let mut cancelled = 0usize;
        for trial in 0..60 {
            let seeds: Vec<usize> = (0..1 + rng.below(6)).map(|_| rng.below(m)).collect();
            for budget in [usize::MAX, 4, 32, 256] {
                let ok_a = SparseLu::reach_dfs_budget(
                    &mut copying,
                    seeds.iter().copied(),
                    |k, push| {
                        for &c in &adj[k] {
                            push(c as usize);
                        }
                    },
                    budget,
                );
                let ok_b = SparseLu::reach_dfs_slices(
                    &mut in_place,
                    seeds.iter().copied(),
                    |k| adj[k].as_slice(),
                    budget,
                );
                assert_eq!(
                    ok_a, ok_b,
                    "trial {trial} budget {budget}: the cancel verdicts differ"
                );
                if ok_a {
                    assert_eq!(
                        copying.topo, in_place.topo,
                        "trial {trial} budget {budget}: the finish orders differ"
                    );
                    assert!(!copying.topo.is_empty());
                } else {
                    cancelled += 1;
                }
            }
        }
        assert!(
            cancelled > 0,
            "no trial cancelled — the budget path was never compared"
        );
    }
}
