//! **Forrest–Tomlin update + factor-structure rebuilds** carved out of `SparseLu`:
//! the per-pivot FT row-eta `ft_update` (spike L-solve, cyclic bump permutation, single-row
//! elimination), the transpose/column adjacency builders the hyper-sparse solves traverse
//! (`build_transpose_adj`, `rebuild_u_col_adj`, `rebuild_u_cols`), and the off-diagonal
//! debug invariant. Move-only; the `FtEtaFile` type itself stays in [`super`] (shared with the
//! solves, which read the eta chain). Methods are `pub(super)` where `factorize`, the solves, or
//! the `impl Basis` wrappers call them. See Forrest-Tomlin update design — how lp einheit realizes the FT basis update., Basis factorization — the inner-loop bottleneck of the einheit-lp: every simplex iteration solves against the factorized basis..

use super::*;

impl SparseLu {
    /// Build the transpose (column) adjacency `u_col_adj` / `l_col_adj` from the step-indexed row
    /// views. For U, `u_col_adj[s]` lists the steps `k` whose row references column-step `s` (an
    /// off-diagonal `s ∈ u_rows[k]`); for L, `l_col_adj[s]` lists the steps `k` whose column lists
    /// `s` as an eliminated row (`s ∈ l_cols[k]`). These are exactly the back-solve fill graphs
    /// (`s → k`). Called once at the end of `refactorize`.
    pub(super) fn build_transpose_adj(&mut self) {
        let m = self.m;
        self.l_col_adj = vec![Vec::new(); m];
        self.l_nonempty.clear();
        for k in 0..m {
            let row = self.l_cols.row_idx(k);
            if !row.is_empty() {
                self.l_nonempty.push(k as u32);
            }
            for &s in row {
                self.l_col_adj[s as usize].push(k);
            }
        }
        // The packed scheme reads its own column store, never `u_col_adj` — skip the build.
        if self.ft_scheme != FtScheme::Packed {
            self.rebuild_u_col_adj();
        }
    }

    /// Rebuild `u_col_adj` from the current `u_rows` and mark it valid. `O(nnz(U))`. Runs at every
    /// refactorize, and on demand when a chained sparse FTRAN finds the adjacency stale (—
    /// `&self` via the `RefCell`, since the solves are `&self`).
    ///
    /// **Flat two-pass rebuild **: count per column-step → offsets → fill with `k`
    /// ascending (the per-column edge order is identical to the previous nested form's push
    /// order, so the reachability DFS — and the whole sparse solve — is byte-identical). All
    /// buffers (descriptors, arena, the cursor scratch) are retained across rebuilds: zero
    /// steady-state allocation. A fresh build has `cap == len`; the incremental commit patch's
    /// insertions grow slots by tail relocation as needed.
    pub(super) fn rebuild_u_col_adj(&self) {
        let m = self.m;
        // sizing probe: what one on-demand rebuild costs, against which the row-driven
        // above-window scan it would let the update skip has to be compared.
        #[cfg(feature = "iter-profile")]
        let rb_t = std::time::Instant::now();
        #[cfg(feature = "iter-profile")]
        self.ftp_adj_rebuilds.set(self.ftp_adj_rebuilds.get() + 1);
        let mut adj = self.u_col_adj.borrow_mut();
        // Pass 1 — count edges per column-step `s` into `len`.
        adj.len.clear();
        adj.len.resize(m, 0);
        for k in 0..m {
            // `u_rows[k]` is off-diagonals only → every `s` is a genuine off-diagonal edge `s → k`.
            for &s in self.u_rows.row_idx(k) {
                adj.len[s as usize] += 1;
            }
        }
        // Offsets from the counts; a fresh build packs the arena (`cap == len`).
        adj.off.clear();
        adj.off.reserve(m);
        let mut acc = 0u32;
        for s in 0..m {
            adj.off.push(acc);
            acc += adj.len[s];
        }
        adj.cap.clear();
        {
            // Reborrow through the `RefMut` so the field borrows split.
            let adj = &mut *adj;
            adj.cap.extend_from_slice(&adj.len);
        }
        // Pass 2 — fill both lanes (: the value lane rides the same cursors), `k` ascending,
        // via per-column cursors seeded from the slot offsets.
        adj.idx.clear();
        adj.idx.resize(acc as usize, 0);
        adj.val.clear();
        adj.val.resize(acc as usize, 0.0);
        let mut cur = self.u_col_adj_cur.borrow_mut();
        cur.clear();
        cur.extend_from_slice(&adj.off);
        // The anchored store labels a row by its **base row id** (`u_perm[k]`), the carry by its
        // U-position `k`. Branch outside the fill loop, not inside it.
        if self.u_anchor {
            for k in 0..m {
                let label = self.u_perm[k] as u32;
                let (ix, vx) = self.u_rows.row(k);
                for (&s, &v) in ix.iter().zip(vx) {
                    let c = &mut cur[s as usize];
                    adj.idx[*c as usize] = label;
                    adj.val[*c as usize] = v;
                    *c += 1;
                }
            }
        } else {
            for k in 0..m {
                let (ix, vx) = self.u_rows.row(k);
                for (&s, &v) in ix.iter().zip(vx) {
                    let c = &mut cur[s as usize];
                    adj.idx[*c as usize] = k as u32;
                    adj.val[*c as usize] = v;
                    *c += 1;
                }
            }
        }
        // a fresh rebuild packs exactly `acc` live edges (cap == len, no headroom yet).
        adj.live = acc as usize;
        drop(cur);
        drop(adj);
        self.u_col_adj_valid.set(true);
        #[cfg(feature = "iter-profile")]
        self.ftp_adj_rebuild_nanos
            .set(self.ftp_adj_rebuild_nanos.get() + rb_t.elapsed().as_nanos() as u64);
    }

    /// **differential self-check (debug builds only)**: the incrementally-patched adjacency
    /// must equal a from-scratch rebuild — contents AND per-column order (the byte-identity
    /// invariant). Runs after every patched FT commit in debug builds, so the entire test suite
    /// doubles as the patch's correctness gate; release builds never execute it. Panics on
    /// divergence. The rebuild it compares against replaces the patched structure with identical
    /// contents, so passing leaves the state unchanged in meaning. (: base-column indexed,
    /// U-position row labels — the comparison is frame-agnostic.)
    #[cfg(debug_assertions)]
    pub(super) fn verify_u_col_adj_matches_rebuild(&self) {
        // the maintained `live` counter must equal `Σ len[s]` (the invariant the
        // consumption-aware guard trades on). Checked here before the rebuild resets it, so every
        // FT-exercising test also gates the counter's incremental maintenance.
        {
            let adj = self.u_col_adj.borrow();
            let sum_len: usize = adj.len.iter().map(|&l| l as usize).sum();
            assert_eq!(
                adj.live, sum_len,
                "u_col_adj.live diverged from Σ len[s] (counter maintenance)"
            );
        }
        // The anchored store's lists carry no order (append + swap-with-last), so the patch and a
        // fresh rebuild agree as **multisets** of `(label, value)` pairs, not as sequences. Sorting
        // both sides is not a weaker check — under the anchored discipline the intra-list order is
        // semantically inert (the only consumers scatter to distinct rows or sort `topo`), so a
        // sequence comparison would be asserting a property the design does not claim.
        let anchored = self.u_anchor;
        let key = |idx: &[u32], val: &[f64]| -> Vec<(u32, u64)> {
            let mut pairs: Vec<(u32, u64)> = idx
                .iter()
                .zip(val)
                // compare the value lane by BIT pattern so a signed-zero / NaN slip cannot
                // hide behind float equality.
                .map(|(&i, &v)| (i, v.to_bits()))
                .collect();
            if anchored {
                pairs.sort_unstable();
            }
            pairs
        };
        let patched: Vec<Vec<(u32, u64)>> = {
            let adj = self.u_col_adj.borrow();
            (0..self.m)
                .map(|s| key(adj.row(s), adj.row_vals(s)))
                .collect()
        };
        self.rebuild_u_col_adj();
        let adj = self.u_col_adj.borrow();
        for (s, want) in patched.iter().enumerate() {
            let got = key(adj.row(s), adj.row_vals(s));
            assert_eq!(
                want, &got,
                "u_col_adj commit patch diverged from the rebuild at base column {s} \
                 (label + value lane)"
            );
        }
    }

    /// The FT elimination's walk over the bump window `(s, t]`: forward-eliminate the bump row
    /// against each shifted row (ascending U-position), clearing the bump row's entry in the shifted
    /// row's base column `bk` with that row's diagonal as pivot and recording one row-eta multiplier
    /// keyed by `bk` (base — π-invariant). Fill lands in `acc` and is tracked in
    /// `acc_support`; `shifted_meta` collects the `(dest, diag)` pairs the commit rewrites.
    ///
    /// **`RIDES` is's selector and is a const, not a flag.** When true the walk also records
    /// the shifted rows' spike nonzeros into `shift_nz`, so the commit's append pass can read them
    /// instead of gathering this same window a second time. When false that recording — including
    /// the `sv != 0.0` test feeding it — does not exist in the monomorphization at all, so the
    /// default path executes exactly the carry's instructions. A runtime `bool` tested per position
    /// would have taxed the carry for a lever that ships off, and would have taxed it *equally in
    /// both arms* of a same-binary ABBA, where it cancels and is therefore invisible.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eliminate_bump_window<const RIDES: bool>(
        &self,
        s: usize,
        t: usize,
        bump_base: usize,
        spike: &[f64],
        acc: &mut [f64],
        acc_support: &mut Vec<usize>,
        shifted_meta: &mut Vec<(usize, f64)>,
        mults: &mut Vec<(usize, f64)>,
        shift_nz: &mut Vec<(u32, u32, f64)>,
    ) {
        for k in (s + 1)..=t {
            let bk = self.u_perm[k]; // base row of the shifted row at U-position k
            let sv = spike[bk]; // its spike sub-diagonal entry
            if RIDES && sv != 0.0 {
                // `sv` is already in a register — the commit's append pass would otherwise
                // re-gather it. Ascending `k` here IS the carry's append and class-2 insert order.
                shift_nz.push((k as u32, bk as u32, sv));
            }
            // `new_step(k)` restricted to this window is exactly `k - 1` (`s < k ≤ t`): the shifted
            // row's NEW U-position, and the diag rewrite key.
            let dest = k - 1;
            let (ix, vx) = self.u_rows.row(k);
            // the diagonal lives in `diag[k]` (no longer scanned out of `u_rows[k]`).
            let diag_k = self.diag[k];
            shifted_meta.push((dest, diag_k));
            if acc[bk] != 0.0 && diag_k != 0.0 {
                let f = acc[bk] / diag_k;
                if f != 0.0 {
                    mults.push((bk, f));
                    // /: `u_rows[k]` is off-diagonals only, base column ids → no relabel and
                    // no entry equals `bk` (the diagonal), so the old `c != dest` guard is dropped.
                    for (&cb, &val) in ix.iter().zip(vx) {
                        let c = cb as usize;
                        if acc[c] == 0.0 {
                            acc_support.push(c);
                        }
                        acc[c] -= f * val;
                    }
                    // The spike sub-diagonal — the last entry of the shifted row (at `bump_base`).
                    if sv != 0.0 && bump_base != bk {
                        if acc[bump_base] == 0.0 {
                            acc_support.push(bump_base);
                        }
                        acc[bump_base] -= f * sv;
                    }
                    acc[bk] = 0.0; // eliminated
                }
            }
        }
    }

    /// One **Forrest–Tomlin** basis update, replacing the leaving basis column with the
    /// raw entering column `a_q` as `aq_rows`/`aq_vals` (original row indices, the column store's
    /// own two-slice form). The factorization is
    /// `B = Pᵀ L R U`; this leaves `L` untouched, rewrites `U` over the bump range `[s, t]`, appends
    /// one row eta to `R` ([`FtEtaFile`]), and patches the step↔original maps and the hyper-sparse transpose
    /// adjacency. Returns `false` (and leaves the factorization untouched) when the spike's pivot is
    /// numerically unsafe — the driver then refactorizes. See `Forrest-Tomlin update design — how lp einheit realizes the FT basis update.`.
    ///
    /// Step space (`pos = 0..m`, the elimination order) is the working frame:
    /// `piv_col[pos]` / `piv_row[pos]` are the original column / row a step owns;
    /// `col_step` / `row_step` are their inverses.
    pub(super) fn ft_update(&mut self, leaving: usize, aq_rows: &[u32], aq_vals: &[f64]) -> bool {
        let m = self.m;
        debug_assert!(self.factorized, "FT update against an unfactorized basis");
        // phase decomposition: one Instant per phase seam, accumulated into the ftp_*
        // cells and printed at drop. Compiles out of a default build with the feature.
        #[cfg(feature = "iter-profile")]
        let ftp_t = std::time::Instant::now();

        // --- spike₀ = L⁻¹ P a_q : forward-solve the base L against the raw entering column, in
        //     step space. (P maps original row → step via `row_step`.) ---
        // time just the malloc of the per-pivot spike (the alloc a hoisted buffer would remove).
        #[cfg(feature = "ftran-profile")]
        let a_t0 = std::time::Instant::now();
        let mut spike = std::mem::take(&mut self.ft_spike);
        // **.** The entering FTRAN already produced `R^-1 L^-1 P a_q` on its way to `B^-1 a_q`.
        // When it stashed it, swap it in and skip the seed, the L walk, the eta pass AND the `O(m)`
        // zeroing below — all of which would recompute a vector we are holding. Falls back whenever
        // the stash is absent (sparse-routed entering solve, an intervening solve, a refactorize).
        let reused = self.ft_spike_reuse && self.spike_stash_valid.get();
        if reused {
            if self.spike_stash_is_sparse.get() {
                // sparse route: the stash is a support, not a buffer — the seed, the `L` walk
                // and the eta pass all go. removes the remaining `O(m)`: when the previous
                // support is known, zero exactly those positions instead of the whole buffer. That
                // is the half the sparse stash was missing when it lost alone
                // (2026-08-02-sparse-spike-stash-refused (Extending the ADR 0030 spike stash to the SPARSE-routed entering FTRAN takes the hit rate to 100% on every cell — 80bau3b goes 0% -> 100%, greenbea 64.6% -> 100% — and is REFUSED: Sprint 1.0073, Cruise 0.9979. A sparse-routed solve's recompute was already cheap (its L walk covers only the reachable set) while ft_update still pays the O(m) clear to stage the scatter, so the stash trades a cheap recompute for bookkeeping. The NODE leg is the exception and wins hard (0.9424 / 0.9604), which points at the real fix: clear only the previous support and make the whole update path O(nnz). Seam kept default-off; the carry is byte-for-byte ADR 0030.) (Extending the ADR 0030 (the FT update reuses the entering FTRAN's intermediate instead of recomputing it) spike stash to the SPARSE-routed entering FTRAN takes the hit rate to 100% on every cell — 80bau3b goes 0% -> 100%, greenbea 64.6% -> 100% — and is REFUSED: Sprint 1.0073, Cruise 0.9979. A sparse-routed solve's recompute was already cheap (its L walk covers only the reachable set) while ft_update still pays the O(m) clear to stage the scatter, so the stash trades a cheap recompute for bookkeeping. The NODE leg is the exception and wins hard (0.9424 / 0.9604), which points at the real fix: clear only the previous support and make the whole update path O(nnz). Seam kept default-off; the carry is byte-for-byte ADR 0030.)), so the two ship as a pair.
                let sparse_clear = self.ft_spike_sparse_clear
                    && self.ft_spike_prev_valid.get()
                    && spike.len() == m;
                if sparse_clear {
                    let prev = self.ft_spike_prev_support.borrow();
                    #[cfg(feature = "iter-profile")]
                    {
                        self.spike_clear_sparse_hits
                            .set(self.spike_clear_sparse_hits.get() + 1);
                        self.spike_clear_zeroed
                            .set(self.spike_clear_zeroed.get() + prev.len() as u64);
                        self.spike_clear_would_zero
                            .set(self.spike_clear_would_zero.get() + m as u64);
                    }
                    for &p in prev.iter() {
                        spike[p as usize] = 0.0;
                    }
                    // A missed position would leave a stale nonzero in the spike and corrupt the
                    // update silently — cheap to rule out where it costs nothing.
                    #[cfg(debug_assertions)]
                    debug_assert!(
                        spike.iter().all(|&v| v == 0.0),
                        ": the tracked support did not cover every nonzero in the spike"
                    );
                } else {
                    spike.clear();
                    spike.resize(m, 0.0);
                }
                let stash = self.spike_stash_sparse.borrow();
                for &(k, v) in stash.iter() {
                    spike[k as usize] = v;
                }
                // Record the new support for the next update's clear and for THIS update's
                // two spike scans — one list, two consumers, so either lever arms it.
                if self.ft_spike_sparse_clear || self.ft_spike_scan_sparse {
                    let mut prev = self.ft_spike_prev_support.borrow_mut();
                    prev.clear();
                    prev.extend(stash.iter().map(|&(k, _)| k));
                    self.ft_spike_prev_valid.set(true);
                }
            } else {
                std::mem::swap(&mut spike, &mut *self.spike_stash.borrow_mut());
                debug_assert_eq!(spike.len(), m, "stash length must match m");
                // the swapped-in buffer's support is not tracked — retire the arm so the
                // next clear falls back to `O(m)` rather than trusting a stale list.
                self.ft_spike_prev_valid.set(false);
            }
            self.spike_stash_valid.set(false);
            #[cfg(feature = "iter-profile")]
            self.spike_reuse_hits.set(self.spike_reuse_hits.get() + 1);
        } else {
            #[cfg(feature = "iter-profile")]
            self.spike_reuse_misses
                .set(self.spike_reuse_misses.get() + 1);
        }
        if !reused {
            // the recompute's `L` walk and eta pass write fill positions that are not
            // tracked, so the support is unknown afterwards — retire the arm.
            self.ft_spike_prev_valid.set(false);
            spike.clear();
            spike.resize(m, 0.0);
            #[cfg(feature = "ftran-profile")]
            self.ft_alloc_nanos
                .set(self.ft_alloc_nanos.get() + a_t0.elapsed().as_nanos() as u64);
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
            // the spike stays in the **base** frame (no base→U gather) — the FT row etas below are
            // base-indexed and `u_rows` entries are base column ids, so the whole update works in base.
            // --- spike = R⁻¹ spike₀: push through the existing FT row etas (forward),
            //     so the spike lives in U's frame (the replaced column is in `R·U`). ---
            for e in 0..self.ft_etas.len() {
                let target = self.ft_etas.target[e] as usize;
                let mut acc = spike[target];
                let (ix, vx) = self.ft_etas.mults.row(e);
                for (&src, &f) in ix.iter().zip(vx) {
                    acc -= f * spike[src as usize];
                }
                spike[target] = acc;
            }
        } // end `if !reused` — the stash already holds R^-1 L^-1 P a_q
        #[cfg(feature = "iter-profile")]
        let ftp_t = {
            self.ftp_spike_nanos
                .set(self.ftp_spike_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };

        // The leaving column is owned by base row `bump_base` (`col_step` is base-indexed),
        // sitting at U-position `s`; the spike replaces U's column at position `s`. The spike's entry
        // there may be (structurally) zero — that is exactly the bump the cyclic permutation +
        // elimination repair; the *real* pivot is the retriangularized diagonal at `t` checked below.
        // The bump window `[s, t]` is a range of **U-positions**; the spike is base-indexed, so
        // U-position `pos` reads `spike[u_perm[pos]]`. `bump_base` (the leaving column's base row,
        // π-invariant) becomes the bump pivot's base row after the update (`u_perm[t] = bump_base`).
        let bump_base = self.col_step[leaving];
        let s = self.u_perm_inv[bump_base];
        // Bump extent: the last U-position the spike reaches (`t ≥ s`).
        // probe: this is the FIRST of the two `O(m)` spike scans (the injection below is the
        // second). Timed separately from `elim`, which otherwise hides it.
        #[cfg(feature = "iter-profile")]
        let bx_t = std::time::Instant::now();
        let mut t = s;
        let mut any = false;
        // when the sparse stash armed the spike's support, walk it instead. Every position
        // outside the support holds a structural zero, whose `|0| > ZERO_PIVOT` test can only fail —
        // so the maximum and the emptiness flag are the same, exactly.
        let scan_sparse = self.ft_spike_scan_sparse && self.ft_spike_prev_valid.get();
        #[cfg(feature = "iter-profile")]
        if scan_sparse {
            self.ftp_scan_sparse_hits
                .set(self.ftp_scan_sparse_hits.get() + 1);
        }
        if scan_sparse {
            for &b in self.ft_spike_prev_support.borrow().iter() {
                let pos = self.u_perm_inv[b as usize];
                if pos >= s && spike[b as usize].abs() > ZERO_PIVOT {
                    t = t.max(pos);
                    any = true;
                }
            }
            // The whole claim is that the support covers every nonzero — a missed one would shrink
            // the bump window and silently drop a spike entry. Re-derive `(t, any)` the carry's way
            // where it costs nothing.
            #[cfg(debug_assertions)]
            {
                let (mut dt, mut da) = (s, false);
                for pos in s..m {
                    if spike[self.u_perm[pos]].abs() > ZERO_PIVOT {
                        dt = pos;
                        da = true;
                    }
                }
                debug_assert_eq!((t, any), (dt, da), ": the spike support missed a nonzero");
            }
        } else {
            for pos in s..m {
                if spike[self.u_perm[pos]].abs() > ZERO_PIVOT {
                    t = pos;
                    any = true;
                }
            }
        }
        #[cfg(feature = "iter-profile")]
        {
            self.ftp_bumpext_nanos
                .set(self.ftp_bumpext_nanos.get() + bx_t.elapsed().as_nanos() as u64);
            self.ftp_bumpext_len
                .set(self.ftp_bumpext_len.get() + (m - s) as u64);
            if self.ft_spike_prev_valid.get() {
                self.ftp_support_avail.set(self.ftp_support_avail.get() + 1);
            }
        }
        if !any {
            self.ft_spike = spike; // hand the pooled buffer back on the bail path
            return false; // spike empty over `[s, m)` → structurally singular column; refactorize
        }

        // The cyclic permutation π (`s → t`, `c → c-1` for `s < c ≤ t`) relabels every column-step in
        // `[s, t]`. Rows **above** the range (`k < s`) keep their position but (a) have their old
        // `(·, s)` entry replaced by the spike (which π carries to column `t`), and (b) have any
        // in-range column `(s, t]` shifted down by one. Rows in `[s, t]` go through the block below;
        // rows `> t` are upper with columns `> t`, untouched. Compute π once for reuse.
        let new_step = |old: usize| -> usize {
            if old == s {
                t
            } else if old > s && old <= t {
                old - 1
            } else {
                old
            }
        };
        // --- Sparse bump. The bump range `[s, t]` can span most of the factor (greenbea: ~810 of
        //     2392), so the bump must be processed **sparsely** — a dense `span × m` block would be
        //     quadratic. Only the single bump pivot row (old step `s`, moving to `t`) needs a dense
        //     accumulator for elimination; the other rows are a sparse relabel (ft-update-design). ---
        //
        // The elimination below **reads** the shifted rows (old steps `s+1..=t`, moving to
        // `s..t-1`) in place, π-relabeling each index on the fly — no row is copied and nothing is
        // mutated until the retriangularized-pivot check passes, so a `false` return leaves the
        // factorization untouched. Only the `(dest, diag)` metadata is collected, for the commit.
        //
        // Bump pivot row (old step `s` → position `t`): seed a dense accumulator with old row `s`'s
        // off-diagonals (π-relabeled) plus the spike's own entry `spike[s]` at column `t`. Track the
        // touched support so the accumulator is `O(nnz)` to read and clear, never `O(m)`.
        let mut acc = std::mem::take(&mut self.ft_acc);
        let mut acc_support = std::mem::take(&mut self.ft_acc_support);
        acc_support.clear();
        let seed = |acc: &mut [f64], support: &mut Vec<usize>, col: usize, v: f64| {
            if v != 0.0 {
                if acc[col] == 0.0 {
                    support.push(col);
                }
                acc[col] += v;
            }
        };
        {
            // `u_rows[s]` is off-diagonals only.: entries are base column ids and base is
            // π-invariant → seed the (base-indexed) accumulator directly, no `new_step` relabel.
            let (ix, vx) = self.u_rows.row(s);
            for (&cb, &val) in ix.iter().zip(vx) {
                seed(&mut acc, &mut acc_support, cb as usize, val);
            }
        }
        // The spike's own entry lands at the bump pivot's base column (`bump_base`).
        seed(&mut acc, &mut acc_support, bump_base, spike[bump_base]);

        // Forward-eliminate the bump row against the shifted rows (ascending U-position): each clears
        // the bump row's entry in the shifted row's base column `bk` using that row's diagonal as
        // pivot, recording one row-eta multiplier keyed by `bk` (base — π-invariant). Fill
        // lands in `acc` (base-indexed) and is tracked in `acc_support`.
        let mut shifted_meta = std::mem::take(&mut self.ft_shifted_meta);
        shifted_meta.clear();
        shifted_meta.reserve(t - s);
        let mut mults = std::mem::take(&mut self.ft_mults);
        mults.clear();
        // **— the shifted-row append can ride this walk**, so the window is gathered once
        // instead of twice. The selector is a **const generic**, not a runtime branch: with `RIDES`
        // false the recording folds out of the monomorphization entirely, so the default path
        // executes the carry's instructions and nothing else. A `bool` field tested per position
        // would have taxed the carry for a default-off lever — and, worse, taxed it *equally in both
        // arms* of a same-binary ABBA, where it cancels and cannot be seen.
        let rides_elim = self.ft_shift_rides_elim;
        if rides_elim {
            let mut shift_nz = std::mem::take(&mut self.ft_shift_nz);
            shift_nz.clear(); // pooled: capacity is retained across updates, never reallocated
            self.eliminate_bump_window::<true>(
                s,
                t,
                bump_base,
                &spike,
                &mut acc,
                &mut acc_support,
                &mut shifted_meta,
                &mut mults,
                &mut shift_nz,
            );
            self.ft_shift_nz = shift_nz; // hand the pooled buffer back before the bail below
        } else {
            // The sink is dead in this monomorphization — never pushed to, so it never allocates and
            // the optimizer drops it. It exists only to keep ONE copy of the elimination body.
            self.eliminate_bump_window::<false>(
                s,
                t,
                bump_base,
                &spike,
                &mut acc,
                &mut acc_support,
                &mut shifted_meta,
                &mut mults,
                &mut Vec::new(),
            );
        }
        if acc[bump_base].abs() <= ZERO_PIVOT {
            for &c in &acc_support {
                acc[c] = 0.0; // restore scratch to all-zero before bailing
            }
            self.ft_acc = acc;
            // Hand the pooled buffers back on the bail path.
            self.ft_spike = spike;
            self.ft_acc_support = acc_support;
            self.ft_shifted_meta = shifted_meta;
            self.ft_mults = mults;
            return false; // the retriangularized pivot collapsed — refactorize instead
        }

        #[cfg(feature = "iter-profile")]
        let ftp_t = {
            self.ftp_elim_nanos
                .set(self.ftp_elim_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        // --- Commit (all mutation of the factorization happens from here on — the bail above
        //     left it untouched). Rewrite the `U` rows in place, rotate the `[s, t]` descriptors,
        //     and compose π into `u_perm`. `piv_col` / `col_step` are **base-indexed and
        //     π-invariant**, so they are no longer relabeled; the prior FT etas are
        //     base-indexed too, so they are no longer relabeled either. ---
        //
        // incremental patch, base frame: maintain `u_col_adj` THROUGH the rewrite instead
        // of invalidating. Base columns are **π-invariant**, so the column-rotation half
        // (`clear_col(s)` + `rotate_cols(s, t)`) collapses to a single `clear_col(bump_base)` — the
        // leaving column is reused for the spike at the same base id — and the row-label operations
        // (class 4 remove, class 3 U-position decrement, class 5 insert) are the **same calls** (the
        // row view's entries are base columns but `adj` is base-column indexed either way). Classes 4
        // and 3 run here at OLD labels/rows, before any `u_rows` mutation; class 2 rides the spike
        // appends and class 5 the bump-row write. A debug differential check asserts the patched
        // structure equals a fresh rebuild.
        // Commit B (opt-in): drop the leaving column from the above-bump rows by enumerating
        // the maintained column store instead of scanning every above-window row — but only when the
        // store is VALID here (else its `bump_base` list is not trustworthy; fall back to the scan).
        // `u_col_adj[bump_base]` lists exactly the rows referencing the leaving column, all above the
        // bump (its diagonal is at U-position `s`). Capture that list NOW, before `clear_col` empties
        // it. The value lane is not needed for the drop (adjacency only); it rides the patch.
        // probe: a cold entry is one update paying the row-driven above-window scan because
        // the store is stale. Counting it beside the guard's declines separates "invalidated and
        // immediately used cold" (a forced rebuild is re-paid every decline) from "cold for a long
        // stretch" (one rebuild warms many updates) — the number that picks the policy.
        #[cfg(feature = "iter-profile")]
        if !self.u_col_adj_valid.get() {
            self.ftp_adj_cold_entry
                .set(self.ftp_adj_cold_entry.get() + 1);
        }
        // **— warm the store rather than scan around it.** The column-driven above-window path
        // is built and cheap; it is simply not TAKEN, because a declined wide bump invalidates the
        // store and nothing rebuilds it until some later sparse-routed solve happens to need it.
        // Measured on the ADR 0034 (the FT update's two remaining spike scans ride the support) carry, one decline leaves the store cold for **22-50 updates**
        // (degen3 41 declines -> 2038 cold updates), each of which then pays the full row-driven
        // rewrite of every above-window row to edit ~2% of them. Rebuilding here costs `O(nnz(U))`
        // once and buys the whole warm run: break-even is ~3 updates against a measured run of 8-20.
        //
        // The guard above still decides whether the *incremental patch* is worth it on a wide bump;
        // this only changes what "declined" costs — a rebuild next update instead of an unbounded
        // cold stretch. Byte-identical: the two above-window branches produce the same `u_rows`
        // (see the Commit B comment below), and a rebuilt store equals the patched one by the
        // `debug_assertions` differential check.
        //
        // **The anchored store warms unconditionally.** Its whole chain runs off a valid store, and
        // under the anchored discipline nothing ever declines a patch — so this fires only on the
        // first update after a refactorize invalidation and then never again for that chain. (The
        // measurement that refused warming was taken under the carry's patch cost, where
        // warming shifted work into a class-3 sweep 5-12x bigger; that sweep does not exist here.)
        if (self.adj_warm_on_cold || self.u_anchor)
            && self.ft_update_column_u
            && !self.u_col_adj_valid.get()
        {
            self.rebuild_u_col_adj();
        }
        if self.u_anchor {
            // Non-vacuity, release-visible: zero cycles when the lever is off (a predictable branch
            // on a `bool` field), so the "instrumentation compiles out" bar is met by construction.
            self.anchor_updates.set(self.anchor_updates.get() + 1);
        }
        let col_driven = self.ft_update_column_u && self.u_col_adj_valid.get();
        if col_driven {
            let mut drop_rows = std::mem::take(&mut self.ft_col_drop);
            drop_rows.clear();
            drop_rows.extend_from_slice(self.u_col_adj.borrow().row(bump_base));
            self.ft_col_drop = drop_rows;
            self.col_u_updates.set(self.col_u_updates.get() + 1);
        }
        // The column-driven delete is itself a **consumer** of the maintained store — every update
        // reads `u_col_adj[bump_base]` — so under the lever the store is hot every update. Arm the hot
        // signal so the patch keeps it valid across the chain (the delete needs it valid next
        // update); without this the store lapses cold on dense-dominated instances (the sparse path
        // rarely consumes it there) and the lever falls back to the row-driven scan. Byte-identical
        // either way — the patch keeps `u_col_adj` equal to a rebuild.
        if self.ft_update_column_u {
            self.u_col_adj_hot.set(true);
        }
        // wide-bump-probe: capture the width factors before the guard consumes them — the
        // window edge count (also the class-3 sweep length), the nnz(U) arena length (the guard's
        // denominator), the row width `t − s`, and whether the store was already invalid at entry
        // (a staleness update whose Commit B delete falls back to the scan).
        #[cfg(feature = "wide-bump-probe")]
        let (wbp_window_nnz, wbp_nnz_u, wbp_live_nnz, wbp_cold_entry) = (
            ((s + 1)..=t)
                .map(|k| self.u_rows.row_idx(k).len())
                .sum::<usize>(),
            self.u_col_adj.borrow().idx.len(),
            self.u_rows.total_nnz(),
            !self.u_col_adj_valid.get(),
        );
        // band on the LIVE nnz (the rebuild's actual edge count) so bands are commensurable
        // across guard multiples — the arena `idx.len()` inflates with insert headroom under a
        // force-patch run, which would otherwise make the ratio bands incomparable between runs.
        #[cfg(feature = "wide-bump-probe")]
        let wbp_band_idx = wbp_band(wbp_window_nnz, wbp_live_nnz);
        // **The anchored patch has no width guard, because it has no width term.** Class 3 — the
        // relabel sweep over `window_nnz`, a binary search per entry — is what the `× 3` / `K = 1.4`
        // guards were trading against; without it the patch costs `O(nnz(u_rows[s]) + nnz(spike) +
        // nnz(bump row))`, which is bounded by the spike, not by the bump. Nothing to decline, so the
        // store never lapses cold and every update keeps the column-driven above-window path.
        let patch_adj = if self.u_anchor {
            self.u_col_adj_valid.get()
        } else {
            self.u_col_adj_valid.get() && self.u_col_adj_hot.get() && {
                // Patch only when clearly cheaper than the on-demand rebuild it replaces (a wide bump's
                // class-3 sweep approaches full-rebuild work with worse constants). `idx.len()`
                // over-approximates the live nnz, which only makes the guard more permissive.
                let window_nnz: usize = ((s + 1)..=t).map(|k| self.u_rows.row_idx(k).len()).sum();
                let adj = self.u_col_adj.borrow();
                if self.ft_update_column_u && self.adj_guard_consumption {
                    // consumption-aware guard: the column-driven delete consumes the store EVERY
                    // update, so a wide-bump decline forces Commit B's per-update fallback (not just an
                    // occasional rebuild) — patch far more aggressively. Trade on LIVE nnz (`adj.live`,
                    // exact here since the store is valid), NOT the arena `idx.len()`: the arena inflates
                    // ~10× with insert headroom under patching, so a multiple on it runs away (the
                    // degen3 force-patch blowup). Live nnz is self-capping — `window_nnz ≤ live` always,
                    // so `K = 1.4` declines exactly the top ~29% width (near-full bumps).
                    let relaxed = window_nnz * self.adj_guard_num <= adj.live * self.adj_guard_den;
                    // Non-vacuity canary: count only the bumps the relaxed guard *rescued* — patched here
                    // where the shipped `× 3`-on-arena guard would have declined and invalidated the store.
                    if relaxed && window_nnz * 3 > adj.idx.len() {
                        self.adj_guard_relaxed_patches
                            .set(self.adj_guard_relaxed_patches.get() + 1);
                    }
                    relaxed
                } else {
                    // Carry: the shipped width guard on the arena length (byte-for-byte unchanged).
                    let nnz_u = adj.idx.len();
                    // probe: the `× 3` multiple is env-tunable under `wide-bump-probe` so a run can
                    // force-patch (mult `0`) or force-decline (large) — byte-identical to a rebuild either way.
                    #[cfg(feature = "wide-bump-probe")]
                    {
                        window_nnz as f64 * self.probe_guard_mult <= nnz_u as f64
                    }
                    #[cfg(not(feature = "wide-bump-probe"))]
                    {
                        window_nnz * 3 <= nnz_u
                    }
                }
            }
        };
        // Consume the hot signal: one patch per consumption window.
        self.u_col_adj_hot.set(false);
        if !patch_adj {
            // probe: an invalidation that the store was VALID for — i.e. the guard declined a
            // wide bump. Every cold run starts here or at a refactorize, so this is the denominator
            // for "how many updates does one rebuild buy".
            #[cfg(feature = "iter-profile")]
            if self.u_col_adj_valid.get() {
                self.ftp_adj_declines.set(self.ftp_adj_declines.get() + 1);
            }
            self.u_col_adj_valid.set(false);
        }
        // wide-bump-probe: record this committed update in its width band (patched or declined).
        #[cfg(feature = "wide-bump-probe")]
        {
            let mut p = self.wbp.borrow_mut();
            p.updates_total += 1;
            if wbp_cold_entry {
                p.cold_updates += 1;
            }
            p.count[wbp_band_idx] += 1;
            p.win_nnz[wbp_band_idx] += wbp_window_nnz as u64;
            p.bump_width[wbp_band_idx] += (t - s) as u64;
            p.nnz_u[wbp_band_idx] += wbp_nnz_u as u64;
            p.live_nnz[wbp_band_idx] += wbp_live_nnz as u64;
            if patch_adj {
                p.patched[wbp_band_idx] += 1;
                p.patched_win_nnz[wbp_band_idx] += wbp_window_nnz as u64;
            }
        }
        #[cfg(feature = "iter-profile")]
        let ftc_t = std::time::Instant::now();
        // wide-bump-probe: time the width-dependent adjacency sweep (class-4 remove + class-3
        // decrement + class-1b clear) — the term that grows with `window_nnz` and races the rebuild.
        #[cfg(feature = "wide-bump-probe")]
        let wbp_sweep_t0 = std::time::Instant::now();
        if patch_adj {
            let mut adj = self.u_col_adj.borrow_mut();
            if self.u_anchor {
                // Class 4 (anchored) — the old bump-pivot row leaves every column it is in. Its
                // anchor is `bump_base` (`u_perm[s] == bump_base` by construction), and it keeps
                // that anchor through the bump, so the row is named the same way before and after.
                for &c in self.u_rows.row_idx(s) {
                    adj.remove_swap(c as usize, bump_base as u32);
                }
                // **Class 3 does not exist here.** Window rows change U-position (`k → k−1`) but not
                // their anchor, and the store names them by anchor — so the sweep that rewrote one
                // label per window nonzero, with a binary search each, has nothing to rewrite. This
                // is the whole mechanism; the counter below measures exactly what it skipped.
                #[cfg(feature = "iter-profile")]
                {
                    let skipped: u64 = ((s + 1)..=t)
                        .map(|k| self.u_rows.row_idx(k).len() as u64)
                        .sum();
                    self.ftp_class3_skipped
                        .set(self.ftp_class3_skipped.get() + skipped);
                }
            } else {
                // Class 4 — the old bump-pivot row (U-position `s`) leaves every column it is in
                // (`adj[c] ∋ s ⇔ base column c ∈ u_rows[s]`, still the pre-rewrite row here).
                for &c in self.u_rows.row_idx(s) {
                    adj.remove(c as usize, s as u32);
                }
                // Class 3 — window rows relabel their U-position `k → k−1`: every list naming an old
                // U-position in `[s+1, t]` rewrites it, found via each row's own (base) column list.
                // Sortedness holds: every label in `[s+1, t]` decrements together, and no label `s`
                // remains (class 4 removed them all).
                for k in (s + 1)..=t {
                    for &c in self.u_rows.row_idx(k) {
                        adj.decrement(c as usize, k as u32);
                    }
                }
            }
            // Class 1b — the leaving column (base `bump_base`) is reused for the spike: empty its
            // list (every above-window row drops its old entry there), then class 2 re-inserts the
            // spike entries below. **No column rotation** — base columns are π-invariant.
            adj.clear_col(bump_base);
        }
        #[cfg(feature = "wide-bump-probe")]
        if patch_adj {
            self.wbp.borrow_mut().patch_nanos[wbp_band_idx] +=
                wbp_sweep_t0.elapsed().as_nanos() as u64;
        }
        #[cfg(feature = "iter-profile")]
        let ftc_t = {
            self.ftp_adjpatch_nanos
                .set(self.ftp_adjpatch_nanos.get() + ftc_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        // Rows above the window (U-positions `k < s`) keep their position: drop their old entry for
        // the leaving column (base id `bump_base`, replaced by the spike) and inject the spike's
        // above-diagonal entry at `bump_base`.: `u_rows` entries are base column ids and base
        // is π-invariant, so there is **no column relabel** — only the leaving-column drop and the
        // spike append (entry order preserved). The spike value for row `k` reads at base `u_perm[k]`.
        if col_driven {
            // Commit B — column-driven: drop the leaving column only from the rows that
            // reference it (the list captured from `u_col_adj[bump_base]`), then inject the spike
            // into its above-window support. Byte-identical to the scan below — `remove_entry`
            // left-shifts (order preserved) and the spike is appended at the row tail either way —
            // but it skips the ~95% of above-window rows that neither drop nor inject.
            let drop_rows = std::mem::take(&mut self.ft_col_drop);
            // The captured labels are U-positions under the carry and base row ids (anchors) under
            // the anchored store; `u_rows` is descriptor-indexed by U-position either way, so the
            // anchored arm looks the row's position up. Branch outside the loop.
            if self.u_anchor {
                for &j in &drop_rows {
                    let ok = self
                        .u_rows
                        .remove_entry(self.u_perm_inv[j as usize], bump_base);
                    debug_assert!(
                        ok,
                        "u_col_adj[bump_base] named anchor {j} without the leaving-column entry"
                    );
                }
            } else {
                for &j in &drop_rows {
                    let ok = self.u_rows.remove_entry(j as usize, bump_base);
                    debug_assert!(
                        ok,
                        "u_col_adj[bump_base] named row {j} without the leaving-column entry"
                    );
                }
            }
            self.ft_col_drop = drop_rows;
            // probe: the second `O(m)` spike scan, timed apart from the drop above.
            #[cfg(feature = "iter-profile")]
            let inj_t = std::time::Instant::now();
            #[cfg(feature = "iter-profile")]
            {
                self.ftp_coldriven.set(self.ftp_coldriven.get() + 1);
                self.ftp_inject_len
                    .set(self.ftp_inject_len.get() + s as u64);
            }
            // gather the above-window injections from the spike's own support rather than
            // testing every U-position below `s`. `u_perm` is not rotated until after this block, so
            // `u_perm_inv` is still the pre-π map both scans read. Sorting the (tiny) filtered list
            // back into ascending `k` keeps the appends and the class-2 inserts in the carry's exact
            // order — the change is which positions are *visited*, never what is written.
            if scan_sparse {
                let mut inject = std::mem::take(&mut *self.ft_inject_buf.borrow_mut());
                inject.clear();
                for &b in self.ft_spike_prev_support.borrow().iter() {
                    let k = self.u_perm_inv[b as usize];
                    let v = spike[b as usize];
                    if k < s && v != 0.0 {
                        // Carry the row's anchor alongside its U-position: the store's label frame
                        // needs one or the other and the support already knows both.
                        inject.push((k as u32, b, v));
                    }
                }
                inject.sort_unstable_by_key(|&(k, _, _)| k);
                // The carry's `0..s` loop visits each U-position exactly once, so the appends and
                // the adjacency inserts are strictly ascending. A duplicate base id in the support
                // would break that and double-append — cheap to rule out where it costs nothing.
                #[cfg(debug_assertions)]
                debug_assert!(
                    inject.windows(2).all(|w| w[0].0 < w[1].0),
                    ": the spike support yielded a repeated U-position"
                );
                for &(k, b, v) in &inject {
                    #[cfg(feature = "iter-profile")]
                    self.ftp_inject_nz.set(self.ftp_inject_nz.get() + 1);
                    self.u_rows.append_entry(k as usize, bump_base, v);
                    if patch_adj {
                        self.adj_insert(bump_base, k, b, v);
                        #[cfg(feature = "wide-bump-probe")]
                        {
                            self.wbp.borrow_mut().inserts[wbp_band_idx] += 1;
                        }
                    }
                }
                *self.ft_inject_buf.borrow_mut() = inject;
            } else {
                for k in 0..s {
                    let bk = self.u_perm[k];
                    let v = spike[bk];
                    if v != 0.0 {
                        #[cfg(feature = "iter-profile")]
                        self.ftp_inject_nz.set(self.ftp_inject_nz.get() + 1);
                        self.u_rows.append_entry(k, bump_base, v);
                        // Class 2 — the injected spike entry (`k` ascending keeps the inserts
                        // ascending).
                        if patch_adj {
                            self.adj_insert(bump_base, k as u32, bk as u32, v);
                            #[cfg(feature = "wide-bump-probe")]
                            {
                                self.wbp.borrow_mut().inserts[wbp_band_idx] += 1;
                            }
                        }
                    }
                }
            }
            #[cfg(feature = "iter-profile")]
            self.ftp_inject_nanos
                .set(self.ftp_inject_nanos.get() + inj_t.elapsed().as_nanos() as u64);
        } else {
            for k in 0..s {
                let bk = self.u_perm[k];
                let v = spike[bk];
                // **— write only the rows that change.** The carry rebuilds every above-window
                // row element by element to edit **2.8%** of them (degen3: 49 785 of 1 764 551;
                // greenbea 1.2%): the other 97% are copied back onto themselves, dirtying every cache
                // line they touch. Locating the leaving column with a read-only scan and removing it
                // with one `copy_within` of the tail leaves the untouched rows read-only. Identical
                // by construction — removing one element while preserving order is exactly what the
                // compaction loop computes, and `truncate_row` to the unchanged length is a no-op.
                #[cfg(feature = "iter-profile")]
                let mut edited = v != 0.0;
                if self.abover_touched_only {
                    let shrunk = {
                        let (ix, vx) = self.u_rows.row_mut(k);
                        match ix.iter().position(|&c| c as usize == bump_base) {
                            Some(p) => {
                                let n = ix.len();
                                // U rows carry each column at most once, so one removal is the whole
                                // job — the carry's `continue`-on-every-hit form allowed for more.
                                debug_assert!(
                                    !ix[p + 1..].iter().any(|&c| c as usize == bump_base),
                                    ": u_rows[{k}] holds the leaving column twice"
                                );
                                ix.copy_within(p + 1..n, p);
                                vx.copy_within(p + 1..n, p);
                                Some(n - 1)
                            }
                            None => None,
                        }
                    };
                    if let Some(n) = shrunk {
                        #[cfg(feature = "iter-profile")]
                        {
                            edited = true;
                        }
                        self.u_rows.truncate_row(k, n);
                    } else {
                        // Read-only: no leaving-column entry to remove. The carry copied this row
                        // back onto itself here.
                        #[cfg(feature = "iter-profile")]
                        self.ftp_abover_skipped
                            .set(self.ftp_abover_skipped.get() + 1);
                    }
                    #[cfg(feature = "iter-profile")]
                    {
                        self.ftp_abover_rows.set(self.ftp_abover_rows.get() + 1);
                        if edited {
                            self.ftp_abover_edited.set(self.ftp_abover_edited.get() + 1);
                        }
                    }
                    if v != 0.0 {
                        self.u_rows.append_entry(k, bump_base, v);
                        if patch_adj {
                            self.adj_insert(bump_base, k as u32, bk as u32, v);
                            #[cfg(feature = "wide-bump-probe")]
                            {
                                self.wbp.borrow_mut().inserts[wbp_band_idx] += 1;
                            }
                        }
                    }
                    continue;
                }
                let (ix, vx) = self.u_rows.row_mut(k);
                let mut w = 0;
                for r in 0..ix.len() {
                    let col = ix[r] as usize;
                    if col == bump_base {
                        #[cfg(feature = "iter-profile")]
                        {
                            edited = true;
                        }
                        continue; // the old leaving-column entry is replaced by the spike
                    }
                    ix[w] = ix[r];
                    vx[w] = vx[r];
                    w += 1;
                }
                #[cfg(feature = "iter-profile")]
                {
                    self.ftp_abover_rows.set(self.ftp_abover_rows.get() + 1);
                    if edited {
                        self.ftp_abover_edited.set(self.ftp_abover_edited.get() + 1);
                    }
                }
                self.u_rows.truncate_row(k, w);
                if v != 0.0 {
                    self.u_rows.append_entry(k, bump_base, v);
                    // Class 2 — the above-window row `k` gains a spike entry at the (cleared) base
                    // column `bump_base`; `k` ascending across this loop keeps the inserts ascending.
                    if patch_adj {
                        self.adj_insert(bump_base, k as u32, bk as u32, v);
                        #[cfg(feature = "wide-bump-probe")]
                        {
                            self.wbp.borrow_mut().inserts[wbp_band_idx] += 1;
                        }
                    }
                }
            }
        }
        #[cfg(feature = "iter-profile")]
        {
            self.ftp_abover_nanos
                .set(self.ftp_abover_nanos.get() + ftc_t.elapsed().as_nanos() as u64);
        }
        #[cfg(feature = "iter-profile")]
        let fts_t = std::time::Instant::now();
        // Shifted rows (U-positions `s+1..=t` → positions `s..t-1`): — base entries need no
        // relabel; just append the spike sub-diagonal entry (at base column `bump_base`), then rotate
        // the descriptors below (payloads never move — the rotation is the whole point of the π).
        // the elimination above already walked `(s+1)..=t` and already loaded
        // `spike[u_perm[k]]` at every one of those positions — so it handed us the nonzeros and
        // this pass reads its list instead of gathering the window a second time. The list is in
        // ascending `k` because elim built it in ascending `k`, so the appends and the class-2
        // inserts land in the carry's exact sequence; what changes is which positions are *visited*,
        // never what is written. Falls back to the window gather when the lever is off.
        if rides_elim {
            let shift_nz = std::mem::take(&mut self.ft_shift_nz);
            // Non-vacuity, release-visible: zero cycles when the lever is off (a predictable branch
            // on a `bool` field), so the "instrumentation compiles out" bar is met by construction.
            self.shift_elim_updates
                .set(self.shift_elim_updates.get() + 1);
            self.shift_elim_entries
                .set(self.shift_elim_entries.get() + shift_nz.len() as u64);
            // A dropped spike sub-diagonal would corrupt `U` silently and only surface as a wrong
            // answer many pivots later — re-derive the carry's list where it costs nothing.
            #[cfg(debug_assertions)]
            {
                let derived: Vec<(u32, u32, f64)> = ((s + 1)..=t)
                    .filter_map(|k| {
                        let bk = self.u_perm[k];
                        (spike[bk] != 0.0).then_some((k as u32, bk as u32, spike[bk]))
                    })
                    .collect();
                debug_assert_eq!(
                    shift_nz, derived,
                    ": elim's shifted-row nonzeros do not match the window gather"
                );
            }
            for &(k, bk, sv) in &shift_nz {
                self.u_rows.append_entry(k as usize, bump_base, sv);
                // Class 2 (shifted half) — this row's new U-position is `k − 1` after the rotation
                // below; old `k` ascending keeps the inserts ascending, and every shifted label
                // `k − 1 ≥ s` exceeds every above-window label `< s` from the first loop. Its
                // **anchor** `bk` is unchanged by the rotation — that is the whole point.
                if patch_adj {
                    self.adj_insert(bump_base, k - 1, bk, sv);
                    #[cfg(feature = "wide-bump-probe")]
                    {
                        self.wbp.borrow_mut().inserts[wbp_band_idx] += 1;
                    }
                }
            }
            self.ft_shift_nz = shift_nz;
        } else {
            for k in (s + 1)..=t {
                let bk = self.u_perm[k];
                let sv = spike[bk];
                if sv != 0.0 {
                    self.u_rows.append_entry(k, bump_base, sv);
                    // Class 2 (shifted half) — see the lever branch above.
                    if patch_adj {
                        self.adj_insert(bump_base, (k - 1) as u32, bk as u32, sv);
                        #[cfg(feature = "wide-bump-probe")]
                        {
                            self.wbp.borrow_mut().inserts[wbp_band_idx] += 1;
                        }
                    }
                }
            }
        }
        #[cfg(feature = "iter-profile")]
        let fts_t = {
            self.ftp_shiftapp_nanos
                .set(self.ftp_shiftapp_nanos.get() + fts_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        for k in (s + 1)..=t {
            self.u_rows.move_descriptor(k - 1, k);
        }
        #[cfg(feature = "iter-profile")]
        self.ftp_rotate_nanos
            .set(self.ftp_rotate_nanos.get() + fts_t.elapsed().as_nanos() as u64);
        // Slot `t`'s stale descriptor now aliases slot `t-1`'s payload (the rotation moved it
        // there) — void it before the bump-row write so the slot-reuse path can't clobber `t-1`.
        self.u_rows.truncate_row(t, 0);
        self.u_rows.cap[t] = 0;
        // Shifted diagonals.
        for &(dest, diag_k) in &shifted_meta {
            self.diag[dest] = diag_k;
        }
        if self.recip_pivots.get() {
            let mut inv = self.inv_diag.borrow_mut();
            for &(dest, diag_k) in &shifted_meta {
                inv[dest] = 1.0 / diag_k;
            }
        }
        #[cfg(feature = "iter-profile")]
        let ftp_t = {
            self.ftp_commit_nanos
                .set(self.ftp_commit_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        // `piv_col` / `col_step` are base-indexed and π-invariant — the leaving column's base
        // row `bump_base` already owns column id `leaving` (`piv_col[bump_base] == leaving`,
        // `col_step[leaving] == bump_base`) and the entering variable reuses that slot, so nothing is
        // relabeled here. `piv_row` / `row_step` / `l_cols` are the base / L order and stay fixed
        // (permuting `L` would break its triangularity). The U-side permutation is reconciled at
        // solve time by `u_perm`, the U-position → base-row order array: compose π into it.
        let mut old_u_perm = std::mem::take(&mut self.ft_old_u_perm);
        old_u_perm.clear();
        old_u_perm.extend((s..=t).map(|k| self.u_perm[k]));
        for (a, &base) in old_u_perm.iter().enumerate() {
            self.u_perm[new_step(s + a)] = base;
        }
        // Keep the inverse in lockstep — only the `[s, t]` range moved.
        for k in s..=t {
            self.u_perm_inv[self.u_perm[k]] = k;
        }
        #[cfg(feature = "iter-profile")]
        let ftp_t = {
            self.ftp_perm_nanos
                .set(self.ftp_perm_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        // Write the new bump pivot row (position `t`) from `acc`, and clear the scratch back to
        // all-zero as we read it.: `acc` is base-indexed, so `bump_base` is the diagonal (goes
        // to `diag[t]` only, off-diagonals in `bump_row` per). The stored order must match the
        // carry byte-for-byte: the carry stored the off-diagonals in **U-position** order, so sort
        // the base column ids by `u_perm_inv` (their U-position — all `> t`, outside the window, so
        // their positions are final).
        self.diag[t] = acc[bump_base];
        if self.recip_pivots.get() {
            self.inv_diag.borrow_mut()[t] = 1.0 / acc[bump_base];
        }
        acc_support.sort_unstable_by_key(|&c| self.u_perm_inv[c]);
        let mut bump_row = std::mem::take(&mut self.ft_bump_row);
        bump_row.clear();
        bump_row.reserve(acc_support.len());
        for &c in &acc_support {
            let v = acc[c];
            acc[c] = 0.0;
            if c != bump_base && v != 0.0 {
                bump_row.push((c, v));
            }
        }
        self.u_rows.replace_row(t, &bump_row);
        // Class 5 — the new bump row (U-position `t`) enters each of its columns' lists. The columns
        // are base ids all `> t` (outside the rotated window, so their labels are final); the
        // retriangularized values land here (value lane).
        #[cfg(feature = "wide-bump-probe")]
        let wbp_c5_t0 = std::time::Instant::now();
        if patch_adj {
            // The new bump row sits at U-position `t`, and the rotation above already put its
            // anchor there (`u_perm[t] == bump_base`) — so under the anchored store it re-enters its
            // columns under the very label class 4 removed it by, one update earlier.
            for &(c, v) in &bump_row {
                self.adj_insert(c, t as u32, bump_base as u32, v);
            }
        }
        // wide-bump-probe: the class-5 bump-row inserts — width-INDEPENDENT (bounded by the
        // bump row's nnz), so this bounds the per-insert cost the class-2 `inserts` counts scale.
        #[cfg(feature = "wide-bump-probe")]
        if patch_adj {
            let n = bump_row.len() as u64;
            let mut p = self.wbp.borrow_mut();
            p.class5_nanos += wbp_c5_t0.elapsed().as_nanos() as u64;
            p.class5_inserts += n;
            p.inserts[wbp_band_idx] += n;
        }
        #[cfg(feature = "iter-profile")]
        let ftp_t = {
            self.ftp_bumprow_nanos
                .set(self.ftp_bumprow_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        self.ft_acc = acc; // return the (now all-zero) scratch
        // the prior FT etas are base-indexed and base is π-invariant → no relabel. Append the
        // new row eta (target = the bump pivot's base row `bump_base`; its multipliers are already
        // keyed by the shifted rows' base ids from the elimination above).
        #[cfg(feature = "iter-profile")]
        self.ftp_eta_idx.set(
            self.ftp_eta_idx.get()
                + self.ft_etas.target.len() as u64
                + self.ft_etas.mults.idx.len() as u64,
        );
        self.ft_etas.push(bump_base, &mults);
        #[cfg(feature = "iter-profile")]
        {
            self.ftp_eta_nanos
                .set(self.ftp_eta_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            self.ftp_updates.set(self.ftp_updates.get() + 1);
        }
        // Hand every pooled per-pivot buffer back — the hot cadence allocates nothing.
        self.ft_spike = spike;
        self.ft_acc_support = acc_support;
        self.ft_shifted_meta = shifted_meta;
        self.ft_mults = mults;
        self.ft_bump_row = bump_row;
        self.ft_old_u_perm = old_u_perm;

        // `u_col_adj` stayed valid through the commit via the base-frame patch (or stayed stale if it
        // already was); `l_col_adj` stays valid throughout (`L` is untouched by FT updates).
        #[cfg(debug_assertions)]
        self.debug_assert_u_offdiagonal();
        // /differential gate (debug builds): the patched adjacency must equal a fresh
        // rebuild, contents and order — every FT-exercising test in the suite checks it.
        #[cfg(debug_assertions)]
        if patch_adj {
            self.verify_u_col_adj_matches_rebuild();
        }
        #[cfg(feature = "ftran-profile")]
        self.st_u_fill_refresh();
        true
    }

    /// Insert one edge into the maintained column store in whichever label frame is live: the
    /// anchored discipline appends the row's **base id** (`base`, π-invariant, order irrelevant), the
    /// carry sorted-inserts its **U-position** (`u_pos`). Both callers already hold both, so the
    /// frame choice costs one predictable branch per inserted edge and nothing in the loop around it.
    #[inline]
    fn adj_insert(&self, col: usize, u_pos: u32, base: u32, v: f64) {
        let mut adj = self.u_col_adj.borrow_mut();
        if self.u_anchor {
            adj.push(col, base, v);
        } else {
            adj.insert_sorted(col, u_pos, v);
        }
    }

    /// **invariant** — U's diagonal lives only in `diag[]`, so every `u_rows[k]` must be
    /// strictly off-diagonal and `diag[k]` a usable pivot. Guards a future producer regression at
    /// the write site (refactorize's `push_row`, the FT bump's `replace_row`), independent of the
    /// `sparse_equivalence` DenseInverse oracle: the assert catches a *layout* slip at the source,
    /// the oracle catches *value* drift through the solve. Debug-only — zero release cost.
    #[cfg(debug_assertions)]
    pub(super) fn debug_assert_u_offdiagonal(&self) {
        if !self.factorized {
            return;
        }
        for k in 0..self.m {
            // `u_rows[k]` entries are base column ids; U-position `k`'s diagonal is base
            // `u_perm[k]`, so no off-diagonal entry may equal it.
            let diag_base = self.u_perm[k];
            for &cb in self.u_rows.row_idx(k) {
                debug_assert_ne!(
                    cb as usize, diag_base,
                    ": u_rows[{k}] still holds its diagonal (col==u_perm[{k}]) — must live only in diag[]"
                );
            }
            debug_assert!(
                self.diag[k] != 0.0 && self.diag[k].is_finite(),
                ": diag[{k}]={} not a usable pivot",
                self.diag[k]
            );
        }
    }
}
