//! **Forrest–Tomlin update + factor-structure rebuilds** carved out of `SparseLu` (issue #563):
//! the per-pivot FT row-eta `ft_update` (spike L-solve, cyclic bump permutation, single-row
//! elimination), the transpose/column adjacency builders the hyper-sparse solves traverse
//! (`build_transpose_adj`, `rebuild_u_col_adj`, `rebuild_u_cols`), and the #626 off-diagonal
//! debug invariant. Move-only; the `FtEtaFile` type itself stays in [`super`] (shared with the
//! solves, which read the eta chain). Methods are `pub(super)` where `factorize`, the solves, or
//! the `impl Basis` wrappers call them. See [[ft-update-design]], [[basis-factorization]].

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
        for k in 0..m {
            for &s in self.l_cols.row_idx(k) {
                self.l_col_adj[s as usize].push(k);
            }
        }
        self.rebuild_u_col_adj();
    }

    /// Rebuild `u_col_adj` from the current `u_rows` and mark it valid. `O(nnz(U))`. Runs at every
    /// refactorize, and on demand when a chained sparse FTRAN finds the adjacency stale (#164 —
    /// `&self` via the `RefCell`, since the solves are `&self`).
    ///
    /// **Flat two-pass rebuild (#1145)**: count per column-step → offsets → fill with `k`
    /// ascending (the per-column edge order is identical to the previous nested form's push
    /// order, so the reachability DFS — and the whole sparse solve — is byte-identical). All
    /// buffers (descriptors, arena, the cursor scratch) are retained across rebuilds: zero
    /// steady-state allocation. A fresh build has `cap == len`; the incremental commit patch's
    /// insertions grow slots by tail relocation as needed.
    pub(super) fn rebuild_u_col_adj(&self) {
        let m = self.m;
        let mut adj = self.u_col_adj.borrow_mut();
        // Pass 1 — count edges per column-step `s` into `len`.
        adj.len.clear();
        adj.len.resize(m, 0);
        for k in 0..m {
            // #626: `u_rows[k]` is off-diagonals only → every `s` is a genuine off-diagonal edge `s → k`.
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
        // Pass 2 — fill both lanes (#1154: the value lane rides the same cursors), `k` ascending,
        // via per-column cursors seeded from the slot offsets.
        adj.idx.clear();
        adj.idx.resize(acc as usize, 0);
        adj.val.clear();
        adj.val.resize(acc as usize, 0.0);
        let mut cur = self.u_col_adj_cur.borrow_mut();
        cur.clear();
        cur.extend_from_slice(&adj.off);
        for k in 0..m {
            let (ix, vx) = self.u_rows.row(k);
            for (&s, &v) in ix.iter().zip(vx) {
                let c = &mut cur[s as usize];
                adj.idx[*c as usize] = k as u32;
                adj.val[*c as usize] = v;
                *c += 1;
            }
        }
        drop(cur);
        drop(adj);
        self.u_col_adj_valid.set(true);
    }

    /// **#1145 differential self-check (debug builds only)**: the incrementally-patched adjacency
    /// must equal a from-scratch rebuild — contents AND per-column order (the byte-identity
    /// invariant). Runs after every patched FT commit in debug builds, so the entire test suite
    /// doubles as the patch's correctness gate; release builds never execute it. Panics on
    /// divergence. The rebuild it compares against replaces the patched structure with identical
    /// contents, so passing leaves the state unchanged in meaning.
    #[cfg(debug_assertions)]
    pub(super) fn verify_u_col_adj_matches_rebuild(&self) {
        let patched: Vec<(Vec<u32>, Vec<u64>)> = {
            let adj = self.u_col_adj.borrow();
            (0..self.m)
                .map(|s| {
                    (
                        adj.row(s).to_vec(),
                        // #1154: the value lane must match to the BIT (compare the bit patterns
                        // so a signed-zero / NaN slip cannot hide behind float equality).
                        adj.row_vals(s).iter().map(|v| v.to_bits()).collect(),
                    )
                })
                .collect()
        };
        self.rebuild_u_col_adj();
        let adj = self.u_col_adj.borrow();
        for (s, (want_idx, want_val)) in patched.iter().enumerate() {
            assert_eq!(
                want_idx,
                adj.row(s),
                "u_col_adj commit patch diverged from the rebuild at column-step {s}"
            );
            let got_val: Vec<u64> = adj.row_vals(s).iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                want_val, &got_val,
                "u_col_adj VALUE lane diverged from the rebuild at column-step {s} (#1154)"
            );
        }
    }

    /// One **Forrest–Tomlin** basis update (issue #14), replacing the leaving basis column with the
    /// raw entering column `entering_col` (`a_q`, original row indices). The factorization is
    /// `B = Pᵀ L R U`; this leaves `L` untouched, rewrites `U` over the bump range `[s, t]`, appends
    /// one row eta to `R` ([`FtEtaFile`]), and patches the step↔original maps and the hyper-sparse transpose
    /// adjacency. Returns `false` (and leaves the factorization untouched) when the spike's pivot is
    /// numerically unsafe — the driver then refactorizes. See `ft-update-design.md`.
    ///
    /// Step space (`pos = 0..m`, the elimination order) is the working frame:
    /// `piv_col[pos]` / `piv_row[pos]` are the original column / row a step owns;
    /// `col_step` / `row_step` are their inverses.
    pub(super) fn ft_update(&mut self, leaving: usize, entering_col: &[(usize, f64)]) -> bool {
        let m = self.m;
        debug_assert!(self.factorized, "FT update against an unfactorized basis");
        // #1182 phase decomposition: one Instant per phase seam, accumulated into the ftp_*
        // cells and printed at drop. Compiles out of a default build with the feature.
        #[cfg(feature = "iter-profile")]
        let ftp_t = std::time::Instant::now();

        // --- spike₀ = L⁻¹ P a_q : forward-solve the base L against the raw entering column, in
        //     step space. (P maps original row → step via `row_step`.) ---
        // #575: time just the malloc of the per-pivot spike (the alloc a hoisted buffer would remove).
        #[cfg(feature = "ftran-profile")]
        let a_t0 = std::time::Instant::now();
        let mut spike = std::mem::take(&mut self.ft_spike);
        spike.clear();
        spike.resize(m, 0.0);
        #[cfg(feature = "ftran-profile")]
        self.ft_alloc_nanos
            .set(self.ft_alloc_nanos.get() + a_t0.elapsed().as_nanos() as u64);
        for &(row, v) in entering_col {
            spike[self.row_step[row]] = v;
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
        // Gather from base (L) step order into U step order (`u_perm`), the same reconciliation the
        // solves do between L and U. No-op when `u_perm` is identity (no prior FT update).
        if !self.ft_etas.is_empty() {
            // #575: the `gathered` Vec is the second per-pivot alloc (FT-active only). Time the alloc;
            // the `.map().collect()` also does the O(m) gather work, which a hoist would NOT remove, but
            // here we attribute the whole thing to alloc as an upper bound (it is tiny either way).
            #[cfg(feature = "ftran-profile")]
            let g_t0 = std::time::Instant::now();
            let mut gathered = std::mem::take(&mut self.ft_gather);
            gathered.clear();
            gathered.extend(self.u_perm.iter().map(|&p| spike[p]));
            #[cfg(feature = "ftran-profile")]
            self.ft_alloc_nanos
                .set(self.ft_alloc_nanos.get() + g_t0.elapsed().as_nanos() as u64);
            std::mem::swap(&mut spike, &mut gathered);
            self.ft_gather = gathered; // the swapped-out buffer, retained (no drop)
        }
        // --- spike = R⁻¹ spike₀ = ftranFT(spike₀): push through the existing FT row etas (forward),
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
        #[cfg(feature = "iter-profile")]
        let ftp_t = {
            self.ftp_spike_nanos
                .set(self.ftp_spike_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };

        // The leaving column is owned by elimination step `s`; the spike replaces U's column `s`.
        // The spike's entry at `s` may be (structurally) zero — that is exactly the bump the cyclic
        // permutation + elimination repair; the *real* pivot is the retriangularized diagonal at `t`
        // checked below. The spike must have *some* support at or beyond `s`, or the new column is
        // structurally singular.
        let s = self.col_step[leaving];
        // Bump extent: the last step the spike reaches (`t ≥ s`).
        let mut t = s;
        let mut any = false;
        for (pos, &v) in spike.iter().enumerate().skip(s) {
            if v.abs() > ZERO_PIVOT {
                t = pos;
                any = true;
            }
        }
        if !any {
            self.ft_spike = spike; // hand the pooled buffer back on the bail path (#1025)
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
            // #626: `u_rows[s]` is off-diagonals only → seed all of them (no `step != s` diagonal skip).
            let (ix, vx) = self.u_rows.row(s);
            for (&step, &val) in ix.iter().zip(vx) {
                seed(&mut acc, &mut acc_support, new_step(step as usize), val);
            }
        }
        seed(&mut acc, &mut acc_support, t, spike[s]);

        // Forward-eliminate the bump row against the shifted rows (ascending `dest`): each clears the
        // sub-diagonal entry `acc[dest]` using that row's diagonal as pivot, recording one row-eta
        // multiplier. Fill lands in `acc` and is tracked in `acc_support`. Each shifted row is its
        // π-relabeled stored entries followed by the spike's sub-diagonal entry (`spike[k]` at new
        // column `t`) — the same entry order the copying version materialized.
        let mut shifted_meta = std::mem::take(&mut self.ft_shifted_meta);
        shifted_meta.clear();
        shifted_meta.reserve(t - s);
        let mut mults = std::mem::take(&mut self.ft_mults);
        mults.clear();
        for (k, &sv) in spike.iter().enumerate().take(t + 1).skip(s + 1) {
            let dest = new_step(k); // = k - 1
            let (ix, vx) = self.u_rows.row(k);
            // #626: the diagonal lives in `diag[k]` (no longer scanned out of `u_rows[k]`).
            let diag_k = self.diag[k];
            shifted_meta.push((dest, diag_k));
            if acc[dest] != 0.0 && diag_k != 0.0 {
                let f = acc[dest] / diag_k;
                if f != 0.0 {
                    mults.push((dest, f));
                    // #626: `u_rows[k]` is off-diagonals only → no entry relabels to `dest` (the diagonal),
                    // so the old `c != dest` guard is always true; drop it.
                    for (&step, &val) in ix.iter().zip(vx) {
                        let c = new_step(step as usize);
                        if acc[c] == 0.0 {
                            acc_support.push(c);
                        }
                        acc[c] -= f * val;
                    }
                    // The spike sub-diagonal — the last entry of the shifted row.
                    if sv != 0.0 && t != dest {
                        if acc[t] == 0.0 {
                            acc_support.push(t);
                        }
                        acc[t] -= f * sv;
                    }
                    acc[dest] = 0.0; // eliminated
                }
            }
        }
        if acc[t].abs() <= ZERO_PIVOT {
            for &c in &acc_support {
                acc[c] = 0.0; // restore scratch to all-zero before bailing
            }
            self.ft_acc = acc;
            // Hand the pooled buffers back on the bail path (#1025).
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
        //     relabel `piv_col` / `u_perm`, refresh `col_step`, and π-relabel the prior FT etas. ---
        //
        // #1145 increment 2: patch `u_col_adj` THROUGH the rewrite instead of invalidating it —
        // five bounded edge classes, O(window + spike + bump-row nnz) per update. (The 2026-06
        // predecessor was removed as unconsumed dead weight; today the τ-FTRAN consumes the
        // structure ~1000×/solve on greenbea, and the on-demand rebuild it replaced measured
        // 79–95% of the whole sparse path's cost — the #1145 leg probe.) Classes 4 and 3 run
        // here at OLD labels/rows, before any `u_rows` mutation below; classes 2 and 5 ride the
        // rewrite loops at their append/replace sites. A stale structure stays stale (the
        // on-demand rebuild covers it); a debug-build differential check at the end of the
        // commit asserts the patched structure equals a fresh rebuild.
        let patch_adj = self.u_col_adj_valid.get() && self.u_col_adj_hot.get() && {
            // Patch only when clearly cheaper than the on-demand rebuild it replaces: a wide
            // bump's class-3 sweep approaches full-rebuild work with worse constants (binary
            // searches + slot memmoves vs two bulk passes). `idx.len()` over-approximates the
            // live nnz (relocated slots leave garbage until the next rebuild), which only makes
            // the guard more permissive — the hot gate carries the economics either way.
            let window_nnz: usize = ((s + 1)..=t).map(|k| self.u_rows.row_idx(k).len()).sum();
            window_nnz * 3 <= self.u_col_adj.borrow().idx.len()
        };
        // Consume the hot signal: one patch per consumption window — an update stream with no
        // sparse reads in between falls back to the lazy invalidate below.
        self.u_col_adj_hot.set(false);
        if !patch_adj {
            self.u_col_adj_valid.set(false);
        }
        #[cfg(feature = "iter-profile")]
        let ftc_t = std::time::Instant::now();
        if patch_adj {
            let mut adj = self.u_col_adj.borrow_mut();
            // Class 4 — the old pivot row `s` leaves every list it is in (`adj[c] ∋ s ⇔ c ∈
            // u_rows[s]`, still the pre-rewrite row here — a complete enumeration).
            for &c in self.u_rows.row_idx(s) {
                adj.remove(c as usize, s as u32);
            }
            // Class 3 — window rows relabel `k → k−1`: every list naming an old row in
            // `[s+1, t]` rewrites it, found via each row's own (still old-label) column list.
            // Sortedness holds: every value in `[s+1, t]` decrements together, and no value `s`
            // remains anywhere (class 4 removed them all).
            for k in (s + 1)..=t {
                for &c in self.u_rows.row_idx(k) {
                    adj.decrement(c as usize, k as u32);
                }
            }
            // Class 1b + 1 — the spike column empties (every row `k < s` drops its col-`s`
            // entry in the loop below), then the descriptor rotation applies the column-π to
            // every list at once (old `c` → `c−1`, the emptied `s` → `t`).
            adj.clear_col(s);
            adj.rotate_cols(s, t);
        }
        #[cfg(feature = "iter-profile")]
        let ftc_t = {
            self.ftp_adjpatch_nanos
                .set(self.ftp_adjpatch_nanos.get() + ftc_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        // #1155: the colscatter U back-solve now consumes the SAME maintained store (the value
        // lane rides the five classes above, #1154) — the retired lazy `u_cols` transpose paid an
        // O(nnz U) rebuild here on every (update, dense-solve) window.
        // Rows `k < s` keep their position: drop their old `(·, s)` entry (replaced by the spike),
        // π-shift their in-range columns, and inject the spike's above-diagonal entry (now at `t`).
        // In place on the flat slot: one compaction+relabel pass (entry order preserved — exactly
        // the old retain-then-relabel result), then the append, which only relocates the row to the
        // arena tail when its slot has no spare capacity.
        for (k, &v) in spike.iter().enumerate().take(s) {
            let (ix, vx) = self.u_rows.row_mut(k);
            let mut w = 0;
            // #1182 probe: does this row actually change? (an s-drop, an in-range relabel, or a
            // spike append) — sizes the skip-untouched-rows family. Measured 26–31% edited —
            // but a read-only guard pass LOST (+15% on this very timer): the rows are 1–4
            // entries, so a second per-row pass's fixed overhead swamps the saved self-copy
            // writes. Keep the single fused pass; the counters stay to document the bound.
            #[cfg(feature = "iter-profile")]
            let mut edited = v != 0.0;
            for r in 0..ix.len() {
                let col = ix[r] as usize;
                if col == s {
                    #[cfg(feature = "iter-profile")]
                    {
                        edited = true;
                    }
                    continue; // the old column-s entry is replaced by the spike
                }
                #[cfg(feature = "iter-profile")]
                if col > s && col <= t {
                    edited = true;
                }
                ix[w] = new_step(col) as u32;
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
                self.u_rows.append_entry(k, t, v);
                // Class 2 — spike appends: `k` ascending across this loop, into the emptied
                // (rotated) `adj[t]` — pure ascending appends (value in hand, #1154).
                if patch_adj {
                    self.u_col_adj.borrow_mut().insert_sorted(t, k as u32, v);
                }
            }
        }
        #[cfg(feature = "iter-profile")]
        {
            self.ftp_abover_nanos
                .set(self.ftp_abover_nanos.get() + ftc_t.elapsed().as_nanos() as u64);
        }
        // Shifted rows (old steps `s+1..=t` → positions `s..t-1`): π-relabel each in place and
        // append its spike sub-diagonal entry (→ above-diagonal at column `t`), then rotate the
        // descriptors — payloads never move (the rotation is the whole point of the cyclic π).
        for (k, &sv) in spike.iter().enumerate().take(t + 1).skip(s + 1) {
            let ix = self.u_rows.row_idx_mut(k);
            for step in ix.iter_mut() {
                *step = new_step(*step as usize) as u32;
            }
            if sv != 0.0 {
                self.u_rows.append_entry(k, t, sv);
                // Class 2 (shifted half): this row's new label is `k − 1` after the descriptor
                // rotation below; old `k` ascending keeps the appends ascending, and every
                // shifted label exceeds every `k < s` from the first loop (value in hand, #1154).
                if patch_adj {
                    self.u_col_adj
                        .borrow_mut()
                        .insert_sorted(t, (k - 1) as u32, sv);
                }
            }
        }
        for k in (s + 1)..=t {
            self.u_rows.move_descriptor(k - 1, k);
        }
        // Slot `t`'s stale descriptor now aliases slot `t-1`'s payload (the rotation moved it
        // there) — void it before the bump-row write so the slot-reuse path can't clobber `t-1`.
        self.u_rows.truncate_row(t, 0);
        self.u_rows.cap[t] = 0;
        // Shifted diagonals.
        for &(dest, diag_k) in &shifted_meta {
            self.diag[dest] = diag_k;
        }
        #[cfg(feature = "iter-profile")]
        let ftp_t = {
            self.ftp_commit_nanos
                .set(self.ftp_commit_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        // Relabel `piv_col` / `u_perm` over `[s, t]` by π and refresh `col_step`.
        let mut old_piv_col = std::mem::take(&mut self.ft_old_piv_col);
        old_piv_col.clear();
        old_piv_col.extend((s..=t).map(|k| self.piv_col[k]));
        for (a, &col) in old_piv_col.iter().enumerate() {
            self.piv_col[new_step(s + a)] = col;
        }
        // The bump pivot now sits at step `t` and owns the entering column `leaving`.
        self.piv_col[t] = leaving;
        for k in s..=t {
            self.col_step[self.piv_col[k]] = k;
        }
        // `piv_row` / `row_step` / `l_cols` are the **base / L order** and stay fixed (permuting `L`
        // would break its triangularity). The U-side permutation is reconciled at solve time by
        // `u_perm`, the U-position → L-step gather: compose π into it.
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
        // Write the new bump pivot row (position `t`) from `acc`, in ascending column order, and
        // clear the scratch back to all-zero as we read it.
        // **#626: the new diagonal `acc[t]` goes to `diag[t]` ONLY — it is EXCLUDED from the stored
        // `bump_row` (which holds off-diagonals only, the new invariant).** The old form stored it in
        // both `diag[t]` and `u_rows[t]`, where every consumer skipped the `step == t` entry; dropping it
        // here is bit-identical. (`acc[t]` is still cleared below so the scratch returns all-zero.)
        self.diag[t] = acc[t];
        acc_support.sort_unstable();
        let mut bump_row = std::mem::take(&mut self.ft_bump_row);
        bump_row.clear();
        bump_row.reserve(acc_support.len());
        for &c in &acc_support {
            let v = acc[c];
            acc[c] = 0.0;
            if c != t && v != 0.0 {
                bump_row.push((c, v));
            }
        }
        self.u_rows.replace_row(t, &bump_row);
        // Class 5 — the new bump row's edges: every column of row `t` gains `t` (all columns are
        // `> t`, i.e. outside the rotated window, so their labels are already final; the
        // retriangularized values land here, #1154).
        if patch_adj {
            let mut adj = self.u_col_adj.borrow_mut();
            for &(c, v) in &bump_row {
                adj.insert_sorted(c, t as u32, v);
            }
        }
        #[cfg(feature = "iter-profile")]
        let ftp_t = {
            self.ftp_bumprow_nanos
                .set(self.ftp_bumprow_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            std::time::Instant::now()
        };
        self.ft_acc = acc; // return the (now all-zero) scratch
        // Relabel the prior FT etas' step indices by π (only steps in `[s, t]` move; `new_step` is
        // the identity outside the range).
        for target in &mut self.ft_etas.target {
            *target = new_step(*target as usize) as u32;
        }
        for src in &mut self.ft_etas.mults.idx {
            *src = new_step(*src as usize) as u32;
        }
        // Append the new row eta (target = the bump pivot step `t`).
        #[cfg(feature = "iter-profile")]
        self.ftp_eta_idx.set(
            self.ftp_eta_idx.get()
                + self.ft_etas.target.len() as u64
                + self.ft_etas.mults.idx.len() as u64,
        );
        self.ft_etas.push(t, &mults);
        #[cfg(feature = "iter-profile")]
        {
            self.ftp_eta_nanos
                .set(self.ftp_eta_nanos.get() + ftp_t.elapsed().as_nanos() as u64);
            self.ftp_updates.set(self.ftp_updates.get() + 1);
        }
        // Hand every pooled per-pivot buffer back (#1025) — the hot cadence allocates nothing.
        self.ft_spike = spike;
        self.ft_acc_support = acc_support;
        self.ft_shifted_meta = shifted_meta;
        self.ft_mults = mults;
        self.ft_bump_row = bump_row;
        self.ft_old_piv_col = old_piv_col;
        self.ft_old_u_perm = old_u_perm;

        // `u_col_adj` stayed valid through the commit via the five-class patch (or stayed stale
        // if it already was); `l_col_adj` stays valid throughout (`L` is untouched by FT updates).
        #[cfg(debug_assertions)]
        self.debug_assert_u_offdiagonal();
        // #1145 differential gate (debug builds): the patched adjacency must equal a fresh
        // rebuild, contents and order — every FT-exercising test in the suite checks it.
        #[cfg(debug_assertions)]
        if patch_adj {
            self.verify_u_col_adj_matches_rebuild();
        }
        true
    }

    /// **#626 invariant** — U's diagonal lives only in `diag[]`, so every `u_rows[k]` must be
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
            for &step in self.u_rows.row_idx(k) {
                debug_assert_ne!(
                    step as usize, k,
                    "#626: u_rows[{k}] still holds its diagonal (step==k) — must live only in diag[]"
                );
            }
            debug_assert!(
                self.diag[k] != 0.0 && self.diag[k].is_finite(),
                "#626: diag[{k}]={} not a usable pivot",
                self.diag[k]
            );
        }
    }
}
