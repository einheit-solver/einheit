//! Sparse LU basis factorization — the milestone 3 replacement for the dense `B⁻¹`.
//!
//! Factors the `m×m` basis `B` as `P B Q = L U` (unit-lower `L`, upper `U`) by **right-looking
//! Gaussian elimination with Markowitz pivoting**: at each step pick the remaining nonzero that
//! minimizes the Markowitz fill estimate `(r−1)(c−1)` subject to a **threshold stability test**
//! (`|a| ≥ τ · max-in-column`) so the pivot is never tiny (lp-numerics, numerical-stability).
//!
//! The factors are stored in **elimination order** rather than as explicit permutation matrices —
//! step `k` records its pivot's original `(row, col)`, the L multipliers (sub-column), and the U
//! pivot row. Triangular solves walk that order, so no permutation bookkeeping leaks into the
//! solve loops.
//!
//! Per-pivot the simplex replaces one basis column; Phase 1 takes the *simplest correct* update —
//! a **product-form (eta) file** layered on the LU (`B_new⁻¹ = E⁻¹ B⁻¹`) — and **refactorizes**
//! periodically (eta budget) or on residual growth to reclaim sparsity and accuracy. Forrest–Tomlin
//! and hyper-sparsity are Phase 2 (basis-factorization).

use super::{Basis, BasisColumns};

/// Threshold-pivoting tolerance `τ`: a candidate pivot is rejected unless its magnitude is at least
/// `τ` times the largest magnitude in its column of the active submatrix. `0.1` is the classic
/// Suhl/Suhl–Suhl & most simplex-LU default — a sparsity/stability balance that keeps multipliers
/// `≤ 1/τ = 10` (numerical-stability, lp-numerics).
const PIVOT_THRESHOLD: f64 = 0.1;

/// A pivot smaller than this (after the threshold test, in absolute terms) is treated as a
/// structural zero — the basis is singular. Distinct from `τ`, which is *relative*.
const ZERO_PIVOT: f64 = 1e-12;

/// Default eta-budget **backstop**: the count at which the eta chain is force-rebuilt regardless of
/// the driver's residual trigger. With residual-triggered refactorize as the primary control
/// (lp-numerics), this can be generous — it bounds memory and worst-case chain length while
/// well-conditioned bases run a long, cheap chain. (A fixed *low* cap left speed on the table; the
/// residual trigger instead self-tunes per instance and avoids the ill-conditioned drift cliff.)
const DEFAULT_ETA_BUDGET: usize = 200;

/// Live column statistics for the Markowitz pivot search, maintained **incrementally** during
/// elimination instead of recomputed from all live rows at every step (the recompute profiled at
/// ~30% of `refactorize`). Exactness contract: `cnt[j]` is the live nonzero count of column `j`
/// and `max[j]` the largest live magnitude — bit-identical to a fresh recompute, so the pivot
/// sequence (and thus the factors) is unchanged (lp-numerics: same *what*, faster *how*).
///
/// The hard part of an incremental max is removal: when the last max-achieving entry leaves a
/// column the max must *drop*, which a running max can't express. `max_cnt[j]` counts the live
/// entries achieving `max[j]`; only when it reaches zero is the column marked dirty and lazily
/// recomputed in one pass over the live rows at the end of the step. LP bases are full of ±1
/// ties, so most steps repair nothing and the pass is skipped entirely.
struct ColStats {
    /// Live nonzero count per column (the `c` in the Markowitz score `(r−1)(c−1)`).
    cnt: Vec<usize>,
    /// Largest live magnitude per column (the threshold-pivoting reference).
    max: Vec<f64>,
    /// Number of live entries with `|v| == max[j]` — the max's reference count.
    max_cnt: Vec<usize>,
    /// `dirty[j]`: `max[j]` lost its last achiever and is stale until [`repair`](Self::repair).
    dirty: Vec<bool>,
    /// The dirty columns, as a worklist (deduped via `dirty`); drained every step.
    dirty_cols: Vec<usize>,
}

impl ColStats {
    fn new(m: usize) -> Self {
        Self {
            cnt: vec![0; m],
            max: vec![0.0; m],
            max_cnt: vec![0; m],
            dirty: vec![false; m],
            dirty_cols: Vec::new(),
        }
    }

    /// Account a live entry `(j, v)` appearing — initial build or elimination fill (`v != 0.0`).
    #[inline]
    fn insert(&mut self, j: usize, v: f64) {
        self.cnt[j] += 1;
        if !self.dirty[j] {
            let mag = v.abs();
            if mag > self.max[j] {
                self.max[j] = mag;
                self.max_cnt[j] = 1;
            } else if mag == self.max[j] {
                self.max_cnt[j] += 1;
            }
        }
    }

    /// Account a live entry `(j, v)` disappearing (cancellation, or its row pivoting out). A
    /// value *change* is `remove(old)` followed by `insert(new)`.
    #[inline]
    fn remove(&mut self, j: usize, v: f64) {
        self.cnt[j] -= 1;
        if !self.dirty[j] && v.abs() == self.max[j] {
            self.max_cnt[j] -= 1;
            if self.max_cnt[j] == 0 {
                self.dirty[j] = true;
                self.dirty_cols.push(j);
            }
        }
    }

    /// The column was pivoted out: zero its stats so they match what a fresh recompute would see
    /// (no live entries). It is never on the dirty worklist here — the worklist drains every
    /// step, and a dying column's entries bypass [`remove`](Self::remove).
    #[inline]
    fn kill_col(&mut self, j: usize) {
        debug_assert!(!self.dirty[j]);
        self.cnt[j] = 0;
        self.max[j] = 0.0;
        self.max_cnt[j] = 0;
    }

    /// Recompute `max`/`max_cnt` for the dirty columns in one pass over the live rows, then
    /// drain the worklist. Skipped outright (no pass at all) when nothing is dirty.
    fn repair(&mut self, rows: &[Vec<(usize, f64)>], row_live: &[bool]) {
        if self.dirty_cols.is_empty() {
            return;
        }
        for &j in &self.dirty_cols {
            self.max[j] = 0.0;
            self.max_cnt[j] = 0;
        }
        for (row, &live) in rows.iter().zip(row_live) {
            if !live {
                continue;
            }
            for &(j, v) in row {
                if self.dirty[j] {
                    let mag = v.abs();
                    if mag > self.max[j] {
                        self.max[j] = mag;
                        self.max_cnt[j] = 1;
                    } else if mag == self.max[j] {
                        self.max_cnt[j] += 1;
                    }
                }
            }
        }
        for &j in &self.dirty_cols {
            self.dirty[j] = false;
        }
        self.dirty_cols.clear();
    }

    /// Debug-only bit-stability gate: recompute every column's stats fresh from the live rows —
    /// exactly the per-step pass the incremental maintenance replaced — and assert equality, so
    /// the pivot search provably sees byte-identical inputs. Runs at the top of every elimination
    /// step in debug builds (the whole test suite certifies the contract); compiled out in release.
    #[cfg(debug_assertions)]
    fn assert_consistent(&self, rows: &[Vec<(usize, f64)>], row_live: &[bool]) {
        let mut fresh = Self::new(self.cnt.len());
        for (row, &live) in rows.iter().zip(row_live) {
            if !live {
                continue;
            }
            for &(j, v) in row {
                fresh.insert(j, v);
            }
        }
        assert_eq!(self.cnt, fresh.cnt, "incremental col cnt drifted");
        assert_eq!(self.max, fresh.max, "incremental col max drifted");
        assert_eq!(
            self.max_cnt, fresh.max_cnt,
            "incremental col max_cnt drifted"
        );
    }
}

/// One product-form eta of the update file: applying it left-multiplies a vector by `E⁻¹`, the
/// inverse of the elementary column matrix for a replaced basis column.
struct Eta {
    /// Basis position (row of `B`) that was replaced — the eta's special column `r`.
    row: usize,
    /// The transformed pivot column `d = B⁻¹ a_q` at update time. `d[row]` is the pivot.
    col: Vec<(usize, f64)>,
    /// `1 / d[row]`, precomputed.
    inv_pivot: f64,
}

/// One **Forrest–Tomlin row eta** — the "R matrix" entry of a single FT [`update`](Basis::update),
/// living in **elimination-step space**. The factorization is `B = Pᵀ L R U`: `L` is the base
/// factor (untouched by updates), `R` the product of these row etas, `U` the evolving upper factor.
///
/// Each FT update replaces `U`'s leaving column with the spike, cyclically permutes the bump range
/// `[s, t]`, and eliminates the single residual bump row at step `target` (`= t`); the forward
/// multipliers from that elimination are this eta.
///
/// Application (ordering is load-bearing — see `wiki/architecture/lp-einheit/ft-update-design.md`):
/// FTRAN runs the row etas **forward, before** the `U` back-solve — `y[target] -= Σ f·y[src]` over
/// `(src, f)` in `mults`. BTRAN runs them **reversed and transposed, after** the `Uᵀ` solve —
/// `y[src] -= f·y[target]`. Every `src` is an earlier elimination step (`src < target`).
struct FtRowEta {
    /// The bump row's elimination step (`= t`). FTRAN reads it; BTRAN writes it.
    target: usize,
    /// `(src, f)` forward-elimination multipliers (`src < target`) that cleared the bump row's
    /// sub-diagonal against the already-upper rows above it.
    mults: Vec<(usize, f64)>,
}

/// A Forrest–Tomlin update's shifted bump row: `(destination step, diagonal value, the π-relabeled
/// sparse `U` row)`. The bump pivot eliminates against these (see `SparseLu::ft_update`).
type ShiftedRow = (usize, f64, Vec<(usize, f64)>);

/// Sparse LU factorization of the basis with a product-form update file.
///
/// `B = Pᵀ L U Qᵀ`, captured by the elimination-order arrays below; the `Eta` file carries the
/// per-pivot updates since the last refactorize.
pub struct SparseLu {
    m: usize,

    // --- the LU, in elimination order (step k = 0..m) ---
    /// Original basis row chosen as pivot at step `k`.
    piv_row: Vec<usize>,
    /// Original basis column chosen as pivot at step `k`.
    piv_col: Vec<usize>,
    /// `row_step[orig_row] = k` — the elimination step at which `orig_row` was the pivot row.
    row_step: Vec<usize>,
    /// `col_step[orig_col] = k` — the elimination step at which `orig_col` was the pivot col.
    col_step: Vec<usize>,
    /// L multipliers below the pivot at step `k`: `(elimination step of the eliminated row,
    /// multiplier)`. Unit diagonal is implicit.
    l_cols: Vec<Vec<(usize, f64)>>,
    /// U pivot row at step `k`: `(elimination step of the column, value)`. Includes the diagonal
    /// pivot at its own step `k`.
    u_rows: Vec<Vec<(usize, f64)>>,
    /// Diagonal pivot value at step `k` (`u_rows[k]`'s entry at column-step `k`).
    diag: Vec<f64>,

    // --- transpose adjacency for the hyper-sparse back-solves (column views) ---
    // The forward solves walk the row views (`l_cols`/`u_rows`) directly: their fill propagates
    // along the stored edge `k → step`, so a reachability DFS over the row view is correct. The
    // **back** solves' fill propagates the other way (`step → k`), so they need the *transpose*
    // (column) view — "which steps reference column-step `s`". We build these once after each
    // refactorize (and never touch the Markowitz loop, which the perf pass owns). Only the structure
    // is stored; the numeric values stay in the row views.
    /// `u_col_adj[s]` = the steps `k` with `s ∈ u_rows[k]` (`s ≠ k`) — U's column view, the FTRAN
    /// U-back-solve reachability graph (`s → k`).
    u_col_adj: Vec<Vec<usize>>,
    /// `l_col_adj[s]` = the steps `k` with `s ∈ l_cols[k]` — L's column view (Lᵀ super-diagonal), the
    /// BTRAN Lᵀ-back-solve reachability graph (`s → k`).
    l_col_adj: Vec<Vec<usize>>,

    /// Whether the LU arrays hold a complete factorization. `false` before the first refactorize
    /// or after one failed (a singular basis), so the solves never index a partial factorization.
    factorized: bool,

    // --- product-form update file (since last refactorize) ---
    /// Product-form (PFI) etas. The milestone-3 fallback update; empty once Forrest–Tomlin updates
    /// are in use (the two never mix within one chain).
    etas: Vec<Eta>,
    /// Forrest–Tomlin row etas (the "R matrix"), in application order. `B = Pᵀ L R U` with `R` the
    /// product of these. Applied inside the step-space LU solves (FTRAN before `U`, BTRAN after `Uᵀ`).
    ft_etas: Vec<FtRowEta>,
    /// **U-position → L-step** gather, reconciling the FT column permutation with the fixed base `L`.
    /// An FT update permutes only the U/column side (`piv_col`, `u_rows`, `diag`); `L` (`l_cols`,
    /// `piv_row`) stays the base order so its triangularity is preserved. `u_perm[k]` is the base
    /// (L) step whose L-solve output seeds U-step `k`; the solves gather `out[u_perm[k]]` between the
    /// L and U passes. Identity after a refactorize (no FT updates yet); a no-op then.
    u_perm: Vec<usize>,
    /// Dense accumulator for the FT update's single bump pivot row, length `m`. Only the bump row is
    /// densified (the rest of the `[s, t]` range is a sparse relabel), so the update is `O(bump nnz)`
    /// not `O(span²)` — the difference between FT being a win or a regression on large-bump instances
    /// like greenbea (ft-update-design). Reused across updates; always returned to all-zero.
    ft_acc: Vec<f64>,
    /// Eta-file budget: refactorize once the file reaches this many updates. Bounding the eta chain
    /// keeps FTRAN/BTRAN accurate — drift in the chain misleads the ratio test and can drive the
    /// basis numerically singular (basis-factorization, lp-numerics).
    eta_budget: usize,

    // --- scratch buffers, reused across solves to avoid hot-path allocation ---
    /// Dense work vector for the triangular solves, length `m`.
    work: std::cell::RefCell<Vec<f64>>,
    /// Dense scratch for BTRAN's eta pre-pass, length `m`; reused so BTRAN never allocates.
    btran_tmp: std::cell::RefCell<Vec<f64>>,
    /// Dense scratch for the hyper-sparse solves' scatter step, length `m`. Separate from `work`
    /// (which the inner `lu_ftran`/`lu_btran` own) so the sparse entry can scatter without colliding
    /// with the dense solve's own `RefCell` borrow.
    sparse_work: std::cell::RefCell<Vec<f64>>,
    /// Reusable dual-form scratch for the sparse BTRAN's eta pre-pass, sized `m` once. Reused (not
    /// reallocated per call) so the hyper-sparse BTRAN's only `O(m)` cost — the dense seed buffer —
    /// is paid once, not every solve.
    btran_sparse_tmp: std::cell::RefCell<super::SparseVec>,
    /// Per-position membership epoch for the sparse eta application, sized `m` once. Marks which
    /// positions are already in the working vector's support so eta fill is pushed exactly once (a
    /// position that cancels to zero then refills must not be double-listed). An epoch counter
    /// avoids an `O(m)` reset between solves.
    support_mark: std::cell::RefCell<SupportMark>,
    /// Reachability scratch for the hyper-sparse (Gilbert–Peierls) solves, sized `m` once. Holds the
    /// per-step marker, the DFS stack, and the topological-order output — see [`Reach`]. Behind a
    /// `RefCell` so the `&self` sparse solves can borrow it mutably without an allocation per call.
    reach: std::cell::RefCell<Reach>,
}

/// Workspace for the depth-first reachability used by the hyper-sparse triangular solves
/// (Gilbert–Peierls). All three buffers are sized `m` once at construction and reused every solve;
/// the marker is reset in `O(touched)` (only the steps a solve actually visits), never `O(m)`.
struct Reach {
    /// `marker[k] == epoch` iff step `k` has already been pushed in the current DFS. A monotone
    /// epoch counter avoids an `O(m)` clear between solves: bumping `epoch` invalidates every old
    /// mark at once.
    marker: Vec<u32>,
    /// Current DFS epoch. Bumped at the start of each reachability pass.
    epoch: u32,
    /// Explicit DFS stack of in-progress steps so the traversal is iterative (no recursion blowup on
    /// deep factors). A node stays on the stack until all its children are explored, then moves to
    /// `topo`.
    stack: Vec<usize>,
    /// Reachable steps the DFS found, in finish order. The numeric solve reorders them (ascending for
    /// a forward solve, descending for a back solve) — see [`SparseLu::lu_ftran_sparse`] /
    /// [`SparseLu::lu_btran_sparse`].
    topo: Vec<usize>,
}

/// An `O(1)`-membership set over `0..m` with epoch invalidation — used by the sparse eta application
/// to push each fill position into the support exactly once (no `O(m)` reset between solves).
struct SupportMark {
    mark: Vec<u32>,
    epoch: u32,
}

impl SupportMark {
    fn new(m: usize) -> Self {
        Self {
            mark: vec![0; m],
            epoch: 0,
        }
    }
    /// Start a fresh membership epoch (invalidates all prior marks; re-zeroes once on wraparound).
    fn begin(&mut self) {
        if self.epoch == u32::MAX {
            self.mark.iter_mut().for_each(|x| *x = 0);
            self.epoch = 0;
        }
        self.epoch += 1;
    }
    /// Insert `i`; returns `true` if it was newly inserted (not already present this epoch).
    #[inline]
    fn insert(&mut self, i: usize) -> bool {
        if self.mark[i] == self.epoch {
            false
        } else {
            self.mark[i] = self.epoch;
            true
        }
    }
}

impl Reach {
    fn new(m: usize) -> Self {
        Self {
            marker: vec![0; m],
            epoch: 0,
            stack: Vec::new(),
            topo: Vec::with_capacity(m),
        }
    }

    /// Begin a new reachability pass: bump the epoch (invalidating all old marks) and empty the
    /// output. Handles `epoch` wraparound by re-zeroing the markers the one time it laps `u32::MAX`.
    fn begin(&mut self) {
        self.topo.clear();
        self.stack.clear();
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
    #[must_use]
    pub fn new(m: usize) -> Self {
        Self::with_eta_budget(m, DEFAULT_ETA_BUDGET)
    }

    /// A factorization sized for `m` rows with an explicit eta-budget backstop `k` (the count cap
    /// at which [`needs_refactorize`](Basis::needs_refactorize) forces a rebuild regardless of the
    /// residual trigger). Primarily a testing seam: it lets a test vary the chain length and assert
    /// the optimum is unchanged across budgets (lp-numerics). `k` is clamped to at least 1.
    #[must_use]
    pub fn with_eta_budget(m: usize, k: usize) -> Self {
        Self {
            m,
            piv_row: Vec::new(),
            piv_col: Vec::new(),
            row_step: vec![0; m],
            col_step: vec![0; m],
            l_cols: Vec::new(),
            u_rows: Vec::new(),
            diag: Vec::new(),
            u_col_adj: Vec::new(),
            l_col_adj: Vec::new(),
            factorized: false,
            etas: Vec::new(),
            ft_etas: Vec::new(),
            u_perm: (0..m).collect(),
            ft_acc: vec![0.0; m],
            eta_budget: k.max(1),
            work: std::cell::RefCell::new(vec![0.0; m]),
            btran_tmp: std::cell::RefCell::new(vec![0.0; m]),
            sparse_work: std::cell::RefCell::new(vec![0.0; m]),
            btran_sparse_tmp: std::cell::RefCell::new(super::SparseVec::zeros(m)),
            support_mark: std::cell::RefCell::new(SupportMark::new(m)),
            reach: std::cell::RefCell::new(Reach::new(m)),
        }
    }

    /// Apply the LU part only: solve `(L U) z = rhs`, writing into `out`. (Used by FTRAN before the
    /// eta file is applied.)
    fn lu_ftran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        if !self.factorized {
            // No complete factorization (a singular basis the driver must recover from). Return a
            // zero solution rather than index a partial LU — never undefined behavior in release.
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        // Forward solve L y = P·rhs, in elimination order. y lives in `out` indexed by step.
        for k in 0..m {
            out[k] = rhs[self.piv_row[k]];
        }
        for k in 0..m {
            let yk = out[k];
            if yk != 0.0 {
                for &(step, mult) in &self.l_cols[k] {
                    out[step] -= mult * yk;
                }
            }
        }
        // Gather the L output from base (L) step order into U step order: U-step `k` reads the L
        // output of base step `u_perm[k]`. Identity (a no-op) until an FT update permutes the U side.
        if !self.ft_etas.is_empty() {
            let mut work = self.work.borrow_mut();
            for k in 0..m {
                work[k] = out[self.u_perm[k]];
            }
            out[..m].copy_from_slice(&work[..m]);
        }
        // Apply the Forrest–Tomlin row etas (R⁻¹) forward, between the L and U solves: each
        // `y[target] -= Σ f·y[src]`. `B⁻¹ = U⁻¹ R⁻¹ L⁻¹ P`, so this is the `R⁻¹` factor in step space
        // (ft-update-design). No-op when there are no FT updates.
        for eta in &self.ft_etas {
            let mut acc = out[eta.target];
            for &(src, f) in &eta.mults {
                acc -= f * out[src];
            }
            out[eta.target] = acc;
        }
        // Back solve U (Qᵀ x) = y, in elimination order; result still indexed by step in `out`.
        for k in (0..m).rev() {
            let mut acc = out[k];
            for &(step, val) in &self.u_rows[k] {
                if step != k {
                    acc -= val * out[step];
                }
            }
            out[k] = acc / self.diag[k];
        }
        // Scatter step-indexed solution back to original column indices. Reuse the work buffer.
        let mut work = self.work.borrow_mut();
        for k in 0..m {
            work[k] = out[k];
        }
        for k in 0..m {
            out[self.piv_col[k]] = work[k];
        }
    }

    /// Apply the LU part transposed: solve `(L U)ᵀ w = rhs`, writing into `out`. (Used by BTRAN
    /// after the eta file is applied in reverse.)
    fn lu_btran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        if !self.factorized {
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        // (L U)ᵀ = Uᵀ Lᵀ. Solve Uᵀ s = Qᵀ·rhs (forward), then Lᵀ w = s (back).
        // s lives in `out` indexed by step.
        for k in 0..m {
            out[k] = rhs[self.piv_col[k]];
        }
        // Forward Uᵀ s = d: Uᵀ is lower-triangular in step order. Process step k ascending; the
        // diagonal is diag[k], the off-diagonals u_rows[j][k] for j<k feed earlier-solved s[j].
        // We scatter each solved s[k] forward to the rows that reference column-step k.
        for k in 0..m {
            let sk = out[k] / self.diag[k];
            out[k] = sk;
            if sk != 0.0 {
                // u_rows[k] holds entries (step, val) in U's row k → in Uᵀ these are column k's
                // entries, contributing to s at later steps `step > k`.
                for &(step, val) in &self.u_rows[k] {
                    if step != k {
                        out[step] -= val * sk;
                    }
                }
            }
        }
        // Apply the Forrest–Tomlin row etas transposed (R⁻ᵀ), between the Uᵀ and Lᵀ solves, in
        // **reverse** order: `(B⁻¹)ᵀ = Pᵀ L⁻ᵀ R⁻ᵀ U⁻ᵀ`, and `R⁻ᵀ` of one row eta scatters its single
        // `target` row back over its `src` columns — `s[src] -= f·s[target]` (ft-update-design).
        for eta in self.ft_etas.iter().rev() {
            let yt = out[eta.target];
            if yt != 0.0 {
                for &(src, f) in &eta.mults {
                    out[src] -= f * yt;
                }
            }
        }
        // Scatter from U step order back to base (L) step order — the transpose of FTRAN's gather:
        // U-step `k`'s value belongs to base step `u_perm[k]` for the Lᵀ solve. No-op until FT.
        if !self.ft_etas.is_empty() {
            let mut work = self.work.borrow_mut();
            for k in 0..m {
                work[self.u_perm[k]] = out[k];
            }
            out[..m].copy_from_slice(&work[..m]);
        }
        // Back Lᵀ w = s: Lᵀ is upper-triangular in step order. l_cols[k] holds (step, mult) with
        // step > k (rows eliminated by pivot k) → in Lᵀ these are row k's super-diagonal entries.
        for k in (0..m).rev() {
            let mut acc = out[k];
            for &(step, mult) in &self.l_cols[k] {
                acc -= mult * out[step];
            }
            out[k] = acc;
        }
        // Scatter step-indexed solution back to original row indices (y = Pᵀ w).
        let mut work = self.work.borrow_mut();
        for k in 0..m {
            work[k] = out[k];
        }
        for k in 0..m {
            out[self.piv_row[k]] = work[k];
        }
    }

    /// Apply one eta forward (FTRAN direction): `x ← E⁻¹ x`. With `r = eta.row`, `d = eta.col`:
    /// `x[r] ← x[r] / d[r]`, then `x[i] ← x[i] − d[i]·x[r]` for `i ≠ r`.
    fn apply_eta_ftran(eta: &Eta, x: &mut [f64]) {
        let xr = x[eta.row] * eta.inv_pivot;
        x[eta.row] = xr;
        if xr != 0.0 {
            for &(i, di) in &eta.col {
                if i != eta.row {
                    x[i] -= di * xr;
                }
            }
        }
    }

    /// Apply one eta transposed (BTRAN direction): `y ← (E⁻¹)ᵀ y`. `(E⁻¹)ᵀ` acts on row `r`:
    /// `y[r] ← (y[r] − Σ_{i≠r} d[i]·y[i]) / d[r]`; other entries unchanged.
    fn apply_eta_btran(eta: &Eta, y: &mut [f64]) {
        let mut acc = y[eta.row];
        for &(i, di) in &eta.col {
            if i != eta.row {
                acc -= di * y[i];
            }
        }
        y[eta.row] = acc * eta.inv_pivot;
    }

    /// Apply the whole eta file forward to a dual-form `out` (FTRAN's post-LU pass), maintaining the
    /// support: every position an eta fills from zero is pushed into `out.index` exactly once (the
    /// `support_mark` set guards against double-listing a position that cancels to zero then refills).
    /// The numeric per-entry arithmetic is identical to [`apply_eta_ftran`](Self::apply_eta_ftran).
    fn apply_etas_ftran_sparse(&self, out: &mut super::SparseVec) {
        if self.etas.is_empty() {
            return;
        }
        let mut mark = self.support_mark.borrow_mut();
        mark.begin();
        for &i in &out.index {
            mark.insert(i as usize);
        }
        for eta in &self.etas {
            let r = eta.row;
            let xr = out.values[r] * eta.inv_pivot;
            out.values[r] = xr;
            // `x[r]` is now (re)written; if it became nonzero and wasn't tracked, list it.
            if xr != 0.0 && mark.insert(r) {
                out.index.push(r as u32);
            }
            if xr != 0.0 {
                for &(i, di) in &eta.col {
                    if i != r {
                        let was_zero = out.values[i] == 0.0;
                        out.values[i] -= di * xr;
                        // Push i only on a genuine zero→nonzero fill it isn't already tracking.
                        if was_zero && out.values[i] != 0.0 && mark.insert(i) {
                            out.index.push(i as u32);
                        }
                    }
                }
            }
        }
    }

    /// Apply one eta transposed to a dual-form `tmp` (BTRAN's pre-LU pass), maintaining the support.
    /// `(E⁻¹)ᵀ` reads `tmp` over `eta.col` and writes only `tmp[r]`; the single write is the only
    /// position whose support membership can change, so the bookkeeping is one `insert`. Mirrors
    /// [`apply_eta_btran`](Self::apply_eta_btran) numerically. `mark` must already track `tmp`'s
    /// current support (the caller seeds it once before the reversed eta loop).
    fn apply_eta_btran_sparse(eta: &Eta, tmp: &mut super::SparseVec, mark: &mut SupportMark) {
        let r = eta.row;
        let mut acc = tmp.values[r];
        for &(i, di) in &eta.col {
            if i != r {
                acc -= di * tmp.values[i];
            }
        }
        let yr = acc * eta.inv_pivot;
        tmp.values[r] = yr;
        if yr != 0.0 && mark.insert(r) {
            tmp.index.push(r as u32);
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

    /// Build the transpose (column) adjacency `u_col_adj` / `l_col_adj` from the step-indexed row
    /// views. For U, `u_col_adj[s]` lists the steps `k` whose row references column-step `s` (an
    /// off-diagonal `s ∈ u_rows[k]`); for L, `l_col_adj[s]` lists the steps `k` whose column lists
    /// `s` as an eliminated row (`s ∈ l_cols[k]`). These are exactly the back-solve fill graphs
    /// (`s → k`). Called once at the end of `refactorize`.
    fn build_transpose_adj(&mut self) {
        let m = self.m;
        self.u_col_adj = vec![Vec::new(); m];
        self.l_col_adj = vec![Vec::new(); m];
        for k in 0..m {
            for &(s, _) in &self.u_rows[k] {
                if s != k {
                    self.u_col_adj[s].push(k);
                }
            }
            for &(s, _) in &self.l_cols[k] {
                self.l_col_adj[s].push(k);
            }
        }
    }

    /// One **Forrest–Tomlin** basis update (issue #14), replacing the leaving basis column with the
    /// raw entering column `entering_col` (`a_q`, original row indices). The factorization is
    /// `B = Pᵀ L R U`; this leaves `L` untouched, rewrites `U` over the bump range `[s, t]`, appends
    /// one [`FtRowEta`] to `R`, and patches the step↔original maps and the hyper-sparse transpose
    /// adjacency. Returns `false` (and leaves the factorization untouched) when the spike's pivot is
    /// numerically unsafe — the driver then refactorizes. See `ft-update-design.md`.
    ///
    /// Step space (`pos = 0..m`, the elimination order) is the working frame:
    /// `piv_col[pos]` / `piv_row[pos]` are the original column / row a step owns;
    /// `col_step` / `row_step` are their inverses.
    fn ft_update(&mut self, leaving: usize, entering_col: &[(usize, f64)]) -> bool {
        let m = self.m;
        debug_assert!(self.factorized, "FT update against an unfactorized basis");

        // --- spike₀ = L⁻¹ P a_q : forward-solve the base L against the raw entering column, in
        //     step space. (P maps original row → step via `row_step`.) ---
        let mut spike = vec![0.0; m];
        for &(row, v) in entering_col {
            spike[self.row_step[row]] = v;
        }
        for k in 0..m {
            let yk = spike[k];
            if yk != 0.0 {
                for &(step, mult) in &self.l_cols[k] {
                    spike[step] -= mult * yk;
                }
            }
        }
        // Gather from base (L) step order into U step order (`u_perm`), the same reconciliation the
        // solves do between L and U. No-op when `u_perm` is identity (no prior FT update).
        if !self.ft_etas.is_empty() {
            let gathered: Vec<f64> = self.u_perm.iter().map(|&p| spike[p]).collect();
            spike = gathered;
        }
        // --- spike = R⁻¹ spike₀ = ftranFT(spike₀): push through the existing FT row etas (forward),
        //     so the spike lives in U's frame (the replaced column is in `R·U`). ---
        for eta in &self.ft_etas {
            let mut acc = spike[eta.target];
            for &(src, f) in &eta.mults {
                acc -= f * spike[src];
            }
            spike[eta.target] = acc;
        }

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
        // Rows `k < s` keep their position: drop their old `(·, s)` entry (replaced by the spike),
        // π-shift their in-range columns, and inject the spike's above-diagonal entry (now at `t`).
        for (k, row) in self.u_rows[..s].iter_mut().enumerate() {
            row.retain(|&(col, _)| col != s);
            for (col, _) in row.iter_mut() {
                *col = new_step(*col);
            }
            let v = spike[k];
            if v != 0.0 {
                row.push((t, v));
            }
        }

        // --- Sparse bump. The bump range `[s, t]` can span most of the factor (greenbea: ~810 of
        //     2392), so the bump must be processed **sparsely** — a dense `span × m` block would be
        //     quadratic. Only the single bump pivot row (old step `s`, moving to `t`) needs a dense
        //     accumulator for elimination; the other rows are a sparse relabel (ft-update-design). ---
        //
        // Shifted rows: old steps `s+1..=t` (already upper) move to positions `s..t-1`. Each gets its
        // columns π-relabeled and the spike's sub-diagonal entry (`spike[k]` at new column `t`). They
        // are the pivot rows the bump row eliminates against. Each is `(dest, diag, π-relabeled row)`.
        let mut shifted: Vec<ShiftedRow> = Vec::with_capacity(t - s);
        for (off, src_row) in self.u_rows[(s + 1)..=t].iter().enumerate() {
            let k = s + 1 + off;
            let dest = new_step(k); // = k - 1
            let mut diag_k = 0.0;
            let mut row: Vec<(usize, f64)> = Vec::with_capacity(src_row.len() + 1);
            for &(step, val) in src_row {
                if step == k {
                    diag_k = val;
                }
                row.push((new_step(step), val));
            }
            let sv = spike[k];
            if sv != 0.0 {
                row.push((t, sv)); // spike sub-diagonal → above-diagonal at column `t`
            }
            shifted.push((dest, diag_k, row));
        }

        // Bump pivot row (old step `s` → position `t`): seed a dense accumulator with old row `s`'s
        // off-diagonals (π-relabeled) plus the spike's own entry `spike[s]` at column `t`. Track the
        // touched support so the accumulator is `O(nnz)` to read and clear, never `O(m)`.
        let mut acc = std::mem::take(&mut self.ft_acc);
        let mut acc_support: Vec<usize> = Vec::new();
        let seed = |acc: &mut [f64], support: &mut Vec<usize>, col: usize, v: f64| {
            if v != 0.0 {
                if acc[col] == 0.0 {
                    support.push(col);
                }
                acc[col] += v;
            }
        };
        for &(step, val) in &self.u_rows[s] {
            if step != s {
                seed(&mut acc, &mut acc_support, new_step(step), val);
            }
        }
        seed(&mut acc, &mut acc_support, t, spike[s]);

        // Forward-eliminate the bump row against the shifted rows (ascending `dest`): each clears the
        // sub-diagonal entry `acc[dest]` using that row's diagonal as pivot, recording one row-eta
        // multiplier. Fill lands in `acc` and is tracked in `acc_support`.
        let mut mults: Vec<(usize, f64)> = Vec::new();
        for (dest, diag_k, row) in &shifted {
            let dest = *dest;
            if acc[dest] != 0.0 && *diag_k != 0.0 {
                let f = acc[dest] / diag_k;
                if f != 0.0 {
                    mults.push((dest, f));
                    for &(c, v) in row {
                        if c != dest {
                            if acc[c] == 0.0 {
                                acc_support.push(c);
                            }
                            acc[c] -= f * v;
                        }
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
            return false; // the retriangularized pivot collapsed — refactorize instead
        }

        // --- Commit. Relabel `piv_col` / `u_perm` over `[s, t]` by π, refresh `col_step`, write the
        //     shifted rows + the new bump row, and relabel the prior FT etas' step indices by π. ---
        let old_piv_col: Vec<usize> = (s..=t).map(|k| self.piv_col[k]).collect();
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
        let old_u_perm: Vec<usize> = (s..=t).map(|k| self.u_perm[k]).collect();
        for (a, &base) in old_u_perm.iter().enumerate() {
            self.u_perm[new_step(s + a)] = base;
        }
        // Write the shifted rows (positions `s..t-1`) and their diagonals.
        for (dest, diag_k, row) in shifted {
            self.diag[dest] = diag_k;
            self.u_rows[dest] = row;
        }
        // Write the new bump pivot row (position `t`) from `acc`, in ascending column order, and
        // clear the scratch back to all-zero as we read it.
        self.diag[t] = acc[t];
        acc_support.sort_unstable();
        let mut bump_row: Vec<(usize, f64)> = Vec::with_capacity(acc_support.len());
        for &c in &acc_support {
            let v = acc[c];
            acc[c] = 0.0;
            if v != 0.0 {
                bump_row.push((c, v));
            }
        }
        self.u_rows[t] = bump_row;
        self.ft_acc = acc; // return the (now all-zero) scratch
        // Relabel the prior FT etas' step indices by π (only steps in `[s, t]` move; `new_step` is
        // the identity outside the range).
        for eta in &mut self.ft_etas {
            eta.target = new_step(eta.target);
            for (src, _) in &mut eta.mults {
                *src = new_step(*src);
            }
        }
        // Append the new row eta (target = the bump pivot step `t`).
        self.ft_etas.push(FtRowEta { target: t, mults });

        // `u_col_adj` (the hyper-sparse transpose adjacency) is intentionally **not** rebuilt here:
        // while an FT chain is active the sparse FTRAN/BTRAN take the dense path (which doesn't read
        // it), so a per-update O(nnz(U)) rebuild would be pure overhead. It is rebuilt fresh by the
        // next `refactorize` (which clears the chain). Making the hyper-sparse solves FT-aware — and
        // then patching `u_col_adj` incrementally over `[s, t]` — is the perf follow-up
        // (ft-update-design); `l_col_adj` stays valid throughout (`L` is untouched).
        true
    }

    /// Depth-first reachability over a step graph whose children of step `k` are given by
    /// `children(k)` (a callback yielding each successor step). Seeds the DFS from `seeds` and fills
    /// `reach.topo` with the set of reachable steps (order unspecified — the numeric caller sorts).
    fn reach_dfs(
        reach: &mut Reach,
        seeds: impl Iterator<Item = usize>,
        children: impl Fn(usize, &mut dyn FnMut(usize)),
    ) {
        reach.begin();
        for s in seeds {
            if reach.seen(s) {
                continue;
            }
            reach.mark(s);
            reach.stack.push(s);
            // Iterative DFS: collect children of the top frame, then descend the first unseen one.
            while let Some(&node) = reach.stack.last() {
                // Find the next unseen child of `node` not yet pushed.
                let mut next: Option<usize> = None;
                children(node, &mut |c| {
                    if next.is_none() && !reach.seen(c) {
                        next = Some(c);
                    }
                });
                match next {
                    Some(c) => {
                        reach.mark(c);
                        reach.stack.push(c);
                    }
                    None => {
                        // No more unseen children: this node is fully explored. `last()` matched
                        // above, so the stack is non-empty; pop is the same frame, `node`.
                        reach.stack.pop();
                        reach.topo.push(node);
                    }
                }
            }
        }
    }

    /// Sparse `(L U) z = rhs` (FTRAN's LU part), writing the step-indexed solution into `out` (length
    /// `m`) and returning the support (the reachable steps). `out` must be zero on entry at every
    /// position this returns; the caller zeroes only what it later reads. The seed support `rhs_steps`
    /// is the RHS in **step space** (already permuted by `row_step`), with the values pre-scattered
    /// into `out`.
    fn lu_ftran_sparse(&self, out: &mut [f64], rhs_steps: &[usize], support: &mut Vec<usize>) {
        let mut reach = self.reach.borrow_mut();

        // --- L forward solve: y[step] -= mult·y[k] for (step,mult) in l_cols[k]. Reachable set over
        // edges k→step. ---
        Self::reach_dfs(&mut reach, rhs_steps.iter().copied(), |k, push| {
            for &(step, _) in &self.l_cols[k] {
                push(step);
            }
        });
        // Process in ascending step order (a valid topological order for the forward solve — every
        // edge goes k→step with step>k). Sorting the *reachable* set keeps this O(nnz log nnz),
        // still far below the O(m) dense sweep on hyper-sparse instances.
        reach.topo.sort_unstable();
        for idx in 0..reach.topo.len() {
            let k = reach.topo[idx];
            let yk = out[k];
            if yk != 0.0 {
                for &(step, mult) in &self.l_cols[k] {
                    out[step] -= mult * yk;
                }
            }
        }
        // The L-solve support is everything reachable from the RHS — the seed for the U back-solve.
        let l_support: Vec<usize> = reach.topo.clone();

        // --- U back solve: out[k] = (out[k] - Σ_{step≠k} val·out[step]) / diag[k] for
        // (step,val) in u_rows[k]. In the back solve out[k] depends on out[step] (step>k), so fill
        // propagates step→k — the *transpose* of the row view. Reachability over u_col_adj (column
        // view: s → {k : s ∈ u_rows[k]}) from the L-support gives U's fill; process descending. ---
        Self::reach_dfs(&mut reach, l_support.iter().copied(), |s, push| {
            for &k in &self.u_col_adj[s] {
                push(k);
            }
        });
        reach.topo.sort_unstable();
        // Descending step order is the valid topological order for the back solve.
        for idx in (0..reach.topo.len()).rev() {
            let k = reach.topo[idx];
            let mut acc = out[k];
            for &(step, val) in &self.u_rows[k] {
                if step != k {
                    acc -= val * out[step];
                }
            }
            out[k] = acc / self.diag[k];
        }
        support.clear();
        support.extend_from_slice(&reach.topo);
    }

    /// Sparse `(L U)ᵀ w = rhs` (BTRAN's LU part), writing the step-indexed solution into `out` and
    /// returning its support. `(L U)ᵀ = Uᵀ Lᵀ`: forward solve `Uᵀ s = rhs` then back solve
    /// `Lᵀ w = s`, mirroring [`lu_btran`](Self::lu_btran). `rhs_steps` is the RHS in step space
    /// (permuted by `col_step`), values pre-scattered into `out`.
    fn lu_btran_sparse(&self, out: &mut [f64], rhs_steps: &[usize], support: &mut Vec<usize>) {
        let mut reach = self.reach.borrow_mut();

        // --- Forward Uᵀ s = d: s[k] = d[k]/diag[k], then scatter s[k] to steps>k that reference
        // column-step k (i.e. (step in rows whose u_rows contains k)). The dense loop is
        // out[step] -= val·sk for (step,val) in u_rows[k]; reachable set over edges k→step. ---
        Self::reach_dfs(&mut reach, rhs_steps.iter().copied(), |k, push| {
            for &(step, _) in &self.u_rows[k] {
                if step != k {
                    push(step);
                }
            }
        });
        reach.topo.sort_unstable();
        for idx in 0..reach.topo.len() {
            let k = reach.topo[idx];
            let sk = out[k] / self.diag[k];
            out[k] = sk;
            if sk != 0.0 {
                for &(step, val) in &self.u_rows[k] {
                    if step != k {
                        out[step] -= val * sk;
                    }
                }
            }
        }
        let u_support: Vec<usize> = reach.topo.clone();

        // --- Back Lᵀ w = s: w[k] = s[k] - Σ mult·w[step] for (step,mult) in l_cols[k] (step>k). Fill
        // propagates step→k — the transpose of the row view. Reachability over l_col_adj (column
        // view: s → {k : s ∈ l_cols[k]}) from the Uᵀ-support; process descending. ---
        Self::reach_dfs(&mut reach, u_support.iter().copied(), |s, push| {
            for &k in &self.l_col_adj[s] {
                push(k);
            }
        });
        reach.topo.sort_unstable();
        for idx in (0..reach.topo.len()).rev() {
            let k = reach.topo[idx];
            let mut acc = out[k];
            for &(step, mult) in &self.l_cols[k] {
                acc -= mult * out[step];
            }
            out[k] = acc;
        }
        support.clear();
        support.extend_from_slice(&reach.topo);
    }
}

impl Basis for SparseLu {
    fn refactorize(&mut self, cols: &dyn BasisColumns) -> bool {
        let m = self.m;
        debug_assert_eq!(cols.len(), m);
        self.factorized = false;
        self.etas.clear();
        self.ft_etas.clear();
        // Reset the U-position → L-step gather to identity: a fresh factor has U-step == L-step.
        for (k, p) in self.u_perm.iter_mut().enumerate() {
            *p = k;
        }
        self.piv_row.clear();
        self.piv_col.clear();
        self.l_cols.clear();
        self.u_rows.clear();
        self.diag.clear();
        self.u_col_adj.clear();
        self.l_col_adj.clear();
        if m == 0 {
            self.factorized = true;
            return true;
        }

        // The active submatrix, **authoritative**, as sparse rows: `rows[i]` holds the nonzeros
        // `(col, val)` of live row `i` in **live columns only**. As columns are pivoted out their
        // entries are dropped, so a row's length is exactly its live nonzero count and the live
        // column counts are derived from the rows — there is no separate structure to drift.
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        for j in 0..m {
            cols.column(j, &mut |i, v| {
                if v != 0.0 {
                    rows[i].push((j, v));
                }
            });
        }

        let mut row_live = vec![true; m];

        // Per-column live nonzero count and largest magnitude, maintained **incrementally** as
        // elimination mutates the rows (the from-scratch per-step recompute profiled at ~30% of
        // refactorize). Exactness is non-negotiable — a stale max could reject every entry of a
        // column and spuriously flag a nonsingular basis as singular — so `ColStats` keeps a
        // max-achiever refcount and lazily repairs only columns whose max actually dropped; a
        // debug-build assert checks it against the fresh recompute at every step.
        let mut stats = ColStats::new(m);
        // Column→rows adjacency over the active submatrix, **lazy**: `col_rows[j]` over-approximates
        // the rows holding a live entry of column `j`. Fill creation pushes; nothing is ever removed
        // (cancellation and a pivot row's departure leave stale ids, and a re-filled entry can
        // duplicate one), so a reader validates each id against the authoritative `rows`. Each
        // column's list is consumed exactly once — at the step where it pivots — so the garbage
        // costs amortized O(total fill) instead of the full live-row sweep the elimination loop
        // used to pay per step (profiled at ~27–34% of refactorize; engine-mindset).
        let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); m];
        for (i, row) in rows.iter().enumerate() {
            for &(j, v) in row {
                stats.insert(j, v);
                col_rows[j].push(i);
            }
        }

        // Dense scratch for spreading the pivot row during elimination.
        let mut dense = vec![0.0; m];
        // Per-column "is this column present in the row being eliminated" scratch, cleared each row.
        let mut in_row = vec![false; m];
        // Validated `(row, value-at-pivot-col)` pairs for the step's elimination, rebuilt from
        // `col_rows[pc]` each step; reused so the per-step collection never allocates at steady state.
        let mut elim: Vec<(usize, f64)> = Vec::new();

        for step in 0..m {
            #[cfg(debug_assertions)]
            stats.assert_consistent(&rows, &row_live);

            // --- choose a pivot by Markowitz score with threshold stability ---
            // Score (r−1)(c−1) estimates the fill; among entries that pass the relative threshold
            // |a| ≥ τ·col_max[j] (sparsity/stability dial) take the smallest score. If *no* entry
            // passes — a near-singular submatrix where the threshold is too strict — fall back to
            // the largest-magnitude live entry (pure partial pivoting) so a nonsingular basis always
            // factors; only a column with no live entry left is truly singular (numerical-stability).
            let mut best: Option<(usize, usize, f64)> = None; // threshold-passing (row, col, value)
            let mut best_score = usize::MAX;
            let mut fallback: Option<(usize, usize, f64)> = None; // largest |value| seen
            let mut fallback_mag = ZERO_PIVOT;
            for i in 0..m {
                if !row_live[i] {
                    continue;
                }
                let ri = rows[i].len();
                if ri == 0 {
                    return false; // empty live row → singular basis
                }
                for &(j, val) in &rows[i] {
                    // `rows` only holds live columns, so no `col_live` check is needed here.
                    let mag = val.abs();
                    if mag <= ZERO_PIVOT {
                        continue;
                    }
                    if mag > fallback_mag {
                        fallback_mag = mag;
                        fallback = Some((i, j, val));
                    }
                    if mag < PIVOT_THRESHOLD * stats.max[j] {
                        continue; // fails the relative stability threshold
                    }
                    // Markowitz fill estimate. `stats.cnt[j] ≥ 1` here (it counts this very
                    // entry, maintained exactly), but use saturating math so a future change can
                    // never silently wrap to a garbage score in release.
                    let score = ri.saturating_sub(1) * stats.cnt[j].saturating_sub(1);
                    if score < best_score {
                        best_score = score;
                        best = Some((i, j, val));
                    }
                }
            }
            let Some((pr, pc, pval)) = best.or(fallback) else {
                return false; // no nonzero pivot anywhere → singular
            };

            // --- the pivot row becomes a U row; spread it (minus the pivot col) into `dense` ---
            // U row = the live entries of the pivot row (pivot included). Off-pivot live columns
            // drive the elimination. Take, don't clone: row `pr` is dead after this step (excluded
            // by `row_live` everywhere, including the stale ids `col_rows` keeps pointing at it).
            let u_row: Vec<(usize, f64)> = std::mem::take(&mut rows[pr]);
            let mut touched: Vec<usize> = Vec::with_capacity(u_row.len());
            for &(j, v) in &u_row {
                if j != pc {
                    dense[j] = v;
                    touched.push(j);
                }
            }

            // --- eliminate column pc from every other live row that has it ---
            // Those rows come from `col_rows[pc]` instead of a full live-row sweep. The lazy list
            // over-approximates: validate each id (live, not the pivot row, row really still holds
            // `pc` — the probe also fetches the value, which the elimination needs anyway), then
            // sort ascending and drop duplicate ids (a cancelled-then-refilled entry lists its row
            // twice). Ascending row order is exactly the order the old `for i in 0..m` sweep
            // visited, so the `l_col` order, the stats insert/remove sequence, and every float op
            // are unchanged — the factors are bit-identical.
            elim.clear();
            for &i in &col_rows[pc] {
                if !row_live[i] || i == pr {
                    continue;
                }
                if let Some(&(_, v)) = rows[i].iter().find(|&&(c, _)| c == pc) {
                    elim.push((i, v));
                }
            }
            elim.sort_unstable_by_key(|&(i, _)| i);
            elim.dedup_by_key(|&mut (i, _)| i);
            let mut l_col: Vec<(usize, f64)> = Vec::new();
            for &(i, a_ipc) in &elim {
                let mult = a_ipc / pval;
                if mult == 0.0 {
                    // Degenerate underflow: the entry exists but the multiplier is zero — just
                    // drop the pivot column from this row, no elimination needed.
                    rows[i].retain(|&(c, _)| c != pc);
                    continue;
                }
                // The multiplier defines an L entry below the pivot (stored by eliminated row id,
                // remapped to its elimination step after the factorization completes).
                l_col.push((i, mult));

                // row_i ← row_i − mult·pivot_row, restricted to off-pivot live columns; then drop pc.
                // `in_row` marks which off-pivot columns the row already has so fill is detected.
                // Stat updates only fire where a value actually changes (`dense[j] != 0`, i.e. the
                // pivot row's pattern) — untouched entries cost nothing. The dropped `pc` entries
                // bypass `stats.remove`; the whole column dies via `kill_col` at the commit.
                let mut new_row: Vec<(usize, f64)> =
                    Vec::with_capacity(rows[i].len() + touched.len());
                for &(j, v) in &rows[i] {
                    if j == pc {
                        continue; // eliminated to zero
                    }
                    in_row[j] = true;
                    if dense[j] != 0.0 {
                        let nv = v - mult * dense[j];
                        stats.remove(j, v);
                        if nv != 0.0 {
                            new_row.push((j, nv));
                            stats.insert(j, nv);
                        }
                    } else {
                        new_row.push((j, v));
                    }
                }
                // Fill: pivot-row columns the row lacked. The new entry joins the column's lazy
                // adjacency too — the one place `col_rows` gains an id after the initial build.
                for &j in &touched {
                    if !in_row[j] {
                        let nv = -mult * dense[j];
                        if nv != 0.0 {
                            new_row.push((j, nv));
                            stats.insert(j, nv);
                            col_rows[j].push(i);
                        }
                    }
                }
                // Clear the per-row scratch.
                for &(j, _) in &rows[i] {
                    in_row[j] = false;
                }
                rows[i] = new_row;
            }

            // Clear the dense buffer.
            for &j in &touched {
                dense[j] = 0.0;
            }

            // --- commit the step ---
            row_live[pr] = false;
            // The pivot row's entries leave their columns with it; the pivot column dies whole.
            for &(j, v) in &u_row {
                if j != pc {
                    stats.remove(j, v);
                }
            }
            stats.kill_col(pc);
            // Lazily recompute the (rare) columns whose max lost its last achiever, now that the
            // step's mutations are complete and `row_live` excludes the pivot row.
            stats.repair(&rows, &row_live);
            self.piv_row.push(pr);
            self.piv_col.push(pc);
            self.row_step[pr] = step;
            self.col_step[pc] = step;
            self.diag.push(pval);
            // Stash the raw U row + L col; remap original indices to elimination steps afterward.
            self.u_rows.push(u_row);
            self.l_cols.push(l_col);
        }

        // Remap stored original row/col indices to elimination steps for the solve loops.
        for k in 0..m {
            for entry in &mut self.u_rows[k] {
                entry.0 = self.col_step[entry.0];
            }
            for entry in &mut self.l_cols[k] {
                entry.0 = self.row_step[entry.0];
            }
        }
        // Build the transpose (column) adjacency the hyper-sparse back-solves traverse. Pure
        // structure derived from the now-step-indexed row views; the numeric values stay in the row
        // views. O(nnz(L)+nnz(U)) once per refactorize, off the Markowitz hot loop.
        self.build_transpose_adj();
        self.factorized = true;
        true
    }

    fn ftran(&self, rhs: &[f64], out: &mut [f64]) {
        debug_assert!(self.factorized, "FTRAN against an unfactorized basis");
        self.lu_ftran(rhs, out);
        // Apply the eta file in order: B⁻¹ = E_k⁻¹ … E_1⁻¹ (LU)⁻¹.
        for eta in &self.etas {
            Self::apply_eta_ftran(eta, out);
        }
    }

    fn btran(&self, rhs: &[f64], out: &mut [f64]) {
        debug_assert!(self.factorized, "BTRAN against an unfactorized basis");
        // (B⁻¹)ᵀ = (LU)⁻ᵀ (E_1⁻¹)ᵀ … (E_k⁻¹)ᵀ. Apply etas in reverse, then LU-transpose solve.
        // We need a temporary because lu_btran reads a fresh rhs; apply etas into a reused scratch
        // first (no per-call allocation on the hot path — `btran_tmp` is sized `m` once).
        let mut tmp = self.btran_tmp.borrow_mut();
        tmp.copy_from_slice(rhs);
        for eta in self.etas.iter().rev() {
            Self::apply_eta_btran(eta, &mut tmp);
        }
        self.lu_btran(&tmp, out);
    }

    fn ftran_sparse(&self, rhs: &super::SparseVec, out: &mut super::SparseVec) {
        debug_assert!(self.factorized, "FTRAN against an unfactorized basis");
        out.clear();
        let m = self.m;
        if m == 0 {
            return;
        }
        // Adaptive switch (hyper-sparsity): a dense-ish RHS gives a dense-ish result, where the
        // `0..m` sweep beats the reachability bookkeeping — take the dense path and read the support
        // out. A sparse RHS (the Devex `e_row` case) takes the Gilbert–Peierls path. The threshold
        // lives here so the caller never has to choose. (Phase 1 keys the switch off the *input*
        // density; the Phase-2 refinement is HiGHS's running *result*-density estimate.)
        //
        // Forrest–Tomlin row etas are not yet wired into the reachability solve, so while a FT chain
        // is active we take the dense path unconditionally — correct (the dense `ftran` applies the
        // FT etas), just not hyper-sparse. FT-aware reachability is a perf follow-up (ft-update-design).
        if !self.ft_etas.is_empty() || !rhs.is_sparse(super::K_HYPER_FTRAN) {
            // Dense fallback. `self.ftran` borrows `self.work` internally, so the output goes to the
            // independent `sparse_work` scratch, then the support is read out.
            let mut dense_out = self.sparse_work.borrow_mut();
            self.ftran(&rhs.values, &mut dense_out);
            out.scatter_from_dense(&dense_out);
            return;
        }

        // --- sparse path: solve the LU part by reachability, then apply the eta file sparsely. ---
        // Use `out.values` as the step-indexed work buffer (empty/zero on entry after `clear`). Seed
        // it with the RHS in step space: y[row_step[r]] = rhs[r].
        let mut step_seeds: Vec<usize> = Vec::with_capacity(rhs.index.len());
        for &r in &rhs.index {
            let r = r as usize;
            let step = self.row_step[r];
            out.values[step] = rhs.values[r];
            step_seeds.push(step);
        }
        let mut step_support: Vec<usize> = Vec::new();
        self.lu_ftran_sparse(&mut out.values, &step_seeds, &mut step_support);

        // Scatter the step-indexed solution to original column indices via the `sparse_work` buffer,
        // then move it into the dual-form `out` (whose `values` we first zero over the step support).
        let mut work = self.sparse_work.borrow_mut();
        for &k in &step_support {
            work[self.piv_col[k]] = out.values[k];
            out.values[k] = 0.0;
        }
        debug_assert!(out.index.is_empty());
        for &k in &step_support {
            let col = self.piv_col[k];
            out.push(col, work[col]);
            work[col] = 0.0;
        }
        drop(work);

        // Apply the eta file in order, maintaining the support as new fill appears.
        self.apply_etas_ftran_sparse(out);
    }

    fn btran_sparse(&self, rhs: &super::SparseVec, out: &mut super::SparseVec) {
        debug_assert!(self.factorized, "BTRAN against an unfactorized basis");
        out.clear();
        let m = self.m;
        if m == 0 {
            return;
        }
        // While a Forrest–Tomlin chain is active the reachability solve doesn't yet apply the FT row
        // etas, so take the dense path (which does). See `ftran_sparse` and ft-update-design.
        if !self.ft_etas.is_empty() || !rhs.is_sparse(super::K_HYPER_BTRAN) {
            let mut dense_out = self.sparse_work.borrow_mut();
            self.btran(&rhs.values, &mut dense_out);
            out.scatter_from_dense(&dense_out);
            return;
        }

        // --- sparse path: apply the eta file (reversed, transposed) sparsely, then the LU-transpose
        // solve by reachability. (B⁻¹)ᵀ = (LU)⁻ᵀ (E_1⁻¹)ᵀ … (E_k⁻¹)ᵀ. ---
        // Apply the transposed etas in reverse onto the reusable dual-form `tmp`, seeded from rhs.
        let mut tmp = self.btran_sparse_tmp.borrow_mut();
        tmp.clear();
        for &r in &rhs.index {
            tmp.push(r as usize, rhs.values[r as usize]);
        }
        {
            let mut mark = self.support_mark.borrow_mut();
            mark.begin();
            for &i in &tmp.index {
                mark.insert(i as usize);
            }
            for eta in self.etas.iter().rev() {
                Self::apply_eta_btran_sparse(eta, &mut tmp, &mut mark);
            }
        }

        // Seed the LU-transpose solve in step space (using `out.values`): s[col_step[c]] = tmp[c].
        let mut step_seeds: Vec<usize> = Vec::with_capacity(tmp.index.len());
        for &c in &tmp.index {
            let c = c as usize;
            let step = self.col_step[c];
            out.values[step] = tmp.values[c];
            step_seeds.push(step);
        }
        // Done reading `tmp` — release the borrow before the LU solve (which borrows other scratch).
        drop(tmp);
        let mut step_support: Vec<usize> = Vec::new();
        self.lu_btran_sparse(&mut out.values, &step_seeds, &mut step_support);

        // Scatter step-indexed solution back to original row indices (y = Pᵀ w) via `sparse_work`.
        let mut work = self.sparse_work.borrow_mut();
        for &k in &step_support {
            work[self.piv_row[k]] = out.values[k];
            out.values[k] = 0.0;
        }
        debug_assert!(out.index.is_empty());
        for &k in &step_support {
            let row = self.piv_row[k];
            out.push(row, work[row]);
            work[row] = 0.0;
        }
    }

    fn update(&mut self, leaving: usize, ftran_col: &[f64], entering_col: &[(usize, f64)]) -> bool {
        if ftran_col[leaving].abs() <= ZERO_PIVOT {
            return false;
        }
        self.ft_update(leaving, entering_col)
    }

    fn needs_refactorize(&self) -> bool {
        // The chain length is the total of both update files; FT and PFI never mix, so exactly one
        // is non-empty at a time, but summing is correct either way.
        self.etas.len() + self.ft_etas.len() >= self.eta_budget
    }

    fn eta_count(&self) -> usize {
        self.etas.len() + self.ft_etas.len()
    }
}
