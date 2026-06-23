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

/// Default eta-budget cap: the count at which the eta chain is force-rebuilt regardless of the
/// driver's residual trigger. The residual-triggered refactorize is the primary *correctness*
/// control (lp-numerics), but the cap is **not** a free backstop — it is load-bearing for *speed* on
/// ill-conditioned bases. Measured (#512, [[2026-06-19-eta-budget-500-wall-abba-512]]): raising it
/// 200→500 is a 29.6% broad-9 wall LOSS. A longer chain drifts `B^-1` harder, so the dual ratio-test
/// takes worse pivots — greenbea +28% iters, 25fv47 +59% iters with its residual trigger thrashing on
/// the drifted dense LU (the residual check catches the drift only *after* the bad pivots are taken,
/// so the cap, not the residual trigger, is what bounds the drift early). Well-conditioned bases do
/// amortize the factorize bucket at a higher cap, but the ill-conditioned tier sinks the geomean.
/// Raising this is therefore a conditioning-aware / per-instance change, not a global bump.
const DEFAULT_ETA_BUDGET: usize = 200;

/// Default Markowitz candidate cap (HiGHS's `searchLimit = min(nwork, 8)`; the `min` is implicit —
/// fewer than 8 live candidates just exhausts the buckets). Math-signed as the #49 Part 2 default:
/// stability is byte-identical to the exact search (the τ-threshold predicate and the
/// largest-magnitude fallback are unchanged — the cap only stops the *fill-merit* search early
/// among already-threshold-passing pivots), it is HiGHS's shipped form, and the exact mode's
/// full-bucket level scans lose at large `m` (brazil3: ~2.22 ms/iter exact vs ~0.78 capped).
/// Measured: 3-Netlib SGM ×0.711 vs the pre-#49 sweep (exact mode: ×0.848).
// expect(dead_code): the shipped default is the exact bucketed search until the #241-class
// false-status lottery is fixed (#282); PR #183's one-line default flip re-uses this constant
// (and must then drop this attribute — the `expect` turns stale on purpose).
#[expect(dead_code)]
const DEFAULT_SEARCH_LIMIT: usize = 8;

/// "Not linked / list end" sentinel for [`CountLinks`].
const NO_LINK: usize = usize::MAX;

/// **#696 hot-path bounds-check elision (ADR 0004).** Read `solution[i]` with the bounds check
/// elided in a release build, kept in a debug build. The L/U triangular-solve inner loops
/// (`lu_ftran`/`lu_btran` and their sparse variants) index the working solution vector by a *factor
/// step* `i` read out of `l_cols`/`u_rows`/`diag` — a data-dependent index LLVM cannot prove
/// in-bounds, so the bounds check **survives** and runs **per FMA** in the solver's single hottest
/// loop (the [[`#620`]] dense back-solve, 43–57 % of dense-solve wall). This is the lever the #696
/// audit proved by disassembly. Profiled per [[lever-promotion-protocol]]; bit-identical (same value,
/// no reassociation), gated by the `DenseInverse` oracle + the solve-property tests.
///
/// # Safety
/// `i` MUST be `< solution.len()`. Every step index stored in the factor (`l_cols`/`u_rows` column
/// lists, `piv_row`/`piv_col`, the `ft_etas` `src`/`target`) is in `0..m` by factorization
/// construction — `refactorize`/`ft_update` only ever push step indices in `0..m`, and `solution` is
/// always the `m`-length working buffer. The debug build re-checks this on every access; the #626
/// `#[cfg(debug_assertions)]` structural invariant guards the factor itself. (math-engineer sign-off
/// on the writer-side invariant; ADR 0004 records the contract.)
#[inline(always)]
fn solve_get(solution: &[f64], i: usize) -> f64 {
    #[cfg(debug_assertions)]
    {
        solution[i]
    }
    #[cfg(not(debug_assertions))]
    {
        // SAFETY: `i` is a factor step in `0..m` by construction and `solution.len() == m`
        // (see the doc-comment invariant; re-checked in debug builds).
        unsafe { *solution.get_unchecked(i) }
    }
}

/// **#696** mutable sibling of [`solve_get`] for the read-modify-write solve sites
/// (`solution[i] -= …`). Same invariant and the same debug-checked / release-unchecked split.
///
/// # Safety
/// `i` MUST be `< solution.len()` — see [`solve_get`] for the factorization invariant.
#[inline(always)]
fn solve_get_mut(solution: &mut [f64], i: usize) -> &mut f64 {
    #[cfg(debug_assertions)]
    {
        &mut solution[i]
    }
    #[cfg(not(debug_assertions))]
    {
        // SAFETY: `i` is a factor step in `0..m` by construction and `solution.len() == m`.
        unsafe { solution.get_unchecked_mut(i) }
    }
}

/// Doubly-linked **count buckets** (Suhl–Suhl / MA48 / HiGHS lineage — markowitz-candidate-limit):
/// `head[k]` chains the live ids whose count is exactly `k`, so the pivot search visits candidates
/// in ascending-count order instead of sweeping the whole active submatrix (the sweep profiled at
/// ~94% of refactorize self-time, #49). Every count change is an O(1) relink, piggybacked on the
/// call sites that already maintain the counts; the lists are a pure function of the elimination
/// history, so the search stays deterministic.
struct CountLinks {
    /// `head[k]` = first id in bucket `k`, or [`NO_LINK`]. Sized `m + 1` (a count is at most `m`).
    head: Vec<usize>,
    /// `next[id]` within its bucket, or [`NO_LINK`] at the tail.
    next: Vec<usize>,
    /// `prev[id]` within its bucket, or [`NO_LINK`] when `id` is its bucket's head.
    prev: Vec<usize>,
    /// `key[id]` = the bucket currently holding `id`, or [`NO_LINK`] if unlinked.
    key: Vec<usize>,
}

impl CountLinks {
    fn new(m: usize) -> Self {
        Self {
            head: vec![NO_LINK; m + 1],
            next: vec![NO_LINK; m],
            prev: vec![NO_LINK; m],
            key: vec![NO_LINK; m],
        }
    }

    /// Push `id` onto the front of bucket `k`. `id` must be unlinked.
    #[inline]
    fn link(&mut self, id: usize, k: usize) {
        debug_assert_eq!(self.key[id], NO_LINK);
        let h = self.head[k];
        self.next[id] = h;
        self.prev[id] = NO_LINK;
        if h != NO_LINK {
            self.prev[h] = id;
        }
        self.head[k] = id;
        self.key[id] = k;
    }

    /// Remove `id` from its bucket. `id` must be linked.
    #[inline]
    fn unlink(&mut self, id: usize) {
        let k = self.key[id];
        debug_assert_ne!(k, NO_LINK);
        let (p, n) = (self.prev[id], self.next[id]);
        if p != NO_LINK {
            self.next[p] = n;
        } else {
            self.head[k] = n;
        }
        if n != NO_LINK {
            self.prev[n] = p;
        }
        self.key[id] = NO_LINK;
    }

    /// Move `id` to bucket `k` (no-op if already there; links if currently unlinked).
    #[inline]
    fn relink(&mut self, id: usize, k: usize) {
        if self.key[id] == k {
            return;
        }
        if self.key[id] != NO_LINK {
            self.unlink(id);
        }
        self.link(id, k);
    }
}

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
    /// Count buckets over the live columns, keyed by the exact `cnt[j]` — the column side of the
    /// bucketed pivot search (#49 Part 2). Relinked on every count change; a pivoted-out column is
    /// unlinked. Columns that never had a live entry are never linked.
    links: CountLinks,
}

impl ColStats {
    fn new(m: usize) -> Self {
        Self {
            cnt: vec![0; m],
            max: vec![0.0; m],
            max_cnt: vec![0; m],
            dirty: vec![false; m],
            dirty_cols: Vec::new(),
            links: CountLinks::new(m),
        }
    }

    /// Account a live entry `(j, v)` appearing — initial build or elimination fill (`v != 0.0`).
    #[inline]
    fn insert(&mut self, j: usize, v: f64) {
        self.cnt[j] += 1;
        self.links.relink(j, self.cnt[j]);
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
        self.links.relink(j, self.cnt[j]);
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
        self.links.unlink(j);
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
        // Bucket coherence: every linked column sits in the bucket of its exact live count, and
        // every column with a live entry is linked (so the bucketed search provably sees it).
        for j in 0..self.cnt.len() {
            let key = self.links.key[j];
            if key != NO_LINK {
                assert_eq!(key, fresh.cnt[j], "col {j} bucket key drifted");
            } else {
                assert_eq!(fresh.cnt[j], 0, "col {j} has live entries but is unlinked");
            }
        }
    }
}

/// Whether a live entry may be the pivot: a real value (not denormal junk) that passes the
/// relative stability threshold against its column's exact live max — byte-for-byte the same
/// predicate the full sweep applied (numerical-stability; the τ-guarantee is untouched by #49).
#[inline]
fn admissible(v: f64, col_max: f64) -> bool {
    let mag = v.abs();
    mag > ZERO_PIVOT && mag >= PIVOT_THRESHOLD * col_max
}

/// Scratch for [`choose_pivot`]'s in-place compaction of the lazy `col_rows` lists: an
/// epoch-stamped per-row marker dedups ids without an `O(m)` clear per scan.
struct ScanMarks {
    seen: Vec<u32>,
    epoch: u32,
}

impl ScanMarks {
    fn new(m: usize) -> Self {
        Self {
            seen: vec![0; m],
            epoch: 0,
        }
    }

    /// Start a new scan; returns the fresh epoch. Re-zeroes the marks the one time it laps.
    #[inline]
    fn begin(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen.iter_mut().for_each(|x| *x = 0);
            self.epoch = 1;
        }
        self.epoch
    }
}

/// Choose the elimination pivot by **bucketed Markowitz search** (Suhl–Suhl / MA48 / HiGHS
/// lineage — markowitz-candidate-limit, #49 Part 2). Walk the column and row count buckets in
/// ascending count order, score only the candidates reached, and stop once no unexamined entry
/// can win: after the count-`k` buckets are exhausted, every unexamined entry lies in a column
/// *and* a row of count `> k`, so its score is at least `k²` — the walk ends when
/// `best_score < k²` (strictly, so a tie at the bound is still found and the pinned tie-break
/// stays global). The bound is exact: the default search returns the same pivot an exhaustive
/// sweep would, in `O(|bucket| · count)` instead of `O(live nnz)` per step.
///
/// With `limit = Some(n)` the search additionally accepts the best-so-far once `n` candidate
/// columns/rows have been examined, or immediately on a zero-fill (singleton) pivot — the HiGHS
/// `searchLimit = min(nwork, 8)` cap — but only from count level 2 up: **level 1 is always
/// scanned in full**, so the zero-fill (singleton) pivots keep the pinned global tie-break in
/// every mode. (Measured: an instant first-singleton accept flipped the ill-conditioned drift
/// canary to a spurious singular — which zero-fill pivot goes first is numerically load-bearing
/// on knife-edge bases, while capping levels ≥ 2 only trades fill.) The cap still trades exact
/// score minimality for a hard bound on search cost; the chosen pivot is always threshold-stable,
/// but *which* minimal pivot is found then depends on bucket order, so the cap is a pivot-order
/// change gated separately (#49).
///
/// Ties on the score break to the lowest row index, then the lowest column index — the pinned
/// deterministic tie-break from the #49 sign-off. Returns `None` when no live entry passes the
/// stability threshold; the caller falls back to the full largest-magnitude sweep (rare, and
/// exactly the old in-sweep fallback choice).
fn choose_pivot(
    rows: &[Vec<(usize, f64)>],
    row_live: &[bool],
    stats: &ColStats,
    row_links: &CountLinks,
    col_rows: &mut [Vec<usize>],
    marks: &mut ScanMarks,
    limit: Option<usize>,
) -> Option<(usize, usize, f64)> {
    let m = rows.len();
    // (score, row, col, value); the tuple order is the pinned tie-break.
    let mut best: Option<(usize, usize, usize, f64)> = None;
    let mut examined = 0usize;

    'levels: for k in 1..=m {
        // Early exit: every unexamined entry has row and column count ≥ k, hence score ≥ (k−1)².
        if let Some((score, ..)) = best
            && score < (k - 1) * (k - 1)
        {
            break;
        }

        // --- columns of live count k ---
        let mut j = stats.links.head[k];
        while j != NO_LINK {
            // Compact-and-validate the lazy col→rows adjacency in place (Part 1 keeps it
            // over-approximate): keep the ids that are live, still hold column `j`, and aren't
            // duplicates — afterwards the list is exactly the column's live rows, so repeated
            // scans of a long-lived candidate column don't re-pay for dead garbage.
            let epoch = marks.begin();
            let list = &mut col_rows[j];
            let mut w = 0;
            let mut pruned_any = false;
            for r in 0..list.len() {
                let i = list[r];
                if !row_live[i] || marks.seen[i] == epoch {
                    continue;
                }
                // Score-prune before the probe: the candidate's score depends only on row/col
                // counts, so when `(score, i, j)` cannot beat `best` the O(row) holds-`j` probe
                // is pure waste — measured 65% of the 75.8M greenbea probes. The pruned id is
                // RETAINED un-validated (the list stays an over-approximation; the next un-pruned
                // scan re-compacts it) and NOT marked seen (`best` only tightens within a scan,
                // so a duplicate prunes identically). The pick is unchanged: pruned candidates
                // lose the `(score, row, col)` tie-break by construction, bit-identical factors
                // (the debug `assert_exact_pick` below certifies exactly this).
                if let Some((bs, bi, bj, _)) = best {
                    let score = rows[i].len().saturating_sub(1) * (k - 1);
                    if (score, i, j) >= (bs, bi, bj) {
                        list[w] = i;
                        w += 1;
                        pruned_any = true;
                        continue;
                    }
                }
                let Some(&(_, v)) = rows[i].iter().find(|&&(c, _)| c == j) else {
                    continue;
                };
                marks.seen[i] = epoch;
                list[w] = i;
                w += 1;
                if admissible(v, stats.max[j]) {
                    let score = rows[i].len().saturating_sub(1) * (k - 1);
                    if best.is_none_or(|(bs, bi, bj, _)| (score, i, j) < (bs, bi, bj)) {
                        best = Some((score, i, j, v));
                    }
                }
            }
            list.truncate(w);
            // Exact compaction only holds when nothing was pruned (a pruned id may be stale).
            debug_assert!(
                pruned_any || w == stats.cnt[j],
                "col_rows[{j}] disagrees with the live count"
            );
            examined += 1;
            if let (Some(lim), Some((score, ..))) = (limit, best)
                && k >= 2
                && (score == 0 || examined >= lim)
            {
                break 'levels;
            }
            j = stats.links.next[j];
        }

        // --- rows of live count k ---
        let mut i = row_links.head[k];
        while i != NO_LINK {
            for &(j2, v) in &rows[i] {
                // Score first, admissibility second (same `best` updates — the two predicates
                // commute): most entries cannot beat `best`, so checking the count-only score
                // first skips the `stats.max[j2]` load + magnitude test on every non-improver
                // (one random-access load per entry instead of two; 124M entries on greenbea).
                let score = (k - 1) * stats.cnt[j2].saturating_sub(1);
                if let Some((bs, bi, bj, _)) = best
                    && (score, i, j2) >= (bs, bi, bj)
                {
                    continue;
                }
                if admissible(v, stats.max[j2]) {
                    best = Some((score, i, j2, v));
                }
            }
            examined += 1;
            if let (Some(lim), Some((score, ..))) = (limit, best)
                && k >= 2
                && (score == 0 || examined >= lim)
            {
                break 'levels;
            }
            i = row_links.next[i];
        }
    }

    best.map(|(_, i, j, v)| (i, j, v))
}

/// Debug-only #49 validation bar: the exact-mode bucketed pick must be the global argmin of
/// `(score, row, col)` over the threshold-passing live entries — recomputed here by the very
/// exhaustive sweep the buckets replaced — proving the `k²` early-exit bound and the bucket
/// maintenance correct, not just fast (the search-cost twin of [`ColStats::assert_consistent`]).
#[cfg(debug_assertions)]
fn assert_exact_pick(
    picked: Option<(usize, usize, f64)>,
    rows: &[Vec<(usize, f64)>],
    row_live: &[bool],
    stats: &ColStats,
) {
    let mut want: Option<(usize, usize, usize, f64)> = None;
    for (i, row) in rows.iter().enumerate() {
        if !row_live[i] {
            continue;
        }
        for &(j, v) in row {
            if !admissible(v, stats.max[j]) {
                continue;
            }
            let score = row.len().saturating_sub(1) * stats.cnt[j].saturating_sub(1);
            if want.is_none_or(|(bs, bi, bj, _)| (score, i, j) < (bs, bi, bj)) {
                want = Some((score, i, j, v));
            }
        }
    }
    match (picked, want) {
        (None, None) => {}
        (Some((pi, pj, pv)), Some((_, wi, wj, wv))) => {
            assert_eq!(
                (pi, pj),
                (wi, wj),
                "bucketed pick is not the pinned min-Markowitz pivot"
            );
            assert_eq!(pv.to_bits(), wv.to_bits(), "pivot value mismatch");
        }
        (p, w) => panic!("bucketed search found {p:?}, exhaustive reference found {w:?}"),
    }
}

/// The **Forrest–Tomlin row-eta file** — the "R matrix" of the FT [`update`](Basis::update) chain,
/// living in **elimination-step space**. The factorization is `B = Pᵀ L R U`: `L` is the base
/// factor (untouched by updates), `R` the product of these row etas, `U` the evolving upper factor.
///
/// Each FT update replaces `U`'s leaving column with the spike, cyclically permutes the bump range
/// `[s, t]`, and eliminates the single residual bump row at step `target` (`= t`); the forward
/// multipliers from that elimination are one row eta.
///
/// Application (ordering is load-bearing — see `wiki/architecture/einheit-lp/ft-update-design.md`):
/// FTRAN runs the row etas **forward, before** the `U` back-solve — `y[target] -= Σ f·y[src]` over
/// the eta's `(src, f)` multipliers. BTRAN runs them **reversed and transposed, after** the `Uᵀ`
/// solve — `y[src] -= f·y[target]`. Every `src` is an earlier elimination step (`src < target`).
///
/// Stored flat (#83): `target[e]` is eta `e`'s bump-row step, and its `(src, f)` multipliers are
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
}

impl FtEtaFile {
    fn new() -> Self {
        Self {
            target: Vec::new(),
            mults: FlatRows::new(),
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
    }

    /// Append one row eta (its multipliers in stored order).
    fn push(&mut self, target: usize, mults: &[(usize, f64)]) {
        self.target.push(target as u32);
        self.mults.push_row(mults);
    }
}

/// CSR-style flat sparse-row storage: one contiguous `u32` index arena + one `f64` value arena,
/// rows addressed by per-row `(offset, len)` descriptors. Replaces `Vec<Vec<(usize, f64)>>` on the
/// solve hot paths (#83): half-width indices and no per-row heap allocation or pointer chase — the
/// four dense triangular solves and the Gilbert–Peierls walks stream the arenas sequentially.
///
/// Index and value entries of a row sit at `idx[off..off+len]` / `val[off..off+len]`, in the same
/// entry order the nested-`Vec` layout kept, so every float op runs in the same order on the same
/// values — bit-identical to the layout it replaces.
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
}

impl FlatRows {
    fn new() -> Self {
        Self {
            idx: Vec::new(),
            val: Vec::new(),
            off: Vec::new(),
            len: Vec::new(),
            cap: Vec::new(),
        }
    }

    /// Drop all rows and entries; arenas keep their capacity for the next build.
    fn clear(&mut self) {
        self.idx.clear();
        self.val.clear();
        self.off.clear();
        self.len.clear();
        self.cap.clear();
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
    /// tail (with one extra slot of headroom so a re-grown row doesn't relocate every time).
    fn append_entry(&mut self, k: usize, i: usize, v: f64) {
        let (off, len, cap) = (
            self.off[k] as usize,
            self.len[k] as usize,
            self.cap[k] as usize,
        );
        if len < cap {
            self.idx[off + len] = i as u32;
            self.val[off + len] = v;
        } else {
            // Relocate to the tail: copy the payload, then push the new entry.
            let new_off = self.idx.len();
            self.idx.extend_from_within(off..off + len);
            self.val.extend_from_within(off..off + len);
            self.idx.push(i as u32);
            self.val.push(v);
            self.off[k] = new_off as u32;
            self.cap[k] = (len + 1) as u32;
        }
        self.len[k] = (len + 1) as u32;
    }

    /// Replace row `k`'s contents from `(index, value)` pairs. Reuses the slot when the new row
    /// fits its capacity; otherwise the row moves to the arena tail.
    fn replace_row(&mut self, k: usize, entries: &[(usize, f64)]) {
        let n = entries.len();
        if n > self.cap[k] as usize {
            self.off[k] = self.idx.len() as u32;
            self.cap[k] = n as u32;
            self.idx.resize(self.idx.len() + n, 0);
            self.val.resize(self.val.len() + n, 0.0);
        }
        let off = self.off[k] as usize;
        for (e, &(i, v)) in entries.iter().enumerate() {
            self.idx[off + e] = i as u32;
            self.val[off + e] = v;
        }
        self.len[k] = n as u32;
    }

    /// The row's index and value slices, zipped by the caller.
    #[inline]
    fn row(&self, k: usize) -> (&[u32], &[f64]) {
        let off = self.off[k] as usize;
        let end = off + self.len[k] as usize;
        (&self.idx[off..end], &self.val[off..end])
    }

    /// Total live nonzero count over all rows: `Σ len[k]`. (`val.len()` over-counts — it includes
    /// relocation garbage from in-place grows; the `len` descriptors are authoritative.) Read-only,
    /// for the LU-fill characterization (#495); never on a solve hot path.
    fn total_nnz(&self) -> usize {
        self.len.iter().map(|&l| l as usize).sum()
    }

    /// The row's index slice only (structure walks: reachability, adjacency builds).
    #[inline]
    fn row_idx(&self, k: usize) -> &[u32] {
        let off = self.off[k] as usize;
        &self.idx[off..off + self.len[k] as usize]
    }

    /// Mutable index slice + shared value slice (the post-factorization step remap).
    #[inline]
    fn row_idx_mut(&mut self, k: usize) -> &mut [u32] {
        let off = self.off[k] as usize;
        let end = off + self.len[k] as usize;
        &mut self.idx[off..end]
    }

    /// Mutable index and value slices (in-place compaction / relabel of one row).
    #[inline]
    fn row_mut(&mut self, k: usize) -> (&mut [u32], &mut [f64]) {
        let off = self.off[k] as usize;
        let end = off + self.len[k] as usize;
        (&mut self.idx[off..end], &mut self.val[off..end])
    }

    /// Shrink row `k` to `new_len` entries (the prefix; capacity is retained).
    #[inline]
    fn truncate_row(&mut self, k: usize, new_len: usize) {
        debug_assert!(new_len <= self.len[k] as usize);
        self.len[k] = new_len as u32;
    }

    /// Point descriptor `dest` at row `src`'s payload (the FT cyclic rotation moves descriptors,
    /// never payloads). `src`'s descriptor is left as-is; the caller overwrites or abandons it.
    #[inline]
    fn move_descriptor(&mut self, dest: usize, src: usize) {
        self.off[dest] = self.off[src];
        self.len[dest] = self.len[src];
        self.cap[dest] = self.cap[src];
    }
}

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
    /// multiplier)`. Unit diagonal is implicit. Flat CSR (#83) — static between refactorizes
    /// (FT updates never touch `L`).
    l_cols: FlatRows,
    /// U pivot row at step `k`: `(elimination step of the column, value)`. Includes the diagonal
    /// pivot at its own step `k`. Flat CSR (#83); FT updates mutate rows in place over the bump
    /// range, rotate descriptors, and append relocated/bump rows at the arena tail.
    u_rows: FlatRows,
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
    /// U-back-solve reachability graph (`s → k`). **Only** the sparse FTRAN reads it (the sparse
    /// BTRAN's Uᵀ forward pass walks `u_rows` directly), so under an FT chain it is kept current
    /// **lazily** (#164): `u_col_adj_valid` tracks whether it matches the FT-rewritten `U`; an
    /// `ft_update` either patches it incrementally (while the sparse FTRAN is predicted profitable)
    /// or just flips the flag, and a chained sparse FTRAN rebuilds on demand — behind a `RefCell`
    /// so the `&self` solve can. The dense paths never read it.
    u_col_adj: std::cell::RefCell<Vec<Vec<usize>>>,
    /// Whether `u_col_adj` matches the current (possibly FT-rewritten) `U` (#164).
    u_col_adj_valid: std::cell::Cell<bool>,
    /// **#663 column-scatter U-back-solve.** The column-wise VALUE store of U's off-diagonals — the
    /// transpose of `u_rows`. `u_cols[k]` holds `(row, U[row, k])` for the rows `row < k` that
    /// reference column-step `k` (exactly the `u_col_adj[k]` set, but with values). The shipped FTRAN
    /// U-back-solve is a row dot-product over `u_rows`; the opt-in column-scatter form
    /// (`u_back_colscatter`) processes columns descending and scatters each solved `x_k` to the rows
    /// `row < k` via this store — HiGHS's `ftranU` shape, which pipelines (independent stores) instead
    /// of fighting the dot-product's serial reduction chain (#657 spike: 2.2–3.9× the dot-product).
    /// Kept current **lazily** like `u_col_adj` (transpose of the authoritative `u_rows`, so rebuilding
    /// is always correct): `u_cols_valid` tracks freshness; `ft_update` invalidates it, the dense
    /// FTRAN U-solve rebuilds on demand. Only built/read when the opt-in is on. Behind a `RefCell` so
    /// the `&self` solve can rebuild.
    u_cols: std::cell::RefCell<FlatRows>,
    /// Whether `u_cols` matches the current (possibly FT-rewritten) `U` (#663).
    u_cols_valid: std::cell::Cell<bool>,
    /// **#663** opt-in: run the dense FTRAN U-back-solve as a column-scatter over `u_cols` instead of
    /// the shipped row dot-product over `u_rows`. Default `false` (the shipped path is byte-for-byte
    /// unchanged). NOT bit-identical when on (the column-major accumulation reassociates the sum →
    /// ≤1ulp/step, can flip a ratio-test tie — math-gated, oracle-gated, broad-9 ABBA). Set from
    /// `Options::u_back_colscatter` at construction.
    u_back_colscatter: bool,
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
    /// **U-position → L-step** gather, reconciling the FT column permutation with the fixed base `L`.
    /// An FT update permutes only the U/column side (`piv_col`, `u_rows`, `diag`); `L` (`l_cols`,
    /// `piv_row`) stays the base order so its triangularity is preserved. `u_perm[k]` is the base
    /// (L) step whose L-solve output seeds U-step `k`; the solves gather `out[u_perm[k]]` between the
    /// L and U passes. Identity after a refactorize (no FT updates yet); a no-op then.
    u_perm: Vec<usize>,
    /// Inverse of [`u_perm`](Self::u_perm): `u_perm_inv[base] = k` with `u_perm[k] = base`. The
    /// FT-aware **sparse** FTRAN needs it to map the L-solve support into the U frame (the dense
    /// gather reads `out[u_perm[k]]` for all `k`; the sparse one writes only the support, which
    /// requires the inverse direction). Maintained alongside `u_perm` (#164).
    u_perm_inv: Vec<usize>,
    /// Dense accumulator for the FT update's single bump pivot row, length `m`. Only the bump row is
    /// densified (the rest of the `[s, t]` range is a sparse relabel), so the update is `O(bump nnz)`
    /// not `O(span²)` — the difference between FT being a win or a regression on large-bump instances
    /// like greenbea (ft-update-design). Reused across updates; always returned to all-zero.
    ft_acc: Vec<f64>,
    /// Eta-file budget: refactorize once the file reaches this many updates. Bounding the eta chain
    /// keeps FTRAN/BTRAN accurate — drift in the chain misleads the ratio test and can drive the
    /// basis numerically singular (basis-factorization, lp-numerics).
    eta_budget: usize,
    /// Markowitz candidate cap for the bucketed pivot search (markowitz-candidate-limit):
    /// `None` (the default) is the **exact** bucketed search — provably the same pivot an
    /// exhaustive sweep picks under the pinned tie-break, certified by the debug per-step argmin
    /// assert (exact-mode-only by design). `Some(n)` accepts the best threshold-stable pivot
    /// after `n` candidates from count level 2 up (`DEFAULT_SEARCH_LIMIT = 8` is the math-signed
    /// #49 cap, opt-in via [`with_search_limit`](Self::with_search_limit) until the #241-class
    /// fix lands).
    search_limit: Option<usize>,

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

    // --- path observability (#164) ---
    /// Number of `ftran_sparse` calls that took the **sparse reachability path** (not the dense
    /// fallback). The FT-chain activation gate asserts this advances under an active eta file —
    /// the property #164 delivers; also a cheap instrumentation hook for profiling runs.
    sparse_ftran_hits: std::cell::Cell<u64>,
    /// Same for `btran_sparse` (the Devex pivot-row BTRAN is the dominant consumer).
    sparse_btran_hits: std::cell::Cell<u64>,

    // --- result-density estimators (#164, the comment's "Phase-2 refinement") ---
    /// EWMA of the FTRAN **result** density (`support / m`), updated after every `ftran_sparse`
    /// regardless of path. A long FT chain inflates the result support toward dense even for a
    /// 1-nnz RHS — where the reachability bookkeeping costs more than the dense sweep it replaces
    /// (measured ×1.32 SGM without this guard) — and only the *result* sees that, not the input.
    /// Chained solves take the sparse path only while this predicts a sparse result; the no-chain
    /// path is ungated (its win is established, #31).
    ftran_density: std::cell::Cell<f64>,
    /// Same for the BTRAN result density.
    btran_density: std::cell::Cell<f64>,

    /// **#430 STEP-1 profiling (feature `btran-profile`).** Per-call BTRAN result-density histogram +
    /// the routing decision, to characterize the carry's BTRAN density distribution and how often the
    /// fixed `K_HYPER_BTRAN = 0.15` mis-routes (chose dense when the result was actually sparse).
    #[cfg(feature = "btran-profile")]
    btran_profile: std::cell::RefCell<BtranProfile>,

    /// **#581 τ-FTRAN profiling (feature `ftran-profile`).** Per-call τ=B⁻¹ρ result-density histogram +
    /// the routing decision — the symmetric sibling of [`btran_profile`](Self::btran_profile) for the
    /// DSE `dse_form_tau` → `ftran_sparse` leg. Sizes the per-pivot τ-tax: how dense τ actually is on the
    /// hard tier, and how often the `K_HYPER_FTRAN` FT-chain guard mis-routes a sparse τ dense.
    #[cfg(feature = "ftran-profile")]
    ftran_profile: std::cell::RefCell<BtranProfile>,

    /// **#19 dense-LU constant-factor profiling (feature `ftran-profile`).** Total nanoseconds spent in
    /// the dense `lu_ftran`/`lu_btran` triangular solves (the ~85% structural per-pivot bulk #581
    /// attributed) — the denominator for the scatter-back share below.
    #[cfg(feature = "ftran-profile")]
    dense_solve_nanos: std::cell::Cell<u64>,
    /// **#19** total nanoseconds spent in the **permutation scatter-back + FT-gather** passes of those
    /// dense solves (the two-pass `work[k]=out[k]` copy + `out[piv[k]]=work[k]` scatter at the end of
    /// `lu_ftran`/`lu_btran`, plus the `u_perm` FT-gather round-trip). `scatter_nanos / dense_solve_nanos`
    /// is the constant-factor overhead a HiGHS-style fused permutation would remove — the #19 prize-size.
    #[cfg(feature = "ftran-profile")]
    scatter_nanos: std::cell::Cell<u64>,
    /// **#641 final-copy isolation (feature `ftran-profile`).** Of `scatter_nanos`, the portion spent in
    /// the **every-solve** final `copy_from_slice(work → out)` only (excludes the eta-active `u_perm`
    /// gather round-trip, which `scatter_nanos` also sums). Disambiguates a genuinely misleading
    /// conflated metric: it proved the every-solve copy is only 1.2-2.2% of dense wall (too cheap, #422)
    /// and the bulk of `scatter_nanos` is the eta-active-only gather (#594 banked-wash territory).
    #[cfg(feature = "ftran-profile")]
    final_copy_nanos: std::cell::Cell<u64>,
    /// **#641 seed-gather isolation (feature `ftran-profile`).** The every-solve permutation seed
    /// `out[k] = rhs[piv_row[k]]` (FTRAN) / `rhs[piv_col[k]]` (BTRAN) at the top of each dense solve —
    /// a random-read gather firing both legs regardless of FT state. The highest-reach un-mined
    /// every-solve component (7-12% of dense wall); a bit-identical gather→scatter flip washed (#643).
    #[cfg(feature = "ftran-profile")]
    seed_nanos: std::cell::Cell<u64>,
    /// **#620 every-solve dense-LU component audit (feature `ftran-profile`).** Nanoseconds spent in the
    /// **triangular-solve arithmetic loops** of the dense `lu_ftran`/`lu_btran`, split into the L-leg
    /// (forward `L`-solve in FTRAN / forward `Uᵀ`-solve in BTRAN) and the U-leg (back `U`-solve in FTRAN /
    /// back `Lᵀ`-solve in BTRAN) plus the FT row-eta (`R⁻¹`) application. These are the ~85% structural
    /// bulk #581 attributed but never split internally — the audit that tells us whether a high-reach
    /// constant-factor brick lives in the arithmetic vs the (now-spent) permutation/scratch passes.
    #[cfg(feature = "ftran-profile")]
    l_leg_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    u_leg_nanos: std::cell::Cell<u64>,
    /// **#663 (feature `ftran-profile`).** Nanoseconds spent in the lazy `rebuild_u_cols` transpose
    /// (the column-store rebuild the colscatter U-solve triggers after each `ft_update` invalidates
    /// `u_cols`). Split out of `u_leg_nanos` so the scatter-loop time (the win) is measured separately
    /// from the rebuild cost (the maintenance tax) — the make-or-break for lazy-rebuild vs a bounded
    /// FT-bump patch. Plus a call counter to size rebuild frequency vs solves.
    #[cfg(feature = "ftran-profile")]
    uleg_rebuild_nanos: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    uleg_rebuild_calls: std::cell::Cell<u64>,
    #[cfg(feature = "ftran-profile")]
    ft_eta_nanos: std::cell::Cell<u64>,
    /// **#575 ft_update per-pivot alloc profiling (feature `ftran-profile`).** Total nanoseconds spent in
    /// `ft_update` (the Forrest–Tomlin update, one per non-refactorize pivot) — the denominator for the
    /// alloc share below.
    #[cfg(feature = "ftran-profile")]
    ft_update_nanos: std::cell::Cell<u64>,
    /// **#575** total nanoseconds spent **allocating** the per-pivot `ft_update` scratch — the
    /// `vec![0.0; m]` spike (and the conditional `gathered` Vec when an FT eta chain is active). This is
    /// exactly the malloc/free a hoisted clear-and-reuse buffer would remove (NOT the O(m) zeroing, which
    /// happens either way). `ft_alloc_nanos / ft_update_nanos` sizes whether the #575 hoist could cash —
    /// the [[sparse-solve-scratch-bufs-422|#422]] "allocs too cheap to cash" question, measured.
    #[cfg(feature = "ftran-profile")]
    ft_alloc_nanos: std::cell::Cell<u64>,

    /// **#678 τ-share sizing (feature `ftran-profile`).** Nanoseconds spent in the two permutation
    /// scatter passes a GLOP-style `RightSolveForTau` permutation-share would eliminate: the sparse
    /// **BTRAN scatter-out** (step→original via `piv_row`, `btran_sparse` tail) plus the sparse
    /// **τ-FTRAN seed-in** (original→step via `row_step`, `ftran_sparse` head). This is an UPPER bound
    /// on the prize — it sums *every* BTRAN's scatter-out, not just the accepted pricing BTRAN whose
    /// `ρ` feeds `dse_form_tau`. Compared against `tau_ftran_nanos` (the #581 whole-τ-FTRAN timer) it
    /// tells us whether the shareable surface clears the bar before any share is built. Pairs with the
    /// #643 seed-flip wash (reordering one such pass was already <0.5%).
    #[cfg(feature = "ftran-profile")]
    tau_share_nanos: std::cell::Cell<u64>,

    /// **#430 STEP-2 scaffolding.** When set, `btran_sparse` routes via the per-call
    /// `btran_route_dense` cost model instead of the fixed `K_HYPER_BTRAN` density threshold.
    /// **Default `false`** — the shipped path is byte-for-byte unchanged. Flipping this on changes the
    /// routing decision, which can change `‖ρ‖²` → pivot order (NOT bit-identical — math-gated). Left
    /// off and unwired to a driver flag until the STEP-1 profile calibrates the cost constants and the
    /// pivot-order impact is handshaked with the math engineer; toggled in tests + the PROVE harness.
    btran_cost_model: std::cell::Cell<bool>,

    /// **#322 exact-retry diagnostics.** How many times a **capped** (cap8) Markowitz factorization
    /// reported singular and was re-tried with **exact** search — a false-singular recovered, the basis
    /// having full rank (the cap's worse pivot order drove fill/cancellation to numerical zero). Surfaced
    /// via [`SparseLu::exact_retries`] so a gate can assert the retry demonstrably fired on 25fv47-cap8.
    exact_retries: u32,
}

/// EWMA decay for the result-density estimators: `d ← 0.95·d + 0.05·(support/m)`. A handful of
/// solves re-learns the regime after a refactorize clears the chain.
const K_DENSITY_DECAY: f64 = 0.95;

/// Near-empty BTRAN input threshold (#430 STEP-2): an `rhs` with `nnz ≤ K_NEAR_EMPTY` is the
/// unit-`e_p` DSE-validation class the FT-chain blanket-force was wrongly sweeping dense (greenbea:
/// 25.3% of all BTRANs). `1` = strictly the unit `e_p` — the tightest, safest choice that captures
/// the measured misroute without touching the genuinely-dense regime ([[2026-06-18-btran-density-profile-430]]).
const K_NEAR_EMPTY_BTRAN: usize = 1;

/// **#430 STEP-2 — per-call BTRAN routing override.** Returns `true` to route the **dense** `0..m`
/// sweep, `false` to take the hyper-sparse Gilbert–Peierls reachability path. `carry_dense` is the
/// routing the **shipped carry** would choose for this call (the fixed `K_HYPER_BTRAN` threshold +
/// FT-chain guard); this override only changes it for the **near-empty** input class.
///
/// **The override is surgical: it only reroutes the near-empty seeds.** The STEP-1 finding
/// ([[2026-06-18-btran-density-profile-430]]) is that the dense-route waste is the FT-chain
/// blanket-force sweeping the unit-`e_p` DSE-validation BTRANs (`rhs_nnz = 1`, near-empty *result*)
/// dense once the running result-density EWMA passes 0.15 — greenbea 25.3% of all BTRANs. A 1-nnz
/// seed's reachability frontier is genuinely tight on the hard tier (PROVE-verified), so it belongs
/// on the sparse path regardless of the EWMA. Above the near-empty class we **defer to the carry's
/// EWMA decision** — the first STEP-2 attempt replaced that with a pure input-nnz cost model and
/// regressed `25fv47` 1.37× wall (its genuinely-dense BTRANs have modest input nnz but ~70%-dense
/// results; the EWMA correctly routes them dense, the input-nnz predictor wrongly routed them sparse).
/// Restoring the carry decision above the threshold keeps `25fv47` on its correct dense routing while
/// still cashing the greenbea near-empty win (broad-9 ABBA: greenbea 0.857×).
///
/// Gated behind `SparseLu::btran_cost_model` (default off); NOT bit-identical (re-routing changes the
/// FP reassociation of `‖ρ‖²` → DSE accept/reject → pivot order), so opt-in and math-gated.
#[inline]
#[must_use]
fn btran_route_dense(rhs_nnz: usize, carry_dense: bool, m: usize) -> bool {
    if m == 0 {
        return true;
    }
    // Clause 1 — near-empty input (the unit-`e_p` class the carry blanket-forces dense): route SPARSE
    // unconditionally. This is the measured #430 misroute and the only call class STEP-2 reroutes.
    if rhs_nnz <= K_NEAR_EMPTY_BTRAN {
        return false;
    }
    // Clause 2 — everything else: defer to the carry's exact routing (protects `25fv47`'s dense BTRANs).
    carry_dense
}

/// **#430 STEP-1 profiling (feature `btran-profile`).** A per-call BTRAN result-density histogram
/// split by the routing decision, plus the mis-route count (the #430 pathology: the fixed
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
    /// reachability path would have been cheaper). This is the #430 signal.
    misrouted_dense: u64,
    /// total BTRAN calls seen
    total: u64,
}

#[cfg(any(feature = "btran-profile", feature = "ftran-profile"))]
impl BtranProfile {
    /// `hyper_threshold` is the leg's hyper-sparse routing gate (`K_HYPER_BTRAN` for the BTRAN leg,
    /// `K_HYPER_FTRAN` for the τ-FTRAN leg) — a dense-routed call whose actual density is below it was
    /// mis-routed (the reachability path would have been cheaper; the #430 signal).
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
    feature = "ustruct-probe"
))]
impl Drop for SparseLu {
    fn drop(&mut self) {
        // #669: the FINAL U-factor (and L-factor) row-length distribution — the structural metric that
        // decides whether a loop-shape / constant-factor U-leg lever can bite. `u_rows[k]` is U's row k
        // off-diagonals (post-#626), so its length is the count of FMAs the U-back-solve does per step.
        // Hyper-sparse 1-4-entry rows = a serial-reduction chain too short to be worth restructuring
        // (#457/#663 NO-GO); a long-row tail = real chain to break. Walks the stores once at solve end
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
        // #19 dense-LU constant-factor: the permutation scatter-back + FT-gather share of the dense
        // solve. A large share is the prize a HiGHS-style fused permutation would remove.
        #[cfg(feature = "ftran-profile")]
        {
            let dense = self.dense_solve_nanos.get();
            let scatter = self.scatter_nanos.get();
            let final_copy = self.final_copy_nanos.get();
            let seed = self.seed_nanos.get();
            if dense > 0 {
                // #641: split the conflated `scatter_nanos` into the every-solve final copy vs the
                // eta-active gather, and size the every-solve permutation seed separately.
                eprintln!(
                    "ftran-profile: dense_solve_nanos={dense} scatter_nanos={scatter} \
                     final_copy_nanos={final_copy} seed_nanos={seed} scatter_share={:.4} \
                     final_copy_share={:.4} seed_share={:.4}",
                    scatter as f64 / dense as f64,
                    final_copy as f64 / dense as f64,
                    seed as f64 / dense as f64,
                );
                // #620 every-solve dense-LU component shares: the arithmetic legs (L-leg + U-leg) vs the
                // FT-eta application vs the residual scatter, all over the dense-solve wall. The legs are
                // the ~85% #581 attributed; this splits them to find a high-reach brick (or confirm the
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
                // #663: the lazy-rebuild maintenance tax of the colscatter U-solve (excluded from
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
                // #620: nnz(L) vs nnz(U) of the final factorization — the discriminator. If the U-leg/L-leg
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
            // #678 τ-share sizing: the two sparse permutation scatter passes a GLOP RightSolveForTau
            // permutation-share would eliminate (BTRAN step→original un-permute + τ-FTRAN original→step
            // seed). Absolute nanos; divide by the simplex `tau_ftran_nanos` print to get the prize as a
            // share of the whole τ-FTRAN. UPPER bound (sums every BTRAN's un-permute, not just the
            // accepted pricing BTRAN that feeds dse_form_tau).
            let tau_share = self.tau_share_nanos.get();
            if tau_share > 0 {
                eprintln!("ftran-profile: tau_share_nanos={tau_share}");
            }
            // #575: the per-pivot ft_update alloc share — the malloc/free a hoisted spike/gathered
            // buffer would remove (NOT the O(m) zeroing). A tiny share = the #422 "too cheap to cash"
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
    }
}

/// One in-progress DFS frame: a node on the stack plus a **cursor** into its child run in
/// [`Reach::child_buf`]. The cursor is what makes the traversal true `O(nnz)`: a node's child list
/// is materialized **once** (when the node is pushed) and then walked left-to-right via `cursor`,
/// rather than re-scanned from the start on every descent (the former `O(deg²)`-per-node cost, #482).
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
    /// `topo`. Each frame carries a cursor into its child run (#482) so the child list is scanned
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
}

impl Reach {
    fn new(m: usize) -> Self {
        Self {
            marker: vec![0; m],
            epoch: 0,
            stack: Vec::new(),
            child_buf: Vec::with_capacity(m),
            topo: Vec::with_capacity(m),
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
    /// The Markowitz pivot search runs in **exact bucketed** mode (`search_limit = None`) — the
    /// same pivot an exhaustive sweep picks under the pinned `(score, row, col)` tie-break, but
    /// found through the count buckets (~×0.85 refactorize-heavy SGM vs the naive sweep). The
    /// capped mode (`DEFAULT_SEARCH_LIMIT` = 8, math-signed for #49) stays the opt-in
    /// [`with_search_limit`](Self::with_search_limit) seam until the #241-class false-status
    /// lottery is fixed — under the dual driver a capped order can steer the basis into a
    /// singular mid-solve refactorize (25fv47 repro on PR #183).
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
            l_cols: FlatRows::new(),
            u_rows: FlatRows::new(),
            diag: Vec::new(),
            u_col_adj: std::cell::RefCell::new(Vec::new()),
            u_col_adj_valid: std::cell::Cell::new(false),
            u_cols: std::cell::RefCell::new(FlatRows::new()),
            u_cols_valid: std::cell::Cell::new(false),
            u_back_colscatter: false,
            l_col_adj: Vec::new(),
            factorized: false,
            ft_etas: FtEtaFile::new(),
            u_perm: (0..m).collect(),
            u_perm_inv: (0..m).collect(),
            ft_acc: vec![0.0; m],
            eta_budget: k.max(1),
            search_limit: None,
            work: std::cell::RefCell::new(vec![0.0; m]),
            sparse_work: std::cell::RefCell::new(vec![0.0; m]),
            reach: std::cell::RefCell::new(Reach::new(m)),
            step_seeds_buf: std::cell::RefCell::new(Vec::new()),
            step_support_buf: std::cell::RefCell::new(Vec::new()),
            solve_support_buf: std::cell::RefCell::new(Vec::new()),
            sparse_ftran_hits: std::cell::Cell::new(0),
            sparse_btran_hits: std::cell::Cell::new(0),
            ftran_density: std::cell::Cell::new(0.0),
            btran_density: std::cell::Cell::new(0.0),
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
            #[cfg(feature = "ftran-profile")]
            tau_share_nanos: std::cell::Cell::new(0),
            btran_cost_model: std::cell::Cell::new(false),
            exact_retries: 0,
        }
    }

    /// Fold a solve's observed result density into an estimator. **Asymmetric**: a denser-than-
    /// estimated result pulls the estimate halfway up immediately (one dense surprise after a
    /// refactorize should park the chained sparse path within a solve or two — the warmup was a
    /// measurable ~2% drag with a symmetric EWMA), while sparser results decay it slowly
    /// ([`K_DENSITY_DECAY`]) so one lucky solve doesn't re-engage a losing path.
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

    /// Cumulative count of `ftran_sparse` calls that took the sparse reachability path (#164's
    /// activation observable — the FT-chain gate asserts it advances under a non-empty eta file).
    #[must_use]
    pub fn sparse_ftran_count(&self) -> u64 {
        self.sparse_ftran_hits.get()
    }

    /// Cumulative count of `btran_sparse` calls that took the sparse reachability path (#164).
    #[must_use]
    pub fn sparse_btran_count(&self) -> u64 {
        self.sparse_btran_hits.get()
    }

    /// **#430 STEP-2 seam.** Enable the per-call BTRAN sparse-vs-dense cost model in place of the
    /// fixed `K_HYPER_BTRAN` density threshold. **Default off** — the shipped path is byte-for-byte
    /// unchanged. Enabling it changes the routing decision, which can change `‖ρ‖²` → pivot order, so
    /// it is NOT bit-identical and stays math-gated; this seam exists for tests and the PROVE harness
    /// (and, eventually, a driver flag) — see the private `btran_route_dense` for the per-call decision.
    pub fn set_btran_cost_model(&self, on: bool) {
        self.btran_cost_model.set(on);
    }

    /// Whether the #430 BTRAN cost-model routing is currently enabled (default `false`).
    #[must_use]
    pub fn btran_cost_model_enabled(&self) -> bool {
        self.btran_cost_model.get()
    }

    /// Live nonzeros in the **base** triangular factors `L` and `U` of the current factorization
    /// (`nnz(L) + nnz(U)`, the L unit diagonal implicit and so uncounted). This is the **fill**
    /// metric for the [[sparse-lu-factorization|LU-ordering]] characterization (#495): a sparser
    /// reduced matrix (e.g. presolve-on `ganges`) can still produce denser factors when the
    /// Markowitz order mishandles a dense row, and that fill is what the per-pivot solve cost tracks.
    /// Excludes the [[forrest-tomlin-update|FT eta file]] (a separate update structure) — this is the
    /// fill the *ordering* controls. Read-only `O(m)`; never on a solve hot path.
    #[must_use]
    pub fn base_lu_nnz(&self) -> usize {
        self.l_cols.total_nnz() + self.u_rows.total_nnz()
    }

    /// #430 STEP-2 conditioning canary (debug-assertions only). Recomputes the dense `O(m)` BTRAN of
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
                    "#430 STEP-2 canary: dense nonzero at row {i} (={v:e}) missing from sparse BTRAN \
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
                "#430 STEP-2 canary: sparse BTRAN row {row} = {} diverged from dense {} by {diff:e} \
                 (tol {tol:e}) — conditioning drift, not benign reassociation",
                out.values[row],
                dense[row]
            );
        }
    }

    /// A factorization with an explicit Markowitz candidate cap: accept the best threshold-stable
    /// pivot once `limit` candidate columns/rows have been examined (HiGHS's `searchLimit`,
    /// markowitz-candidate-limit). [`new`](Self::new) runs the exact bucketed search; this seam
    /// opts into the cap (`DEFAULT_SEARCH_LIMIT` = 8 is the #49 default-to-be) for measurement
    /// and for the eventual default flip. `limit` is clamped to at least 1.
    #[must_use]
    pub fn with_search_limit(m: usize, limit: usize) -> Self {
        let mut lu = Self::new(m);
        lu.search_limit = Some(limit.max(1));
        lu
    }

    /// A factorization with the **exact** bucketed Markowitz search — provably the same pivot an
    /// exhaustive sweep picks under the pinned `(score, row, col)` tie-break, certified in debug
    /// builds by the per-step exhaustive-argmin assert (`assert_exact_pick`, exact-mode-only per
    /// the #49 sign-off: under a cap the pick legitimately differs from the global argmin). The
    /// oracle/debug configuration; the capped default deviates from it only in fill-merit
    /// tie-break among equally threshold-stable pivots, never in stability.
    #[must_use]
    pub fn with_exact_search(m: usize) -> Self {
        let mut lu = Self::new(m);
        lu.search_limit = None;
        lu
    }

    /// **#322** count of exact-retries: capped-mode factorizations that reported singular and were
    /// recovered by re-factoring with exact Markowitz (a false singular from the cap's pivot order).
    /// Always `0` in exact mode. A test can assert this advances on the 25fv47-cap8 repro.
    #[must_use]
    pub fn exact_retries(&self) -> u32 {
        self.exact_retries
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
        // #19 dense-solve wall attribution (feature `ftran-profile`): time the whole solve.
        #[cfg(feature = "ftran-profile")]
        let solve_t0 = std::time::Instant::now();
        // Forward solve L y = P·rhs, in elimination order. y lives in `out` indexed by step.
        // #641: time the every-solve permutation seed (a random-read gather over `rhs`).
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        for k in 0..m {
            out[k] = rhs[self.piv_row[k]];
        }
        #[cfg(feature = "ftran-profile")]
        self.seed_nanos
            .set(self.seed_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        // #620: time the L-leg arithmetic loop (the forward elimination).
        #[cfg(feature = "ftran-profile")]
        let l_t0 = std::time::Instant::now();
        for k in 0..m {
            let yk = out[k];
            if yk != 0.0 {
                let (ix, vx) = self.l_cols.row(k);
                for (&step, &mult) in ix.iter().zip(vx) {
                    *solve_get_mut(out, step as usize) -= mult * yk;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.l_leg_nanos
            .set(self.l_leg_nanos.get() + l_t0.elapsed().as_nanos() as u64);
        // Gather the L output from base (L) step order into U step order: U-step `k` reads the L
        // output of base step `u_perm[k]`. Identity (a no-op) until an FT update permutes the U side.
        if !self.ft_etas.is_empty() {
            #[cfg(feature = "ftran-profile")]
            let g_t0 = std::time::Instant::now();
            let mut work = self.work.borrow_mut();
            for k in 0..m {
                work[k] = out[self.u_perm[k]];
            }
            out[..m].copy_from_slice(&work[..m]);
            #[cfg(feature = "ftran-profile")]
            self.scatter_nanos
                .set(self.scatter_nanos.get() + g_t0.elapsed().as_nanos() as u64);
        }
        // Apply the Forrest–Tomlin row etas (R⁻¹) forward, between the L and U solves: each
        // `y[target] -= Σ f·y[src]`. `B⁻¹ = U⁻¹ R⁻¹ L⁻¹ P`, so this is the `R⁻¹` factor in step space
        // (ft-update-design). No-op when there are no FT updates.
        #[cfg(feature = "ftran-profile")]
        let e_t0 = std::time::Instant::now();
        for e in 0..self.ft_etas.len() {
            let target = self.ft_etas.target[e] as usize;
            let mut acc = out[target];
            let (ix, vx) = self.ft_etas.mults.row(e);
            for (&src, &f) in ix.iter().zip(vx) {
                acc -= f * out[src as usize];
            }
            out[target] = acc;
        }
        #[cfg(feature = "ftran-profile")]
        self.ft_eta_nanos
            .set(self.ft_eta_nanos.get() + e_t0.elapsed().as_nanos() as u64);
        // Back solve U (Qᵀ x) = y, in elimination order; the result is step-indexed. **#19: fuse the
        // permutation scatter into the back-solve.** Each `out[k]` is finalized from `out[step>k]`
        // (already done this loop), so the moment it is final we can also place it at its original column
        // index in `work` — `work[piv_col[k]] = out[k]`. This drops the standalone O(m) snapshot pass the
        // old two-pass scatter needed only to break the in-place permutation alias; the back-solve still
        // writes `out[k]` step-indexed for later iterations to read. Byte-identical (same arithmetic,
        // same order). One final `copy_from_slice` lands the original-indexed result in the caller's `out`.
        // #620: time the U-leg arithmetic loop (the back-solve + the #19 fused per-element scatter store).
        #[cfg(feature = "ftran-profile")]
        let mut rebuild_dt: u64 = 0;
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let mut work = self.work.borrow_mut();
        if self.u_back_colscatter {
            // #663 COLUMN-SCATTER form (HiGHS `ftranU` shape). The shipped loop below is a row
            // DOT-PRODUCT (`acc = out[k] - Σ val·out[step]`) whose `acc` reduction is a serial
            // loop-carried dependency (no ILP). This form instead processes column `k` descending,
            // finalizes `xk = out[k]/diag[k]` (all contributions from columns `>k` have already been
            // scattered in), then scatters `out[row] -= U[row,k]·xk` to the rows `row < k` — independent
            // stores that pipeline. NOT bit-identical: each `out[row]` now sums its contributions in
            // column-major (descending-k) order vs the dot-product's row-major order → ≤1ulp/step
            // reassociation → can flip a ratio-test tie (math-gated, oracle-gated, broad-9 ABBA).
            if !self.u_cols_valid.get() {
                drop(work);
                #[cfg(feature = "ftran-profile")]
                let r_t0 = std::time::Instant::now();
                self.rebuild_u_cols();
                #[cfg(feature = "ftran-profile")]
                {
                    rebuild_dt = r_t0.elapsed().as_nanos() as u64;
                    self.uleg_rebuild_nanos
                        .set(self.uleg_rebuild_nanos.get() + rebuild_dt);
                    self.uleg_rebuild_calls
                        .set(self.uleg_rebuild_calls.get() + 1);
                }
                work = self.work.borrow_mut();
            }
            let cols = self.u_cols.borrow();
            for k in (0..m).rev() {
                let xk = out[k] / self.diag[k];
                out[k] = xk; // finalized; remaining (smaller-k) columns read it via the scatter below
                work[self.piv_col[k]] = xk; // #19 fused permutation scatter to the original column index
                if xk != 0.0 {
                    let (ix, vx) = cols.row(k);
                    for (&row, &uik) in ix.iter().zip(vx) {
                        out[row as usize] -= uik * xk;
                    }
                }
            }
            drop(cols);
        } else {
            for k in (0..m).rev() {
                let mut acc = out[k];
                let (ix, vx) = self.u_rows.row(k);
                // #626: `u_rows[k]` is off-diagonals only → branchless (no per-element `step != k` test).
                for (&step, &val) in ix.iter().zip(vx) {
                    acc -= val * solve_get(out, step as usize);
                }
                let xk = acc / self.diag[k];
                out[k] = xk; // keep step-indexed for the remaining (smaller-k) iterations' reads
                work[self.piv_col[k]] = xk; // …and scatter to the original column index, fused
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.u_leg_nanos.set(
            self.u_leg_nanos.get() + u_t0.elapsed().as_nanos() as u64 - rebuild_dt, // #663: exclude rebuild
        );
        // The only standalone scatter cost left post-#19 is this one O(m) copy_from_slice.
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
    fn lu_btran(&self, rhs: &[f64], out: &mut [f64]) {
        let m = self.m;
        if !self.factorized {
            out[..m].iter_mut().for_each(|o| *o = 0.0);
            return;
        }
        // #19 dense-solve wall attribution (feature `ftran-profile`): time the whole solve.
        #[cfg(feature = "ftran-profile")]
        let solve_t0 = std::time::Instant::now();
        // (L U)ᵀ = Uᵀ Lᵀ. Solve Uᵀ s = Qᵀ·rhs (forward), then Lᵀ w = s (back).
        // s lives in `out` indexed by step.
        // #641: time the every-solve permutation seed (mirror of `lu_ftran`).
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        for k in 0..m {
            out[k] = rhs[self.piv_col[k]];
        }
        #[cfg(feature = "ftran-profile")]
        self.seed_nanos
            .set(self.seed_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        // Forward Uᵀ s = d: Uᵀ is lower-triangular in step order. Process step k ascending; the
        // diagonal is diag[k], the off-diagonals u_rows[j][k] for j<k feed earlier-solved s[j].
        // We scatter each solved s[k] forward to the rows that reference column-step k.
        // #620: the BTRAN L-leg is this forward Uᵀ-solve (mirror of FTRAN's L-solve).
        #[cfg(feature = "ftran-profile")]
        let l_t0 = std::time::Instant::now();
        for k in 0..m {
            let sk = out[k] / self.diag[k];
            out[k] = sk;
            if sk != 0.0 {
                // u_rows[k] holds entries (step, val) in U's row k → in Uᵀ these are column k's
                // entries, contributing to s at later steps `step > k`.
                // #626: `u_rows[k]` is off-diagonals only → branchless (no per-element `step != k` test).
                let (ix, vx) = self.u_rows.row(k);
                for (&step, &val) in ix.iter().zip(vx) {
                    *solve_get_mut(out, step as usize) -= val * sk;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.l_leg_nanos
            .set(self.l_leg_nanos.get() + l_t0.elapsed().as_nanos() as u64);
        // Apply the Forrest–Tomlin row etas transposed (R⁻ᵀ), between the Uᵀ and Lᵀ solves, in
        // **reverse** order: `(B⁻¹)ᵀ = Pᵀ L⁻ᵀ R⁻ᵀ U⁻ᵀ`, and `R⁻ᵀ` of one row eta scatters its single
        // `target` row back over its `src` columns — `s[src] -= f·s[target]` (ft-update-design).
        #[cfg(feature = "ftran-profile")]
        let e_t0 = std::time::Instant::now();
        for e in (0..self.ft_etas.len()).rev() {
            let yt = out[self.ft_etas.target[e] as usize];
            if yt != 0.0 {
                let (ix, vx) = self.ft_etas.mults.row(e);
                for (&src, &f) in ix.iter().zip(vx) {
                    out[src as usize] -= f * yt;
                }
            }
        }
        #[cfg(feature = "ftran-profile")]
        self.ft_eta_nanos
            .set(self.ft_eta_nanos.get() + e_t0.elapsed().as_nanos() as u64);
        // Scatter from U step order back to base (L) step order — the transpose of FTRAN's gather:
        // U-step `k`'s value belongs to base step `u_perm[k]` for the Lᵀ solve. No-op until FT.
        if !self.ft_etas.is_empty() {
            #[cfg(feature = "ftran-profile")]
            let g_t0 = std::time::Instant::now();
            let mut work = self.work.borrow_mut();
            for k in 0..m {
                work[self.u_perm[k]] = out[k];
            }
            out[..m].copy_from_slice(&work[..m]);
            #[cfg(feature = "ftran-profile")]
            self.scatter_nanos
                .set(self.scatter_nanos.get() + g_t0.elapsed().as_nanos() as u64);
        }
        // Back Lᵀ w = s: Lᵀ is upper-triangular in step order. l_cols[k] holds (step, mult) with
        // step > k (rows eliminated by pivot k) → in Lᵀ these are row k's super-diagonal entries.
        // **#19: fuse the permutation scatter** (mirror of `lu_ftran`): each `out[k]` is finalized from
        // `out[step>k]` (already done), so place it at its original row index in `work` the moment it's
        // final, dropping the standalone snapshot pass. Byte-identical; one final `copy_from_slice`.
        // #620: the BTRAN U-leg is this back Lᵀ-solve (mirror of FTRAN's U back-solve) + the fused scatter.
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let mut work = self.work.borrow_mut();
        for k in (0..m).rev() {
            let mut acc = out[k];
            let (ix, vx) = self.l_cols.row(k);
            for (&step, &mult) in ix.iter().zip(vx) {
                acc -= mult * solve_get(out, step as usize);
            }
            out[k] = acc; // keep step-indexed for the remaining iterations' reads
            work[self.piv_row[k]] = acc; // …and scatter to the original row index, fused
        }
        #[cfg(feature = "ftran-profile")]
        self.u_leg_nanos
            .set(self.u_leg_nanos.get() + u_t0.elapsed().as_nanos() as u64);
        // The only standalone scatter cost left post-#19 is this one O(m) copy_from_slice.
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
    fn rebuild_u_col_adj(&self) {
        let m = self.m;
        let mut adj = self.u_col_adj.borrow_mut();
        adj.clear();
        adj.resize_with(m, Vec::new);
        for k in 0..m {
            // #626: `u_rows[k]` is off-diagonals only → every `s` is a genuine off-diagonal edge `s → k`.
            for &s in self.u_rows.row_idx(k) {
                adj[s as usize].push(k);
            }
        }
        drop(adj);
        self.u_col_adj_valid.set(true);
    }

    /// **#663** Rebuild the column-wise VALUE store `u_cols` from the current `u_rows` and mark it
    /// valid. `O(nnz(U))` two-pass CSR transpose. A pure transpose of the authoritative `u_rows`, so
    /// the result is always correct regardless of any FT rewrite — `u_cols[col]` lists `(row, val)`
    /// for every off-diagonal `u_rows[row]` entry `(col, val)` with `col < row` (i.e. `row > col`,
    /// the back-solve's transpose edge). Runs at refactorize and on demand when the dense FTRAN
    /// U-back-solve finds it stale (`&self` via the `RefCell`). Only invoked when `u_back_colscatter`.
    fn rebuild_u_cols(&self) {
        let m = self.m;
        let mut cols = self.u_cols.borrow_mut();
        cols.clear();
        // Pass 1 — count per column.
        let mut counts = vec![0u32; m];
        for row in 0..m {
            for &col in self.u_rows.row_idx(row) {
                counts[col as usize] += 1;
            }
        }
        // Lay out the descriptors + reserve the arena.
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        cols.idx.resize(total, 0);
        cols.val.resize(total, 0.0);
        let mut running = 0u32;
        for &cnt in counts.iter().take(m) {
            cols.off.push(running);
            cols.len.push(0);
            cols.cap.push(cnt);
            running += cnt;
        }
        // Pass 2 — scatter each row's entries into their columns, preserving ascending-row order
        // within a column (rows are walked ascending, so each column's entries land row-ascending —
        // the back-solve processes them in this order).
        for row in 0..m {
            let (ix, vx) = self.u_rows.row(row);
            for (&col, &val) in ix.iter().zip(vx) {
                let c = col as usize;
                let pos = cols.off[c] as usize + cols.len[c] as usize;
                cols.idx[pos] = row as u32;
                cols.val[pos] = val;
                cols.len[c] += 1;
            }
        }
        drop(cols);
        self.u_cols_valid.set(true);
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
    fn ft_update(&mut self, leaving: usize, entering_col: &[(usize, f64)]) -> bool {
        let m = self.m;
        debug_assert!(self.factorized, "FT update against an unfactorized basis");

        // --- spike₀ = L⁻¹ P a_q : forward-solve the base L against the raw entering column, in
        //     step space. (P maps original row → step via `row_step`.) ---
        // #575: time just the malloc of the per-pivot spike (the alloc a hoisted buffer would remove).
        #[cfg(feature = "ftran-profile")]
        let a_t0 = std::time::Instant::now();
        let mut spike = vec![0.0; m];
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
            let gathered: Vec<f64> = self.u_perm.iter().map(|&p| spike[p]).collect();
            #[cfg(feature = "ftran-profile")]
            self.ft_alloc_nanos
                .set(self.ft_alloc_nanos.get() + g_t0.elapsed().as_nanos() as u64);
            spike = gathered;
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
        let mut acc_support: Vec<usize> = Vec::new();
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
        let mut shifted_meta: Vec<(usize, f64)> = Vec::with_capacity(t - s);
        let mut mults: Vec<(usize, f64)> = Vec::new();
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
            return false; // the retriangularized pivot collapsed — refactorize instead
        }

        // --- Commit (all mutation of the factorization happens from here on — the bail above
        //     left it untouched). Rewrite the `U` rows in place, rotate the `[s, t]` descriptors,
        //     relabel `piv_col` / `u_perm`, refresh `col_step`, and π-relabel the prior FT etas. ---
        //
        // `u_col_adj` goes stale with this rewrite — invalidate it (one bool store) and let a
        // chained sparse FTRAN rebuild on demand (#164). An incremental over-the-bump patch was
        // built and MEASURED here first: it cost ~+14pp of greenbea solve self-time on every
        // update while nothing read the result — the production driver has no chained sparse
        // FTRAN consumer (the Devex pivot row is a BTRAN, which walks `u_rows` directly). Don't
        // maintain machinery the workload never exercises; the patch lives in git history for
        // when a real consumer (DSE's FTRAN) makes it pay.
        self.u_col_adj_valid.set(false);
        // #663: the column VALUE store likewise goes stale with the U rewrite — invalidate it (the
        // dense FTRAN U-back-solve rebuilds on demand, transpose of the rewritten `u_rows`). Lazy,
        // not patched: the bounded over-the-bump patch is deferred (the same +14pp concern that
        // killed the `u_col_adj` incremental patch above) until the rebuild cost is measured.
        self.u_cols_valid.set(false);
        // Rows `k < s` keep their position: drop their old `(·, s)` entry (replaced by the spike),
        // π-shift their in-range columns, and inject the spike's above-diagonal entry (now at `t`).
        // In place on the flat slot: one compaction+relabel pass (entry order preserved — exactly
        // the old retain-then-relabel result), then the append, which only relocates the row to the
        // arena tail when its slot has no spare capacity.
        for (k, &v) in spike.iter().enumerate().take(s) {
            let (ix, vx) = self.u_rows.row_mut(k);
            let mut w = 0;
            for r in 0..ix.len() {
                let col = ix[r] as usize;
                if col == s {
                    continue; // the old column-s entry is replaced by the spike
                }
                ix[w] = new_step(col) as u32;
                vx[w] = vx[r];
                w += 1;
            }
            self.u_rows.truncate_row(k, w);
            if v != 0.0 {
                self.u_rows.append_entry(k, t, v);
            }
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
        // Relabel `piv_col` / `u_perm` over `[s, t]` by π and refresh `col_step`.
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
        // Keep the inverse in lockstep — only the `[s, t]` range moved.
        for k in s..=t {
            self.u_perm_inv[self.u_perm[k]] = k;
        }
        // Write the new bump pivot row (position `t`) from `acc`, in ascending column order, and
        // clear the scratch back to all-zero as we read it.
        // **#626: the new diagonal `acc[t]` goes to `diag[t]` ONLY — it is EXCLUDED from the stored
        // `bump_row` (which holds off-diagonals only, the new invariant).** The old form stored it in
        // both `diag[t]` and `u_rows[t]`, where every consumer skipped the `step == t` entry; dropping it
        // here is bit-identical. (`acc[t]` is still cleared below so the scratch returns all-zero.)
        self.diag[t] = acc[t];
        acc_support.sort_unstable();
        let mut bump_row: Vec<(usize, f64)> = Vec::with_capacity(acc_support.len());
        for &c in &acc_support {
            let v = acc[c];
            acc[c] = 0.0;
            if c != t && v != 0.0 {
                bump_row.push((c, v));
            }
        }
        self.u_rows.replace_row(t, &bump_row);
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
        self.ft_etas.push(t, &mults);

        // `u_col_adj` was invalidated before the commit; `l_col_adj` stays valid throughout
        // (`L` is untouched by FT updates).
        #[cfg(debug_assertions)]
        self.debug_assert_u_offdiagonal();
        true
    }

    /// **#626 invariant** — U's diagonal lives only in `diag[]`, so every `u_rows[k]` must be
    /// strictly off-diagonal and `diag[k]` a usable pivot. Guards a future producer regression at
    /// the write site (refactorize's `push_row`, the FT bump's `replace_row`), independent of the
    /// `sparse_equivalence` DenseInverse oracle: the assert catches a *layout* slip at the source,
    /// the oracle catches *value* drift through the solve. Debug-only — zero release cost.
    #[cfg(debug_assertions)]
    fn debug_assert_u_offdiagonal(&self) {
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

    /// Depth-first reachability over a step graph whose children of step `k` are given by
    /// `children(k)` (a callback yielding each successor step). Seeds the DFS from `seeds` and fills
    /// `reach.topo` with the set of reachable steps (order unspecified — the numeric caller sorts).
    ///
    /// **Cursor-based, true `O(nnz)` (#482).** Each pushed node materializes its child list **once**
    /// into [`Reach::child_buf`] and is then walked left-to-right via a per-frame cursor, so every
    /// edge is examined exactly once. (The previous form re-ran `children(node)` from the start on
    /// every descent — the closure could not early-out — costing `O(deg(node)²)` per node, which bit
    /// on the denser hard-tier frontiers the cost model wants to route sparse.) The traversal order
    /// is **identical** to the old code: still "descend the first not-yet-seen child," so `topo`'s
    /// finish order is byte-for-byte the same, not merely the same set.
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
            Self::push_frame(reach, s, &children);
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
                    Some(c) => Self::push_frame(reach, c, &children),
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
            for &step in self.l_cols.row_idx(k) {
                push(step as usize);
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
                let (ix, vx) = self.l_cols.row(k);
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

        // --- Forrest–Tomlin chain (#164): the dense FTRAN gathers base→U frame (`u_perm`) and then
        // applies the FT row etas forward, both between the L and U passes — mirror that sparsely.
        if !self.ft_etas.is_empty() {
            // Gather the support into the U frame: dense reads `out[u_perm[k]]` for all k; the
            // sparse form writes only the support, via the inverse (`u_perm_inv[base] = k`).
            let mut work = self.sparse_work.borrow_mut();
            for &b in l_support.iter() {
                work[b] = out[b];
                out[b] = 0.0;
            }
            for b in l_support.iter_mut() {
                let k = self.u_perm_inv[*b];
                out[k] = work[*b];
                work[*b] = 0.0;
                *b = k; // the support now lives in the U frame
            }
            drop(work);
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

        // --- U back solve: out[k] = (out[k] - Σ_{step≠k} val·out[step]) / diag[k] for
        // (step,val) in u_rows[k]. In the back solve out[k] depends on out[step] (step>k), so fill
        // propagates step→k — the *transpose* of the row view. Reachability over u_col_adj (column
        // view: s → {k : s ∈ u_rows[k]}, a superset of the true edges under an active chain —
        // rebuilt on demand here if an update invalidated it, kept current incrementally while
        // this path is in use) from the L-support gives U's fill; process descending. ---
        if !self.u_col_adj_valid.get() {
            self.rebuild_u_col_adj();
        }
        let u_adj = self.u_col_adj.borrow();
        Self::reach_dfs(&mut reach, l_support.iter().copied(), |s, push| {
            for &k in &u_adj[s] {
                push(k);
            }
        });
        drop(u_adj);
        reach.topo.sort_unstable();
        // Descending step order is the valid topological order for the back solve.
        for idx in (0..reach.topo.len()).rev() {
            let k = reach.topo[idx];
            let mut acc = out[k];
            // #626: `u_rows[k]` is off-diagonals only → branchless.
            let (ix, vx) = self.u_rows.row(k);
            for (&step, &val) in ix.iter().zip(vx) {
                acc -= val * solve_get(out, step as usize);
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
        // #626: `u_rows[k]` is off-diagonals only → every entry is a genuine `k → step` edge / off-diagonal.
        Self::reach_dfs(&mut reach, rhs_steps.iter().copied(), |k, push| {
            for &step in self.u_rows.row_idx(k) {
                push(step as usize);
            }
        });
        reach.topo.sort_unstable();
        for idx in 0..reach.topo.len() {
            let k = reach.topo[idx];
            let sk = out[k] / self.diag[k];
            out[k] = sk;
            if sk != 0.0 {
                let (ix, vx) = self.u_rows.row(k);
                for (&step, &val) in ix.iter().zip(vx) {
                    *solve_get_mut(out, step as usize) -= val * sk;
                }
            }
        }
        // Reused scratch (a per-call `reach.topo.clone()` before): distinct `RefCell` from `reach`,
        // held borrowed alongside it the way `sparse_work` is distinct from `work`.
        let mut u_support = self.solve_support_buf.borrow_mut();
        u_support.clear();
        u_support.extend_from_slice(&reach.topo);

        // --- Forrest–Tomlin chain (#164): the dense BTRAN applies the row etas reversed+transposed
        // and then scatters U frame → base frame (`u_perm`), both between the Uᵀ and Lᵀ passes —
        // mirror that sparsely.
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
                for (&src, &f) in ix.iter().zip(vx) {
                    let src = src as usize;
                    out[src] -= f * yt;
                    if !reach.seen(src) {
                        reach.mark(src);
                        u_support.push(src);
                    }
                }
            }
            // Scatter the support from the U frame to the base (L) frame: base step `u_perm[k]`
            // takes U-step `k`'s value (the transpose of FTRAN's gather).
            let mut work = self.sparse_work.borrow_mut();
            for &k in u_support.iter() {
                work[k] = out[k];
                out[k] = 0.0;
            }
            for k in u_support.iter_mut() {
                let b = self.u_perm[*k];
                out[b] = work[*k];
                work[*k] = 0.0;
                *k = b; // the support now lives in the base frame
            }
            drop(work);
        }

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
            let (ix, vx) = self.l_cols.row(k);
            for (&step, &mult) in ix.iter().zip(vx) {
                acc -= mult * solve_get(out, step as usize);
            }
            out[k] = acc;
        }
        support.clear();
        support.extend_from_slice(&reach.topo);
    }
}

impl SparseLu {
    /// Factor the basis columns using the given Markowitz `search_limit` (`None` = exact). The body of
    /// the from-scratch factorization; [`Basis::refactorize`] wraps it with the **#322 exact-retry**:
    /// the capped (cap8) search can pick a worse pivot order whose fill/cancellation drives entries to
    /// numerical zero, producing a *false* singular on a basis that has full rank — exact Markowitz
    /// factors the same basis fine (measured: 25fv47-cap8). So `refactorize` retries here with `None`
    /// on a capped-mode singular before reporting the basis singular.
    fn factorize_with(&mut self, cols: &dyn BasisColumns, search_limit: Option<usize>) -> bool {
        let m = self.m;
        debug_assert_eq!(cols.len(), m);
        self.factorized = false;
        self.ft_etas.clear();
        // Reset the U-position → L-step gather (and its inverse) to identity: a fresh factor has
        // U-step == L-step.
        for (k, p) in self.u_perm.iter_mut().enumerate() {
            *p = k;
        }
        for (k, p) in self.u_perm_inv.iter_mut().enumerate() {
            *p = k;
        }
        self.piv_row.clear();
        self.piv_col.clear();
        self.l_cols.clear();
        self.u_rows.clear();
        self.diag.clear();
        self.u_col_adj.borrow_mut().clear();
        self.u_col_adj_valid.set(false);
        self.u_cols.borrow_mut().clear();
        self.u_cols_valid.set(false); // #663: rebuilt on demand by the first colscatter U-solve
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
        // Count buckets over the live rows, keyed by `rows[i].len()` — the row side of the
        // bucketed pivot search (the column side lives in `stats.links`, keyed by the exact
        // `cnt[j]`). Relinked at the few places a row's length changes; the pivot row unlinks.
        let mut row_links = CountLinks::new(m);
        for (i, row) in rows.iter().enumerate() {
            row_links.link(i, row.len());
        }
        // Epoch-stamped scratch for the search's `col_rows` compaction.
        let mut marks = ScanMarks::new(m);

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
            #[cfg(debug_assertions)]
            for (i, row) in rows.iter().enumerate() {
                if row_live[i] {
                    debug_assert_eq!(row_links.key[i], row.len(), "row {i} bucket key drifted");
                } else {
                    debug_assert_eq!(row_links.key[i], NO_LINK, "dead row {i} still linked");
                }
            }

            // --- choose a pivot by Markowitz score with threshold stability ---
            // Score (r−1)(c−1) estimates the fill; among entries that pass the relative threshold
            // |a| ≥ τ·col_max[j] (sparsity/stability dial) take the smallest score, found by the
            // bucketed ascending-count search (`choose_pivot`) instead of a full sweep of the
            // active submatrix (the sweep was ~94% of refactorize self-time, #49). If *no* entry
            // passes — a near-singular submatrix where the threshold is too strict — fall back to
            // the largest-magnitude live entry (pure partial pivoting) so a nonsingular basis
            // always factors; only a row with no live entry left is truly singular
            // (numerical-stability). The fallback sweep is the old in-sweep fallback, on demand.
            if row_links.head[0] != NO_LINK {
                return false; // empty live row → singular basis (the #322 exact-retry lives in `refactorize`)
            }
            let picked = choose_pivot(
                &rows,
                &row_live,
                &stats,
                &row_links,
                &mut col_rows,
                &mut marks,
                search_limit,
            );
            #[cfg(debug_assertions)]
            if search_limit.is_none() {
                assert_exact_pick(picked, &rows, &row_live, &stats);
            }
            let pivot = picked.or_else(|| {
                let mut fallback: Option<(usize, usize, f64)> = None; // largest |value| seen
                let mut fallback_mag = ZERO_PIVOT;
                for (i, row) in rows.iter().enumerate() {
                    if !row_live[i] {
                        continue;
                    }
                    for &(j, val) in row {
                        // `rows` only holds live columns, so no `col_live` check is needed here.
                        let mag = val.abs();
                        if mag > fallback_mag {
                            fallback_mag = mag;
                            fallback = Some((i, j, val));
                        }
                    }
                }
                fallback
            });
            let Some((pr, pc, pval)) = pivot else {
                return false; // no nonzero pivot anywhere → singular (#322 exact-retry in `refactorize`)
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
                    row_links.relink(i, rows[i].len());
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
                row_links.relink(i, new_row.len());
                rows[i] = new_row;
            }

            // Clear the dense buffer.
            for &j in &touched {
                dense[j] = 0.0;
            }

            // --- commit the step ---
            row_live[pr] = false;
            row_links.unlink(pr);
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
            // Stash the U row + L col; remap original indices to elimination steps afterward.
            // **#626: the diagonal pivot `(pc, pval)` lives in `diag[k]` ONLY — it is EXCLUDED from the
            // stored `u_rows[k]`, which now holds strictly off-diagonal entries.** This makes the U-solve
            // back-loops branchless (no per-element `step != k` test that loads-then-skips the diagonal).
            // Every `u_rows` consumer already skipped the diagonal, so excluding it is bit-identical.
            // (Refactorize is the cold path; the small per-pivot filter alloc is immaterial.)
            let u_row_offdiag: Vec<(usize, f64)> =
                u_row.iter().copied().filter(|&(j, _)| j != pc).collect();
            self.u_rows.push_row(&u_row_offdiag);
            self.l_cols.push_row(&l_col);
            // Park the taken pivot-row buffer back in its (dead) slot so its allocation is
            // reclaimed wholesale when `rows` drops, instead of one free per elimination step.
            // `row_live[pr]` is false: nothing reads `rows[pr]` again.
            rows[pr] = u_row;
        }

        // Remap stored original row/col indices to elimination steps for the solve loops.
        for k in 0..m {
            for step in self.u_rows.row_idx_mut(k) {
                *step = self.col_step[*step as usize] as u32;
            }
            for step in self.l_cols.row_idx_mut(k) {
                *step = self.row_step[*step as usize] as u32;
            }
        }
        // Build the transpose (column) adjacency the hyper-sparse back-solves traverse. Pure
        // structure derived from the now-step-indexed row views; the numeric values stay in the row
        // views. O(nnz(L)+nnz(U)) once per refactorize, off the Markowitz hot loop.
        self.build_transpose_adj();
        self.factorized = true;
        #[cfg(debug_assertions)]
        self.debug_assert_u_offdiagonal();
        true
    }

    /// **#322 basis repair — rank-completion pivot detection.** On a *singular* basis `B`, identify
    /// the rank-completion pivots `(position, row)`: the **redundant basis-column positions** to evict
    /// and the **unpivotable rows** whose logical `−e_row` should replace them (rank-completion with
    /// logicals, [[basis-factorization]]).
    ///
    /// Runs a self-contained **exact** Gaussian elimination over the active submatrix (Markowitz
    /// minimum-degree order, the same relative admissibility test the factorization uses). Each
    /// successful pivot removes one row *and* one column; on a rank-`m−k` basis exactly `k` rows and
    /// `k` columns are never pivoted — those leftover **columns** are the redundant basis positions and
    /// those leftover **rows** are the missing pivots. Pairing them (both ascending) gives `k` repairs
    /// that are jointly a true rank-`k` completion: drop the `k` redundant columns, add `k` logical
    /// unit columns at the `k` missing rows.
    ///
    /// Determinism comes from the exact order — the failure the first attempt hit
    /// (`2026-06-12-basis-repair-322` "Mechanism A cascade") was re-factoring under the **capped**
    /// search, which picks a different pivot order each pass and flags a different row each time. The
    /// second attempt (evict the *dependent row's own position*) left the basis singular because that
    /// column was a needed pivot elsewhere; pairing the **redundant column** with the **missing row**
    /// is the correct completion.
    ///
    /// Detection only — builds no `L`/`U`. Called on the rare singular event (off every hot path).
    /// Returns `(position, row)` pairs, ascending by position; empty means the basis is actually
    /// full-rank (a false capped-mode singular the exact pass factors fine — no repair needed).
    ///
    /// Inherent helper behind the [`Basis::dependent_pivots`] trait forwarder below.
    fn dependent_pivots_impl(&self, cols: &dyn BasisColumns) -> Vec<(usize, usize)> {
        let m = self.m;
        debug_assert_eq!(cols.len(), m);
        if m == 0 {
            return Vec::new();
        }

        // Active submatrix as sparse rows in **original-row** coordinates (rows stay original
        // throughout, mirroring `factorize_with`), live columns only.
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        for j in 0..m {
            cols.column(j, &mut |i, v| {
                if v != 0.0 {
                    rows[i].push((j, v));
                }
            });
        }
        let mut row_live = vec![true; m];
        let mut col_live = vec![true; m];
        // Per-column largest live magnitude, for the relative admissibility test `|a| ≥ τ·max[j]`.
        let mut col_max = vec![0.0f64; m];
        for row in &rows {
            for &(j, v) in row {
                col_max[j] = col_max[j].max(v.abs());
            }
        }
        let mut dense = vec![0.0f64; m];
        // Rows that go empty during elimination — they have no pivot, so they are **missing rows** the
        // rank completion must fill with a logical. Tracked explicitly (NOT via leftover `row_live`):
        // a dropped row leaves `row_live=false`, so without this it would silently fall out of the
        // missing set and desync the column/row pairing (the iter-12605 cardinality mismatch).
        let mut missing_rows: Vec<usize> = Vec::new();

        for _ in 0..m {
            // --- pick a pivot: exact minimum-degree (Markowitz) over the live submatrix ---
            // (score, row, col, value) under the pinned `(score, row, col)` tie-break, matching the
            // factorization's exact order so the dependent set is the one a full exact factor exposes.
            // A live row that has gone empty has no pivot — record it as a missing row and drop it from
            // the active set; its column counterpart stays `col_live` as a redundant position.
            let mut empty_row: Option<usize> = None;
            for (i, row) in rows.iter().enumerate() {
                if row_live[i] && row.is_empty() {
                    empty_row = Some(i);
                    break;
                }
            }
            if let Some(i) = empty_row {
                missing_rows.push(i);
                row_live[i] = false;
                continue;
            }

            let mut best: Option<(usize, usize, usize, f64)> = None;
            for (i, row) in rows.iter().enumerate() {
                if !row_live[i] {
                    continue;
                }
                let rc = row.len() - 1;
                for &(j, v) in row {
                    if !col_live[j] || !admissible(v, col_max[j]) {
                        continue;
                    }
                    let cc = rows
                        .iter()
                        .zip(&row_live)
                        .filter(|&(r, &live)| live && r.iter().any(|&(c, _)| c == j))
                        .count();
                    let score = rc * cc.saturating_sub(1);
                    if best.is_none_or(|(bs, bi, bj, _)| (score, i, j) < (bs, bi, bj)) {
                        best = Some((score, i, j, v));
                    }
                }
            }

            let pivot = best.or_else(|| {
                // No admissible entry anywhere — relax to the largest live magnitude (pure partial
                // pivoting), exactly as `factorize_with`'s fallback does, so an ill-conditioned but
                // full-rank submatrix is not wrongly flagged dependent.
                let mut fb: Option<(usize, usize, usize, f64)> = None;
                let mut fb_mag = ZERO_PIVOT;
                for (i, row) in rows.iter().enumerate() {
                    if !row_live[i] {
                        continue;
                    }
                    for &(j, v) in row {
                        if col_live[j] && v.abs() > fb_mag {
                            fb_mag = v.abs();
                            fb = Some((0, i, j, v));
                        }
                    }
                }
                fb
            });

            let Some((_, pr, pc, pval)) = pivot else {
                // No nonzero pivot among the remaining live rows/columns: they are all redundant.
                // Leave them flagged live — the post-loop pairing reads the leftover sets directly.
                break;
            };

            // --- eliminate the pivot column from the other live rows (dense spread of the U row) ---
            for &(j, v) in &rows[pr] {
                if j != pc {
                    dense[j] = v;
                }
            }
            for i in 0..m {
                if !row_live[i] || i == pr {
                    continue;
                }
                let Some(&(_, a_ipc)) = rows[i].iter().find(|&&(c, _)| c == pc) else {
                    continue;
                };
                let mult = a_ipc / pval;
                let mut new_row: Vec<(usize, f64)> = Vec::with_capacity(rows[i].len());
                for &(j, v) in &rows[i] {
                    if j == pc {
                        continue;
                    }
                    let nv = if dense[j] != 0.0 {
                        v - mult * dense[j]
                    } else {
                        v
                    };
                    if nv != 0.0 {
                        new_row.push((j, nv));
                    }
                }
                for &(j, _) in &rows[pr] {
                    if j != pc && !rows[i].iter().any(|&(c, _)| c == j) {
                        let nv = -mult * dense[j];
                        if nv != 0.0 {
                            new_row.push((j, nv));
                        }
                    }
                }
                rows[i] = new_row;
            }
            for &(j, _) in &rows[pr] {
                dense[j] = 0.0;
            }

            // Commit: the pivot row and column leave the active submatrix.
            row_live[pr] = false;
            col_live[pc] = false;
            rows[pr].clear();
            // Repair the live max of every still-live column (its entries changed under elimination).
            for j in 0..m {
                if col_live[j] {
                    let mut mx = 0.0f64;
                    for (i, row) in rows.iter().enumerate() {
                        if row_live[i]
                            && let Some(&(_, v)) = row.iter().find(|&&(c, _)| c == j)
                        {
                            mx = mx.max(v.abs());
                        }
                    }
                    col_max[j] = mx;
                }
            }
        }

        // Pair the leftover redundant **columns** (basis positions never pivoted) with the leftover
        // missing **rows** (never pivoted), both ascending. Each successful pivot consumed one of each,
        // so the two leftover sets have equal size `k` (the rank deficiency); the i-th redundant column
        // is repaired by the logical of the i-th missing row. The pairing order is arbitrary but
        // deterministic — any bijection completes the rank (a logical `−e_row` is independent of every
        // surviving column at `row`), and ascending/ascending is stable across runs.
        let redundant_cols: Vec<usize> = (0..m).filter(|&j| col_live[j]).collect();
        // The full missing set = rows dropped empty mid-elimination (`missing_rows`) plus any rows
        // still live at the "no pivot anywhere" break. Sort for a stable ascending pairing.
        missing_rows.extend((0..m).filter(|&i| row_live[i]));
        missing_rows.sort_unstable();
        debug_assert_eq!(
            redundant_cols.len(),
            missing_rows.len(),
            "rank-completion needs one redundant column per missing row"
        );
        redundant_cols.into_iter().zip(missing_rows).collect()
    }
}

impl Basis for SparseLu {
    fn refactorize(&mut self, cols: &dyn BasisColumns) -> bool {
        // #322 exact-retry: factor with the configured Markowitz search; if a **capped** search reports
        // singular, retry once with **exact** search before believing it — a false singular from the
        // cap's worse pivot order (fill/cancellation to numerical zero) factors fine under exact (the
        // basis has full rank). Exact mode singular is a genuine singular basis (no retry).
        if self.factorize_with(cols, self.search_limit) {
            return true;
        }
        if self.search_limit.is_some() {
            self.exact_retries += 1;
            return self.factorize_with(cols, None);
        }
        false
    }

    fn dependent_pivots(&self, cols: &dyn BasisColumns) -> Vec<(usize, usize)> {
        self.dependent_pivots_impl(cols)
    }

    fn ftran(&self, rhs: &[f64], out: &mut [f64]) {
        debug_assert!(self.factorized, "FTRAN against an unfactorized basis");
        // The FT row etas live *inside* the step-space LU solve (`B = Pᵀ L R U`), so the LU pass is
        // the whole of FTRAN.
        self.lu_ftran(rhs, out);
    }

    fn btran(&self, rhs: &[f64], out: &mut [f64]) {
        debug_assert!(self.factorized, "BTRAN against an unfactorized basis");
        // `(B⁻¹)ᵀ = Pᵀ L⁻ᵀ R⁻ᵀ U⁻ᵀ` — the FT row etas are applied inside the transposed LU solve.
        self.lu_btran(rhs, out);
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
        // The sparse path is FT-aware (#164): the LU reachability solve gathers through `u_perm`
        // and applies the row etas in the same order as the dense path, so an active eta chain no
        // longer forces the dense fallback (it used to — ~99.7% of Devex pivot-row BTRANs ran
        // dense). Chained solves are additionally gated on the *result*-density estimator: a long
        // chain can blow a 1-nnz RHS up to a dense result, where reachability + sorting cost more
        // than the dense sweep (measured ×1.32 SGM ungated).
        let predicted_dense =
            !self.ft_etas.is_empty() && self.ftran_density.get() > super::K_HYPER_FTRAN;
        if predicted_dense || !rhs.is_sparse(super::K_HYPER_FTRAN) {
            // Dense fallback. `self.ftran` borrows `self.work` internally, so the output goes to the
            // independent `sparse_work` scratch, then the support is read out.
            let mut dense_out = self.sparse_work.borrow_mut();
            self.ftran(&rhs.values, &mut dense_out);
            out.scatter_from_dense(&dense_out);
            Self::observe_density(&self.ftran_density, out.index.len(), m);
            #[cfg(feature = "ftran-profile")]
            self.ftran_profile
                .borrow_mut()
                .record(out.index.len(), m, true, super::K_HYPER_FTRAN);
            return;
        }
        self.sparse_ftran_hits.set(self.sparse_ftran_hits.get() + 1);

        // --- sparse path: solve the LU part by reachability, then apply the eta file sparsely. ---
        // Use `out.values` as the step-indexed work buffer (empty/zero on entry after `clear`). Seed
        // it with the RHS in step space: y[row_step[r]] = rhs[r]. The seed list and the returned
        // support are reused scratch (`step_seeds_buf`/`step_support_buf`) — no per-call allocation
        // in the m-BTRAN DSE-recompute storm.
        let mut step_seeds = self.step_seeds_buf.borrow_mut();
        step_seeds.clear();
        // #678 τ-share sizing: time the original→step seed scatter — the τ-FTRAN half of the prize.
        #[cfg(feature = "ftran-profile")]
        let seed_t0 = std::time::Instant::now();
        for &r in &rhs.index {
            let r = r as usize;
            let step = self.row_step[r];
            out.values[step] = rhs.values[r];
            step_seeds.push(step);
        }
        #[cfg(feature = "ftran-profile")]
        self.tau_share_nanos
            .set(self.tau_share_nanos.get() + seed_t0.elapsed().as_nanos() as u64);
        let mut step_support = self.step_support_buf.borrow_mut();
        self.lu_ftran_sparse(&mut out.values, &step_seeds, &mut step_support);

        // Scatter the step-indexed solution to original column indices via the `sparse_work` buffer,
        // then move it into the dual-form `out` (whose `values` we first zero over the step support).
        let mut work = self.sparse_work.borrow_mut();
        for &k in step_support.iter() {
            work[self.piv_col[k]] = out.values[k];
            out.values[k] = 0.0;
        }
        debug_assert!(out.index.is_empty());
        for &k in step_support.iter() {
            let col = self.piv_col[k];
            out.push(col, work[col]);
            work[col] = 0.0;
        }
        drop(work);
        Self::observe_density(&self.ftran_density, step_support.len(), m);
        #[cfg(feature = "ftran-profile")]
        self.ftran_profile
            .borrow_mut()
            .record(step_support.len(), m, false, super::K_HYPER_FTRAN);
    }

    fn btran_sparse(&self, rhs: &super::SparseVec, out: &mut super::SparseVec) {
        debug_assert!(self.factorized, "BTRAN against an unfactorized basis");
        out.clear();
        let m = self.m;
        if m == 0 {
            return;
        }
        // The sparse path is FT-aware (#164) — see `ftran_sparse`, including the result-density
        // gate on chained solves.
        //
        // Routing: by default the fixed `K_HYPER_BTRAN` density threshold (the shipped carry), whose
        // FT-chain guard (`predicted_dense` once an eta file is active) blanket-forces dense for a
        // whole eta-chain stretch — including the near-empty unit-`e_p` DSE-validation BTRANs riding
        // alongside the genuinely-dense pricing calls (the #430 misroute, greenbea 25.3% of all BTRANs).
        //
        // With the #430 STEP-2 routing enabled (`btran_cost_model`, default off, math-gated — see
        // `btran_route_dense`), a SURGICAL override reroutes ONLY the near-empty class: a 1-nnz seed
        // takes the sparse reachability path even mid-chain, no matter how high the dense calls dragged
        // the EWMA. Every other call keeps the carry's exact routing — the first STEP-2 cut replaced
        // the carry decision wholesale with a per-call input-nnz cost model and regressed 25fv47 1.37×
        // wall (its dense BTRANs have modest input nnz but ~70%-dense results; the EWMA routes them
        // dense correctly, the cost model wrongly routed them sparse). The sparse FT-aware path is
        // already live + validated for low-density chained calls; STEP-2 only widens it to the
        // near-empty seeds (math sign-off #430: BTRAN reaches over `l_col_adj` + `u_rows` + the eta
        // walk, none stale through an FT update, so support stays matched mid-chain; the residual is
        // benign `‖ρ‖²` reassociation, gated by the PROVE 1e-9 equivalence canary + the all-9-Optimal
        // verdict).
        let predicted_dense =
            !self.ft_etas.is_empty() && self.btran_density.get() > super::K_HYPER_BTRAN;
        let carry_dense = predicted_dense || !rhs.is_sparse(super::K_HYPER_BTRAN);
        let route_dense = if self.btran_cost_model.get() {
            // #430 STEP-2: override the carry decision ONLY for the near-empty unit-`e_p` class (route
            // it sparse even mid-chain); everything else keeps the carry's exact routing.
            btran_route_dense(rhs.index.len(), carry_dense, m)
        } else {
            carry_dense
        };
        if route_dense {
            let mut dense_out = self.sparse_work.borrow_mut();
            self.btran(&rhs.values, &mut dense_out);
            out.scatter_from_dense(&dense_out);
            Self::observe_density(&self.btran_density, out.index.len(), m);
            #[cfg(feature = "btran-profile")]
            self.btran_profile
                .borrow_mut()
                .record(out.index.len(), m, true, super::K_HYPER_BTRAN);
            return;
        }
        self.sparse_btran_hits.set(self.sparse_btran_hits.get() + 1);

        // --- sparse path: the LU-transpose solve by reachability (FT-aware: the row etas and the
        // `u_perm` scatter run inside, in dense-path order). Seed it in step space (using
        // `out.values`): s[col_step[c]] = rhs[c]. The seed list and the returned support are reused
        // scratch (`step_seeds_buf`/`step_support_buf`) — no per-call allocation in the m-BTRAN DSE
        // weight-recompute storm (`recompute_dse_weights` → `btran_leaving_row` ×m). ---
        let mut step_seeds = self.step_seeds_buf.borrow_mut();
        step_seeds.clear();
        for &c in &rhs.index {
            let c = c as usize;
            let step = self.col_step[c];
            out.values[step] = rhs.values[c];
            step_seeds.push(step);
        }
        let mut step_support = self.step_support_buf.borrow_mut();
        self.lu_btran_sparse(&mut out.values, &step_seeds, &mut step_support);

        // Scatter step-indexed solution back to original row indices (y = Pᵀ w) via `sparse_work`.
        // #678 τ-share sizing: time the step→original un-permute — the BTRAN half of the prize (the
        // FTRAN would consume this step-space `out` directly under a share, skipping this round trip).
        #[cfg(feature = "ftran-profile")]
        let unperm_t0 = std::time::Instant::now();
        let mut work = self.sparse_work.borrow_mut();
        for &k in step_support.iter() {
            work[self.piv_row[k]] = out.values[k];
            out.values[k] = 0.0;
        }
        debug_assert!(out.index.is_empty());
        for &k in step_support.iter() {
            let row = self.piv_row[k];
            out.push(row, work[row]);
            work[row] = 0.0;
        }
        drop(work);
        #[cfg(feature = "ftran-profile")]
        self.tau_share_nanos
            .set(self.tau_share_nanos.get() + unperm_t0.elapsed().as_nanos() as u64);
        Self::observe_density(&self.btran_density, step_support.len(), m);
        #[cfg(feature = "btran-profile")]
        self.btran_profile
            .borrow_mut()
            .record(step_support.len(), m, false, super::K_HYPER_BTRAN);

        // #430 STEP-2 PROVE canary (debug-assertions only). The cost model reroutes near-empty seeds
        // onto the sparse path even mid-chain (where the carry forced dense), so under PROVE we verify
        // every such rerouted call against the dense oracle live in the solve — the same support +
        // 1e-9 scale-relative contract as `tests/sparse_equivalence.rs`, but fired on the actual hard
        // tier under a long eta chain (the conditioning canary math's #430 sign-off asked for). The
        // shipped release path is untouched: gated on `debug_assertions` AND `btran_cost_model`.
        #[cfg(debug_assertions)]
        if self.btran_cost_model.get() {
            self.assert_sparse_btran_matches_dense(rhs, out, m);
        }
    }

    fn update(&mut self, leaving: usize, ftran_col: &[f64], entering_col: &[(usize, f64)]) -> bool {
        if ftran_col[leaving].abs() <= ZERO_PIVOT {
            return false;
        }
        // #575: time the whole `ft_update` (one per non-refactorize pivot) — the denominator for the
        // per-pivot alloc share `ft_alloc_nanos / ft_update_nanos`.
        #[cfg(feature = "ftran-profile")]
        let u_t0 = std::time::Instant::now();
        let ok = self.ft_update(leaving, entering_col);
        #[cfg(feature = "ftran-profile")]
        self.ft_update_nanos
            .set(self.ft_update_nanos.get() + u_t0.elapsed().as_nanos() as u64);
        ok
    }

    fn needs_refactorize(&self) -> bool {
        self.ft_etas.len() >= self.eta_budget
    }

    fn eta_count(&self) -> usize {
        self.ft_etas.len()
    }

    fn eta_budget(&self) -> usize {
        self.eta_budget
    }

    fn base_lu_nnz(&self) -> usize {
        SparseLu::base_lu_nnz(self)
    }

    fn set_u_back_colscatter(&mut self, on: bool) {
        self.u_back_colscatter = on;
    }
}

#[cfg(test)]
mod btran_cost_model_tests {
    //! #430 STEP-2 — unit tests for the surgical BTRAN routing override [`btran_route_dense`]. The
    //! contract: a **near-empty** input (`rhs_nnz ≤ K_NEAR_EMPTY_BTRAN`, the unit-`e_p` class the carry
    //! blanket-forces dense) is rerouted SPARSE unconditionally; **every other call defers to the
    //! carry's decision** (`carry_dense`) so the genuinely-dense regime — `25fv47`'s ~70%-dense BTRANs
    //! — stays on its correct dense routing. The crux test is
    //! `near_empty_seed_routes_sparse_regardless_of_carry`: the misrouted seed flips to sparse even
    //! when the carry says dense; `dense_call_defers_to_carry` is its guard — a non-near-empty call is
    //! routed exactly as the carry would.
    use super::{K_NEAR_EMPTY_BTRAN, btran_route_dense};

    #[test]
    fn empty_basis_routes_dense() {
        // m == 0: nothing to solve, the dense branch returns immediately. Never index an empty LU.
        assert!(btran_route_dense(0, false, 0));
    }

    #[test]
    fn near_empty_seed_routes_sparse_regardless_of_carry() {
        // THE STEP-2 FIX: a near-empty unit-`e_p` seed (rhs_nnz = K_NEAR_EMPTY_BTRAN) takes the SPARSE
        // path even when the carry would route it DENSE (the FT-chain blanket-force the #430 profile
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
mod uleg_diagonal_layout_tests {
    //! **#626 — the separated-diagonal U-leg layout invariant guard (the in-crate structural net).**
    //!
    //! #626 makes the dense + sparse U-solve back-loops **branchless** by storing U's diagonal pivot
    //! **separately** from the off-diagonal entries: `diag[k]` holds the pivot at step `k`, and
    //! `u_rows[k]` is the **strictly off-diagonal** part of U's row `k` (no `step == k` entry). The
    //! loops then drop the per-element `if step != k` test that previously loaded-then-skipped the
    //! diagonal every row of every solve (perf #620: the U-leg is 3–4× the L-leg despite ≤ nnz —
    //! structural, not arithmetic).
    //!
    //! The change is **bit-identical** because the diagonal lived **redundantly** in both `diag[k]`
    //! and `u_rows[k]` before, and every consumer already skipped the `u_rows` copy. Removing it from
    //! `u_rows` therefore changes no arithmetic — *provided* the invariant actually holds at the
    //! layout level. The producers (refactorize `push_row`, `ft_update`'s bump `replace_row`) and the
    //! one consumer that read the diagonal back **out** of `u_rows` (`ft_update`'s diag recovery) all
    //! had to change together; a slip in any one is a **silent corruption** an end-to-end same-optimum
    //! test cannot see — the result is still a valid basis solve, just on a path the optimum hides
    //! (REQ-CORRECT-05).
    //!
    //! **Why this can't be an integration test.** The invariant is about the *intermediate storage
    //! layout* of the private `u_rows` / `diag` fields, not the solve output. The companion
    //! integration guard (`tests/uleg_diagonal_structure.rs`) cross-checks the **values** the dense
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
    /// harnesses use, so fixtures are reproducible run to run (REQ-CORRECT-05: we assert on the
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
            let (ix, vx) = lu.u_rows.row(k);
            for (&step, &val) in ix.iter().zip(vx) {
                assert_ne!(
                    step as usize, k,
                    "{what}: u_rows[{k}] contains its own diagonal entry (step == {k}, val = {val:e}) \
                     — #626 requires u_rows to be STRICTLY OFF-DIAGONAL. The diagonal must live in \
                     diag[{k}] ONLY. A producer (refactorize push_row / ft_update bump replace_row) \
                     left the pivot in the stored row; the branchless U-solve loops then double-count \
                     it (no `step != k` skip), a silent valid-but-wrong solve the optimum hides \
                     (REQ-CORRECT-05)."
                );
                offdiag_nnz += 1;
            }
        }
        offdiag_nnz
    }

    /// **#626 layout invariant — fresh refactorize.** Over many random well-conditioned bases, the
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

    /// **#626 layout invariant — held through an FT chain.** The invariant must survive Forrest–Tomlin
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
