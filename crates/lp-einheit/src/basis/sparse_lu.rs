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

    /// Whether the LU arrays hold a complete factorization. `false` before the first refactorize
    /// or after one failed (a singular basis), so the solves never index a partial factorization.
    factorized: bool,

    // --- product-form update file (since last refactorize) ---
    etas: Vec<Eta>,
    /// Eta-file budget: refactorize once the file reaches this many updates. Bounding the eta chain
    /// keeps FTRAN/BTRAN accurate — drift in the chain misleads the ratio test and can drive the
    /// basis numerically singular (basis-factorization, lp-numerics).
    eta_budget: usize,

    // --- scratch buffers, reused across solves to avoid hot-path allocation ---
    /// Dense work vector for the triangular solves, length `m`.
    work: std::cell::RefCell<Vec<f64>>,
    /// Dense scratch for BTRAN's eta pre-pass, length `m`; reused so BTRAN never allocates.
    btran_tmp: std::cell::RefCell<Vec<f64>>,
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
            factorized: false,
            etas: Vec::new(),
            eta_budget: k.max(1),
            work: std::cell::RefCell::new(vec![0.0; m]),
            btran_tmp: std::cell::RefCell::new(vec![0.0; m]),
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
}

impl Basis for SparseLu {
    fn refactorize(&mut self, cols: &dyn BasisColumns) -> bool {
        let m = self.m;
        debug_assert_eq!(cols.len(), m);
        self.factorized = false;
        self.etas.clear();
        self.piv_row.clear();
        self.piv_col.clear();
        self.l_cols.clear();
        self.u_rows.clear();
        self.diag.clear();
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

        // Per-column live nonzero count and largest magnitude, **recomputed fresh from the live
        // rows each step**. Recomputing (rather than incrementally maintaining) keeps the Markowitz
        // score and the threshold-stability max exact — a stale max could otherwise reject every
        // entry of a column and spuriously flag a nonsingular basis as singular. O(nnz) per step is
        // acceptable for Phase-1 correctness; the hot-path layout pass tightens it later.
        let mut col_cnt = vec![0usize; m];
        let mut col_max = vec![0.0f64; m];

        // Dense scratch for spreading the pivot row during elimination.
        let mut dense = vec![0.0; m];
        // Per-column "is this column present in the row being eliminated" scratch, cleared each row.
        let mut in_row = vec![false; m];

        for step in 0..m {
            // Refresh the live column statistics from the current rows.
            col_cnt.iter_mut().for_each(|c| *c = 0);
            col_max.iter_mut().for_each(|c| *c = 0.0);
            for (i, row) in rows.iter().enumerate() {
                if !row_live[i] {
                    continue;
                }
                for &(j, v) in row {
                    col_cnt[j] += 1;
                    col_max[j] = col_max[j].max(v.abs());
                }
            }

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
                    if mag < PIVOT_THRESHOLD * col_max[j] {
                        continue; // fails the relative stability threshold
                    }
                    // Markowitz fill estimate. `col_cnt[j] ≥ 1` here (it counts this very entry,
                    // recomputed from the live rows each step), but use saturating math so a future
                    // change can never silently wrap to a garbage score in release.
                    let score = ri.saturating_sub(1) * col_cnt[j].saturating_sub(1);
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
            // drive the elimination.
            let u_row: Vec<(usize, f64)> = rows[pr].clone();
            let mut touched: Vec<usize> = Vec::with_capacity(u_row.len());
            for &(j, v) in &u_row {
                if j != pc {
                    dense[j] = v;
                    touched.push(j);
                }
            }

            // --- eliminate column pc from every other live row that has it ---
            let mut l_col: Vec<(usize, f64)> = Vec::new();
            for i in 0..m {
                if !row_live[i] || i == pr {
                    continue;
                }
                // Does row i have column pc? (rows hold live columns; pc is still live here.)
                let Some(a_ipc) = rows[i].iter().find(|(c, _)| *c == pc).map(|&(_, v)| v) else {
                    continue;
                };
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
                let mut new_row: Vec<(usize, f64)> =
                    Vec::with_capacity(rows[i].len() + touched.len());
                for &(j, v) in &rows[i] {
                    if j == pc {
                        continue; // eliminated to zero
                    }
                    in_row[j] = true;
                    let nv = if dense[j] != 0.0 {
                        v - mult * dense[j]
                    } else {
                        v
                    };
                    if nv != 0.0 {
                        new_row.push((j, nv));
                    }
                }
                // Fill: pivot-row columns the row lacked.
                for &j in &touched {
                    if !in_row[j] {
                        let nv = -mult * dense[j];
                        if nv != 0.0 {
                            new_row.push((j, nv));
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

    fn update(&mut self, leaving: usize, ftran_col: &[f64]) -> bool {
        let pivot = ftran_col[leaving];
        if pivot.abs() <= ZERO_PIVOT {
            return false;
        }
        // Store the eta sparsely (skip structural zeros). Keep the pivot entry too.
        let col: Vec<(usize, f64)> = ftran_col
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0.0)
            .map(|(i, &v)| (i, v))
            .collect();
        self.etas.push(Eta {
            row: leaving,
            col,
            inv_pivot: 1.0 / pivot,
        });
        true
    }

    fn needs_refactorize(&self) -> bool {
        self.etas.len() >= self.eta_budget
    }

    fn eta_count(&self) -> usize {
        self.etas.len()
    }
}
