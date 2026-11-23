//! The **normal equations** `(A Θ Aᵀ + δI) Δy = r` of an interior-point step: the pattern is
//! analyzed once, and each iteration assembles the new values and refactors.
//!
//! **Dense columns.** A column with many nonzeros turns `A Θ Aᵀ` into a dense block, and a
//! handful of them can make the Cholesky factor of an otherwise sparse problem dense. Those
//! columns `K` are split off: the sparse part `M_s = A_S Θ_S A_Sᵀ` is factored, and the solve
//! applies the rank-`|K|` remainder by the Sherman–Morrison–Woodbury formula through a small dense
//! Schur complement `Θ_K⁻¹ + A_Kᵀ M_s⁻¹ A_K`. Which columns count as dense is decided by a cost
//! model over the symbolic factorizations of a few candidate splits. A row the sparse part leaves
//! nearly empty is regularized in proportion to what the dense columns put on its diagonal; the
//! iterative refinement the caller runs against the true matrix removes that perturbation.

use super::amd::amd_order;
use super::cholesky::{Numeric, Symbolic};
use super::form::IpmForm;
use crate::lp::unchecked::IndexUnchecked;

/// Columns no longer than this are never split off.
const DENSE_MIN_LEN: usize = 16;
/// Split candidates whose sparse part's `Σ nnz_j²` exceeds this are not analyzed.
const MAX_PATTERN_WORK: usize = 50_000_000;
/// The most dense columns, and the most `m · |K|` storage, a split may take.
const MAX_DENSE: usize = 2000;
const MAX_DENSE_STORAGE: usize = 30_000_000;
/// Regularization of a row by this fraction of the dense columns' contribution to its diagonal.
const DENSE_ROW_REG: f64 = 1e-8;

/// The normal-equations matrix of one [`IpmForm`], its factorization, and the assembly workspace.
#[derive(Debug, Clone)]
pub(crate) struct NormalEquations {
    m: usize,
    /// `A` row-wise over the sparse columns: for row `i`, the columns
    /// `csr_col[csr_ptr[i]..csr_ptr[i + 1]]`, with `csr_val` the entry and `csr_pos` the entry's
    /// position in the column's CSC storage.
    csr_ptr: Vec<usize>,
    csr_col: Vec<usize>,
    csr_val: Vec<f64>,
    csr_pos: Vec<usize>,
    /// The lower pattern of `A_S A_Sᵀ` (diagonal always present), column `i` holding rows `k ≥ i`.
    m_ptr: Vec<usize>,
    m_row: Vec<usize>,
    m_val: Vec<f64>,
    sym: Symbolic,
    num: Numeric,
    work: Vec<f64>,
    /// The dense columns' contribution to each diagonal entry, `Σ_K a_ik² θ_k`.
    dense_diag: Vec<f64>,
    /// The dense columns split off (empty when none are).
    dense: Vec<usize>,
    /// `W = M_s⁻¹ A_K`, column-major `m × |K|`.
    w: Vec<f64>,
    /// The Cholesky factor of the Schur complement `Θ_K⁻¹ + A_Kᵀ W`, column-major `|K| × |K|`.
    schur: Vec<f64>,
    tk: Vec<f64>,
}

/// The analysis of the best split, before its factor is allocated.
pub(crate) struct NormalPlan {
    split: Split,
}

impl NormalPlan {
    /// The modeled per-iteration cost of the split.
    pub(crate) fn cost(&self) -> f64 {
        self.split.cost
    }
}

/// One candidate split: the dense columns and the sparse part's analysis.
struct Split {
    dense: Vec<usize>,
    is_dense: Vec<bool>,
    m_ptr: Vec<usize>,
    m_row: Vec<usize>,
    sym: Symbolic,
    cost: f64,
}

impl NormalEquations {
    /// Analyze the normal equations of `form` (see [`NormalEquations::plan`]) and build them, or
    /// `None` when no split fits `budget` or the best one's modeled cost exceeds `cost_cap`. Only
    /// a split that is kept allocates its factor: a losing split's factor can be far larger than
    /// the system that wins (support10: 1.6·10⁹ entries, where the augmented system's factor has
    /// 1.6·10⁷).
    pub(crate) fn new(form: &IpmForm, budget: f64, cost_cap: f64) -> Option<Self> {
        let plan = Self::plan(form, budget)?;
        (plan.cost() <= cost_cap).then(|| Self::from_plan(form, plan))
    }

    /// Analyze the normal equations of `form`, splitting off dense columns where that pays, and
    /// keep the best split's analysis without allocating its factor. A split whose pattern bound
    /// (`½ Σ nnz_j²` over its sparse columns) exceeds `budget` is not analyzed; `None` when no
    /// split fits.
    pub(crate) fn plan(form: &IpmForm, budget: f64) -> Option<NormalPlan> {
        let m = form.m;
        let n = form.n;
        let len: Vec<usize> = (0..n).map(|j| form.a_ptr[j + 1] - form.a_ptr[j]).collect();
        // Candidate splits: no split, then the k longest columns for k = 1, 2, 4, … while they are
        // long enough to matter.
        let mut by_len: Vec<usize> = (0..n).collect();
        by_len.sort_unstable_by(|&a, &b| len[b].cmp(&len[a]).then(a.cmp(&b)));
        let total_sq: usize = len.iter().map(|&l| l * l).sum();
        let mut candidates: Vec<usize> = vec![0];
        let mut k = 1usize;
        while k <= n.min(MAX_DENSE) && k * m <= MAX_DENSE_STORAGE {
            if len[by_len[k - 1]] <= DENSE_MIN_LEN {
                break;
            }
            candidates.push(k);
            k *= 2;
        }
        // Also the split at the natural break: every column longer than ten times the median.
        if n > 0 {
            let median = len[by_len[n / 2]].max(1);
            let natural = by_len
                .iter()
                .take_while(|&&j| len[j] > 10 * median.max(DENSE_MIN_LEN))
                .count();
            if natural > 0
                && natural <= MAX_DENSE
                && natural * m <= MAX_DENSE_STORAGE
                && !candidates.contains(&natural)
            {
                candidates.push(natural);
            }
        }
        let mut best: Option<Split> = None;
        let mut removed_sq = 0usize;
        let mut taken = 0usize;
        candidates.sort_unstable();
        for &k in &candidates {
            while taken < k {
                removed_sq += len[by_len[taken]] * len[by_len[taken]];
                taken += 1;
            }
            let pattern_work = total_sq - removed_sq;
            #[allow(clippy::cast_precision_loss)]
            if pattern_work > MAX_PATTERN_WORK || 0.5 * pattern_work as f64 > budget {
                continue;
            }
            let mut is_dense = vec![false; n];
            for &j in &by_len[..k] {
                is_dense[j] = true;
            }
            // A row only dense columns touch would leave the sparse part a bare regularization on
            // that row, and the Woodbury correction would then subtract two huge, nearly equal
            // quantities; such a split is not taken.
            if k > 0 && !rows_covered(form, &is_dense) {
                continue;
            }
            #[cfg(feature = "ipm-trace")]
            let t0 = std::time::Instant::now();
            let split = analyze(form, &by_len[..k], is_dense);
            #[cfg(feature = "ipm-trace")]
            eprintln!(
                "ipm-trace: split k={k} analyzed in {:.3}s",
                t0.elapsed().as_secs_f64()
            );
            #[cfg(feature = "ipm-trace")]
            eprintln!(
                "ipm-trace: split k={k} pattern={} L={} flops={:.3e} cost={:.3e}",
                split.m_row.len(),
                split.sym.l_nnz(),
                split.sym.flops(),
                split.cost
            );
            if best.as_ref().is_none_or(|b| split.cost < b.cost) {
                best = Some(split);
            }
        }
        best.map(|split| NormalPlan { split })
    }

    /// The system `plan` describes, its factor allocated.
    pub(crate) fn from_plan(form: &IpmForm, plan: NormalPlan) -> Self {
        let split = plan.split;
        let m = form.m;
        let (csr_ptr, csr_col, csr_val, csr_pos) = row_wise(form, &split.is_dense);
        let kd = split.dense.len();
        let num = Numeric::new(&split.sym);
        Self {
            m,
            csr_ptr,
            csr_col,
            csr_val,
            csr_pos,
            m_val: vec![0.0; split.m_row.len()],
            m_ptr: split.m_ptr,
            m_row: split.m_row,
            sym: split.sym,
            num,
            work: vec![0.0; m],
            dense_diag: vec![0.0; m],
            w: vec![0.0; m * kd],
            schur: vec![0.0; kd * kd],
            tk: vec![0.0; kd],
            dense: split.dense,
        }
    }

    /// Nonzeros of the Cholesky factor.
    pub(crate) fn factor_nnz(&self) -> usize {
        self.sym.l_nnz()
    }

    /// Floating-point operations of one factorization.
    pub(crate) fn factor_flops(&self) -> f64 {
        self.sym.flops()
    }

    /// Nonzeros of the lower triangle of the factored matrix.
    pub(crate) fn matrix_nnz(&self) -> usize {
        self.m_row.len()
    }

    /// Columns split off as dense.
    pub(crate) fn dense_columns(&self) -> usize {
        self.dense.len()
    }

    /// Pivots the last factorization replaced.
    pub(crate) fn replaced_pivots(&self) -> usize {
        self.num.replaced_pivots()
    }

    /// Whether the system refused memory for the factor ([`Numeric::refused`]).
    pub(crate) fn refused(&self) -> bool {
        self.num.refused()
    }

    /// Assemble `A Θ Aᵀ + δ I` and factor it.
    pub(crate) fn factorize(&mut self, form: &IpmForm, theta: &[f64], delta: f64, pivot_tol: f64) {
        // The dense columns' diagonal contribution, for the regularization of rows they dominate.
        let dd = &mut self.dense_diag;
        dd.fill(0.0);
        for &j in &self.dense {
            let t = theta[j];
            for k in form.a_ptr[j]..form.a_ptr[j + 1] {
                let a = form.a_val[k];
                dd[form.a_row[k]] += a * a * t;
            }
        }
        let w = &mut self.work;
        for i in 0..self.m {
            for q in self.csr_ptr.iget(i)..self.csr_ptr.iget(i + 1) {
                let j = self.csr_col.iget(q);
                let t = self.csr_val.iget(q) * theta.iget(j);
                if t == 0.0 {
                    continue;
                }
                for k in self.csr_pos.iget(q)..form.a_ptr.iget(j + 1) {
                    *w.iget_mut(form.a_row.iget(k)) += t * form.a_val.iget(k);
                }
            }
            for q in self.m_ptr.iget(i)..self.m_ptr.iget(i + 1) {
                let r = self.m_row.iget(q);
                self.m_val.iset(q, w.iget(r));
                w.iset(r, 0.0);
            }
            // The diagonal is the column's first entry.
            let reg = delta + DENSE_ROW_REG * self.dense_diag.iget(i);
            *self.m_val.iget_mut(self.m_ptr.iget(i)) += reg;
        }
        self.num.factorize(&self.sym, &self.m_val, pivot_tol);
        if self.dense.is_empty() {
            return;
        }
        // W = M_s⁻¹ A_K, then the Schur complement Θ_K⁻¹ + A_Kᵀ W and its Cholesky factor.
        let (m, kd) = (self.m, self.dense.len());
        self.w.fill(0.0);
        for (c, &j) in self.dense.iter().enumerate() {
            let col = &mut self.w[c * m..(c + 1) * m];
            for k in form.a_ptr[j]..form.a_ptr[j + 1] {
                col[form.a_row[k]] = form.a_val[k];
            }
            self.num.solve(&self.sym, col);
        }
        for (c, &j) in self.dense.iter().enumerate() {
            for (r, &jr) in self.dense.iter().enumerate().skip(c) {
                let wc = &self.w[c * m..(c + 1) * m];
                let mut s = 0.0;
                for k in form.a_ptr[jr]..form.a_ptr[jr + 1] {
                    s += form.a_val[k] * wc[form.a_row[k]];
                }
                self.schur[c * kd + r] = s;
            }
            self.schur[c * kd + c] += 1.0 / theta[j].max(f64::MIN_POSITIVE);
        }
        dense_cholesky(&mut self.schur, kd);
    }

    /// Solve `(A Θ Aᵀ + δI) x = rhs` in place with the last factorization.
    pub(crate) fn solve(&mut self, form: &IpmForm, rhs: &mut [f64]) {
        self.num.solve(&self.sym, rhs);
        if self.dense.is_empty() {
            return;
        }
        // x = x₀ − W S⁻¹ A_Kᵀ x₀.
        let (m, kd) = (self.m, self.dense.len());
        for (c, &j) in self.dense.iter().enumerate() {
            let mut s = 0.0;
            for k in form.a_ptr[j]..form.a_ptr[j + 1] {
                s += form.a_val[k] * rhs[form.a_row[k]];
            }
            self.tk[c] = s;
        }
        dense_cholesky_solve(&self.schur, kd, &mut self.tk);
        for c in 0..kd {
            let u = self.tk[c];
            if u != 0.0 {
                let wc = &self.w[c * m..(c + 1) * m];
                for (x, &wv) in rhs.iter_mut().zip(wc) {
                    *x -= wv * u;
                }
            }
        }
    }
}

/// Whether every row has an entry in some column that is not dense.
fn rows_covered(form: &IpmForm, is_dense: &[bool]) -> bool {
    let mut covered = vec![false; form.m];
    for j in 0..form.n {
        if is_dense[j] {
            continue;
        }
        for k in form.a_ptr[j]..form.a_ptr[j + 1] {
            covered[form.a_row[k]] = true;
        }
    }
    covered.iter().all(|&c| c)
}

/// The sparse columns of `A` row-wise (see [`NormalEquations::csr_ptr`]).
fn row_wise(form: &IpmForm, is_dense: &[bool]) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<usize>) {
    let m = form.m;
    let mut csr_ptr = vec![0usize; m + 1];
    for j in 0..form.n {
        if is_dense[j] {
            continue;
        }
        for k in form.a_ptr[j]..form.a_ptr[j + 1] {
            csr_ptr[form.a_row[k] + 1] += 1;
        }
    }
    for i in 0..m {
        csr_ptr[i + 1] += csr_ptr[i];
    }
    let nnz = csr_ptr[m];
    let mut next = csr_ptr.clone();
    let mut csr_col = vec![0usize; nnz];
    let mut csr_val = vec![0.0; nnz];
    let mut csr_pos = vec![0usize; nnz];
    for j in 0..form.n {
        if is_dense[j] {
            continue;
        }
        for k in form.a_ptr[j]..form.a_ptr[j + 1] {
            let i = form.a_row[k];
            let q = next[i];
            csr_col[q] = j;
            csr_val[q] = form.a_val[k];
            csr_pos[q] = k;
            next[i] += 1;
        }
    }
    (csr_ptr, csr_col, csr_val, csr_pos)
}

/// The pattern, ordering and symbolic factorization of the sparse part of one split, and its
/// modeled per-iteration cost.
fn analyze(form: &IpmForm, dense: &[usize], is_dense: Vec<bool>) -> Split {
    let m = form.m;
    let (csr_ptr, csr_col, _, csr_pos) = row_wise(form, &is_dense);
    let mut m_ptr = vec![0usize; m + 1];
    let mut m_row: Vec<usize> = Vec::new();
    let mut mark = vec![usize::MAX; m];
    let mut buf: Vec<usize> = Vec::new();
    for i in 0..m {
        buf.clear();
        mark[i] = i;
        buf.push(i);
        for q in csr_ptr[i]..csr_ptr[i + 1] {
            let j = csr_col[q];
            // Rows of column j are ascending, so the entries at or after row i are the ones
            // from this entry's position onward.
            for k in csr_pos[q] + 1..form.a_ptr[j + 1] {
                let r = form.a_row[k];
                if mark[r] != i {
                    mark[r] = i;
                    buf.push(r);
                }
            }
        }
        buf.sort_unstable();
        m_row.extend_from_slice(&buf);
        m_ptr[i + 1] = m_row.len();
    }
    let order = amd_order(m, &m_ptr, &m_row);
    let sym = Symbolic::analyze(m, &m_ptr, &m_row, &order);
    // Per iteration: the factorization, |K| solves to form W (and a few more for the steps), the
    // Schur complement's assembly and its dense factorization.
    #[allow(clippy::cast_precision_loss)]
    let cost = {
        let kd = dense.len() as f64;
        let dense_nnz: usize = dense
            .iter()
            .map(|&j| form.a_ptr[j + 1] - form.a_ptr[j])
            .sum();
        sym.flops()
            + (kd + 6.0) * 4.0 * sym.l_nnz() as f64
            + kd * dense_nnz as f64
            + kd * kd * kd / 3.0
            + kd * m as f64 * 8.0
    };
    Split {
        dense: dense.to_vec(),
        is_dense,
        m_ptr,
        m_row,
        sym,
        cost,
    }
}

/// In-place Cholesky of a dense SPD matrix (column-major, lower triangle). A pivot that is not
/// positive is replaced by a huge value, which zeroes its component of the solve.
fn dense_cholesky(a: &mut [f64], k: usize) {
    for j in 0..k {
        let mut d = a[j * k + j];
        for p in 0..j {
            d -= a[p * k + j] * a[p * k + j];
        }
        let ok = d > 1e-14 * a[j * k + j].abs() && d.is_finite();
        let r = if ok { d.sqrt() } else { 1e64 };
        a[j * k + j] = r;
        for i in j + 1..k {
            let mut s = a[j * k + i];
            for p in 0..j {
                s -= a[p * k + i] * a[p * k + j];
            }
            a[j * k + i] = if ok { s / r } else { 0.0 };
        }
    }
}

/// Solve `L Lᵀ x = b` in place with a factor from [`dense_cholesky`].
fn dense_cholesky_solve(l: &[f64], k: usize, b: &mut [f64]) {
    for j in 0..k {
        let mut s = b[j];
        for p in 0..j {
            s -= l[p * k + j] * b[p];
        }
        b[j] = s / l[j * k + j];
    }
    for j in (0..k).rev() {
        let mut s = b[j];
        for i in j + 1..k {
            s -= l[j * k + i] * b[i];
        }
        b[j] = s / l[j * k + j];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelBuilder;

    fn form_of(lp: &crate::model::Model) -> IpmForm {
        IpmForm::of(lp)
    }

    #[test]
    fn a_column_touching_every_row_is_split_off() {
        // One column touching all 8,000 equality rows makes `A Aᵀ` dense; it is split off and
        // applied through the Woodbury correction.
        let m = 8000;
        let mut b = ModelBuilder::new();
        let dense = b.add_var("d", 1.0, 0.0, f64::INFINITY);
        let cols: Vec<_> = (0..m)
            .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY))
            .collect();
        for i in 0..m {
            b.add_constraint(format!("r{i}"), &[(dense, 1.0), (cols[i], 1.0)], 1.0, 1.0);
        }
        let lp = b.build().unwrap();
        let ne = NormalEquations::new(&form_of(&lp), f64::INFINITY, f64::INFINITY)
            .expect("a split fits");
        assert_eq!(ne.dense_columns(), 1);
    }

    #[test]
    fn no_split_leaves_a_row_with_only_a_regularization() {
        // 32 long columns, equality rows, no slacks. Under a budget that excludes every pattern,
        // the only candidate left would split off all 32 columns and leave the sparse part a bare
        // diagonal regularization (cod105's case); it is refused rather than taken.
        let n = 32;
        let mut b = ModelBuilder::new();
        let xs: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 10.0))
            .collect();
        for i in 0..n {
            let row: Vec<_> = xs
                .iter()
                .enumerate()
                .filter(|(j, _)| (i + j) % 3 != 0)
                .map(|(_, &x)| (x, 1.0))
                .collect();
            b.add_constraint(format!("r{i}"), &row, 5.0, 5.0);
        }
        let lp = b.build().unwrap();
        assert!(NormalEquations::new(&form_of(&lp), 1.0, f64::INFINITY).is_none());
    }
}
