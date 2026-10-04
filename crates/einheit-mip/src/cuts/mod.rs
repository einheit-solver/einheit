//! Root cutting planes (Cutting planes — valid inequalities added to tighten the LP relaxation: constraints that cut off the current fractional solution without excluding any integer feasible point. · Cut management — the component that separates and manages cutting planes to strengthen the LP relaxation. · ADR
//! ADR 0056 (the node LP view is (original model + global cut pool by reference))): tighten the root The LP relaxation of a MIP — drops the integrality requirement, so every MIP optimum is bounded by its LP relaxation's optimum. with **globally
//! valid** inequalities before the tree starts — the field-proven lever on the curated Sprint's
//! weak-root cells (the scoping's measured table: SCIP's cut loop alone takes b-ball's root
//! gap 20.0% → 2.3% and carries binkar10_1 inside the 2% band at the root).
//!
//! The pieces: the MIR core ([`mir`]); three candidate sources through it — single-row c-MIR over
//! the original rows ([`separate_cmir`]), c-MIR over aggregations of the original rows with
//! variable-bound substitution ([`aggregate`]), and Gomory mixed-integer cuts from the optimal
//! tableau ([`gmi`]); a fourth beside it for models with indicator constraints, the hull
//! inequalities of each indicator side ([`indicator`]), behind
//! [`MipOptions::indicator_cuts`](crate::MipOptions::indicator_cuts); clique cuts over the clique
//! table ([`clique`]), behind [`MipOptions::clique_cuts`](crate::MipOptions::clique_cuts); zero-half
//! cuts from combinations of integer rows ([`zerohalf`]), behind
//! [`MipOptions::zero_half_cuts`](crate::MipOptions::zero_half_cuts); selection ([`manager`]); the
//! frozen pool ([`pool`]); and the root separation loop ([`root`]), which the driver runs behind
//! [`MipOptions::root_cuts`](crate::MipOptions::root_cuts), on by default. The loop's relaxation is
//! the original model with the pool's rows appended, built once and shared read-only by every
//! racer ([`with_cuts`]).

pub mod aggregate;
pub mod clique;
mod dyadic;
pub mod gmi;
pub mod indicator;
pub mod manager;
pub mod mir;
pub mod pool;
pub mod root;
pub mod zerohalf;

pub use aggregate::{AggregationRules, Aggregator, separate_aggregated};
pub use clique::separate_clique;
pub use gmi::Derivation;
pub use gmi::separate_gmi;
pub use indicator::separate_indicator;
pub use manager::{ManagerParams, select, select_indices};
pub use mir::{BaseRow, Cut, F0Band, MirParams, screen_cmir};
pub use pool::CutPool;
pub use root::{
    Family, LoopStop, POOL_NNZ_SHARE, RootCutParams, RootCutRun, RootCutStops, root_cut_loop,
};
pub use zerohalf::separate_zero_half;

use einheit_lp::Lp;

/// The original model's rows in compressed-row form — built once per separation loop, so every
/// round walks rows without re-gathering the column-major matrix.
#[derive(Debug, Clone)]
pub struct RowView {
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
    /// Scratch for the `≥` side, negated into `≤` form; reused across rows.
    neg: Vec<f64>,
}

impl RowView {
    /// Gather `lp`'s rows (one counting pass, one fill pass; column order within a row is
    /// ascending because the fill walks columns in order).
    #[must_use]
    pub fn new(lp: &Lp) -> Self {
        let m = lp.num_rows();
        let mut row_ptr = vec![0usize; m + 1];
        for &i in &lp.row_idx {
            row_ptr[i + 1] += 1;
        }
        for i in 0..m {
            row_ptr[i + 1] += row_ptr[i];
        }
        let mut next = row_ptr[..m].to_vec();
        let mut cols = vec![0usize; lp.nnz()];
        let mut vals = vec![0.0f64; lp.nnz()];
        for j in 0..lp.num_cols() {
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let i = lp.row_idx[k];
                cols[next[i]] = j;
                vals[next[i]] = lp.val[k];
                next[i] += 1;
            }
        }
        RowView {
            row_ptr,
            cols,
            vals,
            neg: Vec::new(),
        }
    }

    /// Row `i`'s `(columns, coefficients)`.
    #[must_use]
    pub fn row(&self, i: usize) -> (&[usize], &[f64]) {
        let (s, e) = (self.row_ptr[i], self.row_ptr[i + 1]);
        (&self.cols[s..e], &self.vals[s..e])
    }

    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.row_ptr.len() - 1
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Separate single-row c-MIR candidates from the **original rows** at the point `x_star` — one
/// base inequality per finite row side (`Σ a x ≤ u`; `Σ a x ≥ l` enters as `Σ −a x ≤ −l`). Each
/// side is screened in `f64` for its best c-MIR divisor ([`screen_cmir`]); only a side whose
/// screened efficacy reaches `min_efficacy` is derived exactly ([`BaseRow::mir_cut_scaled`]).
/// Returns raw candidates; the [`manager`] decides which enter the LP. Deterministic row order.
#[must_use]
pub fn separate_cmir(
    rows: &mut RowView,
    lp: &Lp,
    x_star: &[f64],
    params: &MirParams,
    min_efficacy: f64,
) -> Vec<Cut> {
    let mut out = Vec::new();
    let mut neg = std::mem::take(&mut rows.neg);
    for i in 0..rows.len() {
        let (cols, vals) = rows.row(i);
        if cols.is_empty() {
            continue;
        }
        let side = |coefs: &[f64], rhs: f64| {
            let (delta, _) = screen_cmir(
                lp,
                cols,
                coefs,
                rhs,
                x_star,
                params.cmir_band(),
                min_efficacy,
            )?;
            BaseRow::from_le_row(lp, cols, coefs, rhs, x_star)?.mir_cut_scaled(lp, params, delta)
        };
        if lp.row_upper[i].is_finite()
            && let Some(cut) = side(vals, lp.row_upper[i])
        {
            out.push(cut);
        }
        if lp.row_lower[i].is_finite() {
            neg.clear();
            neg.extend(vals.iter().map(|v| -v));
            if let Some(cut) = side(&neg, -lp.row_lower[i]) {
                out.push(cut);
            }
        }
    }
    rows.neg = neg;
    out
}

/// The relaxation a node solves once the root loop has concluded: `lp` with one row
/// `−∞ ≤ Σ a·x ≤ rhs` appended per cut, in order (rows `m..m + k`). Columns, bounds, objective
/// and integrality are `lp`'s. Built once; every racer reads it by shared reference, and a basis
/// statement over it is `n + m + k` long (structurals, the original rows' logicals, then the
/// cuts').
#[must_use]
pub fn with_cuts(lp: &Lp, cuts: &[Cut]) -> Lp {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let extra: usize = cuts.iter().map(|c| c.cols.len()).sum();
    // Per-column counts of cut nonzeros, then one merged CSC: each column's original entries,
    // then its cut entries in cut order (row indices stay ascending within a column).
    let mut add = vec![0usize; n + 1];
    for c in cuts {
        for &j in &c.cols {
            add[j + 1] += 1;
        }
    }
    let mut col_ptr = Vec::with_capacity(n + 1);
    col_ptr.push(0usize);
    for (w, &extra_j) in lp.col_ptr.windows(2).zip(&add[1..]) {
        let at = col_ptr[col_ptr.len() - 1];
        col_ptr.push(at + (w[1] - w[0]) + extra_j);
    }
    let nnz = lp.nnz() + extra;
    let mut row_idx = vec![0usize; nnz];
    let mut val = vec![0.0f64; nnz];
    let mut next: Vec<usize> = Vec::with_capacity(n);
    for (w, &at) in lp.col_ptr.windows(2).zip(&col_ptr) {
        let (s, e) = (w[0], w[1]);
        row_idx[at..at + (e - s)].copy_from_slice(&lp.row_idx[s..e]);
        val[at..at + (e - s)].copy_from_slice(&lp.val[s..e]);
        next.push(at + (e - s));
    }
    for (r, c) in cuts.iter().enumerate() {
        for (&j, &a) in c.cols.iter().zip(&c.coefs) {
            row_idx[next[j]] = m + r;
            val[next[j]] = a;
            next[j] += 1;
        }
    }
    let mut out = Lp {
        col_ptr,
        row_idx,
        val,
        ..lp.clone()
    };
    out.row_lower
        .extend(std::iter::repeat_n(f64::NEG_INFINITY, cuts.len()));
    out.row_upper.extend(cuts.iter().map(|c| c.rhs));
    out.row_names
        .extend((0..cuts.len()).map(|r| format!("cut{r}")));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{LpBuilder, VarType};

    /// `with_cuts` appends each cut as a `≤` row and keeps every original entry in place.
    #[test]
    fn with_cuts_appends_rows_in_order() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 3.0);
        let y = b.add_var("y", 1.0, 0.0, 3.0);
        b.add_constraint("r0", &[(x, 2.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 2];
        let cuts = [
            Cut {
                cols: vec![1],
                coefs: vec![1.0],
                rhs: 2.0,
            },
            Cut {
                cols: vec![0, 1],
                coefs: vec![1.0, 1.0],
                rhs: 3.0,
            },
        ];
        let aug = with_cuts(&lp, &cuts);
        assert_eq!(aug.num_rows(), 3);
        assert_eq!(aug.num_cols(), 2);
        assert_eq!(aug.row_upper, vec![4.0, 2.0, 3.0]);
        assert!(aug.row_lower[1..].iter().all(|l| *l == f64::NEG_INFINITY));
        // column x: row 0 (2.0), cut row 2 (1.0); column y: row 0, cut row 1, cut row 2.
        assert_eq!(aug.col_ptr, vec![0, 2, 5]);
        assert_eq!(aug.row_idx, vec![0, 2, 0, 1, 2]);
        assert_eq!(aug.val, vec![2.0, 1.0, 1.0, 1.0, 1.0]);
        let rows = RowView::new(&aug);
        assert_eq!(rows.row(2), (&[0usize, 1][..], &[1.0, 1.0][..]));
    }
}
