//! Root cutting planes (ADR 0056 (the node LP view is (original model + global cut pool by
//! reference))): tighten the root LP relaxation with **globally valid** inequalities before the
//! tree starts — the standard remedy for a model whose root relaxation leaves a wide gap.
//!
//! The pieces: the MIR core ([`mir`]); three candidate sources through it — single-row c-MIR over
//! the original rows ([`separate_cmir`]), c-MIR over aggregations of the original rows with
//! variable-bound substitution ([`aggregate`]), and Gomory mixed-integer cuts from the optimal
//! tableau ([`gmi`]); a fourth beside it for models with indicator constraints, the hull
//! inequalities of each indicator side ([`indicator`]), behind
//! [`Options::indicator_cuts`](crate::mip::Options::indicator_cuts); clique cuts over the clique
//! table ([`clique`]), behind [`Options::clique_cuts`](crate::mip::Options::clique_cuts); zero-half
//! cuts from combinations of integer rows ([`zerohalf`]), behind
//! [`Options::zero_half_cuts`](crate::mip::Options::zero_half_cuts); selection ([`manager`]); the
//! frozen pool ([`pool`]); and the root separation loop ([`root`]), which the driver runs behind
//! [`Options::root_cuts`](crate::mip::Options::root_cuts), on by default. The loop's relaxation is
//! the original model with the pool's rows appended, built once and shared read-only by every
//! racer ([`with_cuts`]).

pub mod aggregate;
pub mod clique;
mod cover;
mod dyadic;
pub mod gmi;
pub mod implbd;
pub mod indicator;
pub mod manager;
pub mod mir;
pub mod pool;
pub mod root;
pub mod zerohalf;

pub use aggregate::{AggregationRules, Aggregator, MAX_AGGREGATIONS, separate_aggregated};
pub use clique::separate_clique;
pub use gmi::Derivation;
pub use gmi::separate_gmi;
pub use indicator::separate_indicator;
pub use manager::{CutSelection, ManagerParams, select, select_indices};
pub use mir::{BaseRow, CoverChoice, Cut, F0Band, MirParams, screen_cmir};
pub use pool::CutPool;
pub use root::{
    Family, Freeze, IncumbentKey, LoopStop, POOL_NNZ_SHARE, RootCutParams, RootCutRun,
    RootCutStops, RunOn, root_cut_loop, round_stalled,
};
pub use zerohalf::separate_zero_half;

use crate::lp::Model;
use manager::Screened;
use mir::{Estimator, screen_cmir_terms};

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
    pub fn new(lp: &Model) -> Self {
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
/// side is screened in `f64` for its best c-MIR divisor ([`screen_cmir`]) and the cut of each
/// side whose screened efficacy reaches `select.min_efficacy` is estimated; the manager's
/// selection under `select` runs on the estimates (the [`manager`] module docs), and only its
/// survivors are derived exactly ([`BaseRow::mir_cut_scaled`]), at most `select.max_per_round`.
/// Returns raw candidates; the [`manager`] decides which enter the LP. Deterministic.
#[must_use]
pub fn separate_cmir(
    rows: &mut RowView,
    lp: &Model,
    x_star: &[f64],
    params: &MirParams,
    select: &ManagerParams,
) -> Vec<Cut> {
    let n = lp.num_cols();
    let band = params.cmir_band();
    let mut neg = std::mem::take(&mut rows.neg);
    let mut terms = Vec::new();
    let mut est = Estimator::new(n);
    // Per screened side: its row, whether it is the `≥` side, its divisor, and the columns the
    // complementation step moved to their other bound.
    let mut screened: Screened<(usize, bool, f64, Vec<usize>)> = Screened::new();
    for i in 0..rows.len() {
        let (cols, vals) = rows.row(i);
        if cols.is_empty() {
            continue;
        }
        let mut side = |coefs: &[f64], rhs: f64, lower: bool| {
            let found = if params.cmir_flips {
                mir::screen_cmir_flips(
                    lp,
                    cols,
                    coefs,
                    rhs,
                    x_star,
                    band,
                    select.min_efficacy,
                    &mut terms,
                )
            } else {
                screen_cmir_terms(
                    lp,
                    cols,
                    coefs,
                    rhs,
                    x_star,
                    band,
                    select.min_efficacy,
                    &mut terms,
                )
                .map(|(delta, e, b)| (delta, e, b, Vec::new()))
            };
            if let Some((delta, _, b, flips)) = found
                && let Some(e) = est.estimate(&terms, b, delta, band, None)
                && e >= select.min_efficacy
            {
                screened.push(e, &est.cols, &est.coefs, (i, lower, delta, flips));
            }
        };
        if lp.row_upper[i].is_finite() {
            side(vals, lp.row_upper[i], false);
        }
        if lp.row_lower[i].is_finite() {
            neg.clear();
            neg.extend(vals.iter().map(|v| -v));
            side(&neg, -lp.row_lower[i], true);
        }
    }
    let mut covers: Vec<Cut> = Vec::new();
    let mut out = {
        let view: &RowView = rows;
        screened.derive(
            select,
            lp,
            || false,
            |(i, lower, delta, flips)| {
                let (cols, vals) = view.row(i);
                let mut base = if lower {
                    neg.clear();
                    neg.extend(vals.iter().map(|v| -v));
                    BaseRow::from_le_row(lp, cols, &neg, -lp.row_lower[i], x_star)
                } else {
                    BaseRow::from_le_row(lp, cols, vals, lp.row_upper[i], x_star)
                }?;
                // The cover is read off the row at its nearer bounds, before the step's flips.
                let cover = params
                    .cover_cuts
                    .then(|| cover::cover_cut(&base, lp, None, params, x_star, &[]))
                    .flatten()
                    .filter(|cut| cut.violation(x_star) > 0.0);
                let flipped = !flips.is_empty();
                for col in flips {
                    base.flip(lp, col);
                }
                // A flipped row's cut was screened in `f64`; the exact one must still cut.
                let mir = base
                    .mir_cut_scaled(lp, params, delta)
                    .filter(|cut| !flipped || cut.violation(x_star) > 0.0);
                if !params.cover_cuts {
                    return mir;
                }
                match (mir, cover) {
                    (Some(m), Some(c)) if params.cover_compete => {
                        Some(if c.efficacy(x_star) > m.efficacy(x_star) {
                            c
                        } else {
                            m
                        })
                    }
                    (Some(m), Some(c)) => {
                        covers.push(c);
                        Some(m)
                    }
                    (m, c) => m.or(c),
                }
            },
        )
    };
    out.append(&mut covers);
    rows.neg = neg;
    out
}

/// The relaxation a node solves once the root loop has concluded: `lp` with one row
/// `−∞ ≤ Σ a·x ≤ rhs` appended per cut, in order (rows `m..m + k`). Columns, bounds, objective
/// and integrality are `lp`'s. Built once; every racer reads it by shared reference, and a basis
/// statement over it is `n + m + k` long (structurals, the original rows' logicals, then the
/// cuts').
#[must_use]
pub fn with_cuts(lp: &Model, cuts: &[Cut]) -> Model {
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
    let mut out = Model {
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
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// The cosine of two cuts' coefficient vectors.
    pub(super) fn cosine(a: &Cut, b: &Cut) -> f64 {
        let dot: f64 = a
            .cols
            .iter()
            .zip(&a.coefs)
            .filter_map(|(j, v)| b.cols.iter().position(|k| k == j).map(|p| v * b.coefs[p]))
            .sum();
        let norm = |c: &Cut| c.coefs.iter().map(|v| v * v).sum::<f64>().sqrt();
        dot / (norm(a) * norm(b))
    }

    /// `with_cuts` appends each cut as a `≤` row and keeps every original entry in place.
    #[test]
    fn with_cuts_appends_rows_in_order() {
        let mut b = ModelBuilder::new();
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

    /// Single-row c-MIR derives only what the round can keep. Five copies of `2·x0 + 2·x1 ≤ 3`
    /// each give the cut `x0 + x1 ≤ 1`, the most efficacious at the point; three other knapsacks
    /// each give one less efficacious cut of their own. With room for three cuts the separator
    /// returns the copies' cut once and two of the others, the best first; with room for ten, each
    /// of the four distinct cuts once.
    #[test]
    fn cmir_derives_one_cut_of_parallel_rows_and_stops_at_the_cap() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..11)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        for k in 0..5 {
            b.add_constraint(
                format!("copy{k}"),
                &[(x[0], 2.0), (x[1], 2.0)],
                f64::NEG_INFINITY,
                3.0,
            );
        }
        for k in 0..3 {
            let terms: Vec<_> = (0..3).map(|t| (x[2 + 3 * k + t], 2.0)).collect();
            b.add_constraint(format!("other{k}"), &terms, f64::NEG_INFINITY, 3.0);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 11];
        // The copies' cut is violated by 0.5 over a norm of √2; each other one by 0.5 over √3.
        let mut point = vec![0.5; 11];
        point[0] = 0.75;
        point[1] = 0.75;
        let separate = |cap: usize| {
            let select = ManagerParams {
                max_per_round: cap,
                ..ManagerParams::default()
            };
            separate_cmir(
                &mut RowView::new(&lp),
                &lp,
                &point,
                &MirParams::default(),
                &select,
            )
        };
        let distinct = |cuts: &[Cut]| {
            cuts.iter()
                .enumerate()
                .all(|(i, a)| cuts[i + 1..].iter().all(|c| cosine(a, c).abs() <= 0.9))
        };
        let three = separate(3);
        assert_eq!(three.len(), 3, "{three:?}");
        assert!(distinct(&three), "parallel cuts derived: {three:?}");
        assert_eq!(
            three[0].cols,
            [0, 1],
            "the copies' cut ranks first: {three:?}"
        );
        let ten = separate(10);
        assert_eq!(ten.len(), 4, "{ten:?}");
        assert!(distinct(&ten), "parallel cuts derived: {ten:?}");
        for cut in three.iter().chain(&ten) {
            assert!(cut.violation(&point) > 0.4, "{cut:?}");
        }
    }
}
