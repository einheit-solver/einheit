//! **Indicator constraints**: `z = v ⇒ lo ≤ a·x ≤ hi` for a binary column `z`, a row that must hold
//! only where `z` takes its active value. An [`IndicatorModel`] is a [`Model`] with its indicators; a MILP
//! solver that enforces indicators natively reads it (the MIP search does, by branching and
//! propagation), and a [`Model`] alone cannot hold one, because a row whose sides are unbounded over
//! the domain has no big-M form.

use crate::model::model::Model;

/// `x[z] = active ⇒ lo ≤ Σ vals·x[cols] ≤ hi`: a row that must hold only where the binary column
/// `z` takes its active value (`1` when `active`, `0` otherwise).
#[derive(Debug, Clone, PartialEq)]
pub struct Indicator {
    /// The binary column that switches the row.
    pub z: usize,
    /// `true`: the row holds where `z = 1`; `false`: where `z = 0`.
    pub active: bool,
    /// The row's columns.
    pub cols: Vec<usize>,
    /// The row's coefficients, one per column.
    pub vals: Vec<f64>,
    /// The row's lower side (may be `-inf`).
    pub lo: f64,
    /// The row's upper side (may be `inf`).
    pub hi: f64,
}

/// A MIP with indicator constraints: the linear model and its indicators.
#[derive(Debug, Clone, Default)]
pub struct IndicatorModel {
    /// The linear model: columns, rows, objective and integrality.
    pub lp: Model,
    /// The indicators, each over `lp`'s columns.
    pub indicators: Vec<Indicator>,
}

impl IndicatorModel {
    /// A model with no indicators.
    #[must_use]
    pub fn new(lp: Model) -> Self {
        IndicatorModel {
            lp,
            indicators: Vec::new(),
        }
    }

    /// Check every indicator against the model.
    ///
    /// # Errors
    /// Why an indicator is malformed: its `z` is not a binary column (integer, bounds within
    /// `[0, 1]`), a column is out of range, its columns and coefficients differ in length, or its
    /// sides cross.
    pub fn check(&self) -> Result<(), String> {
        let n = self.lp.num_cols();
        for (k, ind) in self.indicators.iter().enumerate() {
            if ind.z >= n {
                return Err(format!("indicator {k}: z = {} is not a column", ind.z));
            }
            let (lo, hi) = (self.lp.col_lower[ind.z], self.lp.col_upper[ind.z]);
            if !self.lp.is_integer(ind.z) || lo < 0.0 || hi > 1.0 {
                return Err(format!(
                    "indicator {k}: z = {} is not binary (an integer column within [0, 1])",
                    ind.z
                ));
            }
            if ind.cols.len() != ind.vals.len() {
                return Err(format!(
                    "indicator {k}: columns and coefficients differ in length"
                ));
            }
            if let Some(&j) = ind.cols.iter().find(|&&j| j >= n) {
                return Err(format!("indicator {k}: column {j} is out of range"));
            }
            if ind.lo.is_nan() || ind.hi.is_nan() || ind.lo > ind.hi {
                return Err(format!("indicator {k}: its sides cross"));
            }
        }
        Ok(())
    }

    /// The model with indicator `k` decided: its `z` fixed to the value that switches the row on
    /// (`on`) or off, the row an ordinary row of the model where it is on and gone where it is
    /// off. `None` when `z`'s bounds exclude that value.
    #[must_use]
    pub fn decide(&self, k: usize, on: bool) -> Option<IndicatorModel> {
        let ind = &self.indicators[k];
        let value = if on == ind.active { 1.0 } else { 0.0 };
        if value < self.lp.col_lower[ind.z] || value > self.lp.col_upper[ind.z] {
            return None;
        }
        let mut lp = if on {
            with_row(&self.lp, ind, format!("indicator_{k}"))
        } else {
            self.lp.clone()
        };
        lp.col_lower[ind.z] = value;
        lp.col_upper[ind.z] = value;
        let indicators = self
            .indicators
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != k)
            .map(|(_, other)| other.clone())
            .collect();
        Some(IndicatorModel { lp, indicators })
    }
}

/// `lp` with `ind`'s row appended as an ordinary row named `name`.
fn with_row(lp: &Model, ind: &Indicator, name: String) -> Model {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let mut coef = vec![0.0; n];
    for (&j, &a) in ind.cols.iter().zip(&ind.vals) {
        coef[j] += a;
    }
    let mut out = lp.clone();
    out.col_ptr = Vec::with_capacity(n + 1);
    out.row_idx = Vec::with_capacity(lp.row_idx.len() + n);
    out.val = Vec::with_capacity(lp.val.len() + n);
    out.col_ptr.push(0);
    for (j, &a) in coef.iter().enumerate() {
        let entries = lp.col_ptr[j]..lp.col_ptr[j + 1];
        out.row_idx.extend_from_slice(&lp.row_idx[entries.clone()]);
        out.val.extend_from_slice(&lp.val[entries]);
        // The new row is the last, so the column's row indices stay sorted.
        if a != 0.0 {
            out.row_idx.push(m);
            out.val.push(a);
        }
        out.col_ptr.push(out.row_idx.len());
    }
    out.row_lower.push(ind.lo);
    out.row_upper.push(ind.hi);
    if out.row_names.len() == m {
        out.row_names.push(name);
    }
    out
}
