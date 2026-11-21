//! The **interior-point form** of a [`Model`]: every constraint an equality, every variable boxed by
//! its own (possibly infinite) bounds, the objective minimized.
//!
//! An equality row is kept as it is. Any other row `rl ≤ aᵀx ≤ ru` gets a slack column `−eᵢ` whose
//! value is the row's activity, bounded by `[rl, ru]`, so the row reads `aᵀx − sᵢ = 0`. A column
//! fixed by its bounds is substituted out into the right-hand side, since an interior point cannot
//! sit strictly inside an empty box. A maximization is solved as the minimization of `−c`.

use crate::model::{Model, Sense};

const NONE: usize = usize::MAX;

/// `min cᵀx  s.t.  A x = b,  lo ≤ x ≤ hi` (bounds may be infinite), built from a [`Model`].
#[derive(Debug, Clone)]
pub(crate) struct IpmForm {
    /// Rows.
    pub(crate) m: usize,
    /// Columns: the model's free-to-move structurals, then one slack per inequality row.
    pub(crate) n: usize,
    /// `A` in CSC, rows ascending within a column.
    pub(crate) a_ptr: Vec<usize>,
    pub(crate) a_row: Vec<usize>,
    pub(crate) a_val: Vec<f64>,
    pub(crate) b: Vec<f64>,
    pub(crate) c: Vec<f64>,
    pub(crate) lo: Vec<f64>,
    pub(crate) hi: Vec<f64>,
    /// The form column of each model column, `NONE` when the column was fixed and substituted.
    pub(crate) form_col: Vec<usize>,
    /// The slack column of each row, `NONE` for an equality row.
    pub(crate) slack_of_row: Vec<usize>,
    /// `+1` for a minimization, `−1` for a maximization (the form's `c` is `sign · c`).
    pub(crate) sign: f64,
}

impl IpmForm {
    /// Build the form of `lp`.
    pub(crate) fn of(lp: &Model) -> Self {
        let m = lp.num_rows();
        let n0 = lp.num_cols();
        let sign = if lp.sense == Sense::Maximize {
            -1.0
        } else {
            1.0
        };
        let mut b = vec![0.0; m];
        let mut form_col = vec![NONE; n0];
        let mut col_of = Vec::with_capacity(n0);
        for j in 0..n0 {
            let (l, u) = (lp.col_lower[j], lp.col_upper[j]);
            if l == u {
                // Substitute x_j = l into every row it touches.
                for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                    b[lp.row_idx[k]] -= lp.val[k] * l;
                }
            } else {
                form_col[j] = col_of.len();
                col_of.push(j);
            }
        }
        let n_struct = col_of.len();
        let mut slack_of_row = vec![NONE; m];
        let mut n = n_struct;
        for i in 0..m {
            if lp.row_lower[i] == lp.row_upper[i] {
                b[i] += lp.row_lower[i];
            } else {
                slack_of_row[i] = n;
                n += 1;
            }
        }
        let nnz_struct: usize = col_of
            .iter()
            .map(|&j| lp.col_ptr[j + 1] - lp.col_ptr[j])
            .sum();
        let mut a_ptr = Vec::with_capacity(n + 1);
        let mut a_row = Vec::with_capacity(nnz_struct + (n - n_struct));
        let mut a_val = Vec::with_capacity(nnz_struct + (n - n_struct));
        let mut c = Vec::with_capacity(n);
        let mut lo = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        a_ptr.push(0);
        let mut scratch: Vec<(usize, f64)> = Vec::new();
        for &j in &col_of {
            scratch.clear();
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                if lp.val[k] != 0.0 {
                    scratch.push((lp.row_idx[k], lp.val[k]));
                }
            }
            scratch.sort_unstable_by_key(|e| e.0);
            for &(i, v) in &scratch {
                a_row.push(i);
                a_val.push(v);
            }
            a_ptr.push(a_row.len());
            c.push(sign * lp.obj[j]);
            lo.push(lp.col_lower[j]);
            hi.push(lp.col_upper[j]);
        }
        for i in 0..m {
            if slack_of_row[i] != NONE {
                a_row.push(i);
                a_val.push(-1.0);
                a_ptr.push(a_row.len());
                c.push(0.0);
                lo.push(lp.row_lower[i]);
                hi.push(lp.row_upper[i]);
            }
        }
        Self {
            m,
            n,
            a_ptr,
            a_row,
            a_val,
            b,
            c,
            lo,
            hi,
            form_col,
            slack_of_row,
            sign,
        }
    }

    /// The model's primal `x` (length `lp.num_cols()`) from the form's `x`.
    pub(crate) fn model_x(&self, lp: &Model, x: &[f64]) -> Vec<f64> {
        (0..lp.num_cols())
            .map(|j| match self.form_col[j] {
                NONE => lp.col_lower[j],
                f => x[f],
            })
            .collect()
    }

    /// `y = A x` into `out` (length `m`).
    pub(crate) fn mul(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for j in 0..self.n {
            let xj = x[j];
            if xj != 0.0 {
                for k in self.a_ptr[j]..self.a_ptr[j + 1] {
                    out[self.a_row[k]] += self.a_val[k] * xj;
                }
            }
        }
    }

    /// `out = Aᵀ y` (length `n`).
    pub(crate) fn mul_t(&self, y: &[f64], out: &mut [f64]) {
        for j in 0..self.n {
            let mut s = 0.0;
            for k in self.a_ptr[j]..self.a_ptr[j + 1] {
                s += self.a_val[k] * y[self.a_row[k]];
            }
            out[j] = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelBuilder;

    #[test]
    fn inequality_rows_get_slacks_and_fixed_columns_move_to_the_rhs() {
        let mut bld = ModelBuilder::new();
        bld.sense(Sense::Maximize);
        let x = bld.add_var("x", 3.0, 0.0, f64::INFINITY);
        let y = bld.add_var("y", 2.0, 1.5, 1.5); // fixed
        let z = bld.add_var("z", 1.0, f64::NEG_INFINITY, f64::INFINITY);
        bld.add_constraint("le", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 4.0);
        bld.add_constraint("eq", &[(x, 1.0), (y, 2.0), (z, 1.0)], 5.0, 5.0);
        let lp = bld.build().unwrap();
        let f = IpmForm::of(&lp);
        assert_eq!(f.m, 2);
        assert_eq!(f.n, 3); // x and z, plus one slack for the inequality row
        assert_eq!(f.b, vec![-1.5, 2.0]); // 0 - 1.5 ; 5 - 3
        assert_eq!(f.c, vec![-3.0, -1.0, 0.0]);
        assert_eq!(f.lo[2], f64::NEG_INFINITY);
        assert_eq!(f.hi[2], 4.0);
        assert_eq!(f.model_x(&lp, &[1.0, 2.0, 0.0]), vec![1.0, 1.5, 2.0]);
    }
}
