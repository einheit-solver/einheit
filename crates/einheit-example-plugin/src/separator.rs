//! The cut separator `cover`: cover inequalities for knapsack rows.

use einheit_plugin_sdk::mip::{Ctx, Rows, Separator};
use einheit_plugin_sdk::{ColType, Error, LpView};

/// Cover inequalities for the model's knapsack rows: `<=` rows whose columns are all binary with
/// positive coefficients. For such a row `Σ aⱼ xⱼ <= b`, a set `C` of its columns with
/// `Σ_{j∈C} aⱼ > b` is a cover, and no feasible point sets every column of `C` to 1, so
/// `Σ_{j∈C} xⱼ <= |C| - 1` holds for every integer-feasible point. The separator builds a cover
/// from the columns with the largest LP values and adds the row when the LP point violates it.
#[derive(Debug, Clone, Copy)]
pub struct Cover;

/// The knapsack rows of `lp`, each as its upper side and its `(column, coefficient)` entries.
fn knapsacks(lp: &LpView<'_>) -> Vec<(f64, Vec<(usize, f64)>)> {
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); lp.n_rows];
    let mut ok: Vec<bool> = (0..lp.n_rows)
        .map(|i| lp.row_upper[i].is_finite() && lp.row_lower[i] == f64::NEG_INFINITY)
        .collect();
    for j in 0..lp.n_cols {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            ok[i] &= lp.col_type[j] == ColType::Binary && lp.val[k] > 0.0;
            rows[i].push((j, lp.val[k]));
        }
    }
    (0..lp.n_rows)
        .filter(|&i| ok[i])
        .map(|i| (lp.row_upper[i], std::mem::take(&mut rows[i])))
        .collect()
}

impl Separator for Cover {
    fn separate(&self, ctx: &Ctx<'_>, x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error> {
        for (capacity, mut entries) in knapsacks(ctx.lp()) {
            // The columns with the largest LP values first; a cover is cut off when they are near 1.
            entries.sort_by(|a, b| x[b.0].total_cmp(&x[a.0]).then(a.0.cmp(&b.0)));
            let mut weight = 0.0;
            let mut cover = Vec::new();
            for &(j, a) in &entries {
                cover.push(j);
                weight += a;
                if weight > capacity {
                    break;
                }
            }
            if weight <= capacity {
                continue; // every column fits: the row has no cover
            }
            let lhs: f64 = cover.iter().map(|&j| x[j]).sum();
            let rhs = cover.len() as f64 - 1.0;
            if lhs > rhs + 1e-6 {
                rows.at_most(&cover, &vec![1.0; cover.len()], rhs)?;
            }
        }
        Ok(())
    }
}
