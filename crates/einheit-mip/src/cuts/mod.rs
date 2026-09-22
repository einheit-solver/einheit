//! Root cutting planes (Cutting planes — valid inequalities added to tighten the LP relaxation: constraints that cut off the current fractional solution without excluding any integer feasible point. · Cut management — the component that separates and manages cutting planes to strengthen the LP relaxation. · ADR
//! ADR 0056 (the node LP view is (original model + global cut pool by reference))): tighten the root The LP relaxation of a MIP — drops the integrality requirement, so every MIP optimum is bounded by its LP relaxation's optimum. with **globally
//! valid** inequalities before the tree starts — the field-proven lever on the curated Sprint's
//! weak-root cells (the scoping's measured table: SCIP's cut loop alone takes b-ball's root
//! gap 20.0% → 2.3% and carries binkar10_1 inside the 2% band at the root).
//!
//! Phase A (this module, LP-side-independent): the MIR core ([`mir`]), the single-row c-MIR
//! candidate source (original rows, no aggregation), selection ([`manager`]) and the frozen pool
//! ([`pool`]). The root separation loop itself lands with the LP contract's surface 5
//! (add-rows-and-reoptimize, The LP<->B&B reoptimization contract — what einheit-lp exposes so the bnb-search core can warm-start each node off its parent's basis.) and is **default-off until its ship-gate**
//! (lever-promotion protocol); GMI (tableau rows through the same MIR core) follows once the
//! tableau-row surface exists.

pub mod manager;
pub mod mir;
pub mod pool;

pub use manager::{ManagerParams, select};
pub use mir::{BaseRow, Cut, MirParams};
pub use pool::CutPool;

use einheit_lp::Lp;

/// Separate single-row c-MIR candidates from the **original rows** at the point `x_star` — one
/// base inequality per finite row side (`Σ a x ≤ u`; `Σ a x ≥ l` enters as `Σ −a x ≤ −l`), fed
/// through the shared MIR core. Returns raw candidates; the [`manager`] decides which enter the
/// LP. Deterministic row order (0..m); rejection rules live in [`mir`].
#[must_use]
pub fn separate_mir_original_rows(lp: &Lp, x_star: &[f64], params: &MirParams) -> Vec<Cut> {
    // Walk rows via a one-shot CSR gather of the CSC matrix (root-only work, off the hot path).
    let m = lp.row_lower.len();
    let mut row_cols: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut row_vals: Vec<Vec<f64>> = vec![Vec::new(); m];
    for j in 0..lp.obj.len() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            row_cols[lp.row_idx[k]].push(j);
            row_vals[lp.row_idx[k]].push(lp.val[k]);
        }
    }

    let mut out = Vec::new();
    for i in 0..m {
        if row_cols[i].is_empty() {
            continue;
        }
        // ≤ side.
        if lp.row_upper[i].is_finite()
            && let Some(base) =
                BaseRow::from_le_row(lp, &row_cols[i], &row_vals[i], lp.row_upper[i], x_star)
            && let Some(cut) = base.mir_cut(lp, params)
        {
            out.push(cut);
        }
        // ≥ side, negated into ≤ form.
        if lp.row_lower[i].is_finite() {
            let neg: Vec<f64> = row_vals[i].iter().map(|v| -v).collect();
            if let Some(base) =
                BaseRow::from_le_row(lp, &row_cols[i], &neg, -lp.row_lower[i], x_star)
                && let Some(cut) = base.mir_cut(lp, params)
            {
                out.push(cut);
            }
        }
    }
    out
}
