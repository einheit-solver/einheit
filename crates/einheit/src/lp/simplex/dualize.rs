//! The dualizer — solve the LP dual and read the primal solution back off its row duals.
//!
//! For `min cᵀx` subject to `L ≤ Ax ≤ U`, `l ≤ x ≤ u`, the dual written in minimization form is
//!
//! ```text
//! min  −Lᵀy⁺ + Uᵀy⁻ − lᵀz⁺ + uᵀz⁻
//! s.t. Aᵀ(y⁺ − y⁻) + z⁺ − z⁻ = c        (one equality row per primal column)
//!      y⁺, y⁻, z⁺, z⁻ ≥ 0
//! ```
//!
//! with the infinite pieces dropped: an equality row `L = U` contributes one *free* column `y`
//! (objective `−L`), a fixed primal column one free column `s` (objective `−l`), an infinite bound
//! no column at all. The dual's basis has one row per primal column, so on a tall model
//! (rows ≫ columns) every pivot runs on a basis a fraction the size — the mechanism GLOP's
//! dualizer preprocessor uses, and its whole edge on `support10`.
//!
//! The map back is complementary slackness on the dual form: the multipliers `w` of the dual's
//! equality rows (`Bᵀw = c_B` at its optimal basis) are `−x`, the dual's optimum is `−(cᵀx)`, and
//! the primal's row duals are `y⁺ − y⁻` (or the free `y`). A maximization model is dualized on
//! its negated objective and reported in its own sense.
//!
//! Where it sits: inside presolve (the dual form is built from the reduced primal — the dual's own
//! presolve is weaker on the same information) and outside scaling (the inner solve scales
//! whichever form it is handed). Default off: `Options::dualize`, `lp.simplex.dualize.mode = "on"`.
//! Whether it helps depends on the model, and model shape alone does not predict it.
// Where it sits: inside presolve (the dual form is built from the reduced primal — the dual's own
// presolve is weaker on the same information) and outside scaling (the inner solve scales
// whichever form it is handed). Default-off, a rung-1 static variant: `Options::dualize`,
// `lp.simplex.dualize.mode = "on"`. Measured per cell, never by shape — the offline reads of 2026-09-04 (the
// support10 per-pivot experiment) put four of seven tall Tempo cells ahead and three behind.

use crate::lp::solution::{Solution, Status};
use crate::model::{Model, Sense, VarType};

/// What each dual column is in the primal's terms: which row's or column's bound it prices.
/// The map back reads the row kinds; the small-basis child (`small_basis`) reads every kind to
/// carry a basis between the two forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DualCol {
    /// `y_i` free (an equality row): the primal row dual is the column's value.
    RowFree(usize),
    /// `y⁺_i ≥ 0` (a finite row lower bound): adds to the primal row dual.
    RowPlus(usize),
    /// `y⁻_i ≥ 0` (a finite row upper bound): subtracts from the primal row dual.
    RowMinus(usize),
    /// `z⁺_j ≥ 0`: prices primal column `j`'s finite lower bound; no row dual.
    BoundPlus(usize),
    /// `z⁻_j ≥ 0`: prices primal column `j`'s finite upper bound; no row dual.
    BoundMinus(usize),
    /// `s_j` free: prices a fixed primal column `j` (`l_j = u_j`); no row dual.
    ColFree(usize),
}

/// The dual form of `lp` and the map from its columns back to the primal's rows.
pub struct DualForm {
    /// The dual LP, a minimization with the primal's columns as its equality rows.
    pub lp: Model,
    /// The primal's objective sign (`+1` minimization, `−1` maximization): the dual is built on
    /// `sign · c`, and the primal's duals come back through it.
    pub(super) sign: f64,
    pub(super) cols: Vec<DualCol>,
}

/// Build the LP dual of `lp` (see the module doc). Integer markers are ignored: the dual is of the
/// relaxation, which is the only thing the simplex solves.
#[must_use]
pub fn dual_form(lp: &Model) -> DualForm {
    let m = lp.num_rows();
    let n = lp.num_cols();
    let sign = match lp.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    // Row-major view of A: for each primal row, its (column, value) entries.
    let mut row_start = vec![0usize; m + 1];
    for &i in &lp.row_idx {
        row_start[i + 1] += 1;
    }
    for i in 0..m {
        row_start[i + 1] += row_start[i];
    }
    let mut fill = row_start.clone();
    let mut row_cols = vec![0usize; lp.nnz()];
    let mut row_vals = vec![0.0f64; lp.nnz()];
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            row_cols[fill[i]] = j;
            row_vals[fill[i]] = lp.val[k];
            fill[i] += 1;
        }
    }

    let mut obj = Vec::new();
    let mut col_ptr = vec![0usize];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    let mut col_lower = Vec::new();
    let mut col_upper = Vec::new();
    let mut col_names = Vec::new();
    let mut cols = Vec::new();

    let mut push = |name: String,
                    cost: f64,
                    entries: &mut dyn Iterator<Item = (usize, f64)>,
                    free: bool,
                    kind: DualCol| {
        obj.push(cost);
        for (j, v) in entries {
            row_idx.push(j);
            val.push(v);
        }
        col_ptr.push(row_idx.len());
        col_lower.push(if free { f64::NEG_INFINITY } else { 0.0 });
        col_upper.push(f64::INFINITY);
        col_names.push(name);
        cols.push(kind);
    };

    for i in 0..m {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        let range = row_start[i]..row_start[i + 1];
        if range.is_empty() {
            continue; // an empty row constrains nothing; its dual never enters
        }
        let name = lp.row_names.get(i).cloned().unwrap_or_default();
        if lo == hi {
            push(
                format!("Y_{name}"),
                -lo,
                &mut range.clone().map(|k| (row_cols[k], row_vals[k])),
                true,
                DualCol::RowFree(i),
            );
        } else {
            if lo > f64::NEG_INFINITY {
                push(
                    format!("YP_{name}"),
                    -lo,
                    &mut range.clone().map(|k| (row_cols[k], row_vals[k])),
                    false,
                    DualCol::RowPlus(i),
                );
            }
            if hi < f64::INFINITY {
                push(
                    format!("YM_{name}"),
                    hi,
                    &mut range.clone().map(|k| (row_cols[k], -row_vals[k])),
                    false,
                    DualCol::RowMinus(i),
                );
            }
        }
    }
    for j in 0..n {
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        let name = lp.col_names.get(j).cloned().unwrap_or_default();
        if lo == hi {
            push(
                format!("S_{name}"),
                -lo,
                &mut std::iter::once((j, 1.0)),
                true,
                DualCol::ColFree(j),
            );
        } else {
            if lo > f64::NEG_INFINITY {
                push(
                    format!("ZP_{name}"),
                    -lo,
                    &mut std::iter::once((j, 1.0)),
                    false,
                    DualCol::BoundPlus(j),
                );
            }
            if hi < f64::INFINITY {
                push(
                    format!("ZM_{name}"),
                    hi,
                    &mut std::iter::once((j, -1.0)),
                    false,
                    DualCol::BoundMinus(j),
                );
            }
        }
    }
    // The dual's rows: one equality per primal column, right-hand side `sign · c_j`.
    let rhs: Vec<f64> = lp.obj.iter().map(|&c| sign * c).collect();
    let dual = Model {
        name: format!("{}-dual", lp.name),
        sense: Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower: rhs.clone(),
        row_upper: rhs,
        col_type: vec![VarType::Continuous; cols.len()],
        col_names,
        row_names: lp.col_names.clone(),
    };
    DualForm {
        lp: dual,
        sign,
        cols,
    }
}

impl DualForm {
    /// Map an `Optimal` solution of the dual form back onto `primal`: `x = −w` from the dual's row
    /// duals, the objective re-reported on the primal, the primal's row duals from the dual's `y`
    /// columns.
    pub(super) fn map_back(&self, primal: &Model, mut sol: Solution) -> Solution {
        debug_assert_eq!(sol.row_duals.len(), primal.num_cols());
        let x: Vec<f64> = sol.row_duals.iter().map(|&w| -w).collect();
        let mut y = vec![0.0; primal.num_rows()];
        for (k, kind) in self.cols.iter().enumerate() {
            let v = sol.x.get(k).copied().unwrap_or(0.0);
            match *kind {
                DualCol::RowFree(i) | DualCol::RowPlus(i) => y[i] += v,
                DualCol::RowMinus(i) => y[i] -= v,
                DualCol::BoundPlus(_) | DualCol::BoundMinus(_) | DualCol::ColFree(_) => {}
            }
        }
        if self.sign < 0.0 {
            for v in &mut y {
                *v = -*v;
            }
        }
        let dot: f64 = primal.obj.iter().zip(&x).map(|(&c, &xj)| c * xj).sum();
        sol.objective = dot + primal.obj_offset;
        sol.x = x;
        sol.row_duals = y;
        // The statuses on `sol` are the dual form's basis — one per dual column and dual row —
        // and mean nothing as a primal warm start; a dive that read them would seat the wrong
        // variables. The primal basis of a dualized solve is the second increment (a bound change
        // on the primal is an objective change on the dual); until then a dualized solution has
        // no basis to hand on.
        sol.var_status.clear();
        sol.dualized = true;
        sol
    }
}

/// Solve `lp` through its dual form: build the dual, run `solve_fn` on it, and map the outcome
/// back. A dual `Unbounded` is a primal `Infeasible`; a dual `Infeasible` means the primal is
/// infeasible *or* unbounded, which the dual solve cannot tell apart, so that case re-solves the
/// primal form directly rather than guess — correctness is never traded for the shortcut. An
/// iteration limit is reported as it stands, in the dual form's counts.
#[must_use]
pub fn solve_dualized<F: Fn(&Model) -> Solution>(lp: &Model, solve_fn: F) -> Solution {
    let form = dual_form(lp);
    let sol = solve_fn(&form.lp);
    match sol.status {
        Status::Optimal => form.map_back(lp, sol),
        Status::Unbounded => {
            let mut out = sol;
            out.status = Status::Infeasible;
            out.objective = f64::NAN;
            out.x = Vec::new();
            out.row_duals = Vec::new();
            out.dualized = true;
            out
        }
        Status::Infeasible => solve_fn(lp),
        Status::IterationLimit => {
            let mut out = sol;
            out.x = Vec::new();
            out.row_duals = Vec::new();
            out.dualized = true;
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::simplex::{Options, solve};

    /// min x + 2y  s.t.  x + y ≥ 1,  x − y = 0,  0 ≤ x ≤ 10, y ≥ 0 (range row + equality + box).
    fn tiny() -> Model {
        Model {
            name: "tiny".into(),
            sense: Sense::Minimize,
            obj: vec![1.0, 2.0],
            obj_offset: 0.5,
            col_ptr: vec![0, 2, 4],
            row_idx: vec![0, 1, 0, 1],
            val: vec![1.0, 1.0, 1.0, -1.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![10.0, f64::INFINITY],
            row_lower: vec![1.0, 0.0],
            row_upper: vec![f64::INFINITY, 0.0],
            col_type: vec![],
            col_names: vec!["x".into(), "y".into()],
            row_names: vec!["r0".into(), "r1".into()],
        }
    }

    #[test]
    fn the_dual_form_has_one_equality_row_per_primal_column() {
        let form = dual_form(&tiny());
        let d = &form.lp;
        assert_eq!(d.num_rows(), 2);
        // r0 (≥): YP only; r1 (=): free Y; x boxed: ZP + ZM; y ≥ 0: ZP. Five columns.
        assert_eq!(d.num_cols(), 5);
        assert_eq!(d.col_names, ["YP_r0", "Y_r1", "ZP_x", "ZM_x", "ZP_y"]);
        assert_eq!(
            d.col_lower[1],
            f64::NEG_INFINITY,
            "the equality row's dual is free"
        );
        assert_eq!(d.obj, [-1.0, -0.0, -0.0, 10.0, -0.0]);
        assert_eq!(d.row_lower, [1.0, 2.0]);
        assert_eq!(d.row_upper, [1.0, 2.0]);
    }

    #[test]
    fn the_dualized_solve_reaches_the_primal_optimum_and_a_feasible_point() {
        let lp = tiny();
        let direct = solve(&lp, &Options::default());
        let opts = Options {
            dualize: true,
            ..Options::default()
        };
        let via_dual = solve(&lp, &opts);
        assert_eq!(via_dual.status, Status::Optimal);
        assert!(via_dual.dualized);
        assert!(!direct.dualized);
        // x = y = 0.5, objective 1.5 + 0.5.
        assert!(
            (via_dual.objective - direct.objective).abs() < 1e-9,
            "{}",
            via_dual.objective
        );
        assert!((via_dual.objective - 2.0).abs() < 1e-9);
        assert!((via_dual.x[0] - 0.5).abs() < 1e-9 && (via_dual.x[1] - 0.5).abs() < 1e-9);
        // The row duals are the solved model's; presolve empties this two-row model, so read them
        // on the raw solve, where the dual form's `y` columns map onto both rows.
        let raw = solve(
            &lp,
            &Options {
                dualize: true,
                presolve: crate::lp::simplex::PresolveMode::Off,
                ..Options::default()
            },
        );
        assert_eq!(raw.status, Status::Optimal);
        assert!((raw.objective - 2.0).abs() < 1e-9);
        assert_eq!(raw.row_duals.len(), 2);
    }

    #[test]
    fn a_maximization_model_is_reported_in_its_own_sense() {
        let mut lp = tiny();
        lp.sense = Sense::Maximize;
        lp.obj = vec![-1.0, -2.0]; // max −x − 2y == the same optimum, value −1.5 + 0.5
        let via_dual = solve(
            &lp,
            &Options {
                dualize: true,
                ..Options::default()
            },
        );
        assert_eq!(via_dual.status, Status::Optimal);
        assert!(
            (via_dual.objective - (-1.0)).abs() < 1e-9,
            "{}",
            via_dual.objective
        );
    }
}
