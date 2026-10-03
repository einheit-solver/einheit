//! Aggregated c-MIR (Marchand & Wolsey 2001, "Aggregation and mixed integer rounding to solve
//! MIPs"): the c-MIR function applied to a combination of several original rows, built to
//! eliminate continuous variables, with continuous variables complemented at their **variable
//! bounds** where those are nearer than their simple bounds.
//!
//! A single row of a fixed-charge model rarely carries a useful MIR cut: a flow-conservation row
//! has no integer variable at all, and a capacity row `x ≤ u·y` has no fractional right-hand side.
//! Combining rows moves the integrality into the base row. Starting from one row — as the `≤` of
//! the side the point is nearer, an equation both ways — the heuristic repeats:
//!
//! 1. **Bound substitution.** Each continuous variable `x_j` of the combination is complemented at
//!    the bound nearest its value at the separation point, among its simple bounds and its
//!    variable bounds: two-term rows `a·x_j + b·y ⋚ side` with `y` integer. A variable bound is
//!    used by adding its row to the combination with the multiplier that cancels `x_j`; the row's
//!    logical, complemented at the side the point sits on, is the complemented variable
//!    (`x_j = u·y − x̄_j` for `x_j ≤ u·y`), and the integer `y` joins the base row.
//! 2. **c-MIR.** The combination is complemented and screened for its best divisor in `f64`
//!    (`best_divisor`), then each integer variable inside its box is tried at its other bound,
//!    kept there when that raises the efficacy (`complement_step`). A screen that reaches the
//!    efficacy floor ends the start row's search and the cut is derived exactly.
//! 3. **Aggregation.** Otherwise the continuous variable farthest from all its bounds is
//!    eliminated by adding the tightest other row that contains it, with the multiplier that
//!    cancels it, and the search repeats — at most [`MAX_AGGREGATIONS`] times.
//!
//! **Validity does not depend on the heuristic.** Every combination is handed to the exact core
//! as multipliers over the original rows: [`BaseRow::from_combination`] sums the identity
//! `Σ_i λ_i·(A_i·x − s_i) = 0` exactly for the multipliers actually chosen (an inexact
//! multiplier leaves a tiny residual on the variable it was meant to cancel, relaxed away through
//! its bound), and [`BaseRow::mir_cut_with_rows`] derives the cut and substitutes each logical
//! back through its row exactly, rounding outward. The heuristic only decides which identity to
//! use, so a poor choice costs strength, never validity.

use super::RowView;
use super::gmi::{Scratch, TINY, combination_terms, integral_rows};
use super::mir::{BaseRow, Cut, MirParams, best_divisor, complement_step};
use einheit_lp::Lp;
use std::time::Instant;

/// Rows eliminated into one start row at most. Provisional — not fitted; bounds the work per
/// start row and the density of the base row.
pub const MAX_AGGREGATIONS: usize = 5;

/// Start rows tried per call, tightest first. Provisional — not fitted; bounds a round's screen.
const MAX_START_ROWS: usize = 2000;

/// A row longer than this is never aggregated. Provisional — not fitted; bounds the exact work of
/// one base row.
const MAX_ROW_LEN: usize = 500;

/// A continuous variable within this distance of its nearest bound (simple or variable) is
/// complemented there, never eliminated.
const AT_BOUND: f64 = 1e-6;

/// A variable bound on a continuous column from a two-term row `lo ≤ a·x + b·y ≤ hi` of the
/// model, with `y` integer.
#[derive(Debug, Clone, Copy)]
struct VarBound {
    row: usize,
    /// The integer column.
    y: usize,
    /// The continuous column's coefficient in the row.
    a: f64,
    /// The integer column's coefficient in the row.
    b: f64,
}

/// What the aggregation heuristic reads about a model, built once per root loop: the rows'
/// integrality and every continuous column's variable bounds, in compressed form.
#[derive(Debug)]
pub struct Aggregator {
    row_integral: Vec<bool>,
    /// `vb[vb_ptr[j]..vb_ptr[j + 1]]` are column `j`'s variable bounds.
    vb_ptr: Vec<usize>,
    vb: Vec<VarBound>,
}

impl Aggregator {
    /// Read `lp` (with its rows `rows`).
    #[must_use]
    pub fn new(lp: &Lp, rows: &RowView) -> Self {
        let n = lp.num_cols();
        let two_term = |i: usize| -> Option<(usize, f64, usize, f64)> {
            let (cols, vals) = rows.row(i);
            if cols.len() != 2 {
                return None;
            }
            let (j0, j1) = (cols[0], cols[1]);
            match (lp.is_integer(j0), lp.is_integer(j1)) {
                (false, true) => Some((j0, vals[0], j1, vals[1])),
                (true, false) => Some((j1, vals[1], j0, vals[0])),
                _ => None,
            }
        };
        let mut vb_ptr = vec![0usize; n + 1];
        for i in 0..rows.len() {
            if let Some((j, a, _, _)) = two_term(i)
                && a != 0.0
            {
                vb_ptr[j + 1] += 1;
            }
        }
        for j in 0..n {
            vb_ptr[j + 1] += vb_ptr[j];
        }
        let mut next = vb_ptr[..n].to_vec();
        let mut vb = vec![
            VarBound {
                row: 0,
                y: 0,
                a: 0.0,
                b: 0.0,
            };
            vb_ptr[n]
        ];
        for i in 0..rows.len() {
            if let Some((j, a, y, b)) = two_term(i)
                && a != 0.0
            {
                vb[next[j]] = VarBound { row: i, y, a, b };
                next[j] += 1;
            }
        }
        Aggregator {
            row_integral: integral_rows(lp, rows),
            vb_ptr,
            vb,
        }
    }

    fn bounds_of(&self, j: usize) -> &[VarBound] {
        &self.vb[self.vb_ptr[j]..self.vb_ptr[j + 1]]
    }
}

/// The nearest bound of continuous column `j` at the point: its distance, and the variable bound
/// it comes from (`None` for a simple bound). A variable bound wins a tie with a simple bound: a
/// flow at 0 on a closed arc (`x = 0 = u·y`) substituted through its bound brings the arc's binary
/// into the base row, where the rounding can use it; left at its simple bound, the flow stays a
/// continuous term the relaxation can raise to satisfy the cut without opening the arc.
fn nearest_bound(lp: &Lp, agg: &Aggregator, j: usize, x_star: &[f64]) -> (f64, Option<VarBound>) {
    let x = x_star[j];
    let mut best = ((x - lp.col_lower[j]).min(lp.col_upper[j] - x), None);
    for &v in agg.bounds_of(j) {
        let y = x_star[v.y];
        let (lo, hi) = (lp.row_lower[v.row], lp.row_upper[v.row]);
        // a·x + b·y ≤ hi bounds x above when a > 0 and below when a < 0; ≥ lo the reverse.
        for side in [lo, hi] {
            if !side.is_finite() {
                continue;
            }
            let bound = (side - v.b * y) / v.a;
            let d = (x - bound).abs();
            if d < best.0 || (d == best.0 && best.1.is_none()) {
                best = (d, Some(v));
            }
        }
    }
    best
}

/// Relative slack of row `i` at activity `s`: the distance to its nearest finite side over
/// `max(1, |side|)`; `+∞` for a free row.
fn slack(lp: &Lp, i: usize, s: f64) -> f64 {
    let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
    let mut best = f64::INFINITY;
    if lo.is_finite() {
        best = best.min((s - lo).max(0.0) / lo.abs().max(1.0));
    }
    if hi.is_finite() {
        best = best.min((hi - s).max(0.0) / hi.abs().max(1.0));
    }
    best
}

/// A start row's screened cut: its efficacy, the multipliers over the rows, the divisor, and the
/// variables the complementation step moved to their other bound.
type Screened = (f64, Vec<(usize, f64)>, f64, Vec<usize>);

/// The dense `f64` coefficients of a combination of `lp`'s rows, reused across start rows.
struct Combo {
    alpha: Vec<f64>,
    seen: Vec<bool>,
    touched: Vec<usize>,
}

impl Combo {
    fn load(&mut self, rows: &RowView, lambda: &[(usize, f64)]) {
        for &j in &self.touched {
            self.alpha[j] = 0.0;
            self.seen[j] = false;
        }
        self.touched.clear();
        for &(i, l) in lambda {
            let (cols, vals) = rows.row(i);
            for (&j, &a) in cols.iter().zip(vals) {
                if !self.seen[j] {
                    self.seen[j] = true;
                    self.touched.push(j);
                }
                self.alpha[j] += l * a;
            }
        }
    }

    fn max_abs(&self) -> f64 {
        self.touched
            .iter()
            .map(|&j| self.alpha[j].abs())
            .fold(0.0, f64::max)
    }
}

/// Separate aggregated c-MIR cuts at the point `x_star` of `lp` (whose rows are `rows`, and
/// whose model `agg` was read from). At most `max_cuts` cuts are derived exactly, the
/// best-screened first, and none whose screened efficacy is below `min_efficacy`; work stops at
/// `deadline`. Returns raw candidates for the manager. Deterministic.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn separate_aggregated(
    lp: &Lp,
    rows: &RowView,
    agg: &Aggregator,
    x_star: &[f64],
    params: &MirParams,
    min_efficacy: f64,
    max_cuts: usize,
    deadline: Option<Instant>,
) -> Vec<Cut> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let past = || deadline.is_some_and(|d| Instant::now() >= d);
    let mut s_star = vec![0.0f64; m];
    for (i, s) in s_star.iter_mut().enumerate() {
        let (cols, vals) = rows.row(i);
        *s = cols.iter().zip(vals).map(|(&j, &a)| a * x_star[j]).sum();
    }
    let is_open = |j: usize| lp.col_lower[j] < lp.col_upper[j];
    // Start rows: every row with an unfixed continuous column, tightest first, each taken as
    // the `≤` of the side the point is nearer (multiplier +1 for the upper side, −1 for the
    // lower) and an equation both ways.
    let mut starts: Vec<(f64, usize, f64)> = Vec::new();
    for (i, &si) in s_star.iter().enumerate() {
        let (cols, _) = rows.row(i);
        if cols.is_empty() || cols.len() > MAX_ROW_LEN {
            continue;
        }
        if !cols.iter().any(|&j| !lp.is_integer(j) && is_open(j)) {
            continue;
        }
        let sl = slack(lp, i, si);
        if !sl.is_finite() {
            continue;
        }
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        if lo == hi {
            starts.push((sl, i, 1.0));
            starts.push((sl, i, -1.0));
        } else if hi.is_finite() && (!lo.is_finite() || hi - si <= si - lo) {
            starts.push((sl, i, 1.0));
        } else {
            starts.push((sl, i, -1.0));
        }
    }
    starts.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(b.2.total_cmp(&a.2))
    });
    starts.truncate(MAX_START_ROWS);

    let mut combo = Combo {
        alpha: vec![0.0; n],
        seen: vec![false; n],
        touched: Vec::new(),
    };
    let mut sc = Scratch::new(n);
    let mut lambda: Vec<(usize, f64)> = Vec::with_capacity(MAX_AGGREGATIONS + 1);
    let mut full: Vec<(usize, f64)> = Vec::new();
    // (screened efficacy, multipliers, divisor) of every start row that screened a cut.
    let mut screened: Vec<Screened> = Vec::new();
    for &(_, start, sign) in &starts {
        if past() {
            break;
        }
        lambda.clear();
        lambda.push((start, sign));
        for step in 0..=MAX_AGGREGATIONS {
            combo.load(rows, &lambda);
            let tiny = TINY * combo.max_abs();
            // Bound substitution: a continuous column whose nearest bound is a variable bound is
            // complemented there by adding that bound's row.
            full.clear();
            full.extend_from_slice(&lambda);
            // The column to eliminate next: the continuous one farthest from all its bounds.
            let mut eliminate: Option<(f64, usize)> = None;
            for &j in &combo.touched {
                let a = combo.alpha[j];
                if lp.is_integer(j) || !is_open(j) || a.abs() <= tiny {
                    continue;
                }
                let (dist, vb) = nearest_bound(lp, agg, j, x_star);
                if let Some(v) = vb
                    && full.iter().all(|&(i, _)| i != v.row)
                {
                    full.push((v.row, -a / v.a));
                    continue;
                }
                if dist > AT_BOUND && eliminate.is_none_or(|(d, _)| dist > d) {
                    eliminate = Some((dist, j));
                }
            }
            let Some(b) =
                combination_terms(lp, rows, &full, x_star, &s_star, &agg.row_integral, &mut sc)
            else {
                break;
            };
            // The complementation step starts from the best divisor whatever its efficacy: a
            // row whose cut only separates with some variables at their other bound is kept.
            if sc.terms.iter().any(|t| t.integral)
                && let Some((delta, eff)) =
                    best_divisor(&sc.terms, b, params.cmir_band(), f64::NEG_INFINITY)
            {
                let (_, eff, flips) =
                    complement_step(&mut sc.terms, b, delta, params.cmir_band(), eff);
                if eff >= min_efficacy {
                    screened.push((eff, full.clone(), delta, flips));
                    break;
                }
            }
            if step == MAX_AGGREGATIONS {
                break;
            }
            // Aggregation: eliminate the chosen column through the tightest other row with it.
            let Some((_, j)) = eliminate else {
                break;
            };
            let mut pick: Option<(f64, usize, usize, f64)> = None;
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let (i, a_ij) = (lp.row_idx[k], lp.val[k]);
                let len = rows.row(i).0.len();
                if a_ij == 0.0 || len > MAX_ROW_LEN || full.iter().any(|&(r, _)| r == i) {
                    continue;
                }
                let sl = slack(lp, i, s_star[i]);
                if !sl.is_finite() {
                    continue;
                }
                if pick.is_none_or(|(ps, pl, pi, _)| (sl, len, i) < (ps, pl, pi)) {
                    pick = Some((sl, len, i, a_ij));
                }
            }
            let Some((_, _, i, a_ij)) = pick else {
                break;
            };
            lambda.push((i, -combo.alpha[j] / a_ij));
        }
    }

    // Exact derivation, best-screened first.
    screened.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut out = Vec::new();
    for (_, lam, delta, flips) in screened {
        if out.len() >= max_cuts || past() {
            break;
        }
        let Some(mut base) =
            BaseRow::from_combination(lp, rows, &lam, x_star, &s_star, &agg.row_integral, TINY)
        else {
            continue;
        };
        for col in flips {
            base.flip(lp, col);
        }
        if let Some(cut) = base.mir_cut_with_rows(lp, Some(rows), params, params.cmir_band(), delta)
            && cut.violation(x_star) > 0.0
        {
            out.push(cut);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{LpBuilder, VarType};

    /// A single-node fixed-charge flow set: two arcs into a node with demand 3, each arc's flow
    /// `x_k ≤ 2·y_k` with `y_k` binary. At `x* = (1.5, 1.5)`, `y* = (0.75, 0.75)` no single row
    /// has a MIR cut (the demand row has no integer variable, each capacity row an integral
    /// right-hand side), but the demand row with both capacity bounds substituted is
    /// `2·y_0 + 2·y_1 ≥ 3`, whose MIR cut `y_0 + y_1 ≥ 2` separates.
    fn two_arc_node() -> (Lp, Vec<f64>) {
        arcs_into_node(2.0, 3.0)
    }

    /// Two arcs into a node with demand `demand`, each flow `x_k ≤ cap·y_k`, at the point where
    /// both flows carry half the demand and both capacities are tight.
    fn arcs_into_node(cap: f64, demand: f64) -> (Lp, Vec<f64>) {
        let mut b = LpBuilder::new();
        let x0 = b.add_var("x0", 0.0, 0.0, 10.0);
        let x1 = b.add_var("x1", 0.0, 0.0, 10.0);
        let y0 = b.add_var("y0", 0.0, 0.0, 1.0);
        let y1 = b.add_var("y1", 0.0, 0.0, 1.0);
        b.add_constraint("demand", &[(x0, 1.0), (x1, 1.0)], demand, demand);
        b.add_constraint("cap0", &[(x0, 1.0), (y0, -cap)], f64::NEG_INFINITY, 0.0);
        b.add_constraint("cap1", &[(x1, 1.0), (y1, -cap)], f64::NEG_INFINITY, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
        ];
        let half = demand / 2.0;
        (lp, vec![half, half, half / cap, half / cap])
    }

    /// Every point of `lp` with the binaries at `ys` and the flows on a quarter grid in `[0, 10]`
    /// that satisfies every row, checked against `cut`.
    fn assert_valid_on_grid(lp: &Lp, cut: &Cut, n_flows: usize, n_bin: usize) {
        let rows = RowView::new(lp);
        let grid: Vec<f64> = (0..=40).map(|k| f64::from(k) / 4.0).collect();
        let mut idx = vec![0usize; n_flows];
        for ys in 0..(1u32 << n_bin) {
            loop {
                let mut p: Vec<f64> = idx.iter().map(|&k| grid[k]).collect();
                p.extend((0..n_bin).map(|b| f64::from((ys >> b) & 1)));
                let feasible = (0..rows.len()).all(|i| {
                    let (cols, vals) = rows.row(i);
                    let a: f64 = cols.iter().zip(vals).map(|(&j, &v)| v * p[j]).sum();
                    a >= lp.row_lower[i] - 1e-9 && a <= lp.row_upper[i] + 1e-9
                });
                if feasible {
                    assert!(cut.violation(&p) <= 1e-9, "{cut:?} removes {p:?}");
                }
                let mut d = 0;
                loop {
                    if d == n_flows {
                        break;
                    }
                    idx[d] += 1;
                    if idx[d] < grid.len() {
                        break;
                    }
                    idx[d] = 0;
                    d += 1;
                }
                if d == n_flows {
                    break;
                }
            }
        }
    }

    #[test]
    fn the_variable_bounds_of_a_capacity_row_are_read() {
        let (lp, _) = two_arc_node();
        let rows = RowView::new(&lp);
        let agg = Aggregator::new(&lp, &rows);
        assert_eq!(agg.bounds_of(0).len(), 1);
        assert_eq!(agg.bounds_of(0)[0].row, 1);
        assert_eq!(agg.bounds_of(0)[0].y, 2);
        assert_eq!(
            agg.bounds_of(2).len(),
            0,
            "an integer column has no variable bound"
        );
    }

    #[test]
    fn substituting_variable_bounds_moves_integrality_into_a_flow_row() {
        let (lp, x) = two_arc_node();
        let rows = RowView::new(&lp);
        let agg = Aggregator::new(&lp, &rows);
        let cuts = separate_aggregated(&lp, &rows, &agg, &x, &MirParams::default(), 1e-4, 10, None);
        assert!(
            !cuts.is_empty(),
            "no aggregated cut at the fractional point"
        );
        let cut = &cuts[0];
        assert!(cut.violation(&x) > 0.1, "{cut:?} does not separate x*");
        // Every feasible point of the node (y binary, flows within capacity, demand met) holds.
        for (y0, y1) in [(0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)] {
            for x0 in [0.0, 1.0, 1.5, 2.0] {
                let x1 = 3.0 - x0;
                if x0 <= 2.0 * y0 && x1 <= 2.0 * y1 && x1 >= 0.0 {
                    let p = [x0, x1, y0, y1];
                    assert!(cut.violation(&p) <= 1e-9, "{cut:?} removes {p:?}");
                }
            }
        }
    }

    /// A divisor of 3 with a substituted logical left in the cut: the scaled coefficients are then
    /// not dyadic, and the cut must come through the rational substitution. Two arcs leave a node
    /// of capacity 4.5, each flow `x_k ≤ 3·y_k`, both at 2.25 with both bounds tight. Substituting
    /// the bounds gives `3·y_0 + 3·y_1 − x̄_0 − x̄_1 ≤ 4.5`; at divisor 3 its MIR cut keeps the
    /// slack of each bound at `−2/3`, and substituted back through the bound rows it separates.
    #[test]
    fn a_divisor_that_is_not_a_power_of_two_takes_the_rational_substitution() {
        let mut b = LpBuilder::new();
        let x0 = b.add_var("x0", 0.0, 0.0, 10.0);
        let x1 = b.add_var("x1", 0.0, 0.0, 10.0);
        let y0 = b.add_var("y0", 0.0, 0.0, 1.0);
        let y1 = b.add_var("y1", 0.0, 0.0, 1.0);
        b.add_constraint("capacity", &[(x0, 1.0), (x1, 1.0)], f64::NEG_INFINITY, 4.5);
        b.add_constraint("cap0", &[(x0, 1.0), (y0, -3.0)], f64::NEG_INFINITY, 0.0);
        b.add_constraint("cap1", &[(x1, 1.0), (y1, -3.0)], f64::NEG_INFINITY, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
        ];
        let x = vec![2.25, 2.25, 0.75, 0.75];
        let rows = RowView::new(&lp);
        let agg = Aggregator::new(&lp, &rows);
        let cuts = separate_aggregated(&lp, &rows, &agg, &x, &MirParams::default(), 1e-4, 10, None);
        let sep: Vec<&Cut> = cuts.iter().filter(|c| c.violation(&x) > 0.1).collect();
        assert!(!sep.is_empty(), "no separating cut: {cuts:?}");
        // The substituted slacks put the flows into the cut.
        assert!(
            sep.iter().any(|c| c.cols.iter().any(|&j| j < 2)),
            "no cut carries a flow: {sep:?}"
        );
        for cut in &cuts {
            assert_valid_on_grid(&lp, cut, 2, 2);
        }
    }

    /// A flow reaches the demand node through a transit arc with no variable bound of its own:
    /// `x_1 + x_2 = 3`, `x_2 − x_3 = 0`, `x_1 ≤ 2·y_1`, `x_3 ≤ 2·y_3`. No row and no single
    /// substitution separates the point where all flows are 1.5; eliminating `x_2` through the
    /// transit row gives `x_1 + x_3 = 3` and, with both capacities substituted, the cut.
    #[test]
    fn eliminating_a_continuous_variable_reaches_a_cut_no_single_row_has() {
        let mut b = LpBuilder::new();
        let x1 = b.add_var("x1", 0.0, 0.0, 10.0);
        let x2 = b.add_var("x2", 0.0, 0.0, 10.0);
        let x3 = b.add_var("x3", 0.0, 0.0, 10.0);
        let y1 = b.add_var("y1", 0.0, 0.0, 1.0);
        let y3 = b.add_var("y3", 0.0, 0.0, 1.0);
        b.add_constraint("demand", &[(x1, 1.0), (x2, 1.0)], 3.0, 3.0);
        b.add_constraint("transit", &[(x2, 1.0), (x3, -1.0)], 0.0, 0.0);
        b.add_constraint("cap1", &[(x1, 1.0), (y1, -2.0)], f64::NEG_INFINITY, 0.0);
        b.add_constraint("cap3", &[(x3, 1.0), (y3, -2.0)], f64::NEG_INFINITY, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
        ];
        let x = vec![1.5, 1.5, 1.5, 0.75, 0.75];
        let rows = RowView::new(&lp);
        let agg = Aggregator::new(&lp, &rows);
        let cuts = separate_aggregated(&lp, &rows, &agg, &x, &MirParams::default(), 1e-4, 10, None);
        assert!(
            cuts.iter().any(|c| c.violation(&x) > 0.1),
            "no separating cut: {cuts:?}"
        );
        for cut in &cuts {
            assert_valid_on_grid(&lp, cut, 3, 2);
        }
    }

    /// An equation whose only cut lies in its covering direction: `1.5·y_0 + 2.5·y_1 − 2·w =
    /// 2.625` with `y ∈ {0, 1, 2}²` and `w ∈ [0, 10]`, at `(1.25, 0.5, 0.25)`. The row taken as
    /// its `≤` screens no violated cut at any divisor or complementation; taken as its `≥` it
    /// does. A start row used only in its upper direction misses it.
    #[test]
    fn the_covering_direction_of_an_equation_is_tried() {
        let mut b = LpBuilder::new();
        let y0 = b.add_var("y0", 0.0, 0.0, 2.0);
        let y1 = b.add_var("y1", 0.0, 0.0, 2.0);
        let w = b.add_var("w", 0.0, 0.0, 10.0);
        b.add_constraint("eq", &[(y0, 1.5), (y1, 2.5), (w, -2.0)], 2.625, 2.625);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Integer, VarType::Continuous];
        let x = vec![1.25, 0.5, 0.25];
        let rows = RowView::new(&lp);
        let agg = Aggregator::new(&lp, &rows);
        let cuts = separate_aggregated(&lp, &rows, &agg, &x, &MirParams::default(), 1e-4, 10, None);
        assert!(
            cuts.iter().any(|c| c.violation(&x) > 0.01),
            "no separating cut: {cuts:?}"
        );
        for cut in &cuts {
            for y0 in 0..=2 {
                for y1 in 0..=2 {
                    let w = (1.5 * f64::from(y0) + 2.5 * f64::from(y1) - 2.625) / 2.0;
                    if (0.0..=10.0).contains(&w) {
                        let p = [f64::from(y0), f64::from(y1), w];
                        assert!(cut.violation(&p) <= 1e-9, "{cut:?} removes {p:?}");
                    }
                }
            }
        }
    }

    /// A closed arc's flow is substituted through its variable bound, not left at its simple
    /// bound: three arcs of capacity 2 cover a demand of 3, at `x = (2, 1, 0)`, `y = (1, 0.5, 0)`.
    /// The third arc sits at `x = 0 = 2·y`, a tie between its lower bound and its variable bound.
    /// Through the variable bound the cover cut `y_0 + y_1 + y_2 ≥ 2` carries `y_2`; at the simple
    /// bound the cut carries `x_2` instead, which the relaxation raises to satisfy it without
    /// opening the arc.
    #[test]
    fn a_closed_arc_is_substituted_through_its_variable_bound() {
        let mut b = LpBuilder::new();
        let x: Vec<_> = (0..3)
            .map(|k| b.add_var(format!("x{k}"), 0.0, 0.0, 10.0))
            .collect();
        let y: Vec<_> = (0..3)
            .map(|k| b.add_var(format!("y{k}"), 0.0, 0.0, 1.0))
            .collect();
        b.add_constraint(
            "demand",
            &[(x[0], 1.0), (x[1], 1.0), (x[2], 1.0)],
            3.0,
            f64::INFINITY,
        );
        for k in 0..3 {
            b.add_constraint(
                format!("cap{k}"),
                &[(x[k], 1.0), (y[k], -2.0)],
                f64::NEG_INFINITY,
                0.0,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = [[VarType::Continuous; 3], [VarType::Binary; 3]].concat();
        let point = vec![2.0, 1.0, 0.0, 1.0, 0.5, 0.0];
        let rows = RowView::new(&lp);
        let agg = Aggregator::new(&lp, &rows);
        let cuts = separate_aggregated(
            &lp,
            &rows,
            &agg,
            &point,
            &MirParams::default(),
            1e-4,
            10,
            None,
        );
        let sep: Vec<&Cut> = cuts.iter().filter(|c| c.violation(&point) > 0.1).collect();
        assert!(!sep.is_empty(), "no separating cut: {cuts:?}");
        assert!(
            sep.iter()
                .any(|c| c.cols.contains(&5) && !c.cols.contains(&2)),
            "no cut carries the closed arc's binary in place of its flow: {sep:?}"
        );
        for cut in &cuts {
            assert_valid_on_grid(&lp, cut, 3, 3);
        }
    }
}
