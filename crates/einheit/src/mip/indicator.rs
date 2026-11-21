//! **Indicator constraints** — `z = v ⇒ lo ≤ a·x ≤ hi` for a binary `z` — enforced by the search
//! instead of written as a big-M row (Bonami, Lodi, Tramontani & Wiese 2015, *On mathematical
//! programming with indicator constraints*; Belotti, Bonami, Fischetti, Lodi, Monaci,
//! Nogales-Gómez & Salvagnin 2016, *On handling indicator constraints in mixed integer
//! programming*). An implication whose row is unbounded over the domain has no big-M form at all;
//! only a search that branches on it enforces it.
//!
//! **The representation.** Each finite side of an indicator's row becomes a row of the model the
//! racers search, with a slack column `s ≥ 0` of its own: `a·x − s ≤ hi`, or `a·x + s ≥ lo`. The
//! slack absorbs any violation, so the relaxation ignores the implication until `z` is decided:
//!
//! * **propagation** ([`IndicatorKind`]) fixes `s = 0` once a node fixes `z` at its active value —
//!   the side is then an ordinary row — and fixes `z` at its other value where the side cannot
//!   hold with `s = 0` over the node's box. It runs whenever a side has a slack, with or without
//!   [`Options::propagation`](crate::mip::Options::propagation), which governs the linear rows only;
//! * **branching**: an integral LP point that puts `z` at its active value, in a node that has not
//!   fixed `z`, and breaks the side is split on `z` ([`Branching::Indicator`](crate::mip::Branching)):
//!   one child fixes `z` at its active value, and propagation fixes the slack there;
//! * **verification**: an incumbent is carried back to the model's own columns (the slacks
//!   dropped) and checked against every indicator its `z` switches on.
//!
//! **Coupling** ([`Options::indicator_coupling`](crate::mip::Options::indicator_coupling)): the
//! slack alone lets the relaxation ignore an undecided implication. With coupling on, a side
//! whose largest violation `M` over the bounds the model's rows imply is finite gets the row
//! `s ≤ M·(1 − z)` (`s ≤ M·z` for a side active at 0) — the big-M row, written on the slack so it
//! binds only where `z` leaves the side off — and a side that can never be violated gets `s ≤ 0`.
//! Rows bound a column as well as its own bounds do, so `M` reads the model's bounds tightened
//! by propagating every row once (`solve_model`). At every node, propagation lowers the slack's
//! upper bound to the largest violation over the node's box, so the relaxation tightens as
//! branching does. With [`Options::indicator_big_m_rows`](crate::mip::Options::indicator_big_m_rows)
//! a side with a finite `M` is written as its big-M row instead, `a·x ≤ hi + M·(1 − z)` or its
//! mirror, with no slack, and a side that can never be violated as nothing ([`lower`]). Neither
//! form removes a point that satisfies the indicator, and every side, whatever its form, is still
//! verified at an incumbent and split on at an integral point that breaks it.
//!
//! The rows and slacks are appended once, before the search, so a node changes only bounds.
//! Presolve is not applied to a model with indicators: its MIP mode may substitute a slack out of
//! its row, and the representation needs the slack.

use crate::lp::compensated::Compensated;
use crate::lp::{Model, VarType};

use crate::mip::propagate::{
    BIG, Infeasible, NodeBox, Propagate, ROUNDING_REL, Tolerances, activity,
};

pub use crate::model::{Indicator, IndicatorModel};

/// A side's slack column when [`lower`] wrote it without one: as its big-M row, or as nothing.
const NO_SLACK: u32 = u32::MAX;

/// The indicators as the search reads them: one **side** per finite side of an indicator's row,
/// in flat arrays, each with its terms summed per column and the form [`lower`] wrote it in — a
/// row with a slack column (and a coupling row), its big-M row, or nothing where no point of the
/// bounds breaks it. Every side is verified and split on whatever its form.
#[derive(Debug)]
pub struct Sides {
    /// Columns of the model before the slacks were appended.
    n: usize,
    z: Vec<u32>,
    active: Vec<bool>,
    /// The side's slack column, or [`NO_SLACK`].
    slack: Vec<u32>,
    /// `true`: `a·x ≤ bound`; `false`: `a·x ≥ bound`.
    upper: Vec<bool>,
    bound: Vec<f64>,
    /// The side's own terms (without the slack), one per column, `ptr[k]..ptr[k + 1]`.
    ptr: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<f64>,
    /// For each model column, the sides with a slack it switches or appears in:
    /// `watch_ptr[j]..watch_ptr[j+1]`.
    watch_ptr: Vec<usize>,
    watch: Vec<u32>,
    /// Whether the lowering coupled the sides to their binaries ([`lower`]): the node-local slack
    /// bound is then propagated too.
    coupled: bool,
    /// Sides coupled to their binary by a row: a coupling row on the slack, or the big-M row.
    couplings: usize,
    /// Sides written with a slack column.
    slacks: usize,
}

impl Sides {
    /// Sides in this set.
    #[must_use]
    pub fn len(&self) -> usize {
        self.z.len()
    }

    /// Whether the set has no side.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.z.is_empty()
    }

    /// Columns of the model the indicators are over (the slacks come after them).
    #[must_use]
    pub fn model_cols(&self) -> usize {
        self.n
    }

    /// Sides the lowering coupled to their binary by a row: a coupling row `s ≤ M·(1 − z)` on the
    /// slack, or with [`Coupling::big_m_rows`] the side's big-M row.
    #[must_use]
    pub fn couplings(&self) -> usize {
        self.couplings
    }

    /// Slack columns the lowering appended, one per side it wrote with a slack. Only these sides
    /// are propagated ([`IndicatorKind`]).
    #[must_use]
    pub fn slacks(&self) -> usize {
        self.slacks
    }

    /// The largest amount by which side `k`'s row can be violated over the bounds `lower`,
    /// `upper` (`a·x − hi` for an upper side, `lo − a·x` for a lower one), widened by its rounding
    /// allowance so it is never below the true value; `0` when no point of the bounds violates the
    /// side, and `None` when it is unbounded or beyond [`BIG`].
    fn largest_violation(&self, k: usize, lower: &[f64], upper: &[f64]) -> Option<f64> {
        let (cols, vals) = self.terms(k);
        let b = self.bound[k];
        let mut sum = Compensated::default();
        let mut mag = b.abs();
        for (&j, &a) in cols.iter().zip(vals) {
            let j = j as usize;
            // The side's worst term: the largest `a·x` for an upper side, the smallest otherwise.
            let x = if (a > 0.0) == self.upper[k] {
                upper[j]
            } else {
                lower[j]
            };
            if !x.is_finite() {
                return None;
            }
            let t = a * x;
            sum.add(t);
            mag += t.abs();
        }
        let act = sum.value();
        let worst = if self.upper[k] { act - b } else { b - act };
        if worst <= 0.0 {
            return Some(0.0);
        }
        let widened = worst + ROUNDING_REL * mag;
        (widened.is_finite() && widened <= BIG).then_some(widened)
    }

    fn terms(&self, k: usize) -> (&[u32], &[f64]) {
        let (a, b) = (self.ptr[k], self.ptr[k + 1]);
        (&self.cols[a..b], &self.vals[a..b])
    }

    /// Side `k` as `z = v ⇒ w·x ≤ β`: an upper side's own row, a lower side's negated, with its
    /// switch column and active value. The hull separator reads sides this way.
    pub(crate) fn as_upper(&self, k: usize) -> UpperSide<'_> {
        let (cols, vals) = self.terms(k);
        UpperSide {
            z: self.z[k] as usize,
            active: self.active[k],
            negated: !self.upper[k],
            beta: if self.upper[k] {
                self.bound[k]
            } else {
                -self.bound[k]
            },
            cols,
            vals,
        }
    }

    fn active_value(&self, k: usize) -> f64 {
        if self.active[k] { 1.0 } else { 0.0 }
    }

    /// Whether `x` switches side `k` on: its `z` within `int_tol` of the active value.
    fn switched_on(&self, k: usize, x: &[f64], int_tol: f64) -> bool {
        (x[self.z[k] as usize] - self.active_value(k)).abs() <= int_tol
    }

    /// Whether `x` breaks side `k`'s row itself, beyond the feasibility tolerance on its side.
    fn breaks(&self, k: usize, x: &[f64], feas_tol: f64) -> bool {
        let (cols, vals) = self.terms(k);
        let act: f64 = cols
            .iter()
            .zip(vals)
            .map(|(&j, &a)| a * x[j as usize])
            .sum();
        let b = self.bound[k];
        let tol = feas_tol * b.abs().max(1.0);
        if self.upper[k] {
            act > b + tol
        } else {
            act < b - tol
        }
    }

    /// Whether every indicator holds at `x` (a point over the model's columns, or longer): each
    /// side `x` switches on satisfies its row within the feasibility tolerance.
    #[must_use]
    pub fn hold(&self, x: &[f64], int_tol: f64, feas_tol: f64) -> bool {
        (0..self.len()).all(|k| !self.switched_on(k, x, int_tol) || !self.breaks(k, x, feas_tol))
    }

    /// The first side `x` switches on and breaks, as `(z, open)`: `open` when the node's box
    /// (`lower`, `upper` for `z`, read by `bounds_of`) has not fixed `z`, so a split on `z`
    /// separates the point.
    pub(crate) fn violation(
        &self,
        x: &[f64],
        bounds_of: impl Fn(usize) -> (f64, f64),
        int_tol: f64,
        feas_tol: f64,
    ) -> Option<(usize, bool)> {
        (0..self.len())
            .find(|&k| self.switched_on(k, x, int_tol) && self.breaks(k, x, feas_tol))
            .map(|k| {
                let z = self.z[k] as usize;
                let (lo, hi) = bounds_of(z);
                (z, lo < hi)
            })
    }

    /// `x` over the model's own columns: the slacks dropped.
    #[must_use]
    pub fn strip(&self, x: &[f64]) -> Vec<f64> {
        x[..self.n.min(x.len())].to_vec()
    }
}

/// One indicator side written as `z = v ⇒ w·x ≤ β` ([`Sides::as_upper`]).
pub(crate) struct UpperSide<'s> {
    /// The switch column.
    pub(crate) z: usize,
    /// `true`: the side holds where `z = 1`; `false`: where `z = 0`.
    pub(crate) active: bool,
    /// Whether `w` is the side's row negated (a lower side): `w_j = −vals[j]`.
    pub(crate) negated: bool,
    /// The right-hand side `β`.
    pub(crate) beta: f64,
    /// The row's columns and coefficients as stored (before negation).
    pub(crate) cols: &'s [u32],
    pub(crate) vals: &'s [f64],
}

impl UpperSide<'_> {
    /// `w_j` for the `j`-th term.
    #[inline]
    pub(crate) fn w(&self, i: usize) -> f64 {
        if self.negated {
            -self.vals[i]
        } else {
            self.vals[i]
        }
    }
}

/// How [`lower`] couples each side to its binary ([`Options::indicator_coupling`]).
///
/// [`Options::indicator_coupling`]: crate::mip::Options::indicator_coupling
#[derive(Clone, Copy, Debug)]
pub struct Coupling<'b> {
    /// Lower bounds every feasible point of the model lies in, one per model column: the model's
    /// own, or tighter ones its rows imply.
    pub lower: &'b [f64],
    /// The upper bounds, likewise.
    pub upper: &'b [f64],
    /// Write a side whose largest violation is finite as its big-M row, with no slack
    /// ([`Options::indicator_big_m_rows`]), rather than as a slack and a coupling row.
    ///
    /// [`Options::indicator_big_m_rows`]: crate::mip::Options::indicator_big_m_rows
    pub big_m_rows: bool,
}

/// The form [`lower`] writes a side in.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// A slack column with upper bound `ub` and the side's row; with `Some(M)`, also the coupling
    /// row `s ≤ M·(1 − z)` (`s ≤ M·z` for a side active at 0).
    Slack { ub: f64, couple: Option<f64> },
    /// The side's big-M row over the model's columns and `z`, with `M` its largest violation.
    BigM(f64),
    /// Nothing: no point of the bounds breaks the side.
    Nothing,
}

/// Lower `model`'s indicators into the model the racers search, appended after the model's own
/// columns and rows, which keep their indices. Every finite side of an indicator's row becomes a
/// row with a slack column of its own (continuous, `[0, inf)`, cost 0): `a·x − s ≤ hi`, or
/// `a·x + s ≥ lo`.
///
/// With `coupling`, a side's largest violation `M` over its bounds decides more:
///
/// * `M` finite and positive: the side also gets a coupling row after the side rows,
///   `s + M·z ≤ M` for a side active at 1 and `s − M·z ≤ 0` for one active at 0. With
///   [`Coupling::big_m_rows`] it is written instead as its big-M row over the model's columns and
///   `z`, with no slack: `a·x + M·z ≤ hi + M` for an upper side active at 1, `a·x − M·z ≤ hi` for
///   one active at 0, and `a·x − M·z ≥ lo − M` or `a·x + M·z ≥ lo` for a lower side.
/// * `M ≤ 0`, where no point of the bounds breaks the side: its slack's upper bound is 0, or with
///   [`Coupling::big_m_rows`] the side adds nothing.
/// * `M` unbounded or beyond [`BIG`]: the side keeps its slack, with no coupling row.
///
/// A side's terms are summed per column, `z`'s big-M coefficient with them, so a column appears
/// once in a row. Every side stays in the [`Sides`], whatever its form.
///
/// # Panics
/// When `coupling`'s bounds do not have one entry per model column.
#[must_use]
pub fn lower(model: &IndicatorModel, coupling: Option<Coupling<'_>>) -> (Model, Sides) {
    let lp = &model.lp;
    let (n, m) = (lp.num_cols(), lp.num_rows());
    if let Some(c) = coupling {
        assert!(
            c.lower.len() == n && c.upper.len() == n,
            "coupling bounds need one entry per column"
        );
    }
    let mut sides = Sides {
        n,
        z: Vec::new(),
        active: Vec::new(),
        slack: Vec::new(),
        upper: Vec::new(),
        bound: Vec::new(),
        ptr: vec![0],
        cols: Vec::new(),
        vals: Vec::new(),
        watch_ptr: Vec::new(),
        watch: Vec::new(),
        coupled: coupling.is_some(),
        couplings: 0,
        slacks: 0,
    };
    // Where a column sits among the terms of the side being read, so a repeated column is summed.
    let mut at = vec![usize::MAX; n];
    for ind in &model.indicators {
        for (upper, bound) in [(false, ind.lo), (true, ind.hi)] {
            if !bound.is_finite() {
                continue;
            }
            sides
                .z
                .push(u32::try_from(ind.z).expect("column index outgrew u32"));
            sides.active.push(ind.active);
            sides.slack.push(NO_SLACK);
            sides.upper.push(upper);
            sides.bound.push(bound);
            let start = sides.cols.len();
            for (&j, &a) in ind.cols.iter().zip(&ind.vals) {
                if a == 0.0 {
                    continue;
                }
                if at[j] == usize::MAX {
                    at[j] = sides.cols.len();
                    sides
                        .cols
                        .push(u32::try_from(j).expect("column index outgrew u32"));
                    sides.vals.push(a);
                } else {
                    sides.vals[at[j]] += a;
                }
            }
            // Forget the positions, and drop a column whose terms cancel.
            let mut kept = start;
            for r in start..sides.cols.len() {
                let (j, a) = (sides.cols[r], sides.vals[r]);
                at[j as usize] = usize::MAX;
                if a != 0.0 {
                    sides.cols[kept] = j;
                    sides.vals[kept] = a;
                    kept += 1;
                }
            }
            sides.cols.truncate(kept);
            sides.vals.truncate(kept);
            sides.ptr.push(kept);
        }
    }
    let s = sides.len();

    let form: Vec<Form> = (0..s)
        .map(|k| {
            let Some(c) = coupling else {
                return Form::Slack {
                    ub: f64::INFINITY,
                    couple: None,
                };
            };
            match (sides.largest_violation(k, c.lower, c.upper), c.big_m_rows) {
                (None, _) => Form::Slack {
                    ub: f64::INFINITY,
                    couple: None,
                },
                (Some(v), false) if v <= 0.0 => Form::Slack {
                    ub: 0.0,
                    couple: None,
                },
                (Some(v), false) => Form::Slack {
                    ub: f64::INFINITY,
                    couple: Some(v),
                },
                (Some(v), true) if v <= 0.0 => Form::Nothing,
                (Some(v), true) => Form::BigM(v),
            }
        })
        .collect();
    // Side k's row is `m + row[k]`, in the sides' order, and a coupling row `m + rows + crow[k]`
    // after them all; its slack is column `n + slacks` in the sides' order.
    let (mut row, mut crow) = (vec![usize::MAX; s], vec![usize::MAX; s]);
    let (mut rows, mut crows) = (0, 0);
    for k in 0..s {
        match form[k] {
            Form::Nothing => continue,
            Form::BigM(_) => sides.couplings += 1,
            Form::Slack { couple, .. } => {
                if couple.is_some() {
                    crow[k] = crows;
                    crows += 1;
                    sides.couplings += 1;
                }
                sides.slack[k] = u32::try_from(n + sides.slacks).expect("column index outgrew u32");
                sides.slacks += 1;
            }
        }
        row[k] = rows;
        rows += 1;
    }
    // `z`'s coefficient in side k's big-M row: `+M` where the side and its active value agree
    // (an upper side active at 1, a lower side active at 0), `−M` otherwise.
    let switch = |k: usize| match form[k] {
        Form::BigM(v) if sides.upper[k] == sides.active[k] => Some(v),
        Form::BigM(v) => Some(-v),
        _ => None,
    };

    // The model's columns gain their entries in the side rows, after their own and in row order:
    // the side's terms, and in a big-M row the switch's coefficient, summed with its own term
    // when the side's row holds `z`. Then a switch its entries in the coupling rows.
    let mut extra: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for k in (0..s).filter(|&k| row[k] != usize::MAX) {
        let i = m + row[k];
        let z = sides.z[k] as usize;
        let mut c = switch(k);
        let (cols, vals) = sides.terms(k);
        for (&j, &a) in cols.iter().zip(vals) {
            let j = j as usize;
            let a = match c {
                Some(cz) if j == z => {
                    c = None;
                    a + cz
                }
                _ => a,
            };
            if a != 0.0 {
                extra[j].push((i, a));
            }
        }
        if let Some(cz) = c {
            extra[z].push((i, cz));
        }
    }
    for k in (0..s).filter(|&k| crow[k] != usize::MAX) {
        if let Form::Slack {
            couple: Some(big_m),
            ..
        } = form[k]
        {
            // `s + M·z ≤ M` (active at 1) or `s − M·z ≤ 0` (active at 0).
            let a = if sides.active[k] { big_m } else { -big_m };
            extra[sides.z[k] as usize].push((m + rows + crow[k], a));
        }
    }
    let side_nnz: usize = extra.iter().map(Vec::len).sum();
    let mut ext = Model {
        name: lp.name.clone(),
        sense: lp.sense,
        obj: lp.obj.clone(),
        obj_offset: lp.obj_offset,
        col_ptr: Vec::with_capacity(n + sides.slacks + 1),
        row_idx: Vec::with_capacity(lp.nnz() + side_nnz + sides.slacks + crows),
        val: Vec::with_capacity(lp.nnz() + side_nnz + sides.slacks + crows),
        col_lower: lp.col_lower.clone(),
        col_upper: lp.col_upper.clone(),
        row_lower: lp.row_lower.clone(),
        row_upper: lp.row_upper.clone(),
        col_type: lp.col_type.clone(),
        col_names: lp.col_names.clone(),
        row_names: lp.row_names.clone(),
    };
    ext.col_ptr.push(0);
    for (j, more) in extra.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            ext.row_idx.push(lp.row_idx[k]);
            ext.val.push(lp.val[k]);
        }
        for &(i, a) in more {
            ext.row_idx.push(i);
            ext.val.push(a);
        }
        ext.col_ptr.push(ext.row_idx.len());
    }
    let names = lp.col_names.len() == n;
    for k in 0..s {
        let Form::Slack { ub, .. } = form[k] else {
            continue;
        };
        // `a·x − s ≤ hi` or `a·x + s ≥ lo`, then the slack's entry in its coupling row.
        ext.row_idx.push(m + row[k]);
        ext.val.push(if sides.upper[k] { -1.0 } else { 1.0 });
        if crow[k] != usize::MAX {
            ext.row_idx.push(m + rows + crow[k]);
            ext.val.push(1.0);
        }
        ext.col_ptr.push(ext.row_idx.len());
        ext.obj.push(0.0);
        ext.col_lower.push(0.0);
        ext.col_upper.push(ub);
        if !ext.col_type.is_empty() {
            ext.col_type.push(VarType::Continuous);
        }
        if names {
            ext.col_names.push(format!("indicator_slack{k}"));
        }
    }
    let row_names = lp.row_names.len() == m;
    for k in (0..s).filter(|&k| row[k] != usize::MAX) {
        // A big-M row's side moves by `M` where `z = 1` leaves it off: an upper side active at 0
        // and a lower side active at 1 keep their bound.
        let shift = match form[k] {
            Form::BigM(v) if sides.active[k] => v,
            _ => 0.0,
        };
        let (lo, hi) = if sides.upper[k] {
            (f64::NEG_INFINITY, sides.bound[k] + shift)
        } else {
            (sides.bound[k] - shift, f64::INFINITY)
        };
        ext.row_lower.push(lo);
        ext.row_upper.push(hi);
        if row_names {
            ext.row_names.push(format!("indicator{k}"));
        }
    }
    for k in (0..s).filter(|&k| crow[k] != usize::MAX) {
        let Form::Slack {
            couple: Some(big_m),
            ..
        } = form[k]
        else {
            continue;
        };
        ext.row_lower.push(f64::NEG_INFINITY);
        ext.row_upper
            .push(if sides.active[k] { big_m } else { 0.0 });
        if row_names {
            ext.row_names.push(format!("indicator_coupling{k}"));
        }
    }

    // Each model column's sides with a slack: the ones it switches, then the ones it appears in.
    let mut watched: Vec<Vec<u32>> = vec![Vec::new(); n];
    for k in (0..s).filter(|&k| sides.slack[k] != NO_SLACK) {
        let k32 = u32::try_from(k).expect("side index outgrew u32");
        watched[sides.z[k] as usize].push(k32);
        let (cols, _) = sides.terms(k);
        for &j in cols {
            let list = &mut watched[j as usize];
            if list.last() != Some(&k32) {
                list.push(k32);
            }
        }
    }
    sides.watch_ptr.push(0);
    for list in &watched {
        sides.watch.extend_from_slice(list);
        sides.watch_ptr.push(sides.watch.len());
    }
    (ext, sides)
}

/// Indicators as a constraint kind ([`Propagate`]): a changed column queues the sides it switches
/// or appears in, and each queued side is propagated. Only the sides [`lower`] wrote with a slack
/// are this kind's; a big-M row is a linear row of the searched model, and a side written as
/// nothing needs nothing.
///
/// * A side whose `z` the box fixes at its active value gets its slack fixed at `0`. This is what
///   makes the side a row: it is never skipped, and it spends none of the work budget.
/// * A side whose `z` is not fixed, whose row the box cannot meet with a zero slack — its minimum
///   activity above an upper side, or its maximum below a lower one, beyond the feasibility
///   tolerance on the side — gets `z` fixed at its other value. This reads the row's activity and
///   is charged to the work budget, and skipped once it is spent.
/// * With coupling ([`lower`]), the same read also lowers the slack's upper bound to the side's
///   largest violation over the box: no point of the node needs a larger slack. Like every
///   derived bound, one beyond [`BIG`] is not applied ([`NodeBox::tighten`]).
#[derive(Debug)]
pub struct IndicatorKind<'r> {
    sides: &'r Sides,
    queue: Vec<u32>,
    head: usize,
    queued: Vec<bool>,
    /// How far into the box's change log this kind has read, and under which load.
    seen: usize,
    generation: u64,
    /// Slacks fixed at zero and switches fixed off, over the kind's life.
    pub fixings: u64,
    /// Slack upper bounds lowered to the node's largest violation (coupling only).
    pub slack_bounds: u64,
}

impl<'r> IndicatorKind<'r> {
    /// The kind over `sides`.
    #[must_use]
    pub fn new(sides: &'r Sides) -> Self {
        IndicatorKind {
            sides,
            queue: Vec::with_capacity(sides.len()),
            head: 0,
            queued: vec![false; sides.len()],
            seen: 0,
            generation: u64::MAX,
            fixings: 0,
            slack_bounds: 0,
        }
    }

    /// Queue every side with a slack (the root, where nothing has changed yet).
    pub fn seed_all(&mut self) {
        for k in 0..self.sides.len() {
            if self.sides.slack[k] != NO_SLACK {
                self.enqueue(k);
            }
        }
    }

    fn enqueue(&mut self, k: usize) {
        if !self.queued[k] {
            self.queued[k] = true;
            self.queue
                .push(u32::try_from(k).expect("side index outgrew u32"));
        }
    }

    /// Queue the sides of every model column the box logged since this kind last read it.
    fn take_changes(&mut self, nb: &NodeBox) {
        if self.generation != nb.generation() {
            self.generation = nb.generation();
            self.seen = 0;
        }
        let changed = nb.changed();
        while self.seen < changed.len() {
            let j = changed[self.seen] as usize;
            self.seen += 1;
            if j < self.sides.n {
                for w in self.sides.watch_ptr[j]..self.sides.watch_ptr[j + 1] {
                    let k = self.sides.watch[w] as usize;
                    if !self.queued[k] {
                        self.queued[k] = true;
                        self.queue.push(self.sides.watch[w]);
                    }
                }
            }
        }
    }

    fn clear_queue(&mut self) {
        for &k in &self.queue[self.head..] {
            self.queued[k as usize] = false;
        }
        self.queue.clear();
        self.head = 0;
    }

    /// Take every change the box logged as read and drop the queue: the box was restored to one
    /// this kind had already propagated ([`NodeBox::undo_to`]).
    pub(crate) fn skip_changes(&mut self, nb: &NodeBox) {
        self.generation = nb.generation();
        self.seen = nb.changed().len();
        self.clear_queue();
    }

    fn side(
        &mut self,
        k: usize,
        nb: &mut NodeBox,
        tol: Tolerances,
        work: &mut u64,
    ) -> Result<(), Infeasible> {
        let sides = self.sides;
        debug_assert_ne!(
            sides.slack[k], NO_SLACK,
            "only a side with a slack is queued"
        );
        let z = sides.z[k] as usize;
        let on = sides.active_value(k);
        let (lo, hi) = (nb.lower()[z], nb.upper()[z]);
        if lo == on && hi == on {
            let s = sides.slack[k] as usize;
            if nb.upper()[s] > 0.0 && nb.tighten(s, 0.0, 0.0, tol)? {
                self.fixings += 1;
            }
            return Ok(());
        }
        if lo == hi || *work == 0 {
            // Fixed at its other value (the side imposes nothing), or out of budget.
            return Ok(());
        }
        let (cols, vals) = sides.terms(k);
        *work = work.saturating_sub(cols.len() as u64);
        let act = activity(nb, cols, vals);
        let b = sides.bound[k];
        let side_tol = tol.feas * b.abs().max(1.0);
        let cannot = if sides.upper[k] {
            act.min() > b + side_tol
        } else {
            act.max() < b - side_tol
        };
        if cannot {
            let off = 1.0 - on;
            if nb.tighten(z, off, off, tol)? {
                self.fixings += 1;
            }
            return Ok(());
        }
        if sides.coupled {
            let worst = if sides.upper[k] {
                act.max() - b
            } else {
                b - act.min()
            };
            let mag = if sides.upper[k] {
                act.mag_max
            } else {
                act.mag_min
            } + b.abs();
            let s = sides.slack[k] as usize;
            let bound = if worst <= 0.0 {
                0.0
            } else {
                worst + ROUNDING_REL * mag
            };
            if nb.tighten(s, 0.0, bound, tol)? {
                self.slack_bounds += 1;
            }
        }
        Ok(())
    }
}

impl Propagate for IndicatorKind<'_> {
    fn propagate(
        &mut self,
        _lp: &Model,
        nb: &mut NodeBox,
        tol: Tolerances,
        work: &mut u64,
    ) -> Result<(), Infeasible> {
        self.take_changes(nb);
        while self.head < self.queue.len() {
            let k = self.queue[self.head] as usize;
            self.head += 1;
            self.queued[k] = false;
            if let Err(e) = self.side(k, nb, tol, work) {
                self.clear_queue();
                return Err(e);
            }
            self.take_changes(nb);
        }
        self.clear_queue();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::Sense;
    use crate::model::ModelBuilder;

    /// Coupling read from the model's own bounds, each side with a slack and a coupling row.
    fn own(m: &IndicatorModel) -> Option<Coupling<'_>> {
        Some(Coupling {
            lower: &m.lp.col_lower,
            upper: &m.lp.col_upper,
            big_m_rows: false,
        })
    }

    /// The same, a bounded side written as its big-M row.
    fn big(m: &IndicatorModel) -> Option<Coupling<'_>> {
        Some(Coupling {
            big_m_rows: true,
            ..own(m).expect("coupled")
        })
    }

    /// `b` binary, `x ≥ 0` free above, one row `x ≤ 10`, and `b = 1 ⇒ 2 ≤ x ≤ 5`.
    fn model() -> IndicatorModel {
        let mut builder = ModelBuilder::new();
        builder.sense(Sense::Maximize);
        let b = builder.add_var("b", 1.0, 0.0, 1.0);
        let x = builder.add_var("x", 1.0, 0.0, f64::INFINITY);
        builder.add_constraint("cap", &[(x, 1.0)], f64::NEG_INFINITY, 10.0);
        let _ = b;
        let mut lp = builder.build().unwrap();
        lp.col_type = vec![VarType::Binary, VarType::Continuous];
        IndicatorModel {
            lp,
            indicators: vec![Indicator {
                z: 0,
                active: true,
                cols: vec![1],
                vals: vec![1.0],
                lo: 2.0,
                hi: 5.0,
            }],
        }
    }

    fn tol() -> Tolerances {
        Tolerances {
            feas: 1e-6,
            int: 1e-6,
        }
    }

    #[test]
    fn uncoupled_every_finite_side_gets_a_slack_column_and_a_row() {
        let (ext, sides) = lower(&model(), None);
        assert_eq!((ext.num_cols(), ext.num_rows()), (4, 3));
        assert_eq!(sides.len(), 2);
        // The model's columns keep their indices and their own rows; the slacks follow them.
        assert_eq!(&ext.col_lower[2..], &[0.0, 0.0]);
        assert_eq!(&ext.col_upper[2..], &[f64::INFINITY, f64::INFINITY]);
        assert!(!ext.is_integer(2) && !ext.is_integer(3));
        // x + s0 ≥ 2 and x − s1 ≤ 5.
        assert_eq!(&ext.row_lower[1..], &[2.0, f64::NEG_INFINITY]);
        assert_eq!(&ext.row_upper[1..], &[f64::INFINITY, 5.0]);
        assert_eq!(col(&ext, 1), vec![(0, 1.0), (1, 1.0), (2, 1.0)]);
        assert_eq!(col(&ext, 2), vec![(1, 1.0)]);
        assert_eq!(col(&ext, 3), vec![(2, -1.0)]);
        // A point is carried back by dropping the slacks.
        assert_eq!(sides.strip(&[1.0, 7.0, 0.0, 2.0]), vec![1.0, 7.0]);
    }

    #[test]
    fn an_indicator_holds_where_its_switch_is_off_or_its_row_is_met() {
        let (_, sides) = lower(&model(), None);
        assert!(sides.hold(&[1.0, 4.0], 1e-6, 1e-6));
        assert!(sides.hold(&[0.0, 9.0], 1e-6, 1e-6));
        assert!(!sides.hold(&[1.0, 9.0], 1e-6, 1e-6));
        assert!(!sides.hold(&[1.0, 1.0], 1e-6, 1e-6));
        let open = |_: usize| (0.0, 1.0);
        let fixed = |_: usize| (1.0, 1.0);
        assert_eq!(
            sides.violation(&[1.0, 9.0], open, 1e-6, 1e-6),
            Some((0, true))
        );
        assert_eq!(
            sides.violation(&[1.0, 9.0], fixed, 1e-6, 1e-6),
            Some((0, false))
        );
        assert_eq!(sides.violation(&[0.0, 9.0], open, 1e-6, 1e-6), None);
    }

    #[test]
    fn a_switch_fixed_on_zeroes_the_slacks() {
        let (ext, sides) = lower(&model(), None);
        let mut nb = NodeBox::new(&ext);
        let mut kind = IndicatorKind::new(&sides);
        nb.load(&[(0, 1.0, 1.0)]);
        nb.touch(0);
        let mut work = 0; // the slack is fixed with no budget left
        kind.propagate(&ext, &mut nb, tol(), &mut work).unwrap();
        assert_eq!((nb.upper()[2], nb.upper()[3]), (0.0, 0.0));
        assert_eq!(kind.fixings, 2);
    }

    #[test]
    fn a_row_the_box_cannot_meet_switches_the_indicator_off() {
        let (ext, sides) = lower(&model(), None);
        let mut nb = NodeBox::new(&ext);
        let mut kind = IndicatorKind::new(&sides);
        // x ≥ 6 in this box: x ≤ 5 cannot hold, so b = 0.
        nb.load(&[(1, 6.0, 10.0)]);
        nb.touch(1);
        let mut work = 100;
        kind.propagate(&ext, &mut nb, tol(), &mut work).unwrap();
        assert_eq!((nb.lower()[0], nb.upper()[0]), (0.0, 0.0));
        // Out of budget, it is left to branching.
        let mut nb = NodeBox::new(&ext);
        nb.load(&[(1, 6.0, 10.0)]);
        nb.touch(1);
        let mut work = 0;
        IndicatorKind::new(&sides)
            .propagate(&ext, &mut nb, tol(), &mut work)
            .unwrap();
        assert_eq!(nb.upper()[0], 1.0);
    }

    /// Column `j`'s entries as `(row, value)`.
    fn col(lp: &Model, j: usize) -> Vec<(usize, f64)> {
        (lp.col_ptr[j]..lp.col_ptr[j + 1])
            .map(|k| (lp.row_idx[k], lp.val[k]))
            .collect()
    }

    /// Whether `x` meets row `i` of `lp` within `tol`.
    fn meets(lp: &Model, i: usize, x: &[f64], tol: f64) -> bool {
        let act: f64 = (0..lp.num_cols())
            .flat_map(|j| (lp.col_ptr[j]..lp.col_ptr[j + 1]).map(move |k| (j, k)))
            .filter(|&(_, k)| lp.row_idx[k] == i)
            .map(|(j, k)| lp.val[k] * x[j])
            .sum();
        act >= lp.row_lower[i] - tol && act <= lp.row_upper[i] + tol
    }

    #[test]
    fn coupling_writes_the_big_m_row_on_the_slack_of_a_bounded_side() {
        // b = 1 ⇒ 2 ≤ x ≤ 5 over x ∈ [0, inf): the lower side's largest violation is 2 − 0, the
        // upper side's is unbounded.
        let m = model();
        let (ext, sides) = lower(&m, own(&m));
        assert_eq!((sides.couplings(), sides.slacks()), (1, 2));
        assert_eq!((ext.num_cols(), ext.num_rows()), (4, 4));
        // Row 3: s0 + M·b ≤ M, i.e. s0 ≤ M·(1 − b), with M the largest violation 2 widened by its
        // rounding allowance: never below the true value, never by more than the allowance.
        let big_m = ext.row_upper[3];
        assert!((2.0..=2.0 + 1e-10).contains(&big_m), "{big_m}");
        assert_eq!(ext.row_lower[3], f64::NEG_INFINITY);
        assert_eq!(col(&ext, 0), vec![(3, big_m)]);
        assert_eq!(col(&ext, 2), vec![(1, 1.0), (3, 1.0)]);
        assert_eq!(col(&ext, 3), vec![(2, -1.0)]);
        assert_eq!(ext.col_upper[3], f64::INFINITY);
        // Off, the model is the uncoupled one.
        let (plain, plain_sides) = lower(&model(), None);
        assert_eq!((plain.num_rows(), plain_sides.couplings()), (3, 0));
    }

    #[test]
    fn a_side_no_point_of_the_box_violates_gets_a_zero_slack_and_no_row() {
        let mut m = model();
        m.lp.col_upper[1] = 4.0; // x ≤ 4 never breaks x ≤ 5
        let (ext, sides) = lower(&m, own(&m));
        assert_eq!(sides.couplings(), 1); // the lower side still couples
        assert_eq!(ext.col_upper[3], 0.0);
        assert_eq!(ext.num_rows(), 4);
    }

    #[test]
    fn a_largest_violation_beyond_big_is_neither_a_row_nor_a_slack_bound() {
        // x ≤ 1e12 breaks x ≤ 5 by up to 1e12: no coupling row and no big-M row at lowering, and
        // no slack bound at a node whose box still reaches it.
        let mut m = model();
        m.lp.col_upper[1] = 1e12;
        m.indicators[0].lo = f64::NEG_INFINITY;
        for coupling in [own(&m), big(&m)] {
            let (ext, sides) = lower(&m, coupling);
            assert_eq!(
                (sides.couplings(), sides.slacks(), ext.num_rows()),
                (0, 1, 2)
            );
            let mut nb = NodeBox::new(&ext);
            nb.load(&[(1, 0.0, 1e11)]);
            nb.touch(1);
            let mut work = 100;
            let mut kind = IndicatorKind::new(&sides);
            kind.propagate(&ext, &mut nb, tol(), &mut work).unwrap();
            assert_eq!(nb.upper()[2], f64::INFINITY);
            assert_eq!(kind.slack_bounds, 0);
        }
    }

    #[test]
    fn coupling_lowers_the_slack_bound_to_the_nodes_largest_violation() {
        let mut m = model();
        m.lp.col_upper[1] = 50.0;
        let (ext, sides) = lower(&m, own(&m));
        let mut nb = NodeBox::new(&ext);
        let mut kind = IndicatorKind::new(&sides);
        // x ∈ [0, 7] at this node: the upper side breaks by at most 2.
        nb.load(&[(1, 0.0, 7.0)]);
        nb.touch(1);
        let mut work = 100;
        kind.propagate(&ext, &mut nb, tol(), &mut work).unwrap();
        assert!((nb.upper()[3] - 2.0).abs() < 1e-9, "{}", nb.upper()[3]);
        assert!(kind.slack_bounds >= 1);
        // Uncoupled, the slack keeps its bound.
        let (ext, sides) = lower(&m, None);
        let mut nb = NodeBox::new(&ext);
        nb.load(&[(1, 0.0, 7.0)]);
        nb.touch(1);
        let mut work = 100;
        IndicatorKind::new(&sides)
            .propagate(&ext, &mut nb, tol(), &mut work)
            .unwrap();
        assert_eq!(nb.upper()[3], f64::INFINITY);
    }

    #[test]
    fn big_m_rows_write_a_bounded_side_as_its_row_and_keep_the_slack_of_an_unbounded_one() {
        // b = 1 ⇒ 2 ≤ x ≤ 5 over x ∈ [0, inf): the lower side's largest violation is 2 − 0, the
        // upper side's is unbounded.
        let m = model();
        let (ext, sides) = lower(&m, big(&m));
        assert_eq!((sides.len(), sides.couplings(), sides.slacks()), (2, 1, 1));
        // One slack column, for the upper side, and one row per side.
        assert_eq!((ext.num_cols(), ext.num_rows()), (3, 3));
        // Row 1: x − M·b ≥ 2 − M, i.e. x ≥ 2 − M·(1 − b), with M the largest violation 2 widened
        // by its rounding allowance.
        let b = col(&ext, 0);
        assert_eq!((b.len(), b[0].0), (1, 1), "{b:?}");
        let big_m = -b[0].1;
        assert!((2.0..=2.0 + 1e-10).contains(&big_m), "{big_m}");
        assert_eq!(
            (ext.row_lower[1], ext.row_upper[1]),
            (2.0 - big_m, f64::INFINITY)
        );
        assert_eq!(col(&ext, 1), vec![(0, 1.0), (1, 1.0), (2, 1.0)]);
        // Row 2: x − s ≤ 5, the upper side's row with its slack.
        assert_eq!(col(&ext, 2), vec![(2, -1.0)]);
        assert_eq!(
            (ext.row_lower[2], ext.row_upper[2]),
            (f64::NEG_INFINITY, 5.0)
        );
        assert_eq!((ext.col_lower[2], ext.col_upper[2]), (0.0, f64::INFINITY));
    }

    #[test]
    fn a_big_m_row_is_the_side_where_its_switch_is_on_and_holds_the_box_where_it_is_off() {
        // Every form: an upper side x ≤ 2 and a lower side x ≥ 1, active at 1 and at 0, over
        // x ∈ [−3, 7]. Each side is bounded, so it is one row and no column.
        for active in [true, false] {
            for (lo, hi) in [(f64::NEG_INFINITY, 2.0), (1.0, f64::INFINITY)] {
                let mut m = model();
                m.lp.col_lower[1] = -3.0;
                m.lp.col_upper[1] = 7.0;
                m.indicators[0].active = active;
                m.indicators[0].lo = lo;
                m.indicators[0].hi = hi;
                let (ext, sides) = lower(&m, big(&m));
                let case = format!("active {active}, {lo} ≤ x ≤ {hi}");
                assert_eq!((ext.num_cols(), ext.num_rows()), (2, 2), "{case}");
                assert_eq!((sides.couplings(), sides.slacks()), (1, 0), "{case}");
                let on = if active { 1.0 } else { 0.0 };
                for step in 0..=40 {
                    let x = -3.0 + 0.25 * f64::from(step);
                    for b in [0.0, 1.0] {
                        let want = b != on || (lo <= x && x <= hi);
                        assert_eq!(meets(&ext, 1, &[b, x], 1e-9), want, "{case}: b {b}, x {x}");
                    }
                }
            }
        }
    }

    #[test]
    fn with_big_m_rows_a_side_no_point_of_the_bounds_violates_adds_nothing() {
        let mut m = model();
        m.lp.col_upper[1] = 4.0; // x ≤ 4 never breaks x ≤ 5
        let (ext, sides) = lower(&m, big(&m));
        // The lower side is its big-M row; the upper side adds no row and no column.
        assert_eq!((sides.len(), sides.couplings(), sides.slacks()), (2, 1, 0));
        assert_eq!((ext.num_cols(), ext.num_rows()), (2, 2));
        // Both are still verified.
        assert!(sides.hold(&[1.0, 4.0], 1e-6, 1e-6));
        assert!(!sides.hold(&[1.0, 1.0], 1e-6, 1e-6));
    }

    #[test]
    fn every_side_is_verified_and_split_on_whatever_its_form() {
        // x ≤ 50: both sides are bounded, so with big-M rows neither has a slack.
        let mut m = model();
        m.lp.col_upper[1] = 50.0;
        let (_, sides) = lower(&m, big(&m));
        assert_eq!((sides.couplings(), sides.slacks()), (2, 0));
        assert!(sides.hold(&[1.0, 4.0], 1e-6, 1e-6));
        assert!(sides.hold(&[0.0, 9.0], 1e-6, 1e-6));
        assert!(!sides.hold(&[1.0, 9.0], 1e-6, 1e-6));
        assert!(!sides.hold(&[1.0, 1.0], 1e-6, 1e-6));
        let open = |_: usize| (0.0, 1.0);
        assert_eq!(
            sides.violation(&[1.0, 9.0], open, 1e-6, 1e-6),
            Some((0, true))
        );
        assert_eq!(sides.violation(&[0.0, 9.0], open, 1e-6, 1e-6), None);
    }

    #[test]
    fn a_side_over_its_own_switch_has_one_switch_entry() {
        // b = 1 ⇒ x + 2b ≤ 5 over x ∈ [0, 10]: M = 10 + 2 − 5 = 7, and the big-M row is
        // x + (2 + M)·b ≤ 5 + M, with b's term and its big-M coefficient summed.
        let mut m = model();
        m.lp.col_upper[1] = 10.0;
        m.indicators[0] = Indicator {
            z: 0,
            active: true,
            cols: vec![1, 0],
            vals: vec![1.0, 2.0],
            lo: f64::NEG_INFINITY,
            hi: 5.0,
        };
        let (ext, sides) = lower(&m, big(&m));
        assert_eq!(
            (ext.num_cols(), ext.num_rows(), sides.couplings()),
            (2, 2, 1)
        );
        let b = col(&ext, 0);
        assert_eq!(b.len(), 1, "{b:?}");
        assert!((b[0].1 - 9.0).abs() < 1e-9, "{b:?}");
        for step in 0..=40 {
            let x = 0.25 * f64::from(step);
            assert_eq!(meets(&ext, 1, &[1.0, x], 1e-9), x <= 3.0, "x {x}");
            assert!(meets(&ext, 1, &[0.0, x], 1e-9), "x {x}");
        }
    }

    #[test]
    fn a_column_repeated_in_a_side_is_one_term() {
        // b = 1 ⇒ 2 ≤ x + 1.5·x ≤ 5: one entry of 2.5 for x in each side's row.
        let mut m = model();
        m.indicators[0].cols = vec![1, 1];
        m.indicators[0].vals = vec![1.0, 1.5];
        let (ext, sides) = lower(&m, None);
        assert_eq!(col(&ext, 1), vec![(0, 1.0), (1, 2.5), (2, 2.5)]);
        assert!(sides.hold(&[1.0, 1.9], 1e-6, 1e-6));
        assert!(!sides.hold(&[1.0, 2.1], 1e-6, 1e-6));
    }

    #[test]
    fn only_the_sides_with_a_slack_are_propagated() {
        // With big-M rows the lower side is its row and the upper side kept its slack (column
        // 2): b fixed on fixes that slack, and the kind reads nothing else.
        let m = model();
        let (ext, sides) = lower(&m, big(&m));
        let mut nb = NodeBox::new(&ext);
        let mut kind = IndicatorKind::new(&sides);
        kind.seed_all();
        nb.load(&[(0, 1.0, 1.0)]);
        nb.touch(0);
        let mut work = 100;
        kind.propagate(&ext, &mut nb, tol(), &mut work).unwrap();
        assert_eq!(nb.upper()[2], 0.0);
        assert_eq!(kind.fixings, 1);
    }

    #[test]
    fn with_big_m_rows_an_unbounded_side_keeps_its_node_bound() {
        // x ∈ [0, inf): the upper side keeps its slack (column 2). At a node with x ∈ [0, 7] it
        // breaks by at most 2.
        let m = model();
        let (ext, sides) = lower(&m, big(&m));
        let mut nb = NodeBox::new(&ext);
        let mut kind = IndicatorKind::new(&sides);
        nb.load(&[(1, 0.0, 7.0)]);
        nb.touch(1);
        let mut work = 100;
        kind.propagate(&ext, &mut nb, tol(), &mut work).unwrap();
        assert!((nb.upper()[2] - 2.0).abs() < 1e-9, "{}", nb.upper()[2]);
        assert!(kind.slack_bounds >= 1);
    }
}
