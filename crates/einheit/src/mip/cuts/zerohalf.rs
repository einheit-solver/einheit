//! **Zero-half cuts** at the root: {0, ½}-Chvátal–Gomory cuts (Caprara & Fischetti 1996,
//! *{0, ½}-Chvátal–Gomory cuts*), separated by the heuristic of Koster, Zymolka & Kutschka (2009,
//! *Algorithms to separate {0, ½}-Chvátal–Gomory cuts*).
//!
//! **The cut.** Add a set `R` of integer row sides `a_r·x ≤ b_r` (integer coefficients, integer
//! columns only): `c·x ≤ d` with `c = Σ a_r` and `d = Σ b_r`. Where `c_j` is odd, add the column's
//! lower-bound row `−x_j ≤ −l_j` or its upper-bound row `x_j ≤ u_j`; either makes `c_j` even. When
//! `d` is then odd, halving and rounding down gives `Σ (c_j/2)·x_j ≤ (d − 1)/2`, which every integer
//! point satisfying the rows and the bounds satisfies. At the LP point `x*` its violation is
//! `(1 − σ)/2`, where `σ` is the total slack at `x*` of the rows and bound rows used, so a
//! combination cuts `x*` off exactly when `σ < 1`.
//!
//! **The rows.** A finite side of a model row takes part when its integer columns' coefficients and
//! its right-hand side become integers under a power-of-two scale, which binary floating point
//! applies exactly. A continuous column is relaxed at the bound that keeps the side valid — a
//! positive coefficient at its lower bound, a negative one at its upper — when that bound is finite
//! and the term it moves to the right-hand side is exact; its distance from that bound joins the
//! side's slack. A side whose slack is 1 or more can take part in no violated cut and is left out.
//!
//! **Separation, over GF(2).** Only parities matter for which combinations qualify, so each side is
//! its set of odd columns, the parity of its right-hand side, and its slack. A column at one of its
//! bounds costs nothing to make even: the bound row at that bound has slack 0, so the column leaves
//! the system and the bound's parity is folded into the right-hand side. Every other odd column
//! costs its distance to the nearer bound. Gaussian elimination then removes the columns, the most
//! costly first, the pivot being the side of least slack that holds the column; a combination whose
//! slack reaches 1 is dropped. A combination with odd right-hand side whose slack plus the cost of
//! making its remaining odd columns even stays below 1 is a candidate.
//!
//! **Exactness.** Candidates are derived again from the sides they combine in integer arithmetic,
//! the bound rows chosen there, and the cut's violation is measured on the derived cut. Validity
//! never depends on the LP point, the slacks or the elimination: only on the integer data.

use super::{Cut, RowView};
use crate::lp::Model;
use std::collections::HashSet;
use std::time::Instant;

/// The largest power-of-two scale a side is tried at.
const MAX_SCALE: f64 = 64.0;

/// Coefficients and right-hand sides at or above this magnitude are not used, so every sum the
/// derivation forms stays exact in `i64` and its result exact in `f64`.
const MAX_MAGNITUDE: f64 = 1_099_511_627_776.0; // 2^40

/// A column cost at or below this is a column at its bound.
const ZERO_COST: f64 = 1e-9;

/// A candidate's violation `(1 − σ)/2` must exceed this.
const MIN_VIOLATION: f64 = 1e-6;

/// The sides with least slack the elimination works on. Provisional — not fitted; it bounds the
/// separation's work on large models.
pub const MAX_SIDES: usize = 5_000;

/// One row side in integer form: `Σ coefs·x ≤ rhs` over integer columns.
#[derive(Debug, Clone)]
struct IntSide {
    cols: Vec<u32>,
    coefs: Vec<i64>,
    rhs: i64,
    slack: f64,
}

/// One side or combination of sides over GF(2): its odd costly columns (sorted), the parity of its
/// right-hand side with the zero-cost bound rows folded in, an upper estimate of its slack, and the
/// sides it combines (sorted).
#[derive(Debug, Clone)]
struct Comb {
    odd: Vec<u32>,
    rhs_odd: bool,
    slack: f64,
    origin: Vec<u32>,
}

/// The two bound rows of a column: for each, its slack at the point and the bound's value, or
/// `None` when the bound is infinite or not an exact integer.
#[derive(Debug, Clone, Copy)]
struct Bounds {
    lo: Option<(f64, i64)>,
    hi: Option<(f64, i64)>,
}

impl Bounds {
    fn of(lp: &Model, j: usize, x: f64) -> Bounds {
        let exact = |b: f64| {
            (b.is_finite() && b.fract() == 0.0 && b.abs() < MAX_MAGNITUDE).then_some(b as i64)
        };
        Bounds {
            lo: exact(lp.col_lower[j]).map(|l| ((x - l as f64).max(0.0), l)),
            hi: exact(lp.col_upper[j]).map(|u| ((u as f64 - x).max(0.0), u)),
        }
    }

    /// The cheaper bound row: `(slack, bound, is_upper)`.
    fn cheaper(self) -> Option<(f64, i64, bool)> {
        match (self.lo, self.hi) {
            (Some((sl, l)), Some((su, u))) => Some(if sl <= su {
                (sl, l, false)
            } else {
                (su, u, true)
            }),
            (Some((sl, l)), None) => Some((sl, l, false)),
            (None, Some((su, u))) => Some((su, u, true)),
            (None, None) => None,
        }
    }

    /// The cost of making the column even, and the parity of the bound used; `None` when the
    /// column has no exact bound.
    fn cost(self) -> Option<(f64, bool)> {
        self.cheaper().map(|(s, b, _)| (s, b.rem_euclid(2) == 1))
    }
}

/// The integer form of the side `Σ sign·a·x ≤ sign·rhs` of a row over `cols`/`vals`, or `None`.
fn int_side(
    lp: &Model,
    cols: &[usize],
    vals: &[f64],
    sign: f64,
    rhs: f64,
    x: &[f64],
) -> Option<IntSide> {
    let mut rhs = sign * rhs;
    if rhs.abs() >= MAX_MAGNITUDE {
        return None;
    }
    let mut extra = 0.0;
    let mut int_cols = Vec::new();
    let mut int_vals = Vec::new();
    for (&j, &v) in cols.iter().zip(vals) {
        let a = sign * v;
        if a == 0.0 {
            continue;
        }
        if lp.is_integer(j) {
            int_cols.push(j);
            int_vals.push(a);
            continue;
        }
        // A continuous column, relaxed at the bound that keeps the side valid.
        let (bound, dist) = if a > 0.0 {
            (lp.col_lower[j], x[j] - lp.col_lower[j])
        } else {
            (lp.col_upper[j], lp.col_upper[j] - x[j])
        };
        if !bound.is_finite() {
            return None;
        }
        if bound != 0.0 {
            let t = a * bound;
            if a.fract() != 0.0 || bound.fract() != 0.0 || t.abs() >= MAX_MAGNITUDE {
                return None;
            }
            rhs -= t;
        }
        extra += a.abs() * dist.max(0.0);
    }
    if int_cols.is_empty() {
        return None;
    }
    let mut scale = 1.0;
    loop {
        let integral = |v: f64| {
            let s = scale * v;
            s.fract() == 0.0 && s.abs() < MAX_MAGNITUDE
        };
        if integral(rhs) && int_vals.iter().all(|&v| integral(v)) {
            break;
        }
        scale *= 2.0;
        if scale > MAX_SCALE {
            return None;
        }
    }
    let activity: f64 = int_cols
        .iter()
        .zip(&int_vals)
        .map(|(&j, &a)| a * x[j])
        .sum();
    let slack = (scale * (rhs - activity + extra)).max(0.0);
    Some(IntSide {
        cols: int_cols.iter().map(|&j| j as u32).collect(),
        coefs: int_vals.iter().map(|&a| (scale * a) as i64).collect(),
        rhs: (scale * rhs) as i64,
        slack,
    })
}

/// The symmetric difference of two sorted lists.
fn sym_diff(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut k) = (0, 0);
    while i < a.len() && k < b.len() {
        match a[i].cmp(&b[k]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[k]);
                k += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                k += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[k..]);
    out
}

/// The slack a combination's cut would have, choosing for each odd column its cheaper bound row
/// and, when that leaves the right-hand side even, switching the one column whose switch costs
/// least; `None` when no choice gives an odd right-hand side.
fn cut_slack(comb: &Comb, bounds: &[Bounds]) -> Option<f64> {
    let mut slack = comb.slack;
    let mut odd = comb.rhs_odd;
    // The cheapest switch that flips the parity: the other bound's extra slack.
    let mut switch = f64::INFINITY;
    for &j in &comb.odd {
        let b = bounds[j as usize];
        let (s, parity) = b.cost()?;
        slack += s;
        odd ^= parity;
        if let (Some((sl, l)), Some((su, u))) = (b.lo, b.hi)
            && (l - u).rem_euclid(2) == 1
        {
            switch = switch.min((sl - su).abs());
        }
    }
    if !odd {
        slack += switch;
    }
    slack.is_finite().then_some(slack)
}

/// Derive the cut of the sides `origin` exactly, and keep it when it cuts `x` off by more than
/// [`MIN_VIOLATION`] with efficacy at least `min_efficacy`.
fn derive(
    sides: &[IntSide],
    origin: &[u32],
    bounds: &[Bounds],
    x: &[f64],
    scratch: &mut [i64],
    min_efficacy: f64,
) -> Option<Cut> {
    let mut touched: Vec<usize> = Vec::new();
    let mut d: i64 = 0;
    for &r in origin {
        let side = &sides[r as usize];
        for (&j, &a) in side.cols.iter().zip(&side.coefs) {
            let j = j as usize;
            if scratch[j] == 0 {
                touched.push(j);
            }
            scratch[j] = scratch[j].checked_add(a)?;
        }
        d = d.checked_add(side.rhs)?;
    }
    touched.sort_unstable();
    touched.dedup();
    // Every odd column takes its cheaper bound row; then, when `d` is even, the one switch that
    // flips its parity at least extra slack.
    let mut chosen: Vec<(usize, bool)> = Vec::new();
    let mut ok = true;
    for &j in &touched {
        if scratch[j].rem_euclid(2) == 1 {
            match bounds[j].cheaper() {
                Some((_, _, upper)) => chosen.push((j, upper)),
                None => ok = false,
            }
        }
    }
    let apply = |scratch: &mut [i64], d: &mut i64, j: usize, upper: bool| {
        let b = bounds[j];
        if upper {
            let (_, u) =
                b.hi.expect("an upper bound row chosen only when the bound is exact");
            scratch[j] += 1;
            *d += u;
        } else {
            let (_, l) =
                b.lo.expect("a lower bound row chosen only when the bound is exact");
            scratch[j] -= 1;
            *d -= l;
        }
    };
    let mut cut = None;
    if ok {
        let parity: i64 = chosen
            .iter()
            .map(|&(j, upper)| {
                let b = bounds[j];
                if upper {
                    b.hi.map_or(0, |(_, u)| u)
                } else {
                    -b.lo.map_or(0, |(_, l)| l)
                }
            })
            .fold(d, |acc, v| acc.wrapping_add(v));
        if parity.rem_euclid(2) == 0 {
            // Switch the column whose other bound row costs least extra and differs in parity.
            let mut best: Option<(f64, usize)> = None;
            for (k, &(j, _)) in chosen.iter().enumerate() {
                if let (Some((sl, l)), Some((su, u))) = (bounds[j].lo, bounds[j].hi)
                    && (l - u).rem_euclid(2) == 1
                {
                    let extra = (sl - su).abs();
                    if best.is_none_or(|(e, _)| extra < e) {
                        best = Some((extra, k));
                    }
                }
            }
            match best {
                Some((_, k)) => chosen[k].1 = !chosen[k].1,
                None => ok = false,
            }
        }
        if ok {
            for &(j, upper) in &chosen {
                apply(scratch, &mut d, j, upper);
            }
            debug_assert_eq!(d.rem_euclid(2), 1);
            let rhs = (d - 1) / 2;
            let mut cols = Vec::new();
            let mut coefs = Vec::new();
            for &j in &touched {
                debug_assert_eq!(scratch[j].rem_euclid(2), 0);
                let c = scratch[j] / 2;
                if c != 0 {
                    cols.push(j);
                    coefs.push(c as f64);
                }
            }
            if !cols.is_empty() {
                let c = Cut {
                    cols,
                    coefs,
                    rhs: rhs as f64,
                };
                let violation = c.activity(x) - c.rhs;
                let norm = c.coefs.iter().map(|v| v * v).sum::<f64>().sqrt();
                if violation > MIN_VIOLATION && violation / norm >= min_efficacy {
                    cut = Some(c);
                }
            }
        }
    }
    for &j in &touched {
        scratch[j] = 0;
    }
    cut
}

/// What the separator's preprocessing leaves at a point: the integer sides with slack below 1,
/// those with a costly odd column (the ones the elimination works on), and the distinct costly
/// odd columns among them. A read for diagnostics; the separator does not call it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZeroHalfRead {
    pub sides: usize,
    pub odd_sides: usize,
    pub odd_columns: usize,
}

/// [`ZeroHalfRead`] of `lp`'s rows at `x`.
#[must_use]
pub fn zero_half_read(lp: &Model, rows: &RowView, x: &[f64]) -> ZeroHalfRead {
    let n = lp.num_cols();
    let x = &x[..n];
    let bounds: Vec<Bounds> = (0..n).map(|j| Bounds::of(lp, j, x[j])).collect();
    let mut read = ZeroHalfRead::default();
    let mut odd_column = vec![false; n];
    for i in 0..rows.len() {
        let (cols, vals) = rows.row(i);
        if cols.is_empty() {
            continue;
        }
        for (sign, rhs) in [(1.0, lp.row_upper[i]), (-1.0, lp.row_lower[i])] {
            if !rhs.is_finite() {
                continue;
            }
            let Some(side) = int_side(lp, cols, vals, sign, rhs, x) else {
                continue;
            };
            if side.slack >= 1.0 - 2.0 * MIN_VIOLATION {
                continue;
            }
            read.sides += 1;
            let mut any = false;
            for (&j, &a) in side.cols.iter().zip(&side.coefs) {
                let costly = !matches!(bounds[j as usize].cost(), Some((c, _)) if c <= ZERO_COST);
                if a.rem_euclid(2) == 1 && costly {
                    any = true;
                    odd_column[j as usize] = true;
                }
            }
            read.odd_sides += usize::from(any);
        }
    }
    read.odd_columns = odd_column.iter().filter(|&&b| b).count();
    read
}

/// Separate zero-half cuts from the finite sides of `lp`'s rows at the point `x` (its first
/// `lp.num_cols()` entries), at most `max_cuts`, each with efficacy at least `min_efficacy`.
/// Stops at `deadline`. Returns raw candidates in a deterministic order; the manager selects.
#[must_use]
pub fn separate_zero_half(
    lp: &Model,
    rows: &RowView,
    x: &[f64],
    min_efficacy: f64,
    max_cuts: usize,
    deadline: Option<Instant>,
) -> Vec<Cut> {
    let n = lp.num_cols();
    let x = &x[..n];
    let bounds: Vec<Bounds> = (0..n).map(|j| Bounds::of(lp, j, x[j])).collect();
    // The integer sides with slack below 1.
    let mut sides: Vec<IntSide> = Vec::new();
    for i in 0..rows.len() {
        let (cols, vals) = rows.row(i);
        if cols.is_empty() {
            continue;
        }
        for (sign, rhs) in [(1.0, lp.row_upper[i]), (-1.0, lp.row_lower[i])] {
            if !rhs.is_finite() {
                continue;
            }
            if let Some(side) = int_side(lp, cols, vals, sign, rhs, x)
                && side.slack < 1.0 - 2.0 * MIN_VIOLATION
            {
                sides.push(side);
            }
        }
    }
    if sides.is_empty() {
        return Vec::new();
    }
    // Least slack first; the elimination works on at most MAX_SIDES of them. A side with no
    // costly odd column takes no part in an elimination, which pivots on those columns, so it
    // does not count against the cap: on a degenerate root most tight sides are of that kind.
    let mut order: Vec<usize> = (0..sides.len()).collect();
    order.sort_by(|&a, &b| sides[a].slack.total_cmp(&sides[b].slack).then(a.cmp(&b)));
    let mut combs: Vec<Comb> = Vec::with_capacity(order.len().min(MAX_SIDES));
    for &r in &order {
        if combs.len() == MAX_SIDES {
            break;
        }
        let side = &sides[r];
        let mut odd = Vec::new();
        let mut rhs_odd = side.rhs.rem_euclid(2) == 1;
        for (&j, &a) in side.cols.iter().zip(&side.coefs) {
            if a.rem_euclid(2) == 0 {
                continue;
            }
            match bounds[j as usize].cost() {
                Some((cost, parity)) if cost <= ZERO_COST => rhs_odd ^= parity,
                // A costly column, or one with no exact bound that only elimination can make even.
                _ => odd.push(j),
            }
        }
        if odd.is_empty() {
            continue;
        }
        odd.sort_unstable();
        combs.push(Comb {
            odd,
            rhs_odd,
            slack: side.slack,
            origin: vec![r as u32],
        });
    }

    let mut found: Vec<Vec<u32>> = Vec::new();
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    let limit = max_cuts.saturating_mul(4).max(1);
    // A cut from one side alone is that side halved and rounded, which the c-MIR separator
    // already derives (its divisor 2); only combinations of two or more sides are new.
    let mut consider = |comb: &Comb, found: &mut Vec<Vec<u32>>| {
        if found.len() >= limit || comb.origin.len() < 2 {
            return;
        }
        if let Some(s) = cut_slack(comb, &bounds)
            && s < 1.0 - 2.0 * MIN_VIOLATION
            && seen.insert(comb.origin.clone())
        {
            found.push(comb.origin.clone());
        }
    };

    // The columns to eliminate, the most costly first (no exact bound counts as infinite).
    let mut columns: Vec<(f64, u32)> = Vec::new();
    {
        let mut in_system = vec![false; n];
        for c in &combs {
            for &j in &c.odd {
                in_system[j as usize] = true;
            }
        }
        for (j, &on) in in_system.iter().enumerate() {
            if on {
                let cost = bounds[j].cost().map_or(f64::INFINITY, |(c, _)| c);
                columns.push((cost, j as u32));
            }
        }
    }
    columns.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

    let mut alive = vec![true; combs.len()];
    for &(_, col) in &columns {
        if found.len() >= limit || deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let holders: Vec<usize> = (0..combs.len())
            .filter(|&r| alive[r] && combs[r].odd.binary_search(&col).is_ok())
            .collect();
        let Some(&pivot) = holders
            .iter()
            .min_by(|&&a, &&b| combs[a].slack.total_cmp(&combs[b].slack).then(a.cmp(&b)))
        else {
            continue;
        };
        let p = combs[pivot].clone();
        alive[pivot] = false;
        for &r in &holders {
            if r == pivot {
                continue;
            }
            let c = &mut combs[r];
            c.slack += p.slack;
            if c.slack >= 1.0 - 2.0 * MIN_VIOLATION {
                alive[r] = false;
                continue;
            }
            c.odd = sym_diff(&c.odd, &p.odd);
            c.rhs_odd ^= p.rhs_odd;
            c.origin = sym_diff(&c.origin, &p.origin);
            if c.origin.is_empty() {
                alive[r] = false;
                continue;
            }
            let c = combs[r].clone();
            consider(&c, &mut found);
        }
    }

    // Exact derivation, in the order the candidates were found.
    let mut scratch = vec![0i64; n];
    let mut out = Vec::new();
    for origin in &found {
        if out.len() >= max_cuts {
            break;
        }
        if let Some(cut) = derive(&sides, origin, &bounds, x, &mut scratch, min_efficacy) {
            out.push(cut);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// A row for [`binaries`]: its `(column, coefficient)` terms, then its lower and upper side.
    type RowSpec<'a> = (&'a [(usize, f64)], f64, f64);

    fn binaries(n: usize, rows: &[RowSpec<'_>]) -> Model {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), -1.0, 0.0, 1.0))
            .collect();
        for (k, (terms, lo, hi)) in rows.iter().enumerate() {
            let t: Vec<_> = terms.iter().map(|&(j, a)| (v[j], a)).collect();
            b.add_constraint(format!("r{k}"), &t, *lo, *hi);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        lp
    }

    /// The odd cycle: `x_i + x_{i+1} ≤ 1` around a triangle, at `x = ½` everywhere, gives
    /// `x0 + x1 + x2 ≤ 1`.
    #[test]
    fn the_odd_cycle_gives_its_cut() {
        let inf = f64::NEG_INFINITY;
        let lp = binaries(
            3,
            &[
                (&[(0, 1.0), (1, 1.0)], inf, 1.0),
                (&[(1, 1.0), (2, 1.0)], inf, 1.0),
                (&[(0, 1.0), (2, 1.0)], inf, 1.0),
            ],
        );
        let rows = RowView::new(&lp);
        let cuts = separate_zero_half(&lp, &rows, &[0.5, 0.5, 0.5], 1e-6, 10, None);
        assert!(
            cuts.iter()
                .any(|c| c.cols == [0, 1, 2] && c.coefs == [1.0, 1.0, 1.0] && c.rhs == 1.0),
            "{cuts:?}"
        );
    }

    /// Sides with no costly odd column do not crowd out the ones the elimination needs: with
    /// more than [`MAX_SIDES`] tight rows over columns at their bounds listed first, the odd
    /// cycle after them still gives its cut.
    #[test]
    fn sides_without_a_costly_column_do_not_count_against_the_cap() {
        let inf = f64::NEG_INFINITY;
        let n = MAX_SIDES + 3;
        let fixed: Vec<[(usize, f64); 1]> = (3..n).map(|j| [(j, 1.0)]).collect();
        let mut rows: Vec<RowSpec<'_>> = fixed.iter().map(|t| (&t[..], inf, 1.0)).collect();
        let cycle = [
            [(0, 1.0), (1, 1.0)],
            [(1, 1.0), (2, 1.0)],
            [(0, 1.0), (2, 1.0)],
        ];
        rows.extend(cycle.iter().map(|t| (&t[..], inf, 1.0)));
        let lp = binaries(n, &rows);
        let mut x = vec![1.0; n];
        x[..3].fill(0.5);
        let view = RowView::new(&lp);
        let cuts = separate_zero_half(&lp, &view, &x, 1e-6, 10, None);
        assert!(
            cuts.iter()
                .any(|c| c.cols == [0, 1, 2] && c.coefs == [1.0, 1.0, 1.0] && c.rhs == 1.0),
            "{cuts:?}"
        );
    }

    /// A column whose running sum returns to zero while the sides are added is still one entry:
    /// `x0 + x1 ≤ 1`, `−x0 + x2 ≤ 0` and `x0 + x2 ≤ 1` sum to `x0 + x1 + 2·x2 ≤ 2`; at
    /// `x = (½, 0, ¾)` the bound rows `x0 ≤ 1` and `−x1 ≤ 0` make it `2·x0 + 2·x2 ≤ 3`, and the cut
    /// is `x0 + x2 ≤ 1`.
    #[test]
    fn a_column_whose_sum_returns_to_zero_is_listed_once() {
        let lp = binaries(3, &[]);
        let x = [0.5, 0.0, 0.75];
        let bounds: Vec<Bounds> = (0..3).map(|j| Bounds::of(&lp, j, x[j])).collect();
        let side = |cols: &[u32], coefs: &[i64], rhs: i64| IntSide {
            cols: cols.to_vec(),
            coefs: coefs.to_vec(),
            rhs,
            slack: 0.0,
        };
        let sides = [
            side(&[0, 1], &[1, 1], 1),
            side(&[0, 2], &[-1, 1], 0),
            side(&[0, 2], &[1, 1], 1),
        ];
        let mut scratch = vec![0i64; 3];
        let cut = derive(&sides, &[0, 1, 2], &bounds, &x, &mut scratch, 0.0)
            .expect("x0 + x2 ≤ 1 cuts off (½, 0, ¾)");
        assert_eq!(
            (cut.cols.as_slice(), cut.coefs.as_slice(), cut.rhs),
            (&[0, 2][..], &[1.0, 1.0][..], 1.0)
        );
        assert!(scratch.iter().all(|&v| v == 0), "the scratch is left clean");
    }

    /// A row whose coefficients no power of two makes integral takes no part.
    #[test]
    fn a_row_with_thirds_takes_no_part() {
        let inf = f64::NEG_INFINITY;
        let lp = binaries(
            3,
            &[
                (&[(0, 1.0 / 3.0), (1, 1.0 / 3.0)], inf, 1.0 / 3.0),
                (&[(1, 1.0), (2, 1.0)], inf, 1.0),
                (&[(0, 1.0), (2, 1.0)], inf, 1.0),
            ],
        );
        let rows = RowView::new(&lp);
        let cuts = separate_zero_half(&lp, &rows, &[0.5, 0.5, 0.5], 1e-6, 10, None);
        assert!(cuts.is_empty(), "{cuts:?}");
    }

    /// A small deterministic generator: integer models with general-integer and continuous
    /// columns, to check every cut against every integer point.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
        fn int(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % (hi - lo + 1) as u64) as i64
        }
    }

    /// Every cut separated at a random point of a random model holds at every integer point of
    /// the model, whatever the continuous column's value (it is checked at both its bounds).
    #[test]
    fn every_cut_holds_at_every_integer_point() {
        let mut rng = Lcg(7);
        let mut cuts_checked = 0;
        for _ in 0..400 {
            let n_int = 3 + rng.int(0, 1) as usize;
            let mut b = ModelBuilder::new();
            let mut v = Vec::new();
            let mut ub = Vec::new();
            for j in 0..n_int {
                let u = rng.int(1, 3);
                ub.push(u);
                v.push(b.add_var(format!("x{j}"), 0.0, 0.0, u as f64));
            }
            // One continuous column in [0, 2].
            let y = b.add_var("y", 0.0, 0.0, 2.0);
            let m = rng.int(3, 6) as usize;
            let mut rows = Vec::new();
            for k in 0..m {
                let mut terms = Vec::new();
                for &col in &v {
                    let a = rng.int(-2, 3);
                    if a != 0 {
                        terms.push((col, a as f64 / if rng.int(0, 3) == 0 { 2.0 } else { 1.0 }));
                    }
                }
                if rng.int(0, 2) == 0 {
                    terms.push((y, rng.int(-2, 2) as f64));
                }
                let rhs = rng.int(1, 5) as f64;
                b.add_constraint(format!("r{k}"), &terms, f64::NEG_INFINITY, rhs);
                rows.push((terms, rhs));
            }
            let mut lp = b.build().unwrap();
            lp.col_type = (0..=n_int)
                .map(|j| {
                    if j < n_int {
                        VarType::Integer
                    } else {
                        VarType::Continuous
                    }
                })
                .collect();
            let x: Vec<f64> = (0..=n_int)
                .map(|j| {
                    let u = if j < n_int { ub[j] as f64 } else { 2.0 };
                    (rng.int(0, 8) as f64 / 8.0) * u
                })
                .collect();
            let view = RowView::new(&lp);
            let cuts = separate_zero_half(&lp, &view, &x, 0.0, 50, None);
            for cut in &cuts {
                cuts_checked += 1;
                // One entry per column: a column whose running sum passes through zero while the
                // sides are added must still be listed once.
                assert!(
                    cut.cols.windows(2).all(|w| w[0] < w[1]),
                    "a column appears twice in {cut:?}"
                );
                // Every integer point of the box, the continuous column at 0, 1 and 2.
                let mut p = vec![0i64; n_int];
                loop {
                    for yv in [0.0, 1.0, 2.0] {
                        let pt: Vec<f64> = p
                            .iter()
                            .map(|&q| q as f64)
                            .chain(std::iter::once(yv))
                            .collect();
                        let feasible = rows.iter().all(|(terms, rhs)| {
                            let act: f64 = terms
                                .iter()
                                .map(|&(col, a)| {
                                    let j = v.iter().position(|&c| c == col).unwrap_or(n_int);
                                    a * pt[j]
                                })
                                .sum();
                            act <= rhs + 1e-9
                        });
                        if feasible {
                            assert!(
                                cut.activity(&pt) <= cut.rhs + 1e-9,
                                "cut {cut:?} cuts off the integer point {pt:?}"
                            );
                        }
                    }
                    let mut k = 0;
                    while k < n_int {
                        p[k] += 1;
                        if p[k] <= ub[k] {
                            break;
                        }
                        p[k] = 0;
                        k += 1;
                    }
                    if k == n_int {
                        break;
                    }
                }
            }
        }
        assert!(cuts_checked > 20, "only {cuts_checked} cuts were checked");
    }

    /// A binary at its upper bound flips the right-hand side's parity when its bound row is used:
    /// `x0 + x1 + x2 ≤ 2` and `x0 − x1 ≤ 0` at `x = (½, ½, 1)` combine, with `x2 ≤ 1` and the
    /// lower-bound rows, into a valid cut, and none of the cuts derived cuts off an integer point.
    #[test]
    fn a_column_at_its_upper_bound_folds_its_parity() {
        let inf = f64::NEG_INFINITY;
        let lp = binaries(
            3,
            &[
                (&[(0, 1.0), (1, 1.0), (2, 1.0)], inf, 2.0),
                (&[(0, 1.0), (1, -1.0)], inf, 0.0),
            ],
        );
        let rows = RowView::new(&lp);
        let cuts = separate_zero_half(&lp, &rows, &[0.5, 0.5, 1.0], 0.0, 10, None);
        for cut in &cuts {
            for p in 0..8u32 {
                let pt: Vec<f64> = (0..3).map(|k| f64::from((p >> k) & 1)).collect();
                let feasible = pt[0] + pt[1] + pt[2] <= 2.0 && pt[0] - pt[1] <= 0.0;
                if feasible {
                    assert!(
                        cut.activity(&pt) <= cut.rhs + 1e-9,
                        "{cut:?} cuts off {pt:?}"
                    );
                }
            }
        }
        assert!(
            !cuts.is_empty(),
            "the combination 2·x0 + x2 ≤ 2 rounds to x0 ≤ 0.5 at x2 = 1"
        );
    }
}
