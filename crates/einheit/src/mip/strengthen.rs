//! **Coefficient strengthening** (Savelsbergh 1994, *Preprocessing and probing techniques for mixed
//! integer programming problems*; Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §3.3): a
//! presolve reduction that tightens a row's coefficients on integer columns without changing its
//! integer points, so the LP relaxation shrinks. It is what takes the slack out of a big-M row.
//!
//! Take a row with one finite side, written `Σ a_j x_j ≤ b`, whose maximum activity `M` over the
//! column bounds is finite and exceeds `b` by `δ = M − b > 0`. For an integer column `k` with
//! finite bounds and `|a_k| > δ`, moving `x_k` one step off the bound that maximises its term
//! already makes the row redundant. So `a_k` shrinks to magnitude `δ`, and the side moves with it:
//! with `d = |a_k| − δ`, `a_k > 0` becomes `a_k − d` with `b − d·u_k`, and `a_k < 0` becomes
//! `a_k + d` with `b + d·l_k`. Every such change leaves `b − M` as it was, so the columns of a row
//! are strengthened independently.
//!
//! A row whose excess is within the feasibility tolerance is left alone: every point of the
//! column bounds then satisfies it as far as the solver checks a point, and the excess is the
//! rounding of the sum (`0.1 + 0.2` exceeds `0.3` by `5.6e-17` in binary floating point).
//! Rewriting such a row would make that rounding its coefficients, and the rewritten row cuts
//! off points the model accepts.
//!
//! **With probing's implications** ([`strengthen_implied`]; Savelsbergh 1994 §4, coefficient
//! improvement with probing): for a binary `y` in the row, the maximum activity of the other
//! columns is taken under the bounds probing derived with `y` at one value
//! ([`crate::mip::probing::Implications`]). Written `Σ_{i≠y} a_i x_i + a_y y ≤ b` with `U_v` that
//! maximum under `y = v`: when `U_1 < b − a_y`, the row is slack by the difference whenever
//! `y = 1`, and `a_y` grows to `b − U_1`; when `U_0 < b`, it is slack whenever `y = 0`, and the
//! side drops to `U_0` with `a_y − (b − U_0)` in place of `a_y`. Either rewrite keeps the row's
//! two cases (`y = 0`, `y = 1`) over the integer points and tightens it for every fractional `y`.
//! This is what takes the slack out of a big-M row whose M the column bounds alone do not shrink:
//! `x ≤ M·y` with `x ≤ u` under `y = 1` becomes `x ≤ u·y`.

use crate::lp::Model;
use crate::mip::probing::Implications;

/// How much a change must move a coefficient, relative to it, to be made.
const MIN_RELATIVE_CHANGE: f64 = 1e-6;

/// What a pass changed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Strengthened {
    /// Coefficients made smaller in magnitude.
    pub coefficients: usize,
    /// Rows holding one of them.
    pub rows: usize,
}

/// `lp` with its rows' integer coefficients strengthened, or `None` when no coefficient changes.
/// `feas_tol` is the tolerance a point's row activities are checked with
/// ([`crate::mip::Options::feas_tol`]): a row whose maximum activity passes that check is
/// redundant at the solver's precision and stays as it is (module docs).
#[must_use]
pub fn strengthen(lp: &Model, feas_tol: f64) -> Option<(Model, Strengthened)> {
    let (n, m) = (lp.num_cols(), lp.num_rows());
    // Row-wise positions into the CSC arrays.
    let mut count = vec![0usize; m + 1];
    for &i in &lp.row_idx {
        count[i + 1] += 1;
    }
    for i in 0..m {
        count[i + 1] += count[i];
    }
    let mut fill = count.clone();
    let mut entries = vec![(0usize, 0usize); lp.row_idx.len()];
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            entries[fill[i]] = (j, k);
            fill[i] += 1;
        }
    }
    let mut out: Option<Model> = None;
    let mut done = Strengthened::default();
    for i in 0..m {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        // The row as `Σ s·a_j x_j ≤ s·side`, with its one finite side.
        let (sign, b) = match (lo.is_finite(), hi.is_finite()) {
            (false, true) => (1.0, hi),
            (true, false) => (-1.0, -lo),
            _ => continue,
        };
        let row = &entries[count[i]..count[i + 1]];
        let mut max = 0.0f64;
        for &(j, k) in row {
            let a = sign * lp.val[k];
            let bound = if a > 0.0 {
                lp.col_upper[j]
            } else {
                lp.col_lower[j]
            };
            max += a * bound;
        }
        if !max.is_finite() {
            continue;
        }
        let excess = max - b;
        // The tolerance of the incumbent check at the maximum activity: at or below it every
        // point of the bounds passes the check on this row. The row is redundant, another
        // reduction's business, and its excess is rounding.
        if excess <= feas_tol * max.abs().max(1.0) {
            continue;
        }
        let mut changed = false;
        let mut side = b;
        for &(j, k) in row {
            let a = sign * lp.val[k];
            let (l, u) = (lp.col_lower[j], lp.col_upper[j]);
            if !lp.is_integer(j) || !l.is_finite() || !u.is_finite() || l == u {
                continue;
            }
            let d = a.abs() - excess;
            if d <= MIN_RELATIVE_CHANGE * a.abs() {
                continue;
            }
            let model = out.get_or_insert_with(|| lp.clone());
            if a > 0.0 {
                model.val[k] = sign * (a - d);
                side -= d * u;
            } else {
                model.val[k] = sign * (a + d);
                side += d * l;
            }
            done.coefficients += 1;
            changed = true;
        }
        if changed {
            let model = out.as_mut().expect("a change made the copy");
            if sign > 0.0 {
                model.row_upper[i] = side;
            } else {
                model.row_lower[i] = -side;
            }
            done.rows += 1;
        }
    }
    out.map(|model| (model, done))
}

/// Row-nonzero visits [`strengthen_implied`] may spend, as a multiple of the model's nonzeros,
/// at least [`IMPLIED_WORK_FLOOR`]. Provisional, not fitted.
pub const IMPLIED_WORK_SHARE: f64 = 20.0;

/// The least work [`strengthen_implied`] may spend.
pub const IMPLIED_WORK_FLOOR: u64 = 1_000_000;

/// Rounds of probing and [`strengthen_implied`] the search runs before it starts, at most
/// ([`crate::mip::Options::implied_strengthening`]); a round that changes nothing ends them
/// earlier. Provisional, not fitted.
pub const IMPLIED_ROUNDS: usize = 8;

/// The share of the time limit the rounds before the search may spend
/// ([`crate::mip::Options::implied_strengthening`]); probing stops when it is reached and what it
/// established until then holds. Provisional, not fitted.
pub const ROUNDS_TIME_SHARE: f64 = 0.1;

/// `lp` with its one-sided rows' coefficients on binaries tightened by what probing's two sides
/// implied (module docs), or `None` when no coefficient changes. Every change holds for every
/// integer-feasible point of `lp`; a side whose implications contradict the model's bounds is
/// left alone (probing fixes such a binary itself).
#[must_use]
pub fn strengthen_implied(
    lp: &Model,
    implications: &Implications,
) -> Option<(Model, Strengthened)> {
    if implications.is_empty() {
        return None;
    }
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let nnz = lp.row_idx.len();
    // Row-wise positions into the CSC arrays.
    let mut count = vec![0usize; m + 1];
    for &i in &lp.row_idx {
        count[i + 1] += 1;
    }
    for i in 0..m {
        count[i + 1] += count[i];
    }
    let mut fill = count.clone();
    let mut entries = vec![(0usize, 0usize); nnz];
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            entries[fill[i]] = (j, k);
            fill[i] += 1;
        }
    }
    let heads: Vec<_> = implications.iter().collect();
    let mut head_of = vec![u32::MAX; n];
    for (h, &(j, _, _)) in heads.iter().enumerate() {
        head_of[j] = h as u32;
    }
    let mut pos = vec![usize::MAX; n];
    let mut contrib: Vec<f64> = Vec::new();
    let mut budget = ((IMPLIED_WORK_SHARE * nnz as f64) as u64).max(IMPLIED_WORK_FLOOR);
    let mut out: Option<Model> = None;
    let mut done = Strengthened::default();
    'rows: for i in 0..m {
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        // The row as `Σ s·a_j x_j ≤ s·side`, with its one finite side.
        let (sign, b) = match (lo.is_finite(), hi.is_finite()) {
            (false, true) => (1.0, hi),
            (true, false) => (-1.0, -lo),
            _ => continue,
        };
        let row = &entries[count[i]..count[i + 1]];
        let coef =
            |k: usize, out: &Option<Model>| sign * out.as_ref().map_or(lp.val[k], |o| o.val[k]);
        contrib.clear();
        let mut max = 0.0f64;
        for &(j, k) in row {
            let a = coef(k, &out);
            let c = a * if a > 0.0 {
                lp.col_upper[j]
            } else {
                lp.col_lower[j]
            };
            contrib.push(c);
            max += c;
        }
        if !max.is_finite() {
            continue;
        }
        for (r, &(j, _)) in row.iter().enumerate() {
            pos[j] = r;
        }
        let mut side = b;
        let mut side_changed = false;
        for (r, &(y, ky)) in row.iter().enumerate() {
            if !lp.is_integer(y) || lp.col_lower[y] != 0.0 || lp.col_upper[y] != 1.0 {
                continue;
            }
            let h = head_of[y];
            if h == u32::MAX {
                continue;
            }
            let (_, down, up) = heads[h as usize];
            for (v, list) in [(0.0f64, down), (1.0f64, up)] {
                if budget < list.len() as u64 {
                    for &(j, _) in row {
                        pos[j] = usize::MAX;
                    }
                    break 'rows;
                }
                budget -= list.len() as u64;
                // The other columns' maximum activity with `y = v`.
                let mut rest = max - contrib[r];
                let mut contradicts = false;
                for &(k, l, u) in list {
                    let k = k as usize;
                    let q = pos[k];
                    if q == usize::MAX || q == r {
                        continue;
                    }
                    let (l, u) = (l.max(lp.col_lower[k]), u.min(lp.col_upper[k]));
                    if l > u {
                        contradicts = true;
                        break;
                    }
                    let a = coef(row[q].1, &out);
                    rest -= contrib[q] - a * if a > 0.0 { u } else { l };
                }
                if contradicts || !rest.is_finite() {
                    continue;
                }
                let a_y = coef(ky, &out);
                // Slack of the row's `y = v` case: what the side may drop by in that case.
                let slack = if v == 0.0 {
                    side - rest
                } else {
                    (side - a_y) - rest
                };
                if slack <= MIN_RELATIVE_CHANGE * a_y.abs().max(1.0) {
                    continue;
                }
                let new_a = if v == 0.0 {
                    side -= slack;
                    side_changed = true;
                    a_y - slack
                } else {
                    a_y + slack
                };
                let model = out.get_or_insert_with(|| lp.clone());
                model.val[ky] = sign * new_a;
                let c = new_a.max(0.0);
                max += c - contrib[r];
                contrib[r] = c;
                done.coefficients += 1;
            }
        }
        for &(j, _) in row {
            pos[j] = usize::MAX;
        }
        let changed = row
            .iter()
            .any(|&(_, k)| out.as_ref().is_some_and(|o| o.val[k] != lp.val[k]));
        if changed {
            done.rows += 1;
            if side_changed {
                let model = out.as_mut().expect("a change made the copy");
                if sign > 0.0 {
                    model.row_upper[i] = side;
                } else {
                    model.row_lower[i] = -side;
                }
            }
        }
    }
    out.map(|model| (model, done))
}

/// The share of a model's nonzeros one lifting pass may add as new entries. Provisional, not
/// fitted.
pub const LIFT_ENTRY_SHARE: f64 = 0.1;

/// What a lifting pass changed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Lifted {
    /// Rows a probed binary was lifted into, one new entry each.
    pub rows: usize,
}

/// `lp` with probed binaries lifted into one-sided rows they are not in (Savelsbergh 1994 §4;
/// Achterberg, Bixby, Gu, Rothberg & Weninger 2020, §7.2, lifting by probing), or `None` when
/// no row changes.
///
/// Take a row with one finite side, written `Σ a_j x_j ≤ b`, and a binary `y` outside it whose
/// probe at `y = v` tightened columns of the row ([`Implications`]). With `U_v` the row's
/// maximum activity under those bounds, `d = b − U_v > 0` says the row is slack by `d` whenever
/// `y = v`. For `v = 1` the row becomes `Σ a_j x_j + d·y ≤ b`; for `v = 0` it becomes
/// `Σ a_j x_j − d·y ≤ b − d`. Either keeps the row's integer points in both cases of `y` and
/// cuts off points with a fractional `y`. This is how two binaries that exclude each other
/// through a third row meet in one: `x₁ + x₂ − w ≤ 1` with `y = 1` forcing `x₁ = x₂ = 0`
/// becomes `x₁ + x₂ − w + y ≤ 1`.
///
/// A row takes at most one lifting a pass, the one with the largest slack, since a second would
/// have to be read on the row the first left; a later pass, on new implications, may add
/// another. At most [`LIFT_ENTRY_SHARE`] of the nonzeros are added, the largest slacks first,
/// and the pass reads at most [`IMPLIED_WORK_SHARE`] passes over the nonzeros.
#[must_use]
pub fn lift_implied(lp: &Model, implications: &Implications) -> Option<(Model, Lifted)> {
    if implications.is_empty() {
        return None;
    }
    let (n, m) = (lp.num_cols(), lp.num_rows());
    let nnz = lp.row_idx.len();
    // Each row as `Σ s·a_j x_j ≤ s·side`, with its one finite side and its maximum activity
    // over the column bounds; NaN marks a row that takes no lifting.
    let sign: Vec<f64> = lp
        .row_lower
        .iter()
        .zip(&lp.row_upper)
        .map(|(lo, hi)| match (lo.is_finite(), hi.is_finite()) {
            (false, true) => 1.0,
            (true, false) => -1.0,
            _ => f64::NAN,
        })
        .collect();
    let mut max = vec![0.0f64; m];
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            let a = sign[i] * lp.val[k];
            if a > 0.0 {
                max[i] += a * lp.col_upper[j];
            } else if a < 0.0 {
                max[i] += a * lp.col_lower[j];
            }
        }
    }
    let side = |i: usize| {
        if sign[i] > 0.0 {
            lp.row_upper[i]
        } else {
            -lp.row_lower[i]
        }
    };
    // The best lifting found for each row: its slack, the binary and the probed value.
    let mut best: Vec<(f64, u32, bool)> = vec![(0.0, u32::MAX, false); m];
    // Scratch: how much a side lowers each row's maximum activity, the rows it touches, and the
    // rows the probed binary is in.
    let mut drop = vec![0.0f64; m];
    let mut touched: Vec<usize> = Vec::new();
    let mut holds = vec![false; m];
    // The side that last read each column, so a column listed twice in a side counts once.
    let mut read = vec![0u32; n];
    let mut reading = 0u32;
    let mut budget = ((IMPLIED_WORK_SHARE * nnz as f64) as u64).max(IMPLIED_WORK_FLOOR);
    'binaries: for (y, down, up) in implications.iter() {
        if !lp.is_integer(y) || lp.col_lower[y] != 0.0 || lp.col_upper[y] != 1.0 {
            continue;
        }
        for k in lp.col_ptr[y]..lp.col_ptr[y + 1] {
            holds[lp.row_idx[k]] = true;
        }
        for (v, list) in [(false, down), (true, up)] {
            let mut contradicts = false;
            reading += 1;
            for &(c, l, u) in list {
                let c = c as usize;
                if read[c] == reading {
                    continue;
                }
                read[c] = reading;
                let (l, u) = (l.max(lp.col_lower[c]), u.min(lp.col_upper[c]));
                if l > u {
                    contradicts = true;
                    break;
                }
                let len = (lp.col_ptr[c + 1] - lp.col_ptr[c]) as u64;
                if budget < len {
                    for &i in &touched {
                        drop[i] = 0.0;
                    }
                    touched.clear();
                    for k in lp.col_ptr[y]..lp.col_ptr[y + 1] {
                        holds[lp.row_idx[k]] = false;
                    }
                    break 'binaries;
                }
                budget -= len;
                for k in lp.col_ptr[c]..lp.col_ptr[c + 1] {
                    let i = lp.row_idx[k];
                    if holds[i] || sign[i].is_nan() || !max[i].is_finite() {
                        continue;
                    }
                    let a = sign[i] * lp.val[k];
                    let less = if a > 0.0 {
                        a * (lp.col_upper[c] - u)
                    } else {
                        a * (lp.col_lower[c] - l)
                    };
                    if less > 0.0 {
                        if drop[i] == 0.0 {
                            touched.push(i);
                        }
                        drop[i] += less;
                    }
                }
            }
            for &i in &touched {
                // The row's slack in the `y = v` case.
                let slack = side(i) - (max[i] - drop[i]);
                let floor = MIN_RELATIVE_CHANGE * side(i).abs().max(1.0);
                if !contradicts && slack.is_finite() && slack > floor && slack > best[i].0 {
                    best[i] = (slack, y as u32, v);
                }
                drop[i] = 0.0;
            }
            touched.clear();
        }
        for k in lp.col_ptr[y]..lp.col_ptr[y + 1] {
            holds[lp.row_idx[k]] = false;
        }
    }
    // The rows to lift, the largest slacks first, within the share of new entries.
    let mut rows: Vec<usize> = (0..m).filter(|&i| best[i].1 != u32::MAX).collect();
    if rows.is_empty() {
        return None;
    }
    rows.sort_unstable_by(|&a, &b| best[b].0.total_cmp(&best[a].0).then(a.cmp(&b)));
    rows.truncate(((LIFT_ENTRY_SHARE * nnz as f64) as usize).max(1));
    // The new entries by column, each column's rows ascending as the model's are.
    let mut add: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut out = lp.clone();
    for &i in &rows {
        let (slack, y, v) = best[i];
        if v {
            add[y as usize].push((i, sign[i] * slack));
        } else {
            add[y as usize].push((i, -sign[i] * slack));
            if sign[i] > 0.0 {
                out.row_upper[i] -= slack;
            } else {
                out.row_lower[i] += slack;
            }
        }
    }
    let total = nnz + rows.len();
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_idx = Vec::with_capacity(total);
    let mut val = Vec::with_capacity(total);
    col_ptr.push(0);
    for (j, new) in add.iter_mut().enumerate() {
        new.sort_unstable_by_key(|e| e.0);
        let mut new = new.iter().peekable();
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            while let Some(&&(i, a)) = new.peek() {
                if i > lp.row_idx[k] {
                    break;
                }
                row_idx.push(i);
                val.push(a);
                new.next();
            }
            row_idx.push(lp.row_idx[k]);
            val.push(lp.val[k]);
        }
        for &(i, a) in new {
            row_idx.push(i);
            val.push(a);
        }
        col_ptr.push(row_idx.len());
    }
    out.col_ptr = col_ptr;
    out.row_idx = row_idx;
    out.val = val;
    Some((out, Lifted { rows: rows.len() }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// The search's default feasibility tolerance.
    const TOL: f64 = 1e-6;

    /// `0.1a + 0.2b ≤ 0.3` over binaries: in binary floating point the maximum activity is
    /// `0.30000000000000004`, above the side by one rounding error. The check accepts `(1, 1)`,
    /// so the row is redundant and stays as written. With the tolerance at zero the excess
    /// counts and the row is rewritten.
    #[test]
    fn a_row_whose_excess_is_rounding_is_left_alone() {
        let mut b = ModelBuilder::new();
        let a = b.add_var("a", 0.0, 0.0, 1.0);
        let c = b.add_var("b", 0.0, 0.0, 1.0);
        b.add_constraint("tenths", &[(a, 0.1), (c, 0.2)], f64::NEG_INFINITY, 0.3);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        // The premise: the sum does exceed the side, by less than any tolerance in use.
        let excess = 0.1 + 0.2 - 0.3;
        assert!(excess > 0.0 && excess < 1e-15, "{excess}");
        assert!(strengthen(&lp, TOL).is_none());
        // Non-vacuity: the tolerance is what holds the pass back.
        let (_, done) = strengthen(&lp, 0.0).expect("an exact reading rewrites the row");
        assert_eq!(done.coefficients, 2);
    }

    /// The tolerance scales with the row's activity, as the incumbent check's does: a row over
    /// thousands whose excess is `5e-4` is within `1e-6` of its maximum activity and stays; the
    /// same excess on a row over units is a thousand tolerances and is strengthened.
    #[test]
    fn the_tolerance_scales_with_the_rows_activity() {
        let row = |scale: f64, excess: f64| {
            let mut b = ModelBuilder::new();
            let a = b.add_var("a", 0.0, 0.0, 1.0);
            let c = b.add_var("b", 0.0, 0.0, 1.0);
            b.add_constraint(
                "r",
                &[(a, scale), (c, scale)],
                f64::NEG_INFINITY,
                2.0 * scale - excess,
            );
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Binary; 2];
            lp
        };
        assert!(strengthen(&row(1000.0, 5e-4), TOL).is_none());
        let (s, done) = strengthen(&row(1.0, 5e-4), TOL).expect("the excess is real");
        assert_eq!(done.coefficients, 2);
        // `a + b ≤ 2 − 5e-4` becomes `5e-4·(a + b) ≤ 5e-4`: `(1, 1)` stays cut by the same excess.
        assert!((s.val[s.col_ptr[0]] - 5e-4).abs() < 1e-12);
        assert!((s.row_upper[0] - 5e-4).abs() < 1e-12);
    }

    /// `x ≤ 100·y` with `x ∈ [0, 10]` continuous and `y` binary: the big-M shrinks to 10.
    #[test]
    fn a_big_m_shrinks_to_the_bound_it_guards() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 10.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("link", &[(x, 1.0), (y, -100.0)], f64::NEG_INFINITY, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        let (s, done) = strengthen(&lp, TOL).expect("the big-M is loose");
        assert_eq!(
            done,
            Strengthened {
                coefficients: 1,
                rows: 1
            }
        );
        let ky = s.col_ptr[1];
        assert!((s.val[ky] + 10.0).abs() < 1e-12, "{}", s.val[ky]);
        assert_eq!(s.row_upper[0], 0.0);
    }

    /// `3a + 5b ≤ 6` over binaries, excess 2: both coefficients shrink to 2 and the side to 2,
    /// `a + b ≤ 1`. The integer points `(0,0), (1,0), (0,1)` stay, `(1,1)` stays cut, and
    /// `(0.6, 0.84)`, LP-feasible before, is cut.
    #[test]
    fn a_knapsack_coefficient_shrinks_and_keeps_its_integer_points() {
        let mut b = ModelBuilder::new();
        let a = b.add_var("a", 0.0, 0.0, 1.0);
        let c = b.add_var("b", 0.0, 0.0, 1.0);
        b.add_constraint("k", &[(a, 3.0), (c, 5.0)], f64::NEG_INFINITY, 6.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let (s, done) = strengthen(&lp, TOL).expect("3 and 5 exceed the excess 2");
        assert_eq!(
            done,
            Strengthened {
                coefficients: 2,
                rows: 1
            }
        );
        let act =
            |m: &Model, x: [f64; 2]| -> f64 { (0..2).map(|j| m.val[m.col_ptr[j]] * x[j]).sum() };
        for x in [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]] {
            assert_eq!(
                act(&lp, x) <= lp.row_upper[0],
                act(&s, x) <= s.row_upper[0],
                "{x:?}"
            );
        }
        assert!(act(&lp, [0.6, 0.84]) <= lp.row_upper[0] + 1e-12);
        assert!(act(&s, [0.6, 0.84]) > s.row_upper[0]);
    }

    /// A `≥` row, a negative coefficient and a column off zero: `−20y + x ≥ −15` with `y`
    /// integer in `[2, 3]` and `x ∈ [0, 5]`. Every integer point keeps its side of the row.
    #[test]
    fn every_integer_point_keeps_its_side() {
        let mut b = ModelBuilder::new();
        let y = b.add_var("y", 0.0, 2.0, 3.0);
        let x = b.add_var("x", 0.0, 0.0, 5.0);
        b.add_constraint("r", &[(y, -20.0), (x, 1.0)], -55.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Continuous];
        let (s, done) = strengthen(&lp, TOL).expect("the coefficient is loose");
        assert_eq!(done.coefficients, 1);
        let act = |m: &Model, y: f64, x: f64| m.val[m.col_ptr[0]] * y + m.val[m.col_ptr[1]] * x;
        for yv in [2.0, 3.0] {
            for xi in 0..=50 {
                let xv = f64::from(xi) * 0.1;
                assert_eq!(
                    act(&lp, yv, xv) >= lp.row_lower[0] - 1e-9,
                    act(&s, yv, xv) >= s.row_lower[0] - 1e-9,
                    "y {yv} x {xv}"
                );
            }
        }
    }

    /// A row that is tight already, an equality, and a continuous column leave the model as is.
    #[test]
    fn nothing_to_strengthen_is_none() {
        let mut b = ModelBuilder::new();
        let a = b.add_var("a", 0.0, 0.0, 1.0);
        let x = b.add_var("x", 0.0, 0.0, 4.0);
        b.add_constraint("tight", &[(a, 1.0), (x, 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint("eq", &[(a, 7.0), (x, 1.0)], 3.0, 3.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary, VarType::Continuous];
        assert!(strengthen(&lp, TOL).is_none());
    }

    /// `x ≤ 100·y` with `x ∈ [0, 50]`, and probing's up side saying `x ≤ 10` under `y = 1`: the
    /// column bounds leave the M at 50, the implication takes it to 10.
    #[test]
    fn a_big_m_shrinks_to_the_bound_a_side_implies() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 50.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("link", &[(x, 1.0), (y, -100.0)], f64::NEG_INFINITY, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        assert!(
            strengthen(&lp, TOL).is_some(),
            "the column bounds alone shrink 100 to 50"
        );
        let mut imp = Implications::default();
        imp.record(1, &[], &[(0, 0.0, 10.0)], usize::MAX);
        let (s, done) = strengthen_implied(&lp, &imp).expect("the implied bound is tighter");
        assert_eq!(
            done,
            Strengthened {
                coefficients: 1,
                rows: 1
            }
        );
        let ky = s.col_ptr[1];
        assert!(
            (s.val[ky] + 10.0).abs() < 1e-12,
            "x ≤ 10·y, got {}",
            s.val[ky]
        );
        assert_eq!(s.row_upper[0], 0.0);
    }

    /// `2x + 3y ≤ 10` with `x ∈ [0, 5]`, and `y = 0` implying `x ≤ 2`: the `y = 0` case is slack
    /// by 6, so the side drops to 4 and `y`'s coefficient to −3. Both cases are kept: `y = 0`
    /// gives `2x ≤ 4`, `y = 1` gives `2x ≤ 7` as before.
    #[test]
    fn the_down_side_moves_the_right_hand_side_with_the_coefficient() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 5.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("row", &[(x, 2.0), (y, 3.0)], f64::NEG_INFINITY, 10.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Binary];
        let mut imp = Implications::default();
        imp.record(1, &[(0, 0.0, 2.0)], &[], usize::MAX);
        let (s, done) = strengthen_implied(&lp, &imp).expect("the y = 0 case is slack");
        assert_eq!(done.coefficients, 1);
        let ky = s.col_ptr[1];
        assert!((s.val[ky] + 3.0).abs() < 1e-12, "{}", s.val[ky]);
        assert!((s.row_upper[0] - 4.0).abs() < 1e-12, "{}", s.row_upper[0]);
    }

    /// A `≥` row is the same rewrite on its negation: `x ≥ 100·(1 − y)`, written
    /// `x + 100y ≥ 100`, with `y = 0` implying `x ≥ 40` ... the `y = 0` case `x ≥ 100` is not
    /// slack (40 < 100), and the `y = 1` case `x ≥ 0` with `x ∈ [0, 50]` is not slack either, so
    /// nothing changes; with `y = 0` implying `x ≥ 110` the model's bounds contradict and the
    /// side is skipped.
    #[test]
    fn a_side_without_slack_or_with_a_contradiction_changes_nothing() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 150.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("row", &[(x, 1.0), (y, 100.0)], 100.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        let mut imp = Implications::default();
        imp.record(1, &[(0, 40.0, 150.0)], &[], usize::MAX);
        assert!(strengthen_implied(&lp, &imp).is_none());
        let mut imp = Implications::default();
        imp.record(1, &[(0, 160.0, 170.0)], &[], usize::MAX);
        assert!(strengthen_implied(&lp, &imp).is_none());
    }

    /// Every integer point of a random bounded model satisfies the rewritten rows: the
    /// implications are read off exhaustive enumeration, so they are exact, and the rewrite must
    /// keep every point the implications hold on.
    #[test]
    fn no_integer_point_is_cut_off() {
        use crate::mip::probing::{ProbeBudget, ProbeReport, probe_recording_until};
        use crate::mip::propagate::Tolerances;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..200 {
            let n = 4 + (next() % 3) as usize;
            let m = 2 + (next() % 4) as usize;
            let mut b = ModelBuilder::new();
            let cols: Vec<_> = (0..n)
                .map(|j| {
                    let hi = if j < n - 2 { 1.0 } else { 3.0 };
                    b.add_var(format!("x{j}"), 0.0, 0.0, hi)
                })
                .collect();
            for i in 0..m {
                let mut terms = Vec::new();
                for &c in &cols {
                    if next() % 3 == 0 {
                        continue;
                    }
                    let a = (next() % 9) as f64 - 4.0;
                    if a != 0.0 {
                        terms.push((c, a));
                    }
                }
                if terms.len() < 2 {
                    continue;
                }
                let rhs = (next() % 7) as f64 - 1.0;
                b.add_constraint(format!("r{i}"), &terms, f64::NEG_INFINITY, rhs);
            }
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Integer; n];
            if lp.num_rows() == 0 {
                continue;
            }
            let mut report = ProbeReport::OFF;
            let mut imp = Implications::default();
            let tol = Tolerances {
                feas: 1e-9,
                int: 1e-9,
            };
            let probed = probe_recording_until(
                &lp,
                tol,
                &ProbeBudget::default(),
                &mut report,
                &|| false,
                None,
                Some(&mut imp),
            );
            let Ok(probed) = probed else { continue };
            let model = probed.unwrap_or_else(|| lp.clone());
            let Some((tight, done)) = strengthen_implied(&model, &imp) else {
                continue;
            };
            assert!(done.coefficients > 0);
            // Every integer point in the box feasible for `lp` is feasible for `tight`.
            let ranges: Vec<usize> = (0..n).map(|j| lp.col_upper[j] as usize + 1).collect();
            let total: usize = ranges.iter().product();
            for code in 0..total {
                let mut c = code;
                let x: Vec<f64> = ranges
                    .iter()
                    .map(|&r| {
                        let v = (c % r) as f64;
                        c /= r;
                        v
                    })
                    .collect();
                let holds = |l: &Model| {
                    (0..l.num_rows()).all(|i| {
                        let mut act = 0.0;
                        for (j, &xj) in x.iter().enumerate() {
                            for k in l.col_ptr[j]..l.col_ptr[j + 1] {
                                if l.row_idx[k] == i {
                                    act += l.val[k] * xj;
                                }
                            }
                        }
                        act <= l.row_upper[i] + 1e-9 && act >= l.row_lower[i] - 1e-9
                    })
                };
                if holds(&lp) {
                    assert!(holds(&tight), "point {x:?} cut off by the implied rewrite");
                }
            }
        }
    }
    /// `x1 + x2 − w ≤ 1` with `y = 1` forcing both `x` to 0: the row is slack by 1 whenever
    /// `y = 1`, and `y` enters it with coefficient 1. The point `x1 = x2 = ½`, `w = 0`, `y = 1`
    /// is feasible before and cut off after.
    #[test]
    fn a_binary_outside_the_row_is_lifted_into_it() {
        let mut b = ModelBuilder::new();
        let x1 = b.add_var("x1", 0.0, 0.0, 1.0);
        let x2 = b.add_var("x2", 0.0, 0.0, 1.0);
        let w = b.add_var("w", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint(
            "and",
            &[(x1, 1.0), (x2, 1.0), (w, -1.0)],
            f64::NEG_INFINITY,
            1.0,
        );
        b.add_constraint("other", &[(y, 1.0), (w, 1.0)], f64::NEG_INFINITY, 2.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 4];
        let mut imp = Implications::default();
        imp.record(3, &[], &[(0, 0.0, 0.0), (1, 0.0, 0.0)], usize::MAX);
        let (lifted, done) = lift_implied(&lp, &imp).expect("the row is slack under y = 1");
        assert_eq!(done, Lifted { rows: 1 });
        assert_eq!(lifted.row_upper[0], 1.0);
        let entry = (lifted.col_ptr[3]..lifted.col_ptr[4])
            .find(|&k| lifted.row_idx[k] == 0)
            .expect("y is in the row now");
        assert_eq!(lifted.val[entry], 1.0);
        // Rows stay ascending within the column, and the other row is as it was.
        assert_eq!(
            &lifted.row_idx[lifted.col_ptr[3]..lifted.col_ptr[4]],
            &[0, 1]
        );
        assert_eq!(lifted.nnz(), lp.nnz() + 1);
    }

    /// `x ≤ 5` as a row, `x ∈ [0, 5]` integer, and `y = 0` implying `x ≤ 2`: the row is slack
    /// by 3 whenever `y = 0`, so it becomes `x − 3y ≤ 2`. The same on a `≥` row: `−x ≥ −5`
    /// becomes `−x + 3y ≥ −2`.
    #[test]
    fn the_down_side_lifts_with_the_side_moved() {
        for flipped in [false, true] {
            let mut b = ModelBuilder::new();
            let x = b.add_var("x", 0.0, 0.0, 5.0);
            b.add_var("y", 0.0, 0.0, 1.0);
            let z = b.add_var("z", 0.0, 0.0, 1.0);
            if flipped {
                b.add_constraint("cap", &[(x, -1.0), (z, -1.0)], -6.0, f64::INFINITY);
            } else {
                b.add_constraint("cap", &[(x, 1.0), (z, 1.0)], f64::NEG_INFINITY, 6.0);
            }
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Integer, VarType::Binary, VarType::Binary];
            let mut imp = Implications::default();
            imp.record(1, &[(0, 0.0, 2.0)], &[], usize::MAX);
            let (lifted, done) = lift_implied(&lp, &imp).expect("slack under y = 0");
            assert_eq!(done.rows, 1);
            let k = lifted.col_ptr[1];
            if flipped {
                assert_eq!((lifted.val[k], lifted.row_lower[0]), (3.0, -3.0));
            } else {
                assert_eq!((lifted.val[k], lifted.row_upper[0]), (-3.0, 3.0));
            }
        }
    }

    /// No lifting into a row the binary is in (the implied coefficient pass owns it), into an
    /// equation or a ranged row, or where the side leaves no slack.
    #[test]
    fn rows_that_take_no_lifting_are_left_alone() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 5.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("holds y", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 6.0);
        b.add_constraint("equation", &[(x, 1.0)], 3.0, 3.0);
        b.add_constraint("ranged", &[(x, 1.0)], 0.0, 5.0);
        b.add_constraint("tight", &[(x, 1.0)], f64::NEG_INFINITY, 2.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Binary];
        let mut imp = Implications::default();
        imp.record(1, &[(0, 0.0, 2.0)], &[(0, 0.0, 2.0)], usize::MAX);
        assert!(lift_implied(&lp, &imp).is_none());
        assert!(lift_implied(&lp, &Implications::default()).is_none());
    }

    /// Over random small integer models probed for real, lifting keeps every integer point of
    /// the model and lifts a row on many of them.
    #[test]
    fn lifting_cuts_off_no_integer_point() {
        use crate::mip::probing::{ProbeBudget, ProbeReport, probe_recording_until};
        use crate::mip::propagate::Tolerances;
        let mut seed = 0x51ed_270b_1a2b_3c4du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut lifted_models = 0;
        for _ in 0..400 {
            let n = 4 + (next() % 3) as usize;
            let m = 3 + (next() % 4) as usize;
            let mut b = ModelBuilder::new();
            let cols: Vec<_> = (0..n)
                .map(|j| {
                    let hi = if j < n - 2 { 1.0 } else { 3.0 };
                    b.add_var(format!("x{j}"), 0.0, 0.0, hi)
                })
                .collect();
            for i in 0..m {
                let mut terms = Vec::new();
                for &c in &cols {
                    if next() % 2 == 0 {
                        continue;
                    }
                    let a = (next() % 7) as f64 - 3.0;
                    if a != 0.0 {
                        terms.push((c, a));
                    }
                }
                if terms.len() < 2 {
                    continue;
                }
                let rhs = (next() % 5) as f64;
                if next() % 4 == 0 {
                    b.add_constraint(format!("r{i}"), &terms, -rhs, f64::INFINITY);
                } else {
                    b.add_constraint(format!("r{i}"), &terms, f64::NEG_INFINITY, rhs);
                }
            }
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Integer; n];
            if lp.num_rows() == 0 {
                continue;
            }
            let mut report = ProbeReport::OFF;
            let mut imp = Implications::default();
            let tol = Tolerances {
                feas: 1e-9,
                int: 1e-9,
            };
            let probed = probe_recording_until(
                &lp,
                tol,
                &ProbeBudget::default(),
                &mut report,
                &|| false,
                None,
                Some(&mut imp),
            );
            let Ok(probed) = probed else { continue };
            let model = probed.unwrap_or_else(|| lp.clone());
            let Some((lifted, done)) = lift_implied(&model, &imp) else {
                continue;
            };
            assert!(done.rows > 0);
            assert_eq!(lifted.nnz(), model.nnz() + done.rows);
            lifted_models += 1;
            // Every integer point in the box feasible for `lp` is feasible for `lifted`.
            let ranges: Vec<usize> = (0..n).map(|j| lp.col_upper[j] as usize + 1).collect();
            let total: usize = ranges.iter().product();
            for code in 0..total {
                let mut c = code;
                let x: Vec<f64> = ranges
                    .iter()
                    .map(|&r| {
                        let v = (c % r) as f64;
                        c /= r;
                        v
                    })
                    .collect();
                let holds = |l: &Model| {
                    (0..l.num_rows()).all(|i| {
                        let mut act = 0.0;
                        for (j, &xj) in x.iter().enumerate() {
                            for k in l.col_ptr[j]..l.col_ptr[j + 1] {
                                if l.row_idx[k] == i {
                                    act += l.val[k] * xj;
                                }
                            }
                        }
                        act <= l.row_upper[i] + 1e-9 && act >= l.row_lower[i] - 1e-9
                    })
                };
                if holds(&lp) {
                    assert!(holds(&lifted), "point {x:?} cut off by a lifting");
                }
            }
        }
        assert!(lifted_models >= 20, "lifted on {lifted_models} models only");
    }
}
