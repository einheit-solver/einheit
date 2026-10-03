//! A sub-MIP at the root over a neighbourhood of the root LP point.
//!
//! Two neighbourhoods, chosen by whether the root heuristics found an incumbent:
//!
//! - **RINS**, relaxation-induced neighbourhood search (Danna, Rothberg & Le Pape 2005), with an
//!   incumbent: every integer column on which the incumbent and the root LP point agree is fixed
//!   at that value, and a row requires the objective to improve on the incumbent. Where the two
//!   agree is where the incumbent is most likely right; the sub-MIP searches where they do not.
//! - **RENS**, relaxation enforced neighbourhood search (Berthold 2014), without one: every integer
//!   column with an integral root LP value is fixed there, and every other is restricted to the
//!   floor and ceiling of its value. The sub-MIP looks for a first incumbent among the roundings of
//!   the LP point.
//!
//! Either way the sub-model is solved as a MIP under a node and time budget. Its point is only a
//! candidate: the caller verifies it on the model the search runs on, as it verifies every
//! candidate, so the sub-MIP can offer a point and never admit one. The neighbourhood is skipped
//! when it fixes too few columns, since the sub-MIP is then close to the whole model and its budget
//! is better spent on the tree.

use einheit_lp::{Lp, Sense};

use crate::cuts::{self, Cut};
use crate::propagate::RowView;

/// The least share of the integer columns a neighbourhood must fix. Provisional, not fitted.
pub const MIN_FIXED_SHARE: f64 = 0.3;

/// The most a neighbourhood may fix: above it, the fixed integer columns that share a row with a
/// free one are freed, row by row, until the share is at most this. A neighbourhood that fixes
/// nearly everything leaves the sub-MIP no room to move. Provisional, not fitted.
pub const MAX_FIXED_SHARE: f64 = 0.8;

/// The sub-MIP's node budget. Provisional, not fitted.
pub const NODE_BUDGET: u64 = 1_000;

/// The share of the remaining solve time the sub-MIP may spend. Provisional, not fitted.
pub const TIME_SHARE: f64 = 0.1;

/// The sub-MIP's time cap in seconds, and its budget when the solve has no time limit.
/// Provisional, not fitted.
pub const TIME_CAP: f64 = 10.0;

/// The least budget, in seconds, worth starting a sub-MIP for.
pub const MIN_TIME: f64 = 0.05;

/// Which neighbourhood the sub-MIP searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kind {
    /// No sub-MIP ran.
    #[default]
    None,
    /// Around an incumbent ([`rins`]).
    Rins,
    /// Around the LP point alone ([`rens`]).
    Rens,
}

impl Kind {
    /// The token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::None => "none",
            Kind::Rins => "rins",
            Kind::Rens => "rens",
        }
    }
}

/// Why the root sub-MIP ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stop {
    /// It was off, or the root concluded before it could run.
    #[default]
    NotRun,
    /// The neighbourhood fixes fewer than [`MIN_FIXED_SHARE`] of the integer columns.
    FewFixings,
    /// Too little time was left for a sub-MIP.
    Time,
    /// The sub-MIP found no point (RENS) or no better point (RINS) within its budget.
    NoPoint,
    /// The sub-MIP's point failed verification on the searched model.
    VerifyFailed,
    /// The sub-MIP's point verified and was offered.
    Found,
}

impl Stop {
    /// The token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Stop::NotRun => "not-run",
            Stop::FewFixings => "few-fixings",
            Stop::Time => "time",
            Stop::NoPoint => "no-point",
            Stop::VerifyFailed => "verify-failed",
            Stop::Found => "found",
        }
    }
}

/// A neighbourhood of the root LP point in `model`.
#[derive(Debug)]
pub struct Neighbourhood {
    /// `model` with the neighbourhood's bounds, and for RINS the improvement row appended.
    pub sub: Lp,
    /// Integer columns fixed.
    pub fixed: usize,
    /// Integer columns in the model.
    pub integers: usize,
}

impl Neighbourhood {
    /// The share of the integer columns fixed.
    #[must_use]
    pub fn fixed_share(&self) -> f64 {
        if self.integers == 0 {
            0.0
        } else {
            self.fixed as f64 / self.integers as f64
        }
    }
}

/// The RINS neighbourhood: every integer column whose root LP value lies within `int_tol` of the
/// incumbent's (an integral value) is fixed there, and one row requires the objective to beat
/// `incumbent`'s by at least `improve` (a positive margin in objective units). Every other column
/// keeps `model`'s bounds, so the sub-model holds every point of `model` that agrees with the
/// incumbent on the fixed columns and improves on it.
#[must_use]
pub fn rins(
    model: &Lp,
    root_x: &[f64],
    incumbent: &[f64],
    int_tol: f64,
    improve: f64,
) -> Neighbourhood {
    let mut sub = model.clone();
    let (mut fixed, mut integers) = (0usize, 0usize);
    for j in 0..model.num_cols() {
        if !model.is_integer(j) {
            continue;
        }
        integers += 1;
        let v = incumbent[j].round();
        if (root_x[j] - v).abs() <= int_tol && (incumbent[j] - v).abs() <= int_tol {
            let v = v.clamp(model.col_lower[j], model.col_upper[j]);
            sub.col_lower[j] = v;
            sub.col_upper[j] = v;
            fixed += 1;
        }
    }
    widen(model, &mut sub, &mut fixed, integers);
    // The improvement row, in the `≤` form `with_cuts` appends: `Σ c·x ≤ z − improve` when
    // minimising, `−Σ c·x ≤ −(z + improve)` when maximising, `z` the incumbent's objective
    // without the model's constant.
    let z: f64 = model.obj.iter().zip(incumbent).map(|(c, x)| c * x).sum();
    let sign = if model.sense == Sense::Minimize {
        1.0
    } else {
        -1.0
    };
    let (cols, coefs): (Vec<usize>, Vec<f64>) = model
        .obj
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c != 0.0)
        .map(|(j, &c)| (j, sign * c))
        .unzip();
    let sub = if cols.is_empty() {
        sub
    } else {
        cuts::with_cuts(
            &sub,
            &[Cut {
                cols,
                coefs,
                rhs: sign * z - improve,
            }],
        )
    };
    Neighbourhood {
        sub,
        fixed,
        integers,
    }
}

/// The RENS neighbourhood: every integer column whose root LP value is integral within `int_tol`
/// is fixed there, and every other is restricted to the floor and ceiling of its value, inside
/// `model`'s bounds. Every rounding of the LP point lies in it.
#[must_use]
pub fn rens(model: &Lp, root_x: &[f64], int_tol: f64) -> Neighbourhood {
    let mut sub = model.clone();
    let (mut fixed, mut integers) = (0usize, 0usize);
    for (j, &v) in root_x.iter().enumerate().take(model.num_cols()) {
        if !model.is_integer(j) {
            continue;
        }
        integers += 1;
        let (lo, hi) = (model.col_lower[j], model.col_upper[j]);
        if (v - v.round()).abs() <= int_tol {
            let v = v.round().clamp(lo, hi);
            sub.col_lower[j] = v;
            sub.col_upper[j] = v;
            fixed += 1;
        } else {
            sub.col_lower[j] = v.floor().max(lo);
            sub.col_upper[j] = v.ceil().min(hi);
        }
    }
    widen(model, &mut sub, &mut fixed, integers);
    Neighbourhood {
        sub,
        fixed,
        integers,
    }
}

/// Free fixed integer columns of `sub` until at most [`MAX_FIXED_SHARE`] of the `integers` are
/// fixed: in rounds, every fixed integer column that shares a row with a reached column, in row
/// order, back to `model`'s bounds. The free integer columns are reached at the start, and so is
/// every continuous column of a row a reached column is in, one round later. Freeing grows the
/// neighbourhood out from where the incumbent and the LP point disagree (RINS) or the LP point is
/// fractional (RENS), which is where a better or a first point has to differ from them. Passing
/// through continuous columns lets it cross a network's flow rows, where integer columns share no
/// row with each other.
fn widen(model: &Lp, sub: &mut Lp, fixed: &mut usize, integers: usize) {
    let target = (MAX_FIXED_SHARE * integers as f64).floor() as usize;
    if *fixed <= target {
        return;
    }
    let rows = RowView::new(model);
    let is_fixed = |sub: &Lp, j: usize| model.is_integer(j) && sub.col_lower[j] == sub.col_upper[j];
    let mut reached: Vec<bool> = (0..model.num_cols())
        .map(|j| model.is_integer(j) && !is_fixed(sub, j))
        .collect();
    let mut row_done = vec![false; model.num_rows()];
    while *fixed > target {
        // The columns reached at the start of this round seed it.
        let seeds = reached.clone();
        let mut grew = false;
        'rows: for (i, done) in row_done.iter_mut().enumerate() {
            if *done {
                continue;
            }
            let (cols, _) = rows.row(i);
            if !cols.iter().any(|&j| seeds[j as usize]) {
                continue;
            }
            *done = true;
            for &j in cols {
                let j = j as usize;
                if !reached[j] {
                    reached[j] = true;
                    grew = true;
                }
                if *fixed <= target {
                    break 'rows;
                }
                if is_fixed(sub, j) && model.col_lower[j] < model.col_upper[j] {
                    sub.col_lower[j] = model.col_lower[j];
                    sub.col_upper[j] = model.col_upper[j];
                    *fixed -= 1;
                }
            }
        }
        if !grew {
            return; // nothing reached touches a fixed column: the share cannot fall further
        }
    }
}

/// The improvement the RINS row asks for over the incumbent `point`, in objective units. When
/// every objective coefficient sits on an integer column and is itself integral, every
/// integer-feasible objective value is an integer, so a better point improves by at least 1 and
/// the row asks for `1 − 1e-6`. Otherwise it asks for a relative `1e-6`, which only keeps the
/// sub-MIP from returning the incumbent itself.
#[must_use]
pub fn improvement(model: &Lp, point: &[f64], int_tol: f64) -> f64 {
    let integral = model
        .obj
        .iter()
        .enumerate()
        .all(|(j, &c)| c == 0.0 || (model.is_integer(j) && c.fract() == 0.0));
    let z: f64 = model.obj.iter().zip(point).map(|(c, x)| c * x).sum();
    let snapped = point
        .iter()
        .enumerate()
        .all(|(j, &x)| !model.is_integer(j) || (x - x.round()).abs() <= int_tol);
    if integral && snapped {
        1.0 - 1e-6
    } else {
        1e-6 * z.abs().max(1.0)
    }
}

/// The time the sub-MIP may spend, given the solve's remaining seconds (`None` = no limit).
#[must_use]
pub fn time_budget(remaining: Option<f64>) -> f64 {
    remaining.map_or(TIME_CAP, |r| (r * TIME_SHARE).min(TIME_CAP))
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{LpBuilder, VarType};

    /// Minimise `x0 + x1 + 2·x2` over binaries: the agreeing column is fixed, the others are left
    /// free, and the improvement row asks for less than the incumbent's 3.
    #[test]
    fn rins_fixes_the_agreeing_columns_and_appends_the_improvement_row() {
        let mut b = LpBuilder::new();
        let x0 = b.add_var("x0", 1.0, 0.0, 1.0);
        let x1 = b.add_var("x1", 1.0, 0.0, 1.0);
        let x2 = b.add_var("x2", 2.0, 0.0, 1.0);
        b.add_constraint("r", &[(x0, 1.0), (x1, 1.0), (x2, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let nb = rins(&lp, &[1.0, 0.5, 0.0], &[1.0, 0.0, 1.0], 1e-6, 0.5);
        assert_eq!(
            (nb.fixed, nb.integers),
            (1, 3),
            "only x0 agrees at an integral value"
        );
        assert_eq!((nb.sub.col_lower[0], nb.sub.col_upper[0]), (1.0, 1.0));
        assert_eq!((nb.sub.col_lower[2], nb.sub.col_upper[2]), (0.0, 1.0));
        assert_eq!(nb.sub.num_rows(), 2);
        assert_eq!(nb.sub.row_upper[1], 3.0 - 0.5);
        assert!((nb.fixed_share() - 1.0 / 3.0).abs() < 1e-12);
    }

    /// Maximising, the row is `−Σ c·x ≤ −(z + improve)`.
    #[test]
    fn rins_negates_the_row_of_a_maximised_objective() {
        let mut b = LpBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 3.0, 0.0, 4.0);
        b.add_constraint("r", &[(x, 1.0)], f64::NEG_INFINITY, 3.5);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer];
        let nb = rins(&lp, &[3.5], &[2.0], 1e-6, 1.0);
        assert_eq!(nb.fixed, 0);
        assert_eq!(nb.sub.row_upper[1], -(6.0 + 1.0));
    }

    /// RENS fixes the integral LP values, boxes the fractional ones to their roundings, leaves the
    /// continuous column alone and appends no row.
    #[test]
    fn rens_fixes_the_integral_values_and_boxes_the_rest() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 9.0);
        let y = b.add_var("y", 1.0, 0.0, 9.0);
        let c = b.add_var("c", 1.0, 0.0, 9.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0), (c, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Integer, VarType::Continuous];
        let nb = rens(&lp, &[4.0, 2.4, 0.7], 1e-6);
        assert_eq!((nb.fixed, nb.integers), (1, 2));
        assert_eq!((nb.sub.col_lower[0], nb.sub.col_upper[0]), (4.0, 4.0));
        assert_eq!((nb.sub.col_lower[1], nb.sub.col_upper[1]), (2.0, 3.0));
        assert_eq!((nb.sub.col_lower[2], nb.sub.col_upper[2]), (0.0, 9.0));
        assert_eq!(nb.sub.num_rows(), 1);
    }

    /// A neighbourhood fixing nearly everything is widened out from the free column through the
    /// rows it shares: a chain `x0 + x1 ≥ 1, x1 + x2 ≥ 1, …` over ten binaries with only `x0` free
    /// frees `x1` first, then `x2`, until at most 80 % are fixed.
    #[test]
    fn a_neighbourhood_that_fixes_nearly_everything_is_widened_along_the_rows() {
        let mut b = LpBuilder::new();
        let x: Vec<_> = (0..10)
            .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
            .collect();
        for j in 0..9 {
            b.add_constraint(
                format!("r{j}"),
                &[(x[j], 1.0), (x[j + 1], 1.0)],
                1.0,
                f64::INFINITY,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 10];
        // The incumbent and the LP agree everywhere but on x0.
        let mut root = vec![1.0; 10];
        root[0] = 0.5;
        let nb = rins(&lp, &root, &[1.0; 10], 1e-6, 0.5);
        assert_eq!(nb.integers, 10);
        assert_eq!(nb.fixed, 8, "widened from 9 fixed to the 80 % ceiling");
        assert_eq!(
            (nb.sub.col_lower[1], nb.sub.col_upper[1]),
            (0.0, 1.0),
            "x1 shares r0 with x0"
        );
        assert_eq!(
            (nb.sub.col_lower[9], nb.sub.col_upper[9]),
            (1.0, 1.0),
            "x9 stays fixed"
        );
    }

    /// On a fixed-charge path the binaries share no row: each sits in its own linking row
    /// `x_k ≤ y_k`, and the flows meet in balance rows `x_k − x_{k+1} = 0`. Widening crosses the
    /// flows, freeing `y1` from the free `y0` by way of `x0` and `x1`.
    #[test]
    fn widening_crosses_continuous_columns() {
        let mut b = LpBuilder::new();
        let y: Vec<_> = (0..10)
            .map(|k| b.add_var(format!("y{k}"), 1.0, 0.0, 1.0))
            .collect();
        let x: Vec<_> = (0..10)
            .map(|k| b.add_var(format!("x{k}"), 0.0, 0.0, 1.0))
            .collect();
        for k in 0..10 {
            b.add_constraint(
                format!("link{k}"),
                &[(x[k], 1.0), (y[k], -1.0)],
                f64::NEG_INFINITY,
                0.0,
            );
        }
        for k in 0..9 {
            b.add_constraint(
                format!("bal{k}"),
                &[(x[k], 1.0), (x[k + 1], -1.0)],
                0.0,
                0.0,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = [vec![VarType::Binary; 10], vec![VarType::Continuous; 10]].concat();
        // The incumbent and the LP agree on every binary but y0.
        let mut root = vec![1.0; 20];
        root[0] = 0.5;
        let nb = rins(&lp, &root, &[1.0; 20], 1e-6, 0.5);
        assert_eq!(nb.integers, 10);
        assert_eq!(nb.fixed, 8, "widened from 9 fixed to the 80 % ceiling");
        assert_eq!(
            (nb.sub.col_lower[1], nb.sub.col_upper[1]),
            (0.0, 1.0),
            "y1 is reached through x0, bal0 and x1"
        );
        assert_eq!(
            (nb.sub.col_lower[9], nb.sub.col_upper[9]),
            (1.0, 1.0),
            "y9 stays fixed"
        );
    }

    /// Integral costs on integer columns allow a whole unit; a cost on a continuous column does not.
    #[test]
    fn the_improvement_is_a_unit_only_for_an_integral_objective() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 2.0, 0.0, 4.0);
        let y = b.add_var("y", 0.0, 0.0, 4.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Continuous];
        assert!((improvement(&lp, &[3.0, 0.5], 1e-6) - (1.0 - 1e-6)).abs() < 1e-12);
        lp.obj[1] = 0.5;
        assert!((improvement(&lp, &[3.0, 0.5], 1e-6) - 1e-6 * 6.25).abs() < 1e-12);
    }

    #[test]
    fn the_time_budget_is_a_share_of_what_is_left_under_a_cap() {
        assert_eq!(time_budget(None), TIME_CAP);
        assert!((time_budget(Some(20.0)) - 2.0).abs() < 1e-12);
        assert_eq!(time_budget(Some(1e6)), TIME_CAP);
    }
}
