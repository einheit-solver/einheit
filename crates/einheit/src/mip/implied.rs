//! **Implied integers**: continuous columns that take integer values without being declared
//! integer (Achterberg, Bixby, Gu, Rothberg & Weninger 2020, *Presolve Reductions in Mixed
//! Integer Programming*, §7.6).
//!
//! Two arguments mark a continuous column `j`:
//!
//! * **Primal.** An equation holds `j`, every other column of it is integer, every
//!   `a_ik / a_ij` is integral and so is `b_i / a_ij`. Then `x_j` is integral in every feasible
//!   point.
//! * **Dual.** The bounds of `j` are integral or infinite, and every row that holds `j` passes
//!   the same test on each of its finite sides. With the other columns fixed at integers, the
//!   values `x_j` may take form an interval with integral ends, and a linear objective is best at
//!   an end. So some optimal point has `x_j` integral; a feasible point need not.
//!
//! "Integer" in both tests means declared integer or already marked. A row counts for a column
//! only once that column is the last unmarked continuous column in it, so no two columns marked
//! by the dual argument share a row and none sits in the equation that marks a column by the
//! primal argument. Under that order the arguments compose: there is an optimal point at which
//! every marked column is integral.
//!
//! [`detect`] is one pass over the matrix and its row-major copy. The first reader is the
//! objective lattice of the prune rule ([`crate::mip::prune::PruneRule::with_implied_integers`]).

use crate::lp::Model;

/// What [`detect`] found for one column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Implied {
    /// Declared integer, or a continuous column no argument marks.
    No,
    /// Integral in every feasible point (the primal argument).
    Primal,
    /// Integral at some optimal point (the dual argument).
    Dual,
}

/// The implied integers of a model, one entry a column.
#[derive(Debug, Clone)]
pub struct ImpliedIntegers {
    marks: Vec<Implied>,
    primal: usize,
    dual: usize,
}

impl ImpliedIntegers {
    /// What was found for column `j`.
    #[must_use]
    pub fn of(&self, j: usize) -> Implied {
        self.marks.get(j).copied().unwrap_or(Implied::No)
    }

    /// Whether column `j` is a continuous column marked by either argument.
    #[must_use]
    pub fn is_implied(&self, j: usize) -> bool {
        self.of(j) != Implied::No
    }

    /// Whether column `j` is a continuous column that is integral in every feasible point (the
    /// primal argument). This holds under any bounds and beside any valid cut, so a reader may
    /// treat the column as an integer anywhere in the search. A column marked by the dual
    /// argument is integral at some optimal point only and does not count here.
    #[must_use]
    pub fn always_integral(&self, j: usize) -> bool {
        self.of(j) == Implied::Primal
    }

    /// Columns marked by the primal argument.
    #[must_use]
    pub fn primal(&self) -> usize {
        self.primal
    }

    /// Columns marked by the dual argument.
    #[must_use]
    pub fn dual(&self) -> usize {
        self.dual
    }

    /// Columns marked by either argument.
    #[must_use]
    pub fn count(&self) -> usize {
        self.primal + self.dual
    }
}

/// How far from an integer a ratio may lie and still count as integral, relative to its size.
const RATIO_TOL: f64 = 1e-9;

/// Whether `v` is an integer small enough for `f64` to hold exactly.
#[inline]
fn integral(v: f64) -> bool {
    v.abs() < 2f64.powi(52) && (v - v.round()).abs() <= RATIO_TOL * v.abs().max(1.0)
}

/// Whether `v` is integral or infinite: the test for a bound or a row side.
#[inline]
fn integral_or_infinite(v: f64) -> bool {
    v.is_infinite() || integral(v)
}

/// What a row says about the one unmarked continuous column left in it.
#[derive(Clone, Copy)]
struct RowVerdict {
    /// Every other coefficient is an integral multiple of the column's, and every finite side is.
    dual: bool,
    /// As `dual`, and the row is an equation.
    primal: bool,
}

/// Find the implied integers of `lp`.
///
/// Linear in the nonzeros of the matrix: a row is read once, when one unmarked continuous column
/// is left in it.
#[must_use]
pub fn detect(lp: &Model) -> ImpliedIntegers {
    let n = lp.num_cols();
    let m = lp.num_rows();
    let mut marks = vec![Implied::No; n];
    let mut found = ImpliedIntegers {
        marks: Vec::new(),
        primal: 0,
        dual: 0,
    };
    let continuous: Vec<bool> = (0..n).map(|j| !lp.is_integer(j)).collect();
    if !continuous.iter().any(|&c| c) {
        found.marks = marks;
        return found;
    }

    // The row-major copy of the matrix, flat: `row_start[i]..row_start[i + 1]` indexes row `i`.
    let mut row_start = vec![0usize; m + 1];
    for &i in &lp.row_idx {
        row_start[i + 1] += 1;
    }
    for i in 0..m {
        row_start[i + 1] += row_start[i];
    }
    let nnz = lp.nnz();
    let mut row_col = vec![0u32; nnz];
    let mut row_val = vec![0.0f64; nnz];
    let mut fill = row_start.clone();
    // Unmarked continuous columns left in each row.
    let mut open = vec![0u32; m];
    for (j, &is_continuous) in continuous.iter().enumerate() {
        for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[p];
            let at = fill[i];
            #[allow(clippy::cast_possible_truncation)]
            {
                row_col[at] = j as u32;
            }
            row_val[at] = lp.val[p];
            fill[i] += 1;
            if is_continuous {
                open[i] += 1;
            }
        }
    }
    drop(fill);

    // Per continuous column: rows not yet read in its favour, whether a read row refused it, and
    // whether an equation marks it.
    let mut waiting: Vec<u32> = (0..n)
        .map(|j| {
            #[allow(clippy::cast_possible_truncation)]
            let rows = (lp.col_ptr[j + 1] - lp.col_ptr[j]) as u32;
            rows
        })
        .collect();
    let mut refused = vec![false; n];
    let mut by_equation = vec![false; n];
    let bounds_fit: Vec<bool> = (0..n)
        .map(|j| integral_or_infinite(lp.col_lower[j]) && integral_or_infinite(lp.col_upper[j]))
        .collect();

    // Read row `i`, which has one unmarked continuous column left; return that column and the
    // row's verdict on it.
    let read = |i: usize, marks: &[Implied]| -> Option<(usize, RowVerdict)> {
        let span = row_start[i]..row_start[i + 1];
        let mut own = None;
        for p in span.clone() {
            let k = row_col[p] as usize;
            if continuous[k] && marks[k] == Implied::No {
                own = Some((k, row_val[p]));
                break;
            }
        }
        let (j, a) = own?;
        if a == 0.0 {
            return Some((
                j,
                RowVerdict {
                    dual: false,
                    primal: false,
                },
            ));
        }
        let ratios = span
            .clone()
            .all(|p| row_col[p] as usize == j || integral(row_val[p] / a));
        let (lo, hi) = (lp.row_lower[i], lp.row_upper[i]);
        let sides = integral_or_infinite(lo / a) && integral_or_infinite(hi / a);
        let equation = lo == hi && lo.is_finite();
        Some((
            j,
            RowVerdict {
                dual: ratios && sides,
                primal: ratios && sides && equation,
            },
        ))
    };

    // Columns to look at again: a row was read for them, or they hold no row at all.
    let mut queue: Vec<usize> = Vec::new();
    for (i, &left) in open.iter().enumerate() {
        if left == 1
            && let Some((j, verdict)) = read(i, &marks)
        {
            waiting[j] -= 1;
            refused[j] |= !verdict.dual;
            by_equation[j] |= verdict.primal;
            queue.push(j);
        }
    }
    queue.extend((0..n).filter(|&j| continuous[j] && waiting[j] == 0));

    while let Some(j) = queue.pop() {
        if marks[j] != Implied::No {
            continue;
        }
        let mark = if by_equation[j] {
            Implied::Primal
        } else if waiting[j] == 0 && !refused[j] && bounds_fit[j] {
            Implied::Dual
        } else {
            continue;
        };
        marks[j] = mark;
        match mark {
            Implied::Primal => found.primal += 1,
            Implied::Dual => found.dual += 1,
            Implied::No => {}
        }
        // The rows of `j` have one continuous column fewer; a row left with one is read for it.
        for p in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[p];
            open[i] -= 1;
            if open[i] == 1
                && let Some((k, verdict)) = read(i, &marks)
            {
                waiting[k] -= 1;
                refused[k] |= !verdict.dual;
                by_equation[k] |= verdict.primal;
                queue.push(k);
            }
        }
    }
    found.marks = marks;
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// `x`, `y` integer in [0, 10]; one continuous `z` with the given bounds; rows of
    /// `(x, y, z)` coefficients with their sides.
    fn model(z: (f64, f64), rows: &[([f64; 3], f64, f64)]) -> Model {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 10.0);
        let y = b.add_var("y", 0.0, 0.0, 10.0);
        let zc = b.add_var("z", 1.0, z.0, z.1);
        for (i, (a, lo, hi)) in rows.iter().enumerate() {
            b.add_constraint(
                format!("r{i}"),
                &[(x, a[0]), (y, a[1]), (zc, a[2])],
                *lo,
                *hi,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Integer, VarType::Continuous];
        lp
    }

    const INF: f64 = f64::INFINITY;

    #[test]
    fn an_equation_over_integers_marks_the_column_by_the_primal_argument() {
        // z = 2x + 3y − 4, written as 2x + 3y − z = 4.
        let lp = model((-INF, INF), &[([2.0, 3.0, -1.0], 4.0, 4.0)]);
        let got = detect(&lp);
        assert_eq!(got.of(2), Implied::Primal);
        assert!(got.always_integral(2));
        assert_eq!((got.primal(), got.dual()), (1, 0));
        assert!(
            !got.is_implied(0),
            "a declared integer is not an implied one"
        );
    }

    #[test]
    fn the_coefficient_of_the_column_divides_the_row() {
        // 4x + 6y − 2z = 8: the ratios are 2, 3 and 4.
        let lp = model((-INF, INF), &[([4.0, 6.0, -2.0], 8.0, 8.0)]);
        assert_eq!(detect(&lp).of(2), Implied::Primal);
        // 4x + 5y − 2z = 8: 5 / 2 is not integral.
        let lp = model((-INF, INF), &[([4.0, 5.0, -2.0], 8.0, 8.0)]);
        assert_eq!(detect(&lp).of(2), Implied::No);
        // 4x + 6y − 2z = 7: the side is not a multiple.
        let lp = model((-INF, INF), &[([4.0, 6.0, -2.0], 7.0, 7.0)]);
        assert_eq!(detect(&lp).of(2), Implied::No);
    }

    #[test]
    fn inequalities_over_integers_mark_the_column_by_the_dual_argument() {
        // z ≥ x + 2y and z ≥ 3x − y, z free: min z ends at the larger of two integers.
        let rows = [([-1.0, -2.0, 1.0], 0.0, INF), ([-3.0, 1.0, 1.0], 0.0, INF)];
        let lp = model((-INF, INF), &rows);
        let got = detect(&lp);
        assert_eq!(got.of(2), Implied::Dual);
        assert_eq!((got.primal(), got.dual()), (0, 1));
        assert!(got.is_implied(2));
        assert!(
            !got.always_integral(2),
            "integral at an optimum, not everywhere"
        );
    }

    #[test]
    fn the_dual_argument_needs_every_row_and_integral_bounds() {
        let good = ([-1.0, -2.0, 1.0], 0.0, INF);
        // A second row with a fractional coefficient.
        let lp = model((-INF, INF), &[good, ([-0.5, 1.0, 1.0], 0.0, INF)]);
        assert_eq!(detect(&lp).of(2), Implied::No);
        // A second row with a fractional side.
        let lp = model((-INF, INF), &[good, ([-3.0, 1.0, 1.0], 0.5, INF)]);
        assert_eq!(detect(&lp).of(2), Implied::No);
        // A fractional bound on the column.
        let lp = model((0.5, INF), &[good]);
        assert_eq!(detect(&lp).of(2), Implied::No);
        // Integral bounds are fine.
        let lp = model((1.0, 7.0), &[good]);
        assert_eq!(detect(&lp).of(2), Implied::Dual);
    }

    #[test]
    fn an_equation_marks_the_column_whatever_its_other_rows_say() {
        // The equation fixes z's integrality; the fractional inequality cannot undo it.
        let rows = [([2.0, 3.0, -1.0], 4.0, 4.0), ([0.5, 0.0, 1.0], -INF, 9.5)];
        let lp = model((-INF, INF), &rows);
        assert_eq!(detect(&lp).of(2), Implied::Primal);
    }

    /// `x` integer; `u`, `v` continuous; the rows are over `(x, u, v)`.
    fn two_continuous(rows: &[([f64; 3], f64, f64)]) -> Model {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 10.0);
        let u = b.add_var("u", 0.0, -INF, INF);
        let v = b.add_var("v", 1.0, -INF, INF);
        for (i, (a, lo, hi)) in rows.iter().enumerate() {
            let terms: Vec<_> = [(x, a[0]), (u, a[1]), (v, a[2])]
                .into_iter()
                .filter(|t| t.1 != 0.0)
                .collect();
            b.add_constraint(format!("r{i}"), &terms, *lo, *hi);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Continuous, VarType::Continuous];
        lp
    }

    #[test]
    fn a_column_marked_by_an_equation_counts_as_integer_in_the_next_row() {
        // u = 3x (an equation over integers), then v = 2u + x.
        let rows = [([3.0, -1.0, 0.0], 0.0, 0.0), ([1.0, 2.0, -1.0], 0.0, 0.0)];
        let got = detect(&two_continuous(&rows));
        assert_eq!(got.of(1), Implied::Primal);
        assert_eq!(got.of(2), Implied::Primal);
    }

    #[test]
    fn two_continuous_columns_in_one_row_mark_neither() {
        // v ≥ u + x with nothing to say u is integral.
        let rows = [([-1.0, -1.0, 1.0], 0.0, INF)];
        let got = detect(&two_continuous(&rows));
        assert_eq!(got.count(), 0);
    }

    #[test]
    fn a_column_marked_by_the_dual_argument_opens_no_row() {
        // u ≥ x alone would mark u by the dual argument, but u also sits in v's row, so that row
        // has two continuous columns and u's dual argument does not hold all its rows.
        let rows = [([-1.0, 1.0, 0.0], 0.0, INF), ([0.0, -1.0, 1.0], 0.0, INF)];
        let got = detect(&two_continuous(&rows));
        assert_eq!(got.count(), 0);
    }

    #[test]
    fn a_model_without_continuous_columns_has_none() {
        let mut lp = model((-INF, INF), &[([2.0, 3.0, -1.0], 4.0, 4.0)]);
        lp.col_type = vec![VarType::Integer; 3];
        assert_eq!(detect(&lp).count(), 0);
    }
}
