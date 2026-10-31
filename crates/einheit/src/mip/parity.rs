//! Parity reasoning: proving a model infeasible from what its equations say modulo 2.
//!
//! An equation `Σ_j a_j·x_j = b` whose columns are all integer, and whose coefficients `a_j` and
//! right-hand side `b` are integers, holds modulo 2 at every integer point that satisfies it:
//! `Σ_{a_j odd} x_j ≡ b (mod 2)`. A column fixed at an integer value moves into the right-hand
//! side. The check collects those congruences over the model, lets every other column's parity be
//! a free unknown in GF(2), and runs Gaussian elimination. A row that reduces to `0 ≡ 1` proves
//! that no integer point satisfies the equations together, so the model is infeasible, and the
//! search never starts. Any other outcome proves nothing, and the search runs as it would have
//! without the check. Each parity varies freely, which relaxes the model, so an inconsistency in
//! the relaxation is an inconsistency in the model.
//!
//! Lights Out puzzles are the standard example: every row is `Σ_{i's neighbours} x_j − 2·y_i = 1`,
//! the parity system is the whole problem, and branch and bound alone can only enumerate it.
//!
//! **Tolerances.** An incumbent passes verification when every row's activity is within
//! `feas_tol · max(1, |activity|)` of its side ([`crate::mip::incumbent::verify`]). With a large side
//! that band admits an integer activity one away from `b`, and the congruence would no longer be
//! exact. A row is therefore used only when `feas_tol · (max(1, |b|) + 1) < 1`, and a fixed column
//! is folded into `b` only under the same bound on its value. A continuous column, a fractional
//! coefficient or right-hand side, or an inequality leaves the row out.
//!
//! **Cost.** Two passes over the matrix find the congruences. The elimination runs on dense rows
//! of bits, and is skipped (proving nothing) when its word operations would exceed
//! [`WORK_PER_NONZERO`] per nonzero of the model, or [`WORK_FLOOR`] on a small model.

use crate::lp::Lp;

/// Word operations the elimination may spend per nonzero of the model. Provisional, not fitted:
/// it keeps the check within a small multiple of one pass over the matrix, so a model whose parity
/// system is large and dense (many set-partitioning equations, say) skips the elimination.
pub const WORK_PER_NONZERO: u64 = 64;

/// The elimination's budget on a model small enough that [`WORK_PER_NONZERO`] would starve it.
/// Provisional, not fitted: about a millisecond of word operations.
pub const WORK_FLOOR: u64 = 1 << 20;

/// The largest magnitude at which every integer is an `f64` and survives the cast to `i64`.
const MAX_EXACT: f64 = 9_007_199_254_740_992.0; // 2^53

/// What the parity check concluded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityOutcome {
    /// The check did not run ([`Options::parity`](crate::mip::Options::parity) off).
    Off,
    /// No equation qualifies, or none has an odd coefficient on a free column.
    NoRows,
    /// The congruences have a solution: nothing is proved.
    Consistent,
    /// The elimination would exceed its budget: nothing is proved.
    Budget,
    /// The congruences have no solution: the model has no integer point.
    Infeasible,
}

impl ParityOutcome {
    /// The token `--stats` prints.
    pub fn as_str(self) -> &'static str {
        match self {
            ParityOutcome::Off => "off",
            ParityOutcome::NoRows => "none",
            ParityOutcome::Consistent => "consistent",
            ParityOutcome::Budget => "budget",
            ParityOutcome::Infeasible => "infeasible",
        }
    }
}

/// The parity check's result and the size of the system it built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParityReport {
    /// What the check concluded.
    pub outcome: ParityOutcome,
    /// Equations whose congruence entered the system.
    pub rows: usize,
    /// Columns with an odd coefficient in one of those equations.
    pub cols: usize,
    /// The system's rank over GF(2); `0` unless the elimination ran.
    pub rank: usize,
}

impl ParityReport {
    /// The report of a solve that did not run the check.
    pub const OFF: ParityReport = ParityReport {
        outcome: ParityOutcome::Off,
        rows: 0,
        cols: 0,
        rank: 0,
    };
}

/// `v` as an integer, when it is one exactly and a verification band of `feas_tol` around it
/// cannot reach the next integer.
fn tight_integer(v: f64, feas_tol: f64) -> Option<i64> {
    let exact = v.is_finite() && v == v.trunc() && v.abs() <= MAX_EXACT;
    (exact && feas_tol * (v.abs().max(1.0) + 1.0) < 1.0).then_some(v as i64)
}

/// Whether the coefficient `a`, known to be an exact integer, is odd.
fn odd(a: f64) -> bool {
    (a as i64) & 1 == 1
}

/// Run the parity check on `lp` under the verification tolerance `feas_tol`.
pub fn check(lp: &Lp, feas_tol: f64) -> ParityReport {
    let m = lp.num_rows();
    let n = lp.num_cols();

    // Pass 1: which equations qualify, and the parity of each right-hand side after the fixed
    // columns move into it.
    let mut usable = vec![false; m];
    let mut rhs = vec![false; m];
    for i in 0..m {
        if lp.row_lower[i] == lp.row_upper[i]
            && let Some(b) = tight_integer(lp.row_lower[i], feas_tol)
        {
            usable[i] = true;
            rhs[i] = b & 1 == 1;
        }
    }
    let mut free = vec![false; n];
    for (j, is_free) in free.iter_mut().enumerate() {
        let integer = lp.is_integer(j);
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        let fixed = lo == hi;
        let value = if integer && fixed {
            tight_integer(lo, feas_tol)
        } else {
            None
        };
        *is_free = integer && !fixed;
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            let a = lp.val[k];
            if !usable[i] || a == 0.0 {
                continue;
            }
            let integral = a == a.trunc() && a.abs() <= MAX_EXACT;
            if !integer || !integral || (fixed && value.is_none()) {
                usable[i] = false;
            } else if let Some(v) = value
                && odd(a)
                && v & 1 == 1
            {
                rhs[i] = !rhs[i];
            }
        }
    }

    // Pass 2: number the free columns with an odd coefficient in a qualifying equation, and count
    // each equation's odd free terms.
    let mut col_id = vec![usize::MAX; n];
    let mut cols = 0usize;
    let mut odd_terms = vec![0u32; m];
    for j in (0..n).filter(|&j| free[j]) {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let i = lp.row_idx[k];
            if usable[i] && odd(lp.val[k]) {
                odd_terms[i] += 1;
                if col_id[j] == usize::MAX {
                    col_id[j] = cols;
                    cols += 1;
                }
            }
        }
    }
    let mut row_id = vec![usize::MAX; m];
    let mut rows = 0usize;
    for i in (0..m).filter(|&i| usable[i]) {
        if odd_terms[i] > 0 {
            row_id[i] = rows;
            rows += 1;
        } else if rhs[i] {
            // `0 ≡ 1` before any elimination: an equation of even terms and an odd side.
            return ParityReport {
                outcome: ParityOutcome::Infeasible,
                rows: rows + 1,
                cols,
                rank: 0,
            };
        }
    }
    if rows == 0 {
        return ParityReport {
            outcome: ParityOutcome::NoRows,
            rows: 0,
            cols: 0,
            rank: 0,
        };
    }

    let words = cols.div_ceil(64);
    let work = (rows as u64)
        .saturating_mul(words as u64)
        .saturating_mul(rows.min(cols) as u64);
    let budget = WORK_FLOOR.max(WORK_PER_NONZERO.saturating_mul(lp.nnz() as u64));
    if work > budget {
        return ParityReport {
            outcome: ParityOutcome::Budget,
            rows,
            cols,
            rank: 0,
        };
    }

    // The system as dense rows of bits, with each row's right-hand side beside it.
    let mut bits = vec![0u64; rows * words];
    let mut side = vec![false; rows];
    for i in (0..m).filter(|&i| row_id[i] != usize::MAX) {
        side[row_id[i]] = rhs[i];
    }
    for j in (0..n).filter(|&j| col_id[j] != usize::MAX) {
        let c = col_id[j];
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            let r = row_id[lp.row_idx[k]];
            if r != usize::MAX && odd(lp.val[k]) {
                // XOR, not OR: a repeated entry adds, and two odd terms make an even one.
                bits[r * words + c / 64] ^= 1u64 << (c % 64);
            }
        }
    }

    // Row echelon form. Rows below `rank` are zero in every column already eliminated, so each
    // XOR starts at the pivot's word.
    let mut rank = 0usize;
    for c in 0..cols {
        let (word, mask) = (c / 64, 1u64 << (c % 64));
        let Some(offset) = bits[rank * words..]
            .chunks_exact(words)
            .position(|row| row[word] & mask != 0)
        else {
            continue;
        };
        let pivot = rank + offset;
        if pivot != rank {
            for t in 0..words {
                bits.swap(pivot * words + t, rank * words + t);
            }
            side.swap(pivot, rank);
        }
        let pivot_side = side[rank];
        let (head, tail) = bits.split_at_mut((rank + 1) * words);
        let pivot_row = &head[rank * words + word..];
        for (below, row) in tail.chunks_exact_mut(words).enumerate() {
            if row[word] & mask != 0 {
                for (x, &p) in row[word..].iter_mut().zip(pivot_row) {
                    *x ^= p;
                }
                side[rank + 1 + below] ^= pivot_side;
            }
        }
        rank += 1;
        if rank == rows {
            break;
        }
    }
    // Every row from `rank` on is zero: a set side there is `0 ≡ 1`.
    let outcome = if side[rank..].iter().any(|&s| s) {
        ParityOutcome::Infeasible
    } else {
        ParityOutcome::Consistent
    };
    ParityReport {
        outcome,
        rows,
        cols,
        rank,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::LpBuilder;

    /// A model from equations over integer columns: `(coefficients by column, side)` per row,
    /// every column in `[lo, hi]`.
    fn model(cols: usize, lo: f64, hi: f64, rows: &[(&[(usize, f64)], f64)]) -> Lp {
        let mut b = LpBuilder::new();
        let vars: Vec<_> = (0..cols)
            .map(|j| b.add_var(format!("x{j}"), 0.0, lo, hi))
            .collect();
        for (r, (terms, side)) in rows.iter().enumerate() {
            let terms: Vec<_> = terms.iter().map(|&(j, a)| (vars[j], a)).collect();
            b.add_constraint(format!("r{r}"), &terms, *side, *side);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; cols];
        lp
    }

    #[test]
    fn contradictory_parities_are_infeasible() {
        // x0 + x1 = 1 and x0 + x1 + 2·x2 = 2: the same pair is odd and even.
        let lp = model(
            3,
            0.0,
            5.0,
            &[
                (&[(0, 1.0), (1, 1.0)], 1.0),
                (&[(0, 1.0), (1, 1.0), (2, 2.0)], 2.0),
            ],
        );
        let r = check(&lp, 1e-6);
        assert_eq!(r.outcome, ParityOutcome::Infeasible);
        assert_eq!((r.rows, r.cols), (2, 2));
    }

    #[test]
    fn consistent_parities_prove_nothing() {
        // x0 + x1 = 1 and x1 + x2 = 1 and x0 + x2 = 2: parity-consistent (x0 = x2 = 1, x1 = 0).
        let lp = model(
            3,
            0.0,
            5.0,
            &[
                (&[(0, 1.0), (1, 1.0)], 1.0),
                (&[(1, 1.0), (2, 1.0)], 1.0),
                (&[(0, 1.0), (2, 1.0)], 2.0),
            ],
        );
        let r = check(&lp, 1e-6);
        assert_eq!(r.outcome, ParityOutcome::Consistent);
        assert_eq!(r.rank, 2);
    }

    #[test]
    fn a_negative_side_reduces_to_its_parity() {
        // −x0 − x1 = −1 is x0 + x1 ≡ 1; with x0 + x1 = 4 the pair is both odd and even.
        let lp = model(
            2,
            -5.0,
            5.0,
            &[
                (&[(0, -1.0), (1, -1.0)], -1.0),
                (&[(0, 1.0), (1, 1.0)], 4.0),
            ],
        );
        assert_eq!(check(&lp, 1e-6).outcome, ParityOutcome::Infeasible);
        // −x0 − x1 = −3 is odd as well: consistent with x0 + x1 = 1.
        let lp = model(
            2,
            -5.0,
            5.0,
            &[
                (&[(0, -1.0), (1, -1.0)], -3.0),
                (&[(0, 1.0), (1, 1.0)], 1.0),
            ],
        );
        assert_eq!(check(&lp, 1e-6).outcome, ParityOutcome::Consistent);
    }

    #[test]
    fn a_continuous_column_leaves_its_equation_out() {
        // 2·y + c = 1 with c continuous is satisfied by y = 0, c = 1. Read as 2·y ≡ 1 it would
        // claim infeasibility.
        let mut lp = model(2, 0.0, 1.0, &[(&[(0, 2.0), (1, 1.0)], 1.0)]);
        lp.col_type[1] = VarType::Continuous;
        assert_eq!(check(&lp, 1e-6).outcome, ParityOutcome::NoRows);
    }

    #[test]
    fn a_fractional_coefficient_leaves_its_equation_out() {
        // 2·y + 0.5·z = 1 has y = 0, z = 2. With the 0.5 dropped as even it would read 0 ≡ 1.
        let lp = model(2, 0.0, 4.0, &[(&[(0, 2.0), (1, 0.5)], 1.0)]);
        assert_eq!(check(&lp, 1e-6).outcome, ParityOutcome::NoRows);
    }

    #[test]
    fn a_fixed_column_moves_its_parity_to_the_side() {
        // x0 fixed at 1: x0 + x1 = 2 gives x1 ≡ 1, and x1 + 2·x2 = 0 gives x1 ≡ 0.
        let mut lp = model(
            3,
            -5.0,
            5.0,
            &[(&[(0, 1.0), (1, 1.0)], 2.0), (&[(1, 1.0), (2, 2.0)], 0.0)],
        );
        lp.col_lower[0] = 1.0;
        lp.col_upper[0] = 1.0;
        assert_eq!(check(&lp, 1e-6).outcome, ParityOutcome::Infeasible);
        // Fixed at 2 instead, x1 ≡ 0 twice: consistent.
        lp.col_lower[0] = 2.0;
        lp.col_upper[0] = 2.0;
        assert_eq!(check(&lp, 1e-6).outcome, ParityOutcome::Consistent);
    }

    #[test]
    fn a_side_whose_tolerance_band_reaches_the_next_integer_is_left_out() {
        // With feas_tol 1e-6 a side of 2e6 admits activities 2e6 ± 2, so parity is not exact.
        let big = 2_000_000.0;
        let lp = model(
            2,
            0.0,
            3e6,
            &[
                (&[(0, 1.0), (1, 1.0)], big + 1.0),
                (&[(0, 1.0), (1, 1.0)], big),
            ],
        );
        assert_eq!(check(&lp, 1e-6).outcome, ParityOutcome::NoRows);
        // The same system on small sides is a contradiction.
        let lp = model(
            2,
            0.0,
            9.0,
            &[(&[(0, 1.0), (1, 1.0)], 3.0), (&[(0, 1.0), (1, 1.0)], 2.0)],
        );
        assert_eq!(check(&lp, 1e-6).outcome, ParityOutcome::Infeasible);
    }

    #[test]
    fn an_even_equation_with_an_odd_side_is_infeasible_before_elimination() {
        // 2·x0 + 4·x1 = 3 has no integer solution.
        let lp = model(2, 0.0, 5.0, &[(&[(0, 2.0), (1, 4.0)], 3.0)]);
        assert_eq!(check(&lp, 1e-6).outcome, ParityOutcome::Infeasible);
    }

    /// Lights Out on a 1×2 board: pressing either cell toggles both lights, so each light's
    /// equation is `x0 + x1 − 2·y_i = target_i`. Lighting both is solvable (press one); lighting
    /// only the first is not, and that is a parity contradiction, not a bound one.
    #[test]
    fn lights_out_on_a_one_by_two_board() {
        // Presses x0, x1; slacks y0, y1 (even coefficient).
        let board = |t0: f64, t1: f64| {
            model(
                4,
                0.0,
                2.0,
                &[
                    (&[(0, 1.0), (1, 1.0), (2, -2.0)], t0),
                    (&[(0, 1.0), (1, 1.0), (3, -2.0)], t1),
                ],
            )
        };
        assert_eq!(
            check(&board(1.0, 1.0), 1e-6).outcome,
            ParityOutcome::Consistent
        );
        assert_eq!(
            check(&board(1.0, 0.0), 1e-6).outcome,
            ParityOutcome::Infeasible
        );
    }
}
