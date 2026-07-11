//! Branching-variable selection — a pluggable seam (ADR [[0002-pluggable-strategies]], static
//! dispatch on the node hot path).
//!
//! v1 carries **most-fractional** only ([[branching-rules]]): the weakest field-proven rule, but
//! the correct baseline to measure the climb from — pseudocost → reliability → strong/hybrid land
//! as the benchmark pulls them in ([[2026-07-10-einheit-mip-build-plan]]).

use einheit_lp::Lp;

/// Picks the variable a fractional node branches on.
pub trait Brancher {
    /// Choose among the integer columns of `lp` whose value in `x` is fractional beyond
    /// `int_tol`. Returns `(col, x[col])`, or `None` when every integer column is integral —
    /// i.e. the node's LP point is a candidate incumbent.
    fn select(&mut self, lp: &Lp, x: &[f64], int_tol: f64) -> Option<(usize, f64)>;
}

/// Most-fractional (a.k.a. most-infeasible) branching: the column whose fractional part is
/// closest to ½. Deterministic tie-break: lowest column index.
#[derive(Debug, Default, Clone, Copy)]
pub struct MostFractional;

impl Brancher for MostFractional {
    fn select(&mut self, lp: &Lp, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        let mut best_score = int_tol; // must beat the tolerance to count as fractional at all
        for (j, &v) in x.iter().enumerate() {
            if !lp.is_integer(j) {
                continue;
            }
            let frac = v - v.floor();
            let score = frac.min(1.0 - frac); // distance to the nearest integer, in [0, 0.5]
            if score > best_score {
                best_score = score;
                best = Some((j, v));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{LpBuilder, VarType};

    fn three_int_lp() -> Lp {
        let mut b = LpBuilder::new();
        for name in ["a", "b", "c"] {
            b.add_var(name, 1.0, 0.0, 10.0);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 3];
        lp
    }

    #[test]
    fn picks_closest_to_half() {
        let lp = three_int_lp();
        let got = MostFractional.select(&lp, &[1.1, 2.5, 3.9], 1e-6);
        assert_eq!(got, Some((1, 2.5)));
    }

    #[test]
    fn integral_point_selects_nothing() {
        let lp = three_int_lp();
        assert_eq!(
            MostFractional.select(&lp, &[1.0, 2.0 + 1e-9, 3.0 - 1e-9], 1e-6),
            None
        );
    }

    #[test]
    fn skips_continuous_columns() {
        let mut lp = three_int_lp();
        lp.col_type[1] = VarType::Continuous; // the most fractional value no longer counts
        let got = MostFractional.select(&lp, &[1.1, 2.5, 3.9], 1e-6);
        assert_eq!(
            got,
            Some((0, 1.1)),
            "ties beyond b: a (0.1) beats c (0.1) by index"
        );
    }
}
