//! The coefficient magnitude a model may carry into a solve.
//!
//! A constraint matrix entry above [`LARGE_MATRIX_VALUE`] in absolute value is refused before any
//! solve begins, as HiGHS refuses one. In double precision an entry of `1e16` holds no digit below
//! its units, so a row that mixes it with entries near one cannot be solved to the tolerances the
//! solver reports against: einheit returned `Unbounded` on such a model with presolve on and
//! `Infeasible` with it off, and neither answer could be backed. Refusing the model says plainly
//! that it cannot be solved as given; the caller can rescale it.

use super::Model;

/// The largest absolute value a constraint matrix entry may have, `1e15`.
pub const LARGE_MATRIX_VALUE: f64 = 1e15;

/// A model whose constraint matrix holds entries above [`LARGE_MATRIX_VALUE`].
#[derive(Debug, Clone, PartialEq)]
pub struct LargeMatrixValues {
    /// How many entries exceed the limit.
    pub count: usize,
    /// The smallest absolute value among them.
    pub min: f64,
    /// The largest absolute value among them.
    pub max: f64,
}

impl std::fmt::Display for LargeMatrixValues {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the constraint matrix has {} entr{} with |value| in [{:e}, {:e}], above the limit {:e}; \
             a model with such coefficients cannot be solved reliably, so rescale it",
            self.count,
            if self.count == 1 { "y" } else { "ies" },
            self.min,
            self.max,
            LARGE_MATRIX_VALUE
        )
    }
}

impl std::error::Error for LargeMatrixValues {}

/// Checks that no constraint matrix entry of `lp` exceeds [`LARGE_MATRIX_VALUE`] in absolute
/// value. The `einheit` command and the Python `solve` refuse a model that fails it; a library
/// caller of `einheit::lp::solve` or `einheit::mip::solve` calls it first to refuse the same way.
///
/// # Errors
///
/// [`LargeMatrixValues`] naming how many entries exceed the limit and their range. An infinite or
/// NaN entry counts as exceeding it.
pub fn check_matrix_values(lp: &Model) -> Result<(), LargeMatrixValues> {
    let mut count = 0usize;
    let mut min = f64::INFINITY;
    let mut max = 0.0f64;
    for &v in &lp.val {
        let a = v.abs();
        // A NaN entry is refused with the large ones.
        if a > LARGE_MATRIX_VALUE || a.is_nan() {
            count += 1;
            min = min.min(a);
            max = if a.is_nan() { a } else { max.max(a) };
        }
    }
    if count == 0 {
        Ok(())
    } else {
        Err(LargeMatrixValues { count, min, max })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelBuilder;

    fn one_row(coefs: &[f64]) -> Model {
        let mut b = ModelBuilder::new();
        let vars: Vec<_> = (0..coefs.len())
            .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
            .collect();
        let terms: Vec<_> = vars.iter().copied().zip(coefs.iter().copied()).collect();
        b.add_constraint("r", &terms, f64::NEG_INFINITY, 1.0);
        b.build().unwrap()
    }

    #[test]
    fn an_entry_at_the_limit_passes_and_one_above_it_is_refused() {
        assert_eq!(check_matrix_values(&one_row(&[1.0, -1e15])), Ok(()));
        let e = check_matrix_values(&one_row(&[1.0, 2e16, -3e18])).unwrap_err();
        assert_eq!(
            e,
            LargeMatrixValues {
                count: 2,
                min: 2e16,
                max: 3e18
            }
        );
        assert!(e.to_string().contains("2 entries"), "{e}");
    }

    #[test]
    fn a_nan_entry_is_refused() {
        let e = check_matrix_values(&one_row(&[1.0, f64::NAN])).unwrap_err();
        assert_eq!(e.count, 1);
    }
}
