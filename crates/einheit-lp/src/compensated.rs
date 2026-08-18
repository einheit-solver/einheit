//! **Neumaier-compensated accumulation** — the one summation primitive shared by every place
//! that adds numbers of wildly different magnitude and then reads a *small* result off the sum:
//! the Farkas certificate's projected coefficients and box intervals, and presolve's row
//! activities.
//!
//! The failure it exists for is not "many ulps of drift" but **catastrophic cancellation**: a
//! sum holding one term of `1e18` and three of `−16` stores `−1e18` exactly and loses the
//! `−48`; subtracting the huge term back out then reads `0` where the truth is `−48`. On
//! pilot87 that residual was a bound: presolve fixed a variable at `0` whose optimum is `13.4`
//! and turned a feasible model infeasible (#1690). Neumaier's running compensation `c` keeps
//! the low-order parts the naive sum drops, so `(sum − huge) + c` recovers `−48` to full
//! precision (`sum − huge` is exact by Sterbenz once `huge` is the dominant term).

/// A running sum `sum` and its accumulated rounding error `c`; the value is `sum + c`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Compensated {
    sum: f64,
    c: f64,
}

impl Compensated {
    /// Add one term (Neumaier's variant: the compensation branch picks the larger operand, so
    /// terms larger than the running sum are compensated too — Kahan's is not).
    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.c += (self.sum - t) + x;
        } else {
            self.c += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// The compensated value `sum + c`.
    #[inline]
    pub fn value(self) -> f64 {
        self.sum + self.c
    }

    /// The value **with one previously added term removed** — `(sum − x) + c`. When `x` was the
    /// dominant term, `sum − x` is exact (Sterbenz) and `c` carries the small remainder that
    /// the naive sum had already rounded away; this is the read that must not cancel.
    #[inline]
    pub fn value_without(self, x: f64) -> f64 {
        (self.sum - x) + self.c
    }
}

#[cfg(test)]
mod tests {
    use super::Compensated;

    #[test]
    fn residual_survives_a_dominant_term() {
        // The pilot87 shape: one 1e18 term, three -16s. The naive sum reads 0 without the
        // dominant term; the compensated read recovers -48 exactly.
        let mut s = Compensated::default();
        s.add(-1.148_880_016_076_900_9e18);
        s.add(-16.0);
        s.add(-16.0);
        s.add(-16.0);
        assert_eq!(s.value_without(-1.148_880_016_076_900_9e18), -48.0);
        let naive = -1.148_880_016_076_900_9e18 - 16.0 - 16.0 - 16.0;
        assert_eq!(
            naive - -1.148_880_016_076_900_9e18,
            0.0,
            "the naive read is the bug"
        );
    }

    #[test]
    fn plain_sums_are_unchanged() {
        let mut s = Compensated::default();
        for x in [1.0, 2.5, -0.75] {
            s.add(x);
        }
        assert_eq!(s.value(), 2.75);
        assert_eq!(s.value_without(2.5), 0.25);
    }
}
