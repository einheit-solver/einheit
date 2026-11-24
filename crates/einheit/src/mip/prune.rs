//! The FP-safe **never-over-prune** rule — the one invariant of the search. Pruning is an
//! ordinary step between node solves, never a mid-solve interrupt.
//!
//! All comparisons live in **minimization key space** (see [`crate::mip::driver`]). With incumbent key
//! `z`, a node whose inherited bound is `≥ cutoff(z)` is pruned:
//!
//! * **Default (tolerance-optimal):** `cutoff = z − ε`, `ε = 1e-9·max(1, |z|)`. Ties and
//!   sub-epsilon "improvements" are pruned — an equal-objective subtree cannot *improve* the
//!   incumbent, and anything lost is ≤ ε, three orders inside the `1e-6` known-optimum oracle
//!   band. The ε also absorbs LP dual-bound rounding noise: a node is only
//!   cut when it is provably-within-ε hopeless.
//! * **Granularity-tightened:** when the objective takes values on a lattice of spacing `g > 0`
//!   (all-integer objective → `g` = gcd of the coefficients, through the objective's constant),
//!   any strictly better point lies on a lattice value below the incumbent, so the cutoff is the
//!   **largest lattice value strictly below the incumbent** plus ε: `z − g + ε` for an incumbent
//!   on the lattice. An incumbent need not be on it: a restarted search's model fixes columns
//!   into its constant, and its lattice, over the columns left, can be coarser than the one the
//!   incumbent was found on — the incumbent 71 on a restarted model whose points are
//!   `57 + 8k` leaves 73 better, which `z − g` would prune.
//!
//! * **Through implied integers** ([`PruneRule::with_implied_integers`]): a continuous column
//!   with a nonzero cost keeps the lattice when it is an implied integer
//!   ([`crate::mip::implied`]). Some optimal point then lies on the lattice, but an incumbent
//!   need not: a column marked by the dual argument is integral at an optimum, not at every
//!   feasible point. So the cutoff is the **largest lattice value strictly below the
//!   incumbent**, which is `z − g` for an incumbent on the lattice and nearer for one off it.
//!
//! Staleness of a cached incumbent only ever *weakens* pruning (a lower `z` arrives later), never
//! endangers it.

use crate::lp::{Model, Sense};
use crate::mip::implied::{self, ImpliedIntegers};

/// The prune cutoff policy for one solve: fixed granularity `g`, per-incumbent ε.
#[derive(Debug, Clone, Copy)]
pub struct PruneRule {
    /// Objective lattice spacing in key space; `0.0` = no granularity known.
    pub granularity: f64,
    /// One value of the lattice in key space: the objective's constant.
    pub origin: f64,
    /// Continuous columns with a nonzero cost that the lattice counts as integers
    /// ([`Self::with_implied_integers`]); `0` when the lattice is over declared integers alone.
    pub implied: usize,
}

/// Bound keys closer than this, relative to `max(1, |key|)`, are equal for the search: the ε of
/// the default cutoff, which absorbs the rounding noise in LP dual bounds.
pub(crate) const BOUND_EPS: f64 = 1e-9;

/// The least bound key below `key` that the search counts as better than `key`
/// ([`BOUND_EPS`]); `key` itself when it is infinite.
#[must_use]
pub(crate) fn better_than(key: f64) -> f64 {
    if key.is_finite() {
        key - BOUND_EPS * key.abs().max(1.0)
    } else {
        key
    }
}

/// How near a lattice value an incumbent's key counts as that value, relative to the key: the
/// tolerance a column's value is held to when it is accepted as integral.
const SNAP: f64 = 1e-6;

impl PruneRule {
    /// Derive the rule from the model: `g > 0` only when the objective provably lives on a
    /// lattice — every continuous column has an exactly-zero objective coefficient and every
    /// integer column's coefficient is integral (then `g` = gcd of their absolute values).
    /// The constant `obj_offset` shifts all values equally, so it never affects spacing.
    #[must_use]
    pub fn for_model(lp: &Model) -> Self {
        Self::over(lp, |_| false).unwrap_or(Self::NONE)
    }

    /// [`Self::for_model`], with a continuous column that is an implied integer
    /// ([`implied::detect`]) counted as an integer: the objective lives on a lattice when every
    /// column with a nonzero cost is integer or implied integer and every such cost is integral.
    ///
    /// The detection runs only where it can change the answer: on a model whose costs are all
    /// integral and that has a nonzero cost on a continuous column.
    #[must_use]
    pub fn with_implied_integers(lp: &Model) -> Self {
        if Self::reads_implied_integers(lp) {
            Self::with_implied(lp, &implied::detect(lp))
        } else {
            Self::for_model(lp)
        }
    }

    /// Whether the implied integers of `lp` can change its rule: no lattice over the declared
    /// integers, every cost integral, and a nonzero cost on a continuous column.
    #[must_use]
    pub fn reads_implied_integers(lp: &Model) -> bool {
        let costs_integral = lp.obj.iter().all(|&c| lattice_step(c).is_some());
        let continuous_cost = (0..lp.num_cols()).any(|j| lp.obj[j] != 0.0 && !lp.is_integer(j));
        costs_integral && continuous_cost && Self::for_model(lp).granularity == 0.0
    }

    /// [`Self::with_implied_integers`] over implied integers already found for `lp`.
    #[must_use]
    pub fn with_implied(lp: &Model, found: &ImpliedIntegers) -> Self {
        let declared = Self::for_model(lp);
        if declared.granularity > 0.0 || found.count() == 0 {
            return declared;
        }
        let Some(mut rule) = Self::over(lp, |j| found.is_implied(j)) else {
            return declared;
        };
        rule.implied = (0..lp.num_cols())
            .filter(|&j| lp.obj[j] != 0.0 && found.is_implied(j))
            .count();
        rule
    }

    /// No lattice: the tolerance cutoff.
    const NONE: PruneRule = PruneRule {
        granularity: 0.0,
        origin: 0.0,
        implied: 0,
    };

    /// The lattice over the columns with a nonzero cost, `None` when one of them is neither
    /// declared integer nor `counted`, or has a cost that is not integral.
    fn over(lp: &Model, counted: impl Fn(usize) -> bool) -> Option<Self> {
        let mut g: u64 = 0;
        for (j, &c) in lp.obj.iter().enumerate() {
            if !lp.is_integer(j) {
                if c != 0.0 && !counted(j) {
                    return None; // continuous term: no lattice
                }
                if c == 0.0 {
                    continue;
                }
            }
            g = gcd(g, lattice_step(c)?);
        }
        let dir = match lp.sense {
            Sense::Minimize => 1.0,
            Sense::Maximize => -1.0,
        };
        #[allow(clippy::cast_precision_loss)]
        Some(PruneRule {
            granularity: g as f64,
            origin: dir * lp.obj_offset,
            ..Self::NONE
        })
    }

    /// The prune threshold for incumbent key `z`: cut a node iff its bound key `≥` this.
    #[must_use]
    pub fn cutoff(&self, incumbent_key: f64) -> f64 {
        let eps = BOUND_EPS * incumbent_key.abs().max(1.0);
        if self.granularity > 0.0 {
            match self.below(incumbent_key) {
                Some(lattice) => lattice + eps,
                None => incumbent_key - eps,
            }
        } else {
            incumbent_key - eps
        }
    }

    /// The largest lattice value strictly below `key`, where a key within [`SNAP`] of a lattice
    /// value counts as that value. `None` for a key that is not finite or too many steps from
    /// the origin for `f64` to count them.
    fn below(&self, key: f64) -> Option<f64> {
        let steps = (key - self.origin) / self.granularity;
        if !steps.is_finite() || steps.abs() >= 2f64.powi(52) {
            return None;
        }
        let snap = SNAP * key.abs().max(1.0) / self.granularity;
        let at = (steps - snap).ceil() - 1.0;
        Some(self.origin + at * self.granularity)
    }
}

/// The cost `c` as a count of lattice steps: its magnitude when it is integral and small enough
/// for `f64` to hold exactly.
fn lattice_step(c: f64) -> Option<u64> {
    let r = c.round();
    if (c - r).abs() > 1e-9 || r.abs() >= 2f64.powi(52) {
        return None; // non-integral coefficient
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Some(r.abs() as u64)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Sense, VarType};
    use crate::model::ModelBuilder;

    fn lp_with(obj: &[f64], types: &[VarType]) -> Model {
        let mut b = ModelBuilder::new();
        for (j, &c) in obj.iter().enumerate() {
            b.add_var(format!("x{j}"), c, 0.0, 10.0);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = types.to_vec();
        lp
    }

    #[test]
    fn all_integer_objective_gets_gcd_granularity() {
        let lp = lp_with(
            &[6.0, -9.0, 0.0],
            &[VarType::Integer, VarType::Integer, VarType::Integer],
        );
        let rule = PruneRule::for_model(&lp);
        assert_eq!(rule.granularity, 3.0);
        // cutoff = z − g + ε for an incumbent on the lattice: a node at z−1 (worse than any
        // strictly better lattice point) prunes.
        let z = 39.0;
        assert!(z - 1.0 >= rule.cutoff(z));
        // ... but a node at z − g − 1 (could hold a strictly better point) survives.
        assert!(z - 4.0 < rule.cutoff(z));
    }

    /// A restarted search's model fixes columns into its constant: maximize `57 + 8a + 16b`
    /// over binaries holds the values 57, 65, 73 and 81, and the incumbent 71 the search before
    /// the restart found lies on none of them. The next value better than 71 is 73, so a node
    /// whose bound reaches 73 (key −73) survives; `z − g` would put the cutoff at −79 and prune
    /// it, losing the optimum.
    #[test]
    fn an_incumbent_off_a_restarted_models_lattice_keeps_the_next_value_below_it() {
        let mut lp = lp_with(&[8.0, 16.0], &[VarType::Binary, VarType::Binary]);
        lp.sense = Sense::Maximize;
        lp.obj_offset = 57.0;
        let rule = PruneRule::for_model(&lp);
        assert_eq!(rule.granularity, 8.0);
        let cutoff = rule.cutoff(-71.0);
        assert!(
            -73.0 < cutoff,
            "the node that holds 73 survives: cutoff {cutoff}"
        );
        assert!(
            -72.0 >= cutoff,
            "a node that holds nothing above 71 prunes: cutoff {cutoff}"
        );
        // An incumbent on the lattice keeps the cutoff one step below it.
        let on = rule.cutoff(-65.0);
        assert!(-73.0 < on && -72.0 >= on, "cutoff {on}");
    }

    #[test]
    fn continuous_objective_term_kills_granularity() {
        let lp = lp_with(&[6.0, 0.5], &[VarType::Integer, VarType::Continuous]);
        assert_eq!(PruneRule::for_model(&lp).granularity, 0.0);
    }

    #[test]
    fn zero_coeff_continuous_is_harmless() {
        let lp = lp_with(&[6.0, 0.0], &[VarType::Integer, VarType::Continuous]);
        assert_eq!(PruneRule::for_model(&lp).granularity, 6.0);
    }

    #[test]
    fn default_cutoff_prunes_ties_keeps_real_improvements() {
        let rule = PruneRule::NONE;
        let z = 100.0;
        assert!(z >= rule.cutoff(z), "a tie cannot improve the incumbent");
        assert!(z - 1e-3 < rule.cutoff(z), "a real improvement stays open");
    }

    /// min 3z + offset  s.t.  z ≥ x + y, z ≥ 2x − y (the dual argument), or with `equation`
    /// z = x + y (the primal one); x, y integer, z continuous and free.
    fn objective_on_a_continuous_column(sense: Sense, offset: f64, equation: bool) -> Model {
        let mut b = ModelBuilder::new();
        b.sense(sense);
        let x = b.add_var("x", 0.0, 0.0, 10.0);
        let y = b.add_var("y", 0.0, 0.0, 10.0);
        let z = b.add_var("z", 3.0, f64::NEG_INFINITY, f64::INFINITY);
        let upper = if equation { 0.0 } else { f64::INFINITY };
        b.add_constraint("a", &[(x, -1.0), (y, -1.0), (z, 1.0)], 0.0, upper);
        if !equation {
            b.add_constraint("b", &[(x, -2.0), (y, 1.0), (z, 1.0)], 0.0, f64::INFINITY);
        }
        let mut lp = b.build().unwrap();
        lp.obj_offset = offset;
        lp.col_type = vec![VarType::Integer, VarType::Integer, VarType::Continuous];
        lp
    }

    #[test]
    fn an_implied_integer_keeps_the_lattice_a_continuous_cost_would_end() {
        for equation in [false, true] {
            let lp = objective_on_a_continuous_column(Sense::Minimize, 0.0, equation);
            assert_eq!(PruneRule::for_model(&lp).granularity, 0.0);
            let rule = PruneRule::with_implied_integers(&lp);
            assert_eq!((rule.granularity, rule.implied), (3.0, 1), "{equation}");
        }
    }

    #[test]
    fn a_lattice_over_declared_integers_is_left_as_it_is() {
        let lp = lp_with(&[6.0, -9.0], &[VarType::Integer, VarType::Integer]);
        let rule = PruneRule::with_implied_integers(&lp);
        assert_eq!((rule.granularity, rule.implied), (3.0, 0));
        assert_eq!(rule.cutoff(40.0), PruneRule::for_model(&lp).cutoff(40.0));
    }

    #[test]
    fn a_fractional_cost_on_the_implied_column_gives_no_lattice() {
        let mut lp = objective_on_a_continuous_column(Sense::Minimize, 0.0, false);
        lp.obj[2] = 0.5;
        let rule = PruneRule::with_implied_integers(&lp);
        assert_eq!((rule.granularity, rule.implied), (0.0, 0));
    }

    #[test]
    fn a_continuous_cost_that_is_not_implied_gives_no_lattice() {
        // The second row's coefficient 1/2 ends the dual argument.
        let mut lp = objective_on_a_continuous_column(Sense::Minimize, 0.0, false);
        let at = lp.col_ptr[0] + 1;
        lp.val[at] = -0.5;
        let rule = PruneRule::with_implied_integers(&lp);
        assert_eq!((rule.granularity, rule.implied), (0.0, 0));
    }

    #[test]
    fn an_incumbent_on_the_lattice_cuts_one_step_below_it() {
        let lp = objective_on_a_continuous_column(Sense::Minimize, 0.0, false);
        let rule = PruneRule::with_implied_integers(&lp);
        let z = 138.0;
        assert!((rule.cutoff(z) - (z - 3.0)).abs() < 1e-6);
        assert!(
            z - 2.9 >= rule.cutoff(z),
            "no lattice value lies in (135, 138)"
        );
        assert!(z - 3.1 < rule.cutoff(z), "135 may hold a better point");
    }

    #[test]
    fn an_incumbent_off_the_lattice_keeps_the_lattice_value_below_it() {
        // An incumbent whose dual-implied column is fractional: 139.5 is no lattice value, and
        // 138 is strictly better. A node that may hold 138 must stay open.
        let lp = objective_on_a_continuous_column(Sense::Minimize, 0.0, false);
        let rule = PruneRule::with_implied_integers(&lp);
        let z = 139.5;
        assert!(138.0 < rule.cutoff(z), "the node holding 138 stays open");
        assert!(138.2 >= rule.cutoff(z), "nothing better lies above 138");
        // The declared-integer formula would have cut at z − g and lost it.
        assert!(138.0 >= z - 3.0 + 1e-9 * z);
    }

    #[test]
    fn an_incumbent_within_tolerance_of_a_lattice_value_counts_as_it() {
        let lp = objective_on_a_continuous_column(Sense::Minimize, 0.0, false);
        let rule = PruneRule::with_implied_integers(&lp);
        for z in [138.0 + 4e-7, 138.0 - 4e-7] {
            assert!(
                (rule.cutoff(z) - 135.0).abs() < 1e-5,
                "{z}: {}",
                rule.cutoff(z)
            );
        }
    }

    #[test]
    fn the_lattice_starts_at_the_objective_offset_in_key_space() {
        // Values are 3k + 0.25. Minimize: keys are the values.
        let lp = objective_on_a_continuous_column(Sense::Minimize, 0.25, false);
        let rule = PruneRule::with_implied_integers(&lp);
        assert!((rule.cutoff(9.25) - 6.25).abs() < 1e-6);
        assert!(
            (rule.cutoff(8.0) - 6.25).abs() < 1e-6,
            "8 is off the lattice; 6.25 is below"
        );
        // Maximize: keys are the negated values, −(3k + 0.25).
        let lp = objective_on_a_continuous_column(Sense::Maximize, 0.25, false);
        let rule = PruneRule::with_implied_integers(&lp);
        assert!((rule.cutoff(-9.25) - (-12.25)).abs() < 1e-6);
    }

    #[test]
    fn a_key_that_is_not_finite_falls_back_to_the_tolerance_cutoff() {
        let lp = objective_on_a_continuous_column(Sense::Minimize, 0.0, false);
        let rule = PruneRule::with_implied_integers(&lp);
        // Not a finite threshold: no bound compares as at or above it.
        assert!(
            !rule.cutoff(f64::INFINITY).is_finite(),
            "no incumbent prunes nothing"
        );
    }
}
