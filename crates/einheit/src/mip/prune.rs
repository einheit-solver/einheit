//! The FP-safe **never-over-prune** rule — the one invariant of the search
//! (Branch-and-bound search — how Einheit walks the branch-and-bound tree on the racing fabric. "Pruning is ordinary, not mid-solve"; The racing fabric — the heart of Einheit and the realization of the soul's "race, don't wait": the concurrency substrate every level of the solver runs on.).
//!
//! All comparisons live in **minimization key space** (see [`crate::mip::driver`]). With incumbent key
//! `z`, a node whose inherited bound is `≥ cutoff(z)` is pruned:
//!
//! * **Default (tolerance-optimal):** `cutoff = z − ε`, `ε = 1e-9·max(1, |z|)`. Ties and
//!   sub-epsilon "improvements" are pruned — an equal-objective subtree cannot *improve* the
//!   incumbent, and anything lost is ≤ ε, three orders inside the `1e-6` known-optimum oracle
//!   band (The MILP benchmarking methodology (the MILP counterpart of the LP benchmarking-methodology page; this specific page was never written) — covers never-over-prune correctness and racing to a proven optimum as the verdict.). The ε also absorbs LP dual-bound rounding noise: a node is only
//!   cut when it is provably-within-ε hopeless.
//! * **Granularity-tightened:** when the objective takes values on a lattice of spacing `g > 0`
//!   (all-integer objective → `g` = gcd of the coefficients), any strictly better point is at
//!   least `g` better, so `cutoff = z − g + ε` prunes far harder and *provably* safely — the
//!   rounding half of never-over-prune.
//!
//! Staleness of a cached incumbent only ever *weakens* pruning (a lower `z` arrives later), never
//! endangers it.

use crate::lp::Lp;

/// The prune cutoff policy for one solve: fixed granularity `g`, per-incumbent ε.
#[derive(Debug, Clone, Copy)]
pub struct PruneRule {
    /// Objective lattice spacing in key space; `0.0` = no granularity known.
    pub granularity: f64,
}

impl PruneRule {
    /// Derive the rule from the model: `g > 0` only when the objective provably lives on a
    /// lattice — every continuous column has an exactly-zero objective coefficient and every
    /// integer column's coefficient is integral (then `g` = gcd of their absolute values).
    /// The constant `obj_offset` shifts all values equally, so it never affects spacing.
    #[must_use]
    pub fn for_model(lp: &Lp) -> Self {
        let mut g: u64 = 0;
        for (j, &c) in lp.obj.iter().enumerate() {
            if !lp.is_integer(j) {
                if c != 0.0 {
                    return PruneRule { granularity: 0.0 }; // continuous term: no lattice
                }
                continue;
            }
            let r = c.round();
            if (c - r).abs() > 1e-9 || r.abs() >= 2f64.powi(52) {
                return PruneRule { granularity: 0.0 }; // non-integral coefficient
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let a = r.abs() as u64;
            g = gcd(g, a);
        }
        #[allow(clippy::cast_precision_loss)]
        PruneRule {
            granularity: g as f64,
        }
    }

    /// The prune threshold for incumbent key `z`: cut a node iff its bound key `≥` this.
    #[must_use]
    pub fn cutoff(&self, incumbent_key: f64) -> f64 {
        let eps = 1e-9 * incumbent_key.abs().max(1.0);
        if self.granularity > 0.0 {
            incumbent_key - self.granularity + eps
        } else {
            incumbent_key - eps
        }
    }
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
    use crate::lp::VarType;
    use crate::model::LpBuilder;

    fn lp_with(obj: &[f64], types: &[VarType]) -> Lp {
        let mut b = LpBuilder::new();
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
        // cutoff = z − g + ε: a node at z−1 (worse than any strictly better lattice point) prunes.
        let z = 40.0;
        assert!(z - 1.0 >= rule.cutoff(z));
        // ... but a node at z − g − 1 (could hold a strictly better point) survives.
        assert!(z - 4.0 < rule.cutoff(z));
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
        let rule = PruneRule { granularity: 0.0 };
        let z = 100.0;
        assert!(z >= rule.cutoff(z), "a tie cannot improve the incumbent");
        assert!(z - 1e-3 < rule.cutoff(z), "a real improvement stays open");
    }
}
