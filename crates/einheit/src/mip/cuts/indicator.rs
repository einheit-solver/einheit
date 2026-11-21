//! **Hull cuts for indicator sides.** An indicator side `z = v ⇒ w·x ≤ β` over a box `L ≤ x ≤ U`
//! is the union of two polytopes: the box where the side is off, and the box cut by the row where
//! it is on. The convex hull of that union has an explicit description in `(x, z)`: with `ζ` the
//! side's switch (`z` when active at 1, `1 − z` when active at 0), `Ū_j` the bound of `x_j` that
//! maximizes `w_j x_j` and `L̄_j` the one that minimizes it, every subset `J` of the row's support
//! gives
//!
//! `Σ_{j∈J} w_j x_j ≤ (1 − ζ)·Σ_{j∈J} w_j Ū_j + ζ·(β − Σ_{j∉J} w_j L̄_j)`,
//!
//! and these with the box are the hull (Hijazi, Bonami & Ouorou 2014, *A note on linear on/off
//! constraints*, Corollary 1; it is the projection of the extended formulation of a union of
//! polyhedra in Balas 1998, *Disjunctive programming: properties of the convex hull of feasible
//! points*).
//! `J` = the whole support is the tightest big-M row. At a point `(x*, ζ*)` the violation of
//! member `J` is `Σ_{j∈J} δ_j + ζ*·(Σ_j w_j L̄_j − β)` with
//! `δ_j = w_j x*_j − (1 − ζ*)·w_j Ū_j − ζ*·w_j L̄_j`, so the most violated member is
//! `J* = {j : δ_j > 0}`, found in one pass over the support.
//!
//! The bounds are the root model's, so every cut is globally valid. A side with an unbounded
//! `Ū_j` has no polyhedral hull and is skipped; an unbounded `L̄_j` makes `δ_j` infinite, which
//! puts `j` in `J`. A side whose row contains its own switch column is skipped, since the
//! description treats `z` apart from `x`.

use crate::lp::compensated::Compensated;

use super::Cut;
use crate::mip::indicator::Sides;
use crate::mip::propagate::{BIG, ROUNDING_REL};

/// The most violated hull member of every side in `sides` at `x`, over the bounds `lower`,
/// `upper`, kept when its efficacy is at least `min_efficacy`. One cut per side at most.
#[must_use]
pub fn separate_indicator(
    sides: &Sides,
    lower: &[f64],
    upper: &[f64],
    x: &[f64],
    min_efficacy: f64,
) -> Vec<Cut> {
    let mut out = Vec::new();
    for k in 0..sides.len() {
        if let Some(cut) = side_cut(sides, k, lower, upper, x)
            && cut.efficacy(x) >= min_efficacy
        {
            out.push(cut);
        }
    }
    out
}

/// The most violated hull member of side `k` at `x`, or `None` when no member is violated or
/// the side has no polyhedral hull.
fn side_cut(sides: &Sides, k: usize, lower: &[f64], upper: &[f64], x: &[f64]) -> Option<Cut> {
    let side = sides.as_upper(k);
    let on = x[side.z].clamp(0.0, 1.0);
    let zeta = if side.active { on } else { 1.0 - on };
    if zeta <= 0.0 || side.cols.iter().any(|&j| j as usize == side.z) {
        return None;
    }
    // A = Σ_J w_j Ū_j, B = β − Σ_{j∉J} w_j L̄_j, with their summed magnitudes for the rounding
    // allowance.
    let mut a = Compensated::default();
    let mut b = Compensated::default();
    b.add(side.beta);
    let mut mag = side.beta.abs();
    let mut cols = Vec::with_capacity(side.cols.len() + 1);
    let mut coefs = Vec::with_capacity(side.cols.len() + 1);
    for (i, &j) in side.cols.iter().enumerate() {
        let j = j as usize;
        let w = side.w(i);
        let (hi_x, lo_x) = if w > 0.0 {
            (upper[j], lower[j])
        } else {
            (lower[j], upper[j])
        };
        if !hi_x.is_finite() {
            return None;
        }
        let hi = w * hi_x;
        let lo = w * lo_x;
        // An unbounded `L̄_j` makes `δ_j = +∞` (ζ > 0 here), so `j` joins `J`.
        let in_j = w * x[j] - (1.0 - zeta) * hi - zeta * lo > 0.0;
        if in_j {
            a.add(hi);
            mag += hi.abs();
            cols.push(j);
            coefs.push(w);
        } else {
            b.add(-lo);
            mag += lo.abs();
        }
    }
    if cols.is_empty() {
        return None;
    }
    let (a, b) = (a.value(), b.value());
    if b >= a {
        // Both ends are implied by the bounds: the member cannot cut.
        return None;
    }
    let slack = ROUNDING_REL * mag;
    let (a, b) = (a + slack, b + slack);
    if !(a.is_finite() && b.is_finite()) || a.abs() > BIG || b.abs() > BIG {
        return None;
    }
    // ζ = z: Σ_J w x + (A − B)·z ≤ A. ζ = 1 − z: Σ_J w x − (A − B)·z ≤ B.
    let (zc, rhs) = if side.active { (a - b, a) } else { (b - a, b) };
    cols.push(side.z);
    coefs.push(zc);
    let mut order: Vec<usize> = (0..cols.len()).collect();
    order.sort_unstable_by_key(|&i| cols[i]);
    let cut = Cut {
        cols: order.iter().map(|&i| cols[i]).collect(),
        coefs: order.iter().map(|&i| coefs[i]).collect(),
        rhs,
    };
    (cut.violation(x) > 0.0).then_some(cut)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Sense, VarType};
    use crate::mip::indicator::{Indicator, IndicatorModel, lower as lower_model};
    use crate::model::ModelBuilder;

    /// `x ∈ box`, binary `z` (column `n`), and `z = active ⇒ lo ≤ w·x ≤ hi`.
    fn model(
        boxes: &[(f64, f64)],
        w: &[f64],
        active: bool,
        lo: f64,
        hi: f64,
    ) -> (IndicatorModel, Vec<f64>, Vec<f64>) {
        let mut builder = ModelBuilder::new();
        builder.sense(Sense::Minimize);
        for (j, &(l, u)) in boxes.iter().enumerate() {
            builder.add_var(format!("x{j}"), 0.0, l, u);
        }
        builder.add_var("z", 0.0, 0.0, 1.0);
        let mut lp = builder.build().unwrap();
        lp.col_type = [
            vec![VarType::Continuous; boxes.len()],
            vec![VarType::Binary],
        ]
        .concat();
        let (lower, upper) = (lp.col_lower.clone(), lp.col_upper.clone());
        let m = IndicatorModel {
            lp,
            indicators: vec![Indicator {
                z: boxes.len(),
                active,
                cols: (0..w.len()).collect(),
                vals: w.to_vec(),
                lo,
                hi,
            }],
        };
        (m, lower, upper)
    }

    fn cuts_at(m: &IndicatorModel, lower: &[f64], upper: &[f64], point: &[f64]) -> Vec<Cut> {
        let (_, sides) = lower_model(m, None);
        let mut x = point.to_vec();
        x.resize(m.lp.num_cols() + sides.len(), 0.0);
        separate_indicator(&sides, lower, upper, &x, 0.0)
    }

    #[test]
    fn the_published_example_gets_its_pair_inequality() {
        // x ∈ [0,1]³, z = 1 ⇒ x₁ + x₂ + x₃ ≤ 1. The point x = (1, 1, 0), z = 0.5 satisfies the
        // big-M row x₁ + x₂ + x₃ ≤ 3 − 2z and violates x₁ + x₂ ≤ 2 − z.
        let (m, lo, up) = model(&[(0.0, 1.0); 3], &[1.0; 3], true, f64::NEG_INFINITY, 1.0);
        let cuts = cuts_at(&m, &lo, &up, &[1.0, 1.0, 0.0, 0.5]);
        assert_eq!(cuts.len(), 1);
        let c = &cuts[0];
        assert_eq!(c.cols, vec![0, 1, 3]);
        for (got, want) in c.coefs.iter().zip([1.0, 1.0, 1.0]) {
            assert!((got - want).abs() < 1e-9, "{c:?}");
        }
        assert!((c.rhs - 2.0).abs() < 1e-9, "{c:?}");
        assert!((c.violation(&[1.0, 1.0, 0.0, 0.5]) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn a_point_in_the_hull_gets_no_cut() {
        let (m, lo, up) = model(&[(0.0, 1.0); 3], &[1.0; 3], true, f64::NEG_INFINITY, 1.0);
        assert!(cuts_at(&m, &lo, &up, &[0.5, 0.25, 0.0, 0.5]).is_empty());
        // Off (z = 0), the box is the whole set.
        assert!(cuts_at(&m, &lo, &up, &[1.0, 1.0, 1.0, 0.0]).is_empty());
    }

    #[test]
    fn a_side_active_at_zero_cuts_with_z_complemented() {
        // z = 0 ⇒ x₁ + x₂ ≤ 0 over x ∈ [0, 2]²: the hull is x_j ≤ 2z. At x = (1, 0), z = 0.25
        // the most violated member is x₁ − 2z ≤ 0.
        let (m, lo, up) = model(&[(0.0, 2.0); 2], &[1.0; 2], false, f64::NEG_INFINITY, 0.0);
        let point = [1.0, 0.0, 0.25];
        let cuts = cuts_at(&m, &lo, &up, &point);
        assert_eq!(cuts.len(), 1);
        let c = &cuts[0];
        assert_eq!(c.cols, vec![0, 2]);
        assert!(
            (c.coefs[0] - 1.0).abs() < 1e-9 && (c.coefs[1] + 2.0).abs() < 1e-9,
            "{c:?}"
        );
        assert!(c.rhs.abs() < 1e-9, "{c:?}");
        assert!(c.violation(&point) > 0.49);
    }

    #[test]
    fn a_lower_side_is_separated_on_its_negated_row() {
        // z = 1 ⇒ x₁ + x₂ ≥ 3 over x ∈ [0, 2]², i.e. −x₁ − x₂ ≤ −3. At x = (0, 0), z = 1 the row
        // is violated by 3; the cut must cut the point off.
        let (m, lo, up) = model(&[(0.0, 2.0); 2], &[1.0; 2], true, 3.0, f64::INFINITY);
        let point = [0.0, 0.0, 1.0];
        let cuts = cuts_at(&m, &lo, &up, &point);
        assert_eq!(cuts.len(), 1);
        assert!(cuts[0].violation(&point) > 0.0, "{:?}", cuts[0]);
    }

    #[test]
    fn an_unbounded_side_has_no_hull_and_gets_no_cut() {
        let (m, lo, up) = model(
            &[(0.0, f64::INFINITY), (0.0, 1.0)],
            &[1.0, 1.0],
            true,
            f64::NEG_INFINITY,
            1.0,
        );
        assert!(cuts_at(&m, &lo, &up, &[5.0, 1.0, 0.5]).is_empty());
    }

    #[test]
    fn a_term_unbounded_below_joins_the_cut() {
        // z = 1 ⇒ x₁ + x₂ ≤ 1 with x₁ ≤ 1 unbounded below and x₂ ∈ [0, 1]. Every member without x₁
        // is vacuous; at x = (1, 1), z = 0.5 the cut is x₁ + x₂ + z ≤ 2.
        let (m, lo, up) = model(
            &[(f64::NEG_INFINITY, 1.0), (0.0, 1.0)],
            &[1.0, 1.0],
            true,
            f64::NEG_INFINITY,
            1.0,
        );
        let cuts = cuts_at(&m, &lo, &up, &[1.0, 1.0, 0.5]);
        assert_eq!(cuts.len(), 1);
        let c = &cuts[0];
        assert_eq!(c.cols, vec![0, 1, 2]);
        assert!(
            (c.coefs[2] - 1.0).abs() < 1e-9 && (c.rhs - 2.0).abs() < 1e-9,
            "{c:?}"
        );
    }

    #[test]
    fn a_side_over_its_own_switch_is_not_separated() {
        // z = 1 ⇒ x + z ≤ 1: the description treats z apart from x, so no cut is derived. At
        // (1, 0.9) both terms have δ > 0, and taking z as a term would give x + z + z ≤ 2.
        let (mut m, lo, up) = model(&[(0.0, 1.0)], &[1.0], true, f64::NEG_INFINITY, 1.0);
        m.indicators[0].cols = vec![0, 1];
        m.indicators[0].vals = vec![1.0, 1.0];
        assert!(cuts_at(&m, &lo, &up, &[1.0, 0.9]).is_empty());
    }

    /// A small deterministic generator.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]
    fn the_separated_cut_is_the_most_violated_member_and_holds_on_the_set() {
        // 300 random sides of 1–5 terms over random finite boxes, β strictly inside the row's
        // range; 40 random points each. The separated cut's violation equals the largest over all
        // 2^n members, and the cut holds at random points of both halves of the set.
        let mut rng = Lcg(7);
        for case in 0..300 {
            let n = 1 + (case % 5);
            let boxes: Vec<(f64, f64)> = (0..n)
                .map(|_| {
                    let l = (rng.next() * 6.0 - 3.0).round();
                    (l, l + 1.0 + (rng.next() * 4.0).round())
                })
                .collect();
            let w: Vec<f64> = (0..n)
                .map(|_| {
                    let v = (rng.next() * 8.0 - 4.0).round();
                    if v == 0.0 { 1.0 } else { v }
                })
                .collect();
            let (min, max): (f64, f64) = boxes
                .iter()
                .zip(&w)
                .fold((0.0, 0.0), |(a, b), (&(l, u), &c)| {
                    (a + (c * l).min(c * u), b + (c * l).max(c * u))
                });
            let beta = min + (max - min) * (0.2 + 0.6 * rng.next());
            let active = case % 2 == 0;
            let (m, lo, up) = model(&boxes, &w, active, f64::NEG_INFINITY, beta);
            for _ in 0..40 {
                let mut point: Vec<f64> = boxes
                    .iter()
                    .map(|&(l, u)| l + (u - l) * rng.next())
                    .collect();
                point.push(rng.next());
                let zeta = if active { point[n] } else { 1.0 - point[n] };
                let best = (0..1u32 << n)
                    .map(|mask| {
                        let (mut lhs, mut a, mut b) = (0.0, 0.0, beta);
                        for j in 0..n {
                            let (hi, lo) = if w[j] > 0.0 {
                                (w[j] * boxes[j].1, w[j] * boxes[j].0)
                            } else {
                                (w[j] * boxes[j].0, w[j] * boxes[j].1)
                            };
                            if mask & (1 << j) != 0 {
                                lhs += w[j] * point[j];
                                a += hi;
                            } else {
                                b -= lo;
                            }
                        }
                        lhs - ((1.0 - zeta) * a + zeta * b)
                    })
                    .fold(f64::NEG_INFINITY, f64::max);
                let cuts = cuts_at(&m, &lo, &up, &point);
                let got = cuts.first().map_or(0.0, |c| c.violation(&point));
                if best > 1e-9 {
                    assert!(
                        (got - best).abs() < 1e-7,
                        "case {case}: got {got}, best {best}"
                    );
                } else {
                    assert!(
                        cuts.is_empty() || got <= 1e-9,
                        "case {case}: a cut at a hull point"
                    );
                }
                for c in &cuts {
                    for _ in 0..20 {
                        // A point of the set: off with x anywhere in the box, or on with the
                        // row met (x pulled toward the row's minimizing corner until it holds).
                        let mut y: Vec<f64> = boxes
                            .iter()
                            .map(|&(l, u)| l + (u - l) * rng.next())
                            .collect();
                        let on = rng.next() < 0.5;
                        if on {
                            let corner: Vec<f64> = boxes
                                .iter()
                                .zip(&w)
                                .map(|(&(l, u), &c)| if c > 0.0 { l } else { u })
                                .collect();
                            let row = |y: &[f64]| y.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>();
                            let (r0, r1) = (row(&y), row(&corner));
                            if r0 > beta {
                                let t = (r0 - beta) / (r0 - r1);
                                for j in 0..n {
                                    y[j] += t * (corner[j] - y[j]);
                                }
                            }
                        }
                        let z = if on == active { 1.0 } else { 0.0 };
                        y.push(z);
                        assert!(
                            c.violation(&y) <= 1e-9,
                            "case {case}: the cut {c:?} cuts {y:?}"
                        );
                    }
                }
            }
        }
    }
}
