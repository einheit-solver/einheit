//! Lifted cover cuts on a complemented base row: the knapsack cover with sequence-independent
//! lifting for a row of binaries, and the lifted flow cover for a row with a continuous part.
//!
//! The base row is the one c-MIR reads ([`BaseRow`]): `Σ a_j·y_j ≤ b` with every variable
//! nonnegative. Its binaries (an integral term whose box has width one) are the knapsack's
//! items; a binary with a negative coefficient is taken at its other bound, `y' = 1 − y`, which
//! moves `|a_j|` to the right-hand side. A non-binary term with a positive coefficient is relaxed
//! away (dropping a nonnegative term from the left of a `≤` row only weakens it), and the
//! non-binary terms with a negative coefficient form the continuous part `s = Σ |a_j|·y_j ≥ 0`.
//! The row then reads `Σ_N a_j·y_j ≤ b + s` with every `a_j > 0`.
//!
//! **The cover.** Items with a positive value at the separation point are taken, those at their
//! upper bound first and then by their contribution `v_j·a_j` to the row's activity, until their
//! weight exceeds `b`; `λ` is the excess.
//!
//! **Without a continuous part** the cover is made minimal (items of least value leave while the
//! rest still exceeds `b`) and the cover inequality `Σ_C y_j ≤ |C| − 1` is lifted on every other
//! item by the superadditive lifting function of Gu, Nemhauser and Savelsbergh (2000, *Sequence
//! independent lifting in mixed integer programming*), as Prasad, Vitercik, Balcan and Sandholm
//! (2024, arXiv 2401.13773, §1) state it. With the cover sorted `a_1 ≥ … ≥ a_t`, `μ_h` its prefix
//! sums and `ρ_h = max(0, a_{h+1} − (a_1 − λ))`: `g(z) = h` on `(μ_h − λ + ρ_h, μ_{h+1} − λ]`
//! and `g(z) = h − (μ_h − λ + ρ_h − z)/ρ_1` on `(μ_h − λ, μ_h − λ + ρ_h]`. The cut is carried
//! multiplied by `ρ_1` (or 1 when it is zero), so every coefficient stays dyadic. A weight that
//! exceeds a step `μ_{h+1} − λ` by no more than the feasibility tolerance takes the value below
//! the step (`lift`): `g` is nondecreasing, so the smaller coefficient is valid, and the margin
//! is then the rounding of the row's data, which a point the search accepts does not respect.
//!
//! **With a continuous part** the row is a 0-1 knapsack set with a single continuous variable
//! (Marchand and Wolsey 1999), and the cut is the lifted flow cover of Louveaux and Wolsey (2003,
//! *Lifting, superadditivity, mixed integer rounding and single node flow sets revisited*,
//! Proposition 10, with the flows `x_j = a_j·y_j`):
//! `Σ_C min(a_j, λ)·y_j + Σ_{N∖C} G(a_j)·y_j ≤ b − Σ_C (a_j − λ)⁺ + s`, where `G` is their
//! superadditive function `G_{a,λ}` (Definition 4) over the cover's items heavier than `λ`.
//!
//! Every coefficient is exact, and the cut leaves through the same tail as c-MIR's
//! ([`finish_cut`]): un-complemented, logicals substituted through their rows, rounded outward.

use super::RowView;
use super::dyadic::Dyadic;
use super::mir::{BaseRow, Complement, CoverChoice, Cut, MirParams, ScreenTerm, finish_cut};
use crate::lp::Model;
use std::cmp::Ordering;

/// A separation-point value within this of a bound counts as at the bound.
const AT_BOUND: f64 = 1e-9;

/// One knapsack item: the base row's term `term`, taken at its other bound when `flipped`.
#[derive(Debug, Clone)]
struct Item {
    term: usize,
    /// The positive weight.
    a: Dyadic,
    /// The item's value at the separation point, in `[0, 1]` up to the point's tolerance.
    v: f64,
    flipped: bool,
}

/// The lifted cover cut of `base`, or `None` when its row gives none: no item set exceeds the
/// right-hand side, a rejection rule of the shared tail fires, or the lifted flow cover has no
/// item heavier than its excess. `x_star` and `s_star` are the separation point and its row
/// activities, which give each term's value; `rows` substitutes the logicals of a combination.
#[must_use]
pub(super) fn cover_cut(
    base: &BaseRow,
    lp: &Model,
    rows: Option<&RowView>,
    params: &MirParams,
    x_star: &[f64],
    s_star: &[f64],
) -> Option<Cut> {
    let n = lp.num_cols();
    let one = Dyadic::from_f64(1.0);
    let terms = base.terms();
    let mut b = base.rhs().clone();
    let mut items: Vec<Item> = Vec::new();
    // Terms kept with their own coefficient: the continuous part.
    let mut cont: Vec<usize> = Vec::new();
    for (k, t) in terms.iter().enumerate() {
        if t.coef.is_zero() {
            continue;
        }
        let (lo, hi, at) = if t.col < n {
            (lp.col_lower[t.col], lp.col_upper[t.col], x_star[t.col])
        } else {
            let i = t.col - n;
            (lp.row_lower[i], lp.row_upper[i], s_star.get(i).copied()?)
        };
        let y = match t.complement {
            Complement::AtLower(l) => at - l,
            Complement::AtUpper(u) => u - at,
        };
        let binary = t.integral
            && lo.is_finite()
            && hi.is_finite()
            && Dyadic::from_f64(hi)
                .minus(&Dyadic::from_f64(lo))
                .compare(&one)
                == Ordering::Equal;
        if binary {
            if t.coef.is_positive() {
                items.push(Item {
                    term: k,
                    a: t.coef.clone(),
                    v: y,
                    flipped: false,
                });
            } else {
                // a·y = a − a·y' with y' = 1 − y: |a| moves to the right-hand side.
                b.sub(&t.coef);
                items.push(Item {
                    term: k,
                    a: t.coef.neg(),
                    v: 1.0 - y,
                    flipped: true,
                });
            }
        } else if t.coef.is_negative() {
            cont.push(k);
        }
    }
    if cont.is_empty() && b.is_negative() {
        return None;
    }

    // The cover, in the order `params.cover_choice` names (`cover_order`), exceeding `b` by
    // at least the excess bar (`excess_bar`).
    let bar = excess_bar(&b, params);
    let weights: Vec<f64> = items.iter().map(|i| i.a.to_f64()).collect();
    let values: Vec<f64> = items.iter().map(|i| i.v).collect();
    let order = cover_order(&weights, &values, params.cover_choice);
    let mut cover: Vec<usize> = Vec::new();
    let mut weight = Dyadic::zero();
    for i in order {
        cover.push(i);
        weight.add(&items[i].a);
        if weight.compare(&bar) == Ordering::Greater {
            break;
        }
    }
    if weight.compare(&bar) != Ordering::Greater {
        return None;
    }

    // The cut on the items' variables, times `d`: coefficients by item, and the right-hand side.
    let (coefs, rhs, d) = if cont.is_empty() {
        knapsack_cover(&items, cover, weight, &b, &bar)?
    } else {
        flow_cover(&items, &cover, &weight, &b)?
    };

    let mut rhs_d = rhs;
    let mut c_terms: Vec<(usize, Dyadic, Complement)> = Vec::new();
    for (item, c) in items.iter().zip(coefs) {
        if c.is_zero() {
            continue;
        }
        let t = &terms[item.term];
        if item.flipped {
            // c·y' = c − c·y.
            rhs_d.sub(&c);
            c_terms.push((t.col, c.neg(), t.complement));
        } else {
            c_terms.push((t.col, c, t.complement));
        }
    }
    for &k in &cont {
        let t = &terms[k];
        c_terms.push((t.col, t.coef.mul(&d), t.complement));
    }
    if c_terms.is_empty() {
        return None;
    }
    finish_cut(lp, rows, params, c_terms, rhs_d, &d)
}

/// What a cover's weight must exceed: the knapsack's right-hand side `b` plus the feasibility
/// tolerance relative to `max(1, |b|)` ([`MirParams::rounding_min_slack`]). A cover cuts off
/// every point whose cover items are all at one, whose activity is at least `b + λ` for the
/// excess `λ`; a point that violates the base row by no more than the tolerance is feasible to
/// the search, so an excess below it is a rounding residue of the base row's derivation, not a
/// cover. A combination whose exact right-hand side sits `6.7e-17` under a weight of `0.096`
/// otherwise covers with that one item and fixes it.
fn excess_bar(b: &Dyadic, params: &MirParams) -> Dyadic {
    let mut bar = b.clone();
    bar.add(&Dyadic::from_f64(
        params.rounding_min_slack * b.to_f64().abs().max(1.0),
    ));
    bar
}

/// The order a cover takes items in, over items of weight `a[i]` and value `v[i]` at the
/// separation point: only items with a positive value, and ties by weight, heavier first, then
/// by index. [`CoverChoice::Value`] takes items at their upper bound first, then by contribution
/// `v·a`; [`CoverChoice::Knapsack`] takes them by `(1 − v)/a`, least first.
fn cover_order(a: &[f64], v: &[f64], choice: CoverChoice) -> Vec<usize> {
    let mut order: Vec<usize> = (0..a.len()).filter(|&i| v[i] > AT_BOUND).collect();
    let heavier = |p: usize, q: usize| a[q].total_cmp(&a[p]).then(p.cmp(&q));
    match choice {
        CoverChoice::Value => order.sort_by(|&p, &q| {
            let (up, uq) = (v[p] >= 1.0 - AT_BOUND, v[q] >= 1.0 - AT_BOUND);
            uq.cmp(&up)
                .then((v[q] * a[q]).total_cmp(&(v[p] * a[p])))
                .then(heavier(p, q))
        }),
        CoverChoice::Knapsack => order.sort_by(|&p, &q| {
            let cost = |i: usize| (1.0 - v[i]).max(0.0) / a[i];
            cost(p).total_cmp(&cost(q)).then(heavier(p, q))
        }),
    }
    order
}

/// The cover inequality of a minimal cover lifted by the Gu–Nemhauser–Savelsbergh function
/// (module docs), as coefficients by item and the right-hand side, both times the returned scale.
fn knapsack_cover(
    items: &[Item],
    mut cover: Vec<usize>,
    mut weight: Dyadic,
    b: &Dyadic,
    bar: &Dyadic,
) -> Option<(Vec<Dyadic>, Dyadic, Dyadic)> {
    // Minimal: items of least value leave while the rest still exceeds the excess bar.
    let mut by_value = cover.clone();
    by_value.sort_by(|&p, &q| {
        items[p]
            .v
            .total_cmp(&items[q].v)
            .then(items[p].a.compare(&items[q].a))
            .then(items[p].term.cmp(&items[q].term))
    });
    for i in by_value {
        let rest = weight.minus(&items[i].a);
        if rest.compare(bar) == Ordering::Greater {
            weight = rest;
            cover.retain(|&c| c != i);
        }
    }
    let lambda = weight.minus(b);
    let mut sorted: Vec<Dyadic> = cover.iter().map(|&i| items[i].a.clone()).collect();
    sorted.sort_by(|p, q| q.compare(p));
    let t = sorted.len();
    // μ_0..μ_t.
    let mut mu = vec![Dyadic::zero()];
    for a in &sorted {
        let mut next = mu[mu.len() - 1].clone();
        next.add(a);
        mu.push(next);
    }
    // ρ_h = max(0, a_{h+1} − (a_1 − λ)) for h = 0..t−1.
    let base = sorted[0].minus(&lambda);
    let rho: Vec<Dyadic> = (0..t)
        .map(|h| {
            let r = sorted[h].minus(&base);
            if r.is_positive() { r } else { Dyadic::zero() }
        })
        .collect();
    let one = Dyadic::from_f64(1.0);
    let d = if t >= 2 && rho[1].is_positive() {
        rho[1].clone()
    } else {
        one.clone()
    };
    let in_cover: Vec<bool> = {
        let mut m = vec![false; items.len()];
        for &i in &cover {
            m[i] = true;
        }
        m
    };
    // The tolerance the excess bar adds to `b`. A weight within it above a step of the lifting
    // function counts as at the step: with `b = 0.3` and a cover of weights 0.25 and 0.1, an item
    // of weight 0.2 sits `2.8e-17` above the step `0.25 − λ` in binary floating point, and the
    // value above the step would cut off the point that packs it with the 0.1, which the search
    // accepts.
    let tol = bar.minus(b);
    let lift = |z: &Dyadic| -> Dyadic {
        if z.compare(b) == Ordering::Greater {
            // Heavier than b: the item cannot be packed at all; no coefficient is claimed.
            return Dyadic::zero();
        }
        let z_low = z.minus(&tol);
        for h in 0..t {
            let start = mu[h].minus(&lambda);
            // F_h = (μ_h − λ + ρ_h, μ_{h+1} − λ], and the tolerance above its end: h. It is read
            // before S_{h+1}, so a weight within the tolerance of the step stays below it.
            let mut s_end = start.clone();
            s_end.add(&rho[h]);
            let f_end = mu[h + 1].minus(&lambda);
            if z.compare(&s_end) == Ordering::Greater && z_low.compare(&f_end) != Ordering::Greater
            {
                return Dyadic::from_f64(h as f64).mul(&d);
            }
            // S_h = (μ_h − λ, μ_h − λ + ρ_h], h ≥ 1: h − (μ_h − λ + ρ_h − z)/ρ_1.
            if h >= 1
                && rho[h].is_positive()
                && z.compare(&start) == Ordering::Greater
                && z.compare(&s_end) != Ordering::Greater
            {
                let mut g = Dyadic::from_f64(h as f64).mul(&d);
                g.sub(&s_end.minus(z));
                return g;
            }
        }
        Dyadic::zero()
    };
    let coefs = items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if in_cover[i] {
                d.clone()
            } else {
                lift(&item.a)
            }
        })
        .collect();
    let rhs = Dyadic::from_f64((t - 1) as f64).mul(&d);
    Some((coefs, rhs, d))
}

/// The lifted flow cover of Louveaux and Wolsey's Proposition 10 on the knapsack set with one
/// continuous variable (module docs), as coefficients by item and the right-hand side, at scale
/// one. `None` when no cover item is heavier than the excess.
fn flow_cover(
    items: &[Item],
    cover: &[usize],
    weight: &Dyadic,
    b: &Dyadic,
) -> Option<(Vec<Dyadic>, Dyadic, Dyadic)> {
    let lambda = weight.minus(b);
    let mut heavy: Vec<Dyadic> = cover
        .iter()
        .map(|&i| items[i].a.clone())
        .filter(|a| a.compare(&lambda) == Ordering::Greater)
        .collect();
    if heavy.is_empty() {
        return None;
    }
    heavy.sort_by(|p, q| q.compare(p));
    // A_0..A_r.
    let mut big_a = vec![Dyadic::zero()];
    for a in &heavy {
        let mut next = big_a[big_a.len() - 1].clone();
        next.add(a);
        big_a.push(next);
    }
    let g = |u: &Dyadic| superadditive_g(&big_a, &lambda, u);
    let mut in_cover = vec![false; items.len()];
    for &i in cover {
        in_cover[i] = true;
    }
    let mut rhs = b.clone();
    let coefs = items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if in_cover[i] {
                if item.a.compare(&lambda) == Ordering::Greater {
                    rhs.sub(&item.a.minus(&lambda));
                    lambda.clone()
                } else {
                    item.a.clone()
                }
            } else {
                g(&item.a)
            }
        })
        .collect();
    Some((coefs, rhs, Dyadic::from_f64(1.0)))
}

/// Louveaux and Wolsey's superadditive function `G_{a,λ}(u)`, `u ≥ 0` (Definition 4), given the
/// prefix sums `big_a = [A_0 = 0, A_1, …, A_r]` of the weights heavier than `λ`, sorted
/// decreasing (`r ≥ 1`): `(j − 1)·λ` on `[A_{j−1}, A_j − λ]`, rising with slope one on
/// `[A_j − λ, A_j]` for `j < r`, and with slope one from `A_r − λ` on.
fn superadditive_g(big_a: &[Dyadic], lambda: &Dyadic, u: &Dyadic) -> Dyadic {
    let r = big_a.len() - 1;
    for (j, a_j) in big_a.iter().enumerate().skip(1) {
        let flat_end = a_j.minus(lambda);
        let base = Dyadic::from_f64((j - 1) as f64).mul(lambda);
        if u.compare(&flat_end) != Ordering::Greater {
            return base;
        }
        if j < r && u.compare(a_j) != Ordering::Greater {
            let mut v = base;
            v.add(&u.minus(&flat_end));
            return v;
        }
    }
    let mut v = Dyadic::from_f64((r - 1) as f64).mul(lambda);
    v.add(&u.minus(&big_a[r].minus(lambda)));
    v
}

/// The efficacy of the cover cut of the complemented row `Σ terms ≤ b` at the screen point, in
/// plain `f64` and in the complemented space: a ranking estimate only, by the same steps as
/// [`cover_cut`], whose exact derivation decides the shipped cut, with the same excess bar
/// (`excess_bar`, from `min_slack`). `None` when the row gives no cover.
#[must_use]
pub(super) fn screen_cover(
    terms: &[ScreenTerm],
    b: f64,
    choice: CoverChoice,
    min_slack: f64,
) -> Option<f64> {
    // (weight, value, term) per item; a negative binary at its other bound moves |a| to b.
    let mut b = b;
    let mut items: Vec<(f64, f64, usize)> = Vec::new();
    let mut cont: Vec<usize> = Vec::new();
    for (k, t) in terms.iter().enumerate() {
        if t.a == 0.0 {
            continue;
        }
        if t.integral && t.y_ub == 1.0 {
            if t.a > 0.0 {
                items.push((t.a, t.y, k));
            } else {
                b -= t.a;
                items.push((-t.a, 1.0 - t.y, k));
            }
        } else if t.a < 0.0 {
            cont.push(k);
        }
    }
    if cont.is_empty() && b < 0.0 {
        return None;
    }
    let bar = b + min_slack * b.abs().max(1.0);
    let weights: Vec<f64> = items.iter().map(|i| i.0).collect();
    let values: Vec<f64> = items.iter().map(|i| i.1).collect();
    let order = cover_order(&weights, &values, choice);
    let mut cover: Vec<usize> = Vec::new();
    let mut weight = 0.0;
    for i in order {
        cover.push(i);
        weight += items[i].0;
        if weight > bar {
            break;
        }
    }
    if weight <= bar {
        return None;
    }
    let mut in_cover = vec![false; items.len()];
    for &i in &cover {
        in_cover[i] = true;
    }
    // Coefficients by item, and the right-hand side, both in the items' (flipped) space.
    let (coefs, rhs): (Vec<f64>, f64) = if cont.is_empty() {
        // Minimal, then the GNS function.
        let mut by_value = cover.clone();
        by_value.sort_by(|&p, &q| items[p].1.total_cmp(&items[q].1));
        for i in by_value {
            if weight - items[i].0 > bar {
                weight -= items[i].0;
                in_cover[i] = false;
            }
        }
        let mut sorted: Vec<f64> = (0..items.len())
            .filter(|&i| in_cover[i])
            .map(|i| items[i].0)
            .collect();
        sorted.sort_by(|p, q| q.total_cmp(p));
        let (t, lambda) = (sorted.len(), weight - b);
        let mu: Vec<f64> = std::iter::once(0.0)
            .chain(sorted.iter().scan(0.0, |acc, a| {
                *acc += a;
                Some(*acc)
            }))
            .collect();
        let rho: Vec<f64> = (0..t)
            .map(|h| (sorted[h] - (sorted[0] - lambda)).max(0.0))
            .collect();
        let rho1 = if t >= 2 { rho[1] } else { 0.0 };
        // As `knapsack_cover`'s `lift`: a weight within the tolerance above a step stays below it.
        let tol = bar - b;
        let g = |z: f64| -> f64 {
            if z > b {
                return 0.0;
            }
            for h in 0..t {
                let start = mu[h] - lambda;
                let s_end = start + rho[h];
                if z > s_end && z - tol <= mu[h + 1] - lambda {
                    return h as f64;
                }
                if h >= 1 && rho[h] > 0.0 && z > start && z <= s_end {
                    return h as f64 - (s_end - z) / rho1;
                }
            }
            0.0
        };
        let coefs = (0..items.len())
            .map(|i| if in_cover[i] { 1.0 } else { g(items[i].0) })
            .collect();
        (coefs, (t - 1) as f64)
    } else {
        // The lifted flow cover.
        let lambda = weight - b;
        let mut heavy: Vec<f64> = cover
            .iter()
            .map(|&i| items[i].0)
            .filter(|&a| a > lambda)
            .collect();
        if heavy.is_empty() {
            return None;
        }
        heavy.sort_by(|p, q| q.total_cmp(p));
        let big_a: Vec<f64> = std::iter::once(0.0)
            .chain(heavy.iter().scan(0.0, |acc, a| {
                *acc += a;
                Some(*acc)
            }))
            .collect();
        let r = heavy.len();
        let g = |u: f64| -> f64 {
            for (j, &a_j) in big_a.iter().enumerate().skip(1) {
                let base = (j - 1) as f64 * lambda;
                if u <= a_j - lambda {
                    return base;
                }
                if j < r && u <= a_j {
                    return base + u - (a_j - lambda);
                }
            }
            (r - 1) as f64 * lambda + u - (big_a[r] - lambda)
        };
        let mut rhs = b;
        let coefs = (0..items.len())
            .map(|i| {
                let a = items[i].0;
                if in_cover[i] {
                    if a > lambda {
                        rhs -= a - lambda;
                        lambda
                    } else {
                        a
                    }
                } else {
                    g(a)
                }
            })
            .collect();
        (coefs, rhs)
    };
    let (mut activity, mut norm2) = (0.0f64, 0.0f64);
    for (i, &c) in coefs.iter().enumerate() {
        activity += c * items[i].1;
        norm2 += c * c;
    }
    for &k in &cont {
        let t = &terms[k];
        activity += t.a * t.y;
        norm2 += t.a * t.a;
    }
    (norm2 > 0.0).then(|| (activity - rhs) / norm2.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// The knapsack choice takes the most violated cover where the value choice does not:
    /// with `b = 9`, two items of weight 5 at 0.9 and five of weight 1 at 0.99, the value
    /// choice covers with the two heavy items (`y_A + y_B ≤ 1`, violated by 0.8), the knapsack
    /// choice with the five light ones and one heavy (`Σ ≤ 5`, violated by 0.85).
    #[test]
    fn the_knapsack_choice_takes_the_most_violated_cover() {
        let a = [5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let v = [0.9, 0.9, 0.99, 0.99, 0.99, 0.99, 0.99];
        let cover = |choice: CoverChoice| {
            let mut weight = 0.0;
            let mut out = Vec::new();
            for i in cover_order(&a, &v, choice) {
                out.push(i);
                weight += a[i];
                if weight > 9.0 {
                    break;
                }
            }
            out
        };
        let violation = |c: &[usize]| c.iter().map(|&i| v[i]).sum::<f64>() - (c.len() - 1) as f64;
        let by_value = cover(CoverChoice::Value);
        let by_knapsack = cover(CoverChoice::Knapsack);
        assert_eq!(by_value, vec![0, 1]);
        assert_eq!(by_knapsack, vec![2, 3, 4, 5, 6, 0]);
        assert!(violation(&by_knapsack) > violation(&by_value) + 0.04);
    }

    fn knapsack(weights: &[f64], cap: f64) -> (Model, Vec<usize>) {
        let mut b = ModelBuilder::new();
        let vars: Vec<_> = (0..weights.len())
            .map(|j| b.add_var(format!("y{j}"), 1.0, 0.0, 1.0))
            .collect();
        let row: Vec<_> = vars.iter().zip(weights).map(|(&v, &w)| (v, w)).collect();
        b.add_constraint("cap", &row, f64::NEG_INFINITY, cap);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; weights.len()];
        (lp, vars.iter().map(|v| v.index()).collect())
    }

    /// A cover must exceed its right-hand side by more than a rounding residue. On MIPLIB's
    /// istanbul-no-cutoff an aggregated base row came out as `−0.096·y + (nonnegative terms) ≤
    /// −6.7e-17`, exact over the model's `f64` data: complemented, the single item of weight
    /// 0.096 "covers" the capacity `0.096 − 6.7e-17` and the cut `y ≥ 1` removed the optimum,
    /// whose `y = 0` violates the row by 6.7e-17, far inside the feasibility tolerance. The
    /// same row with a real excess still gives its cover, and so does a flow cover.
    #[test]
    fn a_cover_needs_an_excess_above_the_tolerance() {
        let x = [0.444];
        let cut = |cap: f64| {
            let (lp, cols) = knapsack(&[-0.096], cap);
            let base = BaseRow::from_le_row(&lp, &cols, &[-0.096], cap, &x).unwrap();
            cover_cut(&base, &lp, None, &MirParams::default(), &x, &[])
        };
        assert!(cut(-6.661_338_147_750_939e-17).is_none());
        let real = cut(-0.01).expect("an excess of 0.01 is a cover");
        assert_eq!(
            (real.cols.clone(), real.coefs.clone()),
            (vec![0], vec![-1.0])
        );
        assert!((real.rhs + 1.0).abs() < 1e-12, "rhs {}", real.rhs);

        // `y − 0.001·s ≤ cap` with `s ∈ [0, 1]` continuous: a flow cover of excess `1 − cap`,
        // whose cut `(1 − cap)·y − 0.001·s ≤ 0` removes `y = 1, s = 0`, a point that violates
        // the row by `1 − cap` alone.
        let flow = |cap: f64| {
            let mut b = ModelBuilder::new();
            let y = b.add_var("y", 0.0, 0.0, 1.0);
            let s = b.add_var("s", 0.0, 0.0, 1.0);
            b.add_constraint("row", &[(y, 1.0), (s, -0.001)], f64::NEG_INFINITY, cap);
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Binary, VarType::Continuous];
            let x = [0.9, 0.0];
            let base = BaseRow::from_le_row(&lp, &[0, 1], &[1.0, -0.001], cap, &x).unwrap();
            cover_cut(&base, &lp, None, &MirParams::default(), &x, &[])
        };
        assert!(flow(1.0 - 1e-8).is_none());
        assert!(flow(0.5).is_some(), "an excess of 0.5 is a flow cover");
    }

    /// A lifted coefficient must not rest on a rounding residue either. In
    /// `0.25a + 0.2b + 0.1c ≤ 0.3` the cover `{a, c}` has `λ = 0.05`, and on paper `b`'s weight
    /// is the step `0.25 − λ` of the lifting function: `b` packs beside `c`, and its coefficient
    /// is 0. In binary floating point 0.2 is `2.8e-17` above that step, and the value above the
    /// step gave `a + b + c ≤ 1`, which removes `b = c = 1`, a point whose activity
    /// `0.30000000000000004` the search accepts. A weight a real margin above the step still
    /// takes the value above it.
    #[test]
    fn a_weight_a_rounding_above_a_lifting_step_takes_the_value_below() {
        // The premise: in binary floating point the item does not fit beside `c`.
        let (w_b, w_c, cap) = (0.2f64, 0.1f64, 0.3f64);
        assert!(w_b > cap - w_c && w_b + w_c > cap);
        let x = [0.8, 0.0, 1.0];
        let cut = |w_b: f64| {
            let w = [0.25, w_b, 0.1];
            let (lp, cols) = knapsack(&w, 0.3);
            let base = BaseRow::from_le_row(&lp, &cols, &w, 0.3, &x).unwrap();
            cover_cut(&base, &lp, None, &MirParams::default(), &x, &[]).expect("a and c cover")
        };
        let coefs = |cut: &Cut| -> [f64; 3] {
            std::array::from_fn(|j| {
                cut.cols
                    .iter()
                    .position(|&k| k == j)
                    .map_or(0.0, |p| cut.coefs[p])
            })
        };
        let at_the_step = cut(0.2);
        assert_eq!(coefs(&at_the_step), [1.0, 0.0, 1.0]);
        assert!((at_the_step.rhs - 1.0).abs() < 1e-12, "{}", at_the_step.rhs);
        // Non-vacuity: 0.21 cannot be packed beside `c`, and the lifting says so.
        let above_it = cut(0.21);
        assert_eq!(coefs(&above_it), [1.0, 1.0, 1.0]);
        assert!((above_it.rhs - 1.0).abs() < 1e-12, "{}", above_it.rhs);
    }

    /// Prasad et al. (2024), §2.1, first example: the cover {1, 2, 3, 4} of
    /// `16y1 + 14y2 + 13y3 + 9y4 + 9y5 + 10y6 + 23y7 ≤ 44` lifted by the GNS function gives
    /// `y1 + y2 + y3 + y4 + y5/6 + y6/3 + 4y7/3 ≤ 3`.
    #[test]
    fn the_gns_lifting_reproduces_the_papers_cut() {
        let w = [16.0, 14.0, 13.0, 9.0, 9.0, 10.0, 23.0];
        let (lp, cols) = knapsack(&w, 44.0);
        let x = [0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0];
        let base = BaseRow::from_le_row(&lp, &cols, &w, 44.0, &x).unwrap();
        let cut = cover_cut(&base, &lp, None, &MirParams::default(), &x, &[]).unwrap();
        let want = [1.0, 1.0, 1.0, 1.0, 1.0 / 6.0, 1.0 / 3.0, 4.0 / 3.0];
        for (j, &c) in want.iter().enumerate() {
            let got = cut
                .cols
                .iter()
                .position(|&k| k == j)
                .map_or(0.0, |p| cut.coefs[p]);
            assert!((got - c).abs() < 1e-12, "y{j}: {got} against {c}");
        }
        assert!((cut.rhs - 3.0).abs() < 1e-9, "rhs {}", cut.rhs);
    }

    /// Louveaux and Wolsey (2003), Example 5: `a = (10, 9)`, `λ = 8` gives `G = 0` on `[0, 2]`,
    /// `u − 2` on `[2, 10]`, `8` on `[10, 11]`, `u − 3` from 11, so `G(16) = 13`, `G(19) = 16`.
    #[test]
    fn the_superadditive_function_matches_the_papers_example() {
        let d = Dyadic::from_f64;
        let big_a = [d(0.0), d(10.0), d(19.0)];
        let lambda = d(8.0);
        for (u, g) in [
            (0.0, 0.0),
            (2.0, 0.0),
            (6.0, 4.0),
            (10.0, 8.0),
            (10.5, 8.0),
            (11.0, 8.0),
            (16.0, 13.0),
            (19.0, 16.0),
        ] {
            let got = superadditive_g(&big_a, &lambda, &d(u)).to_f64();
            assert_eq!(got, g, "G({u})");
        }
    }

    /// Every knapsack cover cut holds at every packing of small random knapsacks, and every
    /// flow cover cut at every point of a knapsack with one continuous variable: a coefficient
    /// lifted past what the set allows fails here.
    #[test]
    fn cover_cuts_hold_at_every_point_of_small_sets() {
        let mut seed = 77u64;
        let mut next = |lo: i64, hi: i64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            lo + ((seed >> 33) % (hi - lo + 1) as u64) as i64
        };
        let (mut cuts, mut flows) = (0u32, 0u32);
        for _ in 0..3000 {
            let n = next(3, 7) as usize;
            let w: Vec<f64> = (0..n)
                .map(|_| next(-6, 20) as f64)
                .map(|v| if v == 0.0 { 3.0 } else { v })
                .collect();
            let cap = next(4, 40) as f64;
            // A continuous column with a negative coefficient in half the rows.
            let cont = next(0, 1) == 1;
            let (c, ub) = (next(1, 9) as f64, next(1, 12) as f64);
            let mut b = ModelBuilder::new();
            let mut vars: Vec<_> = (0..n)
                .map(|j| b.add_var(format!("y{j}"), 1.0, 0.0, 1.0))
                .collect();
            let mut coefs = w.clone();
            if cont {
                vars.push(b.add_var("s", 0.0, 0.0, ub));
                coefs.push(-c);
            }
            let row: Vec<_> = vars.iter().zip(&coefs).map(|(&v, &a)| (v, a)).collect();
            b.add_constraint("row", &row, f64::NEG_INFINITY, cap);
            let cols: Vec<usize> = vars.iter().map(|v| v.index()).collect();
            let mut lp = b.build().unwrap();
            lp.col_type = (0..cols.len())
                .map(|j| {
                    if j < n {
                        VarType::Binary
                    } else {
                        VarType::Continuous
                    }
                })
                .collect();
            let x: Vec<f64> = (0..cols.len())
                .map(|j| {
                    let hi = if j < n { 1.0 } else { ub };
                    hi * next(0, 8) as f64 / 8.0
                })
                .collect();
            let Some(base) = BaseRow::from_le_row(&lp, &cols, &coefs, cap, &x) else {
                continue;
            };
            let Some(cut) = cover_cut(&base, &lp, None, &MirParams::default(), &x, &[]) else {
                continue;
            };
            cuts += 1;
            flows += u32::from(cont);
            let act = |p: &[f64]| -> f64 {
                cut.cols
                    .iter()
                    .zip(&cut.coefs)
                    .map(|(&j, &a)| a * p[j])
                    .sum()
            };
            for ys in 0..(1u32 << n) {
                let mut p: Vec<f64> = (0..n).map(|j| f64::from((ys >> j) & 1)).collect();
                let load: f64 = (0..n).map(|j| w[j] * p[j]).sum();
                let mut ends = Vec::new();
                if cont {
                    // s ≥ (load − cap)/c, within [0, ub]; the cut is linear in s.
                    let lo = ((load - cap) / c).max(0.0);
                    if lo <= ub {
                        ends.push(lo);
                        ends.push(ub);
                    }
                } else if load <= cap {
                    ends.push(0.0);
                }
                for s in ends {
                    if cont {
                        p.push(s);
                    }
                    assert!(
                        act(&p) <= cut.rhs + 1e-9,
                        "{w:?}·y{} ≤ {cap}: {cut:?} removes {p:?}",
                        if cont {
                            format!(" − {c}s")
                        } else {
                            String::new()
                        }
                    );
                    if cont {
                        p.pop();
                    }
                }
            }
        }
        assert!(
            cuts >= 500 && flows >= 100,
            "vacuous: {cuts} cuts, {flows} with s"
        );
    }
}
