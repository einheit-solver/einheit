//! Expression-level structures (Tier A) — small components with interchangeable encodings.
//!
//! - `Abs` — `value ≥ |x|` as an epigraph cost port: the smallest projection contract there is.
//! - `Distance` — `value ≥ |a - b|`, built by attaching `Abs` inside its formulation.
//! - `PiecewiseLinear` — `y = f(x)` for a piecewise-linear `f`: one meaning, several formulations
//!   of different size and strength.
//! - `Implication` — `on = 1 ⇒ row ≤ 0`; the big-M `bound` is optional, and an indicator
//!   (`native`) needs none.
//! - `IndexedImplication` — `on = 1 ⇒ Σ coef·v ≤ rhs` over a data-indexed row with every `v` in
//!   a box: big-M against the per-variable convex hull.
//! - `Cardinality` — at most `k` members of an indexed family are nonzero.

use crate::form::modeling::builder::{Arg, BuildError, DType, VarType};
use crate::form::modeling::library::Rng;
use crate::form::modeling::library::sample::{Sample, SampleValue, names, num};
use crate::form::modeling::structure::{Library, Mark, Sense, Structure};

const INF: f64 = f64::INFINITY;

/// `value ≥ |x|`: `epigraph` charges `value ≥ x` and `value ≥ -x`; `split` writes
/// `x = pos - neg` with `value ≥ pos + neg`.
pub(crate) fn abs() -> Result<Library, BuildError> {
    let mut s = Structure::new("Abs");
    let x = s.scalar_port("x", VarType::Cont, -INF, INF)?;
    let value = s.cost_port("value", Sense::Min)?;
    s.formulation("epigraph", Mark::default_formulation(), |f| {
        f.charge(value, x, Some("above"))?;
        let minus = f.neg(x);
        f.charge(value, minus, Some("below"))
    })?;
    s.formulation("split", Mark::plain(), |f| {
        let pos = f.scalar_var("pos", VarType::Cont, 0.0, INF)?;
        let neg = f.scalar_var("neg", VarType::Cont, 0.0, INF)?;
        let difference = f.sub(pos, neg);
        let split = f.eq(x, difference);
        f.add(split, Some("split"))?;
        let both = f.add_expr(pos, neg);
        f.charge(value, both, None)
    })?;
    s.finish()
}

/// `value ≥ |a - b|`: an `Abs` attached inside `via_abs`, its port reading `a - b` and its cost
/// charged to this one's.
pub(crate) fn distance() -> Result<Library, BuildError> {
    let inner = abs()?.template;
    let mut s = Structure::new("Distance");
    let a = s.scalar_port("a", VarType::Cont, -INF, INF)?;
    let b = s.scalar_port("b", VarType::Cont, -INF, INF)?;
    let value = s.cost_port("value", Sense::Min)?;
    s.formulation("via_abs", Mark::default_formulation(), |f| {
        let gap = f.sub(a, b);
        let abs = f.attach(&inner, "abs", &[("x", Arg::Expr(gap))])?;
        let inner_value = abs.port("value").expect("Abs has a value port");
        let charged = f.var_at(inner_value, &[])?;
        f.charge(value, charged, None)
    })?;
    s.finish()
}

/// `y = f(x)` through breakpoints `(at[p], height[p])`, over the consecutive `segments`.
pub(crate) fn piecewise_linear() -> Result<Library, BuildError> {
    let mut s = Structure::new("PiecewiseLinear");
    let points = s.set_input("points")?;
    let segments = s.product_subset_input("segments", &[("lo", points), ("hi", points)])?;
    let at = s.param_input("at", points, DType::Real, None, false)?;
    let height = s.param_input("height", points, DType::Real, None, false)?;
    let x = s.scalar_port("x", VarType::Cont, -INF, INF)?;
    let y = s.scalar_port("y", VarType::Cont, -INF, INF)?;
    s.formulation("convex_combination", Mark::default_formulation(), |f| {
        let weight = f.var("weight", points, VarType::Cont, 0.0, INF)?;
        let pick = f.var("pick", segments, VarType::Bin, 0.0, INF)?;
        let one = f.constant(1.0);
        let picked = f.sum(segments, |m, s| m.var_at(pick, &[s]))?;
        let r = f.eq(picked, one);
        f.add(r, Some("one_segment"))?;
        let weights = f.sum(points, |m, p| m.var_at(weight, &[p]))?;
        let r = f.eq(weights, one);
        f.add(r, Some("convexity"))?;
        let along = f.sum(points, |m, p| {
            let (a, w) = (m.param_at(at, &[p])?, m.var_at(weight, &[p])?);
            Ok(m.mul(a, w))
        })?;
        let r = f.eq(x, along);
        f.add(r, Some("x"))?;
        let up = f.sum(points, |m, p| {
            let (h, w) = (m.param_at(height, &[p])?, m.var_at(weight, &[p])?);
            Ok(m.mul(h, w))
        })?;
        let r = f.eq(y, up);
        f.add(r, Some("y"))?;
        f.forall(points, Some("adjacent"), |m, q| {
            let starting = m.filter(segments, |m, left| {
                let lo = m.project(left, "lo")?;
                Ok(m.same(lo, q))
            })?;
            let starts = m.sum(starting, |m, left| m.var_at(pick, &[left]))?;
            let ending = m.filter(segments, |m, right| {
                let hi = m.project(right, "hi")?;
                Ok(m.same(hi, q))
            })?;
            let ends = m.sum(ending, |m, right| m.var_at(pick, &[right]))?;
            let w = m.var_at(weight, &[q])?;
            let either = m.add_expr(starts, ends);
            Ok(m.le(w, either))
        })
    })?;
    s.formulation_when(
        "multiple_choice",
        Mark::plain(),
        |m| {
            let count = m.card(points);
            let five = m.constant(5.0);
            Ok(vec![m.ge(count, five)])
        },
        |f| {
            let pick = f.var("pick", segments, VarType::Bin, 0.0, INF)?;
            let local_x = f.var("x", segments, VarType::Cont, -INF, INF)?;
            let local_y = f.var("y", segments, VarType::Cont, -INF, INF)?;
            let one = f.constant(1.0);
            let picked = f.sum(segments, |m, s| m.var_at(pick, &[s]))?;
            let r = f.eq(picked, one);
            f.add(r, Some("one_segment"))?;
            f.forall(segments, Some("from"), |m, s| {
                let lo = m.project(s, "lo")?;
                let (lx, a, p) = (
                    m.var_at(local_x, &[s])?,
                    m.param_at(at, &[lo])?,
                    m.var_at(pick, &[s])?,
                );
                let start = m.mul(a, p);
                Ok(m.ge(lx, start))
            })?;
            f.forall(segments, Some("to"), |m, s| {
                let hi = m.project(s, "hi")?;
                let (lx, a, p) = (
                    m.var_at(local_x, &[s])?,
                    m.param_at(at, &[hi])?,
                    m.var_at(pick, &[s])?,
                );
                let end = m.mul(a, p);
                Ok(m.le(lx, end))
            })?;
            f.forall(segments, Some("line"), |m, t| {
                let (lo, hi) = (m.project(t, "lo")?, m.project(t, "hi")?);
                let (at_hi, at_lo) = (m.param_at(at, &[hi])?, m.param_at(at, &[lo])?);
                let run = m.sub(at_hi, at_lo);
                let (h_hi, h_lo) = (m.param_at(height, &[hi])?, m.param_at(height, &[lo])?);
                let rise = m.sub(h_hi, h_lo);
                let (ly, p) = (m.var_at(local_y, &[t])?, m.var_at(pick, &[t])?);
                let h_lo_p = m.mul(h_lo, p);
                let dy = m.sub(ly, h_lo_p);
                let lhs = m.mul(run, dy);
                let lx = m.var_at(local_x, &[t])?;
                let a_lo_p = m.mul(at_lo, p);
                let dx = m.sub(lx, a_lo_p);
                let rhs = m.mul(rise, dx);
                Ok(m.eq(lhs, rhs))
            })?;
            let xs = f.sum(segments, |m, u| m.var_at(local_x, &[u]))?;
            let r = f.eq(x, xs);
            f.add(r, Some("x"))?;
            let ys = f.sum(segments, |m, w| m.var_at(local_y, &[w]))?;
            let r = f.eq(y, ys);
            f.add(r, Some("y"))
        },
    )?;
    s.finish()
}

/// `on = 1 ⇒ row ≤ 0`: `big_m` states `row ≤ bound·(1 - on)`, `native` an indicator.
pub(crate) fn implication() -> Result<Library, BuildError> {
    let mut s = Structure::new("Implication");
    let on = s.scalar_port("on", VarType::Bin, 0.0, 1.0)?;
    let row = s.scalar_port("row", VarType::Cont, -INF, INF)?;
    let bound = s.scalar_input("bound", DType::Real, None, true)?;
    s.formulation("big_m", Mark::default_formulation(), |f| {
        let one = f.constant(1.0);
        let off = f.sub(one, on);
        let slack = f.mul(bound, off);
        let r = f.le(row, slack);
        f.add(r, Some("implication"))
    })?;
    s.formulation("native", Mark::plain(), |f| {
        let zero = f.constant(0.0);
        let r = f.le(row, zero);
        let indicator = f.implies(on, r)?;
        f.add(indicator, Some("implication"))
    })?;
    s.finish()
}

/// `on = 1 ⇒ Σ coef·v ≤ rhs` with every `v` in `[low, high]`: `big_m` against the hull.
pub(crate) fn indexed_implication() -> Result<Library, BuildError> {
    let mut s = Structure::new("IndexedImplication");
    let items = s.set_input("items")?;
    let coef = s.param_input("coef", items, DType::Real, None, false)?;
    let rhs = s.scalar_input("rhs", DType::Real, None, false)?;
    let low = s.param_input("low", items, DType::Real, None, false)?;
    let high = s.param_input("high", items, DType::Real, None, false)?;
    let bound = s.scalar_input("bound", DType::Real, None, true)?;
    let on = s.scalar_port("on", VarType::Bin, 0.0, 1.0)?;
    let v = s.var_port("v", items, VarType::Cont, -INF, INF)?;
    s.formulation("big_m", Mark::default_formulation(), |f| {
        f.forall(items, Some("low"), |m, i| {
            let (vi, li) = (m.var_at(v, &[i])?, m.param_at(low, &[i])?);
            Ok(m.ge(vi, li))
        })?;
        f.forall(items, Some("high"), |m, i| {
            let (vi, hi) = (m.var_at(v, &[i])?, m.param_at(high, &[i])?);
            Ok(m.le(vi, hi))
        })?;
        let lhs = f.sum(items, |m, j| {
            let (c, vj) = (m.param_at(coef, &[j])?, m.var_at(v, &[j])?);
            Ok(m.mul(c, vj))
        })?;
        let one = f.constant(1.0);
        let off = f.sub(one, on);
        let slack = f.mul(bound, off);
        let limit = f.add_expr(rhs, slack);
        let r = f.le(lhs, limit);
        f.add(r, Some("implication"))
    })?;
    s.formulation("hull", Mark::plain(), |f| {
        let off = f.var("off", items, VarType::Cont, -INF, INF)?;
        let on_part = f.var("on", items, VarType::Cont, -INF, INF)?;
        f.forall(items, Some("split"), |m, i| {
            let (vi, o, n) = (
                m.var_at(v, &[i])?,
                m.var_at(off, &[i])?,
                m.var_at(on_part, &[i])?,
            );
            let both = m.add_expr(o, n);
            Ok(m.eq(vi, both))
        })?;
        f.forall(items, Some("off_low"), |m, i| {
            let (o, l) = (m.var_at(off, &[i])?, m.param_at(low, &[i])?);
            let one = m.constant(1.0);
            let not_on = m.sub(one, on);
            let floor = m.mul(l, not_on);
            Ok(m.ge(o, floor))
        })?;
        f.forall(items, Some("off_high"), |m, i| {
            let (o, h) = (m.var_at(off, &[i])?, m.param_at(high, &[i])?);
            let one = m.constant(1.0);
            let not_on = m.sub(one, on);
            let ceiling = m.mul(h, not_on);
            Ok(m.le(o, ceiling))
        })?;
        f.forall(items, Some("on_low"), |m, i| {
            let (n, l) = (m.var_at(on_part, &[i])?, m.param_at(low, &[i])?);
            let floor = m.mul(l, on);
            Ok(m.ge(n, floor))
        })?;
        f.forall(items, Some("on_high"), |m, i| {
            let (n, h) = (m.var_at(on_part, &[i])?, m.param_at(high, &[i])?);
            let ceiling = m.mul(h, on);
            Ok(m.le(n, ceiling))
        })?;
        let lhs = f.sum(items, |m, j| {
            let (c, n) = (m.param_at(coef, &[j])?, m.var_at(on_part, &[j])?);
            Ok(m.mul(c, n))
        })?;
        let limit = f.mul(rhs, on);
        let r = f.le(lhs, limit);
        f.add(r, Some("implication"))
    })?;
    s.finish()
}

/// At most `k` members of `x` are nonzero: big-M with an optional `bound`, or indicators.
pub(crate) fn cardinality() -> Result<Library, BuildError> {
    let mut s = Structure::new("Cardinality");
    let items = s.set_input("items")?;
    let k = s.scalar_input("k", DType::Real, None, false)?;
    let bound = s.param_input("bound", items, DType::Real, None, true)?;
    let x = s.var_port("x", items, VarType::Cont, -INF, INF)?;
    let chosen = s.var_port("chosen", items, VarType::Bin, 0.0, 1.0)?;
    let count =
        |f: &mut crate::form::modeling::structure::Formulation<'_>| -> Result<(), BuildError> {
            let picked = f.sum(items, |m, i| m.var_at(chosen, &[i]))?;
            let r = f.le(picked, k);
            f.add(r, Some("count"))
        };
    s.formulation("big_m", Mark::default_formulation(), |f| {
        f.forall(items, Some("above"), |m, i| {
            let (xi, b, c) = (
                m.var_at(x, &[i])?,
                m.param_at(bound, &[i])?,
                m.var_at(chosen, &[i])?,
            );
            let limit = m.mul(b, c);
            Ok(m.le(xi, limit))
        })?;
        f.forall(items, Some("below"), |m, i| {
            let (xi, b, c) = (
                m.var_at(x, &[i])?,
                m.param_at(bound, &[i])?,
                m.var_at(chosen, &[i])?,
            );
            let minus = m.neg(b);
            let limit = m.mul(minus, c);
            Ok(m.ge(xi, limit))
        })?;
        count(f)
    })?;
    s.formulation("native", Mark::plain(), |f| {
        f.forall(items, Some("zero"), |m, i| {
            let c = m.var_at(chosen, &[i])?;
            let one = m.constant(1.0);
            let off = m.sub(one, c);
            let xi = m.var_at(x, &[i])?;
            let zero = m.constant(0.0);
            let nothing = m.eq(xi, zero);
            m.implies(off, nothing)
        })?;
        count(f)
    })?;
    s.finish()
}

pub(crate) fn sample_piecewise_linear(rng: &mut Rng) -> Sample {
    let count = rng.randint(3, 5);
    let xs = rng.sample_sorted(-6, 6, usize::try_from(count).expect("small"));
    let points = names("p", count);
    let segments: Vec<_> = points
        .windows(2)
        .map(|w| crate::form::modeling::library::sample::pair(&w[0], &w[1]))
        .collect();
    let at = points
        .iter()
        .zip(&xs)
        .map(|(p, &x)| (p.clone(), num(x)))
        .collect();
    let height = points
        .iter()
        .map(|p| (p.clone(), num(rng.randint(-5, 5))))
        .collect();
    vec![
        ("points".into(), SampleValue::Set(points)),
        ("segments".into(), SampleValue::Set(segments)),
        ("at".into(), SampleValue::Table(at)),
        ("height".into(), SampleValue::Table(height)),
    ]
}

pub(crate) fn sample_implication(rng: &mut Rng) -> Sample {
    vec![("bound".into(), SampleValue::Scalar(num(rng.randint(1, 12))))]
}

pub(crate) fn sample_indexed_implication(rng: &mut Rng) -> Sample {
    let items = names("i", rng.randint(1, 3));
    let draw = |rng: &mut Rng, lo: i64, hi: i64| -> Vec<i64> {
        items.iter().map(|_| rng.randint(lo, hi)).collect()
    };
    let coef = draw(rng, -3, 3);
    let low = draw(rng, -3, 0);
    let high = draw(rng, 0, 3);
    let rhs = rng.randint(-2, 4);
    let reach: i64 = (0..items.len())
        .map(|k| (coef[k] * low[k]).max(coef[k] * high[k]))
        .sum();
    let bound = (reach - rhs).max(0) + rng.randint(0, 2);
    let table = |values: &[i64]| -> Vec<_> {
        items
            .iter()
            .zip(values)
            .map(|(i, &v)| (i.clone(), num(v)))
            .collect()
    };
    vec![
        ("items".into(), SampleValue::Set(items.clone())),
        ("coef".into(), SampleValue::Table(table(&coef))),
        ("rhs".into(), SampleValue::Scalar(num(rhs))),
        ("low".into(), SampleValue::Table(table(&low))),
        ("high".into(), SampleValue::Table(table(&high))),
        ("bound".into(), SampleValue::Scalar(num(bound))),
    ]
}

pub(crate) fn sample_cardinality(rng: &mut Rng) -> Sample {
    let items = names("i", rng.randint(2, 4));
    #[allow(clippy::cast_possible_wrap)]
    let k = rng.randint(0, items.len() as i64);
    let bound = items
        .iter()
        .map(|i| (i.clone(), num(rng.randint(1, 5))))
        .collect();
    vec![
        ("items".into(), SampleValue::Set(items)),
        ("k".into(), SampleValue::Scalar(num(k))),
        ("bound".into(), SampleValue::Table(bound)),
    ]
}
