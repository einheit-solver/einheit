//! A domain showcase (Tier D) — a whole model built from smaller structures.
//!
//! - `BestSubsetSelection` — least-absolute-deviation regression with at most `k` nonzero
//!   coefficients. Its sparsity is a `Cardinality` attached inside its own formulations, so its
//!   data demand is the nested structure's: a bound on each coefficient.

use crate::form::modeling::builder::{Arg, BuildError, Builder, DType, Element, Expr, VarType};
use crate::form::modeling::library::Rng;
use crate::form::modeling::library::expressions::cardinality;
use crate::form::modeling::library::sample::{Sample, SampleValue, names, num, pair};
use crate::form::modeling::structure::{Formulation, Library, Mark, Sense, Structure};

const INF: f64 = f64::INFINITY;

/// Fit `target ≈ Σ value·beta` over `rows` with at most `k` nonzero `beta`.
pub(crate) fn best_subset_selection() -> Result<Library, BuildError> {
    let nested = cardinality()?.template;
    let mut s = Structure::new("BestSubsetSelection");
    let rows = s.set_input("rows")?;
    let features = s.set_input("features")?;
    let entries = s.product_subset_input("entries", &[("row", rows), ("feature", features)])?;
    let value = s.param_input("value", entries, DType::Real, None, false)?;
    let target = s.param_input("target", rows, DType::Real, None, false)?;
    let k = s.scalar_input("k", DType::Real, None, false)?;
    let bound = s.param_input("bound", features, DType::Real, None, true)?;
    let beta = s.var_port("beta", features, VarType::Cont, -INF, INF)?;
    let loss = s.cost_port("loss", Sense::Min)?;
    let residual = |m: &mut Builder, r: Element| -> Result<Expr, BuildError> {
        let on_row = m.filter(entries, |m, e| {
            let row = m.project(e, "row")?;
            Ok(m.same(row, r))
        })?;
        let fitted = m.sum(on_row, |m, e| {
            let feature = m.project(e, "feature")?;
            let (v, b) = (m.param_at(value, &[e])?, m.var_at(beta, &[feature])?);
            Ok(m.mul(v, b))
        })?;
        let t = m.param_at(target, &[r])?;
        Ok(m.sub(t, fitted))
    };
    let sparse = |f: &mut Formulation<'_>| -> Result<(), BuildError> {
        f.attach(
            &nested,
            "sparse",
            &[
                ("items", Arg::Set(features)),
                ("k", Arg::Expr(k)),
                ("bound", Arg::Param(bound)),
                ("x", Arg::Var(beta)),
            ],
        )
        .map(|_| ())
    };
    s.formulation("epigraph", Mark::default_formulation(), |f| {
        sparse(f)?;
        let deviation = f.var("deviation", rows, VarType::Cont, 0.0, INF)?;
        f.forall(rows, Some("above"), |m, r| {
            let d = m.var_at(deviation, &[r])?;
            let res = residual(m, r)?;
            Ok(m.ge(d, res))
        })?;
        f.forall(rows, Some("below"), |m, r| {
            let d = m.var_at(deviation, &[r])?;
            let res = residual(m, r)?;
            let minus = m.neg(res);
            Ok(m.ge(d, minus))
        })?;
        let total = f.sum(rows, |m, r| m.var_at(deviation, &[r]))?;
        f.charge(loss, total, None)
    })?;
    s.formulation("split", Mark::plain(), |f| {
        sparse(f)?;
        let over = f.var("over", rows, VarType::Cont, 0.0, INF)?;
        let under = f.var("under", rows, VarType::Cont, 0.0, INF)?;
        f.forall(rows, Some("residual"), |m, r| {
            let res = residual(m, r)?;
            let (o, u) = (m.var_at(over, &[r])?, m.var_at(under, &[r])?);
            let parts = m.sub(o, u);
            Ok(m.eq(res, parts))
        })?;
        let total = f.sum(rows, |m, r| {
            let (o, u) = (m.var_at(over, &[r])?, m.var_at(under, &[r])?);
            Ok(m.add_expr(o, u))
        })?;
        f.charge(loss, total, None)
    })?;
    s.finish()
}

pub(crate) fn sample_best_subset_selection(rng: &mut Rng) -> Sample {
    let rows = names("r", rng.randint(3, 5));
    let features = names("x", rng.randint(2, 3));
    let mut entries = Vec::new();
    for r in &rows {
        for x in &features {
            if rng.random() < 0.8 {
                entries.push(pair(r, x));
            }
        }
    }
    let value = entries
        .iter()
        .map(|e| (e.clone(), num(rng.randint(-3, 3))))
        .collect();
    let target = rows
        .iter()
        .map(|r| (r.clone(), num(rng.randint(-6, 6))))
        .collect();
    #[allow(clippy::cast_possible_wrap)]
    let k = rng.randint(0, features.len() as i64);
    let bound = features
        .iter()
        .map(|x| (x.clone(), num(rng.randint(1, 4))))
        .collect();
    vec![
        ("rows".into(), SampleValue::Set(rows)),
        ("features".into(), SampleValue::Set(features)),
        ("entries".into(), SampleValue::Set(entries)),
        ("value".into(), SampleValue::Table(value)),
        ("target".into(), SampleValue::Table(target)),
        ("k".into(), SampleValue::Scalar(num(k))),
        ("bound".into(), SampleValue::Table(bound)),
    ]
}
