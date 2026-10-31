//! Planning blocks (Tier C) — the textbook reformulation pairs of production and location.
//!
//! - `FacilityLocation` — open facilities and serve every customer from open ones, within
//!   capacity: the aggregated and the disaggregated linking, equal as MIPs and far apart as LPs.
//! - `LotSizing` — make to meet demand over ordered periods, paying a setup in every period that
//!   makes anything: the standard formulation and the facility-location reformulation, the
//!   `(l, S)` inequalities as cuts, and Wagner-Whitin when no capacity binds. Its cost is a port
//!   per period, so the parent can weigh the periods apart.
//! - `SetCover` and `SetPartition` — pick subsets so every element is covered at least once, or
//!   exactly once.

use crate::form::modeling::builder::{
    BuildError, Builder, DType, Element, Expr, Param, Set, Var, VarType,
};
use crate::form::modeling::data::Elem;
use crate::form::modeling::library::Rng;
use crate::form::modeling::library::sample::{Sample, SampleValue, name, names, num, pair};
use crate::form::modeling::structure::{Formulation, Library, Mark, Role, Sense, Structure};

const INF: f64 = f64::INFINITY;

/// Open facilities and serve every customer from open ones, within capacity.
pub(crate) fn facility_location() -> Result<Library, BuildError> {
    let mut s = Structure::new("FacilityLocation");
    let facilities = s.set_input("facilities")?;
    let customers = s.set_input("customers")?;
    let links = s.product_subset_input(
        "links",
        &[("facility", facilities), ("customer", customers)],
    )?;
    let fixed = s.param_input("fixed", facilities, DType::Real, None, false)?;
    let capacity = s.param_input("capacity", facilities, DType::Real, None, false)?;
    let demand = s.param_input("demand", customers, DType::Real, None, false)?;
    let unit = s.param_input("unit", links, DType::Real, None, false)?;
    let open = s.var_port("open", facilities, VarType::Bin, 0.0, 1.0)?;
    let serve = s.var_port("serve", links, VarType::Cont, 0.0, 1.0)?;
    let total = s.cost_port("total", Sense::Min)?;
    let at_facility = |m: &mut Builder, q: Element| -> Result<Set, BuildError> {
        m.filter(links, |m, a| {
            let f = m.project(a, "facility")?;
            Ok(m.same(f, q))
        })
    };
    let common = |f: &mut Formulation<'_>| -> Result<(), BuildError> {
        f.forall(customers, Some("served"), |m, c| {
            let mine = m.filter(links, |m, a| {
                let customer = m.project(a, "customer")?;
                Ok(m.same(customer, c))
            })?;
            let shares = m.sum(mine, |m, a| m.var_at(serve, &[a]))?;
            let one = m.constant(1.0);
            Ok(m.eq(shares, one))
        })?;
        f.forall(facilities, Some("capacity"), |m, q| {
            let mine = at_facility(m, q)?;
            let load = m.sum(mine, |m, a| {
                let customer = m.project(a, "customer")?;
                let (d, x) = (m.param_at(demand, &[customer])?, m.var_at(serve, &[a])?);
                Ok(m.mul(d, x))
            })?;
            let (u, o) = (m.param_at(capacity, &[q])?, m.var_at(open, &[q])?);
            let limit = m.mul(u, o);
            Ok(m.le(load, limit))
        })?;
        let opening = f.sum(facilities, |m, q| {
            let (c, o) = (m.param_at(fixed, &[q])?, m.var_at(open, &[q])?);
            Ok(m.mul(c, o))
        })?;
        let serving = f.sum(links, |m, a| {
            let customer = m.project(a, "customer")?;
            let (u, d, x) = (
                m.param_at(unit, &[a])?,
                m.param_at(demand, &[customer])?,
                m.var_at(serve, &[a])?,
            );
            let per = m.mul(u, d);
            Ok(m.mul(per, x))
        })?;
        let paid = f.add_expr(opening, serving);
        f.charge(total, paid, None)
    };
    s.formulation("aggregated", Mark::default_formulation(), |f| {
        common(f)?;
        f.forall(facilities, Some("link"), |m, q| {
            let mine = at_facility(m, q)?;
            let served = m.sum(mine, |m, a| m.var_at(serve, &[a]))?;
            let count = m.card(mine);
            let o = m.var_at(open, &[q])?;
            let limit = m.mul(count, o);
            Ok(m.le(served, limit))
        })
    })?;
    s.formulation_when(
        "disaggregated",
        Mark::plain(),
        |m| {
            let count = m.card(links);
            let limit = m.constant(400.0);
            Ok(vec![m.le(count, limit)])
        },
        |f| {
            common(f)?;
            f.forall(links, Some("link"), |m, a| {
                let facility = m.project(a, "facility")?;
                let (x, o) = (m.var_at(serve, &[a])?, m.var_at(open, &[facility])?);
                Ok(m.le(x, o))
            })
        },
    )?;
    s.finish()
}

/// The periods whose `rank` relates to `rank[t]` as `keep` says.
fn ranked(
    m: &mut Builder,
    periods: Set,
    rank: Param,
    t: Element,
    keep: fn(&mut Builder, Expr, Expr) -> crate::form::modeling::builder::Rel,
) -> Result<Set, BuildError> {
    m.filter(periods, |m, u| {
        let (ru, rt) = (m.param_at(rank, &[u])?, m.param_at(rank, &[t])?);
        Ok(keep(m, ru, rt))
    })
}

/// Make to meet demand over ordered periods, paying a setup in every period that makes anything.
#[allow(clippy::too_many_lines)]
pub(crate) fn lot_sizing() -> Result<Library, BuildError> {
    let mut s = Structure::new("LotSizing");
    let periods = s.set_input("periods")?;
    let rank = s.param_input("rank", periods, DType::Real, None, false)?;
    let demand = s.param_input("demand", periods, DType::Real, None, false)?;
    let setup = s.param_input("setup", periods, DType::Real, None, false)?;
    let hold = s.param_input("hold", periods, DType::Real, None, false)?;
    let unit = s.param_input("unit", periods, DType::Real, Some(0.0), false)?;
    let capacity = s.param_input("capacity", periods, DType::Real, Some(INF), false)?;
    let make = s.var_port("make", periods, VarType::Cont, 0.0, INF)?;
    let on = s.var_port("on", periods, VarType::Bin, 0.0, 1.0)?;
    let cost = s.indexed_cost_port("cost", periods, Sense::Min)?;
    let paid = |m: &mut Builder, t: Element, stock: Expr| -> Result<Expr, BuildError> {
        let (su, o) = (m.param_at(setup, &[t])?, m.var_at(on, &[t])?);
        let setups = m.mul(su, o);
        let (un, x) = (m.param_at(unit, &[t])?, m.var_at(make, &[t])?);
        let production = m.mul(un, x);
        let both = m.add_expr(setups, production);
        let h = m.param_at(hold, &[t])?;
        let holding = m.mul(h, stock);
        Ok(m.add_expr(both, holding))
    };
    let capacities = |f: &mut Formulation<'_>| -> Result<(), BuildError> {
        f.forall(periods, Some("capacity"), |m, t| {
            let (x, u) = (m.var_at(make, &[t])?, m.param_at(capacity, &[t])?);
            Ok(m.le(x, u))
        })
    };
    s.formulation("standard", Mark::default_formulation(), |f| {
        let stock = f.var("stock", periods, VarType::Cont, 0.0, INF)?;
        f.forall(periods, Some("balance"), |m, t| {
            let upto = ranked(m, periods, rank, t, Builder::le)?;
            let net = m.sum(upto, |m, u| {
                let (x, d) = (m.var_at(make, &[u])?, m.param_at(demand, &[u])?);
                Ok(m.sub(x, d))
            })?;
            let held = m.var_at(stock, &[t])?;
            Ok(m.eq(held, net))
        })?;
        let made = f.sum(periods, |m, t| m.var_at(make, &[t]))?;
        let needed = f.sum(periods, |m, t| m.param_at(demand, &[t]))?;
        let used = f.eq(made, needed);
        f.add(used, Some("used"))?;
        f.forall(periods, Some("setup"), |m, t| {
            let later = ranked(m, periods, rank, t, Builder::ge)?;
            let rest = m.sum(later, |m, u| m.param_at(demand, &[u]))?;
            let (x, o) = (m.var_at(make, &[t])?, m.var_at(on, &[t])?);
            let limit = m.mul(rest, o);
            Ok(m.le(x, limit))
        })?;
        capacities(f)?;
        f.charge_each(cost, None, |m, t| {
            let held = m.var_at(stock, &[t])?;
            paid(m, t, held)
        })
    })?;
    s.formulation("facility_location", Mark::plain(), |f| {
        let product = f.product(&[("made", periods), ("used", periods)]);
        let pairs = f.filter(product, |m, p| {
            let (made, used) = (m.project(p, "made")?, m.project(p, "used")?);
            let (rm, ru) = (m.param_at(rank, &[made])?, m.param_at(rank, &[used])?);
            Ok(m.le(rm, ru))
        })?;
        let share = f.var("share", pairs, VarType::Cont, 0.0, INF)?;
        f.forall(periods, Some("meet"), |m, t| {
            let serving = m.filter(pairs, |m, p| {
                let used = m.project(p, "used")?;
                Ok(m.same(used, t))
            })?;
            let shares = m.sum(serving, |m, p| m.var_at(share, &[p]))?;
            let d = m.param_at(demand, &[t])?;
            Ok(m.eq(shares, d))
        })?;
        f.forall(periods, Some("made"), |m, t| {
            let making = m.filter(pairs, |m, p| {
                let made = m.project(p, "made")?;
                Ok(m.same(made, t))
            })?;
            let shares = m.sum(making, |m, p| m.var_at(share, &[p]))?;
            let x = m.var_at(make, &[t])?;
            Ok(m.eq(x, shares))
        })?;
        f.forall(pairs, Some("setup"), |m, p| {
            let (made, used) = (m.project(p, "made")?, m.project(p, "used")?);
            let (sh, d, o) = (
                m.var_at(share, &[p])?,
                m.param_at(demand, &[used])?,
                m.var_at(on, &[made])?,
            );
            let limit = m.mul(d, o);
            Ok(m.le(sh, limit))
        })?;
        capacities(f)?;
        f.charge_each(cost, None, |m, t| {
            let made_by = m.filter(pairs, |m, p| {
                let made = m.project(p, "made")?;
                let (rm, rt) = (m.param_at(rank, &[made])?, m.param_at(rank, &[t])?);
                Ok(m.le(rm, rt))
            })?;
            let across = m.filter(made_by, |m, p| {
                let used = m.project(p, "used")?;
                let (ru, rt) = (m.param_at(rank, &[used])?, m.param_at(rank, &[t])?);
                Ok(m.gt(ru, rt))
            })?;
            let carried = m.sum(across, |m, p| m.var_at(share, &[p]))?;
            paid(m, t, carried)
        })
    })?;
    s.reference(
        "wagner_whitin",
        "einheit.wagner_whitin",
        Role::Oracle,
        None,
        |m| {
            let finite = m.filter(periods, |m, t| {
                let u = m.param_at(capacity, &[t])?;
                let inf = m.constant(INF);
                Ok(m.lt(u, inf))
            })?;
            let count = m.card(finite);
            let zero = m.constant(0.0);
            Ok(vec![m.eq(count, zero)])
        },
    )?;
    s.reference("ls", "einheit.lot_sizing_ls", Role::Cuts, None, |_| {
        Ok(Vec::new())
    })?;
    s.finish()
}

/// `SetCover` (`exactly = false`) or `SetPartition` (`exactly = true`).
fn family(name: &str, row: &str, exactly: bool) -> Result<Library, BuildError> {
    let mut s = Structure::new(name);
    let elements = s.set_input("elements")?;
    let subsets = s.set_input("subsets")?;
    let members =
        s.product_subset_input("members", &[("subset", subsets), ("element", elements)])?;
    let weight = s.param_input("weight", subsets, DType::Real, None, false)?;
    let pick: Var = s.var_port("pick", subsets, VarType::Bin, 0.0, 1.0)?;
    let total = s.cost_port("total", Sense::Min)?;
    s.formulation("mip", Mark::default_formulation(), |f| {
        f.forall(elements, Some(row), |m, e| {
            let holding = m.filter(members, |m, mm| {
                let element = m.project(mm, "element")?;
                Ok(m.same(element, e))
            })?;
            let chosen = m.sum(holding, |m, mm| {
                let subset = m.project(mm, "subset")?;
                m.var_at(pick, &[subset])
            })?;
            let one = m.constant(1.0);
            Ok(if exactly {
                m.eq(chosen, one)
            } else {
                m.ge(chosen, one)
            })
        })?;
        let paid = f.sum(subsets, |m, s| {
            let (w, x) = (m.param_at(weight, &[s])?, m.var_at(pick, &[s])?);
            Ok(m.mul(w, x))
        })?;
        f.charge(total, paid, None)
    })?;
    s.finish()
}

/// Pick subsets so every element is covered at least once.
pub(crate) fn set_cover() -> Result<Library, BuildError> {
    family("SetCover", "cover", false)
}

/// Pick subsets so every element is covered exactly once.
pub(crate) fn set_partition() -> Result<Library, BuildError> {
    family("SetPartition", "partition", true)
}

pub(crate) fn sample_facility_location(
    rng: &mut Rng,
    facilities: usize,
    customers: usize,
) -> Sample {
    #[allow(clippy::cast_possible_wrap)]
    let fs = names("f", facilities as i64);
    #[allow(clippy::cast_possible_wrap)]
    let cs = names("c", customers as i64);
    let demand: Vec<i64> = cs.iter().map(|_| rng.randint(0, 5)).collect();
    #[allow(clippy::cast_possible_wrap)]
    let share = demand.iter().sum::<i64>() / facilities.max(1) as i64 + 3;
    let mut links: Vec<Elem> = Vec::new();
    for q in &fs {
        for c in &cs {
            if rng.random() < 0.8 {
                links.push(pair(q, c));
            }
        }
    }
    for c in &cs {
        if !fs.iter().any(|q| links.contains(&pair(q, c))) {
            let q = rng.choice(&fs).clone();
            links.push(pair(&q, c));
        }
    }
    let fixed = fs
        .iter()
        .map(|q| (q.clone(), num(rng.randint(5, 20))))
        .collect();
    let capacity = fs
        .iter()
        .map(|q| (q.clone(), num(share + rng.randint(0, 6))))
        .collect();
    let unit = links
        .iter()
        .map(|a| (a.clone(), num(rng.randint(1, 6))))
        .collect();
    let demand = cs
        .iter()
        .zip(&demand)
        .map(|(c, &d)| (c.clone(), num(d)))
        .collect();
    vec![
        ("facilities".into(), SampleValue::Set(fs)),
        ("customers".into(), SampleValue::Set(cs)),
        ("links".into(), SampleValue::Set(links)),
        ("fixed".into(), SampleValue::Table(fixed)),
        ("capacity".into(), SampleValue::Table(capacity)),
        ("demand".into(), SampleValue::Table(demand)),
        ("unit".into(), SampleValue::Table(unit)),
    ]
}

pub(crate) fn sample_lot_sizing(rng: &mut Rng, capacitated: bool) -> Sample {
    let periods = names("t", rng.randint(2, 5));
    let demand: Vec<i64> = periods.iter().map(|_| rng.randint(0, 6)).collect();
    let mut draw = |lo: i64, hi: i64| -> SampleValue {
        SampleValue::Table(
            periods
                .iter()
                .map(|t| (t.clone(), num(rng.randint(lo, hi))))
                .collect(),
        )
    };
    let setup = draw(0, 12);
    let hold = draw(0, 3);
    let unit = draw(0, 2);
    #[allow(clippy::cast_possible_wrap)]
    let rank = periods
        .iter()
        .enumerate()
        .map(|(j, t)| (t.clone(), num(j as i64 + 1)))
        .collect();
    let table = |values: &[i64]| -> SampleValue {
        SampleValue::Table(
            periods
                .iter()
                .zip(values)
                .map(|(t, &v)| (t.clone(), num(v)))
                .collect(),
        )
    };
    let mut data = vec![
        ("periods".into(), SampleValue::Set(periods.clone())),
        ("rank".into(), SampleValue::Table(rank)),
        ("demand".into(), table(&demand)),
        ("setup".into(), setup),
        ("hold".into(), hold),
        ("unit".into(), unit),
    ];
    if capacitated {
        // Every period can make its own demand, so the instance is always feasible.
        let capacity: Vec<i64> = demand.iter().map(|&d| d + rng.randint(0, 6)).collect();
        data.push(("capacity".into(), table(&capacity)));
    }
    data
}

pub(crate) fn sample_family(rng: &mut Rng) -> Sample {
    let elements = names("e", rng.randint(2, 5));
    let mut subsets = names("s", rng.randint(1, 4));
    let mut members = Vec::new();
    for s in &subsets {
        for e in &elements {
            if rng.random() < 0.5 {
                members.push(pair(s, e));
            }
        }
    }
    for e in &elements {
        let only = name(&format!("only_{e}"));
        members.push(pair(&only, e));
        subsets.push(only);
    }
    let weight = subsets
        .iter()
        .map(|s| (s.clone(), num(rng.randint(1, 9))))
        .collect();
    vec![
        ("elements".into(), SampleValue::Set(elements)),
        ("subsets".into(), SampleValue::Set(subsets)),
        ("members".into(), SampleValue::Set(members)),
        ("weight".into(), SampleValue::Table(weight)),
    ]
}
