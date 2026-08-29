//! Gate for the instance-adaptive **FT-chain route** — the refactor-clock × FT-update-scheme pair
//! chosen per instance from the solve-time model dimensions.
//!
//! Four things must hold, and the first two are about the plumbing rather than the tree:
//!
//! - **Same optimum.** Routing may change the path, never the answer. Over a probe pool and a
//!   real Netlib model, the armed solve reaches the carry's optimum and records the route the pure
//!   tree gives on the same features — the plumbing applies what the tree chose, nothing else.
//! - **The carry class IS the shipped pair.** Where the router answers `Carry`, the solve runs the
//!   compiled default's schedule exactly (same refactorize count, no append updates).
//! - **Not constant.** A router that never deviates over the pool is vacuous.
//! - **A deviation changes work.** Where the router leaves the carry, the counter that deviation
//!   is supposed to move actually moves — `refactorizes` for the clock, `append_updates` for the
//!   scheme. Recording a route proves the predictor ran; only the count proves the knob changed
//!   work, the same non-vacuity rule the training labels are screened on.

mod common;

use common::{FeasBand, assert_same_optimum, fixture};
use einheit_lp::adaptive::instance::{FtChainRoute, ModelDims, RefactorClockRoute, ft_chain};
use einheit_lp::basis::SparseLu;
use einheit_lp::builder::LpBuilder;
use einheit_lp::mps::parse_mps;
use einheit_lp::pricing::Devex;
use einheit_lp::{Lp, Status, simplex};

fn diagonal_lp(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("chain-gate-diag");
    for i in 0..m {
        let x = b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY);
        b.add_constraint(format!("r{i}"), &[(x, 1.0)], 1.0, f64::INFINITY);
    }
    b.build().expect("diagonal LP builds")
}

fn triangular_lp(m: usize) -> Lp {
    let mut b = LpBuilder::new().named("chain-gate-tri");
    let vars: Vec<_> = (0..m)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    for i in 0..m {
        let coeffs: Vec<_> = (0..=i).map(|j| (vars[j], 1.0)).collect();
        b.add_constraint(format!("r{i}"), &coeffs, (i + 1) as f64, f64::INFINITY);
    }
    b.build().expect("triangular LP builds")
}

fn banded_lp(m: usize, w: usize) -> Lp {
    let mut b = LpBuilder::new().named("chain-gate-band");
    let vars: Vec<_> = (0..m)
        .map(|i| b.add_var(format!("x{i}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    for i in 0..m {
        let coeffs: Vec<_> = (0..w.min(m - i)).map(|k| (vars[i + k], 1.0)).collect();
        b.add_constraint(format!("r{i}"), &coeffs, 1.0, f64::INFINITY);
    }
    b.build().expect("banded LP builds")
}

fn probe_pool() -> Vec<(String, Lp)> {
    vec![
        ("diag-30".into(), diagonal_lp(30)),
        ("diag-400".into(), diagonal_lp(400)),
        ("diag-1000".into(), diagonal_lp(1000)),
        ("tri-30".into(), triangular_lp(30)),
        ("tri-80".into(), triangular_lp(80)),
        ("band-200x8".into(), banded_lp(200, 8)),
        ("band-600x16".into(), banded_lp(600, 16)),
        (
            "midband-probe".into(),
            parse_mps(&fixture("midband-probe.mps")).expect("parse midband-probe fixture"),
        ),
        (
            "clock-probe-off".into(),
            parse_mps(&fixture("clock-probe-off.mps")).expect("parse clock-probe-off fixture"),
        ),
        (
            "clock-probe-alpha1".into(),
            parse_mps(&fixture("clock-probe-alpha1.mps")).expect("parse clock-probe-alpha1"),
        ),
        (
            "afiro".into(),
            parse_mps(&fixture("afiro.mps")).expect("afiro parses"),
        ),
        // Two forge draws from the route's own tuning corpus (the dataset its tree was fitted on), picked
        // because the fitted fence ADMITS them on their raw dimensions — a crew-pairing stride
        // draw the tree routes to the clock disarmed, a roadworks-scheduling sprint relaxation it
        // routes to the append scheme. A re-fit that moves the evidence boxes re-mints them.
        (
            "chain-probe-off".into(),
            parse_mps(&fixture("chain-probe-off.mps")).expect("parse chain-probe-off fixture"),
        ),
        (
            "chain-probe-append".into(),
            parse_mps(&fixture("chain-probe-append.mps")).expect("parse chain-probe-append"),
        ),
    ]
}

fn solve(lp: &Lp, opts: &simplex::Options) -> einheit_lp::Solution {
    simplex::solve_with_pricing(lp, opts, SparseLu::new(lp.num_rows()), Devex::new())
}

fn armed() -> simplex::Options {
    simplex::Options {
        adaptive_ft_chain: Some(true),
        ..simplex::Options::default()
    }
}

#[test]
fn same_optimum_with_the_router_armed_and_the_route_recorded() {
    for (name, lp) in probe_pool() {
        let carry = solve(&lp, &simplex::Options::default());
        assert_eq!(carry.status, Status::Optimal, "{name}: carry must solve");
        assert_eq!(
            carry.adaptive_ft_chain, None,
            "{name}: the router is default-off; the carry must record no route"
        );

        let predicted = solve(&lp, &armed());
        assert_eq!(
            predicted.status,
            Status::Optimal,
            "{name}: armed must solve"
        );
        assert_same_optimum(&name, &lp, &carry, &predicted, FeasBand::Absolute);

        let route = predicted
            .adaptive_ft_chain
            .expect("armed ⇒ the route must be recorded");
        assert_eq!(route, ft_chain(&ModelDims::of(&lp)), "{name}");
    }
}

#[test]
fn the_carry_route_reproduces_the_compiled_default_exactly() {
    let mut carry_routed = 0usize;
    for (name, lp) in probe_pool() {
        if ft_chain(&ModelDims::of(&lp)) != FtChainRoute::Carry {
            continue;
        }
        carry_routed += 1;
        let carry = solve(&lp, &simplex::Options::default());
        let routed = solve(&lp, &armed());
        assert_eq!(
            routed.refactorizes, carry.refactorizes,
            "{name}: routing to the carry class must run the compiled clock's schedule exactly"
        );
        assert_eq!(
            routed.append_updates, 0,
            "{name}: routing to the carry class must not engage the append scheme"
        );
        assert_eq!(routed.iters, carry.iters, "{name}: same pivot path");
    }
    assert!(
        carry_routed > 0,
        "no probe routed to the carry — the pool no longer covers it"
    );
}

#[test]
fn the_router_is_not_constant_over_the_probe_pool() {
    let routes: Vec<(String, FtChainRoute)> = probe_pool()
        .iter()
        .map(|(n, lp)| (n.clone(), ft_chain(&ModelDims::of(lp))))
        .collect();
    assert!(
        routes.iter().any(|(_, r)| *r != FtChainRoute::Carry),
        "every probe routed to the shipped pair ({routes:?}) — a router that never deviates is \
         vacuous. Either the fit collapsed, or a re-fit moved the evidence boxes out from under \
         the fixtures; re-mint them rather than relaxing this."
    );
}

#[test]
fn a_deviating_route_actually_changes_the_work_its_class_names() {
    let mut deviating = 0usize;
    let mut moved = 0usize;
    for (name, lp) in probe_pool() {
        let route = ft_chain(&ModelDims::of(&lp));
        if route == FtChainRoute::Carry {
            continue;
        }
        deviating += 1;
        let carry = solve(&lp, &simplex::Options::default());
        let predicted = solve(&lp, &armed());
        assert_eq!(carry.status, Status::Optimal, "{name}");
        assert_eq!(predicted.status, Status::Optimal, "{name}");
        assert_eq!(
            carry.append_updates, 0,
            "{name}: the carry must not run the append scheme"
        );
        let fired = match route {
            FtChainRoute::ClockOff => predicted.refactorizes != carry.refactorizes,
            FtChainRoute::Append => predicted.append_updates > 0,
            FtChainRoute::Carry => unreachable!(),
        };
        if fired {
            moved += 1;
        }
    }
    assert!(
        deviating > 0,
        "no probe deviates — see the_router_is_not_constant_over_the_probe_pool"
    );
    assert!(
        moved > 0,
        "{deviating} probe(s) routed away from the shipped pair, but not one moved the counter \
         its class names — the router is firing without changing any work, which is exactly the \
         vacuous label the screen refuses."
    );
}

#[test]
fn each_class_applies_both_knobs_it_names() {
    // The plumbing, independent of what the tree answers: each class's pair, applied through the
    // same knobs the route uses, over the pool. Somewhere in the pool disarming the clock must
    // change the refactorize count and the append scheme must run append updates — the two
    // counters the classes' firing evidence is read on. `Carry` is the shipped pair: its α IS the
    // compiled default, not a copy of its value.
    assert_eq!(
        FtChainRoute::Carry.alpha(),
        RefactorClockRoute::Carry.alpha()
    );
    assert_eq!(FtChainRoute::ClockOff.alpha(), None);
    assert!(FtChainRoute::Append.append() && !FtChainRoute::ClockOff.append());
    assert!(!FtChainRoute::Carry.append());
    let (mut clock_moved, mut appended) = (0usize, 0usize);
    for (name, lp) in probe_pool() {
        let carry = solve(&lp, &simplex::Options::default());
        let off = simplex::solve_with_pricing(
            &lp,
            &simplex::Options::default(),
            SparseLu::new(lp.num_rows()).refactor_clock_off(),
            Devex::new(),
        );
        let append = solve(
            &lp,
            &simplex::Options {
                ft_scheme_append: true,
                ..simplex::Options::default()
            },
        );
        assert_eq!(carry.status, Status::Optimal, "{name}");
        assert_eq!(off.status, Status::Optimal, "{name}");
        assert_eq!(append.status, Status::Optimal, "{name}");
        assert_eq!(carry.append_updates, 0, "{name}: the carry never appends");
        if off.refactorizes != carry.refactorizes {
            clock_moved += 1;
        }
        if append.append_updates > 0 {
            appended += 1;
        }
    }
    assert!(
        clock_moved > 0,
        "no pool member's refactorize count moves when the clock is disarmed"
    );
    assert!(
        appended > 0,
        "no pool member runs a single append update under the scheme"
    );
}
