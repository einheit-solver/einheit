//! **The dual strategies resolve at run time, the same way on every entry.**
//!
//! A solve resolves its three dual components — the pricer (`edge_weight`), the ratio test
//! (`dual.ratio.bound_flip`, `dual.ratio.movability_screen`) and phase 1 (`dual_phase1`) — once,
//! from the run-time selectors on `Options`, and reports what it ran in `Solution::composition`.
//! This file holds that resolution to four properties over all 18 settings of the three selectors:
//!
//! - every setting solves to the published optimum, at a feasible and consistent point;
//! - the reported composition names exactly the components the setting selects, and moves off the
//!   carry's only in the strategies the setting changes;
//! - the 18 settings report 18 distinct compositions, so the report cannot be a constant;
//! - the cold entry (`solve`) and the warm entry (`reoptimize`) resolve every setting to the same
//!   components.
//!
//! Self-contained: afiro is a committed in-crate fixture, and the warm check builds its own model.

use crate::common;

use std::collections::HashSet;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, fixture};
use einheit::lp::simplex::{DualPhase1Mode, EdgeWeightMode, Options, carry_composition, solve};
use einheit::lp::{Model, Sense, Status, WarmStart, reoptimize};
use einheit::model::ModelBuilder;
use einheit::model::mps::parse_mps;

/// afiro's published optimum.
const AFIRO_OPT: f64 = -464.753_142_857_142_9;

fn afiro() -> Model {
    parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse")
}

/// One setting of the three dual selectors and the component names it selects (pricer, ratio
/// test, phase 1).
struct Setting {
    opts: Options,
    names: [&'static str; 3],
}

/// All 18 settings, carry first.
fn settings() -> Vec<Setting> {
    let mut out = Vec::new();
    for (ew, pricer) in [
        (EdgeWeightMode::DualSteepestEdge, "DualSteepestEdge"),
        (EdgeWeightMode::DualDantzig, "DualDantzig"),
        (EdgeWeightMode::DualDevex, "DualDevex"),
    ] {
        for (bound_flip, screen, ratio) in [
            (true, true, "DualBfrtScreenedRatio"),
            (true, false, "DualBfrtRatio"),
            (false, false, "DualTextbookRatio"),
        ] {
            for (ph, phase1) in [
                (DualPhase1Mode::BoundFlip, "BoundFlipPhase1"),
                (DualPhase1Mode::CostShift, "CostShiftPhase1"),
            ] {
                let mut opts = Options {
                    edge_weight: ew,
                    dual_phase1: ph,
                    ..Options::default()
                };
                opts.dual.ratio.bound_flip = bound_flip;
                opts.dual.ratio.movability_screen = screen;
                out.push(Setting {
                    opts,
                    names: [pricer, ratio, phase1],
                });
            }
        }
    }
    out
}

/// The last three entries of a reported composition — the dual strategies — with their module paths
/// dropped.
fn dual_names(composition: &str) -> Vec<String> {
    let inner = composition
        .strip_prefix('(')
        .and_then(|c| c.strip_suffix(')'))
        .unwrap_or_else(|| panic!("not a composition: {composition}"));
    let parts: Vec<&str> = inner.split(", ").collect();
    assert_eq!(parts.len(), 7, "seven components: {composition}");
    parts[4..]
        .iter()
        .map(|p| p.rsplit("::").next().unwrap().to_string())
        .collect()
}

/// Every setting solves afiro, names its own dual components, and keeps the carry's four primal-side
/// components; the 18 reports are distinct.
#[test]
fn every_setting_solves_and_reports_its_components() {
    let lp = afiro();
    let carry = carry_composition();
    let carry_primal: Vec<&str> = carry.split(", ").take(4).collect();
    let mut seen = HashSet::new();
    for s in settings() {
        let sol = solve(&lp, &s.opts);
        assert_eq!(sol.status, Status::Optimal, "{:?}", s.names);
        assert_close(sol.objective, AFIRO_OPT, OPT_TOL, "afiro objective");
        assert_feasible_and_consistent(&lp, &sol);
        assert_eq!(dual_names(&sol.composition), s.names, "{}", sol.composition);
        let primal: Vec<&str> = sol.composition.split(", ").take(4).collect();
        assert_eq!(
            primal, carry_primal,
            "a dual selector moved a primal-side strategy"
        );
        assert!(seen.insert(sol.composition.clone()), "{}", sol.composition);
    }
    assert_eq!(seen.len(), 18);
}

/// A one-strategy change moves the reported composition off the carry's by exactly that strategy's name.
#[test]
fn a_one_strategy_change_moves_only_that_strategy() {
    let lp = afiro();
    let carry = carry_composition();
    let mut unscreened = Options::default();
    unscreened.dual.ratio.movability_screen = false;
    let cases = [
        (
            Options {
                edge_weight: EdgeWeightMode::DualDantzig,
                ..Options::default()
            },
            "DualSteepestEdge",
            "DualDantzig",
        ),
        (unscreened, "DualBfrtScreenedRatio", "DualBfrtRatio"),
        (
            Options {
                dual_phase1: DualPhase1Mode::CostShift,
                ..Options::default()
            },
            "BoundFlipPhase1",
            "CostShiftPhase1",
        ),
    ];
    for (opts, from, to) in cases {
        let sol = solve(&lp, &opts);
        assert_eq!(sol.status, Status::Optimal);
        assert_eq!(sol.composition, carry.replacen(from, to, 1));
    }
}

/// max 5x + 4y  s.t.  6x + 4y <= 24,  x + 2y <= 6,  x, y in [0, 10] — LP optimum (3, 1.5), so the
/// child `y <= 1` is a genuine warm re-solve.
fn branching_lp() -> Model {
    let mut b = ModelBuilder::new().named("DUAL_STRATEGY_RESOLUTION");
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 5.0, 0.0, 10.0);
    let y = b.add_var("y", 4.0, 0.0, 10.0);
    b.add_constraint("c1", &[(x, 6.0), (y, 4.0)], f64::NEG_INFINITY, 24.0);
    b.add_constraint("c2", &[(x, 1.0), (y, 2.0)], f64::NEG_INFINITY, 6.0);
    b.build().expect("branching model is valid")
}

/// The warm entry resolves every setting to the components the cold entry does.
#[test]
fn the_warm_entry_resolves_every_setting_like_the_cold_entry() {
    let lp = branching_lp();
    for s in settings() {
        let root = solve(&lp, &s.opts);
        assert_eq!(root.status, Status::Optimal);
        let warm = reoptimize(
            &lp,
            &WarmStart {
                basis: &root.var_status,
                bound_changes: &[(1, 0.0, 1.0)],
            },
            &s.opts,
        );
        assert_eq!(warm.status, Status::Optimal);
        assert_eq!(warm.composition, root.composition, "{:?}", s.names);
        assert_eq!(dual_names(&warm.composition), s.names);
    }
}
