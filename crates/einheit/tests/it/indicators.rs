//! Indicator constraints end to end: `mip::solve_model` on small models with hand-proven optima. The
//! relaxation leaves an undecided indicator out, so each model's relaxation optimum breaks one, and
//! only the search — propagation fixing a slack, a split on an indicator's column — reaches the
//! optimum; where that relaxation is unbounded, a split of the model on an indicator does. A model
//! without indicators is the same search as `mip::solve` with the rule `most-fractional`.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::Indicator;
use einheit::model::ModelBuilder;

const INF: f64 = f64::INFINITY;

fn one_racer() -> mip::Options {
    // One racer: a search that is deterministic run to run, so node counts can be compared. The
    // dual-simplex root likewise: a raced root can take either method's basis.
    mip::Options {
        workers: Some(1),
        root_lp: mip::RootLp::Dual,
        ..mip::Options::default()
    }
}

/// `max 10b + 2c − x − y` over `x, y ≥ 0` with no upper bound, `b, c` binary, and
/// `b = 1 ⇒ x − y ≥ 4`, `c = 1 ⇒ x + y ≤ 3`. The first row has no upper bound, so no big-M exists
/// for it. The two cannot hold together (`x ≥ 4 + y` and `x ≤ 3 − y`), so the optimum is 6, at
/// `b = 1, c = 0, x = 4, y = 0`; `b = 0` gives at most 2. The relaxation, which leaves both rows
/// out, puts `b = c = 1, x = y = 0` at 12: integral, and breaking the first.
fn two_implications() -> mip::IndicatorModel {
    let mut builder = ModelBuilder::new();
    builder.sense(Sense::Maximize);
    let b = builder.add_var("b", 10.0, 0.0, 1.0);
    let c = builder.add_var("c", 2.0, 0.0, 1.0);
    let _x = builder.add_var("x", -1.0, 0.0, INF);
    let _y = builder.add_var("y", -1.0, 0.0, INF);
    let _ = (b, c);
    let mut lp = builder.build().unwrap();
    lp.col_type = vec![
        VarType::Binary,
        VarType::Binary,
        VarType::Continuous,
        VarType::Continuous,
    ];
    mip::IndicatorModel {
        lp,
        indicators: vec![
            Indicator {
                z: 0,
                active: true,
                cols: vec![2, 3],
                vals: vec![1.0, -1.0],
                lo: 4.0,
                hi: INF,
            },
            Indicator {
                z: 1,
                active: true,
                cols: vec![2, 3],
                vals: vec![1.0, 1.0],
                lo: -INF,
                hi: 3.0,
            },
        ],
    }
}

/// At most two of four free variables nonzero: `chosen[i] = 0 ⇒ v[i] = 0` (active at 0, an
/// equality row), `Σ chosen ≤ 2`, `−w ≤ v ≤ w` with `w = (3, 5, 4, 1)`, `max Σ v`. The optimum
/// takes the two largest bounds: 9.
fn cardinality() -> mip::IndicatorModel {
    let w = [3.0, 5.0, 4.0, 1.0];
    let mut builder = ModelBuilder::new();
    builder.sense(Sense::Maximize);
    let v: Vec<_> = w
        .iter()
        .enumerate()
        .map(|(i, &wi)| builder.add_var(format!("v{i}"), 1.0, -wi, wi))
        .collect();
    let chosen: Vec<_> = (0..w.len())
        .map(|i| builder.add_var(format!("chosen{i}"), 0.0, 0.0, 1.0))
        .collect();
    let count: Vec<_> = chosen.iter().map(|&c| (c, 1.0)).collect();
    builder.add_constraint("count", &count, -INF, 2.0);
    let _ = v;
    let mut lp = builder.build().unwrap();
    lp.col_type = [vec![VarType::Continuous; 4], vec![VarType::Binary; 4]].concat();
    let indicators = (0..w.len())
        .map(|i| Indicator {
            z: 4 + i,
            active: false,
            cols: vec![i],
            vals: vec![1.0],
            lo: 0.0,
            hi: 0.0,
        })
        .collect();
    mip::IndicatorModel { lp, indicators }
}

#[test]
fn an_implication_whose_row_has_no_bound_solves_to_its_optimum() {
    let sol = mip::solve_model(&two_implications(), &one_racer());
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 6.0).abs() < 1e-9, "got {}", sol.objective);
    assert_eq!(sol.x.len(), 4, "the slacks are not part of the answer");
    assert_eq!(&sol.x[..2], &[1.0, 0.0]);
    assert!((sol.x[2] - 4.0).abs() < 1e-9 && sol.x[3].abs() < 1e-9);
    // The relaxation's integral optimum broke an indicator: the search split on its column.
    assert!(sol.indicator_branches > 0);
}

#[test]
fn an_indicator_active_at_zero_over_an_equality_row_solves() {
    let sol = mip::solve_model(&cardinality(), &one_racer());
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 9.0).abs() < 1e-9, "got {}", sol.objective);
    let nonzero = sol.x[..4].iter().filter(|v| v.abs() > 1e-9).count();
    assert_eq!(nonzero, 2);
}

#[test]
fn node_propagation_on_or_off_reaches_the_same_optimum() {
    for model in [two_implications(), cardinality()] {
        let want = mip::solve_model(&model, &one_racer()).objective;
        for propagation in [false, true] {
            let opts = mip::Options {
                propagation,
                ..one_racer()
            };
            let sol = mip::solve_model(&model, &opts);
            assert_eq!(sol.status, mip::Status::Optimal);
            assert!(
                (sol.objective - want).abs() < 1e-9,
                "propagation {propagation}"
            );
        }
    }
}

/// Reduced-cost fixing can fix an indicator's switch at its active value after the node's LP
/// solved; propagation then fixes the side's slack at zero, which cuts the LP point off. The node
/// is solved again over its box, so the search proves the optimum instead of leaving a node it
/// cannot split unresolved.
#[test]
fn reduced_cost_fixing_on_a_switch_reaches_the_optimum() {
    for propagation in [true, false] {
        let opts = mip::Options {
            // The defect needs the fixings to happen at a node, after its LP solved.
            reduced_cost_fixing: true,
            propagation,
            ..one_racer()
        };
        let sol = mip::solve_model(&cardinality(), &opts);
        assert_eq!(
            sol.status,
            mip::Status::Optimal,
            "propagation {propagation}"
        );
        assert!(
            (sol.objective - 9.0).abs() < 1e-9,
            "propagation {propagation}: got {}",
            sol.objective
        );
        assert_eq!(sol.unresolved_nodes, 0, "propagation {propagation}");
    }
}

#[test]
fn several_racers_reach_the_same_optimum() {
    for (model, want) in [(two_implications(), 6.0), (cardinality(), 9.0)] {
        let opts = mip::Options {
            workers: Some(4),
            ..mip::Options::default()
        };
        let sol = mip::solve_model(&model, &opts);
        assert_eq!(sol.status, mip::Status::Optimal);
        assert!((sol.objective - want).abs() < 1e-9, "got {}", sol.objective);
    }
}

/// `max y` over `y ≥ lower` and a binary `z`, with one indicator per `(active, hi)`: `z` at its
/// active value ⇒ `y ≤ hi`. The relaxation leaves every row out, so it is unbounded.
fn bounded_by_indicators(lower: f64, sides: &[(bool, f64)]) -> mip::IndicatorModel {
    let mut builder = ModelBuilder::new();
    builder.sense(Sense::Maximize);
    let _z = builder.add_var("z", 0.0, 0.0, 1.0);
    let _y = builder.add_var("y", 1.0, lower, INF);
    let mut lp = builder.build().unwrap();
    lp.col_type = vec![VarType::Binary, VarType::Continuous];
    let indicators = sides
        .iter()
        .map(|&(active, hi)| Indicator {
            z: 0,
            active,
            cols: vec![1],
            vals: vec![1.0],
            lo: -INF,
            hi,
        })
        .collect();
    mip::IndicatorModel { lp, indicators }
}

#[test]
fn an_unbounded_relaxation_is_split_until_the_optimum_is_proven() {
    // z = 1 ⇒ y ≤ 5 and z = 0 ⇒ y ≤ 3: every point is bounded and the optimum is 5, though the
    // relaxation, which leaves both rows out, is unbounded.
    let model = bounded_by_indicators(0.0, &[(true, 5.0), (false, 3.0)]);
    let sol = mip::solve_model(&model, &one_racer());
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 5.0).abs() < 1e-9, "got {}", sol.objective);
    assert_eq!((sol.x[0], sol.x[1]), (1.0, 5.0));
}

#[test]
fn a_model_unbounded_where_an_indicator_is_off_is_unbounded() {
    // z = 1 ⇒ y ≤ 5 alone: z = 0 leaves y free.
    let model = bounded_by_indicators(0.0, &[(true, 5.0)]);
    assert_eq!(
        mip::solve_model(&model, &one_racer()).status,
        mip::Status::Unbounded
    );
}

#[test]
fn a_model_whose_every_decision_is_infeasible_is_infeasible() {
    // y ≥ 6, with z = 1 ⇒ y ≤ 5 and z = 0 ⇒ y ≤ 3: the relaxation is unbounded, and no value of
    // z leaves a point.
    let model = bounded_by_indicators(6.0, &[(true, 5.0), (false, 3.0)]);
    assert_eq!(
        mip::solve_model(&model, &one_racer()).status,
        mip::Status::Infeasible
    );
}

/// `max 3x + 2y s.t. 3x + 4y ≤ 6` over binaries: optimum 3.
fn knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 3.0, 0.0, 1.0);
    let y = b.add_var("y", 2.0, 0.0, 1.0);
    b.add_constraint("cap", &[(x, 3.0), (y, 4.0)], -INF, 6.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 2];
    lp
}

#[test]
fn a_model_without_indicators_is_the_same_search() {
    let lp = knapsack();
    let plain = mip::solve(
        &lp,
        &one_racer().with_brancher(mip::BranchingRule::most_fractional()),
    );
    let model = mip::solve_model(&mip::IndicatorModel::new(lp), &one_racer());
    assert_eq!(model.status, plain.status);
    assert_eq!(model.objective.to_bits(), plain.objective.to_bits());
    assert_eq!((model.nodes, model.lp_iters), (plain.nodes, plain.lp_iters));
    assert_eq!((model.indicator_branches, model.indicator_rejects), (0, 0));
}

#[test]
fn a_malformed_indicator_is_named() {
    let mut model = two_implications();
    model.indicators[0].z = 2; // a continuous column
    let why = model.check().unwrap_err();
    assert!(why.contains("not binary"), "{why}");
    let mut model = two_implications();
    model.indicators[1].cols.push(9);
    model.indicators[1].vals.push(1.0);
    assert!(model.check().unwrap_err().contains("out of range"));
}

/// Proposes the root LP point as it stands: over the searched model, slacks included.
struct RootPoint;

impl einheit_plugin_sdk::mip::Heuristic for RootPoint {
    fn run(
        &self,
        ctx: &einheit_plugin_sdk::mip::Ctx<'_>,
        root_x: &[f64],
    ) -> Result<(), einheit_plugin_sdk::Error> {
        if ctx.incumbent().is_some() {
            return Ok(());
        }
        ctx.offer_point(root_x)
    }
}

/// [`RootPoint`] as a heuristic from a plugin built here.
fn root_point() -> einheit::mip::Heuristic {
    use einheit_plugin_sdk::mip::MipItems;
    let mut registry = einheit::mip::plugin::registry();
    registry
        .add_plugin(
            einheit_plugin_sdk::Plugin::new("test", "0.1.0").mip_heuristic(
                "root-point",
                einheit_plugin_sdk::mip::AtRoot::Inline,
                0,
                |_| Ok(RootPoint),
            ),
        )
        .unwrap();
    einheit::mip::plugin::heuristic(&registry, "root-point").unwrap()
}

#[test]
fn a_heuristic_point_that_breaks_an_indicator_is_never_installed() {
    // The root LP point is integral and holds on the searched model — the slack absorbs the
    // broken row — so it passes that model's check. It is worth 12, above the optimum 6: were it
    // installed, the search would prune everything below it and report 12.
    let opts = mip::Options {
        heuristics: vec![root_point()],
        ..one_racer()
    };
    let sol = mip::solve_model(&two_implications(), &opts);
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 6.0).abs() < 1e-9, "got {}", sol.objective);
    assert!(sol.indicator_rejects >= 1);
}

#[test]
fn a_parity_contradiction_under_an_indicator_is_not_one_of_the_model() {
    // z = 1 ⇒ 2x = 1 over an integer x: no integer x meets the row, so z = 0 — but the model is
    // feasible there. Read as an unconditional equation the row is a contradiction modulo 2; the
    // parity check must not take it as one. max x + z with x ≤ 3: the optimum is 3.
    let mut builder = ModelBuilder::new();
    builder.sense(Sense::Maximize);
    let _x = builder.add_var("x", 1.0, 0.0, 3.0);
    let _z = builder.add_var("z", 1.0, 0.0, 1.0);
    let mut lp = builder.build().unwrap();
    lp.col_type = vec![VarType::Integer, VarType::Binary];
    let model = mip::IndicatorModel {
        lp,
        indicators: vec![Indicator {
            z: 1,
            active: true,
            cols: vec![0],
            vals: vec![2.0],
            lo: 1.0,
            hi: 1.0,
        }],
    };
    let opts = mip::Options {
        parity: true,
        ..one_racer()
    };
    let sol = mip::solve_model(&model, &opts);
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!((sol.objective - 3.0).abs() < 1e-9, "got {}", sol.objective);
    assert_eq!(&sol.x, &[3.0, 0.0]);
}

/// A fixed-charge facility model: open `y_i` at cost `f_i`, ship `x_ij ∈ [0, d_j]` at cost `c_ij`,
/// meet every demand `Σ_i x_ij = d_j`. Native: `y_i = 0 ⇒ Σ_j x_ij ≤ 0`. Big-M: `Σ_j x_ij ≤
/// (Σ_j d_j)·y_i`, the same `M` the coupling derives from the bounds.
fn fixed_charge(native: bool) -> mip::IndicatorModel {
    let f = [8.0, 6.0];
    let d = [2.0, 3.0, 1.0];
    let c = [[1.0, 3.0, 2.0], [2.0, 1.0, 4.0]];
    let mut b = ModelBuilder::new();
    let y: Vec<_> = f
        .iter()
        .enumerate()
        .map(|(i, &fi)| b.add_var(format!("y{i}"), fi, 0.0, 1.0))
        .collect();
    let x: Vec<Vec<_>> = (0..2)
        .map(|i| {
            (0..3)
                .map(|j| b.add_var(format!("x{i}{j}"), c[i][j], 0.0, d[j]))
                .collect()
        })
        .collect();
    for j in 0..3 {
        b.add_constraint(
            format!("demand{j}"),
            &[(x[0][j], 1.0), (x[1][j], 1.0)],
            d[j],
            d[j],
        );
    }
    let big_m: f64 = d.iter().sum();
    if !native {
        for i in 0..2 {
            let mut row: Vec<_> = (0..3).map(|j| (x[i][j], 1.0)).collect();
            row.push((y[i], -big_m));
            b.add_constraint(format!("link{i}"), &row, -INF, 0.0);
        }
    }
    let mut lp = b.build().unwrap();
    lp.col_type = [vec![VarType::Binary; 2], vec![VarType::Continuous; 6]].concat();
    let indicators = if native {
        (0..2)
            .map(|i| Indicator {
                z: i,
                active: false,
                cols: (0..3).map(|j| 2 + 3 * i + j).collect(),
                vals: vec![1.0; 3],
                lo: -INF,
                hi: 0.0,
            })
            .collect()
    } else {
        Vec::new()
    };
    mip::IndicatorModel { lp, indicators }
}

#[test]
fn coupling_gives_the_relaxation_the_big_m_bound() {
    // Uncoupled, the relaxation opens nothing: its slacks absorb every link. Coupled, it is the
    // big-M relaxation, whatever branching does after.
    let opts = |indicator_coupling| mip::Options {
        indicator_coupling,
        ..one_racer()
    };
    let big_m = mip::solve(
        &fixed_charge(false).lp,
        &one_racer().with_brancher(mip::BranchingRule::most_fractional()),
    );
    let coupled = mip::solve_model(&fixed_charge(true), &opts(true));
    let plain = mip::solve_model(&fixed_charge(true), &opts(false));
    assert!(
        (coupled.root_lp_bound - big_m.root_lp_bound).abs() < 1e-9,
        "coupled {} big-M {}",
        coupled.root_lp_bound,
        big_m.root_lp_bound
    );
    assert!(
        plain.root_lp_bound < big_m.root_lp_bound - 1.0,
        "{}",
        plain.root_lp_bound
    );
    assert_eq!(coupled.indicator_couplings, 2);
    assert_eq!(plain.indicator_couplings, 0);
    for sol in [&coupled, &plain] {
        assert_eq!(sol.status, mip::Status::Optimal);
        assert!(
            (sol.objective - big_m.objective).abs() < 1e-9,
            "{}",
            sol.objective
        );
    }
}

#[test]
fn big_m_rows_search_the_big_m_formulation() {
    // Every side of the fixed-charge model is bounded, so with big-M rows it lowers to the big-M
    // formulation's rows and nothing more: the same search, node for node and pivot for pivot.
    // Presolve is off for big-M, since a model with indicators is never presolved.
    for propagation in [false, true] {
        let opts = mip::Options {
            propagation,
            presolve: false,
            // No probing rounds and probing's own side budget: the model with indicators probes
            // and rounds differently, so the big-M model must not take them for the two searches
            // to match node for node.
            implied_strengthening: mip::ImpliedStrengthening::Off,
            probing_budget: mip::probing::ProbeBudget::default(),
            ..one_racer()
        };
        let big_m = mip::solve(
            &fixed_charge(false).lp,
            &opts
                .clone()
                .with_brancher(mip::BranchingRule::most_fractional()),
        );
        let coupled = mip::solve_model(
            &fixed_charge(true),
            &mip::Options {
                indicator_coupling: true,
                indicator_big_m_rows: true,
                ..opts
            },
        );
        assert_eq!(
            (coupled.nodes, coupled.lp_iters),
            (big_m.nodes, big_m.lp_iters),
            "propagation {propagation}"
        );
        assert_eq!(coupled.status, mip::Status::Optimal);
        assert!((coupled.objective - big_m.objective).abs() < 1e-9);
    }
}

/// `max Σ v` over `v[i] ∈ [−w_i, w_i]`, `w = (3, 5, 4)`, with `chosen[i] = 0 ⇒ v[i] = 0` and
/// the budget `2·chosen[0] + 3·chosen[1] + 2·chosen[2] ≤ 4`. The relaxation takes
/// `chosen = (0, 2/3, 1)` at 22/3, so the search branches; the optimum is 7 at `chosen = (1, 0, 1)`.
fn budgeted() -> mip::IndicatorModel {
    let w = [3.0, 5.0, 4.0];
    let mut builder = ModelBuilder::new();
    builder.sense(Sense::Maximize);
    for (i, &wi) in w.iter().enumerate() {
        builder.add_var(format!("v{i}"), 1.0, -wi, wi);
    }
    let chosen: Vec<_> = (0..w.len())
        .map(|i| builder.add_var(format!("chosen{i}"), 0.0, 0.0, 1.0))
        .collect();
    builder.add_constraint(
        "budget",
        &[(chosen[0], 2.0), (chosen[1], 3.0), (chosen[2], 2.0)],
        -INF,
        4.0,
    );
    let mut lp = builder.build().unwrap();
    lp.col_type = [vec![VarType::Continuous; 3], vec![VarType::Binary; 3]].concat();
    let indicators = (0..w.len())
        .map(|i| Indicator {
            z: 3 + i,
            active: false,
            cols: vec![i],
            vals: vec![1.0],
            lo: 0.0,
            hi: 0.0,
        })
        .collect();
    mip::IndicatorModel { lp, indicators }
}

#[test]
fn with_every_side_a_big_m_row_propagation_off_propagates_nothing() {
    // With big-M rows every side of `budgeted` is a linear row of the searched model: with
    // propagation off nothing propagates, as on the big-M formulation. With it on, the rows fix
    // `v[i]` at 0 under a branch `chosen[i] = 0`, so the zero is not for want of tightenings.
    // No root cuts, so that the search branches.
    let opts = |propagation| mip::Options {
        indicator_coupling: true,
        indicator_big_m_rows: true,
        propagation,
        root_cuts: false,
        ..one_racer()
    };
    let off = mip::solve_model(&budgeted(), &opts(false));
    let on = mip::solve_model(&budgeted(), &opts(true));
    assert_eq!(off.indicator_couplings, 6);
    assert_eq!((off.prop_root_tightenings, off.prop_tightenings), (0, 0));
    assert!(
        on.prop_root_tightenings + on.prop_tightenings > 0,
        "{} nodes",
        on.nodes
    );
    for sol in [&off, &on] {
        assert_eq!(sol.status, mip::Status::Optimal);
        assert!((sol.objective - 7.0).abs() < 1e-9, "{}", sol.objective);
    }
}

#[test]
fn coupling_on_or_off_reaches_the_same_optimum() {
    // An unbounded row gets no coupling row and the same search; a bounded one is coupled.
    for (model, want) in [(two_implications(), 6.0), (cardinality(), 9.0)] {
        for indicator_coupling in [false, true] {
            for propagation in [false, true] {
                let opts = mip::Options {
                    indicator_coupling,
                    propagation,
                    ..one_racer()
                };
                let sol = mip::solve_model(&model, &opts);
                assert_eq!(sol.status, mip::Status::Optimal);
                assert!(
                    (sol.objective - want).abs() < 1e-9,
                    "coupling {indicator_coupling} propagation {propagation}: {}",
                    sol.objective
                );
            }
        }
    }
}

/// [`cardinality`] as a modeling layer writes it: the `v[i]` are free columns, and `−w ≤ v ≤ w` are
/// rows of one column each, not bounds.
fn cardinality_bounded_by_rows() -> mip::IndicatorModel {
    let w = [3.0, 5.0, 4.0, 1.0];
    let mut model = cardinality();
    let lp = &model.lp;
    let mut builder = ModelBuilder::new();
    builder.sense(Sense::Maximize);
    let vars: Vec<_> = (0..lp.num_cols())
        .map(|j| {
            let (lo, hi) = if j < w.len() { (-INF, INF) } else { (0.0, 1.0) };
            builder.add_var(format!("c{j}"), lp.obj[j], lo, hi)
        })
        .collect();
    let count: Vec<_> = vars[w.len()..].iter().map(|&c| (c, 1.0)).collect();
    builder.add_constraint("count", &count, -INF, 2.0);
    for (i, &wi) in w.iter().enumerate() {
        builder.add_constraint(format!("cap{i}"), &[(vars[i], 1.0)], -INF, wi);
        builder.add_constraint(format!("floor{i}"), &[(vars[i], 1.0)], -wi, INF);
    }
    let mut built = builder.build().unwrap();
    built.col_type.clone_from(&lp.col_type);
    model.lp = built;
    model
}

#[test]
fn coupling_reads_the_bounds_the_rows_imply() {
    // Each `v[i]` is bounded only by its rows: its sides' `M` comes from the propagated box, so
    // all eight sides (two per equality `v[i] = 0`) are coupled, and the root bound is the one
    // the same model gives with the bounds on the columns.
    let opts = mip::Options {
        indicator_coupling: true,
        ..one_racer()
    };
    let by_rows = mip::solve_model(&cardinality_bounded_by_rows(), &opts);
    let by_columns = mip::solve_model(&cardinality(), &opts);
    assert_eq!(by_rows.indicator_couplings, 8);
    assert_eq!(by_columns.indicator_couplings, 8);
    assert!(
        (by_rows.root_lp_bound - by_columns.root_lp_bound).abs() < 1e-9,
        "rows {} columns {}",
        by_rows.root_lp_bound,
        by_columns.root_lp_bound
    );
    assert_eq!(by_rows.status, mip::Status::Optimal);
    assert!(
        (by_rows.objective - 9.0).abs() < 1e-9,
        "{}",
        by_rows.objective
    );
}

#[test]
fn hull_cuts_lift_the_fixed_charge_root_above_big_m() {
    // `y_i = 0 ⇒ Σ_j x_ij ≤ 0` over `x_ij ∈ [0, d_j]`: big-M is the aggregated row (root 14), the
    // hull adds `x_ij ≤ d_j·y_i`. Uncoupled, the root LP ignores the implications (7); the hull
    // cuts alone take the root past big-M, here to the optimum 17.
    let big_m = mip::solve(
        &fixed_charge(false).lp,
        &one_racer().with_brancher(mip::BranchingRule::most_fractional()),
    );
    let cuts = mip::Options {
        indicator_cuts: true,
        ..one_racer()
    };
    let sol = mip::solve_model(&fixed_charge(true), &cuts);
    assert!(sol.root_cuts_indicator > 0);
    assert!(
        sol.root_lp_bound < big_m.root_lp_bound - 1.0,
        "{}",
        sol.root_lp_bound
    );
    assert!(
        sol.root_cut_bound > big_m.root_lp_bound + 1e-6,
        "cut root {} big-M root {}",
        sol.root_cut_bound,
        big_m.root_lp_bound
    );
    assert_eq!(sol.status, mip::Status::Optimal);
    assert!(
        (sol.objective - big_m.objective).abs() < 1e-9,
        "{}",
        sol.objective
    );
    // Coupled as well, the root starts at big-M's and the optimum is unchanged.
    let both = mip::solve_model(
        &fixed_charge(true),
        &mip::Options {
            indicator_coupling: true,
            ..cuts
        },
    );
    assert!(both.root_cut_bound >= big_m.root_lp_bound - 1e-9);
    assert!(
        (both.objective - big_m.objective).abs() < 1e-9,
        "{}",
        both.objective
    );
}

#[test]
fn hull_cuts_reach_the_same_optimum_and_none_where_rows_are_unbounded() {
    for (model, want) in [
        (two_implications(), 6.0),
        (cardinality(), 9.0),
        (cardinality_bounded_by_rows(), 9.0),
    ] {
        for indicator_coupling in [false, true] {
            let opts = mip::Options {
                indicator_coupling,
                indicator_cuts: true,
                ..one_racer()
            };
            let sol = mip::solve_model(&model, &opts);
            assert_eq!(sol.status, mip::Status::Optimal);
            assert!(
                (sol.objective - want).abs() < 1e-9,
                "coupling {indicator_coupling}: {}",
                sol.objective
            );
        }
    }
    // Both of `two_implications`' rows grow without limit: no side has a hull to separate.
    let opts = mip::Options {
        indicator_cuts: true,
        ..one_racer()
    };
    assert_eq!(
        mip::solve_model(&two_implications(), &opts).root_cuts_indicator,
        0
    );
}
