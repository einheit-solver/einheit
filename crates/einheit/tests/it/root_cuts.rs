//! The root cut loop's correctness gate:
//!
//! 1. **Validity, exactly.** On small pure-integer models whose integer points can all be
//!    enumerated, no cut the loop leaves in the pool removes an integer-feasible point — checked in
//!    exact rational arithmetic, so no tolerance can hide a cut that shaves the optimum. Mixed
//!    models are checked on a grid of their continuous coordinates.
//! 2. **Same optimum.** `root_cuts` on proves the optimum `root_cuts` off proves, at one racer and
//!    at several, and the reported point verifies on the original model.
//! 3. **Never looser, and strictly tighter where c-MIR must fire.** The root bound after the loop
//!    is at least the root LP bound; on a knapsack whose LP point violates a c-MIR cut, it is
//!    strictly better.
//! 4. **The round cap binds.** The loop never runs more rounds than its cap.
//! 5. **The budgets bind.** The pool never carries more nonzeros than its budget, and a loop whose
//!    deadline has passed adds nothing.
//! 6. **The dyadic GMI derivation is the rational one.** For arbitrary row combinations — any
//!    multipliers give a valid identity — both derivations return the same cut, bit for bit, and
//!    the loop's pool is the same under either.
//! 7. **The dual freeze keeps the bound.** Under `Freeze::Dual` the root bound is the one the
//!    binding freeze reaches, the pool is part of the binding freeze's, and the search proves the
//!    same optimum at one racer and at several.
//! 8. **Below the root.** The loop run at a tree node, under the node's bounds, leaves only cuts
//!    that hold at every feasible point of the whole model, and its re-solves stay inside the
//!    node; the search with separation at nodes proves the same optimum at one racer and at
//!    several, separates nothing when it is off, and stops at its row budget.
//!
//! Each arm asserts its own non-vacuity (cuts really were produced, bounds really did move), so a
//! separator that silently rejects everything cannot pass by testing nothing.

#![cfg(feature = "mip")]

use einheit::lp::{
    Driver, Model, Options, PresolveMode, Sense, Status, VarType, WarmStart, reoptimize, solve,
};
use einheit::mip;
use einheit::mip::cuts::gmi::{gmi_cut, integral_rows};
use einheit::mip::cuts::{
    BaseRow, Derivation, Freeze, IncumbentKey, LoopStop, MirParams, RootCutParams, RowView,
    root_cut_loop,
};
use einheit::model::ModelBuilder;
use num_rational::BigRational;
use num_traits::Zero;

/// Tiny deterministic LCG — the batteries are reproducible bit for bit.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    /// Uniform in `lo..=hi`.
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

fn rat(f: f64) -> BigRational {
    BigRational::from_float(f).expect("finite f64")
}

/// `Σ coefs·x ≤ rhs`, exactly.
fn holds_exactly(cols: &[usize], coefs: &[f64], rhs: f64, x: &[f64]) -> bool {
    let mut acc = BigRational::zero();
    for (&j, &c) in cols.iter().zip(coefs) {
        acc += rat(c) * rat(x[j]);
    }
    acc <= rat(rhs)
}

/// Whether `x` satisfies every row of `lp`, exactly.
fn feasible_exactly(lp: &Model, x: &[f64]) -> bool {
    let mut act = vec![BigRational::zero(); lp.num_rows()];
    for (j, &v) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += rat(lp.val[k]) * rat(v);
        }
    }
    act.iter().enumerate().all(|(i, a)| {
        (!lp.row_lower[i].is_finite() || *a >= rat(lp.row_lower[i]))
            && (!lp.row_upper[i].is_finite() || *a <= rat(lp.row_upper[i]))
    })
}

/// The loop's defaults with the pool's nonzero budget lifted — for the arms that test something
/// other than that budget and need every cut the loop finds.
fn unbudgeted() -> RootCutParams<'static> {
    RootCutParams {
        pool_share: f64::INFINITY,
        ..RootCutParams::default()
    }
}

fn lp_opts() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

/// A random small MIP: `n_int` integer columns boxed in `[0, 1..=3]`, `n_cont` continuous columns
/// in `[0, 4]`, about one column in six **fixed** at a nonzero value, and 1–3 rows with integer
/// coefficients — mostly `≤` knapsack-like rows, some `≥`, some ranged, and some **equalities**
/// whose right-hand side is the activity of a random point of the box (so the model stays
/// feasible, and the right-hand side is usually nonzero). Maximizes a random integer objective.
/// Fixed variables and equality rows with a nonzero right-hand side are what a tableau row
/// aggregates on real models; a generator without them once let an invalid GMI cut through.
fn random_mip(rng: &mut Lcg, n_int: usize, n_cont: usize) -> Model {
    let n = n_int + n_cont;
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let mut anchor = Vec::with_capacity(n);
    let vars: Vec<_> = (0..n)
        .map(|j| {
            let (lo, hi) = if j < n_int {
                let hi = rng.int(1, 3) as f64;
                if rng.int(0, 5) == 0 {
                    (hi, hi)
                } else {
                    (0.0, hi)
                }
            } else if rng.int(0, 5) == 0 {
                (2.5, 2.5)
            } else {
                (0.0, 4.0)
            };
            anchor.push(if j < n_int {
                rng.int(lo as i64, hi as i64) as f64
            } else {
                lo + (hi - lo) * rng.int(0, 4) as f64 / 4.0
            });
            b.add_var(format!("x{j}"), rng.int(1, 9) as f64, lo, hi)
        })
        .collect();
    let m = rng.int(1, 3) as usize;
    for i in 0..m {
        let row: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(j, &v)| (j, v, rng.int(-2, 9) as f64))
            .filter(|&(_, _, a)| a != 0.0)
            .collect();
        if row.is_empty() {
            continue;
        }
        let at_anchor: f64 = row.iter().map(|&(j, _, a)| a * anchor[j]).sum();
        let row: Vec<_> = row.into_iter().map(|(_, v, a)| (v, a)).collect();
        let pos: f64 = row.iter().map(|&(_, a)| a.max(0.0)).sum();
        let cap = (pos * 0.4).floor() + rng.int(0, 1) as f64;
        match rng.int(0, 6) {
            0 => {
                // a ≥ row: at least a little of the negative-coefficient side
                b.add_constraint(format!("g{i}"), &row, -cap, f64::INFINITY);
            }
            1 => {
                b.add_constraint(format!("r{i}"), &row, cap.min(1.0), cap);
            }
            2 => {
                b.add_constraint(format!("e{i}"), &row, at_anchor, at_anchor);
            }
            _ => {
                b.add_constraint(format!("c{i}"), &row, f64::NEG_INFINITY, cap);
            }
        }
    }
    let mut lp = b.build().unwrap();
    for j in 0..n_int {
        lp.col_type[j] = VarType::Integer;
    }
    lp
}

/// Every point of `lp`'s box on the test grid: integer columns exhaustively, continuous ones at
/// quarter steps of their box.
fn grid(lp: &Model) -> Vec<Vec<f64>> {
    let mut points: Vec<Vec<f64>> = vec![Vec::new()];
    for j in 0..lp.num_cols() {
        let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
        let coords: Vec<f64> = if lo == hi {
            vec![lo]
        } else if lp.is_integer(j) {
            (lo as i64..=hi as i64).map(|v| v as f64).collect()
        } else {
            (0..=4)
                .map(|q| lo + (hi - lo) * f64::from(q) / 4.0)
                .collect()
        };
        points = points
            .into_iter()
            .flat_map(|p| {
                coords.iter().map(move |&c| {
                    let mut q = p.clone();
                    q.push(c);
                    q
                })
            })
            .collect();
    }
    points
}

/// Arm 1: across a battery of random models, no cut in the frozen pool removes a feasible point
/// of the grid (all integer points, exhaustively, for the pure-integer models) — for each family
/// alone and for both together, each asserting that it really produced cuts that moved bounds.
#[test]
fn no_pooled_cut_removes_a_feasible_integer_point() {
    for (cmir, gmi) in [(true, false), (false, true), (true, true)] {
        let params = RootCutParams {
            cmir,
            gmi,
            // Validity is the arm under test: let the loop keep every cut it finds.
            pool_share: f64::INFINITY,
            ..RootCutParams::default()
        };
        let mut rng = Lcg(0x999_2026);
        let (mut models_with_cuts, mut pooled, mut tightened) = (0u32, 0usize, 0u32);
        for case in 0..300 {
            let n_cont = if case % 3 == 0 { 1 } else { 0 };
            let lp = random_mip(&mut rng, 2 + (case % 4), n_cont);
            let root = solve(&lp, &lp_opts());
            if root.status != Status::Optimal {
                continue;
            }
            let run = root_cut_loop(&lp, &root, &lp_opts(), &params, None, 0.0);
            assert!(run.pool.is_frozen());
            if run.pool.is_empty() {
                continue;
            }
            models_with_cuts += 1;
            pooled += run.pool.len();
            if !gmi {
                assert_eq!(run.pool_gmi, 0);
            }
            if !cmir {
                assert_eq!(run.pool_gmi, run.pool.len() as u64);
            }
            // The pool is exactly the appended rows, in order.
            let (relax, _) = run
                .relaxation
                .as_ref()
                .expect("a pool implies a relaxation");
            assert_eq!(relax.num_rows(), lp.num_rows() + run.pool.len());
            if run.bound_after < run.bound_before - 1e-9 {
                tightened += 1;
            }
            for p in grid(&lp) {
                if !feasible_exactly(&lp, &p) {
                    continue;
                }
                for cut in run.pool.cuts() {
                    assert!(
                        holds_exactly(&cut.cols, &cut.coefs, cut.rhs, &p),
                        "c-MIR {cmir}, GMI {gmi}, case {case}: pooled cut {cut:?} removes the \
                         feasible point {p:?}"
                    );
                }
            }
        }
        // Non-vacuity: the battery really produced cuts, and they really moved bounds.
        let family = format!("c-MIR {cmir}, GMI {gmi}");
        assert!(
            models_with_cuts >= 30,
            "{family}: only {models_with_cuts} models kept a cut"
        );
        assert!(pooled >= 40, "{family}: only {pooled} cuts pooled");
        assert!(
            tightened >= 25,
            "{family}: only {tightened} models' root bounds tightened"
        );
    }
}

/// Arm 1b: single-row c-MIR with the heuristic's complementation step (the
/// `mip.cuts.cmir.flips` setting): no pooled cut removes a feasible point of the grid, and the
/// step changes what the loop pools on part of the battery, so the arm tests cuts the shipped
/// screen does not derive.
#[test]
fn the_complementation_step_pools_only_valid_cuts() {
    let params = |on: bool| RootCutParams {
        cmir: true,
        gmi: false,
        aggregation: false,
        pool_share: f64::INFINITY,
        mir: MirParams {
            cmir_flips: on,
            ..MirParams::default()
        },
        ..RootCutParams::default()
    };
    let mut rng = Lcg(0x3436_2026);
    let (mut pooled, mut differs) = (0usize, 0u32);
    for case in 0..400 {
        let n_cont = if case % 4 == 0 { 1 } else { 0 };
        let lp = random_mip(&mut rng, 2 + (case % 5), n_cont);
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        let run = root_cut_loop(&lp, &root, &lp_opts(), &params(true), None, 0.0);
        let off = root_cut_loop(&lp, &root, &lp_opts(), &params(false), None, 0.0);
        pooled += run.pool.len();
        let same = run.pool.len() == off.pool.len()
            && run
                .pool
                .cuts()
                .iter()
                .zip(off.pool.cuts())
                .all(|(p, q)| p.cols == q.cols && p.coefs == q.coefs && p.rhs == q.rhs);
        differs += u32::from(!same);
        for p in grid(&lp) {
            if !feasible_exactly(&lp, &p) {
                continue;
            }
            for cut in run.pool.cuts() {
                assert!(
                    holds_exactly(&cut.cols, &cut.coefs, cut.rhs, &p),
                    "case {case}: pooled cut {cut:?} removes the feasible point {p:?}"
                );
            }
        }
    }
    assert!(pooled >= 40, "only {pooled} cuts pooled");
    assert!(
        differs >= 5,
        "the pool differs from the shipped screen's on only {differs} models"
    );
}

/// Arm 1c: the search with the complementation step on proves the optimum the search without
/// root cuts proves, at one racer and at four.
#[test]
fn the_complementation_step_proves_the_same_optimum_at_one_and_four_racers() {
    let mut rng = Lcg(0x0034_360b);
    let models: Vec<Model> = (0..14)
        .map(|k| random_mip(&mut rng, 4 + k % 4, k % 2))
        .collect();
    let rule = || mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap();
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(
            lp,
            &mip::Options {
                workers: Some(1),
                root_cuts: false,
                ..mip::Options::default()
            }
            .with_brancher(rule()),
        );
        for (racers, repeats) in [(1, 1), (4, 3)] {
            for run in 0..repeats {
                let on = mip::solve(
                    lp,
                    &mip::Options {
                        workers: Some(racers),
                        cmir_flips: true,
                        ..mip::Options::default()
                    }
                    .with_brancher(rule()),
                );
                assert_eq!(
                    on.status, base.status,
                    "model {k}, {racers} racers, run {run}"
                );
                if base.status != mip::Status::Optimal {
                    continue;
                }
                assert!(
                    (on.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
                    "model {k}, {racers} racers, run {run}: {} against {}",
                    on.objective,
                    base.objective
                );
                assert_verifies(lp, &on.x, on.objective);
            }
        }
    }
}

/// Arm 3a: the root bound after the loop is never looser than the root LP bound (maximization:
/// never larger), across the battery.
#[test]
fn the_root_bound_never_loosens() {
    let mut rng = Lcg(0x0bad_cafe);
    for case in 0..200 {
        let lp = random_mip(&mut rng, 3 + (case % 3), case % 2);
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        let run = root_cut_loop(&lp, &root, &lp_opts(), &unbudgeted(), None, 0.0);
        let slack = 1e-9 * run.bound_before.abs().max(1.0);
        assert!(
            run.bound_after <= run.bound_before + slack,
            "case {case}: bound loosened {} → {}",
            run.bound_before,
            run.bound_after
        );
    }
}

/// max x0 + x1 + x2  s.t.  2x0 + 2x1 + 2x2 ≤ 3, binary. The LP bound is 1.5 at a point with one
/// variable at ½; c-MIR with divisor 2 yields x0 + x1 + x2 ≤ 1, closing the root to the optimum 1.
fn even_knapsack() -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let v: Vec<_> = (0..3)
        .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
        .collect();
    b.add_constraint(
        "cap",
        &[(v[0], 2.0), (v[1], 2.0), (v[2], 2.0)],
        f64::NEG_INFINITY,
        3.0,
    );
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 3];
    lp
}

/// `mip::Options::cmir_f0_max` reaches the root loop. `max x − 1000·s` over integer
/// `x ∈ [0, 5]` and continuous `s ∈ [0, 10]` with `x − s ≤ 3.99609375`: the root sits at
/// `x = 3.99609375`, so every MIR base row on it has `f0 = 1 − 2⁻⁸ ≈ 0.9961`. The continuous `s`
/// takes the `1/(1 − f0)` factor, so the limit binds (without it the cut is the plain rounding,
/// derived past any limit). At a limit of 0.99 neither c-MIR nor GMI derives a cut and the root
/// stays put; with the limit at 0.999 the c-MIR cut `x − 256·s ≤ 3` closes it.
#[test]
fn the_cmir_f0_limit_reaches_the_root_loop() {
    const RHS: f64 = 3.99609375;
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 1.0, 0.0, 5.0);
    let s = b.add_var("s", -1000.0, 0.0, 10.0);
    b.add_constraint("r", &[(x, 1.0), (s, -1.0)], f64::NEG_INFINITY, RHS);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer, VarType::Continuous];
    let opts = |cmir_f0_max: f64| mip::Options {
        workers: Some(1),
        root_cuts: true,
        cmir_f0_max,
        // Propagation, presolve and probing would round the row to the bound `x ≤ 3` before the
        // root LP, and the test reads what the cut loop does with `f0 ≈ 0.9961`.
        propagation: false,
        presolve: false,
        probing_race: false,
        ..mip::Options::default()
    };
    let shipped = mip::solve(
        &lp,
        &opts(0.99).with_brancher(mip::BranchingRule::most_fractional()),
    );
    let raised = mip::solve(
        &lp,
        &opts(0.999).with_brancher(mip::BranchingRule::most_fractional()),
    );
    for sol in [&shipped, &raised] {
        assert_eq!(sol.status, mip::Status::Optimal);
        assert!((sol.objective - 3.0).abs() < 1e-9);
        assert!(
            (sol.root_lp_bound - RHS).abs() < 1e-9,
            "{}",
            sol.root_lp_bound
        );
    }
    assert_eq!(shipped.root_cuts, 0, "f0 ≈ 0.9961 is past the limit");
    assert!((shipped.root_cut_bound - RHS).abs() < 1e-9);
    assert!(raised.root_cuts >= 1);
    assert!(
        (raised.root_cut_bound - 3.0).abs() < 1e-9,
        "the raised limit's cut closes the root, got {}",
        raised.root_cut_bound
    );
}

/// Arm 3b: where c-MIR must fire, the root bound strictly tightens — and here all the way to the
/// optimum, so the tree is a single node.
#[test]
fn cmir_closes_the_even_knapsack_at_the_root() {
    let lp = even_knapsack();
    let off = mip::solve(
        &lp,
        &mip::Options {
            workers: Some(1),
            // Presolve off: it tightens the knapsack's coefficients itself, and the test reads
            // what the cut loop does to the original row.
            presolve: false,
            // Symmetry handling off: the three columns are interchangeable, and its fixings
            // close the root LP at the optimum before the cut loop runs.
            symmetry: false,
            root_cuts: false,
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    let on = mip::solve(
        &lp,
        &mip::Options {
            workers: Some(1),
            root_cuts: true,
            presolve: false,
            symmetry: false,
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::most_fractional()),
    );
    assert_eq!(off.status, mip::Status::Optimal);
    assert_eq!(on.status, mip::Status::Optimal);
    assert!((off.objective - 1.0).abs() < 1e-9 && (on.objective - 1.0).abs() < 1e-9);
    assert!(
        (on.root_lp_bound - 1.5).abs() < 1e-9,
        "{}",
        on.root_lp_bound
    );
    assert!(
        (on.root_cut_bound - 1.0).abs() < 1e-9,
        "the cut loop left the root at {}",
        on.root_cut_bound
    );
    assert!(on.root_cuts >= 1 && on.root_cut_rounds >= 1);
    assert_eq!(on.nodes, 1, "a root closed by the cut needs no branching");
    // Off, nothing ran and the two bounds agree.
    assert_eq!((off.root_cut_rounds, off.root_cuts), (0, 0));
    assert_eq!(off.root_lp_bound, off.root_cut_bound);
    // c-MIR alone closes it: the divisor-2 cut on the capacity row is the whole story.
    let root = solve(&lp, &lp_opts());
    let cmir_only = RootCutParams {
        gmi: false,
        ..unbudgeted()
    };
    let run = root_cut_loop(&lp, &root, &lp_opts(), &cmir_only, None, 0.0);
    assert!(
        (run.bound_after - 1.0).abs() < 1e-9,
        "c-MIR alone left the root at {}",
        run.bound_after
    );
    assert_eq!(run.pool_gmi, 0);
}

/// max 2x + y  s.t.  2x + 2y ≤ 3,  −2x + 2y ≤ 1,  x, y ∈ {0, 1, 2}. The LP optimum is fractional
/// in both columns; the GMI cut from the tableau alone must tighten the root bound.
#[test]
fn gmi_alone_tightens_a_general_integer_root() {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 2.0, 0.0, 2.0);
    let y = b.add_var("y", 1.0, 0.0, 2.0);
    b.add_constraint("a", &[(x, 2.0), (y, 2.0)], f64::NEG_INFINITY, 3.0);
    b.add_constraint("b", &[(x, -2.0), (y, 2.0)], f64::NEG_INFINITY, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];
    let root = solve(&lp, &lp_opts());
    assert_eq!(root.status, Status::Optimal);
    let gmi_only = RootCutParams {
        cmir: false,
        ..unbudgeted()
    };
    let run = root_cut_loop(&lp, &root, &lp_opts(), &gmi_only, None, 0.0);
    assert!(run.pool_gmi >= 1, "no GMI cut kept");
    assert!(
        run.bound_after < run.bound_before - 1e-6,
        "GMI left the root at {} (LP {})",
        run.bound_after,
        run.bound_before
    );
    // The integer optimum (x, y) = (1, 0) scores 2; no cut may take the bound below it.
    assert!(
        run.bound_after >= 2.0 - 1e-9,
        "bound {} below the optimum",
        run.bound_after
    );
}

/// `gmi_rounds` caps the rounds GMI separates in: at 0 the loop keeps no GMI cut and leaves the
/// root where the LP had it, at 1 the first round's GMI cut tightens it as an uncapped loop does.
#[test]
fn gmi_separates_in_its_first_rounds_only() {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let x = b.add_var("x", 2.0, 0.0, 2.0);
    let y = b.add_var("y", 1.0, 0.0, 2.0);
    b.add_constraint("a", &[(x, 2.0), (y, 2.0)], f64::NEG_INFINITY, 3.0);
    b.add_constraint("b", &[(x, -2.0), (y, 2.0)], f64::NEG_INFINITY, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];
    let root = solve(&lp, &lp_opts());
    let gmi_for = |rounds: u32| RootCutParams {
        cmir: false,
        gmi_rounds: rounds,
        ..unbudgeted()
    };
    let none = root_cut_loop(&lp, &root, &lp_opts(), &gmi_for(0), None, 0.0);
    assert_eq!(none.pool_gmi, 0);
    assert_eq!(none.bound_after, none.bound_before);
    let first = root_cut_loop(&lp, &root, &lp_opts(), &gmi_for(1), None, 0.0);
    assert!(first.pool_gmi >= 1, "the first round kept no GMI cut");
    assert!(first.bound_after < first.bound_before - 1e-6);
}

/// A correlated 0-1 knapsack with `m` rows at half the row weight: a weak LP bound, so the proof
/// branches and several racers really share work.
fn correlated_knapsack(n: usize, m: usize, seed: u64) -> Model {
    let mut rng = Lcg(seed);
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let w: Vec<Vec<f64>> = (0..m)
        .map(|_| (0..n).map(|_| rng.int(3, 99) as f64).collect())
        .collect();
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), w[0][j] + 10.0, 0.0, 1.0))
        .collect();
    for (i, wi) in w.iter().enumerate() {
        let row: Vec<_> = vars.iter().zip(wi).map(|(&v, &c)| (v, c)).collect();
        let cap = (row.iter().map(|(_, w)| w).sum::<f64>() / 2.0).floor();
        b.add_constraint(format!("cap{i}"), &row, f64::NEG_INFINITY, cap);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

/// Capacitated lot sizing: `items` items over `periods` periods, a production, a setup binary
/// and an inventory column per item and period, a balance equality per item and period, a
/// big-M row linking production to its setup, and a capacity row per period; minimizing setup
/// and holding costs. Its root cuts are rows propagation tightens boxes with.
fn lot_sizing(items: usize, periods: usize, seed: u64) -> Model {
    let mut rng = Lcg(seed);
    let mut b = ModelBuilder::new();
    b.sense(Sense::Minimize);
    let demand: Vec<Vec<f64>> = (0..items)
        .map(|_| (0..periods).map(|_| rng.int(0, 20) as f64).collect())
        .collect();
    let total: f64 = demand.iter().flatten().sum();
    let cap = (1.4 * total / periods as f64).ceil();
    let mut x = vec![vec![]; items];
    let mut y = vec![vec![]; items];
    let mut inv = vec![vec![]; items];
    for i in 0..items {
        for t in 0..periods {
            let rest: f64 = demand[i][t..].iter().sum();
            x[i].push(b.add_var(format!("x{i}_{t}"), 0.0, 0.0, rest.min(cap)));
            y[i].push(b.add_var(format!("y{i}_{t}"), rng.int(30, 90) as f64, 0.0, 1.0));
            inv[i].push(b.add_var(format!("s{i}_{t}"), rng.int(1, 3) as f64, 0.0, total));
        }
    }
    for i in 0..items {
        for t in 0..periods {
            let mut row = vec![(x[i][t], 1.0), (inv[i][t], -1.0)];
            if t > 0 {
                row.push((inv[i][t - 1], 1.0));
            }
            b.add_constraint(format!("bal{i}_{t}"), &row, demand[i][t], demand[i][t]);
            let rest: f64 = demand[i][t..].iter().sum();
            b.add_constraint(
                format!("link{i}_{t}"),
                &[(x[i][t], 1.0), (y[i][t], -rest.min(cap))],
                f64::NEG_INFINITY,
                0.0,
            );
        }
    }
    for t in 0..periods {
        let row: Vec<_> = x.iter().map(|xi| (xi[t], 1.0)).collect();
        b.add_constraint(format!("cap{t}"), &row, f64::NEG_INFINITY, cap);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = (0..items * periods * 3)
        .map(|j| {
            if j % 3 == 1 {
                VarType::Binary
            } else {
                VarType::Continuous
            }
        })
        .collect();
    lp
}

/// Cutting stock in its assignment form: `rolls` identical rolls of width `stock`, a binary per
/// roll and an integer count per roll and width, a knapsack row per roll and an equality per
/// width, minimizing the rolls used. The rolls are interchangeable and the LP bound is the total
/// width over the roll width. Under the default branching rule the first round of a cut loop at
/// its nodes raises no bound, so the loop ends there and adds no row.
fn cutting_stock(stock: f64, widths: &[f64], demands: &[f64], rolls: usize) -> Model {
    let mut b = ModelBuilder::new();
    let used: Vec<_> = (0..rolls)
        .map(|r| b.add_var(format!("y{r}"), 1.0, 0.0, 1.0))
        .collect();
    let mut kinds = vec![VarType::Binary; rolls];
    let cut: Vec<Vec<_>> = (0..rolls)
        .map(|r| {
            widths
                .iter()
                .enumerate()
                .map(|(i, &w)| b.add_var(format!("x{r}_{i}"), 0.0, 0.0, (stock / w).floor()))
                .collect()
        })
        .collect();
    kinds.extend(std::iter::repeat_n(VarType::Integer, rolls * widths.len()));
    for r in 0..rolls {
        let mut row: Vec<_> = cut[r].iter().zip(widths).map(|(&v, &w)| (v, w)).collect();
        row.push((used[r], -stock));
        b.add_constraint(format!("roll{r}"), &row, f64::NEG_INFINITY, 0.0);
    }
    for (i, &d) in demands.iter().enumerate() {
        let row: Vec<_> = (0..rolls).map(|r| (cut[r][i], 1.0)).collect();
        b.add_constraint(format!("w{i}"), &row, d, d);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = kinds;
    lp
}

/// Bin packing in its assignment form: `bins` identical bins of capacity `cap`, a binary per bin
/// and a binary per item and bin, a capacity row per bin and an assignment equality per item,
/// minimizing the bins used. Its root LP's bound is the total weight over the capacity, and the
/// first round of cuts at the root leaves it there on most draws.
fn bin_packing(weights: &[f64], cap: f64, bins: usize) -> Model {
    let mut b = ModelBuilder::new();
    let used: Vec<_> = (0..bins)
        .map(|r| b.add_var(format!("y{r}"), 1.0, 0.0, 1.0))
        .collect();
    let put: Vec<Vec<_>> = (0..bins)
        .map(|r| {
            (0..weights.len())
                .map(|i| b.add_var(format!("x{r}_{i}"), 0.0, 0.0, 1.0))
                .collect()
        })
        .collect();
    for (r, row_vars) in put.iter().enumerate() {
        let mut row: Vec<_> = row_vars
            .iter()
            .zip(weights)
            .map(|(&v, &w)| (v, w))
            .collect();
        row.push((used[r], -cap));
        b.add_constraint(format!("bin{r}"), &row, f64::NEG_INFINITY, 0.0);
    }
    for i in 0..weights.len() {
        let row: Vec<_> = put.iter().map(|p| (p[i], 1.0)).collect();
        b.add_constraint(format!("item{i}"), &row, 1.0, 1.0);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; bins * (weights.len() + 1)];
    lp
}

/// `x` is integral, inside every bound and row of the ORIGINAL model, and scores `objective`.
fn assert_verifies(lp: &Model, x: &[f64], objective: f64) {
    assert_eq!(x.len(), lp.num_cols());
    for (j, &v) in x.iter().enumerate() {
        if lp.is_integer(j) {
            assert_eq!(v, v.round(), "x[{j}] = {v} not integral");
        }
        assert!(v >= lp.col_lower[j] - 1e-9 && v <= lp.col_upper[j] + 1e-9);
    }
    let mut act = vec![0.0; lp.num_rows()];
    for (j, &v) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * v;
        }
    }
    for (i, &a) in act.iter().enumerate() {
        assert!(a <= lp.row_upper[i] + 1e-6 && a >= lp.row_lower[i] - 1e-6);
    }
    let obj: f64 = lp.obj.iter().zip(x).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset;
    assert!(
        (obj - objective).abs() < 1e-6,
        "scores {obj}, reported {objective}"
    );
}

/// Arm 2: the same proven optimum with the loop on as off — at one racer, and repeatedly at four
/// (a race is only as correct as its worst run) — on models where the loop keeps cuts.
#[test]
fn root_cuts_prove_the_same_optimum_at_one_and_four_racers() {
    let mut fired = 0u32;
    let mut models: Vec<Model> = (1..=3).map(|s| correlated_knapsack(24, 2, s)).collect();
    let mut rng = Lcg(0x5a3e);
    models.extend((0..12).map(|k| random_mip(&mut rng, 4 + k % 3, k % 2)));
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(
            lp,
            &mip::Options {
                workers: Some(1),
                ..mip::Options::default()
            }
            .with_brancher(
                mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
            ),
        );
        if base.status != mip::Status::Optimal {
            assert_eq!(base.status, mip::Status::Infeasible, "model {k}");
        }
        for (racers, repeats) in [(1, 1), (4, 3)] {
            for run in 0..repeats {
                let on = mip::solve(
                    lp,
                    &mip::Options {
                        workers: Some(racers),
                        root_cuts: true,
                        ..mip::Options::default()
                    }
                    .with_brancher(
                        mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap(),
                    ),
                );
                assert_eq!(
                    on.status, base.status,
                    "model {k}, {racers} racers, run {run}"
                );
                if base.status != mip::Status::Optimal {
                    continue;
                }
                assert!(
                    (on.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
                    "model {k}, {racers} racers, run {run}: {} with cuts against {} without",
                    on.objective,
                    base.objective
                );
                assert_verifies(lp, &on.x, on.objective);
                if on.root_cuts > 0 {
                    fired += 1;
                }
            }
        }
    }
    assert!(fired >= 12, "the loop kept cuts on only {fired} solves");
}

/// The gap-share stop reads the incumbent after every round: with an incumbent far from the bound
/// no round closes twice the gap, so a loop that runs on without a tail-off stops after its first
/// round; without an incumbent (`+inf`) the tail-off rules, and the loop runs as it would.
#[test]
fn the_gap_share_stop_reads_the_incumbent() {
    let mut rng = Lcg(0x2856);
    let mut long = 0u32;
    fn far() -> f64 {
        1e12
    }
    fn none() -> f64 {
        f64::INFINITY
    }
    for case in 0..400 {
        let lp = random_mip(&mut rng, 3 + (case % 3), 0);
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        let open = RootCutParams {
            tailoff: 0.0,
            ..unbudgeted()
        };
        let free = root_cut_loop(&lp, &root, &lp_opts(), &open, None, 0.0);
        if free.rounds < 2 {
            continue;
        }
        long += 1;
        let with = |incumbent: &'static (dyn Fn() -> f64 + Sync)| RootCutParams {
            gap_share: 2.0,
            incumbent: Some(IncumbentKey(incumbent)),
            ..open
        };
        let gapped = root_cut_loop(&lp, &root, &lp_opts(), &with(&far), None, 0.0);
        assert_eq!(
            gapped.rounds, 1,
            "case {case}: the gap stop let the loop run on"
        );
        let without = root_cut_loop(&lp, &root, &lp_opts(), &with(&none), None, 0.0);
        assert_eq!(
            without.rounds, free.rounds,
            "case {case}: with no incumbent the tail-off should rule"
        );
    }
    assert!(long >= 10, "only {long} loops ran past one round");
}

/// Arm 4: the loop never exceeds its round cap — and the cap is not vacuous: with a cap of one,
/// every model on which cuts fire stops at exactly one round.
#[test]
fn the_round_cap_binds() {
    let mut rng = Lcg(0xcab);
    let mut at_cap = 0u32;
    for case in 0..150 {
        let lp = random_mip(&mut rng, 3 + (case % 3), 0);
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        for cap in [1u32, 2] {
            let params = RootCutParams {
                max_rounds: cap,
                tailoff: 0.0, // never stop on the bound, so only the cap (or an empty round) ends it
                ..unbudgeted()
            };
            let run = root_cut_loop(&lp, &root, &lp_opts(), &params, None, 0.0);
            assert!(
                run.rounds <= cap,
                "case {case}: {} rounds at cap {cap}",
                run.rounds
            );
            if cap == 1 && run.rounds == 1 {
                at_cap += 1;
            }
        }
    }
    assert!(at_cap >= 20, "the cap of one bound on only {at_cap} models");
}

/// Arm 5a: the pool never carries more nonzeros than `pool_share` × the model's — and the
/// budget is not vacuous: on the same models without it, some pools are larger, and some loops
/// stop because the budget is spent. The arm sets a half share itself: the small random models
/// rarely fill the default's whole model's worth, and it is the mechanism under test here.
#[test]
fn the_pool_nonzero_budget_binds() {
    let mut rng = Lcg(0x0b0d9e7);
    let (mut over_without, mut stopped_full) = (0u32, 0u32);
    let half = RootCutParams {
        pool_share: 0.5,
        ..RootCutParams::default()
    };
    for case in 0..200 {
        let lp = random_mip(&mut rng, 3 + (case % 3), case % 2);
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        let budget = half.pool_share * lp.nnz() as f64;
        let run = root_cut_loop(&lp, &root, &lp_opts(), &half, None, 0.0);
        let nnz: usize = run.pool.cuts().iter().map(|c| c.cols.len()).sum();
        assert!(
            nnz as f64 <= budget,
            "case {case}: pool {nnz} nonzeros over the budget {budget}"
        );
        if run.stop == LoopStop::PoolFull {
            stopped_full += 1;
        }
        let free = root_cut_loop(&lp, &root, &lp_opts(), &unbudgeted(), None, 0.0);
        let free_nnz: usize = free.pool.cuts().iter().map(|c| c.cols.len()).sum();
        if free_nnz as f64 > budget {
            over_without += 1;
        }
    }
    assert!(
        over_without >= 10,
        "the budget would bind on only {over_without} models"
    );
    assert!(
        stopped_full >= 10,
        "the budget ended only {stopped_full} loops"
    );
}

/// Arm 5b: a loop whose deadline has already passed adds nothing and says why.
#[test]
fn a_spent_deadline_adds_nothing() {
    let lp = even_knapsack();
    let root = solve(&lp, &lp_opts());
    let run = root_cut_loop(
        &lp,
        &root,
        &lp_opts(),
        &RootCutParams::default(),
        Some(std::time::Instant::now()),
        0.0,
    );
    assert_eq!(run.stop, LoopStop::Time);
    assert_eq!(run.rounds, 0);
    assert!(run.pool.is_empty() && run.relaxation.is_none());
    // The same loop with time closes the knapsack: the deadline, not the model, stopped it.
    let free = root_cut_loop(&lp, &root, &lp_opts(), &RootCutParams::default(), None, 0.0);
    assert!(free.rounds >= 1);
}

/// Arm 6a: for arbitrary multipliers over random models and points, the dyadic GMI derivation
/// returns exactly what the rational one returns — the same cut bit for bit, or no cut from both.
#[test]
fn the_dyadic_gmi_derivation_is_the_rational_one() {
    let mut rng = Lcg(0xd1ad1c);
    let params = MirParams::default();
    let (mut cuts, mut agreed_none) = (0u32, 0u32);
    for case in 0..600 {
        let lp = random_mip(&mut rng, 2 + (case % 4), case % 3 % 2);
        let (n, m) = (lp.num_cols(), lp.num_rows());
        if m == 0 {
            continue;
        }
        let rows = RowView::new(&lp);
        let row_integral = integral_rows(&lp, &rows);
        // A point inside the box, fractional in most coordinates, and its row activities.
        let x: Vec<f64> = (0..n)
            .map(|j| {
                let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
                (lo + (hi - lo) * rng.int(0, 16) as f64 / 16.0 + 0.03).min(hi)
            })
            .collect();
        let s_star: Vec<f64> = (0..m)
            .map(|i| {
                let (cols, vals) = rows.row(i);
                cols.iter().zip(vals).map(|(&j, &a)| a * x[j]).sum()
            })
            .collect();
        // Multipliers with awkward f64 values: thirds, tenths, tiny and large magnitudes.
        let mut lambda: Vec<(usize, f64)> = Vec::new();
        for i in 0..m {
            if rng.int(0, 3) == 0 {
                continue;
            }
            let v = match rng.int(0, 4) {
                0 => rng.int(-9, 9) as f64 / 3.0,
                1 => rng.int(-99, 99) as f64 / 10.0,
                2 => rng.int(1, 9) as f64 * 1e-13,
                3 => rng.int(-5, 5) as f64 * 1e5 + 0.1,
                _ => 1.0 / (1.0 + rng.int(1, 7) as f64),
            };
            lambda.push((i, v));
        }
        let dyadic = gmi_cut(
            &lp,
            &rows,
            &lambda,
            &x,
            &s_star,
            &row_integral,
            1e-9,
            &params,
        );
        let rational =
            BaseRow::from_combination(&lp, &rows, &lambda, &x, &s_star, &row_integral, 1e-9)
                .and_then(|b| {
                    b.mir_cut_with_rows_rational(&lp, Some(&rows), &params, params.gmi_band(), 1.0)
                });
        assert_eq!(dyadic, rational, "case {case}: λ {lambda:?}");
        if dyadic.is_some() {
            cuts += 1;
        } else {
            agreed_none += 1;
        }
    }
    assert!(cuts >= 100, "only {cuts} combinations produced a cut");
    assert!(
        agreed_none >= 20,
        "only {agreed_none} combinations produced none"
    );
}

/// Arm 6c: the c-MIR derivation on shifted integers returns exactly what the rational reference
/// returns — the same cut bit for bit, or no cut from both — for row combinations (with logicals)
/// and single rows, at divisors that are integers, fractions, coefficients of the row and their
/// halvings, inside the band and past its upper limit.
#[test]
fn the_dyadic_cmir_derivation_is_the_rational_one() {
    let mut rng = Lcg(0xc31a_2999);
    let params = MirParams::default();
    let mut past = params.cmir_band();
    past.hi = 0.6; // more f0 past the upper limit, where only the rounding cut is derived
    let (mut cuts, mut agreed_none, mut with_logicals) = (0u32, 0u32, 0u32);
    for case in 0..600 {
        let lp = random_mip(&mut rng, 2 + (case % 4), case % 3 % 2);
        let (n, m) = (lp.num_cols(), lp.num_rows());
        if m == 0 {
            continue;
        }
        let rows = RowView::new(&lp);
        let row_integral = integral_rows(&lp, &rows);
        let x: Vec<f64> = (0..n)
            .map(|j| {
                let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
                (lo + (hi - lo) * rng.int(0, 16) as f64 / 16.0 + 0.03).min(hi)
            })
            .collect();
        let s_star: Vec<f64> = (0..m)
            .map(|i| {
                let (cols, vals) = rows.row(i);
                cols.iter().zip(vals).map(|(&j, &a)| a * x[j]).sum()
            })
            .collect();
        let mut lambda: Vec<(usize, f64)> = Vec::new();
        for i in 0..m {
            if rng.int(0, 3) == 0 {
                continue;
            }
            let v = match rng.int(0, 3) {
                0 => rng.int(-9, 9) as f64 / 3.0,
                1 => rng.int(-99, 99) as f64 / 10.0,
                2 => 1.0,
                _ => 1.0 / (1.0 + rng.int(1, 7) as f64),
            };
            lambda.push((i, v));
        }
        let Some(base) =
            BaseRow::from_combination(&lp, &rows, &lambda, &x, &s_star, &row_integral, 1e-9)
        else {
            continue;
        };
        // A single row too, through the original-row constructor.
        let (cols, vals) = rows.row(case % m);
        let single = lp.row_upper[case % m]
            .is_finite()
            .then(|| BaseRow::from_le_row(&lp, cols, vals, lp.row_upper[case % m], &x))
            .flatten();
        let deltas = [
            1.0,
            2.0,
            0.5,
            3.0,
            1.0 / 3.0,
            0.75,
            rng.int(1, 9) as f64 / 4.0,
            (rng.int(1, 99) as f64) * 0.1,
            3950.0,
        ];
        for delta in deltas {
            for band in [params.cmir_band(), past] {
                for (b, r) in [(Some(&base), Some(&rows)), (single.as_ref(), None)] {
                    let Some(b) = b else { continue };
                    let dyadic = b.mir_cut_with_rows(&lp, r, &params, band, delta);
                    let rational = b.mir_cut_with_rows_rational(&lp, r, &params, band, delta);
                    assert_eq!(dyadic, rational, "case {case}: δ {delta}, λ {lambda:?}");
                    if dyadic.is_some() {
                        cuts += 1;
                        with_logicals += u32::from(r.is_some());
                    } else {
                        agreed_none += 1;
                    }
                }
            }
        }
    }
    assert!(cuts >= 300, "only {cuts} derivations produced a cut");
    assert!(
        with_logicals >= 100,
        "only {with_logicals} from a combination"
    );
    assert!(agreed_none >= 100, "only {agreed_none} produced none");
}

/// Arm 6b: the loop's pool is the same, cut for cut and bit for bit, under either derivation.
#[test]
fn the_loop_pool_is_the_same_under_either_derivation() {
    let mut rng = Lcg(0x5eed_2639);
    let mut pooled = 0usize;
    for case in 0..150 {
        let lp = random_mip(&mut rng, 3 + (case % 3), case % 2);
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        let run = |derivation| {
            let params = RootCutParams {
                derivation,
                ..unbudgeted()
            };
            root_cut_loop(&lp, &root, &lp_opts(), &params, None, 0.0)
        };
        let (d, r) = (run(Derivation::Dyadic), run(Derivation::Rational));
        assert_eq!(d.pool.cuts(), r.pool.cuts(), "case {case}");
        assert_eq!(
            d.bound_after.to_bits(),
            r.bound_after.to_bits(),
            "case {case}"
        );
        pooled += d.pool.len();
    }
    assert!(pooled >= 50, "only {pooled} cuts pooled");
}

/// Arm 5c: slack cuts retire every round, so the pool is exactly the cuts binding at the final
/// root — every pooled cut's logical is nonbasic in the final basis — and the retirement is not
/// vacuous: without it (the loop's cuts before any retirement are `separated`), some loops keep
/// fewer cuts than they accepted.
#[test]
fn the_pool_holds_only_cuts_binding_at_the_final_root() {
    let mut rng = Lcg(0x5_1ac4);
    let (mut retired, mut checked) = (0u64, 0u32);
    for case in 0..200 {
        let lp = random_mip(&mut rng, 3 + (case % 3), case % 2);
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        let run = root_cut_loop(&lp, &root, &lp_opts(), &unbudgeted(), None, 0.0);
        let Some((relax, sol)) = &run.relaxation else {
            continue;
        };
        let (n, m) = (lp.num_cols(), lp.num_rows());
        assert_eq!(relax.num_rows(), m + run.pool.len());
        for r in 0..run.pool.len() {
            assert_ne!(
                sol.var_status[n + m + r],
                einheit::lp::solution::BasisStatus::Basic,
                "case {case}: pooled cut {r} is slack at the final root"
            );
        }
        retired += run.separated - run.pool.len() as u64;
        checked += 1;
    }
    assert!(checked >= 30, "only {checked} loops kept cuts");
    assert!(
        retired >= 20,
        "only {retired} cuts retired over the battery"
    );
}

/// Arm 7a: across a battery of random models, the dual freeze keeps the root bound the binding
/// freeze reaches, and keeps only cuts of the binding freeze's pool. The two loops run the same
/// rounds; only the freeze differs. Non-vacuity: some models retire a cut, and some retire every
/// cut, which leaves the tree the model as it was.
#[test]
fn the_dual_freeze_keeps_the_root_bound() {
    let dual = RootCutParams {
        freeze: Freeze::Dual,
        ..unbudgeted()
    };
    let mut models: Vec<Model> = (1..=6).map(|s| correlated_knapsack(16, 2, s)).collect();
    let mut rng = Lcg(0x2794);
    models.extend((0..400).map(|k| random_mip(&mut rng, 2 + k % 4, k % 2)));
    let (mut with_cuts, mut retired_some, mut retired_all) = (0u32, 0u32, 0u32);
    for (k, lp) in models.iter().enumerate() {
        let root = solve(lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        let binding = root_cut_loop(lp, &root, &lp_opts(), &unbudgeted(), None, 0.0);
        let thinned = root_cut_loop(lp, &root, &lp_opts(), &dual, None, 0.0);
        assert_eq!(binding.retired_dual_free, 0, "model {k}");
        if binding.pool.is_empty() {
            assert_eq!(thinned.retired_dual_free, 0, "model {k}");
            continue;
        }
        with_cuts += 1;
        let slack = 1e-7 * binding.bound_after.abs().max(1.0);
        assert!(
            (thinned.bound_after - binding.bound_after).abs() <= slack,
            "model {k}: the dual freeze's bound {} against the binding freeze's {}",
            thinned.bound_after,
            binding.bound_after
        );
        for cut in thinned.pool.cuts() {
            assert!(
                binding.pool.cuts().contains(cut),
                "model {k}: the dual freeze kept {cut:?}, which the binding freeze did not"
            );
        }
        assert!(
            thinned.pool.len() + thinned.retired_dual_free as usize <= binding.pool.len(),
            "model {k}"
        );
        match &thinned.relaxation {
            Some((relax, sol)) => {
                assert_eq!(relax.num_rows(), lp.num_rows() + thinned.pool.len());
                assert_eq!(sol.status, Status::Optimal);
            }
            None => assert!(thinned.pool.is_empty(), "model {k}"),
        }
        if thinned.retired_dual_free > 0 {
            retired_some += 1;
            if thinned.pool.is_empty() {
                retired_all += 1;
            }
        }
    }
    assert!(with_cuts >= 30, "only {with_cuts} models kept a cut");
    assert!(
        retired_some >= 5,
        "the dual freeze retired a cut on only {retired_some} models"
    );
    assert!(
        retired_all >= 1,
        "the dual freeze never retired a whole pool ({retired_some} models retired some)"
    );
}

/// Arm 7b: the same proven optimum under the dual freeze as under the binding freeze, at one racer
/// and repeatedly at four, on models whose root cut loop retires cuts under it. The search runs
/// with presolve, coefficient strengthening, root propagation, probing and aggregation off, so its
/// root cut loop runs on the model as generated with the loop's own defaults, and arm 7a's battery
/// picks the models.
#[test]
fn the_dual_freeze_proves_the_same_optimum_at_one_and_four_racers() {
    let rule = || mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap();
    let opts = |racers, freeze| mip::Options {
        workers: Some(racers),
        presolve: false,
        coefficient_strengthening: false,
        propagation: false,
        probing_race: false,
        aggregation_cuts: false,
        root_cut_freeze: freeze,
        ..mip::Options::default()
    };
    let dual = RootCutParams {
        freeze: Freeze::Dual,
        ..unbudgeted()
    };
    let mut rng = Lcg(0x2794);
    let battery: Vec<Model> = (1..=6)
        .map(|s| correlated_knapsack(16, 2, s))
        .chain((0..400).map(|k| random_mip(&mut rng, 2 + k % 4, k % 2)))
        .collect();
    // Retirements are counted on the one-racer solves only: a four-racer search's tree varies
    // from run to run, so whether its root retired a cut is not repeatable, and a bar over those
    // solves flakes. The four-racer solves still have to prove the same optimum.
    let (mut models, mut retired) = (0u32, 0u32);
    for (k, lp) in battery.into_iter().enumerate() {
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal
            || root_cut_loop(&lp, &root, &lp_opts(), &dual, None, 0.0).retired_dual_free == 0
        {
            continue;
        }
        models += 1;
        let base = mip::solve(&lp, &opts(1, Freeze::Binding).with_brancher(rule()));
        if base.status != mip::Status::Optimal {
            assert_eq!(base.status, mip::Status::Infeasible, "model {k}");
        }
        for (racers, repeats) in [(1, 1), (4, 3)] {
            for run in 0..repeats {
                let got = mip::solve(&lp, &opts(racers, Freeze::Dual).with_brancher(rule()));
                assert_eq!(
                    got.status, base.status,
                    "model {k}, {racers} racers, run {run}"
                );
                if base.status != mip::Status::Optimal {
                    continue;
                }
                assert!(
                    (got.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
                    "model {k}, {racers} racers, run {run}: {} under the dual freeze against {}",
                    got.objective,
                    base.objective
                );
                assert_verifies(&lp, &got.x, got.objective);
                if racers == 1 && got.root_cuts_dual_free > 0 {
                    retired += 1;
                }
            }
        }
    }
    assert!(
        models >= 4,
        "the dual freeze retired cuts on only {models} models"
    );
    // Three of the battery's five models retire a cut at the one-racer search's root.
    assert!(
        retired >= 3,
        "the search retired cuts on only {retired} one-racer solves of {models} models"
    );
}

/// The two children of `lp`'s root on its first fractional integer column, each as the column's
/// bounds and the child's optimal LP solution; a child whose LP is not optimal is left out.
fn children(
    lp: &Model,
    root: &einheit::lp::Solution,
) -> Vec<((usize, f64, f64), einheit::lp::Solution)> {
    let Some(j) = (0..lp.num_cols())
        .find(|&j| lp.is_integer(j) && (root.x[j] - root.x[j].round()).abs() > 1e-6)
    else {
        return Vec::new();
    };
    [
        (j, lp.col_lower[j], root.x[j].floor()),
        (j, root.x[j].ceil(), lp.col_upper[j]),
    ]
    .into_iter()
    .filter_map(|bounds| {
        let warm = WarmStart {
            basis: &root.var_status,
            bound_changes: &[bounds],
        };
        let node = reoptimize(lp, &warm, &lp_opts());
        (node.status == Status::Optimal).then_some((bounds, node))
    })
    .collect()
}

/// Arm 8a: the loop at a tree node, for each family alone and for both together. A cut it pools
/// holds at every feasible point of the whole model's grid, the points outside the node's box
/// among them, a GMI cut from the node's basis included: the tableau row is an identity and the
/// variables are complemented at the model's bounds. The loop's re-solves stay in the node's box
/// and never loosen the node's bound. The battery can tell a cut derived over the node's bounds
/// from one derived over the model's: the same loop on the model with the node's bounds written
/// into it pools cuts that remove feasible points outside the box.
#[test]
fn a_cut_separated_at_a_node_holds_outside_the_node() {
    for (cmir, gmi) in [(true, false), (false, true), (true, true)] {
        node_cuts_hold_outside_the_node(cmir, gmi);
    }
}

fn node_cuts_hold_outside_the_node(cmir: bool, gmi: bool) {
    let family = format!("c-MIR {cmir}, GMI {gmi}");
    let params = RootCutParams {
        cmir,
        gmi,
        ..unbudgeted()
    };
    let mut rng = Lcg(0x3408_2026);
    let (mut nodes_with_cuts, mut pooled, mut raised, mut outside) = (0u32, 0usize, 0u32, 0u64);
    let mut local_cuts_refused = 0u32;
    for case in 0..400 {
        let n_cont = if case % 3 == 0 { 1 } else { 0 };
        let lp = random_mip(&mut rng, 2 + (case % 4), n_cont);
        let root = solve(&lp, &lp_opts());
        if root.status != Status::Optimal {
            continue;
        }
        let feasible: Vec<Vec<f64>> = grid(&lp)
            .into_iter()
            .filter(|p| feasible_exactly(&lp, p))
            .collect();
        for ((j, lo, hi), node) in children(&lp, &root) {
            let bounds = [(j, lo, hi)];
            let at_node = RootCutParams {
                node_bounds: &bounds,
                ..params
            };
            let run = root_cut_loop(&lp, &node, &lp_opts(), &at_node, None, 0.0);
            // The loop on the model with the node's bounds written in: what a separator that
            // read the node's bounds would derive.
            let mut boxed = lp.clone();
            boxed.col_lower[j] = lo;
            boxed.col_upper[j] = hi;
            let local = root_cut_loop(&boxed, &node, &lp_opts(), &params, None, 0.0);
            if local.pool.cuts().iter().any(|cut| {
                feasible
                    .iter()
                    .any(|p| !holds_exactly(&cut.cols, &cut.coefs, cut.rhs, p))
            }) {
                local_cuts_refused += 1;
            }
            let slack = 1e-9 * run.bound_before.abs().max(1.0);
            assert!(
                (run.bound_before - node.objective).abs() <= slack
                    && run.bound_after <= run.bound_before + slack,
                "{family}, case {case}: the node's bound loosened {} → {}",
                run.bound_before,
                run.bound_after
            );
            let Some((relax, last)) = run.relaxation.as_ref() else {
                continue;
            };
            assert_eq!(relax.num_rows(), lp.num_rows() + run.pool.len());
            assert!(
                last.x[j] >= lo - 1e-9 && last.x[j] <= hi + 1e-9,
                "{family}, case {case}: the loop's point left the node's box: x[{j}] = {} \
                 outside [{lo}, {hi}]",
                last.x[j]
            );
            nodes_with_cuts += 1;
            pooled += run.pool.len();
            if run.bound_after < run.bound_before - 1e-9 {
                raised += 1;
            }
            for p in &feasible {
                if p[j] < lo || p[j] > hi {
                    outside += 1;
                }
                for cut in run.pool.cuts() {
                    assert!(
                        holds_exactly(&cut.cols, &cut.coefs, cut.rhs, p),
                        "{family}, case {case}: a cut separated in x[{j}] ∈ [{lo}, {hi}], \
                         {cut:?}, removes the feasible point {p:?}"
                    );
                }
            }
        }
    }
    assert!(
        nodes_with_cuts >= 30,
        "{family}: only {nodes_with_cuts} nodes kept a cut"
    );
    assert!(pooled >= 40, "{family}: only {pooled} cuts pooled at nodes");
    assert!(
        raised >= 20,
        "{family}: only {raised} nodes' bounds tightened"
    );
    assert!(
        outside >= 100,
        "{family}: only {outside} feasible points outside a node's box were checked"
    );
    assert!(
        local_cuts_refused >= 5,
        "{family}: cuts derived over the node's bounds were caught on only \
         {local_cuts_refused} nodes: the battery cannot tell them from valid ones"
    );
}

/// Arm 8b: the search with einheit's separators run at every node it takes from its frontier
/// proves the optimum the search without them proves, at one racer and repeatedly at four, and
/// the reported point verifies on the original model. Off, no node is separated; on, nodes are
/// separated and rows join the relaxation.
#[test]
fn node_cuts_prove_the_same_optimum_at_one_and_four_racers() {
    let rule = || mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap();
    let opts = |racers, every| mip::Options {
        workers: Some(racers),
        node_cut_every: every,
        ..mip::Options::default()
    };
    let mut models: Vec<Model> = (1..=4).map(|s| correlated_knapsack(24, 2, s)).collect();
    let mut rng = Lcg(0x3408);
    models.extend((0..12).map(|k| random_mip(&mut rng, 4 + k % 3, k % 2)));
    let (mut loops_on, mut loops_off, mut rows_on) = (0u64, 0u64, 0u64);
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(lp, &opts(1, 0).with_brancher(rule()));
        if base.status != mip::Status::Optimal {
            assert_eq!(base.status, mip::Status::Infeasible, "model {k}");
        }
        loops_off += base.node_cut_loops;
        for (racers, repeats) in [(1, 1), (4, 3)] {
            for run in 0..repeats {
                let on = mip::solve(lp, &opts(racers, 1).with_brancher(rule()));
                assert_eq!(
                    on.status, base.status,
                    "model {k}, {racers} racers, run {run}"
                );
                if base.status != mip::Status::Optimal {
                    continue;
                }
                assert!(
                    (on.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
                    "model {k}, {racers} racers, run {run}: {} with node cuts against {} without",
                    on.objective,
                    base.objective
                );
                assert_verifies(lp, &on.x, on.objective);
                loops_on += on.node_cut_loops;
                rows_on += on.node_cuts;
            }
        }
    }
    crate::common::assert_lever_fired(loops_on, loops_off, "cut loops at nodes");
    assert!(rows_on > 0, "no node's cut loop added a row");
}

/// Arm 8d: the search that takes the rows added below the root out again once no node LP has
/// had them binding ([`mip::Options::node_cut_age`]) proves the optimum the search without
/// root cuts proves, at one racer and repeatedly at four, and the reported point verifies. On
/// the battery rows leave, and nodes stored with a removed row binding are solved on the older
/// relaxation.
#[test]
fn node_cuts_that_age_out_prove_the_same_optimum_at_one_and_four_racers() {
    let rule = || mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap();
    let opts = |racers, every, age| mip::Options {
        workers: Some(racers),
        node_cut_every: every,
        node_cut_rows_share: f64::INFINITY,
        node_cut_age: age,
        // The test reads the node cuts' optimum, not the heuristics: a lone racer runs a RINS
        // sub-MIP after most nodes, and each sub-search separates at its own nodes under
        // `node_cut_every`, which multiplies the one-racer run's work past the test's budget.
        heuristic_queue_one_racer: false,
        // It counts the node cuts' rows; conflict rows join the same live rows by their own age
        // (ADR 0303, conflict rows enter the node LP by default).
        conflict_resolve: false,
        ..mip::Options::default()
    };
    let mut models: Vec<Model> = (1..=6).map(|s| correlated_knapsack(24, 2, s)).collect();
    let mut rng = Lcg(0x3443);
    models.extend((0..12).map(|k| random_mip(&mut rng, 4 + k % 3, k % 2)));
    let (mut removed, mut misfits, mut kept_all) = (0u64, 0u64, 0u64);
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(lp, &opts(1, 0, 0).with_brancher(rule()));
        if base.status != mip::Status::Optimal {
            assert_eq!(base.status, mip::Status::Infeasible, "model {k}");
        }
        // Without the age no row leaves.
        let keeps = mip::solve(lp, &opts(1, 1, 0).with_brancher(rule()));
        kept_all += keeps.node_cuts_removed + keeps.node_cut_misfits;
        for age in [1, 4, 32] {
            for (racers, repeats) in [(1, 1), (4, 2)] {
                for run in 0..repeats {
                    let on = mip::solve(lp, &opts(racers, 1, age).with_brancher(rule()));
                    let what = format!("model {k}, age {age}, {racers} racers, run {run}");
                    assert_eq!(on.status, base.status, "{what}");
                    if base.status != mip::Status::Optimal {
                        continue;
                    }
                    assert!(
                        (on.objective - base.objective).abs()
                            <= 1e-9 * base.objective.abs().max(1.0),
                        "{what}: {} with aged node cuts against {} without",
                        on.objective,
                        base.objective
                    );
                    assert_verifies(lp, &on.x, on.objective);
                    assert!(on.node_cuts_removed <= on.node_cuts, "{what}");
                    removed += on.node_cuts_removed;
                    misfits += on.node_cut_misfits;
                }
            }
        }
    }
    assert_eq!(kept_all, 0, "rows left without an age");
    assert!(removed > 0, "no row left the relaxation on the battery");
    assert!(
        misfits > 0,
        "no node was stored with a removed row binding: the older relaxation was never used"
    );
}

/// Arm 8f: the search whose root pool joins the tree as live rows that leave by age
/// ([`mip::Options::root_cut_age`]) proves the optimum the search without root cuts proves, at
/// one racer and repeatedly at four, and the reported point verifies. On the battery the pool
/// joins the tree, its rows leave, and without the age it stays part of the root's relaxation.
#[test]
fn root_pool_rows_that_age_out_prove_the_same_optimum_at_one_and_four_racers() {
    let rule = || mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap();
    let opts = |racers, cuts, age| mip::Options {
        workers: Some(racers),
        root_cuts: cuts,
        root_cut_age: age,
        // The test compares optima and counts rows; the lone racer's sub-MIPs are not its subject.
        heuristic_queue_one_racer: false,
        // It counts the rows the root pool and separation add; conflict rows join the same live
        // rows by their own age (ADR 0303, conflict rows enter the node LP by default).
        conflict_resolve: false,
        ..mip::Options::default()
    };
    let mut models: Vec<Model> = (1..=6).map(|s| correlated_knapsack(24, 2, s)).collect();
    let mut rng = Lcg(0x3621);
    models.extend((0..12).map(|k| random_mip(&mut rng, 4 + k % 3, k % 2)));
    let (mut joined, mut removed, mut kept_all) = (0u64, 0u64, 0u64);
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(lp, &opts(1, false, 0).with_brancher(rule()));
        if base.status != mip::Status::Optimal {
            assert_eq!(base.status, mip::Status::Infeasible, "model {k}");
        }
        // Without the age the pool stays part of the root's relaxation.
        let keeps = mip::solve(lp, &opts(1, true, 0).with_brancher(rule()));
        kept_all += keeps.root_rows_live + keeps.node_cuts_removed;
        for age in [1, 4, 32] {
            for (racers, repeats) in [(1, 1), (4, 2)] {
                for run in 0..repeats {
                    let on = mip::solve(lp, &opts(racers, true, age).with_brancher(rule()));
                    let what = format!("model {k}, age {age}, {racers} racers, run {run}");
                    assert_eq!(on.status, base.status, "{what}");
                    if base.status != mip::Status::Optimal {
                        continue;
                    }
                    assert!(
                        (on.objective - base.objective).abs()
                            <= 1e-9 * base.objective.abs().max(1.0),
                        "{what}: {} with aged root rows against {} without root cuts",
                        on.objective,
                        base.objective
                    );
                    assert_verifies(lp, &on.x, on.objective);
                    assert!(on.root_rows_live <= on.root_cuts, "{what}");
                    joined += on.root_rows_live;
                    removed += on.node_cuts_removed;
                }
            }
        }
    }
    assert_eq!(kept_all, 0, "the pool joined the tree without an age");
    assert!(joined > 0, "no root pool joined the tree on the battery");
    assert!(
        removed > 0,
        "no root pool row left the relaxation on the battery"
    );
}

/// Arm 8g: the search whose root pool rows leave each search path's LPs by age and come back
/// where a node's point violates them ([`mip::Options::root_cut_path_age`]) proves the optimum the
/// search without root cuts proves, at one racer and repeatedly at four, and the reported point
/// verifies. On the battery rows leave the paths, rows come back, and more than one version of the
/// relaxation is made; without the age no version is made.
#[test]
fn root_pool_rows_that_leave_search_paths_prove_the_same_optimum_at_one_and_four_racers() {
    let rule = || mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap();
    let opts = |racers, cuts, age| mip::Options {
        workers: Some(racers),
        root_cuts: cuts,
        root_cut_path_age: age,
        // The test compares optima and counts rows; the lone racer's sub-MIPs are not its subject.
        heuristic_queue_one_racer: false,
        // Search paths do not run beside separation below the root.
        node_cut_every: 0,
        ..mip::Options::default()
    };
    let mut models: Vec<Model> = (1..=6).map(|s| correlated_knapsack(24, 2, s)).collect();
    let mut rng = Lcg(0x3675);
    models.extend((0..12).map(|k| random_mip(&mut rng, 4 + k % 3, k % 2)));
    let (mut versions, mut dropped, mut returned, mut made_without) = (0u64, 0u64, 0u64, 0u64);
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(lp, &opts(1, false, 0).with_brancher(rule()));
        if base.status != mip::Status::Optimal {
            assert_eq!(base.status, mip::Status::Infeasible, "model {k}");
        }
        made_without += mip::solve(lp, &opts(1, true, 0).with_brancher(rule())).path_versions;
        for age in [1, 4, 32] {
            for (racers, repeats) in [(1, 1), (4, 2)] {
                for run in 0..repeats {
                    let on = mip::solve(lp, &opts(racers, true, age).with_brancher(rule()));
                    let what = format!("model {k}, age {age}, {racers} racers, run {run}");
                    assert_eq!(on.status, base.status, "{what}");
                    if base.status != mip::Status::Optimal {
                        continue;
                    }
                    assert!(
                        (on.objective - base.objective).abs()
                            <= 1e-9 * base.objective.abs().max(1.0),
                        "{what}: {} with path rows against {} without root cuts",
                        on.objective,
                        base.objective
                    );
                    assert_verifies(lp, &on.x, on.objective);
                    versions += on.path_versions.saturating_sub(1);
                    dropped += on.path_rows_dropped;
                    returned += on.path_rows_returned;
                }
            }
        }
    }
    assert_eq!(made_without, 0, "a path version was made without the age");
    assert!(dropped > 0, "no pool row left a search path on the battery");
    assert!(
        returned > 0,
        "no pool row came back to a search path on the battery"
    );
    assert!(
        versions > 0,
        "no version beyond the whole pool was made on the battery"
    );
}

/// Arm 8h: a root pool handed to the tree or to the search paths with no row ever leaving
/// ([`mip::Options::root_cut_age`] past any search's length, [`mip::Options::root_cut_path_age`]
/// past the largest age a row can reach) searches as the carry does: at one racer it solves the
/// same nodes to the same optimum. Node propagation reads the whole pool in every arm; were it to
/// read the model's rows without the pool once the pool left the relaxation, the trees would
/// differ.
#[test]
fn a_root_pool_handed_over_with_no_row_leaving_searches_as_the_carry() {
    let rule = || mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap();
    let opts = |age, path_age| mip::Options {
        // Exact node counts are compared run to run.
        workers: Some(1),
        root_cut_age: age,
        root_cut_path_age: path_age,
        heuristic_queue_one_racer: false,
        // Rows separated below the root leave by their own age and would change the tree.
        node_cut_every: 0,
        // So do conflict rows (ADR 0303, conflict rows enter the node LP by default).
        conflict_resolve: false,
        ..mip::Options::default()
    };
    let mut models: Vec<Model> = (1..=4).map(|s| correlated_knapsack(24, 2, s)).collect();
    models.extend((1..=4).map(|s| lot_sizing(3, 8, s)));
    let (mut handed, mut paths) = (0u64, 0u64);
    for (k, lp) in models.iter().enumerate() {
        let carry = mip::solve(lp, &opts(0, 0).with_brancher(rule()));
        for (age, path_age) in [(1u64 << 40, 0), (0, 1000)] {
            let on = mip::solve(lp, &opts(age, path_age).with_brancher(rule()));
            let what = format!("model {k}, root age {age}, path age {path_age}");
            assert_eq!(on.status, carry.status, "{what}");
            assert_eq!(
                on.nodes, carry.nodes,
                "{what}: the tree differs from the carry's"
            );
            assert_eq!(on.node_cuts_removed + on.path_rows_dropped, 0, "{what}");
            handed += on.root_rows_live;
            paths += on.path_versions;
        }
    }
    assert!(handed > 0, "no root pool joined the tree on the battery");
    assert!(
        paths > 0,
        "no root pool went to the search paths on the battery"
    );
}

/// Arm 8i: the closed-root loop that an unmoved first round lets in, run with a stall streak and a
/// time floor ([`mip::Options::closed_root_unmoved_stall_rounds`],
/// [`mip::Options::closed_root_floor_secs`]), proves the optimum the search without root cuts
/// proves, at one racer and repeatedly at four, and the reported point verifies. On the battery
/// the settings keep more closed loops than the shipped stops do on the same models.
#[test]
fn a_closed_root_loop_through_unmoved_rounds_proves_the_same_optimum() {
    let opts = |racers, cuts, streak, floor| mip::Options {
        workers: Some(racers),
        root_cuts: cuts,
        closed_root_unmoved_stall_rounds: streak,
        closed_root_floor_secs: floor,
        // The test compares optima and counts closed loops; the lone racer's sub-MIPs are not
        // its subject.
        heuristic_queue_one_racer: false,
        ..mip::Options::default()
    };
    let mut rng = Lcg(0x3114);
    let mut models: Vec<Model> = (0..6)
        .map(|_| {
            let weights: Vec<f64> = (0..14).map(|_| rng.int(20, 90) as f64).collect();
            let bins = (weights.iter().sum::<f64>() / 100.0).ceil() as usize + 2;
            bin_packing(&weights, 100.0, bins)
        })
        .collect();
    models.extend((0..6).map(|k| random_mip(&mut rng, 4 + k % 3, k % 2)));
    let (mut kept_with, mut kept_without) = (0u64, 0u64);
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(lp, &opts(1, false, 0, 0.0));
        kept_without += u64::from(mip::solve(lp, &opts(1, true, 0, 0.0)).closed_root_loop);
        for (racers, repeats) in [(1, 1), (4, 2)] {
            for run in 0..repeats {
                let on = mip::solve(lp, &opts(racers, true, 10, 1.0));
                let what = format!("model {k}, {racers} racers, run {run}");
                assert_eq!(on.status, base.status, "{what}");
                if base.status != mip::Status::Optimal {
                    continue;
                }
                assert!(
                    (on.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
                    "{what}: {} with the streak and floor against {} without root cuts",
                    on.objective,
                    base.objective
                );
                assert_verifies(lp, &on.x, on.objective);
                kept_with += u64::from(on.closed_root_loop);
            }
        }
    }
    // Five solves a model with the settings, one without.
    eprintln!("closed loops kept: {kept_with} with the settings, {kept_without} without");
    assert!(
        kept_with > 5 * kept_without,
        "the settings kept no more closed-root loops than the shipped stops ({kept_with} in five \
         solves a model against {kept_without} in one)"
    );
}

/// Arm 8e: a racer whose cut loops below the root add no row separates less and less often
/// ([`mip::Options::node_cut_backoff`]). On the battery the search proves the optimum the search
/// without root cuts proves, at one racer and repeatedly at four, and where loops add rows, rows
/// are still added. On a cutting-stock model, whose loops add no row, one racer runs a number of
/// loops logarithmic in its nodes where it runs hundreds without the rule.
#[test]
fn node_cuts_that_back_off_prove_the_same_optimum_and_run_fewer_loops() {
    let rule = || mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap();
    let opts = |racers, every, backoff| mip::Options {
        workers: Some(racers),
        node_cut_every: every,
        node_cut_rows_share: f64::INFINITY,
        node_cut_backoff: backoff,
        // The test reads the node cuts' optimum, not the heuristics: a lone racer runs a RINS
        // sub-MIP after most nodes, and each sub-search separates at its own nodes under
        // `node_cut_every`, which multiplies the one-racer run's work past the test's budget.
        heuristic_queue_one_racer: false,
        ..mip::Options::default()
    };
    let mut models: Vec<Model> = (1..=4).map(|s| correlated_knapsack(24, 2, s)).collect();
    let mut rng = Lcg(0x3501);
    models.extend((0..16).map(|k| random_mip(&mut rng, 4 + k % 3, k % 2)));
    let mut rows_on = 0u64;
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(lp, &opts(1, 0, false).with_brancher(rule()));
        if base.status != mip::Status::Optimal {
            assert_eq!(base.status, mip::Status::Infeasible, "model {k}");
        }
        for (racers, repeats) in [(1, 1), (4, 2)] {
            for run in 0..repeats {
                let on = mip::solve(lp, &opts(racers, 1, true).with_brancher(rule()));
                let what = format!("model {k}, {racers} racers, run {run}");
                assert_eq!(on.status, base.status, "{what}");
                if base.status != mip::Status::Optimal {
                    continue;
                }
                assert!(
                    (on.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
                    "{what}: {} with node cuts that back off against {} without",
                    on.objective,
                    base.objective
                );
                assert_verifies(lp, &on.x, on.objective);
                rows_on += on.node_cuts;
            }
        }
    }
    assert!(rows_on > 0, "with the rule no node's cut loop added a row");

    // Interchangeable rolls: under reliability branching without the cutoff history, and with
    // symmetry leaders that are binary, the nodes this search separates stand on a plateau of
    // the roll count, their loops raise no bound and add no row. (With the defaults the search
    // reaches fractional nodes, its loops add rows and it proves the model in about a hundred
    // nodes, which reads nothing of the rule.) A node limit keeps the two searches the same
    // length whatever the tree is.
    let plateau = || {
        mip::BranchingRule::builtin(
            "reliability",
            &[("table", "racer"), ("cutoff_history", "false")],
        )
        .unwrap()
    };
    let rolls = cutting_stock(
        1000.0,
        &[164.0, 170.0, 175.0, 182.0],
        &[14.0, 12.0, 13.0, 11.0],
        13,
    );
    let limited = |backoff| mip::Options {
        node_limit: Some(20_000),
        symmetry_leaders_not_binary: false,
        // No first point from a component whose effort is measured in wall time, so the two
        // searches walk the same tree on any box: the closed-root phase's RENS runs within 50
        // root-LP solve times, tens of milliseconds on this root, and Local-MIP and feasibility
        // jump search until another component's point arrives. With eleven rolls and the closed
        // root on, a loaded box let RENS find nothing in about one run in ten, and that search
        // proved the model in 2,220 nodes with rows added, which reads nothing of the rule.
        closed_root: false,
        local_mip: false,
        feasibility_jump: false,
        // No conflict analysis: its learned rows change which nodes the cut rule sees, and the
        // fixture is tuned to read the rule on the tree without them.
        conflict_analysis: false,
        ..opts(1, 1, backoff)
    };
    let plain = mip::solve(&rolls, &limited(false).with_brancher(plateau()));
    let on = mip::solve(&rolls, &limited(true).with_brancher(plateau()));
    let read = format!(
        "without the rule {} loops and {} rows over {} nodes, with it {} loops and {} rows over \
         {} nodes",
        plain.node_cut_loops,
        plain.node_cuts,
        plain.nodes,
        on.node_cut_loops,
        on.node_cuts,
        on.nodes
    );
    // The fixture's loops are fruitless: far more loops than rows.
    assert!(
        plain.node_cut_loops >= 256 && plain.node_cuts * 16 <= plain.node_cut_loops,
        "the fixture does not read the rule: {read}"
    );
    // Every loop that adds no row doubles the gap, so the loops fall by far more than the
    // rows that reset it could bring back.
    assert!(on.node_cut_loops * 8 <= plain.node_cut_loops, "{read}");
}

/// Arm 8c: the row budget binds. With no rows allowed, no node is separated; with a budget of
/// a tenth of the model's rows, the rows added stop at the batch that crosses it.
#[test]
fn the_node_cut_row_budget_binds() {
    let rule = || mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap();
    let lp = correlated_knapsack(24, 2, 1);
    let opts = |rows| mip::Options {
        workers: Some(1),
        node_cut_every: 1,
        node_cut_rows_share: rows,
        ..mip::Options::default()
    };
    let unbounded = mip::solve(&lp, &opts(f64::INFINITY).with_brancher(rule()));
    assert!(
        unbounded.node_cuts > 0,
        "the fixture adds no row at its nodes"
    );
    let none = mip::solve(&lp, &opts(0.0).with_brancher(rule()));
    assert_eq!((none.node_cut_loops, none.node_cuts), (0, 0));
    assert_eq!(none.status, unbounded.status);
    assert!((none.objective - unbounded.objective).abs() <= 1e-9 * none.objective.abs().max(1.0));
}

/// The tree started before the closed-root loop ([`mip::Options::root_tree_early`]) proves the
/// optimum the search without it proves, at one racer (where it never applies) and repeatedly at
/// four, and the reported point verifies. The closed loop runs after every stalled shipped loop
/// here, so the early tree starts on some of the battery.
#[test]
fn the_tree_started_before_the_closed_loop_proves_the_same_optimum() {
    let opts = |racers, early| mip::Options {
        workers: Some(racers),
        root_tree_early: early,
        closed_root_trigger: mip::ClosedRootTrigger::Stalled,
        ..mip::Options::default()
    };
    let mut models: Vec<Model> = (1..=6).map(|s| correlated_knapsack(24, 2, s)).collect();
    models.extend((1..=6).map(|s| lot_sizing(3, 8, s)));
    let mut started = 0u32;
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(lp, &opts(1, false));
        for (racers, repeats) in [(1, 1), (4, 3)] {
            for run in 0..repeats {
                let got = mip::solve(lp, &opts(racers, true));
                let what = format!("model {k}, {racers} racers, run {run}");
                assert_eq!(got.status, base.status, "{what}");
                if base.status != mip::Status::Optimal {
                    continue;
                }
                assert!(
                    (got.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
                    "{what}: {} with the early tree against {}",
                    got.objective,
                    base.objective
                );
                assert_verifies(lp, &got.x, got.objective);
                started += u32::from(got.root_tree_early);
            }
        }
    }
    assert!(started > 0, "the tree never started early on the battery");
}

/// Phase 2 of ADR 0288 (the root is a task pool, and the tree is the race): the tree started
/// before the root's heuristics proves the optimum the search proves without it. The early tree
/// is off so the root's heuristics hand the tree over;
/// over the same knapsack and lot-sizing battery, at one racer and at four, every answer matches
/// one racer without it, the reported point verifies, and the tree starts beside the heuristics
/// on some of the battery.
#[test]
fn the_tree_started_before_the_root_heuristics_proves_the_same_optimum() {
    let opts = |racers, beside| mip::Options {
        workers: Some(racers),
        root_tree_early: false,
        root_heuristics_beside_tree: beside,
        ..mip::Options::default()
    };
    let mut models: Vec<Model> = (1..=6).map(|s| correlated_knapsack(24, 2, s)).collect();
    models.extend((1..=6).map(|s| lot_sizing(3, 8, s)));
    let mut started = 0u32;
    for (k, lp) in models.iter().enumerate() {
        let base = mip::solve(lp, &opts(1, false));
        for (racers, repeats) in [(1, 1), (4, 3)] {
            for run in 0..repeats {
                let got = mip::solve(lp, &opts(racers, true));
                let what = format!("model {k}, {racers} racers, run {run}");
                assert_eq!(got.status, base.status, "{what}");
                if base.status != mip::Status::Optimal {
                    continue;
                }
                assert!(
                    (got.objective - base.objective).abs() <= 1e-9 * base.objective.abs().max(1.0),
                    "{what}: {} with the tree beside the heuristics against {}",
                    got.objective,
                    base.objective
                );
                assert_verifies(lp, &got.x, got.objective);
                started += u32::from(got.root_heuristics_beside);
            }
        }
    }
    assert!(
        started > 0,
        "the tree never started beside the root's heuristics"
    );
}

/// A capacitated facility model in its aggregated form: facility `i` opens at cost `f_i` with
/// binary `y_i`, serves the customers' demand with `Σ_k x_ik ≤ cap·y_i`, and each customer's
/// unit demand is met, `Σ_i x_ik = 1`, at cost `c_ik` per unit. Its LP relaxation is weak until
/// the disaggregated bounds `x_ik ≤ y_i` enter, which are the implied-bound cuts.
fn facility(seed: u64, facilities: usize, customers: usize) -> Model {
    let mut state = seed | 1;
    let mut next = move |k: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % k
    };
    let mut b = ModelBuilder::new();
    let x: Vec<Vec<_>> = (0..facilities)
        .map(|i| {
            (0..customers)
                .map(|k| b.add_var(format!("x{i}_{k}"), 1.0 + next(20) as f64, 0.0, 1.0))
                .collect()
        })
        .collect();
    let y: Vec<_> = (0..facilities)
        .map(|i| b.add_var(format!("y{i}"), 20.0 + next(30) as f64, 0.0, 1.0))
        .collect();
    let cap = (customers as f64 / 3.0).ceil();
    for i in 0..facilities {
        let mut terms: Vec<_> = x[i].iter().map(|&v| (v, 1.0)).collect();
        terms.push((y[i], -cap));
        b.add_constraint(format!("cap{i}"), &terms, f64::NEG_INFINITY, 0.0);
    }
    for k in 0..customers {
        let terms: Vec<_> = x.iter().map(|row| (row[k], 1.0)).collect();
        b.add_constraint(format!("serve{k}"), &terms, 1.0, 1.0);
    }
    let mut lp = b.build().unwrap();
    let mut types = vec![VarType::Continuous; facilities * customers];
    types.extend(vec![VarType::Binary; facilities]);
    lp.col_type = types;
    lp
}

/// Implied-bound cuts below the root (`mip::Options::implied_bound_cuts`) keep the optimum: over
/// facility models whose aggregated capacity rows imply `x_ik ≤ y_i`, at one racer and at four,
/// every answer matches the search without them, the point verifies, and the node cut loop adds
/// implied-bound rows on some of them.
#[test]
fn implied_bound_cuts_below_the_root_keep_the_optimum() {
    let opts = |racers, on| mip::Options {
        workers: Some(racers),
        implied_bound_cuts: on,
        // Separation at every node, so the battery's small trees reach the loop.
        node_cut_every: 1,
        ..mip::Options::default()
    };
    let mut cuts = 0u64;
    for seed in 1..=12u64 {
        let lp = facility(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15), 8, 24);
        let base = mip::solve(&lp, &opts(1, false));
        assert_eq!(base.status, mip::Status::Optimal, "model {seed}");
        for racers in [1, 4] {
            let got = mip::solve(&lp, &opts(racers, true));
            let what = format!("model {seed}, {racers} racers");
            assert_eq!(got.status, mip::Status::Optimal, "{what}");
            assert!(
                (got.objective - base.objective).abs() <= 1e-6 * base.objective.abs().max(1.0),
                "{what}: {} with implied-bound cuts against {}",
                got.objective,
                base.objective
            );
            assert_verifies(&lp, &got.x, got.objective);
            eprintln!("{what}: {} nodes, {} node cuts", got.nodes, got.node_cuts);
            cuts += got.node_cuts;
        }
    }
    assert!(cuts > 0, "the node loop never added a row");
}
