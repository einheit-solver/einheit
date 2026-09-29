//! The root cut loop's correctness gate (The lever-gate protocol — the correctness gate every non-bit-identical lever needs: a same-optimum oracle plus a non-vacuity arm proving the lever actually fired.):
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
//!
//! Each arm asserts its own non-vacuity (cuts really were produced, bounds really did move), so a
//! separator that silently rejects everything cannot pass by testing nothing.

use einheit_lp::{Driver, Lp, LpBuilder, Options, PresolveMode, Sense, Status, VarType, solve};
use einheit_mip::cuts::{RootCutParams, root_cut_loop};
use einheit_mip::{MipOptions, MipStatus, Pseudocost, solve_mip, solve_mip_with};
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
fn feasible_exactly(lp: &Lp, x: &[f64]) -> bool {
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
fn random_mip(rng: &mut Lcg, n_int: usize, n_cont: usize) -> Lp {
    let n = n_int + n_cont;
    let mut b = LpBuilder::new();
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
fn grid(lp: &Lp) -> Vec<Vec<f64>> {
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
            let run = root_cut_loop(&lp, &root, &lp_opts(), &params, None);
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
        let run = root_cut_loop(&lp, &root, &lp_opts(), &RootCutParams::default(), None);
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
fn even_knapsack() -> Lp {
    let mut b = LpBuilder::new();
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

/// Arm 3b: where c-MIR must fire, the root bound strictly tightens — and here all the way to the
/// optimum, so the tree is a single node.
#[test]
fn cmir_closes_the_even_knapsack_at_the_root() {
    let lp = even_knapsack();
    let off = solve_mip(
        &lp,
        &MipOptions {
            racers: 1,
            ..MipOptions::default()
        },
    );
    let on = solve_mip(
        &lp,
        &MipOptions {
            racers: 1,
            root_cuts: true,
            ..MipOptions::default()
        },
    );
    assert_eq!(off.status, MipStatus::Optimal);
    assert_eq!(on.status, MipStatus::Optimal);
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
        ..RootCutParams::default()
    };
    let run = root_cut_loop(&lp, &root, &lp_opts(), &cmir_only, None);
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
    let mut b = LpBuilder::new();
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
        ..RootCutParams::default()
    };
    let run = root_cut_loop(&lp, &root, &lp_opts(), &gmi_only, None);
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

/// A correlated 0-1 knapsack with `m` rows at half the row weight: a weak LP bound, so the proof
/// branches and several racers really share work.
fn correlated_knapsack(n: usize, m: usize, seed: u64) -> Lp {
    let mut rng = Lcg(seed);
    let mut b = LpBuilder::new();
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

/// `x` is integral, inside every bound and row of the ORIGINAL model, and scores `objective`.
fn assert_verifies(lp: &Lp, x: &[f64], objective: f64) {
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
    let mut models: Vec<Lp> = (1..=3).map(|s| correlated_knapsack(24, 2, s)).collect();
    let mut rng = Lcg(0x5a3e);
    models.extend((0..12).map(|k| random_mip(&mut rng, 4 + k % 3, k % 2)));
    for (k, lp) in models.iter().enumerate() {
        let base = solve_mip_with(
            lp,
            &MipOptions {
                racers: 1,
                ..MipOptions::default()
            },
            Pseudocost::default(),
        );
        if base.status != MipStatus::Optimal {
            assert_eq!(base.status, MipStatus::Infeasible, "model {k}");
        }
        for (racers, repeats) in [(1, 1), (4, 3)] {
            for run in 0..repeats {
                let on = solve_mip_with(
                    lp,
                    &MipOptions {
                        racers,
                        root_cuts: true,
                        ..MipOptions::default()
                    },
                    Pseudocost::default(),
                );
                assert_eq!(
                    on.status, base.status,
                    "model {k}, {racers} racers, run {run}"
                );
                if base.status != MipStatus::Optimal {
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
                ..RootCutParams::default()
            };
            let run = root_cut_loop(&lp, &root, &lp_opts(), &params, None);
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
