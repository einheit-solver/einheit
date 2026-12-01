//! Domain propagation's correctness gate ([`einheit::mip::propagate`], [`mip::Options::propagation`]):
//!
//! 1. **No integer-feasible point is ever removed.** On small random pure-integer models every
//!    integer point of the box is enumerated: after propagating the root box, a random node box,
//!    or a child box built the way the search builds it (the parent's own tightenings in the
//!    trail, only the child's branching column seeded), every feasible point of the box is still
//!    inside, and a box declared infeasible holds none.
//! 2. **No planted point is removed on mixed models.** Continuous columns cannot be enumerated,
//!    so rows are built around a random point (a mix of equalities, ranges and one-sided rows,
//!    coefficients from 1e-3 to 1e3): the point must survive every propagation — an integer
//!    column exactly, a continuous one within the feasibility tolerance.
//! 3. **The search proves the enumerated optimum** with propagation on, at one racer and at four,
//!    with root cuts and the node handle on and off.
//! 4. **The mechanism runs.** The root rounds an integer bound it must, and a node a row proves
//!    empty is pruned without an LP solve.
//! 5. **gr4x6** (MIPLIB), where widened continuous bounds once cost the optimum, proves it.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::mip::propagate::{Infeasible, Propagator, RowView, Tolerances};
use einheit::model::ModelBuilder;
use einheit::model::mps::parse_mps;
use std::path::PathBuf;

const TOL: Tolerances = Tolerances {
    feas: 1e-6,
    int: 1e-6,
};

/// Tiny deterministic LCG — the models are reproducible bit for bit.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }

    fn unit(&mut self) -> f64 {
        (self.next() % 1_000_000) as f64 / 1_000_000.0
    }
}

/// A coefficient: mostly small dyadic values (exact in binary), sometimes values that are not
/// (thirds, tenths), sometimes a wide magnitude.
fn coef(rng: &mut Lcg) -> f64 {
    let sign = if rng.int(0, 1) == 0 { -1.0 } else { 1.0 };
    sign * match rng.int(0, 9) {
        0..=5 => rng.int(1, 16) as f64 / 4.0,
        6 => rng.int(1, 9) as f64 / 3.0,
        7 => rng.int(1, 30) as f64 / 10.0,
        8 => 10f64.powi(rng.int(-3, 3) as i32) * (1.0 + rng.unit()),
        _ => rng.int(1, 5) as f64,
    }
}

/// A pure-integer model: `n` columns with boxes inside `[-2, 3]`, `m` rows whose sides sit near
/// the activity of a random point of the box (so some boxes are feasible and some are not).
fn integer_model(rng: &mut Lcg, n: usize, m: usize) -> Model {
    let mut b = ModelBuilder::new();
    let lo: Vec<i64> = (0..n).map(|_| rng.int(-2, 0)).collect();
    let hi: Vec<i64> = (0..n).map(|j| lo[j] + rng.int(1, 4)).collect();
    let vars: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), 0.0, lo[j] as f64, hi[j] as f64))
        .collect();
    for i in 0..m {
        let mut row = Vec::new();
        for (j, &v) in vars.iter().enumerate() {
            if rng.int(0, 2) != 0 {
                row.push((j, v, coef(rng)));
            }
        }
        if row.is_empty() {
            row.push((0, vars[0], 1.0));
        }
        let at: f64 = row
            .iter()
            .map(|&(j, _, a)| a * rng.int(lo[j], hi[j]) as f64)
            .sum();
        let shift = rng.int(-2, 2) as f64 / 2.0;
        let r: Vec<_> = row.iter().map(|&(_, v, a)| (v, a)).collect();
        let (l, u) = match rng.int(0, 3) {
            0 => (f64::NEG_INFINITY, at + shift),
            1 => (at + shift, f64::INFINITY),
            2 => (at, at),
            _ => (at + shift - 1.0, at + shift + 1.0),
        };
        b.add_constraint(format!("r{i}"), &r, l, u);
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; n];
    lp
}

/// Whether integer point `x` satisfies every row of `lp` (to 1e-9, so a non-dyadic coefficient's
/// rounding does not decide it).
fn feasible(lp: &Model, x: &[i64]) -> bool {
    let mut act = vec![0.0; lp.num_rows()];
    for (j, &v) in x.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            act[lp.row_idx[k]] += lp.val[k] * v as f64;
        }
    }
    act.iter().enumerate().all(|(i, &a)| {
        let s = 1e-9 * a.abs().max(1.0);
        a >= lp.row_lower[i] - s && a <= lp.row_upper[i] + s
    })
}

/// Every integer point of `lp`'s box that satisfies its rows.
fn feasible_points(lp: &Model) -> Vec<Vec<i64>> {
    let n = lp.num_cols();
    let lo: Vec<i64> = lp.col_lower.iter().map(|&v| v as i64).collect();
    let hi: Vec<i64> = lp.col_upper.iter().map(|&v| v as i64).collect();
    let mut x = lo.clone();
    let mut out = Vec::new();
    loop {
        if feasible(lp, &x) {
            out.push(x.clone());
        }
        let mut j = 0;
        loop {
            if j == n {
                return out;
            }
            if x[j] < hi[j] {
                x[j] += 1;
                break;
            }
            x[j] = lo[j];
            j += 1;
        }
    }
}

fn inside(x: &[i64], trail: &[(usize, f64, f64)]) -> bool {
    trail
        .iter()
        .all(|&(j, l, h)| x[j] as f64 >= l && x[j] as f64 <= h)
}

/// The propagated box keeps every point of `points` that lies in `trail`'s box, or the box was
/// declared infeasible and holds none of them.
fn check(
    what: &str,
    p: &Propagator,
    got: Result<(), Infeasible>,
    points: &[Vec<i64>],
    trail: &[(usize, f64, f64)],
) -> (u64, u64) {
    let mine: Vec<&Vec<i64>> = points.iter().filter(|x| inside(x, trail)).collect();
    match got {
        Err(Infeasible) => {
            assert!(
                mine.is_empty(),
                "{what}: declared infeasible, but {:?} is feasible",
                mine[0]
            );
            (0, 1)
        }
        Ok(()) => {
            for x in &mine {
                for (j, &v) in x.iter().enumerate() {
                    assert!(
                        v as f64 >= p.lower()[j] && v as f64 <= p.upper()[j],
                        "{what}: feasible point {x:?} cut off at column {j}: [{}, {}]",
                        p.lower()[j],
                        p.upper()[j]
                    );
                }
            }
            (1, 0)
        }
    }
}

/// A random branching-style box: 1 to 3 columns each restricted to a sub-interval.
fn random_trail(rng: &mut Lcg, lp: &Model) -> Vec<(usize, f64, f64)> {
    let n = lp.num_cols();
    (0..rng.int(1, 3))
        .map(|_| {
            let j = rng.int(0, n as i64 - 1) as usize;
            let (lo, hi) = (lp.col_lower[j] as i64, lp.col_upper[j] as i64);
            let a = rng.int(lo, hi);
            let b = rng.int(a, hi);
            (j, a as f64, b as f64)
        })
        .collect()
}

/// Arm 1: on 600 random pure-integer models, the root box, a random node box and a child box
/// built the way the search builds it never lose a feasible point, and an infeasible verdict is
/// never wrong. Enough boxes tighten and enough are pruned for the check to mean something.
#[test]
fn propagation_never_removes_an_integer_feasible_point() {
    let mut rng = Lcg(2652);
    let (mut tightened, mut pruned, mut boxes) = (0u64, 0u64, 0u64);
    for model in 0..600 {
        let n = rng.int(2, 5) as usize;
        let m = rng.int(1, 4) as usize;
        let lp = integer_model(&mut rng, n, m);
        let rows = RowView::new(&lp);
        let points = feasible_points(&lp);
        let mut p = Propagator::new(&lp, &rows);

        // The root: every row.
        p.load(&[]);
        p.seed_all_rows();
        let got = p.propagate(&lp, TOL, u64::MAX);
        let (ok, inf) = check(&format!("model {model} root"), &p, got, &points, &[]);
        boxes += ok + inf;
        pruned += inf;
        tightened += u64::from(p.has_own()) * ok;

        // A node: a random box, its columns seeded.
        let trail = random_trail(&mut rng, &lp);
        p.load(&trail);
        for &(j, _, _) in &trail {
            p.seed_column(j);
        }
        let got = p.propagate(&lp, TOL, u64::MAX);
        let (ok, inf) = check(&format!("model {model} node"), &p, got, &points, &trail);
        boxes += ok + inf;
        pruned += inf;
        tightened += u64::from(p.has_own()) * ok;
        if inf == 1 {
            continue;
        }

        // Its child, as the search builds it: the node's own tightenings join the trail, the
        // child restricts one more column, and only that column's rows are seeded.
        let mut child = trail.clone();
        p.own_tightenings(&mut child);
        let j = rng.int(0, n as i64 - 1) as usize;
        let (lo, hi) = (p.lower()[j] as i64, p.upper()[j] as i64);
        let a = rng.int(lo, hi);
        child.push((j, a as f64, a as f64));
        p.load(&child);
        p.seed_column(j);
        let got = p.propagate(&lp, TOL, u64::MAX);
        // The points the child must keep: those in the node's branching box and the child's
        // own restriction (the node's tightenings are implied by them, not assumed).
        let mut branching = trail.clone();
        branching.push((j, a as f64, a as f64));
        let (ok, inf) = check(
            &format!("model {model} child"),
            &p,
            got,
            &points,
            &branching,
        );
        boxes += ok + inf;
        pruned += inf;
        tightened += u64::from(p.has_own()) * ok;
    }
    eprintln!("{boxes} boxes: {tightened} tightened, {pruned} pruned");
    assert!(
        tightened >= 200,
        "only {tightened} of {boxes} boxes tightened"
    );
    assert!(pruned >= 100, "only {pruned} of {boxes} boxes pruned");
}

/// A mixed model built around a planted point `x`: every row holds at `x`.
fn planted(rng: &mut Lcg, n: usize, m: usize) -> (Model, Vec<f64>) {
    let mut b = ModelBuilder::new();
    let int: Vec<bool> = (0..n).map(|_| rng.int(0, 1) == 0).collect();
    let x: Vec<f64> = (0..n)
        .map(|j| {
            if int[j] {
                rng.int(-3, 5) as f64
            } else {
                (rng.unit() - 0.3) * 10f64.powi(rng.int(-2, 3) as i32)
            }
        })
        .collect();
    let vars: Vec<_> = (0..n)
        .map(|j| {
            let (lo, hi) = match rng.int(0, 3) {
                0 => (f64::NEG_INFINITY, f64::INFINITY),
                1 => (x[j] - rng.int(0, 5) as f64, f64::INFINITY),
                _ => (x[j] - rng.int(0, 5) as f64, x[j] + rng.int(0, 5) as f64),
            };
            let (lo, hi) = if int[j] {
                (lo.floor(), hi.ceil())
            } else {
                (lo, hi)
            };
            b.add_var(format!("x{j}"), 0.0, lo, hi)
        })
        .collect();
    for i in 0..m {
        let row: Vec<_> = vars
            .iter()
            .enumerate()
            .filter(|_| rng.int(0, 1) == 0)
            .map(|(j, &v)| (j, v))
            .collect();
        let mut r = Vec::new();
        let mut at = 0.0;
        for (j, v) in row {
            let a = coef(rng);
            at += a * x[j];
            r.push((v, a));
        }
        if r.is_empty() {
            continue;
        }
        let (l, u) = match rng.int(0, 3) {
            0 => (f64::NEG_INFINITY, at),
            1 => (at, f64::INFINITY),
            2 => (at, at),
            _ => (at - rng.unit(), at + rng.unit()),
        };
        b.add_constraint(format!("r{i}"), &r, l, u);
    }
    let mut lp = b.build().unwrap();
    for (j, &is_int) in int.iter().enumerate() {
        if is_int {
            lp.col_type[j] = VarType::Integer;
        }
    }
    (lp, x)
}

/// Arm 2: on 3000 random mixed models with tight rows through a planted point (equalities,
/// coefficients from 1e-3 to 1e3, free and one-sided columns), propagation never cuts the point
/// off and never declares its box infeasible — from the root, and from a node box around it.
#[test]
fn propagation_never_removes_a_planted_point() {
    let mut rng = Lcg(29);
    let mut tightened = 0u64;
    for model in 0..3000 {
        let n = rng.int(2, 7) as usize;
        let m = rng.int(1, 6) as usize;
        let (lp, x) = planted(&mut rng, n, m);
        let rows = RowView::new(&lp);
        let mut p = Propagator::new(&lp, &rows);
        let mut node: Vec<(usize, f64, f64)> = Vec::new();
        for (j, &xj) in x.iter().enumerate() {
            if rng.int(0, 2) != 0 {
                continue;
            }
            let w = rng.int(0, 2) as f64;
            let (l, h) = (xj - w, xj + w);
            let (l, h) = if lp.is_integer(j) {
                (l.floor(), h.ceil())
            } else {
                (l, h)
            };
            node.push((j, l.max(lp.col_lower[j]), h.min(lp.col_upper[j])));
        }
        for (what, trail) in [("root", Vec::new()), ("node", node)] {
            p.load(&trail);
            p.seed_all_rows();
            let got = p.propagate(&lp, TOL, u64::MAX);
            assert_eq!(
                got,
                Ok(()),
                "model {model} {what}: the planted point's box pruned"
            );
            for (j, &v) in x.iter().enumerate() {
                // A continuous bound is applied unwidened: it may cut a sliver the width of its
                // rounding, never more than the feasibility tolerance. An integer bound, never.
                let s = if lp.is_integer(j) {
                    0.0
                } else {
                    TOL.feas * v.abs().max(1.0)
                };
                assert!(
                    v >= p.lower()[j] - s && v <= p.upper()[j] + s,
                    "model {model} {what}: planted x[{j}] = {v} cut off: [{}, {}]",
                    p.lower()[j],
                    p.upper()[j]
                );
            }
            tightened += u64::from(p.has_own());
        }
    }
    eprintln!("6000 boxes: {tightened} tightened");
    assert!(tightened >= 1000, "only {tightened} boxes tightened");
}

/// A small pure-integer optimization model: maximize a random objective over
/// [`integer_model`]'s rows.
fn integer_mip(rng: &mut Lcg, n: usize, m: usize) -> Model {
    let mut lp = integer_model(rng, n, m);
    lp.sense = Sense::Maximize;
    lp.obj = (0..n).map(|_| rng.int(-5, 9) as f64).collect();
    lp
}

fn enumerated_optimum(lp: &Model) -> Option<f64> {
    feasible_points(lp)
        .iter()
        .map(|x| {
            lp.obj
                .iter()
                .zip(x)
                .map(|(c, &v)| c * v as f64)
                .sum::<f64>()
        })
        .fold(None, |best, v| Some(best.map_or(v, |b: f64| b.max(v))))
}

fn run(
    lp: &Model,
    racers: usize,
    propagation: bool,
    root_cuts: bool,
    node_handle: bool,
) -> mip::Solution {
    mip::solve(
        lp,
        &mip::Options {
            workers: Some(racers),
            propagation,
            root_cuts,
            node_handle,
            // The dual-simplex root: node counts are compared exactly, and a raced root can take
            // either method's basis.
            root_lp: mip::RootLp::Dual,
            // Presolve off: it makes these tiny models' reductions itself, and the tests count what
            // the search's propagation does.
            presolve: false,
            // Probing off: it applies the same row rules before the search and would take the
            // tightenings and prunes these tests count.
            probing_race: false,
            // Far above any model here: a propagation that loses a bound makes the search run
            // away, and this turns that into a failed status instead of a hung test.
            node_limit: Some(50_000),
            ..mip::Options::default()
        }
        .with_brancher(mip::BranchingRule::builtin("pseudocost", &[("table", "racer")]).unwrap()),
    )
}

/// Arm 3: the search with propagation on proves the enumerated optimum (or infeasibility) on
/// 150 random pure-integer models, at one racer and at four, with root cuts and the node handle
/// each on and off.
#[test]
fn the_search_with_propagation_proves_the_enumerated_optimum() {
    let mut rng = Lcg(1994);
    let mut prunes = 0u64;
    for model in 0..150 {
        let n = rng.int(3, 6) as usize;
        let m = rng.int(2, 5) as usize;
        let lp = integer_mip(&mut rng, n, m);
        let want = enumerated_optimum(&lp);
        for (racers, root_cuts, node_handle) in [
            (1, false, false),
            (1, true, true),
            (4, false, true),
            (4, true, false),
        ] {
            let got = run(&lp, racers, true, root_cuts, node_handle);
            let what =
                format!("model {model}, {racers} racers, cuts {root_cuts}, handle {node_handle}");
            match want {
                None => assert_eq!(got.status, mip::Status::Infeasible, "{what}"),
                Some(z) => {
                    assert_eq!(got.status, mip::Status::Optimal, "{what}");
                    assert!(
                        (got.objective - z).abs() <= 1e-6 * z.abs().max(1.0),
                        "{what}: {} against the enumerated {z}",
                        got.objective
                    );
                }
            }
            prunes += got.prop_prunes;
        }
    }
    eprintln!("{prunes} nodes pruned by propagation");
    assert!(prunes > 0, "no node was ever pruned by propagation");
}

/// Arm 4: the root propagation rounds an integer bound it must: maximize `y` subject to `2y ≤ 7`,
/// `y ∈ [0, 10]` integer. The root LP of the propagated model is `3`, of the original `3.5`.
#[test]
fn root_propagation_rounds_an_integer_bound() {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Maximize);
    let y = b.add_var("y", 1.0, 0.0, 10.0);
    let z = b.add_var("z", 0.0, 0.0, 1.0);
    b.add_constraint("y", &[(y, 2.0)], f64::NEG_INFINITY, 7.0);
    b.add_constraint("z", &[(z, 1.0)], f64::NEG_INFINITY, 1.0);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Integer; 2];
    let off = run(&lp, 1, false, false, false);
    let on = run(&lp, 1, true, false, false);
    assert_eq!(
        (on.status, off.status),
        (mip::Status::Optimal, mip::Status::Optimal)
    );
    assert_eq!((on.objective, off.objective), (3.0, 3.0));
    assert_eq!(on.prop_root_tightenings, 1, "y ≤ 3 at the root");
    assert_eq!((on.root_lp_bound, off.root_lp_bound), (3.0, 3.5));
    assert!(on.propagation && !off.propagation);
    assert_eq!(
        off.prop_root_tightenings + off.prop_tightenings + off.prop_prunes,
        0
    );
}

/// Arm 5: a node a row proves empty is pruned without an LP. `2(x0 + x1 + x2) ≥ 3` and
/// `x0 + x1 + x2 ≤ 1.5` over binaries: the root LP is feasible (the sum is 1.5) and fractional,
/// and either child of any branching is empty by propagation alone — `xⱼ = 1` leaves the others
/// at most 0.5, so 0, and the covering row short; `xⱼ = 0` needs both others at 1, over the
/// packing row. The search proves infeasibility with the root LP and two pruned nodes.
#[test]
fn a_node_propagation_proves_empty_is_pruned_without_an_lp() {
    let mut b = ModelBuilder::new();
    let x: Vec<_> = (0..3)
        .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
        .collect();
    let two: Vec<_> = x.iter().map(|&v| (v, 2.0)).collect();
    let one: Vec<_> = x.iter().map(|&v| (v, 1.0)).collect();
    b.add_constraint("cover", &two, 3.0, f64::INFINITY);
    b.add_constraint("pack", &one, f64::NEG_INFINITY, 1.5);
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; 3];
    let off = run(&lp, 1, false, false, false);
    let on = run(&lp, 1, true, false, false);
    assert_eq!(
        (on.status, off.status),
        (mip::Status::Infeasible, mip::Status::Infeasible)
    );
    assert_eq!(
        on.prop_root_tightenings, 0,
        "the root box holds fractional points"
    );
    assert_eq!(on.prop_prunes, 2, "both children pruned by propagation");
    assert_eq!(on.nodes, 3, "the root LP and two nodes without one");
    assert_eq!(off.prop_prunes, 0);
}

/// `<cache>/node-lp-work/gr4x6.mps`: the `EINHEIT_TEST_CACHE` override, this checkout's cache,
/// then the main checkout's (a worktree does not carry the gitignored cache).
fn find_gr4x6() -> Option<PathBuf> {
    const SUB: &str = "node-lp-work/gr4x6.mps";
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut candidates = Vec::new();
    if let Some(root) = std::env::var_os("EINHEIT_TEST_CACHE") {
        candidates.push(PathBuf::from(root).join(SUB));
    }
    candidates.push(manifest.join("tests/cache").join(SUB));
    if let Ok(out) = std::process::Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .current_dir(&manifest)
        .output()
        && let Some(main) = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).parent()
    {
        candidates.push(main.join("crates/einheit/tests/cache").join(SUB));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Arm 6: gr4x6 (MIPLIB, a fixed-charge transportation model, optimum 202.35) with propagation
/// on, at one racer with the node handle on and off. A continuous bound widened past the value
/// its rows force once let the LP sit at a flow of `1.02e-6` with a fixed indicator basic at
/// `3e-8` — inside the LP's tolerance, integral within `int_tol` — and the incumbent check, which
/// snaps the indicator to 0, rejected the leaf: the search proved 206.5.
#[test]
fn gr4x6_proves_its_optimum_with_propagation() {
    let Some(path) = find_gr4x6() else {
        let note = "node-lp-work/gr4x6.mps not found in the test instance cache — run `cargo run \
                    -p einheit --example fetch_test_instances` (or set EINHEIT_TEST_CACHE)";
        assert!(
            std::env::var_os("EINHEIT_GATE_REQUIRE_INSTANCES").is_none(),
            "{note}; EINHEIT_GATE_REQUIRE_INSTANCES is set, so this is a failure, not a skip"
        );
        eprintln!("SKIPPED: {note}");
        return;
    };
    let lp = parse_mps(&std::fs::read_to_string(&path).expect("read")).expect("parse");
    for node_handle in [true, false] {
        let on = run(&lp, 1, true, false, node_handle);
        assert_eq!(on.status, mip::Status::Optimal, "handle {node_handle}");
        assert!(
            (on.objective - 202.35).abs() < 1e-6,
            "handle {node_handle}: {} against 202.35",
            on.objective
        );
        assert!(on.prop_root_tightenings > 0 && on.prop_tightenings > 0);
    }
}
