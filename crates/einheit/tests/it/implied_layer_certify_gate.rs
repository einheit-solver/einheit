//! **The implied column-bound layer certifies an admission from the live system.** Under
//! `ImpliedLayer::Admit` the implied-free predicate may admit a pivot on the layer's word — an
//! implied bound the propagation derived from some *other* row `k`. That word is only a proof that
//! the pivot's box is redundant if row `k`, in its **current** form, with the **explicit** boxes of
//! its current members, still implies the box at the moment the substitution drops it. A layer
//! bound is stored once and survives every later mutation of its source row (a substitution
//! rewrites the row; the column it was derived through may have left it), so the stored word can
//! outlive its premise — and a box that nothing enforces gets dropped: the reduced model is a
//! relaxation and the optimum is wrong (sierra 12.50M against the published 15.39M).
//!
//! The fixture below is the smallest shape that does it: two columns whose upper bounds certify
//! each other through two rows (`x1 ≤ 4` from `r_a` via `x2 ≤ 4`; `x2 ≤ 4` from `r_c` via
//! `x1 ≤ 4`), a third row that turns `x1` into a definition once its box is dropped, and a
//! substitution order that consumes `x1` before `r_c` is looked at again — after which `r_c` no
//! longer contains `x2` at all, while the layer still quotes it as `x2`'s certifier. The published
//! optimum is `−4`; a relaxation that loses both boxes reads `−50`.
//!
//! Two arms must agree with the carry: `Admit` (the fixed admission refuses the stale word and
//! falls back to the row-local derivation, which cannot certify `x2` on its pivot row) and `Off`.

use einheit::lp::presolve::{DefaultPresolve, ImpliedLayer, PresolveStatus, Presolver};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::model::mps::parse_mps;
use einheit::model::{Model, Sense};

use crate::common;
use common::find_in_cache;

const INF: f64 = f64::INFINITY;
const OPT_TOL: f64 = 1e-6;

/// Dense rows `lo ≤ coeffs·x ≤ hi` + per-column boxes → CSC `Model`.
fn build(obj: &[f64], col_bounds: &[(f64, f64)], rows: &[(Vec<f64>, f64, f64)]) -> Model {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Model {
        name: "implied-layer-certify-gate".into(),
        sense: Sense::Minimize,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_bounds.iter().map(|b| b.0).collect(),
        col_upper: col_bounds.iter().map(|b| b.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// ```text
/// columns: x1 (−∞, 4]  x2 (−∞, 4]  w (−∞, 4]  s, t, t3 [0, ½]  p, q, u, v, y, z [0, 100]
/// r_b: x1 + p + q  = 100     x1's definition — its row-local derivation reads x1 ≤ 100, no proof
/// r_d: x2 + u + v  = 50      x2's definition
/// r_e: w + y + z   = 60      w's definition
/// r_a: x1 − x2 + s ≤ 0       x1 ≤ x2 − s ≤ 4   (certifies x1's upper from x2's box)
/// r_c: x2 − w + t  ≤ 0       x2 ≤ w − t ≤ 4    (certifies x2's upper from w's box)
/// r_w: w − x1 + t3 ≤ 0       w ≤ x1 − t3 ≤ 4   (certifies w's upper from x1's box)
/// r_f: s + t + t3 + p + q + u + v + y + z ≤ 250   (no helper is a singleton column)
/// min −x1
/// ```
/// The certifiers are inequalities, so none of them can be a pivot row: every admission goes
/// through the layer. `x1` is admitted on `r_b` (sound then: `r_a` and `x2`'s box imply it),
/// `x2` on `r_d` (sound then: `r_c` and `w`'s box), and `w` on `r_e` on `r_w`'s stored word —
/// which `x1`'s box, now dropped, no longer backs: `r_w` reads `w ≤ 100 − p − q − t3`. Three
/// boxes gone, the relaxation reads `−50`; the published optimum is `−4` (`x1 ≤ x2 ≤ w ≤ x1`).
fn mutual_certificate_lp() -> Model {
    //           x1    x2    w     s    t    t3   p    q    u    v    y    z
    let bx = |lo: f64, hi: f64| (lo, hi);
    build(
        &[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        &[
            bx(-INF, 4.0),
            bx(-INF, 4.0),
            bx(-INF, 4.0),
            bx(0.0, 0.5),
            bx(0.0, 0.5),
            bx(0.0, 0.5),
            bx(0.0, 100.0),
            bx(0.0, 100.0),
            bx(0.0, 100.0),
            bx(0.0, 100.0),
            bx(0.0, 100.0),
            bx(0.0, 100.0),
        ],
        &[
            (
                vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                100.0,
                100.0,
            ), // r_b
            (
                vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                50.0,
                50.0,
            ), // r_d
            (
                vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                60.0,
                60.0,
            ), // r_e
            (
                vec![1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                -INF,
                0.0,
            ), // r_a
            (
                vec![0.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                -INF,
                0.0,
            ), // r_c
            (
                vec![-1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                -INF,
                0.0,
            ), // r_w
            (
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                -INF,
                250.0,
            ), // r_f
        ],
    )
}

/// The same shape without the cycle: `x1 ≤ 4` is certified by `r_a` from `x2`'s box, and `x2`
/// keeps an explicit finite box nothing can drop. The layer's word is valid at every moment, the
/// row-local derivation on `r_b` cannot see it, so `Admit` must substitute `x1` where `Off`
/// cannot — the fix refuses stale certificates, not certificates.
///
/// ```text
/// r_b: x1 + p + q  = 100     r_a: x1 − x2 + s ≤ 0     r_f: s + p + q ≤ 250
/// x1 (−∞, 4]  x2 [−10, 4]  s [0, ½]  p, q [0, 100]        min −x1   →  −4
/// ```
fn valid_certificate_lp() -> Model {
    //           x1    x2    s    p    q
    build(
        &[-1.0, 0.0, 0.0, 0.0, 0.0],
        &[
            (-INF, 4.0),
            (-10.0, 4.0),
            (0.0, 0.5),
            (0.0, 100.0),
            (0.0, 100.0),
        ],
        &[
            (vec![1.0, 0.0, 0.0, 1.0, 1.0], 100.0, 100.0), // r_b
            (vec![1.0, -1.0, 1.0, 0.0, 0.0], -INF, 0.0),   // r_a
            (vec![0.0, 0.0, 1.0, 1.0, 1.0], -INF, 250.0),  // r_f
        ],
    )
}

fn reduce(p: &DefaultPresolve, lp: &Model) -> (usize, usize, f64) {
    let res = p.presolve(lp);
    match res.status {
        PresolveStatus::Reduced => {
            let opts = Options {
                presolve: PresolveMode::Off,
                ..Options::default()
            };
            let sol = solve(&res.model, &opts);
            assert_eq!(
                sol.status,
                Status::Optimal,
                "reduced model must solve to Optimal"
            );
            (res.model.num_rows(), res.model.num_cols(), sol.objective)
        }
        other => panic!("fixture must reduce, not conclude ({other:?})"),
    }
}

#[test]
fn the_layer_refuses_a_certificate_whose_premise_was_dropped() {
    let lp = mutual_certificate_lp();
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let raw = solve(&lp, &opts);
    assert_eq!(raw.status, Status::Optimal);
    assert!(
        (raw.objective + 4.0).abs() < OPT_TOL,
        "the fixture's optimum is −4, read {}",
        raw.objective
    );
    for layer in [ImpliedLayer::Off, ImpliedLayer::Admit] {
        let p = DefaultPresolve::shipped().implied_layer(layer);
        let (_, _, obj) = reduce(&p, &lp);
        assert!(
            (obj + 4.0).abs() < OPT_TOL,
            "{layer:?}: the reduced model reads {obj}, the published optimum is −4 — a box was dropped that nothing enforces"
        );
    }
}

#[test]
fn a_certificate_that_still_holds_is_admitted() {
    let lp = valid_certificate_lp();
    let off = reduce(
        &DefaultPresolve::shipped().implied_layer(ImpliedLayer::Off),
        &lp,
    );
    let admit = reduce(
        &DefaultPresolve::shipped().implied_layer(ImpliedLayer::Admit),
        &lp,
    );
    assert!((off.2 + 4.0).abs() < OPT_TOL, "Off optimum {}", off.2);
    assert!((admit.2 + 4.0).abs() < OPT_TOL, "Admit optimum {}", admit.2);
    assert!(
        admit.1 < off.1,
        "Admit must substitute x1 on r_a's certificate (Off {:?} vs Admit {:?} rows/cols) — non-vacuity",
        (off.0, off.1),
        (admit.0, admit.1)
    );
}

/// The incident pins: the three Netlib cells the same-day Circuit re-stand caught (published
/// optima; `pilotnov`'s wrong point was bound-infeasible rather than a wrong objective, so the
/// objective check carries it only with the two others).
const NETLIB_PINS: &[(&str, f64)] = &[
    ("sierra.mps", 1.539_436_218_4e7),
    ("d2q06c.mps", 1.227_841e5),
];

#[test]
#[ignore = "cache-only instances (Netlib sierra, d2q06c); nightly --run-ignored all"]
fn the_incident_cells_land_the_published_optimum_under_admit() {
    for &(name, published) in NETLIB_PINS {
        let path = find_in_cache("netlib", name).unwrap_or_else(|| {
            panic!(
                "{name} is not in the test cache (EINHEIT_TEST_CACHE) — run fetch_test_instances"
            )
        });
        let text = std::fs::read_to_string(&path).expect("fixture readable");
        let lp = parse_mps(&text).expect("fixture parses");
        let p = DefaultPresolve::shipped().implied_layer(ImpliedLayer::Admit);
        let res = p.presolve(&lp);
        assert_eq!(res.status, PresolveStatus::Reduced, "{name}");
        let opts = Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let sol = solve(&res.model, &opts);
        assert_eq!(sol.status, Status::Optimal, "{name}");
        assert!(
            ((sol.objective - published) / published).abs() < 1e-6,
            "{name} under Admit: {} is not the published {published}",
            sol.objective
        );
    }
}

/// **The dominated rule reads a certified-redundant side as absent.** The field's reading: a
/// strictly implied primal bound is ignored in the column's dual constraint, so the column bounds
/// the row dual as a one-sided column would. On a `≥` row that is a same-side tightening —
/// `y ≥ c_j` — and every cheaper column on the row becomes dominated at its upper bound. That is
/// the cascade the field's rule log names on atrato (every column boxed, 602 fixed).
///
/// ```text
/// r0: x_j + x_k + s ≥ 1       j [0, 10] cost 2 — r0 implies x_j ≥ 1 − 0.4 − 0.4 = 0.2 ≥ 0, so
///                              its lower bound is redundant: y_0 ≥ 2
///                              s [0, 0.4] cost 1 — d_s = 1 − y_0 ≤ −1: dominated, fixed at 0.4
///                              k [0, 0.4] cost 3 — d_k = 3 − y_0: undetermined, stays
/// min 2 x_j + 3 x_k + s  →  s = 0.4, x_j = 0.6: 1.6
/// ```
fn redundant_side_dominance_lp() -> Model {
    //           x_j   x_k   s
    build(
        &[2.0, 3.0, 1.0],
        &[(0.0, 10.0), (0.0, 0.4), (0.0, 0.4)],
        &[(vec![1.0, 1.0, 1.0], 1.0, INF)],
    )
}

#[test]
fn a_certified_redundant_side_makes_the_cheaper_column_dominated() {
    let lp = redundant_side_dominance_lp();
    for (layer, fixes) in [(ImpliedLayer::Off, 0u32), (ImpliedLayer::Admit, 1u32)] {
        // the dominated rule's reading in isolation: with the pin on, `y_0 ≥ 2` would turn r0
        // into an equation first and the dominance would have nothing to read
        let p = DefaultPresolve::shipped()
            .implied_layer(layer)
            .dual_pin(false);
        let res = p.presolve(&lp);
        assert_eq!(
            res.dominated_columns, fixes,
            "{layer:?}: the rule must fix exactly {fixes} column(s) (Off has no certified side to read; Admit reads x_j's redundant lower bound)"
        );
        let (_, _, obj) = reduce(&p, &lp);
        assert!(
            (obj - 1.6).abs() < OPT_TOL,
            "{layer:?}: optimum {obj} != 1.6"
        );
    }
}

/// **The pin gets a turn after propagation under the layer.** atrato's shape in miniature: a
/// costed singleton `s ∈ [0, 1]` on `x + y − 4·s ≤ 0` with `x, y ∈ [0, 1]`. The row implies
/// `s ≥ 0` — its lower bound is redundant — so under the layer `s`'s dual constraint reads
/// `−4·y_r ≥ c_s`, the row dual is strictly negative, and the row is tight at 0: an implied
/// equation the dual pin converts. Through the equation `s = (x + y)/4 ≤ 1/2` is implied free
/// and the substitution eliminates it; the top-of-pass pin cannot see any of this because the
/// layer is empty before the pass's propagation. Optimum: min x + y + 3s with `s ≥ (x+y)/4` and
/// the coupling row `x + y ≥ 1` → `x + y = 1`, `s = 1/4`: `1.75`.
///
/// ```text
/// r0: x + y − 4 s ≤ 0     r1: x + y ≥ 1     r2: x + y + t ≤ 5 (t keeps x, y off the singleton rules)
/// x, y [0, 1]  s [0, 1] cost 3  t [0, 5] cost 0.1
/// ```
fn implied_equation_lp() -> Model {
    //           x    y    s     t
    build(
        &[1.0, 1.0, 3.0, 0.1],
        &[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 5.0)],
        &[
            (vec![1.0, 1.0, -4.0, 0.0], -INF, 0.0), // r0
            (vec![1.0, 1.0, 0.0, 0.0], 1.0, INF),   // r1
            (vec![1.0, 1.0, 0.0, 1.0], -INF, 5.0),  // r2
        ],
    )
}

#[test]
fn the_layer_fed_pin_turns_the_singletons_row_into_an_equation() {
    let lp = implied_equation_lp();
    let raw = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    assert_eq!(raw.status, Status::Optimal);
    assert!(
        (raw.objective - 1.75).abs() < OPT_TOL,
        "raw {}",
        raw.objective
    );
    let off = DefaultPresolve::shipped()
        .dual_pin(true)
        .implied_layer(ImpliedLayer::Off);
    let admit = DefaultPresolve::shipped()
        .dual_pin(true)
        .implied_layer(ImpliedLayer::Admit);
    let r_off = off.presolve(&lp);
    let r_admit = admit.presolve(&lp);
    assert_eq!(
        r_off.pinned_rows, 0,
        "without the layer s is boxed and pins nothing"
    );
    assert_eq!(
        r_admit.pinned_rows, 1,
        "the layer-fed pin converts r0 (the top-of-pass pin ran on an empty layer)"
    );
    let (_, _, obj) = reduce(&admit, &lp);
    assert!((obj - 1.75).abs() < OPT_TOL, "Admit optimum {obj}");
    assert!(
        r_admit.model.num_cols() < r_off.model.num_cols(),
        "through the equation s is implied free and substituted ({} vs {} cols)",
        r_admit.model.num_cols(),
        r_off.model.num_cols()
    );
}
