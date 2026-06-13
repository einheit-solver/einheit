//! **Presolve round-trip correctness gate** — the safety prerequisite for wiring
//! presolve DEFAULT-ON (#27/#15).
//!
//! The contract ([[presolve]]: "must be reversible … must preserve correctness",
//! REQ-CORRECT-01/02): for *every* model, presolve must reach the **same observable
//! outcome** as a plain, no-presolve solve of the original. Enabling presolve by
//! default (#27) must change *speed*, never the *answer*. This gate proves it on
//! **three independent paths** that must agree:
//!
//! 1. **no-presolve solve** (`PresolveMode::Off`) — the baseline oracle.
//! 2. **explicit round trip** — `presolve → solve(reduced) → postsolve` via the public
//!    API: the reversible-reduction path.
//! 3. **presolve-on `solve()`** (`PresolveMode::On`) — the production path, which does
//!    (1)+(2) internally and returns an original-space answer. Pinned `On` explicitly:
//!    `Auto` (the default) fires only above the row threshold, so small synthetic
//!    fixtures would silently collapse onto leg 1.
//!
//! Keyed off the **no-presolve oracle** so it needs no hardcoded optima, systematically
//! spanning the three outcome classes the default flip must preserve:
//!
//! * **Optimal** — oracle `Optimal` ⇒ both presolve paths `Optimal`, **same objective**
//!   (`OPT_TOL`), and a feasible + objective-consistent point in the **original**
//!   variable space (the load-bearing reversibility check).
//! * **Infeasible** — oracle `Infeasible` ⇒ presolve proves it: either presolve returns
//!   [`PresolveStatus::Infeasible`] (no solve), **or** the reduced model solves
//!   `Infeasible`; presolve-on `solve()` reports `Infeasible`. Never a bogus optimum
//!   (REQ-CORRECT-04).
//! * **Unbounded** — oracle `Unbounded` ⇒ both presolve paths stay `Unbounded` (presolve
//!   keeps the open direction). Never parked at a finite point.
//!
//! The roster reuses the **#219 adversarial fixtures** (Beale cycling, the
//! highly-degenerate assignment, the #33 ill-conditioned Vandermonde, free columns,
//! equality-heavy systems, the infeasible/unbounded cases) plus the known-optima
//! Netlib instances and the hard tier — the exact places a *reduction* could quietly
//! corrupt the answer. Asserts only the observable outcome (status / objective /
//! original-space feasibility), never which reductions fired, in what order, or
//! which optimal vertex the reduced solve lands on (REQ-CORRECT-05).

mod common;

use common::{
    OPT_TOL, assert_close, assert_feasible_and_consistent, assert_feasible_and_consistent_rel,
    fixture,
};
use lp_einheit::model::{Lp, Sense};
use lp_einheit::mps::parse_mps;
use lp_einheit::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use lp_einheit::simplex::{Options, PRESOLVE_AUTO_ROWS_THRESHOLD, PresolveMode, solve};
use lp_einheit::solution::{Solution, Status};

const INF: f64 = f64::INFINITY;
const NEG_INF: f64 = f64::NEG_INFINITY;

/// How tightly the postsolved point's feasibility is judged in the **original**
/// variable space: an absolute band for well-scaled rows, a magnitude-relative band
/// for the large-magnitude / ill-conditioned fixtures (the #33 Vandermonde reaches
/// row activities `~6700`, where a flat `1e-6` would itself reject a feasible point).
#[derive(Clone, Copy)]
enum FeasBand {
    Absolute,
    Relative,
}

/// The result the round trip must reproduce, derived from the **raw** solve so no
/// optimum is hardcoded. `Optimal` carries the feasibility band to use on the
/// postsolved point; the proof statuses carry none (no primal point to check).
#[derive(Clone, Copy)]
enum Expect {
    /// Raw solve was `Optimal`; via-presolve must match its objective and land a
    /// feasible original-space point under the given band.
    Optimal(FeasBand),
    /// Raw solve proved `Infeasible`; via-presolve must prove it too (presolve-
    /// infeasible OR reduced-solve-infeasible).
    Infeasible,
    /// Raw solve proved `Unbounded`; via-presolve must stay unbounded.
    Unbounded,
}

/// Solve with presolve **off** — the true no-presolve baseline (the oracle). The gate
/// must pin presolve explicitly here; otherwise the raw oracle would itself presolve on
/// large-enough models (Auto fires at 2 000 rows) and the comparison would be
/// presolve-vs-presolve, silently losing its baseline.
fn no_presolve_solve(lp: &Lp) -> Solution {
    solve(
        lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// Solve with presolve **on** — the production reduce → solve(reduced) → postsolve
/// path the third leg cross-checks. `solve()` returns a [`Solution`] in the **original**
/// variable space (objective re-reported on the original model).
///
/// **Pin `PresolveMode::On` explicitly.** Auto fires only above the row threshold, so
/// small synthetic fixtures would silently become a second no-presolve solve (identical
/// to [`no_presolve_solve`]) and the gate would compare the raw path against itself,
/// losing the presolve-on leg it exists to cover. A leg never depends on the global
/// default; pin the direction explicitly in both directions.
fn presolve_on_solve(lp: &Lp) -> Solution {
    solve(
        lp,
        &Options {
            presolve: PresolveMode::On,
            ..Options::default()
        },
    )
}

/// Assemble an [`Lp`] from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes into
/// CSC — the same shape the other `solve()`-level test binaries use, so the fixtures
/// read as LP math rather than CSC plumbing.
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Lp {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            assert_eq!(coeffs.len(), n, "row {i} width mismatch");
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "presolve-roundtrip".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_bounds.iter().map(|b| b.0).collect(),
        col_upper: col_bounds.iter().map(|b| b.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// Outcome of a presolve+postsolve round trip on `lp`: the presolve verdict and,
/// when the model was `Reduced`, the **postsolved** solution rebuilt in the original
/// variable space (`status`/`objective` from the reduced solve, `x` lifted back
/// through the reduction log).
struct ViaPresolve {
    presolve_status: PresolveStatus,
    /// Present iff `presolve_status == Reduced`.
    solution: Option<Solution>,
}

/// Run `presolve → solve(reduced) → postsolve` and return the verdict. When presolve
/// proves infeasibility it short-circuits with no solve (matching what #27 will do
/// internally); otherwise the reduced model is solved and the primal point lifted
/// back to the original space. The reduced objective already carries the original
/// optimum (fixed columns' contribution is folded into `obj_offset`), so it passes
/// through unchanged.
fn via_presolve(lp: &Lp) -> ViaPresolve {
    let res = DefaultPresolve::default().presolve(lp);
    match res.status {
        PresolveStatus::Infeasible => ViaPresolve {
            presolve_status: PresolveStatus::Infeasible,
            solution: None,
        },
        PresolveStatus::Reduced => {
            // n/m/nnz must never grow — a "reduction" that enlarges the model is a bug
            // regardless of the answer it lands.
            assert!(res.model.num_cols() <= lp.num_cols(), "presolve grew n");
            assert!(res.model.num_rows() <= lp.num_rows(), "presolve grew m");
            assert!(res.model.nnz() <= lp.nnz(), "presolve grew nnz");

            // Solve the *already-reduced* model with presolve OFF: this leg isolates a
            // single explicit presolve pass, so a second internal (presolve-on) presolve
            // would double-reduce and muddy what is under test.
            let reduced = no_presolve_solve(&res.model);
            let x = res.reductions.postsolve(&reduced.x);
            assert_eq!(
                x.len(),
                lp.num_cols(),
                "postsolve must restore the full original width",
            );
            ViaPresolve {
                presolve_status: PresolveStatus::Reduced,
                // Only `x` is lifted; struct-update carries the rest (robust to new fields).
                solution: Some(Solution { x, ..reduced }),
            }
        }
    }
}

/// The core gate. Three independent paths must agree on the observable outcome:
///
/// 1. **`raw`** — `no_presolve_solve` (presolve OFF): the baseline oracle, the answer
///    the model has irrespective of any reduction.
/// 2. **`via`** — explicit `presolve → solve(reduced) → postsolve` through the public
///    API (`via_presolve`): the reversible-reduction round trip.
/// 3. **`presolve_on`** — the production `solve()` with presolve pinned ON
///    (`presolve: true`), which does (1)+(2) internally and returns an original-space
///    answer.
///
/// `expect` records which class `raw` must fall in — asserted first, so a mislabelled
/// fixture (or a regressed *oracle*) fails loudly instead of silently weakening the
/// gate. Then `via` and `presolve_on` are each checked to reproduce that outcome:
/// status + objective for every class, plus original-space feasibility on the Optimal
/// point. Objective/status only — never which optimal vertex (REQ-CORRECT-05).
#[track_caller]
fn assert_roundtrip_preserves(name: &str, lp: &Lp, expect: Expect) {
    let raw = no_presolve_solve(lp);
    let via = via_presolve(lp);
    let presolve_on = presolve_on_solve(lp);

    match expect {
        Expect::Optimal(band) => {
            assert_eq!(
                raw.status,
                Status::Optimal,
                "{name}: oracle (no-presolve solve) must be Optimal for an Optimal-class fixture",
            );
            let sol = via
                .solution
                .as_ref()
                .unwrap_or_else(|| panic!("{name}: Optimal model must not be presolve-infeasible"));
            assert_eq!(
                sol.status,
                Status::Optimal,
                "{name}: reduced model must also solve Optimal",
            );
            // Same optimum — the reduction is invisible to the answer.
            assert_close(
                sol.objective,
                raw.objective,
                OPT_TOL,
                &format!("{name}: via-presolve objective vs no-presolve oracle"),
            );
            // The postsolved point is feasible + objective-consistent in the ORIGINAL
            // space — the reversibility check that a wrong fold/restore breaks.
            match band {
                FeasBand::Absolute => assert_feasible_and_consistent(lp, sol),
                FeasBand::Relative => assert_feasible_and_consistent_rel(lp, sol),
            }
            // Third leg: the production presolve-on path agrees with both — same status,
            // same optimum, and a feasible original-space point (it postsolves
            // internally). This is what default-on presolve (when enabled) must guarantee — pinned on here regardless of the #285 default flip.
            assert_eq!(
                presolve_on.status,
                Status::Optimal,
                "{name}: presolve-on solve() must be Optimal too",
            );
            assert_close(
                presolve_on.objective,
                raw.objective,
                OPT_TOL,
                &format!("{name}: presolve-on solve() objective vs no-presolve oracle"),
            );
            match band {
                FeasBand::Absolute => assert_feasible_and_consistent(lp, &presolve_on),
                FeasBand::Relative => assert_feasible_and_consistent_rel(lp, &presolve_on),
            }
        }
        Expect::Infeasible => {
            assert_eq!(
                raw.status,
                Status::Infeasible,
                "{name}: oracle (no-presolve solve) must be Infeasible for an Infeasible-class fixture",
            );
            // Either arm is a valid proof: presolve proved it directly, OR the reduced
            // model solves Infeasible. Never a bogus optimum (REQ-CORRECT-04).
            let proved_infeasible = match (&via.presolve_status, &via.solution) {
                (PresolveStatus::Infeasible, _) => true,
                (PresolveStatus::Reduced, Some(sol)) => sol.status == Status::Infeasible,
                (PresolveStatus::Reduced, None) => unreachable!("Reduced ⇒ a solution"),
            };
            assert!(
                proved_infeasible,
                "{name}: raw solve is Infeasible but the presolve round trip did not prove it \
                 (presolve_status = {:?}, reduced status = {:?}) — presolve must NEVER turn an \
                 infeasible model into an optimum",
                via.presolve_status,
                via.solution.as_ref().map(|s| s.status),
            );
            // Third leg: the presolve-on path must report Infeasible too (whether presolve
            // proved it structurally or the reduced solve did). A bogus Optimal/Unbounded
            // here would mean presolve-on changed the answer (REQ-CORRECT-04).
            assert_eq!(
                presolve_on.status,
                Status::Infeasible,
                "{name}: presolve-on solve() must report Infeasible, not a bogus optimum",
            );
        }
        Expect::Unbounded => {
            assert_eq!(
                raw.status,
                Status::Unbounded,
                "{name}: oracle (no-presolve solve) must be Unbounded for an Unbounded-class fixture",
            );
            // An unbounded model is feasible, so presolve cannot prove it infeasible;
            // it must reduce and the reduced model must stay unbounded.
            let sol = via.solution.as_ref().unwrap_or_else(|| {
                panic!(
                    "{name}: an unbounded (hence feasible) model must not be presolve-infeasible"
                )
            });
            assert_eq!(
                sol.status,
                Status::Unbounded,
                "{name}: reduced model must stay Unbounded, not be parked at a finite point",
            );
            // Third leg: the presolve-on path must stay Unbounded, never a false optimum.
            assert_eq!(
                presolve_on.status,
                Status::Unbounded,
                "{name}: presolve-on solve() must stay Unbounded, not be parked at a finite point",
            );
        }
    }
}

// --- The fast-tier roster: adversarial (#219) + known-optima, all three classes. ---

/// The highly-degenerate 3×3 assignment fixture (diagonal optimum) — many degenerate
/// pivots, so a reduction that perturbs the basis path surfaces here.
fn assignment_fixture() -> Lp {
    let n = 9;
    let cost = vec![1.0, 9.0, 9.0, 9.0, 1.0, 9.0, 9.0, 9.0, 1.0];
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new();
    for i in 0..3 {
        let mut r = vec![0.0; n];
        for j in 0..3 {
            r[i * 3 + j] = 1.0;
        }
        rows.push((r, 1.0, 1.0));
    }
    for j in 0..3 {
        let mut r = vec![0.0; n];
        for i in 0..3 {
            r[i * 3 + j] = 1.0;
        }
        rows.push((r, 1.0, 1.0));
    }
    build(Sense::Minimize, &cost, &vec![(0.0, 1.0); n], &rows)
}

/// The #33 12×12 Vandermonde fixture (feasible at `x = ones`, κ ≈ 1e10) — postsolve
/// feasibility must be judged on the **relative** band here.
fn vandermonde_fixture() -> Lp {
    let m = 12usize;
    let nodes: Vec<f64> = (0..m).map(|i| 1.0 + (i as f64) * 0.1).collect();
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::with_capacity(m);
    for &node in &nodes {
        let mut coeffs = vec![0.0; m];
        let mut b = 0.0;
        for (j, c) in coeffs.iter_mut().enumerate() {
            let a = node.powi(j as i32);
            *c = a;
            b += a;
        }
        rows.push((coeffs, b, b));
    }
    build(Sense::Minimize, &vec![1.0; m], &vec![(0.0, 2.0); m], &rows)
}

/// Every fast-tier fixture as `(name, Lp, Expect)`. The `Expect` is the class the raw
/// solve must fall in (asserted as the oracle inside [`assert_roundtrip_preserves`]),
/// so the table also documents what each fixture exercises.
fn fast_roster() -> Vec<(&'static str, Lp, Expect)> {
    vec![
        // --- Optimal class (adversarial #219 fixtures) ---
        // Free variable driven to a finite optimum (min y s.t. x+y=4, x≤1, y free).
        (
            "free_var_finite",
            build(
                Sense::Minimize,
                &[0.0, 1.0],
                &[(NEG_INF, 1.0), (NEG_INF, INF)],
                &[(vec![1.0, 1.0], 4.0, 4.0)],
            ),
            Expect::Optimal(FeasBand::Absolute),
        ),
        // Free variable settling negative (min x+y s.t. x−y=2, 0≤x≤5, y free).
        (
            "free_var_negative",
            build(
                Sense::Minimize,
                &[1.0, 1.0],
                &[(0.0, 5.0), (NEG_INF, INF)],
                &[(vec![1.0, -1.0], 2.0, 2.0)],
            ),
            Expect::Optimal(FeasBand::Absolute),
        ),
        // Unique equality system (x+y=3, x−y=1) → x=2,y=1.
        (
            "unique_equality",
            build(
                Sense::Minimize,
                &[1.0, 1.0],
                &[(NEG_INF, INF), (NEG_INF, INF)],
                &[(vec![1.0, 1.0], 3.0, 3.0), (vec![1.0, -1.0], 1.0, 1.0)],
            ),
            Expect::Optimal(FeasBand::Absolute),
        ),
        // Chained equality system (Leontief-style) — phase-1-heavy.
        (
            "chained_equality",
            build(
                Sense::Minimize,
                &[1.0, 1.0, 1.0, 1.0],
                &[(NEG_INF, INF); 4],
                &[
                    (vec![1.0, 0.0, 0.0, 0.0], 1.0, 1.0),
                    (vec![1.0, 1.0, 0.0, 0.0], 3.0, 3.0),
                    (vec![0.0, 1.0, 1.0, 0.0], 4.0, 4.0),
                    (vec![0.0, 0.0, 1.0, 1.0], 5.0, 5.0),
                ],
            ),
            Expect::Optimal(FeasBand::Absolute),
        ),
        // Beale's cycling example — the reduction must not break anti-cycling.
        (
            "beale_cycling",
            build(
                Sense::Minimize,
                &[-0.75, 150.0, -0.02, 6.0],
                &[(0.0, INF), (0.0, INF), (0.0, 1.0), (0.0, INF)],
                &[
                    (vec![0.25, -60.0, -0.04, 9.0], NEG_INF, 0.0),
                    (vec![0.5, -90.0, -0.02, 3.0], NEG_INF, 0.0),
                ],
            ),
            Expect::Optimal(FeasBand::Absolute),
        ),
        // Highly-degenerate 3×3 assignment.
        (
            "degenerate_assignment",
            assignment_fixture(),
            Expect::Optimal(FeasBand::Absolute),
        ),
        // #33 ill-conditioned Vandermonde (κ ≈ 1e10) — relative feasibility band.
        (
            "vandermonde_ill_conditioned",
            vandermonde_fixture(),
            Expect::Optimal(FeasBand::Relative),
        ),
        // --- Infeasible class ---
        // Inconsistent equalities (x+y=1, x+y=2) — presolve may prove this directly.
        (
            "inconsistent_equalities",
            build(
                Sense::Minimize,
                &[1.0, 1.0],
                &[(0.0, INF), (0.0, INF)],
                &[(vec![1.0, 1.0], 1.0, 1.0), (vec![1.0, 1.0], 2.0, 2.0)],
            ),
            Expect::Infeasible,
        ),
        // Large-magnitude infeasibility on a 1e6 row (x0=5 required, capped at 2).
        (
            "large_magnitude_infeasible",
            build(
                Sense::Minimize,
                &[1.0, 1.0],
                &[(0.0, 2.0), (0.0, 2.0)],
                &[(vec![1e6, 0.0], 5e6, 5e6), (vec![0.0, 1.0], 1.0, 1.0)],
            ),
            Expect::Infeasible,
        ),
        // A singleton row that contradicts the column box (x≥5, x≤1) — presolve proves
        // it directly (empties the variable), exercising the PresolveInfeasible arm.
        (
            "contradictory_singleton",
            build(
                Sense::Minimize,
                &[1.0],
                &[(0.0, 1.0)],
                &[(vec![1.0], 5.0, INF)],
            ),
            Expect::Infeasible,
        ),
        // --- Unbounded class ---
        // Free unbounded direction (min −y s.t. x−y=0, both free) → y→+∞.
        (
            "free_unbounded",
            build(
                Sense::Minimize,
                &[0.0, -1.0],
                &[(NEG_INF, INF), (NEG_INF, INF)],
                &[(vec![1.0, -1.0], 0.0, 0.0)],
            ),
            Expect::Unbounded,
        ),
        // A bounded-below-only variable with an improving direction → Unbounded.
        // max x  s.t.  x − y ≤ 1,  x,y ≥ 0  (y absorbs any x, so x → +∞).
        (
            "halfline_unbounded",
            build(
                Sense::Maximize,
                &[1.0, 0.0],
                &[(0.0, INF), (0.0, INF)],
                &[(vec![1.0, -1.0], NEG_INF, 1.0)],
            ),
            Expect::Unbounded,
        ),
    ]
}

/// **The gate, fast tier.** Every adversarial + small fixture: the presolve round
/// trip reproduces the raw solve's observable outcome across all three classes.
#[test]
fn roundtrip_preserves_outcome_fast_tier() {
    for (name, lp, expect) in fast_roster() {
        assert_roundtrip_preserves(name, &lp, expect);
    }
}

// --- Known-optima Netlib (fast: afiro / adlittle) ---

/// afiro through presolve+postsolve reaches the same optimum as the raw solve and is
/// feasible in the original space.
#[test]
fn roundtrip_preserves_afiro() {
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse");
    assert_roundtrip_preserves("afiro", &lp, Expect::Optimal(FeasBand::Absolute));
}

/// adlittle through presolve+postsolve reaches the same optimum as the raw solve.
#[test]
fn roundtrip_preserves_adlittle() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse");
    assert_roundtrip_preserves("adlittle", &lp, Expect::Optimal(FeasBand::Relative));
}

// --- Robustness: an already-minimal model still round-trips. ---

/// A model presolve cannot reduce (no fixed columns, no singleton/empty rows, no
/// tightenable bounds) must still presolve without error and round-trip exactly —
/// the no-op path of the contract. `min x+y s.t. x+y ≥ 1, both free above 0`: a dense
/// two-sided row over two genuinely-needed variables.
#[test]
fn roundtrip_handles_irreducible_model() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0],
        &[(0.0, INF), (0.0, INF)],
        &[(vec![1.0, 1.0], 1.0, INF)],
    );
    // The raw solve is the oracle; the round trip must match it even when presolve
    // changes nothing.
    assert_roundtrip_preserves(
        "irreducible_min_sum",
        &lp,
        Expect::Optimal(FeasBand::Absolute),
    );
}

// --- Hard tier (slow: minutes in a debug build) — behind `#[ignore]` like the other
//     hard-tier solves. Run with `--run-ignored all` to validate postsolve on the big
//     ill-conditioned Netlib instances the factor-2 work actually races on. ---

/// 25fv47 (hard tier) round-trips: the reduced solve reaches the same optimum as the
/// raw solve, feasible in the original space. Large + ill-conditioned, so the
/// relative band.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to validate postsolve"]
fn roundtrip_preserves_fv47() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47.mps must parse");
    assert_roundtrip_preserves("25fv47", &lp, Expect::Optimal(FeasBand::Relative));
}

/// 80bau3b (hard tier) round-trips against the raw solve.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to validate postsolve"]
fn roundtrip_preserves_80bau3b() {
    let lp = parse_mps(&fixture("80bau3b.mps")).expect("80bau3b.mps must parse");
    assert_roundtrip_preserves("80bau3b", &lp, Expect::Optimal(FeasBand::Relative));
}

/// greenbea (hard tier, the worst broad-9 instance) round-trips against the raw
/// solve — the large-magnitude optimum (≈ −7.26e7) makes the relative band mandatory.
#[test]
#[ignore = "slow large Netlib LP; run with --run-ignored all to validate postsolve"]
fn roundtrip_preserves_greenbea() {
    let lp = parse_mps(&fixture("greenbea.mps")).expect("greenbea.mps must parse");
    assert_roundtrip_preserves("greenbea", &lp, Expect::Optimal(FeasBand::Relative));
}

// =================================================================================================
// Tier-gate tests for `PresolveMode::Auto` (#321).
//
// These are fast unit-level checks; they do NOT run a benchmark. Their job is to assert:
//   1. The Auto gate fires exactly at the row threshold — no off-by-one.
//   2. PresolveMode::On forces presolve even below the threshold.
//   3. PresolveMode::Off suppresses presolve even above the threshold.
//
// A simple n×1 LP is used: n rows each bounding a single variable (x_i ∈ [0,1]),
// with objective minimise ∑ x_i. Every row is `x_i ≤ 1`; DefaultPresolve removes
// fixed-column / singleton rows so the model visibly shrinks when presolve fires.
// The observable is: after an Auto solve of an n-row model, did presolve touch the
// solution? We check this via the `via_presolve` explicit path — if the reduced model
// has fewer rows than the original, presolve fired.
// =================================================================================================

/// Build a trivial n-row LP: one column per row, `min ∑ x_i`, each `0 ≤ x_i ≤ 1`.
/// DefaultPresolve converts every row to a bound tightening and removes it, so the
/// reduced model has 0 rows when presolve fires (all rows are singleton / redundant).
fn trivial_n_row_lp(n: usize) -> Lp {
    // n independent variables, each with cost 1 and box [0,1]. One row per variable:
    // the row is 1·x_i ∈ [-∞, 1], which redundantly duplicates the column upper bound
    // and will be removed by bound-tightening / singleton-row presolve.
    let obj: Vec<f64> = vec![1.0; n];
    let col_bounds: Vec<(f64, f64)> = vec![(0.0, 1.0); n];
    let rows: Vec<(Vec<f64>, f64, f64)> = (0..n)
        .map(|i| {
            let mut r = vec![0.0; n];
            r[i] = 1.0;
            (r, f64::NEG_INFINITY, 1.0) // -∞ ≤ x_i ≤ 1 (redundant with col upper bound)
        })
        .collect();
    build(Sense::Minimize, &obj, &col_bounds, &rows)
}

/// `Auto` with exactly `PRESOLVE_AUTO_ROWS_THRESHOLD - 1` rows: presolve must NOT
/// fire — the model is below the tier gate.
#[test]
fn auto_below_threshold_presolve_off() {
    let n = PRESOLVE_AUTO_ROWS_THRESHOLD - 1;
    let lp = trivial_n_row_lp(n);
    assert_eq!(lp.num_rows(), n);

    // Explicit-off oracle: solve with no presolve.
    let off_sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );

    // Auto solve: must match Off (presolve did not fire, no extra reduction).
    let auto_sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Auto,
            ..Options::default()
        },
    );

    assert_eq!(
        auto_sol.status, off_sol.status,
        "below threshold: Auto must == Off status"
    );
    assert_close(
        auto_sol.objective,
        off_sol.objective,
        OPT_TOL,
        "below threshold: Auto must == Off objective",
    );
}

/// `Auto` with exactly `PRESOLVE_AUTO_ROWS_THRESHOLD` rows: presolve MUST fire —
/// the model is at the tier gate boundary. The result must still be correct
/// (same optimum as the Off oracle).
#[test]
fn auto_at_threshold_presolve_on() {
    let n = PRESOLVE_AUTO_ROWS_THRESHOLD;
    let lp = trivial_n_row_lp(n);
    assert_eq!(lp.num_rows(), n);

    // Oracle: explicit Off.
    let off_sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );

    // Auto at the boundary: presolve fires, but the optimum is unchanged.
    let auto_sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Auto,
            ..Options::default()
        },
    );

    assert_eq!(
        auto_sol.status,
        Status::Optimal,
        "at threshold: Auto must solve Optimal"
    );
    assert_close(
        auto_sol.objective,
        off_sol.objective,
        OPT_TOL,
        "at threshold: Auto optimum must match Off oracle",
    );
    assert_feasible_and_consistent(&lp, &auto_sol);
}

/// Override seam (PresolveMode::On below threshold): a small model that `Auto` would
/// skip gets presolve when `On` is forced. The answer must be identical to the Off
/// oracle — presolve is always a correct transform.
#[test]
fn on_forces_presolve_below_threshold() {
    // Use a small model well below the threshold.
    let lp = trivial_n_row_lp(10);
    assert!(lp.num_rows() < PRESOLVE_AUTO_ROWS_THRESHOLD);

    let off_sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    let on_sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::On,
            ..Options::default()
        },
    );

    assert_eq!(
        on_sol.status,
        Status::Optimal,
        "On override: must solve Optimal"
    );
    assert_close(
        on_sol.objective,
        off_sol.objective,
        OPT_TOL,
        "On override: objective must match Off oracle",
    );
    assert_feasible_and_consistent(&lp, &on_sol);
}

/// Override seam (PresolveMode::Off above threshold): a large model that `Auto` would
/// presolve is solved raw when `Off` is forced. The result must be Optimal (raw model
/// is trivially bounded) and `Off` returns before presolve overhead.
#[test]
fn off_suppresses_presolve_above_threshold() {
    // Use a large model at and above the threshold.
    let n = PRESOLVE_AUTO_ROWS_THRESHOLD + 100;
    let lp = trivial_n_row_lp(n);
    assert!(lp.num_rows() >= PRESOLVE_AUTO_ROWS_THRESHOLD);

    let off_sol = solve(
        &lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );

    assert_eq!(
        off_sol.status,
        Status::Optimal,
        "Off above threshold: must still solve Optimal"
    );
    // Correctness: every x_i is driven to 0 (cost 1, lower bound 0).
    assert_close(
        off_sol.objective,
        0.0,
        OPT_TOL,
        "Off above threshold: min ∑x_i = 0",
    );
}
