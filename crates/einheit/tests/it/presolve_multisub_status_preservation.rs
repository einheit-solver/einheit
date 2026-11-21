//! **Multi-substitution presolve must preserve a solve's STATUS** — `Infeasible` / `Unbounded` are
//! proofs about the instance (REQ-CORRECT-04 (INFEASIBLE and UNBOUNDED are detected and reported
//! correctly, distinct from "no solution found within limits".)), and the multi-substitution
//! fixpoint only changes the *order* in which individually-sound equality substitutions are
//! applied, never the feasible set or the recession cone. So the end-to-end
//! `presolve → solve(reduced) → postsolve` pipeline MUST return the *same* status under
//! `lp.simplex.presolve.multi_sub` as under the carry's one-per-pass fixpoint — it may never turn
//! an infeasible model into a bogus "optimal", nor an unbounded one into a false proof. Modeled on
//! the scaling status-preservation test, which exists for the same reason: the Sprint-set
//! same-optimum gate only exercises `Optimal` instances.
//!
//! Non-vacuity: each fixture carries a **chain of substitutable doubleton equalities feeding the
//! status proof**, and the multi arm asserts `Reductions::substituted_columns() ≥ 2` — the drain
//! loop genuinely drained, so the status assertions exercise the reordered-reduction pipeline and
//! not a silently-inert flag. The presolver runs the aggregator + cap-5 fill rules (the
//! deployment arm the decisive ABBA measures).

use einheit::lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::{Solution, Status};
use einheit::model::{Model, Sense};

const INF: f64 = f64::INFINITY;

/// Dense rows `lo ≤ coeffs·x ≤ hi` + per-column boxes → CSC `Model` (the shared solve()-level shape).
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Model {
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
        name: "multisub-status".into(),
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
        col_type: Vec::new(), // empty ⇒ every variable continuous (the LP-relaxation default)
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// End-to-end status through one explicit presolver: `presolve → solve(reduced, presolve OFF) →`
/// status. A presolve-time `Infeasible` short-circuits (that IS the status); a `Reduced` model is
/// solved with the internal presolve disabled so the arm under test is the only reduction applied.
/// Returns the terminal status plus the substitution count (the non-vacuity observable).
fn status_via(presolver: &DefaultPresolve, lp: &Model) -> (Status, usize) {
    let res = presolver.presolve(lp);
    match res.status {
        PresolveStatus::Infeasible => (Status::Infeasible, res.reductions.substituted_columns()),
        PresolveStatus::Reduced => {
            let opts = Options {
                presolve: PresolveMode::Off,
                ..Options::default()
            };
            let reduced: Solution = solve(&res.model, &opts);
            (reduced.status, res.reductions.substituted_columns())
        }
    }
}

/// Assert both fixpoint arms (single = carry, multi = multi-substitution) land `want`, and that the
/// multi arm's substitution drain genuinely fired (≥ 2 substituted columns — the chained
/// doubletons).
fn assert_status_preserved_under_multisub(lp: &Model, want: Status, label: &str) {
    let single = DefaultPresolve::with_aggregator_fill(5, 20);
    let multi = DefaultPresolve::with_aggregator_fill(5, 20).multi_substitution(true);

    let (s_status, _) = status_via(&single, lp);
    assert_eq!(
        s_status, want,
        "{label}: the SINGLE (carry) fixpoint must prove {want:?} (got {s_status:?}) — fixture is \
         not a clean proof",
    );

    let (m_status, m_subs) = status_via(&multi, lp);
    assert_eq!(
        m_status, want,
        "{label}: the MULTI-SUBSTITUTION fixpoint must preserve {want:?}, got {m_status:?} — the \
         reduction reorder changed a status proof",
    );
    assert!(
        m_subs >= 2,
        "{label}: the multi arm must have SUBSTITUTED >= 2 columns (got {m_subs}) — the drain \
         loop never fired and the status assertion above is vacuous",
    );
}

/// **Infeasible under multi-substitution.** The contradiction is the pairwise system
/// `a+b ≥ 2, b+c ≥ 2, a+c ≥ 2` vs `a+b+c ≤ 2.9` (summing the pairs forces `a+b+c ≥ 3`) — chosen
/// because per-row interval propagation converges WITHOUT detecting it, so presolve reaches the
/// substitution phase and the drain loop rewrites the contradiction onto `x/y/z` through three
/// doubletons `a = x, b = y, c = z` before the SOLVE proves infeasibility. (A 2-variable
/// contradiction is fully solved by bound propagation at phase (c) — 0 substitutions, vacuous.)
/// Both arms must report `Infeasible`, never a bogus optimum.
#[test]
fn multisub_preserves_infeasible_status() {
    let b10 = (0.0, 10.0);
    let lp = build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], // x, y, z, a, b, c
        &[b10, b10, b10, b10, b10, b10],
        &[
            (vec![-1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 0.0, 0.0), // a - x = 0
            (vec![0.0, -1.0, 0.0, 0.0, 1.0, 0.0], 0.0, 0.0), // b - y = 0
            (vec![0.0, 0.0, -1.0, 0.0, 0.0, 1.0], 0.0, 0.0), // c - z = 0
            (vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0], 2.0, INF),  // a + b >= 2
            (vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0], 2.0, INF),  // b + c >= 2
            (vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0], 2.0, INF),  // a + c >= 2
            (vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], -INF, 2.9), // a + b + c <= 2.9 (sum forces >= 3)
        ],
    );
    assert_status_preserved_under_multisub(&lp, Status::Infeasible, "infeasible");
}

/// **Unbounded under multi-substitution.** The recession ray `a = x → ∞` under `min −x` with
/// `a − b ≤ 1, b = y` free to follow is fed through the same two-doubleton chain. Both arms must
/// report `Unbounded`, never a false optimum along the substituted ray.
#[test]
fn multisub_preserves_unbounded_status() {
    let lp = build(
        Sense::Minimize,
        // `y` is a COLUMN SINGLETON (row 1 only). At zero cost the slack-absorption rule folds
        // it into that row's bounds, which deletes the second doubleton before the drain can
        // substitute it — the arm then reports 1 substitution and the status assertion below goes
        // vacuous. A small nonzero cost puts `y` outside the rule (it admits only zero-cost
        // singletons) while keeping the ray unbounded: the objective along it is `(c_y − 1)·y − 1`,
        // still → −∞ for any `c_y < 1`.
        &[-1.0, 0.25, 0.0, 0.0], // x, y, a, b
        &[(0.0, INF), (0.0, INF), (0.0, INF), (0.0, INF)],
        &[
            (vec![-1.0, 0.0, 1.0, 0.0], 0.0, 0.0), // a - x = 0  (doubleton: a = x)
            (vec![0.0, -1.0, 0.0, 1.0], 0.0, 0.0), // b - y = 0  (doubleton: b = y)
            (vec![0.0, 0.0, 1.0, -1.0], -INF, 1.0), // a - b <= 1 (a grows with b => unbounded)
        ],
    );
    assert_status_preserved_under_multisub(&lp, Status::Unbounded, "unbounded");
}

/// **Optimal control.** Same doubleton-chain shape with a bounded optimum: both arms must land
/// `Optimal` AND the identical objective — the same-optimum face of the status property (the
/// Sprint-wide spot-check covers the real suite; this pins the tiny deterministic fixture in CI).
#[test]
fn multisub_preserves_optimal_status_and_objective() {
    let lp = build(
        Sense::Minimize,
        &[1.0, 2.0, 0.0, 0.0], // x, y, a, b
        &[(0.0, 10.0), (0.0, 10.0), (0.0, 10.0), (0.0, 10.0)],
        &[
            (vec![-1.0, 0.0, 1.0, 0.0], 0.0, 0.0), // a = x
            (vec![0.0, -1.0, 0.0, 1.0], 0.0, 0.0), // b = y
            (vec![0.0, 0.0, 1.0, 1.0], 3.0, INF),  // a + b >= 3
        ],
    );
    let single = DefaultPresolve::with_aggregator_fill(5, 20);
    let multi = DefaultPresolve::with_aggregator_fill(5, 20).multi_substitution(true);

    // Both arms must reach Optimal; compare objectives end-to-end (reduced obj carries the
    // original optimum — fixed/substituted contributions are folded into obj_offset).
    let solve_full = |p: &DefaultPresolve| -> f64 {
        let res = p.presolve(&lp);
        assert_eq!(
            res.status,
            PresolveStatus::Reduced,
            "control must reduce, not conclude"
        );
        let opts = Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let sol = solve(&res.model, &opts);
        assert_eq!(sol.status, Status::Optimal, "control must solve to Optimal");
        sol.objective
    };
    let (obj_s, obj_m) = (solve_full(&single), solve_full(&multi));
    assert!(
        (obj_s - obj_m).abs() <= 1e-9 * obj_s.abs().max(1.0),
        "optimal control: objectives must agree (single {obj_s} vs multi {obj_m})",
    );
}
