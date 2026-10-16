//! **doubleton fill exemption — correctness gate.** The lever
//! ([`FillRules::doubleton_uncapped`] / `lp.simplex.presolve.doubleton_uncapped`) lets a **doubleton**
//! substitution bypass the matrix-wide net-fill cap — HiGHS rule-9 parity: a doubleton adds at most
//! one nonzero per touched row by construction, so only the matrix-wide cap ever rejected one, and
//! on the-gate REVERT path (strict `cap = 0`, where degen3 actually runs) that cap rejects
//! nearly every one of degen3's 91 static doubleton equalities (the ablation: HiGHS's
//! doubleton removes 88 of them). Admitting more substitutions changes *which reduced model the
//! solver sees* — a same-optimum semantics change, so it earns the two-arm lever gate:
//!
//! * **Same-optimum** — the exempted reduction reaches the identical optimum end-to-end
//!   (`presolve → solve(reduced, presolve OFF) → objective`), on the CI-fast fixture and (ignored
//!   lane) on real degen3 against its published optimum.
//! * **Non-vacuity** — on a fixture whose doubleton is **strict-rejected** (both pivot candidates
//!   add net fill `+1 > cap 0`), the exemption is shown to actually admit it: `rows_after` strictly
//!   drops. A vacuous fixture (doubleton admitted by the carry anyway) fails loudly the other way —
//!   the carry arm asserts the doubleton *survives*.
//! * **Default pinning (ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default))** — `default()` stays strict; `shipped()` carries the exemption and
//!   `shipped().doubleton_uncapped(false)` (`lp.simplex.presolve.doubleton_capped`) is the pre-flip carry;
//!   the fixture distinguishes the two, so the ABBA's A arm cannot silently become the lever.

use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::Status;
use einheit_model::{Lp, Sense};

mod common;
use common::fixture;
use einheit_model::mps::parse_mps;

const INF: f64 = f64::INFINITY;
const OPT_TOL: f64 = 1e-6;

/// Dense rows `lo ≤ coeffs·x ≤ hi` + per-column boxes → CSC `Lp` (the same local helper shape as
/// `presolve_agg_gate_30.rs`).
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
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "doubleton-uncapped-gate".into(),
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
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// The strict-rejected doubleton fixture: `x + y = 4` where **both** pivot candidates add net fill
/// `+1` (column `y` lives in three rows lacking `x`, column `x` in three rows lacking `y`), so the
/// strict rules (`cap = 0`) reject the substitution from either side and the doubleton survives the
/// carry. Optimum 4 (any `x ∈ [1, 3]`, `y = 4 − x`, all slack vars 0).
fn strict_rejected_doubleton_lp() -> Lp {
    build(
        Sense::Minimize,
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        &[
            (0.0, INF), // x
            (0.0, INF), // y
            (0.0, INF), // a..f
            (0.0, INF),
            (0.0, INF),
            (0.0, INF),
            (0.0, INF),
            (0.0, INF),
        ],
        &[
            (vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 4.0, 4.0), // x + y = 4 (the doubleton)
            (vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0, INF), // y + a >= 1
            (vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 1.0, INF), // y + b >= 1
            (vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 1.0, INF), // y + c >= 1
            (vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 1.0, INF), // x + d >= 1
            (vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 1.0, INF), // x + e >= 1
            (vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 1.0, INF), // x + f >= 1
        ],
    )
}

/// The reduced model's `(rows, cols, nnz)` shape.
fn shape(p: &DefaultPresolve, lp: &Lp) -> (usize, usize, usize) {
    let m = p.presolve(lp).model;
    (m.num_rows(), m.num_cols(), m.nnz())
}

/// Solve to the optimum through a presolver, the solver's own presolve OFF, objective in original
/// space (reduced objective carries the fold offset).
fn optimum_via(p: &DefaultPresolve, lp: &Lp) -> f64 {
    let res = p.presolve(lp);
    assert_eq!(
        res.status,
        PresolveStatus::Reduced,
        "fixture must reduce, not conclude"
    );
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
    sol.objective
}

/// **Non-vacuity + same-optimum on the strict-rejected fixture.** The carry leaves the doubleton in
/// place (proving the fixture genuinely triggers the cap); the exemption substitutes it (rows drop
/// strictly); both arms land the optimum 4.
#[test]
fn exemption_admits_a_strict_rejected_doubleton_and_stays_same_optimum() {
    let lp = strict_rejected_doubleton_lp();
    let carry = DefaultPresolve::default();
    let exempt = DefaultPresolve::default().doubleton_uncapped(true);

    let (carry_rows, _, _) = shape(&carry, &lp);
    let (exempt_rows, _, _) = shape(&exempt, &lp);
    // The carry must NOT have admitted the doubleton — otherwise this fixture proves nothing
    // (the vacuity failure mode the gate exists to rule out).
    assert_eq!(
        carry_rows, 7,
        "carry arm must leave the strict-rejected doubleton in place (fixture non-vacuity)"
    );
    assert!(
        exempt_rows < carry_rows,
        "exemption must admit the doubleton: rows {exempt_rows} !< {carry_rows}"
    );

    let carry_opt = optimum_via(&carry, &lp);
    let exempt_opt = optimum_via(&exempt, &lp);
    assert!(
        (carry_opt - 4.0).abs() < OPT_TOL,
        "carry optimum {carry_opt} != 4"
    );
    assert!(
        (exempt_opt - 4.0).abs() < OPT_TOL,
        "exempt optimum {exempt_opt} != 4"
    );
}

/// **Default pinning (ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default)).** `default()` stays the strict carry (explicit `false` is
/// byte-identical to it); `shipped()` now carries the exemption — explicit `true` is byte-identical
/// to `shipped()`, and `shipped().doubleton_uncapped(false)` (the CLI's `lp.simplex.presolve.doubleton_capped`)
/// is the pre-flip carry, which the fixture distinguishes (the flip's non-vacuity pin).
#[test]
fn flag_off_is_the_carry() {
    let lp = strict_rejected_doubleton_lp();
    assert_eq!(
        shape(&DefaultPresolve::default(), &lp),
        shape(&DefaultPresolve::default().doubleton_uncapped(false), &lp),
        "explicit false must be byte-identical to the default"
    );
    assert_eq!(
        shape(&DefaultPresolve::shipped(), &lp),
        shape(&DefaultPresolve::shipped().doubleton_uncapped(true), &lp),
        "ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default): shipped() with explicit true must be byte-identical to shipped()"
    );
    // ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) retired the keep-gate from `shipped()`, and the UNGATED aggressive pass (fill
    // cap 5) substitutes this fixture's doubleton in both arms — so the ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default) non-vacuity
    // contrast lives on the strict carry, where the cap is the only thing refusing the pivot.
    let (uncapped_rows, _, _) = shape(&DefaultPresolve::default().doubleton_uncapped(true), &lp);
    let (capped_rows, _, _) = shape(&DefaultPresolve::default(), &lp);
    assert!(
        uncapped_rows < capped_rows,
        "ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default) non-vacuity: the exemption must reach fewer rows than the capped strict carry \
         on the fixture: {uncapped_rows} !< {capped_rows}"
    );
}

/// **The exemption rides the-gate REVERT path.** ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) retired the gate from `shipped()`,
/// so the revert path is exercised through an EXPLICIT `aggregator_row_gate` (an impossible 1.0
/// bar forces REVERT on any fixture) — exactly degen3's old path — and the exemption (the shipped
/// default since ADR 0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default)) must fire there.
#[test]
fn exemption_survives_the_gate_revert_path() {
    let lp = strict_rejected_doubleton_lp();
    let gated = |uncapped: bool| {
        DefaultPresolve::shipped()
            .aggregator_row_gate(Some(1.0))
            .doubleton_uncapped(uncapped)
    };
    let (off_rows, _, _) = shape(&gated(false), &lp);
    let (on_rows, _, _) = shape(&gated(true), &lp);
    assert!(
        on_rows < off_rows,
        "exemption must fire on the gate's REVERT path: rows {on_rows} !< {off_rows}"
    );
}

/// **degen3 at scale** (ignored lane): the shipped carry vs the exemption — rows strictly drop
/// (the ablation ceiling is ~88 static doubletons) and the optimum holds at the published
/// −987.294 (small magnitude ⇒ absolute band). `#[ignore]` for speed; nightly `--run-ignored all`.
#[test]
#[ignore = "slow Netlib LP (degen3); run with --run-ignored to gate the exemption at scale"]
fn degen3_exemption_reduces_rows_and_holds_the_published_optimum() {
    let lp = parse_mps(&fixture("degen3.mps")).expect("degen3 fixture parses");

    let carry = DefaultPresolve::shipped().doubleton_uncapped(false); // the pre-ADR-0047 (the doubleton exemption (HiGHS rule 9) is the shipped presolve default) carry
    let exempt = DefaultPresolve::shipped();

    let (carry_rows, _, _) = shape(&carry, &lp);
    let (exempt_rows, _, _) = shape(&exempt, &lp);
    assert!(
        exempt_rows < carry_rows,
        "degen3: exemption must strictly reduce rows ({exempt_rows} !< {carry_rows})"
    );

    let carry_opt = optimum_via(&carry, &lp);
    let exempt_opt = optimum_via(&exempt, &lp);
    const DEGEN3_OPT: f64 = -987.294;
    assert!(
        (carry_opt - DEGEN3_OPT).abs() < 1e-3,
        "degen3 carry optimum {carry_opt} != published {DEGEN3_OPT}"
    );
    assert!(
        (exempt_opt - DEGEN3_OPT).abs() < 1e-3,
        "degen3 exempt optimum {exempt_opt} != published {DEGEN3_OPT}"
    );
}
