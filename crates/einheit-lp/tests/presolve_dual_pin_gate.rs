//! **The dual pin — correctness gate.**
//!
//! [`DefaultPresolve::dual_pin`] / `--presolve-dual-pin on|off` maintains the implied
//! **row-dual** bound layer (the same layered structure HiGHS keeps) and rewrites a row whose
//! dual is provably one-signed into an equation **in place**: if the implied lower bound on a row's
//! dual is strictly positive then complementary slackness makes that row tight at its lower bound
//! in every optimal solution, so `row_upper := row_lower` preserves the optimal set.
//!
//! This is a **dual-feasibility-reasoned** reduction, a more dangerous class than the equality
//! substitutions we ship: an equality substitution is exact by construction, this one is valid only
//! under conditions that must hold exactly. Nothing is removed, so there is no postsolve record to
//! get wrong — the whole exposure is "is the row really an equation", and an unsound conversion
//! shows up as a **wrong optimum**, not a wrong shape. Hence the oracle is the no-presolve solve of
//! the original model and never a hardcoded number or the lever's own arm.
//!
//! Arms (`lever-gate`):
//!
//! * **Same-optimum** — ON vs the no-presolve oracle, on the crafted fixture and across the
//!   fixture roster (which includes instances the rule never touches, so a broad regression
//!   surfaces too).
//! * **Postsolve totality** — the ON arm's postsolved point must be feasible for the ORIGINAL
//!   model and reproduce its objective. A conversion that was not actually implied shows up here
//!   as an original-space row violation.
//! * **Non-vacuity** — `pinned_rows > 0` on the crafted fixture, where the certificate is
//!   hand-checkable, and on the real 80bau3b, which has ZERO equality rows on input and is
//!   therefore completely inert to every equality-gated rule we ship
//!   (2026-08-04-presolve-depth-attribution (Attribute the presolve-depth gap on greenbea and 80bau3b, per rule, on both sides)). An oracle that never triggers the rule proves
//!   nothing.
//! * **Downstream effect** — on the crafted fixture the converted row must go on to be
//!   *substituted*, since manufacturing equations that nothing consumes would be a no-op dressed
//!   as a reduction.
//! * **Inertness** — the counter must be 0 on a roster instance whose rows carry no one-signed
//!   dual, pinning that the rule is surgical rather than firing everywhere.
//! * **Default pinning** — the no-flag `shipped()` config has the lever OFF, and the OFF arm's
//!   reduced model is byte-identical to today's carry.
//! * **Adversarial** — a fixture whose derived row dual sits at the tolerance boundary must not be
//!   converted (the strict test is what separates "provably tight" from "tight by round-off"),
//!   and an unbounded model must not be turned into an infeasible one.

use einheit_lp::model::{Lp, Sense, VarType};
use einheit_lp::mps::parse_mps;
use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::Status;
use einheit_lp::{Devex, SparseLu, simplex};

mod common;
use common::fixture;

const OPT_TOL: f64 = 1e-6;
const FEAS_TOL: f64 = 1e-6;
const INF: f64 = f64::INFINITY;

/// One presolve arm end to end: `(rows, cols, pinned_rows, objective, postsolved x)`.
fn arm(lp: &Lp, on: bool) -> (usize, usize, u32, f64, Vec<f64>) {
    let result = DefaultPresolve::shipped().dual_pin(on).presolve(lp);
    assert!(
        matches!(result.status, PresolveStatus::Reduced),
        "presolve must reduce, not decide, on this roster (dual_pin={on})"
    );
    let reduced = &result.model;
    // `Solution::objective` is `c·x + obj_offset` of the model that was solved, and presolve seeds
    // the reduced model's `obj_offset` FROM `lp.obj_offset` and accumulates every fixed and
    // substituted column into it — so a direct solve of the reduced model already reports the
    // ORIGINAL objective. Adding `reduced.obj_offset` on top double-counts it (the bug
    // fixed across four gates).
    let (obj, reduced_x) = if reduced.num_rows() == 0 {
        (reduced.obj_offset, Vec::new())
    } else {
        let opts = Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        };
        let sol = simplex::solve_with_pricing(
            reduced,
            &opts,
            SparseLu::new(reduced.num_rows()),
            Devex::new(),
        );
        assert_eq!(sol.status, Status::Optimal, "reduced solve (dual_pin={on})");
        (sol.objective, sol.x)
    };
    let x_full = result.reductions.postsolve(&reduced_x);
    (
        reduced.num_rows(),
        reduced.num_cols(),
        result.pinned_rows,
        obj,
        x_full,
    )
}

/// The no-presolve oracle — a plain solve of the ORIGINAL model. Pinned `Off` explicitly: `Auto`
/// fires only above the row threshold, so a small fixture would silently presolve.
fn oracle(lp: &Lp) -> f64 {
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let sol = solve(lp, &opts);
    assert_eq!(sol.status, Status::Optimal, "oracle solve");
    sol.objective
}

/// Assert `x` is feasible for the ORIGINAL model and reproduces `obj`. `Lp` is CSC, so row
/// activities accumulate column-wise.
fn assert_original_feasible(lp: &Lp, x: &[f64], obj: f64, label: &str) {
    assert_eq!(x.len(), lp.num_cols(), "{label}: postsolve width");
    let mut activity = vec![0.0f64; lp.num_rows()];
    let mut cx = lp.obj_offset;
    for (j, &xj) in x.iter().enumerate() {
        assert!(
            xj >= lp.col_lower[j] - FEAS_TOL * (1.0 + lp.col_lower[j].abs())
                && xj <= lp.col_upper[j] + FEAS_TOL * (1.0 + lp.col_upper[j].abs()),
            "{label}: x[{j}]={xj} outside [{}, {}]",
            lp.col_lower[j],
            lp.col_upper[j],
        );
        cx += lp.obj[j] * xj;
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            activity[lp.row_idx[k]] += lp.val[k] * xj;
        }
    }
    for (i, &act) in activity.iter().enumerate() {
        let scale = 1.0 + act.abs();
        assert!(
            act >= lp.row_lower[i] - FEAS_TOL * scale && act <= lp.row_upper[i] + FEAS_TOL * scale,
            "{label}: row {i} activity {act} outside [{}, {}] — a conversion claimed a row was \
             tight at optimum when it was not",
            lp.row_lower[i],
            lp.row_upper[i],
        );
    }
    assert!(
        (cx - obj).abs() <= OPT_TOL * (1.0 + obj.abs()),
        "{label}: postsolved objective {cx} != solved objective {obj}",
    );
}

/// Build a dense-grid LP in the CSC form the model expects.
fn build(
    obj: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    grid: &[Vec<f64>],
    rl: Vec<f64>,
    ru: Vec<f64>,
) -> Lp {
    let n = obj.len();
    let m = grid.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, row) in grid.iter().enumerate() {
            if row[j] != 0.0 {
                row_idx.push(i);
                val.push(row[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        sense: Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_lower: lo,
        col_upper: hi,
        col_ptr,
        row_idx,
        val,
        row_lower: rl,
        row_upper: ru,
        col_type: vec![VarType::Continuous; n],
        // `emit()` indexes these by column/row, so a hand-built `Lp` must carry full-length name
        // vectors — an empty one is an out-of-bounds panic, not an unnamed model.
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
        name: String::new(),
    }
}

/// **The certificate, made small enough to check by hand.** This is exactly the shape every one of
/// 80bau3b's 74 witnesses has: a negative-cost column with no upper bound, appearing with `-1` in
/// the row we want to prove tight and `+1` in another `≥` row.
///
/// * `s` has cost `-1` and box `[0, ∞)`. No upper bound ⟹ its reduced cost cannot be negative ⟹
///   the dual row is `Σ_i a_is·y_i ≤ -1`.
/// * `R1: x0 − s ≥ 0` and `R2: s + x1 ≥ 2` are both `≥` rows, so `y_1 ≥ 0` and `y_2 ≥ 0`.
/// * The dual row reads `−y_1 + y_2 ≤ −1`. The other term is `≥ 0`, so `−y_1 ≤ −1`, i.e.
///   **`y_1 ≥ 1 > 0`** — strictly positive, so `R1` is tight at its lower bound in every optimal
///   solution and `row_upper := row_lower` is exact.
///
/// The optimum confirms it: `s = x0 = 2`, `x1 = 0`, objective `2`, and `R1` is indeed tight
/// (`x0 − s = 0`). The true dual is `y_1 = 2`, comfortably inside the derived `y_1 ≥ 1`.
///
/// `x0` and `x1` are deliberately **boxed**, so neither forms a dual row and `s` is the sole
/// witness — the fixture proves the rule fires through the path we think it does.
///
/// The conversion also cascades: `R1` becomes the doubleton equality `x0 − s = 0`, which the
/// substitution rule then eliminates. Without the lever `R1` is an inequality and the substitution
/// phase cannot touch it, which is the whole 80bau3b story in miniature.
fn dual_pin_lp() -> Lp {
    //          x0    x1    s
    // R1:      1.0   0    -1.0    [0, INF)
    // R2:      0     1.0   1.0    [2, INF)
    let grid = vec![vec![1.0, 0.0, -1.0], vec![0.0, 1.0, 1.0]];
    build(
        vec![2.0, 3.0, -1.0],
        vec![0.0, 0.0, 0.0],
        vec![10.0, 10.0, INF],
        &grid,
        vec![0.0, 2.0],
        vec![INF, INF],
    )
}

/// The same shape with the witness cost set to **zero**, so the derived bound is `y_1 ≥ 0` — true
/// but NOT strictly positive. Complementary slackness says nothing when the dual may be zero (the
/// row may simply be slack), so the rule must decline. This is the boundary the strict test exists
/// to hold, and the exact place a sloppy `>=` instead of `>` becomes a wrong-answer rule.
fn boundary_lp() -> Lp {
    let grid = vec![vec![1.0, 0.0, -1.0], vec![0.0, 1.0, 1.0]];
    build(
        vec![2.0, 3.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![10.0, 10.0, INF],
        &grid,
        vec![0.0, 2.0],
        vec![INF, INF],
    )
}

#[test]
fn crafted_fixture_converts_and_keeps_the_optimum() {
    let lp = dual_pin_lp();
    let want = oracle(&lp);

    let (rows_off, _, eq_off, obj_off, x_off) = arm(&lp, false);
    let (rows_on, _, eq_on, obj_on, x_on) = arm(&lp, true);

    assert_eq!(eq_off, 0, "the carry must never convert a row");
    assert!(
        eq_on > 0,
        "NON-VACUITY: the lever must convert the hand-certified row (y_1 >= 1 > 0)"
    );
    assert!(
        rows_on < rows_off,
        "the converted row must go on to be SUBSTITUTED — manufacturing an equation nothing \
         consumes is a no-op dressed as a reduction (off {rows_off} rows, on {rows_on})"
    );
    for (label, obj, x) in [("off", obj_off, &x_off), ("on", obj_on, &x_on)] {
        assert!(
            (obj - want).abs() <= OPT_TOL * (1.0 + want.abs()),
            "{label}: objective {obj} != no-presolve oracle {want}"
        );
        assert_original_feasible(&lp, x, obj, label);
    }
    // The hand-computed optimum, as a second independent reference.
    assert!(
        (want - 2.0).abs() <= OPT_TOL,
        "fixture optimum should be 2.0 (s = x0 = 2, x1 = 0), got {want}"
    );
}

#[test]
fn a_dual_that_is_only_non_negative_is_not_converted() {
    let lp = boundary_lp();
    let want = oracle(&lp);
    let (_, _, eq_on, obj_on, x_on) = arm(&lp, true);
    assert_eq!(
        eq_on, 0,
        "a row dual implied only `>= 0` may still be zero, so the row may be slack — the STRICT \
         test must decline it"
    );
    assert!((obj_on - want).abs() <= OPT_TOL * (1.0 + want.abs()));
    assert_original_feasible(&lp, &x_on, obj_on, "boundary");
}

#[test]
fn roster_same_optimum_and_postsolve_total() {
    for name in ["afiro.mps", "adlittle.mps"] {
        let lp = parse_mps(&fixture(name)).expect("fixture parses");
        let want = oracle(&lp);
        let (_, _, _, obj_on, x_on) = arm(&lp, true);
        assert!(
            (obj_on - want).abs() <= OPT_TOL * (1.0 + want.abs()),
            "{name}: implied-equation arm {obj_on} != no-presolve oracle {want}"
        );
        assert_original_feasible(&lp, &x_on, obj_on, name);
    }
}

/// The real cell the rule exists for. 80bau3b's `ROWS` section is 2227 `G` + 35 `L` and **no `E`**,
/// so every equality-gated rule we ship is inert there — the fill cap, the gate and the
/// duplicate-column rung all return the identical model. If the counter is 0 here the lever is
/// measuring nothing, whatever the small fixtures say.
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn fires_on_80bau3b_which_has_no_equality_rows() {
    // NOT a `let ... else { return }`: a truncated fixture or an MPS-parser regression would turn
    // the only real-cell non-vacuity arm in this gate into a silent pass.
    let lp = parse_mps(&fixture("80bau3b.mps")).expect("fixture parses");
    let input_equalities = (0..lp.num_rows())
        .filter(|&i| lp.row_lower[i] == lp.row_upper[i])
        .count();
    assert_eq!(
        input_equalities, 0,
        "the premise of this gate is that 80bau3b has no equality rows on input"
    );
    let on = DefaultPresolve::shipped().dual_pin(true).presolve(&lp);
    let off = DefaultPresolve::shipped().presolve(&lp);
    assert_eq!(off.pinned_rows, 0, "the carry must not convert");
    assert!(
        on.pinned_rows > 0,
        "NON-VACUITY on the real cell: no rows pinned on 80bau3b"
    );
    assert!(
        on.model.num_rows() < off.model.num_rows(),
        "the pins must reach the reduced model (off {} rows, on {} rows)",
        off.model.num_rows(),
        on.model.num_rows()
    );
    // The prediction register, printed so a run can be read against it rather than merely pass:
    // the offline probe said 74 pinned and >= 9 fewer reduced rows. Above the floor is expected
    // (pinning runs BEFORE propagation, so the fixpoint sees equalities the probe's ordering did
    // not); below it is a stop-and-attribute.
    eprintln!(
        "80bau3b REGISTER  pinned_rows={} (shipped first-pass shape: 61; 74 is the all-passes \
         gross count)  rows {} -> {} (delta {}, floor 9)  cols {} -> {}  passes {} -> {}",
        on.pinned_rows,
        off.model.num_rows(),
        on.model.num_rows(),
        off.model.num_rows() - on.model.num_rows(),
        off.model.num_cols(),
        on.model.num_cols(),
        off.passes,
        on.passes,
    );
}

/// The lever ships default-off and the OFF arm must be the carry, model for model.
#[test]
fn default_is_off_and_off_arm_matches_the_carry() {
    // **The roster alone cannot see a default flip.** afiro and adlittle pin ZERO rows even with
    // the lever explicitly ON, so `carry.pinned_rows == 0` would still hold if `shipped()` flipped
    // `dual_pin` to true tomorrow, and both models would still match — the arm would stay green
    // through exactly the drift it exists to catch (`lever-gate`'s named trap: a gate whose A arm
    // is the default, with no assertion that the default is still that). The crafted fixture is
    // the one that can tell, because `shipped()` gives 0 there today and a flipped default gives 1.
    let crafted = dual_pin_lp();
    assert_eq!(
        DefaultPresolve::shipped().presolve(&crafted).pinned_rows,
        0,
        "shipped() must not pin — if this reads 1 the compiled default has flipped, and every \
         other arm in this gate is measuring a different carry than it thinks"
    );
    assert_eq!(
        DefaultPresolve::shipped()
            .dual_pin(true)
            .presolve(&crafted)
            .pinned_rows,
        1,
        "…and the fixture must genuinely be one the lever acts on, or the assertion above is \
         itself vacuous"
    );

    for name in ["afiro.mps", "adlittle.mps"] {
        let lp = parse_mps(&fixture(name)).expect("fixture parses");
        let carry = DefaultPresolve::shipped().presolve(&lp);
        let explicit_off = DefaultPresolve::shipped().dual_pin(false).presolve(&lp);
        assert_eq!(carry.pinned_rows, 0, "{name}: shipped default is OFF");
        assert!(
            !carry.pin_fallback,
            "{name}: the carry must not take the fallback"
        );
        assert_eq!(
            carry.model.num_rows(),
            explicit_off.model.num_rows(),
            "{name}: explicit off must equal the carry"
        );
        assert_eq!(
            carry.model.num_cols(),
            explicit_off.model.num_cols(),
            "{name}: explicit off must equal the carry"
        );
        assert_eq!(carry.model.row_lower, explicit_off.model.row_lower);
        assert_eq!(carry.model.row_upper, explicit_off.model.row_upper);
        assert_eq!(carry.model.col_lower, explicit_off.model.col_lower);
        assert_eq!(carry.model.col_upper, explicit_off.model.col_upper);
        assert_eq!(carry.model.val, explicit_off.model.val);
    }
}

/// **The documented exposure, pinned.** Complementary slackness presumes an optimal primal-dual
/// pair exists. On an UNBOUNDED model the dual is empty, so "every dual-feasible `y` satisfies …"
/// is vacuously true and the derived bounds mean nothing — and a conversion made on a vacuous
/// derivation could tighten an unbounded model into an infeasible one, turning a correct
/// `Unbounded` into a wrong `Infeasible`.
///
/// `minimize −s  s.t.  s + x1 ≥ 2,  s ≥ 0,  x1 ∈ [0, 10]` is unbounded (`s → ∞`). The derivation
/// does fire — `s` has no upper bound so its dual row is `y_2 ≤ −1`, which contradicts the `≥`
/// row's own `y_2 ≥ 0` — and the guard that saves us is the finiteness test on the side being
/// rewritten, the same guard HiGHS keeps: a negative implied bound only converts a **finite**
/// side, carried over as control
/// flow: the row has no upper bound to convert AT, so nothing is rewritten.
#[test]
fn an_unbounded_model_is_not_converted_into_an_infeasible_one() {
    //          x1    s
    // R2:      1.0   1.0    [2, INF)
    let grid = vec![vec![1.0, 1.0]];
    let lp = build(
        vec![0.0, -1.0],
        vec![0.0, 0.0],
        vec![10.0, INF],
        &grid,
        vec![2.0],
        vec![INF],
    );
    let on = DefaultPresolve::shipped().dual_pin(true).presolve(&lp);
    assert_eq!(
        on.pinned_rows, 0,
        "a vacuously-derived bound must not be acted on"
    );
    assert!(
        !matches!(on.status, PresolveStatus::Infeasible),
        "presolve turned an UNBOUNDED model into a proven-infeasible one"
    );
}

/// **Hard tier — same optimum on the instances the campaign actually races.** The small fixtures
/// prove the mechanism; these prove it does not break the models we ship against. 25fv47, degen3
/// and greenbea are equality-rich (the rule is measured inert on all three) and 80bau3b is the one
/// cell it fires on, so the pair covers both "did not disturb" and "changed the model and still
/// got the same answer".
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn hard_tier_same_optimum() {
    for name in ["25fv47.mps", "degen3.mps", "greenbea.mps", "80bau3b.mps"] {
        let lp = parse_mps(&fixture(name)).expect("fixture parses");
        let want = oracle(&lp);
        let (_, _, eq_on, obj_on, x_on) = arm(&lp, true);
        assert!(
            (obj_on - want).abs() <= OPT_TOL * (1.0 + want.abs()),
            "{name}: implied-equation arm {obj_on} != no-presolve oracle {want} \
             ({eq_on} rows converted)"
        );
        assert_original_feasible(&lp, &x_on, obj_on, name);
        eprintln!("{name} REGISTER  pinned_rows={eq_on} (probe: 0 on every control)");
        if name != "80bau3b.mps" {
            assert_eq!(
                eq_on, 0,
                "{name}: the rule is measured INERT here — a nonzero count means the sweep found \
                 something the offline probe did not, and the standing claim that it is surgical \
                 needs re-measuring"
            );
        }
    }
}

/// **Sense normalization.** Every other presolve rule is sense-agnostic — propagation, singleton
/// rows and substitution never read the objective's DIRECTION — so this is the first rule that has
/// to know, and the dual signs it reasons with are the minimization ones. The same model posed as
/// a maximization must convert the same row and return the same optimum; with the normalization
/// dropped, the derived bound on `y_1` flips to `−1` and the conversion silently disappears (and,
/// on a model shaped slightly differently, would fire where it must not).
#[test]
fn maximization_models_are_normalized_before_the_dual_signs_are_read() {
    let mut lp = dual_pin_lp();
    lp.sense = Sense::Maximize;
    for c in &mut lp.obj {
        *c = -*c;
    }
    let want = oracle(&lp);
    let (_, _, eq_on, obj_on, x_on) = arm(&lp, true);
    assert!(
        eq_on > 0,
        "the same row must be certified under Sense::Maximize — a dropped sign normalization \
         reads as 'no conversion' here and as a wrong answer elsewhere"
    );
    assert!(
        (obj_on - want).abs() <= OPT_TOL * (1.0 + want.abs()),
        "maximize: objective {obj_on} != no-presolve oracle {want}"
    );
    assert_original_feasible(&lp, &x_on, obj_on, "maximize");
    assert!(
        (want + 2.0).abs() <= OPT_TOL,
        "the maximization form's optimum is -2.0, got {want}"
    );
}

/// **The fallback, watched firing.** The arm above proves the *finiteness* guard declines a
/// vacuous derivation; it does not touch the second guard — the re-reduce-with-the-pin-off path
/// taken when a pinned reduction reaches `Infeasible`. A guard on a rare path that silently never
/// fires would pass a status-only test while the hole it was written for stays open, so this arm
/// asserts the fallback **executed**, not merely that the answer came out honest.
///
/// The model pins and is genuinely infeasible, by two independent parts that do not interact:
///
/// * It is the `dual_pin_lp` fixture — whose pin is hand-certified above and whose witness column
///   `x0` is BOXED, so nothing derives an upper bound on `y_R1` and the implied dual box stays
///   `[1, +inf)`. That matters: an earlier version of this fixture left `x0` unbounded, which made
///   the box `[1, 0]` — empty — and the emptiness screen then refused the sweep before a pin could
///   fire, turning this arm back into the inertness check it exists to avoid.
/// * `R3: u >= 5` is a singleton row over a fresh boxed `u ∈ [0, 3]`, so folding it into `u`'s box
///   empties it and presolve proves infeasibility — on a column the pin never reasoned about.
///
/// So the pinned reduction reaches `Infeasible` *with a pin in play*, which is exactly the state
/// the fallback exists for. The honest re-reduction finds the same contradiction (the model really
/// is infeasible), so the reported status must still be `Infeasible` — the fallback must not
/// launder a true infeasibility into something softer.
#[test]
fn the_pin_fallback_executes_when_a_pinned_reduction_reaches_infeasible() {
    //          x0    x1    s     u
    // R1:      1.0   0    -1.0   0     [0, INF)   <- pinned (witness s)
    // R2:      0     1.0   1.0   0     [2, INF)
    // R3:      0     0     0     1.0   [5, INF)   <- singleton, empties u's box
    let grid = vec![
        vec![1.0, 0.0, -1.0, 0.0],
        vec![0.0, 1.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
    ];
    let lp = build(
        vec![2.0, 3.0, -1.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0],
        vec![10.0, 10.0, INF, 3.0],
        &grid,
        vec![0.0, 2.0, 5.0],
        vec![INF, INF, INF],
    );

    let on = DefaultPresolve::shipped().dual_pin(true).presolve(&lp);
    assert!(
        on.pin_fallback,
        "NON-VACUITY: the fallback never executed — either the pin did not fire on R1 or the \
         infeasibility was not reached with a pin in play, and this arm is watching nothing"
    );
    assert!(
        matches!(on.status, PresolveStatus::Infeasible),
        "the model IS infeasible (u's box empties); the fallback must not launder that away"
    );

    // Control: with the lever off there is no pin to distrust, so the fallback must stay unused
    // and the same verdict must be reached directly.
    let off = DefaultPresolve::shipped().presolve(&lp);
    assert!(!off.pin_fallback, "the carry must never take the fallback");
    assert!(matches!(off.status, PresolveStatus::Infeasible));

    // …and the fallback is conditioned on a pin having FIRED, not merely on the lever being on:
    // an infeasible model the pin never touches must reach its verdict directly.
    let untouched_grid = [vec![1.0]];
    let untouched = build(
        vec![0.0],
        vec![0.0],
        vec![3.0],
        &untouched_grid,
        vec![5.0],
        vec![INF],
    );
    let u = DefaultPresolve::shipped()
        .dual_pin(true)
        .presolve(&untouched);
    assert!(
        !u.pin_fallback,
        "no pin fired here, so the reduction IS the carry's and its verdict needs no second run"
    );
    assert!(matches!(u.status, PresolveStatus::Infeasible));
}

/// The status a full solve would report — presolve, then solve what is left. Reconstructed here
/// because `solve_with_presolve` hardcodes `shipped()` and cannot be handed a pin setting, and
/// because these arms must assert on a STATUS: the failure mode they guard is a wrong *answer*,
/// not a missed reduction.
fn status_under_pin(lp: &Lp, on: bool) -> Status {
    let r = DefaultPresolve::shipped().dual_pin(on).presolve(lp);
    if matches!(r.status, PresolveStatus::Infeasible) {
        return Status::Infeasible;
    }
    if r.model.num_cols() == 0 {
        // Presolve claims a complete answer with nothing left to solve.
        return Status::Optimal;
    }
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    simplex::solve_with_pricing(
        &r.model,
        &opts,
        SparseLu::new(r.model.num_rows()),
        Devex::new(),
    )
    .status
}

/// **QA finding — two mutually blocking pins turned an UNBOUNDED LP into `Optimal 0.0`.**
///
/// ```text
/// min -w -v -t   s.t.  R1: -w + 2v + t >= 0,  R2: w - v >= 0,   w,v,t >= 0
/// ```
///
/// `(w,v,t) = (0,0,T)` is feasible for every `T` with objective `-T`, so the model is unbounded and
/// the wrong answer is refutable by hand. Both rows pin — `w` witnesses `R1`, `v` witnesses `R2` —
/// and pinned they force `v = w` and `w + t = 0`, which with `w,t >= 0` collapses the model onto
/// the origin.
///
/// Here the sweep derives `impl_lo[R1] = 1` AND `impl_hi[R1] = -1`, an empty implied dual box,
/// which proves the dual relaxation is empty and so refuses the whole sweep before the structural
/// filter is consulted.
#[test]
fn two_mutually_blocking_pins_must_not_bound_an_unbounded_model() {
    //          w     v     t
    // R1:     -1.0   2.0   1.0   [0, INF)
    // R2:      1.0  -1.0   0     [0, INF)
    let grid = vec![vec![-1.0, 2.0, 1.0], vec![1.0, -1.0, 0.0]];
    let lp = build(
        vec![-1.0, -1.0, -1.0],
        vec![0.0, 0.0, 0.0],
        vec![INF, INF, INF],
        &grid,
        vec![0.0, 0.0],
        vec![INF, INF],
    );
    assert_eq!(
        status_under_pin(&lp, false),
        Status::Unbounded,
        "premise: the carry reports this model unbounded"
    );
    // Watch the SCREEN specifically. `pinned_rows == 0` here is not inertness — the derivation
    // fires on both rows — it is the empty-box screen refusing the whole sweep, and it is the
    // observable that separates this guard from the independence filter. With the screen removed
    // the filter still cuts the interlock to one pin and the status still survives, so a
    // status-only assertion would stay green and this arm would stop watching anything: the count
    // is what goes 0 -> 1 under that mutation.
    let r = DefaultPresolve::shipped().dual_pin(true).presolve(&lp);
    assert_eq!(
        r.pinned_rows, 0,
        "the empty implied dual box ({{impl_lo[R1] = 1}} vs {{impl_hi[R1] = -1}}) must refuse the \
         WHOLE sweep — the dual relaxation is empty, so no pin anywhere is justified"
    );
    assert_eq!(
        status_under_pin(&lp, true),
        Status::Unbounded,
        "WRONG ANSWER: the pin turned an unbounded LP into a bounded one"
    );
}

/// **The same interlock with no contradiction to detect — the case only the structural filter
/// catches**, and the answer to whether the emptiness screen could stand alone. It cannot.
///
/// ```text
/// min -w -v   s.t.  R1: -w + 2v >= 0,  R2: w - v >= 0,   w,v >= 0
/// ```
///
/// Dropping `t` from the fixture above removes the only column that produced an upper bound on
/// `y_R1`, so both implied dual boxes come out as `[1, +inf)` — perfectly consistent — while the
/// interlock is unchanged: `w` witnesses `R1`, `v` witnesses `R2`, each lives in the other's row,
/// and pinning both forces `w = v` and `w = 2v`, i.e. the origin. `(w,v) = (T,T)` is feasible with
/// objective `-2T`, so the model is unbounded.
///
/// So the pin set must be cut to ONE by witness independence, and one pin provably cannot remove
/// unboundedness. Both halves are asserted: the pin FIRES here (this is not an inertness check)
/// and the status survives.
#[test]
fn an_interlock_with_no_detectable_contradiction_is_cut_to_one_pin() {
    //          w     v
    // R1:     -1.0   2.0   [0, INF)
    // R2:      1.0  -1.0   [0, INF)
    let grid = vec![vec![-1.0, 2.0], vec![1.0, -1.0]];
    let lp = build(
        vec![-1.0, -1.0],
        vec![0.0, 0.0],
        vec![INF, INF],
        &grid,
        vec![0.0, 0.0],
        vec![INF, INF],
    );
    assert_eq!(
        status_under_pin(&lp, false),
        Status::Unbounded,
        "premise: the carry reports this model unbounded"
    );

    let r = DefaultPresolve::shipped().dual_pin(true).presolve(&lp);
    assert_eq!(
        r.pinned_rows, 1,
        "the independence filter must admit exactly ONE of the two interlocking pins \
         (0 would make this an inertness check, 2 is the wrong answer)"
    );
    assert_eq!(
        status_under_pin(&lp, true),
        Status::Unbounded,
        "WRONG ANSWER: a pin fired on an unbounded model and bounded it"
    );
}

/// **QA's `m1`, adopted verbatim — the wrong-answer half of the sense normalization.**
///
/// My own maximize arm ([`maximization_models_are_normalized_before_the_dual_signs_are_read`])
/// only goes red in the *missed-reduction* direction: drop `obj_sign` there and the pin silently
/// stops firing. This one goes red in the direction that ships a wrong number.
///
/// ```text
/// MAXIMIZE x0 + x1 - s   s.t.  R1: x0 - s >= 0,  R2: x1 + s >= 2
///          x0, x1 in [0, 10],  s in [0, inf)
/// ```
///
/// The optimum is **20** at `(10, 10, 0)`, and `R1` is **slack** there (`10 > 0`). With the sign
/// normalized, `s` costs `+1` in minimization form, the derived bound on `y_R1` is `−1`, and the
/// rule correctly declines. Drop the normalization and the raw `−1` pins `R1` into `x0 = s`,
/// which collapses the objective to `x1 <= 10` — the answer moves **20 → 10** with no error, no
/// status change, and nothing else to notice it.
#[test]
fn a_maximize_model_whose_row_is_slack_must_not_be_pinned() {
    //          x0    x1    s
    // R1:      1.0   0    -1.0   [0, INF)
    // R2:      0     1.0   1.0   [2, INF)
    let grid = vec![vec![1.0, 0.0, -1.0], vec![0.0, 1.0, 1.0]];
    let mut lp = build(
        vec![1.0, 1.0, -1.0],
        vec![0.0, 0.0, 0.0],
        vec![10.0, 10.0, INF],
        &grid,
        vec![0.0, 2.0],
        vec![INF, INF],
    );
    lp.sense = Sense::Maximize;

    let want = oracle(&lp);
    assert!(
        (want - 20.0).abs() <= OPT_TOL,
        "premise: the true optimum is 20 with R1 slack, got {want}"
    );
    let (_, _, pinned, obj, x) = arm(&lp, true);
    assert_eq!(
        pinned, 0,
        "R1 is SLACK at the optimum — pinning it is only possible by reading the raw cost sign, \
         and it moves the answer 20 -> 10"
    );
    assert!(
        (obj - want).abs() <= OPT_TOL * (1.0 + want.abs()),
        "maximize/slack: objective {obj} != no-presolve oracle {want}"
    );
    assert_original_feasible(&lp, &x, obj, "m1");
}

/// **The derived bounds are a function of the model, not of column order.**
///
/// This is the property that dropping the `1000 ×` dual-feasibility-tolerance margin HiGHS applies here bought.
/// With a margin the bound update is *not idempotent under reordering* — a later, strictly stronger
/// witness is rejected for failing to beat the incumbent by `1e-4` even when it would cross the
/// `1e-7` pin threshold — so the recorded bound, the recorded witness, and hence the admitted pin
/// set all depend on the order columns happen to appear in. QA found the pair: the same LP with two
/// columns swapped pinned 0 rows one way and 1 row the other.
///
/// Without the margin the update is a pure monotone max/min and the dependence is gone. That
/// matters beyond tidiness: the reduction this lever is measured on would otherwise be a function
/// of how the MPS file happened to be written.
#[test]
fn the_pin_set_does_not_depend_on_column_order() {
    // Two witnesses for the same row, the second strictly stronger. Under a margin the second is
    // rejected when it arrives late, so column order decides the pin.
    //          w0    w1    x
    // R1:     -1.0  -2.0   1.0   [0, INF)   <- pinned; both w0 and w1 witness it
    // R2:      1.0   1.0   0     [1, INF)
    let build_pair = |swap: bool| {
        let (c0, c1) = if swap { (-0.6, -0.3) } else { (-0.3, -0.6) };
        let grid = if swap {
            vec![vec![-2.0, -1.0, 1.0], vec![1.0, 1.0, 0.0]]
        } else {
            vec![vec![-1.0, -2.0, 1.0], vec![1.0, 1.0, 0.0]]
        };
        build(
            vec![c0, c1, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![INF, INF, 10.0],
            &grid,
            vec![0.0, 1.0],
            vec![INF, INF],
        )
    };

    let a = build_pair(false);
    let b = build_pair(true);
    let ra = DefaultPresolve::shipped().dual_pin(true).presolve(&a);
    let rb = DefaultPresolve::shipped().dual_pin(true).presolve(&b);
    assert_eq!(
        ra.pinned_rows, rb.pinned_rows,
        "the same model written with its columns in the other order pinned a different number of \
         rows — the recorded bound is order-dependent, which is what the deleted margin caused"
    );
    // …and the answer is the same either way, which is the part that would matter if it were not.
    let (wa, wb) = (oracle(&a), oracle(&b));
    let (_, _, _, oa, xa) = arm(&a, true);
    let (_, _, _, ob, xb) = arm(&b, true);
    assert!((oa - wa).abs() <= OPT_TOL * (1.0 + wa.abs()));
    assert!((ob - wb).abs() <= OPT_TOL * (1.0 + wb.abs()));
    assert_original_feasible(&a, &xa, oa, "order-a");
    assert_original_feasible(&b, &xb, ob, "order-b");
}

/// **The first-pass restriction costs zero reduction — as a permanent measured assertion, on the
/// one cell where it binds.**
///
/// The shipped shape pins on the FIRST pass only, where `col_obj` is still `lp.obj` and the matrix
/// is still the input's, so the derivation reads exact model data and the input-drift channel
/// cannot arise. That restriction is only defensible because it is free, and "free" is a
/// measurement, not a memory: a one-sweep reduction reaches the *identical* reduced model to the
/// full fixpoint on 80bau3b, because the later-pass pins buy nothing.
///
/// Asserted both ways round so the arm cannot go vacuous: the two configurations must **differ** in
/// pin count (or the restriction is doing nothing and this proves nothing) and must **agree** on
/// every dimension of the emitted model.
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn the_first_pass_restriction_costs_no_reduction() {
    let lp = parse_mps(&fixture("80bau3b.mps")).expect("fixture parses");
    let shipped = DefaultPresolve::shipped().dual_pin(true).presolve(&lp);
    let all = DefaultPresolve::shipped()
        .dual_pin(true)
        .dual_pin_all_passes(true)
        .presolve(&lp);

    assert!(
        all.pinned_rows > shipped.pinned_rows,
        "the restriction must actually restrict — first-pass {} vs all-passes {}; equal counts \
         mean this arm is measuring nothing",
        shipped.pinned_rows,
        all.pinned_rows
    );
    assert_eq!(
        shipped.model.num_rows(),
        all.model.num_rows(),
        "the later-pass pins bought rows after all — the zero-cost claim behind the first-pass \
         restriction is false and the threshold criterion must be re-armed"
    );
    assert_eq!(shipped.model.num_cols(), all.model.num_cols());
    assert_eq!(shipped.model.nnz(), all.model.nnz());
    eprintln!(
        "80bau3b RESTRICTION  first-pass pins={} rows={}   all-passes pins={} rows={}",
        shipped.pinned_rows,
        shipped.model.num_rows(),
        all.pinned_rows,
        all.model.num_rows()
    );
}
