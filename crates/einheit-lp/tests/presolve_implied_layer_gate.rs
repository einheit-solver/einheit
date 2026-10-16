//! **Separate implied column-bound layer — correctness gate.**
//!
//! [`DefaultPresolve::implied_layer`] / `lp.simplex.presolve.implied_layer = "off" | "admit" | "full"` keeps
//! propagation-derived column bounds beside the model's own (the same layered structure HiGHS keeps)
//! and consumes that layer in the implied-free pivot test using HiGHS's per-side form. Two things
//! change and neither may change the answer: the aggregator admits pivots whose box is implied by
//! some **other** row (invisible to the carry's row-local derivation), and — under
//! [`ImpliedLayer::Full`] only — the emitted model keeps the raw model's box geometry instead of
//! manufacturing boxes. [`ImpliedLayer::Admit`] is the first half alone, and the gate pins the
//! separation: `Admit` must reduce like `Full` while leaving the box geometry byte-identical to
//! the carry.
//!
//! The lever changes the answer *path*, never the answer, so this is the two-arm gate
//! (`lever-gate`), never a byte-identity assert:
//!
//! * **Same-optimum** — against the **no-presolve oracle**, on a crafted fixture and the fixture
//!   roster. The oracle is a plain `PresolveMode::Off` solve of the original, so no optimum is
//!   hardcoded and neither presolve arm is its own reference.
//! * **Postsolve totality** — the ON arm's postsolved point must be feasible for the ORIGINAL
//!   model and reproduce the objective. This is the load-bearing half here: the lever *drops a
//!   column's box* on the strength of a bound that is deliberately NOT in the emitted model, so
//!   an unsound admission shows up as an original-space bound violation and nowhere else.
//! * **Non-vacuity, admission side** — on the crafted fixture the ON arm must eliminate a column
//!   the OFF arm provably cannot: the pivot's box is implied by a *different* row than the
//!   equality it sits in, which is exactly the case the row-local predicate rejects.
//! * **Non-vacuity, geometry side** — the ON arm's reduced model must carry strictly fewer
//!   **boxed** columns, since suppressing infinite→finite materialization is the whole geometry
//!   claim.
//! * **Mode separation** — `Admit` admits the same pivot the row-local form rejects, and leaves
//!   every emitted column bound byte-identical to the carry. Without this the two halves could
//!   not be raced apart, and a mode that silently shielded geometry would read as a free win.
//! * **Default pinning** — the no-flag `shipped()` config is the layer-OFF arm (the lever ships
//!   default-off), and both non-`Off` modes are reachable.
//!
//! The hard-tier arm pins the measured admission split the issue specifies: greenbea (92%
//! equality rows) must reduce strictly further with the layer on, while 80bau3b (zero equality
//! rows — nothing for the predicate to be consulted on) must land the identical model *shape*
//! and still show the geometry change. That pair is what separates "the predicate fired" from
//! "the layer merely reshaped boxes". Both run with the dual pin off, because the shipped pin
//! manufactures equations the predicate would then be consulted on (see the arm).

use einheit_lp::presolve::{DefaultPresolve, ImpliedLayer, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode, solve};
use einheit_lp::solution::Status;
use einheit_lp::{Devex, SparseLu, simplex};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense, VarType};

mod common;
use common::fixture;

const OPT_TOL: f64 = 1e-6;
const FEAS_TOL: f64 = 1e-6;
const INF: f64 = f64::INFINITY;

/// Columns of the reduced model with both bounds finite and distinct — the BFRT's reach, and the
/// geometry the layer is built to preserve.
fn boxed_cols(lp: &Lp) -> usize {
    (0..lp.num_cols())
        .filter(|&j| {
            let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
            lo.is_finite() && hi.is_finite() && lo < hi
        })
        .count()
}

/// Rows of `lp` that are equations — the only rows the implied-free predicate is consulted on.
fn equality_rows(lp: &Lp) -> usize {
    (0..lp.num_rows())
        .filter(|&i| lp.row_lower[i] == lp.row_upper[i])
        .count()
}

/// One presolve arm, end to end: `(reduced rows, reduced cols, boxed cols, objective, postsolved x)`.
fn arm(lp: &Lp, mode: ImpliedLayer) -> (usize, usize, usize, f64, Vec<f64>) {
    arm_on(DefaultPresolve::shipped(), lp, mode)
}

/// [`arm`] over an explicit base config — the layer mode is the only thing the two arms differ in.
fn arm_on(
    base: DefaultPresolve,
    lp: &Lp,
    mode: ImpliedLayer,
) -> (usize, usize, usize, f64, Vec<f64>) {
    let result = base.implied_layer(mode).presolve(lp);
    assert!(
        matches!(result.status, PresolveStatus::Reduced),
        "presolve must reduce, not decide, on this roster (layer={mode:?})"
    );
    let reduced = &result.model;
    // `Solution::objective` is `report_objective` = `c·x + obj_offset` of the model that was
    // solved, and presolve seeds the reduced model's `obj_offset` FROM `lp.obj_offset` and then
    // accumulates every fixed/substituted column's contribution into it. So a direct solve of the
    // reduced model already reports the ORIGINAL model's objective, offset included — adding
    // `reduced.obj_offset` on top double-counts it. On greenbea that offset is −70279.86 and the
    // carry's own arm fails; on a roster whose reduced offset is ~0 the same arithmetic passes,
    // which is why this went unnoticed (`presolve_dup_cols_gate.rs:56` carries it too).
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
        assert_eq!(
            sol.status,
            Status::Optimal,
            "reduced solve (layer={mode:?})"
        );
        (sol.objective, sol.x)
    };
    let x_full = result.reductions.postsolve(&reduced_x);
    (
        reduced.num_rows(),
        reduced.num_cols(),
        boxed_cols(reduced),
        obj,
        x_full,
    )
}

/// The no-presolve oracle — a plain solve of the ORIGINAL model. Pinned `Off` explicitly:
/// `Auto` fires only above the row threshold, so a small fixture would silently presolve.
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
            "{label}: x[{j}]={xj} outside [{}, {}] — an implied bound the emitted model does \
             not carry was not actually implied",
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
            "{label}: row {i} activity {act} outside [{}, {}]",
            lp.row_lower[i],
            lp.row_upper[i],
        );
    }
    let obj_full = cx; // `cx` was seeded with `lp.obj_offset` — the original objective, offset in
    assert!(
        (obj_full - obj).abs() <= OPT_TOL * (1.0 + obj.abs()),
        "{label}: postsolved objective {obj_full} != solved objective {obj}",
    );
}

/// A pivot whose box is implied by a **different row** than the equality it sits in — the exact
/// admissibility the row-local derivation cannot see.
///
/// * `E: x0 + x1 + x2 = 10` (three nonzeros, so the doubleton bypass does not apply). From E's
///   own deps alone `x0` is only known to lie in roughly `[-11, 10]`, far looser than its box, so
///   `pivot_is_implied_free_rowlocal` REJECTS it.
/// * `R: x0 + x3 ∈ [0, 5]` with `x3 ∈ [0, 0.5]` implies `x0 ∈ [-0.5, 5]` — at least as tight as
///   `x0`'s explicit `[-1, 6]`, so HiGHS's per-side form ADMITS it, and `R` survives to keep
///   enforcing it after `x0` is folded out.
/// * `S` keeps the deps alive and the model non-trivially constrained.
///
/// `x2` is deliberately **unbounded above**. Without it the fixture cannot tell `Admit` from
/// `Full` at all — every column would already carry finite bounds, so there would be no
/// infinite→finite materialization for `Full` to shield and the geometry assertion would be
/// vacuous. With it, propagation derives `x2 ≤ 11` through `E`: `Admit` seats that (a box appears),
/// `Full` keeps it in the layer (no box). It also does not disturb the admission story — an
/// unbounded dep makes the deps' activity interval open, which is precisely why the row-local
/// derivation rejects `x0`.
fn cross_row_implied_free_lp() -> Lp {
    let n = 4;
    let obj = vec![1.0, 2.0, 3.0, 1.0];
    let col_lower = vec![-1.0, 0.0, 0.0, 0.0];
    let col_upper = vec![6.0, 100.0, INF, 0.5];
    //          x0    x1    x2    x3
    // E:       1.0   1.0   1.0   0      [10, 10]
    // R:       1.0   0     0     1.0    [0, 5]
    // S:       0     1.0   2.0   1.0    [4, INF)
    let grid: [[f64; 4]; 3] = [
        [1.0, 1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 2.0, 1.0],
    ];
    let row_lower = vec![10.0, 0.0, 4.0];
    let row_upper = vec![10.0, 5.0, INF];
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
        name: "cross-row-implied-free".to_string(),
        sense: Sense::Minimize,
        obj,
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower,
        col_upper,
        row_lower,
        row_upper,
        col_type: Vec::<VarType>::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    }
}

#[test]
fn layer_admits_a_cross_row_implied_free_pivot_and_keeps_the_optimum() {
    let lp = cross_row_implied_free_lp();
    let want = oracle(&lp);
    let (rows_off, cols_off, boxed_off, obj_off, x_off) = arm(&lp, ImpliedLayer::Off);
    let (rows_on, cols_on, boxed_on, obj_on, x_on) = arm(&lp, ImpliedLayer::Full);
    // Printed unconditionally: a failing assert below should say WHY, not just THAT.
    eprintln!(
        "fixture: oracle={want}\n  OFF  rows={rows_off} cols={cols_off} boxed={boxed_off} obj={obj_off}\n         \x20 FULL rows={rows_on} cols={cols_on} boxed={boxed_on} obj={obj_on}"
    );

    assert!(
        cols_on < cols_off,
        "non-vacuity: the layer must admit the cross-row implied-free pivot the row-local \
         derivation rejects (off={cols_off} cols, on={cols_on})"
    );
    for (label, obj, x) in [("OFF", obj_off, &x_off), ("ON", obj_on, &x_on)] {
        assert!(
            (obj - want).abs() <= OPT_TOL * (1.0 + want.abs()),
            "{label}: objective {obj} != no-presolve oracle {want}"
        );
        assert_original_feasible(&lp, x, obj, &format!("fixture {label}"));
    }
}

#[test]
fn layer_reaches_the_no_presolve_optimum_on_the_roster() {
    for name in [
        "afiro.mps",
        "adlittle.mps",
        "maximize.mps",
        "node-lp-root-sct2.mps",
    ] {
        let lp = parse_mps(&fixture(name)).unwrap();
        let want = oracle(&lp);
        let (_, _, _, obj_off, x_off) = arm(&lp, ImpliedLayer::Off);
        let (_, _, _, obj_on, x_on) = arm(&lp, ImpliedLayer::Full);
        for (label, obj, x) in [("OFF", obj_off, &x_off), ("ON", obj_on, &x_on)] {
            assert!(
                (obj - want).abs() <= OPT_TOL * (1.0 + want.abs()),
                "{name} {label}: objective {obj} != no-presolve oracle {want}"
            );
            assert_original_feasible(&lp, x, obj, &format!("{name} {label}"));
        }
    }
}

/// The layer ships **`Off`** (: the ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) Admit default returned a wrong optimum on
/// sierra/d2q06c and was reverted the same day): the no-flag shipped config must be the Off arm
/// bit-for-bit, and the `Admit` arm must stay reachable and genuinely different on a fixture the
/// layer's admissibility decides — it is the B arm of the eventual fix. Without this, a
/// future default drift silently turns ABBA arms into the same lever.
#[test]
fn shipped_default_is_the_layer_admit_arm() {
    // ADR 0072 (the certified implied-bound layer and the layer-fed dual pin are the shipped presolve default):
    // the no-flag config is the Admit arm; `off` is the pre-flip carry and must stay reachable
    // and different, so an ABBA can still build both arms from one binary.
    let lp = cross_row_implied_free_lp();
    let noflag = DefaultPresolve::shipped().presolve(&lp);
    let admit = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Admit)
        .presolve(&lp);
    let off = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Off)
        .presolve(&lp);
    assert_eq!(
        noflag.model.val, admit.model.val,
        "the no-flag shipped config must be byte-identical to the Admit arm"
    );
    assert_eq!(noflag.model.col_lower, admit.model.col_lower);
    assert!(
        off.model.num_cols() > noflag.model.num_cols(),
        "the Off arm must stay reachable and actually different (shipped={} cols, off={} cols)",
        noflag.model.num_cols(),
        off.model.num_cols()
    );
}

/// **Mode separation** — `Admit` is the predicate half ALONE. It must eliminate the same
/// cross-row implied-free pivot as `Full`, and must never **shield**: a column side the carry
/// leaves finite stays finite. `Full`, on the same fixture, must leave `x2` unboxed where `Admit`
/// boxes it. Without this pair the two halves cannot be raced apart, and a mode that silently
/// shielded geometry would read as a free win.
///
/// The assertion is deliberately about **boxed-ness, not bound values**. `Admit` can legitimately
/// land a column's box *tighter* than the carry's: bound tightening alone does not set the
/// fixpoint's `changed` flag, so the carry stops after one pass, while `Admit`'s extra
/// substitution buys a second pass that propagates further (`x1` reaches 10.5 rather than 11.0
/// here). That is a downstream consequence of reducing more, not the geometry half engaging —
/// comparing bounds for equality conflates the two.
#[test]
fn admit_mode_reduces_like_full_without_touching_the_geometry() {
    let lp = cross_row_implied_free_lp();
    let want = oracle(&lp);
    let (_, cols_off, boxed_off, _, _) = arm(&lp, ImpliedLayer::Off);
    let (_, cols_admit, boxed_admit, obj_admit, x_admit) = arm(&lp, ImpliedLayer::Admit);
    let (_, cols_full, boxed_full, obj_full, x_full) = arm(&lp, ImpliedLayer::Full);
    eprintln!(
        "modes: oracle={want}\n  OFF   cols={cols_off} boxed={boxed_off}\n\x20 ADMIT cols={cols_admit} \
         boxed={boxed_admit} obj={obj_admit}\n\x20 FULL  cols={cols_full} boxed={boxed_full} obj={obj_full}"
    );

    assert!(
        cols_admit < cols_off,
        "Admit must carry the predicate half (off={cols_off}, admit={cols_admit})"
    );
    assert_eq!(
        cols_admit, cols_full,
        "Admit and Full must admit the same pivots — they differ only in what reaches the model"
    );
    for (label, obj, x) in [("ADMIT", obj_admit, &x_admit), ("FULL", obj_full, &x_full)] {
        assert!(
            (obj - want).abs() <= OPT_TOL * (1.0 + want.abs()),
            "{label}: objective {obj} != no-presolve oracle {want}"
        );
        assert_original_feasible(&lp, x, obj, &format!("fixture {label}"));
    }

    // Admit must never SHIELD: no side the carry leaves finite may come back infinite. Compared by
    // column NAME, since the point of the lever is that a column disappears.
    let carry = DefaultPresolve::shipped().presolve(&lp);
    let admit = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Admit)
        .presolve(&lp);
    let full = DefaultPresolve::shipped()
        .implied_layer(ImpliedLayer::Full)
        .presolve(&lp);
    for j in 0..admit.model.num_cols() {
        let name = &admit.model.col_names[j];
        let Some(c) = (0..carry.model.num_cols()).find(|&c| &carry.model.col_names[c] == name)
        else {
            continue;
        };
        assert_eq!(
            carry.model.col_lower[c].is_finite(),
            admit.model.col_lower[j].is_finite(),
            "Admit changed column {name}'s LOWER finiteness — the geometry half must not engage"
        );
        assert_eq!(
            carry.model.col_upper[c].is_finite(),
            admit.model.col_upper[j].is_finite(),
            "Admit changed column {name}'s UPPER finiteness — the geometry half must not engage"
        );
    }

    // …and Full must: `x2` enters unbounded above, propagation derives `x2 <= 11`, and only Full
    // keeps that out of the emitted model. This is the arm that would go vacuous on a fixture
    // whose columns are all bounded to begin with.
    assert!(
        boxed_full < boxed_admit,
        "Full must shield the manufactured box Admit seats (admit boxed={boxed_admit}, \
         full boxed={boxed_full})"
    );
    assert_eq!(
        full.model.num_cols(),
        admit.model.num_cols(),
        "the two modes must differ in bounds, not in what they eliminate"
    );
}

/// **Hard tier — the measured admission split.** greenbea is 92% equality rows and its
/// aggregator is admissibility-bound, so the layer must reduce it strictly further. 80bau3b has
/// ZERO equality rows, so the implied-free predicate is never consulted there: its reduced model
/// must come out the identical shape, while the geometry still changes — which is what proves the
/// two halves of the lever are separable and that greenbea's extra reduction is the predicate,
/// not the reshaping.
///
/// **Both instances run with the dual pin off (re-derived 2026-09-18).** ADR 0072 (the certified
/// implied-bound layer and the layer-fed dual pin are the shipped presolve default) turned the pin
/// on, and the pin rewrites a row whose dual is provably one-signed into an equation. With it on,
/// 80bau3b's reduced model carries 51 equations under `Off` and 92 under `Full` (the layer feeds
/// the pin a second turn after propagation), the predicate admits pivots through them, and the
/// shapes part: 1981×9007 against 1683×8696. That is the pin working, not the predicate
/// misfiring, but it removes the premise the split rests on. With the pin off 80bau3b keeps zero
/// equations in both arms (1991×9013 each, boxed 7642 → 2962) and greenbea still reduces strictly
/// further (1261×3294 → 1123×3156). The test asserts the zero-equation premise itself, so a future
/// rule that manufactures equations fails here with the reason rather than as a shape mismatch.
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn layer_admission_split_greenbea_vs_80bau3b() {
    let split = DefaultPresolve::shipped().dual_pin(false);
    let greenbea = parse_mps(&fixture("greenbea.mps")).unwrap();
    let (rows_off, cols_off, boxed_off, obj_off, x_off) =
        arm_on(split, &greenbea, ImpliedLayer::Off);
    let (rows_on, cols_on, boxed_on, obj_on, x_on) = arm_on(split, &greenbea, ImpliedLayer::Full);
    assert!(
        rows_on < rows_off && cols_on < cols_off,
        "greenbea: the layer must admit pivots the row-local form rejects \
         (off={rows_off}x{cols_off}, on={rows_on}x{cols_on})"
    );
    assert!(
        boxed_on < boxed_off,
        "greenbea: the layer must stop manufacturing boxes (off={boxed_off}, on={boxed_on})"
    );
    assert!(
        (obj_off - obj_on).abs() <= OPT_TOL * (1.0 + obj_off.abs()),
        "greenbea: same optimum off={obj_off} on={obj_on}"
    );
    assert_original_feasible(&greenbea, &x_off, obj_off, "greenbea OFF");
    assert_original_feasible(&greenbea, &x_on, obj_on, "greenbea ON");

    let bau = parse_mps(&fixture("80bau3b.mps")).unwrap();
    assert_eq!(
        equality_rows(&bau),
        0,
        "80bau3b's input model must have no equation — the premise of the split"
    );
    for mode in [ImpliedLayer::Off, ImpliedLayer::Full] {
        let reduced = split.implied_layer(mode).presolve(&bau).model;
        assert_eq!(
            equality_rows(&reduced),
            0,
            "80bau3b (layer={mode:?}): presolve manufactured equations, so the implied-free \
             predicate has rows to be consulted on and the shape assertion below no longer \
             isolates the geometry half"
        );
    }
    let (rows_off, cols_off, boxed_off, obj_off, x_off) = arm_on(split, &bau, ImpliedLayer::Off);
    let (rows_on, cols_on, boxed_on, obj_on, x_on) = arm_on(split, &bau, ImpliedLayer::Full);
    assert_eq!(
        (rows_on, cols_on),
        (rows_off, cols_off),
        "80bau3b has no equality row, so the implied-free predicate cannot admit anything — the \
         reduced model's SHAPE must be unchanged"
    );
    assert!(
        boxed_on < boxed_off,
        "80bau3b: the geometry half must still fire (off={boxed_off}, on={boxed_on})"
    );
    assert!(
        (obj_off - obj_on).abs() <= OPT_TOL * (1.0 + obj_off.abs()),
        "80bau3b: same optimum off={obj_off} on={obj_on}"
    );
    assert_original_feasible(&bau, &x_off, obj_off, "80bau3b OFF");
    assert_original_feasible(&bau, &x_on, obj_on, "80bau3b ON");
}
