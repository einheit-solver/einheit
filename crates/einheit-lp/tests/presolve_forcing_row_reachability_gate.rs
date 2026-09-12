//! **The forcing-row rule's reachability** — asserted on the rule's own count, not inferred from a
//! reduction footprint.
//!
//! `drop_forcing_rows` (stage `h`) fires on **nothing** across eighteen models: the eleven
//! `presolve_footprint_pin` fixtures plus seven presolve-heavy cells, greenbea included — and
//! greenbea is the model the rule was added for. Bound propagation (stage `c`) runs four stages
//! ahead and derives the same fixings, so by the time `h` looks the columns are gone and the row is
//! empty.
//!
//! **Why this case reads a counter rather than a footprint.** The obvious test is "build a forcing
//! row and check the model folds". It does not work, and the failure is instructive: presolve folds
//! small models *completely*, by whatever route is available. A one-row two-column LP reduces to
//! `(0 rows, 0 cols)` at **every** activity margin — exactly forcing, inside the tolerance band,
//! and three orders outside it at 0.5 — and it still does so with the dual pin off and the
//! dominated-column rule off. A footprint cannot separate this rule from the four that would finish
//! the job anyway, so `PresolveResult::forcing_rows` is exposed and asserted instead.
//!
//! That mirrors `pinned_rows`, and for the same reason: a lever whose reduction another rule also
//! makes needs a firing observable, or a gate on it passes vacuously.
//!
//! * **FRR-1** ([`the_rule_fires_on_nothing_and_the_counter_says_so`]): on a one-row model the
//!   count is zero at every activity margin — propagation gets there first and the row is gone.
//! * **FRR-2** ([`the_rule_is_reachable_and_this_is_the_model_that_reaches_it`]): and on a model
//!   presolve cannot fold to nothing, the count is **one**. The rule is reachable. The census that
//!   motivates removing it measured the reduction FOOTPRINT, which is a weaker claim: it says
//!   whatever `h` does, some other rule also does — not that `h` never runs.
//! * **FRR-3** ([`the_counter_reaches_the_result`]): the plumbing complement.

use einheit_lp::model::{Lp, Sense};
use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};

const INF: f64 = f64::INFINITY;

/// `min x0 + x1` subject to one `≥` row `x0 + x1 ≥ 1`, each column boxed `[0, half]`, so the row's
/// maximum activity is `2·half` and `margin = 2·half − 1` is how far it clears its own bound.
///
/// The costs are `1.0` deliberately: both columns live in exactly one row, so the slack-column
/// absorption would remove them outright, and that arm skips any column carrying an objective cost.
fn one_forcing_row(margin: f64) -> Lp {
    let half = (1.0 + margin) / 2.0;
    Lp {
        name: "forcing-row-reachability".into(),
        sense: Sense::Minimize,
        obj: vec![1.0, 1.0],
        obj_offset: 0.0,
        col_ptr: vec![0, 1, 2],
        row_idx: vec![0, 0],
        val: vec![1.0, 1.0],
        col_lower: vec![0.0, 0.0],
        col_upper: vec![half, half],
        row_lower: vec![1.0],
        row_upper: vec![INF],
        col_type: Vec::new(),
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["c0".into()],
    }
}

/// A model presolve cannot fold to nothing: three rows over six columns with asymmetric costs, one
/// of them a `≥` row whose activity is pinned to its bound.
fn a_forcing_row_among_others() -> Lp {
    // columns 0..3 sit in the forcing row; 4 and 5 tie the other two rows together.
    let mut col_ptr = vec![0usize];
    let mut row_idx: Vec<usize> = Vec::new();
    let mut val: Vec<f64> = Vec::new();
    for j in 0..6 {
        if j < 4 {
            row_idx.push(0);
            val.push(1.0);
        }
        row_idx.push(1 + (j % 2));
        val.push(if j % 2 == 0 { 1.0 } else { 2.0 });
        col_ptr.push(row_idx.len());
    }
    Lp {
        name: "forcing-among-others".into(),
        sense: Sense::Minimize,
        obj: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; 6],
        col_upper: vec![0.25, 0.25, 0.25, 0.25, 10.0, 10.0],
        // row 0's maximum activity is exactly 1.0 — forcing at the max end.
        row_lower: vec![1.0, 1.0, 1.0],
        row_upper: vec![INF, INF, INF],
        col_type: Vec::new(),
        col_names: (0..6).map(|j| format!("x{j}")).collect(),
        row_names: (0..3).map(|i| format!("c{i}")).collect(),
    }
}

fn forcing_count(lp: &Lp) -> u32 {
    let res = DefaultPresolve::shipped().presolve(lp);
    assert_ne!(
        res.status,
        PresolveStatus::Infeasible,
        "every fixture here is feasible by construction"
    );
    res.forcing_rows
}

/// **FRR-1.** The census claim, asserted rather than described.
#[test]
fn the_rule_fires_on_nothing_and_the_counter_says_so() {
    // exactly forcing, inside the tolerance band, and well outside it
    for margin in [0.0, 1.5e-9, 1e-7, 1e-6, 1e-3, 0.5] {
        assert_eq!(
            forcing_count(&one_forcing_row(margin)),
            0,
            "the forcing rule fired on a one-row model at margin {margin:e}. That is NEWS, not a \
             failure: propagation derives the same fixings four stages earlier on every model \
             measured so far, which is why the rule's removal is tracked. Read the count before \
             assuming a regression"
        );
    }
}

/// **FRR-2.** The rule IS reachable, and this is the model that reaches it.
///
/// Measured, not predicted: the count is `1` here. That matters because the census this rule's
/// removal rests on measured the **reduction footprint** — "make `h` a no-op and every model's
/// `rows_after`/`cols_after`/`passes` are unchanged" — which is a strictly weaker statement than
/// "the rule never fires". It says whatever `h` does, some other rule also does. A rule can fire on
/// every pass and still leave the footprint untouched, because presolve runs to a fixpoint and
/// propagation derives the same fixings one pass later.
///
/// So this case pins the distinction: **removing the rule is not removing a no-op.** It is removing
/// a reduction that is made anyway, possibly a pass later, and that is what the ADR has to argue.
#[test]
fn the_rule_is_reachable_and_this_is_the_model_that_reaches_it() {
    assert_eq!(
        forcing_count(&a_forcing_row_among_others()),
        1,
        "this fixture exists to make the forcing rule fire — a row whose maximum activity equals \
         its lower bound exactly, among other rows so presolve cannot fold the model to nothing. \
         Reading 0 means the rule stopped being reachable, which is the thing this case watches"
    );
}

/// **FRR-3.** Without this, FRR-1 would pass on a counter nobody had wired up.
#[test]
fn the_counter_reaches_the_result() {
    let lp = a_forcing_row_among_others();
    let res = DefaultPresolve::shipped().presolve(&lp);
    assert!(
        res.pinned_rows > 0 || res.passes > 0,
        "the fixture must actually reach the pass loop, or FRR-1's zero says nothing about the \
         forcing rule: passes={} pinned={}",
        res.passes,
        res.pinned_rows
    );
    // and the field is threaded from the same place `pinned_rows` is: an identity presolve reports
    // zero for both, a real one reports whatever the rules did.
    assert_eq!(
        res.forcing_rows, 1,
        "the same fixture FRR-2 reads, through the same field — the counter is threaded from the \
         rule to the result rather than defaulting"
    );
}
