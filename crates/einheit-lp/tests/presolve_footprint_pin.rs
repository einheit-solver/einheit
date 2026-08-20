//! **Presolve reduction-footprint pin (#1507).**
//!
//! The other presolve gates assert the *answer* survives a reduction. None of them asserts that a
//! given model reduces to the *same shape* — so a change to the substitution pass could quietly
//! take a different set of reductions while every round-trip test stayed green, and the only tell
//! would be a benchmark moving weeks later. #1507's whole lane is "same reductions, cheaper pass",
//! and this is the test that makes that claim checkable rather than argued.
//!
//! For each fixture it records the shipped presolver's footprint — surviving rows/cols/nnz, the
//! per-rule reduction counts, and the fixpoint pass count — and compares it against a pinned
//! table.
//!
//! **A failure here is not automatically a bug.** A deliberate reduction-power change (#1450,
//! #1446) is *meant* to move these numbers; the pin's job is to make that movement explicit and
//! reviewed rather than silent. A purely mechanical change (a cheaper scan, a cache, a layout
//! move) must leave every row untouched. The panic prints the whole actual table so the new
//! expectations can be read off in one run.
//!
//! Re-pinned 2026-08-16 for ADR 0047 (the doubleton exemption ships): 25fv47 729 → 720 rows
//! (subst 44 → 53), greenbea 1411 → 1408 (558 → 561), degen3 1487 → 1412 (16 → 91) — the
//! net-fill-positive doubletons the strict revert arm used to refuse.

mod common;

use common::fixture;
use einheit_lp::mps::parse_mps;
use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};

/// One fixture's footprint, rendered as a single comparable line.
fn footprint(name: &str) -> String {
    let lp = parse_mps(&fixture(name)).expect("fixture parses");
    let res = DefaultPresolve::shipped().presolve(&lp);
    if matches!(res.status, PresolveStatus::Infeasible) {
        return "infeasible".to_string();
    }
    let s = res.stats(&lp);
    format!(
        "rows={} cols={} nnz={} fixed={} subst={} merged={} absorbed={} passes={}",
        s.rows_after,
        s.cols_after,
        s.nnz_after,
        s.fixed_columns,
        res.reductions.substituted_columns(),
        s.merged_columns,
        s.absorbed_columns,
        s.passes,
    )
}

/// The pinned footprints, one line per fixture. Regenerate from the panic output when a
/// reduction-power change intends to move them.
const PINNED: &[(&str, &str)] = &[
    (
        "afiro.mps",
        "rows=15 cols=24 nnz=61 fixed=0 subst=8 merged=0 absorbed=0 passes=3",
    ),
    (
        "adlittle.mps",
        "rows=53 cols=95 nnz=373 fixed=1 subst=0 merged=0 absorbed=1 passes=2",
    ),
    (
        "25fv47.mps",
        "rows=685 cols=1454 nnz=9818 fixed=25 subst=88 merged=0 absorbed=4 passes=5",
    ),
    (
        "80bau3b.mps",
        "rows=2012 cols=9175 nnz=19799 fixed=551 subst=0 merged=49 absorbed=24 passes=3",
    ),
    (
        "greenbea.mps",
        "rows=1349 cols=3386 nnz=21555 fixed=1227 subst=628 merged=141 absorbed=23 passes=8",
    ),
    (
        "degen3.mps",
        "rows=1408 cols=1723 nnz=24430 fixed=0 subst=95 merged=0 absorbed=0 passes=2",
    ),
    (
        "ran14x18-disj-8.mps",
        "rows=447 cols=504 nnz=10277 fixed=0 subst=0 merged=0 absorbed=0 passes=1",
    ),
    (
        "sections.mps",
        "rows=1 cols=4 nnz=2 fixed=1 subst=0 merged=0 absorbed=2 passes=2",
    ),
    (
        "node-lp-root-qap10.mps",
        "rows=1820 cols=4150 nnz=18200 fixed=0 subst=0 merged=0 absorbed=0 passes=1",
    ),
    (
        "node-lp-root-sct2.mps",
        "rows=1659 cols=3663 nnz=20255 fixed=2213 subst=9 merged=0 absorbed=0 passes=3",
    ),
    (
        "node-lp-root-neos-5107597-kakapo.mps",
        "rows=3249 cols=3057 nnz=9702 fixed=0 subst=57 merged=0 absorbed=0 passes=2",
    ),
];

#[test]
fn shipped_presolve_reduction_footprint_is_pinned() {
    let mut actual = Vec::new();
    let mut bad = Vec::new();
    for &(name, want) in PINNED {
        let got = footprint(name);
        actual.push(format!("    ({name:?}, {got:?}),"));
        if got != want {
            bad.push(format!("  {name}\n    want {want}\n    got  {got}"));
        }
    }
    assert!(
        bad.is_empty(),
        "#1507: the shipped presolver's reduction footprint moved.\n\n{}\n\nA mechanical change \
         (a cheaper scan, a cache, a layout move) must leave every row untouched — if this fired \
         on one, it changed WHAT presolve computes and not just how fast. A deliberate \
         reduction-power change may repin; the full actual table is:\n\n{}\n",
        bad.join("\n"),
        actual.join("\n"),
    );
}
