//! **drain-cursor — correctness gate.** The multi-substitution drain's resume cursor
//! ([`DefaultPresolve::drain_cursor`] / `lp.simplex.presolve.drain = "cursor" | "rescan"`) removes the
//! rescan-from-0-per-acceptance accidental quadratic (26.6% of greenbea's post-flip wall). The
//! cursor defers a behind-the-cursor re-eligibility to the next outer fixpoint pass, so the
//! substitution ORDER can differ (measured: 11/12 golden instances byte-identical; ganges
//! reorders) — a same-optimum semantics change, hence the two-arm gate:
//!
//! * **Reduction-power parity + same-optimum** — both arms reach the same reduced dimensions and
//!   the identical optimum end-to-end (`presolve → solve(reduced, presolve OFF)`).
//! * **Non-vacuity** (`#[ignore]` hard tier) — on a measured divergence witness (greenbea under
//!   the shipped presolve; ganges, the golden corpus's witness, no longer diverges there), the two
//!   arms' REDUCED MODELS must actually differ (the engagement proof: if the seam were silently
//!   dead both arms would be byte-identical there) while dimensions and optimum still agree.
//! * **Default pinning** — the no-flag `shipped()` config equals the cursor arm bit-for-bit (the
//!   flipped default) until a deliberate flip changes it.

use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode};
use einheit_lp::solution::Status;
use einheit_lp::{Devex, SparseLu, simplex};
use einheit_model::Lp;
use einheit_model::mps::parse_mps;

mod common;
use common::fixture;

const OPT_TOL: f64 = 1e-6;

/// Presolve with the given drain arm and solve the reduced model (presolve OFF — the reduced
/// model IS the arm's product). Returns (reduced-rows, reduced-cols, total objective).
fn arm(lp: &Lp, cursor: bool) -> (usize, usize, f64) {
    let result = DefaultPresolve::shipped().drain_cursor(cursor).presolve(lp);
    assert!(
        matches!(result.status, PresolveStatus::Reduced),
        "presolve must not decide the instance here"
    );
    let reduced = &result.model;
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
    assert_eq!(sol.status, Status::Optimal);
    (
        reduced.num_rows(),
        reduced.num_cols(),
        sol.objective - lp.obj_offset,
    )
}

/// **Parity + same-optimum, fast roster.**
#[test]
fn drain_arms_reduce_identically_and_reach_the_same_optimum() {
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let (r_rows, r_cols, r_obj) = arm(&lp, false);
        let (c_rows, c_cols, c_obj) = arm(&lp, true);
        assert_eq!(r_rows, c_rows, "{name}: reduced row count must match");
        assert_eq!(r_cols, c_cols, "{name}: reduced col count must match");
        assert!(
            (r_obj - c_obj).abs() <= OPT_TOL * (1.0 + r_obj.abs()),
            "{name}: same optimum required (rescan {r_obj} vs cursor {c_obj})"
        );
    }
}

/// **Default pinning (ADR 0018 (The multi-substitution drain resumes at a cursor (no rescan-from-0))).** The no-flag shipped config IS the cursor drain: identical
/// reduced matrices bit-for-bit vs an explicit `drain_cursor(true)` — a silent re-default cannot
/// make the ABBA's arms the same lever. Updated deliberately at any future flip, never silently.
#[test]
fn no_flag_shipped_is_the_cursor_drain() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("parse fixture");
    let a = DefaultPresolve::shipped().presolve(&lp);
    let b = DefaultPresolve::shipped().drain_cursor(true).presolve(&lp);
    assert_eq!(a.model.col_ptr, b.model.col_ptr);
    assert_eq!(a.model.row_idx, b.model.row_idx);
    assert_eq!(
        a.model.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.model.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );
}

/// Resolve a cache-only instance from this checkout or the main checkout's gitignored cache
/// (the refactor-gate's resolution rule, inlined). Fails loudly when absent — a gate must not
/// pass on a skipped precondition — unless the same escape hatch is set.
fn cache_instance(name: &str) -> String {
    let path = common::find_in_cache("instances", name).unwrap_or_else(|| {
        panic!(
            "cache instance {name} not found in {:?} — the gate must not pass vacuously",
            common::cache_dirs("instances")
        )
    });
    std::fs::read_to_string(&path).expect("read cache instance")
}

/// Whether the two drain arms emit byte-identical reduced models on `lp`.
fn arms_identical(lp: &Lp) -> bool {
    let a = DefaultPresolve::shipped().drain_cursor(false).presolve(lp);
    let b = DefaultPresolve::shipped().drain_cursor(true).presolve(lp);
    a.model.col_ptr == b.model.col_ptr
        && a.model.row_idx == b.model.row_idx
        && a.model.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            == b.model.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
}

/// Both drain arms reach the same optimum on `lp`, and neither loses reduction power
/// catastrophically.
fn assert_arms_agree_in_outcome(name: &str, lp: &Lp) {
    let (r_rows, _r_cols, r_obj) = arm(lp, false);
    let (c_rows, _c_cols, c_obj) = arm(lp, true);
    // Exact dimension parity is NOT the contract here — order changes fill-cap admissibility, so
    // the arms may legitimately settle a few reductions apart (the precedent: "the reduced LP
    // may differ by a reduction or two"; measured on ganges before the ADR 0072 (the certified implied-bound layer and the layer-fed dual pin are the shipped presolve default) flip: rescan 728
    // rows vs cursor 721 — the cursor reduces slightly FURTHER). Guard only against a catastrophic
    // reduction-power loss.
    assert!(
        r_rows.abs_diff(c_rows) <= 16,
        "{name}: reduction power diverged catastrophically (rescan {r_rows} vs cursor {c_rows})"
    );
    assert!(
        (r_obj - c_obj).abs() <= OPT_TOL * (1.0 + r_obj.abs()),
        "{name}: same optimum required (rescan {r_obj} vs cursor {c_obj})"
    );
}

/// **Non-vacuity + same-optimum at scale** (nightly `--run-ignored all`). The witness is an
/// instance on which the two arms' reduced models MUST differ — proving the seam actually changes
/// the drain under the shipped configuration — while both arms reach the same optimum.
///
/// **The witness is greenbea, not ganges (re-derived 2026-09-18).** ganges was the witness the
/// golden corpus found. Since ADR 0072 (the certified implied-bound layer and the layer-fed dual pin
/// are the shipped presolve default) the shipped presolve reduces it to 454×702 in both arms,
/// byte-identical, so a ganges divergence assert tests a configuration that no longer ships (it
/// still diverges with the layer off: rescan 496×747, cursor 496×744). Measured over every
/// committed fixture and cached instance under the shipped config, greenbea is the one that
/// diverges: both arms 1126×3159, with different reduced models. ganges stays below as a
/// same-optimum arm, since it is the instance the drain's reduction-power guard was written for.
#[test]
#[ignore = "slow Netlib LP and a cache-only instance; nightly --run-ignored all"]
fn drain_arms_diverge_in_order_but_agree_in_outcome() {
    let greenbea = parse_mps(&fixture("greenbea.mps")).expect("parse greenbea");
    assert!(
        !arms_identical(&greenbea),
        "greenbea is the measured divergence witness under the shipped presolve — byte-identical \
         arms mean the drain seam is silently dead there (the non-vacuity arm). Re-derive the \
         witness over the fixtures and cached instances before editing this assertion"
    );
    assert_arms_agree_in_outcome("greenbea", &greenbea);

    let ganges = parse_mps(&cache_instance("ganges.mps")).expect("parse ganges");
    assert_arms_agree_in_outcome("ganges", &ganges);
}
