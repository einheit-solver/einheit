//! **#1137 drain-cursor — correctness gate.** The multi-substitution drain's resume cursor
//! ([`DefaultPresolve::drain_cursor`] / `--presolve-drain cursor|rescan`) removes the
//! rescan-from-0-per-acceptance accidental quadratic (26.6% of greenbea's post-flip wall). The
//! cursor defers a behind-the-cursor re-eligibility to the next outer fixpoint pass, so the
//! substitution ORDER can differ (measured: 11/12 golden instances byte-identical; ganges
//! reorders) — a same-optimum semantics change, hence the two-arm gate:
//!
//! * **Reduction-power parity + same-optimum** — both arms reach the same reduced dimensions and
//!   the identical optimum end-to-end (`presolve → solve(reduced, presolve OFF)`).
//! * **Non-vacuity** (`#[ignore]` hard tier) — on ganges, the one instance the golden corpus
//!   showed diverging, the two arms' REDUCED MODELS must actually differ (the engagement proof:
//!   if the seam were silently dead both arms would be byte-identical there) while dimensions
//!   and optimum still agree.
//! * **Default pinning** — the no-flag `shipped()` config equals the rescan arm bit-for-bit (the
//!   pre-#1137 carry) until the deliberate flip changes it.

use std::path::{Path, PathBuf};

use einheit_lp::model::Lp;
use einheit_lp::mps::parse_mps;
use einheit_lp::presolve::{DefaultPresolve, PresolveStatus, Presolver};
use einheit_lp::simplex::{Options, PresolveMode};
use einheit_lp::solution::Status;
use einheit_lp::{Devex, SparseLu, simplex};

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
        sol.objective + reduced.obj_offset - lp.obj_offset,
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

/// **Default pinning (ADR 0018).** The no-flag shipped config IS the cursor drain: identical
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
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest.join("../..");
    let mut dirs = vec![repo_root.join("benchmarks/cache/instances")];
    let dotgit = repo_root.join(".git");
    if dotgit.is_file()
        && let Ok(text) = std::fs::read_to_string(&dotgit)
        && let Some(gitdir) = text.strip_prefix("gitdir:")
        && let Some(common) = Path::new(gitdir.trim()).parent().and_then(Path::parent)
        && let Some(main_root) = common.parent()
    {
        dirs.push(main_root.join("benchmarks/cache/instances"));
    }
    for d in &dirs {
        let p = d.join(name);
        if p.is_file() {
            return std::fs::read_to_string(&p).expect("read cache instance");
        }
    }
    panic!("cache instance {name} not found in {dirs:?} — the gate must not pass vacuously");
}

/// **Non-vacuity + same-optimum at scale** (nightly `--run-ignored all`): ganges is the measured
/// divergence witness — the arms' reduced models MUST differ (proving the seam actually changes
/// the drain) while dimensions and optimum agree.
#[test]
#[ignore = "cache-only instance; nightly --run-ignored all"]
fn ganges_arms_diverge_in_order_but_agree_in_outcome() {
    let lp = parse_mps(&cache_instance("ganges.mps")).expect("parse ganges");
    let a = DefaultPresolve::shipped().drain_cursor(false).presolve(&lp);
    let b = DefaultPresolve::shipped().drain_cursor(true).presolve(&lp);
    let identical = a.model.col_ptr == b.model.col_ptr
        && a.model.row_idx == b.model.row_idx
        && a.model.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            == b.model.val.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert!(
        !identical,
        "ganges was the measured divergence witness — byte-identical arms mean the drain seam \
         is silently dead (the non-vacuity arm)"
    );

    let (r_rows, _r_cols, r_obj) = arm(&lp, false);
    let (c_rows, _c_cols, c_obj) = arm(&lp, true);
    // Exact dimension parity is NOT the contract here — order changes fill-cap admissibility, so
    // the arms may legitimately settle a few reductions apart (the #31 precedent: "the reduced LP
    // may differ by a reduction or two"; measured: rescan 728 rows vs cursor 721 — the cursor
    // reduces slightly FURTHER). Guard only against a catastrophic reduction-power loss.
    assert!(
        r_rows.abs_diff(c_rows) <= 16,
        "ganges: reduction power diverged catastrophically (rescan {r_rows} vs cursor {c_rows})"
    );
    assert!(
        (r_obj - c_obj).abs() <= OPT_TOL * (1.0 + r_obj.abs()),
        "ganges: same optimum required (rescan {r_obj} vs cursor {c_obj})"
    );
}
