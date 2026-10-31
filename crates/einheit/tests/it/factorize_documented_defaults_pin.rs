//! **The factorization flags' documented-default pin**.
//!
//! Two CLI doc statements about the factorization drifted from the code and cost two invalid
//! experiments in one session. Prose cannot be trusted to stay true, so the facts the help text
//! asserts are pinned here against what the resolver actually returns. Changing a default stays
//! allowed — it just cannot happen silently: the pin and the help text move in the same PR, the
//! same discipline as [`carry_composition_pin`].
//!
//! ## What went wrong, and what each test prevents
//!
//! **`lp.simplex.factorization.use`** had no doc bullet at all — only a usage line listing
//! `markowitz|flat_csc|bump`, `markowitz` first, saying nothing about which ships. Passing the flag
//! "to select the default" therefore selected a superseded lineage measured **6–8× slower** on a
//! large forge instance. [`default_backend_is_bump`] pins the shipped resolution.
//!
//! **`lp.simplex.factorization.markowitz_limit`** was documented as defaulting to "the math-signed cap-8, matching the
//! HiGHS default" while the code shipped `search_limit: None` (the exact bucketed search) — the
//! help text had promoted an aspirational constant into a claimed default, and this pin held the
//! line at no-flag ≡ `exact`. Since the 2026-08-20 promotion (Cruise 0.9401 same-binary ABBA;
//! the exact search is fill-adverse on dense bumps — maros-r7 fill 219,810 exact vs 139,581
//! capped) the compiled default IS `DEFAULT_SEARCH_LIMIT = 8`, and
//! [`default_markowitz_search_is_cap8`] pins that no-flag ≡ `lp.simplex.factorization.markowitz_limit = 8`, with `exact`
//! remaining the reachable oracle arm.
//!
//! ## And the knob is NOT inert, contrary to an earlier verdict
//!
//! `2026-08-12-factorize-backend-knob-trap (Hypothesis — is the rebuild's cost the Markowitz search, or its data layout?)` concluded that `search_limit` "appears only in
//! `BumpInvert::invert`'s signature, never in its body", making the knob inert under the shipped
//! kernel. That is wrong: the body forwards it to `markowitz_eliminate_flat`, which forwards it to
//! `choose_pivot_flat`, which uses it as the candidate cap. The non-vacuity arm of
//! [`default_markowitz_search_is_exact_not_capped`] is the standing proof — it asserts a tight cap
//! **moves an observable**, so the pin above can only be green because the default really is
//! `exact` rather than because nothing responds to the knob at all.
//!
//! Its wall effect is small, which is a separate fact and not the same as inert: the arithmetic-free
//! triangular peel takes 95%+ of the elimination steps and performs no pivot search, so the cap only
//! reaches the few percent of steps that reach the bump
//! (`2026-08-12-bump-invert-setup-cost (Hypothesis — how much of an LU rebuild is setup, not elimination?)/verdict`).

use crate::common;

use common::fixture;
use einheit::lp::basis::SparseLu;
use einheit::lp::simplex::{Options, PresolveMode, solve_with_basis};
use einheit::lp::solution::{Solution, Status};
use einheit::model::Lp;
use einheit::model::mps::parse_mps;

/// `adlittle` — the smallest committed fixture whose basis leaves the peel a **real Markowitz bump**,
/// so the candidate cap has something to act on.
///
/// The instance is chosen by measurement, not taste. Sweeping the fixture set under
/// `lp.simplex.factorization.markowitz_limit = 2` vs the default, **9 of 11 respond** (`adlittle`, `25fv47`, `degen3`,
/// `80bau3b`, `greenbea`, `ran14x18-disj-8`, `midband-probe`, `node-lp-root-qap10`,
/// `node-lp-root-sct2`) and **two do not** (`afiro` and `node-lp-root-neos-5107597-kakapo`, whose
/// bases peel completely — the arithmetic-free peel handles every step, so no pivot search runs and
/// the cap is never consulted). A synthetic banded LP was tried first and was one of the
/// peels-completely cases, which is why this reaches for a real instance.
///
/// `adlittle` is the cheapest of the nine: m = 56, 102 iterations, and the cap moves iterations
/// 102 → 106 and `lu_fill_sum` 381 → 378.
fn bumpy_lp() -> Lp {
    parse_mps(&fixture("adlittle.mps")).expect("adlittle fixture parses")
}

/// Solve with the search limit the CLI would have produced for each arm: `None` is the no-flag
/// path (`SparseLu::new`), `Some(None)` is `lp.simplex.factorization.markowitz_limit = "exact"`, `Some(Some(n))` is
/// `lp.simplex.factorization.markowitz_limit = "n"`. Mirrors `cli/lp.rs`'s `inner_solve` exactly.
fn solve_at(lp: &Lp, limit: Option<Option<usize>>) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let m = lp.num_rows();
    let basis = match limit {
        Some(Some(n)) => SparseLu::with_search_limit(m, n),
        Some(None) => SparseLu::with_exact_search(m),
        None => SparseLu::new(m),
    };
    solve_with_basis(lp, &opts, basis)
}

/// The shipped INVERT backend is `bump`, which is what the help text now says. The second half is
/// the non-vacuity arm: a reporter that returned a constant would pass the pin and prove nothing.
#[test]
fn default_backend_is_bump() {
    assert_eq!(
        SparseLu::new(8).invert_backend_name(),
        "bump",
        "the shipped INVERT backend moved; update the lp.simplex.factorization.use help text in the same PR"
    );

    for name in ["markowitz", "flat_csc", "bump"] {
        let lu = SparseLu::new(8).invert_backend(name).unwrap_or_else(|| {
            panic!("--set lp.simplex.factorization.use={name} must stay selectable")
        });
        assert_eq!(
            lu.invert_backend_name(),
            name,
            "invert_backend_name must report the kernel actually selected"
        );
    }
}

/// **The default Markowitz search is the cap-8, not `exact`** (the 2026-08-20 promotion). No-flag
/// and `lp.simplex.factorization.markowitz_limit = 8` must be indistinguishable, because both resolve to
/// `search_limit = Some(8)`.
///
/// The non-vacuity arm asserts the default genuinely differs from the `exact` oracle arm on a
/// fixture whose bump responds to the cap (25fv47: the promotion ABBA moved its path 1188 → 769
/// iterations presolve-on), which is what stops the equality above from being green for the wrong
/// reason — a build where `lp.simplex.factorization.markowitz_limit` stopped reaching the kernel would make every arm
/// identical and fail HERE rather than passing the pin vacuously.
#[test]
fn default_markowitz_search_is_cap8() {
    let lp = bumpy_lp();
    let no_flag = solve_at(&lp, None);
    let cap8 = solve_at(&lp, Some(Some(8)));
    let capped2 = solve_at(&lp, Some(Some(2)));
    let exact = solve_at(&lp, Some(None));

    for (name, sol) in [
        ("no-flag", &no_flag),
        ("cap-8", &cap8),
        ("cap-2", &capped2),
        ("exact", &exact),
    ] {
        assert_eq!(sol.status, Status::Optimal, "{name} arm must solve");
    }

    // The pin: the compiled default IS the cap-8 search.
    assert_eq!(
        (no_flag.iters, no_flag.lu_fill_peak, no_flag.lu_fill_sum),
        (cap8.iters, cap8.lu_fill_peak, cap8.lu_fill_sum),
        "the default must be identical to lp.simplex.factorization.markowitz_limit = 8; if the compiled default moved again, \
         say so in the lp.simplex.factorization.markowitz_limit help text in the same PR"
    );

    // Non-vacuity: the cap reaches the shipped kernel and steers its pivot search (adlittle's
    // bump responds to cap-2 — iterations 102 → 106 vs exact — so identical-everywhere means the
    // knob stopped reaching the kernel).
    assert_ne!(
        (exact.iters, exact.lu_fill_peak, exact.lu_fill_sum),
        (capped2.iters, capped2.lu_fill_peak, capped2.lu_fill_sum),
        "a cap of 2 moved no observable on adlittle — either this basis now peels completely (pick \
         another of the nine responders named on `bumpy_lp`) or lp.simplex.factorization.markowitz_limit has stopped \
         reaching the shipped kernel, which would make the pin above vacuous"
    );

    // Same optimum on every arm: the cap changes the pivot order, never the answer.
    for (name, sol) in [("no-flag/cap-8", &no_flag), ("cap-2", &capped2)] {
        let tol = 1e-6 * (1.0 + exact.objective.abs());
        assert!(
            (sol.objective - exact.objective).abs() < tol,
            "{name}: capping the candidate scan must not move the optimum ({} vs exact {})",
            sol.objective,
            exact.objective
        );
    }
}

/// **The same-optimum gate on a bump the cap decisively re-orders.** 25fv47 is the committed
/// fixture where the promotion measured the largest path change; its default (cap-8) arm must
/// reach the exact arm's optimum. Guarded non-vacuous: on a build where the two arms coincide the
/// path-difference assert fires, pointing at a kernel that stopped consulting the cap.
#[test]
fn cap8_default_reaches_the_exact_optimum_on_25fv47() {
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47 fixture parses");
    let default_arm = solve_at(&lp, None);
    let exact = solve_at(&lp, Some(None));
    assert_eq!(default_arm.status, Status::Optimal);
    assert_eq!(exact.status, Status::Optimal);
    let tol = 1e-6 * (1.0 + exact.objective.abs());
    assert!(
        (default_arm.objective - exact.objective).abs() < tol,
        "cap-8 default must reach the exact-search optimum on 25fv47 ({} vs {})",
        default_arm.objective,
        exact.objective
    );
    assert_ne!(
        (default_arm.iters, default_arm.lu_fill_peak),
        (exact.iters, exact.lu_fill_peak),
        "25fv47's path no longer responds to the cap — the same-optimum assert above just went \
         vacuous; re-verify the cap reaches the kernel and pick a responding fixture"
    );
}
