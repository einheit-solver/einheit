//! **The factorization flags' documented-default pin** (#1531).
//!
//! Two CLI doc statements about the factorization drifted from the code and cost two invalid
//! experiments in one session. Prose cannot be trusted to stay true, so the facts the help text
//! asserts are pinned here against what the resolver actually returns. Changing a default stays
//! allowed — it just cannot happen silently: the pin and the help text move in the same PR, the
//! same discipline as [`carry_composition_pin`].
//!
//! ## What went wrong, and what each test prevents
//!
//! **`--factorize-backend`** had no doc bullet at all — only a usage line listing
//! `markowitz|flat_csc|bump`, `markowitz` first, saying nothing about which ships. Passing the flag
//! "to select the default" therefore selected a superseded lineage measured **6–8× slower** on a
//! large forge instance. [`default_backend_is_bump`] pins the shipped resolution.
//!
//! **`--markowitz-limit`** was documented as defaulting to "the math-signed cap-8, matching the
//! HiGHS default". It does not: `SparseLu::new` sets `search_limit: None` — the *exact* bucketed
//! search — and `DEFAULT_SEARCH_LIMIT = 8` is referenced only from doc comments, never read by any
//! code path. The help text had promoted an aspirational constant into a claimed default.
//! [`default_markowitz_search_is_exact_not_capped`] pins that no-flag ≡ `exact`.
//!
//! ## And the knob is NOT inert, contrary to an earlier verdict
//!
//! `2026-08-12-factorize-backend-knob-trap` concluded that `search_limit` "appears only in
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
//! (`2026-08-12-bump-invert-setup-cost/verdict`).

mod common;

use common::fixture;
use einheit_lp::basis::SparseLu;
use einheit_lp::model::Lp;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{Options, PresolveMode, solve_with};
use einheit_lp::solution::{Solution, Status};

/// `adlittle` — the smallest committed fixture whose basis leaves the peel a **real Markowitz bump**,
/// so the candidate cap has something to act on.
///
/// The instance is chosen by measurement, not taste. Sweeping the fixture set under
/// `--markowitz-limit 2` vs the default, **9 of 11 respond** (`adlittle`, `25fv47`, `degen3`,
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
/// path (`SparseLu::new`), `Some(None)` is `--markowitz-limit exact`, `Some(Some(n))` is
/// `--markowitz-limit n`. Mirrors `cli/lp.rs`'s `inner_solve` exactly.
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
    solve_with(lp, &opts, basis)
}

/// The shipped INVERT backend is `bump`, which is what the help text now says. The second half is
/// the non-vacuity arm: a reporter that returned a constant would pass the pin and prove nothing.
#[test]
fn default_backend_is_bump() {
    assert_eq!(
        SparseLu::new(8).invert_backend_name(),
        "bump",
        "the shipped INVERT backend moved; update the --factorize-backend help text in the same PR"
    );

    for name in ["markowitz", "flat_csc", "bump"] {
        let lu = SparseLu::new(8)
            .invert_backend(name)
            .unwrap_or_else(|| panic!("--factorize-backend {name} must stay selectable"));
        assert_eq!(
            lu.invert_backend_name(),
            name,
            "invert_backend_name must report the kernel actually selected"
        );
    }
}

/// **The default Markowitz search is `exact`, not a cap.** No-flag and `--markowitz-limit exact`
/// must be indistinguishable, because both resolve to `search_limit = None`.
///
/// The non-vacuity arm asserts a tight cap changes an observable, which is what stops the equality
/// above from being green for the wrong reason — and is the standing refutation of "the shipped
/// kernel ignores `search_limit`".
#[test]
fn default_markowitz_search_is_exact_not_capped() {
    let lp = bumpy_lp();
    let no_flag = solve_at(&lp, None);
    let exact = solve_at(&lp, Some(None));
    let capped = solve_at(&lp, Some(Some(2)));

    for (name, sol) in [("no-flag", &no_flag), ("exact", &exact), ("cap-2", &capped)] {
        assert_eq!(sol.status, Status::Optimal, "{name} arm must solve");
    }

    // The pin: the compiled default IS the exact search.
    assert_eq!(
        (no_flag.iters, no_flag.lu_fill_peak, no_flag.lu_fill_sum),
        (exact.iters, exact.lu_fill_peak, exact.lu_fill_sum),
        "no-flag must be identical to --markowitz-limit exact; if the compiled default became a \
         cap, say so in the --markowitz-limit help text in the same PR"
    );

    // Non-vacuity: the cap reaches the shipped kernel and steers its pivot search.
    assert_ne!(
        (exact.iters, exact.lu_fill_peak, exact.lu_fill_sum),
        (capped.iters, capped.lu_fill_peak, capped.lu_fill_sum),
        "a cap of 2 moved no observable on adlittle — either this basis now peels completely (pick \
         another of the nine responders named on `bumpy_lp`) or --markowitz-limit has stopped \
         reaching the shipped kernel, which would make the pin above vacuous"
    );

    // Same optimum either way: the cap changes the pivot order, never the answer.
    let tol = 1e-6 * (1.0 + exact.objective.abs());
    assert!(
        (capped.objective - exact.objective).abs() < tol,
        "capping the candidate scan must not move the optimum ({} vs {})",
        capped.objective,
        exact.objective
    );
}
