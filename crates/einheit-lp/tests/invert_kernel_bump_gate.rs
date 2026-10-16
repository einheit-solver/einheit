//! **peel+bump INVERT — the solver-level correctness gate.** The `bump` kernel reorders
//! pivots (the peel eliminates singletons in worklist order, not the carry's `(score, row, col)`
//! tie-break), so byte-identity does NOT hold and the refactor-gate cannot certify it; it earns the
//! two-arm same-optimum + non-vacuity gate instead (`lever-gate`). Kernel-level reconstruction
//! (`Bᵨ = L·U`) is certified separately in `bump_tests`; this gate certifies the kernel **inside a
//! real solve**: same optimum as the carry, feasible point, and the arm provably carrying the
//! kernel it asked for. The wall verdict lives in the experiment's gate ladder, never here.

mod common;

use common::{FeasBand, assert_same_optimum, fixture};
use einheit_lp::basis::SparseLu;
use einheit_lp::simplex::{Options, PresolveMode, solve_with_basis};
use einheit_lp::solution::{Solution, Status};
use einheit_model::mps::parse_mps;
use einheit_model::{Lp, Sense};

/// Solve with an explicitly selected INVERT backend (`None` = the shipped carry), presolve off so
/// the caller-constructed basis (and its kernel) is THE basis the driver factorizes.
fn solve_arm(lp: &Lp, backend: Option<&str>) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let basis = match backend {
        Some(name) => SparseLu::new(lp.num_rows())
            .invert_backend(name)
            .unwrap_or_else(|| panic!("unknown backend {name:?}")),
        None => SparseLu::new(lp.num_rows()),
    };
    solve_with_basis(lp, &opts, basis)
}

/// A banded LP that leaves a non-trivial bump after the peel (every row/column has ≥ 3 entries, so
/// nothing is singleton-peelable at the root — the Markowitz remainder genuinely runs).
fn band_lp(n: usize) -> Lp {
    let m = n;
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for i in 0..m {
            let d = i.abs_diff(j);
            if d <= 2 {
                row_idx.push(i);
                val.push(if d == 0 { 3.0 } else { 1.0 });
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "bump-gate-band".into(),
        sense: Sense::Minimize,
        obj: vec![1.0; n],
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: vec![0.0; n],
        col_upper: vec![f64::INFINITY; n],
        row_lower: vec![1.0; m],
        row_upper: vec![f64::INFINITY; m],
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// **Non-vacuity + default-pinning + flag-rejection.** The constructed arm must really carry the
/// kernel it asked for (`invert_backend_name` reflection — with the driver's use-the-passed-basis
/// contract this is what makes the same-optimum arms non-vacuous), the no-flag default must still
/// be the carry (the default-flip drift trap), and an unknown name must be REJECTED rather than
/// silently timing the carry (what proves the selector is parsed, not swallowed).
#[test]
fn backend_seam_installs_pins_the_default_and_rejects_typos() {
    assert_eq!(
        SparseLu::new(8).invert_backend_name(),
        "bump",
        "the no-flag default must be the shipped carry (bump since ADR 0016 (The default INVERT backend is the peel+bump kernel) — this assert is \
         the default-pin arm and MUST be updated deliberately on any future flip)"
    );
    assert_eq!(
        SparseLu::new(8)
            .invert_backend("bump")
            .unwrap()
            .invert_backend_name(),
        "bump"
    );
    assert_eq!(
        SparseLu::new(8)
            .invert_backend("flat_csc")
            .unwrap()
            .invert_backend_name(),
        "flat_csc"
    );
    assert_eq!(
        SparseLu::new(8)
            .invert_backend("MARKOWITZ")
            .unwrap()
            .invert_backend_name(),
        "markowitz",
        "selector names are ASCII-case-insensitive"
    );
    assert!(
        SparseLu::new(8).invert_backend("bmup").is_none(),
        "a typo'd backend must be rejected, never silently the carry"
    );
}

/// **Same-optimum, fast roster** (PR CI): hand-built LPs spanning peel-heavy and bump-heavy
/// structure + the small Netlib fixtures. Since the ADR 0016 (The default INVERT backend is the peel+bump kernel) flip the DEFAULT is bump, so the
/// oracle arm pins the **Markowitz lineage** explicitly and the challenger is the no-flag default
/// — proving the shipped path still reaches the reference lineage's optimum. The objective is a
/// property of the instance, not the run (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)): iteration counts and the vertex may
/// move, the optimum may not.
#[test]
fn bump_reaches_same_optimum_on_the_fast_roster() {
    // Hand LPs: a band (non-trivial bump) at two sizes.
    for n in [24, 60] {
        let lp = band_lp(n);
        let oracle = solve_arm(&lp, Some("markowitz"));
        let challenger = solve_arm(&lp, None);
        assert_same_optimum(
            &format!("band-{n}"),
            &lp,
            &oracle,
            &challenger,
            FeasBand::Absolute,
        );
    }
    // Small Netlib fixtures (both senses; afiro/adlittle are peel-rich real bases).
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, Some("markowitz"));
        let challenger = solve_arm(&lp, None);
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Absolute);
    }
}

/// **Same-optimum, hard tier** (nightly `--run-ignored all`): the large ill-conditioned Netlib
/// instances where a wrong pivot order would actually show. Relative feasibility band — greenbea's
/// row activities run to ~1e4 and a flat 1e-6 falsely rejects genuinely feasible points.
#[test]
#[ignore = "slow large Netlib LPs; nightly --run-ignored all"]
fn bump_holds_the_optimum_at_scale() {
    for name in ["25fv47.mps", "greenbea.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, Some("markowitz"));
        let challenger = solve_arm(&lp, None);
        assert_eq!(
            oracle.status,
            Status::Optimal,
            "{name}: the Markowitz lineage must be Optimal"
        );
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Relative);
    }
}

/// **Process-wide canary arm** (runs under `--features stats`): the no-flag default must move the
/// `bump_inverts` counter (bump IS the default since ADR 0016 (The default INVERT backend is the peel+bump kernel)) and a markowitz-pinned solve must
/// not — the cross-process cert's observable, certified here in-process too.
#[cfg(feature = "stats")]
#[test]
fn bump_canary_fires_only_under_the_bump_arm() {
    let lp = band_lp(24);
    let before = einheit_lp::canary::bump_inverts();
    let _ = solve_arm(&lp, Some("markowitz"));
    assert_eq!(
        einheit_lp::canary::bump_inverts(),
        before,
        "a markowitz-pinned solve must never run the bump kernel"
    );
    let _ = solve_arm(&lp, None);
    assert!(
        einheit_lp::canary::bump_inverts() > before,
        "the no-flag default must actually fire the bump kernel (ADR 0016 (The default INVERT backend is the peel+bump kernel))"
    );
}
