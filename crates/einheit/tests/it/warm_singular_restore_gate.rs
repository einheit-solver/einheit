//! **A singular parent basis is abandoned in bounded time** — a warm re-solve whose restored
//! basis does not factorize falls back to the all-logical start and solves, never spending the
//! node's time cap inside the exact rank-completion repair.
//!
//! The rank-completion repair (`dependent_pivots`) is an exact elimination, O(m³) and bounded only
//! by the solve's deadline. On supportcase33 (20 489 rows) the handle's re-entry on a parent
//! basis the cold root left singular spent the *entire* cap — 62 s with a 60 s cap, 5.2 s with a
//! 5 s cap — at zero iterations and then reported `singular_basis`, eight charged fails on the
//! warm miplib-node yardstick. The warm restore now arms the startup no-repair guard around its
//! one factorize (the same guard the crash startup uses) and on singular abandons to the
//! all-logical basis: the cold dual from `B = −I`, cost-shift phase 1 and all — the same optimum in
//! bounded time, `Solution::warm_restart_abandoned` set.
//!
//! * **WSR-1** ([`a_duplicated_column_basis_is_abandoned_and_the_node_still_solves`]): the
//!   mechanism on a tiny LP — a donated basis holding two identical columns is singular by
//!   construction; the stateless entry and the handle both return `Optimal` at the cold optimum,
//!   `warm_restart_abandoned` set, `singular_repairs` zero (the repair never ran).
//! * **WSR-2** ([`a_large_singular_restore_solves_inside_a_short_cap`]): the bound — the same
//!   shape at 4 000 rows under a cap. The exact repair is `O(m³)` and does not finish a 4 000-row
//!   elimination inside it, so the unfixed entry returns `IterationLimit` / `SingularBasis` at
//!   zero iterations when the cap expires; the fixed entry solves in milliseconds. The
//!   **mechanism** is asserted before the wall, and the cap is ten seconds rather than one: this
//!   case used to assert the wall first at 1 s, and failed at 1.001 s on a documentation-only diff
//!   while the box was benchmarking underneath CI — a red that read like a regression and was
//!   load.
//! * **WSR-3** ([`a_healthy_restore_never_abandons`]): the non-vacuity complement — a parent
//!   basis that factors is not abandoned, so the observable is a fact about the restore.

use einheit::lp::simplex::PresolveMode;
use einheit::lp::{
    BasisStatus, Driver, LpReopt, Model, Options, Sense, Status, StopReason, WarmStart, reoptimize,
    solve,
};
use einheit::model::ModelBuilder;

fn dual_opts() -> Options {
    Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    }
}

/// `min Σ x_i` over the cyclic cover `x_i + x_{i+1 mod m} ≥ 1`, `x ≥ 0`, with one extra column
/// `x_m` that **duplicates `x_0`** (same rows, same coefficients, same cost). The optimum is
/// `m / 2` (every `x_i = ½` for odd `m`). A basis holding both `x_0` and `x_m` is singular by
/// construction, whatever else it holds.
fn cyclic_cover_with_duplicate(m: usize) -> Model {
    assert!(
        m % 2 == 1 && m >= 3,
        "odd m keeps the cover's circulant nonsingular"
    );
    let mut b = ModelBuilder::new().named("CYCLIC_COVER_DUP");
    b.sense(Sense::Minimize);
    let xs: Vec<_> = (0..=m)
        .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, f64::INFINITY))
        .collect();
    for i in 0..m {
        let next = (i + 1) % m;
        let mut terms = vec![(xs[i], 1.0), (xs[next], 1.0)];
        // the duplicate column carries x_0's entries: rows 0 and m-1.
        if i == 0 || next == 0 {
            terms.push((xs[m], 1.0));
        }
        b.add_constraint(format!("c{i}"), &terms, 1.0, f64::INFINITY);
    }
    b.build().expect("valid")
}

/// The singular donated statement: `x_0`, `x_m` (its duplicate) and `x_2 … x_{m-1}` basic —
/// `m` basics — `x_1` and every logical nonbasic at lower.
fn singular_statement(m: usize) -> Vec<BasisStatus> {
    let n = m + 1;
    let mut st = vec![BasisStatus::NonbasicLower; n + m];
    st[0] = BasisStatus::Basic;
    st[m] = BasisStatus::Basic;
    for s in &mut st[2..m] {
        *s = BasisStatus::Basic;
    }
    assert_eq!(st.iter().filter(|&&s| s == BasisStatus::Basic).count(), m);
    st
}

/// **WSR-1.**
#[test]
fn a_duplicated_column_basis_is_abandoned_and_the_node_still_solves() {
    let m = 7;
    let lp = cyclic_cover_with_duplicate(m);
    let opts = dual_opts();
    let cold = solve(&lp, &opts);
    assert_eq!(cold.status, Status::Optimal);
    assert!(
        (cold.objective - m as f64 / 2.0).abs() < 1e-9,
        "cold {}",
        cold.objective
    );

    let statement = singular_statement(m);
    let warm = WarmStart {
        basis: &statement,
        bound_changes: &[],
    };
    let re = reoptimize(&lp, &warm, &opts);
    assert_eq!(
        (re.status, re.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "stateless entry on a singular parent basis"
    );
    assert!(
        (re.objective - cold.objective).abs() < 1e-9,
        "warm {}",
        re.objective
    );
    assert!(
        re.warm_restart_abandoned,
        "the singular restore must be abandoned to the all-logical start"
    );
    assert_eq!(
        re.singular_repairs, 0,
        "the exact repair must not run on a restore"
    );

    let mut handle = LpReopt::new();
    let h = handle.reoptimize(&lp, &warm, &opts);
    assert_eq!(
        (h.status, h.stop_reason),
        (Status::Optimal, StopReason::Concluded)
    );
    assert!((h.objective - cold.objective).abs() < 1e-9);
    assert!(h.warm_restart_abandoned);
    // and the handle is healthy afterwards: a plunge from the basis it now holds runs warm.
    let child = WarmStart {
        basis: &h.var_status,
        bound_changes: &[(1, 1.0, 1.0)],
    };
    let c = handle.reoptimize(&lp, &child, &opts);
    assert_eq!(c.status, Status::Optimal);
    assert!(
        !c.warm_restart_abandoned,
        "a factorable parent basis is not abandoned"
    );
}

/// **WSR-2.**
#[test]
fn a_large_singular_restore_solves_inside_a_short_cap() {
    let m = 4001;
    let lp = cyclic_cover_with_duplicate(m);
    // The cap is what this case adds over WSR-1 — the unfixed entry spends whatever cap it is
    // given inside the rank-completion repair — but the cap is not the OBSERVABLE. That repair is
    // an exact elimination, `O(m³)`, so at `m = 4001` it is ~6.4·10¹⁰ operations and ten seconds
    // discriminates exactly as one second does. One second did not: CI runs on a pool that shares
    // the machine with the benchmark queue, and this case failed at **1.001 s against a 1.000 s
    // cap** on a documentation-only diff while a seventeen-cell ABBA held the box, having passed
    // on the same branch an hour earlier.
    let opts = Options {
        time_limit: Some(10.0),
        ..dual_opts()
    };
    let statement = singular_statement(m);
    let warm = WarmStart {
        basis: &statement,
        bound_changes: &[],
    };
    let t0 = std::time::Instant::now();
    let re = reoptimize(&lp, &warm, &opts);
    let wall = t0.elapsed().as_secs_f64();

    // **The mechanism first, because no box load can move it.** The unfixed entry abandons
    // nothing, runs the repair, and reports zero iterations when the cap expires; all three of
    // these are false there and true here. Asserting the wall first — which is what this case used
    // to do — meant a loaded box produced a failure that read like a regression.
    assert!(
        re.warm_restart_abandoned,
        "the restored basis is singular by construction, so the restore must abandon it \
         (wall {wall:.3} s, {} iterations)",
        re.iters
    );
    assert_eq!(
        re.singular_repairs, 0,
        "abandoning means the exact rank-completion repair never runs; {} of them did",
        re.singular_repairs
    );
    assert!(
        re.iters > 0,
        "the fallback solves from B = −I, so it pivots — zero iterations is the stall this case \
         exists to catch"
    );

    // Then the bound. A failure HERE and not above is the box, not the solver.
    assert_eq!(
        (re.status, re.stop_reason),
        (Status::Optimal, StopReason::Concluded),
        "the fallback did fire ({} iterations, repair not run) but did not finish inside the \
         {:.0} s cap (wall {wall:.3} s) — read this as the box, not as a regression; the stall \
         this case catches shows up in the assertions above",
        re.iters,
        opts.time_limit.unwrap_or(f64::INFINITY)
    );
    assert!(
        (re.objective - m as f64 / 2.0).abs() < 1e-6,
        "objective {}",
        re.objective
    );
}

/// **WSR-3.**
#[test]
fn a_healthy_restore_never_abandons() {
    let m = 7;
    let lp = cyclic_cover_with_duplicate(m);
    let opts = dual_opts();
    let cold = solve(&lp, &opts);
    let warm = WarmStart {
        basis: &cold.var_status,
        bound_changes: &[],
    };
    let re = reoptimize(&lp, &warm, &opts);
    assert_eq!(re.status, Status::Optimal);
    assert_eq!(re.iters, 0, "the parent's own optimal basis needs no pivot");
    assert!(!re.warm_restart_abandoned);
    assert_eq!(re.singular_repairs, 0);
}
