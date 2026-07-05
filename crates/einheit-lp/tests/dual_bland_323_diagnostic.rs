//! **#323 — dual Bland period-3 cycle: the large-tier anti-cycling regression gate.**
//!
//! BACKGROUND. The #300 checkpoint-restore experiment (banked, never merged, branch
//! `fix/dual-crash-restart-300`) observed that with **dual Bland latched permanently on** after a
//! checkpoint restore, the dual primal-infeasibility CYCLES exactly `2547.977 → 1536.092 → 1927.570 →
//! repeat` (period ~300k iters) on a **restored degenerate 25fv47 vertex** — and ran to the 1M cap
//! without converging. The issue framed this as a completeness gap in the #185 dual Bland rule (Bland is
//! supposed to *guarantee* termination, so a deterministic cycle under it is a real anti-cycling hole).
//!
//! WHAT CHANGED. The original repro is **not reachable on `main`**: it required the checkpoint-restore
//! recovery (restoring a *stale* degenerate vertex), which was a measured dead-end and never merged. Main
//! instead adopted **#322 basis repair** (rank-completion with logicals on a singular refactorize), which
//! recovers from the *current* good-progress basis and **never re-enters** the degenerate vertex the dual
//! cycled on. Confirmed: `25fv47 --driver dual --markowitz-limit 8` reaches Optimal (5501.8458883) in
//! ~3387 iters on `main` — the false `IterationLimit` and the cycle are both gone.
//!
//! THE OPEN QUESTION this file probes. Is the #185 dual Bland rule itself a **complete** anti-cycling rule
//! — i.e. if the dual is *forced* onto pure Bland early on a large degenerate instance, does it TERMINATE
//! (lowest-index rule's guarantee) or CYCLE? This distinguishes:
//!   (a) a genuine completeness gap in the lowest-index leaving + entering-tie rule (a real bug math must
//!       fix — most plausibly the **taboo-row skipping**: #14 `dual_taboo_rows` and #343
//!       `dual_cycle_tabooed` *skip* rows in the Bland scan, and pure Bland's termination proof requires
//!       considering ALL eligible rows in index order — skipping the lowest-index eligible row can break
//!       the guarantee), versus
//!   (b) the *known* limitation already documented in `dual_driver_gate.rs` Gate 2 ("forcing pure Bland on
//!       25fv47 is non-convergent — the lowest-index rule alone cannot carry a large solve"), which is a
//!       slow-but-correct property, not a cycle.
//!
//! RESOLVED: it's case (b) — measured, forced pure-Bland on 25fv47 TERMINATES at the published optimum
//! (~134k iters, slow but convergent), so the lowest-index rule IS complete and the taboo-skip hole does
//! not manifest. This is therefore a real `#[ignore]`'d **regression gate** (the large-tier
//! forced-Bland-terminates case the afiro/adlittle Gate 2 avoids), not a soft probe — it asserts
//! termination at the optimum and is mutation-validated RED (Dantzig-in-Bland cycles). #323 closes.

mod common;

use common::fixture;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{
    DebugSeams, Driver, DualConfig, DualRatioConfig, Options, PresolveMode, solve,
};
use einheit_lp::solution::Status;

/// **#323 diagnostic.** Force dual Bland early (`dual_bland_iters = Some(2)`) on 25fv47 — a large,
/// genuinely degenerate Netlib instance — with a generous-but-finite iteration cap, and record whether
/// the pure-Bland path TERMINATES at the published optimum or hits the cap (the cycle signature).
///
/// **MEASURED OUTCOME (this is now a real gate, not a soft probe).** On `main`, forced pure-Bland from
/// pivot 2 TERMINATES at the published optimum 5501.8458883 in ~134k iters (vs ~3.2k natural — slow, as
/// the lowest-index rule is, but it converges). So the #185 dual Bland rule IS a complete anti-cycling
/// rule even on a large degenerate instance with the #14/#343 taboo-skip logic active — the suspected
/// completeness hole does **not** manifest. The #300 "period-3 cycle" (`2547.977/1536.092/1927.570`) was
/// an artifact of the never-merged checkpoint-restore restoring a *stale* degenerate vertex; `main`'s
/// **#322 basis repair** never re-enters that vertex. #323 is therefore closeable, and this gate is its
/// permanent guard — the LARGE-instance forced-Bland-terminates case the afiro/adlittle Gate 2 in
/// `dual_driver_gate.rs` explicitly avoids (it deemed pure Bland on 25fv47 non-convergent; measured here,
/// it converges — just slowly). A regression that broke Bland's lowest-index completeness (e.g. a
/// taboo-skip that drops the lowest-index eligible row) would turn this red as an `IterationLimit`/wrong
/// optimum. `#[ignore]`'d for speed (~53s); nightly `--run-ignored` lane.
#[test]
#[ignore = "large slow solve (#323/#185): forced-Bland-terminates on 25fv47 (~53s); run with --ignored / nightly"]
fn dual_bland_forced_on_25fv47_terminates_at_optimum() {
    const OPT: f64 = 5_501.845_888_3;
    let lp = parse_mps(&fixture("25fv47.mps")).expect("25fv47.mps must parse");

    // Natural baseline: production Bland trigger (effectively never fires) — the control.
    let natural = solve(
        &lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            dual: DualConfig {
                ratio: DualRatioConfig {
                    bound_flip: false,
                    ..DualRatioConfig::default()
                },
                ..DualConfig::default()
            },
            ..Options::default()
        },
    );

    // Forced: switch to pure Bland after 2 pivots, on the SAME large instance. A finite cap (well above
    // the measured ~134k) so a cycle would surface as `IterationLimit` rather than hanging, while genuine
    // (slow) Bland convergence still completes.
    let forced = solve(
        &lp,
        &Options {
            driver: Driver::Dual,
            presolve: PresolveMode::Off,
            dual: DualConfig {
                ratio: DualRatioConfig {
                    bound_flip: false,
                    ..DualRatioConfig::default()
                },
                ..DualConfig::default()
            },
            debug: DebugSeams {
                dual_bland_iters: Some(2),
                ..DebugSeams::default()
            },
            max_iters: 400_000,
            ..Options::default()
        },
    );

    // Record the outcome for the record (eprintln shows under `--nocapture`).
    eprintln!(
        "#323 gate: natural status={:?} iters={} obj={} | forced-Bland status={:?} iters={} obj={}",
        natural.status,
        natural.iters,
        natural.objective,
        forced.status,
        forced.iters,
        forced.objective,
    );

    // The control must solve (sanity — the instance is solvable on main).
    assert_eq!(
        natural.status,
        Status::Optimal,
        "25fv47 natural dual must be Optimal (the instance is solvable on main)"
    );

    // **The load-bearing assertion (#185 completeness, #323 closure).** Forced pure-Bland must
    // TERMINATE on this large degenerate instance — `Optimal`, not the cap. A regression that broke the
    // lowest-index completeness (e.g. a taboo-skip that drops the lowest-index eligible row, the #14/#343
    // interaction) would cycle and surface here as `IterationLimit`.
    assert_eq!(
        forced.status,
        Status::Optimal,
        "#323/#185: forced pure-Bland on 25fv47 must TERMINATE at Optimal (got {:?} after {} iters) — an \
         IterationLimit here is the dual-Bland cycle #323 feared (lowest-index rule not complete; check \
         the #14/#343 taboo-skip interaction with the Bland scan)",
        forced.status,
        forced.iters,
    );

    // …at the published optimum (Bland terminates CORRECTLY, not at a wrong vertex). Objective only —
    // never the iteration count or vertex (REQ-CORRECT-05); the path legitimately differs from natural.
    let band = 1e-6 * (1.0 + OPT.abs());
    assert!(
        (forced.objective - OPT).abs() <= band,
        "forced-Bland 25fv47 terminated but at the WRONG objective {} (want {OPT}, band {band:e})",
        forced.objective
    );

    // Non-vacuity: forced Bland genuinely re-routed the solve (the lowest-index rule is much slower), so
    // it took strictly more pivots than natural — proving the Bland branch was traversed, not skipped
    // (the same anti-hollow signature the afiro/adlittle Gate 2 uses, here on the large tier).
    assert!(
        forced.iters > natural.iters,
        "forcing Bland must re-route 25fv47 through more (lowest-index) pivots (natural {} vs forced {}); \
         equal counts mean the Bland branch never ran — a hollow gate",
        natural.iters,
        forced.iters,
    );
}
