//! **The refactor behavior-identity gate** — the regression net that PROVES the
//! `simplex.rs` / `sparse_lu.rs` module split changed *no* solver behavior.
//!
//! The split is a **pure structural refactor**: a behavior-preserving module split of the two
//! oversized solver files, with the strict constraint of **zero algorithm change and bit-identical
//! solver output**. That constraint is far stronger than the tolerance-equal "same optimum" bar
//! most of the suite uses ([`common::assert_same_optimum`] — for levers that legitimately reorder
//! pivots / reassociate FP): a module *move* sums the exact same terms in the exact same order, so
//! every observable of a solve must be **equal to the bit**, not merely within `OPT_TOL`. This gate
//! asserts that, the way [`reach_dfs_bit_identity`] does for the DFS rewrite.
//!
//! ## What it pins
//!
//! For each instance it solves with the **carry** config ([`Options::default`] — the compiled
//! default the binary runs with no flags: dual + DSE steepest + bound-flip + cheaper DSE smart
//! refresh) and asserts the **full behavior fingerprint** against a golden value captured on `main`
//! **before** the refactor:
//!
//!   * `status` and the **exact bits** of the objective (`f64::to_bits`),
//!   * `iters`, `refactorizes`, `residual_refactorizes`, `eta_budget_refactorizes`,
//!     `xb_resyncs`, `singular_repairs`,
//!   * `lu_fill_peak`, `lu_fill_sum`,
//!   * `dse_rechooses`, `dse_recomputes`, `positive_edge_overrides`, `dual_cycle_breaks`,
//!     `bound_flips`, `bound_flip_steps`,
//!   * a stable **FNV-1a hash of the final `x` vertex** and of `basic_vars` (their exact bits
//!     / indices — too long to inline, but pinned), plus their lengths.
//!
//! A module split that accidentally changed *anything* the solver does — a reordered sum, a
//! dropped resync, a different pivot, a changed refactorize cadence — moves at least one of
//! these and fails loudly. Wall-timing fields (`wall_secs`, the `#[cfg(feature="stats")]`
//! `*_nanos` counters) are deliberately **not** in the fingerprint: they are the only
//! legitimately non-deterministic part of a run (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)), so the gate asserts on
//! *behavior*, never on timing.
//!
//! ## Tiers (instance availability)
//!
//!   * **CI tier** — `afiro`, `adlittle`: committed in-crate fixtures, fast, run in PR CI.
//!   * **Hard tier** — `25fv47`, `80bau3b`, `degen3`, `greenbea`: committed fixtures, the
//!     behavior-richest (worst-conditioned + most degenerate) broad-9 instances; `#[ignore]`'d
//!     (slow), run per refactor chunk and by the nightly `--run-ignored all` job.
//!   * **Extended broad-9 tier** — `scfxm2`, `sctap2`, `ganges`, `czprob`, `ship08l`: the rest
//!     of the broad-9 MEDIUM tier, present only in the gitignored benchmark cache (not HiGHS's
//!     as fixtures). `#[ignore]`'d, and **a cache this gate cannot find is a FAILURE, not a
//!     skip** — [`check`] resolves the main checkout's cache from inside any worktree, and only
//!     an explicit `EINHEIT_GATE_ALLOW_MISSING_INSTANCES=1` downgrades a miss to a skip. This
//!     tier is where the gate's discrimination actually lives (the CI fixtures are too
//!     well-conditioned to move under a subtle path change), so a run that quietly omits it
//!     proves far less than its green suggests.
//!
//! ## Updating the golden table
//!
//! These goldens are the **pre-refactor** baseline. The refactor MUST NOT touch them — a chunk
//! that needs them changed is, by definition, not behavior-preserving and must be rejected.
//! They are only ever re-captured after a *deliberate, measured* algorithm change lands on
//! `main` (a lever promotion), never as part of a refactor. Re-capture with the sibling
//! `_capture_fingerprint` harness on the new `main` and replace the whole table in one commit
//! with a message citing the algorithm change that justified it.

use crate::common;

use common::{CACHE_DIR_ENV, cache_dirs, main_checkout_root};

use std::path::{Path, PathBuf};

use common::OPT_TOL;
use einheit::lp::simplex::{Options, solve};
use einheit::lp::solution::{Solution, Status};
use einheit::model::mps::parse_mps;

/// FNV-1a offset basis / prime — a tiny, dependency-free stable hash so the gate can pin the
/// exact `x` vertex and `basic_vars` without inlining thousand-element vectors. Collisions are
/// astronomically unlikely for the structured floating-point / index data here, and the length
/// fields cross-check the structural shape independently.
const FNV_OFFSET: u64 = 1469598103934665603;
const FNV_PRIME: u64 = 1099511628211;

/// One instance's full pre-refactor behavior fingerprint, captured on `main` HEAD. Field order
/// mirrors the `_capture_fingerprint` harness's `GOLDEN|…` line so the table is paste-checkable.
struct Golden {
    name: &'static str,
    status: Status,
    obj_bits: u64,
    iters: u64,
    refactorizes: u64,
    residual_refactorizes: u64,
    eta_budget_refactorizes: u64,
    xb_resyncs: u64,
    singular_repairs: u64,
    lu_fill_peak: u64,
    lu_fill_sum: u64,
    dse_rechooses: u64,
    dse_recomputes: u64,
    positive_edge_overrides: u64,
    dual_cycle_breaks: u64,
    bound_flips: u64,
    bound_flip_steps: u64,
    x_hash: u64,
    bv_hash: u64,
    x_len: usize,
    bv_len: usize,
}

/// **ADR 0076 (the primal pricing screens fixed nonbasics)** re-captured three rows: the
/// perturbation cleanup no longer prices fixed equality-row slacks, so `iters` drops where it
/// did (degen3 769 → 695, 25fv47 1645 → 1635, greenbea 2399 → 2234) while `obj_bits`, `x_hash`
/// and `bv_hash` are unchanged on every row — the screened pivots were zero-width seat flips
/// of fixed nonbasics, which the vertex and the basis hash never saw.
/// The golden table — carry-config fingerprints, captured by [`capture_fingerprints`] at the
/// deliberate lever promotions that changed the carry's behavior. **Re-captured wholesale when the
/// library `solve` started honouring `Options::scale`**: the promoted residual-gated
/// geometric-mean scaling had been read only by the CLI, so these goldens — captured through
/// `einheit::lp::solve` — pinned an *unscaled* library path the standings never measured. `solve`
/// now composes presolve → `solve_scaled(GeometricMean)` → carry exactly as the CLI does, and every
/// cell where the residual gate fires takes the scaled pivot path — **5 of 11 goldens move**:
/// afiro (iters 16 → 18), sctap2 (391 → 376), ganges (634 → 556), czprob (822 → 640), ship08l
/// (632 → 640); adlittle, scfxm2, degen3, 25fv47, 80bau3b and greenbea are byte-identical (the gate
/// declines: their spread stays ill-conditioned after scaling, as the verdict recorded for
/// greenbea/25fv47/scfxm2). **Worst objective drift 1.2e-15 relative** (ganges, 9 ulp; the other
/// four movers bit-identical) — last-bit noise from a different pivot order, not a moved optimum.
/// Same-optimum pinned by `options_scale_gate` (scaled vs unscaled objective on a model the
/// gate accepts); `scale: false` keeps the unscaled library path reachable, and the CLI's
/// behaviour is unchanged (it always scaled).
/// (Prior: **re-captured wholesale at the
/// dual-feasibility repair**: the dual ratio test now prices a wrong-signed reduced cost at
/// breakpoint 0, a wrong-signed entering takes a zero step and a cost shift, and every recompute
/// flips/shifts what it exposes (plus the `Ta` pivot-tolerance schedule and the BFRT group
/// backoff), so every dual solve whose maintained duals ever drifted wrong-signed takes a
/// different path — **8 of 11 goldens move**: 25fv47 (iters 2685 → **1190** past a 1704-pivot
/// handoff attempt the pace check now abandons), czprob (943 → 882), sctap2 (358 → 390),
/// greenbea (2574 → 2561), ganges (649 → 641), adlittle (91 → 87), scfxm2 (701 → 706), 80bau3b
/// (3160 → 3214); afiro, ship08l and degen3 are byte-identical.
/// **Worst objective drift 2.7e-14 relative** (25fv47, 120 ulp; the rest ≤ 20 ulp) — last-bit noise
/// from a different pivot order, not a moved optimum. Same-optimum certified by
/// `dual_infeasibility_repair_gate` and the Cruise/Tempo safety probe; there is no escape flag —
/// the carry did not keep dual feasibility, which is a bug, not a lever.
/// (Prior: **re-captured wholesale at the
/// DSE exact-on-accept default flip** (ADR 0052 (the accepted leaving row's exact DSE weight feeds the recurrence)): the accepted leaving row's exact `ρᵀρ` now feeds
/// the Forrest–Goldfarb recurrence, the same write HiGHS makes in its own row-choice step, so every DSE solve that used to rot
/// takes a different pivot path — **6 of 11 goldens move**: greenbea (iters 2530 → 2645, rechooses
/// 4 → 0, recomputes 5 → 0), degen3 (2118 → 2007, 2 → 0, 6 → 0), 25fv47 (2677 → 2695, 13 → 1,
/// 13 → 1), 80bau3b (3282 → 3274, 3 → 0, 3 → 0), sctap2 (366 → 356, 1 → 0, 1 → 0), ganges
/// (878 → 671, recomputes 0 → 6 — six divergence-net trips on the new, shorter path; the net
/// stays as the backstop for the τ/α round-off rot the accept-side write does not touch). afiro, adlittle, scfxm2, czprob and ship08l are byte-identical (their
/// weights never rotted). **Worst objective drift 4.0e-15 relative** (ganges; 25fv47 3.3e-16, the
/// other four bit-identical) — last-bit noise from a different pivot order, not a moved optimum.
/// Same-optimum certified by `dse_exact_on_accept_gate`; `lp.simplex.method.dual.pricing.steepest.exact_on_accept = false` keeps the
/// pre-flip carry reachable.
/// (Prior: **the slack-absorption default flip**: zero-cost singleton columns are now folded into
/// their row's bounds, so every instance carrying them solves a narrower model — **8 of 11 goldens
/// move on at least one field** (sctap2 830 → 366 iterations, greenbea 2611 → 2530, 25fv47 2754 →
/// 2677, 80bau3b 3313 → 3282, scfxm2 797 → 766, ganges 896 → 878, plus **adlittle and czprob whose
/// ITERATIONS AND OBJECTIVE ARE UNCHANGED while a hash moves** — compare all four fields, not two).
/// afiro, ship08l and degen3 are byte-identical. **Worst objective drift 1.5e-15 relative** —
/// last-bit noise from a shorter path, not a moved optimum;
/// `lp.simplex.presolve.absorb_slack = "off"` keeps the pre-flip carry reachable.
/// (Prior: **the movability-screen default flip**, ADR 0039 (fixed nonbasics are refused dual ratio-test candidacy (the movability screen)): the screen refuses ratio-test candidacy to fixed
/// nonbasics, which changes the entering pick and therefore the path on any instance that has them —
/// so unlike a narrowly-scoped flip, **8 of the 11 goldens move** (greenbea 3326 → 2611, 80bau3b
/// 3930 → 3313, czprob 1269 → 1097, degen3 2201 → 2118, 25fv47 2767 → 2754, scfxm2 835 → 797,
/// ganges 909 → 896, adlittle 87 → 90), while afiro, sctap2 and ship08l are byte-identical.
/// **Every objective agrees with its prior capture to ≤ 8.3e-16 relative** — last-bit float noise
/// from a different pivot order, not a moved optimum; a re-capture that accepted a genuinely changed
/// objective would be the failure this table exists to prevent. Same-optimum certified by
/// `movability_screen_gate` (two boundary fixtures, firing pair, mutation-validated) and a 7,999-LP
/// differential fuzz; `lp.simplex.method.dual.ratio_test.movability_screen = "off"` keeps the pre-flip carry reachable.
/// (Prior: **the duplicate-column merge default flip**, ADR 0037 (the duplicate-column merge ships default-ON above a 1200-row floor): the merge folds objective-consistent
/// duplicate-column pairs on instances at or above the `DUP_COLS_MIN_ROWS = 1200` floor, so exactly
/// the three goldens with merges move — greenbea (141 merges, iters 3665 → 3326), 80bau3b
/// (3986 → 3930), ganges (916 → 909) — while degen3 (above the floor, zero duplicate pairs) and
/// every below-floor instance are byte-identical to the prior capture. Same-optimum certified by
/// `presolve_dup_cols_gate` (incl. the postsolve-totality arm); `lp.simplex.presolve.dup_cols = "off"` keeps the
/// pre-flip carry reachable. (Prior: ADR 0018 (The multi-substitution drain resumes at a cursor (no rescan-from-0)) drain-cursor flip — order-dependent fill-cap
/// admissibility moved ganges 7 rows further reduced, certified by `presolve_drain_gate`,
/// `lp.simplex.presolve.drain = "rescan"` the escape; ADR 0017 (The refactorize trigger is the synthetic clock (α = 2) by default) synthetic-clock flip — the eta-nnz-vs-fill
/// refactorize clock at α=2 re-times the rebuild cadence, certified by `refactor_clock_gate`,
/// `lp.simplex.factorization.rebuild.fill_clock = "off"` the escape. Earlier captures: ADR 0016 (The default INVERT backend is the peel+bump kernel) bump-kernel flip, ADR 0011 (The presolve default regime (auto@2000 vs presolve-ON + aggregator))
/// presolve-regime flip, DSE-sustain flip, batched-DSE-recompute flip.)))))
/// **Do not edit as part of any refactor** — re-capture is a deliberate lever-promotion event only.
/// **Re-captured at the boxed-crossing absorption, 2026-09-03** (ADR 0080 (a boxed candidate's
/// sign crossing is absorbed at the pass, not flipped at the recompute): after each dual update a
/// boxed nonbasic in the pivot row's support that crossed by at most the tolerance is cost-shifted
/// back to zero, so the recompute has nothing to flip; Tempo 0.8571 same-binary ABBA, same optimum
/// on every cell). Exactly the two entries with boxed crossings move, both by the mechanism:
/// 25fv47 1645 → 1635 pivots with `bound_flips` 3561 → 3559 (two crossings absorbed instead of
/// flipped), greenbea 2399 → 2405 with `obj_bits` 4 ULPs (the ABBA read 2234 → 2405 with presolve
/// on); `goldens_match_published_optima` anchors both. The other nine are byte-identical: no boxed
/// column of theirs crosses. `lp.simplex.method.dual.ratio_test.absorb.crossings = false` keeps the pre-flip path reachable.
/// (Prior: **re-captured at the packed FT-update scheme, 2026-08-30** (ADR 0074 (the packed FT-update scheme is the shipped default):
/// the per-pivot update runs on a column-wise U packed once per refactorize, and its dense FTRAN
/// U leg is a column scatter with a zero test — a different association of the back-solve sums,
/// so the pivot path moves on every cell with an update chain of any length; Tempo 0.9340 /
/// Sprint 0.8994 same-binary ABBA, same optimum on every cell). Nine entries move in their pivot
/// counts — adlittle 87 → 89, scfxm2 668 → 665, sctap2 382 → 385, czprob 657 → 649, ship08l
/// 640 → 636, degen3 1962 → 769, 25fv47 2612 → 1645, 80bau3b 2961 → 2908, greenbea 2363 → 2399
/// — the same B-arm counts the promotion ABBA read; afiro (3 pivots) and ganges keep theirs.
/// `obj_bits` within 4 ULPs everywhere (80bau3b 1, degen3 2, 25fv47 1, greenbea 4);
/// `goldens_match_published_optima` anchors them. `lp.simplex.factorization.update.scheme = "carry"` keeps the pre-flip path
/// reachable.)
/// (Prior: **re-captured at the dominated-column rule, 2026-08-29** (ADR 0071 (the dominated-column rule is the shipped presolve default): a column whose reduced
/// cost cannot change sign over the implied row-dual box is fixed at the bound that sign
/// favours; Tempo 0.9792 same-binary ABBA). Every entry moves in its hashes, because the rule
/// fixes at least one column on each: the pivot paths move where the census says it fires —
/// scfxm2 689 → 716, sctap2 376 → 347, ganges 544 → 551 (bases 510 → 496), 25fv47 1296 → 2894
/// (the bound-flip phase 1 stops tripping its pace check on three fewer columns), 80bau3b
/// 3280 → 3209 (bases 2012 → 1991), greenbea 2292 → 2395; afiro, adlittle and czprob keep their
/// pivot counts (a column fixed, the same walk). `obj_bits` within a few ULPs everywhere.)
/// (Prior: **re-captured at the per-side implied-free admission, 2026-08-29** (ADR 0070 (the implied-free admission is judged per side, and the empty-column rule ships with it): the row-local
/// implied-free test judges each side of the pivot's box against its own explicit bound, so an
/// implied-free column singleton with a cost is substituted out with its row and the emptied
/// partner is fixed; Cruise 0.7904 same-binary ABBA). Five entries move, exactly the
/// cells where the rule fires: scfxm2 696 → 689 iterations (bases 493 → 482), ganges 556 → 544
/// (530 → 510), 25fv47 2338 → 1296 (710 → 706 — the bound-flip phase 1 now trips the pace
/// check and the cost-shift retry solves the smaller model), 80bau3b 3223 → 3280 (20 emptied
/// columns fixed, rows unchanged), greenbea 2488 → 2292 (1408 → 1343). `obj_bits` differ by a
/// few ULPs on each; `goldens_match_published_optima` anchors them. afiro, adlittle, sctap2 and
/// the rest are byte-identical.)
/// (Prior: **re-captured wholesale at the Admit revert, 2026-08-20** — ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day)'s `Admit` half
/// returned a wrong optimum on sierra/d2q06c and came back out the same day; the shipped
/// config is now ungated + layer Off, so the affected entries move again (afiro back to the
/// ungated-Off path).)
/// (Prior: **re-captured wholesale at the returned-point fix, 2026-08-20** — the finish no
/// longer resyncs after the audit, so the returned `x` is the twice-refined point the audit
/// certified. Only `x_hash` moved, on every entry; iterations, bases, objective bits and all
/// counters are byte-identical — exactly the signature of a post-solve-only change.)
/// (Prior: **re-captured wholesale at the cap-8 Markowitz default promotion, 2026-08-20** (Cruise
/// 0.9401 same-binary ABBA) — the default pivot search moved from exact to the cap at
/// DEFAULT_SEARCH_LIMIT = 8, so the pivot order, iterations, fill and vertex hashes legitimately
/// moved on every entry.)
/// **Re-captured at ADR 0091 (the long-chain x_B guard fires on measured drift) and
/// ADR 0092 (the forcing-row rule is removed as redundant), 2026-09-18.** Two changes moved this
/// table, and each was confirmed as the mover before the re-capture.
///
/// - ADR 0091 (the long-chain x_B guard fires on measured drift): `Options::resync_margin_adaptive`
///   ships `true`, so the guard skips a firing whose last recompute replaced a quiet drift (Tempo
///   0.9017 same-binary ABBA, 39/39 same optimum). Its designed effect is fewer resyncs at an
///   unchanged path, and six entries show exactly that — `xb_resyncs` 80bau3b.mps 120 → 16,
///   greenbea.mps 90 → 70, 25fv47.mps 60 → 48, scfxm2.mps 30 → 4, ganges.mps 20 → 4, ship08l.mps
///   17 → 4, every other field byte-identical. degen3.mps shows the side effect that ADR records
///   (the drift a skip leaves behind moves ratio-test ties): 1912 → 1943 pivots, `xb_resyncs` 82 → 6,
///   fill, flips and both hashes with it, at unchanged `obj_bits`. afiro, adlittle, sctap2 and
///   czprob never fire the long-chain guard. With `resync_margin_adaptive: false`
///   (`lp.simplex.resync.margin.adaptive = false`, the positional carry) ten of the eleven prior entries reproduce
///   bit for bit on today's tree.
/// - ADR 0092 (the forcing-row rule is removed as redundant): greenbea.mps `x_hash` moves under
///   both settings. A bisect over the library's commits puts it at the rule's removal, and the
///   vertex before and after differs in exactly three entries, all zero, only in the sign of the
///   zero — the three columns the rule used to fix on greenbea are now fixed by propagation, whose
///   arithmetic lands on the other zero. Same values, same reduced model, same path.
///
/// `obj_bits` is unchanged on every entry, so `goldens_match_published_optima` anchors the same
/// values as before. (The re-capture is late because these arms run only in the nightly job, which
/// was red for unrelated reasons when both changes landed.)
/// **Re-captured at ADR 0083 (the DSE divergence reset is removed: the field's weight schedule), 2026-09-04**: `DSE_DIVERGENCE_RATIO_MAX` is `∞`,
/// so the all-row exact recompute never fires mid-solve; Tempo 0.9920 same-binary ABBA outside the run's own null
/// (woodw 0.29 s → 0.04 s, pilot87 +7%). The one entry whose reset ever fired moves: czprob.mps 649 → 649 pivots, dse_recomputes 11 → 10. Every other entry is byte-identical (the reset never fired on it).
/// **Re-captured at ADR 0082 (gen1's aggregator stack ships: lone-infinite implied bounds, and the aggregator's fill discipline is the field's), 2026-09-03**: the shipped presolve
/// is `with_aggregator_fill(10, usize::MAX).implied_lone_infinite(true)` — the aggregator's net
/// fill cap at HiGHS's 10, no per-row cap, and a row's lone unbounded member's implied bound
/// recorded in the layer; Tempo 0.9151 same-binary ABBA (gen1 2.4 s → 0.14 s, gen4 6.3 s →
/// 2.6 s, greenbea 0.90). The entries whose presolve footprint moved move here: degen3 695 →
/// 1912 pivots (the ABBA's B arm read the same 1,912 — a longer walk on a one-row-smaller
/// model that still cashes to wall, 0.88), 25fv47 (679 rows from 684, 94 substitutions from
/// 89), 80bau3b 2908 → 2897 (1683 rows from 1727), greenbea 2405 → 2050 (1126 rows from 1310,
/// 908 substitutions from 686), and the three whose footprint the pin does not list move in
/// their hashes with a pivot or two: scfxm2.mps 665 → 705, ganges.mps 469 → 481, ship08l.mps 636 → 608. Every other entry is
/// byte-identical: its footprint did not move.
/// `obj_bits` within a few ULPs on the moved entries; `goldens_match_published_optima` anchors
/// them.
/// **Re-captured at the dual-simplex levers of 2026-11-05,
/// ADR 0213 (a substitution pivot clears the stability bar at 0.01 of its row's or its column's largest entry),
/// ADR 0214 (a chain runs past the count budget while its updates cost less than a rebuild) and
/// ADR 0215 (the forward solve stops below an exact zero), 2026-11-20.** Four entries move and each mover was confirmed
/// before the re-capture: the capture at the commit that shipped the levers equals today's on all
/// eleven entries, and the nightly job passed the previous table on the last `main` before it.
///
/// - The presolve pivot bar moves scfxm2.mps (705 → 694 pivots, six fewer basic
///   rows) and 25fv47.mps (2922 → 733 pivots, one fewer row): with the bar reverted on today's
///   tree both entries reproduce the previous table bit for bit.
/// - greenbea.mps (2050 → 2027 pivots, 15 → 14 refactorizes) and degen3.mps (1943 → 1892) still
///   move with the bar reverted and with `rebuild_amortized_clock: false`, so their mover is in the
///   solve kernel, where the forward solve that stops below an exact zero is recorded as taking
///   another path to the same optimum.
///
/// `obj_bits` moves by one to seven ULPs on the four entries; `goldens_match_published_optima`
/// anchors them. The other seven entries are byte-identical.
const GOLDENS: &[Golden] = &[
    Golden {
        name: "afiro.mps",
        status: Status::Optimal,
        obj_bits: 13870255676800256591,
        iters: 3,
        refactorizes: 3,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 1,
        xb_resyncs: 0,
        singular_repairs: 0,
        lu_fill_peak: 5,
        lu_fill_sum: 10,
        dse_rechooses: 0,
        dse_recomputes: 3,
        positive_edge_overrides: 0,
        dual_cycle_breaks: 0,
        bound_flips: 1,
        bound_flip_steps: 1,
        x_hash: 2700489332629207682,
        bv_hash: 10612657574787672519,
        x_len: 32,
        bv_len: 6,
    },
    Golden {
        name: "adlittle.mps",
        status: Status::Optimal,
        obj_bits: 4686987960775506531,
        iters: 89,
        refactorizes: 6,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 4,
        xb_resyncs: 0,
        singular_repairs: 0,
        lu_fill_peak: 161,
        lu_fill_sum: 508,
        dse_rechooses: 0,
        dse_recomputes: 6,
        positive_edge_overrides: 11,
        dual_cycle_breaks: 0,
        bound_flips: 116,
        bound_flip_steps: 48,
        x_hash: 15273865926547609920,
        bv_hash: 844801142111599797,
        x_len: 97,
        bv_len: 53,
    },
    Golden {
        name: "scfxm2.mps",
        status: Status::Optimal,
        obj_bits: 4675271361566707573,
        iters: 694,
        refactorizes: 8,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 6,
        xb_resyncs: 3,
        singular_repairs: 0,
        lu_fill_peak: 1669,
        lu_fill_sum: 5747,
        dse_rechooses: 0,
        dse_recomputes: 8,
        positive_edge_overrides: 244,
        dual_cycle_breaks: 0,
        bound_flips: 744,
        bound_flip_steps: 303,
        x_hash: 5133889755777013628,
        bv_hash: 7362684419320551601,
        x_len: 914,
        bv_len: 465,
    },
    Golden {
        name: "sctap2.mps",
        status: Status::Optimal,
        obj_bits: 4655300597483321988,
        iters: 385,
        refactorizes: 7,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 5,
        xb_resyncs: 0,
        singular_repairs: 0,
        lu_fill_peak: 500,
        lu_fill_sum: 1764,
        dse_rechooses: 0,
        dse_recomputes: 0,
        positive_edge_overrides: 125,
        dual_cycle_breaks: 0,
        bound_flips: 414,
        bound_flip_steps: 224,
        x_hash: 14999485377240229980,
        bv_hash: 18061102430777160605,
        x_len: 1880,
        bv_len: 1027,
    },
    Golden {
        name: "ganges.mps",
        status: Status::Optimal,
        obj_bits: 13905639124509884013,
        iters: 481,
        refactorizes: 6,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 4,
        xb_resyncs: 4,
        singular_repairs: 0,
        lu_fill_peak: 2367,
        lu_fill_sum: 6835,
        dse_rechooses: 0,
        dse_recomputes: 6,
        positive_edge_overrides: 13,
        dual_cycle_breaks: 0,
        bound_flips: 322,
        bound_flip_steps: 175,
        x_hash: 12143345181302561762,
        bv_hash: 15421176522587426750,
        x_len: 1681,
        bv_len: 454,
    },
    Golden {
        name: "czprob.mps",
        status: Status::Optimal,
        obj_bits: 4701947085525885408,
        iters: 649,
        refactorizes: 10,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 8,
        xb_resyncs: 0,
        singular_repairs: 0,
        lu_fill_peak: 460,
        lu_fill_sum: 1953,
        dse_rechooses: 1,
        dse_recomputes: 10,
        positive_edge_overrides: 259,
        dual_cycle_breaks: 0,
        bound_flips: 2251,
        bound_flip_steps: 301,
        x_hash: 287121706179596236,
        bv_hash: 18262864101597540827,
        x_len: 3523,
        bv_len: 463,
    },
    Golden {
        name: "ship08l.mps",
        status: Status::Optimal,
        obj_bits: 4700950141419231514,
        iters: 608,
        refactorizes: 9,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 7,
        xb_resyncs: 4,
        singular_repairs: 0,
        lu_fill_peak: 827,
        lu_fill_sum: 2440,
        dse_rechooses: 0,
        dse_recomputes: 9,
        positive_edge_overrides: 0,
        dual_cycle_breaks: 0,
        bound_flips: 228,
        bound_flip_steps: 118,
        x_hash: 6037637909233115398,
        bv_hash: 11422048012723486008,
        x_len: 4283,
        bv_len: 470,
    },
    Golden {
        name: "degen3.mps",
        status: Status::Optimal,
        obj_bits: 13875267582538025012,
        iters: 1892,
        refactorizes: 12,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 10,
        xb_resyncs: 6,
        singular_repairs: 0,
        lu_fill_peak: 15590,
        lu_fill_sum: 112721,
        dse_rechooses: 0,
        dse_recomputes: 0,
        positive_edge_overrides: 1108,
        dual_cycle_breaks: 0,
        bound_flips: 3365,
        bound_flip_steps: 1069,
        x_hash: 6411508862349507276,
        bv_hash: 11709982860771590630,
        x_len: 1818,
        bv_len: 1407,
    },
    Golden {
        name: "25fv47.mps",
        status: Status::Optimal,
        obj_bits: 4662771358229495722,
        iters: 733,
        refactorizes: 19,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 17,
        xb_resyncs: 46,
        singular_repairs: 0,
        lu_fill_peak: 4358,
        lu_fill_sum: 51155,
        dse_rechooses: 0,
        dse_recomputes: 0,
        positive_edge_overrides: 754,
        dual_cycle_breaks: 0,
        bound_flips: 3534,
        bound_flip_steps: 1440,
        x_hash: 14434045930797524017,
        bv_hash: 13481055595188961909,
        x_len: 1571,
        bv_len: 678,
    },
    Golden {
        name: "80bau3b.mps",
        status: Status::Optimal,
        obj_bits: 4696727403333120441,
        iters: 2897,
        refactorizes: 20,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 18,
        xb_resyncs: 16,
        singular_repairs: 0,
        lu_fill_peak: 2864,
        lu_fill_sum: 26660,
        dse_rechooses: 0,
        dse_recomputes: 0,
        positive_edge_overrides: 1372,
        dual_cycle_breaks: 0,
        bound_flips: 5187,
        bound_flip_steps: 1340,
        x_hash: 16227309368785647457,
        bv_hash: 12271826604681744008,
        x_len: 9799,
        bv_len: 1683,
    },
    Golden {
        name: "greenbea.mps",
        status: Status::Optimal,
        obj_bits: 13948013546618287707,
        iters: 2027,
        refactorizes: 14,
        residual_refactorizes: 0,
        eta_budget_refactorizes: 12,
        xb_resyncs: 80,
        singular_repairs: 0,
        lu_fill_peak: 5987,
        lu_fill_sum: 43377,
        dse_rechooses: 0,
        dse_recomputes: 0,
        positive_edge_overrides: 757,
        dual_cycle_breaks: 0,
        bound_flips: 4111,
        bound_flip_steps: 1008,
        x_hash: 2907349309568441408,
        bv_hash: 6180654397603238567,
        x_len: 5405,
        bv_len: 1124,
    },
];

/// FNV-1a over the exact bits of every `x` component — the final vertex, pinned to the bit.
fn x_hash(x: &[f64]) -> u64 {
    x.iter().fold(FNV_OFFSET, |h, &v| {
        (h ^ v.to_bits()).wrapping_mul(FNV_PRIME)
    })
}

/// FNV-1a over the `basic_vars` index list — the final basis, pinned exactly.
fn bv_hash(bv: &[usize]) -> u64 {
    bv.iter()
        .fold(FNV_OFFSET, |h, &v| (h ^ v as u64).wrapping_mul(FNV_PRIME))
}

/// Where a broad-9 instance lives: HiGHS's fixture (CI-safe) or benchmark cache (local only).
enum Source {
    /// Committed under `tests/fixtures/` — always present.
    Fixture(PathBuf),
    /// Only in the gitignored test instance cache (`tests/cache/instances/`) — may be absent in
    /// a clean checkout until `fetch_test_instances` has run.
    Cache(PathBuf),
    /// Neither path exists (a cache-only instance in a checkout without the cache).
    Missing,
}

/// Env var **waiving** full coverage: an instance that cannot be found is skipped instead of
/// failing. Off by default — see [`check`] for why the demand is the default and this is the
/// opt-out rather than the reverse.
const ALLOW_MISSING_ENV: &str = "EINHEIT_GATE_ALLOW_MISSING_INSTANCES";

fn require_instances() -> bool {
    !matches!(
        std::env::var(ALLOW_MISSING_ENV).as_deref(),
        Ok("1") | Ok("true") | Ok("yes")
    )
}

fn locate(name: &str) -> Source {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture = manifest.join("tests/fixtures").join(name);
    if fixture.exists() {
        return Source::Fixture(fixture);
    }
    for dir in cache_dirs("instances") {
        let candidate = dir.join(name);
        if candidate.exists() {
            return Source::Cache(candidate);
        }
    }
    Source::Missing
}

// ============================================================================================
// Self-tests for the instance resolution itself — the gate's own preconditions.
// ============================================================================================

/// `main_checkout_root` must recover the main checkout from a linked worktree's `.git` FILE,
/// and must decline a normal checkout (where `.git` is a directory). If this regresses, every
/// cache-only instance silently falls back to a skip in every worktree — the exact
/// vacuous-coverage failure the `EINHEIT_GATE_REQUIRE_INSTANCES` arm exists to catch.
#[test]
fn main_checkout_root_resolves_a_linked_worktree() {
    let scratch = std::env::temp_dir().join(format!(
        "einheit-gate-selftest-{}-{:?}",
        std::process::id(),
        std::thread::current().id(),
    ));
    let main_root = scratch.join("einheit");
    let worktree = main_root.join("worktrees/some-branch");
    std::fs::create_dir_all(&worktree).expect("create scratch worktree");
    std::fs::create_dir_all(main_root.join(".git")).expect("create scratch .git");
    std::fs::write(
        worktree.join(".git"),
        format!(
            "gitdir: {}/.git/worktrees/some-branch\n",
            main_root.display()
        ),
    )
    .expect("write worktree .git file");

    assert_eq!(
        main_checkout_root(&worktree).as_deref(),
        Some(main_root.as_path()),
        "a linked worktree's .git file must resolve back to the main checkout",
    );
    assert_eq!(
        main_checkout_root(&main_root),
        None,
        "a normal checkout (.git is a directory) has no separate main checkout to find",
    );

    std::fs::remove_dir_all(&scratch).ok();
}

/// **The fail-on-skip arm's own non-vacuity proof.** An instance that cannot be resolved MUST
/// abort the test — never return quietly and let libtest print `ok`. Without this, the demand
/// could rot into a no-op and nobody would notice, because a broken fail-on-skip and a working
/// one look identical on a box where every instance is present.
#[test]
#[should_panic(expected = "MISSING INSTANCE")]
fn a_missing_instance_fails_by_default() {
    check_with("definitely-not-a-real-instance-9d3f.mps", true);
}

/// The complement: under the explicit waiver the same missing instance is a quiet skip, so a
/// deliberate clean-checkout `--run-ignored all` run can still complete.
#[test]
fn the_explicit_waiver_downgrades_a_missing_instance_to_a_skip() {
    check_with("definitely-not-a-real-instance-9d3f.mps", false);
}

/// The default itself is load-bearing, so pin it: absent the waiver, coverage is DEMANDED. If a
/// future refactor flips this back to opt-in, every worktree silently returns to the state that
/// hid 5 of 12 instances behind a green run.
#[test]
fn coverage_is_demanded_unless_explicitly_waived() {
    let waived = std::env::var(ALLOW_MISSING_ENV).is_ok();
    assert_eq!(
        require_instances(),
        !waived,
        "the coverage demand must be the DEFAULT and {ALLOW_MISSING_ENV} the only way out",
    );
}

/// The probe order is load-bearing: an explicit `EINHEIT_TEST_CACHE` must win, and the crate's
/// own `tests/cache/instances` must always be a candidate.
#[test]
fn cache_dirs_always_offers_the_repo_cache() {
    let dirs = cache_dirs("instances");
    assert!(
        dirs.iter().any(|d| d.ends_with("tests/cache/instances")),
        "cache_dirs must probe the crate's own tests/cache/instances; got {dirs:?}",
    );
}

fn load(path: &Path) -> einheit::model::Model {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    parse_mps(&text).unwrap_or_else(|e| panic!("parse {}: {e:?}", path.display()))
}

fn golden(name: &str) -> &'static Golden {
    GOLDENS
        .iter()
        .find(|g| g.name == name)
        .unwrap_or_else(|| panic!("no golden fingerprint for {name}"))
}

/// **The fingerprint assertion.** Solve `name` with the carry config and assert every behavior
/// field is **bit-equal** to its golden value. Each mismatch reports the field, the golden, and
/// the observed value, so a refactor regression names exactly what it broke.
#[track_caller]
fn assert_behavior_identical(name: &str, sol: &Solution) {
    let g = golden(name);
    // A macro so each field's failure message is specific (which counter drifted) and the
    // assertion site is the field, not a giant struct compare that only says "not equal".
    macro_rules! eq {
        ($field:ident, $got:expr) => {
            assert_eq!(
                $got,
                g.$field,
                "{name}: refactor changed `{}` (golden {}, got {}) — the module split is NOT \
                 behavior-preserving",
                stringify!($field),
                g.$field,
                $got,
            );
        };
    }
    assert_eq!(
        sol.status, g.status,
        "{name}: refactor changed solve status (golden {:?}, got {:?})",
        g.status, sol.status,
    );
    // Objective pinned to the BIT (to_bits), not OPT_TOL — a pure move must not perturb the
    // last ulp. (OPT_TOL is imported only for the known-optimum anchor below.)
    eq!(obj_bits, sol.objective.to_bits());
    eq!(iters, sol.iters);
    eq!(refactorizes, sol.refactorizes);
    eq!(residual_refactorizes, sol.residual_refactorizes);
    eq!(eta_budget_refactorizes, sol.eta_budget_refactorizes);
    eq!(xb_resyncs, sol.xb_resyncs);
    eq!(singular_repairs, sol.singular_repairs);
    eq!(lu_fill_peak, sol.lu_fill_peak);
    eq!(lu_fill_sum, sol.lu_fill_sum);
    eq!(dse_rechooses, sol.dse_rechooses);
    eq!(dse_recomputes, sol.dse_recomputes);
    eq!(positive_edge_overrides, sol.positive_edge_overrides);
    eq!(dual_cycle_breaks, sol.dual_cycle_breaks);
    eq!(bound_flips, sol.bound_flips);
    eq!(bound_flip_steps, sol.bound_flip_steps);
    eq!(x_len, sol.x.len());
    eq!(bv_len, sol.basic_vars.len());
    eq!(x_hash, x_hash(&sol.x));
    eq!(bv_hash, bv_hash(&sol.basic_vars));
}

/// Solve `name` with the carry config and run the full fingerprint gate.
///
/// **A missing instance FAILS by default.** A skip that passes is a vacuous green wearing the
/// colour of a real one, and the failure is not merely theoretical: an earlier certification run
/// hid 5 of 12 instances that way, and a later gate run did the same while its PR body asserted
/// "nothing skipped its way to a pass".
///
/// The default is the demand — not an opt-in — because **a byte-identity claim must not be
/// reachable from the tolerant path**. That is the whole lesson of those two runs: the tolerant
/// mode is fine for iteration, but nothing stops its green from being cited as proof, and by the
/// time it reaches a PR body the distinction is invisible. Inverting the default costs nothing:
/// every cache-only instance here is `#[ignore]`d, so PR CI (`cargo nextest run --workspace`,
/// no `--run-ignored`) never reaches one, and the auto-discovery in [`cache_dirs`] finds the main
/// checkout's cache from inside any worktree. `EINHEIT_GATE_ALLOW_MISSING_INSTANCES=1` waives it
/// for a genuine clean-checkout `--run-ignored all` run — explicitly, on the head that wants the
/// reduced coverage.
///
/// **Why the assertion has to live here.** `scripts/miri-gate.sh --min-tests` catches a run that
/// never *executed* its tests; this catches a test that executed and asserted nothing. And a log
/// grep cannot catch it either — nextest captures a passing test's stdout, so the skip note never
/// reaches the log at all (found by `lp`, 2026-07-19, after three gate runs showed zero hits for
/// a message that had certainly been printed). Duration is the only human-visible tell — a 1300-row
/// `ganges` returning in 12 ms asserted nothing — and a tell nobody has to notice is better.
fn check(name: &str) {
    check_with(name, require_instances());
}

/// [`check`] with the coverage demand passed explicitly, so the fail-on-skip arm is itself
/// testable (`std::env::set_var` is unsafe and racy under a threaded runner).
fn check_with(name: &str, require_instances: bool) {
    let lp = match locate(name) {
        Source::Fixture(p) | Source::Cache(p) => load(&p),
        Source::Missing => {
            // The known fingerprint still exists; we just can't reproduce it without the cache.
            let note = format!(
                "{name} — not a fixture and the test instance cache is absent (looked in: {}). \
                 Run `cargo run -p einheit --example fetch_test_instances`, point \
                 {CACHE_DIR_ENV} at a populated cache, run from the main checkout, or vendor it \
                 as a fixture, to cover this instance",
                cache_dirs("instances")
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", "),
            );
            assert!(
                !require_instances,
                "refactor_behavior_identity: MISSING INSTANCE — this gate asserts nothing without \
                 it, and passing here would be a vacuous green indistinguishable from a real one. \
                 Set {ALLOW_MISSING_ENV}=1 only if you accept reduced coverage and are NOT making \
                 a byte-identity claim from this run: {note}"
            );
            eprintln!("refactor_behavior_identity: SKIP {note}");
            return;
        }
    };
    let sol = solve(&lp, &Options::default());
    assert_behavior_identical(name, &sol);
}

// ============================================================================================
// CI tier — committed fixtures, fast, run in every PR.
// ============================================================================================

#[test]
fn afiro_behavior_identical() {
    check("afiro.mps");
}

#[test]
fn adlittle_behavior_identical() {
    check("adlittle.mps");
}

// ============================================================================================
// Hard tier — committed fixtures, the behavior-richest broad-9 instances (worst-conditioned +
// most degenerate). `#[ignore]`'d (slow); run per refactor chunk and by the nightly job.
// ============================================================================================

#[test]
#[ignore = "slow large Netlib LP; run per refactor chunk / nightly with --run-ignored all"]
fn degen3_behavior_identical() {
    check("degen3.mps");
}

#[test]
#[ignore = "slow large Netlib LP; run per refactor chunk / nightly with --run-ignored all"]
fn fv47_behavior_identical() {
    check("25fv47.mps");
}

#[test]
#[ignore = "slow large Netlib LP; run per refactor chunk / nightly with --run-ignored all"]
fn bau3b_behavior_identical() {
    check("80bau3b.mps");
}

#[test]
#[ignore = "slow large Netlib LP; run per refactor chunk / nightly with --run-ignored all"]
fn greenbea_behavior_identical() {
    check("greenbea.mps");
}

// ============================================================================================
// Extended broad-9 tier — the rest of the MEDIUM tier, cache-only (not HiGHS's). `#[ignore]`'d
// and skips gracefully when the cache is absent. Together with the hard tier this covers the
// full broad-9 wherever the benchmark cache exists.
// ============================================================================================

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); FAILS if the cache cannot be found — see `check`"]
fn scfxm2_behavior_identical() {
    check("scfxm2.mps");
}

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); FAILS if the cache cannot be found — see `check`"]
fn sctap2_behavior_identical() {
    check("sctap2.mps");
}

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); FAILS if the cache cannot be found — see `check`"]
fn ganges_behavior_identical() {
    check("ganges.mps");
}

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); FAILS if the cache cannot be found — see `check`"]
fn czprob_behavior_identical() {
    check("czprob.mps");
}

#[test]
#[ignore = "broad-9 MEDIUM tier (benchmark cache only); FAILS if the cache cannot be found — see `check`"]
fn ship08l_behavior_identical() {
    check("ship08l.mps");
}

// ============================================================================================
// Known-optimum anchor — the golden objective is pinned to the BIT above, but the golden itself
// must agree with the instance's *published* optimum, else the gate would happily freeze a wrong
// answer. This ties the goldens to high-precision reference optima so a future re-capture can't
// silently bless a drifted optimum. (REQ-CORRECT-01 (When Einheit reports OPTIMAL, the returned solution is feasible and its objective equals the proven optimum within tolerances.).)
//
// Two tolerance regimes, by objective magnitude:
//   * CI tier (afiro/adlittle, |obj| ≲ 2e5) — an ABSOLUTE `OPT_TOL` (1e-6) against the Netlib
//     README optima; simple and ample at this scale.
//   * Hard tier + czprob (|obj| up to ~7e7) — a RELATIVE tolerance. An absolute 1e-6 is
//     meaningless against greenbea at −72.5M: the Netlib README optimum there is only ~10 sig
//     figs (|Δ| ≈ 1.5e-4 absolute against the true value), so a naive absolute anchor would
//     false-alarm. These anchor to Hager-grade high-precision references within
//     `REL_TOL·|published|`. The published literals differ from the frozen obj_bits by 1–2 ULP
//     (our carry's vertex vs the true optimum) — measured worst-case relative drift is ~1.3e-14
//     (25fv47) — so `REL_TOL = 1e-9` clears legitimate drift by ~10⁴× yet still fails any
//     genuinely wrong optimum (which differs well beyond the 9th significant figure).
// ============================================================================================

#[test]
fn goldens_match_published_optima() {
    // CI tier — absolute anchor against the published Netlib README optima. The golden obj_bits
    // round-trips to within OPT_TOL of these (same solve, so agreement is really to the bit, but
    // we assert through the published value to anchor the *meaning*).
    for (name, published) in [
        ("afiro.mps", -464.7531428571),
        ("adlittle.mps", 225_494.963_162_380_36),
    ] {
        let obj = f64::from_bits(golden(name).obj_bits);
        let diff = (obj - published).abs();
        assert!(
            diff <= OPT_TOL,
            "{name}: golden objective {obj} disagrees with the published optimum {published} \
             (|Δ| = {diff:e} > {OPT_TOL:e}) — the frozen fingerprint encodes a WRONG answer",
        );
    }

    // Hard tier + czprob — relative anchor to high-precision (Hager-grade) reference optima, since
    // the absolute OPT_TOL is too tight against these large-magnitude objectives. A hand-edited
    // wrong obj_bits diverges from these independent literals far beyond REL_TOL and fails.
    const REL_TOL: f64 = 1e-9;
    for (name, published) in [
        ("25fv47.mps", 5_501.845_888_286_836),
        ("80bau3b.mps", 987_224.192_409_090_8),
        ("degen3.mps", -987.294_000_000_000_3),
        ("greenbea.mps", -72_555_248.129_846_02),
        ("czprob.mps", 2_185_196.698_856_577_3),
    ] {
        let obj = f64::from_bits(golden(name).obj_bits);
        let diff = (obj - published).abs();
        let bound = REL_TOL * published.abs();
        assert!(
            diff <= bound,
            "{name}: golden objective {obj} disagrees with the published optimum {published} \
             (|Δ| = {diff:e} > REL_TOL·|opt| = {bound:e}) — the frozen fingerprint encodes a \
             WRONG answer",
        );
    }
}

// ============================================================================================
// The capture harness — regenerates the golden table after a deliberate lever promotion.
// ============================================================================================

/// **The `_capture_fingerprint` harness, kept in-file.** Prints a paste-ready `Golden { … }`
/// block for every table instance, solved with the CURRENT carry config (`Options::default()`).
/// Run it ONLY when a deliberate, measured, certified algorithm change lands (a lever
/// promotion — e.g. the sustain default flip) and replace the whole `GOLDENS` table in one
/// commit citing that change; never as part of a refactor (see the module doc). `#[ignore]` so
/// it never runs in a normal lane: `cargo nextest run --test refactor_behavior_identity
/// capture_fingerprints --run-ignored all --no-capture`.
#[test]
#[ignore = "manual: golden re-capture harness — run on a lever promotion, never in CI"]
fn capture_fingerprints() {
    for g in GOLDENS {
        let name = g.name;
        let lp = match locate(name) {
            Source::Fixture(p) | Source::Cache(p) => load(&p),
            Source::Missing => {
                println!("    // {name}: SKIPPED (cache absent) — keep the existing entry");
                continue;
            }
        };
        let sol = solve(&lp, &Options::default());
        println!(
            "    Golden {{\n        name: \"{name}\",\n        status: Status::{:?},\n        \
             obj_bits: {},\n        iters: {},\n        refactorizes: {},\n        \
             residual_refactorizes: {},\n        eta_budget_refactorizes: {},\n        \
             xb_resyncs: {},\n        singular_repairs: {},\n        lu_fill_peak: {},\n        \
             lu_fill_sum: {},\n        dse_rechooses: {},\n        dse_recomputes: {},\n        \
             positive_edge_overrides: {},\n        dual_cycle_breaks: {},\n        bound_flips: \
             {},\n        bound_flip_steps: {},\n        x_hash: {},\n        bv_hash: {},\n        \
             x_len: {},\n        bv_len: {},\n    }},",
            sol.status,
            sol.objective.to_bits(),
            sol.iters,
            sol.refactorizes,
            sol.residual_refactorizes,
            sol.eta_budget_refactorizes,
            sol.xb_resyncs,
            sol.singular_repairs,
            sol.lu_fill_peak,
            sol.lu_fill_sum,
            sol.dse_rechooses,
            sol.dse_recomputes,
            sol.positive_edge_overrides,
            sol.dual_cycle_breaks,
            sol.bound_flips,
            sol.bound_flip_steps,
            x_hash(&sol.x),
            bv_hash(&sol.basic_vars),
            sol.x.len(),
            sol.basic_vars.len(),
        );
    }
}
