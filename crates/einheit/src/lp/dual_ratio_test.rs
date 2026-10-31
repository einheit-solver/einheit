//! Dual ratio test — the pluggable dual leaving-step (CHUZC) rule (ADR 0002 (Pluggable strategies), Phase 3).
//!
//! Where [`RatioTest`](crate::lp::ratio_test::RatioTest) is the *primal* leaving-variable rule,
//! `DualRatioTest` is its dual counterpart: given the pivotal row `α` and the reduced costs, which
//! nonbasic variable **enters** (and how far the dual step travels) is decided here. Like
//! [`DualPricer`](crate::lp::dual_pricing::DualPricer), the trait carries a rule's capabilities, which
//! the solve reads once into the flags the dual loop tests (ADR 0002 (Pluggable strategies)).
//!
//! Two rules ship, matching the two the CHUZC call site selects between today via
//! [`DualRatioConfig::bound_flip`](crate::lp::simplex::DualRatioConfig):
//! - [`DualTextbookRatio`] — the exact smallest-ratio test (with the large-alpha stabilization
//!   band). A single pivot per iteration; the spine baseline and the BFRT oracle. No config.
//! - [`DualBfrtRatio`] — the/**bound-flipping ratio test**: the dual *long step* that flips
//!   boxed nonbasics across their range in one iteration, plus the pivot-growth guard. The
//!   shipped carry; its tuning ([`DualRatioConfig`](crate::lp::simplex::DualRatioConfig) — `pivot_growth`,
//!   `dual_pivot_growth`, …) lives on this type.
//!
//! ## How a rule reaches the loop
//!
//! The ratio-test methods (`dual_ratio_test`, `dual_ratio_test_bfrt`, `apply_bound_flips`) live on
//! the dual driver; [`DualRatioTest::USES_BOUND_FLIP`] decides which of them a CHUZC calls and
//! [`DualRatioTest::SCREENS_FIXED`] whether the candidate scan refuses fixed nonbasics, both read
//! once per solve. Under Bland the long step is disabled regardless, so anti-cycling is unaffected
//! by the choice.
//!
//! ## Semantics, not policy
//!
//! Both rules pick an eligible entering variable that keeps the dual step dual-feasible; BFRT only
//! *lengthens* a step through bound flips it can prove valid. Neither changes the optimum, only the
//! pivot path and count (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)).

/// The dual leaving-step (CHUZC) rule (ADR 0002 (Pluggable strategies)): the capabilities a rule
/// asks of the dual loop, read once per solve. See the module docs.
pub trait DualRatioTest {
    /// Whether this rule takes the BFRT **long step** (bound flips + pivot-growth guard). The driver
    /// takes the long-step CHUZC path **iff** this is `true`; `false` selects the exact
    /// smallest-ratio textbook path.
    const USES_BOUND_FLIP: bool;

    /// **— the movability screen.** Whether this rule excludes **fixed** nonbasics (`lo == hi`)
    /// from ratio-test candidacy.
    ///
    /// A fixed variable cannot move, so it imposes **no dual sign condition**: its reduced cost may
    /// take any sign at optimality, and the ratio it contributes bounds the dual step against a wall
    /// that does not exist. 2026-08-05-cruise-census (MEASURED (binary bf24ab88). Fixed nonbasics take the MINIMUM RATIO on roughly one BFRT call in seven on greenbea (14.3%) and 80bau3b (14.4%), and one in ten on csched007 and scfxm2 — so the spurious wall does not merely lengthen a list, it binds the dual step. The registered prediction that the win rate would be much SMALLER than the share is REFUTED: on csched007 and 80bau3b fixed variables win the minimum MORE often than their share of the list, because a fixed variable's reduced cost is unconstrained in sign and can sit arbitrarily near zero where a dual-feasible nonbasic's cannot. Share and win rate are genuinely decoupled (25fv47: 23.8% share, 2.2% wins; binkar10_1: 12.9% and ZERO), so no single number characterises the roster. The null control failed first and the diagnosis widened the population: fixed nonbasics come from FX-bounded structural columns as well as equality-row logicals — 80bau3b has zero equality rows and still reads a 14.4% win rate, entirely structural. Instrumentation gate GREEN both ways.) measured fixed variables taking the
    /// *minimum* ratio on 14.4% of BFRT calls on 80bau3b and 14.3% on greenbea, so the cost is the
    /// step length, not merely a longer candidate list.
    ///
    /// The test is **per candidate**; the scan reads the flag into a local once per ratio test, so
    /// the per-candidate cost is one perfectly predicted branch.
    ///
    /// Traced from HiGHS, which folds the same exclusion into its admission predicate as
    /// its fixed-variable exclusion (its candidate-admission step); the *screen* is our name for it.
    const SCREENS_FIXED: bool = false;
}

/// The exact smallest-ratio dual ratio test (with the large-alpha band): one pivot per iteration,
/// no bound flips. The spine baseline and the BFRT oracle.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualTextbookRatio;

impl DualRatioTest for DualTextbookRatio {
    const USES_BOUND_FLIP: bool = false;
}

/// The/bound-flipping ratio test — the dual long step that flips boxed nonbasics across
/// their range in one iteration (plus the pivot-growth guard). The shipped carry; tuned by
/// [`DualRatioConfig`](crate::lp::simplex::DualRatioConfig).
#[derive(Debug, Default, Clone, Copy)]
pub struct DualBfrtRatio;

impl DualRatioTest for DualBfrtRatio {
    const USES_BOUND_FLIP: bool = true;
}

/// **— the BFRT with the movability screen.** Identical to [`DualBfrtRatio`] in every respect
/// except that fixed nonbasics (`lo == hi`) are refused candidacy in the dual ratio test, because a
/// variable that cannot move imposes no dual sign condition and so cannot legitimately bound the dual
/// step. The carry's dual ratio test since ADR 0039 (fixed nonbasics are refused dual ratio-test
/// candidacy (the movability screen)).
///
/// Selected by `lp.simplex.method.dual.ratio_test.movability_screen = "on"`. See
/// 2026-08-05-movability-screen (The movability screen) for the ship-gate and
/// 2026-08-05-cruise-census (MEASURED (binary bf24ab88). Fixed nonbasics take the MINIMUM RATIO on roughly one BFRT call in seven on greenbea (14.3%) and 80bau3b (14.4%), and one in ten on csched007 and scfxm2 — so the spurious wall does not merely lengthen a list, it binds the dual step. The registered prediction that the win rate would be much SMALLER than the share is REFUTED: on csched007 and 80bau3b fixed variables win the minimum MORE often than their share of the list, because a fixed variable's reduced cost is unconstrained in sign and can sit arbitrarily near zero where a dual-feasible nonbasic's cannot. Share and win rate are genuinely decoupled (25fv47: 23.8% share, 2.2% wins; binkar10_1: 12.9% and ZERO), so no single number characterises the roster. The null control failed first and the diagnosis widened the population: fixed nonbasics come from FX-bounded structural columns as well as equality-row logicals — 80bau3b has zero equality rows and still reads a 14.4% win rate, entirely structural. Instrumentation gate GREEN both ways.) for the measured prize.
#[derive(Debug, Default, Clone, Copy)]
pub struct DualBfrtScreenedRatio;

impl DualRatioTest for DualBfrtScreenedRatio {
    const USES_BOUND_FLIP: bool = true;
    const SCREENS_FIXED: bool = true;
}
