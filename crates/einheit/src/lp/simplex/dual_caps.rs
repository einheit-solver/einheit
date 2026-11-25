//! **The dual strategies' components, resolved once per solve.**
//!
//! The dual driver has three strategies — the leaving-row rule ([`DualPricer`]), the leaving step
//! ([`DualRatioTest`]) and the route to dual feasibility ([`DualPhase1`]). [`DualCaps`] holds what
//! the loop reads about the chosen components as flags, set when the solve is configured; the loop
//! tests these flags instead of being compiled once per combination. The flags never change during
//! a solve, so each test is a predictable branch on a value already in cache.
//!
//! The dual pricer either asks for one of the loop's own three rules ([`LoopRule`]: steepest edge,
//! Devex, Dantzig, through [`DualPricerRequests::loop_rule`](crate::lp::DualPricerRequests::loop_rule)),
//! which the loop runs inline with the state only it holds, or makes its own choices, and the loop
//! calls it through the [`DualPricer`] interface once per choice and once per pivot. The loop reads
//! the declaration, never the pricer's type; the built-in pricers declare their rules.
//!
//! [`DualCaps::resolve`] is the single resolution from the run-time selectors on [`Options`]
//! (`dual_pricer` or `edge_weight`, `dual.ratio.bound_flip` and `dual.ratio.movability_screen`,
//! `dual_phase1`) to components. The cold entry, the warm entry and every caller that names its own
//! components go through it or through [`DualCaps::of`], so two entries cannot resolve the same
//! `Options` to different components.

use std::any::type_name;
use std::borrow::Cow;

use crate::lp::dual_phase1::{BoundFlipPhase1, CostShiftPhase1, DualPhase1};
use crate::lp::dual_pricing::{DualDantzig, DualDevex, DualPricer, DualSteepestEdge, LoopRule};
use crate::lp::dual_ratio_test::{
    DualBfrtRatio, DualBfrtScreenedRatio, DualRatioTest, DualTextbookRatio,
};

use super::{DualPhase1Mode, EdgeWeightMode, Options, RatioPick};

/// One of the dual loop's own pricers, which it runs inline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativePricer {
    Dantzig,
    SteepestEdge,
    Devex,
}

impl NativePricer {
    /// The rule `pricer` asks the loop to run with its own machinery, if it asks for one
    /// ([`DualPricerRequests::loop_rule`](crate::lp::DualPricerRequests::loop_rule)).
    fn of(pricer: &dyn DualPricer) -> Option<Self> {
        pricer.requests().loop_rule.map(|rule| match rule {
            LoopRule::Dantzig => Self::Dantzig,
            LoopRule::SteepestEdge => Self::SteepestEdge,
            LoopRule::Devex => Self::Devex,
        })
    }

    fn from_mode(mode: EdgeWeightMode) -> Self {
        match mode {
            EdgeWeightMode::DualSteepestEdge => Self::SteepestEdge,
            EdgeWeightMode::DualDantzig => Self::Dantzig,
            EdgeWeightMode::DualDevex => Self::Devex,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Dantzig => type_name::<DualDantzig>(),
            Self::SteepestEdge => type_name::<DualSteepestEdge>(),
            Self::Devex => type_name::<DualDevex>(),
        }
    }
}

/// The dual strategies' components for one solve, as the flags the loop reads and the names the solve
/// reports. See the [module docs](self).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DualCaps {
    /// The loop's own pricer scores rows by a per-row edge weight (`Δᵢ²/wᵢ`); the driver allocates
    /// the weight vector only when this is set. Steepest edge and Devex.
    pub(crate) edge_weights: bool,
    /// The weights are exact steepest-edge norms, which licenses the `τ = B⁻¹ρ` FTRAN, the
    /// Forrest–Goldfarb update, the write-back-on-select validation and the exact recompute.
    pub(crate) steepest_edge: bool,
    /// The weights are Devex reference-framework weights.
    pub(crate) devex: bool,
    /// The ratio test is the bound-flipping (long-step) test ([`DualRatioTest::USES_BOUND_FLIP`]).
    pub(crate) bound_flip_ratio: bool,
    /// The ratio test refuses fixed nonbasics as candidates ([`DualRatioTest::SCREENS_FIXED`]).
    pub(crate) screens_fixed: bool,
    /// Dual phase 1 is the bound-flip phase 1 ([`DualPhase1::USES_BOUND_FLIP`]).
    pub(crate) bound_flip_phase1: bool,
    /// The three components' names: pricer, ratio test, phase 1.
    pub(crate) names: [Cow<'static, str>; 3],
}

/// The dual strategies as a solve receives them: the flags, and the pricer the loop calls through its
/// interface when it is not one of the loop's own.
pub(crate) struct DualStrategies {
    pub(crate) caps: DualCaps,
    pub(crate) pricer: Option<Box<dyn DualPricer>>,
}

impl From<DualCaps> for DualStrategies {
    fn from(caps: DualCaps) -> Self {
        Self { caps, pricer: None }
    }
}

impl DualCaps {
    /// The capabilities of the loop's own pricer `pricer` with the components `DR` and `H`.
    #[must_use]
    pub(crate) fn of<DR: DualRatioTest, H: DualPhase1>(pricer: NativePricer) -> Self {
        Self::assemble(
            Some(pricer),
            pricer.name().into(),
            Self::ratio::<DR>(),
            Self::phase1::<H>(),
        )
    }

    /// The shipped default dual components.
    // The shipped carry's dual components.
    #[must_use]
    pub(crate) fn carry() -> Self {
        Self::of::<DualBfrtScreenedRatio, BoundFlipPhase1>(NativePricer::SteepestEdge)
    }

    /// The components the run-time selectors on `opts` name, and the pricer the loop calls through
    /// its interface when that pricer is not one of the loop's own.
    #[must_use]
    pub(crate) fn resolve(opts: &Options) -> DualStrategies {
        let ratio = match opts.dual.ratio.pick() {
            RatioPick::BfrtScreened => Self::ratio::<DualBfrtScreenedRatio>(),
            RatioPick::Bfrt => Self::ratio::<DualBfrtRatio>(),
            RatioPick::Textbook => Self::ratio::<DualTextbookRatio>(),
        };
        let phase1 = match opts.dual_phase1 {
            DualPhase1Mode::BoundFlip => Self::phase1::<BoundFlipPhase1>(),
            DualPhase1Mode::CostShift => Self::phase1::<CostShiftPhase1>(),
        };
        let Some(factory) = &opts.dual_pricer else {
            let native = NativePricer::from_mode(opts.edge_weight);
            return Self::assemble(Some(native), native.name().into(), ratio, phase1).into();
        };
        let pricer = factory.make();
        match NativePricer::of(&*pricer) {
            Some(native) => {
                Self::assemble(Some(native), native.name().into(), ratio, phase1).into()
            }
            None => DualStrategies {
                caps: Self::assemble(None, factory.name().to_owned().into(), ratio, phase1),
                pricer: Some(pricer),
            },
        }
    }

    fn assemble(
        native: Option<NativePricer>,
        pricer_name: Cow<'static, str>,
        ratio: (bool, bool, &'static str),
        phase1: (bool, &'static str),
    ) -> Self {
        Self {
            edge_weights: matches!(
                native,
                Some(NativePricer::SteepestEdge | NativePricer::Devex)
            ),
            steepest_edge: native == Some(NativePricer::SteepestEdge),
            devex: native == Some(NativePricer::Devex),
            bound_flip_ratio: ratio.0,
            screens_fixed: ratio.1,
            bound_flip_phase1: phase1.0,
            names: [pricer_name, ratio.2.into(), phase1.1.into()],
        }
    }

    fn ratio<DR: DualRatioTest>() -> (bool, bool, &'static str) {
        (DR::USES_BOUND_FLIP, DR::SCREENS_FIXED, type_name::<DR>())
    }

    fn phase1<H: DualPhase1>() -> (bool, &'static str) {
        (H::USES_BOUND_FLIP, type_name::<H>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::dual_pricing::{DualPricerFactory, LeavingView};

    /// Every selector setting resolves to exactly the components it names.
    #[test]
    fn resolve_reads_the_named_components() {
        macro_rules! check {
            ($ew:expr, $bf:expr, $screen:expr, $ph:expr => $dp:expr, $dr:ty, $h:ty) => {{
                let mut o = Options {
                    edge_weight: $ew,
                    dual_phase1: $ph,
                    ..Options::default()
                };
                o.dual.ratio.bound_flip = $bf;
                o.dual.ratio.movability_screen = $screen;
                let strategies = DualCaps::resolve(&o);
                assert!(strategies.pricer.is_none());
                assert_eq!(strategies.caps, DualCaps::of::<$dr, $h>($dp));
            }};
        }
        use DualPhase1Mode::{BoundFlip, CostShift};
        use EdgeWeightMode::{DualDantzig as Dz, DualDevex as Dx, DualSteepestEdge as Se};
        use NativePricer::{Dantzig, Devex, SteepestEdge};
        check!(Se, true, true, BoundFlip => SteepestEdge, DualBfrtScreenedRatio, BoundFlipPhase1);
        check!(Dz, true, false, CostShift => Dantzig, DualBfrtRatio, CostShiftPhase1);
        check!(Dx, false, false, BoundFlip => Devex, DualTextbookRatio, BoundFlipPhase1);
        // The screen is a BFRT candidate filter: without the bound flip it names the textbook test.
        check!(Se, false, true, CostShift => SteepestEdge, DualTextbookRatio, CostShiftPhase1);
    }

    // The default `Options` resolve to the carry, and every one of the 18 settings to a distinct
    // set of components.
    #[test]
    fn the_default_resolves_to_the_carry_and_settings_stay_distinct() {
        assert_eq!(
            DualCaps::resolve(&Options::default()).caps,
            DualCaps::carry()
        );
        let mut seen = std::collections::HashSet::new();
        for ew in [
            EdgeWeightMode::DualSteepestEdge,
            EdgeWeightMode::DualDantzig,
            EdgeWeightMode::DualDevex,
        ] {
            for (bf, screen) in [(true, true), (true, false), (false, false)] {
                for ph in [DualPhase1Mode::BoundFlip, DualPhase1Mode::CostShift] {
                    let mut o = Options {
                        edge_weight: ew,
                        dual_phase1: ph,
                        ..Options::default()
                    };
                    o.dual.ratio.bound_flip = bf;
                    o.dual.ratio.movability_screen = screen;
                    assert!(seen.insert(DualCaps::resolve(&o).caps.names));
                }
            }
        }
        assert_eq!(seen.len(), 18);
    }

    struct Lowest;

    impl crate::lp::dual_pricing::DualPricer for Lowest {
        fn name(&self) -> &str {
            "test.lowest"
        }

        fn choose_leaving(&mut self, view: &LeavingView<'_>) -> Option<usize> {
            view.infeasibility.iter().position(|&d| d > 0.0)
        }
    }

    /// A factory naming one of the loop's own pricers resolves to it, inline; any other pricer is
    /// handed back to be called through the interface, under its own name, over the flags of no
    /// native pricer.
    #[test]
    fn a_factory_pricer_resolves_inline_when_native_and_through_the_interface_otherwise() {
        let native = Options {
            dual_pricer: Some(DualPricerFactory::new("devex", || {
                Box::new(DualDevex::default())
            })),
            ..Options::default()
        };
        let DualStrategies { caps, pricer } = DualCaps::resolve(&native);
        assert!(pricer.is_none());
        assert!(caps.devex && caps.edge_weights && !caps.steepest_edge);

        let other = Options {
            dual_pricer: Some(DualPricerFactory::new("test.lowest", || Box::new(Lowest))),
            ..Options::default()
        };
        let DualStrategies { caps, pricer } = DualCaps::resolve(&other);
        assert_eq!(
            pricer.map(|p| p.name().to_owned()).as_deref(),
            Some("test.lowest")
        );
        assert!(!caps.edge_weights && !caps.steepest_edge && !caps.devex);
        assert_eq!(caps.names[0], "test.lowest");
    }

    /// A pricer of its own type that asks for one of the loop's rules.
    struct AsksForSteepestEdge;

    impl crate::lp::dual_pricing::DualPricer for AsksForSteepestEdge {
        fn name(&self) -> &str {
            "test.asks-for-steepest-edge"
        }

        fn requests(&self) -> crate::lp::DualPricerRequests {
            crate::lp::DualPricerRequests {
                tau: true,
                loop_rule: Some(LoopRule::SteepestEdge),
            }
        }

        fn choose_leaving(&mut self, _view: &LeavingView<'_>) -> Option<usize> {
            unreachable!("the loop runs the rule this pricer asks for")
        }
    }

    /// The loop runs the rule a pricer asks for, whatever the pricer's type: it reads the
    /// declaration, not the type, so a pricer of its own type asking for steepest edge resolves to
    /// the loop's steepest edge. (A built-in pricer wrapped and stripped of its rule goes through
    /// the interface: `tests/it/dual_pricer_interface.rs`.)
    #[test]
    fn the_loop_runs_the_rule_a_pricer_asks_for_not_the_type_it_recognizes() {
        let asks = Options {
            dual_pricer: Some(DualPricerFactory::new("test.asks", || {
                Box::new(AsksForSteepestEdge)
            })),
            ..Options::default()
        };
        let DualStrategies { caps, pricer } = DualCaps::resolve(&asks);
        assert!(pricer.is_none());
        assert!(caps.steepest_edge && caps.edge_weights && !caps.devex);
        assert_eq!(caps.names[0], type_name::<DualSteepestEdge>());
    }
}
