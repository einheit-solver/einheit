//! **One seat replaced by a type, chosen at run time.**
//!
//! The runtime facade ([`solve`](super::solve)) resolves the dual selectors on [`Options`] into
//! types at one erase point, a match over the compositions compiled into the crate. A [`SeatFns`]
//! puts a type of the caller's into one of the nine seats and keeps every other seat
//! runtime-selected as the facade selects it: the type is compiled against every built-in choice of
//! the other runtime-selected seats, so each arm is monomorphized and the pivot loop has no `dyn`.
//! A plugin registers a `SeatFns` by name, and a caller selects it at run time.
//!
//! What each seat costs in instantiations of the solver: a dual pricer 6 (3 ratio tests × 2 phase-1
//! rules), a dual ratio test 6, a dual phase 1 9; a basis, a primal pricer, a primal ratio test or an
//! orchestrator repeats the facade's whole 18-arm match. With the command line's two primal rules
//! each doubles. The scaler and the presolver are pipeline stages and add none.
//!
//! One seat per solve. Two replaced seats would need the product of their instantiations; compose
//! them as a type with [`compose!`](crate::compose) and run it with
//! [`solve_as`](super::solve_as) instead.

use super::*;
use crate::presolve::PresolveResult;
use crate::pricing::Dantzig;

/// The nine seats of a composition.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SeatKind {
    /// The basis factorization.
    Basis,
    /// The primal entering-variable rule.
    Pricing,
    /// The primal leaving-variable rule.
    RatioTest,
    /// How the per-pivot linear algebra is dispatched.
    Orchestrator,
    /// The dual leaving-row rule.
    DualPricer,
    /// The dual ratio test.
    DualRatioTest,
    /// How the dual driver reaches dual feasibility.
    DualPhase1,
    /// The matrix scaler.
    Scaler,
    /// The presolver.
    Presolver,
}

impl SeatKind {
    /// Every seat, in the order a composition names them.
    pub const ALL: [SeatKind; 9] = [
        SeatKind::Basis,
        SeatKind::Pricing,
        SeatKind::RatioTest,
        SeatKind::Orchestrator,
        SeatKind::DualPricer,
        SeatKind::DualRatioTest,
        SeatKind::DualPhase1,
        SeatKind::Scaler,
        SeatKind::Presolver,
    ];

    /// The seat's snake-case name: `basis`, `pricing`, `ratio_test`, `orchestrator`,
    /// `dual_pricer`, `dual_ratio_test`, `dual_phase1`, `scaler`, `presolver`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            SeatKind::Basis => "basis",
            SeatKind::Pricing => "pricing",
            SeatKind::RatioTest => "ratio_test",
            SeatKind::Orchestrator => "orchestrator",
            SeatKind::DualPricer => "dual_pricer",
            SeatKind::DualRatioTest => "dual_ratio_test",
            SeatKind::DualPhase1 => "dual_phase1",
            SeatKind::Scaler => "scaler",
            SeatKind::Presolver => "presolver",
        }
    }

    /// Whether the seat is a pipeline stage (scaler, presolver) rather than a per-pivot seat.
    #[must_use]
    pub fn is_pipeline(self) -> bool {
        matches!(self, SeatKind::Scaler | SeatKind::Presolver)
    }
}

/// The primal entering rule a caller that owns its pipeline picked, for a raw seat solve.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrimalRule {
    /// Devex, the shipped rule.
    #[default]
    Devex,
    /// Dantzig's rule.
    Dantzig,
}

/// A raw per-pivot solve with one seat replaced: the model as given (no presolve, no scaling), the
/// caller's basis and primal rule, and every other seat from `opts`.
pub type RawSeatSolve = fn(&Lp, &Options, SparseLu, PrimalRule) -> Solution;

/// A scaler seat: scale the model, run `inner` on the scaled model, and map its solution back.
pub type ScaleSeat = fn(&Lp, &Options, &dyn Fn(&Lp) -> Solution) -> Solution;

/// A presolver seat: reduce the model.
pub type PresolveSeat = fn(&Lp, &Options) -> PresolveResult;

/// One seat replaced by a type, as the functions a caller runs it through. Build it with the
/// constructor for the seat ([`dual_pricer`](Self::dual_pricer), …).
#[derive(Clone, Copy)]
pub struct SeatFns {
    /// Which seat.
    pub kind: SeatKind,
    /// The type in the seat, as [`std::any::type_name`] spells it.
    pub type_name: &'static str,
    /// [`solve`](super::solve) with the seat replaced: the library pipeline (presolve, scaling)
    /// around it.
    pub solve: fn(&Lp, &Options) -> Solution,
    /// For a per-pivot seat, the raw solve a caller that owns its pipeline runs. `None` for a
    /// pipeline seat.
    pub raw: Option<RawSeatSolve>,
    /// For the scaler seat, the scaling step.
    pub scale: Option<ScaleSeat>,
    /// For the presolver seat, the presolve step.
    pub presolve: Option<PresolveSeat>,
}

impl std::fmt::Debug for SeatFns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SeatFns")
            .field("kind", &self.kind)
            .field("type_name", &self.type_name)
            .finish_non_exhaustive()
    }
}

/// The library pipeline around a raw seat solve, on a fresh shipped basis and Devex.
fn pipeline_of(raw: RawSeatSolve, lp: &Lp, opts: &Options) -> Solution {
    solve_pipeline::<Carry>(lp, opts, |model, use_opts| {
        raw(
            model,
            use_opts,
            SparseLu::new(model.num_rows()),
            PrimalRule::Devex,
        )
    })
}

/// Run `$body` with the primal rule `$rule` bound to the matching pricing value `$p`.
macro_rules! with_primal {
    ($rule:expr, |$p:ident| $body:expr) => {
        match $rule {
            PrimalRule::Dantzig => {
                let $p = Dantzig;
                $body
            }
            PrimalRule::Devex => {
                let $p = Devex::new();
                $body
            }
        }
    };
}

/// The facade's dispatch with the dual pricer fixed to `DP`: a match over the other two dual
/// selectors, 3 ratio tests × 2 phase-1 rules.
fn run_dual_pricer<B: Basis, P: Pricing, DP: DualPricer + Strategy>(
    lp: &Lp,
    opts: &Options,
    basis: B,
    pricing: P,
) -> Solution {
    let routing = route_instance(lp, opts, &basis, false);
    let opts = routing.opts.as_ref().unwrap_or(opts);
    let dp = DP::fresh(lp, opts);
    macro_rules! run {
        ($dr:expr, $h:expr) => {
            construct_and_run(lp, opts, basis, pricing, Standard, Serial, dp, $dr, $h)
        };
    }
    let mut sol = match (opts.dual.ratio.pick(), opts.dual_phase1) {
        (RatioPick::BfrtScreened, DualPhase1Mode::BoundFlip) => {
            run!(DualBfrtScreenedRatio, BoundFlipPhase1)
        }
        (RatioPick::BfrtScreened, DualPhase1Mode::CostShift) => {
            run!(DualBfrtScreenedRatio, CostShiftPhase1)
        }
        (RatioPick::Bfrt, DualPhase1Mode::BoundFlip) => run!(DualBfrtRatio, BoundFlipPhase1),
        (RatioPick::Bfrt, DualPhase1Mode::CostShift) => run!(DualBfrtRatio, CostShiftPhase1),
        (RatioPick::Textbook, DualPhase1Mode::BoundFlip) => {
            run!(DualTextbookRatio, BoundFlipPhase1)
        }
        (RatioPick::Textbook, DualPhase1Mode::CostShift) => {
            run!(DualTextbookRatio, CostShiftPhase1)
        }
    };
    routing.stamp(&mut sol);
    sol
}

/// The facade's dispatch with the dual ratio test fixed to `DR`: 3 dual pricers × 2 phase-1 rules.
fn run_dual_ratio<B: Basis, P: Pricing, DR: DualRatioTest + Strategy>(
    lp: &Lp,
    opts: &Options,
    basis: B,
    pricing: P,
) -> Solution {
    let routing = route_instance(lp, opts, &basis, true);
    let opts = routing.opts.as_ref().unwrap_or(opts);
    let dr = DR::fresh(lp, opts);
    macro_rules! run {
        ($dp:expr, $h:expr) => {
            construct_and_run(lp, opts, basis, pricing, Standard, Serial, $dp, dr, $h)
        };
    }
    use DualPhase1Mode::{BoundFlip, CostShift};
    let mut sol = match (opts.edge_weight, opts.dual_phase1) {
        (EdgeWeightMode::DualSteepestEdge, BoundFlip) => run!(DualSteepestEdge, BoundFlipPhase1),
        (EdgeWeightMode::DualSteepestEdge, CostShift) => run!(DualSteepestEdge, CostShiftPhase1),
        (EdgeWeightMode::DualDantzig, BoundFlip) => run!(DualDantzig, BoundFlipPhase1),
        (EdgeWeightMode::DualDantzig, CostShift) => run!(DualDantzig, CostShiftPhase1),
        (EdgeWeightMode::DualDevex, BoundFlip) => run!(DualDevex, BoundFlipPhase1),
        (EdgeWeightMode::DualDevex, CostShift) => run!(DualDevex, CostShiftPhase1),
    };
    routing.stamp(&mut sol);
    sol
}

/// The facade's dispatch with the dual phase 1 fixed to `H`: 3 dual pricers × 3 ratio tests.
fn run_dual_phase1<B: Basis, P: Pricing, H: DualPhase1 + Strategy>(
    lp: &Lp,
    opts: &Options,
    basis: B,
    pricing: P,
) -> Solution {
    let routing = route_instance(lp, opts, &basis, true);
    let opts = routing.opts.as_ref().unwrap_or(opts);
    let h = H::fresh(lp, opts);
    macro_rules! run {
        ($dp:expr, $dr:expr) => {
            construct_and_run(lp, opts, basis, pricing, Standard, Serial, $dp, $dr, h)
        };
    }
    use EdgeWeightMode::{DualDantzig as Dz, DualDevex as Dv, DualSteepestEdge as Se};
    use RatioPick::{Bfrt, BfrtScreened, Textbook};
    let mut sol = match (opts.edge_weight, opts.dual.ratio.pick()) {
        (Se, BfrtScreened) => run!(DualSteepestEdge, DualBfrtScreenedRatio),
        (Se, Bfrt) => run!(DualSteepestEdge, DualBfrtRatio),
        (Se, Textbook) => run!(DualSteepestEdge, DualTextbookRatio),
        (Dz, BfrtScreened) => run!(DualDantzig, DualBfrtScreenedRatio),
        (Dz, Bfrt) => run!(DualDantzig, DualBfrtRatio),
        (Dz, Textbook) => run!(DualDantzig, DualTextbookRatio),
        (Dv, BfrtScreened) => run!(DualDevex, DualBfrtScreenedRatio),
        (Dv, Bfrt) => run!(DualDevex, DualBfrtRatio),
        (Dv, Textbook) => run!(DualDevex, DualTextbookRatio),
    };
    routing.stamp(&mut sol);
    sol
}

impl SeatFns {
    fn per_pivot<T>(
        kind: SeatKind,
        raw: RawSeatSolve,
        solve: fn(&Lp, &Options) -> Solution,
    ) -> Self {
        SeatFns {
            kind,
            type_name: std::any::type_name::<T>(),
            solve,
            raw: Some(raw),
            scale: None,
            presolve: None,
        }
    }

    /// `T` as the dual pricer.
    #[must_use]
    pub fn dual_pricer<T: DualPricer + Strategy + 'static>() -> Self {
        fn raw<T: DualPricer + Strategy>(
            lp: &Lp,
            opts: &Options,
            basis: SparseLu,
            primal: PrimalRule,
        ) -> Solution {
            with_primal!(primal, |p| run_dual_pricer::<_, _, T>(lp, opts, basis, p))
        }
        Self::per_pivot::<T>(SeatKind::DualPricer, raw::<T>, |lp, opts| {
            pipeline_of(raw::<T>, lp, opts)
        })
    }

    /// `T` as the dual ratio test.
    #[must_use]
    pub fn dual_ratio_test<T: DualRatioTest + Strategy + 'static>() -> Self {
        fn raw<T: DualRatioTest + Strategy>(
            lp: &Lp,
            opts: &Options,
            basis: SparseLu,
            primal: PrimalRule,
        ) -> Solution {
            with_primal!(primal, |p| run_dual_ratio::<_, _, T>(lp, opts, basis, p))
        }
        Self::per_pivot::<T>(SeatKind::DualRatioTest, raw::<T>, |lp, opts| {
            pipeline_of(raw::<T>, lp, opts)
        })
    }

    /// `T` as the dual phase 1.
    #[must_use]
    pub fn dual_phase1<T: DualPhase1 + Strategy + 'static>() -> Self {
        fn raw<T: DualPhase1 + Strategy>(
            lp: &Lp,
            opts: &Options,
            basis: SparseLu,
            primal: PrimalRule,
        ) -> Solution {
            with_primal!(primal, |p| run_dual_phase1::<_, _, T>(lp, opts, basis, p))
        }
        Self::per_pivot::<T>(SeatKind::DualPhase1, raw::<T>, |lp, opts| {
            pipeline_of(raw::<T>, lp, opts)
        })
    }

    /// `T` as the basis factorization. The basis a caller hands the raw solve is not used.
    #[must_use]
    pub fn basis<T: Basis + Strategy + 'static>() -> Self {
        fn raw<T: Basis + Strategy>(
            lp: &Lp,
            opts: &Options,
            _basis: SparseLu,
            primal: PrimalRule,
        ) -> Solution {
            let basis = T::fresh(lp, opts);
            with_primal!(primal, |p| run_dual_erased(
                lp, opts, basis, p, Standard, Serial
            ))
        }
        Self::per_pivot::<T>(SeatKind::Basis, raw::<T>, |lp, opts| {
            pipeline_of(raw::<T>, lp, opts)
        })
    }

    /// `T` as the primal entering rule. The primal rule a caller hands the raw solve is not used.
    #[must_use]
    pub fn pricing<T: Pricing + Strategy + 'static>() -> Self {
        fn raw<T: Pricing + Strategy>(
            lp: &Lp,
            opts: &Options,
            basis: SparseLu,
            _primal: PrimalRule,
        ) -> Solution {
            run_dual_erased(lp, opts, basis, T::fresh(lp, opts), Standard, Serial)
        }
        Self::per_pivot::<T>(SeatKind::Pricing, raw::<T>, |lp, opts| {
            pipeline_of(raw::<T>, lp, opts)
        })
    }

    /// `T` as the primal ratio test.
    #[must_use]
    pub fn ratio_test<T: RatioTest + Strategy + 'static>() -> Self {
        fn raw<T: RatioTest + Strategy>(
            lp: &Lp,
            opts: &Options,
            basis: SparseLu,
            primal: PrimalRule,
        ) -> Solution {
            let ratio = T::fresh(lp, opts);
            with_primal!(primal, |p| run_dual_erased(
                lp, opts, basis, p, ratio, Serial
            ))
        }
        Self::per_pivot::<T>(SeatKind::RatioTest, raw::<T>, |lp, opts| {
            pipeline_of(raw::<T>, lp, opts)
        })
    }

    /// `T` as the per-pivot orchestrator.
    #[must_use]
    pub fn orchestrator<T: SolveOrchestrator + Strategy + 'static>() -> Self {
        fn raw<T: SolveOrchestrator + Strategy>(
            lp: &Lp,
            opts: &Options,
            basis: SparseLu,
            primal: PrimalRule,
        ) -> Solution {
            let orchestrator = T::fresh(lp, opts);
            with_primal!(primal, |p| run_dual_erased(
                lp,
                opts,
                basis,
                p,
                Standard,
                orchestrator
            ))
        }
        Self::per_pivot::<T>(SeatKind::Orchestrator, raw::<T>, |lp, opts| {
            pipeline_of(raw::<T>, lp, opts)
        })
    }

    /// `T` as the scaler, applied when [`Options::scale`] is set.
    #[must_use]
    pub fn scaler<T: Scaler + Strategy + 'static>() -> Self {
        fn scale<T: Scaler + Strategy>(
            lp: &Lp,
            opts: &Options,
            inner: &dyn Fn(&Lp) -> Solution,
        ) -> Solution {
            solve_scaled(lp, &T::fresh(lp, opts), inner)
        }
        SeatFns {
            kind: SeatKind::Scaler,
            type_name: std::any::type_name::<T>(),
            solve: |lp, opts| {
                solve_pipeline::<WithScaler<Carry, T>>(lp, opts, |model, use_opts| {
                    solve_with(model, use_opts, SparseLu::new(model.num_rows()))
                })
            },
            raw: None,
            scale: Some(scale::<T>),
            presolve: None,
        }
    }

    /// `T` as the presolver, run when [`Options::presolve`] resolves to on.
    #[must_use]
    pub fn presolver<T: Presolver + Strategy + 'static>() -> Self {
        fn presolve<T: Presolver + Strategy>(lp: &Lp, opts: &Options) -> PresolveResult {
            T::fresh(lp, opts).presolve(lp)
        }
        SeatFns {
            kind: SeatKind::Presolver,
            type_name: std::any::type_name::<T>(),
            solve: |lp, opts| {
                solve_pipeline::<WithPresolver<Carry, T>>(lp, opts, |model, use_opts| {
                    solve_with(model, use_opts, SparseLu::new(model.num_rows()))
                })
            },
            raw: None,
            scale: None,
            presolve: Some(presolve::<T>),
        }
    }
}
