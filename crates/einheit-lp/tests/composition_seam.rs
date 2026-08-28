//! **The composition seam is open** — the acceptance gate for the typed composition path.
//!
//! ADR 0002 (Pluggable strategies) promises that an outside user can supply a strategy of their
//! own. Before the composition path, four of the nine seam traits were exported but unreachable:
//! nothing public accepted a `SolveOrchestrator`, `DualPricer`, `DualRatioTest` or `DualPhase1`.
//! This file is the proof that every seat is now reachable from outside the crate, and that the
//! forwarding adapters forward exactly what they claim.
//!
//! - A dual pricer declared **in this file** — a type the crate has never heard of — takes the
//!   carry's dual-pricer seat and solves afiro to its published optimum. If that stops compiling,
//!   the seam has closed again.
//! - Each adapter overrides its own seat and forwards the other eight, pinned by `TypeId` across all
//!   nine adapters, and pinned at runtime on the reported composition.
//! - `solve_as::<Carry>` under default options runs the same monomorphization as `solve` and
//!   produces bit-identical behaviour; the composition path is a second door to the same room.
//! - The runtime identity selectors are inert on the composition path, as documented.
//!
//! Self-contained: afiro is a committed in-crate fixture.

mod common;

use std::any::TypeId;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, fixture};
use einheit_lp::basis::DenseInverse;
use einheit_lp::dual_phase1::CostShiftPhase1;
use einheit_lp::dual_pricing::{DualDantzig, DualPricer};
use einheit_lp::dual_ratio_test::DualTextbookRatio;
use einheit_lp::model::Lp;
use einheit_lp::mps::parse_mps;
use einheit_lp::orchestrator::{Serial, SolveOrchestrator};
use einheit_lp::presolve::IdentityPresolve;
use einheit_lp::pricing::Dantzig;
use einheit_lp::ratio_test::Harris;
use einheit_lp::scaling::{Scaler, Scaling};
use einheit_lp::simplex::{
    Carry, Composition, EdgeWeightMode, Options, Strategy, WithBasis, WithDualPhase1,
    WithDualPricer, WithDualRatioTest, WithOrchestrator, WithPresolver, WithPricing, WithRatioTest,
    WithScaler, carry_composition, compose, solve, solve_as,
};
use einheit_lp::solution::Status;

/// afiro's published optimum.
const AFIRO_OPT: f64 = -464.753_142_857_142_9;

fn afiro() -> Lp {
    parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse")
}

// ---------------------------------------------------------------------------------------------
// (a) A strategy the crate does not ship takes a seat.
// ---------------------------------------------------------------------------------------------

/// A dual pricer declared here, outside the crate: the plain most-infeasible-row rule, carrying no
/// edge weights. The crate ships a type with the same consts (`DualDantzig`), but this one is
/// *ours* — the point is that the seam accepts a type it has never seen.
struct LocalMostInfeasible;

impl DualPricer for LocalMostInfeasible {
    type Config = ();
    const USES_EDGE_WEIGHTS: bool = false;
    const USES_STEEPEST_EDGE: bool = false;
    const USES_DEVEX: bool = false;
}

impl Strategy for LocalMostInfeasible {
    fn fresh(_lp: &Lp, _opts: &Options) -> Self {
        Self
    }
}

/// The carry with our own dual pricer in the seat.
type LocalPricerRun = WithDualPricer<Carry, LocalMostInfeasible>;

/// **The seam is open.** A dual pricer local to this file, composed against `Carry`, solves afiro
/// to its known optimum — and the solve reports that it ran *our* type.
#[test]
fn a_dual_pricer_local_to_this_file_solves_afiro_through_the_carry() {
    let lp = afiro();
    let sol = solve_as::<LocalPricerRun>(&lp, &Options::default());
    assert_eq!(
        sol.status,
        Status::Optimal,
        "afiro must solve to optimality"
    );
    assert_close(sol.objective, AFIRO_OPT, OPT_TOL, "afiro objective");
    assert_feasible_and_consistent(&lp, &sol);
    assert!(
        sol.composition.contains("LocalMostInfeasible"),
        "the solve did not run the local pricer: {}",
        sol.composition
    );
    assert_eq!(
        sol.composition,
        LocalPricerRun::name(),
        "the executed composition must be the one the type names"
    );
    assert_ne!(sol.composition, carry_composition());
}

/// A local orchestrator, too — the seat the structural-approach seam opened for parallel
/// approaches, and the one with the least surface: the trait's methods are all provided, so a
/// pass-through is the empty impl.
struct LocalSerial;

impl SolveOrchestrator for LocalSerial {}

impl Strategy for LocalSerial {
    fn fresh(_lp: &Lp, _opts: &Options) -> Self {
        Self
    }
}

/// A local scaler that always declines, so a solve through it must report no scaling.
struct NeverScale;

impl Scaler for NeverScale {
    fn compute(&self, lp: &Lp) -> Scaling {
        Scaling::identity(lp.num_rows(), lp.num_cols())
    }
}

impl Strategy for NeverScale {
    fn fresh(_lp: &Lp, _opts: &Options) -> Self {
        Self
    }
}

/// The previously unreachable seats — orchestrator, dual ratio test, dual phase 1 — and the
/// pipeline seats all accept a type from outside the crate, in one nest.
#[test]
fn every_formerly_unreachable_seat_accepts_a_local_type() {
    type Run = compose!(
        Carry,
        orchestrator = LocalSerial,
        dual_pricer = LocalMostInfeasible,
        dual_ratio_test = DualTextbookRatio,
        dual_phase1 = CostShiftPhase1,
        scaler = NeverScale
    );
    let lp = afiro();
    let sol = solve_as::<Run>(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, AFIRO_OPT, OPT_TOL, "afiro objective");
    assert_eq!(sol.composition, Run::name());
    for expected in [
        "LocalSerial",
        "LocalMostInfeasible",
        "DualTextbookRatio",
        "CostShiftPhase1",
    ] {
        assert!(
            sol.composition.contains(expected),
            "`{expected}` is not in the executed composition: {}",
            sol.composition
        );
    }
    assert!(
        !sol.scaling_applied,
        "the declining scaler took the seat, so scaling cannot have fired"
    );
}

// ---------------------------------------------------------------------------------------------
// (b) Each adapter overrides its own seat and forwards the other eight.
// ---------------------------------------------------------------------------------------------

/// The nine seats of a composition as `TypeId`s, in a fixed order, so two compositions can be
/// compared seat by seat.
fn seats<C: Composition>() -> [(&'static str, TypeId); 9]
where
    C::Basis: 'static,
    C::Pricing: 'static,
    C::RatioTest: 'static,
    C::Orchestrator: 'static,
    C::DualPricer: 'static,
    C::DualRatioTest: 'static,
    C::DualPhase1: 'static,
    C::Scaler: 'static,
    C::Presolver: 'static,
{
    [
        ("Basis", TypeId::of::<C::Basis>()),
        ("Pricing", TypeId::of::<C::Pricing>()),
        ("RatioTest", TypeId::of::<C::RatioTest>()),
        ("Orchestrator", TypeId::of::<C::Orchestrator>()),
        ("DualPricer", TypeId::of::<C::DualPricer>()),
        ("DualRatioTest", TypeId::of::<C::DualRatioTest>()),
        ("DualPhase1", TypeId::of::<C::DualPhase1>()),
        ("Scaler", TypeId::of::<C::Scaler>()),
        ("Presolver", TypeId::of::<C::Presolver>()),
    ]
}

/// Assert that `overridden` differs from the carry in exactly the seat named `seat`, which holds
/// `T`, and matches the carry in the other eight.
#[track_caller]
fn assert_overrides_exactly(overridden: [(&str, TypeId); 9], seat: &str, expected: TypeId) {
    let carry = seats::<Carry>();
    let mut moved = 0;
    for ((name, got), (_, base)) in overridden.iter().zip(carry.iter()) {
        if *name == seat {
            assert_eq!(
                *got, expected,
                "the `{seat}` seat did not take the override"
            );
            assert_ne!(
                *got, *base,
                "the override for `{seat}` must differ from the carry's for this pin to bite"
            );
            moved += 1;
        } else {
            assert_eq!(
                *got, *base,
                "adapter for `{seat}` moved the `{name}` seat off the carry"
            );
        }
    }
    assert_eq!(moved, 1, "exactly one seat must move");
}

/// **The forwarding pin.** All nine adapters, each against `Carry`: one seat moves, eight forward.
#[test]
fn each_adapter_overrides_one_seat_and_forwards_the_other_eight() {
    assert_overrides_exactly(
        seats::<WithBasis<Carry, DenseInverse>>(),
        "Basis",
        TypeId::of::<DenseInverse>(),
    );
    assert_overrides_exactly(
        seats::<WithPricing<Carry, Dantzig>>(),
        "Pricing",
        TypeId::of::<Dantzig>(),
    );
    assert_overrides_exactly(
        seats::<WithRatioTest<Carry, Harris>>(),
        "RatioTest",
        TypeId::of::<Harris>(),
    );
    assert_overrides_exactly(
        seats::<WithOrchestrator<Carry, LocalSerial>>(),
        "Orchestrator",
        TypeId::of::<LocalSerial>(),
    );
    assert_overrides_exactly(
        seats::<WithDualPricer<Carry, DualDantzig>>(),
        "DualPricer",
        TypeId::of::<DualDantzig>(),
    );
    assert_overrides_exactly(
        seats::<WithDualRatioTest<Carry, DualTextbookRatio>>(),
        "DualRatioTest",
        TypeId::of::<DualTextbookRatio>(),
    );
    assert_overrides_exactly(
        seats::<WithDualPhase1<Carry, CostShiftPhase1>>(),
        "DualPhase1",
        TypeId::of::<CostShiftPhase1>(),
    );
    assert_overrides_exactly(
        seats::<WithScaler<Carry, NeverScale>>(),
        "Scaler",
        TypeId::of::<NeverScale>(),
    );
    assert_overrides_exactly(
        seats::<WithPresolver<Carry, IdentityPresolve>>(),
        "Presolver",
        TypeId::of::<IdentityPresolve>(),
    );
}

/// The same pin at runtime: overriding one per-pivot seat moves the *reported* composition off the
/// carry's by exactly that seat's name, and the solve still reaches the optimum. The `TypeId` pin
/// above cannot be vacuous, but it also cannot prove the solve *ran* the composition — this can.
#[test]
fn a_one_seat_override_runs_the_carry_in_the_other_seats() {
    type Run = WithRatioTest<Carry, Harris>;
    let lp = afiro();
    let sol = solve_as::<Run>(&lp, &Options::default());
    assert_eq!(sol.status, Status::Optimal);
    assert_close(sol.objective, AFIRO_OPT, OPT_TOL, "afiro objective");
    assert_eq!(sol.composition, Run::name());
    // The reported string is the carry's with `Standard` replaced by `Harris` and nothing else.
    let expected = carry_composition().replacen("Standard", "Harris", 1);
    assert_eq!(
        sol.composition, expected,
        "more than the ratio-test seat moved off the carry"
    );
}

/// Nesting adapters composes: each layer overrides its own seat on top of the layer below.
#[test]
fn nested_adapters_compose() {
    type Run = WithDualPhase1<
        WithDualPricer<WithBasis<Carry, DenseInverse>, DualDantzig>,
        CostShiftPhase1,
    >;
    let got = seats::<Run>();
    let carry = seats::<Carry>();
    assert_eq!(got[0].1, TypeId::of::<DenseInverse>());
    assert_eq!(got[4].1, TypeId::of::<DualDantzig>());
    assert_eq!(got[6].1, TypeId::of::<CostShiftPhase1>());
    for i in [1, 2, 3, 5, 7, 8] {
        assert_eq!(got[i].1, carry[i].1, "seat `{}` moved", carry[i].0);
    }
    // And `compose!` spells the same nest.
    type Sugar = compose!(
        Carry,
        basis = DenseInverse,
        dual_pricer = DualDantzig,
        dual_phase1 = CostShiftPhase1
    );
    assert_eq!(seats::<Sugar>().map(|(_, t)| t), got.map(|(_, t)| t));
    assert_eq!(Sugar::name(), Run::name());
}

// ---------------------------------------------------------------------------------------------
// The carry through both doors.
// ---------------------------------------------------------------------------------------------

/// `Carry` names the shipped composition — it *is* what `carry_composition` reports and what a
/// default `solve` runs.
#[test]
fn carry_names_the_shipped_composition() {
    assert_eq!(Carry::name(), carry_composition());
    let sol = solve(&afiro(), &Options::default());
    assert_eq!(sol.composition, Carry::name());
    assert_eq!(
        TypeId::of::<<Carry as Composition>::Orchestrator>(),
        TypeId::of::<Serial>()
    );
}

/// `solve_as::<Carry>` and `solve` under default options are the same solve, to the bit: same
/// status, same objective bits, same iteration and refactorization counts, same vertex, same
/// reported composition. The composition path adds a door, not a behaviour.
#[test]
fn solve_as_carry_is_bitwise_the_facade_solve() {
    let lp = afiro();
    let opts = Options::default();
    let facade = solve(&lp, &opts);
    let composed = solve_as::<Carry>(&lp, &opts);
    assert_eq!(composed.status, facade.status);
    assert_eq!(composed.objective.to_bits(), facade.objective.to_bits());
    assert_eq!(composed.iters, facade.iters);
    assert_eq!(composed.refactorizes, facade.refactorizes);
    assert_eq!(composed.composition, facade.composition);
    assert_eq!(composed.scaling_applied, facade.scaling_applied);
    assert_eq!(composed.x.len(), facade.x.len());
    for (a, b) in composed.x.iter().zip(&facade.x) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "the vertex differs between the two doors"
        );
    }
}

/// On the composition path the runtime identity selectors are inert: the type has already answered
/// them. A `Carry` solve under a Dantzig selector still runs — and reports — the carry.
#[test]
fn runtime_identity_selectors_are_inert_on_the_composition_path() {
    let opts = Options {
        edge_weight: EdgeWeightMode::DualDantzig,
        ..Options::default()
    };
    let composed = solve_as::<Carry>(&afiro(), &opts);
    assert_eq!(composed.status, Status::Optimal);
    assert_eq!(composed.composition, carry_composition());
    // …whereas the facade honours the same selector — the two doors are different by design.
    let facade = solve(&afiro(), &opts);
    assert_ne!(facade.composition, carry_composition());
}
