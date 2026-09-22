//! **The seat gate** — a [`SeatFns`] runs the same solve the runtime facade runs when the type in
//! its seat is the one the facade's selectors name.
//!
//! Each seat constructor is given a shipped type, and every combination of the OTHER runtime
//! selectors is solved both ways: through the seat, and through [`solve`] with the selector that
//! names the same type. The two must agree bit for bit (the composition that ran, status, objective
//! bits, pivot and refactorization counts, the primal point's hash). The composition string names
//! every per-pivot type, so a seat function that wired a selector to the wrong arm, or dropped one,
//! fails on the combination that reaches it even on a model small enough that both arms pivot
//! alike.
//!
//! Non-vacuity: a seat holding a different type than the facade's (Dantzig against the carry's
//! steepest edge) must change the solve, so the comparison is not trivially met by ignoring the
//! seat.

use einheit_lp::basis::SparseLu;
use einheit_lp::mps::parse_mps;
use einheit_lp::simplex::{self, DualPhase1Mode, PrimalRule, SeatFns, SeatKind};
use einheit_lp::{
    BoundFlipPhase1, CostShiftPhase1, Dantzig, DefaultPresolve, Devex, DualBfrtRatio,
    DualBfrtScreenedRatio, DualDantzig, DualDevex, DualSteepestEdge, DualTextbookRatio,
    EdgeWeightMode, GeometricMean, Lp, Options, Serial, Solution, Standard, fnv1a_f64s,
};

fn fixture(name: &str) -> Lp {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    parse_mps(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn identity(s: &Solution) -> (&'static str, einheit_lp::Status, u64, u64, u64, u64) {
    (
        s.composition,
        s.status,
        s.objective.to_bits(),
        s.iters,
        s.refactorizes,
        fnv1a_f64s(&s.x),
    )
}

/// Every setting of the three dual selectors.
fn selector_grid() -> Vec<Options> {
    let mut out = Vec::new();
    for ew in [
        EdgeWeightMode::DualSteepestEdge,
        EdgeWeightMode::DualDantzig,
        EdgeWeightMode::DualDevex,
    ] {
        for (bound_flip, screen) in [(true, true), (true, false), (false, false)] {
            for ph in [DualPhase1Mode::BoundFlip, DualPhase1Mode::CostShift] {
                let mut o = Options {
                    edge_weight: ew,
                    dual_phase1: ph,
                    ..Options::default()
                };
                o.dual.ratio.bound_flip = bound_flip;
                o.dual.ratio.movability_screen = screen;
                out.push(o);
            }
        }
    }
    out
}

/// For every selector setting whose `pin` component names the seat's type, the seat's solve equals
/// the facade's.
fn agrees(seat: SeatFns, lp: &Lp, pinned: impl Fn(&Options) -> bool) {
    let mut checked = 0;
    for opts in selector_grid().into_iter().filter(|o| pinned(o)) {
        let via_seat = (seat.solve)(lp, &opts);
        let via_facade = simplex::solve(lp, &opts);
        assert_eq!(
            identity(&via_seat),
            identity(&via_facade),
            "{:?} disagrees with the facade under edge_weight {:?}, ratio {:?}, phase 1 {:?}",
            seat.kind,
            opts.edge_weight,
            (
                opts.dual.ratio.bound_flip,
                opts.dual.ratio.movability_screen
            ),
            opts.dual_phase1
        );
        checked += 1;
    }
    assert!(checked > 0, "no combination checked for {:?}", seat.kind);
}

#[test]
fn the_dual_seats_run_every_other_selector_like_the_facade() {
    let lp = fixture("adlittle.mps");
    agrees(SeatFns::dual_pricer::<DualSteepestEdge>(), &lp, |o| {
        o.edge_weight == EdgeWeightMode::DualSteepestEdge
    });
    agrees(SeatFns::dual_pricer::<DualDantzig>(), &lp, |o| {
        o.edge_weight == EdgeWeightMode::DualDantzig
    });
    agrees(SeatFns::dual_pricer::<DualDevex>(), &lp, |o| {
        o.edge_weight == EdgeWeightMode::DualDevex
    });
    agrees(
        SeatFns::dual_ratio_test::<DualBfrtScreenedRatio>(),
        &lp,
        |o| o.dual.ratio.bound_flip && o.dual.ratio.movability_screen,
    );
    agrees(SeatFns::dual_ratio_test::<DualBfrtRatio>(), &lp, |o| {
        o.dual.ratio.bound_flip && !o.dual.ratio.movability_screen
    });
    agrees(SeatFns::dual_ratio_test::<DualTextbookRatio>(), &lp, |o| {
        !o.dual.ratio.bound_flip
    });
    agrees(SeatFns::dual_phase1::<BoundFlipPhase1>(), &lp, |o| {
        o.dual_phase1 == DualPhase1Mode::BoundFlip
    });
    agrees(SeatFns::dual_phase1::<CostShiftPhase1>(), &lp, |o| {
        o.dual_phase1 == DualPhase1Mode::CostShift
    });
}

#[test]
fn the_other_seats_with_the_shipped_type_are_the_facade() {
    let lp = fixture("adlittle.mps");
    for seat in [
        SeatFns::basis::<SparseLu>(),
        SeatFns::ratio_test::<Standard>(),
        SeatFns::orchestrator::<Serial>(),
        SeatFns::scaler::<GeometricMean>(),
        SeatFns::presolver::<DefaultPresolve>(),
    ] {
        agrees(seat, &lp, |_| true);
    }
}

/// The primal pricing seat, raw: equal to the value ladder with the same pricer, and it ignores the
/// primal rule it is handed.
#[test]
fn the_pricing_seat_is_the_value_ladder() {
    let lp = fixture("afiro.mps");
    let opts = Options {
        driver: einheit_lp::Driver::Primal,
        presolve: einheit_lp::PresolveMode::Off,
        ..Options::default()
    };
    let raw = SeatFns::pricing::<Dantzig>().raw.unwrap();
    let seat = raw(&lp, &opts, SparseLu::new(lp.num_rows()), PrimalRule::Devex);
    let ladder = simplex::solve_with_pricing(&lp, &opts, SparseLu::new(lp.num_rows()), Dantzig);
    assert_eq!(identity(&seat), identity(&ladder));
    let devex = simplex::solve_with_pricing(&lp, &opts, SparseLu::new(lp.num_rows()), Devex::new());
    assert!(seat.composition.contains("Dantzig"));
    assert!(devex.composition.contains("Devex"));
}

/// A seat holding a different type than the facade's changes the solve and reports its type.
#[test]
fn a_different_type_in_the_seat_changes_the_solve() {
    let lp = fixture("25fv47.mps");
    let opts = Options::default();
    let seat = SeatFns::dual_pricer::<DualDantzig>();
    let via_seat = (seat.solve)(&lp, &opts);
    let carry = simplex::solve(&lp, &opts);
    assert_ne!(via_seat.iters, carry.iters);
    assert!(via_seat.composition.contains("DualDantzig"));
    assert!((via_seat.objective - carry.objective).abs() <= 1e-6 * carry.objective.abs().max(1.0));
    assert_eq!(seat.kind, SeatKind::DualPricer);
    assert!(seat.type_name.ends_with("DualDantzig"));
}
