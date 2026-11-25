//! **The primal simplex widens its basic bounds at phase-2 entry** (`Options::primal_perturb_at_entry`,
//! `lp.simplex.method.primal.perturb_at_entry`). The widening and its restore are the ones phase 2
//! already runs after a degenerate stall; this setting runs the widening before the first pivot.
//!
//! * **Same optimum** — on the roster, with and without the setting, under the primal driver.
//! * **Non-vacuity** — the setting's arm reports a widening (`primal_stall_perturbations`).
//! * **Once per call** — the stall check does not widen again over bounds already widened, which
//!   would record the widened bounds as the true ones; the point returned sits inside the true
//!   boxes.

use crate::common;

use common::fixture;
use einheit::lp::simplex::{Driver, Options, PresolveMode, solve};
use einheit::lp::solution::Status;
use einheit::mps::parse_mps;

const OPT_TOL: f64 = 1e-6;
const FEAS_TOL: f64 = 1e-6;

fn primal(at_entry: bool) -> Options {
    Options {
        driver: Driver::Primal,
        presolve: PresolveMode::Off,
        primal_perturb_at_entry: at_entry,
        ..Options::default()
    }
}

#[test]
fn widening_at_entry_reaches_the_same_optimum_inside_the_true_boxes() {
    for name in [
        "afiro.mps",
        "adlittle.mps",
        "maximize.mps",
        "node-lp-root-sct2.mps",
    ] {
        let lp = parse_mps(&fixture(name)).expect("parses");
        let off = solve(&lp, &primal(false));
        let on = solve(&lp, &primal(true));
        assert_eq!(off.status, Status::Optimal, "{name}: off");
        assert_eq!(on.status, Status::Optimal, "{name}: on");
        assert!(
            (off.objective - on.objective).abs() <= OPT_TOL * (1.0 + off.objective.abs()),
            "{name}: same optimum: off={} on={}",
            off.objective,
            on.objective
        );
        assert!(
            on.primal_stall_perturbations >= 1,
            "{name}: the setting must widen the bounds for this gate to read it"
        );
        for (j, &x) in on.x.iter().enumerate() {
            let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
            assert!(
                x >= lo - FEAS_TOL * (1.0 + lo.abs()) && x <= hi + FEAS_TOL * (1.0 + hi.abs()),
                "{name}: x[{j}] = {x} outside its true box [{lo}, {hi}]"
            );
        }
    }
}
