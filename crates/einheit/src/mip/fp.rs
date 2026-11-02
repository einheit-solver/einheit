//! Feasibility pump — the no-incumbent breaker.
//!
//! The classic Fischetti–Glover–Lodi objective-feasibility pump, root-level v1: alternate between
//! an **LP-feasible** point `x*` (a vertex of the relaxation) and an **integral** point `x̃`
//! (the rounding of `x*`), pulling them together by re-solving the LP with a *distance* objective
//! toward `x̃`. It terminates when the two coincide — an integer point INSIDE the polytope — or
//! when the pump/time budget runs out. It exists for exactly the failure mode the 2%-gap standing
//! measured: on `enlight_hard`/`binkar10_1` the search finishes its whole budget with **no
//! incumbent at all**, so the cutoff stays `+inf` and the tree runs un-pruned. One verified
//! incumbent — however mediocre — turns the prune rule on.
//!
//! Shape notes (v1, deliberate):
//! * **Root-only, default off** (the driver fires it once after the root LP when no incumbent
//!   exists). Periodic in-tree re-fires are a possible follow-up.
//! * The distance objective is the standard cheap linearization: an integer variable rounded to
//!   its **lower** bound gets coefficient `+1`, to its **upper** bound `-1`, to an **interior**
//!   integer value `0` (exact for binaries — the workhorse case; interior general integers simply
//!   don't pull, which costs pump strength, never correctness). It is **blended with the true
//!   objective** (the objective FP, `ALPHA_0`/`ALPHA_DECAY`) so the first feasible point
//!   found is a *good* one — an incumbent far above the optimum barely prunes.
//! * Every candidate goes through [`incumbent::verify`] on the model the search runs on, and the
//!   driver carries it to the original model (postsolved and verified again when that model is
//!   presolved); a heuristic can propose, never install. A `None` from verify here is a failed *candidate*, not a
//!   correctness alarm (unlike a node LP that CLAIMED integrality).
//! * **Deterministic**: cycle-breaking flips use a fixed-seed xorshift, no wall-clock anywhere
//!   (the reproducibility bar — same binary, same instance, same pump trajectory).
//! * The pump LPs are **cold `solve` calls on a clone with a swapped objective** — presolve OFF
//!   and dual simplex, matching the v1 node-LP contract. Warm-starting successive pump LPs from
//!   the previous pump basis is an obvious follow-up once this earns its place.
// * **Root-only, default-off** (the lever-promotion protocol; the driver fires it once after the
//   root LP when no incumbent exists). Periodic in-tree re-fires are a measured follow-up.

use crate::lp::{
    Driver, Lp, Options as LpOptions, PresolveMode, Sense, Status as LpStatus, solve as lp_solve,
};
use crate::mip::incumbent::{self, Incumbent};

/// Budget knobs, compiled constants first (tuning is measurement-pulled).
const MAX_PUMPS: usize = 60;
/// How many consecutive repeats of `x̃` count as a cycle (1 = immediate repeat).
const CYCLE_HISTORY: usize = 3;
/// Fixed RNG seed — determinism over wall-clock, always.
const SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// Objective-FP blend (Achterberg–Berthold): the pump objective is
/// `(1−α)·Δ(x, x̃)/‖Δ‖ + α·c_key/‖c‖`, with `α` decaying geometrically per pump. Early pumps
/// chase good-OBJECTIVE regions, late pumps chase pure feasibility — the fix for the plain
/// pump's measured weakness (its first feasible point on binkar10_1 was 31% off the optimum:
/// an incumbent too weak to prune with or to pass the 2% standing band).
const ALPHA_0: f64 = 1.0;
const ALPHA_DECAY: f64 = 0.9;

/// Outcome counters the driver reports under `--stats` (non-vacuity observables).
#[derive(Debug, Default, Clone, Copy)]
pub struct FpStats {
    /// Pump LP re-solves actually performed.
    pub pumps: u64,
    /// 1 if the pump produced a verified incumbent.
    pub found: u64,
}

/// Tiny deterministic xorshift64* — no dependency, no wall-clock.
struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// Run the pump from the root LP point. Returns a **verified** incumbent or `None`.
///
/// `remaining` is the solve's remaining wall budget in seconds (`None` = unlimited); the pump
/// hands it to every inner LP and re-checks it between pumps — the global time limit always wins.
pub fn feasibility_pump(
    lp: &Lp,
    root_x: &[f64],
    int_tol: f64,
    feas_tol: f64,
    remaining: impl Fn() -> Option<f64>,
    stats: &mut FpStats,
) -> Option<Incumbent> {
    let ints: Vec<usize> = (0..lp.num_cols()).filter(|&j| lp.is_integer(j)).collect();
    if ints.is_empty() {
        return None;
    }

    // The pump's own LP: the original feasible region with a swapped (distance) objective.
    let mut pump_lp = lp.clone();
    pump_lp.sense = Sense::Minimize;
    pump_lp.obj_offset = 0.0;
    pump_lp.obj = vec![0.0; lp.num_cols()];

    let lp_opts = LpOptions {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..LpOptions::default()
    };

    // Key-space objective direction (+c for Minimize, −c for Maximize) and its 2-norm, for the
    // objective-FP blend. A zero objective (pure feasibility model) degrades to the plain pump.
    let dir = match lp.sense {
        Sense::Minimize => 1.0,
        Sense::Maximize => -1.0,
    };
    let c_norm = lp.obj.iter().map(|c| c * c).sum::<f64>().sqrt();
    let mut alpha = if c_norm > 0.0 { ALPHA_0 } else { 0.0 };

    let mut rng = XorShift(SEED);
    let mut x_star: Vec<f64> = root_x.to_vec();
    let mut history: Vec<u64> = Vec::with_capacity(CYCLE_HISTORY);

    for _ in 0..MAX_PUMPS {
        if remaining().is_some_and(|r| r <= 0.0) {
            return None;
        }

        // Integral side: round the integer coords of x* (clamped to their finite bounds).
        let mut x_round = x_star.clone();
        for &j in &ints {
            x_round[j] = x_round[j].round().clamp(lp.col_lower[j], lp.col_upper[j]);
        }
        // The rounded point itself is a free candidate — usually row-infeasible, but O(nnz) to
        // check and occasionally an instant win (verify snaps + re-checks everything).
        if let Some(inc) = incumbent::verify(lp, &x_round, int_tol, feas_tol) {
            stats.found = 1;
            return Some(inc);
        }

        // Cycle break: if this x̃ was seen recently, flip the most-fractional integer coords.
        let h = hash_rounded(&x_round, &ints);
        if history.contains(&h) {
            flip_most_fractional(&mut x_round, &x_star, &ints, lp, &mut rng);
        }
        if history.len() == CYCLE_HISTORY {
            history.remove(0);
        }
        history.push(hash_rounded(&x_round, &ints));

        // Distance coefficients toward x̃: +1 at lower, -1 at upper, 0 interior (binary-exact).
        let mut dist_nnz = 0usize;
        for &j in &ints {
            pump_lp.obj[j] = if x_round[j] <= lp.col_lower[j] + int_tol {
                dist_nnz += 1;
                1.0
            } else if x_round[j] >= lp.col_upper[j] - int_tol {
                dist_nnz += 1;
                -1.0
            } else {
                0.0
            };
        }
        // Objective-FP blend: (1−α)·Δ/‖Δ‖ + α·c_key/‖c‖ over ALL columns (continuous columns
        // carry only the objective term). α decays per pump — feasibility wins in the end.
        if alpha > 0.0 {
            let d_norm = (dist_nnz.max(1) as f64).sqrt();
            let (wa, wb) = ((1.0 - alpha) / d_norm, alpha * dir / c_norm);
            for j in 0..lp.num_cols() {
                let d = if lp.is_integer(j) {
                    pump_lp.obj[j]
                } else {
                    0.0
                };
                pump_lp.obj[j] = wa * d + wb * lp.obj[j];
            }
            alpha *= ALPHA_DECAY;
        }
        let mut o = lp_opts.clone();
        o.time_limit = remaining().map(|r| r.max(0.0));
        let sol = lp_solve(&pump_lp, &o);
        stats.pumps += 1;
        if sol.status != LpStatus::Optimal {
            return None; // time/iteration budget inside the pump LP — stop honestly
        }
        x_star = sol.x;

        // LP-feasible side integral? Then x* is an integer point of the polytope — done.
        if ints
            .iter()
            .all(|&j| (x_star[j] - x_star[j].round()).abs() <= int_tol)
            && let Some(inc) = incumbent::verify(lp, &x_star, int_tol, feas_tol)
        {
            stats.found = 1;
            return Some(inc);
        }
    }
    None
}

/// Order-independent hash of the rounded integer coords (cycle detection).
fn hash_rounded(x: &[f64], ints: &[usize]) -> u64 {
    // FNV-1a over the integer coords' bit patterns — position-mixed, deterministic.
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &j in ints {
        h ^= (j as u64).wrapping_mul(0x100_0000_01B3);
        h = h.wrapping_mul(0x100_0000_01B3);
        h ^= x[j].to_bits();
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h
}

/// Classic perturbation: flip the T most-fractional integer coords of x̃ away from their
/// rounding, T drawn from [n/20, n/5] (at least 1), deterministic RNG.
fn flip_most_fractional(
    x_round: &mut [f64],
    x_star: &[f64],
    ints: &[usize],
    lp: &Lp,
    rng: &mut XorShift,
) {
    let mut frac: Vec<(f64, usize)> = ints
        .iter()
        .map(|&j| ((x_star[j] - x_star[j].round()).abs(), j))
        .collect();
    frac.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let n = ints.len();
    let lo = (n / 20).max(1);
    let hi = (n / 5).max(lo + 1);
    let t = lo + (rng.next() as usize) % (hi - lo);
    for &(_, j) in frac.iter().take(t) {
        // Flip toward the other side of the fractional value, staying inside the bounds.
        let other = if x_round[j] > x_star[j] {
            x_round[j] - 1.0
        } else {
            x_round[j] + 1.0
        };
        x_round[j] = other.clamp(lp.col_lower[j], lp.col_upper[j]);
    }
}
