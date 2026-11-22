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
//! * [`PumpVariant`] picks how the distance objective is built. Beside the classic one above, the
//!   pump offers the three losses of the differentiable feasibility pump (Cacciola, Forel,
//!   Frangioni & Lodi, IPCO 2025). That paper reads the pump as gradient descent on the LP's cost
//!   vector `θ`, with minus the identity as the Jacobian of the LP's argmin: the classic pump is
//!   the step `θ ← (1 − ηγ)θ + η∇f(x*)` with `ηγ = 1` and the integrality loss
//!   `f = Σ min(x, 1 − x)`. The descent losses keep `θ` from pump to pump and step on the squared
//!   integrality loss, on the rounded point's normalized row violations through a Gaussian soft
//!   rounding, or on both, with the paper's step size `η` and regularization `γ`. They start from
//!   the classic distance, so the first pump LP is the classic one, and a cycle flip turns `θ`
//!   on the flipped coordinates toward their flipped rounding, the paper's counterpart of
//!   flipping `x̃`.
//! * Two more named pumps are variants beside them. The reweighted pump of De Santis, Lucidi &
//!   Rinaldi (SIAM J. Optim. 2013) weights each column's distance by the slope of a concave
//!   integrality merit at the LP point, here their exponential one. The penalty pump of Geißler,
//!   Morsi, Schewe & Schmidt (SIAM J. Optim. 2017) replaces the random flips by penalty weights
//!   on rounding each column down and up: the rounding takes the cheaper side, the distance pulls
//!   by the weight, and at a cycle the weight of the side each still-fractional column was rounded
//!   to grows, additively or tenfold, with the objective weight decaying only then.
//! * [`PumpRounding`] picks how `x̃` is rounded. Beside rounding each column to nearest, the pump
//!   offers the propagation rounding of Fischetti & Salvagnin's feasibility pump 2.0 (Math. Prog.
//!   Comp. 2009): the integer columns are taken binaries first and then by increasing
//!   fractionality, each is fixed at its LP value rounded into the domain the earlier fixings left
//!   it, and the fixing is propagated over the rows before the next column is taken. From the
//!   tenth pump on, a tenth of the order is swapped at random each round, against cycling. Where a
//!   propagation proves the box empty, the remaining columns are rounded to nearest within their
//!   model bounds; the paper instead keeps propagating with the failed rows ignored. The penalty
//!   pump rounds by its weights and ignores this choice.
// * **Root-only, default-off** (the lever-promotion protocol; the driver fires it once after the
//   root LP when no incumbent exists). Periodic in-tree re-fires are a measured follow-up.

use crate::lp::{
    Driver, Model, Options as LpOptions, PresolveMode, Sense, Status as LpStatus, solve as lp_solve,
};
use crate::mip::fixprop::{PASSES_PER_FIX, WORK_FLOOR};
use crate::mip::incumbent::{self, Incumbent};
use crate::mip::propagate::{Propagator, RowView, Tolerances};

/// The pump budget, in pump LPs: the default of a pump's `rounds` setting
/// ([`PumpConfig::rounds`]).
pub const MAX_PUMPS: usize = 60;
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

/// The descent losses' soft rounding: `x̃` is perturbed by `ε·Z`, `Z` standard Gaussian, so the
/// rounding's derivative is the Gaussian density `φ((0.5 − frac(x)) / ε) / ε`. The paper's value.
const SOFT_ROUNDING_EPS: f64 = 0.15;
/// A row counts as violated by the rounded point when its normalized violation exceeds this. The
/// paper's value; it only keeps rounding noise out of the loss.
const VIOLATION_EPS: f64 = 1e-8;
/// The slope parameter `α` of the reweighted pump's exponential merit `1 − exp(−α·d)`, `d` the
/// distance to the nearer integer. The paper's value.
const EXP_ALPHA: f64 = 0.5;

/// Which pump runs: how it builds each pump LP's distance objective, and for the penalty pump
/// also how it rounds and how it leaves a cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PumpVariant {
    /// The classic distance toward `x̃`: `+1` at a lower bound, `-1` at an upper bound, `0` for
    /// an interior integer value.
    #[default]
    Classic,
    /// DP2: a descent step on the squared integrality loss `Σ min(x, 1 − x)²` of the LP point.
    Dp2,
    /// DP3: a descent step on the rounded point's row violations only.
    Dp3,
    /// DP4: a descent step on both losses.
    Dp4,
    /// The reweighted pump: the classic distance weighted per column by the slope
    /// `α·exp(−α·d)` of the exponential integrality merit at the LP point.
    Exp,
    /// The penalty pump with additive weight growth, `μ ← μ + 1`.
    PenaltyAdd,
    /// The penalty pump with multiplicative weight growth, `μ ← 10μ`.
    PenaltyMul,
}

impl PumpVariant {
    /// The variants' short names, in declaration order.
    pub const NAMES: [&'static str; 7] = [
        "classic",
        "dp2",
        "dp3",
        "dp4",
        "exp",
        "penalty-add",
        "penalty-mul",
    ];

    const ALL: [Self; 7] = [
        Self::Classic,
        Self::Dp2,
        Self::Dp3,
        Self::Dp4,
        Self::Exp,
        Self::PenaltyAdd,
        Self::PenaltyMul,
    ];

    /// The variant's short name.
    #[must_use]
    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }

    /// The variant a short name names, or `None` for a name that is not one.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.name() == name)
    }

    /// The pumps' names as components of `mip.heuristics`, in declaration order: `pump` for the
    /// classic one, `pump_<name>` for the others.
    pub const ITEMS: [&'static str; 7] = [
        "pump",
        "pump_dp2",
        "pump_dp3",
        "pump_dp4",
        "pump_exp",
        "pump_penalty_add",
        "pump_penalty_mul",
    ];

    /// The variant's name as a component of `mip.heuristics`.
    #[must_use]
    pub fn item(self) -> &'static str {
        Self::ITEMS[self as usize]
    }

    /// The rounding a pump of this variant uses when its `rounding` setting is not given: the
    /// propagation rounding for the classic pump, which makes it Fischetti & Salvagnin's
    /// feasibility pump 2.0, and rounding to nearest for the others, as their papers ran them.
    #[must_use]
    pub fn default_rounding(self) -> PumpRounding {
        match self {
            Self::Classic => PumpRounding::Propagate,
            _ => PumpRounding::Nearest,
        }
    }

    /// The variant a pump's name as a component of `mip.heuristics` names, or `None` for a name
    /// that is no pump.
    #[must_use]
    pub fn from_item(item: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.item() == item)
    }

    /// The descent step's weights, or `None` for a pump that does not descend. The paper's best
    /// values from its grid search on 125 MIPLIB 2017 models (its table of methods).
    fn descent(self) -> Option<Descent> {
        let (eta, gamma, beta, lambda) = match self {
            Self::Dp2 => (0.8, 0.1, 1.0, 0.0),
            Self::Dp3 => (0.3, 1.0, 0.0, 1.0),
            Self::Dp4 => (0.6, 0.1, 10.0, 1e-3),
            _ => return None,
        };
        Some(Descent {
            eta,
            gamma,
            beta,
            lambda,
        })
    }

    /// The penalty pump's weight growth, or `None` for a pump that flips.
    fn penalty(self) -> Option<fn(f64) -> f64> {
        match self {
            Self::PenaltyAdd => Some(|mu| mu + 1.0),
            Self::PenaltyMul => Some(|mu| 10.0 * mu),
            _ => None,
        }
    }
}

/// How the pump rounds the LP point to `x̃`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PumpRounding {
    /// Each integer column to its nearest integer within its bounds.
    #[default]
    Nearest,
    /// The feasibility pump 2.0's rounding: column by column, each fixing propagated before the
    /// next column is rounded into the domain it left.
    Propagate,
}

impl PumpRounding {
    /// The names a pump's `rounding` setting takes, in declaration order.
    pub const NAMES: [&'static str; 2] = ["nearest", "propagate"];

    /// The setting's name for this rounding.
    #[must_use]
    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }

    /// The rounding a setting names, or `None` for a name that is not one.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Nearest, Self::Propagate]
            .into_iter()
            .find(|r| r.name() == name)
    }
}

/// One pump of the search: which pump, how it rounds, and its budget in pump LPs. Each pump switched
/// on with `mip.heuristics.<pump>.enabled` is one, with its `rounding` and `rounds` settings beside
/// its switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PumpConfig {
    /// Which pump runs.
    pub variant: PumpVariant,
    /// How it rounds the LP point.
    pub rounding: PumpRounding,
    /// The most pump LPs it solves.
    pub rounds: usize,
}

impl PumpConfig {
    /// The pump `variant` with its default rounding ([`PumpVariant::default_rounding`]) and the
    /// default budget.
    #[must_use]
    pub fn of(variant: PumpVariant) -> Self {
        PumpConfig {
            variant,
            rounding: variant.default_rounding(),
            rounds: MAX_PUMPS,
        }
    }
}

impl Default for PumpConfig {
    /// The classic pump, with the propagation rounding.
    fn default() -> Self {
        PumpConfig::of(PumpVariant::Classic)
    }
}

impl PumpConfig {
    /// The pump that runs by default: the differentiable pump's dp4 loss, rounding to nearest.
    #[must_use]
    pub fn shipped() -> Self {
        PumpConfig::of(PumpVariant::Dp4)
    }
}

/// The propagation rounding starts swapping its order at random from this pump on, the paper's
/// "after the 10th iteration".
const PROPAGATE_SWAP_FROM: usize = 10;

/// The propagation rounding's state for one pump: the propagator over the model's rows, the
/// undo mark of the propagated root box every rounding starts from, the column order, and the
/// work budget of one propagation.
struct PropagateRounding<'r> {
    prop: Propagator<'r>,
    root: usize,
    order: Vec<usize>,
    work: u64,
    tol: Tolerances,
}

impl<'r> PropagateRounding<'r> {
    /// `None` when the model's root box propagates empty: then no rounding can be feasible, and
    /// the pump rounds to nearest.
    fn new(lp: &Model, rows: &'r RowView, ints: &[usize], tol: Tolerances) -> Option<Self> {
        let work = ((PASSES_PER_FIX * rows.nnz() as f64).ceil() as u64).max(WORK_FLOOR);
        let mut prop = Propagator::new(lp, rows);
        prop.keep_undo();
        prop.exact_activities(lp);
        prop.load(&[]);
        prop.seed_all_rows();
        prop.propagate(lp, tol, work.saturating_mul(4)).ok()?;
        let root = prop.undo_mark();
        Some(PropagateRounding {
            prop,
            root,
            order: ints.to_vec(),
            work,
            tol,
        })
    }

    /// Round `x_star` into `x_round`'s integer coords, pump `pump` of the run.
    fn round(
        &mut self,
        lp: &Model,
        x_star: &[f64],
        x_round: &mut [f64],
        pump: usize,
        rng: &mut XorShift,
    ) {
        // Binaries first, then by increasing distance to the nearest integer; the index breaks
        // ties so the order is deterministic.
        let frac = |j: usize| (x_star[j] - x_star[j].round()).abs();
        let binary = |j: usize| lp.col_lower[j] >= 0.0 && lp.col_upper[j] <= 1.0;
        self.order.sort_by(|&a, &b| {
            binary(b)
                .cmp(&binary(a))
                .then(frac(a).total_cmp(&frac(b)))
                .then(a.cmp(&b))
        });
        if pump >= PROPAGATE_SWAP_FROM {
            let n = self.order.len();
            for _ in 0..n / 10 {
                let (a, b) = (rng.next() as usize % n, rng.next() as usize % n);
                self.order.swap(a, b);
            }
        }
        self.prop.undo_to(self.root);
        let mut empty = false;
        for &j in &self.order {
            let (lo, hi) = if empty {
                (lp.col_lower[j], lp.col_upper[j])
            } else {
                (self.prop.lower()[j], self.prop.upper()[j])
            };
            let v = x_star[j].round().clamp(lo, hi.max(lo));
            x_round[j] = v;
            if !empty
                && (self.prop.nb.tighten(j, v, v, self.tol).is_err()
                    || self.prop.propagate(lp, self.tol, self.work).is_err())
            {
                empty = true;
            }
        }
    }
}

/// The pump's propagation rounding applied once to the point `x_star`, as on its first round:
/// integer columns are fixed binaries first and then by increasing distance to their nearest
/// integer, each rounded within the bounds that propagating the earlier fixings left. Returns the
/// rounded point (continuous columns as in `x_star`), or `None` when the model's root box
/// propagates empty. Lets another method's fractional point be rounded the way the pump rounds.
pub fn propagation_round(
    lp: &Model,
    x_star: &[f64],
    feas_tol: f64,
    int_tol: f64,
) -> Option<Vec<f64>> {
    let rows = RowView::new(lp);
    let ints: Vec<usize> = (0..lp.num_cols()).filter(|&j| lp.is_integer(j)).collect();
    let tol = Tolerances {
        feas: feas_tol,
        int: int_tol,
    };
    let mut p = PropagateRounding::new(lp, &rows, &ints, tol)?;
    let mut x = x_star.to_vec();
    p.round(lp, x_star, &mut x, 0, &mut XorShift(SEED));
    Some(x)
}

/// The weights of one descent step `θ ← (1 − ηγ)θ + η(β∇f + λ∇g)`: `f` the squared integrality
/// loss of the LP point, `g` the averaged normalized row violation of its rounding.
#[derive(Debug, Clone, Copy)]
struct Descent {
    /// The step size `η`.
    eta: f64,
    /// The weight `γ` of the regularization `‖θ‖² / 2`.
    gamma: f64,
    /// The weight `β` of the integrality loss.
    beta: f64,
    /// The weight `λ` of the feasibility loss.
    lambda: f64,
}

/// The rows' normalizers for the feasibility loss, computed once per pump: each finite side
/// `A_r x ≤ u_r` (or `≥ l_r`) is scaled by `1 / ‖[A_r, u_r]‖₂`, and the loss averages over the
/// finite sides, as the paper's `Ax ≤ b` form counts an equality row twice.
struct RowScale {
    /// `1 / ‖[A_r, u_r]‖₂`, `0` where `u_r` is infinite.
    inv_upper: Vec<f64>,
    /// `1 / ‖[A_r, l_r]‖₂`, `0` where `l_r` is infinite.
    inv_lower: Vec<f64>,
    /// `1 / (number of finite sides)`.
    inv_sides: f64,
}

impl RowScale {
    fn new(lp: &Model) -> Self {
        let m = lp.num_rows();
        let mut sq = vec![0.0; m];
        for (&r, &v) in lp.row_idx.iter().zip(&lp.val) {
            sq[r] += v * v;
        }
        let inv = |a2: f64, b: f64| {
            if b.is_finite() {
                let n = (a2 + b * b).sqrt();
                if n > 1e-16 { 1.0 / n } else { 1.0 }
            } else {
                0.0
            }
        };
        let inv_upper: Vec<f64> = (0..m).map(|r| inv(sq[r], lp.row_upper[r])).collect();
        let inv_lower: Vec<f64> = (0..m).map(|r| inv(sq[r], lp.row_lower[r])).collect();
        let sides = (0..m)
            .map(|r| {
                usize::from(lp.row_upper[r].is_finite()) + usize::from(lp.row_lower[r].is_finite())
            })
            .sum::<usize>();
        RowScale {
            inv_upper,
            inv_lower,
            inv_sides: 1.0 / sides.max(1) as f64,
        }
    }
}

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
/// Every inner LP also carries the controllers of `stop`, so a search that ends stops the LP it
/// is solving rather than waiting for it. `config` picks the pump, its rounding and its budget.
#[allow(clippy::too_many_arguments)]
pub fn feasibility_pump(
    lp: &Model,
    root_x: &[f64],
    int_tol: f64,
    feas_tol: f64,
    config: PumpConfig,
    remaining: impl Fn() -> Option<f64>,
    stop: &crate::lp::Callbacks,
    stats: &mut FpStats,
) -> Option<Incumbent> {
    let PumpConfig {
        variant,
        rounding,
        rounds,
    } = config;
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
        callbacks: stop.clone(),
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
    let mut flipped: Vec<usize> = Vec::new();

    // The descent losses' state: `θ` on the integer columns, kept from pump to pump, and the
    // feasibility loss's row normalizers and row-weight buffer when it has weight.
    let descent = variant.descent();
    let mut theta = vec![0.0; if descent.is_some() { lp.num_cols() } else { 0 }];
    let rows = descent
        .filter(|d| d.lambda > 0.0)
        .map(|_| RowScale::new(lp));
    let mut row_weight = vec![0.0; if rows.is_some() { lp.num_rows() } else { 0 }];
    // The penalty pump's weights on rounding each column down and up.
    let grow = variant.penalty();
    let size = if grow.is_some() { lp.num_cols() } else { 0 };
    let (mut mu_down, mut mu_up) = (vec![1.0; size], vec![1.0; size]);
    // The propagation rounding's rows and propagator, when it is chosen and the pump does not
    // round by its weights.
    let prop_rows =
        (rounding == PumpRounding::Propagate && grow.is_none()).then(|| RowView::new(lp));
    let tol = Tolerances {
        feas: feas_tol,
        int: int_tol,
    };
    let mut propagated = prop_rows
        .as_ref()
        .and_then(|r| PropagateRounding::new(lp, r, &ints, tol));

    for pump in 0..rounds {
        if remaining().is_some_and(|r| r <= 0.0) {
            return None;
        }

        // Integral side: round the integer coords of x* (clamped to their finite bounds).
        let mut x_round = x_star.clone();
        if grow.is_some() {
            round_weighted(&mut x_round, &x_star, &ints, lp, &mu_down, &mu_up);
        } else if let Some(p) = propagated.as_mut() {
            p.round(lp, &x_star, &mut x_round, pump, &mut rng);
        } else {
            for &j in &ints {
                x_round[j] = x_round[j].round().clamp(lp.col_lower[j], lp.col_upper[j]);
            }
        }
        // The rounded point itself is a free candidate — usually row-infeasible, but O(nnz) to
        // check and occasionally an instant win (verify snaps + re-checks everything).
        if let Some(inc) = incumbent::verify(lp, &x_round, int_tol, feas_tol) {
            stats.found = 1;
            return Some(inc);
        }

        // Descent step on θ from the last pump LP's point and its rounding, before a cycle flip
        // changes the rounding.
        if let Some(d) = descent
            && pump > 0
        {
            descent_step(
                lp,
                &ints,
                &x_star,
                &x_round,
                d,
                rows.as_ref(),
                &mut row_weight,
                &mut theta,
            );
        }

        // Cycle break: if this x̃ was seen recently, flip the most-fractional integer coords.
        let h = hash_rounded(&x_round, &ints);
        flipped.clear();
        if history.contains(&h) {
            if let Some(grow) = grow {
                // The penalty pump's way out: every column the LP point still disagrees with
                // weighs more on the side it was rounded to, and the rounding is redone.
                for &j in &ints {
                    if (x_star[j] - x_round[j]).abs() > int_tol {
                        if x_round[j] < x_star[j] {
                            mu_down[j] = grow(mu_down[j]);
                        } else {
                            mu_up[j] = grow(mu_up[j]);
                        }
                    }
                }
                x_round.copy_from_slice(&x_star);
                round_weighted(&mut x_round, &x_star, &ints, lp, &mu_down, &mu_up);
                alpha *= ALPHA_DECAY;
            } else {
                flip_most_fractional(&mut x_round, &x_star, &ints, lp, &mut rng, &mut flipped);
            }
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
        let mut d_norm = (dist_nnz.max(1) as f64).sqrt();
        // The weighted distances: the penalty pump pulls by the weight of the side the column is
        // rounded to, the reweighted pump by the merit's slope at the LP point, normalized to
        // the 2-norm of its weights as the classic distance is to its own.
        if grow.is_some() {
            for &j in &ints {
                pump_lp.obj[j] *= if pump_lp.obj[j] > 0.0 {
                    mu_down[j]
                } else {
                    mu_up[j]
                };
            }
        } else if variant == PumpVariant::Exp {
            let mut sq = 0.0;
            for &j in &ints {
                let frac = x_star[j] - x_star[j].floor();
                let w = EXP_ALPHA * (-EXP_ALPHA * frac.min(1.0 - frac)).exp();
                pump_lp.obj[j] *= w;
                sq += pump_lp.obj[j] * pump_lp.obj[j];
            }
            d_norm = if sq > 0.0 { sq.sqrt() } else { 1.0 };
        }
        // The descent losses replace Δ by θ, normalized: the first pump takes the classic
        // distance as its θ, and a cycle flip turns θ toward the flipped rounding.
        if descent.is_some() {
            if pump == 0 {
                for &j in &ints {
                    theta[j] = pump_lp.obj[j];
                }
            } else {
                steer_flipped(&mut theta, &ints, &flipped, &pump_lp.obj);
            }
            let norm = ints
                .iter()
                .map(|&j| theta[j] * theta[j])
                .sum::<f64>()
                .sqrt();
            let scale = if norm > 0.0 { 1.0 / norm } else { 1.0 };
            for &j in &ints {
                pump_lp.obj[j] = theta[j] * scale;
            }
            d_norm = 1.0;
        }
        // Objective-FP blend: (1−α)·Δ/‖Δ‖ + α·c_key/‖c‖ over ALL columns (continuous columns
        // carry only the objective term). α decays per pump — feasibility wins in the end.
        if alpha > 0.0 {
            let (wa, wb) = ((1.0 - alpha) / d_norm, alpha * dir / c_norm);
            for j in 0..lp.num_cols() {
                let d = if lp.is_integer(j) {
                    pump_lp.obj[j]
                } else {
                    0.0
                };
                pump_lp.obj[j] = wa * d + wb * lp.obj[j];
            }
            // The penalty pump decays the objective's weight at each weight update instead.
            if grow.is_none() {
                alpha *= ALPHA_DECAY;
            }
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

/// The penalty pump's rounding: each integer coord of `x_star` goes to the side, down or up,
/// whose weight times the distance to it is smaller, the upper side on a tie (equal weights
/// round to nearest).
fn round_weighted(
    x_round: &mut [f64],
    x_star: &[f64],
    ints: &[usize],
    lp: &Model,
    mu_down: &[f64],
    mu_up: &[f64],
) {
    for &j in ints {
        let x = x_star[j];
        let (lo, hi) = (x.floor(), x.ceil());
        let v = if mu_up[j] * (hi - x) <= mu_down[j] * (x - lo) {
            hi
        } else {
            lo
        };
        x_round[j] = v.clamp(lp.col_lower[j], lp.col_upper[j]);
    }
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
/// rounding, T drawn from [n/20, n/5] (at least 1), deterministic RNG. The coords whose value
/// changed are pushed onto `flipped`.
fn flip_most_fractional(
    x_round: &mut [f64],
    x_star: &[f64],
    ints: &[usize],
    lp: &Model,
    rng: &mut XorShift,
    flipped: &mut Vec<usize>,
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
        let other = other.clamp(lp.col_lower[j], lp.col_upper[j]);
        if other != x_round[j] {
            flipped.push(j);
        }
        x_round[j] = other;
    }
}

/// The descent losses' cycle flip: each flipped coord's `θ` pulls toward its flipped rounding,
/// whose classic coefficient `dist[j]` is `+1` at a lower bound and `-1` at an upper one. The
/// paper negates `θ` there, which is the same move when `θ` pulled toward the old rounding; a
/// descent step can already have turned it, and negating it then would undo the flip. The coord
/// keeps its size, or takes `θ`'s largest when it has none. An interior general-integer value has
/// no direction to pull in, and its `θ` is negated as in the paper.
fn steer_flipped(theta: &mut [f64], ints: &[usize], flipped: &[usize], dist: &[f64]) {
    if flipped.is_empty() {
        return;
    }
    let size = ints.iter().map(|&j| theta[j].abs()).fold(0.0, f64::max);
    let size = if size > 0.0 { size } else { 1.0 };
    for &j in flipped {
        let own = theta[j].abs();
        let own = if own > 1e-12 * size { own } else { size };
        theta[j] = if dist[j] == 0.0 {
            -theta[j]
        } else {
            dist[j] * own
        };
    }
}

/// One descent step `θ ← (1 − ηγ)θ + η(β∇f + λ∇g)` on the integer coords, from the pump LP's
/// point `x*` and its rounding `x̃`. The LP's argmin has minus the identity as its Jacobian, so
/// both gradients are taken with respect to `x*`:
/// * `f = Σ min(frac, 1 − frac)²` gives `2(x − ⌊x⌋)` below the midpoint and `2(x − ⌈x⌉)` above;
/// * `g`, the averaged normalized violation of `x̃`'s rows, gives `Aᵀw` (`w` the signed row
///   normalizers of the violated sides over the number of sides) times the soft rounding's
///   derivative `φ((0.5 − frac) / ε) / ε`.
#[allow(clippy::too_many_arguments)]
fn descent_step(
    lp: &Model,
    ints: &[usize],
    x_star: &[f64],
    x_round: &[f64],
    d: Descent,
    rows: Option<&RowScale>,
    row_weight: &mut [f64],
    theta: &mut [f64],
) {
    if let Some(rs) = rows {
        // The rounded point's row activities, then each row's weight in the loss's gradient.
        row_weight.fill(0.0);
        for (j, &xj) in x_round.iter().enumerate() {
            if xj != 0.0 {
                for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                    row_weight[lp.row_idx[k]] += lp.val[k] * xj;
                }
            }
        }
        for (r, w) in row_weight.iter_mut().enumerate() {
            let a = *w;
            let mut g = 0.0;
            if rs.inv_upper[r] > 0.0 && (a - lp.row_upper[r]) * rs.inv_upper[r] > VIOLATION_EPS {
                g += rs.inv_upper[r];
            }
            if rs.inv_lower[r] > 0.0 && (lp.row_lower[r] - a) * rs.inv_lower[r] > VIOLATION_EPS {
                g -= rs.inv_lower[r];
            }
            *w = g * rs.inv_sides;
        }
    }
    let keep = 1.0 - d.eta * d.gamma;
    let density = 1.0 / (SOFT_ROUNDING_EPS * (2.0 * std::f64::consts::PI).sqrt());
    for &j in ints {
        let x = x_star[j];
        let frac = x - x.floor();
        let mut grad = 0.0;
        if d.beta > 0.0 {
            grad += d.beta * 2.0 * if frac <= 0.5 { frac } else { frac - 1.0 };
        }
        if rows.is_some() {
            let z = (0.5 - frac) / SOFT_ROUNDING_EPS;
            let rho = density * (-0.5 * z * z).exp();
            let mut at = 0.0;
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                at += lp.val[k] * row_weight[lp.row_idx[k]];
            }
            grad += d.lambda * rho * at;
        }
        theta[j] = keep * theta[j] + d.eta * grad;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// `x + y ≤ 1` over two binaries.
    fn one_row() -> Model {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        lp
    }

    #[test]
    fn the_squared_loss_pulls_each_coord_toward_its_nearer_integer() {
        let lp = one_row();
        let d = PumpVariant::Dp2.descent().unwrap();
        let mut theta = vec![1.0, -1.0];
        descent_step(
            &lp,
            &[0, 1],
            &[0.25, 0.75],
            &[0.0, 1.0],
            d,
            None,
            &mut [],
            &mut theta,
        );
        // θ ← (1 − 0.8·0.1)·θ + 0.8·∇f, with ∇f = 2·0.25 at x = 0.25 and 2·(0.75 − 1) at 0.75.
        assert!((theta[0] - (0.92 + 0.8 * 0.5)).abs() < 1e-12, "{theta:?}");
        assert!((theta[1] - (-0.92 - 0.8 * 0.5)).abs() < 1e-12, "{theta:?}");
    }

    #[test]
    fn the_feasibility_loss_pushes_down_the_columns_of_a_violated_row() {
        let lp = one_row();
        let d = PumpVariant::Dp3.descent().unwrap();
        let rows = RowScale::new(&lp);
        let mut weight = vec![0.0; 1];
        let mut theta = vec![0.0, 0.0];
        // The rounding (1, 1) breaks x + y ≤ 1; the row's normalizer is 1/‖(1, 1, 1)‖.
        descent_step(
            &lp,
            &[0, 1],
            &[0.6, 0.6],
            &[1.0, 1.0],
            d,
            Some(&rows),
            &mut weight,
            &mut theta,
        );
        let z: f64 = (0.5 - 0.6) / SOFT_ROUNDING_EPS;
        let rho = (-0.5 * z * z).exp() / (SOFT_ROUNDING_EPS * (2.0 * std::f64::consts::PI).sqrt());
        let want = 0.3 * rho / 3f64.sqrt();
        for t in &theta {
            // Positive: the pump LP minimizes θ·x, so both columns are pushed down.
            assert!((t - want).abs() < 1e-12, "{theta:?} vs {want}");
        }
        // A rounding that satisfies the row adds nothing.
        let mut theta = vec![0.0, 0.0];
        descent_step(
            &lp,
            &[0, 1],
            &[0.6, 0.4],
            &[1.0, 0.0],
            d,
            Some(&rows),
            &mut weight,
            &mut theta,
        );
        assert_eq!(theta, vec![0.0, 0.0]);
    }

    #[test]
    fn a_cycle_flip_turns_theta_toward_the_flipped_rounding() {
        let ints = [0, 1, 2, 3];
        // Coord 0 pulled toward its old rounding (1, coefficient −1) and is flipped to 0 (+1);
        // coord 1 was already turned toward its flipped rounding by a descent step; coord 2 has
        // no θ; coord 3 is not flipped.
        let mut theta = vec![-0.5, 0.25, 0.0, -2.0];
        let dist = [1.0, 1.0, -1.0, -1.0];
        steer_flipped(&mut theta, &ints, &[0, 1, 2], &dist);
        assert_eq!(theta, vec![0.5, 0.25, -2.0, -2.0]);
    }

    #[test]
    fn the_propagation_rounding_lets_a_fixing_settle_the_next_column() {
        // x + y ≤ 1 with the LP point (0.6, 0.6): rounding to nearest gives (1, 1), which breaks
        // the row. Propagated, x is fixed at 1 first (the tie on fractionality goes to the lower
        // index), the row then forces y to 0, and the rounding holds.
        let lp = one_row();
        let rows = RowView::new(&lp);
        let tol = Tolerances {
            feas: 1e-6,
            int: 1e-6,
        };
        let mut p = PropagateRounding::new(&lp, &rows, &[0, 1], tol).unwrap();
        let mut x = vec![0.0; 2];
        p.round(&lp, &[0.6, 0.6], &mut x, 0, &mut XorShift(SEED));
        assert_eq!(x, vec![1.0, 0.0]);
    }

    #[test]
    fn propagation_round_rounds_a_foreign_point_as_the_pump_does() {
        // The public entry point on the one-row model: (0.6, 0.6) rounds to (1, 0), as the
        // pump's own first rounding does, where nearest rounding breaks the row.
        let lp = one_row();
        assert_eq!(
            propagation_round(&lp, &[0.6, 0.6], 1e-6, 1e-6),
            Some(vec![1.0, 0.0])
        );
    }

    #[test]
    fn the_propagation_rounding_rounds_into_the_propagated_domain() {
        // y integer in [0, 10] with y ≥ 7.5: the root box's propagation leaves y in [8, 10], so
        // the LP value 6.3 is rounded to 8, where rounding to nearest would give 6.
        let mut b = ModelBuilder::new();
        let y = b.add_var("y", 0.0, 0.0, 10.0);
        b.add_constraint("floor", &[(y, 1.0)], 7.5, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer];
        let rows = RowView::new(&lp);
        let tol = Tolerances {
            feas: 1e-6,
            int: 1e-6,
        };
        let mut p = PropagateRounding::new(&lp, &rows, &[0], tol).unwrap();
        let mut x = vec![0.0];
        p.round(&lp, &[6.3], &mut x, 0, &mut XorShift(SEED));
        assert_eq!(x, vec![8.0]);
    }

    #[test]
    fn the_variant_names_round_trip() {
        for name in PumpVariant::NAMES {
            assert_eq!(PumpVariant::from_name(name).unwrap().name(), name);
        }
        assert_eq!(PumpVariant::from_name("dp5"), None);
        assert!(PumpVariant::Classic.descent().is_none());
        assert!(PumpVariant::Classic.penalty().is_none());
        for name in PumpRounding::NAMES {
            assert_eq!(PumpRounding::from_name(name).unwrap().name(), name);
        }
        assert_eq!(PumpRounding::from_name("random"), None);
    }

    #[test]
    fn the_penalty_rounding_takes_the_cheaper_side() {
        let lp = one_row();
        let mut x = vec![0.0; 2];
        // Equal weights round to nearest.
        round_weighted(&mut x, &[0.4, 0.6], &[0, 1], &lp, &[1.0, 1.0], &[1.0, 1.0]);
        assert_eq!(x, vec![0.0, 1.0]);
        // Rounding column 0 down weighs 2, so 0.4 · 2 > 0.6 · 1 and it goes up; rounding column 1
        // up weighs 2, so 0.4 · 2 > 0.6 · 1 and it goes down.
        round_weighted(&mut x, &[0.4, 0.6], &[0, 1], &lp, &[2.0, 1.0], &[1.0, 2.0]);
        assert_eq!(x, vec![1.0, 0.0]);
    }
}
