//! A sub-MIP at the root over a neighbourhood of the root LP point.
//!
//! Two neighbourhoods, chosen by whether the root heuristics found an incumbent:
//!
//! - **RINS**, relaxation-induced neighbourhood search (Danna, Rothberg & Le Pape 2005), with an
//!   incumbent: every integer column on which the incumbent and the root LP point agree is fixed
//!   at that value, and a row requires the objective to improve on the incumbent. Where the two
//!   agree is where the incumbent is most likely right; the sub-MIP searches where they do not.
//! - **RENS**, relaxation enforced neighbourhood search (Berthold 2014), without one: every integer
//!   column with an integral root LP value is fixed there, and every other is restricted to the
//!   floor and ceiling of its value. The sub-MIP looks for a first incumbent among the roundings of
//!   the LP point.
//!
//! Either way the sub-model is solved as a MIP under a node and time budget. Its point is only a
//! candidate: the caller verifies it on the model the search runs on, as it verifies every
//! candidate, so the sub-MIP can offer a point and never admit one. The neighbourhood is skipped
//! when it fixes too few columns, since the sub-MIP is then close to the whole model and its budget
//! is better spent on the tree.

use crate::lp::{Model, Sense};

use crate::mip::cuts::{self, Cut};
use crate::mip::propagate::RowView;

/// The least share of the integer columns a neighbourhood's rule must fix, before the cap frees any
/// ([`Neighbourhood::agreed_share`]). Provisional, not fitted.
pub const MIN_FIXED_SHARE: f64 = 0.3;

/// The most a neighbourhood may fix: above it, the fixed integer columns that share a row with a
/// free one are freed, row by row, until the share is at most this. A neighbourhood that fixes
/// nearly everything leaves the sub-MIP no room to move. Provisional, not fitted.
pub const MAX_FIXED_SHARE: f64 = 0.8;

/// How much the adaptive mutation's fixed share moves after a neighbourhood that held no better
/// point ([`crate::mip::Options::mutation_adaptive`]). The published method's step; not fitted.
pub const MUTATION_STEP: f64 = 0.05;

/// The least share the adaptive mutation fixes. The published method's floor; not fitted.
pub const MUTATION_FLOOR: f64 = 0.2;

/// The most share the adaptive mutation fixes. The published method's ceiling; not fitted.
pub const MUTATION_CEILING: f64 = 0.95;

/// The most rounds the mutation sub-MIP's root loop runs when it runs through its stalls
/// ([`crate::mip::Options::mutation_root_stalls`]). Provisional, not fitted.
pub const MUTATION_ROOT_ROUNDS: u32 = 40;

/// The adaptive mutation's next share after a neighbourhood fixed at `share` ended `outcome`
/// ([`crate::mip::Options::mutation_adaptive`]): less after one searched to the end with no
/// better point, more after one the budget ran out on, the same after a point.
#[must_use]
pub fn mutation_share_after(share: f64, outcome: Outcome) -> f64 {
    match outcome {
        Outcome::Empty => (share - MUTATION_STEP).max(MUTATION_FLOOR),
        Outcome::BudgetOut => (share + MUTATION_STEP).min(MUTATION_CEILING),
        Outcome::Found => share,
    }
}

/// The sub-MIP's node budget. Provisional, not fitted.
pub const NODE_BUDGET: u64 = 1_000;

/// The share of the remaining solve time the sub-MIP may spend. Provisional, not fitted.
pub const TIME_SHARE: f64 = 0.1;

/// The sub-MIP's time cap in seconds, and its budget when the solve has no time limit.
/// Provisional, not fitted.
pub const TIME_CAP: f64 = 10.0;

/// The share of the remaining solve time the closed-root phase's cut loop may spend
/// ([`Options::closed_root`](crate::mip::Options::closed_root)). Provisional, not fitted: on some
/// models the loop needs about a quarter of the time limit to bring the root point close enough to
/// an integer one for RENS.
// The share of the remaining solve time the closed-root phase's cut loop may spend
// ([`Options::closed_root`](crate::mip::Options::closed_root)). Provisional, not fitted: on the
// MILP Marathon's piperout-d20 the loop needs about 15 s of a 60 s cap to bring the root point
// close enough to an integer one for RENS.
pub const CLOSED_ROOT_TIME_SHARE: f64 = 0.25;

/// The closed-root phase's cut loop budget in root-LP solve times, within
/// [`CLOSED_ROOT_TIME_SHARE`]. Provisional, not fitted: piperout-d20's loop needs about 40 of its
/// root LP's 0.37 s, and a root whose LP takes milliseconds gets milliseconds.
pub const CLOSED_ROOT_EFFORT_LPS: f64 = 50.0;

/// The share of the integer columns the closed-root phase's RENS may fix. Provisional, not
/// fitted: around piperout-d20's deep root point RENS holds the optimum at 40 % fixed and
/// nothing at 60 %.
pub const CLOSED_ROOT_FIXED_SHARE: f64 = 0.4;

/// The least budget, in seconds, worth starting a sub-MIP for.
pub const MIN_TIME: f64 = 0.05;

/// The most an adapted fixing rate fixes ([`FixingRate`]). Provisional, not fitted.
pub const RATE_MAX: f64 = 0.9;

/// The step an adapted fixing rate moves by after each sub-MIP ([`FixingRate`]). Provisional,
/// not fitted.
pub const RATE_STEP: f64 = 0.1;

/// What one sub-MIP met in its neighbourhood, as [`FixingRate::record`] reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The neighbourhood holds no point (RENS) or no better point (RINS): it was too narrow.
    Empty,
    /// The budget ran out with no point found: the neighbourhood was too wide to search.
    BudgetOut,
    /// A point was found.
    Found,
}

/// The share of the integer columns a neighbourhood may fix, adapted from one sub-MIP to the
/// next, as in adaptive large neighbourhood search (Hendel 2022): a neighbourhood that holds no
/// point fixes too much, so the next fixes [`RATE_STEP`] less; one the budget ran out on without
/// a point fixes too little, so the next fixes [`RATE_STEP`] more. It starts at
/// [`MAX_FIXED_SHARE`], stays within [`MIN_FIXED_SHARE`] and [`RATE_MAX`], and stays where it is
/// after a point.
///
/// RENS's box, the floor and ceiling of each fractional column, is part of what makes a
/// neighbourhood narrow: once one neighbourhood has held no point, RENS no longer boxes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixingRate {
    cap: f64,
    boxed: bool,
}

impl Default for FixingRate {
    fn default() -> Self {
        FixingRate {
            cap: MAX_FIXED_SHARE,
            boxed: true,
        }
    }
}

impl FixingRate {
    /// The share of the integer columns the next neighbourhood may fix.
    #[must_use]
    pub fn cap(&self) -> f64 {
        self.cap
    }

    /// Whether the next RENS neighbourhood boxes its fractional columns.
    #[must_use]
    pub fn boxed(&self) -> bool {
        self.boxed
    }

    /// Adapt to what the last sub-MIP met.
    pub fn record(&mut self, outcome: Outcome) {
        match outcome {
            Outcome::Empty => {
                self.boxed = false;
                self.cap = (self.cap - RATE_STEP).max(MIN_FIXED_SHARE);
            }
            Outcome::BudgetOut => self.cap = (self.cap + RATE_STEP).min(RATE_MAX),
            Outcome::Found => {}
        }
    }
}

/// Which neighbourhood the sub-MIP searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kind {
    /// No sub-MIP ran.
    #[default]
    None,
    /// Around an incumbent ([`rins`]).
    Rins,
    /// Around the LP point alone ([`rens`]).
    Rens,
}

impl Kind {
    /// The token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::None => "none",
            Kind::Rins => "rins",
            Kind::Rens => "rens",
        }
    }
}

/// Why the root sub-MIP ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Stop {
    /// It was off, or the root concluded before it could run.
    #[default]
    NotRun,
    /// The neighbourhood fixes fewer than [`MIN_FIXED_SHARE`] of the integer columns.
    FewFixings,
    /// Too little time was left for a sub-MIP.
    Time,
    /// The sub-MIP found no point (RENS) or no better point (RINS) within its budget.
    NoPoint,
    /// The sub-MIP's point failed verification on the searched model.
    VerifyFailed,
    /// The sub-MIP's point verified and was offered.
    Found,
}

impl Stop {
    /// The token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Stop::NotRun => "not-run",
            Stop::FewFixings => "few-fixings",
            Stop::Time => "time",
            Stop::NoPoint => "no-point",
            Stop::VerifyFailed => "verify-failed",
            Stop::Found => "found",
        }
    }
}

/// A neighbourhood of the root LP point in `model`.
#[derive(Debug)]
pub struct Neighbourhood {
    /// `model` with the neighbourhood's bounds, and for RINS the improvement row appended.
    pub sub: Model,
    /// Integer columns fixed.
    pub fixed: usize,
    /// Integer columns the neighbourhood's rule fixed before any were freed to meet the cap: the
    /// columns where the incumbent and the LP point agree (RINS), or where the LP point is
    /// integral (RENS).
    pub agreed: usize,
    /// Integer columns in the model.
    pub integers: usize,
}

impl Neighbourhood {
    /// The share of the integer columns fixed.
    #[must_use]
    pub fn fixed_share(&self) -> f64 {
        share(self.fixed, self.integers)
    }

    /// The share of the integer columns the neighbourhood's rule fixed, before the cap freed any:
    /// how far the LP point (RENS) or its agreement with the incumbent (RINS) pins the model.
    #[must_use]
    pub fn agreed_share(&self) -> f64 {
        share(self.agreed, self.integers)
    }
}

fn share(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

/// The RINS neighbourhood: every integer column whose root LP value lies within `int_tol` of the
/// incumbent's (an integral value) is fixed there, and one row requires the objective to beat
/// `incumbent`'s by at least `improve` (a positive margin in objective units). Every other column
/// keeps `model`'s bounds, so the sub-model holds every point of `model` that agrees with the
/// incumbent on the fixed columns and improves on it.
#[must_use]
pub fn rins(
    model: &Model,
    root_x: &[f64],
    incumbent: &[f64],
    int_tol: f64,
    improve: f64,
) -> Neighbourhood {
    rins_with(model, root_x, incumbent, int_tol, improve, MAX_FIXED_SHARE)
}

/// [`rins`], fixing at most the share `cap` of the integer columns.
#[must_use]
pub fn rins_with(
    model: &Model,
    root_x: &[f64],
    incumbent: &[f64],
    int_tol: f64,
    improve: f64,
    cap: f64,
) -> Neighbourhood {
    let z = objective_of(model, incumbent);
    rins_about(model, root_x, incumbent, int_tol, improve, cap, z)
}

/// [`rins_with`] centred on `centre`, a point that need not be the incumbent itself: the
/// columns are fixed where the root LP value agrees with it, and the row asks the objective to
/// beat `z`, the incumbent's objective without `model`'s constant, by `improve`. A restarted
/// search centres on the incumbent it carries, which its own fixings may exclude.
#[must_use]
pub fn rins_about(
    model: &Model,
    root_x: &[f64],
    incumbent: &[f64],
    int_tol: f64,
    improve: f64,
    cap: f64,
    z: f64,
) -> Neighbourhood {
    let mut sub = model.clone();
    let (mut fixed, mut integers) = (0usize, 0usize);
    for j in 0..model.num_cols() {
        if !model.is_integer(j) {
            continue;
        }
        integers += 1;
        let v = incumbent[j].round();
        if (root_x[j] - v).abs() <= int_tol && (incumbent[j] - v).abs() <= int_tol {
            let v = v.clamp(model.col_lower[j], model.col_upper[j]);
            sub.col_lower[j] = v;
            sub.col_upper[j] = v;
            fixed += 1;
        }
    }
    let agreed = fixed;
    widen(model, &mut sub, &mut fixed, integers, cap);
    let sub = with_objective_row(model, &sub, z, improve);
    Neighbourhood {
        sub,
        fixed,
        agreed,
        integers,
    }
}

/// The RENS neighbourhood: every integer column whose root LP value is integral within `int_tol`
/// is fixed there, and every other is restricted to the floor and ceiling of its value, inside
/// `model`'s bounds. Every rounding of the LP point lies in it.
#[must_use]
pub fn rens(model: &Model, root_x: &[f64], int_tol: f64) -> Neighbourhood {
    rens_with(model, root_x, int_tol, MAX_FIXED_SHARE, true)
}

/// [`rens`], fixing at most the share `cap` of the integer columns, and restricting the
/// fractional columns to their floor and ceiling only when `boxed`. Unboxed, a fractional column
/// keeps `model`'s bounds: on a general integer column the box can hold no point of the model even
/// where the fixings leave room for one.
#[must_use]
pub fn rens_with(
    model: &Model,
    root_x: &[f64],
    int_tol: f64,
    cap: f64,
    boxed: bool,
) -> Neighbourhood {
    let mut sub = model.clone();
    let (mut fixed, mut integers) = (0usize, 0usize);
    for (j, &v) in root_x.iter().enumerate().take(model.num_cols()) {
        if !model.is_integer(j) {
            continue;
        }
        integers += 1;
        let (lo, hi) = (model.col_lower[j], model.col_upper[j]);
        if (v - v.round()).abs() <= int_tol {
            let v = v.round().clamp(lo, hi);
            sub.col_lower[j] = v;
            sub.col_upper[j] = v;
            fixed += 1;
        } else if boxed {
            sub.col_lower[j] = v.floor().max(lo);
            sub.col_upper[j] = v.ceil().min(hi);
        }
    }
    let agreed = fixed;
    widen(model, &mut sub, &mut fixed, integers, cap);
    Neighbourhood {
        sub,
        fixed,
        agreed,
        integers,
    }
}

/// Free fixed integer columns of `sub` until at most the share `cap` of the `integers` are
/// fixed: in rounds, every fixed integer column that shares a row with a reached column, in row
/// order, back to `model`'s bounds. The free integer columns are reached at the start, and so is
/// every continuous column of a row a reached column is in, one round later. Freeing grows the
/// neighbourhood out from where the incumbent and the LP point disagree (RINS) or the LP point is
/// fractional (RENS), which is where a better or a first point has to differ from them. Passing
/// through continuous columns lets it cross a network's flow rows, where integer columns share no
/// row with each other.
fn widen(model: &Model, sub: &mut Model, fixed: &mut usize, integers: usize, cap: f64) {
    let target = (cap * integers as f64).floor() as usize;
    if *fixed <= target {
        return;
    }
    let rows = RowView::new(model);
    let is_fixed =
        |sub: &Model, j: usize| model.is_integer(j) && sub.col_lower[j] == sub.col_upper[j];
    let mut reached: Vec<bool> = (0..model.num_cols())
        .map(|j| model.is_integer(j) && !is_fixed(sub, j))
        .collect();
    let mut row_done = vec![false; model.num_rows()];
    while *fixed > target {
        // The columns reached at the start of this round seed it.
        let seeds = reached.clone();
        let mut grew = false;
        'rows: for (i, done) in row_done.iter_mut().enumerate() {
            if *done {
                continue;
            }
            let (cols, _) = rows.row(i);
            if !cols.iter().any(|&j| seeds[j as usize]) {
                continue;
            }
            *done = true;
            for &j in cols {
                let j = j as usize;
                if !reached[j] {
                    reached[j] = true;
                    grew = true;
                }
                if *fixed <= target {
                    break 'rows;
                }
                if is_fixed(sub, j) && model.col_lower[j] < model.col_upper[j] {
                    sub.col_lower[j] = model.col_lower[j];
                    sub.col_upper[j] = model.col_upper[j];
                    *fixed -= 1;
                }
            }
        }
        if !grew {
            return; // nothing reached touches a fixed column: the share cannot fall further
        }
    }
}

/// `sub` with the row asking `model`'s objective to beat the incumbent `incumbent`'s by `improve`,
/// in the `≤` form `with_cuts` appends: `Σ c·x ≤ z − improve` when minimising,
/// `−Σ c·x ≤ −(z + improve)` when maximising, `z` the incumbent's objective without the model's
/// constant. `sub` itself when the objective is empty.
pub(crate) fn with_improvement_row(
    model: &Model,
    sub: &Model,
    incumbent: &[f64],
    improve: f64,
) -> Model {
    with_objective_row(model, sub, objective_of(model, incumbent), improve)
}

/// `model`'s objective at `point`, without the model's constant.
fn objective_of(model: &Model, point: &[f64]) -> f64 {
    model.obj.iter().zip(point).map(|(c, x)| c * x).sum()
}

/// [`with_improvement_row`] for an incumbent of objective `z` (without the model's constant).
fn with_objective_row(model: &Model, sub: &Model, z: f64, improve: f64) -> Model {
    let sign = if model.sense == Sense::Minimize {
        1.0
    } else {
        -1.0
    };
    let (cols, coefs): (Vec<usize>, Vec<f64>) = model
        .obj
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c != 0.0)
        .map(|(j, &c)| (j, sign * c))
        .unzip();
    if cols.is_empty() {
        return sub.clone();
    }
    cuts::with_cuts(
        sub,
        &[Cut {
            cols,
            coefs,
            rhs: sign * z - improve,
        }],
    )
}

/// The **mutation** neighbourhood of the incumbent `incumbent` (Rothberg 2007, *An evolutionary
/// algorithm for polishing mixed integer programming solutions*): a share `share` of the integer
/// columns, drawn at random by `seed`, is fixed at the incumbent's values, and one row requires
/// the objective to beat the incumbent's by `improve`. Unlike RINS it needs no LP point that
/// agrees with the incumbent, so it still has columns to fix where the LP point sits far from
/// every integer point, as on a model whose bound is at the optimum from the root and whose
/// incumbent is not; each seed draws a different neighbourhood of the same incumbent.
#[must_use]
pub fn mutation(
    model: &Model,
    incumbent: &[f64],
    share: f64,
    seed: u64,
    improve: f64,
) -> Neighbourhood {
    mutation_about(model, incumbent, share, seed, improve, None)
}

/// [`mutation`] around `incumbent`, a point that need not be the incumbent itself, with the row
/// asking the objective to beat `z` (the incumbent's objective without `model`'s constant) when
/// given, as [`rins_about`] does: a restarted search mutates the incumbent it carries, which its
/// own fixings may exclude. `None` reads `z` off `incumbent`.
#[must_use]
pub fn mutation_about(
    model: &Model,
    incumbent: &[f64],
    share: f64,
    seed: u64,
    improve: f64,
    z: Option<f64>,
) -> Neighbourhood {
    let mut free: Vec<usize> = (0..model.num_cols())
        .filter(|&j| model.is_integer(j) && model.col_lower[j] < model.col_upper[j])
        .collect();
    let integers = (0..model.num_cols())
        .filter(|&j| model.is_integer(j))
        .count();
    // Fixed at the model's own bounds already, an integer column counts as fixed.
    let pinned = integers - free.len();
    let want = ((share * integers as f64).round() as usize)
        .saturating_sub(pinned)
        .min(free.len());
    // A partial Fisher–Yates shuffle: the first `want` entries are a uniform draw.
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    for k in 0..want {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let pick = k + (state % (free.len() - k) as u64) as usize;
        free.swap(k, pick);
    }
    let mut sub = model.clone();
    for &j in &free[..want] {
        let v = incumbent[j]
            .round()
            .clamp(model.col_lower[j], model.col_upper[j]);
        sub.col_lower[j] = v;
        sub.col_upper[j] = v;
    }
    let fixed = pinned + want;
    let sub = with_objective_row(
        model,
        &sub,
        z.unwrap_or_else(|| objective_of(model, incumbent)),
        improve,
    );
    Neighbourhood {
        sub,
        fixed,
        agreed: fixed,
        integers,
    }
}

/// The **proximity** sub-model around the incumbent `incumbent` (Fischetti & Monaci 2014,
/// *Proximity search for 0-1 mixed-integer convex programming*): every row and bound of `model`,
/// the improvement row RINS appends (the objective must beat the incumbent's by `improve`), and
/// in place of the objective the Hamming distance to the incumbent over the binary columns,
/// minimised. Every feasible point of it is a point of `model` better than the incumbent, and the
/// distance keeps its root LP near the incumbent, where an improving point is cheap to reach.
#[must_use]
pub fn proximity(model: &Model, incumbent: &[f64], improve: f64) -> Model {
    let mut sub = with_improvement_row(model, model, incumbent, improve);
    sub.sense = Sense::Minimize;
    sub.obj_offset = 0.0;
    for (j, &x) in incumbent.iter().enumerate().take(model.num_cols()) {
        let binary = model.is_integer(j) && model.col_lower[j] == 0.0 && model.col_upper[j] == 1.0;
        sub.obj[j] = if !binary {
            0.0
        } else if x.round() == 1.0 {
            sub.obj_offset += 1.0;
            -1.0
        } else {
            1.0
        };
    }
    sub
}

/// The improvement the RINS row asks for over the incumbent `point`, in objective units. When
/// every objective coefficient sits on an integer column and is itself integral, every
/// integer-feasible objective value is an integer, so a better point improves by at least 1 and
/// the row asks for `1 − 1e-6`. Otherwise it asks for a relative `1e-6`, which only keeps the
/// sub-MIP from returning the incumbent itself.
#[must_use]
pub fn improvement(model: &Model, point: &[f64], int_tol: f64) -> f64 {
    improvement_over(model, point, objective_of(model, point), int_tol)
}

/// [`improvement`] over an incumbent of objective `z` (without the model's constant) whose
/// stand-in in `model` is `point` ([`rins_about`]).
#[must_use]
pub fn improvement_over(model: &Model, point: &[f64], z: f64, int_tol: f64) -> f64 {
    let integral = model
        .obj
        .iter()
        .enumerate()
        .all(|(j, &c)| c == 0.0 || (model.is_integer(j) && c.fract() == 0.0));
    let snapped = point
        .iter()
        .enumerate()
        .all(|(j, &x)| !model.is_integer(j) || (x - x.round()).abs() <= int_tol);
    if integral && snapped {
        1.0 - 1e-6
    } else {
        1e-6 * z.abs().max(1.0)
    }
}

/// The time the sub-MIP may spend, given the solve's remaining seconds (`None` = no limit); none
/// once the solve's time is spent.
#[must_use]
pub fn time_budget(remaining: Option<f64>, share: f64) -> f64 {
    remaining.map_or(TIME_CAP, |r| (r.max(0.0) * share).min(TIME_CAP))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// The adaptive mutation's share falls a step after an empty neighbourhood and rises a step
    /// after one the budget ran out on, within its floor and ceiling, and holds after a point.
    #[test]
    fn the_mutation_share_moves_by_its_outcome() {
        let s = MAX_FIXED_SHARE;
        assert!((mutation_share_after(s, Outcome::Empty) - (s - MUTATION_STEP)).abs() < 1e-12);
        assert!((mutation_share_after(s, Outcome::BudgetOut) - (s + MUTATION_STEP)).abs() < 1e-12);
        assert_eq!(mutation_share_after(s, Outcome::Found), s);
        assert_eq!(
            mutation_share_after(MUTATION_FLOOR, Outcome::Empty),
            MUTATION_FLOOR
        );
        assert_eq!(
            mutation_share_after(MUTATION_CEILING, Outcome::BudgetOut),
            MUTATION_CEILING
        );
    }

    /// Mutation over ten binaries and one continuous column: the share fixes five integer
    /// columns, each at the incumbent's value, the continuous one stays free, the improvement row
    /// is appended, and two seeds draw two different neighbourhoods.
    #[test]
    fn mutation_fixes_a_random_share_at_the_incumbent() {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..10)
            .map(|j| b.add_var(format!("x{j}"), 1.0 + j as f64, 0.0, 1.0))
            .collect();
        let y = b.add_var("y", 1.0, 0.0, 5.0);
        let mut row: Vec<_> = v.iter().map(|&x| (x, 1.0)).collect();
        row.push((y, 1.0));
        b.add_constraint("cover", &row, 3.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 10];
        lp.col_type.push(VarType::Continuous);
        let incumbent: Vec<f64> = (0..10)
            .map(|j| f64::from(u8::from(j % 3 == 0)))
            .chain([0.0])
            .collect();
        let fixed_at = |nb: &Neighbourhood| -> Vec<usize> {
            (0..10)
                .filter(|&j| nb.sub.col_lower[j] == nb.sub.col_upper[j])
                .collect()
        };
        let one = mutation(&lp, &incumbent, 0.5, 1, 0.5);
        assert_eq!(one.fixed, 5);
        assert_eq!(one.integers, 10);
        assert_eq!(one.sub.num_rows(), lp.num_rows() + 1, "the improvement row");
        let cols = fixed_at(&one);
        assert_eq!(cols.len(), 5);
        for &j in &cols {
            assert_eq!(one.sub.col_lower[j], incumbent[j], "x{j} at the incumbent");
        }
        assert_eq!((one.sub.col_lower[10], one.sub.col_upper[10]), (0.0, 5.0));
        let other = mutation(&lp, &incumbent, 0.5, 2, 0.5);
        assert_ne!(fixed_at(&other), cols, "another seed, another draw");
    }

    /// A spent solve leaves the sub-MIP no time, never a negative budget.
    #[test]
    fn a_spent_solve_gives_the_sub_mip_no_time() {
        assert_eq!(time_budget(Some(-3.0), TIME_SHARE), 0.0);
        assert_eq!(time_budget(Some(20.0), TIME_SHARE), 20.0 * TIME_SHARE);
    }

    /// Proximity around an incumbent of `min −x0 − x1 − 2·x2`, `x0 + x1 + x2 ≤ 2`: every row is
    /// kept, the improvement row asks for better than the incumbent's −1, and the objective counts
    /// the binaries that differ from it. Its optimum is a better point one flip away.
    #[test]
    fn proximity_keeps_the_rows_and_minimises_the_distance() {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = [-1.0, -1.0, -2.0]
            .iter()
            .enumerate()
            .map(|(j, &c)| b.add_var(format!("x{j}"), c, 0.0, 1.0))
            .collect();
        b.add_constraint(
            "cap",
            &[(v[0], 1.0), (v[1], 1.0), (v[2], 1.0)],
            f64::NEG_INFINITY,
            2.0,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let incumbent = [1.0, 0.0, 0.0];
        let sub = proximity(&lp, &incumbent, improvement(&lp, &incumbent, 1e-6));
        assert_eq!(sub.num_rows(), lp.num_rows() + 1, "the improvement row");
        assert_eq!(sub.sense, Sense::Minimize);
        assert_eq!(sub.obj, vec![-1.0, 1.0, 1.0]);
        assert_eq!(sub.obj_offset, 1.0);
        let sol = crate::mip::solve(&sub, &crate::mip::Options::default());
        assert_eq!(sol.status, crate::mip::Status::Optimal);
        assert_eq!(sol.objective, 1.0, "one flip from the incumbent");
        let better: f64 = lp.obj.iter().zip(&sol.x).map(|(c, x)| c * x).sum();
        assert!(better < -1.0, "the point beats the incumbent: {better}");
    }

    /// Minimise `x0 + x1 + 2·x2` over binaries: the agreeing column is fixed, the others are left
    /// free, and the improvement row asks for less than the incumbent's 3.
    #[test]
    fn rins_fixes_the_agreeing_columns_and_appends_the_improvement_row() {
        let mut b = ModelBuilder::new();
        let x0 = b.add_var("x0", 1.0, 0.0, 1.0);
        let x1 = b.add_var("x1", 1.0, 0.0, 1.0);
        let x2 = b.add_var("x2", 2.0, 0.0, 1.0);
        b.add_constraint("r", &[(x0, 1.0), (x1, 1.0), (x2, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let nb = rins(&lp, &[1.0, 0.5, 0.0], &[1.0, 0.0, 1.0], 1e-6, 0.5);
        assert_eq!(
            (nb.fixed, nb.integers),
            (1, 3),
            "only x0 agrees at an integral value"
        );
        assert_eq!((nb.sub.col_lower[0], nb.sub.col_upper[0]), (1.0, 1.0));
        assert_eq!((nb.sub.col_lower[2], nb.sub.col_upper[2]), (0.0, 1.0));
        assert_eq!(nb.sub.num_rows(), 2);
        assert_eq!(nb.sub.row_upper[1], 3.0 - 0.5);
        assert!((nb.fixed_share() - 1.0 / 3.0).abs() < 1e-12);
    }

    /// Centred on a point that is not the incumbent, the neighbourhood fixes the columns that
    /// agree with the centre and asks the objective to beat the incumbent's own value: the
    /// centre's objective plays no part.
    #[test]
    fn rins_about_a_carried_point_asks_to_beat_the_incumbents_objective() {
        let mut b = ModelBuilder::new();
        let x0 = b.add_var("x0", 1.0, 0.0, 1.0);
        let x1 = b.add_var("x1", 1.0, 0.0, 1.0);
        let x2 = b.add_var("x2", 2.0, 0.0, 1.0);
        b.add_constraint("r", &[(x0, 1.0), (x1, 1.0), (x2, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        // The centre's own objective is 4; the incumbent it stands for has 3.
        let centre = [1.0, 1.0, 1.0];
        let improve = improvement_over(&lp, &centre, 3.0, 1e-6);
        assert_eq!(
            improve,
            1.0 - 1e-6,
            "an integral objective improves by a unit"
        );
        let nb = rins_about(
            &lp,
            &[1.0, 0.5, 0.0],
            &centre,
            1e-6,
            improve,
            MAX_FIXED_SHARE,
            3.0,
        );
        assert_eq!(nb.agreed, 1, "only x0 agrees with the centre");
        assert_eq!((nb.sub.col_lower[0], nb.sub.col_upper[0]), (1.0, 1.0));
        assert_eq!(nb.sub.row_upper[1], 3.0 - improve);
        // Centred on the incumbent itself it is the neighbourhood `rins_with` builds.
        let same = rins_with(&lp, &[1.0, 0.5, 0.0], &centre, 1e-6, 0.5, MAX_FIXED_SHARE);
        assert_eq!(same.sub.row_upper[1], 4.0 - 0.5);
    }

    /// Maximising, the row is `−Σ c·x ≤ −(z + improve)`.
    #[test]
    fn rins_negates_the_row_of_a_maximised_objective() {
        let mut b = ModelBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 3.0, 0.0, 4.0);
        b.add_constraint("r", &[(x, 1.0)], f64::NEG_INFINITY, 3.5);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer];
        let nb = rins(&lp, &[3.5], &[2.0], 1e-6, 1.0);
        assert_eq!(nb.fixed, 0);
        assert_eq!(nb.sub.row_upper[1], -(6.0 + 1.0));
    }

    /// RENS fixes the integral LP values, boxes the fractional ones to their roundings, leaves the
    /// continuous column alone and appends no row.
    #[test]
    fn rens_fixes_the_integral_values_and_boxes_the_rest() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 9.0);
        let y = b.add_var("y", 1.0, 0.0, 9.0);
        let c = b.add_var("c", 1.0, 0.0, 9.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0), (c, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Integer, VarType::Continuous];
        let nb = rens(&lp, &[4.0, 2.4, 0.7], 1e-6);
        assert_eq!((nb.fixed, nb.integers), (1, 2));
        assert_eq!((nb.sub.col_lower[0], nb.sub.col_upper[0]), (4.0, 4.0));
        assert_eq!((nb.sub.col_lower[1], nb.sub.col_upper[1]), (2.0, 3.0));
        assert_eq!((nb.sub.col_lower[2], nb.sub.col_upper[2]), (0.0, 9.0));
        assert_eq!(nb.sub.num_rows(), 1);
    }

    /// Unboxed, RENS fixes the integral values and leaves a fractional general integer column its
    /// model bounds.
    #[test]
    fn unboxed_rens_leaves_the_fractional_columns_their_bounds() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 9.0);
        let y = b.add_var("y", 1.0, 0.0, 9.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 2];
        let nb = rens_with(&lp, &[4.0, 2.4], 1e-6, MAX_FIXED_SHARE, false);
        assert_eq!((nb.fixed, nb.agreed), (1, 1));
        assert_eq!((nb.sub.col_lower[0], nb.sub.col_upper[0]), (4.0, 4.0));
        assert_eq!((nb.sub.col_lower[1], nb.sub.col_upper[1]), (0.0, 9.0));
    }

    /// A lower cap frees more of the agreeing columns, and [`Neighbourhood::agreed_share`] keeps
    /// what the rule fixed before any were freed.
    #[test]
    fn a_lower_cap_frees_more_and_keeps_the_agreed_share() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..10)
            .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
            .collect();
        for j in 0..9 {
            b.add_constraint(
                format!("r{j}"),
                &[(x[j], 1.0), (x[j + 1], 1.0)],
                1.0,
                f64::INFINITY,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 10];
        let mut root = vec![1.0; 10];
        root[0] = 0.5;
        let nb = rens_with(&lp, &root, 1e-6, 0.4, true);
        assert_eq!((nb.fixed, nb.agreed, nb.integers), (4, 9, 10));
        assert!((nb.agreed_share() - 0.9).abs() < 1e-12);
    }

    /// The rate steps down after a neighbourhood with no point, drops the box, and stops at the
    /// least share; it steps up after a budget that ran out, up to its most; a point leaves it.
    #[test]
    fn the_fixing_rate_follows_what_the_sub_mip_met() {
        let mut rate = FixingRate::default();
        assert_eq!((rate.cap(), rate.boxed()), (MAX_FIXED_SHARE, true));
        rate.record(Outcome::Found);
        assert_eq!((rate.cap(), rate.boxed()), (MAX_FIXED_SHARE, true));
        rate.record(Outcome::Empty);
        assert!((rate.cap() - (MAX_FIXED_SHARE - RATE_STEP)).abs() < 1e-12);
        assert!(!rate.boxed(), "an empty neighbourhood drops the box");
        for _ in 0..20 {
            rate.record(Outcome::Empty);
        }
        assert_eq!(rate.cap(), MIN_FIXED_SHARE);
        rate.record(Outcome::BudgetOut);
        assert!((rate.cap() - (MIN_FIXED_SHARE + RATE_STEP)).abs() < 1e-12);
        for _ in 0..20 {
            rate.record(Outcome::BudgetOut);
        }
        assert_eq!(rate.cap(), RATE_MAX);
        assert!(!rate.boxed(), "the box stays dropped");
    }

    /// A neighbourhood fixing nearly everything is widened out from the free column through the
    /// rows it shares: a chain `x0 + x1 ≥ 1, x1 + x2 ≥ 1, …` over ten binaries with only `x0` free
    /// frees `x1` first, then `x2`, until at most 80 % are fixed.
    #[test]
    fn a_neighbourhood_that_fixes_nearly_everything_is_widened_along_the_rows() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..10)
            .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
            .collect();
        for j in 0..9 {
            b.add_constraint(
                format!("r{j}"),
                &[(x[j], 1.0), (x[j + 1], 1.0)],
                1.0,
                f64::INFINITY,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 10];
        // The incumbent and the LP agree everywhere but on x0. The cap is set here: 80 %.
        let mut root = vec![1.0; 10];
        root[0] = 0.5;
        let nb = rins_with(&lp, &root, &[1.0; 10], 1e-6, 0.5, 0.8);
        assert_eq!(nb.integers, 10);
        assert_eq!(nb.fixed, 8, "widened from 9 fixed to the 80 % ceiling");
        assert_eq!(
            (nb.sub.col_lower[1], nb.sub.col_upper[1]),
            (0.0, 1.0),
            "x1 shares r0 with x0"
        );
        assert_eq!(
            (nb.sub.col_lower[9], nb.sub.col_upper[9]),
            (1.0, 1.0),
            "x9 stays fixed"
        );
    }

    /// On a fixed-charge path the binaries share no row: each sits in its own linking row
    /// `x_k ≤ y_k`, and the flows meet in balance rows `x_k − x_{k+1} = 0`. Widening crosses the
    /// flows, freeing `y1` from the free `y0` by way of `x0` and `x1`.
    #[test]
    fn widening_crosses_continuous_columns() {
        let mut b = ModelBuilder::new();
        let y: Vec<_> = (0..10)
            .map(|k| b.add_var(format!("y{k}"), 1.0, 0.0, 1.0))
            .collect();
        let x: Vec<_> = (0..10)
            .map(|k| b.add_var(format!("x{k}"), 0.0, 0.0, 1.0))
            .collect();
        for k in 0..10 {
            b.add_constraint(
                format!("link{k}"),
                &[(x[k], 1.0), (y[k], -1.0)],
                f64::NEG_INFINITY,
                0.0,
            );
        }
        for k in 0..9 {
            b.add_constraint(
                format!("bal{k}"),
                &[(x[k], 1.0), (x[k + 1], -1.0)],
                0.0,
                0.0,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = [vec![VarType::Binary; 10], vec![VarType::Continuous; 10]].concat();
        // The incumbent and the LP agree on every binary but y0. The cap is set here: 80 %.
        let mut root = vec![1.0; 20];
        root[0] = 0.5;
        let nb = rins_with(&lp, &root, &[1.0; 20], 1e-6, 0.5, 0.8);
        assert_eq!(nb.integers, 10);
        assert_eq!(nb.fixed, 8, "widened from 9 fixed to the 80 % ceiling");
        assert_eq!(
            (nb.sub.col_lower[1], nb.sub.col_upper[1]),
            (0.0, 1.0),
            "y1 is reached through x0, bal0 and x1"
        );
        assert_eq!(
            (nb.sub.col_lower[9], nb.sub.col_upper[9]),
            (1.0, 1.0),
            "y9 stays fixed"
        );
    }

    /// Integral costs on integer columns allow a whole unit; a cost on a continuous column does not.
    #[test]
    fn the_improvement_is_a_unit_only_for_an_integral_objective() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 2.0, 0.0, 4.0);
        let y = b.add_var("y", 0.0, 0.0, 4.0);
        b.add_constraint("r", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer, VarType::Continuous];
        assert!((improvement(&lp, &[3.0, 0.5], 1e-6) - (1.0 - 1e-6)).abs() < 1e-12);
        lp.obj[1] = 0.5;
        assert!((improvement(&lp, &[3.0, 0.5], 1e-6) - 1e-6 * 6.25).abs() < 1e-12);
    }

    #[test]
    fn the_time_budget_is_a_share_of_what_is_left_under_a_cap() {
        assert_eq!(time_budget(None, TIME_SHARE), TIME_CAP);
        let left = TIME_CAP;
        let share = time_budget(Some(left), TIME_SHARE);
        assert!(share > 0.0 && share < left, "{share} of {left} left");
        assert!(
            time_budget(Some(left / 2.0), TIME_SHARE) < share,
            "less left, less budget"
        );
        assert_eq!(time_budget(Some(1e6), TIME_SHARE), TIME_CAP);
    }
}
