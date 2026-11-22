//! **Instance-adaptive units** — a knob's value chosen **once per solve** from the model's own
//! shape, by a small decision tree fitted offline on a synthetic corpus and exported here as
//! **generated Rust**. The solver binary carries no inference dependency, and a decision costs a
//! handful of integer reads and comparisons.
//!
//! Two contracts every unit holds:
//!
//! - **Feature identity.** Features are computed in-process at the point the knob is set, from the
//!   same quantities the training rows recorded (the solver's own `stats.*` output) — one
//!   implementation of the truth, so training and inference cannot drift.
//! - **Fitted on a synthetic corpus, never on the benchmark sets.** A unit ships default off and
//!   becomes an einheit default only when it is measured faster than the default on held-out models
//!   in every routing direction.
//!
//! The units are [`dse_batch`], routing the DSE-weight recompute through the batched B⁻ᵀ row-norms
//! kernel or the per-row BTRAN recompute (its own crossover); [`refactor_clock`], choosing the
//! synthetic refactorize clock's α per instance; [`slipstream`], deciding whether the slipstream
//! configuration's members clear their size crossover; and [`compound`] choosing the dual pricer —
//! steepest-edge or Devex — before the first pivot.
// The units are [`dse_batch`], routing the DSE-weight recompute through the batched B⁻ᵀ
// row-norms kernel or the per-row BTRAN carry (its own crossover); [`refactor_clock`],
// choosing the synthetic refactorize clock's α per instance; [`slipstream`], deciding
// whether the slipstream configuration's members clear their size crossover; and [`compound`]
// choosing the dual pricer — steepest-edge or Devex — before the first pivot.
// **Instance-adaptive units** — a knob's value chosen **once per solve** from the model's own
// shape, by a small decision tree fitted offline on a
// forge synthetic corpus and exported here as **generated Rust**. The solver binary carries no
// inference dependency, and a decision costs a handful of integer reads and comparisons.
//
// - **Fit on forge, promote on the committed public suites** (ADR 0025 (`forge`: a standalone synthetic-instance library, calibrated against einheit's own wall, that may never be a gate)). A unit ships default-off
//   and becomes an einheit default only by the lever-promotion protocol: held-out falsification in
//   every routing direction (zero false positives on the tuning set is not upside
//   validation) plus the ship-gate at the unit's pre-registered prize tier (ADR 0027 (an instance-adaptive unit ships at its pre-registered prize tier, with Sprint no-regression)).

mod compound_tree;
mod dse_batch_tree;
mod dualize_tree;
mod ft_chain_tree;
mod refactor_clock_tree;
mod slipstream_tree;

use crate::lp::basis::DEFAULT_REFACTOR_CLOCK_ALPHA;

/// **Whether [`dse_batch`] is on by default** — the one place einheit's default for this knob is
/// stated. `false`: the unit is reachable only through its explicit option. It becomes `true` only
/// by an ADR recording that it is faster than the default.
// **Whether [`dse_batch`] is on by default** — the one place einheit's default for this knob is
// stated. `false`: the unit is a parked investment (the verdict — every ship-gate refused
// under the current gate; too challenging for now, standing for the future) and is reachable only
// through its explicit option, so experiments and re-races can still run it. Flips to `true` by an
// ADR recording a ship-gate win, exactly as any other lever earns its default.
pub const DSE_BATCH_DEFAULT: bool = false;

/// **Whether [`refactor_clock`] is on by default** — the same contract as [`DSE_BATCH_DEFAULT`].
// **Whether [`refactor_clock`] is on by default** — the same contract as
// [`DSE_BATCH_DEFAULT`]. `false` until an ADR records a ship-gate win at the unit's pre-registered
// prize tier (Cruise, ADR 0027 (an instance-adaptive unit ships at its pre-registered prize tier, with Sprint no-regression)) **and** Sprint no-regression.
pub const REFACTOR_CLOCK_DEFAULT: bool = false;

/// **Whether [`compound`] is on by default** — the same contract as [`REFACTOR_CLOCK_DEFAULT`].
// **Whether [`compound`] is on by default** — the same contract as
// [`REFACTOR_CLOCK_DEFAULT`]. `false` until an ADR records a ship-gate win at the unit's
// pre-registered prize tier (Cruise, ADR 0027 (an instance-adaptive unit ships at its pre-registered prize tier, with Sprint no-regression)) **and** Sprint no-regression.
pub const COMPOUND_DEFAULT: bool = false;
/// The compiled default of the **FT-chain route** ([`ft_chain`]) — `false`: every instance runs the
/// shipped clock and scheme.
// The compiled default of the **FT-chain route** ([`ft_chain`]) — `false`: the carry runs the
// shipped clock and scheme on every instance. A race arm until the ship-gate says otherwise.
pub const FT_CHAIN_DEFAULT: bool = false;
/// The compiled default of the **dualize route** ([`dualize`]) — `false`: every model is solved as
/// given.
// The compiled default of the **dualize route** ([`dualize`]) — `false`: the carry solves every
// model as given. A race arm until the ship-gate says otherwise.
pub const DUALIZE_DEFAULT: bool = false;
/// Whether [`dualize`]'s tree is a fitted artifact (`true`) or the pre-fit placeholder that
/// routes every instance to the primal (`false`). The CLI refuses to arm the route while it is
/// `false`, so a placeholder can never be mistaken for a decision.
pub const DUALIZE_FITTED: bool = true;

/// The **solve-time model dimensions** every unit's features derive from: the model exactly as the
/// solve entry receives it (post-presolve in the presolved pipelines), the same model whose basis
/// the routed kernel will factor.
///
/// One struct rather than one per unit: the raw dimensions are the same three integers for every
/// knob, and *which* derived axes a unit reads is a property of its fitted tree — recorded in the
/// generated artifact, not in the type. That keeps the training-side derivation (`adaptive.units`)
/// the single place a unit's axes are declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelDims {
    /// Constraint rows `m` of the solve-time model.
    pub rows: usize,
    /// Structural columns `n` of the solve-time model.
    pub cols: usize,
    /// Constraint-matrix nonzeros of the solve-time model.
    pub nnz: usize,
    /// The largest row degree — the densest single constraint.
    pub row_nnz_max: usize,
    /// The 95th-percentile row degree (nearest-rank), `row_nnz_max`'s robust sibling.
    pub row_nnz_p95: usize,
    /// The largest column degree — the deepest single column.
    pub col_nnz_max: usize,
    /// The 95th-percentile column degree (nearest-rank).
    pub col_nnz_p95: usize,
    /// How many structural columns share their objective coefficient with at least one other
    /// column — a tie/degeneracy proxy, counted rather than shared so every field stays integral
    /// (and the struct stays `Eq`). Read it as a share through
    /// [`dup_obj_share`](Self::dup_obj_share).
    pub dup_obj_cols: usize,
    /// Rows whose lower and upper bound coincide — equality constraints. Their logical is fixed,
    /// so every one is a permanently degenerate basic slot. Read as
    /// [`eq_row_share`](Self::eq_row_share).
    pub eq_rows: usize,
    /// Rows carrying a finite bound of exactly zero. Over non-negative columns such a row pins its
    /// logical at zero. Read as [`zero_rhs_row_share`](Self::zero_rhs_row_share).
    pub zero_rhs_rows: usize,
    /// Rows already sitting on one of their bounds at the **initial nonbasic point** — the
    /// all-logical basis with each structural at the bound the solve starts it from. The direct
    /// count of degenerate basic slots the dual simplex begins with. Read as
    /// [`degen_start_row_share`](Self::degen_start_row_share).
    pub degen_start_rows: usize,
    /// Rows whose initial activity lies strictly **outside** their box — primal-infeasible at the
    /// starting point rather than degenerate on a bound. Read as
    /// [`infeas_start_row_share`](Self::infeas_start_row_share).
    ///
    /// The counterpart [`degen_start_rows`](Self::degen_start_rows) needs to be a usable axis at
    /// all. That count is `0` for two structurally *opposite* models — a set covering
    /// whose `>= 1` rows all start at activity `0` (maximally infeasible) and a `<=` model with
    /// positive right-hand sides (strictly feasible, nothing on a bound) — so a split on
    /// "degenerate start ≈ 0" cannot tell the hard regime from the trivial one. This separates
    /// them, and it names the quantity the dual pricer's own comparison ranges over: CHUZR scores
    /// `Δᵢ²/wᵢ` across exactly the primal-infeasible basic rows, so this is the size of the
    /// candidate set an approximate edge weight has to rank — the mechanism by which Devex's
    /// approximation costs iterations.
    pub infeas_start_rows: usize,
    /// Structural columns with a zero objective coefficient. Reduced costs start at `c`, so this
    /// is the initial *dual*-degenerate share. Read as
    /// [`zero_obj_col_share`](Self::zero_obj_col_share).
    pub zero_obj_cols: usize,
}

/// Relative slack within which an initial basic logical counts as sitting *on* its bound for
/// [`ModelDims::degen_start_rows`]. Wide enough that accumulated round-off in the activity sum does
/// not hide a structurally degenerate row, far tighter than any modelled slack.
const DEGEN_START_TOL: f64 = 1e-9;

/// The nearest-rank `q`-quantile of an ascending slice; `0` for an empty one.
fn quantile(sorted: &[usize], q: f64) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let rank = (q * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

impl ModelDims {
    /// The dimensions and cheap structure of a model, read at the solve entry (the point the knob
    /// is set). One `O(nnz + n log n)` pass, once per solve, and only on a path that asked for it
    /// — a solve with no instance-adaptive unit armed never calls this.
    #[must_use]
    pub fn of(lp: &crate::lp::Model) -> Self {
        let (rows, cols) = (lp.num_rows(), lp.num_cols());

        // Column degrees come straight off the CSC pointers; row degrees need one histogram pass.
        let mut col_deg: Vec<usize> = (0..cols)
            .map(|j| lp.col_ptr[j + 1] - lp.col_ptr[j])
            .collect();
        let mut row_deg = vec![0usize; rows];
        for &i in &lp.row_idx {
            row_deg[i] += 1;
        }
        col_deg.sort_unstable();
        row_deg.sort_unstable();

        // Objective-coefficient ties, keyed on the bit pattern so `-0.0` and `NaN` behave as the
        // pricing comparison does rather than as `f64: Eq` refuses to.
        let mut bits: Vec<u64> = lp.obj.iter().map(|c| c.to_bits()).collect();
        bits.sort_unstable();
        let mut dup_obj_cols = 0usize;
        let mut run = 1usize;
        for k in 1..=bits.len() {
            if k < bits.len() && bits[k] == bits[k - 1] {
                run += 1;
            } else {
                if run > 1 {
                    dup_obj_cols += run;
                }
                run = 1;
            }
        }

        // Degeneracy proxies. The activity pass mirrors `init_nonbasic_at_bounds`: each
        // structural starts at its lower bound when finite, else its upper, else zero — so the
        // initial basic logical of row `i` is exactly that point's row activity, and comparing it
        // against the row's own box counts the degenerate basic slots the solve begins with.
        let mut activity = vec![0.0; rows];
        for j in 0..cols {
            let x = if lp.col_lower[j].is_finite() {
                lp.col_lower[j]
            } else if lp.col_upper[j].is_finite() {
                lp.col_upper[j]
            } else {
                0.0
            };
            if x == 0.0 {
                continue; // the overwhelmingly common case — no scatter to pay for
            }
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                activity[lp.row_idx[k]] += lp.val[k] * x;
            }
        }
        let (mut eq_rows, mut zero_rhs_rows, mut degen_start_rows) = (0usize, 0usize, 0usize);
        let mut infeas_start_rows = 0usize;
        for ((&s, &low), &high) in activity.iter().zip(&lp.row_lower).zip(&lp.row_upper) {
            if low == high {
                eq_rows += 1;
            }
            if (low.is_finite() && low == 0.0) || (high.is_finite() && high == 0.0) {
                zero_rhs_rows += 1;
            }
            let tol = DEGEN_START_TOL * (1.0 + s.abs());
            let on_bound = |bound: f64| bound.is_finite() && (s - bound).abs() <= tol;
            if on_bound(low) || on_bound(high) {
                degen_start_rows += 1;
            } else if s < low - tol || s > high + tol {
                // Strictly outside the box, and the `else` matters: the on-bound test wins ties, so
                // a row within `tol` of a bound is degenerate rather than infeasible and the two
                // counts can never both claim the same row.
                infeas_start_rows += 1;
            }
        }

        Self {
            rows,
            cols,
            nnz: lp.nnz(),
            row_nnz_max: row_deg.last().copied().unwrap_or(0),
            row_nnz_p95: quantile(&row_deg, 0.95),
            col_nnz_max: col_deg.last().copied().unwrap_or(0),
            col_nnz_p95: quantile(&col_deg, 0.95),
            dup_obj_cols,
            eq_rows,
            zero_rhs_rows,
            degen_start_rows,
            infeas_start_rows,
            zero_obj_cols: lp.obj.iter().filter(|c| **c == 0.0).count(),
        }
    }

    /// The share of columns whose objective coefficient is shared with another column; `0.0` for a
    /// columnless model. The tie proxy of the refactorize-clock router — repeated
    /// objective coefficients produce pricing ties, ties mean more pivots per unit of objective
    /// progress, and that accelerates eta accumulation at fixed size.
    #[must_use]
    pub fn dup_obj_share(&self) -> f64 {
        if self.cols == 0 {
            0.0
        } else {
            self.dup_obj_cols as f64 / self.cols as f64
        }
    }

    /// The share of rows that are equalities; `0.0` for a rowless model.
    #[must_use]
    pub fn eq_row_share(&self) -> f64 {
        self.row_share(self.eq_rows)
    }

    /// The share of rows carrying a finite bound of exactly zero; `0.0` for a rowless model.
    #[must_use]
    pub fn zero_rhs_row_share(&self) -> f64 {
        self.row_share(self.zero_rhs_rows)
    }

    /// The share of rows whose initial basic logical already sits on a bound — the primal
    /// degeneracy the solve starts from; `0.0` for a rowless model.
    #[must_use]
    pub fn degen_start_row_share(&self) -> f64 {
        self.row_share(self.degen_start_rows)
    }

    /// Columns per row — the model's aspect. `< 1` is tall (few columns competing to enter against
    /// many rows), `> 1` is wide; `0.0` for a rowless model.
    ///
    /// Present because an axis-aligned tree **cannot form it** from `rows` and `cols`, the same
    /// argument [`row_nnz_mean`](Self::row_nnz_mean) carries, so it is new information rather than
    /// a restatement of two axes already in the vector. Offered to the fit as a candidate, not as a
    /// mechanism claim: the suggestion behind it is that a tall model gives every leaving-row choice
    /// more consequence, because few columns are available to enter, while a wide column-redundant
    /// model has many near-equivalent moves and cheap choice quality.
    #[must_use]
    pub fn aspect(&self) -> f64 {
        if self.rows == 0 {
            return 0.0;
        }
        self.cols as f64 / self.rows as f64
    }

    /// The share of rows starting strictly outside their box — the primal *infeasibility* the
    /// solve starts from, disjoint from
    /// [`degen_start_row_share`](Self::degen_start_row_share); `0.0` for a rowless model.
    #[must_use]
    pub fn infeas_start_row_share(&self) -> f64 {
        self.row_share(self.infeas_start_rows)
    }

    /// The share of structural columns with a zero objective coefficient — the initial dual
    /// degeneracy; `0.0` for a columnless model.
    #[must_use]
    pub fn zero_obj_col_share(&self) -> f64 {
        if self.cols == 0 {
            0.0
        } else {
            self.zero_obj_cols as f64 / self.cols as f64
        }
    }

    /// A row count as a share of `rows`, guarding the rowless model.
    fn row_share(&self, count: usize) -> f64 {
        if self.rows == 0 {
            0.0
        } else {
            count as f64 / self.rows as f64
        }
    }

    /// Constraint-matrix density `nnz / (rows · cols)`; `0.0` for a degenerate empty model.
    #[must_use]
    pub fn density(&self) -> f64 {
        let cells = self.rows.saturating_mul(self.cols);
        if cells == 0 {
            0.0
        } else {
            self.nnz as f64 / cells as f64
        }
    }

    /// Mean nonzeros per column `nnz / cols`; `0.0` for a columnless model. The routing axis for
    /// [`dse_batch`]: the batched-vs-per-row DSE recompute trade rides on BTRAN fill, which column
    /// depth tracks where raw density does not.
    // Mean nonzeros per column `nnz / cols`; `0.0` for a columnless model. The mechanism-true
    // routing axis for [`dse_batch`]: the batched-vs-per-row DSE recompute trade rides
    // on BTRAN fill, which column depth tracks where raw density does not — the suite's
    // ~1%-density industrial LPs carry 4–15 nnz/col, forge's network flows 2–3 at the same
    // density.
    #[must_use]
    pub fn col_nnz_mean(&self) -> f64 {
        if self.cols == 0 {
            0.0
        } else {
            self.nnz as f64 / self.cols as f64
        }
    }

    /// Mean nonzeros per row `nnz / rows`; `0.0` for a rowless model. [`refactor_clock`]'s added
    /// axis: the clock's trigger is `eta-file nnz > α × base fill`, so what it balances is
    /// eta growth (which column depth tracks) against base fill (which mean row degree tracks —
    /// how far each pivot row spreads fill during elimination). An axis-aligned tree cannot form
    /// this ratio out of `nnz` and `rows`, so it is new information rather than a restatement.
    #[must_use]
    pub fn row_nnz_mean(&self) -> f64 {
        if self.rows == 0 {
            0.0
        } else {
            self.nnz as f64 / self.rows as f64
        }
    }
}

/// Whether every axis lies inside the box `[lo[i], hi[i]]`.
fn within<const N: usize>(v: &[f64; N], lo: &[f64; N], hi: &[f64; N]) -> bool {
    v.iter()
        .zip(lo.iter().zip(hi.iter()))
        .all(|(x, (low, high))| *x >= *low && *x <= *high)
}

/// Whether the axes lie inside **some** per-family evidence box a deviating leaf carries.
///
/// A generated tree honors a deviation from the shipped constant only when this holds — evidence
/// generalizes around each contributing family's observed region, the gaps between families stay
/// silence, and outside every box the unit ships the constant rather than extrapolate.
///
/// Every axis of the fitted feature vector is fenced although not all are algebraically
/// independent: on a bounding box the determined axes carry the evidence set's correlation
/// structure and can alone exclude a point every independent axis admits, so dropping them would
/// *widen* the fence.
// A generated tree honors a deviation from the shipped constant only when this holds — evidence
// generalizes around each contributing family's observed region, the gaps between families stay
// silence, and outside every box the unit ships the constant rather than extrapolate (the
// v4 ship-gate misroutes were exactly such extrapolations on the `col_nnz_mean` axis).
fn within_any<const N: usize>(v: &[f64; N], boxes: &[([f64; N], [f64; N])]) -> bool {
    boxes.iter().any(|(lo, hi)| within(v, lo, hi))
}

/// `true` routes the DSE-weight recompute through the batched B⁻ᵀ row-norms kernel (the shipped
/// default), `false` through the per-row BTRAN recompute. The decision is the fitted tree in
/// `dse_batch_tree` (generated — see its provenance header); the aim is to avoid the slowdown the
/// batched kernel causes on tiny instances while keeping it everywhere it helps.
// `true` routes the DSE-weight recompute through the batched B⁻ᵀ row-norms kernel (the
// shipped default), `false` through the per-row BTRAN carry. The decision is the fitted tree in
// `dse_batch_tree` (generated — see its provenance header); the prize is reclaiming the
// tiny-instance regression the static default pays while keeping the batched win everywhere it is
// real.
#[must_use]
pub fn dse_batch(features: &ModelDims) -> bool {
    dse_batch_tree::route(features)
}

/// The α an instance is routed to by [`refactor_clock`].
///
/// Three classes: the shipped constant, a twice-as-eager clock, and the clock disarmed. Different
/// models are fastest under different classes, so no single α serves them all.
// Three classes, exactly the arms the corpus measured and the per-instance oracle audit
// scored: the shipped constant, a twice-as-eager clock, and the clock disarmed. Audit 3 measured
// a 0.9173 per-instance oracle over these three on the Cruise cross-section — 25fv47 −22% and
// greenbea −10% at α = 1.0; sctap2 −11%, roll3000 −9% and degen3 −7.5% disarmed; 80bau3b and
// csched007 keeping the constant. No single α collects that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefactorClockRoute {
    /// Disarm the synthetic clock: the eta-count budget and the residual trigger alone.
    Off,
    /// The eager setting, α = [`EAGER_REFACTOR_CLOCK_ALPHA`].
    // The eager arm, α = [`EAGER_REFACTOR_CLOCK_ALPHA`].
    Alpha1,
    /// The shipped constant, α = the compiled `DEFAULT_REFACTOR_CLOCK_ALPHA`.
    Carry,
}

/// The eager setting's α — the value the training corpus measured as the `alpha1` class, named here
/// so the generated tree carries no magic number and the value cannot drift from what was measured.
// The eager arm's α — the value the training corpus measured as the `alpha1` class, named here so
// the generated tree carries no magic number and the arm cannot drift from what was measured.
pub const EAGER_REFACTOR_CLOCK_ALPHA: f64 = 1.0;

impl RefactorClockRoute {
    /// The α to hand the basis; `None` disarms the clock.
    #[must_use]
    pub fn alpha(self) -> Option<f64> {
        match self {
            Self::Off => None,
            Self::Alpha1 => Some(EAGER_REFACTOR_CLOCK_ALPHA),
            Self::Carry => Some(DEFAULT_REFACTOR_CLOCK_ALPHA),
        }
    }
}

/// Which synthetic refactorize clock α this instance should run under. The decision is the fitted
/// tree in `refactor_clock_tree` (generated — see its provenance header). The prize is
/// the per-instance oracle audit's measured heterogeneity: different instances want genuinely
/// different refactorize cadences, and the spread is large.
#[must_use]
pub fn refactor_clock(features: &ModelDims) -> RefactorClockRoute {
    refactor_clock_tree::route(features)
}

/// Whether the **slipstream configuration's members engage** on this instance — `true` runs the
/// sparse CHUZR and the sparse `x_B` fold, `false` runs the defaults.
///
/// The mechanism the route keys on is a size crossover, not a family: both members replace a
/// declared-dense `0..m` pass with work proportional to a sparse support, and both pay a fixed
/// per-pivot maintenance cost for the privilege (the CHUZR infeasibility set's insert/erase, the
/// fold's support walk). The saving grows with `m`; the cost does not. Below the crossing the
/// members cost more than they save.
///
/// Routing out restores the compiled member defaults, so a routed-out solve is a default solve —
/// see [`crate::lp::simplex::Options::slipstream_by_size`].
// The mechanism the route keys on is a size crossover, not a family: both members replace a
// declared-dense `0..m` pass with work proportional to a sparse support, and both pay a fixed
// per-pivot maintenance cost for the privilege (the CHUZR infeasibility set's insert/erase, the
// fold's support walk). The saving grows with `m`; the cost does not. Below the crossing the arm
// is a tax — which is exactly what the 20-cycle gate measured as formal LOSSes on the small-model
// legs while the node leg won at both tiers.
// Whether the **slipstream configuration's members engage** on this instance (increment 6) —
// `true` runs the sparse CHUZR and the sparse `x_B` fold, `false` runs the carry.
//
// Routing OUT restores the compiled member defaults, so a routed-out solve *is* the carry — see
// [`crate::lp::simplex::Options::slipstream_by_size`].
#[must_use]
pub fn slipstream(features: &ModelDims) -> bool {
    slipstream_tree::route(features)
}

/// Which **compound** — which dual pricer — an instance is routed to by [`compound`]. The
/// pricer is chosen once, before the solve, and used for the whole solve. [`Hard`](Self::Hard) is
/// dual steepest-edge, costly every pivot (a second FTRAN, `τ = B⁻¹ρ`) and accurate to the end;
/// [`Soft`](Self::Soft) is dual Devex, cheap every pivot with weights that degrade.
///
/// **The mechanism.** Devex wins on an instance exactly when
///
/// ```text
/// (τ-FTRAN tax removed per pivot)  >  (extra pivots Devex takes) × (per-pivot cost)
/// ```
///
/// and the two sides are separately observable. The mid-solve affordability criterion scores **only
/// the first term** — its inputs are result-density EWMAs, all of them measures of how expensive
/// the `τ` solve is relative to the other two solves. So it cannot tell a model where switching to
/// Devex helps from one where the switch costs more than it saves, when both have an expensive `τ`
/// solve. This pre-solve route exists to score the second term as well — the penalty is a property
/// of `A`, `c` and the bounds (objective ties and starting degeneracy), all readable before the
/// first pivot.
///
/// **Decided once and held**, because a reference-framework pricer cannot be entered mid-solve:
/// switching to Devex partway through a solve can cost far more than starting on it. The route is
/// therefore chosen before the solve and never revisited.
// and the two sides are separately observable. The mid-solve affordability criterion scores
// **only the first term** — its inputs are result-density EWMAs, all of them measures of how
// expensive the `τ` solve is relative to the other two solves. That is why it fires correctly on
// fastxgemm-n2r6s0t2 and CMS750_4, where Devex from pivot 0 wins 0.83× and 0.648×, and **also**
// fires on seymour, where Devex loses 1.98×: seymour has the big tax *and* the big penalty, and a
// tax-only criterion cannot tell it from the other two. This pre-solve route exists to score the
// second term as well — the penalty is a property of `A`, `c` and the bounds (objective ties and
// starting degeneracy), all readable before the first pivot.
// **Decided once and held.** Not a preference for a coarse cadence: a measurement establishes that
// a reference-framework pricer *cannot* be entered mid-solve — entering Devex at pivot 525 on
// fastxgemm-n2r6s0t2 costs 11.2× the carry's wall while entering it at pivot 0 wins at 0.80×. The
// grid is the only place this choice can be made, so it is made there and never revisited.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompoundRoute {
    /// The **hard** compound — [`EdgeWeightMode::DualSteepestEdge`], einheit's shipped pricer and
    /// this unit's default class. Costly per pivot, holds its accuracy.
    ///
    /// [`EdgeWeightMode::DualSteepestEdge`]: crate::lp::simplex::EdgeWeightMode::DualSteepestEdge
    // The **hard** compound — [`EdgeWeightMode::DualSteepestEdge`], einheit's shipped pricer and
    // this unit's carry class. Costly per pivot, holds its accuracy.
    Hard,
    /// The **soft** compound — [`EdgeWeightMode::DualDevex`]. Cheap per pivot (no `τ` solve, no
    /// exact recompute), weights degrade and the framework restarts instead of repairing them.
    ///
    /// [`EdgeWeightMode::DualDevex`]: crate::lp::simplex::EdgeWeightMode::DualDevex
    Soft,
}

impl CompoundRoute {
    /// The [`EdgeWeightMode`](crate::lp::simplex::EdgeWeightMode) to run the solve under.
    #[must_use]
    pub fn edge_weight(self) -> crate::lp::simplex::EdgeWeightMode {
        match self {
            Self::Hard => crate::lp::simplex::EdgeWeightMode::DualSteepestEdge,
            Self::Soft => crate::lp::simplex::EdgeWeightMode::DualDevex,
        }
    }
}

/// Which dual pricer this instance should run under, decided before the first pivot.
///
/// The trade the route decides is the two-term one in [`CompoundRoute`]: the `τ`-FTRAN tax
/// steepest-edge pays every pivot against the extra pivots Devex's approximate weights cost on
/// *this* model. The tax side scales with the model's size and fill; the penalty side is what the
/// density-only criterion is blind to.
///
/// **No mechanism is claimed for which axis carries the penalty side.** Start-infeasibility was the
/// obvious candidate, on the argument that CHUZR ranks exactly the primal-infeasible rows, but
/// models at the same start-infeasibility go both ways. The axes below are candidates the fit may
/// split on, and the decision is the fitted tree in `compound_tree` — see its provenance header.
// **No mechanism is claimed for which axis carries the penalty side.** The pre-registered candidate
// — start-infeasibility, on the argument that CHUZR ranks exactly the primal-infeasible rows — was
// *measured and refuted*: `seymour` and forge's `crew-pairing` both sit at
// `infeas_start_row_share = 1.000` with opposite verdicts, and the corpus's worst Devex loser sits
// at `0.000`. The axes below are candidates the fit may split on, and the decision is the fitted
// tree in `compound_tree` — see its provenance header.
#[must_use]
pub fn compound(features: &ModelDims) -> CompoundRoute {
    compound_tree::route(features)
}

/// Which **form** the solve runs on, routed by [`dualize`]: the model as given, or its LP dual
/// ([`crate::lp::simplex::solve_dualized`]) — the dualizer variant whose basis is one row per primal
/// column, worth 0.36 on support10 and 0.13 on fastxgemm at their roots and 7.6× *against* on
/// supportcase40, so a decision the model's shape has to take per instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualizeRoute {
    /// Solve the model as given — the shipped default.
    // Solve the model as given — the shipped carry.
    Primal,
    /// Solve the LP dual and map back.
    Dual,
}

/// The dualize route's decision for one solve-time model — the model **before** the dualizer
/// transforms it (post-presolve, pre-scaling), the coordinates the training rows were measured
/// in. The decision is the fitted tree in `dualize_tree` — see its provenance header.
#[must_use]
pub fn dualize(features: &ModelDims) -> DualizeRoute {
    dualize_tree::route(features)
}

/// The **FT-chain route** — which refactor-clock × FT-update-scheme pair this instance's solve
/// runs under, chosen once before the solve and used for all of it.
///
/// Both knobs act on the same object, the Forrest-Tomlin eta chain between refactorizations: the
/// clock bounds how long the chain may grow before a from-scratch factorization resets it, the
/// scheme decides what each link costs to apply. As constants, each alternative is faster on
/// node-shaped models and slower on dense ones, which is the shape an instance-adaptive decision is
/// for. `Carry` is the shipped pair and resolves to the compiled defaults themselves, never to a
/// copy of their values.
// Both knobs act on the same object, the Forrest-Tomlin eta chain between refactorizations: the
// clock bounds how long the chain may grow before a from-scratch factorization resets it, the
// scheme decides what each link costs to apply. Measured as constants against the shipped carry,
// each split the goal tier the same way — the node-shaped leg wins, the dense leg loses — which is
// the shape an instance-adaptive decision is for. `Carry` is the shipped pair and resolves to the
// compiled defaults themselves, never to a copy of their values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FtChainRoute {
    /// The shipped pair: the synthetic clock at the compiled default α (`2.0`) and the
    /// sequence-anchored update scheme.
    #[default]
    Carry,
    /// The synthetic refactorize clock disarmed; the chain grows until the eta budget or a
    /// residual trigger refactorizes.
    ClockOff,
    /// The sequence-end delete/append update kernel
    /// ([`Options::ft_scheme_append`](crate::lp::simplex::Options::ft_scheme_append)), under the
    /// shipped clock.
    Append,
}

impl FtChainRoute {
    /// The routed synthetic-clock α — `None` disarms the clock, exactly as `lp.simplex.factorization.rebuild.fill_clock = "off"`.
    #[must_use]
    pub fn alpha(self) -> Option<f64> {
        match self {
            Self::ClockOff => None,
            Self::Carry | Self::Append => Some(DEFAULT_REFACTOR_CLOCK_ALPHA),
        }
    }

    /// Whether the routed pair runs the append update scheme.
    #[must_use]
    pub fn append(self) -> bool {
        matches!(self, Self::Append)
    }

    /// The class's integer id — the dataset's class order (`carry`, `clock_off`, `append`), so a
    /// stats line can carry the route as a number.
    #[must_use]
    pub fn class_id(self) -> u8 {
        match self {
            Self::Carry => 0,
            Self::ClockOff => 1,
            Self::Append => 2,
        }
    }
}

/// Which FT-chain pair this instance's solve runs under — the fitted tree in `ft_chain_tree` over
/// the refactor-clock unit's eleven features (the chain's fill drivers: base fill from the row
/// degree tail, eta fill from the column degree tail, pivots per unit progress from objective
/// ties); see the tree's provenance header for the dataset and fit it was drawn from.
#[must_use]
pub fn ft_chain(features: &ModelDims) -> FtChainRoute {
    ft_chain_tree::route(features)
}

#[cfg(test)]
mod tests {
    use super::{CompoundRoute, ModelDims};
    use crate::lp::{Options, Sense};
    use crate::model::ModelBuilder;

    /// The degeneracy proxies on a model built to make each one answer differently: one
    /// equality row, one row at a zero right-hand side, one row a shifted start point puts *on*
    /// its bound although its bound is not zero, and one row the start point leaves interior.
    #[test]
    fn degeneracy_proxies_count_the_starting_degeneracy() {
        let mut b = ModelBuilder::new().named("degen-proxies");
        b.sense(Sense::Minimize);
        // x starts at its lower bound 2 (finite lower wins); y and z start at 0.
        let x = b.add_var("x", 1.0, 2.0, 10.0);
        let y = b.add_var("y", 0.0, 0.0, f64::INFINITY);
        let z = b.add_var("z", 0.0, 0.0, f64::INFINITY);
        // activity 2 against an equality at 2 — equality, non-zero rhs, and degenerate at start.
        b.add_constraint("eq", &[(x, 1.0)], 2.0, 2.0);
        // activity 0 against [0, inf) — zero rhs and degenerate at start, not an equality.
        b.add_constraint("zero", &[(y, 1.0), (z, 1.0)], 0.0, f64::INFINITY);
        // activity 2 against [-inf, 5] — nothing: interior, non-zero bound, inequality.
        b.add_constraint("interior", &[(x, 1.0)], f64::NEG_INFINITY, 5.0);
        let lp = b.build().expect("model builds");

        let d = ModelDims::of(&lp);
        assert_eq!(d.eq_rows, 1, "only the equality row");
        assert_eq!(d.zero_rhs_rows, 1, "only the row with a bound at zero");
        assert_eq!(
            d.degen_start_rows, 2,
            "the equality and the zero row start on a bound; the interior row does not"
        );
        assert_eq!(d.zero_obj_cols, 2, "y and z carry no objective coefficient");

        assert!((d.eq_row_share() - 1.0 / 3.0).abs() < 1e-12);
        assert!((d.degen_start_row_share() - 2.0 / 3.0).abs() < 1e-12);
        assert!((d.zero_obj_col_share() - 2.0 / 3.0).abs() < 1e-12);
    }

    /// The distinction `infeas_start_rows` exists to draw: two models that
    /// `degen_start_rows` cannot tell apart, because neither has a single row *on* a bound.
    // A set covering starts maximally primal-infeasible — the regime where an exact edge weight
    // governs which row leaves and Devex mis-prices. A `<=` model with positive right-hand sides
    // starts strictly feasible — the trivial case. Both read `degen_start_row_share == 0`, and
    // six of forge's eleven families emit the second shape, so a route splitting on that axis
    // alone would put the hard regime and the trivial one on the same side.
    #[test]
    fn infeasible_and_degenerate_starts_are_told_apart() {
        // A set covering: `y + z >= 1` with both columns at 0 — activity 0, strictly below.
        let mut b = ModelBuilder::new().named("covering");
        b.sense(Sense::Minimize);
        let y = b.add_var("y", 1.0, 0.0, f64::INFINITY);
        let z = b.add_var("z", 1.0, 0.0, f64::INFINITY);
        b.add_constraint("cover1", &[(y, 1.0), (z, 1.0)], 1.0, f64::INFINITY);
        b.add_constraint("cover2", &[(y, 1.0)], 1.0, f64::INFINITY);
        let covering = ModelDims::of(&b.build().expect("covering model builds"));

        // The trivial shape: `<=` with a positive right-hand side — activity 0, strictly inside.
        let mut b = ModelBuilder::new().named("slack");
        b.sense(Sense::Minimize);
        let y = b.add_var("y", 1.0, 0.0, f64::INFINITY);
        let z = b.add_var("z", 1.0, 0.0, f64::INFINITY);
        b.add_constraint("cap1", &[(y, 1.0), (z, 1.0)], f64::NEG_INFINITY, 5.0);
        b.add_constraint("cap2", &[(y, 1.0)], f64::NEG_INFINITY, 5.0);
        let slack = ModelDims::of(&b.build().expect("slack model builds"));

        assert_eq!(
            covering.degen_start_rows, 0,
            "no covering row sits ON a bound"
        );
        assert_eq!(
            slack.degen_start_rows, 0,
            "no slack row sits ON a bound either"
        );
        assert!(
            (covering.degen_start_row_share() - slack.degen_start_row_share()).abs() < 1e-12,
            "the old axis cannot separate them — which is why the new one exists"
        );

        assert_eq!(
            covering.infeas_start_rows, 2,
            "both covering rows start violated"
        );
        assert_eq!(slack.infeas_start_rows, 0, "no slack row starts violated");
        assert!((covering.infeas_start_row_share() - 1.0).abs() < 1e-12);
        assert!(slack.infeas_start_row_share().abs() < 1e-12);
    }

    /// The two start counts partition the rows they claim — a row is on a bound or outside its
    /// box, never booked as both.
    #[test]
    fn start_counts_are_disjoint() {
        let mut b = ModelBuilder::new().named("disjoint");
        b.sense(Sense::Minimize);
        let y = b.add_var("y", 1.0, 0.0, f64::INFINITY);
        b.add_constraint("on_bound", &[(y, 1.0)], 0.0, f64::INFINITY);
        b.add_constraint("outside", &[(y, 1.0)], 3.0, f64::INFINITY);
        b.add_constraint("interior", &[(y, 1.0)], f64::NEG_INFINITY, 7.0);
        let d = ModelDims::of(&b.build().expect("model builds"));

        assert_eq!(d.degen_start_rows, 1);
        assert_eq!(d.infeas_start_rows, 1);
        assert!(
            d.degen_start_rows + d.infeas_start_rows <= d.rows,
            "the counts must not double-book a row"
        );
    }

    /// An empty model reports zero shares rather than dividing by zero.
    #[test]
    fn empty_model_shares_are_zero() {
        let lp = ModelBuilder::new().build().expect("empty model builds");
        let d = ModelDims::of(&lp);
        assert_eq!(d.eq_row_share(), 0.0);
        assert_eq!(d.zero_rhs_row_share(), 0.0);
        assert_eq!(d.degen_start_row_share(), 0.0);
        assert_eq!(d.zero_obj_col_share(), 0.0);
    }

    // **anti-drift pin — the hard compound IS the shipped pricer.** [`CompoundRoute::Hard`]
    // is the unit's carry class, so a model routed to it must run exactly what a no-flag binary
    // runs. Should the shipped `edge_weight` ever be promoted to something else without this arm
    // moving with it, the unit's carry branch silently becomes a second lever and a "routed to the
    // carry" solve stops being the carry — the same trap the members' `false` defaults are
    // pinned against in `carry_identity_is_pinned`.
    #[test]
    fn the_hard_compound_is_the_shipped_edge_weight() {
        assert_eq!(
            CompoundRoute::Hard.edge_weight(),
            Options::default().edge_weight,
            "the hard compound must BE the carry pricer, not merely resemble it"
        );
    }
}
