//! Pricing — the pluggable entering-variable rule (ADR 0002 (Pluggable strategies)).
//!
//! Each [`simplex`](crate::lp::simplex) iteration must choose which nonbasic variable **enters**
//! the basis. The rule trades per-iteration cost against iteration count and is one of the biggest
//! factors in simplex speed. The driver depends on the [`Pricing`] trait, not a fixed rule, and is
//! **statically dispatched** over it on the hot path.
//!
//! Two rules ship:
//! - [`Dantzig`] — most-improving reduced cost. Cheap per step, many steps; the milestone 1–2
//!   baseline / oracle. No per-pivot state.
//! - [`Devex`] — approximate steepest-edge (Harris 1973): score `d_k² / γ_k` against a cheaply
//!   maintained reference weight `γ_k ≥ 1`. Fewer iterations; the usual default. Needs the **pivot
//!   row** `ρ = e_rᵀ B⁻¹` after each pivot to update weights, so it asks the driver for one extra
//!   BTRAN ([`needs_pivot_row`](Pricing::needs_pivot_row)).
//!
//! ## Semantics, not policy
//!
//! A pricing rule may pick *any* improving variable — that only changes *which* optimal vertex and
//! how many iterations, never the optimum itself (correctness REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.)). Anti-cycling
//! (Bland's rule after repeated degenerate steps) lives in the driver and overrides the rule when
//! engaged, so termination is guaranteed regardless of the pricer.
// Each [`simplex`](crate::lp::simplex) iteration must choose which nonbasic variable **enters** the
// basis. The rule trades per-iteration cost against iteration count and is one of the biggest
// levers on simplex speed (pricing). The driver depends on the [`Pricing`] trait, not a fixed
// rule, and is **statically dispatched** over it on the hot path.

/// Which bound a nonbasic variable sits at, mirrored from the driver so a pricer can read the
/// improving direction without depending on the driver's internals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonbasicAt {
    /// At the (finite) lower bound — improves by increasing when its reduced cost is negative.
    Lower,
    /// At the (finite) upper bound — improves by decreasing when its reduced cost is positive.
    Upper,
    /// A free variable parked at 0 — may move either way.
    Zero,
}

/// Per-iteration inputs a [`Pricing`] rule scores over: for each variable `k`, its status and (for
/// nonbasic `k`) its reduced cost `d_k`. The driver fills `reduced_cost[k]` for nonbasic `k`;
/// entries for basic `k` are unused.
pub struct PriceView<'a> {
    /// `status[k]` is `Some(at)` when `k` is nonbasic at `at`, `None` when basic.
    pub status: &'a [Option<NonbasicAt>],
    /// Reduced cost `d_k` per variable (meaningful for nonbasic `k`).
    pub reduced_cost: &'a [f64],
    /// Optimality tolerance: a reduced cost within `±tol` is not improving.
    pub tol: f64,
}

/// What changed at a pivot, handed to [`Pricing::on_pivot`] so a stateful rule (Devex) can update
/// its weights. Dantzig ignores it.
pub struct PivotInfo<'a> {
    /// The variable that entered the basis.
    pub entering: usize,
    /// The variable that left the basis (now nonbasic), or `None` on a bound flip (no basis change).
    pub leaving: Option<usize>,
    /// The pivot element `α_q = (B⁻¹ a_q)[r]` — the entering column's FTRAN image at the leaving row.
    pub pivot: f64,
    /// The **pivot row** `α_j = ρᵀ a_j` for every variable `j` (`ρ = e_rᵀ B⁻¹`), present only when
    /// the rule asked for it via [`Pricing::needs_pivot_row`]; otherwise empty.
    pub pivot_row: &'a [f64],
}

/// The entering-variable rule (ADR 0002 (Pluggable strategies) pluggable strategy).
pub trait Pricing {
    /// The component's name, as [`Solution::composition`](crate::lp::Solution::composition) reports it.
    fn name(&self) -> &str {
        std::any::type_name::<Self>()
    }

    /// Whether the rule makes every choice through [`select`](Self::select). A rule that does
    /// (a plugin's pricer) keeps the primal simplex off its maintained-pricing path, which scores
    /// candidates from [`weight`](Self::weight) without asking the rule. `false` by default.
    fn owns_choice(&self) -> bool {
        false
    }

    /// Reset all per-variable state for a problem of `ntot` variables (called once at solve start).
    fn reset(&mut self, ntot: usize);

    /// Choose the entering variable and its improving direction (`+1` increase, `−1` decrease),
    /// or `None` if no nonbasic variable improves (optimality for this objective).
    fn select(&self, view: &PriceView) -> Option<(usize, f64)>;

    /// Whether the rule needs the pivot row in [`PivotInfo`] (one extra BTRAN per pivot). Dantzig
    /// returns `false` (zero extra cost); Devex returns `true`.
    fn needs_pivot_row(&self) -> bool {
        false
    }

    /// Update per-pivot state. A no-op for stateless rules.
    fn on_pivot(&mut self, _info: &PivotInfo) {}

    /// [`on_pivot`](Self::on_pivot) told which entries of `info.pivot_row` are nonzero
    /// (`support`, variable indices), so a rule that walks the row walks only those. The default
    /// walks the dense row; a rule with per-variable state overrides it.
    fn on_pivot_support(&mut self, info: &PivotInfo, _support: &[u32]) {
        self.on_pivot(info);
    }

    /// A basic variable `leaving` handed its row to its `±` partner `entering` (the long-step
    /// ratio test's flip): the two columns have the same norm, so a rule with per-variable weights
    /// gives the partner's weight to the newly nonbasic member. No-op for a rule without weights.
    fn on_pair_flip(&mut self, _leaving: usize, _entering: usize) {}

    /// Hand over the rule's per-variable weights so a later solve on the same basis can start
    /// from them (`restore_weights`); empty for a rule without weights. A warm child that
    /// inherits its parent's frame prices from the edge lengths the parent measured instead of
    /// a unit frame.
    fn take_weights(&mut self) -> Vec<f64> {
        Vec::new()
    }

    /// Start from weights a previous solve handed over (`take_weights`), when their length is
    /// the rule's; a rule without weights ignores them.
    fn restore_weights(&mut self, _weights: Vec<f64>) {}

    /// The rule's reference weight for variable `k` — what its score divides the squared reduced
    /// cost by. `1.0` for a rule without weights (Dantzig), so a driver that prices from its own
    /// candidate list scores `d_k² / weight(k)` exactly as [`select`](Self::select) does.
    fn weight(&self, _k: usize) -> f64 {
        1.0
    }
}

/// Classify a nonbasic reduced cost into `(improving, direction, magnitude)`. Shared by the rules
/// so they agree on what "improving" means; only the *score* differs between rules.
/// Whether a nonbasic at `at` with (scaled) reduced cost `d` improves the objective by moving:
/// `Some((direction, |d|))` when it does. The one eligibility rule every primal pricer applies.
#[inline]
pub(crate) fn improving(at: NonbasicAt, d: f64, tol: f64) -> Option<(f64, f64)> {
    // Returns (direction, |reduced cost|) when improving.
    match at {
        NonbasicAt::Lower => (d < -tol).then_some((1.0, -d)),
        NonbasicAt::Upper => (d > tol).then_some((-1.0, d)),
        NonbasicAt::Zero => {
            if d < -tol {
                Some((1.0, -d))
            } else if d > tol {
                Some((-1.0, d))
            } else {
                None
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dantzig — most-improving reduced cost. The baseline / oracle.
// ---------------------------------------------------------------------------------------------

/// Dantzig pricing: enter the variable with the largest improving `|d_k|`. Cheap per step, many
/// steps — the simplest correct rule, kept as the baseline and a pricing oracle.
#[derive(Debug, Default, Clone)]
pub struct Dantzig;

impl Pricing for Dantzig {
    fn reset(&mut self, _ntot: usize) {}

    fn select(&self, view: &PriceView) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        let mut best_score = view.tol;
        for (k, &st) in view.status.iter().enumerate() {
            let Some(at) = st else { continue };
            let Some((dir, mag)) = improving(at, view.reduced_cost[k], view.tol) else {
                continue;
            };
            if mag > best_score {
                best_score = mag;
                best = Some((k, dir));
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------------------------
// Devex — approximate steepest-edge with reference weights.
// ---------------------------------------------------------------------------------------------

/// Devex pricing (Harris 1973): score each improving nonbasic by `d_k² / γ_k`, where `γ_k ≥ 1` is a
/// **reference weight** approximating the squared edge length. Picks far fewer iterations than
/// Dantzig at the cost of one extra BTRAN per pivot (the pivot row) plus a cheap weight update.
///
/// Reference framework: weights start at 1 (the current nonbasic set is the reference frame). After
/// a pivot with entering `q`, leaving row `r`, pivot `α_q`, and pivot-row entries `α_j`, weights
/// grow by the standard Devex recurrence `γ_j ← max(γ_j, (α_j/α_q)² γ_q)`. When a weight grows past
/// a reset threshold the frame is reset (all weights back to 1) to cap drift — Devex is an
/// *approximation*, so periodic reset keeps it honest.
#[derive(Debug, Clone)]
pub struct Devex {
    /// Reference weight `γ_k ≥ 1` per variable.
    weight: Vec<f64>,
    /// Reset the reference frame once any weight exceeds this — bounds approximation drift.
    reset_threshold: f64,
}

impl Default for Devex {
    fn default() -> Self {
        Self {
            weight: Vec::new(),
            // A large frame-reset cap: weights rarely exceed it before a basis refactorize, but it
            // guards against unbounded drift in long degenerate runs. Standard Devex practice.
            reset_threshold: 1e10,
        }
    }
}

impl Devex {
    /// A fresh Devex pricer (weights allocated lazily in [`reset`](Pricing::reset)).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Pricing for Devex {
    fn reset(&mut self, ntot: usize) {
        self.weight.clear();
        self.weight.resize(ntot, 1.0);
    }

    fn select(&self, view: &PriceView) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        let mut best_score = 0.0_f64;
        for (k, &st) in view.status.iter().enumerate() {
            let Some(at) = st else { continue };
            let Some((dir, mag)) = improving(at, view.reduced_cost[k], view.tol) else {
                continue;
            };
            // Devex score: (reduced cost)² / reference weight. Larger is better.
            let score = mag * mag / self.weight[k];
            if score > best_score {
                best_score = score;
                best = Some((k, dir));
            }
        }
        best
    }

    fn needs_pivot_row(&self) -> bool {
        true
    }

    fn on_pivot(&mut self, info: &PivotInfo) {
        let pivot = info.pivot;
        if pivot == 0.0 {
            return;
        }
        let q = info.entering;
        // Reference weight of the entering variable (its column's approximate squared length).
        let gamma_q = self.weight[q].max(1.0);
        let inv_piv2 = 1.0 / (pivot * pivot);

        // Update every variable's weight from the pivot row: γ_j ← max(γ_j, (α_j/α_q)² γ_q).
        // The pivot row is dense here; only nonzero α_j move a weight, and the update is monotone.
        for (j, &alpha_j) in info.pivot_row.iter().enumerate() {
            if alpha_j == 0.0 {
                continue;
            }
            let candidate = alpha_j * alpha_j * inv_piv2 * gamma_q;
            if candidate > self.weight[j] {
                self.weight[j] = candidate;
            }
        }

        // The leaving variable becomes nonbasic; seed its weight from the entering column's. Devex
        // sets the new edge weight for the slot to max(γ_q/α_q², 1).
        if let Some(leaving) = info.leaving {
            self.weight[leaving] = (gamma_q * inv_piv2).max(1.0);
        }
        // The entering variable is now basic; its weight is irrelevant until it leaves again, but
        // keep it ≥ 1 so a later re-entry starts from a sane reference.
        self.weight[q] = self.weight[q].max(1.0);

        // Frame reset: if drift pushed any weight past the cap, restart the reference frame.
        if self.weight.iter().any(|&w| w > self.reset_threshold) {
            for w in &mut self.weight {
                *w = 1.0;
            }
        }
    }

    fn on_pivot_support(&mut self, info: &PivotInfo, support: &[u32]) {
        let pivot = info.pivot;
        if pivot == 0.0 {
            return;
        }
        let q = info.entering;
        let gamma_q = self.weight[q].max(1.0);
        let inv_piv2 = 1.0 / (pivot * pivot);
        // The same recurrence as the dense walk, over the row's support only; a weight can only
        // cross the reset cap by growing here, so the cap is read where the growth happens.
        let mut exceeded = false;
        for &ju in support {
            let j = ju as usize;
            let alpha_j = info.pivot_row[j];
            if alpha_j == 0.0 {
                continue;
            }
            let candidate = alpha_j * alpha_j * inv_piv2 * gamma_q;
            if candidate > self.weight[j] {
                self.weight[j] = candidate;
                exceeded |= candidate > self.reset_threshold;
            }
        }
        if let Some(leaving) = info.leaving {
            let w = (gamma_q * inv_piv2).max(1.0);
            self.weight[leaving] = w;
            exceeded |= w > self.reset_threshold;
        }
        self.weight[q] = self.weight[q].max(1.0);
        if exceeded {
            for w in &mut self.weight {
                *w = 1.0;
            }
        }
    }

    fn weight(&self, k: usize) -> f64 {
        self.weight[k]
    }

    fn on_pair_flip(&mut self, leaving: usize, entering: usize) {
        self.weight[leaving] = self.weight[entering].max(1.0);
        self.weight[entering] = self.weight[entering].max(1.0);
    }

    fn take_weights(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.weight)
    }

    fn restore_weights(&mut self, weights: Vec<f64>) {
        if weights.len() == self.weight.len() && !weights.is_empty() {
            self.weight = weights;
        }
    }
}

/// A primal pricer built fresh for every solve: einheit's own rule or a plugin's. Set it on
/// [`Options::primal_pricer`](crate::lp::simplex::Options::primal_pricer) to run a rule the
/// default [`Devex`] does not name.
#[derive(Clone)]
pub struct PrimalPricerFactory {
    name: std::sync::Arc<str>,
    make: std::sync::Arc<dyn Fn() -> Box<dyn Pricing + Send> + Send + Sync>,
}

impl PrimalPricerFactory {
    /// A factory named `name` whose pricers `make` builds.
    pub fn new(
        name: impl Into<std::sync::Arc<str>>,
        make: impl Fn() -> Box<dyn Pricing + Send> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            make: std::sync::Arc::new(make),
        }
    }

    /// The name the factory was registered under.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// A fresh pricer for one solve.
    #[must_use]
    pub fn make(&self) -> Box<dyn Pricing + Send> {
        (self.make)()
    }
}

impl std::fmt::Debug for PrimalPricerFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrimalPricerFactory")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}
