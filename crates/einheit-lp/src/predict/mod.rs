//! Learned config predictors — the **`Predict<Knob>`** units (#1275).
//!
//! A `Predict<Knob>` unit chooses a config knob's value **per instance** from cheap model
//! features, using a small decision tree fitted offline (in the repo's `predict/` Python package)
//! on a forge synthetic tuning corpus and exported here as **generated Rust** — the solver binary
//! carries no inference dependency, and a prediction costs a handful of integer reads and
//! comparisons, once per solve.
//!
//! Two contracts every unit holds:
//!
//! - **Feature identity.** Features are computed in-process at the point the knob is set, from
//!   the same quantities the training rows recorded (the solver's own `stats.*` output) — one
//!   implementation of the truth, so training and inference cannot drift.
//! - **Fit on forge, promote on the committed public suites** (ADR 0025). A unit ships
//!   default-off and becomes the default only by the lever-promotion protocol: held-out
//!   falsification (both routing directions, [[a-router-flip-needs-a-held-out-true-positive]])
//!   plus the Sprint ship-gate vs the shipped carry.
//!
//! The first unit is [`dse_batch`] — **PredictDseBatch** (#1278): route the DSE-weight recompute
//! through the batched B⁻ᵀ row-norms kernel or the per-row BTRAN carry (#964's crossover).

mod dse_batch_tree;

/// The features `PredictDseBatch` sees: the **solve-time model dimensions** — the model exactly
/// as the solve entry receives it (post-presolve in the presolved pipelines), the same model
/// whose basis the routed kernel will factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DseBatchFeatures {
    /// Constraint rows `m` of the solve-time model.
    pub rows: usize,
    /// Structural columns `n` of the solve-time model.
    pub cols: usize,
    /// Constraint-matrix nonzeros of the solve-time model.
    pub nnz: usize,
}

impl DseBatchFeatures {
    /// The features of a model, read at the solve entry (the point the knob is set).
    #[must_use]
    pub fn of(lp: &crate::Lp) -> Self {
        Self {
            rows: lp.num_rows(),
            cols: lp.num_cols(),
            nnz: lp.nnz(),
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
}

/// **PredictDseBatch**: `true` routes the DSE-weight recompute through the batched B⁻ᵀ row-norms
/// kernel (the #922 shipped default), `false` through the per-row BTRAN carry. The decision is
/// the fitted tree in `dse_batch_tree` (generated — see its provenance header); the #964 prize is
/// reclaiming the tiny-instance regression the static default pays while keeping the batched win
/// everywhere it is real.
#[must_use]
pub fn dse_batch(features: &DseBatchFeatures) -> bool {
    dse_batch_tree::route(features)
}
