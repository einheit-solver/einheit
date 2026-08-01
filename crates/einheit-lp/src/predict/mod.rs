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

/// **Admission status of PredictDseBatch** — whether the unit belongs to the set the global
/// `tuned` switch arms. `false`: the unit exists as a parked investment (the #1287 verdict —
/// every ship-gate refused under the current gate; too challenging for now, standing for the
/// future) and is reachable only through its explicit per-unit option, so experiments and
/// re-races can run it while `--tuned` cannot be made worse than the go-to lane by a unit that
/// lost to it. Flips to `true` only by an **admission ADR** when the unit wins its ship-gate
/// (`train-predictor` skill, step 6).
pub const DSE_BATCH_ADMITTED: bool = false;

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

    /// Mean nonzeros per column `nnz / cols`; `0.0` for a columnless model. The mechanism-true
    /// routing axis (#1287): the batched-vs-per-row DSE recompute trade rides on BTRAN fill,
    /// which column depth tracks where raw density does not — the suite's ~1%-density industrial
    /// LPs carry 4–15 nnz/col, forge's network flows 2–3 at the same density.
    #[must_use]
    pub fn col_nnz_mean(&self) -> f64 {
        if self.cols == 0 {
            0.0
        } else {
            self.nnz as f64 / self.cols as f64
        }
    }
}

/// Amendment 2 (#1287): whether every feature lies inside the per-axis evidence box
/// `[lo[i], hi[i]]`. Axis order matches the fitted feature vector: rows, cols, nnz, density,
/// col_nnz_mean.
fn within(f: &DseBatchFeatures, lo: &[f64; 5], hi: &[f64; 5]) -> bool {
    let v = [
        f.rows as f64,
        f.cols as f64,
        f.nnz as f64,
        f.density(),
        f.col_nnz_mean(),
    ];
    v.iter()
        .zip(lo.iter().zip(hi.iter()))
        .all(|(x, (low, high))| *x >= *low && *x <= *high)
}

/// Amendment 2 (#1287): whether the features lie inside **some** per-family
/// deviation-evidence box a per_row-routing leaf carries. The generated tree honors a per_row
/// route only when this holds — evidence generalizes around each contributing family's
/// observed region, the gaps between families stay silence, and outside every box the router
/// ships the static default rather than extrapolate (the v4 ship-gate misroutes were exactly
/// such extrapolations on the `col_nnz_mean` axis).
fn within_any(f: &DseBatchFeatures, boxes: &[([f64; 5], [f64; 5])]) -> bool {
    boxes.iter().any(|(lo, hi)| within(f, lo, hi))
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
