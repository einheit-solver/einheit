//! The primal pricer `devex` and the ratio test `textbook`, inside the built-in primal simplex.

use einheit_plugin_sdk::{
    PrimalPivot, PrimalPricer, PrimalRequests, RatioChoice, RatioTest, RatioView,
};

/// Devex pricing (Harris 1973) over the plugin interface: the entering variable maximizes
/// `d_j² / w_j`, where the reference weights `w_j` approximate the squared length of each edge and
/// follow Devex's update from the pivot row. A run selects it as
/// `lp.simplex.method.primal.pricing.use = "einheit-example-plugin.devex"`.
#[derive(Debug, Default, Clone)]
pub struct Devex {
    weight: Vec<f64>,
}

impl PrimalPricer for Devex {
    fn requests(&self) -> PrimalRequests {
        PrimalRequests { pivot_row: true }
    }

    fn start(&mut self, vars: usize) {
        self.weight = vec![1.0; vars];
    }

    fn choose_entering(&mut self, reduced_cost: &[f64]) -> Option<usize> {
        let mut best = None;
        let mut best_score = 0.0;
        for (j, (&d, &w)) in reduced_cost.iter().zip(&self.weight).enumerate() {
            let score = d * d / w;
            if d != 0.0 && score > best_score {
                best_score = score;
                best = Some(j);
            }
        }
        best
    }

    fn update(&mut self, pivot: &PrimalPivot<'_>) {
        let (Some(row), Some(leaving)) = (pivot.pivot_row, pivot.leaving) else {
            return;
        };
        let q = pivot.entering;
        let alpha_q = pivot.pivot;
        if alpha_q == 0.0 || q >= self.weight.len() {
            return;
        }
        let w_q = self.weight[q];
        for (j, &a) in row.iter().enumerate() {
            if j != q && a != 0.0 {
                let r = a / alpha_q;
                self.weight[j] = self.weight[j].max(r * r * w_q);
            }
        }
        if leaving < self.weight.len() {
            self.weight[leaving] = (w_q / (alpha_q * alpha_q)).max(1.0);
        }
    }
}

/// The textbook ratio test: the smallest step at which a basic variable reaches its bound, and
/// among rows tied within a relative `1e-9`, the one with the largest pivot. A run selects it as
/// `lp.simplex.method.primal.ratio_test.use = "einheit-example-plugin.textbook"`.
#[derive(Debug, Default, Clone, Copy)]
pub struct Textbook;

impl RatioTest for Textbook {
    fn choose(&mut self, view: &RatioView<'_>) -> RatioChoice {
        // The step to each blocking row's bound, `None` for a row that does not block.
        let step = |i: usize| {
            let delta = -view.dir * view.column[i];
            if delta.abs() <= view.feas_tol {
                return None;
            }
            let bound = if delta > 0.0 {
                view.basic_upper[i]
            } else {
                view.basic_lower[i]
            };
            bound
                .is_finite()
                .then(|| ((bound - view.basic_value[i]) / delta).max(0.0))
        };
        let shortest = (0..view.column.len())
            .filter_map(step)
            .fold(view.entering_flip, f64::min);
        if shortest.is_infinite() {
            return RatioChoice::Unbounded;
        }
        let slack = 1e-9 * (1.0 + shortest);
        if view.entering_flip <= shortest + slack {
            return RatioChoice::Flip;
        }
        (0..view.column.len())
            .filter(|&i| step(i).is_some_and(|t| t <= shortest + slack))
            .max_by(|&a, &b| view.column[a].abs().total_cmp(&view.column[b].abs()))
            .map_or(RatioChoice::Unbounded, RatioChoice::Row)
    }
}
