//! The dual pricer `steepest-edge`: dual steepest-edge pricing inside the built-in dual simplex.

use einheit_plugin_sdk::{DualPivot, DualPricer, PricerRequests};

/// Dual steepest-edge pricing over the plugin interface: the leaving row maximizes `Δᵢ² / wᵢ`, and
/// the weights `wᵢ ≈ ‖B⁻ᵀeᵢ‖²` follow the Forrest–Goldfarb update, which needs `τ = B⁻¹ρ`. A run
/// selects it as `lp.simplex.method.dual.pricing.use = "einheit-example-plugin.steepest-edge"`.
#[derive(Debug, Default, Clone)]
pub struct SteepestEdge {
    weight: Vec<f64>,
}

impl DualPricer for SteepestEdge {
    fn requests(&self) -> PricerRequests {
        PricerRequests { tau: true }
    }

    fn start(&mut self, rows: usize) {
        self.weight = vec![1.0; rows];
    }

    /// Keeps the weights on the basis they were kept for; starts over on a restored basis.
    fn resume(&mut self, rows: usize, same_basis: bool) {
        if !same_basis || self.weight.len() != rows {
            self.start(rows);
        }
    }

    fn choose_leaving(&mut self, infeasibility: &[f64]) -> Option<usize> {
        let mut best = None;
        let mut best_score = 0.0;
        for (i, (&d, &w)) in infeasibility.iter().zip(&self.weight).enumerate() {
            let score = d * d / w;
            if d > 0.0 && score > best_score {
                best_score = score;
                best = Some(i);
            }
        }
        best
    }

    fn update(&mut self, pivot: &DualPivot<'_>) {
        let r = pivot.row;
        let alpha_r = pivot.column[r];
        if alpha_r == 0.0 {
            return;
        }
        if let Some(tau) = pivot.tau {
            for (i, (&a, &t)) in pivot.column.iter().zip(tau).enumerate() {
                if i != r && a != 0.0 {
                    let k = a / alpha_r;
                    let w = self.weight[i] - 2.0 * k * t + k * k * pivot.rho_norm2;
                    self.weight[i] = w.max(1e-4);
                }
            }
        }
        self.weight[r] = (pivot.rho_norm2 / (alpha_r * alpha_r)).max(1e-4);
    }
}
