//! The flat setting keys the configuration tree replaced, each with the key it is now. A file or
//! `--set` naming one is refused with the new key named, so an old settings file or benchmark arm
//! stops on its first run instead of solving with the default.

/// `(old key, new key)`, sorted by the old key.
pub(crate) const RENAMED: &[(&str, &str)] = &[
    ("adaptive.compound", "lp.simplex.adaptive.compound"),
    ("adaptive.dse_batch", "lp.simplex.adaptive.dse_batch"),
    ("adaptive.dualize", "lp.simplex.adaptive.dualize"),
    ("adaptive.ft_chain", "lp.simplex.adaptive.ft_chain"),
    (
        "adaptive.refactor_clock",
        "lp.simplex.adaptive.refactor_clock",
    ),
    (
        "dual_simplex.perturbation.before_phase1",
        "lp.simplex.method.dual.perturbation.before_phase1",
    ),
    (
        "dual_simplex.perturbation.bound_flip",
        "lp.simplex.method.dual.perturbation.bound_flip",
    ),
    (
        "dual_simplex.perturbation.enabled",
        "lp.simplex.method.dual.perturbation.enabled",
    ),
    (
        "dual_simplex.perturbation.multiplier",
        "lp.simplex.method.dual.perturbation.multiplier",
    ),
    (
        "dual_simplex.perturbation.scope",
        "lp.simplex.method.dual.perturbation.scope",
    ),
    (
        "dual_simplex.perturbation.warm_entry",
        "lp.simplex.method.dual.perturbation.warm_entry",
    ),
    (
        "dual_simplex.phase1.cost_shift_strip",
        "lp.simplex.method.dual.phase1.cost_shift_strip",
    ),
    (
        "dual_simplex.phase1.method",
        "lp.simplex.method.dual.phase1.use",
    ),
    (
        "dual_simplex.phase1.pace_check",
        "lp.simplex.method.dual.phase1.pace_check",
    ),
    (
        "dual_simplex.phase1.pace_peak_arming",
        "lp.simplex.method.dual.phase1.pace_peak_arming",
    ),
    (
        "dual_simplex.phase1.route_shift_share",
        "lp.simplex.method.dual.phase1.route_shift_share",
    ),
    (
        "dual_simplex.phase1.seat_resync",
        "lp.simplex.method.dual.phase1.seat_resync",
    ),
    (
        "dual_simplex.phase1.stall_budget",
        "lp.simplex.method.dual.phase1.stall_budget",
    ),
    (
        "dual_simplex.phase1.strategy",
        "lp.simplex.method.dual.phase1.strategy",
    ),
    (
        "dual_simplex.phase1.strip_recompute",
        "lp.simplex.method.dual.phase1.strip_recompute",
    ),
    (
        "dual_simplex.price_accumulate",
        "lp.simplex.method.dual.price_accumulate",
    ),
    ("dual_simplex.pricing", "lp.simplex.method.dual.pricing.use"),
    (
        "dual_simplex.ratio_test.absorb_bounded",
        "lp.simplex.method.dual.ratio_test.absorb_bounded",
    ),
    (
        "dual_simplex.ratio_test.absorb_collect_sparse",
        "lp.simplex.method.dual.ratio_test.absorb_collect_sparse",
    ),
    (
        "dual_simplex.ratio_test.absorb_crossings",
        "lp.simplex.method.dual.ratio_test.absorb_crossings",
    ),
    (
        "dual_simplex.ratio_test.absorb_gate",
        "lp.simplex.method.dual.ratio_test.absorb_gate",
    ),
    (
        "dual_simplex.ratio_test.absorb_once",
        "lp.simplex.method.dual.ratio_test.absorb_once",
    ),
    (
        "dual_simplex.ratio_test.bound_flip",
        "lp.simplex.method.dual.ratio_test.bound_flip",
    ),
    (
        "dual_simplex.ratio_test.crossing_cap",
        "lp.simplex.method.dual.ratio_test.crossing_cap",
    ),
    (
        "dual_simplex.ratio_test.flip_sparse",
        "lp.simplex.method.dual.ratio_test.flip_sparse",
    ),
    (
        "dual_simplex.ratio_test.g1_absorb_skip",
        "lp.simplex.method.dual.ratio_test.g1_absorb_skip",
    ),
    (
        "dual_simplex.ratio_test.movability_screen",
        "lp.simplex.method.dual.ratio_test.movability_screen",
    ),
    (
        "dual_simplex.ratio_test.pivot_growth",
        "lp.simplex.method.dual.ratio_test.pivot_growth",
    ),
    (
        "dual_simplex.ratio_test.positive_edge",
        "lp.simplex.method.dual.ratio_test.positive_edge",
    ),
    (
        "dual_simplex.ratio_test.positive_edge_psi",
        "lp.simplex.method.dual.ratio_test.positive_edge_psi",
    ),
    (
        "dual_simplex.ratio_test.small_pivot_rel",
        "lp.simplex.method.dual.ratio_test.small_pivot_rel",
    ),
    (
        "dual_simplex.row_choice.cutoff_list",
        "lp.simplex.method.dual.row_choice.cutoff_list",
    ),
    (
        "dual_simplex.row_choice.lean_list",
        "lp.simplex.method.dual.row_choice.lean_list",
    ),
    (
        "dual_simplex.row_choice.sweep",
        "lp.simplex.method.dual.row_choice.sweep",
    ),
    (
        "dual_simplex.slipstream.candidate_set",
        "lp.simplex.method.dual.slipstream.candidate_set",
    ),
    (
        "dual_simplex.slipstream.enabled",
        "lp.simplex.method.dual.slipstream.enabled",
    ),
    (
        "dual_simplex.slipstream.force",
        "lp.simplex.method.dual.slipstream.force",
    ),
    (
        "dual_simplex.slipstream.sparse_x_fold",
        "lp.simplex.method.dual.slipstream.sparse_x_fold",
    ),
    (
        "dual_simplex.steepest_edge.abandon",
        "lp.simplex.method.dual.pricing.steepest.abandon",
    ),
    (
        "dual_simplex.steepest_edge.accept_ratio",
        "lp.simplex.method.dual.pricing.steepest.accept_ratio",
    ),
    (
        "dual_simplex.steepest_edge.batch_tile",
        "lp.simplex.method.dual.pricing.steepest.batch_tile",
    ),
    (
        "dual_simplex.steepest_edge.divergence_max",
        "lp.simplex.method.dual.pricing.steepest.divergence_max",
    ),
    (
        "dual_simplex.steepest_edge.exact_on_accept",
        "lp.simplex.method.dual.pricing.steepest.exact_on_accept",
    ),
    (
        "dual_simplex.steepest_edge.max_rechoose_per_m",
        "lp.simplex.method.dual.pricing.steepest.max_rechoose_per_m",
    ),
    (
        "dual_simplex.steepest_edge.recompute_batched",
        "lp.simplex.method.dual.pricing.steepest.recompute_batched",
    ),
    (
        "dual_simplex.steepest_edge.recompute_interval",
        "lp.simplex.method.dual.pricing.steepest.recompute_interval",
    ),
    (
        "dual_simplex.steepest_edge.smart_refresh",
        "lp.simplex.method.dual.pricing.steepest.smart_refresh",
    ),
    (
        "dual_simplex.steepest_edge.sustain",
        "lp.simplex.method.dual.pricing.steepest.sustain",
    ),
    (
        "dual_simplex.steepest_edge.sustain_min_rows",
        "lp.simplex.method.dual.pricing.steepest.sustain_min_rows",
    ),
    (
        "dual_simplex.steepest_edge.sweep_sparse",
        "lp.simplex.method.dual.pricing.steepest.sweep_sparse",
    ),
    (
        "factorization.abover_touched_only",
        "lp.simplex.factorization.abover_touched_only",
    ),
    (
        "factorization.adj_guard_consumption",
        "lp.simplex.factorization.adj_guard_consumption",
    ),
    (
        "factorization.adj_guard_den",
        "lp.simplex.factorization.adj_guard_den",
    ),
    (
        "factorization.adj_guard_num",
        "lp.simplex.factorization.adj_guard_num",
    ),
    (
        "factorization.adj_warm_on_cold",
        "lp.simplex.factorization.adj_warm_on_cold",
    ),
    ("factorization.backend", "lp.simplex.factorization.use"),
    (
        "factorization.eta_budget",
        "lp.simplex.factorization.eta_budget",
    ),
    (
        "factorization.eta_drift_rebuild",
        "lp.simplex.factorization.eta_drift_rebuild",
    ),
    (
        "factorization.eta_work_clock",
        "lp.simplex.factorization.eta_work_clock",
    ),
    (
        "factorization.invert_col_repair",
        "lp.simplex.factorization.invert_col_repair",
    ),
    (
        "factorization.invert_persist",
        "lp.simplex.factorization.invert_persist",
    ),
    (
        "factorization.invert_single_pass",
        "lp.simplex.factorization.invert_single_pass",
    ),
    (
        "factorization.markowitz_limit",
        "lp.simplex.factorization.markowitz_limit",
    ),
    (
        "factorization.pivot_threshold_escalation",
        "lp.simplex.factorization.pivot_threshold_escalation",
    ),
    (
        "factorization.refactor_clock",
        "lp.simplex.factorization.refactor_clock",
    ),
    (
        "factorization.shift_rides_elim",
        "lp.simplex.factorization.shift_rides_elim",
    ),
    (
        "factorization.spike_reuse",
        "lp.simplex.factorization.spike_reuse",
    ),
    (
        "factorization.spike_reuse_sparse",
        "lp.simplex.factorization.spike_reuse_sparse",
    ),
    (
        "factorization.spike_scan_sparse",
        "lp.simplex.factorization.spike_scan_sparse",
    ),
    (
        "factorization.spike_sparse_clear",
        "lp.simplex.factorization.spike_sparse_clear",
    ),
    (
        "factorization.u_anchor",
        "lp.simplex.factorization.u_anchor",
    ),
    (
        "factorization.u_back_colscatter",
        "lp.simplex.factorization.u_back_colscatter",
    ),
    (
        "factorization.u_row_growth",
        "lp.simplex.factorization.u_row_growth",
    ),
    (
        "factorization.update_column_u",
        "lp.simplex.factorization.update_column_u",
    ),
    (
        "factorization.update_scheme",
        "lp.simplex.factorization.update_scheme",
    ),
    ("presolve.absorb_slack", "lp.simplex.presolve.absorb_slack"),
    ("presolve.agg_gate", "lp.simplex.presolve.agg_gate"),
    ("presolve.aggregator", "lp.simplex.presolve.aggregator"),
    (
        "presolve.dominated_cols",
        "lp.simplex.presolve.dominated_cols",
    ),
    (
        "presolve.doubleton_capped",
        "lp.simplex.presolve.doubleton_capped",
    ),
    (
        "presolve.doubleton_uncapped",
        "lp.simplex.presolve.doubleton_uncapped",
    ),
    ("presolve.drain", "lp.simplex.presolve.drain"),
    ("presolve.dual_pin", "lp.simplex.presolve.dual_pin"),
    (
        "presolve.dual_pin_all_passes",
        "lp.simplex.presolve.dual_pin_all_passes",
    ),
    ("presolve.dup_cols", "lp.simplex.presolve.dup_cols"),
    ("presolve.fill_cap", "lp.simplex.presolve.fill_cap"),
    (
        "presolve.free_singleton",
        "lp.simplex.presolve.free_singleton",
    ),
    (
        "presolve.implied_free_per_side",
        "lp.simplex.presolve.implied_free_per_side",
    ),
    (
        "presolve.implied_free_two_sided",
        "lp.simplex.presolve.implied_free_two_sided",
    ),
    (
        "presolve.implied_layer",
        "lp.simplex.presolve.implied_layer",
    ),
    (
        "presolve.implied_lone_infinite",
        "lp.simplex.presolve.implied_lone_infinite",
    ),
    (
        "presolve.implied_width_bar",
        "lp.simplex.presolve.implied_width_bar",
    ),
    ("presolve.mode", "lp.simplex.presolve.mode"),
    ("presolve.multi_sub", "lp.simplex.presolve.multi_sub"),
    (
        "presolve.parallel_rows",
        "lp.simplex.presolve.parallel_rows",
    ),
    ("presolve.revert_sub", "lp.simplex.presolve.revert_sub"),
    ("presolve.row_fill", "lp.simplex.presolve.row_fill"),
    ("presolve.strict", "lp.simplex.presolve.strict"),
    (
        "primal_simplex.fixed_screen",
        "lp.simplex.method.primal.fixed_screen",
    ),
    (
        "primal_simplex.price_maintained",
        "lp.simplex.method.primal.price_maintained",
    ),
    (
        "primal_simplex.pricer",
        "lp.simplex.method.primal.pricing.use",
    ),
    (
        "primal_simplex.start_crash",
        "lp.simplex.method.primal.start_crash",
    ),
    ("resync.adaptive", "lp.simplex.resync.adaptive"),
    ("resync.margin", "lp.simplex.resync.margin"),
    ("resync.period", "lp.simplex.resync.period"),
    (
        "resync.periodic_adaptive",
        "lp.simplex.resync.periodic_adaptive",
    ),
    ("resync.quiet_fraction", "lp.simplex.resync.quiet_fraction"),
    ("resync.skip_cap", "lp.simplex.resync.skip_cap"),
    ("scaling.enabled", "lp.simplex.scaling.enabled"),
    ("simplex.driver", "lp.simplex.method.use"),
    ("simplex.dualize", "lp.simplex.dualize"),
    ("simplex.dualize_loop", "lp.simplex.dualize_loop"),
    ("simplex.node_shape_select", "lp.simplex.node_shape_select"),
    (
        "solves.btran_cost_model",
        "lp.simplex.solves.btran_cost_model",
    ),
    (
        "solves.col_obs_sampled",
        "lp.simplex.solves.col_obs_sampled",
    ),
    ("solves.dense_lean", "lp.simplex.solves.dense_lean"),
    (
        "solves.drift_check_alpha",
        "lp.simplex.solves.drift_check_alpha",
    ),
    (
        "solves.ftran_col_routing",
        "lp.simplex.solves.ftran_col_routing",
    ),
    ("solves.hyper_btran", "lp.simplex.solves.hyper_btran"),
    ("solves.hyper_cancel", "lp.simplex.solves.hyper_cancel"),
    ("solves.hyper_ftran", "lp.simplex.solves.hyper_ftran"),
    ("solves.hyper_triangle", "lp.simplex.solves.hyper_triangle"),
    ("solves.mark_walk", "lp.simplex.solves.mark_walk"),
    ("solves.reach_in_place", "lp.simplex.solves.reach_in_place"),
    ("solves.recip_pivots", "lp.simplex.solves.recip_pivots"),
    ("warm_start.dual_form", "lp.simplex.warm_start.dual_form"),
    (
        "warm_start.dual_inherit_weights",
        "lp.simplex.warm_start.dual_inherit_weights",
    ),
    (
        "warm_start.dual_long_step",
        "lp.simplex.warm_start.dual_long_step",
    ),
    (
        "warm_start.dual_perturb",
        "lp.simplex.warm_start.dual_perturb",
    ),
    (
        "warm_start.dual_steepest_edge",
        "lp.simplex.warm_start.dual_steepest_edge",
    ),
    (
        "warm_start.dual_steepest_unit_seed",
        "lp.simplex.warm_start.dual_steepest_unit_seed",
    ),
    (
        "warm_start.edge_weight",
        "lp.simplex.warm_start.edge_weight",
    ),
    ("warm_start.handle", "lp.simplex.warm_start.handle"),
    (
        "warm_start.pivot_budget",
        "lp.simplex.warm_start.pivot_budget",
    ),
    (
        "warm_start.pivot_budget_ratio",
        "lp.simplex.warm_start.pivot_budget_ratio",
    ),
    ("warm_start.tau_guard", "lp.simplex.warm_start.tau_guard"),
];

/// The key `old` is now, when the tree replaced it.
pub(crate) fn renamed(old: &str) -> Option<&'static str> {
    RENAMED
        .binary_search_by(|(o, _)| (*o).cmp(old))
        .ok()
        .map(|i| RENAMED[i].1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every new key is a setting of the option table, and the old keys are sorted, so the
    /// binary search finds every one.
    #[test]
    fn every_old_key_names_a_setting() {
        for (old, new) in RENAMED {
            assert!(
                super::super::config::entry(new).is_some(),
                "{old} -> {new}: no such setting"
            );
            assert_eq!(renamed(old), Some(*new), "{old}");
        }
        assert!(
            RENAMED.windows(2).all(|w| w[0].0 < w[1].0),
            "RENAMED is not sorted"
        );
    }
}
