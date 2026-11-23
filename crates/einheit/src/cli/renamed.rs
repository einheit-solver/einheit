//! The setting keys the configuration tree replaced, each with the key it is now: the flat keys of
//! the first tree, the keys a later reshaping moved ([`RENAMED`]), and the keys whose value changed
//! shape when they moved ([`RESHAPED`]). A file or `--set` naming one is refused with the new key
//! named, so an old settings file or benchmark arm stops on its first run instead of solving with
//! the default.

/// `(old key, new key)`, sorted by the old key.
pub(crate) const RENAMED: &[(&str, &str)] = &[
    ("adaptive.compound", "lp.simplex.method.dual.pricing.use"),
    (
        "adaptive.dse_batch",
        "lp.simplex.method.dual.pricing.steepest.recompute",
    ),
    ("adaptive.dualize", "lp.simplex.dualize.mode"),
    (
        "adaptive.ft_chain",
        "lp.simplex.factorization.update.scheme",
    ),
    (
        "adaptive.refactor_clock",
        "lp.simplex.factorization.rebuild.fill_clock",
    ),
    (
        "dual_simplex.perturbation.before_phase1",
        "lp.simplex.method.dual.perturbation.before_phase1",
    ),
    (
        "dual_simplex.perturbation.bound_flip",
        "lp.simplex.method.dual.perturbation.on_boundflip_phase1",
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
        "lp.simplex.method.dual.phase1.costshift.strip",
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
        "lp.simplex.method.dual.phase1.auto.shift_share",
    ),
    (
        "dual_simplex.phase1.seat_resync",
        "lp.simplex.method.dual.phase1.boundflip.seat_resync",
    ),
    (
        "dual_simplex.phase1.stall_budget",
        "lp.simplex.method.dual.phase1.stall_budget",
    ),
    (
        "dual_simplex.phase1.strategy",
        "lp.simplex.method.dual.phase1.boundflip.pace",
    ),
    (
        "dual_simplex.phase1.strip_recompute",
        "lp.simplex.method.dual.phase1.costshift.strip_recompute",
    ),
    (
        "dual_simplex.price_accumulate",
        "lp.simplex.method.dual.price_accumulate",
    ),
    ("dual_simplex.pricing", "lp.simplex.method.dual.pricing.use"),
    (
        "dual_simplex.ratio_test.absorb_bounded",
        "lp.simplex.method.dual.ratio_test.absorb.bounded",
    ),
    (
        "dual_simplex.ratio_test.absorb_collect_sparse",
        "lp.simplex.method.dual.ratio_test.absorb.collect_sparse",
    ),
    (
        "dual_simplex.ratio_test.absorb_crossings",
        "lp.simplex.method.dual.ratio_test.absorb.crossings",
    ),
    (
        "dual_simplex.ratio_test.absorb_gate",
        "lp.simplex.method.dual.ratio_test.absorb.gate",
    ),
    (
        "dual_simplex.ratio_test.absorb_once",
        "lp.simplex.method.dual.ratio_test.absorb.once",
    ),
    (
        "dual_simplex.ratio_test.bound_flip",
        "lp.simplex.method.dual.ratio_test.long_step",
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
        "lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort",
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
        "lp.simplex.method.dual.ratio_test.positive_edge",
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
        "lp.simplex.method.dual.slipstream.mode",
    ),
    (
        "dual_simplex.slipstream.force",
        "lp.simplex.method.dual.slipstream.mode",
    ),
    (
        "dual_simplex.slipstream.sparse_x_fold",
        "lp.simplex.method.dual.slipstream.sparse_basic_update",
    ),
    (
        "dual_simplex.steepest_edge.abandon",
        "lp.simplex.method.dual.pricing.steepest.fallback",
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
        "lp.simplex.method.dual.pricing.steepest.max_rechoose_per_row",
    ),
    (
        "dual_simplex.steepest_edge.recompute_batched",
        "lp.simplex.method.dual.pricing.steepest.recompute",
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
        "lp.simplex.factorization.rewrite_touched_rows_only",
    ),
    (
        "factorization.adj_guard_consumption",
        "lp.simplex.factorization.update.column_driven.consumption_guard",
    ),
    (
        "factorization.adj_guard_den",
        "lp.simplex.factorization.adjacency.guard_den",
    ),
    (
        "factorization.adj_guard_num",
        "lp.simplex.factorization.adjacency.guard_num",
    ),
    (
        "factorization.adj_warm_on_cold",
        "lp.simplex.factorization.adjacency.warm_on_cold",
    ),
    ("factorization.backend", "lp.simplex.factorization.use"),
    (
        "factorization.eta_budget",
        "lp.simplex.factorization.rebuild.eta_budget",
    ),
    (
        "factorization.eta_drift_rebuild",
        "lp.simplex.factorization.rebuild.on_drift",
    ),
    (
        "factorization.eta_work_clock",
        "lp.simplex.factorization.rebuild.work_clock",
    ),
    (
        "factorization.invert_col_repair",
        "lp.simplex.factorization.invert.col_repair",
    ),
    (
        "factorization.invert_persist",
        "lp.simplex.factorization.invert.persist",
    ),
    (
        "factorization.invert_single_pass",
        "lp.simplex.factorization.invert.single_pass",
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
        "lp.simplex.factorization.rebuild.fill_clock",
    ),
    (
        "factorization.shift_rides_elim",
        "lp.simplex.factorization.shift_in_elimination",
    ),
    (
        "factorization.spike_reuse",
        "lp.simplex.factorization.spike.reuse",
    ),
    (
        "factorization.spike_reuse_sparse",
        "lp.simplex.factorization.spike.reuse_sparse",
    ),
    (
        "factorization.spike_scan_sparse",
        "lp.simplex.factorization.spike.scan_sparse",
    ),
    (
        "factorization.spike_sparse_clear",
        "lp.simplex.factorization.spike.sparse_clear",
    ),
    (
        "factorization.u_anchor",
        "lp.simplex.factorization.update.column_driven.anchor",
    ),
    (
        "factorization.u_back_colscatter",
        "lp.simplex.factorization.u_back_column_scatter",
    ),
    (
        "factorization.u_row_growth",
        "lp.simplex.factorization.u_row_growth",
    ),
    (
        "factorization.update_column_u",
        "lp.simplex.factorization.update.column_driven.enabled",
    ),
    (
        "factorization.update_scheme",
        "lp.simplex.factorization.update.scheme",
    ),
    (
        "lp.simplex.factorization.abover_touched_only",
        "lp.simplex.factorization.rewrite_touched_rows_only",
    ),
    (
        "lp.simplex.factorization.adj_guard_consumption",
        "lp.simplex.factorization.update.column_driven.consumption_guard",
    ),
    (
        "lp.simplex.factorization.adj_guard_den",
        "lp.simplex.factorization.adjacency.guard_den",
    ),
    (
        "lp.simplex.factorization.adj_guard_num",
        "lp.simplex.factorization.adjacency.guard_num",
    ),
    (
        "lp.simplex.factorization.adj_warm_on_cold",
        "lp.simplex.factorization.adjacency.warm_on_cold",
    ),
    (
        "lp.simplex.factorization.amortized_clock",
        "lp.simplex.factorization.rebuild.amortized_clock",
    ),
    (
        "lp.simplex.factorization.eta_budget",
        "lp.simplex.factorization.rebuild.eta_budget",
    ),
    (
        "lp.simplex.factorization.eta_drift_rebuild",
        "lp.simplex.factorization.rebuild.on_drift",
    ),
    (
        "lp.simplex.factorization.eta_work_clock",
        "lp.simplex.factorization.rebuild.work_clock",
    ),
    (
        "lp.simplex.factorization.invert_col_repair",
        "lp.simplex.factorization.invert.col_repair",
    ),
    (
        "lp.simplex.factorization.invert_persist",
        "lp.simplex.factorization.invert.persist",
    ),
    (
        "lp.simplex.factorization.invert_single_pass",
        "lp.simplex.factorization.invert.single_pass",
    ),
    (
        "lp.simplex.factorization.refactor_clock",
        "lp.simplex.factorization.rebuild.fill_clock",
    ),
    (
        "lp.simplex.factorization.shift_rides_elim",
        "lp.simplex.factorization.shift_in_elimination",
    ),
    (
        "lp.simplex.factorization.spike_reuse",
        "lp.simplex.factorization.spike.reuse",
    ),
    (
        "lp.simplex.factorization.spike_reuse_sparse",
        "lp.simplex.factorization.spike.reuse_sparse",
    ),
    (
        "lp.simplex.factorization.spike_scan_sparse",
        "lp.simplex.factorization.spike.scan_sparse",
    ),
    (
        "lp.simplex.factorization.spike_sparse_clear",
        "lp.simplex.factorization.spike.sparse_clear",
    ),
    (
        "lp.simplex.factorization.u_anchor",
        "lp.simplex.factorization.update.column_driven.anchor",
    ),
    (
        "lp.simplex.factorization.u_back_colscatter",
        "lp.simplex.factorization.u_back_column_scatter",
    ),
    (
        "lp.simplex.factorization.update_column_u",
        "lp.simplex.factorization.update.column_driven.enabled",
    ),
    (
        "lp.simplex.factorization.update_scheme",
        "lp.simplex.factorization.update.scheme",
    ),
    (
        "lp.simplex.method.dual.perturbation.bound_flip",
        "lp.simplex.method.dual.perturbation.on_boundflip_phase1",
    ),
    (
        "lp.simplex.method.dual.phase1.cost_shift_strip",
        "lp.simplex.method.dual.phase1.costshift.strip",
    ),
    (
        "lp.simplex.method.dual.phase1.seat_resync",
        "lp.simplex.method.dual.phase1.boundflip.seat_resync",
    ),
    (
        "lp.simplex.method.dual.phase1.strategy",
        "lp.simplex.method.dual.phase1.boundflip.pace",
    ),
    (
        "lp.simplex.method.dual.phase1.strip_recompute",
        "lp.simplex.method.dual.phase1.costshift.strip_recompute",
    ),
    (
        "lp.simplex.method.dual.pricing.steepest.max_rechoose_per_m",
        "lp.simplex.method.dual.pricing.steepest.max_rechoose_per_row",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_bounded",
        "lp.simplex.method.dual.ratio_test.absorb.bounded",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_collect_sparse",
        "lp.simplex.method.dual.ratio_test.absorb.collect_sparse",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_crossings",
        "lp.simplex.method.dual.ratio_test.absorb.crossings",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_gate",
        "lp.simplex.method.dual.ratio_test.absorb.gate",
    ),
    (
        "lp.simplex.method.dual.ratio_test.absorb_once",
        "lp.simplex.method.dual.ratio_test.absorb.once",
    ),
    (
        "lp.simplex.method.dual.ratio_test.bound_flip",
        "lp.simplex.method.dual.ratio_test.long_step",
    ),
    (
        "lp.simplex.method.dual.ratio_test.g1_absorb_skip",
        "lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort",
    ),
    (
        "lp.simplex.method.dual.slipstream.sparse_x_fold",
        "lp.simplex.method.dual.slipstream.sparse_basic_update",
    ),
    (
        "lp.simplex.method.primal.ratio_test",
        "lp.simplex.method.primal.ratio_test.use",
    ),
    (
        "lp.simplex.presolve.agg_gate",
        "lp.simplex.presolve.aggregator.keep_share",
    ),
    (
        "lp.simplex.presolve.aggregator",
        "lp.simplex.presolve.aggregator.enabled",
    ),
    (
        "lp.simplex.presolve.aggregator.gate",
        "lp.simplex.presolve.aggregator.keep_share",
    ),
    (
        "lp.simplex.presolve.fill_cap",
        "lp.simplex.presolve.aggregator.fill_cap",
    ),
    (
        "lp.simplex.presolve.implied_layer",
        "lp.simplex.presolve.implied.layer",
    ),
    (
        "lp.simplex.presolve.implied_lone_infinite",
        "lp.simplex.presolve.implied.lone_infinite",
    ),
    (
        "lp.simplex.presolve.implied_width_bar",
        "lp.simplex.presolve.implied.width_bar",
    ),
    (
        "lp.simplex.presolve.revert_sub",
        "lp.simplex.presolve.aggregator.revert_sub",
    ),
    (
        "lp.simplex.presolve.row_fill",
        "lp.simplex.presolve.aggregator.row_fill",
    ),
    (
        "lp.simplex.resync.adaptive",
        "lp.simplex.resync.margin.adaptive",
    ),
    (
        "lp.simplex.resync.margin",
        "lp.simplex.resync.margin.pivots",
    ),
    (
        "lp.simplex.resync.period",
        "lp.simplex.resync.period.pivots",
    ),
    (
        "lp.simplex.resync.periodic_adaptive",
        "lp.simplex.resync.period.adaptive",
    ),
    (
        "lp.simplex.resync.quiet_fraction",
        "lp.simplex.resync.quiet_share",
    ),
    (
        "lp.simplex.solves.col_obs_sampled",
        "lp.simplex.solves.density_sampling",
    ),
    (
        "lp.simplex.solves.drift_check_alpha",
        "lp.simplex.solves.drift_check",
    ),
    (
        "lp.simplex.solves.hyper_btran",
        "lp.simplex.solves.hyper.btran",
    ),
    (
        "lp.simplex.solves.hyper_cancel",
        "lp.simplex.solves.hyper.cancel",
    ),
    (
        "lp.simplex.solves.hyper_ftran",
        "lp.simplex.solves.hyper.ftran",
    ),
    (
        "lp.simplex.solves.hyper_triangle",
        "lp.simplex.solves.hyper.triangle",
    ),
    (
        "lp.simplex.warm_start.dual_form",
        "lp.simplex.dive.dual_form.mode",
    ),
    (
        "lp.simplex.warm_start.dual_inherit_weights",
        "lp.simplex.dive.dual_form.inherit_weights",
    ),
    (
        "lp.simplex.warm_start.dual_long_step",
        "lp.simplex.dive.dual_form.long_step",
    ),
    (
        "lp.simplex.warm_start.dual_perturb",
        "lp.simplex.dive.dual_form.perturb",
    ),
    (
        "lp.simplex.warm_start.dual_steepest_edge",
        "lp.simplex.dive.dual_form.steepest_edge",
    ),
    (
        "lp.simplex.warm_start.dual_steepest_unit_seed",
        "lp.simplex.dive.dual_form.steepest_unit_seed",
    ),
    (
        "lp.simplex.warm_start.edge_weight",
        "lp.simplex.dive.edge_weight",
    ),
    ("lp.simplex.warm_start.handle", "lp.simplex.dive.handle"),
    (
        "lp.simplex.warm_start.root_restart",
        "lp.simplex.dive.root_restart",
    ),
    (
        "lp.simplex.warm_start.tau_guard",
        "lp.simplex.dive.tau_guard",
    ),
    ("presolve.absorb_slack", "lp.simplex.presolve.absorb_slack"),
    (
        "presolve.agg_gate",
        "lp.simplex.presolve.aggregator.keep_share",
    ),
    (
        "presolve.aggregator",
        "lp.simplex.presolve.aggregator.enabled",
    ),
    (
        "presolve.dominated_cols",
        "lp.simplex.presolve.dominated_cols",
    ),
    (
        "presolve.doubleton_capped",
        "lp.simplex.presolve.doubleton_fill_cap",
    ),
    (
        "presolve.doubleton_uncapped",
        "lp.simplex.presolve.doubleton_fill_cap",
    ),
    ("presolve.drain", "lp.simplex.presolve.drain"),
    ("presolve.dual_pin", "lp.simplex.presolve.dual_pin"),
    (
        "presolve.dual_pin_all_passes",
        "lp.simplex.presolve.dual_pin",
    ),
    ("presolve.dup_cols", "lp.simplex.presolve.dup_cols"),
    (
        "presolve.fill_cap",
        "lp.simplex.presolve.aggregator.fill_cap",
    ),
    (
        "presolve.free_singleton",
        "lp.simplex.presolve.free_singleton",
    ),
    (
        "presolve.implied_free_per_side",
        "lp.simplex.presolve.implied.free",
    ),
    (
        "presolve.implied_free_two_sided",
        "lp.simplex.presolve.implied.free",
    ),
    (
        "presolve.implied_layer",
        "lp.simplex.presolve.implied.layer",
    ),
    (
        "presolve.implied_lone_infinite",
        "lp.simplex.presolve.implied.lone_infinite",
    ),
    (
        "presolve.implied_width_bar",
        "lp.simplex.presolve.implied.width_bar",
    ),
    ("presolve.mode", "lp.simplex.presolve.mode"),
    ("presolve.multi_sub", "lp.simplex.presolve.multi_sub"),
    (
        "presolve.parallel_rows",
        "lp.simplex.presolve.parallel_rows",
    ),
    (
        "presolve.revert_sub",
        "lp.simplex.presolve.aggregator.revert_sub",
    ),
    (
        "presolve.row_fill",
        "lp.simplex.presolve.aggregator.row_fill",
    ),
    ("presolve.strict", "lp.simplex.presolve.mode"),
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
    ("resync.adaptive", "lp.simplex.resync.margin.adaptive"),
    ("resync.margin", "lp.simplex.resync.margin.pivots"),
    ("resync.period", "lp.simplex.resync.period.pivots"),
    (
        "resync.periodic_adaptive",
        "lp.simplex.resync.period.adaptive",
    ),
    ("resync.quiet_fraction", "lp.simplex.resync.quiet_share"),
    ("resync.skip_cap", "lp.simplex.resync.skip_cap"),
    ("scaling.enabled", "lp.simplex.scaling.enabled"),
    ("simplex.driver", "lp.simplex.method.use"),
    ("simplex.dualize", "lp.simplex.dualize.mode"),
    ("simplex.dualize_loop", "lp.simplex.dualize.loop"),
    ("simplex.node_shape_select", "lp.simplex.method.use"),
    (
        "solves.btran_cost_model",
        "lp.simplex.solves.btran_cost_model",
    ),
    (
        "solves.col_obs_sampled",
        "lp.simplex.solves.density_sampling",
    ),
    ("solves.dense_lean", "lp.simplex.solves.dense_lean"),
    ("solves.drift_check_alpha", "lp.simplex.solves.drift_check"),
    (
        "solves.ftran_col_routing",
        "lp.simplex.solves.ftran_col_routing",
    ),
    ("solves.hyper_btran", "lp.simplex.solves.hyper.btran"),
    ("solves.hyper_cancel", "lp.simplex.solves.hyper.cancel"),
    ("solves.hyper_ftran", "lp.simplex.solves.hyper.ftran"),
    ("solves.hyper_triangle", "lp.simplex.solves.hyper.triangle"),
    ("solves.mark_walk", "lp.simplex.solves.mark_walk"),
    ("solves.reach_in_place", "lp.simplex.solves.reach_in_place"),
    ("solves.recip_pivots", "lp.simplex.solves.recip_pivots"),
    ("warm_start.dual_form", "lp.simplex.dive.dual_form.mode"),
    (
        "warm_start.dual_inherit_weights",
        "lp.simplex.dive.dual_form.inherit_weights",
    ),
    (
        "warm_start.dual_long_step",
        "lp.simplex.dive.dual_form.long_step",
    ),
    (
        "warm_start.dual_perturb",
        "lp.simplex.dive.dual_form.perturb",
    ),
    (
        "warm_start.dual_steepest_edge",
        "lp.simplex.dive.dual_form.steepest_edge",
    ),
    (
        "warm_start.dual_steepest_unit_seed",
        "lp.simplex.dive.dual_form.steepest_unit_seed",
    ),
    ("warm_start.edge_weight", "lp.simplex.dive.edge_weight"),
    ("warm_start.handle", "lp.simplex.dive.handle"),
    ("warm_start.pivot_budget", "lp.simplex.dive.pivot_budget"),
    (
        "warm_start.pivot_budget_ratio",
        "lp.simplex.dive.pivot_budget",
    ),
    ("warm_start.tau_guard", "lp.simplex.dive.tau_guard"),
];

/// The key `old` is now, when the tree replaced it.
pub(crate) fn renamed(old: &str) -> Option<&'static str> {
    RENAMED
        .binary_search_by(|(o, _)| (*o).cmp(old))
        .ok()
        .map(|i| RENAMED[i].1)
}

/// `(old key, new key, how the old value reads now)` for a key whose value changed shape when it
/// moved: two switches folded into one choice, a switch that became a value of a choice, a route
/// that became the `auto` value of the knob it decides. Sorted by the old key.
pub(crate) const RESHAPED: &[(&str, &str, &str)] = &[
    (
        "lp.ipm.crossover",
        "lp.ipm.crossover.mode",
        "`false` is `\"off\"`",
    ),
    (
        "lp.ipm.crossover_complementary",
        "lp.ipm.crossover.mode",
        "`true` is `\"complementary\"`",
    ),
    (
        "lp.ipm.crossover_dual_push",
        "lp.ipm.crossover.mode",
        "`true` is `\"push_dual\"`",
    ),
    (
        "lp.ipm.crossover_push",
        "lp.ipm.crossover.mode",
        "with the complementary push off, `true` is `\"push\"` and `false` is `\"guess\"`",
    ),
    ("lp.ipm.enabled", "lp.use", "`true` is `lp.use = \"ipm\"`"),
    (
        "lp.simplex.adaptive.compound",
        "lp.simplex.method.dual.pricing.use",
        "`true` is `\"auto\"`",
    ),
    (
        "lp.simplex.adaptive.dse_batch",
        "lp.simplex.method.dual.pricing.steepest.recompute",
        "`true` is `\"auto\"`",
    ),
    (
        "lp.simplex.adaptive.dualize",
        "lp.simplex.dualize.mode",
        "`true` is `\"auto\"`",
    ),
    (
        "lp.simplex.adaptive.ft_chain",
        "lp.simplex.factorization.update.scheme",
        "`true` is `\"auto\"`",
    ),
    (
        "lp.simplex.adaptive.refactor_clock",
        "lp.simplex.factorization.rebuild.fill_clock",
        "`true` is `\"auto\"`",
    ),
    (
        "lp.simplex.dualize",
        "lp.simplex.dualize.mode",
        "the same values",
    ),
    (
        "lp.simplex.dualize_loop",
        "lp.simplex.dualize.loop",
        "the same values",
    ),
    (
        "lp.simplex.method.dual.phase1.route_shift_share",
        "lp.simplex.method.dual.phase1.auto.shift_share",
        "set `lp.simplex.method.dual.phase1.use = \"auto\"` with it",
    ),
    (
        "lp.simplex.method.dual.pricing.steepest.abandon",
        "lp.simplex.method.dual.pricing.steepest.fallback",
        "`true` is `\"devex\"`, `false` is `\"off\"`",
    ),
    (
        "lp.simplex.method.dual.pricing.steepest.recompute_batched",
        "lp.simplex.method.dual.pricing.steepest.recompute",
        "`true` is `\"batched\"`, `false` is `\"per_row\"`",
    ),
    (
        "lp.simplex.method.dual.ratio_test.positive_edge_psi",
        "lp.simplex.method.dual.ratio_test.positive_edge",
        "the factor is now the setting's value",
    ),
    (
        "lp.simplex.method.dual.slipstream.enabled",
        "lp.simplex.method.dual.slipstream.mode",
        "`true` is `\"by_size\"`, `false` is `\"off\"`",
    ),
    (
        "lp.simplex.method.dual.slipstream.force",
        "lp.simplex.method.dual.slipstream.mode",
        "`true` is `\"always\"`",
    ),
    (
        "lp.simplex.node_shape_select",
        "lp.simplex.method.use",
        "`true` is `\"by_shape\"`",
    ),
    (
        "lp.simplex.presolve.doubleton_capped",
        "lp.simplex.presolve.doubleton_fill_cap",
        "`true` is `true`",
    ),
    (
        "lp.simplex.presolve.doubleton_uncapped",
        "lp.simplex.presolve.doubleton_fill_cap",
        "`true` is `false`",
    ),
    (
        "lp.simplex.presolve.dual_pin_all_passes",
        "lp.simplex.presolve.dual_pin",
        "`\"on\"` is `\"every_pass\"`, `\"off\"` is `\"first_pass\"`",
    ),
    (
        "lp.simplex.presolve.implied_free_per_side",
        "lp.simplex.presolve.implied.free",
        "`true` is `\"per_side\"`",
    ),
    (
        "lp.simplex.presolve.implied_free_two_sided",
        "lp.simplex.presolve.implied.free",
        "`true` is `\"two_sided\"`",
    ),
    (
        "lp.simplex.presolve.strict",
        "lp.simplex.presolve.mode",
        "`true` is `\"strict\"`",
    ),
    (
        "lp.simplex.warm_start.pivot_budget",
        "lp.simplex.dive.pivot_budget",
        "`\"off\"` is `\"off\"`; `\"on\"` is the budget multiple, as a number",
    ),
    (
        "lp.simplex.warm_start.pivot_budget_ratio",
        "lp.simplex.dive.pivot_budget",
        "the multiple is now the setting's value",
    ),
];

/// The new key and how an old value reads there, for a key whose value changed shape.
pub(crate) fn reshaped(old: &str) -> Option<(&'static str, &'static str)> {
    RESHAPED
        .binary_search_by(|(o, _, _)| (*o).cmp(old))
        .ok()
        .map(|i| (RESHAPED[i].1, RESHAPED[i].2))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every new key is a setting of the option table, and the old keys are sorted, so the
    /// binary search finds every one.
    /// A setting of the option table, or the backend strategy, which the option table leaves to
    /// the plugin keys.
    fn is_setting(key: &str) -> bool {
        super::super::config::entry(key).is_some() || key == super::super::config::BACKEND_KEY
    }

    /// Every reshaped key names a setting, is no longer one itself, and the table is sorted.
    #[test]
    fn every_reshaped_key_names_a_setting() {
        for (old, new, _) in RESHAPED {
            assert!(is_setting(new), "{old} -> {new}: no such setting");
            assert!(!is_setting(old), "{old} is still a setting");
            assert_eq!(reshaped(old).map(|r| r.0), Some(*new), "{old}");
        }
        assert!(
            RESHAPED.windows(2).all(|w| w[0].0 < w[1].0),
            "RESHAPED is not sorted"
        );
    }

    #[test]
    fn every_old_key_names_a_setting() {
        for (old, new) in RENAMED {
            assert!(is_setting(new), "{old} -> {new}: no such setting");
            assert_eq!(renamed(old), Some(*new), "{old}");
        }
        assert!(
            RENAMED.windows(2).all(|w| w[0].0 < w[1].0),
            "RENAMED is not sorted"
        );
    }
}
