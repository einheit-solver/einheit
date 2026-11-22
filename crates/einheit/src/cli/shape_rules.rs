//! The shape rules of the settings tree, checked over both option tables.
//!
//! Three of the tree's rules can be read off the tables mechanically:
//!
//! - **prefix**: three or more keys in one table whose names share their first word (`absorb_gate`,
//!   `absorb_once`, `absorb_bounded`) are a table that was flattened into the names, and belong in
//!   that table (`absorb.gate`, `absorb.once`, `absorb.bounded`).
//! - **coupling**: a setting never changes or depends on another setting. A description that says a
//!   setting implies, enables, overrides, outranks or requires another, or applies only with or
//!   under another ("With `mip.cuts.node.every`, ..."), names such a coupling. The dependent
//!   setting belongs under the one it depends on, and an exclusive choice spread over several keys
//!   belongs in one key.
//! - **default**: every setting states its default, so `einheit config` prints a value for it.
//!
//! The settings that break a rule today are listed in [`ALLOWED`]. A new break fails the test, and
//! so does an entry that no longer breaks its rule, so the list only shrinks.

use std::collections::{BTreeMap, BTreeSet};

use super::flags::{FLAGS, Settings};

/// Phrases in a setting's description that name a coupling to another setting.
const COUPLING: [&str; 12] = [
    "implies",
    "enables the",
    "overrides",
    "outrank",
    "requires lp.",
    "requires mip.",
    "read only with",
    "pins this",
    "with lp.",
    "with `lp.",
    "with `mip.",
    "under `mip.",
];

/// The breaks of the shape rules the tree still has, as `rule: what`. The reshaping of the tree
/// removes them; nothing is added here.
const ALLOWED: &[&str] = &[
    "coupling: lp.ipm.crossover_dual_push",
    "coupling: lp.ipm.crossover_push",
    "coupling: lp.simplex.adaptive.compound",
    "coupling: lp.simplex.adaptive.dse_batch",
    "coupling: lp.simplex.adaptive.dualize",
    "coupling: lp.simplex.adaptive.ft_chain",
    "coupling: lp.simplex.adaptive.refactor_clock",
    "coupling: lp.simplex.dualize_loop",
    "coupling: lp.simplex.factorization.adj_guard_consumption",
    "coupling: lp.simplex.factorization.u_anchor",
    "coupling: lp.simplex.method.dual.ratio_test.positive_edge_psi",
    "coupling: lp.simplex.method.dual.slipstream.candidate_set",
    "coupling: lp.simplex.method.dual.slipstream.sparse_x_fold",
    "coupling: lp.simplex.node_shape_select",
    "coupling: lp.simplex.presolve.fill_cap",
    "coupling: lp.simplex.presolve.row_fill",
    "coupling: lp.simplex.warm_start.dual_inherit_weights",
    "coupling: lp.simplex.warm_start.dual_long_step",
    "coupling: lp.simplex.warm_start.dual_perturb",
    "coupling: lp.simplex.warm_start.dual_steepest_edge",
    "coupling: lp.simplex.warm_start.dual_steepest_unit_seed",
    "coupling: mip.closed_root.stall_rounds",
    "coupling: mip.cuts.node.age",
    "coupling: mip.cuts.node.backoff",
    "coupling: mip.cuts.node.rounds",
    "coupling: mip.cuts.node.rows",
    "coupling: mip.cuts.root.stall_rounds",
    "coupling: mip.presolve.symmetry_leaders_not_binary",
    "coupling: mip.presolve.symmetry_lexred",
    "coupling: mip.presolve.symmetry_orbital",
    "coupling: mip.presolve.symmetry_orbitopes",
    "default: lp.simplex.adaptive.compound",
    "default: lp.simplex.adaptive.dse_batch",
    "default: lp.simplex.adaptive.dualize",
    "default: lp.simplex.adaptive.ft_chain",
    "default: lp.simplex.adaptive.refactor_clock",
    "default: lp.simplex.factorization.adj_guard_den",
    "default: lp.simplex.factorization.adj_guard_num",
    "default: lp.simplex.factorization.eta_budget",
    "default: lp.simplex.factorization.invert_col_repair",
    "default: lp.simplex.factorization.invert_persist",
    "default: lp.simplex.factorization.invert_single_pass",
    "default: lp.simplex.factorization.markowitz_limit",
    "default: lp.simplex.factorization.refactor_clock",
    "default: lp.simplex.factorization.spike_reuse",
    "default: lp.simplex.factorization.u_row_growth",
    "default: lp.simplex.method.dual.pricing.steepest.accept_ratio",
    "default: lp.simplex.method.dual.pricing.steepest.batch_tile",
    "default: lp.simplex.method.dual.pricing.steepest.divergence_max",
    "default: lp.simplex.method.dual.pricing.steepest.max_rechoose_per_m",
    "default: lp.simplex.method.dual.pricing.steepest.recompute_interval",
    "default: lp.simplex.method.dual.pricing.steepest.sustain_min_rows",
    "default: lp.simplex.method.dual.slipstream.force",
    "default: lp.simplex.presolve.absorb_slack",
    "default: lp.simplex.presolve.agg_gate",
    "default: lp.simplex.presolve.dominated_cols",
    "default: lp.simplex.presolve.drain",
    "default: lp.simplex.presolve.dual_pin",
    "default: lp.simplex.presolve.dual_pin_all_passes",
    "default: lp.simplex.presolve.dup_cols",
    "default: lp.simplex.presolve.fill_cap",
    "default: lp.simplex.presolve.free_singleton",
    "default: lp.simplex.presolve.implied_layer",
    "default: lp.simplex.presolve.implied_lone_infinite",
    "default: lp.simplex.presolve.implied_width_bar",
    "default: lp.simplex.presolve.parallel_rows",
    "default: lp.simplex.presolve.revert_sub",
    "default: lp.simplex.presolve.row_fill",
    "default: lp.simplex.resync.margin",
    "default: lp.simplex.resync.period",
    "default: lp.simplex.resync.quiet_fraction",
    "default: lp.simplex.resync.skip_cap",
    "default: lp.simplex.solves.dense_lean",
    "default: lp.simplex.solves.hyper_btran",
    "default: lp.simplex.solves.hyper_ftran",
    "default: lp.simplex.solves.key_order",
    "default: lp.simplex.solves.mark_walk",
    "default: lp.simplex.solves.reach_in_place",
    "prefix: lp.ipm.crossover_*",
    "prefix: lp.simplex.factorization.adj_*",
    "prefix: lp.simplex.factorization.eta_*",
    "prefix: lp.simplex.factorization.invert_*",
    "prefix: lp.simplex.factorization.spike_*",
    "prefix: lp.simplex.factorization.u_*",
    "prefix: lp.simplex.method.dual.ratio_test.absorb_*",
    "prefix: lp.simplex.presolve.implied_*",
    "prefix: lp.simplex.solves.hyper_*",
    "prefix: lp.simplex.warm_start.dual_*",
    "prefix: mip.cuts.cover_*",
    "prefix: mip.cuts.root.run_*",
    "prefix: mip.heuristic_queue.pool_*",
    "prefix: mip.memory.spill_*",
    "prefix: mip.presolve.symmetry_*",
];

/// Every setting key with its description and whether it states a default.
fn settings() -> Vec<(&'static str, &'static str, bool)> {
    let defaults = Settings::default();
    let mut out: Vec<_> = FLAGS
        .iter()
        .filter_map(|f| f.key.map(|k| (k, f.help, (f.default)(&defaults).is_some())))
        .collect();
    #[cfg(feature = "mip")]
    out.extend(
        crate::mip::cli::flags::FLAGS
            .iter()
            .filter_map(|f| f.key.map(|k| (k, f.help, f.default.is_some()))),
    );
    out
}

/// The breaks of the shape rules, as `rule: what`.
fn breaks() -> BTreeSet<String> {
    let all = settings();
    let mut out = BTreeSet::new();
    let mut groups: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for &(key, help, has_default) in &all {
        let (table, name) = key.rsplit_once('.').unwrap_or(("", key));
        let word = name.split('_').next().unwrap_or(name);
        *groups.entry((table, word)).or_default() += 1;
        let help = help.to_lowercase();
        if COUPLING.iter().any(|phrase| help.contains(phrase)) {
            out.insert(format!("coupling: {key}"));
        }
        if !has_default {
            out.insert(format!("default: {key}"));
        }
    }
    for ((table, word), count) in groups {
        // A group is a prefix only when some name in it carries the word as a prefix, not when
        // three tables merely hold a key of the same single word.
        let prefixed = all.iter().any(|&(k, _, _)| {
            k.rsplit_once('.')
                .is_some_and(|(t, n)| t == table && n.starts_with(&format!("{word}_")))
        });
        if count >= 3 && prefixed {
            out.insert(format!("prefix: {table}.{word}_*"));
        }
    }
    out
}

#[test]
fn the_settings_tree_keeps_its_shape_rules() {
    let found = breaks();
    // A build without the MIP engine has no `mip.*` table, so its entries are not breaks there.
    let allowed: BTreeSet<String> = ALLOWED
        .iter()
        .filter(|s| cfg!(feature = "mip") || !s.contains(": mip."))
        .map(|s| (*s).to_owned())
        .collect();
    let new: Vec<_> = found.difference(&allowed).collect();
    let mended: Vec<_> = allowed.difference(&found).collect();
    assert!(
        new.is_empty(),
        "settings that break the tree's shape rules (see this module's header): {new:#?}"
    );
    assert!(
        mended.is_empty(),
        "these no longer break their rule; remove them from ALLOWED: {mended:#?}"
    );
}
