//! The translation of a version-0 settings file's MIP settings to version 1 (`config_version = 0`,
//! the schema the search read up to the settings tree's shape rules).
//!
//! Most version-0 keys only moved: [`MOVED`] names each one's version-1 key, and the value carries
//! over. The multi-select strategies' lists became one switch per component: a version-0 list
//! replaced the default selection, so every built-in component it leaves out is switched off and
//! every plugin item it names is switched on.

use crate::config_version::{self, Flat, Upgraded, text};

/// `(version-0 key, version-1 key)` for every version-0 key that only moved, sorted by the old key.
const MOVED: &[(&str, &str)] = &[
    ("mip.closed_root.floor", "mip.closed_root.floor_secs"),
    (
        "mip.closed_root.stall_rounds",
        "mip.closed_root.capped.stall_rounds",
    ),
    ("mip.crossover", "mip.heuristics.crossover.enabled"),
    ("mip.cuts.clique", "mip.cuts.clique.enabled"),
    ("mip.cuts.cover", "mip.cuts.cmir.cover.enabled"),
    ("mip.cuts.cover_choice", "mip.cuts.cmir.cover.choice"),
    ("mip.cuts.cover_compete", "mip.cuts.cmir.cover.compete"),
    ("mip.cuts.node.rows", "mip.cuts.node.rows_share"),
    ("mip.cuts.root.effort", "mip.cuts.root.effort_factor"),
    ("mip.cuts.root.floor", "mip.cuts.root.floor_secs"),
    ("mip.cuts.root.run_on", "mip.cuts.root.run_on.enabled"),
    (
        "mip.cuts.root.run_on.work",
        "mip.cuts.root.run_on.work_factor",
    ),
    ("mip.cuts.root.run_on_gain", "mip.cuts.root.run_on.gain"),
    ("mip.cuts.root.run_on_window", "mip.cuts.root.run_on.window"),
    (
        "mip.cuts.root.run_on_work",
        "mip.cuts.root.run_on.work_factor",
    ),
    ("mip.cuts.zero_half", "mip.cuts.zero_half.enabled"),
    ("mip.dive", "mip.heuristics.dive.enabled"),
    ("mip.exchange.interval", "mip.exchange.interval_secs"),
    (
        "mip.feasibility_jump",
        "mip.heuristics.feasibility_jump.enabled",
    ),
    (
        "mip.feasible_rounding.enabled",
        "mip.heuristics.feasible_rounding.enabled",
    ),
    (
        "mip.feasible_rounding.equalities",
        "mip.heuristics.feasible_rounding.equalities",
    ),
    (
        "mip.fix_propagate.backtrack",
        "mip.heuristics.fix_propagate.backtrack",
    ),
    (
        "mip.fix_propagate.before_cuts",
        "mip.heuristics.fix_propagate.before_cuts",
    ),
    (
        "mip.fix_propagate.enabled",
        "mip.heuristics.fix_propagate.enabled",
    ),
    (
        "mip.fix_propagate.flips",
        "mip.heuristics.fix_propagate.flips",
    ),
    (
        "mip.fix_propagate.repair",
        "mip.heuristics.fix_propagate.repair",
    ),
    ("mip.heuristic_budget", "mip.heuristics.budget_share"),
    (
        "mip.heuristic_queue.capacity",
        "mip.heuristics.queue.capacity",
    ),
    (
        "mip.heuristic_queue.jump_high",
        "mip.heuristics.queue.pool.jumpers.high",
    ),
    (
        "mip.heuristic_queue.jump_low",
        "mip.heuristics.queue.pool.jumpers.low",
    ),
    (
        "mip.heuristic_queue.jumpers",
        "mip.heuristics.queue.pool.jumpers.count",
    ),
    (
        "mip.heuristic_queue.min_value",
        "mip.heuristics.queue.post.min_value",
    ),
    (
        "mip.heuristic_queue.novelty",
        "mip.heuristics.queue.post.novelty",
    ),
    (
        "mip.heuristic_queue.one_racer",
        "mip.heuristics.queue.one_racer",
    ),
    (
        "mip.heuristic_queue.pool",
        "mip.heuristics.queue.pool.enabled",
    ),
    (
        "mip.heuristic_queue.pool_poll",
        "mip.heuristics.queue.pool.poll_secs",
    ),
    (
        "mip.heuristic_queue.pool_take",
        "mip.heuristics.queue.pool.take",
    ),
    (
        "mip.heuristic_queue.pool_waiting",
        "mip.heuristics.queue.pool.waiting",
    ),
    (
        "mip.heuristic_queue.post_below",
        "mip.heuristics.queue.post.below",
    ),
    (
        "mip.heuristic_queue.promise",
        "mip.heuristics.queue.post.promise",
    ),
    ("mip.heuristic_queue.time", "mip.heuristics.queue.time"),
    (
        "mip.heuristic_queue.workers",
        "mip.heuristics.queue.pool.workers",
    ),
    (
        "mip.heuristic_queue.yield",
        "mip.heuristics.queue.post.yield",
    ),
    (
        "mip.heuristics.queue.pool.poll",
        "mip.heuristics.queue.pool.poll_secs",
    ),
    ("mip.local_mip", "mip.heuristics.local_mip.enabled"),
    (
        "mip.lp.root.ipm_head_start",
        "mip.lp.root.ipm_head_start_secs",
    ),
    ("mip.memory.spill", "mip.memory.spill.enabled"),
    (
        "mip.memory.spill.disk_limit",
        "mip.memory.spill.disk_limit_mib",
    ),
    ("mip.memory.spill_dir", "mip.memory.spill.dir"),
    (
        "mip.memory.spill_disk_limit",
        "mip.memory.spill.disk_limit_mib",
    ),
    ("mip.presolve.symmetry", "mip.presolve.symmetry.enabled"),
    (
        "mip.presolve.symmetry_leaders_not_binary",
        "mip.presolve.symmetry.leaders_not_binary",
    ),
    (
        "mip.presolve.symmetry_lexred",
        "mip.presolve.symmetry.lexred",
    ),
    (
        "mip.presolve.symmetry_orbital",
        "mip.presolve.symmetry.orbital",
    ),
    (
        "mip.presolve.symmetry_orbitopes",
        "mip.presolve.symmetry.orbitopes",
    ),
    ("mip.preview_notice", "cli.preview_notice"),
    ("mip.probing.after_restart", "mip.restart.probe_again"),
    ("mip.probing.restart_share", "mip.restart.min_fixed_share"),
    ("mip.proximity", "mip.heuristics.proximity.enabled"),
    ("mip.root_ipm_head_start", "mip.lp.root.ipm_head_start_secs"),
    ("mip.root_lp", "mip.lp.root.use"),
    ("mip.search.node_handle", "mip.lp.node.handle"),
    (
        "mip.search.node_lp.dse_reopt_per_row_below",
        "mip.lp.node.dse_per_row_below",
    ),
    (
        "mip.search.node_lp.primal_ratio_test",
        "mip.lp.node.primal_ratio_test",
    ),
    ("mip.search.restart.enabled", "mip.restart.enabled"),
    ("mip.search.restart.late", "mip.restart.late"),
    (
        "mip.search.restart.min_reduction",
        "mip.restart.min_reduction",
    ),
    ("mip.search.restart.reference", "mip.restart.reference"),
    ("mip.search.restart.share", "mip.restart.min_fixed_share"),
    (
        "mip.strong_branching.parallel_root",
        "mip.branching.reliability.parallel_root",
    ),
    ("mip.sub_mip.enabled", "mip.heuristics.sub_mip.enabled"),
    ("mip.sub_mip.rate", "mip.heuristics.sub_mip.rate"),
    (
        "mip.sub_mip.time_share",
        "mip.heuristics.sub_mip_time_share",
    ),
];

/// The search's own heuristics as a version-0 list named them, with their version-1 names.
const HEURISTICS: &[(&str, &str)] = &[
    ("dive", "dive"),
    ("fix-propagate", "fix_propagate"),
    ("pump", "pump"),
    ("pump-dp2", "pump_dp2"),
    ("pump-dp3", "pump_dp3"),
    ("pump-dp4", "pump_dp4"),
    ("pump-exp", "pump_exp"),
    ("pump-penalty-add", "pump_penalty_add"),
    ("pump-penalty-mul", "pump_penalty_mul"),
    ("sub-mip", "sub_mip"),
    ("tempering", "tempering"),
];

/// The search's own separators as a version-0 list named them, with their version-1 names.
const SEPARATORS: &[(&str, &str)] = &[
    ("aggregation", "aggregation"),
    ("clique", "clique"),
    ("cmir", "cmir"),
    ("gmi", "gmi"),
    ("indicator", "indicator"),
    ("zero-half", "zero_half"),
];

/// The version-0 switches of the heuristics a set list decided instead.
const HEURISTIC_SWITCHES: &[&str] = &[
    "mip.dive",
    "mip.fix_propagate.enabled",
    "mip.pump.enabled",
    "mip.sub_mip.enabled",
];

/// The version-0 switches of the separators a set list decided instead.
const SEPARATOR_SWITCHES: &[&str] = &[
    "mip.cuts.aggregation.enabled",
    "mip.cuts.clique",
    "mip.cuts.zero_half",
];

/// Translate the MIP settings of a version-0 file, in place.
pub(crate) fn upgrade(table: &mut toml::Table) -> Result<(), String> {
    config_version::upgrade(
        table,
        MOVED,
        |_| false,
        |old, up| {
            list(
                old,
                up,
                "mip.heuristics.use",
                "mip.heuristics",
                HEURISTICS,
                HEURISTIC_SWITCHES,
            )?;
            list(
                old,
                up,
                "mip.cuts.separators.use",
                "mip.cuts",
                SEPARATORS,
                SEPARATOR_SWITCHES,
            )?;
            list(old, up, "mip.lazy.use", "mip.lazy", &[], &[])?;
            pump(old, up)?;
            queue(old, up)?;
            components(old, up)
        },
    )
}

fn at(key: &str, why: &str) -> String {
    format!("`config_version = 0`: `{key}` {why}")
}

/// A version-0 `on|off` setting's value.
fn on_off(key: &str, value: &toml::Value) -> Result<bool, String> {
    match value {
        toml::Value::Boolean(b) => Ok(*b),
        v => match text(v).as_str() {
            "on" | "true" => Ok(true),
            "off" | "false" => Ok(false),
            other => Err(at(key, &format!("takes on or off, not `{other}`"))),
        },
    }
}

/// A multi-select strategy's version-0 list: each built-in component on when listed and off when
/// not, each plugin item listed on.
fn list(
    old: &mut Flat,
    up: &mut Upgraded,
    key: &str,
    strategy: &str,
    builtins: &[(&str, &str)],
    switches: &[&str],
) -> Result<(), String> {
    let Some(value) = old.remove(key) else {
        return Ok(());
    };
    let items: Vec<String> = value
        .as_array()
        .and_then(|a| a.iter().map(|i| i.as_str().map(str::to_owned)).collect())
        .ok_or_else(|| at(key, "takes a list of names"))?;
    for switch in switches {
        old.remove(*switch);
    }
    let pumps = items.iter().filter(|i| i.starts_with("pump")).count();
    if pumps > 1 {
        return Err(at(
            key,
            "names more than one pump, which it ran in the list's order; version 1 runs its \
             pumps in its own order, so write the file for version 1",
        ));
    }
    for (v0, v1) in builtins {
        let on = items.iter().any(|i| i == v0);
        up.put(
            &format!("{strategy}.{v1}.enabled"),
            toml::Value::Boolean(on),
            key,
        )?;
    }
    for item in &items {
        if builtins.iter().any(|(v0, _)| v0 == item) {
            continue;
        }
        if !item.contains('.') {
            return Err(at(
                key,
                &format!(
                    "names `{item}`, which is no component of einheit's own; version 1 turns a \
                     plugin's item on by its qualified name, `{strategy}.\"<plugin>.{item}\".enabled`"
                ),
            ));
        }
        up.put(
            &format!("{strategy}.{item}.enabled"),
            toml::Value::Boolean(true),
            key,
        )?;
    }
    Ok(())
}

/// `mip.pump.enabled = false` ran no pump; `true` kept the pumps the run had, or the classic pump
/// when it had none, which only `false` could leave it with.
fn pump(old: &mut Flat, up: &mut Upgraded) -> Result<(), String> {
    const KEY: &str = "mip.pump.enabled";
    let Some(value) = old.remove(KEY) else {
        return Ok(());
    };
    if on_off(KEY, &value)? {
        return Ok(());
    }
    for (_, name) in HEURISTICS.iter().filter(|(v0, _)| v0.starts_with("pump")) {
        up.put(
            &format!("mip.heuristics.{name}.enabled"),
            toml::Value::Boolean(false),
            KEY,
        )?;
    }
    Ok(())
}

/// `mip.heuristic_queue.enabled` became the queue's mode: `true` runs the heuristics beside the
/// search, `false` before it.
fn queue(old: &mut Flat, up: &mut Upgraded) -> Result<(), String> {
    const KEY: &str = "mip.heuristic_queue.enabled";
    let Some(value) = old.remove(KEY) else {
        return Ok(());
    };
    let mode = if on_off(KEY, &value)? {
        "beside"
    } else {
        "before"
    };
    up.put(
        "mip.heuristics.queue.mode",
        toml::Value::String(mode.to_owned()),
        KEY,
    )
}

/// The components' own settings: a heuristic's under its version-1 name, a plugin separator's
/// under `mip.cuts`, and a branching rule's statistics table under `mip.branching.table`, which
/// whichever rule keeps statistics reads.
fn components(old: &mut Flat, up: &mut Upgraded) -> Result<(), String> {
    let keys: Vec<String> = old.keys().cloned().collect();
    for key in keys {
        let new = if let Some(rest) = key.strip_prefix("mip.heuristics.") {
            HEURISTICS.iter().find_map(|(v0, v1)| {
                rest.strip_prefix(v0)
                    .and_then(|r| r.strip_prefix('.'))
                    .map(|setting| format!("mip.heuristics.{v1}.{setting}"))
            })
        } else if let Some(rest) = key.strip_prefix("mip.cuts.separators.") {
            Some(format!("mip.cuts.{rest}"))
        } else if matches!(
            key.as_str(),
            "mip.branching.pseudocost.table" | "mip.branching.reliability.table"
        ) {
            Some("mip.branching.table".to_owned())
        } else {
            None
        };
        if let Some(new) = new
            && let Some(value) = old.remove(&key)
        {
            up.put(&new, value, &key)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::settings::Tree;
    use super::*;
    use crate::mip::Options;
    use crate::mip::cli::flags::by_key;

    fn load(text: &str) -> Result<Tree, String> {
        let mut tree = Tree::default();
        tree.read_toml(text)?;
        Ok(tree)
    }

    /// The version-0 file `v0` records the same settings as the version-1 file `v1`.
    fn same_as(v0: &str, v1: &str) {
        let old = load(&format!("config_version = 0\n{v0}"))
            .unwrap_or_else(|why| panic!("version 0 `{v0}`: {why}"));
        let new = load(&format!("config_version = 1\n{v1}"))
            .unwrap_or_else(|why| panic!("version 1 `{v1}`: {why}"));
        assert_eq!(old, new, "version 0 `{v0}` against `{v1}`");
    }

    /// A TOML literal for a setting's printed default.
    fn literal(text: &str) -> String {
        if text == "true" || text == "false" || text.parse::<f64>().is_ok() {
            text.to_owned()
        } else {
            format!("\"{text}\"")
        }
    }

    /// Every key that only moved records under its new name, whatever the value.
    #[test]
    fn every_moved_key_records_as_its_new_key() {
        let defaults = Options::default();
        for (old, new) in MOVED {
            assert!(by_key(old).is_none(), "{old} is still a setting");
            let value = match by_key(new) {
                Some(flag) => flag
                    .default
                    .map_or_else(|| "1".to_owned(), |f| literal(&f(&defaults))),
                // A key version 2 moved on (`mip::settings_v1`) is a thread count.
                None if crate::mip::settings_v1::MOVED.iter().any(|(k, _)| k == new) => {
                    "1".to_owned()
                }
                // `cli.preview_notice` is a setting of the tree, not of the option table.
                None => "false".to_owned(),
            };
            same_as(&format!("{old} = {value}\n"), &format!("{new} = {value}\n"));
        }
        assert!(
            MOVED.windows(2).all(|w| w[0].0 < w[1].0),
            "MOVED is not sorted"
        );
    }

    /// A version-0 list decided every built-in component of its strategy: the ones it names are
    /// on, the rest off, and the switches it decided are ignored.
    #[test]
    fn a_list_becomes_one_switch_per_component() {
        same_as(
            "[mip]\ndive = true\n[mip.heuristics]\nuse = [\"fix-propagate\", \"pump-dp4\"]\n",
            "[mip.heuristics]\n\
             dive.enabled = false\nfix_propagate.enabled = true\npump.enabled = false\n\
             pump_dp2.enabled = false\npump_dp3.enabled = false\npump_dp4.enabled = true\n\
             pump_exp.enabled = false\npump_penalty_add.enabled = false\n\
             pump_penalty_mul.enabled = false\nsub_mip.enabled = false\n\
             tempering.enabled = false\n",
        );
        same_as(
            "[mip.cuts.separators]\nuse = [\"gmi\", \"zero-half\"]\n",
            "[mip.cuts]\naggregation.enabled = false\nclique.enabled = false\n\
             cmir.enabled = false\ngmi.enabled = true\nindicator.enabled = false\n\
             zero_half.enabled = true\n",
        );
        same_as(
            "[mip.lazy]\nuse = [\"tsp.subtours\"]\n",
            "[mip.lazy.\"tsp.subtours\"]\nenabled = true\n",
        );
    }

    #[test]
    fn the_folded_switches_load_as_their_settings() {
        same_as(
            "[mip.pump]\nenabled = false\n",
            "[mip.heuristics]\npump.enabled = false\npump_dp2.enabled = false\n\
             pump_dp3.enabled = false\npump_dp4.enabled = false\npump_exp.enabled = false\n\
             pump_penalty_add.enabled = false\npump_penalty_mul.enabled = false\n",
        );
        same_as("[mip.pump]\nenabled = true\n", "");
        same_as(
            "[mip.heuristic_queue]\nenabled = true\n",
            "[mip.heuristics.queue]\nmode = \"beside\"\n",
        );
        same_as(
            "[mip.heuristic_queue]\nenabled = \"off\"\n",
            "[mip.heuristics.queue]\nmode = \"before\"\n",
        );
        // A component's own settings follow it to its version-1 name.
        same_as(
            "[mip.heuristics]\nuse = [\"pump-dp4\"]\n[mip.heuristics.pump-dp4]\nrounds = 30\n",
            "[mip.heuristics]\n\
             dive.enabled = false\nfix_propagate.enabled = false\npump.enabled = false\n\
             pump_dp2.enabled = false\npump_dp3.enabled = false\npump_dp4.enabled = true\n\
             pump_exp.enabled = false\npump_penalty_add.enabled = false\n\
             pump_penalty_mul.enabled = false\nsub_mip.enabled = false\n\
             tempering.enabled = false\npump_dp4.rounds = 30\n",
        );
        same_as(
            "[mip.branching]\nuse = \"pseudocost\"\n[mip.branching.pseudocost]\ntable = \"racer\"\n",
            "[mip.branching]\nuse = \"pseudocost\"\ntable = \"racer\"\n",
        );
    }

    /// A version-0 setting version 1 cannot say is refused, naming its key.
    #[test]
    fn a_setting_version_1_cannot_say_is_refused() {
        for (v0, named) in [
            (
                "[mip.heuristics]\nuse = [\"pump\", \"pump-dp4\"]\n",
                "mip.heuristics.use",
            ),
            ("[mip.lazy]\nuse = [\"subtours\"]\n", "mip.lazy.use"),
            (
                "[mip.probing]\nrestart_share = 0.2\n[mip.search.restart]\nshare = 0.3\n",
                "mip.restart.min_fixed_share",
            ),
        ] {
            let why = load(&format!("config_version = 0\n{v0}")).unwrap_err();
            assert!(why.contains(named), "{v0}: {why}");
        }
    }
}
