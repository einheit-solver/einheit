//! **The settings tree of the MIP search**: the search's strategies, the components selected in them,
//! and each component's settings — from a TOML file (`--config`) and one at a time
//! (`--set key=value`), checked against the plugin registry before the model is read.
//!
//! Two kinds of strategy select the search's components:
//!
//! | key | selects | |
//! |---|---|---|
//! | `mip.branching.use` | the branching rule | one name; `reliability` by default |
//! | `mip.heuristics.<name>.enabled` | the primal heuristics | one switch per heuristic |
//! | `mip.cuts.<name>.enabled` | the root cut loop's separators | one switch per separator |
//! | `mip.lazy.<plugin>.<item>.enabled` | the lazy-constraint checks | none by default |
//! | `observers.use`, `controllers.use` | the search's observers and controllers | lists, in order |
//!
//! A single-select strategy names its component with `use`. A multi-select strategy has no list:
//! each component is turned on or off by its own `enabled`, so a run that turns one heuristic on
//! names that heuristic alone, whatever the default set is. einheit's own components' switches are
//! value settings of the option table (`mip.heuristics.dive.enabled`); a plugin's item is turned on
//! by its qualified name, `mip.heuristics."<plugin>.<item>".enabled = true`. Observers and
//! controllers stay lists: they run in the order given and serve the LP engine too.
//!
//! A component's settings sit under its strategy at its name: `mip.branching.reliability.chain`,
//! `mip.heuristics.pump_dp4.rounding`, and for a plugin's `mip.lazy.<plugin>.<item>.<key>`. A setting
//! of a component that is not selected is refused, naming the key. `mip.branching.table` is read by
//! whichever selected rule keeps a statistics table. `plugins.path` lists the plugin libraries, or
//! directories of them, a run loads, after those `EINHEIT_PLUGIN_PATH` lists.
//!
//! ```toml
//! [plugins]
//! path = ["target/release/libtsp.dylib"]
//!
//! [mip.lazy."tsp.subtours"]
//! enabled = true
//!
//! [mip.branching]
//! use = "pseudocost"
//! table = "racer"
//! ```
//!
//! Beside the strategies, `cli.preview_notice` (`true` by default) says whether the `einheit`
//! binary prints its one-line preview notice on stderr before a MIP solve.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::plugin::Registry;

use crate::mip::Options;
use crate::mip::fp;
use crate::mip::plugin::{self, BranchingRule};

/// The setting a statistics-keeping branching rule reads for where it keeps its table.
pub(crate) const BRANCHING_TABLE: &str = "mip.branching.table";
/// What `mip.branching.table` chooses.
const TABLE_HELP: &str = "Where a rule that keeps statistics (pseudocost, reliability) keeps them: \
                          one table every racer reads and writes (fleet), or one per racer (racer).";
/// The setting a plugin item of a multi-select strategy is turned on by.
const ENABLED: &str = "enabled";
/// The strategy of the branching rule.
pub(crate) const BRANCHING: &str = "mip.branching";
/// The strategy of the primal heuristics.
pub(crate) const HEURISTICS: &str = "mip.heuristics";
/// The strategy of the root cut loop's separators.
pub(crate) const SEPARATORS: &str = "mip.cuts";
/// The strategy of the lazy-constraint checks.
pub(crate) const LAZY: &str = "mip.lazy";
/// The strategy of the search's observers.
pub(crate) const OBSERVERS: &str = "observers";
/// The strategy of the search's controllers.
pub(crate) const CONTROLLERS: &str = "controllers";
/// Whether the `einheit` binary prints the preview notice before a MIP solve.
pub(crate) const PREVIEW_NOTICE: &str = "cli.preview_notice";
/// The plugin libraries a run loads.
pub(crate) const PATH_KEY: &str = "plugins.path";
/// Installed plugins a run never loads from the user plugin folder.
pub(crate) const DISABLE_KEY: &str = "plugins.disable";
/// Whether a run reads the user plugin folder.
pub(crate) const DISCOVER_KEY: &str = "plugins.discover";
/// The top-level tables of a settings file or the project file that belong to the LP engine, which
/// a MIP solve leaves to `einheit lp`.
const LP_TABLES: [&str; 1] = ["lp"];

/// Every strategy, longest first, so a key matches the most specific one.
const STRATEGIES: [&str; 6] = [
    SEPARATORS,
    BRANCHING,
    HEURISTICS,
    CONTROLLERS,
    OBSERVERS,
    LAZY,
];

/// The branching rule a run uses when it names none (ADR 0141, reliability branching is the
/// default).
pub(crate) const DEFAULT_BRANCHING: &str = "reliability";

/// The search's own heuristics, which the search runs inside itself: their names turn their
/// switches. Each pump item is one pump ([`crate::mip::fp::PumpVariant::ITEMS`]), and a list may
/// hold several.
pub(crate) const BUILTIN_HEURISTICS: [&str; 11] = [
    "fix_propagate",
    "pump",
    "pump_dp2",
    "pump_dp3",
    "pump_dp4",
    "pump_exp",
    "pump_penalty_add",
    "pump_penalty_mul",
    "dive",
    "sub_mip",
    "tempering",
];

/// The search's own separators, in the order the root cut loop runs them.
pub(crate) const BUILTIN_SEPARATORS: [&str; 7] = [
    "cmir",
    "aggregation",
    "gmi",
    "indicator",
    "clique",
    "zero_half",
    "implied_bound",
];

/// A setting's value as a file or `--set` gives it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    Text(String),
    List(Vec<String>),
}

/// One component's setting: the strategy, the component's name as written, the key and its text.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ItemSetting {
    pub(crate) strategy: &'static str,
    pub(crate) item: String,
    pub(crate) key: String,
    pub(crate) text: String,
}

/// The settings a run gave, before the registry checks them.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct Tree {
    pub(crate) plugin_paths: Vec<String>,
    /// `plugins.disable`: installed plugins never loaded from the user plugin folder.
    pub(crate) disable: Vec<String>,
    /// `plugins.discover`, when it was set: whether the user plugin folder is read.
    pub(crate) discover: Option<bool>,
    /// What each strategy that was set selects.
    pub(crate) selections: BTreeMap<&'static str, Vec<String>>,
    pub(crate) settings: Vec<ItemSetting>,
    /// `mip.branching.table`, when it was set.
    pub(crate) branching_table: Option<String>,
    /// `cli.preview_notice`, when it was set.
    pub(crate) preview_notice: Option<bool>,
    /// The settings that hold an option's value ([`Flag::key`](crate::mip::cli::flags::Flag::key)),
    /// in the order they were given, not yet applied.
    pub(crate) values: Vec<(&'static str, String)>,
}

impl Tree {
    /// Record `key = value`.
    pub(crate) fn set(&mut self, key: &str, value: Value) -> Result<(), String> {
        if key == PATH_KEY {
            self.plugin_paths = list(key, value)?;
            return Ok(());
        }
        if key == DISABLE_KEY {
            self.disable = list(key, value)?;
            return Ok(());
        }
        if key == DISCOVER_KEY {
            self.discover = Some(match single(key, value)?.as_str() {
                "true" => true,
                "false" => false,
                other => return Err(format!("`{key}` takes true or false, got `{other}`")),
            });
            return Ok(());
        }
        if key == PREVIEW_NOTICE {
            self.preview_notice = Some(match single(key, value)?.as_str() {
                "true" => true,
                "false" => false,
                other => return Err(format!("`{key}` takes true or false, got `{other}`")),
            });
            return Ok(());
        }
        if let Some(flag) = crate::mip::cli::flags::by_key(key) {
            let key = flag.key.expect("found by its key");
            self.values.push((key, single(key, value)?));
            return Ok(());
        }
        if key == BRANCHING_TABLE {
            self.branching_table = Some(single(key, value)?);
            return Ok(());
        }
        if let Some(why) = replaced(key) {
            return Err(why);
        }
        let Some((strategy, rest)) = STRATEGIES.iter().find_map(|&strategy| {
            key.strip_prefix(strategy)
                .and_then(|r| r.strip_prefix('.'))
                .map(|r| (strategy, r))
        }) else {
            return Err(unknown(key));
        };
        let segments: Vec<&str> = rest.split('.').collect();
        let multi = [HEURISTICS, SEPARATORS, LAZY].contains(&strategy);
        match segments.as_slice() {
            ["use"] if multi => return Err(no_list(strategy)),
            ["use"] => {
                let names = if strategy == BRANCHING {
                    vec![single(key, value)?]
                } else {
                    list(key, value)?
                };
                self.selections.insert(strategy, names);
            }
            // A plugin item of a multi-select strategy turned on or off by its own switch.
            [plugin, item, last] if multi && *last == ENABLED => {
                let on = match single(key, value)?.as_str() {
                    "true" | "on" => true,
                    "false" | "off" => false,
                    other => return Err(format!("`{key}` takes true or false, got `{other}`")),
                };
                let name = format!("{plugin}.{item}");
                let names = self.selections.entry(strategy).or_default();
                names.retain(|n| *n != name);
                if on {
                    names.push(name);
                }
            }
            [item, last] if multi && *last == ENABLED => {
                return Err(format!(
                    "`{key}`: `{item}` is not one of einheit's own components of `{strategy}`; a \
                     plugin's item is turned on by its qualified name, \
                     `{strategy}.\"<plugin>.<item>\".{ENABLED}`"
                ));
            }
            [item, setting] => self.settings.push(ItemSetting {
                strategy,
                item: (*item).to_owned(),
                key: (*setting).to_owned(),
                text: single(key, value)?,
            }),
            [plugin, item, setting] => self.settings.push(ItemSetting {
                strategy,
                item: format!("{plugin}.{item}"),
                key: (*setting).to_owned(),
                text: single(key, value)?,
            }),
            _ => return Err(unknown(key)),
        }
        Ok(())
    }

    /// Record a `--set key=value`: a list strategy's value splits at commas.
    pub(crate) fn set_text(&mut self, assignment: &str) -> Result<(), String> {
        let (key, text) = assignment
            .split_once('=')
            .ok_or_else(|| format!("--set expects key=value, got `{assignment}`"))?;
        let (key, text) = (key.trim(), text.trim());
        // The lists: the plugin paths, and the strategies that run their components in order.
        let is_list = [PATH_KEY, DISABLE_KEY, "observers.use", "controllers.use"].contains(&key);
        let value = if is_list {
            Value::List(
                text.split(',')
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .map(str::to_owned)
                    .collect(),
            )
        } else {
            Value::Text(text.to_owned())
        };
        self.set(key, value)
    }

    /// Record every setting of the TOML document `text`: its tables for the LP engine are
    /// `einheit lp`'s, so one file can hold both engines' settings. A refused document records
    /// nothing.
    pub(crate) fn read_toml(&mut self, text: &str) -> Result<(), String> {
        let mut table: toml::Table = text.parse().map_err(|e| format!("{e}"))?;
        let version = crate::config_version::take(&mut table)?;
        for lp in LP_TABLES {
            table.remove(lp);
        }
        if version == 0 {
            super::settings_v0::upgrade(&mut table)?;
        }
        if version <= 1 {
            super::settings_v1::upgrade(&mut table)?;
        }
        self.read_table(table)
    }

    /// Record the project file's settings: its tables for the LP engine are `einheit lp`'s, and
    /// the rest is recorded as a file's is. A refused file records nothing.
    pub(crate) fn read_project(
        &mut self,
        project: &crate::plugin::discover::Project,
    ) -> Result<(), String> {
        let mut table = project.settings.clone();
        let version = crate::config_version::take(&mut table)
            .map_err(|why| format!("the project file `{}`: {why}", project.path.display()))?;
        for lp in LP_TABLES {
            table.remove(lp);
        }
        if version == 0 {
            super::settings_v0::upgrade(&mut table)
                .map_err(|why| format!("the project file `{}`: {why}", project.path.display()))?;
        }
        if version <= 1 {
            super::settings_v1::upgrade(&mut table)
                .map_err(|why| format!("the project file `{}`: {why}", project.path.display()))?;
        }
        self.read_table(table)
            .map_err(|why| format!("the project file `{}`: {why}", project.path.display()))
    }

    /// Record every setting of a parsed file. A refused file records nothing.
    fn read_table(&mut self, table: toml::Table) -> Result<(), String> {
        let mut flat = Vec::new();
        flatten("", &toml::Value::Table(table), &mut flat)?;
        let mut tree = self.clone();
        for (key, value) in flat {
            tree.set(&key, value)?;
        }
        *self = tree;
        Ok(())
    }

    /// What the strategy `strategy` selects, when it was set.
    pub(crate) fn selected(&self, strategy: &str) -> Option<&[String]> {
        self.selections.get(strategy).map(Vec::as_slice)
    }
}

/// The `mip.*` keys the settings tree replaced: `(old key, new key, how an old value reads now)`,
/// sorted by the old key. A key that only moved has no note. A file or `--set` naming one is
/// refused with the new key named, so an old settings file or benchmark arm stops on its first run
/// instead of solving with the default.
pub(crate) const RENAMED: &[(&str, &str, &str)] = &[
    ("mip.closed_root.floor", "mip.closed_root.floor_secs", ""),
    (
        "mip.closed_root.stall_rounds",
        "mip.closed_root.capped.stall_rounds",
        "",
    ),
    ("mip.crossover", "mip.heuristics.crossover.enabled", ""),
    ("mip.cuts.clique", "mip.cuts.clique.enabled", ""),
    ("mip.cuts.cover", "mip.cuts.cmir.cover.enabled", ""),
    ("mip.cuts.cover_choice", "mip.cuts.cmir.cover.choice", ""),
    ("mip.cuts.cover_compete", "mip.cuts.cmir.cover.compete", ""),
    ("mip.cuts.node.rows", "mip.cuts.node.rows_share", ""),
    ("mip.cuts.root.effort", "mip.cuts.root.effort_factor", ""),
    ("mip.cuts.root.floor", "mip.cuts.root.floor_secs", ""),
    ("mip.cuts.root.run_on", "mip.cuts.root.run_on.enabled", ""),
    (
        "mip.cuts.root.run_on.work",
        "mip.cuts.root.run_on.work_factor",
        "",
    ),
    ("mip.cuts.root.run_on_gain", "mip.cuts.root.run_on.gain", ""),
    (
        "mip.cuts.root.run_on_window",
        "mip.cuts.root.run_on.window",
        "",
    ),
    (
        "mip.cuts.root.run_on_work",
        "mip.cuts.root.run_on.work_factor",
        "",
    ),
    (
        "mip.cuts.separators.use",
        "mip.cuts.<name>.enabled",
        "each component has its own switch, and `einheit config` lists them",
    ),
    ("mip.cuts.zero_half", "mip.cuts.zero_half.enabled", ""),
    ("mip.dive", "mip.heuristics.dive.enabled", ""),
    ("mip.exchange.interval", "mip.exchange.interval_secs", ""),
    (
        "mip.feasibility_jump",
        "mip.heuristics.feasibility_jump.enabled",
        "",
    ),
    (
        "mip.feasible_rounding.enabled",
        "mip.heuristics.feasible_rounding.enabled",
        "",
    ),
    (
        "mip.feasible_rounding.equalities",
        "mip.heuristics.feasible_rounding.equalities",
        "",
    ),
    (
        "mip.fix_propagate.backtrack",
        "mip.heuristics.fix_propagate.backtrack",
        "",
    ),
    (
        "mip.fix_propagate.before_cuts",
        "mip.heuristics.fix_propagate.before_cuts",
        "",
    ),
    (
        "mip.fix_propagate.enabled",
        "mip.heuristics.fix_propagate.enabled",
        "",
    ),
    (
        "mip.fix_propagate.flips",
        "mip.heuristics.fix_propagate.flips",
        "",
    ),
    (
        "mip.fix_propagate.repair",
        "mip.heuristics.fix_propagate.repair",
        "",
    ),
    ("mip.heuristic_budget", "mip.heuristics.budget_share", ""),
    (
        "mip.heuristic_queue.capacity",
        "mip.heuristics.queue.capacity",
        "",
    ),
    (
        "mip.heuristic_queue.enabled",
        "mip.heuristics.queue.mode",
        "`true` is `\"beside\"`, `false` is `\"before\"`",
    ),
    (
        "mip.heuristic_queue.jump_high",
        "mip.heuristics.queue.pool.jumpers.high",
        "",
    ),
    (
        "mip.heuristic_queue.jump_low",
        "mip.heuristics.queue.pool.jumpers.low",
        "",
    ),
    ("mip.heuristic_queue.jumpers", "mip.jumpers", ""),
    (
        "mip.heuristic_queue.min_value",
        "mip.heuristics.queue.post.min_value",
        "",
    ),
    (
        "mip.heuristic_queue.novelty",
        "mip.heuristics.queue.post.novelty",
        "",
    ),
    (
        "mip.heuristic_queue.one_racer",
        "mip.heuristics.queue.one_racer",
        "",
    ),
    (
        "mip.heuristic_queue.pool",
        "mip.heuristics.queue.pool.enabled",
        "",
    ),
    (
        "mip.heuristic_queue.pool_poll",
        "mip.heuristics.queue.pool.poll_secs",
        "",
    ),
    (
        "mip.heuristic_queue.pool_take",
        "mip.heuristics.queue.pool.take",
        "",
    ),
    (
        "mip.heuristic_queue.pool_waiting",
        "mip.heuristics.queue.pool.waiting",
        "",
    ),
    (
        "mip.heuristic_queue.post_below",
        "mip.heuristics.queue.post.below",
        "",
    ),
    (
        "mip.heuristic_queue.promise",
        "mip.heuristics.queue.post.promise",
        "",
    ),
    ("mip.heuristic_queue.time", "mip.heuristics.queue.time", ""),
    ("mip.heuristic_queue.workers", "mip.heuristic_workers", ""),
    (
        "mip.heuristic_queue.yield",
        "mip.heuristics.queue.post.yield",
        "",
    ),
    (
        "mip.heuristics.queue.pool.jumpers.count",
        "mip.jumpers",
        "a count or a fraction of the racers",
    ),
    (
        "mip.heuristics.queue.pool.poll",
        "mip.heuristics.queue.pool.poll_secs",
        "",
    ),
    (
        "mip.heuristics.queue.pool.workers",
        "mip.heuristic_workers",
        "a count or a fraction of the workers",
    ),
    (
        "mip.heuristics.use",
        "mip.heuristics.<name>.enabled",
        "each component has its own switch, and `einheit config` lists them",
    ),
    (
        "mip.lazy.use",
        "mip.lazy.<plugin>.<item>.enabled",
        "each component has its own switch, and `einheit config` lists them",
    ),
    ("mip.local_mip", "mip.heuristics.local_mip.enabled", ""),
    (
        "mip.lp.root.ipm_head_start",
        "mip.lp.root.ipm_head_start_secs",
        "",
    ),
    ("mip.memory.spill", "mip.memory.spill.enabled", ""),
    (
        "mip.memory.spill.disk_limit",
        "mip.memory.spill.disk_limit_mib",
        "",
    ),
    ("mip.memory.spill_dir", "mip.memory.spill.dir", ""),
    (
        "mip.memory.spill_disk_limit",
        "mip.memory.spill.disk_limit_mib",
        "",
    ),
    ("mip.presolve.symmetry", "mip.presolve.symmetry.enabled", ""),
    (
        "mip.presolve.symmetry_leaders_not_binary",
        "mip.presolve.symmetry.leaders_not_binary",
        "",
    ),
    (
        "mip.presolve.symmetry_lexred",
        "mip.presolve.symmetry.lexred",
        "",
    ),
    (
        "mip.presolve.symmetry_orbital",
        "mip.presolve.symmetry.orbital",
        "",
    ),
    (
        "mip.presolve.symmetry_orbitopes",
        "mip.presolve.symmetry.orbitopes",
        "",
    ),
    ("mip.preview_notice", "cli.preview_notice", ""),
    ("mip.probing.after_restart", "mip.restart.probe_again", ""),
    (
        "mip.probing.restart_share",
        "mip.restart.min_fixed_share",
        "one share for the root restart and the racing probe's",
    ),
    ("mip.proximity", "mip.heuristics.proximity.enabled", ""),
    (
        "mip.pump.enabled",
        "mip.heuristics.pump_dp4.enabled",
        "`true` is `mip.heuristics.pump_dp4.enabled = true`; `false` is every pump's switch `false`",
    ),
    (
        "mip.root_ipm_head_start",
        "mip.lp.root.ipm_head_start_secs",
        "",
    ),
    ("mip.root_lp", "mip.lp.root.use", ""),
    ("mip.search.node_handle", "mip.lp.node.handle", ""),
    (
        "mip.search.node_lp.dse_reopt_per_row_below",
        "mip.lp.node.dse_per_row_below",
        "",
    ),
    (
        "mip.search.node_lp.primal_ratio_test",
        "mip.lp.node.primal_ratio_test",
        "",
    ),
    ("mip.search.restart.enabled", "mip.restart.enabled", ""),
    ("mip.search.restart.late", "mip.restart.late", ""),
    (
        "mip.search.restart.min_reduction",
        "mip.restart.min_reduction",
        "",
    ),
    ("mip.search.restart.reference", "mip.restart.reference", ""),
    (
        "mip.search.restart.share",
        "mip.restart.min_fixed_share",
        "",
    ),
    (
        "mip.strong_branching.parallel_root",
        "mip.branching.reliability.parallel_root",
        "",
    ),
    ("mip.sub_mip.enabled", "mip.heuristics.sub_mip.enabled", ""),
    ("mip.sub_mip.rate", "mip.heuristics.sub_mip.rate", ""),
    (
        "mip.sub_mip.time_share",
        "mip.heuristics.sub_mip_time_share",
        "",
    ),
];

/// The refusal of a key the tree replaced, naming the key it is now.
fn replaced(key: &str) -> Option<String> {
    let i = RENAMED.binary_search_by(|(o, _, _)| (*o).cmp(key)).ok()?;
    let (_, new, how) = RENAMED[i];
    Some(if how.is_empty() {
        format!("`{key}` is now `{new}`")
    } else {
        format!("`{key}` is now `{new}`: {how}")
    })
}

/// The refusal of a multi-select strategy's `use`, which the per-component switches replaced.
fn no_list(strategy: &str) -> String {
    format!(
        "`{strategy}.use` is gone: each component has its own switch, \
         `{strategy}.<name>.{ENABLED}` for einheit's own and `{strategy}.\"<plugin>.<item>\".{ENABLED}` \
         for a plugin's (`einheit config` lists them)"
    )
}

fn unknown(key: &str) -> String {
    if let Some(why) = replaced(key) {
        return why;
    }
    if key.starts_with("lp.") {
        return format!(
            "`{key}` is a setting of the LP engine, and a MIP solve does not read the `lp.*` \
             settings: its node LPs keep the search's own options. A settings file's `[lp]` \
             table is left to `einheit lp`, which solves the model's continuous relaxation"
        );
    }
    format!(
        "unknown setting `{key}`; settings are the option table's `mip.*` keys, `<strategy>.use` \
         for a single-select strategy, `<strategy>.<component>.<key>` and \
         `<strategy>.<plugin>.<item>.<key>` for the strategies {}, `{BRANCHING_TABLE}`, \
         `{PREVIEW_NOTICE}`, `{PATH_KEY}`, `{DISABLE_KEY}` and `{DISCOVER_KEY}`",
        STRATEGIES.join(", ")
    )
}

fn single(key: &str, value: Value) -> Result<String, String> {
    match value {
        Value::Text(t) => Ok(t),
        Value::List(_) => Err(format!("`{key}` takes one value, not a list")),
    }
}

fn list(key: &str, value: Value) -> Result<Vec<String>, String> {
    match value {
        Value::List(v) => Ok(v),
        Value::Text(t) if key == PATH_KEY || key == DISABLE_KEY => Ok(vec![t]),
        Value::Text(_) => Err(format!("`{key}` takes a list of names")),
    }
}

fn flatten(
    prefix: &str,
    value: &toml::Value,
    out: &mut Vec<(String, Value)>,
) -> Result<(), String> {
    let key = |k: &str| {
        if prefix.is_empty() {
            k.to_owned()
        } else {
            format!("{prefix}.{k}")
        }
    };
    match value {
        toml::Value::Table(t) => {
            for (k, v) in t {
                flatten(&key(k), v, out)?;
            }
        }
        toml::Value::Array(items) => {
            let names = items
                .iter()
                .map(|i| match i {
                    toml::Value::String(s) => Ok(s.clone()),
                    _ => Err(format!("`{prefix}` takes a list of strings")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            out.push((prefix.to_owned(), Value::List(names)));
        }
        toml::Value::String(s) => out.push((prefix.to_owned(), Value::Text(s.clone()))),
        toml::Value::Boolean(b) => out.push((prefix.to_owned(), Value::Text(b.to_string()))),
        toml::Value::Integer(i) => out.push((prefix.to_owned(), Value::Text(i.to_string()))),
        toml::Value::Float(f) => out.push((prefix.to_owned(), Value::Text(f.to_string()))),
        toml::Value::Datetime(_) => return Err(format!("`{prefix}` takes no date")),
    }
    Ok(())
}

/// Load the libraries `EINHEIT_PLUGIN_PATH` lists, then those `paths` list; then offer the
/// plugins installed in the user plugin folder unless the tree turned `plugins.discover` off,
/// leaving out those `plugins.disable` names. A library named by path wins over the folder.
pub(crate) fn load_plugins(registry: &mut Registry, tree: &Tree) -> Result<(), String> {
    let mut all: Vec<PathBuf> = crate::plugin::plugin_path_var();
    all.extend(tree.plugin_paths.iter().map(PathBuf::from));
    for path in all {
        for library in crate::plugin::libraries(&path) {
            registry.load(&library).map_err(|e| e.to_string())?;
        }
    }
    if tree.discover != Some(false)
        && let Some(dir) = crate::plugin::discover::plugin_dir()
    {
        registry.offer_folder(&dir);
    }
    registry.withdraw(&tree.disable);
    Ok(())
}

/// Every component name the tree's strategies select, for loading the installed plugins they need.
pub(crate) fn selected_names(tree: &Tree) -> impl Iterator<Item = &str> {
    tree.selections.values().flatten().map(String::as_str)
}

/// A run's resolved selection: the branching rule, with what `--stats` reports of it.
pub(crate) struct Resolved {
    pub(crate) brancher: BranchingRule,
    /// The rule's statistics table, `fleet` or `racer`; `-` for a rule without one.
    pub(crate) table: String,
    /// The strong-branching budget's quotient, or `off`.
    pub(crate) sb_budget: String,
    /// The strong-branching allowance's share, or `off`.
    pub(crate) sb_allowance: String,
}

/// Configure every component the tree names, resolve its selections into `opts`, and create the
/// branching rule. Refused, naming the key, when a name is unknown or ambiguous, a setting is
/// unknown or does not parse, or a setting belongs to a component its strategy does not select —
/// before the model is read.
pub(crate) fn resolve(
    registry: &mut Registry,
    tree: &Tree,
    opts: &mut Options,
) -> Result<Resolved, String> {
    use crate::plugin::Kind;
    use einheit_plugin_sdk::mip::abi::{
        EH_KIND_MIP_BRANCHER, EH_KIND_MIP_HEURISTIC, EH_KIND_MIP_LAZY,
    };

    // Each strategy's selection, as qualified names.
    let rule_named = tree
        .selected(BRANCHING)
        .and_then(<[String]>::first)
        .cloned()
        .unwrap_or_else(|| DEFAULT_BRANCHING.to_owned());
    let rule = registry
        .resolve(Kind::Other(EH_KIND_MIP_BRANCHER), &rule_named)
        .map_err(|e| format!("`{BRANCHING}.use`: {e}"))?;
    // einheit's own components by their switches, then the plugin items turned on by name.
    let plugins_of = |strategy| {
        tree.selected(strategy)
            .map(<[String]>::to_vec)
            .unwrap_or_default()
    };
    let mut heuristics = switched_heuristics(opts);
    heuristics.extend(plugins_of(HEURISTICS));
    let mut separators = switched_separators(opts);
    separators.extend(plugins_of(SEPARATORS));
    let lazy: Vec<String> = tree
        .selected(LAZY)
        .map(<[String]>::to_vec)
        .unwrap_or_default();
    let observers: Vec<String> = tree
        .selected(OBSERVERS)
        .map(<[String]>::to_vec)
        .unwrap_or_default();
    let controllers: Vec<String> = tree
        .selected(CONTROLLERS)
        .map(<[String]>::to_vec)
        .unwrap_or_default();

    let qualify =
        |registry: &Registry, kind: Kind, strategy: &str, names: &[String], builtin: &[&str]| {
            names
                .iter()
                .map(|n| {
                    if builtin.contains(&n.as_str()) {
                        return Ok(n.clone());
                    }
                    registry
                        .resolve(kind, n)
                        .map_err(|e| format!("`{strategy}`: {e}"))
                })
                .collect::<Result<Vec<String>, String>>()
        };
    let heuristic_items = qualify(
        registry,
        Kind::Other(EH_KIND_MIP_HEURISTIC),
        HEURISTICS,
        &heuristics,
        &BUILTIN_HEURISTICS,
    )?;
    let separator_items = qualify(
        registry,
        Kind::Other(einheit_plugin_sdk::mip::abi::EH_KIND_MIP_SEPARATOR),
        SEPARATORS,
        &separators,
        &[],
    )?;
    let lazy_items = qualify(registry, Kind::Other(EH_KIND_MIP_LAZY), LAZY, &lazy, &[])?;
    let observer_items = qualify(registry, Kind::Observer, OBSERVERS, &observers, &[])?;
    let controller_items = qualify(registry, Kind::Controller, CONTROLLERS, &controllers, &[])?;

    let mut values: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    // Every setting names a component its strategy selects.
    for s in &tree.settings {
        if s.strategy == BRANCHING && s.key == "table" {
            return Err(format!(
                "`{BRANCHING}.{}.table` is now `{BRANCHING_TABLE}`, read by whichever rule is \
                 selected",
                s.item
            ));
        }
        let (selected, kind): (Vec<&String>, Kind) = match s.strategy {
            BRANCHING => (vec![&rule], Kind::Other(EH_KIND_MIP_BRANCHER)),
            HEURISTICS => (
                heuristic_items.iter().collect(),
                Kind::Other(EH_KIND_MIP_HEURISTIC),
            ),
            SEPARATORS => (
                separator_items.iter().collect(),
                Kind::Other(einheit_plugin_sdk::mip::abi::EH_KIND_MIP_SEPARATOR),
            ),
            LAZY => (lazy_items.iter().collect(), Kind::Other(EH_KIND_MIP_LAZY)),
            OBSERVERS => (observer_items.iter().collect(), Kind::Observer),
            _ => (controller_items.iter().collect(), Kind::Controller),
        };
        let key = format!("{}.{}.{}", s.strategy, s.item, s.key);
        let item = if BUILTIN_HEURISTICS.contains(&s.item.as_str()) && s.strategy == HEURISTICS {
            s.item.clone()
        } else {
            registry
                .resolve(kind, &s.item)
                .map_err(|e| format!("`{key}`: {e}"))?
        };
        if !selected.contains(&&item) {
            let what = if selected.is_empty() {
                "nothing".to_owned()
            } else {
                selected
                    .iter()
                    .map(|n| format!("`{n}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            return Err(format!(
                "`{key}` is a setting of `{item}`, which `{}` does not select; it selects {what}",
                s.strategy
            ));
        }
        values
            .entry(item)
            .or_default()
            .push((s.key.clone(), s.text.clone()));
    }
    // `mip.branching.table` is the selected rule's, when the rule keeps a statistics table.
    if let Some(table) = &tree.branching_table {
        if !registry.settings(&rule).iter().any(|s| s.key == "table") {
            return Err(format!(
                "`{BRANCHING_TABLE}` is read by a rule that keeps a statistics table \
                 (pseudocost, reliability); `{BRANCHING}.use` selects `{rule}`"
            ));
        }
        values
            .entry(rule.clone())
            .or_default()
            .insert(0, ("table".to_owned(), table.clone()));
    }
    // A pump item's own settings: `rounding` and `rounds`.
    let mut pump_settings: BTreeMap<String, (Option<fp::PumpRounding>, Option<usize>)> =
        BTreeMap::new();
    for (item, pairs) in &values {
        if fp::PumpVariant::from_item(item).is_some() {
            let entry = pump_settings.entry(item.clone()).or_default();
            for (k, v) in pairs {
                let v = v.trim_matches('"');
                match k.as_str() {
                    "rounding" => {
                        entry.0 = Some(fp::PumpRounding::from_name(v).ok_or_else(|| {
                            format!(
                                "`{HEURISTICS}.{item}.rounding` takes one of {:?}, got `{v}`",
                                fp::PumpRounding::NAMES
                            )
                        })?);
                    }
                    "rounds" => {
                        entry.1 = Some(v.parse().map_err(|_| {
                            format!("`{HEURISTICS}.{item}.rounds` takes a count, got `{v}`")
                        })?);
                    }
                    _ => {
                        return Err(format!(
                            "`{HEURISTICS}.{item}` has the settings `rounding` and `rounds`, not \
                             `{k}`"
                        ));
                    }
                }
            }
            continue;
        }
        if item == "tempering" {
            let t = &mut opts.tempering_params;
            for (k, v) in pairs {
                let v = v.trim_matches('"');
                let x: f64 = v.parse().map_err(|_| {
                    format!("`{HEURISTICS}.tempering.{k}` takes a number, got `{v}`")
                })?;
                if !(x.is_finite() && x > 0.0) {
                    return Err(format!(
                        "`{HEURISTICS}.tempering.{k}` takes a positive number, got `{v}`"
                    ));
                }
                match k.as_str() {
                    "temperature" => t.temperature = x,
                    "penalty" => t.penalty = x,
                    "passes" => t.passes = x,
                    _ => {
                        return Err(format!(
                            "`{HEURISTICS}.tempering` has the settings `temperature`, `penalty` \
                             and `passes`, not `{k}`"
                        ));
                    }
                }
            }
            continue;
        }
        if s_is_builtin_heuristic(item) {
            return Err(format!("`{HEURISTICS}.{item}` has no settings"));
        }
        registry
            .configure_text(item, pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .map_err(|e| format!("`{item}`: {e}"))?;
    }

    // The selections into the options; each component is created with its settings now, so one
    // that refuses its settings does so before the model is read.
    opts.fix_propagate = heuristic_items.iter().any(|n| n == "fix_propagate");
    opts.pumps = heuristic_items
        .iter()
        .filter_map(|n| {
            let variant = fp::PumpVariant::from_item(n)?;
            let mut config = fp::PumpConfig::of(variant);
            if let Some(&(rounding, rounds)) = pump_settings.get(n) {
                config.rounding = rounding.unwrap_or(config.rounding);
                config.rounds = rounds.unwrap_or(config.rounds);
            }
            Some(config)
        })
        .collect();
    opts.tempering = heuristic_items.iter().any(|n| n == "tempering");
    opts.dive = heuristic_items.iter().any(|n| n == "dive");
    opts.sub_mip = heuristic_items.iter().any(|n| n == "sub_mip");
    opts.heuristics = heuristic_items
        .iter()
        .filter(|n| !BUILTIN_HEURISTICS.contains(&n.as_str()))
        .map(|n| plugin::heuristic(registry, n).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let on = |name: &str| separator_items.iter().any(|n| n == name);
    opts.cmir_cuts = on("cmir");
    opts.aggregation_cuts = on("aggregation");
    opts.gmi_cuts = on("gmi");
    opts.indicator_cuts = on("indicator");
    opts.clique_cuts = on("clique");
    opts.zero_half_cuts = on("zero_half");
    opts.implied_bound_cuts = on("implied_bound");
    opts.separators = separator_items
        .iter()
        .filter(|n| !BUILTIN_SEPARATORS.contains(&n.as_str()))
        .map(|n| plugin::separator(registry, n).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    opts.lazy = lazy_items
        .iter()
        .map(|n| plugin::lazy(registry, n).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let observer_refs: Vec<&str> = observer_items.iter().map(String::as_str).collect();
    let controller_refs: Vec<&str> = controller_items.iter().map(String::as_str).collect();
    opts.callbacks = registry
        .callbacks(&observer_refs, &controller_refs)
        .map_err(|e| e.to_string())?;

    let brancher =
        plugin::brancher(registry, &rule).map_err(|e| format!("`{BRANCHING}.use`: {e}"))?;
    let setting = |key: &str| {
        registry
            .settings(&rule)
            .iter()
            .any(|s| s.key == key)
            .then(|| {
                values
                    .get(&rule)
                    .and_then(|v| v.iter().rev().find(|(k, _)| k == key))
                    .map(|(_, t)| t.clone())
            })
    };
    let table = match setting("table") {
        None => "-".to_owned(),
        Some(set) => set.unwrap_or_else(|| "fleet".to_owned()),
    };
    let sb_budget = match setting("sb_budget") {
        Some(Some(q)) => q,
        _ => "off".to_owned(),
    };
    // Unset on the reliability rule, the allowance is the rule's default; a rule without the
    // setting has none.
    let sb_allowance = match setting("sb_allowance") {
        Some(Some(q)) => q,
        Some(None) => crate::mip::brancher::ALLOWANCE_SHARE.to_owned(),
        None => "off".to_owned(),
    };
    Ok(Resolved {
        brancher,
        table,
        sb_budget,
        sb_allowance,
    })
}

fn s_is_builtin_heuristic(item: &str) -> bool {
    BUILTIN_HEURISTICS.contains(&item)
}

/// The built-in heuristics whose switches `opts` turns on (`mip.heuristics.<name>.enabled`).
fn switched_heuristics(opts: &Options) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    if opts.fix_propagate {
        names.push("fix_propagate".to_owned());
    }
    names.extend(opts.pumps.iter().map(|p| p.variant.item().to_owned()));
    for (name, on) in [
        ("dive", opts.dive),
        ("sub_mip", opts.sub_mip),
        ("tempering", opts.tempering),
    ] {
        if on {
            names.push(name.to_owned());
        }
    }
    names
}

/// The built-in separators whose switches `opts` turns on (`mip.cuts.<name>.enabled`).
fn switched_separators(opts: &Options) -> Vec<String> {
    [
        ("cmir", opts.cmir_cuts),
        ("aggregation", opts.aggregation_cuts),
        ("gmi", opts.gmi_cuts),
        ("indicator", opts.indicator_cuts),
        ("clique", opts.clique_cuts),
        ("zero_half", opts.zero_half_cuts),
        ("implied_bound", opts.implied_bound_cuts),
    ]
    .into_iter()
    .filter(|&(_, on)| on)
    .map(|(name, _)| name.to_owned())
    .collect()
}

/// A search's components chosen by name: the library form of the `mip.*` strategies, for a caller that
/// selects them in code rather than with `--set` (the Python bindings).
///
/// A strategy left `None` (or empty, for the lists that default to nothing) keeps its default, as an
/// unset strategy does on the command line.
#[derive(Debug, Clone, Default)]
pub struct Components {
    /// `mip.branching.use`: the branching rule; `reliability` when `None`.
    pub brancher: Option<String>,
    /// The primal heuristics, which replace the default set; the switches of [`Options`]
    /// (`mip.heuristics.<name>.enabled` on the command line) when `None`.
    pub heuristics: Option<Vec<String>>,
    /// The root cut loop's separators, which replace the default set; the switches of [`Options`]
    /// (`mip.cuts.<name>.enabled` on the command line) when `None`.
    pub separators: Option<Vec<String>>,
    /// The lazy-constraint checks (`mip.lazy.<plugin>.<item>.enabled` on the command line).
    pub lazy: Vec<String>,
    /// `observers.use`: the search's observers.
    pub observers: Vec<String>,
    /// `controllers.use`: the search's controllers.
    pub controllers: Vec<String>,
    /// Component settings as `(component, key, value)`, the component named as one of the strategies
    /// above names it (or `reliability`, the default rule), the value as a settings file writes
    /// it.
    pub settings: Vec<(String, String, String)>,
}

/// Resolve `components` against `registry` into `opts`, the branching rule into
/// [`Options::brancher`] — the same checks `--set` gets: an unknown or ambiguous name, an
/// undeclared setting, a value that does not parse, and a setting of a component no strategy selects
/// are refused, naming what was wrong.
pub fn configure(
    registry: &mut Registry,
    components: &Components,
    opts: &mut Options,
) -> Result<(), String> {
    use crate::plugin::Kind;
    use einheit_plugin_sdk::mip::abi::{
        EH_KIND_MIP_BRANCHER, EH_KIND_MIP_HEURISTIC, EH_KIND_MIP_LAZY, EH_KIND_MIP_SEPARATOR,
    };

    let mut tree = Tree::default();
    if let Some(rule) = &components.brancher {
        tree.selections.insert(BRANCHING, vec![rule.clone()]);
    }
    // A list given here replaces the default set: einheit's own components' switches are turned
    // off first, so the list alone decides which run.
    if let Some(names) = &components.heuristics {
        opts.fix_propagate = false;
        opts.pumps.clear();
        opts.dive = false;
        opts.sub_mip = false;
        opts.tempering = false;
        tree.selections.insert(HEURISTICS, names.clone());
    }
    if let Some(names) = &components.separators {
        opts.cmir_cuts = false;
        opts.aggregation_cuts = false;
        opts.gmi_cuts = false;
        opts.indicator_cuts = false;
        opts.clique_cuts = false;
        opts.zero_half_cuts = false;
        opts.implied_bound_cuts = false;
        tree.selections.insert(SEPARATORS, names.clone());
    }
    for (strategy, names) in [
        (LAZY, &components.lazy),
        (OBSERVERS, &components.observers),
        (CONTROLLERS, &components.controllers),
    ] {
        if !names.is_empty() {
            tree.selections.insert(strategy, names.clone());
        }
    }
    // Each strategy with what it selects, defaults included, so a setting finds its component's strategy.
    let strategies: [(&'static str, Kind, Vec<String>); 6] = [
        (
            BRANCHING,
            Kind::Other(EH_KIND_MIP_BRANCHER),
            vec![
                components
                    .brancher
                    .clone()
                    .unwrap_or_else(|| DEFAULT_BRANCHING.to_owned()),
            ],
        ),
        (
            HEURISTICS,
            Kind::Other(EH_KIND_MIP_HEURISTIC),
            components
                .heuristics
                .clone()
                .unwrap_or_else(|| switched_heuristics(opts)),
        ),
        (
            SEPARATORS,
            Kind::Other(EH_KIND_MIP_SEPARATOR),
            components
                .separators
                .clone()
                .unwrap_or_else(|| switched_separators(opts)),
        ),
        (LAZY, Kind::Other(EH_KIND_MIP_LAZY), components.lazy.clone()),
        (OBSERVERS, Kind::Observer, components.observers.clone()),
        (
            CONTROLLERS,
            Kind::Controller,
            components.controllers.clone(),
        ),
    ];
    for (item, key, text) in &components.settings {
        let strategy = strategies
            .iter()
            .find(|(_, kind, names)| {
                let qualified = registry.resolve(*kind, item).ok();
                names.iter().any(|n| {
                    n == item
                        || qualified
                            .as_ref()
                            .is_some_and(|q| registry.resolve(*kind, n).ok().as_ref() == Some(q))
                })
            })
            .map(|(strategy, _, _)| *strategy)
            .ok_or_else(|| format!("settings are given for `{item}`, which no strategy selects"))?;
        // A rule's statistics table is the branching strategy's setting on the command line; the
        // library keeps naming it on the rule it selects.
        if strategy == BRANCHING && key == "table" {
            tree.branching_table = Some(text.clone());
            continue;
        }
        tree.settings.push(ItemSetting {
            strategy,
            item: item.clone(),
            key: key.clone(),
            text: text.clone(),
        });
    }
    let resolved = resolve(registry, &tree, opts)?;
    opts.brancher = Some(resolved.brancher);
    Ok(())
}

/// The branching rule a search uses when nothing names one: `reliability` with its default
/// settings, resolved as `einheit mip` resolves it when no flag or setting selects a rule
/// (ADR 0141, reliability branching is the default; ADR 0145, the CLI shares one pseudocost table
/// across the racers). [`solve`](crate::mip::solve) branches with it when
/// [`Options::brancher`] names none.
///
/// # Panics
/// Only when einheit's own registry does not hold its default rule, a defect of the build.
#[must_use]
pub fn default_brancher() -> BranchingRule {
    let mut opts = Options::default();
    configure(&mut plugin::registry(), &Components::default(), &mut opts)
        .expect("einheit's own default branching rule resolves");
    opts.brancher
        .expect("the settings resolution sets the branching rule")
}

/// One `mip.*` setting of the tree: its key, the names it accepts, its default and what it does.
/// What `einheit config` prints and the docs site's reference lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Key {
    /// The setting, `mip.branching.use`.
    pub key: String,
    /// For a strategy, the names the registry offers for it, einheit's own first; empty otherwise.
    pub names: Vec<String>,
    /// Whether the strategy takes a list of names rather than one.
    pub list: bool,
    /// The default, as a settings-file literal: `true`, `"reliability"`, `["fix_propagate", "pump_dp4"]`.
    pub default: String,
    /// One sentence on what it does.
    pub help: &'static str,
}

/// The `mip.*` settings, `cli.preview_notice` and then each strategy, with the names `registry` offers
/// for each strategy and the defaults [`Options::default`] implies.
#[must_use]
pub fn keys(registry: &Registry) -> Vec<Key> {
    use crate::plugin::Kind;
    use einheit_plugin_sdk::mip::abi::{
        EH_KIND_MIP_BRANCHER, EH_KIND_MIP_HEURISTIC, EH_KIND_MIP_LAZY, EH_KIND_MIP_SEPARATOR,
    };

    let offered = |kind: Kind, builtin: &[&str]| {
        let mut names: Vec<String> = builtin.iter().map(|n| (*n).to_owned()).collect();
        for n in registry.names(kind) {
            if !names.contains(&n) {
                names.push(n);
            }
        }
        names
    };
    let strategy = |strategy: &str, list: bool, names: Vec<String>, default: String, help| Key {
        key: format!("{strategy}.use"),
        names,
        list,
        default,
        help,
    };
    // Einheit's own names offered for a plugin's are removed: a plugin item has a dot in its name.
    let plugin_switch = |strategy: &str, names: Vec<String>, help| Key {
        key: format!("{strategy}.\"<plugin>.<item>\".{ENABLED}"),
        names: names.into_iter().filter(|n| n.contains('.')).collect(),
        list: true,
        default: "false".to_owned(),
        help,
    };
    vec![
        Key {
            key: PREVIEW_NOTICE.to_owned(),
            names: Vec::new(),
            list: false,
            default: "true".to_owned(),
            help: "Print the one-line preview notice on stderr before a MIP solve.",
        },
        strategy(
            BRANCHING,
            false,
            offered(Kind::Other(EH_KIND_MIP_BRANCHER), &[]),
            format!("\"{DEFAULT_BRANCHING}\""),
            "The branching rule.",
        ),
        plugin_switch(
            HEURISTICS,
            registry.names(Kind::Other(EH_KIND_MIP_HEURISTIC)),
            "A plugin's primal heuristic, turned on by its qualified name. einheit's own each have \
             an `enabled` setting under `mip.heuristics`.",
        ),
        plugin_switch(
            SEPARATORS,
            registry.names(Kind::Other(EH_KIND_MIP_SEPARATOR)),
            "A plugin's separator for the root cut loop, turned on by its qualified name. \
             einheit's own each have an `enabled` setting under `mip.cuts`.",
        ),
        plugin_switch(
            LAZY,
            registry.names(Kind::Other(EH_KIND_MIP_LAZY)),
            "A plugin's lazy-constraint check, turned on by its qualified name. Only plugins \
             provide them.",
        ),
    ]
}

/// The `mip.*` settings with their defaults, as commented TOML lines a settings file can hold:
/// `cli.preview_notice`, then each strategy's default selection beside the names `registry` offers
/// for it. Every line is a comment, so the text loads to exactly the defaults.
#[must_use]
pub fn render(registry: &Registry) -> String {
    render_with(registry, &Tree::default())
}

/// One TOML table of [`render_with`]'s output: its lines, and whether any of them is live.
struct Block {
    table: String,
    lines: Vec<String>,
    live: bool,
}

impl Block {
    fn new(table: &str) -> Self {
        Self {
            table: table.to_owned(),
            lines: Vec::new(),
            live: false,
        }
    }

    /// The help line, then `name = value` live when the run set it, commented with its default
    /// otherwise.
    fn setting(&mut self, help: &str, name: &str, default: &str, set: Option<String>) {
        self.lines.push(format!("# {help}"));
        match set {
            Some(value) => {
                self.lines.push(format!("{name} = {value}"));
                self.live = true;
            }
            None => self.lines.push(format!("# {name} = {default}")),
        }
    }
}

/// The block of the component table `strategy.item`, opened at the end of `blocks` unless an
/// earlier block already declared it. A plugin item's qualified name is quoted.
fn component_block<'b>(blocks: &'b mut Vec<Block>, strategy: &str, item: &str) -> &'b mut Block {
    let bare = item
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    let table = if bare {
        format!("{strategy}.{item}")
    } else {
        format!("{strategy}.{}", quote(item))
    };
    let at = match blocks.iter().position(|b| b.table == table) {
        Some(at) => at,
        None => {
            blocks.push(Block::new(&table));
            blocks.len() - 1
        }
    };
    &mut blocks[at]
}

/// A settings-file literal for a setting's text: a number or a boolean bare, anything else a
/// quoted string.
fn literal(text: &str) -> String {
    if text == "true" || text == "false" || text.parse::<f64>().is_ok() {
        text.to_owned()
    } else {
        quote(text)
    }
}

/// `text` as a TOML basic string.
fn quote(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}

/// [`render`], with every setting `tree` holds printed as a live line under a live table header
/// rather than commented with its default, so the output loads back to the run's settings:
/// `einheit config --config base.toml --set mip.workers=1 > run.toml`. A component's settings
/// follow in a table of their own, `[mip.branching.pseudocost]`.
pub(crate) fn render_with(registry: &Registry, tree: &Tree) -> String {
    use std::fmt::Write as _;

    // The last assignment of each setting wins, as when a run applies them in order.
    let mut set_values: BTreeMap<&str, &str> = BTreeMap::new();
    for (key, text) in &tree.values {
        set_values.insert(key, text);
    }
    let value_set = |key: &str| set_values.get(key).map(|t| literal(t));

    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n# The MIP search (`einheit model.mps` on a model with integer columns, or"
    );
    let _ = writeln!(
        out,
        "# `einheit mip`). A settings file may hold both engines' settings: `einheit lp` leaves"
    );
    let _ = writeln!(
        out,
        "# the [mip] table alone, and a MIP solve the [lp] table."
    );
    let values = value_keys();
    let mut printed: Vec<&str> = Vec::new();
    let mut blocks: Vec<Block> = Vec::new();
    for key in keys(registry) {
        if key.list {
            // A multi-select strategy's plugin items: what is on, and what could be.
            let strategy = key
                .key
                .split_once(".\"")
                .map_or(key.key.as_str(), |(s, _)| s);
            for name in tree.selected(strategy).unwrap_or_default() {
                let mut block = Block::new(&format!("{strategy}.{}", quote(name)));
                block.lines.push(format!("{ENABLED} = true"));
                block.live = true;
                blocks.push(block);
            }
            let mut block = Block::new(&format!("{strategy}.\"<plugin>.<item>\""));
            block.lines.push(format!("# {}", key.help));
            block.lines.push(if key.names.is_empty() {
                "# No plugin item is registered for this strategy.".to_owned()
            } else {
                format!("# Registered: {}", key.names.join(", "))
            });
            block.lines.push(format!("# {ENABLED} = false"));
            blocks.push(block);
            continue;
        }
        let Some(strategy) = key.key.strip_suffix(".use") else {
            let (table, name) = key.key.rsplit_once('.').unwrap_or(("", &key.key));
            let mut block = Block::new(table);
            let set = (key.key == PREVIEW_NOTICE)
                .then(|| tree.preview_notice.map(|b| b.to_string()))
                .flatten();
            block.setting(key.help, name, &key.default, set);
            // A TOML table is declared once, so the table's other settings follow here.
            let in_table = values
                .iter()
                .filter(|(key, ..)| key.rsplit_once('.').is_some_and(|(t, _)| t == table));
            for (key, default, help) in in_table {
                block.setting(help, &key[table.len() + 1..], default, value_set(key));
                printed.push(key);
            }
            blocks.push(block);
            continue;
        };
        let mut block = Block::new(strategy);
        if key.names.is_empty() {
            block
                .lines
                .push("# Nothing is registered for this strategy.".to_owned());
        } else {
            block
                .lines
                .push(format!("# One of: {}", key.names.join(", ")));
        }
        let set = tree.selected(strategy).map(|names| {
            let names: Vec<String> = names.iter().map(|n| quote(n)).collect();
            if key.list {
                format!("[{}]", names.join(", "))
            } else {
                names.join(", ")
            }
        });
        match set {
            Some(value) => {
                block.lines.push(format!("use = {value}"));
                block.live = true;
            }
            None => block.lines.push(format!("# use = {}", key.default)),
        }
        if strategy == BRANCHING {
            let set = tree.branching_table.as_deref().map(literal);
            block.live |= set.is_some();
            block.setting(TABLE_HELP, "table", "\"fleet\"", set);
        }
        blocks.push(block);
    }
    for (key, default, help) in values.iter().filter(|(key, ..)| !printed.contains(key)) {
        let (this, name) = key.rsplit_once('.').unwrap_or(("", key));
        if blocks.last().is_none_or(|b| b.table != this) {
            blocks.push(Block::new(this));
        }
        let block = blocks.last_mut().expect("pushed above");
        block.setting(help, name, default, value_set(key));
    }
    // The components' settings the run gave; the last assignment of a key wins.
    let mut given: BTreeMap<(&str, &str), BTreeMap<&str, &str>> = BTreeMap::new();
    for s in &tree.settings {
        given
            .entry((s.strategy, s.item.as_str()))
            .or_default()
            .insert(s.key.as_str(), s.text.as_str());
    }
    // Each component's settings sit in the table `strategy.item`. The selected branching rule's
    // every setting is printed, live when the run gave it and commented with its default
    // otherwise; its statistics table is `mip.branching.table`, printed above. A table an
    // option's setting already opened (`[mip.branching.reliability]`) takes them, since TOML
    // declares a table once.
    let strategies = keys(registry);
    for key in strategies.iter().filter(|k| !k.list) {
        let Some(strategy) = key.key.strip_suffix(".use") else {
            continue;
        };
        let item = tree
            .selected(strategy)
            .and_then(|names| names.first().cloned())
            .unwrap_or_else(|| key.default.trim_matches('"').to_owned());
        let mut set = given
            .keys()
            .copied()
            .find(|&(s, i)| s == strategy && i == item)
            .and_then(|k| given.remove(&k))
            .unwrap_or_default();
        let block = component_block(&mut blocks, strategy, &item);
        for spec in registry.settings(&item).iter().filter(|s| s.key != "table") {
            let value = set.remove(spec.key.as_str()).map(literal);
            block.setting(&spec.help, &spec.key, &spec.default.to_toml(), value);
        }
        // A key the rule does not declare stays in the file, for the run to refuse by name.
        for (key, text) in set {
            block.lines.push(format!("{key} = {}", literal(text)));
            block.live = true;
        }
    }
    for ((strategy, item), settings) in given {
        let block = component_block(&mut blocks, strategy, item);
        for (key, text) in settings {
            block.lines.push(format!("{key} = {}", literal(text)));
        }
        block.live = true;
    }
    for block in blocks {
        let mark = if block.live { "" } else { "# " };
        let _ = writeln!(out, "\n{mark}[{}]", block.table);
        for line in block.lines {
            let _ = writeln!(out, "{line}");
        }
    }
    out
}

/// The settings that hold an option's value ([`Flag::key`](crate::mip::cli::flags::Flag::key)),
/// sorted by key so each table's settings sit together: the key, its default as a settings-file
/// literal, and the option's help.
#[must_use]
pub fn value_keys() -> Vec<(&'static str, String, &'static str)> {
    let opts = Options::default();
    let mut keys: Vec<_> = crate::mip::cli::flags::FLAGS
        .iter()
        .filter_map(|flag| {
            let key = flag.key?;
            let text = flag.default.map_or_else(String::new, |d| d(&opts));
            let on_off = matches!(
                flag.value,
                crate::mip::cli::flags::Value::Choice(w) | crate::mip::cli::flags::Value::Optional(w)
                    if w.contains(&"on") && w.contains(&"off")
            );
            let literal = match text.as_str() {
                "on" if on_off => "true".to_owned(),
                "off" if on_off => "false".to_owned(),
                t if t.parse::<f64>().is_ok() => t.to_owned(),
                t => format!("\"{t}\""),
            };
            Some((key, literal, flag.help))
        })
        .collect();
    // By table, then by name, so a table's settings are not split by a subtable's
    // (`mip.search.node_lp` sorts between `mip.lp.node.handle` and its other keys).
    keys.sort_by_key(|(key, ..)| key.rsplit_once('.').unwrap_or(("", key)));
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_split_into_slots_components_and_settings() {
        let mut t = Tree::default();
        t.set_text("mip.branching.use=pseudocost").unwrap();
        t.set_text("mip.cuts.acme.cover.enabled=true").unwrap();
        t.set_text("mip.cuts.acme.other.enabled=true").unwrap();
        t.set_text("mip.cuts.acme.other.enabled=false").unwrap();
        t.set_text("mip.branching.pseudocost.chain=true").unwrap();
        t.set_text("mip.lazy.tsp.subtours.depth=3").unwrap();
        t.set_text("plugins.path=a.dylib,b.dylib").unwrap();
        assert_eq!(t.selected(BRANCHING), Some(&["pseudocost".to_owned()][..]));
        // A plugin item is on by its own switch, and the later setting of a switch wins.
        assert_eq!(t.selected(SEPARATORS), Some(&["acme.cover".to_owned()][..]));
        // A multi-select strategy's list is gone.
        assert!(
            t.set_text("mip.heuristics.use=pump")
                .unwrap_err()
                .contains("each component has its own switch")
        );
        // einheit's own components are switched by the option table's settings.
        assert!(
            t.set_text("mip.heuristics.nope.enabled=true")
                .unwrap_err()
                .contains("is not one of einheit's own components")
        );
        assert_eq!(t.settings[0].item, "pseudocost");
        assert_eq!(
            (t.settings[1].strategy, t.settings[1].item.as_str()),
            (LAZY, "tsp.subtours")
        );
        assert_eq!(t.plugin_paths, ["a.dylib", "b.dylib"]);
        assert!(
            t.set_text("mip.nodes.use=x")
                .unwrap_err()
                .contains("unknown setting")
        );
        assert!(t.set_text("no-equals").is_err());
    }

    /// A key the tree replaced is refused with the key it is now, and the table is sorted so the
    /// lookup finds every one.
    #[test]
    fn a_replaced_key_names_its_new_key() {
        assert!(
            RENAMED.windows(2).all(|w| w[0].0 < w[1].0),
            "RENAMED is not sorted"
        );
        let mut t = Tree::default();
        let why = t.set_text("mip.dive=true").unwrap_err();
        assert!(
            why.contains("is now `mip.heuristics.dive.enabled`"),
            "{why}"
        );
        let why = t.set_text("mip.pump.enabled=false").unwrap_err();
        assert!(
            why.contains("is now `mip.heuristics.pump_dp4.enabled`"),
            "{why}"
        );
        let why = t.set_text("mip.cuts.separators.use=gmi").unwrap_err();
        assert!(why.contains("is now `mip.cuts.<name>.enabled`"), "{why}");
        for (old, _, _) in RENAMED {
            assert!(
                crate::mip::cli::flags::by_key(old).is_none(),
                "{old} is still a setting"
            );
        }
    }

    #[test]
    fn a_toml_file_and_set_give_the_same_tree() {
        let mut file = Tree::default();
        file.read_toml(
            "[mip.lazy.\"tsp.subtours\"]\nenabled = true\ndepth = 3\n\
             [mip.branching]\nuse = \"most-fractional\"\n",
        )
        .unwrap();
        let mut set = Tree::default();
        set.set_text("mip.branching.use=most-fractional").unwrap();
        set.set_text("mip.lazy.tsp.subtours.enabled=true").unwrap();
        set.set_text("mip.lazy.tsp.subtours.depth=3").unwrap();
        assert_eq!(file.selections, set.selections);
        assert_eq!(file.settings, set.settings);
        // A refused file records nothing.
        let mut t = Tree::default();
        assert!(t.read_toml("[mip.branching]\nuse = [\"a\"]\n").is_err());
        assert_eq!(t, Tree::default());
    }

    /// A file may state its schema version at its top level; the MIP reader takes it off before
    /// reading the settings, and refuses a version newer than this build reads.
    #[test]
    fn a_file_states_its_config_version() {
        use crate::config_version::{CURRENT, KEY};
        let body = "[mip.branching]\nuse = \"most-fractional\"\n";
        let mut plain = Tree::default();
        plain.read_toml(body).unwrap();
        let mut versioned = Tree::default();
        versioned
            .read_toml(&format!("{KEY} = {CURRENT}\n{body}"))
            .unwrap();
        assert_eq!(versioned, plain);
        let mut newer = Tree::default();
        let why = newer
            .read_toml(&format!("{KEY} = {}\n{body}", CURRENT + 1))
            .unwrap_err();
        assert!(why.contains("newer than this einheit reads"), "{why}");
        assert_eq!(newer, Tree::default());
    }

    /// A setting that holds an option's value is recorded by its key, in order, from a file and
    /// from `--set` alike; a file's `[lp]` table is `einheit lp`'s, and an `lp.*` `--set` is
    /// refused.
    #[test]
    fn option_values_are_recorded_in_order_and_the_lp_table_is_left_alone() {
        let mut file = Tree::default();
        file.read_toml(
            "[lp.simplex.presolve]\nmode = \"off\"\n[mip]\nworkers = 2\n\
             [mip.cuts.root]\nenabled = false\nrounds = 7\n",
        )
        .unwrap();
        let mut set = Tree::default();
        for s in [
            "mip.workers=2",
            "mip.cuts.root.enabled=false",
            "mip.cuts.root.rounds=7",
        ] {
            set.set_text(s).unwrap();
        }
        assert_eq!(
            set.values,
            [
                ("mip.workers", "2".to_owned()),
                ("mip.cuts.root.enabled", "false".to_owned()),
                ("mip.cuts.root.rounds", "7".to_owned()),
            ]
        );
        let sorted = |v: &[(&'static str, String)]| {
            let mut v = v.to_vec();
            v.sort();
            v
        };
        assert_eq!(sorted(&file.values), sorted(&set.values));
        let err = set.set_text("lp.simplex.presolve.mode=off").unwrap_err();
        assert!(err.contains("does not read the `lp.*`"), "{err}");
        let err = set.read_toml("[mip]\nracers = [\"2\"]\n").unwrap_err();
        assert!(err.contains("one value"), "{err}");
    }

    /// `einheit config`'s MIP text, uncommented, is a settings file that loads to the defaults.
    #[test]
    fn the_printed_mip_settings_load_to_the_defaults() {
        let text = render(&plugin::registry());
        let live: String = text
            .lines()
            .filter_map(|l| l.strip_prefix("# "))
            .filter(|l| l.starts_with('[') || l.contains(" = "))
            .map(|l| format!("{l}\n"))
            .collect();
        let mut tree = Tree::default();
        tree.read_toml(&live)
            .unwrap_or_else(|e| panic!("{e}:\n{live}"));
        assert_eq!(tree.values.len(), value_keys().len(), "{live}");
        let mut parsed = crate::mip::cli::flags::Parsed {
            tree,
            ..Default::default()
        };
        parsed.apply_settings().unwrap();
        let mut registry = plugin::registry();
        resolve(&mut registry, &parsed.tree, &mut parsed.opts).unwrap();
        let defaults = Options::default();
        for flag in crate::mip::cli::flags::FLAGS
            .iter()
            .filter(|f| f.key.is_some())
        {
            for field in flag.fields {
                assert_eq!(
                    (field.value)(&parsed.opts),
                    (field.value)(&defaults),
                    "`{}` moved",
                    field.path
                );
            }
        }
    }

    /// The selected branching rule's own settings are printed with their defaults, in the table
    /// its option settings share.
    #[test]
    fn the_printed_settings_hold_the_branching_rules_own_settings() {
        let text = render(&plugin::registry());
        let table = text
            .split("\n# [mip.branching.reliability]\n")
            .nth(1)
            .unwrap_or_else(|| panic!("no reliability table:\n{text}"));
        let table = table.split("\n\n").next().unwrap_or_default();
        for line in [
            "# parallel_root = false",
            "# sb_budget = \"off\"",
            "# sb_allowance = \"0.5\"",
            "# sb_allowance_free = 100000",
            "# chain = false",
            "# cutoff_history = true",
        ] {
            assert!(table.contains(line), "`{line}` missing:\n{table}");
        }
        assert_eq!(
            text.matches("[mip.branching.reliability]").count(),
            1,
            "{text}"
        );
    }

    /// A run that sets an option under `[mip.branching.reliability]` and one of the rule's own
    /// settings prints them in one table, so the file loads back.
    #[test]
    fn an_option_and_a_rule_setting_print_in_one_table_that_loads_back() {
        let mut tree = Tree::default();
        tree.set_text("mip.branching.reliability.parallel_root=true")
            .unwrap();
        tree.set_text("mip.branching.reliability.sb_budget=0.5")
            .unwrap();
        let text = render_with(&plugin::registry(), &tree);
        let live: String = text
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| format!("{l}\n"))
            .collect();
        let mut back = Tree::default();
        back.read_toml(&live)
            .unwrap_or_else(|e| panic!("{e}:\n{live}"));
        assert_eq!(back.values, tree.values);
        assert_eq!(back.settings, tree.settings);
    }

    #[test]
    fn an_unknown_name_is_refused_with_what_is_registered() {
        let mut registry = plugin::registry();
        let mut tree = Tree::default();
        tree.set_text("mip.branching.use=nope").unwrap();
        let err = resolve(&mut registry, &tree, &mut Options::default())
            .err()
            .unwrap();
        assert!(err.contains("`mip.branching.use`"), "{err}");
        assert!(
            err.contains("most-fractional, pseudocost, reliability"),
            "{err}"
        );
        let mut tree = Tree::default();
        tree.set_text("mip.lazy.acme.nope.enabled=true").unwrap();
        let err = resolve(&mut registry, &tree, &mut Options::default())
            .err()
            .unwrap();
        assert!(err.contains("`mip.lazy`"), "{err}");
    }

    #[test]
    fn a_setting_of_an_unselected_component_is_refused() {
        let mut registry = plugin::registry();
        let mut tree = Tree::default();
        tree.set_text("mip.branching.pseudocost.sb_budget=1")
            .unwrap();
        let err = resolve(&mut registry, &tree, &mut Options::default())
            .err()
            .unwrap();
        assert!(err.contains("does not select"), "{err}");
        assert!(err.contains("`reliability`"), "{err}");
        // A heuristic's settings are refused while its switch is off.
        let mut tree = Tree::default();
        tree.set_text("mip.heuristics.pump.rounds=3").unwrap();
        let err = resolve(&mut registry, &tree, &mut Options::default())
            .err()
            .unwrap();
        assert!(err.contains("does not select"), "{err}");
    }

    /// The library names a rule's statistics table on the rule, as it always has; it reaches the
    /// strategy's `mip.branching.table`.
    #[test]
    fn the_library_names_the_table_on_its_rule() {
        let mut registry = plugin::registry();
        let mut opts = Options::default();
        let components = Components {
            brancher: Some("pseudocost".to_owned()),
            settings: vec![(
                "pseudocost".to_owned(),
                "table".to_owned(),
                "racer".to_owned(),
            )],
            ..Components::default()
        };
        configure(&mut registry, &components, &mut opts).unwrap();
        assert!(opts.brancher.is_some());
    }

    /// `mip.branching.table` is read by the selected rule when it keeps statistics, and refused
    /// beside one that keeps none; the rule's own `table` is the strategy's now.
    #[test]
    fn the_statistics_table_is_the_strategy_setting() {
        let mut registry = plugin::registry();
        let mut tree = Tree::default();
        tree.set_text("mip.branching.use=pseudocost").unwrap();
        tree.set_text("mip.branching.table=racer").unwrap();
        let resolved = resolve(&mut registry, &tree, &mut Options::default()).unwrap();
        assert_eq!(resolved.table, "racer");
        let mut tree = Tree::default();
        tree.set_text("mip.branching.use=most-fractional").unwrap();
        tree.set_text("mip.branching.table=racer").unwrap();
        let err = resolve(&mut registry, &tree, &mut Options::default())
            .err()
            .unwrap();
        assert!(err.contains("keeps a statistics table"), "{err}");
        let mut tree = Tree::default();
        tree.set_text("mip.branching.reliability.table=racer")
            .unwrap();
        let err = resolve(&mut registry, &tree, &mut Options::default())
            .err()
            .unwrap();
        assert!(err.contains("is now `mip.branching.table`"), "{err}");
    }

    #[test]
    fn several_pumps_run_each_with_its_own_settings() {
        let mut registry = plugin::registry();
        let mut tree = Tree::default();
        tree.set_text("mip.heuristics.pump_dp4.rounding=propagate")
            .unwrap();
        tree.set_text("mip.heuristics.pump.rounds=7").unwrap();
        // The switches are the option table's (`mip.heuristics.pump.enabled`, ...), applied to the
        // options before the strategies resolve.
        let mut opts = Options::default();
        opts.pumps
            .push(fp::PumpConfig::of(fp::PumpVariant::Classic));
        opts.tempering = true;
        resolve(&mut registry, &tree, &mut opts).unwrap();
        assert_eq!(
            opts.pumps,
            vec![
                fp::PumpConfig {
                    rounding: fp::PumpRounding::Propagate,
                    ..fp::PumpConfig::of(fp::PumpVariant::Dp4)
                },
                fp::PumpConfig {
                    rounds: 7,
                    ..fp::PumpConfig::default()
                },
            ]
        );
        // The classic pump propagates by default; the others round to nearest.
        assert_eq!(opts.pumps[1].rounding, fp::PumpRounding::Propagate);
        assert!(opts.tempering && opts.fix_propagate && !opts.dive);
        let mut tree = Tree::default();
        tree.set_text("mip.heuristics.tempering.temperature=0.5")
            .unwrap();
        let mut opts = Options {
            tempering: true,
            pumps: Vec::new(),
            ..Options::default()
        };
        resolve(&mut registry, &tree, &mut opts).unwrap();
        assert_eq!(opts.tempering_params.temperature, 0.5);
        assert!(opts.pumps.is_empty());
        let mut tree = Tree::default();
        // A heuristic on by default, so the refusal is about the key, not the selection.
        tree.set_text("mip.heuristics.pump_dp4.speed=3").unwrap();
        let err = resolve(&mut registry, &tree, &mut Options::default())
            .err()
            .unwrap();
        assert!(err.contains("`rounding` and `rounds`"), "{err}");
    }

    #[test]
    fn the_default_tree_is_the_default_search() {
        let mut registry = plugin::registry();
        let mut opts = Options::default();
        let r = resolve(&mut registry, &Tree::default(), &mut opts).unwrap();
        let d = Options::default();
        assert_eq!(r.brancher.name(), DEFAULT_BRANCHING);
        assert_eq!(r.sb_budget, "off", "no budget is set");
        assert_eq!(r.sb_allowance, "0.5", "the allowance is the rule's default");
        assert_eq!(
            (
                opts.fix_propagate,
                opts.pumps.clone(),
                opts.dive,
                opts.sub_mip,
                opts.tempering
            ),
            (
                d.fix_propagate,
                d.pumps.clone(),
                d.dive,
                d.sub_mip,
                d.tempering
            )
        );
        assert_eq!(
            (
                opts.cmir_cuts,
                opts.aggregation_cuts,
                opts.gmi_cuts,
                opts.indicator_cuts,
                opts.clique_cuts,
                opts.zero_half_cuts
            ),
            (
                d.cmir_cuts,
                d.aggregation_cuts,
                d.gmi_cuts,
                d.indicator_cuts,
                d.clique_cuts,
                d.zero_half_cuts
            )
        );
        assert!(opts.heuristics.is_empty() && opts.separators.is_empty() && opts.lazy.is_empty());
    }
}
