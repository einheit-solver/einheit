//! Solver settings from a TOML file (`--config`) and one at a time (`--set section.key=value`).
//!
//! Settings form a tree of strategies and components. The strategy `lp.use` selects the component that
//! solves the LP, the built-in `simplex` by default, and the settings of the selected component
//! sit under its name. The built-in simplex's own choices are strategies too: `lp.simplex.method.use`
//! selects the dual or primal simplex, whose settings sit under `lp.simplex.method.dual` and
//! `lp.simplex.method.primal`; `lp.simplex.method.dual.pricing.use` selects the dual pricing rule,
//! with the steepest-edge settings under `lp.simplex.method.dual.pricing.steepest`.
//!
//! Every setting of the built-in simplex is an entry of the option table in [`super::flags`],
//! keyed by its path. A config file uses the path's parts as TOML tables:
//!
//! ```toml
//! [lp.simplex.presolve]
//! mode = "off"
//!
//! [lp.simplex.method.dual.pricing]
//! use = "devex"
//!
//! [lp.simplex.method.dual.ratio_test]
//! long_step = false
//! ```
//!
//! A setting of a component its strategy does not select is refused when the strategy is set (see
//! [`check_components`]), and a key the tree replaced is refused with its new key named
//! ([`super::renamed`]).
//!
//! A file, a `--set`, and (while they exist) the algorithm flags all apply a setting through the
//! same table entry, so the three cannot disagree. Within one file the settings apply in table
//! order, which puts a setting that configures several others (`lp.simplex.method.dual.slipstream.mode = "by_size"`)
//! before the specific ones beside it, so the specific one wins.
//!
//! A key the table does not know, a value a setting does not accept, and `false` for a setting
//! that can only be switched on are all refused with the key named. A refused file is never
//! partly applied: the run stops.
//!
//! `plugins.path` lists plugin libraries, or directories of them, to load. Three strategies select parts
//! by name from the plugin registry — `lp.use`, `observers.use` and `controllers.use` — and a
//! plugin item's setting is `<strategy>.<plugin>.<item>.<key>`, under the strategy the item fills. These
//! are recorded here and checked against the registry before the model is read
//! ([`super::plugins`]).

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use super::flags::{FLAGS, Flag, Settings, Shape};

/// A setting's value as a file or `--set` gives it, before the setting interprets it.
pub(crate) enum Value {
    Bool(bool),
    Text(String),
    /// A TOML array of strings; only the selection lists take one.
    List(Vec<String>),
}

/// The keys that select parts from the plugin registry: the strategies of the configuration tree.
pub(crate) const BACKEND_KEY: &str = "lp.use";
pub(crate) const OBSERVERS_KEY: &str = "observers.use";
pub(crate) const CONTROLLERS_KEY: &str = "controllers.use";
/// The plugin libraries, or directories of them, a run loads.
pub(crate) const PATH_KEY: &str = "plugins.path";

/// Installed plugins a run never loads from the user plugin folder.
pub(crate) const DISABLE_KEY: &str = "plugins.disable";

/// Whether a run reads the user plugin folder.
pub(crate) const DISCOVER_KEY: &str = "plugins.discover";

/// The top-level tables of a config file or the project file that only a MIP solve reads, which
/// `einheit lp` leaves to it: the search's and the MIP command line's (the preview notice).
const MIP_TABLES: [&str; 2] = ["mip", "cli"];

/// Where the built-in simplex's settings sit: the settings of the component `simplex` selected in
/// the strategy `lp`. No plugin may be named `simplex`, so no plugin item's settings sit here.
pub(crate) const BUILTIN_PREFIX: &str = "lp.simplex.";

/// The value of `lp.use` that runs the built-in interior-point method.
pub(crate) const IPM_BACKEND: &str = "ipm";

/// The built-in interior-point method's settings sit under this prefix, beside the simplex's.
pub(crate) const BUILTIN_IPM_PREFIX: &str = "lp.ipm.";

/// Whether `key` is a built-in solver setting rather than a plugin item's.
pub(crate) fn is_builtin_key(key: &str) -> bool {
    key.starts_with(BUILTIN_PREFIX) || key.starts_with(BUILTIN_IPM_PREFIX)
}

/// The strategies whose plugin items take settings under them, `<strategy>.<plugin>.<item>.<key>`.
pub(crate) const ITEM_STRATEGIES: [&str; 3] = ["lp", "observers", "controllers"];

/// The built-in dual simplex's pricer strategy. Its `use` names one of the dual simplex's own pricers
/// or a plugin's (`<plugin>.<item>`), whose settings sit at `<strategy>.<plugin>.<item>.<key>`.
pub(crate) const PRICER_STRATEGY: &str = "lp.simplex.method.dual.pricing";

/// The built-in primal simplex's entering-variable strategy: its `use` names one of the primal
/// simplex's own pricers or a plugin's.
pub(crate) const PRIMAL_PRICER_STRATEGY: &str = "lp.simplex.method.primal.pricing";

/// The built-in primal simplex's ratio test strategy: its `use` names one of the primal simplex's
/// own ratio tests or a plugin's.
pub(crate) const RATIO_TEST_STRATEGY: &str = "lp.simplex.method.primal.ratio_test";

/// The built-in simplex's strategies whose `use` may name a plugin's item.
const SIMPLEX_STRATEGIES: [&str; 3] =
    [PRICER_STRATEGY, PRIMAL_PRICER_STRATEGY, RATIO_TEST_STRATEGY];

/// The strategy `key` sets a plugin item's setting of, `<strategy>.<plugin>.<item>.<key>`, among
/// [`SIMPLEX_STRATEGIES`]. The simplex's own components' settings have one segment fewer.
fn simplex_plugin_key(key: &str) -> Option<&'static str> {
    SIMPLEX_STRATEGIES.into_iter().find(|strategy| {
        key.strip_prefix(strategy)
            .and_then(|r| r.strip_prefix('.'))
            .is_some_and(|r| r.split('.').count() == 3)
    })
}

/// Whether `key` is a setting of a plugin's item in one of [`SIMPLEX_STRATEGIES`].
fn is_pricer_plugin_key(key: &str) -> bool {
    simplex_plugin_key(key).is_some()
}

/// The slot in `s` that holds the plugin item `strategy`'s `use` names.
fn simplex_selection<'a>(s: &'a mut Settings, strategy: &str) -> &'a mut Option<String> {
    match strategy {
        PRIMAL_PRICER_STRATEGY => &mut s.primal_pricer,
        RATIO_TEST_STRATEGY => &mut s.ratio_test,
        _ => &mut s.dual_pricer,
    }
}

/// What a key the tree replaced is now called, for the refusal that names it.
fn replaced(key: &str) -> Option<String> {
    if let Some(new) = super::renamed::renamed(key) {
        return Some(format!("`{key}` is now `{new}`"));
    }
    if let Some((new, how)) = super::renamed::reshaped(key) {
        return Some(format!("`{key}` is now `{new}`: {how}"));
    }
    Some(match key {
        "lp.backend" => format!("`{key}` is now `{BACKEND_KEY}`"),
        "observers.enabled" => format!("`{key}` is now `{OBSERVERS_KEY}`"),
        "controllers.enabled" => format!("`{key}` is now `{CONTROLLERS_KEY}`"),
        _ => {
            let rest = key.strip_prefix("plugins.")?;
            let (plugin, setting) = rest.split_once('.')?;
            format!(
                "`{key}`: a setting belongs to a plugin item, under the strategy the item fills: \
                 `lp.{plugin}.<item>.{setting}`, `observers.{plugin}.<item>.{setting}` or \
                 `controllers.{plugin}.<item>.{setting}`"
            )
        }
    })
}

/// Record a selection or plugin setting; `None` when `key` is neither, so the caller looks it up
/// in the option table.
fn apply_plugin_key(s: &mut Settings, key: &str, value: Value) -> Option<Result<(), String>> {
    let single = |value: Value| match value {
        Value::Bool(b) => Ok(b.to_string()),
        Value::Text(t) => Ok(t),
        Value::List(_) => Err("wants a single value".to_string()),
    };
    let list = |value: Value| match value {
        Value::List(names) => Ok(names),
        Value::Text(t) => Ok(t
            .split(',')
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .map(str::to_string)
            .collect()),
        Value::Bool(_) => Err("wants a list of names".to_string()),
    };
    if key == PATH_KEY {
        return Some(list(value).map(|paths| s.plugin_paths = paths));
    }
    if key == DISABLE_KEY {
        return Some(list(value).map(|names| s.plugin_disable = names));
    }
    if key == DISCOVER_KEY {
        return Some(match value {
            Value::Bool(b) => {
                s.plugin_discover = b;
                Ok(())
            }
            Value::Text(t) if t == "true" || t == "false" => {
                s.plugin_discover = t == "true";
                Ok(())
            }
            _ => Err("wants true or false".to_string()),
        });
    }
    if let Some(why) = replaced(key) {
        return Some(Err(why));
    }
    // The simplex's strategies: a plugin's item by its qualified name, and that item's settings.
    // One of the simplex's own is the option table's to set.
    if let Some(strategy) = SIMPLEX_STRATEGIES
        .into_iter()
        .find(|strategy| key.strip_suffix(".use") == Some(*strategy))
    {
        let name = match &value {
            Value::Text(t) => t.clone(),
            _ => return None,
        };
        if name.contains('.') {
            *simplex_selection(s, strategy) = Some(name);
            if strategy == PRICER_STRATEGY {
                // Naming the pricer is the decision the `compound` route would take.
                s.edge_weight_explicit = true;
            }
            return Some(Ok(()));
        }
        *simplex_selection(s, strategy) = None;
        return None;
    }
    if let Some(strategy) = simplex_plugin_key(key) {
        let rest = &key[strategy.len() + 1..];
        let segments: Vec<&str> = rest.split('.').collect();
        return Some(single(value).map(|text| {
            s.plugin_values.push(super::flags::PluginValue {
                strategy: strategy.to_string(),
                item: format!("{}.{}", segments[0], segments[1]),
                key: segments[2].to_string(),
                text,
            });
        }));
    }
    // The built-in solver's settings, known or not, are the option table's to judge.
    if is_builtin_key(key) {
        return None;
    }
    // `<strategy>.<plugin>.<item>.<key>`: a plugin item's setting. Plugin, item and setting names
    // hold no dot, so the four segments are unambiguous, quoted (`lp."acme.fast".depth`) or not.
    let segments: Vec<&str> = key.split('.').collect();
    if let [strategy, plugin, item, setting] = segments.as_slice()
        && ITEM_STRATEGIES.contains(strategy)
    {
        return Some(single(value).map(|text| {
            s.plugin_values.push(super::flags::PluginValue {
                strategy: (*strategy).to_string(),
                item: format!("{plugin}.{item}"),
                key: (*setting).to_string(),
                text,
            });
        }));
    }
    Some(match key {
        // The interior-point method is built in beside the simplex: `lp.use = "ipm"` runs it.
        BACKEND_KEY => single(value).map(|name| {
            s.ipm = name == IPM_BACKEND;
            s.backend = (!s.ipm).then_some(name);
        }),
        OBSERVERS_KEY => list(value).map(|names| s.observers = names),
        CONTROLLERS_KEY => list(value).map(|names| s.controllers = names),
        _ => return None,
    })
}

/// The table entry a key names.
pub(crate) fn entry(key: &str) -> Option<&'static Flag> {
    FLAGS.iter().find(|f| f.key == Some(key))
}

/// "unknown setting `x`", with the closest known key when one is near.
/// The candidates are the tree's keys and the flat keys it replaced, so a misspelt flat key (from
/// an old script) is answered with the tree key of the flat key it is closest to.
fn unknown(key: &str) -> String {
    if key.starts_with("mip.") || key.starts_with("cli.") {
        return format!(
            "`{key}` is a setting of the MIP search, which `einheit lp` does not read; a config \
             file's `[mip]` and `[cli]` tables are left to `einheit mip`"
        );
    }
    let current = FLAGS
        .iter()
        .filter_map(|f| f.key)
        .map(|k| (edit_distance(key, k), k));
    let flat = super::renamed::RENAMED
        .iter()
        .map(|(old, new)| (edit_distance(key, old), *new));
    let closest = current.chain(flat).min();
    match closest {
        Some((d, k)) if d <= key.len().max(4) / 3 => {
            format!("unknown setting `{key}` (did you mean `{k}`?)")
        }
        _ => format!("unknown setting `{key}`; `einheit config` lists every setting"),
    }
}

/// Levenshtein distance, for the "did you mean" hint.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cur = row[j + 1];
            row[j + 1] = if ca == cb {
                prev
            } else {
                1 + prev.min(cur).min(row[j])
            };
            prev = cur;
        }
    }
    row[b.len()]
}

fn parse_bool(text: &str) -> Option<bool> {
    match text.to_ascii_lowercase().as_str() {
        "true" | "on" => Some(true),
        "false" | "off" => Some(false),
        _ => None,
    }
}

/// Apply one setting. The error says what the setting wants; the caller adds where it came from.
pub(crate) fn apply(s: &mut Settings, flag: &'static Flag, value: Value) -> Result<(), String> {
    match flag.shape {
        Shape::Switch(on) => {
            let on_off = match value {
                Value::Bool(b) => b,
                Value::Text(t) => parse_bool(&t).ok_or("wants true or false")?,
                Value::List(_) => return Err("wants true or false".to_string()),
            };
            if on_off {
                on(s);
            } else if let Some(off) = flag.negate {
                off(s);
            } else {
                // A switch without an off form is one whose "off" is the absence of the switch:
                // turning it off would silently do nothing, which is worse than refusing.
                return Err("can only be set to true; leave it out to keep the default".to_string());
            }
            Ok(())
        }
        Shape::Value { choices, set, .. } => {
            let on_off = choices.iter().any(|c| c[0] == "on");
            // `--set lp.simplex.presolve.mode=false` means what the file's `mode = false` means. Only the two
            // TOML booleans: `yes` stays a value the setting refuses.
            let value = match value {
                Value::Text(t) if on_off && matches!(t.as_str(), "true" | "false") => {
                    Value::Bool(t == "true")
                }
                v => v,
            };
            let text = match value {
                Value::List(_) => return Err("wants a single value".to_string()),
                Value::Text(t) => t,
                Value::Bool(b) => {
                    if on_off {
                        (if b { "on" } else { "off" }).to_string()
                    } else if !b && flag.negate.is_some() {
                        "off".to_string()
                    } else {
                        return Err("wants a value, not true or false".to_string());
                    }
                }
            };
            // A value setting with an off form (`route_shift_share`) takes `off` for it.
            if let Some(off) = flag.negate
                && parse_bool(&text) == Some(false)
            {
                off(s);
                return Ok(());
            }
            if choices.is_empty() {
                return set(s, &text);
            }
            let lower = text.to_ascii_lowercase();
            if choices.iter().flat_map(|c| c.iter()).any(|c| *c == lower) {
                set(s, &lower)
            } else {
                let names: Vec<&str> = choices.iter().map(|c| c[0]).collect();
                Err(format!("wants one of: {}", names.join(", ")))
            }
        }
    }
}

/// Apply a `--set key=value`.
pub(crate) fn apply_set(
    s: &mut Settings,
    assignment: &str,
    applied: &mut Vec<&'static str>,
) -> Result<(), String> {
    let Some((key, value)) = assignment.split_once('=') else {
        return Err(format!(
            "`{assignment}` is not `section.key=value`; `einheit config` lists every setting"
        ));
    };
    let key = key.trim();
    let value = value.trim();
    let value = value
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .unwrap_or(value);
    if let Some(result) = apply_plugin_key(s, key, Value::Text(value.to_string())) {
        return result;
    }
    let flag = entry(key).ok_or_else(|| unknown(key))?;
    apply(s, flag, Value::Text(value.to_string()))?;
    applied.push(flag.key.unwrap_or_default());
    Ok(())
}

/// Flatten a parsed file into `dotted.key → value`, refusing anything that is not a setting.
fn flatten(
    table: &toml::Table,
    prefix: &str,
    out: &mut BTreeMap<String, Value>,
) -> Result<(), String> {
    for (name, value) in table {
        let key = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        let v = match value {
            toml::Value::Table(t) => {
                flatten(t, &key, out)?;
                continue;
            }
            toml::Value::Boolean(b) => Value::Bool(*b),
            toml::Value::String(t) => Value::Text(t.clone()),
            toml::Value::Integer(i) => Value::Text(i.to_string()),
            toml::Value::Float(f) => Value::Text(format!("{f:?}")),
            toml::Value::Array(items)
                if [
                    OBSERVERS_KEY,
                    CONTROLLERS_KEY,
                    PATH_KEY,
                    DISABLE_KEY,
                    "observers.enabled",
                    "controllers.enabled",
                ]
                .contains(&key.as_str()) =>
            {
                let names: Option<Vec<String>> = items
                    .iter()
                    .map(|i| i.as_str().map(str::to_string))
                    .collect();
                Value::List(names.ok_or_else(|| format!("`{key}` wants a list of strings"))?)
            }
            toml::Value::Array(_) | toml::Value::Datetime(_) => {
                return Err(format!("`{key}` wants a single value"));
            }
        };
        out.insert(key, v);
    }
    Ok(())
}

/// Apply a config file's text: its tables for the MIP search are the MIP search's, so one file
/// can hold both engines' settings. Every key is checked before any is applied.
pub(crate) fn apply_toml(
    s: &mut Settings,
    text: &str,
    applied: &mut Vec<&'static str>,
) -> Result<(), String> {
    let mut table: toml::Table = text.parse().map_err(|e: toml::de::Error| e.to_string())?;
    let version = crate::config_version::take(&mut table)?;
    for mip in MIP_TABLES {
        table.remove(mip);
    }
    if version == 0 {
        super::config_v0::upgrade(&mut table)?;
    }
    apply_table(s, &table, applied)
}

/// Apply the project file's settings: its tables for the MIP search are the MIP search's, and
/// the rest is applied as a config file is.
pub(crate) fn apply_project(
    s: &mut Settings,
    project: &crate::plugin::discover::Project,
    applied: &mut Vec<&'static str>,
) -> Result<(), String> {
    let mut table = project.settings.clone();
    let version = crate::config_version::take(&mut table)?;
    for mip in MIP_TABLES {
        table.remove(mip);
    }
    if version == 0 {
        super::config_v0::upgrade(&mut table)?;
    }
    apply_table(s, &table, applied)
}

/// Apply a parsed config file. Every key is checked before any is applied.
fn apply_table(
    s: &mut Settings,
    table: &toml::Table,
    applied: &mut Vec<&'static str>,
) -> Result<(), String> {
    let mut values = BTreeMap::new();
    flatten(table, "", &mut values)?;
    let plugin_keys: Vec<String> = values
        .keys()
        .filter(|k| {
            is_pricer_plugin_key(k)
                || (SIMPLEX_STRATEGIES
                    .iter()
                    .any(|strategy| k.strip_suffix(".use") == Some(*strategy))
                    && values
                        .get(*k)
                        .is_some_and(|v| matches!(v, Value::Text(t) if t.contains('.'))))
                || !is_builtin_key(k)
        })
        .filter(|k| {
            k.starts_with("plugins.")
                || ITEM_STRATEGIES
                    .iter()
                    .any(|strategy| k.strip_prefix(strategy).is_some_and(|r| r.starts_with('.')))
                || [BACKEND_KEY, OBSERVERS_KEY, CONTROLLERS_KEY].contains(&k.as_str())
                || ["lp.backend", "observers.enabled", "controllers.enabled"].contains(&k.as_str())
        })
        .cloned()
        .collect();
    if let Some(key) = values
        .keys()
        .find(|k| entry(k).is_none() && !plugin_keys.contains(k))
    {
        return Err(replaced(key).unwrap_or_else(|| unknown(key)));
    }
    for key in plugin_keys {
        let value = values.remove(&key).expect("collected from the map");
        // A key under a plugin strategy that is neither its `use` nor an item's setting
        // (`lp.fast`, two segments) is not a setting at all.
        apply_plugin_key(s, &key, value)
            .ok_or_else(|| unknown(&key))?
            .map_err(|why| format!("`{key}`: {why}"))?;
    }
    for flag in FLAGS {
        if let Some(key) = flag.key
            && let Some(value) = values.remove(key)
        {
            apply(s, flag, value).map_err(|why| format!("`{key}`: {why}"))?;
            applied.push(key);
        }
    }
    Ok(())
}

/// Read and apply a config file.
pub(crate) fn apply_file(
    s: &mut Settings,
    path: &str,
    applied: &mut Vec<&'static str>,
) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    apply_toml(s, &text, applied).map_err(|why| format!("{path}: {why}"))
}

/// Refuse a setting of a component its strategy does not select: with `lp.simplex.method.use =
/// "primal"` given, any `lp.simplex.method.dual.…` key is a setting that would never be read. Only
/// a strategy the settings name is checked: an unnamed strategy may be decided at run time (the dual
/// pricing route), so the settings of each of its components may apply.
pub(crate) fn check_components(s: &Settings, applied: &[&'static str]) -> Result<(), String> {
    for slot_key in applied.iter().filter(|k| k.ends_with(".use")) {
        let Some(flag) = entry(slot_key) else {
            continue;
        };
        let Shape::Value { choices, .. } = flag.shape else {
            continue;
        };
        let Some(chosen) = (flag.default)(s) else {
            continue;
        };
        // A choice made while the model is solved (`auto`, `by_shape`) may pick any component, so
        // each component's settings stand.
        if chosen == "auto" || chosen == "by_shape" {
            continue;
        }
        let strategy = &slot_key[..slot_key.len() - ".use".len()];
        for key in applied {
            let Some((component, _)) = key
                .strip_prefix(strategy)
                .and_then(|rest| rest.strip_prefix('.'))
                .and_then(|rest| rest.split_once('.'))
            else {
                continue;
            };
            if component != chosen && choices.iter().any(|c| c[0] == component) {
                return Err(format!(
                    "`{key}` is a setting of `{component}`, and `{slot_key}` selects `{chosen}`"
                ));
            }
        }
    }
    Ok(())
}

/// The table a key sits in, and its name there: `lp.simplex.method.dual.ratio_test.long_step` →
/// (`lp.simplex.method.dual.ratio_test`, `long_step`).
fn split(key: &str) -> (&str, &str) {
    key.rsplit_once('.').unwrap_or(("", key))
}

/// A setting's current value as a TOML literal, or `None` when the CLI holds no value for it.
fn literal(flag: &Flag, s: &Settings, applied: bool) -> Option<String> {
    let current = (flag.default)(s);
    match flag.shape {
        Shape::Switch(_) => match current.as_deref() {
            Some("on") => Some("true".to_string()),
            Some("off") => Some("false".to_string()),
            // A switch with no readable state that was applied was switched on.
            _ => applied.then(|| "true".to_string()),
        },
        Shape::Value { choices, .. } => current.map(|v| {
            if choices.is_empty() && v.parse::<f64>().is_ok() {
                v
            } else {
                format!("\"{v}\"")
            }
        }),
    }
}

/// Wrap `text` into `# `-prefixed comment lines of at most 100 columns.
fn comment(out: &mut String, text: &str) {
    let mut line = String::from("#");
    for word in text.split_whitespace() {
        if line.len() + 1 + word.len() > 100 {
            let _ = writeln!(out, "{line}");
            line = String::from("#");
        }
        line.push(' ');
        line.push_str(word);
    }
    let _ = writeln!(out, "{line}");
}

/// The settings as a commented TOML file: every setting under its table, with its description.
/// A setting in `applied` is written as a live line; every other one is commented out and shows
/// the shipped default, so the file loads to exactly the settings it was printed from.
pub(crate) fn render(s: &Settings, applied: &[&'static str]) -> String {
    let applied: HashSet<&str> = applied.iter().copied().collect();
    let mut tables: Vec<(&str, Vec<&Flag>)> = Vec::new();
    for flag in FLAGS {
        let Some(key) = flag.key else { continue };
        let (table, _) = split(key);
        match tables.iter_mut().find(|(t, _)| *t == table) {
            Some((_, flags)) => flags.push(flag),
            None => tables.push((table, vec![flag])),
        }
    }
    let mut out = String::new();
    comment(
        &mut out,
        "einheit solver settings. A commented-out setting keeps the shipped default shown \
         after it. Load a file like this one with `einheit model.mps --config FILE`, or change \
         one setting with `--set section.key=value`.",
    );
    let _ = writeln!(
        out,
        "\n{} = {}",
        crate::config_version::KEY,
        crate::config_version::CURRENT
    );
    for (table, flags) in tables {
        let _ = writeln!(out, "\n[{table}]");
        for flag in flags {
            let key = flag.key.unwrap_or_default();
            let (_, name) = split(key);
            let mut help = flag.help.to_string();
            if let Shape::Value { choices, .. } = flag.shape
                && !choices.is_empty()
            {
                let names: Vec<&str> = choices.iter().map(|c| c[0]).collect();
                let _ = write!(help, " ({})", names.join(" | "));
            }
            let _ = writeln!(out);
            comment(&mut out, &help);
            let is_applied = applied.contains(key);
            match literal(flag, s, is_applied) {
                Some(v) if is_applied => {
                    let _ = writeln!(out, "{name} = {v}");
                }
                Some(v) => {
                    let _ = writeln!(out, "# {name} = {v}");
                }
                None => {
                    let _ = writeln!(out, "# {name} =   (the library's compiled default)");
                }
            }
        }
    }
    out
}

/// The plugin part of `einheit config`: the three strategies with the names `registry` offers, the
/// plugin path, and the settings of every loaded plugin item under the strategy it fills. A key a run
/// set prints as a live line.
pub(crate) fn render_plugins(s: &Settings, registry: &crate::plugin::Registry) -> String {
    use crate::plugin::Kind;
    let mut out = String::new();
    let quoted = |names: &[String]| {
        let q: Vec<String> = names.iter().map(|n| format!("{n:?}")).collect();
        format!("[{}]", q.join(", "))
    };
    let _ = writeln!(out, "\n[lp]\n");
    comment(
        &mut out,
        &format!(
            "The LP backend that solves the model, by name: the simplex, the interior-point \
             method (`ipm`), or a plugin's. Available: {}, {IPM_BACKEND}.",
            registry.names(Kind::Backend).join(", ")
        ),
    );
    match &s.backend {
        Some(name) => {
            let _ = writeln!(out, "use = {name:?}");
        }
        None if s.ipm => {
            let _ = writeln!(out, "use = {IPM_BACKEND:?}");
        }
        None => {
            let _ = writeln!(out, "# use = {:?}", super::plugins::BUILTIN_BACKEND);
        }
    }
    for (table, kind, chosen) in [
        ("observers", Kind::Observer, &s.observers),
        ("controllers", Kind::Controller, &s.controllers),
    ] {
        let available = registry.names(kind);
        let _ = writeln!(out, "\n[{table}]\n");
        comment(
            &mut out,
            &format!(
                "The {table} that run with a solve, by name, in order. Available: {}.",
                if available.is_empty() {
                    "none".to_string()
                } else {
                    available.join(", ")
                }
            ),
        );
        if chosen.is_empty() {
            let _ = writeln!(out, "# use = []");
        } else {
            let _ = writeln!(out, "use = {}", quoted(chosen));
        }
    }
    let _ = writeln!(out, "\n[plugins]\n");
    comment(
        &mut out,
        "Plugin libraries, or directories of them, to load before the run; the paths in \
         EINHEIT_PLUGIN_PATH are loaded first.",
    );
    if s.plugin_paths.is_empty() {
        let _ = writeln!(out, "# path = []");
    } else {
        let _ = writeln!(out, "path = {}", quoted(&s.plugin_paths));
    }
    let _ = writeln!(out);
    comment(
        &mut out,
        "Installed plugins never loaded from the user plugin folder, by plugin name.",
    );
    if s.plugin_disable.is_empty() {
        let _ = writeln!(out, "# disable = []");
    } else {
        let _ = writeln!(out, "disable = {}", quoted(&s.plugin_disable));
    }
    let _ = writeln!(out);
    comment(
        &mut out,
        "Whether the user plugin folder is read; false loads only the libraries `path` and \
         EINHEIT_PLUGIN_PATH name.",
    );
    if s.plugin_discover {
        let _ = writeln!(out, "# discover = true");
    } else {
        let _ = writeln!(out, "discover = false");
    }
    for (strategy, kind) in [
        ("lp", Kind::Backend),
        ("observers", Kind::Observer),
        ("controllers", Kind::Controller),
    ] {
        for item in registry.names(kind) {
            let specs = registry.settings(&item);
            if specs.is_empty() {
                continue;
            }
            let _ = writeln!(out, "\n[{strategy}.{item:?}]");
            for spec in specs {
                let _ = writeln!(out);
                comment(&mut out, &spec.help);
                let set = s
                    .plugin_values
                    .iter()
                    .rev()
                    .find(|v| v.strategy == strategy && v.item == item && v.key == spec.key);
                match set.and_then(|v| spec.kind.parse(&v.text).ok()) {
                    Some(value) => {
                        let _ = writeln!(out, "{} = {}", spec.key, value.to_toml());
                    }
                    None => {
                        let _ = writeln!(out, "# {} = {}", spec.key, spec.default.to_toml());
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn debug(s: &Settings) -> String {
        format!("{s:?}")
    }

    #[test]
    fn every_key_is_unique_and_no_key_is_also_a_table() {
        let keys: Vec<&str> = FLAGS.iter().filter_map(|f| f.key).collect();
        let unique: HashSet<&str> = keys.iter().copied().collect();
        assert_eq!(unique.len(), keys.len(), "a key is declared twice");
        for key in &keys {
            let prefix = format!("{key}.");
            assert!(
                !keys.iter().any(|k| k.starts_with(&prefix)),
                "`{key}` is a setting and also a table"
            );
        }
    }

    /// A file may state its schema version at its top level; the LP reader takes it off before
    /// applying the settings, and refuses a version newer than this build reads, applying nothing.
    #[test]
    fn a_file_states_its_config_version() {
        use crate::config_version::{CURRENT, KEY};
        let body = "[lp.simplex.presolve]\nmode = \"off\"\n";
        let mut plain = Settings::default();
        apply_toml(&mut plain, body, &mut Vec::new()).unwrap();
        let mut versioned = Settings::default();
        apply_toml(
            &mut versioned,
            &format!("{KEY} = {CURRENT}\n{body}"),
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(debug(&versioned), debug(&plain));
        let mut newer = Settings::default();
        let why = apply_toml(
            &mut newer,
            &format!("{KEY} = {}\n{body}", CURRENT + 1),
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(why.contains("newer than this einheit reads"), "{why}");
        assert_eq!(debug(&newer), debug(&Settings::default()));
    }

    #[test]
    fn a_file_sets_values_by_table() {
        let mut s = Settings::default();
        let mut applied = Vec::new();
        apply_toml(
            &mut s,
            "[lp.simplex.presolve]\nmode = \"off\"\n\n[lp.simplex.method.dual.pricing]\n\
             use = \"devex\"\n\n[lp.simplex.method.dual.ratio_test]\nlong_step = false\n\n\
             [lp.simplex.factorization.rebuild]\neta_budget = 50\n",
            &mut applied,
        )
        .unwrap();
        assert_eq!(s.presolve, crate::lp::simplex::PresolveMode::Off);
        assert_eq!(
            s.opts.edge_weight,
            crate::lp::simplex::EdgeWeightMode::DualDevex
        );
        assert!(s.edge_weight_explicit);
        assert!(!s.opts.dual.ratio.bound_flip);
        assert_eq!(s.eta_budget, Some(50));
        assert_eq!(applied.len(), 4);
    }

    #[test]
    fn dotted_keys_and_tables_are_the_same_setting() {
        let (mut a, mut b) = (Settings::default(), Settings::default());
        apply_toml(
            &mut a,
            "lp.simplex.method.dual.phase1.use = \"costshift\"\n",
            &mut Vec::new(),
        )
        .unwrap();
        apply_toml(
            &mut b,
            "[lp.simplex.method.dual.phase1]\nuse = \"costshift\"\n",
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(debug(&a), debug(&b));
    }

    #[test]
    fn a_file_key_under_a_plugin_slot_that_is_no_setting_is_refused() {
        // `lp.fast` sits under the strategy `lp` but is neither `lp.use` nor an item's setting; a
        // file holding it was a panic.
        for file in ["[lp]\nfast = true\n", "[observers]\nloud = 1\n"] {
            let mut s = Settings::default();
            let why = apply_toml(&mut s, file, &mut Vec::new()).unwrap_err();
            assert!(why.contains("unknown setting"), "{file}: {why}");
        }
    }

    #[test]
    fn unknown_keys_are_refused_with_a_suggestion() {
        let mut s = Settings::default();
        let e = apply_toml(
            &mut s,
            "[lp.simplex.method.dual]\npricng = \"devex\"\n",
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(
            e.contains("unknown setting `lp.simplex.method.dual.pricng`"),
            "{e}"
        );
        assert!(
            e.contains("did you mean `lp.simplex.method.dual.pricing.use`"),
            "{e}"
        );
        let e = apply_set(&mut s, "nonsense.key=1", &mut Vec::new()).unwrap_err();
        assert!(e.contains("unknown setting"), "{e}");
    }

    /// A refused file applies nothing a later check could miss: the unknown key is found before
    /// the known key beside it is applied.
    #[test]
    fn a_file_with_an_unknown_key_applies_nothing() {
        let mut s = Settings::default();
        let before = debug(&s);
        assert!(
            apply_toml(
                &mut s,
                "lp.simplex.presolve.mode = \"off\"\nbogus = 1\n",
                &mut Vec::new()
            )
            .is_err()
        );
        assert_eq!(debug(&s), before);
    }

    #[test]
    fn bad_values_name_the_key_and_what_it_wants() {
        let mut s = Settings::default();
        let e = apply_set(
            &mut s,
            "lp.simplex.method.dual.pricing.use=dvex",
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(e.contains("dantzig, steepest, devex"), "{e}");
        let e = apply_set(
            &mut s,
            "lp.simplex.factorization.rebuild.eta_budget=0",
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(e.contains("positive integer"), "{e}");
        let e =
            apply_toml(&mut s, "lp.simplex.method.use = [1, 2]\n", &mut Vec::new()).unwrap_err();
        assert!(e.contains("single value"), "{e}");
        let e = apply_set(&mut s, "no-equals-sign", &mut Vec::new()).unwrap_err();
        assert!(e.contains("section.key=value"), "{e}");
    }

    /// A switch whose off state is the absence of the switch refuses `false` rather than
    /// ignoring it.
    #[test]
    fn a_switch_without_an_off_form_refuses_false() {
        let mut s = Settings::default();
        let e = apply_set(
            &mut s,
            "lp.simplex.presolve.multi_sub=false",
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(e.contains("can only be set to true"), "{e}");
        apply_set(
            &mut s,
            "lp.simplex.presolve.multi_sub=true",
            &mut Vec::new(),
        )
        .unwrap();
        assert!(s.presolve_flags.multi_sub);
    }

    #[test]
    fn toml_booleans_reach_on_off_settings() {
        let mut s = Settings::default();
        apply_toml(
            &mut s,
            "lp.simplex.presolve.dup_cols = false\nlp.simplex.dualize.mode = true\n",
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(s.presolve_flags.dup_cols, Some(false));
        assert!(s.dualize && s.dualize_explicit);
        assert!(apply_set(&mut s, "lp.simplex.presolve.dup_cols=yes", &mut Vec::new()).is_err());
    }

    /// `--set` takes the same booleans for an on/off setting as a file does.
    #[test]
    fn set_booleans_reach_on_off_settings() {
        let mut s = Settings::default();
        apply_set(
            &mut s,
            "lp.simplex.presolve.dup_cols=false",
            &mut Vec::new(),
        )
        .unwrap();
        apply_set(&mut s, "lp.simplex.dualize.mode=on", &mut Vec::new()).unwrap();
        assert_eq!(s.presolve_flags.dup_cols, Some(false));
        assert!(s.dualize && s.dualize_explicit);
    }

    fn components(sets: &[&str]) -> Result<(), String> {
        let mut s = Settings::default();
        let mut applied = Vec::new();
        for set in sets {
            apply_set(&mut s, set, &mut applied).unwrap();
        }
        check_components(&s, &applied)
    }

    /// A component's settings are refused only when its strategy is set to another component. An
    /// unset strategy may be decided at run time, so its components' settings all stand.
    #[test]
    fn settings_of_an_unselected_component_are_refused() {
        let steepest = "lp.simplex.method.dual.pricing.steepest.recompute_interval=50";
        components(&[steepest]).unwrap();
        components(&["lp.simplex.method.dual.pricing.use=steepest", steepest]).unwrap();
        // An alias selects the component it names.
        components(&["lp.simplex.method.dual.pricing.use=dse", steepest]).unwrap();
        let e = components(&["lp.simplex.method.dual.pricing.use=devex", steepest]).unwrap_err();
        assert!(
            e.contains("is a setting of `steepest`, and `lp.simplex.method.dual.pricing.use` selects `devex`"),
            "{e}"
        );
        // In either order: the check runs over the whole selection.
        let e = components(&[steepest, "lp.simplex.method.use=primal"]).unwrap_err();
        assert!(e.contains("is a setting of `dual`"), "{e}");
        // A strategy's own settings are not a component's.
        components(&[
            "lp.simplex.method.dual.phase1.use=costshift",
            "lp.simplex.method.dual.phase1.pace_check=false",
        ])
        .unwrap();
        // A component's table is refused beside another selection, and stands beside a choice
        // made while the model is solved.
        let e = components(&[
            "lp.simplex.method.dual.phase1.use=costshift",
            "lp.simplex.method.dual.phase1.boundflip.pace=adaptive",
        ])
        .unwrap_err();
        assert!(e.contains("is a setting of `boundflip`"), "{e}");
        components(&[
            "lp.simplex.method.dual.phase1.use=auto",
            "lp.simplex.method.dual.phase1.auto.shift_share=0.25",
            "lp.simplex.method.dual.phase1.boundflip.pace=adaptive",
        ])
        .unwrap();
    }

    /// Every key the tree replaced is refused with its new key, from a file and from `--set`.
    #[test]
    fn a_replaced_key_names_its_new_key() {
        let mut s = Settings::default();
        let e = apply_set(&mut s, "presolve.mode=off", &mut Vec::new()).unwrap_err();
        assert!(
            e.contains("`presolve.mode` is now `lp.simplex.presolve.mode`"),
            "{e}"
        );
        let e = apply_toml(
            &mut s,
            "[dual_simplex.steepest_edge]\nsustain = true\n",
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(
            e.contains("is now `lp.simplex.method.dual.pricing.steepest.sustain`"),
            "{e}"
        );
    }

    /// The printed defaults load to the defaults: every line is commented out but the schema
    /// version, which the file states before its first table.
    #[test]
    fn the_printed_defaults_load_to_the_defaults() {
        let text = render(&Settings::default(), &[]);
        let version = format!(
            "\n{} = {}\n",
            crate::config_version::KEY,
            crate::config_version::CURRENT
        );
        let at = text.find(&version).expect("the file states its version");
        assert!(at < text.find("\n[").expect("a table"), "{text}");
        let mut s = Settings::default();
        let mut applied = Vec::new();
        apply_toml(&mut s, &text, &mut applied).unwrap();
        assert!(applied.is_empty());
        assert_eq!(debug(&s), debug(&Settings::default()));
        for flag in FLAGS.iter().filter(|f| f.key.is_some()) {
            let (_, name) = split(flag.key.unwrap());
            assert!(
                text.contains(&format!("# {name} =")),
                "{name} missing:\n{text}"
            );
        }
    }

    /// Settings printed after overrides load back to the same settings.
    #[test]
    fn printed_overrides_load_to_the_same_settings() {
        let mut s = Settings::default();
        let mut applied = Vec::new();
        for set in [
            "lp.simplex.method.dual.pricing.use=devex",
            "lp.simplex.presolve.aggregator.fill_cap=5",
            "lp.simplex.factorization.rebuild.fill_clock=off",
            "lp.simplex.method.dual.phase1.use=auto",
            "lp.simplex.method.dual.phase1.auto.shift_share=0.25",
            "lp.simplex.method.dual.slipstream.mode=always",
            "lp.simplex.solves.mark_walk=false",
            "lp.simplex.dive.pivot_budget=1.5",
            "lp.simplex.method.dual.ratio_test.small_pivot_rel=off",
        ] {
            apply_set(&mut s, set, &mut applied).unwrap();
        }
        let text = render(&s, &applied);
        let mut back = Settings::default();
        apply_toml(&mut back, &text, &mut Vec::new()).unwrap();
        assert_eq!(debug(&back), debug(&s), "\n{text}");
    }
}
