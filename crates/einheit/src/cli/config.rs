//! Solver settings from a TOML file (`--config`) and one at a time (`--set section.key=value`).
//!
//! Every algorithm setting is an entry of the option table in [`super::flags`] with a key such
//! as `dual_simplex.pricing` or `factorization.eta_budget`. The key's first parts name the part of
//! the solver it belongs to, and a config file uses them as TOML tables:
//!
//! ```toml
//! [presolve]
//! mode = "off"
//!
//! [dual_simplex]
//! pricing = "devex"
//!
//! [dual_simplex.ratio_test]
//! bound_flip = false
//! ```
//!
//! A file, a `--set`, and (while they exist) the algorithm flags all apply a setting through the
//! same table entry, so the three cannot disagree. Within one file the settings apply in table
//! order, which puts a setting that configures several others (`dual_simplex.slipstream.enabled`)
//! before the specific ones beside it, so the specific one wins.
//!
//! A key the table does not know, a value a setting does not accept, and `false` for a setting
//! that can only be switched on are all refused with the key named. A refused file is never
//! partly applied: the run stops.
//!
//! Three keys select parts by name from the plugin registry — `lp.backend`, `observers.enabled`
//! and `controllers.enabled` — and `plugins.<plugin>.<key>` sets a plugin's own setting. These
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

/// The keys that select parts from the plugin registry.
pub(crate) const BACKEND_KEY: &str = "lp.backend";
pub(crate) const OBSERVERS_KEY: &str = "observers.enabled";
pub(crate) const CONTROLLERS_KEY: &str = "controllers.enabled";
pub(crate) const SEAT_KEY: &str = "lp.seat";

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
    if let Some(rest) = key.strip_prefix("plugins.") {
        let Some((plugin, setting)) = rest.split_once('.') else {
            return Some(Err(format!("`{key}` is not `plugins.<plugin>.<setting>`")));
        };
        return Some(single(value).map(|text| {
            s.plugin_values
                .push((plugin.to_string(), setting.to_string(), text));
        }));
    }
    Some(match key {
        BACKEND_KEY => single(value).map(|name| s.backend = Some(name)),
        SEAT_KEY => single(value).map(|name| s.seat = Some(name)),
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
fn unknown(key: &str) -> String {
    let closest = FLAGS
        .iter()
        .filter_map(|f| f.key)
        .map(|k| (edit_distance(key, k), k))
        .min();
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
        "true" | "on" | "yes" => Some(true),
        "false" | "off" | "no" => Some(false),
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
            // `--set presolve.mode=false` means what the file's `mode = false` means. Only the two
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
            toml::Value::Array(items) if key == OBSERVERS_KEY || key == CONTROLLERS_KEY => {
                let names: Option<Vec<String>> = items
                    .iter()
                    .map(|i| i.as_str().map(str::to_string))
                    .collect();
                Value::List(names.ok_or_else(|| format!("`{key}` wants a list of names"))?)
            }
            toml::Value::Array(_) | toml::Value::Datetime(_) => {
                return Err(format!("`{key}` wants a single value"));
            }
        };
        out.insert(key, v);
    }
    Ok(())
}

/// Apply a config file's text. Every key is checked before any is applied.
pub(crate) fn apply_toml(
    s: &mut Settings,
    text: &str,
    applied: &mut Vec<&'static str>,
) -> Result<(), String> {
    let table: toml::Table = text.parse().map_err(|e: toml::de::Error| e.to_string())?;
    let mut values = BTreeMap::new();
    flatten(&table, "", &mut values)?;
    let plugin_keys: Vec<String> = values
        .keys()
        .filter(|k| {
            k.starts_with("plugins.")
                || [BACKEND_KEY, SEAT_KEY, OBSERVERS_KEY, CONTROLLERS_KEY].contains(&k.as_str())
        })
        .cloned()
        .collect();
    if let Some(key) = values
        .keys()
        .find(|k| entry(k).is_none() && !plugin_keys.contains(k))
    {
        return Err(unknown(key));
    }
    for key in plugin_keys {
        let value = values.remove(&key).expect("collected from the map");
        apply_plugin_key(s, &key, value)
            .expect("a selection or plugin key")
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

/// The table a key sits in, and its name there: `dual_simplex.ratio_test.bound_flip` →
/// (`dual_simplex.ratio_test`, `bound_flip`).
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
            // A switch with no readable state (`slipstream.force`) that was applied was switched on.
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

/// The plugin part of `einheit config`: the three selection keys, with the names `registry`
/// offers, and each plugin's declared settings. A key a run set prints as a live line.
pub(crate) fn render_plugins(s: &Settings, registry: &einheit_plugin::Registry) -> String {
    use einheit_plugin::Kind;
    let mut out = String::new();
    let quoted = |names: &[String]| {
        let q: Vec<String> = names.iter().map(|n| format!("{n:?}")).collect();
        format!("[{}]", q.join(", "))
    };
    let _ = writeln!(out, "\n[lp]\n");
    comment(
        &mut out,
        &format!(
            "The LP backend that solves the model, by name. Available: {}.",
            registry.names(Kind::Backend).join(", ")
        ),
    );
    match &s.backend {
        Some(name) => {
            let _ = writeln!(out, "backend = {name:?}");
        }
        None => {
            let _ = writeln!(out, "# backend = {:?}", super::plugins::BUILTIN_BACKEND);
        }
    }
    let seats = registry.names(Kind::Seat);
    if !seats.is_empty() || s.seat.is_some() {
        comment(
            &mut out,
            &format!(
                "A strategy type from a plugin in one of the built-in simplex's seats, by name. \
                 Available: {}.",
                seats.join(", ")
            ),
        );
        match &s.seat {
            Some(name) => {
                let _ = writeln!(out, "seat = {name:?}");
            }
            None => {
                let _ = writeln!(out, "# seat = \"\"");
            }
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
            let _ = writeln!(out, "# enabled = []");
        } else {
            let _ = writeln!(out, "enabled = {}", quoted(chosen));
        }
    }
    for plugin in registry.plugins() {
        let specs = registry.settings(plugin.name);
        if specs.is_empty() {
            continue;
        }
        let _ = writeln!(out, "\n[plugins.{}]", plugin.name);
        for spec in specs {
            let _ = writeln!(out);
            comment(&mut out, spec.help);
            let set = s
                .plugin_values
                .iter()
                .rev()
                .find(|(p, k, _)| p == plugin.name && k == spec.key);
            match set.and_then(|(_, _, text)| spec.kind.parse(text).ok()) {
                Some(value) => {
                    let _ = writeln!(out, "{} = {}", spec.key, value.to_toml());
                }
                None => {
                    let _ = writeln!(out, "# {} = {}", spec.key, spec.default.to_toml());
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

    /// Every algorithm setting has a key; only run-level options are flags alone.
    #[test]
    fn only_run_level_options_lack_a_key() {
        let flag_only: Vec<&str> = FLAGS
            .iter()
            .filter(|f| f.key.is_none())
            .map(|f| f.long)
            .collect();
        assert_eq!(
            flag_only,
            [
                "mps-format",
                "solution",
                "solution-file",
                "solution-format",
                "display",
                "stats",
                "fingerprint",
                "presolve-dump",
                "max-iters",
                "time-limit",
                "dive",
            ]
        );
    }

    #[test]
    fn a_file_sets_values_by_table() {
        let mut s = Settings::default();
        let mut applied = Vec::new();
        apply_toml(
            &mut s,
            "[presolve]\nmode = \"off\"\n\n[dual_simplex]\npricing = \"devex\"\n\n\
             [dual_simplex.ratio_test]\nbound_flip = false\n\n[factorization]\neta_budget = 50\n",
            &mut applied,
        )
        .unwrap();
        assert_eq!(s.presolve, einheit_lp::simplex::PresolveMode::Off);
        assert_eq!(
            s.opts.edge_weight,
            einheit_lp::simplex::EdgeWeightMode::DualDevex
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
            "dual_simplex.phase1.method = \"costshift\"\n",
            &mut Vec::new(),
        )
        .unwrap();
        apply_toml(
            &mut b,
            "[dual_simplex.phase1]\nmethod = \"costshift\"\n",
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(debug(&a), debug(&b));
    }

    #[test]
    fn unknown_keys_are_refused_with_a_suggestion() {
        let mut s = Settings::default();
        let e = apply_toml(
            &mut s,
            "[dual_simplex]\npricng = \"devex\"\n",
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(e.contains("unknown setting `dual_simplex.pricng`"), "{e}");
        assert!(e.contains("did you mean `dual_simplex.pricing`"), "{e}");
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
                "presolve.mode = \"off\"\nbogus = 1\n",
                &mut Vec::new()
            )
            .is_err()
        );
        assert_eq!(debug(&s), before);
    }

    #[test]
    fn bad_values_name_the_key_and_what_it_wants() {
        let mut s = Settings::default();
        let e = apply_set(&mut s, "dual_simplex.pricing=dvex", &mut Vec::new()).unwrap_err();
        assert!(e.contains("dantzig, steepest, devex"), "{e}");
        let e = apply_set(&mut s, "factorization.eta_budget=0", &mut Vec::new()).unwrap_err();
        assert!(e.contains("positive integer"), "{e}");
        let e = apply_toml(&mut s, "simplex.driver = [1, 2]\n", &mut Vec::new()).unwrap_err();
        assert!(e.contains("single value"), "{e}");
        let e = apply_set(&mut s, "no-equals-sign", &mut Vec::new()).unwrap_err();
        assert!(e.contains("section.key=value"), "{e}");
    }

    /// A switch whose off state is the absence of the switch refuses `false` rather than
    /// ignoring it.
    #[test]
    fn a_switch_without_an_off_form_refuses_false() {
        let mut s = Settings::default();
        let e = apply_set(&mut s, "presolve.aggregator=false", &mut Vec::new()).unwrap_err();
        assert!(e.contains("can only be set to true"), "{e}");
        apply_set(&mut s, "presolve.aggregator=true", &mut Vec::new()).unwrap();
        assert!(s.presolve_flags.aggregator);
    }

    #[test]
    fn toml_booleans_reach_on_off_settings() {
        let mut s = Settings::default();
        apply_toml(
            &mut s,
            "presolve.dup_cols = false\nsimplex.dualize = true\n",
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(s.presolve_flags.dup_cols, Some(false));
        assert!(s.dualize && s.dualize_explicit);
        assert!(apply_set(&mut s, "presolve.dup_cols=yes", &mut Vec::new()).is_err());
    }

    /// `--set` takes the same booleans for an on/off setting as a file does.
    #[test]
    fn set_booleans_reach_on_off_settings() {
        let mut s = Settings::default();
        apply_set(&mut s, "presolve.dup_cols=false", &mut Vec::new()).unwrap();
        apply_set(&mut s, "simplex.dualize=true", &mut Vec::new()).unwrap();
        assert_eq!(s.presolve_flags.dup_cols, Some(false));
        assert!(s.dualize && s.dualize_explicit);
    }

    /// The printed defaults load to the defaults: every line is commented out.
    #[test]
    fn the_printed_defaults_load_to_the_defaults() {
        let text = render(&Settings::default(), &[]);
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
            "dual_simplex.pricing=devex",
            "presolve.fill_cap=5",
            "factorization.refactor_clock=off",
            "dual_simplex.phase1.route_shift_share=0.25",
            "dual_simplex.slipstream.force=true",
            "solves.mark_walk=false",
            "warm_start.pivot_budget=on",
            "dual_simplex.ratio_test.small_pivot_rel=off",
        ] {
            apply_set(&mut s, set, &mut applied).unwrap();
        }
        let text = render(&s, &applied);
        let mut back = Settings::default();
        apply_toml(&mut back, &text, &mut Vec::new()).unwrap();
        assert_eq!(debug(&back), debug(&s), "\n{text}");
    }
}
