//! A plugin's own settings, as the factories of its items receive them.

use std::collections::BTreeMap;

/// One setting's value.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `true` or `false`.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A floating-point number.
    Float(f64),
    /// A string.
    Str(String),
}

/// The settings of one plugin, by key. Empty unless the caller configured the plugin
/// ([`Registry::configure`](super::Registry::configure)); the item factories read it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PluginConfig {
    values: BTreeMap<String, Value>,
}

impl PluginConfig {
    /// No settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// These settings with `key` set to `value`.
    #[must_use]
    pub fn with(mut self, key: impl Into<String>, value: Value) -> Self {
        self.values.insert(key.into(), value);
        self
    }

    /// Set `key` to `value`.
    pub fn set(&mut self, key: impl Into<String>, value: Value) {
        self.values.insert(key.into(), value);
    }

    /// The value of `key`, if set.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.values.get(key)
    }

    /// Every setting, by key.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.values.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Whether nothing is set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// The type of values a plugin setting takes.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingKind {
    /// `true` or `false`.
    Bool,
    /// An integer.
    Int,
    /// A number; an integer is accepted too.
    Float,
    /// Any string.
    Str,
    /// One of the listed strings.
    Choice(&'static [&'static str]),
}

impl SettingKind {
    /// Read `text` as a value of this kind. `text` is what a settings file or `--set` gave.
    pub fn parse(self, text: &str) -> Result<Value, String> {
        match self {
            SettingKind::Bool => match text.to_ascii_lowercase().as_str() {
                "true" | "on" | "yes" => Ok(Value::Bool(true)),
                "false" | "off" | "no" => Ok(Value::Bool(false)),
                _ => Err("wants true or false".to_owned()),
            },
            SettingKind::Int => text
                .parse()
                .map(Value::Int)
                .map_err(|_| "wants an integer".to_owned()),
            SettingKind::Float => text
                .parse::<f64>()
                .ok()
                .filter(|f| f.is_finite())
                .map(Value::Float)
                .ok_or_else(|| "wants a finite number".to_owned()),
            SettingKind::Str => Ok(Value::Str(text.to_owned())),
            SettingKind::Choice(choices) => {
                if choices.contains(&text) {
                    Ok(Value::Str(text.to_owned()))
                } else {
                    Err(format!("wants one of: {}", choices.join(", ")))
                }
            }
        }
    }
}

/// One setting a plugin declares: its key within the plugin's table, what it does, its type and its
/// default. A settings file sets it as `[plugins.<plugin>] <key> = …`, and `--set` as
/// `plugins.<plugin>.<key>=…`.
#[derive(Debug, Clone, PartialEq)]
pub struct SettingSpec {
    /// The key, e.g. `depth`. Lower-case letters, digits, `-` and `_`, starting with a letter.
    pub key: &'static str,
    /// One sentence on what the setting does, shown by `einheit config`.
    pub help: &'static str,
    /// The type of values it takes.
    pub kind: SettingKind,
    /// The value when nothing sets it.
    pub default: Value,
}

impl SettingSpec {
    /// A setting `key` of `kind` with `default`, described by `help`.
    #[must_use]
    pub fn new(key: &'static str, kind: SettingKind, default: Value, help: &'static str) -> Self {
        Self {
            key,
            help,
            kind,
            default,
        }
    }
}

impl Value {
    /// The value as a settings-file literal: `true`, `3`, `0.5`, `"text"`.
    #[must_use]
    pub fn to_toml(&self) -> String {
        match self {
            Value::Bool(b) => b.to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => format!("{f:?}"),
            Value::Str(s) => format!("{s:?}"),
        }
    }
}
