//! The settings a plugin declares, and the values its items are created with.

/// A setting's value.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `true` or `false`.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A finite number.
    Float(f64),
    /// A string, or one of a choice setting's strings.
    Str(String),
}

/// The type of values a setting takes.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    /// `true` or `false`.
    Bool,
    /// An integer.
    Int,
    /// A finite number; an integer is accepted too.
    Float,
    /// Any string.
    Str,
    /// One of the listed strings.
    Choice(Vec<String>),
}

/// One setting a plugin declares. A run sets it as `plugins.<plugin>.<key>`; until it does, the
/// default holds.
#[derive(Debug, Clone, PartialEq)]
pub struct Setting {
    /// The key: lower-case ASCII letters, digits, `-` and `_`, starting with a letter.
    pub key: String,
    /// One sentence on what the setting does.
    pub help: String,
    /// The type of its values.
    pub kind: Kind,
    /// The value when nothing sets it.
    pub default: Value,
}

impl Setting {
    /// A boolean setting.
    #[must_use]
    pub fn bool(key: &str, default: bool, help: &str) -> Self {
        Self::new(key, help, Kind::Bool, Value::Bool(default))
    }

    /// An integer setting.
    #[must_use]
    pub fn int(key: &str, default: i64, help: &str) -> Self {
        Self::new(key, help, Kind::Int, Value::Int(default))
    }

    /// A number setting.
    #[must_use]
    pub fn float(key: &str, default: f64, help: &str) -> Self {
        Self::new(key, help, Kind::Float, Value::Float(default))
    }

    /// A string setting.
    #[must_use]
    pub fn string(key: &str, default: &str, help: &str) -> Self {
        Self::new(key, help, Kind::Str, Value::Str(default.to_owned()))
    }

    /// A setting that takes one of `choices`.
    #[must_use]
    pub fn choice(key: &str, choices: &[&str], default: &str, help: &str) -> Self {
        Self::new(
            key,
            help,
            Kind::Choice(choices.iter().map(|c| (*c).to_owned()).collect()),
            Value::Str(default.to_owned()),
        )
    }

    fn new(key: &str, help: &str, kind: Kind, default: Value) -> Self {
        Self {
            key: key.to_owned(),
            help: help.to_owned(),
            kind,
            default,
        }
    }
}

/// The plugin's settings as an item is created with them: every declared key, at its default
/// unless the run set it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Config {
    entries: Vec<(String, Value)>,
}

impl Config {
    /// Settings from `(key, value)` pairs.
    #[must_use]
    pub fn from_pairs(entries: Vec<(String, Value)>) -> Self {
        Self { entries }
    }

    /// The value of `key`, if declared.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The boolean `key`; `None` when it is undeclared or not a boolean.
    #[must_use]
    pub fn bool(&self, key: &str) -> Option<bool> {
        match self.get(key) {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        }
    }

    /// The integer `key`; `None` when it is undeclared or not an integer.
    #[must_use]
    pub fn int(&self, key: &str) -> Option<i64> {
        match self.get(key) {
            Some(Value::Int(i)) => Some(*i),
            _ => None,
        }
    }

    /// The number `key`, an integer read as a number; `None` when it is undeclared or neither.
    #[must_use]
    pub fn float(&self, key: &str) -> Option<f64> {
        match self.get(key) {
            Some(Value::Float(f)) => Some(*f),
            #[allow(clippy::cast_precision_loss)]
            Some(Value::Int(i)) => Some(*i as f64),
            _ => None,
        }
    }

    /// The string `key`; `None` when it is undeclared or not a string.
    #[must_use]
    pub fn str(&self, key: &str) -> Option<&str> {
        match self.get(key) {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }

    /// Every setting, by key.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }
}
