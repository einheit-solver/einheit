//! Item names, item kinds, and the errors the registry reports.

use std::fmt;

/// The kind of a registered item. Two items of different kinds may share a name.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// An [`LpBackend`](super::LpBackend).
    Backend,
    /// An [`Observer`](einheit_lp::Observer).
    Observer,
    /// A [`Controller`](einheit_lp::Controller).
    Controller,
    /// A plugin setting.
    Setting,
    /// A strategy type in one of the nine seats.
    Seat,
    /// An item of a kind another crate defines, named by that kind's type.
    Extension(&'static str),
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Kind::Backend => f.write_str("backend"),
            Kind::Observer => f.write_str("observer"),
            Kind::Controller => f.write_str("controller"),
            Kind::Setting => f.write_str("setting"),
            Kind::Seat => f.write_str("seat"),
            Kind::Extension(ty) => write!(f, "extension `{ty}`"),
        }
    }
}

/// Why the registry refused a plugin or a lookup.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryError {
    /// A plugin or item name is not lower-case ASCII letters, digits, `-` and `_`, starting with a
    /// letter.
    InvalidName {
        /// The name as given.
        name: String,
    },
    /// Two plugins have the same name.
    DuplicatePlugin {
        /// The plugin name.
        plugin: String,
    },
    /// One plugin registered two items of the same kind with the same name.
    DuplicateItem {
        /// The item's kind.
        kind: Kind,
        /// The qualified name.
        name: String,
    },
    /// No item of this kind has this name.
    Unknown {
        /// The kind looked up.
        kind: Kind,
        /// The name as given.
        name: String,
        /// Every qualified name of this kind, sorted.
        available: Vec<String>,
    },
    /// A name without a plugin matches items of several plugins.
    Ambiguous {
        /// The kind looked up.
        kind: Kind,
        /// The name as given.
        name: String,
        /// The qualified names it matches, sorted.
        candidates: Vec<String>,
    },
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegistryError::InvalidName { name } => write!(
                f,
                "`{name}` is not a valid name: use lower-case letters, digits, `-` and `_`, \
                 starting with a letter"
            ),
            RegistryError::DuplicatePlugin { plugin } => {
                write!(f, "two plugins are named `{plugin}`")
            }
            RegistryError::DuplicateItem { kind, name } => {
                write!(f, "the {kind} `{name}` is registered twice")
            }
            RegistryError::Unknown {
                kind,
                name,
                available,
            } => {
                write!(f, "no {kind} is named `{name}`")?;
                if available.is_empty() {
                    write!(f, "; none is registered")
                } else {
                    write!(f, "; registered: {}", available.join(", "))
                }
            }
            RegistryError::Ambiguous {
                kind,
                name,
                candidates,
            } => write!(
                f,
                "the {kind} name `{name}` matches {}; name one with its plugin",
                candidates.join(", ")
            ),
        }
    }
}

impl std::error::Error for RegistryError {}

/// Check a plugin or item name: lower-case ASCII letters, digits, `-` and `_`, starting with a
/// letter. Crate names fit this, so a plugin can be named after its crate.
pub(super) fn check(name: &str) -> Result<(), RegistryError> {
    let mut chars = name.chars();
    let valid = chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
    if valid {
        Ok(())
    } else {
        Err(RegistryError::InvalidName {
            name: name.to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_crate_names() {
        for good in ["einheit", "custom-dual", "my_plugin2", "a"] {
            assert_eq!(check(good), Ok(()), "{good}");
        }
        for bad in ["", "Custom", "2fast", "a.b", "-x", "with space"] {
            assert!(check(bad).is_err(), "{bad}");
        }
    }
}
