//! Item names, item kinds, and the errors the registry reports.

use std::fmt;

/// The kind of a registered item. Two items of different kinds may share a name.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// An LP backend ([`einheit_plugin_sdk::LpBackend`]).
    Backend,
    /// An [`Observer`](crate::lp::Observer).
    Observer,
    /// A [`Controller`](crate::lp::Controller).
    Controller,
    /// A [`DualPricer`](crate::lp::DualPricer): the built-in dual simplex's leaving-row rule.
    DualPricer,
    /// A [`Pricing`](crate::lp::Pricing) rule: the built-in primal simplex's entering-variable
    /// rule.
    PrimalPricer,
    /// A [`RatioTest`](crate::lp::RatioTest): the built-in primal simplex's leaving-row rule.
    RatioTest,
    /// A plugin setting.
    Setting,
    /// An item of a kind another crate of the program defines and calls, named by the kind's
    /// string, e.g. a kind whose tables are declared outside the public header.
    Other(&'static str),
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Kind::Backend => f.write_str("backend"),
            Kind::Observer => f.write_str("observer"),
            Kind::Controller => f.write_str("controller"),
            Kind::DualPricer => f.write_str("dual pricer"),
            Kind::PrimalPricer => f.write_str("primal pricer"),
            Kind::RatioTest => f.write_str("ratio test"),
            Kind::Setting => f.write_str("setting"),
            Kind::Other(kind) => f.write_str(kind),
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
    /// A plugin is named like one of einheit's own parts, whose settings sit under the same
    /// key (`lp.simplex.…`).
    ReservedName {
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
    /// A plugin library could not be loaded.
    Load {
        /// The library's path.
        path: String,
        /// Why.
        reason: String,
    },
    /// A plugin's descriptor breaks the plugin ABI: a wrong version, a size, a name, a missing
    /// function.
    InvalidPlugin {
        /// The plugin's name, or where it came from when the name could not be read.
        plugin: String,
        /// What is wrong.
        reason: String,
    },
    /// A plugin could not create the item selected.
    Create {
        /// The item's qualified name.
        name: String,
        /// The plugin's reason.
        reason: String,
    },
    /// A backend failed instead of returning a solution.
    Solve {
        /// The backend's qualified name.
        backend: String,
        /// The backend's reason.
        reason: String,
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
            RegistryError::ReservedName { plugin } => write!(
                f,
                "a plugin cannot be named `{plugin}`: einheit has a part of that name, and its \
                 settings sit under the same key"
            ),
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
            RegistryError::Load { path, reason } => {
                write!(
                    f,
                    "the plugin library `{path}` could not be loaded: {reason}"
                )
            }
            RegistryError::InvalidPlugin { plugin, reason } => {
                write!(f, "the plugin `{plugin}` is refused: {reason}")
            }
            RegistryError::Create { name, reason } => {
                write!(f, "`{name}` could not be created: {reason}")
            }
            RegistryError::Solve { backend, reason } => {
                write!(f, "the backend `{backend}` failed: {reason}")
            }
        }
    }
}

impl std::error::Error for RegistryError {}

/// `kind` as a string that lives for the process, one allocation per distinct kind: a kind names
/// a [`Kind::Other`], and a program sees a handful of kinds.
pub(crate) fn intern(kind: &str) -> &'static str {
    static KINDS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut kinds = KINDS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(k) = kinds.iter().find(|k| **k == kind) {
        return k;
    }
    let k: &'static str = Box::leak(kind.into());
    kinds.push(k);
    k
}

/// Check a plugin or item name: lower-case ASCII letters, digits, `-` and `_`, starting with a
/// letter. Crate names fit this, so a plugin can be named after its crate.
pub(crate) fn check(name: &str) -> Result<(), RegistryError> {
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
