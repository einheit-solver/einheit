//! The version of the settings schema a settings file was written for.
//!
//! A settings file (`--config`, or the project file's settings) may state at its top level the
//! schema version it was written for:
//!
//! ```toml
//! config_version = 2
//!
//! [lp.simplex.presolve]
//! mode = "off"
//! ```
//!
//! The key is optional. A file without it is read as the current version, so a hand-written file
//! stays as short as the settings it changes. A version newer than this build reads is refused,
//! because its keys may mean something this build does not know. `--set` has no version: it always
//! takes the current keys.
//!
//! Version 0 is the schema einheit 0.7.0 read, and the renames that followed it until the settings
//! tree took its final shape. Version 1 is the first frozen schema. A file that states `config_version = 0` is
//! translated to version 1 before it is read: each engine's reader translates its own tables (the
//! LP engine's in `cli::config_v0`, the MIP search's in `mip::settings_v0`), so the file loads with
//! the meaning it was written with. A version-0 combination that version 1 cannot say is refused,
//! naming its keys.
//!
//! Version 2 splits the MIP search's threads into workers, racers and heuristic workers: a
//! version-1 `mip.racers` is every thread, which version 2 calls `mip.workers`
//! (`mip::settings_v1`). The LP settings are the same in both.
//!
//! From version 1 on, every rename or reshape of a key raises [`CURRENT`] and ships a translation
//! from the version before.

use std::collections::BTreeMap;

/// The top-level key that states a file's schema version.
pub(crate) const KEY: &str = "config_version";

/// The newest schema version this build reads.
pub(crate) const CURRENT: u32 = 2;

/// Take the version key off a settings file's top-level table and check it. A missing key is the
/// current version; a value that is not a whole number from 0 to [`CURRENT`] is refused, naming
/// what the key takes.
pub(crate) fn take(table: &mut toml::Table) -> Result<u32, String> {
    let Some(value) = table.remove(KEY) else {
        return Ok(CURRENT);
    };
    match value {
        toml::Value::Integer(v) => match u32::try_from(v) {
            Ok(version) if version > CURRENT => Err(format!(
                "`{KEY} = {version}` is newer than this einheit reads (the newest it reads is \
                 {CURRENT}); use a newer einheit, or write the file for version {CURRENT}"
            )),
            Ok(version) => Ok(version),
            Err(_) => Err(format!(
                "`{KEY}` is a whole number from 0 to {CURRENT}, not `{v}`"
            )),
        },
        other => Err(format!(
            "`{KEY}` is a whole number from 0 to {CURRENT}, not `{other}`"
        )),
    }
}

/// A settings file's values keyed by their dotted paths, as the readers flatten them: a quoted
/// segment such as `"tsp.subtours"` joins with a dot like any other.
pub(crate) type Flat = BTreeMap<String, toml::Value>;

/// `table`'s values keyed by their dotted paths.
pub(crate) fn flatten(table: &toml::Table) -> Flat {
    fn walk(prefix: &str, table: &toml::Table, out: &mut Flat) {
        for (name, value) in table {
            let key = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            match value {
                toml::Value::Table(t) => walk(&key, t, out),
                v => {
                    out.insert(key, v.clone());
                }
            }
        }
    }
    let mut out = Flat::new();
    walk("", table, &mut out);
    out
}

/// The text a value stands for, which is what the readers compare: `true`, `0.5`, `auto`.
pub(crate) fn text(value: &toml::Value) -> String {
    match value {
        toml::Value::String(s) => s.clone(),
        v => v.to_string(),
    }
}

/// The version-1 settings a version-0 file becomes, each with the version-0 keys that gave it.
#[derive(Debug, Default)]
pub(crate) struct Upgraded {
    keys: BTreeMap<String, (toml::Value, String)>,
}

impl Upgraded {
    /// Set the version-1 key `key` to `value`, from the version-0 keys `from`. Two version-0
    /// settings that give one version-1 key different values are refused: version 1 holds one value
    /// where version 0 held two.
    pub(crate) fn put(&mut self, key: &str, value: toml::Value, from: &str) -> Result<(), String> {
        if let Some((held, by)) = self.keys.get(key) {
            if text(held) == text(&value) {
                return Ok(());
            }
            return Err(format!(
                "`{KEY} = 0`: `{by}` and `{from}` both set `{key}` in version 1, to `{}` and `{}`; \
                 write the file for version 1 with one value",
                text(held),
                text(&value)
            ));
        }
        self.keys.insert(key.to_owned(), (value, from.to_owned()));
        Ok(())
    }

    /// The version-1 file, as nested tables.
    pub(crate) fn into_table(self) -> Result<toml::Table, String> {
        let mut root = toml::Table::new();
        for (key, (value, from)) in self.keys {
            let mut table = &mut root;
            let mut parts = key.split('.').peekable();
            while let Some(part) = parts.next() {
                if parts.peek().is_none() {
                    if table.insert(part.to_owned(), value.clone()).is_some() {
                        return Err(clash(&key, &from));
                    }
                    break;
                }
                let entry = table
                    .entry(part.to_owned())
                    .or_insert_with(|| toml::Value::Table(toml::Table::new()));
                table = entry.as_table_mut().ok_or_else(|| clash(&key, &from))?;
            }
        }
        Ok(root)
    }
}

fn clash(key: &str, from: &str) -> String {
    format!(
        "`{KEY} = 0`: `{from}` becomes `{key}` in version 1, which another setting of the file \
         holds as a table or a value"
    )
}

/// Translate a version-0 file: each folded group first (`fold` reads the version-0 keys it folds
/// out of `old` and puts their version-1 form), then every other key under its version-1 name from
/// `moved` (sorted by the old key), or as it stands. Version 0 read `yes` and `no` as the values of
/// a switch, which version 1 spells `true` and `false`; `is_switch` names version 1's switches.
pub(crate) fn upgrade(
    table: &mut toml::Table,
    moved: &[(&str, &str)],
    is_switch: impl Fn(&str) -> bool,
    fold: impl FnOnce(&mut Flat, &mut Upgraded) -> Result<(), String>,
) -> Result<(), String> {
    let mut old = flatten(table);
    let mut up = Upgraded::default();
    fold(&mut old, &mut up)?;
    for (key, mut value) in old {
        let new = moved
            .binary_search_by(|(o, _)| (*o).cmp(&key))
            .map_or(key.as_str(), |i| moved[i].1);
        if is_switch(new)
            && let Some(on) = yes_no(&value)
        {
            value = toml::Value::Boolean(on);
        }
        up.put(new, value, &key)?;
    }
    *table = up.into_table()?;
    Ok(())
}

/// The switch value version 0 read `yes` or `no` as.
pub(crate) fn yes_no(value: &toml::Value) -> Option<bool> {
    match value.as_str()?.to_ascii_lowercase().as_str() {
        "yes" => Some(true),
        "no" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn version(text: &str) -> Result<u32, String> {
        let mut table: toml::Table = text.parse().expect("test TOML parses");
        let version = take(&mut table)?;
        assert!(
            !table.contains_key(KEY),
            "the key is taken off the table, so no settings reader sees it"
        );
        Ok(version)
    }

    #[test]
    fn a_file_without_the_key_is_the_current_version() {
        assert_eq!(
            version("[lp.simplex.presolve]\nmode = \"off\"\n"),
            Ok(CURRENT)
        );
    }

    #[test]
    fn the_current_version_is_read() {
        assert_eq!(version(&format!("{KEY} = {CURRENT}\n")), Ok(CURRENT));
    }

    #[test]
    fn a_newer_version_is_refused() {
        let why = version(&format!("{KEY} = {}\n", CURRENT + 1)).unwrap_err();
        assert!(why.contains("newer than this einheit reads"), "{why}");
    }

    #[test]
    fn a_value_that_is_no_version_is_refused() {
        for text in [
            format!("{KEY} = -1\n"),
            format!("{KEY} = \"0\"\n"),
            format!("{KEY} = 0.5\n"),
        ] {
            let why = version(&text).unwrap_err();
            assert!(why.contains("whole number"), "{text}: {why}");
        }
    }

    #[test]
    fn a_version_inside_a_table_is_no_version() {
        // Only the top level states the version: under `[lp]` the key is an ordinary (unknown)
        // setting, which the settings readers refuse.
        let mut table: toml::Table = format!("[lp]\n{KEY} = 99\n").parse().unwrap();
        assert_eq!(take(&mut table), Ok(CURRENT));
        assert!(table["lp"].as_table().unwrap().contains_key(KEY));
    }
}
