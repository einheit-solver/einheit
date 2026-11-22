//! The version of the settings schema a settings file was written for.
//!
//! A settings file (`--config`, or the project file's settings) may state at its top level the
//! schema version it was written for:
//!
//! ```toml
//! config_version = 0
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
//! The schema is version 0 while its keys are still being reshaped. Once a version is frozen, every
//! rename or reshape of a key raises [`CURRENT`] and ships a translation from the version before,
//! so a file that states an older version keeps loading with the meaning it was written with.

/// The top-level key that states a file's schema version.
pub(crate) const KEY: &str = "config_version";

/// The newest schema version this build reads.
pub(crate) const CURRENT: u32 = 0;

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
