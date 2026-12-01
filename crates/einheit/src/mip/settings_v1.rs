//! Reading a settings file written for version 1 of the schema ([`crate::config_version`]).
//!
//! Version 2 splits the search's threads into workers, racers and heuristic workers. In version
//! 1, `mip.racers` was every thread of the search and the heuristic workers were taken from it,
//! so a version-1 file is translated before it is read:
//!
//! - `mip.racers` is `mip.workers`: the same threads, now named for all of them;
//! - `mip.heuristics.queue.pool.workers` is `mip.heuristic_workers`. Version 1 read a value of
//!   1 or more as a count (`1.0` was one thread) and a smaller one as a share of its racers,
//!   which were all the threads, so a count is written as a whole number and a share stays a
//!   fraction of the workers;
//! - `mip.heuristics.queue.pool.jumpers.count` is `mip.jumpers`.

use crate::config_version::{self, Flat, Upgraded};

/// The version-1 keys version 2 renamed, sorted by the old key.
pub(super) const MOVED: &[(&str, &str)] = &[
    ("mip.heuristics.queue.pool.jumpers.count", "mip.jumpers"),
    ("mip.heuristics.queue.pool.workers", "mip.heuristic_workers"),
    ("mip.racers", "mip.workers"),
];

/// The version-1 heuristic workers' key.
const POOL_WORKERS: &str = "mip.heuristics.queue.pool.workers";

/// Translate the MIP settings of a version-1 file, in place.
pub(crate) fn upgrade(table: &mut toml::Table) -> Result<(), String> {
    config_version::upgrade(table, MOVED, |_| false, pool_workers)
}

/// Version 1's heuristic workers as version 2 reads them: a value of 1 or more was a count,
/// rounded down, and a smaller one a share of the threads.
#[allow(clippy::cast_possible_truncation)]
fn pool_workers(old: &mut Flat, up: &mut Upgraded) -> Result<(), String> {
    let Some(value) = old.remove(POOL_WORKERS) else {
        return Ok(());
    };
    let share = match value {
        toml::Value::Float(f) if f >= 1.0 => toml::Value::Integer(f as i64),
        toml::Value::Float(f) if f >= 0.0 => toml::Value::Float(f),
        toml::Value::Integer(n) if n >= 0 => toml::Value::Integer(n),
        other => {
            return Err(format!(
                "`config_version = 1`: `{POOL_WORKERS}` {} is not a count or a share",
                config_version::text(&other)
            ));
        }
    };
    up.put("mip.heuristic_workers", share, POOL_WORKERS)
}

#[cfg(test)]
mod tests {
    use crate::mip::Share;
    use crate::mip::settings::Tree;

    fn load(text: &str) -> Result<crate::mip::Options, String> {
        let mut tree = Tree::default();
        tree.read_toml(text)?;
        let mut parsed = crate::mip::cli::flags::Parsed {
            tree,
            ..Default::default()
        };
        parsed.apply_settings()?;
        Ok(parsed.opts)
    }

    #[test]
    fn a_version_1_file_keeps_its_threads() {
        let o = load(
            "config_version = 1\n[mip]\nracers = 8\n\
             [mip.heuristics.queue.pool]\nworkers = 2.0\njumpers = { count = 1 }\n",
        )
        .unwrap();
        assert_eq!(o.workers, Some(8));
        assert_eq!(o.racers, Share::Auto);
        assert_eq!(o.heuristic_workers, Share::Count(2));
        assert_eq!(o.jumpers, Share::Count(1));
        let c = o.crew().unwrap();
        assert_eq!(
            (c.workers, c.racers, c.heuristic_workers, c.jumpers),
            (8, 6, 2, 1)
        );
    }

    #[test]
    fn a_version_1_share_of_the_racers_is_a_fraction_of_the_workers() {
        let o = load(
            "config_version = 1\n[mip]\nracers = \"auto\"\n\
             [mip.heuristics.queue.pool]\nworkers = 0.25\n",
        )
        .unwrap();
        assert_eq!(o.workers, None);
        assert_eq!(o.heuristic_workers, Share::Fraction(0.25));
    }

    #[test]
    fn a_file_without_a_version_reads_the_new_keys_and_refuses_the_old() {
        let o = load("[mip]\nworkers = 8\nracers = 6\nheuristic_workers = 2\n").unwrap();
        assert_eq!(
            (o.workers, o.racers, o.heuristic_workers),
            (Some(8), Share::Count(6), Share::Count(2))
        );
        let why = load("[mip.heuristics.queue.pool]\nworkers = 2\n").unwrap_err();
        assert!(why.contains("mip.heuristic_workers"), "{why}");
    }
}
