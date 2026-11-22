//! **Root restarts** — once an incumbent exists, the root LP's reduced costs and the rows'
//! propagation fix integer columns for the whole search, and when they fix enough of them the
//! search starts over on the smaller model: presolve again, a new root LP, a new cut loop and new
//! root heuristics, with the incumbent kept (Achterberg 2007, *Constraint Integer Programming*,
//! the presolving chapter's restarts).
//!
//! **What carries over.** The incumbent, in the original model's space. The root's cuts, as rows
//! of the restarted model: they hold for every integer-feasible point of the model the root
//! searched. Nothing the brancher learned: presolve numbers the restarted model's columns afresh,
//! so the rule starts over ([`Brancher::fresh`](crate::mip::brancher::Brancher::fresh)).
//!
//! **Why it is sound.** A reduced-cost bound holds for every point whose objective is below the
//! cutoff ([`crate::mip::redcost`]), and propagation from it keeps every such point. The restarted model
//! therefore holds every point better than the incumbent, and the incumbent is carried over. If
//! the restarted search finds none, the incumbent is optimal, and an empty restarted model, from
//! propagation, presolve or its root LP, says the same.
//!
//! **When it fires.** After the root's cut loop and heuristics, when the share of the root's free
//! integer columns the fixing fixes is at least [`SHARE`], at most [`MAX_RESTARTS`] times.

use crate::mip::RestartLate;
use std::time::Duration;

/// The share of the root's free integer columns the root fixing must fix for a restart.
/// Provisional, not fitted.
pub const SHARE: f64 = 0.2;

/// The share of the free integer columns a racing probe's bounds must fix for a restart on them
/// ([`Options::probing_restart_min_fixed_share`](crate::mip::Options::probing_restart_min_fixed_share)).
/// Provisional, not fitted.
pub const PROBE_SHARE: f64 = 0.2;

/// Restarts per search at most. Provisional, not fitted: it bounds the work spent on root
/// re-solves.
pub const MAX_RESTARTS: u32 = 8;

/// Whether a restart on root fixings may fire `tree` into a tree, `root` being what the
/// solve's first root took ([`RestartLate`]). A restart discards the tree. Until the tree has
/// run for as long as a root takes, that is at most a root's worth of work, and the restart is
/// the root's own, as the published rule has it. Later it fires as `late` says; `flat` tells whether the tree has
/// left the search's bound where its root put it, and is asked only then.
#[must_use]
pub fn due(late: RestartLate, tree: Duration, root: Duration, flat: impl FnOnce() -> bool) -> bool {
    if tree <= root {
        return true;
    }
    match late {
        RestartLate::Always => true,
        RestartLate::Never => false,
        RestartLate::Flat => flat(),
    }
}

/// Whether a root fixing that fixes `fixed` of `free` free integer columns triggers a restart at
/// `share`.
#[must_use]
pub fn triggers(fixed: usize, free: usize, share: f64) -> bool {
    free > 0 && fixed > 0 && fixed as f64 >= share * free as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_young_tree_restarts_and_an_old_one_as_the_rule_says() {
        let (root, young, old) = (
            Duration::from_secs(4),
            Duration::from_secs(4),
            Duration::from_millis(4001),
        );
        for late in [RestartLate::Always, RestartLate::Flat, RestartLate::Never] {
            // A tree no older than its root took: the flat test is not even asked.
            assert!(due(late, young, root, || panic!("asked")), "{late:?}");
        }
        assert!(due(RestartLate::Always, old, root, || false));
        assert!(!due(RestartLate::Never, old, root, || true));
        assert!(due(RestartLate::Flat, old, root, || true));
        assert!(!due(RestartLate::Flat, old, root, || false));
        // At the root itself the tree has not run.
        assert!(due(
            RestartLate::Never,
            Duration::ZERO,
            Duration::ZERO,
            || false
        ));
    }

    #[test]
    fn the_share_is_of_the_free_integer_columns() {
        assert!(triggers(20, 100, 0.2));
        assert!(!triggers(19, 100, 0.2));
        assert!(
            !triggers(0, 0, 0.2),
            "a model with no free integer column never restarts"
        );
        assert!(
            !triggers(0, 100, 0.0),
            "fixing nothing never restarts, whatever the share"
        );
    }
}
