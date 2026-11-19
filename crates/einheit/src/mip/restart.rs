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

/// The share of the root's free integer columns the root fixing must fix for a restart.
/// Provisional, not fitted.
pub const SHARE: f64 = 0.2;

/// The share of the free integer columns a racing probe's bounds must fix for a restart on them
/// ([`Options::probing_restart_share`](crate::mip::Options::probing_restart_share)).
/// Provisional, not fitted.
pub const PROBE_SHARE: f64 = 0.2;

/// Restarts per search at most. Provisional, not fitted: it bounds the work spent on root
/// re-solves.
pub const MAX_RESTARTS: u32 = 8;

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
