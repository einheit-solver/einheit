//! The heuristics' time budget ([`Options::heuristic_budget_share`](crate::mip::Options::heuristic_budget_share)).
//!
//! Every heuristic that runs beside the tree is an *arm*: the built-in sub-MIP that node jobs
//! run, Local-MIP from each new incumbent, and each plugin heuristic. An arm may spend a share of
//! the time the racers spend on the tree, scaled by its success: with `c` calls that found `f`
//! incumbents, its allowance is `share · tree time · (1 + 10 · (f + 1) / (c + 1))`, and it runs
//! while it has spent less. An arm that never finds keeps about the share; one that finds at
//! every call may spend up to eleven times it. An arm that has never run may run once. It is an
//! effort quota scaled by the arm's success ratio, measured in wall time: the one unit every
//! heuristic shares, plugins that solve no LP included. Work at the root is not charged: the
//! budget covers what runs beside the tree.
//!
//! Every counter is an atomic the racers update without a lock.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The arm the node jobs run: the sub-MIP from a node's point, with the proximity search and
/// crossover after it.
pub(crate) const SUB_MIP: usize = 0;

/// The arm Local-MIP runs on, from each new incumbent.
pub(crate) const LOCAL_MIP: usize = 1;

/// The first plugin heuristic's arm; the others follow in their order.
pub(crate) const PLUGINS: usize = 2;

/// How much more than the base share an arm that finds at every call may spend: the weight of
/// the success ratio in the quota.
const SUCCESS_WEIGHT: f64 = 10.0;

/// One heuristic's account.
#[derive(Default)]
struct Arm {
    calls: AtomicU64,
    spent_ns: AtomicU64,
    found: AtomicU64,
}

/// The time the racers spent on the tree, and what each arm spent beside it.
pub(crate) struct Ledger {
    /// The share of the tree's time the arms may spend; `0` lets every arm run.
    share: f64,
    tree_ns: AtomicU64,
    arms: Box<[Arm]>,
}

/// One arm's account as [`Ledger::account`] reads it: calls, seconds spent, incumbents found.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Account {
    pub(crate) calls: u64,
    pub(crate) secs: f64,
    pub(crate) found: u64,
}

impl Ledger {
    /// A ledger for `arms` arms (the sub-MIP's and one per plugin heuristic) at `share` of the
    /// tree's time.
    pub(crate) fn new(share: f64, arms: usize) -> Self {
        Ledger {
            share: share.max(0.0),
            tree_ns: AtomicU64::new(0),
            arms: (0..arms).map(|_| Arm::default()).collect(),
        }
    }

    /// Whether the budget is on.
    pub(crate) fn on(&self) -> bool {
        self.share > 0.0
    }

    /// Time a racer spent on the tree.
    pub(crate) fn add_tree(&self, d: Duration) {
        self.tree_ns.fetch_add(nanos(d), Ordering::Relaxed);
    }

    /// Whether `arm` may run now: always with the budget off, once before its first call, and
    /// then while it has spent less than its allowance.
    pub(crate) fn allows(&self, arm: usize) -> bool {
        if !self.on() {
            return true;
        }
        let Some(a) = self.arms.get(arm) else {
            return true;
        };
        let calls = a.calls.load(Ordering::Relaxed);
        if calls == 0 {
            return true;
        }
        let found = a.found.load(Ordering::Relaxed);
        let tree = self.tree_ns.load(Ordering::Relaxed) as f64;
        let success = (found + 1) as f64 / (calls + 1) as f64;
        let allowance = self.share * tree * (1.0 + SUCCESS_WEIGHT * success);
        (a.spent_ns.load(Ordering::Relaxed) as f64) < allowance
    }

    /// Charge `arm` one call that took `d` and found an incumbent or not.
    pub(crate) fn charge(&self, arm: usize, d: Duration, found: bool) {
        let Some(a) = self.arms.get(arm) else {
            return;
        };
        a.calls.fetch_add(1, Ordering::Relaxed);
        a.spent_ns.fetch_add(nanos(d), Ordering::Relaxed);
        a.found.fetch_add(u64::from(found), Ordering::Relaxed);
    }

    /// `arm`'s account.
    pub(crate) fn account(&self, arm: usize) -> Account {
        self.arms
            .get(arm)
            .map_or_else(Account::default, |a| Account {
                calls: a.calls.load(Ordering::Relaxed),
                secs: a.spent_ns.load(Ordering::Relaxed) as f64 * 1e-9,
                found: a.found.load(Ordering::Relaxed),
            })
    }

    /// The racers' time on the tree, in seconds.
    pub(crate) fn tree_secs(&self) -> f64 {
        self.tree_ns.load(Ordering::Relaxed) as f64 * 1e-9
    }
}

fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    /// An arm runs once, then while it spent less than its share of the tree's time, and an arm
    /// that finds incumbents keeps more of its share than one that finds nothing.
    #[test]
    fn an_arm_spends_its_share_of_the_tree_scaled_by_success() {
        let ledger = Ledger::new(0.1, 2);
        assert!(ledger.allows(SUB_MIP), "an arm that never ran may run");
        ledger.charge(SUB_MIP, 10 * MS, false);
        ledger.charge(1, 10 * MS, true);
        assert!(!ledger.allows(SUB_MIP), "no tree time yet");
        // 10 ms on the tree: the miss may spend 0.1 · 10 · (1 + 10 · 1/2) = 6 ms, the find
        // 0.1 · 10 · (1 + 10 · 2/2) = 11 ms.
        ledger.add_tree(10 * MS);
        assert!(!ledger.allows(SUB_MIP), "10 ms spent of 6");
        assert!(ledger.allows(1), "10 ms spent of 11");
        ledger.add_tree(10 * MS);
        assert!(ledger.allows(SUB_MIP), "10 ms spent of 12");
        assert_eq!(
            ledger.account(1),
            Account {
                calls: 1,
                secs: 0.01,
                found: 1
            }
        );
    }

    /// With the budget off every arm runs, however much it spent.
    #[test]
    fn with_the_budget_off_every_arm_runs() {
        let ledger = Ledger::new(0.0, 1);
        ledger.charge(SUB_MIP, 10 * MS, false);
        assert!(!ledger.on());
        assert!(ledger.allows(SUB_MIP));
    }
}
