//! **What a heuristics job carries**: the data a primal heuristic may read, and for each item
//! whether the heuristic takes it **pinned** (copied into the job when a racer posts it) or
//! **live** (read from the search when the job runs).
//!
//! The rule for choosing: pin what newer information would make worse, read live what it makes
//! better. A job's own node point is pinned by nature: it is the point the job was posted for. A
//! RINS centre is live, because the newest incumbent is the better centre: pinning it at post time
//! measured two to three times slower on a model whose wall is the chain of sub-MIP improvements.
//!
//! Every heuristic is also one of two kinds. A **deferred** heuristic is one whose cost the tree
//! should not wait for: with more than one thread a racer posts it to the heuristics queue and
//! goes on, and with one thread the racer runs it between its nodes. A **local** heuristic is
//! cheap enough to run inline, and it blocks the racer that runs it by design.
//!
//! [`BUILTIN`] is each built-in heuristic's declaration, with the reason for each choice.

pub use einheit_plugin_sdk::mip::{Carry, HeurKind, JobItem};

/// A heuristic's declaration: its kind, and each item it reads with when it reads it, and why.
#[derive(Debug, Clone, Copy)]
pub struct Declaration {
    /// The heuristic's name, as an incumbent's finder names it.
    pub name: &'static str,
    pub kind: HeurKind,
    /// The items it reads: each item, when it reads it, and why.
    pub items: &'static [(JobItem, Carry, &'static str)],
}

impl Declaration {
    /// How the heuristic reads `item`, or `None` when it does not read it.
    #[must_use]
    pub fn carry(&self, item: JobItem) -> Option<Carry> {
        self.items
            .iter()
            .find(|(i, _, _)| *i == item)
            .map(|&(_, c, _)| c)
    }
}

const POSTED: &str = "the point the job was posted for";
const NEWEST_BEATS: &str = "a newer incumbent only tightens what a new point must beat";

/// The built-in heuristics' declarations.
pub const BUILTIN: &[Declaration] = &[
    Declaration {
        name: "sub-mip",
        kind: HeurKind::Deferred,
        items: &[
            (JobItem::NodePoint, Carry::Pinned, POSTED),
            (
                JobItem::SearchPoint,
                Carry::Live,
                "the newest incumbent is the better RINS centre; pinning it measured 2-3x slower",
            ),
            (JobItem::Incumbent, Carry::Live, NEWEST_BEATS),
            (
                JobItem::Budget,
                Carry::Live,
                "a share of the time left when it runs, not when it was posted",
            ),
            (JobItem::Cutoff, Carry::Live, NEWEST_BEATS),
        ],
    },
    Declaration {
        name: "crossover",
        kind: HeurKind::Deferred,
        items: &[
            (
                JobItem::Incumbent,
                Carry::Live,
                "it pairs the newest incumbent with the pool",
            ),
            (
                JobItem::SolutionPool,
                Carry::Live,
                "each pair runs once per incumbent, newest first",
            ),
            (
                JobItem::Budget,
                Carry::Live,
                "a share of the time left when it runs",
            ),
            (JobItem::Cutoff, Carry::Live, NEWEST_BEATS),
        ],
    },
    Declaration {
        name: "proximity",
        kind: HeurKind::Deferred,
        items: &[
            (
                JobItem::SearchPoint,
                Carry::Live,
                "it searches nearest the newest incumbent for a better one",
            ),
            (JobItem::Incumbent, Carry::Live, NEWEST_BEATS),
            (
                JobItem::Budget,
                Carry::Live,
                "a share of the time left when it runs",
            ),
        ],
    },
    Declaration {
        name: "pump",
        kind: HeurKind::Deferred,
        items: &[
            (
                JobItem::RootPoint,
                Carry::Pinned,
                "it rounds from the root LP's point",
            ),
            (
                JobItem::NodeBasis,
                Carry::Pinned,
                "the root's basis, to re-solve its projections warm",
            ),
            (
                JobItem::Incumbent,
                Carry::Live,
                "it stops once any point exists",
            ),
        ],
    },
    Declaration {
        name: "feasibility-jump",
        kind: HeurKind::Deferred,
        items: &[(
            JobItem::Incumbent,
            Carry::Live,
            "it searches only while no point exists",
        )],
    },
    Declaration {
        name: "tempering",
        kind: HeurKind::Deferred,
        items: &[(JobItem::Cutoff, Carry::Live, NEWEST_BEATS)],
    },
    Declaration {
        name: "fix-propagate",
        kind: HeurKind::Local,
        items: &[
            (
                JobItem::RootPoint,
                Carry::Pinned,
                "it walks from the root's cut point",
            ),
            (
                JobItem::Incumbent,
                Carry::Live,
                "it runs only while no point exists",
            ),
        ],
    },
    Declaration {
        name: "dive",
        kind: HeurKind::Local,
        items: &[
            (JobItem::NodePoint, Carry::Pinned, POSTED),
            (
                JobItem::NodeBasis,
                Carry::Pinned,
                "the node's basis, to re-solve warm",
            ),
            (
                JobItem::NodeBounds,
                Carry::Pinned,
                "it dives inside the node's box",
            ),
        ],
    },
    Declaration {
        name: "rounding",
        kind: HeurKind::Local,
        items: &[(JobItem::NodePoint, Carry::Pinned, POSTED)],
    },
];

/// The built-in heuristic named `name`'s declaration.
#[must_use]
pub fn builtin(name: &str) -> Option<&'static Declaration> {
    BUILTIN.iter().find(|d| d.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every built-in names each item at most once, and gives a reason for each.
    #[test]
    fn each_declaration_names_an_item_once_with_a_reason() {
        for d in BUILTIN {
            for (k, (item, _, why)) in d.items.iter().enumerate() {
                assert!(!why.is_empty(), "{}: {}", d.name, item.as_str());
                assert!(
                    d.items[..k].iter().all(|(i, _, _)| i != item),
                    "{} names {} twice",
                    d.name,
                    item.as_str()
                );
            }
        }
        assert_eq!(BUILTIN.len(), {
            let mut names: Vec<_> = BUILTIN.iter().map(|d| d.name).collect();
            names.sort_unstable();
            names.dedup();
            names.len()
        });
    }

    /// The queue's heuristics read the RINS centre live: pinning it measured slower.
    #[test]
    fn the_rins_centre_is_read_live() {
        let sub = builtin("sub-mip").unwrap();
        assert_eq!(sub.carry(JobItem::SearchPoint), Some(Carry::Live));
        assert_eq!(sub.carry(JobItem::NodePoint), Some(Carry::Pinned));
        assert_eq!(sub.kind, HeurKind::Deferred);
        assert_eq!(builtin("dive").unwrap().kind, HeurKind::Local);
    }
}
