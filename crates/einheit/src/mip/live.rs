//! **Rows that join a running search**: the rows lazy-constraint checks and node separators add
//! after the root, appended to the relaxation every racer solves without a restart.
//!
//! The root's relaxation (the model with the frozen cut pool, ADR 0056: the node LP view is
//! (original model + global cut pool by reference)) stays as published. Rows added later make a new
//! **version** of it: that relaxation with every row added so far appended after its own. Versions
//! form a chain that only grows; each racer moves to the newest at the start of a node, and reads
//! it by shared reference like the root's relaxation, so a version is never changed or freed while
//! the search runs. A node's stored basis is over the version that solved it; a newer version
//! extends it with the new rows' logicals basic, which keeps it dual feasible, as the root's cut
//! loop does with each round's cuts.
//!
//! A version is a whole copy of the relaxation: a search that adds rows pays a model copy per
//! batch, which is why the search adds a node's rows as one batch.

use std::sync::{Mutex, OnceLock, PoisonError};

use crate::lp::Lp;

use crate::mip::cuts::{Cut, with_cuts};

/// One version of the relaxation: the root's, with `rows` live rows appended.
pub(crate) struct Version {
    /// The relaxation.
    pub(crate) lp: Lp,
    /// How many live rows it carries.
    pub(crate) rows: usize,
    next: OnceLock<Box<Version>>,
}

impl Version {
    /// The newest version at or after this one.
    pub(crate) fn newest(&self) -> &Version {
        let mut v = self;
        while let Some(next) = v.next.get() {
            v = next;
        }
        v
    }
}

/// The chain of versions, and the rows added so far.
#[derive(Default)]
pub(crate) struct LiveRows {
    first: OnceLock<Box<Version>>,
    /// Every live row, in the order they joined; held while a new version is built, so versions
    /// join the chain one at a time.
    rows: Mutex<Vec<Cut>>,
}

impl LiveRows {
    /// The newest version; `None` while no row has joined.
    pub(crate) fn newest(&self) -> Option<&Version> {
        self.first.get().map(|v| v.newest())
    }

    /// Append `cuts` to the relaxation: a new version, `base` (the root's relaxation, the same on
    /// every call) with every live row so far and then `cuts`.
    pub(crate) fn push(&self, base: &Lp, cuts: &[Cut]) {
        if cuts.is_empty() {
            return;
        }
        let mut rows = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        rows.extend_from_slice(cuts);
        let version = Box::new(Version {
            lp: with_cuts(base, &rows),
            rows: rows.len(),
            next: OnceLock::new(),
        });
        // The lock is held, so no other version is being linked: the tail's `next` is free.
        let slot = match self.first.get() {
            None => &self.first,
            Some(first) => &first.newest().next,
        };
        if slot.set(version).is_err() {
            unreachable!("versions are linked under the row lock");
        }
    }

    /// Whether a row that joined after the first `from` cuts `x` off by more than `tol` (scaled by
    /// the row's right-hand side).
    pub(crate) fn cuts_off_after(&self, from: usize, x: &[f64], tol: f64) -> bool {
        let rows = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        rows.get(from..)
            .unwrap_or(&[])
            .iter()
            .any(|r| r.violation(x) > tol * (1.0 + r.rhs.abs()))
    }

    /// How many rows have joined.
    pub(crate) fn len(&self) -> usize {
        self.rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::Sense;
    use crate::model::LpBuilder;

    fn base() -> Lp {
        let mut b = LpBuilder::new();
        b.sense(Sense::Maximize);
        let x = b.add_var("x", 1.0, 0.0, 4.0);
        let y = b.add_var("y", 1.0, 0.0, 4.0);
        b.add_constraint("c", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 6.0);
        b.build().unwrap()
    }

    fn cut(rhs: f64) -> Cut {
        Cut {
            cols: vec![0],
            coefs: vec![1.0],
            rhs,
        }
    }

    #[test]
    fn each_batch_is_a_newer_version_holding_every_row_so_far() {
        let live = LiveRows::default();
        let base = base();
        assert!(live.newest().is_none());
        live.push(&base, &[cut(3.0)]);
        let first = live.newest().unwrap();
        assert_eq!((first.rows, first.lp.num_rows()), (1, 2));
        live.push(&base, &[cut(2.0), cut(1.0)]);
        // A racer on the first version reaches the newest from it; the first is unchanged.
        let newest = first.newest();
        assert_eq!((newest.rows, newest.lp.num_rows()), (3, 4));
        assert_eq!(newest.lp.row_upper[1..], [3.0, 2.0, 1.0]);
        assert_eq!(first.lp.num_rows(), 2);
        assert_eq!(live.len(), 3);
        live.push(&base, &[]);
        assert_eq!(live.newest().unwrap().rows, 3);
    }
}
