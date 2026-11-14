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
//! batch, which is why the search adds a node's rows as one batch. [`LiveRows::bytes`] counts
//! what the versions hold, and the search stops separating below the root once they hold their
//! share of its memory ([`room`]).

use std::sync::atomic::{AtomicU64, Ordering};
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

/// The versions may hold at most `1 / SHARE` of the search's memory limit before separation
/// below the root stops making more: the share the memory watch itself keeps in reserve. A
/// safety bound, not fitted.
const SHARE: u64 = 8;

/// What the versions may hold where no memory limit is known, in bytes. A safety bound, not
/// fitted.
const UNLIMITED_ROOM: u64 = 1 << 30;

/// Whether versions holding `held` bytes leave room for another under the memory limit `limit`
/// (`None` where none is known): they do below `limit / SHARE`.
pub(crate) fn room(held: u64, limit: Option<u64>) -> bool {
    held < limit.map_or(UNLIMITED_ROOM, |bytes| bytes / SHARE)
}

/// The bytes a relaxation's arrays hold: an index and a value per nonzero, and the bounds, cost
/// and offsets of its columns and rows.
fn lp_bytes(lp: &Lp) -> u64 {
    let per_nonzero = (size_of::<usize>() + size_of::<f64>()) as u64;
    let per_line = (3 * size_of::<f64>() + size_of::<usize>()) as u64;
    lp.nnz() as u64 * per_nonzero + (lp.num_cols() + lp.num_rows()) as u64 * per_line
}

/// The chain of versions, and the rows added so far.
#[derive(Default)]
pub(crate) struct LiveRows {
    first: OnceLock<Box<Version>>,
    /// Every live row, in the order they joined; held while a new version is built, so versions
    /// join the chain one at a time.
    rows: Mutex<Vec<Cut>>,
    /// What the versions' relaxations hold, in bytes.
    bytes: AtomicU64,
}

impl LiveRows {
    /// The newest version; `None` while no row has joined.
    pub(crate) fn newest(&self) -> Option<&Version> {
        self.first.get().map(|v| v.newest())
    }

    /// Append `cuts` to the relaxation: a new version, `base` (the root's relaxation, the same on
    /// every call) with every live row so far and then `cuts`. Returns how many rows had joined
    /// before these: a caller on the version with that many rows knows its rows follow directly.
    pub(crate) fn push(&self, base: &Lp, cuts: &[Cut]) -> usize {
        let mut rows = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        let before = rows.len();
        if cuts.is_empty() {
            return before;
        }
        rows.extend_from_slice(cuts);
        let lp = with_cuts(base, &rows);
        self.bytes.fetch_add(lp_bytes(&lp), Ordering::Relaxed);
        let version = Box::new(Version {
            lp,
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
        before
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

    /// What the versions' relaxations hold, in bytes: every version is a whole copy, and none is
    /// freed while the search runs.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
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

    /// Every version is counted as a whole copy, and the versions have room while they hold
    /// less than an eighth of the memory limit.
    #[test]
    fn the_versions_count_their_bytes_against_a_share_of_the_limit() {
        let live = LiveRows::default();
        let base = base();
        assert_eq!(live.bytes(), 0);
        live.push(&base, &[cut(3.0)]);
        let one = live.bytes();
        assert_eq!(one, lp_bytes(&live.newest().unwrap().lp));
        live.push(&base, &[cut(2.0)]);
        assert_eq!(live.bytes(), one + lp_bytes(&live.newest().unwrap().lp));
        assert!(room(one, Some(8 * one + 8)));
        assert!(!room(one, Some(8 * one)));
        assert!(room(UNLIMITED_ROOM - 1, None));
        assert!(!room(UNLIMITED_ROOM, None));
    }
}
