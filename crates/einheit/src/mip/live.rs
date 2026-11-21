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
//!
//! **Rows can leave** ([`LiveRows::remove_aged`]): a separator's row that no node LP has had
//! binding for a number of nodes is left out of the next version. Each removal starts an
//! **era**. Inside an era the chain only grows, so a basis stored under one of its versions
//! extends to a later one as above. Across eras a stored basis is mapped row by row
//! ([`LiveRows::carry`]): a removed row whose logical is basic in it drops out and leaves a
//! basis of the smaller relaxation with the same duals; one whose logical is nonbasic was
//! binding where the basis was stored, and that node is solved on the last version of the
//! basis's own era, which still has the row.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError, RwLock};

use crate::lp::Model;
use crate::lp::solution::BasisStatus;

use crate::mip::cuts::{Cut, with_cuts};

/// One version of the relaxation: the root's, with the live rows it carries appended.
pub(crate) struct Version {
    /// The relaxation.
    pub(crate) lp: Model,
    /// How many live rows had joined when it was made. It carries all of them in era 0, and
    /// those its era has not removed after that.
    pub(crate) rows: usize,
    /// How many removals came before it ([`LiveRows::remove_aged`]).
    pub(crate) era: u32,
    next: OnceLock<Box<Version>>,
}

impl Version {
    /// A version that joins no chain: a search path's ([`PathRows`]).
    fn standalone(lp: Model, rows: usize) -> Version {
        Version {
            lp,
            rows,
            era: 0,
            next: OnceLock::new(),
        }
    }

    /// The newest version at or after this one.
    pub(crate) fn newest(&self) -> &Version {
        let mut v = self;
        while let Some(next) = v.next.get() {
            v = next;
        }
        v
    }
}

/// The rows an era starts with: the joined rows a removal kept, by join order, and how many
/// rows had joined by then. A version of the era with `rows` joined carries `kept` and then the
/// rows `from..rows`.
#[derive(Debug, Default)]
struct Era {
    kept: Vec<u32>,
    from: usize,
}

impl Era {
    /// How many rows a version of this era carries when `rows` had joined.
    fn carried(&self, rows: usize) -> usize {
        self.kept.len() + (rows - self.from)
    }

    /// The join index of the `k`-th row such a version carries.
    fn id(&self, k: usize) -> usize {
        match self.kept.get(k) {
            Some(&id) => id as usize,
            None => self.from + (k - self.kept.len()),
        }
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
fn lp_bytes(lp: &Model) -> u64 {
    let per_nonzero = (size_of::<usize>() + size_of::<f64>()) as u64;
    let per_line = (3 * size_of::<f64>() + size_of::<usize>()) as u64;
    lp.nnz() as u64 * per_nonzero + (lp.num_cols() + lp.num_rows()) as u64 * per_line
}

/// A row that has joined: the cut, and the nodes no node LP may go without it binding before it
/// leaves again, `0` for a row that never leaves. A separator's row may leave; a lazy check's
/// holds the model's feasible set and never does. A row of the root's cut pool that joins as a
/// live row leaves by its own age ([`Options::root_cut_age`](crate::mip::Options::root_cut_age)).
struct Joined {
    cut: Cut,
    age: u64,
}

/// The chain of versions, and the rows added so far.
#[derive(Default)]
pub(crate) struct LiveRows {
    first: OnceLock<Box<Version>>,
    /// Every live row, in the order they joined; held while a new version is built, so versions
    /// join the chain one at a time.
    rows: Mutex<Vec<Joined>>,
    /// The eras, by number; era 0 starts with no row.
    eras: RwLock<Vec<Era>>,
    /// Per joined row, the search's node count when a node LP last had it binding, or when it
    /// joined.
    marks: RwLock<Vec<AtomicU64>>,
    /// The latest node count a racer reported ([`Self::touch`]): a joining row's mark.
    clock: AtomicU64,
    /// How many rows removals have taken out.
    removed: AtomicU64,
    /// What the versions' relaxations hold, in bytes.
    bytes: AtomicU64,
}

/// A stored basis holds a removed row nonbasic: it does not map onto the newer version
/// ([`LiveRows::carry`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Binding;

impl LiveRows {
    /// The newest version; `None` while no row has joined.
    pub(crate) fn newest(&self) -> Option<&Version> {
        self.first.get().map(|v| v.newest())
    }

    /// The first version; `None` while no row has joined.
    pub(crate) fn first(&self) -> Option<&Version> {
        self.first.get().map(|v| &**v)
    }

    /// Link `version` at the chain's end. The row lock is held by the caller, so no other
    /// version is being linked and the tail's `next` is free.
    fn link(&self, lp: Model, rows: usize, era: u32) {
        self.bytes.fetch_add(lp_bytes(&lp), Ordering::Relaxed);
        let version = Box::new(Version {
            lp,
            rows,
            era,
            next: OnceLock::new(),
        });
        let slot = match self.first.get() {
            None => &self.first,
            Some(first) => &first.newest().next,
        };
        if slot.set(version).is_err() {
            unreachable!("versions are linked under the row lock");
        }
    }

    /// Append `cuts` to the relaxation: a new version, `base` (the root's relaxation, the same on
    /// every call) with every live row the newest version carries and then `cuts`; `age` is how
    /// many nodes they may go without a node LP having them binding before they leave again
    /// ([`Self::remove_aged`]), `0` for rows that never leave. Returns how many rows had joined
    /// before these: a caller on the version with that many rows, in the newest era, knows its
    /// rows follow directly.
    pub(crate) fn push(&self, base: &Model, cuts: &[Cut], age: u64) -> usize {
        let mut rows = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        let before = rows.len();
        if cuts.is_empty() {
            return before;
        }
        rows.extend(cuts.iter().map(|cut| Joined {
            cut: cut.clone(),
            age,
        }));
        let now = self.clock.load(Ordering::Relaxed);
        self.marks
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(cuts.iter().map(|_| AtomicU64::new(now)));
        let mut eras = self.eras.write().unwrap_or_else(PoisonError::into_inner);
        if eras.is_empty() {
            eras.push(Era::default());
        }
        let era = eras.len() - 1;
        let lp = with_cuts(base, &carried_cuts(&eras[era], &rows));
        drop(eras);
        self.link(
            lp,
            rows.len(),
            u32::try_from(era).expect("eras outgrew u32"),
        );
        before
    }

    /// A node LP over `version` ended with the basis whose row statuses are `status` (the
    /// version's live rows, in its order) when the search had counted `now` nodes: mark the rows
    /// it has binding. A mark younger than `every` nodes is left as it is, so that the racers do
    /// not write one row's mark at every node.
    pub(crate) fn touch(&self, version: &Version, status: &[BasisStatus], now: u64, every: u64) {
        self.clock.fetch_max(now, Ordering::Relaxed);
        let eras = self.eras.read().unwrap_or_else(PoisonError::into_inner);
        let marks = self.marks.read().unwrap_or_else(PoisonError::into_inner);
        let era = &eras[version.era as usize];
        for (k, s) in status.iter().enumerate() {
            if *s != BasisStatus::Basic {
                let mark = &marks[era.id(k)];
                if mark.load(Ordering::Relaxed) + every <= now {
                    mark.store(now, Ordering::Relaxed);
                }
            }
        }
    }

    /// Leave out of the relaxation the removable rows that no node LP has had binding for their
    /// age in nodes, counted at `now`: a new version without them, which starts an era. Nothing
    /// is removed when fewer than `least` rows are that old. Returns how many rows left.
    pub(crate) fn remove_aged(&self, base: &Model, now: u64, least: usize) -> usize {
        let rows = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        let mut eras = self.eras.write().unwrap_or_else(PoisonError::into_inner);
        let Some(era) = eras.last() else { return 0 };
        let marks = self.marks.read().unwrap_or_else(PoisonError::into_inner);
        let old = |id: usize| {
            let age = rows[id].age;
            age > 0 && marks[id].load(Ordering::Relaxed) + age <= now
        };
        let carried = era.carried(rows.len());
        let gone = (0..carried).filter(|&k| old(era.id(k))).count();
        if gone == 0 || gone < least {
            return 0;
        }
        let kept: Vec<u32> = (0..carried)
            .map(|k| era.id(k))
            .filter(|&id| !old(id))
            .map(|id| u32::try_from(id).expect("live rows outgrew u32"))
            .collect();
        drop(marks);
        eras.push(Era {
            kept,
            from: rows.len(),
        });
        let era = eras.len() - 1;
        let lp = with_cuts(base, &carried_cuts(&eras[era], &rows));
        drop(eras);
        self.removed.fetch_add(gone as u64, Ordering::Relaxed);
        self.link(
            lp,
            rows.len(),
            u32::try_from(era).expect("eras outgrew u32"),
        );
        gone
    }

    /// Map `basis`, stored under a version of the era `from` over a relaxation whose first
    /// `fixed` variables are the columns and the root relaxation's rows, onto `to`, a version of
    /// a later era: a row both carry keeps its status, a row only `to` carries enters basic, and
    /// a row `to` no longer carries drops out when its logical is basic.
    ///
    /// # Errors
    /// [`Binding`] when the basis has a row nonbasic that `to` no longer carries; `basis` is
    /// then left as it was.
    pub(crate) fn carry(
        &self,
        basis: &mut Vec<BasisStatus>,
        fixed: usize,
        from: u32,
        to: &Version,
    ) -> Result<(), Binding> {
        let eras = self.eras.read().unwrap_or_else(PoisonError::into_inner);
        let (old, new) = (&eras[from as usize], &eras[to.era as usize]);
        let had = basis.len() - fixed;
        let want = new.carried(to.rows);
        let mut out = Vec::with_capacity(want);
        // Both row lists ascend by join index: one merge.
        let mut k = 0;
        for at in 0..want {
            let id = new.id(at);
            while k < had && old.id(k) < id {
                if basis[fixed + k] != BasisStatus::Basic {
                    return Err(Binding);
                }
                k += 1;
            }
            if k < had && old.id(k) == id {
                out.push(basis[fixed + k]);
                k += 1;
            } else {
                out.push(BasisStatus::Basic);
            }
        }
        if basis[fixed + k..].iter().any(|s| *s != BasisStatus::Basic) {
            return Err(Binding);
        }
        basis.truncate(fixed);
        basis.extend(out);
        Ok(())
    }

    /// The last version of the era `era`: the one with every row a basis of that era can hold.
    pub(crate) fn last_of(&self, era: u32) -> Option<&Version> {
        let mut v: &Version = self.first.get()?;
        while let Some(next) = v.next.get() {
            if next.era > era {
                break;
            }
            v = next;
        }
        (v.era == era).then_some(v)
    }

    /// Whether a row that joined after the first `from` cuts `x` off by more than `tol` (scaled by
    /// the row's right-hand side).
    pub(crate) fn cuts_off_after(&self, from: usize, x: &[f64], tol: f64) -> bool {
        let rows = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        rows.get(from..)
            .unwrap_or(&[])
            .iter()
            .any(|r| r.cut.violation(x) > tol * (1.0 + r.cut.rhs.abs()))
    }

    /// What the versions' relaxations hold, in bytes: every version is a whole copy, and none is
    /// freed while the search runs.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    /// How many rows have joined, the removed ones among them.
    pub(crate) fn len(&self) -> usize {
        self.rows
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// How many rows removals have taken out.
    pub(crate) fn removed(&self) -> u64 {
        self.removed.load(Ordering::Relaxed)
    }
}

/// The cuts a version of `era` carries once every row in `rows` has joined, in its order.
fn carried_cuts(era: &Era, rows: &[Joined]) -> Vec<Cut> {
    (0..era.carried(rows.len()))
        .map(|k| rows[era.id(k)].cut.clone())
        .collect()
}

/// One search path's relaxation when the root's pool rows leave and return per path
/// ([`Options::root_cut_path_age`](crate::mip::Options::root_cut_path_age)): the root's
/// relaxation without the pool (`base`) with the pool rows `ids` appended, in pool order.
pub(crate) struct PathVersion {
    /// The relaxation, a [`Version`] so that a racer reads it as it reads a live version.
    pub(crate) version: Version,
    /// The pool rows it carries, ascending.
    pub(crate) ids: Box<[u32]>,
    /// Its number, which a stored basis names ([`crate::mip::tree::PackedBasis::path`]).
    pub(crate) id: u32,
}

/// The root's frozen cut pool when its rows leave and return per search path: the pool, and the
/// versions of the relaxation the paths are on, one per distinct set of pool rows. Version 0
/// carries the whole pool and is the relaxation the root solved, row for row. A version is
/// made once per set, found again by its set, and kept until the search ends, so a reference to
/// it lives as long as the search; the versions are capped in number by their slots and in
/// bytes by the caller's room.
pub(crate) struct PathRows {
    cuts: Box<[Cut]>,
    slots: Box<[OnceLock<Box<PathVersion>>]>,
    index: Mutex<HashMap<Box<[u32]>, u32>>,
    bytes: AtomicU64,
}

impl PathRows {
    /// The pool `cuts` over the relaxation `base`, with version 0 (every pool row) made, and room
    /// for `cap` versions in all.
    pub(crate) fn new(base: &Model, cuts: Vec<Cut>, cap: usize) -> PathRows {
        let all: Box<[u32]> = (0..u32::try_from(cuts.len()).expect("pool outgrew u32")).collect();
        let lp = with_cuts(base, &cuts);
        let bytes = lp_bytes(&lp);
        let first = Box::new(PathVersion {
            version: Version::standalone(lp, cuts.len()),
            ids: all.clone(),
            id: 0,
        });
        let slots: Box<[OnceLock<Box<PathVersion>>]> =
            (0..cap.max(1)).map(|_| OnceLock::new()).collect();
        if slots[0].set(first).is_err() {
            unreachable!("the slots were just made");
        }
        let mut index = HashMap::new();
        index.insert(all, 0);
        PathRows {
            cuts: cuts.into_boxed_slice(),
            slots,
            index: Mutex::new(index),
            bytes: AtomicU64::new(bytes),
        }
    }

    /// The pool.
    pub(crate) fn cuts(&self) -> &[Cut] {
        &self.cuts
    }

    /// Version `id`, when it was made.
    pub(crate) fn get(&self, id: u32) -> Option<&PathVersion> {
        self.slots.get(id as usize)?.get().map(|v| &**v)
    }

    /// The version that carries exactly the pool rows `ids` (ascending), made over `base` when
    /// no version carries them yet and `room` allows its bytes and a slot is free; `None`
    /// otherwise.
    pub(crate) fn get_or_make(
        &self,
        base: &Model,
        ids: &[u32],
        room: impl Fn(u64) -> bool,
    ) -> Option<&PathVersion> {
        let mut index = self.index.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&id) = index.get(ids) {
            return self.get(id);
        }
        let id = index.len();
        if id >= self.slots.len() || !room(self.bytes.load(Ordering::Relaxed)) {
            return None;
        }
        let cuts: Vec<Cut> = ids.iter().map(|&k| self.cuts[k as usize].clone()).collect();
        let lp = with_cuts(base, &cuts);
        self.bytes.fetch_add(lp_bytes(&lp), Ordering::Relaxed);
        let id32 = u32::try_from(id).expect("path versions outgrew u32");
        let version = Box::new(PathVersion {
            version: Version::standalone(lp, ids.len()),
            ids: ids.into(),
            id: id32,
        });
        if self.slots[id].set(version).is_err() {
            unreachable!("slots are filled under the index lock, in order");
        }
        index.insert(ids.into(), id32);
        drop(index);
        self.get(id32)
    }

    /// How many versions were made.
    pub(crate) fn len(&self) -> usize {
        self.index
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::Sense;
    use crate::model::ModelBuilder;

    fn base() -> Model {
        let mut b = ModelBuilder::new();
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
        live.push(&base, &[cut(3.0)], 200);
        let first = live.newest().unwrap();
        assert_eq!((first.rows, first.lp.num_rows()), (1, 2));
        live.push(&base, &[cut(2.0), cut(1.0)], 200);
        // A racer on the first version reaches the newest from it; the first is unchanged.
        let newest = first.newest();
        assert_eq!((newest.rows, newest.lp.num_rows()), (3, 4));
        assert_eq!(newest.lp.row_upper[1..], [3.0, 2.0, 1.0]);
        assert_eq!(first.lp.num_rows(), 2);
        assert_eq!(live.len(), 3);
        live.push(&base, &[], 200);
        assert_eq!(live.newest().unwrap().rows, 3);
    }

    /// Every version is counted as a whole copy, and the versions have room while they hold
    /// less than an eighth of the memory limit.
    #[test]
    fn the_versions_count_their_bytes_against_a_share_of_the_limit() {
        let live = LiveRows::default();
        let base = base();
        assert_eq!(live.bytes(), 0);
        live.push(&base, &[cut(3.0)], 200);
        let one = live.bytes();
        assert_eq!(one, lp_bytes(&live.newest().unwrap().lp));
        live.push(&base, &[cut(2.0)], 200);
        assert_eq!(live.bytes(), one + lp_bytes(&live.newest().unwrap().lp));
        assert!(room(one, Some(8 * one + 8)));
        assert!(!room(one, Some(8 * one)));
        assert!(room(UNLIMITED_ROOM - 1, None));
        assert!(!room(UNLIMITED_ROOM, None));
    }

    use BasisStatus::{Basic, NonbasicLower as Lower};

    /// The right-hand sides of the live rows `version` carries, in its order: the base has one
    /// row, and every test cut has its own right-hand side.
    fn carried_rhs(version: &Version) -> Vec<f64> {
        version.lp.row_upper[1..].to_vec()
    }

    /// A row no node LP has had binding for the age leaves; one a node LP marked stays, and so
    /// does a row that is not removable. The removal starts an era, and rows that join after
    /// it follow the kept ones.
    #[test]
    fn an_aged_row_leaves_and_a_marked_or_fixed_one_stays() {
        let live = LiveRows::default();
        let base = base();
        live.push(&base, &[cut(3.0), cut(2.0)], 200);
        live.push(&base, &[cut(1.0)], 0);
        let v = live.newest().unwrap();
        assert_eq!((v.era, v.rows), (0, 3));
        // At node 100 a node LP has the second row binding; the others have their join mark, 0.
        live.touch(v, &[Basic, Lower, Basic], 100, 1);
        // Nothing is 200 nodes old at node 150.
        assert_eq!(live.remove_aged(&base, 150, 1), 0);
        assert_eq!(live.newest().unwrap().era, 0);
        // At node 250 the first row is; the second was marked at 100, the third is not removable.
        assert_eq!(live.remove_aged(&base, 250, 1), 1);
        let newer = live.newest().unwrap();
        assert_eq!((newer.era, newer.rows), (1, 3));
        assert_eq!(carried_rhs(newer), [2.0, 1.0]);
        assert_eq!(live.removed(), 1);
        // The older version is unchanged, and it is the last of its era.
        assert_eq!(carried_rhs(v), [3.0, 2.0, 1.0]);
        assert!(std::ptr::eq(live.last_of(0).unwrap(), v));
        assert!(std::ptr::eq(live.last_of(1).unwrap(), newer));
        // A row that joins now follows the kept ones, and takes the clock as its mark.
        live.push(&base, &[cut(0.5)], 200);
        let newest = live.newest().unwrap();
        assert_eq!((newest.era, newest.rows), (1, 4));
        assert_eq!(carried_rhs(newest), [2.0, 1.0, 0.5]);
        assert_eq!(live.len(), 4);
        // Fewer old rows than the least asked for: nothing leaves.
        assert_eq!(live.remove_aged(&base, 10_000, 3), 0);
        assert_eq!(live.remove_aged(&base, 10_000, 2), 2);
        assert_eq!(carried_rhs(live.newest().unwrap()), [1.0]);
    }

    /// A young mark is not written again: a row marked at node 100 keeps that mark at node 104
    /// under a step of 8, and takes node 108.
    #[test]
    fn a_mark_is_written_once_a_step() {
        let live = LiveRows::default();
        let base = base();
        live.push(&base, &[cut(3.0)], 200);
        let v = live.newest().unwrap();
        live.touch(v, &[Lower], 100, 8);
        live.touch(v, &[Lower], 104, 8);
        // Marked at 100: 200 nodes old at 300.
        assert_eq!(live.remove_aged(&base, 299, 1), 0);
        live.touch(v, &[Lower], 108, 8);
        assert_eq!(live.remove_aged(&base, 300, 1), 0);
        assert_eq!(live.remove_aged(&base, 308, 1), 1);
    }

    /// A stored basis is carried across a removal row by row: a kept row keeps its status, a
    /// removed row with a basic logical drops out, a row that joined later enters basic; a
    /// removed row with a nonbasic logical refuses the basis and leaves it as it was.
    /// A path version is made once per set of pool rows and found again by it; version 0 carries
    /// the whole pool, a set past the slots or the room makes none.
    #[test]
    fn a_path_version_is_made_once_per_set() {
        let base = base();
        let paths = PathRows::new(&base, vec![cut(3.0), cut(2.0), cut(1.0)], 3);
        let all = paths.get(0).unwrap();
        assert_eq!(
            (&*all.ids, carried_rhs(&all.version)),
            (&[0, 1, 2][..], vec![3.0, 2.0, 1.0])
        );
        let two = paths.get_or_make(&base, &[0, 2], |_| true).unwrap();
        assert_eq!((two.id, carried_rhs(&two.version)), (1, vec![3.0, 1.0]));
        assert_eq!(paths.get_or_make(&base, &[0, 2], |_| true).unwrap().id, 1);
        assert!(paths.get_or_make(&base, &[1], |_| false).is_none());
        assert_eq!(paths.get_or_make(&base, &[1], |_| true).unwrap().id, 2);
        assert!(paths.get_or_make(&base, &[2], |_| true).is_none());
        assert_eq!(paths.len(), 3);
    }

    /// Rows that joined with different ages leave at their own: a row of age 50 is gone by node
    /// 60, one of age 200 joined beside it stays, and one of age 0 never leaves.
    #[test]
    fn each_row_leaves_at_its_own_age() {
        let live = LiveRows::default();
        let base = base();
        live.push(&base, &[cut(3.0)], 50);
        live.push(&base, &[cut(2.0)], 200);
        live.push(&base, &[cut(1.0)], 0);
        assert_eq!(live.remove_aged(&base, 49, 1), 0);
        assert_eq!(live.remove_aged(&base, 60, 1), 1);
        assert_eq!(carried_rhs(live.newest().unwrap()), vec![2.0, 1.0]);
        assert_eq!(live.remove_aged(&base, 10_000, 1), 1);
        assert_eq!(carried_rhs(live.newest().unwrap()), vec![1.0]);
    }

    #[test]
    fn a_basis_is_carried_across_a_removal_unless_a_removed_row_binds() {
        let live = LiveRows::default();
        let base = base();
        // Two columns and the base's row are the fixed part.
        let fixed = 3;
        live.push(&base, &[cut(3.0), cut(2.0), cut(1.0)], 200);
        let old = live.newest().unwrap();
        live.touch(old, &[Basic, Lower, Basic], 300, 1);
        assert_eq!(live.remove_aged(&base, 400, 1), 2);
        live.push(&base, &[cut(0.5)], 200);
        let newest = live.newest().unwrap();
        assert_eq!(carried_rhs(newest), [2.0, 0.5]);

        // Stored when only two rows had joined, the removed first one slack.
        let mut basis = vec![Lower, Basic, Lower, Basic, Lower];
        assert_eq!(live.carry(&mut basis, fixed, 0, newest), Ok(()));
        assert_eq!(basis, [Lower, Basic, Lower, Lower, Basic]);

        // Stored over all three rows with the removed third one binding: refused, untouched.
        let mut bound = vec![Lower, Basic, Lower, Basic, Lower, Lower];
        let before = bound.clone();
        assert_eq!(live.carry(&mut bound, fixed, 0, newest), Err(Binding));
        assert_eq!(bound, before);
        // Its node is solved on the last version of its era, which the basis fits as stored.
        let last = live.last_of(0).unwrap();
        assert_eq!(bound.len(), fixed + carried_rhs(last).len());

        // A basis of the root's relaxation alone carries with every live row basic.
        let mut root = vec![Lower, Basic, Lower];
        assert_eq!(live.carry(&mut root, fixed, 0, newest), Ok(()));
        assert_eq!(root, [Lower, Basic, Lower, Basic, Basic]);
    }
}
