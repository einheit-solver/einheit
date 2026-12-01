//! The heuristics queue: a fixed set of slots holding the most valuable jobs, worst evicted.
//!
//! Every slot carries its job's value in a packed atomic array, so finding the worst slot (to
//! post into) or the best (to take from) is one scan of contiguous atomics: at the queue's size,
//! tens of nanoseconds. A thread claims a slot by a compare-and-swap of its value to a reserved
//! mark, moves the job in or out, and publishes the slot's new value; no thread ever waits for
//! another, and a claim that loses its race scans again. The job behind a claimed slot is only
//! touched by the claiming thread, so its lock is never contended.
//!
//! A post always succeeds: into an empty slot, or over the least valuable job, which is dropped.
//! When the queue is full and the new job is worth no more than every job in it, the new job is
//! the one dropped, without being built.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// An empty slot: below every value, so a post takes it first.
const EMPTY: u64 = 0xfff0_0000_0000_0000; // −∞
/// A slot a thread has claimed and is changing: a NaN no value can be.
const CLAIMED: u64 = 0x7ff8_dead_beef_0001;

/// What a post did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Posted {
    /// The job took an empty slot.
    Added,
    /// The job replaced the least valuable job, which was dropped.
    Evicted,
    /// The queue was full of jobs worth at least as much: the new job was dropped.
    Dropped,
}

/// Jobs of type `J`, at most as many as the queue has slots, the most valuable kept.
pub(crate) struct ValueQueue<J> {
    values: Box<[AtomicU64]>,
    jobs: Box<[Mutex<Option<J>>]>,
    len: AtomicUsize,
}

impl<J> ValueQueue<J> {
    /// A queue of `capacity` slots (at least one).
    pub(crate) fn new(capacity: usize) -> Self {
        let n = capacity.max(1);
        ValueQueue {
            values: (0..n).map(|_| AtomicU64::new(EMPTY)).collect(),
            jobs: (0..n).map(|_| Mutex::new(None)).collect(),
            len: AtomicUsize::new(0),
        }
    }

    /// Jobs waiting now.
    pub(crate) fn len(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }

    /// The slots: the most jobs it holds.
    pub(crate) fn capacity(&self) -> usize {
        self.values.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Post the job `make` builds, worth `value` (higher is better; not NaN), into an empty slot
    /// or over the least valuable job. `make` runs only when the job will be kept.
    pub(crate) fn post(&self, value: f64, make: impl FnOnce() -> J) -> Posted {
        debug_assert!(!value.is_nan(), "a job's value is a number");
        let mut make = Some(make);
        loop {
            // The worst slot that is not being changed: an empty one if any.
            let Some((i, seen)) = self.scan(|a, b| a < b) else {
                std::hint::spin_loop();
                continue;
            };
            let seen_value = f64::from_bits(seen);
            if seen != EMPTY && seen_value >= value {
                return Posted::Dropped;
            }
            if self.values[i]
                .compare_exchange(seen, CLAIMED, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }
            let job = (make.take().expect("built once"))();
            let old = self.slot(i).replace(job);
            self.values[i].store(value.to_bits(), Ordering::Release);
            return match old {
                Some(_) => Posted::Evicted,
                None => {
                    self.len.fetch_add(1, Ordering::AcqRel);
                    Posted::Added
                }
            };
        }
    }

    /// Take the most valuable job and its value; `None` when the queue holds none.
    pub(crate) fn take(&self) -> Option<(J, f64)> {
        loop {
            if self.is_empty() {
                return None;
            }
            let Some((i, seen)) = self.scan(|a, b| a > b) else {
                std::hint::spin_loop();
                continue;
            };
            if seen == EMPTY {
                // Every slot read empty: the count raced a post; read it again.
                if self.is_empty() {
                    return None;
                }
                continue;
            }
            if self.values[i]
                .compare_exchange(seen, CLAIMED, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }
            let job = self.slot(i).take();
            self.values[i].store(EMPTY, Ordering::Release);
            if let Some(job) = job {
                self.len.fetch_sub(1, Ordering::AcqRel);
                return Some((job, f64::from_bits(seen)));
            }
        }
    }

    /// The best value waiting, without taking it; `None` when the queue is empty.
    #[cfg(test)]
    pub(crate) fn best(&self) -> Option<f64> {
        self.values
            .iter()
            .map(|v| v.load(Ordering::Acquire))
            .filter(|&b| b != EMPTY && b != CLAIMED)
            .map(f64::from_bits)
            .reduce(f64::max)
    }

    /// The slot whose value is first under `before` among those not claimed, with the bits read;
    /// `None` when every slot is claimed.
    fn scan(&self, before: impl Fn(f64, f64) -> bool) -> Option<(usize, u64)> {
        let mut pick: Option<(usize, u64)> = None;
        for (i, v) in self.values.iter().enumerate() {
            let bits = v.load(Ordering::Acquire);
            if bits == CLAIMED {
                continue;
            }
            let better = match pick {
                None => true,
                Some((_, b)) => before(f64::from_bits(bits), f64::from_bits(b)),
            };
            if better {
                pick = Some((i, bits));
            }
        }
        pick
    }

    /// Slot `i`'s job, held by the thread that claimed it.
    fn slot(&self, i: usize) -> std::sync::MutexGuard<'_, Option<J>> {
        self.jobs[i]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full queue keeps the most valuable jobs: a better job evicts the worst, a job worth no
    /// more than every one held is dropped without being built, and takes come best first.
    #[test]
    fn the_queue_keeps_the_most_valuable_jobs() {
        let q = ValueQueue::new(3);
        assert_eq!(q.post(2.0, || "b"), Posted::Added);
        assert_eq!(q.post(1.0, || "a"), Posted::Added);
        assert_eq!(q.post(3.0, || "c"), Posted::Added);
        assert_eq!(q.post(5.0, || "e"), Posted::Evicted, "a is the worst");
        assert_eq!(
            q.post(0.5, || unreachable!("a dropped job is never built")),
            Posted::Dropped
        );
        assert_eq!(q.len(), 3);
        assert_eq!(q.best(), Some(5.0));
        let order: Vec<_> = std::iter::from_fn(|| q.take()).collect();
        assert_eq!(order, vec![("e", 5.0), ("c", 3.0), ("b", 2.0)]);
        assert!(q.take().is_none());
    }

    /// Racers posting and workers taking at once lose nothing and duplicate nothing: every job
    /// is taken once or was dropped as the worst, and the queue's count ends at what it holds.
    #[test]
    fn concurrent_posts_and_takes_lose_and_duplicate_nothing() {
        use std::collections::HashSet;
        let q = ValueQueue::new(16);
        let taken = Mutex::new(Vec::new());
        let dropped = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for t in 0..4u64 {
                let (q, dropped) = (&q, &dropped);
                s.spawn(move || {
                    for k in 0..2_000u64 {
                        let id = t * 10_000 + k;
                        let value = ((id * 7919) % 1000) as f64;
                        if q.post(value, || id) != Posted::Added {
                            dropped.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
            for _ in 0..2 {
                let (q, taken) = (&q, &taken);
                s.spawn(move || {
                    for _ in 0..3_000 {
                        if let Some((id, _)) = q.take() {
                            taken.lock().unwrap().push(id);
                        }
                    }
                });
            }
        });
        let mut taken = taken.into_inner().unwrap();
        while let Some((id, _)) = q.take() {
            taken.push(id);
        }
        let unique: HashSet<_> = taken.iter().copied().collect();
        assert_eq!(unique.len(), taken.len(), "a job taken twice");
        // Each post either added a job (taken once) or replaced/dropped exactly one job.
        assert_eq!(taken.len() + dropped.load(Ordering::Relaxed), 8_000);
        assert_eq!(q.len(), 0);
    }
}
