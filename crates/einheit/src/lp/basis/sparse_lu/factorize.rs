//! **From-scratch LU factorization** carved out of `SparseLu`: the bucketed
//! Markowitz pivot search (count-bucket linked lists, column stats, the threshold-stable
//! `choose_pivot` with the candidate cap + exact-mode argmin certifier) and the
//! `factorize_with` / `dependent_pivots_impl` driver methods. Move-only; the free Markowitz
//! types/fns are module-private here, the two `SparseLu` methods are `pub(super)` so the
//! `impl Basis` refactorize/dependent_pivots wrappers in [`super`] call them. The constants
//! (`PIVOT_THRESHOLD`, `ZERO_PIVOT`, `DEFAULT_SEARCH_LIMIT`) live in [`super`].

use super::*;
use crate::lp::unchecked::IndexUnchecked;

/// "Not linked / list end" sentinel for [`CountLinks`].
const NO_LINK: usize = usize::MAX;

/// **INVERT phase clock** — where a from-scratch LU rebuild's nanoseconds actually go, split
/// into the setup that *prepares* the elimination and the elimination itself.
///
/// An earlier rebuild-cost anatomy ended the rebuild-cost chain at "~196 ns per
/// elimination step", a figure derived by dividing the *whole* rebuild by `m` — i.e. by attributing
/// every nanosecond of [`BumpInvert::invert`] to the elimination loop. `invert` is three phases and
/// only one of them eliminates: the flat-CSR build (Phase A), the triangular peel (Phase B), and the
/// bump's Markowitz initialization + elimination (Phase C). This clock splits them so the
/// attribution is measured instead of assumed, and separately isolates the **allocation subset** —
/// the ~1 MB of O(m) zero-initialized vectors the constructors mint on *every* rebuild — because
/// that is exactly the slice a hoisted reuse buffer could remove and nothing else.
///
/// **extends it one level down.** The phase split showed the bump's elimination loop runs on
/// ~4.7% of the steps at ~1825 ns each, and `ELIM_NANOS` covers [`markowitz_eliminate_flat`] whole —
/// so it cannot say whether that per-step constant is the bucketed pivot search or the elimination
/// arithmetic. The `SEARCH_*` accumulators split it: a nanos subset for the search, plus counters for
/// the count-bucket levels, candidates and entries it walks per step.
///
/// Process-wide atomics rather than fields on `SparseLu`: the kernel is a zero-sized marker behind a
/// `dyn` seam with no handle on the basis, and a rebuild is cold (once per refactorize, never per
/// pivot), so the contention that would rule this out on a hot path does not exist. Counters are
/// monotonic for the process; a single-solve CLI run reads them directly.
///
/// **Measurement only, so it is gated.** Pure-measurement counters must compile out of a default
/// release build, so the whole module — statics, `Instant` pairs, and the `fetch_add`s — is absent
/// from one. The [`invert_phase!`] macro wraps a *region* rather than guarding an
/// increment, so with the feature off there is no clock read to elide: the expansion is the region's
/// own code, unchanged.
#[cfg(feature = "iter-profile")]
pub(super) mod invert_profile {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Phase A — the flat CSR active-submatrix build (both column passes, the arenas, `row_live`).
    pub(super) static SETUP_NANOS: AtomicU64 = AtomicU64::new(0);
    /// The **constructor subset** of Phase A + Phase C's init: `vec![…; m]`,
    /// `FlatRows::with_row_lens`, `FlatLists::with_lens`, `ColStats::new`, `CountLinks::new`,
    /// `ScanMarks::new`, and the two peel worklist collects. A strict subset of
    /// `SETUP_NANOS + PEEL_NANOS + BUMPINIT_NANOS`.
    ///
    /// **This is an attributed share, NOT what pooling would remove**, and the gap between the two
    /// is large. Measured on a 47k x 134k stochastic-recourse LP (the 2026-09-08 factorize-hoist
    /// counterfactual, a matched pooled re-preparation timed beside every real allocation): of
    /// 306.4 ms attributed here, **52.8 ms** is removable. Three reasons, all structural rather
    /// than instance-specific:
    ///
    /// * a pool removes the allocation and never the initialization — where a buffer's zeros are
    ///   read before they are written, only the malloc and the first-touch faults can go. The
    ///   `vec![...; m]` class measured *negative*: 21.4 ms attributed against 23.0 ms pooled.
    /// * the two peel worklist collects are an `O(m)` predicate sweep, not an allocation at all.
    ///   They are 28.6 % of this bucket and a pool cannot supply their result.
    /// * the whole removable part is the arena constructors, whose lanes are written before they
    ///   are read.
    ///
    /// Size any hoist against a counterfactual, not against this counter.
    pub(super) static ALLOC_NANOS: AtomicU64 = AtomicU64::new(0);
    /// **What a hoist would actually remove — the four classes of [`ALLOC_NANOS`], split.**
    ///
    /// [`ALLOC_NANOS`] is what the work costs; these four say which parts of it a pool could take.
    /// Pooling a buffer removes the *allocation*, never the *initialization* the constructor also
    /// performs, and one of the four regions charged to `alloc` is not an allocation at all.
    ///
    /// - `SCALAR` — the `vec![x; m]` family. A pool removes the malloc and the first-touch page
    ///   faults; the `m`-wide write stays, because the counters are accumulated with `+=` and the
    ///   liveness flags are read before they are written. [`HOIST_SCALAR_NANOS`] measures exactly
    ///   what is left after a pool, on the same `m`, in the same call.
    /// - `ARENA` — `FlatRows::with_row_lens` / `FlatLists::with_lens`. Sized from a fresh count
    ///   pass every rebuild, so a pool can keep the capacity but must still lay out the pointers.
    /// - `SCAN` — the two peel worklist `filter().collect()`s. **Not allocation**: an `O(m)`
    ///   predicate sweep whose result a pool cannot supply.
    /// - `STRUCT` — `ColStats::new` / `CountLinks::new` / `ScanMarks::new`.
    pub(super) static ALLOC_SCALAR_NANOS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ALLOC_ARENA_NANOS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ALLOC_SCAN_NANOS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ALLOC_STRUCT_NANOS: AtomicU64 = AtomicU64::new(0);
    /// The **counterfactual**: the same scalar buffers re-prepared from a retained pool
    /// (`resize` to `m` then `fill`), timed beside the real allocation in the same rebuild and
    /// then thrown away. `ALLOC_SCALAR_NANOS − HOIST_SCALAR_NANOS` is the measured removable
    /// fraction of the scalar class — a matched read on the real instance and the real allocator
    /// state, not an argument from the mechanism.
    ///
    /// Behind its own feature because it does real extra work: with `hoist-probe` off, neither the
    /// pools nor the second timing exist.
    #[cfg(feature = "hoist-probe")]
    pub(super) static HOIST_SCALAR_NANOS: AtomicU64 = AtomicU64::new(0);
    /// The arena class's counterfactual. Both arena constructors allocate a payload they then
    /// **never read before writing** — `FlatRows` a `vec![0; total]` index lane *and* a
    /// `vec![0.0; total]` value lane, `FlatLists` a `vec![0; acc]` index lane — because every list
    /// starts at `len = 0` and entries are appended. A pool therefore skips that zero-fill
    /// entirely and pays it only when the high-water mark grows, while the `O(m)` descriptor
    /// loops and the `len` clear survive. This times exactly that shape.
    #[cfg(feature = "hoist-probe")]
    pub(super) static HOIST_ARENA_NANOS: AtomicU64 = AtomicU64::new(0);

    /// Phase B — the triangular peel, worklist builds included.
    pub(super) static PEEL_NANOS: AtomicU64 = AtomicU64::new(0);
    /// The flat build's three passes, a strict partition of `setup` minus its allocations: the
    /// count pass over the basis columns, the scatter into the row arena, the column→rows
    /// adjacency build.
    pub(super) static SETUP_COUNT_NANOS: AtomicU64 = AtomicU64::new(0);
    pub(super) static SETUP_SCATTER_NANOS: AtomicU64 = AtomicU64::new(0);
    pub(super) static SETUP_ADJ_NANOS: AtomicU64 = AtomicU64::new(0);
    /// The peel's anatomy: pivots taken as column singletons and as row singletons, the
    /// adjacency entries walked to find a column singleton's live row, the pivot-row entries
    /// retired on a column singleton, and the rows visited to drop a row singleton's column.
    pub(super) static PEEL_COL_SINGLETONS: AtomicU64 = AtomicU64::new(0);
    pub(super) static PEEL_ROW_SINGLETONS: AtomicU64 = AtomicU64::new(0);
    pub(super) static PEEL_FIND_ENTRIES: AtomicU64 = AtomicU64::new(0);
    pub(super) static PEEL_STALE_POPS: AtomicU64 = AtomicU64::new(0);
    pub(super) static PEEL_ROW_ENTRIES: AtomicU64 = AtomicU64::new(0);
    pub(super) static PEEL_DROP_ROWS: AtomicU64 = AtomicU64::new(0);
    /// Phase C's initialization: the bump adjacency, `ColStats`, row links, scan marks and the
    /// build pass over the live rows — everything before `markowitz_eliminate_flat`.
    pub(super) static BUMPINIT_NANOS: AtomicU64 = AtomicU64::new(0);
    /// Phase C's elimination proper — `markowitz_eliminate_flat`.
    pub(super) static ELIM_NANOS: AtomicU64 = AtomicU64::new(0);
    /// The closing `remap_steps` permutation pass.
    pub(super) static REMAP_NANOS: AtomicU64 = AtomicU64::new(0);
    /// Completed `BumpInvert::invert` calls. The non-vacuity read: it must equal
    /// `stats.refactorizes`, and a zero here means the instrumented kernel never ran — a failed
    /// run, not a null result.
    pub(super) static CALLS: AtomicU64 = AtomicU64::new(0);
    /// `Σ m` and `Σ peeled` over those calls. The elimination loop runs over the **bump only**
    /// (`m − peeled` steps), so without these two a per-step cost read off `ELIM_NANOS` silently
    /// divides by the wrong step count — which is how "~196 ns per elimination step" came to be
    /// stated for a loop that never took `m` steps.
    pub(super) static STEPS: AtomicU64 = AtomicU64::new(0);
    pub(super) static PEELED: AtomicU64 = AtomicU64::new(0);

    /// **pivot-search anatomy** — the six counters that split [`ELIM_NANOS`]'s per-step cost
    /// into the bucketed search and the elimination arithmetic. Counters, not clocks: the decisive
    /// statistic is *how much structure the search walks*, and a per-level timer would cost more than
    /// the level it timed.
    ///
    /// Completed [`choose_pivot_flat`] calls. The second non-vacuity read: the elimination loop calls
    /// the search exactly once per bump step, so this must equal `STEPS − PEELED`. That ties the
    /// counters to the **shipped kernel's bump** rather than to `flat_csc_invert`'s copy of the shared
    /// loop — the check two withdrawn probes on this function lacked.
    pub(super) static SEARCH_CALLS: AtomicU64 = AtomicU64::new(0);
    /// Σ trips of `choose_pivot_flat`'s `'levels: for k in 1..=m` loop — count-bucket levels visited
    /// before the `score < (k−1)²` early exit. `for k in 1..=m` reads as an O(m) sweep over the
    /// `m + 1`-long bucket heads; **it is not**, and this counter is what settled that: the early exit
    /// bounds the trip count by `1 + ⌈√(best score)⌉`, i.e. by the Markowitz score of the pivot picked
    /// and never by the dimension. Measured on the staircase ladder it is ~3 levels per search, flat
    /// in `m`.
    pub(super) static SEARCH_LEVELS: AtomicU64 = AtomicU64::new(0);
    /// The largest single-search level count — the tail check, since a mean of 3 could hide
    /// occasional searches that walk `m`.
    // The largest single-search level count — the tail check, since a mean of 3 could hide occasional
    // searches that walk `m`. Measured max is 5 at every rung of the ladder.
    pub(super) static SEARCH_LEVELS_MAX: AtomicU64 = AtomicU64::new(0);
    /// Σ bucket candidates inspected — the search's own `examined`: one per live column of count
    /// `k` walked, one per live row of count `k`. **This is where the search's cost actually is:**
    /// exact mode caps nothing, so it walks a constant fraction of the live bump per step.
    // Σ bucket candidates inspected — the search's own `examined`: one per live column of count `k`
    // walked, one per live row of count `k`. **This is where the search's cost actually is:** exact
    // mode caps nothing, so it walks a constant fraction of the live bump per step (~44 → ~222
    // candidates across the ladder) at a flat ~5 ns each.
    pub(super) static SEARCH_CANDS: AtomicU64 = AtomicU64::new(0);
    /// Σ entries those candidate walks touched: adjacency slots for a column candidate, payload
    /// entries for a row candidate.
    pub(super) static SEARCH_ENTRIES: AtomicU64 = AtomicU64::new(0);
    /// Searches that returned `None` — they swept **all `m`** levels and then paid the O(nnz)
    /// largest-magnitude fallback scan. Diagnostic: it changes which fix is right, not whether the
    /// sweep is `m`-shaped.
    pub(super) static SEARCH_NOPIVOT: AtomicU64 = AtomicU64::new(0);
    /// Nanos inside `choose_pivot_flat` — a strict subset of [`ELIM_NANOS`], and the search-vs-
    /// arithmetic split itself. Two clock reads per **bump** step (~17k per solve at m=6988 against a
    /// ~31 ms `elim` total), so unlike a per-peel-step timer this one is ~2% of the phase it splits
    /// rather than comparable to it. Secondary to the counters, and its distortion is checked by
    /// re-reading `elim` ns per bump step against the un-timed figure.
    pub(super) static SEARCH_NANOS: AtomicU64 = AtomicU64::new(0);
    /// A bump step's legs beside the search: the pivot row's gather and the pivot column's
    /// walk, the loop over the rows to eliminate, the column-statistics repair, the tail
    /// (dense reset, unlink, pivot-row removals, the factor pushes); and the counts — rows
    /// eliminated, entries scanned in them, fill entries created, repairs run, columns repaired,
    /// live rows the repairs walked.
    pub(super) static ELIM_GATHER_NANOS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_ROWS_NANOS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_REPAIR_NANOS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_TAIL_NANOS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_ROWS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_ENTRIES: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_FILL: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_REPAIRS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_REPAIR_COLS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_REPAIR_ROWS: AtomicU64 = AtomicU64::new(0);
    /// The row loop's anatomy on the live arm: entries of an eliminated row whose column is in the
    /// pivot row (changed or cancelled — the intrinsic update), entries a compacting relocation
    /// moved (each re-stamps its mirror position), and the pivot row's columns visited per
    /// eliminated row in the fill loop.
    pub(super) static ELIM_HITS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_MOVED: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_TOUCHED_VISITS: AtomicU64 = AtomicU64::new(0);
    /// Entries visited, and rows eliminated, by the eliminated row's length: `< 64`, `64..256`,
    /// `256..1024`, `>= 1024`.
    pub(super) static ELIM_LEN_ENTRIES: [AtomicU64; 4] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    pub(super) static ELIM_LEN_ROWS: [AtomicU64; 4] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    /// What a column-driven update would walk instead of the rows: the live counts of the pivot
    /// row's off-pivot columns, summed per step.
    pub(super) static ELIM_COLWALK: AtomicU64 = AtomicU64::new(0);
    /// Σ per step of the smaller of the two routes' entry counts, and the steps where the column
    /// walk is the smaller.
    pub(super) static ELIM_ROUTE_MIN: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_COLWALK_STEPS: AtomicU64 = AtomicU64::new(0);
    /// The live entries the column-statistics repair walks (the dirty columns' counts).
    pub(super) static ELIM_REPAIR_ENTRIES: AtomicU64 = AtomicU64::new(0);
    /// Long rows given a slot map (the live arm's rent-or-buy), and the largest map pool one
    /// inversion held, in entries.
    pub(super) static ELIM_MAP_BUILDS: AtomicU64 = AtomicU64::new(0);
    pub(super) static ELIM_MAP_POOL_MAX: AtomicU64 = AtomicU64::new(0);

    /// The [`ELIM_LEN_ENTRIES`] / [`ELIM_LEN_ROWS`] band of a row of length `len`.
    #[inline]
    pub(super) fn len_band(len: usize) -> usize {
        match len {
            0..64 => 0,
            64..256 => 1,
            256..1024 => 2,
            _ => 3,
        }
    }

    /// The counterfactual's total, or `0` when `hoist-probe` is not built — so the printed row
    /// set does not change shape with the feature, and a `0` reads as "not measured".
    #[inline]
    fn hoist_scalar_nanos() -> u64 {
        #[cfg(feature = "hoist-probe")]
        {
            HOIST_SCALAR_NANOS.load(Ordering::Relaxed)
        }
        #[cfg(not(feature = "hoist-probe"))]
        {
            0
        }
    }

    /// The arena counterfactual's total, `0` when `hoist-probe` is not built.
    #[inline]
    fn hoist_arena_nanos() -> u64 {
        #[cfg(feature = "hoist-probe")]
        {
            HOIST_ARENA_NANOS.load(Ordering::Relaxed)
        }
        #[cfg(not(feature = "hoist-probe"))]
        {
            0
        }
    }

    /// **The pooled counterfactual.** Re-prepare the same buffer shape from a retained pool and
    /// charge it to [`HOIST_SCALAR_NANOS`]; the result is discarded, so the factorization is
    /// unaffected and only the clock moves. Run beside the real allocation in the same rebuild, on
    /// the same `m`, with the allocator in the same state — which is what makes the difference a
    /// measurement of the removal rather than an argument about it.
    #[cfg(feature = "hoist-probe")]
    pub(super) mod hoist {
        use super::{HOIST_SCALAR_NANOS, Ordering};
        use std::cell::RefCell;

        thread_local! {
            static USIZE_A: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
            static USIZE_B: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
            static USIZE_C: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
            static BOOLS: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
        }

        fn charge(by: u64) {
            HOIST_SCALAR_NANOS.fetch_add(by, Ordering::Relaxed);
        }

        /// The counterfactual for `(vec![0usize; m], vec![0usize; m])`.
        pub(in super::super) fn usize_pair(m: usize) {
            let t = std::time::Instant::now();
            USIZE_A.with_borrow_mut(|v| {
                v.resize(m, 0);
                v[..m].fill(0);
            });
            USIZE_B.with_borrow_mut(|v| {
                v.resize(m, 0);
                v[..m].fill(0);
            });
            charge(t.elapsed().as_nanos() as u64);
        }

        /// The counterfactual for `vec![true; m]`.
        pub(in super::super) fn bools(m: usize) {
            let t = std::time::Instant::now();
            BOOLS.with_borrow_mut(|v| {
                v.resize(m, true);
                v[..m].fill(true);
            });
            charge(t.elapsed().as_nanos() as u64);
        }

        thread_local! {
            static A_OFF: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
            static A_CAP: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
            static A_LEN: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
            static A_IDX: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
            static A_VAL: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
        }

        fn charge_arena(by: u64) {
            super::HOIST_ARENA_NANOS.fetch_add(by, Ordering::Relaxed);
        }

        /// The descriptor half both arena constructors pay and a pool cannot avoid: the `O(m)`
        /// offset prefix sum, the capacity lane, and the `len` clear.
        fn descriptors(lens: &[usize], slack: usize) -> usize {
            let n = lens.len();
            let mut total = 0usize;
            A_OFF.with_borrow_mut(|off| {
                off.clear();
                let mut acc = 0u32;
                for &l in lens {
                    off.push(acc);
                    acc += (l + slack) as u32;
                }
                total = acc as usize;
            });
            A_CAP.with_borrow_mut(|cap| {
                cap.clear();
                cap.extend(lens.iter().map(|&l| (l + slack) as u32));
            });
            A_LEN.with_borrow_mut(|len| {
                len.resize(n, 0);
                len[..n].fill(0);
            });
            total
        }

        /// The counterfactual for `FlatRows::with_row_lens` — descriptors, then the two payload
        /// lanes grown only past their high-water mark (never re-zeroed: nothing reads them before
        /// `push` writes them).
        pub(in super::super) fn arena_rows(lens: &[usize]) {
            let t = std::time::Instant::now();
            let total = descriptors(lens, 0);
            A_IDX.with_borrow_mut(|v| {
                if v.len() < total {
                    v.resize(total, 0);
                }
            });
            A_VAL.with_borrow_mut(|v| {
                if v.len() < total {
                    v.resize(total, 0.0);
                }
            });
            charge_arena(t.elapsed().as_nanos() as u64);
        }

        /// The counterfactual for `FlatLists::with_lens` — one payload lane, same rule.
        pub(in super::super) fn arena_lists(lens: &[usize], slack: usize) {
            let t = std::time::Instant::now();
            let total = descriptors(lens, slack);
            A_IDX.with_borrow_mut(|v| {
                if v.len() < total {
                    v.resize(total, 0);
                }
            });
            charge_arena(t.elapsed().as_nanos() as u64);
        }

        /// The counterfactual for the bump's `vec![0usize; m]`.
        pub(in super::super) fn usize_one(m: usize) {
            let t = std::time::Instant::now();
            USIZE_C.with_borrow_mut(|v| {
                v.resize(m, 0);
                v[..m].fill(0);
            });
            charge(t.elapsed().as_nanos() as u64);
        }
    }

    /// Add `by` to one accumulator.
    #[inline]
    pub(super) fn add(acc: &AtomicU64, by: u64) {
        acc.fetch_add(by, Ordering::Relaxed);
    }

    /// Raise one accumulator to `by` if `by` is larger — the running maximum.
    #[inline]
    pub(super) fn raise(acc: &AtomicU64, by: u64) {
        acc.fetch_max(by, Ordering::Relaxed);
    }

    /// Every accumulator, in print order: `(label, nanos)`.
    pub(in super::super) fn snapshot() -> [(&'static str, u64); 58] {
        [
            ("calls", CALLS.load(Ordering::Relaxed)),
            ("steps", STEPS.load(Ordering::Relaxed)),
            ("peeled", PEELED.load(Ordering::Relaxed)),
            ("setup", SETUP_NANOS.load(Ordering::Relaxed)),
            ("alloc", ALLOC_NANOS.load(Ordering::Relaxed)),
            ("alloc_scalar", ALLOC_SCALAR_NANOS.load(Ordering::Relaxed)),
            ("alloc_arena", ALLOC_ARENA_NANOS.load(Ordering::Relaxed)),
            ("alloc_scan", ALLOC_SCAN_NANOS.load(Ordering::Relaxed)),
            ("alloc_struct", ALLOC_STRUCT_NANOS.load(Ordering::Relaxed)),
            ("hoist_scalar", hoist_scalar_nanos()),
            ("hoist_arena", hoist_arena_nanos()),
            ("peel", PEEL_NANOS.load(Ordering::Relaxed)),
            ("setup_count", SETUP_COUNT_NANOS.load(Ordering::Relaxed)),
            ("setup_scatter", SETUP_SCATTER_NANOS.load(Ordering::Relaxed)),
            ("setup_adj", SETUP_ADJ_NANOS.load(Ordering::Relaxed)),
            ("peel_col", PEEL_COL_SINGLETONS.load(Ordering::Relaxed)),
            ("peel_row", PEEL_ROW_SINGLETONS.load(Ordering::Relaxed)),
            (
                "peel_find_entries",
                PEEL_FIND_ENTRIES.load(Ordering::Relaxed),
            ),
            ("peel_stale_pops", PEEL_STALE_POPS.load(Ordering::Relaxed)),
            ("peel_row_entries", PEEL_ROW_ENTRIES.load(Ordering::Relaxed)),
            ("peel_drop_rows", PEEL_DROP_ROWS.load(Ordering::Relaxed)),
            ("bumpinit", BUMPINIT_NANOS.load(Ordering::Relaxed)),
            ("elim", ELIM_NANOS.load(Ordering::Relaxed)),
            ("remap", REMAP_NANOS.load(Ordering::Relaxed)),
            ("search_nanos", SEARCH_NANOS.load(Ordering::Relaxed)),
            ("search_calls", SEARCH_CALLS.load(Ordering::Relaxed)),
            ("search_levels", SEARCH_LEVELS.load(Ordering::Relaxed)),
            (
                "search_levels_max",
                SEARCH_LEVELS_MAX.load(Ordering::Relaxed),
            ),
            ("search_cands", SEARCH_CANDS.load(Ordering::Relaxed)),
            ("search_entries", SEARCH_ENTRIES.load(Ordering::Relaxed)),
            ("search_nopivot", SEARCH_NOPIVOT.load(Ordering::Relaxed)),
            ("elim_gather", ELIM_GATHER_NANOS.load(Ordering::Relaxed)),
            ("elim_rows_nanos", ELIM_ROWS_NANOS.load(Ordering::Relaxed)),
            ("elim_repair", ELIM_REPAIR_NANOS.load(Ordering::Relaxed)),
            ("elim_tail", ELIM_TAIL_NANOS.load(Ordering::Relaxed)),
            ("elim_rows", ELIM_ROWS.load(Ordering::Relaxed)),
            ("elim_entries", ELIM_ENTRIES.load(Ordering::Relaxed)),
            ("elim_fill", ELIM_FILL.load(Ordering::Relaxed)),
            ("elim_repairs", ELIM_REPAIRS.load(Ordering::Relaxed)),
            ("elim_repair_cols", ELIM_REPAIR_COLS.load(Ordering::Relaxed)),
            ("elim_repair_rows", ELIM_REPAIR_ROWS.load(Ordering::Relaxed)),
            (
                "elim_repair_entries",
                ELIM_REPAIR_ENTRIES.load(Ordering::Relaxed),
            ),
            ("elim_hits", ELIM_HITS.load(Ordering::Relaxed)),
            ("elim_map_builds", ELIM_MAP_BUILDS.load(Ordering::Relaxed)),
            (
                "elim_map_pool_max",
                ELIM_MAP_POOL_MAX.load(Ordering::Relaxed),
            ),
            ("elim_moved", ELIM_MOVED.load(Ordering::Relaxed)),
            (
                "elim_touched_visits",
                ELIM_TOUCHED_VISITS.load(Ordering::Relaxed),
            ),
            ("elim_colwalk", ELIM_COLWALK.load(Ordering::Relaxed)),
            ("elim_route_min", ELIM_ROUTE_MIN.load(Ordering::Relaxed)),
            (
                "elim_colwalk_steps",
                ELIM_COLWALK_STEPS.load(Ordering::Relaxed),
            ),
            (
                "len_lt64_entries",
                ELIM_LEN_ENTRIES[0].load(Ordering::Relaxed),
            ),
            (
                "len_lt256_entries",
                ELIM_LEN_ENTRIES[1].load(Ordering::Relaxed),
            ),
            (
                "len_lt1024_entries",
                ELIM_LEN_ENTRIES[2].load(Ordering::Relaxed),
            ),
            (
                "len_ge1024_entries",
                ELIM_LEN_ENTRIES[3].load(Ordering::Relaxed),
            ),
            ("len_lt64_rows", ELIM_LEN_ROWS[0].load(Ordering::Relaxed)),
            ("len_lt256_rows", ELIM_LEN_ROWS[1].load(Ordering::Relaxed)),
            ("len_lt1024_rows", ELIM_LEN_ROWS[2].load(Ordering::Relaxed)),
            ("len_ge1024_rows", ELIM_LEN_ROWS[3].load(Ordering::Relaxed)),
        ]
    }
}

/// Time one region of [`BumpInvert::invert`] into an [`invert_profile`] accumulator, evaluating to
/// whatever the region evaluates to. With `iter-profile` off this expands to the region's own block
/// and nothing else — no clock, no branch, no accumulator (the "gate the scan, not the increment"
/// bar).
///
/// An early `return` out of the region (a singular basis) skips the accumulation; an aborted rebuild
/// is not a measurement, so that is the wanted behaviour rather than a leak.
#[cfg(feature = "iter-profile")]
macro_rules! invert_phase {
    ($acc:ident, $body:block) => {{
        let __t = std::time::Instant::now();
        let __r = $body;
        invert_profile::add(&invert_profile::$acc, __t.elapsed().as_nanos() as u64);
        __r
    }};
}

#[cfg(not(feature = "iter-profile"))]
macro_rules! invert_phase {
    ($acc:ident, $body:block) => {{ $body }};
}

/// Charge one region to **two** accumulators — the existing total and the class sub-bucket — so
/// the split cannot drift from the total it partitions.
#[cfg(feature = "iter-profile")]
macro_rules! invert_phase2 {
    ($acc:ident, $sub:ident, $body:block) => {{
        let __t = std::time::Instant::now();
        let __r = $body;
        let __d = __t.elapsed().as_nanos() as u64;
        invert_profile::add(&invert_profile::$acc, __d);
        invert_profile::add(&invert_profile::$sub, __d);
        __r
    }};
}

#[cfg(not(feature = "iter-profile"))]
macro_rules! invert_phase2 {
    ($acc:ident, $sub:ident, $body:block) => {{ $body }};
}

/// Run the pooled counterfactual beside a real allocation. Expands to nothing unless BOTH
/// `iter-profile` (which owns the accumulators) and `hoist-probe` are built.
#[cfg(all(feature = "iter-profile", feature = "hoist-probe"))]
macro_rules! hoist_probe {
    ($f:ident, $($a:expr),+ $(,)?) => {
        invert_profile::hoist::$f($($a),+);
    };
}

#[cfg(not(all(feature = "iter-profile", feature = "hoist-probe")))]
macro_rules! hoist_probe {
    ($f:ident, $($a:expr),+ $(,)?) => {};
}

/// **density trace** — measurement only, behind `iter-profile` AND the
/// `EINHEIT_DENSITY_TRACE` env var: per elimination step, the live-window size, its nnz, and the
/// step's wall nanos, folded into density bands and printed at the end of every
/// [`markowitz_eliminate_flat`]. Answers the dense-window sizing question directly — *what share
/// of elimination wall lands past each active-submatrix density bar* — which the attributed 37%
/// refactorize share cannot (attribution ≠ removability). The O(live) nnz recompute per step is
/// probe-grade cost and exists only under the feature + env; a default release build carries
/// neither the scan nor the branch.
#[cfg(feature = "iter-profile")]
mod density_trace {
    /// Band upper bounds on active density `nnz / live²` (the last band is ≥ the previous bound).
    pub(super) const BANDS: [f64; 6] = [0.05, 0.10, 0.20, 0.30, 0.50, f64::INFINITY];

    pub(super) fn on() -> bool {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("EINHEIT_DENSITY_TRACE").is_some())
    }

    /// Fold one step into the per-band accumulators: `(steps, nanos)` per band.
    pub(super) fn record(acc: &mut [(u64, u64); 6], live: usize, nnz: usize, nanos: u64) {
        let dens = if live == 0 {
            0.0
        } else {
            nnz as f64 / (live as f64 * live as f64)
        };
        let band = BANDS.iter().position(|&b| dens < b).unwrap_or(5);
        acc[band].0 += 1;
        acc[band].1 += nanos;
    }

    pub(super) fn report(m: usize, start: usize, acc: &[(u64, u64); 6]) {
        let total: u64 = acc.iter().map(|&(_, ns)| ns).sum();
        eprintln!(
            "density-trace: m={m} start={start} steps={} total_ms={:.3}",
            m - start,
            total as f64 / 1e6
        );
        let mut lo = 0.0;
        for (band, &(steps, ns)) in acc.iter().enumerate() {
            let hi = BANDS[band];
            eprintln!(
                "density-trace:   band {lo:.2}..{hi:5.2} steps={steps:6} ms={:9.3} share={:5.1}%",
                ns as f64 / 1e6,
                if total > 0 {
                    100.0 * ns as f64 / total as f64
                } else {
                    0.0
                }
            );
            lo = hi;
        }
    }
}

/// Doubly-linked **count buckets** (Suhl–Suhl / MA48 / HiGHS lineage):
/// `head[k]` chains the live ids whose count is exactly `k`, so the pivot search visits candidates
/// in ascending-count order instead of sweeping the whole active submatrix (the sweep profiled at
/// ~94% of refactorize self-time). Every count change is an O(1) relink, piggybacked on the
/// call sites that already maintain the counts; the lists are a pure function of the elimination
/// history, so the search stays deterministic.
struct CountLinks {
    /// `head[k]` = first id in bucket `k`, or [`NO_LINK`]. Sized `m + 1` (a count is at most `m`).
    head: Vec<usize>,
    /// `next[id]` within its bucket, or [`NO_LINK`] at the tail.
    next: Vec<usize>,
    /// `prev[id]` within its bucket, or [`NO_LINK`] when `id` is its bucket's head.
    prev: Vec<usize>,
    /// `key[id]` = the bucket currently holding `id`, or [`NO_LINK`] if unlinked.
    key: Vec<usize>,
}

impl Default for CountLinks {
    fn default() -> Self {
        Self::new(0)
    }
}

impl CountLinks {
    fn new(m: usize) -> Self {
        Self {
            head: vec![NO_LINK; m + 1],
            next: vec![NO_LINK; m],
            prev: vec![NO_LINK; m],
            key: vec![NO_LINK; m],
        }
    }

    /// [`new`](Self::new) in place: every link unlinked, the buffers keeping their capacity.
    fn reset(&mut self, m: usize) {
        self.head.clear();
        self.head.resize(m + 1, NO_LINK);
        for v in [&mut self.next, &mut self.prev, &mut self.key] {
            v.clear();
            v.resize(m, NO_LINK);
        }
    }

    /// Push `id` onto the front of bucket `k`. `id` must be unlinked.
    #[inline]
    fn link(&mut self, id: usize, k: usize) {
        debug_assert_eq!(self.key[id], NO_LINK);
        let h = self.head[k];
        self.next[id] = h;
        self.prev[id] = NO_LINK;
        if h != NO_LINK {
            self.prev[h] = id;
        }
        self.head[k] = id;
        self.key[id] = k;
    }

    /// Remove `id` from its bucket. `id` must be linked.
    #[inline]
    fn unlink(&mut self, id: usize) {
        let k = self.key[id];
        debug_assert_ne!(k, NO_LINK);
        let (p, n) = (self.prev[id], self.next[id]);
        if p != NO_LINK {
            self.next[p] = n;
        } else {
            self.head[k] = n;
        }
        if n != NO_LINK {
            self.prev[n] = p;
        }
        self.key[id] = NO_LINK;
    }

    /// Move `id` to bucket `k` (no-op if already there; links if currently unlinked).
    #[inline]
    fn relink(&mut self, id: usize, k: usize) {
        if self.key[id] == k {
            return;
        }
        if self.key[id] != NO_LINK {
            self.unlink(id);
        }
        self.link(id, k);
    }
}

/// Live column statistics for the Markowitz pivot search, maintained **incrementally** during
/// elimination instead of recomputed from all live rows at every step (the recompute profiled at
/// ~30% of `refactorize`). Exactness contract: `cnt[j]` is the live nonzero count of column `j`
/// and `max[j]` the largest live magnitude — bit-identical to a fresh recompute, so the pivot
/// sequence (and thus the factors) is unchanged (same *what*, faster *how*).
///
/// The hard part of an incremental max is removal: when the last max-achieving entry leaves a
/// column the max must *drop*, which a running max can't express. `max_cnt[j]` counts the live
/// entries achieving `max[j]`; only when it reaches zero is the column marked dirty and lazily
/// recomputed in one pass over the live rows at the end of the step. LP bases are full of ±1
/// ties, so most steps repair nothing and the pass is skipped entirely.
struct ColStats {
    /// Live nonzero count per column (the `c` in the Markowitz score `(r−1)(c−1)`).
    cnt: Vec<usize>,
    /// Largest live magnitude per column (the threshold-pivoting reference).
    max: Vec<f64>,
    /// Number of live entries with `|v| == max[j]` — the max's reference count.
    max_cnt: Vec<usize>,
    /// `dirty[j]`: `max[j]` lost its last achiever and is stale until [`repair`](Self::repair).
    dirty: Vec<bool>,
    /// The dirty columns, as a worklist (deduped via `dirty`); drained every step. Empty under
    /// [`lazy`](Self::lazy), which never fills it.
    dirty_cols: Vec<usize>,
    /// Count buckets over the live columns, keyed by the exact `cnt[j]` at every step's start — the
    /// column side of the bucketed pivot search (Part 2). Relinked on every count change, or, in
    /// the [`defer`](Self::defer) mode, once per step at the commit; a pivoted-out column is
    /// unlinked. Columns that never had a live entry are never linked.
    links: CountLinks,
    /// **Repair on read** (the live column mirror's form): a dirty column stays dirty across
    /// steps and is recomputed from its live values only when the pivot search reads its max
    /// ([`repair_one`](Self::repair_one)), instead of at the end of every step it went dirty in.
    /// A max is read only for the candidates the search scores, so a long column that loses
    /// its max achiever step after step is walked only when it is a candidate. The value read is
    /// the same either way — a fresh recompute from the same live entries — so the search sees
    /// the same bits.
    lazy: bool,
    /// **Settled at the commit** (the live arm): during a step the count changes leave the
    /// buckets alone, and the commit moves each pivot-row column to the front of the bucket for
    /// its final count ([`settle`](Self::settle)), in the pivot row's order. The buckets end the
    /// step as the per-update relinks leave them: only the pivot row's columns change count or
    /// value in a step, no search runs mid-step, and the commit's `remove` moves every one of them
    /// again (its key is its count, so the target bucket always differs), in the same order — the
    /// moves before it decide nothing. The commit's move is unconditional because the final count
    /// can equal the step-start count, where a relink would leave the column in place.
    defer: bool,
}

impl Default for ColStats {
    fn default() -> Self {
        Self::new(0)
    }
}

impl ColStats {
    fn new(m: usize) -> Self {
        Self {
            cnt: vec![0; m],
            max: vec![0.0; m],
            max_cnt: vec![0; m],
            dirty: vec![false; m],
            dirty_cols: Vec::new(),
            links: CountLinks::new(m),
            lazy: false,
            defer: false,
        }
    }

    /// [`new`](Self::new) in place: every column empty and clean, the buffers keeping their
    /// capacity.
    fn reset(&mut self, m: usize) {
        self.cnt.clear();
        self.cnt.resize(m, 0);
        self.max.clear();
        self.max.resize(m, 0.0);
        self.max_cnt.clear();
        self.max_cnt.resize(m, 0);
        self.dirty.clear();
        self.dirty.resize(m, false);
        self.dirty_cols.clear();
        self.links.reset(m);
        self.lazy = false;
        self.defer = false;
    }

    /// Mark column `j` dirty: its max lost its last achiever. Eager mode queues it for the
    /// end-of-step repair; lazy mode leaves it for the search's read.
    #[inline]
    fn mark_dirty(&mut self, j: usize) {
        self.dirty[j] = true;
        if !self.lazy {
            self.dirty_cols.push(j);
        }
    }

    /// Account a live entry `(j, v)` appearing — initial build or elimination fill (`v != 0.0`).
    #[inline]
    fn insert(&mut self, j: usize, v: f64) {
        self.cnt[j] += 1;
        if !self.defer {
            self.links.relink(j, self.cnt[j]);
        }
        if !self.dirty[j] {
            let mag = v.abs();
            if mag > self.max[j] {
                self.max[j] = mag;
                self.max_cnt[j] = 1;
            } else if mag == self.max[j] {
                self.max_cnt[j] += 1;
            }
        }
    }

    /// Account a live entry `(j, v)` disappearing (cancellation, or its row pivoting out). A
    /// value *change* is `remove(old)` followed by `insert(new)`.
    #[inline]
    fn remove(&mut self, j: usize, v: f64) {
        self.cnt[j] -= 1;
        if !self.defer {
            self.links.relink(j, self.cnt[j]);
        }
        if !self.dirty[j] && v.abs() == self.max[j] {
            self.max_cnt[j] -= 1;
            if self.max_cnt[j] == 0 {
                self.mark_dirty(j);
            }
        }
    }

    /// A live entry `(j, old)` becomes `(j, new)` (`new != 0`): [`remove`](Self::remove)`(old)`
    /// then [`insert`](Self::insert)`(new)` in one call, without the count and bucket traffic
    /// the pair pays — `cnt -= 1`, a relink into bucket `cnt - 1`, `cnt += 1`, a relink back —
    /// for a count that does not change. The max bookkeeping is the pair's, in its order and under
    /// its dirty test; the pair's net effect on the bucket lists is ONE re-link of the column into
    /// its own bucket (its visit to bucket `cnt - 1` is unobservable: no search runs mid-step), so
    /// the lists end in the same order and the pivot search reads the same candidates in the same
    /// order. Bit-identical to the pair; half its list work. Measured at 7 ns a changed entry on
    /// cod105's bump, a third of its row loop, before this was built.
    #[inline]
    fn change(&mut self, j: usize, old: f64, new: f64) {
        debug_assert!(new != 0.0, "a change to zero is a removal");
        if !self.dirty[j] && old.abs() == self.max[j] {
            self.max_cnt[j] -= 1;
            if self.max_cnt[j] == 0 {
                self.mark_dirty(j);
            }
        }
        if !self.dirty[j] {
            let mag = new.abs();
            if mag > self.max[j] {
                self.max[j] = mag;
                self.max_cnt[j] = 1;
            } else if mag == self.max[j] {
                self.max_cnt[j] += 1;
            }
        }
        if !self.defer {
            let k = self.cnt[j];
            self.links.unlink(j);
            self.links.link(j, k);
        }
    }

    /// Deferred mode, at the commit: move column `j` to the front of the bucket for its count,
    /// whatever bucket it is in — the place the per-update relinks and the commit's own `remove`
    /// would have left it. Unconditional: see [`defer`](Self::defer).
    #[inline]
    fn settle(&mut self, j: usize) {
        debug_assert!(self.defer, "only the deferred mode settles at the commit");
        self.links.unlink(j);
        self.links.link(j, self.cnt[j]);
    }

    /// The column was pivoted out: zero its stats so they match what a fresh recompute would see
    /// (no live entries). In eager mode it is never on the dirty worklist here — the worklist
    /// drains every step, and a dying column's entries bypass [`remove`](Self::remove); in lazy
    /// mode it may still be dirty (the fallback pivot reads no max), and dies clean.
    #[inline]
    fn kill_col(&mut self, j: usize) {
        debug_assert!(self.lazy || !self.dirty[j]);
        self.cnt[j] = 0;
        self.max[j] = 0.0;
        self.max_cnt[j] = 0;
        self.dirty[j] = false;
        self.links.unlink(j);
    }

    /// Lazy mode: recompute dirty column `j`'s `max`/`max_cnt` from its live values in the live
    /// mirror, `O(count)` — no row lookup, no dedup: the column's own contiguous values, the same
    /// live entries the row walk ([`repair_flat`](Self::repair_flat)) visits, so the same max
    /// and the same count.
    #[inline]
    fn repair_one(&mut self, j: usize, cols: &ColMirror) {
        debug_assert!(
            self.lazy && self.dirty[j],
            "only a lazy dirty column is repaired on read"
        );
        let mut max = 0.0_f64;
        let mut max_cnt = 0usize;
        for &v in cols.vals(j) {
            let mag = v.abs();
            if mag > max {
                max = mag;
                max_cnt = 1;
            } else if mag == max {
                max_cnt += 1;
            }
        }
        debug_assert_eq!(
            cols.list(j).len(),
            self.cnt[j],
            "live mirror of col {j} disagrees with the live count"
        );
        #[cfg(feature = "iter-profile")]
        {
            invert_profile::add(&invert_profile::ELIM_REPAIR_COLS, 1);
            invert_profile::add(&invert_profile::ELIM_REPAIR_ENTRIES, self.cnt[j] as u64);
        }
        #[cfg(test)]
        live_arm_fired::bump(&live_arm_fired::READ_REPAIRS);
        self.max[j] = max;
        self.max_cnt[j] = max_cnt;
        self.dirty[j] = false;
    }

    /// The max magnitude of column `j` as the threshold test reads it: in lazy mode a dirty
    /// column is repaired first, so the value is the fresh recompute's either way.
    #[inline]
    fn max_read(&mut self, j: usize, cols: &ColMirror) -> f64 {
        if self.dirty.iget(j) {
            self.repair_one(j, cols);
        }
        self.max.iget(j)
    }

    /// Recompute `max`/`max_cnt` for the dirty columns in one pass over the live rows, then
    /// drain the worklist. Skipped outright (no pass at all) when nothing is dirty.
    fn repair(&mut self, rows: &[Vec<(usize, f64)>], row_live: &[bool]) {
        if self.dirty_cols.is_empty() {
            return;
        }
        for &j in &self.dirty_cols {
            self.max[j] = 0.0;
            self.max_cnt[j] = 0;
        }
        for (row, &live) in rows.iter().zip(row_live) {
            if !live {
                continue;
            }
            for &(j, v) in row {
                if self.dirty[j] {
                    let mag = v.abs();
                    if mag > self.max[j] {
                        self.max[j] = mag;
                        self.max_cnt[j] = 1;
                    } else if mag == self.max[j] {
                        self.max_cnt[j] += 1;
                    }
                }
            }
        }
        for &j in &self.dirty_cols {
            self.dirty[j] = false;
        }
        self.dirty_cols.clear();
    }

    /// Debug-only bit-stability gate: recompute every column's stats fresh from the live rows —
    /// exactly the per-step pass the incremental maintenance replaced — and assert equality, so
    /// the pivot search provably sees byte-identical inputs. Runs at the top of every elimination
    /// step in debug builds (the whole test suite certifies the contract); compiled out in release.
    #[cfg(debug_assertions)]
    fn assert_consistent(&self, rows: &[Vec<(usize, f64)>], row_live: &[bool]) {
        let mut fresh = Self::new(self.cnt.len());
        for (row, &live) in rows.iter().zip(row_live) {
            if !live {
                continue;
            }
            for &(j, v) in row {
                fresh.insert(j, v);
            }
        }
        assert_eq!(self.cnt, fresh.cnt, "incremental col cnt drifted");
        assert_eq!(self.max, fresh.max, "incremental col max drifted");
        assert_eq!(
            self.max_cnt, fresh.max_cnt,
            "incremental col max_cnt drifted"
        );
        // Bucket coherence: every linked column sits in the bucket of its exact live count, and
        // every column with a live entry is linked (so the bucketed search provably sees it).
        for j in 0..self.cnt.len() {
            let key = self.links.key[j];
            if key != NO_LINK {
                assert_eq!(key, fresh.cnt[j], "col {j} bucket key drifted");
            } else {
                assert_eq!(fresh.cnt[j], 0, "col {j} has live entries but is unlinked");
            }
        }
    }

    /// [`repair`](Self::repair) for the flat-CSC kernel: the identical lazy max recompute, but
    /// sourcing the live rows from the flat CSR arena instead of the `Vec<Vec>` active submatrix.
    /// Same rows, same order (rows `0..m`, each in stored column order), same float compares — so the
    /// repaired `max`/`max_cnt` are bit-identical to [`repair`](Self::repair)'s (the byte-identity
    /// contract's Inv 5). Skipped outright when nothing is dirty.
    fn repair_flat(&mut self, rows: &FlatRows, row_live: &[bool]) {
        if self.dirty_cols.is_empty() {
            return;
        }
        for &j in &self.dirty_cols {
            self.max[j] = 0.0;
            self.max_cnt[j] = 0;
        }
        for (i, &live) in row_live.iter().enumerate() {
            if !live {
                continue;
            }
            let (ix, vx) = rows.row(i);
            for (&ju, &v) in ix.iter().zip(vx) {
                let j = ju as usize;
                if self.dirty[j] {
                    let mag = v.abs();
                    if mag > self.max[j] {
                        self.max[j] = mag;
                        self.max_cnt[j] = 1;
                    } else if mag == self.max[j] {
                        self.max_cnt[j] += 1;
                    }
                }
            }
        }
        for &j in &self.dirty_cols {
            self.dirty[j] = false;
        }
        self.dirty_cols.clear();
    }

    /// A fresh recompute of every column's statistics from the live rows of the flat CSR arena,
    /// tombstoned entries (a column id `>= m`) skipped — the reference the debug gates compare
    /// against.
    #[cfg(debug_assertions)]
    fn fresh_flat(m: usize, rows: &FlatRows, row_live: &[bool]) -> Self {
        let mut fresh = Self::new(m);
        for (i, &live) in row_live.iter().enumerate() {
            if !live {
                continue;
            }
            let (ix, vx) = rows.row(i);
            for (&ju, &v) in ix.iter().zip(vx) {
                if (ju as usize) < m {
                    fresh.insert(ju as usize, v);
                }
            }
        }
        fresh
    }

    /// [`assert_consistent`](Self::assert_consistent) for the flat-CSC kernel — the same debug-only
    /// bit-stability gate, reading the flat CSR arena. Localizes any incremental-stats drift to the
    /// exact elimination step, in every debug factorize under the flat backend. A column left
    /// dirty by the lazy repair is stale by design until the search reads it, so its max is
    /// checked where it is read ([`max_read`](Self::max_read) against this same recompute, in
    /// `assert_exact_pick_flat`), not here; in eager mode nothing is dirty at a step's start.
    #[cfg(debug_assertions)]
    fn assert_consistent_flat(&self, rows: &FlatRows, row_live: &[bool]) {
        let fresh = Self::fresh_flat(self.cnt.len(), rows, row_live);
        assert_eq!(self.cnt, fresh.cnt, "incremental col cnt drifted");
        for j in 0..self.cnt.len() {
            assert!(
                self.lazy || !self.dirty[j],
                "col {j} dirty at a step's start in eager mode"
            );
            if self.dirty[j] {
                continue;
            }
            assert_eq!(
                self.max[j].to_bits(),
                fresh.max[j].to_bits(),
                "incremental col {j} max drifted"
            );
            assert_eq!(
                self.max_cnt[j], fresh.max_cnt[j],
                "incremental col {j} max_cnt drifted"
            );
        }
        for j in 0..self.cnt.len() {
            let key = self.links.key[j];
            if key != NO_LINK {
                assert_eq!(key, fresh.cnt[j], "col {j} bucket key drifted");
            } else {
                assert_eq!(fresh.cnt[j], 0, "col {j} has live entries but is unlinked");
            }
        }
    }
}

/// Whether a live entry may be the pivot: a real value (not denormal junk) that passes the
/// relative stability threshold against its column's exact live max — byte-for-byte the same
/// predicate the full sweep applied (the τ-guarantee is untouched).
#[inline]
fn admissible(v: f64, col_max: f64, tau: f64) -> bool {
    let mag = v.abs();
    mag > ZERO_PIVOT && mag >= tau * col_max
}

/// The flat kernel's column→rows adjacency over the active submatrix, in two modes.
///
/// **Lazy** (`live == false`): an append-only index list per column that over-approximates the
/// live rows — a dropped-and-refilled entry is listed twice, a pivoted row stays listed — validated
/// by `row_live` and a row lookup wherever it is read, and compacted in place by the pivot search.
/// The `flat_csc` arm and the row-walk repair run on it.
///
/// **Live** (`live == true`; the `invert_col_repair` seam): every list holds exactly the
/// column's live entries, each with its **value** and its **position in its row**, kept current
/// by the elimination through the row store's position sidecar ([`FlatRows::row_pos`]): a
/// cancelled or pivoted-out entry is swap-deleted and the entry moved into its slot has its row
/// redirected, fill is appended, a changed value is written in place. The column-statistics repair
/// then reads a dirty column's values contiguously, `O(count)`, where the first form of
/// ADR 0098 (the elimination's column-statistics repair walks the dirty columns' adjacency)
/// paid a row lookup per listed row — on a dense bump (cod105, a 1,024-row basis with a
/// 256k-nonzero factor) 73 % of every rebuild.
///
/// Both modes compute the same bits: the pivot search orders its candidates by `(score, row, col)`,
/// a total order independent of list order, and the elimination sorts the pivot column's rows by id
/// before it touches them.
///
/// Arena invariant as [`FlatLists`]: `len[k] <= cap[k]` and `off[k] + cap[k] <= idx.len()`; in
/// live mode `val` and `rpos` are parallel to `idx`, else empty.
struct ColMirror {
    idx: Vec<u32>,
    val: Vec<f64>,
    rpos: Vec<u32>,
    off: Vec<u32>,
    len: Vec<u32>,
    cap: Vec<u32>,
    live: bool,
}

impl Default for ColMirror {
    fn default() -> Self {
        Self::with_lens(&[], 0, false)
    }
}

#[allow(unsafe_code)] // unchecked indexing on a hot path: ADR 0004 (Hot-path zero-overhead policy)
impl ColMirror {
    /// `lens.len()` empty lists, list `k` reserving `lens[k] + slack` slots contiguously (the
    /// count-then-scatter build fills them at zero relocation).
    fn with_lens(lens: &[usize], slack: usize, live: bool) -> Self {
        let mut me = Self {
            idx: Vec::new(),
            val: Vec::new(),
            rpos: Vec::new(),
            off: Vec::new(),
            len: Vec::new(),
            cap: Vec::new(),
            live,
        };
        me.reset_with_lens(lens, slack, live);
        me
    }

    /// [`with_lens`](Self::with_lens) in place: the arenas keep their capacity and are sized,
    /// never zeroed — a slot is written by `push` before it is read.
    fn reset_with_lens(&mut self, lens: &[usize], slack: usize, live: bool) {
        self.live = live;
        self.off.clear();
        self.cap.clear();
        self.len.clear();
        let mut acc = 0u32;
        for &l in lens {
            self.off.push(acc);
            let c = l + slack;
            self.cap.push(c as u32);
            self.len.push(0);
            acc += c as u32;
        }
        self.idx.resize(acc as usize, 0);
        if live {
            self.val.resize(acc as usize, 0.0);
            self.rpos.resize(acc as usize, 0);
        } else {
            self.val.clear();
            self.rpos.clear();
        }
    }

    /// Append `row` to list `k`, preserving order; in live mode with its value `v` and its
    /// position `rpos` in the row. Returns the entry's index within the list. Uses spare slot
    /// capacity when there is any; otherwise relocates the list to the arena tail with one entry
    /// of headroom — indices within the list survive a relocation.
    #[inline]
    fn push(&mut self, k: usize, row: u32, v: f64, rpos: u32) -> u32 {
        debug_assert!(k < self.off.len(), "list {k} out of bounds");
        // SAFETY: `k` asserted above; descriptor reads are in range by the arena invariant.
        let (off, len, cap) = unsafe {
            (
                *self.off.get_unchecked(k) as usize,
                *self.len.get_unchecked(k) as usize,
                *self.cap.get_unchecked(k) as usize,
            )
        };
        if len < cap {
            // SAFETY: `off + cap <= idx.len()` (arena invariant) and `len < cap`; in live mode
            // `val` and `rpos` are parallel to `idx`.
            unsafe {
                *self.idx.get_unchecked_mut(off + len) = row;
                if self.live {
                    *self.val.get_unchecked_mut(off + len) = v;
                    *self.rpos.get_unchecked_mut(off + len) = rpos;
                }
            }
        } else {
            let new_off = self.idx.len();
            self.idx.extend_from_within(off..off + len);
            self.idx.push(row);
            // One slot of headroom beyond what was just written, amortizing repeated growth.
            self.idx.push(0);
            if self.live {
                self.val.extend_from_within(off..off + len);
                self.val.push(v);
                self.val.push(0.0);
                self.rpos.extend_from_within(off..off + len);
                self.rpos.push(rpos);
                self.rpos.push(0);
            }
            self.off[k] = new_off as u32;
            self.cap[k] = (len + 2) as u32;
        }
        self.len[k] = (len + 1) as u32;
        len as u32
    }

    /// List `k`'s entries (the live rows in live mode; an over-approximation in lazy mode).
    #[inline]
    fn list(&self, k: usize) -> &[u32] {
        debug_assert!(k < self.off.len(), "list {k} out of bounds");
        // SAFETY: `k` asserted above; `off + len <= idx.len()` by the arena invariant.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            self.idx.get_unchecked(off..end)
        }
    }

    /// Lazy mode: list `k`'s entries, mutable, for the pivot search's in-place compaction.
    #[inline]
    fn list_mut(&mut self, k: usize) -> &mut [u32] {
        debug_assert!(!self.live, "the live mirror is never compacted in place");
        debug_assert!(k < self.off.len(), "list {k} out of bounds");
        // SAFETY: as `list`.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            self.idx.get_unchecked_mut(off..end)
        }
    }

    /// Lazy mode: shorten list `k` to its first `w` entries after a compaction.
    #[inline]
    fn truncate(&mut self, k: usize, w: usize) {
        debug_assert!(!self.live, "the live mirror is never compacted in place");
        debug_assert!(w <= self.len[k] as usize);
        self.len[k] = w as u32;
    }

    /// Live mode: list `k`'s values, parallel to [`list`](Self::list).
    #[inline]
    fn vals(&self, k: usize) -> &[f64] {
        debug_assert!(self.live, "values exist only on the live mirror");
        debug_assert!(k < self.off.len(), "list {k} out of bounds");
        // SAFETY: as `list`; `val` is parallel to `idx` in live mode.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            self.val.get_unchecked(off..end)
        }
    }

    /// Live mode: list `k`'s entries' positions in their rows, parallel to [`list`](Self::list).
    #[inline]
    fn rposs(&self, k: usize) -> &[u32] {
        debug_assert!(self.live, "row positions exist only on the live mirror");
        debug_assert!(k < self.off.len(), "list {k} out of bounds");
        // SAFETY: as `list`; `rpos` is parallel to `idx` in live mode.
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let end = off + *self.len.get_unchecked(k) as usize;
            self.rpos.get_unchecked(off..end)
        }
    }

    /// Live mode: entry `p` of list `k` takes the value `v`.
    #[inline]
    fn set_val(&mut self, k: usize, p: u32, v: f64) {
        debug_assert!(self.live && k < self.off.len() && p < self.len[k]);
        // SAFETY: `p < len[k]` and `off + len <= val.len()` (arena invariant, live mode).
        unsafe {
            *self
                .val
                .get_unchecked_mut(*self.off.get_unchecked(k) as usize + p as usize) = v;
        }
    }

    /// Live mode: entry `p` of list `k` now sits at position `r` in its row.
    #[inline]
    fn set_rpos(&mut self, k: usize, p: u32, r: u32) {
        debug_assert!(self.live && k < self.off.len() && p < self.len[k]);
        // SAFETY: as `set_val`.
        unsafe {
            *self
                .rpos
                .get_unchecked_mut(*self.off.get_unchecked(k) as usize + p as usize) = r;
        }
    }

    /// Live mode: remove entry `p` of list `k` by moving the list's last entry into its slot.
    /// Returns the moved entry's `(row, rpos)` so the caller redirects that row's sidecar to `p`;
    /// `None` when `p` was the last entry.
    #[inline]
    fn swap_delete(&mut self, k: usize, p: u32) -> Option<(u32, u32)> {
        debug_assert!(self.live && k < self.off.len() && p < self.len[k]);
        // SAFETY: `p < len[k]`, `last < len[k]`, `off + len <= idx.len()` (arena invariant).
        unsafe {
            let off = *self.off.get_unchecked(k) as usize;
            let last = *self.len.get_unchecked(k) as usize - 1;
            *self.len.get_unchecked_mut(k) = last as u32;
            let p = p as usize;
            if p == last {
                return None;
            }
            let row = *self.idx.get_unchecked(off + last);
            let v = *self.val.get_unchecked(off + last);
            let r = *self.rpos.get_unchecked(off + last);
            *self.idx.get_unchecked_mut(off + p) = row;
            *self.val.get_unchecked_mut(off + p) = v;
            *self.rpos.get_unchecked_mut(off + p) = r;
            Some((row, r))
        }
    }
}

/// Test-only firing counters for the live arm's paths — a cancellation tombstoned, a tombstone
/// read by a later scan, a survivor moved by a compacting relocation, a column repaired on read —
/// so the bit-identity gate can show each path ran rather than assume it. Thread-local, so tests
/// running in parallel read their own counts; absent outside `cfg(test)`.
#[cfg(test)]
mod live_arm_fired {
    use std::cell::Cell;
    use std::thread::LocalKey;

    thread_local! {
        pub(super) static CANCEL_TOMBS: Cell<u64> = const { Cell::new(0) };
        pub(super) static TOMB_READS: Cell<u64> = const { Cell::new(0) };
        pub(super) static COMPACT_MOVES: Cell<u64> = const { Cell::new(0) };
        pub(super) static READ_REPAIRS: Cell<u64> = const { Cell::new(0) };
        pub(super) static MAP_BUILDS: Cell<u64> = const { Cell::new(0) };
        pub(super) static MAPPED_UPDATES: Cell<u64> = const { Cell::new(0) };
        pub(super) static MAP_RELEASES: Cell<u64> = const { Cell::new(0) };
        pub(super) static MAP_REUSES: Cell<u64> = const { Cell::new(0) };
    }

    pub(super) fn bump(c: &'static LocalKey<Cell<u64>>) {
        c.with(|x| x.set(x.get() + 1));
    }

    pub(super) fn get(c: &'static LocalKey<Cell<u64>>) -> u64 {
        c.with(Cell::get)
    }
}

/// The live arm's row update over a **tombstoned** slot: row `i` loses its pivot-column entry and
/// every entry the elimination cancels by having its column id overwritten with the tombstone
/// `tomb` (`m`, one past the last column — `dense[m]` is a permanent zero, so a tombstone never
/// reads as an entry of the pivot row), takes its changed values where they sit, and gains the
/// pivot row's fill at the end of its slot. Nothing moves except at a relocation, which drops the
/// tombstones and re-stamps the survivors' mirror positions; the live entries keep their relative
/// ORDER (fill appends in `touched` order), which is what keeps the bits: the U row is copied from
/// the row store in stored order, tombstones skipped, and every solve sums it in that order.
///
/// The work is therefore one read-only pass over the slot — a column id and its `dense` slot an
/// entry — plus the update itself on the entries the pivot row touches. A row in the pivot column
/// that holds hundreds of entries the pivot row does not touch is read, not rewritten: no shift,
/// no mirror re-stamp, no per-entry mark (the shifting form paid all three on every entry behind
/// the first drop; on a bump whose long rows sit in most pivot columns that was the factorization).
///
/// The pivot column's entry sits at `pc_slot`, which the caller reads from the column's mirror.
/// `eliminate == false` is the degenerate-multiplier case: the pivot column is dropped and nothing
/// else changes (no statistics or mirror traffic). The statistics calls run in the shifting form's
/// order — one change or removal per touched entry in row order, then the fill's inserts in
/// `touched` order. The bucket lists the capped search walks would come out the same in any order:
/// every column a step relinks is a pivot-row column, and the commit relinks each of them last, in
/// the pivot row's order.
///
/// `live` is the row's live count on entry; returns its live count after the update and the number
/// of fill entries appended. A touched column the row holds is marked in `in_row` by the scan and
/// unmarked by the fill loop, which walks every touched column, so the marks leave clear with no
/// pass of their own.
#[allow(clippy::too_many_arguments)]
#[allow(unsafe_code)] // unchecked indexing on a hot path: ADR 0004 (Hot-path zero-overhead policy)
fn rewrite_row_tomb(
    rows: &mut FlatRows,
    i: usize,
    pc_slot: usize,
    tomb: u32,
    mut live: usize,
    mult: f64,
    eliminate: bool,
    dense: &[f64],
    in_row: &mut [bool],
    touched: &[usize],
    stats: &mut ColStats,
    col_rows: &mut ColMirror,
) -> (usize, u64) {
    debug_assert!(i < rows.off.len(), "row {i} out of bounds");
    debug_assert_eq!(
        rows.pos.len(),
        rows.idx.len(),
        "position sidecar not enabled"
    );
    debug_assert!(dense.len() > tomb as usize && dense[tomb as usize] == 0.0);
    // SAFETY: for the whole function, `i` asserted above; `off + cap <= idx.len() == val.len() ==
    // pos.len()` by the arena invariant and the sidecar's parallel sizing; `pc_slot` and the scan
    // cursor `s` stay below `len <= cap`; a column id read from the slot is `< m` or the tombstone
    // `m`, and `dense` has `m + 1` slots; a fill append happens only after the capacity check (or
    // the relocation) below; a redirect writes `pos[off[mi] + mr]` with `mr < len[mi]` from the
    // mirror's own record of that entry.
    unsafe {
        let mut off = *rows.off.get_unchecked(i) as usize;
        let mut len = *rows.len.get_unchecked(i) as usize;
        let mut cap = *rows.cap.get_unchecked(i) as usize;
        debug_assert!(
            pc_slot < len,
            "row {i}: pivot slot {pc_slot} past its {len} slots"
        );
        // The pivot column's entry: eliminated to zero, and column pc dies with the step.
        *rows.idx.get_unchecked_mut(off + pc_slot) = tomb;
        live -= 1;
        if !eliminate {
            return (live, 0);
        }
        #[cfg(feature = "iter-profile")]
        let mut pf_hits = 0u64;
        for s in 0..len {
            let j = *rows.idx.get_unchecked(off + s) as usize;
            let dj = *dense.get_unchecked(j);
            if dj == 0.0 {
                #[cfg(test)]
                if j == tomb as usize && s != pc_slot {
                    live_arm_fired::bump(&live_arm_fired::TOMB_READS);
                }
                continue;
            }
            #[cfg(feature = "iter-profile")]
            {
                pf_hits += 1;
            }
            in_row.iset(j, true);
            let v = *rows.val.get_unchecked(off + s);
            let p = *rows.pos.get_unchecked(off + s);
            let nv = v - mult * dj;
            if nv != 0.0 {
                stats.change(j, v, nv);
                col_rows.set_val(j, p, nv);
                *rows.val.get_unchecked_mut(off + s) = nv;
            } else {
                stats.remove(j, v);
                *rows.idx.get_unchecked_mut(off + s) = tomb;
                live -= 1;
                #[cfg(test)]
                live_arm_fired::bump(&live_arm_fired::CANCEL_TOMBS);
                if let Some((mi, mr)) = col_rows.swap_delete(j, p) {
                    // The moved entry belongs to another row (a row has one entry per
                    // column); redirect its sidecar to the slot it now fills.
                    let mo = *rows.off.get_unchecked(mi as usize) as usize;
                    *rows.pos.get_unchecked_mut(mo + mr as usize) = p;
                }
            }
        }
        // Fill: pivot-row columns the row lacked, appended in `touched` order; the column's
        // live list gains the entry first so its position is known. A column the row held is
        // unmarked as the walk passes it.
        let mut fill = 0u64;
        for &j in touched {
            if in_row.iget(j) {
                in_row.iset(j, false);
                continue;
            }
            let nv = -mult * dense.iget(j);
            if nv == 0.0 {
                continue;
            }
            if len == cap {
                // Relocate the live entries to the arena tail with geometric headroom (the
                // `growth` policy of `replace_row`), dropping the tombstones: a survivor whose
                // position in the row changes has its mirror position re-stamped.
                let new_off = rows.idx.len();
                let new_cap = (live + 1) * rows.growth as usize;
                rows.idx.reserve(new_cap);
                rows.val.reserve(new_cap);
                rows.pos.reserve(new_cap);
                let mut w = 0usize;
                for s in 0..len {
                    let jj = *rows.idx.get_unchecked(off + s);
                    if jj == tomb {
                        continue;
                    }
                    let vv = *rows.val.get_unchecked(off + s);
                    let pp = *rows.pos.get_unchecked(off + s);
                    rows.idx.push(jj);
                    rows.val.push(vv);
                    rows.pos.push(pp);
                    if w != s {
                        #[cfg(feature = "iter-profile")]
                        invert_profile::add(&invert_profile::ELIM_MOVED, 1);
                        #[cfg(test)]
                        live_arm_fired::bump(&live_arm_fired::COMPACT_MOVES);
                        col_rows.set_rpos(jj as usize, pp, w as u32);
                    }
                    w += 1;
                }
                debug_assert_eq!(w, live, "row {i}: live count vs the slot's live entries");
                rows.idx.resize(new_off + new_cap, 0);
                rows.val.resize(new_off + new_cap, 0.0);
                rows.pos.resize(new_off + new_cap, 0);
                *rows.off.get_unchecked_mut(i) = new_off as u32;
                *rows.cap.get_unchecked_mut(i) = new_cap as u32;
                off = new_off;
                cap = new_cap;
                len = w;
            }
            let p = col_rows.push(j, i as u32, nv, len as u32);
            *rows.idx.get_unchecked_mut(off + len) = j as u32;
            *rows.val.get_unchecked_mut(off + len) = nv;
            *rows.pos.get_unchecked_mut(off + len) = p;
            stats.insert(j, nv);
            len += 1;
            live += 1;
            fill += 1;
        }
        *rows.len.get_unchecked_mut(i) = len as u32;
        #[cfg(feature = "iter-profile")]
        invert_profile::add(&invert_profile::ELIM_HITS, pf_hits);
        (live, fill)
    }
}

/// "Column not in the row" in a [`SlotMaps`] map, and "no compact id" in its column index.
const NO_SLOT: u32 = u32::MAX;

/// The live arm's **slot maps**: for a long row, a map from every active column to that column's
/// slot in the row (or [`NO_SLOT`]), so an update finds the pivot row's columns in the row by
/// lookup instead of reading the row's whole slot.
///
/// A map is indexed by a compact id over the columns still active when the first map is built
/// (`cid`), so it is as long as the bump, not the basis. No other column can appear in a live row
/// later: fill lands only in the pivot row's columns, and the pivot row's own entries keep those
/// counted until the step commits. Building a map costs about the bump's order, so a row is mapped
/// when the slot entries its scans have read reach it (`price`) — rent or buy: the map is bought
/// once the rent paid equals its price, which keeps a row's reads within twice what the cheaper of
/// the two choices would have cost in hindsight. A row that never reads that many entries is never
/// mapped, so a sparse bump builds none.
///
/// The maps live for one inversion. A pivot row's map is cleared through its own live entries and
/// its block reused, so the pool holds one block per row mapped at the same time, at most. The
/// per-row arrays live in the kernel's working set: under the persist seam an inversion leaves them
/// zero ([`end`](Self::end)) and the next one takes them as they are, so a map costs an inversion
/// nothing until a row is mapped.
#[derive(Default)]
struct SlotMaps {
    /// `which[i]`: one past the index of row `i`'s block in `pool`, or 0 for no map — zero for
    /// "none" so the array is allocated zeroed, as `paid` is.
    which: Vec<u32>,
    /// `paid[i]`: the slot entries row `i`'s scans have read.
    paid: Vec<u32>,
    /// The maps, `size` entries each.
    pool: Vec<u32>,
    /// Released blocks, every entry [`NO_SLOT`], for the next build.
    free: Vec<u32>,
    /// `cid[j]`: column `j`'s compact id, or [`NO_SLOT`]; empty until the first build.
    cid: Vec<u32>,
    /// The compact ids of this step's `touched` columns, in `touched` order.
    touched_c: Vec<u32>,
    /// The step `touched_c` was gathered for (`usize::MAX`: none yet).
    touched_step: usize,
    /// A map's length: the columns active at the first build (0 until then).
    size: usize,
    /// The reads at which a row is mapped: the bump's order.
    price: usize,
}

#[allow(unsafe_code)] // unchecked indexing on a hot path: ADR 0004 (Hot-path zero-overhead policy)
impl SlotMaps {
    /// Ready the maps for an inversion of order `m` priced at `price` reads. Under the persist seam
    /// the per-row arrays the last inversion left zero are taken as they are; otherwise, or when
    /// the order changed, they are allocated zeroed.
    fn begin(&mut self, m: usize, price: usize, persist: bool) {
        if !persist || self.which.len() != m {
            self.which = vec![0; m];
            self.paid = vec![0; m];
        }
        debug_assert!(
            self.which.iter().all(|&w| w == 0) && self.paid.iter().all(|&p| p == 0),
            "an inversion starts with no map and nothing paid"
        );
        self.pool.clear();
        self.free.clear();
        self.cid.clear();
        self.touched_c.clear();
        self.touched_step = usize::MAX;
        self.size = 0;
        self.price = price;
    }

    /// The elimination finished: every mapped row was released at its pivot, so `which` is zero
    /// again; zero what the scans paid, row by row over the bump's pivot rows, the only rows a scan
    /// charges.
    fn end(&mut self, pivoted: &[usize]) {
        for &i in pivoted {
            self.paid.iset(i, 0);
        }
        debug_assert!(
            self.which.iter().all(|&w| w == 0) && self.paid.iter().all(|&p| p == 0),
            "an inversion ends with no map and nothing paid"
        );
    }

    /// Whether row `i` has a map.
    #[inline]
    fn mapped(&self, i: usize) -> bool {
        self.which.iget(i) != 0
    }

    /// Charge a scan of `len` slot entries to row `i`, or — when the reads paid with this one
    /// would reach the price — report that the row is to be mapped instead of scanned.
    #[inline]
    fn scan_or_map(&mut self, i: usize, len: usize) -> bool {
        let paid = self.paid.iget(i) as usize + len;
        if paid >= self.price {
            return true;
        }
        self.paid.iset(i, paid as u32);
        false
    }

    /// Make row `i`'s map ready for `step`: number the active columns (`cnt[j] > 0`) at the first
    /// build, build the row's map if it has none, and gather the compact ids of the step's
    /// `touched` once.
    fn prepare(
        &mut self,
        i: usize,
        step: usize,
        rows: &FlatRows,
        touched: &[usize],
        cnt: &[usize],
    ) {
        if self.cid.is_empty() {
            self.cid.resize(cnt.len(), NO_SLOT);
            let mut n = 0u32;
            for (j, &c) in cnt.iter().enumerate() {
                if c > 0 {
                    self.cid.iset(j, n);
                    n += 1;
                }
            }
            self.size = n as usize;
        }
        if !self.mapped(i) {
            self.build(i, rows);
        }
        if self.touched_step != step {
            let cid = &self.cid;
            self.touched_c.clear();
            self.touched_c.extend(touched.iter().map(|&j| cid.iget(j)));
            debug_assert!(
                self.touched_c.iter().all(|&c| c != NO_SLOT),
                "a pivot-row column has no compact id"
            );
            self.touched_step = step;
        }
    }

    /// Build row `i`'s map from its slot (tombstones skipped), in a released block if there is one.
    fn build(&mut self, i: usize, rows: &FlatRows) {
        let size = self.size;
        let k = match self.free.pop() {
            Some(k) => {
                #[cfg(test)]
                live_arm_fired::bump(&live_arm_fired::MAP_REUSES);
                k as usize
            }
            None => {
                let k = self.pool.len() / size;
                self.pool.resize(self.pool.len() + size, NO_SLOT);
                k
            }
        };
        let cid = &self.cid;
        let m = cid.len();
        let map = &mut self.pool[k * size..(k + 1) * size];
        debug_assert!(
            map.iter().all(|&s| s == NO_SLOT),
            "a block is clear when a build takes it"
        );
        for (s, &ju) in rows.row_idx(i).iter().enumerate() {
            let j = ju as usize;
            if j < m {
                map.iset(cid.iget(j) as usize, s as u32);
            }
        }
        self.which.iset(i, k as u32 + 1);
        #[cfg(feature = "iter-profile")]
        {
            invert_profile::add(&invert_profile::ELIM_MAP_BUILDS, 1);
            invert_profile::raise(&invert_profile::ELIM_MAP_POOL_MAX, self.pool.len() as u64);
        }
        #[cfg(test)]
        live_arm_fired::bump(&live_arm_fired::MAP_BUILDS);
    }

    /// Row `i` is the step's pivot row and leaves the bump: clear its map through its live
    /// entries, which the map names exactly, and keep the block for the next build.
    fn release(&mut self, i: usize, rows: &FlatRows) {
        if !self.mapped(i) {
            return;
        }
        let k = self.which.iget(i) as usize - 1;
        let size = self.size;
        let cid = &self.cid;
        let m = cid.len();
        let map = &mut self.pool[k * size..(k + 1) * size];
        for &ju in rows.row_idx(i) {
            let j = ju as usize;
            if j < m {
                map.iset(cid.iget(j) as usize, NO_SLOT);
            }
        }
        self.which.iset(i, 0);
        self.free.push(k as u32);
        #[cfg(test)]
        live_arm_fired::bump(&live_arm_fired::MAP_RELEASES);
    }

    /// Row `i`'s map, the compact column ids and this step's compact `touched`. Row `i` must be
    /// mapped and prepared for the step.
    #[inline]
    fn parts(&mut self, i: usize) -> (&mut [u32], &[u32], &[u32]) {
        debug_assert!(self.mapped(i));
        let k = self.which.iget(i) as usize - 1;
        let size = self.size;
        // SAFETY: a mapped row's index names a `size`-long block of `pool` that `build` allocated.
        let map = unsafe { self.pool.get_unchecked_mut(k * size..(k + 1) * size) };
        (map, &self.cid, &self.touched_c)
    }
}

/// Debug-only: every live mapped row's map names each of its live entries' slots and nothing
/// else, and every released block is clear. Runs at every step of a debug factorize.
#[cfg(debug_assertions)]
fn assert_maps_consistent(rows: &FlatRows, row_live: &[bool], maps: &SlotMaps) {
    let m = maps.which.len();
    let size = maps.size;
    for (i, &live) in row_live.iter().enumerate() {
        if !live || !maps.mapped(i) {
            continue;
        }
        let k = maps.which[i] as usize - 1;
        let map = &maps.pool[k * size..(k + 1) * size];
        let mut named = 0usize;
        for (s, &ju) in rows.row_idx(i).iter().enumerate() {
            let j = ju as usize;
            if j < m {
                let c = maps.cid[j];
                assert_ne!(c, NO_SLOT, "row {i}: col {j} has no compact id");
                assert_eq!(
                    map[c as usize], s as u32,
                    "row {i}: col {j}'s map entry vs its slot {s}"
                );
                named += 1;
            }
        }
        let set = map.iter().filter(|&&x| x != NO_SLOT).count();
        assert_eq!(
            set, named,
            "row {i}: its map names {set} slots, the row holds {named}"
        );
    }
    for &k in &maps.free {
        let k = k as usize;
        assert!(
            maps.pool[k * size..(k + 1) * size]
                .iter()
                .all(|&s| s == NO_SLOT),
            "released block {k} is not clear"
        );
    }
}

/// [`rewrite_row_tomb`] for a row with a slot map: the same update — the pivot column's entry and
/// each cancellation tombstoned, changed values written where they sit, fill appended at the
/// slot's end in `touched` order — found by walking the pivot row's columns through `map` instead
/// of reading the slot, `O(touched)` against `O(slot)`. One pass does the updates and the fill,
/// so the statistics calls interleave where the scan form runs all updates first; the count
/// buckets end the step the same (every column a step relinks is a pivot-row column the commit
/// relinks last), each column's max, multiplicity and dirty mark depend only on that column's
/// own calls, and the fill keeps `touched` order, so the bits are the scan form's.
///
/// The map is kept exact: a tombstoned column's entry is cleared, a fill's set to its slot, and a
/// relocation re-points every survivor.
#[allow(clippy::too_many_arguments)]
#[allow(unsafe_code)] // unchecked indexing on a hot path: ADR 0004 (Hot-path zero-overhead policy)
fn rewrite_row_mapped(
    rows: &mut FlatRows,
    i: usize,
    pc: usize,
    pc_slot: usize,
    tomb: u32,
    mut live: usize,
    mult: f64,
    eliminate: bool,
    dense: &[f64],
    map: &mut [u32],
    cid: &[u32],
    touched: &[usize],
    touched_c: &[u32],
    stats: &mut ColStats,
    col_rows: &mut ColMirror,
) -> (usize, u64) {
    debug_assert!(i < rows.off.len(), "row {i} out of bounds");
    debug_assert_eq!(touched.len(), touched_c.len());
    let pc_c = cid.iget(pc) as usize;
    debug_assert_eq!(
        map.iget(pc_c),
        pc_slot as u32,
        "row {i}: map vs the pivot slot"
    );
    // SAFETY: for the whole function, as `rewrite_row_tomb`; a slot read from the map is `< len` by
    // the map's exactness, every column id indexed into `dense` and `cid` is `< m`, and every
    // compact id indexed into `map` is `< size`.
    unsafe {
        let mut off = *rows.off.get_unchecked(i) as usize;
        let mut len = *rows.len.get_unchecked(i) as usize;
        let mut cap = *rows.cap.get_unchecked(i) as usize;
        *rows.idx.get_unchecked_mut(off + pc_slot) = tomb;
        map.iset(pc_c, NO_SLOT);
        live -= 1;
        if !eliminate {
            return (live, 0);
        }
        #[cfg(feature = "iter-profile")]
        let mut pf_hits = 0u64;
        let mut fill = 0u64;
        for (&j, &jc) in touched.iter().zip(touched_c) {
            let jc = jc as usize;
            let dj = dense.iget(j);
            let s = map.iget(jc);
            if s != NO_SLOT {
                #[cfg(feature = "iter-profile")]
                {
                    pf_hits += 1;
                }
                let s = s as usize;
                let v = *rows.val.get_unchecked(off + s);
                let p = *rows.pos.get_unchecked(off + s);
                let nv = v - mult * dj;
                if nv != 0.0 {
                    stats.change(j, v, nv);
                    col_rows.set_val(j, p, nv);
                    *rows.val.get_unchecked_mut(off + s) = nv;
                } else {
                    stats.remove(j, v);
                    *rows.idx.get_unchecked_mut(off + s) = tomb;
                    map.iset(jc, NO_SLOT);
                    live -= 1;
                    #[cfg(test)]
                    live_arm_fired::bump(&live_arm_fired::CANCEL_TOMBS);
                    if let Some((mi, mr)) = col_rows.swap_delete(j, p) {
                        let mo = *rows.off.get_unchecked(mi as usize) as usize;
                        *rows.pos.get_unchecked_mut(mo + mr as usize) = p;
                    }
                }
                continue;
            }
            let nv = -mult * dj;
            if nv == 0.0 {
                continue;
            }
            if len == cap {
                // Relocate the live entries, dropping the tombstones; every survivor's mirror
                // position and map entry follow it.
                let new_off = rows.idx.len();
                let new_cap = (live + 1) * rows.growth as usize;
                rows.idx.reserve(new_cap);
                rows.val.reserve(new_cap);
                rows.pos.reserve(new_cap);
                let mut w = 0usize;
                for s in 0..len {
                    let jj = *rows.idx.get_unchecked(off + s);
                    if jj == tomb {
                        continue;
                    }
                    let vv = *rows.val.get_unchecked(off + s);
                    let pp = *rows.pos.get_unchecked(off + s);
                    rows.idx.push(jj);
                    rows.val.push(vv);
                    rows.pos.push(pp);
                    if w != s {
                        #[cfg(feature = "iter-profile")]
                        invert_profile::add(&invert_profile::ELIM_MOVED, 1);
                        #[cfg(test)]
                        live_arm_fired::bump(&live_arm_fired::COMPACT_MOVES);
                        col_rows.set_rpos(jj as usize, pp, w as u32);
                        map.iset(cid.iget(jj as usize) as usize, w as u32);
                    }
                    w += 1;
                }
                debug_assert_eq!(w, live, "row {i}: live count vs the slot's live entries");
                rows.idx.resize(new_off + new_cap, 0);
                rows.val.resize(new_off + new_cap, 0.0);
                rows.pos.resize(new_off + new_cap, 0);
                *rows.off.get_unchecked_mut(i) = new_off as u32;
                *rows.cap.get_unchecked_mut(i) = new_cap as u32;
                off = new_off;
                cap = new_cap;
                len = w;
            }
            let p = col_rows.push(j, i as u32, nv, len as u32);
            *rows.idx.get_unchecked_mut(off + len) = j as u32;
            *rows.val.get_unchecked_mut(off + len) = nv;
            *rows.pos.get_unchecked_mut(off + len) = p;
            map.iset(jc, len as u32);
            stats.insert(j, nv);
            len += 1;
            live += 1;
            fill += 1;
        }
        *rows.len.get_unchecked_mut(i) = len as u32;
        #[cfg(feature = "iter-profile")]
        invert_profile::add(&invert_profile::ELIM_HITS, pf_hits);
        #[cfg(test)]
        live_arm_fired::bump(&live_arm_fired::MAPPED_UPDATES);
        (live, fill)
    }
}

/// Debug-only: the live mirror agrees with the row store entry for entry — every live row's
/// entries sit where their sidecar says, with their value and their slot in the row, tombstones
/// skipped — and every live column's list is exactly as long as its count, and every live row's
/// bucket key is its live entry count. Runs at every step of a debug factorize.
#[cfg(debug_assertions)]
fn assert_mirror_consistent(
    rows: &FlatRows,
    row_live: &[bool],
    stats: &ColStats,
    row_links: &CountLinks,
    cols: &ColMirror,
) {
    let m = stats.cnt.len();
    for (i, &live) in row_live.iter().enumerate() {
        if !live {
            continue;
        }
        let (ix, vx) = rows.row(i);
        let px = rows.row_pos(i);
        let live_entries = ix.iter().filter(|&&ju| (ju as usize) < m).count();
        assert_eq!(
            row_links.key[i], live_entries,
            "row {i}: bucket key vs live entries"
        );
        for (e, ((&ju, &v), &p)) in ix.iter().zip(vx).zip(px).enumerate() {
            let j = ju as usize;
            if j >= m {
                continue; // a tombstone
            }
            let list = cols.list(j);
            assert!(
                (p as usize) < list.len(),
                "row {i} entry {e}: position {p} past col {j}'s {} entries",
                list.len()
            );
            assert_eq!(
                list[p as usize] as usize, i,
                "col {j} slot {p} names another row"
            );
            assert_eq!(
                cols.vals(j)[p as usize].to_bits(),
                v.to_bits(),
                "col {j} slot {p}: mirrored value drifted from row {i}"
            );
            assert_eq!(
                cols.rpos[cols.off[j] as usize + p as usize] as usize,
                e,
                "col {j} slot {p}: row position drifted"
            );
        }
    }
    for j in 0..stats.cnt.len() {
        if stats.links.key[j] != NO_LINK {
            assert_eq!(
                cols.list(j).len(),
                stats.cnt[j],
                "col {j}: mirror length vs count"
            );
        }
    }
}

/// Scratch for [`choose_pivot`]'s in-place compaction of the lazy `col_rows` lists: an
/// epoch-stamped per-row marker dedups ids without an `O(m)` clear per scan.
struct ScanMarks {
    seen: Vec<u32>,
    epoch: u32,
}

impl Default for ScanMarks {
    fn default() -> Self {
        Self::new(0)
    }
}

impl ScanMarks {
    fn new(m: usize) -> Self {
        Self {
            seen: vec![0; m],
            epoch: 0,
        }
    }

    /// [`new`](Self::new) in place. A mark from an earlier scan is stale by the epoch rule, so
    /// a buffer already of size `m` is kept as it is; a resized one starts its epochs over.
    fn reset(&mut self, m: usize) {
        if self.seen.len() != m {
            self.seen.clear();
            self.seen.resize(m, 0);
            self.epoch = 0;
        }
    }

    /// Start a new scan; returns the fresh epoch. Re-zeroes the marks the one time it laps.
    #[inline]
    fn begin(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen.iter_mut().for_each(|x| *x = 0);
            self.epoch = 1;
        }
        self.epoch
    }
}

/// Choose the elimination pivot by **bucketed Markowitz search** (Suhl–Suhl / MA48 / HiGHS
/// lineage). Walk the column and row count buckets in
/// ascending count order, score only the candidates reached, and stop once no unexamined entry
/// can win: after the count-`k` buckets are exhausted, every unexamined entry lies in a column
/// *and* a row of count `> k`, so its score is at least `k²` — the walk ends when
/// `best_score < k²` (strictly, so a tie at the bound is still found and the pinned tie-break
/// stays global). The bound is exact: the default search returns the same pivot an exhaustive
/// sweep would, in `O(|bucket| · count)` instead of `O(live nnz)` per step.
///
/// With `limit = Some(n)` the search additionally accepts the best-so-far once `n` candidate
/// columns/rows have been examined, or immediately on a zero-fill (singleton) pivot — the same
/// candidate cap of 8 HiGHS uses — but only from count level 2 up: **level 1 is always
/// scanned in full**, so the zero-fill (singleton) pivots keep the pinned global tie-break in
/// every mode. (Measured: an instant first-singleton accept flipped the ill-conditioned drift
/// canary to a spurious singular — which zero-fill pivot goes first is numerically load-bearing
/// on knife-edge bases, while capping levels ≥ 2 only trades fill.) The cap still trades exact
/// score minimality for a hard bound on search cost; the chosen pivot is always threshold-stable,
/// but *which* minimal pivot is found then depends on bucket order, so the cap is a pivot-order
/// change gated separately.
///
/// Ties on the score break to the lowest row index, then the lowest column index — the pinned
/// deterministic tie-break from the sign-off. Returns `None` when no live entry passes the
/// stability threshold; the caller falls back to the full largest-magnitude sweep (rare, and
/// exactly the old in-sweep fallback choice).
#[allow(clippy::too_many_arguments)] // the search's flattened state; `tau` rides beside `limit`
fn choose_pivot(
    rows: &[Vec<(usize, f64)>],
    row_live: &[bool],
    stats: &ColStats,
    row_links: &CountLinks,
    col_rows: &mut [Vec<usize>],
    marks: &mut ScanMarks,
    limit: Option<usize>,
    tau: f64,
) -> Option<(usize, usize, f64)> {
    let m = rows.len();
    // (score, row, col, value); the tuple order is the pinned tie-break.
    let mut best: Option<(usize, usize, usize, f64)> = None;
    let mut examined = 0usize;

    'levels: for k in 1..=m {
        // Early exit: every unexamined entry has row and column count ≥ k, hence score ≥ (k−1)².
        if let Some((score, ..)) = best
            && score < (k - 1) * (k - 1)
        {
            break;
        }

        // --- columns of live count k ---
        let mut j = stats.links.head[k];
        while j != NO_LINK {
            // Compact-and-validate the lazy col→rows adjacency in place (Part 1 keeps it
            // over-approximate): keep the ids that are live, still hold column `j`, and aren't
            // duplicates — afterwards the list is exactly the column's live rows, so repeated
            // scans of a long-lived candidate column don't re-pay for dead garbage.
            let epoch = marks.begin();
            let list = &mut col_rows[j];
            let mut w = 0;
            let mut pruned_any = false;
            for r in 0..list.len() {
                let i = list[r];
                if !row_live[i] || marks.seen[i] == epoch {
                    continue;
                }
                // Score-prune before the probe: the candidate's score depends only on row/col
                // counts, so when `(score, i, j)` cannot beat `best` the O(row) holds-`j` probe
                // is pure waste — measured 65% of the 75.8M greenbea probes. The pruned id is
                // RETAINED un-validated (the list stays an over-approximation; the next un-pruned
                // scan re-compacts it) and NOT marked seen (`best` only tightens within a scan,
                // so a duplicate prunes identically). The pick is unchanged: pruned candidates
                // lose the `(score, row, col)` tie-break by construction, bit-identical factors
                // (the debug `assert_exact_pick` below certifies exactly this).
                if let Some((bs, bi, bj, _)) = best {
                    let score = rows[i].len().saturating_sub(1) * (k - 1);
                    if (score, i, j) >= (bs, bi, bj) {
                        list[w] = i;
                        w += 1;
                        pruned_any = true;
                        continue;
                    }
                }
                let Some(&(_, v)) = rows[i].iter().find(|&&(c, _)| c == j) else {
                    continue;
                };
                marks.seen[i] = epoch;
                list[w] = i;
                w += 1;
                if admissible(v, stats.max[j], tau) {
                    let score = rows[i].len().saturating_sub(1) * (k - 1);
                    if best.is_none_or(|(bs, bi, bj, _)| (score, i, j) < (bs, bi, bj)) {
                        best = Some((score, i, j, v));
                    }
                }
            }
            list.truncate(w);
            // Exact compaction only holds when nothing was pruned (a pruned id may be stale).
            debug_assert!(
                pruned_any || w == stats.cnt[j],
                "col_rows[{j}] disagrees with the live count"
            );
            examined += 1;
            if let (Some(lim), Some((score, ..))) = (limit, best)
                && k >= 2
                && (score == 0 || examined >= lim)
            {
                break 'levels;
            }
            j = stats.links.next[j];
        }

        // --- rows of live count k ---
        let mut i = row_links.head[k];
        while i != NO_LINK {
            for &(j2, v) in &rows[i] {
                // Score first, admissibility second (same `best` updates — the two predicates
                // commute): most entries cannot beat `best`, so checking the count-only score
                // first skips the `stats.max[j2]` load + magnitude test on every non-improver
                // (one random-access load per entry instead of two; 124M entries on greenbea).
                let score = (k - 1) * stats.cnt[j2].saturating_sub(1);
                if let Some((bs, bi, bj, _)) = best
                    && (score, i, j2) >= (bs, bi, bj)
                {
                    continue;
                }
                if admissible(v, stats.max[j2], tau) {
                    best = Some((score, i, j2, v));
                }
            }
            examined += 1;
            if let (Some(lim), Some((score, ..))) = (limit, best)
                && k >= 2
                && (score == 0 || examined >= lim)
            {
                break 'levels;
            }
            i = row_links.next[i];
        }
    }

    best.map(|(_, i, j, v)| (i, j, v))
}

/// Debug-only validation bar: the exact-mode bucketed pick must be the global argmin of
/// `(score, row, col)` over the threshold-passing live entries — recomputed here by the very
/// exhaustive sweep the buckets replaced — proving the `k²` early-exit bound and the bucket
/// maintenance correct, not just fast (the search-cost twin of [`ColStats::assert_consistent`]).
#[cfg(debug_assertions)]
fn assert_exact_pick(
    picked: Option<(usize, usize, f64)>,
    rows: &[Vec<(usize, f64)>],
    row_live: &[bool],
    stats: &ColStats,
    tau: f64,
) {
    let mut want: Option<(usize, usize, usize, f64)> = None;
    for (i, row) in rows.iter().enumerate() {
        if !row_live[i] {
            continue;
        }
        for &(j, v) in row {
            if !admissible(v, stats.max[j], tau) {
                continue;
            }
            let score = row.len().saturating_sub(1) * stats.cnt[j].saturating_sub(1);
            if want.is_none_or(|(bs, bi, bj, _)| (score, i, j) < (bs, bi, bj)) {
                want = Some((score, i, j, v));
            }
        }
    }
    match (picked, want) {
        (None, None) => {}
        (Some((pi, pj, pv)), Some((_, wi, wj, wv))) => {
            assert_eq!(
                (pi, pj),
                (wi, wj),
                "bucketed pick is not the pinned min-Markowitz pivot"
            );
            assert_eq!(pv.to_bits(), wv.to_bits(), "pivot value mismatch");
        }
        (p, w) => panic!("bucketed search found {p:?}, exhaustive reference found {w:?}"),
    }
}

/// The from-scratch LU **factor arrays**, in elimination order (step `k = 0..m`) — the output an
/// [`InvertKernel`] fills. A **borrowed view** over [`SparseLu`]'s own storage (not owned buffers),
/// so a kernel writes the very arrays the solves already read with zero copy or extra allocation; the
/// solve-side state (`u_perm`, the transpose adjacency, the eta file) stays on `SparseLu`. The caller
/// hands the kernel these arrays **pre-cleared** (`piv_row`/`piv_col`/`l_cols`/`u_rows`/`diag` empty;
/// `row_step`/`col_step` sized `m`, overwritten in full).
///
/// Byte-identity across kernels is byte-identity *here*: same pivot sequence + same elimination
/// arithmetic + the off-diagonal `u_rows`/`diag` split ⇒ bit-identical arrays — the bar a
/// factorization-backend rewrite must clear.
pub(super) struct FactorArrays<'a> {
    /// Original basis row chosen as pivot at step `k`.
    pub(super) piv_row: &'a mut Vec<usize>,
    /// Original basis column chosen as pivot at step `k`.
    pub(super) piv_col: &'a mut Vec<usize>,
    /// `row_step[orig_row] = k` — the step at which `orig_row` was the pivot row.
    pub(super) row_step: &'a mut Vec<usize>,
    /// `col_step[orig_col] = k` — the step at which `orig_col` was the pivot col.
    pub(super) col_step: &'a mut Vec<usize>,
    /// L multipliers below the pivot at step `k` (step-indexed after the final remap).
    pub(super) l_cols: &'a mut FlatRows,
    /// U pivot row at step `k`, **off-diagonal only** (the pivot lives in `diag[k]`).
    pub(super) u_rows: &'a mut FlatRows,
    /// Diagonal pivot value at step `k`.
    pub(super) diag: &'a mut Vec<f64>,
}

/// The pluggable **from-scratch INVERT kernel** (ADR 0002 (Pluggable strategies) static seam, Phase 0): factor the `m`
/// basis columns into `L`/`U` in elimination order, writing the [`FactorArrays`]. Everything around
/// it — FTRAN/BTRAN, the Forrest–Tomlin update, the transpose adjacency, `u_perm` — stays on
/// [`SparseLu`] and reads the arrays this produces, so a challenger kernel is a **drop-in factorize
/// backend that never touches the solves**.
///
/// **Cold seam.** `invert` runs once per refactorize, never on the FTRAN/BTRAN hot path, so the
/// backend is selected through a trait object at **zero hot-path cost** (the hot path never
/// dispatches through it) — the ADR 0004 (Hot-path zero-overhead policy) bar holds by construction.
/// The reference is [`MarkowitzInvert`]; the flat-CSC INVERT plugs in default-off, byte-identical:
/// it must produce bit-identical factor arrays to it.
// **Cold seam.** `invert` runs once per refactorize, never on the FTRAN/BTRAN hot path, so the
// backend is selected through a trait object at **zero hot-path cost** (the hot path never dispatches
// through it) — the ADR 0004 (Hot-path zero-overhead policy) bar holds by construction.
// The shipped default is [`MarkowitzInvert`]; the flat-CSC INVERT plugs in default-off,
// byte-identical: it must produce bit-identical factor arrays to the shipped carry.
pub(super) trait InvertKernel {
    /// Arm or disarm the **single-pass build** seam (the flat build reads the basis columns'
    /// stored runs and the peel finds a column singleton's row by the xor of its live rows,
    /// with no column adjacency) — see [`BumpInvert`]. A no-op on a kernel without the seam.
    fn set_single_pass(&mut self, _on: bool) {}
    /// Arm or disarm the **persistent working set** seam (the inversion's buffers re-sized in
    /// place across inverts instead of allocated per call) — see [`BumpInvert`]. A no-op on a
    /// kernel without the seam.
    fn set_persist(&mut self, _on: bool) {}
    /// Arm or disarm the **column-wise statistics repair** seam in the bump's elimination —
    /// see [`BumpInvert`]. A no-op on a kernel without the seam.
    fn set_col_repair(&mut self, _on: bool) {}
    /// Inversions the single-pass build ran — the seam's firing observable (`0` disarmed, or
    /// on a kernel without it).
    fn single_pass_inverts(&self) -> u64 {
        0
    }
    /// Factor `cols` (the `m` basis columns) into the pre-cleared `out`, using the Markowitz
    /// `search_limit` (`None` = exact bucketed). Returns `false` on a **singular** basis (no usable
    /// pivot); the caller ([`SparseLu::refactorize`]) then runs the exact-retry / repair. The
    /// kernel owns its working submatrix and scratch; it writes only `out`.
    // Factor `cols` (the `m` basis columns) into the pre-cleared `out`, using the Markowitz
    // `search_limit` (`None` = exact bucketed — the shipped carry). Returns `false` on a **singular**
    // basis (no usable pivot); the caller ([`SparseLu::refactorize`]) then runs the
    // exact-retry / repair. The kernel owns its working submatrix and scratch; it writes only `out`.
    fn invert(
        &mut self,
        m: usize,
        cols: &dyn BasisColumns,
        search_limit: Option<usize>,
        tau: f64,
        out: &mut FactorArrays<'_>,
    ) -> bool;

    /// The selector name of this backend (`markowitz` / `flat_csc` / `bump`) — configuration
    /// reflection for the two-arm certs' non-vacuity checks (a gate asserts the arm it constructed
    /// really carries the kernel it asked for). Cold; never on a solve path.
    fn name(&self) -> &'static str;
}

/// The **bucketed-Markowitz** INVERT (exact `search_limit = None` by default). A zero-sized marker:
/// it owns no persistent state, allocating its working submatrix per call exactly as the pre-seam
/// `factorize_with` did (byte-identical). The flat-CSC kernel is where the persistent row/column
/// store + cache layout live (perf, Phase 1).
// The incumbent **bucketed-Markowitz** INVERT — the shipped carry (exact `search_limit = None` by
// default). A zero-sized marker: it owns no persistent state, allocating its working submatrix per
// call exactly as the pre-seam `factorize_with` did (byte-identical). The flat-CSC kernel is
// where the persistent row/column store + cache layout live (perf, Phase 1).
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct MarkowitzInvert;

impl InvertKernel for MarkowitzInvert {
    fn name(&self) -> &'static str {
        "markowitz"
    }

    fn invert(
        &mut self,
        m: usize,
        cols: &dyn BasisColumns,
        search_limit: Option<usize>,
        tau: f64,
        out: &mut FactorArrays<'_>,
    ) -> bool {
        debug_assert_eq!(cols.len(), m);
        debug_assert!(
            out.piv_row.is_empty() && out.diag.is_empty(),
            "invert wants pre-cleared output arrays"
        );

        // The active submatrix, **authoritative**, as sparse rows: `rows[i]` holds the nonzeros
        // `(col, val)` of live row `i` in **live columns only**. As columns are pivoted out their
        // entries are dropped, so a row's length is exactly its live nonzero count and the live
        // column counts are derived from the rows — there is no separate structure to drift.
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        for j in 0..m {
            cols.column(j, &mut |i, v| {
                if v != 0.0 {
                    rows[i].push((j, v));
                }
            });
        }

        let mut row_live = vec![true; m];

        // Per-column live nonzero count and largest magnitude, maintained **incrementally** as
        // elimination mutates the rows (the from-scratch per-step recompute profiled at ~30% of
        // refactorize). Exactness is non-negotiable — a stale max could reject every entry of a
        // column and spuriously flag a nonsingular basis as singular — so `ColStats` keeps a
        // max-achiever refcount and lazily repairs only columns whose max actually dropped; a
        // debug-build assert checks it against the fresh recompute at every step.
        let mut stats = ColStats::new(m);
        // Column→rows adjacency over the active submatrix, **lazy**: `col_rows[j]` over-approximates
        // the rows holding a live entry of column `j`. Fill creation pushes; nothing is ever removed
        // (cancellation and a pivot row's departure leave stale ids, and a re-filled entry can
        // duplicate one), so a reader validates each id against the authoritative `rows`. Each
        // column's list is consumed exactly once — at the step where it pivots — so the garbage
        // costs amortized O(total fill) instead of the full live-row sweep the elimination loop
        // used to pay per step (profiled at ~27–34% of refactorize).
        let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); m];
        for (i, row) in rows.iter().enumerate() {
            for &(j, v) in row {
                stats.insert(j, v);
                col_rows[j].push(i);
            }
        }
        // Count buckets over the live rows, keyed by `rows[i].len()` — the row side of the
        // bucketed pivot search (the column side lives in `stats.links`, keyed by the exact
        // `cnt[j]`). Relinked at the few places a row's length changes; the pivot row unlinks.
        let mut row_links = CountLinks::new(m);
        for (i, row) in rows.iter().enumerate() {
            row_links.link(i, row.len());
        }
        // Epoch-stamped scratch for the search's `col_rows` compaction.
        let mut marks = ScanMarks::new(m);

        // Dense scratch for spreading the pivot row during elimination.
        let mut dense = vec![0.0; m];
        // Per-column "is this column present in the row being eliminated" scratch, cleared each row.
        let mut in_row = vec![false; m];
        // Validated `(row, value-at-pivot-col)` pairs for the step's elimination, rebuilt from
        // `col_rows[pc]` each step; reused so the per-step collection never allocates at steady state.
        let mut elim: Vec<(usize, f64)> = Vec::new();

        for step in 0..m {
            #[cfg(debug_assertions)]
            stats.assert_consistent(&rows, &row_live);
            #[cfg(debug_assertions)]
            for (i, row) in rows.iter().enumerate() {
                if row_live[i] {
                    debug_assert_eq!(row_links.key[i], row.len(), "row {i} bucket key drifted");
                } else {
                    debug_assert_eq!(row_links.key[i], NO_LINK, "dead row {i} still linked");
                }
            }

            // --- choose a pivot by Markowitz score with threshold stability ---
            // Score (r−1)(c−1) estimates the fill; among entries that pass the relative threshold
            // |a| ≥ τ·col_max[j] (sparsity/stability dial) take the smallest score, found by the
            // bucketed ascending-count search (`choose_pivot`) instead of a full sweep of the
            // active submatrix (the sweep was ~94% of refactorize self-time). If *no* entry
            // passes — a near-singular submatrix where the threshold is too strict — fall back to
            // the largest-magnitude live entry (pure partial pivoting) so a nonsingular basis
            // always factors; only a row with no live entry left is truly singular.
            // The fallback sweep is the old in-sweep fallback, on demand.
            if row_links.head[0] != NO_LINK {
                return false; // empty live row → singular basis (the exact-retry lives in `refactorize`)
            }
            let picked = choose_pivot(
                &rows,
                &row_live,
                &stats,
                &row_links,
                &mut col_rows,
                &mut marks,
                search_limit,
                tau,
            );
            #[cfg(debug_assertions)]
            if search_limit.is_none() {
                assert_exact_pick(picked, &rows, &row_live, &stats, tau);
            }
            let pivot = picked.or_else(|| {
                let mut fallback: Option<(usize, usize, f64)> = None; // largest |value| seen
                let mut fallback_mag = ZERO_PIVOT;
                for (i, row) in rows.iter().enumerate() {
                    if !row_live[i] {
                        continue;
                    }
                    for &(j, val) in row {
                        // `rows` only holds live columns, so no `col_live` check is needed here.
                        let mag = val.abs();
                        if mag > fallback_mag {
                            fallback_mag = mag;
                            fallback = Some((i, j, val));
                        }
                    }
                }
                fallback
            });
            let Some((pr, pc, pval)) = pivot else {
                return false; // no nonzero pivot anywhere → singular (exact-retry in `refactorize`)
            };

            // --- the pivot row becomes a U row; spread it (minus the pivot col) into `dense` ---
            // U row = the live entries of the pivot row (pivot included). Off-pivot live columns
            // drive the elimination. Take, don't clone: row `pr` is dead after this step (excluded
            // by `row_live` everywhere, including the stale ids `col_rows` keeps pointing at it).
            let u_row: Vec<(usize, f64)> = std::mem::take(&mut rows[pr]);
            let mut touched: Vec<usize> = Vec::with_capacity(u_row.len());
            for &(j, v) in &u_row {
                if j != pc {
                    dense[j] = v;
                    touched.push(j);
                }
            }

            // --- eliminate column pc from every other live row that has it ---
            // Those rows come from `col_rows[pc]` instead of a full live-row sweep. The lazy list
            // over-approximates: validate each id (live, not the pivot row, row really still holds
            // `pc` — the probe also fetches the value, which the elimination needs anyway), then
            // sort ascending and drop duplicate ids (a cancelled-then-refilled entry lists its row
            // twice). Ascending row order is exactly the order the old `for i in 0..m` sweep
            // visited, so the `l_col` order, the stats insert/remove sequence, and every float op
            // are unchanged — the factors are bit-identical.
            elim.clear();
            for &i in &col_rows[pc] {
                if !row_live[i] || i == pr {
                    continue;
                }
                if let Some(&(_, v)) = rows[i].iter().find(|&&(c, _)| c == pc) {
                    elim.push((i, v));
                }
            }
            elim.sort_unstable_by_key(|&(i, _)| i);
            elim.dedup_by_key(|&mut (i, _)| i);
            let mut l_col: Vec<(usize, f64)> = Vec::new();
            for &(i, a_ipc) in &elim {
                let mult = a_ipc / pval;
                if mult == 0.0 {
                    // Degenerate underflow: the entry exists but the multiplier is zero — just
                    // drop the pivot column from this row, no elimination needed.
                    rows[i].retain(|&(c, _)| c != pc);
                    row_links.relink(i, rows[i].len());
                    continue;
                }
                // The multiplier defines an L entry below the pivot (stored by eliminated row id,
                // remapped to its elimination step after the factorization completes).
                l_col.push((i, mult));

                // row_i ← row_i − mult·pivot_row, restricted to off-pivot live columns; then drop pc.
                // `in_row` marks which off-pivot columns the row already has so fill is detected.
                // Stat updates only fire where a value actually changes (`dense[j] != 0`, i.e. the
                // pivot row's pattern) — untouched entries cost nothing. The dropped `pc` entries
                // bypass `stats.remove`; the whole column dies via `kill_col` at the commit.
                let mut new_row: Vec<(usize, f64)> =
                    Vec::with_capacity(rows[i].len() + touched.len());
                for &(j, v) in &rows[i] {
                    if j == pc {
                        continue; // eliminated to zero
                    }
                    in_row[j] = true;
                    if dense[j] != 0.0 {
                        let nv = v - mult * dense[j];
                        stats.remove(j, v);
                        if nv != 0.0 {
                            new_row.push((j, nv));
                            stats.insert(j, nv);
                        }
                    } else {
                        new_row.push((j, v));
                    }
                }
                // Fill: pivot-row columns the row lacked. The new entry joins the column's lazy
                // adjacency too — the one place `col_rows` gains an id after the initial build.
                for &j in &touched {
                    if !in_row[j] {
                        let nv = -mult * dense[j];
                        if nv != 0.0 {
                            new_row.push((j, nv));
                            stats.insert(j, nv);
                            col_rows[j].push(i);
                        }
                    }
                }
                // Clear the per-row scratch.
                for &(j, _) in &rows[i] {
                    in_row[j] = false;
                }
                row_links.relink(i, new_row.len());
                rows[i] = new_row;
            }

            // Clear the dense buffer.
            for &j in &touched {
                dense[j] = 0.0;
            }

            // --- commit the step ---
            row_live[pr] = false;
            row_links.unlink(pr);
            // The pivot row's entries leave their columns with it; the pivot column dies whole.
            for &(j, v) in &u_row {
                if j != pc {
                    stats.remove(j, v);
                }
            }
            stats.kill_col(pc);
            // Lazily recompute the (rare) columns whose max lost its last achiever, now that the
            // step's mutations are complete and `row_live` excludes the pivot row.
            stats.repair(&rows, &row_live);
            out.piv_row.push(pr);
            out.piv_col.push(pc);
            out.row_step[pr] = step;
            out.col_step[pc] = step;
            out.diag.push(pval);
            // Stash the U row + L col; remap original indices to elimination steps afterward.
            // **The diagonal pivot `(pc, pval)` lives in `diag[k]` ONLY — it is EXCLUDED from the
            // stored `u_rows[k]`, which now holds strictly off-diagonal entries.** This makes the U-solve
            // back-loops branchless (no per-element `step != k` test that loads-then-skips the diagonal).
            // Every `u_rows` consumer already skipped the diagonal, so excluding it is bit-identical.
            // (Refactorize is the cold path; the small per-pivot filter alloc is immaterial.)
            let u_row_offdiag: Vec<(usize, f64)> =
                u_row.iter().copied().filter(|&(j, _)| j != pc).collect();
            out.u_rows.push_row(&u_row_offdiag);
            out.l_cols.push_row(&l_col);
            // Park the taken pivot-row buffer back in its (dead) slot so its allocation is
            // reclaimed wholesale when `rows` drops, instead of one free per elimination step.
            // `row_live[pr]` is false: nothing reads `rows[pr]` again.
            rows[pr] = u_row;
        }

        // Remap stored original row/col indices to elimination steps for the solve loops.
        for k in 0..m {
            for step in out.u_rows.row_idx_mut(k) {
                *step = out.col_step[*step as usize] as u32;
            }
            for step in out.l_cols.row_idx_mut(k) {
                *step = out.row_step[*step as usize] as u32;
            }
        }
        true
    }
}

/// The **peel + bump INVERT** — the same two-phase build shape as a challenger [`InvertKernel`]
/// arm (Phase 2 of the charter, default-off behind `EINHEIT_FACTORIZE=bump`).
///
/// HiGHS's own INVERT is two-phase: one pass peels the **triangular part** of the basis —
/// column singletons and row singletons, eliminated **arithmetic-free** — and a second runs
/// Markowitz only on the small remaining *bump*. Our incumbent runs the full Markowitz machinery
/// (stats maintenance, bucketed search, dense spread) for **all** `m` steps; on LP bases the
/// triangular part is typically the large majority, so the peel removes most steps' bookkeeping
/// and, more importantly, `ColStats` is built only over the bump's remainder.
///
/// **Not byte-identical to the Markowitz kernel** — the peel pivots singletons in worklist order,
/// not the `(score, row, col)` tie-break order, so the pivot sequence differs (same LU up to
/// permutation, same solve semantics). Tested for the same optimum (`invert_kernel_bump_gate` — the
/// dense `Bᵨ = L·U` reconstruction check + the cross-kernel solver tests), never for identical
/// bits. The whole kernel lives on the flat arenas ([`FlatRows`]/[`FlatLists`], the store — no
/// per-row heap allocation, half-width indices): the peel drops entries by in-slot swap-remove, and
/// the bump phase runs the one flat elimination loop ([`markowitz_eliminate_flat`], shared with
/// `flat_csc_invert`) over the remainder.
/// Size a scratch vector to `m` entries of `fill`: **in place** under `persist` (the buffer keeps
/// its capacity across inverts and is re-filled — an `O(m)` write, no allocation once it has grown
/// to the largest `m` seen), or as a fresh allocation otherwise.
// **Not byte-identical to the carry** — the peel pivots singletons in worklist order, not the
// incumbent's `(score, row, col)` tie-break order, so the pivot sequence differs (same LU up to
// permutation, same solve semantics). Gated **same-optimum** (`invert_kernel_bump_gate` — the
// dense `Bᵨ = L·U` reconstruction check + the cross-kernel solver arms), never fingerprinted.
// The whole kernel lives on the flat arenas ([`FlatRows`]/[`FlatLists`], the store — no
// per-row heap allocation, half-width indices): the peel drops entries by in-slot swap-remove,
// and the bump phase runs the ONE proven flat elimination loop ([`markowitz_eliminate_flat`],
// shared with `flat_csc_invert`) over the remainder.
// Size a scratch vector to `m` entries of `fill`: **in place** under `persist` (the buffer
// keeps its capacity across inverts and is re-filled — an `O(m)` write, no allocation once it
// has grown to the largest `m` seen), or as the carry's fresh allocation otherwise.
#[inline]
fn scratch_vec<T: Copy>(v: &mut Vec<T>, m: usize, fill: T, persist: bool) {
    if persist {
        v.clear();
        v.resize(m, fill);
    } else {
        *v = vec![fill; m];
    }
}

/// [`BumpInvert`]'s working set — every buffer an inversion builds, owned by the kernel so that
/// under the persist seam it is re-sized in place instead of allocated, first-touched and freed per
/// invert. Without the seam each site allocates it afresh.
// [`BumpInvert`]'s working set — every buffer an inversion builds, owned by the kernel so that
// under the persist seam it is re-sized in place instead of allocated, first-touched and freed
// per invert. Without the seam each site allocates it afresh exactly as the carry did.
#[derive(Default)]
struct BumpScratch {
    /// Nonzeros per row and per column of the basis (the column count is the peel's live count).
    row_len: Vec<usize>,
    col_len: Vec<usize>,
    /// Single-pass seam: the xor of each column's live row ids; whether its stored run ascends.
    col_xor: Vec<u32>,
    col_sorted: Vec<bool>,
    /// The flat CSR active submatrix.
    rows: FlatRows,
    /// The peel's column→rows adjacency (empty under the single-pass seam).
    col_rows: FlatLists,
    row_live: Vec<bool>,
    /// The peel's singleton worklists and its per-pivot output scratch.
    col_q: Vec<usize>,
    row_q: Vec<usize>,
    l_scratch: Vec<(usize, f64)>,
    u_offdiag_scratch: Vec<(usize, f64)>,
    /// The row ids of a row singleton's column, sorted, when the store's run does not ascend.
    sort_scratch: Vec<u32>,
    /// The bump's structures for the Markowitz kernel.
    bump_col_len: Vec<usize>,
    bump_col_rows: ColMirror,
    stats: ColStats,
    row_links: CountLinks,
    marks: ScanMarks,
    /// Live mirror: one row's mirror positions while its sidecar is written.
    pos_scratch: Vec<u32>,
    /// The live arm's slot maps (their per-row arrays are kept zero between inversions).
    maps: SlotMaps,
}

#[derive(Default)]
pub(super) struct BumpInvert {
    /// **seam — the single-pass build.** The flat build reads each basis column's stored `(rows,
    /// values)` run ([`BasisColumns::column_slices`]) instead of visiting it through the per-entry
    /// callback, keeps beside each column's live count the **xor of its live row ids** — a column
    /// whose count reaches 1 names its sole live row in `O(1)` — and reads the column store itself
    /// as the row-singleton adjacency, so the column→rows arena and its build pass are not made.
    /// The peel's pivot sequence is unchanged (the same worklists, the same pops, the rows of a row
    /// singleton's column visited ascending — the store's order where it ascends, sorted into
    /// `sort_scratch` where it does not), so `L`, `U` and every solve are byte-identical. The
    /// default since
    /// ADR 0096 (the inversion builds its working set in one pass and keeps it across inverts),
    /// handed down by the factorization on every refactorize; inert on a source without stored
    /// runs.
    // **seam — the single-pass build.** The flat build reads each basis column's stored
    // `(rows, values)` run ([`BasisColumns::column_slices`]) instead of visiting it through the
    // per-entry callback, keeps beside each column's live count the **xor of its live row ids**
    // — a column whose count reaches 1 names its sole live row in `O(1)` — and reads the
    // column store itself as the row-singleton adjacency, so the column→rows arena and its
    // build pass are not made. The peel's pivot sequence is the carry's exactly (the same
    // worklists, the same pops, the rows of a row singleton's column visited ascending — the
    // store's order where it ascends, sorted into `sort_scratch` where it does not), so `L`,
    // `U` and every solve are byte-identical. The default since ADR 0096 (the inversion builds
    // its working set in one pass and keeps it across inverts), handed down by the
    // factorization on every refactorize; inert on a source without stored runs.
    single_pass: bool,
    /// Inversions the seam ran.
    single_pass_inverts: u64,
    /// **seam — the working set persists across inverts.** Every buffer the inversion builds
    /// is sized in place from [`scratch`](Self::scratch) instead of allocated, first-touched
    /// and freed per call; the values are the same bits, written before they are read. The
    /// default since ADR 0096 (the inversion builds its working set in one pass and keeps it
    /// across inverts), handed down by the factorization on every refactorize.
    persist: bool,
    /// **seam — the column-statistics repair reads the live column mirror** ([`ColMirror`],
    /// [`ColStats::repair_one`]) instead of every row flag and every live row per dirty step
    /// (the row walk), and the elimination keeps its rows tombstoned in place
    /// ([`rewrite_row_tomb`]). Byte-identical: the same max and count from the same live entries,
    /// the same rows in the same order. The default since ADR 0098 (the elimination's
    /// column-statistics repair walks the dirty columns' adjacency), first as the adjacency
    /// walk, now as the live mirror.
    col_repair: bool,
    scratch: BumpScratch,
}

impl InvertKernel for BumpInvert {
    fn name(&self) -> &'static str {
        "bump"
    }

    fn set_single_pass(&mut self, on: bool) {
        self.single_pass = on;
    }

    fn set_persist(&mut self, on: bool) {
        self.persist = on;
    }

    fn set_col_repair(&mut self, on: bool) {
        self.col_repair = on;
    }

    fn single_pass_inverts(&self) -> u64 {
        self.single_pass_inverts
    }

    fn invert(
        &mut self,
        m: usize,
        cols: &dyn BasisColumns,
        search_limit: Option<usize>,
        tau: f64,
        out: &mut FactorArrays<'_>,
    ) -> bool {
        debug_assert_eq!(cols.len(), m);
        debug_assert!(
            out.piv_row.is_empty() && out.diag.is_empty(),
            "invert wants pre-cleared output arrays"
        );

        // The non-vacuity observable for the two-arm cert: proves this kernel actually ran under
        // `EINHEIT_FACTORIZE=bump` and never runs under the carry. Measurement only, so gated.
        #[cfg(feature = "stats")]
        crate::lp::canary::record_bump_invert();

        // The single-pass seam engages only where the source hands out stored runs.
        let single = self.single_pass && m > 0 && cols.column_slices(0).is_some();
        if single {
            self.single_pass_inverts += 1;
        }
        let persist = self.persist;
        if !persist {
            // A working set left by an earlier armed invert is released here; the carry's own
            // buffers are allocated fresh below and freed at the end of the invert.
            self.scratch = BumpScratch::default();
        }
        // The working set lives on the stack for the duration of the invert — the buffers'
        // headers beside the loop state, as the carry's locals were — and goes back into the
        // kernel on every exit.
        let mut sc = std::mem::take(&mut self.scratch);
        let col_repair = self.col_repair;
        let ok = Self::invert_with(
            &mut sc,
            single,
            persist,
            col_repair,
            m,
            cols,
            search_limit,
            tau,
            out,
        );
        self.scratch = sc;
        ok
    }
}

impl BumpInvert {
    /// [`invert`](InvertKernel::invert)'s body over a working set `sc` the caller owns.
    #[allow(clippy::too_many_arguments)]
    fn invert_with(
        sc: &mut BumpScratch,
        single: bool,
        persist: bool,
        col_repair: bool,
        m: usize,
        cols: &dyn BasisColumns,
        search_limit: Option<usize>,
        tau: f64,
        out: &mut FactorArrays<'_>,
    ) -> bool {
        // The buffers are plain locals for the duration of the invert — the carry's shape,
        // which lets the hot loops keep their headers in registers — and go back into the
        // working set at the end (an early return on a singular basis drops them; the next
        // invert re-grows them).
        let BumpScratch {
            mut row_len,
            mut col_len,
            mut col_xor,
            mut col_sorted,
            mut rows,
            mut col_rows,
            mut row_live,
            mut col_q,
            mut row_q,
            mut l_scratch,
            mut u_offdiag_scratch,
            mut sort_scratch,
            mut bump_col_len,
            mut bump_col_rows,
            mut stats,
            mut row_links,
            mut marks,
            mut pos_scratch,
            mut maps,
        } = std::mem::take(sc);
        // --- Phase A: the flat CSR active submatrix (two passes: count, then scatter) ---
        // The `flat_csc_invert` build verbatim: one contiguous arena, rows filled in
        // column-ascending order at zero relocation. `col_len` doubles as the peel's live count
        // per column (a killed or absent column reads 0, so no separate liveness array).
        invert_phase!(SETUP_NANOS, {
            invert_phase2!(ALLOC_NANOS, ALLOC_SCALAR_NANOS, {
                scratch_vec(&mut row_len, m, 0usize, persist);
                scratch_vec(&mut col_len, m, 0usize, persist);
            });
            hoist_probe!(usize_pair, m);
            // Under the seam: the xor of each column's live row ids, and whether the
            // column's nonzero rows ascend in the store (the row-singleton walk needs them
            // ascending — the carry's adjacency order).
            if single {
                scratch_vec(&mut col_xor, m, 0u32, persist);
                scratch_vec(&mut col_sorted, m, true, persist);
            }
            invert_phase!(SETUP_COUNT_NANOS, {
                if single {
                    for j in 0..m {
                        let (ix, vx) = cols
                            .column_slices(j)
                            .expect("a source with stored runs hands out every column");
                        let mut cl = 0usize;
                        let mut x = 0u32;
                        let mut prev: i64 = -1;
                        let mut sorted = true;
                        for (&iu, &v) in ix.iter().zip(vx) {
                            if v != 0.0 {
                                row_len[iu as usize] += 1;
                                cl += 1;
                                x ^= iu;
                                sorted &= i64::from(iu) > prev;
                                prev = i64::from(iu);
                            }
                        }
                        col_len[j] = cl;
                        col_xor[j] = x;
                        col_sorted[j] = sorted;
                    }
                } else {
                    for (j, cl) in col_len.iter_mut().enumerate() {
                        cols.column(j, &mut |i, v| {
                            if v != 0.0 {
                                row_len[i] += 1;
                                *cl += 1;
                            }
                        });
                    }
                }
            });
            invert_phase2!(ALLOC_NANOS, ALLOC_ARENA_NANOS, {
                if persist {
                    rows.reset_with_row_lens(row_len.as_slice());
                } else {
                    rows = FlatRows::with_row_lens(row_len.as_slice());
                }
            });
            hoist_probe!(arena_rows, row_len.as_slice());
            invert_phase!(SETUP_SCATTER_NANOS, {
                if single {
                    for j in 0..m {
                        let (ix, vx) = cols
                            .column_slices(j)
                            .expect("a source with stored runs hands out every column");
                        for (&iu, &v) in ix.iter().zip(vx) {
                            if v != 0.0 {
                                rows.append_entry(iu as usize, j, v);
                            }
                        }
                    }
                } else {
                    for j in 0..m {
                        cols.column(j, &mut |i, v| {
                            if v != 0.0 {
                                rows.append_entry(i, j, v);
                            }
                        });
                    }
                }
            });
            // The peel's column→rows adjacency: exact-sized (slack 0 — the peel creates no
            // fill, so nothing is pushed after this build) and validated on read, entries
            // going stale as rows die. Under the seam the column store is the adjacency and
            // this arena is empty.
            if single {
                if persist {
                    col_rows.reset_with_lens(&[], 0);
                } else {
                    col_rows = FlatLists::with_lens(&[], 0);
                }
            } else {
                invert_phase2!(ALLOC_NANOS, ALLOC_ARENA_NANOS, {
                    if persist {
                        col_rows.reset_with_lens(col_len.as_slice(), 0);
                    } else {
                        col_rows = FlatLists::with_lens(col_len.as_slice(), 0);
                    }
                });
                hoist_probe!(arena_lists, col_len.as_slice(), 0);
                invert_phase!(SETUP_ADJ_NANOS, {
                    for i in 0..m {
                        for &ju in rows.row_idx(i) {
                            col_rows.push(ju as usize, i as u32);
                        }
                    }
                });
            }
            invert_phase2!(ALLOC_NANOS, ALLOC_SCALAR_NANOS, {
                scratch_vec(&mut row_live, m, true, persist);
            });
            hoist_probe!(bools, m);
        });
        let mut col_count = col_len;

        // ================= Phase B — the triangular PEEL =================
        // Worklists of singleton candidates; stale entries are re-validated on pop (counts move
        // while queued). Every peeled pivot is arithmetic-free: a column singleton has no other
        // row to eliminate from; a row singleton's pivot row has no off-pivot columns to spread.
        let peeled = invert_phase!(PEEL_NANOS, {
            invert_phase2!(ALLOC_NANOS, ALLOC_SCAN_NANOS, {
                if persist {
                    col_q.clear();
                    row_q.clear();
                } else {
                    col_q = Vec::new();
                    row_q = Vec::new();
                }
                col_q.extend((0..m).filter(|&j| col_count[j] == 1));
                row_q.extend((0..m).filter(|&i| rows.row_len(i) == 1));
            });
            let mut peeled = 0usize;
            #[cfg(feature = "iter-profile")]
            let (mut pf_col, mut pf_row, mut pf_find, mut pf_stale, mut pf_rowent, mut pf_drop) =
                (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
            // Reused per-pivot scratch (the alloc discipline: zero steady-state allocation in the
            // pivot loops; `push_row` copies out of these).
            if persist {
                l_scratch.clear();
                u_offdiag_scratch.clear();
            } else {
                l_scratch = Vec::new();
                u_offdiag_scratch = Vec::new();
            }

            // Unchecked-index precondition: every id below — worklist pops, adjacency entries,
            // row payload columns — is a row/col id `< m` by construction (the build scattered only
            // such ids), and `col_count`/`row_live`/`out.row_step`/`out.col_step` all have length `m`.
            while let Some(pivot) = {
                // Pop a validated singleton: columns first (HiGHS's order), then rows.
                let mut found: Option<(usize, usize, f64, bool)> = None; // (pr, pc, pval, is_col_singleton)
                while let Some(j) = col_q.pop() {
                    if col_count.iget(j) != 1 {
                        #[cfg(feature = "iter-profile")]
                        {
                            pf_stale += 1;
                        }
                        continue; // stale
                    }
                    // The sole live row holding j: under the seam the xor of the live rows'
                    // ids IS that row (one live entry, one id); otherwise via the validated
                    // adjacency, and if every listed row is dead (fully stale), the count still
                    // promises a live entry — scan for it.
                    let hit = if single {
                        let i = col_xor.iget(j) as usize;
                        debug_assert!(
                            i < m && row_live.iget(i),
                            "column {j}: its live count is 1 but the xor names a dead row {i}"
                        );
                        rows.get(i, j).map(|v| (i, v))
                    } else {
                        col_rows
                            .list(j)
                            .iter()
                            .find_map(|&iu| {
                                let i = iu as usize;
                                #[cfg(feature = "iter-profile")]
                                {
                                    pf_find += 1;
                                }
                                (row_live.iget(i))
                                    .then(|| rows.get(i, j).map(|v| (i, v)))
                                    .flatten()
                            })
                            .or_else(|| {
                                (0..m).find_map(|i| {
                                    (row_live.iget(i))
                                        .then(|| rows.get(i, j).map(|v| (i, v)))
                                        .flatten()
                                })
                            })
                    };
                    if let Some((pr, pval)) = hit {
                        found = Some((pr, j, pval, true));
                        break;
                    }
                }
                if found.is_none() {
                    while let Some(i) = row_q.pop() {
                        if !row_live.iget(i) || rows.row_len(i) != 1 {
                            #[cfg(feature = "iter-profile")]
                            {
                                pf_stale += 1;
                            }
                            continue; // stale
                        }
                        let (ix, vx) = rows.row(i);
                        found = Some((i, ix[0] as usize, vx[0], false));
                        break;
                    }
                }
                found
            } {
                let (pr, pc, pval, is_col_singleton) = pivot;
                if pval == 0.0 {
                    return false; // structurally singleton on an exact zero — singular
                }
                let step = peeled;
                peeled += 1;
                row_live.iset(pr, false);
                l_scratch.clear();
                let l_col = &mut l_scratch;
                u_offdiag_scratch.clear();

                if is_col_singleton {
                    // No other row holds pc — no elimination. One pass over the pivot row emits the
                    // off-diagonal U entries and retires their live counts; new column singletons
                    // join the worklist. The row's arena payload is abandoned in place (the arena is
                    // freed wholesale at drop), never rewritten or copied back.
                    let (ix, vx) = rows.row(pr);
                    #[cfg(feature = "iter-profile")]
                    {
                        pf_col += 1;
                        pf_rowent += ix.len() as u64;
                    }
                    for (&cu, &v) in ix.iter().zip(vx) {
                        let c = cu as usize;
                        if c == pc {
                            continue;
                        }
                        u_offdiag_scratch.push((c, v));
                        let cc = col_count.iget(c) - 1;
                        col_count.iset(c, cc);
                        if single {
                            // Row `pr` leaves column `c`'s live set.
                            let x = col_xor.iget(c) ^ pr as u32;
                            col_xor.iset(c, x);
                        }
                        if cc == 1 {
                            col_q.push(c);
                        }
                    }
                } else {
                    // Row singleton: the pivot row has no off-pivot columns, so eliminating pc from
                    // the other rows is a pure entry DROP (mult recorded, no arithmetic elsewhere) —
                    // a swap-remove inside each row's arena slot, no reallocation.
                    // The rows holding `pc`, ascending: the column store's run under the seam
                    // (sorted into the scratch where the store's order does not ascend; its
                    // explicit zeros fail the position search below like a stale entry), the
                    // adjacency otherwise.
                    let run: &[u32] = if single {
                        let (cix, cvx) = cols
                            .column_slices(pc)
                            .expect("a source with stored runs hands out every column");
                        if col_sorted.iget(pc) {
                            cix
                        } else {
                            sort_scratch.clear();
                            sort_scratch.extend(
                                cix.iter()
                                    .zip(cvx)
                                    .filter(|&(_, &v)| v != 0.0)
                                    .map(|(&iu, _)| iu),
                            );
                            sort_scratch.sort_unstable();
                            &sort_scratch
                        }
                    } else {
                        col_rows.list(pc)
                    };
                    #[cfg(feature = "iter-profile")]
                    {
                        pf_row += 1;
                        pf_drop += run.len() as u64;
                    }
                    for &iu in run {
                        let i = iu as usize;
                        if !row_live.iget(i) || i == pr {
                            continue;
                        }
                        let (ix, vx) = rows.row_mut(i);
                        let Some(p) = ix.iter().position(|&c| c as usize == pc) else {
                            continue; // stale adjacency entry
                        };
                        // `p` and `last` index the row's own slices, in range by `position`/`len`.
                        let mult = vx.iget(p) / pval;
                        if mult != 0.0 {
                            l_col.push((i, mult));
                        }
                        let last = ix.len() - 1;
                        ix.iset(p, ix.iget(last));
                        vx.iset(p, vx.iget(last));
                        rows.truncate_row(i, last);
                        if last == 0 {
                            return false; // a live row emptied → singular
                        }
                        if last == 1 {
                            row_q.push(i);
                        }
                    }
                    // Sort by row id so the L column is deterministic regardless of adjacency order
                    // (the incumbent's elim ordering discipline).
                    l_col.sort_unstable_by_key(|&(i, _)| i);
                }
                col_count.iset(pc, 0);

                out.piv_row.push(pr);
                out.piv_col.push(pc);
                out.row_step.iset(pr, step);
                out.col_step.iset(pc, step);
                out.diag.push(pval);
                out.u_rows.push_row(&u_offdiag_scratch);
                out.l_cols.push_row(l_col);
            }
            #[cfg(feature = "iter-profile")]
            {
                invert_profile::add(&invert_profile::PEEL_COL_SINGLETONS, pf_col);
                invert_profile::add(&invert_profile::PEEL_ROW_SINGLETONS, pf_row);
                invert_profile::add(&invert_profile::PEEL_FIND_ENTRIES, pf_find);
                invert_profile::add(&invert_profile::PEEL_STALE_POPS, pf_stale);
                invert_profile::add(&invert_profile::PEEL_ROW_ENTRIES, pf_rowent);
                invert_profile::add(&invert_profile::PEEL_DROP_ROWS, pf_drop);
            }
            peeled
        });

        // ================= Phase C — Markowitz on the BUMP =================
        // The ONE proven flat elimination loop (`markowitz_eliminate_flat`, shared with
        // `flat_csc_invert`), initialized over the REMAINDER only: `ColStats`, the adjacency
        // arena, and the row buckets never see the peeled majority. The bump adjacency is
        // rebuilt (the peel's lists carry dead ids), exact-sized from a count pass.
        if peeled < m {
            invert_phase!(BUMPINIT_NANOS, {
                invert_phase2!(ALLOC_NANOS, ALLOC_SCALAR_NANOS, {
                    scratch_vec(&mut bump_col_len, m, 0usize, persist);
                });
                hoist_probe!(usize_one, m);
                for (i, &live) in row_live.iter().enumerate() {
                    if live {
                        for &ju in rows.row_idx(i) {
                            bump_col_len[ju as usize] += 1;
                        }
                    }
                }
                // 2 slots of slack per column so the first couple of fill entries land in place.
                invert_phase2!(ALLOC_NANOS, ALLOC_ARENA_NANOS, {
                    if persist {
                        bump_col_rows.reset_with_lens(bump_col_len.as_slice(), 2, col_repair);
                    } else {
                        bump_col_rows =
                            ColMirror::with_lens(bump_col_len.as_slice(), 2, col_repair);
                    }
                    if col_repair {
                        rows.enable_pos();
                    }
                });
                hoist_probe!(arena_lists, bump_col_len.as_slice(), 2);
                invert_phase2!(ALLOC_NANOS, ALLOC_STRUCT_NANOS, {
                    if persist {
                        stats.reset(m);
                    } else {
                        stats = ColStats::new(m);
                    }
                });
                invert_phase2!(ALLOC_NANOS, ALLOC_STRUCT_NANOS, {
                    if persist {
                        row_links.reset(m);
                    } else {
                        row_links = CountLinks::new(m);
                    }
                });
                for (i, &live) in row_live.iter().enumerate() {
                    if !live {
                        continue;
                    }
                    {
                        let (ix, vx) = rows.row(i);
                        pos_scratch.clear();
                        for (e, (&ju, &v)) in ix.iter().zip(vx).enumerate() {
                            let j = ju as usize;
                            stats.insert(j, v);
                            let p = bump_col_rows.push(j, i as u32, v, e as u32);
                            if col_repair {
                                pos_scratch.push(p);
                            }
                        }
                    }
                    if col_repair {
                        rows.row_pos_mut(i).copy_from_slice(&pos_scratch);
                    }
                    row_links.link(i, rows.row_len(i));
                }
                invert_phase2!(ALLOC_NANOS, ALLOC_STRUCT_NANOS, {
                    if persist {
                        marks.reset(m);
                    } else {
                        marks = ScanMarks::new(m);
                    }
                });
            });
            let eliminated = invert_phase!(ELIM_NANOS, {
                markowitz_eliminate_flat(
                    m,
                    peeled,
                    &mut rows,
                    &mut row_live,
                    &mut stats,
                    &mut row_links,
                    &mut bump_col_rows,
                    &mut marks,
                    search_limit,
                    tau,
                    col_repair,
                    &mut maps,
                    persist,
                    out,
                )
            });
            if !eliminated {
                return false;
            }
        }

        invert_phase!(REMAP_NANOS, { remap_steps(m, out) });
        #[cfg(feature = "iter-profile")]
        {
            invert_profile::add(&invert_profile::CALLS, 1);
            invert_profile::add(&invert_profile::STEPS, m as u64);
            invert_profile::add(&invert_profile::PEELED, peeled as u64);
        }
        if persist {
            *sc = BumpScratch {
                row_len,
                col_len: col_count,
                col_xor,
                col_sorted,
                rows,
                col_rows,
                row_live,
                col_q,
                row_q,
                l_scratch,
                u_offdiag_scratch,
                sort_scratch,
                bump_col_len,
                bump_col_rows,
                stats,
                row_links,
                marks,
                pos_scratch,
                maps,
            };
        }
        // Otherwise the buffers drop here, at the end of the invert, exactly where the carry
        // freed its locals — the allocator sees the same sequence of frees and allocations.
        true
    }
}

/// [`choose_pivot`] for the flat-CSC kernel: the identical bucketed Markowitz search, reading the
/// active submatrix from the flat CSR arena (`rows: &FlatRows`) instead of the `Vec<Vec>`
/// reference. Every candidate visited, every score computed, and every `(score, row, col)`
/// tie-break is byte-for-byte the reference's — the only change is that `rows[i].len()` becomes
/// [`FlatRows::row_len`] and the `rows[i].iter().find(c == j)` column probe becomes
/// [`FlatRows::get`] (a contiguous scan of the row's arena slice, not a pointer-chased `Vec`). In
/// exact mode (`limit = None`) the pick is the layout-independent global argmin, so this returns
/// the same pivot the reference does — the byte-identity contract's core claim, which
/// [`assert_exact_pick_flat`] certifies per step in debug builds.
// [`choose_pivot`] for the flat-CSC kernel: the identical bucketed Markowitz search, reading
// the active submatrix from the flat CSR arena (`rows: &FlatRows`) instead of the `Vec<Vec>`
// incumbent. Every candidate visited, every score computed, and every `(score, row, col)` tie-break
// is byte-for-byte the incumbent's — the only change is that `rows[i].len()` becomes
// [`FlatRows::row_len`] and the `rows[i].iter().find(c == j)` column probe becomes
// [`FlatRows::get`] (a contiguous scan of the row's arena slice, not a pointer-chased `Vec`). In
// exact mode (`limit = None`, the gated carry) the pick is the layout-independent global argmin, so
// this returns the same pivot the incumbent does — the byte-identity contract's core claim, which
// [`assert_exact_pick_flat`] certifies per step in debug builds.
#[allow(clippy::too_many_arguments)]
fn choose_pivot_flat(
    rows: &FlatRows,
    m: usize,
    row_live: &[bool],
    stats: &mut ColStats,
    row_links: &CountLinks,
    col_rows: &mut ColMirror,
    marks: &mut ScanMarks,
    limit: Option<usize>,
    tau: f64,
) -> Option<(usize, usize, f64)> {
    // (score, row, col, value); the tuple order is the pinned tie-break.
    let mut best: Option<(usize, usize, usize, f64)> = None;
    let mut examined = 0usize;
    // search anatomy, `iter-profile` only: locals folded into the atomics once per call. The
    // declarations are gated together with the increments, so a default release build carries no
    // accumulator to maintain and no branch to skip.
    #[cfg(feature = "iter-profile")]
    let (mut levels, mut entries) = (0u64, 0u64);

    'levels: for k in 1..=m {
        #[cfg(feature = "iter-profile")]
        {
            levels += 1;
        }
        // Early exit: every unexamined entry has row and column count ≥ k, hence score ≥ (k−1)².
        if let Some((score, ..)) = best
            && score < (k - 1) * (k - 1)
        {
            break;
        }

        // --- columns of live count k ---
        // Unchecked-index precondition: bucket-walk ids and adjacency entries are live
        // row/col ids `< m`; `r`/`w` index the list's own slice (`w <= r < len`).
        let mut j = stats.links.head.iget(k);
        while j != NO_LINK {
            if col_rows.live {
                // The live mirror: every listed row is live and listed once, its value beside
                // it — no marks, no lookup, no compaction. Same candidates, same order on them.
                // A row's live count is its bucket key (its slot also holds tombstones); the
                // column's max is repaired here if the elimination left it dirty.
                let col_max = stats.max_read(j, col_rows);
                let (list, vals) = (col_rows.list(j), col_rows.vals(j));
                #[cfg(feature = "iter-profile")]
                {
                    entries += list.len() as u64;
                }
                for (&iu, &v) in list.iter().zip(vals) {
                    let i = iu as usize;
                    debug_assert!(row_live.iget(i), "the live mirror lists a dead row");
                    let score = row_links.key.iget(i).saturating_sub(1) * (k - 1);
                    if let Some((bs, bi, bj, _)) = best
                        && (score, i, j) >= (bs, bi, bj)
                    {
                        continue;
                    }
                    if admissible(v, col_max, tau) {
                        best = Some((score, i, j, v));
                    }
                }
                debug_assert_eq!(
                    list.len(),
                    stats.cnt[j],
                    "col_rows[{j}] disagrees with the live count"
                );
                examined += 1;
                if let (Some(lim), Some((score, ..))) = (limit, best)
                    && k >= 2
                    && (score == 0 || examined >= lim)
                {
                    break 'levels;
                }
                j = stats.links.next.iget(j);
                continue;
            }
            let epoch = marks.begin();
            let list = col_rows.list_mut(j);
            #[cfg(feature = "iter-profile")]
            {
                entries += list.len() as u64;
            }
            let mut w = 0;
            let mut pruned_any = false;
            for r in 0..list.len() {
                let i = list.iget(r) as usize;
                if !row_live.iget(i) || marks.seen.iget(i) == epoch {
                    continue;
                }
                if let Some((bs, bi, bj, _)) = best {
                    let score = rows.row_len(i).saturating_sub(1) * (k - 1);
                    if (score, i, j) >= (bs, bi, bj) {
                        list.iset(w, i as u32);
                        w += 1;
                        pruned_any = true;
                        continue;
                    }
                }
                let Some(v) = rows.get(i, j) else {
                    continue;
                };
                marks.seen.iset(i, epoch);
                list.iset(w, i as u32);
                w += 1;
                if admissible(v, stats.max.iget(j), tau) {
                    let score = rows.row_len(i).saturating_sub(1) * (k - 1);
                    if best.is_none_or(|(bs, bi, bj, _)| (score, i, j) < (bs, bi, bj)) {
                        best = Some((score, i, j, v));
                    }
                }
            }
            col_rows.truncate(j, w);
            debug_assert!(
                pruned_any || w == stats.cnt[j],
                "col_rows[{j}] disagrees with the live count"
            );
            examined += 1;
            if let (Some(lim), Some((score, ..))) = (limit, best)
                && k >= 2
                && (score == 0 || examined >= lim)
            {
                break 'levels;
            }
            j = stats.links.next.iget(j);
        }

        // --- rows of live count k ---
        let mut i = row_links.head.iget(k);
        while i != NO_LINK {
            let (ix, vx) = rows.row(i);
            #[cfg(feature = "iter-profile")]
            {
                entries += ix.len() as u64;
            }
            for (&j2u, &v) in ix.iter().zip(vx) {
                let j2 = j2u as usize;
                if j2 >= m {
                    continue; // a tombstone (the live arm's dropped entries keep their slot)
                }
                let score = (k - 1) * stats.cnt.iget(j2).saturating_sub(1);
                if let Some((bs, bi, bj, _)) = best
                    && (score, i, j2) >= (bs, bi, bj)
                {
                    continue;
                }
                if admissible(v, stats.max_read(j2, col_rows), tau) {
                    best = Some((score, i, j2, v));
                }
            }
            examined += 1;
            if let (Some(lim), Some((score, ..))) = (limit, best)
                && k >= 2
                && (score == 0 || examined >= lim)
            {
                break 'levels;
            }
            i = row_links.next.iget(i);
        }
    }

    #[cfg(feature = "iter-profile")]
    {
        invert_profile::add(&invert_profile::SEARCH_CALLS, 1);
        invert_profile::add(&invert_profile::SEARCH_LEVELS, levels);
        invert_profile::raise(&invert_profile::SEARCH_LEVELS_MAX, levels);
        invert_profile::add(&invert_profile::SEARCH_CANDS, examined as u64);
        invert_profile::add(&invert_profile::SEARCH_ENTRIES, entries);
        if best.is_none() {
            invert_profile::add(&invert_profile::SEARCH_NOPIVOT, 1);
        }
    }
    best.map(|(_, i, j, v)| (i, j, v))
}

/// [`assert_exact_pick`] for the flat-CSC kernel — the same debug-only validation bar (the
/// exact-mode pick must be the global argmin of `(score, row, col)` over the threshold-passing live
/// entries), recomputed by the exhaustive sweep over the flat arena. This is the teeth of the
/// byte-identity claim: it fails at the exact step where a flat pick diverges from the reference
/// argmin, before any drift reaches the factor arrays.
///
/// The reference reads a fresh recompute of every column's statistics, so under the lazy repair
/// it also certifies the columns the search repaired on read: each column clean after the search
/// carries the fresh max bit for bit.
#[cfg(debug_assertions)]
fn assert_exact_pick_flat(
    picked: Option<(usize, usize, f64)>,
    rows: &FlatRows,
    row_live: &[bool],
    stats: &ColStats,
    tau: f64,
) {
    let m = stats.cnt.len();
    let fresh = ColStats::fresh_flat(m, rows, row_live);
    for j in 0..m {
        if !stats.dirty[j] {
            assert_eq!(
                stats.max[j].to_bits(),
                fresh.max[j].to_bits(),
                "col {j}: the max the search read differs from a fresh recompute"
            );
        }
    }
    let mut want: Option<(usize, usize, usize, f64)> = None;
    for (i, &live) in row_live.iter().enumerate() {
        if !live {
            continue;
        }
        let (ix, vx) = rows.row(i);
        let rl = ix.iter().filter(|&&ju| (ju as usize) < m).count();
        for (&ju, &v) in ix.iter().zip(vx) {
            let j = ju as usize;
            if j >= m || !admissible(v, fresh.max[j], tau) {
                continue;
            }
            let score = rl.saturating_sub(1) * fresh.cnt[j].saturating_sub(1);
            if want.is_none_or(|(bs, bi, bj, _)| (score, i, j) < (bs, bi, bj)) {
                want = Some((score, i, j, v));
            }
        }
    }
    match (picked, want) {
        (None, None) => {}
        (Some((pi, pj, pv)), Some((_, wi, wj, wv))) => {
            assert_eq!(
                (pi, pj),
                (wi, wj),
                "flat-CSC pick is not the pinned min-Markowitz pivot"
            );
            assert_eq!(pv.to_bits(), wv.to_bits(), "flat-CSC pivot value mismatch");
        }
        (p, w) => panic!("flat-CSC search found {p:?}, exhaustive reference found {w:?}"),
    }
}

/// The **flat-CSC INVERT body** — the real Phase-1 kernel (the [`FlatCscInvert`] backend
/// delegates here). Algorithmically identical to [`MarkowitzInvert::invert`]: the same bucketed
/// exact-Markowitz pivot search, the same threshold/partial-pivot fallback ladder, the same
/// ascending-row elimination with the `dense`-spread `nv = v − mult·dense[j]` arithmetic in stored
/// order, and the same off-diagonal `u_rows`/`diag` split — so it produces **bit-identical**
/// factor arrays (the byte-identity contract a factorization backend must meet, certified by the
/// `flat_csc` differential gate and the two-arm `refactor-gate`).
///
/// **The one change is the store.** The active submatrix lives in a **flat CSR arena** ([`FlatRows`],
/// built once by a two-pass count-then-scatter so each row is column-ascending) instead of a
/// `Vec<Vec<(usize, f64)>>`. Every row scan — the pivot search, the column probe, the elimination —
/// then walks contiguous arena memory instead of chasing `m` separate heap allocations (the
/// pointer-chase the profiling isolated). The lazy column→rows adjacency is the flat `u32` CSC
/// arena ([`FlatLists`]) — same order, half the bytes per entry, one allocation.
///
/// [`FlatCscInvert`]: super::flat_csc::FlatCscInvert
pub(super) fn flat_csc_invert(
    m: usize,
    cols: &dyn BasisColumns,
    search_limit: Option<usize>,
    tau: f64,
    out: &mut FactorArrays<'_>,
) -> bool {
    debug_assert_eq!(cols.len(), m);
    debug_assert!(
        out.piv_row.is_empty() && out.diag.is_empty(),
        "invert wants pre-cleared output arrays"
    );

    // The non-vacuity observable for the two-arm cert: proves this kernel actually ran under
    // `EINHEIT_FACTORIZE=flat_csc` and never runs under the carry. Measurement only, so it is gated
    // — a default release build has neither the counter nor this increment.
    #[cfg(feature = "stats")]
    crate::lp::canary::record_flat_csc_invert();

    // --- build the flat CSR active submatrix (two passes: count nonzeros, then scatter) ---
    // Pass 1 sizes each row's arena slot; pass 2 fills in column-ascending order (columns visited
    // `0..m`), so `rows[i]` carries the exact stored order the incumbent's `Vec<Vec>` build produced.
    // Pass 1 also counts each column's nonzeros, which sizes the flat CSC adjacency arena below.
    let mut row_len = vec![0usize; m];
    let mut col_len = vec![0usize; m];
    for (j, cl) in col_len.iter_mut().enumerate() {
        cols.column(j, &mut |i, v| {
            if v != 0.0 {
                row_len[i] += 1;
                *cl += 1;
            }
        });
    }
    let mut rows = FlatRows::with_row_lens(&row_len);
    for j in 0..m {
        cols.column(j, &mut |i, v| {
            if v != 0.0 {
                rows.append_entry(i, j, v);
            }
        });
    }

    let mut row_live = vec![true; m];

    // Incremental column stats + lazy column→rows adjacency + row/column count buckets, built from
    // the flat rows in the same insert order the `Vec<Vec>` layout used. The adjacency is the flat
    // `u32` CSC arena: same order, half the bytes per entry, one allocation instead of `m`.
    // Pre-sized per column from the pass-1 counts (plus slack), so the build and the first fill
    // entries land with no relocation; a column that outgrows its slot relocates to the arena tail,
    // exactly as its `Vec` would have reallocated.
    let mut stats = ColStats::new(m);
    // 2 slots of slack per column so the first couple of fill entries also land in place.
    let mut col_rows = ColMirror::with_lens(&col_len, 2, false);
    for i in 0..m {
        let (ix, vx) = rows.row(i);
        for (&ju, &v) in ix.iter().zip(vx) {
            let j = ju as usize;
            stats.insert(j, v);
            col_rows.push(j, i as u32, v, 0);
        }
    }
    let mut row_links = CountLinks::new(m);
    for i in 0..m {
        row_links.link(i, rows.row_len(i));
    }
    let mut marks = ScanMarks::new(m);

    if !markowitz_eliminate_flat(
        m,
        0,
        &mut rows,
        &mut row_live,
        &mut stats,
        &mut row_links,
        &mut col_rows,
        &mut marks,
        search_limit,
        tau,
        false,
        &mut SlotMaps::default(),
        false,
        out,
    ) {
        return false;
    }
    remap_steps(m, out);
    true
}

/// Remap the factor arrays' stored original row/col ids to elimination steps — the shared epilogue
/// of every flat INVERT path (the solve loops address `l_cols`/`u_rows` by step).
fn remap_steps(m: usize, out: &mut FactorArrays<'_>) {
    for k in 0..m {
        for step in out.u_rows.row_idx_mut(k) {
            *step = out.col_step[*step as usize] as u32;
        }
        for step in out.l_cols.row_idx_mut(k) {
            *step = out.row_step[*step as usize] as u32;
        }
    }
}

/// The flat-CSC bucketed-Markowitz elimination loop over steps `start..m` — the ONE proven kernel
/// body, shared by [`flat_csc_invert`] (`start = 0`, the byte-identity arm) and [`BumpInvert`]'s
/// bump phase (`start = peeled`; its structures were built over the remainder the peel left live,
/// so the loop never sees the peeled majority). Elimination only — the caller finishes with
/// [`remap_steps`].
#[allow(clippy::too_many_arguments)]
fn markowitz_eliminate_flat(
    m: usize,
    start: usize,
    rows: &mut FlatRows,
    row_live: &mut [bool],
    stats: &mut ColStats,
    row_links: &mut CountLinks,
    col_rows: &mut ColMirror,
    marks: &mut ScanMarks,
    search_limit: Option<usize>,
    tau: f64,
    col_repair: bool,
    maps: &mut SlotMaps,
    persist: bool,
    out: &mut FactorArrays<'_>,
) -> bool {
    // The live mirror is the `col_repair` seam's form: built live by the caller exactly when the
    // repair is to read it.
    let live = col_rows.live;
    debug_assert_eq!(
        live, col_repair,
        "the mirror's mode and the repair seam disagree"
    );
    // Unchecked-index precondition: every row/col id this loop touches is `< m` by
    // construction (build-scattered ids, bucket-walk survivors, adjacency entries), and all the
    // id-indexed arrays — `row_live`, `in_row`, `out.row_step`, `out.col_step` — have length
    // `m`; `dense` has one more slot, the tombstone's. Asserted once here; the `iget`/`iset`
    // sites cite this.
    debug_assert_eq!(row_live.len(), m);
    debug_assert_eq!(out.row_step.len(), m);
    debug_assert_eq!(out.col_step.len(), m);
    // The live arm keeps its rows tombstoned in place (`rewrite_row_tomb`): a dropped entry's
    // column id becomes `m`, a slot no column owns, and `dense[m]` stays zero. It also repairs a
    // column's statistics only when the search reads them (`ColStats::lazy`).
    let tomb = m as u32;
    stats.lazy = live;
    stats.defer = live;

    // Per-step scratch (reused; the flat arena means the active-submatrix churn never allocates).
    let mut dense = vec![0.0; m + 1];
    let mut in_row = vec![false; m];
    // (row, its pivot-column value, the pivot column's slot in the row — live arm only)
    let mut elim: Vec<(usize, f64, u32)> = Vec::new();
    let mut new_row: Vec<(usize, f64)> = Vec::new();
    let mut u_row: Vec<(usize, f64)> = Vec::new();
    let mut u_off: Vec<(usize, f64)> = Vec::new();
    let mut touched: Vec<usize> = Vec::new();
    let mut l_col: Vec<(usize, f64)> = Vec::new();
    // Live arm: the pivot row's positions, copied out at the commit, and the long rows' slot maps.
    let mut pr_pos: Vec<u32> = Vec::new();
    // The long rows' slot maps, priced at the bump's order; the bump's pivot rows are recorded
    // from here on, and the scans charge only them.
    let piv_from = out.piv_row.len();
    if live {
        maps.begin(m, m - start, persist);
    }

    #[cfg(feature = "iter-profile")]
    let mut density_acc = [(0u64, 0u64); 6];
    #[cfg(feature = "iter-profile")]
    let density_on = density_trace::on();
    // The previous step's (live, nnz, start-instant), committed at the TOP of the next iteration
    // (and once after the loop), so every exit path of the step body — `continue`s included — is
    // timed: a step's cost is the delta between consecutive step starts.
    #[cfg(feature = "iter-profile")]
    let mut density_prev: Option<(usize, usize, std::time::Instant)> = None;

    for step in start..m {
        #[cfg(feature = "iter-profile")]
        if density_on {
            let now = std::time::Instant::now();
            if let Some((live, nnz, t0)) = density_prev.take() {
                density_trace::record(
                    &mut density_acc,
                    live,
                    nnz,
                    now.duration_since(t0).as_nanos() as u64,
                );
            }
            let live = m - step;
            // A live row's entry count is its bucket key (a live-arm slot also holds tombstones).
            let nnz: usize = row_live
                .iter()
                .enumerate()
                .filter(|&(_, &l)| l)
                .map(|(i, _)| row_links.key[i])
                .sum();
            density_prev = Some((live, nnz, std::time::Instant::now()));
        }
        #[cfg(debug_assertions)]
        stats.assert_consistent_flat(rows, row_live);
        #[cfg(debug_assertions)]
        if live {
            assert_mirror_consistent(rows, row_live, stats, row_links, col_rows);
            assert_maps_consistent(rows, row_live, maps);
        }
        #[cfg(debug_assertions)]
        for (i, &is_live) in row_live.iter().enumerate() {
            if !is_live {
                debug_assert_eq!(row_links.key[i], NO_LINK, "dead row {i} still linked");
            } else if !live {
                debug_assert_eq!(
                    row_links.key[i],
                    rows.row_len(i),
                    "row {i} bucket key drifted"
                );
            }
        }

        // --- choose a pivot (bucketed Markowitz + threshold), else the largest-magnitude fallback ---
        if row_links.head[0] != NO_LINK {
            return false; // empty live row → singular basis
        }
        // `SEARCH_NANOS` is a strict subset of the caller's `ELIM_NANOS`, so the pair gives
        // the search-vs-arithmetic split of the bump's per-step cost. Two clock reads per bump step
        // — the bump is a few hundred of `m` steps, so this is ~2% of the phase it splits, unlike a
        // per-peel-step timer.
        let picked = invert_phase!(SEARCH_NANOS, {
            choose_pivot_flat(
                rows,
                m,
                row_live,
                stats,
                row_links,
                col_rows,
                marks,
                search_limit,
                tau,
            )
        });
        #[cfg(debug_assertions)]
        if search_limit.is_none() {
            assert_exact_pick_flat(picked, rows, row_live, stats, tau);
        }
        let pivot = picked.or_else(|| {
            let mut fallback: Option<(usize, usize, f64)> = None;
            let mut fallback_mag = ZERO_PIVOT;
            for (i, &live) in row_live.iter().enumerate() {
                if !live {
                    continue;
                }
                let (ix, vx) = rows.row(i);
                for (&ju, &val) in ix.iter().zip(vx) {
                    if ju == tomb {
                        continue;
                    }
                    let mag = val.abs();
                    if mag > fallback_mag {
                        fallback_mag = mag;
                        fallback = Some((i, ju as usize, val));
                    }
                }
            }
            fallback
        });
        let Some((pr, pc, pval)) = pivot else {
            return false; // no nonzero pivot anywhere → singular
        };

        // --- the pivot row becomes a U row; spread it (minus the pivot col) into `dense` ---
        // Copy pr's arena slice out; pr is never rewritten this step (the elimination skips i == pr),
        // so no "park the buffer back" dance is needed — the flat arena is freed wholesale at drop.
        #[cfg(feature = "iter-profile")]
        let eg_t0 = std::time::Instant::now();
        u_row.clear();
        {
            let (ix, vx) = rows.row(pr);
            u_row.extend(
                ix.iter()
                    .zip(vx)
                    .filter(|&(&j, _)| j != tomb)
                    .map(|(&j, &v)| (j as usize, v)),
            );
        }
        touched.clear();
        for &(j, v) in &u_row {
            if j != pc {
                dense.iset(j, v);
                touched.push(j);
            }
        }

        // --- eliminate column pc from every other live row that has it ---
        // Same lazy `col_rows[pc]` source, same validate-then-ascending-sort-and-dedup order as the
        // incumbent, so the L-column order, the stats sequence, and every float op are unchanged.
        elim.clear();
        if live {
            // Exactly the column's live rows, values and slots beside them; sorted by id below
            // as the lazy path's validate-sort-dedup leaves them.
            let (list, vals, slots) = (col_rows.list(pc), col_rows.vals(pc), col_rows.rposs(pc));
            for ((&iu, &v), &s) in list.iter().zip(vals).zip(slots) {
                let i = iu as usize;
                debug_assert!(row_live.iget(i), "the live mirror lists a dead row");
                if i != pr {
                    elim.push((i, v, s));
                }
            }
        } else {
            for &iu in col_rows.list(pc) {
                let i = iu as usize;
                if !row_live.iget(i) || i == pr {
                    continue;
                }
                if let Some(v) = rows.get(i, pc) {
                    elim.push((i, v, 0));
                }
            }
        }
        elim.sort_unstable_by_key(|&(i, ..)| i);
        elim.dedup_by_key(|&mut (i, ..)| i);
        // The two update routes' entry counts for this step: the rows' scan (the carry's) and a
        // column-driven walk of the pivot row's columns.
        #[cfg(feature = "iter-profile")]
        {
            let walk: usize = touched.iter().map(|&j| stats.cnt[j]).sum();
            let scan: usize = elim.iter().map(|&(i, ..)| rows.row_len(i)).sum();
            invert_profile::add(&invert_profile::ELIM_COLWALK, walk as u64);
            invert_profile::add(&invert_profile::ELIM_ROUTE_MIN, walk.min(scan) as u64);
            if walk < scan {
                invert_profile::add(&invert_profile::ELIM_COLWALK_STEPS, 1);
            }
        }
        #[cfg(feature = "iter-profile")]
        let er_t0 = {
            invert_profile::add(
                &invert_profile::ELIM_GATHER_NANOS,
                eg_t0.elapsed().as_nanos() as u64,
            );
            invert_profile::add(&invert_profile::ELIM_ROWS, elim.len() as u64);
            std::time::Instant::now()
        };
        #[cfg(feature = "iter-profile")]
        let (mut pf_entries, mut pf_fill) = (0u64, 0u64);
        l_col.clear();
        for &(i, a_ipc, pc_slot) in &elim {
            let mult = a_ipc / pval;
            if live {
                // The same arithmetic in the same order as the lazy arm below, in place: the row
                // loses its pivot-column and cancelled entries to tombstones, takes its changed
                // values where they sit, and appends the fill (`rewrite_row_tomb`, or
                // `rewrite_row_mapped` for a row with a slot map).
                let eliminate = mult != 0.0;
                if eliminate {
                    l_col.push((i, mult));
                }
                // A row whose scans have read `m` slot entries is mapped and walks the pivot row's
                // columns from then on; any other row is scanned and pays for the scan.
                let live_i = row_links.key.iget(i);
                let use_map = maps.mapped(i) || (eliminate && maps.scan_or_map(i, rows.row_len(i)));
                #[cfg(feature = "iter-profile")]
                {
                    let len = rows.row_len(i);
                    // A mapped row visits the pivot row's columns, not its slot.
                    let visited = if use_map { touched.len() } else { len };
                    pf_entries += visited as u64;
                    let band = invert_profile::len_band(len);
                    invert_profile::add(&invert_profile::ELIM_LEN_ENTRIES[band], visited as u64);
                    invert_profile::add(&invert_profile::ELIM_LEN_ROWS[band], 1);
                    if eliminate {
                        invert_profile::add(
                            &invert_profile::ELIM_TOUCHED_VISITS,
                            touched.len() as u64,
                        );
                    }
                }
                let (n_new, _fill) = if use_map {
                    maps.prepare(i, step, rows, &touched, &stats.cnt);
                    let (map, cid, touched_c) = maps.parts(i);
                    rewrite_row_mapped(
                        rows,
                        i,
                        pc,
                        pc_slot as usize,
                        tomb,
                        live_i,
                        mult,
                        eliminate,
                        &dense,
                        map,
                        cid,
                        &touched,
                        touched_c,
                        stats,
                        col_rows,
                    )
                } else {
                    rewrite_row_tomb(
                        rows,
                        i,
                        pc_slot as usize,
                        tomb,
                        live_i,
                        mult,
                        eliminate,
                        &dense,
                        &mut in_row,
                        &touched,
                        stats,
                        col_rows,
                    )
                };
                #[cfg(feature = "iter-profile")]
                {
                    pf_fill += _fill;
                }
                row_links.relink(i, n_new);
                continue;
            }
            if mult == 0.0 {
                // Degenerate underflow: drop the pivot column from this row, no elimination.
                new_row.clear();
                {
                    let (ix, vx) = rows.row(i);
                    for (&jj, &v) in ix.iter().zip(vx) {
                        if jj as usize != pc {
                            new_row.push((jj as usize, v));
                        }
                    }
                }
                rows.replace_row(i, &new_row);
                row_links.relink(i, rows.row_len(i));
                continue;
            }
            l_col.push((i, mult));

            // row_i ← row_i − mult·pivot_row over off-pivot live columns; then drop pc. `in_row`
            // marks the row's existing off-pivot columns so fill is detected. `stats` only moves
            // where a value changes (`dense[j] != 0`). Built into `new_row`, then written back.
            new_row.clear();
            {
                let (ix, vx) = rows.row(i);
                #[cfg(feature = "iter-profile")]
                {
                    pf_entries += ix.len() as u64;
                }
                for (&jj, &v) in ix.iter().zip(vx) {
                    let j = jj as usize;
                    if j == pc {
                        continue; // eliminated to zero
                    }
                    in_row.iset(j, true);
                    let dj = dense.iget(j);
                    if dj != 0.0 {
                        let nv = v - mult * dj;
                        stats.remove(j, v);
                        if nv != 0.0 {
                            new_row.push((j, nv));
                            stats.insert(j, nv);
                        }
                    } else {
                        new_row.push((j, v));
                    }
                }
                // Fill: pivot-row columns the row lacked. Joins the column's lazy adjacency too.
                for &j in &touched {
                    if !in_row.iget(j) {
                        let nv = -mult * dense.iget(j);
                        if nv != 0.0 {
                            new_row.push((j, nv));
                            stats.insert(j, nv);
                            col_rows.push(j, i as u32, nv, 0);
                            #[cfg(feature = "iter-profile")]
                            {
                                pf_fill += 1;
                            }
                        }
                    }
                }
                // Clear the per-row scratch over the OLD row (still in the arena until the write).
                for &jj in ix {
                    in_row.iset(jj as usize, false);
                }
            }
            row_links.relink(i, new_row.len());
            rows.replace_row(i, &new_row);
        }

        // Clear the dense buffer.
        #[cfg(feature = "iter-profile")]
        let et_t0 = {
            invert_profile::add(
                &invert_profile::ELIM_ROWS_NANOS,
                er_t0.elapsed().as_nanos() as u64,
            );
            invert_profile::add(&invert_profile::ELIM_ENTRIES, pf_entries);
            invert_profile::add(&invert_profile::ELIM_FILL, pf_fill);
            std::time::Instant::now()
        };
        for &j in &touched {
            dense.iset(j, 0.0);
        }

        // --- commit the step ---
        row_live.iset(pr, false);
        row_links.unlink(pr);
        if live {
            maps.release(pr, rows);
            // The pivot row leaves every column it touched: swap-delete its entries from the
            // mirror (positions parallel to `u_row`, its tombstones skipped as `u_row` skipped
            // them, copied out first — the redirects below write other rows' sidecars).
            pr_pos.clear();
            {
                let (ix, _) = rows.row(pr);
                pr_pos.extend(
                    ix.iter()
                        .zip(rows.row_pos(pr))
                        .filter(|&(&j, _)| j != tomb)
                        .map(|(_, &p)| p),
                );
            }
            for (&(j, v), &p) in u_row.iter().zip(&pr_pos) {
                if j != pc {
                    stats.remove(j, v);
                    stats.settle(j);
                    if let Some((mi, mr)) = col_rows.swap_delete(j, p) {
                        rows.row_pos_mut(mi as usize).iset(mr as usize, p);
                    }
                }
            }
        } else {
            for &(j, v) in &u_row {
                if j != pc {
                    stats.remove(j, v);
                }
            }
        }
        stats.kill_col(pc);
        #[cfg(feature = "iter-profile")]
        let rp_t0 = {
            if !stats.dirty_cols.is_empty() {
                invert_profile::add(&invert_profile::ELIM_REPAIRS, 1);
                invert_profile::add(
                    &invert_profile::ELIM_REPAIR_COLS,
                    stats.dirty_cols.len() as u64,
                );
                let walked: usize = stats.dirty_cols.iter().map(|&j| stats.cnt[j]).sum();
                invert_profile::add(&invert_profile::ELIM_REPAIR_ENTRIES, walked as u64);
                // The live rows a row-walk repair visits: everything not yet pivoted.
                invert_profile::add(&invert_profile::ELIM_REPAIR_ROWS, (m - step) as u64);
            }
            std::time::Instant::now()
        };
        // The live arm repairs on read (`ColStats::max_read`, in the search); the lazy arm
        // repairs every dirty column here, from the rows.
        if !live {
            stats.repair_flat(rows, row_live);
        }
        #[cfg(feature = "iter-profile")]
        invert_profile::add(
            &invert_profile::ELIM_REPAIR_NANOS,
            rp_t0.elapsed().as_nanos() as u64,
        );
        out.piv_row.push(pr);
        out.piv_col.push(pc);
        out.row_step.iset(pr, step);
        out.col_step.iset(pc, step);
        out.diag.push(pval);
        // the diagonal `(pc, pval)` lives in `diag[step]` ONLY — `u_rows` is strictly off-diag.
        u_off.clear();
        for &(j, v) in &u_row {
            if j != pc {
                u_off.push((j, v));
            }
        }
        out.u_rows.push_row(&u_off);
        out.l_cols.push_row(&l_col);
        #[cfg(feature = "iter-profile")]
        invert_profile::add(
            &invert_profile::ELIM_TAIL_NANOS,
            et_t0.elapsed().as_nanos() as u64 - rp_t0.elapsed().as_nanos() as u64,
        );
    }
    #[cfg(feature = "iter-profile")]
    if density_on {
        if let Some((live, nnz, t0)) = density_prev.take() {
            density_trace::record(&mut density_acc, live, nnz, t0.elapsed().as_nanos() as u64);
        }
        density_trace::report(m, start, &density_acc);
    }
    if live {
        maps.end(&out.piv_row[piv_from..]);
    }
    true
}

impl SparseLu {
    /// Factor the basis columns using the given Markowitz `search_limit` (`None` = exact). The body of
    /// the from-scratch factorization; [`Basis::refactorize`] wraps it with the **exact-retry**:
    /// the capped (cap8) search can pick a worse pivot order whose fill/cancellation drives entries to
    /// numerical zero, producing a *false* singular on a basis that has full rank — exact Markowitz
    /// factors the same basis fine (measured: 25fv47-cap8). So `refactorize` retries here with `None`
    /// on a capped-mode singular before reporting the basis singular.
    pub(super) fn factorize_with(
        &mut self,
        cols: &dyn BasisColumns,
        search_limit: Option<usize>,
    ) -> bool {
        // a refactorize replaces the factor the stash was formed under (the drift guard can
        // fire between the entering FTRAN and the update) — retire it.
        self.spike_stash_armed.set(false);
        self.spike_stash_valid.set(false);
        // likewise the packed scheme's pivotal-row partial: it describes the old factor.
        self.pk_rho_arm.set(packed::PK_NONE);
        self.pk_rho_seed.set(packed::PK_NONE);

        let m = self.m;
        debug_assert_eq!(cols.len(), m);
        self.factorized = false;
        self.ft_etas.clear();
        // Reset the U-position → L-step gather (and its inverse) to identity: a fresh factor has
        // U-step == L-step.
        for (k, p) in self.u_perm.iter_mut().enumerate() {
            *p = k;
        }
        for (k, p) in self.u_perm_inv.iter_mut().enumerate() {
            *p = k;
        }
        self.piv_row.clear();
        self.piv_col.clear();
        self.l_cols.clear();
        self.u_rows.clear();
        self.diag.clear();
        self.inv_diag.borrow_mut().clear();
        self.u_col_adj.borrow_mut().clear();
        self.u_col_adj_valid.set(false);
        self.l_col_adj.clear();
        if m == 0 {
            self.factorized = true;
            self.ap_reset_after_refactorize(); // empty sequence state, kept consistent
            self.pk_reset_after_refactorize();
            return true;
        }
        // Phase 0: run the from-scratch INVERT through the pluggable `InvertKernel` seam. The
        // kernel fills the pre-cleared factor arrays (the `FactorArrays` view over our own storage);
        // the solves, the Forrest–Tomlin update, and the transpose adjacency below all stay here
        // and read what it produces. The shipped default is `MarkowitzInvert`; a challenger backend
        // (Phase 1 flat-CSC) plugs in default-off, byte-identical by the byte-identity contract.
        // The factor arrays were cleared in the preamble above; the kernel fills them.
        let mut out = FactorArrays {
            piv_row: &mut self.piv_row,
            piv_col: &mut self.piv_col,
            row_step: &mut self.row_step,
            col_step: &mut self.col_step,
            l_cols: &mut self.l_cols,
            u_rows: &mut self.u_rows,
            diag: &mut self.diag,
        };
        self.kernel.set_single_pass(self.invert_single_pass.get());
        self.kernel.set_persist(self.invert_persist.get());
        self.kernel.set_col_repair(self.invert_col_repair.get());
        if !self
            .kernel
            .invert(m, cols, search_limit, self.pivot_threshold.get(), &mut out)
        {
            return false; // singular basis (the exact-retry lives in `refactorize`)
        }
        // Build the transpose (column) adjacency the hyper-sparse back-solves traverse. Pure
        // structure derived from the now-step-indexed row views; the numeric values stay in the row
        // views. O(nnz(L)+nnz(U)) once per refactorize, off the Markowitz hot loop.
        self.build_transpose_adj();
        // cache the fresh fill for the synthetic clock's denominator (base_lu_nnz is an
        // O(m) sum — computed once per cold rebuild here, never per pivot).
        self.base_fill = self.base_lu_nnz();
        // the rebuild's work: the factor it wrote and the rows it ordered.
        self.work_tick(self.base_fill + m);
        // the eta-walk work clock starts over on the fresh factor.
        self.walk_work.set(0);
        // the amortized clock: the rebuild's own work in the field's ticks — reading the basis
        // (an entry 60, a row 80), storing the factor (an entry 80) and finishing it (a row 80,
        // an entry 60), the `m` diagonal entries counted as factor entries; the bump's search and
        // elimination are not ticked. No update work is spent on the fresh factor yet.
        if self.rebuild_amortized_clock.get() {
            let basis_nnz: usize = (0..m)
                .map(|i| match cols.column_slices(i) {
                    Some((ix, _)) => ix.len(),
                    None => {
                        let mut n = 0;
                        cols.column(i, &mut |_, _| n += 1);
                        n
                    }
                })
                .sum();
            let factor_nnz = self.base_fill + m;
            self.build_ticks
                .set((60 * basis_nnz + 160 * m + 140 * factor_nnz) as u64);
        }
        self.update_ticks.set(0);
        #[cfg(feature = "ftran-profile")]
        self.st_u_fill_reset();
        self.factorized = true;
        // the append scheme's pivot sequence resets to the identity over the fresh factor
        // (no-op under the carry); the packed scheme packs its column store here too.
        self.ap_reset_after_refactorize();
        self.pk_reset_after_refactorize();
        self.refresh_inv_diag();
        #[cfg(debug_assertions)]
        self.debug_assert_u_offdiagonal();
        true
    }

    /// **basis repair — rank-completion pivot detection.** On a *singular* basis `B`, identify
    /// the rank-completion pivots `(position, row)`: the **redundant basis-column positions** to evict
    /// and the **unpivotable rows** whose logical `−e_row` should replace them (rank-completion with
    /// logicals).
    ///
    /// Runs a self-contained **exact** Gaussian elimination over the active submatrix (Markowitz
    /// minimum-degree order, the same relative admissibility test the factorization uses). Each
    /// successful pivot removes one row *and* one column; on a rank-`m−k` basis exactly `k` rows and
    /// `k` columns are never pivoted — those leftover **columns** are the redundant basis positions and
    /// those leftover **rows** are the missing pivots. Pairing them (both ascending) gives `k` repairs
    /// that are jointly a true rank-`k` completion: drop the `k` redundant columns, add `k` logical
    /// unit columns at the `k` missing rows.
    ///
    /// Determinism comes from the exact order — the failure the first attempt hit
    /// (the "Mechanism A cascade") was re-factoring under the **capped** search, which picks a
    /// different pivot order each pass and flags a different row each time. The second attempt
    /// (evict the *dependent row's own position*) left the basis singular because that column was a
    /// needed pivot elsewhere; pairing the **redundant column** with the **missing row** is the
    /// correct completion.
    ///
    /// Detection only — builds no `L`/`U`. Called on the rare singular event (off every hot path).
    /// Returns `(position, row)` pairs, ascending by position; empty means the basis is actually
    /// full-rank (a false capped-mode singular the exact pass factors fine — no repair needed).
    ///
    /// Inherent helper behind the [`Basis::dependent_pivots`] trait forwarder below.
    ///
    /// `deadline` bounds the O(m³) exact elimination: when a resource deadline is armed and
    /// reached, the search returns `None` mid-way, and the caller treats that exactly like an
    /// unrepairable singular (stops with the resource-limit status). When `deadline` is `None` (a
    /// library caller with no limit) or is never reached, the result is byte-identical to the
    /// unbounded search — the bound is invisible unless it bites.
    pub(super) fn dependent_pivots_impl(
        &self,
        cols: &dyn BasisColumns,
        deadline: Option<std::time::Instant>,
    ) -> Option<Vec<(usize, usize)>> {
        let m = self.m;
        debug_assert_eq!(cols.len(), m);
        if m == 0 {
            return Some(Vec::new());
        }
        let tau = self.pivot_threshold.get();

        // Active submatrix as sparse rows in **original-row** coordinates (rows stay original
        // throughout, mirroring `factorize_with`), live columns only.
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        for j in 0..m {
            cols.column(j, &mut |i, v| {
                if v != 0.0 {
                    rows[i].push((j, v));
                }
            });
        }
        let mut row_live = vec![true; m];
        let mut col_live = vec![true; m];
        // Per-column largest live magnitude, for the relative admissibility test `|a| ≥ τ·max[j]`,
        // and per-column count of live rows holding an entry (the Markowitz column count). Both
        // are read off the live rows once per pass, at the pass's start.
        let mut col_max = vec![0.0f64; m];
        let mut col_cnt = vec![0usize; m];
        let mut dense = vec![0.0f64; m];
        // Marks the columns of the row being eliminated: `mark[j] == stamp` for that row only, a
        // fresh stamp per eliminated row so no earlier row's marks can be read as this one's.
        let mut mark = vec![usize::MAX; m];
        let mut stamp = 0usize;
        // Rows that go empty during elimination — they have no pivot, so they are **missing rows** the
        // rank completion must fill with a logical. Tracked explicitly (NOT via leftover `row_live`):
        // a dropped row leaves `row_live=false`, so without this it would silently fall out of the
        // missing set and desync the column/row pairing (the iter-12605 cardinality mismatch).
        let mut missing_rows: Vec<usize> = Vec::new();

        for _ in 0..m {
            // bound the exact repair by the solve's resource deadline. This outer loop runs up
            // to `m` times and each pass is O(m²) (the Markowitz search plus the elimination spread),
            // so the O(m³) worst case is *unbounded* by `max_iters` — a deadline check here caps the
            // overrun at one pass. Read only when a deadline is armed (`None` short-circuits) and only
            // once per pass, off the per-pivot hot path, so the zero-overhead policy is untouched.
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return None;
            }
            // --- pick a pivot: exact minimum-degree (Markowitz) over the live submatrix ---
            // (score, row, col, value) under the pinned `(score, row, col)` tie-break, matching the
            // factorization's exact order so the dependent set is the one a full exact factor exposes.
            // A live row that has gone empty has no pivot — record it as a missing row and drop it from
            // the active set; its column counterpart stays `col_live` as a redundant position.
            let mut empty_row: Option<usize> = None;
            for (i, row) in rows.iter().enumerate() {
                if row_live[i] && row.is_empty() {
                    empty_row = Some(i);
                    break;
                }
            }
            if let Some(i) = empty_row {
                missing_rows.push(i);
                row_live[i] = false;
                continue;
            }
            col_max.iter_mut().for_each(|x| *x = 0.0);
            col_cnt.iter_mut().for_each(|c| *c = 0);
            for (i, row) in rows.iter().enumerate() {
                if row_live[i] {
                    for &(j, v) in row {
                        col_max[j] = col_max[j].max(v.abs());
                        col_cnt[j] += 1;
                    }
                }
            }

            let mut best: Option<(usize, usize, usize, f64)> = None;
            for (i, row) in rows.iter().enumerate() {
                if !row_live[i] {
                    continue;
                }
                let rc = row.len() - 1;
                for &(j, v) in row {
                    if !col_live[j] || !admissible(v, col_max[j], tau) {
                        continue;
                    }
                    let score = rc * col_cnt[j].saturating_sub(1);
                    if best.is_none_or(|(bs, bi, bj, _)| (score, i, j) < (bs, bi, bj)) {
                        best = Some((score, i, j, v));
                    }
                }
            }

            let pivot = best.or_else(|| {
                // No admissible entry anywhere — relax to the largest live magnitude (pure partial
                // pivoting), exactly as `factorize_with`'s fallback does, so an ill-conditioned but
                // full-rank submatrix is not wrongly flagged dependent.
                let mut fb: Option<(usize, usize, usize, f64)> = None;
                let mut fb_mag = ZERO_PIVOT;
                for (i, row) in rows.iter().enumerate() {
                    if !row_live[i] {
                        continue;
                    }
                    for &(j, v) in row {
                        if col_live[j] && v.abs() > fb_mag {
                            fb_mag = v.abs();
                            fb = Some((0, i, j, v));
                        }
                    }
                }
                fb
            });

            let Some((_, pr, pc, pval)) = pivot else {
                // No nonzero pivot among the remaining live rows/columns: they are all redundant.
                // Leave them flagged live — the post-loop pairing reads the leftover sets directly.
                break;
            };

            // --- eliminate the pivot column from the other live rows (dense spread of the U row) ---
            for &(j, v) in &rows[pr] {
                if j != pc {
                    dense[j] = v;
                }
            }
            for i in 0..m {
                if !row_live[i] || i == pr {
                    continue;
                }
                let Some(&(_, a_ipc)) = rows[i].iter().find(|&&(c, _)| c == pc) else {
                    continue;
                };
                let mult = a_ipc / pval;
                let mut new_row: Vec<(usize, f64)> = Vec::with_capacity(rows[i].len());
                stamp += 1;
                for &(j, _) in &rows[i] {
                    mark[j] = stamp;
                }
                for &(j, v) in &rows[i] {
                    if j == pc {
                        continue;
                    }
                    let nv = if dense[j] != 0.0 {
                        v - mult * dense[j]
                    } else {
                        v
                    };
                    if nv != 0.0 {
                        new_row.push((j, nv));
                    }
                }
                for &(j, _) in &rows[pr] {
                    if j != pc && mark[j] != stamp {
                        let nv = -mult * dense[j];
                        if nv != 0.0 {
                            new_row.push((j, nv));
                        }
                    }
                }
                rows[i] = new_row;
            }
            for &(j, _) in &rows[pr] {
                dense[j] = 0.0;
            }

            // Commit: the pivot row and column leave the active submatrix; the next pass re-reads
            // the live columns' maxima and counts from the eliminated rows.
            row_live[pr] = false;
            col_live[pc] = false;
            rows[pr].clear();
        }

        // Pair the leftover redundant **columns** (basis positions never pivoted) with the leftover
        // missing **rows** (never pivoted), both ascending. Each successful pivot consumed one of each,
        // so the two leftover sets have equal size `k` (the rank deficiency); the i-th redundant column
        // is repaired by the logical of the i-th missing row. The pairing order is arbitrary but
        // deterministic — any bijection completes the rank (a logical `−e_row` is independent of every
        // surviving column at `row`), and ascending/ascending is stable across runs.
        let redundant_cols: Vec<usize> = (0..m).filter(|&j| col_live[j]).collect();
        // The full missing set = rows dropped empty mid-elimination (`missing_rows`) plus any rows
        // still live at the "no pivot anywhere" break. Sort for a stable ascending pairing.
        missing_rows.extend((0..m).filter(|&i| row_live[i]));
        missing_rows.sort_unstable();
        debug_assert_eq!(
            redundant_cols.len(),
            missing_rows.len(),
            "rank-completion needs one redundant column per missing row"
        );
        Some(redundant_cols.into_iter().zip(missing_rows).collect())
    }
}

#[cfg(test)]
mod bump_tests {
    //! **BumpInvert gate — kernel level.** Byte-identity does NOT hold (the peel reorders
    //! singleton pivots), so the arm is the dense reconstruction oracle: the factor arrays must
    //! satisfy `B[piv_row[i]][piv_col[j]] = (L·U)[i][j]` on every basis — random dense-ish
    //! (exercises the bump), triangular (all-peel; the arithmetic-free claim is checked exactly:
    //! zero L fill), and bordered-triangular (BOTH phases — the peel→bump handoff). Solver-level
    //! same-optimum rides the cross-process refactor-gate (`EINHEIT_FACTORIZE=bump`).

    use super::super::{FlatRows, PIVOT_THRESHOLD};
    use super::{BumpInvert, FactorArrays, InvertKernel, MarkowitzInvert};
    use crate::lp::basis::BasisColumns;

    /// Deterministic xorshift so trials never depend on ambient randomness.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn coeff(&mut self) -> f64 {
            (self.below(9) as f64) - 4.0
        }
    }

    /// Dense column-major basis with the `BasisColumns` view the kernels consume.
    struct Dense {
        m: usize,
        a: Vec<f64>, // column-major
    }
    impl Dense {
        fn zeros(m: usize) -> Self {
            Self {
                m,
                a: vec![0.0; m * m],
            }
        }
        fn at(&self, i: usize, j: usize) -> f64 {
            self.a[j * self.m + i]
        }
        fn set(&mut self, i: usize, j: usize, v: f64) {
            self.a[j * self.m + i] = v;
        }
    }
    impl BasisColumns for Dense {
        fn len(&self) -> usize {
            self.m
        }
        fn column(&self, j: usize, f: &mut dyn FnMut(usize, f64)) {
            for i in 0..self.m {
                let v = self.at(i, j);
                if v != 0.0 {
                    f(i, v);
                }
            }
        }
    }

    /// Random diagonally-dominant sparse basis (nonsingular, well-conditioned).
    fn random_basis(rng: &mut Rng, m: usize) -> Dense {
        let mut b = Dense::zeros(m);
        for i in 0..m {
            b.set(i, i, 6.0 + rng.below(4) as f64);
            for _ in 0..2 {
                let j = rng.below(m as u64) as usize;
                if j != i {
                    let v = rng.coeff();
                    if v != 0.0 {
                        b.set(i, j, v);
                    }
                }
            }
        }
        b
    }

    /// A column store with the runs [`BasisColumns::column_slices`] hands out — what the
    /// driver's view gives the kernel — built from a [`Dense`] basis; `scramble` reverses every
    /// other column's run so the single-pass seam's unsorted path is exercised too.
    struct Csc {
        m: usize,
        ptr: Vec<usize>,
        idx: Vec<u32>,
        val: Vec<f64>,
    }
    impl Csc {
        fn from_dense(b: &Dense, scramble: bool) -> Self {
            let (mut ptr, mut idx, mut val) = (vec![0usize], Vec::new(), Vec::new());
            for j in 0..b.m {
                let start = idx.len();
                for i in 0..b.m {
                    let v = b.at(i, j);
                    if v != 0.0 {
                        idx.push(i as u32);
                        val.push(v);
                    }
                }
                if scramble && j % 2 == 1 {
                    idx[start..].reverse();
                    val[start..].reverse();
                }
                ptr.push(idx.len());
            }
            Self {
                m: b.m,
                ptr,
                idx,
                val,
            }
        }
    }
    impl BasisColumns for Csc {
        fn len(&self) -> usize {
            self.m
        }
        fn column(&self, j: usize, f: &mut dyn FnMut(usize, f64)) {
            for k in self.ptr[j]..self.ptr[j + 1] {
                f(self.idx[k] as usize, self.val[k]);
            }
        }
        fn column_slices(&self, j: usize) -> Option<(&[u32], &[f64])> {
            let (a, b) = (self.ptr[j], self.ptr[j + 1]);
            Some((&self.idx[a..b], &self.val[a..b]))
        }
    }

    /// Run a kernel over any column source and return the filled factor buffers.
    #[allow(clippy::type_complexity)]
    fn run_on(
        kernel: &mut dyn InvertKernel,
        cols: &dyn BasisColumns,
    ) -> Option<(Vec<usize>, Vec<usize>, FlatRows, FlatRows, Vec<f64>)> {
        let m = cols.len();
        let (mut piv_row, mut piv_col) = (Vec::new(), Vec::new());
        let (mut row_step, mut col_step) = (vec![0usize; m], vec![0usize; m]);
        let mut l_cols = FlatRows::new();
        let mut u_rows = FlatRows::new();
        let mut diag = Vec::new();
        let ok = kernel.invert(
            m,
            cols,
            None,
            PIVOT_THRESHOLD,
            &mut FactorArrays {
                piv_row: &mut piv_row,
                piv_col: &mut piv_col,
                row_step: &mut row_step,
                col_step: &mut col_step,
                l_cols: &mut l_cols,
                u_rows: &mut u_rows,
                diag: &mut diag,
            },
        );
        ok.then_some((piv_row, piv_col, l_cols, u_rows, diag))
    }

    /// Two factor outputs are the same bits: pivot sequence, every row of `L` and `U` (indices
    /// and values), every diagonal.
    fn assert_same_bits(
        what: &str,
        a: &(Vec<usize>, Vec<usize>, FlatRows, FlatRows, Vec<f64>),
        b: &(Vec<usize>, Vec<usize>, FlatRows, FlatRows, Vec<f64>),
    ) {
        assert_eq!(a.0, b.0, "{what}: the pivot rows differ");
        assert_eq!(a.1, b.1, "{what}: the pivot columns differ");
        assert_eq!(a.4.len(), b.4.len(), "{what}: the step counts differ");
        for k in 0..a.4.len() {
            assert_eq!(
                a.4[k].to_bits(),
                b.4[k].to_bits(),
                "{what}: diag {k} differs"
            );
            let (li, lv) = a.2.row(k);
            let (mi, mv) = b.2.row(k);
            assert_eq!(li, mi, "{what}: L column {k}'s indices differ");
            assert!(
                lv.iter().zip(mv).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{what}: L column {k}'s values differ"
            );
            let (ui, uv) = a.3.row(k);
            let (wi, wv) = b.3.row(k);
            assert_eq!(ui, wi, "{what}: U row {k}'s indices differ");
            assert!(
                uv.iter().zip(wv).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{what}: U row {k}'s values differ"
            );
        }
    }

    // The two inversion seams — the single-pass build and the persistent working set — give
    // the carry's bits on random bases, sorted and scrambled column runs, over repeated
    // inverts on one kernel (the persist seam reusing what the last invert left), and are
    // inert on a source without stored runs.
    #[test]
    fn the_inversion_seams_are_bit_identical_to_the_carry() {
        let mut rng = Rng(0x5eed_1234_9abc_def1);
        let mut carry = BumpInvert::default();
        let mut single = BumpInvert::default();
        single.set_single_pass(true);
        let mut persist = BumpInvert::default();
        persist.set_persist(true);
        let mut both = BumpInvert::default();
        both.set_single_pass(true);
        both.set_persist(true);
        let mut singles_ran = 0u64;
        for trial in 0..24 {
            let m = 8 + (trial % 5) * 23;
            let b = random_basis(&mut rng, m);
            for scramble in [false, true] {
                let csc = Csc::from_dense(&b, scramble);
                let what = format!("trial {trial} m={m} scramble={scramble}");
                let reference = run_on(&mut carry, &csc).expect("the carry factors");
                assert_reconstructs(&b, &reference);
                let s = run_on(&mut single, &csc).expect("single-pass factors");
                assert_same_bits(&format!("{what} single-pass"), &reference, &s);
                let p = run_on(&mut persist, &csc).expect("persist factors");
                assert_same_bits(&format!("{what} persist"), &reference, &p);
                let t = run_on(&mut both, &csc).expect("both seams factor");
                assert_same_bits(&format!("{what} both"), &reference, &t);
                // The dense source has no stored runs: the single-pass seam must stay inert
                // there and still give the same bits.
                let d = run_on(&mut both, &b).expect("both seams factor the dense source");
                assert_same_bits(&format!("{what} dense source"), &reference, &d);
            }
            singles_ran = single.single_pass_inverts();
        }
        assert_eq!(
            singles_ran, 48,
            "the single-pass build ran on every stored-run source"
        );
        assert_eq!(
            both.single_pass_inverts(),
            48,
            "…and not on the dense source"
        );
    }

    // The column-wise statistics repair gives the carry's bits: the same pivot sequence,
    // `L`, `U` and diagonal on random bases — dense enough for fill, drops and refills — with
    // the debug build's per-step consistency assertion (a fresh `ColStats` against the
    // maintained one) running on every step of both arms.
    #[test]
    fn the_column_wise_repair_is_bit_identical_to_the_row_walk() {
        let mut rng = Rng(0x0c0f_fee5_1234_abcd);
        let mut carry = BumpInvert::default();
        let mut lever = BumpInvert::default();
        lever.set_col_repair(true);
        for trial in 0..30 {
            let m = 12 + (trial % 6) * 21;
            let mut b = random_basis(&mut rng, m);
            // A denser off-diagonal band so the bump is wide and the elimination fills, drops
            // and refills entries — the cases the repair's dedup and presence check exist for.
            for i in 0..m {
                for _ in 0..3 {
                    let j = rng.below(m as u64) as usize;
                    if j != i {
                        b.set(i, j, rng.coeff());
                    }
                }
            }
            let csc = Csc::from_dense(&b, false);
            let reference = run_on(&mut carry, &csc).expect("the carry factors");
            assert_reconstructs(&b, &reference);
            let l = run_on(&mut lever, &csc).expect("the column-wise repair factors");
            assert_same_bits(
                &format!("trial {trial} m={m} column-wise repair"),
                &reference,
                &l,
            );
        }
        // Dense bumps — the regime the live mirror exists for: a third of every row
        // filled with small integers, so the elimination cancels entries exactly, refills them,
        // relocates lists and swap-deletes on nearly every step, and the pivot row leaves
        // hundreds of columns at once.
        for trial in 0..8 {
            let m = 24 + trial * 12;
            let mut b = random_basis(&mut rng, m);
            for i in 0..m {
                for _ in 0..m / 3 {
                    let j = rng.below(m as u64) as usize;
                    if j != i {
                        b.set(i, j, rng.coeff());
                    }
                }
            }
            let csc = Csc::from_dense(&b, false);
            let reference = run_on(&mut carry, &csc).expect("the carry factors a dense bump");
            assert_reconstructs(&b, &reference);
            let l = run_on(&mut lever, &csc).expect("the live mirror factors a dense bump");
            assert_same_bits(
                &format!("dense trial {trial} m={m} live column mirror"),
                &reference,
                &l,
            );
        }
    }

    /// [`run_on`] under a chosen Markowitz candidate limit (`None` exact; `Some(8)` is the
    /// shipped cap, whose candidates depend on the order of the count buckets).
    #[allow(clippy::type_complexity)]
    fn run_on_limit(
        kernel: &mut dyn InvertKernel,
        cols: &dyn BasisColumns,
        limit: Option<usize>,
    ) -> Option<(Vec<usize>, Vec<usize>, FlatRows, FlatRows, Vec<f64>)> {
        let m = cols.len();
        let (mut piv_row, mut piv_col) = (Vec::new(), Vec::new());
        let (mut row_step, mut col_step) = (vec![0usize; m], vec![0usize; m]);
        let mut l_cols = FlatRows::new();
        let mut u_rows = FlatRows::new();
        let mut diag = Vec::new();
        let ok = kernel.invert(
            m,
            cols,
            limit,
            PIVOT_THRESHOLD,
            &mut FactorArrays {
                piv_row: &mut piv_row,
                piv_col: &mut piv_col,
                row_step: &mut row_step,
                col_step: &mut col_step,
                l_cols: &mut l_cols,
                u_rows: &mut u_rows,
                diag: &mut diag,
            },
        );
        ok.then_some((piv_row, piv_col, l_cols, u_rows, diag))
    }

    /// The live arm — rows tombstoned in place, column statistics repaired when the search reads
    /// them, long rows walked through slot maps, the count buckets settled at the commit — gives
    /// the lazy arm's bits (the row-walk repair at the end of every step and the
    /// rewrite that shifts each row's survivors down) on bases shaped like the bumps the
    /// tombstones exist for: a few long rows that sit in most pivot columns, long columns, and
    /// small integers that cancel exactly. The exact search, the shipped cap of 8 and a cap of 1
    /// are read: a capped search's candidates follow the count buckets' order, which the order of
    /// the statistics calls decides, and a cap of 1 takes the first candidate it reaches, so any
    /// difference in that order changes the pivot (bit identity must hold under every cap; a
    /// commit that settled a column with a conditional relink fails here, on trial 0's cap of 1). The
    /// debug build's per-step assertions (the maintained statistics against a fresh recompute, the
    /// mirror against the rows) run on both arms, over repeated inverts on one kernel. Each
    /// live-arm path must have fired, or the comparison proved nothing.
    #[test]
    fn the_tombstoned_rows_and_the_repair_on_read_are_bit_identical() {
        use super::live_arm_fired::{
            CANCEL_TOMBS, COMPACT_MOVES, MAP_BUILDS, MAP_RELEASES, MAP_REUSES, MAPPED_UPDATES,
            READ_REPAIRS, TOMB_READS, get,
        };
        let mut rng = Rng(0x7011_b5ee_d00d_cafe);
        let mut lazy = BumpInvert::default();
        let mut live = BumpInvert::default();
        live.set_col_repair(true);
        let mut live_persist = BumpInvert::default();
        live_persist.set_col_repair(true);
        live_persist.set_persist(true);
        let before = [
            get(&CANCEL_TOMBS),
            get(&TOMB_READS),
            get(&COMPACT_MOVES),
            get(&READ_REPAIRS),
            get(&MAP_BUILDS),
            get(&MAPPED_UPDATES),
            get(&MAP_RELEASES),
            get(&MAP_REUSES),
        ];
        let mut compared = 0usize;
        for trial in 0..18 {
            let m = 30 + trial * 7;
            let mut b = random_basis(&mut rng, m);
            // Long rows: each holds an entry in about seven columns of ten.
            for _ in 0..2 + trial % 4 {
                let i = rng.below(m as u64) as usize;
                for j in 0..m {
                    if j != i && rng.below(10) < 7 {
                        b.set(i, j, rng.coeff());
                    }
                }
            }
            // Long columns: each holds an entry in about six rows of ten.
            for _ in 0..1 + trial % 3 {
                let j = rng.below(m as u64) as usize;
                for i in 0..m {
                    if i != j && rng.below(10) < 6 {
                        b.set(i, j, rng.coeff());
                    }
                }
            }
            let csc = Csc::from_dense(&b, trial % 2 == 1);
            for limit in [None, Some(8), Some(1)] {
                let what = format!("trial {trial} m={m} limit={limit:?}");
                let reference = run_on_limit(&mut lazy, &csc, limit);
                let l = run_on_limit(&mut live, &csc, limit);
                let p = run_on_limit(&mut live_persist, &csc, limit);
                match (&reference, &l, &p) {
                    (Some(r), Some(l), Some(p)) => {
                        assert_reconstructs(&b, r);
                        assert_same_bits(&format!("{what} live"), r, l);
                        assert_same_bits(&format!("{what} live, persisted"), r, p);
                        compared += 1;
                    }
                    (None, None, None) => {}
                    _ => panic!(
                        "{what}: the arms disagree on singularity (lazy {}, live {}, persisted {})",
                        reference.is_some(),
                        l.is_some(),
                        p.is_some()
                    ),
                }
            }
        }
        assert!(
            compared >= 45,
            "only {compared} of 54 factorizations compared"
        );
        let fired = [
            get(&CANCEL_TOMBS) - before[0],
            get(&TOMB_READS) - before[1],
            get(&COMPACT_MOVES) - before[2],
            get(&READ_REPAIRS) - before[3],
            get(&MAP_BUILDS) - before[4],
            get(&MAPPED_UPDATES) - before[5],
            get(&MAP_RELEASES) - before[6],
            get(&MAP_REUSES) - before[7],
        ];
        for (what, n) in [
            "a cancellation tombstoned",
            "a tombstone read by a later scan",
            "a survivor moved by a compacting relocation",
            "a column repaired on read",
            "a long row given a slot map",
            "an update through a slot map",
            "a pivot row's map released",
            "a released block taken by a build",
        ]
        .iter()
        .zip(fired)
        {
            assert!(n > 0, "the live arm never fired: {what}");
        }
    }

    // A row singleton whose column's stored run does not ascend takes the sorted path and
    // still pivots in the carry's order.
    #[test]
    fn a_scrambled_row_singleton_column_is_walked_ascending() {
        // Rows 0..3 hold column 0 (a row singleton once column 4's singleton peels nothing);
        // row 0 is a pure row singleton on column 0, so column 0's rows are dropped in order.
        let m = 6;
        let mut b = Dense::zeros(m);
        for i in 0..m {
            b.set(i, i, 5.0);
        }
        for i in 1..5 {
            b.set(i, 0, 1.0 + i as f64);
        }
        b.set(0, 5, 0.0); // an explicit zero the run carries and the build must skip
        let csc = Csc::from_dense(&b, true);
        let mut carry = BumpInvert::default();
        let mut both = BumpInvert::default();
        both.set_single_pass(true);
        both.set_persist(true);
        let reference = run_on(&mut carry, &csc).expect("the carry factors");
        assert_reconstructs(&b, &reference);
        let t = run_on(&mut both, &csc).expect("both seams factor");
        assert_same_bits("scrambled row-singleton column", &reference, &t);
    }

    /// Run a kernel and return the filled factor buffers.
    #[allow(clippy::type_complexity)]
    fn run(
        kernel: &mut dyn InvertKernel,
        b: &Dense,
    ) -> Option<(Vec<usize>, Vec<usize>, FlatRows, FlatRows, Vec<f64>)> {
        let m = b.m;
        let (mut piv_row, mut piv_col) = (Vec::new(), Vec::new());
        let (mut row_step, mut col_step) = (vec![0usize; m], vec![0usize; m]);
        let mut l_cols = FlatRows::new();
        let mut u_rows = FlatRows::new();
        let mut diag = Vec::new();
        let ok = kernel.invert(
            m,
            b,
            None,
            PIVOT_THRESHOLD,
            &mut FactorArrays {
                piv_row: &mut piv_row,
                piv_col: &mut piv_col,
                row_step: &mut row_step,
                col_step: &mut col_step,
                l_cols: &mut l_cols,
                u_rows: &mut u_rows,
                diag: &mut diag,
            },
        );
        ok.then_some((piv_row, piv_col, l_cols, u_rows, diag))
    }

    /// The oracle: `B[piv_row[i]][piv_col[j]] == (L·U)[i][j]` in step space.
    fn assert_reconstructs(
        b: &Dense,
        out: &(Vec<usize>, Vec<usize>, FlatRows, FlatRows, Vec<f64>),
    ) {
        let (piv_row, piv_col, l_cols, u_rows, diag) = out;
        let m = b.m;
        assert_eq!(piv_row.len(), m, "every step must have pivoted");
        // Dense step-space L (unit lower) and U (diag + off-diagonal rows).
        let mut l = vec![0.0; m * m];
        let mut u = vec![0.0; m * m];
        for k in 0..m {
            l[k * m + k] = 1.0;
            u[k * m + k] = diag[k];
            let (idx, val) = u_rows.row(k);
            for (c, v) in idx.iter().zip(val) {
                u[k * m + *c as usize] = *v;
            }
            let (idx, val) = l_cols.row(k);
            for (r, v) in idx.iter().zip(val) {
                l[(*r as usize) * m + k] = *v;
            }
        }
        for i in 0..m {
            for j in 0..m {
                let want = b.at(piv_row[i], piv_col[j]);
                let mut got = 0.0;
                for (k, l_ik) in l[i * m..i * m + m].iter().enumerate() {
                    got += l_ik * u[k * m + j];
                }
                assert!(
                    (got - want).abs() <= 1e-9 * (1.0 + want.abs()),
                    "reconstruction mismatch at step ({i},{j}): {got} vs {want} (m={m})"
                );
            }
        }
    }

    /// Random bases: both phases exercised, bump vs the incumbent both reconstruct.
    #[test]
    fn bump_reconstructs_random_bases() {
        let mut rng = Rng(0x1124_1124);
        for _ in 0..60 {
            let m = 2 + rng.below(22) as usize;
            let b = random_basis(&mut rng, m);
            let bump =
                run(&mut BumpInvert::default(), &b).expect("bump must factor a nonsingular basis");
            assert_reconstructs(&b, &bump);
            let inc = run(&mut MarkowitzInvert, &b).expect("incumbent must factor it too");
            assert_reconstructs(&b, &inc);
        }
    }

    /// A pure upper-triangular basis is ALL peel — and the peel is arithmetic-free, so L must be
    /// exactly the identity (zero stored multiplier fill). This is the peel's non-vacuity arm.
    #[test]
    fn triangular_basis_peels_with_zero_l_fill() {
        let mut rng = Rng(0xfeed);
        for _ in 0..20 {
            let m = 3 + rng.below(20) as usize;
            let mut b = Dense::zeros(m);
            for i in 0..m {
                b.set(i, i, 5.0 + rng.below(3) as f64);
                for j in (i + 1)..m {
                    if rng.below(3) == 0 {
                        let v = rng.coeff();
                        if v != 0.0 {
                            b.set(i, j, v);
                        }
                    }
                }
            }
            let out = run(&mut BumpInvert::default(), &b).expect("triangular basis is nonsingular");
            assert_reconstructs(&b, &out);
            let total_l: usize = (0..m).map(|k| out.2.row(k).0.len()).sum();
            assert_eq!(
                total_l, 0,
                "a triangular basis must peel with ZERO L fill (m={m})"
            );
        }
    }

    /// Bordered-triangular: a triangular top-left with a dense bottom-right corner — the peel
    /// must hand a consistent remainder to the bump (the phase-handoff arm).
    #[test]
    fn bordered_triangular_exercises_the_handoff() {
        let mut rng = Rng(0xbead);
        for _ in 0..20 {
            let t = 6 + rng.below(10) as usize; // triangular part
            let c = 4; // dense corner
            let m = t + c;
            let mut b = Dense::zeros(m);
            for i in 0..t {
                b.set(i, i, 5.0);
                if i + 1 < t {
                    b.set(i, i + 1, rng.coeff());
                }
                // couple the triangular part into the corner so the peel's drops matter
                b.set(i, t + rng.below(c as u64) as usize, rng.coeff());
            }
            for i in t..m {
                for j in t..m {
                    b.set(i, j, if i == j { 7.0 } else { rng.coeff() });
                }
            }
            let out = run(&mut BumpInvert::default(), &b).expect("bordered basis is nonsingular");
            assert_reconstructs(&b, &out);
        }
    }

    /// Singular detection parity: an exactly-zero column must fail BOTH kernels.
    #[test]
    fn zero_column_is_singular_in_both_kernels() {
        let mut b = random_basis(&mut Rng(7), 12);
        for i in 0..12 {
            b.set(i, 5, 0.0);
        }
        assert!(
            run(&mut BumpInvert::default(), &b).is_none(),
            "bump must report singular"
        );
        assert!(
            run(&mut MarkowitzInvert, &b).is_none(),
            "incumbent must report singular"
        );
    }
}

#[cfg(test)]
mod dependent_pivots_tests {
    //! **The rank-completion repair's scans.** `dependent_pivots_impl` once recounted a candidate
    //! entry's column by scanning every live row, and re-read every live column's maximum by
    //! scanning every row for it, after each pivot: on a 5,989-row warm-child basis that went
    //! singular (`neos-3216931-puriri`'s dive) the repair took 60 s. It now reads both once per
    //! pass; the pivots, and so the completion, are the old routine's, kept here as the oracle.

    use super::admissible;
    use crate::lp::basis::BasisColumns;
    use crate::lp::basis::sparse_lu::SparseLu;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// A sparse basis by columns.
    struct Cols(Vec<Vec<(usize, f64)>>);
    impl BasisColumns for Cols {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn column(&self, j: usize, f: &mut dyn FnMut(usize, f64)) {
            for &(i, v) in &self.0[j] {
                f(i, v);
            }
        }
    }

    /// A random sparse `m × m` basis made rank deficient: `k` columns are copies or sums of
    /// others, and one row is emptied.
    fn singular_basis(rng: &mut Rng, m: usize, k: usize) -> Cols {
        let mut cols: Vec<Vec<(usize, f64)>> = (0..m)
            .map(|j| {
                let mut c = vec![(j, 4.0 + rng.below(3) as f64)];
                for _ in 0..3 {
                    let i = rng.below(m as u64) as usize;
                    if c.iter().all(|&(r, _)| r != i) {
                        c.push((i, rng.below(7) as f64 - 3.0));
                    }
                }
                c.retain(|&(_, v)| v != 0.0);
                c
            })
            .collect();
        for _ in 0..k {
            let (a, b, t) = (
                rng.below(m as u64) as usize,
                rng.below(m as u64) as usize,
                rng.below(m as u64) as usize,
            );
            let mut sum = cols[a].clone();
            for &(i, v) in &cols[b] {
                match sum.iter_mut().find(|e| e.0 == i) {
                    Some(e) => e.1 += v,
                    None => sum.push((i, v)),
                }
            }
            sum.retain(|&(_, v)| v != 0.0);
            cols[t] = sum;
        }
        let dead = rng.below(m as u64) as usize;
        for c in &mut cols {
            c.retain(|&(i, _)| i != dead);
        }
        Cols(cols)
    }

    /// The routine before the rewrite, verbatim but for its deadline.
    #[allow(clippy::too_many_lines)]
    fn reference(cols: &dyn BasisColumns, tau: f64) -> Option<Vec<(usize, usize)>> {
        const ZERO_PIVOT: f64 = super::ZERO_PIVOT;
        let m = cols.len();
        debug_assert_eq!(cols.len(), m);
        if m == 0 {
            return Some(Vec::new());
        }

        // Active submatrix as sparse rows in **original-row** coordinates (rows stay original
        // throughout, mirroring `factorize_with`), live columns only.
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        for j in 0..m {
            cols.column(j, &mut |i, v| {
                if v != 0.0 {
                    rows[i].push((j, v));
                }
            });
        }
        let mut row_live = vec![true; m];
        let mut col_live = vec![true; m];
        // Per-column largest live magnitude, for the relative admissibility test `|a| ≥ τ·max[j]`.
        let mut col_max = vec![0.0f64; m];
        for row in &rows {
            for &(j, v) in row {
                col_max[j] = col_max[j].max(v.abs());
            }
        }
        let mut dense = vec![0.0f64; m];
        // Rows that go empty during elimination — they have no pivot, so they are **missing rows** the
        // rank completion must fill with a logical. Tracked explicitly (NOT via leftover `row_live`):
        // a dropped row leaves `row_live=false`, so without this it would silently fall out of the
        // missing set and desync the column/row pairing (the iter-12605 cardinality mismatch).
        let mut missing_rows: Vec<usize> = Vec::new();

        for _ in 0..m {
            // bound the exact repair by the solve's resource deadline. This outer loop runs up
            // to `m` times and each pass is O(m²) (the Markowitz search plus the elimination spread),
            // so the O(m³) worst case is *unbounded* by `max_iters` — a deadline check here caps the
            // overrun at one pass. Read only when a deadline is armed (`None` short-circuits) and only
            // once per pass, off the per-pivot hot path, so the zero-overhead policy is untouched.
            // --- pick a pivot: exact minimum-degree (Markowitz) over the live submatrix ---
            // (score, row, col, value) under the pinned `(score, row, col)` tie-break, matching the
            // factorization's exact order so the dependent set is the one a full exact factor exposes.
            // A live row that has gone empty has no pivot — record it as a missing row and drop it from
            // the active set; its column counterpart stays `col_live` as a redundant position.
            let mut empty_row: Option<usize> = None;
            for (i, row) in rows.iter().enumerate() {
                if row_live[i] && row.is_empty() {
                    empty_row = Some(i);
                    break;
                }
            }
            if let Some(i) = empty_row {
                missing_rows.push(i);
                row_live[i] = false;
                continue;
            }

            let mut best: Option<(usize, usize, usize, f64)> = None;
            for (i, row) in rows.iter().enumerate() {
                if !row_live[i] {
                    continue;
                }
                let rc = row.len() - 1;
                for &(j, v) in row {
                    if !col_live[j] || !admissible(v, col_max[j], tau) {
                        continue;
                    }
                    let cc = rows
                        .iter()
                        .zip(&row_live)
                        .filter(|&(r, &live)| live && r.iter().any(|&(c, _)| c == j))
                        .count();
                    let score = rc * cc.saturating_sub(1);
                    if best.is_none_or(|(bs, bi, bj, _)| (score, i, j) < (bs, bi, bj)) {
                        best = Some((score, i, j, v));
                    }
                }
            }

            let pivot = best.or_else(|| {
                // No admissible entry anywhere — relax to the largest live magnitude (pure partial
                // pivoting), exactly as `factorize_with`'s fallback does, so an ill-conditioned but
                // full-rank submatrix is not wrongly flagged dependent.
                let mut fb: Option<(usize, usize, usize, f64)> = None;
                let mut fb_mag = ZERO_PIVOT;
                for (i, row) in rows.iter().enumerate() {
                    if !row_live[i] {
                        continue;
                    }
                    for &(j, v) in row {
                        if col_live[j] && v.abs() > fb_mag {
                            fb_mag = v.abs();
                            fb = Some((0, i, j, v));
                        }
                    }
                }
                fb
            });

            let Some((_, pr, pc, pval)) = pivot else {
                // No nonzero pivot among the remaining live rows/columns: they are all redundant.
                // Leave them flagged live — the post-loop pairing reads the leftover sets directly.
                break;
            };

            // --- eliminate the pivot column from the other live rows (dense spread of the U row) ---
            for &(j, v) in &rows[pr] {
                if j != pc {
                    dense[j] = v;
                }
            }
            for i in 0..m {
                if !row_live[i] || i == pr {
                    continue;
                }
                let Some(&(_, a_ipc)) = rows[i].iter().find(|&&(c, _)| c == pc) else {
                    continue;
                };
                let mult = a_ipc / pval;
                let mut new_row: Vec<(usize, f64)> = Vec::with_capacity(rows[i].len());
                for &(j, v) in &rows[i] {
                    if j == pc {
                        continue;
                    }
                    let nv = if dense[j] != 0.0 {
                        v - mult * dense[j]
                    } else {
                        v
                    };
                    if nv != 0.0 {
                        new_row.push((j, nv));
                    }
                }
                for &(j, _) in &rows[pr] {
                    if j != pc && !rows[i].iter().any(|&(c, _)| c == j) {
                        let nv = -mult * dense[j];
                        if nv != 0.0 {
                            new_row.push((j, nv));
                        }
                    }
                }
                rows[i] = new_row;
            }
            for &(j, _) in &rows[pr] {
                dense[j] = 0.0;
            }

            // Commit: the pivot row and column leave the active submatrix.
            row_live[pr] = false;
            col_live[pc] = false;
            rows[pr].clear();
            // Repair the live max of every still-live column (its entries changed under elimination).
            for j in 0..m {
                if col_live[j] {
                    let mut mx = 0.0f64;
                    for (i, row) in rows.iter().enumerate() {
                        if row_live[i]
                            && let Some(&(_, v)) = row.iter().find(|&&(c, _)| c == j)
                        {
                            mx = mx.max(v.abs());
                        }
                    }
                    col_max[j] = mx;
                }
            }
        }

        // Pair the leftover redundant **columns** (basis positions never pivoted) with the leftover
        // missing **rows** (never pivoted), both ascending. Each successful pivot consumed one of each,
        // so the two leftover sets have equal size `k` (the rank deficiency); the i-th redundant column
        // is repaired by the logical of the i-th missing row. The pairing order is arbitrary but
        // deterministic — any bijection completes the rank (a logical `−e_row` is independent of every
        // surviving column at `row`), and ascending/ascending is stable across runs.
        let redundant_cols: Vec<usize> = (0..m).filter(|&j| col_live[j]).collect();
        // The full missing set = rows dropped empty mid-elimination (`missing_rows`) plus any rows
        // still live at the "no pivot anywhere" break. Sort for a stable ascending pairing.
        missing_rows.extend((0..m).filter(|&i| row_live[i]));
        missing_rows.sort_unstable();
        debug_assert_eq!(
            redundant_cols.len(),
            missing_rows.len(),
            "rank-completion needs one redundant column per missing row"
        );
        Some(redundant_cols.into_iter().zip(missing_rows).collect())
    }

    #[test]
    fn the_repairs_pivots_are_the_old_routines() {
        let mut rng = Rng(0x5eed_1234_abcd_0001);
        let mut repaired = 0;
        for trial in 0..60 {
            let m = 20 + (trial % 7) * 9;
            let b = singular_basis(&mut rng, m, 1 + trial % 4);
            let lu = SparseLu::new(m);
            let tau = lu.pivot_threshold.get();
            let got = lu.dependent_pivots_impl(&b, None);
            assert_eq!(got, reference(&b, tau), "trial {trial} (m = {m})");
            repaired += usize::from(got.is_some_and(|p| !p.is_empty()));
        }
        // Non-vacuity: the trials are singular, so the repair has pivots to pick.
        assert!(repaired >= 50, "only {repaired} of 60 trials were singular");
    }
}
