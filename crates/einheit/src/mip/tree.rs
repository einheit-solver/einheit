//! The branch-and-bound tree: an arena of bound-delta nodes + the open-node ordering.
//!
//! A [`Node`] stores **one** variable-bound delta from its parent (absolute values, as
//! [`crate::lp::reoptimize`] takes them), the parent's dual bound, depth,
//! and the warm-start basis — never a model copy. The racer owns the **bound trail**: the
//! root→node path of deltas, reconstructed by an ancestor walk when a node is picked up
//! ([`Tree::trail`]). Replay order matters: [`crate::lp::reoptimize`] applies `bound_changes` in
//! order with later-wins, so the trail is emitted root-first and a re-branched column ends at its
//! deepest (tightest) bounds.

use crate::lp::solution::BasisStatus;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, TryReserveError};
use std::sync::Arc;

/// Node id into the arena. u32 — 4 G nodes outlives any single-racer run we care to wait for.
pub type NodeId = u32;

/// Sentinel parent for the two root children (their trail is just their own delta).
const NO_PARENT: NodeId = NodeId::MAX;

/// A node with no chain of tightenings ([`Tree::attach_chain`]).
const NO_CHAIN: u32 = u32::MAX;

/// A container whose buffer is at least this many bytes grows by [`STEP_SHARE`] of its capacity
/// at a time; a smaller one doubles, as `Vec` does.
const STEP_FROM_BYTES: usize = 16 << 20;

/// The share of its capacity a large container grows by: an eighth. A container that doubles
/// asks for as much again as it holds in one request, and the racers' trees grow at the same
/// rate, so their containers fill together: on a model with long chains the trees of seven racers
/// asked for 2 GiB within one memory reading, which no reading had seen coming. Growing by an
/// eighth, all trees together ask for at most an eighth of what they hold, which is the reserve a
/// budget derived from the system keeps ([`crate::mip::memory`]).
const STEP_SHARE: usize = 8;

/// The capacity a container of `capacity` elements of `size` bytes takes to hold `more` more
/// than its `len`: unchanged while they fit; otherwise doubled, or grown by [`STEP_SHARE`] of
/// itself once its buffer is [`STEP_FROM_BYTES`] large, and at least what is needed.
fn grown(len: usize, capacity: usize, more: usize, size: usize) -> usize {
    let need = len.saturating_add(more);
    if need <= capacity {
        return capacity;
    }
    let step = if capacity.saturating_mul(size) >= STEP_FROM_BYTES {
        capacity / STEP_SHARE
    } else {
        capacity
    };
    need.max(capacity.saturating_add(step)).max(4)
}

/// Bytes of address space a container asks for when it makes room for `more` more elements:
/// what its buffer grows by ([`grown`]), `0` while they fit.
fn growth<T>(len: usize, capacity: usize, more: usize) -> u64 {
    ((grown(len, capacity, more, size_of::<T>()) - capacity) * size_of::<T>()) as u64
}

/// Give `v` room for `more` more elements, growing its buffer as [`grown`] says.
fn make_room<T>(v: &mut Vec<T>, more: usize) {
    let to = grown(v.len(), v.capacity(), more, size_of::<T>());
    if to > v.capacity() {
        v.reserve_exact(to - v.len());
    }
}

/// [`make_room`] that reports a refused allocation instead of aborting the process. When the
/// step is refused it asks for what is needed alone.
fn try_make_room<T>(v: &mut Vec<T>, more: usize) -> Result<(), TryReserveError> {
    let to = grown(v.len(), v.capacity(), more, size_of::<T>());
    if to > v.capacity() && v.try_reserve_exact(to - v.len()).is_err() {
        v.try_reserve_exact(more)?;
    }
    Ok(())
}

/// Bytes of a forest node before its chain ([`Tree::write_forest`]): tag, parent, column, bounds,
/// bound key, depth, step, chain length.
const FOREST_HEAD: usize = 1 + 4 + 4 + 8 + 8 + 8 + 4 + 4 + 4;
/// Bytes of one chain entry in a forest: the column and its two bounds.
const FOREST_ENTRY: usize = 4 + 8 + 8;

/// A basis statement packed at two bits per variable — [`BasisStatus`] has four values — so an
/// open node's warm start costs `(n + m) / 4` bytes instead of `n + m`.
#[derive(Debug)]
pub struct PackedBasis {
    len: u32,
    /// The era of the relaxation the statement is over ([`crate::mip::live`]): which rows
    /// added after the root its tail stands for.
    era: u32,
    bits: Box<[u8]>,
    /// The search path's version of the relaxation the statement is over, when the root's pool
    /// rows leave and return per path ([`crate::mip::live::PathRows`]); `u32::MAX` otherwise.
    path: u32,
    /// Per row of that version's pool rows, in its order: how many node LPs in a row on the path
    /// had the row slack. Empty off a path version.
    ages: Box<[u8]>,
}

impl PackedBasis {
    /// Pack a statement over a relaxation of era 0: the root's, or one no row has left.
    #[must_use]
    pub fn pack(statuses: &[BasisStatus]) -> Self {
        Self::pack_in(statuses, 0)
    }

    /// Pack a statement over a relaxation of the era `era`.
    #[must_use]
    pub fn pack_in(statuses: &[BasisStatus], era: u32) -> Self {
        let mut bits = vec![0u8; statuses.len().div_ceil(4)].into_boxed_slice();
        for (i, s) in statuses.iter().enumerate() {
            let code: u8 = match s {
                BasisStatus::Basic => 0,
                BasisStatus::NonbasicLower => 1,
                BasisStatus::NonbasicUpper => 2,
                BasisStatus::NonbasicFree => 3,
            };
            bits[i / 4] |= code << (2 * (i % 4));
        }
        PackedBasis {
            len: u32::try_from(statuses.len()).expect("basis outgrew u32"),
            era,
            bits,
            path: u32::MAX,
            ages: Box::default(),
        }
    }

    /// Pack a statement over the path version `path`, with the ages of its pool rows.
    #[must_use]
    pub fn pack_on_path(statuses: &[BasisStatus], path: u32, ages: Box<[u8]>) -> Self {
        PackedBasis {
            path,
            ages,
            ..Self::pack_in(statuses, 0)
        }
    }

    /// The path version the statement is over, if it is over one.
    #[must_use]
    pub fn path(&self) -> Option<u32> {
        (self.path != u32::MAX).then_some(self.path)
    }

    /// The ages of the path version's pool rows; empty off a path version.
    #[must_use]
    pub fn ages(&self) -> &[u8] {
        &self.ages
    }

    /// The era of the relaxation the statement is over.
    #[must_use]
    pub fn era(&self) -> u32 {
        self.era
    }

    /// Bytes the statement takes behind its `Arc`: the shared counts, the struct, and the packed
    /// statuses.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (2 * size_of::<usize>() + size_of::<Self>() + self.bits.len() + self.ages.len()) as u64
    }

    /// The statement's length, `n + m`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Write the statement into `out` (cleared first), reusing its allocation.
    pub fn unpack_into(&self, out: &mut Vec<BasisStatus>) {
        out.clear();
        out.extend(
            (0..self.len()).map(|i| match (self.bits[i / 4] >> (2 * (i % 4))) & 3 {
                0 => BasisStatus::Basic,
                1 => BasisStatus::NonbasicLower,
                2 => BasisStatus::NonbasicUpper,
                _ => BasisStatus::NonbasicFree,
            }),
        );
    }
}

/// A node's warm start: shared by the siblings of one branching, absent once taken, freed, or
/// never stored (a rebuilt ancestor).
pub type Basis = Option<Arc<PackedBasis>>;

/// What the branch imposed on this child — the brancher's pseudocost learning signal:
/// which side it took and the rounding distance it moved (down: `f⁻`, up: `1−f⁻` of the parent's
/// fractional value). Inert to the search itself.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BranchStep {
    /// `true` = the ceiling child.
    pub up: bool,
    /// Rounding distance in `[0, 1]` (f32 — a learning signal, not an arithmetic input).
    pub frac_dist: f32,
}

/// One open subproblem: a single bound-delta from `parent`, plus what the racer needs to pick it
/// up cold — the inherited dual bound (in **minimization key space**, see [`crate::mip::driver`]), the
/// depth, and the parent's optimal basis to warm-start from.
#[derive(Debug)]
pub struct Node {
    parent: NodeId,
    /// The delta: structural column `col` gets absolute bounds `[lo, hi]` in this subtree.
    pub col: u32,
    pub lo: f64,
    pub hi: f64,
    /// The branch signal for pseudocost learning ([`Node::step`]), packed: the rounding distance,
    /// negative (the sign bit, so `-0.0` too) for the ceiling child.
    step: f32,
    /// The node's own tightenings, which hold below it after its delta: a span of the tree's
    /// chain store ([`Tree::attach_chain`]), or [`NO_CHAIN`].
    chain: u32,
    /// Parent's LP objective in key space — a valid lower bound on everything below this node.
    pub bound_key: f64,
    pub depth: u32,
    /// Live references: one while the node itself is open or in flight, plus one per stored child
    /// not yet released. At zero the slot is freed and reused ([`Tree::close`]).
    refs: u32,
    /// The parent's per-variable basis statement (`Solution::var_status`), packed — the warm
    /// start, shared by the siblings of one branching, and taken out when the node is picked up
    /// ([`Tree::take_basis`]), so a solved or pruned node holds none: memory follows the open
    /// frontier, not every node ever created.
    pub basis: Basis,
}

impl Node {
    /// The branch signal for pseudocost learning.
    #[must_use]
    pub fn step(&self) -> BranchStep {
        BranchStep {
            up: self.step.is_sign_negative(),
            frac_dist: self.step.abs(),
        }
    }
}

/// Heap entry: min-first by `bound_key`, the store order (`seq`) as the deterministic tie-break
/// (REQ-CORRECT — the single racer is deterministic; no wall-clock or address-order tie-breaks).
/// Slots are reused, so the tie-break is the store counter, not the slot id.
struct OpenEntry {
    bound_key: f64,
    seq: u64,
    id: NodeId,
}

impl PartialEq for OpenEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for OpenEntry {}
impl PartialOrd for OpenEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OpenEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is max-first: invert so the SMALLEST bound (most promising) pops first,
        // then the smallest id (oldest) among ties.
        other
            .bound_key
            .total_cmp(&self.bound_key)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// A span of the chain store: `len` entries from `start`. A freed span has `len == 0`.
#[derive(Debug, Clone, Copy)]
struct Span {
    start: u32,
    len: u32,
}

/// The tree's chains of own tightenings ([`Tree::attach_chain`]), as structure-of-arrays
/// `(col, lo, hi)` entries — 20 bytes a bound change — in spans. A new chain is appended; a freed
/// span's entries become garbage, and once there is more garbage than live entries the store is
/// compacted in place, so it holds at most about twice what is live.
#[derive(Debug, Default)]
struct ChainStore {
    cols: Vec<u32>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    spans: Vec<Span>,
    /// Freed span slots, reused by the next chain.
    free: Vec<u32>,
    /// Entries in live spans.
    live: usize,
    /// Chains the store still takes before it refuses to grow, as an allocation the system
    /// refuses would make it (test builds only); `None` takes every chain.
    #[cfg(test)]
    refuse_after: Option<usize>,
}

impl ChainStore {
    /// Compaction waits for at least this many garbage entries, so a small store never compacts.
    const COMPACT_MIN: usize = 1 << 12;

    /// Store `deltas` as a new span and return its id; an error when the store cannot grow to
    /// hold them, which leaves it as it was.
    fn store(&mut self, deltas: &[(usize, f64, f64)]) -> Result<u32, TryReserveError> {
        let start = u32::try_from(self.cols.len()).expect("chain store outgrew u32");
        let len = u32::try_from(deltas.len()).expect("chain outgrew u32");
        #[cfg(test)]
        if let Some(left) = &mut self.refuse_after {
            if *left == 0 {
                // The error an allocation the system refuses returns.
                Vec::<u8>::new().try_reserve_exact(usize::MAX)?;
            }
            *left = left.saturating_sub(1);
        }
        // Room for everything first, so a refused allocation leaves the three arrays in step.
        try_make_room(&mut self.cols, deltas.len())?;
        try_make_room(&mut self.lo, deltas.len())?;
        try_make_room(&mut self.hi, deltas.len())?;
        if self.free.is_empty() {
            try_make_room(&mut self.spans, 1)?;
        }
        for &(c, lo, hi) in deltas {
            self.cols
                .push(u32::try_from(c).expect("column index outgrew u32"));
            self.lo.push(lo);
            self.hi.push(hi);
        }
        self.live += deltas.len();
        let span = Span { start, len };
        Ok(match self.free.pop() {
            Some(id) => {
                self.spans[id as usize] = span;
                id
            }
            None => {
                let id = u32::try_from(self.spans.len()).expect("chain spans outgrew u32");
                debug_assert_ne!(id, NO_CHAIN, "chain spans reached the sentinel");
                self.spans.push(span);
                id
            }
        })
    }

    /// Span `id`'s deltas, in the order they were stored.
    fn deltas(&self, id: u32) -> impl DoubleEndedIterator<Item = (usize, f64, f64)> + '_ {
        let Span { start, len } = self.spans[id as usize];
        let r = start as usize..(start + len) as usize;
        r.map(|i| (self.cols[i] as usize, self.lo[i], self.hi[i]))
    }

    /// Free span `id`; compact once the garbage outgrows the live entries.
    fn free(&mut self, id: u32) {
        let span = &mut self.spans[id as usize];
        debug_assert!(span.len > 0, "freeing a freed chain");
        self.live -= span.len as usize;
        span.len = 0;
        make_room(&mut self.free, 1);
        self.free.push(id);
        let garbage = self.garbage();
        if garbage >= Self::COMPACT_MIN && garbage > self.live {
            self.compact();
        }
    }

    /// Entries of freed spans the arrays still hold.
    fn garbage(&self) -> usize {
        self.cols.len() - self.live
    }

    /// Compact once the garbage is [`STEP_SHARE`] of the live entries, well before it outgrows
    /// them: the arrays then take the next chains in the freed room, where waiting for the usual
    /// share would have them grow by a step first.
    fn compact_early(&mut self) {
        let garbage = self.garbage();
        if garbage >= Self::COMPACT_MIN && garbage >= self.live / STEP_SHARE {
            self.compact();
        }
    }

    /// Move every live span down over the garbage, in start order, and drop the tail.
    fn compact(&mut self) {
        let mut order: Vec<u32> = (0..self.spans.len() as u32)
            .filter(|&id| self.spans[id as usize].len > 0)
            .collect();
        order.sort_unstable_by_key(|&id| self.spans[id as usize].start);
        let mut to = 0usize;
        for id in order {
            let Span { start, len } = self.spans[id as usize];
            let (from, n) = (start as usize, len as usize);
            self.cols.copy_within(from..from + n, to);
            self.lo.copy_within(from..from + n, to);
            self.hi.copy_within(from..from + n, to);
            self.spans[id as usize].start = to as u32;
            to += n;
        }
        debug_assert_eq!(to, self.live);
        self.cols.truncate(to);
        self.lo.truncate(to);
        self.hi.truncate(to);
    }

    /// Bytes the store's containers would request if they took `chains` more spans and
    /// `entries` more entries ([`Tree::growth_bytes`]).
    fn growth_bytes(&self, chains: usize, entries: usize) -> u64 {
        let n = self.cols.len();
        growth::<u32>(n, self.cols.capacity(), entries)
            + growth::<f64>(n, self.lo.capacity(), entries)
            + growth::<f64>(n, self.hi.capacity(), entries)
            + growth::<Span>(self.spans.len(), self.spans.capacity(), chains)
    }

    /// Bytes of the live entries and the live spans.
    fn held_bytes(&self) -> usize {
        self.live * (size_of::<u32>() + 2 * size_of::<f64>())
            + (self.spans.len() - self.free.len()) * size_of::<Span>()
    }

    /// Bytes the store's containers have reserved.
    fn reserved_bytes(&self) -> usize {
        self.cols.capacity() * size_of::<u32>()
            + (self.lo.capacity() + self.hi.capacity()) * size_of::<f64>()
            + self.spans.capacity() * size_of::<Span>()
            + self.free.capacity() * size_of::<u32>()
    }
}

/// The arena + best-bound frontier. A closed node stays in the arena while it is an ancestor of a
/// live node (its delta is part of that node's trail); once no live node descends from it, its
/// slot is freed and reused. Only ids move through the heap.
pub struct Tree {
    arena: Vec<Node>,
    open: BinaryHeap<OpenEntry>,
    /// Freed arena slots, reused by the next store.
    free: Vec<NodeId>,
    /// Nodes stored so far: the heap's tie-break, independent of slot reuse.
    seq: u64,
    /// The nodes' own tightenings ([`Tree::attach_chain`]).
    chains: ChainStore,
    /// Bytes of the distinct warm-start statements the arena holds.
    basis_bytes: u64,
    /// How many of this tree's arena nodes hold each basis statement it counts, by the
    /// statement's address: a statement is counted once, when the first node of this tree stores
    /// it, and released when the last lets it go. The count is the tree's own: one statement can
    /// be held by nodes of several racers' trees (a donated node carries its basis), and each
    /// tree counts and releases what its own nodes hold.
    held: HashMap<usize, u32>,
    /// Whether the chain store was refused room for a chain ([`Tree::starved`]).
    starved: bool,
}

/// What a [`Tree`] holds, in counts and bytes ([`Tree::memory`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TreeMemory {
    /// Live arena nodes: open, in flight, or an ancestor of one.
    pub nodes: u64,
    /// Bound changes the live nodes' chains of own tightenings record.
    pub chain_entries: u64,
    /// Open nodes on the frontier.
    pub open: u64,
    /// Bytes of the distinct warm-start statements the arena holds.
    pub basis_bytes: u64,
    /// Bytes of the live nodes, their chains, the open entries and the statements: what the tree
    /// holds.
    pub bytes: u64,
    /// Bytes the tree's containers have reserved, used or not, plus the statements.
    pub reserved_bytes: u64,
}

impl TreeMemory {
    /// The larger of each field: a high-water mark over several readings.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        TreeMemory {
            nodes: self.nodes.max(other.nodes),
            chain_entries: self.chain_entries.max(other.chain_entries),
            open: self.open.max(other.open),
            basis_bytes: self.basis_bytes.max(other.basis_bytes),
            bytes: self.bytes.max(other.bytes),
            reserved_bytes: self.reserved_bytes.max(other.reserved_bytes),
        }
    }

    /// The sum of each field: several racers' trees together.
    #[must_use]
    pub fn sum(self, other: Self) -> Self {
        TreeMemory {
            nodes: self.nodes + other.nodes,
            chain_entries: self.chain_entries + other.chain_entries,
            open: self.open + other.open,
            basis_bytes: self.basis_bytes + other.basis_bytes,
            bytes: self.bytes + other.bytes,
            reserved_bytes: self.reserved_bytes + other.reserved_bytes,
        }
    }
}

impl Tree {
    #[must_use]
    pub fn new() -> Self {
        Tree {
            arena: Vec::new(),
            open: BinaryHeap::new(),
            free: Vec::new(),
            seq: 0,
            chains: ChainStore::default(),
            basis_bytes: 0,
            held: HashMap::new(),
            starved: false,
        }
    }

    /// An arena node now holds `basis`: count its bytes if no other node of this tree does.
    fn hold(&mut self, basis: &Basis) {
        if let Some(b) = basis {
            let count = self.held.entry(Arc::as_ptr(b) as usize).or_insert(0);
            *count += 1;
            if *count == 1 {
                self.basis_bytes += b.bytes();
            }
        }
    }

    /// An arena node let `basis` go: release its bytes if no other node of this tree holds it.
    fn release(&mut self, basis: &Basis) {
        if let Some(b) = basis {
            let key = Arc::as_ptr(b) as usize;
            let Some(count) = self.held.get_mut(&key) else {
                debug_assert!(false, "a basis released that this tree never held");
                return;
            };
            *count -= 1;
            if *count == 0 {
                self.held.remove(&key);
                self.basis_bytes -= b.bytes();
            }
        }
    }

    /// What the tree holds now. Constant time.
    #[must_use]
    pub fn memory(&self) -> TreeMemory {
        let nodes = self.arena.len() - self.free.len();
        let held = nodes * size_of::<Node>()
            + self.open.len() * size_of::<OpenEntry>()
            + self.chains.held_bytes();
        let reserved = self.arena.capacity() * size_of::<Node>()
            + self.open.capacity() * size_of::<OpenEntry>()
            + self.free.capacity() * size_of::<NodeId>()
            + self.chains.reserved_bytes();
        TreeMemory {
            nodes: nodes as u64,
            chain_entries: self.chains.live as u64,
            open: self.open.len() as u64,
            basis_bytes: self.basis_bytes,
            bytes: held as u64 + self.basis_bytes,
            reserved_bytes: reserved as u64 + self.basis_bytes,
        }
    }

    /// Store a child of `parent` (`None` = a root child) in the arena WITHOUT enqueuing it —
    /// the plunge path: the racer dives into this child next, skipping the frontier
    /// (node selection is best promise from the frontier plus a local plunge). Returns its id.
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &mut self,
        parent: Option<NodeId>,
        col: u32,
        lo: f64,
        hi: f64,
        step: BranchStep,
        bound_key: f64,
        depth: u32,
        basis: Basis,
    ) -> NodeId {
        let node = Node {
            parent: parent.unwrap_or(NO_PARENT),
            col,
            lo,
            hi,
            step: if step.up {
                -step.frac_dist
            } else {
                step.frac_dist
            },
            chain: NO_CHAIN,
            bound_key,
            depth,
            refs: 1,
            basis,
        };
        if let Some(p) = parent {
            self.arena[p as usize].refs += 1;
        }
        self.hold(&node.basis);
        self.seq += 1;
        match self.free.pop() {
            Some(slot) => {
                self.arena[slot as usize] = node;
                slot
            }
            None => {
                let id = NodeId::try_from(self.arena.len()).expect("node arena outgrew u32");
                make_room(&mut self.arena, 1);
                self.arena.push(node);
                id
            }
        }
    }

    /// Put `entry` on the frontier, growing the heap as the tree's other containers grow.
    fn open_push(&mut self, entry: OpenEntry) {
        let (len, capacity) = (self.open.len(), self.open.capacity());
        let to = grown(len, capacity, 1, size_of::<OpenEntry>());
        if to > capacity {
            self.open.reserve_exact(to - len);
        }
        self.open.push(entry);
    }

    /// Store a child and enqueue it on the best-bound frontier (the sibling path).
    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        parent: Option<NodeId>,
        col: u32,
        lo: f64,
        hi: f64,
        step: BranchStep,
        bound_key: f64,
        depth: u32,
        basis: Basis,
    ) -> NodeId {
        let seq = self.seq;
        let id = self.store(parent, col, lo, hi, step, bound_key, depth, basis);
        self.open_push(OpenEntry { bound_key, seq, id });
        id
    }

    /// Take node `id`'s warm-start basis out of the arena, leaving an empty one. A basis is read
    /// once — by the node's own solve, or by the racer it is donated to — so the racer takes it
    /// when it picks the node up, and a closed node keeps only its bound delta.
    pub fn take_basis(&mut self, id: NodeId) -> Basis {
        let basis = self.arena[id as usize].basis.take();
        self.release(&basis);
        basis
    }

    /// The racer is done with node `id`: it was solved (and its children, if any, stored),
    /// pruned, or donated. Drops the node's own reference and frees every node on its path that
    /// no live node descends from any more, so memory follows the open frontier.
    pub fn close(&mut self, id: NodeId) {
        let mut cur = id;
        loop {
            let n = &mut self.arena[cur as usize];
            debug_assert!(n.refs > 0, "closing a freed node");
            n.refs -= 1;
            if n.refs > 0 {
                return;
            }
            let parent = n.parent;
            let chain = std::mem::replace(&mut n.chain, NO_CHAIN);
            let basis = n.basis.take();
            self.release(&basis);
            if chain != NO_CHAIN {
                self.chains.free(chain);
            }
            make_room(&mut self.free, 1);
            self.free.push(cur);
            if parent == NO_PARENT {
                return;
            }
            cur = parent;
        }
    }

    /// Store a node donated from another racer's tree WITHOUT enqueuing it: `trail` is its
    /// root-to-node list of absolute bound changes and `branchings` the positions in it of the
    /// branching decisions (the donor's [`Tree::trail_and_branchings`]). The path is rebuilt
    /// with one closed ancestor per branching, each carrying the entries up to the next one as
    /// its chain, so [`Tree::trail`], [`Tree::effective_bounds`] and [`Tree::branched_into`]
    /// read the node exactly as the donor did. Returns the node's id.
    ///
    /// The branchings matter to what reads the path as decisions: orbital fixing holds the
    /// columns a path branched to 1 when it reads the orbits below, and a path that reported
    /// only its first and last entry would leave it a group that is no symmetry of the node.
    #[allow(clippy::too_many_arguments)]
    pub fn adopt(
        &mut self,
        trail: &[(usize, f64, f64)],
        branchings: &[u32],
        step: BranchStep,
        bound_key: f64,
        depth: u32,
        basis: Basis,
    ) -> NodeId {
        assert!(!trail.is_empty(), "a donated node has a trail");
        let col32 = |c: usize| u32::try_from(c).expect("column index outgrew u32");
        let last = trail.len() - 1;
        // The entries that start a node: every branching, and the first and the last entry
        // whatever the donor marked.
        let starts = |p: usize| p == 0 || p == last || branchings.contains(&(p as u32));
        let count = (0..trail.len()).filter(|&p| starts(p)).count();
        let base = depth.saturating_sub(u32::try_from(count - 1).expect("path outgrew u32"));
        let mut basis = basis;
        let mut parent: Option<NodeId> = None;
        let mut at = 0;
        let mut k = 0u32;
        while at < trail.len() {
            let mut next = at + 1;
            while next < trail.len() && !starts(next) {
                next += 1;
            }
            let (col, lo, hi) = trail[at];
            let id = if at == last {
                let depth = depth.max(base + k);
                self.store(
                    parent,
                    col32(col),
                    lo,
                    hi,
                    step,
                    bound_key,
                    depth,
                    basis.take(),
                )
            } else {
                let step = BranchStep::default();
                self.store(parent, col32(col), lo, hi, step, bound_key, base + k, None)
            };
            if next > at + 1 {
                self.attach_chain(id, &trail[at + 1..next]);
            }
            // A rebuilt ancestor is closed: it lives only while the node does.
            if let Some(a) = parent {
                self.close(a);
            }
            parent = Some(id);
            at = next;
            k += 1;
        }
        parent.expect("the trail is not empty")
    }

    /// Put stored node `id` on the frontier, behind every node already stored (the tie-break).
    pub fn enqueue(&mut self, id: NodeId) {
        let bound_key = self.arena[id as usize].bound_key;
        self.open_push(OpenEntry {
            bound_key,
            seq: self.seq,
            id,
        });
        self.seq += 1;
    }

    /// Write the open nodes `leaves` and every ancestor they need, as a forest: each node once,
    /// a parent before its children, so nodes that share ancestors share them on disk as in the
    /// arena. Returns the bytes written. The nodes stay stored; the caller closes them once the
    /// write succeeded ([`read_forest`](Self::read_forest) reads it back).
    ///
    /// A node is a tag (`1` for an open node, `0` for an ancestor), its parent's place in the
    /// forest (`u32::MAX` for none), its delta, bound, depth and packed step, and its chain.
    pub(crate) fn write_forest(
        &self,
        leaves: &[NodeId],
        out: &mut impl std::io::Write,
    ) -> std::io::Result<u64> {
        let mut place: std::collections::HashMap<NodeId, u32> =
            std::collections::HashMap::with_capacity(leaves.len() * 2);
        let mut path = Vec::new();
        let mut bytes = 0u64;
        for &leaf in leaves {
            // Walk up to the first node already written (or past the root), then write the path
            // root-first, so a parent always comes before its children.
            path.clear();
            let mut cur = leaf;
            loop {
                if place.contains_key(&cur) {
                    break;
                }
                path.push(cur);
                let p = self.arena[cur as usize].parent;
                if p == NO_PARENT {
                    break;
                }
                cur = p;
            }
            for &id in path.iter().rev() {
                let n = &self.arena[id as usize];
                let parent = if n.parent == NO_PARENT {
                    u32::MAX
                } else {
                    place[&n.parent]
                };
                let at = u32::try_from(place.len()).expect("forest outgrew u32");
                place.insert(id, at);
                let len = if n.chain == NO_CHAIN {
                    0
                } else {
                    self.chains.deltas(n.chain).count()
                };
                let mut head = [0u8; FOREST_HEAD];
                head[0] = u8::from(id == leaf);
                head[1..5].copy_from_slice(&parent.to_le_bytes());
                head[5..9].copy_from_slice(&n.col.to_le_bytes());
                head[9..17].copy_from_slice(&n.lo.to_le_bytes());
                head[17..25].copy_from_slice(&n.hi.to_le_bytes());
                head[25..33].copy_from_slice(&n.bound_key.to_le_bytes());
                head[33..37].copy_from_slice(&n.depth.to_le_bytes());
                head[37..41].copy_from_slice(&n.step.to_le_bytes());
                head[41..45]
                    .copy_from_slice(&u32::try_from(len).expect("chain outgrew u32").to_le_bytes());
                out.write_all(&head)?;
                if len > 0 {
                    for (c, lo, hi) in self.chains.deltas(n.chain) {
                        let c = u32::try_from(c).expect("column index outgrew u32");
                        out.write_all(&c.to_le_bytes())?;
                        out.write_all(&lo.to_le_bytes())?;
                        out.write_all(&hi.to_le_bytes())?;
                    }
                }
                bytes += (FOREST_HEAD + len * FOREST_ENTRY) as u64;
            }
        }
        Ok(bytes)
    }

    /// Store a forest [`write_forest`](Self::write_forest) wrote, and enqueue its open nodes whose
    /// bound is below `cutoff`; the others are pruned as they are read. Returns the open nodes
    /// enqueued and pruned. On `Err` the nodes read so far are stored and enqueued as usual, and
    /// the rest are lost; a chain the tree has no room for is such an error
    /// ([`starved`](Self::starved)).
    pub(crate) fn read_forest(
        &mut self,
        input: &mut impl std::io::Read,
        cutoff: f64,
    ) -> std::io::Result<(u64, u64)> {
        let mut ids: Vec<NodeId> = Vec::new();
        let mut inner: Vec<NodeId> = Vec::new();
        let mut chain: Vec<(usize, f64, f64)> = Vec::new();
        let (mut kept, mut pruned) = (0, 0);
        let result = (|| {
            let mut head = [0u8; FOREST_HEAD];
            loop {
                // The end of the forest falls between two nodes: a node cut short is an error.
                let first = loop {
                    match input.read(&mut head[..1]) {
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        r => break r?,
                    }
                };
                if first == 0 {
                    return Ok(());
                }
                input.read_exact(&mut head[1..])?;
                let u32_at =
                    |b: &[u8], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
                let f64_at =
                    |b: &[u8], i: usize| f64::from_le_bytes(b[i..i + 8].try_into().unwrap());
                let leaf = head[0] == 1;
                let parent = match u32_at(&head, 1) {
                    u32::MAX => None,
                    p => Some(*ids.get(p as usize).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "a forest node before its parent",
                        )
                    })?),
                };
                let step = f32::from_le_bytes(head[37..41].try_into().unwrap());
                let len = u32_at(&head, 41) as usize;
                let mut body = vec![0u8; len * FOREST_ENTRY];
                input.read_exact(&mut body)?;
                chain.clear();
                chain.extend(
                    body.chunks_exact(FOREST_ENTRY)
                        .map(|e| (u32_at(e, 0) as usize, f64_at(e, 4), f64_at(e, 12))),
                );
                let bound_key = f64_at(&head, 25);
                let id = self.store(
                    parent,
                    u32_at(&head, 5),
                    f64_at(&head, 9),
                    f64_at(&head, 17),
                    BranchStep {
                        up: step.is_sign_negative(),
                        frac_dist: step.abs(),
                    },
                    bound_key,
                    u32_at(&head, 33),
                    None,
                );
                let chained = chain.is_empty() || self.attach_chain(id, &chain);
                ids.push(id);
                if !leaf {
                    inner.push(id);
                } else if bound_key < cutoff {
                    self.enqueue(id);
                    kept += 1;
                } else {
                    self.close(id);
                    pruned += 1;
                }
                if !chained {
                    // Out of memory: this node is stored without its chain, the rest are not read.
                    return Err(std::io::ErrorKind::OutOfMemory.into());
                }
            }
        })();
        // The ancestors are closed: each lives while an open node below it does.
        for id in inner {
            self.close(id);
        }
        result.map(|()| (kept, pruned))
    }

    /// Take every open node but the `keep` most promising off the frontier and return them, best
    /// first. They stay stored: the caller reads them and [`close`](Self::close)s them.
    pub fn drain_worst(&mut self, keep: usize) -> Vec<NodeId> {
        if self.open.len() <= keep {
            return Vec::new();
        }
        let mut all = std::mem::take(&mut self.open).into_vec();
        // `OpenEntry` orders the most promising greatest (the heap is max-first).
        all.select_nth_unstable_by(keep, |a, b| b.cmp(a));
        let mut worst = all.split_off(keep);
        self.open = BinaryHeap::from(all);
        worst.sort_unstable_by(|a, b| b.cmp(a));
        worst.into_iter().map(|e| e.id).collect()
    }

    /// Record bound changes that hold below node `id` — its own propagated tightenings — as its
    /// chain: absolute `(col, lo, hi)` deltas that [`trail`](Self::trail) and
    /// [`effective_bounds`](Self::effective_bounds) read after the node's own delta, so the
    /// children stored under `id` read them too. The chain lives exactly as long as the node.
    /// `deltas` must not be empty, and a node takes one chain.
    ///
    /// Returns whether the chain was stored. When the store cannot grow to hold it, the node is
    /// left without a chain and the tree is [`starved`](Self::starved). The tightenings are
    /// deductions that hold below the node, so a subtree that does not read them is searched
    /// over a larger box and loses no point.
    pub fn attach_chain(&mut self, id: NodeId, deltas: &[(usize, f64, f64)]) -> bool {
        debug_assert!(!deltas.is_empty(), "an empty chain");
        debug_assert_eq!(self.arena[id as usize].chain, NO_CHAIN, "a second chain");
        match self.chains.store(deltas) {
            Ok(chain) => {
                self.arena[id as usize].chain = chain;
                true
            }
            Err(_) => {
                self.starved = true;
                false
            }
        }
    }

    /// Whether the chain store was refused room for a chain since the tree was made: the
    /// process is out of memory. The tree stays sound (the chain is left out), and its owner
    /// stops the search as at the memory limit.
    #[must_use]
    pub fn starved(&self) -> bool {
        self.starved
    }

    /// Compact the chain store once an eighth of it is garbage, where it otherwise waits for
    /// half: after nodes left the tree under memory pressure, so that the chains of the nodes
    /// that follow reuse their room and the store asks for no more.
    pub(crate) fn compact_chains(&mut self) {
        self.chains.compact_early();
    }

    /// Let the chain store take `stores` more chains and then refuse to grow, as it does when
    /// the system refuses it an allocation (test builds only).
    #[cfg(test)]
    pub(crate) fn refuse_chains_after(&mut self, stores: usize) {
        self.chains.refuse_after = Some(stores);
    }

    /// Pop the most promising open node (smallest bound, then oldest). `None` = frontier empty.
    pub fn pop_best(&mut self) -> Option<NodeId> {
        self.open.pop().map(|e| e.id)
    }

    /// The smallest bound key on the frontier (the open half of the global dual bound).
    #[must_use]
    pub fn best_open_bound(&self) -> Option<f64> {
        self.open.peek().map(|e| e.bound_key)
    }

    #[must_use]
    pub fn node(&self, id: NodeId) -> &Node {
        &self.arena[id as usize]
    }

    /// Rebuild `id`'s bound trail — the root→node list of absolute deltas `(col, lo, hi)` that
    /// [`crate::lp::WarmStart::bound_changes`] replays (in-order, later wins).
    #[must_use]
    pub fn trail(&self, id: NodeId) -> Vec<(usize, f64, f64)> {
        let mut out = Vec::with_capacity(self.arena[id as usize].depth as usize);
        self.trail_into(id, &mut out);
        out
    }

    /// [`trail`](Self::trail) into `out` (cleared first), reusing its capacity.
    pub fn trail_into(&self, id: NodeId, out: &mut Vec<(usize, f64, f64)>) {
        out.clear();
        let mut cur = id;
        loop {
            let n = &self.arena[cur as usize];
            // Collected leaf→root: the chain backwards, then the node's own delta before it.
            if n.chain != NO_CHAIN {
                out.extend(self.chains.deltas(n.chain).rev());
            }
            out.push((n.col as usize, n.lo, n.hi));
            if n.parent == NO_PARENT {
                break;
            }
            cur = n.parent;
        }
        out.reverse(); // ancestor walk collects leaf→root; reoptimize needs root→leaf
    }

    /// [`trail`](Self::trail), and the positions in it of the path's branching decisions, root
    /// first: the deltas [`branched_into`](Self::branched_into) reports. What a donated node
    /// carries, so the racer that adopts it reads the same path ([`adopt`](Self::adopt)).
    #[must_use]
    pub fn trail_and_branchings(&self, id: NodeId) -> (Vec<(usize, f64, f64)>, Vec<u32>) {
        let trail = self.trail(id);
        let mut marks = Vec::new();
        self.branchings_into(id, trail.len(), &mut marks);
        (trail, marks)
    }

    /// The positions of the path's branching decisions in node `id`'s trail of `len` entries
    /// ([`trail_into`](Self::trail_into)), root first, into `out`.
    pub fn branchings_into(&self, id: NodeId, len: usize, out: &mut Vec<u32>) {
        out.clear();
        let mut end = len;
        let mut cur = id;
        loop {
            let n = &self.arena[cur as usize];
            let entries = 1 + if n.chain == NO_CHAIN {
                0
            } else {
                self.chains.deltas(n.chain).count()
            };
            // The node's own delta comes first among its entries.
            let own = end - entries;
            if n.parent == NO_PARENT || n.depth > self.arena[n.parent as usize].depth {
                out.push(u32::try_from(own).expect("trail outgrew u32"));
            }
            end = own;
            if n.parent == NO_PARENT {
                break;
            }
            cur = n.parent;
        }
        out.reverse();
    }

    /// The columns branched on along the path to node `id`, root first, into `out` (cleared
    /// first): the deltas whose node is deeper than its parent, never a chain's tightenings
    /// ([`attach_chain`](Self::attach_chain)). A column branched on twice appears twice.
    pub fn branched_into(&self, id: NodeId, out: &mut Vec<u32>) {
        out.clear();
        let mut cur = id;
        loop {
            let n = &self.arena[cur as usize];
            if n.parent == NO_PARENT || n.depth > self.arena[n.parent as usize].depth {
                out.push(n.col);
            }
            if n.parent == NO_PARENT {
                break;
            }
            cur = n.parent;
        }
        out.reverse();
    }

    /// The effective bounds of `col` at node `id` (the deepest delta on that column along the
    /// trail, else the model's own bounds) — what branching tightens against.
    #[must_use]
    pub fn effective_bounds(
        &self,
        id: NodeId,
        col: usize,
        model_lo: f64,
        model_hi: f64,
    ) -> (f64, f64) {
        let mut cur = id;
        loop {
            let n = &self.arena[cur as usize];
            // The chain holds after the node's delta, and its last change to `col` wins.
            if n.chain != NO_CHAIN
                && let Some((_, lo, hi)) = self.chains.deltas(n.chain).rev().find(|d| d.0 == col)
            {
                return (lo, hi);
            }
            if n.col as usize == col {
                return (n.lo, n.hi);
            }
            if n.parent == NO_PARENT {
                return (model_lo, model_hi);
            }
            cur = n.parent;
        }
    }

    /// Bytes of address space the tree's containers would request if they took the next
    /// `stores` stored nodes and `entries` chain entries: what each full container grows by, a
    /// doubling while it is small and [`STEP_SHARE`] of itself once it is large ([`grown`]). `0`
    /// while each has that much room left.
    #[must_use]
    pub(crate) fn growth_bytes(&self, stores: usize, entries: usize) -> u64 {
        growth::<Node>(self.arena.len(), self.arena.capacity(), stores)
            + growth::<OpenEntry>(self.open.len(), self.open.capacity(), stores)
            + growth::<NodeId>(self.free.len(), self.free.capacity(), stores)
            + self.chains.growth_bytes(entries.min(stores), entries)
    }

    /// Live nodes that neither an open node nor `extra` (the plunge target) descends to — nodes
    /// the tree should have freed (test builds only).
    #[cfg(test)]
    pub(crate) fn unreachable_live(&self, extra: Option<NodeId>) -> usize {
        let freed: std::collections::HashSet<NodeId> = self.free.iter().copied().collect();
        let mut reached = vec![false; self.arena.len()];
        for start in self.open.iter().map(|e| e.id).chain(extra) {
            let mut cur = start;
            while !reached[cur as usize] {
                reached[cur as usize] = true;
                let p = self.arena[cur as usize].parent;
                if p == NO_PARENT {
                    break;
                }
                cur = p;
            }
        }
        (0..self.arena.len())
            .filter(|&i| !reached[i] && !freed.contains(&NodeId::try_from(i).unwrap()))
            .count()
    }

    /// Nodes currently stored: open, in flight, or an ancestor of one (test builds only).
    #[cfg(test)]
    pub(crate) fn live_nodes(&self) -> usize {
        self.arena.len() - self.free.len()
    }

    /// Arena nodes still holding a warm-start basis, and how many distinct basis allocations
    /// they share — the node-memory invariant's test readout (compiled into test builds only).
    #[cfg(test)]
    pub(crate) fn bases_held(&self) -> (usize, usize) {
        let held: Vec<&Arc<PackedBasis>> =
            self.arena.iter().filter_map(|n| n.basis.as_ref()).collect();
        let mut ptrs: Vec<*const PackedBasis> = held.iter().map(|b| Arc::as_ptr(b)).collect();
        ptrs.sort_unstable();
        ptrs.dedup();
        (held.len(), ptrs.len())
    }

    /// [`memory`](Self::memory) recounted by a walk of the arena: every live node, the chain
    /// nodes among them, and each distinct statement they hold once (test builds only).
    #[cfg(test)]
    pub(crate) fn walked_memory(&self) -> TreeMemory {
        let freed: std::collections::HashSet<NodeId> = self.free.iter().copied().collect();
        let live: Vec<&Node> = (0..self.arena.len())
            .filter(|&i| !freed.contains(&NodeId::try_from(i).unwrap()))
            .map(|i| &self.arena[i])
            .collect();
        let mut seen: Vec<*const PackedBasis> = Vec::new();
        let mut basis_bytes = 0;
        for b in live.iter().filter_map(|n| n.basis.as_ref()) {
            if !seen.contains(&Arc::as_ptr(b)) {
                seen.push(Arc::as_ptr(b));
                basis_bytes += b.bytes();
            }
        }
        let nodes = live.len();
        let chains: Vec<u32> = live
            .iter()
            .map(|n| n.chain)
            .filter(|&c| c != NO_CHAIN)
            .collect();
        let entries: usize = chains.iter().map(|&c| self.chains.deltas(c).count()).sum();
        let chain_bytes =
            entries * (size_of::<u32>() + 2 * size_of::<f64>()) + chains.len() * size_of::<Span>();
        TreeMemory {
            nodes: nodes as u64,
            chain_entries: entries as u64,
            open: self.open.len() as u64,
            basis_bytes,
            bytes: (nodes * size_of::<Node>()
                + self.open.len() * size_of::<OpenEntry>()
                + chain_bytes) as u64
                + basis_bytes,
            reserved_bytes: self.memory().reserved_bytes,
        }
    }

    /// Open nodes currently on the frontier (the reporter's queue-depth readout; the plunge
    /// target lives outside the heap and is not counted).
    #[must_use]
    pub fn open_len(&self) -> usize {
        self.open.len()
    }
}

impl Default for Tree {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf_basis() -> Basis {
        Some(Arc::new(PackedBasis::pack(&[BasisStatus::Basic])))
    }

    #[test]
    fn a_packed_basis_round_trips_every_status() {
        let statuses = [
            BasisStatus::NonbasicUpper,
            BasisStatus::Basic,
            BasisStatus::NonbasicFree,
            BasisStatus::NonbasicLower,
            BasisStatus::Basic,
            BasisStatus::NonbasicFree,
            BasisStatus::NonbasicUpper,
        ];
        let packed = PackedBasis::pack(&statuses);
        assert_eq!(
            (packed.len(), packed.bits.len()),
            (7, 2),
            "two bits per status"
        );
        let mut out = vec![BasisStatus::Basic; 99];
        packed.unpack_into(&mut out);
        assert_eq!(out, statuses);
    }

    #[test]
    fn best_bound_pops_smallest_then_oldest() {
        let mut t = Tree::new();
        let a = t.push(
            None,
            0,
            0.0,
            1.0,
            BranchStep::default(),
            5.0,
            1,
            leaf_basis(),
        );
        let b = t.push(
            None,
            1,
            0.0,
            1.0,
            BranchStep::default(),
            3.0,
            1,
            leaf_basis(),
        );
        let c = t.push(
            None,
            2,
            0.0,
            1.0,
            BranchStep::default(),
            3.0,
            1,
            leaf_basis(),
        );
        assert_eq!(t.pop_best(), Some(b), "smallest bound first");
        assert_eq!(t.pop_best(), Some(c), "tie broken by oldest id");
        assert_eq!(t.pop_best(), Some(a));
        assert_eq!(t.pop_best(), None);
    }

    #[test]
    fn adopted_node_reads_like_the_donor_node() {
        // Donor: a three-deep path with col 7 branched twice.
        let mut donor = Tree::new();
        let a = donor.push(
            None,
            7,
            0.0,
            3.0,
            BranchStep::default(),
            1.0,
            1,
            leaf_basis(),
        );
        let b = donor.push(
            Some(a),
            2,
            1.0,
            1.0,
            BranchStep::default(),
            1.5,
            2,
            leaf_basis(),
        );
        let step = BranchStep {
            up: true,
            frac_dist: 0.25,
        };
        let c = donor.push(Some(b), 7, 0.0, 1.0, step, 2.0, 3, leaf_basis());
        let (trail, branchings) = donor.trail_and_branchings(c);
        assert_eq!(branchings, [0, 1, 2]);
        let basis = donor.take_basis(c);
        assert!(donor.node(c).basis.is_none(), "the basis left the donor");

        let mut t = Tree::new();
        t.push(
            None,
            9,
            0.0,
            0.0,
            BranchStep::default(),
            0.5,
            1,
            leaf_basis(),
        );
        let id = t.adopt(&trail, &branchings, step, 2.0, 3, basis);
        assert_eq!(t.trail(id), trail);
        let (mut theirs, mut ours) = (Vec::new(), Vec::new());
        donor.branched_into(c, &mut theirs);
        t.branched_into(id, &mut ours);
        assert_eq!(
            ours, theirs,
            "the adopted path reports the donor's branchings"
        );
        assert_eq!(ours, [7, 2, 7]);
        assert_eq!(t.effective_bounds(id, 7, -9.0, 9.0), (0.0, 1.0));
        assert_eq!(t.effective_bounds(id, 2, -9.0, 9.0), (1.0, 1.0));
        assert_eq!(
            t.effective_bounds(id, 9, -9.0, 9.0),
            (-9.0, 9.0),
            "not the other root"
        );
        let n = t.node(id);
        assert_eq!(
            (n.col, n.depth, n.bound_key, n.step().up),
            (7, 3, 2.0, true)
        );
        assert_eq!(n.basis.as_ref().map(|b| b.len()), Some(1));
        assert_eq!(t.open_len(), 1, "adopting does not enqueue");
    }

    #[test]
    fn closing_frees_a_dead_path_and_reuse_keeps_the_store_order() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        // root child `a` with two children `b` (open) and `c` (plunged, then closed).
        let a = t.store(None, 0, 0.0, 1.0, s, 1.0, 1, leaf_basis());
        let b = t.push(Some(a), 1, 0.0, 0.0, s, 2.0, 2, leaf_basis());
        let c = t.store(Some(a), 1, 1.0, 1.0, s, 2.0, 2, leaf_basis());
        t.close(a); // solved and branched: alive only as the ancestor of b and c
        assert_eq!(t.live_nodes(), 3);
        t.close(c); // c solved, no children: freed; a still has b
        assert_eq!(t.live_nodes(), 2);
        assert_eq!(t.pop_best(), Some(b));
        t.close(b); // the last child: b and then a are freed
        assert_eq!(t.live_nodes(), 0);

        // Reused slots come back in the reverse of their ids here (freed 0, 1, 2; reused 2, 1,
        // 0), so a tie broken by slot id would pop the youngest node first.
        let mut t = Tree::new();
        let p: Vec<NodeId> = (0..3)
            .map(|c| t.store(None, c, 0.0, 1.0, s, 1.0, 1, leaf_basis()))
            .collect();
        for &id in &p {
            t.close(id);
        }
        let x = t.push(None, 2, 0.0, 1.0, s, 5.0, 1, leaf_basis());
        let y = t.push(None, 3, 0.0, 1.0, s, 5.0, 1, leaf_basis());
        let z = t.push(None, 4, 0.0, 1.0, s, 5.0, 1, leaf_basis());
        assert_eq!(t.arena.len(), 3, "the three freed slots were reused");
        assert!(x > z, "slot ids run against the store order");
        assert_eq!(
            t.pop_best(),
            Some(x),
            "tie broken by store order, not slot id"
        );
        assert_eq!(t.pop_best(), Some(y));
        assert_eq!(t.pop_best(), Some(z));
    }

    #[test]
    fn growth_bytes_asks_for_a_container_only_when_it_can_grow_before_the_next_check() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        while t.arena.is_empty() || t.arena.len() < t.arena.capacity() {
            t.push(None, 0, 0.0, 1.0, s, 1.0, 1, None);
        }
        // A full arena doubles on the next store: one request of its whole new size.
        let full = (t.arena.capacity() * size_of::<Node>()) as u64;
        assert!(t.growth_bytes(1, 0) >= full);

        while let Some(id) = t.pop_best() {
            t.close(id);
        }
        let room = [
            t.arena.capacity() - t.arena.len(),
            t.open.capacity() - t.open.len(),
            t.free.capacity() - t.free.len(),
        ]
        .into_iter()
        .min()
        .unwrap();
        assert_eq!(t.growth_bytes(room, 0), 0, "room for {room} more stores");
        assert!(t.growth_bytes(room + 1, 0) > 0);
    }

    #[test]
    fn a_small_container_doubles_and_a_large_one_grows_by_an_eighth() {
        // Room left: nothing grows.
        assert_eq!(grown(5, 10, 5, 8), 10);
        // Small: doubled, at least four, and at least what is needed.
        assert_eq!(grown(0, 0, 1, 8), 4);
        assert_eq!(grown(10, 10, 1, 8), 20);
        assert_eq!(grown(10, 10, 100, 8), 110);
        // Large (a buffer of STEP_FROM_BYTES or more): an eighth, and at least what is needed.
        let large = STEP_FROM_BYTES / 8;
        assert_eq!(grown(large, large, 1, 8), large + large / STEP_SHARE);
        assert_eq!(grown(large, large, large, 8), 2 * large);
        // One element under the size stays small.
        assert_eq!(grown(large - 1, large - 1, 1, 8), 2 * (large - 1));
        // What the reading is asked for is what the buffer grows by.
        assert_eq!(growth::<u64>(5, 10, 5), 0);
        assert_eq!(growth::<u64>(10, 10, 1), 80);
        assert_eq!(
            growth::<u64>(large, large, 1),
            (large / STEP_SHARE * 8) as u64
        );
    }

    #[test]
    fn a_large_chain_store_asks_for_an_eighth_more_and_never_for_as_much_again() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        let chain: Vec<(usize, f64, f64)> = (0..1_000).map(|c| (c, 0.0, 1.0)).collect();
        // Chains until the bounds' arrays are large and full.
        let mut ids = Vec::new();
        while t.chains.lo.capacity() * size_of::<f64>() < STEP_FROM_BYTES
            || t.chains.lo.capacity() - t.chains.lo.len() >= chain.len()
        {
            let id = t.push(None, 0, 0.0, 1.0, s, 1.0, 1, None);
            t.attach_chain(id, &chain);
            ids.push(id);
        }
        let reserved = |t: &Tree| {
            t.chains.cols.capacity() * size_of::<u32>()
                + (t.chains.lo.capacity() + t.chains.hi.capacity()) * size_of::<f64>()
        };
        let (before, bytes_before) = (t.chains.lo.capacity(), reserved(&t));
        let asked = t.growth_bytes(0, chain.len());
        let id = t.push(None, 0, 0.0, 1.0, s, 1.0, 1, None);
        t.attach_chain(id, &chain);
        let after = t.chains.lo.capacity();
        // It grew, by an eighth and not by as much again.
        assert!(after > before, "the store had room for the chain");
        assert!(
            after <= before + before / STEP_SHARE + chain.len(),
            "{before} entries grew to {after}"
        );
        // And the reading was asked for exactly what the arrays then requested.
        assert_eq!(asked, (reserved(&t) - bytes_before) as u64);
        // Every chain still reads back.
        assert_eq!(t.trail(ids[0]).len(), 1 + chain.len());
    }

    /// A forest read into a tree with no room for a chain: the read ends in an error, the tree
    /// is starved, and what it stored is stored soundly.
    #[test]
    fn a_forest_read_without_room_for_a_chain_is_an_error_and_starves_the_tree() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        let a = t.store(None, 7, 0.0, 3.0, s, 0.0, 1, None);
        assert!(t.attach_chain(a, &[(1, 0.0, 0.0), (2, 1.0, 1.0)]));
        t.push(Some(a), 8, 0.0, 0.0, s, 1.0, 2, None);
        t.push(Some(a), 8, 1.0, 1.0, s, 2.0, 2, None);
        t.close(a);
        let leaves = t.drain_worst(0);
        let mut bytes = Vec::new();
        t.write_forest(&leaves, &mut bytes).unwrap();

        let mut back = Tree::new();
        back.refuse_chains_after(0);
        let e = back
            .read_forest(&mut bytes.as_slice(), f64::INFINITY)
            .unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::OutOfMemory);
        assert!(back.starved());
        while let Some(id) = back.pop_best() {
            back.close(id);
        }
        assert_eq!(back.memory().nodes, 0, "what was read is stored soundly");
    }

    #[test]
    fn a_chain_the_store_cannot_hold_is_left_out_and_the_node_reads_without_it() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        let a = t.push(None, 7, 0.0, 3.0, s, 1.0, 1, None);
        let b = t.push(None, 8, 0.0, 3.0, s, 1.0, 1, None);
        t.refuse_chains_after(1);
        assert!(t.attach_chain(a, &[(1, 0.0, 0.0), (2, 1.0, 1.0)]));
        assert!(!t.starved());
        let held = t.memory();
        // The refused chain changes nothing but the flag: the node keeps its own delta alone.
        assert!(!t.attach_chain(b, &[(3, 0.0, 0.0)]));
        assert!(t.starved());
        assert_eq!(t.memory(), held);
        assert_eq!(t.trail(b), [(8, 0.0, 3.0)]);
        assert_eq!(t.trail(a), [(7, 0.0, 3.0), (1, 0.0, 0.0), (2, 1.0, 1.0)]);
        // A step the system refuses falls back to what is needed, and an impossible request is
        // an error, not an abort.
        let mut v: Vec<u64> = Vec::new();
        assert!(try_make_room(&mut v, usize::MAX / 4).is_err());
        assert_eq!(v.capacity(), 0);
        assert!(try_make_room(&mut v, 3).is_ok());
        assert!(v.capacity() >= 3);
    }

    #[test]
    fn the_chain_store_compacts_early_when_asked() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        let chain: Vec<(usize, f64, f64)> = (0..1_000).map(|c| (c, 0.0, 1.0)).collect();
        let ids: Vec<NodeId> = (0..40)
            .map(|_| {
                let id = t.push(None, 0, 0.0, 1.0, s, 1.0, 1, None);
                t.attach_chain(id, &chain);
                id
            })
            .collect();
        // Ten of forty chains freed: a quarter is garbage, under the half the store compacts
        // at on its own.
        for &id in &ids[..10] {
            let popped = t.pop_best().expect("an open node");
            assert_eq!(
                popped, id,
                "the frontier pops in store order among equal bounds"
            );
            t.close(id);
        }
        assert_eq!(t.chains.cols.len(), 40_000, "the garbage is still held");
        assert_eq!(t.chains.live, 30_000);
        // Asked to, it compacts from an eighth of garbage on.
        t.compact_chains();
        assert_eq!(t.chains.cols.len(), 30_000);
        assert_eq!(t.trail(ids[39]).len(), 1 + chain.len());
        // Under an eighth it does not.
        for _ in 0..3 {
            let id = t.pop_best().expect("an open node");
            t.close(id);
        }
        t.compact_chains();
        assert_eq!(
            t.chains.cols.len(),
            30_000,
            "3,000 of 27,000 live is under an eighth"
        );
    }

    #[test]
    fn trail_is_root_first_and_later_wins_on_recurring_col() {
        let mut t = Tree::new();
        // Branch col 7 twice down a path: the trail must list the shallower delta first so the
        // deeper (tighter) one wins under reoptimize's in-order replay.
        let top = t.push(
            None,
            7,
            0.0,
            3.0,
            BranchStep::default(),
            1.0,
            1,
            leaf_basis(),
        );
        let mid = t.push(
            Some(top),
            2,
            1.0,
            1.0,
            BranchStep::default(),
            1.5,
            2,
            leaf_basis(),
        );
        let leaf = t.push(
            Some(mid),
            7,
            0.0,
            1.0,
            BranchStep::default(),
            2.0,
            3,
            leaf_basis(),
        );
        assert_eq!(
            t.trail(leaf),
            vec![(7, 0.0, 3.0), (2, 1.0, 1.0), (7, 0.0, 1.0)]
        );
        assert_eq!(t.effective_bounds(leaf, 7, -9.0, 9.0), (0.0, 1.0));
        assert_eq!(t.effective_bounds(leaf, 2, -9.0, 9.0), (1.0, 1.0));
        assert_eq!(
            t.effective_bounds(leaf, 4, -9.0, 9.0),
            (-9.0, 9.0),
            "untouched col falls back to model bounds"
        );
    }

    #[test]
    fn a_chain_of_tightenings_reaches_the_children_and_lives_as_long_as_they_do() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        let a = t.store(None, 0, 0.0, 1.0, s, 1.0, 1, leaf_basis());
        // a's propagation tightened col 3 to [2, 5] and col 4 to [0, 0].
        let deltas = [(3, 2.0, 5.0), (4, 0.0, 0.0)];
        t.attach_chain(a, &deltas);
        let down = t.push(Some(a), 3, 2.0, 3.0, s, 2.0, 2, leaf_basis());
        let up = t.store(Some(a), 3, 4.0, 5.0, s, 2.0, 2, leaf_basis());
        t.close(a);
        assert_eq!(
            t.trail(up),
            vec![(0, 0.0, 1.0), (3, 2.0, 5.0), (4, 0.0, 0.0), (3, 4.0, 5.0)]
        );
        assert_eq!(t.effective_bounds(up, 4, 0.0, 1.0), (0.0, 0.0));
        assert_eq!(
            t.effective_bounds(a, 3, 0.0, 9.0),
            (2.0, 5.0),
            "the chain wins"
        );
        assert_eq!(
            t.effective_bounds(a, 0, -9.0, 9.0),
            (0.0, 1.0),
            "a's own delta"
        );
        let mut branched = Vec::new();
        t.branched_into(up, &mut branched);
        assert_eq!(branched, [0, 3], "a chain is never a branching");
        assert_eq!(t.open_len(), 1);
        assert_eq!(
            t.live_nodes(),
            3,
            "a and both children: the chain is no node"
        );
        assert_eq!(t.memory().chain_entries, 2);
        t.close(up);
        assert_eq!(t.live_nodes(), 2);
        assert_eq!(t.pop_best(), Some(down));
        t.close(down);
        assert_eq!(t.live_nodes(), 0, "the last child frees a");
        assert_eq!(t.memory().chain_entries, 0, "and a's chain");

        // A chain no child was stored under is freed with its node.
        let b = t.store(None, 0, 0.0, 1.0, s, 1.0, 1, leaf_basis());
        t.attach_chain(b, &deltas);
        assert_eq!(t.memory().chain_entries, 2);
        t.close(b);
        assert_eq!(t.live_nodes(), 0);
        assert_eq!(t.memory().chain_entries, 0);
    }

    #[test]
    fn a_column_tightened_twice_reads_its_deepest_bound() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        let a = t.store(None, 5, 0.0, 9.0, s, 1.0, 1, None);
        t.attach_chain(a, &[(5, 1.0, 9.0), (6, 0.0, 4.0), (5, 2.0, 8.0)]);
        let b = t.store(Some(a), 6, 0.0, 3.0, s, 1.0, 2, None);
        t.attach_chain(b, &[(5, 3.0, 8.0)]);
        let c = t.store(Some(b), 7, 1.0, 1.0, s, 1.0, 3, None);
        assert_eq!(
            t.effective_bounds(c, 5, -9.0, 99.0),
            (3.0, 8.0),
            "b's chain"
        );
        assert_eq!(
            t.effective_bounds(a, 5, -9.0, 99.0),
            (2.0, 8.0),
            "a chain's last"
        );
        assert_eq!(
            t.effective_bounds(c, 6, -9.0, 99.0),
            (0.0, 3.0),
            "b's own delta"
        );
        // Replayed in order, later wins: the trail ends at the same bounds.
        let trail = t.trail(c);
        assert_eq!(
            trail,
            [
                (5, 0.0, 9.0),
                (5, 1.0, 9.0),
                (6, 0.0, 4.0),
                (5, 2.0, 8.0),
                (6, 0.0, 3.0),
                (5, 3.0, 8.0),
                (7, 1.0, 1.0),
            ]
        );
        // An adopted copy reads the same.
        let mut u = Tree::new();
        let (same, branchings) = t.trail_and_branchings(c);
        assert_eq!(same, trail);
        let id = u.adopt(&trail, &branchings, s, 1.0, 3, None);
        assert_eq!(u.trail(id), trail);
        // The chains' tightenings are no branchings, in the donor or in the copy.
        let (mut theirs, mut ours) = (Vec::new(), Vec::new());
        t.branched_into(c, &mut theirs);
        u.branched_into(id, &mut ours);
        assert_eq!(ours, theirs);
        for col in 5..8 {
            assert_eq!(
                u.effective_bounds(id, col, -9.0, 99.0),
                t.effective_bounds(c, col, -9.0, 99.0)
            );
        }
    }

    #[test]
    fn the_chain_store_compacts_and_every_live_chain_reads_the_same() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        let delta = |i: usize, k: usize| (i % 97, k as f64, (i + k) as f64);
        // Many nodes with chains of varying length; close most, keeping every fifth open.
        let mut kept = Vec::new();
        for i in 0..3000 {
            let id = t.push(None, 0, 0.0, 1.0, s, i as f64, 1, None);
            let len = 1 + i % 7;
            let deltas: Vec<_> = (0..len).map(|k| delta(i, k)).collect();
            t.attach_chain(id, &deltas);
            if i % 5 == 0 {
                kept.push((id, deltas));
            }
        }
        let before = t.chains.cols.len();
        while let Some(id) = t.pop_best() {
            if !kept.iter().any(|&(k, _)| k == id) {
                t.close(id);
            }
        }
        assert!(t.chains.cols.len() < before, "the store compacted");
        assert!(t.chains.cols.len() <= 2 * t.chains.live + ChainStore::COMPACT_MIN);
        for (id, deltas) in &kept {
            let trail = t.trail(*id);
            assert_eq!(&trail[1..], deltas.as_slice(), "chain of node {id}");
        }
        assert_eq!(t.memory(), t.walked_memory());
        // Freed spans and entries are reused by new chains.
        let id = t.store(None, 1, 0.0, 1.0, s, 0.0, 1, None);
        t.attach_chain(id, &[(4, 1.0, 2.0)]);
        assert_eq!(t.trail(id), [(1, 0.0, 1.0), (4, 1.0, 2.0)]);
        assert_eq!(t.memory(), t.walked_memory());
    }

    #[test]
    fn a_node_keeps_its_branch_step_packed() {
        let mut t = Tree::new();
        for (up, frac_dist) in [(true, 0.25), (false, 0.75), (true, 0.0), (false, 0.0)] {
            let id = t.store(
                None,
                0,
                0.0,
                1.0,
                BranchStep { up, frac_dist },
                0.0,
                1,
                None,
            );
            let step = t.node(id).step();
            assert_eq!((step.up, step.frac_dist), (up, frac_dist));
        }
        assert_eq!(
            size_of::<Node>(),
            56,
            "the step and the chain fit the old step's bytes"
        );
    }

    /// Two racers' trees hold one statement (a donated node carries its parent's basis): each
    /// tree counts it once and releases it when its own last node lets it go, whichever tree
    /// goes first. Before the count was the tree's own, the shared count reached zero in the
    /// tree that released last and that tree subtracted bytes it had never added.
    #[test]
    fn a_basis_held_by_two_trees_is_released_by_each_without_underflow() {
        let s = BranchStep::default();
        let shared: Basis = Some(Arc::new(PackedBasis::pack(&[BasisStatus::Basic; 64])));
        let bytes = shared.as_ref().unwrap().bytes();
        let mut a = Tree::new();
        let mut b = Tree::new();
        let in_a = a.store(None, 0, 0.0, 1.0, s, 1.0, 1, shared.clone());
        let in_b = b.store(None, 0, 0.0, 1.0, s, 1.0, 1, shared.clone());
        let b2 = b.store(None, 1, 0.0, 1.0, s, 1.0, 1, shared);
        assert_eq!(
            (a.memory().basis_bytes, b.memory().basis_bytes),
            (bytes, bytes)
        );
        // A lets go first: its count returns to zero, B's stands.
        drop(a.take_basis(in_a));
        assert_eq!((a.memory().basis_bytes, b.memory().basis_bytes), (0, bytes));
        // B's first node lets go: B still holds it through its second.
        drop(b.take_basis(in_b));
        assert_eq!(b.memory().basis_bytes, bytes);
        drop(b.take_basis(b2));
        assert_eq!(b.memory().basis_bytes, 0);
        assert_eq!(a.memory(), a.walked_memory());
        assert_eq!(b.memory(), b.walked_memory());
    }

    #[test]
    fn memory_counts_live_nodes_chains_and_each_shared_basis_once() {
        let mut t = Tree::new();
        let s = BranchStep::default();
        let basis = |n: usize| Some(Arc::new(PackedBasis::pack(&vec![BasisStatus::Basic; n])));
        let a = t.store(None, 0, 0.0, 1.0, s, 1.0, 1, basis(40));
        let a_basis = t.take_basis(a);
        assert_eq!(t.memory().basis_bytes, 0, "a taken basis leaves the count");
        drop(a_basis);
        // a's two tightenings, then two children sharing one basis.
        t.attach_chain(a, &[(3, 2.0, 5.0), (4, 0.0, 0.0)]);
        let shared = basis(100);
        let down = t.push(Some(a), 3, 2.0, 3.0, s, 2.0, 2, shared.clone());
        let up = t.push(Some(a), 3, 4.0, 5.0, s, 2.0, 2, shared);
        t.close(a);
        let m = t.memory();
        assert_eq!(m, t.walked_memory());
        assert_eq!((m.nodes, m.chain_entries, m.open), (3, 2, 2));
        let one = t.node(down).basis.as_ref().unwrap().bytes();
        assert_eq!(m.basis_bytes, one, "two siblings, one statement");
        assert!(m.reserved_bytes >= m.bytes);

        // One sibling's basis taken: the other still holds it.
        let first = t.pop_best().unwrap();
        assert_eq!(first, down);
        let held = t.take_basis(first);
        assert_eq!(t.memory().basis_bytes, one);
        drop(held);
        t.close(down);
        assert_eq!(t.memory(), t.walked_memory());
        // The last child closed: its basis, the chain and a are gone.
        let up_id = t.pop_best().unwrap();
        assert_eq!(up_id, up);
        t.close(up_id);
        let m = t.memory();
        assert_eq!(
            (m.nodes, m.chain_entries, m.open, m.basis_bytes),
            (0, 0, 0, 0)
        );
        assert_eq!(m, t.walked_memory());

        // A donated basis counts in the tree that adopts it.
        let donated = basis(8);
        let bytes = donated.as_ref().unwrap().bytes();
        let id = t.adopt(&[(1, 0.0, 1.0), (2, 1.0, 1.0)], &[0, 1], s, 3.0, 2, donated);
        assert_eq!(t.memory().basis_bytes, bytes);
        t.close(id);
        assert_eq!(
            t.memory(),
            TreeMemory {
                reserved_bytes: t.memory().reserved_bytes,
                ..TreeMemory::default()
            }
        );
    }
}
