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
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;

/// Node id into the arena. u32 — 4 G nodes outlives any single-racer run we care to wait for.
pub type NodeId = u32;

/// Sentinel parent for the two root children (their trail is just their own delta).
const NO_PARENT: NodeId = NodeId::MAX;

/// The bit of [`Node`]'s reference count that marks a chain node ([`Tree::store_chain`]).
const CHAIN: u32 = 1 << 31;

/// A basis statement packed at two bits per variable — [`BasisStatus`] has four values — so an
/// open node's warm start costs `(n + m) / 4` bytes instead of `n + m`.
#[derive(Debug)]
pub struct PackedBasis {
    len: u32,
    bits: Box<[u8]>,
}

impl PackedBasis {
    #[must_use]
    pub fn pack(statuses: &[BasisStatus]) -> Self {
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
            bits,
        }
    }

    /// Bytes the statement takes behind its `Arc`: the shared counts, the struct, and the packed
    /// statuses.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (2 * size_of::<usize>() + size_of::<Self>() + self.bits.len()) as u64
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
#[derive(Debug, Clone, Copy, Default)]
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
    /// The branch signal for pseudocost learning.
    pub step: BranchStep,
    /// Parent's LP objective in key space — a valid lower bound on everything below this node.
    pub bound_key: f64,
    pub depth: u32,
    /// Live references: one while the node itself is open or in flight, plus one per stored child
    /// not yet released. At zero the slot is freed and reused ([`Tree::close`]). The top bit
    /// ([`CHAIN`]) marks a node recording its parent's own tightenings, and is not a reference.
    refs: u32,
    /// The parent's per-variable basis statement (`Solution::var_status`), packed — the warm
    /// start, shared by the siblings of one branching, and taken out when the node is picked up
    /// ([`Tree::take_basis`]), so a solved or pruned node holds none: memory follows the open
    /// frontier, not every node ever created.
    pub basis: Basis,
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
    /// Live nodes recording a parent's own tightenings ([`Tree::store_chain`]).
    chain_live: usize,
    /// Bytes of the distinct warm-start statements the arena holds.
    basis_bytes: u64,
    /// How many of this tree's arena nodes hold each basis statement it counts, by the
    /// statement's address: a statement is counted once, when the first node of this tree stores
    /// it, and released when the last lets it go. The count is the tree's own: one statement can
    /// be held by nodes of several racers' trees (a donated node carries its basis), and each
    /// tree counts and releases what its own nodes hold.
    held: HashMap<usize, u32>,
}

/// What a [`Tree`] holds, in counts and bytes ([`Tree::memory`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TreeMemory {
    /// Live arena nodes: open, in flight, or an ancestor of one; chain nodes included.
    pub nodes: u64,
    /// Of those, the nodes recording a parent's own tightenings.
    pub chain_nodes: u64,
    /// Open nodes on the frontier.
    pub open: u64,
    /// Bytes of the distinct warm-start statements the arena holds.
    pub basis_bytes: u64,
    /// Bytes of the live nodes, the open entries and the statements: what the tree holds.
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
            chain_nodes: self.chain_nodes.max(other.chain_nodes),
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
            chain_nodes: self.chain_nodes + other.chain_nodes,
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
            chain_live: 0,
            basis_bytes: 0,
            held: HashMap::new(),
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
        let held = nodes * size_of::<Node>() + self.open.len() * size_of::<OpenEntry>();
        let reserved = self.arena.capacity() * size_of::<Node>()
            + self.open.capacity() * size_of::<OpenEntry>()
            + self.free.capacity() * size_of::<NodeId>();
        TreeMemory {
            nodes: nodes as u64,
            chain_nodes: self.chain_live as u64,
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
            step,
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
                self.arena.push(node);
                id
            }
        }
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
        self.open.push(OpenEntry { bound_key, seq, id });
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
            debug_assert!(n.refs & !CHAIN > 0, "closing a freed node");
            n.refs -= 1;
            if n.refs & !CHAIN > 0 {
                return;
            }
            let parent = n.parent;
            let chain = n.refs & CHAIN != 0;
            n.refs = 0;
            let basis = n.basis.take();
            self.release(&basis);
            self.chain_live -= usize::from(chain);
            self.free.push(cur);
            if parent == NO_PARENT {
                return;
            }
            cur = parent;
        }
    }

    /// Store a node donated from another racer's tree WITHOUT enqueuing it: `trail` is its
    /// root-to-node list of absolute bound changes (the donor's [`Tree::trail`]), and every entry
    /// but the last becomes a closed ancestor, so [`Tree::trail`] and [`Tree::effective_bounds`]
    /// read the node exactly as the donor did. Returns the node's id.
    #[allow(clippy::too_many_arguments)]
    pub fn adopt(
        &mut self,
        trail: &[(usize, f64, f64)],
        step: BranchStep,
        bound_key: f64,
        depth: u32,
        basis: Basis,
    ) -> NodeId {
        let (&(col, lo, hi), ancestors) = trail.split_last().expect("a donated node has a trail");
        let col32 = |c: usize| u32::try_from(c).expect("column index outgrew u32");
        let mut parent = None;
        let mut chain = Vec::with_capacity(ancestors.len());
        for (d, &(c, l, h)) in ancestors.iter().enumerate() {
            let d = u32::try_from(d + 1).expect("depth outgrew u32");
            let a = self.store(
                parent,
                col32(c),
                l,
                h,
                BranchStep::default(),
                bound_key,
                d,
                None,
            );
            chain.push(a);
            parent = Some(a);
        }
        let id = self.store(parent, col32(col), lo, hi, step, bound_key, depth, basis);
        // The rebuilt ancestors are closed: each lives only while a descendant does.
        for a in chain {
            self.close(a);
        }
        id
    }

    /// Record bound changes that hold below `parent` — its own propagated tightenings — as a
    /// chain of closed nodes under it, one absolute `(col, lo, hi)` delta each, and return the
    /// chain's last node: the parent to store `parent`'s children under, so their
    /// [`trail`](Self::trail) and [`effective_bounds`](Self::effective_bounds) read the
    /// tightenings. The chain nodes carry `parent`'s bound and depth and are never enqueued.
    /// Call [`close_chain`](Self::close_chain) once the children are stored: from then on the
    /// chain lives exactly as long as a descendant does. `deltas` must not be empty.
    pub fn store_chain(
        &mut self,
        parent: NodeId,
        deltas: &[(usize, f64, f64)],
        bound_key: f64,
        depth: u32,
    ) -> NodeId {
        debug_assert!(!deltas.is_empty(), "an empty chain");
        let mut last = parent;
        for &(c, lo, hi) in deltas {
            let col = u32::try_from(c).expect("column index outgrew u32");
            last = self.store(
                Some(last),
                col,
                lo,
                hi,
                BranchStep::default(),
                bound_key,
                depth,
                None,
            );
            self.arena[last as usize].refs |= CHAIN;
        }
        self.chain_live += deltas.len();
        last
    }

    /// Drop the chain's own references, `len` nodes up from `last` (as returned by
    /// [`store_chain`](Self::store_chain)): each chain node then lives while a node below it
    /// does, and a chain no child was stored under is freed here.
    pub fn close_chain(&mut self, last: NodeId, len: usize) {
        let mut cur = last;
        for _ in 0..len {
            let parent = self.arena[cur as usize].parent;
            self.close(cur);
            cur = parent;
        }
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
            out.push((n.col as usize, n.lo, n.hi));
            if n.parent == NO_PARENT {
                break;
            }
            cur = n.parent;
        }
        out.reverse(); // ancestor walk collects leaf→root; reoptimize needs root→leaf
    }

    /// The columns branched on along the path to node `id`, root first, into `out` (cleared
    /// first): the deltas whose node is deeper than its parent, so a chain of the parent's own
    /// tightenings ([`store_chain`](Self::store_chain), stored at the parent's depth) is left
    /// out. A column branched on twice appears twice.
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
            if n.col as usize == col {
                return (n.lo, n.hi);
            }
            if n.parent == NO_PARENT {
                return (model_lo, model_hi);
            }
            cur = n.parent;
        }
    }

    /// Bytes of address space the tree's containers would request at once if they grew within
    /// the next `stores` stored nodes: a full container asks for its whole doubled size in one
    /// allocation. `0` while each has that much room left.
    #[must_use]
    pub(crate) fn growth_bytes(&self, stores: usize) -> u64 {
        fn next<T>(len: usize, capacity: usize, stores: usize) -> u64 {
            if capacity - len < stores {
                (capacity.max(stores) * size_of::<T>()) as u64
            } else {
                0
            }
        }
        next::<Node>(self.arena.len(), self.arena.capacity(), stores)
            + next::<OpenEntry>(self.open.len(), self.open.capacity(), stores)
            + next::<NodeId>(self.free.len(), self.free.capacity(), stores)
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
        TreeMemory {
            nodes: nodes as u64,
            chain_nodes: live.iter().filter(|n| n.refs & CHAIN != 0).count() as u64,
            open: self.open.len() as u64,
            basis_bytes,
            bytes: (nodes * size_of::<Node>() + self.open.len() * size_of::<OpenEntry>()) as u64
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
        let trail = donor.trail(c);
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
        let id = t.adopt(&trail, step, 2.0, 3, basis);
        assert_eq!(t.trail(id), trail);
        assert_eq!(t.effective_bounds(id, 7, -9.0, 9.0), (0.0, 1.0));
        assert_eq!(t.effective_bounds(id, 2, -9.0, 9.0), (1.0, 1.0));
        assert_eq!(
            t.effective_bounds(id, 9, -9.0, 9.0),
            (-9.0, 9.0),
            "not the other root"
        );
        let n = t.node(id);
        assert_eq!((n.col, n.depth, n.bound_key, n.step.up), (7, 3, 2.0, true));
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
        assert!(t.growth_bytes(1) >= full);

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
        assert_eq!(t.growth_bytes(room), 0, "room for {room} more stores");
        assert!(t.growth_bytes(room + 1) > 0);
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
        let last = t.store_chain(a, &deltas, 1.0, 1);
        let down = t.push(Some(last), 3, 2.0, 3.0, s, 2.0, 2, leaf_basis());
        let up = t.store(Some(last), 3, 4.0, 5.0, s, 2.0, 2, leaf_basis());
        t.close_chain(last, deltas.len());
        t.close(a);
        assert_eq!(
            t.trail(up),
            vec![(0, 0.0, 1.0), (3, 2.0, 5.0), (4, 0.0, 0.0), (3, 4.0, 5.0)]
        );
        assert_eq!(t.effective_bounds(up, 4, 0.0, 1.0), (0.0, 0.0));
        assert_eq!(t.effective_bounds(last, 3, 0.0, 9.0), (2.0, 5.0));
        assert_eq!(t.open_len(), 1, "chain nodes are never enqueued");
        assert_eq!(
            t.live_nodes(),
            5,
            "a, the two chain nodes, and both children"
        );
        t.close(up);
        assert_eq!(t.live_nodes(), 4);
        assert_eq!(t.pop_best(), Some(down));
        t.close(down);
        assert_eq!(t.live_nodes(), 0, "the last child frees the chain and a");

        // A chain no child was stored under is freed by closing it.
        let b = t.store(None, 0, 0.0, 1.0, s, 1.0, 1, leaf_basis());
        let last = t.store_chain(b, &deltas, 1.0, 1);
        t.close_chain(last, deltas.len());
        assert_eq!(t.live_nodes(), 1, "only b, still in flight");
        t.close(b);
        assert_eq!(t.live_nodes(), 0);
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
        let last = t.store_chain(a, &[(3, 2.0, 5.0), (4, 0.0, 0.0)], 1.0, 1);
        let shared = basis(100);
        let down = t.push(Some(last), 3, 2.0, 3.0, s, 2.0, 2, shared.clone());
        let up = t.push(Some(last), 3, 4.0, 5.0, s, 2.0, 2, shared);
        t.close_chain(last, 2);
        t.close(a);
        let m = t.memory();
        assert_eq!(m, t.walked_memory());
        assert_eq!((m.nodes, m.chain_nodes, m.open), (5, 2, 2));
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
            (m.nodes, m.chain_nodes, m.open, m.basis_bytes),
            (0, 0, 0, 0)
        );
        assert_eq!(m, t.walked_memory());

        // A donated basis counts in the tree that adopts it.
        let donated = basis(8);
        let bytes = donated.as_ref().unwrap().bytes();
        let id = t.adopt(&[(1, 0.0, 1.0), (2, 1.0, 1.0)], s, 3.0, 2, donated);
        assert_eq!(t.memory().basis_bytes, bytes);
        assert_eq!(
            t.memory().chain_nodes,
            0,
            "rebuilt ancestors are not chain nodes"
        );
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
