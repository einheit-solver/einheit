//! The branch-and-bound tree: an arena of bound-delta nodes + the open-node ordering.
//!
//! A [`Node`] stores exactly what Branch-and-bound search — how Einheit walks the branch-and-bound tree on the racing fabric. prescribes — **one** variable-bound delta from
//! its parent (absolute values, The LP<->B&B reoptimization contract — what einheit-lp exposes so the bnb-search core can warm-start each node off its parent's basis. semantics), the parent's dual bound, depth,
//! and the warm-start basis — never a model copy. The racer owns the **bound trail**: the
//! root→node path of deltas, reconstructed by an ancestor walk when a node is picked up
//! ([`Tree::trail`]). Replay order matters: [`einheit_lp::reoptimize`] applies `bound_changes` in
//! order with later-wins, so the trail is emitted root-first and a re-branched column ends at its
//! deepest (tightest) bounds.

use einheit_lp::solution::BasisStatus;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Node id into the arena. u32 — 4 G nodes outlives any single-racer run we care to wait for.
pub type NodeId = u32;

/// Sentinel parent for the two root children (their trail is just their own delta).
const NO_PARENT: NodeId = NodeId::MAX;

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
/// up cold — the inherited dual bound (in **minimization key space**, see [`crate::driver`]), the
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
    /// The parent's per-variable basis statement (`Solution::var_status`), the warm start.
    pub basis: Box<[BasisStatus]>,
}

/// Heap entry: min-first by `bound_key`, node id as the deterministic tie-break (REQ-CORRECT —
/// the single racer is deterministic; no wall-clock or address-order tie-breaks).
struct OpenEntry {
    bound_key: f64,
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
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// The arena + best-bound frontier. Closed nodes stay in the arena (their deltas are ancestors of
/// live trails); only ids move through the heap.
pub struct Tree {
    arena: Vec<Node>,
    open: BinaryHeap<OpenEntry>,
}

impl Tree {
    #[must_use]
    pub fn new() -> Self {
        Tree {
            arena: Vec::new(),
            open: BinaryHeap::new(),
        }
    }

    /// Store a child of `parent` (`None` = a root child) in the arena WITHOUT enqueuing it —
    /// the plunge path: the racer dives into this child next, skipping the frontier
    /// (Branch-and-bound search — how Einheit walks the branch-and-bound tree on the racing fabric. "node selection = promise + local plunge"). Returns its id.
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
        basis: Box<[BasisStatus]>,
    ) -> NodeId {
        let id = NodeId::try_from(self.arena.len()).expect("node arena outgrew u32");
        self.arena.push(Node {
            parent: parent.unwrap_or(NO_PARENT),
            col,
            lo,
            hi,
            step,
            bound_key,
            depth,
            basis,
        });
        id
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
        basis: Box<[BasisStatus]>,
    ) -> NodeId {
        let id = self.store(parent, col, lo, hi, step, bound_key, depth, basis);
        self.open.push(OpenEntry { bound_key, id });
        id
    }

    /// Take node `id`'s warm-start basis out of the arena, leaving an empty one — for a node
    /// that leaves this tree (donated to another racer), whose basis is read nowhere else.
    pub fn take_basis(&mut self, id: NodeId) -> Box<[BasisStatus]> {
        std::mem::take(&mut self.arena[id as usize].basis)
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
        basis: Box<[BasisStatus]>,
    ) -> NodeId {
        let (&(col, lo, hi), ancestors) = trail.split_last().expect("a donated node has a trail");
        let col32 = |c: usize| u32::try_from(c).expect("column index outgrew u32");
        let mut parent = None;
        for (d, &(c, l, h)) in ancestors.iter().enumerate() {
            let d = u32::try_from(d + 1).expect("depth outgrew u32");
            parent = Some(self.store(
                parent,
                col32(c),
                l,
                h,
                BranchStep::default(),
                bound_key,
                d,
                Box::default(),
            ));
        }
        self.store(parent, col32(col), lo, hi, step, bound_key, depth, basis)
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
    /// [`einheit_lp::WarmStart::bound_changes`] replays (in-order, later wins).
    #[must_use]
    pub fn trail(&self, id: NodeId) -> Vec<(usize, f64, f64)> {
        let mut out = Vec::with_capacity(self.arena[id as usize].depth as usize);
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
        out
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

    /// Nodes ever stored (open + closed) — a tree-size diagnostic.
    #[must_use]
    pub fn stored(&self) -> usize {
        self.arena.len()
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

    fn leaf_basis() -> Box<[BasisStatus]> {
        vec![BasisStatus::Basic].into_boxed_slice()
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
        assert!(donor.node(c).basis.is_empty(), "the basis left the donor");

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
        assert_eq!(n.basis.len(), 1);
        assert_eq!(t.open_len(), 1, "adopting does not enqueue");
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
}
