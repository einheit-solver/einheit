//! Symmetry handling at the root.
//!
//! A permutation of the columns and rows that maps the model onto itself — bounds, types, costs,
//! row sides and every coefficient — maps feasible points to feasible points of equal objective.
//! Such symmetries make a branch-and-bound search visit many equivalent subtrees, and they keep the
//! LP relaxation's point at the barycentre of each orbit. This module finds generators of the
//! model's symmetry group and adds **Schreier–Sims cuts** (Liberti & Ostrowski 2014; Salvagnin
//! 2018): for a leader column `l` and its orbit `O` under the current group, `x_l ≥ x_j` for every
//! other `j ∈ O`; the group is then replaced by (a subgroup of) the stabilizer of `l`, and the next
//! leader is taken.
//!
//! **Fixings.** A symmetric LP relaxation has an optimum constant on every orbit, and that point
//! satisfies every such cut with equality, so the cuts alone never move the root bound. Where a row
//! forbids `x_j = x_l = 1`, the cut and the row together give `x_j = 0`, and that fixing does
//! remove the symmetric point. The leader at each step is chosen to conflict with as many members
//! of its orbit as it can, the same approach as SCIP's leader rule that counts conflicts in the
//! orbit. On a packing or partitioning orbitope it fixes the entries above the staircase that
//! orbitopal fixing does (Kaibel & Pfetsch 2008).
//!
//! **Validity.** For a feasible `x`, a group element moves the largest value of `O₁` onto `l₁`;
//! an element of the stabilizer of `l₁` then moves the largest value of `O₂` onto `l₂` without
//! touching `x_{l₁}` and permuting `O₁` within itself, and so on down the chain. Every orbit of
//! feasible points therefore keeps a member satisfying all the cuts, at the same objective. The
//! argument only needs each group in the chain to fix the previous leaders, so stabilizer
//! generators that span a subgroup of the true stabilizer give fewer cuts, never an invalid one.
//!
//! **Leaders that are not binary** (an option of its own, off by default). Where a group of
//! generators moves a continuous or a general integer column, as the symmetry of
//! interchangeable blocks that each carry a load does, the chain of that group can take its
//! leaders among those columns and leave the binaries without a cut: one cut per pair of blocks orders the blocks, where a chain over the binaries orders one
//! binary of each block at a time. This is the same approach as SCIP's default leader rule for
//! its Schreier–Sims constraints. The validity argument above never uses that a column is
//! integer.
//!
//! **Detection** is partition refinement with individualization (McKay & Piperno 2014): colour
//! refinement of the coloured column–row graph to an equitable partition, then a search that
//! individualizes one vertex at a time along a first path to a discrete partition, and for each
//! other vertex of each target cell looks for a leaf whose labelling, compared with the first
//! leaf, is an automorphism. Every candidate is verified on the model before it is kept, so a
//! generator is never wrong; a budget bounds the search, and a search cut short finds fewer
//! generators.

use crate::lp::Model;
use std::time::{Duration, Instant};

use crate::mip::cuts::{self, Cut};
use crate::mip::lexred::LexPerm;
use crate::mip::orbitope::PackingOrbitope;

/// The share of the solve's time limit the search may spend. Provisional, not fitted.
pub const TIME_SHARE: f64 = 0.05;

/// The search's time cap in seconds, and its budget when the solve has no time limit.
/// Provisional, not fitted.
pub const TIME_CAP: f64 = 5.0;

/// Refinements the generator search may spend. Provisional, not fitted.
pub const SEARCH_BUDGET: u64 = 20_000;

/// Schreier-generator candidates formed per leader, evenly spaced over the orbit's points and the
/// group's generators. Provisional, not fitted: fewer give a subgroup of the stabilizer.
pub const STAB_ATTEMPTS: usize = 4096;

/// Leaders the cut chain may take. Provisional, not fitted.
pub const MAX_LEADERS: usize = 200;

/// Stabilizer generators kept at each step of the chain. Provisional, not fitted: fewer give a
/// subgroup of the stabilizer, which stays valid and only yields fewer cuts.
pub const MAX_STAB_GENERATORS: usize = 64;

/// Why the symmetry search ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SymmetryStop {
    /// It was off.
    #[default]
    NotRun,
    /// The equitable partition is discrete: no symmetry to find.
    Asymmetric,
    /// The search finished.
    Done,
    /// The search ran out of its refinement budget.
    Budget,
    /// The search ran out of time.
    Time,
}

impl SymmetryStop {
    /// The token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            SymmetryStop::NotRun => "not-run",
            SymmetryStop::Asymmetric => "asymmetric",
            SymmetryStop::Done => "done",
            SymmetryStop::Budget => "budget",
            SymmetryStop::Time => "time",
        }
    }
}

/// What the symmetry handling did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SymmetryReport {
    /// Why the generator search ended.
    pub stop: SymmetryStop,
    /// Verified generators found.
    pub generators: usize,
    /// Columns some generator moves.
    pub moved_columns: usize,
    /// Leaders the cut chain took, and how many of them are columns that are not binary: the
    /// leaders of the components whose symmetry moves such a column, with `leaders_not_binary`
    /// given to [`handle`].
    pub leaders: usize,
    pub leaders_not_binary: usize,
    /// Schreier–Sims cuts added as rows.
    pub cuts: usize,
    /// Columns fixed to 0, where a cut and a row forbidding the pair at 1 together imply it.
    pub fixed: usize,
    /// Packing orbitopes that took their generator component, and the columns of their triangle:
    /// the zeros the sorted order implies on a box with nothing fixed, which node propagation
    /// fixes below the root and the heuristics' model carries.
    pub orbitopes: usize,
    pub orbitope_fixed: usize,
    /// Packing orbitopes found and passed over, because the component's own Schreier–Sims chain
    /// fixed more columns at the root than the orbitope's root fixing.
    pub orbitopes_passed: usize,
    /// Packing orbitopes a later search did not carry, because the presolve it restarted on kept
    /// one optimum and may have dropped the sorted ones; that search looked for symmetry anew.
    pub orbitopes_dropped: usize,
    /// Generators handed to lexicographic reduction at the nodes ([`crate::mip::lexred`]).
    pub lexred: usize,
    /// Generators handed to orbital fixing at the nodes ([`crate::mip::orbital`]).
    pub orbital: usize,
    /// The generator search's size: vertices, first-path depth, refinements, candidates.
    pub sizing: Sizing,
    /// Wall seconds of detection and cut generation.
    pub secs: f64,
    /// Which handling the search's root kept for the generators offered to both
    /// ([`ChainChoice`]), and the wall seconds of the solves the read added to the root's own
    /// LP (0 when no choice was read, or when a chain without fixings needed no read).
    pub choice: ChainChoice,
    pub read_secs: f64,
}

/// The handling a search kept for generators offered both to the Schreier–Sims chain and to
/// orbital fixing at the nodes ([`handle`], [`ChainOffer`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChainChoice {
    /// No choice was offered, or the search ended before its root read one.
    #[default]
    NotRead,
    /// The chain: its cuts and fixings moved the root LP's bound, or a solve of the read ran
    /// out of its budget before it could say.
    Chain,
    /// Orbital fixing at the nodes: the chain left the root LP's bound where it was, or had no
    /// fixing to move it with.
    Orbital,
}

impl ChainChoice {
    /// The token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ChainChoice::NotRead => "not-read",
            ChainChoice::Chain => "chain",
            ChainChoice::Orbital => "orbital",
        }
    }
}

/// The Schreier–Sims chain of generators also handed to orbital fixing ([`handle`]): its cuts
/// and the columns it fixes to 0, not written into the model. The search's root keeps one of the
/// two handlings.
///
/// A chain without fixings cannot move the root LP's bound: averaging an optimum over the group
/// gives an optimum constant on every orbit, which meets every cut with equality (the module's
/// **Fixings**). Only the fixings remove that point.
#[derive(Debug, Clone, Default)]
pub struct ChainOffer {
    /// The chain's cuts, `x_j ≤ x_l` for a leader `l` and a member `j` of its orbit.
    pub cuts: Vec<Cut>,
    /// The columns the chain fixes to 0.
    pub fixed: Vec<usize>,
    /// The leaders the chain took.
    pub leaders: usize,
}

impl ChainOffer {
    /// `model` with the chain: its cuts appended as rows, its fixings applied as upper bounds
    /// of 0.
    #[must_use]
    pub fn applied(&self, model: &Model) -> Model {
        let mut out = cuts::with_cuts(model, &self.cuts);
        for &j in &self.fixed {
            out.col_upper[j] = 0.0;
        }
        out
    }
}

impl SymmetryReport {
    /// The report of a solve that did not look for symmetry.
    pub const OFF: SymmetryReport = SymmetryReport {
        stop: SymmetryStop::NotRun,
        generators: 0,
        moved_columns: 0,
        leaders: 0,
        leaders_not_binary: 0,
        cuts: 0,
        fixed: 0,
        orbitopes: 0,
        orbitope_fixed: 0,
        orbitopes_passed: 0,
        orbitopes_dropped: 0,
        lexred: 0,
        orbital: 0,
        sizing: Sizing {
            vertices: 0,
            path_depth: 0,
            rounds: 0,
            candidates: 0,
        },
        secs: 0.0,
        choice: ChainChoice::NotRead,
        read_secs: 0.0,
    };
}

/// The model as a coloured bipartite graph: vertices `0..n` are columns, `n..n + m` rows, an
/// edge per nonzero carrying its coefficient as a mixed key ([`mix`] of the coefficient's bits,
/// a bijection, so two edges carry the same key exactly when they carry the same coefficient).
/// The refinement sums the keys at every edge it walks; mixing once here spares it the mixing.
/// Adjacency in one flat array per side.
struct Graph {
    n: usize,
    /// `adj[off[v]..off[v + 1]]`: `(neighbour, mixed coefficient key)` of vertex `v`.
    off: Vec<usize>,
    adj: Vec<(u32, u64)>,
    /// The initial colour of every vertex: equal exactly when type, bounds and cost (columns) or
    /// sides (rows) are equal.
    initial: Vec<u32>,
}

fn key(v: f64) -> u64 {
    // -0.0 and 0.0 are the same coefficient or bound.
    if v == 0.0 { 0 } else { v.to_bits() }
}

impl Graph {
    fn new(lp: &Model) -> Graph {
        let (n, m) = (lp.num_cols(), lp.num_rows());
        let mut deg = vec![0usize; n + m + 1];
        for j in 0..n {
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                deg[j + 1] += 1;
                deg[n + lp.row_idx[k] + 1] += 1;
            }
        }
        for v in 0..n + m {
            deg[v + 1] += deg[v];
        }
        let off = deg;
        let mut fill = off.clone();
        let mut adj = vec![(0u32, 0u64); off[n + m]];
        for j in 0..n {
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let (i, a) = (n + lp.row_idx[k], mix(key(lp.val[k])));
                adj[fill[j]] = (i as u32, a);
                fill[j] += 1;
                adj[fill[i]] = (j as u32, a);
                fill[i] += 1;
            }
        }
        // Initial colours: rank of the attribute tuple, columns before rows.
        let mut attrs: Vec<(u8, u64, u64, u64, u64, u32)> = Vec::with_capacity(n + m);
        for j in 0..n {
            let t = u8::from(lp.is_integer(j));
            attrs.push((
                t,
                key(lp.col_lower[j]),
                key(lp.col_upper[j]),
                key(lp.obj[j]),
                0,
                j as u32,
            ));
        }
        for i in 0..m {
            attrs.push((
                2,
                key(lp.row_lower[i]),
                key(lp.row_upper[i]),
                0,
                0,
                (n + i) as u32,
            ));
        }
        let initial = ranks_by(&attrs, |a| (a.0, a.1, a.2, a.3, a.4), |a| a.5 as usize);
        Graph {
            n,
            off,
            adj,
            initial,
        }
    }

    fn len(&self) -> usize {
        self.initial.len()
    }

    fn edges(&self, v: usize) -> &[(u32, u64)] {
        &self.adj[self.off[v]..self.off[v + 1]]
    }

    /// Whether `perm` (a vertex permutation) maps the graph onto itself: colours kept, every
    /// edge to an edge with the same coefficient.
    fn is_automorphism(&self, perm: &[u32]) -> bool {
        let mut mapped: Vec<(u32, u64)> = Vec::new();
        let mut target: Vec<(u32, u64)> = Vec::new();
        for v in 0..self.len() {
            let w = perm[v] as usize;
            if self.initial[v] != self.initial[w] {
                return false;
            }
            if v >= self.n {
                continue; // every edge is checked from its column end
            }
            mapped.clear();
            mapped.extend(self.edges(v).iter().map(|&(u, a)| (perm[u as usize], a)));
            target.clear();
            target.extend_from_slice(self.edges(w));
            if mapped.len() != target.len() {
                return false;
            }
            mapped.sort_unstable();
            target.sort_unstable();
            if mapped != target {
                return false;
            }
        }
        true
    }
}

/// Ranks of `items` by `sort_key`, equal keys sharing a rank, written at `index(item)`.
fn ranks_by<T, K: Ord + Copy>(
    items: &[T],
    sort_key: impl Fn(&T) -> K,
    index: impl Fn(&T) -> usize,
) -> Vec<u32> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&p| sort_key(&items[p]));
    let mut out = vec![0u32; items.len()];
    let mut rank = 0u32;
    for (q, &p) in order.iter().enumerate() {
        if q > 0 && sort_key(&items[order[q - 1]]) != sort_key(&items[p]) {
            rank += 1;
        }
        out[index(&items[p])] = rank;
    }
    out
}

fn mix(x: u64) -> u64 {
    // SplitMix64's finalizer: a bijective scramble, so distinct inputs rarely sum to the same.
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// An ordered partition of the graph's vertices into cells, kept as the vertices in cell order
/// with each cell a contiguous run. A vertex's colour is the start position of its cell, which
/// is canonical: two partitions reached by the same sequence of individualisations and
/// refinements from the same start have the same cell starts and sizes, whichever vertices they
/// hold.
///
/// The search works on one partition and undoes what a failed branch did to it: while
/// [`logging`](Self::logging) is on, an individualisation and every split record what they
/// overwrote on a trail ([`undo_to`](Self::undo_to)). An undo restores the order of the vertices
/// inside every cell as well, which the search's choices depend on.
#[derive(Clone, Debug)]
struct Partition {
    /// The vertices in cell order.
    order: Vec<u32>,
    /// `pos[v]`: where vertex `v` stands in `order`.
    pos: Vec<u32>,
    /// `start[v]`: the start position of the cell holding `v` — its colour.
    start: Vec<u32>,
    /// `end[s]`: one past the last position of the cell starting at `s`; meaningful at cell
    /// starts only.
    end: Vec<u32>,
    /// `queued[s]`: whether the cell starting at `s` waits on the refinement queue.
    queued: Vec<bool>,
    /// Whether changes are recorded on the trail.
    logging: bool,
    /// What to undo, oldest first.
    trail: Vec<Undo>,
    /// The vertices of the cells the trail's splits overwrote, in trail order.
    saved: Vec<u32>,
    /// A split's `(key, vertex)` pairs, and those of them with a nonzero key: buffers
    /// [`split`](Self::split) reuses.
    keyed: Vec<(u64, u32)>,
    keyed_high: Vec<(u64, u32)>,
}

/// One recorded change of a [`Partition`].
#[derive(Clone, Copy, Debug)]
enum Undo {
    /// An individualisation in the cell `s..e`: positions `s` and `k` were swapped and the cell
    /// cut after `s`.
    Swap { s: u32, k: u32, e: u32 },
    /// A split of the cell `s..e`, whose vertices stood as `saved[at..]` holds them.
    Cell { s: u32, e: u32, at: u32 },
}

/// What a refinement does with the splits it makes. The splits of a refinement, as the pieces'
/// `(start, end)` in the order they are cut, are the same on a partition and on its image under an
/// automorphism: refinement reads edge sums and cell positions, never a vertex's name.
enum Trace<'a> {
    /// Nothing.
    Off,
    /// Record them: the first path's.
    Record(&'a mut Vec<(u32, u32)>),
    /// Compare them with a recorded refinement's, from its `at`-th piece on.
    Match { want: &'a [(u32, u32)], at: usize },
}

impl Trace<'_> {
    /// Take the piece `k..r`; `false` when it is not the piece the recorded refinement cut next.
    fn piece(&mut self, k: usize, r: usize) -> bool {
        match self {
            Trace::Off => true,
            Trace::Record(pieces) => {
                pieces.push((k as u32, r as u32));
                true
            }
            Trace::Match { want, at } => {
                let same = want.get(*at) == Some(&(k as u32, r as u32));
                *at += 1;
                same
            }
        }
    }

    /// Whether the refinement cut every piece the recorded one did.
    fn complete(&self) -> bool {
        match self {
            Trace::Off | Trace::Record(_) => true,
            Trace::Match { want, at } => *at == want.len(),
        }
    }
}

impl Partition {
    /// The partition whose cells are the vertices of equal initial colour, in colour order.
    fn from_colours(colours: &[u32]) -> Partition {
        let n = colours.len();
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&v| (colours[v as usize], v));
        let mut p = Partition {
            order,
            pos: vec![0; n],
            start: vec![0; n],
            end: vec![0; n],
            queued: vec![false; n],
            logging: false,
            trail: Vec::new(),
            saved: Vec::new(),
            keyed: Vec::new(),
            keyed_high: Vec::new(),
        };
        let mut s = 0usize;
        while s < n {
            let c = colours[p.order[s] as usize];
            let mut e = s;
            while e < n && colours[p.order[e] as usize] == c {
                e += 1;
            }
            p.set_cell(s, e);
            s = e;
        }
        p
    }

    /// Make `order[s..e]` one cell.
    fn set_cell(&mut self, s: usize, e: usize) {
        for k in s..e {
            let v = self.order[k] as usize;
            self.pos[v] = k as u32;
            self.start[v] = s as u32;
        }
        self.end[s] = e as u32;
    }

    /// The vertices of the cell starting at `s`.
    fn cell(&self, s: u32) -> &[u32] {
        &self.order[s as usize..self.end[s as usize] as usize]
    }

    /// The first non-singleton cell's start, or `None` when the partition is discrete.
    fn target(&self) -> Option<u32> {
        let n = self.order.len();
        let mut s = 0usize;
        while s < n {
            let e = self.end[s] as usize;
            if e - s > 1 {
                return Some(s as u32);
            }
            s = e;
        }
        None
    }

    /// Split `v` off its cell, placed first, and return the singleton's start, the one cell to
    /// refine by: the partition was equitable before, so every other cell's counts into the rest
    /// of `v`'s cell are its counts into the old cell less its counts into the singleton, and
    /// refining by the singleton alone splits what refining by both would (the rule that lets
    /// refinement skip the largest piece of any split).
    fn individualize(&mut self, v: usize) -> u32 {
        let s = self.start[v] as usize;
        let e = self.end[s] as usize;
        debug_assert!(e - s > 1, "a singleton cannot be individualized");
        let k = self.pos[v] as usize;
        if self.logging {
            self.trail.push(Undo::Swap {
                s: s as u32,
                k: k as u32,
                e: e as u32,
            });
        }
        self.order.swap(s, k);
        self.set_cell(s, s + 1);
        self.set_cell(s + 1, e);
        s as u32
    }

    /// Split the cell starting at `s` into runs of equal `key`, the runs in key order, and queue
    /// the pieces to refine by: every piece when the cell itself waits on the queue (its entry
    /// then stands for the first piece), otherwise every piece but the largest, whose counts the
    /// others determine once the partition is equitable by the old cell. A cell whose keys are
    /// all equal stays as it is. Each piece goes to `trace`; `false` when one is not the piece
    /// `trace` expects, with the cell split all the same.
    fn split(
        &mut self,
        s: u32,
        key: &dyn Fn(u32) -> u64,
        queue: &mut Vec<u32>,
        trace: &mut Trace<'_>,
    ) -> bool {
        let (s, e) = (s as usize, self.end[s as usize] as usize);
        // Each vertex's key once: a sort that read the keys at every comparison spent most of a
        // large model's detection there.
        let mut keyed = std::mem::take(&mut self.keyed);
        keyed.clear();
        keyed.extend(self.order[s..e].iter().map(|&v| (key(v), v)));
        let first = keyed[0].0;
        if keyed.iter().all(|&(k, _)| k == first) {
            self.keyed = keyed;
            return true;
        }
        if self.logging {
            self.trail.push(Undo::Cell {
                s: s as u32,
                e: e as u32,
                at: self.saved.len() as u32,
            });
            self.saved.extend_from_slice(&self.order[s..e]);
        }
        // By key, then by vertex: the pairs are distinct, so the order is the one a stable sort
        // by `(key, vertex)` gives. The vertices with key 0 (no edge into the splitter) come
        // first and are often most of the cell, already in vertex order, as the piece of an
        // earlier split: they are sorted only when they are not.
        let mut keyed_high = std::mem::take(&mut self.keyed_high);
        keyed_high.clear();
        let mut zeros = 0;
        for i in 0..keyed.len() {
            let pair = keyed[i];
            if pair.0 == 0 {
                keyed[zeros] = pair;
                zeros += 1;
            } else {
                keyed_high.push(pair);
            }
        }
        keyed[zeros..].copy_from_slice(&keyed_high);
        self.keyed_high = keyed_high;
        let (low, high) = keyed.split_at_mut(zeros);
        if !low.is_sorted() {
            low.sort_unstable();
        }
        high.sort_unstable();
        for (slot, &(_, v)) in self.order[s..e].iter_mut().zip(&keyed) {
            *slot = v;
        }
        let parent_queued = self.queued[s];
        let mut pieces: Vec<(usize, usize)> = Vec::new();
        let mut matches = true;
        let mut k = 0;
        while k < keyed.len() {
            let kv = keyed[k].0;
            let mut r = k;
            while r < keyed.len() && keyed[r].0 == kv {
                r += 1;
            }
            self.set_cell(s + k, s + r);
            matches &= trace.piece(s + k, s + r);
            pieces.push((s + k, s + r));
            k = r;
        }
        self.keyed = keyed;
        let largest = pieces
            .iter()
            .enumerate()
            .max_by_key(|(i, (a, b))| (b - a, usize::MAX - i))
            .map_or(0, |(i, _)| i);
        for (i, &(a, _)) in pieces.iter().enumerate() {
            // The first piece keeps the old cell's start, and its place on the queue when the old
            // cell had one; a cell that had none queues every piece but the largest, the first
            // included.
            if (a != s || !parent_queued) && (parent_queued || i != largest) {
                self.push(a as u32, queue);
            }
        }
        matches
    }

    /// Queue the cell starting at `s` to refine by, once.
    fn push(&mut self, s: u32, queue: &mut Vec<u32>) {
        if !self.queued[s as usize] {
            self.queued[s as usize] = true;
            queue.push(s);
        }
    }

    /// How much the trail holds: a mark to undo back to.
    fn mark(&self) -> usize {
        self.trail.len()
    }

    /// Undo every change recorded since `mark`, newest first: the partition is then what it was
    /// at the mark, cell by cell and vertex by vertex.
    fn undo_to(&mut self, mark: usize) {
        while self.trail.len() > mark {
            match self.trail.pop().expect("the trail is longer than the mark") {
                Undo::Swap { s, k, e } => {
                    self.order.swap(s as usize, k as usize);
                    self.set_cell(s as usize, e as usize);
                }
                Undo::Cell { s, e, at } => {
                    let (s, e, at) = (s as usize, e as usize, at as usize);
                    self.order[s..e].copy_from_slice(&self.saved[at..at + (e - s)]);
                    self.saved.truncate(at);
                    self.set_cell(s, e);
                }
            }
        }
    }
}

/// Colour refinement to the coarsest equitable partition finer than `p`, driven by `queue`: for
/// each cell start on it, the splitter, every vertex gets the hash sum of the coefficients of its
/// edges into the splitter, and every cell holding a vertex with a nonzero sum is split into runs
/// of equal sum, in sum order, the new cells joining the queue. A call after one individualisation
/// touches the neighbours of the two cells it made and the cells they split, and no other vertex.
/// The sums are invariant under every automorphism, so the result is; a hash collision can only
/// merge what refinement would split, so the search then finds fewer automorphisms, never a
/// wrong one.
///
/// Every piece cut goes to `trace`. `false` when `trace` compares with a recorded refinement and
/// this one differs from it: the refinement stops at the first split that differs, with the
/// queue empty, and the caller undoes what it did.
fn refine(
    g: &Graph,
    p: &mut Partition,
    queue: &mut Vec<u32>,
    scratch: &mut Scratch,
    work: &mut u64,
    trace: &mut Trace<'_>,
) -> bool {
    // One refinement, whatever the queue holds: the budget counts refinements, and a call after
    // one individualisation is one.
    *work += 1;
    while let Some(s) = queue.pop() {
        p.queued[s as usize] = false;
        for &v in p.cell(s) {
            for &(u, a) in g.edges(v as usize) {
                let u = u as usize;
                if !scratch.marked[u] {
                    scratch.marked[u] = true;
                    scratch.touched.push(u as u32);
                }
                scratch.hash[u] = scratch.hash[u].wrapping_add(a);
            }
        }
        // The cells the splitter reaches, each once, in start order.
        // Sorted by cell start as packed `(start, vertex)` words, which compare without reading
        // the partition: only the grouping by start is used.
        scratch.touched_keys.clear();
        scratch.touched_keys.extend(
            scratch
                .touched
                .iter()
                .map(|&u| (u64::from(p.start[u as usize]) << 32) | u64::from(u)),
        );
        scratch.touched_keys.sort_unstable();
        for (t, &packed) in scratch.touched.iter_mut().zip(&scratch.touched_keys) {
            *t = packed as u32;
        }
        let mut same = true;
        let mut k = 0;
        while same && k < scratch.touched.len() {
            let c = p.start[scratch.touched[k] as usize];
            while k < scratch.touched.len() && p.start[scratch.touched[k] as usize] == c {
                k += 1;
            }
            if p.end[c as usize] - c > 1 {
                let hash = &scratch.hash;
                let marked = &scratch.marked;
                let key = |v: u32| {
                    if marked[v as usize] {
                        hash[v as usize] | 1
                    } else {
                        0
                    }
                };
                same = p.split(c, &key, queue, trace);
            }
        }
        for &u in &scratch.touched {
            scratch.hash[u as usize] = 0;
            scratch.marked[u as usize] = false;
        }
        scratch.touched.clear();
        if !same {
            for s in queue.drain(..) {
                p.queued[s as usize] = false;
            }
            return false;
        }
    }
    trace.complete()
}

/// Refinement's per-vertex scratch: the hash sums, which vertices hold one, and those vertices.
struct Scratch {
    hash: Vec<u64>,
    marked: Vec<bool>,
    touched: Vec<u32>,
    /// `touched` as `(cell start, vertex)` words, the buffer the sort by cell runs on.
    touched_keys: Vec<u64>,
}

impl Scratch {
    fn new(n: usize) -> Scratch {
        Scratch {
            hash: vec![0; n],
            marked: vec![false; n],
            touched: Vec::new(),
            touched_keys: Vec::new(),
        }
    }
}

/// One level of the first path: its target cell, the vertex individualized there, where the
/// trail stood before that, and the pieces the refinement after it cut, in order.
struct Level {
    /// The target cell's start.
    cell: u32,
    chosen: usize,
    mark: usize,
    pieces: Vec<(u32, u32)>,
}

struct Search<'g> {
    g: &'g Graph,
    work: u64,
    deadline: Instant,
    stop: SymmetryStop,
    scratch: Scratch,
    queue: Vec<u32>,
}

impl Search<'_> {
    fn out_of_budget(&mut self) -> bool {
        if self.work >= SEARCH_BUDGET {
            self.stop = SymmetryStop::Budget;
            return true;
        }
        if Instant::now() >= self.deadline {
            self.stop = SymmetryStop::Time;
            return true;
        }
        false
    }

    /// From `part` at depth `depth` of the first path, descend to a leaf whose refinements cut
    /// what the first path's cut and return the automorphism it gives, trying every vertex of
    /// each target cell in turn. `part` comes back with the descent's changes on its trail; the
    /// caller undoes them.
    fn descend(
        &mut self,
        part: &mut Partition,
        depth: usize,
        path: &[Level],
        leaf: &[u32],
    ) -> Option<Vec<u32>> {
        if depth == path.len() {
            // A discrete partition: position k holds one vertex in each leaf.
            let mut perm = vec![0u32; leaf.len()];
            for (&v, &w) in leaf.iter().zip(&part.order) {
                perm[v as usize] = w;
            }
            return self.g.is_automorphism(&perm).then_some(perm);
        }
        let lvl = &path[depth];
        // The cell is the first path's cell at this depth, and every failed trial is undone, so
        // its vertices stand where they stood.
        let (s, e) = (lvl.cell as usize, part.end[lvl.cell as usize] as usize);
        for k in s..e {
            let u = part.order[k] as usize;
            if self.out_of_budget() {
                return None;
            }
            let mark = part.mark();
            if self.individualize(
                part,
                u,
                &mut Trace::Match {
                    want: &lvl.pieces,
                    at: 0,
                },
            ) && let Some(perm) = self.descend(part, depth + 1, path, leaf)
            {
                return Some(perm);
            }
            part.undo_to(mark);
        }
        None
    }

    /// Individualize `v` in `part` and refine; `false` when `trace` compares with a recorded
    /// refinement and this one cut something else.
    fn individualize(&mut self, part: &mut Partition, v: usize, trace: &mut Trace<'_>) -> bool {
        let a = part.individualize(v);
        self.queue.clear();
        part.push(a, &mut self.queue);
        refine(
            self.g,
            part,
            &mut self.queue,
            &mut self.scratch,
            &mut self.work,
            trace,
        )
    }
}

/// Union–find over vertices, for the orbits of the generators found so far.
struct Orbits(Vec<u32>);

impl Orbits {
    fn new(n: usize) -> Orbits {
        Orbits((0..n as u32).collect())
    }

    fn find(&mut self, mut v: usize) -> usize {
        while self.0[v] as usize != v {
            let p = self.0[v] as usize;
            self.0[v] = self.0[p];
            v = p;
        }
        v
    }

    fn join(&mut self, v: usize, w: usize) {
        let (a, b) = (self.find(v), self.find(w));
        if a != b {
            self.0[a.max(b)] = a.min(b) as u32;
        }
    }

    fn add(&mut self, perm: &[u32]) {
        for (v, &w) in perm.iter().enumerate() {
            self.join(v, w as usize);
        }
    }
}

/// Verified generators of the model's symmetry group, as permutations of the columns, within
/// [`SEARCH_BUDGET`] refinements and `time` seconds.
/// What the generator search did, for `stats.symmetry_*`: the graph's vertices, the first path's
/// depth, the refinements run (one per individualisation, the root's included) and the candidate
/// vertices tried.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sizing {
    pub vertices: usize,
    pub path_depth: usize,
    pub rounds: u64,
    pub candidates: u64,
}

fn generators(
    lp: &Model,
    time: f64,
    stop: &mut SymmetryStop,
    sizing: &mut Sizing,
) -> Vec<Vec<u32>> {
    let g = Graph::new(lp);
    let mut search = Search {
        g: &g,
        work: 0,
        deadline: Instant::now() + Duration::from_secs_f64(time.max(0.0)),
        stop: SymmetryStop::Done,
        scratch: Scratch::new(g.len()),
        queue: Vec::new(),
    };
    let mut part = Partition::from_colours(&g.initial);
    // Every cell refines the start.
    let mut s = 0u32;
    while (s as usize) < g.len() {
        part.push(s, &mut search.queue);
        s = part.end[s as usize];
    }
    search.queue.reverse();
    refine(
        &g,
        &mut part,
        &mut search.queue,
        &mut search.scratch,
        &mut search.work,
        &mut Trace::Off,
    );
    if part.target().is_none() {
        *stop = SymmetryStop::Asymmetric;
        *sizing = Sizing {
            vertices: g.len(),
            path_depth: 0,
            rounds: search.work,
            candidates: 0,
        };
        return Vec::new();
    }
    // The first path: individualize the first vertex of the first non-singleton cell until the
    // partition is discrete, recording each refinement's pieces. Everything from here on is on
    // the trail.
    part.logging = true;
    let mut path: Vec<Level> = Vec::new();
    while let Some(cell) = part.target() {
        let chosen = part.cell(cell)[0] as usize;
        let mark = part.mark();
        let mut pieces = Vec::new();
        search.individualize(&mut part, chosen, &mut Trace::Record(&mut pieces));
        path.push(Level {
            cell,
            chosen,
            mark,
            pieces,
        });
    }
    let leaf = part.order.clone();
    // Deepest level first: a generator found at depth k fixes the first k chosen vertices, so
    // every generator found so far lies in the stabilizer the shallower levels search in, and
    // its orbits prune the vertices they would map onto each other. Undoing one level of the
    // first path at a time gives each level's partition in that order.
    let mut gens: Vec<Vec<u32>> = Vec::new();
    let mut orbits = Orbits::new(g.len());
    let mut candidates = 0u64;
    'levels: for depth in (0..path.len()).rev() {
        part.undo_to(path[depth].mark);
        let (cell, chosen) = (path[depth].cell as usize, path[depth].chosen);
        let end = part.end[cell] as usize;
        for k in cell..end {
            let w = part.order[k] as usize;
            if w == chosen || orbits.find(w) == orbits.find(chosen) {
                continue;
            }
            if search.out_of_budget() {
                break 'levels;
            }
            candidates += 1;
            let mark = part.mark();
            let found = if search.individualize(
                &mut part,
                w,
                &mut Trace::Match {
                    want: &path[depth].pieces,
                    at: 0,
                },
            ) {
                search.descend(&mut part, depth + 1, &path, &leaf)
            } else {
                None
            };
            part.undo_to(mark);
            if let Some(perm) = found {
                orbits.add(&perm);
                gens.push(perm);
            }
        }
    }
    *stop = search.stop;
    *sizing = Sizing {
        vertices: g.len(),
        path_depth: path.len(),
        rounds: search.work,
        candidates,
    };
    gens.into_iter()
        .map(|p| p[..g.n].to_vec())
        .filter(|p| p.iter().enumerate().any(|(j, &k)| j != k as usize))
        .collect()
}

/// Compose permutations: `(a ∘ b)(x) = a(b(x))`.
fn compose(a: &[u32], b: &[u32]) -> Vec<u32> {
    b.iter().map(|&x| a[x as usize]).collect()
}

fn inverse(p: &[u32]) -> Vec<u32> {
    let mut q = vec![0u32; p.len()];
    for (x, &y) in p.iter().enumerate() {
        q[y as usize] = x as u32;
    }
    q
}

#[cfg(test)]
fn is_identity(p: &[u32]) -> bool {
    p.iter().enumerate().all(|(x, &y)| x == y as usize)
}

/// The points a permutation moves, ascending.
fn support(p: &[u32]) -> Vec<u32> {
    p.iter()
        .enumerate()
        .filter(|&(x, &y)| x != y as usize)
        .map(|(x, _)| x as u32)
        .collect()
}

/// The orbit of `l` under `gens`, with a transversal: `rep[x]` maps `l` to `x`.
pub(crate) fn orbit(l: usize, gens: &[Vec<u32>]) -> Vec<(usize, Vec<u32>)> {
    let n = gens.first().map_or(0, Vec::len);
    let mut seen = vec![false; n];
    seen[l] = true;
    let identity: Vec<u32> = (0..n as u32).collect();
    let mut out = vec![(l, identity)];
    let mut at = 0;
    while at < out.len() {
        let x = out[at].0;
        for s in gens {
            let y = s[x] as usize;
            if !seen[y] {
                seen[y] = true;
                let rep = compose(s, &out[at].1);
                out.push((y, rep));
            }
        }
        at += 1;
    }
    out
}

/// Binary columns: integer, lower bound 0, upper bound 1.
fn binary(lp: &Model, j: usize) -> bool {
    lp.is_integer(j) && lp.col_lower[j] == 0.0 && lp.col_upper[j] == 1.0
}

/// The pairs of binaries a row forbids at 1 together. Each finite row side is read as
/// `Σ w_k x_k ≤ s` over its binaries: `w_k` is what `x_k = 1` adds to the side's least activity
/// over all columns, and `s` the side's slack over that least activity. Binaries `j` and `l`
/// conflict in a side when `w_j + w_l > s`. Sides where no pair can conflict are not kept, nor are
/// entries that conflict with nothing in their side.
struct Sides {
    /// `col[col_off[j]..col_off[j + 1]]`: `(side, w_j)` for every kept side holding `j`.
    col_off: Vec<usize>,
    col: Vec<(u32, f64)>,
    /// `side[side_off[s]..side_off[s + 1]]`: `(column, w)` of side `s`.
    side_off: Vec<usize>,
    side: Vec<(u32, f64)>,
    slack: Vec<f64>,
}

/// The tolerance a pair's weight must exceed its side's slack by.
fn conflict_tol(slack: f64) -> f64 {
    1e-9 * slack.abs().max(1.0)
}

impl Sides {
    fn new(lp: &Model) -> Sides {
        let (n, m) = (lp.num_cols(), lp.num_rows());
        // Each row's least activity of `a·x` and of `−a·x` over the column bounds.
        let mut least = vec![0.0f64; m];
        let mut least_neg = vec![0.0f64; m];
        let mut count = vec![0usize; m + 1];
        for j in 0..n {
            let (lo, hi) = (lp.col_lower[j], lp.col_upper[j]);
            let is_bin = binary(lp, j);
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let (i, a) = (lp.row_idx[k], lp.val[k]);
                if a == 0.0 {
                    continue;
                }
                let (p, q) = (a * lo, a * hi);
                least[i] += p.min(q);
                least_neg[i] -= p.max(q);
                if is_bin {
                    count[i + 1] += 1;
                }
            }
        }
        // The binaries' entries row by row.
        for i in 0..m {
            count[i + 1] += count[i];
        }
        let mut fill = count.clone();
        let mut rows = vec![(0u32, 0.0f64); count[m]];
        for j in (0..n).filter(|&j| binary(lp, j)) {
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                // An explicit zero is not counted above, so it takes no slot.
                if lp.val[k] == 0.0 {
                    continue;
                }
                let i = lp.row_idx[k];
                rows[fill[i]] = (j as u32, lp.val[k]);
                fill[i] += 1;
            }
        }
        let mut side_off = vec![0usize];
        let mut side = Vec::new();
        let mut slack = Vec::new();
        let mut entries: Vec<(u32, f64)> = Vec::new();
        for i in 0..m {
            let row = &rows[count[i]..count[i + 1]];
            // The `≤ upper` side with weights max(a, 0); the `≥ lower` side, negated, with
            // weights max(−a, 0).
            for (bound, least_act, sign) in [
                (lp.row_upper[i], least[i], 1.0),
                (-lp.row_lower[i], least_neg[i], -1.0),
            ] {
                if !bound.is_finite() || !least_act.is_finite() {
                    continue;
                }
                let s = bound - least_act;
                entries.clear();
                entries.extend(
                    row.iter()
                        .map(|&(j, a)| (j, (sign * a).max(0.0)))
                        .filter(|e| e.1 > 0.0),
                );
                if entries.len() < 2 {
                    continue;
                }
                let tol = conflict_tol(s);
                let (mut w1, mut w2) = (0.0f64, 0.0f64);
                for &(_, w) in &entries {
                    if w > w1 {
                        w2 = w1;
                        w1 = w;
                    } else if w > w2 {
                        w2 = w;
                    }
                }
                if w1 + w2 <= s + tol {
                    continue;
                }
                // An entry conflicts with something only if it does with the heaviest other.
                let before = side.len();
                for &(j, w) in &entries {
                    let other = if w == w1 { w2 } else { w1 };
                    if w + other > s + tol {
                        side.push((j, w));
                    }
                }
                if side.len() - before < 2 {
                    side.truncate(before);
                    continue;
                }
                side_off.push(side.len());
                slack.push(s);
            }
        }
        // Per column: the sides holding it.
        let mut col_off = vec![0usize; n + 1];
        for &(j, _) in &side {
            col_off[j as usize + 1] += 1;
        }
        for j in 0..n {
            col_off[j + 1] += col_off[j];
        }
        let mut at = col_off.clone();
        let mut col = vec![(0u32, 0.0f64); side.len()];
        for s in 0..slack.len() {
            for &(j, w) in &side[side_off[s]..side_off[s + 1]] {
                col[at[j as usize]] = (s as u32, w);
                at[j as usize] += 1;
            }
        }
        Sides {
            col_off,
            col,
            side_off,
            side,
            slack,
        }
    }

    /// The columns `j ≠ l` with `keep(j)` that conflict with `l` in some side, into `out`, each
    /// once. `work` counts the entries visited.
    fn conflicts(
        &self,
        l: usize,
        keep: impl Fn(usize) -> bool,
        seen: &mut [u32],
        tag: u32,
        out: &mut Vec<usize>,
        work: &mut u64,
    ) {
        for &(s, wl) in &self.col[self.col_off[l]..self.col_off[l + 1]] {
            let s = s as usize;
            let room = self.slack[s] - wl + conflict_tol(self.slack[s]);
            let entries = &self.side[self.side_off[s]..self.side_off[s + 1]];
            *work += entries.len() as u64;
            for &(j, wj) in entries {
                let j = j as usize;
                if j != l && wj > room && seen[j] != tag && keep(j) {
                    seen[j] = tag;
                    out.push(j);
                }
            }
        }
    }
}

/// Entries of the conflict table the leader rule may visit. Provisional, not fitted: past it the
/// rule takes the largest orbit's lowest column, as it does where no leader conflicts.
pub const CONFLICT_WORK: u64 = 50_000_000;

/// A leader's rank: the columns it fixes, its orbit's free members, then the lower index.
type LeaderKey = (usize, usize, std::cmp::Reverse<usize>);

/// What the Schreier–Sims chain produced.
struct Chain {
    cuts: Vec<Cut>,
    /// Columns fixed to 0.
    fixed: Vec<usize>,
    leaders: usize,
}

/// Which columns a Schreier–Sims chain may take as leaders ([`schreier_sims`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Leaders {
    /// The integer columns: the chain of a component whose symmetry moves binaries only, where
    /// a row forbidding a leader and a member of its orbit together turns a cut into a fixing.
    Integer,
    /// The columns that are not binary, continuous ones included: the chain of a component
    /// whose symmetry moves such a column ([`split_by_leaders`]). It orders those columns and
    /// leaves the binaries without a cut, the same approach as SCIP's default leader rule for
    /// its Schreier–Sims constraints.
    NotBinary,
}

impl Leaders {
    fn may_lead(self, lp: &Model, j: usize) -> bool {
        match self {
            Leaders::Integer => lp.is_integer(j),
            Leaders::NotBinary => !binary(lp, j),
        }
    }
}

/// `gens` split into the generators of the components that move a column that is not binary
/// (first) and the rest. Two generators are in one component when they share a moved column.
///
/// A symmetry of interchangeable blocks that each carry a continuous column (a bin and its
/// load) moves the blocks' binaries and those columns together. An order on the continuous
/// columns breaks it with one cut per pair of blocks, where a chain over the binaries orders
/// one binary of each block at a time.
fn split_by_leaders(lp: &Model, gens: Vec<Vec<u32>>) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let n = lp.num_cols();
    let moved = |g: &[u32]| {
        g.iter()
            .enumerate()
            .filter(|&(j, &k)| j != k as usize)
            .map(|(j, _)| j)
            .collect::<Vec<usize>>()
    };
    let supports: Vec<Vec<usize>> = gens.iter().map(|g| moved(g)).collect();
    let mut component = Orbits::new(n);
    for support in &supports {
        for w in support.windows(2) {
            component.join(w[0], w[1]);
        }
    }
    let mut not_binary = vec![false; n];
    for support in &supports {
        for &j in support {
            if !binary(lp, j) {
                not_binary[component.find(j)] = true;
            }
        }
    }
    let mut led = Vec::new();
    let mut rest = Vec::new();
    for (g, support) in gens.into_iter().zip(&supports) {
        match support.first() {
            Some(&j) if not_binary[component.find(j)] => led.push(g),
            _ => rest.push(g),
        }
    }
    (led, rest)
}

/// The Schreier–Sims chain of `gens` on the columns of `lp` that `leaders` lets lead, down to
/// `deadline`.
///
/// At each step the current group's orbits of those columns are read, and one leader `l` is
/// taken. Each other free member `j` of its orbit then gets `x_j ≤ x_l`, and the group is replaced
/// by Schreier generators of the stabilizer of `l` (Schreier's lemma), at most
/// [`MAX_STAB_GENERATORS`] of them. The cut only needs a group element that moves the orbit's
/// largest value onto `l`, so it holds for a continuous column as for an integer one.
///
/// **Fixings.** Where `j` and `l` are binaries some row forbids at 1 together, `x_j ≤ x_l` and
/// `x_j + x_l ≤ 1` give `x_j = 0`, and `j` is fixed instead of cut. The leader is chosen to fix
/// the most: the free column with the most conflicts inside its orbit, then the larger orbit, then
/// the lower index. An orbit holding a column already fixed to 0 takes that column as its leader,
/// and its cuts fix every free member. The fixings remove the symmetric LP point the cuts cannot.
///
/// Any leader at any step gives a valid chain, and so does any prefix of it, so the deadline only
/// shortens the chain.
fn schreier_sims(lp: &Model, gens: Vec<Vec<u32>>, deadline: Instant, leaders: Leaders) -> Chain {
    let n = lp.num_cols();
    let sides = Sides::new(lp);
    let mut seen = vec![0u32; n];
    let mut tag = 0u32;
    let mut work = 0u64;
    let mut fixed = vec![false; n];
    let mut out = Chain {
        cuts: Vec::new(),
        fixed: Vec::new(),
        leaders: 0,
    };
    let mut group = gens;
    // The points each group element moves, kept beside it down the chain: the stabilizer step
    // works over these and never over every column.
    let mut moved: Vec<Vec<u32>> = group.iter().map(|g| support(g)).collect();
    let mut hits: Vec<usize> = Vec::new();
    while !group.is_empty() && out.leaders < MAX_LEADERS && Instant::now() < deadline {
        // Orbits of the columns that may lead under the current group.
        let mut uf = Orbits::new(n);
        for s in &group {
            uf.add(s);
        }
        let root_of: Vec<usize> = (0..n).map(|j| uf.find(j)).collect();
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); n];
        for j in (0..n).filter(|&j| leaders.may_lead(lp, j)) {
            members[root_of[j]].push(j);
        }
        // The leader: (columns fixed, free members, lower index wins) and the column.
        let mut best: Option<(LeaderKey, usize)> = None;
        let mut consider = |key: LeaderKey, l: usize| {
            if best.as_ref().is_none_or(|b| key > b.0) {
                best = Some((key, l));
            }
        };
        for orbit in members.iter().filter(|o| o.len() > 1) {
            let free = orbit.iter().filter(|&&j| !fixed[j]).count();
            if free == 0 {
                continue;
            }
            if let Some(&z) = orbit.iter().find(|&&j| fixed[j]) {
                consider((free, free, std::cmp::Reverse(z)), z);
                continue;
            }
            if free < 2 {
                continue;
            }
            // Every automorphism maps the model's rows onto themselves, and the conflicts are read
            // from the model as given, so all members of an orbit with no fixed column conflict
            // with the same number of others in it: its lowest column stands for all of them.
            let l = orbit[0];
            let mut c = 0;
            // Only binaries conflict: an orbit of other columns ranks by its size.
            if work < CONFLICT_WORK && binary(lp, l) {
                tag += 1;
                hits.clear();
                let root = root_of[l];
                sides.conflicts(
                    l,
                    |j| root_of[j] == root,
                    &mut seen,
                    tag,
                    &mut hits,
                    &mut work,
                );
                c = hits.len();
            }
            consider((c, free, std::cmp::Reverse(l)), l);
        }
        let Some((_, l)) = best else { break };
        let reps = orbit(l, &group);
        if fixed[l] {
            for &(j, _) in &reps {
                if !fixed[j] {
                    fixed[j] = true;
                    out.fixed.push(j);
                }
            }
        } else {
            let root = root_of[l];
            tag += 1;
            hits.clear();
            if binary(lp, l) {
                sides.conflicts(
                    l,
                    |j| !fixed[j] && root_of[j] == root,
                    &mut seen,
                    tag,
                    &mut hits,
                    &mut work,
                );
            }
            for &j in &hits {
                fixed[j] = true;
                out.fixed.push(j);
            }
            for &(j, _) in &reps {
                if j == l || fixed[j] {
                    continue;
                }
                let (cols, coefs) = if j < l {
                    (vec![j, l], vec![1.0, -1.0])
                } else {
                    (vec![l, j], vec![-1.0, 1.0])
                };
                out.cuts.push(Cut {
                    cols,
                    coefs,
                    rhs: 0.0,
                });
            }
        }
        out.leaders += 1;
        (group, moved) = stabilizer_over_supports(l, &group, &moved, &reps, deadline);
    }
    out
}

/// Schreier generators of the stabilizer of `l` in the group `group`, whose orbit of `l` with its
/// transversal is `reps`: `rep[s(x)]⁻¹ · s · rep[x]`, formed for at most [`STAB_ATTEMPTS`] pairs
/// `(x, s)` evenly spaced over all of them, the identity and repeats dropped, at most
/// [`MAX_STAB_GENERATORS`] kept, and none past `deadline`. Fewer generate a subgroup of the
/// stabilizer, which keeps the chain valid.
pub(crate) fn stabilizer(
    l: usize,
    group: &[Vec<u32>],
    reps: &[(usize, Vec<u32>)],
    deadline: Instant,
) -> Vec<Vec<u32>> {
    let moved: Vec<Vec<u32>> = group.iter().map(|g| support(g)).collect();
    stabilizer_over_supports(l, group, &moved, reps, deadline).0
}

/// [`stabilizer`] with the points each group element moves given beside it (`moved[k]` for
/// `group[k]`, ascending), returning each Schreier generator with the points it moves.
///
/// A Schreier generator `rep[y]⁻¹ · s · rep[x]` can only move a point one of its three factors
/// moves. Where the three supports together are smaller than the permutation, the candidate is
/// formed over their union, so its work is the size of that union and not the number of columns;
/// otherwise it is formed in one pass over every point. Either way a candidate is identified by a
/// sum over the `(point, image)` pairs it moves and compared with the generators already kept
/// only where the sums agree, which decides equality exactly as comparing whole permutations
/// does.
fn stabilizer_over_supports(
    l: usize,
    group: &[Vec<u32>],
    moved: &[Vec<u32>],
    reps: &[(usize, Vec<u32>)],
    deadline: Instant,
) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let n = group.first().map_or(0, Vec::len);
    let index: std::collections::HashMap<usize, usize> =
        reps.iter().enumerate().map(|(k, (x, _))| (*x, k)).collect();
    let inverses: Vec<Vec<u32>> = reps.iter().map(|(_, r)| inverse(r)).collect();
    // A permutation and its inverse move the same points.
    let rep_moved: Vec<Vec<u32>> = reps.iter().map(|(_, r)| support(r)).collect();
    // The kept generators by the sum of their moved pairs.
    let mut kept: std::collections::HashMap<u64, Vec<usize>> = std::collections::HashMap::new();
    let mut next: Vec<Vec<u32>> = Vec::new();
    let mut next_moved: Vec<Vec<u32>> = Vec::new();
    let mut seen = vec![false; n];
    let mut union: Vec<u32> = Vec::new();
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let pair_sum = |q: u32, image: u32| mix((u64::from(q) << 32) | u64::from(image));
    // At most STAB_ATTEMPTS (orbit point, generator) pairs, evenly spaced over all of them.
    let total = reps.len() * group.len();
    let attempts = total.min(STAB_ATTEMPTS);
    for k in 0..attempts {
        if k % 16 == 0 && Instant::now() >= deadline {
            break;
        }
        let pair = k * total / attempts;
        let (kx, ks) = (pair / group.len(), pair % group.len());
        let ((x, rep_x), s) = (&reps[kx], &group[ks]);
        let ky = index[&(s[*x] as usize)];
        let inv_y = &inverses[ky];
        let (h, h_moved) = if rep_moved[kx].len() + moved[ks].len() + rep_moved[ky].len() < n {
            // Over the union of the three supports.
            union.clear();
            for &q in rep_moved[kx].iter().chain(&moved[ks]).chain(&rep_moved[ky]) {
                if !seen[q as usize] {
                    seen[q as usize] = true;
                    union.push(q);
                }
            }
            pairs.clear();
            let mut sum = 0u64;
            for &q in &union {
                seen[q as usize] = false;
                let image = inv_y[s[rep_x[q as usize] as usize] as usize];
                if image != q {
                    pairs.push((q, image));
                    sum = sum.wrapping_add(pair_sum(q, image));
                }
            }
            if pairs.is_empty() {
                continue; // the identity
            }
            let known = kept.get(&sum).is_some_and(|same| {
                same.iter().any(|&g| {
                    next_moved[g].len() == pairs.len()
                        && pairs.iter().all(|&(q, image)| next[g][q as usize] == image)
                })
            });
            if known {
                continue;
            }
            kept.entry(sum).or_default().push(next.len());
            let mut h: Vec<u32> = (0..n as u32).collect();
            for &(q, image) in &pairs {
                h[q as usize] = image;
            }
            let mut h_moved: Vec<u32> = pairs.iter().map(|&(q, _)| q).collect();
            h_moved.sort_unstable();
            (h, h_moved)
        } else {
            // In one pass over every point.
            let mut sum = 0u64;
            let mut count = 0usize;
            let h: Vec<u32> = (0..n as u32)
                .map(|q| {
                    let image = inv_y[s[rep_x[q as usize] as usize] as usize];
                    if image != q {
                        sum = sum.wrapping_add(pair_sum(q, image));
                        count += 1;
                    }
                    image
                })
                .collect();
            if count == 0 {
                continue; // the identity
            }
            let known = kept
                .get(&sum)
                .is_some_and(|same| same.iter().any(|&g| next[g] == h));
            if known {
                continue;
            }
            kept.entry(sum).or_default().push(next.len());
            let h_moved = support(&h);
            (h, h_moved)
        };
        debug_assert_eq!(h[l] as usize, l, "a Schreier generator fixes the leader");
        next_moved.push(h_moved);
        next.push(h);
        if next.len() >= MAX_STAB_GENERATORS {
            break;
        }
    }
    (next, next_moved)
}

/// The stabilizer step formed over whole permutations: the reference [`stabilizer`] is tested
/// against.
#[cfg(test)]
fn stabilizer_dense(
    l: usize,
    group: &[Vec<u32>],
    reps: &[(usize, Vec<u32>)],
    deadline: Instant,
) -> Vec<Vec<u32>> {
    let index: std::collections::HashMap<usize, usize> =
        reps.iter().enumerate().map(|(k, (x, _))| (*x, k)).collect();
    let inverses: Vec<Vec<u32>> = reps.iter().map(|(_, r)| inverse(r)).collect();
    let mut kept: std::collections::HashSet<Vec<u32>> = std::collections::HashSet::new();
    let mut next: Vec<Vec<u32>> = Vec::new();
    let total = reps.len() * group.len();
    let attempts = total.min(STAB_ATTEMPTS);
    for k in 0..attempts {
        if k % 16 == 0 && Instant::now() >= deadline {
            break;
        }
        let pair = k * total / attempts;
        let ((x, rep_x), s) = (&reps[pair / group.len()], &group[pair % group.len()]);
        let y = s[*x] as usize;
        let h = compose(&inverses[index[&y]], &compose(s, rep_x));
        debug_assert_eq!(h[l] as usize, l, "a Schreier generator fixes the leader");
        if !is_identity(&h) && kept.insert(h.clone()) {
            next.push(h);
            if next.len() >= MAX_STAB_GENERATORS {
                break;
            }
        }
    }
    next
}

/// A full orbitope among the generators: a matrix of columns, `cols[c][r]` the column at row `r`
/// of matrix column `c`, such that a set of the generators swaps whole matrix columns, row by row,
/// and those swaps connect every matrix column. They generate every permutation of the matrix
/// columns.
struct Orbitope {
    cols: Vec<Vec<u32>>,
}

/// A generator's 2-cycles `(a, b)`, `a < b`, when it is an involution; `None` otherwise.
fn two_cycles(g: &[u32]) -> Option<Vec<(u32, u32)>> {
    let mut out = Vec::new();
    for (a, &b) in g.iter().enumerate() {
        if g[b as usize] as usize != a {
            return None;
        }
        if (a as u32) < b {
            out.push((a as u32, b));
        }
    }
    Some(out)
}

/// The full orbitopes the generators can form, at most one per component of generators that
/// share moved columns, with the component's generators. Within a component, a matrix is grown
/// from one involution's 2-cycles (its two matrix columns, one row per cycle): a generator joins
/// when it swaps a known matrix column with a new one row by row, and is passed over otherwise
/// (it may permute rows, as identical items or a graph's automorphisms do). The joined generators
/// swap matrix columns along a connected tree, so they generate every permutation of the columns.
/// Every involution in the component is tried as the start, and the matrix `score` rates highest
/// is kept. (The construction follows the symmetry handling literature's orbitope detection,
/// e.g. Pfetsch & Rehn 2019.)
fn find_orbitopes(
    gens: &[Vec<u32>],
    score: &dyn Fn(&Orbitope) -> usize,
) -> Vec<(Orbitope, Vec<usize>)> {
    let Some(n) = gens.first().map(Vec::len) else {
        return Vec::new();
    };
    let cycles: Vec<Option<Vec<(u32, u32)>>> = gens.iter().map(|g| two_cycles(g)).collect();
    // Components of generators: union-find over generators through the columns they move.
    let mut owner = vec![usize::MAX; n];
    let mut parent: Vec<usize> = (0..gens.len()).collect();
    fn find(p: &mut [usize], mut v: usize) -> usize {
        while p[v] != v {
            p[v] = p[p[v]];
            v = p[v];
        }
        v
    }
    for (t, g) in gens.iter().enumerate() {
        for (j, &k) in g.iter().enumerate() {
            if j == k as usize {
                continue;
            }
            if owner[j] == usize::MAX {
                owner[j] = t;
            } else {
                let (a, b) = (find(&mut parent, owner[j]), find(&mut parent, t));
                if a != b {
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
    }
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut slot = vec![usize::MAX; gens.len()];
    for t in 0..gens.len() {
        let r = find(&mut parent, t);
        if slot[r] == usize::MAX {
            slot[r] = components.len();
            components.push(Vec::new());
        }
        components[slot[r]].push(t);
    }
    let mut out = Vec::new();
    let mut at = vec![(u32::MAX, u32::MAX); n];
    for comp in components {
        let mut best: Option<(usize, Orbitope)> = None;
        for &start in &comp {
            let Some(first) = cycles[start].as_ref().filter(|c| !c.is_empty()) else {
                continue;
            };
            let o = grow(first, &comp, &cycles, &mut at);
            let s = score(&o);
            if s > 0 && best.as_ref().is_none_or(|(b, _)| s > *b) {
                best = Some((s, o));
            }
        }
        if let Some((_, o)) = best {
            out.push((o, comp));
        }
    }
    out
}

/// The matrix grown from `first`'s 2-cycles by the component's generators that fit (see
/// [`find_orbitopes`]). `at` holds no placement on entry and on return.
fn grow(
    first: &[(u32, u32)],
    comp: &[usize],
    cycles: &[Option<Vec<(u32, u32)>>],
    at: &mut [(u32, u32)],
) -> Orbitope {
    let rows = first.len();
    let mut cols: Vec<Vec<u32>> = vec![
        first.iter().map(|&(a, _)| a).collect(),
        first.iter().map(|&(_, b)| b).collect(),
    ];
    for (r, &(a, b)) in first.iter().enumerate() {
        at[a as usize] = (0, r as u32);
        at[b as usize] = (1, r as u32);
    }
    let mut pending: Vec<&[(u32, u32)]> = comp
        .iter()
        .filter_map(|&t| cycles[t].as_deref())
        .filter(|c| c.len() == rows)
        .collect();
    loop {
        let before = pending.len();
        let mut later = Vec::new();
        for cyc in pending {
            let known = |j: u32| at[j as usize].0 != u32::MAX;
            if cyc.iter().all(|&(a, b)| !known(a) && !known(b)) {
                later.push(cyc);
                continue;
            }
            if !cyc.iter().all(|&(a, b)| known(a) != known(b)) {
                continue; // it swaps known columns, or rows: nothing new
            }
            // A known matrix column swapped with a new one, row by row, or a misfit.
            let old = |&(a, b): &(u32, u32)| if known(a) { (a, b) } else { (b, a) };
            let c = at[old(&cyc[0]).0 as usize].0;
            let mut new = vec![u32::MAX; rows];
            let fits = cyc.iter().all(|e| {
                let (o, fresh) = old(e);
                let (oc, or) = at[o as usize];
                let free = oc == c && new[or as usize] == u32::MAX;
                if free {
                    new[or as usize] = fresh;
                }
                free
            });
            if fits {
                let nc = cols.len() as u32;
                for (r, &j) in new.iter().enumerate() {
                    at[j as usize] = (nc, r as u32);
                }
                cols.push(new);
            }
        }
        if later.is_empty() || later.len() == before {
            break;
        }
        pending = later;
    }
    for col in &cols {
        for &j in col {
            at[j as usize] = (u32::MAX, u32::MAX);
        }
    }
    Orbitope { cols }
}

/// The packing orbitope of `o`: its matrix rows whose columns some model row bounds by `Σ x ≤ 1`
/// (a packing row), in order. Sorting the matrix columns lexicographically decreasing on those
/// rows keeps a member of every orbit, since the generators permute the columns freely
/// ([`crate::mip::orbitope`]). `None` when no row is a packing row.
fn packing_orbitope(
    lp: &Model,
    rows: &crate::mip::propagate::RowView,
    o: &Orbitope,
) -> Option<PackingOrbitope> {
    let height = o.cols[0].len();
    let mut out = Vec::new();
    for r in 0..height {
        let members: Vec<usize> = o.cols.iter().map(|c| c[r] as usize).collect();
        if !members.iter().all(|&j| binary(lp, j)) {
            continue;
        }
        // A model row through the first member whose every entry is a binary at one coefficient
        // `a > 0`, with upper side `a`, and that holds every member: it bounds their sum by 1.
        let j0 = members[0];
        let bounded = (lp.col_ptr[j0]..lp.col_ptr[j0 + 1]).any(|e| {
            let i = lp.row_idx[e];
            let (cols, vals) = rows.row(i);
            let a = vals.first().copied().unwrap_or(0.0);
            a > 0.0
                && lp.row_upper[i] == a
                && cols
                    .iter()
                    .zip(vals)
                    .all(|(&j, &v)| v == a && binary(lp, j as usize))
                && members.iter().all(|&j| cols.contains(&(j as u32)))
        });
        if bounded {
            out.push(members.iter().map(|&j| j as u32).collect());
        }
    }
    (!out.is_empty()).then_some(PackingOrbitope { rows: out })
}

/// Find the model's symmetries within `time` seconds and return the model with its Schreier–Sims
/// cuts appended as rows and its fixings applied as upper bounds of 0, or `None` when it found
/// neither. The chain after the search may take another `time / 2`. `report` says what was found.
/// The returned model's feasible set holds a member of every orbit of the original's feasible
/// points, at the same objective.
///
/// The packing orbitopes go to `found_orbitopes` and change nothing in the returned model: their
/// fixing, the triangle of the sorted order included, is the node propagation's
/// ([`crate::mip::orbitope`]), so the root's relaxation, its cuts, probing and a restart's
/// presolve see the orbitopes' columns free.
///
/// With `lexred`, the generators no orbitope takes go to `found_perms` for lexicographic
/// reduction at the nodes ([`crate::mip::lexred`]) and no chain is built, so the model comes back
/// `None`. With `orbital` (and not `lexred`) the chain is built as well and the same generators go
/// to `found_orbital` for orbital fixing at the nodes ([`crate::mip::orbital`]); the chain's cuts
/// and fixings then go to `offer` and not into the model, and the search's root keeps one of
/// the two handlings for those components: the chain when its cuts and fixings move the root
/// LP's bound, the node handling otherwise. A component is never handled by both.
///
/// With `leaders_not_binary`, a component whose generators move a column that is not binary is
/// the exception to both: its chain takes its leaders among those columns and is written into
/// the returned model, and its generators go to no node handling.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn handle(
    lp: &Model,
    time: f64,
    orbitopes: bool,
    lexred: bool,
    orbital: bool,
    leaders_not_binary: bool,
    report: &mut SymmetryReport,
    found_orbitopes: &mut Vec<PackingOrbitope>,
    found_perms: &mut Vec<LexPerm>,
    found_orbital: &mut Vec<Vec<u32>>,
    offer: &mut Option<ChainOffer>,
) -> Option<Model> {
    let started = Instant::now();
    let mut stop = SymmetryStop::Done;
    let mut sizing = Sizing::default();
    let gens = generators(lp, time, &mut stop, &mut sizing);
    report.stop = stop;
    report.sizing = sizing;
    report.generators = gens.len();
    report.moved_columns = (0..lp.num_cols())
        .filter(|&j| gens.iter().any(|p| p[j] as usize != j))
        .count();
    // Components of the generators that form full orbitopes go to orbitopal fixing, unless the
    // component's own Schreier–Sims chain fixes more columns than the orbitope's triangle
    // (cod105: the orbitope fixes one column, the chain 677 and the root LP moves from −18.29 to
    // −12.60); the rest go to the Schreier–Sims chain. Components move disjoint columns, so the
    // two reductions combine, and one component is handled by exactly one of them.
    let row_view = crate::mip::propagate::RowView::new(lp);
    let found = if orbitopes {
        find_orbitopes(&gens, &|o| {
            packing_orbitope(lp, &row_view, o).map_or(0, |p| p.root_fixing().len())
        })
    } else {
        Vec::new()
    };
    let mut orbitope_fixed = 0;
    let mut taken = vec![false; gens.len()];
    let deadline = Instant::now() + Duration::from_secs_f64((time * 0.5).max(0.0));
    for (o, comp) in &found {
        let Some(packing) = packing_orbitope(lp, &row_view, o) else {
            continue;
        };
        let fixed = packing.root_fixing();
        let own: Vec<Vec<u32>> = comp.iter().map(|&t| gens[t].clone()).collect();
        if schreier_sims(lp, own, deadline, Leaders::Integer)
            .fixed
            .len()
            > fixed.len()
        {
            report.orbitopes_passed += 1;
            continue;
        }
        found_orbitopes.push(packing);
        report.orbitopes += 1;
        orbitope_fixed += fixed.len();
        for &t in comp {
            taken[t] = true;
        }
    }
    report.orbitope_fixed = orbitope_fixed;
    let gens: Vec<Vec<u32>> = gens
        .into_iter()
        .zip(&taken)
        .filter_map(|(g, &t)| (!t).then_some(g))
        .collect();
    let none = || Chain {
        cuts: Vec::new(),
        fixed: Vec::new(),
        leaders: 0,
    };
    // With `leaders_not_binary`, a component that moves a column that is not binary is ordered
    // on those columns, and that chain is part of the model: it has no fixing for the root's
    // read to weigh, and orbital fixing is left out of the component. Lexicographic reduction
    // takes every generator.
    let (led_gens, gens) = if leaders_not_binary && !lexred {
        split_by_leaders(lp, gens)
    } else {
        (Vec::new(), gens)
    };
    let led = if led_gens.is_empty() {
        none()
    } else {
        schreier_sims(lp, led_gens, deadline, Leaders::NotBinary)
    };
    let orbital_gens: Vec<Vec<u32>> = if orbital && !lexred {
        gens.clone()
    } else {
        Vec::new()
    };
    let chain = if gens.is_empty() {
        none()
    } else if lexred {
        found_perms.extend(gens.into_iter().filter_map(LexPerm::new));
        report.lexred = found_perms.len();
        none()
    } else {
        schreier_sims(lp, gens, deadline, Leaders::Integer)
    };
    report.leaders = led.leaders + chain.leaders;
    report.leaders_not_binary = led.leaders;
    report.cuts = led.cuts.len() + chain.cuts.len();
    report.fixed = led.fixed.len() + chain.fixed.len();
    report.secs = started.elapsed().as_secs_f64();
    // The model with the chain of the components led by columns that are not binary.
    let written = |chain: &Chain| {
        (!chain.cuts.is_empty() || !chain.fixed.is_empty()).then(|| {
            let mut out = cuts::with_cuts(lp, &chain.cuts);
            for &j in &chain.fixed {
                out.col_upper[j] = 0.0;
            }
            out
        })
    };
    if !orbital_gens.is_empty() {
        report.orbital = orbital_gens.len();
        found_orbital.extend(orbital_gens);
        if !chain.cuts.is_empty() || !chain.fixed.is_empty() {
            *offer = Some(ChainOffer {
                cuts: chain.cuts,
                fixed: chain.fixed,
                leaders: chain.leaders,
            });
        }
        return written(&led);
    }
    // Both chains are rows of the model: the cuts of the one after the other's.
    let mut both = led;
    both.cuts.extend(chain.cuts);
    both.fixed.extend(chain.fixed);
    written(&both)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// The permutation of `n` points with the given cycles.
    fn perm(n: usize, cycles: &[&[u32]]) -> Vec<u32> {
        let mut p: Vec<u32> = (0..n as u32).collect();
        for c in cycles {
            for (i, &a) in c.iter().enumerate() {
                p[a as usize] = c[(i + 1) % c.len()];
            }
        }
        p
    }

    /// Walk a chain of leaders, comparing the stabilizer step formed over supports with the one
    /// formed over whole permutations at every step. Returns the steps that had generators.
    fn chain_agrees(group: Vec<Vec<u32>>, leaders: &[usize]) -> usize {
        let far = Instant::now() + Duration::from_secs(600);
        let mut group = group;
        let mut steps = 0;
        for &l in leaders {
            if group.is_empty() {
                break;
            }
            let reps = orbit(l, &group);
            let dense = stabilizer_dense(l, &group, &reps, far);
            let moved: Vec<Vec<u32>> = group.iter().map(|g| support(g)).collect();
            let (sparse, sparse_moved) = stabilizer_over_supports(l, &group, &moved, &reps, far);
            assert_eq!(sparse, dense, "leader {l}");
            assert_eq!(
                stabilizer(l, &group, &reps, far),
                dense,
                "leader {l}, the wrapper"
            );
            for (h, m) in sparse.iter().zip(&sparse_moved) {
                assert_eq!(
                    *m,
                    support(h),
                    "the moved points of a generator at leader {l}"
                );
                assert_eq!(
                    h[l] as usize, l,
                    "a generator of the stabilizer fixes leader {l}"
                );
            }
            steps += usize::from(!sparse.is_empty());
            group = sparse;
        }
        steps
    }

    #[test]
    fn the_stabilizer_over_supports_forms_the_generators_of_the_one_over_whole_permutations() {
        // The symmetric group on six points with a second block that moves with it, a three-cycle
        // on points of its own, and two generators that tie four more points to the first block:
        // orbits of several sizes, factors that overlap and factors that are disjoint. On twenty
        // points the factors of a candidate often move as many points together as there are, so
        // it is formed in one pass; on sixty-four they never do, so it is formed over their union.
        for n in [20, 64] {
            let group = vec![
                perm(n, &[&[0, 1], &[10, 11]]),
                perm(n, &[&[0, 1, 2, 3, 4, 5], &[10, 11, 12, 13, 14, 15]]),
                perm(n, &[&[6, 7, 8]]),
                perm(n, &[&[16, 17], &[18, 19]]),
                perm(n, &[&[2, 3], &[16, 18], &[17, 19]]),
            ];
            let steps = chain_agrees(group, &[0, 1, 2, 6, 16, 3]);
            assert!(
                steps >= 3,
                "on {n} points the chain had generators at {steps} steps only"
            );
        }
    }

    #[test]
    fn the_stabilizer_over_supports_agrees_on_a_models_generators() {
        let lp = machines();
        let gens = generators(&lp, 10.0, &mut SymmetryStop::NotRun, &mut Sizing::default());
        assert!(!gens.is_empty());
        // Every column in turn as the leader: whichever the chain would take is among them.
        let leaders: Vec<usize> = (0..lp.num_cols()).collect();
        assert!(chain_agrees(gens, &leaders) >= 1);
    }

    #[test]
    fn the_support_is_the_points_a_permutation_moves() {
        assert_eq!(
            support(&perm(6, &[&[1, 4], &[2, 5, 3]])),
            vec![1, 2, 3, 4, 5]
        );
        assert!(support(&perm(6, &[])).is_empty());
    }

    /// Three identical machines, two jobs: `x[j][k] = 1` puts job `j` on machine `k`, each job on
    /// one machine, each machine at most one job, opening machine `k` costs `y[k]`.
    fn machines() -> Model {
        let mut b = ModelBuilder::new();
        let x: Vec<Vec<_>> = (0..2)
            .map(|j| {
                (0..3)
                    .map(|k| b.add_var(format!("x{j}{k}"), 0.0, 0.0, 1.0))
                    .collect()
            })
            .collect();
        let y: Vec<_> = (0..3)
            .map(|k| b.add_var(format!("y{k}"), 1.0, 0.0, 1.0))
            .collect();
        for (j, row) in x.iter().enumerate() {
            let terms: Vec<_> = row.iter().map(|&v| (v, 1.0)).collect();
            b.add_constraint(format!("job{j}"), &terms, 1.0, 1.0);
        }
        for k in 0..3 {
            b.add_constraint(
                format!("cap{k}"),
                &[(x[0][k], 1.0), (x[1][k], 1.0), (y[k], -1.0)],
                f64::NEG_INFINITY,
                0.0,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 9];
        lp
    }

    /// The first leader is a job column `x_jk`. It conflicts with its job's other machines (the
    /// job row) and with the other job on its machine (the capacity row), and those three are
    /// fixed to 0; the other job's remaining machines are cut. The second leader, in the
    /// stabilizer that swaps machines 1 and 2, fixes the other job's last machine.
    #[test]
    fn interchangeable_machines_are_found_cut_and_fixed() {
        let lp = machines();
        let mut report = SymmetryReport::OFF;
        let cut = handle(
            &lp,
            10.0,
            false,
            false,
            false,
            false,
            &mut report,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut None,
        )
        .expect("the machines are symmetric");
        assert!(report.generators >= 2, "{report:?}");
        assert_eq!(report.moved_columns, 9);
        assert_eq!(
            (report.leaders, report.cuts, report.fixed),
            (2, 2, 4),
            "{report:?}"
        );
        assert_eq!(cut.num_rows(), lp.num_rows() + report.cuts);
        // Every cut is `x_j − x_l ≤ 0` on two binaries of the same orbit.
        for i in lp.num_rows()..cut.num_rows() {
            assert_eq!(
                (cut.row_lower[i], cut.row_upper[i]),
                (f64::NEG_INFINITY, 0.0)
            );
        }
        // Four job columns are fixed to 0: one job sits on one machine, the other on another.
        let fixed: Vec<usize> = (0..6).filter(|&j| cut.col_upper[j] == 0.0).collect();
        assert_eq!(fixed.len(), 4, "{:?}", cut.col_upper);
        assert!(
            (6..9).all(|j| cut.col_upper[j] == 1.0),
            "no machine column is fixed"
        );
    }

    /// The cell sizes of `p` in start order.
    fn counts(p: &Partition) -> Vec<u32> {
        let mut out = Vec::new();
        let mut s = 0usize;
        while s < p.order.len() {
            let e = p.end[s] as usize;
            out.push((e - s) as u32);
            s = e;
        }
        out
    }

    /// The generator search over copies, as it was before the trail: every individualisation
    /// works on a copy of the partition, and a branch is kept while its cell sizes are the first
    /// path's at that depth. It shares the partition's primitives and the refinement with the
    /// search, and nothing of how the search walks the tree. Returns the generators over the
    /// graph's vertices, in the order found, and the refinements run.
    fn generators_over_copies(g: &Graph) -> (Vec<Vec<u32>>, u64) {
        struct Copies<'g> {
            g: &'g Graph,
            scratch: Scratch,
            queue: Vec<u32>,
            work: u64,
        }
        impl Copies<'_> {
            fn individualized(&mut self, part: &Partition, v: usize) -> Partition {
                let mut next = part.clone();
                let a = next.individualize(v);
                self.queue.clear();
                next.push(a, &mut self.queue);
                refine(
                    self.g,
                    &mut next,
                    &mut self.queue,
                    &mut self.scratch,
                    &mut self.work,
                    &mut Trace::Off,
                );
                next
            }

            fn descend(
                &mut self,
                part: Partition,
                depth: usize,
                path: &[(Partition, Vec<u32>, u32, usize)],
                leaf: &Partition,
            ) -> Option<Vec<u32>> {
                if depth == path.len() {
                    let mut perm = vec![0u32; leaf.order.len()];
                    for (k, &v) in leaf.order.iter().enumerate() {
                        perm[v as usize] = part.order[k];
                    }
                    return self.g.is_automorphism(&perm).then_some(perm);
                }
                let cell: Vec<u32> = part.cell(path[depth].2).to_vec();
                for u in cell {
                    let next = self.individualized(&part, u as usize);
                    let expect = path
                        .get(depth + 1)
                        .map_or_else(|| vec![1; leaf.order.len()], |l| l.1.clone());
                    if counts(&next) != expect {
                        continue;
                    }
                    if let Some(perm) = self.descend(next, depth + 1, path, leaf) {
                        return Some(perm);
                    }
                }
                None
            }
        }
        let mut search = Copies {
            g,
            scratch: Scratch::new(g.len()),
            queue: Vec::new(),
            work: 0,
        };
        let mut root = Partition::from_colours(&g.initial);
        let mut s = 0u32;
        while (s as usize) < g.len() {
            root.push(s, &mut search.queue);
            s = root.end[s as usize];
        }
        search.queue.reverse();
        refine(
            g,
            &mut root,
            &mut search.queue,
            &mut search.scratch,
            &mut search.work,
            &mut Trace::Off,
        );
        // Each level: its partition, its cell sizes, its target cell, the vertex chosen.
        let mut path: Vec<(Partition, Vec<u32>, u32, usize)> = Vec::new();
        let mut current = root;
        while let Some(cell) = current.target() {
            let chosen = current.cell(cell)[0] as usize;
            let next = search.individualized(&current, chosen);
            let sizes = counts(&current);
            path.push((current, sizes, cell, chosen));
            current = next;
        }
        let leaf = current;
        let mut gens: Vec<Vec<u32>> = Vec::new();
        let mut orbits = Orbits::new(g.len());
        for depth in (0..path.len()).rev() {
            let (cell, chosen) = (path[depth].2, path[depth].3);
            let members: Vec<usize> = path[depth]
                .0
                .cell(cell)
                .iter()
                .map(|&v| v as usize)
                .collect();
            for w in members {
                if w == chosen || orbits.find(w) == orbits.find(chosen) {
                    continue;
                }
                let next = search.individualized(&path[depth].0, w);
                let expect = path
                    .get(depth + 1)
                    .map_or(vec![1; g.len()], |l| l.1.clone());
                if counts(&next) != expect {
                    continue;
                }
                if let Some(perm) = search.descend(next, depth + 1, &path, &leaf) {
                    orbits.add(&perm);
                    gens.push(perm);
                }
            }
        }
        (gens, search.work)
    }

    /// `items` items on `machines` interchangeable machines, item `i` of weight `weights[i]`:
    /// `x[i][k]` puts item `i` on machine `k`, each item on at most one machine, each machine's
    /// load at most `cap`. Items of equal weight are interchangeable as well.
    fn loads(weights: &[f64], machines: usize, cap: f64) -> Model {
        let mut b = ModelBuilder::new();
        let x: Vec<Vec<_>> = (0..weights.len())
            .map(|i| {
                (0..machines)
                    .map(|k| b.add_var(format!("x{i}_{k}"), -weights[i], 0.0, 1.0))
                    .collect()
            })
            .collect();
        for (i, row) in x.iter().enumerate() {
            let terms: Vec<_> = row.iter().map(|&v| (v, 1.0)).collect();
            b.add_constraint(format!("item{i}"), &terms, f64::NEG_INFINITY, 1.0);
        }
        for k in 0..machines {
            let terms: Vec<_> = x.iter().zip(weights).map(|(row, &w)| (row[k], w)).collect();
            b.add_constraint(format!("cap{k}"), &terms, f64::NEG_INFINITY, cap);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; weights.len() * machines];
        lp
    }

    /// The search over the trail finds the generators the search over copies finds, in the same
    /// order, and runs no more refinements: on machines that swap, on machines and items that
    /// both swap, on a model with one different cost, and on one with no symmetry.
    #[test]
    fn the_search_over_a_trail_finds_the_generators_of_the_search_over_copies() {
        let mut distinct = machines();
        distinct.obj[6] = 1.5;
        let models = [
            machines(),
            one_job(5),
            distinct,
            loads(&[3.0, 3.0, 2.0, 2.0, 2.0, 1.0], 4, 5.0),
            loads(&[4.0, 3.0, 3.0, 2.0, 1.0, 1.0, 1.0], 3, 6.0),
            loads(&[5.0, 4.0, 3.0, 2.0, 1.0], 6, 7.0),
            loads(&[2.0, 2.0, 2.0, 2.0], 2, 4.0),
        ];
        let mut found = 0;
        for (m, lp) in models.iter().enumerate() {
            let g = Graph::new(lp);
            let (copies, copies_work) = generators_over_copies(&g);
            let want: Vec<Vec<u32>> = copies
                .into_iter()
                .map(|p| p[..g.n].to_vec())
                .filter(|p| p.iter().enumerate().any(|(j, &k)| j != k as usize))
                .collect();
            let mut sizing = Sizing::default();
            let got = generators(lp, 600.0, &mut SymmetryStop::NotRun, &mut sizing);
            assert_eq!(got, want, "model {m}");
            assert!(
                sizing.rounds <= copies_work,
                "model {m}: {} refinements over the trail, {copies_work} over copies",
                sizing.rounds
            );
            found += got.len();
        }
        assert!(found >= 20, "the models are symmetric: {found} generators");
    }

    /// An undo puts back what an individualisation and its refinement changed: the cells, and
    /// the place of every vertex inside its cell. A refinement stopped at a split that differs
    /// from the recorded one leaves nothing queued and is undone the same way.
    #[test]
    fn an_undo_restores_the_partition() {
        let lp = loads(&[3.0, 3.0, 2.0, 2.0, 2.0, 1.0], 4, 5.0);
        let g = Graph::new(&lp);
        let mut scratch = Scratch::new(g.len());
        let mut queue = Vec::new();
        let mut work = 0;
        let mut part = Partition::from_colours(&g.initial);
        let mut s = 0u32;
        while (s as usize) < g.len() {
            part.push(s, &mut queue);
            s = part.end[s as usize];
        }
        queue.reverse();
        refine(
            &g,
            &mut part,
            &mut queue,
            &mut scratch,
            &mut work,
            &mut Trace::Off,
        );
        part.logging = true;
        let same = |a: &Partition, b: &Partition| {
            a.order == b.order && a.pos == b.pos && a.start == b.start && counts(a) == counts(b)
        };
        let cell = part.target().expect("the model is symmetric");
        let members: Vec<u32> = part.cell(cell).to_vec();
        assert!(members.len() >= 2);
        // The first member's refinement, recorded.
        let before = part.clone();
        let mut pieces = Vec::new();
        let a = part.individualize(members[0] as usize);
        part.push(a, &mut queue);
        assert!(refine(
            &g,
            &mut part,
            &mut queue,
            &mut scratch,
            &mut work,
            &mut Trace::Record(&mut pieces)
        ));
        assert!(!pieces.is_empty(), "the refinement split a cell");
        assert!(!same(&part, &before));
        part.undo_to(0);
        assert!(same(&part, &before), "undone");
        assert!(part.trail.is_empty() && part.saved.is_empty());
        // Every member's refinement against that record: it matches or stops, and is undone.
        let mut matched = 0;
        for &v in &members {
            let a = part.individualize(v as usize);
            part.push(a, &mut queue);
            let mut trace = Trace::Match {
                want: &pieces,
                at: 0,
            };
            matched += usize::from(refine(
                &g,
                &mut part,
                &mut queue,
                &mut scratch,
                &mut work,
                &mut trace,
            ));
            assert!(queue.is_empty() && part.queued.iter().all(|&q| !q));
            assert!(scratch.touched.is_empty() && scratch.marked.iter().all(|&m| !m));
            part.undo_to(0);
            assert!(same(&part, &before), "vertex {v} undone");
        }
        assert!(matched >= 1, "the member recorded matches itself");
        // A record that asks for another first piece stops the refinement at once.
        let mut wrong = pieces.clone();
        wrong[0].1 += 1;
        let a = part.individualize(members[0] as usize);
        part.push(a, &mut queue);
        let mut trace = Trace::Match {
            want: &wrong,
            at: 0,
        };
        assert!(!refine(
            &g,
            &mut part,
            &mut queue,
            &mut scratch,
            &mut work,
            &mut trace
        ));
        part.undo_to(0);
        assert!(same(&part, &before));
    }

    /// The machine swaps exchange whole matrix columns (`x0k`, `x1k`, `yk`), so they form one full
    /// orbitope of three columns. Its packing rows are the two job rows: the first job keeps one
    /// machine and the second two, three columns fixed in all. The component's own chain fixes
    /// four (the chain test above), so `handle` passes the orbitope over and keeps the chain.
    #[test]
    fn interchangeable_machines_form_an_orbitope() {
        let lp = machines();
        let gens = generators(&lp, 10.0, &mut SymmetryStop::NotRun, &mut Sizing::default());
        let rows = crate::mip::propagate::RowView::new(&lp);
        let found = find_orbitopes(&gens, &|o| {
            packing_orbitope(&lp, &rows, o).map_or(0, |p| p.root_fixing().len())
        });
        assert_eq!(found.len(), 1);
        let o = &found[0].0;
        assert_eq!((o.cols.len(), o.cols[0].len()), (3, 3));
        let mut report = SymmetryReport::OFF;
        let cut = handle(
            &lp,
            10.0,
            true,
            false,
            false,
            false,
            &mut report,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut None,
        )
        .expect("the machines are symmetric");
        assert_eq!(
            (
                report.orbitopes,
                report.orbitopes_passed,
                report.fixed,
                report.cuts
            ),
            (0, 1, 4, 2),
            "the chain fixes four, the orbitope three: the chain keeps the component ({report:?})"
        );
        assert_eq!(cut.col_upper.iter().filter(|&&u| u == 0.0).count(), 4);
        assert!(
            (6..9).all(|j| cut.col_upper[j] == 1.0),
            "no machine column is fixed"
        );
    }

    /// A generator that is not an involution (a 3-cycle of machines) forms no orbitope.
    #[test]
    fn a_three_cycle_is_no_orbitope() {
        let rotate: Vec<u32> = vec![1, 2, 0, 4, 5, 3, 7, 8, 6];
        assert!(find_orbitopes(&[rotate], &|o| o.cols.len()).is_empty());
    }

    /// `3a + 4b + 5c ≤ 8` forbids `b` and `c` together and nothing else; `−a − b ≥ −1` is
    /// `a + b ≤ 1`; `a + b ≥ 1` forbids nothing; and a continuous column's room counts.
    #[test]
    fn conflicts_are_the_pairs_a_row_forbids() {
        let mut b = ModelBuilder::new();
        let a = b.add_var("a", 0.0, 0.0, 1.0);
        let bb = b.add_var("b", 0.0, 0.0, 1.0);
        let c = b.add_var("c", 0.0, 0.0, 1.0);
        let d = b.add_var("d", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 2.0);
        b.add_constraint(
            "knap",
            &[(a, 3.0), (bb, 4.0), (c, 5.0)],
            f64::NEG_INFINITY,
            8.0,
        );
        b.add_constraint("neg", &[(a, -1.0), (d, -1.0)], -1.0, f64::INFINITY);
        b.add_constraint("cover", &[(bb, 1.0), (d, 1.0)], 1.0, f64::INFINITY);
        // c + d − y ≤ 0 with y up to 2: c and d fit together.
        b.add_constraint(
            "room",
            &[(c, 1.0), (d, 1.0), (y, -1.0)],
            f64::NEG_INFINITY,
            0.0,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
        ];
        let sides = Sides::new(&lp);
        let mut seen = vec![0u32; lp.num_cols()];
        let mut work = 0;
        let mut of = |l: usize, tag: u32| {
            let mut out = Vec::new();
            sides.conflicts(l, |_| true, &mut seen, tag, &mut out, &mut work);
            out.sort_unstable();
            out
        };
        // Columns 0..4 are a, b, c, d.
        assert_eq!(of(0, 1), vec![3]);
        assert_eq!(of(1, 2), vec![2]);
        assert_eq!(of(2, 3), vec![1]);
        assert_eq!(of(3, 4), vec![0]);
    }

    /// A binary with an explicit zero coefficient in a row takes no slot in that row's sides: the
    /// count skips zeros, and filling a slot for one overran the row (a presolve that tightens a
    /// coefficient to zero leaves such an entry).
    #[test]
    fn an_explicit_zero_coefficient_takes_no_side_slot() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("pack", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary, VarType::Binary];
        // A second row, holding only an explicit zero on y: column y gets the entry (row 1, 0.0).
        lp.row_lower.push(f64::NEG_INFINITY);
        lp.row_upper.push(1.0);
        lp.row_names.push("zero".into());
        let at = lp.col_ptr[2];
        lp.row_idx.insert(at, 1);
        lp.val.insert(at, 0.0);
        lp.col_ptr[2] += 1;
        let sides = Sides::new(&lp);
        let mut seen = vec![0u32; lp.num_cols()];
        let mut out = Vec::new();
        sides.conflicts(0, |_| true, &mut seen, 1, &mut out, &mut 0);
        assert_eq!(out, vec![1], "the packing row still pairs x with y");
    }

    /// One job on `k` interchangeable machines: `x_k` puts the job on machine `k`, opening it costs
    /// `y_k`. The machine swaps form one orbitope of `k` two-row columns with one packing row (the
    /// job row), whose root fixing fixes `k − 1` job columns; the component's chain fixes the same
    /// `k − 1` (the job row's conflicts) and cuts the rest, so the orbitope fixes no less and takes
    /// the component.
    fn one_job(k: usize) -> Model {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..k)
            .map(|m| b.add_var(format!("x{m}"), 0.0, 0.0, 1.0))
            .collect();
        let y: Vec<_> = (0..k)
            .map(|m| b.add_var(format!("y{m}"), 1.0, 0.0, 1.0))
            .collect();
        let terms: Vec<_> = x.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint("job", &terms, 1.0, 1.0);
        for m in 0..k {
            b.add_constraint(
                format!("cap{m}"),
                &[(x[m], 1.0), (y[m], -1.0)],
                f64::NEG_INFINITY,
                0.0,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2 * k];
        lp
    }

    #[test]
    fn an_orbitope_that_fixes_no_less_than_its_chain_keeps_the_component() {
        let lp = one_job(3);
        let gens = generators(&lp, 10.0, &mut SymmetryStop::NotRun, &mut Sizing::default());
        let rows = crate::mip::propagate::RowView::new(&lp);
        let found = find_orbitopes(&gens, &|o| {
            packing_orbitope(&lp, &rows, o).map_or(0, |p| p.root_fixing().len())
        });
        assert_eq!(found.len(), 1);
        let (o, comp) = &found[0];
        let orbitope_fixed = packing_orbitope(&lp, &rows, o)
            .expect("the job row is a packing row")
            .root_fixing()
            .len();
        let own: Vec<Vec<u32>> = comp.iter().map(|&t| gens[t].clone()).collect();
        let far = Instant::now() + Duration::from_secs(10);
        let chain_fixed = schreier_sims(&lp, own, far, Leaders::Integer).fixed.len();
        assert!(
            orbitope_fixed >= chain_fixed,
            "orbitope {orbitope_fixed}, chain {chain_fixed}"
        );
        let mut report = SymmetryReport::OFF;
        let mut taken = Vec::new();
        let model = handle(
            &lp,
            10.0,
            true,
            false,
            false,
            false,
            &mut report,
            &mut taken,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut None,
        );
        assert_eq!(
            (
                report.orbitopes,
                report.orbitopes_passed,
                report.orbitope_fixed,
                report.cuts
            ),
            (1, 0, orbitope_fixed, 0),
            "{report:?}"
        );
        // The orbitope is handed to the node propagation and changes no bound of the model: with
        // no chain beside it, the model comes back as given.
        assert!(orbitope_fixed > 0, "the triangle fixes a column");
        assert!(
            model.is_none(),
            "an orbitope alone changes nothing in the model"
        );
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].root_fixing().len(), orbitope_fixed);
    }

    /// `bins` identical bins for items of `sizes`: `x[i][k]` puts item `i` in bin `k`, each item
    /// in one bin, and bin `k`'s continuous `load[k]` is the size it holds, at most `cap`.
    fn loaded_bins(sizes: &[f64], bins: usize, cap: f64) -> Model {
        let mut b = ModelBuilder::new();
        let x: Vec<Vec<_>> = (0..sizes.len())
            .map(|i| {
                (0..bins)
                    .map(|k| b.add_var(format!("x{i}_{k}"), 0.0, 0.0, 1.0))
                    .collect()
            })
            .collect();
        let load: Vec<_> = (0..bins)
            .map(|k| b.add_var(format!("load{k}"), 1.0, 0.0, cap))
            .collect();
        for (i, row) in x.iter().enumerate() {
            let terms: Vec<_> = row.iter().map(|&v| (v, 1.0)).collect();
            b.add_constraint(format!("item{i}"), &terms, 1.0, 1.0);
        }
        for k in 0..bins {
            let mut terms: Vec<_> = (0..sizes.len()).map(|i| (x[i][k], sizes[i])).collect();
            terms.push((load[k], -1.0));
            b.add_constraint(format!("load{k}"), &terms, 0.0, 0.0);
        }
        let mut lp = b.build().unwrap();
        let n = sizes.len() * bins;
        lp.col_type = (0..n + bins)
            .map(|j| {
                if j < n {
                    VarType::Binary
                } else {
                    VarType::Continuous
                }
            })
            .collect();
        lp
    }

    /// Four interchangeable bins with a continuous load each: the bin swaps move the items'
    /// binaries and the loads together, so with `leaders_not_binary` the chain's leaders are
    /// loads. Three leaders order the four loads with six cuts, no binary is cut or fixed, and
    /// with orbital fixing asked for the chain is still written and no generator goes to the
    /// nodes. Without it no load leads.
    #[test]
    fn a_symmetry_that_moves_continuous_columns_is_ordered_on_them() {
        let lp = loaded_bins(&[4.0, 3.0, 3.0, 2.0, 2.0], 4, 6.0);
        let n = 5 * 4;
        let mut over_binaries = SymmetryReport::OFF;
        let _ = handle(
            &lp,
            10.0,
            false,
            false,
            false,
            false,
            &mut over_binaries,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut None,
        );
        assert!(over_binaries.generators >= 3, "{over_binaries:?}");
        assert_eq!(over_binaries.leaders_not_binary, 0, "{over_binaries:?}");
        for orbital in [false, true] {
            let mut report = SymmetryReport::OFF;
            let mut gens = Vec::new();
            let mut offer = None;
            let model = handle(
                &lp,
                10.0,
                false,
                false,
                orbital,
                true,
                &mut report,
                &mut Vec::new(),
                &mut Vec::new(),
                &mut gens,
                &mut offer,
            )
            .expect("the chain is written into the model");
            assert!(report.generators >= 3, "{report:?}");
            assert_eq!(
                (
                    report.leaders,
                    report.leaders_not_binary,
                    report.cuts,
                    report.fixed
                ),
                (3, 3, 6, 0),
                "{report:?}"
            );
            assert!(gens.is_empty() && offer.is_none(), "orbital {orbital}");
            assert_eq!(report.orbital, 0);
            assert_eq!(model.num_rows(), lp.num_rows() + 6);
            assert_eq!(model.col_upper, lp.col_upper);
            // Every cut is `load_j − load_l ≤ 0` between two loads, and the six cover every pair.
            let mut pairs = std::collections::BTreeSet::new();
            for r in lp.num_rows()..model.num_rows() {
                let cols: Vec<usize> = (0..model.num_cols())
                    .filter(|&j| {
                        (model.col_ptr[j]..model.col_ptr[j + 1]).any(|e| model.row_idx[e] == r)
                    })
                    .collect();
                assert_eq!(cols.len(), 2, "row {r}");
                assert!(cols.iter().all(|&j| j >= n), "row {r} cuts a binary");
                assert_eq!(model.row_upper[r], 0.0);
                pairs.insert((cols[0], cols[1]));
            }
            assert_eq!(pairs.len(), 6);
        }
    }

    /// The split is by component: generators that swap two loaded bins go to the chain led by
    /// the loads, and a generator that swaps two binaries no load is tied to stays with the rest.
    #[test]
    fn generators_are_split_by_whether_their_component_moves_a_column_that_is_not_binary() {
        let mut b = ModelBuilder::new();
        let x0 = b.add_var("x0", 1.0, 0.0, 1.0);
        let x1 = b.add_var("x1", 1.0, 0.0, 1.0);
        let l0 = b.add_var("l0", 0.0, 0.0, 5.0);
        let l1 = b.add_var("l1", 0.0, 0.0, 5.0);
        let z0 = b.add_var("z0", 2.0, 0.0, 1.0);
        let z1 = b.add_var("z1", 2.0, 0.0, 1.0);
        b.add_constraint("a", &[(x0, 3.0), (l0, -1.0)], 0.0, 0.0);
        b.add_constraint("b", &[(x1, 3.0), (l1, -1.0)], 0.0, 0.0);
        b.add_constraint("c", &[(z0, 1.0), (z1, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
        ];
        let blocks = perm(6, &[&[0, 1], &[2, 3]]);
        let twins = perm(6, &[&[4, 5]]);
        let (led, rest) = split_by_leaders(&lp, vec![twins.clone(), blocks.clone()]);
        assert_eq!(led, vec![blocks]);
        assert_eq!(rest, vec![twins]);
    }

    /// With orbital fixing asked for, the chain is built and offered beside the generators, and
    /// nothing of it is written into the model: the search's root keeps one of the two.
    #[test]
    fn a_chain_offered_beside_orbital_fixing_is_not_written_into_the_model() {
        let lp = machines();
        let mut written = SymmetryReport::OFF;
        let model = handle(
            &lp,
            10.0,
            false,
            false,
            false,
            false,
            &mut written,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut None,
        )
        .expect("the machines are symmetric");
        let mut report = SymmetryReport::OFF;
        let mut gens = Vec::new();
        let mut offer = None;
        let none = handle(
            &lp,
            10.0,
            false,
            false,
            true,
            false,
            &mut report,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut gens,
            &mut offer,
        );
        assert!(none.is_none(), "the model stays as given");
        let offer = offer.expect("the chain is offered");
        assert_eq!(gens.len(), report.generators);
        assert_eq!(report.orbital, gens.len());
        assert_eq!(
            (offer.cuts.len(), offer.fixed.len()),
            (written.cuts, written.fixed)
        );
        assert!(written.cuts + written.fixed > 0, "{written:?}");
        // The offer is the chain the other call wrote: its rows after the model's, its fixings
        // as upper bounds of 0.
        assert_eq!(model.num_rows(), lp.num_rows() + offer.cuts.len());
        for &j in &offer.fixed {
            assert_eq!(model.col_upper[j], 0.0);
            assert!(lp.col_upper[j] > 0.0);
        }
    }

    /// With machine 0's opening cost raised, machines 1 and 2 still swap and so do the two
    /// identical jobs, but nothing moves machine 0 onto another machine: `y0` is fixed by every
    /// generator, and machine 0's job columns `x00`, `x10` map only onto each other.
    #[test]
    fn one_different_cost_breaks_the_symmetry() {
        let mut lp = machines();
        lp.obj[6] = 1.5;
        let mut report = SymmetryReport::OFF;
        let cut = handle(
            &lp,
            10.0,
            false,
            false,
            false,
            false,
            &mut report,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut None,
        );
        let gens = generators(&lp, 10.0, &mut SymmetryStop::NotRun, &mut Sizing::default());
        assert!(!gens.is_empty());
        for generator in &gens {
            assert_eq!(generator[6], 6, "y0 is fixed by every generator");
            for k in [0usize, 3] {
                assert!(
                    [0u32, 3].contains(&generator[k]),
                    "machine 0's job columns stay on machine 0"
                );
            }
        }
        assert!(cut.is_some() && report.generators >= 1);
    }

    /// Distinct opening costs on all three machines and distinct job costs: no symmetry left.
    #[test]
    fn an_asymmetric_model_finds_nothing() {
        let mut lp = machines();
        lp.obj[6] = 1.5;
        lp.obj[7] = 1.25;
        for k in 3..6 {
            lp.obj[k] = 0.5; // job 1 costs more than job 0 on every machine
        }
        let mut report = SymmetryReport::OFF;
        assert!(
            handle(
                &lp,
                10.0,
                false,
                false,
                false,
                false,
                &mut report,
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
                &mut None
            )
            .is_none()
        );
        assert_eq!(report.generators, 0);
        assert_eq!(report.cuts, 0);
    }

    #[test]
    fn a_non_automorphism_is_refused() {
        let lp = machines();
        let g = Graph::new(&lp);
        let mut perm: Vec<u32> = (0..g.len() as u32).collect();
        // Swap x00 and x01 alone: their machine rows are not swapped, so an edge breaks.
        perm.swap(0, 1);
        assert!(!g.is_automorphism(&perm));
        // Swapping machines 0 and 1 whole (x00↔x01, x10↔x11, y0↔y1, cap0↔cap1) is one.
        let mut whole: Vec<u32> = (0..g.len() as u32).collect();
        whole.swap(0, 1);
        whole.swap(3, 4);
        whole.swap(6, 7);
        let (cap0, cap1) = (lp.num_cols() + 2, lp.num_cols() + 3);
        whole.swap(cap0, cap1);
        assert!(g.is_automorphism(&whole));
    }
}
