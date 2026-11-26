//! **Conflict analysis** from node LPs: a node whose LP proves it holds nothing better than the
//! incumbent leaves a *dual proof*, a linear row learned for the rest of the search (Achterberg
//! 2007, *Conflict analysis in mixed integer programming*; Witzig, Berthold & Heinz 2017,
//! *Experiments with conflict analysis in mixed integer programming*; Witzig, Berthold & Heinz
//! 2021, *Computational aspects of infeasibility analysis in mixed integer programming*).
//!
//! **The proof.** Any multipliers `y` on the relaxation's rows `L ≤ Ax ≤ U` give a row every
//! point of the relaxation satisfies: `yᵀAx ≥ Σ_{yᵢ>0} yᵢLᵢ + Σ_{yᵢ<0} yᵢUᵢ`. The node's box
//! enters nowhere, so the row holds at every node. Two node endings supply multipliers that make
//! the row fail over the node's box:
//! * an **infeasible** node LP, through its Farkas ray: the aggregated row alone cannot hold in
//!   the box;
//! * a node LP whose bound reaches the **cutoff**, through its row duals: adding the objective's
//!   row `cᵀx ≤ C` (in the minimisation key, `C` the cutoff) leaves `(c − Aᵀy)ᵀx ≤ C − yᵀb`, the
//!   reduced costs over the box, which no point of the box beating the incumbent satisfies. The
//!   row is kept with `C` as a parameter: the cutoff only falls, so reading the current one makes
//!   the row stronger and never wrong for a point that improves the incumbent.
//!
//! The row is stated as `Σ gⱼxⱼ ≤ h + w·C` (`w = 0` for an infeasibility proof), its
//! right-hand side loosened by what the tolerances let a feasible point violate the aggregated rows
//! by, and refused unless it proves the node it came from empty. A coefficient far below the
//! row's largest is moved to the right-hand side at its global bound. A row longer than both
//! [`MAX_LEN_SHARE`] of the columns and [`MIN_MAX_LEN`] is refused. With
//! `Options::conflict_shorten` it is first shortened to the columns whose bounds the node
//! changed: every other column goes to the right-hand side at the global bound the row leans
//! on, which leaves what the row proves at its node as it was (the weakening of dual proofs in
//! Witzig, Berthold & Heinz 2021), and it is refused only when still too long. The row is scaled
//! to a largest coefficient of 1.
//!
//! **Using it.** The learned rows are a constraint kind of the node propagation
//! ([`ConflictKind`]), shared by every racer through the search's pool ([`SharedProofs`]). Each is
//! propagated as a linear row (a node it proves empty is pruned before its LP, a column it bounds
//! is tightened), and **ages**: every node at which it neither tightens nor prunes adds one. The
//! kind holds at most [`MAX_INFEASIBLE`] infeasibility proofs and [`MAX_CUTOFF`] cutoff proofs,
//! and at most as many nonzeros as the model; a new row evicts the oldest-aged one of its class,
//! and a row older than [`AGE_LIMIT`] is dropped.
//!
//! A learned row is implied by the relaxation's rows (and the cutoff), so what it removes from a
//! box is what the box's LP would have refused anyway: it saves the LP solve and its subtree, and
//! cannot remove a point the rows keep.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::lp::Model;
use crate::lp::compensated::Compensated;

use crate::mip::propagate::{
    Infeasible, LEARNED_REASON, NO_MOVE, NO_REASON, NodeBox, ROUNDING_REL, RowView, Tolerances,
    activity, propagate_row,
};

/// A multiplier whose product with its row's largest coefficient is below this is noise and is
/// dropped before the aggregation: the noise floor the LP's own Farkas certificate holds its ray
/// to.
const SMALL_MULTIPLIER: f64 = 1e-9;

/// A proof coefficient below this share of the proof's largest is moved to the right-hand side at
/// the column's global bound. Provisional, not fitted: a relative noise floor.
const SMALL_COEF_REL: f64 = 1e-9;

/// The longest proof kept, as a share of the model's columns. Provisional, not fitted: the field's
/// published default for a conflict's length (the same share SCIP uses).
pub const MAX_LEN_SHARE: f64 = 0.15;

/// The longest proof kept on a small model: a short row is cheap to propagate whatever the
/// model's width. Provisional, not fitted: a round number.
pub const MIN_MAX_LEN: usize = 30;

/// The infeasibility proofs a racer's kind holds. Provisional, not fitted: the size of SCIP's
/// store of proofs from infeasible LPs.
pub const MAX_INFEASIBLE: usize = 100;

/// The cutoff proofs a racer's kind holds. Provisional, not fitted: the size of SCIP's store of
/// proofs from LPs that exceed the cutoff.
pub const MAX_CUTOFF: usize = 75;

/// The clauses a racer's kind holds. Provisional, not fitted: a round number that keeps a node's
/// pass over them small beside its LP.
pub const MAX_CLAUSES: usize = 1_000;

/// Nodes a learned row may go without tightening a bound or pruning before it is dropped.
/// Provisional, not fitted: a bound on what an idle row costs every node.
pub const AGE_LIMIT: u32 = 1_000;

/// The proofs the search's pool keeps for racers that have not read them yet: a racer more than
/// this many proofs behind skips the oldest.
pub const SHARED_KEPT: usize = 4 * (MAX_INFEASIBLE + MAX_CUTOFF + MAX_CLAUSES);

/// What conflict analysis did over a search ([`crate::mip::Options::conflict_analysis`]); all
/// zero when it did not run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConflictReport {
    /// Proofs learned from infeasible node LPs.
    pub learned_infeasible: u64,
    /// Proofs learned from node LPs whose bound reached the cutoff.
    pub learned_cutoff: u64,
    /// Node LPs whose multipliers gave no proof: none that proves the node empty, or one too long.
    pub refused: u64,
    /// Nodes a learned row proved empty before their LP.
    pub prunes: u64,
    /// Bounds learned rows tightened at the nodes.
    pub tightenings: u64,
    /// Learned rows dropped for age or evicted for a newer one.
    pub dropped: u64,
    /// Clauses learned by resolving a proof of a node's emptiness through its moves.
    pub learned_clauses: u64,
    /// Resolutions that gave no clause: too long, or over a column that is not binary.
    pub refused_clauses: u64,
    /// Dual proofs resolved through the rows that set the bounds they read at the node ([`Explainer::resolve_moves`]).
    pub resolved: u64,
}

impl ConflictReport {
    /// Add another racer's counts.
    pub fn add(&mut self, other: &ConflictReport) {
        self.learned_infeasible += other.learned_infeasible;
        self.learned_cutoff += other.learned_cutoff;
        self.refused += other.refused;
        self.prunes += other.prunes;
        self.tightenings += other.tightenings;
        self.dropped += other.dropped;
        self.learned_clauses += other.learned_clauses;
        self.refused_clauses += other.refused_clauses;
        self.resolved += other.resolved;
    }
}

/// A learned row `Σ vals·x[cols] ≤ rhs + cutoff_weight·C`, `C` the cutoff in the minimisation key.
#[derive(Debug, Clone, PartialEq)]
pub struct Proof {
    pub cols: Vec<u32>,
    pub vals: Vec<f64>,
    pub rhs: f64,
    /// `0` for an infeasibility proof; the scale the row was divided by for a cutoff proof.
    pub cutoff_weight: f64,
    pub class: Class,
}

/// What a learned row came from; each class has its own share of the kind
/// ([`ConflictKind::insert`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// A dual proof from an infeasible node LP.
    Infeasible,
    /// A dual proof from a node LP whose bound reached the cutoff.
    Cutoff,
    /// A clause over binaries a proof resolved to ([`Explainer`]).
    Clause,
}

impl Class {
    /// The rows of this class a racer's kind holds.
    #[must_use]
    pub fn cap(self) -> usize {
        match self {
            Class::Infeasible => MAX_INFEASIBLE,
            Class::Cutoff => MAX_CUTOFF,
            Class::Clause => MAX_CLAUSES,
        }
    }
}

impl Proof {
    /// Whether the row reads the cutoff: a proof from a node LP whose bound reached it.
    #[must_use]
    pub fn from_cutoff(&self) -> bool {
        self.class == Class::Cutoff
    }

    /// The right-hand side under cutoff `cutoff`: `+∞` for a cutoff proof while there is none.
    #[must_use]
    pub fn rhs_at(&self, cutoff: f64) -> f64 {
        if self.cutoff_weight > 0.0 {
            self.rhs + self.cutoff_weight * cutoff
        } else {
            self.rhs
        }
    }
}

/// Why a node LP left no proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// The multipliers aggregate no row that proves the node empty: a side they need is
    /// infinite, or the row holds somewhere in the box once the tolerances are allowed for.
    NoProof,
    /// The proof is longer than both [`MAX_LEN_SHARE`] of the columns and [`MIN_MAX_LEN`], also
    /// over the columns whose bounds the node changed alone.
    TooLong,
    /// A clause would name a bound of a column that is not binary.
    NotBinary,
}

/// Derives proofs from node LPs. One per racer: it keeps the scratch the derivation reuses.
#[derive(Debug, Default)]
pub struct Analyzer {
    /// `Aᵀy`, one entry per column.
    z: Vec<f64>,
    /// Each row's largest coefficient magnitude, for the relaxation of `row_max_of`.
    row_max: Vec<f64>,
    /// The `(rows, nonzeros)` of the relaxation `row_max` was read from.
    row_max_of: (usize, usize),
    /// Whether a proof that is too long is shortened to the columns whose bounds the node
    /// changed before it is refused ([`Options::conflict_shorten`](crate::mip::Options)).
    pub shorten: bool,
}

impl Analyzer {
    #[must_use]
    pub fn new() -> Self {
        Analyzer::default()
    }

    /// The proof an infeasible node LP's Farkas ray `ray` gives over `lp` (the relaxation the
    /// node solved), checked against the node's box `nb`. `global_lo`/`global_hi` are the
    /// columns' bounds at every node.
    ///
    /// # Errors
    /// [`Refusal`] when the ray proves nothing over the box, or the proof is too long.
    pub fn infeasible(
        &mut self,
        lp: &Model,
        ray: &[f64],
        nb: &NodeBox,
        global: (&[f64], &[f64]),
        tol: Tolerances,
    ) -> Result<Proof, Refusal> {
        self.derive(lp, ray, None, nb, global, tol)
    }

    /// The proof a node LP whose bound reached the cutoff `cutoff` gives from its row duals
    /// `duals` over `lp` (the relaxation the node solved), the objective read in the key
    /// `dir · (cᵀx + c₀)`, checked against the node's box `nb`.
    ///
    /// # Errors
    /// [`Refusal`] when the duals prove nothing over the box, or the proof is too long.
    #[allow(clippy::too_many_arguments)]
    pub fn cutoff(
        &mut self,
        lp: &Model,
        duals: &[f64],
        dir: f64,
        cutoff: f64,
        nb: &NodeBox,
        global: (&[f64], &[f64]),
        tol: Tolerances,
    ) -> Result<Proof, Refusal> {
        if !cutoff.is_finite() {
            return Err(Refusal::NoProof);
        }
        self.derive(lp, duals, Some((dir, cutoff)), nb, global, tol)
    }

    /// Aggregate `lp`'s rows with `y`, in whichever orientation proves the box `nb` empty, with
    /// the objective's row added when `objective` is `Some((dir, cutoff))`.
    fn derive(
        &mut self,
        lp: &Model,
        y: &[f64],
        objective: Option<(f64, f64)>,
        nb: &NodeBox,
        (global_lo, global_hi): (&[f64], &[f64]),
        tol: Tolerances,
    ) -> Result<Proof, Refusal> {
        let (n, m) = (lp.num_cols(), lp.num_rows());
        if y.len() != m {
            return Err(Refusal::NoProof);
        }
        self.read_row_max(lp);
        let y_at = |i: usize| -> f64 {
            let yi = y[i];
            if (yi * self.row_max[i]).abs() <= SMALL_MULTIPLIER || !yi.is_finite() {
                0.0
            } else {
                yi
            }
        };
        // z = Aᵀy over the columns, compensated.
        self.z.clear();
        self.z.resize(n, 0.0);
        for j in 0..n {
            let mut acc = Compensated::default();
            for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let yi = y_at(lp.row_idx[k]);
                if yi != 0.0 {
                    acc.add(lp.val[k] * yi);
                }
            }
            self.z[j] = acc.value();
        }
        let max_len = ((MAX_LEN_SHARE * n as f64).ceil() as usize).max(MIN_MAX_LEN);
        let mut too_long = false;
        for s in [1.0f64, -1.0] {
            // (s·y)ᵀAx ≥ β, β from the side each multiplier's sign leans on; τ is what the
            // feasibility tolerance lets a feasible point violate the aggregated rows by.
            let mut beta = Compensated::default();
            let mut tau = 0.0f64;
            let mut finite = true;
            for i in 0..m {
                let yi = s * y_at(i);
                if yi == 0.0 {
                    continue;
                }
                let side = if yi > 0.0 {
                    lp.row_lower[i]
                } else {
                    lp.row_upper[i]
                };
                if !side.is_finite() {
                    finite = false;
                    break;
                }
                beta.add(yi * side);
                tau += yi.abs() * tol.feas * side.abs().max(1.0);
            }
            if !finite {
                continue;
            }
            // Σ gⱼxⱼ ≤ h + w·C, with g = w·c_key − s·z and h = −β + τ − w·c₀_key.
            let (w, dir, cutoff) = match objective {
                Some((dir, cutoff)) => (1.0, dir, cutoff),
                None => (0.0, 1.0, 0.0),
            };
            let mut h = Compensated::default();
            h.add(-beta.value());
            h.add(tau);
            h.add(-w * dir * lp.obj_offset);
            let coef = |j: usize| w * dir * lp.obj[j] - s * self.z[j];
            let mag = (0..n).map(|j| coef(j).abs()).fold(0.0f64, f64::max);
            if mag == 0.0 || !mag.is_finite() {
                continue;
            }
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            for j in 0..n {
                let g = coef(j);
                if g == 0.0 {
                    continue;
                }
                if g.abs() <= SMALL_COEF_REL * mag {
                    // gⱼxⱼ ≥ min over the global box: dropped into the right-hand side.
                    let low = if g > 0.0 {
                        g * global_lo[j]
                    } else {
                        g * global_hi[j]
                    };
                    if low.is_finite() {
                        h.add(-low);
                        continue;
                    }
                }
                cols.push(u32::try_from(j).expect("column index outgrew u32"));
                vals.push(g);
            }
            let mut mag = mag;
            if cols.len() > max_len && self.shorten {
                // Too long as it stands: keep the columns whose bounds this node changed. A
                // column whose bound on the side the row leans on is its global bound adds the
                // same to the row's least activity here as at any node, so it goes to the
                // right-hand side at that bound. The row left is implied by the proof and the
                // global bounds, and proves this node empty exactly as the proof did; it is
                // weaker only where another node tightens a column that was moved.
                let (lo, hi) = (nb.lower(), nb.upper());
                let mut kept = 0;
                for at in 0..cols.len() {
                    let (j, g) = (cols[at] as usize, vals[at]);
                    let (global, here) = if g > 0.0 {
                        (global_lo[j], lo[j])
                    } else {
                        (global_hi[j], hi[j])
                    };
                    if here == global && global.is_finite() {
                        h.add(-g * global);
                    } else {
                        cols[kept] = cols[at];
                        vals[kept] = g;
                        kept += 1;
                    }
                }
                cols.truncate(kept);
                vals.truncate(kept);
                if cols.is_empty() {
                    too_long = true;
                    continue;
                }
                mag = vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            }
            if cols.len() > max_len {
                too_long = true;
                continue;
            }
            let rhs = h.value() + w * cutoff;
            // Refused unless the box breaks it past the slack propagation would allow it.
            let act = activity(nb, &cols, &vals);
            let min = act.min();
            let slack = tol.feas * rhs.abs().max(1.0) + ROUNDING_REL * (act.mag_min + rhs.abs());
            if min.is_nan() || min <= rhs + slack {
                continue;
            }
            let scale = 1.0 / mag;
            for v in &mut vals {
                *v *= scale;
            }
            return Ok(Proof {
                cols,
                vals,
                rhs: h.value() * scale,
                cutoff_weight: w * scale,
                class: if objective.is_some() {
                    Class::Cutoff
                } else {
                    Class::Infeasible
                },
            });
        }
        Err(if too_long {
            Refusal::TooLong
        } else {
            Refusal::NoProof
        })
    }

    /// Read each row's largest coefficient magnitude, unless `lp`'s were read last.
    fn read_row_max(&mut self, lp: &Model) {
        let shape = (lp.num_rows(), lp.nnz());
        if self.row_max_of == shape && self.row_max.len() == shape.0 {
            return;
        }
        self.row_max_of = shape;
        self.row_max.clear();
        self.row_max.resize(shape.0, 0.0);
        for (&i, &a) in lp.row_idx.iter().zip(&lp.val) {
            let a = a.abs();
            if a > self.row_max[i] {
                self.row_max[i] = a;
            }
        }
    }
}

/// The proofs every racer of a search has learned, for the others to read. A racer publishes
/// each proof it learns and reads the ones published since its last read at its next node; the
/// pool keeps the newest [`SHARED_KEPT`].
#[derive(Debug, Default)]
pub struct SharedProofs {
    kept: Mutex<VecDeque<Arc<Proof>>>,
    /// Proofs published so far: a racer that has read `k` of them has the rest to read.
    published: AtomicU64,
}

impl SharedProofs {
    /// Publish `proof` to every racer.
    pub fn publish(&self, proof: Proof) {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.len() == SHARED_KEPT {
            kept.pop_front();
        }
        kept.push_back(Arc::new(proof));
        self.published.fetch_add(1, Ordering::Release);
    }

    /// Proofs published so far.
    #[must_use]
    pub fn published(&self) -> u64 {
        self.published.load(Ordering::Acquire)
    }

    /// Append the proofs published after the first `read` to `out`, and return how many have
    /// been published: the caller's next `read`. Proofs no longer kept are skipped.
    pub fn read_since(&self, read: u64, out: &mut Vec<Arc<Proof>>) -> u64 {
        let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let total = self.published.load(Ordering::Acquire);
        let fresh = usize::try_from(total.saturating_sub(read))
            .unwrap_or(usize::MAX)
            .min(kept.len());
        out.extend(kept.iter().skip(kept.len() - fresh).cloned());
        total
    }
}

/// The learned rows as a constraint kind of the node propagation: every row is propagated once
/// at each node ([`start_node`](Self::start_node)), and again whenever another kind moved the
/// box since. The rows are stored flat, in the order they were learned; a bound a row moves is
/// logged with the row as its reason ([`LEARNED_REASON`]), so conflict analysis can resolve
/// through it.
#[derive(Debug)]
pub struct ConflictKind {
    /// Row `r`'s entries are `cols[starts[r]..starts[r + 1]]`, with `vals` beside them.
    starts: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<f64>,
    rhs: Vec<f64>,
    cutoff_weight: Vec<f64>,
    class: Vec<Class>,
    /// Nodes since the row last tightened a bound or pruned.
    age: Vec<u32>,
    /// The cutoff the rows read ([`set_cutoff`](Self::set_cutoff)).
    cutoff: f64,
    /// Whether the next pass is a node's first: it ages the rows.
    node_pass: bool,
    /// How far into the box's change log the last pass read, and under which load.
    seen: usize,
    generation: u64,
    /// The most nonzeros the rows may hold together: the model's.
    max_nnz: usize,
    /// Nodes the rows proved empty, bounds they tightened, rows dropped, over the kind's life.
    pub prunes: u64,
    pub tightenings: u64,
    pub dropped: u64,
}

impl ConflictKind {
    /// An empty kind over a model of `nnz` nonzeros.
    #[must_use]
    pub fn new(nnz: usize) -> Self {
        ConflictKind {
            starts: vec![0],
            cols: Vec::new(),
            vals: Vec::new(),
            rhs: Vec::new(),
            cutoff_weight: Vec::new(),
            class: Vec::new(),
            age: Vec::new(),
            cutoff: f64::INFINITY,
            node_pass: false,
            seen: 0,
            generation: u64::MAX,
            max_nnz: nnz.max(1),
            prunes: 0,
            tightenings: 0,
            dropped: 0,
        }
    }

    /// Rows held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rhs.len()
    }

    /// Whether no row is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rhs.is_empty()
    }

    /// Row `r` as `Σ vals·x[cols] ≤ rhs`, at the cutoff the rows read now.
    #[must_use]
    pub fn row(&self, r: usize) -> (&[u32], &[f64], f64) {
        let (s, e) = (self.starts[r], self.starts[r + 1]);
        (&self.cols[s..e], &self.vals[s..e], self.rhs_of(r))
    }

    fn rhs_of(&self, r: usize) -> f64 {
        if self.cutoff_weight[r] > 0.0 {
            self.rhs[r] + self.cutoff_weight[r] * self.cutoff
        } else {
            self.rhs[r]
        }
    }

    /// Learn `proof`: the oldest-aged row of its class makes room while the class is full or the
    /// rows' nonzeros would pass the model's. A proof longer than the model is not kept.
    pub fn insert(&mut self, proof: &Proof) {
        let len = proof.cols.len();
        if len > self.max_nnz {
            return;
        }
        let class = proof.class;
        let cap = class.cap();
        loop {
            let held = self.class.iter().filter(|&&c| c == class).count();
            let room = held < cap && self.cols.len() + len <= self.max_nnz;
            if room {
                break;
            }
            // The oldest-aged row of the class, or of any class when the nonzeros are short.
            let pick = (0..self.len())
                .filter(|&r| held < cap || self.class[r] == class)
                .max_by_key(|&r| (self.age[r], std::cmp::Reverse(r)));
            match pick {
                Some(r) => self.remove(r),
                None => return,
            }
        }
        self.cols.extend_from_slice(&proof.cols);
        self.vals.extend_from_slice(&proof.vals);
        self.starts.push(self.cols.len());
        self.rhs.push(proof.rhs);
        self.cutoff_weight.push(proof.cutoff_weight);
        self.class.push(class);
        self.age.push(0);
    }

    /// Drop row `r`, keeping the others in order.
    fn remove(&mut self, r: usize) {
        let (s, e) = (self.starts[r], self.starts[r + 1]);
        self.cols.drain(s..e);
        self.vals.drain(s..e);
        self.starts.remove(r + 1);
        for start in &mut self.starts[r + 1..] {
            *start -= e - s;
        }
        self.rhs.remove(r);
        self.cutoff_weight.remove(r);
        self.class.remove(r);
        self.age.remove(r);
        self.dropped += 1;
    }

    /// The cutoff the cutoff proofs read, in the minimisation key: `+∞` while there is none.
    pub fn set_cutoff(&mut self, cutoff: f64) {
        self.cutoff = cutoff;
    }

    /// A node's box is about to be propagated: the rows older than [`AGE_LIMIT`] are dropped
    /// (here, before any row moves a bound, so the reasons the node logs name rows that stay),
    /// and the next pass propagates every row and ages the idle ones.
    pub fn start_node(&mut self) {
        let mut r = 0;
        while r < self.len() {
            if self.age[r] > AGE_LIMIT {
                self.remove(r);
            } else {
                r += 1;
            }
        }
        self.node_pass = true;
    }

    /// Take every change the box logged as read: the box was restored to one the rows had
    /// already been propagated over ([`NodeBox::undo_to`]).
    pub fn skip_changes(&mut self, nb: &NodeBox) {
        self.generation = nb.generation();
        self.seen = nb.changed().len();
    }

    /// Propagate the rows over `nb` once — every row at a node's first pass, else only when the
    /// box moved since the last pass — spending `work` row nonzeros.
    ///
    /// # Errors
    /// [`Infeasible`] when a row cannot hold in the box; the box names it as `failed`.
    pub fn propagate(
        &mut self,
        nb: &mut NodeBox,
        tol: Tolerances,
        work: &mut u64,
    ) -> Result<(), Infeasible> {
        let moved = nb.generation() != self.generation || nb.changed().len() > self.seen;
        if !self.node_pass && !moved {
            return Ok(());
        }
        let ageing = std::mem::take(&mut self.node_pass);
        let result = self.pass(nb, tol, work, ageing);
        nb.set_reason(NO_REASON);
        self.generation = nb.generation();
        self.seen = nb.changed().len();
        result
    }

    fn pass(
        &mut self,
        nb: &mut NodeBox,
        tol: Tolerances,
        work: &mut u64,
        ageing: bool,
    ) -> Result<(), Infeasible> {
        for r in 0..self.len() {
            if *work == 0 {
                return Ok(());
            }
            let (s, e) = (self.starts[r], self.starts[r + 1]);
            *work = work.saturating_sub((e - s) as u64);
            let rhs = self.rhs_of(r);
            if !rhs.is_finite() {
                continue;
            }
            let reason = LEARNED_REASON | u32::try_from(r).expect("learned rows outgrew u32");
            nb.set_reason(reason);
            let before = nb.tightenings;
            if propagate_row(
                nb,
                &self.cols[s..e],
                &self.vals[s..e],
                f64::NEG_INFINITY,
                rhs,
                tol,
            )
            .is_err()
            {
                nb.failed = Some(reason);
                self.age[r] = 0;
                self.prunes += 1;
                return Err(Infeasible);
            }
            if nb.tightenings > before {
                self.tightenings += nb.tightenings - before;
                self.age[r] = 0;
            } else if ageing {
                self.age[r] = self.age[r].saturating_add(1);
            }
        }
        Ok(())
    }
}

/// The model rows the node propagation runs, for conflict analysis to resolve a move a row
/// derived: the rows transposed, with the sides of the model they came from.
#[derive(Clone, Copy)]
pub struct ModelRows<'r> {
    pub rows: &'r RowView,
    pub lp: &'r Model,
}

/// Resolves a proof of a box's emptiness through the moves that made the box, to the moves no
/// row derived (branchings, symmetry and reduced-cost fixings) and the bounds the node loaded:
/// their conjunction cannot hold, so its negation is a clause every point keeps (Marques-Silva &
/// Sakallah 1999; Achterberg 2007). Every row the resolution reads holds at every node, so the
/// clause does too, whatever derived the bounds it names.
#[derive(Debug, Default)]
pub struct Explainer {
    /// Moves to resolve, by index.
    need: Vec<bool>,
    /// The bounds of the clause: `(col, upper, value)`, and which `(col, side)` are in it.
    leaves: Vec<(u32, bool, f64)>,
    leaf_lo: Vec<bool>,
    leaf_hi: Vec<bool>,
    /// The resolvent of [`resolve_moves`](Self::resolve_moves), dense over the columns,
    /// and the columns it holds.
    dense: Vec<f64>,
    held: Vec<u32>,
    in_row: Vec<bool>,
}

/// The most resolution steps [`Explainer::resolve_moves`] takes on one proof. Provisional,
/// not fitted: a bound on the work of one analysis.
pub const RESOLVE_STEPS: usize = 256;

/// The most moves and row entries one resolution reads before it gives up. Provisional, not
/// fitted: a bound on the work of one analysis.
pub const RESOLVE_WORK: usize = 1 << 20;

impl Explainer {
    #[must_use]
    pub fn new() -> Self {
        Explainer::default()
    }

    /// The clause that `Σ vals·x[cols] ≤ rhs` — a row every point keeps, which the box `nb` breaks —
    /// leaves once resolved through the box's moves: a [`Class::Clause`] proof over binaries.
    ///
    /// # Errors
    /// [`Refusal::NoProof`] when the box does not break the row or the resolution runs past
    /// [`RESOLVE_WORK`]; [`Refusal::TooLong`] for a clause past the length bound; [`Refusal::NotBinary`]
    /// when a bound of the clause is on a column that is not binary.
    pub fn clause(
        &mut self,
        nb: &NodeBox,
        model: ModelRows<'_>,
        learned: Option<&ConflictKind>,
        cols: &[u32],
        vals: &[f64],
        rhs: f64,
    ) -> Result<Proof, Refusal> {
        let n = nb.lower().len();
        let moves = nb.moves();
        self.need.clear();
        self.need.resize(moves.len(), false);
        self.leaves.clear();
        self.leaf_lo.resize(n, false);
        self.leaf_hi.resize(n, false);
        let result = self.resolve(nb, model, learned, cols, vals, rhs);
        for &(j, upper, _) in &self.leaves {
            if upper {
                self.leaf_hi[j as usize] = false;
            } else {
                self.leaf_lo[j as usize] = false;
            }
        }
        result
    }

    /// The proof `p` resolved through the moves that made the box `nb` (generalized resolution,
    /// Mexi, Serrano, Berthold, Gleixner & Nordström 2025, *Cut-based conflict analysis in mixed
    /// integer programming*): the moves are read newest first, and a move whose bound the row
    /// reads at its minimum activity, set by a row, is cancelled by adding that row, read on the
    /// side that set the bound, at the multiple that cancels the column. A nonnegative
    /// combination of rows every point keeps is a row every point keeps, so the result holds at
    /// every node whatever the moves were; the moves only guide the derivation. A bound no row
    /// set (a branching, a fixing, a bound the node loaded) stays in the row. Columns left at
    /// their model bound go to the right-hand side. The resolvent is kept only when it still
    /// proves the box empty; an integer bound a row set by rounding can lose that, and then
    /// `None` is returned. With `continuous_only`, integer moves are not resolved. `cutoff` is
    /// the key the proof's right-hand side reads now.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_moves(
        &mut self,
        nb: &NodeBox,
        model: ModelRows<'_>,
        learned: Option<&ConflictKind>,
        p: &Proof,
        cutoff: f64,
        tol: Tolerances,
        continuous_only: bool,
    ) -> Option<Proof> {
        let n = nb.lower().len();
        self.dense.resize(n, 0.0);
        self.in_row.resize(n, false);
        self.leaf_lo.resize(n, false);
        self.leaf_hi.resize(n, false);
        self.held.clear();
        self.leaves.clear();
        let mut rhs = Compensated::default();
        rhs.add(p.rhs);
        for (&j, &g) in p.cols.iter().zip(&p.vals) {
            let ju = j as usize;
            if ju >= n {
                return None;
            }
            self.dense[ju] += g;
            if !self.in_row[ju] {
                self.in_row[ju] = true;
                self.held.push(j);
            }
        }
        let moves = nb.moves();
        let mut steps = 0usize;
        let mut work = 0usize;
        let mut ok = true;
        for at in (0..moves.len()).rev() {
            if steps >= RESOLVE_STEPS || work > RESOLVE_WORK {
                break;
            }
            let m = moves[at];
            let k = m.col as usize;
            let g = self.dense[k];
            // The row reads the upper bound of a column with a negative coefficient, the lower of
            // one with a positive; a side already frozen at a later bound no row set stays.
            if g == 0.0 || (g < 0.0) != m.upper {
                continue;
            }
            let frozen = if m.upper {
                self.leaf_hi[k]
            } else {
                self.leaf_lo[k]
            };
            if frozen {
                continue;
            }
            let reason = m.reason;
            if reason == NO_REASON || (continuous_only && nb.is_integer(k)) {
                if m.upper {
                    self.leaf_hi[k] = true;
                } else {
                    self.leaf_lo[k] = true;
                }
                self.leaves.push((m.col, m.upper, m.new));
                continue;
            }
            // The reason as `Σ r·x ≤ side`, read on the side that set this bound.
            let (rc, rv, sign, side): (&[u32], &[f64], f64, f64) = if reason & LEARNED_REASON != 0 {
                let Some(kind) = learned else {
                    ok = false;
                    break;
                };
                let r = (reason & !LEARNED_REASON) as usize;
                if r >= kind.len() {
                    ok = false;
                    break;
                }
                let (c, v, b) = kind.row(r);
                (c, v, 1.0, b)
            } else {
                let r = reason as usize;
                if r >= model.lp.num_rows() {
                    ok = false;
                    break;
                }
                let (c, v) = model.rows.row(r);
                let a = c
                    .iter()
                    .position(|&j| j as usize == k)
                    .map_or(0.0, |q| v[q]);
                let sign = if (a > 0.0) == m.upper { 1.0 } else { -1.0 };
                let side = if sign > 0.0 {
                    model.lp.row_upper[r]
                } else {
                    -model.lp.row_lower[r]
                };
                (c, v, sign, side)
            };
            let rk = rc
                .iter()
                .position(|&j| j as usize == k)
                .map_or(0.0, |q| sign * rv[q]);
            let lambda = -g / rk;
            if rk == 0.0 || !(lambda > 0.0 && lambda.is_finite()) || !side.is_finite() {
                ok = false;
                break;
            }
            steps += 1;
            for (&j, &v) in rc.iter().zip(rv) {
                work += 1;
                let ju = j as usize;
                self.dense[ju] += lambda * sign * v;
                if !self.in_row[ju] {
                    self.in_row[ju] = true;
                    self.held.push(j);
                }
            }
            self.dense[k] = 0.0;
            rhs.add(lambda * side);
        }
        // Read the resolvent back, columns at their model bound to the right-hand side.
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        let (lo, hi) = (nb.lower(), nb.upper());
        let mut finite = true;
        for &j in &self.held {
            let ju = j as usize;
            let g = std::mem::take(&mut self.dense[ju]);
            self.in_row[ju] = false;
            if g == 0.0 || !finite {
                continue;
            }
            let (glo, ghi) = nb.global(ju);
            let (global, here) = if g > 0.0 {
                (glo, lo[ju])
            } else {
                (ghi, hi[ju])
            };
            if here == global && !nb.is_integer(ju) {
                if global.is_finite() {
                    rhs.add(-g * global);
                    continue;
                }
                finite = false;
                continue;
            }
            cols.push(j);
            vals.push(g);
        }
        self.held.clear();
        for &(j, upper, _) in &self.leaves {
            if upper {
                self.leaf_hi[j as usize] = false;
            } else {
                self.leaf_lo[j as usize] = false;
            }
        }
        self.leaves.clear();
        if !ok || steps == 0 || !finite || cols.is_empty() {
            return None;
        }
        let max_len = ((MAX_LEN_SHARE * n as f64).ceil() as usize).max(MIN_MAX_LEN);
        if cols.len() > max_len {
            return None;
        }
        let mag = vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if mag == 0.0 || !mag.is_finite() {
            return None;
        }
        let rhs = rhs.value();
        let now = rhs + p.cutoff_weight * cutoff;
        let act = activity(nb, &cols, &vals);
        let min = act.min();
        let slack = tol.feas * now.abs().max(1.0) + ROUNDING_REL * (act.mag_min + now.abs());
        if min.is_nan() || min <= now + slack {
            return None;
        }
        let scale = 1.0 / mag;
        for v in &mut vals {
            *v *= scale;
        }
        Some(Proof {
            cols,
            vals,
            rhs: rhs * scale,
            cutoff_weight: p.cutoff_weight * scale,
            class: p.class,
        })
    }

    fn resolve(
        &mut self,
        nb: &NodeBox,
        model: ModelRows<'_>,
        learned: Option<&ConflictKind>,
        cols: &[u32],
        vals: &[f64],
        rhs: f64,
    ) -> Result<Proof, Refusal> {
        let moves = nb.moves();
        let act = activity(nb, cols, vals);
        if act.min() <= rhs {
            return Err(Refusal::NoProof);
        }
        let mut work = 0usize;
        self.mark(nb, cols, vals, 1.0, None, moves.len(), &mut work);
        for at in (0..moves.len()).rev() {
            if work > RESOLVE_WORK {
                return Err(Refusal::NoProof);
            }
            if !self.need[at] {
                continue;
            }
            let m = moves[at];
            let k = m.col as usize;
            if m.reason == NO_REASON {
                self.leaf(k, m.upper, m.new);
                continue;
            }
            // The row that derived the move, read on the side that bounds column k this way.
            let (rcols, rvals, sign) = if m.reason & LEARNED_REASON != 0 {
                let Some(kind) = learned else {
                    return Err(Refusal::NoProof);
                };
                let r = (m.reason & !LEARNED_REASON) as usize;
                if r >= kind.len() {
                    return Err(Refusal::NoProof);
                }
                let (c, v, _) = kind.row(r);
                (c, v, 1.0)
            } else {
                let (c, v) = model.rows.row(m.reason as usize);
                let a = c
                    .iter()
                    .position(|&j| j as usize == k)
                    .map_or(0.0, |p| v[p]);
                // An upper bound from a positive coefficient, or a lower from a negative one,
                // comes from the row's upper side; the others from its lower side.
                let sign = if (a > 0.0) == m.upper { 1.0 } else { -1.0 };
                (c, v, sign)
            };
            self.mark(nb, rcols, rvals, sign, Some(k), at, &mut work);
        }
        self.proof(nb)
    }

    /// Mark the bounds the row `Σ sign·vals·x[cols] ≤ ·` reads at its minimum activity, as they
    /// stood before move `before`, column `skip` aside: the move that set each, or the bound the
    /// node loaded. A bound at its model value is not part of the clause.
    #[allow(clippy::too_many_arguments)]
    fn mark(
        &mut self,
        nb: &NodeBox,
        cols: &[u32],
        vals: &[f64],
        sign: f64,
        skip: Option<usize>,
        before: usize,
        work: &mut usize,
    ) {
        let moves = nb.moves();
        for (&j, &a) in cols.iter().zip(vals) {
            let j = j as usize;
            *work += 1;
            if Some(j) == skip || a == 0.0 {
                continue;
            }
            let upper = sign * a < 0.0;
            let (lo, hi) = nb.global(j);
            let global = if upper { hi } else { lo };
            // The newest move of the bound before `before`, or the value the node loaded.
            let mut at = nb.last_move(j, upper);
            let mut loaded = if upper { nb.upper()[j] } else { nb.lower()[j] };
            while at != NO_MOVE && at as usize >= before {
                *work += 1;
                loaded = moves[at as usize].old;
                at = moves[at as usize].prev;
            }
            if at != NO_MOVE {
                let m = moves[at as usize];
                if m.new != global {
                    self.need[at as usize] = true;
                }
            } else if loaded != global {
                self.leaf(j, upper, loaded);
            }
        }
    }

    fn leaf(&mut self, j: usize, upper: bool, value: f64) {
        let seen = if upper {
            &mut self.leaf_hi[j]
        } else {
            &mut self.leaf_lo[j]
        };
        if !*seen {
            *seen = true;
            self.leaves.push((
                u32::try_from(j).expect("column index outgrew u32"),
                upper,
                value,
            ));
        }
    }

    /// The clause the leaves leave: `Σ_{x=1} x − Σ_{x=0} x ≤ |{x=1}| − 1` over binaries.
    fn proof(&self, nb: &NodeBox) -> Result<Proof, Refusal> {
        if self.leaves.is_empty() {
            // The rows alone break the model's box: nothing to learn at a node.
            return Err(Refusal::NoProof);
        }
        let max_len = ((MAX_LEN_SHARE * nb.lower().len() as f64).ceil() as usize).max(MIN_MAX_LEN);
        if self.leaves.len() > max_len {
            return Err(Refusal::TooLong);
        }
        let mut cols = Vec::with_capacity(self.leaves.len());
        let mut vals = Vec::with_capacity(self.leaves.len());
        let mut ones = 0.0;
        for &(j, upper, value) in &self.leaves {
            if !nb.is_integer(j as usize) || nb.global(j as usize) != (0.0, 1.0) {
                return Err(Refusal::NotBinary);
            }
            // A binary's bound off its model value fixes it: an upper bound at 0, a lower at 1.
            let one = !upper;
            debug_assert_eq!(value, if one { 1.0 } else { 0.0 });
            cols.push(j);
            vals.push(if one { 1.0 } else { -1.0 });
            ones += f64::from(u8::from(one));
        }
        Ok(Proof {
            cols,
            vals,
            rhs: ones - 1.0,
            cutoff_weight: 0.0,
            class: Class::Clause,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Solution as LpSolution, Status as LpStatus, VarType};
    use crate::mip::driver::solve_node;
    use crate::mip::propagate::NodeBox;
    use crate::model::ModelBuilder;

    const TOL: Tolerances = Tolerances {
        feas: 1e-6,
        int: 1e-6,
    };

    /// Binaries `x0..x3`: `x0 + x1 + x2 ≥ 2`, `x0 + x1 ≤ 1`, `x2 + x3 ≤ 1`, minimise `x3 − x0`.
    fn model() -> Model {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..4)
            .map(|j| b.add_var(format!("x{j}"), [-1.0, 0.0, 0.0, 1.0][j], 0.0, 1.0))
            .collect();
        b.add_constraint(
            "cover",
            &[(x[0], 1.0), (x[1], 1.0), (x[2], 1.0)],
            2.0,
            f64::INFINITY,
        );
        b.add_constraint(
            "pack01",
            &[(x[0], 1.0), (x[1], 1.0)],
            f64::NEG_INFINITY,
            1.0,
        );
        b.add_constraint(
            "pack23",
            &[(x[2], 1.0), (x[3], 1.0)],
            f64::NEG_INFINITY,
            1.0,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 4];
        lp
    }

    fn node_lp(lp: &Model, trail: &[(usize, f64, f64)]) -> LpSolution {
        let opts = crate::lp::Options {
            driver: crate::lp::Driver::Dual,
            presolve: crate::lp::PresolveMode::Off,
            ..crate::lp::Options::default()
        };
        let root = crate::lp::solve(lp, &opts);
        assert_eq!(root.status, LpStatus::Optimal);
        let warm = crate::lp::WarmStart {
            basis: &root.var_status,
            bound_changes: trail,
        };
        solve_node(lp, &warm, &opts).0
    }

    fn boxed(lp: &Model, trail: &[(usize, f64, f64)]) -> NodeBox {
        let mut nb = NodeBox::new(lp);
        nb.load(trail);
        nb
    }

    /// Every 0/1 point of `lp` satisfying its rows (and, for a cutoff proof, beating `cutoff` in
    /// the key `dir · objective`) satisfies `proof`.
    fn holds_at_every_point(lp: &Model, proof: &Proof, dir: f64, cutoff: f64) {
        let n = lp.num_cols();
        for bits in 0..(1u32 << n) {
            let x: Vec<f64> = (0..n).map(|j| f64::from((bits >> j) & 1)).collect();
            let mut act = vec![0.0; lp.num_rows()];
            for (j, &xj) in x.iter().enumerate() {
                for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                    act[lp.row_idx[k]] += lp.val[k] * xj;
                }
            }
            let feasible = (0..lp.num_rows())
                .all(|i| act[i] >= lp.row_lower[i] - 1e-9 && act[i] <= lp.row_upper[i] + 1e-9);
            let key =
                dir * (lp.obj.iter().zip(&x).map(|(c, v)| c * v).sum::<f64>() + lp.obj_offset);
            if !feasible || (proof.from_cutoff() && key >= cutoff) {
                continue;
            }
            let lhs: f64 = proof
                .cols
                .iter()
                .zip(&proof.vals)
                .map(|(&j, &a)| a * x[j as usize])
                .sum();
            assert!(
                lhs <= proof.rhs_at(cutoff) + 1e-9,
                "the proof cuts off the feasible point {x:?}: {lhs} > {}",
                proof.rhs_at(cutoff)
            );
        }
    }

    /// x0 = 0 and x2 = 0 leave `x1 ≥ 2` from the cover row: the node LP is infeasible, and its
    /// ray's proof is valid at every feasible point and breaks the node's box.
    #[test]
    fn an_infeasible_node_leaves_a_proof_every_feasible_point_keeps() {
        let lp = model();
        let trail = [(0, 0.0, 0.0), (2, 0.0, 0.0)];
        let sol = node_lp(&lp, &trail);
        assert_eq!(sol.status, LpStatus::Infeasible);
        let ray = sol
            .farkas_ray
            .as_ref()
            .expect("an infeasible node LP has a ray");
        let nb = boxed(&lp, &trail);
        let proof = Analyzer::new()
            .infeasible(&lp, ray, &nb, (&lp.col_lower, &lp.col_upper), TOL)
            .expect("the ray proves the node empty");
        assert!(!proof.from_cutoff());
        holds_at_every_point(&lp, &proof, 1.0, f64::INFINITY);
        let mut again = boxed(&lp, &trail);
        let mut kind = ConflictKind::new(lp.nnz());
        kind.insert(&proof);
        kind.start_node();
        assert_eq!(
            kind.propagate(&mut again, TOL, &mut { u64::MAX }),
            Err(Infeasible)
        );
        assert_eq!(kind.prunes, 1);
    }

    /// Forty binaries with `Σ x ≥ 39`: at most one may be 0. A node with x0 = 0 and x1 = 0 is
    /// infeasible, and its ray's proof runs over all forty columns, more than the 30 a proof may
    /// have here. Thirty-eight of them sit at their global bounds: the proof is shortened to
    /// `x0 + x1 ≥ 1`, which holds at every feasible point and breaks the node's box.
    #[test]
    fn a_proof_too_long_is_shortened_to_the_columns_the_node_changed() {
        let n = 40;
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), 1.0, 0.0, 1.0))
            .collect();
        let row: Vec<_> = x.iter().map(|&c| (c, 1.0)).collect();
        b.add_constraint("cover", &row, 39.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        let trail = [(0, 0.0, 0.0), (1, 0.0, 0.0)];
        let nb = boxed(&lp, &trail);
        // The row's multiplier is the ray of the node's infeasible LP. Without the shortening
        // the proof is refused for its length.
        assert_eq!(
            Analyzer::new()
                .infeasible(&lp, &[1.0], &nb, (&lp.col_lower, &lp.col_upper), TOL)
                .unwrap_err(),
            Refusal::TooLong
        );
        let mut shortening = Analyzer::new();
        shortening.shorten = true;
        let proof = shortening
            .infeasible(&lp, &[1.0], &nb, (&lp.col_lower, &lp.col_upper), TOL)
            .expect("the proof is shortened, not refused");
        assert_eq!(proof.cols, vec![0, 1], "only the columns the node fixed");
        // Every feasible point has at most one zero: check all forty-one of them.
        for zero in 0..=n {
            let lhs: f64 = proof
                .cols
                .iter()
                .zip(&proof.vals)
                .map(|(&j, &a)| if j as usize == zero { 0.0 } else { a })
                .sum();
            assert!(
                lhs <= proof.rhs_at(f64::INFINITY) + 1e-9,
                "the shortened proof cuts off the point with x{zero} = 0"
            );
        }
        let mut again = boxed(&lp, &trail);
        let mut kind = ConflictKind::new(lp.nnz());
        kind.insert(&proof);
        kind.start_node();
        assert_eq!(
            kind.propagate(&mut again, TOL, &mut { u64::MAX }),
            Err(Infeasible)
        );
        // A node that changed more columns than a proof may have is still refused.
        let wide: Vec<(usize, f64, f64)> = (0..35).map(|j| (j, 0.0, 0.0)).collect();
        let nb = boxed(&lp, &wide);
        assert_eq!(
            shortening
                .infeasible(&lp, &[1.0], &nb, (&lp.col_lower, &lp.col_upper), TOL)
                .unwrap_err(),
            Refusal::TooLong
        );
    }

    /// With the incumbent at key −1 (x0 = 1), a node with x0 = 0 has LP bound 0 ≥ the cutoff:
    /// its duals give a proof that keeps every point that beats −1 and breaks the node's box.
    #[test]
    fn a_node_at_the_cutoff_leaves_a_proof_every_better_point_keeps() {
        let lp = model();
        let trail = [(0, 0.0, 0.0)];
        let sol = node_lp(&lp, &trail);
        assert_eq!(sol.status, LpStatus::Optimal);
        let cutoff = -1.0 - 1e-9;
        assert!(sol.objective >= cutoff);
        let nb = boxed(&lp, &trail);
        let proof = Analyzer::new()
            .cutoff(
                &lp,
                &sol.row_duals,
                1.0,
                cutoff,
                &nb,
                (&lp.col_lower, &lp.col_upper),
                TOL,
            )
            .expect("the duals prove the node holds nothing better");
        assert!(proof.from_cutoff());
        holds_at_every_point(&lp, &proof, 1.0, cutoff);
        // At the cutoff it was learned under it fixes x0 to 1 at the root's box.
        let mut root = boxed(&lp, &[]);
        let mut kind = ConflictKind::new(lp.nnz());
        kind.insert(&proof);
        kind.set_cutoff(cutoff);
        kind.start_node();
        kind.propagate(&mut root, TOL, &mut { u64::MAX }).unwrap();
        assert_eq!(
            root.lower()[0],
            1.0,
            "every point beating the incumbent has x0 = 1"
        );
        // With no incumbent the row reads nothing.
        let mut open = boxed(&lp, &trail);
        kind.set_cutoff(f64::INFINITY);
        kind.start_node();
        kind.propagate(&mut open, TOL, &mut { u64::MAX }).unwrap();
    }

    /// Multipliers that prove nothing over the box are refused.
    #[test]
    fn multipliers_that_prove_nothing_are_refused() {
        let lp = model();
        let nb = boxed(&lp, &[]);
        let y = vec![1.0, 0.0, 0.0];
        let got = Analyzer::new().infeasible(&lp, &y, &nb, (&lp.col_lower, &lp.col_upper), TOL);
        assert_eq!(got, Err(Refusal::NoProof));
    }

    fn row(cols: &[u32], rhs: f64) -> Proof {
        Proof {
            cols: cols.to_vec(),
            vals: vec![1.0; cols.len()],
            rhs,
            cutoff_weight: 0.0,
            class: Class::Infeasible,
        }
    }

    /// A row that does nothing at a node ages; one that tightens is young again; past the age
    /// limit an idle row is dropped.
    #[test]
    fn an_idle_row_ages_and_is_dropped() {
        let lp = model();
        let mut kind = ConflictKind::new(lp.nnz());
        kind.insert(&row(&[0, 1], 1.0));
        kind.insert(&row(&[2, 3], 1.0));
        let mut nb = NodeBox::new(&lp);
        for _ in 0..=AGE_LIMIT {
            nb.load(&[(0, 1.0, 1.0)]);
            kind.start_node();
            kind.propagate(&mut nb, TOL, &mut { u64::MAX }).unwrap();
            assert_eq!(nb.upper()[1], 0.0, "x0 = 1 fixes x1 to 0");
        }
        // The next node drops it, before its pass.
        kind.start_node();
        assert_eq!(kind.len(), 1, "the row over x2, x3 was idle past the limit");
        assert_eq!(kind.dropped, 1);
        assert_eq!(kind.tightenings, u64::from(AGE_LIMIT) + 1);
    }

    /// A full class makes room by evicting its oldest-aged row.
    #[test]
    fn a_full_class_evicts_its_oldest_aged_row() {
        let lp = model();
        let mut kind = ConflictKind::new(usize::MAX);
        for _ in 0..MAX_INFEASIBLE {
            kind.insert(&row(&[2, 3], 1.0));
        }
        kind.insert(&row(&[0, 1], 1.0));
        let mut nb = NodeBox::new(&lp);
        nb.load(&[(0, 1.0, 1.0)]);
        kind.start_node();
        kind.propagate(&mut nb, TOL, &mut { u64::MAX }).unwrap();
        assert_eq!(kind.len(), MAX_INFEASIBLE);
        kind.insert(&row(&[1, 2], 1.0));
        assert_eq!(kind.len(), MAX_INFEASIBLE);
        assert_eq!(kind.dropped, 2, "one row made room for each new one");
        // The young row over x0, x1 survived.
        nb.load(&[(0, 1.0, 1.0)]);
        kind.start_node();
        kind.propagate(&mut nb, TOL, &mut { u64::MAX }).unwrap();
        assert_eq!(nb.upper()[1], 0.0);
    }

    /// A chain `x0 → ¬x1 → x2 → ¬x3 → x4` of rows, with `x0 = 1` and `x4 = 0` loaded: the last
    /// row proves the box empty, and the resolution through the moves leaves the clause
    /// `x0 − x4 ≤ 0` over the two loaded bounds, which every feasible point keeps.
    #[test]
    fn a_propagation_conflict_resolves_to_a_clause_over_the_loaded_bounds() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..5)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        b.add_constraint("r0", &[(x[0], 1.0), (x[1], 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint("r1", &[(x[1], 1.0), (x[2], 1.0)], 1.0, f64::INFINITY);
        b.add_constraint("r2", &[(x[2], 1.0), (x[3], 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint("r3", &[(x[3], 1.0), (x[4], 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 5];
        let rows = crate::mip::propagate::RowView::new(&lp);
        let mut prop = crate::mip::propagate::Propagator::new(&lp, &rows).with_conflicts(lp.nnz());
        prop.load(&[(0, 1.0, 1.0), (4, 0.0, 0.0)]);
        prop.seed_column(0);
        assert_eq!(prop.propagate(&lp, TOL, u64::MAX), Err(Infeasible));
        let failed = prop.nb.failed.expect("a model row proved the box empty");
        assert_eq!(failed, 3, "the last row of the chain");
        let model = ModelRows {
            rows: &rows,
            lp: &lp,
        };
        let (c, v) = rows.row(3);
        let negated: Vec<f64> = v.iter().map(|a| -a).collect();
        let clause = Explainer::new()
            .clause(&prop.nb, model, prop.conflicts.as_ref(), c, &negated, -1.0)
            .expect("the chain resolves");
        assert_eq!(clause.class, Class::Clause);
        let mut terms: Vec<(u32, f64)> = clause
            .cols
            .iter()
            .copied()
            .zip(clause.vals.iter().copied())
            .collect();
        terms.sort_by_key(|t| t.0);
        assert_eq!(terms, vec![(0, 1.0), (4, -1.0)]);
        assert_eq!(clause.rhs, 0.0);
        holds_at_every_point(&lp, &clause, 1.0, f64::INFINITY);
    }

    /// A clause resolved from a node LP's dual proof names the bounds the proof read, resolved
    /// down to the loaded ones, and every feasible point keeps it.
    #[test]
    fn an_lp_proof_resolves_to_a_clause_every_feasible_point_keeps() {
        let lp = model();
        let trail = [(0, 0.0, 0.0), (2, 0.0, 0.0)];
        let sol = node_lp(&lp, &trail);
        let ray = sol
            .farkas_ray
            .as_ref()
            .expect("an infeasible node LP has a ray");
        let rows = crate::mip::propagate::RowView::new(&lp);
        let mut prop = crate::mip::propagate::Propagator::new(&lp, &rows).with_conflicts(lp.nnz());
        prop.load(&trail);
        let proof = Analyzer::new()
            .infeasible(&lp, ray, &prop.nb, (&lp.col_lower, &lp.col_upper), TOL)
            .unwrap();
        let model = ModelRows {
            rows: &rows,
            lp: &lp,
        };
        let clause = Explainer::new()
            .clause(&prop.nb, model, None, &proof.cols, &proof.vals, proof.rhs)
            .expect("the proof resolves");
        assert!(clause.cols.len() <= 2, "{clause:?}");
        holds_at_every_point(&lp, &clause, 1.0, f64::INFINITY);
        let _ = &mut prop;
    }

    /// A racer reads the proofs published since its last read, once each.
    #[test]
    fn the_pool_hands_each_racer_what_it_has_not_read() {
        let pool = SharedProofs::default();
        pool.publish(row(&[0], 0.0));
        pool.publish(row(&[1], 0.0));
        let mut got = Vec::new();
        let read = pool.read_since(0, &mut got);
        assert_eq!((read, got.len()), (2, 2));
        pool.publish(row(&[2], 0.0));
        got.clear();
        let read = pool.read_since(read, &mut got);
        assert_eq!((read, got.len()), (3, 1));
        assert_eq!(got[0].cols, vec![2]);
    }
}
