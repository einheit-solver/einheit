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
    /// Dual proofs resolved along the node's path ([`Explainer::resolve_path`]).
    pub resolved: u64,
    /// Reasons of binaries reduced by c-MIR before they were resolved.
    pub reduced: u64,
    /// Propagation conflicts resolved through the node's path ([`Explainer::resolve_path`]).
    pub resolved_propagation: u64,
    /// Resolvents added to the relaxation as live rows.
    pub cuts: u64,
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
        self.reduced += other.reduced;
        self.resolved_propagation += other.resolved_propagation;
        self.cuts += other.cuts;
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

    /// Whether row `r` reads the cutoff: a cutoff proof, valid only below the incumbent.
    #[must_use]
    pub fn reads_cutoff(&self, r: usize) -> bool {
        self.cutoff_weight[r] > 0.0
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
    /// The resolvent of [`resolve_path`](Self::resolve_path), dense over the columns,
    /// and the columns it holds.
    dense: Vec<f64>,
    held: Vec<u32>,
    in_row: Vec<bool>,
    /// For [`resolve_path`](Self::resolve_path): each column's position of the last path delta
    /// that tightened its lower and upper bound (`u32::MAX`: none), and the columns set.
    pos_lo: Vec<u32>,
    pos_hi: Vec<u32>,
    pos_set: Vec<u32>,
    /// The `(column, side)` bounds that stay in the resolvent (a decision, or a bound no row
    /// explains), and the columns marked.
    kept_lo: Vec<bool>,
    kept_hi: Vec<bool>,
    kept_set: Vec<u32>,
    /// The bounds the resolvent needs: time, level, column, side, and the move behind it.
    needed: Vec<(usize, usize, usize, bool, u32)>,
    /// The reason being resolved, as `(column, ρ)` of `Σ ρ·x ≤ σ`.
    reason: Vec<(usize, f64)>,
    /// The c-MIR reduction's scratch ([`Reducer`]).
    reducer: Reducer,
    /// Reasons reduced by c-MIR before they were resolved.
    pub reductions: u64,
}

/// The most resolution steps [`Explainer::resolve_path`] takes on one proof. Provisional,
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

    /// The proof `p` resolved along the node's whole path by generalized resolution (Mexi,
    /// Serrano, Berthold, Gleixner & Nordström 2025, Algorithms 1 and 3). Each bound the row
    /// reads at its minimum activity gets a time and a decision level: a move of this node's
    /// propagation comes after every bound the node loaded, and a loaded bound takes the place of
    /// the delta of `path` (the node's root-to-node bound trail) that set it, its level the number
    /// of branchings (`branchings`, ascending positions in `path`) at or before it. The bound
    /// resolved next is the newest continuous one while any is left, then the newest. It is
    /// resolved with the row behind it: the model row or learned row (`learned`) a move logged,
    /// or for a loaded bound, a model row that implies it from the box's other bounds. A binary's
    /// reason is first reduced by c-MIR so that it sets the binary without rounding. A
    /// branching, or a bound no row explains, stays. Once no continuous bound is
    /// needed, the loop ends when at most one bound at the newest level remains, so the row
    /// asserts there. Every step adds a row every point keeps (every point better than the
    /// incumbent, once a cutoff row enters), so the result holds at every node; it is kept only
    /// when it still proves the box empty. `None` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_path(
        &mut self,
        nb: &NodeBox,
        model: ModelRows<'_>,
        p: &Proof,
        cutoff: f64,
        tol: Tolerances,
        path: &[(usize, f64, f64)],
        branchings: &[u32],
        learned: Option<&ConflictKind>,
    ) -> Option<Proof> {
        let n = nb.lower().len();
        if path.iter().any(|&(j, _, _)| j >= n) {
            return None;
        }
        // Whether a learned cutoff row entered the resolvent: it then holds only below the
        // incumbent, as a cutoff proof does.
        let mut reads_cutoff = p.from_cutoff();
        let m = model.lp.num_rows();
        self.pos_lo.resize(n, u32::MAX);
        self.pos_hi.resize(n, u32::MAX);
        self.kept_lo.resize(n, false);
        self.kept_hi.resize(n, false);
        self.dense.resize(n, 0.0);
        self.in_row.resize(n, false);
        self.held.clear();
        for (at, &(j, l, h)) in path.iter().enumerate() {
            let (glo, ghi) = nb.global(j);
            let at = u32::try_from(at).expect("path outgrew u32");
            if l > glo {
                if self.pos_lo[j] == u32::MAX && self.pos_hi[j] == u32::MAX {
                    self.pos_set.push(j as u32);
                }
                self.pos_lo[j] = at;
            }
            if h < ghi {
                if self.pos_lo[j] == u32::MAX && self.pos_hi[j] == u32::MAX {
                    self.pos_set.push(j as u32);
                }
                self.pos_hi[j] = at;
            }
        }
        let level_of = |at: usize| branchings.partition_point(|&b| (b as usize) <= at);
        let is_branching = |at: usize| branchings.binary_search(&(at as u32)).is_ok();
        let deepest = branchings.len();
        let mut rhs = Compensated::default();
        rhs.add(p.rhs);
        for (&j, &g) in p.cols.iter().zip(&p.vals) {
            let ju = j as usize;
            self.dense[ju] += g;
            if !self.in_row[ju] {
                self.in_row[ju] = true;
                self.held.push(j);
            }
        }
        let moves = nb.moves();
        let base = path.len();
        let (lo, hi) = (nb.lower(), nb.upper());
        let mut steps = 0usize;
        let mut work = 0usize;
        loop {
            if steps >= RESOLVE_STEPS || work > RESOLVE_WORK {
                break;
            }
            self.needed.clear();
            for &j in &self.held {
                let ju = j as usize;
                let g = self.dense[ju];
                if g == 0.0 {
                    continue;
                }
                let upper = g < 0.0;
                let (glo, ghi) = nb.global(ju);
                let here = if upper { hi[ju] } else { lo[ju] };
                if here == if upper { ghi } else { glo } {
                    continue;
                }
                let mv = nb.last_move(ju, upper);
                let (time, level) = if mv != NO_MOVE {
                    (base + mv as usize, deepest)
                } else {
                    let at = if upper {
                        self.pos_hi[ju]
                    } else {
                        self.pos_lo[ju]
                    };
                    if at == u32::MAX {
                        continue;
                    }
                    (at as usize, level_of(at as usize))
                };
                self.needed.push((time, level, ju, upper, mv));
            }
            work += self.held.len();
            let top_level = self.needed.iter().map(|e| e.1).max().unwrap_or(0);
            let mut at_deepest = 0usize;
            let mut newest: Option<(usize, usize, usize, bool, u32)> = None;
            let mut newest_cont: Option<(usize, usize, usize, bool, u32)> = None;
            for &e in &self.needed {
                if e.1 == top_level {
                    at_deepest += 1;
                }
                let kept = if e.3 {
                    self.kept_hi[e.2]
                } else {
                    self.kept_lo[e.2]
                };
                if kept {
                    continue;
                }
                if newest.is_none_or(|b| e.0 > b.0) {
                    newest = Some(e);
                }
                if !nb.is_integer(e.2) && newest_cont.is_none_or(|b| e.0 > b.0) {
                    newest_cont = Some(e);
                }
            }
            // Continuous bounds are resolved first, newest first, and the stop waits until none
            // is left (Algorithm 3).
            let cont_first = newest_cont.is_some();
            if steps > 0 && at_deepest <= 1 && !cont_first {
                break;
            }
            let Some((time, level, k, upper, mv)) = newest_cont.or(newest) else {
                break;
            };
            if level < top_level && steps > 0 && !cont_first {
                // Everything at the newest level is kept: asserting is out of reach.
                break;
            }
            // The reason as `Σ ρ·x ≤ σ`, read on the side that sets the bound.
            let reason_row: Option<usize> = if mv != NO_MOVE {
                let r = moves[mv as usize].reason;
                (r != NO_REASON && r & LEARNED_REASON == 0 && (r as usize) < m)
                    .then_some(r as usize)
            } else if time < base && !is_branching(time) {
                implying_row(nb, model, k, upper, tol)
            } else {
                None
            };
            let side = if let Some(r) = reason_row {
                oriented_row(model, r, k, upper, &mut self.reason)
            } else {
                // A learned row behind the bound: a conflict this racer holds.
                let lr = (mv != NO_MOVE)
                    .then(|| moves[mv as usize].reason)
                    .filter(|&r| r != NO_REASON && r & LEARNED_REASON != 0)
                    .map(|r| (r & !LEARNED_REASON) as usize);
                match (learned, lr) {
                    (Some(kind), Some(lr)) if lr < kind.len() => {
                        let (c, v, side) = kind.row(lr);
                        self.reason.clear();
                        self.reason
                            .extend(c.iter().zip(v).map(|(&j, &x)| (j as usize, x)));
                        reads_cutoff |= kind.reads_cutoff(lr);
                        side
                    }
                    _ => f64::NAN,
                }
            };
            let rk = self
                .reason
                .iter()
                .find(|&&(j, _)| j == k)
                .map_or(0.0, |&(_, v)| v);
            if !side.is_finite() || rk == 0.0 || (rk > 0.0) != upper {
                self.keep(k, upper);
                continue;
            }
            work += self.reason.len();
            // A binary's reason, reduced so it sets the binary without rounding.
            let mut side = side;
            if nb.is_integer(k) && nb.global(k) == (0.0, 1.0) {
                let explain = |c: usize, up: bool| -> Option<usize> {
                    let mv = nb.last_move(c, up);
                    if mv != NO_MOVE {
                        let rr = moves[mv as usize].reason;
                        return (rr != NO_REASON && rr & LEARNED_REASON == 0 && (rr as usize) < m)
                            .then_some(rr as usize);
                    }
                    implying_row(nb, model, c, up, tol)
                };
                if let Some(s) = self
                    .reducer
                    .reduce(nb, model, &mut self.reason, side, k, &explain)
                {
                    self.reductions += 1;
                    side = s;
                }
            }
            let rk = self
                .reason
                .iter()
                .find(|&&(j, _)| j == k)
                .map_or(0.0, |&(_, v)| v);
            let lambda = -self.dense[k] / rk;
            if rk == 0.0 || !(lambda > 0.0 && lambda.is_finite()) || !side.is_finite() {
                self.keep(k, upper);
                continue;
            }
            steps += 1;
            for &(ju, v) in &self.reason {
                self.dense[ju] += lambda * v;
                if !self.in_row[ju] {
                    self.in_row[ju] = true;
                    self.held
                        .push(u32::try_from(ju).expect("column index outgrew u32"));
                }
            }
            self.dense[k] = 0.0;
            rhs.add(lambda * side);
        }
        for &j in &self.pos_set {
            self.pos_lo[j as usize] = u32::MAX;
            self.pos_hi[j as usize] = u32::MAX;
        }
        self.pos_set.clear();
        for &j in &self.kept_set {
            self.kept_lo[j as usize] = false;
            self.kept_hi[j as usize] = false;
        }
        self.kept_set.clear();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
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
        if steps == 0 || !finite || cols.is_empty() {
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
            class: if reads_cutoff { Class::Cutoff } else { p.class },
        })
    }

    /// Mark column `k`'s upper (`upper`) or lower bound as staying in the resolvent.
    fn keep(&mut self, k: usize, upper: bool) {
        if !self.kept_lo[k] && !self.kept_hi[k] {
            self.kept_set
                .push(u32::try_from(k).expect("column index outgrew u32"));
        }
        if upper {
            self.kept_hi[k] = true;
        } else {
            self.kept_lo[k] = true;
        }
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

/// Row `r` of `model` as `Σ ρ·x ≤ σ`, read on the side that bounds column `k` from above
/// (`upper`) or below: the pairs `(column, ρ)` into `out`, and `σ` returned.
fn oriented_row(
    model: ModelRows<'_>,
    r: usize,
    k: usize,
    upper: bool,
    out: &mut Vec<(usize, f64)>,
) -> f64 {
    let (rc, rv) = model.rows.row(r);
    let a = rc
        .iter()
        .position(|&j| j as usize == k)
        .map_or(0.0, |q| rv[q]);
    let sign = if (a > 0.0) == upper { 1.0 } else { -1.0 };
    out.clear();
    out.extend(rc.iter().zip(rv).map(|(&j, &v)| (j as usize, sign * v)));
    if sign > 0.0 {
        model.lp.row_upper[r]
    } else {
        -model.lp.row_lower[r]
    }
}

/// A model row that implies column `k`'s current upper (`upper`) or lower bound in `nb` from the
/// other columns' current bounds, rounding included for an integer column.
fn implying_row(
    nb: &NodeBox,
    model: ModelRows<'_>,
    k: usize,
    upper: bool,
    tol: Tolerances,
) -> Option<usize> {
    let lp = model.lp;
    let (lo, hi) = (nb.lower(), nb.upper());
    let here = if upper { hi[k] } else { lo[k] };
    let slack = tol.feas * here.abs().max(1.0);
    for q in lp.col_ptr[k]..lp.col_ptr[k + 1] {
        let r = lp.row_idx[q];
        let a = lp.val[q];
        if a == 0.0 {
            continue;
        }
        let sign = if (a > 0.0) == upper { 1.0 } else { -1.0 };
        let side = if sign > 0.0 {
            lp.row_upper[r]
        } else {
            -lp.row_lower[r]
        };
        if !side.is_finite() {
            continue;
        }
        let (rc, rv) = model.rows.row(r);
        let mut rest = 0.0;
        let mut ok = true;
        for (&c, &v) in rc.iter().zip(rv) {
            let cu = c as usize;
            if cu == k {
                continue;
            }
            let w = sign * v;
            let b = if w > 0.0 { lo[cu] } else { hi[cu] };
            if !b.is_finite() {
                ok = false;
                break;
            }
            rest += w * b;
        }
        if !ok {
            continue;
        }
        let implied = (side - rest) / (sign * a);
        let explains = if upper {
            implied <= here + slack || (nb.is_integer(k) && implied < here + 1.0 - tol.int)
        } else {
            implied >= here - slack || (nb.is_integer(k) && implied > here - 1.0 + tol.int)
        };
        if explains {
            return Some(r);
        }
    }
    None
}

/// The most continuous columns [`Reducer::reduce`] resolves out of one reason. Provisional, not
/// fitted: a bound on the work of one reduction.
const REDUCE_STEPS: usize = 64;

/// The c-MIR reduction of a binary's reason (Mexi, Serrano, Berthold, Gleixner & Nordström
/// 2025, Algorithm 3 and Proposition 2), with the scratch it reuses from call to call.
#[derive(Debug, Default)]
struct Reducer {
    /// The row being reduced, dense over the columns, and the columns it holds.
    dense: Vec<f64>,
    in_row: Vec<bool>,
    held: Vec<usize>,
    /// The row a continuous column is resolved with.
    other: Vec<(usize, f64)>,
    /// The binaries as `(column, a, complemented)` once the row reads `Σ a·x ≥ b`.
    terms: Vec<(usize, f64, bool)>,
    /// The reduced row.
    out: Vec<(usize, f64)>,
}

impl Reducer {
    /// The reason `Σ ρ·x ≤ σ` in `row` that sets a bound of binary `k` at the box `nb`, reduced in
    /// place so it sets that bound without rounding; the new `σ` is returned. Its continuous
    /// columns whose bound at the box is not their model bound are resolved out with the rows
    /// `explain` names for them; the rest go to the right-hand side at their model bound. Over
    /// binaries only, the row is complemented so every coefficient is nonnegative and `k`'s is 1,
    /// the binaries whose box allows 1 are complemented again, and when the right-hand side `b̃`
    /// left is fractional the c-MIR rounding with `ψ(a) = ⌊a⌋ + min(1, f(a)/f(b̃))` gives a row
    /// that sets `k`'s bound exactly. Every step is a valid derivation from rows every point
    /// keeps and from model bounds, so the result is too. `None`, with `row` unchanged, when a
    /// column cannot be resolved or is not binary.
    fn reduce(
        &mut self,
        nb: &NodeBox,
        model: ModelRows<'_>,
        row: &mut Vec<(usize, f64)>,
        sigma: f64,
        k: usize,
        explain: &dyn Fn(usize, bool) -> Option<usize>,
    ) -> Option<f64> {
        let n = nb.lower().len();
        self.dense.resize(n, 0.0);
        self.in_row.resize(n, false);
        for &(j, v) in row.iter() {
            self.add(j, v);
        }
        let out = self.derive(nb, model, sigma, k, explain);
        if out.is_some() {
            row.clear();
            row.extend_from_slice(&self.out);
        }
        for &j in &self.held {
            self.dense[j] = 0.0;
            self.in_row[j] = false;
        }
        self.held.clear();
        out
    }

    fn add(&mut self, j: usize, v: f64) {
        self.dense[j] += v;
        if !self.in_row[j] {
            self.in_row[j] = true;
            self.held.push(j);
        }
    }

    fn derive(
        &mut self,
        nb: &NodeBox,
        model: ModelRows<'_>,
        mut sigma: f64,
        k: usize,
        explain: &dyn Fn(usize, bool) -> Option<usize>,
    ) -> Option<f64> {
        let (lo, hi) = (nb.lower(), nb.upper());
        // A. Continuous columns off their model bound: resolved out with the row behind the bound.
        for _ in 0..REDUCE_STEPS {
            let pick = self.held.iter().find_map(|&c| {
                let v = self.dense[c];
                if c == k || v == 0.0 || nb.is_integer(c) {
                    return None;
                }
                // `Σ ρ·x ≤ σ` reads, at its least activity, the lower bound of a positive column
                // and the upper of a negative one.
                let up = v < 0.0;
                let (glo, ghi) = nb.global(c);
                let (here, global) = if up { (hi[c], ghi) } else { (lo[c], glo) };
                (here != global).then_some((c, up, v))
            });
            let Some((c, up, v)) = pick else { break };
            let r2 = explain(c, up)?;
            let mut other = std::mem::take(&mut self.other);
            let s2 = oriented_row(model, r2, c, up, &mut other);
            let rc = other
                .iter()
                .find(|&&(j, _)| j == c)
                .map_or(0.0, |&(_, w)| w);
            let lambda = -v / rc;
            if rc == 0.0 || !(lambda > 0.0 && lambda.is_finite()) || !s2.is_finite() {
                self.other = other;
                return None;
            }
            for &(j, w) in &other {
                self.add(j, lambda * w);
            }
            self.dense[c] = 0.0;
            sigma += lambda * s2;
            self.other = other;
        }
        // B. Continuous columns left go to the right-hand side at their model bound; the rest
        // must be binaries. `Σ a·x ≥ b` with `a = −ρ`, `b = −σ`, complemented where `a < 0`.
        self.terms.clear();
        let mut b = 0.0;
        for &j in &self.held {
            let v = self.dense[j];
            if v == 0.0 {
                continue;
            }
            if nb.is_integer(j) {
                if nb.global(j) != (0.0, 1.0) {
                    return None;
                }
                let a = -v;
                if a < 0.0 {
                    b -= a;
                    self.terms.push((j, -a, true));
                } else {
                    self.terms.push((j, a, false));
                }
            } else {
                let (glo, ghi) = nb.global(j);
                let (here, global) = if v < 0.0 { (hi[j], ghi) } else { (lo[j], glo) };
                if here != global || !global.is_finite() {
                    return None;
                }
                sigma -= v * global;
            }
        }
        b += -sigma;
        // C. `k`'s coefficient scaled to 1: in the complemented space the reason raises `x_k`
        // (or `1 − x_k`) to 1.
        let ak = self.terms.iter().find(|t| t.0 == k).map(|t| t.1)?;
        if ak <= 0.0 {
            return None;
        }
        for t in &mut self.terms {
            t.1 /= ak;
        }
        b /= ak;
        // P: the binaries, `k` aside, whose box lets them take 1 in the complemented space.
        let can_one = |j: usize, flipped: bool| if flipped { lo[j] == 0.0 } else { hi[j] == 1.0 };
        let mut b_tilde = b;
        for &(j, a, f) in &self.terms {
            if j != k && can_one(j, f) {
                b_tilde -= a;
            }
        }
        let frac = |v: f64| v - v.floor();
        let fb = frac(b_tilde);
        let mut rhs_ge = b;
        if b_tilde > 1e-9 && b_tilde < 1.0 - 1e-9 && fb > 1e-6 {
            let psi = |a: f64| a.floor() + (frac(a) / fb).min(1.0);
            rhs_ge = 1.0;
            for t in &mut self.terms {
                let (j, a, f) = *t;
                t.1 = if j == k {
                    1.0
                } else if can_one(j, f) {
                    let c = psi(-a);
                    rhs_ge -= c;
                    -c
                } else {
                    psi(a)
                };
            }
        }
        // D. Back to the columns as they are, and to `≤` form.
        self.out.clear();
        let mut rhs = rhs_ge;
        for &(j, c, f) in &self.terms {
            let c = if f {
                rhs -= c;
                -c
            } else {
                c
            };
            if c != 0.0 {
                self.out.push((j, -c));
            }
        }
        rhs.is_finite().then_some(-rhs)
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

    /// `2·x0 + x1 + x2 ≥ 1` sets `x0 = 1` once `x1 = x2 = 0`, but only by rounding `x0 ≥ ½`;
    /// the c-MIR reduction gives `x0 + x1 + x2 ≥ 1`, which sets it exactly.
    #[test]
    fn a_reduced_reason_sets_its_binary_without_rounding() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..3)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        b.add_constraint(
            "r",
            &[(x[0], 2.0), (x[1], 1.0), (x[2], 1.0)],
            1.0,
            f64::INFINITY,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 3];
        let rows = crate::mip::propagate::RowView::new(&lp);
        let nb = boxed(&lp, &[(1, 0.0, 0.0), (2, 0.0, 0.0)]);
        let model = ModelRows {
            rows: &rows,
            lp: &lp,
        };
        // The reason for `x0`'s lower bound, `−2·x0 − x1 − x2 ≤ −1`.
        let mut e = Vec::new();
        let sigma = oriented_row(model, 0, 0, false, &mut e);
        let side = Reducer::default()
            .reduce(&nb, model, &mut e, sigma, 0, &|_, _| None)
            .expect("all binary");
        e.sort_by_key(|t| t.0);
        assert_eq!(e, vec![(0, -1.0), (1, -1.0), (2, -1.0)]);
        assert_eq!(side, -1.0);
    }

    /// Every reduced reason over random binary rows and random boxes is kept by every 0/1 point
    /// that keeps the row it came from: the reduction derives, it never guesses.
    #[test]
    fn every_reduced_reason_is_kept_by_every_point_its_row_keeps() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let n = 6;
        let mut reduced = 0;
        for _ in 0..400 {
            let mut b = ModelBuilder::new();
            let x: Vec<_> = (0..n)
                .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
                .collect();
            let mut terms = Vec::new();
            for &xj in &x {
                let a = (next() % 9) as f64 - 4.0;
                if a != 0.0 {
                    terms.push((xj, a + 0.25 * ((next() % 4) as f64)));
                }
            }
            if terms.is_empty() {
                continue;
            }
            let rhs = (next() % 7) as f64 - 3.0 + 0.5 * ((next() % 2) as f64);
            b.add_constraint("r", &terms, rhs, f64::INFINITY);
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Binary; n];
            let rows = crate::mip::propagate::RowView::new(&lp);
            let trail: Vec<(usize, f64, f64)> = (0..n)
                .filter_map(|j| match next() % 3 {
                    0 => Some((j, 0.0, 0.0)),
                    1 => Some((j, 1.0, 1.0)),
                    _ => None,
                })
                .collect();
            let nb = boxed(&lp, &trail);
            let model = ModelRows {
                rows: &rows,
                lp: &lp,
            };
            let (rc, _) = rows.row(0);
            let mut reducer = Reducer::default();
            for &k in rc {
                for upper in [false, true] {
                    let mut entries = Vec::new();
                    let sigma = oriented_row(model, 0, k as usize, upper, &mut entries);
                    let reason = (entries.clone(), sigma);
                    let Some(side) =
                        reducer.reduce(&nb, model, &mut entries, sigma, k as usize, &|_, _| None)
                    else {
                        assert_eq!(entries, reason.0, "a refused reduction leaves the row");
                        continue;
                    };
                    let e = entries;
                    reduced += 1;
                    for bits in 0..(1u32 << n) {
                        let pt: Vec<f64> = (0..n).map(|j| f64::from((bits >> j) & 1)).collect();
                        let act: f64 = reason.0.iter().map(|&(j, v)| v * pt[j]).sum();
                        if act > reason.1 + 1e-9 {
                            continue;
                        }
                        let lhs: f64 = e.iter().map(|&(j, v)| v * pt[j]).sum();
                        assert!(
                            lhs <= side + 1e-9,
                            "{reason:?} reduced to {e:?} ≤ {side} cuts off {pt:?}"
                        );
                    }
                }
            }
        }
        assert!(reduced > 100, "only {reduced} reductions ran");
    }

    /// Resolving along a path never cuts off a point: over random binary models and random
    /// paths of fixings, every resolvent of a row the path's box breaks is kept by every feasible
    /// 0/1 point, and still proves the box empty.
    #[test]
    fn every_path_resolvent_is_kept_by_every_feasible_point() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let n = 7;
        let mut resolved = 0;
        for _ in 0..3000 {
            let mut b = ModelBuilder::new();
            let x: Vec<_> = (0..n)
                .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
                .collect();
            for i in 0..4 {
                let mut terms = Vec::new();
                for &xj in &x {
                    if next() % 2 == 0 {
                        let a = (next() % 7) as f64 - 3.0;
                        if a != 0.0 {
                            terms.push((xj, a + 0.5 * ((next() % 2) as f64)));
                        }
                    }
                }
                if terms.len() < 2 {
                    continue;
                }
                let rhs = (next() % 5) as f64 - 2.0 + 0.5 * ((next() % 2) as f64);
                b.add_constraint(format!("r{i}"), &terms, f64::NEG_INFINITY, rhs);
            }
            let Ok(mut lp) = b.build() else { continue };
            if lp.num_rows() == 0 {
                continue;
            }
            lp.col_type = vec![VarType::Binary; n];
            let rows = crate::mip::propagate::RowView::new(&lp);
            let model = ModelRows {
                rows: &rows,
                lp: &lp,
            };
            // A path of three to five fixings, each one a branching.
            let depth = 3 + (next() % 3) as usize;
            let mut path = Vec::new();
            let mut used = vec![false; n];
            while path.len() < depth {
                let j = (next() % n as u64) as usize;
                if used[j] {
                    continue;
                }
                used[j] = true;
                let v = (next() % 2) as f64;
                path.push((j, v, v));
            }
            let branchings: Vec<u32> = (0..path.len() as u32).collect();
            let mut prop =
                crate::mip::propagate::Propagator::new(&lp, &rows).with_conflicts(lp.nnz());
            prop.load(&path);
            for &(j, _, _) in &path {
                prop.seed_column(j);
            }
            // Start from the model row the propagation breaks, read on the side it breaks.
            if prop.propagate(&lp, TOL, u64::MAX).is_ok() {
                continue;
            }
            let Some(r) = prop.nb.failed else { continue };
            if r & LEARNED_REASON != 0 {
                continue;
            }
            let r = r as usize;
            let nb = &prop.nb;
            let (c, v) = rows.row(r);
            let act = crate::mip::propagate::activity(nb, c, v);
            let start = if act.min() > lp.row_upper[r] {
                Proof {
                    cols: c.to_vec(),
                    vals: v.to_vec(),
                    rhs: lp.row_upper[r],
                    cutoff_weight: 0.0,
                    class: Class::Infeasible,
                }
            } else {
                continue;
            };
            if let Some(res) = Explainer::new().resolve_path(
                nb,
                model,
                &start,
                f64::INFINITY,
                TOL,
                &path,
                &branchings,
                None,
            ) {
                resolved += 1;
                let act = crate::mip::propagate::activity(nb, &res.cols, &res.vals);
                assert!(act.min() > res.rhs, "{res:?} does not prove the box empty");
                holds_at_every_point(&lp, &res, 1.0, f64::INFINITY);
            }
        }
        assert!(resolved > 20, "only {resolved} resolutions ran");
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
