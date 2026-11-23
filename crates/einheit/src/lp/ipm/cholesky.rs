//! **Supernodal multifrontal Cholesky** of a symmetric positive (semi-)definite sparse matrix —
//! the factorization behind every interior-point iteration's normal-equations solve.
//!
//! The analysis runs once per solve, on the pattern alone, and the numeric factorization runs once
//! per iteration on new values over the same pattern:
//!
//! - **Analysis** ([`Symbolic::analyze`]): permute by a fill-reducing ordering, build the
//!   elimination tree (Liu 1986), relabel it in postorder, count the columns of `L` (Gilbert, Ng &
//!   Peyton 1994), partition the columns into fundamental supernodes, amalgamate small ones
//!   (Ashcraft & Grimes 1989), and lay out every dense block, assembly map and the update stack.
//! - **Factorization** ([`Numeric::factorize`]): the multifrontal method (Duff & Reid 1983; Liu
//!   1992). Each supernode's front is assembled from the matrix entries of its columns and its
//!   children's update matrices, its columns are factored densely, and the Schur complement is
//!   pushed on a stack for its parent. All storage is laid out by the analysis, so a factorization
//!   allocates nothing.
//! - **Two factorizations over one layout.** [`Numeric::factorize`] computes `L Lᵀ` of a positive
//!   definite matrix (the normal equations); [`Numeric::factorize_ldl`] computes `L D Lᵀ` of a
//!   symmetric quasi-definite matrix (the augmented system), whose pivots have a known sign per
//!   column, so any symmetric ordering factors without pivoting (Vanderbei 1995, "Symmetric
//!   quasidefinite matrices"). A pivot of the wrong sign or too small is regularized to that sign
//!   (Altman & Gondzio 1999, "Regularized symmetric indefinite systems in interior point
//!   methods").
//! - **Pivots.** In `L Lᵀ`, a pivot that is not safely positive is replaced by a huge value, which zeroes its
//!   component of every solve. This is the standard treatment of the rank deficiency an
//!   interior-point method meets as it converges (Wright 1999, "Modified Cholesky factorizations in
//!   interior-point algorithms for linear programming").

use crate::lp::unchecked::IndexUnchecked;

/// The value a rejected pivot is replaced with: its squared reciprocal is far below any quantity
/// the solve carries, so the pivot's component of the solution is zero to working precision.
const HUGE_PIVOT: f64 = 1e128;

/// Supernodes this narrow are always merged into their parent when the two are contiguous.
const RELAX_ALWAYS: usize = 4;
/// Up to this width, a merge may introduce up to [`RELAX_FRAC_SMALL`] explicit zeros.
const RELAX_SMALL: usize = 16;
/// Explicit-zero share allowed for a merged supernode up to [`RELAX_SMALL`] columns.
const RELAX_FRAC_SMALL: f64 = 0.8;
/// Up to this width, a merge may introduce up to [`RELAX_FRAC_MEDIUM`] explicit zeros.
const RELAX_MEDIUM: usize = 48;
/// Explicit-zero share allowed for a merged supernode up to [`RELAX_MEDIUM`] columns.
const RELAX_FRAC_MEDIUM: f64 = 0.1;

const NONE: usize = usize::MAX;

/// The pattern-only half of the factorization: the ordering, the supernode partition, the dense
/// block layout of `L`, and the maps that assemble a matrix and its update matrices into it.
#[derive(Debug, Clone)]
pub(crate) struct Symbolic {
    n: usize,
    /// `perm[k]` = the original index eliminated `k`-th (fill-reducing order composed with the
    /// elimination tree's postorder).
    perm: Vec<usize>,
    /// Supernode `s` owns the permuted columns `sn_start[s]..sn_start[s + 1]`.
    sn_start: Vec<usize>,
    /// The rows of `L` below supernode `s`'s diagonal block, permuted indices, ascending:
    /// `sn_rows[sn_rows_ptr[s]..sn_rows_ptr[s + 1]]`.
    sn_rows_ptr: Vec<usize>,
    sn_rows: Vec<usize>,
    /// The children of supernode `s` in the supernodal elimination tree, ascending:
    /// `sn_child[sn_child_ptr[s]..sn_child_ptr[s + 1]]`.
    sn_child_ptr: Vec<usize>,
    sn_child: Vec<usize>,
    /// For each row of `sn_rows`, its position in the parent supernode's front.
    sn_rel: Vec<u32>,
    /// Supernode `s`'s block of `L` (front height × width, column-major) starts at `l_ptr[s]`.
    l_ptr: Vec<usize>,
    /// For each entry of the input pattern (in its order), its offset in `L`'s storage.
    entry_to_l: Vec<usize>,
    /// The largest update matrix (rows below × rows below).
    max_update: usize,
    /// The peak total size of the update matrices awaiting their parents.
    max_stack: usize,
    /// Nonzeros of `L` as stored (explicit zeros of amalgamated supernodes included).
    l_nnz: usize,
    /// Floating-point operations of one factorization, for reporting.
    flops: f64,
}

impl Symbolic {
    /// Analyze the symmetric matrix whose **lower triangle** (diagonal included, every diagonal
    /// entry present, no duplicates) is given in CSC by `col_ptr` / `row_idx`, eliminated in the
    /// order `order` (`order[k]` = the original index eliminated `k`-th).
    pub(crate) fn analyze(n: usize, col_ptr: &[usize], row_idx: &[usize], order: &[usize]) -> Self {
        debug_assert_eq!(col_ptr.len(), n + 1);
        debug_assert_eq!(order.len(), n);
        let nnz = col_ptr[n];

        // ---- 1. The permuted lower pattern, column-wise ------------------------------------
        let mut pinv = vec![0usize; n];
        for (k, &i) in order.iter().enumerate() {
            pinv[i] = k;
        }
        let (c_ptr, c_row) = permuted_lower(n, col_ptr, row_idx, &pinv);

        // ---- 2. Elimination tree and its postorder -----------------------------------------
        let parent0 = etree_lower(n, &c_ptr, &c_row);
        let post = postorder(n, &parent0);
        // Relabel so that the postorder is the identity: compose it into the permutation.
        let mut perm = vec![0usize; n];
        for k in 0..n {
            perm[k] = order[post[k]];
        }
        for (k, &i) in perm.iter().enumerate() {
            pinv[i] = k;
        }
        let (c_ptr, c_row) = permuted_lower(n, col_ptr, row_idx, &pinv);
        let mut post_inv = vec![0usize; n];
        for (k, &j) in post.iter().enumerate() {
            post_inv[j] = k;
        }
        let mut parent = vec![NONE; n];
        for j in 0..n {
            let p = parent0[j];
            if p != NONE {
                parent[post_inv[j]] = post_inv[p];
            }
        }

        // ---- 3. Column counts of L ---------------------------------------------------------
        let colcount = column_counts(n, &c_ptr, &c_row, &parent);

        // ---- 4. Fundamental supernodes, then amalgamation -----------------------------------
        let mut nchild = vec![0usize; n];
        for &p in &parent {
            if p != NONE {
                nchild[p] += 1;
            }
        }
        // A column joins its predecessor's supernode when it is that column's parent, its only
        // child, and its structure is the predecessor's minus the predecessor itself.
        let mut sn_start: Vec<usize> = Vec::with_capacity(n / 2 + 1);
        for j in 0..n {
            let joins =
                j > 0 && parent[j - 1] == j && nchild[j] == 1 && colcount[j - 1] == colcount[j] + 1;
            if !joins {
                sn_start.push(j);
            }
        }
        sn_start.push(n);
        let (sn_start, sn_parent) = amalgamate(&sn_start, &parent, &colcount);
        let ns = sn_start.len() - 1;

        // ---- 5. Row structures of the supernodes ------------------------------------------
        let mut col_sn = vec![0usize; n];
        for s in 0..ns {
            for j in sn_start[s]..sn_start[s + 1] {
                col_sn[j] = s;
            }
        }
        let mut sn_children_head = vec![NONE; ns];
        let mut sn_children_next = vec![NONE; ns];
        let mut sn_nchild = vec![0usize; ns];
        // Children are linked in ascending order (iterate in reverse, push at the head).
        for s in (0..ns).rev() {
            let p = sn_parent[s];
            if p != NONE {
                sn_children_next[s] = sn_children_head[p];
                sn_children_head[p] = s;
                sn_nchild[p] += 1;
            }
        }
        let mut sn_child_ptr = vec![0usize; ns + 1];
        for s in 0..ns {
            sn_child_ptr[s + 1] = sn_child_ptr[s] + sn_nchild[s];
        }
        let mut sn_child = Vec::with_capacity(ns);
        for s in 0..ns {
            let mut c = sn_children_head[s];
            while c != NONE {
                sn_child.push(c);
                c = sn_children_next[c];
            }
        }
        let mut sn_rows_ptr = vec![0usize; ns + 1];
        let mut sn_rows: Vec<usize> = Vec::new();
        let mut mark = vec![NONE; n];
        let mut buf: Vec<usize> = Vec::new();
        for s in 0..ns {
            let (first, last) = (sn_start[s], sn_start[s + 1]);
            buf.clear();
            for j in first..last {
                for &i in &c_row[c_ptr[j]..c_ptr[j + 1]] {
                    if i >= last && mark[i] != s {
                        mark[i] = s;
                        buf.push(i);
                    }
                }
            }
            let mut c = sn_children_head[s];
            while c != NONE {
                for &i in &sn_rows[sn_rows_ptr[c]..sn_rows_ptr[c + 1]] {
                    if i >= last && mark[i] != s {
                        mark[i] = s;
                        buf.push(i);
                    }
                }
                c = sn_children_next[c];
            }
            buf.sort_unstable();
            sn_rows.extend_from_slice(&buf);
            sn_rows_ptr[s + 1] = sn_rows.len();
        }

        // ---- 6. Relative indices of each child row in its parent's front -------------------
        let mut sn_rel = vec![0u32; sn_rows.len()];
        let mut pos = vec![0u32; n];
        for p in 0..ns {
            let (first, last) = (sn_start[p], sn_start[p + 1]);
            for j in first..last {
                pos[j] = u32::try_from(j - first).expect("front fits u32");
            }
            let width = last - first;
            for (r, &i) in sn_rows[sn_rows_ptr[p]..sn_rows_ptr[p + 1]]
                .iter()
                .enumerate()
            {
                pos[i] = u32::try_from(width + r).expect("front fits u32");
            }
            let mut c = sn_children_head[p];
            while c != NONE {
                for q in sn_rows_ptr[c]..sn_rows_ptr[c + 1] {
                    sn_rel[q] = pos[sn_rows[q]];
                }
                c = sn_children_next[c];
            }
        }

        // ---- 7. Storage layout, stack peak, assembly map -----------------------------------
        let mut l_ptr = vec![0usize; ns + 1];
        let mut max_update = 0usize;
        let mut flops = 0.0f64;
        for s in 0..ns {
            let width = sn_start[s + 1] - sn_start[s];
            let below = sn_rows_ptr[s + 1] - sn_rows_ptr[s];
            let height = width + below;
            l_ptr[s + 1] = l_ptr[s] + height * width;
            max_update = max_update.max(below * below);
            #[allow(clippy::cast_precision_loss)]
            for k in 0..width {
                let h = (height - k) as f64;
                flops += h * h;
            }
        }
        // The update matrices awaiting their parents are those of the processed children of the
        // supernodes on the current root path; replay the traversal to find their peak.
        let mut stack_sizes: Vec<usize> = Vec::new();
        let mut stack_top = 0usize;
        let mut max_stack = 0usize;
        for s in 0..ns {
            for _ in 0..sn_nchild[s] {
                stack_top -= stack_sizes.pop().expect("children precede their parent");
            }
            let below = sn_rows_ptr[s + 1] - sn_rows_ptr[s];
            if sn_parent[s] != NONE {
                stack_sizes.push(below * below);
                stack_top += below * below;
                max_stack = max_stack.max(stack_top);
            }
        }
        let mut entry_to_l = vec![0usize; nnz];
        for j0 in 0..n {
            for q in col_ptr[j0]..col_ptr[j0 + 1] {
                let (a, b) = (pinv[row_idx[q]], pinv[j0]);
                let (i, j) = if a >= b { (a, b) } else { (b, a) };
                let s = col_sn[j];
                let (first, last) = (sn_start[s], sn_start[s + 1]);
                let height = last - first + sn_rows_ptr[s + 1] - sn_rows_ptr[s];
                let local_row = if i < last {
                    i - first
                } else {
                    let rows = &sn_rows[sn_rows_ptr[s]..sn_rows_ptr[s + 1]];
                    last - first
                        + rows
                            .binary_search(&i)
                            .expect("entry in the supernode's rows")
                };
                entry_to_l[q] = l_ptr[s] + (j - first) * height + local_row;
            }
        }

        Self {
            n,
            perm,
            max_update,
            max_stack,
            l_nnz: l_ptr[ns],
            sn_start,
            sn_rows_ptr,
            sn_rows,
            sn_child_ptr,
            sn_child,
            sn_rel,
            l_ptr,
            entry_to_l,
            flops,
        }
    }

    /// Nonzeros of `L` as stored.
    pub(crate) fn l_nnz(&self) -> usize {
        self.l_nnz
    }

    /// Floating-point operations of one numeric factorization.
    pub(crate) fn flops(&self) -> f64 {
        self.flops
    }

    /// Number of supernodes.
    pub(crate) fn supernodes(&self) -> usize {
        self.sn_start.len() - 1
    }
}

/// The numeric factor `L` over a [`Symbolic`] layout, and the workspace that refills it.
#[derive(Debug, Clone)]
pub(crate) struct Numeric {
    l: Vec<f64>,
    /// The update matrices of the supernodes whose parent is not yet factored, in the order they
    /// were made (a child's parent comes after it in the postorder, so a supernode's children are
    /// the last of them), and the buffers of consumed ones, kept for reuse.
    live: Vec<Vec<f64>>,
    /// Spare buffers by size class: class `k` holds buffers of capacity in `[2^k, 2^(k+1))`, and
    /// bit `k` of `spare_classes` says it is not empty.
    spare: Vec<Vec<Vec<f64>>>,
    spare_classes: u64,
    /// Capacities (in entries) held by `live` and `spare`, kept within `budget`: the storage the
    /// update-matrix stack and the scratch matrix of a copying multifrontal loop would take.
    live_cap: usize,
    spare_cap: usize,
    budget: usize,
    /// Permuted right-hand side workspace for [`Numeric::solve`].
    work: Vec<f64>,
    /// The least acceptable pivot of each (permuted) column, from the matrix's own diagonal.
    pivot_floor: Vec<f64>,
    /// Pivots replaced by [`HUGE_PIVOT`] (or regularized, in `L D Lᵀ`) in the last factorization.
    replaced: usize,
    /// Whether the stored factor is `L D Lᵀ` (unit `L`, `D` on the block diagonals).
    ldl: bool,
    /// The expected pivot sign of each permuted column, for `L D Lᵀ`.
    sign: Vec<f64>,
    /// One panel's pivots, scratch for the trailing update.
    dpanel: Vec<f64>,
    /// The magnitude a cancelled `L D Lᵀ` pivot is regularized to.
    ldl_reg: f64,
    /// Scratch of the dense update kernel and of a panel block's pivots.
    pack: Vec<f64>,
    dblock: Vec<f64>,
    /// The system refused memory for the factor or one of its update matrices: the factor is not
    /// usable, and every later factorization returns at once ([`Numeric::refused`]).
    refused: bool,
}

#[cfg(test)]
thread_local! {
    /// How many of this thread's next factor allocations are refused, as the system refuses one
    /// it has no address space for (tests only).
    static REFUSE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Refuse this thread's next `n` factor allocations ([`room`]), tests only.
#[cfg(test)]
pub(crate) fn refuse_allocations(n: u32) {
    REFUSE.with(|r| r.set(n));
}

/// An empty buffer with room for `len` entries, in one request that may be refused: `None` when
/// the system has no memory for it. A factor is the largest allocation an interior-point solve
/// makes, and a refused request through `Vec`'s own growth aborts the process.
fn room(len: usize) -> Option<Vec<f64>> {
    #[cfg(test)]
    if REFUSE.with(|r| {
        let left = r.get();
        r.set(left.saturating_sub(1));
        left > 0
    }) {
        return None;
    }
    let mut v = Vec::new();
    v.try_reserve_exact(len).ok()?;
    Some(v)
}

#[cfg(test)]
thread_local! {
    /// Factors allocated on this thread, for the tests that check which systems allocate one.
    pub(crate) static NUMERIC_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Numeric {
    /// Allocate the factor and its workspace for `sym`.
    pub(crate) fn new(sym: &Symbolic) -> Self {
        #[cfg(test)]
        NUMERIC_BUILDS.with(|c| c.set(c.get() + 1));
        let l = room(sym.l_nnz).map(|mut l| {
            l.resize(sym.l_nnz, 0.0);
            l
        });
        let refused = l.is_none();
        Self {
            l: l.unwrap_or_default(),
            live: Vec::new(),
            spare: vec![Vec::new(); 64],
            spare_classes: 0,
            live_cap: 0,
            spare_cap: 0,
            budget: sym.max_stack + sym.max_update,
            work: vec![0.0; sym.n],
            pivot_floor: vec![0.0; sym.n],
            replaced: 0,
            ldl: false,
            sign: Vec::new(),
            dpanel: Vec::new(),
            ldl_reg: 0.0,
            pack: Vec::new(),
            dblock: Vec::new(),
            refused,
        }
    }

    /// Whether the system refused memory for this factor or an update matrix: the factor is not
    /// usable, and the caller gives the factorization up.
    pub(crate) fn refused(&self) -> bool {
        self.refused
    }

    /// Factor the symmetric quasi-definite matrix whose lower-triangle values are `values` as
    /// `L D Lᵀ`. `sign[i]` is the pivot sign original index `i` must have (`−1` for a primal
    /// column of the augmented system, `+1` for a dual row). A pivot that has lost its sign, or
    /// fallen below `rel_tol` times its column's diagonal entry in the matrix — the elimination
    /// cancelled it down to rounding noise — becomes `sign · max(|d|, reg)`.
    pub(crate) fn factorize_ldl(
        &mut self,
        sym: &Symbolic,
        values: &[f64],
        sign: &[f64],
        rel_tol: f64,
        reg: f64,
    ) {
        if self.sign.len() != sym.n {
            self.sign = (0..sym.n).map(|k| sign[sym.perm[k]]).collect();
        }
        self.ldl = true;
        self.ldl_reg = reg;
        self.factor(sym, values, rel_tol);
    }

    /// Pivots the last factorization replaced because they were not safely positive.
    pub(crate) fn replaced_pivots(&self) -> usize {
        self.replaced
    }

    /// Factor the matrix whose lower-triangle values are `values`, in the order of the pattern
    /// [`Symbolic::analyze`] was given. A pivot below `pivot_tol` times its own column's diagonal
    /// entry in the matrix is replaced (see the module docs): the elimination has cancelled the
    /// column down to rounding noise, which is what a dependent row looks like.
    pub(crate) fn factorize(&mut self, sym: &Symbolic, values: &[f64], pivot_tol: f64) {
        self.ldl = false;
        self.factor(sym, values, pivot_tol);
    }

    /// The shared multifrontal loop; `tol` is the relative pivot floor for `L Lᵀ` and the
    /// regularization for `L D Lᵀ`.
    fn factor(&mut self, sym: &Symbolic, values: &[f64], tol: f64) {
        if self.refused {
            return;
        }
        debug_assert_eq!(values.len(), sym.entry_to_l.len());
        self.l.fill(0.0);
        for (q, &v) in values.iter().enumerate() {
            let off = sym.entry_to_l.iget(q);
            *self.l.iget_mut(off) += v;
        }
        {
            for s in 0..sym.supernodes() {
                let first = sym.sn_start[s];
                let width = sym.sn_start[s + 1] - first;
                let below = sym.sn_rows_ptr[s + 1] - sym.sn_rows_ptr[s];
                let height = width + below;
                let base = sym.l_ptr[s];
                for k in 0..width {
                    let d = self.l.iget(base + k * height + k);
                    self.pivot_floor.iset(first + k, tol * d.abs());
                }
            }
        }
        self.replaced = 0;

        for s in 0..sym.supernodes() {
            let width = sym.sn_start[s + 1] - sym.sn_start[s];
            let below = sym.sn_rows_ptr[s + 1] - sym.sn_rows_ptr[s];
            let height = width + below;
            let base = sym.l_ptr[s];
            let children = &sym.sn_child[sym.sn_child_ptr[s]..sym.sn_child_ptr[s + 1]];
            let first_kid = self.live.len() - children.len();

            // The children's entries in the front's own columns go in before the panel is
            // factored; their entries in the update part wait for the update matrix.
            for (k, &child) in children.iter().enumerate() {
                let cbelow = sym.sn_rows_ptr[child + 1] - sym.sn_rows_ptr[child];
                let rel = &sym.sn_rel[sym.sn_rows_ptr[child]..sym.sn_rows_ptr[child + 1]];
                extend_add_panel(
                    &self.live[first_kid + k],
                    cbelow,
                    rel,
                    width,
                    height,
                    &mut self.l[base..],
                );
            }

            let Some(mut upd) = self.take_buffer(below * below) else {
                // No memory for the update matrix: the factor cannot be finished.
                self.refused = true;
                self.live.clear();
                self.live_cap = 0;
                return;
            };

            // Dense partial factorization of the front's first `width` columns.
            let block = &mut self.l[base..base + height * width];
            let first = sym.sn_start[s];
            let scale = if self.ldl {
                let sign = &self.sign[first..first + width];
                let floor = &self.pivot_floor[first..first + width];
                self.replaced += factor_panel_ldl(
                    block,
                    height,
                    width,
                    sign,
                    floor,
                    self.ldl_reg,
                    &mut self.pack,
                    &mut self.dblock,
                );
                self.dpanel.clear();
                self.dpanel
                    .extend((0..width).map(|k| block[k * height + k]));
                Some(&self.dpanel[..])
            } else {
                let floor = &self.pivot_floor[first..first + width];
                self.replaced += factor_panel(block, height, width, floor, &mut self.pack);
                None
            };

            // The update matrix `−L21 S L21ᵀ`, written over a reused buffer (no zeroing: every
            // entry of its lower triangle is assigned), then the children's remaining entries.
            if below > 0 {
                upd.resize(below * below, 0.0);
                super::dense::syrk_trap_set(
                    &mut upd,
                    below,
                    below,
                    below,
                    &block[width..],
                    height,
                    width,
                    scale,
                    &mut self.pack,
                );
            }
            for (k, &child) in children.iter().enumerate() {
                let cbelow = sym.sn_rows_ptr[child + 1] - sym.sn_rows_ptr[child];
                let rel = &sym.sn_rel[sym.sn_rows_ptr[child]..sym.sn_rows_ptr[child + 1]];
                extend_add_update(
                    &self.live[first_kid + k],
                    cbelow,
                    rel,
                    width,
                    &mut upd,
                    below,
                );
            }
            while self.live.len() > first_kid {
                let kid = self.live.pop().expect("a child's update matrix");
                self.live_cap -= kid.capacity();
                self.give_back(kid);
            }
            if below > 0 {
                self.live_cap += upd.capacity();
                self.live.push(upd);
            } else {
                self.give_back(upd);
            }
        }
        debug_assert!(
            self.live.is_empty(),
            "every update matrix reached its parent"
        );
    }

    /// A buffer of capacity at least `n` for an update matrix: a spare from the smallest size
    /// class that fits, or a new one, spares dropped (smallest class first) while the new one
    /// would take the held storage past the budget. Constant time per call: a pool searched
    /// linearly made a model with many small fronts quadratic in them (rail507's augmented
    /// system, 4.6× slower).
    fn take_buffer(&mut self, n: usize) -> Option<Vec<f64>> {
        if n == 0 {
            return Some(Vec::new());
        }
        // The smallest class whose every buffer fits, or the top of the class `n` falls in.
        let floor = n.ilog2() as usize;
        let top_fits = self.spare[floor].last().is_some_and(|b| b.capacity() >= n);
        let ceil = if n.is_power_of_two() {
            floor
        } else {
            floor + 1
        };
        let above = self.spare_classes & (u64::MAX << ceil.min(63));
        let class = if top_fits {
            Some(floor)
        } else if ceil < 64 && above != 0 {
            Some(above.trailing_zeros() as usize)
        } else {
            None
        };
        if let Some(k) = class {
            return Some(self.spare_pop(k));
        }
        while self.live_cap + self.spare_cap + n > self.budget && self.spare_classes != 0 {
            let k = self.spare_classes.trailing_zeros() as usize;
            drop(self.spare_pop(k));
        }
        room(n)
    }

    /// Keep a consumed buffer for reuse, dropping spares (smallest first) past the budget.
    fn give_back(&mut self, b: Vec<f64>) {
        let cap = b.capacity();
        if cap == 0 {
            return;
        }
        let k = cap.ilog2() as usize;
        self.spare_cap += cap;
        self.spare[k].push(b);
        self.spare_classes |= 1 << k;
        while self.live_cap + self.spare_cap > self.budget && self.spare_classes != 0 {
            let k = self.spare_classes.trailing_zeros() as usize;
            drop(self.spare_pop(k));
        }
    }

    /// Take the last spare of class `k`, which must not be empty.
    fn spare_pop(&mut self, k: usize) -> Vec<f64> {
        let b = self.spare[k].pop().expect("a spare in a nonempty class");
        if self.spare[k].is_empty() {
            self.spare_classes &= !(1 << k);
        }
        self.spare_cap -= b.capacity();
        b
    }

    /// Solve `L Lᵀ x = rhs` (or `L D Lᵀ x = rhs`) in place (`rhs` in the original index space).
    pub(crate) fn solve(&mut self, sym: &Symbolic, rhs: &mut [f64]) {
        let n = sym.n;
        let w = &mut self.work;
        for k in 0..n {
            w.iset(k, rhs.iget(sym.perm.iget(k)));
        }
        let ns = sym.supernodes();
        // Forward: L y = b.
        for s in 0..ns {
            let first = sym.sn_start[s];
            let width = sym.sn_start[s + 1] - first;
            let rows = &sym.sn_rows[sym.sn_rows_ptr[s]..sym.sn_rows_ptr[s + 1]];
            let height = width + rows.len();
            let block = &self.l[sym.l_ptr[s]..sym.l_ptr[s] + height * width];
            for k in 0..width {
                let col = &block[k * height..(k + 1) * height];
                let xk = if self.ldl {
                    w.iget(first + k)
                } else {
                    w.iget(first + k) / col.iget(k)
                };
                w.iset(first + k, xk);
                for i in k + 1..width {
                    *w.iget_mut(first + i) -= col.iget(i) * xk;
                }
                for (r, &i) in rows.iter().enumerate() {
                    *w.iget_mut(i) -= col.iget(width + r) * xk;
                }
            }
        }
        if self.ldl {
            // D z = y.
            for s in 0..ns {
                let first = sym.sn_start[s];
                let width = sym.sn_start[s + 1] - first;
                let height = width + sym.sn_rows_ptr[s + 1] - sym.sn_rows_ptr[s];
                let base = sym.l_ptr[s];
                for k in 0..width {
                    *w.iget_mut(first + k) /= self.l.iget(base + k * height + k);
                }
            }
        }
        // Backward: Lᵀ x = y.
        for s in (0..ns).rev() {
            let first = sym.sn_start[s];
            let width = sym.sn_start[s + 1] - first;
            let rows = &sym.sn_rows[sym.sn_rows_ptr[s]..sym.sn_rows_ptr[s + 1]];
            let height = width + rows.len();
            let block = &self.l[sym.l_ptr[s]..sym.l_ptr[s] + height * width];
            for k in (0..width).rev() {
                let col = &block[k * height..(k + 1) * height];
                let mut acc = w.iget(first + k);
                for i in k + 1..width {
                    acc -= col.iget(i) * w.iget(first + i);
                }
                for (r, &i) in rows.iter().enumerate() {
                    acc -= col.iget(width + r) * w.iget(i);
                }
                w.iset(first + k, if self.ldl { acc } else { acc / col.iget(k) });
            }
        }
        for k in 0..n {
            rhs.iset(sym.perm.iget(k), w.iget(k));
        }
    }
}

/// Add the columns of the child's update matrix `cmat` (`cb × cb`, column-major, lower part
/// meaningful) that land in the parent's own columns into its block of `L` (leading dimension
/// `height`); `rel` maps the child's rows to positions in the parent's front.
fn extend_add_panel(
    cmat: &[f64],
    cb: usize,
    rel: &[u32],
    width: usize,
    height: usize,
    lblock: &mut [f64],
) {
    for j in 0..cb {
        let rj = rel.iget(j) as usize;
        if rj >= width {
            continue;
        }
        let ccol = &cmat[j * cb..(j + 1) * cb];
        let dst = rj * height;
        for i in j..cb {
            *lblock.iget_mut(dst + rel.iget(i) as usize) += ccol.iget(i);
        }
    }
}

/// Add the columns of the child's update matrix that land past the parent's own columns into
/// the parent's update matrix `upd` (leading dimension `below`).
fn extend_add_update(
    cmat: &[f64],
    cb: usize,
    rel: &[u32],
    width: usize,
    upd: &mut [f64],
    below: usize,
) {
    for j in 0..cb {
        let rj = rel.iget(j) as usize;
        if rj < width {
            continue;
        }
        let ccol = &cmat[j * cb..(j + 1) * cb];
        let dst = (rj - width) * below;
        for i in j..cb {
            *upd.iget_mut(dst + rel.iget(i) as usize - width) += ccol.iget(i);
        }
    }
}

/// Columns of a panel factored together before their update reaches the rest of the panel.
const PANEL_BLOCK: usize = 32;

/// Factor the panel `[L11; L21]` (`height × width`, column-major) in place: `L11 L11ᵀ = F11`,
/// `L21 = F21 L11⁻ᵀ`. A pivot at or below its `floor` is replaced. Returns the number replaced.
/// Blocked: each block of [`PANEL_BLOCK`] columns is factored column by column, then applied to
/// the panel's remaining columns in one rank-`k` update.
fn factor_panel(
    block: &mut [f64],
    height: usize,
    width: usize,
    floor: &[f64],
    pack: &mut Vec<f64>,
) -> usize {
    let mut replaced = 0;
    let mut c0 = 0;
    while c0 < width {
        let c1 = (c0 + PANEL_BLOCK).min(width);
        for k in c0..c1 {
            let (done, rest) = block.split_at_mut((k + 1) * height);
            let colk = &mut done[k * height..];
            let d = colk.iget(k);
            if d > floor.iget(k) && d.is_finite() {
                let r = d.sqrt();
                colk.iset(k, r);
                let inv = 1.0 / r;
                for v in &mut colk[k + 1..] {
                    *v *= inv;
                }
            } else {
                colk.iset(k, HUGE_PIVOT);
                for v in &mut colk[k + 1..] {
                    *v = 0.0;
                }
                replaced += 1;
                continue;
            }
            // Right-looking rank-1 update of the block's remaining columns.
            let colk = &done[k * height..(k + 1) * height];
            for j in k + 1..c1 {
                let ljk = colk.iget(j);
                if ljk == 0.0 {
                    continue;
                }
                let colj = &mut rest[(j - k - 1) * height..(j - k) * height];
                for i in j..height {
                    *colj.iget_mut(i) -= colk.iget(i) * ljk;
                }
            }
        }
        if c1 < width {
            let (left, right) = block.split_at_mut(c1 * height);
            super::dense::syrk_trap_sub(
                &mut right[c1..],
                height,
                height - c1,
                width - c1,
                &left[c0 * height + c1..],
                height,
                c1 - c0,
                None,
                pack,
            );
        }
        c0 = c1;
    }
    replaced
}

/// Factor the panel `[F11; F21]` (`height × width`, column-major) in place as `L D Lᵀ`: the
/// diagonal holds `D`, below it the unit-diagonal `L`. A pivot `d` with `sign[k] · d ≤ floor[k]` is
/// set to `sign[k] · max(|d|, reg)`. Returns the number regularized. Blocked like
/// [`factor_panel`].
#[allow(clippy::too_many_arguments)]
fn factor_panel_ldl(
    block: &mut [f64],
    height: usize,
    width: usize,
    sign: &[f64],
    floor: &[f64],
    reg: f64,
    pack: &mut Vec<f64>,
    dblock: &mut Vec<f64>,
) -> usize {
    let mut regularized = 0;
    let mut c0 = 0;
    while c0 < width {
        let c1 = (c0 + PANEL_BLOCK).min(width);
        for k in c0..c1 {
            let (done, rest) = block.split_at_mut((k + 1) * height);
            let colk = &mut done[k * height..];
            let mut d = colk.iget(k);
            let s = sign.iget(k);
            if (d * s).partial_cmp(&floor.iget(k)) != Some(std::cmp::Ordering::Greater) {
                d = s * d.abs().max(reg);
                regularized += 1;
            }
            colk.iset(k, d);
            let inv = 1.0 / d;
            // Right-looking update of the block's remaining columns with the unscaled column,
            // then scale it into L.
            for j in k + 1..c1 {
                let fjk = colk.iget(j);
                if fjk == 0.0 {
                    continue;
                }
                let ljk = fjk * inv;
                let colj = &mut rest[(j - k - 1) * height..(j - k) * height];
                for i in j..height {
                    *colj.iget_mut(i) -= colk.iget(i) * ljk;
                }
            }
            for v in &mut colk[k + 1..] {
                *v *= inv;
            }
        }
        if c1 < width {
            dblock.clear();
            dblock.extend((c0..c1).map(|k| block.iget(k * height + k)));
            let (left, right) = block.split_at_mut(c1 * height);
            super::dense::syrk_trap_sub(
                &mut right[c1..],
                height,
                height - c1,
                width - c1,
                &left[c0 * height + c1..],
                height,
                c1 - c0,
                Some(dblock),
                pack,
            );
        }
        c0 = c1;
    }
    regularized
}

/// The lower pattern permuted by `pinv`, column-wise with ascending rows: entry `(i, j)` of the
/// input lands at `(max, min)` of `(pinv[i], pinv[j])`.
fn permuted_lower(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    pinv: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let mut cnt = vec![0usize; n + 1];
    for j in 0..n {
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            let (a, b) = (pinv[i], pinv[j]);
            cnt[a.min(b) + 1] += 1;
        }
    }
    for j in 0..n {
        cnt[j + 1] += cnt[j];
    }
    let mut next = cnt.clone();
    let mut rows = vec![0usize; col_ptr[n]];
    for j in 0..n {
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            let (a, b) = (pinv[i], pinv[j]);
            let (r, c) = if a >= b { (a, b) } else { (b, a) };
            rows[next[c]] = r;
            next[c] += 1;
        }
    }
    for j in 0..n {
        rows[cnt[j]..cnt[j + 1]].sort_unstable();
    }
    (cnt, rows)
}

/// The elimination tree of a symmetric matrix from its lower pattern (Liu 1986, with path
/// compression through a virtual-ancestor array). Row `i`'s off-diagonal entries `(i, j)`, `j < i`,
/// are the column-`j` entries below the diagonal.
fn etree_lower(n: usize, c_ptr: &[usize], c_row: &[usize]) -> Vec<usize> {
    // Visit row by row: build the row-wise (upper) pattern first.
    let mut r_cnt = vec![0usize; n + 1];
    for j in 0..n {
        for &i in &c_row[c_ptr[j]..c_ptr[j + 1]] {
            if i > j {
                r_cnt[i + 1] += 1;
            }
        }
    }
    for i in 0..n {
        r_cnt[i + 1] += r_cnt[i];
    }
    let mut next = r_cnt.clone();
    let mut r_col = vec![0usize; r_cnt[n]];
    for j in 0..n {
        for &i in &c_row[c_ptr[j]..c_ptr[j + 1]] {
            if i > j {
                r_col[next[i]] = j;
                next[i] += 1;
            }
        }
    }
    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];
    for i in 0..n {
        for &j0 in &r_col[r_cnt[i]..r_cnt[i + 1]] {
            let mut j = j0;
            while j != NONE && j < i {
                let next_j = ancestor[j];
                ancestor[j] = i;
                if next_j == NONE {
                    parent[j] = i;
                }
                j = next_j;
            }
        }
    }
    parent
}

/// A postorder of the forest `parent` (`post[k]` = the node visited `k`-th), children visited in
/// ascending order.
fn postorder(n: usize, parent: &[usize]) -> Vec<usize> {
    let mut head = vec![NONE; n];
    let mut next = vec![NONE; n];
    for j in (0..n).rev() {
        let p = parent[j];
        if p != NONE {
            next[j] = head[p];
            head[p] = j;
        }
    }
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<usize> = Vec::new();
    for root in 0..n {
        if parent[root] != NONE {
            continue;
        }
        stack.push(root);
        while let Some(&top) = stack.last() {
            let c = head[top];
            if c == NONE {
                stack.pop();
                post.push(top);
            } else {
                head[top] = next[c];
                stack.push(c);
            }
        }
    }
    post
}

/// Column counts of `L` (diagonal included) for a postordered elimination tree, by the row-subtree
/// skeleton method of Gilbert, Ng & Peyton (1994).
fn column_counts(n: usize, c_ptr: &[usize], c_row: &[usize], parent: &[usize]) -> Vec<usize> {
    // With the tree postordered, node j's first descendant is the smallest label in its subtree.
    let mut first = vec![NONE; n];
    let mut delta = vec![0isize; n];
    for k in 0..n {
        let mut j = k;
        delta[k] = isize::from(first[k] == NONE);
        while j != NONE && first[j] == NONE {
            first[j] = k;
            j = parent[j];
        }
    }
    let mut maxfirst = vec![NONE; n];
    let mut prevleaf = vec![NONE; n];
    let mut ancestor: Vec<usize> = (0..n).collect();
    for j in 0..n {
        if parent[j] != NONE {
            delta[parent[j]] -= 1;
        }
        // Each entry (i, j), i > j, says j may be a leaf of row i's subtree.
        for &i in &c_row[c_ptr[j]..c_ptr[j + 1]] {
            if i <= j {
                continue;
            }
            if maxfirst[i] != NONE && first[j] <= maxfirst[i] {
                continue;
            }
            maxfirst[i] = first[j];
            let jprev = prevleaf[i];
            prevleaf[i] = j;
            delta[j] += 1;
            if jprev != NONE {
                // The least common ancestor of the previous leaf and j, with path compression.
                let mut q = jprev;
                while q != ancestor[q] {
                    q = ancestor[q];
                }
                let mut s = jprev;
                while s != q {
                    let sp = ancestor[s];
                    ancestor[s] = q;
                    s = sp;
                }
                delta[q] -= 1;
            }
        }
        if parent[j] != NONE {
            ancestor[j] = parent[j];
        }
    }
    let mut cc: Vec<isize> = delta;
    for j in 0..n {
        if parent[j] != NONE {
            let v = cc[j];
            cc[parent[j]] += v;
        }
    }
    cc.into_iter()
        .map(|v| usize::try_from(v).expect("a column count is positive"))
        .collect()
}

/// Merge each supernode into its parent when the parent starts right after it and the merge adds
/// few explicit zeros (relaxed amalgamation). Returns the new partition and the supernodal tree.
fn amalgamate(
    sn_start: &[usize],
    parent: &[usize],
    colcount: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let ns = sn_start.len() - 1;
    // Supernodal parent: the supernode of the column-tree parent of the last column.
    let mut col_sn = vec![0usize; *sn_start.last().unwrap_or(&0)];
    for s in 0..ns {
        for j in sn_start[s]..sn_start[s + 1] {
            col_sn[j] = s;
        }
    }
    let sn_parent_of = |s: usize, col_sn: &[usize]| {
        let last = sn_start[s + 1] - 1;
        let p = parent[last];
        if p == NONE { NONE } else { col_sn[p] }
    };
    // Per supernode: width, height of its first column (the stored height), and true nonzeros.
    let mut width = vec![0usize; ns];
    let mut height = vec![0usize; ns];
    let mut nz = vec![0usize; ns];
    for s in 0..ns {
        width[s] = sn_start[s + 1] - sn_start[s];
        height[s] = colcount[sn_start[s]];
        nz[s] = (sn_start[s]..sn_start[s + 1]).map(|j| colcount[j]).sum();
    }
    // Merge greedily in postorder: a merged supernode is identified by its parent's id; `rep`
    // tracks which original supernode now represents each.
    let mut alive = vec![true; ns];
    let mut start = sn_start[..ns].to_vec();
    for s in 0..ns {
        let p = sn_parent_of(s, &col_sn);
        if p == NONE || p != s + 1 {
            continue;
        }
        // `s` (possibly already absorbing earlier ones) ends right before `p` starts.
        let w = width[s] + width[p];
        // Height of the merged first column: s's columns plus p's first-column height.
        let h = width[s] + height[p];
        let stored = (0..w).map(|k| h - k).sum::<usize>();
        let true_nz = nz[s] + nz[p];
        #[allow(clippy::cast_precision_loss)]
        let frac = (stored - true_nz.min(stored)) as f64 / stored as f64;
        let merge = w <= RELAX_ALWAYS
            || (w <= RELAX_SMALL && frac < RELAX_FRAC_SMALL)
            || (w <= RELAX_MEDIUM && frac < RELAX_FRAC_MEDIUM);
        if merge {
            alive[s] = false;
            start[p] = start[s];
            width[p] = w;
            height[p] = h;
            nz[p] = true_nz;
        }
    }
    let mut new_start: Vec<usize> = Vec::with_capacity(ns + 1);
    for s in 0..ns {
        if alive[s] {
            new_start.push(start[s]);
        }
    }
    new_start.push(*sn_start.last().unwrap_or(&0));
    let nn = new_start.len() - 1;
    let n = *sn_start.last().unwrap_or(&0);
    let mut col_new = vec![0usize; n];
    for s in 0..nn {
        for j in new_start[s]..new_start[s + 1] {
            col_new[j] = s;
        }
    }
    let mut new_parent = vec![NONE; nn];
    for s in 0..nn {
        let last = new_start[s + 1] - 1;
        let p = parent[last];
        new_parent[s] = if p == NONE { NONE } else { col_new[p] };
    }
    (new_start, new_parent)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dense lower triangle of a random SPD matrix `B Bᵀ + n I` in CSC.
    fn spd_lower(
        n: usize,
        density: f64,
        seed: u64,
    ) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
        let mut state = seed;
        let mut rnd = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[allow(clippy::cast_precision_loss)]
            let v = (state >> 11) as f64 / (1u64 << 53) as f64;
            v
        };
        // Sparse B with a few entries per column, then M = B Bᵀ + I dense, sparsified by pattern.
        let m = n;
        let mut b = vec![0.0f64; n * m];
        for j in 0..m {
            for i in 0..n {
                if i == j || rnd() < density {
                    b[i * m + j] = rnd() - 0.5;
                }
            }
        }
        let mut full = vec![0.0f64; n * n];
        for i in 0..n {
            for k in 0..n {
                let mut s = 0.0;
                for j in 0..m {
                    s += b[i * m + j] * b[k * m + j];
                }
                full[i * n + k] = s;
            }
            full[i * n + i] += 1.0;
        }
        let mut col_ptr = vec![0usize];
        let mut row_idx = Vec::new();
        let mut val = Vec::new();
        for j in 0..n {
            for i in j..n {
                if i == j || full[i * n + j] != 0.0 {
                    row_idx.push(i);
                    val.push(full[i * n + j]);
                }
            }
            col_ptr.push(row_idx.len());
        }
        (col_ptr, row_idx, val, full)
    }

    fn check_solve(n: usize, density: f64, seed: u64, order: &[usize]) {
        let (cp, ri, v, full) = spd_lower(n, density, seed);
        let sym = Symbolic::analyze(n, &cp, &ri, order);
        let mut num = Numeric::new(&sym);
        num.factorize(&sym, &v, 1e-30);
        assert_eq!(num.replaced_pivots(), 0);
        let x_true: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.1).collect();
        let mut b = vec![0.0; n];
        for i in 0..n {
            for k in 0..n {
                b[i] += full[i * n + k] * x_true[k];
            }
        }
        num.solve(&sym, &mut b);
        for i in 0..n {
            assert!(
                (b[i] - x_true[i]).abs() < 1e-8,
                "x[{i}] = {} vs {}",
                b[i],
                x_true[i]
            );
        }
    }

    /// A factor the system has no memory for is refused, not aborted on: refused for `L` when
    /// the factor is allocated, or for an update matrix while it is factored. The factor then
    /// reports it and every later factorization returns at once. Before this a refused update
    /// matrix aborted the process, as the interior-point arm of a root LP race did under an
    /// 8 GiB cap.
    #[test]
    fn a_factor_the_system_has_no_memory_for_is_refused() {
        let n = 60;
        let (cp, ri, v, _) = spd_lower(n, 0.1, 7);
        let order: Vec<usize> = (0..n).collect();
        let sym = Symbolic::analyze(n, &cp, &ri, &order);
        // At allocation.
        refuse_allocations(1);
        let mut num = Numeric::new(&sym);
        refuse_allocations(0);
        assert!(num.refused(), "no memory for L");
        num.factorize(&sym, &v, 1e-30);
        assert!(num.refused());
        // While factoring: L fits, the first update matrix does not.
        let mut num = Numeric::new(&sym);
        assert!(!num.refused());
        refuse_allocations(1);
        num.factorize(&sym, &v, 1e-30);
        refuse_allocations(0);
        assert!(num.refused(), "no memory for an update matrix");
        assert!(num.live.is_empty(), "no partial update matrix is kept");
        // A factor with memory still solves.
        check_solve(n, 0.1, 7, &order);
    }

    #[test]
    fn solves_small_spd_systems_in_natural_order() {
        for (n, d, seed) in [
            (1, 0.0, 1),
            (2, 0.5, 2),
            (7, 0.2, 3),
            (30, 0.05, 4),
            (60, 0.02, 5),
        ] {
            let order: Vec<usize> = (0..n).collect();
            check_solve(n, d, seed, &order);
        }
    }

    #[test]
    fn solves_under_a_scrambled_order() {
        let n = 50;
        let mut order: Vec<usize> = (0..n).collect();
        order.reverse();
        order.swap(3, 17);
        check_solve(n, 0.04, 9, &order);
    }

    #[test]
    fn diagonal_and_tridiagonal_patterns() {
        // Tridiagonal SPD: 4 on the diagonal, -1 off it.
        let n = 40;
        let mut cp = vec![0usize];
        let mut ri = Vec::new();
        let mut v = Vec::new();
        for j in 0..n {
            ri.push(j);
            v.push(4.0);
            if j + 1 < n {
                ri.push(j + 1);
                v.push(-1.0);
            }
            cp.push(ri.len());
        }
        let order: Vec<usize> = (0..n).collect();
        let sym = Symbolic::analyze(n, &cp, &ri, &order);
        assert!(sym.l_nnz() >= 2 * n - 1);
        let mut num = Numeric::new(&sym);
        num.factorize(&sym, &v, 1e-30);
        let mut b = vec![0.0; n];
        let x: Vec<f64> = (0..n).map(|i| (i % 3) as f64 - 1.0).collect();
        for i in 0..n {
            b[i] = 4.0 * x[i];
            if i > 0 {
                b[i] -= x[i - 1];
            }
            if i + 1 < n {
                b[i] -= x[i + 1];
            }
        }
        num.solve(&sym, &mut b);
        for i in 0..n {
            assert!((b[i] - x[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn a_zero_pivot_is_replaced_and_its_component_vanishes() {
        // diag(2, 0, 3): the middle pivot is rejected, the others solve exactly.
        let cp = vec![0, 1, 2, 3];
        let ri = vec![0, 1, 2];
        let v = vec![2.0, 0.0, 3.0];
        let order = vec![0, 1, 2];
        let sym = Symbolic::analyze(3, &cp, &ri, &order);
        let mut num = Numeric::new(&sym);
        num.factorize(&sym, &v, 1e-30);
        assert_eq!(num.replaced_pivots(), 1);
        let mut b = vec![2.0, 5.0, 3.0];
        num.solve(&sym, &mut b);
        assert!((b[0] - 1.0).abs() < 1e-15);
        assert!(b[1].abs() < 1e-100);
        assert!((b[2] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn ldl_solves_a_quasi_definite_augmented_system() {
        // K = [-D Aᵀ; A δ] with A 2×3: x indices 0..3, y indices 3..5.
        let d = [2.0, 0.5, 1.0e-6];
        let a = [[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]];
        let delta = 1e-3;
        let n = 5;
        let mut cp = vec![0usize];
        let mut ri = Vec::new();
        let mut v = Vec::new();
        for j in 0..3 {
            ri.push(j);
            v.push(-d[j]);
            for i in 0..2 {
                if a[i][j] != 0.0 {
                    ri.push(3 + i);
                    v.push(a[i][j]);
                }
            }
            cp.push(ri.len());
        }
        for i in 0..2 {
            ri.push(3 + i);
            v.push(delta);
            cp.push(ri.len());
        }
        let sign = [-1.0, -1.0, -1.0, 1.0, 1.0];
        let x_true = [1.0, -2.0, 0.5, 3.0, -1.0];
        // b = K x_true
        let mut b = vec![0.0; n];
        for j in 0..3 {
            b[j] += -d[j] * x_true[j];
            for i in 0..2 {
                b[j] += a[i][j] * x_true[3 + i];
                b[3 + i] += a[i][j] * x_true[j];
            }
        }
        for i in 0..2 {
            b[3 + i] += delta * x_true[3 + i];
        }
        for order in [
            vec![0, 1, 2, 3, 4],
            vec![4, 3, 2, 1, 0],
            vec![3, 0, 4, 1, 2],
        ] {
            let sym = Symbolic::analyze(n, &cp, &ri, &order);
            let mut num = Numeric::new(&sym);
            num.factorize_ldl(&sym, &v, &sign, 1e-14, 1e-8);
            assert_eq!(num.replaced_pivots(), 0);
            let mut x = b.clone();
            num.solve(&sym, &mut x);
            for k in 0..n {
                assert!(
                    (x[k] - x_true[k]).abs() < 1e-9,
                    "{order:?}: x[{k}] = {} vs {}",
                    x[k],
                    x_true[k]
                );
            }
        }
    }

    #[test]
    fn column_counts_match_a_dense_symbolic_factorization() {
        let n = 45;
        let (cp, ri, _, _) = spd_lower(n, 0.03, 21);
        let order: Vec<usize> = (0..n).collect();
        let mut pinv = vec![0; n];
        for (k, &i) in order.iter().enumerate() {
            pinv[i] = k;
        }
        let (c_ptr, c_row) = permuted_lower(n, &cp, &ri, &pinv);
        let parent0 = etree_lower(n, &c_ptr, &c_row);
        let post = postorder(n, &parent0);
        let mut pinv2 = vec![0; n];
        for (k, &j) in post.iter().enumerate() {
            pinv2[order[j]] = k;
        }
        let (c_ptr, c_row) = permuted_lower(n, &cp, &ri, &pinv2);
        let parent = etree_lower(n, &c_ptr, &c_row);
        let cc = column_counts(n, &c_ptr, &c_row, &parent);
        // Dense boolean symbolic elimination.
        let mut pat = vec![false; n * n];
        for j in 0..n {
            for &i in &c_row[c_ptr[j]..c_ptr[j + 1]] {
                pat[i * n + j] = true;
            }
        }
        for k in 0..n {
            for i in k + 1..n {
                if pat[i * n + k] {
                    for j in k + 1..=i {
                        if pat[j * n + k] {
                            pat[i * n + j] = true;
                        }
                    }
                }
            }
        }
        for j in 0..n {
            let count = (j..n).filter(|&i| pat[i * n + j]).count();
            assert_eq!(cc[j], count, "column {j}");
        }
    }
}
