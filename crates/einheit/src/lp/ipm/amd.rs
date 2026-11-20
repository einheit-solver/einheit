//! **Approximate minimum degree (AMD) ordering** — the fill-reducing symmetric permutation applied
//! before the sparse factorization of each interior-point system: the normal equations `A·Θ·Aᵀ`,
//! the column-space normal equations, and the augmented system.
//!
//! The algorithm is the one of Amestoy, Davis & Duff, "An approximate minimum degree ordering
//! algorithm", SIAM J. Matrix Anal. Appl. 17(4), 1996. It simulates symmetric Gaussian elimination
//! on the graph of the matrix and always eliminates a node of (approximately) minimum degree next.
//! The elimination graph is never formed; it is represented by a **quotient graph** of two kinds of
//! node:
//!
//! - **Variables** are the nodes not yet eliminated. Variable `i` holds the list of elements it
//!   belongs to (`E_i`) followed by the variables it is still adjacent to through an original entry
//!   (`A_i`).
//! - **Elements** are eliminated nodes. Eliminating pivot `p` turns it into element `p` with the
//!   variable list `L_p = (A_p ∪ ⋃_{e ∈ E_p} L_e) \ {p}`: the clique the elimination creates. Every
//!   element of `E_p` is contained in `L_p` and is **absorbed** into `p` (its storage is released),
//!   which is why the quotient graph never needs more storage than the original graph.
//!
//! A true minimum-degree code spends most of its time on degrees: the exact degree of a variable is
//! the size of a union of element lists. AMD replaces it with an upper bound that is cheap to update
//! for every variable `i` of `L_p` after each pivot:
//!
//! `d_i ≤ min( n_live − |i|,  d_i_previous + |L_p \ i|,  |A_i \ i| + |L_p \ i| + Σ_{e ∈ E_i \ p} |L_e \ L_p| )`
//!
//! where every `|L_e \ L_p|` costs one pass over the element lists of `L_p`'s variables. The other
//! devices of the paper are all here:
//!
//! - **Supervariables.** Variables with equal lists are indistinguishable: they keep equal degrees
//!   and are eliminated together. After every pivot the variables of `L_p` are hashed by their lists
//!   and equal-hash pairs are compared; a match is merged into one supervariable of weight
//!   `|i| + |j|`. Degrees are *external* — they exclude the variable's own supervariable.
//! - **Mass elimination.** A variable of `L_p` adjacent to nothing but element `p` is eliminated
//!   together with `p`; its elimination adds no edge the clique `L_p` does not already hold.
//! - **Aggressive absorption.** An element `e` with `L_e ⊆ L_p` (seen as `|L_e \ L_p| = 0`) is
//!   absorbed into `p` even when it does not contain the pivot.
//! - **Dense nodes.** A node of degree above `max(16, 10·√n)` would make every degree update that
//!   touches it expensive; it is removed before the elimination starts and ordered last.
//!
//! ## Storage
//!
//! All lists live in one flat `usize` workspace. The new element's list is written over the pivot's
//! own list when the pivot belongs to no element, and appended at the free end otherwise; when the
//! free end reaches the end of the workspace, garbage collection slides every live list to the
//! front. The quotient graph never outgrows the initial graph's `nnz`, so `nnz + n` slots always
//! suffice (the extra `n` holds the element list being built); a fifth more keeps compactions rare.
//! Nothing is allocated per pivot.
//!
//! ## Output
//!
//! The ordering is a postorder of the assembly tree — each element's parent is the element that
//! absorbed it — with every element's pivot followed by the variables eliminated with it. Any
//! topological order of the elimination tree has the same fill (Liu, "The role of elimination trees
//! in sparse factorization", SIAM J. Matrix Anal. Appl. 11(1), 1990), so this is the fill of the
//! elimination sequence itself, with each supernode's columns contiguous. Ties are broken
//! deterministically, and the ordering depends only on the symmetric pattern: not on which triangle
//! the caller passed, on duplicates, or on the order of the entries within a column.

use crate::lp::unchecked::IndexUnchecked;

/// "No node" in the linked lists and links.
const NONE: usize = usize::MAX;

// Node states. A node is a variable until it is eliminated, merged into a supervariable or found
// dense; the terminal state also says what `link` points at.

/// A principal variable that is not in the current pivot's element.
const VAR: u8 = 0;
/// A principal variable of the current pivot's element `L_p`; reset to [`VAR`] before the next
/// pivot.
const VAR_IN_LP: u8 = 1;
/// A live element.
const ELEMENT: u8 = 2;
/// An element absorbed into the element `link[e]`.
const ABSORBED: u8 = 3;
/// A non-principal variable, merged into the supervariable whose principal variable is `link[i]`.
const MERGED: u8 = 4;
/// A variable eliminated together with the pivot `link[i]` (mass elimination).
const MASS_ELIMINATED: u8 = 5;
/// A dense node: taken out of the graph before the elimination and ordered last.
const DENSE: u8 = 6;

/// A node is dense when its degree exceeds `max(DENSE_MIN, DENSE_ALPHA·√n)`: the default rule of the
/// authors' published implementation (Amestoy, Davis & Duff, "Algorithm 837: AMD, an approximate
/// minimum degree ordering algorithm", ACM Trans. Math. Softw. 30(3), 2004).
const DENSE_ALPHA: f64 = 10.0;
/// Lower bound of the dense threshold, so that no node of a small matrix counts as dense.
const DENSE_MIN: usize = 16;

/// `wflg` restarts at 1 before it can approach overflow. It advances by at most `n + 1` per pivot,
/// so no input that fits in memory reaches this.
const WFLG_LIMIT: usize = usize::MAX / 2;

/// Fill-reducing ordering of a symmetric pattern by approximate minimum degree
/// (Amestoy, Davis & Duff, "An approximate minimum degree ordering algorithm", SIAM J. Matrix Anal.
/// Appl. 17(4), 1996).
///
/// `n` is the dimension; `col_ptr` (len n+1) / `row_idx` give the pattern in CSC. The pattern may
/// hold both triangles or only one, and may include the diagonal; the ordering treats it as the
/// symmetric pattern of A + Aᵀ with the diagonal ignored. Duplicates are allowed.
/// Returns `perm` of length n with `perm[k]` = the original index eliminated k-th.
///
/// The result is a postorder of the elimination's assembly tree, so the columns of every supernode
/// are contiguous.
///
/// # Panics
///
/// On a malformed pattern: `col_ptr` not of length `n + 1` or decreasing, `col_ptr[n]` past the end
/// of `row_idx`, or a row index `≥ n`.
pub(crate) fn amd_order(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Vec<usize> {
    check_pattern(n, col_ptr, row_idx);
    if n == 0 {
        return Vec::new();
    }
    let mut graph = QuotientGraph::new(n, col_ptr, row_idx, None);
    graph.eliminate();
    graph.ordering()
}

/// Rejects a malformed pattern up front, so that every later index into it is in range by
/// construction.
fn check_pattern(n: usize, col_ptr: &[usize], row_idx: &[usize]) {
    assert_eq!(
        col_ptr.len(),
        n + 1,
        "amd_order: col_ptr must hold n + 1 entries"
    );
    assert!(
        col_ptr.windows(2).all(|pair| pair[0] <= pair[1]),
        "amd_order: col_ptr must be non-decreasing"
    );
    let end = col_ptr[n];
    assert!(
        end <= row_idx.len(),
        "amd_order: col_ptr[n] exceeds row_idx.len()"
    );
    assert!(
        row_idx[col_ptr[0]..end].iter().all(|&i| i < n),
        "amd_order: row index out of range"
    );
}

/// The degree above which a node counts as dense, for dimension `n`.
fn dense_threshold(n: usize) -> usize {
    let scaled = (DENSE_ALPHA * (n as f64).sqrt()) as usize;
    scaled.max(DENSE_MIN)
}

/// The quotient graph and every workspace of the elimination, all indexed by node.
struct QuotientGraph {
    n: usize,
    /// Every adjacency list, in one flat array.
    iw: Vec<usize>,
    /// First free slot of `iw`.
    pfree: usize,
    /// Start of a node's list in `iw`.
    pe: Vec<usize>,
    /// Length of a node's list; zero once the node owns no storage.
    len: Vec<usize>,
    /// Variable: the number of leading list entries that are elements, `|E_i|`.
    elen: Vec<usize>,
    /// Principal variable: the supervariable's weight `|i|`. Element: the number of variables its
    /// pivot step eliminated. Zero for a non-principal variable.
    nv: Vec<usize>,
    /// Variable: the approximate external degree. Element: the weighted size `|L_e|`.
    degree: Vec<usize>,
    /// Element scratch: `w[e] − wflg = |L_e \ L_p|` while pivot `p` is processed.
    w: Vec<usize>,
    /// One of the state constants.
    state: Vec<u8>,
    /// The absorbing element, the principal variable or the pivot, depending on `state`.
    link: Vec<usize>,
    /// Degree lists: `head[d]` is the first variable of approximate degree `d`, `next` / `prev`
    /// link the rest.
    head: Vec<usize>,
    next: Vec<usize>,
    prev: Vec<usize>,
    /// Supervariable detection: hash buckets over the variables of `L_p`.
    hash_head: Vec<usize>,
    hash_next: Vec<usize>,
    hash_of: Vec<usize>,
    /// Stamps for comparing two variable lists.
    mark: Vec<usize>,
    /// Nodes removed as dense.
    ndense: usize,
    /// Garbage collections run, so the tests can prove they exercise compaction.
    #[cfg(test)]
    compactions: usize,
}

impl QuotientGraph {
    /// Builds the graph of `A + Aᵀ` without the diagonal: sorted, duplicate-free adjacency lists
    /// packed at the front of `iw`, dense nodes removed, every other node a weight-one variable in
    /// its degree list. `elbow` overrides the free space beyond `nnz + n` (the tests use it to force
    /// compactions).
    fn new(n: usize, col_ptr: &[usize], row_idx: &[usize], elbow: Option<usize>) -> Self {
        // Raw degree of every node in A + Aᵀ: an off-diagonal entry counts once at each end.
        let mut cursor = vec![0usize; n];
        for j in 0..n {
            for k in col_ptr.iget(j)..col_ptr.iget(j + 1) {
                let i = row_idx.iget(k);
                if i != j {
                    *cursor.iget_mut(i) += 1;
                    *cursor.iget_mut(j) += 1;
                }
            }
        }
        let mut start = vec![0usize; n + 1];
        let mut raw = 0;
        for i in 0..n {
            raw += cursor.iget(i);
            start.iset(i + 1, raw);
        }

        // Both ends of every entry: unsorted lists, duplicates included.
        let mut scattered = vec![0usize; raw];
        cursor.copy_from_slice(&start[..n]);
        for j in 0..n {
            for k in col_ptr.iget(j)..col_ptr.iget(j + 1) {
                let i = row_idx.iget(k);
                if i != j {
                    scattered.iset(cursor.iget(i), j);
                    *cursor.iget_mut(i) += 1;
                    scattered.iset(cursor.iget(j), i);
                    *cursor.iget_mut(j) += 1;
                }
            }
        }

        // Transpose: walking the nodes in order appends each one to its neighbours' lists, so every
        // list comes out sorted. The graph is symmetric, so the transpose is the same graph.
        let mut iw = vec![0usize; raw];
        cursor.copy_from_slice(&start[..n]);
        for j in 0..n {
            for k in start.iget(j)..start.iget(j + 1) {
                let i = scattered.iget(k);
                iw.iset(cursor.iget(i), j);
                *cursor.iget_mut(i) += 1;
            }
        }
        drop(scattered);

        // Drop the duplicates, adjacent once sorted, and pack the lists from the front.
        let mut pe = vec![0usize; n];
        let mut len = cursor;
        let mut nnz = 0;
        for i in 0..n {
            pe.iset(i, nnz);
            let mut last = NONE;
            for k in start.iget(i)..start.iget(i + 1) {
                let j = iw.iget(k);
                if j != last {
                    iw.iset(nnz, j);
                    nnz += 1;
                    last = j;
                }
            }
            len.iset(i, nnz - pe.iget(i));
        }

        // Dense nodes leave the graph before the elimination starts.
        let threshold = dense_threshold(n);
        let mut state = vec![VAR; n];
        let mut ndense = 0;
        for i in 0..n {
            if len.iget(i) > threshold {
                state.iset(i, DENSE);
                ndense += 1;
            }
        }
        if ndense > 0 {
            let mut dst = 0;
            for i in 0..n {
                let s = pe.iget(i);
                let l = len.iget(i);
                pe.iset(i, dst);
                if state.iget(i) != DENSE {
                    for k in s..s + l {
                        let j = iw.iget(k);
                        if state.iget(j) != DENSE {
                            iw.iset(dst, j);
                            dst += 1;
                        }
                    }
                }
                len.iset(i, dst - pe.iget(i));
            }
            nnz = dst;
        }
        iw.resize(nnz + n + elbow.unwrap_or(nnz / 5), 0);

        // Every remaining node is a weight-one variable whose degree is its list length. Inserting
        // in descending order puts the lowest index first in each degree list.
        let degree = len.clone();
        let mut head = vec![NONE; n];
        let mut next = vec![NONE; n];
        let mut prev = vec![NONE; n];
        for i in (0..n).rev() {
            if state.iget(i) == VAR {
                list_insert(&mut head, &mut next, &mut prev, i, degree.iget(i));
            }
        }

        Self {
            n,
            iw,
            pfree: nnz,
            pe,
            len,
            elen: vec![0; n],
            nv: vec![1; n],
            degree,
            w: vec![0; n],
            state,
            link: vec![NONE; n],
            head,
            next,
            prev,
            hash_head: vec![NONE; n],
            hash_next: vec![NONE; n],
            hash_of: vec![0; n],
            mark: vec![0; n],
            ndense,
            #[cfg(test)]
            compactions: 0,
        }
    }

    /// The elimination: pick a variable of minimum approximate degree, turn it into an element,
    /// update the quotient graph around it, and repeat until every non-dense node is eliminated.
    fn eliminate(&mut self) {
        let n = self.n;
        let live = n - self.ndense;
        let mut pfree = self.pfree;
        #[cfg(test)]
        let mut compactions = 0;
        let QuotientGraph {
            iw,
            pe,
            len,
            elen,
            nv,
            degree,
            w,
            state,
            link,
            head,
            next,
            prev,
            hash_head,
            hash_next,
            hash_of,
            mark,
            ..
        } = self;
        let iwlen = iw.len();
        // `w` starts zeroed, so every element starts out untouched (`w[e] < wflg`).
        let mut wflg = 1usize;
        let mut stamp = 0usize;
        // Variables eliminated so far, counted by weight.
        let mut nel = 0usize;
        let mut mindeg = 0usize;
        // The largest `|L_e|` of any element so far: bounds every `w` value written in one step.
        let mut lemax = 0usize;

        while nel < live {
            // ---- 1. Pivot: a variable of minimum approximate degree. ----------------------------
            let mut p = head.iget(mindeg);
            while p == NONE {
                mindeg += 1;
                p = head.iget(mindeg);
            }
            list_remove(head, next, prev, degree, p);
            #[cfg(debug_assertions)]
            let selected_degree = degree.iget(p);
            let elenp = elen.iget(p);
            let mut nvpiv = nv.iget(p);
            nel += nvpiv;
            // From here on p is an element, so no scan below takes it for a variable.
            state.iset(p, ELEMENT);

            // ---- 2. The new element L_p = (A_p ∪ ⋃_{e ∈ E_p} L_e) \ {p}. ------------------------
            // Each variable of L_p leaves its degree list and is flagged VAR_IN_LP, which also
            // keeps it from being added twice. `degme` is the weighted size |L_p|.
            let mut degme = 0usize;
            let pme1 = if elenp == 0 {
                // No elements: L_p is A_p's live variables, written over p's own list.
                let s = pe.iget(p);
                let mut dst = s;
                for k in s..s + len.iget(p) {
                    let j = iw.iget(k);
                    if state.iget(j) == VAR {
                        degme += nv.iget(j);
                        state.iset(j, VAR_IN_LP);
                        list_remove(head, next, prev, degree, j);
                        iw.iset(dst, j);
                        dst += 1;
                    }
                }
                len.iset(p, dst - s);
                s
            } else {
                // Elements first, then p's own variables; L_p is appended at the free end. A
                // compaction can move every list, so positions are re-read from `pe` each time.
                let mut lp_start = pfree;
                for knt in 0..=elenp {
                    let (src, first) = if knt < elenp {
                        let e = iw.iget(pe.iget(p) + knt);
                        debug_assert_eq!(state.iget(e), ELEMENT, "E_p holds live elements only");
                        if state.iget(e) != ELEMENT {
                            continue;
                        }
                        (e, 0)
                    } else {
                        (p, elenp)
                    };
                    let mut k = first;
                    while k < len.iget(src) {
                        let j = iw.iget(pe.iget(src) + k);
                        k += 1;
                        if state.iget(j) != VAR {
                            continue;
                        }
                        if pfree == iwlen {
                            (lp_start, pfree) = compact(iw, pe, len, state, lp_start, pfree);
                            #[cfg(test)]
                            {
                                compactions += 1;
                            }
                        }
                        degme += nv.iget(j);
                        state.iset(j, VAR_IN_LP);
                        list_remove(head, next, prev, degree, j);
                        iw.iset(pfree, j);
                        pfree += 1;
                    }
                    if src != p {
                        // Element absorption: L_src ⊆ L_p, so p replaces src everywhere.
                        state.iset(src, ABSORBED);
                        link.iset(src, p);
                        len.iset(src, 0);
                    }
                }
                len.iset(p, pfree - lp_start);
                lp_start
            };
            pe.iset(p, pme1);
            elen.iset(p, 0);
            let pme2 = pme1 + len.iget(p);
            // |L_p| is p's exact external degree, and the approximate degree it was selected by
            // must never be below it.
            #[cfg(debug_assertions)]
            debug_assert!(
                selected_degree >= degme,
                "approximate degree {selected_degree} below the exact {degme}"
            );

            // ---- 3. |L_e \ L_p| for every element e that shares a variable with L_p. -----------
            // A first touch sets w[e] = wflg + |L_e|; each variable of L_p in L_e then subtracts its
            // weight, leaving w[e] − wflg = |L_e \ L_p|. Elements absorbed in step 2 are skipped.
            for k in pme1..pme2 {
                let i = iw.iget(k);
                let eln = elen.iget(i);
                if eln == 0 {
                    continue;
                }
                let nvi = nv.iget(i);
                let s = pe.iget(i);
                for kk in s..s + eln {
                    let e = iw.iget(kk);
                    if state.iget(e) != ELEMENT {
                        continue;
                    }
                    let we = w.iget(e);
                    if we >= wflg {
                        debug_assert!(we - wflg >= nvi);
                        w.iset(e, we - nvi);
                    } else {
                        debug_assert!(degree.iget(e) >= nvi);
                        w.iset(e, wflg + degree.iget(e) - nvi);
                    }
                }
            }

            // ---- 4. Degree update, aggressive absorption, mass elimination. --------------------
            // Each list is pruned in place: dead elements and elements with L_e ⊆ L_p leave E_i,
            // variables of L_p (now reached through p) and dead variables leave A_i. At least one
            // entry goes (p from A_i, or an element p absorbed from E_i), which leaves room to put
            // p at the front of E_i.
            for k in pme1..pme2 {
                let i = iw.iget(k);
                let p1 = pe.iget(i);
                let p2 = p1 + elen.iget(i);
                let p4 = p1 + len.iget(i);
                let mut write = p1;
                // deg = Σ_{e ∈ E_i \ p} |L_e \ L_p| + |A_i \ L_p|, the part of the bound that does
                // not depend on |L_p| (which is final only after this loop).
                let mut deg = 0usize;
                let mut hash = 0usize;
                for kk in p1..p2 {
                    let e = iw.iget(kk);
                    if state.iget(e) != ELEMENT {
                        continue;
                    }
                    debug_assert!(w.iget(e) >= wflg);
                    let we = w.iget(e) - wflg;
                    if we != 0 {
                        deg += we;
                        iw.iset(write, e);
                        write += 1;
                        hash = hash.wrapping_add(e);
                    } else {
                        // Aggressive absorption: L_e ⊆ L_p, so e adds nothing beside p.
                        state.iset(e, ABSORBED);
                        link.iset(e, p);
                        len.iset(e, 0);
                    }
                }
                let p3 = write;
                for kk in p2..p4 {
                    let j = iw.iget(kk);
                    if state.iget(j) == VAR {
                        deg += nv.iget(j);
                        iw.iset(write, j);
                        write += 1;
                        hash = hash.wrapping_add(j);
                    }
                }
                if write == p1 {
                    // Mass elimination: i is adjacent to p alone, so it goes with p.
                    let nvi = nv.iget(i);
                    degme -= nvi;
                    nvpiv += nvi;
                    nel += nvi;
                    nv.iset(i, 0);
                    state.iset(i, MASS_ELIMINATED);
                    link.iset(i, p);
                    len.iset(i, 0);
                    elen.iset(i, 0);
                } else {
                    debug_assert!(write < p4, "pruning freed a slot for p");
                    let bounded = degree.iget(i).min(deg);
                    degree.iset(i, bounded);
                    // Put p at the front: the first variable moves to the end, the first element
                    // into its slot.
                    let first_var = iw.iget(p3);
                    iw.iset(write, first_var);
                    let first_elem = iw.iget(p1);
                    iw.iset(p3, first_elem);
                    iw.iset(p1, p);
                    elen.iset(i, p3 - p1 + 1);
                    len.iset(i, write - p1 + 1);
                    let h = hash % n;
                    hash_next.iset(i, hash_head.iget(h));
                    hash_head.iset(h, i);
                    hash_of.iset(i, h);
                }
            }
            degree.iset(p, degme);
            lemax = lemax.max(degme);
            // Every w written above is below wflg + lemax, so this makes them all stale at once.
            wflg += lemax + 1;
            if wflg >= WFLG_LIMIT {
                w.fill(0);
                wflg = 1;
            }

            // ---- 5. Supervariable detection. ---------------------------------------------------
            // Variables of one hash bucket are compared pairwise: equal list lengths, equal element
            // counts, and every entry of one marked by the other. All lists start with p, which is
            // skipped. A match is merged into the earlier variable of the bucket.
            for k in pme1..pme2 {
                let i = iw.iget(k);
                if state.iget(i) != VAR_IN_LP {
                    continue;
                }
                let h = hash_of.iget(i);
                let mut a = hash_head.iget(h);
                if a == NONE {
                    continue;
                }
                hash_head.iset(h, NONE);
                while a != NONE {
                    let mut b = hash_next.iget(a);
                    if b == NONE {
                        break;
                    }
                    if stamp == usize::MAX {
                        mark.fill(0);
                        stamp = 0;
                    }
                    stamp += 1;
                    let pa = pe.iget(a);
                    let la = len.iget(a);
                    let ea = elen.iget(a);
                    for kk in pa + 1..pa + la {
                        mark.iset(iw.iget(kk), stamp);
                    }
                    let mut before = a;
                    while b != NONE {
                        let after = hash_next.iget(b);
                        let pb = pe.iget(b);
                        let same = len.iget(b) == la
                            && elen.iget(b) == ea
                            && (pb + 1..pb + la).all(|kk| mark.iget(iw.iget(kk)) == stamp);
                        if same {
                            let weight = nv.iget(a) + nv.iget(b);
                            nv.iset(a, weight);
                            nv.iset(b, 0);
                            let bounded = degree.iget(a).min(degree.iget(b));
                            degree.iset(a, bounded);
                            state.iset(b, MERGED);
                            link.iset(b, a);
                            len.iset(b, 0);
                            elen.iset(b, 0);
                            hash_next.iset(before, after);
                        } else {
                            before = b;
                        }
                        b = after;
                    }
                    a = hash_next.iget(a);
                }
            }

            // ---- 6. Final degrees; L_p keeps its principal variables only. ---------------------
            // The bound adds |L_p \ i| to step 4's partial degree and caps it by the weight of all
            // the other live variables.
            let remaining = live - nel;
            let mut dst = pme1;
            for k in pme1..pme2 {
                let i = iw.iget(k);
                if state.iget(i) != VAR_IN_LP {
                    continue;
                }
                let nvi = nv.iget(i);
                let d = (degree.iget(i) + degme - nvi).min(remaining - nvi);
                degree.iset(i, d);
                list_insert(head, next, prev, i, d);
                mindeg = mindeg.min(d);
                state.iset(i, VAR);
                iw.iset(dst, i);
                dst += 1;
            }
            len.iset(p, dst - pme1);
            nv.iset(p, nvpiv);
            if elenp != 0 {
                // L_p is the last list in iw: release the tail the compaction above left behind.
                pfree = dst;
            }
        }

        #[cfg(test)]
        {
            self.compactions = compactions;
        }
    }

    /// The ordering: elements in a postorder of the assembly tree, each pivot followed by the
    /// variables eliminated with it (merged into its supervariable or mass-eliminated), then the
    /// dense nodes. Children and members come in ascending index order.
    fn ordering(&self) -> Vec<usize> {
        let n = self.n;
        let state = &self.state;
        let link = &self.link;

        // The element whose pivot step eliminated each node. A merged variable follows its links
        // to the principal variable that was eventually a pivot or mass-eliminated.
        let mut owner = vec![NONE; n];
        let mut path = Vec::new();
        for i in 0..n {
            if owner.iget(i) != NONE || state.iget(i) == DENSE {
                continue;
            }
            let mut r = i;
            let root = loop {
                let known = owner.iget(r);
                if known != NONE {
                    break known;
                }
                match state.iget(r) {
                    ELEMENT | ABSORBED => break r,
                    MASS_ELIMINATED => break link.iget(r),
                    s => {
                        debug_assert_eq!(s, MERGED, "every non-dense node is eliminated");
                        path.push(r);
                        r = link.iget(r);
                    }
                }
            };
            owner.iset(r, root);
            for &x in &path {
                owner.iset(x, root);
            }
            path.clear();
        }

        // Each element's members other than its pivot, in ascending order.
        let mut member_head = vec![NONE; n];
        let mut member_next = vec![NONE; n];
        for i in (0..n).rev() {
            let o = owner.iget(i);
            if o != NONE && o != i {
                member_next.iset(i, member_head.iget(o));
                member_head.iset(o, i);
            }
        }
        // The assembly tree's children lists, in ascending order.
        let mut child = vec![NONE; n];
        let mut sibling = vec![NONE; n];
        for e in (0..n).rev() {
            if state.iget(e) == ABSORBED {
                let parent = link.iget(e);
                sibling.iset(e, child.iget(parent));
                child.iset(parent, e);
            }
        }

        let mut perm = Vec::with_capacity(n);
        let mut stack = Vec::new();
        for root in 0..n {
            if state.iget(root) != ELEMENT {
                continue;
            }
            stack.push(root);
            while let Some(&top) = stack.last() {
                let c = child.iget(top);
                if c != NONE {
                    child.iset(top, sibling.iget(c));
                    stack.push(c);
                } else {
                    stack.pop();
                    perm.push(top);
                    let mut m = member_head.iget(top);
                    while m != NONE {
                        perm.push(m);
                        m = member_next.iget(m);
                    }
                }
            }
        }
        perm.extend((0..n).filter(|&i| state.iget(i) == DENSE));
        debug_assert_eq!(perm.len(), n);
        perm
    }
}

/// Garbage collection: slides every live list to the front of `iw` in address order, then moves
/// the element list under construction, `iw[lp_start..pfree]`, down behind them. Returns the new
/// `(lp_start, pfree)`.
///
/// The head of each live list is overwritten with `n + owner` (node ids are below `n`, so the tag
/// is unambiguous) and the displaced entry is parked in `pe[owner]`; one sweep over
/// `iw[..lp_start]` then finds every list and skips the holes between them.
fn compact(
    iw: &mut [usize],
    pe: &mut [usize],
    len: &[usize],
    state: &[u8],
    lp_start: usize,
    pfree: usize,
) -> (usize, usize) {
    let n = pe.len();
    for i in 0..n {
        let s = state.iget(i);
        if len.iget(i) > 0 && (s == VAR || s == VAR_IN_LP || s == ELEMENT) {
            let first = pe.iget(i);
            pe.iset(i, iw.iget(first));
            iw.iset(first, n + i);
        }
    }
    let mut dst = 0;
    let mut src = 0;
    while src < lp_start {
        let v = iw.iget(src);
        if v >= n {
            let i = v - n;
            let l = len.iget(i);
            iw.iset(dst, pe.iget(i));
            pe.iset(i, dst);
            iw.copy_within(src + 1..src + l, dst + 1);
            dst += l;
            src += l;
        } else {
            src += 1;
        }
    }
    let lp_len = pfree - lp_start;
    iw.copy_within(lp_start..pfree, dst);
    let new_pfree = dst + lp_len;
    // The live lists never exceed the initial nnz and L_p is shorter than n, so this holds for a
    // workspace of at least nnz + n slots.
    assert!(new_pfree < iw.len(), "amd_order: workspace exhausted");
    (dst, new_pfree)
}

/// Puts variable `i` at the front of degree list `d`.
#[inline(always)]
fn list_insert(head: &mut [usize], next: &mut [usize], prev: &mut [usize], i: usize, d: usize) {
    let h = head.iget(d);
    next.iset(i, h);
    prev.iset(i, NONE);
    if h != NONE {
        prev.iset(h, i);
    }
    head.iset(d, i);
}

/// Takes variable `i` out of its degree list, `degree[i]`.
#[inline(always)]
fn list_remove(
    head: &mut [usize],
    next: &mut [usize],
    prev: &mut [usize],
    degree: &[usize],
    i: usize,
) {
    let nx = next.iget(i);
    let pv = prev.iget(i);
    if nx != NONE {
        prev.iset(nx, pv);
    }
    if pv != NONE {
        next.iset(pv, nx);
    } else {
        head.iset(degree.iget(i), nx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// splitmix64: deterministic test randomness without a dependency.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, m: usize) -> usize {
            (self.next_u64() % m as u64) as usize
        }
    }

    /// CSC pattern of `(row, col)` entries, kept in the given order within each column.
    fn csc(n: usize, entries: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
        let mut col_ptr = vec![0; n + 1];
        for &(_, j) in entries {
            col_ptr[j + 1] += 1;
        }
        for j in 0..n {
            col_ptr[j + 1] += col_ptr[j];
        }
        let mut cursor = col_ptr.clone();
        let mut row_idx = vec![0; entries.len()];
        for &(i, j) in entries {
            row_idx[cursor[j]] = i;
            cursor[j] += 1;
        }
        (col_ptr, row_idx)
    }

    fn assert_permutation(perm: &[usize], n: usize) {
        assert_eq!(perm.len(), n, "wrong length");
        let mut seen = vec![false; n];
        for &i in perm {
            assert!(i < n && !seen[i], "not a permutation: {i}");
            seen[i] = true;
        }
    }

    /// AMD through the public entry point, checked to be a permutation.
    fn order(n: usize, entries: &[(usize, usize)]) -> Vec<usize> {
        let (col_ptr, row_idx) = csc(n, entries);
        let perm = amd_order(n, &col_ptr, &row_idx);
        assert_permutation(&perm, n);
        perm
    }

    /// AMD with an explicit elbow, returning the ordering and the number of compactions.
    fn order_with_elbow(
        n: usize,
        entries: &[(usize, usize)],
        elbow: Option<usize>,
    ) -> (Vec<usize>, usize) {
        let (col_ptr, row_idx) = csc(n, entries);
        let mut graph = QuotientGraph::new(n, &col_ptr, &row_idx, elbow);
        graph.eliminate();
        let perm = graph.ordering();
        assert_permutation(&perm, n);
        (perm, graph.compactions)
    }

    /// Symmetric adjacency of `entries` without the diagonal or duplicates, as `(ptr, neighbours)`.
    fn adjacency(n: usize, entries: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
        let mut pairs: Vec<(usize, usize)> = entries
            .iter()
            .filter(|(i, j)| i != j)
            .flat_map(|&(i, j)| [(i, j), (j, i)])
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        let mut ptr = vec![0; n + 1];
        for &(i, _) in &pairs {
            ptr[i + 1] += 1;
        }
        for i in 0..n {
            ptr[i + 1] += ptr[i];
        }
        (ptr, pairs.into_iter().map(|(_, j)| j).collect())
    }

    /// nnz(L), diagonal included, of the Cholesky factor of the pattern permuted by `perm`: the
    /// elimination tree by Liu's algorithm with path compression, then the structure of each row of
    /// `L` as the union of the tree paths from the row's entries up to the diagonal.
    fn cholesky_nnz(adj: &(Vec<usize>, Vec<usize>), perm: &[usize]) -> usize {
        let (ptr, nbr) = adj;
        let n = perm.len();
        let mut inv = vec![0; n];
        for (k, &i) in perm.iter().enumerate() {
            inv[i] = k;
        }
        let mut parent = vec![NONE; n];
        let mut ancestor = vec![NONE; n];
        for (k, &old) in perm.iter().enumerate() {
            for &u in &nbr[ptr[old]..ptr[old + 1]] {
                let mut r = inv[u];
                if r >= k {
                    continue;
                }
                loop {
                    let a = ancestor[r];
                    if a == k {
                        break;
                    }
                    ancestor[r] = k;
                    if a == NONE {
                        parent[r] = k;
                        break;
                    }
                    r = a;
                }
            }
        }
        let mut mark = vec![NONE; n];
        let mut total = n;
        for (k, &old) in perm.iter().enumerate() {
            mark[k] = k;
            for &u in &nbr[ptr[old]..ptr[old + 1]] {
                let mut r = inv[u];
                if r >= k {
                    continue;
                }
                while mark[r] != k {
                    mark[r] = k;
                    total += 1;
                    r = parent[r];
                }
            }
        }
        total
    }

    /// nnz(L) by explicit elimination on a dense boolean matrix: the reference `cholesky_nnz` is
    /// checked against.
    fn cholesky_nnz_brute_force(adj: &(Vec<usize>, Vec<usize>), perm: &[usize]) -> usize {
        let (ptr, nbr) = adj;
        let n = perm.len();
        let mut inv = vec![0; n];
        for (k, &i) in perm.iter().enumerate() {
            inv[i] = k;
        }
        let mut filled = vec![false; n * n];
        for old in 0..n {
            for &u in &nbr[ptr[old]..ptr[old + 1]] {
                filled[inv[old] * n + inv[u]] = true;
            }
        }
        let mut total = n;
        for k in 0..n {
            let below: Vec<usize> = (k + 1..n).filter(|&i| filled[i * n + k]).collect();
            total += below.len();
            for &a in &below {
                for &b in &below {
                    if a != b {
                        filled[a * n + b] = true;
                    }
                }
            }
        }
        total
    }

    fn natural(n: usize) -> Vec<usize> {
        (0..n).collect()
    }

    /// 5-point Laplacian of an `nx × ny` grid: diagonal and both triangles, row-major numbering.
    fn grid(nx: usize, ny: usize) -> Vec<(usize, usize)> {
        let mut entries = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                entries.push((i, i));
                if x + 1 < nx {
                    entries.push((i, i + 1));
                    entries.push((i + 1, i));
                }
                if y + 1 < ny {
                    entries.push((i, i + nx));
                    entries.push((i + nx, i));
                }
            }
        }
        entries
    }

    /// Arrow pattern: node 0 coupled to every node, plus a tridiagonal band and the diagonal.
    fn arrow(n: usize) -> Vec<(usize, usize)> {
        let mut entries = Vec::new();
        for i in 0..n {
            entries.push((i, i));
            if i > 0 {
                entries.push((0, i));
                entries.push((i, 0));
            }
            if i + 1 < n {
                entries.push((i, i + 1));
                entries.push((i + 1, i));
            }
        }
        entries
    }

    /// Lower pattern (diagonal included) of `A·Aᵀ` for the `m`-row matrix whose columns have the
    /// given row sets: the shape of the interior-point normal equations.
    fn normal_equations(m: usize, columns: &[Vec<usize>]) -> Vec<(usize, usize)> {
        let mut entries: Vec<(usize, usize)> = (0..m).map(|i| (i, i)).collect();
        for col in columns {
            for &a in col {
                for &b in col {
                    if a > b {
                        entries.push((a, b));
                    }
                }
            }
        }
        entries
    }

    /// `count` distinct random rows out of `m`, ascending.
    fn random_rows(rng: &mut Rng, m: usize, count: usize) -> Vec<usize> {
        let mut rows = Vec::with_capacity(count);
        while rows.len() < count {
            let r = rng.below(m);
            if !rows.contains(&r) {
                rows.push(r);
            }
        }
        rows.sort_unstable();
        rows
    }

    #[test]
    fn empty_and_single_node() {
        assert!(amd_order(0, &[0], &[]).is_empty());
        assert_eq!(order(1, &[]), vec![0]);
        assert_eq!(order(1, &[(0, 0)]), vec![0]);
        assert_eq!(order(1, &[(0, 0), (0, 0)]), vec![0]);
    }

    #[test]
    fn diagonal_only_is_a_permutation() {
        let n = 50;
        let entries: Vec<_> = (0..n).map(|i| (i, i)).collect();
        assert_eq!(order(n, &entries), natural(n));
        assert_eq!(order(n, &[]), natural(n));
    }

    #[test]
    fn random_patterns_give_permutations() {
        let mut rng = Rng(0x5EED);
        for _ in 0..300 {
            let n = 1 + rng.below(400);
            let nnz = rng.below(8 * n + 1);
            // Unsymmetric, with duplicates and diagonal entries.
            let entries: Vec<_> = (0..nnz).map(|_| (rng.below(n), rng.below(n))).collect();
            let perm = order(n, &entries);
            let adj = adjacency(n, &entries);
            // Fill can never fall below the pattern itself, and AMD is never worse than full.
            let lower = n + adj.1.len() / 2;
            let filled = cholesky_nnz(&adj, &perm);
            assert!(filled >= lower && filled <= n * (n + 1) / 2);
        }
    }

    #[test]
    fn dense_block_fills_fully() {
        // Below the dense threshold: the clique goes through the elimination.
        let n = 40;
        let entries: Vec<_> = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).collect();
        let perm = order(n, &entries);
        assert_eq!(
            cholesky_nnz(&adjacency(n, &entries), &perm),
            n * (n + 1) / 2
        );
        // Above it every node is dense, and all are ordered last, ascending.
        let n = 200;
        let entries: Vec<_> = (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).collect();
        assert_eq!(order(n, &entries), natural(n));
    }

    #[test]
    fn disconnected_components_are_ordered_without_extra_fill() {
        // A path, a clique, a star, a 6×6 grid and isolated nodes, scattered over the index range
        // by a fixed relabelling so that no component is contiguous.
        let mut local: Vec<(usize, usize)> = Vec::new();
        let mut base = 0;
        for i in 0..20 {
            local.push((base + i, base + i + 1));
        }
        base += 21;
        for i in 0..8 {
            for j in 0..8 {
                local.push((base + i, base + j));
            }
        }
        base += 8;
        for i in 1..15 {
            local.push((base, base + i));
        }
        base += 15;
        for &(i, j) in &grid(6, 6) {
            local.push((base + i, base + j));
        }
        base += 36;
        let n = base + 10;
        // 37 is prime and does not divide n, so this is a bijection.
        let relabel: Vec<usize> = (0..n).map(|i| (i * 37) % n).collect();
        assert_permutation(&relabel, n);
        let entries: Vec<_> = local
            .iter()
            .map(|&(i, j)| (relabel[i], relabel[j]))
            .collect();
        let perm = order(n, &entries);
        let adj = adjacency(n, &entries);
        // The path, the star and the isolated nodes order without fill; the clique fills fully.
        let filled = cholesky_nnz(&adj, &perm);
        let path_star = 21 + 20 + 15 + 14;
        let clique = 8 * 9 / 2;
        let grid_part = filled - path_star - clique - 10;
        let grid_natural = cholesky_nnz(&adjacency(36, &grid(6, 6)), &natural(36));
        assert!(
            grid_part <= grid_natural,
            "grid component {grid_part} vs natural {grid_natural}"
        );
    }

    #[test]
    fn ordering_depends_only_on_the_symmetric_pattern() {
        let mut rng = Rng(0xA11CE);
        for _ in 0..40 {
            let n = 2 + rng.below(300);
            let edges: Vec<(usize, usize)> = (0..rng.below(5 * n + 1))
                .map(|_| (rng.below(n), rng.below(n)))
                .collect();
            let full: Vec<_> = edges
                .iter()
                .flat_map(|&(i, j)| [(i, j), (j, i)])
                .chain((0..n).map(|i| (i, i)))
                .collect();
            let lower: Vec<_> = edges.iter().map(|&(i, j)| (i.max(j), i.min(j))).collect();
            let upper: Vec<_> = edges.iter().map(|&(i, j)| (i.min(j), i.max(j))).collect();
            let mut shuffled = full.clone();
            shuffled.extend_from_slice(&full);
            for k in (1..shuffled.len()).rev() {
                shuffled.swap(k, rng.below(k + 1));
            }
            let reference = order(n, &full);
            assert_eq!(order(n, &full), reference, "not deterministic");
            assert_eq!(order(n, &lower), reference, "lower triangle differs");
            assert_eq!(order(n, &upper), reference, "upper triangle differs");
            assert_eq!(
                order(n, &shuffled),
                reference,
                "duplicates or entry order matter"
            );
        }
    }

    #[test]
    fn compaction_does_not_change_the_ordering() {
        // With no elbow room the elimination compacts again and again; compaction preserves every
        // list's contents and order, so the ordering must not move.
        let mut rng = Rng(0xC0FFEE);
        let mut total_compactions = 0;
        let mut cases: Vec<(usize, Vec<(usize, usize)>)> = vec![(900, grid(30, 30))];
        for _ in 0..30 {
            let n = 50 + rng.below(400);
            let entries = (0..rng.below(6 * n))
                .map(|_| (rng.below(n), rng.below(n)))
                .collect();
            cases.push((n, entries));
        }
        for (n, entries) in &cases {
            let (roomy, _) = order_with_elbow(*n, entries, None);
            let (tight, compactions) = order_with_elbow(*n, entries, Some(0));
            assert_eq!(roomy, tight);
            total_compactions += compactions;
        }
        assert!(total_compactions > 0, "the tight workspace never compacted");
    }

    #[test]
    fn symbolic_count_matches_brute_force() {
        // The fill counter the quality tests rely on, against explicit elimination.
        let mut rng = Rng(0xB0B);
        for _ in 0..200 {
            let n = 1 + rng.below(30);
            let entries: Vec<_> = (0..rng.below(3 * n + 1))
                .map(|_| (rng.below(n), rng.below(n)))
                .collect();
            let adj = adjacency(n, &entries);
            let mut perm = natural(n);
            for k in (1..n).rev() {
                perm.swap(k, rng.below(k + 1));
            }
            assert_eq!(
                cholesky_nnz(&adj, &perm),
                cholesky_nnz_brute_force(&adj, &perm)
            );
            let amd = order(n, &entries);
            assert_eq!(
                cholesky_nnz(&adj, &amd),
                cholesky_nnz_brute_force(&adj, &amd)
            );
        }
    }

    #[test]
    fn grid_fill_is_far_below_the_natural_ordering() {
        for side in [60, 100] {
            let n = side * side;
            let entries = grid(side, side);
            let perm = order(n, &entries);
            let adj = adjacency(n, &entries);
            let amd = cholesky_nnz(&adj, &perm);
            let nat = cholesky_nnz(&adj, &natural(n));
            println!("grid {side}x{side}: nnz(L) natural {nat}, AMD {amd}");
            assert!(amd * 10 < nat * 6, "AMD {amd} vs natural {nat}");
        }
    }

    #[test]
    fn arrow_orders_the_dense_node_last() {
        for n in [100, 2000] {
            let entries = arrow(n);
            let perm = order(n, &entries);
            let adj = adjacency(n, &entries);
            let amd = cholesky_nnz(&adj, &perm);
            let nat = cholesky_nnz(&adj, &natural(n));
            println!("arrow n={n}: nnz(L) natural {nat}, AMD {amd}");
            // The band plus the arrow, with no fill at all: n diagonal, n − 2 band entries off
            // node 0, and n − 1 entries of node 0's row.
            assert_eq!(amd, 3 * n - 3, "AMD must not fill the arrow");
            assert_eq!(nat, n * (n + 1) / 2);
        }
        // At n = 2000 node 0 is above the dense threshold and is placed last by the dense rule.
        let perm = order(2000, &arrow(2000));
        assert_eq!(perm[1999], 0);
    }

    #[test]
    fn normal_equations_with_a_dense_column() {
        let mut rng = Rng(0xD15EA5E);
        let m = 1200;
        let mut columns: Vec<Vec<usize>> = (0..3000)
            .map(|_| {
                let count = 2 + rng.below(3);
                random_rows(&mut rng, m, count)
            })
            .collect();
        let sparse_entries = normal_equations(m, &columns);
        let sparse_perm = order(m, &sparse_entries);
        let sparse_amd = cholesky_nnz(&adjacency(m, &sparse_entries), &sparse_perm);
        for share in [10, 50] {
            let mut with_dense = columns.clone();
            let dense_rows = random_rows(&mut rng, m, m * share / 100);
            let r = dense_rows.len();
            let mut in_clique = vec![false; m];
            for &i in &dense_rows {
                in_clique[i] = true;
            }
            // The textbook treatment of a dense column: order the sparse rest, then the clique of
            // the dense column's rows last.
            let clique_last: Vec<usize> = sparse_perm
                .iter()
                .copied()
                .filter(|&i| !in_clique[i])
                .chain(dense_rows.iter().copied())
                .collect();
            with_dense.push(dense_rows);
            let entries = normal_equations(m, &with_dense);
            let adj = adjacency(m, &entries);
            let perm = order(m, &entries);
            let amd = cholesky_nnz(&adj, &perm);
            let nat = cholesky_nnz(&adj, &natural(m));
            let reference = cholesky_nnz(&adj, &clique_last);
            let pattern = m + adj.1.len() / 2;
            println!(
                "A·Aᵀ m={m}, dense column on {r} rows: nnz(tril) {pattern}, nnz(L) natural {nat}, \
                 clique last {reference}, AMD {amd}; without the dense column AMD {sparse_amd}"
            );
            assert!(
                amd * 10 <= reference * 11,
                "AMD {amd} vs clique last {reference}"
            );
            assert!(amd < nat, "AMD {amd} vs natural {nat}");
        }
        columns.push((0..m).collect());
        // A column on every row makes A·Aᵀ full: every node is dense and the factor is full.
        let entries = normal_equations(m, &columns);
        let perm = order(m, &entries);
        assert_eq!(
            cholesky_nnz(&adjacency(m, &entries), &perm),
            m * (m + 1) / 2
        );
    }

    #[test]
    fn grid_200_ordering_time() {
        let side = 200;
        let n = side * side;
        let entries = grid(side, side);
        let (col_ptr, row_idx) = csc(n, &entries);
        let started = Instant::now();
        let perm = amd_order(n, &col_ptr, &row_idx);
        let elapsed = started.elapsed();
        assert_permutation(&perm, n);
        let amd = cholesky_nnz(&adjacency(n, &entries), &perm);
        println!(
            "grid {side}x{side} ({n} nodes): AMD ordering {:.2} ms, nnz(L) {amd}",
            elapsed.as_secs_f64() * 1e3
        );
    }
}
