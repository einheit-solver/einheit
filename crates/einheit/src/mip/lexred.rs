//! **Lexicographic reduction** (van Doornmalen & Hojny 2024, *A unified framework for symmetry
//! handling*, Mathematical Programming; the propagation of Bestuzheva et al. 2023 for
//! symresacks): a node propagation that keeps, for a symmetry `γ` of the model, only the points
//! `x` with `x ⪰ γ(x)` in lexicographic order.
//!
//! A permutation `γ` of the columns that maps the model onto itself maps feasible points to
//! feasible points of equal objective. Every orbit of feasible points holds a member that is
//! lexicographically largest, in any fixed column order, so a search may keep only the points
//! `x` with `x ⪰_lex γ(x)` for every generator `γ` it was given: the largest member satisfies them
//! all at once. The comparison runs over a **variable order**: the columns `γ` moves in their
//! index order (**static**), or the columns the search branched on along the path from the root
//! to the node, in that order and restricted to the ones `γ` moves (**dynamic**). The dynamic
//! order follows the branching, so the pairs the constraint compares first are the ones the node
//! has decided, which is where it fixes most; its validity rests on the orders of a node and its
//! children sharing the parent's as a prefix (van Doornmalen & Hojny 2024, §4.1), which a path
//! order has by construction.
//!
//! **Propagation** of one permutation walks the order: at position `i` the constraint compares
//! `x_i` with `x_{γ⁻¹(i)}`, the entry `γ(x)` carries there. While every earlier pair is forced
//! equal, this pair must satisfy `x_i ≥ x_{γ⁻¹(i)}`: the lower bound of `x_i` rises to that of
//! `x_{γ⁻¹(i)}`, the upper bound of `x_{γ⁻¹(i)}` falls to that of `x_i`, and a pair whose boxes
//! cannot meet proves the node holds no sorted point. The walk ends at the first pair that may be
//! strictly ordered. There, a **peek** tries the two cases that would keep the pair equal — both
//! at the lower bound of `x_i` when the lower bounds agree, both at the upper bound of
//! `x_{γ⁻¹(i)}` when the upper bounds agree — and walks the rest of the order on those
//! hypothetical bounds; a case that reaches a contradiction cannot hold, so the bound that led to
//! it moves by one. A pass over a permutation costs its support once, twice with the peeks.
//!
//! **Never remove a feasible point of every orbit.** Each tightening follows from `x ⪰ γ(x)` and
//! the box alone; the group it is derived from is verified on the model before any permutation is
//! kept ([`crate::mip::symmetry`]). An integer bound moves through [`NodeBox::tighten`], which
//! rounds inward within the integrality tolerance; a continuous bound moves to the other
//! column's bound as given.

use crate::mip::propagate::{Infeasible, NodeBox, Tolerances};

/// A symmetry of the model as the permutation it applies to the columns, with its inverse and
/// the columns it moves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexPerm {
    /// `perm[j]` is the column `γ` sends column `j` to.
    perm: Vec<u32>,
    /// `inv[i]` is the column `γ` sends to `i`: the entry of `γ(x)` at position `i` is
    /// `x_{inv[i]}`.
    inv: Vec<u32>,
    /// The columns `γ` moves, ascending: the static order.
    support: Vec<u32>,
}

impl LexPerm {
    /// The permutation `perm` (`perm[j]` the image of column `j`), or `None` when it moves
    /// nothing.
    #[must_use]
    pub fn new(perm: Vec<u32>) -> Option<Self> {
        let support: Vec<u32> = (0..perm.len())
            .filter(|&j| perm[j] as usize != j)
            .map(|j| j as u32)
            .collect();
        if support.is_empty() {
            return None;
        }
        let mut inv = vec![0u32; perm.len()];
        for (j, &i) in perm.iter().enumerate() {
            inv[i as usize] = j as u32;
        }
        Some(LexPerm { perm, inv, support })
    }

    /// The columns the permutation moves, ascending.
    #[must_use]
    pub fn support(&self) -> &[u32] {
        &self.support
    }

    /// The column `γ` sends column `j` to.
    #[must_use]
    pub fn image(&self, j: usize) -> usize {
        self.perm[j] as usize
    }
}

/// Which variable order the comparison runs over ([module docs](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LexOrder {
    /// The permutation's support in column order, the same at every node.
    Static,
    /// The columns branched on from the root to the node, in that order, restricted to the
    /// permutation's support. The default.
    #[default]
    Dynamic,
}

impl LexOrder {
    /// The lowercase token the settings take and `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            LexOrder::Static => "static",
            LexOrder::Dynamic => "dynamic",
        }
    }
}

/// Lexicographic reduction as a constraint kind over a [`NodeBox`]: every permutation is
/// propagated when a column it moves changed since the last pass, or when the node changed.
#[derive(Debug)]
pub struct LexRedKind<'r> {
    perms: &'r [LexPerm],
    order: LexOrder,
    /// Whether a model column is moved by some permutation.
    member: Vec<bool>,
    /// The columns branched on along the path to the node, root first
    /// ([`set_branched`](Self::set_branched)); the dynamic order is drawn from it.
    branched: Vec<u32>,
    /// Whether each column is in `branched`, and at which position.
    branch_pos: Vec<u32>,
    /// Scratch: the order of the permutation being propagated.
    order_buf: Vec<u32>,
    /// Scratch for the peek: hypothetical bounds, and which columns hold one.
    peek_lo: Vec<f64>,
    peek_hi: Vec<f64>,
    peek_set: Vec<bool>,
    peek_touched: Vec<u32>,
    /// How far into the box's change log this kind has read, and under which load.
    seen: usize,
    generation: u64,
    /// Whether the next pass runs whatever changed.
    pending: bool,
    /// Bound changes the kind made, over its life.
    pub tightenings: u64,
}

/// A column not in the branched order.
const NOT_BRANCHED: u32 = u32::MAX;

impl<'r> LexRedKind<'r> {
    /// The kind over `perms`, permutations of a model with `n` columns, compared in `order`.
    #[must_use]
    pub fn new(perms: &'r [LexPerm], n: usize, order: LexOrder) -> Self {
        let mut member = vec![false; n];
        for p in perms {
            for &j in &p.support {
                member[j as usize] = true;
            }
        }
        LexRedKind {
            perms,
            order,
            member,
            branched: Vec::new(),
            branch_pos: vec![NOT_BRANCHED; n],
            order_buf: Vec::new(),
            peek_lo: vec![0.0; n],
            peek_hi: vec![0.0; n],
            peek_set: vec![false; n],
            peek_touched: Vec::new(),
            seen: 0,
            generation: u64::MAX,
            pending: true,
            tightenings: 0,
        }
    }

    /// The columns the search branched on along the path to the node being propagated, root
    /// first; the dynamic order reads them. Under the static order it is ignored. Call it before
    /// the node's first pass; a column branched on twice keeps its first position. A new order
    /// alone forces no pass: a permutation none of whose columns moved since the last pass sees
    /// the same box over its support and the same order restricted to it, so its pass would
    /// derive the same bounds.
    pub fn set_branched(&mut self, branched: &[u32]) {
        for &j in &self.branched {
            self.branch_pos[j as usize] = NOT_BRANCHED;
        }
        self.branched.clear();
        for &j in branched {
            if self.branch_pos[j as usize] == NOT_BRANCHED {
                self.branch_pos[j as usize] = self.branched.len() as u32;
                self.branched.push(j);
            }
        }
    }

    /// Run on the next pass whatever changed.
    pub fn seed_all(&mut self) {
        self.pending = true;
    }

    /// Take the box's changes so far as read.
    pub fn skip_changes(&mut self, nb: &NodeBox) {
        self.generation = nb.generation();
        self.seen = nb.changed().len();
    }

    /// Propagate every permutation a changed column belongs to.
    ///
    /// # Errors
    /// [`Infeasible`] when the box holds no point that is lexicographically at least its image
    /// under some permutation.
    pub fn propagate(&mut self, nb: &mut NodeBox, tol: Tolerances) -> Result<(), Infeasible> {
        if nb.generation() != self.generation {
            self.generation = nb.generation();
            self.seen = 0;
            self.pending = true;
        }
        let changed = nb.changed();
        let moved = changed[self.seen.min(changed.len())..]
            .iter()
            .any(|&j| self.member[j as usize]);
        if !(moved || self.pending) {
            self.seen = changed.len();
            return Ok(());
        }
        let all = self.pending;
        self.pending = false;
        for k in 0..self.perms.len() {
            if !all {
                // Only a permutation one of whose columns changed since its last pass.
                let changed = nb.changed();
                let touched = changed[self.seen.min(changed.len())..]
                    .iter()
                    .any(|&j| self.perms[k].perm[j as usize] != j);
                if !touched {
                    continue;
                }
            }
            self.build_order(k);
            if self.order_buf.is_empty() {
                continue;
            }
            self.propagate_perm(k, nb, tol)?;
        }
        self.seen = nb.changed().len();
        Ok(())
    }

    /// The order permutation `k` is compared in, into `order_buf`.
    fn build_order(&mut self, k: usize) {
        let p = &self.perms[k];
        self.order_buf.clear();
        match self.order {
            LexOrder::Static => self.order_buf.extend_from_slice(&p.support),
            LexOrder::Dynamic => {
                if p.support.len() < self.branched.len() {
                    // A small support: pick its branched columns and sort them by position.
                    self.order_buf.extend(
                        p.support
                            .iter()
                            .copied()
                            .filter(|&j| self.branch_pos[j as usize] != NOT_BRANCHED),
                    );
                    let pos = &self.branch_pos;
                    self.order_buf.sort_unstable_by_key(|&j| pos[j as usize]);
                } else {
                    // A large support: walk the branched columns, already in order.
                    let moves = |j: u32| p.perm[j as usize] != j;
                    self.order_buf
                        .extend(self.branched.iter().copied().filter(|&j| moves(j)));
                }
            }
        }
    }

    /// One permutation over the built order ([module docs](self)).
    fn propagate_perm(
        &mut self,
        k: usize,
        nb: &mut NodeBox,
        tol: Tolerances,
    ) -> Result<(), Infeasible> {
        let p = &self.perms[k];
        let eps = tol.feas;
        let n_rows = self.order_buf.len();
        let mut row = 0;
        // The first pair that may be strictly ordered, with its columns.
        let mut open: Option<(usize, usize)> = None;
        while row < n_rows {
            let i = self.order_buf[row] as usize;
            let j = p.inv[i] as usize;
            debug_assert_ne!(i, j);
            let (lo_i, hi_i, lo_j, hi_j) =
                (nb.lower()[i], nb.upper()[i], nb.lower()[j], nb.upper()[j]);
            // x_i ≥ x_j cannot hold.
            if hi_i < lo_j - eps {
                return Err(Infeasible);
            }
            // x_i ≥ lb(x_j) and x_j ≤ ub(x_i).
            if lo_i < lo_j - eps && nb.tighten(i, lo_j, hi_i, tol)? {
                self.tightenings += 1;
            }
            let hi_i = nb.upper()[i];
            if hi_j > hi_i + eps && nb.tighten(j, lo_j, hi_i, tol)? {
                self.tightenings += 1;
            }
            // The pair may be strictly ordered: nothing after it is forced.
            if nb.upper()[i] > nb.lower()[j] + eps {
                open = Some((i, j));
                break;
            }
            row += 1;
        }
        let Some((i, j)) = open else {
            return Ok(());
        };
        // The peeks: the pair equal at the lower bound of x_i, or at the upper bound of x_j.
        let (lo_i, hi_i, lo_j, hi_j) = (nb.lower()[i], nb.upper()[i], nb.lower()[j], nb.upper()[j]);
        if (lo_i - lo_j).abs() <= eps && !self.peek_holds(k, row, i, j, lo_i, nb, tol) {
            if nb.is_integer(i) {
                if nb.tighten(i, lo_i + 1.0, hi_i, tol)? {
                    self.tightenings += 1;
                }
            } else if (hi_i - lo_i).abs() <= eps {
                return Err(Infeasible);
            }
        }
        let hi_i = nb.upper()[i];
        if (hi_i - hi_j).abs() <= eps && !self.peek_holds(k, row, i, j, hi_j, nb, tol) {
            if nb.is_integer(j) {
                if nb.tighten(j, lo_j, hi_j - 1.0, tol)? {
                    self.tightenings += 1;
                }
            } else if (hi_j - lo_j).abs() <= eps {
                return Err(Infeasible);
            }
        }
        Ok(())
    }

    /// Whether the order past `row` can still be satisfied with `x_i` and `x_j` both fixed at
    /// `value`: the pairs after `row` walked on hypothetical bounds, as [`propagate_perm`] walks
    /// them, until one may be strictly ordered (feasible) or cannot meet (not).
    #[allow(clippy::too_many_arguments)]
    fn peek_holds(
        &mut self,
        k: usize,
        row: usize,
        i: usize,
        j: usize,
        value: f64,
        nb: &NodeBox,
        tol: Tolerances,
    ) -> bool {
        let p = &self.perms[k];
        let eps = tol.feas;
        for &c in &self.peek_touched {
            self.peek_set[c as usize] = false;
        }
        self.peek_touched.clear();
        for c in [i, j] {
            self.peek_lo[c] = value;
            self.peek_hi[c] = value;
            self.peek_set[c] = true;
            self.peek_touched.push(c as u32);
        }
        let mut holds = true;
        for r in row + 1..self.order_buf.len() {
            let a = self.order_buf[r] as usize;
            let b = p.inv[a] as usize;
            let (lo_a, hi_a) = self.peek_bounds(a, nb);
            let (lo_b, hi_b) = self.peek_bounds(b, nb);
            if hi_a < lo_b - eps {
                holds = false;
                break;
            }
            // x_a ≥ lb(x_b), x_b ≤ ub(x_a), on the hypothetical bounds.
            if lo_a < lo_b - eps {
                self.peek_write(a, lo_b, hi_a);
            }
            if hi_b > hi_a + eps {
                self.peek_write(b, lo_b, hi_a);
            }
            let (lo_a, hi_a) = self.peek_bounds(a, nb);
            let (lo_b, _) = self.peek_bounds(b, nb);
            debug_assert!(lo_a <= hi_a + eps);
            if hi_a > lo_b + eps {
                break;
            }
        }
        holds
    }

    /// Column `c`'s bounds in the peek: the hypothetical ones when the peek set them, else the
    /// box's.
    fn peek_bounds(&self, c: usize, nb: &NodeBox) -> (f64, f64) {
        if self.peek_set[c] {
            (self.peek_lo[c], self.peek_hi[c])
        } else {
            (nb.lower()[c], nb.upper()[c])
        }
    }

    fn peek_write(&mut self, c: usize, lo: f64, hi: f64) {
        if !self.peek_set[c] {
            self.peek_set[c] = true;
            self.peek_touched.push(c as u32);
        }
        self.peek_lo[c] = lo;
        self.peek_hi[c] = hi;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Model, VarType};
    use crate::model::ModelBuilder;

    /// Tiny deterministic LCG.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, k: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % k
        }
    }

    fn tol() -> Tolerances {
        Tolerances {
            feas: 1e-6,
            int: 1e-6,
        }
    }

    /// `n` integer columns in `[0, hi]`, no rows: the box is everything.
    fn columns(n: usize, hi: f64) -> Model {
        let mut b = ModelBuilder::new();
        for j in 0..n {
            b.add_var(format!("x{j}"), 0.0, 0.0, hi);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; n];
        lp
    }

    /// A random permutation of `0..n`.
    fn random_perm(rng: &mut Lcg, n: usize) -> Vec<u32> {
        let mut p: Vec<u32> = (0..n as u32).collect();
        for i in (1..n).rev() {
            let k = rng.next(i as u64 + 1) as usize;
            p.swap(i, k);
        }
        p
    }

    /// `x ⪰_lex γ(x)` over `order`: at each position `i` in order, `x_i` against `x_{inv(i)}`.
    fn lex_geq(x: &[i64], p: &LexPerm, order: &[u32]) -> bool {
        for &i in order {
            let j = p.inv[i as usize] as usize;
            let (a, b) = (x[i as usize], x[j]);
            if a > b {
                return true;
            }
            if a < b {
                return false;
            }
        }
        true
    }

    /// Every integer point of the box `lo..=hi`.
    fn points(lo: &[f64], hi: &[f64]) -> Vec<Vec<i64>> {
        let mut out = vec![Vec::new()];
        for j in 0..lo.len() {
            let mut next = Vec::new();
            for p in &out {
                let mut v = lo[j] as i64;
                while v <= hi[j] as i64 {
                    let mut q = p.clone();
                    q.push(v);
                    next.push(q);
                    v += 1;
                }
            }
            out = next;
        }
        out
    }

    /// Across random permutations, boxes and orders, the propagated box keeps every point of
    /// the box that is lexicographically at least its image, and a box declared empty holds
    /// none: the propagation never removes a sorted point. Non-vacuity: it does tighten
    /// somewhere, and does declare some box empty.
    #[test]
    fn no_sorted_point_is_removed() {
        let mut rng = Lcg(0x5e7e_c0de);
        let (mut tightened, mut emptied) = (0u32, 0u32);
        for case in 0..3000 {
            let n = 2 + rng.next(4) as usize;
            let hi = 1.0 + rng.next(2) as f64;
            let lp = columns(n, hi);
            let Some(perm) = LexPerm::new(random_perm(&mut rng, n)) else {
                continue;
            };
            let perms = [perm];
            // A random box inside the model's, and a random order: static, or a random subset
            // of the support in random order (a dynamic order is one such).
            let mut lo = vec![0.0; n];
            let mut up = vec![hi; n];
            for j in 0..n {
                let a = rng.next(hi as u64 + 1) as f64;
                let b = rng.next(hi as u64 + 1) as f64;
                lo[j] = a.min(b);
                up[j] = a.max(b);
            }
            let dynamic = case % 2 == 1;
            let order_kind = if dynamic {
                LexOrder::Dynamic
            } else {
                LexOrder::Static
            };
            let mut kind = LexRedKind::new(&perms, n, order_kind);
            let branched: Vec<u32> = {
                let mut all = random_perm(&mut rng, n);
                all.truncate(1 + rng.next(n as u64) as usize);
                all
            };
            kind.set_branched(&branched);
            kind.build_order(0);
            let order = kind.order_buf.clone();
            let mut nb = NodeBox::new(&lp);
            let trail: Vec<(usize, f64, f64)> = (0..n).map(|j| (j, lo[j], up[j])).collect();
            nb.load(&trail);
            let sorted: Vec<Vec<i64>> = points(&lo, &up)
                .into_iter()
                .filter(|x| lex_geq(x, &perms[0], &order))
                .collect();
            match kind.propagate(&mut nb, tol()) {
                Err(Infeasible) => {
                    emptied += 1;
                    assert!(
                        sorted.is_empty(),
                        "case {case}: declared empty, but {:?} is sorted under {order:?} of {:?}",
                        sorted[0],
                        perms[0].perm
                    );
                }
                Ok(()) => {
                    let (l, u) = (nb.lower(), nb.upper());
                    if (0..n).any(|j| l[j] > lo[j] || u[j] < up[j]) {
                        tightened += 1;
                    }
                    for x in &sorted {
                        for j in 0..n {
                            assert!(
                                (x[j] as f64) >= l[j] - 1e-9 && (x[j] as f64) <= u[j] + 1e-9,
                                "case {case}: {x:?} is sorted under {order:?} of {:?} but column {j} was cut to [{}, {}]",
                                perms[0].perm,
                                l[j],
                                u[j]
                            );
                        }
                    }
                }
            }
        }
        assert!(tightened > 100, "{tightened} boxes tightened");
        assert!(emptied > 20, "{emptied} boxes emptied");
    }

    /// On three binaries under the 3-cycle `0 → 1 → 2 → 0`, `γ(x) = (x_2, x_0, x_1)`. With `x_0`
    /// fixed at 0 the first pair `x_0 ≥ x_2` fixes `x_2 = 0`; the next pair `x_1 ≥ x_0` may be
    /// strict, and the peek at `x_1 = 0` finds the last pair `x_2 ≥ x_1` satisfiable, so `x_1`
    /// stays free: `(0, 1, 0) ⪰ (0, 0, 1)` is a sorted point and is kept.
    #[test]
    fn a_fixed_leader_fixes_its_image_and_keeps_the_sorted_point() {
        let lp = columns(3, 1.0);
        let perms = [LexPerm::new(vec![1, 2, 0]).unwrap()];
        let mut kind = LexRedKind::new(&perms, 3, LexOrder::Static);
        let mut nb = NodeBox::new(&lp);
        nb.load(&[(0, 0.0, 0.0)]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert_eq!(nb.upper(), &[0.0, 1.0, 0.0]);
        assert_eq!(nb.lower(), &[0.0, 0.0, 0.0]);
        assert_eq!(kind.tightenings, 1);
    }

    /// A pair whose boxes cannot meet is a contradiction: `x_0 ≤ 0`, `x_2 ≥ 1` under the
    /// transposition `(0 2)` asks `x_0 ≥ x_2`.
    #[test]
    fn a_pair_that_cannot_meet_is_infeasible() {
        let lp = columns(3, 1.0);
        let perms = [LexPerm::new(vec![2, 1, 0]).unwrap()];
        let mut kind = LexRedKind::new(&perms, 3, LexOrder::Static);
        let mut nb = NodeBox::new(&lp);
        nb.load(&[(0, 0.0, 0.0), (2, 1.0, 1.0)]);
        assert!(kind.propagate(&mut nb, tol()).is_err());
    }

    /// Under the dynamic order only the branched columns are compared: with nothing branched the
    /// kind moves nothing, and with column 2 branched first the pair `(x_2, x_0)` is compared
    /// ahead of the rest. Each node loads its trail before the order is set, as the search does.
    #[test]
    fn the_dynamic_order_follows_the_branching() {
        let lp = columns(3, 1.0);
        let perms = [LexPerm::new(vec![2, 1, 0]).unwrap()];
        let mut kind = LexRedKind::new(&perms, 3, LexOrder::Dynamic);
        let mut nb = NodeBox::new(&lp);
        nb.load(&[(0, 0.0, 0.0), (2, 1.0, 1.0)]);
        kind.set_branched(&[]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert_eq!(kind.tightenings, 0);
        nb.load(&[(0, 0.0, 0.0), (2, 1.0, 1.0)]);
        kind.set_branched(&[2]);
        // x_2 ≥ x_0 holds (1 ≥ 0): feasible under this order, unlike the static one.
        kind.propagate(&mut nb, tol()).unwrap();
        nb.load(&[(0, 0.0, 0.0), (2, 1.0, 1.0)]);
        kind.set_branched(&[0, 2]);
        assert!(kind.propagate(&mut nb, tol()).is_err());
    }
}
