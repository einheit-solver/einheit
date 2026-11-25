//! **Orbital fixing** at the nodes (Margot 2002; Ostrowski, Linderoth, Rossi & Smriglio 2011,
//! *Orbital branching*, Theorem 3): a node propagation over a permutation group of the model's
//! columns that fixes to 0 every column in the orbit of a column the path branched to 0.
//!
//! At a node, the path's branching decisions split the branched binaries into those fixed to 1
//! (`B₁`) and to 0 (`B₀`). Under the group `Δ` that fixes every column of `B₁`, two columns of one
//! orbit are interchangeable in every point of the node's subproblem, so a point with the orbit
//! member `j ∈ B₀` at 0 and another member at 1 has a symmetric counterpart in the sibling
//! subtree where that member was branched to 0 first. Keeping only the points with the whole
//! orbit at 0 loses no optimal value. The theorem's group is the setwise stabiliser of `B₁`; this
//! kind uses its pointwise stabiliser, a subgroup whose orbits are finer, so every fixing it finds
//! is one the theorem allows.
//!
//! **General integers.** A branch on a general integer usually narrows its range without fixing
//! it, and a permutation that moves the column does not keep that range: it is no symmetry of
//! the node. So `B₁` here is every branched column that is not fixed at 0, a binary at 1 or an
//! integer with a narrowed or raised range, and the group fixes each of them. A branched column
//! fixed at 0 is in `B₀` whatever its type, and its orbit's columns get the upper bound 0.
//!
//! The stabiliser is built down the path's `B₁` in branching order with Schreier's lemma
//! ([`crate::mip::symmetry`]'s chain machinery): each step's generators are kept per depth, so a
//! node sharing a prefix of `B₁` with the last node propagated reuses them. Each step is bounded,
//! and a truncated step generates a subgroup, which keeps every fixing valid.
//!
//! **Generators that keep `B₁` as a set** ([`OrbitalKind::with_setwise`]): when every held column
//! is a binary at 1, a generator of the group or of a shallower stabiliser of the chain that maps
//! `B₁` onto itself lies in the setwise stabiliser, so the orbits are read over the pointwise
//! stabiliser's generators and those. The
//! group they generate is still a subgroup of the theorem's, its orbits coarser than the pointwise
//! stabiliser's, and every fixing it finds stays valid. A held general integer keeps the kind on
//! the pointwise stabiliser: a permutation that moves it does not keep its range.
//!
//! The handling is dynamic: it reads the path, not a fixed order, so it is never combined with
//! the static Schreier–Sims cuts on the same generators ([`crate::mip::symmetry`] gives a
//! component to one handling only).

use std::time::{Duration, Instant};

use crate::mip::propagate::{Infeasible, NodeBox, Tolerances};
use crate::mip::symmetry::{orbit, stabilizer};

/// The wall budget of one stabiliser step, in milliseconds: a deeper node pays one step for the
/// column it branched to 1, every earlier step being kept from its parent. Past the budget the
/// step keeps the Schreier generators it has, a subgroup of the stabiliser.
pub const STEP_BUDGET_MS: u64 = 20;

/// Orbital fixing as a constraint kind over a [`NodeBox`]: once per node, the orbits of the
/// stabiliser of the path's branched columns that are not fixed at 0 are read, and every orbit
/// holding a 0-branching is fixed to 0.
#[derive(Debug)]
pub struct OrbitalKind<'r> {
    gens: &'r [Vec<u32>],
    /// Whether a model column is moved by some generator.
    member: Vec<bool>,
    /// The columns branched on along the path to the node, root first
    /// ([`set_branched`](Self::set_branched)).
    branched: Vec<u32>,
    /// The columns of `branched` the stabiliser holds at the node being propagated (every one
    /// not fixed at 0), in path order, and the generators of the pointwise stabiliser of each
    /// prefix: `stab[k]` fixes `held[..=k]`.
    held: Vec<u32>,
    stab: Vec<Vec<Vec<u32>>>,
    /// Scratch: union-find over the columns for the stabiliser's orbits, and which orbits hold a
    /// 0-branching.
    parent: Vec<u32>,
    zero_orbit: Vec<bool>,
    /// The node load this kind last propagated.
    generation: u64,
    /// Whether the next pass runs whatever the node.
    pending: bool,
    /// Whether the orbits also read the original generators that keep the held columns as a set
    /// ([`with_setwise`](Self::with_setwise)).
    setwise: bool,
    /// Scratch: whether a column is held at the node being propagated.
    held_mark: Vec<bool>,
    /// Columns fixed to 0 by this kind over its life, and nodes it proved empty.
    pub fixings: u64,
    pub prunes: u64,
}

impl<'r> OrbitalKind<'r> {
    /// The kind over `gens`, permutations of a model with `n` columns.
    #[must_use]
    pub fn new(gens: &'r [Vec<u32>], n: usize) -> Self {
        let mut member = vec![false; n];
        for g in gens {
            for (j, &k) in g.iter().enumerate() {
                if j != k as usize {
                    member[j] = true;
                }
            }
        }
        OrbitalKind {
            gens,
            member,
            branched: Vec::new(),
            held: Vec::new(),
            stab: Vec::new(),
            parent: vec![0; n],
            zero_orbit: vec![false; n],
            generation: u64::MAX,
            pending: true,
            setwise: false,
            held_mark: vec![false; n],
            fixings: 0,
            prunes: 0,
        }
    }

    /// The same kind, reading also the original generators that map the held columns onto
    /// themselves when every held column is a binary at 1 (the module's § Generators that keep
    /// `B₁` as a set).
    #[must_use]
    pub fn with_setwise(mut self, setwise: bool) -> Self {
        self.setwise = setwise;
        self
    }

    /// The columns the search branched on along the path to the node being propagated, root
    /// first. Call it before the node's first pass.
    pub fn set_branched(&mut self, branched: &[u32]) {
        self.branched.clear();
        self.branched.extend_from_slice(branched);
    }

    /// Run on the next pass whatever the node.
    pub fn seed_all(&mut self) {
        self.pending = true;
    }

    /// Take the box's state so far as read.
    pub fn skip_changes(&mut self, nb: &NodeBox) {
        self.generation = nb.generation();
    }

    /// Fix every orbit that holds a 0-branching, under the stabiliser of the path's other
    /// branched columns.
    ///
    /// # Errors
    /// [`Infeasible`] when a column to fix to 0 is already at 1: no point of the node survives
    /// the handling.
    pub fn propagate(&mut self, nb: &mut NodeBox, tol: Tolerances) -> Result<(), Infeasible> {
        if nb.generation() == self.generation && !self.pending {
            return Ok(());
        }
        self.generation = nb.generation();
        self.pending = false;
        if self.gens.is_empty() {
            return Ok(());
        }
        // The path's decisions, read off the box. A branched column fixed at 0 is a 0-branching.
        // Every other branched column is held by the stabiliser: a binary at 1, and a general
        // integer a branch narrowed or raised, whose range no permutation that moves it keeps.
        let (lo, hi) = (nb.lower(), nb.upper());
        let zero = |j: u32| hi[j as usize] <= tol.int && lo[j as usize] >= -tol.int;
        let held = |j: u32| !zero(j);
        // Reuse the stabiliser steps of the shared prefix of 1-branchings.
        let mut keep = 0;
        for &j in &self.branched {
            if !held(j) || !self.member[j as usize] {
                continue;
            }
            if keep < self.held.len() && self.held[keep] == j {
                keep += 1;
            } else {
                break;
            }
        }
        self.held.truncate(keep);
        self.stab.truncate(keep);
        let mut seen = keep;
        for &j in &self.branched {
            if !held(j) || !self.member[j as usize] {
                continue;
            }
            if seen > 0 {
                seen -= 1;
                continue;
            }
            let group: &[Vec<u32>] = match self.stab.last() {
                Some(g) => g,
                None => self.gens,
            };
            let next = if group.is_empty() {
                Vec::new()
            } else {
                let reps = orbit(j as usize, group);
                let deadline = Instant::now() + Duration::from_millis(STEP_BUDGET_MS);
                stabilizer(j as usize, group, &reps, deadline)
            };
            self.held.push(j);
            self.stab.push(next);
        }
        let group: &[Vec<u32>] = match self.stab.last() {
            Some(g) => g,
            None => self.gens,
        };
        // Only an orbit holding a 0-branching is fixed: a node with none has nothing to read.
        if !self
            .branched
            .iter()
            .any(|&j| zero(j) && self.member[j as usize])
        {
            return Ok(());
        }
        // The generators that keep the held columns as a set, when every held column is a binary
        // at 1: elements of the setwise stabiliser the pointwise one leaves out.
        let mut setwise: Vec<&Vec<u32>> = Vec::new();
        if self.setwise && !self.held.is_empty() {
            let at_one =
                |j: u32| lo[j as usize] >= 1.0 - tol.int && hi[j as usize] <= 1.0 + tol.int;
            if self.held.iter().all(|&j| at_one(j)) {
                for &j in &self.held {
                    self.held_mark[j as usize] = true;
                }
                // The original generators and those of every shallower stabiliser of the chain:
                // each that maps the held columns into themselves keeps them as a set.
                let shallower = self.stab.len().saturating_sub(1);
                let candidates = self
                    .gens
                    .iter()
                    .chain(self.stab[..shallower].iter().flatten());
                setwise.extend(candidates.filter(|g| {
                    self.held
                        .iter()
                        .all(|&j| self.held_mark[g[j as usize] as usize])
                }));
                for &j in &self.held {
                    self.held_mark[j as usize] = false;
                }
            }
        }
        if group.is_empty() && setwise.is_empty() {
            return Ok(());
        }
        // The group's orbits, as a union-find over the columns its generators move.
        let n = self.parent.len();
        for (j, p) in self.parent.iter_mut().enumerate() {
            *p = j as u32;
        }
        fn find(parent: &mut [u32], mut v: u32) -> u32 {
            while parent[v as usize] != v {
                let p = parent[v as usize];
                parent[v as usize] = parent[p as usize];
                v = p;
            }
            v
        }
        for g in group.iter().chain(setwise.iter().copied()) {
            for (j, &k) in g.iter().enumerate() {
                if j != k as usize {
                    let (a, b) = (find(&mut self.parent, j as u32), find(&mut self.parent, k));
                    if a != b {
                        self.parent[a.max(b) as usize] = a.min(b);
                    }
                }
            }
        }
        // Every orbit holding a 0-branching is fixed to 0.
        self.zero_orbit.iter_mut().for_each(|z| *z = false);
        let mut any = false;
        for &j in &self.branched {
            if zero(j) && self.member[j as usize] {
                let r = find(&mut self.parent, j);
                self.zero_orbit[r as usize] = true;
                any = true;
            }
        }
        if !any {
            return Ok(());
        }
        for i in 0..n {
            if !self.member[i] {
                continue;
            }
            let r = find(&mut self.parent, i as u32);
            if !self.zero_orbit[r as usize] || nb.upper()[i] <= tol.int {
                continue;
            }
            if nb.lower()[i] >= 1.0 - tol.int {
                self.prunes += 1;
                return Err(Infeasible);
            }
            let lo_i = nb.lower()[i];
            if nb.tighten(i, lo_i, 0.0, tol)? {
                self.fixings += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Model, VarType};
    use crate::model::ModelBuilder;

    fn tol() -> Tolerances {
        Tolerances {
            feas: 1e-6,
            int: 1e-6,
        }
    }

    /// `n` binary columns, no rows.
    fn binaries(n: usize) -> Model {
        let mut b = ModelBuilder::new();
        for j in 0..n {
            b.add_var(format!("x{j}"), 0.0, 0.0, 1.0);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        lp
    }

    /// The transposition of columns `a` and `b` on `n` columns.
    fn swap(n: usize, a: usize, b: usize) -> Vec<u32> {
        let mut p: Vec<u32> = (0..n as u32).collect();
        p.swap(a, b);
        p
    }

    /// The whole symmetric group on columns 0, 1, 2 (two adjacent swaps), column 3 fixed.
    fn s3() -> Vec<Vec<u32>> {
        vec![swap(4, 0, 1), swap(4, 1, 2)]
    }

    #[test]
    fn a_zero_branching_fixes_its_whole_orbit() {
        let lp = binaries(4);
        let gens = s3();
        let mut kind = OrbitalKind::new(&gens, 4);
        let mut nb = NodeBox::new(&lp);
        nb.load(&[(0, 0.0, 0.0)]);
        kind.set_branched(&[0]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert_eq!(nb.upper(), &[0.0, 0.0, 0.0, 1.0]);
        assert_eq!(kind.fixings, 2);
    }

    #[test]
    fn a_one_branching_is_stabilised_before_the_orbit_is_read() {
        let lp = binaries(4);
        let gens = s3();
        let mut kind = OrbitalKind::new(&gens, 4);
        let mut nb = NodeBox::new(&lp);
        // x0 branched to 1, then x1 to 0: the stabiliser of x0 swaps x1 and x2 only.
        nb.load(&[(0, 1.0, 1.0), (1, 0.0, 0.0)]);
        kind.set_branched(&[0, 1]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert_eq!(nb.lower(), &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(nb.upper(), &[1.0, 0.0, 0.0, 1.0]);
        assert_eq!((kind.fixings, kind.held.len()), (1, 1));
    }

    /// x0 and x1 branched to 1, x2 to 0, under the generator that swaps x0 with x1 and x2 with
    /// x3: the pointwise stabiliser of {x0, x1} leaves it out, so x3 stays free; the generator
    /// keeps {x0, x1} as a set, and with it read x3 lies in x2's orbit and is fixed to 0.
    #[test]
    fn a_generator_keeping_the_one_branchings_as_a_set_fixes_more() {
        let lp = binaries(4);
        let mut g: Vec<u32> = (0..4).collect();
        g.swap(0, 1);
        g.swap(2, 3);
        let gens = vec![g];
        let load = [(0, 1.0, 1.0), (1, 1.0, 1.0), (2, 0.0, 0.0)];
        let mut pointwise = OrbitalKind::new(&gens, 4);
        let mut nb = NodeBox::new(&lp);
        nb.load(&load);
        pointwise.set_branched(&[0, 1, 2]);
        pointwise.propagate(&mut nb, tol()).unwrap();
        assert_eq!(nb.upper()[3], 1.0, "the pointwise stabiliser fixes nothing");
        let mut setwise = OrbitalKind::new(&gens, 4).with_setwise(true);
        let mut nb = NodeBox::new(&lp);
        nb.load(&load);
        setwise.set_branched(&[0, 1, 2]);
        setwise.propagate(&mut nb, tol()).unwrap();
        assert_eq!(nb.upper()[3], 0.0);
        assert_eq!(setwise.fixings, 1);
    }

    /// A generator that maps a held column outside the held set is not read.
    #[test]
    fn a_generator_moving_a_one_branching_out_of_the_set_is_not_read() {
        let lp = binaries(4);
        let mut g: Vec<u32> = (0..4).collect();
        g.swap(0, 3);
        g.swap(1, 2);
        let gens = vec![g];
        let mut kind = OrbitalKind::new(&gens, 4).with_setwise(true);
        let mut nb = NodeBox::new(&lp);
        nb.load(&[(0, 1.0, 1.0), (1, 0.0, 0.0)]);
        kind.set_branched(&[0, 1]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert_eq!(nb.upper(), &[1.0, 0.0, 1.0, 1.0]);
        assert_eq!(kind.fixings, 0);
    }

    #[test]
    fn a_member_already_at_one_proves_the_node_empty() {
        let lp = binaries(4);
        let gens = s3();
        let mut kind = OrbitalKind::new(&gens, 4);
        let mut nb = NodeBox::new(&lp);
        // x1 branched to 0 while propagation fixed x2 to 1: no point keeps the whole orbit at 0.
        nb.load(&[(1, 0.0, 0.0), (2, 1.0, 1.0)]);
        kind.set_branched(&[1]);
        assert!(kind.propagate(&mut nb, tol()).is_err());
        assert_eq!(kind.prunes, 1);
    }

    #[test]
    fn the_stabiliser_prefix_is_reused_down_the_path() {
        let lp = binaries(4);
        let gens = s3();
        let mut kind = OrbitalKind::new(&gens, 4);
        let mut nb = NodeBox::new(&lp);
        nb.load(&[(0, 1.0, 1.0)]);
        kind.set_branched(&[0]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert_eq!(kind.stab.len(), 1);
        let first = kind.stab[0].clone();
        // The child branches x1 to 1 as well: one more step, the first kept.
        nb.load(&[(0, 1.0, 1.0), (1, 1.0, 1.0)]);
        kind.set_branched(&[0, 1]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert_eq!(kind.stab.len(), 2);
        assert_eq!(kind.stab[0], first);
        // A node on another path: x0 to 0 drops the whole chain.
        nb.load(&[(0, 0.0, 0.0)]);
        kind.set_branched(&[0]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert!(kind.stab.is_empty());
        assert_eq!(nb.upper(), &[0.0, 0.0, 0.0, 1.0]);
    }

    /// Two binaries and two integers in [0, 3]; one generator swaps the binaries and the
    /// integers together.
    fn paired() -> (Model, Vec<Vec<u32>>) {
        let mut b = ModelBuilder::new();
        for j in 0..2 {
            b.add_var(format!("x{j}"), 0.0, 0.0, 1.0);
        }
        for j in 0..2 {
            b.add_var(format!("y{j}"), 0.0, 0.0, 3.0);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Integer,
            VarType::Integer,
        ];
        (lp, vec![vec![1, 0, 3, 2]])
    }

    /// A branch that narrows a general integer without fixing it at 0 is a restriction the
    /// swap does not keep: the column is held like a 1-branching, the stabiliser is trivial,
    /// and a 0-branching below it fixes nothing else.
    #[test]
    fn a_narrowed_general_integer_is_held_like_a_one_branching() {
        let (lp, gens) = paired();
        for narrowed in [(2, 0.0, 1.0), (2, 2.0, 3.0), (2, 1.0, 1.0)] {
            let mut kind = OrbitalKind::new(&gens, 4);
            let mut nb = NodeBox::new(&lp);
            // y0 branched to the range, then x0 to 0.
            nb.load(&[narrowed, (0, 0.0, 0.0)]);
            kind.set_branched(&[2, 0]);
            kind.propagate(&mut nb, tol()).unwrap();
            assert_eq!(
                nb.upper()[1],
                1.0,
                "{narrowed:?}: x1 is not interchangeable with x0"
            );
            assert_eq!(kind.fixings, 0, "{narrowed:?}");
        }
    }

    /// A general integer branched down to 0 is a 0-branching: its orbit is fixed to 0 with it.
    #[test]
    fn a_general_integer_branched_to_zero_fixes_its_orbit() {
        let (lp, gens) = paired();
        let mut kind = OrbitalKind::new(&gens, 4);
        let mut nb = NodeBox::new(&lp);
        nb.load(&[(2, 0.0, 0.0)]);
        kind.set_branched(&[2]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert_eq!(nb.upper(), &[1.0, 1.0, 0.0, 0.0]);
        assert_eq!(kind.fixings, 1);
    }

    #[test]
    fn a_node_without_zero_branchings_moves_nothing() {
        let lp = binaries(4);
        let gens = s3();
        let mut kind = OrbitalKind::new(&gens, 4);
        let mut nb = NodeBox::new(&lp);
        nb.load(&[(3, 0.0, 0.0)]);
        kind.set_branched(&[3]);
        kind.propagate(&mut nb, tol()).unwrap();
        assert_eq!(nb.upper(), &[1.0, 1.0, 1.0, 0.0]);
        assert_eq!(kind.fixings, 0);
    }
}
