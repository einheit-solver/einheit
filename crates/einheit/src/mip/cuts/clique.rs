//! **Clique cuts** at the root, over the clique table ([`crate::mip::clique`]; Johnson & Padberg 1982,
//! *Degree-two inequalities, clique facets, and biperfect graphs*; Atamtürk, Nemhauser &
//! Savelsbergh 2000, *Conflict graphs in solving integer programming problems*).
//!
//! A clique `C` of literals gives `Σ_{l ∈ C} l ≤ 1`, which over the columns reads
//! `Σ_{x_j ∈ C} x_j − Σ_{x̄_k ∈ C} x_k ≤ 1 − |{x̄_k ∈ C}|`. Every cut is a clique of the conflict
//! graph, so it holds at every integer-feasible point, whatever the LP point it was separated at.
//!
//! **Separation** at the LP point `x*`, three ways:
//! * **The table's cliques.** Each clique whose literals' values sum past 1 is a cut. A merged
//!   clique spans rows, so this is where merging pays: a violated merged clique is one the rows
//!   imply only together.
//! * **Greedy.** From each fractional literal not already in a cut, in descending value, a clique
//!   grows by the highest-valued literal adjacent to every member; one whose values sum past 1 is
//!   a cut. This reaches violated cliques of the conflict graph the table does not list.
//! * **Exact, with a node limit** ([`max_weight_clique`]). A branch-and-bound maximum-weight
//!   clique search on the conflict graph of the fractional literals, with a greedy coloring
//!   bound (the weighted form of the coloring bound of Tomita & Seki 2003), records every maximal
//!   clique it reaches whose values sum past 1. Within its node limit it finds the violated
//!   cliques a greedy order misses; when it completes and records none, no clique of the graph is
//!   violated.
//!
//! A violated clique from the greedy or the search is extended by literals adjacent to every
//! member whatever their value, which keeps its violation and makes it stronger elsewhere. The
//! greedy stops at a work budget in clique entries visited, the search at its node limit, and all
//! three at the round's deadline.

use std::collections::HashSet;
use std::time::Instant;

use super::Cut;
use crate::mip::clique::{CliqueTable, column, is_positive};

/// Clique entries one round's greedy may visit, as a multiple of the table's entries, plus
/// [`ROUND_FLOOR`]. Provisional, not fitted.
pub const ROUND_WORK: f64 = 2.0;

/// The least work one round's greedy may spend, in clique entries visited.
pub const ROUND_FLOOR: u64 = 100_000;

/// Nodes the exact search may expand in one round. Provisional, not fitted.
pub const EXACT_NODES: u64 = 20_000;

/// The most fractional literals the exact search takes, the highest-valued first. Provisional, not
/// fitted: it bounds the search's bitsets at 2 MiB.
pub const EXACT_VERTICES: usize = 4_096;

/// A literal's value above which it counts as positive, and the violation a cut must exceed.
const EPS: f64 = 1e-6;

/// Scratch the greedy reuses from seed to seed.
struct Greedy<'t> {
    table: &'t CliqueTable,
    /// Per literal, the stamp of the last neighbourhood that reached it.
    mark: Vec<u32>,
    stamp: u32,
    work: u64,
}

impl Greedy<'_> {
    /// Extend the clique `members` by literals adjacent to every member, whatever their value;
    /// `cand` is scratch.
    fn extend(&mut self, members: &mut Vec<u32>, cand: &mut Vec<u32>) {
        let first = members[0];
        self.neighbours(first, members, |_| true, cand);
        for &m in &members[1..] {
            if cand.is_empty() {
                break;
            }
            let s = self.scan(m);
            cand.retain(|&l| self.mark[l as usize] == s);
        }
        cand.sort_unstable();
        while let Some(l) = cand.pop() {
            members.push(l);
            let s = self.scan(l);
            cand.retain(|&c| self.mark[c as usize] == s);
        }
    }

    /// Mark the neighbours of `u` with a fresh stamp and return it.
    fn scan(&mut self, u: u32) -> u32 {
        self.stamp += 1;
        for &c in self.table.cliques_of(u) {
            let members = self.table.clique(c as usize);
            self.work += members.len() as u64;
            for &l in members {
                self.mark[l as usize] = self.stamp;
            }
        }
        self.stamp
    }

    /// The neighbours of `u` that `keep` accepts, outside `members` and their complements, into
    /// `out`.
    fn neighbours(
        &mut self,
        u: u32,
        members: &[u32],
        keep: impl Fn(u32) -> bool,
        out: &mut Vec<u32>,
    ) {
        self.stamp += 1;
        let s = self.stamp;
        for &m in members {
            self.mark[m as usize] = s;
            self.mark[(m ^ 1) as usize] = s;
        }
        out.clear();
        for &c in self.table.cliques_of(u) {
            let clique = self.table.clique(c as usize);
            self.work += clique.len() as u64;
            for &l in clique {
                if self.mark[l as usize] != s && keep(l) {
                    self.mark[l as usize] = s;
                    out.push(l);
                }
            }
        }
    }
}

/// The cut `Σ_{l ∈ clique} l ≤ 1` over the columns, each representative of `clique` replaced by
/// its member `pick` chose; `scratch` is reused.
fn clique_cut(clique: &[u32], pick: &[u32], scratch: &mut Vec<u32>) -> Cut {
    scratch.clear();
    scratch.extend(clique.iter().map(|&r| pick[r as usize]));
    scratch.sort_unstable();
    let mut cut = Cut {
        cols: Vec::with_capacity(scratch.len()),
        coefs: Vec::with_capacity(scratch.len()),
        rhs: 1.0,
    };
    for &l in scratch.iter() {
        cut.cols.push(column(l));
        if is_positive(l) {
            cut.coefs.push(1.0);
        } else {
            cut.coefs.push(-1.0);
            cut.rhs -= 1.0;
        }
    }
    cut
}

/// Clique cuts over `table` violated at `x` by more than 1e-6, with efficacy at least
/// `min_efficacy`: the most efficacious `max_cuts`, in a deterministic order. Stops at `deadline`.
/// The table's cliques are over class representatives, valued at each class's largest member
/// ([`CliqueTable::literal_values`]); each cut takes that member.
#[must_use]
pub fn separate_clique(
    table: &CliqueTable,
    x: &[f64],
    min_efficacy: f64,
    max_cuts: usize,
    deadline: Option<Instant>,
) -> Vec<Cut> {
    let literals = table.literals();
    let (values, pick) = table.literal_values(x);
    let val = |l: u32| values[l as usize];
    let past = || deadline.is_some_and(|d| Instant::now() >= d);
    // Violated cliques found, as sorted literal lists; and per literal whether one holds it.
    let mut found: Vec<Vec<u32>> = Vec::new();
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    let mut covered = vec![false; literals];
    let mut keep = |clique: Vec<u32>, found: &mut Vec<Vec<u32>>, covered: &mut [bool]| {
        if seen.insert(clique.clone()) {
            for &l in &clique {
                covered[l as usize] = true;
            }
            found.push(clique);
        }
    };

    // The table's cliques.
    for c in 0..table.len() {
        let k = table.clique(c);
        if k.iter().map(|&l| val(l)).sum::<f64>() > 1.0 + EPS {
            keep(k.to_vec(), &mut found, &mut covered);
        }
    }
    if past() {
        return cuts_of(&found, &pick, x, min_efficacy, max_cuts);
    }

    // Greedy, from each fractional literal no cut holds yet.
    let mut seeds: Vec<u32> = (0..literals as u32)
        .filter(|&l| {
            let v = val(l);
            v > EPS && v < 1.0 - EPS && !table.cliques_of(l).is_empty()
        })
        .collect();
    seeds.sort_by(|&a, &b| val(b).total_cmp(&val(a)).then(a.cmp(&b)));
    let budget = (ROUND_WORK * table.entries() as f64) as u64 + ROUND_FLOOR;
    let mut g = Greedy {
        table,
        mark: vec![0u32; literals],
        stamp: 0,
        work: 0,
    };
    let mut members: Vec<u32> = Vec::new();
    let mut cand: Vec<u32> = Vec::new();
    for &seed in &seeds {
        if g.work >= budget || past() {
            break;
        }
        if covered[seed as usize] {
            continue;
        }
        members.clear();
        members.push(seed);
        let mut total = val(seed);
        // Grow among positive literals, the highest-valued first.
        g.neighbours(seed, &members, |l| val(l) > EPS, &mut cand);
        while !cand.is_empty() {
            let (bi, &best) = cand
                .iter()
                .enumerate()
                .max_by(|a, b| val(*a.1).total_cmp(&val(*b.1)).then(b.1.cmp(a.1)))
                .expect("non-empty");
            cand.swap_remove(bi);
            members.push(best);
            total += val(best);
            let s = g.scan(best);
            cand.retain(|&l| g.mark[l as usize] == s);
        }
        if total <= 1.0 + EPS {
            continue;
        }
        g.extend(&mut members, &mut cand);
        let mut clique = members.clone();
        clique.sort_unstable();
        keep(clique, &mut found, &mut covered);
    }
    if past() {
        return cuts_of(&found, &pick, x, min_efficacy, max_cuts);
    }

    // Exact, within its node limit.
    let search = max_weight_clique(
        table,
        &values,
        1.0,
        EXACT_NODES,
        EXACT_VERTICES,
        max_cuts.saturating_mul(4).max(1),
    );
    for mut members in search.violated {
        g.extend(&mut members, &mut cand);
        members.sort_unstable();
        keep(members, &mut found, &mut covered);
    }
    cuts_of(&found, &pick, x, min_efficacy, max_cuts)
}

/// What the exact search found.
#[derive(Debug, Clone, Default)]
pub struct ExactSearch {
    /// The heaviest clique it reached, as literals, and its value at the point.
    pub best: Vec<u32>,
    pub weight: f64,
    /// Every maximal clique it reached whose values sum past 1, as literals, at most the cap
    /// asked for.
    pub violated: Vec<Vec<u32>>,
    /// Fractional literals the search ran on, and whether those were all of them.
    pub vertices: usize,
    pub all_vertices: bool,
    /// Nodes expanded, and whether the search finished within its limit: then `weight` is the
    /// largest value any clique of the fractional literals' conflict graph has at the point.
    pub nodes: u64,
    pub complete: bool,
}

/// The fractional literals' conflict graph as bitsets, and the search's scratch per depth.
struct Search<'a> {
    w: &'a [f64],
    adj: &'a [u64],
    words: usize,
    floor: f64,
    best: f64,
    best_set: Vec<u32>,
    cur: Vec<u32>,
    nodes: u64,
    limit: u64,
    aborted: bool,
    cap: usize,
    violated: Vec<Vec<u32>>,
    /// Per depth: the candidate set, a copy for the coloring, and the coloring's order with each
    /// vertex's bound.
    sets: Vec<Vec<u64>>,
    colour: Vec<Vec<u64>>,
    order: Vec<Vec<(u32, f64)>>,
    avail: Vec<u64>,
}

impl Search<'_> {
    /// Expand the clique `cur` of weight `wc` by the candidates `sets[depth]`.
    fn expand(&mut self, depth: usize, wc: f64) {
        self.nodes += 1;
        if self.nodes > self.limit {
            self.aborted = true;
            return;
        }
        if self.sets.len() <= depth + 1 {
            self.sets.push(vec![0u64; self.words]);
            self.colour.push(vec![0u64; self.words]);
            self.order.push(Vec::new());
        }
        // Greedy coloring in vertex order (descending weight): each class is independent, so a
        // clique takes at most one vertex of it, and the first vertex of a class is its heaviest.
        let mut order = std::mem::take(&mut self.order[depth]);
        order.clear();
        let mut q = std::mem::take(&mut self.colour[depth]);
        q.copy_from_slice(&self.sets[depth]);
        let mut cum = 0.0;
        while q.iter().any(|&b| b != 0) {
            self.avail.copy_from_slice(&q);
            let mut class_max = None;
            while let Some(v) = first_bit(&self.avail) {
                let cmax = *class_max.get_or_insert(self.w[v as usize]);
                order.push((v, cum + cmax));
                clear_bit(&mut q, v);
                clear_bit(&mut self.avail, v);
                let row = v as usize * self.words;
                for (a, &n) in self.avail.iter_mut().zip(&self.adj[row..row + self.words]) {
                    *a &= !n;
                }
            }
            cum += class_max.unwrap_or(0.0);
        }
        self.colour[depth] = q;
        // Branch on the vertices of the last classes first: their bounds are the largest.
        for k in (0..order.len()).rev() {
            let (v, bound) = order[k];
            if wc + bound <= self.best.max(self.floor) + EPS {
                break;
            }
            let adj: &[u64] = self.adj;
            let row = &adj[v as usize * self.words..(v as usize + 1) * self.words];
            let (lo, hi) = self.sets.split_at_mut(depth + 1);
            let next = &mut hi[0];
            let mut empty = true;
            for ((n, &p), &a) in next.iter_mut().zip(&lo[depth]).zip(row) {
                *n = p & a;
                empty &= *n == 0;
            }
            self.cur.push(v);
            let wv = wc + self.w[v as usize];
            if empty {
                if wv > self.best {
                    self.best = wv;
                    self.best_set.clone_from(&self.cur);
                }
                if wv > 1.0 + EPS && self.violated.len() < self.cap {
                    self.violated.push(self.cur.clone());
                }
            } else {
                self.expand(depth + 1, wv);
            }
            self.cur.pop();
            clear_bit(&mut self.sets[depth], v);
            if self.aborted {
                break;
            }
        }
        self.order[depth] = order;
    }
}

fn first_bit(set: &[u64]) -> Option<u32> {
    set.iter()
        .position(|&b| b != 0)
        .map(|i| (i * 64) as u32 + set[i].trailing_zeros())
}

fn clear_bit(set: &mut [u64], v: u32) {
    set[(v / 64) as usize] &= !(1u64 << (v % 64));
}

/// The maximum-weight clique of the conflict graph over the literals fractional at the point,
/// weighted by their `values` (per literal, as [`CliqueTable::literal_values`] gives them), within `node_limit` nodes and over at most `max_vertices` literals (the
/// highest-valued). Subtrees that cannot pass `floor` are not searched, so a complete search
/// reports the heaviest clique exactly when it is heavier than `floor` (separation passes 1, a
/// read of the graph 0). Records up to `cap` maximal cliques whose values sum past 1.
#[must_use]
pub fn max_weight_clique(
    table: &CliqueTable,
    values: &[f64],
    floor: f64,
    node_limit: u64,
    max_vertices: usize,
    cap: usize,
) -> ExactSearch {
    let val = |l: u32| values[l as usize];
    // Fractional literals only: a literal at 1 forms a violated clique only with a neighbour
    // that is positive, a pair the greedy finds from that neighbour, and the literals at 1 are
    // the complements of every column at 0, which would crowd the fractional ones out of the cap.
    let mut verts: Vec<u32> = (0..table.literals() as u32)
        .filter(|&l| {
            let v = val(l);
            v > EPS && v < 1.0 - EPS && !table.cliques_of(l).is_empty()
        })
        .collect();
    verts.sort_by(|&a, &b| val(b).total_cmp(&val(a)).then(a.cmp(&b)));
    let all_vertices = verts.len() <= max_vertices;
    verts.truncate(max_vertices);
    let n = verts.len();
    let mut out = ExactSearch {
        vertices: n,
        all_vertices,
        complete: true,
        ..ExactSearch::default()
    };
    if n == 0 {
        return out;
    }
    let words = n.div_ceil(64);
    let mut local = vec![u32::MAX; table.literals()];
    for (i, &l) in verts.iter().enumerate() {
        local[l as usize] = i as u32;
    }
    let mut adj = vec![0u64; n * words];
    for (i, &l) in verts.iter().enumerate() {
        let row = &mut adj[i * words..(i + 1) * words];
        for &c in table.cliques_of(l) {
            for &m in table.clique(c as usize) {
                let k = local[m as usize];
                if k != u32::MAX && k as usize != i {
                    row[k as usize / 64] |= 1u64 << (k % 64);
                }
            }
        }
    }
    let w: Vec<f64> = verts.iter().map(|&l| val(l)).collect();
    let mut s = Search {
        w: &w,
        adj: &adj,
        words,
        floor,
        best: 0.0,
        best_set: Vec::new(),
        cur: Vec::new(),
        nodes: 0,
        limit: node_limit,
        aborted: false,
        cap,
        violated: Vec::new(),
        sets: vec![vec![u64::MAX; words]],
        colour: vec![vec![0u64; words]],
        order: vec![Vec::new()],
        avail: vec![0u64; words],
    };
    // Every vertex is a candidate at the root.
    if !n.is_multiple_of(64) {
        s.sets[0][words - 1] = (1u64 << (n % 64)) - 1;
    }
    s.expand(0, 0.0);
    let lit = |v: &u32| verts[*v as usize];
    out.best = s.best_set.iter().map(lit).collect();
    out.weight = s.best;
    out.violated = s
        .violated
        .iter()
        .map(|k| k.iter().map(lit).collect())
        .collect();
    out.nodes = s.nodes;
    out.complete = !s.aborted;
    out
}

/// The cuts of the cliques `found` (each representative replaced by its member `pick` chose),
/// efficacy at least `min_efficacy`, the `max_cuts` most efficacious, in the order found among
/// equals.
fn cuts_of(
    found: &[Vec<u32>],
    pick: &[u32],
    x: &[f64],
    min_efficacy: f64,
    max_cuts: usize,
) -> Vec<Cut> {
    let mut scratch = Vec::new();
    let mut cuts: Vec<(f64, Cut)> = found
        .iter()
        .map(|k| clique_cut(k, pick, &mut scratch))
        .filter_map(|c| {
            let e = c.efficacy(x);
            (c.violation(x) > EPS && e >= min_efficacy).then_some((e, c))
        })
        .collect();
    cuts.sort_by(|a, b| b.0.total_cmp(&a.0));
    cuts.truncate(max_cuts);
    cuts.into_iter().map(|(_, c)| c).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Model, VarType};
    use crate::model::ModelBuilder;

    /// Five binaries: the triangle `a + b ≤ 1`, `b + c ≤ 1`, `a + c ≤ 1` over three rows,
    /// `3d − 4e ≥ −1` (`e = 1` forces `d = 1`: `e` conflicts with `d̄`), and `c + 2d ≤ 2.5`.
    fn model() -> Model {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = ["a", "b", "c", "d", "e"]
            .iter()
            .map(|n| b.add_var(*n, 0.0, 0.0, 1.0))
            .collect();
        b.add_constraint("ab", &[(v[0], 1.0), (v[1], 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint("bc", &[(v[1], 1.0), (v[2], 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint("ac", &[(v[0], 1.0), (v[2], 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint("de", &[(v[3], 3.0), (v[4], -4.0)], -1.0, f64::INFINITY);
        b.add_constraint("cd", &[(v[2], 1.0), (v[3], 2.0)], f64::NEG_INFINITY, 2.5);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 5];
        lp
    }

    /// The triangle's LP point `a = b = c = ½` meets every row and violates `a + b + c ≤ 1`:
    /// the merged table lists it, the unmerged one leaves it to the greedy, and both find it.
    #[test]
    fn the_triangle_is_separated_merged_or_not() {
        let lp = model();
        let x = [0.5, 0.5, 0.5, 0.0, 0.0];
        for t in [CliqueTable::new(&lp), CliqueTable::build(&lp, false)] {
            let cuts = separate_clique(&t, &x, 1e-6, 10, None);
            assert!(!cuts.is_empty(), "{t:?}");
            let c = &cuts[0];
            assert!(c.violation(&x) > 0.4);
            assert_eq!(&c.cols[..3], &[0, 1, 2], "{c:?}");
        }
    }

    /// A complement in the clique: `{e, d̄}` with `x = (·, ·, ·, 0.2, 0.9)` has value
    /// `0.9 + 0.8 > 1`, and the cut `e − d ≤ 0` is violated by 0.7.
    #[test]
    fn a_complemented_clique_is_cut_on_its_columns() {
        let lp = model();
        let t = CliqueTable::new(&lp);
        let x = [0.0, 0.0, 0.0, 0.2, 0.9];
        let cuts = separate_clique(&t, &x, 1e-6, 10, None);
        let c = cuts
            .iter()
            .find(|c| c.cols == [3, 4])
            .unwrap_or_else(|| panic!("{cuts:?}"));
        assert_eq!((c.coefs.as_slice(), c.rhs), (&[-1.0, 1.0][..], 0.0));
        assert!((c.violation(&x) - 0.7).abs() < 1e-12);
    }

    /// A point that violates no clique gives no cut.
    #[test]
    fn a_point_inside_every_clique_gives_none() {
        let lp = model();
        let t = CliqueTable::new(&lp);
        assert!(separate_clique(&t, &[0.3, 0.3, 0.3, 0.5, 0.5], 1e-6, 10, None).is_empty());
    }

    /// A random binary model over `n` columns: pairs, implications and short packing rows.
    fn random_packing(seed: &mut u64, n: usize, m: usize) -> Model {
        let mut next = |k: u64| {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*seed >> 33) % k
        };
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        for i in 0..m {
            let k = 2 + next(2) as usize;
            let mut cols: Vec<usize> = Vec::new();
            while cols.len() < k {
                let j = next(n as u64) as usize;
                if !cols.contains(&j) {
                    cols.push(j);
                }
            }
            let terms: Vec<_> = if k == 2 && next(3) == 0 {
                vec![(v[cols[0]], 1.0), (v[cols[1]], -1.0)] // an implication
            } else {
                cols.iter().map(|&j| (v[j], 1.0)).collect()
            };
            let rhs = if terms[1].1 < 0.0 { 0.0 } else { 1.0 };
            b.add_constraint(format!("r{i}"), &terms, f64::NEG_INFINITY, rhs);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        lp
    }

    /// The exact search's best clique is the heaviest clique of the fractional literals' conflict
    /// graph, by enumeration of every literal subset, on random models and points; each clique it
    /// records as violated is a clique whose values sum past 1.
    #[test]
    fn the_exact_search_finds_the_heaviest_clique() {
        let mut seed = 2830u64;
        let mut violated_seen = 0usize;
        for _ in 0..300 {
            let n = 4 + (seed % 4) as usize;
            let lp = random_packing(&mut seed, n, 2 * n);
            let t = CliqueTable::new(&lp);
            let x: Vec<f64> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(7);
                    ((seed >> 33) % 5) as f64 / 4.0
                })
                .collect();
            let literals = 2 * n as u32;
            let (values, _) = t.literal_values(&x);
            let mut brute = 0.0f64;
            for mask in 0u32..1 << literals {
                // The search runs on the representatives in some clique whose value is
                // fractional.
                if (0..literals).any(|l| {
                    let v = values[l as usize];
                    mask >> l & 1 == 1 && (t.cliques_of(l).is_empty() || v <= EPS || v >= 1.0 - EPS)
                }) {
                    continue;
                }
                let set: Vec<u32> = (0..literals).filter(|&l| mask >> l & 1 == 1).collect();
                let clique = set
                    .iter()
                    .enumerate()
                    .all(|(i, &u)| set[i + 1..].iter().all(|&w| t.adjacent(u, w)));
                if clique {
                    brute = brute.max(set.iter().map(|&l| values[l as usize]).sum());
                }
            }
            let got = max_weight_clique(&t, &values, 0.0, u64::MAX, usize::MAX, 100);
            assert!(got.complete && got.all_vertices);
            assert!(
                (got.weight - brute).abs() < 1e-9,
                "search {} against enumeration {brute}",
                got.weight
            );
            // With the separation floor, a clique is reported exactly when one passes 1.
            let sep = max_weight_clique(&t, &values, 1.0, u64::MAX, usize::MAX, 100);
            assert_eq!(sep.violated.is_empty(), brute <= 1.0 + EPS, "{brute}");
            for k in got.violated.iter().chain(std::iter::once(&got.best)) {
                for (i, &u) in k.iter().enumerate() {
                    assert!(k[i + 1..].iter().all(|&w| t.adjacent(u, w)), "{k:?}");
                }
            }
            for k in &got.violated {
                assert!(k.iter().map(|&l| values[l as usize]).sum::<f64>() > 1.0 + EPS);
                violated_seen += 1;
            }
        }
        assert!(violated_seen > 20, "{violated_seen}");
    }

    /// Equivalent literals join neighbourhoods: with `x ≤ y` and `y ≤ x`, the rows `z + x ≤ 1`,
    /// `w + y ≤ 1` and `z + w ≤ 1` hold the clique `{x, z, w}`, which no row and no merge of the
    /// rows' cliques without the equivalence states. At `x = y = z = w = ½` every row holds and
    /// the clique is violated by ½; the cut takes `x` or `y`, whichever is larger.
    #[test]
    fn an_equivalence_joins_two_rows_into_a_violated_clique() {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = ["x", "y", "z", "w"]
            .iter()
            .map(|n| b.add_var(*n, 0.0, 0.0, 1.0))
            .collect();
        let inf = f64::NEG_INFINITY;
        b.add_constraint("xy", &[(v[0], 1.0), (v[1], -1.0)], inf, 0.0);
        b.add_constraint("yx", &[(v[1], 1.0), (v[0], -1.0)], inf, 0.0);
        b.add_constraint("zx", &[(v[2], 1.0), (v[0], 1.0)], inf, 1.0);
        b.add_constraint("wy", &[(v[3], 1.0), (v[1], 1.0)], inf, 1.0);
        b.add_constraint("zw", &[(v[2], 1.0), (v[3], 1.0)], inf, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 4];
        let t = CliqueTable::new(&lp);
        assert_eq!(t.stats().equivalent, 2, "y and ȳ map to x and x̄");
        assert_eq!(t.representative(2), 0);
        assert!(t.adjacent(0, 6) && t.adjacent(2, 6) && t.adjacent(4, 6));
        let x = [0.5, 0.5, 0.5, 0.5];
        let cuts = separate_clique(&t, &x, 1e-6, 10, None);
        let c = cuts
            .iter()
            .find(|c| c.cols.len() == 3)
            .unwrap_or_else(|| panic!("{cuts:?}"));
        assert!((c.violation(&x) - 0.5).abs() < 1e-12, "{c:?}");
        // The member taken is the larger at the point.
        let cuts = separate_clique(&t, &[0.4, 0.6, 0.5, 0.5], 1e-6, 10, None);
        assert!(cuts.iter().any(|c| c.cols == [1, 2, 3]), "{cuts:?}");
        // Without the reverse implication there is no equivalence and no such clique.
        let mut b = ModelBuilder::new();
        let v: Vec<_> = ["x", "y", "z", "w"]
            .iter()
            .map(|n| b.add_var(*n, 0.0, 0.0, 1.0))
            .collect();
        b.add_constraint("xy", &[(v[0], 1.0), (v[1], -1.0)], inf, 0.0);
        b.add_constraint("zx", &[(v[2], 1.0), (v[0], 1.0)], inf, 1.0);
        b.add_constraint("wy", &[(v[3], 1.0), (v[1], 1.0)], inf, 1.0);
        b.add_constraint("zw", &[(v[2], 1.0), (v[3], 1.0)], inf, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 4];
        let t = CliqueTable::new(&lp);
        assert_eq!(t.stats().equivalent, 0);
        assert!(!t.adjacent(0, 6));
    }

    /// Every cut holds at every integer point of the model, at random LP points.
    #[test]
    fn every_cut_holds_at_every_integer_point() {
        let lp = model();
        let points: Vec<[f64; 5]> = (0..32u32)
            .map(|m| std::array::from_fn(|k| f64::from((m >> k) & 1)))
            .filter(|p| {
                (0..lp.num_rows()).all(|i| {
                    let act: f64 = (0..5)
                        .map(|j| {
                            (lp.col_ptr[j]..lp.col_ptr[j + 1])
                                .filter(|&k| lp.row_idx[k] == i)
                                .map(|k| lp.val[k] * p[j])
                                .sum::<f64>()
                        })
                        .sum();
                    act >= lp.row_lower[i] - 1e-9 && act <= lp.row_upper[i] + 1e-9
                })
            })
            .collect();
        assert!(!points.is_empty());
        let mut seed = 7u64;
        let mut cuts_seen = 0;
        for t in [CliqueTable::new(&lp), CliqueTable::build(&lp, false)] {
            for _ in 0..200 {
                let x: [f64; 5] = std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    ((seed >> 33) % 1001) as f64 / 1000.0
                });
                for cut in separate_clique(&t, &x, 0.0, 50, None) {
                    cuts_seen += 1;
                    for p in &points {
                        assert!(cut.activity(p) <= cut.rhs + 1e-9, "{cut:?} cuts off {p:?}");
                    }
                }
            }
        }
        assert!(cuts_seen > 50, "{cuts_seen}");
    }
}
