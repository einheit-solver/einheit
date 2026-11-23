//! The **clique table**: sets of binary literals at most one of which is 1 at every
//! integer-feasible point (Atamtürk, Nemhauser & Savelsbergh 2000, *Conflict graphs in solving
//! integer programming problems*; Achterberg, Bixby, Gu, Rothberg & Weninger 2020, *Presolve
//! reductions in mixed integer programming*, §5.5 on clique merging).
//!
//! **Literals.** Literal `2j` is binary column `x_j` at 1, literal `2j + 1` its complement
//! `x̄_j = 1 − x_j` at 1. Two literals **conflict** when no integer-feasible point has both at 1,
//! and a set of pairwise conflicting literals — a clique of the conflict graph — gives the valid
//! inequality `Σ literals ≤ 1`. A literal and its complement are never in one clique.
//!
//! **Cliques from rows.** Each finite side of a row is read as `Σ_j a_j·x_j ≤ b`. Over every
//! column's bounds its least activity is `L`, and `s = b − L` is its slack there. A binary with
//! `a_j > 0` puts weight `a_j` on `x_j` (the least activity has it at 0); one with `a_j < 0` puts
//! `|a_j|` on `x̄_j`. Two literals conflict when their weights together exceed `s`: with both at 1
//! the side's activity is at least `L + w_u + w_v > b`. Sorted by weight, the heaviest literals form
//! one clique while each adjacent pair conflicts, and each lighter literal forms another with the
//! prefix of heavier ones it conflicts with. So a set-packing or set-partitioning row gives its
//! whole support as one clique, `x + y ≤ 1` gives `{x, y}`, and the implication row `x − y ≤ 0`
//! gives `{x, ȳ}`. A conflict is claimed only when the weights exceed the slack by more than the
//! row's feasibility tolerance, so no point a solver accepts as feasible violates a clique.
//!
//! **Cliques from pairs of rows.** Two row sides `Σ a·x ≤ b` and `Σ c·x ≤ d` whose parts over the
//! columns that are not binaries cancel when the sides are scaled by positive weights `1/s` and
//! `1/t` (`a_k/s = −c_k/t` on every such column, and none outside both) sum to a side over
//! binaries alone, `Σ (a_j/s + c_j/t)·x_j ≤ b/s + d/t`, which holds wherever the two do. That side
//! gives its cliques as a row's side does. A pair of big-M rows that orders two continuous
//! columns one way when a binary is 1 and the other way when a second binary is 1,
//! `M·x + u − v ≤ M − 1` and `M·y − u + v ≤ M − 1`, sums to `M·x + M·y ≤ 2M − 2`: the binaries
//! conflict, which neither row shows alone, and which bound propagation does not find either,
//! since fixing one binary leaves the other row's continuous columns their whole range. A part over
//! a single column is left out: there fixing one binary moves that column's bound, and propagation
//! finds the conflict, as probing does. Pairs are
//! found by hashing each side's scaled part over the other columns against its negation; a part
//! that many sides share pairs only its first [`PAIR_PARTNERS`] sides. [`paired_cliques`] lists
//! them and [`with_clique_rows`] writes them into a model as rows, so every node's relaxation has
//! them.
//!
//! **Conflicts from probing.** Pairs of literals probing proved conflicting
//! ([`crate::mip::probing::probe_conflicts`]) join the row cliques as two-literal cliques before
//! merging, so merging can extend a row's clique through them.
//!
//! **Equivalent literals.** Two literals `u` and `v` with both `{u, v}` and `{ū, v̄}` edges of the
//! graph satisfy `u + v ≤ 1` and `u + v ≥ 1`, so `v = ū` at every integer-feasible point. Such
//! pairs are found by scanning each literal's neighbours against its complement's, and joined into
//! classes of literals equal at every integer-feasible point (with each class's complements a
//! class too). Each class is represented by its smallest literal, and the cliques are rewritten
//! over representatives: an edge to one member of a class is an edge to all of them, so the
//! classes join neighbourhoods that the rows keep apart. A clique whose rewriting holds a
//! representative and its complement keeps the rest, which is still a clique. Should a literal
//! fall into its complement's class, the rows admit no integer point, and the table keeps the
//! literals as they are. The search for pairs runs under the merging budget.
//!
//! **Merging.** Each row's clique, the largest first, is extended greedily by literals adjacent to
//! every member — a common neighbour of all of them, through any of the row cliques — the one in
//! the most row cliques first, until none is left. Every row clique the extended one contains is
//! dominated and dropped. The extension is a clique of the same conflict graph, so it holds
//! wherever the rows do; it is stronger than the rows it subsumes, which the LP relaxation sees one
//! at a time. Three set-packing rows `x1 + x2 ≤ 1`, `x1 + x3 ≤ 1`, `x2 + x3 ≤ 1` merge into
//! `x1 + x2 + x3 ≤ 1`. Merging spends at most a work budget, counted in clique entries visited;
//! what it has not reached when the budget runs out stays in the table as the rows gave it.
//!
//! **Layout.** The cliques are one flat list with offsets, each clique's literals ascending, and
//! each literal's cliques are a second flat list with offsets: the neighbours of a literal are
//! the members of its cliques. Only representatives are in cliques; every literal maps to its
//! class's representative, and each representative lists its class.
//!
//! **Reading a point.** A representative's value at an LP point is the largest of its members'
//! values ([`CliqueTable::literal_values`]), since every member is equal to it at every
//! integer-feasible point: a clique over representatives gives a valid cut for any choice of one
//! member per representative, and the most violated choice takes each class's largest.

use std::time::Instant;

use crate::lp::Model;

use crate::mip::cuts::RowView;

/// A conflict is claimed only when the weights exceed the slack by more than this, relative to
/// `max(1, |b|)` — the row's feasibility tolerance, so a point that satisfies the row within the
/// tolerance satisfies the clique.
const MARGIN: f64 = 1e-6;

/// Allowance for rounding in a side's least activity, relative to the magnitude of its terms.
const ROUNDING: f64 = 1e-9;

/// Clique entries the rows may contribute, as a multiple of the model's nonzeros, at least
/// [`ENTRY_FLOOR`]; sides past it are left out, which only leaves conflicts out. Provisional, not
/// fitted.
pub const ENTRY_SHARE: f64 = 4.0;

/// The least number of clique entries the rows may contribute.
pub const ENTRY_FLOOR: usize = 1_000_000;

/// Merging's work budget in clique entries visited, as a multiple of the row cliques' entries, at
/// least [`MERGE_FLOOR`]. Provisional, not fitted.
pub const MERGE_WORK: f64 = 100.0;

/// The least work merging may spend, in clique entries visited.
pub const MERGE_FLOOR: u64 = 10_000_000;

/// Sides with one part over the columns that are not binaries that another side may pair with
/// ([`paired_cliques`]): a part many sides share would otherwise pair
/// quadratically. A bound on work, not a fitted number: the big-M orderings it is for pair each
/// part once.
pub const PAIR_PARTNERS: usize = 8;

/// Literal `x_j` at `value`.
#[inline]
#[must_use]
pub fn literal(j: usize, value: bool) -> u32 {
    (2 * j + usize::from(!value)) as u32
}

/// The column of literal `l`.
#[inline]
#[must_use]
pub fn column(l: u32) -> usize {
    (l / 2) as usize
}

/// Whether literal `l` is its column at 1 (not the complement).
#[inline]
#[must_use]
pub fn is_positive(l: u32) -> bool {
    l & 1 == 0
}

/// Literal `l`'s value at the point `x`.
#[inline]
#[must_use]
pub fn value(x: &[f64], l: u32) -> f64 {
    let v = x[column(l)];
    if is_positive(l) { v } else { 1.0 - v }
}

/// Whether column `j` is a binary of `lp`: integer, with bounds exactly `[0, 1]`.
#[inline]
#[must_use]
pub fn is_binary(lp: &Model, j: usize) -> bool {
    lp.is_integer(j) && lp.col_lower[j] == 0.0 && lp.col_upper[j] == 1.0
}

/// What building the table did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CliqueStats {
    /// Cliques the rows gave.
    pub row_cliques: usize,
    /// Conflicts from probing the table took as two-literal cliques.
    pub conflicts: usize,
    /// Literals mapped to another literal of their class (equivalent literals, module docs).
    pub equivalent: usize,
    /// Row cliques and conflicts merging extended by at least one literal.
    pub extended: usize,
    /// Row cliques and conflicts an extended or larger clique contains, dropped.
    pub dominated: usize,
    /// Cliques in the table.
    pub cliques: usize,
    /// Literals over every clique in the table.
    pub entries: usize,
    /// The largest clique's size.
    pub largest: usize,
    /// Whether merging stopped on its work budget before every row clique was reached.
    pub budget_spent: bool,
    /// Wall seconds building took.
    pub secs: f64,
}

/// Cliques as one flat list: clique `c` is `members[off[c]..off[c + 1]]`, ascending.
#[derive(Debug, Clone, Default)]
struct Flat {
    off: Vec<u32>,
    members: Vec<u32>,
}

impl Flat {
    fn new() -> Flat {
        Flat {
            off: vec![0],
            members: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.off.len() - 1
    }

    fn get(&self, c: usize) -> &[u32] {
        &self.members[self.off[c] as usize..self.off[c + 1] as usize]
    }

    /// Append a clique of two or more literals; `members` is sorted in place.
    fn push(&mut self, members: &mut [u32]) {
        debug_assert!(members.len() >= 2);
        members.sort_unstable();
        self.members.extend_from_slice(members);
        self.off.push(self.members.len() as u32);
    }

    /// Each literal's cliques, over `literals` literals: `(off, cliques)` with literal `l`'s
    /// cliques at `cliques[off[l]..off[l + 1]]`, ascending.
    fn index(&self, literals: usize) -> (Vec<u32>, Vec<u32>) {
        let mut off = vec![0u32; literals + 1];
        for &l in &self.members {
            off[l as usize + 1] += 1;
        }
        for l in 0..literals {
            off[l + 1] += off[l];
        }
        let mut at = off.clone();
        let mut cliques = vec![0u32; self.members.len()];
        for c in 0..self.len() {
            for &l in self.get(c) {
                cliques[at[l as usize] as usize] = c as u32;
                at[l as usize] += 1;
            }
        }
        (off, cliques)
    }
}

/// The clique table of a model: its cliques, and each literal's cliques.
#[derive(Debug, Clone)]
pub struct CliqueTable {
    cliques: Flat,
    lit_off: Vec<u32>,
    lit_cliques: Vec<u32>,
    /// Each literal's class representative (itself when it has no equivalent literal).
    rep: Vec<u32>,
    /// Each representative's class, members ascending, as `class_members[class_off[r]..]`;
    /// empty for a literal that represents nothing.
    class_off: Vec<u32>,
    class_members: Vec<u32>,
    stats: CliqueStats,
}

impl CliqueTable {
    /// The clique table of `lp`'s rows over its binaries, merged (module docs).
    #[must_use]
    pub fn new(lp: &Model) -> CliqueTable {
        CliqueTable::build(lp, true)
    }

    /// The clique table of `lp`'s rows; `merge` false keeps the rows' cliques as they are.
    #[must_use]
    pub fn build(lp: &Model, merge: bool) -> CliqueTable {
        CliqueTable::with_conflicts(lp, merge, &[])
    }

    /// The clique table of `lp`'s rows and of the literal pairs `conflicts`, each of which holds
    /// for every integer-feasible point of `lp` ([`crate::mip::probing::probe_conflicts`]); a pair over
    /// a column that is not a binary of `lp` is left out.
    #[must_use]
    pub fn with_conflicts(lp: &Model, merge: bool, conflicts: &[(u32, u32)]) -> CliqueTable {
        let started = Instant::now();
        let literals = 2 * lp.num_cols();
        let cap = ((ENTRY_SHARE * lp.nnz() as f64) as usize)
            .max(ENTRY_FLOOR)
            .min(u32::MAX as usize - 1);
        let mut rows = row_cliques(lp, cap);
        let from_rows = rows.len();
        for &(u, v) in conflicts {
            let (a, b) = (column(u), column(v));
            if a == b || a >= lp.num_cols() || b >= lp.num_cols() {
                continue;
            }
            if !is_binary(lp, a) || !is_binary(lp, b) || rows.members.len() + 2 > cap {
                continue;
            }
            rows.push(&mut [u, v]);
        }
        let mut stats = CliqueStats {
            row_cliques: from_rows,
            conflicts: rows.len() - from_rows,
            ..CliqueStats::default()
        };
        let budget = ((MERGE_WORK * rows.members.len() as f64) as u64).max(MERGE_FLOOR);
        let rep = equivalences(&rows, literals, budget);
        let rows = match &rep {
            Some(rep) => over_representatives(&rows, rep),
            None => rows,
        };
        let rep = rep.unwrap_or_else(|| (0..literals as u32).collect());
        stats.equivalent = (0..literals).filter(|&l| rep[l] != l as u32).count();
        let mut class_off = vec![0u32; literals + 1];
        for &r in &rep {
            class_off[r as usize + 1] += 1;
        }
        for l in 0..literals {
            class_off[l + 1] += class_off[l];
        }
        let mut at = class_off.clone();
        let mut class_members = vec![0u32; literals];
        for (l, &r) in rep.iter().enumerate() {
            class_members[at[r as usize] as usize] = l as u32;
            at[r as usize] += 1;
        }
        let cliques = if merge {
            merged(&rows, literals, budget, &mut stats)
        } else {
            rows
        };
        let (lit_off, lit_cliques) = cliques.index(literals);
        stats.cliques = cliques.len();
        stats.entries = cliques.members.len();
        stats.largest = (0..cliques.len())
            .map(|c| cliques.get(c).len())
            .max()
            .unwrap_or(0);
        stats.secs = started.elapsed().as_secs_f64();
        CliqueTable {
            cliques,
            lit_off,
            lit_cliques,
            rep,
            class_off,
            class_members,
            stats,
        }
    }

    /// Literal `l`'s class representative.
    #[must_use]
    pub fn representative(&self, l: u32) -> u32 {
        self.rep[l as usize]
    }

    /// The literals representative `r` stands for, itself among them, ascending; empty when `r`
    /// represents no class.
    #[must_use]
    pub fn class(&self, r: u32) -> &[u32] {
        &self.class_members
            [self.class_off[r as usize] as usize..self.class_off[r as usize + 1] as usize]
    }

    /// Each literal's value at the point `x`, and the member that gives it: for a representative
    /// the largest value of its class and the member holding it (the smallest literal among
    /// ties), for any other literal its own value and itself. Values are clamped to `[0, 1]`.
    #[must_use]
    pub fn literal_values(&self, x: &[f64]) -> (Vec<f64>, Vec<u32>) {
        let n = self.literals();
        let mut values: Vec<f64> = (0..n as u32).map(|l| value(x, l).clamp(0.0, 1.0)).collect();
        let mut pick: Vec<u32> = (0..n as u32).collect();
        for r in 0..n as u32 {
            let class = self.class(r);
            if class.len() < 2 {
                continue;
            }
            let (mut best, mut at) = (f64::NEG_INFINITY, r);
            for &m in class {
                let v = value(x, m).clamp(0.0, 1.0);
                if v > best {
                    best = v;
                    at = m;
                }
            }
            values[r as usize] = best;
            pick[r as usize] = at;
        }
        (values, pick)
    }

    /// What building the table did.
    #[must_use]
    pub fn stats(&self) -> CliqueStats {
        self.stats
    }

    /// Cliques in the table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cliques.len()
    }

    /// Whether the table holds no clique.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Literals over every clique.
    #[must_use]
    pub fn entries(&self) -> usize {
        self.cliques.members.len()
    }

    /// Literals the table is over: twice the model's columns.
    #[must_use]
    pub fn literals(&self) -> usize {
        self.lit_off.len() - 1
    }

    /// Clique `c`'s literals, ascending.
    #[must_use]
    pub fn clique(&self, c: usize) -> &[u32] {
        self.cliques.get(c)
    }

    /// The cliques literal `l` is in, ascending.
    #[must_use]
    pub fn cliques_of(&self, l: u32) -> &[u32] {
        &self.lit_cliques[self.lit_off[l as usize] as usize..self.lit_off[l as usize + 1] as usize]
    }

    /// Whether literals `u` and `v` conflict: some clique holds both representatives. Two
    /// literals of one class never do.
    #[must_use]
    pub fn adjacent(&self, u: u32, v: u32) -> bool {
        let (u, v) = (self.representative(u), self.representative(v));
        if u == v {
            return false;
        }
        let (a, b) = if self.cliques_of(u).len() <= self.cliques_of(v).len() {
            (u, v)
        } else {
            (v, u)
        };
        self.cliques_of(a)
            .iter()
            .any(|&c| self.clique(c as usize).binary_search(&b).is_ok())
    }
}

/// The cliques of `lp`'s row sides (module docs), at most `cap` entries.
fn row_cliques(lp: &Model, cap: usize) -> Flat {
    let n = lp.num_cols();
    let binary: Vec<bool> = (0..n).map(|j| is_binary(lp, j)).collect();
    let rows = RowView::new(lp);
    let mut out = Flat::new();
    // One side's binaries as (literal, weight), and one clique being assembled.
    let mut side: Vec<(u32, f64)> = Vec::new();
    let mut clique: Vec<u32> = Vec::new();
    for i in 0..rows.len() {
        let (cols, vals) = rows.row(i);
        if cols.iter().filter(|&&j| binary[j]).take(2).count() < 2 {
            continue;
        }
        // Least activity of `a·x` and of `−a·x` over the bounds, and the magnitude of their terms.
        let (mut least, mut least_neg, mut mag, mut mag_neg) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&j, &a) in cols.iter().zip(vals) {
            if a == 0.0 {
                continue;
            }
            let (p, q) = (a * lp.col_lower[j], a * lp.col_upper[j]);
            least += p.min(q);
            least_neg -= p.max(q);
            mag += p.min(q).abs();
            mag_neg += p.max(q).abs();
        }
        for (b, l, m, sign) in [
            (lp.row_upper[i], least, mag, 1.0),
            (-lp.row_lower[i], least_neg, mag_neg, -1.0),
        ] {
            if !b.is_finite() || !l.is_finite() {
                continue;
            }
            // Two literals conflict when their weights exceed `t`.
            let t = b - l + MARGIN * b.abs().max(1.0) + ROUNDING * m;
            side.clear();
            for (&j, &a) in cols.iter().zip(vals) {
                let a = sign * a;
                if binary[j] && a != 0.0 {
                    side.push((literal(j, a > 0.0), a.abs()));
                }
            }
            if !side_cliques(&mut side, t, cap, &mut out, &mut clique) {
                return out;
            }
        }
    }
    out
}

/// Append the cliques of one side to `out` (module docs): `side` holds its binaries as (literal,
/// weight) and is sorted here, and two literals conflict when their weights exceed `t`. `false`
/// when `out` reached `cap` entries.
fn side_cliques(
    side: &mut [(u32, f64)],
    t: f64,
    cap: usize,
    out: &mut Flat,
    clique: &mut Vec<u32>,
) -> bool {
    if side.len() < 2 {
        return true;
    }
    side.sort_unstable_by(|p, q| q.1.total_cmp(&p.1).then(p.0.cmp(&q.0)));
    if side[0].1 + side[1].1 <= t {
        return true; // no pair conflicts
    }
    // The heaviest literals: every pair among them conflicts while each adjacent pair does, since
    // the list is sorted.
    let mut k = 2;
    while k < side.len() && side[k - 1].1 + side[k].1 > t {
        k += 1;
    }
    if out.members.len() + k > cap {
        return false;
    }
    clique.clear();
    clique.extend(side[..k].iter().map(|e| e.0));
    out.push(clique);
    // Each lighter literal with the prefix of heavier ones it conflicts with. No two lighter
    // literals conflict: their weights sum to at most `w_{k−1} + w_k ≤ t`.
    for e in &side[k..] {
        let p = side[..k].partition_point(|h| h.1 + e.1 > t);
        if p == 0 {
            break; // lighter literals conflict with nothing either
        }
        if out.members.len() + p + 1 > cap {
            return false;
        }
        clique.clear();
        clique.extend(side[..p].iter().map(|h| h.0));
        clique.push(e.0);
        out.push(clique);
    }
    true
}

/// The cliques that pairs of `lp`'s row sides whose parts over the columns that are not binaries
/// cancel give (module docs), merged with the rows' own cliques: each clique of the merged table
/// that holds a pair's conflict, a list of literals over class representatives.
#[must_use]
pub fn paired_cliques(lp: &Model) -> Vec<Vec<u32>> {
    let cap = ((ENTRY_SHARE * lp.nnz() as f64) as usize)
        .max(ENTRY_FLOOR)
        .min(u32::MAX as usize - 1);
    let mut out = Flat::new();
    paired_row_cliques(lp, cap, &mut out);
    // The pairs' conflicts as edges, merged with the rows' own cliques: one merged clique holding
    // an edge is a stronger row than the edge, and many edges share one.
    let mut edges: Vec<(u32, u32)> = Vec::new();
    for c in 0..out.len() {
        let members = out.get(c);
        if members.len() > PAIR_PARTNERS {
            continue; // a long summed side: its pairs would outnumber the rows they come from
        }
        for (k, &u) in members.iter().enumerate() {
            for &v in &members[k + 1..] {
                edges.push((u, v));
            }
        }
    }
    if edges.is_empty() {
        return Vec::new();
    }
    let table = CliqueTable::with_conflicts(lp, true, &edges);
    let mut kept = vec![false; table.len()];
    for &(u, v) in &edges {
        let (ru, rv) = (table.representative(u), table.representative(v));
        if ru == rv {
            continue;
        }
        if let Some(&c) = table
            .cliques_of(ru)
            .iter()
            .find(|&&c| table.clique(c as usize).binary_search(&rv).is_ok())
        {
            kept[c as usize] = true;
        }
    }
    (0..table.len())
        .filter(|&c| kept[c])
        .map(|c| table.clique(c).to_vec())
        .collect()
}

/// `lp` with one row appended per clique: `Σ_{x_j ∈ C} x_j − Σ_{x̄_k ∈ C} x_k ≤ 1 − |{x̄_k ∈ C}|`.
/// Every clique holds at every integer-feasible point of `lp`, so the rows cut off none, and a
/// solution of the result is a solution of `lp` over the same columns.
#[must_use]
pub fn with_clique_rows(lp: &Model, cliques: &[Vec<u32>]) -> Model {
    let n = lp.num_cols();
    let m = lp.num_rows();
    let mut per_col: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (t, c) in cliques.iter().enumerate() {
        for &l in c {
            per_col[column(l)].push((m + t, if is_positive(l) { 1.0 } else { -1.0 }));
        }
    }
    let extra: usize = cliques.iter().map(Vec::len).sum();
    let mut out = lp.clone();
    out.col_ptr = vec![0; n + 1];
    out.row_idx = Vec::with_capacity(lp.row_idx.len() + extra);
    out.val = Vec::with_capacity(lp.val.len() + extra);
    for (j, more) in per_col.iter().enumerate() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            out.row_idx.push(lp.row_idx[k]);
            out.val.push(lp.val[k]);
        }
        for &(i, v) in more {
            out.row_idx.push(i);
            out.val.push(v);
        }
        out.col_ptr[j + 1] = out.row_idx.len();
    }
    for (t, c) in cliques.iter().enumerate() {
        let negatives = c.iter().filter(|&&l| !is_positive(l)).count();
        out.row_lower.push(f64::NEG_INFINITY);
        out.row_upper.push(1.0 - negatives as f64);
        if !lp.row_names.is_empty() {
            out.row_names.push(format!("paired_clique_{t}"));
        }
    }
    out
}

/// One row side read as `Σ a·x ≤ b`, split for pairing ([`paired_row_cliques`]).
struct PairSide {
    /// Its binaries' terms, by column ascending, scaled by `1/s`.
    binaries: Vec<(usize, f64)>,
    /// `b/s`.
    rhs: f64,
    /// The magnitude of its scaled terms over the bounds, for the rounding allowance.
    mag: f64,
}

/// Append to `out` the cliques of every pair of row sides whose parts over the columns that are
/// not binaries cancel (module docs), within `cap` entries.
fn paired_row_cliques(lp: &Model, cap: usize, out: &mut Flat) {
    use std::collections::HashMap;
    let n = lp.num_cols();
    let binary: Vec<bool> = (0..n).map(|j| is_binary(lp, j)).collect();
    let rows = RowView::new(lp);
    let mut sides: Vec<PairSide> = Vec::new();
    // A scaled part over the other columns, as (column, coefficient bits), and its sides.
    let mut by_part: HashMap<Vec<(u32, u64)>, Vec<u32>> = HashMap::new();
    let mut other: Vec<(usize, f64)> = Vec::new();
    let mut side: Vec<(u32, f64)> = Vec::new();
    let mut clique: Vec<u32> = Vec::new();
    let mut summed: Vec<(usize, f64)> = Vec::new();
    for i in 0..rows.len() {
        let (cols, vals) = rows.row(i);
        if !cols.iter().any(|&j| binary[j]) || cols.iter().all(|&j| binary[j]) {
            continue;
        }
        for (b, sign) in [(lp.row_upper[i], 1.0), (-lp.row_lower[i], -1.0)] {
            if !b.is_finite() {
                continue;
            }
            other.clear();
            for (&j, &a) in cols.iter().zip(vals) {
                if !binary[j] && a != 0.0 {
                    other.push((j, sign * a));
                }
            }
            if other.len() < 2 {
                // A part over one column is a pair of bounds on it: fixing one side's binary
                // moves that bound, and propagation then finds the conflict with the other side.
                continue;
            }
            other.sort_unstable_by_key(|e| e.0);
            let s = other[0].1.abs();
            let key = |neg: bool| -> Vec<(u32, u64)> {
                other
                    .iter()
                    .map(|&(j, a)| {
                        let v = if neg { -a / s } else { a / s };
                        // `0.0` and `-0.0` hash apart; neither occurs, since zeros are left out.
                        (j as u32, v.to_bits())
                    })
                    .collect()
            };
            let mut binaries: Vec<(usize, f64)> = cols
                .iter()
                .zip(vals)
                .filter(|&(&j, &a)| binary[j] && a != 0.0)
                .map(|(&j, &a)| (j, sign * a / s))
                .collect();
            binaries.sort_unstable_by_key(|e| e.0);
            let mag = cols
                .iter()
                .zip(vals)
                .map(|(&j, &a)| {
                    (a / s * lp.col_lower[j])
                        .abs()
                        .max((a / s * lp.col_upper[j]).abs())
                })
                .sum::<f64>();
            let this = PairSide {
                binaries,
                rhs: b / s,
                mag,
            };
            if let Some(partners) = by_part.get(&key(true)) {
                for &p in partners {
                    let q = &sides[p as usize];
                    // The sum, over binaries alone: merge the two sorted term lists.
                    summed.clear();
                    let (mut x, mut y) = (0, 0);
                    while x < this.binaries.len() || y < q.binaries.len() {
                        let take_x = y == q.binaries.len()
                            || (x < this.binaries.len() && this.binaries[x].0 <= q.binaries[y].0);
                        let take_y = x == this.binaries.len()
                            || (y < q.binaries.len() && q.binaries[y].0 <= this.binaries[x].0);
                        let mut term = (usize::MAX, 0.0);
                        if take_x {
                            term = (this.binaries[x].0, this.binaries[x].1);
                            x += 1;
                        }
                        if take_y {
                            term = (q.binaries[y].0, term.1 + q.binaries[y].1);
                            y += 1;
                        }
                        if term.1 != 0.0 {
                            summed.push(term);
                        }
                    }
                    let rhs = this.rhs + q.rhs;
                    let least: f64 = summed.iter().map(|&(_, a)| a.min(0.0)).sum();
                    let t =
                        rhs - least + MARGIN * rhs.abs().max(1.0) + ROUNDING * (this.mag + q.mag);
                    side.clear();
                    side.extend(summed.iter().map(|&(j, a)| (literal(j, a > 0.0), a.abs())));
                    if !side_cliques(&mut side, t, cap, out, &mut clique) {
                        return;
                    }
                }
            }
            let at = sides.len() as u32;
            sides.push(this);
            let mine = by_part.entry(key(false)).or_default();
            if mine.len() < PAIR_PARTNERS {
                mine.push(at);
            }
        }
    }
}

/// The class representative of every literal, from the pairs of literals the cliques `raw` prove
/// complementary (module docs), within `budget` clique entries visited; `None` when no pair was
/// found, or when a literal fell into its complement's class.
fn equivalences(raw: &Flat, literals: usize, budget: u64) -> Option<Vec<u32>> {
    let (off, idx) = raw.index(literals);
    let cliques_of = |l: u32| &idx[off[l as usize] as usize..off[l as usize + 1] as usize];
    let mut parent: Vec<u32> = (0..literals as u32).collect();
    fn find(parent: &mut [u32], mut l: u32) -> u32 {
        while parent[l as usize] != l {
            let up = parent[parent[l as usize] as usize];
            parent[l as usize] = up;
            l = up;
        }
        l
    }
    let union = |parent: &mut [u32], a: u32, b: u32| {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra != rb {
            parent[ra.max(rb) as usize] = ra.min(rb);
        }
    };
    let mut mark = vec![u32::MAX; literals];
    let (mut work, mut found) = (0u64, false);
    for u in 0..literals as u32 {
        if work >= budget {
            break;
        }
        if cliques_of(u).is_empty() || cliques_of(u ^ 1).is_empty() {
            continue;
        }
        // The complement's neighbours, marked with `u`.
        for &c in cliques_of(u ^ 1) {
            let members = raw.get(c as usize);
            work += members.len() as u64;
            for &w in members {
                mark[w as usize] = u;
            }
        }
        for &c in cliques_of(u) {
            let members = raw.get(c as usize);
            work += members.len() as u64;
            for &v in members {
                // {u, v} and {ū, v̄} are both edges: v is ū.
                if v > u && mark[(v ^ 1) as usize] == u {
                    union(&mut parent, u ^ 1, v);
                    union(&mut parent, u, v ^ 1);
                    found = true;
                }
            }
        }
    }
    if !found {
        return None;
    }
    let roots: Vec<u32> = (0..literals as u32).map(|l| find(&mut parent, l)).collect();
    if (0..literals).step_by(2).any(|l| roots[l] == roots[l + 1]) {
        return None; // a literal equal to its complement: no integer point
    }
    // The union keeps each class's smallest literal as its root.
    Some(roots)
}

/// The cliques `raw` rewritten over the representatives `rep`: each clique's members mapped,
/// duplicates and any representative together with its complement dropped, and kept when two
/// or more members remain.
fn over_representatives(raw: &Flat, rep: &[u32]) -> Flat {
    let mut out = Flat::new();
    let mut members: Vec<u32> = Vec::new();
    for c in 0..raw.len() {
        members.clear();
        members.extend(raw.get(c).iter().map(|&l| rep[l as usize]));
        members.sort_unstable();
        members.dedup();
        // r and r̄ sit next to each other once sorted: drop both.
        let mut k = 0;
        let mut i = 0;
        while i < members.len() {
            if i + 1 < members.len() && members[i] ^ 1 == members[i + 1] {
                i += 2;
                continue;
            }
            members[k] = members[i];
            k += 1;
            i += 1;
        }
        members.truncate(k);
        if members.len() >= 2 {
            out.push(&mut members);
        }
    }
    out
}

/// Seed states during merging.
const PENDING: u8 = 0;
const DONE: u8 = 1;
const DOMINATED: u8 = 2;

/// Merge the row cliques `rows` over `literals` literals within `budget` entries visited
/// (module docs); `stats` takes the counts.
fn merged(rows: &Flat, literals: usize, budget: u64, stats: &mut CliqueStats) -> Flat {
    let nc = rows.len();
    let (lit_off, lit_cliques) = rows.index(literals);
    let cliques_of =
        |l: u32| &lit_cliques[lit_off[l as usize] as usize..lit_off[l as usize + 1] as usize];
    // A literal's neighbourhood scan cost: the entries of its cliques.
    let degree: Vec<u64> = (0..literals as u32)
        .map(|l| {
            cliques_of(l)
                .iter()
                .map(|&c| rows.get(c as usize).len() as u64)
                .sum()
        })
        .collect();
    // The largest first: they dominate the most.
    let mut order: Vec<u32> = (0..nc as u32).collect();
    order.sort_by(|&a, &b| {
        rows.get(b as usize)
            .len()
            .cmp(&rows.get(a as usize).len())
            .then(a.cmp(&b))
    });
    let mut state = vec![PENDING; nc];
    let mut mark = vec![0u32; literals];
    let mut stamp = 0u32;
    let mut work = 0u64;
    let mut out = Flat::new();
    let mut cur: Vec<u32> = Vec::new();
    let mut cand: Vec<u32> = Vec::new();
    let mut by_degree: Vec<u32> = Vec::new();

    // Mark the neighbours of `u` with a fresh stamp; returns the stamp.
    let scan = |u: u32, mark: &mut [u32], stamp: &mut u32, work: &mut u64| -> u32 {
        *stamp += 1;
        for &c in cliques_of(u) {
            let members = rows.get(c as usize);
            *work += members.len() as u64;
            for &l in members {
                mark[l as usize] = *stamp;
            }
        }
        *stamp
    };

    for (at, &seed) in order.iter().enumerate() {
        let seed = seed as usize;
        if state[seed] != PENDING {
            continue;
        }
        if work >= budget {
            // Out of budget: the row cliques not yet reached stay as the rows gave them.
            stats.budget_spent = true;
            for &rest in &order[at..] {
                if state[rest as usize] == PENDING {
                    cur.clear();
                    cur.extend_from_slice(rows.get(rest as usize));
                    out.push(&mut cur);
                }
            }
            break;
        }
        state[seed] = DONE;
        cur.clear();
        cur.extend_from_slice(rows.get(seed));
        // Members by neighbourhood size: the smallest gives the candidates, and intersecting
        // with the next-smallest first empties the list soonest.
        by_degree.clear();
        by_degree.extend_from_slice(&cur);
        by_degree.sort_by_key(|&l| (degree[l as usize], l));
        // Candidates: the first member's neighbours, outside the clique and its complements.
        stamp += 1;
        for &m in &cur {
            mark[m as usize] = stamp;
            mark[(m ^ 1) as usize] = stamp;
        }
        let excluded = stamp;
        cand.clear();
        for &c in cliques_of(by_degree[0]) {
            let members = rows.get(c as usize);
            work += members.len() as u64;
            for &l in members {
                if mark[l as usize] != excluded {
                    mark[l as usize] = excluded;
                    cand.push(l);
                }
            }
        }
        // Adjacent to every other member as well.
        for &m in &by_degree[1..] {
            if cand.is_empty() {
                break;
            }
            let s = scan(m, &mut mark, &mut stamp, &mut work);
            cand.retain(|&l| mark[l as usize] == s);
        }
        // Extend greedily, the candidate in the most row cliques first.
        let size = cur.len();
        while !cand.is_empty() {
            let (bi, &best) = cand
                .iter()
                .enumerate()
                .max_by(|a, b| {
                    let (da, db) = (cliques_of(*a.1).len(), cliques_of(*b.1).len());
                    da.cmp(&db).then(b.1.cmp(a.1))
                })
                .expect("non-empty");
            cand.swap_remove(bi);
            cur.push(best);
            let s = scan(best, &mut mark, &mut stamp, &mut work);
            cand.retain(|&l| mark[l as usize] == s);
        }
        if cur.len() > size {
            stats.extended += 1;
        }
        // Row cliques inside this one are dominated: each is checked once, from its first
        // literal.
        stamp += 1;
        for &m in &cur {
            mark[m as usize] = stamp;
        }
        for &m in &cur {
            for &c in cliques_of(m) {
                let c = c as usize;
                if state[c] != PENDING {
                    continue;
                }
                let members = rows.get(c);
                if members[0] != m || members.len() > cur.len() {
                    continue;
                }
                work += members.len() as u64;
                if members.iter().all(|&l| mark[l as usize] == stamp) {
                    state[c] = DOMINATED;
                    stats.dominated += 1;
                }
            }
        }
        out.push(&mut cur);
    }
    out
}

/// What clique strengthening did to a model ([`strengthen`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Strengthened {
    /// Set-packing rows rewritten as the larger clique of the table that holds them.
    pub rows_extended: usize,
    /// Set-packing rows dropped (made free) because a written clique or a set-partitioning row
    /// already implies them.
    pub rows_dropped: usize,
    /// Binaries fixed because a set-partitioning row's clique extends past the row: with exactly
    /// one of the row's literals at 1, every other literal of the clique is 0.
    pub fixed: usize,
}

/// A row that reads, at every integer point, as `Σ ℓ ≤ 1` over binary literals `literals` (each its
/// column at 1, or its complement), and whether its other side also makes it `Σ ℓ ≥ 1`
/// (set partitioning). `None` for any other row: a non-binary column, unequal coefficient
/// magnitudes, or sides that allow two literals at 1 or none at all.
fn packing_row(
    lp: &Model,
    cols: &[usize],
    vals: &[f64],
    (row_lo, row_hi): (f64, f64),
) -> Option<(Vec<u32>, bool)> {
    let terms: Vec<(usize, f64)> = cols
        .iter()
        .zip(vals)
        .filter(|&(_, &a)| a != 0.0)
        .map(|(&j, &a)| (j, a))
        .collect();
    if terms.len() < 2 || terms.iter().any(|&(j, _)| !is_binary(lp, j)) {
        return None;
    }
    let mag = terms[0].1.abs();
    if terms
        .iter()
        .any(|&(_, a)| (a.abs() - mag).abs() > ROUNDING * mag.max(1.0))
    {
        return None;
    }
    // In each sign, `sign·a·x = L + mag·Σ ℓ` with ℓ the column for a positive term and its
    // complement for a negative one, and `L` the sum of the negative terms.
    for sign in [1.0, -1.0] {
        let least: f64 = terms.iter().map(|&(_, a)| (sign * a).min(0.0)).sum();
        let (pack, cover) = if sign > 0.0 {
            (row_hi, row_lo)
        } else {
            (-row_lo, -row_hi)
        };
        if !pack.is_finite() {
            continue;
        }
        let su = (pack - least) / mag;
        if !(1.0 - MARGIN..2.0 - MARGIN).contains(&su) {
            continue;
        }
        let mut literals: Vec<u32> = terms
            .iter()
            .map(|&(j, a)| literal(j, sign * a > 0.0))
            .collect();
        literals.sort_unstable();
        let partition = cover.is_finite() && {
            let sl = (cover - least) / mag;
            sl > MARGIN && sl <= 1.0 + MARGIN
        };
        return Some((literals, partition));
    }
    None
}

/// A rewritten row: its columns, coefficients and sides.
type NewRow = (Vec<usize>, Vec<f64>, f64, f64);

/// **Clique strengthening** (Brito & Santos 2021, after Atamtürk, Nemhauser & Savelsbergh 2000):
/// each set-packing row of `lp` whose literals the merged table `table` holds in a larger clique
/// is rewritten as that clique; a set-packing row that a written clique or a set-partitioning row
/// already implies is dropped (its sides made free, so every row keeps its index); and where a
/// set-partitioning row's clique reaches past the row, the literals past it are fixed to 0. Only
/// rows whose literals are their own class representatives are touched, so every written or kept
/// row implies the dropped ones in the LP relaxation too, not only at integer points. Every
/// integer-feasible point of `lp` is one of the result. `None` when nothing changes.
#[must_use]
pub fn strengthen(lp: &Model, table: &CliqueTable) -> Option<(Model, Strengthened)> {
    let rows = RowView::new(lp);
    let mut new_rows: Vec<Option<NewRow>> = vec![None; rows.len()];
    let mut written: Vec<bool> = vec![false; table.len()];
    let mut out = Strengthened::default();
    let mut lower = lp.col_lower.clone();
    let mut upper = lp.col_upper.clone();
    // Partitioning rows first, so the packing rows they imply are dropped rather than written.
    let mut order: Vec<(usize, Vec<u32>, bool)> = Vec::new();
    for i in 0..rows.len() {
        let (cols, vals) = rows.row(i);
        if let Some((literals, partition)) =
            packing_row(lp, cols, vals, (lp.row_lower[i], lp.row_upper[i]))
            && literals.iter().all(|&l| table.representative(l) == l)
        {
            order.push((i, literals, partition));
        }
    }
    order.sort_by_key(|e| !e.2);
    for (i, literals, partition) in order {
        // The largest clique of the table that holds every literal of the row.
        let probe = *literals
            .iter()
            .min_by_key(|&&l| table.cliques_of(l).len())
            .expect("a packing row has two literals");
        let Some(c) = table
            .cliques_of(probe)
            .iter()
            .map(|&c| c as usize)
            .filter(|&c| {
                let k = table.clique(c);
                literals.iter().all(|l| k.binary_search(l).is_ok())
            })
            .max_by_key(|&c| table.clique(c).len())
        else {
            continue;
        };
        let clique = table.clique(c);
        if partition {
            for &l in clique {
                if literals.binary_search(&l).is_ok() {
                    continue;
                }
                let j = column(l);
                let (lo, hi) = if is_positive(l) {
                    (0.0, 0.0)
                } else {
                    (1.0, 1.0)
                };
                if lower[j] <= lo && upper[j] >= hi && (lower[j] != lo || upper[j] != hi) {
                    lower[j] = lower[j].max(lo);
                    upper[j] = upper[j].min(hi);
                    out.fixed += 1;
                }
            }
            written[c] = true;
            continue;
        }
        if written[c] {
            new_rows[i] = Some((Vec::new(), Vec::new(), f64::NEG_INFINITY, f64::INFINITY));
            out.rows_dropped += 1;
            continue;
        }
        written[c] = true;
        if clique.len() > literals.len() {
            let mut cols = Vec::with_capacity(clique.len());
            let mut vals = Vec::with_capacity(clique.len());
            let mut negated = 0.0;
            for &l in clique {
                cols.push(column(l));
                if is_positive(l) {
                    vals.push(1.0);
                } else {
                    vals.push(-1.0);
                    negated += 1.0;
                }
            }
            new_rows[i] = Some((cols, vals, f64::NEG_INFINITY, 1.0 - negated));
            out.rows_extended += 1;
        }
    }
    if out == Strengthened::default() {
        return None;
    }
    let n = lp.num_cols();
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(lp.nnz());
    let mut row_lower = lp.row_lower.clone();
    let mut row_upper = lp.row_upper.clone();
    for i in 0..rows.len() {
        match &new_rows[i] {
            Some((cols, vals, lo, hi)) => {
                if cols.is_empty() {
                    // A dropped row keeps its coefficients and loses its sides.
                    let (c0, v0) = rows.row(i);
                    triplets.extend(c0.iter().zip(v0).map(|(&j, &v)| (j, i, v)));
                } else {
                    triplets.extend(cols.iter().zip(vals).map(|(&j, &v)| (j, i, v)));
                }
                row_lower[i] = *lo;
                row_upper[i] = *hi;
            }
            None => {
                let (c0, v0) = rows.row(i);
                triplets.extend(c0.iter().zip(v0).map(|(&j, &v)| (j, i, v)));
            }
        }
    }
    triplets.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut col_ptr = vec![0usize; n + 1];
    for &(j, _, _) in &triplets {
        col_ptr[j + 1] += 1;
    }
    for j in 0..n {
        col_ptr[j + 1] += col_ptr[j];
    }
    let mut model = lp.clone();
    model.col_ptr = col_ptr;
    model.row_idx = triplets.iter().map(|t| t.1).collect();
    model.val = triplets.iter().map(|t| t.2).collect();
    model.row_lower = row_lower;
    model.row_upper = row_upper;
    model.col_lower = lower;
    model.col_upper = upper;
    Some((model, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// A row for [`binaries`]: its `(column, coefficient)` terms, then its lower and upper side.
    type RowSpec<'a> = (&'a [(usize, f64)], f64, f64);

    fn binaries(n: usize, rows: &[RowSpec<'_>]) -> Model {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        for (k, (terms, lo, hi)) in rows.iter().enumerate() {
            let t: Vec<_> = terms.iter().map(|&(j, a)| (v[j], a)).collect();
            b.add_constraint(format!("r{k}"), &t, *lo, *hi);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        lp
    }

    const INF: f64 = f64::INFINITY;

    fn pos(j: usize) -> u32 {
        literal(j, true)
    }

    fn neg(j: usize) -> u32 {
        literal(j, false)
    }

    /// A row's sorted `(column, coefficient)` terms and its sides.
    type Row = (Vec<(usize, f64)>, f64, f64);

    /// The rows of `lp` after [`strengthen`], each as its sorted `(column, coefficient)` terms and
    /// its sides.
    fn rows_of(lp: &Model) -> Vec<Row> {
        let view = RowView::new(lp);
        (0..view.len())
            .map(|i| {
                let (c, v) = view.row(i);
                let mut t: Vec<(usize, f64)> = c.iter().copied().zip(v.iter().copied()).collect();
                t.sort_by_key(|e| e.0);
                (t, lp.row_lower[i], lp.row_upper[i])
            })
            .collect()
    }

    /// Clique strengthening rewrites the triangle's first row as `x0 + x1 + x2 ≤ 1` and drops
    /// the two rows it implies, keeping every row index.
    #[test]
    fn strengthening_writes_the_triangle_and_drops_the_rows_it_implies() {
        let lp = binaries(
            3,
            &[
                (&[(0, 1.0), (1, 1.0)], -INF, 1.0),
                (&[(0, 1.0), (2, 1.0)], -INF, 1.0),
                (&[(1, 1.0), (2, 1.0)], -INF, 1.0),
            ],
        );
        let table = CliqueTable::new(&lp);
        let (out, done) = strengthen(&lp, &table).expect("the triangle strengthens");
        assert_eq!(
            done,
            Strengthened {
                rows_extended: 1,
                rows_dropped: 2,
                fixed: 0
            }
        );
        let rows = rows_of(&out);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], (vec![(0, 1.0), (1, 1.0), (2, 1.0)], -INF, 1.0));
        for row in &rows[1..] {
            assert!(
                row.1 == -INF && row.2 == INF,
                "a dropped row is free: {row:?}"
            );
        }
    }

    /// A set-partitioning row whose clique reaches past it fixes the literals past it to 0, and
    /// the packing rows the clique then holds are dropped: `x0 + x1 + x2 = 1` with `x0 + x3 ≤ 1`,
    /// `x1 + x3 ≤ 1` and `x2 + x3 ≤ 1` fixes `x3 = 0`. A row whose coefficients differ is left
    /// alone. (A two-literal partition is an equivalence the table substitutes, never a row
    /// this reads.)
    #[test]
    fn a_partitioning_row_fixes_what_its_clique_reaches_past_it() {
        let lp = binaries(
            6,
            &[
                (&[(0, 1.0), (1, 1.0), (2, 1.0)], 1.0, 1.0),
                (&[(0, 1.0), (3, 1.0)], -INF, 1.0),
                (&[(1, 1.0), (3, 1.0)], -INF, 1.0),
                (&[(2, 1.0), (3, 1.0)], -INF, 1.0),
                (&[(4, 2.0), (5, 3.0)], -INF, 6.0),
            ],
        );
        let table = CliqueTable::new(&lp);
        let (out, done) = strengthen(&lp, &table).expect("the partition strengthens");
        assert_eq!(
            done,
            Strengthened {
                rows_extended: 0,
                rows_dropped: 3,
                fixed: 1
            }
        );
        assert_eq!((out.col_lower[3], out.col_upper[3]), (0.0, 0.0));
        let rows = rows_of(&out);
        assert_eq!(rows[0], (vec![(0, 1.0), (1, 1.0), (2, 1.0)], 1.0, 1.0));
        assert_eq!(rows[4], (vec![(4, 2.0), (5, 3.0)], -INF, 6.0));
    }

    /// A packing row written on its lower side, `−x0 − x1 ≥ −1`, is read as `x0 + x1 ≤ 1`, and
    /// rows over a complemented literal (`x0 − x3 ≤ 0` is the clique `{x0, x̄3}`) are rewritten
    /// with the complement's sign. Either way the result has exactly the original's integer
    /// points.
    #[test]
    fn strengthening_reads_both_sides_and_complements() {
        let lp = binaries(
            3,
            &[
                (&[(0, -1.0), (1, -1.0)], -1.0, INF),
                (&[(0, 1.0), (2, 1.0)], -INF, 1.0),
                (&[(1, 1.0), (2, 1.0)], -INF, 1.0),
            ],
        );
        let table = CliqueTable::new(&lp);
        let (out, done) = strengthen(&lp, &table).expect("strengthens");
        assert_eq!(done.rows_extended + done.rows_dropped, 3);
        // Every integer point of the original satisfies the result and the other way round.
        for bits in 0..8u32 {
            let x: Vec<f64> = (0..3).map(|j| f64::from((bits >> j) & 1)).collect();
            let feasible = |m: &Model| {
                rows_of(m).iter().all(|(t, lo, hi)| {
                    let a: f64 = t.iter().map(|&(j, c)| c * x[j]).sum();
                    a >= lo - 1e-9 && a <= hi + 1e-9
                })
            };
            assert_eq!(feasible(&lp), feasible(&out), "point {x:?}");
        }
        let lp = binaries(
            4,
            &[
                (&[(0, 1.0), (3, -1.0)], -INF, 0.0),
                (&[(0, 1.0), (1, 1.0)], -INF, 1.0),
                (&[(1, 1.0), (3, -1.0)], -INF, 0.0),
            ],
        );
        let table = CliqueTable::new(&lp);
        if let Some((out, _)) = strengthen(&lp, &table) {
            for bits in 0..16u32 {
                let x: Vec<f64> = (0..4).map(|j| f64::from((bits >> j) & 1)).collect();
                let feasible = |m: &Model| {
                    rows_of(m).iter().all(|(t, lo, hi)| {
                        let a: f64 = t.iter().map(|&(j, c)| c * x[j]).sum();
                        a >= lo - 1e-9 && a <= hi + 1e-9
                    }) && (0..4).all(|j| x[j] >= m.col_lower[j] && x[j] <= m.col_upper[j])
                };
                assert_eq!(feasible(&lp), feasible(&out), "point {x:?}");
            }
        }
    }

    /// Binaries `x0, x1` and continuous `u, v ∈ [0, 38]` (columns 2 and 3), with `rows` over them.
    fn ordering(rows: &[RowSpec<'_>]) -> Model {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..4)
            .map(|j| b.add_var(format!("c{j}"), 0.0, 0.0, if j < 2 { 1.0 } else { 38.0 }))
            .collect();
        for (k, (terms, lo, hi)) in rows.iter().enumerate() {
            let t: Vec<_> = terms.iter().map(|&(j, a)| (v[j], a)).collect();
            b.add_constraint(format!("r{k}"), &t, *lo, *hi);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
            VarType::Continuous,
        ];
        lp
    }

    /// Two big-M rows that order `u` and `v` opposite ways, `−39·x0 − u + v ≥ −38` (`x0 = 1`
    /// forces `v ≥ u + 1`) and `−39·x1 + u − v ≥ −38` (`x1 = 1` forces `u ≥ v + 1`): neither row
    /// alone conflicts `x0` with `x1`, and their sum `39·x0 + 39·x1 ≤ 76` does.
    #[test]
    fn a_pair_of_big_m_rows_that_order_two_columns_opposite_ways_conflicts_its_binaries() {
        let lp = ordering(&[
            (&[(0, -39.0), (2, -1.0), (3, 1.0)], -38.0, INF),
            (&[(1, -39.0), (2, 1.0), (3, -1.0)], -38.0, INF),
        ]);
        assert!(CliqueTable::build(&lp, false).is_empty());
        assert_eq!(paired_cliques(&lp), vec![vec![pos(0), pos(1)]]);
        // Written into the model as a row, the table finds the clique among the rows' own.
        let with = with_clique_rows(&lp, &paired_cliques(&lp));
        assert_eq!(with.num_rows(), 3);
        let t = CliqueTable::build(&with, false);
        assert_eq!(t.len(), 1, "{t:?}");
        assert_eq!(t.clique(0), &[pos(0), pos(1)]);
    }

    /// A clique over a complement is written as its row: `{x0, x̄1}` reads `x0 − x1 ≤ 0`.
    #[test]
    fn a_clique_row_over_a_complement_moves_its_side() {
        let lp = binaries(2, &[]);
        let with = with_clique_rows(&lp, &[vec![pos(0), neg(1)]]);
        assert_eq!(
            (with.row_lower[0], with.row_upper[0]),
            (f64::NEG_INFINITY, 0.0)
        );
        let t = CliqueTable::build(&with, false);
        assert_eq!(t.clique(0), &[pos(0), neg(1)]);
    }

    /// A pair whose cancelling part is one column, `u − 39·x0 ≥ −38` (`x0 = 1` forces `u ≥ 1`) and
    /// `−u − 39·x1 ≥ −39` (`x1 = 1` forces `u ≤ 0`), is left to propagation, which finds it.
    #[test]
    fn a_pair_over_one_continuous_column_is_left_to_propagation() {
        let lp = ordering(&[
            (&[(0, -39.0), (2, 1.0)], -38.0, INF),
            (&[(1, -39.0), (2, -1.0)], -39.0, INF),
        ]);
        assert!(paired_cliques(&lp).is_empty());
    }

    /// The pair's conflict `{x0, x1}` merges with the rows `x0 + x2 ≤ 1` and `x1 + x2 ≤ 1` into one
    /// clique, which is the one row written: binaries `x0, x1, x2`, continuous `u, v`.
    #[test]
    fn a_pair_conflict_is_written_as_the_merged_clique_that_holds_it() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..3)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        let u = b.add_var("u", 0.0, 0.0, 38.0);
        let v = b.add_var("v", 0.0, 0.0, 38.0);
        b.add_constraint("o0", &[(x[0], -39.0), (u, -1.0), (v, 1.0)], -38.0, INF);
        b.add_constraint("o1", &[(x[1], -39.0), (u, 1.0), (v, -1.0)], -38.0, INF);
        b.add_constraint("p0", &[(x[0], 1.0), (x[2], 1.0)], -INF, 1.0);
        b.add_constraint("p1", &[(x[1], 1.0), (x[2], 1.0)], -INF, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
            VarType::Continuous,
        ];
        assert_eq!(paired_cliques(&lp), vec![vec![pos(0), pos(1), pos(2)]]);
    }

    /// A pair whose continuous parts cancel only up to scale pairs too: the second row is the
    /// first's mirror times 2. One whose parts do not cancel, or whose sum leaves room for both
    /// binaries, gives nothing.
    #[test]
    fn only_a_pair_whose_parts_cancel_and_whose_sum_is_tight_conflicts() {
        let scaled = ordering(&[
            (&[(0, -39.0), (2, -1.0), (3, 1.0)], -38.0, INF),
            (&[(1, -78.0), (2, 2.0), (3, -2.0)], -76.0, INF),
        ]);
        assert_eq!(paired_cliques(&scaled).len(), 1);
        let uncancelled = ordering(&[
            (&[(0, -39.0), (2, -1.0), (3, 1.0)], -38.0, INF),
            (&[(1, -39.0), (2, 1.0), (3, -2.0)], -38.0, INF),
        ]);
        assert!(paired_cliques(&uncancelled).is_empty());
        // With a right-hand side of 80 both binaries fit: the sum is 39·x0 + 39·x1 ≤ 160.
        let loose = ordering(&[
            (&[(0, -39.0), (2, -1.0), (3, 1.0)], -80.0, INF),
            (&[(1, -39.0), (2, 1.0), (3, -1.0)], -80.0, INF),
        ]);
        assert!(paired_cliques(&loose).is_empty());
    }

    /// The triangle `x0 + x1 ≤ 1`, `x0 + x2 ≤ 1`, `x1 + x2 ≤ 1` merges into one clique, and the
    /// three rows are dominated.
    #[test]
    fn three_pairs_merge_into_a_triangle() {
        let lp = binaries(
            3,
            &[
                (&[(0, 1.0), (1, 1.0)], -INF, 1.0),
                (&[(0, 1.0), (2, 1.0)], -INF, 1.0),
                (&[(1, 1.0), (2, 1.0)], -INF, 1.0),
            ],
        );
        let t = CliqueTable::new(&lp);
        assert_eq!(t.len(), 1, "{t:?}");
        assert_eq!(t.clique(0), &[pos(0), pos(1), pos(2)]);
        let s = t.stats();
        assert_eq!((s.row_cliques, s.extended, s.dominated), (3, 1, 2));
        let raw = CliqueTable::build(&lp, false);
        assert_eq!(raw.len(), 3);
    }

    /// The implications `x0 − x1 ≤ 0` and `x2 − x1 ≤ 0` give `{x0, x̄1}` and `{x2, x̄1}`; with
    /// `x0 + x2 ≤ 1` the three merge into `{x0, x̄1, x2}`.
    #[test]
    fn implications_merge_with_complements() {
        let lp = binaries(
            3,
            &[
                (&[(0, 1.0), (1, -1.0)], -INF, 0.0),
                (&[(2, 1.0), (1, -1.0)], -INF, 0.0),
                (&[(0, 1.0), (2, 1.0)], -INF, 1.0),
            ],
        );
        let t = CliqueTable::new(&lp);
        assert_eq!(t.len(), 1, "{t:?}");
        assert_eq!(t.clique(0), &[pos(0), neg(1), pos(2)]);
    }

    /// A knapsack side `5a + 4b + 3c + d ≤ 6`: the heaviest prefix `{a, b, c}` (4 + 3 > 6), and
    /// `d` with the prefix it conflicts with, `{a, d}` (5 + 1 > 6 is false: none). A `≥` side reads
    /// its complements: `2a + 2b + c ≥ 3` forbids `ā` with `b̄`.
    #[test]
    fn knapsack_sides_give_their_prefix_cliques() {
        let lp = binaries(
            4,
            &[
                (&[(0, 5.0), (1, 4.0), (2, 3.0), (3, 1.0)], -INF, 6.0),
                (&[(0, 2.0), (1, 2.0), (2, 1.0)], 3.0, INF),
            ],
        );
        let t = CliqueTable::build(&lp, false);
        assert!(t.adjacent(pos(0), pos(1)));
        assert!(t.adjacent(pos(1), pos(2)));
        assert!(t.adjacent(pos(0), pos(2)));
        assert!(!t.adjacent(pos(0), pos(3)));
        assert!(t.adjacent(neg(0), neg(1)));
        // 2a + 2b + c ≥ 3 with c at 0 needs both a and b: c̄ conflicts with ā and with b̄ (2 + 1 >
        // 5 − 3 = 2).
        assert!(t.adjacent(neg(0), neg(2)));
        assert!(t.adjacent(neg(1), neg(2)));
    }

    /// A conflict within the row's feasibility tolerance is not claimed: `x0 + x1 ≤ 2 − 1e-9`
    /// would forbid both at 1 only by less than the tolerance.
    #[test]
    fn a_conflict_within_the_tolerance_is_not_claimed() {
        let lp = binaries(2, &[(&[(0, 1.0), (1, 1.0)], -INF, 2.0 - 1e-9)]);
        assert!(CliqueTable::new(&lp).is_empty());
        let lp = binaries(2, &[(&[(0, 1.0), (1, 1.0)], -INF, 2.0 - 1e-3)]);
        assert_eq!(CliqueTable::new(&lp).len(), 1);
    }

    /// Tiny deterministic LCG.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }

        fn int(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % (hi - lo + 1) as u64) as i64
        }
    }

    /// A random model over `n` binaries and two continuous columns: set-packing rows, pairs,
    /// implications, knapsack sides of both directions, and rows with a continuous term.
    fn random_model(rng: &mut Lcg, n: usize, m: usize) -> Model {
        let mut b = ModelBuilder::new();
        let mut v: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        v.push(b.add_var("y0", 0.0, 0.0, 2.5));
        v.push(b.add_var("y1", 0.0, -1.0, 1.0));
        for i in 0..m {
            let pick = |rng: &mut Lcg, k: usize| -> Vec<usize> {
                let mut cols: Vec<usize> = Vec::new();
                while cols.len() < k.min(n) {
                    let j = rng.int(0, n as i64 - 1) as usize;
                    if !cols.contains(&j) {
                        cols.push(j);
                    }
                }
                cols
            };
            let (terms, lo, hi): (Vec<(usize, f64)>, f64, f64) = match rng.int(0, 5) {
                0 => {
                    let k = rng.int(2, 4) as usize;
                    let eq = rng.int(0, 2) == 0;
                    let t = pick(rng, k).into_iter().map(|j| (j, 1.0)).collect();
                    (t, if eq { 1.0 } else { -INF }, 1.0)
                }
                1 => {
                    let c = pick(rng, 2);
                    (vec![(c[0], 1.0), (c[1], 1.0)], -INF, 1.0)
                }
                2 => {
                    let c = pick(rng, 2);
                    (vec![(c[0], 1.0), (c[1], -1.0)], -INF, 0.0)
                }
                3 => {
                    let k = rng.int(2, 5) as usize;
                    let t: Vec<(usize, f64)> = pick(rng, k)
                        .into_iter()
                        .map(|j| (j, rng.int(-6, 6) as f64))
                        .filter(|e| e.1 != 0.0)
                        .collect();
                    let at: f64 = t.iter().map(|e| e.1.max(0.0)).sum();
                    (t, -INF, (at / 2.0).floor())
                }
                4 => {
                    let k = rng.int(2, 4) as usize;
                    let t: Vec<(usize, f64)> = pick(rng, k)
                        .into_iter()
                        .map(|j| (j, rng.int(1, 4) as f64))
                        .collect();
                    let at: f64 = t.iter().map(|e| e.1).sum();
                    (t, (at / 2.0).ceil(), INF)
                }
                _ => {
                    let c = pick(rng, 2);
                    let y = n + rng.int(0, 1) as usize;
                    (
                        vec![(c[0], 2.0), (c[1], 1.5), (y, 1.0)],
                        -INF,
                        rng.int(2, 3) as f64,
                    )
                }
            };
            let t: Vec<_> = terms.iter().map(|&(j, a)| (v[j], a)).collect();
            if t.len() >= 2 {
                b.add_constraint(format!("r{i}"), &t, lo, hi);
            }
        }
        let mut lp = b.build().unwrap();
        lp.col_type = (0..n + 2)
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

    /// Whether the binary assignment `bits` extends to a feasible point: the rows' activity range
    /// over the continuous columns' bounds meets each row's sides.
    fn extends(lp: &Model, n: usize, bits: u32) -> bool {
        let rows = RowView::new(lp);
        (0..rows.len()).all(|i| {
            let (cols, vals) = rows.row(i);
            let (mut lo, mut hi) = (0.0, 0.0);
            for (&j, &a) in cols.iter().zip(vals) {
                if j < n {
                    let v = f64::from((bits >> j) & 1);
                    lo += a * v;
                    hi += a * v;
                } else {
                    let (p, q) = (a * lp.col_lower[j], a * lp.col_upper[j]);
                    lo += p.min(q);
                    hi += p.max(q);
                }
            }
            hi >= lp.row_lower[i] - 1e-9 && lo <= lp.row_upper[i] + 1e-9
        })
    }

    /// Every clique of the merged table, and of the unmerged one, holds at every feasible point
    /// of random models, enumerated; and merging never loses a conflict the rows gave.
    #[test]
    fn every_clique_holds_at_every_feasible_point() {
        let mut rng = Lcg(0x5eed_c11c);
        let mut checked = 0usize;
        for _ in 0..200 {
            let n = rng.int(4, 9) as usize;
            let m = rng.int(3, 12) as usize;
            let lp = random_model(&mut rng, n, m);
            let points: Vec<u32> = (0..1u32 << n).filter(|&p| extends(&lp, n, p)).collect();
            let merged = CliqueTable::new(&lp);
            let raw = CliqueTable::build(&lp, false);
            for t in [&merged, &raw] {
                for c in 0..t.len() {
                    for &p in &points {
                        let ones = t
                            .clique(c)
                            .iter()
                            .filter(|&&l| {
                                let bit = (p >> column(l)) & 1 == 1;
                                bit == is_positive(l)
                            })
                            .count();
                        assert!(ones <= 1, "clique {:?} fails at {p:#b}", t.clique(c));
                        checked += 1;
                    }
                }
            }
            for u in 0..2 * n as u32 {
                for v in u + 1..2 * n as u32 {
                    if raw.adjacent(u, v) {
                        assert!(merged.adjacent(u, v), "merging lost {u}–{v}");
                    }
                }
            }
            // No literal is in a clique with its complement.
            for c in 0..merged.len() {
                let k = merged.clique(c);
                assert!(k.windows(2).all(|w| w[0] / 2 != w[1] / 2), "{k:?}");
            }
        }
        assert!(checked > 10_000, "{checked}");
    }

    /// Probing's conflicts hold too: every clique of a table built from the probed model's rows
    /// and probing's conflicts holds at every feasible point of the original model, and some of
    /// those conflicts are edges no row gives.
    #[test]
    fn probing_conflicts_hold_at_every_feasible_point() {
        use crate::mip::probing::{ProbeBudget, ProbeReport, probe_conflicts};
        use crate::mip::propagate::Tolerances;
        let tol = Tolerances {
            feas: 1e-6,
            int: 1e-6,
        };
        let mut rng = Lcg(0x009b_0be5);
        let (mut recorded, mut new_edges) = (0usize, 0usize);
        for _ in 0..300 {
            let n = rng.int(4, 9) as usize;
            let m = rng.int(3, 12) as usize;
            let lp = random_model(&mut rng, n, m);
            let mut report = ProbeReport::OFF;
            let mut conflicts = Vec::new();
            let Ok(probed) = probe_conflicts(
                &lp,
                tol,
                &ProbeBudget::default(),
                &mut report,
                &mut conflicts,
            ) else {
                continue; // infeasible: nothing to check
            };
            recorded += conflicts.len();
            let model = probed.unwrap_or_else(|| lp.clone());
            let points: Vec<u32> = (0..1u32 << n).filter(|&p| extends(&lp, n, p)).collect();
            let rows_only = CliqueTable::new(&model);
            let t = CliqueTable::with_conflicts(&model, true, &conflicts);
            for &(u, v) in &conflicts {
                // A conflict between two literals of one class makes that class 0, and one
                // between a class and its complement's says nothing: neither is an edge.
                let (ru, rv) = (t.representative(u), t.representative(v));
                if is_binary(&model, column(u))
                    && is_binary(&model, column(v))
                    && ru != rv
                    && ru != rv ^ 1
                {
                    assert!(t.adjacent(u, v), "conflict {u}–{v} missing");
                    new_edges += usize::from(!rows_only.adjacent(u, v));
                }
            }
            for c in 0..t.len() {
                for &p in &points {
                    let ones = t
                        .clique(c)
                        .iter()
                        .filter(|&&l| ((p >> column(l)) & 1 == 1) == is_positive(l))
                        .count();
                    assert!(ones <= 1, "clique {:?} fails at {p:#b}", t.clique(c));
                }
            }
        }
        assert!(recorded > 100, "{recorded}");
        assert!(new_edges > 0, "probing added no edge the rows lack");
    }

    /// A random binary model whose rows make equivalent literals: implications both ways,
    /// equations `x + y = 1`, pairs, covering pairs and short packing rows.
    fn equivalence_model(rng: &mut Lcg, n: usize, m: usize) -> Model {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..n)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        for i in 0..m {
            let (p, q) = loop {
                let p = rng.int(0, n as i64 - 1) as usize;
                let q = rng.int(0, n as i64 - 1) as usize;
                if p != q {
                    break (p, q);
                }
            };
            let (terms, lo, hi) = match rng.int(0, 4) {
                0 => (vec![(v[p], 1.0), (v[q], -1.0)], -INF, 0.0),
                1 => (vec![(v[p], 1.0), (v[q], 1.0)], 1.0, 1.0),
                2 => (vec![(v[p], 1.0), (v[q], 1.0)], -INF, 1.0),
                3 => (vec![(v[p], 1.0), (v[q], 1.0)], 1.0, INF),
                _ => {
                    let r = (0..n).find(|&r| r != p && r != q).unwrap_or(p);
                    (vec![(v[p], 1.0), (v[q], 1.0), (v[r], 1.0)], -INF, 1.0)
                }
            };
            b.add_constraint(format!("r{i}"), &terms, lo, hi);
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; n];
        lp
    }

    /// Every literal equals its representative at every feasible point, every clique over
    /// representatives holds there, and so does every cut the separator takes from them, on
    /// random models with equivalent literals.
    #[test]
    fn equivalent_literals_are_equal_at_every_feasible_point() {
        use crate::mip::cuts::clique::separate_clique;
        let mut rng = Lcg(0x00e9_1ace);
        let (mut equivalent, mut cuts_seen) = (0usize, 0usize);
        for _ in 0..300 {
            let n = rng.int(4, 9) as usize;
            let m = rng.int(3, 12) as usize;
            let lp = equivalence_model(&mut rng, n, m);
            let points: Vec<u32> = (0..1u32 << n).filter(|&p| extends(&lp, n, p)).collect();
            let t = CliqueTable::new(&lp);
            equivalent += t.stats().equivalent;
            let at = |p: u32, l: u32| ((p >> column(l)) & 1 == 1) == is_positive(l);
            for &p in &points {
                for l in 0..2 * n as u32 {
                    assert_eq!(at(p, l), at(p, t.representative(l)), "{l} at {p:#b}");
                }
                for c in 0..t.len() {
                    let ones = t.clique(c).iter().filter(|&&l| at(p, l)).count();
                    assert!(ones <= 1, "clique {:?} fails at {p:#b}", t.clique(c));
                }
            }
            for _ in 0..20 {
                let x: Vec<f64> = (0..n).map(|_| rng.int(0, 4) as f64 / 4.0).collect();
                for cut in separate_clique(&t, &x, 0.0, 50, None) {
                    cuts_seen += 1;
                    for &p in &points {
                        let xp: Vec<f64> = (0..n).map(|j| f64::from((p >> j) & 1)).collect();
                        assert!(
                            cut.activity(&xp) <= cut.rhs + 1e-9,
                            "{cut:?} cuts off {p:#b}"
                        );
                    }
                }
            }
        }
        assert!(equivalent > 100, "{equivalent}");
        assert!(cuts_seen > 100, "{cuts_seen}");
    }

    /// The merged cliques are maximal: no literal outside a clique is adjacent to all of it.
    #[test]
    fn merged_cliques_are_maximal() {
        let mut rng = Lcg(0xc0ffee);
        for _ in 0..100 {
            let n = rng.int(4, 9) as usize;
            let m = rng.int(3, 12) as usize;
            let lp = random_model(&mut rng, n, m);
            let t = CliqueTable::new(&lp);
            assert!(!t.stats().budget_spent);
            for c in 0..t.len() {
                let k = t.clique(c);
                for l in 0..2 * n as u32 {
                    if k.contains(&l) || k.contains(&(l ^ 1)) {
                        continue;
                    }
                    assert!(!k.iter().all(|&u| t.adjacent(u, l)), "{k:?} extends by {l}");
                }
            }
        }
    }
}
