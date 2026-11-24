//! The cut manager: decides which candidate cuts **enter the LP** — a separator's job ends at "here
//! is a valid, violated inequality"; whether it earns a row is this module's call. Selection per
//! round: rank by score, drop near-parallel candidates, cap the intake (ADR 0002 (Pluggable
//! strategies) — the policy is a value, swappable).
//!
//! **The score** is the candidate's efficacy unless [`CutSelection::Hybrid`] adds its objective
//! parallelism and its integral support (Achterberg 2007, §8.10; Wesselmann and Suhl 2012), the
//! same hybrid score SCIP ships, and holds the candidates that score well against a looser
//! parallelism bar than the rest.
//!
//! **The selection runs twice, once before the exact derivation.** A separator that derives its
//! cuts exactly (single-row c-MIR, aggregated c-MIR, GMI) first screens each candidate in `f64`
//! and estimates its cut in the structural columns; the same rules then run on those estimates
//! (`Screened::derive`), and only the survivors are derived exactly, at most one round's intake
//! per separator. The exact derivation is the expensive part of a round, so a wide per-round cap
//! costs a round only the cuts it can keep. [`select`] then picks the round's cuts from every
//! separator's derived ones.

use super::mir::Cut;
use crate::Model;

/// The cut selection policy: which candidates a round accepts, and how many.
#[derive(Debug, Clone, Copy)]
pub struct ManagerParams {
    /// Minimum efficacy (`violation / ‖a‖₂`) for a candidate to be considered at all.
    pub min_efficacy: f64,
    /// Reject a candidate whose |cosine| against an already-accepted cut exceeds this — two
    /// near-parallel cuts buy one cut's bound movement for two rows of LP.
    pub max_parallelism: f64,
    /// Hard cap on cuts accepted per round, and on the cuts each separator that derives its cuts
    /// exactly derives per round (the module docs). Default `1000`, fitted on synthetic instances
    /// with the shipped separators (ADR 0179, the root cut loop takes up to 1,000 cuts a round).
    pub max_per_round: usize,
    /// Weight of a candidate's objective parallelism, `|c·a| / (‖c‖ ‖a‖)`, in its score beside its
    /// efficacy. Default `0`.
    pub objective_weight: f64,
    /// Weight of a candidate's integral support, the share of its nonzeros on integer columns,
    /// in its score. Default `0`.
    pub integral_weight: f64,
    /// A candidate whose score reaches this share of the best score among the candidates is
    /// *good*: it is held against [`good_max_parallelism`](Self::good_max_parallelism) instead
    /// of [`max_parallelism`](Self::max_parallelism). Default infinite: no candidate is good.
    pub good_score: f64,
    /// The parallelism bar for a good candidate. Default `0.9`.
    pub good_max_parallelism: f64,
}

/// How a round ranks its candidate cuts: the score [`ManagerParams`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CutSelection {
    /// By efficacy alone, every candidate held to one parallelism bar.
    #[default]
    Efficacy,
    /// The hybrid score: efficacy plus a tenth of the objective parallelism and a tenth of the
    /// integral support; a candidate within 90% of the best score may be parallel up to 0.5 to
    /// an accepted cut, any other up to 0.1. SCIP's hybrid selector's defaults.
    Hybrid,
}

impl CutSelection {
    /// The selection policy for this ranking, accepting at most `max_per_round` cuts a round.
    #[must_use]
    pub fn params(self, max_per_round: usize) -> ManagerParams {
        let base = ManagerParams {
            max_per_round,
            ..ManagerParams::default()
        };
        match self {
            CutSelection::Efficacy => base,
            CutSelection::Hybrid => ManagerParams {
                max_parallelism: 0.1,
                objective_weight: 0.1,
                integral_weight: 0.1,
                good_score: 0.9,
                good_max_parallelism: 0.5,
                ..base
            },
        }
    }
}

impl Default for ManagerParams {
    fn default() -> Self {
        Self {
            min_efficacy: 1e-4,
            max_parallelism: 0.9,
            max_per_round: 1000,
            objective_weight: 0.0,
            integral_weight: 0.0,
            good_score: f64::INFINITY,
            good_max_parallelism: 0.9,
        }
    }
}

impl ManagerParams {
    /// Whether a score reads more than the efficacy.
    fn scores_beyond_efficacy(&self) -> bool {
        self.objective_weight != 0.0 || self.integral_weight != 0.0
    }
}

/// What a candidate's score reads of the model: the objective, its norm, and the integer columns.
struct Scorer<'a> {
    lp: &'a Model,
    obj_norm: f64,
    objective_weight: f64,
    integral_weight: f64,
}

impl<'a> Scorer<'a> {
    /// `None` when the score is the efficacy, so the efficacy-only selection reads nothing more.
    fn new(lp: &'a Model, params: &ManagerParams) -> Option<Self> {
        params.scores_beyond_efficacy().then(|| Scorer {
            lp,
            obj_norm: lp.obj.iter().map(|c| c * c).sum::<f64>().sqrt(),
            objective_weight: params.objective_weight,
            integral_weight: params.integral_weight,
        })
    }

    /// The score of a cut with these entries, its norm `norm` and its efficacy `efficacy`.
    fn score(&self, cols: &[usize], coefs: &[f64], norm: f64, efficacy: f64) -> f64 {
        if cols.is_empty() {
            return efficacy;
        }
        let mut dot = 0.0;
        let mut integer = 0usize;
        for (&j, &v) in cols.iter().zip(coefs) {
            dot += v * self.lp.obj.get(j).copied().unwrap_or(0.0);
            integer += usize::from(self.lp.is_integer(j));
        }
        let parallelism = if norm > 0.0 && self.obj_norm > 0.0 {
            dot.abs() / (norm * self.obj_norm)
        } else {
            0.0
        };
        efficacy
            + self.objective_weight * parallelism
            + self.integral_weight * integer as f64 / cols.len() as f64
    }
}

/// The parallelism bar for a candidate scoring `score` when the best score is `best`.
fn parallelism_bar(params: &ManagerParams, score: f64, best: f64) -> f64 {
    if score >= params.good_score * best {
        params.good_max_parallelism
    } else {
        params.max_parallelism
    }
}

/// Greedy score-ranked selection with a parallelism filter, over cuts in `lp`'s columns. Returns
/// the accepted subset in acceptance order. Deterministic: ties break by the candidates' input
/// order (no wall-clock, no hash order — the search's determinism contract).
#[must_use]
pub fn select(
    candidates: Vec<Cut>,
    lp: &Model,
    x_star: &[f64],
    params: &ManagerParams,
) -> Vec<Cut> {
    select_indices(&candidates, lp, x_star, params)
        .into_iter()
        .map(|i| candidates[i].clone())
        .collect()
}

/// [`select`], returning the accepted candidates' indices in acceptance order — for a caller
/// that tracks where each candidate came from.
#[must_use]
pub fn select_indices(
    candidates: &[Cut],
    lp: &Model,
    x_star: &[f64],
    params: &ManagerParams,
) -> Vec<usize> {
    let scorer = Scorer::new(lp, params);
    let mut ranked: Vec<(f64, usize)> = candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let e = c.efficacy(x_star);
            (e >= params.min_efficacy).then(|| {
                let score = scorer.as_ref().map_or(e, |s| {
                    let norm = c.coefs.iter().map(|v| v * v).sum::<f64>().sqrt();
                    s.score(&c.cols, &c.coefs, norm, e)
                });
                (score, i)
            })
        })
        .collect();
    // Highest score first; equal scores keep input order (stable + reversed key).
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let best = ranked.first().map_or(0.0, |r| r.0);

    // The parallelism test reads each candidate's norm once, and the candidate's coefficients
    // from a dense scatter while it walks an accepted cut's entries: the same products, summed in
    // the same column order as a merge of the two sorted entry lists (a column the candidate
    // lacks adds a zero), so every cosine and every decision is the merge's.
    let norm = |c: &Cut| c.coefs.iter().map(|v| v * v).sum::<f64>().sqrt();
    let width = ranked
        .iter()
        .filter_map(|&(_, i)| candidates[i].cols.last())
        .max()
        .map_or(0, |&j| j + 1);
    let mut dense = vec![0.0f64; width];
    let mut accepted: Vec<usize> = Vec::new();
    let mut accepted_norm: Vec<f64> = Vec::new();
    for (score, i) in ranked {
        if accepted.len() >= params.max_per_round {
            break;
        }
        let cand = &candidates[i];
        let bar = parallelism_bar(params, score, best);
        let nb = norm(cand);
        for (&j, &v) in cand.cols.iter().zip(&cand.coefs) {
            dense[j] = v;
        }
        let parallel = accepted.iter().zip(&accepted_norm).any(|(&a, &na)| {
            let a = &candidates[a];
            let mut dot = 0.0;
            for (&j, &v) in a.cols.iter().zip(&a.coefs) {
                // Past the candidate's last column every entry of the scatter is zero.
                if let Some(&w) = dense.get(j) {
                    dot += v * w;
                }
            }
            let cos = if na == 0.0 || nb == 0.0 {
                0.0
            } else {
                dot / (na * nb)
            };
            cos.abs() > bar
        });
        for &j in &cand.cols {
            dense[j] = 0.0;
        }
        if !parallel {
            accepted.push(i);
            accepted_norm.push(nb);
        }
    }
    accepted
}

/// A separator's screened candidates before any is derived exactly: per candidate, the `f64`
/// estimate of its cut in the structural columns (columns ascending), the estimate's efficacy,
/// and what the separator derives the exact cut from. One flat arena per separator call.
#[derive(Debug)]
pub(crate) struct Screened<T> {
    efficacy: Vec<f64>,
    /// Candidate `k`'s entries are `cols[start[k]..start[k + 1]]` and the same range of `coefs`.
    start: Vec<usize>,
    cols: Vec<usize>,
    coefs: Vec<f64>,
    source: Vec<T>,
}

impl<T> Screened<T> {
    pub(crate) fn new() -> Self {
        Screened {
            efficacy: Vec::new(),
            start: vec![0],
            cols: Vec::new(),
            coefs: Vec::new(),
            source: Vec::new(),
        }
    }

    /// Add a candidate: its estimate's efficacy and coefficients, and its source.
    pub(crate) fn push(&mut self, efficacy: f64, cols: &[usize], coefs: &[f64], source: T) {
        debug_assert_eq!(cols.len(), coefs.len());
        debug_assert!(cols.windows(2).all(|w| w[0] < w[1]));
        self.efficacy.push(efficacy);
        self.cols.extend_from_slice(cols);
        self.coefs.extend_from_slice(coefs);
        self.start.push(self.cols.len());
        self.source.push(source);
    }

    /// The manager's selection on the estimates, deriving its survivors: candidates whose
    /// estimate reaches the efficacy floor, highest estimated score first (ties in the order
    /// they were pushed); one whose estimate is near-parallel (`|cos|` over its bar,
    /// [`ManagerParams::max_parallelism`] or, for a good candidate,
    /// [`ManagerParams::good_max_parallelism`]) to a cut already derived here is passed over, and
    /// `derive` runs on the others until `max_per_round` cuts are derived or `stop` says to stop.
    /// A derivation that gives no cut costs the candidate only. The estimates are in `lp`'s
    /// columns. Returns the derived cuts in derivation order.
    pub(crate) fn derive(
        self,
        params: &ManagerParams,
        lp: &Model,
        mut stop: impl FnMut() -> bool,
        mut derive: impl FnMut(T) -> Option<Cut>,
    ) -> Vec<Cut> {
        let Screened {
            efficacy,
            start,
            cols,
            coefs,
            source,
        } = self;
        let n = lp.num_cols();
        let mut order: Vec<usize> = (0..efficacy.len())
            .filter(|&k| efficacy[k] >= params.min_efficacy)
            .collect();
        let score = match Scorer::new(lp, params) {
            None => efficacy,
            Some(s) => (0..efficacy.len())
                .map(|k| {
                    let (kc, kv) = (
                        &cols[start[k]..start[k + 1]],
                        &coefs[start[k]..start[k + 1]],
                    );
                    let norm = kv.iter().map(|v| v * v).sum::<f64>().sqrt();
                    s.score(kc, kv, norm, efficacy[k])
                })
                .collect(),
        };
        // Highest first; equal scores keep push order (stable sort).
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
        let best = order.first().map_or(0.0, |&k| score[k]);
        let mut source: Vec<Option<T>> = source.into_iter().map(Some).collect();
        let mut out: Vec<Cut> = Vec::new();
        let mut norms: Vec<f64> = Vec::new();
        // The candidate's estimate scattered over the columns, cleared after each.
        let mut dense = vec![0.0f64; n];
        for k in order {
            if out.len() >= params.max_per_round || stop() {
                break;
            }
            let (kc, kv) = (
                &cols[start[k]..start[k + 1]],
                &coefs[start[k]..start[k + 1]],
            );
            let norm = kv.iter().map(|v| v * v).sum::<f64>().sqrt();
            for (&j, &v) in kc.iter().zip(kv) {
                dense[j] = v;
            }
            let bar = parallelism_bar(params, score[k], best);
            let parallel = norm > 0.0
                && out.iter().zip(&norms).any(|(cut, &cut_norm)| {
                    let dot: f64 = cut
                        .cols
                        .iter()
                        .zip(&cut.coefs)
                        .map(|(&j, &c)| c * dense[j])
                        .sum();
                    dot.abs() > bar * norm * cut_norm
                });
            for &j in kc {
                dense[j] = 0.0;
            }
            if parallel {
                continue;
            }
            let Some(src) = source[k].take() else {
                continue;
            };
            if let Some(cut) = derive(src) {
                norms.push(cut.coefs.iter().map(|v| v * v).sum::<f64>().sqrt());
                out.push(cut);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cosine of two sparse cut vectors by merging their sorted entries: the reference the
    /// selection's scatter must agree with exactly.
    fn cosine(a: &Cut, b: &Cut) -> f64 {
        let mut dot = 0.0;
        let (mut i, mut j) = (0, 0);
        while i < a.cols.len() && j < b.cols.len() {
            match a.cols[i].cmp(&b.cols[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    dot += a.coefs[i] * b.coefs[j];
                    i += 1;
                    j += 1;
                }
            }
        }
        let na = a.coefs.iter().map(|v| v * v).sum::<f64>().sqrt();
        let nb = b.coefs.iter().map(|v| v * v).sum::<f64>().sqrt();
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na * nb)
        }
    }

    /// The efficacy-only selection with the parallelism test as a merge of each pair's entries.
    fn select_by_merge(candidates: &[Cut], x: &[f64], params: &ManagerParams) -> Vec<usize> {
        let mut ranked: Vec<(f64, usize)> = candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let e = c.efficacy(x);
                (e >= params.min_efficacy).then_some((e, i))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let best = ranked.first().map_or(0.0, |r| r.0);
        let mut accepted: Vec<usize> = Vec::new();
        for (score, i) in ranked {
            if accepted.len() >= params.max_per_round {
                break;
            }
            let bar = parallelism_bar(params, score, best);
            if !accepted
                .iter()
                .any(|&a| cosine(&candidates[a], &candidates[i]).abs() > bar)
            {
                accepted.push(i);
            }
        }
        accepted
    }

    /// The scattered parallelism test accepts exactly the cuts the merge accepts, on random
    /// overlapping cuts whose cosines often sit exactly at the bar.
    #[test]
    fn the_scattered_parallelism_test_decides_as_the_merge() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut rejected = 0usize;
        for trial in 0..200 {
            let n = 4 + (next() % 30) as usize;
            let x: Vec<f64> = (0..n).map(|_| (next() % 5) as f64 / 4.0).collect();
            let cuts: Vec<Cut> = (0..40)
                .map(|_| {
                    let mut cols: Vec<usize> = (0..n).filter(|_| next() % 3 == 0).collect();
                    if cols.is_empty() {
                        cols.push((next() % n as u64) as usize);
                    }
                    let coefs = cols
                        .iter()
                        .map(|_| [1.0, -1.0, 2.0, 0.5, 1.5][(next() % 5) as usize])
                        .collect();
                    cut(cols, coefs, 0.25)
                })
                .collect();
            for bar in [0.1, 0.5, 0.9] {
                let params = ManagerParams {
                    max_parallelism: bar,
                    min_efficacy: 0.0,
                    max_per_round: 1 + (next() % 40) as usize,
                    ..ManagerParams::default()
                };
                let want = select_by_merge(&cuts, &x, &params);
                let unfiltered = ManagerParams {
                    max_parallelism: 2.0,
                    ..params
                };
                rejected += select_by_merge(&cuts, &x, &unfiltered).len() - want.len();
                assert_eq!(
                    select_indices(&cuts, &lp(n), &x, &params),
                    want,
                    "trial {trial}, bar {bar}"
                );
            }
        }
        // Non-vacuity: the parallelism test rejected candidates.
        assert!(rejected > 0);
    }

    fn cut(cols: Vec<usize>, coefs: Vec<f64>, rhs: f64) -> Cut {
        Cut { cols, coefs, rhs }
    }

    /// A model with `n` continuous columns and a zero objective: all the efficacy-only selection
    /// reads of it is the column count.
    fn lp(n: usize) -> Model {
        Model {
            obj: vec![0.0; n],
            ..Model::default()
        }
    }

    #[test]
    fn ranks_by_efficacy_and_filters_parallel() {
        let x = vec![1.0, 1.0];
        // c0 and c1 are exactly parallel (scaled); c1 is MORE violated per norm. c2 orthogonal.
        let c0 = cut(vec![0, 1], vec![1.0, 1.0], 1.5); // viol .5, norm √2 → eff ~.354
        let c1 = cut(vec![0, 1], vec![2.0, 2.0], 2.0); // viol 2, norm 2√2 → eff ~.707
        let c2 = cut(vec![0], vec![1.0], 0.5); // viol .5, norm 1 → eff .5
        let got = select(
            vec![c0, c1.clone(), c2.clone()],
            &lp(2),
            &x,
            &ManagerParams::default(),
        );
        assert_eq!(got, vec![c1, c2]); // c1 first (best), c0 dropped as parallel to c1
    }

    #[test]
    fn sub_efficacy_candidates_never_enter() {
        let x = vec![0.0];
        let weak = cut(vec![0], vec![1.0], 1e-6); // barely violated? activity 0 ≤ rhs → not at all
        assert!(select(vec![weak], &lp(1), &x, &ManagerParams::default()).is_empty());
    }

    /// The selection on the screen derives only its survivors: highest estimated efficacy first,
    /// nothing near-parallel to a cut already derived, nothing under the floor, and no more than
    /// the cap. A derivation that gives no cut does not count against the cap, and a candidate is
    /// tested against the cuts derived, so one parallel only to a failed derivation is derived.
    #[test]
    fn the_screen_selection_derives_only_its_survivors() {
        // (efficacy, columns, coefficients): 0 and 1 are near-parallel, 4 is under the floor.
        let candidates: [(f64, &[usize], &[f64]); 5] = [
            (0.5, &[0, 1], &[1.0, 1.0]),
            (0.9, &[0, 1], &[2.0, 2.1]),
            (0.7, &[2], &[1.0]),
            (0.6, &[3], &[1.0]),
            (1e-6, &[4], &[1.0]),
        ];
        let screened = || {
            let mut s = Screened::new();
            for (k, &(e, cols, coefs)) in candidates.iter().enumerate() {
                s.push(e, cols, coefs, k);
            }
            s
        };
        let cut_of = |k: usize| Cut {
            cols: candidates[k].1.to_vec(),
            coefs: candidates[k].2.to_vec(),
            rhs: 0.0,
        };
        let run = |cap: usize, fails: &[usize]| {
            let params = ManagerParams {
                max_per_round: cap,
                ..ManagerParams::default()
            };
            let mut called = Vec::new();
            let out = screened().derive(
                &params,
                &lp(5),
                || false,
                |k| {
                    called.push(k);
                    (!fails.contains(&k)).then(|| cut_of(k))
                },
            );
            (called, out)
        };
        // Candidate 1 ranks first; 0 is parallel to it and never derived; the cap stops at two.
        let (called, out) = run(2, &[]);
        assert_eq!(called, vec![1, 2]);
        assert_eq!(out, vec![cut_of(1), cut_of(2)]);
        // A wide cap derives every survivor once, and never the one under the floor.
        let (called, _) = run(10, &[]);
        assert_eq!(called, vec![1, 2, 3]);
        // A failed derivation costs its candidate only: it does not count against the cap, and 0,
        // parallel only to it, is derived.
        let (called, out) = run(2, &[1]);
        assert_eq!(called, vec![1, 2, 3]);
        assert_eq!(out, vec![cut_of(2), cut_of(3)]);
        let (called, out) = run(10, &[1]);
        assert_eq!(called, vec![1, 2, 3, 0]);
        assert_eq!(out, vec![cut_of(2), cut_of(3), cut_of(0)]);
        // `stop` ends the derivations.
        let params = ManagerParams::default();
        let out = screened().derive(&params, &lp(5), || true, |k| Some(cut_of(k)));
        assert!(out.is_empty());
    }

    /// The hybrid score ranks a cut parallel to the objective, or one on integer columns, above
    /// an equally efficacious one that is neither; the efficacy-only score keeps input order.
    #[test]
    fn the_hybrid_score_ranks_objective_parallelism_and_integral_support() {
        use crate::VarType;
        let x = vec![1.0; 3];
        // Three orthogonal cuts of efficacy 0.5 each.
        let cands: Vec<Cut> = (0..3).map(|j| cut(vec![j], vec![1.0], 0.5)).collect();
        let mut model = lp(3);
        model.obj = vec![0.0, 1.0, 0.0];
        model.col_type = vec![VarType::Continuous, VarType::Continuous, VarType::Integer];
        let one =
            |selection: CutSelection| select_indices(&cands, &model, &x, &selection.params(1));
        assert_eq!(one(CutSelection::Efficacy), vec![0]);
        // Column 1 carries the objective, column 2 is integer: a tenth each, a tie the input
        // order breaks.
        assert_eq!(one(CutSelection::Hybrid), vec![1]);
        let all = select_indices(&cands, &model, &x, &CutSelection::Hybrid.params(10));
        assert_eq!(all, vec![1, 2, 0]);
    }

    /// The hybrid selection holds a candidate scoring within 90% of the best to parallelism 0.5
    /// and any other to 0.1: at cosine 0.3 to the best cut, a good candidate enters and a weaker
    /// one does not. The efficacy-only selection takes both, under its one bar of 0.9.
    #[test]
    fn the_hybrid_selection_holds_weaker_cuts_to_a_tighter_parallelism_bar() {
        let x = vec![1.0; 4];
        let best = cut(vec![0], vec![1.0], 0.0); // efficacy 1
        // Cosine 0.3 with `best`; efficacy (1·1 + √(1/0.09 − 1)·1 − rhs) / norm.
        let s = (1.0f64 / 0.09 - 1.0).sqrt();
        let norm = (1.0 + s * s).sqrt();
        let at = |eff: f64, col: usize| cut(vec![0, col], vec![1.0, s], 1.0 + s - eff * norm);
        let good = at(0.95, 1);
        let weak = at(0.5, 2);
        let cands = vec![best, good, weak];
        let model = lp(4);
        let hybrid = select_indices(&cands, &model, &x, &CutSelection::Hybrid.params(10));
        assert_eq!(hybrid, vec![0, 1]);
        let efficacy = select_indices(&cands, &model, &x, &CutSelection::Efficacy.params(10));
        assert_eq!(efficacy, vec![0, 1, 2]);
        // The selection on the screen reads the same score and the same bars.
        let mut screened = Screened::new();
        for (k, c) in cands.iter().enumerate() {
            screened.push(c.efficacy(&x), &c.cols, &c.coefs, k);
        }
        let mut called = Vec::new();
        screened.derive(
            &CutSelection::Hybrid.params(10),
            &model,
            || false,
            |k| {
                called.push(k);
                Some(cands[k].clone())
            },
        );
        assert_eq!(called, vec![0, 1]);
    }

    #[test]
    fn per_round_cap_binds() {
        let x = vec![1.0; 8];
        // 8 mutually-orthogonal violated singleton cuts
        let cands: Vec<Cut> = (0..8).map(|j| cut(vec![j], vec![1.0], 0.5)).collect();
        let params = ManagerParams {
            max_per_round: 3,
            ..ManagerParams::default()
        };
        assert_eq!(select(cands, &lp(8), &x, &params).len(), 3);
    }
}
