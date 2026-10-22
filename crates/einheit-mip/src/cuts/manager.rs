//! The cut manager (Cut management — the component that separates and manages cutting planes to strengthen the LP relaxation.): decides which candidate cuts **enter the LP** — a
//! separator's job ends at "here is a valid, violated inequality"; whether it earns a row is this
//! module's call. Selection per round: rank by efficacy, drop near-parallel candidates, cap the
//! intake (ADR 0002 (Pluggable strategies) — the policy is a value, swappable).
//!
//! **The selection runs twice, once before the exact derivation.** A separator that derives its
//! cuts exactly (single-row c-MIR, aggregated c-MIR, GMI) first screens each candidate in `f64`
//! and estimates its cut in the structural columns; the same rules then run on those estimates
//! (`Screened::derive`), and only the survivors are derived exactly, at most one round's intake
//! per separator. The exact derivation is the expensive part of a round, so a wide per-round cap
//! costs a round only the cuts it can keep. [`select`] then picks the round's cuts from every
//! separator's derived ones.

use super::mir::Cut;

/// Selection policy knobs (carry defaults from the scoping §4).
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
}

impl Default for ManagerParams {
    fn default() -> Self {
        Self {
            min_efficacy: 1e-4,
            max_parallelism: 0.9,
            max_per_round: 1000,
        }
    }
}

/// Greedy efficacy-ranked selection with a parallelism filter. Returns the accepted subset in
/// acceptance order. Deterministic: ties break by the candidates' input order (no wall-clock, no
/// hash order — Branch-and-bound search — how Einheit walks the branch-and-bound tree on the racing fabric.'s determinism contract).
#[must_use]
pub fn select(candidates: Vec<Cut>, x_star: &[f64], params: &ManagerParams) -> Vec<Cut> {
    select_indices(&candidates, x_star, params)
        .into_iter()
        .map(|i| candidates[i].clone())
        .collect()
}

/// [`select`], returning the accepted candidates' indices in acceptance order — for a caller
/// that tracks where each candidate came from.
#[must_use]
pub fn select_indices(candidates: &[Cut], x_star: &[f64], params: &ManagerParams) -> Vec<usize> {
    let mut ranked: Vec<(f64, usize)> = candidates
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let e = c.efficacy(x_star);
            (e >= params.min_efficacy).then_some((e, i))
        })
        .collect();
    // Highest efficacy first; equal efficacies keep input order (stable + reversed key).
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut accepted: Vec<usize> = Vec::new();
    for (_, i) in ranked {
        if accepted.len() >= params.max_per_round {
            break;
        }
        let cand = &candidates[i];
        let parallel = accepted
            .iter()
            .any(|&a| cosine(&candidates[a], cand).abs() > params.max_parallelism);
        if !parallel {
            accepted.push(i);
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
    /// estimate reaches the efficacy floor, highest estimated efficacy first (ties in the order
    /// they were pushed); one whose estimate is near-parallel (`|cos| > max_parallelism`) to a
    /// cut already derived here is passed over, and `derive` runs on the others until
    /// `max_per_round` cuts are derived or `stop` says to stop. A derivation that gives no cut
    /// costs the candidate only. `n` bounds every column index. Returns the derived cuts in
    /// derivation order.
    pub(crate) fn derive(
        self,
        params: &ManagerParams,
        n: usize,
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
        let mut order: Vec<usize> = (0..efficacy.len())
            .filter(|&k| efficacy[k] >= params.min_efficacy)
            .collect();
        // Highest first; equal efficacies keep push order (stable sort).
        order.sort_by(|&a, &b| efficacy[b].total_cmp(&efficacy[a]));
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
            let parallel = norm > 0.0
                && out.iter().zip(&norms).any(|(cut, &cut_norm)| {
                    let dot: f64 = cut
                        .cols
                        .iter()
                        .zip(&cut.coefs)
                        .map(|(&j, &c)| c * dense[j])
                        .sum();
                    dot.abs() > params.max_parallelism * norm * cut_norm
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

/// Cosine of the angle between two sparse cut vectors (0 when either is zero).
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

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(cols: Vec<usize>, coefs: Vec<f64>, rhs: f64) -> Cut {
        Cut { cols, coefs, rhs }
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
            &x,
            &ManagerParams::default(),
        );
        assert_eq!(got, vec![c1, c2]); // c1 first (best), c0 dropped as parallel to c1
    }

    #[test]
    fn sub_efficacy_candidates_never_enter() {
        let x = vec![0.0];
        let weak = cut(vec![0], vec![1.0], 1e-6); // barely violated? activity 0 ≤ rhs → not at all
        assert!(select(vec![weak], &x, &ManagerParams::default()).is_empty());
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
                5,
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
        let out = screened().derive(&params, 5, || true, |k| Some(cut_of(k)));
        assert!(out.is_empty());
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
        assert_eq!(select(cands, &x, &params).len(), 3);
    }
}
