//! The cut manager (Cut management — the component that separates and manages cutting planes to strengthen the LP relaxation.): decides which candidate cuts **enter the LP** — a
//! separator's job ends at "here is a valid, violated inequality"; whether it earns a row is this
//! module's call. Selection per round: rank by efficacy, drop near-parallel candidates, cap the
//! intake (ADR 0002 (Pluggable strategies) — the policy is a value, swappable).

use super::mir::Cut;

/// Selection policy knobs (carry defaults from the scoping §4).
#[derive(Debug, Clone, Copy)]
pub struct ManagerParams {
    /// Minimum efficacy (`violation / ‖a‖₂`) for a candidate to be considered at all.
    pub min_efficacy: f64,
    /// Reject a candidate whose |cosine| against an already-accepted cut exceeds this — two
    /// near-parallel cuts buy one cut's bound movement for two rows of LP.
    pub max_parallelism: f64,
    /// Hard cap on cuts accepted per round.
    pub max_per_round: usize,
}

impl Default for ManagerParams {
    fn default() -> Self {
        Self {
            min_efficacy: 1e-4,
            max_parallelism: 0.9,
            max_per_round: 50,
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
