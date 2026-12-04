//! The lever gate of probing that propagates its pairs ([`mip::probing::ProbeBudget::pairs`]):
//! the search with them keeps the optimum of the search without them, and on models whose
//! implications chain the pairs change what probing finds.

#![cfg(feature = "mip")]

use einheit::lp::{Model, Sense, VarType};
use einheit::mip;
use einheit::model::ModelBuilder;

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

/// `n` binaries at their own costs, with packing rows over pairs and triples (`Σ x ≤ 1`),
/// covering rows (`Σ x ≥ 1`) and implication rows (`x_a ≤ x_b + x_c`): the implications chain,
/// which is where probing's pairs reach contrapositives the rows do not.
fn chained(rng: &mut Lcg, n: usize) -> Model {
    let mut b = ModelBuilder::new();
    b.sense(Sense::Minimize);
    let x: Vec<_> = (0..n)
        .map(|j| b.add_var(format!("x{j}"), rng.int(1, 9) as f64, 0.0, 1.0))
        .collect();
    let pick = |rng: &mut Lcg| x[rng.int(0, n as i64 - 1) as usize];
    for r in 0..n {
        let (a, c) = (pick(rng), pick(rng));
        if a != c {
            b.add_constraint(
                format!("p{r}"),
                &[(a, 1.0), (c, 1.0)],
                f64::NEG_INFINITY,
                1.0,
            );
        }
    }
    for r in 0..n / 2 {
        let (a, c, d) = (pick(rng), pick(rng), pick(rng));
        if a != c && a != d && c != d {
            b.add_constraint(
                format!("c{r}"),
                &[(a, 1.0), (c, 1.0), (d, 1.0)],
                1.0,
                f64::INFINITY,
            );
            let e = pick(rng);
            if e != a && e != c && e != d {
                b.add_constraint(
                    format!("i{r}"),
                    &[(e, 1.0), (c, -1.0), (d, -1.0)],
                    f64::NEG_INFINITY,
                    0.0,
                );
            }
        }
    }
    let mut lp = b.build().unwrap();
    lp.col_type = vec![VarType::Binary; n];
    lp
}

fn solve(lp: &Model, pairs: bool) -> mip::Solution {
    let mut opts = mip::Options {
        // One racer, probing before the search: the probe runs to its end on every model.
        workers: Some(1),
        probing: true,
        probing_race: false,
        node_limit: Some(200_000),
        ..mip::Options::default()
    };
    opts.probing_budget.pairs = pairs;
    mip::solve(lp, &opts)
}

/// Same status and optimum with the pairs as without them on thirty chained models, and the
/// pairs change what probing finds on some of them.
#[test]
fn probing_with_its_pairs_keeps_the_optimum() {
    let mut rng = Lcg(31_337);
    let mut differ = 0;
    for model in 0..30 {
        let lp = chained(&mut rng, 60);
        let off = solve(&lp, false);
        let on = solve(&lp, true);
        assert_eq!(on.status, off.status, "model {model}");
        if off.status == mip::Status::Optimal {
            assert!(
                (on.objective - off.objective).abs() <= 1e-6 * off.objective.abs().max(1.0),
                "model {model}: {} with the pairs, {} without",
                on.objective,
                off.objective
            );
        }
        if (on.probing.fixed, on.probing.tightened) != (off.probing.fixed, off.probing.tightened) {
            differ += 1;
        }
    }
    assert!(
        differ > 0,
        "the pairs changed what probing found on no model"
    );
}
