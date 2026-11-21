//! Random small models with decimal data, for the correctness batteries.
//!
//! Binary floating point cannot hold a tenth, so a sum that equals its side on paper lands a
//! rounding error above or below it. Models on an integral or a half grid never show that; these
//! do, and a model without a continuous column comes with its optimum enumerated in whole tenths,
//! which shares no arithmetic with the search.

use einheit::lp::{Model, Sense, VarType};
use einheit::model::ModelBuilder;

/// A small deterministic generator: no clock and no `rand`, so a battery is the same on every
/// run and a finding names its index.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    /// Uniform in `0..n`.
    pub fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
}

/// A row in whole tenths: its columns, their coefficients, and its lower and upper side.
pub type TenthsRow = (Vec<usize>, Vec<i64>, Option<i64>, Option<i64>);

/// A random model whose data are tenths, which binary floating point cannot hold exactly: 3 to 7
/// columns (binaries, integers up to 4, continuous columns), 2 to 5 rows over 2 to 4 columns
/// each. Every row holds at a planted integer point, so the model is feasible. A fifth of the
/// one-sided rows take their maximum (or minimum) activity as the side, computed in whole
/// tenths: redundant on paper, and above the side by a rounding error wherever the sum of the
/// binary coefficients rounds up. The others sit at the planted point's activity plus a slack
/// of 0 to 5 tenths; one row in seven is an equation.
///
/// Returns the model, whether a one-sided row's excess is positive and within the tolerance, and,
/// for a model without a continuous column, its optimum enumerated in whole tenths: the truth
/// on paper, which shares no arithmetic with the search.
pub fn decimal_model(rng: &mut Lcg) -> (Model, bool, Option<f64>) {
    let n = 3 + rng.below(5) as usize;
    let m = 2 + rng.below(4) as usize;
    let mut b = ModelBuilder::new();
    let maximize = rng.below(2) == 0;
    if maximize {
        b.sense(Sense::Maximize);
    }
    let mut types = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    let mut vars = Vec::with_capacity(n);
    // The model in whole tenths, for the enumeration.
    let mut costs: Vec<i64> = Vec::with_capacity(n);
    let mut rows: Vec<TenthsRow> = Vec::with_capacity(m);
    for j in 0..n {
        let (ty, hi) = match rng.below(4) {
            0 | 1 => (VarType::Binary, 1),
            2 => (VarType::Integer, 2 + rng.below(3)),
            _ => (VarType::Continuous, 1 + rng.below(4)),
        };
        let cost = i64::from(rng.below(41)) - 20;
        costs.push(cost);
        vars.push(b.add_var(format!("x{j}"), cost as f64 / 10.0, 0.0, f64::from(hi)));
        types.push(ty);
        upper.push(hi);
    }
    let planted: Vec<u32> = upper.iter().map(|&hi| rng.below(hi + 1)).collect();
    let mut rounding_row = false;
    for i in 0..m {
        let len = 2 + rng.below(3.min(n as u32 - 1)) as usize;
        let mut cols: Vec<usize> = Vec::with_capacity(len);
        while cols.len() < len {
            let j = rng.below(n as u32) as usize;
            if !cols.contains(&j) {
                cols.push(j);
            }
        }
        // In column order, the order the pass sums a row's activity in.
        cols.sort_unstable();
        // Coefficients in whole tenths, one in four negative.
        let tenths: Vec<i64> = cols
            .iter()
            .map(|_| {
                let k = 1 + i64::from(rng.below(9));
                if rng.below(4) == 0 { -k } else { k }
            })
            .collect();
        let at = |x: &dyn Fn(usize, i64) -> i64| -> i64 {
            cols.iter().zip(&tenths).map(|(&j, &k)| k * x(j, k)).sum()
        };
        let here = at(&|j, _| i64::from(planted[j]));
        let most = at(&|j, k| if k > 0 { i64::from(upper[j]) } else { 0 });
        let least = at(&|j, k| if k > 0 { 0 } else { i64::from(upper[j]) });
        let terms: Vec<_> = cols
            .iter()
            .zip(&tenths)
            .map(|(&j, &k)| (vars[j], k as f64 / 10.0))
            .collect();
        let slack = i64::from(rng.below(6));
        let at_its_extreme = rng.below(5) == 0;
        let (lo_tenths, hi_tenths) = match (rng.below(7), at_its_extreme) {
            (0, _) => (Some(here), Some(here)),
            (1..=3, true) => (None, Some(most)),
            (1..=3, false) => (None, Some(here + slack)),
            (_, true) => (Some(least), None),
            (_, false) => (Some(here - slack), None),
        };
        let lo = lo_tenths.map_or(f64::NEG_INFINITY, |t| t as f64 / 10.0);
        let hi = hi_tenths.map_or(f64::INFINITY, |t| t as f64 / 10.0);
        // The row's excess as the pass computes it on the model as written.
        if lo.is_finite() != hi.is_finite() {
            let sign = if hi.is_finite() { 1.0 } else { -1.0 };
            let side = if hi.is_finite() { hi } else { -lo };
            let max: f64 = cols
                .iter()
                .zip(&tenths)
                .map(|(&j, &k)| {
                    let a = sign * (k as f64 / 10.0);
                    if a > 0.0 {
                        a * f64::from(upper[j])
                    } else {
                        0.0
                    }
                })
                .sum();
            let excess = max - side;
            rounding_row |= excess > 0.0 && excess <= 1e-6 * max.abs().max(1.0);
        }
        b.add_constraint(format!("r{i}"), &terms, lo, hi);
        rows.push((cols, tenths, lo_tenths, hi_tenths));
    }
    let mut lp = b.build().unwrap();
    let enumerated = types
        .iter()
        .all(|&ty| ty != VarType::Continuous)
        .then(|| enumerate(maximize, &costs, &upper, &rows));
    lp.col_type = types;
    (lp, rounding_row, enumerated)
}

/// The optimum of a model in whole tenths over every integer point of its box. The planted
/// point is feasible, so one exists.
fn enumerate(maximize: bool, costs: &[i64], upper: &[u32], rows: &[TenthsRow]) -> f64 {
    let n = costs.len();
    let mut x = vec![0i64; n];
    let mut best: Option<i64> = None;
    loop {
        let feasible = rows.iter().all(|(cols, coefs, lo, hi)| {
            let act: i64 = cols.iter().zip(coefs).map(|(&j, &k)| k * x[j]).sum();
            lo.is_none_or(|l| act >= l) && hi.is_none_or(|h| act <= h)
        });
        if feasible {
            let value: i64 = costs.iter().zip(&x).map(|(c, v)| c * v).sum();
            best = Some(match best {
                Some(b) if maximize => b.max(value),
                Some(b) => b.min(value),
                None => value,
            });
        }
        // The next point of the box, as an odometer.
        let mut j = 0;
        while j < n && x[j] == i64::from(upper[j]) {
            x[j] = 0;
            j += 1;
        }
        if j == n {
            break;
        }
        x[j] += 1;
    }
    best.expect("the planted point is feasible") as f64 / 10.0
}
