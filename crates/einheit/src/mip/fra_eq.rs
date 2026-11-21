//! **Feasible rounding with integer equalities** (Neumann & Stein 2023, *Feasible rounding
//! approaches for equality constrained mixed-integer optimization problems*, Optimization 72(2);
//! Neumann's thesis, Chapter 6): equality rows on integer columns empty the inner parallel set of
//! [`crate::mip::fra`], so they are eliminated first and the set is built in the reduced space.
//!
//! Write the equality rows as `Cx + Dy = γ`, `x` continuous and `y` integer.
//!
//! 1. **Rows a continuous column can absorb** are eliminated by Gauss–Jordan steps through such a
//!    column, `x_b = γ̃ − C̃x − D̃y`, which needs no integrality care (Lemma 6.2.2). Equality rows
//!    whose component (rows linked by shared continuous columns) holds no integer column are not
//!    eliminated: they pass to the LP as they are (Proposition 6.3.5).
//! 2. **Rows on integer columns only**, `D̃₂y = γ̃₂`, must have integral coefficients and sides.
//!    Column operations bring `D̃₂` to Hermite normal form, `D̃₂U = (K, 0)` with `U` unimodular,
//!    and every integer solution is `y = y₀ + U₂η`, `y₀ = U₁K⁻¹γ̃₂`, `η` integral (Schrijver 1986,
//!    Cor. 5.3c). `K⁻¹γ̃₂` not integral proves the rows have no integer solution.
//! 3. **The reduced model** has the continuous columns not eliminated, the integer columns no
//!    integer-only row touches, and `η`; every inequality row and the objective are rewritten
//!    through the substitution, an eliminated column's bounds become a row over its expression,
//!    and a substituted integer column's bounds become `y_l − y₀ ≤ U₂η ≤ y_u − y₀`.
//!
//! Feasible rounding then runs on the reduced model ([`crate::mip::fra::inner_parallel`]), one LP over
//! its enlarged inner parallel set, and the rounded `η` maps back to a `y` on the equalities'
//! lattice exactly. The kernel basis `U₂` is the one the Hermite normal form returns, as in the
//! paper: no basis reduction. [`Reduction::with_kernel_basis`] substitutes another basis of the
//! same lattice, so a reduced basis can be compared against this one on the same model.
//!
//! **Cost and refusals.** The Hermite normal form runs only under the paper's size rule,
//! `5.9 q + 0.79 m ≤ 1517` for `q` integer-only rows and `m` integer columns, in exact `i128`
//! arithmetic; a coefficient that would overflow refuses the reduction, as does a non-integral
//! integer-only row (the paper excluded those rather than scale them).

use std::collections::BTreeMap;

use crate::lp::{Model, Options as LpOptions, Status as LpStatus, VarType, solve as lp_solve};
use crate::model::ModelBuilder;

use crate::mip::fra::{self, FraStop};

/// The paper's size rule for the Hermite normal form: `5.9 q + 0.79 m ≤` this bound, `q`
/// integer-only rows and `m` integer columns (thesis §6.4).
pub const HNF_SIZE_BOUND: f64 = 1517.0;

/// How close a coefficient must be to an integer to count as one in an integer-only row.
const INTEGRAL: f64 = 1e-9;

/// A sparse linear form: column → coefficient, plus a constant.
#[derive(Debug, Clone, Default)]
struct Form {
    terms: BTreeMap<usize, f64>,
    constant: f64,
}

impl Form {
    fn add(&mut self, j: usize, a: f64) {
        let e = self.terms.entry(j).or_insert(0.0);
        *e += a;
        if e.abs() <= 1e-12 {
            self.terms.remove(&j);
        }
    }

    /// `self += scale · other`.
    fn add_scaled(&mut self, other: &Form, scale: f64) {
        for (&j, &a) in &other.terms {
            self.add(j, scale * a);
        }
        self.constant += scale * other.constant;
    }

    /// Replace column `j` by `expr` wherever it appears.
    fn substitute(&mut self, j: usize, expr: &Form) {
        if let Some(a) = self.terms.remove(&j) {
            self.add_scaled(expr, a);
        }
    }
}

/// Why a reduction was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// The model has no equality row on an integer column: [`crate::mip::fra`] applies as it is.
    NothingToEliminate,
    /// An integer-only row is not integral after the elimination.
    NotIntegral,
    /// The paper's size rule refuses the Hermite normal form.
    TooLarge,
    /// A coefficient of the Hermite normal form or of `U` would overflow `i128`.
    Overflow,
    /// The time limit or the caller's stop came first.
    Stopped,
    /// The equalities have no integer solution (a row reduces to `0 = c ≠ 0`, or `K⁻¹γ̃₂` is not
    /// integral).
    Infeasible,
}

/// The Hermite normal form of an integer matrix `A` (`q × n`) by column operations: `A·U = (K, 0)`
/// with `U` unimodular and `K` lower trapezoidal, its pivots positive.
#[derive(Debug, Clone)]
pub struct Hnf {
    /// `A·U`, row by row; columns `rank..` are zero.
    pub au: Vec<Vec<i128>>,
    /// `U`, row by row (`n × n`).
    pub u: Vec<Vec<i128>>,
    /// The pivot column of each row, `None` for a row dependent on the rows above it.
    pub pivot: Vec<Option<usize>>,
    /// The rank of `A`: the columns `rank..` of `U` span the integer kernel of `A`.
    pub rank: usize,
}

fn ext_gcd(a: i128, b: i128) -> (i128, i128, i128) {
    // s·a + t·b = g ≥ 0.
    let (mut r0, mut r1) = (a, b);
    let (mut s0, mut s1) = (1i128, 0i128);
    let (mut t0, mut t1) = (0i128, 1i128);
    while r1 != 0 {
        let q = r0 / r1;
        (r0, r1) = (r1, r0 - q * r1);
        (s0, s1) = (s1, s0 - q * s1);
        (t0, t1) = (t1, t0 - q * t1);
    }
    if r0 < 0 {
        (-r0, -s0, -t0)
    } else {
        (r0, s0, t0)
    }
}

/// Apply the unimodular column operation `(col_p, col_c) ← (s·col_p + t·col_c, v·col_p + w·col_c)`
/// to every row of `m`.
fn combine(
    m: &mut [Vec<i128>],
    p: usize,
    c: usize,
    s: i128,
    t: i128,
    v: i128,
    w: i128,
) -> Option<()> {
    for row in m.iter_mut() {
        let (a, b) = (row[p], row[c]);
        row[p] = s.checked_mul(a)?.checked_add(t.checked_mul(b)?)?;
        row[c] = v.checked_mul(a)?.checked_add(w.checked_mul(b)?)?;
    }
    Some(())
}

/// The Hermite normal form of `a` (`q × n`, dense) by column operations, in exact arithmetic;
/// `None` when a coefficient would overflow `i128`.
#[must_use]
pub fn hermite(a: &[Vec<i128>], n: usize) -> Option<Hnf> {
    hermite_until(a, n, &|| false).ok()
}

/// What stopped a Hermite normal form before it finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HnfStop {
    /// A coefficient would overflow `i128`.
    Overflow,
    /// `stop` asked.
    Stopped,
}

/// [`hermite`], asking `stop` before each row.
///
/// # Errors
/// [`HnfStop::Overflow`] on a coefficient that would overflow, [`HnfStop::Stopped`] when `stop`
/// asks.
pub fn hermite_until(a: &[Vec<i128>], n: usize, stop: &dyn Fn() -> bool) -> Result<Hnf, HnfStop> {
    let overflow = |o: Option<()>| o.ok_or(HnfStop::Overflow);
    let mut au: Vec<Vec<i128>> = a.to_vec();
    let mut u: Vec<Vec<i128>> = (0..n)
        .map(|i| (0..n).map(|j| i128::from(i == j)).collect())
        .collect();
    let mut pivot = vec![None; a.len()];
    let mut rank = 0;
    for i in 0..a.len() {
        if rank == n {
            break;
        }
        if stop() {
            return Err(HnfStop::Stopped);
        }
        for c in rank + 1..n {
            let (x, y) = (au[i][rank], au[i][c]);
            if y == 0 {
                continue;
            }
            let (g, s, t) = ext_gcd(x, y);
            // [col_r, col_c] · [[s, −y/g], [t, x/g]]: determinant (s·x + t·y)/g = 1.
            let (v, w) = (-(y / g), x / g);
            overflow(combine(&mut au, rank, c, s, t, v, w))?;
            overflow(combine(&mut u, rank, c, s, t, v, w))?;
        }
        if au[i][rank] != 0 {
            if au[i][rank] < 0 {
                for row in au.iter_mut().chain(u.iter_mut()) {
                    row[rank] = row[rank].checked_neg().ok_or(HnfStop::Overflow)?;
                }
            }
            // The Hermite normal form's reduction: every entry left of the pivot into
            // [0, pivot), by subtracting multiples of the pivot column. The pivot column is zero
            // in the rows above, so they keep their form; this is what keeps the entries small.
            let k = au[i][rank];
            for c in 0..rank {
                let q = au[i][c].div_euclid(k);
                if q != 0 {
                    for row in au.iter_mut().chain(u.iter_mut()) {
                        row[c] = q
                            .checked_mul(row[rank])
                            .and_then(|d| row[c].checked_sub(d))
                            .ok_or(HnfStop::Overflow)?;
                    }
                }
            }
            pivot[i] = Some(rank);
            rank += 1;
        }
    }
    Ok(Hnf { au, u, pivot, rank })
}

/// The integer solutions of `A·y = γ` from its Hermite normal form: `y = y₀ + U₂η`. Returns `y₀`,
/// or `None` when no integer solution exists.
#[must_use]
pub fn particular(h: &Hnf, gamma: &[i128]) -> Option<Vec<i128>> {
    let mut z = vec![0i128; h.rank];
    for (i, &g) in gamma.iter().enumerate() {
        let mut rest = g;
        for (c, &zc) in z.iter().enumerate() {
            if Some(c) == h.pivot[i] {
                continue;
            }
            rest = rest.checked_sub(h.au[i][c].checked_mul(zc)?)?;
        }
        match h.pivot[i] {
            Some(p) => {
                let k = h.au[i][p];
                if rest % k != 0 {
                    return None;
                }
                z[p] = rest / k;
            }
            None => {
                if rest != 0 {
                    return None;
                }
            }
        }
    }
    let n = h.u.len();
    let mut y0 = vec![0i128; n];
    for (j, yj) in y0.iter_mut().enumerate() {
        for (c, &zc) in z.iter().enumerate() {
            *yj = yj.checked_add(h.u[j][c].checked_mul(zc)?)?;
        }
    }
    Some(y0)
}

/// A model with its integer equalities eliminated, and the map back.
#[derive(Debug, Clone)]
pub struct Reduction {
    /// The reduced model: kept original columns first (in `kept` order), then `η`.
    pub model: Model,
    /// The original columns kept, in the reduced model's order.
    pub kept: Vec<usize>,
    /// The integer columns the integer-only rows substitute (`J`), and their `y₀`.
    pub lattice_cols: Vec<usize>,
    pub y0: Vec<i128>,
    /// The kernel basis `U₂`, row per column of `J`, column per `η`.
    pub kernel: Vec<Vec<i128>>,
    /// Eliminated continuous columns and their expressions over original columns (kept ones and
    /// those of `J`).
    elim: Vec<(usize, Form)>,
    /// The original model's sides and bounds the reduced model is rebuilt from.
    orig: Model,
    passthrough: Vec<usize>,
}

/// Eliminate `model`'s equality rows on integer columns: Gauss–Jordan through continuous columns,
/// then the Hermite normal form of what is left, as the module describes.
///
/// # Errors
/// A [`Refusal`] when the reduction cannot be made or proves no integer solution exists.
pub fn reduce(model: &Model) -> Result<Reduction, Refusal> {
    reduce_until(model, &|| false)
}

/// [`reduce`], asking `stop` before each equality row and each row of the Hermite normal form.
///
/// # Errors
/// As [`reduce`], and [`Refusal::Stopped`] when `stop` asks.
pub fn reduce_until(model: &Model, stop: &dyn Fn() -> bool) -> Result<Reduction, Refusal> {
    let (n, m) = (model.num_cols(), model.num_rows());
    let int = |j: usize| model.is_integer(j);
    let mut rows: Vec<Form> = vec![Form::default(); m];
    for j in 0..n {
        for k in model.col_ptr[j]..model.col_ptr[j + 1] {
            if model.val[k] != 0.0 {
                rows[model.row_idx[k]].add(j, model.val[k]);
            }
        }
    }
    let equality =
        |i: usize| model.row_lower[i] == model.row_upper[i] && model.row_lower[i].is_finite();
    let eq: Vec<usize> = (0..m).filter(|&i| equality(i)).collect();
    if !eq.iter().any(|&i| rows[i].terms.keys().any(|&j| int(j))) {
        return Err(Refusal::NothingToEliminate);
    }
    // Components of the equality rows, linked through shared continuous columns.
    let mut parent: Vec<usize> = (0..m).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut owner: BTreeMap<usize, usize> = BTreeMap::new();
    for &i in &eq {
        for &j in rows[i].terms.keys().filter(|&&j| !int(j)) {
            if let Some(&o) = owner.get(&j) {
                let (a, b) = (find(&mut parent, i), find(&mut parent, o));
                parent[a] = b;
            } else {
                owner.insert(j, i);
            }
        }
    }
    let mut has_int: BTreeMap<usize, bool> = BTreeMap::new();
    for &i in &eq {
        let r = find(&mut parent, i);
        let e = has_int.entry(r).or_insert(false);
        *e |= rows[i].terms.keys().any(|&j| int(j));
    }
    let passthrough: Vec<usize> = eq
        .iter()
        .copied()
        .filter(|&i| !has_int[&find(&mut parent, i)])
        .collect();

    // Gauss–Jordan through continuous columns on the other equality rows.
    let mut elim: Vec<(usize, Form)> = Vec::new();
    let mut integer_rows: Vec<Form> = Vec::new();
    for &i in &eq {
        if passthrough.contains(&i) {
            continue;
        }
        if stop() {
            return Err(Refusal::Stopped);
        }
        // The row as `Σ a·v − γ = 0`, with the eliminated columns substituted.
        let mut row = rows[i].clone();
        row.constant = -model.row_lower[i];
        for (b, expr) in &elim {
            row.substitute(*b, expr);
        }
        let pick = row
            .terms
            .iter()
            .filter(|&(&j, _)| !int(j))
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(&j, &a)| (j, a));
        match pick {
            Some((p, a)) => {
                // x_p = −(row − a·x_p)/a.
                let mut expr = row.clone();
                expr.terms.remove(&p);
                let scale = -1.0 / a;
                let mut e = Form::default();
                e.add_scaled(&expr, scale);
                for (_, other) in &mut elim {
                    other.substitute(p, &e);
                }
                elim.push((p, e));
            }
            None if row.terms.is_empty() => {
                if row.constant.abs() > 1e-9 * model.row_lower[i].abs().max(1.0) {
                    return Err(Refusal::Infeasible);
                }
            }
            None => integer_rows.push(row),
        }
    }

    // The integer-only rows: integral, then the Hermite normal form.
    let n_int = (0..n).filter(|&j| int(j)).count();
    let q = integer_rows.len();
    if 5.9 * q as f64 + 0.79 * n_int as f64 > HNF_SIZE_BOUND && q > 0 {
        return Err(Refusal::TooLarge);
    }
    let lattice_cols: Vec<usize> = {
        let mut s: Vec<usize> = integer_rows
            .iter()
            .flat_map(|r| r.terms.keys().copied())
            .collect();
        s.sort_unstable();
        s.dedup();
        s
    };
    let at: BTreeMap<usize, usize> = lattice_cols
        .iter()
        .enumerate()
        .map(|(k, &j)| (j, k))
        .collect();
    let as_int = |v: f64| {
        let r = v.round();
        ((v - r).abs() <= INTEGRAL * v.abs().max(1.0) && r.abs() < 1e30).then_some(r as i128)
    };
    let mut a: Vec<Vec<i128>> = Vec::with_capacity(q);
    let mut gamma: Vec<i128> = Vec::with_capacity(q);
    for r in &integer_rows {
        let mut row = vec![0i128; lattice_cols.len()];
        for (&j, &c) in &r.terms {
            row[at[&j]] = as_int(c).ok_or(Refusal::NotIntegral)?;
        }
        a.push(row);
        gamma.push(as_int(-r.constant).ok_or(Refusal::NotIntegral)?);
    }
    let h = hermite_until(&a, lattice_cols.len(), stop).map_err(|e| match e {
        HnfStop::Overflow => Refusal::Overflow,
        HnfStop::Stopped => Refusal::Stopped,
    })?;
    let y0 = particular(&h, &gamma).ok_or(Refusal::Infeasible)?;
    let kernel: Vec<Vec<i128>> = h.u.iter().map(|row| row[h.rank..].to_vec()).collect();

    let eliminated: Vec<usize> = elim.iter().map(|(b, _)| *b).collect();
    let kept: Vec<usize> = (0..n)
        .filter(|j| !eliminated.contains(j) && !at.contains_key(j))
        .collect();
    let mut red = Reduction {
        model: model.clone(),
        kept,
        lattice_cols,
        y0,
        kernel,
        elim,
        orig: model.clone(),
        passthrough,
    };
    red.model = red.build(&rows).ok_or(Refusal::Overflow)?;
    Ok(red)
}

impl Refusal {
    /// The token `--stats` prints.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Refusal::NothingToEliminate => "nothing-to-eliminate",
            Refusal::NotIntegral => "not-integral",
            Refusal::TooLarge => "too-large",
            Refusal::Overflow => "overflow",
            Refusal::Infeasible => "infeasible",
            Refusal::Stopped => "stopped",
        }
    }
}

impl Reduction {
    /// The reduced model over another kernel basis of the same lattice (`basis`, row per column
    /// of [`lattice_cols`](Self::lattice_cols), one column per `η`): for a reduced basis, compared
    /// against the Hermite normal form's on the same model. The caller keeps it a basis of the
    /// same lattice (`U₂·W` for a unimodular `W`); a point of the reduced model then still maps to
    /// a `y` on the equalities.
    #[must_use]
    pub fn with_kernel_basis(&self, basis: Vec<Vec<i128>>) -> Option<Reduction> {
        let mut red = self.clone();
        red.kernel = basis;
        let rows = original_rows(&self.orig);
        red.model = red.build(&rows)?;
        Some(red)
    }

    /// The point of the original model a point `z` of the reduced model maps to.
    #[must_use]
    pub fn lift(&self, z: &[f64]) -> Vec<f64> {
        let n = self.orig.num_cols();
        let mut x = vec![0.0; n];
        for (k, &j) in self.kept.iter().enumerate() {
            x[j] = z[k];
        }
        let eta = &z[self.kept.len()..];
        for (r, &j) in self.lattice_cols.iter().enumerate() {
            let mut v = self.y0[r] as f64;
            for (k, &e) in eta.iter().enumerate() {
                v += self.kernel[r][k] as f64 * e;
            }
            x[j] = v;
        }
        for (b, expr) in &self.elim {
            x[*b] = expr.constant + expr.terms.iter().map(|(&j, &a)| a * x[j]).sum::<f64>();
        }
        x
    }

    /// Build the reduced model from the original rows.
    fn build(&self, rows: &[Form]) -> Option<Model> {
        let orig = &self.orig;
        let n_eta = self.kernel.first().map_or(0, Vec::len);
        let pos: BTreeMap<usize, usize> =
            self.kept.iter().enumerate().map(|(k, &j)| (j, k)).collect();
        let lat: BTreeMap<usize, usize> = self
            .lattice_cols
            .iter()
            .enumerate()
            .map(|(k, &j)| (j, k))
            .collect();
        let eta0 = self.kept.len();
        // A form over original columns, rewritten over the reduced model's columns.
        let rewrite = |f: &Form| -> Form {
            let mut g = f.clone();
            for (b, expr) in &self.elim {
                g.substitute(*b, expr);
            }
            let mut out = Form {
                terms: BTreeMap::new(),
                constant: g.constant,
            };
            for (&j, &a) in &g.terms {
                if let Some(&r) = lat.get(&j) {
                    out.constant += a * self.y0[r] as f64;
                    for k in 0..n_eta {
                        let u = self.kernel[r][k];
                        if u != 0 {
                            out.add(eta0 + k, a * u as f64);
                        }
                    }
                } else if let Some(&k) = pos.get(&j) {
                    out.add(k, a);
                }
            }
            out
        };
        let mut b = ModelBuilder::new();
        b.sense(orig.sense);
        let mut obj = Form::default();
        for j in 0..orig.num_cols() {
            if orig.obj[j] != 0.0 {
                obj.add(j, orig.obj[j]);
            }
        }
        let obj = rewrite(&obj);
        let mut cols = Vec::new();
        for (k, &j) in self.kept.iter().enumerate() {
            let c = obj.terms.get(&k).copied().unwrap_or(0.0);
            cols.push(b.add_var(format!("x{j}"), c, orig.col_lower[j], orig.col_upper[j]));
        }
        for k in 0..n_eta {
            let c = obj.terms.get(&(eta0 + k)).copied().unwrap_or(0.0);
            cols.push(b.add_var(format!("eta{k}"), c, f64::NEG_INFINITY, f64::INFINITY));
        }
        let mut add = |name: String, f: &Form, lo: f64, hi: f64| {
            if f.terms.is_empty() {
                return;
            }
            let terms: Vec<_> = f.terms.iter().map(|(&k, &a)| (cols[k], a)).collect();
            b.add_constraint(name, &terms, lo - f.constant, hi - f.constant);
        };
        for (i, row) in rows.iter().enumerate() {
            let equality = orig.row_lower[i] == orig.row_upper[i] && orig.row_lower[i].is_finite();
            if equality && !self.passthrough.contains(&i) {
                continue; // eliminated or satisfied on the lattice
            }
            add(
                format!("r{i}"),
                &rewrite(row),
                orig.row_lower[i],
                orig.row_upper[i],
            );
        }
        for (b_col, expr) in &self.elim {
            let mut f = Form::default();
            f.add_scaled(expr, 1.0);
            let lo = orig.col_lower[*b_col];
            let hi = orig.col_upper[*b_col];
            if lo.is_finite() || hi.is_finite() {
                add(format!("b{b_col}"), &rewrite(&f), lo, hi);
            }
        }
        for (r, &j) in self.lattice_cols.iter().enumerate() {
            let mut f = Form::default();
            for k in 0..n_eta {
                if self.kernel[r][k] != 0 {
                    f.add(eta0 + k, self.kernel[r][k] as f64);
                }
            }
            let y0 = self.y0[r] as f64;
            if f.terms.is_empty() {
                if y0 < orig.col_lower[j] - 1e-9 || y0 > orig.col_upper[j] + 1e-9 {
                    return None;
                }
                continue;
            }
            add(
                format!("y{j}"),
                &f,
                orig.col_lower[j] - y0,
                orig.col_upper[j] - y0,
            );
        }
        let mut lp = b.build().ok()?;
        lp.col_type = self
            .kept
            .iter()
            .map(|&j| orig.col_type[j])
            .chain(std::iter::repeat_n(VarType::Integer, n_eta))
            .collect();
        Some(lp)
    }
}

/// `lp`'s rows as forms over its columns.
fn original_rows(lp: &Model) -> Vec<Form> {
    let mut rows = vec![Form::default(); lp.num_rows()];
    for j in 0..lp.num_cols() {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            if lp.val[k] != 0.0 {
                rows[lp.row_idx[k]].add(j, lp.val[k]);
            }
        }
    }
    rows
}

/// What a feasible rounding with integer equalities did.
#[derive(Debug, Default)]
pub struct EqOutcome {
    /// Why the reduction was refused, when it was.
    pub refusal: Option<Refusal>,
    /// Why the rounding on the reduced model ended.
    pub stop: FraStop,
    /// The reduced model's size: integer-only rows eliminated by the Hermite normal form (as
    /// `η`'s count), and continuous columns eliminated.
    pub eta: usize,
    pub eliminated: usize,
    /// The rounded point mapped back to the original model, not yet verified.
    pub point: Option<Vec<f64>>,
}

/// Feasible rounding on `model` with its integer equalities eliminated ([`reduce`]): the LP over
/// the reduced model's enlarged inner parallel set, solved cold under `lp_opts`, its integer
/// columns and `η` rounded, and the point mapped back.
#[must_use]
pub fn feasible_rounding(model: &Model, lp_opts: &LpOptions) -> EqOutcome {
    let mut out = EqOutcome::default();
    // The reduction honours the LP's time limit: its elimination and Hermite form have no bound
    // of their own.
    let deadline = lp_opts
        .time_limit
        .map(|t| std::time::Instant::now() + std::time::Duration::from_secs_f64(t.clamp(0.0, 1e9)));
    let stop = || deadline.is_some_and(|d| std::time::Instant::now() >= d);
    let red = match reduce_until(model, &stop) {
        Ok(r) => r,
        Err(e) => {
            out.refusal = Some(e);
            return out;
        }
    };
    out.eta = red.kernel.first().map_or(0, Vec::len);
    out.eliminated = red.elim.len();
    let Some(ips) = fra::inner_parallel(&red.model) else {
        out.stop = FraStop::Empty;
        return out;
    };
    let sol = lp_solve(&ips, lp_opts);
    match sol.status {
        LpStatus::Optimal => {}
        LpStatus::Infeasible => {
            out.stop = FraStop::LpInfeasible;
            return out;
        }
        _ => {
            out.stop = FraStop::LpUnfinished;
            return out;
        }
    }
    let rm = &red.model;
    let z: Vec<f64> = (0..rm.num_cols())
        .map(|k| {
            let v = sol.x[k];
            if rm.is_integer(k) {
                v.round().clamp(rm.col_lower[k], rm.col_upper[k])
            } else {
                v
            }
        })
        .collect();
    out.stop = FraStop::Rounded;
    out.point = Some(red.lift(&z));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mip::incumbent;

    type Rows<'a> = &'a [(&'a [(usize, f64)], f64, f64)];

    fn lp(
        n_int: usize,
        n_cont: usize,
        rows: Rows<'_>,
        bounds: &[(f64, f64)],
        obj: &[f64],
    ) -> Model {
        let mut b = ModelBuilder::new();
        let v: Vec<_> = (0..n_int + n_cont)
            .map(|j| b.add_var(format!("v{j}"), obj[j], bounds[j].0, bounds[j].1))
            .collect();
        for (i, (terms, lo, hi)) in rows.iter().enumerate() {
            let t: Vec<_> = terms.iter().map(|&(j, a)| (v[j], a)).collect();
            b.add_constraint(format!("r{i}"), &t, *lo, *hi);
        }
        let mut l = b.build().unwrap();
        l.col_type = (0..n_int + n_cont)
            .map(|j| {
                if j < n_int {
                    VarType::Integer
                } else {
                    VarType::Continuous
                }
            })
            .collect();
        l
    }

    /// The Hermite normal form's `U` is unimodular and `A·U` is `(K, 0)`: checked on random
    /// integer matrices by multiplying back, and every `y₀ + U₂η` solves `A·y = A·y*` for an
    /// integer `y*` the right-hand side came from.
    #[test]
    fn the_hermite_form_spans_every_integer_solution() {
        let mut seed = 0x3172u64;
        let mut next = move |k: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % k
        };
        for _ in 0..300 {
            let (q, n) = (1 + next(3) as usize, 2 + next(5) as usize);
            let a: Vec<Vec<i128>> = (0..q)
                .map(|_| (0..n).map(|_| next(9) as i128 - 4).collect())
                .collect();
            let ystar: Vec<i128> = (0..n).map(|_| next(5) as i128 - 2).collect();
            let gamma: Vec<i128> = a
                .iter()
                .map(|r| r.iter().zip(&ystar).map(|(x, y)| x * y).sum())
                .collect();
            let h = hermite(&a, n).unwrap();
            for (i, ai) in a.iter().enumerate() {
                for c in 0..n {
                    let s: i128 = (0..n).map(|k| ai[k] * h.u[k][c]).sum();
                    assert_eq!(s, h.au[i][c]);
                    if c >= h.rank {
                        assert_eq!(s, 0, "the kernel columns");
                    }
                }
            }
            let y0 = particular(&h, &gamma).expect("y* is a solution");
            for eta in [-2i128, 0, 3] {
                let y: Vec<i128> = (0..n)
                    .map(|j| y0[j] + (h.rank..n).map(|c| h.u[j][c] * eta).sum::<i128>())
                    .collect();
                for (i, r) in a.iter().enumerate() {
                    assert_eq!(r.iter().zip(&y).map(|(x, y)| x * y).sum::<i128>(), gamma[i]);
                }
            }
        }
    }

    /// A reduction asked to stop at once refuses with `Stopped` rather than running on: the
    /// elimination and the Hermite form have no bound of their own, so a caller's time limit is
    /// the only thing that ends them on a large model.
    #[test]
    fn a_reduction_told_to_stop_stops() {
        let model = lp(
            3,
            0,
            &[(&[(0, 1.0), (1, 1.0), (2, 2.0)], 2.0, 2.0)],
            &[(0.0, 2.0); 3],
            &[1.0, 2.0, 1.0],
        );
        assert_eq!(reduce_until(&model, &|| true).err(), Some(Refusal::Stopped));
        assert_eq!(
            hermite_until(&[vec![1, 2]], 2, &|| true).err(),
            Some(HnfStop::Stopped)
        );
    }

    /// 2y = 1 has no integer solution, which the particular solution proves.
    #[test]
    fn an_equation_with_no_integer_solution_is_refused() {
        let h = hermite(&[vec![2]], 1).unwrap();
        assert!(particular(&h, &[1]).is_none());
    }

    /// The paper's Example 6.1.2: y₁ + y₂ + 2y₃ = 2 over 0 ≤ y ≤ 2. Written as two inequalities
    /// the row empties the inner parallel set; reduced to its lattice, the LP's rounded point is
    /// feasible.
    #[test]
    fn the_papers_example_rounds_on_the_lattice() {
        let model = lp(
            3,
            0,
            &[(&[(0, 1.0), (1, 1.0), (2, 2.0)], 2.0, 2.0)],
            &[(0.0, 2.0); 3],
            &[1.0, 2.0, 1.0],
        );
        assert!(
            fra::inner_parallel(&model).is_none(),
            "the equality empties the set"
        );
        let out = feasible_rounding(&model, &crate::mip::Options::default().lp);
        assert_eq!(out.stop, FraStop::Rounded, "{:?}", out.refusal);
        let p = out.point.unwrap();
        assert!(incumbent::verify(&model, &p, 1e-6, 1e-6).is_some(), "{p:?}");
    }

    /// x + y₁ + y₂ = 1.5 with x ∈ [0, 3] continuous and y binary, and y₁ + y₂ ≤ 1: the equality
    /// is absorbed by x, so no Hermite form is needed, and x's bounds become the row
    /// −1.5 ≤ y₁ + y₂ ≤ 1.5 the reduced set shrinks; the rounded point maps back feasible. (With
    /// x ∈ [0, 1] that row would force y₁ + y₂ = 1, an equality again, and the set is empty.)
    #[test]
    fn a_continuous_column_absorbs_an_equality() {
        let model = lp(
            2,
            1,
            &[
                (&[(2, 1.0), (0, 1.0), (1, 1.0)], 1.5, 1.5),
                (&[(0, 1.0), (1, 1.0)], f64::NEG_INFINITY, 1.0),
            ],
            &[(0.0, 1.0), (0.0, 1.0), (0.0, 3.0)],
            &[-1.0, -2.0, 0.0],
        );
        let red = reduce(&model).unwrap();
        assert_eq!((red.elim.len(), red.lattice_cols.len()), (1, 0));
        let out = feasible_rounding(&model, &crate::mip::Options::default().lp);
        assert_eq!(out.stop, FraStop::Rounded);
        assert!(incumbent::verify(&model, &out.point.unwrap(), 1e-6, 1e-6).is_some());
    }

    /// A kernel basis swapped for another of the same lattice ([`Reduction::with_kernel_basis`])
    /// still maps every point of the reduced model onto the equalities: y₁ + y₂ + y₃ = 1 over
    /// binaries, its HNF kernel basis replaced by `U₂·W` for a unimodular `W`.
    #[test]
    fn another_kernel_basis_keeps_the_lattice() {
        let model = lp(
            3,
            0,
            &[(&[(0, 1.0), (1, 1.0), (2, 1.0)], 1.0, 1.0)],
            &[(0.0, 1.0); 3],
            &[0.0; 3],
        );
        let red = reduce(&model).unwrap();
        assert_eq!(red.kernel[0].len(), 2);
        let w = [[1i128, 1], [0, 1]];
        let basis: Vec<Vec<i128>> = red
            .kernel
            .iter()
            .map(|r| (0..2).map(|c| r[0] * w[0][c] + r[1] * w[1][c]).collect())
            .collect();
        let other = red.with_kernel_basis(basis).unwrap();
        for eta in [[0.0, 0.0], [1.0, -1.0], [2.0, 3.0]] {
            let x = other.lift(&eta);
            assert!((x[0] + x[1] + x[2] - 1.0).abs() < 1e-9, "{x:?}");
        }
    }
}
