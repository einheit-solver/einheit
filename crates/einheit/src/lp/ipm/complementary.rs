//! **The complementary push**: a crossover start that hands the simplex a basis already optimal
//! up to the interior point's residuals.
//!
//! The interior point is first made complementary (Schork & Gondzio 2020): every variable either
//! sits at a bound with its reduced cost kept, or stays where it is with its reduced cost dropped
//! to zero, whichever the pair `(x − bound, z)` says is the smaller. That moves `A x` and
//! `Aᵀy + z` off their right-hand sides by about the interior point's own tolerance, and from then
//! on neither residual is repaired: the pushes keep every variable inside its bounds and every
//! reduced cost on its feasible side, and the simplex that finishes from the basis recomputes the
//! basic solution from scratch.
//!
//! A basis is chosen by the interior point's scaling factors `(zl/xl + zu/xu)^{-1/2}`, largest
//! first, then two pushes make it consistent with the complementary point (Bixby & Saltzman
//! 1994):
//!
//! 1. **The dual push.** A basic variable with a nonzero reduced cost has its reduced cost moved
//!    to zero along its tableau row, `y` and the nonbasic reduced costs following. When a nonbasic
//!    reduced cost reaches zero first, the two variables trade places; otherwise the variable stays
//!    basic. Basics are pushed smallest scaling factor first.
//! 2. **The primal push.** A nonbasic variable off its bounds moves to its nearer bound (a free one
//!    to zero) along its column, the basics following and clamped to their bounds. When a basic
//!    variable reaches a bound first, the two trade places. Nonbasics are pushed largest scaling
//!    factor first.
//!
//! The pushes count only the exchanges as pivots; a push that is not blocked costs one solve.

use crate::model::Model;

use super::Point;
use super::crash::crash_basis;
use super::crossover::{Columns, select_basis};
use super::form::IpmForm;
use crate::lp::basis::{Basis, SparseLu, SparseVec};
use crate::lp::simplex::Options;
use crate::lp::solution::BasisStatus;

const NONE: usize = usize::MAX;
/// An entry of a tableau row or column at most this large never blocks a push.
const PIVOT_ZERO_TOL: f64 = 1e-5;
/// Bound violation the primal ratio test tolerates when choosing among near ties.
const PRIMAL_FEAS_TOL: f64 = 1e-7;
/// Sign violation of a reduced cost the dual ratio test tolerates when choosing among near ties.
const DUAL_FEAS_TOL: f64 = 1e-7;
/// Relative disagreement between a pivot read from its column and from its row past which the
/// factorization is rebuilt (the same check as the Forrest-Tomlin update's own, Forrest & Tomlin
/// 1972).
const PIVOT_AGREE_TOL: f64 = 1e-8;
/// Pushes between two reads of the clock.
const CLOCK_EVERY: usize = 64;

/// What the pushes did.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct PushCounts {
    /// Basic variables the dual push started with nonzero reduced costs (read by the trace).
    #[cfg_attr(not(feature = "ipm-trace"), allow(dead_code))]
    pub(super) dual_pushes: usize,
    /// Exchanges the dual push made.
    pub(super) dual_pivots: u64,
    /// Nonbasic variables the primal push started with off their bounds.
    pub(super) primal_pushes: usize,
    /// Exchanges the primal push made.
    pub(super) primal_pivots: u64,
}

/// The pushes from the converged interior point `pt` to a basis consistent with it, run in slices
/// so the crossover's race can take turns with them.
pub(super) struct Pusher<'a> {
    s: State<'a>,
    /// Every variable by the interior point's scaling factor, smallest first.
    order: Vec<usize>,
    dual: Vec<usize>,
    /// The primal push's variables, listed once the dual push is done.
    primal: Option<Vec<usize>>,
    /// The next variable of the current push's list.
    next: usize,
    pub(super) counts: PushCounts,
}

impl<'a> Pusher<'a> {
    /// The complementary point and its crashed basis, or `None` when no nonsingular basis was
    /// found.
    pub(super) fn new(lp: &'a Model, form: &IpmForm, pt: &Point, opts: &Options) -> Option<Self> {
        let s = State::new(lp, form, pt, opts)?;
        let mut order: Vec<usize> = (0..s.n + s.m).collect();
        order.sort_unstable_by(|&a, &b| s.weight[a].total_cmp(&s.weight[b]).then(a.cmp(&b)));
        let dual: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&k| s.pos[k] != NONE && s.z[k] != 0.0)
            .collect();
        let counts = PushCounts {
            dual_pushes: dual.len(),
            ..PushCounts::default()
        };
        Some(Self {
            s,
            order,
            dual,
            primal: None,
            next: 0,
            counts,
        })
    }

    /// Push until both pushes are done or `deadline` passes; returns whether they are done.
    pub(super) fn advance(&mut self, deadline: Option<std::time::Instant>) -> bool {
        if self.primal.is_none() {
            self.s.dual_push(&self.dual, &mut self.next, deadline);
            self.counts.dual_pivots = self.s.dual_pivots;
            if self.next < self.dual.len() && !self.s.broken {
                return false;
            }
            let primal: Vec<usize> = self
                .order
                .iter()
                .rev()
                .copied()
                .filter(|&k| self.s.pos[k] == NONE && self.s.off_bounds(k))
                .collect();
            self.counts.primal_pushes = primal.len();
            self.primal = Some(primal);
            self.next = 0;
        }
        let primal = self.primal.as_deref().expect("listed above");
        if !self.s.broken {
            self.s.primal_push(primal, &mut self.next, deadline);
        }
        self.counts.primal_pivots = self.s.primal_pivots;
        self.next >= primal.len() || self.s.broken
    }

    /// The basis statement the pushes reached, for the simplex's warm start (nonbasics still off
    /// their bounds are parked at the nearer one).
    pub(super) fn statuses(&mut self, form: &IpmForm) -> Vec<BasisStatus> {
        let _ = form;
        #[cfg(feature = "ipm-trace")]
        {
            let c = self.counts;
            eprintln!(
                "ipm-trace: complementary push: {} dual pushes ({} pivots), {} primal pushes \
                 ({} pivots), {} refactorizations{}",
                c.dual_pushes,
                c.dual_pivots,
                c.primal_pushes,
                c.primal_pivots,
                self.s.refactorizations,
                if self.s.broken { ", broken" } else { "" }
            );
            self.s.trace_optimality(form);
        }
        self.s.statuses()
    }
}

/// The complementary point, its basis and the factorization of `[A | −I]` restricted to it.
struct State<'a> {
    lp: &'a Model,
    n: usize,
    m: usize,
    lo: Vec<f64>,
    hi: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    /// Reduced costs in the minimization sense.
    z: Vec<f64>,
    /// The interior point's scaling factor of each variable: 0 fixed, ∞ free.
    weight: Vec<f64>,
    basis: Vec<usize>,
    pos: Vec<usize>,
    lu: SparseLu,
    /// `A` by rows, for the tableau rows.
    csr_ptr: Vec<usize>,
    csr_col: Vec<usize>,
    csr_val: Vec<f64>,
    alpha: SparseVec,
    rhs: SparseVec,
    /// Scratch of [`State::tableau_entry`].
    unit: SparseVec,
    rho: SparseVec,
    /// No update since the last factorization.
    fresh: bool,
    refactorizations: u64,
    broken: bool,
    dual_pivots: u64,
    primal_pivots: u64,
}

impl<'a> State<'a> {
    fn new(lp: &'a Model, form: &IpmForm, pt: &Point, opts: &Options) -> Option<Self> {
        let n = lp.num_cols();
        let m = lp.num_rows();
        let nt = n + m;
        let mut lo = Vec::with_capacity(nt);
        let mut hi = Vec::with_capacity(nt);
        lo.extend_from_slice(&lp.col_lower);
        lo.extend_from_slice(&lp.row_lower);
        hi.extend_from_slice(&lp.col_upper);
        hi.extend_from_slice(&lp.row_upper);
        let mut x = vec![0.0; nt];
        let mut z = vec![0.0; nt];
        let mut weight = vec![0.0; nt];
        // The interior values of a form column `f`, made complementary into variable `k`.
        let drop = |k: usize, f: usize, x: &mut [f64], z: &mut [f64], w: &mut [f64]| {
            let (l, u) = (lo[k], hi[k]);
            let xj = pt.x[f].clamp(l, u);
            let (zl, zu) = (pt.zl[f], pt.zu[f]);
            let xl = pt.x[f] - l;
            let xu = u - pt.x[f];
            let mut g = 0.0;
            if l.is_finite() {
                g += zl / xl.max(f64::MIN_POSITIVE);
            }
            if u.is_finite() {
                g += zu / xu.max(f64::MIN_POSITIVE);
            }
            w[k] = if l.is_finite() || u.is_finite() {
                1.0 / g.sqrt()
            } else {
                f64::INFINITY
            };
            let (xv, zv) = match (l.is_finite(), u.is_finite()) {
                (true, true) => {
                    if zl * xu >= zu * xl {
                        if zl >= xl {
                            (l, (zl - zu).max(0.0))
                        } else {
                            (xj, 0.0)
                        }
                    } else if zu >= xu {
                        (u, (zl - zu).min(0.0))
                    } else {
                        (xj, 0.0)
                    }
                }
                (true, false) => {
                    if zl >= xl {
                        (l, (zl - zu).max(0.0))
                    } else {
                        (xj, 0.0)
                    }
                }
                (false, true) => {
                    if zu >= xu {
                        (u, (zl - zu).min(0.0))
                    } else {
                        (xj, 0.0)
                    }
                }
                (false, false) => (xj, 0.0),
            };
            x[k] = xv;
            z[k] = zv;
        };
        let y = pt.y.clone();
        for j in 0..n {
            match form.form_col[j] {
                NONE => {
                    // Fixed and substituted: its reduced cost is what the duals leave of its cost.
                    x[j] = lp.col_lower[j];
                    let mut d = form.sign * lp.obj[j];
                    for q in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                        d -= lp.val[q] * y[lp.row_idx[q]];
                    }
                    z[j] = d;
                }
                f => drop(j, f, &mut x, &mut z, &mut weight),
            }
        }
        for i in 0..m {
            match form.slack_of_row[i] {
                NONE => {
                    // An equality row's logical is fixed at its right-hand side.
                    x[n + i] = lp.row_lower[i];
                    z[n + i] = y[i];
                }
                s => drop(n + i, s, &mut x, &mut z, &mut weight),
            }
        }

        let mut order: Vec<usize> = (0..nt).filter(|&k| lo[k] < hi[k]).collect();
        order.sort_unstable_by(|&a, &b| weight[b].total_cmp(&weight[a]).then(a.cmp(&b)));
        #[cfg(feature = "ipm-trace")]
        let t0 = std::time::Instant::now();
        // The crash takes the `m` largest scaling factors and drops the dependent ones for
        // logicals; the column-by-column selection is the last resort (its left-looking
        // elimination fills in on dense bases).
        // The pushes update the factorization once per exchange, as the simplex does, so they
        // take its Forrest-Tomlin update scheme.
        let mut lu = SparseLu::new(m);
        lu.set_ft_scheme_append(opts.ft_scheme_append);
        lu.set_ft_scheme_packed(opts.ft_scheme_packed);
        let mut basis = crash_basis(lp, &order);
        #[cfg(feature = "ipm-trace")]
        let t1 = t0.elapsed().as_secs_f64();
        let crashed = lu.refactorize(&Columns { lp, basis: &basis });
        if !crashed {
            basis = select_basis(lp, &order);
            if !lu.refactorize(&Columns { lp, basis: &basis }) {
                return None;
            }
        }
        #[cfg(feature = "ipm-trace")]
        eprintln!(
            "ipm-trace: complementary basis crashed in {t1:.3}s, {} {:.3}s",
            if crashed {
                "factored in"
            } else {
                "singular, selected in"
            },
            t0.elapsed().as_secs_f64() - t1
        );
        let mut pos = vec![NONE; nt];
        for (i, &k) in basis.iter().enumerate() {
            pos[k] = i;
        }
        let mut csr_ptr = vec![0usize; m + 1];
        for &r in &lp.row_idx {
            csr_ptr[r + 1] += 1;
        }
        for i in 0..m {
            csr_ptr[i + 1] += csr_ptr[i];
        }
        let mut next = csr_ptr.clone();
        let mut csr_col = vec![0usize; lp.row_idx.len()];
        let mut csr_val = vec![0.0f64; lp.row_idx.len()];
        for j in 0..n {
            for q in lp.col_ptr[j]..lp.col_ptr[j + 1] {
                let r = lp.row_idx[q];
                csr_col[next[r]] = j;
                csr_val[next[r]] = lp.val[q];
                next[r] += 1;
            }
        }
        Some(Self {
            lp,
            n,
            m,
            lo,
            hi,
            x,
            y,
            z,
            weight,
            basis,
            pos,
            lu,
            csr_ptr,
            csr_col,
            csr_val,
            alpha: SparseVec::zeros(m),
            rhs: SparseVec::zeros(m),
            unit: SparseVec::zeros(m),
            rho: SparseVec::zeros(m),
            fresh: true,
            refactorizations: 0,
            broken: false,
            dual_pivots: 0,
            primal_pivots: 0,
        })
    }

    /// Off its bounds: neither at a bound nor a free variable at zero.
    fn off_bounds(&self, k: usize) -> bool {
        let (l, u, x) = (self.lo[k], self.hi[k], self.x[k]);
        x != l && x != u && !(l.is_infinite() && u.is_infinite() && x == 0.0)
    }

    /// The signs a variable's reduced cost may take at its current value: off its upper bound
    /// (bit 1) it needs `z ≥ 0`, off its lower bound (bit 2) `z ≤ 0`; a variable strictly between
    /// its bounds needs both, `z = 0`.
    fn sign_restrict(&self, k: usize) -> u8 {
        let mut r = 0;
        if self.x[k] != self.hi[k] {
            r |= 1;
        }
        if self.x[k] != self.lo[k] {
            r |= 2;
        }
        r
    }

    /// `alpha = B⁻¹ a_k`, with `rhs` left holding `a_k`.
    fn ftran_column(&mut self, k: usize) {
        self.rhs.clear();
        if k < self.n {
            for q in self.lp.col_ptr[k]..self.lp.col_ptr[k + 1] {
                let r = self.lp.row_idx[q];
                if self.rhs.values[r] == 0.0 {
                    self.rhs.index.push(u32::try_from(r).expect("rows fit u32"));
                }
                self.rhs.values[r] += self.lp.val[q];
            }
        } else {
            self.rhs.values[k - self.n] = -1.0;
            self.rhs
                .index
                .push(u32::try_from(k - self.n).expect("rows fit u32"));
        }
        self.alpha.clear();
        self.lu.ftran_sparse(&self.rhs, &mut self.alpha);
        if self.alpha.is_dense() {
            self.alpha.index = (0..self.m)
                .filter(|&i| self.alpha.values[i] != 0.0)
                .map(|i| u32::try_from(i).expect("rows fit u32"))
                .collect();
            self.alpha.dense = false;
            self.alpha.dense_support = 0;
        }
    }

    /// Whether a pivot computed from its column (`col`) and from its row (`row`) agree. When
    /// they do not and the factorization has taken updates, it is rebuilt and `false` returned so
    /// the caller retries; a fresh factorization's disagreement is the basis's own conditioning,
    /// and the pivot stands.
    fn stable(&mut self, col: f64, row: f64) -> bool {
        if (col - row).abs() <= PIVOT_AGREE_TOL * (1.0 + row.abs()) || self.fresh {
            return true;
        }
        self.refactorizations += 1;
        if !self.lu.refactorize(&Columns {
            lp: self.lp,
            basis: &self.basis,
        }) {
            self.broken = true;
        }
        self.fresh = true;
        false
    }

    /// The tableau entry `(B⁻ᵀ e_p)ᵀ a_k` of basis position `p` and variable `k`.
    fn tableau_entry(&mut self, p: usize, k: usize) -> f64 {
        self.unit.clear();
        self.unit.values[p] = 1.0;
        self.unit
            .index
            .push(u32::try_from(p).expect("rows fit u32"));
        self.rho.clear();
        // This BTRAN's partial is the packed update's row eta when `p` leaves next.
        self.lu.arm_pivot_row_stash(p);
        self.lu.btran_sparse(&self.unit, &mut self.rho);
        if k < self.n {
            (self.lp.col_ptr[k]..self.lp.col_ptr[k + 1])
                .map(|q| self.lp.val[q] * self.rho.values[self.lp.row_idx[q]])
                .sum()
        } else {
            -self.rho.values[k - self.n]
        }
    }

    /// Replace the basic variable in position `leave` by `k`, whose column image is `alpha`.
    /// Returns whether the exchange stands; an exchange the factorization cannot take is undone.
    fn exchange(&mut self, leave: usize, k: usize) -> bool {
        let b = self.basis[leave];
        let col: Vec<(usize, f64)> = self
            .rhs
            .index
            .iter()
            .map(|&r| (r as usize, self.rhs.values[r as usize]))
            .collect();
        let ok = self.lu.update(leave, &self.alpha.values, &col);
        self.basis[leave] = k;
        self.pos[k] = leave;
        self.pos[b] = NONE;
        self.fresh = false;
        if !ok || self.lu.needs_refactorize() {
            self.refactorizations += 1;
            self.fresh = true;
            if self.lu.refactorize(&Columns {
                lp: self.lp,
                basis: &self.basis,
            }) {
                return true;
            }
            self.basis[leave] = b;
            self.pos[b] = leave;
            self.pos[k] = NONE;
            if !self.lu.refactorize(&Columns {
                lp: self.lp,
                basis: &self.basis,
            }) {
                self.broken = true;
            }
            return false;
        }
        true
    }

    /// Push the reduced cost of every basic variable in `vars` to zero.
    fn dual_push(
        &mut self,
        vars: &[usize],
        next: &mut usize,
        deadline: Option<std::time::Instant>,
    ) {
        let (n, m) = (self.n, self.m);
        let nt = n + m;
        let mut rho = SparseVec::zeros(m);
        let mut unit = SparseVec::zeros(m);
        let mut row = vec![0.0f64; nt];
        let mut touched: Vec<usize> = Vec::new();
        let mut in_row = vec![false; nt];
        let restrict: Vec<u8> = (0..nt).map(|k| self.sign_restrict(k)).collect();
        let mut idx = *next;
        while idx < vars.len() {
            *next = idx;
            if self.broken {
                return;
            }
            if idx.is_multiple_of(CLOCK_EVERY)
                && deadline.is_some_and(|d| std::time::Instant::now() >= d)
            {
                return;
            }
            let jb = vars[idx];
            idx += 1;
            let p = self.pos[jb];
            if p == NONE || self.z[jb] == 0.0 {
                continue;
            }
            // ρ = B⁻ᵀ e_p and the tableau row over the nonbasics.
            unit.clear();
            unit.values[p] = 1.0;
            unit.index.push(u32::try_from(p).expect("rows fit u32"));
            rho.clear();
            self.lu.arm_pivot_row_stash(p);
            self.lu.btran_sparse(&unit, &mut rho);
            let support: Vec<usize> = if rho.is_dense() {
                (0..m).filter(|&r| rho.values[r] != 0.0).collect()
            } else {
                rho.index.iter().map(|&r| r as usize).collect()
            };
            for &r in &support {
                let pr = rho.values[r];
                for q in self.csr_ptr[r]..self.csr_ptr[r + 1] {
                    let j = self.csr_col[q];
                    if self.pos[j] != NONE {
                        continue;
                    }
                    if !in_row[j] {
                        in_row[j] = true;
                        touched.push(j);
                    }
                    row[j] += pr * self.csr_val[q];
                }
                let lj = n + r;
                if self.pos[lj] == NONE {
                    if !in_row[lj] {
                        in_row[lj] = true;
                        touched.push(lj);
                    }
                    row[lj] -= pr;
                }
            }
            // The update is y += step·ρ, z −= step·row, z_jb −= step; a full step zeroes z_jb.
            let mut step = self.z[jb];
            let mut jn = NONE;
            for &j in &touched {
                let r = row[j];
                if r.abs() <= PIVOT_ZERO_TOL {
                    continue;
                }
                let zj = self.z[j];
                if restrict[j] & 1 != 0 && zj - step * r < -DUAL_FEAS_TOL {
                    step = (zj + DUAL_FEAS_TOL) / r;
                    jn = j;
                }
                if restrict[j] & 2 != 0 && zj - step * r > DUAL_FEAS_TOL {
                    step = (zj - DUAL_FEAS_TOL) / r;
                    jn = j;
                }
            }
            if jn != NONE {
                // Second pass: the largest entry among those that block within the step.
                jn = NONE;
                let mut best = PIVOT_ZERO_TOL;
                for &j in &touched {
                    let r = row[j];
                    if r.abs() <= best || (self.z[j] / r).abs() > step.abs() {
                        continue;
                    }
                    if (restrict[j] & 1 != 0 && step * r > 0.0)
                        || (restrict[j] & 2 != 0 && step * r < 0.0)
                    {
                        jn = j;
                        best = r.abs();
                    }
                }
            }
            let mut exchanged = false;
            if jn != NONE {
                // The update reuses this FTRAN's intermediate, as the simplex's does.
                self.lu.arm_spike_stash();
                self.ftran_column(jn);
                // The pivot read from the column and from the row must agree, or the
                // factorization has lost accuracy: refactor and push this variable again.
                if !self.stable(self.alpha.values[p], row[jn]) {
                    for &j in &touched {
                        row[j] = 0.0;
                        in_row[j] = false;
                    }
                    touched.clear();
                    idx -= 1;
                    continue;
                }
                if self.exchange(p, jn) {
                    exchanged = true;
                    self.dual_pivots += 1;
                    step = self.z[jn] / row[jn];
                }
            }
            if jn == NONE || exchanged {
                if step != 0.0 {
                    for &r in &support {
                        self.y[r] += step * rho.values[r];
                    }
                    for &j in &touched {
                        let mut zj = self.z[j] - step * row[j];
                        if restrict[j] & 1 != 0 {
                            zj = zj.max(0.0);
                        }
                        if restrict[j] & 2 != 0 {
                            zj = zj.min(0.0);
                        }
                        self.z[j] = zj;
                    }
                    self.z[jb] -= step;
                }
                if exchanged {
                    self.z[jn] = 0.0;
                } else {
                    self.z[jb] = 0.0;
                }
            }
            for &j in &touched {
                row[j] = 0.0;
                in_row[j] = false;
            }
            touched.clear();
        }
        *next = idx;
    }

    /// Push every nonbasic variable in `vars` that is off its bounds to its nearer bound.
    fn primal_push(
        &mut self,
        vars: &[usize],
        next: &mut usize,
        deadline: Option<std::time::Instant>,
    ) {
        let mut idx = *next;
        while idx < vars.len() {
            *next = idx;
            if self.broken {
                return;
            }
            if idx.is_multiple_of(CLOCK_EVERY)
                && deadline.is_some_and(|d| std::time::Instant::now() >= d)
            {
                return;
            }
            let jn = vars[idx];
            if self.pos[jn] != NONE || !self.off_bounds(jn) {
                idx += 1;
                continue;
            }
            let (l, u, xj) = (self.lo[jn], self.hi[jn], self.x[jn]);
            let move_to = match (l.is_finite(), u.is_finite()) {
                (true, true) => {
                    if xj - l <= u - xj {
                        l
                    } else {
                        u
                    }
                }
                (true, false) => l,
                (false, true) => u,
                (false, false) => 0.0,
            };
            // A full step puts x_jn at its bound: x_jn −= step, x_B += step·α.
            let mut step = xj - move_to;
            self.ftran_column(jn);
            let mut pblock = NONE;
            let mut at_lower = true;
            for &i in &self.alpha.index {
                let i = i as usize;
                let a = self.alpha.values[i];
                if a.abs() <= PIVOT_ZERO_TOL {
                    continue;
                }
                let b = self.basis[i];
                let xb = self.x[b];
                if xb + step * a < self.lo[b] - PRIMAL_FEAS_TOL {
                    step = (self.lo[b] - xb - PRIMAL_FEAS_TOL) / a;
                    pblock = i;
                    at_lower = true;
                }
                if xb + step * a > self.hi[b] + PRIMAL_FEAS_TOL {
                    step = (self.hi[b] - xb + PRIMAL_FEAS_TOL) / a;
                    pblock = i;
                    at_lower = false;
                }
            }
            if pblock != NONE {
                // Second pass: the largest entry among those that block within the step.
                pblock = NONE;
                let mut best = PIVOT_ZERO_TOL;
                for &i in &self.alpha.index {
                    let i = i as usize;
                    let a = self.alpha.values[i];
                    if a.abs() <= best {
                        continue;
                    }
                    let b = self.basis[i];
                    let xb = self.x[b];
                    if step * a < 0.0 && ((self.lo[b] - xb) / a).abs() <= step.abs() {
                        pblock = i;
                        at_lower = true;
                        best = a.abs();
                    }
                    if step * a > 0.0 && ((self.hi[b] - xb) / a).abs() <= step.abs() {
                        pblock = i;
                        at_lower = false;
                        best = a.abs();
                    }
                }
            }
            let mut jb = NONE;
            if pblock != NONE {
                let row_entry = self.tableau_entry(pblock, jn);
                if !self.stable(self.alpha.values[pblock], row_entry) {
                    continue;
                }
                // The cross-check's BTRAN retired the FTRAN's intermediate; solve the column
                // again for the update to reuse rather than rebuild it densely.
                self.lu.arm_spike_stash();
                self.ftran_column(jn);
                jb = self.basis[pblock];
                let a = self.alpha.values[pblock];
                // The column image is overwritten by a refactorization; keep the step first.
                let bound = if at_lower { self.lo[jb] } else { self.hi[jb] };
                let new_step = (bound - self.x[jb]) / a;
                if !self.exchange(pblock, jn) {
                    // The factorization refused the pivot; retry the push from the fresh one.
                    continue;
                }
                self.primal_pivots += 1;
                step = new_step;
            }
            if step != 0.0 {
                for k in 0..self.alpha.index.len() {
                    let i = self.alpha.index[k] as usize;
                    // After an exchange the entering variable holds position `pblock`; its own
                    // value is set below.
                    let b = if i == pblock { jb } else { self.basis[i] };
                    let v = (self.x[b] + step * self.alpha.values[i]).clamp(self.lo[b], self.hi[b]);
                    self.x[b] = v;
                }
                self.x[jn] -= step;
            }
            if jb != NONE {
                self.x[jb] = if at_lower { self.lo[jb] } else { self.hi[jb] };
            } else {
                self.x[jn] = move_to;
            }
            idx += 1;
        }
        *next = idx;
    }

    /// The bound and sign violations of the basic solution the final basis defines, against the
    /// pushes' own values.
    #[cfg(feature = "ipm-trace")]
    fn trace_optimality(&mut self, form: &IpmForm) {
        let (n, m) = (self.n, self.m);
        let mut work = vec![0.0; m];
        for k in 0..n + m {
            if self.pos[k] != NONE || self.x[k] == 0.0 {
                continue;
            }
            if k < n {
                for q in self.lp.col_ptr[k]..self.lp.col_ptr[k + 1] {
                    work[self.lp.row_idx[q]] -= self.lp.val[q] * self.x[k];
                }
            } else {
                work[k - n] += self.x[k];
            }
        }
        let mut xb = vec![0.0; m];
        self.lu.ftran(&work, &mut xb);
        let (mut pviol, mut pdiff) = (0.0f64, 0.0f64);
        for i in 0..m {
            let b = self.basis[i];
            pviol = pviol.max((self.lo[b] - xb[i]).max(xb[i] - self.hi[b]));
            pdiff = pdiff.max((xb[i] - self.x[b]).abs());
        }
        let cost = |k: usize| {
            if k < n {
                form.sign * self.lp.obj[k]
            } else {
                0.0
            }
        };
        let cb: Vec<f64> = (0..m).map(|i| cost(self.basis[i])).collect();
        let mut y = vec![0.0; m];
        self.lu.btran(&cb, &mut y);
        let (mut dviol, mut ddiff, mut nviol) = (0.0f64, 0.0f64, 0usize);
        for k in 0..n + m {
            if self.pos[k] != NONE || self.lo[k] == self.hi[k] {
                continue;
            }
            let d = if k < n {
                let mut t = cost(k);
                for q in self.lp.col_ptr[k]..self.lp.col_ptr[k + 1] {
                    t -= self.lp.val[q] * y[self.lp.row_idx[q]];
                }
                t
            } else {
                y[k - n]
            };
            ddiff = ddiff.max((d - self.z[k]).abs());
            let r = self.sign_restrict(k);
            let v = if r & 1 != 0 && d < 0.0 { -d } else { 0.0 }.max(if r & 2 != 0 && d > 0.0 {
                d
            } else {
                0.0
            });
            if v > 1e-7 {
                nviol += 1;
            }
            dviol = dviol.max(v);
        }
        eprintln!(
            "ipm-trace: complementary basis: primal violation {pviol:.2e} (x_B off the pushes' \
             by {pdiff:.2e}), dual violation {dviol:.2e} on {nviol} (z off by {ddiff:.2e})"
        );
    }

    /// The basis statement einheit's warm start takes.
    fn statuses(&self) -> Vec<BasisStatus> {
        (0..self.n + self.m)
            .map(|k| {
                if self.pos[k] != NONE {
                    return BasisStatus::Basic;
                }
                let (l, u, x) = (self.lo[k], self.hi[k], self.x[k]);
                match (l.is_finite(), u.is_finite()) {
                    (false, false) => BasisStatus::NonbasicFree,
                    (true, false) => BasisStatus::NonbasicLower,
                    (false, true) => BasisStatus::NonbasicUpper,
                    (true, true) => {
                        if l == u {
                            if self.z[k] >= 0.0 {
                                BasisStatus::NonbasicLower
                            } else {
                                BasisStatus::NonbasicUpper
                            }
                        } else if x - l <= u - x {
                            BasisStatus::NonbasicLower
                        } else {
                            BasisStatus::NonbasicUpper
                        }
                    }
                }
            })
            .collect()
    }
}
