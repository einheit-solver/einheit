//! **Repair walk** of fix-propagate-repair (Salvagnin, Roberti & Fischetti 2025, §5): when a
//! fixing of fix-and-propagate ([`crate::mip::fixprop`]) leaves a row violated, shift the intervals of
//! columns already fixed until every row holds again, instead of undoing the fixing.
//!
//! The walk works on the partial assignment the box encodes. A row's violation is read from its
//! minimum and maximum activity over the box, `V_i = max{(L_i − max_i)+, (min_i − U_i)+}`, the
//! activities propagation reasons on. A move shifts one column's whole interval `[l, u]` to
//! `[l + s, u + s]` inside the model's bounds: a fixed column moves to another value, and a
//! column propagation had narrowed moves with its interval, so a fixing whose consequences
//! contradict can be changed along with them. Widening is never a move, or the walk would only
//! undo fixings.
//!
//! Each step is WalkSAT's (Selman, Kautz & Cohen 1994), generalised to linear rows: pick a
//! violated row at random; its candidates are the columns whose shift lowers that row's
//! violation, each shifted by the least amount that meets the row's side (clipped to the model's
//! bounds); a candidate's damage is the violation it adds to every other row, improvements
//! ignored. A zero-damage candidate is taken at random; otherwise, with probability
//! [`NOISE`], any candidate at random, and else the one of least damage. The walk keeps the box of
//! least total violation it passed through and returns to it.

use crate::lp::Model;

use crate::mip::propagate::{Propagator, RowView, Tolerances};

/// Steps one repair walk may take: the paper's limit, since the walk runs at every contradiction.
pub const STEPS: usize = 200;

/// The probability of a random candidate when none is free of damage: the paper's `p`.
pub const NOISE: f64 = 0.75;

/// The walk's state, sized once for a model and reused across calls: every row's activity range
/// over the box being repaired, its violation, the violated rows, and a candidate buffer.
#[derive(Debug)]
pub struct Repair {
    /// Finite parts of each row's minimum and maximum activity.
    min: Vec<f64>,
    max: Vec<f64>,
    /// Unbounded contributions to each side.
    inf_min: Vec<u32>,
    inf_max: Vec<u32>,
    /// Each row's violation over the box, `0` within tolerance.
    viol: Vec<f64>,
    /// The violated rows, and each row's position in that list (`u32::MAX` when it holds).
    violated: Vec<u32>,
    pos: Vec<u32>,
    /// One step's candidates: column, shift, damage.
    cands: Vec<(u32, f64, f64)>,
    rng: u64,
    /// Steps taken, over the walk's life.
    pub steps: u64,
}

/// What one call did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Repaired {
    /// Every row holds in the box the walk returned to.
    Feasible,
    /// The walk ended with rows still violated, the box restored to the least violation it saw.
    Violated,
}

/// A term's contribution to a row's minimum and maximum activity, `None` when unbounded.
fn terms(a: f64, l: f64, h: f64) -> (Option<f64>, Option<f64>) {
    let (bmin, bmax) = if a > 0.0 { (l, h) } else { (h, l) };
    (
        bmin.is_finite().then_some(a * bmin),
        bmax.is_finite().then_some(a * bmax),
    )
}

/// A row's violation from its activity range and sides; a side with an unbounded activity cannot
/// be violated, and a violation within the feasibility tolerance counts as none.
fn violation(min: f64, max: f64, inf_min: u32, inf_max: u32, lo: f64, hi: f64, feas: f64) -> f64 {
    let mut v = 0.0;
    if hi.is_finite() && inf_min == 0 && min - hi > feas * hi.abs().max(1.0) {
        v += min - hi;
    }
    if lo.is_finite() && inf_max == 0 && lo - max > feas * lo.abs().max(1.0) {
        v += lo - max;
    }
    v
}

impl Repair {
    /// A walk for a model of `m` rows, its random choices drawn from `seed`.
    #[must_use]
    pub fn new(m: usize, seed: u64) -> Self {
        Repair {
            min: vec![0.0; m],
            max: vec![0.0; m],
            inf_min: vec![0; m],
            inf_max: vec![0; m],
            viol: vec![0.0; m],
            violated: Vec::new(),
            pos: vec![u32::MAX; m],
            cands: Vec::new(),
            rng: seed | 1,
            steps: 0,
        }
    }

    fn next(&mut self) -> u64 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        self.rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) < p
    }

    fn set_viol(&mut self, i: usize, v: f64) {
        self.viol[i] = v;
        let listed = self.pos[i] != u32::MAX;
        if v > 0.0 && !listed {
            self.pos[i] = u32::try_from(self.violated.len()).expect("row index outgrew u32");
            self.violated
                .push(u32::try_from(i).expect("row index outgrew u32"));
        } else if v == 0.0 && listed {
            let at = self.pos[i] as usize;
            let last = self.violated.pop().expect("a listed row is in the list");
            if last as usize != i {
                self.violated[at] = last;
                self.pos[last as usize] = self.pos[i];
            }
            self.pos[i] = u32::MAX;
        }
    }

    /// Read every row's activity range and violation off `prop`'s box: one pass over the rows.
    fn load(&mut self, prop: &Propagator<'_>, model: &Model, rows: &RowView, feas: f64) {
        for &i in &self.violated {
            self.pos[i as usize] = u32::MAX;
        }
        self.violated.clear();
        let (lo, hi) = (prop.lower(), prop.upper());
        for i in 0..model.num_rows() {
            let (cols, vals) = rows.row(i);
            let (mut mn, mut mx, mut imn, mut imx) = (0.0, 0.0, 0, 0);
            for (&j, &a) in cols.iter().zip(vals) {
                let (tmin, tmax) = terms(a, lo[j as usize], hi[j as usize]);
                match tmin {
                    Some(t) => mn += t,
                    None => imn += 1,
                }
                match tmax {
                    Some(t) => mx += t,
                    None => imx += 1,
                }
            }
            self.min[i] = mn;
            self.max[i] = mx;
            self.inf_min[i] = imn;
            self.inf_max[i] = imx;
            let v = violation(
                mn,
                mx,
                imn,
                imx,
                model.row_lower[i],
                model.row_upper[i],
                feas,
            );
            self.viol[i] = 0.0;
            self.set_viol(i, v);
        }
    }

    /// Row `k`'s violation were column `j` (coefficient `a`, box `[l, h]`) shifted by `s`.
    #[allow(clippy::too_many_arguments)]
    fn shifted_viol(
        &self,
        model: &Model,
        k: usize,
        a: f64,
        l: f64,
        h: f64,
        s: f64,
        feas: f64,
    ) -> f64 {
        let (omin, omax) = terms(a, l, h);
        let (nmin, nmax) = terms(a, l + s, h + s);
        let (mut mn, mut mx, mut imn, mut imx) =
            (self.min[k], self.max[k], self.inf_min[k], self.inf_max[k]);
        match omin {
            Some(t) => mn -= t,
            None => imn -= 1,
        }
        match nmin {
            Some(t) => mn += t,
            None => imn += 1,
        }
        match omax {
            Some(t) => mx -= t,
            None => imx -= 1,
        }
        match nmax {
            Some(t) => mx += t,
            None => imx += 1,
        }
        violation(
            mn,
            mx,
            imn,
            imx,
            model.row_lower[k],
            model.row_upper[k],
            feas,
        )
    }

    /// The least shift of column `j` (coefficient `a` in the violated row `i`, box `[l, h]`) that
    /// meets `i`'s violated side, clipped to the model's bounds; `0` when the column cannot move
    /// that way. An integer column's shift is rounded away from zero, the least integral shift
    /// that meets the side. (The paper's text rounds toward zero, which leaves a binary's
    /// half-step at zero and drops it from the candidates.)
    #[allow(clippy::too_many_arguments)]
    fn shift(
        &self,
        model: &Model,
        i: usize,
        j: usize,
        a: f64,
        l: f64,
        h: f64,
        tol: Tolerances,
    ) -> f64 {
        let hi = model.row_upper[i];
        let over = hi.is_finite()
            && self.inf_min[i] == 0
            && self.min[i] - hi > tol.feas * hi.abs().max(1.0);
        let mut s = if over {
            (hi - self.min[i]) / a
        } else {
            (model.row_lower[i] - self.max[i]) / a
        };
        if !s.is_finite() {
            return 0.0;
        }
        if model.is_integer(j) {
            s = if s > 0.0 {
                (s - tol.int).ceil()
            } else {
                (s + tol.int).floor()
            };
        }
        if s > 0.0 {
            if h.is_finite() {
                s = s.min(model.col_upper[j] - h);
            } else if model.col_upper[j].is_finite() {
                return 0.0;
            }
        } else if l.is_finite() {
            s = s.max(model.col_lower[j] - l);
        } else if model.col_lower[j].is_finite() {
            return 0.0;
        }
        if s.abs() <= tol.feas { 0.0 } else { s }
    }

    /// Walk `prop`'s box for at most `steps` moves and `work` nonzero visits, from a box with a
    /// violated row. The box is left at the least total violation the walk saw.
    pub fn run(
        &mut self,
        prop: &mut Propagator<'_>,
        model: &Model,
        rows: &RowView,
        tol: Tolerances,
        steps: usize,
        work: u64,
    ) -> Repaired {
        self.load(prop, model, rows, tol.feas);
        let mut spent = rows.nnz() as u64;
        let mut total: f64 = self.violated.iter().map(|&i| self.viol[i as usize]).sum();
        let mut best = (total, self.violated.is_empty(), prop.undo_mark());
        for _ in 0..steps {
            if self.violated.is_empty() || spent >= work {
                break;
            }
            self.steps += 1;
            let at = self.below(self.violated.len());
            let i = self.violated[at] as usize;
            self.cands.clear();
            let mut least = f64::INFINITY;
            let (cols, vals) = rows.row(i);
            for (&j, &a) in cols.iter().zip(vals) {
                let j = j as usize;
                let (l, h) = (prop.lower()[j], prop.upper()[j]);
                let s = self.shift(model, i, j, a, l, h, tol);
                if s == 0.0 || self.shifted_viol(model, i, a, l, h, s, tol.feas) >= self.viol[i] {
                    continue;
                }
                let mut damage = 0.0;
                for k in model.col_ptr[j]..model.col_ptr[j + 1] {
                    let (r, b) = (model.row_idx[k], model.val[k]);
                    if r == i || b == 0.0 {
                        continue;
                    }
                    let after = self.shifted_viol(model, r, b, l, h, s, tol.feas);
                    damage += (after - self.viol[r]).max(0.0);
                }
                spent += (model.col_ptr[j + 1] - model.col_ptr[j]) as u64;
                least = least.min(damage);
                self.cands.push((
                    u32::try_from(j).expect("column index outgrew u32"),
                    s,
                    damage,
                ));
            }
            spent += cols.len() as u64;
            if self.cands.is_empty() {
                continue;
            }
            let free = self.cands.iter().filter(|c| c.2 == 0.0).count();
            let pick = if free > 0 {
                let nth = self.below(free);
                self.cands
                    .iter()
                    .filter(|c| c.2 == 0.0)
                    .nth(nth)
                    .copied()
                    .expect("a free candidate")
            } else if self.chance(NOISE) {
                let at = self.below(self.cands.len());
                self.cands[at]
            } else {
                *self
                    .cands
                    .iter()
                    .find(|c| c.2 == least)
                    .expect("a least-damage candidate")
            };
            let (j, s) = (pick.0 as usize, pick.1);
            let (l, h) = (prop.lower()[j], prop.upper()[j]);
            prop.nb.shift(j, l + s, h + s);
            for k in model.col_ptr[j]..model.col_ptr[j + 1] {
                let (r, b) = (model.row_idx[k], model.val[k]);
                if b == 0.0 {
                    continue;
                }
                let after = self.shifted_viol(model, r, b, l, h, s, tol.feas);
                let (omin, omax) = terms(b, l, h);
                let (nmin, nmax) = terms(b, l + s, h + s);
                match omin {
                    Some(t) => self.min[r] -= t,
                    None => self.inf_min[r] -= 1,
                }
                match nmin {
                    Some(t) => self.min[r] += t,
                    None => self.inf_min[r] += 1,
                }
                match omax {
                    Some(t) => self.max[r] -= t,
                    None => self.inf_max[r] -= 1,
                }
                match nmax {
                    Some(t) => self.max[r] += t,
                    None => self.inf_max[r] += 1,
                }
                total += after - self.viol[r];
                self.set_viol(r, after);
            }
            spent += (model.col_ptr[j + 1] - model.col_ptr[j]) as u64;
            if self.violated.is_empty() || total < best.0 {
                best = (total, self.violated.is_empty(), prop.undo_mark());
            }
        }
        if prop.undo_mark() != best.2 {
            prop.nb.undo_to(best.2);
        }
        if best.1 {
            Repaired::Feasible
        } else {
            Repaired::Violated
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    /// The paper's example of why a repair shifts intervals, not values: binary x, continuous
    /// y ∈ [0, 10], x = 0 → y ≤ 3 (y − 7x ≤ 3) and x = 1 → y ≥ 6 (y − 6x ≥ 0), and a row x ≥ 1.
    /// With x forced to 1 over the box y ∈ [0, 3] that x = 0 had propagated, y − 6x ≥ 0 is
    /// violated by 3. Shifting x back to 0 breaks x ≥ 1; shifting y's interval up by 3, to
    /// [3, 6], breaks nothing, so the walk takes it and every row holds.
    #[test]
    fn a_narrowed_continuous_interval_shifts_with_its_fixing() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 10.0);
        b.add_constraint("off", &[(y, 1.0), (x, -7.0)], f64::NEG_INFINITY, 3.0);
        b.add_constraint("on", &[(y, 1.0), (x, -6.0)], 0.0, f64::INFINITY);
        b.add_constraint("force", &[(x, 1.0)], 1.0, f64::INFINITY);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary, VarType::Continuous];
        let rows = RowView::new(&lp);
        let mut prop = Propagator::new(&lp, &rows);
        prop.keep_undo();
        prop.load(&[]);
        prop.nb.shift(1, 0.0, 3.0);
        prop.nb.shift(0, 1.0, 1.0);
        let tol = Tolerances {
            feas: 1e-6,
            int: 1e-6,
        };
        let mut rep = Repair::new(lp.num_rows(), 1);
        let done = rep.run(&mut prop, &lp, &rows, tol, STEPS, u64::MAX);
        assert_eq!(done, Repaired::Feasible);
        assert_eq!((prop.lower()[0], prop.upper()[0]), (1.0, 1.0), "x stays");
        assert_eq!(
            (prop.lower()[1], prop.upper()[1]),
            (3.0, 6.0),
            "y's interval shifted"
        );
        assert_eq!(rep.steps, 1);
    }

    /// A walk that cannot repair returns to the box of least violation it saw: x + y = 1 and
    /// x + y = 2 over binaries fixed at 0 cannot both hold, and the walk ends with one row
    /// violated, the box at a point that violates only one of them by 1.
    #[test]
    fn a_walk_that_cannot_repair_keeps_its_least_violated_box() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("one", &[(x, 1.0), (y, 1.0)], 1.0, 1.0);
        b.add_constraint("two", &[(x, 1.0), (y, 1.0)], 2.0, 2.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let rows = RowView::new(&lp);
        let mut prop = Propagator::new(&lp, &rows);
        prop.keep_undo();
        prop.load(&[]);
        prop.nb.shift(0, 0.0, 0.0);
        prop.nb.shift(1, 0.0, 0.0);
        let tol = Tolerances {
            feas: 1e-6,
            int: 1e-6,
        };
        let mut rep = Repair::new(lp.num_rows(), 7);
        let done = rep.run(&mut prop, &lp, &rows, tol, STEPS, u64::MAX);
        assert_eq!(done, Repaired::Violated);
        let sum = prop.lower()[0] + prop.lower()[1];
        assert_eq!(sum, 1.0, "the box of least violation: one row off by 1");
    }
}
