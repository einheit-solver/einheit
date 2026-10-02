//! **Probing** on binary columns (Savelsbergh 1994, *Preprocessing and probing techniques for mixed
//! integer programming problems*; Achterberg 2007, *Constraint Integer Programming*, §10.6): fix a
//! binary to 0 and to 1 in turn, propagate the model's rows from each ([`crate::propagate`]), and
//! keep what holds whichever value it takes.
//!
//! * A side whose propagation proves the box empty fixes the binary to the other value, and that
//!   side's consequences become global.
//! * Both sides empty: no integer point exists, and the model is infeasible.
//! * A column both sides tighten keeps the union of its two boxes: every integer-feasible point
//!   has the binary at 0 or at 1, so it lies in one of them.
//!
//! The probes run on the root box, one binary after another, each on the bounds every earlier
//! probe established. The result is the model's bounds tightened: the search starts from them,
//! and every integer-feasible point of the model satisfies them. Propagation carries its own error
//! allowances ([`crate::propagate`]), so a probe tightens no more than exact arithmetic would.
//!
//! **Cost.** Each side spends at most [`SIDE_PASSES`] passes over the model's nonzeros, and all
//! probes together at most [`TOTAL_PASSES`]. Binaries are probed in order of how many rows they
//! sit in, most first, since those are the probes whose propagation reaches furthest. A side cut
//! off by its budget keeps what it derived, which is still implied by its value.

use einheit_lp::Lp;

use crate::propagate::{Infeasible, Propagate, Propagator, RowView, Tolerances};

/// Work one side of one probe may spend, in passes over the model's nonzeros. Provisional, not
/// fitted: a side propagates from one fixed column, and one pass of the matrix is far more than a
/// chain from one column usually needs.
pub const SIDE_PASSES: f64 = 1.0;

/// Work every probe together may spend, in passes over the model's nonzeros, at least
/// [`WORK_FLOOR`]. Provisional, not fitted: it bounds probing to a small multiple of what reading
/// the matrix costs, whatever the number of binaries.
pub const TOTAL_PASSES: f64 = 100.0;

/// The least work probing may spend, in row-nonzero visits: on a small model a few thousand visits
/// cost nothing, so the pass counts never stop it below this.
pub const WORK_FLOOR: u64 = 100_000;

/// Probing's work budget: what one side and all probes together may spend, in passes over the
/// model's nonzeros, and how many probes in a row may find nothing before probing stops.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeBudget {
    /// Passes one side of one probe may spend ([`SIDE_PASSES`] by default).
    pub side_passes: f64,
    /// Passes all probes together may spend, at least [`WORK_FLOOR`] visits ([`TOTAL_PASSES`] by
    /// default).
    pub total_passes: f64,
    /// Stop after this many probes in a row fix and tighten nothing; `None` never stops on that.
    pub stall: Option<usize>,
}

impl Default for ProbeBudget {
    fn default() -> Self {
        ProbeBudget {
            side_passes: SIDE_PASSES,
            total_passes: TOTAL_PASSES,
            stall: None,
        }
    }
}

/// What probing did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeReport {
    /// Whether probing ran ([`MipOptions::probing`](crate::MipOptions::probing)).
    pub ran: bool,
    /// Binaries probed on both sides.
    pub probed: usize,
    /// Binaries fixed because one side proved infeasible.
    pub fixed: usize,
    /// Other columns whose bounds both sides tightened.
    pub tightened: usize,
    /// Whether the total budget ran out before every binary was probed.
    pub budget_spent: bool,
    /// Whether probing stopped after [`ProbeBudget::stall`] probes in a row found nothing.
    pub stalled: bool,
    /// Whether probing proved the model infeasible.
    pub infeasible: bool,
}

impl ProbeReport {
    /// The report of a solve that did not probe.
    pub const OFF: ProbeReport = ProbeReport {
        ran: false,
        probed: 0,
        fixed: 0,
        tightened: 0,
        budget_spent: false,
        stalled: false,
        infeasible: false,
    };
}

/// Probe `lp`'s binaries under the verification tolerances `tol`, within `budget`.
/// `Ok(Some(model))` is `lp` with the bounds probing established; `Ok(None)` when it established
/// nothing.
///
/// # Errors
/// [`Infeasible`] when both sides of some binary, or the root propagation itself, prove the box
/// empty: the model has no integer-feasible point.
pub fn probe(
    lp: &Lp,
    tol: Tolerances,
    budget: &ProbeBudget,
    report: &mut ProbeReport,
) -> Result<Option<Lp>, Infeasible> {
    *report = ProbeReport {
        ran: true,
        ..ProbeReport::OFF
    };
    let rows = RowView::new(lp);
    let nnz = rows.nnz() as f64;
    let side_work = (budget.side_passes * nnz).ceil() as u64;
    let stall_limit = budget.stall;
    let mut budget = ((budget.total_passes * nnz).ceil() as u64).max(WORK_FLOOR);
    // Probes in a row that fixed and tightened nothing.
    let mut stall = 0usize;
    let mut prop = Propagator::new(lp, &rows);

    // The global trail: absolute `(col, lo, hi)` bounds, later entries win. It starts with what
    // propagating every row from the model's own bounds derives.
    let mut global: Vec<(usize, f64, f64)> = Vec::new();
    prop.load(&[]);
    prop.seed_all_rows();
    let mut work = budget;
    prop.linear.propagate(lp, &mut prop.nb, tol, &mut work)?;
    budget = work;
    prop.own_tightenings(&mut global);
    let mut lo = lp.col_lower.clone();
    let mut hi = lp.col_upper.clone();
    for &(j, l, h) in &global {
        lo[j] = l;
        hi[j] = h;
    }

    // Binaries, most rows first.
    let mut candidates: Vec<usize> = (0..lp.num_cols())
        .filter(|&j| lp.is_integer(j) && lo[j] == 0.0 && hi[j] == 1.0)
        .collect();
    candidates.sort_by_key(|&j| std::cmp::Reverse(lp.col_ptr[j + 1] - lp.col_ptr[j]));

    let mut down: Vec<(usize, f64, f64)> = Vec::new();
    let mut up: Vec<(usize, f64, f64)> = Vec::new();
    let mut seen = vec![usize::MAX; lp.num_cols()];
    for j in candidates {
        if budget == 0 {
            report.budget_spent = true;
            break;
        }
        if lo[j] != 0.0 || hi[j] != 1.0 {
            continue; // an earlier probe fixed it
        }
        if stall_limit.is_some_and(|k| stall >= k) {
            report.stalled = true;
            break;
        }
        let down_ok = side(
            &mut prop,
            lp,
            &mut global,
            j,
            0.0,
            tol,
            side_work,
            &mut budget,
            &mut down,
        );
        let up_ok = side(
            &mut prop,
            lp,
            &mut global,
            j,
            1.0,
            tol,
            side_work,
            &mut budget,
            &mut up,
        );
        report.probed += 1;
        let consequences = match (down_ok, up_ok) {
            (false, false) => {
                report.infeasible = true;
                return Err(Infeasible);
            }
            (false, true) => Some((1.0, &up)),
            (true, false) => Some((0.0, &down)),
            (true, true) => None,
        };
        if let Some((v, derived)) = consequences {
            // One side is impossible: the binary takes the other value, with all it implies.
            report.fixed += 1;
            stall = 0;
            global.push((j, v, v));
            lo[j] = v;
            hi[j] = v;
            for &(k, l, h) in derived {
                global.push((k, l, h));
                lo[k] = l;
                hi[k] = h;
            }
            continue;
        }
        // Both sides possible: a column both tightened keeps the union of its two boxes.
        let tightened_before = report.tightened;
        for (idx, &(k, _, _)) in down.iter().enumerate() {
            seen[k] = idx;
        }
        for &(k, l1, h1) in &up {
            let idx = seen[k];
            if idx == usize::MAX || idx >= down.len() || down[idx].0 != k {
                continue;
            }
            let (_, l0, h0) = down[idx];
            let (l, h) = (l0.min(l1), h0.max(h1));
            if l > lo[k] || h < hi[k] {
                let (l, h) = (l.max(lo[k]), h.min(hi[k]));
                global.push((k, l, h));
                lo[k] = l;
                hi[k] = h;
                report.tightened += 1;
            }
        }
        for &(k, _, _) in &down {
            seen[k] = usize::MAX;
        }
        if report.tightened == tightened_before {
            stall += 1;
        } else {
            stall = 0;
        }
    }

    if global.is_empty() {
        return Ok(None);
    }
    let mut model = lp.clone();
    model.col_lower = lo;
    model.col_upper = hi;
    Ok(Some(model))
}

/// Propagate the global box with column `j` fixed at `v`, spending at most `side_work` of
/// `budget`. `false` when the side proves the box empty; otherwise `out` holds the side's own
/// tightenings as absolute `(col, lo, hi)` bounds.
#[allow(clippy::too_many_arguments)]
fn side(
    prop: &mut Propagator<'_>,
    lp: &Lp,
    global: &mut Vec<(usize, f64, f64)>,
    j: usize,
    v: f64,
    tol: Tolerances,
    side_work: u64,
    budget: &mut u64,
    out: &mut Vec<(usize, f64, f64)>,
) -> bool {
    global.push((j, v, v));
    prop.load(global);
    global.pop();
    prop.seed_column(j);
    let mut work = side_work.min(*budget);
    let given = work;
    let result = prop.linear.propagate(lp, &mut prop.nb, tol, &mut work);
    *budget -= given - work;
    out.clear();
    if result.is_err() {
        return false;
    }
    prop.own_tightenings(out);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use einheit_lp::{LpBuilder, VarType};

    const TOL: Tolerances = Tolerances {
        feas: 1e-6,
        int: 1e-6,
    };

    fn probed(lp: &Lp) -> (Result<Option<Lp>, Infeasible>, ProbeReport) {
        let mut report = ProbeReport::OFF;
        let r = probe(lp, TOL, &ProbeBudget::default(), &mut report);
        (r, report)
    }

    /// x ≥ y and x + y ≤ 1, y binary, x continuous in [0, 1]. Propagating the rows from the
    /// model's bounds derives nothing, but y = 1 forces x ≥ 1 and then x + y ≥ 2: the side is
    /// impossible, and probing fixes y = 0.
    #[test]
    fn a_side_that_is_impossible_fixes_the_binary() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("cover", &[(x, 1.0), (y, -1.0)], 0.0, f64::INFINITY);
        b.add_constraint("pack", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        let (r, report) = probed(&lp);
        let m = r.unwrap().unwrap();
        assert_eq!((m.col_lower[1], m.col_upper[1]), (0.0, 0.0), "y fixed at 0");
        assert_eq!(
            (m.col_lower[0], m.col_upper[0]),
            (0.0, 1.0),
            "x keeps its box"
        );
        assert_eq!((report.probed, report.fixed), (1, 1));
    }

    /// z continuous in [0, 10], y binary: z − 6y ≤ 2 and z + 6y ≤ 10. Row by row, the model's
    /// bounds only give z ≤ 8. y = 0 gives z ≤ 2 and y = 1 gives z ≤ 4, so every feasible point
    /// has z ≤ 4: the union of the two sides, not their intersection (2).
    #[test]
    fn a_column_both_sides_bound_keeps_the_union() {
        let mut b = LpBuilder::new();
        let z = b.add_var("z", 0.0, 0.0, 10.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("low", &[(z, 1.0), (y, -6.0)], f64::NEG_INFINITY, 2.0);
        b.add_constraint("high", &[(z, 1.0), (y, 6.0)], f64::NEG_INFINITY, 10.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        let (r, report) = probed(&lp);
        let m = r.unwrap().unwrap();
        assert!(
            (m.col_upper[0] - 4.0).abs() < 1e-9,
            "z ≤ 4 from the union of the sides, got {}",
            m.col_upper[0]
        );
        assert_eq!(m.col_lower[0], 0.0);
        assert_eq!((m.col_lower[1], m.col_upper[1]), (0.0, 1.0), "y stays free");
        assert_eq!(report.tightened, 1);
    }

    /// Both sides of y impossible: x = y and x + y = 1 over binaries.
    /// A model where no probe finds anything stops after `stall` probes and says so; without a
    /// stall limit it probes every binary.
    #[test]
    fn a_run_of_empty_probes_stops_probing() {
        let mut b = LpBuilder::new();
        let x: Vec<_> = (0..6)
            .map(|k| b.add_var(format!("x{k}"), 1.0, 0.0, 1.0))
            .collect();
        // One loose row: no side of any probe is infeasible or tightens anything.
        let terms: Vec<_> = x.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint("loose", &terms, f64::NEG_INFINITY, 10.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 6];
        let mut report = ProbeReport::OFF;
        let budget = ProbeBudget {
            stall: Some(2),
            ..ProbeBudget::default()
        };
        assert!(probe(&lp, TOL, &budget, &mut report).unwrap().is_none());
        assert!(report.stalled);
        assert_eq!(report.probed, 2);
        let mut report = ProbeReport::OFF;
        assert!(
            probe(&lp, TOL, &ProbeBudget::default(), &mut report)
                .unwrap()
                .is_none()
        );
        assert!(!report.stalled);
        assert_eq!(report.probed, 6);
    }

    #[test]
    fn both_sides_impossible_is_infeasible() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("eq", &[(x, 1.0), (y, -1.0)], 0.0, 0.0);
        b.add_constraint("one", &[(x, 1.0), (y, 1.0)], 1.0, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let (r, report) = probed(&lp);
        assert!(r.is_err());
        assert!(report.infeasible);
    }

    /// A column only one side tightens keeps its box: x + y ≤ 1 with z free of both.
    #[test]
    fn a_column_only_one_side_bounds_keeps_its_box() {
        let mut b = LpBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("pack", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let (r, report) = probed(&lp);
        assert!(r.unwrap().is_none(), "nothing holds on both sides");
        assert_eq!((report.fixed, report.tightened), (0, 0));
        assert_eq!(report.probed, 2);
    }
}
