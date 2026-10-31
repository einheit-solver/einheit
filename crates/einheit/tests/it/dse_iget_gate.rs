//! **iget/iset conversion — the DSE-recurrence coverage gate (batch-2).**
//!
//! Batch-2 of the Unchecked indexing on the hot paths — Einheit's inner loops (LU factorize/solve, pricing) use bounds-check-free indexing by design, verified safe by construction rather than by a runtime check. campaign converts the bounds-checked `[i]` get/set in the
//! **dual steepest-edge recurrence** (`simplex/dse.rs`) to the debug-checked
//! [`IndexUnchecked`](einheit::lp::unchecked::IndexUnchecked) accessors: the Forrest–Goldfarb rank-1
//! sweep in [`dse_update`] (`col[p]`, `dse_weight[p]`, `dse_weight[i]`, `tau[i]`) and the exact
//! whole-vector refresh in [`recompute_dse_weights`] (`dse_weight[i]`). Every index is in range by
//! construction — `col` (`= B⁻¹a_q`, `vec![0.0; m]`), `dse_weight` (`vec![1.0; m]`), and
//! `dse_tau.values` (`SparseVec::zeros(m)`) are all length `m`, and the sweep counter runs
//! `0..col.len() == m`.
//!
//! The conversion is **semantics-preserving** (`iget` reads/`iset` writes the exact same value as
//! `[i]`, only the *release* range check is removed), so the wall-scale byte-identity proof is the
//! `refactor-gate` fingerprint. This gate is the **new-UB-surface** arm the batch needs
//! *before* merge (a `[i]`→unchecked conversion is genuinely new UB surface — see
//! `unchecked-index-conversion-merge-gate`):
//!
//! * a **same-optimum** arm — DSE (which exercises the converted recurrence every pivot) reaches the
//!   same `Optimal` objective as the two independent oracles (dual+Dantzig, primal), feasible; and
//! * a **non-vacuity** arm — a forced exact-recompute (`recompute_interval = Some(1)`) *actually
//!   fires* (`dse_recomputes > 0`, `assert_lever_fired`), so the converted `recompute_dse_weights`
//!   `iset` is provably taken and the same-optimum claim is not about a run that never recomputed; and
//! * a **positive-edge** arm — the converted `positive_edge_refresh` sites (`status`/`dual_d`/`cols`/
//!   the `agg`/`wdual` row-space buffers). Positive-edge is default-on in the carry and its
//!   refresh fires on the **first** dual iteration (`positive_edge_next_refresh` starts at 0), so an
//!   armed solve provably executes that path; it must reach the same optimum as positive-edge-off.
//!
//! All three tests are **tiny and dual-feasible** so they run under the Miri interpreter: the batch's
//! Miri gate is `just miri-gate --min-tests 3 -- -p einheit --test dse_iget_gate`, which panics
//! loudly (debug `debug_assert!`) on any out-of-range converted access and proves no UB on the path.
//! Presolve is pinned **off** so the reduced model never shadows the DSE recurrence under test.

use crate::common;

use common::{OPT_TOL, assert_close, assert_feasible_and_consistent, assert_lever_fired};
use einheit::lp::simplex::{
    Driver, DseConfig, DualConfig, EdgeWeightMode, Options, PositiveEdgeConfig, PresolveMode, solve,
};
use einheit::lp::solution::{Solution, Status};
use einheit::model::{Lp, Sense};

/// Assemble an `Lp` from dense rows `lo ≤ coeffs·x ≤ hi` and per-column boxes (CSC) — the same shape
/// as the sibling `dse_weight_rot_gate` / `dual_driver_gate` builders.
fn build(
    sense: Sense,
    obj: &[f64],
    col_bounds: &[(f64, f64)],
    rows: &[(Vec<f64>, f64, f64)],
) -> Lp {
    let n = obj.len();
    let m = rows.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut val = Vec::new();
    for j in 0..n {
        for (i, (coeffs, _, _)) in rows.iter().enumerate() {
            if coeffs[j] != 0.0 {
                row_idx.push(i);
                val.push(coeffs[j]);
            }
        }
        col_ptr[j + 1] = row_idx.len();
    }
    Lp {
        name: "dse-iget-gate".into(),
        sense,
        obj: obj.to_vec(),
        obj_offset: 0.0,
        col_ptr,
        row_idx,
        val,
        col_lower: col_bounds.iter().map(|b| b.0).collect(),
        col_upper: col_bounds.iter().map(|b| b.1).collect(),
        row_lower: rows.iter().map(|r| r.1).collect(),
        row_upper: rows.iter().map(|r| r.2).collect(),
        col_type: Vec::new(),
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("c{i}")).collect(),
    }
}

/// A 3-row, all-`≥` demand LP (each `≥` stored negated as a `≤` row): costs `≥ 0` with `≤` rows makes
/// the slack basis **dual-feasible / primal-infeasible**, so the dual simplex pivots off the origin
/// to feasibility — several accepted DSE pivots, so the rank-1 sweep runs over multiple rows (`i ≠ p`)
/// and a `recompute_interval = Some(1)` refresh fires. `min 2x0 + 3x1 + x2` s.t. `x0+x1+x2 ≥ 5`,
/// `2x0+x2 ≥ 4`, `x1+2x2 ≥ 6`, `x ≥ 0`.
fn demand_lp() -> Lp {
    build(
        Sense::Minimize,
        &[2.0, 3.0, 1.0],
        &[(0.0, f64::INFINITY); 3],
        &[
            (vec![-1.0, -1.0, -1.0], f64::NEG_INFINITY, -5.0),
            (vec![-2.0, 0.0, -1.0], f64::NEG_INFINITY, -4.0),
            (vec![0.0, -1.0, -2.0], f64::NEG_INFINITY, -6.0),
        ],
    )
}

/// Dual + steepest-edge, presolve off, with the DSE `smart_refresh` (and the fixed `recompute_interval`
/// probe) explicitly controlled — every other tolerance/cap is `Options::default()`.
fn dual_dse(lp: &Lp, recompute_interval: Option<u64>) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual: DualConfig {
                dse: DseConfig {
                    // Pin the recompute schedule to the fixed-interval probe alone: `smart_refresh`
                    // off means the ONLY recompute path is `recompute_interval`, so OFF (`None`)
                    // records zero recomputes — the clean `assert_lever_fired` control.
                    smart_refresh: false,
                    sustain: false,
                    recompute_interval,
                    ..DseConfig::default()
                },
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// Dual + steepest-edge with positive-edge explicitly armed/disarmed (psi 0.5, the override-preference
/// config), presolve off — for the positive_edge_refresh coverage arm.
fn dual_dse_pe(lp: &Lp, pe_enabled: bool) -> Solution {
    solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualSteepestEdge,
            dual: DualConfig {
                positive_edge: PositiveEdgeConfig {
                    enabled: pe_enabled,
                    psi: Some(0.5),
                },
                ..DualConfig::default()
            },
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    )
}

/// Dual + Dantzig (no edge weights — an independent leaving rule) and the primal driver, both presolve
/// off: the two same-optimum oracles.
fn dantzig_and_primal(lp: &Lp) -> (Solution, Solution) {
    let dantzig = solve(
        lp,
        &Options {
            driver: Driver::Dual,
            edge_weight: EdgeWeightMode::DualDantzig,
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    let primal = solve(
        lp,
        &Options {
            presolve: PresolveMode::Off,
            ..Options::default()
        },
    );
    (dantzig, primal)
}

/// **Same-optimum — the `dse_update` sweep.** The dual steepest-edge solve runs the converted
/// Forrest–Goldfarb rank-1 recurrence (`col.iget(p)` / `dse_weight.iget(p)` / the `i ≠ p` sweep over
/// `dse_weight.iget(i)` + `tau.iget(i)` + `dse_weight.iset(i, …)`) on every accepted pivot, and must
/// reach the same `Optimal` objective as dual+Dantzig and as the primal oracle, feasible. A converted
/// index that ever left `0..m` would panic in this debug/Miri build at the offending accessor (the
/// `debug_assert!`), never reach here as a wrong answer.
#[test]
fn dse_recurrence_sweep_reaches_same_optimum() {
    let lp = demand_lp();
    let dse = dual_dse(&lp, None);
    let (dantzig, primal) = dantzig_and_primal(&lp);

    assert_eq!(
        dse.status,
        Status::Optimal,
        "dual+DSE must reach Optimal (a converted OOB index panics at the accessor, not here)"
    );
    assert_eq!(
        dantzig.status,
        Status::Optimal,
        "dual+Dantzig oracle Optimal"
    );
    assert_eq!(primal.status, Status::Optimal, "primal oracle Optimal");
    assert_close(
        dse.objective,
        dantzig.objective,
        OPT_TOL,
        "DSE-recurrence optimum vs dual+Dantzig oracle",
    );
    assert_close(
        dse.objective,
        primal.objective,
        OPT_TOL,
        "DSE-recurrence optimum vs primal oracle",
    );
    assert_feasible_and_consistent(&lp, &dse);
}

/// **Non-vacuity — the `recompute_dse_weights` refresh.** With `recompute_interval = Some(1)` the DSE
/// loop calls the converted exact whole-vector recompute (`dse_weight.iset(i, exact.max(…))` over
/// `0..m`) on every accepted pivot, so it **provably fires** (`dse_recomputes > 0`) while the `None`
/// control never recomputes (`== 0`) — `assert_lever_fired` pins both, so the converted refresh path
/// is genuinely taken and the same-optimum check is non-trivial. The forced-recompute run must still
/// reach the same optimum as the no-recompute run (a recompute changes the pivot sequence, never the
/// optimum) and stay feasible.
#[test]
fn dse_forced_recompute_reaches_same_optimum() {
    let lp = demand_lp();
    let on = dual_dse(&lp, Some(1));
    let off = dual_dse(&lp, None);

    assert_eq!(
        on.status,
        Status::Optimal,
        "dual+DSE + forced recompute must reach Optimal"
    );
    assert_eq!(off.status, Status::Optimal, "dual+DSE no-recompute Optimal");
    // The converted `recompute_dse_weights` `iset` is actually executed (ON) and never on the control
    // (OFF) — the same-optimum claim below is not vacuously about a run that never recomputed.
    assert_lever_fired(
        on.dse_recomputes,
        off.dse_recomputes,
        "DSE forced exact recompute (recompute_interval = Some(1))",
    );
    assert_close(
        on.objective,
        off.objective,
        OPT_TOL,
        "DSE forced-recompute optimum vs no-recompute (a recompute changes the path, not the optimum)",
    );
    assert_feasible_and_consistent(&lp, &on);
}

/// **Coverage — the positive_edge_refresh converted sites.** Positive-edge is default-on in the carry
/// and its compatibility-partition rebuild fires on the FIRST dual iteration
/// (`positive_edge_next_refresh` starts at 0, so `iters >= next_refresh` triggers it at iter 0), so an
/// armed dual+DSE solve provably executes the converted `positive_edge_refresh` accessors —
/// `status.iget(j)` / `dual_d.iget(j)` over `0..ntot`, `cols.iref(j)`, `agg.iget_mut(row)` (a
/// model-validated CSC row id `< m`), and `wdual.iget(i)` over `0..m`. Positive-edge armed must reach
/// the same optimum as positive-edge-off (pure DSE) and the oracles, feasible; a converted OOB index in
/// the refresh would panic at the accessor under debug/Miri, never surface as a wrong answer here.
#[test]
fn positive_edge_refresh_reaches_same_optimum() {
    let lp = demand_lp();
    let on = dual_dse_pe(&lp, true);
    let off = dual_dse_pe(&lp, false);
    let (dantzig, primal) = dantzig_and_primal(&lp);

    assert_eq!(
        on.status,
        Status::Optimal,
        "dual+DSE + positive-edge armed must reach Optimal"
    );
    assert_close(
        on.objective,
        off.objective,
        OPT_TOL,
        "positive-edge armed vs off optimum (a compatibility preference changes the path, not the optimum)",
    );
    assert_close(
        on.objective,
        dantzig.objective,
        OPT_TOL,
        "positive-edge optimum vs dual+Dantzig oracle",
    );
    assert_close(
        on.objective,
        primal.objective,
        OPT_TOL,
        "positive-edge optimum vs primal oracle",
    );
    assert_feasible_and_consistent(&lp, &on);
}
