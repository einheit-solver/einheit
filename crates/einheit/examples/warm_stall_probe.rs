//! Warm re-solve chain probe: cold-solve a root LP, then warm re-solve a chain of bound changes
//! level by level from each parent's optimal basis — the shape a dive produces — with a wall
//! deadline on every warm solve and every per-solve observable printed, so a non-converging warm
//! re-solve can be characterised without waiting for the iteration cap.
//!
//! Usage: `cargo run --release --example warm_stall_probe -- <root.mps> <secs> <col:lo:hi>... [--cold]
//! [--save-basis <file>] [--load-basis <file>]`
//!
//! Level k warm-starts from level k-1's basis with the first k changes applied (absolute bounds).
//! `--cold` additionally solves the deepest node cold under the same deadline. `--save-basis`
//! writes the deepest OPTIMAL warm level's basis (one status char per variable); `--load-basis`
//! skips the root solve and the levels before the last, warm-starting the last change from the
//! file's basis (the parent basis of the deepest level).
//!
//! Pure measurement tooling — not part of the solver.

use std::time::Instant;

use einheit::lp::scaling::{GeometricMean, Scaler, Scaling};
use einheit::lp::{
    BasisStatus, Driver, Options, PresolveMode, Solution, Status, WarmStart, reoptimize, solve,
};
use einheit::model::mps;

fn basis_to_text(b: &[BasisStatus]) -> String {
    b.iter()
        .map(|s| match s {
            BasisStatus::Basic => 'B',
            BasisStatus::NonbasicLower => 'L',
            BasisStatus::NonbasicUpper => 'U',
            BasisStatus::NonbasicFree => 'F',
        })
        .collect()
}

fn basis_from_text(t: &str) -> Vec<BasisStatus> {
    t.trim()
        .chars()
        .map(|c| match c {
            'B' => BasisStatus::Basic,
            'L' => BasisStatus::NonbasicLower,
            'U' => BasisStatus::NonbasicUpper,
            'F' => BasisStatus::NonbasicFree,
            other => panic!("bad basis char {other:?}"),
        })
        .collect()
}

fn report(tag: &str, s: &Solution, wall: f64) {
    println!(
        "{tag}: status={:?} stop={:?} obj={:.12e} iters={} wall_s={:.3} refacts={} singular_repairs={} \
         ph1={} dual={} primal2={} perturb_basic={} bflip_perturb={} cost_shifts={} \
         recompute_flips={} recompute_perturbations={} \
         other_refacts={} residual_refacts={} escalations={}",
        s.status,
        s.stop_reason,
        s.objective,
        s.iters,
        wall,
        s.refactorizes,
        s.singular_repairs,
        s.phases.phase1.iters,
        s.phases.dual_loop.iters,
        s.phases.primal2.iters,
        s.perturb_basic_applied,
        s.perturb_bound_flip_applied,
        s.dual_entering_cost_shifts,
        s.dual_recompute_flips,
        s.dual_recompute_perturbations,
        s.other_refactorizes,
        s.residual_refactorizes,
        s.pivot_threshold_escalations,
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = &args[0];
    let secs: f64 = args[1].parse().expect("secs");
    let want_cold = args.iter().any(|a| a == "--cold");
    // `--scale`: run the whole chain on the geometric-mean-scaled model (the conditioning gate
    // lifted), bound changes scaled by the column factor — the cold path's numerics on the warm
    // path. `--scale-gated` keeps the gate (the carry's cold-solve scaling decision).
    let want_scale = args.iter().any(|a| a == "--scale" || a == "--scale-gated");
    let scale_gated = args.iter().any(|a| a == "--scale-gated");
    let flag_value = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let save_basis = flag_value("--save-basis");
    let load_basis = flag_value("--load-basis");
    let mut skip_next = false;
    let changes: Vec<(usize, f64, f64)> = args[2..]
        .iter()
        .filter(|a| {
            if skip_next {
                skip_next = false;
                return false;
            }
            if *a == "--save-basis" || *a == "--load-basis" {
                skip_next = true;
                return false;
            }
            !a.starts_with("--")
        })
        .map(|a| {
            let mut it = a.split(':');
            let col = it.next().unwrap().parse().expect("col");
            let lo = it.next().unwrap().parse().expect("lo");
            let hi = it.next().unwrap().parse().expect("hi");
            (col, lo, hi)
        })
        .collect();

    let text = std::fs::read_to_string(path).expect("read instance");
    let raw = mps::parse_mps(&text).expect("parse MPS");
    let (lp, scaling) = if want_scale {
        let scaler = if scale_gated {
            GeometricMean::new()
        } else {
            GeometricMean::ungated()
        };
        let scaling = scaler.compute(&raw);
        println!(
            "scaling: identity={} row=[{:.3e},{:.3e}] col=[{:.3e},{:.3e}]",
            scaling.is_identity(),
            scaling.row.iter().cloned().fold(f64::INFINITY, f64::min),
            scaling.row.iter().cloned().fold(0.0, f64::max),
            scaling.col.iter().cloned().fold(f64::INFINITY, f64::min),
            scaling.col.iter().cloned().fold(0.0, f64::max),
        );
        (scaling.apply(&raw), scaling)
    } else {
        let (m, n) = (raw.num_rows(), raw.num_cols());
        (raw, Scaling::identity(m, n))
    };
    let changes: Vec<(usize, f64, f64)> = changes
        .into_iter()
        .map(|(j, lo, hi)| (j, lo / scaling.col[j], hi / scaling.col[j]))
        .collect();
    // presolve off: the warm entry takes the caller's model space, so the root basis must be
    // stated over the raw model's n + m variables.
    let opts = Options {
        driver: Driver::Dual,
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let warm_opts = Options {
        time_limit: Some(secs),
        ..opts.clone()
    };
    let (mut parent_basis, first_level) = if let Some(path) = &load_basis {
        let text = std::fs::read_to_string(path).expect("read basis");
        (basis_from_text(&text), changes.len())
    } else {
        let t0 = Instant::now();
        let root = solve(&lp, &opts);
        report("root", &root, t0.elapsed().as_secs_f64());
        println!("root: scaling_applied={}", root.scaling_applied);
        assert_eq!(root.status, Status::Optimal);
        (root.var_status, 1)
    };
    for k in first_level..=changes.len() {
        let t0 = Instant::now();
        let child = reoptimize(
            &lp,
            &WarmStart {
                basis: &parent_basis,
                bound_changes: &changes[..k],
            },
            &warm_opts,
        );
        report(&format!("warm d{k}"), &child, t0.elapsed().as_secs_f64());
        if child.status != Status::Optimal {
            break;
        }
        if let Some(path) = &save_basis {
            std::fs::write(path, basis_to_text(&child.var_status)).expect("write basis");
        }
        parent_basis = child.var_status;
    }

    if want_cold {
        let mut node = lp.clone();
        for &(col, lo, hi) in &changes {
            node.col_lower[col] = lo;
            node.col_upper[col] = hi;
        }
        let t0 = Instant::now();
        let cold = solve(&node, &warm_opts);
        report("cold deepest", &cold, t0.elapsed().as_secs_f64());
    }
}
