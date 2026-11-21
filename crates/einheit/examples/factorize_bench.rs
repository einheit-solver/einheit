//! **factorize-kernel micro-bench.** Times the from-scratch LU `refactorize` at our own
//! optimal basis (presolve-off, the carry engine config), reporting the min-of-N per-rebuild wall
//! and the fill `nnz(L)+nnz(U)`. Self-contained (no `.bas` needed) — the reusable before/after
//! harness for any factorize-kernel change (the dual-store rewrite, the column
//! store, a hyper-sparse routing tweak, …). Min-of-N (not average) so a ~10% kernel change clears
//! the scheduler-noise floor on a machine that runs one benchmark at a time.
//!
//! Usage: `cargo run --release --example factorize_bench -- <instance.mps> [name]`
//!
//! `EINHEIT_MARKOWITZ_LIMIT=<N|exact>` selects the Markowitz candidate limit for the
//! **timed** factorization; unset means the shipped exact unbounded search. Both arms are the same
//! binary, so no build difference can confound a ratio. The basis-finding solve stays exact
//! regardless — see the comment at its call site for why that matters.
//!
//! Pure measurement tooling — not part of the solver. Prints a machine-readable block to stdout.

use std::hint::black_box;
use std::time::Instant;

use einheit::lp::basis::{Basis, BasisColumns};
use einheit::lp::{Devex, Model, SparseLu, simplex};
use einheit::model::mps;

/// A [`BasisColumns`] over the raw `[A | −I]` column store and a chosen basic-variable list.
struct ColStore {
    cols: Vec<Vec<(usize, f64)>>,
    basis: Vec<usize>,
}

impl BasisColumns for ColStore {
    fn len(&self) -> usize {
        self.basis.len()
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        for &(row, val) in &self.cols[self.basis[i]] {
            f(row, val);
        }
    }
}

/// Build the `[A | −I]` column store for `lp`: structural columns from CSC, then one logical `−eᵢ`.
#[allow(clippy::needless_range_loop)]
fn build_col_store(lp: &Model) -> Vec<Vec<(usize, f64)>> {
    let n = lp.num_cols();
    let m = lp.num_rows();
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n + m];
    for j in 0..n {
        for k in lp.col_ptr[j]..lp.col_ptr[j + 1] {
            cols[j].push((lp.row_idx[k], lp.val[k]));
        }
    }
    for i in 0..m {
        cols[n + i].push((i, -1.0));
    }
    cols
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: factorize_bench <instance.mps> [name]");
        std::process::exit(2);
    }
    let mps_path = &args[0];
    let name = args.get(1).cloned().unwrap_or_else(|| mps_path.clone());

    // Optional Markowitz candidate limit, read from `EINHEIT_MARKOWITZ_LIMIT` so both
    // arms are the SAME binary — no build difference can confound the ratio. Unset or `exact` keeps
    // the shipped unbounded search. NOTE the cap changes the pivot ORDER, so unlike a byte-identical
    // layout lever the two arms legitimately produce different `fill`; the fill is reported per arm
    // precisely so that trade (search cost down, fill possibly up) is visible rather than assumed.
    let limit = match std::env::var("EINHEIT_MARKOWITZ_LIMIT") {
        Ok(v) if !v.is_empty() && !v.eq_ignore_ascii_case("exact") => {
            Some(v.parse::<usize>().unwrap_or_else(|_| {
                panic!("EINHEIT_MARKOWITZ_LIMIT must be an integer or `exact`, got {v:?}")
            }))
        }
        _ => None,
    };
    // The TIMED kernel arm: `EINHEIT_FACTORIZE_TIMED` selects the INVERT backend for the
    // timed factorization ONLY (via the explicit `invert_backend` seam). The basis-finding solve
    // below always runs the shipped carry, so every arm times the SAME basis — the matched-basis
    // discipline, for the same reason the candidate limit is timed-arm-only. The process-wide
    // `EINHEIT_FACTORIZE` is refused outright: its once-per-process read would flip the
    // basis-finding solve too, and each arm would silently time a different basis.
    if std::env::var_os("EINHEIT_FACTORIZE").is_some() {
        eprintln!(
            "factorize_bench: EINHEIT_FACTORIZE is set — use EINHEIT_FACTORIZE_TIMED instead \
             (the process-wide selector would flip the basis-finding solve and break the \
             matched-basis discipline)"
        );
        std::process::exit(2);
    }
    let timed_backend = std::env::var("EINHEIT_FACTORIZE_TIMED").ok();
    let new_lu = |m: usize| {
        let lu = match limit {
            Some(k) => SparseLu::with_search_limit(m, k),
            None => SparseLu::new(m),
        };
        match timed_backend.as_deref() {
            Some(name) => lu.invert_backend(name).unwrap_or_else(|| {
                panic!(
                    "EINHEIT_FACTORIZE_TIMED: unknown backend {name:?} (markowitz|flat_csc|bump)"
                )
            }),
            None => lu,
        }
    };

    let mps_text = std::fs::read_to_string(mps_path).expect("read mps");
    let lp = mps::parse_mps(&mps_text).expect("parse mps");
    let cols = build_col_store(&lp);
    let m = lp.num_rows();

    // Our own optimal basis (live solve, presolve/scaling off = the carry factorize config).
    let opts = simplex::Options {
        presolve: simplex::PresolveMode::Off,
        ..Default::default()
    };
    // The basis-finding solve stays EXACT in both arms, deliberately. A candidate limit changes the
    // pivot order and so can walk to a *different* optimal basis; if the lever arm timed its own
    // basis we would be comparing the factorization of two different matrices and calling the
    // difference a kernel win. Fixing the basis makes this a matched-basis measurement of search
    // cost alone. The end-to-end effect of a different basis is the Sprint ABBA's question.
    let sol = simplex::solve_with_pricing(&lp, &opts, SparseLu::new(m), Devex::new());
    if sol.basic_vars.len() != m {
        eprintln!(
            "factorize_bench: our solve returned {} basics != m={m}",
            sol.basic_vars.len()
        );
        std::process::exit(1);
    }
    let store = ColStore {
        cols,
        basis: sol.basic_vars,
    };

    let mut lu = new_lu(m);
    if !lu.refactorize(&store) {
        eprintln!("factorize_bench: SINGULAR under our factorization (m={m})");
        std::process::exit(1);
    }
    let fill = lu.base_lu_nnz();

    // Min-of-N per-rebuild: BATCHES batches of REPS refactorizes each; the min batch mean is the
    // cleanest per-rebuild wall (min rejects preemption/turbo spikes). A checksum on the fill keeps
    // the rebuild from being elided.
    const BATCHES: usize = 60;
    const REPS: usize = 20;
    let mut checksum = 0.0f64;
    // Warm caches + branch predictor.
    for _ in 0..REPS {
        lu.refactorize(&store);
        checksum += lu.base_lu_nnz() as f64;
    }
    let mut best_ns = f64::INFINITY;
    for _ in 0..BATCHES {
        let t0 = Instant::now();
        for _ in 0..REPS {
            lu.refactorize(black_box(&store));
            checksum += black_box(lu.base_lu_nnz()) as f64;
        }
        let ns = t0.elapsed().as_nanos() as f64 / REPS as f64;
        best_ns = best_ns.min(ns);
    }

    // Report the kernel the timed LU actually carries (reflection, never an assumption — the
    // compiled default can move, ADR 0016 (The default INVERT backend is the peel+bump kernel)).
    let backend = lu.invert_backend_name();
    println!(
        "=== {name} === m={m} backend={backend} fill_nnz_LU={fill} factorize_ns={best_ns:.0} ({:.3} ms)",
        best_ns / 1e6
    );
    eprintln!("[{name}] checksum={:e}", black_box(checksum));
}
