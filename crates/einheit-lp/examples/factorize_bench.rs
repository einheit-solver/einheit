//! **#912 factorize-kernel micro-bench.** Times the from-scratch LU `refactorize` at our own
//! optimal basis (presolve-off, the carry engine config), reporting the min-of-N per-rebuild wall
//! and the fill `nnz(L)+nnz(U)`. Self-contained (no `.bas` needed) — the reusable before/after
//! harness for any factorize-kernel change (the #27 HFactor dual-store rewrite, the #912 column
//! store, a hyper-sparse routing tweak, …). Min-of-N (not average) so a ~10% kernel change clears
//! the scheduler-noise floor on the single-slot pueue box.
//!
//! Usage: `cargo run --release --example factorize_bench -- <instance.mps> [name]`
//!
//! Pure measurement tooling — not part of the solver. Prints a machine-readable block to stdout.

use std::hint::black_box;
use std::time::Instant;

use einheit_lp::basis::{Basis, BasisColumns};
use einheit_lp::{Devex, Lp, SparseLu, mps, simplex};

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
fn build_col_store(lp: &Lp) -> Vec<Vec<(usize, f64)>> {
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

    let mps_text = std::fs::read_to_string(mps_path).expect("read mps");
    let lp = mps::parse_mps(&mps_text).expect("parse mps");
    let cols = build_col_store(&lp);
    let m = lp.num_rows();

    // Our own optimal basis (live solve, presolve/scaling off = the carry factorize config).
    let opts = simplex::Options {
        presolve: simplex::PresolveMode::Off,
        ..Default::default()
    };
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

    let mut lu = SparseLu::new(m);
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

    println!(
        "=== {name} === m={m} fill_nnz_LU={fill} factorize_ns={best_ns:.0} ({:.3} ms)",
        best_ns / 1e6
    );
    eprintln!("[{name}] checksum={:e}", black_box(checksum));
}
