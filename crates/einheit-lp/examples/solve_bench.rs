//! **#1136 solve-side micro-bench — the matched-basis sibling of `factorize_bench`.**
//!
//! `factorize_bench` times the *build* (`refactorize`). This times the *solves*: the two triangular
//! kernels the dual loop pays on every pivot, at our own optimal basis.
//!
//! - **BTRAN** of a unit `e_p` — the pricing / DSE-validation shape (`ρ = B⁻ᵀe_p`).
//! - **FTRAN** of an entering column `a_q` — the entering-column shape (`B⁻¹a_q`).
//!
//! Why this exists: [[2026-08-06-degen3-anatomy]] puts `tau_ftran + entering_ftran + project` at
//! **~34% of degen3's wall**, and #1136's step 1 asks for the #852 per-solve latency probe re-run on
//! the current carry. **Shares are attribution, not removability** — #830 attributed 67% of degen3's
//! factorize to Markowitz search and recovered ~7% — so a rewrite needs a matched-basis number
//! before a charter, not after.
//!
//! Usage: `cargo run --release --example solve_bench -- <instance.mps> [name]`
//!
//! **Matched-basis discipline, copied verbatim from `factorize_bench`.** The basis-finding solve
//! always runs the shipped carry, so every arm times the SAME `B`. The process-wide
//! `EINHEIT_FACTORIZE` is refused: its once-per-process read would flip the basis-finding solve too
//! and each arm would silently solve against a different basis. Use `EINHEIT_FACTORIZE_TIMED` to
//! pin the INVERT backend of the timed factorization only — the solve kernels ride whatever that
//! factorization produced, which is exactly the comparison a dual-store rewrite needs.
//!
//! Pure measurement tooling — not part of the solver. Prints a machine-readable block to stdout.

use std::hint::black_box;
use std::time::Instant;

use einheit_lp::basis::{Basis, BasisColumns};
use einheit_lp::{Devex, Lp, SparseLu, SparseVec, mps, simplex};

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

/// Min-of-batches per call, in ns. `REPS` calls per batch amortise the clock; the min across
/// batches rejects preemption and turbo spikes, the same shape `factorize_bench` uses.
fn timed<F: FnMut()>(batches: usize, reps: usize, mut f: F) -> f64 {
    for _ in 0..reps {
        f(); // warm caches + branch predictor
    }
    let mut best = f64::INFINITY;
    for _ in 0..batches {
        let t0 = Instant::now();
        for _ in 0..reps {
            f();
        }
        let ns = t0.elapsed().as_nanos() as f64 / reps as f64;
        best = best.min(ns);
    }
    best
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: solve_bench <instance.mps> [name]");
        std::process::exit(2);
    }
    let mps_path = &args[0];
    let name = args.get(1).cloned().unwrap_or_else(|| mps_path.clone());

    if std::env::var_os("EINHEIT_FACTORIZE").is_some() {
        eprintln!(
            "solve_bench: EINHEIT_FACTORIZE is set — use EINHEIT_FACTORIZE_TIMED instead (the \
             process-wide selector would flip the basis-finding solve and break the matched-basis \
             discipline)"
        );
        std::process::exit(2);
    }
    let timed_backend = std::env::var("EINHEIT_FACTORIZE_TIMED").ok();

    let mps_text = std::fs::read_to_string(mps_path).expect("read mps");
    let lp = mps::parse_mps(&mps_text).expect("parse mps");
    let cols = build_col_store(&lp);
    let m = lp.num_rows();
    let ntot = cols.len();

    // Our own optimal basis (live solve, presolve/scaling off = the carry factorize config). This
    // solve is ALWAYS the shipped carry so every arm times the same `B`.
    let opts = simplex::Options {
        presolve: simplex::PresolveMode::Off,
        ..Default::default()
    };
    let sol = simplex::solve_with_pricing(&lp, &opts, SparseLu::new(m), Devex::new());
    if sol.basic_vars.len() != m {
        eprintln!(
            "solve_bench: our solve returned {} basics != m={m}",
            sol.basic_vars.len()
        );
        std::process::exit(1);
    }
    let basic = sol.basic_vars.clone();
    let store = ColStore {
        cols: cols.clone(),
        basis: sol.basic_vars,
    };

    let mut lu = match timed_backend.as_deref() {
        Some(b) => SparseLu::new(m)
            .invert_backend(b)
            .unwrap_or_else(|| panic!("unknown backend {b:?} (markowitz|flat_csc|bump)")),
        None => SparseLu::new(m),
    };
    if !lu.refactorize(&store) {
        eprintln!("solve_bench: SINGULAR under our factorization (m={m})");
        std::process::exit(1);
    }

    // ---- Sample the two solve shapes -------------------------------------------------------
    //
    // Rows are sampled by STRIDE across `0..m` rather than taken from the front: the first rows of
    // a basis are not representative of its sparsity, and a front-loaded sample would report a
    // kernel that the solver never runs.
    const SAMPLES: usize = 64;
    let row_stride = (m / SAMPLES).max(1);
    let rows: Vec<usize> = (0..m).step_by(row_stride).take(SAMPLES).collect();

    // Entering-column candidates: NONBASIC columns only (a basic column's FTRAN is a unit vector
    // and would flatter the kernel). Same stride reasoning.
    let mut is_basic = vec![false; ntot];
    for &b in &basic {
        is_basic[b] = true;
    }
    let nonbasic: Vec<usize> = (0..ntot).filter(|&j| !is_basic[j]).collect();
    let col_stride = (nonbasic.len() / SAMPLES).max(1);
    let qs: Vec<usize> = nonbasic
        .iter()
        .copied()
        .step_by(col_stride)
        .take(SAMPLES)
        .collect();

    const BATCHES: usize = 30;
    const REPS: usize = 4;

    let mut seed = SparseVec::zeros(m);
    let mut out = SparseVec::zeros(m);

    // ---- BTRAN: ρ = B⁻ᵀe_p ------------------------------------------------------------------
    let mut btran_nnz_total = 0usize;
    let btran_ns = timed(BATCHES, REPS, || {
        for &p in &rows {
            seed.clear();
            seed.values[p] = 1.0;
            seed.index.push(p as u32);
            lu.btran_sparse(black_box(&seed), &mut out);
            btran_nnz_total += black_box(out.nnz());
        }
    }) / rows.len() as f64;

    // ---- FTRAN: B⁻¹a_q ----------------------------------------------------------------------
    let mut ftran_nnz_total = 0usize;
    let ftran_ns = timed(BATCHES, REPS, || {
        for &q in &qs {
            seed.clear();
            for &(row, val) in &cols[q] {
                seed.values[row] = val;
                seed.index.push(row as u32);
            }
            lu.ftran_sparse_col(black_box(&seed), &mut out);
            ftran_nnz_total += black_box(out.nnz());
        }
    }) / qs.len().max(1) as f64;

    // Result densities, averaged over the sample — the number that decides which routing path the
    // solver actually takes, and the one a dual-store rewrite must not silently change.
    let warm = (BATCHES + 1) * REPS;
    let btran_density = btran_nnz_total as f64 / (rows.len() * warm) as f64 / m as f64;
    let ftran_density = ftran_nnz_total as f64 / (qs.len().max(1) * warm) as f64 / m as f64;

    let backend = lu.invert_backend_name();
    println!(
        "=== {name} === m={m} ntot={ntot} backend={backend} \
         btran_ns={btran_ns:.0} ftran_ns={ftran_ns:.0} \
         btran_density={btran_density:.4} ftran_density={ftran_density:.4} \
         rows_sampled={} cols_sampled={}",
        rows.len(),
        qs.len()
    );
}
