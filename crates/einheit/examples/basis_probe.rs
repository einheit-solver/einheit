//! **de-risk probe — basis-vs-factorizer 2×2.** Seed OUR `SparseLu` at a *given* optimal
//! basis and measure (a) fill `nnz(L)+nnz(U)` and (b) per-solve wall latency of the four hot-path
//! solves (dense/sparse FTRAN/BTRAN). Run it twice — once at **HiGHS's** optimal basis (a `.bas`
//! dump) and once at **our own** optimal basis (from a live solve) — to separate the *kernel*
//! constant factor from *pricing basis-reachability* (does our pricing walk denser bases than
//! HiGHS?). If fill matches AND our per-solve latency is basis-independent, the measured 3–5×
//! per-pivot gap (learning/2026-07-01-sparse-leg-attribution (Sparse-leg attribution — where the wall goes vs HiGHS (the definitive decomposition))) is the kernel, and is correctly scoped.
//!
//! Usage: `cargo run --release --example basis_probe -- <instance.mps> <highs.bas> [name]`
//!
//! Pure measurement tooling — not part of the solver. Prints a machine-readable block to stdout.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use einheit::lp::basis::{Basis, BasisColumns};
use einheit::lp::{Devex, Model, SparseLu, SparseVec, simplex};
use einheit::model::mps;

/// A [`BasisColumns`] over the raw `[A | −I]` column store and a chosen basic-variable list.
struct ColStore {
    /// `cols[v]` = nonzeros `(row, value)` of variable `v` in `[A | −I]` (structural `0..n`, then
    /// logical `n+i = −eᵢ`).
    cols: Vec<Vec<(usize, f64)>>,
    /// The basic variables, one per basis position (order is irrelevant — the factorizer picks the
    /// pivot order itself).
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

/// Build the `[A | −I]` column store for `lp`: structural columns from CSC, then one logical `−eᵢ`
/// per row. `cols.len() == n + m`.
// The CSC walk indexes `col_ptr[j]`/`col_ptr[j+1]` by `j` — the index is the math, not iterable.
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

/// Parse a HiGHS `v2` `.bas` file into the set of basic variables (in OUR index space), matching by
/// name. `status == 1` (basic) selects a variable: a basic column → structural `j`, a basic row →
/// logical `n + i`.
fn parse_highs_basis(text: &str, lp: &Model) -> Vec<usize> {
    let n = lp.num_cols();
    let col_of: HashMap<&str, usize> = lp
        .col_names
        .iter()
        .enumerate()
        .map(|(j, s)| (s.as_str(), j))
        .collect();
    let row_of: HashMap<&str, usize> = lp
        .row_names
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();

    #[derive(PartialEq)]
    enum Sec {
        None,
        Cols,
        Rows,
    }
    let mut sec = Sec::None;
    let mut basis = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line == "Valid" || line.starts_with("HiGHS_basis_file") {
            continue;
        }
        if line.starts_with("# Columns") {
            sec = Sec::Cols;
            continue;
        }
        if line.starts_with("# Rows") {
            sec = Sec::Rows;
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        // "<name> <status>" — the name may itself contain no spaces (MPS names are space-free), so
        // split on the last whitespace run.
        let Some((name, status)) = line.rsplit_once(char::is_whitespace) else {
            continue;
        };
        let name = name.trim();
        let Ok(status) = status.trim().parse::<u8>() else {
            continue;
        };
        if status != 1 {
            continue; // not basic
        }
        match sec {
            Sec::Cols => {
                if let Some(&j) = col_of.get(name) {
                    basis.push(j);
                } else {
                    eprintln!("basis_probe: WARN unmatched basic column '{name}'");
                }
            }
            Sec::Rows => {
                if let Some(&i) = row_of.get(name) {
                    basis.push(n + i);
                } else {
                    eprintln!("basis_probe: WARN unmatched basic row '{name}'");
                }
            }
            Sec::None => {}
        }
    }
    basis
}

/// Wall-clock a closure repeatedly until at least `budget` has elapsed (and at least `min_iters`
/// runs), returning `(ns_per_call, calls)`. The closure returns an `f64` we fold into a checksum so
/// the optimizer cannot elide the work.
fn time_budget(
    budget: Duration,
    min_iters: u64,
    checksum: &mut f64,
    mut f: impl FnMut() -> f64,
) -> (f64, u64) {
    // Warm the caches / branch predictor first.
    for _ in 0..64 {
        *checksum += f();
    }
    let t0 = Instant::now();
    let mut calls: u64 = 0;
    loop {
        let mut acc = 0.0;
        for _ in 0..256 {
            acc += f();
        }
        *checksum += acc;
        calls += 256;
        if t0.elapsed() >= budget && calls >= min_iters {
            break;
        }
    }
    let ns = t0.elapsed().as_nanos() as f64 / calls as f64;
    (ns, calls)
}

/// Measure fill + the four hot-path solve latencies for `lp` factorized at `basis`. Prints a labeled
/// block; returns `false` if the basis is singular under our factorization.
fn probe(label: &str, lp: &Model, cols: &[Vec<(usize, f64)>], basis: Vec<usize>) -> bool {
    let n = lp.num_cols();
    let m = lp.num_rows();
    let basic_count = basis.len();

    let store = ColStore {
        cols: cols.to_vec(),
        basis,
    };
    // `EINHEIT_FT_SCHEME_TIMED=carry|append|packed` selects the FT-update scheme whose solve
    // arms are timed (default: the carry). At a fresh factor the schemes differ only in their U
    // legs' store and loop shape, so this isolates the dense-FTRAN kernel question.
    let scheme = std::env::var("EINHEIT_FT_SCHEME_TIMED").unwrap_or_else(|_| "carry".into());
    let mut lu = SparseLu::new(m)
        .ft_scheme_by_name(&scheme)
        .unwrap_or_else(|| panic!("unknown EINHEIT_FT_SCHEME_TIMED '{scheme}'"));
    println!("[{label}] ft_scheme={}", lu.ft_scheme_name());
    let ok = lu.refactorize(&store);
    if !ok {
        println!("[{label}] SINGULAR under our factorization (basic_count={basic_count}, m={m})");
        return false;
    }
    let fill = lu.base_lu_nnz();
    println!("[{label}] m={m} n={n} basic_count={basic_count} fill_nnz_LU={fill}");

    let budget = Duration::from_millis(600);
    let mut checksum = 0.0f64;

    // factorize-kernel sizing: time the FROM-SCRATCH factorize at THIS basis. At HiGHS's optimal
    // basis (arm 1) this factorizes the *exact same matrix* HiGHS's final INVERT does, so the ratio to
    // HiGHS's INVERT clock isolates the pure kernel constant-factor — presolve-SIZE and pricing
    // basis-reachability are both controlled (same m, same basis). Comparing arm 1 vs arm 2 (our own
    // basis) tests whether the factorize cost is basis-independent (kernel) or reachability-driven.
    // Re-factorize in place each call; `base_lu_nnz` feeds the checksum so the rebuild can't be elided.
    let mut fac_checksum = 0.0f64;
    let (factorize_ns, factorize_calls) = time_budget(budget, 50, &mut fac_checksum, || {
        lu.refactorize(&store);
        lu.base_lu_nnz() as f64
    });
    println!("[{label}] factorize_ns={factorize_ns:.1} factorize_calls={factorize_calls}");
    eprintln!("[{label}] fac_checksum={fac_checksum:e}");

    // --- dense FTRAN: RHS = a structural column a_q (dense), rotating over columns. ---
    let mut rhs_dense = vec![0.0f64; m];
    let mut out_dense = vec![0.0f64; m];
    let ftran_cols: Vec<usize> = (0..n.min(4096)).collect();
    let mut ci = 0usize;
    #[cfg(feature = "solve-fma-count")]
    lu.reset_fma_count();
    let (dense_ftran_ns, dense_ftran_calls) = time_budget(budget, 2000, &mut checksum, || {
        let q = ftran_cols[ci % ftran_cols.len()];
        ci += 1;
        for &(r, v) in &cols[q] {
            rhs_dense[r] = v;
        }
        lu.ftran(&rhs_dense, &mut out_dense);
        for &(r, _) in &cols[q] {
            rhs_dense[r] = 0.0;
        }
        out_dense[0]
    });
    #[cfg(not(feature = "solve-fma-count"))]
    let _ = dense_ftran_calls;
    #[cfg(feature = "solve-fma-count")]
    let dense_ftran_fma = lu.fma_count() as f64 / dense_ftran_calls as f64;

    // --- dense BTRAN: RHS = eᵢ (dense unit), rotating over rows. ---
    let mut bi = 0usize;
    #[cfg(feature = "solve-fma-count")]
    lu.reset_fma_count();
    let (dense_btran_ns, dense_btran_calls) = time_budget(budget, 2000, &mut checksum, || {
        let i = bi % m;
        bi += 1;
        rhs_dense[i] = 1.0;
        lu.btran(&rhs_dense, &mut out_dense);
        rhs_dense[i] = 0.0;
        out_dense[0]
    });
    #[cfg(not(feature = "solve-fma-count"))]
    let _ = dense_btran_calls;
    #[cfg(feature = "solve-fma-count")]
    let dense_btran_fma = lu.fma_count() as f64 / dense_btran_calls as f64;

    // --- sparse FTRAN (Gilbert–Peierls): RHS = sparse structural column a_q. ---
    let mut sp_rhs = SparseVec::zeros(m);
    let mut sp_out = SparseVec::zeros(m);
    let mut ci2 = 0usize;
    let mut ftran_supp: u64 = 0;
    #[cfg(feature = "solve-fma-count")]
    lu.reset_fma_count();
    let (sparse_ftran_ns, ftran_calls) = time_budget(budget, 2000, &mut checksum, || {
        let q = ftran_cols[ci2 % ftran_cols.len()];
        ci2 += 1;
        sp_rhs.clear();
        for &(r, v) in &cols[q] {
            sp_rhs.values[r] = v;
            sp_rhs.index.push(r as u32);
        }
        lu.ftran_sparse(&sp_rhs, &mut sp_out);
        ftran_supp += sp_out.nnz() as u64;
        if sp_out.index.is_empty() {
            0.0
        } else {
            sp_out.values[sp_out.index[0] as usize]
        }
    });
    let ftran_avg_supp = ftran_supp as f64 / ftran_calls as f64;
    #[cfg(feature = "solve-fma-count")]
    let sparse_ftran_fma = lu.fma_count() as f64 / ftran_calls as f64;

    // --- sparse BTRAN (the per-pivot ρ solve): RHS = eᵢ (single unit), rotating over rows. ---
    let mut bi2 = 0usize;
    let mut btran_supp: u64 = 0;
    #[cfg(feature = "solve-fma-count")]
    lu.reset_fma_count();
    let (sparse_btran_ns, btran_calls) = time_budget(budget, 2000, &mut checksum, || {
        let i = bi2 % m;
        bi2 += 1;
        sp_rhs.clear();
        sp_rhs.values[i] = 1.0;
        sp_rhs.index.push(i as u32);
        lu.btran_sparse(&sp_rhs, &mut sp_out);
        btran_supp += sp_out.nnz() as u64;
        if sp_out.index.is_empty() {
            0.0
        } else {
            sp_out.values[sp_out.index[0] as usize]
        }
    });
    let btran_avg_supp = btran_supp as f64 / btran_calls as f64;
    #[cfg(feature = "solve-fma-count")]
    let sparse_btran_fma = lu.fma_count() as f64 / btran_calls as f64;

    println!(
        "[{label}] dense_ftran_ns={dense_ftran_ns:.1} dense_btran_ns={dense_btran_ns:.1} \
         sparse_ftran_ns={sparse_ftran_ns:.1} sparse_btran_ns={sparse_btran_ns:.1} \
         ftran_avg_supp={ftran_avg_supp:.1} btran_avg_supp={btran_avg_supp:.1}"
    );
    // FMA-gap: avg multiply-adds per solve, DENSE (our routing over all m steps) vs SPARSE
    // (the hyper-sparse reachable minimum HiGHS's a reusable sparse workspace achieves). dense/sparse ≫ 1 ⇒ we
    // over-process structural zeros the reachability path skips (a routing/kernel-shape lever);
    // dense/sparse ≈ 1 ⇒ the result is genuinely dense and the per-solve gap is per-FMA speed, not
    // over-processing. Compare to `base_lu_nnz` (the whole-factor FMA ceiling a dense sweep pays).
    #[cfg(feature = "solve-fma-count")]
    println!(
        "[{label}] fill_nnz_LU={fill} \
         dense_ftran_fma={dense_ftran_fma:.1} sparse_ftran_fma={sparse_ftran_fma:.1} \
         ftran_dense_over_sparse={:.2} \
         dense_btran_fma={dense_btran_fma:.1} sparse_btran_fma={sparse_btran_fma:.1} \
         btran_dense_over_sparse={:.2}",
        dense_ftran_fma / sparse_ftran_fma.max(1.0),
        dense_btran_fma / sparse_btran_fma.max(1.0),
    );
    // Emit the checksum so nothing above is dead code.
    eprintln!("[{label}] checksum={checksum:e}");
    true
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: basis_probe <instance.mps> <highs.bas> [name]");
        std::process::exit(2);
    }
    let mps_path = &args[0];
    let bas_path = &args[1];
    let name = args.get(2).cloned().unwrap_or_else(|| mps_path.clone());

    let mps_text = std::fs::read_to_string(mps_path).expect("read mps");
    let lp = mps::parse_mps(&mps_text).expect("parse mps");
    let bas_text = std::fs::read_to_string(bas_path).expect("read bas");

    let cols = build_col_store(&lp);
    let m = lp.num_rows();

    println!("=== instance {name} ===");

    // Arm 1 — HiGHS's optimal basis.
    let highs_basis = parse_highs_basis(&bas_text, &lp);
    if highs_basis.len() != m {
        eprintln!(
            "basis_probe: WARN HiGHS basis has {} basics but m={m} — mapping/count mismatch",
            highs_basis.len()
        );
    }
    let arm1 = probe("highs-basis", &lp, &cols, highs_basis);

    // Arm 2 — our own optimal basis (live solve, no presolve/scaling = the carry engine config).
    let opts = simplex::Options {
        presolve: simplex::PresolveMode::Off,
        ..Default::default()
    };
    let sol = simplex::solve_with_pricing(&lp, &opts, SparseLu::new(m), Devex::new());
    println!(
        "[our-solve] status={:?} iters={} obj={:.6} basic_vars_len={}",
        sol.status,
        sol.iters,
        sol.objective,
        sol.basic_vars.len()
    );
    if sol.basic_vars.len() == m {
        probe("our-basis", &lp, &cols, sol.basic_vars);
    } else {
        eprintln!(
            "basis_probe: our solve returned {} basics != m={m}",
            sol.basic_vars.len()
        );
    }

    let _ = arm1;
}
