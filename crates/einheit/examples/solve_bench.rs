//! **solve-side micro-bench — the matched-basis sibling of `factorize_bench`.**
//!
//! `factorize_bench` times the *build* (`refactorize`). This times the *solves*: the two triangular
//! kernels the dual loop pays on every pivot, at our own optimal basis.
//!
//! - **BTRAN** of a unit `e_p` — the pricing / DSE-validation shape (`ρ = B⁻ᵀe_p`).
//! - **FTRAN** of an entering column `a_q` — the entering-column shape (`B⁻¹a_q`).
//!
//! Why this exists: 2026-08-06-degen3-anatomy (degen3's cost anatomy at the post-screen carry — it is a SOLVE-SIDE cell. tau_ftran + entering_ftran + project is ~66 ms of ~195, plus chuzr 25 ms, while the FT update (the census's component on every heavy) is 9% and not the leader. That re-points the campaign's largest remaining target from the FT-update store discipline to its other half, hyper-sparse FTRAN/BTRAN. Shares are attribution, NOT removability — a related Markowitz result on this cell (67% attributed, ~7% recovered) is the cautionary case.) puts `tau_ftran + entering_ftran + project` at
//! **~34% of degen3's wall**, and's step 1 asks for the per-solve latency probe re-run on
//! the current carry. **Shares are attribution, not removability** — attributed 67% of degen3's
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

use einheit::lp::basis::{Basis, BasisColumns};
use einheit::lp::{Devex, Model, SparseLu, SparseVec, simplex};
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

/// Parse a HiGHS `HiGHS_basis_file v2` into our basic-variable list.
///
/// **Why this exists:** timing our kernels at *our own* optimal basis conflates two things —
/// how fast the kernel is, and which basis the search walked to. HiGHS ends at a different basis, so
/// any cross-solver kernel claim carries that confound. Reading HiGHS's basis lets us time **our**
/// FTRAN/BTRAN on **HiGHS's** `B` and separate the two.
///
/// Format: `# Columns n` then `n` `<name> <status>` lines, `# Rows m` then `m` more. Status `1` is
/// basic; 0/2 are at-lower/at-upper.
///
/// **Positional, not by name.** HiGHS writes columns and rows in model order and we parse the same
/// MPS, so index *i* here is index *i* there. The counts are asserted against `n`/`m` precisely
/// because that is the assumption's failure mode — a mismatch means the orders diverged and the
/// mapping would be silently wrong rather than absent.
fn read_highs_basis(path: &str, n: usize, m: usize) -> Vec<usize> {
    let text = std::fs::read_to_string(path).expect("read basis file");
    let mut basic = Vec::with_capacity(m);
    let mut section = 0u8; // 0 = preamble, 1 = columns, 2 = rows
    let (mut ncols, mut nrows) = (0usize, 0usize);
    let (mut ci, mut ri) = (0usize, 0usize);
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("# Columns") {
            ncols = rest.trim().parse().expect("column count");
            section = 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("# Rows") {
            nrows = rest.trim().parse().expect("row count");
            section = 2;
            continue;
        }
        if section == 0 || line.is_empty() || line.starts_with('#') {
            continue;
        }
        let status: u32 = match line.rsplit_once(char::is_whitespace) {
            Some((_, s)) => s.trim().parse().expect("basis status"),
            None => continue,
        };
        match section {
            1 => {
                if status == 1 {
                    basic.push(ci);
                }
                ci += 1;
            }
            _ => {
                if status == 1 {
                    basic.push(n + ri);
                }
                ri += 1;
            }
        }
    }
    assert_eq!(
        ncols, n,
        "basis file column count != model n — orders diverged"
    );
    assert_eq!(
        nrows, m,
        "basis file row count != model m — orders diverged"
    );
    assert_eq!(
        basic.len(),
        m,
        "basis file lists {} basics != m={m}",
        basic.len()
    );
    basic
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
        eprintln!("usage: solve_bench <instance.mps> [name] [highs_basis_file]");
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

    // The basis to time at. Either HiGHS's (third arg — see `read_highs_basis` for why that matters)
    // or our own optimal basis from a live solve. The live solve is ALWAYS the shipped carry, so
    // every arm times the same `B`.
    let basis_src = args.get(2).cloned();
    let (basic, basis_label) = match basis_src.as_deref() {
        Some(path) => (read_highs_basis(path, lp.num_cols(), m), "highs"),
        None => {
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
            (sol.basic_vars, "ours")
        }
    };
    let store = ColStore {
        cols: cols.clone(),
        basis: basic.clone(),
    };

    let mut lu = match timed_backend.as_deref() {
        Some(b) => SparseLu::new(m)
            .invert_backend(b)
            .unwrap_or_else(|| panic!("unknown backend {b:?} (markowitz|flat_csc|bump)")),
        None => SparseLu::new(m),
    };
    // The update scheme and the column store the solver ships with: the sparse solves take a
    // different code path under each scheme, so the bench times the one the solver runs.
    let shipped = simplex::Options::default();
    lu.set_ft_scheme_append(shipped.ft_scheme_append);
    lu.set_ft_scheme_packed(shipped.ft_scheme_packed);
    lu.set_ft_update_column_u(shipped.column_driven_update);
    lu.set_adj_guard_consumption(shipped.column_driven_consumption_guard);
    lu.set_u_anchor(shipped.column_driven_anchor);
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

    // ---- FTRAN on each route, the same seeds: the reachability path's per-call price ----------
    #[cfg(feature = "solve-bench")]
    let routes = {
        let mut arm = |sparse: bool| {
            let mut took = 0usize;
            let ns = timed(BATCHES, REPS, || {
                for &q in &qs {
                    seed.clear();
                    for &(row, val) in &cols[q] {
                        seed.values[row] = val;
                        seed.index.push(row as u32);
                    }
                    took += usize::from(lu.ftran_col_forced(black_box(&seed), &mut out, sparse));
                }
            }) / qs.len().max(1) as f64;
            (ns, took)
        };
        let (sparse_ns, sparse_took) = arm(true);
        let (dense_ns, _) = arm(false);
        let calls = (BATCHES + 1) * REPS * qs.len().max(1);
        format!(
            " ftran_sparse_ns={sparse_ns:.0} ftran_dense_ns={dense_ns:.0} sparse_share={:.3}",
            sparse_took as f64 / calls as f64
        )
    };
    #[cfg(not(feature = "solve-bench"))]
    let routes = String::new();

    // Result densities, averaged over the sample — the number that decides which routing path the
    // solver actually takes, and the one a dual-store rewrite must not silently change.
    let warm = (BATCHES + 1) * REPS;
    let btran_density = btran_nnz_total as f64 / (rows.len() * warm) as f64 / m as f64;
    let ftran_density = ftran_nnz_total as f64 / (qs.len().max(1) * warm) as f64 / m as f64;

    let backend = lu.invert_backend_name();
    // the L dependency-DAG depth vs m — decides whether the back-Lᵀ solve's
    // serial `for k in (0..m).rev()` is forced or is leaving parallelism unexploited.
    let depth = lu.l_level_depth();
    let fill = lu.base_lu_nnz();
    println!(
        "=== {name} === m={m} ntot={ntot} backend={backend} basis={basis_label} l_depth={depth} m_over_depth={:.1} fill={fill} \
         btran_ns={btran_ns:.0} ftran_ns={ftran_ns:.0} \
         btran_density={btran_density:.4} ftran_density={ftran_density:.4} \
         rows_sampled={} cols_sampled={}{routes}",
        m as f64 / depth as f64,
        rows.len(),
        qs.len()
    );
}
