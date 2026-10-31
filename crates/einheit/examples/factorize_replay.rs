//! **Matched-basis factorization replay.** Times the from-scratch LU `refactorize` on basis
//! matrices a solve dumped — an `iter-profile` build run with `EINHEIT_BASIS_DUMP=<dir>` writes
//! one file per refactorization (the format is documented on the writer,
//! `src/basis/sparse_lu/basis_dump.rs`). The matrix is the one the solve factored, entry order
//! included, so two builds of the factorization kernel are compared on identical input with no
//! solve in the timed path.
//!
//! Per basis it prints `m`, `nnz(B)`, the factor's `nnz(L)+nnz(U)`, a hash of one FTRAN and one
//! BTRAN against the fresh factor (equal hashes from two builds mean the same factor bits, up to a
//! hash collision), and the min-of-batches mean wall of one refactorize.
//!
//! Usage: `cargo run --release --example factorize_replay -- [--batches B] [--reps R] FILE`, one
//! or more basis files (defaults: 15 batches of 3 refactorizes after one warm-up). `--batches 0` factors each basis
//! once, untimed: the anatomy mode for an `iter-profile` build, whose process-wide counters then
//! describe exactly one factorization when the binary is given one file.
//!
//! The LU is configured as the simplex driver configures it by default (the packed update
//! scheme), so the timed refactorize is the production one.
//!
//! Pure measurement tooling — not part of the solver. Prints one machine-readable line per basis.

use std::hint::black_box;
use std::time::Instant;

use einheit::lp::SparseLu;
use einheit::lp::basis::{Basis, BasisColumns};

/// One dumped basis: `m` columns as contiguous `(rows, values)` runs.
struct Dump {
    m: usize,
    /// The source handed out stored runs, so the replay does too (the factorization's
    /// single-pass build engages exactly when it did in the solve).
    stored: bool,
    off: Vec<usize>,
    rows: Vec<u32>,
    vals: Vec<f64>,
}

impl BasisColumns for Dump {
    fn len(&self) -> usize {
        self.m
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        for k in self.off[i]..self.off[i + 1] {
            f(self.rows[k] as usize, self.vals[k]);
        }
    }
    fn column_slices(&self, i: usize) -> Option<(&[u32], &[f64])> {
        if !self.stored {
            return None;
        }
        let (a, b) = (self.off[i], self.off[i + 1]);
        Some((&self.rows[a..b], &self.vals[a..b]))
    }
}

fn take<'a>(bytes: &'a [u8], at: &mut usize, n: usize, path: &str) -> &'a [u8] {
    let end = *at + n;
    assert!(end <= bytes.len(), "{path}: truncated basis dump");
    let s = &bytes[*at..end];
    *at = end;
    s
}

fn read_u64(bytes: &[u8], at: &mut usize, path: &str) -> u64 {
    u64::from_le_bytes(take(bytes, at, 8, path).try_into().expect("8 bytes"))
}

fn read_dump(path: &str) -> Dump {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut at = 0usize;
    assert_eq!(
        take(&bytes, &mut at, 8, path),
        b"EHBASIS1",
        "{path}: not a basis dump"
    );
    let m = read_u64(&bytes, &mut at, path) as usize;
    let stored = read_u64(&bytes, &mut at, path) & 1 == 1;
    let mut off = Vec::with_capacity(m + 1);
    let mut rows = Vec::new();
    let mut vals = Vec::new();
    off.push(0);
    for _ in 0..m {
        let len = read_u64(&bytes, &mut at, path) as usize;
        for c in take(&bytes, &mut at, 4 * len, path).chunks_exact(4) {
            rows.push(u32::from_le_bytes(c.try_into().expect("4 bytes")));
        }
        for c in take(&bytes, &mut at, 8 * len, path).chunks_exact(8) {
            vals.push(f64::from_le_bytes(c.try_into().expect("8 bytes")));
        }
        off.push(rows.len());
    }
    assert_eq!(at, bytes.len(), "{path}: trailing bytes after the basis");
    Dump {
        m,
        stored,
        off,
        rows,
        vals,
    }
}

/// FNV-1a over one more 64-bit word.
fn fnv(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(0x0000_0100_0000_01b3)
}

/// A hash of `B⁻¹ r` and `B⁻ᵀ r` for a fixed pseudo-random `r` — the factor's bits, condensed.
fn solve_hash(lu: &SparseLu, m: usize) -> u64 {
    let mut s = 0x9e37_79b9_7f4a_7c15_u64;
    let rhs: Vec<f64> = (0..m)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    let mut out = vec![0.0; m];
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    lu.ftran(&rhs, &mut out);
    for v in &out {
        h = fnv(h, v.to_bits());
    }
    lu.btran(&rhs, &mut out);
    for v in &out {
        h = fnv(h, v.to_bits());
    }
    h
}

fn main() {
    let mut batches = 15usize;
    let mut reps = 3usize;
    let mut files: Vec<String> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--batches" => {
                batches = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .expect("--batches N")
            }
            "--reps" => reps = args.next().and_then(|v| v.parse().ok()).expect("--reps N"),
            _ => files.push(a),
        }
    }
    if files.is_empty() {
        eprintln!("usage: factorize_replay [--batches B] [--reps R] FILE [FILE]");
        std::process::exit(2);
    }
    let reps = reps.max(1);
    let mut checksum = 0.0f64;
    for path in &files {
        let dump = read_dump(path);
        let m = dump.m;
        let nnz_b = dump.rows.len();
        let mut lu = SparseLu::new(m);
        lu.set_ft_scheme_packed(true);
        let t0 = Instant::now();
        let ok = lu.refactorize(&dump);
        let first_ns = t0.elapsed().as_nanos() as f64;
        if !ok {
            println!("=== {path} === m={m} nnzB={nnz_b} SINGULAR");
            continue;
        }
        let fill = lu.base_lu_nnz();
        let hash = solve_hash(&lu, m);
        let mut best_ns = first_ns;
        for _ in 0..batches {
            let t = Instant::now();
            for _ in 0..reps {
                lu.refactorize(black_box(&dump));
                checksum += black_box(lu.base_lu_nnz()) as f64;
            }
            best_ns = best_ns.min(t.elapsed().as_nanos() as f64 / reps as f64);
        }
        println!(
            "=== {path} === m={m} nnzB={nnz_b} fill_LU={fill} solve_hash={hash:016x} \
             factorize_ns={best_ns:.0} ({:.3} ms) first_ms={:.3} timed={}",
            best_ns / 1e6,
            first_ns / 1e6,
            batches * reps
        );
    }
    eprintln!("checksum={:e}", black_box(checksum));
}
