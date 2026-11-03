//! **Basis dump** — measurement tooling, compiled only under the `iter-profile` feature.
//!
//! When `EINHEIT_BASIS_DUMP=<dir>` is set, [`maybe_dump`] writes the basis columns a
//! `refactorize` is handed to `<dir>/basis-<seq>-m<m>.bin`, so the factorization can be replayed
//! and timed on the exact matrix a solve factored — a matched-basis measurement of the kernel,
//! with no solve in the timed path (`examples/factorize_replay.rs` reads the files). Every
//! process-wide refactorize draws one sequence number, whichever thread or solve it comes from.
//!
//! - `EINHEIT_BASIS_DUMP_EVERY=<k>` keeps every `k`-th refactorization (default 1).
//! - `EINHEIT_BASIS_DUMP_MAX=<n>` stops after `n` files (default 64).
//! - `EINHEIT_BASIS_DUMP_MIN_M=<m>` skips bases with fewer than `m` rows (default 0); a skipped
//!   basis still draws its sequence number.
//!
//! **Format** (little-endian): the 8-byte magic `EHBASIS1`, `m` as a `u64`, a flags `u64` (bit 0:
//! the source handed out stored column runs, so the factorization's single-pass build engaged),
//! then for each basis position its entry count (`u64`), its row ids (`u32` each) and its values
//! (`f64` each), in the order the source stores them, explicit zeros included.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::lp::basis::BasisColumns;

/// The file's magic bytes.
const MAGIC: &[u8; 8] = b"EHBASIS1";

struct Config {
    dir: PathBuf,
    every: u64,
    max: u64,
    min_m: usize,
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let dir = PathBuf::from(std::env::var_os("EINHEIT_BASIS_DUMP")?);
            let num = |key: &str, default: u64| {
                std::env::var(key)
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(default)
            };
            Some(Config {
                dir,
                every: num("EINHEIT_BASIS_DUMP_EVERY", 1).max(1),
                max: num("EINHEIT_BASIS_DUMP_MAX", 64),
                min_m: num("EINHEIT_BASIS_DUMP_MIN_M", 0) as usize,
            })
        })
        .as_ref()
}

/// The process-wide refactorize sequence the dump numbers its files by.
static SEQ: AtomicU64 = AtomicU64::new(0);

/// Write `cols` to the dump directory if the dump is armed and this refactorization is one it
/// keeps. Never fails the solve: an I/O error is reported on stderr and the basis skipped.
pub(super) fn maybe_dump(cols: &dyn BasisColumns) {
    let Some(cfg) = config() else {
        return;
    };
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let m = cols.len();
    if !seq.is_multiple_of(cfg.every) || seq / cfg.every >= cfg.max || m < cfg.min_m {
        return;
    }
    let stored = m > 0 && cols.column_slices(0).is_some();
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(MAGIC);
    buf.extend_from_slice(&(m as u64).to_le_bytes());
    buf.extend_from_slice(&u64::from(stored).to_le_bytes());
    let mut rows: Vec<u32> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    let mut nnz = 0usize;
    for k in 0..m {
        rows.clear();
        vals.clear();
        if let Some((ix, vx)) = cols.column_slices(k) {
            rows.extend_from_slice(ix);
            vals.extend_from_slice(vx);
        } else {
            cols.column(k, &mut |i, v| {
                rows.push(i as u32);
                vals.push(v);
            });
        }
        nnz += rows.len();
        buf.extend_from_slice(&(rows.len() as u64).to_le_bytes());
        for &r in &rows {
            buf.extend_from_slice(&r.to_le_bytes());
        }
        for &v in &vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let path = cfg.dir.join(format!("basis-{seq:06}-m{m}.bin"));
    match std::fs::write(&path, &buf) {
        Ok(()) => eprintln!(
            "basis-dump: seq={seq} m={m} nnz={nnz} stored_runs={stored} file={}",
            path.display()
        ),
        Err(e) => eprintln!("basis-dump: seq={seq} write {} failed: {e}", path.display()),
    }
}
