//! Populate the `einheit-lp` / `einheit` **test-owned instance cache** from the public sources
//! the instances have always come from (Netlib, Mészáros, MIPLIB) — the piece that lets the test
//! suite run on a clean public checkout with no private research tooling present.
//!
//! ```text
//! cargo run -p einheit-lp --example fetch_test_instances
//! ```
//!
//! Writes into `EINHEIT_TEST_CACHE` if set, else `<einheit-lp crate root>/tests/cache/` (the
//! `common::cache_dirs` default — gitignored, per-checkout). Idempotent: an already-present,
//! already-verified file is left alone; pass `--force` to re-download everything. Every file is
//! sha256-verified as downloaded (the compressed bytes, when compressed) before being
//! decompressed/decoded, so a truncated or tampered download fails loudly rather than seeding the
//! cache with silently-wrong data — the same bar the project's own research fetcher holds itself to.
//!
//! The project's own research tooling benchmarks a much larger, separately-curated corpus (its
//! suite *membership* is what stays private); this fetcher's manifest is deliberately just the handful of
//! named instances specific `einheit-lp`/`einheit` tests read — see `manifest.rs`.

mod emps;
mod manifest;

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use manifest::{INSTANCES, Transform};
use sha2::{Digest, Sha256};

const ATTEMPTS: u32 = 4;

fn cache_root() -> PathBuf {
    if let Ok(dir) = std::env::var("EINHEIT_TEST_CACHE") {
        return PathBuf::from(dir);
    }
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests");
    p.push("cache");
    p
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn download(url: &str) -> Result<Vec<u8>, String> {
    let agent = ureq::AgentBuilder::new()
        .timeout_read(Duration::from_secs(300))
        .timeout_connect(Duration::from_secs(30))
        .build();
    let mut last_err = String::new();
    for attempt in 1..=ATTEMPTS {
        match agent.get(url).call() {
            Ok(resp) => {
                let mut buf = Vec::new();
                match resp.into_reader().read_to_end(&mut buf) {
                    Ok(_) => return Ok(buf),
                    Err(e) => last_err = format!("read body: {e}"),
                }
            }
            // An HTTP error status is a fact about the URL, not weather — do not retry it.
            Err(ureq::Error::Status(code, resp)) => {
                return Err(format!(
                    "HTTP {code} fetching {url}: {:?}",
                    resp.status_text()
                ));
            }
            Err(e) => last_err = e.to_string(),
        }
        if attempt < ATTEMPTS {
            eprintln!("  retry {attempt}/{ATTEMPTS} after: {last_err}");
            std::thread::sleep(Duration::from_secs(2 * u64::from(attempt)));
        }
    }
    Err(format!("giving up after {ATTEMPTS} attempts: {last_err}"))
}

fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(data)
        .read_to_end(&mut out)
        .map_err(|e| format!("gunzip: {e}"))?;
    Ok(out)
}

fn materialize(spec: &manifest::InstanceSpec, root: &Path, force: bool) -> Result<(), String> {
    let dest = root.join(spec.dest);
    if dest.is_file() && !force {
        println!("  {:<12} already cached at {}", spec.name, dest.display());
        return Ok(());
    }

    println!("  {:<12} fetching {}", spec.name, spec.url);
    let raw = download(spec.url)?;
    let got = sha256_hex(&raw);
    if got != spec.sha256 {
        return Err(format!(
            "{}: sha256 mismatch — expected {}, got {got} ({} bytes). Refusing to seed the \
             cache with unverified data.",
            spec.name,
            spec.sha256,
            raw.len()
        ));
    }

    let text = match spec.transform {
        Transform::Plain => raw,
        Transform::Gunzip => gunzip(&raw)?,
        Transform::GunzipEmps => {
            let packed = gunzip(&raw)?;
            emps::decode(&packed).map_err(|e| format!("{}: emps decode: {e}", spec.name))?
        }
        Transform::Emps => {
            emps::decode(&raw).map_err(|e| format!("{}: emps decode: {e}", spec.name))?
        }
    };

    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    std::fs::write(&dest, &text).map_err(|e| format!("write {}: {e}", dest.display()))?;
    println!(
        "  {:<12} wrote {} ({} bytes) — used by {}",
        spec.name,
        dest.display(),
        text.len(),
        spec.used_by
    );
    Ok(())
}

fn main() {
    let force = std::env::args().any(|a| a == "--force");
    let root = cache_root();
    println!("einheit-lp test instance cache: {}", root.display());
    if force {
        println!("(--force: re-downloading every instance)");
    }

    let mut failures = Vec::new();
    for spec in INSTANCES {
        if let Err(e) = materialize(spec, &root, force) {
            eprintln!("  {:<12} FAILED: {e}", spec.name);
            failures.push(spec.name);
        }
    }

    if failures.is_empty() {
        println!(
            "\n{} instances resolved under {}",
            INSTANCES.len(),
            root.display()
        );
    } else {
        eprintln!(
            "\n{} of {} instances failed: {:?}",
            failures.len(),
            INSTANCES.len(),
            failures
        );
        std::process::exit(1);
    }
}
