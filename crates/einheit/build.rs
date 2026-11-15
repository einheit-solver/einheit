//! Stamps the build with the source it was compiled from.
//!
//! `einheit_lp::BUILD` carries `git describe --tags --long --dirty --always` of the checkout at
//! build time (for example `v0.5.0-rc.1-0-g707fb4d4`) and `einheit_lp::BUILD_COMMIT` the full
//! commit hash. The crate version alone cannot tell two builds apart: it is written once per
//! release, so every commit of a release cycle reports the same number. A benchmark that checks
//! a Python module against a binary, or a user reporting which build printed a result, needs the
//! commit.
//!
//! `einheit_lp::BUILD_PROFILE` names the Cargo profile the build used (`dist` for a shipped
//! binary). The fast `release` profile and the shipping `dist` profile produce binaries of
//! different speed from the same commit, so a benchmark reads this to refuse the wrong one.
//!
//! `einheit_lp::BUILD_PGO` names the profile-guided optimization profile the build used: `none`,
//! or an FNV-1a 64-bit hash of the `.profdata` file passed with `-Cprofile-use`. A profiled
//! binary runs the same arithmetic faster than an unprofiled one from the same commit, so a
//! benchmark reads this to refuse comparing one against the other.
//!
//! Outside a git checkout (a crates.io tarball, a clone without tags or history) both read
//! `unknown`; the build never fails over the stamp. `EINHEIT_BUILD_DESCRIBE` and
//! `EINHEIT_BUILD_COMMIT` override the probe for a build that knows its source but has no
//! repository beside it.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

fn env_override(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=EINHEIT_BUILD_DESCRIBE");
    println!("cargo:rerun-if-env-changed=EINHEIT_BUILD_COMMIT");

    // Cargo keeps a build script's output until one of the files it names changes, so without
    // these lines a module rebuilt after a commit would carry the previous commit's stamp, which
    // is the one failure this file exists to prevent. HEAD moves on checkout; the ref it points
    // at moves on commit; packed-refs moves when refs are packed.
    if let Some(head) = git(&["rev-parse", "--git-path", "HEAD"]) {
        println!("cargo:rerun-if-changed={head}");
        let target = std::fs::read_to_string(&head)
            .ok()
            .and_then(|s| s.trim().strip_prefix("ref: ").map(str::to_string));
        if let Some(target) = target
            && let Some(path) = git(&["rev-parse", "--git-path", &target])
        {
            println!("cargo:rerun-if-changed={path}");
        }
        if let Some(packed) = git(&["rev-parse", "--git-path", "packed-refs"]) {
            println!("cargo:rerun-if-changed={packed}");
        }
    }

    let describe = env_override("EINHEIT_BUILD_DESCRIBE")
        .or_else(|| git(&["describe", "--tags", "--long", "--dirty", "--always"]))
        .unwrap_or_else(|| "unknown".to_string());
    let commit = env_override("EINHEIT_BUILD_COMMIT")
        .or_else(|| git(&["rev-parse", "HEAD"]))
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=EINHEIT_BUILD_DESCRIBE={describe}");
    println!("cargo:rustc-env=EINHEIT_BUILD_COMMIT={commit}");
    println!("cargo:rustc-env=EINHEIT_BUILD_PROFILE={}", profile_dir());
    println!("cargo:rustc-env=EINHEIT_BUILD_PGO={}", pgo_stamp());
}

/// `none`, or `fnv64:<hex>` of the profile named by `-Cprofile-use` in the rustc flags Cargo
/// passes the build. A change to the flags rebuilds the crate anyway; a profile rewritten in place
/// is caught by naming the file.
fn pgo_stamp() -> String {
    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let mut args = flags.split('\x1f');
    let mut path = None;
    while let Some(arg) = args.next() {
        let value = match arg {
            "-C" => args.next(),
            _ => arg.strip_prefix("-C"),
        };
        if let Some(p) = value.and_then(|v| v.strip_prefix("profile-use=")) {
            path = Some(p.to_string());
        }
    }
    let Some(path) = path else {
        return "none".to_string();
    };
    println!("cargo:rerun-if-changed={path}");
    match std::fs::read(&path) {
        Ok(bytes) => {
            let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
            format!("fnv64:{hash:016x}")
        }
        Err(_) => "unreadable".to_string(),
    }
}

/// The Cargo profile's output directory: `dist`, `release`, `debug` (the dev and test
/// profiles), `profiling`. Cargo tells a build script only whether a profile inherits from
/// `release` (`PROFILE`), which cannot tell the shipping profile from the fast one, so the name is
/// read off `OUT_DIR`, which is always
/// `<target>[/<triple>]/<profile-dir>/build/<package>-<hash>/out`.
fn profile_dir() -> String {
    std::env::var_os("OUT_DIR")
        .map(std::path::PathBuf::from)
        .and_then(|out| {
            out.ancestors()
                .nth(3)
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().into_owned())
        })
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}
