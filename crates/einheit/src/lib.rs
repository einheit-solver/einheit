//! # Einheit
//!
//! A racing MIP solver. This is the **umbrella crate**: solver components live in sibling crates
//! under `crates/` and are re-exported here so they share one public root. Today that means
//! [`einheit::lp`](lp) — Einheit's sparse LP solver, *lp einheit*.
//!
//! ```no_run
//! use einheit::lp::{mps, simplex};
//!
//! let lp = mps::parse_mps(&std::fs::read_to_string("afiro.mps").unwrap()).unwrap();
//! let sol = simplex::solve(&lp, &Default::default());
//! println!("{:?} {}", sol.status, sol.objective);
//! ```
//!
//! See the project wiki (`wiki/`) for the design; start at `wiki/soul.md`.

/// Einheit's LP solver — the [`lp-einheit`](lp_einheit) crate, re-exported as `einheit::lp` so it
/// is reachable through the umbrella. Solves the LP relaxation at every node of the racing search.
#[doc(inline)]
pub use lp_einheit as lp;

/// The crate version, as reported by Cargo at build time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_reported() {
        assert!(!super::VERSION.is_empty());
    }

    #[test]
    fn lp_is_reexported() {
        // `einheit::lp` resolves to the lp-einheit crate's public API.
        assert!(!super::lp::VERSION.is_empty());
    }
}
