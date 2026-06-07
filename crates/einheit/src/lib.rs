//! # Einheit
//!
//! A racing MIP solver. This is the umbrella crate; solver components — e.g. *lp einheit*,
//! the sparse LP solver — will live in sibling crates under `crates/`.
//!
//! See the project wiki (`wiki/`) for the design; start at `wiki/soul.md`.

/// The crate version, as reported by Cargo at build time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_reported() {
        assert!(!super::VERSION.is_empty());
    }
}
