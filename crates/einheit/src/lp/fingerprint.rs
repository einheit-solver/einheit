//! **Solve fingerprint** — a stable, dependency-free hash of a solve's *behavior*, so two runs can
//! be compared bit-for-bit without inlining thousand-element vectors.
//!
//! This is the shared home of the FNV-1a hashing the **refactor behavior-identity test**
//! (`tests/it/refactor_behavior_identity.rs`) pins the final `x` vertex and `basic_vars` with,
//! lifted out of that test so the CLI can emit the *same* hashes under `--fingerprint`. That lets
//! two builds be compared field-for-field — the byte-identity check a change that claims to leave
//! semantics alone must pass, distinct from the tolerance-equal same-optimum check a change that
//! alters the pivot path (scaling) passes.
//!
//! The hashes are **not** a correctness invariant on their own
//! (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.):
//! which optimal vertex a run returns may legitimately vary — only the objective *value* is
//! invariant). They are a *sameness* probe: a change that claims to change nothing must reproduce
//! them exactly; a change that legitimately alters the path is checked on the objective, never on
//! these.
// This is the shared home of the FNV-1a hashing the **refactor behavior-identity gate**
// (`tests/it/refactor_behavior_identity.rs`) pins the final `x` vertex and `basic_vars` with, lifted
// out of that test so the CLI can emit the *same* hashes under `--fingerprint`. That lets a
// **cross-binary** correctness gate (the benchmark harness's campaign gate) compare a carry binary
// against a lever binary field-for-field — the byte-identity arm a perf brick (semantics
// unchanged) must pass, distinct from the tolerance-equal same-optimum arm a path-changing lever
// (scaling) passes.
//
// The hashes are **not** a correctness invariant on their own (REQ-CORRECT-05 (Einheit makes no reproducibility guarantee and ships no deterministic mode — timing, search path, and which optimal solution is returned may vary run to run, but the reported optimal objective value is always the true optimum.): which optimal
// vertex a run returns may legitimately vary — only the objective *value* is invariant). They are
// a *sameness* probe: a lever that claims to change nothing must reproduce them exactly; a lever
// that legitimately changes the path is checked on the objective, never on these.

/// FNV-1a offset basis. Identical to the constant the gate hashes with, so the CLI
/// `--fingerprint` output and the in-crate golden agree to the bit (asserted in
/// `tests/it/fingerprint_fnv.rs`).
pub const FNV_OFFSET: u64 = 1469598103934665603;
/// FNV-1a prime. See [`FNV_OFFSET`].
pub const FNV_PRIME: u64 = 1099511628211;

/// FNV-1a over the exact bits of every `f64` — the final vertex `x`, pinned to the ulp. A reordered
/// or reassociated sum (a SIMD FTRAN, a different pivot) that perturbs any component's last bit
/// moves this hash, so it catches drift the 12-decimal `Objective value:` print would miss.
#[must_use]
pub fn fnv1a_f64s(xs: &[f64]) -> u64 {
    xs.iter().fold(FNV_OFFSET, |h, &v| {
        (h ^ v.to_bits()).wrapping_mul(FNV_PRIME)
    })
}

/// FNV-1a over an index list — the final `basic_vars` basis, pinned exactly.
#[must_use]
pub fn fnv1a_usizes(idx: &[usize]) -> u64 {
    idx.iter()
        .fold(FNV_OFFSET, |h, &v| (h ^ v as u64).wrapping_mul(FNV_PRIME))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_slices_hash_to_the_offset_basis() {
        // The fold seed with no mixing — a stable, documented base case (an empty solution vector).
        assert_eq!(fnv1a_f64s(&[]), FNV_OFFSET);
        assert_eq!(fnv1a_usizes(&[]), FNV_OFFSET);
    }

    #[test]
    fn f64_hash_is_bit_sensitive_not_value_sensitive() {
        // +0.0 and -0.0 are `==` as values but differ in bits — the hash must see the difference,
        // because a byte-identity gate pins the exact representation, not the numeric value.
        assert_ne!(fnv1a_f64s(&[0.0]), fnv1a_f64s(&[-0.0]));
        // Order matters (it is a sequence hash, not a multiset hash).
        assert_ne!(fnv1a_f64s(&[1.0, 2.0]), fnv1a_f64s(&[2.0, 1.0]));
    }
}
