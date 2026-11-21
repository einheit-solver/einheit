//! **Ties the shared fingerprint hashing to the refactor golden.**
//!
//! The CLI's `--fingerprint` output and the in-crate `refactor_behavior_identity` gate
//! must hash the final vertex / basis with the *same* FNV-1a, or a cross-binary
//! byte-identity gate built on the CLI output would be comparing different hashes than the
//! committed golden. This test proves they agree: it solves the two committed fixtures with the
//! **carry** config (`Options::default()` — exactly what the refactor gate uses) and asserts
//! [`einheit::lp::fnv1a_f64s`] / [`einheit::lp::fnv1a_usizes`] reproduce the refactor gate's frozen
//! golden hashes to the bit.
//!
//! If a future measured algorithm change re-captures the refactor golden, the constants below move
//! with it — copy the new `x_hash` / `bv_hash` from `refactor_behavior_identity`'s `GOLDENS` table
//! (same solve, same fixtures) and this test re-greens. That coupling is the point: the two gates
//! share one hashing, so they can never silently drift apart.

use einheit::lp::simplex::{Options, solve};
use einheit::lp::{fnv1a_f64s, fnv1a_usizes};
use einheit::model::mps::parse_mps;

/// One fixture's frozen golden — a subset of the `refactor_behavior_identity::GOLDENS` row, just
/// the fields this test pins (the FNV hashes, their lengths, and the objective bits).
struct Golden {
    name: &'static str,
    obj_bits: u64,
    x_fnv: u64,
    bv_fnv: u64,
    x_len: usize,
    bv_len: usize,
}

/// Copied verbatim from `refactor_behavior_identity::GOLDENS` (the `x_hash` / `bv_hash` fields).
/// These are the CI-tier committed fixtures — fast, always present.
const GOLDENS: &[Golden] = &[
    Golden {
        name: "afiro.mps",
        obj_bits: 13870255676800256591,
        x_fnv: 2700489332629207682,
        bv_fnv: 10612657574787672519,
        x_len: 32,
        bv_len: 6,
    },
    // Re-captured with the refactor golden at the packed FT-update scheme's promotion
    // (ADR 0074 — the packed FT-update scheme is the shipped default): the column-scatter U leg
    // reassociates the back-solve sums, so adlittle's pivot path moves (87 → 89) and its
    // vertex/basis hashes with it; afiro is byte-identical (3 pivots, no update chain to speak of).
    // (Prior: re-captured when the library `solve` started honouring
    // `Options::scale`: the residual gate fires on afiro (16 → 18 pivots, objective bits
    // unchanged), so its vertex/basis hashes move with the scaled pivot path; adlittle declines
    // scaling and is byte-identical.)
    // (Prior: the Admit revert — the shipped config is ungated + layer Off, so afiro returned
    // to its ungated-Off path; ADR 0057 (The aggregator keep-gate retires; the Admit half was reverted same-day) briefly shipped Admit — afiro 16 → 6 pivots — reverted
    // same day; the dual-feasibility repair moved adlittle 91 → 87 pivots.)
    Golden {
        name: "adlittle.mps",
        obj_bits: 4686987960775506531,
        x_fnv: 15273865926547609920,
        bv_fnv: 844801142111599797,
        x_len: 97,
        bv_len: 53,
    },
];

fn fixture(name: &str) -> einheit::model::Model {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("tests/fixtures");
    path.push(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
    parse_mps(&text).unwrap_or_else(|e| panic!("parse {name}: {e:?}"))
}

/// The shared library hashing reproduces the refactor gate's golden vertex/basis hashes exactly —
/// so the CLI `--fingerprint` output (which calls the same functions) is directly comparable to the
/// committed golden.
#[test]
fn shared_fnv_reproduces_refactor_golden() {
    for g in GOLDENS {
        let sol = solve(&fixture(g.name), &Options::default());
        assert_eq!(
            sol.objective.to_bits(),
            g.obj_bits,
            "{}: carry objective bits drifted from the golden — the fixtures or the solve \
             changed, not the hashing",
            g.name,
        );
        assert_eq!(sol.x.len(), g.x_len, "{}: x length", g.name);
        assert_eq!(
            sol.basic_vars.len(),
            g.bv_len,
            "{}: basic_vars length",
            g.name
        );
        assert_eq!(
            fnv1a_f64s(&sol.x),
            g.x_fnv,
            "{}: shared fnv1a_f64s(x) disagrees with the golden x_hash — the CLI fingerprint \
             and the in-crate gate would hash the same solve differently",
            g.name,
        );
        assert_eq!(
            fnv1a_usizes(&sol.basic_vars),
            g.bv_fnv,
            "{}: shared fnv1a_usizes(basic_vars) disagrees with the golden bv_hash",
            g.name,
        );
    }
}
