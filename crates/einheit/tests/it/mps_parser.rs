//! Parser fixtures for [`einheit::model::mps::parse_mps`].
//!
//! `sections.mps` is a tiny hand-authored fixture (public domain, in this repo)
//! whose parsed [`Model`] is fully known by hand: it exercises every row sense
//! (`N`/`L`/`G`/`E`), a `RANGES` entry, and every `BOUNDS` type
//! (`UP`/`LO`/`FX`/`FR`/`MI`/`PL`/`BV`). The afiro/adlittle Netlib instances
//! cross-check that the parser ingests real files at the right shape.
//!
//! ## MPS semantics asserted here (the parser contract)
//!
//! These follow the standard MPS conventions; they are written down explicitly
//! because the parser and these tests must agree on them.
//!
//! * **Rows** become two-sided windows `row_lower ≤ Aᵢx ≤ row_upper`:
//!   `L`→`[-∞, b]`, `G`→`[b, +∞]`, `E`→`[b, b]`. The first `N` row is the
//!   objective; further `N` rows are free and dropped.
//! * **RANGES** `R` widens a row to a band of width `|R|`:
//!   `L`→`[b-|R|, b]`, `G`→`[b, b+|R|]`, `E`→`[b, b+R]` if `R≥0` else
//!   `[b+R, b]`.
//! * **BOUNDS** on a default `[0, +∞]` column: `UP v`→upper `v`; `LO v`→lower
//!   `v`; `FX v`→`[v, v]`; `FR`→`[-∞, +∞]`; `MI`→lower `-∞`; `PL`→upper `+∞`
//!   (the default, asserted as a no-op); `BV`→`[0, 1]` (binary).

use crate::common;

use common::{assert_close, col_index, column, fixture, row_index};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

const INF: f64 = f64::INFINITY;

/// The hand-authored `sections.mps` parses into exactly the model we computed by
/// hand: shape, sense, objective, the full CSC matrix (per-column content), and
/// every row/column bound under the RANGES and BOUNDS rules above.
#[test]
fn sections_fixture_parses_to_known_model() {
    let lp = parse_mps(&fixture("sections.mps")).expect("sections.mps must parse");

    // --- shape & metadata ---
    assert_eq!(lp.name, "SECTIONS", "NAME record");
    assert_eq!(lp.sense, einheit::lp::Sense::Minimize, "default sense");
    assert_eq!(lp.num_cols(), 7, "7 structural variables x1..x7");
    assert_eq!(
        lp.num_rows(),
        4,
        "4 constraint rows (objective N row excluded)"
    );
    assert_eq!(lp.nnz(), 10, "10 structural nonzeros in A");

    // --- objective (first N row "cost"); offset defaults to 0 (no objective RHS) ---
    let cost = [
        ("x1", 1.0),
        ("x2", 3.0),
        ("x3", 0.0),
        ("x4", 0.0),
        ("x5", 2.0),
        ("x6", 0.0),
        ("x7", -1.0),
    ];
    for (name, c) in cost {
        let j = col_index(&lp, name);
        assert_close(lp.obj[j], c, 0.0, &format!("obj coeff of {name}"));
    }
    assert_close(
        lp.obj_offset,
        0.0,
        0.0,
        "objective offset (no objective RHS)",
    );

    // --- constraint matrix A, asserted column-by-column as row->value maps ---
    let (cle, cge, ceq, crng) = (
        row_index(&lp, "cle"),
        row_index(&lp, "cge"),
        row_index(&lp, "ceq"),
        row_index(&lp, "crng"),
    );
    let expect_col = |lp: &Model, name: &str, entries: &[(usize, f64)]| {
        let j = col_index(lp, name);
        let got = column(lp, j);
        assert_eq!(
            got.len(),
            entries.len(),
            "{name}: column nnz mismatch (got {got:?})"
        );
        for &(row, v) in entries {
            let g = got
                .get(&row)
                .copied()
                .unwrap_or_else(|| panic!("{name}: missing entry in row {row}; got {got:?}"));
            assert_close(g, v, 0.0, &format!("A[{row}, {name}]"));
        }
    };
    expect_col(&lp, "x1", &[(cle, 2.0), (cge, 1.0)]);
    expect_col(&lp, "x2", &[(ceq, 1.0), (crng, 4.0)]);
    expect_col(&lp, "x3", &[(cle, 1.0), (cge, 2.0)]);
    expect_col(&lp, "x4", &[(ceq, 5.0)]);
    expect_col(&lp, "x5", &[(cle, 1.0)]);
    expect_col(&lp, "x6", &[(crng, 1.0)]);
    expect_col(&lp, "x7", &[(cge, 3.0)]);

    // --- row windows, incl. the RANGES band on crng (L, rhs 8, range 6 -> [2, 8]) ---
    let expect_row = |lp: &Model, i: usize, lo: f64, hi: f64, what: &str| {
        assert_close(lp.row_lower[i], lo, 0.0, &format!("{what} row_lower"));
        assert_close(lp.row_upper[i], hi, 0.0, &format!("{what} row_upper"));
    };
    expect_row(&lp, cle, -INF, 10.0, "cle (L, rhs 10)");
    expect_row(&lp, cge, 4.0, INF, "cge (G, rhs 4)");
    expect_row(&lp, ceq, 7.0, 7.0, "ceq (E, rhs 7)");
    expect_row(&lp, crng, 2.0, 8.0, "crng (L ranged, rhs 8, range 6)");

    // --- column bounds, one BOUNDS type per variable ---
    let expect_bound = |lp: &Model, name: &str, lo: f64, hi: f64| {
        let j = col_index(lp, name);
        assert_close(lp.col_lower[j], lo, 0.0, &format!("{name} col_lower"));
        assert_close(lp.col_upper[j], hi, 0.0, &format!("{name} col_upper"));
    };
    expect_bound(&lp, "x1", 0.0, 5.0); // UP 5
    expect_bound(&lp, "x2", 1.0, INF); // LO 1
    expect_bound(&lp, "x3", 2.0, 2.0); // FX 2
    expect_bound(&lp, "x4", -INF, INF); // FR
    expect_bound(&lp, "x5", -INF, INF); // MI (lower -> -inf, upper stays +inf)
    expect_bound(&lp, "x6", 0.0, INF); // PL (no-op on default)
    expect_bound(&lp, "x7", 0.0, 1.0); // BV (binary)
}

/// afiro (Netlib): the parser ingests a real fixed-format MPS file at the right
/// shape. Counted directly from the file's COLUMNS section: 32 variables, 28
/// declared rows (8 `E` + 19 `L` + the objective `N`), so 27 constraint rows;
/// 83 of the 88 COLUMNS entries land in `A` (5 belong to the objective row).
#[test]
fn afiro_parses_at_expected_shape() {
    let lp = parse_mps(&fixture("afiro.mps")).expect("afiro.mps must parse");
    assert_eq!(lp.name, "AFIRO");
    assert_eq!(lp.sense, einheit::lp::Sense::Minimize);
    assert_eq!(lp.num_cols(), 32, "afiro has 32 variables");
    assert_eq!(
        lp.num_rows(),
        27,
        "afiro has 27 constraint rows (28 - objective)"
    );
    assert_eq!(
        lp.nnz(),
        83,
        "afiro: 83 matrix nonzeros (88 COLUMNS entries - 5 objective)"
    );

    // index-alignment invariants the rest of the suite relies on
    assert_eq!(lp.obj.len(), lp.num_cols());
    assert_eq!(lp.col_lower.len(), lp.num_cols());
    assert_eq!(lp.col_upper.len(), lp.num_cols());
    assert_eq!(lp.col_names.len(), lp.num_cols());
    assert_eq!(lp.row_lower.len(), lp.num_rows());
    assert_eq!(lp.row_upper.len(), lp.num_rows());
    assert_eq!(lp.row_names.len(), lp.num_rows());
    assert_eq!(lp.col_ptr.len(), lp.num_cols() + 1);
    assert_eq!(*lp.col_ptr.last().unwrap(), lp.nnz());
    assert_eq!(lp.row_idx.len(), lp.nnz());
    assert_eq!(lp.val.len(), lp.nnz());
}

/// adlittle (Netlib): a second real instance, exercising a `G` row in the wild.
#[test]
fn adlittle_parses_at_expected_shape() {
    let lp = parse_mps(&fixture("adlittle.mps")).expect("adlittle.mps must parse");
    assert_eq!(lp.num_cols(), 97, "adlittle has 97 variables");
    assert_eq!(
        lp.num_rows(),
        56,
        "adlittle has 56 constraint rows (57 - objective)"
    );
    assert_eq!(lp.nnz(), 383, "adlittle has 383 matrix nonzeros");

    // every CSC column offset is monotone and in range — a structural invariant
    for j in 0..lp.num_cols() {
        assert!(
            lp.col_ptr[j] <= lp.col_ptr[j + 1],
            "col_ptr must be non-decreasing at {j}"
        );
    }
    for &r in &lp.row_idx {
        assert!(r < lp.num_rows(), "row index {r} out of range");
    }
}

/// Malformed input is reported as an [`MpsError`], not a panic or a silently
/// bogus model (the parser's error contract).
#[test]
fn malformed_input_is_an_error() {
    let err = parse_mps("this is not an MPS file\n");
    assert!(
        err.is_err(),
        "garbage input must be a parse error, got {err:?}"
    );
}
