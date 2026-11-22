//! **Commit B — column-driven FT-update delete bookkeeping, correctness gate.** With
//! [`Options::column_driven_update`] on, the carry FT update drops the leaving column from the
//! above-bump rows by enumerating the maintained column store (`u_col_adj[bump_base]`) instead of
//! scanning every above-window row. Per-row content is preserved (`remove_entry` left-shifts; the
//! spike is appended at the row tail either way), so the flip is **byte-identical** to the carry —
//! this gate asserts the stronger bit-identity, not merely same-optimum. Non-vacuity keys on the
//! guard-only [`SparseLu::col_u_update_count`] counter (fires only when the flag is on AND the
//! store was valid). The wall verdict is measured separately, never here.

use crate::common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit::lp::basis::{Basis, BasisColumns, SparseLu};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::{Solution, Status};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

/// Solve with the column-driven FT-update lever on/off (presolve off so the roster models are solved
/// as-is; the FT-update path is the only difference).
fn solve_arm(lp: &Model, col_u: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        column_driven_update: col_u,
        // Isolate Commit B: the consumption-aware guard is default-ON post-ADR-0023 (promote the column-driven FT-update delete + consumption-aware guard as one default), so pin it
        // OFF here (else the col_u=false arm is an orphan config — guard on, delete off — and the arms
        // would measure paired-vs-carry, which is `adj_guard_consumption_gate`'s job, not this one).
        column_driven_consumption_guard: false,
        // ADR 0036 (the maintained column store is labelled by anchor, not by U-position) adds a THIRD flag to that coupling: the anchored store is default-ON and also
        // requires `column_driven_update`, so the `col_u = false` arm would be the forbidden orphan
        // and trip the driver's invariant. Pin BOTH arms — this gate isolates the column-U delta
        // against the row-driven carry, which is a question about neither of the other two flags.
        column_driven_anchor: false,
        // And pin the FT scheme. The column-driven delete is a step of the carry scheme's update;
        // since ADR 0074 (the packed FT-update scheme is the shipped default) the default update
        // is the packed scheme, which has no such step, so unpinned arms compare packed with packed.
        ft_scheme_packed: false,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Same-optimum, fast roster.** The row-driven scan (the carry oracle) vs the column-driven drop.
/// Expected byte-identical, so the optimum certainly may not move.
#[test]
fn col_u_reaches_same_optimum_on_the_fast_roster() {
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Absolute);
    }
}

/// A small dense-column basis for driving the basis-level arms.
struct DenseBasis {
    m: usize,
    a: Vec<f64>,
}
impl DenseBasis {
    fn set(&mut self, i: usize, j: usize, v: f64) {
        self.a[j * self.m + i] = v;
    }
}
impl BasisColumns for DenseBasis {
    fn len(&self) -> usize {
        self.m
    }
    fn column(&self, i: usize, f: &mut dyn FnMut(usize, f64)) {
        for r in 0..self.m {
            let v = self.a[i * self.m + r];
            if v != 0.0 {
                f(r, v);
            }
        }
    }
}

/// A banded basis with genuine U off-diagonals, so an FT bump has real above-window rows to drop the
/// leaving column from (a pure diagonal would make both arms trivially identical).
fn banded_basis(m: usize) -> DenseBasis {
    let mut b = DenseBasis {
        m,
        a: vec![0.0; m * m],
    };
    for i in 0..m {
        b.set(i, i, 2.0);
        if i + 1 < m {
            b.set(i, i + 1, 1.0);
        }
        if i + 2 < m {
            b.set(i, i + 2, 0.4); // a second super-diagonal → wider bumps, more above-window rows
        }
    }
    b
}

/// **Non-vacuity + bit-identity (basis level).** Factorize, run an FT-update chain (the maintained
/// store is patched through each commit), all under the column-driven update, then compare the
/// factorization against the row-driven arm by a dense FTRAN: the guard-only counter must fire, and
/// the result must be **bit-identical** (the column-driven drop preserves per-row content).
#[test]
fn col_u_fires_and_is_bit_identical_through_an_ft_chain() {
    let m = 48;
    let mk = |col_u: bool| {
        let mut lu = SparseLu::new(m);
        lu.set_ft_update_column_u(col_u);
        assert!(lu.refactorize(&banded_basis(m)), "banded basis nonsingular");
        // A chain of FT updates with sparse entering columns spanning wide bumps, so each commit has
        // above-window rows referencing the leaving column (the drop the lever serves from the store).
        for (leaving, spread) in [(6usize, 20usize), (19, 11), (33, 7), (41, 4), (10, 25)] {
            let entering: Vec<(usize, f64)> = vec![
                (leaving, 3.0),
                ((leaving + spread) % m, 0.7),
                ((leaving + 1) % m, -0.3),
            ];
            let mut img = vec![0.0; m];
            let mut seed = vec![0.0; m];
            for &(r, v) in &entering {
                seed[r] = v;
            }
            lu.ftran(&seed, &mut img);
            if img[leaving].abs() > 1e-9 {
                assert!(lu.update(leaving, &img, &entering), "FT update accepted");
            }
        }
        lu
    };
    let on = mk(true);
    let off = mk(false);

    assert_lever_fired(
        on.col_u_update_count(),
        off.col_u_update_count(),
        "column-driven FT-update delete bookkeeping on the banded FT chain",
    );

    // Bit-identity: the two factorizations must be identical, so a dense FTRAN agrees to the bit.
    let mut seed = vec![0.0; m];
    seed[3] = 1.0;
    seed[m - 2] = -2.0;
    seed[m / 2] = 0.75;
    let mut out_on = vec![0.0; m];
    let mut out_off = vec![0.0; m];
    on.ftran(&seed, &mut out_on);
    off.ftran(&seed, &mut out_off);
    for (i, (&a, &b)) in out_on.iter().zip(&out_off).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "column-driven FT update not bit-identical to the row-driven scan at row {i}: {a} vs {b}"
        );
    }
    // And a BTRAN, since it reads the U row store the drop rewrote.
    on.btran(&seed, &mut out_on);
    off.btran(&seed, &mut out_off);
    for (i, (&a, &b)) in out_on.iter().zip(&out_off).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "column-driven FT update BTRAN not bit-identical at row {i}: {a} vs {b}"
        );
    }
}

/// **Hard-tier bit-identity** (`#[ignore]`, run per chunk / nightly): a full solve of a deep-FT-chain
/// instance under the column-driven update must reproduce the row-driven carry's objective **to the
/// bit** and its iteration count — the same discrimination the golden gate applies, but with the
/// lever on. Presolve on (the shipped shape).
#[test]
#[ignore = "hard tier — deep FT chains; run per chunk and nightly"]
fn col_u_is_bit_identical_on_a_hard_instance() {
    for name in ["degen3.mps", "25fv47.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse hard fixture");
        let opts_off = Options {
            presolve: PresolveMode::On,
            column_driven_update: false,
            column_driven_consumption_guard: false, // isolate Commit B (guard default-ON post-ADR-0023 (promote the column-driven FT-update delete + consumption-aware guard as one default))
            column_driven_anchor: false, // …and the anchored store (default-ON post-ADR-0036 (the maintained column store is labelled by anchor, not by U-position))
            // …and the carry FT scheme: the default is the packed scheme since ADR 0074 (the packed FT-update scheme is the shipped default),
            // and it has no column-driven delete, so unpinned arms would compare packed with packed.
            ft_scheme_packed: false,
            ..Options::default()
        };
        let opts_on = Options {
            column_driven_update: true,
            ..opts_off.clone()
        };
        let off = solve(&lp, &opts_off);
        let on = solve(&lp, &opts_on);
        assert_eq!(off.status, Status::Optimal, "{name}: carry optimal");
        assert_eq!(on.status, Status::Optimal, "{name}: lever optimal");
        assert_eq!(
            on.objective.to_bits(),
            off.objective.to_bits(),
            "{name}: column-driven FT update changed the objective bits (not byte-identical)"
        );
        assert_eq!(
            on.iters, off.iters,
            "{name}: column-driven FT update changed the iteration path"
        );
        // The scheme pin reached the solve: neither arm ran a packed update, so both ran the carry
        // scheme's update, the only one that has a column-driven delete. (The lever's own firing
        // counter is basis-level and is asserted by `col_u_fires_and_is_bit_identical_through_an_ft_chain`.)
        assert_eq!(
            (on.packed_updates, off.packed_updates),
            (0, 0),
            "{name}: an arm ran the packed scheme — this gate compared packed with packed"
        );
    }
}
