//! **Consumption-aware adjacency guard — correctness gate.** With
//! [`Options::column_driven_consumption_guard`] on (and [`Options::column_driven_update`] on — the every-update
//! consumer it is tuned for), the FT commit's patch-vs-invalidate decision uses the relaxed
//! live-nnz guard (`window_nnz × 1.4 ≤ live nnz(U)`) instead of the shipped
//! `window_nnz × 3 ≤ arena idx.len()`. The guard only changes *when* `u_col_adj` is patched vs
//! rebuilt; both paths keep the store equal to a fresh rebuild (the
//! `verify_u_col_adj_matches_rebuild` differential gate asserts this suite-wide), so the solve is
//! **byte-identical** to the carry — this gate asserts the stronger bit-identity, not merely
//! same-optimum. Non-vacuity keys on [`SparseLu::adj_guard_relaxed_count`] (fires only when the
//! relaxed guard *rescued* a wide bump the `× 3` guard would have declined). The wall verdict is
//! measured separately, never here.

use crate::common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit::lp::basis::{Basis, BasisColumns, SparseLu};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::{Solution, Status};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

/// Solve with the paired lever on/off (presolve off so the roster models are solved as-is). The paired
/// arm turns on BOTH the column-driven delete and the consumption-aware guard — the race configuration.
fn solve_arm(lp: &Model, paired: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        column_driven_update: paired,
        column_driven_consumption_guard: paired,
        // PIN IT (ADR 0036 (the maintained column store is labelled by anchor, not by U-position)). The anchored column store is the default since the flip, and its
        // `patch_adj` never evaluates the width guard at all — it has no width term to trade. So an
        // unpinned arm would run a configuration in which THIS gate's subject does not exist, and
        // the ON counter would read 0 by construction. ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default)'s guard is live only under
        // `lp.simplex.factorization.update.column_driven.anchor = false`, which is the configuration this gate is about.
        column_driven_anchor: false,
        // PIN THE SCHEME TOO. Since ADR 0074 (the packed FT-update scheme is the shipped default)
        // the default FT update is the packed scheme, which has its own column-wise U and runs
        // neither the column-driven delete nor this guard. Unpinned, both arms would solve under
        // the packed scheme and the comparison would be packed against packed. The guard lives in
        // the carry scheme (`lp.simplex.factorization.update.scheme = "carry"`), so that is where this gate runs.
        ft_scheme_packed: false,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Same-optimum, fast roster.** The carry (row-driven scan + `× 3` guard) vs the paired config.
/// Expected byte-identical, so the optimum certainly may not move.
#[test]
fn paired_reaches_same_optimum_on_the_fast_roster() {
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

/// A banded basis with genuine U off-diagonals, so an FT bump has real above-window rows and a
/// non-trivial `window_nnz` — wide bumps the `× 3` guard declines but the relaxed guard rescues.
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

/// **Bit-identity through an FT chain (basis level).** The paired config vs the carry across a chain of
/// FT updates: whatever the guard decides (patch vs rebuild), both keep `u_col_adj` equal to a fresh
/// rebuild, so the factorizations stay **bit-identical** — a dense FTRAN/BTRAN must agree to the bit.
/// (Non-vacuity lives in the hard-tier `paired_fires_and_is_bit_identical_on_hard_instances`: a banded
/// synthetic basis has a *dense* inverse, so its FT spikes are near-full-height — it cannot produce the
/// mid-width bumps the relaxed guard rescues, which only arise at real-instance scale. This test still
/// exercises the paired code path + the suite-wide `verify_u_col_adj_matches_rebuild` differential gate
/// on whatever commits do patch.)
#[test]
fn paired_is_bit_identical_through_an_ft_chain() {
    let m = 64;
    let mk = |paired: bool| {
        let mut lu = SparseLu::new(m);
        lu.set_ft_update_column_u(paired);
        lu.set_adj_guard_consumption(paired);
        assert!(lu.refactorize(&banded_basis(m)), "banded basis nonsingular");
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
            "consumption-aware guard not bit-identical to the carry at FTRAN row {i}: {a} vs {b}"
        );
    }
    // And a BTRAN, since it reads the U row store the patch/rebuild rewrote.
    on.btran(&seed, &mut out_on);
    off.btran(&seed, &mut out_off);
    for (i, (&a, &b)) in out_on.iter().zip(&out_off).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "consumption-aware guard BTRAN not bit-identical to the carry at row {i}: {a} vs {b}"
        );
    }
}

/// **Hard-tier non-vacuity + bit-identity** (`#[ignore]`, run per chunk / nightly): a full solve of a
/// deep-FT-chain instance under the paired config must (a) actually **fire** the relaxed guard — rescue
/// wide bumps the `× 3` guard declines (`adj_guard_relaxed_patches > 0` on the paired arm, `== 0` on the
/// carry: the non-vacuity arm) — and (b) still reproduce the carry's objective **to the bit** and its
/// iteration count (the guard is pure cache mechanics; the probe proved these dense heavies have
/// the wide-bump declines the rescue targets). Presolve on (the shipped shape).
#[test]
#[ignore = "hard tier — deep FT chains; run per chunk and nightly"]
fn paired_fires_and_is_bit_identical_on_hard_instances() {
    for name in ["degen3.mps", "25fv47.mps", "greenbea.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse hard fixture");
        // The OFF control must be the OLD CARRY (all three flags off) — explicitly, since ADR 0023 (promote the column-driven FT-update delete + consumption-aware guard as one default)
        // made `Options::default()` the paired config (both ON), which would otherwise make this
        // control fire the guard too and collapse the ON-vs-OFF non-vacuity.
        //
        // ADR 0036 (the maintained column store is labelled by anchor, not by U-position) extends the same trap to a third field, and one step further: the anchored column
        // store is now the default and its `patch_adj` has **no width term to trade**, so it never
        // evaluates this guard at all. Unpinned, BOTH arms would run it and
        // `adj_guard_relaxed_patches` would read 0 by construction — not a declined guard, an absent
        // one. `opts_on` inherits the pin through `..opts_off.clone()`.
        //
        // ADR 0074 (the packed FT-update scheme is the shipped default) moves the same trap one
        // level up: the default FT update is now the packed scheme, which runs none of the carry
        // scheme's column-store machinery, so this guard is live only under `lp.simplex.factorization.update.scheme = "carry"`
        // with `lp.simplex.factorization.update.column_driven.anchor = false`. Unpinned, the ON counter reads 0 by construction (the nightly failure
        // that re-grounded this arm). Both arms pin the carry scheme.
        let opts_off = Options {
            presolve: PresolveMode::On,
            column_driven_update: false,
            column_driven_consumption_guard: false,
            column_driven_anchor: false,
            ft_scheme_packed: false,
            ..Options::default()
        };
        let opts_on = Options {
            column_driven_update: true,
            column_driven_consumption_guard: true,
            ..opts_off.clone()
        };
        let off = solve(&lp, &opts_off);
        let on = solve(&lp, &opts_on);
        assert_eq!(off.status, Status::Optimal, "{name}: carry optimal");
        assert_eq!(on.status, Status::Optimal, "{name}: paired optimal");
        // Non-vacuity: the relaxed guard rescued at least one wide bump the `× 3` guard would decline.
        assert_lever_fired(
            on.adj_guard_relaxed_patches,
            off.adj_guard_relaxed_patches,
            &format!("consumption-aware guard rescuing wide-bump patches on {name}"),
        );
        // Byte-identity: pure cache mechanics — the objective and the iteration path may not move.
        assert_eq!(
            on.objective.to_bits(),
            off.objective.to_bits(),
            "{name}: consumption-aware guard changed the objective bits (not byte-identical)"
        );
        assert_eq!(
            on.iters, off.iters,
            "{name}: consumption-aware guard changed the iteration path"
        );
    }
}
