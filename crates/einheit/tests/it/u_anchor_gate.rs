//! **The anchored column store — correctness gate.** With [`Options::column_driven_anchor`] on, the
//! maintained `u_col_adj` labels its per-column lists by **base row id** (the row's *anchor*, which
//! the bump permutation never moves) instead of by U-position, drops the sorted-order invariant, and
//! deletes by swap-with-last. The FT commit's class-3 relabel sweep then has nothing to rewrite and
//! is deleted outright.
//!
//! **The claim this gate defends is bit-identity, not same-optimum.** The store's edge set and value
//! lane are untouched; only the label frame and the intra-list order move, and neither reaches the
//! arithmetic:
//!
//! - the colscatter U back-solve scatters `out[row] -= u·x` to **distinct** rows within a column, so
//!   no accumulator sees a reassociated sum;
//! - the sparse U reachability sorts `reach.topo` before the numeric pass, so only the reachable
//!   *set* is observable, never the DFS discovery order the list order feeds.
//!
//! (Had the change reordered a `u_rows` **row**, that would be a different class — the dense and
//! sparse U back-solves sum a row as a dot product, so reordering one reassociates it. This gate
//! would then assert same-optimum. It does not, because the row store is untouched.)
//!
//! Non-vacuity keys on [`SparseLu::anchor_update_count`], present in a release build. The stronger
//! mechanical arm asserts the *chain* property the lever exists for: with no width guard left to
//! decline a patch, the store never lapses cold, so **every** committed update also takes the
//! column-driven above-window path. The wall verdict lives in the factor-1.3 campaign's experiment
//! pages, never here.

use crate::common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit::lp::basis::{Basis, BasisColumns, SparseLu, SparseVec};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::{Solution, Status};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

/// Solve with the anchored store on/off. Presolve off so the roster models are solved as-is; the
/// column store is the only difference.
///
/// Both arms pin the carry FT scheme. The anchored store is the carry scheme's maintained column
/// store, and since ADR 0074 (the packed FT-update scheme is the shipped default) the default update
/// is the packed scheme, which keeps its own column-wise U and never reads it: unpinned, both arms
/// would run the packed scheme and the store under test would not exist in either.
fn solve_arm(lp: &Model, anchor: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        column_driven_anchor: anchor,
        ft_scheme_packed: false,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Same-optimum, fast roster** — the cheap outer net. Bit-identity is asserted below; this arm
/// exists so a gross divergence surfaces on a whole solve, not only on a synthetic chain.
#[test]
fn anchor_reaches_same_optimum_on_the_fast_roster() {
    for name in ["afiro.mps", "adlittle.mps", "maximize.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse fixture");
        let oracle = solve_arm(&lp, false);
        let challenger = solve_arm(&lp, true);
        assert_same_optimum(name, &lp, &oracle, &challenger, FeasBand::Absolute);
    }
}

// --- basis-level arms ---------------------------------------------------------------------------

/// Tiny deterministic LCG (mirrors the other einheit-lp test binaries).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + u * (hi - lo)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// Dense `m×m` basis that is also a [`BasisColumns`] view (column-major store).
struct DenseBasis {
    m: usize,
    a: Vec<f64>, // a[j*m + i] = B[i][j]
}
impl DenseBasis {
    fn zeros(m: usize) -> Self {
        Self {
            m,
            a: vec![0.0; m * m],
        }
    }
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
/// non-trivial window to relabel (a pure diagonal would make both arms trivially identical — the
/// class-3 sweep the lever deletes would have had nothing to do either).
fn banded_basis(m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for i in 0..m {
        b.set(i, i, 2.0);
        if i + 1 < m {
            b.set(i, i + 1, 1.0);
        }
        if i + 2 < m {
            b.set(i, i + 2, 0.4);
        }
    }
    b
}

/// A random **sparse, well-conditioned** basis: strong unit-ish diagonal plus a few small
/// off-diagonals, so a sparse RHS solves to a genuinely sparse result and the hyper-sparse
/// reachability path — the anchored store's other consumer — actually engages.
fn sparse_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for i in 0..m {
        b.set(i, i, if rng.below(2) == 0 { 1.0 } else { -1.0 });
        for j in 0..m {
            if i != j && rng.below(20) < 1 {
                b.set(i, j, rng.uniform(-0.25, 0.25));
            }
        }
    }
    b
}

fn sparse_vec_from(dense: &[f64]) -> SparseVec {
    let mut v = SparseVec::zeros(dense.len());
    v.scatter_from_dense(dense);
    v
}

/// Both arms must produce the same buffer **to the bit**.
#[track_caller]
fn assert_bits_equal(on: &[f64], off: &[f64], what: &str) {
    assert_eq!(on.len(), off.len(), "{what}: length mismatch");
    for (i, (&a, &b)) in on.iter().zip(off).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}: anchored store not bit-identical to the carry at index {i}: {a:e} vs {b:e}"
        );
    }
}

/// Build a `SparseLu` and drive a chain of FT updates on the banded basis. Both flags move together
/// on purpose: the anchored store's payoff *is* the column-driven above-window pass it keeps warm,
/// and the driver rejects the orphan form, so gating anything else would measure a config the solver
/// refuses to run.
fn banded_chain(m: usize, anchor: bool) -> SparseLu {
    let mut lu = SparseLu::new(m).column_driven_anchor(anchor);
    lu.set_ft_update_column_u(true);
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
}

/// **Non-vacuity + bit-identity through an FT chain.** The lever must fire, and the factorization it
/// leaves behind must solve identically to the carry's — bit for bit, on a dense FTRAN and a dense
/// BTRAN (which read the U row store the commit rewrote).
#[test]
fn anchor_fires_and_is_bit_identical_through_an_ft_chain() {
    let m = 48;
    let on = banded_chain(m, true);
    let off = banded_chain(m, false);

    assert_lever_fired(
        on.anchor_update_count(),
        off.anchor_update_count(),
        "the anchored column store on the banded FT chain",
    );

    let mut seed = vec![0.0; m];
    seed[3] = 1.0;
    seed[m - 2] = -2.0;
    seed[m / 2] = 0.75;
    let (mut out_on, mut out_off) = (vec![0.0; m], vec![0.0; m]);
    on.ftran(&seed, &mut out_on);
    off.ftran(&seed, &mut out_off);
    assert_bits_equal(&out_on, &out_off, "dense FTRAN after the banded FT chain");
    on.btran(&seed, &mut out_on);
    off.btran(&seed, &mut out_off);
    assert_bits_equal(&out_on, &out_off, "dense BTRAN after the banded FT chain");
}

/// **The colscatter consumer, which is default-off and would otherwise never run under the lever.**
/// `lu_ftran`'s column-scatter U back-solve is the one consumer that reads the store's
/// **value lane** and its labels together, and the anchored arm drops a `u_perm` gather there. It
/// ships default-off, so every other arm in this file leaves that code path cold. Turning it on in
/// both arms isolates the label frame: colscatter-vs-dot-product reassociates (that is
/// `u_back_colscatter_gate`'s subject, not this one), but colscatter-anchored vs colscatter-carry
/// scatters the same values to the same distinct rows and must agree to the bit.
#[test]
fn anchor_is_bit_identical_under_the_colscatter_consumer() {
    let m = 48;
    let mk = |anchor: bool| {
        let mut lu = SparseLu::new(m).column_driven_anchor(anchor);
        lu.set_ft_update_column_u(true);
        lu.set_u_back_colscatter(true);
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
    assert!(
        on.colscatter_ftran_count() > 0,
        "the colscatter U back-solve never ran — this arm covered nothing"
    );
    assert_eq!(
        on.colscatter_ftran_count(),
        off.colscatter_ftran_count(),
        "the arms took the colscatter path a different number of times"
    );

    let mut seed = vec![0.0; m];
    seed[3] = 1.0;
    seed[m - 2] = -2.0;
    seed[m / 2] = 0.75;
    let (mut out_on, mut out_off) = (vec![0.0; m], vec![0.0; m]);
    on.ftran(&seed, &mut out_on);
    off.ftran(&seed, &mut out_off);
    assert_bits_equal(
        &out_on,
        &out_off,
        "colscatter FTRAN after the banded FT chain",
    );
}

/// **The chain property the lever exists for.** Without a width guard nothing declines a patch, so
/// the store can never lapse cold — and a warm store is exactly the precondition the column-driven
/// above-window pass tests. Under the carry this equality does *not* hold (a declined wide bump
/// invalidates the store and the next updates fall back to the row-driven scan), so asserting it is
/// asserting the mechanism, not restating the flag.
#[test]
fn anchor_keeps_the_store_warm_for_every_update() {
    let on = banded_chain(48, true);
    assert!(
        on.anchor_update_count() > 0,
        "the FT chain committed nothing"
    );
    assert_eq!(
        on.col_u_update_count(),
        on.anchor_update_count(),
        "the anchored store went cold: {} of {} committed updates took the column-driven \
         above-window path, so a patch was declined or an invalidation slipped through",
        on.col_u_update_count(),
        on.anchor_update_count(),
    );
}

/// **The oracle arm: forced re-pivot chains against a from-scratch refactorize.** After each accepted
/// update the anchored-store factorization must solve like a clean LU of the reconstructed basis
/// `B'` — the property that catches a store bug the two-arm bit comparison cannot, namely both arms
/// tracking the *same wrong* inverse. Driven to at least two accepted updates so the composed spike
/// (the hard case) is always exercised, and asserted on a **sparse** RHS as well as a dense one so
/// the hyper-sparse U reachability — the consumer that reads an anchored label and looks its
/// U-position up — is on the covered path.
#[test]
fn anchor_matches_from_scratch_refactorize_through_forced_repivot_chains() {
    let mut rng = Rng(0x_A0C4_0113_6000_2026);
    let mut chains = 0u32;
    for _ in 0..40u32 {
        let m = 40 + rng.below(20) as usize;
        let b = sparse_basis(&mut rng, m);

        let mut lu = SparseLu::new(m).column_driven_anchor(true);
        lu.set_ft_update_column_u(true);
        assert!(lu.refactorize(&b), "LU nonsingular");
        let mut bp = DenseBasis::zeros(m);
        bp.a.copy_from_slice(&b.a);

        let target = 2 + rng.below(5) as usize;
        let (mut accepted, mut attempts) = (0usize, 0usize);
        while accepted < target && attempts < 200 {
            attempts += 1;
            let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let mut d = vec![0.0; m];
            lu.ftran(&q, &mut d);
            let leaving = rng.below(m as u64) as usize;
            if d[leaving].abs() <= 1e-3 {
                continue; // tiny pivot — the driver would pick another row
            }
            let q_sparse: Vec<(usize, f64)> = q
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v != 0.0)
                .map(|(i, &v)| (i, v))
                .collect();
            if !lu.update(leaving, &d, &q_sparse) {
                continue; // FT declined this pivot (its own safety check)
            }
            for (i, &v) in q.iter().enumerate() {
                bp.set(i, leaving, v);
            }
            accepted += 1;

            let mut fresh = SparseLu::new(m);
            assert!(
                fresh.refactorize(&bp),
                "reconstructed basis B' nonsingular after {accepted} update(s)"
            );

            // Dense RHS — the dense-fallback solves.
            let dense: Vec<f64> = (0..m).map(|_| rng.uniform(-5.0, 5.0)).collect();
            let (mut want, mut got) = (vec![0.0; m], vec![0.0; m]);
            fresh.ftran(&dense, &mut want);
            lu.ftran(&dense, &mut got);
            assert_close(&got, &want, "anchored FTRAN vs from-scratch refactorize");
            fresh.btran(&dense, &mut want);
            lu.btran(&dense, &mut got);
            assert_close(&got, &want, "anchored BTRAN vs from-scratch refactorize");

            // Sparse RHS — the hyper-sparse reachability path, where the anchored labels are read.
            let mut sp = vec![0.0; m];
            for _ in 0..2 {
                sp[rng.below(m as u64) as usize] = rng.uniform(-5.0, 5.0);
            }
            let rhs = sparse_vec_from(&sp);
            if rhs.is_sparse(0.10) {
                let (mut want_s, mut got_s) = (SparseVec::zeros(m), SparseVec::zeros(m));
                fresh.ftran_sparse(&rhs, &mut want_s);
                lu.ftran_sparse(&rhs, &mut got_s);
                assert_close(
                    &got_s.values,
                    &want_s.values,
                    "anchored sparse FTRAN vs from-scratch refactorize",
                );
                fresh.btran_sparse(&rhs, &mut want_s);
                lu.btran_sparse(&rhs, &mut got_s);
                assert_close(
                    &got_s.values,
                    &want_s.values,
                    "anchored sparse BTRAN vs from-scratch refactorize",
                );
            }
        }
        if accepted >= 2 {
            chains += 1;
        }
        assert!(
            lu.anchor_update_count() as usize >= accepted,
            "the anchored path did not run for every accepted update"
        );
    }
    assert!(
        chains >= 20,
        "only {chains} chains reached two accepted updates — the composed-spike case is undercovered"
    );
}

/// Scale-relative agreement between two *different* factorizations of the same basis (the FT chain
/// and a clean rebuild reassociate, so this is a tolerance, not a bit, comparison).
#[track_caller]
fn assert_close(got: &[f64], want: &[f64], what: &str) {
    let scale = want.iter().fold(0.0_f64, |a, &x| a.max(x.abs()));
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-7 * (1.0 + scale),
            "{what}: diverged at {i} — got {g:e}, want {w:e} (scale {scale:e})"
        );
    }
}

/// **Hard-tier bit-identity** (`#[ignore]`, run per chunk / nightly): a full solve of a deep-FT-chain
/// instance under the anchored store must reproduce the carry's objective **to the bit** and its
/// iteration count. Presolve on (the shipped shape).
#[test]
#[ignore = "hard tier — deep FT chains; run per chunk and nightly"]
fn anchor_is_bit_identical_on_a_hard_instance() {
    for name in ["degen3.mps", "25fv47.mps", "greenbea.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse hard fixture");
        let opts_off = Options {
            presolve: PresolveMode::On,
            // PIN IT. Since the flip, a bare `Options::default()` carries `column_driven_anchor: true`, so an
            // unpinned carry arm would be the LEVER and this gate would compare the lever against
            // itself — a vacuous pass on the one assertion that proves bit-identity.
            column_driven_anchor: false,
            // …and pin the carry FT scheme, per
            // ADR 0074 (the packed FT-update scheme is the shipped default): the default update is
            // the packed scheme, which never touches the anchored store, so unpinned arms compare
            // packed with packed and the non-vacuity arm below reads 0 (the nightly failure that
            // re-grounded this arm). The anchored store lives in the carry scheme,
            // `lp.simplex.factorization.update.scheme = "carry"`; `opts_on` inherits the pin.
            ft_scheme_packed: false,
            ..Options::default()
        };
        let opts_on = Options {
            column_driven_anchor: true,
            ..opts_off.clone()
        };
        let off = solve(&lp, &opts_off);
        let on = solve(&lp, &opts_on);
        assert_eq!(off.status, Status::Optimal, "{name}: carry optimal");
        assert_eq!(on.status, Status::Optimal, "{name}: lever optimal");
        assert_eq!(
            on.objective.to_bits(),
            off.objective.to_bits(),
            "{name}: the anchored store changed the objective bits (not bit-identical)"
        );
        assert_eq!(
            on.iters, off.iters,
            "{name}: the anchored store changed the iteration path"
        );
        // NON-VACUITY. Bit-identity makes every observable agree between the arms, which is exactly
        // what would make a mis-wired lever look like a pass — two identical carries agree too. The
        // guard-only counter is the only thing that distinguishes "identical because the lever is
        // exact" from "identical because the lever never ran".
        assert!(
            on.anchor_updates > 0,
            "{name}: the anchored store committed no updates — this arm proved nothing"
        );
        assert_eq!(
            off.anchor_updates, 0,
            "{name}: the carry arm ran the anchored store ({} commits) — it is not a carry",
            off.anchor_updates
        );
    }
}
