//! **The shifted-row append off elim's walk — correctness gate.** With
//! [`Options::shift_in_elimination`] on, the FT update's shifted-row append pass reads the list of
//! `(U-position, anchor, value)` triples the *elimination* collected while walking the bump window,
//! instead of re-gathering `spike[u_perm[k]]` at every position in `[s+1, t]` a second time.
//!
//! **The claim this gate defends is bit-identity, not same-optimum.** The elimination already visits
//! every U-position in the window, in ascending order, and already loads the spike entry there — so
//! the list it hands over is, entry for entry, what the carry's own loop would have gathered, in the
//! carry's own order. Nothing about the appends, the class-2 adjacency inserts, or their sequence
//! moves; only the *second walk of the window* disappears.
//!
//! The failure mode that matters is therefore a **dropped or duplicated shifted-row entry** — a
//! missing spike sub-diagonal in `U` that no longer factors the basis. That is invisible to a
//! two-arm objective compare on a short chain (both arms would still be "an" LU) but not to the
//! from-scratch-refactorize oracle below, which is the arm written specifically to catch it.
//!
//! Non-vacuity is a **pair**, because either half alone passes on nothing: `shift_elim_updates`
//! proves the branch ran, and `shift_elim_entries` proves the bump windows carried entries to append
//! (a chain of one-position bumps would fire the branch on every update and cover nothing at all).
//! The wall verdict lives in the factor-1.3 campaign's experiment pages, never here.

use crate::common;

use common::{FeasBand, assert_lever_fired, assert_same_optimum, fixture};
use einheit::lp::basis::{Basis, BasisColumns, SparseLu, SparseVec};
use einheit::lp::simplex::{Options, PresolveMode, solve};
use einheit::lp::solution::{Solution, Status};
use einheit::model::Model;
use einheit::model::mps::parse_mps;

/// Solve with the lever on/off. Presolve off so the roster models are solved as-is; the append pass
/// is the only difference.
///
/// Both arms pin the carry FT scheme. The shifted-row append is a pass of the carry scheme's bump
/// retriangularization, and since ADR 0074 (the packed FT-update scheme is the shipped default) the
/// default update is the packed scheme, which has no such pass: unpinned, both arms would run the
/// packed scheme and the lever would not exist in either.
fn solve_arm(lp: &Model, rides: bool) -> Solution {
    let opts = Options {
        presolve: PresolveMode::Off,
        shift_in_elimination: rides,
        ft_scheme_packed: false,
        ..Options::default()
    };
    solve(lp, &opts)
}

/// **Same-optimum, fast roster** — the cheap outer net. Bit-identity is asserted below; this arm
/// exists so a gross divergence surfaces on a whole solve, not only on a synthetic chain.
#[test]
fn rides_elim_reaches_same_optimum_on_the_fast_roster() {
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

/// A banded basis with genuine U off-diagonals, so an FT bump has a **wide** window with real
/// shifted rows. A pure diagonal would make both arms trivially identical: the window would be one
/// position long and the pass the lever replaces would have had nothing to gather.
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
/// reachability path is on the covered side of the oracle arm.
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
            "{what}: the elim-driven append is not bit-identical to the window gather at index \
             {i}: {a:e} vs {b:e}"
        );
    }
}

/// Drive a chain of FT updates on the banded basis. `anchor` selects the **column store frame**: the
/// lever's class-2 adjacency inserts run through `adj_insert`, whose label semantics and insert
/// policy differ between the anchored store (ADR 0036 (the maintained column store is labelled by anchor, not by U-position), the shipped default) and the sorted
/// U-position carry — so both frames are exercised rather than only the default.
fn banded_chain(m: usize, rides: bool, anchor: bool) -> SparseLu {
    let mut lu = SparseLu::new(m)
        .shift_in_elimination(rides)
        .column_driven_anchor(anchor);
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

/// **Non-vacuity + bit-identity through an FT chain, in both column-store frames.** The lever must
/// fire *and* have had entries to append, and the factorization it leaves behind must solve
/// identically to the carry's — bit for bit, on a dense FTRAN and a dense BTRAN, both of which read
/// the U row store the append pass wrote into.
#[test]
fn rides_elim_fires_and_is_bit_identical_through_an_ft_chain() {
    let m = 48;
    for anchor in [false, true] {
        let frame = if anchor { "anchored" } else { "U-position" };
        let on = banded_chain(m, true, anchor);
        let off = banded_chain(m, false, anchor);

        assert_lever_fired(
            on.shift_elim_update_count(),
            off.shift_elim_update_count(),
            &format!("the elim-driven shifted-row append ({frame} store)"),
        );
        // The coverage half. `shift_elim_updates > 0` only says the branch was taken; a chain whose
        // every bump was one position wide would take it and append nothing, and every assertion
        // below would then hold for a lever that did no work.
        assert!(
            on.shift_elim_entry_count() > 0,
            "{frame}: the lever appended no shifted-row entries — every bump window was empty, so \
             this arm covered nothing"
        );

        let mut seed = vec![0.0; m];
        seed[3] = 1.0;
        seed[m - 2] = -2.0;
        seed[m / 2] = 0.75;
        let (mut out_on, mut out_off) = (vec![0.0; m], vec![0.0; m]);
        on.ftran(&seed, &mut out_on);
        off.ftran(&seed, &mut out_off);
        assert_bits_equal(&out_on, &out_off, &format!("dense FTRAN ({frame} store)"));
        on.btran(&seed, &mut out_on);
        off.btran(&seed, &mut out_off);
        assert_bits_equal(&out_on, &out_off, &format!("dense BTRAN ({frame} store)"));
    }
}

/// **The oracle arm: forced re-pivot chains against a from-scratch refactorize.** This is the arm
/// written for this lever's actual failure mode. A two-arm bit compare catches a *divergence*
/// between the arms; it cannot catch the ON arm silently dropping a spike sub-diagonal and the
/// resulting `U` still being self-consistent enough to solve. Solving like a clean LU of the
/// reconstructed basis `B'` after every accepted update can only hold if every entry the carry would
/// have appended was appended. Asserted on a **sparse** RHS as well as a dense one, so the
/// hyper-sparse U reachability — which walks exactly the adjacency the class-2 inserts maintain — is
/// on the covered path.
#[test]
fn rides_elim_matches_from_scratch_refactorize_through_forced_repivot_chains() {
    let mut rng = Rng(0x_1403_0BA5_6000_2026);
    let mut chains = 0u32;
    let mut entries = 0u64;
    for trial in 0..40u32 {
        let m = 40 + rng.below(20) as usize;
        let b = sparse_basis(&mut rng, m);

        // Alternate the store frame across trials so the oracle covers both `adj_insert` policies.
        let mut lu = SparseLu::new(m)
            .shift_in_elimination(true)
            .column_driven_anchor(trial % 2 == 0);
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
            assert_close(&got, &want, "elim-driven FTRAN vs from-scratch refactorize");
            fresh.btran(&dense, &mut want);
            lu.btran(&dense, &mut got);
            assert_close(&got, &want, "elim-driven BTRAN vs from-scratch refactorize");

            // Sparse RHS — the hyper-sparse reachability path over the maintained adjacency.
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
                    "elim-driven sparse FTRAN vs from-scratch refactorize",
                );
                fresh.btran_sparse(&rhs, &mut want_s);
                lu.btran_sparse(&rhs, &mut got_s);
                assert_close(
                    &got_s.values,
                    &want_s.values,
                    "elim-driven sparse BTRAN vs from-scratch refactorize",
                );
            }
        }
        if accepted >= 2 {
            chains += 1;
        }
        entries += lu.shift_elim_entry_count();
        assert!(
            lu.shift_elim_update_count() as usize >= accepted,
            "the elim-driven append did not run for every accepted update"
        );
    }
    assert!(
        chains >= 20,
        "only {chains} chains reached two accepted updates — the composed-spike case is undercovered"
    );
    assert!(
        entries > 0,
        "no shifted-row entry was appended across 40 chains — the oracle covered no bump window"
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
/// instance under the lever must reproduce the carry's objective **to the bit** and its iteration
/// count. Presolve on (the shipped shape).
#[test]
#[ignore = "hard tier — deep FT chains; run per chunk and nightly"]
fn rides_elim_is_bit_identical_on_a_hard_instance() {
    for name in ["degen3.mps", "25fv47.mps", "greenbea.mps"] {
        let lp = parse_mps(&fixture(name)).expect("parse hard fixture");
        // PIN IT at every arm-construction site. The carry arm must be the compiled default *minus*
        // this lever; if the default ever flips, an unpinned `..Options::default()` would make both
        // arms the lever and the one assertion that proves bit-identity would pass vacuously.
        //
        // The same holds one level up for the FT scheme, per
        // ADR 0074 (the packed FT-update scheme is the shipped default): the default update is the
        // packed scheme, which has no shifted-row append pass, so an unpinned pair of arms runs the
        // lever in neither and the non-vacuity arm below reads 0 (the nightly failure that
        // re-grounded this arm). The lever lives in the carry scheme, `lp.simplex.factorization.update.scheme = "carry"`, and both
        // arms pin it.
        let opts_off = Options {
            presolve: PresolveMode::On,
            shift_in_elimination: false,
            ft_scheme_packed: false,
            ..Options::default()
        };
        let opts_on = Options {
            shift_in_elimination: true,
            ..opts_off.clone()
        };
        let off = solve(&lp, &opts_off);
        let on = solve(&lp, &opts_on);
        assert_eq!(off.status, Status::Optimal, "{name}: carry optimal");
        assert_eq!(on.status, Status::Optimal, "{name}: lever optimal");
        assert_eq!(
            on.objective.to_bits(),
            off.objective.to_bits(),
            "{name}: the elim-driven append changed the objective bits (not bit-identical)"
        );
        assert_eq!(
            on.iters, off.iters,
            "{name}: the elim-driven append changed the iteration path"
        );
        // NON-VACUITY. Bit-identity makes every observable agree between the arms, which is exactly
        // what would make a mis-wired lever look like a pass — two identical carries agree too. The
        // guard-only counters are the only thing distinguishing "identical because the lever is
        // exact" from "identical because the lever never ran".
        assert!(
            on.shift_elim_updates > 0,
            "{name}: the lever took no update — this arm proved nothing"
        );
        assert!(
            on.shift_elim_entries > 0,
            "{name}: the lever appended no shifted-row entries — this arm proved nothing"
        );
        assert_eq!(
            off.shift_elim_updates, 0,
            "{name}: the carry arm ran the lever ({} updates) — it is not a carry",
            off.shift_elim_updates
        );
    }
}
