//! The packed FTRAN's key-ordered legs push no children of a node solved to an exact zero. A
//! child no nonzero node reaches keeps its entry value, so the solve returns what the full
//! closure's solve returns, bit for bit: this gate solves the same right-hand sides — exact-zero
//! seeds among them — on two factorizations of one basis through one update chain, the key-ordered
//! legs on one and the reach-then-order pass on the other, and compares every value and the
//! support; and it checks the key-ordered walk is the shorter one.

use einheit::lp::basis::{Basis, BasisColumns, SparseLu, SparseVec};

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

/// Dense `m×m` basis as a [`BasisColumns`] view (column-major store).
struct DenseBasis {
    m: usize,
    a: Vec<f64>,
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

/// Unit diagonal plus at most one small entry per column: nonsingular, and sparse enough that a
/// seed's closure is a small part of the basis.
fn random_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut a = vec![0.0; m * m];
    for j in 0..m {
        a[j * m + j] = 1.0;
        for _ in 0..rng.below(2) {
            let i = rng.below(m as u64) as usize;
            if i != j {
                a[j * m + i] = rng.uniform(-0.3, 0.3);
            }
        }
    }
    DenseBasis { m, a }
}

/// A packed factorization (the scheme the solver runs) that routes every FTRAN hyper-sparse.
fn lu(m: usize, key_order: bool) -> SparseLu {
    let lu = SparseLu::new(m)
        .ft_scheme_by_name("packed")
        .expect("'packed' is a valid scheme name")
        .hyper_ftran(1.0);
    lu.set_solve_key_order(key_order);
    lu
}

/// One update applied identically to both factorizations: a sparse entering column replaces
/// `leaving` when its pivot is usable on both.
fn update_both(a: &mut SparseLu, b: &mut SparseLu, rng: &mut Rng, m: usize) {
    let leaving = rng.below(m as u64) as usize;
    let mut q = vec![0.0; m];
    q[leaving] = 1.0;
    for _ in 0..3 {
        q[rng.below(m as u64) as usize] = rng.uniform(-0.5, 0.5);
    }
    let (mut da, mut db) = (vec![0.0; m], vec![0.0; m]);
    a.ftran(&q, &mut da);
    b.ftran(&q, &mut db);
    assert_eq!(da, db, "the dense solves of the two factorizations agree");
    if da[leaving].abs() <= 1e-3 {
        return;
    }
    let sparse: Vec<(usize, f64)> = q
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v != 0.0)
        .map(|(i, &v)| (i, v))
        .collect();
    assert_eq!(
        a.update(leaving, &da, &sparse),
        b.update(leaving, &db, &sparse)
    );
}

#[test]
fn the_stop_returns_the_full_closures_values_on_a_shorter_walk() {
    let mut rng = Rng(0x0000_215E_7AC7_2E20_u64);
    let mut shorter = 0usize;
    for _ in 0..40 {
        let m = 200 + rng.below(100) as usize;
        let basis = random_basis(&mut rng, m);
        let mut keyed = lu(m, true);
        let mut reach = lu(m, false);
        assert!(keyed.refactorize(&basis) && reach.refactorize(&basis));
        for _ in 0..rng.below(8) {
            update_both(&mut keyed, &mut reach, &mut rng, m);
        }
        for _ in 0..6 {
            // two nonzero seeds and two exact-zero seeds, listed in the support
            let mut rhs = SparseVec::zeros(m);
            for k in 0..4 {
                let i = rng.below(m as u64) as u32;
                if rhs.index.contains(&i) {
                    continue;
                }
                rhs.index.push(i);
                rhs.values[i as usize] = if k < 2 { rng.uniform(-2.0, 2.0) } else { 0.0 };
            }
            let (mut out_k, mut out_r) = (SparseVec::zeros(m), SparseVec::zeros(m));
            let w0 = (keyed.work(), reach.work());
            keyed.ftran_sparse(&rhs, &mut out_k);
            reach.ftran_sparse(&rhs, &mut out_r);
            let walked = (keyed.work() - w0.0, reach.work() - w0.1);
            for i in 0..m {
                assert_eq!(
                    out_k.values[i].to_bits(),
                    out_r.values[i].to_bits(),
                    "value {i} differs: {} against {}",
                    out_k.values[i],
                    out_r.values[i]
                );
            }
            let (mut sk, mut sr) = (out_k.index.clone(), out_r.index.clone());
            sk.sort_unstable();
            sr.sort_unstable();
            assert_eq!(sk, sr, "the supports differ");
            assert!(walked.0 <= walked.1, "the stop walked more: {walked:?}");
            if walked.0 < walked.1 {
                shorter += 1;
            }
        }
    }
    assert!(
        shorter > 0,
        "no exact-zero seed shortened a walk; the gate is vacuous"
    );
}

/// A lower-bidiagonal basis is a chain: an exact-zero seed early in it reaches every later row
/// structurally, and none of them numerically.
#[test]
fn an_exact_zero_seed_on_a_chain_walks_only_itself() {
    let m = 100;
    let mut a = vec![0.0; m * m];
    for j in 0..m {
        a[j * m + j] = 1.0;
        if j + 1 < m {
            a[j * m + j + 1] = 0.5;
        }
    }
    let basis = DenseBasis { m, a };
    let mut keyed = lu(m, true);
    let mut reach = lu(m, false);
    assert!(keyed.refactorize(&basis) && reach.refactorize(&basis));
    let mut rhs = SparseVec::zeros(m);
    rhs.index.push(10); // exact zero
    rhs.index.push(80);
    rhs.values[80] = 1.0;
    let (mut out_k, mut out_r) = (SparseVec::zeros(m), SparseVec::zeros(m));
    let w0 = (keyed.work(), reach.work());
    keyed.ftran_sparse(&rhs, &mut out_k);
    reach.ftran_sparse(&rhs, &mut out_r);
    let walked = (keyed.work() - w0.0, reach.work() - w0.1);
    for i in 0..m {
        assert_eq!(
            out_k.values[i].to_bits(),
            out_r.values[i].to_bits(),
            "value {i}"
        );
    }
    assert!(
        walked.0 < walked.1,
        "the stop did not shorten the chain's walk: {walked:?}"
    );
}
