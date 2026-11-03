//! **The seeded lean dense FTRAN — identity gate.** A dense-routed FTRAN whose right-hand side is
//! sparse (the entering column, a sparse BTRAN result feeding a dense-result τ solve) may seed the
//! packed lean solve's work vector by scattering its `(row, value)` pairs instead of gathering all
//! `m` entries through the row permutation (`Basis::ftran_seeded`). The work vector must be
//! all-zero for the scatter to be a seed at all: the lean U pass zeroes each row as it reads it,
//! and a vector found dirty is zeroed whole first. Either way the vector's contents at the start of
//! the L pass are the same, so the seeded and the gathered solves must agree **bit for bit** — not
//! to a tolerance — on the same factorization, with and without an FT-eta chain, after another
//! solve has dirtied the work vector, and on a right-hand side with no nonzeros at all.
//!
//! Mutation-validated: dropping the zero-on-read store in the lean U pass, or the dirty-vector
//! memset before a sparse seed, leaves stale entries in the work vector and the second seeded solve
//! of a trial disagrees with the gathered one; the shipped path is green.
use einheit::lp::basis::{Basis, BasisColumns, SparseLu};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        (self.next_u64() >> 11) % n
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        lo + (hi - lo) * u
    }
}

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

fn random_basis(rng: &mut Rng, m: usize) -> DenseBasis {
    let mut b = DenseBasis::zeros(m);
    for j in 0..m {
        b.set(j, j, 1.0);
        let extra = rng.below(3) as usize;
        for _ in 0..extra {
            let i = rng.below(m as u64) as usize;
            if i != j {
                b.set(i, j, rng.uniform(-0.3, 0.3));
            }
        }
    }
    b
}

/// A few FT updates so the row permutation is not the identity and the eta pass runs.
fn build_eta_chain(rng: &mut Rng, m: usize, lu: &mut SparseLu) -> usize {
    let chain = 2 + rng.below(5) as usize;
    let mut applied = 0;
    for _ in 0..chain {
        let q: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut d = vec![0.0; m];
        lu.ftran(&q, &mut d);
        let leaving = rng.below(m as u64) as usize;
        if d[leaving].abs() <= 1e-3 {
            continue;
        }
        let q_sparse: Vec<(usize, f64)> = q.iter().copied().enumerate().collect();
        if lu.update(leaving, &d, &q_sparse) {
            applied += 1;
        }
    }
    applied
}

fn sparse_rhs(rng: &mut Rng, m: usize, nnz: usize) -> Vec<(u32, f64)> {
    let mut pairs: Vec<(u32, f64)> = Vec::new();
    for _ in 0..nnz {
        let r = rng.below(m as u64) as u32;
        if !pairs.iter().any(|&(x, _)| x == r) {
            pairs.push((r, rng.uniform(-2.0, 2.0)));
        }
    }
    pairs
}

fn dense_of(pairs: &[(u32, f64)], m: usize) -> Vec<f64> {
    let mut v = vec![0.0; m];
    for &(r, x) in pairs {
        v[r as usize] = x;
    }
    v
}

#[track_caller]
fn assert_bits_equal(seeded: &[f64], gathered: &[f64], what: &str) {
    for (i, (a, b)) in seeded.iter().zip(gathered).enumerate() {
        assert!(
            a.to_bits() == b.to_bits(),
            "{what}: position {i} differs — seeded {a:e} vs gathered {b:e}; the sparse seed must \
             leave the work vector as the gather would have (a stale entry from a dirty vector, \
             or a row the U pass did not zero)"
        );
    }
}

#[test]
fn the_seeded_lean_solve_is_bit_identical_to_the_gathered_one() {
    let mut rng = Rng(0x_2026_0928_0615_D0DEu64);
    let mut lu_seeded_total = 0u64;
    let mut trials_with_etas = 0usize;
    for trial in 0..160u32 {
        let m = 16 + rng.below(40) as usize;
        let bp = random_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        // a bare `SparseLu` carries the carry scheme; the shipped solver selects the packed one
        lu.set_ft_scheme_packed(true);
        lu.set_dense_solve_lean(true);
        assert!(lu.refactorize(&bp), "LU nonsingular");
        if trial % 2 == 1 && build_eta_chain(&mut rng, m, &mut lu) > 0 {
            trials_with_etas += 1;
        }
        // 1. a clean work vector (after the eta chain's own solves): seed, compare.
        let nnz = 1 + rng.below(6) as usize;
        let pairs = sparse_rhs(&mut rng, m, nnz);
        let rhs = dense_of(&pairs, m);
        let mut gathered = vec![0.0; m];
        lu.ftran(&rhs, &mut gathered);
        let mut seeded = vec![0.0; m];
        let mut it = pairs.iter().copied();
        lu.ftran_seeded(&mut it, &mut seeded);
        assert_bits_equal(&seeded, &gathered, "clean work vector");
        // 2. dirty the work vector with a BTRAN (its own borrower of `work`), then seed again:
        //    the memset fallback must make the seed exact.
        let mut y = vec![0.0; m];
        lu.btran(&rhs, &mut y);
        let nnz2 = 1 + rng.below(4) as usize;
        let pairs2 = sparse_rhs(&mut rng, m, nnz2);
        let rhs2 = dense_of(&pairs2, m);
        let mut gathered2 = vec![0.0; m];
        lu.ftran(&rhs2, &mut gathered2);
        let mut seeded2 = vec![0.0; m];
        let mut it2 = pairs2.iter().copied();
        lu.ftran_seeded(&mut it2, &mut seeded2);
        assert_bits_equal(
            &seeded2,
            &gathered2,
            "after a BTRAN dirtied the work vector",
        );
        // 3. two seeded solves back to back — the second rides the first's zero-on-read.
        let mut seeded3 = vec![0.0; m];
        let mut it3 = pairs.iter().copied();
        lu.ftran_seeded(&mut it3, &mut seeded3);
        assert_bits_equal(&seeded3, &gathered, "second seeded solve in a row");
        // 4. an empty right-hand side: bit-identical to the gathered solve of the zero vector
        //    (the passes may leave a signed zero; the seeded solve must leave the same one).
        let zeros = vec![0.0; m];
        let mut gathered0 = vec![f64::NAN; m];
        lu.ftran(&zeros, &mut gathered0);
        let mut seeded0 = vec![f64::NAN; m];
        let mut none = std::iter::empty::<(u32, f64)>();
        lu.ftran_seeded(&mut none, &mut seeded0);
        assert_bits_equal(&seeded0, &gathered0, "empty seed");
        assert!(
            seeded0.iter().all(|v| !v.is_nan()),
            "an empty seed must write every position on trial {trial} with m = {m}"
        );
        lu_seeded_total += lu.dense_solve_seeded_solves();
    }
    assert!(
        trials_with_etas > 0,
        "no FT-eta chain was ever built — the permutation stayed identity on every odd trial"
    );
    assert_eq!(
        lu_seeded_total,
        160 * 4,
        "every seeded call must take the lean sparse-seed path (the non-vacuity observable)"
    );
}

#[test]
fn the_seeded_solve_falls_back_correctly_off_the_lean_path() {
    // The default scatter-then-solve (lean path off): same answer as the gathered solve, bit for
    // bit — the seam's contract holds on every basis, not only the one that seeds directly.
    let mut rng = Rng(0x_0615_2026_0928_5EEDu64);
    for _ in 0..40u32 {
        let m = 16 + rng.below(24) as usize;
        let bp = random_basis(&mut rng, m);
        let mut lu = SparseLu::new(m);
        lu.set_ft_scheme_packed(true);
        lu.set_dense_solve_lean(false);
        assert!(lu.refactorize(&bp), "LU nonsingular");
        build_eta_chain(&mut rng, m, &mut lu);
        let nnz = 1 + rng.below(5) as usize;
        let pairs = sparse_rhs(&mut rng, m, nnz);
        let rhs = dense_of(&pairs, m);
        let mut gathered = vec![0.0; m];
        lu.ftran(&rhs, &mut gathered);
        let mut seeded = vec![0.0; m];
        let mut it = pairs.iter().copied();
        lu.ftran_seeded(&mut it, &mut seeded);
        assert_bits_equal(&seeded, &gathered, "non-lean fallback");
        assert_eq!(
            lu.dense_solve_seeded_solves(),
            0,
            "the fallback never counts as a direct seed"
        );
    }
}
