//! The **dense kernels** of the multifrontal factorization: the symmetric rank-`k` update every
//! front applies to its Schur complement and, blocked, to the trailing columns of its own panel.
//!
//! `C −= A · S · Aᵀ` on the lower triangle of a trapezoid, `A` a column-major `m × k` block whose
//! first `n` rows are the columns of `C` and `S` an optional diagonal (the `D` of an `L D Lᵀ`).
//! This is where a large factorization spends its time, so it is written for the register file:
//! an 8 × 4 tile of `C` is accumulated over all `k` in registers, the four columns of `A` that
//! feed it packed and scaled once, and rows are taken in panels that stay in cache while every
//! column tile of `C` reads them. The same code is compiled twice — once for the baseline target
//! and once with AVX2 and FMA — and the faster one is chosen at run time, once.

// The one `unsafe`: calling the AVX2/FMA-compiled instance of the kernel after the processor has
// been checked to support it.
#![allow(unsafe_code)]

use std::sync::OnceLock;

use crate::unchecked::IndexUnchecked;

/// Rows of the tile accumulated in registers.
const MR: usize = 8;
/// Columns of the tile.
const NR: usize = 4;
/// Rows of `A` taken per cache panel.
const MC: usize = 256;

/// Whether the processor runs the AVX2/FMA instance.
fn has_fma() -> bool {
    static FMA: OnceLock<bool> = OnceLock::new();
    *FMA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// `C[i, j] −= Σ_p A[i, p] · s_p · A[j, p]` for `0 ≤ j < n`, `j ≤ i < m`, where `C` is column-major
/// with leading dimension `ldc` and `A` column-major `m × k` with leading dimension `lda`
/// (`n ≤ m`). `scale` is `s` (all ones when `None`). `pack` is reused scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn syrk_trap_sub(
    c: &mut [f64],
    ldc: usize,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    k: usize,
    scale: Option<&[f64]>,
    pack: &mut Vec<f64>,
) {
    syrk_trap::<false>(c, ldc, m, n, a, lda, k, scale, pack);
}

/// [`syrk_trap_sub`] that assigns instead of subtracting: `C[i, j] = −Σ_p A[i, p] · s_p · A[j, p]`
/// on the same lower trapezoid, whatever `C` held there (the rest of `C` is not touched).
#[allow(clippy::too_many_arguments)]
pub(crate) fn syrk_trap_set(
    c: &mut [f64],
    ldc: usize,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    k: usize,
    scale: Option<&[f64]>,
    pack: &mut Vec<f64>,
) {
    if k == 0 {
        for j in 0..n {
            c[j * ldc + j..j * ldc + m].fill(0.0);
        }
        return;
    }
    syrk_trap::<true>(c, ldc, m, n, a, lda, k, scale, pack);
}

#[allow(clippy::too_many_arguments)]
fn syrk_trap<const SET: bool>(
    c: &mut [f64],
    ldc: usize,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    k: usize,
    scale: Option<&[f64]>,
    pack: &mut Vec<f64>,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    debug_assert!(n <= m);
    debug_assert!(c.len() >= (n - 1) * ldc + m);
    debug_assert!(a.len() >= (k - 1) * lda + m);
    #[cfg(target_arch = "x86_64")]
    if has_fma() {
        // SAFETY: `has_fma` confirmed the processor supports AVX2 and FMA, the only requirement of
        // the target-feature function; its body is the same safe code as the baseline instance.
        unsafe { syrk_fma::<SET>(c, ldc, m, n, a, lda, k, scale, pack) };
        return;
    }
    syrk_kernel::<false, SET>(c, ldc, m, n, a, lda, k, scale, pack);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
fn syrk_fma<const SET: bool>(
    c: &mut [f64],
    ldc: usize,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    k: usize,
    scale: Option<&[f64]>,
    pack: &mut Vec<f64>,
) {
    syrk_kernel::<true, SET>(c, ldc, m, n, a, lda, k, scale, pack);
}

/// `x · y + z`, fused where the instance has FMA.
#[inline(always)]
fn madd<const FMA: bool>(x: f64, y: f64, z: f64) -> f64 {
    if FMA { x.mul_add(y, z) } else { x * y + z }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn syrk_kernel<const FMA: bool, const SET: bool>(
    c: &mut [f64],
    ldc: usize,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    k: usize,
    scale: Option<&[f64]>,
    pack: &mut Vec<f64>,
) {
    // The packed, scaled columns of `A` feeding one column tile: `bp[p * NR + q] = s_p A[j+q, p]`.
    if pack.len() < k * NR {
        pack.resize(k * NR, 0.0);
    }
    let bp = &mut pack[..k * NR];
    let mut i0 = 0;
    while i0 < m {
        let i1 = (i0 + MC).min(m);
        // Column tiles whose columns can meet rows of this panel (column j needs rows i ≥ j).
        let mut j = 0;
        while j < n.min(i1) {
            let nr = NR.min(n - j);
            for p in 0..k {
                let s = scale.map_or(1.0, |d| d.iget(p));
                let col = &a[p * lda..p * lda + m];
                for q in 0..NR {
                    bp.iset(p * NR + q, if q < nr { col.iget(j + q) * s } else { 0.0 });
                }
            }
            // Rows of the panel at or below the tile's first column.
            let mut i = i0.max(j);
            while i < i1 {
                let mr = MR.min(i1 - i);
                let mut acc = [[0.0f64; MR]; NR];
                if mr == MR {
                    for p in 0..k {
                        let av = &a[p * lda + i..p * lda + i + MR];
                        let b = &bp[p * NR..p * NR + NR];
                        for q in 0..NR {
                            let bq = b.iget(q);
                            for r in 0..MR {
                                acc[q][r] = madd::<FMA>(av.iget(r), bq, acc[q][r]);
                            }
                        }
                    }
                } else {
                    for p in 0..k {
                        let b = &bp[p * NR..p * NR + NR];
                        for r in 0..mr {
                            let x = a.iget(p * lda + i + r);
                            for q in 0..NR {
                                acc[q][r] = madd::<FMA>(x, b.iget(q), acc[q][r]);
                            }
                        }
                    }
                }
                for q in 0..nr {
                    let col = (j + q) * ldc;
                    // Only the lower triangle: row i + r ≥ column j + q.
                    let r0 = (j + q).saturating_sub(i);
                    for r in r0..mr {
                        if SET {
                            c.iset(col + i + r, -acc[q][r]);
                        } else {
                            *c.iget_mut(col + i + r) -= acc[q][r];
                        }
                    }
                }
                i += MR;
            }
            j += NR;
        }
        i0 = i1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn reference(
        c: &mut [f64],
        ldc: usize,
        m: usize,
        n: usize,
        a: &[f64],
        lda: usize,
        k: usize,
        s: Option<&[f64]>,
    ) {
        for j in 0..n {
            for i in j..m {
                let mut t = 0.0;
                for p in 0..k {
                    t += a[p * lda + i] * s.map_or(1.0, |d| d[p]) * a[p * lda + j];
                }
                c[j * ldc + i] -= t;
            }
        }
    }

    #[test]
    fn matches_the_reference_on_odd_shapes() {
        let mut state = 7u64;
        let mut rnd = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[allow(clippy::cast_precision_loss)]
            let v = (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            v
        };
        for &(m, n, k) in &[
            (1, 1, 1),
            (5, 3, 2),
            (9, 9, 7),
            (17, 6, 3),
            (300, 37, 11),
            (513, 513, 5),
        ] {
            let lda = m + 3;
            let ldc = m + 1;
            let a: Vec<f64> = (0..lda * k).map(|_| rnd()).collect();
            let s: Vec<f64> = (0..k).map(|_| rnd()).collect();
            let c0: Vec<f64> = (0..ldc * n).map(|_| rnd()).collect();
            for scale in [None, Some(&s[..])] {
                let mut want = c0.clone();
                reference(&mut want, ldc, m, n, &a, lda, k, scale);
                // The assigning form, over garbage, is the subtracting one from zero.
                let mut zero = vec![0.0; c0.len()];
                reference(&mut zero, ldc, m, n, &a, lda, k, scale);
                let mut set = c0.clone();
                syrk_trap_set(&mut set, ldc, m, n, &a, lda, k, scale, &mut Vec::new());
                for j in 0..n {
                    for i in j..m {
                        let idx = j * ldc + i;
                        assert!(
                            (zero[idx] - set[idx]).abs() < 1e-12,
                            "set ({m},{n},{k}) at {idx}"
                        );
                    }
                }
                let mut got = c0.clone();
                syrk_trap_sub(&mut got, ldc, m, n, &a, lda, k, scale, &mut Vec::new());
                for idx in 0..want.len() {
                    assert!(
                        (want[idx] - got[idx]).abs() < 1e-12,
                        "({m},{n},{k}) at {idx}"
                    );
                }
            }
        }
    }
}
