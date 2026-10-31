//! Exact dyadic rationals `m·2^e` — the number type of the GMI derivation.
//!
//! Every `f64` is a dyadic rational, and sums, differences, products and floors of dyadic
//! rationals are dyadic again. A GMI cut at divisor 1, multiplied by `1 − f0`, has only such
//! quantities in it (see [`super::gmi`]), so it can be derived exactly on shifted integers:
//! no gcd per operation, which is what makes [`BigRational`] arithmetic slow on dense rows.
//! Converting to `f64` goes through the unreduced ratio (`Ratio::new_raw`), which `num-rational`
//! rounds correctly, so a conversion here returns the same `f64` as converting the equal
//! [`BigRational`].

use num_bigint::BigInt;
use num_rational::{BigRational, Ratio};
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::cmp::Ordering;

/// A finite `f64` as the exact pair `(m, e)` with value `m·2^e`.
fn parts(f: f64) -> (i64, i64) {
    let bits = f.to_bits();
    let sign = if bits >> 63 == 0 { 1 } else { -1 };
    let exp = ((bits >> 52) & 0x7ff) as i64;
    let frac = (bits & 0x000f_ffff_ffff_ffff) as i64;
    if exp == 0 {
        (sign * frac, -1074) // subnormal (or zero)
    } else {
        (sign * (frac | 1 << 52), exp - 1075)
    }
}

/// An exact dyadic rational `m·2^e`.
#[derive(Debug, Clone)]
pub(crate) struct Dyadic {
    m: BigInt,
    e: i64,
}

impl Dyadic {
    pub(crate) fn zero() -> Self {
        Dyadic {
            m: BigInt::zero(),
            e: 0,
        }
    }

    /// A finite `f64`, exactly.
    pub(crate) fn from_f64(f: f64) -> Self {
        let (m, e) = parts(f);
        Dyadic {
            m: BigInt::from(m),
            e,
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.m.is_zero()
    }

    pub(crate) fn is_positive(&self) -> bool {
        self.m.is_positive()
    }

    pub(crate) fn is_negative(&self) -> bool {
        self.m.is_negative()
    }

    /// `self += m·2^e`.
    pub(crate) fn add_raw(&mut self, m: BigInt, e: i64) {
        if m.is_zero() {
            return;
        }
        if self.m.is_zero() {
            (self.m, self.e) = (m, e);
        } else if e >= self.e {
            self.m += m << ((e - self.e) as usize);
        } else {
            let acc = std::mem::take(&mut self.m) << ((self.e - e) as usize);
            (self.m, self.e) = (acc + m, e);
        }
    }

    /// `self += other`.
    pub(crate) fn add(&mut self, other: &Dyadic) {
        self.add_raw(other.m.clone(), other.e);
    }

    /// `self -= other`.
    pub(crate) fn sub(&mut self, other: &Dyadic) {
        self.add_raw(-&other.m, other.e);
    }

    /// `self − other`.
    pub(crate) fn minus(&self, other: &Dyadic) -> Dyadic {
        let mut d = self.clone();
        d.sub(other);
        d
    }

    /// `−self`.
    pub(crate) fn neg(&self) -> Dyadic {
        Dyadic {
            m: -&self.m,
            e: self.e,
        }
    }

    /// `|self|`.
    pub(crate) fn abs(&self) -> Dyadic {
        Dyadic {
            m: self.m.abs(),
            e: self.e,
        }
    }

    /// `self · other`.
    pub(crate) fn mul(&self, other: &Dyadic) -> Dyadic {
        Dyadic {
            m: &self.m * &other.m,
            e: self.e + other.e,
        }
    }

    /// `self · f` for a finite `f`.
    pub(crate) fn mul_f64(&self, f: f64) -> Dyadic {
        let (mf, ef) = parts(f);
        Dyadic {
            m: &self.m * mf,
            e: self.e + ef,
        }
    }

    /// `self += a·b` for finite `a`, `b`, exactly (a 53-bit by 53-bit product fits an `i128`).
    pub(crate) fn add_product(&mut self, a: f64, b: f64) {
        let ((ma, ea), (mb, eb)) = (parts(a), parts(b));
        self.add_raw(BigInt::from(i128::from(ma) * i128::from(mb)), ea + eb);
    }

    /// `self += c·f` for a dyadic `c` and a finite `f`, exactly.
    pub(crate) fn add_scaled(&mut self, c: &Dyadic, f: f64) {
        let (mf, ef) = parts(f);
        if mf != 0 {
            self.add_raw(&c.m * mf, c.e + ef);
        }
    }

    /// `⌊self⌋` — an arithmetic right shift rounds toward negative infinity.
    pub(crate) fn floor(&self) -> Dyadic {
        if self.e >= 0 {
            self.clone()
        } else {
            Dyadic {
                m: &self.m >> ((-self.e) as usize),
                e: 0,
            }
        }
    }

    /// Exact comparison.
    pub(crate) fn compare(&self, other: &Dyadic) -> Ordering {
        match (self.m.is_zero(), other.m.is_zero()) {
            (true, true) => return Ordering::Equal,
            (true, false) => return BigInt::zero().cmp(&other.m),
            (false, true) => return self.m.cmp(&BigInt::zero()),
            (false, false) => {}
        }
        match self.e.cmp(&other.e) {
            Ordering::Equal => self.m.cmp(&other.m),
            Ordering::Greater => (&self.m << ((self.e - other.e) as usize)).cmp(&other.m),
            Ordering::Less => self.m.cmp(&(&other.m << ((other.e - self.e) as usize))),
        }
    }

    /// `⌊self / d⌋`, an integer, for `d > 0`.
    pub(crate) fn floor_div(&self, d: &Dyadic) -> Dyadic {
        debug_assert!(d.is_positive());
        let (n, q) = self.quotient_parts(d);
        let mut m = &n / &q;
        if n.is_negative() && !(&n % &q).is_zero() {
            m -= 1;
        }
        Dyadic { m, e: 0 }
    }

    /// Integers `(p, q)` with `p / q = self / other`, `other > 0`, unreduced.
    fn quotient_parts(&self, other: &Dyadic) -> (BigInt, BigInt) {
        let k = self.e - other.e;
        if k >= 0 {
            (&self.m << (k as usize), other.m.clone())
        } else {
            (self.m.clone(), &other.m << ((-k) as usize))
        }
    }

    /// `self / d` rounded to the nearest `f64` (ties to even), `d > 0`; `+∞`/`−∞` on overflow.
    pub(crate) fn div_to_f64(&self, d: &Dyadic) -> f64 {
        debug_assert!(d.is_positive());
        if self.is_zero() {
            return 0.0;
        }
        let (n, q) = self.quotient_parts(d);
        Ratio::new_raw(n, q).to_f64().unwrap_or(f64::NAN)
    }

    /// `self` rounded to the nearest `f64` (ties to even).
    pub(crate) fn to_f64(&self) -> f64 {
        self.div_to_f64(&Dyadic {
            m: BigInt::one(),
            e: 0,
        })
    }

    /// `r` as a dyadic, when its (reduced) denominator is a power of two.
    pub(crate) fn from_rational(r: &BigRational) -> Option<Self> {
        let (m, d) = r.clone().into_raw();
        let k = d.trailing_zeros()?;
        if d.bits() != k + 1 {
            return None;
        }
        Some(Dyadic {
            m,
            e: -i64::try_from(k).ok()?,
        })
    }

    pub(crate) fn to_rational(&self) -> BigRational {
        if self.e >= 0 {
            BigRational::from_integer(self.m.clone() << (self.e as usize))
        } else {
            BigRational::new(self.m.clone(), BigInt::one() << ((-self.e) as usize))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rat(f: f64) -> BigRational {
        BigRational::from_float(f).expect("finite")
    }

    const VALS: [f64; 11] = [
        1.0,
        -3.5,
        0.1,
        1e-300,
        -2.5e-310,
        7.0e15,
        -1.0 / 3.0,
        0.0,
        123_456.789,
        f64::MIN_POSITIVE,
        -0.75,
    ];

    /// Sums of `f64` products agree exactly with `BigRational` arithmetic — signs, zeros,
    /// subnormals, exponents far apart — and round-trip through `from_rational`.
    #[test]
    fn sums_of_products_are_exact() {
        let mut d = Dyadic::zero();
        let mut r = BigRational::zero();
        for (k, &a) in VALS.iter().enumerate() {
            for &b in &VALS[k..] {
                d.add_product(a, b);
                r += rat(a) * rat(b);
                assert_eq!(d.to_rational(), r, "after {a} × {b}");
            }
        }
        let back = Dyadic::from_rational(&r).expect("a sum of f64 products is dyadic");
        assert_eq!(back.to_rational(), r);
        let third = BigRational::new(BigInt::from(1), BigInt::from(3));
        assert!(Dyadic::from_rational(&third).is_none());
        let mut s = Dyadic::zero();
        s.add_scaled(&back, -0.75);
        assert_eq!(s.to_rational(), &r * rat(-0.75));
    }

    /// Every operation agrees with `BigRational`, and every conversion to `f64` is the one
    /// `BigRational` makes of the same value — the property that keeps the dyadic GMI
    /// derivation bit-identical to the rational one.
    #[test]
    fn operations_and_conversions_match_rationals() {
        for &a in &VALS {
            let (da, ra) = (Dyadic::from_f64(a), rat(a));
            assert_eq!(da.floor().to_rational(), ra.floor(), "floor {a}");
            assert_eq!(da.neg().to_rational(), -&ra);
            assert_eq!(da.abs().to_rational(), ra.abs());
            assert_eq!(da.to_f64(), ra.to_f64().unwrap(), "to_f64 {a}");
            for &b in &VALS {
                let (db, rb) = (Dyadic::from_f64(b), rat(b));
                assert_eq!(da.mul(&db).to_rational(), &ra * &rb);
                assert_eq!(da.mul_f64(b).to_rational(), &ra * &rb);
                assert_eq!(da.minus(&db).to_rational(), &ra - &rb);
                assert_eq!(da.compare(&db), ra.cmp(&rb), "{a} vs {b}");
                let sum = {
                    let mut s = da.clone();
                    s.add(&db);
                    s
                };
                assert_eq!(sum.to_rational(), &ra + &rb);
                assert_eq!(sum.to_f64(), (&ra + &rb).to_f64().unwrap());
                if b > 0.0 {
                    assert_eq!(
                        da.div_to_f64(&db),
                        (&ra / &rb).to_f64().unwrap(),
                        "{a} / {b}"
                    );
                }
            }
        }
        // A quotient whose reduced form takes the fast path and whose raw form does not.
        let n = Dyadic::from_f64(3.0).mul_f64(2f64.powi(60));
        let d = Dyadic::from_f64(7.0).mul_f64(2f64.powi(60));
        assert_eq!(n.div_to_f64(&d), 3.0 / 7.0);
    }
}
