//! Sampled instances: a small deterministic generator and the data an instance is given.

use std::sync::Arc;

use crate::form::modeling::data::Elem;

/// One input's sampled data.
#[derive(Debug, Clone, PartialEq)]
pub enum SampleValue {
    /// A set's members, in order.
    Set(Vec<Elem>),
    /// A parameter's entries, keyed by member.
    Table(Vec<(Elem, f64)>),
    /// A scalar's value.
    Scalar(f64),
}

/// A sampled instance: each input's data by name, in the order the sampler drew them.
pub type Sample = Vec<(String, SampleValue)>;

/// SplitMix64 (Steele, Lea & Flood 2014): a seeded generator whose stream is the same on every
/// platform, so a seed names one instance.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// The generator seeded with `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A float in `[0, 1)`.
    #[allow(clippy::cast_precision_loss)]
    pub fn random(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// An integer in `[lo, hi]`, both included.
    ///
    /// # Panics
    /// When `lo > hi`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss
    )]
    pub fn randint(&mut self, lo: i64, hi: i64) -> i64 {
        assert!(lo <= hi, "randint needs lo <= hi");
        let span = (hi - lo) as u64 + 1;
        lo + (self.next() % span) as i64
    }

    /// One of `items`.
    ///
    /// # Panics
    /// When `items` is empty.
    pub fn choice<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
        let k = self.randint(0, items.len() as i64 - 1) as usize;
        &items[k]
    }

    /// `count` distinct integers of `[lo, hi]`, sorted.
    ///
    /// # Panics
    /// When the range holds fewer than `count` integers.
    pub fn sample_sorted(&mut self, lo: i64, hi: i64, count: usize) -> Vec<i64> {
        let mut pool: Vec<i64> = (lo..=hi).collect();
        assert!(
            pool.len() >= count,
            "the range holds fewer than count integers"
        );
        for k in 0..count {
            #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
            let j = self.randint(k as i64, pool.len() as i64 - 1) as usize;
            pool.swap(k, j);
        }
        let mut picked = pool[..count].to_vec();
        picked.sort_unstable();
        picked
    }
}

/// A text member.
pub(crate) fn name(s: &str) -> Elem {
    Elem::Text(Arc::from(s))
}

/// A pair of text members: a member of a two-axis product.
pub(crate) fn pair(a: &Elem, b: &Elem) -> Elem {
    Elem::Tuple(Arc::from(vec![a.clone(), b.clone()]))
}

/// The names `<prefix>0`, …, `<prefix><count - 1>`.
pub(crate) fn names(prefix: &str, count: i64) -> Vec<Elem> {
    (0..count).map(|k| name(&format!("{prefix}{k}"))).collect()
}

/// An integer as a sampled number.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn num(v: i64) -> f64 {
    v as f64
}
