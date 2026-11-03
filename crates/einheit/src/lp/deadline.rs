//! Time limits in seconds, turned into wall-clock deadlines without panicking.
//!
//! A caller's `time_limit` is any `f64`, and `Duration::from_secs_f64` panics on a negative,
//! NaN, infinite or overflowing one. Both crates take every limit through here instead: a limit
//! with no deadline the clock can hold is no limit, and a negative one is a limit of zero.

use std::time::{Duration, Instant};

/// `limit` as a time limit a solve can honour. NaN, `+∞` and a finite limit too far ahead for an
/// [`Instant`] to hold are no limit (`None`); a negative limit (`-∞` included) is zero seconds.
/// Every other limit is returned unchanged.
#[must_use]
pub fn time_limit(limit: Option<f64>) -> Option<f64> {
    let secs = limit?;
    if secs < 0.0 {
        return Some(0.0);
    }
    after(Instant::now(), secs).map(|_| secs)
}

/// The instant `secs` seconds after `start`. `None` — no deadline — when `secs` is NaN, or so
/// far ahead (`+∞` included) that an [`Instant`] cannot hold it; a negative `secs` is `start`.
#[must_use]
pub fn after(start: Instant, secs: f64) -> Option<Instant> {
    if secs.is_nan() {
        return None;
    }
    let span = Duration::try_from_secs_f64(secs.max(0.0)).ok()?;
    start.checked_add(span)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_without_a_deadline_is_no_limit() {
        for secs in [f64::NAN, f64::INFINITY, f64::MAX] {
            assert_eq!(time_limit(Some(secs)), None, "{secs}");
            assert_eq!(after(Instant::now(), secs), None, "{secs}");
        }
    }

    #[test]
    fn a_negative_limit_is_zero() {
        let start = Instant::now();
        for secs in [-1.0, -0.0, f64::NEG_INFINITY, -f64::MAX] {
            assert_eq!(time_limit(Some(secs)), Some(0.0), "{secs}");
            assert_eq!(after(start, secs), Some(start), "{secs}");
        }
    }

    #[test]
    fn an_ordinary_limit_is_unchanged() {
        let start = Instant::now();
        assert_eq!(time_limit(None), None);
        for secs in [0.0, f64::MIN_POSITIVE, 1.5, 1e9] {
            assert_eq!(time_limit(Some(secs)), Some(secs), "{secs}");
            assert_eq!(
                after(start, secs),
                Some(start + Duration::from_secs_f64(secs)),
                "{secs}"
            );
        }
    }
}
