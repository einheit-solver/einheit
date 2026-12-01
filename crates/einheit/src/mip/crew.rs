//! How a search's threads are split: the **workers** (the thread budget), the **racers** that
//! search the tree, the **heuristic workers** that run the heuristics queue for good, and the
//! **jumpers**, racers that may leave the tree for the queue and come back.
//!
//! Every worker is one or the other: `racers + heuristic_workers = workers`. Each of the three
//! parts takes a [`Share`]: a count, a fraction, or `auto`. [`Options::crew`] resolves them into
//! counts and refuses every combination that does not add up, naming the values.

use std::fmt;

use super::{HeurTime, Options, physical_cores};

/// A part of the workers: a count of threads, a fraction, or the default.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Share {
    /// The default: what is left of the budget, or the part's own default.
    #[default]
    Auto,
    /// This many threads.
    Count(usize),
    /// This share, from 0 to 1, of the workers (of the racers, for the jumpers), rounded to the
    /// nearest thread.
    Fraction(f64),
}

impl Share {
    /// Read `auto`, a whole number (a count) or a number from 0 to 1 with a decimal point (a
    /// fraction). `1` is a count of one thread; `1.0` is the whole budget.
    ///
    /// # Errors
    ///
    /// Anything else, or a fraction outside 0 to 1.
    pub fn parse(v: &str) -> Result<Self, String> {
        if v == "auto" {
            return Ok(Self::Auto);
        }
        if let Ok(n) = v.parse::<usize>() {
            return Ok(Self::Count(n));
        }
        match v.parse::<f64>() {
            Ok(f) if (0.0..=1.0).contains(&f) => Ok(Self::Fraction(f)),
            Ok(_) => Err(format!("{v} is a fraction outside 0 to 1")),
            Err(_) => Err(format!(
                "{v:?} is not a count, a fraction from 0 to 1, or auto"
            )),
        }
    }
}

impl fmt::Display for Share {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Count(n) => write!(f, "{n}"),
            // A fraction always prints with its decimal point, so it reads back as a fraction.
            Self::Fraction(x) if x.fract() == 0.0 => write!(f, "{x:.1}"),
            Self::Fraction(x) => write!(f, "{x}"),
        }
    }
}

/// The threads of a search, resolved ([`Options::crew`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crew {
    /// Every thread the search runs on.
    pub workers: usize,
    /// Threads that search the tree.
    pub racers: usize,
    /// Threads that run the heuristics queue for good.
    pub heuristic_workers: usize,
    /// Racers that may leave the tree for the queue while it is full, and come back.
    pub jumpers: usize,
}

/// Why the thread options do not add up, with the values named.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrewError(String);

impl fmt::Display for CrewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CrewError {}

fn refuse<T>(why: String) -> Result<T, CrewError> {
    Err(CrewError(why))
}

/// `share` of `of` threads, rounded to the nearest thread. Only `Count` and `Fraction` reach it.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn part(share: Share, of: usize) -> usize {
    match share {
        Share::Count(n) => n,
        Share::Fraction(f) => (f * of as f64).round() as usize,
        Share::Auto => unreachable!("an auto share is resolved by its caller"),
    }
}

impl Options {
    /// The threads of a search whose options were checked when it started ([`Options::crew`]):
    /// the search refuses to start on options that do not add up, so the fallback, one racer,
    /// is never read.
    pub(crate) fn checked_crew(&self) -> Crew {
        self.crew().unwrap_or(Crew {
            workers: 1,
            racers: 1,
            heuristic_workers: 0,
            jumpers: 0,
        })
    }

    /// The most heuristic workers `workers` threads can have: with the worker pool, every
    /// thread but one racer; with the queue's single slot on a thread of its own, one; with no
    /// queue, or a queue that runs in the racers' idle time, none.
    fn heuristic_workers_max(&self, workers: usize) -> usize {
        let queue = self.heuristic_queue && workers > 1;
        if queue && self.heuristic_pool && self.heuristic_queue_capacity > 1 {
            workers - 1
        } else if queue && self.heuristic_queue_time == HeurTime::Thread {
            1
        } else {
            0
        }
    }

    /// The heuristic workers by default: one while the queue runs on threads of its own and there
    /// are two workers or more, otherwise none.
    fn heuristic_workers_auto(&self, workers: usize) -> usize {
        self.heuristic_workers_max(workers).min(1)
    }

    /// The threads of the search: [`workers`](Self::workers), split into
    /// [`racers`](Self::racers) and [`heuristic_workers`](Self::heuristic_workers), and the
    /// [`jumpers`](Self::jumpers) among the racers.
    ///
    /// The workers are a count, or by default the racers and the default heuristic workers when
    /// the racers are a count, and otherwise [`physical_cores`]. A fraction is a share of the
    /// workers (of the racers, for the jumpers). Of racers and heuristic workers, one left
    /// `auto` takes what the other leaves of the workers; with both `auto` the heuristic workers
    /// take their default, one while the heuristics queue runs on threads of its own.
    ///
    /// # Errors
    ///
    /// A combination that does not add up: racers and heuristic workers that do not sum to the
    /// workers, fewer than one racer, a part larger than the workers, two fractions that do not
    /// sum to 1, more heuristic workers than the queue can use (none without the queue or with
    /// the queue in the racers' idle time, one for its single slot), jumpers without the worker
    /// pool, or so many jumpers that no racer always stays on the tree.
    pub fn crew(&self) -> Result<Crew, CrewError> {
        let (racers, heur) = (self.racers, self.heuristic_workers);
        if let Some(0) = self.workers {
            return refuse("workers must be at least 1".into());
        }
        if racers == Share::Count(0) {
            return refuse("0 racers: at least one racer searches the tree".into());
        }
        let workers = match (self.workers, racers, heur) {
            (Some(w), ..) => w,
            (None, Share::Count(r), Share::Count(h)) => r + h,
            (None, Share::Count(r), Share::Auto) => {
                // The racers and the default heuristic workers beside them.
                r + self.heuristic_workers_auto(r + 1)
            }
            _ => physical_cores(),
        };
        for (name, share) in [("racers", racers), ("heuristic workers", heur)] {
            if let Share::Count(n) = share
                && n > workers
            {
                return refuse(format!("{n} {name} is more than the {workers} workers"));
            }
        }
        let (racers, heur) = match (racers, heur) {
            (Share::Fraction(r), Share::Fraction(h)) => {
                if (r + h - 1.0).abs() > 1e-9 {
                    return refuse(format!(
                        "racers {r} and heuristic workers {h} are fractions of the workers \
                         and must sum to 1"
                    ));
                }
                let r = part(Share::Fraction(r), workers);
                (r, workers - r)
            }
            (Share::Auto, Share::Auto) => {
                let h = self.heuristic_workers_auto(workers);
                (workers - h, h)
            }
            (Share::Auto, h) => {
                let h = part(h, workers);
                (workers.saturating_sub(h), h)
            }
            (r, Share::Auto) => {
                let r = part(r, workers);
                (r, workers.saturating_sub(r))
            }
            (r, h) => (part(r, workers), part(h, workers)),
        };
        if racers + heur != workers {
            return refuse(format!(
                "{racers} racers and {heur} heuristic workers do not sum to the {workers} workers"
            ));
        }
        if racers == 0 {
            return refuse(format!(
                "the {workers} workers leave no racer: at least one searches the tree"
            ));
        }
        let max = self.heuristic_workers_max(workers);
        if heur > max {
            let why = if !self.heuristic_queue {
                "the heuristics queue is off (`mip.heuristics.queue.mode`)".to_owned()
            } else if workers == 1 {
                "one worker runs the heuristics itself".to_owned()
            } else if self.heuristic_pool && self.heuristic_queue_capacity > 1 {
                unreachable!("the pool takes every worker but one racer")
            } else if self.heuristic_queue_time == HeurTime::Thread {
                "the queue's single slot has one worker; a capacity above 1 runs the worker pool"
                    .to_owned()
            } else {
                "the queue runs in the racers' idle time (`mip.heuristics.queue.time`)".to_owned()
            };
            return refuse(format!(
                "{heur} heuristic workers is more than {max}: {why}"
            ));
        }
        let jumpers = match self.jumpers {
            Share::Auto => 0,
            share => part(share, racers),
        };
        if jumpers > 0 && !(self.heuristic_pool && self.heuristic_queue_capacity > 1 && max > 0) {
            return refuse(format!(
                "{jumpers} jumpers need the heuristics worker pool \
                 (`mip.heuristics.queue.pool.enabled` and a queue capacity above 1)"
            ));
        }
        if jumpers >= racers {
            return refuse(format!(
                "{jumpers} jumpers leave none of the {racers} racers on the tree: at most {}",
                racers - 1
            ));
        }
        Ok(Crew {
            workers,
            racers,
            heuristic_workers: heur,
            jumpers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(workers: Option<usize>, racers: Share, heur: Share, jumpers: Share) -> Options {
        Options {
            workers,
            racers,
            heuristic_workers: heur,
            jumpers,
            ..Options::default()
        }
    }

    fn crew(workers: Option<usize>, racers: Share, heur: Share) -> Result<Crew, CrewError> {
        opts(workers, racers, heur, Share::Auto).crew()
    }

    fn split(c: Crew) -> (usize, usize, usize) {
        (c.workers, c.racers, c.heuristic_workers)
    }

    use Share::{Auto, Count, Fraction};

    #[test]
    fn auto_splits_the_cores_into_racers_and_one_heuristic_worker() {
        let c = crew(None, Auto, Auto).unwrap();
        let w = physical_cores();
        assert_eq!(split(c), (w, w - usize::from(w > 1), usize::from(w > 1)));
        assert_eq!(c.jumpers, 0);
        assert_eq!(split(crew(Some(8), Auto, Auto).unwrap()), (8, 7, 1));
        assert_eq!(split(crew(Some(1), Auto, Auto).unwrap()), (1, 1, 0));
    }

    #[test]
    fn a_count_of_racers_alone_adds_the_heuristic_worker() {
        assert_eq!(split(crew(None, Count(8), Auto).unwrap()), (9, 8, 1));
        assert_eq!(split(crew(None, Count(1), Auto).unwrap()), (2, 1, 1));
        assert_eq!(split(crew(None, Count(6), Count(2)).unwrap()), (8, 6, 2));
    }

    #[test]
    fn one_part_given_the_other_takes_the_rest() {
        assert_eq!(split(crew(Some(8), Count(5), Auto).unwrap()), (8, 5, 3));
        assert_eq!(split(crew(Some(8), Auto, Count(3)).unwrap()), (8, 5, 3));
        assert_eq!(split(crew(Some(8), Auto, Count(0)).unwrap()), (8, 8, 0));
        assert_eq!(
            split(crew(Some(8), Fraction(0.75), Auto).unwrap()),
            (8, 6, 2)
        );
        assert_eq!(
            split(crew(Some(8), Auto, Fraction(0.25)).unwrap()),
            (8, 6, 2)
        );
        assert_eq!(
            split(crew(Some(8), Fraction(0.75), Fraction(0.25)).unwrap()),
            (8, 6, 2)
        );
        assert_eq!(
            split(crew(Some(8), Count(6), Fraction(0.25)).unwrap()),
            (8, 6, 2)
        );
    }

    #[test]
    fn every_combination_that_does_not_add_up_is_refused_with_its_values() {
        let refused = |c: Result<Crew, CrewError>| c.unwrap_err().to_string();
        assert_eq!(
            refused(crew(Some(8), Count(6), Count(3))),
            "6 racers and 3 heuristic workers do not sum to the 8 workers"
        );
        assert_eq!(
            refused(crew(Some(8), Count(12), Auto)),
            "12 racers is more than the 8 workers"
        );
        assert_eq!(
            refused(crew(Some(8), Auto, Count(9))),
            "9 heuristic workers is more than the 8 workers"
        );
        assert_eq!(
            refused(crew(Some(8), Auto, Count(8))),
            "the 8 workers leave no racer: at least one searches the tree"
        );
        assert_eq!(
            refused(crew(Some(8), Fraction(0.5), Fraction(0.25))),
            "racers 0.5 and heuristic workers 0.25 are fractions of the workers and must sum to 1"
        );
        assert_eq!(
            refused(crew(Some(8), Count(5), Fraction(0.25))),
            "5 racers and 2 heuristic workers do not sum to the 8 workers"
        );
        assert_eq!(
            refused(crew(Some(0), Auto, Auto)),
            "workers must be at least 1"
        );
        assert!(refused(crew(Some(1), Auto, Count(1))).contains("leave no racer"));
    }

    #[test]
    fn heuristic_workers_need_a_queue_that_runs_on_threads() {
        let off = Options {
            heuristic_queue: false,
            ..opts(Some(8), Auto, Auto, Auto)
        };
        assert_eq!(split(off.crew().unwrap()), (8, 8, 0));
        let refused = Options {
            heuristic_workers: Count(1),
            ..off
        };
        assert!(
            refused
                .crew()
                .unwrap_err()
                .to_string()
                .contains("queue is off")
        );
        let slot = Options {
            heuristic_queue_capacity: 1,
            heuristic_workers: Count(2),
            ..opts(Some(8), Auto, Auto, Auto)
        };
        assert_eq!(
            slot.crew().unwrap_err().to_string(),
            "2 heuristic workers is more than 1: the queue's single slot has one worker; a \
             capacity above 1 runs the worker pool"
        );
        let idle = Options {
            heuristic_queue_capacity: 1,
            heuristic_queue_time: HeurTime::Idle,
            ..opts(Some(8), Auto, Auto, Auto)
        };
        assert_eq!(split(idle.crew().unwrap()), (8, 8, 0));
    }

    #[test]
    fn jumpers_are_racers_and_need_the_pool() {
        let c = opts(Some(8), Auto, Auto, Count(2)).crew().unwrap();
        assert_eq!((c.racers, c.jumpers), (7, 2));
        let c = opts(Some(9), Auto, Auto, Fraction(0.5)).crew().unwrap();
        assert_eq!((c.racers, c.jumpers), (8, 4));
        assert_eq!(
            opts(Some(8), Auto, Auto, Count(7))
                .crew()
                .unwrap_err()
                .to_string(),
            "7 jumpers leave none of the 7 racers on the tree: at most 6"
        );
        let slot = Options {
            heuristic_queue_capacity: 1,
            ..opts(Some(8), Auto, Auto, Count(1))
        };
        assert!(
            slot.crew()
                .unwrap_err()
                .to_string()
                .contains("need the heuristics worker pool")
        );
    }

    #[test]
    fn a_share_reads_counts_fractions_and_auto_and_prints_them_back() {
        assert_eq!(Share::parse("auto"), Ok(Auto));
        assert_eq!(Share::parse("3"), Ok(Count(3)));
        assert_eq!(Share::parse("0.25"), Ok(Fraction(0.25)));
        assert_eq!(Share::parse("1.0"), Ok(Fraction(1.0)));
        assert!(Share::parse("1.5").is_err());
        assert!(Share::parse("-1").is_err());
        assert!(Share::parse("many").is_err());
        for s in [Auto, Count(3), Fraction(0.25), Fraction(1.0), Fraction(0.0)] {
            assert_eq!(Share::parse(&s.to_string()), Ok(s));
        }
    }
}
