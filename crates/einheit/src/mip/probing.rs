//! **Probing** on binary columns (Savelsbergh 1994, *Preprocessing and probing techniques for mixed
//! integer programming problems*; Achterberg 2007, *Constraint Integer Programming*, §10.6): fix a
//! binary to 0 and to 1 in turn, propagate the model's rows from each ([`crate::mip::propagate`]), and
//! keep what holds whichever value it takes.
//!
//! * A side whose propagation proves the box empty fixes the binary to the other value, and that
//!   side's consequences become global.
//! * Both sides empty: no integer point exists, and the model is infeasible.
//! * A column both sides tighten keeps the union of its two boxes: every integer-feasible point
//!   has the binary at 0 or at 1, so it lies in one of them.
//!
//! The probes run on the root box, one binary after another, each on the bounds every earlier
//! probe established. The result is the model's bounds tightened: the search starts from them,
//! and every integer-feasible point of the model satisfies them. Propagation carries its own error
//! allowances ([`crate::mip::propagate`]), so a probe tightens no more than exact arithmetic would.
//!
//! **Cost.** Each side spends at most [`SIDE_PASSES`] passes over the model's nonzeros, and all
//! probes together at most [`TOTAL_PASSES`]. Binaries are probed in order of how many rows they
//! sit in, most first, since those are the probes whose propagation reaches furthest. A side cut
//! off by its budget keeps what it derived, which is still implied by its value.
//!
//! **Conflicts.** [`probe_conflicts`] also records, for each binary possible both ways, the
//! binaries each of its sides fixes: `x_j = v` forcing `x_k = w` makes the literal `x_j = v`
//! conflict with `x_k = 1 − w`, an edge of the model's conflict graph that no single row need
//! state ([`crate::mip::clique`]).
//!
//! Two things keep a probe cheap without changing what it derives:
//! * A bound probing establishes becomes the propagator's base bound, so a side loads only its
//!   own fixing rather than replaying everything established so far.
//! * The propagator keeps running exact activities of the integral rows
//!   ([`Propagator::exact_activities`]) and skips a queued row they prove cannot tighten. A
//!   skipped row is charged to the budget as if scanned, so the budget stops a side where the
//!   plain scan would.

use crate::lp::Model;

use crate::mip::propagate::{Infeasible, NodeBox, Propagate, Propagator, RowView, Tolerances};

/// Work one side of one probe may spend, in passes over the model's nonzeros. Provisional, not
/// fitted: a side propagates from one fixed column, and one pass of the matrix is far more than a
/// chain from one column usually needs.
pub const SIDE_PASSES: f64 = 1.0;

/// Work every probe together may spend, in passes over the model's nonzeros, at least
/// [`WORK_FLOOR`]. Provisional, not fitted: it bounds probing to a small multiple of what reading
/// the matrix costs, whatever the number of binaries.
pub const TOTAL_PASSES: f64 = 100.0;

/// The least work probing may spend, in row-nonzero visits: on a small model a few thousand visits
/// cost nothing, so the pass counts never stop it below this.
pub const WORK_FLOOR: u64 = 100_000;

/// Probing's work budget: what one side and all probes together may spend, in passes over the
/// model's nonzeros, and how many probes in a row may find nothing before probing stops.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeBudget {
    /// Passes one side of one probe may spend ([`SIDE_PASSES`] by default).
    pub side_passes: f64,
    /// Passes all probes together may spend, at least [`WORK_FLOOR`] visits ([`TOTAL_PASSES`] by
    /// default).
    pub total_passes: f64,
    /// Stop after this many probes in a row fix and tighten nothing; `None` never stops on that.
    pub stall: Option<usize>,
    /// Probe the binaries in fewer rows first, instead of more rows first.
    pub fewest_rows_first: bool,
    /// Before the binaries, probe each set-partitioning row (`probe_partitions`): set each of
    /// its members to 1 in turn and keep what every possible member implies. On by the budget's
    /// own default; the search's options turn it off (ADR 0306, probing propagates its pairs in place of the partition pass), and with it
    /// on only the second probe that races the root runs it
    /// ([`Options::probing_both_orders`]).
    ///
    /// [`Options::probing_both_orders`]: crate::mip::Options::probing_both_orders
    pub partition_rows: bool,
    /// With [`partition_rows`](Self::partition_rows), a row's branches share the propagation of
    /// the zeros they have in common: the live members split in halves, one half is set to 0
    /// and propagated once for every branch in the other, recursively, so a member is set to 0
    /// in about `log₂ n` boxes in place of `n − 1`. Default off.
    pub partition_shared: bool,
    /// Binary probing keeps the implications between binaries it finds as conflicting pairs of
    /// literals and propagates them beside the rows in every later probe, so a side
    /// reaches an implication's contrapositive, which the rows alone need not derive. Off by
    /// the budget's own default; the search's options turn it on (ADR 0306, probing propagates its pairs in place of the partition pass).
    pub pairs: bool,
}

impl Default for ProbeBudget {
    fn default() -> Self {
        ProbeBudget {
            side_passes: SIDE_PASSES,
            total_passes: TOTAL_PASSES,
            stall: None,
            fewest_rows_first: false,
            partition_rows: true,
            partition_shared: false,
            pairs: false,
        }
    }
}

/// What probing did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeReport {
    /// Whether probing ran ([`Options::probing`](crate::mip::Options::probing)).
    pub ran: bool,
    /// Binaries probed on both sides.
    pub probed: usize,
    /// Binaries fixed because one side proved infeasible.
    pub fixed: usize,
    /// Other columns whose bounds both sides tightened.
    pub tightened: usize,
    /// Set-partitioning rows probed ([`ProbeBudget::partition_rows`]).
    pub partition_rows: usize,
    /// Of the columns probing fixed or tightened, those the partition rows did.
    pub partition_found: usize,
    /// Whether the total budget ran out before every binary was probed.
    pub budget_spent: bool,
    /// Whether probing stopped after [`ProbeBudget::stall`] probes in a row found nothing.
    pub stalled: bool,
    /// Whether probing proved the model infeasible.
    pub infeasible: bool,
    /// Whether probing stopped because its caller asked it to ([`probe_until`]): the search it
    /// raced ended first.
    pub stopped: bool,
    /// Wall time probing took, in microseconds.
    pub micros: u64,
}

impl ProbeReport {
    /// The report of a solve that did not probe.
    pub const OFF: ProbeReport = ProbeReport {
        ran: false,
        probed: 0,
        fixed: 0,
        tightened: 0,
        partition_rows: 0,
        partition_found: 0,
        budget_spent: false,
        stalled: false,
        infeasible: false,
        stopped: false,
        micros: 0,
    };
}

/// Probe `lp`'s binaries under the verification tolerances `tol`, within `budget`.
/// `Ok(Some(model))` is `lp` with the bounds probing established; `Ok(None)` when it established
/// nothing.
///
/// # Errors
/// [`Infeasible`] when both sides of some binary, or the root propagation itself, prove the box
/// empty: the model has no integer-feasible point.
pub fn probe(
    lp: &Model,
    tol: Tolerances,
    budget: &ProbeBudget,
    report: &mut ProbeReport,
) -> Result<Option<Model>, Infeasible> {
    probe_until(lp, tol, budget, report, &|| false)
}

/// Conflicts probing may record, as a multiple of the model's nonzeros, at least
/// [`CONFLICT_FLOOR`]. Provisional, not fitted: a bound on the memory the record takes, eight
/// bytes a conflict.
pub const CONFLICT_SHARE: f64 = 10.0;

/// The least number of conflicts probing may record.
pub const CONFLICT_FLOOR: usize = 1_000_000;

/// Implications probing may record, as a multiple of the model's nonzeros, at least
/// [`IMPLICATION_FLOOR`]. Provisional, not fitted: a bound on the memory the record takes,
/// twenty-four bytes an entry.
pub const IMPLICATION_SHARE: f64 = 10.0;

/// The least number of implication entries probing may record.
pub const IMPLICATION_FLOOR: usize = 1_000_000;

/// Conflicting literal pairs binary probing may keep for its own propagation ([`ProbeBudget::pairs`]),
/// as a multiple of the model's nonzeros, at least [`PAIR_FLOOR`]. Provisional, not fitted: a
/// bound on the memory the adjacency takes, eight bytes a pair.
pub const PAIR_SHARE: f64 = 8.0;

/// The least number of pairs binary probing may keep.
pub const PAIR_FLOOR: usize = 100_000;

/// The implications binary probing found, kept as **conflicting pairs of literals** and propagated
/// beside the rows ([`ProbeBudget::pairs`]). Literal `2j` is `x_j = 1` and `2j + 1` is `x_j = 0`;
/// a pair says the two literals are not both true at any integer-feasible point. A probe whose side
/// `x_j = v` fixes the binary `x_k` to `w` gives the pair (`x_j = v`, `x_k = 1 − w`), and a later
/// side that makes either literal true makes the other false: the implication and its
/// contrapositive, which the rows alone need not derive (Achterberg 2007, *Constraint Integer
/// Programming*, §10.6, keeps them in an implication graph).
#[derive(Debug, Default)]
struct Pairs {
    /// Each literal's partners.
    adj: Vec<Vec<u32>>,
    pairs: usize,
    cap: usize,
    /// How far into the box's change log the last pass read, and under which load.
    seen: usize,
    generation: u64,
}

impl Pairs {
    fn new(n: usize, cap: usize) -> Self {
        Pairs {
            adj: vec![Vec::new(); 2 * n],
            cap,
            generation: u64::MAX,
            ..Pairs::default()
        }
    }

    /// Keep the pair (`a`, `b`) while there is room.
    fn add(&mut self, a: u32, b: u32) {
        if self.pairs < self.cap {
            self.adj[a as usize].push(b);
            self.adj[b as usize].push(a);
            self.pairs += 1;
        }
    }

    /// For every binary the box fixed since the last pass, make each partner of its true literal
    /// false, spending one unit of `work` a partner. `Ok(true)` when the box moved.
    ///
    /// # Errors
    /// [`Infeasible`] when a partner's binary is already fixed to the value it must not take.
    fn propagate(
        &mut self,
        nb: &mut NodeBox,
        tol: Tolerances,
        work: &mut u64,
    ) -> Result<bool, Infeasible> {
        if nb.generation() != self.generation {
            self.generation = nb.generation();
            self.seen = 0;
        }
        let mut moved = false;
        while self.seen < nb.changed().len() {
            let j = nb.changed()[self.seen] as usize;
            self.seen += 1;
            let (l, h) = (nb.lower()[j], nb.upper()[j]);
            if l != h || !nb.is_integer(j) || (l != 0.0 && l != 1.0) {
                continue;
            }
            let lit = 2 * j + usize::from(l == 0.0);
            let partners = &self.adj[lit];
            *work = work.saturating_sub(partners.len() as u64);
            for &o in partners {
                // The partner literal is false: `2m` (x_m = 1) gives x_m = 0, `2m + 1` x_m = 1.
                let m = (o / 2) as usize;
                let w = f64::from(o % 2);
                moved |= nb.tighten(m, w, w, tol)?;
            }
        }
        Ok(moved)
    }
}

/// What each side of a binary probed both ways implied: for `x_j = 0` and for `x_j = 1`, the
/// columns that side's propagation tightened and the box it tightened each to. Every entry holds
/// for every integer-feasible point of the model with the binary at that value, so a row may be
/// tightened by it ([`crate::mip::strengthen::strengthen_implied`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Implications {
    /// One per binary recorded: the binary, and the ranges of `entries` its two sides hold.
    heads: Vec<ImplHead>,
    /// `(column, lower, upper)`, the side's box for the column.
    entries: Vec<(u32, f64, f64)>,
    /// Binaries the two sides fix to opposite values: `(j, k, negated)` says every
    /// integer-feasible point has `x_k = x_j`, or `x_k = 1 − x_j` when `negated`.
    equivalences: Vec<(u32, u32, bool)>,
}

/// One side's entries in [`Implications`]: `(column, lower, upper)`.
pub type Side<'a> = &'a [(u32, f64, f64)];

/// One binary's record in [`Implications`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ImplHead {
    binary: u32,
    /// `entries[down.0..down.1]`: what `x_j = 0` implies.
    down: (u32, u32),
    /// `entries[up.0..up.1]`: what `x_j = 1` implies.
    up: (u32, u32),
}

impl Implications {
    /// Whether nothing is recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heads.is_empty()
    }

    /// Binaries recorded.
    #[must_use]
    pub fn binaries(&self) -> usize {
        self.heads.len()
    }

    /// Entries recorded over both sides of every binary.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Record a binary's two sides, each the `(column, lower, upper)` its propagation derived, the
    /// binary itself left out. Records nothing once `cap` entries are held.
    pub fn record(
        &mut self,
        binary: usize,
        down: &[(usize, f64, f64)],
        up: &[(usize, f64, f64)],
        cap: usize,
    ) {
        let add = down.len() + up.len();
        if add == 0 || self.entries.len() + add > cap {
            return;
        }
        let d0 = self.entries.len();
        self.entries.extend(
            down.iter()
                .filter(|&&(k, _, _)| k != binary)
                .map(|&(k, l, h)| (k as u32, l, h)),
        );
        let d1 = self.entries.len();
        self.entries.extend(
            up.iter()
                .filter(|&&(k, _, _)| k != binary)
                .map(|&(k, l, h)| (k as u32, l, h)),
        );
        let u1 = self.entries.len();
        if u1 == d0 {
            return;
        }
        self.heads.push(ImplHead {
            binary: binary as u32,
            down: (d0 as u32, d1 as u32),
            up: (d1 as u32, u1 as u32),
        });
    }

    /// The binaries the two sides of a probe fix to opposite values, `(j, k, negated)`: every
    /// integer-feasible point has `x_k = x_j`, or `x_k = 1 − x_j` when `negated`.
    #[must_use]
    pub fn equivalences(&self) -> &[(u32, u32, bool)] {
        &self.equivalences
    }

    /// Record that `x_k` equals `x_j`, or `1 − x_j` when `negated`.
    pub fn record_equivalence(&mut self, j: usize, k: usize, negated: bool) {
        self.equivalences.push((j as u32, k as u32, negated));
    }

    /// Append `other`'s records after this one's, while fewer than `cap` entries are held: a
    /// binary's record is taken whole or not at all.
    pub fn append(&mut self, other: &Implications, cap: usize) {
        for h in &other.heads {
            let add = (h.up.1 - h.down.0) as usize;
            if self.entries.len() + add > cap {
                break;
            }
            let shift = self.entries.len() as u32 - h.down.0;
            self.entries
                .extend_from_slice(&other.entries[h.down.0 as usize..h.up.1 as usize]);
            self.heads.push(ImplHead {
                binary: h.binary,
                down: (h.down.0 + shift, h.down.1 + shift),
                up: (h.up.0 + shift, h.up.1 + shift),
            });
        }
        self.equivalences.extend_from_slice(&other.equivalences);
    }

    /// Each recorded binary with what its two sides imply: `(binary, down, up)`.
    pub fn iter(&self) -> impl Iterator<Item = (usize, Side<'_>, Side<'_>)> {
        self.heads.iter().map(move |h| {
            (
                h.binary as usize,
                &self.entries[h.down.0 as usize..h.down.1 as usize],
                &self.entries[h.up.0 as usize..h.up.1 as usize],
            )
        })
    }
}

/// [`probe`], recording into `conflicts` each pair of literals (`2j` for `x_j = 1`, `2j + 1` for
/// `x_j = 0`) that no integer-feasible point has both of: for every binary possible both ways, its
/// literal at each side against the literal opposite to each binary that side fixes. At most
/// [`CONFLICT_SHARE`] of the model's nonzeros are recorded. Each pair holds for every
/// integer-feasible point of `lp`.
///
/// # Errors
/// As [`probe`].
pub fn probe_conflicts(
    lp: &Model,
    tol: Tolerances,
    budget: &ProbeBudget,
    report: &mut ProbeReport,
    conflicts: &mut Vec<(u32, u32)>,
) -> Result<Option<Model>, Infeasible> {
    probe_conflicts_until(lp, tol, budget, report, &|| false, conflicts)
}

/// [`probe_conflicts`], asking `stop` before each binary as [`probe_until`] does: the conflicts
/// recorded until then hold as [`probe_conflicts`]'s do. Probing that races the root records
/// them this way.
///
/// # Errors
/// As [`probe`].
pub fn probe_conflicts_until(
    lp: &Model,
    tol: Tolerances,
    budget: &ProbeBudget,
    report: &mut ProbeReport,
    stop: &dyn Fn() -> bool,
    conflicts: &mut Vec<(u32, u32)>,
) -> Result<Option<Model>, Infeasible> {
    *report = ProbeReport {
        ran: true,
        ..ProbeReport::OFF
    };
    let started = std::time::Instant::now();
    let result = probe_with(
        lp,
        tol,
        budget,
        report,
        true,
        stop,
        Some(conflicts),
        None,
        WHOLE,
    );
    report.micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    result
}

/// [`probe_conflicts_until`] that also records, into `implications`, what each side of every
/// binary possible both ways implied ([`Implications`]); at most [`IMPLICATION_SHARE`] of the
/// model's nonzeros are recorded. Either record may be left out.
///
/// # Errors
/// As [`probe`].
pub fn probe_recording_until(
    lp: &Model,
    tol: Tolerances,
    budget: &ProbeBudget,
    report: &mut ProbeReport,
    stop: &dyn Fn() -> bool,
    conflicts: Option<&mut Vec<(u32, u32)>>,
    implications: Option<&mut Implications>,
) -> Result<Option<Model>, Infeasible> {
    *report = ProbeReport {
        ran: true,
        ..ProbeReport::OFF
    };
    let started = std::time::Instant::now();
    let result = probe_with(
        lp,
        tol,
        budget,
        report,
        true,
        stop,
        conflicts,
        implications,
        WHOLE,
    );
    report.micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    result
}

/// Which share of the binaries one probing thread takes: every `of`-th binary of the order, from
/// `index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slice {
    index: usize,
    of: usize,
}

/// Every binary, on one thread.
const WHOLE: Slice = Slice { index: 0, of: 1 };

/// [`probe_recording_until`] on `threads` threads, each probing every `threads`-th binary of the
/// order from the model's bounds and what root propagation derives; the partition rows go to the
/// first. Each thread's bounds, conflicts and implications hold for every integer-feasible point
/// of `lp`, so the bounds meet and the records are joined in thread order. A thread sees the
/// fixings of its own earlier probes only, so one call may establish less than the serial pass;
/// the rounds that call it repeat until a round finds nothing. Each thread spends the budget's
/// share of `1 / threads`.
///
/// # Errors
/// As [`probe`], including bounds from two threads that leave a column's box empty.
#[allow(clippy::too_many_arguments)]
pub fn probe_recording_parallel_until(
    lp: &Model,
    tol: Tolerances,
    budget: &ProbeBudget,
    report: &mut ProbeReport,
    stop: &(dyn Fn() -> bool + Sync),
    conflicts: Option<&mut Vec<(u32, u32)>>,
    implications: Option<&mut Implications>,
    threads: usize,
) -> Result<Option<Model>, Infeasible> {
    if threads <= 1 {
        return probe_recording_until(lp, tol, budget, report, stop, conflicts, implications);
    }
    *report = ProbeReport {
        ran: true,
        ..ProbeReport::OFF
    };
    let started = std::time::Instant::now();
    let share = ProbeBudget {
        total_passes: budget.total_passes / threads as f64,
        ..*budget
    };
    let (want_conflicts, want_implications) = (conflicts.is_some(), implications.is_some());
    type Part = (
        ProbeReport,
        Result<Option<Model>, Infeasible>,
        Vec<(u32, u32)>,
        Implications,
    );
    let parts: Vec<Part> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|index| {
                let share = &share;
                scope.spawn(move || {
                    let mut part = ProbeReport::OFF;
                    let mut found = Vec::new();
                    let mut implied = Implications::default();
                    let result = probe_with(
                        lp,
                        tol,
                        share,
                        &mut part,
                        true,
                        stop,
                        want_conflicts.then_some(&mut found),
                        want_implications.then_some(&mut implied),
                        Slice { index, of: threads },
                    );
                    (part, result, found, implied)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a probing thread panicked"))
            .collect()
    });
    let nnz = lp.col_ptr.last().copied().unwrap_or(0) as f64;
    let implication_cap = ((IMPLICATION_SHARE * nnz) as usize).max(IMPLICATION_FLOOR);
    let conflict_cap = ((CONFLICT_SHARE * nnz) as usize).max(CONFLICT_FLOOR);
    let mut lo = lp.col_lower.clone();
    let mut hi = lp.col_upper.clone();
    let mut established = false;
    let mut infeasible = false;
    let (mut conflicts, mut implications) = (conflicts, implications);
    for (part, result, found, implied) in parts {
        report.probed += part.probed;
        report.fixed += part.fixed;
        report.tightened += part.tightened;
        report.partition_rows += part.partition_rows;
        report.partition_found += part.partition_found;
        report.budget_spent |= part.budget_spent;
        report.stalled |= part.stalled;
        report.stopped |= part.stopped;
        match result {
            Err(Infeasible) => infeasible = true,
            Ok(Some(model)) => {
                established = true;
                for j in 0..lp.num_cols() {
                    lo[j] = lo[j].max(model.col_lower[j]);
                    hi[j] = hi[j].min(model.col_upper[j]);
                }
            }
            Ok(None) => {}
        }
        if let Some(out) = conflicts.as_deref_mut() {
            let room = conflict_cap.saturating_sub(out.len());
            out.extend(found.into_iter().take(room));
        }
        if let Some(out) = implications.as_deref_mut() {
            out.append(&implied, implication_cap);
        }
    }
    report.micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    // Two threads' bounds both hold, so a box they leave empty has no integer point.
    if infeasible || (0..lp.num_cols()).any(|j| lo[j] > hi[j] + tol.feas) {
        report.infeasible = true;
        return Err(Infeasible);
    }
    if !established {
        return Ok(None);
    }
    for j in 0..lp.num_cols() {
        if lo[j] > hi[j] {
            hi[j] = lo[j];
        }
    }
    let mut model = lp.clone();
    model.col_lower = lo;
    model.col_upper = hi;
    Ok(Some(model))
}

/// [`probe`], asking `stop` before each binary and ending when it says so: the bounds established
/// until then hold as [`probe`]'s do, and the report says it stopped. Probing that races the
/// root on a racer of its own stops this way when the search ends first.
///
/// # Errors
/// As [`probe`].
pub fn probe_until(
    lp: &Model,
    tol: Tolerances,
    budget: &ProbeBudget,
    report: &mut ProbeReport,
    stop: &dyn Fn() -> bool,
) -> Result<Option<Model>, Infeasible> {
    *report = ProbeReport {
        ran: true,
        ..ProbeReport::OFF
    };
    let started = std::time::Instant::now();
    let result = probe_with(lp, tol, budget, report, true, stop, None, None, WHOLE);
    report.micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    result
}

/// [`probe`]'s body. `exact` keeps running exact activities of the integral rows
/// ([`Propagator::exact_activities`]): it skips rows that cannot tighten and changes nothing
/// probing derives, which the tests check against the plain scan.
#[allow(clippy::too_many_arguments)]
fn probe_with(
    lp: &Model,
    tol: Tolerances,
    budget: &ProbeBudget,
    report: &mut ProbeReport,
    exact: bool,
    stop: &dyn Fn() -> bool,
    mut conflicts: Option<&mut Vec<(u32, u32)>>,
    mut implications: Option<&mut Implications>,
    slice: Slice,
) -> Result<Option<Model>, Infeasible> {
    let rows = RowView::new(lp);
    let nnz = rows.nnz() as f64;
    let conflict_cap = ((CONFLICT_SHARE * nnz) as usize).max(CONFLICT_FLOOR);
    let implication_cap = ((IMPLICATION_SHARE * nnz) as usize).max(IMPLICATION_FLOOR);
    let side_work = (budget.side_passes * nnz).ceil() as u64;
    let stall_limit = budget.stall;
    let fewest_rows_first = budget.fewest_rows_first;
    let partition_rows = budget.partition_rows;
    let partition_shared = budget.partition_shared;
    let pair_cap = ((PAIR_SHARE * nnz) as usize).max(PAIR_FLOOR);
    let mut pairs = budget.pairs.then(|| Pairs::new(lp.num_cols(), pair_cap));
    let mut budget = ((budget.total_passes * nnz).ceil() as u64).max(WORK_FLOOR);
    let mut prop = Propagator::new(lp, &rows);

    // The global box: the model's bounds with what probing established. It starts with what
    // propagating every row from the model's own bounds derives. Each established bound is also
    // made the propagator's base bound, so a side loads only its own fixing.
    let mut global: Vec<(usize, f64, f64)> = Vec::new();
    prop.load(&[]);
    prop.seed_all_rows();
    let mut work = budget;
    prop.linear.propagate(lp, &mut prop.nb, tol, &mut work)?;
    budget = work;
    prop.own_tightenings(&mut global);
    let mut established = !global.is_empty();
    let mut lo = lp.col_lower.clone();
    let mut hi = lp.col_upper.clone();
    for &(j, l, h) in &global {
        lo[j] = l;
        hi[j] = h;
        prop.set_base(j, l, h);
    }
    if exact {
        prop.exact_activities(lp);
    }

    // The partition rows first: a row's branches fix in one pass what binary probing reaches one
    // side at a time, and every binary probe after them starts from what they established.
    if partition_rows && slice.index == 0 {
        let found = probe_partitions(
            &mut prop,
            lp,
            &rows,
            tol,
            partition_shared,
            side_work,
            &mut budget,
            &mut lo,
            &mut hi,
            report,
            stop,
        )?;
        established |= found > 0;
    }

    let mut down: Vec<(usize, f64, f64)> = Vec::new();
    let mut up: Vec<(usize, f64, f64)> = Vec::new();
    let mut seen = vec![usize::MAX; lp.num_cols()];
    // Binaries, most rows first.
    let mut candidates: Vec<usize> = (0..lp.num_cols())
        .filter(|&j| lp.is_integer(j) && lo[j] == 0.0 && hi[j] == 1.0)
        .collect();
    if fewest_rows_first {
        candidates.sort_by_key(|&j| lp.col_ptr[j + 1] - lp.col_ptr[j]);
    } else {
        candidates.sort_by_key(|&j| std::cmp::Reverse(lp.col_ptr[j + 1] - lp.col_ptr[j]));
    }
    if slice.of > 1 {
        // This slice's share of the order: every `of`-th binary from its index, so each slice
        // takes binaries of every row count.
        candidates = candidates
            .into_iter()
            .enumerate()
            .filter(|&(rank, _)| rank % slice.of == slice.index)
            .map(|(_, j)| j)
            .collect();
    }
    let mut stall = 0usize;
    for j in candidates {
        if budget == 0 {
            report.budget_spent = true;
            break;
        }
        if stop() {
            report.stopped = true;
            break;
        }
        if lo[j] != 0.0 || hi[j] != 1.0 {
            continue; // an earlier probe fixed it
        }
        if stall_limit.is_some_and(|k| stall >= k) {
            report.stalled = true;
            break;
        }
        let down_ok = side(
            &mut prop,
            lp,
            j,
            0.0,
            tol,
            side_work,
            &mut budget,
            &mut down,
            pairs.as_mut(),
        );
        let up_ok = side(
            &mut prop,
            lp,
            j,
            1.0,
            tol,
            side_work,
            &mut budget,
            &mut up,
            pairs.as_mut(),
        );
        report.probed += 1;
        let consequences = match (down_ok, up_ok) {
            (false, false) => {
                report.infeasible = true;
                return Err(Infeasible);
            }
            (false, true) => Some((1.0, &up)),
            (true, false) => Some((0.0, &down)),
            (true, true) => None,
        };
        if let Some((v, derived)) = consequences {
            // One side is impossible: the binary takes the other value, with all it implies.
            report.fixed += 1;
            stall = 0;
            established = true;
            lo[j] = v;
            hi[j] = v;
            prop.set_base(j, v, v);
            for &(k, l, h) in derived {
                lo[k] = l;
                hi[k] = h;
                prop.set_base(k, l, h);
            }
            continue;
        }
        // Both sides possible: each binary a side fixes conflicts with that side's literal, a
        // pair the later probes propagate.
        if let Some(kept) = pairs.as_mut() {
            for (v, derived) in [(0u32, &down), (1u32, &up)] {
                let at = 2 * j as u32 + (1 - v);
                for &(k, l, h) in derived {
                    if k != j && l == h && lo[k] == 0.0 && hi[k] == 1.0 && lp.is_integer(k) {
                        kept.add(at, 2 * k as u32 + u32::from(l == 1.0));
                    }
                }
            }
        }
        if let Some(out) = conflicts.as_deref_mut() {
            for (v, derived) in [(0u32, &down), (1u32, &up)] {
                let at = 2 * j as u32 + (1 - v);
                for &(k, l, h) in derived {
                    if out.len() >= conflict_cap {
                        break;
                    }
                    if k != j && l == h && lo[k] == 0.0 && hi[k] == 1.0 && lp.is_integer(k) {
                        // x_k is forced to l, so its literal at the other value is 0 with x_j = v.
                        let other = 2 * k as u32 + u32::from(l == 1.0);
                        out.push((at, other));
                    }
                }
            }
        }
        // Both sides possible: each side's tightenings are what the binary at that value implies.
        if let Some(out) = implications.as_deref_mut() {
            out.record(j, &down, &up, implication_cap);
        }
        // Both sides possible: a column both tightened keeps the union of its two boxes.
        let tightened_before = report.tightened;
        let equivalences_before = implications
            .as_deref()
            .map_or(0, |i| i.equivalences().len());
        for (idx, &(k, _, _)) in down.iter().enumerate() {
            seen[k] = idx;
        }
        for &(k, l1, h1) in &up {
            let idx = seen[k];
            if idx == usize::MAX || idx >= down.len() || down[idx].0 != k {
                continue;
            }
            let (_, l0, h0) = down[idx];
            // Both sides fix a binary, to opposite values: it equals the probed binary or its
            // complement at every integer-feasible point.
            if let Some(out) = implications.as_deref_mut()
                && k != j
                && l0 == h0
                && l1 == h1
                && l0 != l1
                && lo[k] == 0.0
                && hi[k] == 1.0
                && lp.is_integer(k)
            {
                out.record_equivalence(j, k, l1 == 0.0);
            }
            let (l, h) = (l0.min(l1), h0.max(h1));
            if l > lo[k] || h < hi[k] {
                let (l, h) = (l.max(lo[k]), h.min(hi[k]));
                lo[k] = l;
                hi[k] = h;
                prop.set_base(k, l, h);
                established = true;
                report.tightened += 1;
            }
        }
        for &(k, _, _) in &down {
            seen[k] = usize::MAX;
        }
        // A probe that found an equivalence found something, as one that tightened a bound did.
        let found_equivalence = implications
            .as_deref()
            .map_or(0, |i| i.equivalences().len())
            > equivalences_before;
        if report.tightened == tightened_before && !found_equivalence {
            stall += 1;
        } else {
            stall = 0;
        }
    }

    if !established {
        return Ok(None);
    }
    let mut model = lp.clone();
    model.col_lower = lo;
    model.col_upper = hi;
    Ok(Some(model))
}

/// **Probing on set-partitioning rows**: a row `Σ_{j∈S} x_j = 1` over binaries is a disjunction
/// with one branch per member, `x_j = 1` and the rest 0, and every integer-feasible point lies in
/// one of them. Each member is set to 1 on the global box and the rows are propagated from it, as a
/// side of a binary's probe is ([`side`]). A member whose branch proves the box empty is fixed to
/// 0. A column every remaining branch tightens keeps the union of their boxes, which binary probing
/// (a two-way disjunction) cannot see when no single member's two sides agree. Each row is taken
/// once, on the bounds the earlier ones established, while the budget lasts: next is always the row
/// with the fewest members not yet fixed to 0, recounted after every row, so the rows that cost
/// the fewest branches go first and their fixings shorten the rest ([`FewestLive`]). Returns how
/// many columns it fixed or tightened.
///
/// # Errors
/// [`Infeasible`] when every branch of some row proves the box empty.
#[allow(clippy::too_many_arguments)]
fn probe_partitions(
    prop: &mut Propagator<'_>,
    lp: &Model,
    rows: &RowView,
    tol: Tolerances,
    shared: bool,
    side_work: u64,
    budget: &mut u64,
    lo: &mut [f64],
    hi: &mut [f64],
    report: &mut ProbeReport,
    stop: &dyn Fn() -> bool,
) -> Result<usize, Infeasible> {
    let n = lp.num_cols();
    let partition = |i: usize| {
        if lp.row_lower[i] != 1.0 || lp.row_upper[i] != 1.0 {
            return false;
        }
        let (cols, vals) = rows.row(i);
        cols.len() >= 2
            && cols.iter().zip(vals).all(|(&j, &a)| {
                let j = j as usize;
                a == 1.0 && lp.is_integer(j) && lp.col_lower[j] >= 0.0 && lp.col_upper[j] <= 1.0
            })
    };
    let order: Vec<usize> = (0..lp.num_rows()).filter(|&i| partition(i)).collect();
    let mut next = FewestLive::new(&order, rows, n, hi);
    let mut found = 0;
    // Per column: in how many of the row's surviving branches it was tightened, and the union of
    // those boxes. `touched` lists the columns with a count, to reset them after the row.
    let mut count = vec![0u32; n];
    let mut ulo = vec![0.0f64; n];
    let mut uhi = vec![0.0f64; n];
    let mut touched: Vec<usize> = Vec::new();
    let mut branch: Vec<(usize, f64, f64)> = Vec::new();
    while let Some(i) = next.pop() {
        if *budget == 0 {
            report.budget_spent = true;
            break;
        }
        if stop() {
            report.stopped = true;
            break;
        }
        let members: Vec<usize> = rows.row(i).0.iter().map(|&j| j as usize).collect();
        if members.iter().any(|&j| lo[j] == 1.0) {
            continue; // the row is already decided
        }
        report.partition_rows += 1;
        let mut alive = 0u32;
        let mut cut_short = false;
        if shared {
            let live: Vec<usize> = members.iter().copied().filter(|&j| hi[j] != 0.0).collect();
            let mut acc = Union {
                count: &mut count,
                ulo: &mut ulo,
                uhi: &mut uhi,
                touched: &mut touched,
                alive: 0,
                impossible: Vec::new(),
            };
            prop.load(&[]);
            prop.keep_undo();
            let mut walk = SharedZeros {
                lp,
                tol,
                side_work,
                budget: &mut *budget,
                stop,
                lo,
                hi,
            };
            cut_short = walk.split(prop, &live, false, &mut acc).is_err();
            prop.drop_undo();
            alive = acc.alive;
            for j in acc.impossible {
                lo[j] = 0.0;
                hi[j] = 0.0;
                prop.set_base(j, 0.0, 0.0);
                next.moved(j);
                report.fixed += 1;
                report.partition_found += 1;
                found += 1;
            }
        } else {
            for &j in &members {
                if hi[j] == 0.0 {
                    continue;
                }
                if *budget == 0 || stop() {
                    // A row whose branches were not all taken holds no union; the members already
                    // proved impossible stay fixed.
                    cut_short = true;
                    break;
                }
                if !side(prop, lp, j, 1.0, tol, side_work, budget, &mut branch, None) {
                    // Setting it to 1 is impossible: the member is 0.
                    lo[j] = 0.0;
                    hi[j] = 0.0;
                    prop.set_base(j, 0.0, 0.0);
                    next.moved(j);
                    report.fixed += 1;
                    report.partition_found += 1;
                    found += 1;
                    continue;
                }
                // The branch's own fixing of `j` is not in its tightenings; record it as one.
                branch.push((j, 1.0, 1.0));
                for &(k, l, h) in &branch {
                    if count[k] == alive {
                        if count[k] == 0 {
                            touched.push(k);
                            ulo[k] = l;
                            uhi[k] = h;
                        } else {
                            ulo[k] = ulo[k].min(l);
                            uhi[k] = uhi[k].max(h);
                        }
                        count[k] += 1;
                    }
                }
                alive += 1;
            }
        }
        if cut_short {
            for &k in &touched {
                count[k] = 0;
            }
            touched.clear();
            report.stopped |= stop();
            break;
        }
        if alive == 0 {
            report.infeasible = true;
            return Err(Infeasible);
        }
        for &k in &touched {
            if count[k] == alive {
                let (l, h) = (ulo[k].max(lo[k]), uhi[k].min(hi[k]));
                if l > lo[k] || h < hi[k] {
                    lo[k] = l;
                    hi[k] = h;
                    prop.set_base(k, l, h);
                    next.moved(k);
                    if l == h && lp.is_integer(k) {
                        report.fixed += 1;
                    } else {
                        report.tightened += 1;
                    }
                    report.partition_found += 1;
                    found += 1;
                }
            }
            count[k] = 0;
        }
        touched.clear();
        next.recount(rows, lo, hi);
    }
    Ok(found)
}

/// One partition row's branches under way: per column, in how many surviving branches it was
/// tightened and the union of those boxes (`touched` lists the columns with a count), how many
/// branches survived, and the members whose branch proved the box empty.
struct Union<'a> {
    count: &'a mut [u32],
    ulo: &'a mut [f64],
    uhi: &'a mut [f64],
    touched: &'a mut Vec<usize>,
    alive: u32,
    impossible: Vec<usize>,
}

impl Union<'_> {
    /// A surviving branch's box: `tight` holds every column it moved off the global box.
    fn add(&mut self, tight: &[(usize, f64, f64)]) {
        for &(k, l, h) in tight {
            if self.count[k] == self.alive {
                if self.count[k] == 0 {
                    self.touched.push(k);
                    self.ulo[k] = l;
                    self.uhi[k] = h;
                } else {
                    self.ulo[k] = self.ulo[k].min(l);
                    self.uhi[k] = self.uhi[k].max(h);
                }
                self.count[k] += 1;
            }
        }
        self.alive += 1;
    }
}

/// The branches of one partition row taken with their zeros shared
/// ([`ProbeBudget::partition_shared`]). Every branch of the row sets its member to 1 and the
/// others to 0, so two branches differ in one zero. The live members split in halves `L` and
/// `R`: `R` is set to 0 and propagated once, and every branch whose 1 is in `L` starts from that
/// box, recursively; then the same with the halves swapped. A box proved empty proves every
/// branch under it empty. Propagation only tightens, so a branch ends in the box its own
/// propagation reaches, up to where a work cap stops a propagation.
struct SharedZeros<'a> {
    lp: &'a Model,
    tol: Tolerances,
    side_work: u64,
    budget: &'a mut u64,
    stop: &'a dyn Fn() -> bool,
    /// The global box.
    lo: &'a [f64],
    hi: &'a [f64],
}

/// The row's branches were not all taken: the budget ran out or the caller asked to stop.
struct CutShort;

impl SharedZeros<'_> {
    /// Propagate the box's changes since the last propagation, charging the budget. `Err` when
    /// the box is empty; `Ok(true)` when the work cap stopped the propagation with rows left.
    fn propagate(&mut self, prop: &mut Propagator<'_>) -> Result<bool, Infeasible> {
        let mut work = self.side_work.min(*self.budget);
        let given = work;
        let stops = prop.budget_stops();
        let result = prop
            .linear
            .propagate(self.lp, &mut prop.nb, self.tol, &mut work);
        *self.budget -= given - work;
        result.map(|()| prop.budget_stops() > stops)
    }

    /// Set every column of `cols` to `v` and propagate. After a box whose propagation the work
    /// cap stopped (`stale`), the propagation also starts from every column the box moved off
    /// the global one, so the rows that propagation left are read. `Err` when the box is empty;
    /// `Ok(true)` when the work cap stopped this propagation.
    fn set(
        &mut self,
        prop: &mut Propagator<'_>,
        cols: &[usize],
        v: f64,
        stale: bool,
    ) -> Result<bool, Infeasible> {
        for &j in cols {
            prop.nb.tighten(j, v, v, self.tol)?;
        }
        if stale {
            let mut moved = Vec::new();
            prop.own_tightenings(&mut moved);
            for (k, l, h) in moved {
                if l > self.lo[k] || h < self.hi[k] {
                    prop.seed_column(k);
                }
            }
        }
        self.propagate(prop)
    }

    /// Take the branches of `live` from the current box, in which every other live member of
    /// the row is 0; `stale` says the work cap stopped a propagation of the box.
    fn split(
        &mut self,
        prop: &mut Propagator<'_>,
        live: &[usize],
        stale: bool,
        acc: &mut Union<'_>,
    ) -> Result<(), CutShort> {
        if live.is_empty() {
            return Ok(());
        }
        if *self.budget == 0 || (self.stop)() {
            return Err(CutShort);
        }
        if let [j] = *live {
            let mark = prop.undo_mark();
            if self.set(prop, &[j], 1.0, stale).is_ok() {
                let mut tight = Vec::new();
                prop.own_tightenings(&mut tight);
                tight.retain(|&(k, l, h)| l > self.lo[k] || h < self.hi[k]);
                acc.add(&tight);
            } else {
                acc.impossible.push(j);
            }
            prop.undo_to(mark);
            return Ok(());
        }
        let (left, right) = live.split_at(live.len() / 2);
        for (keep, zero) in [(left, right), (right, left)] {
            let mark = prop.undo_mark();
            if let Ok(cut) = self.set(prop, zero, 0.0, stale) {
                let done = self.split(prop, keep, stale || cut, acc);
                prop.undo_to(mark);
                done?;
            } else {
                acc.impossible.extend_from_slice(keep);
                prop.undo_to(mark);
            }
        }
        Ok(())
    }
}

/// The order [`probe_partitions`] takes its rows in: the row with the fewest live members (not
/// fixed to 0) first, then the shorter row, then the lower index. A row's count only falls, so a
/// fall pushes a fresh entry and the stale one is skipped when it surfaces. A row with a member
/// fixed to 1 is decided and leaves the order.
struct FewestLive {
    /// Each candidate row's live members, `u32::MAX` once it was taken or decided.
    live: Vec<u32>,
    /// The candidate rows, indexed as `live` is.
    rows: Vec<usize>,
    /// Per column, the candidate rows it is a member of (as indices into `rows`), in CSR form.
    col_start: Vec<usize>,
    col_rows: Vec<u32>,
    /// Columns moved since the last recount, and whether each is listed.
    moved: Vec<usize>,
    is_moved: Vec<bool>,
    /// `(live, length, row, slot)`, least first.
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize, usize, u32)>>,
}

impl FewestLive {
    fn new(order: &[usize], view: &RowView, n: usize, hi: &[f64]) -> Self {
        let mut col_start = vec![0usize; n + 1];
        for &i in order {
            for &j in view.row(i).0 {
                col_start[j as usize + 1] += 1;
            }
        }
        for j in 0..n {
            col_start[j + 1] += col_start[j];
        }
        let mut fill = col_start.clone();
        let mut col_rows = vec![0u32; col_start[n]];
        let mut live = Vec::with_capacity(order.len());
        let mut heap = std::collections::BinaryHeap::with_capacity(order.len());
        for (slot, &i) in order.iter().enumerate() {
            let slot = u32::try_from(slot).expect("partition rows outgrew u32");
            let cols = view.row(i).0;
            for &j in cols {
                col_rows[fill[j as usize]] = slot;
                fill[j as usize] += 1;
            }
            let count = cols.iter().filter(|&&j| hi[j as usize] != 0.0).count();
            let count = u32::try_from(count).expect("row outgrew u32");
            live.push(count);
            heap.push(std::cmp::Reverse((count, cols.len(), i, slot)));
        }
        FewestLive {
            live,
            rows: order.to_vec(),
            col_start,
            col_rows,
            moved: Vec::new(),
            is_moved: vec![false; n],
            heap,
        }
    }

    /// The next row to probe, `None` once every row was taken.
    fn pop(&mut self) -> Option<usize> {
        while let Some(std::cmp::Reverse((count, _, i, slot))) = self.heap.pop() {
            if self.live[slot as usize] == count {
                self.live[slot as usize] = u32::MAX;
                return Some(i);
            }
        }
        None
    }

    /// Column `j`'s bounds moved: the rows it is a member of are recounted at the next
    /// [`recount`](Self::recount).
    fn moved(&mut self, j: usize) {
        if !self.is_moved[j] {
            self.is_moved[j] = true;
            self.moved.push(j);
        }
    }

    /// Recount the rows of the columns moved since the last recount.
    fn recount(&mut self, view: &RowView, lo: &[f64], hi: &[f64]) {
        for j in std::mem::take(&mut self.moved) {
            self.is_moved[j] = false;
            for &slot in &self.col_rows[self.col_start[j]..self.col_start[j + 1]] {
                let s = slot as usize;
                if self.live[s] == u32::MAX {
                    continue;
                }
                let i = self.rows[s];
                let cols = view.row(i).0;
                if cols.iter().any(|&k| lo[k as usize] == 1.0) {
                    self.live[s] = u32::MAX; // decided
                    continue;
                }
                let count = cols.iter().filter(|&&k| hi[k as usize] != 0.0).count();
                let count = u32::try_from(count).expect("row outgrew u32");
                if count < self.live[s] {
                    self.live[s] = count;
                    self.heap
                        .push(std::cmp::Reverse((count, cols.len(), i, slot)));
                }
            }
        }
    }
}

/// Propagate the global box (the propagator's base bounds) with column `j` fixed at `v`,
/// spending at most `side_work` of `budget`, with the kept pairs beside the rows when there are
/// any. `false` when the side proves the box empty; otherwise `out` holds the side's own
/// tightenings as absolute `(col, lo, hi)` bounds.
#[allow(clippy::too_many_arguments)]
fn side(
    prop: &mut Propagator<'_>,
    lp: &Model,
    j: usize,
    v: f64,
    tol: Tolerances,
    side_work: u64,
    budget: &mut u64,
    out: &mut Vec<(usize, f64, f64)>,
    mut pairs: Option<&mut Pairs>,
) -> bool {
    prop.load(&[(j, v, v)]);
    prop.seed_column(j);
    let mut work = side_work.min(*budget);
    let given = work;
    let result = loop {
        if let Err(e) = prop.linear.propagate(lp, &mut prop.nb, tol, &mut work) {
            break Err(e);
        }
        let Some(kept) = pairs.as_deref_mut() else {
            break Ok(());
        };
        match kept.propagate(&mut prop.nb, tol, &mut work) {
            Err(e) => break Err(e),
            Ok(true) if work > 0 => {}
            Ok(_) => break Ok(()),
        }
    };
    *budget -= given - work;
    out.clear();
    if result.is_err() {
        return false;
    }
    prop.own_tightenings(out);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::VarType;
    use crate::model::ModelBuilder;

    const TOL: Tolerances = Tolerances {
        feas: 1e-6,
        int: 1e-6,
    };

    fn probed(lp: &Model) -> (Result<Option<Model>, Infeasible>, ProbeReport) {
        let mut report = ProbeReport::OFF;
        let r = probe(lp, TOL, &ProbeBudget::default(), &mut report);
        (r, report)
    }

    /// Binaries `x, a, b, y` with `x + a ≤ 1`, `x + b ≤ 1` and `y ≤ a + b`. Probing `x` first
    /// finds `x = 1` forcing `a = b = 0` and so `y = 0`. With the pairs kept, the later probe of
    /// `y = 1` takes the contrapositive, `x = 0`; the rows alone leave `x` free there, since
    /// `y = 1` only asks `a + b ≥ 1`. Without the pairs `y`'s up side implies nothing.
    #[test]
    fn kept_pairs_give_a_later_side_the_contrapositive() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let a = b.add_var("a", 1.0, 0.0, 1.0);
        let bb = b.add_var("b", 1.0, 0.0, 1.0);
        let y = b.add_var("y", -1.0, 0.0, 1.0);
        b.add_constraint("xa", &[(x, 1.0), (a, 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint("xb", &[(x, 1.0), (bb, 1.0)], f64::NEG_INFINITY, 1.0);
        b.add_constraint(
            "yab",
            &[(y, 1.0), (a, -1.0), (bb, -1.0)],
            f64::NEG_INFINITY,
            0.0,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 4];
        let up_of_y = |pairs: bool| {
            let mut report = ProbeReport::OFF;
            let mut imp = Implications::default();
            let budget = ProbeBudget {
                pairs,
                ..ProbeBudget::default()
            };
            probe_recording_until(
                &lp,
                TOL,
                &budget,
                &mut report,
                &|| false,
                None,
                Some(&mut imp),
            )
            .unwrap();
            // A binary whose two sides imply nothing is not recorded.
            imp.iter()
                .find(|&(j, _, _)| j == 3)
                .map(|(_, _, up)| up.to_vec())
                .unwrap_or_default()
        };
        assert!(
            up_of_y(false).is_empty(),
            "the rows alone fix nothing under y = 1"
        );
        assert_eq!(
            up_of_y(true),
            vec![(0, 0.0, 0.0)],
            "the pair gives x = 0 under y = 1"
        );
    }

    /// `x ∈ [0, 50]` with `x + 40·y ≤ 50`: `y = 1` implies `x ≤ 10`, `y = 0` implies nothing new.
    /// The record holds the up side's bound and nothing for the down side.
    #[test]
    fn a_binary_possible_both_ways_records_what_each_side_implies() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", -1.0, 0.0, 50.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        b.add_constraint("cap", &[(x, 1.0), (y, 40.0)], f64::NEG_INFINITY, 50.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        let mut report = ProbeReport::OFF;
        let mut imp = Implications::default();
        let r = probe_recording_until(
            &lp,
            TOL,
            &ProbeBudget::default(),
            &mut report,
            &|| false,
            None,
            Some(&mut imp),
        );
        assert!(
            r.unwrap().is_none(),
            "both sides possible, nothing holds on both"
        );
        assert_eq!(imp.binaries(), 1);
        let (j, down, up) = imp.iter().next().unwrap();
        assert_eq!(j, 1);
        assert!(down.is_empty(), "y = 0 leaves x at its box: {down:?}");
        assert_eq!(up.len(), 1);
        let (k, l, h) = up[0];
        assert_eq!(k as usize, 0);
        assert_eq!(l, 0.0);
        assert!((h - 10.0).abs() < 1e-9, "x ≤ 10 under y = 1, got {h}");
    }

    /// `x = 1` forces `u = 1` (`x ≤ u`) and then `y = 1` (`u ≤ y`); `x = 0` forces `v = 1`
    /// (`x + v ≥ 1`) and then `y = 0` (`v + y ≤ 1`): no row states `y = x`, probing finds it.
    #[test]
    fn opposite_fixings_on_the_two_sides_record_an_equivalence() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        let u = b.add_var("u", 0.0, 0.0, 1.0);
        let v = b.add_var("v", 0.0, 0.0, 1.0);
        b.add_constraint("a", &[(x, 1.0), (u, -1.0)], f64::NEG_INFINITY, 0.0);
        b.add_constraint("b", &[(u, 1.0), (y, -1.0)], f64::NEG_INFINITY, 0.0);
        b.add_constraint("c", &[(x, 1.0), (v, 1.0)], 1.0, f64::INFINITY);
        b.add_constraint("d", &[(v, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 4];
        let mut report = ProbeReport::OFF;
        let mut imp = Implications::default();
        let r = probe_recording_until(
            &lp,
            TOL,
            &ProbeBudget::default(),
            &mut report,
            &|| false,
            None,
            Some(&mut imp),
        );
        r.unwrap();
        let eqs = imp.equivalences();
        // Whichever binary was probed first records the others against itself: `x` and `y`
        // are related directly, or both to `u`.
        let related = |a: u32, b: u32| {
            eqs.contains(&(a, b, false))
                || eqs.contains(&(b, a, false))
                || eqs.iter().any(|&(j, k, n)| {
                    !n && (k == a || j == a)
                        && eqs
                            .iter()
                            .any(|&(j2, k2, n2)| !n2 && j2 == j && (k2 == b || j2 == b))
                })
        };
        assert!(related(0, 1), "y = x, got {eqs:?}");
        assert!(
            eqs.iter().any(|&(_, _, negated)| negated),
            "v is the complement of x: {eqs:?}"
        );
    }

    /// A chain through a general integer and a rounding: `w ∈ [0, 215]` with `w ≥ q`,
    /// `215·y + w ≤ 215`, `x + y ≥ 1`, `x ≤ q`. `q = 1` gives `w ≥ 1`, then `215·y ≤ 214`, which
    /// rounds to `y = 0`, then `x = 1`; `q = 0` gives `x = 0`, then `y = 1`, then `w = 0`. So
    /// `x = q` and `y = 1 − q`, neither stated by a row and the second not implied by the LP.
    #[test]
    fn a_chain_through_a_general_integer_and_a_rounding_records_both_equivalences() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        let q = b.add_var("q", 1.0, 0.0, 1.0);
        let w = b.add_var("w", 1.0, 0.0, 215.0);
        b.add_constraint("a", &[(w, 1.0), (q, -1.0)], 0.0, f64::INFINITY);
        b.add_constraint("b", &[(y, 215.0), (w, 1.0)], f64::NEG_INFINITY, 215.0);
        b.add_constraint("c", &[(x, 1.0), (y, 1.0)], 1.0, f64::INFINITY);
        b.add_constraint("d", &[(x, 1.0), (q, -1.0)], f64::NEG_INFINITY, 0.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Integer,
        ];
        let mut report = ProbeReport::OFF;
        let mut imp = Implications::default();
        // Eight nonzeros: the default side budget stops the chain at its second row, so the
        // test gives each side the passes a model this small needs.
        let budget = ProbeBudget {
            side_passes: 100.0,
            ..ProbeBudget::default()
        };
        probe_recording_until(
            &lp,
            TOL,
            &budget,
            &mut report,
            &|| false,
            None,
            Some(&mut imp),
        )
        .unwrap();
        let eqs = imp.equivalences();
        let sides: Vec<_> = imp
            .iter()
            .map(|(j, d, u)| (j, d.to_vec(), u.to_vec()))
            .collect();
        let has = |a: u32, c: u32, n: bool| eqs.contains(&(a, c, n)) || eqs.contains(&(c, a, n));
        assert!(
            has(2, 0, false) || has(0, 1, true) && has(2, 1, true),
            "x = q: {eqs:?}; sides {sides:?}; {report:?}"
        );
        assert!(
            has(2, 1, true) || has(0, 1, true) && has(2, 0, false),
            "y = 1 − q: {eqs:?}"
        );
    }

    /// x₁ + x₂ + x₃ = 1 over binaries, and z ∈ [0, 10] with z + 6x_j ≤ 10 for each j: whichever
    /// member is 1 caps z at 4, so every point has z ≤ 4. Binary probing cannot see it: x_j = 0
    /// leaves the other two free and z at 10. Probing the partition row's three branches can.
    /// A partition row's branches taken with their zeros shared reach the box taking each
    /// branch on its own does: on random pure-integer models with set-partitioning rows over
    /// overlapping members and knapsack rows beside them, probing ends in the same bounds (or
    /// proves the model infeasible) either way, and the partition rows find something on enough
    /// of them that the comparison is not vacuous. The budgets never stop a propagation here:
    /// where a work cap stops one, the two orders stop at different rows and may end in
    /// different (valid) boxes.
    #[test]
    fn shared_zeros_reach_the_box_each_branch_reaches_alone() {
        let mut rng = 0x5eed_u64;
        let mut next = |k: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % k
        };
        let mut found_some = 0;
        for _ in 0..300 {
            let n = 8 + next(10) as usize;
            let mut b = ModelBuilder::new();
            let x: Vec<_> = (0..n)
                .map(|j| b.add_var(format!("x{j}"), next(7) as f64 - 3.0, 0.0, 1.0))
                .collect();
            let g = b.add_var("g", 1.0, 0.0, 6.0);
            for r in 0..2 + next(3) {
                let len = 3 + next(5) as usize;
                let mut members: Vec<usize> = (0..n).collect();
                for k in 0..len.min(n) {
                    let pick = k + next((n - k) as u64) as usize;
                    members.swap(k, pick);
                }
                let terms: Vec<_> = members[..len.min(n)].iter().map(|&j| (x[j], 1.0)).collect();
                b.add_constraint(format!("p{r}"), &terms, 1.0, 1.0);
            }
            for r in 0..2 + next(4) {
                let mut terms = vec![(g, 1.0 + next(2) as f64)];
                for &xj in &x {
                    if next(3) == 0 {
                        terms.push((xj, 1.0 + next(5) as f64));
                    }
                }
                b.add_constraint(
                    format!("k{r}"),
                    &terms,
                    f64::NEG_INFINITY,
                    4.0 + next(6) as f64,
                );
            }
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Binary; n];
            lp.col_type.push(VarType::Integer);
            let each = ProbeBudget {
                side_passes: 1000.0,
                total_passes: 1e6,
                ..ProbeBudget::default()
            };
            let shared = ProbeBudget {
                partition_shared: true,
                ..each
            };
            let (mut r_each, mut r_shared) = (ProbeReport::OFF, ProbeReport::OFF);
            let a = probe(&lp, TOL, &each, &mut r_each);
            let s = probe(&lp, TOL, &shared, &mut r_shared);
            match (a, s) {
                (Err(Infeasible), Err(Infeasible)) => {}
                (Ok(a), Ok(s)) => {
                    let bounds = |m: Option<Model>| {
                        m.map_or((lp.col_lower.clone(), lp.col_upper.clone()), |m| {
                            (m.col_lower, m.col_upper)
                        })
                    };
                    assert_eq!(bounds(a), bounds(s));
                    assert_eq!(r_each.partition_found, r_shared.partition_found);
                    found_some += usize::from(r_shared.partition_found > 0);
                }
                (a, s) => panic!("each {:?}, shared {:?}", a.is_ok(), s.is_ok()),
            }
        }
        assert!(
            found_some >= 30,
            "the partition rows found something on {found_some} models"
        );
    }

    /// Under the shipped work caps, which stop propagations on these models, the shared
    /// branches still cut off no feasible point: every integer point of 150 random models that
    /// meets every row lies in the box probing ends in.
    #[test]
    fn shared_zeros_under_tight_work_caps_keep_every_feasible_point() {
        let mut rng = 0x5eed_u64;
        let mut next = |k: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % k
        };
        let mut found_some = 0;
        for _ in 0..150 {
            let n = 6 + next(6) as usize;
            let mut b = ModelBuilder::new();
            let x: Vec<_> = (0..n)
                .map(|j| b.add_var(format!("x{j}"), next(7) as f64 - 3.0, 0.0, 1.0))
                .collect();
            let g = b.add_var("g", 1.0, 0.0, 6.0);
            for r in 0..2 + next(3) {
                let len = 3 + next(5) as usize;
                let mut members: Vec<usize> = (0..n).collect();
                for k in 0..len.min(n) {
                    let pick = k + next((n - k) as u64) as usize;
                    members.swap(k, pick);
                }
                let terms: Vec<_> = members[..len.min(n)].iter().map(|&j| (x[j], 1.0)).collect();
                b.add_constraint(format!("p{r}"), &terms, 1.0, 1.0);
            }
            for r in 0..2 + next(4) {
                let mut terms = vec![(g, 1.0 + next(2) as f64)];
                for &xj in &x {
                    if next(3) == 0 {
                        terms.push((xj, 1.0 + next(5) as f64));
                    }
                }
                b.add_constraint(
                    format!("k{r}"),
                    &terms,
                    f64::NEG_INFINITY,
                    4.0 + next(6) as f64,
                );
            }
            let mut lp = b.build().unwrap();
            lp.col_type = vec![VarType::Binary; n];
            lp.col_type.push(VarType::Integer);
            // One pass of the matrix a side, as shipped: on these models it stops propagations.
            let shared = ProbeBudget {
                partition_shared: true,
                ..ProbeBudget::default()
            };
            let mut report = ProbeReport::OFF;
            let Ok(Some(m)) = probe(&lp, TOL, &shared, &mut report) else {
                continue;
            };
            found_some += usize::from(report.partition_found > 0);
            let rows = RowView::new(&lp);
            for bits in 0u32..1 << n {
                for gv in 0..=6 {
                    let mut x: Vec<f64> = (0..n).map(|j| f64::from((bits >> j) & 1)).collect();
                    x.push(f64::from(gv));
                    let feasible = (0..lp.num_rows()).all(|i| {
                        let (cols, vals) = rows.row(i);
                        let a: f64 = cols
                            .iter()
                            .zip(vals)
                            .map(|(&j, &v)| v * x[j as usize])
                            .sum();
                        a >= lp.row_lower[i] - 1e-9 && a <= lp.row_upper[i] + 1e-9
                    });
                    if feasible {
                        for (j, &v) in x.iter().enumerate() {
                            assert!(
                                v >= m.col_lower[j] && v <= m.col_upper[j],
                                "a feasible point leaves the probed box at column {j}"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            found_some >= 10,
            "the partition rows found something on {found_some} models"
        );
    }

    #[test]
    fn a_partition_rows_branches_bound_what_no_single_binary_does() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..3)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        let z = b.add_var("z", 0.0, 0.0, 10.0);
        b.add_constraint("one", &[(x[0], 1.0), (x[1], 1.0), (x[2], 1.0)], 1.0, 1.0);
        for (j, &xj) in x.iter().enumerate() {
            b.add_constraint(
                format!("cap{j}"),
                &[(z, 1.0), (xj, 6.0)],
                f64::NEG_INFINITY,
                10.0,
            );
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
        ];
        let binaries = ProbeBudget {
            partition_rows: false,
            ..ProbeBudget::default()
        };
        let mut plain_report = ProbeReport::OFF;
        let plain = probe(&lp, TOL, &binaries, &mut plain_report).unwrap();
        assert!(
            plain.is_none_or(|m| m.col_upper[3] == 10.0),
            "binary probing alone"
        );
        let budget = ProbeBudget {
            partition_rows: true,
            ..ProbeBudget::default()
        };
        let mut report = ProbeReport::OFF;
        let model = probe(&lp, TOL, &budget, &mut report)
            .unwrap()
            .expect("a bound");
        assert_eq!(model.col_upper[3], 4.0);
        assert_eq!((report.partition_rows, report.partition_found), (1, 1));
    }

    /// The partition rows go fewest live members first, recounted as columns are fixed: rows
    /// A = {0..4}, B = {4, 5, 6}, C = {7, 8} start at 4, 3 and 2 live members, so C goes first;
    /// fixing 1, 2 and 3 to 0 leaves A one live member, so A overtakes B; fixing 4 to 1 decides B,
    /// which then never goes.
    #[test]
    fn the_partition_row_with_the_fewest_live_members_goes_next() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..9)
            .map(|j| b.add_var(format!("x{j}"), 0.0, 0.0, 1.0))
            .collect();
        let row = |cols: std::ops::Range<usize>| cols.map(|j| (x[j], 1.0)).collect::<Vec<_>>();
        b.add_constraint("a", &row(0..4), 1.0, 1.0);
        b.add_constraint("b", &row(4..7), 1.0, 1.0);
        b.add_constraint("c", &row(7..9), 1.0, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 9];
        let view = RowView::new(&lp);
        let mut lo = vec![0.0; 9];
        let mut hi = vec![1.0; 9];
        let mut order = FewestLive::new(&[0, 1, 2], &view, 9, &hi);
        assert_eq!(order.pop(), Some(2), "C has two live members");
        hi[1..4].fill(0.0);
        for j in 1..4 {
            order.moved(j);
        }
        order.recount(&view, &lo, &hi);
        assert_eq!(order.pop(), Some(0), "A is down to one live member");
        lo[4] = 1.0;
        order.moved(4);
        order.recount(&view, &lo, &hi);
        assert_eq!(order.pop(), None, "B is decided");
    }

    /// A model with one integer point, (−1, 1, 2, 0, −1, 1), which sits on its equation and on
    /// the upper side of its second row. Probing its one binary must keep that point: the side
    /// x₁ = 0 is empty, and its failed propagation must not leave a bound behind for the side
    /// x₁ = 1 (a box a row proves empty is reloaded to the model's bounds, `propagate`).
    #[test]
    fn probing_keeps_the_only_point_when_one_side_fails() {
        let mut b = ModelBuilder::new();
        let lo = [-1.0, 0.0, 0.0, 0.0, -2.0, -1.0];
        let hi = [1.0, 1.0, 2.0, 3.0, -1.0, 1.0];
        let v: Vec<_> = (0..6)
            .map(|j| b.add_var(format!("x{j}"), 0.0, lo[j], hi[j]))
            .collect();
        b.add_constraint(
            "r0",
            &[
                (v[0], 1.2),
                (v[1], 3.0),
                (v[2], -0.25),
                (v[3], -2.0),
                (v[4], -2.5),
                (v[5], 2.0),
            ],
            5.8,
            5.8,
        );
        b.add_constraint(
            "r1",
            &[(v[0], -4.0), (v[1], -1.75), (v[3], 0.5), (v[4], 1.5)],
            -1.25,
            0.75,
        );
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Integer; 6];
        let (r, report) = probed(&lp);
        let m = r
            .expect("the model has an integer point")
            .expect("probing fixes x1");
        assert!(!report.infeasible);
        let point = [-1.0, 1.0, 2.0, 0.0, -1.0, 1.0];
        for (j, &p) in point.iter().enumerate() {
            assert!(
                m.col_lower[j] <= p && p <= m.col_upper[j],
                "column {j} keeps {p}"
            );
        }
    }

    /// A probe asked to stop before its first binary probes none, says it stopped, and keeps
    /// what the rows established from the model's own bounds: the bounds it returns hold for
    /// every integer point, however early it stops.
    #[test]
    fn a_probe_told_to_stop_probes_nothing_and_says_so() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("cover", &[(x, 1.0), (y, -1.0)], 0.0, f64::INFINITY);
        b.add_constraint("pack", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        let mut report = ProbeReport::OFF;
        let r = probe_until(&lp, TOL, &ProbeBudget::default(), &mut report, &|| true);
        assert!(
            r.unwrap().is_none(),
            "nothing is established before the first probe"
        );
        assert!(report.stopped);
        assert_eq!((report.probed, report.fixed), (0, 0));
        // Unstopped, the same probe fixes y (the next test's model).
        let r = probe_until(&lp, TOL, &ProbeBudget::default(), &mut report, &|| false);
        assert!(r.unwrap().is_some());
        assert!(!report.stopped);
    }

    /// x ≥ y and x + y ≤ 1, y binary, x continuous in [0, 1]. Propagating the rows from the
    /// model's bounds derives nothing, but y = 1 forces x ≥ 1 and then x + y ≥ 2: the side is
    /// impossible, and probing fixes y = 0.
    #[test]
    fn a_side_that_is_impossible_fixes_the_binary() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("cover", &[(x, 1.0), (y, -1.0)], 0.0, f64::INFINITY);
        b.add_constraint("pack", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        let (r, report) = probed(&lp);
        let m = r.unwrap().unwrap();
        assert_eq!((m.col_lower[1], m.col_upper[1]), (0.0, 0.0), "y fixed at 0");
        assert_eq!(
            (m.col_lower[0], m.col_upper[0]),
            (0.0, 1.0),
            "x keeps its box"
        );
        assert_eq!((report.probed, report.fixed), (1, 1));
    }

    /// z continuous in [0, 10], y binary: z − 6y ≤ 2 and z + 6y ≤ 10. Row by row, the model's
    /// bounds only give z ≤ 8. y = 0 gives z ≤ 2 and y = 1 gives z ≤ 4, so every feasible point
    /// has z ≤ 4: the union of the two sides, not their intersection (2).
    #[test]
    fn a_column_both_sides_bound_keeps_the_union() {
        let mut b = ModelBuilder::new();
        let z = b.add_var("z", 0.0, 0.0, 10.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("low", &[(z, 1.0), (y, -6.0)], f64::NEG_INFINITY, 2.0);
        b.add_constraint("high", &[(z, 1.0), (y, 6.0)], f64::NEG_INFINITY, 10.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Continuous, VarType::Binary];
        let (r, report) = probed(&lp);
        let m = r.unwrap().unwrap();
        assert!(
            (m.col_upper[0] - 4.0).abs() < 1e-9,
            "z ≤ 4 from the union of the sides, got {}",
            m.col_upper[0]
        );
        assert_eq!(m.col_lower[0], 0.0);
        assert_eq!((m.col_lower[1], m.col_upper[1]), (0.0, 1.0), "y stays free");
        assert_eq!(report.tightened, 1);
    }

    /// Both sides of y impossible: x = y and x + y = 1 over binaries.
    /// A model where no probe finds anything stops after `stall` probes and says so; without a
    /// stall limit it probes every binary.
    #[test]
    fn a_run_of_empty_probes_stops_probing() {
        let mut b = ModelBuilder::new();
        let x: Vec<_> = (0..6)
            .map(|k| b.add_var(format!("x{k}"), 1.0, 0.0, 1.0))
            .collect();
        // One loose row: no side of any probe is infeasible or tightens anything.
        let terms: Vec<_> = x.iter().map(|&v| (v, 1.0)).collect();
        b.add_constraint("loose", &terms, f64::NEG_INFINITY, 10.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 6];
        let mut report = ProbeReport::OFF;
        let budget = ProbeBudget {
            stall: Some(2),
            ..ProbeBudget::default()
        };
        assert!(probe(&lp, TOL, &budget, &mut report).unwrap().is_none());
        assert!(report.stalled);
        assert_eq!(report.probed, 2);
        let mut report = ProbeReport::OFF;
        assert!(
            probe(&lp, TOL, &ProbeBudget::default(), &mut report)
                .unwrap()
                .is_none()
        );
        assert!(!report.stalled);
        assert_eq!(report.probed, 6);
    }

    #[test]
    fn both_sides_impossible_is_infeasible() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("eq", &[(x, 1.0), (y, -1.0)], 0.0, 0.0);
        b.add_constraint("one", &[(x, 1.0), (y, 1.0)], 1.0, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let (r, report) = probed(&lp);
        assert!(r.is_err());
        assert!(report.infeasible);
    }

    /// A column only one side tightens keeps its box: x + y ≤ 1 with z free of both.
    #[test]
    fn a_column_only_one_side_bounds_keeps_its_box() {
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 0.0, 0.0, 1.0);
        let y = b.add_var("y", 0.0, 0.0, 1.0);
        b.add_constraint("pack", &[(x, 1.0), (y, 1.0)], f64::NEG_INFINITY, 1.0);
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; 2];
        let (r, report) = probed(&lp);
        assert!(r.unwrap().is_none(), "nothing holds on both sides");
        assert_eq!((report.fixed, report.tightened), (0, 0));
        assert_eq!(report.probed, 2);
    }
    /// Running exact activities only skip rows that cannot tighten, so probing with them derives
    /// exactly what the plain scan does: the same verdict, the same box, the same counts. Random
    /// integer models of set-packing, covering, implication and knapsack rows, with general
    /// integers and a few continuous columns (whose rows are never kept exactly).
    /// Probing on three threads, each a share of the binaries, keeps every integer point: over
    /// random pure-integer models small enough to enumerate, every point lies in the joined box,
    /// satisfies every recorded implication, conflict and equivalence, and a model called
    /// infeasible has none. Some cases establish bounds, so the join is exercised.
    #[test]
    fn probing_on_several_threads_keeps_every_integer_point() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |k: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % k
        };
        let mut established = 0;
        for case in 0..300 {
            let n = 4 + next(5) as usize;
            let mut b = ModelBuilder::new();
            let mut types = Vec::with_capacity(n);
            let vars: Vec<_> = (0..n)
                .map(|j| {
                    let (hi, ty) = if next(4) == 0 {
                        (2.0, VarType::Integer)
                    } else {
                        (1.0, VarType::Binary)
                    };
                    types.push(ty);
                    b.add_var(format!("x{j}"), 1.0, 0.0, hi)
                })
                .collect();
            // Each row as (column, coefficient) terms and its two sides.
            type Row = (Vec<(usize, f64)>, f64, f64);
            let mut rows: Vec<Row> = Vec::new();
            for r in 0..2 + next(6) {
                let mut terms = Vec::new();
                for _ in 0..2 + next(3) {
                    let k = next(n as u64) as usize;
                    if terms.iter().any(|&(w, _)| w == vars[k]) {
                        continue;
                    }
                    let a = match next(4) {
                        0 => -1.0,
                        1 => 2.0,
                        _ => 1.0,
                    };
                    terms.push((vars[k], a));
                }
                let rhs = next(3) as f64;
                let (lo, hi) = match next(3) {
                    0 => (f64::NEG_INFINITY, rhs),
                    1 => (rhs - 1.0, f64::INFINITY),
                    _ => (rhs, rhs + 1.0),
                };
                b.add_constraint(format!("r{r}"), &terms, lo, hi);
                rows.push((
                    terms
                        .iter()
                        .map(|&(v, a)| (vars.iter().position(|&w| w == v).unwrap(), a))
                        .collect(),
                    lo,
                    hi,
                ));
            }
            let mut lp = b.build().unwrap();
            lp.col_type = types;
            // Every integer point of the box that satisfies every row.
            let mut points = Vec::new();
            let mut x = vec![0.0; n];
            loop {
                if rows.iter().all(|(t, lo, hi)| {
                    let act: f64 = t.iter().map(|&(k, a)| a * x[k]).sum();
                    act >= *lo - 1e-9 && act <= *hi + 1e-9
                }) {
                    points.push(x.clone());
                }
                let mut k = 0;
                while k < n {
                    x[k] += 1.0;
                    if x[k] <= lp.col_upper[k] {
                        break;
                    }
                    x[k] = 0.0;
                    k += 1;
                }
                if k == n {
                    break;
                }
            }
            let mut report = ProbeReport::OFF;
            let mut conflicts = Vec::new();
            let mut implied = Implications::default();
            let got = probe_recording_parallel_until(
                &lp,
                TOL,
                &ProbeBudget::default(),
                &mut report,
                &|| false,
                Some(&mut conflicts),
                Some(&mut implied),
                3,
            );
            let Ok(got) = got else {
                assert!(
                    points.is_empty(),
                    "case {case}: called infeasible with {points:?}"
                );
                continue;
            };
            if let Some(m) = &got {
                established += 1;
                for p in &points {
                    for k in 0..n {
                        assert!(
                            p[k] >= m.col_lower[k] - 1e-9 && p[k] <= m.col_upper[k] + 1e-9,
                            "case {case}: {p:?} outside column {k}'s box"
                        );
                    }
                }
            }
            let literal = |p: &[f64], lit: u32| {
                let v = p[(lit / 2) as usize];
                if lit.is_multiple_of(2) {
                    v == 1.0
                } else {
                    v == 0.0
                }
            };
            for p in &points {
                for &(a, c) in &conflicts {
                    assert!(
                        !(literal(p, a) && literal(p, c)),
                        "case {case}: {p:?} has both literals {a}, {c}"
                    );
                }
                for (j, down, up) in implied.iter() {
                    let side = if p[j] == 0.0 { down } else { up };
                    for &(k, l, h) in side {
                        let v = p[k as usize];
                        assert!(
                            v >= l - 1e-9 && v <= h + 1e-9,
                            "case {case}: {p:?} breaks x{j} = {} ⇒ x{k} in [{l}, {h}]",
                            p[j]
                        );
                    }
                }
                for &(j, k, negated) in implied.equivalences() {
                    let want = if negated {
                        1.0 - p[j as usize]
                    } else {
                        p[j as usize]
                    };
                    assert_eq!(p[k as usize], want, "case {case}: {p:?} breaks x{k} = x{j}");
                }
            }
        }
        assert!(
            established > 20,
            "only {established} cases established a bound"
        );
    }

    #[test]
    fn exact_activities_change_nothing_probing_derives() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |k: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % k
        };
        let mut nontrivial = 0;
        for case in 0..300 {
            let n = 4 + next(12) as usize;
            let mut b = ModelBuilder::new();
            let mut types = Vec::with_capacity(n);
            let vars: Vec<_> = (0..n)
                .map(|j| {
                    let kind = next(10);
                    let (hi, ty) = match kind {
                        0 => (4.0 + next(3) as f64, VarType::Continuous),
                        1 | 2 => (2.0 + next(4) as f64, VarType::Integer),
                        _ => (1.0, VarType::Binary),
                    };
                    types.push(ty);
                    b.add_var(format!("x{j}"), next(5) as f64 - 2.0, 0.0, hi)
                })
                .collect();
            for r in 0..2 + next(6) {
                let len = 2 + next(4) as usize;
                let mut terms = Vec::with_capacity(len);
                for _ in 0..len {
                    let v = vars[next(n as u64) as usize];
                    if terms.iter().any(|&(w, _)| w == v) {
                        continue;
                    }
                    let a = match next(4) {
                        0 => -1.0,
                        1 => 2.0 + next(3) as f64,
                        _ => 1.0,
                    };
                    terms.push((v, a));
                }
                let rhs = next(4) as f64;
                match next(3) {
                    0 => b.add_constraint(format!("r{r}"), &terms, f64::NEG_INFINITY, rhs),
                    1 => b.add_constraint(format!("r{r}"), &terms, rhs - 1.0, f64::INFINITY),
                    _ => b.add_constraint(format!("r{r}"), &terms, rhs, rhs + next(2) as f64),
                };
            }
            let mut lp = b.build().unwrap();
            lp.col_type = types;
            let budget = ProbeBudget::default();
            let (mut with, mut without) = (ProbeReport::OFF, ProbeReport::OFF);
            let a = probe_with(
                &lp,
                TOL,
                &budget,
                &mut with,
                true,
                &|| false,
                None,
                None,
                WHOLE,
            );
            let b = probe_with(
                &lp,
                TOL,
                &budget,
                &mut without,
                false,
                &|| false,
                None,
                None,
                WHOLE,
            );
            match (&a, &b) {
                (Ok(Some(x)), Ok(Some(y))) => {
                    assert_eq!(x.col_lower, y.col_lower, "case {case}");
                    assert_eq!(x.col_upper, y.col_upper, "case {case}");
                    nontrivial += 1;
                }
                (Ok(None), Ok(None)) | (Err(Infeasible), Err(Infeasible)) => {}
                _ => panic!("case {case}: {a:?} against {b:?}"),
            }
            assert_eq!(
                (with.probed, with.fixed, with.tightened),
                (without.probed, without.fixed, without.tightened),
                "case {case}"
            );
        }
        assert!(
            nontrivial > 50,
            "only {nontrivial} cases tightened anything"
        );
    }
}
