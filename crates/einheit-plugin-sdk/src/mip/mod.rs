//! **Write einheit-mip's search components in Rust.** A branching rule, a primal heuristic, a cut
//! separator or a lazy-constraint check is an item of a plugin, built with
//! [`crate::Plugin`] and exported with [`crate::export_plugin!`] like
//! any other; this module adds the four kinds ([`MipItems`]) and turns their traits into the
//! function tables of [`crate::mip::abi`]. A plugin author writes no `unsafe` code.
//!
//! A DFJ tour's subtour elimination as a lazy-constraint check, in outline:
//!
//! ```
//! use einheit_plugin_sdk::mip::{Ctx, LazyCheck, MipItems, Rows};
//! use einheit_plugin_sdk::{Error, Plugin};
//!
//! /// Rejects a point whose chosen edges hold a cycle that skips a city.
//! struct Subtours { cities: usize }
//!
//! impl LazyCheck for Subtours {
//!     fn check(&self, _ctx: &Ctx<'_>, x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error> {
//!         // Find a subtour `s` in the edges `x` chooses, then: at most |s| - 1 of its edges.
//!         # let _ = (x, self.cities);
//!         # let (cols, s): (Vec<usize>, usize) = (Vec::new(), 0);
//!         if !cols.is_empty() {
//!             rows.at_most(&cols, &vec![1.0; cols.len()], s as f64 - 1.0)?;
//!         }
//!         Ok(())
//!     }
//! }
//!
//! fn plugin() -> Plugin {
//!     Plugin::new("tsp", "0.1.0").mip_lazy("subtours", |_| Ok(Subtours { cities: 5 }))
//! }
//! einheit_plugin_sdk::export_plugin!(plugin);
//! ```
//!
//! einheit-mip then selects it as `tsp.subtours` (`mip.lazy.tsp.subtours.enabled = true`).

#![warn(missing_docs)]

mod export;

pub mod abi;
use crate::{Config, Error, LpView, Plugin};
use std::ffi::c_void;

/// Where a search stands when it calls one of its items: the model, the incumbent, the time left,
/// and a way to offer points.
pub struct Ctx<'a> {
    pub(crate) raw: &'a abi::EhMipCtx,
    pub(crate) lp: LpView<'a>,
}

impl<'a> Ctx<'a> {
    /// The model the search runs on. Every point and row is over its columns.
    #[must_use]
    pub fn lp(&self) -> &LpView<'a> {
        &self.lp
    }

    /// The racer making the call; 0 is the lead.
    #[must_use]
    pub fn racer(&self) -> usize {
        self.raw.racer
    }

    /// Nodes solved so far, by every racer.
    #[must_use]
    pub fn nodes(&self) -> u64 {
        self.raw.nodes
    }

    /// The incumbent and its objective, when there is one.
    #[must_use]
    pub fn incumbent(&self) -> Option<(&'a [f64], f64)> {
        export::incumbent(self.raw, self.lp.n_cols)
    }

    /// Seconds left in the solve; `None` when it has no time limit.
    #[must_use]
    pub fn remaining(&self) -> Option<f64> {
        let r = self.raw.remaining;
        r.is_finite().then_some(r.max(0.0))
    }

    /// Offer a point over the model's columns. The search verifies it on the model and against
    /// every lazy-constraint check once the call returns, and installs it when it holds and beats
    /// the incumbent.
    ///
    /// # Errors
    /// When `x` does not have one finite value per column.
    pub fn offer_point(&self, x: &[f64]) -> Result<(), Error> {
        export::offer_point(self.raw, x)
    }

    /// Solve the model's LP with `changes` applied, warm from the basis of the LP that produced
    /// the point this call was made from (the root's, or the node's with its bounds). The racer's
    /// own LP is not touched. Only a heuristic's [`run`](Heuristic::run) can solve.
    ///
    /// # Errors
    /// When the call cannot solve (not a heuristic's, or an einheit without the service), or the
    /// search refuses `changes`: a column or row out of range, a NaN side, a lower side above an
    /// upper one, or an objective without one finite value per column.
    pub fn solve_lp(&self, changes: &LpChanges) -> Result<LpSolve, Error> {
        export::solve_lp(self.raw, self.lp.n_cols, changes)
    }

    /// The depth of the node a heuristic's [`run`](Heuristic::run) is called at: 0 at the root,
    /// and for every other kind of call.
    #[must_use]
    pub fn node_depth(&self) -> u32 {
        export::node(self.raw).0
    }

    /// The bound changes `(col, lower, upper)` of the node a heuristic's [`run`](Heuristic::run)
    /// is called at, from the model's bounds, root first; a later entry for the same column wins.
    /// The list a brancher gets for that node. Empty at the root, and for every other kind of
    /// call.
    #[must_use]
    pub fn node_bounds(&self) -> Vec<(usize, f64, f64)> {
        export::node(self.raw).1
    }

    /// The search's native value for this call when `token` is the token of the binary that made
    /// it; einheit's own parts use it.
    #[doc(hidden)]
    #[must_use]
    pub fn native(&self, token: *const c_void) -> Option<*const c_void> {
        export::native(self.raw.native, token)
    }
}

/// What [`Ctx::solve_lp`] changes in the model's LP. Bounds and sides it does not name keep the
/// values of the LP the call's point came from.
#[derive(Debug, Clone, Default)]
pub struct LpChanges {
    /// Column bounds `(col, lower, upper)`; a later entry for the same column wins.
    pub bounds: Vec<(usize, f64, f64)>,
    /// Row sides `(row, lower, upper)`; an infinite side is absent.
    pub sides: Vec<(usize, f64, f64)>,
    /// A new objective, one entry per column in the model's sense; `None` keeps the model's.
    pub objective: Option<Vec<f64>>,
    /// At most this many simplex iterations; `None` for no limit of the plugin's own.
    pub max_iters: Option<u64>,
    /// At most this many seconds; `None` for no limit of the plugin's own. The solve never runs
    /// past the search's time limit.
    pub time_limit: Option<f64>,
}

/// How an LP solve of [`Ctx::solve_lp`] ended.
#[derive(Debug, Clone, PartialEq)]
pub enum LpOutcome {
    /// Solved to a proven optimum: the point over the model's columns, and its objective in the
    /// model's sense, the constant included.
    Optimal {
        /// The optimal point.
        x: Vec<f64>,
        /// Its objective.
        objective: f64,
    },
    /// Proven to have no feasible point.
    Infeasible,
    /// Feasible, and the objective is unbounded.
    Unbounded,
    /// Stopped at the iteration or time limit before a conclusion.
    Limit,
}

/// An LP solve of [`Ctx::solve_lp`]: how it ended and its simplex iterations.
#[derive(Debug, Clone, PartialEq)]
pub struct LpSolve {
    /// How it ended.
    pub outcome: LpOutcome,
    /// Simplex iterations it took.
    pub iters: u64,
}

/// Where a separator or a lazy-constraint check writes rows over the model's columns.
pub struct Rows<'a> {
    pub(crate) raw: &'a mut abi::EhRowSink,
}

impl Rows<'_> {
    /// Add `lower <= sum vals[k] * x[cols[k]] <= upper`; an infinite side is absent.
    ///
    /// # Errors
    /// When the search refuses the row: a column out of range or repeated, a coefficient or a
    /// finite side that is not finite, no finite side, or `lower > upper`.
    pub fn add(
        &mut self,
        cols: &[usize],
        vals: &[f64],
        lower: f64,
        upper: f64,
    ) -> Result<(), Error> {
        export::add_row(self.raw, cols, vals, lower, upper)
    }

    /// Add `sum vals[k] * x[cols[k]] <= rhs`.
    ///
    /// # Errors
    /// As [`add`](Self::add).
    pub fn at_most(&mut self, cols: &[usize], vals: &[f64], rhs: f64) -> Result<(), Error> {
        self.add(cols, vals, f64::NEG_INFINITY, rhs)
    }

    /// Add `sum vals[k] * x[cols[k]] >= rhs`.
    ///
    /// # Errors
    /// As [`add`](Self::add).
    pub fn at_least(&mut self, cols: &[usize], vals: &[f64], rhs: f64) -> Result<(), Error> {
        self.add(cols, vals, rhs, f64::INFINITY)
    }
}

/// A column's bounds at a node.
pub use abi::EhBound as Bound;

/// A node whose LP point a brancher decides on.
pub struct Node<'a> {
    /// The node's depth; the root is 0.
    pub depth: u32,
    /// The node LP's optimal point.
    pub x: &'a [f64],
    /// The node LP's objective in the model's sense.
    pub objective: f64,
    /// The node's bound changes from the model's bounds, root first; a later entry for the same
    /// column wins.
    pub bounds: &'a [Bound],
    /// A value within this distance of an integer counts as integral.
    pub int_tol: f64,
    pub(crate) native: crate::abi::EhNative,
}

impl Node<'_> {
    /// The search's native view of the node when `token` is the token of the binary that made it;
    /// einheit's own parts use it.
    #[doc(hidden)]
    #[must_use]
    pub fn native(&self, token: *const c_void) -> Option<*const c_void> {
        export::native(self.native, token)
    }
}

/// What a brancher decides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Branch {
    /// Leave the choice to einheit: the most fractional integer column.
    Default,
    /// Branch on `col` at `value`: `x[col] <= floor(value)` and `x[col] >= ceil(value)`.
    On {
        /// The integer column.
        col: usize,
        /// A value strictly inside the column's bounds at the node, not integral.
        value: f64,
    },
}

/// The direction of a branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dir {
    /// The child whose upper bound was lowered.
    Down,
    /// The child whose lower bound was raised.
    Up,
}

/// Decides how a node branches. One per racer, called from that racer's thread.
pub trait Brancher: Send + 'static {
    /// Decide how `node` branches.
    ///
    /// # Errors
    /// The search reports the error and branches as for [`Branch::Default`].
    fn branch(&mut self, ctx: &Ctx<'_>, node: &Node<'_>) -> Result<Branch, Error>;

    /// After a child LP solved: its parent branched `col` toward `dir` across a rounding distance
    /// `distance`, and the LP bound rose by `gain >= 0` in the minimization sense.
    fn observe(&mut self, _col: usize, _dir: Dir, _distance: f64, _gain: f64) {}

    /// A brancher for another racer, starting from this one's state. `None` (the default): each
    /// racer's brancher is created from the settings anew.
    fn fork(&self) -> Option<Box<dyn Brancher>> {
        None
    }
}

/// Proposes points through [`Ctx::offer_point`]. One per solve, called from every racer at once.
pub trait Heuristic: Send + Sync + 'static {
    /// Run from the LP point `x`: the root's, or a node's.
    ///
    /// # Errors
    /// The search reports the error and goes on.
    fn run(&self, ctx: &Ctx<'_>, x: &[f64]) -> Result<(), Error>;
}

/// Writes rows valid for every integer-feasible point that cut off an LP point. One per solve,
/// called from every racer at once.
pub trait Separator: Send + Sync + 'static {
    /// Separate the LP point `x`.
    ///
    /// # Errors
    /// The search reports the error and keeps the rows written before it.
    fn separate(&self, ctx: &Ctx<'_>, x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error>;
}

/// Constraints the model leaves out and the search needs for correctness. One per solve, called
/// from every racer at once.
pub trait LazyCheck: Send + Sync + 'static {
    /// Check the integer-feasible point `x`: write the rows it violates. Writing none accepts it.
    ///
    /// # Errors
    /// The search rejects `x` and leaves the node it came from without a proof.
    fn check(&self, ctx: &Ctx<'_>, x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error>;
}

/// When a heuristic runs at the root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtRoot {
    /// On the lead, after the root's cut loop and before the tree starts.
    Inline,
    /// On the heuristics queue's time, beside the racers, when the search has a queue.
    Defer,
    /// Not at the root.
    Never,
}

/// An item of data a heuristics job can carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JobItem {
    /// The LP point of the node the job was posted from.
    NodePoint,
    /// That node's optimal basis.
    NodeBasis,
    /// That node's local column bounds.
    NodeBounds,
    /// The incumbent's objective and point in the original model.
    Incumbent,
    /// The incumbent's point in the searched (presolved) model.
    SearchPoint,
    /// The incumbents the search point replaced, newest first.
    SolutionPool,
    /// The root LP's point.
    RootPoint,
    /// The job's work budget: the time left, or the root LP's iteration count as a bound.
    Budget,
    /// The objective cutoff a new point must beat.
    Cutoff,
}

impl JobItem {
    /// Every item, in the order of their bits.
    pub const ALL: [JobItem; 9] = [
        JobItem::NodePoint,
        JobItem::NodeBasis,
        JobItem::NodeBounds,
        JobItem::Incumbent,
        JobItem::SearchPoint,
        JobItem::SolutionPool,
        JobItem::RootPoint,
        JobItem::Budget,
        JobItem::Cutoff,
    ];

    /// The item's name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            JobItem::NodePoint => "node-point",
            JobItem::NodeBasis => "node-basis",
            JobItem::NodeBounds => "node-bounds",
            JobItem::Incumbent => "incumbent",
            JobItem::SearchPoint => "search-point",
            JobItem::SolutionPool => "solution-pool",
            JobItem::RootPoint => "root-point",
            JobItem::Budget => "budget",
            JobItem::Cutoff => "cutoff",
        }
    }

    /// The item's bit in a table's `pinned` and `live` masks (`EH_JOB_*`).
    #[must_use]
    pub fn bit(self) -> abi::EhJobItems {
        1 << (self as u32)
    }
}

/// When a heuristic reads an item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Carry {
    /// Copied into the job when it is posted: the heuristic sees the value of that moment.
    Pinned,
    /// Read from the search when the job runs: the heuristic sees the newest value.
    Live,
}

/// Whether a heuristic's cost is one the tree should wait for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeurKind {
    /// Posted to the heuristics queue when the search has one; run between nodes otherwise.
    Deferred,
    /// Run inline by the racer that calls it, which waits for it.
    Local,
}

/// What a heuristic declares about the data it reads: its kind, and each item with when it reads
/// it. Rule of thumb: pin what newer information would make worse, read live what it makes
/// better.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobData {
    /// Whether the search should wait for it.
    pub kind: HeurKind,
    /// The items it reads, each once.
    pub items: Vec<(JobItem, Carry)>,
}

impl JobData {
    /// A deferred heuristic that reads nothing yet.
    #[must_use]
    pub fn deferred() -> Self {
        Self {
            kind: HeurKind::Deferred,
            items: Vec::new(),
        }
    }

    /// A local heuristic that reads nothing yet.
    #[must_use]
    pub fn local() -> Self {
        Self {
            kind: HeurKind::Local,
            items: Vec::new(),
        }
    }

    /// Also read `item` as it was when the job was posted.
    #[must_use]
    pub fn pinned(self, item: JobItem) -> Self {
        self.with(item, Carry::Pinned)
    }

    /// Also read `item` as it is when the job runs.
    #[must_use]
    pub fn live(self, item: JobItem) -> Self {
        self.with(item, Carry::Live)
    }

    fn with(mut self, item: JobItem, carry: Carry) -> Self {
        self.items.retain(|(i, _)| *i != item);
        self.items.push((item, carry));
        self
    }

    /// The `pinned` and `live` masks of the heuristic table.
    #[must_use]
    pub fn masks(&self) -> (abi::EhJobItems, abi::EhJobItems) {
        self.items
            .iter()
            .fold((0, 0), |(p, l), &(item, carry)| match carry {
                Carry::Pinned => (p | item.bit(), l),
                Carry::Live => (p, l | item.bit()),
            })
    }

    /// The declaration a table's `kind`, `pinned` and `live` hold; `None` when a bit is unknown,
    /// an item is both pinned and live, or the kind is unknown.
    #[must_use]
    pub fn from_table(
        kind: abi::EhHeurKind,
        pinned: abi::EhJobItems,
        live: abi::EhJobItems,
    ) -> Option<Self> {
        let kind = match kind {
            abi::EH_HEUR_DEFERRED => HeurKind::Deferred,
            abi::EH_HEUR_LOCAL => HeurKind::Local,
            _ => return None,
        };
        if (pinned | live) & !abi::EH_JOB_ALL != 0 || pinned & live != 0 {
            return None;
        }
        let items = JobItem::ALL
            .iter()
            .filter_map(|&i| {
                if pinned & i.bit() != 0 {
                    Some((i, Carry::Pinned))
                } else if live & i.bit() != 0 {
                    Some((i, Carry::Live))
                } else {
                    None
                }
            })
            .collect();
        Some(Self { kind, items })
    }
}

/// The four kinds of einheit-mip's search, as items of a [`Plugin`]. Each `create` builds the item
/// from its settings each time a run selects it; a setting added after the item belongs to it.
pub trait MipItems: Sized {
    /// Add a branching rule named `name`.
    #[must_use]
    fn mip_brancher<B: Brancher>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<B, Error> + Send + Sync + 'static,
    ) -> Self;

    /// Add a primal heuristic named `name`, run at the root as `at_root` says and at every
    /// `node_every`-th node each racer solves (0 for never). It declares no job data: it is
    /// deferred when `at_root` is [`AtRoot::Defer`] and local otherwise.
    #[must_use]
    fn mip_heuristic<H: Heuristic>(
        self,
        name: &str,
        at_root: AtRoot,
        node_every: u64,
        create: impl Fn(&Config) -> Result<H, Error> + Send + Sync + 'static,
    ) -> Self;

    /// [`MipItems::mip_heuristic`] with the heuristic's kind and the job data it reads.
    #[must_use]
    fn mip_heuristic_with<H: Heuristic>(
        self,
        name: &str,
        at_root: AtRoot,
        node_every: u64,
        data: JobData,
        create: impl Fn(&Config) -> Result<H, Error> + Send + Sync + 'static,
    ) -> Self;

    /// Add a cut separator named `name`, called in every round of the root's cut loop and at
    /// every `node_every`-th node each racer solves (0 for the root only).
    #[must_use]
    fn mip_separator<S: Separator>(
        self,
        name: &str,
        node_every: u64,
        create: impl Fn(&Config) -> Result<S, Error> + Send + Sync + 'static,
    ) -> Self;

    /// Add a lazy-constraint check named `name`.
    #[must_use]
    fn mip_lazy<L: LazyCheck>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<L, Error> + Send + Sync + 'static,
    ) -> Self;
}

impl MipItems for Plugin {
    fn mip_brancher<B: Brancher>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<B, Error> + Send + Sync + 'static,
    ) -> Self {
        export::brancher(
            self,
            name,
            Box::new(move |c| create(c).map(|b| Box::new(b) as _)),
        )
    }

    fn mip_heuristic<H: Heuristic>(
        self,
        name: &str,
        at_root: AtRoot,
        node_every: u64,
        create: impl Fn(&Config) -> Result<H, Error> + Send + Sync + 'static,
    ) -> Self {
        let data = if at_root == AtRoot::Defer {
            JobData::deferred()
        } else {
            JobData::local()
        };
        self.mip_heuristic_with(name, at_root, node_every, data, create)
    }

    fn mip_heuristic_with<H: Heuristic>(
        self,
        name: &str,
        at_root: AtRoot,
        node_every: u64,
        data: JobData,
        create: impl Fn(&Config) -> Result<H, Error> + Send + Sync + 'static,
    ) -> Self {
        export::heuristic(
            self,
            name,
            at_root,
            node_every,
            &data,
            Box::new(move |c| create(c).map(|h| Box::new(h) as _)),
        )
    }

    fn mip_separator<S: Separator>(
        self,
        name: &str,
        node_every: u64,
        create: impl Fn(&Config) -> Result<S, Error> + Send + Sync + 'static,
    ) -> Self {
        export::separator(
            self,
            name,
            node_every,
            Box::new(move |c| create(c).map(|s| Box::new(s) as _)),
        )
    }

    fn mip_lazy<L: LazyCheck>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<L, Error> + Send + Sync + 'static,
    ) -> Self {
        export::lazy(
            self,
            name,
            Box::new(move |c| create(c).map(|l| Box::new(l) as _)),
        )
    }
}

type Factory<T> = Box<dyn Fn(&Config) -> Result<Box<T>, Error> + Send + Sync>;
