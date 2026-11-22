//! **The search's components, selected by name**: branching rules, primal heuristics, cut
//! separators and lazy-constraint checks, all items of the plugin registry.
//!
//! Each is an item of one of the four kinds the plugin ABI (`einheit_plugin_sdk::mip`) defines, and
//! the search calls every one through its kind's C function table, the search's own included:
//! [`registry`] holds the built-in branching rules (`most-fractional`, `pseudocost`,
//! `reliability`) and the built-in separators (`cmir`, `aggregation`, `gmi`, `indicator`,
//! `clique`, `zero-half`) beside any plugin a caller adds. A built-in exchanges the search's own
//! values with it through the native token instead of the C views, so it runs as it would called
//! directly.
//!
//! A caller resolves a name to a handle — [`brancher`], [`heuristic`], [`separator`], [`lazy`] —
//! and puts it in [`Options`](crate::mip::Options). A heuristic, separator or check handle holds the
//! item's state, created with its settings. A [`BranchingRule`] holds the item and its settings
//! only: every solve creates the rule anew, and each racer gets its own copy.
//!
//! A plugin need not be a library: a program adds one it builds in code with
//! [`Registry::add_plugin`], and selects its items by name like any other.
//!
//! What the search guarantees whatever a plugin returns (ADR 0152 §5, plugins are shared
//! libraries loaded through a C ABI): a point is verified on the model and against every
//! lazy-constraint check before it may become the incumbent; a row is
//! checked structurally before it enters, and refused when a verified point violates it; a
//! separator's row that a verified point violates once it is in the search withdraws the claim of
//! a proof; and the solution names every plugin whose rows or points it used.

mod abi;
mod builtin;

use std::sync::Arc;

use crate::lp::Model;
use crate::plugin::{ForeignItem, Registry, RegistryError};

use crate::mip::brancher::{BranchDir, Brancher, Branching, MostFractional, NodeView};
use crate::mip::cuts::root::Round;
use crate::mip::cuts::{Cut, Family};

pub use abi::TableBrancher;
/// The four kinds' names in the registry, as [`Kind::Other`](crate::plugin::Kind::Other) takes
/// them: what a caller lists or resolves the search's components by.
pub use einheit_plugin_sdk::mip::abi::{
    EH_KIND_MIP_BRANCHER, EH_KIND_MIP_HEURISTIC, EH_KIND_MIP_LAZY, EH_KIND_MIP_SEPARATOR,
};

/// Where a primal heuristic runs at the root ([`Options::heuristic_queue`](crate::mip::Options::heuristic_queue)).
/// Without the heuristics queue every heuristic that runs at the root runs inline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// On the lead, after the root's cut loop and before the racers search: a heuristic cheap
    /// enough that the search should not start without its point.
    Inline,
    /// On the heuristics queue's time ([`HeurTime`]), from the root's point, while the racers
    /// search: a heuristic whose cost the search should not wait for.
    Defer,
    /// Not at the root: only at nodes.
    Never,
}

/// Where the heuristics queue's work gets its time
/// ([`Options::heuristic_queue_time`](crate::mip::Options::heuristic_queue_time)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HeurTime {
    /// A worker on a thread of its own, taken from the racers: the search races on one racer
    /// fewer, and the worker runs every point it takes as soon as it is posted. The default
    /// (ADR 0194, the heuristics queue runs on a worker thread by default).
    #[default]
    Thread,
    /// The racers' idle time: every racer searches, and one that waits for a node no other
    /// racer can spare runs the queued point instead, one point at a time. The root's point is
    /// run by the first racer that waits, whatever the tree holds.
    Idle,
}

/// The registry holding einheit's own parts, LP and MIP alike: [`Registry::builtin`] with
/// The MIP search's branching rules and separators added under the plugin `einheit`, named without a
/// plugin. Add plugins to it with [`Registry::load`] or [`Registry::add`].
#[must_use]
pub fn registry() -> Registry {
    let mut registry = Registry::builtin();
    registry
        .extend_builtin(builtin::entry())
        .expect("the MIP search's own parts register cleanly");
    registry
}

/// The branching rule `name` in `registry`, with the registry's settings for it. The rule is
/// created once here, so a rule that cannot be created is refused now rather than at the solve.
pub fn brancher(registry: &Registry, name: &str) -> Result<BranchingRule, RegistryError> {
    let item = registry.foreign(einheit_plugin_sdk::mip::abi::EH_KIND_MIP_BRANCHER, name)?;
    TableBrancher::new(item.clone())?;
    Ok(BranchingRule(item))
}

/// A branching rule chosen by name, for [`Options::brancher`](crate::mip::Options::brancher): an item
/// of the registry and the settings it is created with. A rule keeps what it learns during a
/// search, so a solve does not share it: every solve creates the rule from this handle, and each
/// racer gets its own copy.
///
/// [`brancher`] resolves one from a registry, any plugin's included; [`builtin`](Self::builtin)
/// names one of einheit's own.
#[derive(Clone)]
pub struct BranchingRule(ForeignItem);

impl BranchingRule {
    /// einheit's own rule `name` — `most-fractional`, `pseudocost` or `reliability` — with
    /// `settings` as `(key, value)` pairs, the values as a settings file writes them:
    /// `BranchingRule::builtin("pseudocost", &[("table", "racer")])`. An unknown rule or setting is
    /// refused, naming it.
    ///
    /// # Errors
    /// When `name` is not one of einheit's rules, or a setting is not one it declares or does not
    /// parse.
    pub fn builtin(name: &str, settings: &[(&str, &str)]) -> Result<Self, String> {
        let mut registry = registry();
        if !settings.is_empty() {
            registry.configure_text(name, settings.iter().copied())?;
        }
        brancher(&registry, name).map_err(|e| e.to_string())
    }

    /// `most-fractional`: branch on the integer column whose value is furthest from an integer. The
    /// stateless baseline.
    ///
    /// # Panics
    /// Only when einheit's own registry does not hold the rule, a defect of the build.
    // `most-fractional`: branch on the integer column whose value is furthest from an integer.
    // The stateless baseline, and the oracle arm of a lever gate.
    #[must_use]
    pub fn most_fractional() -> Self {
        Self::builtin("most-fractional", &[]).expect("einheit's own most-fractional rule resolves")
    }

    /// The rule's qualified name.
    #[must_use]
    pub fn name(&self) -> &str {
        self.0.name()
    }

    /// A new rule from this handle, with nothing learned.
    pub(crate) fn create(&self) -> Result<TableBrancher, RegistryError> {
        TableBrancher::new(self.0.clone())
    }
}

impl std::fmt::Debug for BranchingRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("BranchingRule").field(&self.name()).finish()
    }
}

/// The primal heuristic `name` in `registry`, created with the registry's settings for it.
pub fn heuristic(registry: &Registry, name: &str) -> Result<Heuristic, RegistryError> {
    abi::TableHeuristic::new(
        registry.foreign(einheit_plugin_sdk::mip::abi::EH_KIND_MIP_HEURISTIC, name)?,
    )
    .map(|h| Heuristic(Arc::new(h)))
}

/// The cut separator `name` in `registry`, created with the registry's settings for it.
pub fn separator(registry: &Registry, name: &str) -> Result<Separator, RegistryError> {
    abi::TableSeparator::new(
        registry.foreign(einheit_plugin_sdk::mip::abi::EH_KIND_MIP_SEPARATOR, name)?,
    )
    .map(|s| Separator(Arc::new(s)))
}

/// The lazy-constraint check `name` in `registry`, created with the registry's settings for it.
pub fn lazy(registry: &Registry, name: &str) -> Result<Lazy, RegistryError> {
    abi::TableLazy::new(registry.foreign(einheit_plugin_sdk::mip::abi::EH_KIND_MIP_LAZY, name)?)
        .map(|l| Lazy(Arc::new(l)))
}

/// One of einheit's own separators, for the cut loop's family `family`: the registered item,
/// created once per process (einheit's separators keep no state).
pub(crate) fn builtin_separator(family: Family) -> Separator {
    use std::sync::OnceLock;
    static ALL: OnceLock<Vec<(Family, Separator)>> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        let registry = registry();
        builtin::SEPARATORS
            .iter()
            .map(|&(name, family)| {
                let s = separator(&registry, name).expect("einheit's own separators create");
                (family, s)
            })
            .collect()
    });
    all.iter()
        .find(|(f, _)| *f == family)
        .map(|(_, s)| s.clone())
        .expect("every family of einheit's own has a separator")
}

/// A primal heuristic the search runs: at the root as its [`Placement`] says, and at every
/// [`node_every`](Self::node_every)-th node a racer solves.
#[derive(Clone)]
pub struct Heuristic(Arc<abi::TableHeuristic>);

impl Heuristic {
    /// Its qualified name.
    #[must_use]
    pub fn name(&self) -> &str {
        self.0.item.name()
    }

    /// Where it runs at the root.
    #[must_use]
    pub fn placement(&self) -> Placement {
        self.0.placement()
    }

    /// Its kind and the job data it reads, as it declared them.
    #[must_use]
    pub fn job_data(&self) -> einheit_plugin_sdk::mip::JobData {
        self.0.job_data()
    }

    /// It also runs at every this-many-th node a racer solves; 0 for never.
    #[must_use]
    pub fn node_every(&self) -> u64 {
        self.0.table.node_every
    }

    pub(crate) fn run(&self, call: &mut Call<'_>, x: &[f64]) -> Result<(), String> {
        self.0.run(call, x)
    }

    /// The plugin to name when one of its points becomes the incumbent: `None` for einheit's own.
    pub(crate) fn credit(&self) -> Option<String> {
        credit(&self.0.item)
    }
}

impl std::fmt::Debug for Heuristic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A cut separator the search calls in every round of the root's cut loop, and at every
/// [`node_every`](Self::node_every)-th node a racer solves.
#[derive(Clone)]
pub struct Separator(Arc<abi::TableSeparator>);

impl Separator {
    /// Its qualified name.
    #[must_use]
    pub fn name(&self) -> &str {
        self.0.item.name()
    }

    /// It also separates at every this-many-th node a racer solves; 0 for the root only.
    #[must_use]
    pub fn node_every(&self) -> u64 {
        self.0.table.node_every
    }

    /// The cut loop's family of its cuts when it is one of einheit's own separators; `None` for
    /// a plugin's.
    #[must_use]
    pub fn family(&self) -> Option<Family> {
        self.0.family
    }

    /// Separate `x`, adding rows to `out`; `round` hands einheit's own separators the cut loop's
    /// state.
    pub(crate) fn separate(
        &self,
        call: &mut Call<'_>,
        x: &[f64],
        out: &mut Vec<Cut>,
        round: Option<&mut Round<'_>>,
    ) -> Result<(), String> {
        self.0.separate(call, x, out, round)
    }

    pub(crate) fn credit(&self) -> Option<String> {
        credit(&self.0.item)
    }
}

impl std::fmt::Debug for Separator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A lazy-constraint check the search calls at every point it would install as its incumbent.
#[derive(Clone)]
pub struct Lazy(Arc<abi::TableLazy>);

impl Lazy {
    /// Its qualified name.
    #[must_use]
    pub fn name(&self) -> &str {
        self.0.item.name()
    }

    /// Check `x`, adding the rows it violates to `out`.
    pub(crate) fn check(
        &self,
        call: &mut Call<'_>,
        x: &[f64],
        out: &mut Vec<Cut>,
    ) -> Result<(), String> {
        self.0.check(call, x, out)
    }

    pub(crate) fn credit(&self) -> Option<String> {
        credit(&self.0.item)
    }
}

impl std::fmt::Debug for Lazy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// `name@version` of the item's plugin, `<plugin>.<item>` qualified, or `None` for einheit's own.
fn credit(item: &crate::plugin::ForeignItem) -> Option<String> {
    (!item.builtin()).then(|| format!("{}@{}", item.name(), item.plugin().version))
}

/// What one call of a component sees of the search besides its own arguments, and where the
/// points it offers go.
pub(crate) struct Call<'c> {
    /// The model the search runs on.
    pub(crate) lp: &'c Model,
    /// The incumbent over the model's columns and its objective, model sense.
    pub(crate) incumbent: Option<(&'c [f64], f64)>,
    /// Seconds left; `None` without a time limit.
    pub(crate) remaining: Option<f64>,
    /// The racer making the call.
    pub(crate) racer: usize,
    /// Nodes solved so far.
    pub(crate) nodes: u64,
    /// Points offered during the call, checked and offered by the search after it.
    pub(crate) points: &'c mut Vec<Vec<f64>>,
    /// The LP a heuristic's call may solve variants of; `None` for every other call.
    pub(crate) lp_service: Option<LpService<'c>>,
    /// The simplex iterations of the LPs the call solved through the service.
    pub(crate) lp_iters: u64,
    /// The depth of the node a heuristic's call is made at; 0 at the root and for other calls.
    pub(crate) node_depth: u32,
    /// The bound changes of that node from the model's bounds, root first; empty at the root and
    /// for other calls.
    pub(crate) node_bounds: &'c [(usize, f64, f64)],
}

/// What a heuristic's [`EhMipCtx::solve_lp`](einheit_plugin_sdk::mip::abi::EhMipCtx::solve_lp) solves from:
/// the basis of the LP that produced the call's point, the bounds that LP had beyond the model's
/// (a node's), and the LP options of the racer.
#[derive(Clone, Copy)]
pub(crate) struct LpService<'c> {
    /// The basis statement of the LP that produced the point, structurals then logicals.
    pub(crate) basis: &'c [crate::lp::solution::BasisStatus],
    /// Absolute bounds `(col, lower, upper)` that LP had over the model's; empty at the root.
    pub(crate) bounds: &'c [(usize, f64, f64)],
    /// The racer's LP options; the call's limits are applied on a copy.
    pub(crate) opts: &'c crate::lp::Options,
}

/// The branching strategy for a search whose rule comes from the registry: [`Brancher`] over the
/// table's calls.
impl Brancher for TableBrancher {
    fn select(&mut self, lp: &Model, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        MostFractional.select(lp, x, int_tol)
    }

    fn observe(&mut self, col: usize, dir: BranchDir, frac_dist: f64, degradation: f64) {
        self.observe_raw(col, dir, frac_dist, degradation);
    }

    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        self.fork_raw()
            .map(|b| Box::new(b) as Box<dyn Brancher + Send>)
    }

    fn fresh(&self) -> Option<Box<dyn Brancher + Send>> {
        TableBrancher::new(self.item.clone())
            .ok()
            .map(|b| Box::new(b) as Box<dyn Brancher + Send>)
    }

    fn branch(&mut self, node: &mut NodeView<'_>) -> Branching {
        self.branch_raw(node)
    }

    fn budget_skips(&self) -> u64 {
        self.budget_skips
    }

    fn credit(&self) -> Option<String> {
        credit(&self.item)
    }
}

/// A boxed brancher is a brancher: one indirect call per branching decision, which is once per
/// node — small beside the node's LP solve.
impl Brancher for Box<dyn Brancher + Send> {
    fn select(&mut self, lp: &Model, x: &[f64], int_tol: f64) -> Option<(usize, f64)> {
        (**self).select(lp, x, int_tol)
    }

    fn observe(&mut self, col: usize, dir: BranchDir, frac_dist: f64, degradation: f64) {
        (**self).observe(col, dir, frac_dist, degradation);
    }

    fn fork(&self) -> Option<Box<dyn Brancher + Send>> {
        (**self).fork()
    }

    fn fresh(&self) -> Option<Box<dyn Brancher + Send>> {
        (**self).fresh()
    }

    fn branch(&mut self, node: &mut NodeView<'_>) -> Branching {
        (**self).branch(node)
    }

    fn budget_skips(&self) -> u64 {
        (**self).budget_skips()
    }

    fn credit(&self) -> Option<String> {
        (**self).credit()
    }
}
