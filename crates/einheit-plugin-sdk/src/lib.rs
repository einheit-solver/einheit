//! **Write an Einheit plugin in Rust.** A plugin is a shared library that Einheit loads; this
//! crate turns ordinary Rust types into the C ABI Einheit reads ([`abi`]), so a plugin author writes
//! no `unsafe` code. The MILP kinds are in [`mip`] and einheit_form's algorithms in [`form`].
//!
//! A plugin has a name, a version, and its items. An item is one of:
//!
//! - an [`LpBackend`], which solves a whole LP;
//! - a [`DualPricer`], which chooses the leaving row inside the built-in dual simplex;
//! - a [`PrimalPricer`], which chooses the entering variable inside the built-in primal simplex;
//! - a [`RatioTest`], which chooses the leaving row inside the built-in primal simplex;
//! - an [`Observer`], which watches solves;
//! - a [`Controller`], which may stop a solve.
//!
//! Each item may declare settings, which a run sets under the item's place in the configuration
//! tree. Build the plugin with [`Plugin`] and export it with [`export_plugin!`]; set the crate type
//! to `cdylib` in `Cargo.toml`:
//!
//! ```
//! use einheit_plugin_sdk::{Config, Control, Controller, Error, Plugin, Progress, Setting};
//!
//! /// Stops a solve after a number of iterations.
//! struct IterationBudget(u64);
//!
//! impl Controller for IterationBudget {
//!     fn poll(&self, progress: &Progress) -> Control {
//!         if progress.iterations >= self.0 { Control::Stop } else { Control::Continue }
//!     }
//! }
//!
//! fn plugin() -> Plugin {
//!     Plugin::new("budget", env!("CARGO_PKG_VERSION"))
//!         .controller("iterations", |config: &Config| {
//!             let max = config.int("max_iterations").ok_or("max_iterations is missing")?;
//!             let max = u64::try_from(max).map_err(|_| "max_iterations must be at least 0")?;
//!             Ok(IterationBudget(max))
//!         })
//!         // A setting belongs to the item added before it.
//!         .setting(Setting::int("max_iterations", 10_000, "Stop after this many iterations."))
//! }
//!
//! einheit_plugin_sdk::export_plugin!(plugin);
//! ```
//!
//! Einheit then selects the controller as `budget.iterations` (`controllers.use`), and a run sets
//! its setting as `controllers.budget.iterations.max_iterations`.

#![warn(missing_docs)]

pub mod abi;
#[cfg(feature = "discover")]
pub mod discover;
mod export;
pub mod form;
pub mod mip;
mod settings;
mod views;

pub use export::{SolutionOut, SolveCtx, ffi};
pub use settings::{Config, Kind as SettingKind, Setting, Value};
pub use views::{
    ColType, Control, LpView, Phase, Progress, ProgressEvent, SearchEvent, Sense, SolutionView,
    SolveInfo, Status, StopReason,
};

/// Items macros expand to. Not part of the API.
#[doc(hidden)]
pub mod __private {
    pub use crate::export::{Descriptor, descriptor, leak};
    pub use inventory;
}

/// The library entry every plugin library exports. It returns the plugin [`export_plugin!`]
/// registered in the library, or null when the library registers none or several.
#[doc(hidden)]
pub use export::einheit_plugin_entry;

/// A plugin crate linked into this program, registered by [`export_plugin!`].
#[doc(hidden)]
pub struct Linked(pub fn() -> Entry);

inventory::collect!(Linked);

/// The plugins of every plugin crate linked into this program: each crate that exports its plugin
/// with [`export_plugin!`] and is a dependency the program's code names. A dependency the code never
/// names is not linked; `use my_plugin as _;` names one. The order is unspecified.
#[must_use]
pub fn linked() -> Vec<Entry> {
    inventory::iter::<Linked>
        .into_iter()
        .map(|linked| (linked.0)())
        .collect()
}

/// Why an item could not be created or a solve failed. Einheit shows the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    /// An error with `message`.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// The message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self(message.to_owned())
    }
}

/// Watches solves. Every event has a default that does nothing. Einheit may call an observer from
/// several threads at once, so state it keeps sits behind a lock or an atomic.
pub trait Observer: Send + Sync + 'static {
    /// A solve started.
    fn on_solve_start(&self, _info: &SolveInfo<'_>) {}
    /// A progress report: at each refactorization and at each phase end of a simplex solve.
    fn on_progress(&self, _progress: &Progress) {}
    /// A solve ended.
    fn on_solve_end(&self, _solution: &SolutionView<'_>) {}
    /// A search finished its root.
    fn on_root(&self, _event: &SearchEvent) {}
    /// A search found a better solution.
    fn on_incumbent(&self, _event: &SearchEvent) {}
    /// A search's periodic report.
    fn on_nodes(&self, _event: &SearchEvent) {}
    /// A search ended.
    fn on_search_end(&self, _event: &SearchEvent) {}
}

/// May stop a solve. A controller can only stop: the solve then reports that it was stopped, and
/// by which controller. Like an observer, it may be called from several threads at once.
pub trait Controller: Send + Sync + 'static {
    /// Asked at each progress report of an LP solve.
    fn poll(&self, _progress: &Progress) -> Control {
        Control::Continue
    }
    /// Asked at each periodic report of a search.
    fn poll_search(&self, _event: &SearchEvent) -> Control {
        Control::Continue
    }
}

/// Solves a whole LP. Einheit creates one per solve and calls it from one thread at a time.
pub trait LpBackend: Send + 'static {
    /// Solve `lp` and write the solution to `out`: at least its status. Report progress through
    /// `ctx` to let the run's observers watch and its controllers stop the solve.
    fn solve(
        &mut self,
        lp: &LpView<'_>,
        ctx: &SolveCtx<'_>,
        out: &mut SolutionOut<'_>,
    ) -> Result<(), Error>;
}

/// What a [`DualPricer`] asks the dual simplex to compute at each pivot. Default: nothing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PricerRequests {
    /// `τ = B⁻¹ρ`, the FTRAN of the leaving row's BTRAN image `ρ = B⁻ᵀe_r`: what the
    /// steepest-edge update needs. One extra FTRAN per pivot.
    pub tau: bool,
}

/// One dual pivot, as a [`DualPricer`]'s [`update`](DualPricer::update) sees it. Every vector is
/// indexed by basis row and taken before the pivot.
#[derive(Debug, Clone, Copy)]
pub struct DualPivot<'a> {
    /// The leaving row `r`.
    pub row: usize,
    /// The entering column `α = B⁻¹a_q`; the pivot element is `column[row]`.
    pub column: &'a [f64],
    /// `‖ρ‖² = ‖B⁻ᵀe_r‖²`, exact.
    pub rho_norm2: f64,
    /// `τ = B⁻¹ρ`, when the pricer requested it and no refactorization intervened.
    pub tau: Option<&'a [f64]>,
}

/// The built-in dual simplex's leaving-row rule. Einheit creates one per solve and calls it from
/// one thread at a time: [`start`](Self::start) once (or [`resume`](Self::resume) on a warm-start
/// handle's re-solve), then [`choose_leaving`](Self::choose_leaving) for each leaving row and
/// [`update`](Self::update) after each pivot, with [`phase_start`](Self::phase_start) and
/// [`refactorized`](Self::refactorized) at those events. Einheit keeps the solve
/// correct whatever the pricer picks: a row that may not leave, or `None` while one may, is
/// replaced by the row with the largest infeasibility.
pub trait DualPricer: Send + 'static {
    /// What the pricer needs computed at each pivot. Asked once, after creation.
    fn requests(&self) -> PricerRequests {
        PricerRequests::default()
    }
    /// A solve over `rows` basis rows starts from a basis the pricer has not seen.
    fn start(&mut self, _rows: usize) {}
    /// A warm re-solve on a persistent warm-start handle continues with this pricer, left by the
    /// previous solve. `same_basis`: it enters on the basis that solve left on, so weights kept
    /// for that basis are current. Default: [`start`](Self::start).
    fn resume(&mut self, rows: usize, _same_basis: bool) {
        self.start(rows);
    }
    /// A dual phase starts: [`Phase::DualPhase1`] or [`Phase::DualPhase2`].
    fn phase_start(&mut self, _phase: Phase) {}
    /// The basis was refactorized from scratch: the same basis, a fresh factorization.
    fn refactorized(&mut self) {}
    /// The leaving row: an index whose `infeasibility` is positive, or `None` when there is none.
    /// `infeasibility[i]` is the primal infeasibility past tolerance of the basic variable of row
    /// `i`, and `0.0` for a row that may not leave.
    fn choose_leaving(&mut self, infeasibility: &[f64]) -> Option<usize>;
    /// The pivot on the chosen row has been taken.
    fn update(&mut self, _pivot: &DualPivot<'_>) {}
}

/// What a [`PrimalPricer`] asks the primal simplex to compute at each pivot. Default: nothing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrimalRequests {
    /// The pivot row `ρᵀa_j` of every variable `j`, `ρ = B⁻ᵀe_r` for the leaving row `r`: what
    /// a reference-weight update such as Devex needs. One extra BTRAN per pivot.
    pub pivot_row: bool,
}

/// One primal pivot, as a [`PrimalPricer`]'s [`update`](PrimalPricer::update) sees it.
#[derive(Debug, Clone, Copy)]
pub struct PrimalPivot<'a> {
    /// The variable that entered.
    pub entering: usize,
    /// The variable that left the basis, or `None` when the entering variable moved to its other
    /// bound and the basis did not change.
    pub leaving: Option<usize>,
    /// The pivot element, the entering column's entry in the leaving row.
    pub pivot: f64,
    /// The pivot row for every variable, when the pricer requested it.
    pub pivot_row: Option<&'a [f64]>,
}

/// The built-in primal simplex's entering-variable rule. Einheit creates one per solve and calls
/// it from one thread at a time: [`start`](Self::start) once, then
/// [`choose_entering`](Self::choose_entering) for each entering variable and
/// [`update`](Self::update) after each pivot. Einheit keeps the solve correct whatever the pricer
/// picks: a variable that may not enter, or `None` while one may, is replaced by the variable with
/// the largest reduced cost, and after many degenerate pivots the primal simplex takes the first
/// variable that may enter without asking.
pub trait PrimalPricer: Send + 'static {
    /// What the pricer needs computed at each pivot. Asked once, after creation.
    fn requests(&self) -> PrimalRequests {
        PrimalRequests::default()
    }
    /// A solve over `vars` variables starts: the model's columns, then one logical per row.
    fn start(&mut self, _vars: usize) {}
    /// The entering variable: an index whose `reduced_cost` is nonzero, or `None` when there is
    /// none. `reduced_cost[k]` is variable `k`'s reduced cost when moving it improves the
    /// objective, and `0.0` for a variable that may not enter. A negative entry enters by
    /// increasing, a positive one by decreasing.
    fn choose_entering(&mut self, reduced_cost: &[f64]) -> Option<usize>;
    /// The pivot has been taken.
    fn update(&mut self, _pivot: &PrimalPivot<'_>) {}
}

/// The entering move a [`RatioTest`] chooses the leaving row for. For basis row `i`, as the
/// entering variable moves by `t` in direction `dir`, the basic variable of row `i` moves by
/// `−dir·column[i]·t`.
#[derive(Debug, Clone, Copy)]
pub struct RatioView<'a> {
    /// The entering column `B⁻¹a_q`, one entry per basis row.
    pub column: &'a [f64],
    /// The value of each row's basic variable.
    pub basic_value: &'a [f64],
    /// The lower bound of each row's basic variable (`-inf` allowed).
    pub basic_lower: &'a [f64],
    /// The upper bound of each row's basic variable (`+inf` allowed).
    pub basic_upper: &'a [f64],
    /// `+1.0` when the entering variable increases, `−1.0` when it decreases.
    pub dir: f64,
    /// The step at which the entering variable reaches its own other bound (`+inf` when there is
    /// none).
    pub entering_flip: f64,
    /// The primal feasibility tolerance: a row whose `|column[i]|` is at most this does not block.
    pub feas_tol: f64,
}

/// A [`RatioTest`]'s choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RatioChoice {
    /// The basic variable of this row leaves, at the bound it moves toward.
    Row(usize),
    /// The entering variable reaches its own other bound first; no row leaves.
    Flip,
    /// Nothing bounds the step: the model is unbounded along this edge.
    Unbounded,
}

/// The built-in primal simplex's leaving-row rule. Einheit creates one per solve and calls it from
/// one thread at a time: [`choose`](Self::choose) for each entering move,
/// [`on_step`](Self::on_step) after each pivot that changed the basis, and [`reset`](Self::reset)
/// as a phase starts and after each refactorization. The ratio test chooses the row and einheit
/// takes the step to that row's bound. Einheit accepts the choice only when no basic variable then
/// passes its bound by more than the feasibility tolerance, and otherwise takes the Harris two-pass
/// test's.
pub trait RatioTest: Send + 'static {
    /// The leaving row for the move `view` describes.
    fn choose(&mut self, view: &RatioView<'_>) -> RatioChoice;
    /// A phase starts or the basis was refactorized.
    fn reset(&mut self) {}
    /// A pivot that changed the basis was taken.
    fn on_step(&mut self) {}
}

type ObserverFactory = Box<dyn Fn(&Config) -> Result<Box<dyn Observer>, Error> + Send + Sync>;
type ControllerFactory = Box<dyn Fn(&Config) -> Result<Box<dyn Controller>, Error> + Send + Sync>;
type BackendFactory = Box<dyn Fn(&Config) -> Result<Box<dyn LpBackend>, Error> + Send + Sync>;
type PricerFactory = Box<dyn Fn(&Config) -> Result<Box<dyn DualPricer>, Error> + Send + Sync>;
type PrimalPricerFactory =
    Box<dyn Fn(&Config) -> Result<Box<dyn PrimalPricer>, Error> + Send + Sync>;
type RatioTestFactory = Box<dyn Fn(&Config) -> Result<Box<dyn RatioTest>, Error> + Send + Sync>;

/// What one item of a [`Plugin`] is.
pub(crate) enum ItemKind {
    Observer(ObserverFactory),
    Controller(ControllerFactory),
    LpBackend {
        reads: Vec<String>,
        factory: BackendFactory,
    },
    /// An item of a kind another crate defines: its function table and data, as that crate made
    /// them ([`Plugin::foreign_item`]).
    Foreign {
        kind: String,
        parts: export::ForeignParts,
    },
    DualPricer(PricerFactory),
    PrimalPricer(PrimalPricerFactory),
    RatioTest(RatioTestFactory),
}

/// One item of a [`Plugin`]: its name, its settings and what it is.
pub(crate) struct Item {
    pub(crate) name: String,
    pub(crate) settings: Vec<Setting>,
    pub(crate) kind: ItemKind,
}

/// A plugin: its name, its version and its items, each with the settings it declares. Every item
/// is selected by its qualified name, `<plugin>.<item>`.
pub struct Plugin {
    pub(crate) name: String,
    pub(crate) version: String,
    pub(crate) items: Vec<Item>,
}

impl std::fmt::Debug for Plugin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let items: Vec<(&str, &[Setting])> = self
            .items
            .iter()
            .map(|i| (i.name.as_str(), i.settings.as_slice()))
            .collect();
        f.debug_struct("Plugin")
            .field("name", &self.name)
            .field("version", &self.version)
            .field("items", &items)
            .finish()
    }
}

impl Plugin {
    /// A plugin named `name` at `version`, usually `env!("CARGO_PKG_VERSION")`. The name is
    /// lower-case ASCII letters, digits, `-` and `_`, starting with a letter; Einheit refuses a
    /// plugin whose name or item names break that rule.
    #[must_use]
    pub fn new(name: &str, version: &str) -> Self {
        Self {
            name: name.to_owned(),
            version: version.to_owned(),
            items: Vec::new(),
        }
    }

    /// Declare a setting of the item added just before this call. The item is created with its
    /// settings.
    ///
    /// # Panics
    /// When no item has been added yet: a setting always belongs to an item.
    #[must_use]
    pub fn setting(mut self, setting: Setting) -> Self {
        self.items
            .last_mut()
            .expect("Plugin::setting follows the item the setting belongs to")
            .settings
            .push(setting);
        self
    }

    fn push(mut self, name: &str, kind: ItemKind) -> Self {
        self.items.push(Item {
            name: name.to_owned(),
            settings: Vec::new(),
            kind,
        });
        self
    }

    /// Add an observer named `name`; `create` builds one from its settings each time a run
    /// selects it.
    #[must_use]
    pub fn observer<O: Observer>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<O, Error> + Send + Sync + 'static,
    ) -> Self {
        self.push(
            name,
            ItemKind::Observer(Box::new(move |c| {
                create(c).map(|o| Box::new(o) as Box<dyn Observer>)
            })),
        )
    }

    /// Add a controller named `name`; `create` builds one from its settings each time a run
    /// selects it.
    #[must_use]
    pub fn controller<C: Controller>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<C, Error> + Send + Sync + 'static,
    ) -> Self {
        self.push(
            name,
            ItemKind::Controller(Box::new(move |c| {
                create(c).map(|o| Box::new(o) as Box<dyn Controller>)
            })),
        )
    }

    /// Add a dual pricer named `name`; `create` builds one from its settings for each solve. A
    /// run selects it as `lp.simplex.method.dual.pricing.use = "<plugin>.<name>"`.
    #[must_use]
    pub fn dual_pricer<P: DualPricer>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<P, Error> + Send + Sync + 'static,
    ) -> Self {
        self.push(
            name,
            ItemKind::DualPricer(Box::new(move |c| {
                create(c).map(|p| Box::new(p) as Box<dyn DualPricer>)
            })),
        )
    }

    /// Add a primal pricer named `name`; `create` builds one from its settings for each solve. A
    /// run selects it as `lp.simplex.method.primal.pricing.use = "<plugin>.<name>"`.
    #[must_use]
    pub fn primal_pricer<P: PrimalPricer>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<P, Error> + Send + Sync + 'static,
    ) -> Self {
        self.push(
            name,
            ItemKind::PrimalPricer(Box::new(move |c| {
                create(c).map(|p| Box::new(p) as Box<dyn PrimalPricer>)
            })),
        )
    }

    /// Add a ratio test named `name`; `create` builds one from its settings for each solve. A run
    /// selects it as `lp.simplex.method.primal.ratio_test.use = "<plugin>.<name>"`.
    #[must_use]
    pub fn ratio_test<R: RatioTest>(
        self,
        name: &str,
        create: impl Fn(&Config) -> Result<R, Error> + Send + Sync + 'static,
    ) -> Self {
        self.push(
            name,
            ItemKind::RatioTest(Box::new(move |c| {
                create(c).map(|r| Box::new(r) as Box<dyn RatioTest>)
            })),
        )
    }

    /// Add an LP backend named `name`; `create` builds one from its settings for each solve. `reads` names the tables of the built-in simplex's settings the backend reads, as they sit
    /// under `lp.simplex` (`presolve` for `lp.simplex.presolve.*`), or `*` for all; a run that sets anything else is refused while this backend is
    /// selected, so no setting is silently ignored.
    #[must_use]
    pub fn lp_backend<B: LpBackend>(
        self,
        name: &str,
        reads: &[&str],
        create: impl Fn(&Config) -> Result<B, Error> + Send + Sync + 'static,
    ) -> Self {
        self.push(
            name,
            ItemKind::LpBackend {
                reads: reads.iter().map(|r| (*r).to_owned()).collect(),
                factory: Box::new(move |c| create(c).map(|o| Box::new(o) as Box<dyn LpBackend>)),
            },
        )
    }
}

/// A plugin's entry function, for a program that links a plugin into its own binary instead of
/// loading it as a library. Made by [`plugin_entry!`].
#[derive(Debug, Clone, Copy)]
pub struct Entry(pub(crate) abi::EhEntry);

impl Entry {
    /// The entry function. Called only through [`plugin_entry!`]: the function must return a
    /// descriptor this crate built.
    #[doc(hidden)]
    #[must_use]
    pub fn __from_sdk(entry: extern "C" fn() -> *const abi::EhPlugin) -> Self {
        Self(entry)
    }

    /// The entry function, as a loaded library's `einheit_plugin_entry` would be.
    #[must_use]
    pub fn function(self) -> abi::EhEntry {
        self.0
    }
}

/// Export a plugin: `export_plugin!(build)` where `fn build() -> Plugin`. Built as a `cdylib`, the
/// crate is a plugin library whose `einheit_plugin_entry` returns this plugin, built once, on first
/// use. Linked into a program as a dependency, the plugin is one of [`linked`], so
/// `Registry::builtin()` holds it. Export one plugin per crate.
#[macro_export]
macro_rules! export_plugin {
    ($build:path) => {
        $crate::plugin_entry!(
            #[doc(hidden)]
            pub fn __einheit_linked_entry = $build
        );
        $crate::__private::inventory::submit! {
            $crate::Linked(__einheit_linked_entry)
        }
    };
}

/// Define a function returning a plugin's [`Entry`], for a program that adds the plugin to
/// Einheit in-process: `plugin_entry!(pub fn entry = build);` where `fn build() -> Plugin`.
#[macro_export]
macro_rules! plugin_entry {
    ($(#[$meta:meta])* $vis:vis fn $name:ident = $build:path) => {
        $(#[$meta])*
        $vis fn $name() -> $crate::Entry {
            extern "C" fn entry() -> *const $crate::abi::EhPlugin {
                static DESCRIPTOR: ::std::sync::OnceLock<$crate::__private::Descriptor> =
                    ::std::sync::OnceLock::new();
                $crate::__private::descriptor(&DESCRIPTOR, $build)
            }
            $crate::Entry::__from_sdk(entry)
        }
    };
}
