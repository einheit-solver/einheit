//! The `einheit lp` option table — every flag, declared once.
//!
//! One [`Flag`] per option carries its spelling, the `--help` heading it sits under, a one-line
//! description, and what it does to [`Settings`]. The clap command, the `--help` text and the
//! generated option reference are all built from [`FLAGS`], so an option cannot exist in one of
//! them and be missing from another.
//!
//! **Flags apply in command-line order.** clap validates the command line; the occurrences are
//! then replayed onto [`Settings::default`] in the order they were typed. A later flag overrides an
//! earlier one exactly as it would when read left to right, including the flags that set several
//! fields at once (`lp.simplex.method.dual.slipstream.mode = "by_size"`, `lp.simplex.presolve.aggregator.fill_cap`).
//!
//! **Every default is the shipped configuration.** [`Settings::default`] seeds the solver options
//! from `Options::default()`, and the `[default: …]` that `--help` prints is read off that same
//! value, so the help text cannot state a default the binary does not run. A basis or presolve knob
//! the CLI only overrides when named reads its printed default off the library's shipped
//! configuration (`SparseLu::shipped`, `DefaultPresolve::shipped`, the simplex constants), so the
//! default is declared once, in the library.
//!
//! **The flag surface is a contract.** Scripts and correctness tests spell these flags out, and a
//! flag that is renamed, dropped or quietly re-defaulted can make such a test pass without testing
//! anything. Several options exist only as the off-switch of a shipped default (`--no-…`), because
//! once a change is the default that switch is the only way back to the previous configuration.
// **The flag surface is a contract.** Benchmark arms and correctness gates spell these flags
// out, and a flag that is renamed, dropped or quietly re-defaulted turns a gate vacuous without
// failing it. Several options exist only as the off-switch of a shipped default (`--no-…`),
// because once a lever is the default that switch is the only way back to the previous
// configuration.

use std::fmt::Write as _;
use std::sync::LazyLock;

use clap::builder::PossibleValue;
use clap::error::ErrorKind;
use clap::{Arg, ArgAction, ArgMatches, Command};

use crate::lp::presolve::ImpliedLayer;
use crate::lp::simplex::{self, PresolveMode};
use crate::lp::{BUILD, BUILD_COMMIT, BUILD_PGO, BUILD_PROFILE, SparseLu, VERSION};
use crate::model::mps::MpsFormat;

use super::color::{self, ColorChoice};
use super::display::DisplayMode;
use super::lp::PresolveFlags;

pub(crate) use crate::model::solution_file::SolutionFormat;

/// One setting of a plugin item, as a file or `--set` gave it: `<strategy>.<plugin>.<item>.<key>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PluginValue {
    /// The strategy the item fills: `lp`, `observers` or `controllers`.
    pub(crate) strategy: String,
    /// The item's qualified name, `<plugin>.<item>`.
    pub(crate) item: String,
    /// The setting's key.
    pub(crate) key: String,
    /// The value as text.
    pub(crate) text: String,
}

/// Everything one `einheit lp` invocation asked for: the solver's options plus what the CLI acts
/// on itself. `Default` is the invocation with no flags, which runs the shipped configuration.
#[derive(Clone, Debug)]
pub(crate) struct Settings {
    pub(crate) mps_format: MpsFormat,
    /// The solver options. Seeded from `Options::default()`; a flag only overrides a field.
    pub(crate) opts: simplex::Options,
    /// The primal entering rule: `"devex"` or `"dantzig"`.
    pub(crate) pricer: &'static str,
    pub(crate) presolve: PresolveMode,
    pub(crate) presolve_flags: PresolveFlags,
    pub(crate) presolve_dump: Option<String>,
    pub(crate) dualize: bool,
    /// `lp.use = "ipm"`: the interior-point method solves the model instead of the simplex.
    pub(crate) ipm: bool,
    /// The interior-point method's settings (`lp.ipm.*`).
    pub(crate) ipm_opts: crate::lp::ipm::IpmOptions,

    // An explicit pin on a knob an instance-adaptive route would decide makes that route stand
    // down (see `finish`). These record that the knob was named, whatever value it was given.
    pub(crate) edge_weight_explicit: bool,
    pub(crate) dse_explicit: bool,
    pub(crate) dualize_explicit: bool,
    pub(crate) ft_scheme_explicit: bool,
    /// The slipstream member `candidate_set` was set on or off, which pins what the size route
    /// would decide.
    pub(crate) candidate_set_pinned: bool,
    /// `lp.simplex.method.dual.phase1.use = "auto"`: phase 1 is chosen per model.
    pub(crate) phase1_auto: bool,
    /// `lp.simplex.method.dual.phase1.auto.shift_share`, the share the `auto` phase 1 reads.
    pub(crate) phase1_auto_share: Option<f64>,
    /// The slipstream member `sparse_x_fold` was set on or off.
    pub(crate) sparse_x_fold_pinned: bool,
    /// A part of the column-driven factor update (`anchor`, `consumption_guard`) was set on.
    pub(crate) column_driven_part_on: bool,
    /// The slipstream arm identity reported on `stats.slipstream`.
    pub(crate) slipstream: bool,

    // Basis-factorization knobs. `None` leaves the library's compiled default in place.
    pub(crate) markowitz_limit: Option<Option<usize>>,
    pub(crate) eta_budget: Option<usize>,
    pub(crate) hyper_ftran: Option<f64>,
    pub(crate) hyper_btran: Option<f64>,
    pub(crate) adj_guard_num: Option<usize>,
    pub(crate) adj_guard_den: Option<usize>,
    pub(crate) u_row_growth: Option<u32>,
    pub(crate) ft_spike_reuse: Option<bool>,
    pub(crate) ft_spike_reuse_sparse: bool,
    pub(crate) ft_spike_sparse_clear: bool,
    pub(crate) ft_spike_scan_sparse: bool,
    pub(crate) adj_warm_on_cold: bool,
    pub(crate) abover_touched_only: bool,
    pub(crate) factorize_backend: Option<String>,
    /// `Some(None)` is `lp.simplex.factorization.rebuild.fill_clock = "off"`, the disarmed clock.
    pub(crate) refactor_clock: Option<Option<f64>>,
    pub(crate) btran_cost_model: bool,
    pub(crate) recip_pivots: bool,
    pub(crate) hyper_cancel: Option<Option<f64>>,
    pub(crate) hyper_triangle: Option<Option<f64>>,
    pub(crate) solve_mark_walk: Option<bool>,
    pub(crate) solve_reach_in_place: Option<bool>,
    pub(crate) solve_key_order: Option<bool>,
    pub(crate) invert_single_pass: Option<bool>,
    pub(crate) invert_persist: Option<bool>,
    pub(crate) dense_solve_lean: Option<bool>,
    pub(crate) invert_col_repair: Option<bool>,
    pub(crate) dse_recompute_batched: bool,
    pub(crate) dse_batch_tile: Option<usize>,

    pub(crate) dive: Option<String>,
    pub(crate) reopt_handle: bool,

    pub(crate) stats: bool,
    pub(crate) fingerprint: bool,
    pub(crate) solution: bool,
    pub(crate) solution_file: Option<String>,
    pub(crate) solution_format: SolutionFormat,
    pub(crate) display: DisplayMode,
    /// `--color`, which [`super::color::take`] reads before clap parses; no flag in the table sets
    /// it.
    pub(crate) color: ColorChoice,

    /// `lp.use`: the LP backend by registry name; `None` is the built-in `simplex`.
    pub(crate) backend: Option<String>,
    /// `lp.simplex.method.dual.pricing.use` naming a plugin's dual pricer (`<plugin>.<item>`);
    /// `None` when it names one of the dual simplex's own, which `opts.edge_weight` holds.
    pub(crate) dual_pricer: Option<String>,
    /// `lp.simplex.method.primal.pricing.use` naming a plugin's primal pricer; `None` when it
    /// names one of the primal simplex's own, which `pricer` holds.
    pub(crate) primal_pricer: Option<String>,
    /// `lp.simplex.method.primal.ratio_test.use` naming a plugin's ratio test; `None` when it
    /// names one of the primal simplex's own, which `opts.primal_ratio_test` holds.
    pub(crate) ratio_test: Option<String>,
    /// `plugins.path`: plugin libraries, or directories of them, to load.
    pub(crate) plugin_paths: Vec<String>,
    /// `plugins.disable`: installed plugins never loaded from the user plugin folder.
    pub(crate) plugin_disable: Vec<String>,
    /// `plugins.discover`: whether the user plugin folder is read; `false` loads only the
    /// libraries the settings and `EINHEIT_PLUGIN_PATH` name.
    pub(crate) plugin_discover: bool,
    /// The project file that applied, whose plugin list the run checks.
    pub(crate) project: Option<crate::plugin::discover::Project>,
    /// `observers.use`: observers by registry name, in order.
    pub(crate) observers: Vec<String>,
    /// `controllers.use`: controllers by registry name, in order.
    pub(crate) controllers: Vec<String>,
    /// A plugin item's settings as given, `<strategy>.<plugin>.<item>.<key>`, in order.
    pub(crate) plugin_values: Vec<PluginValue>,
    /// Every einheit setting a file or `--set` applied, in order: what the selected backend must
    /// read, or the run is refused.
    pub(crate) keys_set: Vec<&'static str>,
    /// `einheit config` only: the `--config` files and the `mip.*` `--set` assignments, in the
    /// order given, so the MIP search's settings can be read from them as `einheit mip` reads
    /// them. Empty for every other command, which refuses a `mip.*` `--set`.
    pub(crate) mip_sources: Vec<MipSource>,
}

/// A source of `mip.*` settings `einheit config` reads, in command-line order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MipSource {
    /// `--config PATH`: its `[mip]` table.
    File(String),
    /// `--set mip.KEY=VALUE`.
    Assign(String),
}

impl Default for Settings {
    fn default() -> Self {
        let opts = simplex::Options::default();
        Self {
            mps_format: MpsFormat::default(),
            pricer: "devex",
            presolve: PresolveMode::On,
            presolve_flags: PresolveFlags::default(),
            presolve_dump: None,
            dualize: false,
            ipm: false,
            ipm_opts: crate::lp::ipm::IpmOptions::default(),
            edge_weight_explicit: false,
            dse_explicit: false,
            dualize_explicit: false,
            ft_scheme_explicit: false,
            candidate_set_pinned: false,
            phase1_auto: false,
            phase1_auto_share: None,
            sparse_x_fold_pinned: false,
            column_driven_part_on: false,
            slipstream: opts.slipstream_by_size,
            markowitz_limit: None,
            eta_budget: None,
            hyper_ftran: None,
            hyper_btran: None,
            adj_guard_num: None,
            adj_guard_den: None,
            u_row_growth: None,
            ft_spike_reuse: None,
            ft_spike_reuse_sparse: true,
            ft_spike_sparse_clear: true,
            ft_spike_scan_sparse: true,
            adj_warm_on_cold: false,
            abover_touched_only: true,
            factorize_backend: None,
            refactor_clock: None,
            btran_cost_model: false,
            recip_pivots: false,
            hyper_cancel: None,
            hyper_triangle: None,
            solve_mark_walk: None,
            solve_reach_in_place: None,
            solve_key_order: None,
            invert_single_pass: None,
            invert_persist: None,
            dense_solve_lean: None,
            invert_col_repair: None,
            dse_recompute_batched: true,
            dse_batch_tile: None,
            dive: None,
            reopt_handle: true,
            stats: false,
            fingerprint: false,
            solution: false,
            solution_file: None,
            solution_format: SolutionFormat::Auto,
            display: DisplayMode::Auto,
            color: ColorChoice::Auto,
            backend: None,
            dual_pricer: None,
            primal_pricer: None,
            ratio_test: None,
            plugin_paths: Vec::new(),
            plugin_disable: Vec::new(),
            plugin_discover: true,
            project: None,
            observers: Vec::new(),
            controllers: Vec::new(),
            plugin_values: Vec::new(),
            keys_set: Vec::new(),
            mip_sources: Vec::new(),
            opts,
        }
    }
}

impl Settings {
    /// Resolve what one flag implies for another, and refuse the combinations that cannot run.
    ///
    /// Runs after every flag has been applied and before the model is read, so a refused
    /// combination fails in milliseconds rather than after a parse.
    pub(crate) fn finish(&mut self) -> Result<(), String> {
        // The anchored store and the consumption guard are parts of the column-driven update and do
        // nothing without it. Turning the update off turns its parts off with it; a part named on
        // beside it is refused, because an arm that pins a part alone would measure the default
        // against itself.
        if !self.opts.column_driven_update {
            if self.column_driven_part_on
                && (self.opts.column_driven_anchor || self.opts.column_driven_consumption_guard)
            {
                return Err(
                    "lp.simplex.factorization.update.column_driven: a part of the column-driven \
                     update (`anchor`, `consumption_guard`) is set on while `enabled` is false; \
                     the part does nothing without the update"
                        .to_string(),
                );
            }
            self.opts.column_driven_anchor = false;
            self.opts.column_driven_consumption_guard = false;
        }
        // The `auto` phase 1 routes by its share, which has no default to fall back on.
        match (self.phase1_auto, self.phase1_auto_share) {
            (true, Some(share)) => self.opts.phase1_auto_shift_share = Some(share),
            (true, None) => {
                return Err("lp.simplex.method.dual.phase1.use = auto routes by \
                            lp.simplex.method.dual.phase1.auto.shift_share; set the share too"
                    .to_string());
            }
            (false, Some(_)) => {
                return Err(
                    "lp.simplex.method.dual.phase1.auto.shift_share is the share the \
                            `auto` phase 1 reads; set lp.simplex.method.dual.phase1.use = auto too"
                        .to_string(),
                );
            }
            (false, None) => {}
        }
        // An explicit pin on a knob a route would decide outranks the route, so the route stands
        // down with an EXPLICIT `Some(false)`. `None` would hand the decision back to the compiled
        // default, and a later default flip would then override the flag the user typed.
        if self.dse_explicit {
            self.opts.adaptive_dse_batch = Some(false);
        }
        if self.refactor_clock.is_some() {
            self.opts.adaptive_refactor_clock = Some(false);
        }
        if self.edge_weight_explicit {
            self.opts.adaptive_compound = Some(false);
        }
        if self.dualize_explicit {
            self.opts.adaptive_dualize = Some(false);
        }
        // A dualized root carries no primal basis to warm-start a child from, so a dive runs on
        // the model as given and the dualize route stands down.
        if self.dive.is_some() {
            if self.dualize {
                return Err(
                    "--dive cannot run on the dual form (lp.simplex.dualize.mode = on): a dualized root \
                            carries no primal basis to warm-start the children from"
                        .to_string(),
                );
            }
            self.opts.adaptive_dualize = Some(false);
        }
        if self.opts.adaptive_dualize == Some(true)
            && !crate::lp::adaptive::instance::DUALIZE_FITTED
        {
            return Err(
                "lp.simplex.dualize.mode = auto: the dualize tree is the pre-fit placeholder \
                        (DUALIZE_FITTED is false); fit it first"
                    .to_string(),
            );
        }
        if self.refactor_clock.is_some() || self.ft_scheme_explicit {
            self.opts.adaptive_ft_chain = Some(false);
        }
        // Naming a slipstream member pins what the size route would decide.
        if self.candidate_set_pinned || self.sparse_x_fold_pinned {
            self.opts.slipstream_by_size = false;
        }
        Ok(())
    }
}

/// Where an option appears in `--help`. Headings print in the order their first option appears
/// in [`FLAGS`].
mod group {
    pub(super) const INPUT: &str = "Input";
    pub(super) const SETTINGS: &str = "Solver settings";
    pub(super) const OUTPUT: &str = "Output";
    pub(super) const LIMITS: &str = "Limits";
    pub(super) const METHOD: &str = "Method";
    pub(super) const PRESOLVE: &str = "Presolve";
    pub(super) const DSE: &str = "Dual simplex: steepest-edge pricing";
    pub(super) const RATIO: &str = "Dual simplex: ratio test";
    pub(super) const PERTURB: &str = "Dual simplex: cost perturbation";
    pub(super) const PHASE1: &str = "Dual simplex: phase 1";
    pub(super) const CHUZR: &str = "Pricing and row choice";
    pub(super) const FACTOR: &str = "Basis factorization and update";
    pub(super) const SOLVES: &str = "Triangular solves";
    pub(super) const RESYNC: &str = "Basic-solution resync";
    pub(super) const DIVE: &str = "Warm-start dives";
    pub(super) const IPM: &str = "Interior-point method";
}

/// A value-taking option's parser: apply `value` to the settings, or say why it is invalid.
type SetValue = fn(&mut Settings, &str) -> Result<(), String>;

/// What an option consumes from the command line.
pub(crate) enum Shape {
    /// A bare `--flag`.
    Switch(fn(&mut Settings)),
    /// `--flag VALUE`. `choices`, when non-empty, lists the accepted values (first entry of each
    /// is the displayed name, the rest are accepted aliases); clap rejects anything else before
    /// `set` runs. `set` validates free-form values itself. An empty `name` shows the choices as
    /// the placeholder.
    Value {
        name: &'static str,
        choices: &'static [&'static [&'static str]],
        set: SetValue,
    },
}

/// One `einheit lp` option.
pub(crate) struct Flag {
    /// The long name, without the leading `--`. For a run-level option this is its flag; for a
    /// solver setting it is the flag the setting replaced, no longer accepted: the reference page
    /// lists it beside the setting, and an old command line that still spells it is told the
    /// setting to use. Empty for a setting that never had a flag.
    pub(crate) long: &'static str,
    /// The setting's key in a config file and in `--set` (`section.name`), or `None` for a
    /// run-level option, which is a command-line flag only.
    pub(crate) key: Option<&'static str>,
    pub(crate) group: &'static str,
    pub(crate) help: &'static str,
    /// Shown by the short `-h` summary as well as `--help`.
    pub(crate) common: bool,
    pub(crate) shape: Shape,
    /// When present, `--no-<long>` exists and does this.
    pub(crate) negate: Option<fn(&mut Settings)>,
    /// The value a run without this flag uses, read off [`Settings::default`]. `None` when the
    /// default is the library's own and the CLI does not hold it.
    pub(crate) default: fn(&Settings) -> Option<String>,
}

fn on_off(on: bool) -> String {
    if on { "on" } else { "off" }.to_string()
}

/// `--x` / `--no-x` over a `bool`.
macro_rules! toggle {
    ($long:literal, $key:expr, $group:expr, $help:literal, $($f:ident).+) => {
        Flag {
            long: $long,
            key: $key,
            group: $group,
            help: $help,
            common: false,
            shape: Shape::Switch(|s| s.$($f).+ = true),
            negate: Some(|s| s.$($f).+ = false),
            default: |s| Some(on_off(s.$($f).+)),
        }
    };
}

/// `--x` only, over a `bool` that it sets.
macro_rules! switch {
    ($long:literal, $key:expr, $group:expr, $help:literal, $($f:ident).+) => {
        Flag {
            long: $long,
            key: $key,
            group: $group,
            help: $help,
            common: false,
            shape: Shape::Switch(|s| s.$($f).+ = true),
            negate: None,
            default: |s| Some(on_off(s.$($f).+)),
        }
    };
}

/// `--x` / `--no-x` over an `Option<bool>` whose `None` is the compiled default.
macro_rules! tristate {
    ($long:literal, $key:expr, $group:expr, $help:literal, $($f:ident).+) => {
        Flag {
            long: $long,
            key: $key,
            group: $group,
            help: $help,
            common: false,
            shape: Shape::Switch(|s| s.$($f).+ = Some(true)),
            negate: Some(|s| s.$($f).+ = Some(false)),
            default: |s| s.$($f).+.map(on_off),
        }
    };
}

/// `--x` / `--no-x` over an `Option<bool>` whose `None` is the library's shipped value, which
/// `shipped` reads for the printed default.
macro_rules! tristate_shipped {
    ($long:literal, $key:expr, $group:expr, $help:literal, $($f:ident).+, $shipped:expr) => {
        Flag {
            default: |s| Some(on_off(s.$($f).+.unwrap_or_else(|| $shipped))),
            ..tristate!($long, $key, $group, $help, $($f).+)
        }
    };
}

/// A switch over an `Option<bool>` whose `None` is the library's shipped value, which
/// `shipped` reads for the printed default.
macro_rules! on_off_shipped {
    ($long:literal, $key:expr, $group:expr, $help:literal, $($f:ident).+, $shipped:expr) => {
        Flag {
            default: |s| Some(on_off(s.$($f).+.unwrap_or_else(|| $shipped))),
            ..on_off_value!($long, $key, $group, $help, $($f).+)
        }
    };
}

/// [`choice!`] over an `Option` field whose `None` is the library's shipped value, which
/// `shipped` reads for the printed default.
macro_rules! choice_shipped {
    ($long:literal, $key:expr, $group:expr, $help:literal, $($f:ident).+, $shipped:expr,
     [$($name:literal $(| $alias:literal)* => $value:expr),+ $(,)?]) => {
        Flag {
            default: |s| {
                let current = s.$($f).+.or_else(|| Some($shipped));
                $(if current == $value {
                    return Some($name.to_string());
                })+
                None
            },
            ..choice!($long, $key, $group, $help, $($f).+, [$($name $(| $alias)* => $value),+])
        }
    };
}

/// A switch over an `Option<bool>` whose `None` is the compiled default.
macro_rules! on_off_value {
    ($long:literal, $key:expr, $group:expr, $help:literal, $($f:ident).+) => {
        tristate!($long, $key, $group, $help, $($f).+)
    };
}

/// `--x NAME` over a field that takes one of a fixed set of values. Each arm is
/// `"name" [| "alias" …] => value`; the first name is the one `--help` shows, and the default shown
/// is the arm whose value the field holds in a no-flag run.
macro_rules! choice {
    ($long:literal, $key:expr, $group:expr, $help:literal, $($f:ident).+,
     [$($name:literal $(| $alias:literal)* => $value:expr),+ $(,)?]) => {
        Flag {
            long: $long,
            key: $key,
            group: $group,
            help: $help,
            common: false,
            shape: Shape::Value {
                name: "",
                choices: &[$(&[$name $(, $alias)*]),+],
                set: |s, v| {
                    let value = $(if v == $name $(|| v == $alias)* { $value } else)+ {
                        return Err("is not one of the listed values".to_string());
                    };
                    s.$($f).+ = value;
                    Ok(())
                },
            },
            negate: None,
            default: |s| {
                let current = &s.$($f).+;
                $(if *current == $value {
                    return Some($name.to_string());
                })+
                None
            },
        }
    };
}

fn parse<T: std::str::FromStr>(v: &str, want: &str) -> Result<T, String> {
    v.parse::<T>().map_err(|_| format!("wants {want}"))
}

fn positive_int<T: std::str::FromStr + PartialOrd + From<u8>>(v: &str) -> Result<T, String> {
    match v.parse::<T>() {
        Ok(n) if n >= T::from(1) => Ok(n),
        _ => Err("wants a positive integer".to_string()),
    }
}

fn positive_finite(v: &str) -> Result<f64, String> {
    match v.parse::<f64>() {
        Ok(f) if f > 0.0 && f.is_finite() => Ok(f),
        _ => Err("wants a positive, finite number".to_string()),
    }
}

fn fraction(v: &str) -> Result<f64, String> {
    match v.parse::<f64>() {
        Ok(f) if (0.0..=1.0).contains(&f) => Ok(f),
        _ => Err("wants a number in [0, 1]".to_string()),
    }
}

/// `F` in `(0, 1]`, or `off`.
fn fraction_or_off(v: &str) -> Result<Option<f64>, String> {
    if v.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    match v.parse::<f64>() {
        Ok(f) if f > 0.0 && f <= 1.0 => Ok(Some(f)),
        _ => Err("wants a fraction in (0, 1], or `off`".to_string()),
    }
}

/// An `Option<f64>` whose `None` means "off", as the string `--help` and a config file show.
fn opt_f64_str(v: Option<f64>) -> String {
    v.map_or_else(|| "off".to_string(), |f| format!("{f:?}"))
}

fn opt_f64(v: Option<f64>) -> Option<String> {
    Some(opt_f64_str(v))
}

/// Every `einheit lp` option, grouped by heading. Adding a flag means adding one entry here.
pub(crate) static FLAGS: &[Flag] = &[
    // ----------------------------------------------------------------------------------- Input
    Flag {
        common: true,
        ..choice!(
            "mps-format",
            None,
            group::INPUT,
            "How to read an MPS file: `free` (whitespace-separated), `fixed` (column \
             positions), or `auto`",
            mps_format,
            [
                "free" => MpsFormat::Free,
                "fixed" => MpsFormat::Fixed,
                "auto" => MpsFormat::Auto,
            ]
        )
    },
    // ---------------------------------------------------------------------------------- Output
    Flag {
        long: "solution",
        key: None,
        group: group::OUTPUT,
        help: "Print the optimal primal point on stdout, one `sol.NAME=value` line per column",
        common: true,
        shape: Shape::Switch(|s| s.solution = true),
        negate: None,
        default: |s| Some(on_off(s.solution)),
    },
    Flag {
        long: "solution-file",
        key: None,
        group: group::OUTPUT,
        help: "Write the solution to PATH: `.sol` text (`name value` per column), or JSON with \
               row activities, duals and reduced costs when PATH ends in `.json`",
        common: true,
        shape: Shape::Value {
            name: "PATH",
            choices: &[],
            set: |s, v| {
                s.solution_file = Some(v.to_string());
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.solution_file
                    .clone()
                    .unwrap_or_else(|| "none".to_string()),
            )
        },
    },
    choice!(
        "solution-format",
        None,
        group::OUTPUT,
        "Format of --solution-file; `auto` picks JSON for a `.json` path and `.sol` \
         otherwise",
        solution_format,
        [
            "auto" => SolutionFormat::Auto,
            "sol" => SolutionFormat::Sol,
            "json" => SolutionFormat::Json,
        ]
    ),
    choice!(
        "display",
        None,
        group::OUTPUT,
        "How the result is shown: `pretty` is a readable summary, `plain` the report scripts \
         parse; `auto` is pretty on a terminal and plain otherwise",
        display,
        [
            "auto" => DisplayMode::Auto,
            "pretty" => DisplayMode::Pretty,
            "plain" => DisplayMode::Plain,
        ]
    ),
    Flag {
        long: "stats",
        key: None,
        group: group::OUTPUT,
        help: "Append solver counters to stdout as a `stats.*=value` block",
        common: true,
        shape: Shape::Switch(|s| s.stats = true),
        negate: None,
        default: |s| Some(on_off(s.stats)),
    },
    Flag {
        long: "fingerprint",
        key: None,
        group: group::OUTPUT,
        help: "Append a behaviour fingerprint to stdout as an `fp.*=value` block: the objective's \
               bits and hashes of the vertex and basis (meaningful with lp.simplex.presolve.mode = off)",
        common: false,
        shape: Shape::Switch(|s| s.fingerprint = true),
        negate: None,
        default: |s| Some(on_off(s.fingerprint)),
    },
    Flag {
        long: "presolve-dump",
        key: None,
        group: group::OUTPUT,
        help: "Write the presolved model, the exact LP the simplex solves, to PATH as free MPS",
        common: false,
        shape: Shape::Value {
            name: "PATH",
            choices: &[],
            set: |s, v| {
                s.presolve_dump = Some(v.to_string());
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.presolve_dump
                    .clone()
                    .unwrap_or_else(|| "none".to_string()),
            )
        },
    },
    // ---------------------------------------------------------------------------------- Limits
    Flag {
        long: "max-iters",
        key: None,
        group: group::LIMITS,
        help: "Stop after N simplex iterations and report `Iteration limit`",
        common: true,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.opts.max_iters = positive_int(v)?;
                Ok(())
            },
        },
        negate: None,
        default: |s| Some(s.opts.max_iters.to_string()),
    },
    Flag {
        long: "time-limit",
        key: None,
        group: group::LIMITS,
        help: "Stop after SECS wall seconds and report `Iteration limit`",
        common: true,
        shape: Shape::Value {
            name: "SECS",
            choices: &[],
            set: |s, v| {
                s.opts.time_limit = Some(positive_finite(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.opts
                    .time_limit
                    .map_or_else(|| "none".to_string(), |t| t.to_string()),
            )
        },
    },
    // ---------------------------------------------------------------------------------- Method
    choice!(
        "ipm-system",
        Some("lp.ipm.system"),
        group::IPM,
        "The linear system each interior-point step is solved through: the cheapest by their \
         factorizations, the normal equations, the augmented system, or the column-space normal \
         equations (a model whose rows are all inequalities)",
        ipm_opts.system,
        [
            "auto" => crate::lp::ipm::KktChoice::Auto,
            "normal" => crate::lp::ipm::KktChoice::Normal,
            "augmented" => crate::lp::ipm::KktChoice::Augmented,
            "column" => crate::lp::ipm::KktChoice::Column,
        ]
    ),
    Flag {
        long: "ipm-crossover",
        key: Some("lp.ipm.crossover.mode"),
        group: group::IPM,
        help: "How the crossover turns the interior-point solution into an optimal basic \
               solution: the dual simplex from a ranked guess raced against one from the \
               complementary push's basis (the interior point made complementary, then dual and \
               primal pushes), against one from the primal push's basis, against one from the \
               primal and dual pushes' basis, or from the guess alone; `off` keeps the interior \
               point",
        common: false,
        shape: Shape::Value {
            name: "complementary|push|push_dual|guess|off",
            choices: &[
                &["complementary"],
                &["push"],
                &["push_dual"],
                &["guess"],
                &["off"],
            ],
            set: |s, v| {
                let o = &mut s.ipm_opts;
                o.crossover = v != "off";
                o.crossover_complementary = v == "complementary";
                if v != "complementary" {
                    o.crossover_push = v == "push" || v == "push_dual";
                    o.crossover_dual_push = v == "push_dual";
                }
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let o = &s.ipm_opts;
            Some(
                if !o.crossover {
                    "off"
                } else if o.crossover_complementary {
                    "complementary"
                } else if !o.crossover_push {
                    "guess"
                } else if o.crossover_dual_push {
                    "push_dual"
                } else {
                    "push"
                }
                .to_string(),
            )
        },
    },
    Flag {
        long: "driver",
        key: Some("lp.simplex.method.use"),
        group: group::METHOD,
        help: "Which simplex algorithm solves the LP: the dual, the primal (the cross-check), or \
               chosen by the model's shape (`by_shape`: network-like models to the primal from a \
               crash basis, the rest to the dual)",
        common: true,
        shape: Shape::Value {
            name: "dual|primal|by_shape",
            choices: &[&["dual"], &["primal"], &["by_shape"]],
            set: |s, v| {
                s.opts.method_by_shape = v == "by_shape";
                match v {
                    "dual" => s.opts.driver = simplex::Driver::Dual,
                    "primal" => s.opts.driver = simplex::Driver::Primal,
                    _ => {}
                }
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                if s.opts.method_by_shape {
                    "by_shape"
                } else if s.opts.driver == simplex::Driver::Primal {
                    "primal"
                } else {
                    "dual"
                }
                .to_string(),
            )
        },
    },
    Flag {
        long: "presolve",
        key: Some("lp.simplex.presolve.mode"),
        group: group::METHOD,
        help: "Reduce the model before solving: the shipped presolve, none, the shipped presolve \
               only on models with many rows, or the conservative doubleton-only reduction",
        common: true,
        shape: Shape::Value {
            name: "on|off|auto|strict",
            choices: &[&["on"], &["off"], &["auto"], &["strict"]],
            set: |s, v| {
                s.presolve_flags.strict = v == "strict";
                s.presolve = match v {
                    "off" => PresolveMode::Off,
                    "auto" => PresolveMode::Auto,
                    _ => PresolveMode::On,
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                match (s.presolve_flags.strict, s.presolve) {
                    (true, PresolveMode::On) => "strict",
                    (_, PresolveMode::Off) => "off",
                    (_, PresolveMode::Auto) => "auto",
                    (_, PresolveMode::On) => "on",
                }
                .to_string(),
            )
        },
    },
    Flag {
        common: true,
        ..toggle!(
            "scale",
            Some("lp.simplex.scaling.enabled"),
            group::METHOD,
            "Geometric-mean scaling of the (presolved) model, kept only where it improves the \
             matrix",
            opts.scale
        )
    },
    choice!(
        "pricer",
        Some("lp.simplex.method.primal.pricing.use"),
        group::METHOD,
        "The primal simplex's entering-variable rule (primal driver only)",
        pricer,
        [
            "devex" => "devex",
            "dantzig" => "dantzig",
        ]
    ),
    Flag {
        long: "edge-weight",
        key: Some("lp.simplex.method.dual.pricing.use"),
        group: group::METHOD,
        help: "The dual simplex's leaving-row rule (dual driver only): `auto` chooses steepest \
               edge or Devex per model; `dse` is accepted for `steepest`",
        common: false,
        shape: Shape::Value {
            name: "dantzig|steepest|devex|auto",
            choices: &[&["dantzig"], &["steepest", "dse"], &["devex"], &["auto"]],
            set: |s, v| {
                if v == "auto" {
                    s.opts.adaptive_compound = Some(true);
                    s.edge_weight_explicit = false;
                    return Ok(());
                }
                s.opts.edge_weight = match v {
                    "dantzig" => simplex::EdgeWeightMode::DualDantzig,
                    "devex" => simplex::EdgeWeightMode::DualDevex,
                    _ => simplex::EdgeWeightMode::DualSteepestEdge,
                };
                // Naming the pricer is the decision the `compound` route would take, so the
                // route stands down — also when the value named is the default.
                s.edge_weight_explicit = true;
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            if s.opts.adaptive_compound == Some(true) && !s.edge_weight_explicit {
                return Some("auto".to_string());
            }
            Some(
                match s.opts.edge_weight {
                    simplex::EdgeWeightMode::DualDantzig => "dantzig",
                    simplex::EdgeWeightMode::DualSteepestEdge => "steepest",
                    simplex::EdgeWeightMode::DualDevex => "devex",
                }
                .to_string(),
            )
        },
    },
    Flag {
        long: "dual-phase1",
        key: Some("lp.simplex.method.dual.phase1.use"),
        group: group::METHOD,
        help: "How the dual simplex reaches a dual-feasible basis from a cold start: bound \
               flipping, cost shifting, or chosen per model by the share of dual \
               infeasibilities a cost shift would remove (`auto`)",
        common: false,
        shape: Shape::Value {
            name: "boundflip|costshift|auto",
            choices: &[
                &["boundflip", "bound-flip"],
                &["costshift", "cost-shift"],
                &["auto"],
            ],
            set: |s, v| {
                s.phase1_auto = v == "auto";
                match v {
                    "costshift" | "cost-shift" => {
                        s.opts.dual_phase1 = simplex::DualPhase1Mode::CostShift;
                    }
                    "boundflip" | "bound-flip" => {
                        s.opts.dual_phase1 = simplex::DualPhase1Mode::BoundFlip;
                    }
                    _ => {}
                }
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                if s.phase1_auto {
                    "auto"
                } else if s.opts.dual_phase1 == simplex::DualPhase1Mode::CostShift {
                    "costshift"
                } else {
                    "boundflip"
                }
                .to_string(),
            )
        },
    },
    Flag {
        long: "dualize",
        key: Some("lp.simplex.dualize.mode"),
        group: group::METHOD,
        help: "Solve the LP dual of the presolved model and map the solution back: always, never, \
               or chosen per model",
        common: false,
        shape: Shape::Value {
            name: "on|off|auto",
            choices: &[&["on"], &["off"], &["auto"]],
            set: |s, v| {
                if v == "auto" {
                    s.opts.adaptive_dualize = Some(true);
                    s.dualize_explicit = false;
                    s.dualize = false;
                } else {
                    s.dualize_explicit = true;
                    s.dualize = v == "on";
                }
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                if s.opts.adaptive_dualize == Some(true) && !s.dualize_explicit {
                    "auto".to_string()
                } else {
                    on_off(s.dualize)
                },
            )
        },
    },
    choice!(
        "dualize-loop",
        Some("lp.simplex.dualize.loop"),
        group::METHOD,
        "Which loop solves the dual form: the dual simplex from its slack basis, or the \
         small-basis child's primal loop from the z basis (no phase 1)",
        opts.dualize_loop,
        ["dual" => simplex::DualizeLoop::Dual, "primal" => simplex::DualizeLoop::Primal]
    ),
    toggle!(
        "start-crash",
        Some("lp.simplex.method.primal.start_crash"),
        group::METHOD,
        "Start the primal simplex from a structural crash basis instead of the all-slack basis",
        opts.start_crash
    ),
    choice!(
        "",
        Some("lp.simplex.method.primal.ratio_test.use"),
        group::METHOD,
        "The ratio test of the primal loops, the cleanup after the dual included: the exact \
         minimum ratio, or the Harris two-pass test, which takes the largest pivot among the rows \
         that block within the feasibility tolerance of the first",
        opts.primal_ratio_test,
        [
            "standard" => simplex::PrimalRatioTest::Standard,
            "harris" => simplex::PrimalRatioTest::Harris
        ]
    ),
    // -------------------------------------------------------------------------------- Presolve
    Flag {
        long: "presolve-aggregator",
        key: Some("lp.simplex.presolve.aggregator.enabled"),
        group: group::PRESOLVE,
        help: "The longer equality substitution (the aggregator)",
        common: false,
        shape: Shape::Switch(|s| s.presolve_flags.aggregator = Some(true)),
        negate: Some(|s| s.presolve_flags.aggregator = Some(false)),
        default: |s| {
            Some(on_off(s.presolve_flags.aggregator.unwrap_or_else(|| {
                crate::lp::presolve::DefaultPresolve::shipped().aggregates()
            })))
        },
    },
    switch!(
        "presolve-multi-sub",
        Some("lp.simplex.presolve.multi_sub"),
        group::PRESOLVE,
        "Make every eligible substitution per presolve pass, not one",
        presolve_flags.multi_sub
    ),
    Flag {
        long: "presolve-fill-cap",
        key: Some("lp.simplex.presolve.aggregator.fill_cap"),
        group: group::PRESOLVE,
        help: "The aggregator's net new-nonzero cap (may be negative)",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.presolve_flags.fill_cap = Some(parse(v, "an integer")?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let cap = s.presolve_flags.fill_cap.unwrap_or_else(|| {
                crate::lp::presolve::DefaultPresolve::shipped()
                    .fill_caps()
                    .0
            });
            Some(cap.to_string())
        },
    },
    Flag {
        long: "presolve-row-fill",
        key: Some("lp.simplex.presolve.aggregator.row_fill"),
        group: group::PRESOLVE,
        help: "The aggregator's per-row fill cap; `none` sets no per-row cap",
        common: false,
        shape: Shape::Value {
            name: "N|none",
            choices: &[],
            set: |s, v| {
                s.presolve_flags.row_fill = Some(if v.eq_ignore_ascii_case("none") {
                    usize::MAX
                } else {
                    parse(v, "a non-negative integer, or `none`")?
                });
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let row = s.presolve_flags.row_fill.unwrap_or_else(|| {
                crate::lp::presolve::DefaultPresolve::shipped()
                    .fill_caps()
                    .1
            });
            Some(if row == usize::MAX {
                "none".to_string()
            } else {
                row.to_string()
            })
        },
    },
    Flag {
        long: "presolve-agg-gate",
        key: Some("lp.simplex.presolve.aggregator.keep_share"),
        group: group::PRESOLVE,
        help: "Keep the aggregator's reduction only where it removes at least this fraction of \
               rows",
        common: false,
        shape: Shape::Value {
            name: "F",
            choices: &[],
            set: |s, v| {
                s.presolve_flags.agg_gate = Some(if v.eq_ignore_ascii_case("off") {
                    None
                } else {
                    Some(fraction(v).map_err(|e| format!("{e}, or `off`"))?)
                });
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(opt_f64_str(s.presolve_flags.agg_gate.unwrap_or_else(
                || crate::lp::presolve::DefaultPresolve::shipped().aggregator_row_gate,
            )))
        },
    },
    Flag {
        long: "presolve-doubleton-capped",
        key: Some("lp.simplex.presolve.doubleton_fill_cap"),
        group: group::PRESOLVE,
        help: "Keep doubleton substitutions under the matrix-wide fill cap; `false` exempts them",
        common: false,
        shape: Shape::Switch(|s| s.presolve_flags.doubleton_fill_cap = Some(true)),
        negate: Some(|s| s.presolve_flags.doubleton_fill_cap = Some(false)),
        default: |s| {
            Some(on_off(s.presolve_flags.doubleton_fill_cap.unwrap_or_else(
                || !crate::lp::presolve::DefaultPresolve::shipped().exempts_doubletons(),
            )))
        },
    },
    Flag {
        long: "presolve-implied-free-per-side",
        key: Some("lp.simplex.presolve.implied.free"),
        group: group::PRESOLVE,
        help: "When a substitution pivot counts as implied free: on each side separately, or only \
               when both sides are implied",
        common: false,
        shape: Shape::Value {
            name: "per_side|two_sided",
            choices: &[&["per_side"], &["two_sided"]],
            set: |s, v| {
                s.presolve_flags.implied_free_per_side = Some(v == "per_side");
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let per_side = s.presolve_flags.implied_free_per_side.unwrap_or_else(|| {
                crate::lp::presolve::DefaultPresolve::shipped().implied_free_by_side()
            });
            Some(if per_side { "per_side" } else { "two_sided" }.to_string())
        },
    },
    Flag {
        long: "presolve-implied-width-bar",
        key: Some("lp.simplex.presolve.implied.width_bar"),
        group: group::PRESOLVE,
        help: "Do not tighten a one-sided column into a box wider than W",
        common: false,
        shape: Shape::Value {
            name: "W",
            choices: &[],
            set: |s, v| {
                s.presolve_flags.implied_width_bar = Some(if v.eq_ignore_ascii_case("off") {
                    None
                } else {
                    Some(positive_finite(v).map_err(|e| format!("{e}, or `off`"))?)
                });
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(opt_f64_str(
                s.presolve_flags.implied_width_bar.unwrap_or_else(|| {
                    crate::lp::presolve::DefaultPresolve::shipped().implied_width_bar
                }),
            ))
        },
    },
    choice_shipped!(
        "presolve-drain",
        Some("lp.simplex.presolve.drain"),
        group::PRESOLVE,
        "How the multi-substitution drain resumes: from its cursor or from row 0",
        presolve_flags.drain,
        crate::lp::presolve::DefaultPresolve::shipped().drain_cursor,
        [
            "cursor" => Some(true),
            "rescan" => Some(false),
        ]
    ),
    choice_shipped!(
        "presolve-revert-sub",
        Some("lp.simplex.presolve.aggregator.revert_sub"),
        group::PRESOLVE,
        "Substitutions per pass on the aggregator gate's revert path",
        presolve_flags.revert_sub,
        crate::lp::presolve::DefaultPresolve::shipped().revert_multi_sub,
        [
            "multi" => Some(true),
            "single" => Some(false),
        ]
    ),
    on_off_shipped!(
        "presolve-parallel-rows",
        Some("lp.simplex.presolve.parallel_rows"),
        group::PRESOLVE,
        "Merge parallel rows, inequalities included",
        presolve_flags.parallel_rows,
        crate::lp::presolve::DefaultPresolve::shipped().parallel_rows
    ),
    on_off_shipped!(
        "presolve-dup-cols",
        Some("lp.simplex.presolve.dup_cols"),
        group::PRESOLVE,
        "Merge duplicate columns",
        presolve_flags.dup_cols,
        crate::lp::presolve::DefaultPresolve::shipped().dup_cols
    ),
    on_off_shipped!(
        "presolve-absorb-slack",
        Some("lp.simplex.presolve.absorb_slack"),
        group::PRESOLVE,
        "Absorb zero-cost singleton columns into their row's bounds",
        presolve_flags.absorb_slack,
        crate::lp::presolve::DefaultPresolve::shipped().absorb_slack_cols
    ),
    choice_shipped!(
        "presolve-propagation",
        Some("lp.simplex.presolve.propagation"),
        group::PRESOLVE,
        "Bound propagation in each presolve pass: one sweep over the rows, or sweeps until none \
         tightens a bound",
        presolve_flags.propagation_fixpoint,
        crate::lp::presolve::DefaultPresolve::shipped().propagation_fixpoint,
        [
            "once" => Some(false),
            "fixpoint" => Some(true),
        ]
    ),
    on_off_shipped!(
        "presolve-dominated-cols",
        Some("lp.simplex.presolve.dominated_cols"),
        group::PRESOLVE,
        "Fix dominated columns at the bound their cost prefers",
        presolve_flags.dominated_cols,
        crate::lp::presolve::DefaultPresolve::shipped().dominated_cols
    ),
    on_off_shipped!(
        "presolve-free-singleton",
        Some("lp.simplex.presolve.free_singleton"),
        group::PRESOLVE,
        "Substitute out implied-free singleton columns",
        presolve_flags.free_singleton,
        crate::lp::presolve::DefaultPresolve::shipped().free_singleton
    ),
    choice_shipped!(
        "presolve-implied-layer",
        Some("lp.simplex.presolve.implied.layer"),
        group::PRESOLVE,
        "Keep propagation-derived column bounds in a separate layer instead of writing them \
         into the model",
        presolve_flags.implied_layer,
        crate::lp::presolve::DefaultPresolve::shipped().implied_layer,
        [
            "off" => Some(ImpliedLayer::Off),
            "admit" => Some(ImpliedLayer::Admit),
            "full" => Some(ImpliedLayer::Full),
        ]
    ),
    on_off_shipped!(
        "presolve-implied-lone-infinite",
        Some("lp.simplex.presolve.implied.lone_infinite"),
        group::PRESOLVE,
        "Record an implied bound even when the column is its row's only unbounded contributor",
        presolve_flags.implied_lone_infinite,
        crate::lp::presolve::DefaultPresolve::shipped().implied_lone_infinite
    ),
    Flag {
        long: "presolve-dual-pin",
        key: Some("lp.simplex.presolve.dual_pin"),
        group: group::PRESOLVE,
        help: "Turn rows whose dual is provably one-signed into equations: never, on the first \
               presolve pass, or on every pass",
        common: false,
        shape: Shape::Value {
            name: "off|first_pass|every_pass",
            choices: &[&["off"], &["first_pass"], &["every_pass"]],
            set: |s, v| {
                s.presolve_flags.dual_pin = Some(v != "off");
                if v != "off" {
                    s.presolve_flags.dual_pin_all_passes = Some(v == "every_pass");
                }
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let shipped = crate::lp::presolve::DefaultPresolve::shipped();
            let on = s
                .presolve_flags
                .dual_pin
                .unwrap_or_else(|| shipped.pins_duals());
            let every = s
                .presolve_flags
                .dual_pin_all_passes
                .unwrap_or_else(|| shipped.pins_duals_every_pass());
            Some(
                match (on, every) {
                    (false, _) => "off",
                    (true, false) => "first_pass",
                    (true, true) => "every_pass",
                }
                .to_string(),
            )
        },
    },
    // ------------------------------------------------------------------------------------ DSE
    choice!(
        "dse-abandon",
        Some("lp.simplex.method.dual.pricing.steepest.fallback"),
        group::DSE,
        "What steepest edge falls back to for the rest of the solve once its extra solve stops \
         paying for itself: nothing, or Devex",
        opts.dual.dse.abandon,
        ["off" => false, "devex" => true]
    ),
    toggle!(
        "dse-exact-on-accept",
        Some("lp.simplex.method.dual.pricing.steepest.exact_on_accept"),
        group::DSE,
        "Replace the accepted leaving row's weight by its exact value before the update uses it",
        opts.dual.dse.exact_on_accept
    ),
    toggle!(
        "dse-smart-refresh",
        Some("lp.simplex.method.dual.pricing.steepest.smart_refresh"),
        group::DSE,
        "Recompute the weights exactly on divergence, periodically, and on refactorization",
        opts.dual.dse.smart_refresh
    ),
    toggle!(
        "dse-sustain",
        Some("lp.simplex.method.dual.pricing.steepest.sustain"),
        group::DSE,
        "Keep the updated weights across refactorizations instead of recomputing them",
        opts.dual.dse.sustain
    ),
    Flag {
        long: "dse-recompute-interval",
        key: Some("lp.simplex.method.dual.pricing.steepest.recompute_interval"),
        group: group::DSE,
        help: "Also recompute every weight exactly every N pivots (a measurement probe); `off` adds \
               no periodic recompute",
        common: false,
        shape: Shape::Value {
            name: "N|off",
            choices: &[],
            set: |s, v| {
                s.opts.dual.dse.recompute_interval = if v.eq_ignore_ascii_case("off") {
                    None
                } else {
                    Some(positive_int(v).map_err(|e| format!("{e}, or `off`"))?)
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.opts
                    .dual
                    .dse
                    .recompute_interval
                    .map_or_else(|| "off".to_string(), |n| n.to_string()),
            )
        },
    },
    Flag {
        long: "dse-accept-ratio",
        key: Some("lp.simplex.method.dual.pricing.steepest.accept_ratio"),
        group: group::DSE,
        help: "Accept an updated weight when it is within this ratio of the exact one",
        common: false,
        shape: Shape::Value {
            name: "F",
            choices: &[],
            set: |s, v| {
                s.opts.dual.dse.accept_ratio = Some(positive_finite(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let r = s
                .opts
                .dual
                .dse
                .accept_ratio
                .unwrap_or(simplex::DSE_ACCEPT_RATIO);
            Some(format!("{r:?}"))
        },
    },
    Flag {
        long: "dse-divergence-max",
        key: Some("lp.simplex.method.dual.pricing.steepest.divergence_max"),
        group: group::DSE,
        help: "Recompute the weights exactly once they diverge by more than ratio R; `off` never \
               does",
        common: false,
        shape: Shape::Value {
            name: "R|off",
            choices: &[],
            set: |s, v| {
                s.opts.dual.dse.divergence_max = if v.eq_ignore_ascii_case("off") {
                    Some(f64::INFINITY)
                } else {
                    match v.parse::<f64>() {
                        Ok(r) if r > 1.0 => Some(r),
                        _ => return Err("wants a ratio > 1, or `off`".to_string()),
                    }
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let r = s
                .opts
                .dual
                .dse
                .divergence_max
                .unwrap_or(simplex::DSE_DIVERGENCE_RATIO_MAX);
            Some(if r.is_finite() {
                format!("{r:?}")
            } else {
                "off".to_string()
            })
        },
    },
    Flag {
        long: "dse-max-rechoose-per-m",
        key: Some("lp.simplex.method.dual.pricing.steepest.max_rechoose_per_row"),
        group: group::DSE,
        help: "Cap the leaving-row re-choices at N times the row count",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.opts.dual.dse.max_rechoose_per_row = Some(positive_int(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let n = s
                .opts
                .dual
                .dse
                .max_rechoose_per_row
                .unwrap_or(simplex::DSE_MAX_RECHOOSE_PER_M);
            Some(n.to_string())
        },
    },
    Flag {
        long: "dse-sustain-min-rows",
        key: Some("lp.simplex.method.dual.pricing.steepest.sustain_min_rows"),
        group: group::DSE,
        help: "Row count below which `sustain` stays inactive; 0 keeps it always active",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.opts.dual.dse.sustain_min_rows = Some(parse(v, "a non-negative integer")?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let n = s
                .opts
                .dual
                .dse
                .sustain_min_rows
                .unwrap_or(simplex::DSE_SUSTAIN_MIN_ROWS);
            Some(n.to_string())
        },
    },
    Flag {
        long: "dse-recompute-batched",
        key: Some("lp.simplex.method.dual.pricing.steepest.recompute"),
        group: group::DSE,
        help: "How the weights are recomputed exactly: with the blocked row-norms kernel, with \
               one solve per row, or chosen per model",
        common: false,
        shape: Shape::Value {
            name: "batched|per_row|auto",
            choices: &[&["batched"], &["per_row"], &["auto"]],
            set: |s, v| {
                if v == "auto" {
                    s.opts.adaptive_dse_batch = Some(true);
                    s.dse_explicit = false;
                } else {
                    s.dse_recompute_batched = v == "batched";
                    // A fixed choice is the decision the per-model route would take.
                    s.dse_explicit = true;
                }
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                if s.opts.adaptive_dse_batch == Some(true) && !s.dse_explicit {
                    "auto"
                } else if s.dse_recompute_batched {
                    "batched"
                } else {
                    "per_row"
                }
                .to_string(),
            )
        },
    },
    Flag {
        long: "dse-batch-tile",
        key: Some("lp.simplex.method.dual.pricing.steepest.batch_tile"),
        group: group::DSE,
        help: "Right-hand sides per pass of the blocked kernel (dispatched over 4, 8, 16, 32, 64)",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.dse_batch_tile = Some(positive_int(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.dse_batch_tile
                    .unwrap_or_else(|| crate::lp::basis::SparseLu::shipped().dse_batch_tile)
                    .to_string(),
            )
        },
    },
    toggle!(
        "dse-sweep-sparse",
        Some("lp.simplex.method.dual.pricing.steepest.sweep_sparse"),
        group::DSE,
        "Update only the weights on the entering column's support instead of all rows",
        opts.steepest_sweep_sparse
    ),
    // ------------------------------------------------------------------------------ Ratio test
    toggle!(
        "bound-flip-ratio",
        Some("lp.simplex.method.dual.ratio_test.long_step"),
        group::RATIO,
        "The long-step (bound-flipping) ratio test",
        opts.dual.ratio.bound_flip
    ),
    Flag {
        long: "dual-pivot-growth",
        key: Some("lp.simplex.method.dual.ratio_test.pivot_growth"),
        group: group::RATIO,
        help: "Harris-style tolerance band that prefers large pivots (e.g. 1e-2)",
        common: false,
        shape: Shape::Value {
            name: "F",
            choices: &[],
            set: |s, v| {
                s.opts.dual.ratio.pivot_growth = match v.parse::<f64>() {
                    Ok(t) if t >= 0.0 && t.is_finite() => Some(t),
                    _ => return Err("wants a non-negative, finite number".to_string()),
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| opt_f64(s.opts.dual.ratio.pivot_growth),
    },
    Flag {
        long: "dual-small-pivot-rel",
        key: Some("lp.simplex.method.dual.ratio_test.small_pivot_rel"),
        group: group::RATIO,
        help: "Refuse a pivot smaller than this fraction of the row's largest entry; `off` \
               disables the check",
        common: false,
        shape: Shape::Value {
            name: "F|off",
            choices: &[],
            set: |s, v| {
                s.opts.dual.ratio.small_pivot_rel = if v == "off" {
                    None
                } else {
                    Some(positive_finite(v).map_err(|e| format!("{e}, or `off`"))?)
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| opt_f64(s.opts.dual.ratio.small_pivot_rel),
    },
    toggle!(
        "dual-movability-screen",
        Some("lp.simplex.method.dual.ratio_test.movability_screen"),
        group::RATIO,
        "Exclude fixed nonbasic columns from the ratio test",
        opts.dual.ratio.movability_screen
    ),
    switch!(
        "dual-crossing-cap",
        Some("lp.simplex.method.dual.ratio_test.crossing_cap"),
        group::RATIO,
        "On a wide tie, limit how far a candidate may cross its sign by the tolerance left",
        opts.dual.ratio.crossing_cap
    ),
    toggle!(
        "",
        Some("lp.simplex.method.dual.ratio_test.unresolved_pivot"),
        group::RATIO,
        "Refuse a pivot that is below the resolution of its entering column",
        opts.dual.ratio.unresolved_pivot
    ),
    toggle!(
        "bfrt-g1-absorb-skip",
        Some("lp.simplex.method.dual.ratio_test.absorb.first_group_before_sort"),
        group::RATIO,
        "Decide the first breakpoint group's absorption stop before sorting the breakpoints",
        opts.dual.ratio.absorb_first_group_before_sort
    ),
    toggle!(
        "bfrt-flip-sparse",
        Some("lp.simplex.method.dual.ratio_test.flip_sparse"),
        group::RATIO,
        "Solve for the bound flips' effect sparsely instead of with a dense solve",
        opts.long_step_flip_sparse
    ),
    toggle!(
        "dual-absorb-crossings",
        Some("lp.simplex.method.dual.ratio_test.absorb.crossings"),
        group::RATIO,
        "Shift a boxed column's cost back to zero when its reduced cost crosses sign within \
         tolerance",
        opts.dual.absorb_crossings
    ),
    choice!(
        "dual-absorb-gate",
        Some("lp.simplex.method.dual.ratio_test.absorb.gate"),
        group::RATIO,
        "When crossing absorption runs: always, or only after a recompute flips more \
         columns than it has pivots",
        opts.dual.absorb_gate,
        [
            "always" => simplex::AbsorbGate::Always,
            "storm" => simplex::AbsorbGate::AfterStorm,
        ]
    ),
    switch!(
        "dual-absorb-once",
        Some("lp.simplex.method.dual.ratio_test.absorb.once"),
        group::RATIO,
        "Absorb each boxed column at most once between recomputes",
        opts.dual.absorb_once
    ),
    switch!(
        "dual-absorb-bounded",
        Some("lp.simplex.method.dual.ratio_test.absorb.bounded"),
        group::RATIO,
        "Absorb a boxed column only while its accumulated shift stays within the optimality \
         tolerance",
        opts.dual.absorb_bounded
    ),
    toggle!(
        "dual-absorb-collect-sparse",
        Some("lp.simplex.method.dual.ratio_test.absorb.collect_sparse"),
        group::RATIO,
        "Collect absorption candidates during the sparse update instead of walking the whole \
         support",
        opts.dual.absorb_collect_sparse
    ),
    Flag {
        long: "dual-positive-edge",
        key: Some("lp.simplex.method.dual.ratio_test.positive_edge"),
        group: group::RATIO,
        help: "Prefer leaving rows whose step is non-degenerate among near-ties (positive edge), \
               by the preference factor PSI in (0, 1]; `off` turns the preference off",
        common: false,
        shape: Shape::Value {
            name: "PSI|off",
            choices: &[],
            set: |s, v| {
                if v.eq_ignore_ascii_case("off") {
                    s.opts.dual.positive_edge.enabled = false;
                    return Ok(());
                }
                match v.parse::<f64>() {
                    Ok(psi) if psi > 0.0 && psi <= 1.0 => {
                        s.opts.dual.positive_edge.enabled = true;
                        s.opts.dual.positive_edge.psi = Some(psi);
                        Ok(())
                    }
                    _ => Err("wants a factor in (0, 1], or `off`".to_string()),
                }
            },
        },
        negate: None,
        default: |s| {
            let pe = &s.opts.dual.positive_edge;
            if !pe.enabled {
                return Some("off".to_string());
            }
            pe.psi.map(|f| format!("{f:?}"))
        },
    },
    // ------------------------------------------------------------------------------ Perturbation
    switch!(
        "dual-perturb",
        Some("lp.simplex.method.dual.perturbation.enabled"),
        group::PERTURB,
        "Perturb the costs against degeneracy",
        opts.dual.perturb
    ),
    toggle!(
        "dual-perturb-bound-flip",
        Some("lp.simplex.method.dual.perturbation.on_boundflip_phase1"),
        group::PERTURB,
        "Also perturb on the bound-flip phase-1 path",
        opts.dual.perturb_on_boundflip_phase1
    ),
    toggle!(
        "dual-perturb-before-phase1",
        Some("lp.simplex.method.dual.perturbation.before_phase1"),
        group::PERTURB,
        "Perturb before phase 1 and carry the perturbation through, instead of at the handoff",
        opts.dual.perturb_before_phase1
    ),
    toggle!(
        "dual-perturb-warm-entry",
        Some("lp.simplex.method.dual.perturbation.warm_entry"),
        group::PERTURB,
        "Perturb every warm re-solve at entry, including near-optimal ones",
        opts.dual.perturb_warm_at_entry
    ),
    choice!(
        "dual-perturb-scope",
        Some("lp.simplex.method.dual.perturbation.scope"),
        group::PERTURB,
        "Which costs are perturbed: nonbasic columns only, or every column",
        opts.dual.perturb_scope,
        [
            "nonbasic" => simplex::PerturbScope::Nonbasic,
            "all" => simplex::PerturbScope::All,
        ]
    ),
    Flag {
        long: "dual-perturb-multiplier",
        key: Some("lp.simplex.method.dual.perturbation.multiplier"),
        group: group::PERTURB,
        help: "Scale the perturbation's magnitude by F",
        common: false,
        shape: Shape::Value {
            name: "F",
            choices: &[],
            set: |s, v| {
                s.opts.dual.perturb_multiplier = positive_finite(v)?;
                Ok(())
            },
        },
        negate: None,
        default: |s| Some(format!("{:?}", s.opts.dual.perturb_multiplier)),
    },
    // ----------------------------------------------------------------------------------- Phase 1
    choice!(
        "phase1-strategy",
        Some("lp.simplex.method.dual.phase1.boundflip.pace"),
        group::PHASE1,
        "How early bound-flip phase 1 abandons a degenerate loop for the cost-shift \
         fallback",
        opts.boundflip_pace,
        [
            "conservative" => simplex::Phase1Strategy::Conservative,
            "adaptive" => simplex::Phase1Strategy::Adaptive,
        ]
    ),
    toggle!(
        "phase1-stall-budget",
        Some("lp.simplex.method.dual.phase1.stall_budget"),
        group::PHASE1,
        "Abandon a stalled phase 1 early",
        opts.phase1_stall_budget
    ),
    toggle!(
        "phase1-seat-resync",
        Some("lp.simplex.method.dual.phase1.boundflip.seat_resync"),
        group::PHASE1,
        "Resynchronize the basic solution when phase 1 reseats its synthetic bounds",
        opts.boundflip_seat_resync
    ),
    toggle!(
        "phase1-strip-recompute",
        Some("lp.simplex.method.dual.phase1.costshift.strip_recompute"),
        group::PHASE1,
        "Recompute the reduced costs after a phase-1 round strips its cost shifts",
        opts.costshift_strip_recompute
    ),
    toggle!(
        "phase1-pace-check",
        Some("lp.simplex.method.dual.phase1.pace_check"),
        group::PHASE1,
        "Check phase 1's progress rate after the handoff",
        opts.phase1_pace_check
    ),
    toggle!(
        "phase1-pace-peak-arming",
        Some("lp.simplex.method.dual.phase1.pace_peak_arming"),
        group::PHASE1,
        "Arm the pace check's window at the infeasibility peak",
        opts.phase1_pace_peak_arming
    ),
    Flag {
        long: "phase1-route-shift-share",
        key: Some("lp.simplex.method.dual.phase1.auto.shift_share"),
        group: group::PHASE1,
        help: "The `auto` phase 1 shifts costs when at most this share of the cold start's dual \
               infeasibilities can be shifted, and flips bounds otherwise; `off` until set",
        common: false,
        shape: Shape::Value {
            name: "F|off",
            choices: &[],
            set: |s, v| {
                s.phase1_auto_share = if v.eq_ignore_ascii_case("off") {
                    None
                } else {
                    Some(fraction(v)?)
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| opt_f64(s.phase1_auto_share),
    },
    toggle!(
        "costshift-dual-strip",
        Some("lp.simplex.method.dual.phase1.costshift.strip"),
        group::PHASE1,
        "Strip cost-shift phase 1's shifts on the dual side before the primal cleanup",
        opts.costshift_strip
    ),
    // ----------------------------------------------------------------------------------- CHUZR
    toggle!(
        "primal-fixed-screen",
        Some("lp.simplex.method.primal.fixed_screen"),
        group::CHUZR,
        "Never price a fixed nonbasic column as an entering candidate in the primal",
        opts.primal_fixed_screen
    ),
    toggle!(
        "primal-perturb-at-entry",
        Some("lp.simplex.method.primal.perturb_at_entry"),
        group::CHUZR,
        "Widen the primal simplex's basic bounds when phase 2 starts, not only after a \
         degenerate stall",
        opts.primal_perturb_at_entry
    ),
    toggle!(
        "primal-price-maintained",
        Some("lp.simplex.method.primal.price_maintained"),
        group::CHUZR,
        "Price the primal simplex from maintained reduced costs and an infeasibility list \
         instead of recomputing every reduced cost each pivot",
        opts.primal_price_maintained
    ),
    toggle!(
        "price-accumulate",
        Some("lp.simplex.method.dual.price_accumulate"),
        group::CHUZR,
        "Build the pivot row by row-wise accumulation, sweeping columns only when it is dense",
        opts.price_accumulate
    ),
    Flag {
        long: "slipstream",
        key: Some("lp.simplex.method.dual.slipstream.mode"),
        group: group::CHUZR,
        help: "The slipstream configuration, sparse row choice and sparse basic-solution update: \
               off (both at their defaults), engaged by model size, or on every model",
        common: false,
        shape: Shape::Value {
            name: "off|by_size|always",
            choices: &[&["off"], &["by_size"], &["always"]],
            set: |s, v| {
                let defaults = simplex::Options::default();
                s.slipstream = v != "off";
                s.opts.slipstream_candidate_set = s.slipstream || defaults.slipstream_candidate_set;
                s.opts.slipstream_sparse_basic_update =
                    s.slipstream || defaults.slipstream_sparse_basic_update;
                s.opts.slipstream_by_size = v == "by_size";
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                if !s.slipstream {
                    "off"
                } else if s.opts.slipstream_by_size {
                    "by_size"
                } else {
                    "always"
                }
                .to_string(),
            )
        },
    },
    Flag {
        long: "chuzr-set",
        key: Some("lp.simplex.method.dual.slipstream.candidate_set"),
        group: group::CHUZR,
        help: "Choose the leaving row from an index-driven candidate set: on, off, or as the \
               slipstream mode decides",
        common: false,
        shape: Shape::Value {
            name: "on|off|auto",
            choices: &[&["on"], &["off"], &["auto"]],
            set: |s, v| {
                s.candidate_set_pinned = v != "auto";
                if s.candidate_set_pinned {
                    s.opts.slipstream_candidate_set = v == "on";
                }
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(if s.candidate_set_pinned {
                on_off(s.opts.slipstream_candidate_set)
            } else {
                "auto".to_string()
            })
        },
    },
    Flag {
        long: "xfold-sparse",
        key: Some("lp.simplex.method.dual.slipstream.sparse_basic_update"),
        group: group::CHUZR,
        help: "Update the basic solution along the entering column's support instead of every \
               row: on, off, or as the slipstream mode decides",
        common: false,
        shape: Shape::Value {
            name: "on|off|auto",
            choices: &[&["on"], &["off"], &["auto"]],
            set: |s, v| {
                s.sparse_x_fold_pinned = v != "auto";
                if s.sparse_x_fold_pinned {
                    s.opts.slipstream_sparse_basic_update = v == "on";
                }
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(if s.sparse_x_fold_pinned {
                on_off(s.opts.slipstream_sparse_basic_update)
            } else {
                "auto".to_string()
            })
        },
    },
    toggle!(
        "chuzr-cutoff-list",
        Some("lp.simplex.method.dual.row_choice.cutoff_list"),
        group::CHUZR,
        "Keep a merit-cutoff list of leaving-row candidates instead of sweeping every row",
        opts.row_choice_cutoff_list
    ),
    toggle!(
        "chuzr-list-lean",
        Some("lp.simplex.method.dual.row_choice.lean_list"),
        group::CHUZR,
        "The lean cutoff list: epoch refreshes, ties by lowest index, a sorted reserve",
        opts.row_choice_lean_list
    ),
    choice!(
        "chuzr-sweep",
        Some("lp.simplex.method.dual.row_choice.sweep"),
        group::CHUZR,
        "How the full leaving-row sweep reads infeasibilities: maintained, or gathered \
         each pass",
        opts.row_choice_sweep,
        [
            "gather" => simplex::ChuzrSweep::Gather,
            "maintained" => simplex::ChuzrSweep::Maintained,
        ]
    ),
    // ------------------------------------------------------------------------------ Factorization
    Flag {
        long: "factorize-backend",
        key: Some("lp.simplex.factorization.use"),
        group: group::FACTOR,
        help: "The kernel that factorizes the basis from scratch; the alternatives to the \
               default are older and much slower",
        common: false,
        shape: Shape::Value {
            name: "bump|markowitz|flat_csc",
            choices: &[&["bump"], &["markowitz"], &["flat_csc"]],
            set: |s, v| {
                if SparseLu::new(1).invert_backend(v).is_none() {
                    return Err("is not a known backend".to_string());
                }
                s.factorize_backend = Some(v.to_string());
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.factorize_backend
                    .clone()
                    .unwrap_or_else(|| SparseLu::new(1).invert_backend_name().to_string()),
            )
        },
    },
    Flag {
        long: "markowitz-limit",
        key: Some("lp.simplex.factorization.markowitz_limit"),
        group: group::FACTOR,
        help: "Cap the Markowitz pivot search at N candidates; `exact` searches them all",
        common: false,
        shape: Shape::Value {
            name: "N|exact",
            choices: &[],
            set: |s, v| {
                s.markowitz_limit = if v == "exact" {
                    Some(None)
                } else {
                    Some(Some(
                        positive_int(v).map_err(|e| format!("{e} or `exact`"))?,
                    ))
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let limit = s
                .markowitz_limit
                .unwrap_or_else(|| crate::lp::basis::SparseLu::shipped().search_limit);
            Some(limit.map_or_else(|| "exact".to_string(), |n| n.to_string()))
        },
    },
    toggle!(
        "",
        Some("lp.simplex.factorization.rebuild.on_drift"),
        group::FACTOR,
        "Rebuild the factorization when the periodic x_B resync measures drift above the quiet \
         bar, and raise the eta-count cap to a memory guard",
        opts.rebuild_on_drift
    ),
    toggle!(
        "",
        Some("lp.simplex.factorization.rebuild.amortized_clock"),
        group::FACTOR,
        "Run an eta chain past the count budget while the update part's solve work since the \
         last rebuild is below the rebuild's own cost, up to a memory guard",
        opts.rebuild_amortized_clock
    ),
    Flag {
        long: "",
        key: Some("lp.simplex.factorization.rebuild.work_clock"),
        group: group::FACTOR,
        help: "Rebuild the factorization once the solves' visited nodes since the last rebuild \
               exceed RHO times the factor's nonzeros; `off` disarms it",
        common: false,
        shape: Shape::Value {
            name: "RHO|off",
            choices: &[],
            set: |s, v| {
                s.opts.rebuild_work_clock = if v.eq_ignore_ascii_case("off") {
                    None
                } else {
                    Some(positive_finite(v).map_err(|e| format!("{e}, or `off`"))?)
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| Some(opt_f64_str(s.opts.rebuild_work_clock)),
    },
    Flag {
        long: "eta-budget",
        key: Some("lp.simplex.factorization.rebuild.eta_budget"),
        group: group::FACTOR,
        help: "Refactorize after at most K basis updates",
        common: false,
        shape: Shape::Value {
            name: "K",
            choices: &[],
            set: |s, v| {
                s.eta_budget = Some(positive_int(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.eta_budget
                    .unwrap_or_else(|| crate::lp::basis::SparseLu::shipped().eta_budget)
                    .to_string(),
            )
        },
    },
    Flag {
        long: "refactor-clock",
        key: Some("lp.simplex.factorization.rebuild.fill_clock"),
        group: group::FACTOR,
        help: "Also refactorize once the update's fill exceeds A times the factor's; `off` \
               disarms it, and `auto` chooses the clock per model",
        common: false,
        shape: Shape::Value {
            name: "A|off|auto",
            choices: &[],
            set: |s, v| {
                if v.eq_ignore_ascii_case("auto") {
                    s.refactor_clock = None;
                    s.opts.adaptive_refactor_clock = Some(true);
                    return Ok(());
                }
                s.refactor_clock = if v.eq_ignore_ascii_case("off") {
                    Some(None)
                } else {
                    Some(Some(
                        positive_finite(v).map_err(|e| format!("{e}, or `off`"))?,
                    ))
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            if s.opts.adaptive_refactor_clock == Some(true) && s.refactor_clock.is_none() {
                return Some("auto".to_string());
            }
            Some(opt_f64_str(s.refactor_clock.unwrap_or_else(|| {
                crate::lp::basis::SparseLu::shipped().refactor_clock
            })))
        },
    },
    Flag {
        long: "ft-scheme",
        key: Some("lp.simplex.factorization.update.scheme"),
        group: group::FACTOR,
        help: "How each pivot updates the factorization; `auto` chooses the scheme per model, and \
               the refactorization clock with it when `rebuild.fill_clock` is unset",
        common: false,
        shape: Shape::Value {
            name: "carry|append|packed|auto",
            choices: &[&["carry"], &["append"], &["packed"], &["auto"]],
            set: |s, v| {
                if v == "auto" {
                    s.opts.adaptive_ft_chain = Some(true);
                    s.ft_scheme_explicit = false;
                    return Ok(());
                }
                s.ft_scheme_explicit = true;
                (s.opts.ft_scheme_append, s.opts.ft_scheme_packed) = match v {
                    "append" => (true, false),
                    "packed" => (false, true),
                    _ => (false, false),
                };
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            if s.opts.adaptive_ft_chain == Some(true) && !s.ft_scheme_explicit {
                return Some("auto".to_string());
            }
            Some(
                match (s.opts.ft_scheme_append, s.opts.ft_scheme_packed) {
                    (true, _) => "append",
                    (false, true) => "packed",
                    (false, false) => "carry",
                }
                .to_string(),
            )
        },
    },
    toggle!(
        "ft-update-column-u",
        Some("lp.simplex.factorization.update.column_driven.enabled"),
        group::FACTOR,
        "Column-driven delete bookkeeping in the factor update; `false` also turns off its anchored \
         store and its consumption guard",
        opts.column_driven_update
    ),
    Flag {
        long: "adj-guard-consumption",
        key: Some("lp.simplex.factorization.update.column_driven.consumption_guard"),
        group: group::FACTOR,
        help: "The consumption-aware adjacency guard of the column-driven update",
        common: false,
        shape: Shape::Switch(|s| {
            s.opts.column_driven_consumption_guard = true;
            s.column_driven_part_on = true;
        }),
        negate: Some(|s| s.opts.column_driven_consumption_guard = false),
        default: |s| Some(on_off(s.opts.column_driven_consumption_guard)),
    },
    Flag {
        long: "adj-guard-num",
        key: Some("lp.simplex.factorization.adjacency.guard_num"),
        group: group::FACTOR,
        help: "Numerator of the adjacency guard's ratio",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.adj_guard_num = Some(positive_int(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.adj_guard_num
                    .unwrap_or_else(|| crate::lp::basis::SparseLu::shipped().adj_guard.0)
                    .to_string(),
            )
        },
    },
    Flag {
        long: "adj-guard-den",
        key: Some("lp.simplex.factorization.adjacency.guard_den"),
        group: group::FACTOR,
        help: "Denominator of the adjacency guard's ratio",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.adj_guard_den = Some(positive_int(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.adj_guard_den
                    .unwrap_or_else(|| crate::lp::basis::SparseLu::shipped().adj_guard.1)
                    .to_string(),
            )
        },
    },
    Flag {
        long: "u-anchor",
        key: Some("lp.simplex.factorization.update.column_driven.anchor"),
        group: group::FACTOR,
        help: "The anchored column store of the column-driven update",
        common: false,
        shape: Shape::Switch(|s| {
            s.opts.column_driven_anchor = true;
            s.column_driven_part_on = true;
        }),
        negate: Some(|s| s.opts.column_driven_anchor = false),
        default: |s| Some(on_off(s.opts.column_driven_anchor)),
    },
    toggle!(
        "ft-shift-rides-elim",
        Some("lp.simplex.factorization.shift_in_elimination"),
        group::FACTOR,
        "Append the shifted row from the elimination's own pass instead of a second gather",
        opts.shift_in_elimination
    ),
    toggle!(
        "u-back-colscatter",
        Some("lp.simplex.factorization.u_back_column_scatter"),
        group::FACTOR,
        "Column-scatter back-solve with U",
        opts.u_back_column_scatter
    ),
    Flag {
        long: "u-row-growth",
        key: Some("lp.simplex.factorization.u_row_growth"),
        group: group::FACTOR,
        help: "Growth factor for a relocated row of U, 1 to 8",
        common: false,
        shape: Shape::Value {
            name: "G",
            choices: &[],
            set: |s, v| match v.parse::<u32>() {
                Ok(g) if (1..=8).contains(&g) => {
                    s.u_row_growth = Some(g);
                    Ok(())
                }
                _ => Err("wants an integer in [1, 8]".to_string()),
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.u_row_growth
                    .unwrap_or_else(|| crate::lp::basis::SparseLu::shipped().u_row_growth)
                    .to_string(),
            )
        },
    },
    tristate_shipped!(
        "ft-spike-reuse",
        Some("lp.simplex.factorization.spike.reuse"),
        group::FACTOR,
        "Reuse the entering solve's intermediate result in the factor update",
        ft_spike_reuse,
        crate::lp::basis::SparseLu::shipped().spike_reuse
    ),
    toggle!(
        "ft-spike-reuse-sparse",
        Some("lp.simplex.factorization.spike.reuse_sparse"),
        group::FACTOR,
        "Also reuse it when the entering solve was routed sparse",
        ft_spike_reuse_sparse
    ),
    toggle!(
        "ft-spike-sparse-clear",
        Some("lp.simplex.factorization.spike.sparse_clear"),
        group::FACTOR,
        "Clear only the previous spike's support instead of the whole vector",
        ft_spike_sparse_clear
    ),
    toggle!(
        "ft-spike-scan-sparse",
        Some("lp.simplex.factorization.spike.scan_sparse"),
        group::FACTOR,
        "Walk the spike's support in the update's scans instead of every position",
        ft_spike_scan_sparse
    ),
    toggle!(
        "adj-warm-on-cold",
        Some("lp.simplex.factorization.adjacency.warm_on_cold"),
        group::FACTOR,
        "Rebuild a stale column adjacency at update entry",
        adj_warm_on_cold
    ),
    toggle!(
        "abover-touched-only",
        Some("lp.simplex.factorization.rewrite_touched_rows_only"),
        group::FACTOR,
        "Rewrite only the rows above the update window that change",
        abover_touched_only
    ),
    toggle!(
        "pivot-threshold-escalation",
        Some("lp.simplex.factorization.pivot_threshold_escalation"),
        group::FACTOR,
        "Raise the factorization's pivot threshold when a pivot check fails soon after a rebuild",
        opts.pivot_threshold_escalation
    ),
    tristate_shipped!(
        "invert-single-pass",
        Some("lp.simplex.factorization.invert.single_pass"),
        group::FACTOR,
        "Build the factorization in a single pass",
        invert_single_pass,
        crate::lp::basis::SparseLu::shipped().invert_single_pass
    ),
    tristate_shipped!(
        "invert-persist",
        Some("lp.simplex.factorization.invert.persist"),
        group::FACTOR,
        "Keep the factorization's working storage between rebuilds",
        invert_persist,
        crate::lp::basis::SparseLu::shipped().invert_persist
    ),
    tristate_shipped!(
        "invert-col-repair",
        Some("lp.simplex.factorization.invert.col_repair"),
        group::FACTOR,
        "Repair the elimination's column statistics column-wise",
        invert_col_repair,
        crate::lp::basis::SparseLu::shipped().invert_col_repair
    ),
    // ----------------------------------------------------------------------------------- Solves
    toggle!(
        "ftran-col-routing",
        Some("lp.simplex.solves.ftran_col_routing"),
        group::SOLVES,
        "Route the entering column's solve sparse or dense by its measured density",
        opts.ftran_col_routing
    ),
    toggle!(
        "col-obs-sampled",
        Some("lp.simplex.solves.density_sampling"),
        group::SOLVES,
        "Feed that density estimate from a sample of every dense solve",
        opts.density_sampling
    ),
    toggle!(
        "drift-check-alpha",
        Some("lp.simplex.solves.drift_check"),
        group::SOLVES,
        "Detect numerical drift by comparing the pivot computed row-wise and column-wise",
        opts.drift_check
    ),
    Flag {
        long: "hyper-ftran",
        key: Some("lp.simplex.solves.hyper.ftran"),
        group: group::SOLVES,
        help: "Result density below which a forward solve is routed hyper-sparse",
        common: false,
        shape: Shape::Value {
            name: "D",
            choices: &[],
            set: |s, v| {
                s.hyper_ftran = Some(fraction(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(format!(
                "{:?}",
                s.hyper_ftran
                    .unwrap_or_else(|| crate::lp::basis::SparseLu::shipped().hyper_ftran)
            ))
        },
    },
    Flag {
        long: "hyper-btran",
        key: Some("lp.simplex.solves.hyper.btran"),
        group: group::SOLVES,
        help: "Result density below which a backward solve is routed hyper-sparse",
        common: false,
        shape: Shape::Value {
            name: "D",
            choices: &[],
            set: |s, v| {
                s.hyper_btran = Some(fraction(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(format!(
                "{:?}",
                s.hyper_btran
                    .unwrap_or_else(|| crate::lp::basis::SparseLu::shipped().hyper_btran)
            ))
        },
    },
    Flag {
        long: "hyper-cancel",
        key: Some("lp.simplex.solves.hyper.cancel"),
        group: group::SOLVES,
        help: "Abandon a hyper-sparse solve for the dense one once it reaches this fraction of \
               the rows",
        common: false,
        shape: Shape::Value {
            name: "F|off",
            choices: &[],
            set: |s, v| {
                s.hyper_cancel = Some(fraction_or_off(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            opt_f64(
                s.hyper_cancel
                    .unwrap_or_else(|| SparseLu::new(1).hyper_cancel()),
            )
        },
    },
    Flag {
        long: "hyper-triangle",
        key: Some("lp.simplex.solves.hyper.triangle"),
        group: group::SOLVES,
        help: "Route each triangle of a solve separately above this fraction of the rows",
        common: false,
        shape: Shape::Value {
            name: "F|off",
            choices: &[],
            set: |s, v| {
                s.hyper_triangle = Some(fraction_or_off(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            opt_f64(
                s.hyper_triangle
                    .unwrap_or_else(|| SparseLu::new(1).hyper_triangle()),
            )
        },
    },
    switch!(
        "btran-cost-model",
        Some("lp.simplex.solves.btran_cost_model"),
        group::SOLVES,
        "Route each backward solve sparse or dense by a per-call cost estimate",
        btran_cost_model
    ),
    switch!(
        "recip-pivots",
        Some("lp.simplex.solves.recip_pivots"),
        group::SOLVES,
        "Multiply by stored reciprocal pivots in the triangular solves",
        recip_pivots
    ),
    tristate_shipped!(
        "solve-mark-walk",
        Some("lp.simplex.solves.mark_walk"),
        group::SOLVES,
        "Order a sparse solve's reached set by a mark walk instead of a sort",
        solve_mark_walk,
        crate::lp::basis::SparseLu::shipped().mark_walk
    ),
    tristate_shipped!(
        "solve-reach-in-place",
        Some("lp.simplex.solves.reach_in_place"),
        group::SOLVES,
        "Run a sparse solve's reachability search in place",
        solve_reach_in_place,
        crate::lp::basis::SparseLu::shipped().reach_in_place
    ),
    tristate_shipped!(
        "solve-key-order",
        Some("lp.simplex.solves.key_order"),
        group::SOLVES,
        "Solve a sparse solve's legs in the order their nodes are reached, without a reachability pass",
        solve_key_order,
        crate::lp::basis::SparseLu::shipped().key_order
    ),
    tristate_shipped!(
        "dense-solve-lean",
        Some("lp.simplex.solves.dense_lean"),
        group::SOLVES,
        "Let a dense forward solve touch only the entries that carry a value",
        dense_solve_lean,
        crate::lp::basis::SparseLu::shipped().dense_lean
    ),
    // ----------------------------------------------------------------------------------- Resync
    Flag {
        long: "xb-resync-margin",
        key: Some("lp.simplex.resync.margin.pivots"),
        group: group::RESYNC,
        help: "Recompute the basic solution on each of the last K pivots before a forced \
               refactorization; `off` never does",
        common: false,
        shape: Shape::Value {
            name: "K|off",
            choices: &[],
            set: |s, v| {
                let v = if v.eq_ignore_ascii_case("off") {
                    "0"
                } else {
                    v
                };
                s.opts.resync_margin_pivots = Some(parse(v, "a positive integer, or `off`")?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                match s
                    .opts
                    .resync_margin_pivots
                    .unwrap_or(simplex::XB_RESYNC_MARGIN)
                {
                    0 => "off".to_string(),
                    k => k.to_string(),
                },
            )
        },
    },
    Flag {
        long: "xb-resync-period",
        key: Some("lp.simplex.resync.period.pivots"),
        group: group::RESYNC,
        help: "Recompute the basic solution every K pivots; `off` never does",
        common: false,
        shape: Shape::Value {
            name: "K|off",
            choices: &[],
            set: |s, v| {
                let v = if v.eq_ignore_ascii_case("off") {
                    "0"
                } else {
                    v
                };
                s.opts.resync_period_pivots = Some(parse(v, "a positive integer, or `off`")?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                match s
                    .opts
                    .resync_period_pivots
                    .unwrap_or(simplex::XB_RESYNC_PERIOD)
                {
                    0 => "off".to_string(),
                    k => k.to_string(),
                },
            )
        },
    },
    toggle!(
        "xb-resync-adaptive",
        Some("lp.simplex.resync.margin.adaptive"),
        group::RESYNC,
        "Fire the long-chain resync on the drift its last firing corrected, not on position",
        opts.resync_margin_adaptive
    ),
    toggle!(
        "xb-periodic-adaptive",
        Some("lp.simplex.resync.period.adaptive"),
        group::RESYNC,
        "The same rule for the periodic resync",
        opts.resync_period_adaptive
    ),
    Flag {
        long: "xb-adaptive-quiet-fraction",
        key: Some("lp.simplex.resync.quiet_share"),
        group: group::RESYNC,
        help: "Fraction of the feasibility tolerance below which a resync counts as quiet",
        common: false,
        shape: Shape::Value {
            name: "F",
            choices: &[],
            set: |s, v| {
                s.opts.resync_quiet_share = Some(positive_finite(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            let f = s
                .opts
                .resync_quiet_share
                .unwrap_or(simplex::XB_ADAPTIVE_QUIET_FRACTION);
            Some(format!("{f:?}"))
        },
    },
    Flag {
        long: "xb-adaptive-skip-cap",
        key: Some("lp.simplex.resync.skip_cap"),
        group: group::RESYNC,
        help: "Longest run of skipped resyncs the adaptive backoff allows",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.opts.resync_skip_cap = Some(parse(v, "a non-negative integer")?);
                Ok(())
            },
        },
        negate: None,
        default: |s| {
            Some(
                s.opts
                    .resync_skip_cap
                    .unwrap_or(simplex::XB_ADAPTIVE_SKIP_CAP)
                    .to_string(),
            )
        },
    },
    // --------------------------------------------------------------------------------- Adaptive
    // ------------------------------------------------------------------------------------- Dive
    Flag {
        long: "dive",
        key: None,
        group: group::DIVE,
        help: "After the root solve, re-solve each node in PATH (lines of `col lo hi` bounds) \
               warm from the previous one; needs lp.simplex.presolve.mode = off and the dual driver",
        common: false,
        shape: Shape::Value {
            name: "PATH",
            choices: &[],
            set: |s, v| {
                s.dive = Some(v.to_string());
                Ok(())
            },
        },
        negate: None,
        default: |s| Some(s.dive.clone().unwrap_or_else(|| "none".to_string())),
    },
    toggle!(
        "reopt-handle",
        Some("lp.simplex.dive.handle"),
        group::DIVE,
        "Re-solve dive nodes on one persistent solver instead of a fresh one per node",
        reopt_handle
    ),
    choice!(
        "reopt-edge-weight",
        Some("lp.simplex.dive.edge_weight"),
        group::DIVE,
        "The pricer a warm dive node runs: its parent's weights, fresh Devex, or chosen by \
         the parent's solve density",
        opts.reopt_edge_weight,
        [
            "inherit" => simplex::ReoptEdgeWeight::Inherit,
            "devex" => simplex::ReoptEdgeWeight::Devex,
            "auto" => simplex::ReoptEdgeWeight::Auto,
        ]
    ),
    choice!(
        "reopt-dual-form",
        Some("lp.simplex.dive.dual_form.mode"),
        group::DIVE,
        "Re-solve each warm dive node on the model's LP dual, from the parent's basis carried \
         onto that form (the small-basis child); `auto` races the two forms on the first child of \
         a model with more rows than columns",
        opts.reopt_dual_form,
        [
            "on" => simplex::ReoptDualForm::On,
            "off" => simplex::ReoptDualForm::Off,
            "auto" => simplex::ReoptDualForm::Auto,
        ]
    ),
    toggle!(
        "reopt-dual-long-step",
        Some("lp.simplex.dive.dual_form.long_step"),
        group::DIVE,
        "Run the long-step ratio test over the dual form's paired \
         columns",
        opts.reopt_dual_long_step
    ),
    toggle!(
        "reopt-dual-inherit-weights",
        Some("lp.simplex.dive.dual_form.inherit_weights"),
        group::DIVE,
        "Carry the dual form's Devex reference frame from one dive node to the next",
        opts.reopt_dual_inherit_weights
    ),
    toggle!(
        "reopt-dual-perturb",
        Some("lp.simplex.dive.dual_form.perturb"),
        group::DIVE,
        "Perturb the dual form's right-hand sides at entry against \
         degeneracy",
        opts.reopt_dual_perturb
    ),
    toggle!(
        "reopt-dual-steepest-edge",
        Some("lp.simplex.dive.dual_form.steepest_edge"),
        group::DIVE,
        "Price the dual form on exact primal steepest edge seeded \
         from the root's weights instead of the Devex frame",
        opts.reopt_dual_steepest_edge
    ),
    toggle!(
        "reopt-dual-steepest-unit-seed",
        Some("lp.simplex.dive.dual_form.steepest_unit_seed"),
        group::DIVE,
        "Start the steepest-edge mirror's frame from unit weights instead \
         of the root's dual steepest-edge weights",
        opts.reopt_dual_steepest_unit_seed
    ),
    toggle!(
        "reopt-root-restart",
        Some("lp.simplex.dive.root_restart"),
        group::DIVE,
        "Abort a steepest-edge dive node that spends the root's pivot count and re-solve it from \
         the root's basis",
        opts.reopt_root_restart
    ),
    Flag {
        long: "reopt-pivot-budget",
        key: Some("lp.simplex.dive.pivot_budget"),
        group: group::DIVE,
        help: "Abort a Devex dive node whose pivots exceed this multiple of the root's pivot count \
               and re-solve it on steepest edge; `off` sets no budget",
        common: false,
        shape: Shape::Value {
            name: "F|off",
            choices: &[],
            set: |s, v| {
                if v.eq_ignore_ascii_case("off") {
                    s.opts.reopt_pivot_budget = false;
                    return Ok(());
                }
                match v.parse::<f64>() {
                    Ok(r) if r.is_finite() && r >= 0.0 => {
                        s.opts.reopt_pivot_budget = true;
                        s.opts.reopt_pivot_budget_ratio = r;
                        Ok(())
                    }
                    _ => Err("wants a finite multiple >= 0, or `off`".to_string()),
                }
            },
        },
        negate: None,
        default: |s| {
            Some(if s.opts.reopt_pivot_budget {
                format!("{:?}", s.opts.reopt_pivot_budget_ratio)
            } else {
                "off".to_string()
            })
        },
    },
    toggle!(
        "reopt-tau-guard",
        Some("lp.simplex.dive.tau_guard"),
        group::DIVE,
        "Abort an inheriting steepest-edge dive node whose weight solve becomes too \
         expensive and re-solve it on Devex",
        opts.reopt_tau_guard
    ),
];

/// The placeholder `--help` shows for a value: the declared name, or the choices joined by `|`.
fn value_name(shape: &Shape) -> String {
    match shape {
        Shape::Value {
            name: "", choices, ..
        } => choices.iter().map(|c| c[0]).collect::<Vec<_>>().join("|"),
        Shape::Value { name, .. } => (*name).to_string(),
        Shape::Switch(_) => String::new(),
    }
}

/// For an argument clap refused: if it is a flag a solver setting replaced, the line that says
/// which setting to use instead.
pub(crate) fn former_flag_hint(arg: &str) -> Option<String> {
    let spelling = arg.split('=').next().unwrap_or(arg);
    let bare = spelling.strip_prefix("--")?;
    for flag in FLAGS.iter().filter(|f| !f.long.is_empty()) {
        let Some(key) = flag.key else { continue };
        let with = if bare == flag.long {
            match flag.shape {
                Shape::Switch(_) => format!("--set {key}=true"),
                Shape::Value { .. } => format!("--set {key}=VALUE"),
            }
        } else if flag.negate.is_some() && bare == negated_id(flag.long) {
            format!("--set {key}=false")
        } else {
            continue;
        };
        return Some(format!(
            "note: `{spelling}` is now the solver setting `{key}`: pass `{with}`, or put it in a \
             --config file (`einheit config` lists every setting)"
        ));
    }
    None
}

/// The clap id of a flag's `--no-` form.
fn negated_id(long: &str) -> String {
    format!("no-{long}")
}

/// The one-line help `--help` prints for `flag`, with its default and its negation appended.
fn help_line(flag: &Flag, defaults: &Settings) -> String {
    let mut line = flag.help.to_string();
    if let Some(d) = (flag.default)(defaults) {
        let _ = write!(line, " [default: {d}]");
    }
    if flag.negate.is_some() {
        let _ = write!(line, " [negate: --no-{}]", flag.long);
    }
    line
}

/// The clap arguments for every option: each flag, plus its hidden `--no-` form.
fn args() -> Vec<Arg> {
    let defaults = Settings::default();
    let mut out = Vec::with_capacity(FLAGS.len() * 2);
    // An algorithm setting is set with `--config` / `--set` only; its entry registers no flag.
    for flag in FLAGS.iter().filter(|f| f.key.is_none()) {
        let arg = Arg::new(flag.long)
            .long(flag.long)
            .help_heading(flag.group)
            .help(help_line(flag, &defaults))
            .hide_short_help(!flag.common);
        let arg = match flag.shape {
            // `Append` with no values records every occurrence's position, which the replay
            // needs; `SetTrue` would keep only the last.
            Shape::Switch(_) => arg
                .action(ArgAction::Append)
                .num_args(0)
                .default_missing_value(""),
            Shape::Value { choices, .. } => {
                let arg = arg
                    .action(ArgAction::Append)
                    .num_args(1)
                    .value_name(value_name(&flag.shape))
                    .allow_negative_numbers(true);
                if choices.is_empty() {
                    arg
                } else {
                    let values = choices.iter().map(|names| {
                        PossibleValue::new(names[0]).aliases(names[1..].iter().copied())
                    });
                    arg.value_parser(clap::builder::PossibleValuesParser::new(values))
                        .ignore_case(true)
                        .hide_possible_values(true)
                }
            }
        };
        out.push(arg);
        if flag.negate.is_some() {
            let id = negated_id(flag.long);
            out.push(
                Arg::new(id.clone())
                    .long(id)
                    .help_heading(flag.group)
                    .action(ArgAction::Append)
                    .num_args(0)
                    .default_missing_value("")
                    .hide(true),
            );
        }
    }
    out
}

/// `--config PATH` and `--set KEY=VALUE`, the two ways to change a solver setting.
fn settings_args() -> [Arg; 2] {
    [
        Arg::new("config")
            .long("config")
            .short('c')
            .value_name("PATH")
            .action(ArgAction::Append)
            .help_heading(group::SETTINGS)
            .help("Read solver settings from a TOML file; `einheit config` prints one with every setting"),
        Arg::new("set")
            .long("set")
            .short('s')
            .value_name("KEY=VALUE")
            .action(ArgAction::Append)
            .allow_hyphen_values(true)
            .help_heading(group::SETTINGS)
            .help("Change one solver setting, e.g. `--set lp.simplex.presolve.mode=off`; repeatable, applied after the file"),
    ]
}

/// The `einheit config` subcommand: print the settings as a commented TOML file.
fn config_command() -> Command {
    Command::new("config")
        .about("Print every solver setting with its default, as a TOML file --config can read")
        .long_about(
            "Print every solver setting as a TOML file that --config can read. Each setting is \
             commented out and shows the shipped default; a setting changed by --config or --set \
             is printed as a live line, so the output reproduces those settings.",
        )
        .args(settings_args())
}

/// The `INSTANCE` positional shared by `einheit` and `einheit lp`.
fn instance_arg() -> Arg {
    Arg::new("instance")
        .value_name("INSTANCE")
        .required(true)
        .help(
            "The model to solve: an MPS file, or a CPLEX LP file when the name ends in `.lp`; \
             either may be gzipped (`.mps.gz`, `.lp.gz`)",
        )
}

/// The `einheit lp` subcommand.
pub(crate) fn lp_command() -> Command {
    Command::new("lp")
        .about("Solve the model as a linear program; on an integer model, solve its relaxation")
        .arg_required_else_help(true)
        .arg(instance_arg())
        .args(settings_args())
        .args(args())
        .after_help(SHORT_FOOTER)
        .after_long_help(LONG_FOOTER)
}

/// The `-h` footer, shared by both solving commands.
const SHORT_FOOTER: &str = "\
Solver settings (presolve, pricing, factorization, …) are not flags: put them in a TOML file for \
--config, or change one with --set. `einheit config` prints every setting with its default.";

/// The `--help` footer, shared by both solving commands.
const LONG_FOOTER: &str = "\
Solver settings: every algorithm choice (the simplex method, presolve, pricing, the ratio test, \
factorization, …) is a setting in a TOML file read by --config, or changed one at a time with \
--set section.key=value. `einheit config` prints every setting with its default and \
description. A run with no settings is the shipped configuration the benchmarks measure. \
--config and --set apply left to right, so a later one overrides an earlier one.

Output: the report (`Model status`, `Objective value`, `Simplex iterations`) goes to stdout, \
followed by the `sol.*`, `fp.*` and `stats.*` blocks when asked for. Errors go to stderr.";

/// What `--version` prints: the version, then the build the binary was compiled from. `-V` keeps
/// the one-line form. The version is written once per release, so two binaries of one release
/// cycle print the same first line; the `build:` and `commit:` lines are what tell them apart, and
/// what a benchmark reads to check that a Python module and a binary are the same source.
/// The `profile:` line is the Cargo profile the binary was built with (`dist` when it ships); a
/// benchmark refuses any other. The `pgo:` line names the profile-guided optimization profile
/// (`none` unless the binary was built with one), which a benchmark reads to compare like with
/// like. The `plugin ABI:` line is the plugin ABI version this binary
/// loads, which `cargo einheit` reads to build plugins for it.
static LONG_VERSION: LazyLock<String> = LazyLock::new(|| {
    format!(
        "{VERSION}\nbuild: {BUILD}\ncommit: {BUILD_COMMIT}\nprofile: {BUILD_PROFILE}\npgo: {BUILD_PGO}\nplugin ABI: {}",
        crate::plugin::discover::abi_version()
    )
});

/// Whether the `einheit` option `--long` takes a value (`--config`, `--set` and every value
/// option of the table), so a scan of the command line can step over it. Read off the same table
/// the parser is built from, so the two cannot disagree.
#[cfg(feature = "mip")]
pub(crate) fn takes_value(long: &str) -> bool {
    matches!(long, "config" | "set")
        || FLAGS
            .iter()
            .any(|f| f.key.is_none() && f.long == long && matches!(f.shape, Shape::Value { .. }))
}

/// The `einheit` command's one-line description.
const ABOUT: &str = if cfg!(feature = "mip") {
    "einheit — a linear and mixed-integer programming solver. Solves an MPS or LP file: a linear \
     program with the simplex method, a model with integer variables by branch and bound (a \
     preview)."
} else {
    "einheit — a linear-programming solver. Solves an MPS or LP file; a model with integer \
     variables is refused, since this build has no `mip` feature (`einheit lp` solves its \
     relaxation)."
};

/// The `einheit` command's `--help` description.
const LONG_ABOUT: &str = if cfg!(feature = "mip") {
    "einheit — a linear and mixed-integer programming solver. Solves an MPS or CPLEX LP file, \
     plain or gzipped.\n\n\
     With no subcommand the model is classified after it is read. A linear program is solved \
     with the simplex method and reported in the same shape as HiGHS's. A model with integer \
     or binary variables is solved by branch and bound, takes the options `einheit mip --help` \
     lists, and prints `status=` and `objective=` lines. `einheit lp` solves any model as a \
     linear program, which on an integer model is its continuous relaxation; `einheit mip` \
     solves any model by branch and bound.\n\n\
     MILP is a preview: its interfaces and defaults may change between releases. A MILP solve \
     says so on stderr; `--set cli.preview_notice=false` turns that line off."
} else {
    "einheit — a linear-programming solver. Solves an MPS or CPLEX LP file, plain or gzipped, \
     and prints a report \
     in the same shape as HiGHS's.\n\n\
     With no subcommand the model is classified after it is read: a linear program is solved, \
     and a model with integer variables is refused rather than silently relaxed, since this \
     build has no `mip` feature. `einheit lp` solves any model as a linear program, which on an \
     integer model is its continuous relaxation."
};

/// The `einheit` command: `einheit <INSTANCE>` classifies the model and solves an LP,
/// `einheit lp <INSTANCE>` forces the LP engine.
pub(crate) fn command() -> Command {
    Command::new("einheit")
        .version(VERSION)
        .long_version(LONG_VERSION.as_str())
        .about(ABOUT)
        .long_about(LONG_ABOUT)
        .arg_required_else_help(true)
        .args_conflicts_with_subcommands(true)
        .subcommand_negates_reqs(true)
        .arg(instance_arg())
        .args(settings_args())
        .args(args())
        // `--color` is global, so every subcommand's help shows it.
        .arg(color::arg())
        .styles(color::STYLES)
        .subcommand(lp_command())
        .subcommand(config_command())
        // `einheit mip` takes the MIP search's own options, which its parser reads: clap passes
        // everything after the subcommand through. Without the `mip` feature it is still
        // recognized, hidden, so the refusal can say the build has no MILP engine.
        .subcommand(
            Command::new("mip")
                .about(
                    "Solve the model by branch and bound (a preview); `einheit mip --help` lists \
                     its options",
                )
                .hide(!cfg!(feature = "mip"))
                .disable_help_flag(true)
                .arg(
                    Arg::new("args")
                        .num_args(0..)
                        .trailing_var_arg(true)
                        .allow_hyphen_values(true),
                ),
        )
        // `einheit form` reads an einheit_form model file and its data; its arguments are its own.
        .subcommand(
            Command::new("form")
                .about(
                    "Flatten or solve an einheit_form model file and its data (a preview): \
                     `einheit form solve <model.efm> <data.efd>`",
                )
                .hide(!cfg!(feature = "form"))
                .disable_help_flag(true)
                .arg(
                    Arg::new("args")
                        .num_args(0..)
                        .trailing_var_arg(true)
                        .allow_hyphen_values(true),
                ),
        )
        // `plugin` built a binary with plugins compiled in until plugins became loaded libraries.
        // It is still recognized so an old invocation gets the replacement named.
        .subcommand(
            Command::new("plugin")
                .hide(true)
                .disable_help_flag(true)
                .arg(
                    Arg::new("args")
                        .num_args(0..)
                        .trailing_var_arg(true)
                        .allow_hyphen_values(true),
                ),
        )
        .after_help(SHORT_FOOTER)
        .after_long_help(LONG_FOOTER)
}

/// What one flag occurrence does, at its position on the command line.
enum Event<'a> {
    On(&'a Flag),
    Off(&'a Flag),
    Set(&'a Flag, String),
    /// `--config PATH`.
    File(String),
    /// `--set KEY=VALUE`.
    Assign(String),
}

/// Apply every flag, `--config` and `--set` in `matches` to `Settings::default()`, in
/// command-line order.
///
/// A value clap accepted can still fail here (a number out of range, an unknown setting in a
/// file); the error names the flag or setting and says what it wants, in clap's own format.
pub(crate) fn settings(cmd: &mut Command, matches: &ArgMatches) -> Result<Settings, clap::Error> {
    resolve(cmd, matches).map(|(mut s, applied)| {
        s.keys_set = applied;
        s
    })
}

/// [`settings`], plus the keys `--config` and `--set` applied, in order.
pub(crate) fn resolve(
    cmd: &mut Command,
    matches: &ArgMatches,
) -> Result<(Settings, Vec<&'static str>), clap::Error> {
    let mut events: Vec<(usize, Event<'_>)> = Vec::new();
    // `einheit config` declares only `--config` and `--set`; asking clap about an argument its
    // command never declared is a panic, so the table is read only where it exists.
    let declared: std::collections::HashSet<String> = cmd
        .get_arguments()
        .map(|a| a.get_id().to_string())
        .collect();
    for (id, file) in [("config", true), ("set", false)] {
        if let (Some(indices), Some(values)) = (matches.indices_of(id), matches.get_raw(id)) {
            for (i, v) in indices.zip(values) {
                let v = v.to_string_lossy().into_owned();
                events.push((
                    i,
                    if file {
                        Event::File(v)
                    } else {
                        Event::Assign(v)
                    },
                ));
            }
        }
    }
    for flag in FLAGS.iter().filter(|f| declared.contains(f.long)) {
        if let Some(indices) = matches.indices_of(flag.long) {
            match flag.shape {
                Shape::Switch(_) => events.extend(indices.map(|i| (i, Event::On(flag)))),
                Shape::Value { choices, .. } => {
                    let values = matches
                        .get_raw(flag.long)
                        .into_iter()
                        .flatten()
                        .map(|v| v.to_string_lossy().into_owned());
                    for (i, v) in indices.zip(values) {
                        // Choices are matched case-insensitively; the setters see the lowercase.
                        let v = if choices.is_empty() {
                            v
                        } else {
                            v.to_ascii_lowercase()
                        };
                        events.push((i, Event::Set(flag, v)));
                    }
                }
            }
        }
        if flag.negate.is_some()
            && let Some(indices) = matches.indices_of(negated_id(flag.long).as_str())
        {
            events.extend(indices.map(|i| (i, Event::Off(flag))));
        }
    }
    events.sort_by_key(|(i, _)| *i);

    let mut s = Settings::default();
    let mut applied = Vec::new();
    // `einheit config` prints both engines' settings, so it keeps the MIP search's sources for
    // the MIP tree instead of refusing a `mip.*` `--set` as `einheit lp` does.
    let keeps_mip = cmd.get_name() == "config";
    // The project file's settings come first, so every flag, `--config` and `--set` overrides them.
    let project = std::env::current_dir()
        .map_err(|e| e.to_string())
        .and_then(|dir| crate::plugin::discover::find_project(&dir))
        .map_err(|why| {
            cmd.error(
                ErrorKind::ValueValidation,
                format!("the project file {why}"),
            )
        })?;
    if let Some(project) = project {
        if let Err(why) = super::config::apply_project(&mut s, &project, &mut applied) {
            return Err(cmd.error(
                ErrorKind::ValueValidation,
                format!("the project file `{}`: {why}", project.path.display()),
            ));
        }
        s.project = Some(project);
    }
    for (_, event) in events {
        match event {
            Event::File(path) => {
                if let Err(why) = super::config::apply_file(&mut s, &path, &mut applied) {
                    return Err(cmd.error(ErrorKind::ValueValidation, format!("--config {why}")));
                }
                if keeps_mip {
                    s.mip_sources.push(MipSource::File(path));
                }
            }
            Event::Assign(assignment) if keeps_mip && is_mip_assignment(&assignment) => {
                s.mip_sources.push(MipSource::Assign(assignment));
            }
            Event::Assign(assignment) => {
                if let Err(why) = super::config::apply_set(&mut s, &assignment, &mut applied) {
                    return Err(cmd.error(
                        ErrorKind::ValueValidation,
                        format!("--set {assignment}: {why}"),
                    ));
                }
            }
            Event::On(flag) => {
                if let Shape::Switch(on) = flag.shape {
                    on(&mut s);
                }
            }
            Event::Off(flag) => {
                if let Some(off) = flag.negate {
                    off(&mut s);
                }
            }
            Event::Set(flag, value) => {
                if let Shape::Value { set, .. } = flag.shape
                    && let Err(why) = set(&mut s, &value)
                {
                    return Err(cmd.error(
                        ErrorKind::ValueValidation,
                        format!(
                            "invalid value '{value}' for '--{} <{}>': {why}",
                            flag.long,
                            value_name(&flag.shape)
                        ),
                    ));
                }
            }
        }
    }
    if let Err(why) = super::config::check_components(&s, &applied) {
        return Err(cmd.error(ErrorKind::ValueValidation, why));
    }
    Ok((s, applied))
}

/// Whether `--set` `assignment` names a setting only a MIP solve reads: the search's (`mip.…`) or
/// the MIP command line's (`cli.…`, the preview notice).
fn is_mip_assignment(assignment: &str) -> bool {
    assignment.split_once('=').is_some_and(|(key, _)| {
        let key = key.trim();
        key.starts_with("mip.") || key.starts_with("cli.")
    })
}

/// A Markdown table cell: pipes escaped so they do not split the cell.
fn cell(text: &str) -> String {
    text.replace('|', "\\|")
}

/// The reference's "former flag" cell: the flag a setting replaced, or `—` for a setting that
/// never had one.
fn former_cell(flag: &Flag) -> String {
    if flag.long.is_empty() {
        return "—".to_string();
    }
    let mut former = format!("`--{}`", flag.long);
    if flag.negate.is_some() {
        let _ = write!(former, "<br>`--no-{}`", flag.long);
    }
    former
}

/// The reference as Markdown: the command-line options, then every solver setting, one table per
/// TOML table. The docs site's CLI reference page is generated from this, so it lists exactly
/// what the binary accepts.
pub(crate) fn reference_markdown() -> String {
    let defaults = Settings::default();
    let mut out = String::new();
    out.push_str(
        "\n## Command-line options\n\n| Option | Default | Description |\n| --- | --- | --- |\n",
    );
    for arg in settings_args() {
        let long = arg.get_long().unwrap_or_default();
        let value = arg
            .get_value_names()
            .map(|v| {
                v.iter()
                    .map(|n| n.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();
        let help = arg.get_help().map(|h| h.to_string()).unwrap_or_default();
        let _ = writeln!(out, "| `--{long} {value}` | — | {} |", cell(&help));
    }
    for flag in FLAGS.iter().filter(|f| f.key.is_none()) {
        let mut spelling = format!("--{}", flag.long);
        if let Shape::Value { .. } = flag.shape {
            let _ = write!(spelling, " {}", value_name(&flag.shape));
        }
        let default =
            (flag.default)(&defaults).map_or_else(|| "—".to_string(), |d| format!("`{d}`"));
        let _ = writeln!(
            out,
            "| `{}` | {default} | {} |",
            cell(&spelling),
            cell(flag.help)
        );
    }
    let color = color::arg();
    let _ = writeln!(
        out,
        "| `{}` | `auto` | {} |",
        cell("--color auto|always|never"),
        cell(
            &color
                .get_help()
                .map(ToString::to_string)
                .unwrap_or_default()
        )
    );

    out.push_str(
        "\n## Solver settings\n\nEach heading is a TOML table in a `--config` file; a setting is \
         also reachable as `--set table.setting=value`. The default is the value the solver ships \
         with. The last column is the flag that set it before settings moved out of the command \
         line.\n",
    );
    // Grouped by table, in the order each table first appears. `FLAGS` is ordered by topic, not
    // by key, so a table's settings are not contiguous in it; a heading per run of keys printed
    // the same TOML table several times, and a reader looking for one setting found three tables.
    let mut tables: Vec<(&str, Vec<&Flag>)> = Vec::new();
    for flag in FLAGS {
        let Some(key) = flag.key else { continue };
        let section = key.rsplit_once('.').map_or("", |(section, _)| section);
        match tables.iter_mut().find(|(t, _)| *t == section) {
            Some((_, flags)) => flags.push(flag),
            None => tables.push((section, vec![flag])),
        }
    }
    for (section, flags) in tables {
        let _ = write!(
            out,
            "\n### `[{section}]`\n\n| Setting | Values | Default | Description | Flag |\n\
             | --- | --- | --- | --- | --- |\n"
        );
        for flag in flags {
            write_setting_row(&mut out, flag, &defaults);
        }
    }
    out
}

/// One row of a settings table: the setting's name, accepted values, default, help and former flag.
fn write_setting_row(out: &mut String, flag: &Flag, defaults: &Settings) {
    let key = flag.key.unwrap_or_default();
    let name = key.rsplit_once('.').map_or(key, |(_, name)| name);
    let values = match flag.shape {
        Shape::Switch(_) => {
            if flag.negate.is_some() {
                "`true` \\| `false`".to_string()
            } else {
                "`true`".to_string()
            }
        }
        Shape::Value { choices, .. } if !choices.is_empty() => choices
            .iter()
            .map(|c| format!("`{}`", c[0]))
            .collect::<Vec<_>>()
            .join(" \\| "),
        Shape::Value { name, .. } => format!("`{}`", cell(name)),
    };
    let default = (flag.default)(defaults).map_or_else(
        || "—".to_string(),
        |d| match flag.shape {
            Shape::Switch(_) => format!("`{}`", if d == "on" { "true" } else { "false" }),
            _ => format!("`{d}`"),
        },
    );
    let former = former_cell(flag);
    let _ = writeln!(
        out,
        "| `{name}` | {values} | {default} | {} | {former} |",
        cell(flag.help)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Settings, clap::Error> {
        let mut cmd = lp_command();
        let matches =
            cmd.try_get_matches_from_mut(std::iter::once("lp").chain(args.iter().copied()))?;
        settings(&mut cmd, &matches)
    }

    /// The table is well-formed: clap's own debug assertions (duplicate ids, duplicate long
    /// names, conflicting settings) pass over both commands.
    #[test]
    fn commands_are_well_formed() {
        command().debug_assert();
        lp_command().debug_assert();
    }

    /// Every option says what it does. The help line is the only description a user sees, so an
    /// option without one is an option nobody can discover the purpose of.
    #[test]
    fn every_option_is_described() {
        for flag in FLAGS {
            assert!(
                flag.help.split_whitespace().count() >= 3,
                "--{} has no real description: {:?}",
                flag.long,
                flag.help
            );
        }
    }

    /// No flag spelling is declared twice, and no `--no-x` collides with a declared flag.
    #[test]
    fn every_spelling_is_unique() {
        let mut seen = std::collections::HashSet::new();
        for flag in FLAGS.iter().filter(|f| !f.long.is_empty()) {
            assert!(seen.insert(flag.long.to_string()), "--{} twice", flag.long);
            if flag.negate.is_some() {
                assert!(
                    seen.insert(negated_id(flag.long)),
                    "--no-{} twice",
                    flag.long
                );
            }
        }
    }

    /// A run-level option is its flag, so it has a spelling. A setting added after the flags
    /// were retired has none: no hint names it, and the reference shows no former flag.
    #[test]
    fn only_a_setting_may_lack_a_former_flag() {
        for flag in FLAGS.iter().filter(|f| f.key.is_none()) {
            assert!(
                !flag.long.is_empty(),
                "a run-level option without a spelling"
            );
        }
        let new_setting = toggle!(
            "",
            Some("lp.simplex.example"),
            group::METHOD,
            "a new setting",
            opts.scale
        );
        assert_eq!(former_cell(&new_setting), "—");
        assert!(former_flag_hint("--").is_none());
        let old = FLAGS.iter().find(|f| f.long == "scale").unwrap();
        assert_eq!(former_cell(old), "`--scale`<br>`--no-scale`");
    }

    #[test]
    fn no_flags_is_the_default() {
        let s = parse(&["m.mps"]).unwrap();
        assert_eq!(format!("{s:?}"), format!("{:?}", Settings::default()));
    }

    /// Settings apply left to right: the later of two `--set`s of one key wins, in either order,
    /// and a later `--set` overrides the file before it.
    #[test]
    fn a_later_setting_overrides_an_earlier_one() {
        let on = ["--set", "lp.simplex.scaling.enabled=true"];
        let off = ["--set", "lp.simplex.scaling.enabled=false"];
        assert!(
            !parse(&[&["m.mps"][..], &on, &off].concat())
                .unwrap()
                .opts
                .scale
        );
        assert!(
            parse(&[&["m.mps"][..], &off, &on].concat())
                .unwrap()
                .opts
                .scale
        );
        // A setting that sets several fields, followed by a member: the member wins for itself.
        let s = parse(&[
            "m.mps",
            "--set",
            "lp.simplex.method.dual.slipstream.mode=by_size",
            "--set",
            "lp.simplex.method.dual.slipstream.candidate_set=off",
        ])
        .unwrap();
        assert!(
            !s.opts.slipstream_candidate_set
                && s.opts.slipstream_sparse_basic_update
                && s.candidate_set_pinned
        );
        let s = parse(&[
            "m.mps",
            "--set",
            "lp.simplex.method.dual.slipstream.candidate_set=off",
            "--set",
            "lp.simplex.method.dual.slipstream.mode=by_size",
        ])
        .unwrap();
        assert!(s.opts.slipstream_candidate_set);
    }

    /// Every occurrence of a repeated `--set` is replayed at its own position: the first must
    /// not stand in for the last.
    #[test]
    fn every_occurrence_of_a_repeated_setting_is_replayed() {
        let set = |v: &str| {
            [
                "--set".to_string(),
                format!("lp.simplex.scaling.enabled={v}"),
            ]
        };
        let argv: Vec<String> = std::iter::once("m.mps".to_string())
            .chain(set("true"))
            .chain(set("false"))
            .chain(set("true"))
            .collect();
        let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert!(parse(&argv).unwrap().opts.scale);
    }

    #[test]
    fn choices_accept_aliases_and_any_case() {
        let s = parse(&["m.mps", "--set", "lp.simplex.method.dual.pricing.use=dse"]).unwrap();
        assert_eq!(
            s.opts.edge_weight,
            simplex::EdgeWeightMode::DualSteepestEdge
        );
        assert!(s.edge_weight_explicit);
        let s = parse(&["m.mps", "--set", "lp.simplex.presolve.mode=OFF"]).unwrap();
        assert_eq!(s.presolve, PresolveMode::Off);
    }

    #[test]
    fn invalid_values_are_refused_naming_the_option() {
        let e = parse(&["m.mps", "--set", "lp.simplex.method.dual.pricing.use=dvex"]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ValueValidation);
        assert!(
            e.to_string()
                .contains("lp.simplex.method.dual.pricing.use=dvex"),
            "{e}"
        );
        let e = parse(&["m.mps", "--max-iters", "0"]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ValueValidation);
        assert!(e.to_string().contains("--max-iters"), "{e}");
        let e = parse(&["m.mps", "--typo"]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnknownArgument);
    }

    /// A former algorithm flag is refused: settings are set with `--set` or `--config` only.
    #[test]
    fn former_algorithm_flags_are_refused() {
        for flag in FLAGS
            .iter()
            .filter(|f| f.key.is_some() && !f.long.is_empty())
        {
            let spelling = format!("--{}", flag.long);
            let e = parse(&["m.mps", &spelling]).unwrap_err();
            assert_eq!(
                e.kind(),
                ErrorKind::UnknownArgument,
                "{spelling} still parses"
            );
        }
    }

    /// A negative number is a value, not a flag (the fill cap may be negative).
    #[test]
    fn a_negative_value_is_read_as_a_value() {
        let s = parse(&[
            "m.mps",
            "--set",
            "lp.simplex.presolve.aggregator.fill_cap=-1",
        ])
        .unwrap();
        assert_eq!(s.presolve_flags.fill_cap, Some(-1));
        // A cap is a cap: it leaves the aggregator's switch alone.
        assert_eq!(s.presolve_flags.aggregator, None);
    }

    /// Each TOML table has one heading in the reference. The settings table is ordered by topic,
    /// so one table's settings are spread through it; a heading per run of keys printed
    /// `[lp.simplex]` three times.
    #[test]
    fn reference_lists_each_table_once() {
        let reference = reference_markdown();
        let mut seen = std::collections::HashSet::new();
        for heading in reference.lines().filter(|l| l.starts_with("### ")) {
            assert!(
                seen.insert(heading),
                "{heading} appears more than once in the reference"
            );
        }
        assert!(seen.len() > 1, "the reference lists no settings tables");
    }

    /// Every run-level option appears in `--help`; every solver setting appears in the reference
    /// under its key, beside the flag that used to set it; no algorithm flag is listed in `--help`.
    #[test]
    fn help_and_reference_list_every_option() {
        let help = lp_command().render_long_help().to_string();
        let reference = reference_markdown();
        for flag in FLAGS {
            let spelling = format!("--{}", flag.long);
            match flag.key {
                None => {
                    assert!(help.contains(&spelling), "{spelling} missing from --help");
                    assert!(
                        reference.contains(&format!("`{spelling}")),
                        "{spelling} missing from the reference"
                    );
                }
                Some(key) => {
                    let (_, name) = key.rsplit_once('.').unwrap();
                    assert!(
                        reference.contains(&format!("| `{name}` |")),
                        "{key} missing from the reference"
                    );
                    assert!(
                        flag.long.is_empty() || reference.contains(&format!("`{spelling}`")),
                        "{spelling} not mapped in the reference"
                    );
                    let listed = help
                        .lines()
                        .any(|l| l.split_whitespace().next() == Some(&spelling));
                    assert!(!listed, "{spelling} still listed in --help");
                }
            }
        }
        assert!(help.contains("--config") && help.contains("--set"));
    }

    /// The short help lists the common options and the two settings inputs, and hides the rest.
    #[test]
    fn short_help_lists_only_the_common_options() {
        let help = lp_command().render_help().to_string();
        assert!(help.contains("--time-limit"));
        assert!(help.contains("--solution-file"));
        assert!(help.contains("--config") && help.contains("--set"));
        assert!(!help.contains("--dse-abandon"));
        assert!(!help.contains("--driver"));
    }

    /// A default printed in `--help` and in `einheit config` is read off the settings a no-flag
    /// run uses.
    #[test]
    fn printed_defaults_are_the_runtime_defaults() {
        let help = lp_command().render_long_help().to_string();
        let d = simplex::Options::default();
        assert!(help.contains(&format!("[default: {}]", d.max_iters)));
        let config = super::super::config::render(&Settings::default(), &[]);
        let driver = if d.driver == simplex::Driver::Dual {
            "dual"
        } else {
            "primal"
        };
        let method = config
            .split("\n[lp.simplex.method]\n")
            .nth(1)
            .expect("the method table is printed");
        assert!(
            method.contains(&format!("# use = \"{driver}\"")),
            "{config}"
        );
    }

    /// The values each setting is tried with in the identity test below.
    fn samples(flag: &Flag) -> Vec<Option<String>> {
        match flag.shape {
            Shape::Switch(_) => vec![None],
            Shape::Value { choices, .. } if !choices.is_empty() => choices
                .iter()
                .flat_map(|c| c.iter().map(|v| Some((*v).to_string())))
                .chain([Some("bogus".to_string())])
                .collect(),
            Shape::Value { .. } => [
                "0", "1", "2", "3", "8", "9", "-1", "0.5", "1.5", "1e-9", "30", "off", "exact",
                "abc", "inf",
            ]
            .iter()
            .map(|v| Some((*v).to_string()))
            .collect(),
        }
    }

    /// A value as a TOML literal: numbers bare (`inf` is a TOML float), anything else quoted.
    fn toml_literal(v: &str) -> String {
        if v.parse::<f64>().is_ok() {
            v.to_string()
        } else {
            format!("\"{v}\"")
        }
    }

    fn parse_owned(args: &[String]) -> Result<Settings, ()> {
        let mut cmd = lp_command();
        let matches = cmd
            .try_get_matches_from_mut(std::iter::once("lp".to_string()).chain(args.iter().cloned()))
            .map_err(|_| ())?;
        settings(&mut cmd, &matches).map_err(|_| ())
    }

    /// **A setting means the same from a file and from `--set`.** For every setting and every
    /// sample value, `--set key=value` and a file holding `key = value` give identical settings,
    /// or both refuse it.
    #[test]
    fn set_and_file_are_the_same_setting() {
        let debug = |r: Result<Settings, ()>| r.map(|s| format!("{s:?}"));
        let mut checked = 0;
        for flag in FLAGS {
            let Some(key) = flag.key else { continue };
            let (section, name) = key.rsplit_once('.').unwrap();
            let mut cases: Vec<(String, String)> = Vec::new();
            for v in samples(flag) {
                match v {
                    None => cases.push(("true".to_string(), "true".to_string())),
                    Some(v) => {
                        let literal = toml_literal(&v);
                        cases.push((v, literal));
                    }
                }
            }
            cases.push(("false".to_string(), "false".to_string()));
            for (value, literal) in cases {
                let by_set = debug(parse_owned(&[
                    "m.mps".to_string(),
                    "--set".to_string(),
                    format!("{key}={value}"),
                ]));
                let mut s = Settings::default();
                let mut applied = Vec::new();
                let file = format!("[{section}]\n{name} = {literal}\n");
                let by_file = debug(
                    super::super::config::apply_toml(&mut s, &file, &mut applied)
                        .map(|()| {
                            s.keys_set = applied;
                            s
                        })
                        .map_err(|_| ()),
                );
                assert_eq!(by_set, by_file, "--set {key}={value} vs file {file:?}");
                checked += 1;
            }
        }
        assert!(checked > 500, "only {checked} cases");
    }
}
