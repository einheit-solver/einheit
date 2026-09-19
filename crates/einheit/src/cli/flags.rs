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
//! fields at once (`--slipstream`, `--no-slipstream`, `--presolve-fill-cap`).
//!
//! **Every default is the shipped configuration.** [`Settings::default`] seeds the solver options
//! from `Options::default()`, and the `[default: …]` that `--help` prints is read off that same
//! value, so the help text cannot state a default the binary does not run. An option whose default
//! lives inside the library's construction (a basis or presolve knob the CLI only overrides when
//! named) prints no `[default]`; with no flag it runs the compiled default.
//!
//! **The flag surface is a contract.** Benchmark arms and correctness gates spell these flags
//! out, and a flag that is renamed, dropped or quietly re-defaulted turns a gate vacuous without
//! failing it. Several options exist only as the off-switch of a shipped default (`--no-…`),
//! because once a lever is the default that switch is the only way back to the previous
//! configuration.

use std::fmt::Write as _;

use clap::builder::PossibleValue;
use clap::error::ErrorKind;
use clap::{Arg, ArgAction, ArgMatches, Command};

use einheit_lp::mps::MpsFormat;
use einheit_lp::presolve::ImpliedLayer;
use einheit_lp::simplex::{self, PresolveMode};
use einheit_lp::{SparseLu, VERSION};

use super::lp::PresolveFlags;

/// How `--solution-file` writes the solution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SolutionFormat {
    /// Chosen by the file's extension: `.json` is JSON, anything else is `.sol` text.
    Auto,
    /// One `name value` line per column under a `#` comment header.
    Sol,
    /// One JSON object: status, objective, column values and row activities.
    Json,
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

    // An explicit pin on a knob an instance-adaptive route would decide makes that route stand
    // down (see `finish`). These record that the knob was named, whatever value it was given.
    pub(crate) edge_weight_explicit: bool,
    pub(crate) dse_explicit: bool,
    pub(crate) dualize_explicit: bool,
    pub(crate) ft_scheme_explicit: bool,
    /// A slipstream member knob (`--[no-]chuzr-set`, `--[no-]xfold-sparse`) was named.
    pub(crate) member_pinned: bool,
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
    /// `Some(None)` is `--refactor-clock off`, the disarmed clock.
    pub(crate) refactor_clock: Option<Option<f64>>,
    pub(crate) btran_cost_model: bool,
    pub(crate) recip_pivots: bool,
    pub(crate) hyper_cancel: Option<Option<f64>>,
    pub(crate) hyper_triangle: Option<Option<f64>>,
    pub(crate) solve_mark_walk: Option<bool>,
    pub(crate) solve_reach_in_place: Option<bool>,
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
            edge_weight_explicit: false,
            dse_explicit: false,
            dualize_explicit: false,
            ft_scheme_explicit: false,
            member_pinned: false,
            slipstream: opts.slipstream_route,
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
        // A guard that is inert without the knob it is tuned for is rejected rather than accepted:
        // an arm that pins the guard alone would otherwise measure the default against itself.
        if self.opts.adj_guard_consumption && !self.opts.ft_update_column_u {
            return Err(
                "--adj-guard-consumption requires --ft-update-column-u — the relaxed patch guard \
                 is tuned for that every-update consumer and is inert without it; pass both, or \
                 neither, or add --no-adj-guard-consumption for Commit-B-alone"
                    .to_string(),
            );
        }
        // The anchored store's payoff is the column-driven pass it keeps warm; the same rule.
        if self.opts.u_anchor && !self.opts.ft_update_column_u {
            return Err(
                "--u-anchor requires --ft-update-column-u — the anchored store's whole payoff is \
                 the column-driven above-window pass it keeps warm. It is default-ON, so the full \
                 pre-carry is `--no-ft-update-column-u --no-adj-guard-consumption --no-u-anchor`"
                    .to_string(),
            );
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
                    "--dive cannot run on the dual form (--dualize on): a dualized root \
                            carries no primal basis to warm-start the children from"
                        .to_string(),
                );
            }
            self.opts.adaptive_dualize = Some(false);
        }
        if self.opts.adaptive_dualize == Some(true)
            && !einheit_lp::adaptive::instance::DUALIZE_FITTED
        {
            return Err(
                "--adaptive-dualize: the dualize tree is the pre-fit placeholder \
                        (DUALIZE_FITTED is false); fit it first"
                    .to_string(),
            );
        }
        if self.refactor_clock.is_some() || self.ft_scheme_explicit {
            self.opts.adaptive_ft_chain = Some(false);
        }
        // Naming a slipstream member pins what the size route would decide.
        if self.member_pinned {
            self.opts.slipstream_route = false;
        }
        Ok(())
    }
}

/// Where an option appears in `--help`. Headings print in the order their first option appears
/// in [`FLAGS`].
mod group {
    pub(super) const INPUT: &str = "Input";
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
    pub(super) const ADAPTIVE: &str = "Instance-adaptive routes";
    pub(super) const DIVE: &str = "Warm-start dives";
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
    /// The long name, without the leading `--`.
    pub(crate) long: &'static str,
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

const ON_OFF: &[&[&str]] = &[&["on"], &["off"]];

/// `--x` / `--no-x` over a `bool`.
macro_rules! toggle {
    ($long:literal, $group:expr, $help:literal, $($f:ident).+) => {
        Flag {
            long: $long,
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
    ($long:literal, $group:expr, $help:literal, $($f:ident).+) => {
        Flag {
            long: $long,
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
    ($long:literal, $group:expr, $help:literal, $($f:ident).+) => {
        Flag {
            long: $long,
            group: $group,
            help: $help,
            common: false,
            shape: Shape::Switch(|s| s.$($f).+ = Some(true)),
            negate: Some(|s| s.$($f).+ = Some(false)),
            default: |s| s.$($f).+.map(on_off),
        }
    };
}

/// `--x on|off` over an `Option<bool>` whose `None` is the compiled default.
macro_rules! on_off_value {
    ($long:literal, $group:expr, $help:literal, $($f:ident).+) => {
        choice!($long, $group, $help, $($f).+, ["on" => Some(true), "off" => Some(false)])
    };
}

/// `--x NAME` over a field that takes one of a fixed set of values. Each arm is
/// `"name" [| "alias" …] => value`; the first name is the one `--help` shows, and the default shown
/// is the arm whose value the field holds in a no-flag run.
macro_rules! choice {
    ($long:literal, $group:expr, $help:literal, $($f:ident).+,
     [$($name:literal $(| $alias:literal)* => $value:expr),+ $(,)?]) => {
        Flag {
            long: $long,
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

fn opt_f64(v: Option<f64>) -> Option<String> {
    Some(v.map_or_else(|| "off".to_string(), |f| format!("{f:?}")))
}

/// Every `einheit lp` option, grouped by heading. Adding a flag means adding one entry here.
pub(crate) static FLAGS: &[Flag] = &[
    // ----------------------------------------------------------------------------------- Input
    Flag {
        common: true,
        ..choice!(
            "mps-format",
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
        group: group::OUTPUT,
        help: "Print the optimal primal point on stdout, one `sol.NAME=value` line per column",
        common: true,
        shape: Shape::Switch(|s| s.solution = true),
        negate: None,
        default: |s| Some(on_off(s.solution)),
    },
    Flag {
        long: "solution-file",
        group: group::OUTPUT,
        help: "Write the solution to PATH: `.sol` text (`name value` per column), or JSON with \
               row activities when PATH ends in `.json`",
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
    Flag {
        long: "stats",
        group: group::OUTPUT,
        help: "Append solver counters to stdout as a `stats.*=value` block",
        common: true,
        shape: Shape::Switch(|s| s.stats = true),
        negate: None,
        default: |s| Some(on_off(s.stats)),
    },
    Flag {
        long: "fingerprint",
        group: group::OUTPUT,
        help: "Append a behaviour fingerprint to stdout as an `fp.*=value` block: the objective's \
               bits and hashes of the vertex and basis (meaningful with --presolve off)",
        common: false,
        shape: Shape::Switch(|s| s.fingerprint = true),
        negate: None,
        default: |s| Some(on_off(s.fingerprint)),
    },
    Flag {
        long: "presolve-dump",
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
    Flag {
        common: true,
        ..choice!(
            "driver",
            group::METHOD,
            "Which simplex algorithm solves the LP; `primal` is the cross-check",
            opts.driver,
            [
                "primal" => simplex::Driver::Primal,
                "dual" => simplex::Driver::Dual,
            ]
        )
    },
    Flag {
        common: true,
        ..choice!(
            "presolve",
            group::METHOD,
            "Reduce the model before solving; `auto` presolves only models with many rows",
            presolve,
            [
                "on" => PresolveMode::On,
                "off" => PresolveMode::Off,
                "auto" => PresolveMode::Auto,
            ]
        )
    },
    Flag {
        common: true,
        ..toggle!(
            "scale",
            group::METHOD,
            "Geometric-mean scaling of the (presolved) model, kept only where it improves the \
             matrix",
            opts.scale
        )
    },
    choice!(
        "pricer",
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
        group: group::METHOD,
        help: "The dual simplex's leaving-row rule (dual driver only); `dse` is accepted for \
               `steepest`",
        common: false,
        shape: Shape::Value {
            name: "dantzig|steepest|devex",
            choices: &[&["dantzig"], &["steepest", "dse"], &["devex"]],
            set: |s, v| {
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
    choice!(
        "dual-phase1",
        group::METHOD,
        "How the dual simplex reaches a dual-feasible basis from a cold start",
        opts.dual_phase1,
        [
            "costshift" | "cost-shift" => simplex::DualPhase1Mode::CostShift,
            "boundflip" | "bound-flip" => simplex::DualPhase1Mode::BoundFlip,
        ]
    ),
    Flag {
        long: "dualize",
        group: group::METHOD,
        help: "Solve the LP dual of the presolved model and map the solution back",
        common: false,
        shape: Shape::Value {
            name: "on|off",
            choices: ON_OFF,
            set: |s, v| {
                s.dualize_explicit = true;
                s.dualize = v == "on";
                Ok(())
            },
        },
        negate: None,
        default: |s| Some(on_off(s.dualize)),
    },
    toggle!(
        "start-crash",
        group::METHOD,
        "Start the primal simplex from a structural crash basis instead of the all-slack basis",
        opts.start_crash
    ),
    toggle!(
        "node-shape-select",
        group::METHOD,
        "Route network-like models to primal simplex with a crash basis and the rest to the \
         dual; overrides --driver and --start-crash",
        opts.node_shape_select
    ),
    // -------------------------------------------------------------------------------- Presolve
    switch!(
        "presolve-strict",
        group::PRESOLVE,
        "Use the conservative doubleton-only reduction instead of the shipped presolve",
        presolve_flags.strict
    ),
    switch!(
        "presolve-aggregator",
        group::PRESOLVE,
        "Enable the longer equality substitution (aggregator)",
        presolve_flags.aggregator
    ),
    switch!(
        "presolve-multi-sub",
        group::PRESOLVE,
        "Make every eligible substitution per presolve pass, not one",
        presolve_flags.multi_sub
    ),
    Flag {
        long: "presolve-fill-cap",
        group: group::PRESOLVE,
        help: "The aggregator's net new-nonzero cap (may be negative); enables the aggregator",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                let cap: isize = parse(v, "an integer")?;
                let f = &mut s.presolve_flags;
                let (_, row) = f.fill.unwrap_or((cap, (cap.max(0) as usize) * 4));
                f.fill = Some((cap, row));
                f.aggregator = true;
                Ok(())
            },
        },
        negate: None,
        default: |_| None,
    },
    Flag {
        long: "presolve-row-fill",
        group: group::PRESOLVE,
        help: "The aggregator's per-row fill cap; enables the aggregator",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                let row: usize = parse(v, "a non-negative integer")?;
                let f = &mut s.presolve_flags;
                let (cap, _) = f.fill.unwrap_or((10, row));
                f.fill = Some((cap, row));
                f.aggregator = true;
                Ok(())
            },
        },
        negate: None,
        default: |_| None,
    },
    Flag {
        long: "presolve-agg-gate",
        group: group::PRESOLVE,
        help: "Keep the aggregator's reduction only where it removes at least this fraction of \
               rows",
        common: false,
        shape: Shape::Value {
            name: "F",
            choices: &[],
            set: |s, v| {
                s.presolve_flags.agg_gate = Some(fraction(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |_| None,
    },
    switch!(
        "presolve-doubleton-uncapped",
        group::PRESOLVE,
        "Exempt doubleton substitutions from the matrix-wide fill cap",
        presolve_flags.doubleton_uncapped
    ),
    switch!(
        "presolve-doubleton-capped",
        group::PRESOLVE,
        "Keep doubleton substitutions under the matrix-wide fill cap",
        presolve_flags.doubleton_capped
    ),
    switch!(
        "presolve-implied-free-per-side",
        group::PRESOLVE,
        "Admit a substitution pivot as implied free on each side separately",
        presolve_flags.implied_free_per_side
    ),
    switch!(
        "presolve-implied-free-two-sided",
        group::PRESOLVE,
        "Admit a substitution pivot as implied free only when both sides are implied",
        presolve_flags.implied_free_two_sided
    ),
    Flag {
        long: "presolve-implied-width-bar",
        group: group::PRESOLVE,
        help: "Do not tighten a one-sided column into a box wider than W",
        common: false,
        shape: Shape::Value {
            name: "W",
            choices: &[],
            set: |s, v| {
                s.presolve_flags.implied_width_bar = Some(positive_finite(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |_| None,
    },
    choice!(
        "presolve-drain",
        group::PRESOLVE,
        "How the multi-substitution drain resumes: from its cursor or from row 0",
        presolve_flags.drain,
        [
            "cursor" => Some(true),
            "rescan" => Some(false),
        ]
    ),
    choice!(
        "presolve-revert-sub",
        group::PRESOLVE,
        "Substitutions per pass on the aggregator gate's revert path",
        presolve_flags.revert_sub,
        [
            "multi" => Some(true),
            "single" => Some(false),
        ]
    ),
    on_off_value!(
        "presolve-parallel-rows",
        group::PRESOLVE,
        "Merge parallel rows, inequalities included",
        presolve_flags.parallel_rows
    ),
    on_off_value!(
        "presolve-dup-cols",
        group::PRESOLVE,
        "Merge duplicate columns",
        presolve_flags.dup_cols
    ),
    on_off_value!(
        "presolve-absorb-slack",
        group::PRESOLVE,
        "Absorb zero-cost singleton columns into their row's bounds",
        presolve_flags.absorb_slack
    ),
    on_off_value!(
        "presolve-dominated-cols",
        group::PRESOLVE,
        "Fix dominated columns at the bound their cost prefers",
        presolve_flags.dominated_cols
    ),
    on_off_value!(
        "presolve-free-singleton",
        group::PRESOLVE,
        "Substitute out implied-free singleton columns",
        presolve_flags.free_singleton
    ),
    choice!(
        "presolve-implied-layer",
        group::PRESOLVE,
        "Keep propagation-derived column bounds in a separate layer instead of writing them \
         into the model",
        presolve_flags.implied_layer,
        [
            "off" => Some(ImpliedLayer::Off),
            "admit" => Some(ImpliedLayer::Admit),
            "full" => Some(ImpliedLayer::Full),
        ]
    ),
    on_off_value!(
        "presolve-implied-lone-infinite",
        group::PRESOLVE,
        "Record an implied bound even when the column is its row's only unbounded contributor",
        presolve_flags.implied_lone_infinite
    ),
    on_off_value!(
        "presolve-dual-pin",
        group::PRESOLVE,
        "Turn rows whose dual is provably one-signed into equations",
        presolve_flags.dual_pin
    ),
    on_off_value!(
        "presolve-dual-pin-all-passes",
        group::PRESOLVE,
        "Run the dual pin on every presolve pass instead of only the first",
        presolve_flags.dual_pin_all_passes
    ),
    // ------------------------------------------------------------------------------------ DSE
    toggle!(
        "dse-abandon",
        group::DSE,
        "Switch from steepest edge to Devex for the rest of the solve once its extra solve \
         stops paying for itself",
        opts.dual.dse.abandon
    ),
    toggle!(
        "dse-exact-on-accept",
        group::DSE,
        "Replace the accepted leaving row's weight by its exact value before the update uses it",
        opts.dual.dse.exact_on_accept
    ),
    toggle!(
        "dse-smart-refresh",
        group::DSE,
        "Recompute the weights exactly on divergence, periodically, and on refactorization",
        opts.dual.dse.smart_refresh
    ),
    toggle!(
        "dse-sustain",
        group::DSE,
        "Keep the updated weights across refactorizations instead of recomputing them",
        opts.dual.dse.sustain
    ),
    Flag {
        long: "dse-recompute-interval",
        group: group::DSE,
        help: "Also recompute every weight exactly every N pivots (a measurement probe)",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.opts.dual.dse.recompute_interval = Some(positive_int(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |_| None,
    },
    Flag {
        long: "dse-accept-ratio",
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
        default: |s| s.opts.dual.dse.accept_ratio.map(|f| format!("{f:?}")),
    },
    Flag {
        long: "dse-divergence-max",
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
        default: |s| s.opts.dual.dse.divergence_max.map(|f| format!("{f:?}")),
    },
    Flag {
        long: "dse-max-rechoose-per-m",
        group: group::DSE,
        help: "Cap the leaving-row re-choices at N times the row count",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.opts.dual.dse.max_rechoose_per_m = Some(positive_int(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |s| s.opts.dual.dse.max_rechoose_per_m.map(|n| n.to_string()),
    },
    Flag {
        long: "dse-sustain-min-rows",
        group: group::DSE,
        help: "Row count below which --dse-sustain stays inactive; 0 keeps it always active",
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
        default: |s| s.opts.dual.dse.sustain_min_rows.map(|n| n.to_string()),
    },
    Flag {
        long: "dse-recompute-batched",
        group: group::DSE,
        help: "Recompute the weights with the blocked row-norms kernel instead of one solve per \
               row",
        common: false,
        shape: Shape::Switch(|s| {
            s.dse_recompute_batched = true;
            // An explicit pin always wins over the instance-adaptive route.
            s.dse_explicit = true;
        }),
        negate: Some(|s| {
            s.dse_recompute_batched = false;
            s.dse_explicit = true;
        }),
        default: |s| Some(on_off(s.dse_recompute_batched)),
    },
    Flag {
        long: "dse-batch-tile",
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
        default: |_| None,
    },
    toggle!(
        "dse-sweep-sparse",
        group::DSE,
        "Update only the weights on the entering column's support instead of all rows",
        opts.dse_sweep_sparse
    ),
    // ------------------------------------------------------------------------------ Ratio test
    toggle!(
        "bound-flip-ratio",
        group::RATIO,
        "The long-step (bound-flipping) ratio test",
        opts.dual.ratio.bound_flip
    ),
    Flag {
        long: "dual-pivot-growth",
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
    choice!(
        "dual-movability-screen",
        group::RATIO,
        "Exclude fixed nonbasic columns from the ratio test",
        opts.dual.ratio.movability_screen,
        [
            "on" => true,
            "off" => false,
        ]
    ),
    switch!(
        "dual-crossing-cap",
        group::RATIO,
        "On a wide tie, limit how far a candidate may cross its sign by the tolerance left",
        opts.dual.ratio.crossing_cap
    ),
    toggle!(
        "bfrt-g1-absorb-skip",
        group::RATIO,
        "Decide the first breakpoint group's absorption stop before sorting the breakpoints",
        opts.dual.ratio.g1_absorb_skip
    ),
    toggle!(
        "bfrt-flip-sparse",
        group::RATIO,
        "Solve for the bound flips' effect sparsely instead of with a dense solve",
        opts.bfrt_flip_sparse
    ),
    toggle!(
        "dual-absorb-crossings",
        group::RATIO,
        "Shift a boxed column's cost back to zero when its reduced cost crosses sign within \
         tolerance",
        opts.dual.absorb_crossings
    ),
    choice!(
        "dual-absorb-gate",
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
        group::RATIO,
        "Absorb each boxed column at most once between recomputes",
        opts.dual.absorb_once
    ),
    switch!(
        "dual-absorb-bounded",
        group::RATIO,
        "Absorb a boxed column only while its accumulated shift stays within the optimality \
         tolerance",
        opts.dual.absorb_bounded
    ),
    toggle!(
        "dual-absorb-collect-sparse",
        group::RATIO,
        "Collect absorption candidates during the sparse update instead of walking the whole \
         support",
        opts.dual.absorb_collect_sparse
    ),
    switch!(
        "dual-positive-edge",
        group::RATIO,
        "Prefer leaving rows whose step is non-degenerate among near-ties (positive edge)",
        opts.dual.positive_edge.enabled
    ),
    Flag {
        long: "dual-positive-edge-psi",
        group: group::RATIO,
        help: "Positive edge's preference factor in (0, 1]; implies --dual-positive-edge",
        common: false,
        shape: Shape::Value {
            name: "PSI",
            choices: &[],
            set: |s, v| match v.parse::<f64>() {
                Ok(psi) if psi > 0.0 => {
                    s.opts.dual.positive_edge.enabled = true;
                    s.opts.dual.positive_edge.psi = Some(psi);
                    Ok(())
                }
                _ => Err("wants 0 < psi <= 1".to_string()),
            },
        },
        negate: None,
        default: |s| s.opts.dual.positive_edge.psi.map(|f| format!("{f:?}")),
    },
    // ------------------------------------------------------------------------------ Perturbation
    switch!(
        "dual-perturb",
        group::PERTURB,
        "Perturb the costs against degeneracy",
        opts.dual.perturb
    ),
    toggle!(
        "dual-perturb-bound-flip",
        group::PERTURB,
        "Also perturb on the bound-flip phase-1 path",
        opts.dual.perturb_bound_flip
    ),
    toggle!(
        "dual-perturb-before-phase1",
        group::PERTURB,
        "Perturb before phase 1 and carry the perturbation through, instead of at the handoff",
        opts.dual.perturb_before_phase1
    ),
    toggle!(
        "dual-perturb-warm-entry",
        group::PERTURB,
        "Perturb every warm re-solve at entry, including near-optimal ones",
        opts.dual.perturb_warm_at_entry
    ),
    choice!(
        "dual-perturb-scope",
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
        group::PHASE1,
        "How early bound-flip phase 1 abandons a degenerate loop for the cost-shift \
         fallback",
        opts.phase1_strategy,
        [
            "conservative" => simplex::Phase1Strategy::Conservative,
            "adaptive" => simplex::Phase1Strategy::Adaptive,
        ]
    ),
    toggle!(
        "phase1-stall-budget",
        group::PHASE1,
        "Abandon a stalled phase 1 early",
        opts.phase1_stall_budget
    ),
    toggle!(
        "phase1-seat-resync",
        group::PHASE1,
        "Resynchronize the basic solution when phase 1 reseats its synthetic bounds",
        opts.phase1_seat_resync
    ),
    toggle!(
        "phase1-pace-check",
        group::PHASE1,
        "Check phase 1's progress rate after the handoff",
        opts.phase1_pace_check
    ),
    toggle!(
        "phase1-pace-peak-arming",
        group::PHASE1,
        "Arm the pace check's window at the infeasibility peak",
        opts.phase1_pace_peak_arming
    ),
    Flag {
        long: "phase1-route-shift-share",
        group: group::PHASE1,
        help: "Use cost-shift phase 1 when at most this share of the cold start's dual \
               infeasibilities can be shifted",
        common: false,
        shape: Shape::Value {
            name: "F",
            choices: &[],
            set: |s, v| {
                s.opts.phase1_route_shift_share = Some(fraction(v)?);
                Ok(())
            },
        },
        negate: Some(|s| s.opts.phase1_route_shift_share = None),
        default: |s| opt_f64(s.opts.phase1_route_shift_share),
    },
    toggle!(
        "costshift-dual-strip",
        group::PHASE1,
        "Strip cost-shift phase 1's shifts on the dual side before the primal cleanup",
        opts.costshift_dual_strip
    ),
    // ----------------------------------------------------------------------------------- CHUZR
    toggle!(
        "primal-fixed-screen",
        group::CHUZR,
        "Never price a fixed nonbasic column as an entering candidate in the primal",
        opts.primal_fixed_screen
    ),
    choice!(
        "primal-price-maintained",
        group::CHUZR,
        "Price the primal simplex from maintained reduced costs and an infeasibility list \
         instead of recomputing every reduced cost each pivot",
        opts.primal_price_maintained,
        ["on" => true, "off" => false]
    ),
    toggle!(
        "price-accumulate",
        group::CHUZR,
        "Build the pivot row by row-wise accumulation, sweeping columns only when it is dense",
        opts.price_accumulate
    ),
    Flag {
        long: "chuzr-set",
        group: group::CHUZR,
        help: "Choose the leaving row from an index-driven candidate set; pins this slipstream \
               member",
        common: false,
        shape: Shape::Switch(|s| {
            s.opts.chuzr_set = true;
            s.member_pinned = true;
        }),
        negate: Some(|s| {
            s.opts.chuzr_set = false;
            s.member_pinned = true;
        }),
        default: |s| Some(on_off(s.opts.chuzr_set)),
    },
    toggle!(
        "chuzr-cutoff-list",
        group::CHUZR,
        "Keep a merit-cutoff list of leaving-row candidates instead of sweeping every row",
        opts.chuzr_cutoff_list
    ),
    toggle!(
        "chuzr-list-lean",
        group::CHUZR,
        "The lean cutoff list: epoch refreshes, ties by lowest index, a sorted reserve",
        opts.chuzr_list_lean
    ),
    choice!(
        "chuzr-sweep",
        group::CHUZR,
        "How the full leaving-row sweep reads infeasibilities: maintained, or gathered \
         each pass",
        opts.chuzr_sweep,
        [
            "gather" => simplex::ChuzrSweep::Gather,
            "maintained" => simplex::ChuzrSweep::Maintained,
        ]
    ),
    Flag {
        long: "slipstream",
        group: group::CHUZR,
        help: "The slipstream configuration: sparse row choice and sparse basic-solution update, \
               engaged by model size; --no-slipstream returns both to their defaults",
        common: false,
        shape: Shape::Switch(|s| {
            s.slipstream = true;
            s.opts.chuzr_set = true;
            s.opts.xfold_sparse = true;
            s.opts.slipstream_route = true;
        }),
        negate: Some(|s| {
            let defaults = simplex::Options::default();
            s.slipstream = false;
            s.opts.chuzr_set = defaults.chuzr_set;
            s.opts.xfold_sparse = defaults.xfold_sparse;
            s.opts.slipstream_route = false;
        }),
        default: |s| Some(on_off(s.slipstream)),
    },
    Flag {
        long: "slipstream-force",
        group: group::CHUZR,
        help: "The slipstream configuration on every model, whatever its size",
        common: false,
        shape: Shape::Switch(|s| {
            s.slipstream = true;
            s.opts.chuzr_set = true;
            s.opts.xfold_sparse = true;
            s.opts.slipstream_route = false;
        }),
        negate: None,
        default: |_| None,
    },
    Flag {
        long: "xfold-sparse",
        group: group::CHUZR,
        help: "Update the basic solution along the entering column's support instead of every \
               row; pins this slipstream member",
        common: false,
        shape: Shape::Switch(|s| {
            s.opts.xfold_sparse = true;
            s.member_pinned = true;
        }),
        negate: Some(|s| {
            s.opts.xfold_sparse = false;
            s.member_pinned = true;
        }),
        default: |s| Some(on_off(s.opts.xfold_sparse)),
    },
    // ------------------------------------------------------------------------------ Factorization
    Flag {
        long: "factorize-backend",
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
        default: |_| Some(SparseLu::new(1).invert_backend_name().to_string()),
    },
    Flag {
        long: "markowitz-limit",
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
        default: |_| None,
    },
    Flag {
        long: "eta-budget",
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
        default: |_| None,
    },
    Flag {
        long: "refactor-clock",
        group: group::FACTOR,
        help: "Also refactorize once the update's fill exceeds A times the factor's; `off` \
               disarms it",
        common: false,
        shape: Shape::Value {
            name: "A|off",
            choices: &[],
            set: |s, v| {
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
        default: |_| None,
    },
    Flag {
        long: "ft-scheme",
        group: group::FACTOR,
        help: "How each pivot updates the factorization",
        common: false,
        shape: Shape::Value {
            name: "carry|append|packed",
            choices: &[&["carry"], &["append"], &["packed"]],
            set: |s, v| {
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
        group::FACTOR,
        "Column-driven delete bookkeeping in the factor update",
        opts.ft_update_column_u
    ),
    toggle!(
        "adj-guard-consumption",
        group::FACTOR,
        "The consumption-aware adjacency guard; requires --ft-update-column-u",
        opts.adj_guard_consumption
    ),
    Flag {
        long: "adj-guard-num",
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
        default: |_| None,
    },
    Flag {
        long: "adj-guard-den",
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
        default: |_| None,
    },
    toggle!(
        "u-anchor",
        group::FACTOR,
        "The anchored column store for the factor update; requires --ft-update-column-u",
        opts.u_anchor
    ),
    toggle!(
        "ft-shift-rides-elim",
        group::FACTOR,
        "Append the shifted row from the elimination's own pass instead of a second gather",
        opts.ft_shift_rides_elim
    ),
    toggle!(
        "u-back-colscatter",
        group::FACTOR,
        "Column-scatter back-solve with U",
        opts.u_back_colscatter
    ),
    Flag {
        long: "u-row-growth",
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
        default: |_| None,
    },
    tristate!(
        "ft-spike-reuse",
        group::FACTOR,
        "Reuse the entering solve's intermediate result in the factor update",
        ft_spike_reuse
    ),
    toggle!(
        "ft-spike-reuse-sparse",
        group::FACTOR,
        "Also reuse it when the entering solve was routed sparse",
        ft_spike_reuse_sparse
    ),
    toggle!(
        "ft-spike-sparse-clear",
        group::FACTOR,
        "Clear only the previous spike's support instead of the whole vector",
        ft_spike_sparse_clear
    ),
    toggle!(
        "ft-spike-scan-sparse",
        group::FACTOR,
        "Walk the spike's support in the update's scans instead of every position",
        ft_spike_scan_sparse
    ),
    toggle!(
        "adj-warm-on-cold",
        group::FACTOR,
        "Rebuild a stale column adjacency at update entry",
        adj_warm_on_cold
    ),
    toggle!(
        "abover-touched-only",
        group::FACTOR,
        "Rewrite only the rows above the update window that change",
        abover_touched_only
    ),
    toggle!(
        "pivot-threshold-escalation",
        group::FACTOR,
        "Raise the factorization's pivot threshold when a pivot check fails soon after a rebuild",
        opts.pivot_threshold_escalation
    ),
    tristate!(
        "invert-single-pass",
        group::FACTOR,
        "Build the factorization in a single pass",
        invert_single_pass
    ),
    tristate!(
        "invert-persist",
        group::FACTOR,
        "Keep the factorization's working storage between rebuilds",
        invert_persist
    ),
    tristate!(
        "invert-col-repair",
        group::FACTOR,
        "Repair the elimination's column statistics column-wise",
        invert_col_repair
    ),
    // ----------------------------------------------------------------------------------- Solves
    toggle!(
        "ftran-col-routing",
        group::SOLVES,
        "Route the entering column's solve sparse or dense by its measured density",
        opts.ftran_col_routing
    ),
    toggle!(
        "col-obs-sampled",
        group::SOLVES,
        "Feed that density estimate from a sample of every dense solve",
        opts.col_obs_sampled
    ),
    toggle!(
        "drift-check-alpha",
        group::SOLVES,
        "Detect numerical drift by comparing the pivot computed row-wise and column-wise",
        opts.drift_check_alpha
    ),
    Flag {
        long: "hyper-ftran",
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
        default: |_| None,
    },
    Flag {
        long: "hyper-btran",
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
        default: |_| None,
    },
    Flag {
        long: "hyper-cancel",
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
        default: |_| opt_f64(SparseLu::new(1).hyper_cancel()),
    },
    Flag {
        long: "hyper-triangle",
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
        default: |_| opt_f64(SparseLu::new(1).hyper_triangle()),
    },
    switch!(
        "btran-cost-model",
        group::SOLVES,
        "Route each backward solve sparse or dense by a per-call cost estimate",
        btran_cost_model
    ),
    switch!(
        "recip-pivots",
        group::SOLVES,
        "Multiply by stored reciprocal pivots in the triangular solves",
        recip_pivots
    ),
    tristate!(
        "solve-mark-walk",
        group::SOLVES,
        "Order a sparse solve's reached set by a mark walk instead of a sort",
        solve_mark_walk
    ),
    tristate!(
        "solve-reach-in-place",
        group::SOLVES,
        "Run a sparse solve's reachability search in place",
        solve_reach_in_place
    ),
    tristate!(
        "dense-solve-lean",
        group::SOLVES,
        "Let a dense forward solve touch only the entries that carry a value",
        dense_solve_lean
    ),
    // ----------------------------------------------------------------------------------- Resync
    Flag {
        long: "xb-resync-margin",
        group: group::RESYNC,
        help: "Recompute the basic solution on each of the last K pivots before a forced \
               refactorization; 0 disables it",
        common: false,
        shape: Shape::Value {
            name: "K",
            choices: &[],
            set: |s, v| {
                s.opts.xb_resync_margin = Some(parse(v, "a non-negative integer")?);
                Ok(())
            },
        },
        negate: None,
        default: |s| s.opts.xb_resync_margin.map(|n| n.to_string()),
    },
    Flag {
        long: "xb-resync-period",
        group: group::RESYNC,
        help: "Recompute the basic solution every K pivots; 0 disables it",
        common: false,
        shape: Shape::Value {
            name: "K",
            choices: &[],
            set: |s, v| {
                s.opts.xb_resync_period = Some(parse(v, "a non-negative integer")?);
                Ok(())
            },
        },
        negate: None,
        default: |s| s.opts.xb_resync_period.map(|n| n.to_string()),
    },
    toggle!(
        "xb-resync-adaptive",
        group::RESYNC,
        "Fire the long-chain resync on the drift its last firing corrected, not on position",
        opts.xb_resync_adaptive
    ),
    toggle!(
        "xb-periodic-adaptive",
        group::RESYNC,
        "The same rule for the periodic resync",
        opts.xb_periodic_adaptive
    ),
    Flag {
        long: "xb-adaptive-quiet-fraction",
        group: group::RESYNC,
        help: "Fraction of the feasibility tolerance below which a resync counts as quiet",
        common: false,
        shape: Shape::Value {
            name: "F",
            choices: &[],
            set: |s, v| {
                s.opts.xb_adaptive_quiet_fraction = Some(positive_finite(v)?);
                Ok(())
            },
        },
        negate: None,
        default: |_| None,
    },
    Flag {
        long: "xb-adaptive-skip-cap",
        group: group::RESYNC,
        help: "Longest run of skipped resyncs the adaptive backoff allows",
        common: false,
        shape: Shape::Value {
            name: "N",
            choices: &[],
            set: |s, v| {
                s.opts.xb_adaptive_skip_cap = Some(parse(v, "a non-negative integer")?);
                Ok(())
            },
        },
        negate: None,
        default: |_| None,
    },
    // --------------------------------------------------------------------------------- Adaptive
    tristate!(
        "adaptive-dse-batch",
        group::ADAPTIVE,
        "Choose the batched or per-row weight recompute per model; --[no-]dse-recompute-batched \
         outranks it",
        opts.adaptive_dse_batch
    ),
    tristate!(
        "adaptive-refactor-clock",
        group::ADAPTIVE,
        "Choose the refactorization clock per model; --refactor-clock outranks it",
        opts.adaptive_refactor_clock
    ),
    tristate!(
        "adaptive-compound",
        group::ADAPTIVE,
        "Choose steepest edge or Devex per model; --edge-weight outranks it",
        opts.adaptive_compound
    ),
    tristate!(
        "adaptive-dualize",
        group::ADAPTIVE,
        "Choose per model whether to solve the dual; --dualize outranks it",
        opts.adaptive_dualize
    ),
    tristate!(
        "adaptive-ft-chain",
        group::ADAPTIVE,
        "Choose the refactorization clock and update scheme per model; --refactor-clock and \
         --ft-scheme outrank it",
        opts.adaptive_ft_chain
    ),
    // ------------------------------------------------------------------------------------- Dive
    Flag {
        long: "dive",
        group: group::DIVE,
        help: "After the root solve, re-solve each node in PATH (lines of `col lo hi` bounds) \
               warm from the previous one; needs --presolve off and the dual driver",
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
        group::DIVE,
        "Re-solve dive nodes on one persistent solver instead of a fresh one per node",
        reopt_handle
    ),
    choice!(
        "reopt-edge-weight",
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
    choice!(
        "reopt-dual-long-step",
        group::DIVE,
        "With --reopt-dual-form on, run the long-step ratio test over the dual form's paired \
         columns",
        opts.reopt_dual_long_step,
        ["on" => true, "off" => false]
    ),
    choice!(
        "reopt-dual-inherit-weights",
        group::DIVE,
        "With --reopt-dual-form on, carry the Devex reference frame from one dive node to the next",
        opts.reopt_dual_inherit_weights,
        ["on" => true, "off" => false]
    ),
    choice!(
        "reopt-dual-perturb",
        group::DIVE,
        "With --reopt-dual-form on, perturb the dual form's right-hand sides at entry against \
         degeneracy",
        opts.reopt_dual_perturb,
        ["on" => true, "off" => false]
    ),
    choice!(
        "reopt-dual-steepest-edge",
        group::DIVE,
        "With --reopt-dual-form on, price the dual form on exact primal steepest edge seeded \
         from the root's weights instead of the Devex frame",
        opts.reopt_dual_steepest_edge,
        ["on" => true, "off" => false]
    ),
    choice!(
        "reopt-pivot-budget",
        group::DIVE,
        "Abort a Devex dive node that exceeds a pivot budget and re-solve it on steepest \
         edge",
        opts.reopt_pivot_budget,
        [
            "on" => true,
            "off" => false,
        ]
    ),
    Flag {
        long: "reopt-pivot-budget-ratio",
        group: group::DIVE,
        help: "That budget as a multiple of the root's pivot count",
        common: false,
        shape: Shape::Value {
            name: "F",
            choices: &[],
            set: |s, v| match v.parse::<f64>() {
                Ok(r) if r.is_finite() && r >= 0.0 => {
                    s.opts.reopt_pivot_budget_ratio = r;
                    Ok(())
                }
                _ => Err("wants a finite value >= 0".to_string()),
            },
        },
        negate: None,
        default: |s| Some(format!("{:?}", s.opts.reopt_pivot_budget_ratio)),
    },
    choice!(
        "reopt-tau-guard",
        group::DIVE,
        "Abort an inheriting steepest-edge dive node whose weight solve becomes too \
         expensive and re-solve it on Devex",
        opts.reopt_tau_guard,
        [
            "on" => true,
            "off" => false,
        ]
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
    for flag in FLAGS {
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

/// The `INSTANCE` positional shared by `einheit` and `einheit lp`.
fn instance_arg() -> Arg {
    Arg::new("instance")
        .value_name("INSTANCE")
        .required(true)
        .help("The model to solve: an MPS file, or a CPLEX LP file when the name ends in `.lp`")
}

/// The `einheit lp` subcommand.
pub(crate) fn lp_command() -> Command {
    Command::new("lp")
        .about("Solve the model as a linear program; on an integer model, solve its relaxation")
        .arg_required_else_help(true)
        .arg(instance_arg())
        .args(args())
        .after_help("Showing the common options. `einheit lp --help` lists every option.")
        .after_long_help(LONG_FOOTER)
}

/// The `--help` footer, shared by both commands.
const LONG_FOOTER: &str = "\
Every default is the shipped configuration: a run without flags is the configuration the \
benchmarks measure. An option without a [default] leaves the library's compiled default in \
place. Flags apply left to right, so a later flag overrides an earlier one.

Output: the report (`Model status`, `Objective value`, `Simplex iterations`) goes to stdout, \
followed by the `sol.*`, `fp.*` and `stats.*` blocks when asked for. Errors go to stderr.";

/// The `einheit` command: `einheit <INSTANCE>` classifies the model and solves an LP,
/// `einheit lp <INSTANCE>` forces the LP engine.
pub(crate) fn command() -> Command {
    Command::new("einheit")
        .version(VERSION)
        .about(
            "einheit — a linear-programming solver. Solves an MPS or LP file; a model with \
             integer variables is refused (`einheit lp` solves its relaxation, `einheit-mip` \
             branches).",
        )
        .long_about(
            "einheit — a linear-programming solver. Solves an MPS or CPLEX LP file and prints \
             a report in the same shape as HiGHS's.\n\n\
             With no subcommand the model is classified after it is read: a linear program is \
             solved, and a model with integer variables is refused rather than silently \
             relaxed. `einheit lp` solves any model as a linear program, which on an integer \
             model is its continuous relaxation. Integer models are solved by the separate \
             `einheit-mip` binary, a development tool that is not part of a release.",
        )
        .arg_required_else_help(true)
        .args_conflicts_with_subcommands(true)
        .subcommand_negates_reqs(true)
        .arg(instance_arg())
        .args(args())
        .subcommand(lp_command())
        // `mip` was a subcommand until the MILP engine moved to its own binary. It is still
        // recognized so an old invocation gets the replacement named, not "unexpected argument".
        .subcommand(
            Command::new("mip").hide(true).disable_help_flag(true).arg(
                Arg::new("args")
                    .num_args(0..)
                    .trailing_var_arg(true)
                    .allow_hyphen_values(true),
            ),
        )
        .after_help(
            "Showing the common options. `einheit --help` lists every option; `einheit help lp` \
             describes the subcommand.",
        )
        .after_long_help(LONG_FOOTER)
}

/// What one flag occurrence does, at its position on the command line.
enum Event<'a> {
    On(&'a Flag),
    Off(&'a Flag),
    Set(&'a Flag, String),
}

/// Apply every flag in `matches` to `Settings::default()`, in command-line order.
///
/// A value clap accepted can still fail here (a number out of range); the error names the flag
/// and says what it wants, in clap's own format.
pub(crate) fn settings(cmd: &mut Command, matches: &ArgMatches) -> Result<Settings, clap::Error> {
    let mut events: Vec<(usize, Event<'_>)> = Vec::new();
    for flag in FLAGS {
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
    for (_, event) in events {
        match event {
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
    Ok(s)
}

/// The option reference as Markdown: one table per `--help` heading. The docs site's CLI
/// reference page is generated from this, so it lists exactly the options the binary accepts.
pub(crate) fn reference_markdown() -> String {
    let defaults = Settings::default();
    let mut out = String::new();
    let mut heading = "";
    for flag in FLAGS {
        if flag.group != heading {
            heading = flag.group;
            let _ = write!(
                out,
                "\n## {heading}\n\n| Option | Default | Description |\n| --- | --- | --- |\n"
            );
        }
        let mut spelling = format!("`--{}", flag.long);
        if let Shape::Value { .. } = flag.shape {
            let _ = write!(spelling, " {}", value_name(&flag.shape));
        }
        spelling.push('`');
        if flag.negate.is_some() {
            let _ = write!(spelling, "<br>`--no-{}`", flag.long);
        }
        let default =
            (flag.default)(&defaults).map_or_else(|| "—".to_string(), |d| format!("`{d}`"));
        let help = flag.help.replace('|', "\\|");
        let _ = writeln!(
            out,
            "| {} | {default} | {help} |",
            spelling.replace('|', "\\|")
        );
    }
    out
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
        for flag in FLAGS {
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

    #[test]
    fn no_flags_is_the_default() {
        let s = parse(&["m.mps"]).unwrap();
        assert_eq!(format!("{s:?}"), format!("{:?}", Settings::default()));
    }

    /// Flags apply left to right: the later of `--x` / `--no-x` wins, in either order.
    #[test]
    fn a_later_flag_overrides_an_earlier_one() {
        assert!(
            !parse(&["m.mps", "--scale", "--no-scale"])
                .unwrap()
                .opts
                .scale
        );
        assert!(
            parse(&["m.mps", "--no-scale", "--scale"])
                .unwrap()
                .opts
                .scale
        );
        // A multi-field flag followed by a member pin: the pin wins for its member only.
        let s = parse(&["m.mps", "--slipstream", "--no-chuzr-set"]).unwrap();
        assert!(!s.opts.chuzr_set && s.opts.xfold_sparse && s.member_pinned);
        let s = parse(&["m.mps", "--no-chuzr-set", "--slipstream"]).unwrap();
        assert!(s.opts.chuzr_set);
    }

    /// A repeated switch keeps every occurrence: the position of the FIRST `--scale` must not
    /// stand in for the last.
    #[test]
    fn every_occurrence_of_a_repeated_switch_is_replayed() {
        let s = parse(&["m.mps", "--scale", "--no-scale", "--scale"]).unwrap();
        assert!(s.opts.scale);
        let s = parse(&["m.mps", "--no-scale", "--scale", "--no-scale"]).unwrap();
        assert!(!s.opts.scale);
    }

    #[test]
    fn choices_accept_aliases_and_any_case() {
        let s = parse(&["m.mps", "--edge-weight", "dse"]).unwrap();
        assert_eq!(
            s.opts.edge_weight,
            simplex::EdgeWeightMode::DualSteepestEdge
        );
        assert!(s.edge_weight_explicit);
        let s = parse(&["m.mps", "--presolve", "OFF"]).unwrap();
        assert_eq!(s.presolve, PresolveMode::Off);
    }

    #[test]
    fn invalid_values_are_refused_naming_the_flag() {
        let e = parse(&["m.mps", "--edge-weight", "dvex"]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidValue);
        let e = parse(&["m.mps", "--max-iters", "0"]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::ValueValidation);
        assert!(e.to_string().contains("--max-iters"), "{e}");
        let e = parse(&["m.mps", "--typo"]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnknownArgument);
    }

    /// A negative number is a value, not a flag (the fill cap may be negative).
    #[test]
    fn a_negative_value_is_read_as_a_value() {
        let s = parse(&["m.mps", "--presolve-fill-cap", "-1"]).unwrap();
        assert_eq!(s.presolve_flags.fill, Some((-1, 0)));
        assert!(s.presolve_flags.aggregator);
    }

    /// Every option appears in the full help and in the reference, and every negatable one
    /// names its `--no-` form, so neither can list less than the parser accepts.
    #[test]
    fn help_and_reference_list_every_option() {
        let help = lp_command().render_long_help().to_string();
        let reference = reference_markdown();
        for flag in FLAGS {
            let spelling = format!("--{}", flag.long);
            assert!(help.contains(&spelling), "{spelling} missing from --help");
            assert!(
                reference.contains(&spelling),
                "{spelling} missing from the reference"
            );
            if flag.negate.is_some() {
                let neg = format!("--no-{}", flag.long);
                assert!(help.contains(&neg), "{neg} missing from --help");
                assert!(reference.contains(&neg), "{neg} missing from the reference");
            }
        }
    }

    /// The short help lists the common options and hides the rest.
    #[test]
    fn short_help_lists_only_the_common_options() {
        let help = lp_command().render_help().to_string();
        assert!(help.contains("--time-limit"));
        assert!(help.contains("--solution-file"));
        assert!(!help.contains("--dse-abandon"));
    }

    /// A default printed in `--help` is read off the settings a no-flag run uses.
    #[test]
    fn printed_defaults_are_the_runtime_defaults() {
        let help = lp_command().render_long_help().to_string();
        let d = simplex::Options::default();
        let driver = if d.driver == simplex::Driver::Dual {
            "dual"
        } else {
            "primal"
        };
        assert!(help.contains(&format!("[default: {driver}]")));
        assert!(help.contains(&format!("[default: {}]", d.max_iters)));
    }
}
