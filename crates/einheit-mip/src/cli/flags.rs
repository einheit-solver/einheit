//! **The option table of `einheit mip`**: every command-line option, the value it takes, its
//! default, what it does, the setting it shares a component with, and the [`Options`] fields it
//! sets.
//!
//! The parser reads options from this table, the usage line is printed from it, and the docs
//! site's option reference is generated from it, so the three cannot disagree. Its order is the
//! usage line's.

use std::iter::Peekable;
use std::slice::Iter;

use einheit_model::mps::MpsFormat;

use crate::cuts::{AggregationRules, Freeze};
use crate::settings::{BranchingFlags, DEFAULT_BRANCHING, Tree};
use crate::{HeurTime, Options, RootLp};

/// One command-line option.
pub struct Flag {
    /// The option as typed, `--time-limit`.
    pub name: &'static str,
    /// The value it takes.
    pub value: Value,
    /// The part of the search it governs.
    pub group: Group,
    /// One or two sentences on what it does.
    pub help: &'static str,
    /// Its default as the command line spells it, or `None` when it holds no value.
    pub default: Option<fn(&Options) -> String>,
    /// The `mip.*` setting that selects the same component, where one does.
    pub setting: Option<Setting>,
    /// The [`Options`] fields it sets.
    pub fields: &'static [Field],
    /// Record the option, given its checked value (the first choice for a bare
    /// [`Value::Optional`], empty for [`Value::None`]).
    pub(super) apply: fn(&mut Parsed, &str) -> Result<(), String>,
}

/// The value an option takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Value {
    /// None: the option is a switch.
    None,
    /// One of these words, or nothing, which means the first.
    Optional(&'static [&'static str]),
    /// One of these words.
    Choice(&'static [&'static str]),
    /// A value the usage line names `metavar`. `needs` completes the message for a missing one,
    /// `--time-limit needs a value (seconds)`.
    Text {
        /// The value's name in the usage line, `SECS`.
        metavar: &'static str,
        /// What the message for a missing value says the option needs.
        needs: &'static str,
    },
}

impl Value {
    /// Whether the option consumes the next argument as its value.
    #[must_use]
    pub fn takes_value(self) -> bool {
        matches!(self, Value::Choice(_) | Value::Text { .. })
    }

    /// The value as the usage line spells it: `on|off`, `[on|off]`, `SECS`; empty for a switch.
    #[must_use]
    pub fn spelling(self) -> String {
        match self {
            Value::None => String::new(),
            Value::Optional(words) => format!("[{}]", words.join("|")),
            Value::Choice(words) => words.join("|"),
            Value::Text { metavar, .. } => metavar.to_owned(),
        }
    }
}

/// The part of the search an option governs: the docs site's grouping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    /// The time, node, memory and gap limits.
    Limits,
    /// The racers.
    Parallelism,
    /// Reading the model and printing the result.
    InputOutput,
    /// Presolve, parity, symmetry, propagation and probing.
    Presolve,
    /// The root cut loop.
    Cuts,
    /// The primal heuristics.
    Heuristics,
    /// The branching rule.
    Branching,
    /// The tree search.
    Search,
    /// The settings tree and plugins.
    Settings,
}

impl Group {
    /// Every group, in the order the reference lists them.
    pub const ALL: [Group; 9] = [
        Group::Limits,
        Group::Parallelism,
        Group::InputOutput,
        Group::Presolve,
        Group::Cuts,
        Group::Heuristics,
        Group::Branching,
        Group::Search,
        Group::Settings,
    ];

    /// The group's heading.
    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            Group::Limits => "Limits",
            Group::Parallelism => "Parallelism",
            Group::InputOutput => "Input and output",
            Group::Presolve => "Presolve and preprocessing",
            Group::Cuts => "Cuts",
            Group::Heuristics => "Heuristics",
            Group::Branching => "Branching",
            Group::Search => "The search",
            Group::Settings => "Settings and plugins",
        }
    }
}

/// A `mip.*` setting an option shares a component with: the slot's `key`, and the `item` in its
/// list the option switches, if it switches one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Setting {
    /// The setting, `mip.heuristics.use`.
    pub key: &'static str,
    /// The name in the setting's list the option switches, `pump`.
    pub item: Option<&'static str>,
}

/// A [`Options`] field an option sets.
#[derive(Clone, Copy)]
pub struct Field {
    /// The field's path, `root_cut_stops.tailoff`.
    pub path: &'static str,
    /// The field's value in `opts`, formatted with `Debug`.
    pub value: fn(&Options) -> String,
}

/// A [`Field`] for `Options::<path>`.
macro_rules! field {
    ($first:ident $(. $rest:ident)*) => {
        Field {
            path: concat!(stringify!($first) $(, ".", stringify!($rest))*),
            value: |o| format!("{:?}", o.$first $(. $rest)*),
        }
    };
}

/// The `--output` mode: which reporter the solve is monomorphized with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Output {
    #[default]
    Silent,
    Familiar,
    Fancy,
}

/// What the options on a command line said.
#[derive(Default)]
pub(super) struct Parsed {
    pub(super) opts: Options,
    pub(super) flags: BranchingFlags,
    pub(super) tree: Tree,
    pub(super) output: Output,
    pub(super) stats: bool,
    pub(super) solution: bool,
}

/// The option named `name`, as typed (`--time-limit`).
#[must_use]
pub fn flag(name: &str) -> Option<&'static Flag> {
    FLAGS.iter().find(|f| f.name == name)
}

/// The usage line, with `command` (`einheit-mip`, `einheit mip`) as the command it names: every
/// option in the table, in its order.
///
/// The MILP benchmark harness probes a candidate binary by running it with no arguments and
/// matching this text, so it must keep naming the binary, `--time-limit` and `--mip-gap`.
#[must_use]
pub fn usage(command: &str) -> String {
    let mut line = format!("usage: {command} <instance.mps|instance.lp>");
    for flag in FLAGS {
        line.push_str(" [");
        line.push_str(flag.name);
        let value = flag.value.spelling();
        if !value.is_empty() {
            line.push(' ');
            line.push_str(&value);
        }
        line.push(']');
    }
    line
}

impl Flag {
    /// Read the option's value from `args`, which follow it, check it, and record it in `parsed`.
    pub(super) fn parse(
        &self,
        args: &mut Peekable<Iter<'_, String>>,
        parsed: &mut Parsed,
    ) -> Result<(), String> {
        let name = self.name;
        let value = match self.value {
            Value::None => "",
            Value::Optional(words) => match args.peek() {
                Some(v) if words.contains(&v.as_str()) => args.next().map_or("", String::as_str),
                _ => words[0],
            },
            Value::Choice(words) => {
                let joined = words.join("|");
                let v = args
                    .next()
                    .ok_or_else(|| format!("{name} needs a value ({joined})"))?;
                if !words.contains(&v.as_str()) {
                    return Err(format!("bad {name} {v:?} (expected {joined})"));
                }
                v.as_str()
            }
            Value::Text { needs, .. } => args
                .next()
                .ok_or_else(|| format!("{name} needs {needs}"))?
                .as_str(),
        };
        (self.apply)(parsed, value)
    }
}

const ON_OFF: Value = Value::Choice(&["on", "off"]);

/// `on` or `off`, as the command line spells a switch's state.
fn on_off(on: bool) -> String {
    if on { "on" } else { "off" }.to_owned()
}

/// The default of a built-in branching rule's setting, as the command line spells it.
fn rule_default(rule: &str, key: &str) -> String {
    use einheit_plugin::Value as V;
    let registry = crate::plugin::registry();
    match registry.settings(rule).iter().find(|s| s.key == key) {
        Some(spec) => match &spec.default {
            V::Bool(b) => on_off(*b),
            V::Str(s) => s.clone(),
            other => other.to_toml(),
        },
        None => "—".to_owned(),
    }
}

/// A count of `name`.
fn count<T: std::str::FromStr>(name: &str, v: &str) -> Result<T, String> {
    v.parse().map_err(|_| format!("bad {name} {v:?}"))
}

/// A root cut loop stop rule's number: `>= 0`, and finite unless `infinite` allows it.
fn stop_rule(name: &str, v: &str, infinite: bool) -> Result<f64, String> {
    let x: f64 = count(name, v)?;
    if x.is_nan() || x < 0.0 || (x.is_infinite() && !infinite) {
        return Err(format!("{name} must be a number >= 0, got {v}"));
    }
    Ok(x)
}

/// Probing's budget in passes: finite and `> 0`.
fn passes(name: &str, v: &str) -> Result<f64, String> {
    let x: f64 = count(name, v)?;
    if !(x.is_finite() && x > 0.0) {
        return Err(format!("{name} must be a number > 0, got {v}"));
    }
    Ok(x)
}

/// Every option, in the usage line's order.
pub static FLAGS: &[Flag] = &[
    Flag {
        name: "--mps-format",
        value: Value::Choice(&["free", "fixed", "auto"]),
        group: Group::InputOutput,
        help: "How an MPS file is read: whitespace-separated, in fixed columns, or free with a \
               fallback to fixed.",
        default: Some(|_| {
            match MpsFormat::default() {
                MpsFormat::Free => "free",
                MpsFormat::Fixed => "fixed",
                MpsFormat::Auto => "auto",
            }
            .to_owned()
        }),
        setting: None,
        fields: &[],
        // Checked here; the loader reads the format from the arguments itself.
        apply: |_, _| Ok(()),
    },
    Flag {
        name: "--time-limit",
        value: Value::Text {
            metavar: "SECS",
            needs: "a value (seconds)",
        },
        group: Group::Limits,
        help: "Stop after `SECS` seconds with status `timelimit`.",
        default: Some(|o| {
            o.time_limit
                .map_or_else(|| "none".to_owned(), |s| s.to_string())
        }),
        setting: None,
        fields: &[field!(time_limit)],
        apply: |p, v| {
            let secs: f64 = count("--time-limit", v)?;
            if !secs.is_finite() || secs <= 0.0 {
                return Err(format!("--time-limit must be positive, got {v}"));
            }
            p.opts.time_limit = Some(secs);
            Ok(())
        },
    },
    Flag {
        name: "--node-limit",
        value: Value::Text {
            metavar: "N",
            needs: "a value",
        },
        group: Group::Limits,
        help: "Stop after `N` nodes with status `nodelimit`.",
        default: Some(|o| {
            o.node_limit
                .map_or_else(|| "none".to_owned(), |n| n.to_string())
        }),
        setting: None,
        fields: &[field!(node_limit)],
        apply: |p, v| {
            p.opts.node_limit = Some(count("--node-limit", v)?);
            Ok(())
        },
    },
    Flag {
        name: "--memory-limit",
        value: Value::Text {
            metavar: "MIB",
            needs: "a value (MiB)",
        },
        group: Group::Limits,
        help: "Stop with status `memlimit` at `MIB` MiB of resident memory. The search also stays \
               within the system's limit, so the option can lower that limit, never raise it.",
        default: Some(|o| {
            o.memory_limit
                .map_or_else(|| "none".to_owned(), |b| (b >> 20).to_string())
        }),
        setting: None,
        fields: &[field!(memory_limit)],
        apply: |p, v| {
            let mib: u64 = v
                .parse()
                .map_err(|_| format!("bad --memory-limit {v:?} (expected MiB)"))?;
            if mib == 0 {
                return Err("--memory-limit must be at least 1 MiB".into());
            }
            p.opts.memory_limit = Some(mib.saturating_mul(1 << 20));
            Ok(())
        },
    },
    Flag {
        name: "--mip-gap",
        value: Value::Text {
            metavar: "FRAC",
            needs: "a value (relative fraction)",
        },
        group: Group::Limits,
        help: "Stop with status `gaplimit` once the relative gap is at most `FRAC`, in `[0, 1)`. \
               `0` solves to a proven optimum.",
        default: Some(|o| o.mip_gap.to_string()),
        setting: None,
        fields: &[field!(mip_gap)],
        apply: |p, v| {
            let g: f64 = count("--mip-gap", v)?;
            if !(0.0..1.0).contains(&g) {
                return Err(format!("--mip-gap must be in [0, 1), got {v}"));
            }
            p.opts.mip_gap = g;
            Ok(())
        },
    },
    Flag {
        name: "--heur-fp",
        value: Value::None,
        group: Group::Heuristics,
        help: "Run the feasibility pump at the root when no integer point is known.",
        default: Some(|o| on_off(o.heur_fp)),
        setting: Some(Setting {
            key: "mip.heuristics.use",
            item: Some("pump"),
        }),
        fields: &[field!(heur_fp)],
        apply: |p, _| {
            p.opts.heur_fp = true;
            Ok(())
        },
    },
    Flag {
        name: "--dive",
        value: Value::None,
        group: Group::Heuristics,
        help: "Run a rounding dive.",
        default: Some(|o| on_off(o.dive)),
        setting: Some(Setting {
            key: "mip.heuristics.use",
            item: Some("dive"),
        }),
        fields: &[field!(dive)],
        apply: |p, _| {
            p.opts.dive = true;
            Ok(())
        },
    },
    Flag {
        name: "--fix-propagate",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Fix-and-propagate at the root when the root point is fractional and no integer \
               point is known.",
        default: Some(|o| on_off(o.fix_propagate)),
        setting: Some(Setting {
            key: "mip.heuristics.use",
            item: Some("fix-propagate"),
        }),
        fields: &[field!(fix_propagate)],
        apply: |p, v| {
            p.opts.fix_propagate = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--sub-mip",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Solve a sub-MIP around the root LP point, under a node and time budget.",
        default: Some(|o| on_off(o.sub_mip)),
        setting: Some(Setting {
            key: "mip.heuristics.use",
            item: Some("sub-mip"),
        }),
        fields: &[field!(sub_mip)],
        apply: |p, v| {
            p.opts.sub_mip = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--sub-mip-rate",
        value: Value::Choice(&["fixed", "adaptive"]),
        group: Group::Heuristics,
        help: "How much of the model a sub-MIP fixes. `adaptive` adjusts the share after each \
               sub-MIP.",
        default: Some(|o| {
            if o.sub_mip_adaptive {
                "adaptive"
            } else {
                "fixed"
            }
            .to_owned()
        }),
        setting: None,
        fields: &[field!(sub_mip_adaptive)],
        apply: |p, v| {
            p.opts.sub_mip_adaptive = v == "adaptive";
            Ok(())
        },
    },
    Flag {
        name: "--closed-root",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "When the root heuristics find no point, cut on past the closed root bound and \
               solve RENS around that point.",
        default: Some(|o| on_off(o.closed_root)),
        setting: None,
        fields: &[field!(closed_root)],
        apply: |p, v| {
            p.opts.closed_root = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--closed-root-ladder",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "In the closed-root phase, cut 1, 2, 4, ... rounds at a time and solve RENS after \
               each stretch until it finds a point.",
        default: Some(|o| on_off(o.closed_root_ladder)),
        setting: None,
        fields: &[field!(closed_root_ladder)],
        apply: |p, v| {
            p.opts.closed_root_ladder = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--closed-root-loop",
        value: ON_OFF,
        group: Group::Cuts,
        help: "When the root cut loop leaves the bound unmoved, run it again with clique and \
               zero-half cuts and keep that relaxation if it moves the bound.",
        default: Some(|o| on_off(o.closed_root_loop)),
        setting: None,
        fields: &[field!(closed_root_loop)],
        apply: |p, v| {
            p.opts.closed_root_loop = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--fixprop-flips",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Heuristics,
        help: "The number of undone fixings, retries and backtracks one fix-and-propagate walk \
               may spend.",
        default: Some(|o| o.fixprop_flips.to_string()),
        setting: None,
        fields: &[field!(fixprop_flips)],
        apply: |p, v| {
            p.opts.fixprop_flips = count("--fixprop-flips", v)?;
            Ok(())
        },
    },
    Flag {
        name: "--fixprop-backtrack",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Backtrack to the latest fixing with an untried value when a column contradicts \
               at both values.",
        default: Some(|o| on_off(o.fixprop_backtrack)),
        setting: None,
        fields: &[field!(fixprop_backtrack)],
        apply: |p, v| {
            p.opts.fixprop_backtrack = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--fixprop-repair",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Repair a contradicting fixing by shifting the columns already fixed before undoing \
               it.",
        default: Some(|o| on_off(o.fixprop_repair)),
        setting: None,
        fields: &[field!(fixprop_repair)],
        apply: |p, v| {
            p.opts.fixprop_repair = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--fixprop-before-cuts",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Walk fix-and-propagate from the root LP's point, before the root cut loop, instead \
               of from the cut loop's point after it.",
        default: Some(|o| on_off(o.fixprop_before_cuts)),
        setting: None,
        fields: &[field!(fixprop_before_cuts)],
        apply: |p, v| {
            p.opts.fixprop_before_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--root-lp",
        value: Value::Choice(&["dual", "ipm", "race"]),
        group: Group::Cuts,
        help: "Solve the root LP by the dual simplex, by the interior-point method crossed over \
               to a basis, or by both raced.",
        default: Some(|o| {
            match o.root_lp {
                RootLp::Dual => "dual",
                RootLp::Ipm => "ipm",
                RootLp::Race => "race",
            }
            .to_owned()
        }),
        setting: None,
        fields: &[field!(root_lp)],
        apply: |p, v| {
            p.opts.root_lp = match v {
                "ipm" => RootLp::Ipm,
                "race" => RootLp::Race,
                _ => RootLp::Dual,
            };
            Ok(())
        },
    },
    Flag {
        name: "--root-ipm-head-start",
        value: Value::Text {
            metavar: "SECS",
            needs: "a number",
        },
        group: Group::Cuts,
        help: "In the raced root LP, start the interior-point method only once the root LP has \
               run this many seconds.",
        default: Some(|o| o.root_ipm_head_start.to_string()),
        setting: None,
        fields: &[field!(root_ipm_head_start)],
        apply: |p, v| {
            p.opts.root_ipm_head_start = stop_rule("--root-ipm-head-start", v, true)?;
            Ok(())
        },
    },
    Flag {
        name: "--root-cuts",
        value: Value::Optional(&["on", "off"]),
        group: Group::Cuts,
        help: "Run the root cut loop. The option without a value means `on`.",
        default: Some(|o| on_off(o.root_cuts)),
        setting: None,
        fields: &[field!(root_cuts)],
        apply: |p, v| {
            p.opts.root_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--root-cut-rounds",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Cuts,
        help: "The most rounds of the root cut loop.",
        default: Some(|o| o.root_cut_stops.max_rounds.to_string()),
        setting: None,
        fields: &[field!(root_cut_stops.max_rounds)],
        apply: |p, v| {
            p.opts.root_cut_stops.max_rounds = count("--root-cut-rounds", v)?;
            Ok(())
        },
    },
    Flag {
        name: "--root-cut-per-round",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Cuts,
        help: "The most cuts one round adds.",
        default: Some(|o| o.root_cut_per_round.to_string()),
        setting: None,
        fields: &[field!(root_cut_per_round)],
        apply: |p, v| {
            let k: usize = count("--root-cut-per-round", v)?;
            if k == 0 {
                return Err("--root-cut-per-round must be at least 1".into());
            }
            p.opts.root_cut_per_round = k;
            Ok(())
        },
    },
    Flag {
        name: "--root-cut-tailoff",
        value: Value::Text {
            metavar: "F",
            needs: "a number",
        },
        group: Group::Cuts,
        help: "End the loop when a round improves the bound by less than this relative amount.",
        default: Some(|o| o.root_cut_stops.tailoff.to_string()),
        setting: None,
        fields: &[field!(root_cut_stops.tailoff)],
        apply: |p, v| {
            p.opts.root_cut_stops.tailoff = stop_rule("--root-cut-tailoff", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "--root-cut-pool-share",
        value: Value::Text {
            metavar: "S",
            needs: "a number",
        },
        group: Group::Cuts,
        help: "The cut pool's nonzero budget as a share of the model's nonzeros. `inf` sets no \
               budget.",
        default: Some(|o| o.root_cut_stops.pool_nnz_share.to_string()),
        setting: None,
        fields: &[field!(root_cut_stops.pool_nnz_share)],
        apply: |p, v| {
            p.opts.root_cut_stops.pool_nnz_share = stop_rule("--root-cut-pool-share", v, true)?;
            Ok(())
        },
    },
    Flag {
        name: "--root-cut-freeze",
        value: Value::Choice(&["binding", "dual"]),
        group: Group::Cuts,
        help: "Which binding cuts the pool keeps when the loop ends: all of them, or those with a \
               nonzero row dual.",
        default: Some(|o| o.root_cut_freeze.as_str().to_owned()),
        setting: None,
        fields: &[field!(root_cut_freeze)],
        apply: |p, v| {
            p.opts.root_cut_freeze = if v == "dual" {
                Freeze::Dual
            } else {
                Freeze::Binding
            };
            Ok(())
        },
    },
    Flag {
        name: "--root-cut-effort",
        value: Value::Text {
            metavar: "LPS",
            needs: "a number",
        },
        group: Group::Cuts,
        help: "The loop's time budget, in multiples of the root LP's solve time.",
        default: Some(|o| o.root_cut_stops.effort_lps.to_string()),
        setting: None,
        fields: &[field!(root_cut_stops.effort_lps)],
        apply: |p, v| {
            p.opts.root_cut_stops.effort_lps = stop_rule("--root-cut-effort", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "--root-cut-floor",
        value: Value::Text {
            metavar: "SECS",
            needs: "a number",
        },
        group: Group::Cuts,
        help: "The loop's time budget is at least this many seconds.",
        default: Some(|o| o.root_cut_stops.effort_floor_secs.to_string()),
        setting: None,
        fields: &[field!(root_cut_stops.effort_floor_secs)],
        apply: |p, v| {
            p.opts.root_cut_stops.effort_floor_secs = stop_rule("--root-cut-floor", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "--root-cut-time-share",
        value: Value::Text {
            metavar: "F",
            needs: "a number",
        },
        group: Group::Cuts,
        help: "The loop's time budget is at most this share of the time limit.",
        default: Some(|o| o.root_cut_stops.time_share.to_string()),
        setting: None,
        fields: &[field!(root_cut_stops.time_share)],
        apply: |p, v| {
            p.opts.root_cut_stops.time_share = stop_rule("--root-cut-time-share", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "--cut-aggregation",
        value: ON_OFF,
        group: Group::Cuts,
        help: "c-MIR cuts from aggregations of rows.",
        default: Some(|o| on_off(o.cut_aggregation)),
        setting: Some(Setting {
            key: "mip.cuts.separators.use",
            item: Some("aggregation"),
        }),
        fields: &[field!(cut_aggregation)],
        apply: |p, v| {
            p.opts.cut_aggregation = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--cover-cuts",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Lifted knapsack and flow cover cuts as candidates beside c-MIR.",
        default: Some(|o| on_off(o.cover_cuts)),
        setting: None,
        fields: &[field!(cover_cuts)],
        apply: |p, v| {
            p.opts.cover_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--cut-aggregation-rules",
        value: Value::Choice(&["nearest", "signed"]),
        group: Group::Cuts,
        help: "How the aggregation complements and eliminates continuous variables.",
        default: Some(|o| {
            match o.cut_aggregation_rules {
                AggregationRules::Nearest => "nearest",
                AggregationRules::Signed => "signed",
            }
            .to_owned()
        }),
        setting: None,
        fields: &[field!(cut_aggregation_rules)],
        apply: |p, v| {
            p.opts.cut_aggregation_rules = if v == "signed" {
                AggregationRules::Signed
            } else {
                AggregationRules::Nearest
            };
            Ok(())
        },
    },
    Flag {
        name: "--clique-cuts",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Build a clique table and separate clique cuts.",
        default: Some(|o| on_off(o.clique_cuts)),
        setting: Some(Setting {
            key: "mip.cuts.separators.use",
            item: Some("clique"),
        }),
        fields: &[field!(clique_cuts)],
        apply: |p, v| {
            p.opts.clique_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--zero-half-cuts",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Separate zero-half cuts.",
        default: Some(|o| on_off(o.zero_half_cuts)),
        setting: Some(Setting {
            key: "mip.cuts.separators.use",
            item: Some("zero-half"),
        }),
        fields: &[field!(zero_half_cuts)],
        apply: |p, v| {
            p.opts.zero_half_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--cmir-f0-max",
        value: Value::Text {
            metavar: "F",
            needs: "a value in (0.5, 1)",
        },
        group: Group::Cuts,
        help: "The largest fractional part of the right-hand side a c-MIR cut may have, in \
               `(0.5, 1)`.",
        default: Some(|o| o.cmir_f0_max.to_string()),
        setting: None,
        fields: &[field!(cmir_f0_max)],
        apply: |p, v| {
            let f: f64 = count("--cmir-f0-max", v)?;
            if !(f > 0.5 && f < 1.0) {
                return Err(format!("--cmir-f0-max must be in (0.5, 1), got {v}"));
            }
            p.opts.cmir_f0_max = f;
            Ok(())
        },
    },
    Flag {
        name: "--node-handle",
        value: ON_OFF,
        group: Group::Search,
        help: "Solve each racer's node LPs on one persistent warm-start handle, so a child solved \
               right after its parent reuses the parent's factorization.",
        default: Some(|o| on_off(o.node_handle)),
        setting: None,
        fields: &[field!(node_handle)],
        apply: |p, v| {
            p.opts.node_handle = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--propagation",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Domain propagation before the root LP and at every node.",
        default: Some(|o| on_off(o.propagation)),
        setting: None,
        fields: &[field!(propagation)],
        apply: |p, v| {
            p.opts.propagation = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--reduced-cost-fixing",
        value: ON_OFF,
        group: Group::Search,
        help: "Once an integer point is known, tighten bounds from LP reduced costs, at the root \
               and at nodes.",
        default: Some(|o| on_off(o.reduced_cost_fixing)),
        setting: None,
        fields: &[field!(reduced_cost_fixing)],
        apply: |p, v| {
            p.opts.reduced_cost_fixing = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--restart",
        value: ON_OFF,
        group: Group::Search,
        help: "After the root, restart the search on a presolved model when root fixings fix \
               enough integer columns.",
        default: Some(|o| on_off(o.restart)),
        setting: None,
        fields: &[field!(restart)],
        apply: |p, v| {
            p.opts.restart = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--restart-share",
        value: Value::Text {
            metavar: "F",
            needs: "a value in (0, 1]",
        },
        group: Group::Search,
        help: "The share of free integer columns the fixings must fix for a restart, in `(0, 1]`.",
        default: Some(|o| o.restart_share.to_string()),
        setting: None,
        fields: &[field!(restart_share)],
        apply: |p, v| {
            let f: f64 = count("--restart-share", v)?;
            if !(f > 0.0 && f <= 1.0) {
                return Err(format!("--restart-share must be in (0, 1], got {v}"));
            }
            p.opts.restart_share = f;
            Ok(())
        },
    },
    Flag {
        name: "--heur-queue",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run the pump, the dive and the sub-MIP beside the racers instead of before the \
               tree.",
        default: Some(|o| on_off(o.heur_queue)),
        setting: None,
        fields: &[field!(heur_queue)],
        apply: |p, v| {
            p.opts.heur_queue = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--heur-one-racer",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "With one racer, run the heuristics worker's work on the racer between nodes.",
        default: Some(|o| on_off(o.heur_one_racer)),
        setting: None,
        fields: &[field!(heur_one_racer)],
        apply: |p, v| {
            p.opts.heur_one_racer = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--heur-time",
        value: Value::Choice(&["thread", "idle"]),
        group: Group::Heuristics,
        help: "With `--heur-queue on`: run the queued heuristics on a thread of their own, or in \
               the racers' idle time.",
        default: Some(|o| {
            match o.heur_time {
                HeurTime::Thread => "thread",
                HeurTime::Idle => "idle",
            }
            .to_owned()
        }),
        setting: None,
        fields: &[field!(heur_time)],
        apply: |p, v| {
            p.opts.heur_time = if v == "idle" {
                HeurTime::Idle
            } else {
                HeurTime::Thread
            };
            Ok(())
        },
    },
    Flag {
        name: "--feasibility-jump",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "With a heuristics worker of its own: search for a first point by feasibility jump \
               from the start, beside the root LP.",
        default: Some(|o| on_off(o.feasibility_jump)),
        setting: None,
        fields: &[field!(feasibility_jump)],
        apply: |p, v| {
            p.opts.feasibility_jump = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--crossover",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "On the heuristics worker, cross the incumbent with earlier incumbents by a sub-MIP \
               over the columns they disagree on.",
        default: Some(|o| on_off(o.crossover)),
        setting: None,
        fields: &[field!(crossover)],
        apply: |p, v| {
            p.opts.crossover = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--proximity",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "When a sub-MIP finds no point, search the whole model for a better point nearest \
               the incumbent.",
        default: Some(|o| on_off(o.proximity)),
        setting: None,
        fields: &[field!(proximity)],
        apply: |p, v| {
            p.opts.proximity = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--feasible-rounding",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "At the root, round the optimum of the LP over the relaxation's inner parallel set, \
               feasible on a granular model.",
        default: Some(|o| on_off(o.feasible_rounding)),
        setting: None,
        fields: &[field!(feasible_rounding)],
        apply: |p, v| {
            p.opts.feasible_rounding = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--feasible-rounding-equalities",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "With feasible rounding, eliminate the integer equalities first and round in the \
               reduced space.",
        default: Some(|o| on_off(o.feasible_rounding_equalities)),
        setting: None,
        fields: &[field!(feasible_rounding_equalities)],
        apply: |p, v| {
            p.opts.feasible_rounding_equalities = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--local-mip",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "While the heuristics worker is idle, improve the incumbent by an objective-driven \
               local search.",
        default: Some(|o| on_off(o.local_mip)),
        setting: None,
        fields: &[field!(local_mip)],
        apply: |p, v| {
            p.opts.local_mip = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--brancher",
        value: Value::Text {
            metavar: "most-fractional|pseudocost|reliability",
            needs: "a value (most-fractional|pseudocost|reliability, or a plugin's)",
        },
        group: Group::Branching,
        help: "The branching rule: `reliability`, `pseudocost`, `most-fractional`, or a plugin's.",
        default: Some(|_| DEFAULT_BRANCHING.to_owned()),
        setting: Some(Setting {
            key: "mip.branching.use",
            item: None,
        }),
        fields: &[],
        apply: |p, v| {
            p.flags.rule = Some(v.to_owned());
            Ok(())
        },
    },
    Flag {
        name: "--pseudocost-table",
        value: Value::Choice(&["racer", "fleet"]),
        group: Group::Branching,
        help: "Where `reliability` or `pseudocost` keeps its pseudocosts: one table all racers \
               read and write (`fleet`), or one per racer (`racer`).",
        default: Some(|_| rule_default(DEFAULT_BRANCHING, "table")),
        setting: Some(Setting {
            key: "mip.branching.<rule>.table",
            item: None,
        }),
        fields: &[],
        apply: |p, v| {
            p.flags.table = Some(if v == "racer" { "racer" } else { "fleet" });
            Ok(())
        },
    },
    Flag {
        name: "--sb-budget",
        value: Value::Text {
            metavar: "QUOT",
            needs: "a value (a quotient)",
        },
        group: Group::Branching,
        help: "With `reliability`: below the root, strong branching may spend `QUOT` simplex \
               iterations per iteration of the racer's other LPs.",
        default: Some(|_| rule_default("reliability", "sb_budget")),
        setting: Some(Setting {
            key: "mip.branching.reliability.sb_budget",
            item: None,
        }),
        fields: &[],
        apply: |p, v| {
            let q: f64 = count("--sb-budget", v)?;
            if !q.is_finite() || q < 0.0 {
                return Err(format!("--sb-budget must be finite and >= 0, got {v}"));
            }
            p.flags.sb_budget = Some(q);
            Ok(())
        },
    },
    Flag {
        name: "--sb-chain",
        value: ON_OFF,
        group: Group::Branching,
        help: "With `reliability`: start each strong-branching LP from the previous one's final \
               basis at the same node.",
        default: Some(|_| rule_default("reliability", "chain")),
        setting: Some(Setting {
            key: "mip.branching.reliability.chain",
            item: None,
        }),
        fields: &[],
        apply: |p, v| {
            p.flags.sb_chain = Some(v == "on");
            Ok(())
        },
    },
    Flag {
        name: "--sb-parallel-root",
        value: ON_OFF,
        group: Group::Branching,
        help: "At the root, solve strong branching's LPs on racers that are waiting for work.",
        default: Some(|o| on_off(o.sb_parallel_root)),
        setting: None,
        fields: &[field!(sb_parallel_root)],
        apply: |p, v| {
            p.opts.sb_parallel_root = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--dse-reopt-per-row-below",
        value: Value::Text {
            metavar: "M",
            needs: "a value (rows)",
        },
        group: Group::Search,
        help: "For node re-solves of models with fewer than `M` rows, recompute dual \
               steepest-edge weights row by row.",
        default: Some(|o| {
            o.lp.dse_reopt_per_row_below
                .map_or_else(|| "off".to_owned(), |m| m.to_string())
        }),
        setting: None,
        fields: &[field!(lp.dse_reopt_per_row_below)],
        apply: |p, v| {
            let m: usize = count("--dse-reopt-per-row-below", v)?;
            if m == 0 {
                return Err("--dse-reopt-per-row-below must be positive".into());
            }
            p.opts.lp.dse_reopt_per_row_below = Some(m);
            Ok(())
        },
    },
    Flag {
        name: "--racers",
        value: Value::Text {
            metavar: "N|auto",
            needs: "a value (N or auto)",
        },
        group: Group::Parallelism,
        help: "The number of racers, each on its own thread. `auto` is one per physical core the \
               process may run on. `1` is a deterministic search.",
        default: Some(|o| {
            if o.racers == crate::physical_cores() {
                "auto".to_owned()
            } else {
                o.racers.to_string()
            }
        }),
        setting: None,
        fields: &[Field {
            path: "racers",
            value: |o| {
                if o.racers == crate::physical_cores() {
                    "physical_cores()".to_owned()
                } else {
                    format!("{:?}", o.racers)
                }
            },
        }],
        apply: |p, v| {
            p.opts.racers = if v == "auto" {
                crate::physical_cores()
            } else {
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("bad --racers {v:?} (expected N or auto)"))?;
                if n == 0 {
                    return Err("--racers must be at least 1".into());
                }
                n
            };
            Ok(())
        },
    },
    Flag {
        name: "--stats",
        value: Value::None,
        group: Group::InputOutput,
        help: "Print `stats.*` lines after the result.",
        default: Some(|_| on_off(Parsed::default().stats)),
        setting: None,
        fields: &[],
        apply: |p, _| {
            p.stats = true;
            Ok(())
        },
    },
    Flag {
        name: "--solution",
        value: Value::None,
        group: Group::InputOutput,
        help: "Print the best point as `sol.<name>=<value>` lines.",
        default: Some(|_| on_off(Parsed::default().solution)),
        setting: None,
        fields: &[],
        apply: |p, _| {
            p.solution = true;
            Ok(())
        },
    },
    Flag {
        name: "--presolve",
        value: Value::Choice(&["on", "off", "default"]),
        group: Group::Presolve,
        help: "Search on the model reduced by presolve rules that keep every integer solution. \
               `default` is the default.",
        default: Some(|o| on_off(o.presolve)),
        setting: None,
        fields: &[field!(presolve)],
        apply: |p, v| {
            p.opts.presolve = match v {
                "default" => Options::default().presolve,
                v => v == "on",
            };
            Ok(())
        },
    },
    Flag {
        name: "--presolve-pairs",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Also run presolve's pairwise dominated-column rule.",
        default: Some(|o| on_off(o.presolve_dominated_pairs)),
        setting: None,
        fields: &[field!(presolve_dominated_pairs)],
        apply: |p, v| {
            p.opts.presolve_dominated_pairs = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--parity",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Check integer equations for a contradiction modulo 2 before the search.",
        default: Some(|o| on_off(o.parity)),
        setting: None,
        fields: &[field!(parity)],
        apply: |p, v| {
            p.opts.parity = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--probing",
        value: Value::Choice(&["on", "off", "race"]),
        group: Group::Presolve,
        help: "Probe every binary column. `race` probes on a thread of its own while the root LP \
               solves; `on` probes before the search.",
        default: Some(|o| {
            match (o.probing, o.probing_race) {
                (_, true) => "race",
                (true, false) => "on",
                (false, false) => "off",
            }
            .to_owned()
        }),
        setting: None,
        fields: &[field!(probing), field!(probing_race)],
        apply: |p, v| {
            (p.opts.probing, p.opts.probing_race) = match v {
                "on" => (true, false),
                "race" => (false, true),
                _ => (false, false),
            };
            Ok(())
        },
    },
    Flag {
        name: "--probing-passes",
        value: Value::Text {
            metavar: "P",
            needs: "a number",
        },
        group: Group::Presolve,
        help: "Probing's work budget, in passes over the model's nonzeros.",
        default: Some(|o| o.probing_budget.total_passes.to_string()),
        setting: None,
        fields: &[field!(probing_budget.total_passes)],
        apply: |p, v| {
            p.opts.probing_budget.total_passes = passes("--probing-passes", v)?;
            Ok(())
        },
    },
    Flag {
        name: "--probing-side-passes",
        value: Value::Text {
            metavar: "S",
            needs: "a number",
        },
        group: Group::Presolve,
        help: "The budget of one side of one probe, in passes over the model's nonzeros.",
        default: Some(|o| o.probing_budget.side_passes.to_string()),
        setting: None,
        fields: &[field!(probing_budget.side_passes)],
        apply: |p, v| {
            p.opts.probing_budget.side_passes = passes("--probing-side-passes", v)?;
            Ok(())
        },
    },
    Flag {
        name: "--probing-stall",
        value: Value::Text {
            metavar: "K",
            needs: "a count (0 turns it off)",
        },
        group: Group::Presolve,
        help: "Stop probing after `K` probes in a row that find nothing. `0` never stops for this \
               reason.",
        default: Some(|o| o.probing_budget.stall.unwrap_or(0).to_string()),
        setting: None,
        fields: &[field!(probing_budget.stall)],
        apply: |p, v| {
            let k: usize = count("--probing-stall", v)?;
            p.opts.probing_budget.stall = (k > 0).then_some(k);
            Ok(())
        },
    },
    Flag {
        name: "--cutoff-probing",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Each time the incumbent improves, probe the binaries with the objective cutoff as \
               a row; probes that leave no better point prove the incumbent optimal.",
        default: Some(|o| on_off(o.cutoff_probing)),
        setting: None,
        fields: &[field!(cutoff_probing)],
        apply: |p, v| {
            p.opts.cutoff_probing = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--probing-order",
        value: Value::Choice(&["most-rows", "fewest-rows"]),
        group: Group::Presolve,
        help: "Probe the binaries in more rows first, or in fewer rows first.",
        default: Some(|o| {
            if o.probing_budget.fewest_rows_first {
                "fewest-rows"
            } else {
                "most-rows"
            }
            .to_owned()
        }),
        setting: None,
        fields: &[field!(probing_budget.fewest_rows_first)],
        apply: |p, v| {
            p.opts.probing_budget.fewest_rows_first = v == "fewest-rows";
            Ok(())
        },
    },
    Flag {
        name: "--probing-partitions",
        value: ON_OFF,
        group: Group::Presolve,
        help: "The second racing probe probes each set-partitioning row first, one branch per \
               member.",
        default: Some(|o| on_off(o.probing_budget.partition_rows)),
        setting: None,
        fields: &[field!(probing_budget.partition_rows)],
        apply: |p, v| {
            p.opts.probing_budget.partition_rows = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--probing-both-orders",
        value: ON_OFF,
        group: Group::Presolve,
        help: "When probing races the root, probe in both orders on two helpers; the first \
               result that restarts the search decides it.",
        default: Some(|o| on_off(o.probing_both_orders)),
        setting: None,
        fields: &[field!(probing_both_orders)],
        apply: |p, v| {
            p.opts.probing_both_orders = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--root-lp-yields",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Stop the root LP once probing that races it has a result that restarts the search.",
        default: Some(|o| on_off(o.root_lp_yields)),
        setting: None,
        fields: &[field!(root_lp_yields)],
        apply: |p, v| {
            p.opts.root_lp_yields = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--symmetry",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Find the model's symmetries and add symmetry-breaking cuts and fixings. The \
               optimal value does not change; which optimal point is returned can.",
        default: Some(|o| on_off(o.symmetry)),
        setting: None,
        fields: &[field!(symmetry)],
        apply: |p, v| {
            p.opts.symmetry = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--dual-aggregation",
        value: ON_OFF,
        group: Group::Presolve,
        help: "After presolve, set binaries that a dual argument lets follow a switch equal to it.",
        default: Some(|o| on_off(o.dual_aggregation)),
        setting: None,
        fields: &[field!(dual_aggregation)],
        apply: |p, v| {
            p.opts.dual_aggregation = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--coefficient-strengthening",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Shrink integer columns' coefficients in one-sided rows to the row's excess before the \
               search.",
        default: Some(|o| on_off(o.coefficient_strengthening)),
        setting: None,
        fields: &[field!(coefficient_strengthening)],
        apply: |p, v| {
            p.opts.coefficient_strengthening = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--symmetry-orbitopes",
        value: ON_OFF,
        group: Group::Presolve,
        help: "With --symmetry, fix the columns of a full orbitope's packing rows in place of \
               Schreier-Sims cuts.",
        default: Some(|o| on_off(o.symmetry_orbitopes)),
        setting: None,
        fields: &[field!(symmetry_orbitopes)],
        apply: |p, v| {
            p.opts.symmetry_orbitopes = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--output",
        value: Value::Choice(&["silent", "familiar", "fancy"]),
        group: Group::InputOutput,
        help: "A progress log on stderr: `familiar` is a table, `fancy` a live display for a \
               terminal.",
        default: Some(|_| {
            match Output::default() {
                Output::Silent => "silent",
                Output::Familiar => "familiar",
                Output::Fancy => "fancy",
            }
            .to_owned()
        }),
        setting: None,
        fields: &[],
        apply: |p, v| {
            p.output = match v {
                "familiar" => Output::Familiar,
                "fancy" => Output::Fancy,
                _ => Output::Silent,
            };
            Ok(())
        },
    },
    Flag {
        name: "--set",
        value: Value::Text {
            metavar: "KEY=VALUE",
            needs: "a value (KEY=VALUE)",
        },
        group: Group::Settings,
        help: "Set one setting. Repeatable; applied after `--config`.",
        default: None,
        setting: None,
        fields: &[],
        apply: |p, v| p.tree.set_text(v),
    },
    Flag {
        name: "--config",
        value: Value::Text {
            metavar: "FILE.toml",
            needs: "a file",
        },
        group: Group::Settings,
        help: "Read settings from a TOML file.",
        default: None,
        setting: None,
        fields: &[],
        apply: |p, v| {
            let text = std::fs::read_to_string(v)
                .map_err(|e| format!("--config {v}: cannot read it: {e}"))?;
            p.tree
                .read_toml(&text)
                .map_err(|e| format!("--config {v}: {e}"))
        },
    },
    Flag {
        name: "--plugin",
        value: Value::Text {
            metavar: "PATH",
            needs: "a library or a directory",
        },
        group: Group::Settings,
        help: "Load a plugin library, or every library in a directory. Repeatable.",
        default: None,
        setting: None,
        fields: &[],
        apply: |p, v| {
            p.tree.plugin_paths.push(v.to_owned());
            Ok(())
        },
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The usage line the parser printed before it read its options from the table. The MILP
    /// benchmark harness matches this text, so the table's order and spellings must reproduce it.
    const USAGE_BEFORE_THE_TABLE: &str = "usage: einheit-mip <instance.mps|instance.lp> \
[--mps-format free|fixed|auto] \
[--time-limit SECS] [--node-limit N] [--memory-limit MIB] [--mip-gap FRAC] [--heur-fp] [--dive] [--fix-propagate on|off] [--sub-mip on|off] [--sub-mip-rate fixed|adaptive] [--closed-root on|off] [--closed-root-ladder on|off] [--closed-root-loop on|off] [--fixprop-flips N] [--fixprop-backtrack on|off] [--fixprop-repair on|off] \
[--fixprop-before-cuts on|off] [--root-lp dual|ipm|race] [--root-ipm-head-start SECS] [--root-cuts [on|off]] [--root-cut-rounds N] [--root-cut-per-round N] [--root-cut-tailoff F] [--root-cut-pool-share S] \
[--root-cut-freeze binding|dual] [--root-cut-effort LPS] [--root-cut-floor SECS] [--root-cut-time-share F] \
[--cut-aggregation on|off] [--cover-cuts on|off] [--cut-aggregation-rules nearest|signed] [--clique-cuts on|off] [--zero-half-cuts on|off] [--cmir-f0-max F] [--node-handle on|off] [--propagation on|off] [--reduced-cost-fixing on|off] [--restart on|off] [--restart-share F] [--heur-queue on|off] [--heur-one-racer on|off] [--heur-time thread|idle] [--feasibility-jump on|off] [--crossover on|off] [--proximity on|off] [--feasible-rounding on|off] [--feasible-rounding-equalities on|off] [--local-mip on|off] \
[--brancher most-fractional|pseudocost|reliability] [--pseudocost-table racer|fleet] [--sb-budget QUOT] [--sb-chain on|off] [--sb-parallel-root on|off] [--dse-reopt-per-row-below M] [--racers N|auto] [--stats] [--solution] \
[--presolve on|off|default] [--presolve-pairs on|off] [--parity on|off] [--probing on|off|race] [--probing-passes P] [--probing-side-passes S] [--probing-stall K] [--cutoff-probing on|off] [--probing-order most-rows|fewest-rows] [--probing-partitions on|off] [--probing-both-orders on|off] [--root-lp-yields on|off] [--symmetry on|off] [--dual-aggregation on|off] [--coefficient-strengthening on|off] [--symmetry-orbitopes on|off] [--output silent|familiar|fancy] \
[--set KEY=VALUE] [--config FILE.toml] [--plugin PATH]";

    #[test]
    fn the_usage_line_is_the_one_the_harness_matches() {
        assert_eq!(usage("einheit-mip"), USAGE_BEFORE_THE_TABLE);
    }

    #[test]
    fn every_option_is_named_once() {
        for (i, f) in FLAGS.iter().enumerate() {
            assert!(f.name.starts_with("--"), "{}", f.name);
            assert!(
                FLAGS[..i].iter().all(|g| g.name != f.name),
                "{} is in the table twice",
                f.name
            );
            assert!(!f.help.is_empty(), "{} has no help", f.name);
        }
    }

    /// Each option's documented default is what a run without the option uses: parsing the
    /// default back leaves the options where `Options::default()` put them.
    #[test]
    fn each_default_parses_back_to_the_default_options() {
        let defaults = Options::default();
        for f in FLAGS {
            let Some(default) = f.default else { continue };
            let text = default(&defaults);
            let mut parsed = Parsed::default();
            let args: Vec<String> = match f.value {
                // A switch's default is `off`, which it cannot be given; nothing to parse.
                Value::None => {
                    assert_eq!(text, "off", "{}", f.name);
                    continue;
                }
                // A limit or a budget whose default is the absence of a value, which no value
                // given to it spells.
                Value::Text { .. } if matches!(text.as_str(), "none" | "off") => continue,
                _ => vec![text.clone()],
            };
            let mut it = args.iter().peekable();
            f.parse(&mut it, &mut parsed)
                .unwrap_or_else(|e| panic!("{} {text}: {e}", f.name));
            for field in f.fields {
                assert_eq!(
                    (field.value)(&parsed.opts),
                    (field.value)(&defaults),
                    "{} {text} moved `{}`",
                    f.name,
                    field.path
                );
            }
        }
    }

    #[test]
    fn a_choice_is_checked_before_it_is_applied() {
        let mut parsed = Parsed::default();
        let args = ["maybe".to_owned()];
        let err = flag("--symmetry")
            .unwrap()
            .parse(&mut args.iter().peekable(), &mut parsed)
            .unwrap_err();
        assert!(
            err.contains("--symmetry") && err.contains("on|off"),
            "{err}"
        );
        let none: Vec<String> = Vec::new();
        let err = flag("--symmetry")
            .unwrap()
            .parse(&mut none.iter().peekable(), &mut parsed)
            .unwrap_err();
        assert!(
            err.contains("--symmetry") && err.contains("on|off"),
            "{err}"
        );
    }
}
