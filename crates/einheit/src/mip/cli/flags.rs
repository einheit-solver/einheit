//! **The option table of `einheit mip`**: every command-line option and every `mip.*` value
//! setting, the value it takes, its default, what it does, the strategy it shares a component with,
//! and the [`Options`] fields it sets.
//!
//! An entry without a [`key`](Flag::key) is a command-line option: the input, the limits, the
//! outputs and the settings inputs. An entry with one is a solver setting, given in a `--config`
//! file or with `--set`; its [`name`](Flag::name) is the flag it replaced, which is no longer
//! accepted, and a command line that still spells it is told the setting to use
//! ([`former_flag_hint`]). `--racers` is both: a command-line option, and the setting
//! `mip.racers` ([`OPTIONS_WITH_A_SETTING`]).
//!
//! The parser, the settings tree and `einheit config` read this table, the usage line is printed
//! from it, and the docs site's reference is generated from it, so they cannot disagree. Its
//! order is the usage line's.

use std::iter::Peekable;
use std::slice::Iter;

use crate::lp::PrimalRatioTest;
use crate::model::mps::MpsFormat;
use crate::model::solution_file::SolutionFormat;

use crate::mip::cuts::{AggregationRules, CoverChoice, CutSelection, Freeze};
use crate::mip::fp;
use crate::mip::lexred::LexOrder;
use crate::mip::settings::Tree;
use crate::mip::{
    ClosedRootRestart, ClosedRootTrigger, HeurTime, ImpliedStrengthening, Options, RestartLate,
    RootLp,
};

/// One command-line option, or one `mip.*` value setting.
pub struct Flag {
    /// The option as typed, `--time-limit`. For a setting (a [`key`](Flag::key) is set) this is
    /// the flag the setting replaced, no longer accepted: the reference lists it beside the
    /// setting, and a command line that still spells it is told the setting to use. Empty for a
    /// setting that never had a flag.
    pub name: &'static str,
    /// The value it takes.
    pub value: Value,
    /// The part of the search it governs.
    pub group: Group,
    /// One or two sentences on what it does.
    pub help: &'static str,
    /// Its default as the command line spells it, or `None` when it holds no value.
    pub default: Option<fn(&Options) -> String>,
    /// The `mip.*` setting that holds the value, or `None` for a command-line option that holds
    /// none: a settings file or `--set` gives it a value, applied through the entry's own setter.
    /// An `on|off` setting also takes `true` and `false`.
    pub key: Option<&'static str>,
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

/// A count or share whose zero means its word (`off`, `auto`, `shipped`): the word as the
/// setting prints and takes it, zero as the option holds it.
fn zero_as(value: &str, word: &str) -> String {
    if value.parse::<f64>() == Ok(0.0) {
        word.to_owned()
    } else {
        value.to_owned()
    }
}

/// The value a setting printed by [`zero_as`] gives its option: its word is zero.
fn word_as_zero<'v>(value: &'v str, word: &str) -> &'v str {
    if value == word { "0" } else { value }
}

/// Turn the pump of `variant` on or off in `pumps`, keeping the others and their settings.
fn set_pump(pumps: &mut Vec<fp::PumpConfig>, variant: fp::PumpVariant, on: bool) {
    let has = pumps.iter().any(|c| c.variant == variant);
    if on && !has {
        pumps.push(fp::PumpConfig::of(variant));
    } else if !on {
        pumps.retain(|c| c.variant != variant);
    }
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
pub(crate) enum Output {
    /// `fancy` when stderr is a terminal, `silent` otherwise ([`Output::on`]).
    #[default]
    Auto,
    Silent,
    Familiar,
    Fancy,
}

impl Output {
    /// The mode that runs: `auto` becomes `fancy` when stderr is a terminal that is not
    /// `TERM=dumb`, and `silent` otherwise, so a pipe, a log file or a harness gets no HUD.
    /// Every other mode is kept.
    pub(super) fn on(self, terminal: bool, dumb: bool) -> Output {
        match self {
            Output::Auto if terminal && !dumb => Output::Fancy,
            Output::Auto => Output::Silent,
            other => other,
        }
    }
}

/// What the options on a command line said.
#[derive(Default)]
pub(crate) struct Parsed {
    pub(crate) opts: Options,
    pub(crate) tree: Tree,
    pub(crate) output: Output,
    pub(crate) stats: bool,
    pub(crate) solution: bool,
    pub(crate) solution_file: Option<String>,
    pub(crate) solution_format: SolutionFormat,
}

/// The command-line options that also hold a `mip.*` setting: run-level choices a user makes per
/// solve, like a limit, that a settings file may also fix: how the search's threads are split.
pub const OPTIONS_WITH_A_SETTING: [&str; 4] =
    ["--workers", "--racers", "--heuristic-workers", "--jumpers"];

impl Flag {
    /// Whether the entry is a command-line option rather than only a solver setting.
    #[must_use]
    pub fn is_option(&self) -> bool {
        self.key.is_none() || OPTIONS_WITH_A_SETTING.contains(&self.name)
    }
}

/// The command-line option named `name`, as typed (`--time-limit`). `None` for a name that is
/// not an option, the former flag of a setting included.
#[must_use]
pub fn flag(name: &str) -> Option<&'static Flag> {
    options().find(|f| f.name == name)
}

/// The command-line options, in the table's order.
pub fn options() -> impl Iterator<Item = &'static Flag> {
    FLAGS.iter().filter(|f| f.is_option())
}

/// The usage line, with `command` (`einheit mip`) as the command it names: every command-line
/// option, in the table's order.
///
/// Scripts that drive `einheit mip` match this text, so it must keep naming the command,
/// `--time-limit` and `--mip-gap`.
#[must_use]
pub fn usage(command: &str) -> String {
    let mut line = format!("usage: {command} <instance.mps|instance.lp>");
    for flag in options() {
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

    /// Check `value`, given glued to the option (`--racers=2`, `-sKEY=VALUE`), and record it in
    /// `parsed`.
    pub(super) fn parse_glued(&self, value: &str, parsed: &mut Parsed) -> Result<(), String> {
        let name = self.name;
        match self.value {
            Value::None => return Err(format!("{name} takes no value, got {value:?}")),
            Value::Optional(words) | Value::Choice(words) if !words.contains(&value) => {
                return Err(format!(
                    "bad {name} {value:?} (expected {})",
                    words.join("|")
                ));
            }
            _ => {}
        }
        (self.apply)(parsed, value)
    }

    /// Check `text`, the value a settings file or `--set` gave the option's [`key`](Flag::key),
    /// and record it in `parsed`. An `on|off` option's setting takes `true` and `false` as well.
    pub(super) fn set(&self, text: &str, parsed: &mut Parsed) -> Result<(), String> {
        let key = self.key.unwrap_or(self.name);
        let words = match self.value {
            Value::Optional(words) | Value::Choice(words) => words,
            _ => &[],
        };
        let text = match text {
            "true" if words.contains(&"on") => "on",
            "false" if words.contains(&"off") => "off",
            text => text,
        };
        if !words.is_empty() && !words.contains(&text) {
            let mut takes: Vec<&str> = words.to_vec();
            if words.contains(&"on") && words.contains(&"off") {
                takes.extend(["true", "false"]);
            }
            return Err(format!("`{key}` takes {}, got `{text}`", takes.join(" | ")));
        }
        (self.apply)(parsed, text).map_err(|why| {
            if why.contains(&format!("`{key}`")) {
                why
            } else {
                format!("`{key}`: {why}")
            }
        })
    }
}

impl Parsed {
    /// Apply the option values the settings tree recorded since the last call, in the order they
    /// were given: a settings file's and a `--set`'s take effect where they stand on the command
    /// line, as a flag's does.
    pub(crate) fn apply_settings(&mut self) -> Result<(), String> {
        for (key, text) in std::mem::take(&mut self.tree.values) {
            let flag = by_key(key).expect("the tree records only keys of the table");
            flag.set(&text, self)?;
        }
        Ok(())
    }
}

/// The option whose value the `mip.*` setting `key` holds.
#[must_use]
pub fn by_key(key: &str) -> Option<&'static Flag> {
    FLAGS.iter().find(|f| f.key == Some(key))
}

/// The command-line option an argument names and the value glued to it: `--time-limit=60` and
/// `-s KEY=VALUE`'s short forms `-c` and `-s`, with their value glued on or not (`-sKEY=VALUE`).
/// `None` for an argument that names no option, the former flag of a setting included.
#[must_use]
pub fn split(arg: &str) -> Option<(&'static Flag, Option<&str>)> {
    if let Some(long) = arg.strip_prefix("--") {
        let (name, value) = match long.split_once('=') {
            Some((name, value)) => (name, Some(value)),
            None => (long, None),
        };
        return options()
            .find(|f| f.name.strip_prefix("--") == Some(name))
            .map(|f| (f, value));
    }
    let rest = arg.strip_prefix('-')?;
    let long = match rest.chars().next()? {
        'c' => "--config",
        's' => "--set",
        _ => return None,
    };
    let value = (rest.len() > 1).then(|| &rest[1..]);
    flag(long).map(|f| (f, value))
}

/// The branching flags that became settings of the branching strategy rather than entries of this
/// table, with the setting each is now.
const FORMER_BRANCHING_FLAGS: [(&str, &str, &str); 4] = [
    ("--brancher", "mip.branching.use", "NAME"),
    ("--pseudocost-table", "mip.branching.table", "racer|fleet"),
    ("--sb-budget", "mip.branching.reliability.sb_budget", "QUOT"),
    (
        "--sb-chain",
        "mip.branching.reliability.chain",
        "true|false",
    ),
];

/// The note for an argument that spells a flag a setting replaced, naming the setting to use;
/// `None` for any other argument.
#[must_use]
pub fn former_flag_hint(arg: &str) -> Option<String> {
    let spelling = arg.split('=').next().unwrap_or(arg);
    if !spelling.starts_with("--") {
        return None;
    }
    let (key, value) = FLAGS
        .iter()
        .filter(|f| f.name == spelling && !f.is_option())
        .find_map(|f| {
            let value = match f.value {
                Value::None => "true".to_owned(),
                Value::Optional(&["on", "off"]) | Value::Choice(&["on", "off"]) => {
                    "true|false".to_owned()
                }
                Value::Optional(words) | Value::Choice(words) => words.join("|"),
                Value::Text { metavar, .. } => metavar.to_owned(),
            };
            f.key.map(|key| (key, value))
        })
        .or_else(|| {
            FORMER_BRANCHING_FLAGS
                .iter()
                .find(|(flag, ..)| *flag == spelling)
                .map(|&(_, key, value)| (key, value.to_owned()))
        })?;
    Some(format!(
        "note: `{spelling}` is now the solver setting `{key}`: pass `--set {key}={value}`, or put \
         it in a --config file (`einheit config` lists every setting)"
    ))
}

const ON_OFF: Value = Value::Choice(&["on", "off"]);

/// `on` or `off`, as the command line spells a switch's state.
fn on_off(on: bool) -> String {
    if on { "on" } else { "off" }.to_owned()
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
        key: None,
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
        key: None,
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
        key: None,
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
        key: None,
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
        name: "",
        value: ON_OFF,
        group: Group::Limits,
        help: "When memory runs short, give the worst open nodes to the shared pool in batches, \
               which writes what it cannot keep to disk on its own thread, instead of stopping \
               with status `memlimit`.",
        default: Some(|o| on_off(o.spill)),
        key: Some("mip.memory.spill.enabled"),
        fields: &[field!(spill)],
        apply: |p, v| {
            p.opts.spill = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "S",
            needs: "a number of seconds",
        },
        group: Group::Limits,
        help: "While a racer waits for work, a racer with nodes to spare gives the shared pool a \
               batch drawn from the middle of its frontier, at most once per this many seconds; \
               0 gives the most promising node instead.",
        default: Some(|o| o.exchange_interval_secs.to_string()),
        key: Some("mip.exchange.interval_secs"),
        fields: &[field!(exchange_interval_secs)],
        apply: |p, v| {
            p.opts.exchange_interval_secs = stop_rule("`mip.exchange.interval_secs`", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Limits,
        help: "The open nodes in one exchange batch.",
        default: Some(|o| o.exchange_batch.to_string()),
        key: Some("mip.exchange.batch"),
        fields: &[field!(exchange_batch)],
        apply: |p, v| {
            p.opts.exchange_batch = count("`mip.exchange.batch`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "DIR",
            needs: "a directory",
        },
        group: Group::Limits,
        help: "The directory spilled nodes are written under, on a disk; `default` is the user's \
               cache directory. A memory-backed file system is refused.",
        default: Some(|o| {
            o.spill_dir
                .as_ref()
                .map_or_else(|| "default".to_owned(), |d| d.display().to_string())
        }),
        key: Some("mip.memory.spill.dir"),
        fields: &[field!(spill_dir)],
        apply: |p, v| {
            p.opts.spill_dir = (v != "default").then(|| std::path::PathBuf::from(v));
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "MIB",
            needs: "a value (MiB) or `none`",
        },
        group: Group::Limits,
        help: "The most disk spilled nodes may take at once, in MiB; `none` for no budget. Once it \
               is spent the pool keeps its batches in memory.",
        default: Some(|o| {
            o.spill_disk_limit_mib
                .map_or_else(|| "none".to_owned(), |b| (b >> 20).to_string())
        }),
        key: Some("mip.memory.spill.disk_limit_mib"),
        fields: &[field!(spill_disk_limit_mib)],
        apply: |p, v| {
            p.opts.spill_disk_limit_mib = if v == "none" {
                None
            } else {
                let mib: u64 = v.parse().map_err(|_| {
                    format!("bad mip.memory.spill.disk_limit_mib {v:?} (expected MiB or none)")
                })?;
                Some(mib.saturating_mul(1 << 20))
            };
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
        key: None,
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
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run the classic feasibility pump at the root when no integer point is known.",
        default: Some(|o| {
            on_off(
                o.pumps
                    .iter()
                    .any(|c| c.variant == fp::PumpVariant::Classic),
            )
        }),
        key: Some("mip.heuristics.pump.enabled"),
        fields: &[field!(pumps)],
        apply: |p, v| {
            set_pump(&mut p.opts.pumps, fp::PumpVariant::Classic, v == "on");
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run the descent pump DP2, a descent step on the squared integrality loss, at \
               the root when no integer point is known.",
        default: Some(|o| on_off(o.pumps.iter().any(|c| c.variant == fp::PumpVariant::Dp2))),
        key: Some("mip.heuristics.pump_dp2.enabled"),
        fields: &[field!(pumps)],
        apply: |p, v| {
            set_pump(&mut p.opts.pumps, fp::PumpVariant::Dp2, v == "on");
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run the descent pump DP3, a descent step on the rounded point's row \
               violations, at the root when no integer point is known.",
        default: Some(|o| on_off(o.pumps.iter().any(|c| c.variant == fp::PumpVariant::Dp3))),
        key: Some("mip.heuristics.pump_dp3.enabled"),
        fields: &[field!(pumps)],
        apply: |p, v| {
            set_pump(&mut p.opts.pumps, fp::PumpVariant::Dp3, v == "on");
            Ok(())
        },
    },
    Flag {
        name: "--heur-fp",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run the descent pump DP4, a descent step on both losses, at the root when no \
               integer point is known.",
        default: Some(|o| on_off(o.pumps.iter().any(|c| c.variant == fp::PumpVariant::Dp4))),
        key: Some("mip.heuristics.pump_dp4.enabled"),
        fields: &[field!(pumps)],
        apply: |p, v| {
            set_pump(&mut p.opts.pumps, fp::PumpVariant::Dp4, v == "on");
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run the reweighted pump, the classic distance weighted by the exponential \
               integrality merit, at the root when no integer point is known.",
        default: Some(|o| on_off(o.pumps.iter().any(|c| c.variant == fp::PumpVariant::Exp))),
        key: Some("mip.heuristics.pump_exp.enabled"),
        fields: &[field!(pumps)],
        apply: |p, v| {
            set_pump(&mut p.opts.pumps, fp::PumpVariant::Exp, v == "on");
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run the penalty pump with additive weight growth at the root when no integer \
               point is known.",
        default: Some(|o| {
            on_off(
                o.pumps
                    .iter()
                    .any(|c| c.variant == fp::PumpVariant::PenaltyAdd),
            )
        }),
        key: Some("mip.heuristics.pump_penalty_add.enabled"),
        fields: &[field!(pumps)],
        apply: |p, v| {
            set_pump(&mut p.opts.pumps, fp::PumpVariant::PenaltyAdd, v == "on");
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run the penalty pump with multiplicative weight growth at the root when no \
               integer point is known.",
        default: Some(|o| {
            on_off(
                o.pumps
                    .iter()
                    .any(|c| c.variant == fp::PumpVariant::PenaltyMul),
            )
        }),
        key: Some("mip.heuristics.pump_penalty_mul.enabled"),
        fields: &[field!(pumps)],
        apply: |p, v| {
            set_pump(&mut p.opts.pumps, fp::PumpVariant::PenaltyMul, v == "on");
            Ok(())
        },
    },
    Flag {
        name: "--dive",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run a rounding dive.",
        default: Some(|o| on_off(o.dive)),
        key: Some("mip.heuristics.dive.enabled"),
        fields: &[field!(dive)],
        apply: |p, v| {
            p.opts.dive = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Run parallel tempering on the heuristics worker.",
        default: Some(|o| on_off(o.tempering)),
        key: Some("mip.heuristics.tempering.enabled"),
        fields: &[field!(tempering)],
        apply: |p, v| {
            p.opts.tempering = v == "on";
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
        key: Some("mip.heuristics.fix_propagate.enabled"),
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
        key: Some("mip.heuristics.sub_mip.enabled"),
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
        key: Some("mip.heuristics.sub_mip.rate"),
        fields: &[field!(sub_mip_adaptive)],
        apply: |p, v| {
            p.opts.sub_mip_adaptive = v == "adaptive";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "F",
            needs: "a value in (0, 1]",
        },
        group: Group::Heuristics,
        help: "The share of the remaining solve time a sub-MIP, a crossover or a closed-root RENS \
               may spend, at most 10 s.",
        default: Some(|o| o.sub_mip_time_share.to_string()),
        key: Some("mip.heuristics.sub_mip_time_share"),
        fields: &[field!(sub_mip_time_share)],
        apply: |p, v| {
            let f: f64 = count("`mip.heuristics.sub_mip_time_share`", v)?;
            if !(f > 0.0 && f <= 1.0) {
                return Err(format!(
                    "`mip.heuristics.sub_mip_time_share` must be in (0, 1], got {v}"
                ));
            }
            p.opts.sub_mip_time_share = f;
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
        key: Some("mip.closed_root.enabled"),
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
        key: Some("mip.closed_root.ladder"),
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
        key: Some("mip.closed_root.loop"),
        fields: &[field!(closed_root_loop)],
        apply: |p, v| {
            p.opts.closed_root_loop = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Choice(&["first-round", "stalled", "capped", "lattice"]),
        group: Group::Cuts,
        help: "What lets the closed-root loop and phase run: the root cut loop's first round \
               leaving the bound unmoved; the loop ending on its stall rounds wherever its bound \
               stands; or, for the loop alone, a closed round that accepts its full cap of cuts \
               after a loop that moved the bound and stalled; or a stalled loop whose bound sits \
               on the objective's lattice below the incumbent.",
        default: Some(|o| o.closed_root_trigger.as_str().to_owned()),
        key: Some("mip.closed_root.trigger"),
        fields: &[field!(closed_root_trigger)],
        apply: |p, v| {
            p.opts.closed_root_trigger = match v {
                "stalled" => ClosedRootTrigger::Stalled,
                "capped" => ClosedRootTrigger::Capped,
                "lattice" => ClosedRootTrigger::Lattice,
                _ => ClosedRootTrigger::FirstRound,
            };
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Cuts,
        help: "The `capped` trigger's stop: end the closed-root loop it let in once this many \
               rounds in a row are stalled.",
        default: Some(|o| o.closed_root_capped_stall_rounds.to_string()),
        key: Some("mip.closed_root.capped.stall_rounds"),
        fields: &[field!(closed_root_capped_stall_rounds)],
        apply: |p, v| {
            let k: u32 = count("`mip.closed_root.capped.stall_rounds`", v)?;
            if k == 0 {
                return Err("`mip.closed_root.capped.stall_rounds` must be at least 1".into());
            }
            p.opts.closed_root_capped_stall_rounds = k;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N|shipped",
            needs: "a count or `shipped`",
        },
        group: Group::Cuts,
        help: "End the closed-root loop an unmoved first round let in once this many rounds in a \
               row are stalled; `shipped` keeps the shipped loop's count.",
        default: Some(|o| zero_as(&o.closed_root_unmoved_stall_rounds.to_string(), "shipped")),
        key: Some("mip.closed_root.unmoved_stall_rounds"),
        fields: &[field!(closed_root_unmoved_stall_rounds)],
        apply: |p, v| {
            let v = word_as_zero(v, "shipped");
            p.opts.closed_root_unmoved_stall_rounds =
                count("`mip.closed_root.unmoved_stall_rounds`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Keep the closed-root loop's relaxation only when the search holds an incumbent as \
               the loop ends.",
        default: Some(|o| on_off(o.closed_root_needs_incumbent)),
        key: Some("mip.closed_root.needs_incumbent"),
        fields: &[field!(closed_root_needs_incumbent)],
        apply: |p, v| {
            p.opts.closed_root_needs_incumbent = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Under the lattice trigger, give the closed-root loop an unmoved first round let in \
               the capped streak when the bound sits on the objective's lattice below the \
               incumbent.",
        default: Some(|o| on_off(o.closed_root_lattice_first_round)),
        key: Some("mip.closed_root.lattice_first_round"),
        fields: &[field!(closed_root_lattice_first_round)],
        apply: |p, v| {
            p.opts.closed_root_lattice_first_round = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "S",
            needs: "seconds, at least 0",
        },
        group: Group::Cuts,
        help: "The least time budget, in seconds, of the closed-root loop an unmoved first round \
               let in, within its share of the time left.",
        default: Some(|o| o.closed_root_floor_secs.to_string()),
        key: Some("mip.closed_root.floor_secs"),
        fields: &[field!(closed_root_floor_secs)],
        apply: |p, v| {
            let s: f64 = count("`mip.closed_root.floor_secs`", v)?;
            if !(s >= 0.0 && s.is_finite()) {
                return Err(format!(
                    "`mip.closed_root.floor_secs` must be at least 0, got {v}"
                ));
            }
            p.opts.closed_root_floor_secs = s;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Choice(&["open", "shipped"]),
        group: Group::Cuts,
        help: "How the restarted root's cut loop stops after a closed-root loop that \
               `mip.closed_root.trigger=stalled` or `capped` let in is adopted: with no bound \
               tail-off, or as the shipped loop stops.",
        default: Some(|o| o.closed_root_restart_stop.as_str().to_owned()),
        key: Some("mip.closed_root.restart_stop"),
        fields: &[field!(closed_root_restart_stop)],
        apply: |p, v| {
            p.opts.closed_root_restart_stop = match v {
                "open" => ClosedRootRestart::Open,
                _ => ClosedRootRestart::Shipped,
            };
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
        default: Some(|o| o.fix_propagate_flips.to_string()),
        key: Some("mip.heuristics.fix_propagate.flips"),
        fields: &[field!(fix_propagate_flips)],
        apply: |p, v| {
            p.opts.fix_propagate_flips = count("`mip.heuristics.fix_propagate.flips`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "--fixprop-backtrack",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Backtrack to the latest fixing with an untried value when a column contradicts \
               at both values.",
        default: Some(|o| on_off(o.fix_propagate_backtrack)),
        key: Some("mip.heuristics.fix_propagate.backtrack"),
        fields: &[field!(fix_propagate_backtrack)],
        apply: |p, v| {
            p.opts.fix_propagate_backtrack = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--fixprop-repair",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Repair a contradicting fixing by shifting the columns already fixed before undoing \
               it.",
        default: Some(|o| on_off(o.fix_propagate_repair)),
        key: Some("mip.heuristics.fix_propagate.repair"),
        fields: &[field!(fix_propagate_repair)],
        apply: |p, v| {
            p.opts.fix_propagate_repair = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--fixprop-before-cuts",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Walk fix-and-propagate from the root LP's point, before the root cut loop, instead \
               of from the cut loop's point after it.",
        default: Some(|o| on_off(o.fix_propagate_before_cuts)),
        key: Some("mip.heuristics.fix_propagate.before_cuts"),
        fields: &[field!(fix_propagate_before_cuts)],
        apply: |p, v| {
            p.opts.fix_propagate_before_cuts = v == "on";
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
        key: Some("mip.lp.root.use"),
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
        default: Some(|o| o.root_ipm_head_start_secs.to_string()),
        key: Some("mip.lp.root.ipm_head_start_secs"),
        fields: &[field!(root_ipm_head_start_secs)],
        apply: |p, v| {
            p.opts.root_ipm_head_start_secs =
                stop_rule("`mip.lp.root.ipm_head_start_secs`", v, true)?;
            Ok(())
        },
    },
    Flag {
        name: "--root-cuts",
        value: Value::Optional(&["on", "off"]),
        group: Group::Cuts,
        help: "Run the root cut loop.",
        default: Some(|o| on_off(o.root_cuts)),
        key: Some("mip.cuts.root.enabled"),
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
        key: Some("mip.cuts.root.rounds"),
        fields: &[field!(root_cut_stops.max_rounds)],
        apply: |p, v| {
            p.opts.root_cut_stops.max_rounds = count("`mip.cuts.root.rounds`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Separate c-MIR cuts from single rows in the root cut loop.",
        default: Some(|o| on_off(o.cmir_cuts)),
        key: Some("mip.cuts.cmir.enabled"),
        fields: &[field!(cmir_cuts)],
        apply: |p, v| {
            p.opts.cmir_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Separate Gomory mixed-integer cuts in the root cut loop.",
        default: Some(|o| on_off(o.gmi_cuts)),
        key: Some("mip.cuts.gmi.enabled"),
        fields: &[field!(gmi_cuts)],
        apply: |p, v| {
            p.opts.gmi_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Separate the cuts of indicator constraints in the root cut loop.",
        default: Some(|o| on_off(o.indicator_cuts)),
        key: Some("mip.cuts.indicator.enabled"),
        fields: &[field!(indicator_cuts)],
        apply: |p, v| {
            p.opts.indicator_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N|all",
            needs: "a count or `all`",
        },
        group: Group::Cuts,
        help: "Separate GMI cuts in the root cut loop's first N rounds only.",
        default: Some(|o| o.gmi_rounds.map_or("all".to_owned(), |n| n.to_string())),
        key: Some("mip.cuts.gmi.rounds"),
        fields: &[field!(gmi_rounds)],
        apply: |p, v| {
            p.opts.gmi_rounds = if v == "all" {
                None
            } else {
                Some(count("`mip.cuts.gmi.rounds`", v)?)
            };
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Cuts,
        help: "In each root round that separates GMI cuts, also separate them at up to N other \
               optimal vertices of the relaxation, reached by small perturbations of the costs.",
        default: Some(|o| o.gmi_bases.to_string()),
        key: Some("mip.cuts.gmi.bases"),
        fields: &[field!(gmi_bases)],
        apply: |p, v| {
            p.opts.gmi_bases = count("`mip.cuts.gmi.bases`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N|off",
            needs: "a count or `off`",
        },
        group: Group::Cuts,
        help: "Run the root cut loop's separators except GMI below the root as well, at every \
               N-th node a racer takes from its frontier; the cuts hold at every node. `off` \
               separates at the root only.",
        default: Some(|o| zero_as(&o.node_cut_every.to_string(), "off")),
        key: Some("mip.cuts.node.every"),
        fields: &[field!(node_cut_every)],
        apply: |p, v| {
            let v = word_as_zero(v, "off");
            p.opts.node_cut_every = count("`mip.cuts.node.every`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Cuts,
        help: "The most rounds of the cut loop at one node.",
        default: Some(|o| o.node_cut_rounds.to_string()),
        key: Some("mip.cuts.node.rounds"),
        fields: &[field!(node_cut_rounds)],
        apply: |p, v| {
            let k: u32 = count("`mip.cuts.node.rounds`", v)?;
            if k == 0 {
                return Err("`mip.cuts.node.rounds` must be at least 1".into());
            }
            p.opts.node_cut_rounds = k;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "S",
            needs: "a number",
        },
        group: Group::Cuts,
        help: "The rows separation below the root may add in all, as a share of the model's rows. \
               `inf` sets no budget.",
        default: Some(|o| o.node_cut_rows_share.to_string()),
        key: Some("mip.cuts.node.rows_share"),
        fields: &[field!(node_cut_rows_share)],
        apply: |p, v| {
            p.opts.node_cut_rows_share = stop_rule("`mip.cuts.node.rows_share`", v, true)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N|off",
            needs: "a count or `off`",
        },
        group: Group::Cuts,
        help: "A row added below the root leaves the relaxation once no node LP has had it \
               binding for this many nodes. `off` keeps every row.",
        default: Some(|o| zero_as(&o.node_cut_age.to_string(), "off")),
        key: Some("mip.cuts.node.age"),
        fields: &[field!(node_cut_age)],
        apply: |p, v| {
            let v = word_as_zero(v, "off");
            p.opts.node_cut_age = count("`mip.cuts.node.age`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N|off",
            needs: "a count or `off`",
        },
        group: Group::Cuts,
        help: "A row of the root's cut pool leaves the relaxation once no node LP has had it \
               binding for this many nodes, when the pool holds at least a fifth of the \
               model's rows. `off` keeps the pool.",
        default: Some(|o| zero_as(&o.root_cut_age.to_string(), "off")),
        key: Some("mip.cuts.root.age"),
        fields: &[field!(root_cut_age)],
        apply: |p, v| {
            let v = word_as_zero(v, "off");
            p.opts.root_cut_age = count("`mip.cuts.root.age`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Start the tree before the closed-root loop runs: the other racers search the \
               shipped cut loop's relaxation, and the closed loop's rows join them when it ends.",
        default: Some(|o| on_off(o.root_tree_early)),
        key: Some("mip.cuts.root.early_tree"),
        fields: &[field!(root_tree_early)],
        apply: |p, v| {
            p.opts.root_tree_early = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Separate einheit's own cut families side by side at the root, each on a thread \
               that waits for work.",
        default: Some(|o| on_off(o.root_cut_parallel)),
        key: Some("mip.cuts.root.parallel"),
        fields: &[field!(root_cut_parallel)],
        apply: |p, v| {
            p.opts.root_cut_parallel = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Start the tree before the root's heuristics run: the other racers search while \
               the lead runs fix-and-propagate and the closed-root phase from the root's point.",
        default: Some(|o| on_off(o.root_heuristics_beside_tree)),
        key: Some("mip.heuristics.root_beside_tree"),
        fields: &[field!(root_heuristics_beside_tree)],
        apply: |p, v| {
            p.opts.root_heuristics_beside_tree = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N|off",
            needs: "a count or `off`",
        },
        group: Group::Cuts,
        help: "A row of the root's cut pool leaves the node LPs below a node once N node LPs \
               in a row on its search path had it slack, and comes back where a node's point \
               violates it, when the pool holds at least a fifth of the model's rows. `off` keeps \
               the pool in every node LP.",
        default: Some(|o| zero_as(&o.root_cut_path_age.to_string(), "off")),
        key: Some("mip.cuts.root.path_age"),
        fields: &[field!(root_cut_path_age)],
        apply: |p, v| {
            let v = word_as_zero(v, "off");
            p.opts.root_cut_path_age = count("`mip.cuts.root.path_age`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "A racer whose cut loop at a node adds no row lets twice as many frontier nodes \
               pass before its next one, and returns to the set frequency when a loop adds a row.",
        default: Some(|o| on_off(o.node_cut_backoff)),
        key: Some("mip.cuts.node.backoff"),
        fields: &[field!(node_cut_backoff)],
        apply: |p, v| {
            p.opts.node_cut_backoff = v == "on";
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
        key: Some("mip.cuts.root.per_round"),
        fields: &[field!(root_cut_per_round)],
        apply: |p, v| {
            let k: usize = count("`mip.cuts.root.per_round`", v)?;
            if k == 0 {
                return Err("`mip.cuts.root.per_round` must be at least 1".into());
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
        key: Some("mip.cuts.root.tailoff"),
        fields: &[field!(root_cut_stops.tailoff)],
        apply: |p, v| {
            p.opts.root_cut_stops.tailoff = stop_rule("`mip.cuts.root.tailoff`", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Cuts,
        help: "End the loop once this many rounds in a row are stalled: below the tail-off, and, \
               when the fractional-column rule counts, without fewer fractional columns. 1 ends \
               it on the first.",
        default: Some(|o| o.root_cut_stops.stall_rounds.to_string()),
        key: Some("mip.cuts.root.stall_rounds"),
        fields: &[field!(root_cut_stops.stall_rounds)],
        apply: |p, v| {
            let k: u32 = count("`mip.cuts.root.stall_rounds`", v)?;
            if k == 0 {
                return Err("`mip.cuts.root.stall_rounds` must be at least 1".into());
            }
            p.opts.root_cut_stops.stall_rounds = k;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "A stalled round also needs the number of fractional integer columns not to have \
               fallen by a tenth (a tenth more per stalled round in a row); off, the bound alone \
               decides.",
        default: Some(|o| on_off(o.root_cut_stops.stall_fracs)),
        key: Some("mip.cuts.root.stall_fracs"),
        fields: &[field!(root_cut_stops.stall_fracs)],
        apply: |p, v| {
            p.opts.root_cut_stops.stall_fracs = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Where the stall rule would end the loop, run on without GMI cuts: entered when the \
               bound rose by `mip.cuts.root.run_on.gain` over the last \
               `mip.cuts.root.run_on.window` rounds, kept up while it rises at that rate from the \
               stall on and the loop's re-solves took at most `mip.cuts.root.run_on.work_factor` \
               root-LP solves in pivots. The cuts that carried the bound at the stall stay in \
               the pool.",
        default: Some(|o| on_off(o.root_cut_stops.run_on)),
        key: Some("mip.cuts.root.run_on.enabled"),
        fields: &[field!(root_cut_stops.run_on)],
        apply: |p, v| {
            p.opts.root_cut_stops.run_on = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Cuts,
        help: "The rounds `mip.cuts.root.run_on.enabled` reads the bound's rise over: all of them to \
               enter, those since the stall to stay.",
        default: Some(|o| o.root_cut_stops.run_on_window.to_string()),
        key: Some("mip.cuts.root.run_on.window"),
        fields: &[field!(root_cut_stops.run_on_window)],
        apply: |p, v| {
            let k: u32 = count("`mip.cuts.root.run_on.window`", v)?;
            if k == 0 {
                return Err("`mip.cuts.root.run_on.window` must be at least 1".into());
            }
            p.opts.root_cut_stops.run_on_window = k;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "F",
            needs: "a number",
        },
        group: Group::Cuts,
        help: "The least rise of the bound over a full window for the loop to run on, as a share \
               of the gap between the bound and the incumbent (of the bound's size while the \
               search holds none); fewer rounds since the stall need the same share of it.",
        default: Some(|o| o.root_cut_stops.run_on_gain.to_string()),
        key: Some("mip.cuts.root.run_on.gain"),
        fields: &[field!(root_cut_stops.run_on_gain)],
        apply: |p, v| {
            p.opts.root_cut_stops.run_on_gain = stop_rule("`mip.cuts.root.run_on.gain`", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "F",
            needs: "a number",
        },
        group: Group::Cuts,
        help: "The most pivots the loop's re-solves may have taken for it to run on, in root-LP \
               solves.",
        default: Some(|o| o.root_cut_stops.run_on_work_factor.to_string()),
        key: Some("mip.cuts.root.run_on.work_factor"),
        fields: &[field!(root_cut_stops.run_on_work_factor)],
        apply: |p, v| {
            p.opts.root_cut_stops.run_on_work_factor =
                stop_rule("`mip.cuts.root.run_on.work_factor`", v, true)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "F|off",
            needs: "a number or `off`",
        },
        group: Group::Cuts,
        help: "While the search holds an incumbent, end the loop when a round closes less than \
               this share of the gap to it; `off` keeps the tail-off throughout.",
        default: Some(|o| zero_as(&o.root_cut_stops.gap_share.to_string(), "off")),
        key: Some("mip.cuts.root.gap_share"),
        fields: &[field!(root_cut_stops.gap_share)],
        apply: |p, v| {
            let v = word_as_zero(v, "off");
            p.opts.root_cut_stops.gap_share = stop_rule("`mip.cuts.root.gap_share`", v, false)?;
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
        default: Some(|o| o.root_cut_stops.pool_share.to_string()),
        key: Some("mip.cuts.root.pool_share"),
        fields: &[field!(root_cut_stops.pool_share)],
        apply: |p, v| {
            p.opts.root_cut_stops.pool_share = stop_rule("`mip.cuts.root.pool_share`", v, true)?;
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
        key: Some("mip.cuts.root.freeze"),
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
        default: Some(|o| o.root_cut_stops.effort_factor.to_string()),
        key: Some("mip.cuts.root.effort_factor"),
        fields: &[field!(root_cut_stops.effort_factor)],
        apply: |p, v| {
            p.opts.root_cut_stops.effort_factor =
                stop_rule("`mip.cuts.root.effort_factor`", v, false)?;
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
        default: Some(|o| o.root_cut_stops.floor_secs.to_string()),
        key: Some("mip.cuts.root.floor_secs"),
        fields: &[field!(root_cut_stops.floor_secs)],
        apply: |p, v| {
            p.opts.root_cut_stops.floor_secs = stop_rule("`mip.cuts.root.floor_secs`", v, false)?;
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
        key: Some("mip.cuts.root.time_share"),
        fields: &[field!(root_cut_stops.time_share)],
        apply: |p, v| {
            p.opts.root_cut_stops.time_share = stop_rule("`mip.cuts.root.time_share`", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "--cut-aggregation",
        value: ON_OFF,
        group: Group::Cuts,
        help: "c-MIR cuts from aggregations of rows.",
        default: Some(|o| on_off(o.aggregation_cuts)),
        key: Some("mip.cuts.aggregation.enabled"),
        fields: &[field!(aggregation_cuts)],
        apply: |p, v| {
            p.opts.aggregation_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--cover-cuts",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Lifted knapsack and flow cover cuts as candidates beside c-MIR.",
        default: Some(|o| on_off(o.cover_cuts)),
        key: Some("mip.cuts.cmir.cover.enabled"),
        fields: &[field!(cover_cuts)],
        apply: |p, v| {
            p.opts.cover_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Single-row c-MIR moves an integer column to its other bound when that raises the \
               cut's efficacy.",
        default: Some(|o| on_off(o.cmir_flips)),
        key: Some("mip.cuts.cmir.flips"),
        fields: &[field!(cmir_flips)],
        apply: |p, v| {
            p.opts.cmir_flips = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--cover-compete",
        value: ON_OFF,
        group: Group::Cuts,
        help: "One cut per base row: the more efficacious of its cover and its c-MIR cut.",
        default: Some(|o| on_off(o.cover_compete)),
        key: Some("mip.cuts.cmir.cover.compete"),
        fields: &[field!(cover_compete)],
        apply: |p, v| {
            p.opts.cover_compete = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Choice(&["value", "knapsack"]),
        group: Group::Cuts,
        help: "How a cover is chosen: by the items' contribution to the row, or as the most \
               violated cover of the knapsack relaxation.",
        default: Some(|o| {
            match o.cover_choice {
                CoverChoice::Value => "value",
                CoverChoice::Knapsack => "knapsack",
            }
            .to_owned()
        }),
        key: Some("mip.cuts.cmir.cover.choice"),
        fields: &[field!(cover_choice)],
        apply: |p, v| {
            p.opts.cover_choice = if v == "knapsack" {
                CoverChoice::Knapsack
            } else {
                CoverChoice::Value
            };
            Ok(())
        },
    },
    Flag {
        name: "--cut-aggregation-rules",
        value: Value::Choice(&["nearest", "signed"]),
        group: Group::Cuts,
        help: "How the aggregation complements and eliminates continuous variables.",
        default: Some(|o| {
            match o.aggregation_rules {
                AggregationRules::Nearest => "nearest",
                AggregationRules::Signed => "signed",
            }
            .to_owned()
        }),
        key: Some("mip.cuts.aggregation.rules"),
        fields: &[field!(aggregation_rules)],
        apply: |p, v| {
            p.opts.aggregation_rules = if v == "signed" {
                AggregationRules::Signed
            } else {
                AggregationRules::Nearest
            };
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Cuts,
        help: "Aggregated c-MIR: the most rows eliminated into one start row.",
        default: Some(|o| o.aggregation_max_steps.to_string()),
        key: Some("mip.cuts.aggregation.max_steps"),
        fields: &[field!(aggregation_max_steps)],
        apply: |p, v| {
            p.opts.aggregation_max_steps = count("`mip.cuts.aggregation.max_steps`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Cuts,
        help: "Aggregated c-MIR: the most cuts one start row's path gives, one from each \
               combination along it that separates; 1 ends the path at its first cut.",
        default: Some(|o| o.aggregation_cuts_per_path.to_string()),
        key: Some("mip.cuts.aggregation.cuts_per_path"),
        fields: &[field!(aggregation_cuts_per_path)],
        apply: |p, v| {
            let k: usize = count("`mip.cuts.aggregation.cuts_per_path`", v)?;
            if k == 0 {
                return Err("`mip.cuts.aggregation.cuts_per_path` must be at least 1".into());
            }
            p.opts.aggregation_cuts_per_path = k;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Choice(&["efficacy", "hybrid"]),
        group: Group::Cuts,
        help: "How a round ranks its cuts: by efficacy, or by efficacy, objective parallelism and \
               integral support.",
        default: Some(|o| {
            match o.cut_selection {
                CutSelection::Efficacy => "efficacy",
                CutSelection::Hybrid => "hybrid",
            }
            .to_owned()
        }),
        key: Some("mip.cuts.selection"),
        fields: &[field!(cut_selection)],
        apply: |p, v| {
            p.opts.cut_selection = if v == "hybrid" {
                CutSelection::Hybrid
            } else {
                CutSelection::Efficacy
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
        key: Some("mip.cuts.clique.enabled"),
        fields: &[field!(clique_cuts)],
        apply: |p, v| {
            p.opts.clique_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "After presolve, write in as rows the cliques of pairs of rows whose parts over the \
               columns that are not binaries cancel: two big-M rows that order two continuous \
               columns opposite ways give the row that lets at most one of their binaries be 1.",
        default: Some(|o| on_off(o.clique_paired_rows)),
        key: Some("mip.presolve.paired_cliques"),
        fields: &[field!(clique_paired_rows)],
        apply: |p, v| {
            p.opts.clique_paired_rows = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--zero-half-cuts",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Separate zero-half cuts.",
        default: Some(|o| on_off(o.zero_half_cuts)),
        key: Some("mip.cuts.zero_half.enabled"),
        fields: &[field!(zero_half_cuts)],
        apply: |p, v| {
            p.opts.zero_half_cuts = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Cuts,
        help: "Separate implied-bound cuts below the root: the bound a row holding one binary \
               puts on each of its other columns at either value of the binary.",
        default: Some(|o| on_off(o.implied_bound_cuts)),
        key: Some("mip.cuts.implied_bound.enabled"),
        fields: &[field!(implied_bound_cuts)],
        apply: |p, v| {
            p.opts.implied_bound_cuts = v == "on";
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
        key: Some("mip.cuts.cmir.f0_max"),
        fields: &[field!(cmir_f0_max)],
        apply: |p, v| {
            let f: f64 = count("`mip.cuts.cmir.f0_max`", v)?;
            if !(f > 0.5 && f < 1.0) {
                return Err(format!(
                    "`mip.cuts.cmir.f0_max` must be in (0.5, 1), got {v}"
                ));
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
        key: Some("mip.lp.node.handle"),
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
        key: Some("mip.presolve.propagation"),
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
        key: Some("mip.search.reduced_cost_fixing"),
        fields: &[field!(reduced_cost_fixing)],
        apply: |p, v| {
            p.opts.reduced_cost_fixing = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--certified-node-bound",
        value: ON_OFF,
        group: Group::Search,
        help: "Check each node LP's bound against the Lagrangian bound of its own duals over the \
               node's box, and use the lower one, so a dual infeasibility inside the LP's \
               tolerance cannot prune a node.",
        default: Some(|o| on_off(o.certified_node_bound)),
        key: Some("mip.search.certified_node_bound"),
        fields: &[field!(certified_node_bound)],
        apply: |p, v| {
            p.opts.certified_node_bound = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Search,
        help: "Learn a row from every node LP that is infeasible or reaches the cutoff, and \
               propagate the learned rows at every node; needs `mip.presolve.propagation`.",
        default: Some(|o| on_off(o.conflict_analysis)),
        key: Some("mip.search.conflict.enabled"),
        fields: &[field!(conflict_analysis)],
        apply: |p, v| {
            p.opts.conflict_analysis = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Search,
        help: "With conflict analysis, shorten a learned row that is too long to the columns \
               whose bounds its node changed, and refuse it only when still too long.",
        default: Some(|o| on_off(o.conflict_shorten)),
        key: Some("mip.search.conflict.shorten"),
        fields: &[field!(conflict_shorten)],
        apply: |p, v| {
            p.opts.conflict_shorten = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Search,
        help: "With conflict analysis, resolve each proof along the node's path by generalized \
               resolution, and add short resolvents to the relaxation as conflict rows.",
        default: Some(|o| on_off(o.conflict_resolve)),
        key: Some("mip.search.conflict.resolve"),
        fields: &[field!(conflict_resolve)],
        apply: |p, v| {
            p.opts.conflict_resolve = v == "on";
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
        key: Some("mip.restart.enabled"),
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
        help: "The share of free integer columns a restart needs fixed, by the root fixings or by \
               probing that races the root, in `(0, 1]`.",
        default: Some(|o| o.restart_min_fixed_share.to_string()),
        key: Some("mip.restart.min_fixed_share"),
        fields: &[
            field!(restart_min_fixed_share),
            field!(probing_restart_min_fixed_share),
        ],
        apply: |p, v| {
            let f: f64 = count("`mip.restart.min_fixed_share`", v)?;
            if !(f > 0.0 && f <= 1.0) {
                return Err(format!(
                    "`mip.restart.min_fixed_share` must be in (0, 1], got {v}"
                ));
            }
            p.opts.restart_min_fixed_share = f;
            p.opts.probing_restart_min_fixed_share = f;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Choice(&["always", "flat", "never"]),
        group: Group::Search,
        help: "When the root restart may fire once the tree has run for longer than its root \
               took: at every better incumbent, only while the tree has not moved the bound, or \
               never.",
        default: Some(|o| o.restart_late.as_str().to_owned()),
        key: Some("mip.restart.late"),
        fields: &[field!(restart_late)],
        apply: |p, v| {
            p.opts.restart_late = match v {
                "flat" => RestartLate::Flat,
                "never" => RestartLate::Never,
                _ => RestartLate::Always,
            };
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "F",
            needs: "a value in [0, 1]",
        },
        group: Group::Search,
        help: "The share of its free integer columns a restart must remove for the search it \
               starts to restart on root fixings again, in `[0, 1]`.",
        default: Some(|o| o.restart_min_reduction.to_string()),
        key: Some("mip.restart.min_reduction"),
        fields: &[field!(restart_min_reduction)],
        apply: |p, v| {
            let f: f64 = count("`mip.restart.min_reduction`", v)?;
            if !(0.0..=1.0).contains(&f) {
                return Err(format!(
                    "`mip.restart.min_reduction` must be in [0, 1], got {v}"
                ));
            }
            p.opts.restart_min_reduction = f;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Search,
        help: "A restarted search carries the incumbent as a point of its own model, for the \
               neighbourhoods its heuristics centre on the incumbent.",
        default: Some(|o| on_off(o.restart_reference)),
        key: Some("mip.restart.reference"),
        fields: &[field!(restart_reference)],
        apply: |p, v| {
            p.opts.restart_reference = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Search,
        help: "Repeat the root restart's reduced-cost fixing until it fixes nothing new, solving \
               the root LP again over the bounds of each round.",
        default: Some(|o| on_off(o.restart_rcf_until_stable)),
        key: Some("mip.restart.rcf_until_stable"),
        fields: &[field!(restart_rcf_until_stable)],
        apply: |p, v| {
            p.opts.restart_rcf_until_stable = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Search,
        help: "Restart where the bound leaves only the lattice value next below the incumbent, \
               so that only a point at that value is missing.",
        default: Some(|o| on_off(o.restart_point_missing)),
        key: Some("mip.restart.point_missing"),
        fields: &[field!(restart_point_missing)],
        apply: |p, v| {
            p.opts.restart_point_missing = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Search,
        help: "A restarted search may restart again before it finds an incumbent better than the \
               one it started from.",
        default: Some(|o| on_off(o.restart_same_incumbent)),
        key: Some("mip.restart.same_incumbent"),
        fields: &[field!(restart_same_incumbent)],
        apply: |p, v| {
            p.opts.restart_same_incumbent = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--heur-queue",
        value: Value::Choice(&["beside", "before"]),
        group: Group::Heuristics,
        help: "Where the pump, the dive and the sub-MIP run: beside the racers, from the \
               heuristics queue, or before the tree.",
        default: Some(|o| {
            if o.heuristic_queue {
                "beside"
            } else {
                "before"
            }
            .to_owned()
        }),
        key: Some("mip.heuristics.queue.mode"),
        fields: &[field!(heuristic_queue)],
        apply: |p, v| {
            p.opts.heuristic_queue = v == "beside";
            Ok(())
        },
    },
    Flag {
        name: "--heur-one-racer",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "With one racer, run the heuristics worker's work on the racer between nodes.",
        default: Some(|o| on_off(o.heuristic_queue_one_racer)),
        key: Some("mip.heuristics.queue.one_racer"),
        fields: &[field!(heuristic_queue_one_racer)],
        apply: |p, v| {
            p.opts.heuristic_queue_one_racer = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Heuristics,
        help: "How many node jobs the heuristics queue holds: 1 is a single slot that drops a \
               racer's point while another waits; above 1 a lock-free queue sorted by value that a \
               racer never blocks on, dropping its least valuable job when full.",
        default: Some(|o| o.heuristic_queue_capacity.to_string()),
        key: Some("mip.heuristics.queue.capacity"),
        fields: &[field!(heuristic_queue_capacity)],
        apply: |p, v| {
            let k: usize = count("`mip.heuristics.queue.capacity`", v)?;
            if k == 0 {
                return Err("`mip.heuristics.queue.capacity` must be at least 1".into());
            }
            p.opts.heuristic_queue_capacity = k;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N|off",
            needs: "a count or `off`",
        },
        group: Group::Heuristics,
        help: "Gate the heuristics queue's node jobs by their yield: racers post node points while \
               fewer than N node jobs per incumbent they installed, plus N, have run; `off` gates \
               nothing.",
        default: Some(|o| zero_as(&o.heuristic_queue_post_yield.to_string(), "off")),
        key: Some("mip.heuristics.queue.post.yield"),
        fields: &[field!(heuristic_queue_post_yield)],
        apply: |p, v| {
            let v = word_as_zero(v, "off");
            p.opts.heuristic_queue_post_yield = count("`mip.heuristics.queue.post.yield`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Post no node job while the last one found nothing against the current incumbent; \
               a new incumbent lets the next through.",
        default: Some(|o| on_off(o.heuristic_queue_post_novelty)),
        key: Some("mip.heuristics.queue.post.novelty"),
        fields: &[field!(heuristic_queue_post_novelty)],
        apply: |p, v| {
            p.opts.heuristic_queue_post_novelty = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Post a node job only from a node whose bound lies in the better half of the gap \
               between the racer's best open bound and the incumbent.",
        default: Some(|o| on_off(o.heuristic_queue_post_promise)),
        key: Some("mip.heuristics.queue.post.promise"),
        fields: &[field!(heuristic_queue_post_promise)],
        apply: |p, v| {
            p.opts.heuristic_queue_post_promise = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N|auto",
            needs: "a count or `auto`",
        },
        group: Group::Heuristics,
        help: "A racer posts its node's point only while the heuristics queue holds fewer than N \
               jobs; `auto` is 1, or with the worker pool the workers waiting for work.",
        default: Some(|o| zero_as(&o.heuristic_queue_post_below.to_string(), "auto")),
        key: Some("mip.heuristics.queue.post.below"),
        fields: &[field!(heuristic_queue_post_below)],
        apply: |p, v| {
            let v = word_as_zero(v, "auto");
            p.opts.heuristic_queue_post_below = count("`mip.heuristics.queue.post.below`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "With a job queue (capacity above 1), no thread is a dedicated worker: racers park \
               their trees and work the queue while another racer stays on the tree, as many as \
               the queue's trend over `mip.heuristic_queue.pool_window` asks for, changed by one \
               per check.",
        default: Some(|o| on_off(o.heuristic_pool)),
        key: Some("mip.heuristics.queue.pool.enabled"),
        fields: &[field!(heuristic_pool)],
        apply: |p, v| {
            p.opts.heuristic_pool = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "S",
            needs: "a number of seconds",
        },
        group: Group::Heuristics,
        help: "Seconds between a racer's checks of the heuristics worker pool, and between two \
               changes of its size.",
        default: Some(|o| o.heuristic_pool_poll_secs.to_string()),
        key: Some("mip.heuristics.queue.pool.poll_secs"),
        fields: &[field!(heuristic_pool_poll_secs)],
        apply: |p, v| {
            p.opts.heuristic_pool_poll_secs =
                stop_rule("`mip.heuristics.queue.pool.poll_secs`", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "F",
            needs: "a number",
        },
        group: Group::Heuristics,
        help: "The queue's length, as a share of its capacity, at which a jumper leaves its tree.",
        default: Some(|o| o.heuristic_pool_jump_high.to_string()),
        key: Some("mip.heuristics.queue.pool.jumpers.high"),
        fields: &[field!(heuristic_pool_jump_high)],
        apply: |p, v| {
            p.opts.heuristic_pool_jump_high =
                stop_rule("`mip.heuristics.queue.pool.jumpers.high`", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "F",
            needs: "a number",
        },
        group: Group::Heuristics,
        help: "The queue's length, as a share of its capacity, at which a jumper goes back.",
        default: Some(|o| o.heuristic_pool_jump_low.to_string()),
        key: Some("mip.heuristics.queue.pool.jumpers.low"),
        fields: &[field!(heuristic_pool_jump_low)],
        apply: |p, v| {
            p.opts.heuristic_pool_jump_low =
                stop_rule("`mip.heuristics.queue.pool.jumpers.low`", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "P",
            needs: "a probability",
        },
        group: Group::Heuristics,
        help: "The least chance of finding, by the queue's value, at which a racer posts a node job.",
        default: Some(|o| o.heuristic_queue_post_min_value.to_string()),
        key: Some("mip.heuristics.queue.post.min_value"),
        fields: &[field!(heuristic_queue_post_min_value)],
        apply: |p, v| {
            let x = stop_rule("`mip.heuristics.queue.post.min_value`", v, false)?;
            if x >= 1.0 {
                return Err(format!(
                    "`mip.heuristics.queue.post.min_value` must be below 1, got {v}"
                ));
            }
            p.opts.heuristic_queue_post_min_value = x;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "In the heuristics worker pool, a racer waiting for a node also takes the queue's \
               node jobs; off, it takes only the root's job and the start work.",
        default: Some(|o| on_off(o.heuristic_pool_waiting)),
        key: Some("mip.heuristics.queue.pool.waiting"),
        fields: &[field!(heuristic_pool_waiting)],
        apply: |p, v| {
            p.opts.heuristic_pool_waiting = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "F|off",
            needs: "a number or `off`",
        },
        group: Group::Heuristics,
        help: "The share of the racers' time on the tree that each heuristic beside it may spend, \
               scaled by how often it found an incumbent: the node jobs' sub-MIP and every plugin \
               heuristic run at nodes. `off` budgets nothing.",
        default: Some(|o| zero_as(&o.heuristic_budget_share.to_string(), "off")),
        key: Some("mip.heuristics.budget_share"),
        fields: &[field!(heuristic_budget_share)],
        apply: |p, v| {
            let v = word_as_zero(v, "off");
            p.opts.heuristic_budget_share = stop_rule("`mip.heuristics.budget_share`", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "F|off",
            needs: "a number or `off`",
        },
        group: Group::Heuristics,
        help: "The heuristics' time budget of a one-racer search that runs the queue's work \
               itself, used while `mip.heuristics.budget_share` is off: the share of the racer's \
               time on the tree that each heuristic may spend, scaled by how often it found an \
               incumbent. `off` budgets nothing.",
        default: Some(|o| zero_as(&o.heuristic_budget_share_one_racer.to_string(), "off")),
        key: Some("mip.heuristics.one_racer_budget_share"),
        fields: &[field!(heuristic_budget_share_one_racer)],
        apply: |p, v| {
            let v = word_as_zero(v, "off");
            p.opts.heuristic_budget_share_one_racer =
                stop_rule("`mip.heuristics.one_racer_budget_share`", v, false)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count",
        },
        group: Group::Heuristics,
        help: "The most open nodes a racer leaving the heuristics worker pool takes from the node \
               pool at once, the best bounds first.",
        default: Some(|o| o.heuristic_pool_take.to_string()),
        key: Some("mip.heuristics.queue.pool.take"),
        fields: &[field!(heuristic_pool_take)],
        apply: |p, v| {
            p.opts.heuristic_pool_take = count("`mip.heuristics.queue.pool.take`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "--heur-time",
        value: Value::Choice(&["thread", "idle"]),
        group: Group::Heuristics,
        help: "With the heuristics queue on: run the queued heuristics on a thread of their own, \
               or in the racers' idle time.",
        default: Some(|o| {
            match o.heuristic_queue_time {
                HeurTime::Thread => "thread",
                HeurTime::Idle => "idle",
            }
            .to_owned()
        }),
        key: Some("mip.heuristics.queue.time"),
        fields: &[field!(heuristic_queue_time)],
        apply: |p, v| {
            p.opts.heuristic_queue_time = if v == "idle" {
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
        key: Some("mip.heuristics.feasibility_jump.enabled"),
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
        key: Some("mip.heuristics.crossover.enabled"),
        fields: &[field!(crossover)],
        apply: |p, v| {
            p.opts.crossover = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "On the heuristics worker, after a job that found no better point, search the \
               incumbent's neighbourhood with a random share of its integer columns fixed.",
        default: Some(|o| on_off(o.mutation)),
        key: Some("mip.heuristics.mutation.enabled"),
        fields: &[field!(mutation)],
        apply: |p, v| {
            p.opts.mutation = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "A restarted search that has no incumbent of its own yet mutates the incumbent it \
               carries.",
        default: Some(|o| on_off(o.mutation_carried)),
        key: Some("mip.heuristics.mutation.carried"),
        fields: &[field!(mutation_carried)],
        apply: |p, v| {
            p.opts.mutation_carried = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "The root's heuristics job also mutates the incumbent, round after round while a round finds a better point.",
        default: Some(|o| on_off(o.mutation_root)),
        key: Some("mip.heuristics.mutation.root"),
        fields: &[field!(mutation_root)],
        apply: |p, v| {
            p.opts.mutation_root = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "The share of the integer columns the mutation fixes adapts: a neighbourhood \
               searched to the end without a better point fixes less next time, one the budget \
               ran out on fixes more.",
        default: Some(|o| on_off(o.mutation_adaptive)),
        key: Some("mip.heuristics.mutation.adaptive"),
        fields: &[field!(mutation_adaptive)],
        apply: |p, v| {
            p.opts.mutation_adaptive = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "N",
            needs: "a count of rounds",
        },
        group: Group::Heuristics,
        help: "The mutation sub-MIP's root cut loop runs through this many stalled rounds, any \
               rise of the bound counting as progress; 0 keeps the search's own stop rule.",
        default: Some(|o| o.mutation_root_stalls.to_string()),
        key: Some("mip.heuristics.mutation.root_stall_rounds"),
        fields: &[field!(mutation_root_stalls)],
        apply: |p, v| {
            p.opts.mutation_root_stalls = count("`mip.heuristics.mutation.root_stall_rounds`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Search,
        help: "A restarted search keeps the solution pool of the search it restarts, and \
               crossover pairs it with the incumbent it carries.",
        default: Some(|o| on_off(o.restart_pool)),
        key: Some("mip.restart.pool"),
        fields: &[field!(restart_pool)],
        apply: |p, v| {
            p.opts.restart_pool = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "Each node job of the heuristics worker searches one neighbourhood, chosen by its \
               success so far: RINS on every other job while it succeeds, else the best of RINS, \
               the mutation of the incumbent and crossover.",
        default: Some(|o| on_off(o.lns_rotate)),
        key: Some("mip.heuristics.lns_rotate"),
        fields: &[field!(lns_rotate)],
        apply: |p, v| {
            p.opts.lns_rotate = v == "on";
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
        key: Some("mip.heuristics.proximity.enabled"),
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
        key: Some("mip.heuristics.feasible_rounding.enabled"),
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
        key: Some("mip.heuristics.feasible_rounding.equalities"),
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
        help: "On the heuristics worker, run an objective-driven local search with no LP: once \
               from the bounds nearest zero before feasibility jump, then once from each new \
               incumbent.",
        default: Some(|o| on_off(o.local_mip)),
        key: Some("mip.heuristics.local_mip.enabled"),
        fields: &[field!(local_mip)],
        apply: |p, v| {
            p.opts.local_mip = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "With Local-MIP, score moves on the rows alone until the search holds a feasible \
               point.",
        default: Some(|o| on_off(o.local_mip_feasible_first)),
        key: Some("mip.heuristics.local_mip.feasible_first"),
        fields: &[field!(local_mip_feasible_first)],
        apply: |p, v| {
            p.opts.local_mip_feasible_first = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Heuristics,
        help: "With Local-MIP, the escape step at a local optimum forbids only the reverse of the \
               move just taken, instead of every column's tabu.",
        default: Some(|o| on_off(o.local_mip_escape_last)),
        key: Some("mip.heuristics.local_mip.escape_last"),
        fields: &[field!(local_mip_escape_last)],
        apply: |p, v| {
            p.opts.local_mip_escape_last = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Choice(&["default", "published", "by-start"]),
        group: Group::Heuristics,
        help: "The walk Local-MIP takes: `published` scores each side of a row with its own \
               weight, breaks ties by age, takes easy moves in place of flips and samples as \
               Local-MIP 2.0 does; `by-start` takes it from a start that breaks a row and the \
               default walk from a feasible start.",
        default: Some(|o| {
            match o.local_mip_walk {
                crate::mip::local_mip::Walk::Default => "default",
                crate::mip::local_mip::Walk::Published => "published",
                crate::mip::local_mip::Walk::ByStart => "by-start",
            }
            .to_owned()
        }),
        key: Some("mip.heuristics.local_mip.walk"),
        fields: &[field!(local_mip_walk)],
        apply: |p, v| {
            p.opts.local_mip_walk = match v {
                "published" => crate::mip::local_mip::Walk::Published,
                "by-start" => crate::mip::local_mip::Walk::ByStart,
                _ => crate::mip::local_mip::Walk::Default,
            };
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "P",
            needs: "a positive number of passes",
        },
        group: Group::Heuristics,
        help: "With Local-MIP, the work the search from every column's bound nearest zero may \
               spend since it last improved, in passes over the nonzeros.",
        default: Some(|o| o.local_mip_first_stall_passes.to_string()),
        key: Some("mip.heuristics.local_mip.first_stall_passes"),
        fields: &[field!(local_mip_first_stall_passes)],
        apply: |p, v| {
            let f: f64 = count("`mip.heuristics.local_mip.first_stall_passes`", v)?;
            if !(f > 0.0 && f.is_finite()) {
                return Err(format!(
                    "`mip.heuristics.local_mip.first_stall_passes` must be positive, got {v}"
                ));
            }
            p.opts.local_mip_first_stall_passes = f;
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "P",
            needs: "a positive number of passes, or `default`",
        },
        group: Group::Heuristics,
        help: "With Local-MIP, the work the search from every column's bound nearest zero may \
               spend in all and before its first feasible point, in passes over the nonzeros.",
        default: Some(|o| {
            o.local_mip_first_search_passes
                .map_or_else(|| "default".to_owned(), |f| f.to_string())
        }),
        key: Some("mip.heuristics.local_mip.first_search_passes"),
        fields: &[field!(local_mip_first_search_passes)],
        apply: |p, v| {
            if v == "default" {
                p.opts.local_mip_first_search_passes = None;
                return Ok(());
            }
            let f: f64 = count("`mip.heuristics.local_mip.first_search_passes`", v)?;
            if !(f > 0.0 && f.is_finite()) {
                return Err(format!(
                    "`mip.heuristics.local_mip.first_search_passes` must be positive, got {v}"
                ));
            }
            p.opts.local_mip_first_search_passes = Some(f);
            Ok(())
        },
    },
    Flag {
        name: "--sb-parallel-root",
        value: ON_OFF,
        group: Group::Branching,
        help: "At the root, solve strong branching's LPs on racers that are waiting for work.",
        default: Some(|o| on_off(o.strong_branching_parallel_root)),
        key: Some("mip.branching.reliability.parallel_root"),
        fields: &[field!(strong_branching_parallel_root)],
        apply: |p, v| {
            p.opts.strong_branching_parallel_root = v == "on";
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
               steepest-edge weights row by row. `off` never does.",
        default: Some(|o| {
            o.lp.dse_reopt_per_row_below
                .map_or_else(|| "off".to_owned(), |m| m.to_string())
        }),
        key: Some("mip.lp.node.dse_per_row_below"),
        fields: &[field!(lp.dse_reopt_per_row_below)],
        apply: |p, v| {
            if v == "off" {
                p.opts.lp.dse_reopt_per_row_below = None;
                return Ok(());
            }
            let m: usize = count("`mip.lp.node.dse_per_row_below`", v)?;
            if m == 0 {
                return Err("`mip.lp.node.dse_per_row_below` must be positive".into());
            }
            p.opts.lp.dse_reopt_per_row_below = Some(m);
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Text {
            metavar: "standard|harris",
            needs: "a value (standard or harris)",
        },
        group: Group::Search,
        help: "The ratio test of the primal that cleans up after the dual in the search's LPs: \
               the exact minimum ratio, or the Harris two-pass test, which takes the largest \
               pivot among the rows that block within the feasibility tolerance of the first.",
        default: Some(|o| {
            match o.lp.primal_ratio_test {
                PrimalRatioTest::Standard => "standard",
                PrimalRatioTest::Harris => "harris",
            }
            .to_owned()
        }),
        key: Some("mip.lp.node.primal_ratio_test"),
        fields: &[field!(lp.primal_ratio_test)],
        apply: |p, v| {
            p.opts.lp.primal_ratio_test = match v {
                "standard" => PrimalRatioTest::Standard,
                "harris" => PrimalRatioTest::Harris,
                _ => {
                    return Err(format!(
                        "`mip.lp.node.primal_ratio_test` wants standard or harris, got `{v}`"
                    ));
                }
            };
            Ok(())
        },
    },
    Flag {
        name: "--workers",
        value: Value::Text {
            metavar: "N|auto",
            needs: "a value (N or auto)",
        },
        group: Group::Parallelism,
        help: "The workers: every thread the search runs on, the racers and the heuristic \
               workers together. `auto` is the racers and one heuristic worker when --racers is \
               a count, and otherwise one per physical core the process may run on.",
        default: Some(|o| {
            o.workers
                .map_or_else(|| "auto".to_owned(), |n| n.to_string())
        }),
        key: Some("mip.workers"),
        fields: &[Field {
            path: "workers",
            value: |o| {
                o.workers
                    .map_or_else(|| "auto".to_owned(), |n| n.to_string())
            },
        }],
        apply: |p, v| {
            p.opts.workers = if v == "auto" {
                None
            } else {
                match v.parse::<usize>() {
                    Ok(n) if n > 0 => Some(n),
                    _ => {
                        return Err(format!(
                            "bad --workers / `mip.workers` {v:?} (expected a count of at least 1, or auto)"
                        ));
                    }
                }
            };
            Ok(())
        },
    },
    Flag {
        name: "--racers",
        value: Value::Text {
            metavar: "N|F|auto",
            needs: "a value (N, a fraction F, or auto)",
        },
        group: Group::Parallelism,
        help: "The racers: workers that search the tree, each on its own thread. A count, a \
               fraction of the workers (0.75), or `auto`, the workers the heuristic workers leave.",
        default: Some(|o| o.racers.to_string()),
        key: Some("mip.racers"),
        fields: &[Field {
            path: "racers",
            value: |o| o.racers.to_string(),
        }],
        apply: |p, v| {
            p.opts.racers = crate::mip::Share::parse(v)
                .map_err(|why| format!("bad --racers / `mip.racers`: {why}"))?;
            Ok(())
        },
    },
    Flag {
        name: "--heuristic-workers",
        value: Value::Text {
            metavar: "N|F|auto",
            needs: "a value (N, a fraction F, or auto)",
        },
        group: Group::Parallelism,
        help: "The heuristic workers: workers that run the heuristics queue for good. A count, a \
               fraction of the workers, or `auto`, the workers the racers leave when --racers is \
               given and otherwise one.",
        default: Some(|o| o.heuristic_workers.to_string()),
        key: Some("mip.heuristic_workers"),
        fields: &[Field {
            path: "heuristic_workers",
            value: |o| o.heuristic_workers.to_string(),
        }],
        apply: |p, v| {
            p.opts.heuristic_workers = crate::mip::Share::parse(v).map_err(|why| {
                format!("bad --heuristic-workers / `mip.heuristic_workers`: {why}")
            })?;
            Ok(())
        },
    },
    Flag {
        name: "--jumpers",
        value: Value::Text {
            metavar: "N|F|auto",
            needs: "a value (N, a fraction F, or auto)",
        },
        group: Group::Parallelism,
        help: "The jumpers: racers that leave the tree for the heuristics queue while it is full \
               and come back. A count, a fraction of the racers, or `auto`, none.",
        default: Some(|o| o.jumpers.to_string()),
        key: Some("mip.jumpers"),
        fields: &[Field {
            path: "jumpers",
            value: |o| o.jumpers.to_string(),
        }],
        apply: |p, v| {
            p.opts.jumpers = crate::mip::Share::parse(v)
                .map_err(|why| format!("bad --jumpers / `mip.jumpers`: {why}"))?;
            Ok(())
        },
    },
    Flag {
        name: "--stats",
        value: Value::None,
        group: Group::InputOutput,
        help: "Print `stats.*` lines after the result.",
        default: Some(|_| on_off(Parsed::default().stats)),
        key: None,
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
        key: None,
        fields: &[],
        apply: |p, _| {
            p.solution = true;
            Ok(())
        },
    },
    Flag {
        name: "--solution-file",
        value: Value::Text {
            metavar: "PATH",
            needs: "a path",
        },
        group: Group::InputOutput,
        help: "Write the best point to `PATH` when the search ends, also on a limit or Ctrl-C: \
               `.sol` text (`name value` per column), or JSON with row activities when `PATH` \
               ends in `.json`.",
        default: Some(|_| "none".to_owned()),
        key: None,
        fields: &[],
        apply: |p, v| {
            p.solution_file = Some(v.to_owned());
            Ok(())
        },
    },
    Flag {
        name: "--solution-format",
        value: Value::Choice(&["auto", "sol", "json"]),
        group: Group::InputOutput,
        help: "Format of --solution-file; `auto` picks JSON for a `.json` path and `.sol` \
               otherwise.",
        default: Some(|_| "auto".to_owned()),
        key: None,
        fields: &[],
        apply: |p, v| {
            p.solution_format = match v {
                "sol" => SolutionFormat::Sol,
                "json" => SolutionFormat::Json,
                _ => SolutionFormat::Auto,
            };
            Ok(())
        },
    },
    Flag {
        name: "--presolve",
        value: Value::Choice(&["on", "off", "default"]),
        group: Group::Presolve,
        help: "Search on the model reduced by presolve rules that keep every integer solution. \
               `default` is the same as leaving it unset.",
        default: Some(|o| on_off(o.presolve)),
        key: Some("mip.presolve.enabled"),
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
        key: Some("mip.presolve.dominated_pairs"),
        fields: &[field!(presolve_dominated_pairs)],
        apply: |p, v| {
            p.opts.presolve_dominated_pairs = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Presolve substitutes a continuous column out of an equation also where its box is \
               not implied, keeping the row as the bound that box puts on the rest.",
        default: Some(|o| on_off(o.presolve_keep_row)),
        key: Some("mip.presolve.substitution.keep_row"),
        fields: &[field!(presolve_keep_row)],
        apply: |p, v| {
            p.opts.presolve_keep_row = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Choice(&["on", "off", "moved"]),
        group: Group::Presolve,
        help: "Before the root LP, rewrite each set-packing row as the larger clique the clique \
               table holds it in, drop the set-packing rows that are then implied, and fix what a \
               set-partitioning row's clique reaches past the row. `moved` keeps the rewrite only \
               when it raises the root LP's bound.",
        default: Some(|o| {
            if o.clique_strengthening && o.clique_strengthening_moved {
                "moved".to_owned()
            } else {
                on_off(o.clique_strengthening)
            }
        }),
        key: Some("mip.presolve.clique_strengthening"),
        fields: &[
            field!(clique_strengthening),
            field!(clique_strengthening_moved),
        ],
        apply: |p, v| {
            p.opts.clique_strengthening = v != "off";
            p.opts.clique_strengthening_moved = v == "moved";
            Ok(())
        },
    },
    Flag {
        name: "--parity",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Check integer equations for a contradiction modulo 2 before the search.",
        default: Some(|o| on_off(o.parity)),
        key: Some("mip.presolve.parity"),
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
        key: Some("mip.probing.mode"),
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
        key: Some("mip.probing.passes"),
        fields: &[field!(probing_budget.total_passes)],
        apply: |p, v| {
            p.opts.probing_budget.total_passes = passes("`mip.probing.passes`", v)?;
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
        key: Some("mip.probing.side_passes"),
        fields: &[field!(probing_budget.side_passes)],
        apply: |p, v| {
            p.opts.probing_budget.side_passes = passes("`mip.probing.side_passes`", v)?;
            Ok(())
        },
    },
    Flag {
        name: "--probing-stall",
        value: Value::Text {
            metavar: "K|off",
            needs: "a count (0 turns it off) or `off`",
        },
        group: Group::Presolve,
        help: "Stop probing after `K` probes in a row that find nothing. `off` never stops for this \
               reason.",
        default: Some(|o| zero_as(&o.probing_budget.stall.unwrap_or(0).to_string(), "off")),
        key: Some("mip.probing.stall"),
        fields: &[field!(probing_budget.stall)],
        apply: |p, v| {
            let v = word_as_zero(v, "off");
            let k: usize = count("`mip.probing.stall`", v)?;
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
        default: Some(|o| on_off(o.probing_cutoff)),
        key: Some("mip.probing.cutoff"),
        fields: &[field!(probing_cutoff)],
        apply: |p, v| {
            p.opts.probing_cutoff = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Keep the bounds a cutoff probe that did not prove the incumbent established, and \
               apply them at every node: every point better than the incumbent satisfies them.",
        default: Some(|o| on_off(o.probing_cutoff_fixings)),
        key: Some("mip.probing.cutoff_fixings"),
        fields: &[field!(probing_cutoff_fixings)],
        apply: |p, v| {
            p.opts.probing_cutoff_fixings = v == "on";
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
        key: Some("mip.probing.order"),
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
        key: Some("mip.probing.partitions"),
        fields: &[field!(probing_budget.partition_rows)],
        apply: |p, v| {
            p.opts.probing_budget.partition_rows = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "A set-partitioning row's branches share the propagation of the zeros they have in \
               common: the live members split in halves, recursively.",
        default: Some(|o| on_off(o.probing_budget.partition_shared)),
        key: Some("mip.probing.partitions_shared"),
        fields: &[field!(probing_budget.partition_shared)],
        apply: |p, v| {
            p.opts.probing_budget.partition_shared = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Binary probing keeps the implications between binaries it finds and propagates \
               them beside the rows in every later probe, contrapositives included.",
        default: Some(|o| on_off(o.probing_budget.pairs)),
        key: Some("mip.probing.pairs"),
        fields: &[field!(probing_budget.pairs)],
        apply: |p, v| {
            p.opts.probing_budget.pairs = v == "on";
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
        key: Some("mip.probing.both_orders"),
        fields: &[field!(probing_both_orders)],
        apply: |p, v| {
            p.opts.probing_both_orders = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "A search restarted on a racing probe's result races the probes again at its \
               own root, and may restart again on what they find.",
        default: Some(|o| on_off(o.restart_probe_again)),
        key: Some("mip.restart.probe_again"),
        fields: &[field!(restart_probe_again)],
        apply: |p, v| {
            p.opts.restart_probe_again = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--root-lp-yields",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Stop the root LP once probing that races it has a result that restarts the search.",
        default: Some(|o| on_off(o.root_lp_yields)),
        key: Some("mip.probing.root_lp_yields"),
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
        key: Some("mip.presolve.symmetry.enabled"),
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
        key: Some("mip.presolve.dual_aggregation"),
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
        key: Some("mip.presolve.coefficient_strengthening"),
        fields: &[field!(coefficient_strengthening)],
        apply: |p, v| {
            p.opts.coefficient_strengthening = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--implied-strengthening",
        value: Value::Choice(&["off", "probe", "aggregate", "full", "lift"]),
        group: Group::Presolve,
        help: "In a search the root restart starts on the racing probe's bounds, rounds on what \
               probing's two sides derive: `probe` probes every binary before that search, \
               `aggregate` also substitutes out the binaries both sides fix to opposite values, \
               `full` also tightens one-sided rows' coefficients by the bounds probing established \
               and implied, `lift` also adds a probed binary to the one-sided rows its side \
               leaves slack. The racing probe counts those binaries toward the restart share.",
        default: Some(|o| o.implied_strengthening.as_str().to_owned()),
        key: Some("mip.presolve.implied_strengthening"),
        fields: &[field!(implied_strengthening)],
        apply: |p, v| {
            p.opts.implied_strengthening = match v {
                "probe" => ImpliedStrengthening::Probe,
                "aggregate" => ImpliedStrengthening::Aggregate,
                "full" => ImpliedStrengthening::Full,
                "lift" => ImpliedStrengthening::Lift,
                _ => ImpliedStrengthening::Off,
            };
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Probe the binaries of the implied-strengthening rounds on every thread of the \
               search's budget, each thread a share, before the racers start.",
        default: Some(|o| on_off(o.implied_parallel)),
        key: Some("mip.probing.parallel"),
        fields: &[field!(implied_parallel)],
        apply: |p, v| {
            p.opts.implied_parallel = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--symmetry-orbitopes",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Fix the columns of a full orbitope's packing rows in place of Schreier-Sims cuts.",
        default: Some(|o| on_off(o.symmetry_orbitopes)),
        key: Some("mip.presolve.symmetry.orbitopes"),
        fields: &[field!(symmetry_orbitopes)],
        apply: |p, v| {
            p.opts.symmetry_orbitopes = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: Value::Choice(&["off", "static", "dynamic"]),
        group: Group::Presolve,
        help: "Handle the generators no orbitope takes by lexicographic reduction at the nodes instead of Schreier-Sims cuts, comparing in \
               the permutation's column order or in the order the path branched.",
        default: Some(|o| o.symmetry_lexred.map_or("off", LexOrder::as_str).to_owned()),
        key: Some("mip.presolve.symmetry.lexred"),
        fields: &[field!(symmetry_lexred)],
        apply: |p, v| {
            p.opts.symmetry_lexred = match v {
                "static" => Some(LexOrder::Static),
                "dynamic" => Some(LexOrder::Dynamic),
                _ => None,
            };
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Handle the generators no orbitope takes by orbital fixing at the nodes when the Schreier-Sims chain's cuts and fixings do not move \
               the root LP's bound: every orbit of the stabiliser of the path's 1-branchings \
               that holds a 0-branching is fixed to 0.",
        default: Some(|o| on_off(o.symmetry_orbital)),
        key: Some("mip.presolve.symmetry.orbital"),
        fields: &[field!(symmetry_orbital)],
        apply: |p, v| {
            p.opts.symmetry_orbital = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "With orbital fixing, at a node whose 1-branchings are all binaries also read the \
               generators that map those columns onto themselves as a set.",
        default: Some(|o| on_off(o.symmetry_orbital_setwise)),
        key: Some("mip.presolve.symmetry.orbital_setwise"),
        fields: &[field!(symmetry_orbital_setwise)],
        apply: |p, v| {
            p.opts.symmetry_orbital_setwise = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Generators that move a column that is not binary get Schreier-Sims cuts that order those columns, and no other handling.",
        default: Some(|o| on_off(o.symmetry_leaders_not_binary)),
        key: Some("mip.presolve.symmetry.leaders_not_binary"),
        fields: &[field!(symmetry_leaders_not_binary)],
        apply: |p, v| {
            p.opts.symmetry_leaders_not_binary = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Whether the cuts that order the columns that are not binary are built on a model \
               with an objective; off, they are built only on a model without one, and the \
               generators go to the other handlings.",
        default: Some(|o| on_off(o.symmetry_leaders_with_objective)),
        key: Some("mip.presolve.symmetry.leaders_with_objective"),
        fields: &[field!(symmetry_leaders_with_objective)],
        apply: |p, v| {
            p.opts.symmetry_leaders_with_objective = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "",
        value: ON_OFF,
        group: Group::Presolve,
        help: "Find the continuous columns that are implied integers and count them as \
               integers in the objective lattice the search prunes by.",
        default: Some(|o| on_off(o.implied_integers)),
        key: Some("mip.presolve.implied_integers"),
        fields: &[field!(implied_integers)],
        apply: |p, v| {
            p.opts.implied_integers = v == "on";
            Ok(())
        },
    },
    Flag {
        name: "--output",
        value: Value::Choice(&["auto", "silent", "familiar", "fancy"]),
        group: Group::InputOutput,
        help: "A progress log on stderr: `familiar` is a table, `fancy` a full-screen display with \
               plots of the incumbent and the dual bound. `auto` is `fancy` when stderr is a \
               terminal and `silent` otherwise.",
        default: Some(|_| {
            match Output::default() {
                Output::Auto => "auto",
                Output::Silent => "silent",
                Output::Familiar => "familiar",
                Output::Fancy => "fancy",
            }
            .to_owned()
        }),
        key: None,
        fields: &[],
        apply: |p, v| {
            p.output = match v {
                "auto" => Output::Auto,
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
        help: "Set one setting; `-s` for short. Repeatable. It applies where it stands among the \
               options, so a later option or setting overrides it.",
        default: None,
        key: None,
        fields: &[],
        apply: |p, v| {
            p.tree.set_text(v)?;
            p.apply_settings()
        },
    },
    Flag {
        name: "--config",
        value: Value::Text {
            metavar: "FILE.toml",
            needs: "a file",
        },
        group: Group::Settings,
        help: "Read settings from a TOML file; `-c` for short. Its `[lp]` table is left to \
               `einheit lp`, so one file can hold both engines' settings.",
        default: None,
        key: None,
        fields: &[],
        apply: |p, v| {
            let text = std::fs::read_to_string(v)
                .map_err(|e| format!("--config {v}: cannot read it: {e}"))?;
            p.tree
                .read_toml(&text)
                .and_then(|()| p.apply_settings())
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
        key: None,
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

    #[test]
    fn auto_output_is_the_hud_on_a_terminal_and_silent_anywhere_else() {
        assert_eq!(Output::default(), Output::Auto);
        assert_eq!(Output::Auto.on(true, false), Output::Fancy);
        assert_eq!(
            Output::Auto.on(false, false),
            Output::Silent,
            "a pipe or a file"
        );
        assert_eq!(Output::Auto.on(true, true), Output::Silent, "TERM=dumb");
        // An explicit mode is never second-guessed.
        assert_eq!(Output::Silent.on(true, false), Output::Silent);
        assert_eq!(Output::Fancy.on(false, true), Output::Fancy);
        assert_eq!(Output::Familiar.on(true, false), Output::Familiar);
    }

    /// The usage line names the command-line options and nothing else: scripts that drive
    /// `einheit mip` match the command, `--time-limit` and `--mip-gap` in it.
    const USAGE: &str = "usage: einheit mip <instance.mps|instance.lp> \
[--mps-format free|fixed|auto] [--time-limit SECS] [--node-limit N] [--memory-limit MIB] \
[--mip-gap FRAC] [--workers N|auto] [--racers N|F|auto] [--heuristic-workers N|F|auto] [--jumpers N|F|auto] [--stats] [--solution] [--solution-file PATH] \
[--solution-format auto|sol|json] [--output auto|silent|familiar|fancy] [--set KEY=VALUE] \
[--config FILE.toml] [--plugin PATH]";

    #[test]
    fn the_usage_line_names_the_command_line_options() {
        assert_eq!(usage("einheit mip"), USAGE);
    }

    #[test]
    fn every_option_is_named_once() {
        for (i, f) in FLAGS.iter().enumerate() {
            assert!(
                f.name.starts_with("--") || (f.name.is_empty() && !f.is_option()),
                "{:?}: an option is spelled `--…`; only a setting may have no flag",
                f.name
            );
            assert!(
                f.name.is_empty() || FLAGS[..i].iter().all(|g| g.name != f.name),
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

    /// The options that are about the run rather than the search: the input, the limits, the
    /// split of the threads, what is printed, and the settings inputs themselves. They are the
    /// only command-line options, and only the thread options also hold a `mip.*` setting.
    const RUN_LEVEL: [&str; 17] = [
        "--workers",
        "--racers",
        "--heuristic-workers",
        "--jumpers",
        "--mps-format",
        "--time-limit",
        "--node-limit",
        "--memory-limit",
        "--mip-gap",
        "--stats",
        "--solution",
        "--solution-file",
        "--solution-format",
        "--output",
        "--set",
        "--config",
        "--plugin",
    ];

    #[test]
    fn only_the_run_level_options_are_flags() {
        for f in FLAGS {
            let run_level = RUN_LEVEL.contains(&f.name);
            assert_eq!(
                f.is_option(),
                run_level,
                "{}: every search option is a `mip.*` setting and no flag; a run-level option is \
                 a flag with no setting",
                f.name
            );
            assert_eq!(
                f.is_option() && f.key.is_some(),
                OPTIONS_WITH_A_SETTING.contains(&f.name),
                "{}: only the listed options also hold a setting",
                f.name
            );
            if let Some(key) = f.key {
                assert_ne!(
                    f.value,
                    Value::None,
                    "{}: a switch cannot be set to off",
                    f.name
                );
                assert!(key.starts_with("mip."), "{key}");
                // A value setting under a multi-select strategy's table is one of einheit's own
                // components' switches or settings; it never takes the place of a plugin item,
                // whose name holds a dot.
                if key.starts_with("mip.branching.") {
                    assert!(
                        key.starts_with("mip.branching.reliability."),
                        "{key} sits under the branching strategy but belongs to no rule"
                    );
                }
                assert_eq!(
                    by_key(key).map(|g| g.name),
                    Some(f.name),
                    "{key} is named twice"
                );
                assert!(
                    FLAGS
                        .iter()
                        .filter_map(|g| g.key)
                        .all(|k| !k.starts_with(&format!("{key}."))),
                    "{key} is also a table"
                );
            }
        }
    }

    /// A setting and its option are one setter: each key given its option's default leaves the
    /// options at their defaults, and given `true`/`false` it does what `on`/`off` does.
    #[test]
    fn a_setting_and_its_option_set_the_same_fields() {
        let defaults = Options::default();
        for (key, literal, _) in crate::mip::settings::value_keys() {
            let f = by_key(key).unwrap();
            let mut parsed = Parsed::default();
            f.set(literal.trim_matches('"'), &mut parsed)
                .unwrap_or_else(|e| panic!("{key} = {literal}: {e}"));
            for field in f.fields {
                assert_eq!(
                    (field.value)(&parsed.opts),
                    (field.value)(&defaults),
                    "{key} = {literal} moved `{}`",
                    field.path
                );
            }
            let (Value::Choice(words) | Value::Optional(words)) = f.value else {
                continue;
            };
            if !words.contains(&"on") {
                continue;
            }
            for (bool_text, word) in [("true", "on"), ("false", "off")] {
                let (mut by_set, mut by_flag) = (Parsed::default(), Parsed::default());
                f.set(bool_text, &mut by_set).unwrap();
                f.parse_glued(word, &mut by_flag).unwrap();
                for field in f.fields {
                    assert_eq!(
                        (field.value)(&by_set.opts),
                        (field.value)(&by_flag.opts),
                        "{key} = {bool_text} and {} {word} differ on `{}`",
                        f.name,
                        field.path
                    );
                }
            }
        }
        let mut parsed = Parsed::default();
        let err = by_key("mip.probing.mode")
            .unwrap()
            .set("maybe", &mut parsed)
            .unwrap_err();
        assert!(
            err.contains("`mip.probing.mode`") && err.contains("race"),
            "{err}"
        );
        let err = by_key("mip.workers")
            .unwrap()
            .set("0", &mut parsed)
            .unwrap_err();
        assert!(err.contains("`mip.workers`"), "{err}");
        let err = by_key("mip.racers")
            .unwrap()
            .set("1.5", &mut parsed)
            .unwrap_err();
        assert!(
            err.contains("`mip.racers`") && err.contains("fraction"),
            "{err}"
        );
    }

    #[test]
    fn short_and_glued_options_name_their_option() {
        fn name(a: &str) -> Option<(&'static str, Option<&str>)> {
            split(a).map(|(f, v)| (f.name, v))
        }
        assert_eq!(name("-c"), Some(("--config", None)));
        assert_eq!(name("-s"), Some(("--set", None)));
        assert_eq!(
            name("-smip.racers=2"),
            Some(("--set", Some("mip.racers=2")))
        );
        assert_eq!(
            name("--set=mip.racers=2"),
            Some(("--set", Some("mip.racers=2")))
        );
        assert_eq!(name("--time-limit=60"), Some(("--time-limit", Some("60"))));
        assert_eq!(name("--time-limit"), Some(("--time-limit", None)));
        assert_eq!(name("--racers=2"), Some(("--racers", Some("2"))));
        // A setting's former flag is not an option.
        assert_eq!(name("--root-cuts=off"), None);
        assert_eq!(name("--root-cuts"), None);
        assert_eq!(name("--nope"), None);
        assert_eq!(name("-x"), None);
        assert_eq!(name("model.mps"), None);
        let mut parsed = Parsed::default();
        let err = flag("--stats")
            .unwrap()
            .parse_glued("x", &mut parsed)
            .unwrap_err();
        assert!(err.contains("takes no value"), "{err}");
        let err = flag("--solution-format")
            .unwrap()
            .parse_glued("x", &mut parsed)
            .unwrap_err();
        assert!(err.contains("auto|sol|json"), "{err}");
    }

    /// A command line that spells a setting's former flag is told the setting and how to give
    /// it; any other argument gets no note.
    #[test]
    fn a_former_flag_names_its_setting() {
        let hint = |a: &str| former_flag_hint(a).unwrap_or_default();
        assert!(
            hint("--probing").contains("`--set mip.probing.mode=on|off|race`"),
            "{}",
            hint("--probing")
        );
        assert!(
            hint("--root-cuts=off").contains("`--set mip.cuts.root.enabled=true|false`"),
            "{}",
            hint("--root-cuts=off")
        );
        assert!(
            hint("--heur-fp").contains("`mip.heuristics.pump_dp4.enabled`"),
            "{}",
            hint("--heur-fp")
        );
        assert!(
            hint("--brancher").contains("`--set mip.branching.use=NAME`"),
            "{}",
            hint("--brancher")
        );
        for arg in ["--time-limit", "--racers", "--nope", "racers", "-s"] {
            assert_eq!(former_flag_hint(arg), None, "{arg}");
        }
        for f in FLAGS
            .iter()
            .filter(|f| !f.is_option() && !f.name.is_empty())
        {
            assert!(former_flag_hint(f.name).is_some(), "{}", f.name);
        }
    }

    /// Settings apply where they stand on the command line, so a later one wins.
    #[test]
    fn settings_apply_left_to_right() {
        let racers = |argv: &[&str]| {
            let args: Vec<String> = argv.iter().map(|a| (*a).to_owned()).collect();
            let mut parsed = Parsed::default();
            let mut it = args.iter().peekable();
            while let Some(a) = it.next() {
                match split(a).unwrap() {
                    (f, None) => f.parse(&mut it, &mut parsed).unwrap(),
                    (f, Some(v)) => f.parse_glued(v, &mut parsed).unwrap(),
                }
            }
            parsed.opts.racers
        };
        assert_eq!(
            racers(&["-s", "mip.racers=3", "-s", "mip.racers=2"]),
            crate::mip::Share::Count(2)
        );
        assert_eq!(
            racers(&["-smip.racers=2", "--set", "mip.racers=3"]),
            crate::mip::Share::Count(3)
        );
        assert_eq!(racers(&["--set=mip.racers=5"]), crate::mip::Share::Count(5));
        // `--racers` is an option and a setting: the later of the two wins.
        assert_eq!(
            racers(&["--racers", "3", "-s", "mip.racers=2"]),
            crate::mip::Share::Count(2)
        );
        assert_eq!(
            racers(&["-smip.racers=2", "--racers", "3"]),
            crate::mip::Share::Count(3)
        );
    }

    #[test]
    fn a_choice_is_checked_before_it_is_applied() {
        let mut parsed = Parsed::default();
        let args = ["maybe".to_owned()];
        let err = flag("--output")
            .unwrap()
            .parse(&mut args.iter().peekable(), &mut parsed)
            .unwrap_err();
        assert!(
            err.contains("--output") && err.contains("auto|silent"),
            "{err}"
        );
        let none: Vec<String> = Vec::new();
        let err = flag("--output")
            .unwrap()
            .parse(&mut none.iter().peekable(), &mut parsed)
            .unwrap_err();
        assert!(
            err.contains("--output") && err.contains("auto|silent"),
            "{err}"
        );
        let err = by_key("mip.presolve.symmetry.enabled")
            .unwrap()
            .set("maybe", &mut parsed)
            .unwrap_err();
        assert!(
            err.contains("`mip.presolve.symmetry.enabled`") && err.contains("on | off"),
            "{err}"
        );
    }
}
