//! The MIP side of the command line: branch and bound, run by the MIP search's own parser.
//!
//! `einheit mip <args>` hands everything after the subcommand to that parser. With no subcommand
//! the model decides: [`instance`] finds the instance on the command line before clap reads it,
//! because a MIP solve's options (`--node-limit`, `--mip-gap`, `--set mip.…`) are not `einheit
//! lp`'s and clap would refuse them. The model is read once and handed over.

use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::mip::cli::flags::{Group, Value};
use crate::mip::cli::{Entry, Preloaded};
use crate::model::Lp;
use crate::model::mps::MpsFormat;

use super::color::{self, ColorChoice};
use super::flags;

/// The subcommands, which take the first positional's place.
const SUBCOMMANDS: [&str; 4] = ["lp", "mip", "config", "plugin"];

/// The instance a command line without a subcommand names, or `None` when it cannot be told
/// without clap: a subcommand, `--help`/`--version`, or not exactly one positional.
///
/// A flag's value is stepped over when the flag takes one in either parser — `einheit lp`'s
/// table or the MIP search's [`FLAGS`](crate::mip::cli::flags::FLAGS) — and a MIP option whose
/// value is optional (`--root-cuts`) steps over one of its words after it. A wrong guess costs nothing: the MIP parser and the LP path
/// both find their own instance and use a model read here only when it is the same path.
pub(super) fn instance(args: &[String]) -> Option<String> {
    let mut found: Option<&str> = None;
    let mut it = args.iter().peekable();
    while let Some(a) = it.next() {
        let a = a.as_str();
        if matches!(a, "-h" | "--help" | "-V" | "--version") {
            return None;
        }
        if let Some(long) = a.strip_prefix("--") {
            if long.is_empty() || long.contains('=') {
                continue;
            }
            match crate::mip::cli::flags::flag(a).map(|f| f.value) {
                Some(Value::Optional(words)) => {
                    if it.peek().is_some_and(|v| words.contains(&v.as_str())) {
                        it.next();
                    }
                }
                mip => {
                    if flags::takes_value(long) || mip.is_some_and(Value::takes_value) {
                        it.next();
                    }
                }
            }
            continue;
        }
        if a.starts_with('-') && a.len() > 1 {
            // `-c PATH` and `-s KEY=VALUE`; a value glued on (`-sKEY=VALUE`) is one token.
            if matches!(a, "-c" | "-s") {
                it.next();
            }
            continue;
        }
        if found.is_none() && SUBCOMMANDS.contains(&a) {
            return None;
        }
        if found.replace(a).is_some() {
            return None;
        }
    }
    found.map(str::to_owned)
}

/// The `--mps-format` a command line gives, `auto` without one; `None` for a value neither parser
/// accepts, which the parsers then report.
pub(super) fn mps_format(args: &[String]) -> Option<MpsFormat> {
    let mut format = MpsFormat::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let value = match a.strip_prefix("--mps-format") {
            Some("") => it.next().map(String::as_str),
            Some(glued) => glued.strip_prefix('='),
            None => continue,
        };
        format = match value? {
            "free" => MpsFormat::Free,
            "fixed" => MpsFormat::Fixed,
            "auto" => MpsFormat::Auto,
            _ => return None,
        };
    }
    Some(format)
}

/// Solve by branch and bound over `args` (the whole command line, or what follows `einheit mip`),
/// with the model `preloaded` when the caller has read it. The `fancy` HUD is drawn on stderr, so
/// `color` is decided for stderr.
pub(super) fn run(args: &[String], preloaded: Option<(&str, Lp)>, color: ColorChoice) -> ExitCode {
    let preloaded: Preloaded<'_> = preloaded;
    let entry = Entry {
        colour: color.on(&std::io::stderr()),
        interrupt: interrupt(),
        ..Entry::EINHEIT
    };
    crate::mip::cli::run_with(args, preloaded, entry)
}

/// Raised by the first Ctrl-C of a MIP solve.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// The flag a Ctrl-C raises, with the handler installed. The first Ctrl-C stops the search, which
/// then prints its result and writes `--solution-file` with the best incumbent as a limit would;
/// a second one exits at once with status 130, for a search that does not reach a stopping point
/// soon. `None` when no handler could be installed, so Ctrl-C ends the process as it would without
/// one.
fn interrupt() -> Option<&'static AtomicBool> {
    let installed = ctrlc::set_handler(|| {
        if INTERRUPTED.swap(true, Ordering::Relaxed) {
            std::process::exit(130);
        }
        eprintln!(
            "einheit: interrupted, stopping the search and reporting its best solution \
             (Ctrl-C again quits at once)"
        );
    });
    installed.is_ok().then_some(&INTERRUPTED)
}

/// `einheit mip <args>`: the help for no arguments, `-h` or `--help`, else the solve.
pub(super) fn subcommand(args: &[String], color: ColorChoice) -> ExitCode {
    let mut help = color::paint(help_command(), color);
    if args.is_empty() {
        let text = help.render_help();
        if color.on(&std::io::stderr()) {
            eprintln!("{}", text.ansi());
        } else {
            eprintln!("{text}");
        }
        return ExitCode::FAILURE;
    }
    if args.iter().any(|a| a == "--help") {
        let _ = help.print_long_help();
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "-h") {
        let _ = help.print_help();
        return ExitCode::SUCCESS;
    }
    run(args, None, color)
}

/// `einheit mip`'s help as a clap command, built from the MIP search's option table: one heading per
/// [`Group`], each option with its help sentence and default. It only renders the help; the MIP
/// search's own parser reads the command line.
fn help_command() -> clap::Command {
    use crate::mip::cli::flags::FLAGS;
    use clap::{Arg, ArgAction, Command};

    let defaults = crate::mip::Options::default();
    let mut cmd = Command::new("mip")
        .bin_name("einheit mip")
        .about("Solve the model by branch and bound (a preview)")
        .long_about(
            "Solve the model by branch and bound (a preview). The answer is printed on stdout as \
             `status=` and `objective=` lines, followed by the `stats.*` and `sol.*` blocks when \
             asked for; the solve log chosen by --output goes to stderr.\n\n\
             MILP is a preview: its interfaces and defaults may change between releases.",
        )
        .disable_version_flag(true)
        .arg(
            Arg::new("instance")
                .value_name("INSTANCE")
                .required(true)
                .help("The model to solve: an MPS file, or a CPLEX LP file when the name ends in `.lp`"),
        )
        .after_help(MIP_SHORT_FOOTER)
        .after_long_help(MIP_LONG_FOOTER);
    // clap orders the headings by their first option, so the options go in group order.
    for group in Group::ALL {
        for flag in FLAGS.iter().filter(|f| f.group == group) {
            let mut help = flag.help.to_owned();
            if let Some(default) = flag.default {
                help.push_str(&format!(" [default: {}]", default(&defaults)));
            }
            if let Some(key) = flag.setting.map(|s| s.key).or(flag.key) {
                help.push_str(&format!(" [setting: {key}]"));
            }
            let arg = Arg::new(flag.name)
                .long(flag.name.trim_start_matches("--"))
                .help_heading(group.title())
                .help(help);
            let arg = match flag.value {
                Value::None => arg.action(ArgAction::SetTrue),
                Value::Optional(words) => arg.num_args(0..=1).value_name(words.join("|")),
                Value::Choice(words) => arg.value_name(words.join("|")),
                Value::Text { metavar, .. } => arg.value_name(metavar),
            };
            cmd = cmd.arg(arg);
        }
    }
    // `--color` is read by `einheit` before the MIP parser sees the command line.
    cmd.arg(color::arg().help_heading(Group::InputOutput.title()))
}

/// The `einheit mip -h` footer.
const MIP_SHORT_FOOTER: &str = "\
Every search option is also a `mip.*` setting: put settings in a TOML file for -c/--config, or \
change one with -s/--set. `einheit config` prints them with their defaults.";

/// The `einheit mip --help` footer.
const MIP_LONG_FOOTER: &str = "\
Solver settings: every search option is also a `mip.*` setting, named beside it, and the \
search's components (the branching rule, the heuristics, the cut separators, lazy constraints, \
observers and controllers) are selected in the `mip.*` slots. Settings go in a TOML file read by \
-c/--config, or one at a time with -s/--set mip.key=value; `einheit config` prints them with \
their defaults. Options and settings apply left to right, so a later one wins; a slot that is set \
decides over the options that switch its components. A settings file may also hold `lp.*` \
settings, which `einheit lp` reads and a MIP solve leaves alone.

An option that takes on|off needs the value; --root-cuts alone means on. Its setting takes true \
or false as well.";

/// The `mip.*` settings `einheit config` prints after the LP tree, with the names `registry`
/// offers for each slot.
pub(super) fn render(registry: &crate::plugin::Registry) -> String {
    crate::mip::settings::render(registry)
}

/// The `einheit mip` option and `mip.*` setting reference as Markdown, appended to `einheit lp`'s
/// on the docs site's reference page: one table per [`Group`] of the MIP option table, then the
/// settings tree's keys and the built-in components' settings.
pub(super) fn reference_markdown() -> String {
    use crate::mip::cli::flags::FLAGS;
    use crate::plugin::SettingKind;
    use std::fmt::Write as _;

    let cell = |text: &str| text.replace('|', "\\|");
    let defaults = crate::mip::Options::default();
    let mut out = String::from(
        "\n## MIP command-line options\n\n`einheit mip` takes these options, and so does `einheit` \
         on a model with integer columns. They are part of the MILP preview. `einheit mip --help` \
         lists them under these headings. **Setting** is the `mip.*` setting a settings file or \
         `--set` gives the same value under: an option and its setting apply left to right, so \
         the later one wins. Where the setting is a slot (`….use`) that selects the option's \
         component, the setting decides and the option has no effect.\n",
    );
    for group in Group::ALL {
        let _ = write!(
            out,
            "\n### {}\n\n| Option | Default | Description | Setting |\n| --- | --- | --- | --- |\n",
            group.title()
        );
        for flag in FLAGS.iter().filter(|f| f.group == group) {
            let spelling = match flag.value.spelling() {
                v if v.is_empty() => flag.name.to_owned(),
                v => format!("{} {v}", flag.name),
            };
            let default = flag
                .default
                .map_or_else(|| "—".to_owned(), |d| format!("`{}`", d(&defaults)));
            let setting = match (flag.setting, flag.key) {
                (Some(s), _) => match s.item {
                    Some(item) => format!("`{}` (`{item}`)", s.key),
                    None => format!("`{}`", s.key),
                },
                (None, Some(key)) => format!("`{key}`"),
                (None, None) => "—".to_owned(),
            };
            let _ = writeln!(
                out,
                "| `{}` | {default} | {} | {setting} |",
                cell(&spelling),
                cell(flag.help)
            );
        }
        let _ = writeln!(out, "\nSee {}.", see_also(group));
    }

    let registry = crate::mip::plugin::registry();
    let keys = crate::mip::settings::keys(&registry);
    out.push_str(
        "\n## MIP settings\n\nA MIP solve reads the `mip.*` tree. Each `use` key is a slot that \
         selects components by name; see [MIP settings](/cli/config/#mip-settings). A list \
         replaces the default list.\n\n| Setting | Values | Default | Description |\n\
         | --- | --- | --- | --- |\n",
    );
    let names = |names: &[String]| {
        names
            .iter()
            .map(|n| format!("`{n}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    for key in &keys {
        let values = match (key.names.is_empty(), key.list) {
            (true, false) => "`true` \\| `false`".to_owned(),
            (true, true) => "a list of plugins' names".to_owned(),
            (false, false) => format!("one of {}, or a plugin's", names(&key.names)),
            (false, true) => format!("a list of {}, or plugins'", names(&key.names)),
        };
        let _ = writeln!(
            out,
            "| `{}` | {values} | `{}` | {} |",
            key.key,
            key.default,
            cell(key.help)
        );
    }
    out.push_str(
        "\n### Component settings\n\nThe settings of einheit's own components. A setting sits \
         under its component's slot and name, and is refused when the slot does not select the \
         component.\n\n| Setting | Values | Default | Description |\n| --- | --- | --- | --- |\n",
    );
    for key in &keys {
        let Some(slot) = key.key.strip_suffix(".use") else {
            continue;
        };
        for item in &key.names {
            for spec in registry.settings(item) {
                let values = match &spec.kind {
                    SettingKind::Bool => "`true` \\| `false`".to_owned(),
                    SettingKind::Int => "an integer".to_owned(),
                    SettingKind::Float => "a number".to_owned(),
                    SettingKind::Choice(words) => words
                        .iter()
                        .map(|w| format!("`{w}`"))
                        .collect::<Vec<_>>()
                        .join(" \\| "),
                    _ => "text".to_owned(),
                };
                let _ = writeln!(
                    out,
                    "| `{slot}.{item}.{}` | {values} | `{}` | {} |",
                    spec.key,
                    spec.default.to_toml(),
                    cell(&spec.help)
                );
            }
        }
    }
    out
}

/// The docs pages that describe a group's techniques.
fn see_also(group: Group) -> &'static str {
    match group {
        Group::Limits => "[Limits, gap & tolerances](/milp/limits/)",
        Group::Parallelism => "[Search & racing](/milp/search/#racers)",
        Group::InputOutput => "[Output & statistics](/cli/output/#mip-output)",
        Group::Presolve => {
            "[Presolve](/milp/presolve/), [Parity check](/milp/presolve/parity/), \
             [Symmetry handling](/milp/presolve/symmetry/), \
             [Domain propagation](/milp/propagation/) and [Probing](/milp/propagation/probing/)"
        }
        Group::Cuts => "[Cutting planes](/milp/cuts/)",
        Group::Heuristics => "[Primal heuristics](/milp/heuristics/)",
        Group::Branching => "[Branching](/milp/branching/)",
        Group::Search => {
            "[Reduced-cost fixing](/milp/search/reduced-cost-fixing/), \
             [Restarts](/milp/search/restarts/) and [Node LPs](/milp/search/node-lps/)"
        }
        Group::Settings => {
            "[MIP settings](/cli/config/#mip-settings) and [MIP plugins](/plugins/mip/)"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn the_instance_is_found_past_either_parsers_values() {
        let cases: &[(&[&str], Option<&str>)] = &[
            (&["m.mps"], Some("m.mps")),
            (&["--node-limit", "5", "m.mps"], Some("m.mps")),
            (&["--presolve-dump", "d.mps", "m.mps"], Some("m.mps")),
            (&["--set", "mip.branching.use=x", "m.mps"], Some("m.mps")),
            (&["-s", "a=b", "m.mps", "--stats"], Some("m.mps")),
            (&["--root-cuts", "off", "m.mps"], Some("m.mps")),
            (&["--root-cuts", "m.mps"], Some("m.mps")),
            (&["--time-limit=5", "m.mps"], Some("m.mps")),
            (&["lp", "m.mps"], None),
            (&["config"], None),
            (&["m.mps", "--help"], None),
            (&["a.mps", "b.mps"], None),
            (&["--stats"], None),
        ];
        for (argv, want) in cases {
            assert_eq!(instance(&args(argv)).as_deref(), *want, "{argv:?}");
        }
    }

    #[test]
    fn the_help_lists_every_option_under_its_group() {
        let help = help_command().render_long_help().to_string();
        assert!(
            help.starts_with("Solve the model by branch and bound"),
            "{help}"
        );
        assert!(
            help.contains("Usage: einheit mip [OPTIONS] <INSTANCE>"),
            "{help}"
        );
        for flag in crate::mip::cli::flags::FLAGS {
            assert!(help.contains(flag.name), "{} missing:\n{help}", flag.name);
        }
        let mut at = 0;
        for group in Group::ALL {
            let heading = format!("\n{}:\n", group.title());
            let found = help[at..]
                .find(&heading)
                .unwrap_or_else(|| panic!("{heading:?} missing or out of order:\n{help}"));
            at += found + heading.len();
        }
        assert!(
            help.contains("--color <auto|always|never>"),
            "the --color option:\n{help}"
        );
        assert!(
            help.contains("[default: auto]"),
            "the --racers default:\n{help}"
        );
    }

    #[test]
    fn the_mps_format_is_read_in_both_spellings() {
        assert_eq!(mps_format(&args(&["m.mps"])), Some(MpsFormat::Auto));
        assert_eq!(
            mps_format(&args(&["--mps-format", "fixed", "m.mps"])),
            Some(MpsFormat::Fixed)
        );
        assert_eq!(
            mps_format(&args(&["--mps-format=free", "m.mps"])),
            Some(MpsFormat::Free)
        );
        assert_eq!(mps_format(&args(&["--mps-format", "odd"])), None);
    }
}
