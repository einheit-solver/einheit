//! The MIP side of the command line: branch and bound, run by einheit-mip's own parser.
//!
//! `einheit mip <args>` hands everything after the subcommand to that parser. With no subcommand
//! the model decides: [`instance`] finds the instance on the command line before clap reads it,
//! because a MIP solve's options (`--node-limit`, `--mip-gap`, `--set mip.…`) are not `einheit
//! lp`'s and clap would refuse them. The model is read once and handed over.

use std::process::ExitCode;

use einheit_mip::cli::flags::{Group, Value};
use einheit_mip::cli::{Entry, Preloaded};
use einheit_model::Lp;
use einheit_model::mps::MpsFormat;

use super::flags;

/// The subcommands, which take the first positional's place.
const SUBCOMMANDS: [&str; 4] = ["lp", "mip", "config", "plugin"];

/// The instance a command line without a subcommand names, or `None` when it cannot be told
/// without clap: a subcommand, `--help`/`--version`, or not exactly one positional.
///
/// A flag's value is stepped over when the flag takes one in either parser — `einheit lp`'s
/// table or the MIP search's [`FLAGS`](einheit_mip::cli::flags::FLAGS) — and a MIP option whose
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
            match einheit_mip::cli::flags::flag(a).map(|f| f.value) {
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
/// with the model `preloaded` when the caller has read it.
pub(super) fn run(args: &[String], preloaded: Option<(&str, Lp)>) -> ExitCode {
    let preloaded: Preloaded<'_> = preloaded;
    einheit_mip::cli::run_with(args, preloaded, Entry::EINHEIT)
}

/// `einheit mip <args>`: the usage line for no arguments or `--help`, else the solve.
pub(super) fn subcommand(args: &[String]) -> ExitCode {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        let usage = einheit_mip::cli::usage(Entry::EINHEIT.command);
        return if args.is_empty() {
            eprintln!("{usage}");
            ExitCode::FAILURE
        } else {
            println!("{usage}");
            ExitCode::SUCCESS
        };
    }
    run(args, None)
}

/// The `mip.*` settings `einheit config` prints after the LP tree, with the names `registry`
/// offers for each slot.
pub(super) fn render(registry: &einheit_plugin::Registry) -> String {
    einheit_mip::settings::render(registry)
}

/// The `einheit mip` option and `mip.*` setting reference as Markdown, appended to `einheit lp`'s
/// on the docs site's reference page: one table per [`Group`] of the MIP option table, then the
/// settings tree's keys and the built-in components' settings.
pub(super) fn reference_markdown() -> String {
    use einheit_mip::cli::flags::FLAGS;
    use einheit_plugin::SettingKind;
    use std::fmt::Write as _;

    let cell = |text: &str| text.replace('|', "\\|");
    let defaults = einheit_mip::Options::default();
    let mut out = String::from(
        "\n## MIP command-line options\n\n`einheit mip` takes these options, and so does `einheit` \
         on a model with integer columns. They are part of the MILP preview. `einheit mip --help` \
         prints them as one usage line. **Setting** is the `mip.*` setting that selects the same \
         component; when the setting is given, it decides and the option has no effect.\n",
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
            let setting = flag.setting.map_or_else(
                || "—".to_owned(),
                |s| match s.item {
                    Some(item) => format!("`{}` (`{item}`)", s.key),
                    None => format!("`{}`", s.key),
                },
            );
            let _ = writeln!(
                out,
                "| `{}` | {default} | {} | {setting} |",
                cell(&spelling),
                cell(flag.help)
            );
        }
        let _ = writeln!(out, "\nSee {}.", see_also(group));
    }

    let registry = einheit_mip::plugin::registry();
    let keys = einheit_mip::settings::keys(&registry);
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
