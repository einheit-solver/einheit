//! The `einheit` command line — the project's one shipped entrypoint, for linear and
//! mixed-integer programs.
//!
//! ```text
//! einheit afiro.mps                       # classify, then solve the LP
//! einheit air03.mps --time-limit 60       # integer markers: branch and bound (`mip` feature)
//! einheit lp air03.mps                    # force the LP engine: solve the relaxation
//! einheit mip air03.mps --racers 1        # force branch and bound, one racer
//! einheit lp model.mps --set lp.simplex.presolve.mode=off --solution-file model.sol
//! einheit model.mps --config tuned.toml   # solver settings from a file
//! einheit config                          # every setting with its default, as TOML
//! einheit form solve flow.efm flow.efd    # an einheit_form model and its data (`form` feature)
//! ```
//!
//! Parsing is [clap](https://docs.rs/clap)'s, driven by one table: `cli::flags` declares every
//! option once — its spelling, config key, `--help` heading, description, default and effect —
//! and the clap command, the help text, `einheit config` and the generated reference
//! ([`reference_markdown`]) are all built from it. Run-level options (input, output, limits) are
//! flags; every solver setting is a key set in a TOML file (`--config`) or with
//! `--set section.key=value` (`cli::config`). They apply left to right, so a later one overrides
//! an earlier one.
//!
//! Mixed-integer models are solved by einheit's branch and bound, behind the default `mip`
//! feature, and that path is a **preview**: a MIP solve prints one line on stderr saying so
//! (`cli.preview_notice = false` turns it off). The MIP search keeps its own parser, options and
//! `key=value` output contract (`cli::mip`). A build without the feature refuses an integer model
//! rather than silently relaxing it.
//!
//! ## Auto-detection
//!
//! With no subcommand the mode is decided **on the parsed model**, never by sniffing the file text:
//! [`Model::has_integer_vars`] over the columns the reader marked integer/binary. An integer model is
//! solved by branch and bound, or refused without the `mip` feature — never relaxed, because the
//! relaxation's optimum is a different number from the model's. One parse serves both the
//! detection and the solve: the instance is found and read before clap parses, so a MIP solve's
//! own options reach its parser. An explicit `lp` subcommand always wins, and on an integer model
//! it solves the relaxation on purpose; `mip` forces branch and bound.
//!
//! ## The output contract
//!
//! `einheit lp` prints a HiGHS-style report on stdout — the benchmark harness parses ours and
//! HiGHS's with the same regexes — followed by the `sol.*`, `fp.*` and `stats.*` blocks when asked
//! for. See [`lp`] for the report and the reasons behind the less obvious options.

use std::process::ExitCode;

use crate::model::Model;
use crate::model::{lp_format, mps};

mod color;
mod config;
mod config_v0;
mod display;
mod flags;
#[cfg(feature = "form")]
mod form;
pub mod lp;
#[cfg(feature = "mip")]
mod mip;
mod plugins;
mod renamed;
#[cfg(test)]
mod shape_rules;

/// Which solver the invocation runs — chosen by an explicit subcommand or by [`detect`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The LP engine (`einheit lp`): solve the continuous problem. On a model with integer
    /// variables this is the **relaxation**, which is a legitimate thing to ask for.
    Lp,
    /// A model with integer or binary columns: branch and bound (`einheit mip`). A build without
    /// the `mip` feature refuses such a model and points at `einheit lp <file>` for the relaxation.
    Mip,
}

/// The mode a model implies: MIP when it declares any integer or binary column, else LP.
///
/// This is the whole auto-detection rule. It reads the *parsed* model, so it is exactly as good as
/// the reader's integrality handling (MPS `MARKER`/`INTORG` and the LP-format `general`/`binary`
/// sections) — and it cannot be fooled by an integer marker sitting in a comment.
pub fn detect(model: &Model) -> Mode {
    if model.has_integer_vars() {
        Mode::Mip
    } else {
        Mode::Lp
    }
}

/// Read and parse an instance. The format is chosen by extension — `.lp` is
/// [CPLEX LP format](crate::model::lp_format), anything else (incl. `.mps`) is
/// [MPS](crate::model::mps) — and both readers produce the same [`Model`], so everything downstream is
/// format-agnostic.
pub fn load(path: &str) -> Result<Model, String> {
    load_with(path, mps::MpsFormat::default())
}

/// Read and parse an instance under an explicit MPS record layout (`--mps-format`).
///
/// The layout is a parameter because no single rule reads every MPS file: some parse only as
/// free-form and some only as fixed-column. `format` is ignored for `.lp` input.
pub fn load_with(path: &str, format: mps::MpsFormat) -> Result<Model, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let is_lp_format = std::path::Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("lp"));
    let lp = if is_lp_format {
        lp_format::parse_lp(&text).map_err(|e| e.to_string())?
    } else {
        mps::parse_mps_with(&text, format).map_err(|e| e.to_string())?
    };
    // A coefficient above the solvable magnitude is refused before any solve.
    crate::model::check_matrix_values(&lp).map_err(|e| format!("cannot solve {path}: {e}"))?;
    Ok(lp)
}

/// The `einheit` command as clap sees it — every option, every subcommand. The shell-completion
/// and documentation generators start from this.
pub fn command() -> clap::Command {
    flags::command()
}

/// The option and setting reference as Markdown: `einheit lp`'s options and settings, then, with
/// the `mip` feature, `einheit mip`'s options and the `mip.*` settings. The docs site's CLI
/// reference page is generated from it, so it lists exactly the options the binary accepts.
pub fn reference_markdown() -> String {
    #[cfg_attr(not(feature = "mip"), allow(unused_mut))]
    let mut out = flags::reference_markdown();
    #[cfg(feature = "mip")]
    out.push_str(&mip::reference_markdown());
    out
}

/// The `einheit` command for a binary with `registry`'s plugins: its version names the plugins
/// other than einheit's own.
fn command_with(registry: &crate::plugin::Registry) -> clap::Command {
    let cmd = flags::command();
    let added: Vec<String> = registry.added_plugins().map(ToString::to_string).collect();
    if added.is_empty() {
        cmd
    } else {
        let plugins = added.join(", ");
        // `-V` prints the short version, `--version` the long one: both name the plugins.
        let long = format!(
            "{}\nplugins: {plugins}",
            cmd.get_long_version().unwrap_or(crate::VERSION)
        );
        cmd.version(format!("{} (plugins: {plugins})", crate::VERSION))
            .long_version(long)
    }
}

/// Run the CLI over `args` (the process arguments **without** `argv[0]`), with einheit's own
/// parts only.
pub fn run(args: &[String]) -> ExitCode {
    main_with(crate::plugin::Registry::builtin(), args)
}

/// Run the CLI over `args` (the process arguments **without** `argv[0]`) with `registry`'s
/// plugins available, as well as the plugin libraries the run loads: those in
/// `EINHEIT_PLUGIN_PATH`, then those in `plugins.path`. A program that adds plugins compiled into
/// it calls this from its `main`:
///
/// ```no_run
/// use einheit::plugin::Registry;
/// use std::process::ExitCode;
///
/// fn main() -> ExitCode {
///     let registry = Registry::builtin(); // .with(my_plugin::entry()).unwrap()
///     let args: Vec<String> = std::env::args().skip(1).collect();
///     einheit::cli::main_with(registry, &args)
/// }
/// ```
///
/// `einheit --version` lists the plugins other than einheit's own.
pub fn main_with(mut registry: crate::plugin::Registry, args: &[String]) -> ExitCode {
    // `--color` is every subcommand's, and the MIP and form parsers do not know it: take it off
    // before anything reads the command line.
    let (color, args) = match color::take(args) {
        Ok(taken) => taken,
        Err(why) => {
            eprintln!("einheit: error: {why}");
            return ExitCode::from(2);
        }
    };
    let args = args.as_slice();
    if let Err(why) = plugins::load_env(&mut registry) {
        eprintln!("einheit: {why}");
        return ExitCode::FAILURE;
    }
    // With no subcommand, an integer model goes to the MIP search with its own options, which
    // clap's `einheit lp` table would refuse: read the instance first. A continuous model read
    // here is handed to the LP path, so it is still read once.
    #[cfg(feature = "mip")]
    let mut read: Option<Read> = None;
    #[cfg(feature = "mip")]
    if let Some(path) = mip::instance(args)
        && let Some(format) = mip::mps_format(args)
    {
        let start = std::time::Instant::now();
        match load_with(&path, format) {
            Ok(model) => {
                if detect(&model) == Mode::Mip {
                    return mip::run(args, Some((&path, model)), color);
                }
                read = Some((path, model, start.elapsed()));
            }
            // Indicator constraints are a MIP's: the MIP command reads them into its model.
            Err(why) if why.contains(mps::INDICATORS_NEED_A_MODEL) => {
                return mip::run(args, None, color);
            }
            Err(_) => {}
        }
    }
    #[cfg(not(feature = "mip"))]
    let read: Option<Read> = None;
    let mut cmd = color::paint(command_with(&registry), color);
    let argv = std::iter::once("einheit").chain(args.iter().map(String::as_str));
    let matches = match cmd.try_get_matches_from_mut(argv) {
        Ok(m) => m,
        Err(e) => return exit_with(&e),
    };
    match matches.subcommand() {
        Some(("lp", sub)) => {
            let lp = cmd
                .find_subcommand_mut("lp")
                .expect("`lp` is a declared subcommand");
            let (mut settings, path) = match resolve(lp, sub) {
                Ok(parsed) => parsed,
                Err(code) => return code,
            };
            settings.color = color;
            let selection = match select(&mut registry, &settings) {
                Ok(selection) => selection,
                Err(code) => return code,
            };
            lp::run(settings, &path, None, &registry, selection)
        }
        Some(("config", sub)) => {
            let cfg = cmd
                .find_subcommand_mut("config")
                .expect("`config` is a declared subcommand");
            match flags::resolve(cfg, sub) {
                Ok((settings, applied)) => {
                    if let Err(why) = plugins::load_settings(&mut registry, &settings) {
                        eprintln!("einheit config: {why}");
                        return ExitCode::FAILURE;
                    }
                    // A listing names every installed plugin's parts, so every one is loaded.
                    plugins::offer_installed(&mut registry, &settings);
                    plugins::load_all(&mut registry, "einheit config");
                    // The MIP part is checked before anything is printed, so a refused setting
                    // prints no half-written file.
                    #[cfg(feature = "mip")]
                    let mip_text = {
                        // The MIP search's slots offer its own components beside the plugins'.
                        let mut mip_registry = crate::mip::plugin::registry();
                        let checked = plugins::load_env(&mut mip_registry)
                            .and_then(|()| plugins::load_settings(&mut mip_registry, &settings))
                            .and_then(|()| {
                                plugins::offer_installed(&mut mip_registry, &settings);
                                plugins::load_all(&mut mip_registry, "einheit config");
                                mip::settings_tree(&settings)
                            })
                            .and_then(|(tree, opts)| {
                                mip::check(&mut mip_registry, &tree, opts).map(|()| tree)
                            });
                        match checked {
                            Ok(tree) => mip::render(&mip_registry, &tree),
                            Err(why) => {
                                eprintln!("einheit config: {why}");
                                return ExitCode::FAILURE;
                            }
                        }
                    };
                    #[cfg(not(feature = "mip"))]
                    if settings
                        .mip_sources
                        .iter()
                        .any(|s| matches!(s, flags::MipSource::Assign(_)))
                    {
                        eprintln!(
                            "einheit config: this einheit was built without the `mip` feature, \
                             so it has no `mip.*` settings"
                        );
                        return ExitCode::FAILURE;
                    }
                    print!("{}", config::render(&settings, &applied));
                    print!("{}", config::render_plugins(&settings, &registry));
                    #[cfg(feature = "mip")]
                    print!("{mip_text}");
                    ExitCode::SUCCESS
                }
                Err(e) => exit_with(&e),
            }
        }
        // `plugin` built a binary with plugins compiled in until plugins became libraries that
        // are loaded. It is still recognized so an old invocation gets the replacement named.
        Some(("plugin", _)) => {
            eprintln!(
                "einheit: error: there is no `plugin` subcommand — plugins are libraries that are \
                 loaded, not compiled in. Install one with `cargo einheit install <crate>`, or \
                 name a library in `plugins.path` (a settings file or `--set \
                 plugins.path=<file or directory>`) or in EINHEIT_PLUGIN_PATH."
            );
            ExitCode::FAILURE
        }
        #[cfg(feature = "mip")]
        Some(("mip", sub)) => {
            let rest: Vec<String> = sub
                .get_many::<String>("args")
                .map(|v| v.cloned().collect())
                .unwrap_or_default();
            mip::subcommand(&rest, color)
        }
        // Without the `mip` feature, `mip` is still RECOGNIZED and answered rather than reported
        // as an unknown argument, so an invocation that works on the default build says why it
        // does not work on this one.
        #[cfg(not(feature = "mip"))]
        Some(("mip", _)) => {
            eprintln!(
                "einheit: error: there is no `mip` subcommand — this einheit was built without \
                 the `mip` feature, which solves mixed-integer models. `einheit lp <file>` \
                 solves a model's continuous relaxation."
            );
            ExitCode::FAILURE
        }
        // `einheit form` reads an einheit_form model file and its data, with its own arguments.
        #[cfg(feature = "form")]
        Some(("form", sub)) => {
            let rest: Vec<String> = sub
                .get_many::<String>("args")
                .map(|v| v.cloned().collect())
                .unwrap_or_default();
            form::subcommand(&rest, color)
        }
        #[cfg(not(feature = "form"))]
        Some(("form", _)) => {
            eprintln!(
                "einheit: error: there is no `form` subcommand — this einheit was built without \
                 the `form` feature, which reads einheit_form models."
            );
            ExitCode::FAILURE
        }
        // No subcommand: classify the model after reading it.
        _ => {
            let (mut settings, path) = match resolve(&mut cmd, &matches) {
                Ok(parsed) => parsed,
                Err(code) => return code,
            };
            settings.color = color;
            let selection = match select(&mut registry, &settings) {
                Ok(selection) => selection,
                Err(code) => return code,
            };
            auto(settings, &path, read, &registry, selection, args)
        }
    }
}

/// A model read before clap parsed the command line: its path, the model and the read time.
type Read = (String, Model, std::time::Duration);

/// Apply the parsed flags and settle what they imply for each other. Everything here runs before
/// the model is read, so a bad flag or a refused combination costs no parse.
fn resolve(
    cmd: &mut clap::Command,
    matches: &clap::ArgMatches,
) -> Result<(flags::Settings, String), ExitCode> {
    let mut settings = flags::settings(cmd, matches).map_err(|e| exit_with(&e))?;
    if let Err(e) = settings.finish() {
        eprintln!("einheit lp: {e}");
        return Err(ExitCode::FAILURE);
    }
    let path = matches
        .get_one::<String>("instance")
        .expect("INSTANCE is required")
        .clone();
    Ok((settings, path))
}

/// Load the plugin libraries the settings name, then check the run's plugin selection against
/// the registry, before the model is read.
fn select(
    registry: &mut crate::plugin::Registry,
    settings: &flags::Settings,
) -> Result<plugins::Selection, ExitCode> {
    plugins::load_settings(registry, settings)
        .map(|()| plugins::offer_installed(registry, settings))
        .and_then(|()| plugins::select(registry, settings))
        .map_err(|why| {
            eprintln!("einheit lp: {why}");
            ExitCode::FAILURE
        })
}

/// Print a clap outcome — help and `--version` on stdout with status 0, a usage error on stderr
/// with status 2 — and return its exit status.
fn exit_with(e: &clap::Error) -> ExitCode {
    let _ = e.print();
    if e.kind() == clap::error::ErrorKind::UnknownArgument
        && let Some(clap::error::ContextValue::String(arg)) =
            e.get(clap::error::ContextKind::InvalidArg)
        && let Some(hint) = former_flag_hint(arg)
    {
        eprintln!("\n{hint}");
    }
    ExitCode::from(u8::try_from(e.exit_code()).unwrap_or(2))
}

/// The note for an argument that spells a flag a setting replaced, in either engine: an
/// `einheit lp` flag, or an `einheit mip` one that reached clap because the instance could not be
/// found before it.
fn former_flag_hint(arg: &str) -> Option<String> {
    let lp = flags::former_flag_hint(arg);
    #[cfg(feature = "mip")]
    let lp = lp.or_else(|| crate::mip::cli::flags::former_flag_hint(arg));
    lp
}

fn auto(
    settings: flags::Settings,
    path: &str,
    read: Option<Read>,
    registry: &crate::plugin::Registry,
    selection: plugins::Selection,
    args: &[String],
) -> ExitCode {
    let (model, elapsed) = match read {
        Some((read_path, model, elapsed)) if read_path == path => (model, elapsed),
        _ => {
            let read_start = std::time::Instant::now();
            match load_with(path, settings.mps_format) {
                Ok(m) => (m, read_start.elapsed()),
                Err(e) => {
                    eprintln!("einheit: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    };
    match detect(&model) {
        Mode::Lp => lp::run(settings, path, Some((model, elapsed)), registry, selection),
        // Reached when the instance could not be found before clap parsed (an option the scan
        // does not know): the command line passed `einheit lp`'s table, and the MIP parser reads
        // it again.
        #[cfg(feature = "mip")]
        Mode::Mip => mip::run(args, Some((path, model)), settings.color),
        // Without the MILP engine, solving an integer model's relaxation WITHOUT being asked would
        // be the wrong answer quietly, so this reports instead. `einheit lp <file>` remains the
        // way to ask for the relaxation on purpose.
        #[cfg(not(feature = "mip"))]
        Mode::Mip => {
            let _ = args;
            eprintln!(
                "einheit: error: {path} is a mixed-integer model, and this einheit was built \
                 without the `mip` feature, so it solves linear programs only.\n\
                 \n\
                 REFUSING to solve its continuous relaxation: the relaxation's optimum is a \
                 different number from this model's, and returning it here would look like an \
                 answer.\n\
                 \n\
                 \x20\x20einheit lp {path}    solve the relaxation, if that is what you want\n\
                 \x20\x20cargo install einheit    a build with the `mip` feature (the default) \
                 solves it by branch and bound"
            );
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// min −x  s.t.  x ≤ 4,  x in `[0, 10]` — continuous, no MARKER block.
    const PURE_LP_MPS: &str = "\
NAME lp
ROWS
 N COST
 L CAP
COLUMNS
 X COST -1.0 CAP 1.0
RHS
 R CAP 4.0
BOUNDS
 UP B X 10.0
ENDATA
";

    /// The same model with `X` inside a MARKER INTORG/INTEND block — an integer variable.
    const INTEGER_MPS: &str = "\
NAME mip
ROWS
 N COST
 L CAP
COLUMNS
 M1 'MARKER' 'INTORG'
 X COST -1.0 CAP 1.0
 M2 'MARKER' 'INTEND'
RHS
 R CAP 4.0
BOUNDS
 UP B X 10.0
ENDATA
";

    #[test]
    fn detects_lp_when_no_column_is_integer() {
        let model = mps::parse_mps(PURE_LP_MPS).unwrap();
        assert_eq!(detect(&model), Mode::Lp);
    }

    #[test]
    fn detects_mip_from_an_integer_marker() {
        let model = mps::parse_mps(INTEGER_MPS).unwrap();
        assert_eq!(detect(&model), Mode::Mip);
    }
}

#[cfg(test)]
mod plugin_tests {
    use super::command_with;
    use crate::plugin::Registry;
    use crate::plugin::sdk::Plugin;

    fn extra() -> Plugin {
        Plugin::new("extra", "2.0.0")
    }

    crate::plugin::sdk::plugin_entry!(fn extra_entry = extra);

    /// `--version` names the linked plugins, and only when there are any besides einheit's own.
    #[test]
    fn the_version_names_added_plugins() {
        let plain = command_with(&Registry::builtin());
        assert_eq!(plain.get_version(), Some(crate::VERSION));
        let with = command_with(&Registry::builtin().with(extra_entry()).unwrap());
        assert_eq!(
            with.get_version().map(ToString::to_string),
            Some(format!("{} (plugins: extra@2.0.0)", crate::VERSION))
        );
        assert!(
            with.get_long_version()
                .is_some_and(|v| v.ends_with("\nplugins: extra@2.0.0")),
            "{:?}",
            with.get_long_version()
        );
    }
}
