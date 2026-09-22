//! The `einheit` command line — the project's one shipped entrypoint, for linear programs.
//!
//! ```text
//! einheit afiro.mps                       # classify, then solve the LP
//! einheit air03.mps                       # integer markers: refused, not relaxed
//! einheit lp air03.mps                    # force the LP engine: solve the relaxation
//! einheit lp model.mps --set presolve.mode=off --solution-file model.sol
//! einheit model.mps --config tuned.toml   # solver settings from a file
//! einheit config                          # every setting with its default, as TOML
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
//! The MILP engine is the separate `einheit-mip` binary. It is not published while the MILP
//! crate is not, and a published crate cannot depend on an unpublished one.
//!
//! ## Auto-detection
//!
//! With no subcommand the mode is decided **on the parsed model**, never by sniffing the file text:
//! [`Lp::has_integer_vars`] over the columns the reader marked integer/binary. An integer model is
//! refused rather than relaxed, because the relaxation's optimum is a different number from the
//! model's. One parse serves both the detection and the solve. An explicit `lp` subcommand always
//! wins, and on an integer model it solves the relaxation on purpose.
//!
//! ## The output contract
//!
//! `einheit lp` prints a HiGHS-style report on stdout — the benchmark harness parses ours and
//! HiGHS's with the same regexes — followed by the `sol.*`, `fp.*` and `stats.*` blocks when asked
//! for. See [`lp`] for the report and the reasons behind the less obvious options.

use std::process::ExitCode;

use einheit_lp::model::Lp;
use einheit_lp::{lp_format, mps};

mod config;
mod display;
mod flags;
pub mod lp;
mod plugin_cmd;
mod plugins;
mod solution_file;

/// Which solver the invocation runs — chosen by an explicit subcommand or by [`detect`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The LP engine (`einheit lp`): solve the continuous problem. On a model with integer
    /// variables this is the **relaxation**, which is a legitimate thing to ask for.
    Lp,
    /// The MILP engine (`einheit mip`): branch and bound to a proven integer optimum.
    Mip,
}

/// The mode a model implies: MIP when it declares any integer or binary column, else LP.
///
/// This is the whole auto-detection rule. It reads the *parsed* model, so it is exactly as good as
/// the reader's integrality handling (MPS `MARKER`/`INTORG` and the LP-format `general`/`binary`
/// sections) — and it cannot be fooled by an integer marker sitting in a comment.
pub fn detect(model: &Lp) -> Mode {
    if model.has_integer_vars() {
        Mode::Mip
    } else {
        Mode::Lp
    }
}

/// Read and parse an instance. The format is chosen by extension — `.lp` is
/// [CPLEX LP format](einheit_lp::lp_format), anything else (incl. `.mps`) is
/// [MPS](einheit_lp::mps) — and both readers produce the same [`Lp`], so everything downstream is
/// format-agnostic.
pub fn load(path: &str) -> Result<Lp, String> {
    load_with(path, mps::MpsFormat::default())
}

/// Read and parse an instance under an explicit MPS record layout (`--mps-format`).
///
/// The layout is a parameter because no single rule reads every MPS file: some parse only as
/// free-form and some only as fixed-column. `format` is ignored for `.lp` input.
pub fn load_with(path: &str, format: mps::MpsFormat) -> Result<Lp, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let is_lp_format = std::path::Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("lp"));
    if is_lp_format {
        lp_format::parse_lp(&text).map_err(|e| e.to_string())
    } else {
        mps::parse_mps_with(&text, format).map_err(|e| e.to_string())
    }
}

/// The `einheit` command as clap sees it — every option, every subcommand. The shell-completion
/// and documentation generators start from this.
pub fn command() -> clap::Command {
    flags::command()
}

/// The `einheit lp` option reference as Markdown, one table per `--help` heading. The docs site's
/// CLI reference page is generated from it, so it lists exactly the options the binary accepts.
pub fn reference_markdown() -> String {
    flags::reference_markdown()
}

/// The `einheit` command for a binary with `registry`'s plugins: its version names the plugins
/// other than einheit's own.
fn command_with(registry: &crate::plugin::Registry) -> clap::Command {
    let cmd = flags::command();
    let added: Vec<String> = registry.added_plugins().map(ToString::to_string).collect();
    if added.is_empty() {
        cmd
    } else {
        cmd.version(format!(
            "{} (plugins: {})",
            crate::VERSION,
            added.join(", ")
        ))
    }
}

/// Run the CLI over `args` (the process arguments **without** `argv[0]`), with einheit's own
/// parts only.
pub fn run(args: &[String]) -> ExitCode {
    main_with(crate::plugin::Registry::builtin(), args)
}

/// Run the CLI over `args` (the process arguments **without** `argv[0]`) with `registry`'s
/// plugins available. A binary that links plugins calls this from its `main`:
///
/// ```no_run
/// use einheit::plugin::Registry;
/// use std::process::ExitCode;
///
/// fn main() -> ExitCode {
///     let registry = Registry::builtin(); // .with(some_plugin::plugin()).unwrap()
///     let args: Vec<String> = std::env::args().skip(1).collect();
///     einheit::cli::main_with(registry, &args)
/// }
/// ```
///
/// `einheit --version` lists the plugins other than einheit's own.
pub fn main_with(mut registry: crate::plugin::Registry, args: &[String]) -> ExitCode {
    let mut cmd = command_with(&registry);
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
            let (settings, path) = match resolve(lp, sub) {
                Ok(parsed) => parsed,
                Err(code) => return code,
            };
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
                    print!("{}", config::render(&settings, &applied));
                    print!("{}", config::render_plugins(&settings, &registry));
                    ExitCode::SUCCESS
                }
                Err(e) => exit_with(&e),
            }
        }
        Some(("plugin", sub)) => plugin_cmd::run(sub, &registry),
        // `mip` is still RECOGNIZED, and answered rather than reported as an unknown argument.
        // It was a subcommand here until the MILP engine moved to its own binary, and a bare
        // "unknown subcommand" would leave anyone with the old invocation in their fingers — or
        // in a script — guessing at what replaced it.
        Some(("mip", sub)) => {
            let rest: Vec<&str> = sub
                .get_many::<String>("args")
                .into_iter()
                .flatten()
                .map(String::as_str)
                .collect();
            eprintln!(
                "einheit: error: there is no `mip` subcommand — the MILP engine has its own \
                 binary.\n\
                 \n\
                 \x20\x20einheit-mip {}",
                rest.join(" ")
            );
            ExitCode::FAILURE
        }
        // No subcommand: classify the model after reading it.
        _ => {
            let (settings, path) = match resolve(&mut cmd, &matches) {
                Ok(parsed) => parsed,
                Err(code) => return code,
            };
            let selection = match select(&mut registry, &settings) {
                Ok(selection) => selection,
                Err(code) => return code,
            };
            auto(settings, &path, &registry, selection)
        }
    }
}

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

/// Check the run's plugin selection against the registry before the model is read.
fn select(
    registry: &mut crate::plugin::Registry,
    settings: &flags::Settings,
) -> Result<plugins::Selection, ExitCode> {
    plugins::select(registry, settings).map_err(|why| {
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
        && let Some(hint) = flags::former_flag_hint(arg)
    {
        eprintln!("\n{hint}");
    }
    ExitCode::from(u8::try_from(e.exit_code()).unwrap_or(2))
}

fn auto(
    settings: flags::Settings,
    path: &str,
    registry: &crate::plugin::Registry,
    selection: plugins::Selection,
) -> ExitCode {
    let read_start = std::time::Instant::now();
    let model = match load_with(path, settings.mps_format) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("einheit: {e}");
            return ExitCode::FAILURE;
        }
    };
    match detect(&model) {
        Mode::Lp => lp::run(
            settings,
            path,
            Some((model, read_start.elapsed())),
            registry,
            selection,
        ),
        // Detection still runs, and still classifies — it just cannot dispatch any more. Solving
        // an integer model's relaxation WITHOUT being asked would be the wrong answer quietly, so
        // this reports instead. `einheit lp <file>` remains the way to ask for the relaxation on
        // purpose.
        Mode::Mip => {
            eprintln!(
                "einheit: error: {path} is a mixed-integer model, and this binary solves linear \
                 programs.\n\
                 \n\
                 REFUSING to solve its continuous relaxation: the relaxation's optimum is a \
                 different number from this model's, and returning it here would look like an \
                 answer.\n\
                 \n\
                 \x20\x20einheit-mip {path}   branch and bound to the integer optimum\n\
                 \x20\x20einheit lp {path}    solve the relaxation, if that is what you want"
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
    use crate::plugin::{Plugin, Registrar, Registry};

    struct Extra;

    impl Plugin for Extra {
        fn name(&self) -> &'static str {
            "extra"
        }
        fn version(&self) -> &'static str {
            "2.0.0"
        }
        fn register(&self, _: &mut Registrar<'_>) {}
    }

    /// `--version` names the linked plugins, and only when there are any besides einheit's own.
    #[test]
    fn the_version_names_added_plugins() {
        let plain = command_with(&Registry::builtin());
        assert_eq!(plain.get_version(), Some(crate::VERSION));
        let with = command_with(&Registry::builtin().with(Extra).unwrap());
        assert_eq!(
            with.get_version().map(ToString::to_string),
            Some(format!("{} (plugins: extra@2.0.0)", crate::VERSION))
        );
    }
}
