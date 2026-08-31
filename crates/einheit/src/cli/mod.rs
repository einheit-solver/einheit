//! The `einheit` command line — **one entrypoint for both LP and MILP**.
//!
//! ```text
//! einheit afiro.mps          # auto: no integer markers → LP
//! einheit air03.mps          # auto: MARKER INTORG      → MIP
//! einheit lp  air03.mps      # force LP: solve the relaxation only
//! einheit lp --driver dual --presolve on model.mps
//! ```
//!
//! Two rules shape the surface:
//!
//! 1. **Flag namespaces stay per-subcommand.** The LP surface is ~25 flags and growing and the MIP
//!    surface is its own; a merged namespace would collide (`--presolve` means different things)
//!    and force every future LP lever to justify itself. [`lp`] keeps its own parser, verbatim
//!    from the retired `einheit-lp` binary; the MILP parser moved out with its engine.
//! 2. **The output contracts are NOT unified.** LP keeps the HiGHS-style report (the benchmark
//!    harness parses ours and HiGHS's with the *same* regexes) and MIP keeps the pinned `key=value`
//!    contract from. See each module's docs — both are load-bearing.
//!
//! ## Auto-detection
//!
//! With no subcommand the mode is decided **on the parsed model**, never by sniffing the file text:
//! [`Lp::has_integer_vars`] over the columns the reader marked integer/binary. One parse
//! serves both the detection and the solve — the chosen mode is handed the model it was detected
//! from, so auto costs exactly one read. An explicit subcommand always wins, and `einheit lp` on a
//! MIP file is meaningful: it solves the relaxation.
//!
//! See `CLI surface — **One binary: `einheit`.** It is the only command-line entrypoint the project ships, and it reaches both engines — lp einheit and the MILP layer.` and ADR 0013 (The closed node-kind set is einheit_form's language specification) for the *why*.

use std::process::ExitCode;

use einheit_lp::model::Lp;
use einheit_lp::{lp_format, mps};

pub mod lp;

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

/// The `--mps-format` value, scanned out of the raw arguments.
///
/// Scanned separately from each subcommand's option parser because the model is loaded *before*
/// the subcommand is known in auto-detect mode — the flag has to be readable at that point.
pub(crate) fn mps_format_from_args(args: &[String]) -> Result<mps::MpsFormat, String> {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a != "--mps-format" {
            continue;
        }
        return match it.next().map(String::as_str) {
            Some("free") => Ok(mps::MpsFormat::Free),
            Some("fixed") => Ok(mps::MpsFormat::Fixed),
            Some("auto") => Ok(mps::MpsFormat::Auto),
            Some(other) => Err(format!(
                "--mps-format expects free|fixed|auto, got `{other}`"
            )),
            None => Err("--mps-format expects free|fixed|auto".to_string()),
        };
    }
    Ok(mps::MpsFormat::default())
}

/// A model already read off disk, handed to a subcommand so auto-detection costs only one parse.
pub(crate) type Preloaded<'a> = Option<(&'a str, Lp)>;

const USAGE: &str = "\
usage: einheit [lp] <instance.mps|instance.lp> [options]

  einheit <instance>       solve the LP; an integer model is REFUSED, never silently relaxed
  einheit lp  <instance>   force the LP engine (on an integer model: solve the relaxation)

Run `einheit lp` with no instance for its options.

Integer models are solved by the `einheit-mip` binary, which is a development tool and is not
part of a release.";

/// Run the CLI over `args` (the process arguments **without** `argv[0]`).
pub fn run(args: &[String]) -> ExitCode {
    match args.first().map(String::as_str) {
        None => {
            eprintln!("{USAGE}");
            ExitCode::FAILURE
        }
        Some("-h" | "--help" | "help") => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some("-V" | "--version") => {
            println!("einheit {}", crate::VERSION);
            ExitCode::SUCCESS
        }
        Some("lp") => lp::run(&args[1..], None),
        // `mip` is still RECOGNIZED, and answered rather than reported as an unknown argument.
        // It was a subcommand here until the MILP engine moved to its own binary, and a bare
        // "unknown subcommand" would leave anyone with the old invocation in their fingers — or
        // in a script — guessing at what replaced it.
        Some("mip") => {
            eprintln!(
                "einheit: error: there is no `mip` subcommand — the MILP engine has its own \
                 binary.\n\
                 \n\
                 \x20\x20einheit-mip {}",
                args[1..].join(" ")
            );
            ExitCode::FAILURE
        }
        // No subcommand: detect from the model. The instance is located first (see
        // `instance_path`), parsed once, and the parse is handed to whichever mode it selects.
        _ => auto(args),
    }
}

fn auto(args: &[String]) -> ExitCode {
    let Some(path) = instance_path(args) else {
        eprintln!(
            "einheit: could not tell which argument is the instance file — name it explicitly \
             with `einheit lp <file>` or `einheit mip <file>`.\n\n{USAGE}"
        );
        return ExitCode::FAILURE;
    };
    let format = match mps_format_from_args(args) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("einheit: {e}");
            return ExitCode::FAILURE;
        }
    };
    let model = match load_with(path, format) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("einheit: {e}");
            return ExitCode::FAILURE;
        }
    };
    match detect(&model) {
        Mode::Lp => lp::run(args, Some((path, model))),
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

/// Locate the instance path in a subcommand-less invocation.
///
/// Two guards, deliberately belt-and-braces because a mis-identified path would silently solve the
/// wrong thing:
///
/// 1. skip any flag, and skip the **value** of a flag listed in [`lp::VALUE_FLAGS`] /
///    (the parser's own list, kept beside the parser that consumes it);
/// 2. accept a bare word only when it **names an existing file** — so even a value whose flag was
///    never registered (`--presolve on`) cannot be mistaken for the model.
///
/// When neither guard yields a candidate the caller errors out and points at the explicit
/// subcommands, rather than guessing.
fn instance_path(args: &[String]) -> Option<&str> {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg.starts_with('-') {
            let takes_value = lp::VALUE_FLAGS.contains(&arg);
            i += if takes_value { 2 } else { 1 };
            continue;
        }
        if std::path::Path::new(arg).is_file() {
            return Some(arg);
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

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

    #[test]
    fn instance_path_skips_flags_and_their_values() {
        let dir = std::env::temp_dir().join(format!("einheit-cli-detect-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.mps");
        std::fs::write(&model, PURE_LP_MPS).unwrap();
        let model = model.to_str().unwrap();

        // The value of a registered value-flag is skipped even when it looks like a bare word.
        let a = args(&["--presolve", "on", model, "--stats"]);
        assert_eq!(instance_path(&a), Some(model));

        // Flags before and after the instance; a boolean flag consumes nothing.
        let a = args(&["--stats", model, "--driver", "dual"]);
        assert_eq!(instance_path(&a), Some(model));

        // Nothing on the command line names a file → no guess.
        let a = args(&["--stats", "--driver", "dual"]);
        assert_eq!(instance_path(&a), None);
    }

    /// The second guard on its own: an unregistered flag's value is rejected because it is not a
    /// file, so a future value-flag that someone forgets to list still cannot be mistaken for the
    /// model.
    #[test]
    fn instance_path_rejects_a_bare_word_that_is_not_a_file() {
        let a = args(&["--not-a-registered-flag", "definitely-not-a-file-xyz"]);
        assert_eq!(instance_path(&a), None);
    }
}
