//! `einheit form` — flatten or solve an einheit_form model file and its data (`form` feature, a
//! preview).
//!
//! ```text
//! einheit form flatten <model.efm> <data.efd> [--select inst=form]… [--mps <out.mps>]
//! einheit form solve   <model.efm> <data.efd> [--select inst=form]… [--time-limit <seconds>]
//! ```
//!
//! `--select` picks the formulation an attached instance is flattened with; an instance it does
//! not name takes its default. The model is flattened for einheit's branch and bound, which
//! enforces indicators, so a formulation stating one may be picked; no cut or column loop runs, so
//! one needing lazy cuts or pricing is not. `flatten` prints the flat model's size and optionally
//! writes it as MPS (which holds no indicator). `solve` runs branch and bound on it and prints one
//! JSON object: the status, the objective, the formulation picked for every instance, every
//! column's value by name, and how many indicator sides were coupled.
//!
//! Both solve with indicator coupling on ([`mip_options`](crate::form::mip_options)): an indicator
//! side whose largest violation is finite over the bounds the model's rows imply is coupled to its
//! binary, so the relaxation holds what the big-M formulation's would.

use std::process::ExitCode;

use crate::form::{
    Data, ENFORCES, FlatModel, Flattened, Model, Selection, flatten_enforcing, solve_flat,
};
use crate::mip;

use super::color::{self, ColorChoice};

const USAGE: &str = "usage:
  einheit form flatten <model.efm> <data.efd> [--select inst=form]... [--mps <out.mps>]
  einheit form solve   <model.efm> <data.efd> [--select inst=form]... [--time-limit <seconds>]";

/// `einheit form`'s subcommands.
const SUBCOMMANDS: [&str; 2] = ["flatten", "solve"];

/// Run `einheit form` over the arguments after `form`; `-h` or `--help` prints the help of
/// `einheit form`, or of the `flatten` or `solve` it follows.
pub(super) fn subcommand(args: &[String], color: ColorChoice) -> ExitCode {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        let mut help = color::paint(help_command(), color);
        // Built first, so a subcommand inherits the styles, the colour choice and `--color`.
        help.build();
        let sub = args
            .first()
            .map(String::as_str)
            .filter(|a| SUBCOMMANDS.contains(a));
        let _ = match sub {
            Some(name) => help
                .find_subcommand_mut(name)
                .expect("a declared subcommand")
                .print_help(),
            None => help.print_help(),
        };
        return ExitCode::SUCCESS;
    }
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("einheit form: {message}");
            ExitCode::FAILURE
        }
    }
}

/// `einheit form`'s help as a clap command. It only renders the help; [`options`] reads the
/// command line.
fn help_command() -> clap::Command {
    use clap::{Arg, ArgAction, Command};

    let model_and_data = [
        Arg::new("model")
            .value_name("MODEL.efm")
            .required(true)
            .help("The einheit_form model file"),
        Arg::new("data")
            .value_name("DATA.efd")
            .required(true)
            .help("The data file the model is instantiated with"),
        Arg::new("select")
            .long("select")
            .value_name("INSTANCE=FORMULATION")
            .action(ArgAction::Append)
            .help(
                "The formulation an attached instance is flattened with; an instance not named \
                 takes its default. Repeatable",
            ),
    ];
    Command::new("form")
        .bin_name("einheit form")
        .about("Flatten or solve an einheit_form model file and its data (a preview)")
        .disable_version_flag(true)
        .disable_help_subcommand(true)
        .subcommand_required(true)
        .subcommand(
            Command::new("flatten")
                .about("Flatten the model and print its size: columns, rows and nonzeros")
                .args(model_and_data.clone())
                .arg(
                    Arg::new("mps")
                        .long("mps")
                        .value_name("OUT.mps")
                        .help("Also write the flat model as MPS, which holds no indicator"),
                ),
        )
        .subcommand(
            Command::new("solve")
                .about(
                    "Solve the model by branch and bound and print one JSON object: the status, \
                     the objective, the formulation picked for every instance and every \
                     column's value",
                )
                .args(model_and_data)
                .arg(
                    Arg::new("time-limit")
                        .long("time-limit")
                        .value_name("SECONDS")
                        .help("Stop the search after this many seconds"),
                ),
        )
        .arg(color::arg())
}

struct Options {
    select: Selection,
    mps: Option<String>,
    time_limit: Option<f64>,
}

fn options(rest: &[String]) -> Result<Options, String> {
    let mut parsed = Options {
        select: Selection::new(),
        mps: None,
        time_limit: None,
    };
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .ok_or_else(|| format!("{flag} takes a value\n{USAGE}"))?;
        match flag.as_str() {
            "--select" => {
                let (instance, formulation) = value
                    .split_once('=')
                    .ok_or_else(|| format!("--select takes instance=formulation, got {value}"))?;
                parsed
                    .select
                    .insert(instance.to_owned(), formulation.to_owned());
            }
            "--mps" => parsed.mps = Some(value.clone()),
            "--time-limit" => {
                parsed.time_limit = Some(
                    value
                        .parse::<f64>()
                        .map_err(|_| format!("--time-limit takes seconds, got {value}"))?,
                );
            }
            _ => return Err(format!("unknown option {flag}\n{USAGE}")),
        }
    }
    Ok(parsed)
}

fn run(args: &[String]) -> Result<(), String> {
    let [command, model_path, data_path, rest @ ..] = args else {
        return Err(USAGE.to_owned());
    };
    let opts = options(rest)?;
    let model = Model::decode(&read(model_path)?).map_err(|e| format!("{model_path}: {e}"))?;
    let data = Data::decode(&read(data_path)?).map_err(|e| format!("{data_path}: {e}"))?;
    let flattened =
        flatten_enforcing(&model, &data, &opts.select, ENFORCES).map_err(|e| e.to_string())?;
    let name = stem(model_path);
    match command.as_str() {
        "flatten" => {
            if opts.time_limit.is_some() {
                return Err("--time-limit applies to solve".to_owned());
            }
            summarize(&flattened.flat);
            if let Some(out) = &opts.mps {
                let lp = flattened.flat.to_lp(&name).map_err(|e| e.to_string())?;
                std::fs::write(out, einheit_model::mps::write_mps(&lp))
                    .map_err(|e| format!("{out}: {e}"))?;
            }
            Ok(())
        }
        "solve" => {
            if opts.mps.is_some() {
                return Err("--mps applies to flatten".to_owned());
            }
            let solution =
                solve_flat(&flattened.flat, &name, opts.time_limit).map_err(|e| e.to_string())?;
            println!("{}", solution_json(&flattened, &solution));
            Ok(())
        }
        _ => Err(USAGE.to_owned()),
    }
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

fn stem(path: &str) -> String {
    let file = path.rsplit('/').next().unwrap_or(path);
    file.split('.').next().unwrap_or(file).to_owned()
}

fn summarize(flat: &FlatModel) {
    let nnz: usize = flat.rows.iter().map(|r| r.coeffs.len()).sum();
    println!(
        "columns={} rows={} nonzeros={}",
        flat.columns.len(),
        flat.rows.len(),
        nnz
    );
}

/// `{"status": …, "objective": …, "picks": {…}, "x": {"name": value, …},
/// "indicator_couplings": n}` — `null` for a missing number.
fn solution_json(flattened: &Flattened, solution: &mip::Solution) -> String {
    let (status, objective, x) = (solution.status, solution.objective, &solution.x);
    let flat = &flattened.flat;
    let number = |v: f64| {
        if v.is_finite() {
            format!("{v:?}")
        } else {
            "null".to_owned()
        }
    };
    let values: Vec<String> = flat
        .columns
        .iter()
        .zip(x)
        .map(|(c, &v)| format!("{}: {}", json_string(&c.name), number(v)))
        .collect();
    let picks: Vec<String> = flattened
        .picks
        .iter()
        .map(|(instance, form)| format!("{}: {}", json_string(instance), json_string(form)))
        .collect();
    // A model flattened at a declared relaxation bounds the structure: its optimum is a bound.
    let status = if flattened.relaxed.is_empty() || status != mip::Status::Optimal {
        status.as_str()
    } else {
        "bound"
    };
    format!(
        "{{\"status\": {}, \"objective\": {}, \"picks\": {{{}}}, \"x\": {{{}}}, \
         \"indicator_couplings\": {}}}",
        json_string(status),
        number(objective),
        picks.join(", "),
        values.join(", "),
        solution.indicator_couplings
    )
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `einheit form`, `form flatten` and `form solve` each have a styled help listing their
    /// options and `--color`.
    #[test]
    fn form_and_its_subcommands_have_a_styled_help() {
        let mut help = color::paint(help_command(), ColorChoice::Always);
        help.build();
        let top = help.render_help().ansi().to_string();
        assert!(top.contains("\x1b[1m\x1b[32mUsage:"), "{top}");
        for (name, own) in [("flatten", "--mps"), ("solve", "--time-limit")] {
            let sub = help.find_subcommand_mut(name).unwrap();
            let text = sub.render_help().to_string();
            assert!(
                text.contains(&format!(
                    "Usage: einheit form {name} [OPTIONS] <MODEL.efm> <DATA.efd>"
                )),
                "{text}"
            );
            for option in ["--select", own, "--color"] {
                assert!(text.contains(option), "{name} lacks {option}:\n{text}");
            }
        }
    }
}
