//! The `einheit-form` command line — flatten or solve an einheit_form model file and its data.
//!
//! ```text
//! einheit-form flatten    <model.efm> <data.efd> [--select inst=form]… [--mps <out.mps>]
//! einheit-form solve      <model.efm> <data.efd> [--select inst=form]… [--time-limit <seconds>]
//! einheit-form solve-flat <flat.efl> [--time-limit <seconds>]
//! ```
//!
//! `--select` picks the formulation an attached instance is flattened with; an instance it does
//! not name takes its default. The model is flattened for einheit-mip, which enforces indicators,
//! so a formulation stating one may be picked. `flatten` prints the flat model's size and
//! optionally writes it as MPS (which holds no indicator). `solve` runs branch and bound on it and
//! prints one JSON object: the status, the objective, the formulation picked for every instance,
//! every column's value by name, and how many indicator sides were coupled. `solve-flat` solves a
//! flat model the frontend already bound (a flat file) and prints the status, the objective, the
//! column values in column order and the coupled sides — how the frontend solves through einheit.
//!
//! Both solve with indicator coupling on ([`MipOptions::indicator_coupling`]): an indicator side
//! whose largest violation is finite over the bounds the model's rows imply is coupled to its
//! binary, so the relaxation holds what the big-M formulation's would.

use std::process::ExitCode;

use einheit_form::{Data, FlatModel, Flattened, Model, Selection, flatten_enforcing};
use einheit_mip::{MipOptions, MipSolution, MipStatus, solve_model};

/// What einheit-mip enforces natively: a formulation stating an indicator is eligible.
const ENFORCES: &[&str] = &["indicator"];

const USAGE: &str = "usage:
  einheit-form flatten    <model.efm> <data.efd> [--select inst=form]... [--mps <out.mps>]
  einheit-form solve      <model.efm> <data.efd> [--select inst=form]... [--time-limit <seconds>]
  einheit-form solve-flat <flat.efl> [--time-limit <seconds>]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("einheit-form: {message}");
            ExitCode::FAILURE
        }
    }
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
    if let [command, flat_path, rest @ ..] = args
        && command == "solve-flat"
    {
        return solve_flat(flat_path, rest);
    }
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
                std::fs::write(out, einheit_lp::mps::write_mps(&lp))
                    .map_err(|e| format!("{out}: {e}"))?;
            }
            Ok(())
        }
        "solve" => {
            if opts.mps.is_some() {
                return Err("--mps applies to flatten".to_owned());
            }
            let model = flattened.flat.to_model(&name).map_err(|e| e.to_string())?;
            let solution = solve_model(&model, &mip_options(opts.time_limit));
            println!("{}", solution_json(&flattened, &solution));
            Ok(())
        }
        _ => Err(USAGE.to_owned()),
    }
}

/// Solve a flat file and print `{"status", "objective", "x": [...]}`, `x` in column order.
fn solve_flat(path: &str, rest: &[String]) -> Result<(), String> {
    let opts = options(rest)?;
    if opts.mps.is_some() || !opts.select.is_empty() {
        return Err("solve-flat takes only --time-limit".to_owned());
    }
    let flat = FlatModel::decode(&read(path)?).map_err(|e| format!("{path}: {e}"))?;
    let model = flat.to_model(&stem(path)).map_err(|e| e.to_string())?;
    let solution = solve_model(&model, &mip_options(opts.time_limit));
    let x: Vec<String> = solution.x.iter().map(|&v| number(v)).collect();
    println!(
        "{{\"status\": {}, \"objective\": {}, \"x\": [{}], \"indicator_couplings\": {}}}",
        json_string(solution.status.as_str()),
        number(solution.objective),
        x.join(", "),
        solution.indicator_couplings
    );
    Ok(())
}

/// The options both solve commands run einheit-mip with: the time limit, and indicator coupling
/// on.
fn mip_options(time_limit: Option<f64>) -> MipOptions {
    MipOptions {
        time_limit,
        indicator_coupling: true,
        ..MipOptions::default()
    }
}

/// A JSON number, or `null` for one that is not finite.
fn number(v: f64) -> String {
    if v.is_finite() {
        format!("{v:?}")
    } else {
        "null".to_owned()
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
fn solution_json(flattened: &Flattened, solution: &MipSolution) -> String {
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
    let status = if flattened.relaxed.is_empty() || status != MipStatus::Optimal {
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
