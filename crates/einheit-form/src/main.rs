//! The `einheit-form` command line — flatten or solve an einheit_form model file and its data.
//!
//! ```text
//! einheit-form flatten <model.efm> <data.efd> [--mps <out.mps>]
//! einheit-form solve   <model.efm> <data.efd> [--time-limit <seconds>]
//! ```
//!
//! `flatten` prints the flat model's size and optionally writes it as MPS. `solve` runs
//! branch and bound on it and prints one JSON object: the status, the objective, and every
//! column's value by name.

use std::process::ExitCode;

use einheit_form::{Data, FlatModel, Model, flatten};
use einheit_mip::{MipOptions, MipStatus, solve_mip};

const USAGE: &str = "usage:
  einheit-form flatten <model.efm> <data.efd> [--mps <out.mps>]
  einheit-form solve   <model.efm> <data.efd> [--time-limit <seconds>]";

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

fn run(args: &[String]) -> Result<(), String> {
    let [command, model_path, data_path, rest @ ..] = args else {
        return Err(USAGE.to_owned());
    };
    let model = Model::decode(&read(model_path)?).map_err(|e| format!("{model_path}: {e}"))?;
    let data = Data::decode(&read(data_path)?).map_err(|e| format!("{data_path}: {e}"))?;
    let flat = flatten(&model, &data).map_err(|e| e.to_string())?;
    let name = stem(model_path);
    match (command.as_str(), rest) {
        ("flatten", []) => {
            summarize(&flat);
            Ok(())
        }
        ("flatten", [flag, out]) if flag == "--mps" => {
            summarize(&flat);
            let lp = flat.to_lp(&name).map_err(|e| e.to_string())?;
            std::fs::write(out, einheit_lp::mps::write_mps(&lp)).map_err(|e| format!("{out}: {e}"))
        }
        ("solve", rest) => {
            let mut opts = MipOptions::default();
            match rest {
                [] => {}
                [flag, seconds] if flag == "--time-limit" => {
                    let limit = seconds
                        .parse::<f64>()
                        .map_err(|_| format!("--time-limit takes seconds, got {seconds}"))?;
                    opts.time_limit = Some(limit);
                }
                _ => return Err(USAGE.to_owned()),
            }
            let lp = flat.to_lp(&name).map_err(|e| e.to_string())?;
            let solution = solve_mip(&lp, &opts);
            println!(
                "{}",
                solution_json(&flat, solution.status, solution.objective, &solution.x)
            );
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

/// `{"status": …, "objective": …, "x": {"name": value, …}}` — `null` for a missing number.
fn solution_json(flat: &FlatModel, status: MipStatus, objective: f64, x: &[f64]) -> String {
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
    format!(
        "{{\"status\": {}, \"objective\": {}, \"x\": {{{}}}}}",
        json_string(status.as_str()),
        number(objective),
        values.join(", ")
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
