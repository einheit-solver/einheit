//! `einheit-mip` CLI: parse an MPS or CPLEX LP file, solve it as a MIP, print the pinned contract.
//!
//! The output contract is **binding** — QA's independent gate (`benchmarks/mip_gate.py`) parses
//! exactly this (do not change it without updating the gate in the same PR):
//!
//! ```text
//! status=optimal            # always: optimal|infeasible|unbounded|timelimit|nodelimit|
//!                           #         gaplimit|unknown
//! objective=-8.0            # always: best verified incumbent (model sense), NaN when none
//! stats.nodes=17            # --stats: B&B nodes solved (root + every reoptimize)
//! stats.wall_secs=0.004     # --stats
//! stats.gap=0               # --stats: relative remaining gap (0 on optimal)
//! stats.lp_iters=245        # --stats: total simplex iterations across node LPs
//! stats.dive_solves=0       # --stats: LP solves spent by the rounding dive (#1002; 0 = off/idle)
//! stats.dual_bound=-8.0     # --stats: proven global bound (model sense)
//! fp.obj_bits=13871086852301127680   # --stats: objective f64 bits, DECIMAL (LP-binary convention)
//! sol.x1=1                  # --solution: one line per variable, NAME-keyed, ORIGINAL-model space
//! ```
//!
//! Usage: `einheit-mip <instance.mps|instance.lp> [--time-limit SECS] [--node-limit N]
//! [--mip-gap FRAC] [--heur-fp] [--dive] [--stats] [--solution] [--presolve on|off|default]
//! [--output silent|familiar|fancy]`.
//!
//! - `--time-limit SECS` / `--node-limit N`: the benchmark guard rails; exceeding one exits with
//!   `status=timelimit` / `status=nodelimit` and the best verified incumbent so far — a resource
//!   cap, never a false claim.
//! - `--mip-gap FRAC` (#979): stop once the relative gap closes to `FRAC` (e.g. `0.02`), exiting
//!   with `status=gaplimit` + the honest `stats.gap` — the native equivalent of the field's gap
//!   parameters, and deliberately NOT `optimal` (that token stays reserved for the exact proof).
//!   Default `0` = solve to the exact proof.
//! - `--heur-fp` (#998): run the root feasibility pump when the root LP is fractional and no
//!   incumbent exists — the no-incumbent breaker (an early verified incumbent turns pruning on).
//!   Default off (lever-promotion protocol); a pump incumbent is verified on the original model
//!   like any other. `--stats` reports `stats.heur_incumbents` / `stats.fp_pumps`.
//! - `--dive` (#1002): enable the inline rounding-dive primal heuristic (default OFF — the carry
//!   is most-fractional B&B alone until the lever wins its gate). `stats.dive_solves` reports the
//!   LP solves it spent — the non-vacuity observable.
//! - `--output silent|familiar|fancy` (#1011): the human solve log, on **stderr** (stdout stays
//!   reserved for this machine contract in every mode). `silent` — the default and the bench
//!   mode — prints nothing and costs nothing (the reporter seam is monomorphized out). `familiar`
//!   is a HiGHS-flavored progress table; `fancy` is a live ANSI HUD (nps as the frame rate) for
//!   understanding, not production.
//! - `--presolve on|off|default`: accepted for forward-compatibility and **ignored** — v1 runs the
//!   whole search on the original model (the LP presolve is not MIP-sound; a MIP-safe presolve
//!   with postsolve is a later, measurement-pulled ingredient). The gate verifies against the
//!   original model regardless.
//!
//! The input format is chosen by extension, exactly like `einheit-lp`: `.lp` is read as CPLEX LP
//! format, anything else (incl. `.mps`) as MPS — both honor integrality markers (#926).

use einheit_mip::{
    Familiar, Fancy, MipOptions, MostFractional, Reporter, solve_mip, solve_mip_reported,
};
use std::process::ExitCode;

/// The `--output` mode (#1011): which [`Reporter`] the solve is monomorphized with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Output {
    Silent,
    Familiar,
    Fancy,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("einheit-mip: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mut path: Option<&str> = None;
    let mut opts = MipOptions::default();
    let mut stats = false;
    let mut solution = false;
    let mut output = Output::Silent;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--time-limit" => {
                let v = it.next().ok_or("--time-limit needs a value (seconds)")?;
                let secs: f64 = v.parse().map_err(|_| format!("bad --time-limit {v:?}"))?;
                if !secs.is_finite() || secs <= 0.0 {
                    return Err(format!("--time-limit must be positive, got {v}"));
                }
                opts.time_limit = Some(secs);
            }
            "--node-limit" => {
                let v = it.next().ok_or("--node-limit needs a value")?;
                let n: u64 = v.parse().map_err(|_| format!("bad --node-limit {v:?}"))?;
                opts.node_limit = Some(n);
            }
            "--mip-gap" => {
                let v = it
                    .next()
                    .ok_or("--mip-gap needs a value (relative fraction)")?;
                let g: f64 = v.parse().map_err(|_| format!("bad --mip-gap {v:?}"))?;
                if !(0.0..1.0).contains(&g) {
                    return Err(format!("--mip-gap must be in [0, 1), got {v}"));
                }
                opts.mip_gap = g;
            }
            "--heur-fp" => opts.heur_fp = true,
            "--dive" => opts.dive = true,
            "--output" => {
                let v = it
                    .next()
                    .ok_or("--output needs a value (silent|familiar|fancy)")?;
                output = match v.as_str() {
                    "silent" => Output::Silent,
                    "familiar" => Output::Familiar,
                    "fancy" => Output::Fancy,
                    _ => {
                        return Err(format!(
                            "bad --output {v:?} (expected silent|familiar|fancy)"
                        ));
                    }
                };
            }
            "--stats" => stats = true,
            "--solution" => solution = true,
            // Forward-compat no-op (see the module docs): the gate may forward a presolve toggle;
            // v1 has no MIP presolve, so every mode solves the original model.
            "--presolve" => {
                let v = it
                    .next()
                    .ok_or("--presolve needs a value (on|off|default)")?;
                if !matches!(v.as_str(), "on" | "off" | "default") {
                    return Err(format!("bad --presolve {v:?} (expected on|off|default)"));
                }
            }
            other if other.starts_with('-') => return Err(format!("unknown flag {other:?}")),
            other => {
                if path.replace(other).is_some() {
                    return Err("more than one instance path given".into());
                }
            }
        }
    }
    let path = path.ok_or(
        "usage: einheit-mip <instance.mps|instance.lp> [--time-limit SECS] [--node-limit N] \
         [--mip-gap FRAC] [--heur-fp] [--dive] [--stats] [--solution] \
         [--presolve on|off|default] [--output silent|familiar|fancy]",
    )?;

    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let lp = if path.ends_with(".lp") {
        einheit_lp::parse_lp(&text).map_err(|e| e.to_string())?
    } else {
        einheit_lp::mps::parse_mps(&text).map_err(|e| e.to_string())?
    };

    // Mode dispatch (#1011): each arm monomorphizes its own solve — `silent` IS the plain
    // `solve_mip` path (zero reporting cycles), the other two ride `solve_mip_reported` and get
    // their `on_done` called here (the driver never owns the reporter's end-of-life).
    let sol = match output {
        Output::Silent => solve_mip(&lp, &opts),
        Output::Familiar => {
            let mut rep = Familiar::new(&lp, path);
            let sol = solve_mip_reported(&lp, &opts, MostFractional, &mut rep);
            rep.on_done(&sol);
            sol
        }
        Output::Fancy => {
            let mut rep = Fancy::new();
            let sol = solve_mip_reported(&lp, &opts, MostFractional, &mut rep);
            rep.on_done(&sol);
            sol
        }
    };

    // The pinned contract, always: status + objective (the best VERIFIED incumbent, model sense).
    println!("status={}", sol.status.as_str());
    println!("objective={}", sol.objective);

    if stats {
        println!("stats.nodes={}", sol.nodes);
        println!("stats.wall_secs={}", sol.wall_secs);
        println!("stats.gap={}", sol.gap);
        println!("stats.lp_iters={}", sol.lp_iters);
        println!("stats.dive_solves={}", sol.dive_solves);
        println!("stats.dual_bound={}", sol.dual_bound);
        println!("stats.heur_incumbents={}", sol.heur_incumbents);
        println!("stats.fp_pumps={}", sol.fp_pumps);
        // Objective pinned to the BIT, printed DECIMAL — the one base-10 form shared with the LP
        // binary (`fp.obj_bits`); the gate decodes base-10 first and only refines when it agrees.
        println!("fp.obj_bits={}", sol.objective.to_bits());
    }

    if solution && !sol.x.is_empty() {
        for (name, v) in lp.col_names.iter().zip(&sol.x) {
            println!("sol.{name}={v}");
        }
    }
    Ok(())
}
