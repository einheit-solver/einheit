//! `einheit mip` — parse an MPS or CPLEX LP file, solve it as a MIP, print the pinned contract.
//!
//! The output contract is **binding** — QA's independent gate (the benchmark harness's MIP gate) parses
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
//! stats.lp_dse_recomputes=9 # --stats: DSE recomputes across the node stream (either kernel)
//! stats.lp_dse_batched_recomputes=9  # --stats: the #922 batched kernel's share (#964 routing)
//! stats.dive_solves=0       # --stats: LP solves spent by the rounding dive (#1002; 0 = off/idle)
//! stats.dual_bound=-8.0     # --stats: proven global bound (model sense)
//! fp.obj_bits=13871086852301127680   # --stats: objective f64 bits, DECIMAL (LP-binary convention)
//! sol.x1=1                  # --solution: one line per variable, NAME-keyed, ORIGINAL-model space
//! ```
//!
//! Usage: `einheit mip <instance.mps|instance.lp> [--time-limit SECS] [--node-limit N]
//! [--mip-gap FRAC] [--heur-fp] [--dive] [--brancher most-fractional|pseudocost]
//! [--dse-reopt-per-row-below M] [--stats] [--solution] [--presolve on|off|default]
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
//! - `--brancher most-fractional|pseudocost` (#1001): the branching rule. Default
//!   `pseudocost` (the carry since the #1024 ship-gate flip — a SCOPED 2%-gap-standing win,
//!   B/A wall SGM 0.8462 on the curated Sprint-10; NOT demonstrated at proven optimum):
//!   learns per-column per-side LP-bound degradations from every solved child and ranks
//!   candidates by the product rule (average-pseudocost init, no strong-branching warmup —
//!   reliability branching is #1052). `most-fractional` is the stateless baseline arm.
//! - `--dive` (#1002): enable the inline rounding-dive primal heuristic (default OFF — the carry
//!   is most-fractional B&B alone until the lever wins its gate). `stats.dive_solves` reports the
//!   LP solves it spent — the non-vacuity observable.
//! - `--dse-reopt-per-row-below M` (#964): route the DSE recompute of node **re-solves** to the
//!   per-row carry kernel when the model has fewer than `M` rows (the batched pass's fixed setup
//!   never amortizes on tiny warm solves). Default OFF — the shipped batched default stands
//!   everywhere until the MILP per-lever gate says otherwise. Non-vacuity reads off
//!   `stats.lp_dse_batched_recomputes` (pinned to the root solve's share when the bar fires).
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
//! The input format is chosen by extension, exactly like `einheit lp`: `.lp` is read as CPLEX LP
//! format, anything else (incl. `.mps`) as MPS — both honor integrality markers (#926). Those same
//! markers are what [auto-detection](super::detect) routes on, so `einheit <an integer model>`
//! lands here.

use einheit_mip::{
    Familiar, Fancy, MipOptions, MostFractional, Pseudocost, Reporter, solve_mip_reported,
    solve_mip_with,
};
use std::process::ExitCode;

use super::Preloaded;

/// The flags that consume the NEXT argument as their value — the MIP twin of [`super::lp::VALUE_FLAGS`],
/// read by [`super`]'s auto-mode instance-path scanner. Kept beside the parser that consumes them.
pub const VALUE_FLAGS: &[&str] = &[
    "--mps-format",
    "--time-limit",
    "--node-limit",
    "--mip-gap",
    "--brancher",
    "--dse-reopt-per-row-below",
    "--output",
    "--presolve",
];

/// The `--output` mode (#1011): which [`Reporter`] the solve is monomorphized with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Output {
    Silent,
    Familiar,
    Fancy,
}

/// Run `einheit mip` over `argv` (the arguments after the subcommand, or the whole command line
/// when the mode came from auto-detection). `preloaded` is the auto path's already-parsed model —
/// used only when it names the same path this parser resolved.
pub(crate) fn run(argv: &[String], preloaded: Preloaded<'_>) -> ExitCode {
    match solve(argv, preloaded) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("einheit mip: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn solve(args: &[String], preloaded: Preloaded<'_>) -> Result<(), String> {
    let mut path: Option<&str> = None;
    let mut opts = MipOptions::default();
    let mut stats = false;
    let mut solution = false;
    let mut pseudocost = true;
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
            // #964 narrow-reopt DSE routing: node re-solves below M rows take the per-row DSE
            // recompute kernel (default off — the shipped batched default stands everywhere).
            "--dse-reopt-per-row-below" => {
                let v = it
                    .next()
                    .ok_or("--dse-reopt-per-row-below needs a value (rows)")?;
                let m: usize = v
                    .parse()
                    .map_err(|_| format!("bad --dse-reopt-per-row-below {v:?}"))?;
                if m == 0 {
                    return Err("--dse-reopt-per-row-below must be positive".into());
                }
                opts.lp.dse_reopt_per_row_below = Some(m);
            }
            "--brancher" => {
                let v = it
                    .next()
                    .ok_or("--brancher needs a value (most-fractional|pseudocost)")?;
                pseudocost = match v.as_str() {
                    "most-fractional" => false,
                    "pseudocost" => true,
                    _ => {
                        return Err(format!(
                            "bad --brancher {v:?} (expected most-fractional|pseudocost)"
                        ));
                    }
                };
            }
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
            // Value-checked here for an immediate rejection; the format itself reaches the loader
            // below via `super::mps_format_from_args`, shared with the auto front-end (which must
            // read it before the subcommand is known).
            "--mps-format" => {
                let v = it
                    .next()
                    .ok_or("--mps-format needs a value (free|fixed|auto)")?;
                if !matches!(v.as_str(), "free" | "fixed" | "auto") {
                    return Err(format!("bad --mps-format {v:?} (expected free|fixed|auto)"));
                }
            }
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
        "usage: einheit mip <instance.mps|instance.lp> [--mps-format free|fixed|auto] [--time-limit SECS] [--node-limit N] \
         [--mip-gap FRAC] [--heur-fp] [--dive] [--brancher most-fractional|pseudocost] \
         [--dse-reopt-per-row-below M] [--stats] [--solution] [--presolve on|off|default] \
         [--output silent|familiar|fancy]",
    )?;

    // Reuse auto-detection's parse when it read this same instance; otherwise load it here through
    // the shared by-extension router.
    let lp = match preloaded {
        Some((detected, model)) if detected == path => model,
        _ => super::load_with(path, super::mps_format_from_args(args)?)?,
    };

    // Dispatch (#1001 × #1011): brancher AND reporter are both monomorphized in — six paths
    // through one helper. `silent` stays the zero-reporting path (`solve_mip_with`); the other
    // two ride `solve_mip_reported` and get their `on_done` here (the driver never owns the
    // reporter's end-of-life).
    fn dispatch<Br: einheit_mip::Brancher>(
        lp: &einheit_lp::Lp,
        opts: &MipOptions,
        brancher: Br,
        output: Output,
        path: &str,
    ) -> einheit_mip::MipSolution {
        match output {
            Output::Silent => solve_mip_with(lp, opts, brancher),
            Output::Familiar => {
                let mut rep = Familiar::new(lp, path);
                let sol = solve_mip_reported(lp, opts, brancher, &mut rep);
                rep.on_done(&sol);
                sol
            }
            Output::Fancy => {
                let mut rep = Fancy::new();
                let sol = solve_mip_reported(lp, opts, brancher, &mut rep);
                rep.on_done(&sol);
                sol
            }
        }
    }
    let sol = if pseudocost {
        dispatch(&lp, &opts, Pseudocost::default(), output, path)
    } else {
        dispatch(&lp, &opts, MostFractional, output, path)
    };

    // The pinned contract, always: status + objective (the best VERIFIED incumbent, model sense).
    println!("status={}", sol.status.as_str());
    println!("objective={}", sol.objective);

    if stats {
        println!("stats.nodes={}", sol.nodes);
        println!("stats.wall_secs={}", sol.wall_secs);
        println!("stats.gap={}", sol.gap);
        println!("stats.lp_iters={}", sol.lp_iters);
        // #964: the node-stream DSE recompute totals — the narrow-reopt routing bar's public
        // non-vacuity observables (batched pinned to the root share when the bar fires).
        println!("stats.lp_dse_recomputes={}", sol.lp_dse_recomputes);
        println!(
            "stats.lp_dse_batched_recomputes={}",
            sol.lp_dse_batched_recomputes
        );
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
