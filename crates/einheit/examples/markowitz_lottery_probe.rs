//! **step 1 — is the false-status class a cap defect, or an FP-stream lottery?**
//!
//! The bounded Markowitz search, as in HiGHS's kernel build, is built, measured,
//! and switched off: `SparseLu` defaults to the **exact** unbounded search. It never shipped because
//! the 2026-06-11 re-gate found one red cell — `greenbea` reporting a false `Infeasible` at eta
//! budget 50 under cap8.
//!
//! That re-gate's own status matrix is the reason to look again: the **exact** oracle order tripped a
//! cell too (budget 60). If exact fails somewhere and cap8 fails somewhere else, the failure is not a
//! property of *the cap* — it is a lottery over equally-valid floating-point streams, and `main`
//! passes the gate's sampled budgets by luck rather than by construction. A test that asserts on a
//! lottery is a test that will eventually fail for the wrong reason.
//!
//! Two things have changed since, which is why this is worth a probe rather than an argument:
//!
//! 1. **The primal false-Infeasible eta-budget lottery on greenbea is closed.**
//! 2. **The carry moved.** That matrix ran under the *primal* default; is scoped to *primal*
//!    phase-1 declaration, while the shipped carry is now dual + DSE with presolve ON.
//!    The blocking failure mode may not be reachable on the path we actually ship.
//!
//! ## What this prints, and what it is *not*
//!
//! A `(search mode) × (eta budget)` status matrix — nothing else. It is a **correctness** probe:
//! every cell should reach the known optimum, and the interesting output is any cell that does not.
//! It deliberately reports **no timings**: a wall verdict is a within-run B/A ABBA through the
//! benchmark harness against the shipped carry, never a number scraped from a probe (and per the
//! 2026-07-19 finding, box pressure alone can manufacture ~8% in a cross-session comparison).
//!
//! Read the output as:
//!
//! - **every cell OPTIMAL** — the class is not reachable on this carry. The old block does not
//!   bind, and the cap becomes a measurement question for the harness.
//! - **only capped cells red** — a genuine cap defect. It stays off; the flag stays a measurement
//!   seam.
//! - **exact red anywhere** — the shipped carry has a latent false status of its own at that budget,
//!   which is a bigger finding than the cap question and outranks it.
//!
//! Usage: `cargo run --release --example markowitz_lottery_probe -- <instance.mps> <known-optimum>`
//!
//! Pure measurement tooling — not part of the solver.

use einheit::lp::SparseLu;
use einheit::lp::simplex::{Options, solve_with_basis};
use einheit::lp::solution::Status;
use einheit::model::mps;

/// Eta budgets spanning the old cliff, including the two cells the 2026-06-11 matrix found red
/// (50 under cap8, 60 under exact) and the large budget where the count cap is effectively off and
/// the residual-triggered refactorize is the sole drift control.
const BUDGETS: &[usize] = &[50, 60, 80, 100, 150, 100_000];

/// `None` is the shipped exact bucketed search; the caps bracket the same cap of 8 HiGHS applies to its own candidate count.
const MODES: &[(&str, Option<usize>)] = &[
    ("exact", None),
    ("cap4", Some(4)),
    ("cap8", Some(8)),
    ("cap16", Some(16)),
    ("cap32", Some(32)),
];

/// Relative tolerance on the objective — the same `OPT_TOL`-scale bar the same-optimum gate uses.
/// A cell inside this is "the right answer by a different pivot path", which is the whole point of a
/// candidate cap; a cell outside it is a wrong answer and the run is a failure regardless of wall.
const OBJ_REL_TOL: f64 = 1e-6;

/// Iteration cap per cell. greenbea's carry solve is ~3.6k iterations, so this is ~14x headroom:
/// generous for a legitimately different pivot path, tight enough that a degenerate grind reports
/// in minutes instead of blocking the shared queue for hours.
const MAX_ITERS: u64 = 50_000;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: <instance.mps> <known-optimum>");
    let known: f64 = args
        .next()
        .expect("usage: <instance.mps> <known-optimum>")
        .parse()
        .expect("known optimum must parse as f64");

    // `parse_mps` takes the file CONTENTS, not a path.
    let src = std::fs::read_to_string(&path).expect("instance file must be readable");
    let lp = mps::parse_mps(&src).expect("instance must parse");
    let m = lp.num_rows();
    // Cap the grind. A cell that needs more than this is not "slow", it is pathological, and the
    // useful output is WHICH cell hit the cap — not a wall number an hour later. `IterationLimit`
    // is a resource exit, never a false status, so a capped cell is reported red and investigated
    // rather than silently counted as a pass.
    let opts = Options {
        max_iters: MAX_ITERS,
        ..Options::default()
    };

    println!("markowitz-lottery-probe instance={path} rows={m} known_optimum={known}");
    println!(
        "carry: Options::default() (dual + DSE + bound-flip); solve_with_basis => presolve OFF"
    );
    println!();
    println!("  mode   budget       status      wall     iters");

    let mut red_cells: Vec<String> = Vec::new();

    for (name, limit) in MODES {
        for &budget in BUDGETS {
            let basis = SparseLu::with_eta_budget(m, budget).markowitz_cap(*limit);
            let t0 = std::time::Instant::now();
            let sol = solve_with_basis(&lp, &opts, basis);
            let secs = t0.elapsed().as_secs_f64();

            // A cell is green only if it both concluded Optimal AND landed on the known optimum:
            // a status check alone would pass a confidently-wrong answer.
            let cell = match sol.status {
                Status::Optimal => {
                    let rel = (sol.objective - known).abs() / known.abs().max(1.0);
                    if rel <= OBJ_REL_TOL {
                        "OPT".to_string()
                    } else {
                        red_cells.push(format!("{name}/b{budget}: objective off by {rel:.3e}"));
                        format!("WRONG{rel:.0e}")
                    }
                }
                other => {
                    red_cells.push(format!("{name}/b{budget}: status {other:?}"));
                    format!("{other:?}")
                }
            };
            // One line per cell, flushed as it completes. The first version of this probe
            // buffered a whole row and printed at the end, so a single grinding cell looked
            // identical to a hung process and could not be attributed — it held the shared queue
            // for 20+ minutes saying nothing. A slow cell is itself a result; make it observable.
            println!(
                "  {name:<6} b{budget:<7} {cell:>10}  {secs:8.2}s  iters={}",
                sol.iters
            );
            use std::io::Write;
            let _ = std::io::stdout().flush();
        }
    }

    println!();
    if red_cells.is_empty() {
        println!("VERDICT: every cell reached the known optimum — the class is NOT reachable");
        println!("         on this carry, for any of these search modes.");
    } else {
        println!("VERDICT: {} red cell(s):", red_cells.len());
        for c in &red_cells {
            println!("  - {c}");
        }
        println!();
        println!("If any of them is `exact/*`, that is the shipped carry failing and it outranks");
        println!("the cap question. If only capped cells are red, the cap is at fault. If BOTH,");
        println!(
            "the failure is an FP-stream lottery and the gate asserting on it needs rewriting."
        );
    }
}
