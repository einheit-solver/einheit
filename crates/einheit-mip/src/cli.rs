//! `einheit mip` — parse an MPS or CPLEX LP file, solve it as a MIP, print the pinned contract.
//!
//! The output contract is **binding** — QA's independent gate (the benchmark harness's MIP gate) parses
//! exactly this (do not change it without updating the gate in the same PR):
//!
//! ```text
//! status=optimal            # always: optimal|infeasible|unbounded|timelimit|nodelimit|
//!                           #         gaplimit|memlimit|unknown
//! objective=-8.0            # always: best verified incumbent (model sense), NaN when none
//! stats.nodes=17            # --stats: B&B nodes solved (root + every reoptimize)
//! stats.wall_secs=0.004     # --stats
//! stats.gap=0               # --stats: relative remaining gap (0 on optimal)
//! stats.lp_iters=245        # --stats: total simplex iterations across node LPs
//! stats.lp_dse_recomputes=9 # --stats: DSE recomputes across the node stream (either kernel)
//! stats.lp_dse_batched_recomputes=9 # --stats: the batched kernel's share (routing)
//! stats.dive_solves=0 # --stats: LP solves spent by the rounding dive (; 0 = off/idle)
//! stats.dual_bound=-8.0     # --stats: proven global bound (model sense)
//! stats.node_retries=0      # --stats: node LPs re-solved cold after a numerical failure
//! stats.unresolved_nodes=0  # --stats: nodes left unverifiable after a cold re-solve (no proof)
//! stats.sb_probes=0         # --stats: child LPs strong branching solved (0 unless reliability)
//! stats.sb_iters=0          # --stats: their simplex iterations (also in stats.lp_iters)
//! stats.pseudocost_table=fleet # --stats: fleet (one shared table) or racer (one per racer)
//! stats.sb_budget=off       # --stats: the strong-branching budget quotient, off without one
//! stats.sb_budget_skips=0   # --stats: unreliable candidates the budget left unevaluated
//! stats.sb_helped_probes=0  # --stats: root child LPs solved by racers waiting for work
//! stats.racers=1            # --stats: racers that ran
//! stats.donations=0         # --stats: open nodes one racer handed to another
//! stats.lp_refactorizes=9   # --stats: from-scratch factorizations across root, node and strong-branching LPs
//! stats.node_handle=on      # --stats: whether node LPs ran on the persistent handle
//! stats.propagation=on      # --stats: whether domain propagation ran
//! stats.prop_root_tightenings=0 # --stats: bounds root propagation tightened
//! stats.prop_tightenings=0  # --stats: bounds node propagation tightened, over all nodes
//! stats.prop_prunes=0       # --stats: nodes propagation pruned without an LP solve
//! stats.reduced_cost_fixing=off # --stats: whether reduced-cost fixing ran
//! stats.rcf_root_tightenings=0 # --stats: columns the root LP's reduced costs bound globally
//! stats.rcf_tightenings=0   # --stats: bounds node LPs' reduced costs tightened, over all nodes
//! stats.rcf_prunes=0        # --stats: nodes reduced-cost fixing closed
//! stats.rcf_refusals=0      # --stats: LP solutions whose duals could not bound their box
//! stats.heur_jobs=0         # --stats: points the heuristics queue ran
//! stats.restarts=0          # --stats: times the search restarted from its root
//! stats.restart_fixed=0     # --stats: integer columns the restarts' root fixings fixed
//! stats.root_lp_bound=-9.5  # --stats: root LP objective before any cut (NaN: root not optimal)
//! stats.root_cut_bound=-8.5 # --stats: root LP objective on the relaxation the tree solved
//! stats.root_cut_rounds=2   # --stats: root cut-loop rounds whose cuts were kept (0 = off)
//! stats.root_cuts=3         # --stats: cuts in the frozen pool (rows added to the model)
//! stats.root_cuts_gmi=1     # --stats: of those, GMI cuts (the rest are c-MIR)
//! stats.root_cuts_agg=0     # --stats: of those, c-MIR cuts over aggregated rows
//! stats.root_cuts_clique=0  # --stats: of those, clique cuts (--clique-cuts)
//! stats.root_cuts_zerohalf=0 # --stats: of those, zero-half cuts (--zero-half-cuts)
//! stats.clique_table=0/0/0/0/0 # --stats: the clique table's cliques/row cliques/extended/
//!                           #          dominated/largest clique (all 0 without --clique-cuts)
//! stats.clique_table_secs=0 # --stats: wall seconds building it took
//! stats.last_root_cut_bound=-8.5 # --stats: the last root's cut bound (after restarts, the
//!                           #          last restarted search's root; else the root's)
//! stats.last_root_cut_rounds=2 # --stats: its cut loop's kept rounds
//! stats.last_root_cuts_clique=0 # --stats: clique cuts in its pool
//! stats.last_root_cuts_zerohalf=0 # --stats: zero-half cuts in its pool
//! stats.last_clique_table=0/0/0/0/0/0/0 # --stats: its clique table's cliques/row cliques/
//!                           #          conflicts/equivalent literals/extended/dominated/largest
//! stats.cmir_f0_max=0.999   # --stats: the largest f0 a c-MIR cut may have (--cmir-f0-max)
//! stats.cut_aggregation_rules=nearest # --stats: the aggregation's rules (--cut-aggregation-rules)
//! stats.root_cut_nnz=2      # --stats: nonzeros of those cuts
//! stats.root_cut_secs=0.001 # --stats: wall seconds of the root cut loop
//! stats.root_cut_stop=tailoff # --stats: why the loop ended (nocut|tailoff|rounds|time|poolfull|
//!                           #          resolve), off when it did not run
//! stats.root_lp_secs=0.0002 # --stats: wall seconds of the root LP (the loop's effort unit)
//! stats.memory_limit_mib=7168 # --stats: the memory limit the search ran under (0 = none known)
//! stats.presolve=on         # --stats: whether the search ran on the presolved model
//! stats.presolve_rows=233>210 # --stats: rows before>after presolve (only with --presolve on)
//! stats.presolve_cols=2013>1980 # --stats: columns before>after presolve (only with --presolve on)
//! stats.postsolve_rejects=0 # --stats: candidates the original model rejected once postsolved
//! fp.obj_bits=13871086852301127680   # --stats: objective f64 bits, DECIMAL (LP-binary convention)
//! sol.x1=1                  # --solution: one line per variable, NAME-keyed, ORIGINAL-model space
//! ```
//!
//! Usage: `einheit-mip <instance.mps|instance.lp> [--time-limit SECS] [--node-limit N]
//! [--memory-limit MIB] [--mip-gap FRAC] [--heur-fp] [--dive] [--fix-propagate on|off] [--sub-mip on|off] [--sub-mip-rate fixed|adaptive] [--fixprop-flips N] [--fixprop-backtrack on|off] [--root-cuts [on|off]] [--cut-aggregation on|off] [--cut-aggregation-rules nearest|signed] [--clique-cuts on|off] [--zero-half-cuts on|off] [--cmir-f0-max F] [--node-handle on|off]
//! [--propagation on|off] [--reduced-cost-fixing on|off] [--restart on|off] [--restart-share F] [--heur-queue on|off] [--heur-time thread|idle]
//! [--brancher most-fractional|pseudocost|reliability] [--pseudocost-table racer|fleet]
//! [--sb-budget QUOT] [--sb-chain on|off] [--sb-parallel-root on|off] [--dse-reopt-per-row-below M] [--racers N|auto] [--stats] [--solution] [--presolve on|off|default] [--presolve-pairs on|off] [--parity on|off] [--probing on|off|race] [--probing-passes P] [--probing-side-passes S] [--probing-stall K] [--symmetry on|off]
//! [--output silent|familiar|fancy]`.
//!
//! - `--time-limit SECS` / `--node-limit N`: the benchmark guard rails; exceeding one exits with
//!   `status=timelimit` / `status=nodelimit` and the best verified incumbent so far — a resource
//!   cap, never a false claim.
//! - `--memory-limit MIB`: the resident memory the solve may use, in MiB. The search also stays
//!   within what the system allows — the address-space and data rlimits, the cgroup's
//!   `memory.max`, physical memory, each less an eighth in reserve — so the flag can lower the
//!   limit, never raise it; without it the system's limit applies alone. At 85 % of the limit new
//!   children stop storing a warm-start basis; at the limit the search exits with
//!   `status=memlimit` and the best verified incumbent so far instead of failing an allocation.
//!   `stats.memory_limit_mib` reports the limit it ran under.
//! - `--mip-gap FRAC`: stop once the relative gap closes to `FRAC` (e.g. `0.02`), exiting
//!   with `status=gaplimit` + the honest `stats.gap` — the native equivalent of the field's gap
//!   parameters, and deliberately NOT `optimal` (that token stays reserved for the exact proof).
//!   Default `0` = solve to the exact proof.
//! - `--heur-fp`: run the root feasibility pump when the root LP is fractional and no
//!   incumbent exists — the no-incumbent breaker (an early verified incumbent turns pruning on).
//!   Default off (lever-promotion protocol); a pump incumbent is verified on the original model
//!   like any other. `--stats` reports `stats.heur_incumbents` / `stats.fp_pumps`.
//! - `--brancher most-fractional|pseudocost|reliability`: the branching rule. Default
//!   `reliability` (ADR 0141, reliability branching is the default; MILP Tempo B/A 0.9563 at
//!   the 60 s cap): strong-branches the candidates whose pseudocosts are unreliable (Achterberg,
//!   Koch & Martin 2005); `stats.sb_probes` counts the child LPs it solved. `pseudocost` is the
//!   control: it learns per-column per-side LP-bound degradations from every solved child and
//!   ranks candidates by the product rule, with no strong branching. `most-fractional` is the
//!   stateless baseline arm.
//! - `--pseudocost-table racer|fleet`: where the pseudocost and reliability rules keep their
//!   statistics. `fleet` (the default, ADR 0145, the CLI shares one pseudocost table across the
//!   racers) gives the search one table that every racer reads and writes, so one racer's
//!   observations and strong branching are every racer's. `racer` gives each racer its own table
//!   (`stats.pseudocost_table` reports which). With one racer the two walk the same tree.
//! - `--sb-parallel-root on|off`: at the root, reliability posts its child LPs to the racers
//!   waiting for the root's first nodes, which solve them on their own handles while it reads the
//!   outcomes in order; the decision is the one it takes alone. Default off;
//!   `stats.sb_helped_probes` counts the child LPs they solved.
//! - `--sb-budget QUOT`: with `--brancher reliability`, bound strong branching below the root to
//!   `QUOT` simplex iterations per iteration of the racer's other LPs, the root's included. Once
//!   the budget is spent, unreliable candidates keep their pseudocost scores until the racer's LP
//!   work earns more. Default off (no bound). `stats.sb_budget` reports the quotient and
//!   `stats.sb_budget_skips` the candidates it left unevaluated.
//! - `--sb-chain on|off`: with `--brancher reliability`, start each strong-branching probe from
//!   the previous probe's final basis of the same node instead of the node's own, which skips
//!   the restore's refactorization. Default `off` until the MILP gate decides.
//! - `--dive`: enable the inline rounding-dive primal heuristic (default OFF — the carry
//!   is most-fractional B&B alone until the lever wins its gate). `stats.dive_solves` reports the
//!   LP solves it spent — the non-vacuity observable.
//! - `--fix-propagate on|off`: at the root, when the LP point is fractional and no incumbent
//!   exists, fix every integer column in turn (most-integral first) and propagate the rows after
//!   each fixing, flipping a fixing propagation proves impossible, then solve one LP over the
//!   continuous columns ([`crate::fixprop`]); when that finds no point, walk again with the most
//!   locked columns first, each fixed the way fewer rows forbid. Default `on` (ADR 0138,
//!   fix-and-propagate runs by default). `stats.fixprop_*` report it.
//! - `--sub-mip on|off`: after the root heuristics, solve a sub-MIP under a node and time budget
//!   over a neighbourhood of the root LP point ([`crate::submip`]): RINS around their incumbent
//!   (Danna, Rothberg & Le Pape 2005), RENS when there is none (Berthold 2014). Default `off`.
//!   `stats.sub_mip_*` report it.
//! - `--sub-mip-rate fixed|adaptive`: how much of the model a sub-MIP's neighbourhood fixes.
//!   `fixed` fixes at most the same share every time; `adaptive` lowers the share after a
//!   neighbourhood that holds no point, and drops RENS's rounding box, and raises it after one
//!   whose budget ran out without a point ([`crate::submip::FixingRate`], after Hendel 2022's
//!   adaptive large neighbourhood search). It matters on the heuristics queue, which runs
//!   many. Default `fixed`. `stats.sub_mip_runs`, `stats.sub_mip_empty`, `stats.sub_mip_found` and
//!   `stats.sub_mip_rate` report it.
//! - `--fixprop-backtrack on|off`: a fix-and-propagate walk whose column contradicts at both
//!   values backtracks to the latest fixing with a value untried, instead of ending. Default
//!   `on` with presolve (ADR 0142, presolve runs by default with fix-and-propagate
//!   backtracking); `stats.fixprop_backtracks` counts them.
//! - `--fixprop-flips N`: each fix-and-propagate walk's budget of undone contradictions, retries
//!   and backtracks together (default 64, provisional).
//! - `--root-cuts [on|off]`: run the root separation loop before branching — single-row c-MIR
//!   cuts (Marchand & Wolsey 2001) from the original rows and Gomory mixed-integer cuts (Gomory
//!   1960) from the optimal tableau, re-solved warm round by round — and solve the tree on the
//!   original model plus the cuts it kept. Default `on` (ADR 0143, the root cut loop runs by
//!   default); the bare flag means `on`. Every cut is derived in exact arithmetic and valid for
//!   every integer-feasible point; incumbents are still verified on the original model.
//!   `stats.root_cut_*` report it.
//! - `--root-cut-rounds N`, `--root-cut-tailoff F`, `--root-cut-pool-share S`,
//!   `--root-cut-effort LPS`, `--root-cut-floor SECS`, `--root-cut-time-share F`: the root cut
//!   loop's stop rules — its round cap, its tail-off, the pool's nonzero budget as a share of the
//!   model's (`inf` lifts it), and its wall budget as root-LP solve times, a floor in seconds and
//!   a share of the time limit. The defaults were fitted together (ADR 0144, the root cut loop
//!   ends on its tail-off): a tail-off of 1e-3 ends the loop, and the round, pool and wall
//!   budgets (100 rounds, no pool budget, 1000 root-LP times with a 10 s floor, the whole time
//!   limit) are safety bounds.
//! - `--root-cut-per-round N`: the most cuts one round of the root cut loop adds, over every
//!   family together. Default `50`, provisional and not fitted.
//! - `--cut-aggregation on|off`: with `--root-cuts`, also separate c-MIR cuts from aggregations
//!   of the original rows, continuous variables complemented at their variable bounds where those
//!   are nearer (Marchand & Wolsey 2001). Default `on` (ADR 0143); `stats.root_cuts_agg` counts
//!   them.
//! - `--cut-aggregation-rules nearest|signed`: how that aggregation complements and eliminates
//!   continuous variables. `nearest` (default) lets a variable bound win every tie with a simple
//!   bound and eliminates only the farthest variable complemented at a simple bound; `signed`
//!   breaks a tie toward the side that keeps the variable's coefficient nonnegative and
//!   eliminates any variable off all its bounds, the farthest with another row first.
//!   `stats.cut_aggregation_rules` reports it.
//! - `--clique-cuts on|off`: with `--root-cuts`, build the model's clique table — cliques of
//!   binary literals from its set-packing, set-partitioning, two-literal and implication rows,
//!   merged into larger ones (Achterberg, Bixby, Gu, Rothberg & Weninger 2020), and with
//!   `--probing on` the pairs of literals probing proves conflicting — and separate clique cuts
//!   over it. Default `off`; `stats.root_cuts_clique` counts the cuts and
//!   `stats.clique_table` describes the table.
//! - `--zero-half-cuts on|off`: with `--root-cuts`, also separate zero-half cuts from
//!   combinations of the relaxation's rows (Caprara & Fischetti 1996; separated as Koster,
//!   Zymolka & Kutschka 2009). Default `off`; `stats.root_cuts_zerohalf` counts them.
//! - `--cmir-f0-max F`: with `--root-cuts`, the largest `f0` (the fractional part of the scaled
//!   right-hand side) a c-MIR cut may have, in `(0.5, 1)`. Default `0.999` (ADR 0143); GMI keeps
//!   its own window.
//! - `--node-handle on|off`: solve each racer's node LPs on one persistent warm-start handle
//!   (ADR 0079 (the persistent warm-start handle moves its parts through the solver, and keys the
//!   fast path on the basis statement)) — a plunged child re-solves on its parent's
//!   factorization instead of a rebuilt, cold-factorized one. Default `on` (ADR 0140, the MILP
//!   ladder's Tempo gate); `off` is the control. `stats.lp_refactorizes` shows what it saves.
//! - `--propagation on|off`: domain propagation — tighten the model's bounds from its rows before
//!   the root LP, and each node's box from the rows of its branching column before the node's LP;
//!   a node whose box a row proves empty is pruned without an LP solve. Default `on` (ADR 0137,
//!   domain propagation runs by default); `stats.prop_*` report it.
//! - `--reduced-cost-fixing on|off`: once an incumbent exists, bound columns by LP reduced costs
//!   — globally from the root LP's, re-derived at every better incumbent, and for each node's
//!   subtree from its own LP's. Default `on` (ADR 0151, reduced-cost fixing runs by default);
//!   `stats.rcf_*` report it.
//! - `--restart on|off`: after the root's cut loop and heuristics, with an incumbent, fix columns
//!   from the root LP's reduced costs and the rows; when the fixings fix at least the restart
//!   share of the free integer columns, start the search over on that model presolved again,
//!   keeping the incumbent and the root's cuts, at most eight times. Default `off` until the MILP
//!   gate decides; `stats.restarts` and `stats.restart_fixed` report it.
//! - `--heur-queue on|off`: costly heuristics stop blocking the race. Inline heuristics
//!   (fix-and-propagate) still run on the lead after the root's cut loop; the deferred ones (the
//!   pump, the dive, the sub-MIP) move to a worker on one racer's thread, which runs them from the
//!   root's point and runs the sub-MIP from each node point the racers promote while the queue is
//!   empty. Default `off` until the MILP gate decides; `stats.heur_jobs` counts the points the
//!   worker took.
//! - `--heur-time thread|idle`: with `--heur-queue on`, where the queue's work gets its time.
//!   `thread` (the default) gives the worker one racer's thread; `idle` keeps every racer
//!   searching, and a racer that waits for a node no other racer can spare runs the queued point
//!   instead, one point at a time (the root's point always).
//! - `--restart-share F`: with `--restart on`, the share of the root's free integer columns the
//!   fixings must fix, in `(0, 1]`. Default `0.2`, provisional until its forge fit.
//! - `--dse-reopt-per-row-below M`: route the DSE recompute of node **re-solves** to the
//!   per-row carry kernel when the model has fewer than `M` rows (the batched pass's fixed setup
//!   never amortizes on tiny warm solves). Default OFF — the shipped batched default stands
//!   everywhere until the MILP per-lever gate says otherwise. Non-vacuity reads off
//!   `stats.lp_dse_batched_recomputes` (pinned to the root solve's share when the bar fires).
//! - `--racers N|auto`: race `N` searchers on `N` threads over one tree (default `auto`); `auto`
//!   is one racer per physical core the process may run on (its CPU affinity, SMT siblings
//!   counted once), and `1` is the deterministic single racer. Racers share the incumbent, and
//!   a racer that runs out of nodes takes one another racer donates. With `N > 1` the search
//!   path and which optimal point is printed vary between runs; the status and the optimal
//!   value do not. `stats.racers` / `stats.donations` report what ran.
//! - `--output silent|familiar|fancy`: the human solve log, on **stderr** (stdout stays
//!   reserved for this machine contract in every mode). `silent` — the default and the bench
//!   mode — prints nothing and costs nothing (the reporter seam is monomorphized out). `familiar`
//!   is a HiGHS-flavored progress table; `fancy` is a live ANSI HUD (nps as the frame rate) for
//!   understanding, not production.
//! - `--presolve on|off|default`: `on` runs the whole search on the model einheit-lp's presolve
//!   reduces in its MIP mode, which keeps the integer solutions ([`MipOptions::presolve`]). Every
//!   incumbent is postsolved and verified on the original model, and `sol.*` stays in original
//!   space. `off` searches the original model; `default` is `on` (ADR 0142, presolve runs by
//!   default with fix-and-propagate backtracking). `stats.presolve_rows` / `stats.presolve_cols` report the reduction and
//!   `stats.postsolve_rejects` the candidates the original model rejected.
//! - `--presolve-pairs on|off`: with `--presolve on`, also run the presolve's pairwise
//!   dominated-column rule ([`MipOptions::presolve_dominated_pairs`]). Default `off`.
//! - `--parity on|off`: before the search, prove the model infeasible when its equations
//!   contradict each other modulo 2 ([`crate::parity`]): an equation whose columns, coefficients
//!   and side are all integer implies a congruence over GF(2), and Gaussian elimination on those
//!   finds `0 ≡ 1` or proves nothing. Default `on`; `off` skips it. `stats.parity`
//!   reports `off`, `none`, `consistent`, `budget` or `infeasible`, and `stats.parity_rows`,
//!   `stats.parity_cols` and `stats.parity_rank` the system it built.
//! - `--probing on|off|race`: `on` probes every binary before the search ([`crate::probing`]):
//!   fix it to 0 and to 1 in turn, propagate the rows from each, fix a binary whose one side is
//!   impossible, and keep the union of both sides' bounds on every other column. The search starts
//!   from those bounds; incumbents are verified on the model as given. `stats.probing_probed`,
//!   `stats.probing_fixed`, `stats.probing_tightened`, `stats.probing_budget_spent` and
//!   `stats.probing_secs` (its wall time) report it.
//!   `race` probes every binary on a racer of its own while the lead solves the root, instead of
//!   before the search: the lead restarts on what it finds when it fixes enough columns, makes it
//!   global otherwise, and ends the search when it proves the model infeasible. Probing stops
//!   when the search ends first (`stats.probing_stopped`). Default `race` (ADR 0150, probing
//!   races the root by default); `off` turns probing off.
//! - `--probing-passes P`, `--probing-side-passes S`, `--probing-stall K`: probing's work budget —
//!   the passes over the model's nonzeros all probes and one side may spend, and the probes in a
//!   row that may find nothing before it stops (`0`, the default, never stops on that). The
//!   defaults are provisional; the flags exist to fit them. `stats.probing_stalled` reports a
//!   stall stop.
//! - `--symmetry on|off`: before the search, find the model's symmetries and add Schreier–Sims
//!   cuts ([`crate::symmetry`]; Liberti & Ostrowski 2014, Salvagnin 2018), fixing to 0 a member a
//!   row forbids at 1 together with its leader. The optimum value does not change; which optimal
//!   point is returned may. Default `off` until the MILP gate decides. `stats.symmetry_*` report
//!   the generators found, the columns they move, the leaders, cuts and fixings, and the seconds
//!   spent.
//!
//! The input format is chosen by extension, exactly like `einheit lp`: `.lp` is read as CPLEX LP
//! format, anything else (incl. `.mps`) as MPS — both honor integrality markers. Those same
//! markers are what select the MIP engine, so an integer model belongs here rather than with the
//! `einheit` binary, which solves the continuous relaxation only.

use crate::cuts::AggregationRules;
use crate::{
    Familiar, Fancy, HeurTime, MipOptions, MostFractional, Pseudocost, Reliability, Reporter,
    solve_mip_reported, solve_mip_with,
};
use std::process::ExitCode;

use einheit_lp::model::Lp;
use einheit_lp::{lp_format, mps};

/// A model the caller already parsed, named by the path it came from.
///
/// The umbrella binary used to hand one over after auto-detecting the mode; nothing does now, so
/// every caller passes `None`. The parameter stays because the solve path is otherwise identical
/// and a second copy of it, differing only in this, would be the thing that drifts.
pub type Preloaded<'a> = Option<(&'a str, Lp)>;

/// Read a model, choosing the reader by extension: `.lp` is CPLEX LP format, anything else is MPS.
///
/// A local copy rather than a shared one. This crate deliberately does not depend on the umbrella
/// — that dependency is what kept `einheit` unpublishable — and the alternative, a third crate
/// holding six lines of file-reading, buys nothing.
fn load_with(path: &str, format: mps::MpsFormat) -> Result<Lp, String> {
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
fn mps_format_from_args(args: &[String]) -> Result<mps::MpsFormat, String> {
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
    Ok(mps::MpsFormat::Auto)
}

/// The one usage line, printed for `-h` and cited when no instance path was given.
///
/// The MILP benchmark harness probes a candidate binary by running it with no arguments and
/// matching this text, so it is a CONTRACT rather than decoration: it must keep naming the
/// binary, `--time-limit` and `--mip-gap`. Change it and the harness's probe changes with it.
pub const USAGE: &str = "usage: einheit-mip <instance.mps|instance.lp> [--mps-format free|fixed|auto] \
[--time-limit SECS] [--node-limit N] [--memory-limit MIB] [--mip-gap FRAC] [--heur-fp] [--dive] [--fix-propagate on|off] [--sub-mip on|off] [--sub-mip-rate fixed|adaptive] [--fixprop-flips N] [--fixprop-backtrack on|off] \
[--root-cuts [on|off]] [--root-cut-rounds N] [--root-cut-per-round N] [--root-cut-tailoff F] [--root-cut-pool-share S] \
[--root-cut-effort LPS] [--root-cut-floor SECS] [--root-cut-time-share F] \
[--cut-aggregation on|off] [--cut-aggregation-rules nearest|signed] [--clique-cuts on|off] [--zero-half-cuts on|off] [--cmir-f0-max F] [--node-handle on|off] [--propagation on|off] [--reduced-cost-fixing on|off] [--restart on|off] [--restart-share F] [--heur-queue on|off] [--heur-time thread|idle] \
[--brancher most-fractional|pseudocost|reliability] [--pseudocost-table racer|fleet] [--sb-budget QUOT] [--sb-chain on|off] [--sb-parallel-root on|off] [--dse-reopt-per-row-below M] [--racers N|auto] [--stats] [--solution] \
[--presolve on|off|default] [--presolve-pairs on|off] [--parity on|off] [--probing on|off|race] [--probing-passes P] [--probing-side-passes S] [--probing-stall K] [--symmetry on|off] [--output silent|familiar|fancy]";

/// The flags that consume the NEXT argument as their value. Kept beside the parser that consumes
/// them, so a new option cannot be added in one place and forgotten in the other.
pub const VALUE_FLAGS: &[&str] = &[
    "--mps-format",
    "--time-limit",
    "--node-limit",
    "--memory-limit",
    "--racers",
    "--mip-gap",
    "--brancher",
    "--pseudocost-table",
    "--sb-budget",
    "--root-cut-rounds",
    "--root-cut-per-round",
    "--root-cut-tailoff",
    "--root-cut-pool-share",
    "--root-cut-effort",
    "--root-cut-floor",
    "--root-cut-time-share",
    "--sb-chain",
    "--sb-parallel-root",
    "--dse-reopt-per-row-below",
    "--cut-aggregation",
    "--cut-aggregation-rules",
    "--clique-cuts",
    "--zero-half-cuts",
    "--cmir-f0-max",
    "--node-handle",
    "--propagation",
    "--reduced-cost-fixing",
    "--restart",
    "--restart-share",
    "--heur-queue",
    "--heur-time",
    "--output",
    "--fix-propagate",
    "--sub-mip",
    "--sub-mip-rate",
    "--fixprop-flips",
    "--fixprop-backtrack",
    "--presolve",
    "--presolve-pairs",
    "--parity",
    "--probing",
    "--probing-passes",
    "--probing-side-passes",
    "--probing-stall",
    "--symmetry",
];

/// The `--brancher` rule: which [`crate::Brancher`] the solve is monomorphized with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    MostFractional,
    Pseudocost,
    Reliability,
}

/// The `--output` mode: which [`Reporter`] the solve is monomorphized with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Output {
    Silent,
    Familiar,
    Fancy,
}

/// Run `einheit mip` over `argv` (the arguments after the subcommand, or the whole command line
/// when the mode came from auto-detection). `preloaded` is the auto path's already-parsed model —
/// used only when it names the same path this parser resolved.
pub fn run(argv: &[String], preloaded: Preloaded<'_>) -> ExitCode {
    match solve(argv, preloaded) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("einheit-mip: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn solve(args: &[String], preloaded: Preloaded<'_>) -> Result<(), String> {
    let mut path: Option<&str> = None;
    let mut opts = MipOptions::default();
    let mut stats = false;
    let mut solution = false;
    let mut rule = Rule::Reliability;
    let mut fleet = true;
    let mut sb_budget: Option<f64> = None;
    let mut sb_chain = false;
    let mut output = Output::Silent;

    let mut it = args.iter().peekable();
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
            "--memory-limit" => {
                let v = it.next().ok_or("--memory-limit needs a value (MiB)")?;
                let mib: u64 = v
                    .parse()
                    .map_err(|_| format!("bad --memory-limit {v:?} (expected MiB)"))?;
                if mib == 0 {
                    return Err("--memory-limit must be at least 1 MiB".into());
                }
                opts.memory_limit = Some(mib.saturating_mul(1 << 20));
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
            "--racers" => {
                let v = it.next().ok_or("--racers needs a value (N or auto)")?;
                opts.racers = if v == "auto" {
                    crate::physical_cores()
                } else {
                    let n: usize = v
                        .parse()
                        .map_err(|_| format!("bad --racers {v:?} (expected N or auto)"))?;
                    if n == 0 {
                        return Err("--racers must be at least 1".into());
                    }
                    n
                };
            }
            "--heur-fp" => opts.heur_fp = true,
            "--dive" => opts.dive = true,
            "--fixprop-backtrack" => {
                let v = it
                    .next()
                    .ok_or("--fixprop-backtrack needs a value (on|off)")?;
                opts.fixprop_backtrack = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --fixprop-backtrack {v:?} (expected on|off)")),
                };
            }
            "--fixprop-flips" => {
                let v = it.next().ok_or("--fixprop-flips needs a count")?;
                opts.fixprop_flips = v
                    .parse::<usize>()
                    .map_err(|_| format!("bad --fixprop-flips {v:?}"))?;
            }
            "--fix-propagate" => {
                let v = it.next().ok_or("--fix-propagate needs a value (on|off)")?;
                opts.fix_propagate = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --fix-propagate {v:?} (expected on|off)")),
                };
            }
            "--sub-mip" => {
                let v = it.next().ok_or("--sub-mip needs a value (on|off)")?;
                opts.sub_mip = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --sub-mip {v:?} (expected on|off)")),
                };
            }
            "--sub-mip-rate" => {
                let v = it
                    .next()
                    .ok_or("--sub-mip-rate needs a value (fixed|adaptive)")?;
                opts.sub_mip_adaptive = match v.as_str() {
                    "fixed" => false,
                    "adaptive" => true,
                    _ => {
                        return Err(format!(
                            "bad --sub-mip-rate {v:?} (expected fixed|adaptive)"
                        ));
                    }
                };
            }
            "--root-cuts" => {
                // `on|off` is optional: the bare flag predates the default and still means on.
                opts.root_cuts = match it.peek().map(|v| v.as_str()) {
                    Some("off") => {
                        it.next();
                        false
                    }
                    Some("on") => {
                        it.next();
                        true
                    }
                    _ => true,
                };
            }
            "--root-cut-per-round" => {
                let v = it.next().ok_or("--root-cut-per-round needs a count")?;
                let k: usize = v
                    .parse()
                    .map_err(|_| format!("bad --root-cut-per-round {v:?}"))?;
                if k == 0 {
                    return Err("--root-cut-per-round must be at least 1".into());
                }
                opts.root_cut_per_round = k;
            }
            "--root-cut-rounds" => {
                let v = it.next().ok_or("--root-cut-rounds needs a count")?;
                opts.root_cut_stops.max_rounds = v
                    .parse()
                    .map_err(|_| format!("bad --root-cut-rounds {v:?}"))?;
            }
            flag @ ("--root-cut-tailoff"
            | "--root-cut-pool-share"
            | "--root-cut-effort"
            | "--root-cut-floor"
            | "--root-cut-time-share") => {
                let v = it.next().ok_or(format!("{flag} needs a number"))?;
                let x: f64 = v.parse().map_err(|_| format!("bad {flag} {v:?}"))?;
                if x.is_nan() || x < 0.0 || (x.is_infinite() && flag != "--root-cut-pool-share") {
                    return Err(format!("{flag} must be a number >= 0, got {v}"));
                }
                let s = &mut opts.root_cut_stops;
                match flag {
                    "--root-cut-tailoff" => s.tailoff = x,
                    "--root-cut-pool-share" => s.pool_nnz_share = x,
                    "--root-cut-effort" => s.effort_lps = x,
                    "--root-cut-floor" => s.effort_floor_secs = x,
                    _ => s.time_share = x,
                }
            }
            "--cut-aggregation" => {
                let v = it
                    .next()
                    .ok_or("--cut-aggregation needs a value (on|off)")?;
                opts.cut_aggregation = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --cut-aggregation {v:?} (expected on|off)")),
                };
            }
            "--cut-aggregation-rules" => {
                let v = it
                    .next()
                    .ok_or("--cut-aggregation-rules needs a value (nearest|signed)")?;
                opts.cut_aggregation_rules = match v.as_str() {
                    "nearest" => AggregationRules::Nearest,
                    "signed" => AggregationRules::Signed,
                    _ => {
                        return Err(format!(
                            "bad --cut-aggregation-rules {v:?} (expected nearest|signed)"
                        ));
                    }
                };
            }
            flag @ ("--clique-cuts" | "--zero-half-cuts") => {
                let v = it.next().ok_or(format!("{flag} needs a value (on|off)"))?;
                let on = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad {flag} {v:?} (expected on|off)")),
                };
                if flag == "--clique-cuts" {
                    opts.clique_cuts = on;
                } else {
                    opts.zero_half_cuts = on;
                }
            }
            "--cmir-f0-max" => {
                let v = it.next().ok_or("--cmir-f0-max needs a value in (0.5, 1)")?;
                let f: f64 = v.parse().map_err(|_| format!("bad --cmir-f0-max {v:?}"))?;
                if !(f > 0.5 && f < 1.0) {
                    return Err(format!("--cmir-f0-max must be in (0.5, 1), got {v}"));
                }
                opts.cmir_f0_max = f;
            }
            "--node-handle" => {
                let v = it.next().ok_or("--node-handle needs a value (on|off)")?;
                opts.node_handle = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --node-handle {v:?} (expected on|off)")),
                };
            }
            "--propagation" => {
                let v = it.next().ok_or("--propagation needs a value (on|off)")?;
                opts.propagation = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --propagation {v:?} (expected on|off)")),
                };
            }
            "--reduced-cost-fixing" => {
                let v = it
                    .next()
                    .ok_or("--reduced-cost-fixing needs a value (on|off)")?;
                opts.reduced_cost_fixing = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --reduced-cost-fixing {v:?} (expected on|off)")),
                };
            }
            "--heur-queue" => {
                let v = it.next().ok_or("--heur-queue needs a value (on|off)")?;
                opts.heur_queue = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --heur-queue {v:?} (expected on|off)")),
                };
            }
            "--heur-time" => {
                let v = it.next().ok_or("--heur-time needs a value (thread|idle)")?;
                opts.heur_time = match v.as_str() {
                    "thread" => HeurTime::Thread,
                    "idle" => HeurTime::Idle,
                    _ => return Err(format!("bad --heur-time {v:?} (expected thread|idle)")),
                };
            }
            "--restart" => {
                let v = it.next().ok_or("--restart needs a value (on|off)")?;
                opts.restart = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --restart {v:?} (expected on|off)")),
                };
            }
            "--restart-share" => {
                let v = it.next().ok_or("--restart-share needs a value in (0, 1]")?;
                let f: f64 = v
                    .parse()
                    .map_err(|_| format!("bad --restart-share {v:?}"))?;
                if !(f > 0.0 && f <= 1.0) {
                    return Err(format!("--restart-share must be in (0, 1], got {v}"));
                }
                opts.restart_share = f;
            }
            // narrow-reopt DSE routing: node re-solves below M rows take the per-row DSE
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
                    .ok_or("--brancher needs a value (most-fractional|pseudocost|reliability)")?;
                rule = match v.as_str() {
                    "most-fractional" => Rule::MostFractional,
                    "pseudocost" => Rule::Pseudocost,
                    "reliability" => Rule::Reliability,
                    _ => {
                        return Err(format!(
                            "bad --brancher {v:?} (expected most-fractional|pseudocost|reliability)"
                        ));
                    }
                };
            }
            "--pseudocost-table" => {
                let v = it
                    .next()
                    .ok_or("--pseudocost-table needs a value (racer|fleet)")?;
                fleet = match v.as_str() {
                    "racer" => false,
                    "fleet" => true,
                    _ => {
                        return Err(format!(
                            "bad --pseudocost-table {v:?} (expected racer|fleet)"
                        ));
                    }
                };
            }
            "--sb-parallel-root" => {
                let v = it
                    .next()
                    .ok_or("--sb-parallel-root needs a value (on|off)")?;
                opts.sb_parallel_root = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --sb-parallel-root {v:?} (expected on|off)")),
                };
            }
            "--sb-chain" => {
                let v = it.next().ok_or("--sb-chain needs a value (on|off)")?;
                sb_chain = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --sb-chain {v:?} (expected on|off)")),
                };
            }
            "--sb-budget" => {
                let v = it.next().ok_or("--sb-budget needs a value (a quotient)")?;
                let q: f64 = v.parse().map_err(|_| format!("bad --sb-budget {v:?}"))?;
                if !q.is_finite() || q < 0.0 {
                    return Err(format!("--sb-budget must be finite and >= 0, got {v}"));
                }
                sb_budget = Some(q);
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
            // below via `mps_format_from_args` (which must
            // read it before the subcommand is known).
            "--mps-format" => {
                let v = it
                    .next()
                    .ok_or("--mps-format needs a value (free|fixed|auto)")?;
                if !matches!(v.as_str(), "free" | "fixed" | "auto") {
                    return Err(format!("bad --mps-format {v:?} (expected free|fixed|auto)"));
                }
            }
            "--probing-passes" | "--probing-side-passes" => {
                let flag = a.as_str();
                let v = it.next().ok_or(format!("{flag} needs a number"))?;
                let x: f64 = v.parse().map_err(|_| format!("bad {flag} {v:?}"))?;
                if !(x.is_finite() && x > 0.0) {
                    return Err(format!("{flag} must be a number > 0, got {v}"));
                }
                if flag == "--probing-passes" {
                    opts.probing_budget.total_passes = x;
                } else {
                    opts.probing_budget.side_passes = x;
                }
            }
            "--probing-stall" => {
                let v = it
                    .next()
                    .ok_or("--probing-stall needs a count (0 turns it off)")?;
                let k: usize = v
                    .parse()
                    .map_err(|_| format!("bad --probing-stall {v:?}"))?;
                opts.probing_budget.stall = (k > 0).then_some(k);
            }
            "--probing" => {
                let v = it.next().ok_or("--probing needs a value (on|off|race)")?;
                (opts.probing, opts.probing_race) = match v.as_str() {
                    "on" => (true, false),
                    "off" => (false, false),
                    "race" => (false, true),
                    _ => return Err(format!("bad --probing {v:?} (expected on|off|race)")),
                };
            }
            "--symmetry" => {
                let v = it.next().ok_or("--symmetry needs a value (on|off)")?;
                opts.symmetry = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --symmetry {v:?} (expected on|off)")),
                };
            }
            "--parity" => {
                let v = it.next().ok_or("--parity needs a value (on|off)")?;
                opts.parity = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --parity {v:?} (expected on|off)")),
                };
            }
            "--presolve-pairs" => {
                let v = it.next().ok_or("--presolve-pairs needs a value (on|off)")?;
                opts.presolve_dominated_pairs = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("bad --presolve-pairs {v:?} (expected on|off)")),
                };
            }
            "--presolve" => {
                let v = it
                    .next()
                    .ok_or("--presolve needs a value (on|off|default)")?;
                opts.presolve = match v.as_str() {
                    "on" => true,
                    "off" => false,
                    "default" => MipOptions::default().presolve,
                    _ => return Err(format!("bad --presolve {v:?} (expected on|off|default)")),
                };
            }
            other if other.starts_with('-') => return Err(format!("unknown flag {other:?}")),
            other => {
                if path.replace(other).is_some() {
                    return Err("more than one instance path given".into());
                }
            }
        }
    }
    let path = path.ok_or(USAGE)?;

    // Reuse auto-detection's parse when it read this same instance; otherwise load it here through
    // the shared by-extension router.
    let lp = match preloaded {
        Some((detected, model)) if detected == path => model,
        _ => load_with(path, mps_format_from_args(args)?)?,
    };

    // Dispatch (×): brancher AND reporter are both monomorphized in — six paths
    // through one helper. `silent` stays the zero-reporting path (`solve_mip_with`); the other
    // two ride `solve_mip_reported` and get their `on_done` here (the driver never owns the
    // reporter's end-of-life).
    fn dispatch<Br: crate::Brancher>(
        lp: &einheit_lp::Lp,
        opts: &MipOptions,
        brancher: Br,
        output: Output,
        path: &str,
    ) -> crate::MipSolution {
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
    let sol = match (rule, fleet) {
        (Rule::Pseudocost, false) => dispatch(&lp, &opts, Pseudocost::default(), output, path),
        (Rule::Pseudocost, true) => dispatch(&lp, &opts, Pseudocost::fleet(), output, path),
        (Rule::MostFractional, _) => dispatch(&lp, &opts, MostFractional, output, path),
        (Rule::Reliability, false) => {
            let rel = Reliability::default().with_chain(sb_chain);
            let rel = match sb_budget {
                Some(q) => rel.with_budget(q),
                None => rel,
            };
            dispatch(&lp, &opts, rel, output, path)
        }
        (Rule::Reliability, true) => {
            let rel = Reliability::fleet().with_chain(sb_chain);
            let rel = match sb_budget {
                Some(q) => rel.with_budget(q),
                None => rel,
            };
            dispatch(&lp, &opts, rel, output, path)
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
        // the node-stream DSE recompute totals — the narrow-reopt routing bar's public
        // non-vacuity observables (batched pinned to the root share when the bar fires).
        println!("stats.lp_dse_recomputes={}", sol.lp_dse_recomputes);
        println!(
            "stats.lp_dse_batched_recomputes={}",
            sol.lp_dse_batched_recomputes
        );
        println!("stats.dive_solves={}", sol.dive_solves);
        println!("stats.fixprop_walks={}", sol.fixprop_walks);
        println!("stats.fixprop_found={}", sol.fixprop_found);
        println!("stats.fixprop_decisions={}", sol.fixprop_decisions);
        println!("stats.fixprop_flips={}", sol.fixprop_flips);
        println!("stats.fixprop_backtracks={}", sol.fixprop_backtracks);
        println!("stats.fixprop_stop={}", sol.fixprop_stop);
        println!("stats.fixprop_locks_stop={}", sol.fixprop_locks_stop);
        println!("stats.sub_mip_kind={}", sol.sub_mip_kind);
        println!("stats.sub_mip_stop={}", sol.sub_mip_stop);
        println!("stats.sub_mip_fixed_share={}", sol.sub_mip_fixed_share);
        println!("stats.sub_mip_nodes={}", sol.sub_mip_nodes);
        println!("stats.sub_mip_runs={}", sol.sub_mip_runs);
        println!("stats.sub_mip_empty={}", sol.sub_mip_empty);
        println!("stats.sub_mip_found={}", sol.sub_mip_found);
        println!("stats.sub_mip_rate={}", sol.sub_mip_rate);
        println!("stats.dual_bound={}", sol.dual_bound);
        println!("stats.heur_incumbents={}", sol.heur_incumbents);
        println!("stats.fp_pumps={}", sol.fp_pumps);
        println!("stats.node_retries={}", sol.node_retries);
        println!("stats.unresolved_nodes={}", sol.unresolved_nodes);
        println!("stats.node_resolves={}", sol.node_resolves);
        println!("stats.sb_probes={}", sol.sb_probes);
        println!("stats.sb_iters={}", sol.sb_iters);
        println!(
            "stats.pseudocost_table={}",
            if fleet { "fleet" } else { "racer" }
        );
        match sb_budget {
            Some(q) => println!("stats.sb_budget={q}"),
            None => println!("stats.sb_budget=off"),
        }
        println!("stats.sb_budget_skips={}", sol.sb_budget_skips);
        println!("stats.sb_helped_probes={}", sol.sb_helped_probes);
        println!("stats.racers={}", sol.racers);
        println!("stats.donations={}", sol.donations);
        println!("stats.lp_refactorizes={}", sol.lp_refactorizes);
        println!(
            "stats.node_handle={}",
            if sol.node_handle { "on" } else { "off" }
        );
        println!(
            "stats.propagation={}",
            if sol.propagation { "on" } else { "off" }
        );
        println!("stats.prop_root_tightenings={}", sol.prop_root_tightenings);
        println!("stats.prop_tightenings={}", sol.prop_tightenings);
        println!("stats.prop_prunes={}", sol.prop_prunes);
        println!(
            "stats.reduced_cost_fixing={}",
            if sol.reduced_cost_fixing { "on" } else { "off" }
        );
        println!("stats.rcf_root_tightenings={}", sol.rcf_root_tightenings);
        println!("stats.rcf_tightenings={}", sol.rcf_tightenings);
        println!("stats.rcf_prunes={}", sol.rcf_prunes);
        println!("stats.rcf_refusals={}", sol.rcf_refusals);
        println!("stats.heur_jobs={}", sol.heur_jobs);
        println!("stats.restarts={}", sol.restarts);
        println!("stats.restart_fixed={}", sol.restart_fixed);
        println!("stats.root_lp_bound={}", sol.root_lp_bound);
        println!("stats.root_cut_bound={}", sol.root_cut_bound);
        println!("stats.root_cut_rounds={}", sol.root_cut_rounds);
        println!("stats.root_cuts={}", sol.root_cuts);
        println!("stats.root_cuts_gmi={}", sol.root_cuts_gmi);
        println!("stats.root_cuts_agg={}", sol.root_cuts_agg);
        println!("stats.root_cuts_clique={}", sol.root_cuts_clique);
        println!("stats.root_cuts_zerohalf={}", sol.root_cuts_zerohalf);
        let t = &sol.clique_table;
        println!(
            "stats.clique_table={}/{}/{}/{}/{}",
            t.cliques, t.row_cliques, t.extended, t.dominated, t.largest
        );
        println!("stats.clique_table_secs={}", t.secs);
        let l = &sol.last_root;
        println!("stats.last_root_cut_bound={}", l.cut_bound);
        println!("stats.last_root_cut_rounds={}", l.cut_rounds);
        println!("stats.last_root_cuts_clique={}", l.cuts_clique);
        println!("stats.last_root_cuts_zerohalf={}", l.cuts_zerohalf);
        let t = &l.clique_table;
        println!(
            "stats.last_clique_table={}/{}/{}/{}/{}/{}/{}",
            t.cliques, t.row_cliques, t.conflicts, t.equivalent, t.extended, t.dominated, t.largest
        );
        println!("stats.cmir_f0_max={}", opts.cmir_f0_max);
        println!(
            "stats.cut_aggregation_rules={}",
            match opts.cut_aggregation_rules {
                AggregationRules::Nearest => "nearest",
                AggregationRules::Signed => "signed",
            }
        );
        println!("stats.root_cut_nnz={}", sol.root_cut_nnz);
        println!("stats.root_cut_secs={}", sol.root_cut_secs);
        println!("stats.root_cut_stop={}", sol.root_cut_stop);
        println!("stats.root_lp_secs={}", sol.root_lp_secs);
        println!(
            "stats.memory_limit_mib={}",
            sol.memory_limit.map_or(0, |b| b >> 20)
        );
        println!(
            "stats.presolve={}",
            if sol.presolved.is_some() { "on" } else { "off" }
        );
        if let Some(((r0, c0), (r1, c1))) = sol.presolved {
            println!("stats.presolve_rows={r0}>{r1}");
            println!("stats.presolve_cols={c0}>{c1}");
        }
        println!("stats.postsolve_rejects={}", sol.postsolve_rejects);
        println!("stats.parity={}", sol.parity.outcome.as_str());
        println!("stats.parity_rows={}", sol.parity.rows);
        println!("stats.parity_cols={}", sol.parity.cols);
        println!("stats.parity_rank={}", sol.parity.rank);
        println!(
            "stats.probing={}",
            match (opts.probing_race, sol.probing.ran) {
                (true, _) => "race",
                (false, true) => "on",
                (false, false) => "off",
            }
        );
        println!("stats.probing_stopped={}", sol.probing.stopped);
        println!("stats.probing_probed={}", sol.probing.probed);
        println!("stats.probing_fixed={}", sol.probing.fixed);
        println!("stats.probing_tightened={}", sol.probing.tightened);
        println!("stats.probing_budget_spent={}", sol.probing.budget_spent);
        println!("stats.probing_stalled={}", sol.probing.stalled);
        println!("stats.probing_secs={}", sol.probing.micros as f64 * 1e-6);
        println!("stats.symmetry_stop={}", sol.symmetry.stop.as_str());
        println!("stats.symmetry_generators={}", sol.symmetry.generators);
        println!("stats.symmetry_moved={}", sol.symmetry.moved_columns);
        println!("stats.symmetry_leaders={}", sol.symmetry.leaders);
        println!("stats.symmetry_cuts={}", sol.symmetry.cuts);
        println!("stats.symmetry_fixed={}", sol.symmetry.fixed);
        println!("stats.symmetry_secs={}", sol.symmetry.secs);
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
