//! **A dual pricer of any type runs inside the dual simplex, through its interface.**
//!
//! The dual simplex runs its own three pricers inline. Any other pricer it calls through
//! [`DualPricer`]: once
//! path to four properties:
//!
//! - Dantzig's rule through the interface takes the same pivots as the inline Dantzig — the same
//!   iteration count and the same optimum to the bit — so the view it is handed is exactly the
//!   inline scan's candidate set. (With positive-edge off: it is a preference over the loop's own
//!   pricers' candidates, and a pricer through the interface owns its whole choice.)
//! - The textbook steepest edge through the interface, which requests `τ`, reaches every optimum.
//! - `τ` is handed over only to a pricer that requests it, and every choice and pivot reaches the
//!   pricer.
//! - A pricer that names a row that may not leave, or none at all, cannot change the answer: the
//!   loop replaces its pick by the largest infeasibility.
//! - On a persistent warm-start handle the pricer is carried from one re-solve to the next and
//!   told whether it enters on the basis it left (`resume`), and a dive with the interface's
//!   steepest edge reaches every node's cold optimum.

use crate::common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use common::fixture;
use einheit::lp::simplex::{EdgeWeightMode, Options, PresolveMode, ReoptDualForm, solve};
use einheit::lp::{
    DualDantzig, DualPivot, DualPricer, DualPricerFactory, DualPricerRequests, DualSteepestEdge,
    LeavingView, LpReopt, Model, Solution, Status, WarmStart,
};
use einheit::model::mps::parse_mps;

fn model(name: &str) -> Model {
    parse_mps(&fixture(name)).expect("fixture parses")
}

const MODELS: [&str; 4] = ["afiro.mps", "adlittle.mps", "25fv47.mps", "degen3.mps"];

/// A pricer of another type: wraps one of the loop's own, so the loop cannot run it inline.
struct Through<P>(P);

impl<P: DualPricer> DualPricer for Through<P> {
    fn name(&self) -> &str {
        "test.through"
    }

    // The wrapped pricer's requests without its loop rule, so the loop runs it through the
    // interface rather than as the rule it is.
    fn requests(&self) -> DualPricerRequests {
        DualPricerRequests {
            loop_rule: None,
            ..self.0.requests()
        }
    }

    fn start(&mut self, rows: usize) {
        self.0.start(rows);
    }

    fn resume(&mut self, rows: usize, same_basis: bool) {
        self.0.resume(rows, same_basis);
    }

    fn choose_leaving(&mut self, view: &LeavingView<'_>) -> Option<usize> {
        self.0.choose_leaving(view)
    }

    fn update(&mut self, pivot: &DualPivot<'_>) {
        self.0.update(pivot);
    }
}

fn through<P: DualPricer + Clone + Sync>(p: P) -> Options {
    Options {
        dual_pricer: Some(DualPricerFactory::new("test.through", move || {
            Box::new(Through(p.clone()))
        })),
        ..Options::default()
    }
}

/// Positive-edge off: the inline pricers prefer compatible rows under it, which a pricer through
/// the interface does not, so the pivot-for-pivot comparison needs it off on both sides.
fn without_positive_edge(mut o: Options) -> Options {
    o.dual.positive_edge.enabled = false;
    o
}

#[test]
fn dantzig_through_the_interface_takes_the_inline_dantzig_pivots() {
    for name in MODELS {
        let lp = model(name);
        let inline = solve(
            &lp,
            &without_positive_edge(Options {
                edge_weight: EdgeWeightMode::DualDantzig,
                ..Options::default()
            }),
        );
        let via = solve(&lp, &without_positive_edge(through(DualDantzig)));
        assert_eq!(via.status, inline.status, "{name}");
        assert_eq!(via.iters, inline.iters, "{name}: iterations");
        assert_eq!(
            via.objective.to_bits(),
            inline.objective.to_bits(),
            "{name}: objective"
        );
        assert!(
            via.composition.contains("test.through"),
            "{}",
            via.composition
        );
    }
}

#[test]
fn steepest_edge_through_the_interface_reaches_every_optimum() {
    for name in MODELS {
        let lp = model(name);
        let inline = solve(&lp, &Options::default());
        let via = solve(&lp, &through(DualSteepestEdge::default()));
        assert_eq!(via.status, Status::Optimal, "{name}");
        assert!(
            (via.objective - inline.objective).abs() <= 1e-6 * (1.0 + inline.objective.abs()),
            "{name}: {} against {}",
            via.objective,
            inline.objective
        );
    }
}

/// Counts what reaches it, and checks `τ` against its own request.
struct Counting {
    tau: bool,
    choices: Arc<AtomicU64>,
    updates: Arc<AtomicU64>,
    rows: usize,
}

impl DualPricer for Counting {
    fn requests(&self) -> DualPricerRequests {
        DualPricerRequests {
            tau: self.tau,
            ..DualPricerRequests::default()
        }
    }

    fn start(&mut self, rows: usize) {
        self.rows = rows;
    }

    fn choose_leaving(&mut self, view: &LeavingView<'_>) -> Option<usize> {
        assert_eq!(view.infeasibility.len(), self.rows);
        self.choices.fetch_add(1, Ordering::Relaxed);
        DualDantzig.choose_leaving(view)
    }

    fn update(&mut self, pivot: &DualPivot<'_>) {
        assert_eq!(pivot.column.len(), self.rows);
        assert!(pivot.rho_norm2 > 0.0);
        if !self.tau {
            assert!(
                pivot.tau.is_none(),
                "τ was formed for a pricer that did not ask"
            );
        }
        if let Some(tau) = pivot.tau {
            assert_eq!(tau.len(), self.rows);
        }
        self.updates.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn every_choice_and_pivot_reaches_the_pricer_and_tau_only_when_requested() {
    let lp = model("25fv47.mps");
    for tau in [false, true] {
        let choices = Arc::new(AtomicU64::new(0));
        let updates = Arc::new(AtomicU64::new(0));
        let (c, u) = (Arc::clone(&choices), Arc::clone(&updates));
        let opts = Options {
            dual_pricer: Some(DualPricerFactory::new("test.counting", move || {
                Box::new(Counting {
                    tau,
                    choices: Arc::clone(&c),
                    updates: Arc::clone(&u),
                    rows: 0,
                })
            })),
            ..Options::default()
        };
        let sol = solve(&lp, &opts);
        assert_eq!(sol.status, Status::Optimal);
        assert!(choices.load(Ordering::Relaxed) > 0);
        assert!(updates.load(Ordering::Relaxed) > 0);
    }
}

/// Names row 0 whatever it is, then nothing.
#[derive(Clone)]
struct Careless(bool);

impl DualPricer for Careless {
    fn choose_leaving(&mut self, _view: &LeavingView<'_>) -> Option<usize> {
        self.0 = !self.0;
        self.0.then_some(0)
    }
}

#[test]
fn a_pick_that_may_not_leave_cannot_change_the_optimum() {
    for name in MODELS {
        let lp = model(name);
        let inline = solve(&lp, &Options::default());
        let opts = Options {
            dual_pricer: Some(DualPricerFactory::new("test.careless", || {
                Box::new(Careless(false))
            })),
            ..Options::default()
        };
        let sol = solve(&lp, &opts);
        assert_eq!(sol.status, Status::Optimal, "{name}");
        assert!(
            (sol.objective - inline.objective).abs() <= 1e-6 * (1.0 + inline.objective.abs()),
            "{name}"
        );
    }
}

/// A down-branch dive of `depth` nodes on `lp` through a persistent handle under `opts`: each node
/// halves the upper bound of the basic structural column with the largest value. Returns each
/// node's warm solution beside a cold built-in solve of the same node.
fn dive(lp: &Model, opts: &Options, depth: usize) -> Vec<(Solution, Solution)> {
    let cold_opts = Options {
        presolve: PresolveMode::Off,
        ..Options::default()
    };
    let mut parent = solve(lp, opts);
    assert_eq!(parent.status, Status::Optimal);
    let mut handle = LpReopt::new();
    let mut bounds: Vec<(usize, f64, f64)> = Vec::new();
    let mut out = Vec::new();
    for _ in 0..depth {
        let Some((j, xj)) = (0..lp.num_cols())
            .map(|j| (j, parent.x[j]))
            .filter(|&(j, xj)| xj > 1e-6 && lp.col_lower[j] <= xj / 2.0)
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            break;
        };
        bounds.retain(|&(k, _, _)| k != j);
        bounds.push((j, lp.col_lower[j], xj / 2.0));
        let warm = handle.reoptimize(
            lp,
            &WarmStart {
                basis: &parent.var_status,
                bound_changes: &bounds,
            },
            opts,
        );
        let mut node = lp.clone();
        for &(k, lo, hi) in &bounds {
            node.col_lower[k] = lo;
            node.col_upper[k] = hi;
        }
        let cold = solve(&node, &cold_opts);
        let stop = warm.status != Status::Optimal;
        out.push((warm.clone(), cold));
        if stop {
            break;
        }
        parent = warm;
    }
    out
}

/// Counts `resume` calls that keep the basis.
struct Resumes {
    inner: DualSteepestEdge,
    kept: Arc<AtomicU64>,
}

impl DualPricer for Resumes {
    // The wrapped pricer's requests without its loop rule, so the loop runs it through the
    // interface.
    fn requests(&self) -> DualPricerRequests {
        DualPricerRequests {
            loop_rule: None,
            ..self.inner.requests()
        }
    }

    fn start(&mut self, rows: usize) {
        self.inner.start(rows);
    }

    fn resume(&mut self, rows: usize, same_basis: bool) {
        if same_basis {
            self.kept.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.resume(rows, same_basis);
    }

    fn choose_leaving(&mut self, view: &LeavingView<'_>) -> Option<usize> {
        self.inner.choose_leaving(view)
    }

    fn update(&mut self, pivot: &DualPivot<'_>) {
        self.inner.update(pivot);
    }
}

/// A warm dive on the handle with the interface's steepest edge reaches each node's cold optimum,
/// and the handle carries the pricer from node to node, telling it when it kept the basis.
#[test]
fn a_warm_dive_carries_the_pricer_and_reaches_every_node_optimum() {
    for name in ["afiro.mps", "adlittle.mps", "25fv47.mps"] {
        let lp = model(name);
        let kept = Arc::new(AtomicU64::new(0));
        let k = Arc::clone(&kept);
        let opts = Options {
            presolve: PresolveMode::Off,
            // the dual-form child runs the primal on the LP dual, where no dual pricer applies.
            reopt_dual_form: ReoptDualForm::Off,
            dual_pricer: Some(DualPricerFactory::new("test.resumes", move || {
                Box::new(Resumes {
                    inner: DualSteepestEdge::default(),
                    kept: Arc::clone(&k),
                })
            })),
            ..Options::default()
        };
        let nodes = dive(&lp, &opts, 5);
        assert!(
            nodes.len() >= 2,
            "{name}: the dive reached {} nodes",
            nodes.len()
        );
        for (i, (warm, cold)) in nodes.iter().enumerate() {
            assert_eq!(warm.status, cold.status, "{name} node {i}");
            if cold.status == Status::Optimal {
                assert!(
                    (warm.objective - cold.objective).abs() <= 1e-6 * (1.0 + cold.objective.abs()),
                    "{name} node {i}: {} against {}",
                    warm.objective,
                    cold.objective
                );
                assert!(
                    warm.composition.contains("test.resumes"),
                    "{name} node {i}: {}",
                    warm.composition
                );
            }
        }
        assert!(
            kept.load(Ordering::Relaxed) > 0,
            "{name}: no re-solve resumed the pricer on its own basis"
        );
    }
}
