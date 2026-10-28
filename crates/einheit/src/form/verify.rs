//! The projection-contract harness — every realization of a structure checked against the others
//! on einheit.
//!
//! **The contract:** every realization of a structure has the same projection onto its ports
//! (cost ports included, read as epigraphs). That is what lets a solve swap one formulation for
//! another, and no type system can check it. So it is checked by sampling:
//!
//! 1. the caller draws small instances of the structure's inputs;
//! 2. the structure is bound once per formulation — each flattens to its own model over the same
//!    ports;
//! 3. for several random objective directions over the ports (a cost port always pushed the way
//!    its sense makes it tight), every formulation is solved and must reach the **same status and
//!    the same optimal value** — equal support functions mean equal convex hulls of the
//!    projections;
//! 4. each formulation's optimal port point must be reachable by every *other* formulation:
//!    pinned at that point, it must stay feasible;
//! 5. **slice**: some port coordinates are pinned at the midpoint of two optimal points found so
//!    far, and 3–4 repeat over the ports left free. Steps 3–4 alone cannot tell a projection from
//!    its convex hull (every optimum of a linear objective is a vertex, which lies in the true
//!    set), so a formulation encoding the hull would pass them; a slice through a non-convex
//!    projection is where the hull and the set differ.
//!
//! A **declared relaxation** promises containment, not equality: its optimum may be better than
//! the exact formulations' but never worse, it must reach every exact formulation's point, and
//! nothing has to reach its own. Its points never seed a slice.
//!
//! **Values are einheit's.** Two optimal values agree within a relative [`VALUE_TOL`]. A point is
//! pinned as einheit reports it: an integer column at its rounded value, a continuous one within
//! [`PIN_TOL`] of its value, so a point that holds within einheit's tolerances is reached. A
//! formulation with lazy cuts is solved through its cut loop, one that generates its columns
//! through its column loop, from empty local sets.

use std::collections::{HashMap, HashSet};

use einheit_form::algorithms::Registry;
use einheit_form::bind::{Bound, Input, Options};
use einheit_form::data::Elem;
use einheit_form::flatten::FlatModel;
use einheit_form::gaps::BindMode;
use einheit_form::ir::Model;

use super::engine::{Engine, Outcome, Point};
use super::loops::{ColumnLoop, CutLoop, INSTANCE, SolveError};
use super::runnable_specs;

/// Two optimal values agree when they differ by at most this, relative to their size (at least
/// 1). einheit accepts a row within `1e-6` and a pinned port moves within [`PIN_TOL`]; a value read
/// through a few such rows or ports, with coefficients in the tens, moves by several times that.
pub const VALUE_TOL: f64 = 1e-5;
/// A continuous column pinned at a point may move this far, relative to the value.
pub const PIN_TOL: f64 = 1e-6;

/// One disagreement between two realizations, with enough to reproduce it.
#[derive(Debug, Clone, PartialEq)]
pub struct Mismatch {
    /// The sample it was found on (its position in the caller's list).
    pub sample: usize,
    /// The objective over the ports: `(label, weight)`; a pinned port reads `port=value` with
    /// weight 0.
    pub direction: Vec<(String, i64)>,
    /// What disagreed.
    pub what: String,
}

/// What the harness checked and every disagreement it found.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Report {
    /// Samples checked.
    pub samples: usize,
    /// Solves run toward a direction.
    pub solves: usize,
    /// Cross-realization reachability checks (step 4).
    pub reaches: usize,
    /// Probes with some ports pinned inside the projection (step 5).
    pub slices: usize,
    /// Direction checks of a declared relaxation against the exact formulations.
    pub bounds: usize,
    /// Every disagreement.
    pub mismatches: Vec<Mismatch>,
}

/// What the harness needs to know of the structure.
pub struct Contract<'a> {
    /// Every formulation, in declaration order.
    pub formulations: &'a [String],
    /// The declared relaxations among them.
    pub relaxing: &'a HashSet<String>,
    /// The port variables (`s.<port>`).
    pub ports: &'a HashSet<String>,
    /// The cost ports (`s.<port>`) and their sense (`min` or `max`).
    pub costs: &'a HashMap<String, String>,
}

/// How hard the harness looks.
#[derive(Debug, Clone, Copy)]
pub struct Effort {
    /// Directions per sample.
    pub directions: usize,
    /// Slices per sample, at most.
    pub slices: usize,
    /// The seed of the harness's own choices (directions, slices).
    pub seed: u64,
    /// Seconds each einheit solve may take.
    pub time_limit: Option<f64>,
}

/// SplitMix64 — the harness's own deterministic choices.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// An integer in `lo..=hi`.
    #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
    fn int(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next() % span) as i64
    }

    /// `k` distinct positions of `0..n`, in draw order.
    #[allow(clippy::cast_possible_truncation)]
    fn sample(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut pool: Vec<usize> = (0..n).collect();
        let mut out = Vec::with_capacity(k);
        for _ in 0..k.min(n) {
            let at = (self.next() % pool.len() as u64) as usize;
            out.push(pool.swap_remove(at));
        }
        out
    }
}

type Key = (String, Elem);

fn label(key: &Key) -> String {
    if key.1.is_unit() {
        key.0.clone()
    } else {
        format!("{}[{}]", key.0, key.1)
    }
}

/// One realization's solve machinery.
struct Realization {
    bound: Bound,
    cut_loop: CutLoop,
    column_loop: Option<ColumnLoop>,
}

struct Harness<'a> {
    model: &'a Model,
    registry: &'a Registry,
    engine: Engine,
    contract: &'a Contract<'a>,
}

fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= VALUE_TOL * a.abs().max(b.abs()).max(1.0)
}

/// Pins for `point`'s values in `flat`'s columns: an integer column at its rounded value, a
/// continuous one within [`PIN_TOL`], inside the column's own bounds.
fn pin_bounds(flat: &FlatModel, pins: &[(u32, f64)]) -> FlatModel {
    let mut out = flat.clone();
    for &(col, value) in pins {
        let column = &mut out.columns[col as usize];
        // The window stays inside the column's own bounds: a pin narrows the model, never widens
        // it past a bound the formulation states.
        let (lb, ub) = if column.vtype == einheit_lp::VarType::Continuous {
            let slack = PIN_TOL * value.abs().max(1.0);
            (
                (value - slack).max(column.lb),
                (value + slack).min(column.ub),
            )
        } else {
            (value.round().max(column.lb), value.round().min(column.ub))
        };
        if lb <= ub {
            (column.lb, column.ub) = (lb, ub);
        } else {
            let at = value.clamp(column.lb, column.ub);
            (column.lb, column.ub) = (at, at);
        }
    }
    out
}

impl Harness<'_> {
    /// Solve one realization's model — through its cut loop when it has lazy cuts, through its
    /// column loop when it generates columns. `first` is the realization's model as first bound:
    /// the columns the probes speak in.
    fn run(
        &self,
        input: &Input,
        name: &str,
        realization: &Realization,
        first: &FlatModel,
        asked: &FlatModel,
        pins: &[(u32, f64)],
    ) -> Result<Point, SolveError> {
        let flat = pin_bounds(asked, pins);
        if let Some(column_loop) = &realization.column_loop {
            return self.generated(input, name, column_loop, first, &flat, pins);
        }
        let mut notes = Vec::new();
        Ok(realization
            .cut_loop
            .solve(
                self.model,
                &realization.bound,
                &flat,
                &self.engine,
                50,
                &[],
                &mut notes,
            )?
            .0)
    }

    /// Solve through the column loop. The probe's objective and pins name columns of the first
    /// bind; each round's model is larger, so both are carried over by (variable, key), and the
    /// result is read back in the first bind's columns.
    fn generated(
        &self,
        input: &Input,
        name: &str,
        column_loop: &ColumnLoop,
        first: &FlatModel,
        asked: &FlatModel,
        pins: &[(u32, f64)],
    ) -> Result<Point, SolveError> {
        let by_key: Vec<Key> = first
            .columns
            .iter()
            .map(|c| (c.var.clone(), c.key.clone()))
            .collect();
        let weights: Vec<(Key, f64)> = asked
            .objective
            .iter()
            .map(|&(col, coef)| (by_key[col as usize].clone(), coef))
            .collect();
        let pinned: Vec<(Key, f64)> = pins
            .iter()
            .map(|&(col, v)| (by_key[col as usize].clone(), v))
            .collect();
        let index = |flat: &FlatModel| -> HashMap<Key, u32> {
            flat.columns
                .iter()
                .enumerate()
                .map(|(j, c)| {
                    (
                        (c.var.clone(), c.key.clone()),
                        u32::try_from(j).expect("fits"),
                    )
                })
                .collect()
        };
        let shape = |flat: &FlatModel| {
            let at = index(flat);
            let mut out = flat.clone();
            let mut objective: Vec<(u32, f64)> = weights.iter().map(|(k, w)| (at[k], *w)).collect();
            objective.sort_unstable_by_key(|&(c, _)| c);
            out.objective = objective;
            out.offset = asked.offset;
            out.sense = asked.sense;
            let pins: Vec<(u32, f64)> = pinned.iter().map(|(k, v)| (at[k], *v)).collect();
            pin_bounds(&out, &pins)
        };
        let select = HashMap::from([(INSTANCE.to_owned(), name.to_owned())]);
        let runs = runnable_specs(self.model, self.registry);
        let options = Options {
            mode: BindMode::Demand,
            select: &select,
            runs: &runs,
            indicators: true,
        };
        let mut notes = Vec::new();
        let run = column_loop.run(
            self.model,
            input,
            &options,
            &self.engine,
            &shape,
            None,
            500,
            &mut notes,
        )?;
        if run.result.outcome != Outcome::Optimal {
            return Ok(run.result);
        }
        let at = index(&run.flat);
        let x = by_key
            .iter()
            .map(|k| run.result.x[at[k] as usize])
            .collect();
        Ok(Point { x, ..run.result })
    }
}

/// Cross-check every realization on every sample in `samples` (each the structure's data as bind
/// reads it). `model` attaches the structure as instance `s`, with its promises stated.
///
/// # Errors
/// When a formulation does not bind or solve on a sample — the guaranteed fallback exercised —
/// or einheit stops without a proof.
#[allow(clippy::too_many_lines)]
pub fn verify(
    model: &Model,
    samples: &[Input],
    registry: &Registry,
    contract: &Contract<'_>,
    effort: Effort,
) -> Result<Report, SolveError> {
    let harness = Harness {
        model,
        registry,
        engine: Engine {
            time_limit: effort.time_limit,
        },
        contract,
    };
    let mut rng = Rng(effort.seed);
    let mut report = Report::default();
    let names = contract.formulations;
    let runs = runnable_specs(model, registry);
    for (sample, input) in samples.iter().enumerate() {
        let mut realizations: Vec<(String, Realization)> = Vec::with_capacity(names.len());
        for name in names {
            let select = HashMap::from([(INSTANCE.to_owned(), name.clone())]);
            let options = Options {
                mode: BindMode::Demand,
                select: &select,
                runs: &runs,
                indicators: true,
            };
            let bound = match einheit_form::bind::bind(model, input, &options)? {
                (_, Some(bound)) => bound,
                (report, None) => return Err(SolveError::Gap(Box::new(report))),
            };
            let mut notes = Vec::new();
            let cut_loop = CutLoop::of(model, &bound, registry, &mut notes, false);
            let column_loop = ColumnLoop::of(model, &bound, registry, &mut notes)?;
            realizations.push((
                name.clone(),
                Realization {
                    bound,
                    cut_loop,
                    column_loop,
                },
            ));
        }
        report.samples += 1;
        let port_columns: Vec<HashMap<Key, u32>> = realizations
            .iter()
            .map(|(_, r)| {
                r.bound
                    .flat
                    .columns
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| contract.ports.contains(&c.var))
                    .map(|(j, c)| {
                        (
                            (c.var.clone(), c.key.clone()),
                            u32::try_from(j).expect("fits"),
                        )
                    })
                    .collect()
            })
            .collect();
        let mut keys: Vec<Key> = port_columns[0].keys().cloned().collect();
        keys.sort_by(|a, b| (&a.0, a.1.to_string()).cmp(&(&b.0, b.1.to_string())));
        for (k, (name, _)) in realizations.iter().enumerate().skip(1) {
            let theirs: HashSet<&Key> = port_columns[k].keys().collect();
            if theirs != keys.iter().collect::<HashSet<_>>() {
                report.mismatches.push(Mismatch {
                    sample,
                    direction: Vec::new(),
                    what: format!("{name} and {} expose different ports", names[0]),
                });
            }
        }
        let mut probe = Probe {
            harness: &harness,
            input,
            sample,
            realizations: &realizations,
            port_columns: &port_columns,
            keys: &keys,
            pool: Vec::new(),
        };
        for _ in 0..effort.directions {
            probe.run(&HashMap::new(), &mut rng, &mut report)?;
        }
        for _ in 0..effort.slices {
            if !probe.slice(&mut rng, &mut report)? {
                break;
            }
        }
    }
    Ok(report)
}

struct Probe<'a> {
    harness: &'a Harness<'a>,
    input: &'a Input,
    sample: usize,
    realizations: &'a [(String, Realization)],
    port_columns: &'a [HashMap<Key, u32>],
    keys: &'a [Key],
    pool: Vec<HashMap<Key, f64>>,
}

impl Probe<'_> {
    fn relaxing(&self, name: &str) -> bool {
        self.harness.contract.relaxing.contains(name)
    }

    /// Solve every formulation toward a random direction over the ports not `fixed`.
    #[allow(clippy::too_many_lines)]
    fn run(
        &mut self,
        fixed: &HashMap<Key, f64>,
        rng: &mut Rng,
        report: &mut Report,
    ) -> Result<(), SolveError> {
        let costs = self.harness.contract.costs;
        let mut weights: Vec<(Key, i64)> = Vec::new();
        for key in self.keys {
            if fixed.contains_key(key) {
                continue;
            }
            let weight = match costs.get(&key.0) {
                None => rng.int(-3, 3),
                Some(sense) => rng.int(1, 3) * if sense == "max" { -1 } else { 1 },
            };
            weights.push((key.clone(), weight));
        }
        let mut fixed_sorted: Vec<(&Key, &f64)> = fixed.iter().collect();
        fixed_sorted.sort_by_key(|a| label(a.0));
        let direction: Vec<(String, i64)> = fixed_sorted
            .iter()
            .map(|(k, v)| (format!("{}={v}", label(k)), 0))
            .chain(
                weights
                    .iter()
                    .filter(|(_, w)| *w != 0)
                    .map(|(k, w)| (label(k), *w)),
            )
            .collect();
        let mut results: Vec<(String, Point)> = Vec::with_capacity(self.realizations.len());
        for (k, (name, realization)) in self.realizations.iter().enumerate() {
            let columns = &self.port_columns[k];
            let first = &realization.bound.flat;
            let mut aimed = first.clone();
            #[allow(clippy::cast_precision_loss)]
            let mut objective: Vec<(u32, f64)> = weights
                .iter()
                .filter(|(_, w)| *w != 0)
                .filter_map(|(key, w)| columns.get(key).map(|&c| (c, *w as f64)))
                .collect();
            objective.sort_unstable_by_key(|&(c, _)| c);
            aimed.objective = objective;
            aimed.offset = 0.0;
            aimed.sense = einheit_lp::Sense::Minimize;
            let pins: Vec<(u32, f64)> = fixed
                .iter()
                .filter_map(|(key, v)| columns.get(key).map(|&c| (c, *v)))
                .collect();
            let result = self
                .harness
                .run(self.input, name, realization, first, &aimed, &pins)?;
            report.solves += 1;
            results.push((name.clone(), result));
        }
        let exact: Vec<&(String, Point)> =
            results.iter().filter(|(n, _)| !self.relaxing(n)).collect();
        self.compare(&exact, &direction, report);
        if let Some(reference) = exact.first() {
            for (name, result) in results.iter().filter(|(n, _)| self.relaxing(n)) {
                self.bound(reference, name, result, &direction, report);
            }
        }
        self.reach(&exact, &direction, report)?;
        for (name, result) in &exact {
            if result.outcome == Outcome::Optimal {
                let k = self
                    .realizations
                    .iter()
                    .position(|(n, _)| n == name)
                    .expect("a realization");
                self.pool.push(
                    self.port_columns[k]
                        .iter()
                        .map(|(key, &j)| (key.clone(), result.x[j as usize]))
                        .collect(),
                );
            }
        }
        Ok(())
    }

    fn compare(
        &self,
        results: &[&(String, Point)],
        direction: &[(String, i64)],
        report: &mut Report,
    ) {
        let Some(((first, reference), others)) =
            results.split_first().map(|(f, o)| ((&f.0, &f.1), o))
        else {
            return;
        };
        for (name, result) in others.iter().map(|r| (&r.0, &r.1)) {
            let what = if result.outcome != reference.outcome {
                Some(format!(
                    "{name} is {} where {first} is {}",
                    result.outcome.as_str(),
                    reference.outcome.as_str()
                ))
            } else if result.outcome == Outcome::Optimal {
                match (result.objective, reference.objective) {
                    (Some(a), Some(b)) if !same(a, b) => {
                        Some(format!("{name} reaches {a} where {first} reaches {b}"))
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some(what) = what {
                report.mismatches.push(Mismatch {
                    sample: self.sample,
                    direction: direction.to_vec(),
                    what,
                });
            }
        }
    }

    /// A relaxation's projection holds the exact one, so minimizing over it can only do better:
    /// unbounded where the exact is, and where the exact is optimal, at most its optimum.
    fn bound(
        &self,
        reference: &(String, Point),
        name: &str,
        result: &Point,
        direction: &[(String, i64)],
        report: &mut Report,
    ) {
        let (first, exact) = (&reference.0, &reference.1);
        report.bounds += 1;
        let wrong = match (exact.outcome, result.outcome) {
            (Outcome::Infeasible, _) => return, // an empty set is contained in anything
            (Outcome::Unbounded, Outcome::Unbounded) | (_, Outcome::Unbounded) => None,
            (Outcome::Unbounded, other) => Some(format!("{name} is {}", other.as_str())),
            (_, Outcome::Infeasible) => Some(format!("{name} is infeasible")),
            (Outcome::Optimal, Outcome::Optimal) => match (result.objective, exact.objective) {
                (Some(relaxed), Some(true_value))
                    if relaxed > true_value && !same(relaxed, true_value) =>
                {
                    Some(format!("{name} reaches {relaxed}, above"))
                }
                _ => None,
            },
        };
        if let Some(wrong) = wrong {
            let value = exact
                .objective
                .map_or_else(|| "None".to_owned(), |v| v.to_string());
            report.mismatches.push(Mismatch {
                sample: self.sample,
                direction: direction.to_vec(),
                what: format!(
                    "{wrong} where {first} reaches {value} ({}): a relaxation must never do \
                     worse than the structure",
                    exact.outcome.as_str()
                ),
            });
        }
    }

    fn reach(
        &self,
        results: &[&(String, Point)],
        direction: &[(String, i64)],
        report: &mut Report,
    ) -> Result<(), SolveError> {
        for (source, result) in results.iter().map(|r| (&r.0, &r.1)) {
            if result.outcome != Outcome::Optimal {
                continue;
            }
            let s = self
                .realizations
                .iter()
                .position(|(n, _)| n == source)
                .expect("a realization");
            let mut point: Vec<(&Key, f64)> = self.port_columns[s]
                .iter()
                .map(|(key, &j)| (key, result.x[j as usize]))
                .collect();
            point.sort_by_key(|a| label(a.0));
            for (t, (target, realization)) in self.realizations.iter().enumerate() {
                if target == source {
                    continue;
                }
                let columns = &self.port_columns[t];
                let pins: Vec<(u32, f64)> = point
                    .iter()
                    .filter_map(|(key, v)| columns.get(*key).map(|&c| (c, *v)))
                    .collect();
                let first = &realization.bound.flat;
                let mut feasibility = first.clone();
                feasibility.objective.clear();
                feasibility.offset = 0.0;
                feasibility.sense = einheit_lp::Sense::Minimize;
                let reached = self.harness.run(
                    self.input,
                    target,
                    realization,
                    first,
                    &feasibility,
                    &pins,
                )?;
                report.reaches += 1;
                if reached.outcome != Outcome::Optimal {
                    let shown: Vec<String> = point
                        .iter()
                        .map(|(k, v)| format!("{}={v}", label(k)))
                        .collect();
                    report.mismatches.push(Mismatch {
                        sample: self.sample,
                        direction: direction.to_vec(),
                        what: format!(
                            "{target} cannot reach {source}'s optimal port point {}",
                            shown.join(", ")
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Pin some non-cost ports at the midpoint of two points found so far, then probe. `false`
    /// when there is nothing to slice (no non-cost port, or fewer than two points yet).
    fn slice(&mut self, rng: &mut Rng, report: &mut Report) -> Result<bool, SolveError> {
        let costs = self.harness.contract.costs;
        let free: Vec<&Key> = self
            .keys
            .iter()
            .filter(|k| !costs.contains_key(&k.0))
            .collect();
        if free.is_empty() || self.pool.len() < 2 {
            return Ok(false);
        }
        let picked = rng.sample(self.pool.len(), 2);
        let (first, second) = (&self.pool[picked[0]], &self.pool[picked[1]]);
        let reference = &self.realizations[0].1.bound.flat;
        let columns = &self.port_columns[0];
        let count = usize::try_from(rng.int(1, i64::try_from(free.len()).expect("fits")))
            .expect("positive");
        let mut fixed: HashMap<Key, f64> = HashMap::new();
        for at in rng.sample(free.len(), count) {
            let key = free[at];
            let (a, b) = (first[key], second[key]);
            let middle = f64::midpoint(a, b);
            let integral =
                reference.columns[columns[key] as usize].vtype != einheit_lp::VarType::Continuous;
            let value = if integral && middle.fract().abs() > 1e-9 {
                a
            } else {
                middle
            };
            fixed.insert(key.clone(), value);
        }
        report.slices += 1;
        self.run(&fixed, rng, report)?;
        Ok(true)
    }
}
