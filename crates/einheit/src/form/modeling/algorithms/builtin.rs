//! einheit's own algorithms — the `einheit.*` names, items of the plugin `einheit` ([`entry`]).
//!
//! Each reads its inputs by input name, honours the port bounds it is given (an arc bounded to
//! zero is removed, an item bounded to one is forced) or answers `inapplicable` when it cannot.
//!
//! Oracles (exact — an optimal answer is a proven optimum):
//!
//! - `einheit.knapsack_dp` — 0/1 knapsack by dynamic programming over the capacity;
//! - `einheit.dijkstra` — shortest path with non-negative lengths;
//! - `einheit.hungarian` — assignment by the Hungarian method (Kuhn 1955, with potentials);
//! - `einheit.successive_shortest_paths` — min-cost flow by successive shortest paths;
//! - `einheit.wagner_whitin` — uncapacitated lot sizing by dynamic programming over the periods
//!   (Wagner & Whitin 1958).
//!
//! Separators (valid inequalities over the ports):
//!
//! - `einheit.knapsack_cover` — cover inequalities `Σ_{i∈C} pick_i ≤ |C| - 1` (Balas 1975);
//! - `einheit.subtour_elimination` — `Σ_{a leaving S} use_a ≥ 1` for every subtour `S` (Dantzig,
//!   Fulkerson & Johnson 1954);
//! - `einheit.lot_sizing_ls` — the `(l, S)` inequalities of uncapacitated lot sizing, separated
//!   exactly (Barany, Van Roy & Wolsey 1984).
//!
//! Pricers (columns that improve a formulation's linear relaxation):
//!
//! - `einheit.flow_paths` — the paths and cycles of `NetworkFlow`'s path formulation, by
//!   Bellman-Ford over the arc duals (Ford & Fulkerson's column generation for flows).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

use einheit_plugin_sdk::form::{FormItems, Oracle, Pricer, Separator};
use einheit_plugin_sdk::{Error, Plugin};

use super::{
    Cut, OracleRequest, OracleResponse, PortValues, PricingRequest, PricingResponse,
    SeparationRequest,
};
use crate::form::modeling::data::Elem;

/// A binary port bound or value above this is 1.
const ON: f64 = 0.5;

einheit_plugin_sdk::plugin_entry!(
    /// einheit_form's own algorithms, as items of the plugin `einheit`.
    pub fn entry = plugin
);

/// The built-ins as items of the plugin `einheit`, written with the SDK: the registry calls them
/// through the same tables as any plugin's. Every oracle here is exact.
fn plugin() -> Plugin {
    Plugin::new("einheit", env!("CARGO_PKG_VERSION"))
        .form_oracle("knapsack_dp", true, |_| Ok(Item(KnapsackDp)))
        .form_oracle("dijkstra", true, |_| Ok(Item(Dijkstra)))
        .form_oracle("hungarian", true, |_| Ok(Item(Hungarian)))
        .form_oracle("successive_shortest_paths", true, |_| {
            Ok(Item(SuccessiveShortestPaths))
        })
        .form_oracle("wagner_whitin", true, |_| Ok(Item(WagnerWhitin)))
        .form_separator("knapsack_cover", |_| Ok(Item(KnapsackCover)))
        .form_separator("subtour_elimination", |_| Ok(Item(SubtourElimination)))
        .form_separator("lot_sizing_ls", |_| Ok(Item(LotSizingLs)))
        .form_pricer("flow_paths", |_| Ok(Item(FlowPaths)))
}

/// A built-in as an SDK item.
struct Item<T>(T);

macro_rules! item {
    ($trait:ident, $method:ident, $request:ty, $answer:ty, $($t:ty),+) => {$(
        impl $trait for Item<$t> {
            fn $method(&self, request: &$request) -> Result<$answer, Error> {
                self.0.run(request).map_err(Error::from)
            }
        }
    )+};
}

item!(
    Oracle,
    solve,
    OracleRequest,
    OracleResponse,
    KnapsackDp,
    Dijkstra,
    Hungarian,
    SuccessiveShortestPaths,
    WagnerWhitin
);
item!(
    Separator,
    separate,
    SeparationRequest,
    Vec<Cut>,
    KnapsackCover,
    SubtourElimination,
    LotSizingLs
);
item!(Pricer, price, PricingRequest, PricingResponse, FlowPaths);

fn get(table: &HashMap<&Elem, f64>, key: &Elem, what: &str) -> Result<f64, String> {
    table
        .get(key)
        .copied()
        .ok_or_else(|| format!("{what} has no entry {key}"))
}

fn bounds_of<'a>(
    ports: &'a super::PortBounds,
    port: &str,
) -> Result<&'a HashMap<Elem, (f64, f64)>, String> {
    ports
        .get(port)
        .ok_or_else(|| format!("no bounds for port {port}"))
}

fn bound(bounds: &HashMap<Elem, (f64, f64)>, key: &Elem) -> (f64, f64) {
    bounds
        .get(key)
        .copied()
        .unwrap_or((f64::NEG_INFINITY, f64::INFINITY))
}

fn pair(elem: &Elem) -> Result<(Elem, Elem), String> {
    match elem {
        Elem::Tuple(parts) if parts.len() == 2 => Ok((parts[0].clone(), parts[1].clone())),
        other => Err(format!("{other} is not an arc (tail, head)")),
    }
}

fn scalar_port(value: f64) -> HashMap<Elem, f64> {
    HashMap::from([(Elem::unit(), value)])
}

fn ports(entries: Vec<(&str, HashMap<Elem, f64>)>) -> PortValues {
    entries
        .into_iter()
        .map(|(n, v)| (n.to_owned(), v))
        .collect()
}

/// The cost's `float` view in Python: a value that is a whole number.
fn is_integral(v: f64) -> bool {
    v.is_finite() && v.fract() == 0.0
}

// ---------------------------------------------------------------------- knapsack DP ------------

/// 0/1 knapsack by dynamic programming over the capacity.
pub struct KnapsackDp;

impl KnapsackDp {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    /// Answer the request.
    ///
    /// # Errors
    /// When the inputs are not this structure's.
    pub fn run(&self, request: &OracleRequest) -> Result<OracleResponse, String> {
        let inputs = &request.inputs;
        let items = inputs.set("items")?;
        let (value, weight) = (inputs.table("value")?, inputs.table("weight")?);
        let capacity = inputs.scalar("capacity")?.floor();
        let bounds = bounds_of(&request.ports, "pick")?;
        for i in items {
            let w = get(&weight, i, "weight")?;
            if w < 0.0 || !is_integral(w) {
                return Ok(OracleResponse::inapplicable(
                    "weights must be non-negative integers",
                ));
            }
        }
        let forced: Vec<&Elem> = items.iter().filter(|i| bound(bounds, i).0 > ON).collect();
        let free: Vec<&Elem> = items
            .iter()
            .filter(|i| {
                let (lo, hi) = bound(bounds, i);
                hi > ON && lo <= ON
            })
            .collect();
        let forced_weight: f64 = forced.iter().map(|i| weight[*i]).sum();
        let room = capacity - forced_weight;
        if room < 0.0 {
            return Ok(OracleResponse::infeasible(
                "the forced items exceed the capacity",
            ));
        }
        let room = room as usize;
        // best[k][c]: the most value from the first k free items within capacity c.
        let mut best: Vec<Vec<f64>> = vec![vec![0.0; room + 1]];
        for i in &free {
            let (w, v) = (weight[*i] as usize, get(&value, i, "value")?);
            let row = best.last().expect("one row at least");
            let next = (0..=room)
                .map(|c| {
                    if c >= w {
                        row[c].max(row[c - w] + v)
                    } else {
                        row[c]
                    }
                })
                .collect();
            best.push(next);
        }
        let mut chosen: HashSet<&Elem> = forced.iter().copied().collect();
        let mut c = room;
        for k in (1..=free.len()).rev() {
            if best[k][c] != best[k - 1][c] {
                chosen.insert(free[k - 1]);
                c -= weight[free[k - 1]] as usize;
            }
        }
        let picks = items
            .iter()
            .map(|i| (i.clone(), if chosen.contains(i) { 1.0 } else { 0.0 }))
            .collect();
        let mut total = 0.0;
        for i in items {
            if chosen.contains(i) {
                total += get(&value, i, "value")?;
            }
        }
        Ok(OracleResponse::optimal(ports(vec![
            ("pick", picks),
            ("total", scalar_port(total)),
        ])))
    }
}

// ---------------------------------------------------------------------- Dijkstra ---------------

#[derive(PartialEq)]
struct Queued(f64, u64, usize);

impl Eq for Queued {}

impl Ord for Queued {
    fn cmp(&self, other: &Self) -> Ordering {
        // A min-heap on (distance, tick): BinaryHeap is a max-heap, so compare reversed.
        other
            .0
            .total_cmp(&self.0)
            .then_with(|| other.1.cmp(&self.1))
    }
}

impl PartialOrd for Queued {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Shortest path with non-negative lengths.
pub struct Dijkstra;

impl Dijkstra {
    /// Answer the request.
    ///
    /// # Errors
    /// When the inputs are not this structure's.
    pub fn run(&self, request: &OracleRequest) -> Result<OracleResponse, String> {
        let inputs = &request.inputs;
        let arcs = inputs.set("arcs")?;
        let length = inputs.table("length")?;
        let [source] = inputs.set("source")? else {
            return Err("a shortest path has one source".into());
        };
        let [sink] = inputs.set("sink")? else {
            return Err("a shortest path has one sink".into());
        };
        let bounds = bounds_of(&request.ports, "use")?;
        if arcs.iter().any(|a| bound(bounds, a).0 > ON) {
            return Ok(OracleResponse::inapplicable(
                "an arc is forced; a shortest path cannot",
            ));
        }
        for a in arcs {
            if get(&length, a, "length")? < 0.0 {
                return Ok(OracleResponse::inapplicable("a negative length"));
            }
        }
        // Nodes numbered as first seen, the source first.
        let mut index: HashMap<Elem, usize> = HashMap::from([(source.clone(), 0)]);
        let mut names: Vec<Elem> = vec![source.clone()];
        let mut out: Vec<Vec<usize>> = vec![Vec::new()];
        let mut ends: Vec<(usize, usize)> = Vec::with_capacity(arcs.len());
        for a in arcs {
            let (tail, head) = pair(a)?;
            let mut id = |n: Elem, names: &mut Vec<Elem>, out: &mut Vec<Vec<usize>>| {
                *index.entry(n.clone()).or_insert_with(|| {
                    names.push(n);
                    out.push(Vec::new());
                    names.len() - 1
                })
            };
            let t = id(tail, &mut names, &mut out);
            let h = id(head, &mut names, &mut out);
            ends.push((t, h));
        }
        for (k, a) in arcs.iter().enumerate() {
            if bound(bounds, a).1 > ON {
                out[ends[k].0].push(k);
            }
        }
        let n = names.len();
        let mut dist: Vec<Option<f64>> = vec![None; n];
        let mut via: Vec<Option<usize>> = vec![None; n];
        let mut done = vec![false; n];
        dist[0] = Some(0.0);
        let mut heap = BinaryHeap::from([Queued(0.0, 0, 0)]);
        let mut tick = 1u64;
        while let Some(Queued(d, _, node)) = heap.pop() {
            if done[node] {
                continue;
            }
            done[node] = true;
            for &k in &out[node] {
                let head = ends[k].1;
                let nd = d + length[&arcs[k]];
                if dist[head].is_none_or(|old| nd < old) {
                    dist[head] = Some(nd);
                    via[head] = Some(k);
                    heap.push(Queued(nd, tick, head));
                    tick += 1;
                }
            }
        }
        let Some(&sink_at) = index.get(sink) else {
            return Ok(OracleResponse::infeasible("the sink is unreachable"));
        };
        let Some(total) = dist[sink_at] else {
            return Ok(OracleResponse::infeasible("the sink is unreachable"));
        };
        let mut path: HashSet<usize> = HashSet::new();
        let mut node = sink_at;
        while node != 0 {
            let k = via[node].expect("a reached node has a predecessor");
            path.insert(k);
            node = ends[k].0;
        }
        let used = arcs
            .iter()
            .enumerate()
            .map(|(k, a)| (a.clone(), if path.contains(&k) { 1.0 } else { 0.0 }))
            .collect();
        Ok(OracleResponse::optimal(ports(vec![
            ("use", used),
            ("total", scalar_port(total)),
        ])))
    }
}

// ---------------------------------------------------------------------- Hungarian --------------

/// Assignment by the Hungarian method.
pub struct Hungarian;

impl Hungarian {
    /// Answer the request.
    ///
    /// # Errors
    /// When the inputs are not this structure's.
    pub fn run(&self, request: &OracleRequest) -> Result<OracleResponse, String> {
        let inputs = &request.inputs;
        let (workers, jobs) = (inputs.set("workers")?, inputs.set("jobs")?);
        let pairs: HashSet<&Elem> = inputs.set("pairs")?.iter().collect();
        let cost = inputs.table("cost")?;
        let bounds = bounds_of(&request.ports, "assign")?;
        let n = workers.len();
        if jobs.len() != n {
            return Ok(OracleResponse::inapplicable("the assignment is not square"));
        }
        let key = |w: &Elem, j: &Elem| Elem::Tuple(Arc::from(vec![w.clone(), j.clone()]));
        let mut matrix = vec![vec![f64::INFINITY; n]; n];
        for (r, w) in workers.iter().enumerate() {
            for (c, j) in jobs.iter().enumerate() {
                let k = key(w, j);
                if pairs.contains(&k) {
                    matrix[r][c] = get(&cost, &k, "cost")?;
                }
            }
        }
        for (r, w) in workers.iter().enumerate() {
            for (c, j) in jobs.iter().enumerate() {
                let k = key(w, j);
                if !pairs.contains(&k) {
                    continue;
                }
                let (lo, hi) = bound(bounds, &k);
                if hi < ON {
                    matrix[r][c] = f64::INFINITY;
                }
                if lo > ON {
                    // Forced: nothing else in its row or column.
                    for (other, cell) in matrix[r].iter_mut().enumerate() {
                        if other != c {
                            *cell = f64::INFINITY;
                        }
                    }
                    for (other, row) in matrix.iter_mut().enumerate() {
                        if other != r {
                            row[c] = f64::INFINITY;
                        }
                    }
                }
            }
        }
        let Some(matched) = hungarian(&matrix) else {
            return Ok(OracleResponse::infeasible(
                "no assignment respects the bounds",
            ));
        };
        let mut assign: HashMap<Elem, f64> = pairs.iter().map(|p| ((*p).clone(), 0.0)).collect();
        let mut total = 0.0;
        for (r, &c) in matched.iter().enumerate() {
            let k = key(&workers[r], &jobs[c]);
            total += get(&cost, &k, "cost")?;
            assign.insert(k, 1.0);
        }
        Ok(OracleResponse::optimal(ports(vec![
            ("assign", assign),
            ("total", scalar_port(total)),
        ])))
    }
}

/// Minimum-cost perfect matching of a square matrix (rows → columns); `None` if every perfect
/// matching uses an infinite entry. Potentials keep reduced costs non-negative.
fn hungarian(matrix: &[Vec<f64>]) -> Option<Vec<usize>> {
    let n = matrix.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let inf = f64::INFINITY;
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let mut owner = vec![0usize; n + 1]; // owner[col] = row matched to col (1-based; 0 = none)
    let mut way = vec![0usize; n + 1];
    for row in 1..=n {
        owner[0] = row;
        let mut col0 = 0usize;
        let mut minv = vec![inf; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[col0] = true;
            let r0 = owner[col0];
            let (mut delta, mut col1) = (inf, 0usize);
            for col in 1..=n {
                if used[col] {
                    continue;
                }
                let cur = matrix[r0 - 1][col - 1] - u[r0] - v[col];
                if cur < minv[col] {
                    minv[col] = cur;
                    way[col] = col0;
                }
                if minv[col] < delta {
                    delta = minv[col];
                    col1 = col;
                }
            }
            if delta == inf {
                return None;
            }
            for col in 0..=n {
                if used[col] {
                    u[owner[col]] += delta;
                    v[col] -= delta;
                } else {
                    minv[col] -= delta;
                }
            }
            col0 = col1;
            if owner[col0] == 0 {
                break;
            }
        }
        while col0 != 0 {
            let col1 = way[col0];
            owner[col0] = owner[col1];
            col0 = col1;
        }
    }
    let mut matched = vec![0usize; n];
    for col in 1..=n {
        matched[owner[col] - 1] = col - 1;
    }
    Some(matched)
}

// ---------------------------------------------------------------------- min-cost flow ----------

/// Min-cost flow by successive shortest paths.
pub struct SuccessiveShortestPaths;

impl SuccessiveShortestPaths {
    /// Answer the request.
    ///
    /// # Errors
    /// When the inputs are not this structure's.
    pub fn run(&self, request: &OracleRequest) -> Result<OracleResponse, String> {
        let inputs = &request.inputs;
        let nodes = inputs.set("nodes")?;
        let arcs = inputs.set("arcs")?;
        let (cost, balance) = (inputs.table("cost")?, inputs.table("balance")?);
        let capacity = inputs.table("capacity")?;
        let bounds = bounds_of(&request.ports, "flow")?;
        let at: HashMap<&Elem, usize> = nodes.iter().enumerate().map(|(k, n)| (n, k)).collect();
        // Formulation: inflow - outflow = balance, so a node's supply is -balance. Arc lower
        // bounds are shipped first; what remains is a flow problem on the residual capacities.
        let mut supply: Vec<f64> = nodes
            .iter()
            .map(|n| get(&balance, n, "balance").map(|b| -b))
            .collect::<Result<_, _>>()?;
        let mut ends = Vec::with_capacity(arcs.len());
        for a in arcs {
            let (tail, head) = pair(a)?;
            let (Some(&t), Some(&h)) = (at.get(&tail), at.get(&head)) else {
                return Err(format!("arc {a} leaves the nodes"));
            };
            ends.push((t, h));
        }
        let mut flow: Vec<f64> = arcs.iter().map(|a| bound(bounds, a).0).collect();
        for (k, &(t, h)) in ends.iter().enumerate() {
            supply[t] -= flow[k];
            supply[h] += flow[k];
        }
        if supply.iter().sum::<f64>().abs() > 1e-9 {
            return Ok(OracleResponse::infeasible(
                "supplies and demands do not balance",
            ));
        }
        let mut upper = Vec::with_capacity(arcs.len());
        for a in arcs {
            let (lo, hi) = bound(bounds, a);
            upper.push(get(&capacity, a, "capacity")?.min(hi) - lo);
        }
        if upper.iter().any(|&u| u < -1e-12) {
            return Ok(OracleResponse::infeasible("an arc's bounds are crossed"));
        }
        let costs: Vec<f64> = arcs
            .iter()
            .map(|a| get(&cost, a, "cost"))
            .collect::<Result<_, _>>()?;
        let mut extra = vec![0.0; arcs.len()];
        loop {
            let sources: Vec<usize> = (0..nodes.len()).filter(|&n| supply[n] > 1e-12).collect();
            if sources.is_empty() {
                break;
            }
            let Some((start, steps, end)) = cheapest_path(
                nodes.len(),
                &ends,
                &costs,
                &upper,
                &extra,
                &sources,
                &supply,
            ) else {
                return Ok(OracleResponse::infeasible(
                    "some supply cannot reach a demand",
                ));
            };
            let mut room = supply[start].min(-supply[end]);
            for &(k, forward) in &steps {
                room = room.min(if forward {
                    upper[k] - extra[k]
                } else {
                    extra[k]
                });
            }
            for &(k, forward) in &steps {
                extra[k] += if forward { room } else { -room };
            }
            supply[start] -= room;
            supply[end] += room;
        }
        for k in 0..arcs.len() {
            flow[k] += extra[k];
        }
        let total: f64 = (0..arcs.len()).map(|k| costs[k] * flow[k]).sum();
        let flows = arcs.iter().cloned().zip(flow).collect();
        Ok(OracleResponse::optimal(ports(vec![
            ("flow", flows),
            ("total", scalar_port(total)),
        ])))
    }
}

/// A path through the residual graph: `(source, [(arc, forward?)], sink)`.
type Path = (usize, Vec<(usize, bool)>, usize);

/// Bellman-Ford over the residual graph from every source at once: the cheapest path to a node
/// with unmet demand, or `None`.
fn cheapest_path(
    n: usize,
    ends: &[(usize, usize)],
    cost: &[f64],
    upper: &[f64],
    extra: &[f64],
    sources: &[usize],
    supply: &[f64],
) -> Option<Path> {
    let mut dist = vec![f64::INFINITY; n];
    let mut via: Vec<Option<(usize, bool)>> = vec![None; n];
    for &s in sources {
        dist[s] = 0.0;
    }
    for _ in 0..n {
        let mut changed = false;
        for (k, &(tail, head)) in ends.iter().enumerate() {
            if upper[k] - extra[k] > 1e-12 && dist[tail] + cost[k] < dist[head] - 1e-12 {
                dist[head] = dist[tail] + cost[k];
                via[head] = Some((k, true));
                changed = true;
            }
            if extra[k] > 1e-12 && dist[head] - cost[k] < dist[tail] - 1e-12 {
                dist[tail] = dist[head] - cost[k];
                via[tail] = Some((k, false));
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // The cheapest reachable demand; the first of equals, as Python's min.
    let mut end: Option<usize> = None;
    for node in 0..n {
        if supply[node] < -1e-12
            && dist[node] < f64::INFINITY
            && end.is_none_or(|e| dist[node] < dist[e])
        {
            end = Some(node);
        }
    }
    let end = end?;
    let mut steps = Vec::new();
    let (mut node, mut seen) = (end, HashSet::from([end]));
    while let Some((k, forward)) = via[node] {
        steps.push((k, forward));
        node = if forward { ends[k].0 } else { ends[k].1 };
        if !seen.insert(node) {
            return None; // a residual cycle: the costs admit no shortest path
        }
    }
    if supply[node] <= 1e-12 {
        return None;
    }
    steps.reverse();
    Some((node, steps, end))
}

// ---------------------------------------------------------------------- lot sizing -------------

/// The periods of a lot-sizing instance, in order.
fn by_rank(inputs: &super::Inputs) -> Result<Vec<Elem>, String> {
    let rank = inputs.table("rank")?;
    let mut periods = inputs.set("periods")?.to_vec();
    let mut keyed = Vec::with_capacity(periods.len());
    for t in periods.drain(..) {
        keyed.push((get(&rank, &t, "rank")?, t));
    }
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(keyed.into_iter().map(|(_, t)| t).collect())
}

/// Uncapacitated lot sizing: some optimum makes, in each period that makes anything, exactly the
/// demand of that period and of the periods up to the next one that makes (zero stock in). So the
/// cheapest plan for periods `1..j` ends with one run made in some `i ≤ j`, and the dynamic
/// program tries every `i`.
pub struct WagnerWhitin;

impl WagnerWhitin {
    #[allow(clippy::too_many_lines)]
    /// Answer the request.
    ///
    /// # Errors
    /// When the inputs are not this structure's.
    pub fn run(&self, request: &OracleRequest) -> Result<OracleResponse, String> {
        let inputs = &request.inputs;
        let periods = by_rank(inputs)?;
        let (demand, setup) = (inputs.table("demand")?, inputs.table("setup")?);
        let (hold, unit) = (inputs.table("hold")?, inputs.table("unit")?);
        if inputs.table("capacity")?.values().any(|c| c.is_finite()) {
            return Ok(OracleResponse::inapplicable("a capacity is finite"));
        }
        let d: Vec<f64> = periods
            .iter()
            .map(|t| get(&demand, t, "demand"))
            .collect::<Result<_, _>>()?;
        if d.iter().any(|&v| v < 0.0) {
            return Ok(OracleResponse::inapplicable("a demand is negative"));
        }
        let n = periods.len();
        // after[j]: the demand of periods j.. to the end — the most period j can usefully make.
        let mut after = vec![0.0; n + 1];
        for j in (0..n).rev() {
            after[j] = after[j + 1] + d[j];
        }
        let on_bounds = bounds_of(&request.ports, "on")?;
        let make_bounds = bounds_of(&request.ports, "make")?;
        for (j, t) in periods.iter().enumerate() {
            let (lo, hi) = bound(make_bounds, t);
            if lo > 1e-9 || hi < after[j] - 1e-9 {
                return Ok(OracleResponse::inapplicable(&format!(
                    "make[{t}] is bounded"
                )));
            }
        }
        let setups: Vec<f64> = periods
            .iter()
            .map(|t| get(&setup, t, "setup"))
            .collect::<Result<_, _>>()?;
        // A setup is paid anyway when forced on, and gladly when it pays us.
        let paid: Vec<bool> = periods
            .iter()
            .zip(&setups)
            .map(|(t, &s)| bound(on_bounds, t).0 > ON || s < 0.0)
            .collect();
        let barred: Vec<bool> = periods
            .iter()
            .map(|t| bound(on_bounds, t).1 <= ON)
            .collect();
        if paid.iter().zip(&barred).any(|(&p, &b)| p && b) {
            return Ok(OracleResponse::infeasible(
                "a setup is both forced and barred",
            ));
        }
        let holds: Vec<f64> = periods
            .iter()
            .map(|t| get(&hold, t, "hold"))
            .collect::<Result<_, _>>()?;
        let units: Vec<f64> = periods
            .iter()
            .map(|t| get(&unit, t, "unit"))
            .collect::<Result<_, _>>()?;
        // best[j]: the cheapest plan for the first j periods, leaving no stock after period j.
        let mut best = vec![f64::INFINITY; n + 1];
        best[0] = 0.0;
        let mut start: Vec<Option<usize>> = vec![None; n + 1];
        for j in 1..=n {
            if d[j - 1] == 0.0 && best[j - 1] < best[j] {
                best[j] = best[j - 1];
                start[j] = None; // nothing to make for period j
            }
            let mut carried = 0.0; // holding cost of the run i..j, built backwards from i = j
            for i in (1..=j).rev() {
                if i < j {
                    // Growing the run back to i carries periods i+1..j's demand through period i.
                    carried += holds[i - 1] * (after[i] - after[j]);
                }
                if barred[i - 1] {
                    continue;
                }
                let amount = after[i - 1] - after[j];
                let setup_cost = if paid[i - 1] { 0.0 } else { setups[i - 1] };
                let run = best[i - 1] + setup_cost + units[i - 1] * amount + carried;
                if run < best[j] - 1e-12 {
                    best[j] = run;
                    start[j] = Some(i);
                }
            }
        }
        if best[n].is_infinite() {
            return Ok(OracleResponse::infeasible(
                "some demand cannot be made in time",
            ));
        }
        let mut make = vec![0.0; n];
        let mut j = n;
        while j > 0 {
            match start[j] {
                None => j -= 1,
                Some(i) => {
                    make[i - 1] = after[i - 1] - after[j];
                    j = i - 1;
                }
            }
        }
        let on: Vec<f64> = (0..n)
            .map(|k| if paid[k] || make[k] > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let mut cost = HashMap::with_capacity(n);
        let mut stock = 0.0;
        for k in 0..n {
            stock += make[k] - d[k];
            cost.insert(
                periods[k].clone(),
                setups[k] * on[k] + units[k] * make[k] + holds[k] * stock,
            );
        }
        let make_port = periods.iter().cloned().zip(make).collect();
        let on_port = periods.iter().cloned().zip(on).collect();
        Ok(OracleResponse::optimal(ports(vec![
            ("make", make_port),
            ("on", on_port),
            ("cost", cost),
        ])))
    }
}

// ---------------------------------------------------------------------- separators -------------

fn point_of<'a>(point: &'a PortValues, port: &str) -> Option<&'a HashMap<Elem, f64>> {
    point.get(port)
}

fn at(values: Option<&HashMap<Elem, f64>>, key: &Elem) -> f64 {
    values.and_then(|v| v.get(key)).copied().unwrap_or(0.0)
}

/// Cover inequalities `Σ_{i∈C} pick_i ≤ |C| - 1`.
pub struct KnapsackCover;

impl KnapsackCover {
    #[allow(clippy::cast_precision_loss)]
    /// Answer the request.
    ///
    /// # Errors
    /// When the inputs are not this structure's.
    pub fn run(&self, request: &SeparationRequest) -> Result<Vec<Cut>, String> {
        let inputs = &request.inputs;
        let items = inputs.set("items")?;
        let weight = inputs.table("weight")?;
        let capacity = inputs.scalar("capacity")?;
        let x = point_of(&request.point, "pick");
        let mut total = 0.0;
        for i in items {
            total += get(&weight, i, "weight")?;
        }
        if total <= capacity {
            return Ok(Vec::new());
        }
        // Greedy: the items the point most nearly takes, heaviest first on ties, until they
        // overflow the capacity — then drop what the cover does not need.
        let mut order: Vec<&Elem> = items.iter().collect();
        order.sort_by(|a, b| {
            (1.0 - at(x, a))
                .total_cmp(&(1.0 - at(x, b)))
                .then((-weight[*a]).total_cmp(&-weight[*b]))
        });
        let mut cover: Vec<&Elem> = Vec::new();
        let mut load = 0.0;
        for i in order {
            cover.push(i);
            load += weight[i];
            if load > capacity {
                break;
            }
        }
        let mut by_value = cover.clone();
        by_value.sort_by(|a, b| at(x, a).total_cmp(&at(x, b)));
        for i in by_value {
            if load - weight[i] > capacity {
                cover.retain(|c| *c != i);
                load -= weight[i];
            }
        }
        let cut = Cut {
            coeffs: cover
                .iter()
                .map(|i| ("pick".to_owned(), (*i).clone(), 1.0))
                .collect(),
            lo: f64::NEG_INFINITY,
            hi: (cover.len() as f64) - 1.0,
        };
        Ok(if cut.violation(&request.point) > 1e-9 {
            vec![cut]
        } else {
            Vec::new()
        })
    }
}

/// `Σ_{a leaving S} use_a ≥ 1` for every subtour `S` of the point.
pub struct SubtourElimination;

impl SubtourElimination {
    /// Answer the request.
    ///
    /// # Errors
    /// When the inputs are not this structure's.
    pub fn run(&self, request: &SeparationRequest) -> Result<Vec<Cut>, String> {
        let nodes = request.inputs.set("nodes")?;
        let arcs = request.inputs.set("arcs")?;
        let used = point_of(&request.point, "use");
        let at_node: HashMap<&Elem, usize> =
            nodes.iter().enumerate().map(|(k, n)| (n, k)).collect();
        let mut parent: Vec<usize> = (0..nodes.len()).collect();
        fn root(parent: &mut [usize], mut n: usize) -> usize {
            while parent[n] != n {
                parent[n] = parent[parent[n]];
                n = parent[n];
            }
            n
        }
        let mut ends = Vec::with_capacity(arcs.len());
        for a in arcs {
            let (tail, head) = pair(a)?;
            let (Some(&t), Some(&h)) = (at_node.get(&tail), at_node.get(&head)) else {
                return Err(format!("arc {a} leaves the nodes"));
            };
            ends.push((t, h));
        }
        for (k, a) in arcs.iter().enumerate() {
            if at(used, a) > ON {
                let (t, h) = ends[k];
                let (rt, rh) = (root(&mut parent, t), root(&mut parent, h));
                parent[rt] = rh;
            }
        }
        // Groups in the order their first member appears, as Python's dict of roots.
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for n in 0..nodes.len() {
            let r = root(&mut parent, n);
            match groups.iter_mut().find(|(g, _)| *g == r) {
                Some((_, members)) => members.push(n),
                None => groups.push((r, vec![n])),
            }
        }
        if groups.len() <= 1 {
            return Ok(Vec::new());
        }
        let mut cuts = Vec::with_capacity(groups.len());
        for (_, members) in &groups {
            let inside: HashSet<usize> = members.iter().copied().collect();
            let leaving = arcs
                .iter()
                .enumerate()
                .filter(|(k, _)| inside.contains(&ends[*k].0) && !inside.contains(&ends[*k].1))
                .map(|(_, a)| ("use".to_owned(), a.clone(), 1.0))
                .collect();
            cuts.push(Cut {
                coeffs: leaving,
                lo: 1.0,
                hi: f64::INFINITY,
            });
        }
        Ok(cuts)
    }
}

/// The `(l, S)` inequalities of uncapacitated lot sizing.
///
/// For each period `l` and `S` a set of periods up to `l`, with `d(t, l)` the demand of periods
/// `t..l`: what `S` makes is at most `Σ_{t∈S} d(t, l)·on_t` plus the stock after `l`. The stock is
/// `Σ_{u≤l} make_u - d(1, l)`, so over the ports the inequality reads `Σ_{t∈S} d(t, l)·on_t +
/// Σ_{u≤l, u∉S} make_u ≥ d(1, l)`. For each `l` the most violated `S` takes every `t` with
/// `make_t > d(t, l)·on_t`.
pub struct LotSizingLs;

impl LotSizingLs {
    /// Answer the request.
    ///
    /// # Errors
    /// When the inputs are not this structure's.
    pub fn run(&self, request: &SeparationRequest) -> Result<Vec<Cut>, String> {
        let periods = by_rank(&request.inputs)?;
        let demand = request.inputs.table("demand")?;
        let (make, on) = (
            point_of(&request.point, "make"),
            point_of(&request.point, "on"),
        );
        let mut cuts = Vec::new();
        for last in 0..periods.len() {
            let upto = &periods[..=last];
            let mut reach = Vec::with_capacity(upto.len());
            for k in 0..upto.len() {
                let mut sum = 0.0;
                for u in &upto[k..] {
                    sum += get(&demand, u, "demand")?;
                }
                reach.push(sum);
            }
            let coeffs = upto
                .iter()
                .zip(&reach)
                .map(|(t, &r)| {
                    if at(make, t) > r * at(on, t) {
                        ("on".to_owned(), t.clone(), r)
                    } else {
                        ("make".to_owned(), t.clone(), 1.0)
                    }
                })
                .collect();
            let cut = Cut {
                coeffs,
                lo: reach[0],
                hi: f64::INFINITY,
            };
            if cut.violation(&request.point) > 1e-9 {
                cuts.push(cut);
            }
        }
        Ok(cuts)
    }
}

// ---------------------------------------------------------------------- pricer -----------------

/// Paths and cycles for `NetworkFlow.path_based`.
///
/// A path column from `s` to `t` has coefficient `-1` in `link[a]` for each of its arcs, `-1` in
/// `conserve[s]` and `+1` in `conserve[t]`; a cycle has only its `link` coefficients. With `y` the
/// duals, a column improves the relaxation when its coefficients weigh the duals positively: a
/// path when `Σ_{a∈p} y_link[a] + y_conserve[s] - y_conserve[t]` is negative, a cycle when
/// `Σ_{a∈C} y_link[a]` is. Bellman-Ford from every node over the lengths `y_link` finds the
/// shortest path to every other node, or a negative cycle.
pub struct FlowPaths;

impl FlowPaths {
    /// Answer the request.
    ///
    /// # Errors
    /// When the inputs are not this structure's.
    pub fn run(&self, request: &PricingRequest) -> Result<PricingResponse, String> {
        let nodes = request.inputs.set("nodes")?;
        let arcs = request.inputs.set("arcs")?;
        let empty = HashMap::new();
        let link = request.duals.get("link").unwrap_or(&empty);
        let conserve = request.duals.get("conserve").unwrap_or(&empty);
        let at_node: HashMap<&Elem, usize> =
            nodes.iter().enumerate().map(|(k, n)| (n, k)).collect();
        let mut ends = Vec::with_capacity(arcs.len());
        for a in arcs {
            let (tail, head) = pair(a)?;
            let (Some(&t), Some(&h)) = (at_node.get(&tail), at_node.get(&head)) else {
                return Err(format!("arc {a} leaves the nodes"));
            };
            ends.push((t, h));
        }
        let length: Vec<f64> = arcs
            .iter()
            .map(|a| link.get(a).copied().unwrap_or(0.0))
            .collect();
        let known: HashSet<&Elem> = request
            .members
            .get("paths")
            .map(|m| m.iter().collect())
            .unwrap_or_default();
        // Found walks by name, in the order found.
        let mut found: Vec<(String, Vec<usize>)> = Vec::new();
        let mut names: HashSet<String> = HashSet::new();
        let label = |walk: &[usize]| {
            walk.iter()
                .map(|&n| nodes[n].to_string())
                .collect::<Vec<_>>()
                .join(">")
        };
        for source in 0..nodes.len() {
            let (dist, before, cycle) = bellman_ford(nodes.len(), &ends, &length, source);
            if let Some(cycle) = cycle {
                let name = label(&cycle);
                if names.insert(name.clone()) {
                    found.push((name, cycle));
                }
                continue;
            }
            for (sink, &reach) in dist.iter().enumerate() {
                if sink == source || !reach.is_finite() {
                    continue;
                }
                let dual = |n: usize| conserve.get(&nodes[n]).copied().unwrap_or(0.0);
                let reduced = reach + dual(source) - dual(sink);
                if reduced < -1e-9 {
                    let mut walk = vec![sink];
                    while *walk.last().expect("non-empty") != source {
                        let last = *walk.last().expect("non-empty");
                        walk.push(before[last].expect("a reached node has a predecessor"));
                    }
                    walk.reverse();
                    let name = label(&walk);
                    if names.insert(name.clone()) {
                        found.push((name, walk));
                    }
                }
            }
        }
        let text = |s: &str| Elem::Text(Arc::from(s));
        let triple = |a: Elem, b: Elem, c: Elem| Elem::Tuple(Arc::from(vec![a, b, c]));
        let (mut paths, mut uses, mut path_ends) = (Vec::new(), Vec::new(), Vec::new());
        for (name, walk) in found {
            let id = text(&name);
            if known.contains(&id) {
                continue;
            }
            for step in walk.windows(2) {
                uses.push(triple(
                    id.clone(),
                    nodes[step[0]].clone(),
                    nodes[step[1]].clone(),
                ));
            }
            path_ends.push(triple(
                id.clone(),
                nodes[walk[0]].clone(),
                nodes[*walk.last().expect("non-empty")].clone(),
            ));
            paths.push(id);
        }
        Ok(PricingResponse {
            members: vec![
                ("paths".to_owned(), paths),
                ("uses".to_owned(), uses),
                ("ends".to_owned(), path_ends),
            ],
        })
    }
}

/// Shortest distances from `source` and each node's predecessor — or a negative cycle reachable
/// from it, as the closed walk of its nodes (first node repeated last).
#[allow(clippy::type_complexity)]
fn bellman_ford(
    n: usize,
    ends: &[(usize, usize)],
    length: &[f64],
    source: usize,
) -> (Vec<f64>, Vec<Option<usize>>, Option<Vec<usize>>) {
    let mut dist = vec![f64::INFINITY; n];
    let mut before: Vec<Option<usize>> = vec![None; n];
    dist[source] = 0.0;
    let mut changed: Option<usize> = None;
    for _ in 0..n {
        changed = None;
        for (k, &(tail, head)) in ends.iter().enumerate() {
            if dist[tail].is_finite() && dist[tail] + length[k] < dist[head] - 1e-12 {
                dist[head] = dist[tail] + length[k];
                before[head] = Some(tail);
                changed = Some(head);
            }
        }
        if changed.is_none() {
            return (dist, before, None);
        }
    }
    // Still improving after n rounds: walking back n steps lands on a cycle.
    let mut node = changed.expect("still changing");
    for _ in 0..n {
        node = before[node].expect("a relaxed node has a predecessor");
    }
    let mut cycle = vec![node];
    loop {
        let next = before[*cycle.last().expect("non-empty")].expect("on a cycle");
        cycle.push(next);
        if next == node {
            break;
        }
    }
    cycle.reverse();
    (dist, before, Some(cycle))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::form::modeling::algorithms::{Inputs, OracleStatus, PortBounds};
    use crate::form::modeling::bind::InputValue;

    fn text(s: &str) -> Elem {
        Elem::Text(Arc::from(s))
    }

    fn arc(t: &str, h: &str) -> Elem {
        Elem::Tuple(Arc::from(vec![text(t), text(h)]))
    }

    fn inputs(entries: Vec<(&str, InputValue)>) -> Inputs {
        Inputs(
            entries
                .into_iter()
                .map(|(n, v)| (n.to_owned(), v))
                .collect(),
        )
    }

    fn table(entries: &[(Elem, f64)]) -> InputValue {
        InputValue::Table(entries.to_vec())
    }

    fn open(port: &str, keys: &[Elem], hi: f64) -> PortBounds {
        HashMap::from([(
            port.to_owned(),
            keys.iter().map(|k| (k.clone(), (0.0, hi))).collect(),
        )])
    }

    fn knapsack(capacity: f64) -> (Vec<Elem>, Inputs) {
        let items: Vec<Elem> = ["a", "b", "c", "d"].iter().map(|s| text(s)).collect();
        let values = [10.0, 13.0, 7.0, 8.0];
        let weights = [5.0, 7.0, 3.0, 4.0];
        let inputs = inputs(vec![
            ("items", InputValue::Set(items.clone())),
            (
                "value",
                table(&items.iter().cloned().zip(values).collect::<Vec<_>>()),
            ),
            (
                "weight",
                table(&items.iter().cloned().zip(weights).collect::<Vec<_>>()),
            ),
            ("capacity", InputValue::Number(Some(capacity))),
        ]);
        (items, inputs)
    }

    #[test]
    fn knapsack_dp_finds_the_enumerated_optimum() {
        let (items, inputs) = knapsack(11.0);
        let request = OracleRequest {
            structure: "Knapsack".into(),
            inputs,
            ports: open("pick", &items, 1.0),
        };
        let answer = KnapsackDp.run(&request).expect("runs");
        assert_eq!(answer.status, OracleStatus::Optimal);
        // By enumeration of the subsets within weight 11: {b, d} = 21 is best ({b, c} = 20,
        // {a, d} = 18, {a, c} = 17, {c, d} = 15).
        let total = answer.ports["total"][&Elem::unit()];
        assert!((total - 21.0).abs() < 1e-12, "{total}");
        assert_eq!(answer.ports["pick"][&text("b")], 1.0);
        assert_eq!(answer.ports["pick"][&text("d")], 1.0);
    }

    #[test]
    fn knapsack_dp_honours_a_forced_item_and_refuses_too_much() {
        let (items, inputs) = knapsack(11.0);
        let mut ports = open("pick", &items, 1.0);
        ports
            .get_mut("pick")
            .expect("pick")
            .insert(text("a"), (1.0, 1.0));
        let request = OracleRequest {
            structure: "Knapsack".into(),
            inputs: inputs.clone(),
            ports,
        };
        let answer = KnapsackDp.run(&request).expect("runs");
        assert_eq!(answer.ports["pick"][&text("a")], 1.0);
        let (_, small) = knapsack(4.0);
        let mut ports = open("pick", &items, 1.0);
        ports
            .get_mut("pick")
            .expect("pick")
            .insert(text("a"), (1.0, 1.0));
        let request = OracleRequest {
            structure: "Knapsack".into(),
            inputs: small,
            ports,
        };
        assert_eq!(
            KnapsackDp.run(&request).expect("runs").status,
            OracleStatus::Infeasible
        );
    }

    #[test]
    fn dijkstra_takes_the_shorter_way_round() {
        let arcs = vec![arc("s", "a"), arc("a", "t"), arc("s", "t")];
        let inputs = inputs(vec![
            ("arcs", InputValue::Set(arcs.clone())),
            (
                "length",
                table(&[
                    (arcs[0].clone(), 1.0),
                    (arcs[1].clone(), 1.0),
                    (arcs[2].clone(), 3.0),
                ]),
            ),
            ("source", InputValue::Set(vec![text("s")])),
            ("sink", InputValue::Set(vec![text("t")])),
        ]);
        let request = OracleRequest {
            structure: "ShortestPath".into(),
            inputs,
            ports: open("use", &arcs, 1.0),
        };
        let answer = Dijkstra.run(&request).expect("runs");
        assert_eq!(answer.ports["total"][&Elem::unit()], 2.0);
        assert_eq!(answer.ports["use"][&arcs[2]], 0.0);
    }

    #[test]
    fn hungarian_matches_the_enumerated_assignment() {
        let workers: Vec<Elem> = ["w1", "w2", "w3"].iter().map(|s| text(s)).collect();
        let jobs: Vec<Elem> = ["j1", "j2", "j3"].iter().map(|s| text(s)).collect();
        let cost = [[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]];
        let mut pairs = Vec::new();
        let mut costs = Vec::new();
        for (r, w) in workers.iter().enumerate() {
            for (c, j) in jobs.iter().enumerate() {
                let p = Elem::Tuple(Arc::from(vec![w.clone(), j.clone()]));
                pairs.push(p.clone());
                costs.push((p, cost[r][c]));
            }
        }
        let inputs = inputs(vec![
            ("workers", InputValue::Set(workers.clone())),
            ("jobs", InputValue::Set(jobs.clone())),
            ("pairs", InputValue::Set(pairs.clone())),
            ("cost", table(&costs)),
        ]);
        let request = OracleRequest {
            structure: "Assignment".into(),
            inputs,
            ports: open("assign", &pairs, 1.0),
        };
        let answer = Hungarian.run(&request).expect("runs");
        let mut best = f64::INFINITY;
        for p in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            best = best.min((0..3).map(|r| cost[r][p[r]]).sum());
        }
        assert_eq!(answer.ports["total"][&Elem::unit()], best);
    }

    #[test]
    fn successive_shortest_paths_ships_the_demand_cheaply() {
        let nodes: Vec<Elem> = ["a", "b", "c"].iter().map(|s| text(s)).collect();
        let arcs = vec![arc("a", "b"), arc("b", "c"), arc("a", "c")];
        let inputs = inputs(vec![
            ("nodes", InputValue::Set(nodes.clone())),
            ("arcs", InputValue::Set(arcs.clone())),
            (
                "cost",
                table(&[
                    (arcs[0].clone(), 1.0),
                    (arcs[1].clone(), 1.0),
                    (arcs[2].clone(), 3.0),
                ]),
            ),
            (
                "balance",
                table(&[
                    (nodes[0].clone(), -2.0),
                    (nodes[1].clone(), 0.0),
                    (nodes[2].clone(), 2.0),
                ]),
            ),
            (
                "capacity",
                table(&[
                    (arcs[0].clone(), 1.0),
                    (arcs[1].clone(), f64::INFINITY),
                    (arcs[2].clone(), f64::INFINITY),
                ]),
            ),
        ]);
        let request = OracleRequest {
            structure: "NetworkFlow".into(),
            inputs,
            ports: open("flow", &arcs, f64::INFINITY),
        };
        let answer = SuccessiveShortestPaths.run(&request).expect("runs");
        // One unit a→b→c (2), one a→c (3): 5.
        assert_eq!(answer.ports["total"][&Elem::unit()], 5.0);
    }

    #[test]
    fn knapsack_cover_cuts_a_fractional_point() {
        let (items, inputs) = knapsack(11.0);
        let point = HashMap::from([(
            "pick".to_owned(),
            items.iter().map(|i| (i.clone(), 0.75)).collect(),
        )]);
        let request = SeparationRequest {
            structure: "Knapsack".into(),
            inputs,
            point,
        };
        let cuts = KnapsackCover.run(&request).expect("runs");
        assert_eq!(cuts.len(), 1);
        assert!(cuts[0].violation(&request.point) > 1e-9);
    }

    #[test]
    fn a_cover_cut_holds_for_every_feasible_selection() {
        let (items, inputs) = knapsack(11.0);
        let weights = [5.0, 7.0, 3.0, 4.0];
        for seed in 0..20u32 {
            let point = HashMap::from([(
                "pick".to_owned(),
                items
                    .iter()
                    .enumerate()
                    .map(|(k, i)| (i.clone(), f64::from((seed * 7 + k as u32 * 3) % 10) / 10.0))
                    .collect(),
            )]);
            let request = SeparationRequest {
                structure: "Knapsack".into(),
                inputs: inputs.clone(),
                point,
            };
            for cut in KnapsackCover.run(&request).expect("runs") {
                for bits in 0..16u32 {
                    let chosen: Vec<f64> = (0..4).map(|k| f64::from((bits >> k) & 1)).collect();
                    let load: f64 = chosen.iter().zip(weights).map(|(c, w)| c * w).sum();
                    if load <= 11.0 {
                        let selection = HashMap::from([(
                            "pick".to_owned(),
                            items.iter().cloned().zip(chosen.iter().copied()).collect(),
                        )]);
                        assert_eq!(cut.violation(&selection), 0.0, "{cut:?} cuts {bits:b}");
                    }
                }
            }
        }
    }

    #[test]
    fn subtour_elimination_cuts_every_subtour() {
        let nodes: Vec<Elem> = ["a", "b", "c", "d"].iter().map(|s| text(s)).collect();
        let arcs = vec![
            arc("a", "b"),
            arc("b", "a"),
            arc("c", "d"),
            arc("d", "c"),
            arc("a", "c"),
        ];
        let point = HashMap::from([(
            "use".to_owned(),
            arcs.iter()
                .enumerate()
                .map(|(k, a)| (a.clone(), if k < 4 { 1.0 } else { 0.0 }))
                .collect(),
        )]);
        let request = SeparationRequest {
            structure: "Circuit".into(),
            inputs: inputs(vec![
                ("nodes", InputValue::Set(nodes)),
                ("arcs", InputValue::Set(arcs)),
            ]),
            point,
        };
        let cuts = SubtourElimination.run(&request).expect("runs");
        assert_eq!(cuts.len(), 2);
        assert!(cuts.iter().all(|c| c.violation(&request.point) >= 1.0));
    }

    /// Every zero-stock-in plan of `demand` over periods in order: for each set of setup periods,
    /// each makes the demand up to the next. These are the vertices of the uncapacitated plans'
    /// convex hull, so a cut none of them violates is valid.
    fn plans(periods: &[Elem], demand: &[f64]) -> Vec<PortValues> {
        let n = periods.len();
        let mut found = Vec::new();
        for bits in 0..(1u32 << n) {
            let on: Vec<f64> = (0..n).map(|k| f64::from((bits >> k) & 1)).collect();
            let mut make = vec![0.0; n];
            let mut current: Option<usize> = None;
            let mut feasible = true;
            for t in 0..n {
                if on[t] > 0.5 {
                    current = Some(t);
                }
                match current {
                    None if demand[t] != 0.0 => {
                        feasible = false;
                        break;
                    }
                    Some(c) => make[c] += demand[t],
                    None => {}
                }
            }
            if feasible {
                found.push(HashMap::from([
                    (
                        "make".to_owned(),
                        periods.iter().cloned().zip(make).collect(),
                    ),
                    ("on".to_owned(), periods.iter().cloned().zip(on).collect()),
                ]));
            }
        }
        found
    }

    #[test]
    fn the_ls_inequalities_cut_the_point_and_hold_for_every_plan() {
        let periods: Vec<Elem> = ["t1", "t2", "t3", "t4"].iter().map(|s| text(s)).collect();
        for seed in 0..12u32 {
            let demand: Vec<f64> = (0..4).map(|k| f64::from((seed * 5 + k * 3) % 7)).collect();
            let rank: Vec<(Elem, f64)> = periods
                .iter()
                .enumerate()
                .map(|(k, t)| (t.clone(), f64::from(u32::try_from(k).expect("small")) + 1.0))
                .collect();
            let inputs = inputs(vec![
                ("periods", InputValue::Set(periods.clone())),
                ("rank", table(&rank)),
                (
                    "demand",
                    table(
                        &periods
                            .iter()
                            .cloned()
                            .zip(demand.iter().copied())
                            .collect::<Vec<_>>(),
                    ),
                ),
            ]);
            let point = HashMap::from([
                (
                    "make".to_owned(),
                    periods
                        .iter()
                        .enumerate()
                        .map(|(k, t)| (t.clone(), f64::from((seed + 2 * k as u32) % 6)))
                        .collect(),
                ),
                (
                    "on".to_owned(),
                    periods
                        .iter()
                        .enumerate()
                        .map(|(k, t)| (t.clone(), f64::from((seed * 3 + k as u32) % 5) / 5.0))
                        .collect(),
                ),
            ]);
            let request = SeparationRequest {
                structure: "LotSizing".into(),
                inputs,
                point,
            };
            for cut in LotSizingLs.run(&request).expect("runs") {
                assert!(cut.violation(&request.point) > 0.0);
                for plan in plans(&periods, &demand) {
                    assert_eq!(cut.violation(&plan), 0.0, "{cut:?}");
                }
            }
        }
    }

    #[test]
    fn flow_paths_prices_a_path_with_negative_reduced_cost() {
        let nodes: Vec<Elem> = ["a", "b"].iter().map(|s| text(s)).collect();
        let arcs = vec![arc("a", "b")];
        let request = PricingRequest {
            structure: "NetworkFlow".into(),
            inputs: inputs(vec![
                ("nodes", InputValue::Set(nodes.clone())),
                ("arcs", InputValue::Set(arcs.clone())),
            ]),
            duals: HashMap::from([
                ("link".to_owned(), HashMap::from([(arcs[0].clone(), 0.0)])),
                (
                    "conserve".to_owned(),
                    HashMap::from([(nodes[0].clone(), -1.0), (nodes[1].clone(), 1.0)]),
                ),
            ]),
            members: HashMap::new(),
        };
        let response = FlowPaths.run(&request).expect("runs");
        let paths = &response.members[0];
        assert_eq!(paths.0, "paths");
        assert_eq!(paths.1, vec![text("a>b")]);
    }
}
