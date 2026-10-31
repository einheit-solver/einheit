//! DFJ subtour elimination (Dantzig, Fulkerson & Johnson 1954) as a lazy-constraint check, for a
//! symmetric TSP written as a 2-matching: a binary column per edge, and per city a degree row
//! `sum of its edges = 2`. The check reads the cities off the model: an edge's endpoints are the
//! two degree rows its column has a coefficient 1 in. At an integer point it finds the components
//! the chosen edges form; when there is more than one, each component `S` gets the row
//! `sum of the edges inside S <= |S| - 1`, which the point violates.

use einheit_plugin_sdk::mip::{Ctx, LazyCheck, Rows};
use einheit_plugin_sdk::{Error, LpView};

/// The check; it keeps nothing between calls.
pub(crate) struct Subtours;

/// The endpoints of each column's edge: the degree rows it is in. `None` for a column that is not
/// an edge.
fn edges(lp: &LpView<'_>) -> Vec<Option<(usize, usize)>> {
    let degree = |i: usize| lp.row_lower[i] == 2.0 && lp.row_upper[i] == 2.0;
    (0..lp.n_cols)
        .map(|j| {
            let ends: Vec<usize> = (lp.col_ptr[j]..lp.col_ptr[j + 1])
                .filter(|&k| lp.val[k] == 1.0 && degree(lp.row_idx[k]))
                .map(|k| lp.row_idx[k])
                .collect();
            match ends.as_slice() {
                [a, b] => Some((*a, *b)),
                _ => None,
            }
        })
        .collect()
}

/// The root of `v` in the union-find `parent`, with the path halved on the way.
fn find(parent: &mut [usize], mut v: usize) -> usize {
    while parent[v] != v {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    v
}

impl LazyCheck for Subtours {
    fn check(&self, ctx: &Ctx<'_>, x: &[f64], rows: &mut Rows<'_>) -> Result<(), Error> {
        let lp = ctx.lp();
        let edges = edges(lp);
        let mut parent: Vec<usize> = (0..lp.n_rows).collect();
        let mut cities = vec![false; lp.n_rows];
        for (j, e) in edges.iter().enumerate() {
            if let Some((a, b)) = *e {
                cities[a] = true;
                cities[b] = true;
                if x[j] > 0.5 {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    parent[ra] = rb;
                }
            }
        }
        let n_cities = cities.iter().filter(|&&c| c).count();
        let mut component = vec![usize::MAX; lp.n_rows];
        for v in (0..lp.n_rows).filter(|&v| cities[v]) {
            component[v] = find(&mut parent, v);
        }
        let mut roots: Vec<usize> = component
            .iter()
            .copied()
            .filter(|&r| r != usize::MAX)
            .collect();
        roots.sort_unstable();
        roots.dedup();
        if roots.len() <= 1 {
            return Ok(());
        }
        for root in roots {
            let size = component.iter().filter(|&&r| r == root).count();
            if size == n_cities {
                continue;
            }
            let inside: Vec<usize> = edges
                .iter()
                .enumerate()
                .filter_map(|(j, e)| match e {
                    Some((a, b)) if component[*a] == root && component[*b] == root => Some(j),
                    _ => None,
                })
                .collect();
            rows.at_most(&inside, &vec![1.0; inside.len()], size as f64 - 1.0)?;
        }
        Ok(())
    }
}
