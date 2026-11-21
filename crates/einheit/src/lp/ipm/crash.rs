//! **The crash basis**: `m` columns of `[A | −I]` chosen from a preference order, by a sparse LU
//! that drops the columns it finds dependent.
//!
//! The first `m` candidates are factored right-looking with Markowitz's choice (Markowitz 1957)
//! and threshold pivoting: among the few live columns with the fewest entries in the rows not yet
//! pivoted, the pivot is the entry of least `(row count − 1)(column count − 1)` whose magnitude is
//! within a factor of its column's largest (the earlier candidate among ties). A column whose remaining
//! entries all fall below a small fraction of its original largest is dependent on the columns
//! pivoted so far and is dropped; the rows left without a pivot get their logicals, which keeps
//! the basis nonsingular. Unlike a left-looking elimination in preference order, the fill follows
//! the sparsity of the basis, not the order the columns arrive in.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::model::Model;

const NONE: u32 = u32::MAX;
/// A column is dependent when its remaining entries are all below this fraction of its largest
/// original entry.
const DEPENDENCE_TOL: f64 = 1e-7;
/// A pivot within this factor of the column's largest remaining entry may be chosen for sparsity.
const PIVOT_THRESHOLD: f64 = 0.1;
/// A column longer than `max(LONG_COL_MIN, m / LONG_COL_DIV)` keeps a dense row → position index,
/// so an elimination through it costs its update, not a scan of the column; the bound keeps the
/// indices to `LONG_COL_DIV · nnz / m` columns of `m` entries each.
const LONG_COL_MIN: usize = 256;
const LONG_COL_DIV: usize = 16;
/// Columns of fewest entries Markowitz's choice searches per pivot.
const SEARCH_COLS: usize = 4;
/// Entries that cancel below this fraction of their column's largest original entry are dropped.
const DROP_TOL: f64 = 1e-14;

/// The basis: the accepted candidates (at most `m`, from the first `m` of `order`), then the
/// logicals of the rows none of them pivots.
pub(super) fn crash_basis(lp: &Model, order: &[usize]) -> Vec<usize> {
    let n = lp.num_cols();
    let m = lp.num_rows();
    let cand: Vec<usize> = order.iter().copied().take(m).collect();
    let k = cand.len();
    // The active submatrix by columns (rows not yet pivoted), and the columns of each row's
    // pattern (stale entries are skipped when read).
    let mut cols: Vec<Vec<(u32, f64)>> = Vec::with_capacity(k);
    let mut orig_max = vec![0.0f64; k];
    let mut row_cols: Vec<Vec<u32>> = vec![Vec::new(); m];
    for (c, &v) in cand.iter().enumerate() {
        let mut col = Vec::new();
        if v < n {
            for q in lp.col_ptr[v]..lp.col_ptr[v + 1] {
                if lp.val[q] != 0.0 {
                    col.push((lp.row_idx[q] as u32, lp.val[q]));
                }
            }
        } else {
            col.push(((v - n) as u32, -1.0));
        }
        for &(r, a) in &col {
            orig_max[c] = orig_max[c].max(a.abs());
            row_cols[r as usize].push(c as u32);
        }
        cols.push(col);
    }
    let mut row_count: Vec<usize> = row_cols.iter().map(Vec::len).collect();
    let mut live = vec![true; k];
    let mut row_done = vec![false; m];
    let mut heap: BinaryHeap<Reverse<(usize, u32)>> = cols
        .iter()
        .enumerate()
        .map(|(c, col)| Reverse((col.len(), c as u32)))
        .collect();
    let mut accepted: Vec<usize> = Vec::with_capacity(m);
    let mut pos = vec![NONE; m];
    let mut search: Vec<usize> = Vec::with_capacity(SEARCH_COLS);
    // A column longer than this keeps a row → position index (at most `nnz / long` of them).
    let long = LONG_COL_MIN.max(m / LONG_COL_DIV);
    let mut index: Vec<Option<Vec<u32>>> = (0..k)
        .map(|c| {
            (cols[c].len() > long).then(|| {
                let mut ix = vec![NONE; m];
                for (idx, &(i, _)) in cols[c].iter().enumerate() {
                    ix[i as usize] = idx as u32;
                }
                ix
            })
        })
        .collect();
    loop {
        // The live columns of fewest entries (the heap holds stale counts; a popped column whose
        // count changed is skipped, its current count already queued).
        search.clear();
        while search.len() < SEARCH_COLS {
            let Some(Reverse((count, c))) = heap.pop() else {
                break;
            };
            let c = c as usize;
            if live[c] && cols[c].len() == count && !search.contains(&c) {
                search.push(c);
                if count <= 1 {
                    break; // a singleton (or empty) column cannot be beaten
                }
            }
        }
        if search.is_empty() {
            break;
        }
        // Markowitz's choice among them: the eligible entry of least (row − 1)(column − 1).
        let mut best: Option<(usize, usize, u32, f64)> = None; // (score, column, row, value)
        let mut dropped = Vec::new();
        for &c in &search {
            let col_max = cols[c].iter().fold(0.0f64, |a, &(_, v)| a.max(v.abs()));
            if col_max <= DEPENDENCE_TOL * orig_max[c] {
                dropped.push(c);
                continue;
            }
            let cc = cols[c].len() - 1;
            for &(r, a) in &cols[c] {
                if a.abs() < PIVOT_THRESHOLD * col_max {
                    continue;
                }
                let score = row_count[r as usize].saturating_sub(1) * cc;
                if best.is_none_or(|b| (score, c) < (b.0, b.1)) {
                    best = Some((score, c, r, a));
                }
            }
        }
        // A dependent column leaves the active matrix; the columns not chosen go back.
        for &c in &dropped {
            live[c] = false;
            for &(r, _) in &cols[c] {
                row_count[r as usize] -= 1;
            }
            cols[c] = Vec::new();
            index[c] = None;
        }
        let Some((_, c, piv, piv_val)) = best else {
            continue;
        };
        for &o in &search {
            if o != c && live[o] {
                heap.push(Reverse((cols[o].len(), o as u32)));
            }
        }
        live[c] = false;
        let r = piv as usize;
        row_done[r] = true;
        accepted.push(cand[c]);
        for &(i, _) in &cols[c] {
            row_count[i as usize] -= 1;
        }
        // The pivot column's other entries, the update every column meeting row r takes.
        let spike: Vec<(u32, f64)> = cols[c].iter().copied().filter(|&(i, _)| i != piv).collect();
        let others = std::mem::take(&mut row_cols[r]);
        for &j in &others {
            let j = j as usize;
            if !live[j] {
                continue;
            }
            let floor = DROP_TOL * orig_max[j];
            if let Some(ix) = index[j].as_mut() {
                // A long column: its row → position index stands in for the scans.
                let at = ix[r];
                if at == NONE {
                    continue; // stale: the entry cancelled earlier
                }
                let a_rj = swap_remove_indexed(&mut cols[j], ix, at as usize);
                let mult = a_rj / piv_val;
                for &(i, v) in &spike {
                    let p = ix[i as usize];
                    if p == NONE {
                        ix[i as usize] = cols[j].len() as u32;
                        cols[j].push((i, -mult * v));
                        row_cols[i as usize].push(j as u32);
                        row_count[i as usize] += 1;
                    } else {
                        let e = &mut cols[j][p as usize].1;
                        *e -= mult * v;
                        if e.abs() <= floor {
                            swap_remove_indexed(&mut cols[j], ix, p as usize);
                            row_count[i as usize] -= 1;
                        }
                    }
                }
            } else {
                let Some(at) = cols[j].iter().position(|&(i, _)| i == piv) else {
                    continue; // stale: the entry cancelled earlier
                };
                let a_rj = cols[j].swap_remove(at).1;
                if !spike.is_empty() {
                    let mult = a_rj / piv_val;
                    for (idx, &(i, _)) in cols[j].iter().enumerate() {
                        pos[i as usize] = idx as u32;
                    }
                    for &(i, v) in &spike {
                        let p = pos[i as usize];
                        if p == NONE {
                            cols[j].push((i, -mult * v));
                            row_cols[i as usize].push(j as u32);
                            row_count[i as usize] += 1;
                        } else {
                            cols[j][p as usize].1 -= mult * v;
                        }
                    }
                    for &(i, _) in &cols[j] {
                        pos[i as usize] = NONE;
                    }
                    cols[j].retain(|&(i, v)| {
                        let keep = v.abs() > floor;
                        if !keep {
                            row_count[i as usize] -= 1;
                        }
                        keep
                    });
                }
                if cols[j].len() > long {
                    let mut ix = vec![NONE; m];
                    for (idx, &(i, _)) in cols[j].iter().enumerate() {
                        ix[i as usize] = idx as u32;
                    }
                    index[j] = Some(ix);
                }
            }
            heap.push(Reverse((cols[j].len(), j as u32)));
        }
        cols[c] = Vec::new();
        index[c] = None;
    }
    for (r, done) in row_done.iter().enumerate() {
        if !done {
            accepted.push(n + r);
        }
    }
    accepted
}

/// Remove the entry at `at` of a long column, keeping its row → position index current.
fn swap_remove_indexed(col: &mut Vec<(u32, f64)>, ix: &mut [u32], at: usize) -> f64 {
    let (row, v) = col.swap_remove(at);
    ix[row as usize] = NONE;
    if at < col.len() {
        ix[col[at].0 as usize] = at as u32;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelBuilder;

    #[test]
    fn a_repeated_column_is_dropped_for_a_logical() {
        // Columns x and y are equal; z is independent. The crash keeps one of x and y.
        let mut b = ModelBuilder::new();
        let x = b.add_var("x", 1.0, 0.0, 1.0);
        let y = b.add_var("y", 1.0, 0.0, 1.0);
        let z = b.add_var("z", 1.0, 0.0, 1.0);
        b.add_constraint("r0", &[(x, 1.0), (y, 1.0), (z, 1.0)], 0.0, 2.0);
        b.add_constraint("r1", &[(x, 2.0), (y, 2.0)], 0.0, 2.0);
        b.add_constraint("r2", &[(z, 1.0)], 0.0, 2.0);
        let lp = b.build().unwrap();
        let basis = crash_basis(&lp, &[0, 1, 2]);
        assert_eq!(basis.len(), 3);
        assert!(basis.contains(&2));
        assert_eq!(basis.iter().filter(|&&v| v == 0 || v == 1).count(), 1);
        // The row the dropped column leaves unpivoted gets its logical.
        assert_eq!(basis.iter().filter(|&&v| v >= 3).count(), 1);
    }
}
