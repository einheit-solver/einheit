//! **Orbitopal fixing** for packing orbitopes (Kaibel, Peinhardt & Pfetsch 2011, *Orbitopal
//! fixing*, Discrete Optimization 8): a node propagation that keeps the columns of a symmetric
//! binary matrix in lexicographically decreasing order.
//!
//! A packing orbitope is a matrix of binary columns of the model, found by symmetry detection
//! ([`crate::mip::symmetry`]), whose matrix columns every permutation of the model's symmetry group
//! permutes freely, and each of whose rows a model row bounds by `Σ x ≤ 1`. Every point has a
//! permutation of the matrix columns that sorts them lexicographically decreasing, at the same
//! objective, so a search may keep only sorted points. With at most one 1 per row, the columns
//! are disjoint, and sorted means the first 1 of each column lies strictly below the first 1 of
//! the column before it, and an all-zero column is followed only by all-zero columns.
//!
//! At a node, two passes over the matrix read the box and tighten it:
//! - **Down the columns.** Column `c`'s first 1 can be no higher than the row below column
//!   `c − 1`'s earliest possible first 1, so every entry above it is fixed to 0. A column with no
//!   room left is all zero, and so is every column after it.
//! - **Back up.** An entry fixed to 1 bounds its column's first 1 from below, and column `c − 1`'s
//!   first 1 must then lie above column `c`'s. Where a column has a single row left that can hold
//!   its first 1 within that bound, the entry is fixed to 1; where it has none, the node holds no
//!   sorted point.
//!
//! The pass costs one read of the matrix, and runs again only after a column of the matrix moved.
//!
//! **Where the fixing acts.** On a box with nothing fixed the pass is a triangle of zeros: the
//! `r`-th row keeps only its first `r + 1` columns ([`PackingOrbitope::root_fixing`]). The search
//! keeps that triangle out of the model its root solves, cuts, probes and restarts on, and the
//! pass fixes it at every node below the root. The heuristics search the model with the triangle
//! fixed ([`reduced`]): a heuristic may search any restriction of the model, since its points are
//! verified on the model, and in the restricted model the points the heuristics hand each other
//! are sorted ones.

use crate::lp::Model;
use crate::mip::propagate::{Infeasible, NodeBox, Tolerances};

/// A packing orbitope: `rows[r][c]` is the model column at the matrix's row `r` and column `c`.
/// Its rows are in the order the lexicographic sort reads them. An entry a restart's presolve
/// removed is held at the value it was fixed to ([`FIXED_ZERO`], [`FIXED_ONE`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackingOrbitope {
    pub rows: Vec<Vec<u32>>,
}

/// An entry held at 0: its column was removed at that value.
pub const FIXED_ZERO: u32 = u32::MAX;
/// An entry held at 1.
pub const FIXED_ONE: u32 = u32::MAX - 1;

/// One entry of an orbitope carried to another model ([`PackingOrbitope::mapped`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entry {
    /// The entry's column in the other model.
    Column(usize),
    /// The entry was fixed at 1 (`true`) or 0 (`false`).
    Fixed(bool),
}

impl PackingOrbitope {
    /// The same orbitope over another model's columns, each entry's image given by `image`;
    /// `None` when an entry has none.
    pub fn mapped(&self, image: impl Fn(usize) -> Option<Entry>) -> Option<PackingOrbitope> {
        let rows = self
            .rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&j| match j {
                        FIXED_ZERO | FIXED_ONE => Some(j),
                        _ => match image(j as usize)? {
                            Entry::Column(k) => u32::try_from(k).ok(),
                            Entry::Fixed(one) => Some(if one { FIXED_ONE } else { FIXED_ZERO }),
                        },
                    })
                    .collect::<Option<Vec<u32>>>()
            })
            .collect::<Option<Vec<_>>>()?;
        Some(PackingOrbitope { rows })
    }

    fn width(&self) -> usize {
        self.rows.first().map_or(0, Vec::len)
    }

    /// The columns the root fixing sets to 0: in row `r`, every matrix column after the `r`-th.
    #[must_use]
    pub fn root_fixing(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for (r, row) in self.rows.iter().enumerate() {
            out.extend(
                row.iter()
                    .skip(r + 1)
                    .filter(|&&j| j < FIXED_ONE)
                    .map(|&j| j as usize),
            );
        }
        out
    }
}

/// `lp` with the orbitopes' triangle fixed: every column of
/// [`PackingOrbitope::root_fixing`] gets an upper bound of 0, unless `lp` holds it at 1. `None`
/// when that changes no bound. Its points are points of `lp`, and it holds a sorted point of
/// every orbit of `lp`'s points, at the same objective.
#[must_use]
pub fn reduced(lp: &Model, orbitopes: &[PackingOrbitope]) -> Option<Model> {
    let mut out: Option<Model> = None;
    for o in orbitopes {
        for j in o.root_fixing() {
            if lp.col_lower[j] < 0.5 && lp.col_upper[j] > 0.0 {
                out.get_or_insert_with(|| lp.clone()).col_upper[j] = 0.0;
            }
        }
    }
    out
}

/// The node propagation kind over a set of packing orbitopes.
#[derive(Debug)]
pub struct OrbitopeKind<'r> {
    orbitopes: &'r [PackingOrbitope],
    /// Whether a model column is an entry of some orbitope.
    member: Vec<bool>,
    /// How far into the box's change log this kind has read, and under which load.
    seen: usize,
    generation: u64,
    /// Whether the next pass runs whatever changed: set at the root and by `seed_all`.
    pending: bool,
    /// Scratch: each matrix column's earliest possible first 1.
    first: Vec<usize>,
}

impl<'r> OrbitopeKind<'r> {
    /// The kind over `orbitopes`, whose entries are columns of a model with `n` columns.
    #[must_use]
    pub fn new(orbitopes: &'r [PackingOrbitope], n: usize) -> Self {
        let mut member = vec![false; n];
        for o in orbitopes {
            for row in &o.rows {
                for &j in row.iter().filter(|&&j| j < FIXED_ONE) {
                    member[j as usize] = true;
                }
            }
        }
        OrbitopeKind {
            orbitopes,
            member,
            seen: 0,
            generation: u64::MAX,
            pending: true,
            first: Vec::new(),
        }
    }

    /// Run on the next pass whatever changed.
    pub fn seed_all(&mut self) {
        self.pending = true;
    }

    /// Take the box's changes so far as read.
    pub fn skip_changes(&mut self, nb: &NodeBox) {
        self.generation = nb.generation();
        self.seen = nb.changed().len();
    }

    /// Fix what the sorted order implies, if an entry moved since the last pass.
    ///
    /// # Errors
    /// [`Infeasible`] when the box holds no point with its matrix columns sorted.
    pub fn propagate(&mut self, nb: &mut NodeBox, tol: Tolerances) -> Result<(), Infeasible> {
        if nb.generation() != self.generation {
            self.generation = nb.generation();
            self.seen = 0;
            self.pending = true;
        }
        let changed = nb.changed();
        let moved = changed[self.seen.min(changed.len())..]
            .iter()
            .any(|&j| self.member[j as usize]);
        if !(moved || self.pending) {
            self.seen = changed.len();
            return Ok(());
        }
        self.pending = false;
        for o in self.orbitopes {
            fix(o, nb, tol, &mut self.first)?;
        }
        self.seen = nb.changed().len();
        Ok(())
    }
}

/// One orbitope's two passes (see the module).
fn fix(
    o: &PackingOrbitope,
    nb: &mut NodeBox,
    tol: Tolerances,
    first: &mut Vec<usize>,
) -> Result<(), Infeasible> {
    let (height, width) = (o.rows.len(), o.width());
    let at = |r: usize, c: usize| o.rows[r][c];
    let can_one = |nb: &NodeBox, j: u32| match j {
        FIXED_ZERO => false,
        FIXED_ONE => true,
        _ => nb.upper()[j as usize] > 0.5,
    };
    let is_one = |nb: &NodeBox, j: u32| match j {
        FIXED_ZERO => false,
        FIXED_ONE => true,
        _ => nb.lower()[j as usize] > 0.5,
    };
    // Set an entry: a held entry at the other value proves the box empty.
    let set = |nb: &mut NodeBox, j: u32, v: f64| -> Result<(), Infeasible> {
        match j {
            FIXED_ZERO if v > 0.5 => Err(Infeasible),
            FIXED_ONE if v < 0.5 => Err(Infeasible),
            FIXED_ZERO | FIXED_ONE => Ok(()),
            _ => nb.tighten(j as usize, v, v, tol).map(|_| ()),
        }
    };
    first.clear();
    // Down the columns: column `c`'s first 1 lies below column `c − 1`'s earliest.
    let mut above = 0usize; // the first row column `c`'s first 1 may take
    let mut empty_from = width;
    for c in 0..width {
        let start = (0..height).skip(above).find(|&r| can_one(nb, at(r, c)));
        for r in 0..start.unwrap_or(height).min(height) {
            if r < above || start.is_none() {
                set(nb, at(r, c), 0.0)?;
            }
        }
        match start {
            Some(r) => {
                first.push(r);
                above = r + 1;
            }
            None => {
                empty_from = c;
                break;
            }
        }
    }
    for c in empty_from..width {
        for r in 0..height {
            set(nb, at(r, c), 0.0)?;
        }
    }
    // Back up: a fixed 1 bounds its column's first 1; column `c − 1`'s lies above column `c`'s.
    let mut below = usize::MAX; // column `c + 1`'s latest first 1
    for c in (0..empty_from).rev() {
        let mut l = (0..height)
            .find(|&r| is_one(nb, at(r, c)))
            .unwrap_or(usize::MAX);
        if below != usize::MAX {
            l = l.min(below.checked_sub(1).ok_or(Infeasible)?);
        }
        below = l;
        if l == usize::MAX {
            continue;
        }
        if first[c] > l {
            return Err(Infeasible);
        }
        let mut room = (first[c]..=l).filter(|&r| can_one(nb, at(r, c)));
        let (one, two) = (room.next(), room.next());
        match (one, two) {
            (None, _) => return Err(Infeasible),
            (Some(r), None) => {
                set(nb, at(r, c), 1.0)?;
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp::{Model, VarType};
    use crate::model::ModelBuilder;

    const TOL: Tolerances = Tolerances {
        feas: 1e-6,
        int: 1e-6,
    };

    /// `rows × cols` free binaries, the orbitope over them in row-major order.
    fn grid(rows: usize, cols: usize) -> (Model, PackingOrbitope) {
        let mut b = ModelBuilder::new();
        for r in 0..rows {
            for c in 0..cols {
                b.add_var(format!("x{r}_{c}"), 0.0, 0.0, 1.0);
            }
        }
        let mut lp = b.build().unwrap();
        lp.col_type = vec![VarType::Binary; rows * cols];
        let o = PackingOrbitope {
            rows: (0..rows)
                .map(|r| (0..cols).map(|c| (r * cols + c) as u32).collect())
                .collect(),
        };
        (lp, o)
    }

    fn run(
        lp: &Model,
        o: &PackingOrbitope,
        trail: &[(usize, f64, f64)],
    ) -> Result<NodeBox, Infeasible> {
        let mut nb = NodeBox::new(lp);
        nb.load(trail);
        let orbs = std::slice::from_ref(o);
        let mut kind = OrbitopeKind::new(orbs, lp.num_cols());
        kind.propagate(&mut nb, TOL)?;
        Ok(nb)
    }

    /// The reduced model fixes the triangle and nothing else, leaves a column the model holds at
    /// 1 alone, and is not built when the triangle is already fixed.
    #[test]
    fn the_reduced_model_fixes_the_triangle() {
        let (mut lp, o) = grid(3, 3);
        let orbitopes = [o];
        let reduced = reduced(&lp, &orbitopes).expect("the triangle fixes three columns");
        let fixed: Vec<usize> = (0..9).filter(|&j| reduced.col_upper[j] == 0.0).collect();
        assert_eq!(fixed, vec![1, 2, 5]);
        assert_eq!(reduced.col_lower, lp.col_lower);
        // A triangle column the model holds at 1 keeps its bounds.
        lp.col_lower[2] = 1.0;
        let held = super::reduced(&lp, &orbitopes).expect("two columns are still fixed");
        assert_eq!(held.col_upper[2], 1.0);
        assert_eq!((held.col_upper[1], held.col_upper[5]), (0.0, 0.0));
        // Nothing left to fix: no model is built.
        assert!(super::reduced(&held, &orbitopes).is_none());
        assert!(super::reduced(&lp, &[]).is_none());
    }

    /// On a box with nothing fixed the pass is the triangle: row `r` keeps only its first
    /// `r + 1` columns.
    #[test]
    fn the_root_pass_is_the_triangle() {
        let (lp, o) = grid(3, 3);
        let nb = run(&lp, &o, &[]).unwrap();
        let free: Vec<Vec<bool>> = (0..3)
            .map(|r| (0..3).map(|c| nb.upper()[r * 3 + c] > 0.5).collect())
            .collect();
        assert_eq!(
            free,
            vec![
                vec![true, false, false],
                vec![true, true, false],
                vec![true, true, true]
            ]
        );
        let mut fixed = o.root_fixing();
        fixed.sort_unstable();
        assert_eq!(fixed, vec![1, 2, 5]);
    }

    /// Column 0 cannot hold row 0 (fixed to 0 there), so its first 1 is at row 1 or below, and
    /// column 1's at row 2 or below: entry (1, 1) is fixed to 0.
    #[test]
    fn a_zero_pushes_the_later_columns_down() {
        let (lp, o) = grid(3, 3);
        let nb = run(&lp, &o, &[(0, 0.0, 0.0)]).unwrap();
        assert!(nb.upper()[4] < 0.5, "x1_1 is fixed to 0");
        assert!(nb.upper()[7] > 0.5, "x2_1 stays free");
    }

    /// Column 1 holds a 1 at row 1, so column 0's first 1 is at row 0: fixed to 1.
    #[test]
    fn a_one_pulls_the_earlier_column_up() {
        let (lp, o) = grid(3, 3);
        let nb = run(&lp, &o, &[(4, 1.0, 1.0)]).unwrap();
        assert!(nb.lower()[0] > 0.5, "x0_0 is fixed to 1");
    }

    /// Column 0 cannot hold any row: every column is zero, and a 1 anywhere is infeasible.
    #[test]
    fn an_empty_column_empties_the_rest() {
        let (lp, o) = grid(2, 2);
        let nb = run(&lp, &o, &[(0, 0.0, 0.0), (2, 0.0, 0.0)]).unwrap();
        assert!((0..4).all(|j| nb.upper()[j] < 0.5));
        assert!(run(&lp, &o, &[(0, 0.0, 0.0), (2, 0.0, 0.0), (3, 1.0, 1.0)]).is_err());
    }

    /// A held entry counts as its value: column 0 held at 0 in row 0 and at 1 in row 1 gives
    /// column 1 its first 1 at row 2 at the earliest, and a 1 above it proves the box empty.
    #[test]
    fn held_entries_count_as_their_values() {
        let (lp, o) = grid(3, 3);
        let held = o
            .mapped(|j| match j {
                0 => Some(Entry::Fixed(false)),
                3 => Some(Entry::Fixed(true)),
                _ => Some(Entry::Column(j)),
            })
            .unwrap();
        let nb = run(&lp, &held, &[]).unwrap();
        assert!(nb.upper()[4] < 0.5, "x1_1 is fixed to 0");
        assert!(run(&lp, &held, &[(4, 1.0, 1.0)]).is_err());
        assert!(o.mapped(|_| None).is_none());
    }

    /// Every 0/1 point of a 3 × 3 matrix with at most one 1 per row: the pass at the root keeps
    /// exactly the sorted ones feasible, and keeps one sorted point of every column orbit.
    #[test]
    fn the_pass_keeps_one_point_of_every_orbit() {
        let (lp, o) = grid(3, 3);
        // Rows hold their 1 in a column, or none (3).
        for code in 0..64usize {
            let pick = [code % 4, (code / 4) % 4, (code / 16) % 4];
            let x: Vec<f64> = (0..9)
                .map(|j| f64::from(u8::from(pick[j / 3] == j % 3)))
                .collect();
            let trail: Vec<(usize, f64, f64)> = (0..9).map(|j| (j, x[j], x[j])).collect();
            // Sorted: the first 1 of each column below the one before, empty columns last.
            let firsts: Vec<usize> = (0..3)
                .map(|c| (0..3).find(|&r| pick[r] == c).unwrap_or(9))
                .collect();
            let sorted = firsts
                .windows(2)
                .all(|w| w[0] < w[1] || (w[0] == 9 && w[1] == 9));
            assert_eq!(run(&lp, &o, &trail).is_ok(), sorted, "{pick:?}");
        }
    }
}
