//
// Project : RustED
// File    : src/blocks/transform.rs
// Purpose : lifting and restricting vectors between a block and its sector
//

use std::fmt::{Debug, Formatter, Result as FmtResult};

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, for_chunks_of, map_items};

use crate::blocks::{BlockBasis, ImageBasis};
use crate::blocks::{OrbitBasis, OrbitBasis2D, OrbitTables, ProjectionRepr};
use crate::error::Error;
use crate::hilbert::{Sector, State};

use crate::budget::DENSE_BUDGET;

use crate::budget::ensure;
use crate::blocks::check_block;

/// Smallest sector whose rows are shared among the threads.
pub(crate) const PARALLEL_ROWS: usize = 1 << 16;

/// Rows of a transform shared as one task, without splitting a sum.
#[cfg(feature = "parallel")]
const ROWS: usize = 4096;

/// Smallest number of columns a range of a restriction through a dense
/// transform takes: fewer ranges than threads when the block is narrow.
#[cfg(feature = "parallel")]
const RESTRICT_COLUMNS: usize = 64;

/// A borrowed transform. A Fock block needs only its dimension, even
/// when the operator on it is stored without a reference to the sector.
#[derive(Clone, Copy)]
pub(crate) enum Transform<'a> {
    Fock(usize),
    Orbits(&'a OrbitBasis, usize),
    Orbits2(&'a OrbitBasis2D, usize),
    Images(&'a ImageBasis),
    Dense(&'a DenseMat),
}

impl Transform<'_> {
    /// The transform of a block, borrowed: the dimension alone of a Fock
    /// block, the data of a structured projection, the dense matrix of a
    /// dense one; `None` for a projection without a state.
    pub(crate) fn of(basis: &BlockBasis) -> Option<Transform<'_>> {
        match basis {
            BlockBasis::Fock(sector) => Some(Transform::Fock(sector.len())),
            BlockBasis::Projected(projection) => match projection.kind() {
                ProjectionRepr::Orbits(orbits) => {
                    Some(Transform::Orbits(orbits, projection.from().len()))
                }
                ProjectionRepr::Orbits2(orbits) => {
                    Some(Transform::Orbits2(orbits, projection.from().len()))
                }
                ProjectionRepr::Images(images) => Some(Transform::Images(images)),
                ProjectionRepr::Dense(matrix) => Some(Transform::Dense(matrix)),
                ProjectionRepr::Empty => None,
            },
        }
    }

    /// Number of columns of the transform.
    pub(crate) fn dim(&self) -> usize {
        match self {
            Transform::Fock(rows) => *rows,
            Transform::Orbits(basis, _) => basis.orbits.len(),
            Transform::Orbits2(basis, _) => basis.orbits.len(),
            Transform::Images(basis) => basis.dimension(),
            Transform::Dense(matrix) => matrix.ncols(),
        }
    }

    /// Number of states of the sector, the rows of the transform.
    pub(crate) fn states(&self) -> usize {
        match self {
            Transform::Fock(rows) | Transform::Orbits(_, rows) | Transform::Orbits2(_, rows) => {
                *rows
            }
            Transform::Images(basis) => basis.image.len(),
            Transform::Dense(matrix) => matrix.nrows(),
        }
    }

    /// The two sector vectors of a compressed product, the lift and its
    /// image, in bytes. A Fock product needs neither.
    pub(crate) fn lifted_bytes(&self) -> Option<usize> {
        match self {
            Transform::Fock(_) => Some(0),
            _ => self
                .states()
                .checked_mul(2)?
                .checked_mul(size_of::<Complex>()),
        }
    }

    /// Memory of the lookup tables of a structured transform, in bytes,
    /// built by this call and kept by the block; nothing for a dense
    /// transform or a Fock block.
    pub(crate) fn lookup_bytes(&self) -> usize {
        match self {
            Transform::Fock(_) | Transform::Dense(_) => 0,
            Transform::Orbits(basis, rows) => basis.tables(*rows).bytes(),
            Transform::Orbits2(basis, rows) => basis.tables(*rows).bytes(),
            Transform::Images(basis) => basis.columns_bytes(),
        }
    }

    /// Whether each state of the sector is held by the block, one mark
    /// per state, for the Hermiticity check of an operator on the states
    /// held; `None` for a dense transform or a Fock block, which hold
    /// every state.
    pub(crate) fn held(&self) -> Option<Vec<bool>> {
        fn held(held: &[u32]) -> Vec<bool> {
            held.iter().map(|&a| a != u32::MAX).collect()
        }
        match self {
            Transform::Fock(_) | Transform::Dense(_) => None,
            Transform::Orbits(basis, rows) => Some(held(&basis.tables(*rows).orbit_of)),
            Transform::Orbits2(basis, rows) => Some(held(&basis.tables(*rows).orbit_of)),
            Transform::Images(basis) => Some(held(basis.columns())),
        }
    }

    /// The vector `x` of the block lifted to the states of its sector,
    /// row by row for a dense transform.
    pub(crate) fn lift(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        let count = self.dim();
        if x.len() != count {
            return Err(Error::InvalidInput(format!(
                "BlockBasis::lift: the vector has {} elements, the block {count} states",
                x.len()
            )));
        }
        let total = self.states();
        Ok(match self {
            Transform::Fock(_) => x.to_vec(),
            Transform::Orbits(basis, _) => {
                let tables = basis.tables(total);
                scatter(total, PARALLEL_ROWS, x, |s| {
                    (tables.orbit_of[s] != u32::MAX).then(|| {
                        (
                            tables.orbit_of[s] as usize,
                            orbit_coefficient(basis, tables, s),
                        )
                    })
                })
            }
            Transform::Orbits2(basis, _) => {
                let tables = basis.tables(total);
                scatter(total, PARALLEL_ROWS, x, |s| {
                    (tables.orbit_of[s] != u32::MAX)
                        .then(|| (tables.orbit_of[s] as usize, tables.coefficient[s]))
                })
            }
            Transform::Images(basis) => {
                let columns = basis.columns();
                scatter(total, PARALLEL_ROWS, x, |s| {
                    (columns[s] != u32::MAX).then(|| (columns[s] as usize, basis.coefficient(s)))
                })
            }
            Transform::Dense(transform) => gather(total, total, PARALLEL_ROWS, |r| {
                (0..count).map(|a| transform.get(r, a) * x[a]).sum()
            }),
        })
    }

    /// The vector `z` over the sector restricted to the block, column by
    /// column for a dense transform.
    pub(crate) fn restrict(&self, z: &[Complex]) -> Result<Vec<Complex>, Error> {
        let total = self.states();
        if z.len() != total {
            return Err(Error::InvalidInput(format!(
                "BlockBasis::restrict: the vector has {} elements, the sector {total} states",
                z.len()
            )));
        }
        Ok(match self {
            Transform::Fock(_) => z.to_vec(),
            Transform::Orbits(basis, _) => {
                let tables = basis.tables(total);
                gather(basis.orbits.len(), total, PARALLEL_ROWS, |a| {
                    let members = &tables.members[a];
                    let norm = 1.0 / (members.len() as f64).sqrt();
                    members
                        .iter()
                        .enumerate()
                        .map(|(r, &position)| {
                            let coefficient =
                                Complex::from(f64::from(tables.sign[position as usize]))
                                    .scale(norm)
                                    * basis.phase(r);
                            coefficient.conj() * z[position as usize]
                        })
                        .sum()
                })
            }
            Transform::Orbits2(basis, _) => {
                let tables = basis.tables(total);
                gather(basis.orbits.len(), total, PARALLEL_ROWS, |a| {
                    tables.members[a]
                        .iter()
                        .map(|&position| {
                            tables.coefficient[position as usize].conj() * z[position as usize]
                        })
                        .sum()
                })
            }
            Transform::Images(basis) => restrict_images(basis, PARALLEL_ROWS, z),
            Transform::Dense(transform) => restrict_transformed(transform, total, PARALLEL_ROWS, z),
        })
    }
}

impl Debug for Transform<'_> {
    /// The projection and its dimensions.
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Transform::Fock(rows) => write!(f, "Fock({rows} states)"),
            Transform::Orbits(basis, _) => write!(
                f,
                "Orbits({} orbits over {} states at the momentum {})",
                basis.orbits.len(),
                self.states(),
                basis.momentum
            ),
            Transform::Orbits2(basis, _) => write!(
                f,
                "Orbits2({} orbits over {} states at the momentum ({}, {}))",
                basis.orbits.len(),
                self.states(),
                basis.kx,
                basis.ky
            ),
            Transform::Images(basis) => write!(
                f,
                "Images({} columns over {} states of the parity {:?})",
                basis.dimension(),
                self.states(),
                basis.parity
            ),
            Transform::Dense(matrix) => write!(
                f,
                "Transformed({} columns over {} states)",
                matrix.ncols(),
                matrix.nrows()
            ),
        }
    }
}

impl BlockBasis {
    /// Borrow the transform without generating a dense matrix. Standalone
    /// transforms use the default budget for the lazy lookup tables.
    fn transform(&self) -> Result<Transform<'_>, Error> {
        let rows = self.sector().len();
        let BlockBasis::Projected(projection) = self else {
            check_block(self, "BlockBasis")?;
            return Ok(Transform::Fock(rows));
        };
        ensure(
            projection.lookup_bytes().unwrap_or(usize::MAX),
            DENSE_BUDGET,
        )?;
        Ok(match projection.kind() {
            ProjectionRepr::Orbits(basis) => Transform::Orbits(basis, rows),
            ProjectionRepr::Orbits2(basis) => Transform::Orbits2(basis, rows),
            ProjectionRepr::Images(basis) => Transform::Images(basis),
            ProjectionRepr::Dense(matrix) => Transform::Dense(matrix),
            ProjectionRepr::Empty => {
                return Err(Error::InvalidInput(
                    "BlockBasis: the block holds no state".to_owned(),
                ));
            }
        })
    }

    /// Lift a block vector to the states of its sector, `T x`.
    pub(crate) fn lift(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.transform()?.lift(x)
    }

    /// Restrict a sector vector to the block, `T^dag z`.
    pub(crate) fn restrict(&self, z: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.transform()?.restrict(z)
    }
}

/// Nonzero entries of the transform, accessible by column or by Fock
/// state without constructing the dense form of a symmetry projection.
/// Only an involution needs a separate list of column representatives.
pub(crate) struct BlockColumns<'a> {
    sector: &'a Sector,
    transform: Transform<'a>,
    representatives: Vec<usize>,
}

impl<'a> BlockColumns<'a> {
    /// Lookup tables and, for an involution, the reverse column index.
    pub(crate) fn bytes(block: &BlockBasis) -> Option<usize> {
        let BlockBasis::Projected(projection) = block else {
            return Some(0);
        };
        let lookups = projection.lookup_bytes()?;
        if matches!(projection.kind(), ProjectionRepr::Images(_)) {
            lookups.checked_add(block.len().checked_mul(size_of::<usize>())?)
        } else {
            Some(lookups)
        }
    }

    pub(crate) fn new(block: &'a BlockBasis) -> Result<Self, Error> {
        let transform = block.transform()?;
        let representatives = match &transform {
            Transform::Images(basis) => {
                let mut representatives = Vec::with_capacity(basis.dimension());
                representatives.extend((0..basis.image.len()).filter(|&s| basis.represents(s)));
                representatives
            }
            _ => Vec::new(),
        };
        Ok(Self {
            sector: block.sector(),
            transform,
            representatives,
        })
    }

    /// Visit the support of a basis vector, in the order of the transform.
    pub(crate) fn column(&self, col: usize, mut visit: impl FnMut(State, Complex)) {
        let mut emit = |row, z| visit(self.sector.state(row), z);
        match &self.transform {
            Transform::Fock(_) => emit(col, Complex::ONE),
            Transform::Dense(matrix) => {
                for row in 0..matrix.nrows() {
                    let z = matrix.get(row, col);
                    if z != Complex::ZERO {
                        emit(row, z);
                    }
                }
            }
            Transform::Orbits(basis, rows) => {
                let tables = basis.tables(*rows);
                for &row in &tables.members[col] {
                    emit(row as usize, orbit_coefficient(basis, tables, row as usize));
                }
            }
            Transform::Orbits2(basis, rows) => {
                let tables = basis.tables(*rows);
                for &row in &tables.members[col] {
                    emit(row as usize, tables.coefficient[row as usize]);
                }
            }
            Transform::Images(basis) => {
                let row = self.representatives[col];
                emit(row, basis.coefficient(row));
                let image = basis.image[row];
                if image != row {
                    emit(image, basis.coefficient(image));
                }
            }
        }
    }

    /// A Fock state belongs to at most one column of a structured block.
    pub(crate) fn row(&self, state: State, mut visit: impl FnMut(usize, Complex)) {
        let Some(row) = self.sector.position(state) else {
            return;
        };
        match &self.transform {
            Transform::Fock(_) => visit(row, Complex::ONE),
            Transform::Dense(matrix) => {
                for col in 0..matrix.ncols() {
                    let z = matrix.get(row, col);
                    if z != Complex::ZERO {
                        visit(col, z);
                    }
                }
            }
            Transform::Orbits(basis, rows) => {
                let tables = basis.tables(*rows);
                let col = tables.orbit_of[row];
                if col != u32::MAX {
                    visit(col as usize, orbit_coefficient(basis, tables, row));
                }
            }
            Transform::Orbits2(basis, rows) => {
                let tables = basis.tables(*rows);
                let col = tables.orbit_of[row];
                if col != u32::MAX {
                    visit(col as usize, tables.coefficient[row]);
                }
            }
            Transform::Images(basis) => {
                let col = basis.columns()[row];
                if col != u32::MAX {
                    visit(col as usize, basis.coefficient(row));
                }
            }
        }
    }
}

/// The coefficient of the state `position` of a momentum block in the
/// column of its orbit, the entry of the transform of the projection:
/// `p^{-1/2} A_r e^{-i k r}` from the lookup tables; `position` must be
/// held.
pub(crate) fn orbit_coefficient(
    basis: &OrbitBasis,
    tables: &OrbitTables,
    position: usize,
) -> Complex {
    let members = &tables.members[tables.orbit_of[position] as usize];
    Complex::from(f64::from(tables.sign[position])).scale(1.0 / (members.len() as f64).sqrt())
        * basis.phase(tables.rotation[position] as usize)
}

/// The vector over the `total` states of a sector whose element `s` is
/// the coefficient the `entry` of `s` gives times the element of `x` of
/// the column it names, zero outside the block: a lift. The states are
/// walked in slices of `ROWS`, among the threads when they are
/// `min_rows` at least.
fn scatter<T>(total: usize, min_rows: usize, x: &[Complex], entry: T) -> Vec<Complex>
where
    T: Fn(usize) -> Option<(usize, Complex)> + Sync,
{
    let fill = |first: usize, rows: &mut [Complex]| {
        for (offset, out) in rows.iter_mut().enumerate() {
            if let Some((a, coefficient)) = entry(first + offset) {
                *out = coefficient * x[a];
            }
        }
    };
    let mut out = vec![Complex::ZERO; total];
    #[cfg(feature = "parallel")]
    if total >= min_rows {
        for_chunks_of(available_threads(), &mut out, ROWS, |first, rows| {
            fill(first, rows)
        });
        return out;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = min_rows;
    fill(0, &mut out);
    out
}

/// The vector of the `count` columns of a block whose element `a` is
/// the `entry` of `a`: a restriction. The columns are walked in slices
/// of `ROWS`, among the threads when the `total` states of the sector
/// are `min_rows` at least.
fn gather<T>(count: usize, total: usize, min_rows: usize, entry: T) -> Vec<Complex>
where
    T: Fn(usize) -> Complex + Sync,
{
    let fill = |first: usize, rows: &mut [Complex]| {
        for (offset, out) in rows.iter_mut().enumerate() {
            *out = entry(first + offset);
        }
    };
    let mut out = vec![Complex::ZERO; count];
    #[cfg(feature = "parallel")]
    if total >= min_rows {
        for_chunks_of(available_threads(), &mut out, ROWS, |first, rows| {
            fill(first, rows)
        });
        return out;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (total, min_rows);
    fill(0, &mut out);
    out
}

/// The vector of the columns of a dense `transform` restricted from the
/// vector `z` over its rows, `y[a] = sum_r conj(T[r, a]) z[r]`: the
/// columns cut in ranges, every range walking the rows in their order
/// and reading a row of the transform once, for its columns, the
/// transform keeping a row contiguous; a range a thread when the rows
/// are `min_rows` at least. The sum of a column is taken in the order of
/// the rows on one thread and among any number of them, and nothing is
/// held beside the vector `y`.
fn restrict_transformed(
    transform: &DenseMat,
    rows: usize,
    min_rows: usize,
    z: &[Complex],
) -> Vec<Complex> {
    let cols = transform.ncols();
    let raw = transform.as_slice();
    let mut y = vec![Complex::ZERO; cols];
    let range = |first: usize, columns: &mut [Complex]| {
        let last = first + columns.len();
        for (r, &value) in z.iter().enumerate() {
            let row = &raw[r * cols..r * cols + cols];
            for (out, &entry) in columns.iter_mut().zip(&row[first..last]) {
                *out += entry.conj() * value;
            }
        }
    };
    #[cfg(feature = "parallel")]
    if rows >= min_rows {
        let threads = available_threads();
        let parts = threads.min(cols / RESTRICT_COLUMNS).max(1);
        let width = cols.div_ceil(parts);
        for_chunks_of(threads, &mut y, width, |first, columns| {
            range(first, columns)
        });
        return y;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (rows, min_rows);
    range(0, &mut y);
    y
}

/// The vector of a parity block restricted from `z`, a vector over the
/// states of its sector: the column of a fixed state takes `z` on it,
/// the column of a pair the conjugates of its two coefficients. The
/// columns are numbered by ascending representative, so the
/// representatives of a slice of states fill a slice of columns: the
/// slices are treated together among the threads when the states are
/// `min_rows` at least.
fn restrict_images(basis: &ImageBasis, min_rows: usize, z: &[Complex]) -> Vec<Complex> {
    let total = basis.image.len();
    let value = |s: usize| {
        let t = basis.image[s];
        if t == s {
            z[s]
        } else {
            basis.coefficient(s).conj() * z[s] + basis.coefficient(t).conj() * z[t]
        }
    };
    let mut out = vec![Complex::ZERO; basis.dimension()];
    #[cfg(feature = "parallel")]
    if total >= min_rows {
        let chunks = total.div_ceil(ROWS);
        let mut starts = Vec::with_capacity(chunks + 1);
        let mut next = 0usize;
        for s in 0..total {
            if s.is_multiple_of(ROWS) {
                starts.push(next);
            }
            if basis.represents(s) {
                next += 1;
            }
        }
        starts.push(next);
        let mut parts = Vec::with_capacity(chunks);
        let mut rest = out.as_mut_slice();
        for pair in starts.windows(2) {
            let (head, tail) = rest.split_at_mut(pair[1] - pair[0]);
            parts.push(head);
            rest = tail;
        }
        map_items(available_threads(), parts, |index, columns| {
            let first = index * ROWS;
            let mut k = 0usize;
            for s in first..(first + ROWS).min(total) {
                if basis.represents(s) {
                    columns[k] = value(s);
                    k += 1;
                }
            }
        });
        return out;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = min_rows;
    let mut k = 0usize;
    for s in 0..total {
        if basis.represents(s) {
            out[k] = value(s);
            k += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::Xorshift64;

    use crate::blocks::Projection;
    use crate::hilbert::Sector;

    use crate::testing::{random, spin_up_fermions};

    #[test]
    fn fock_vectors_are_unchanged_and_dimensions_are_checked() {
        let sector = Sector::new(&spin_up_fermions(2), &[]).expect("sector");
        let basis = BlockBasis::Fock(sector);
        let x = random(basis.len(), &mut Xorshift64::new(19));
        assert_eq!(basis.lift(&x).expect("lift"), x);
        assert_eq!(basis.restrict(&x).expect("restrict"), x);
        assert!(matches!(basis.lift(&x[1..]), Err(Error::InvalidInput(_))));
        assert!(matches!(
            basis.restrict(&x[1..]),
            Err(Error::InvalidInput(_))
        ));
        let empty = BlockBasis::Projected(Projection::empty(basis.sector().clone()));
        assert!(matches!(empty.lift(&[]), Err(Error::InvalidInput(_))));
        assert!(matches!(empty.restrict(&x), Err(Error::InvalidInput(_))));
    }

    /// Over `PARALLEL_ROWS` states at least the lift through a dense
    /// transform, its restriction, the walk of the orbits and the lift
    /// of a structured block take the threads: their vectors are those
    /// of one thread, bit for bit. A dense transform of 65,600 rows and
    /// 192 columns, two entries at most in a row, a pseudo-random vector
    /// over the states and one over the columns.
    #[test]
    fn the_parallel_lifts_and_restrictions_are_the_serial_ones() {
        let rows = PARALLEL_ROWS + 64;
        let cols = 3 * 64;
        let mut transform = DenseMat::zeros_shape(rows, cols);
        for r in 0..rows {
            transform.set(r, (r * 7) % cols, Complex::from(0.125));
            if r % 3 == 0 {
                transform.add_to(r, (r + 5) % cols, Complex::from(0.25));
            }
        }
        let z = random(rows, &mut Xorshift64::new(0x2468));
        let x = random(cols, &mut Xorshift64::new(0x1357));
        let serial = restrict_transformed(&transform, rows, usize::MAX, &z);
        let parallel = restrict_transformed(&transform, rows, 1, &z);
        assert_eq!(serial.len(), cols);
        assert_eq!(serial, parallel);
        // the sum of every column in the order of the rows
        let mut expected = vec![Complex::ZERO; cols];
        for (r, &value) in z.iter().enumerate() {
            for (a, out) in expected.iter_mut().enumerate() {
                *out += transform.get(r, a).conj() * value;
            }
        }
        assert_eq!(serial, expected);
        // the lift through the transform, by rows
        let lift = |min_rows: usize| {
            gather(rows, rows, min_rows, |r| {
                (0..cols).map(|a| transform.get(r, a) * x[a]).sum()
            })
        };
        assert_eq!(lift(usize::MAX), lift(1));
        // the walk of the states of a structured lift
        let scatter = |min_rows: usize| {
            scatter(rows, min_rows, &x, |s| {
                Some(((s * 13) % cols, Complex::from(0.5)))
            })
        };
        assert_eq!(scatter(usize::MAX), scatter(1));
    }
}
