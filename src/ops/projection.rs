//
// Project : RustED (风荷)
// File    : src/ops/projection.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the lifting and the restriction of the vectors of a block projected
//           by orbits or by images, and the diagonal of its compression
//

use fir::complex::Complex;

#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
#[cfg(feature = "parallel")]
use rayon::slice::ParallelSliceMut;

use crate::blocks::{ImageBasis, OrbitBasis, OrbitTables};
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::TransitionTable;
use crate::sparse::Csr;

use crate::ops::step::chain;

use super::budget_plan::{ROWS, Stage, note, threads};
use super::fock_rows::FockRows;

/// Smallest number of columns a range of a restriction through a dense
/// transform takes: fewer ranges than threads when the block is narrow.
#[cfg(feature = "parallel")]
const RESTRICT_COLUMNS: usize = 64;

/// The coefficient of the state `position` of a momentum block in the
/// column of its orbit, the entry of the transform of the projection:
/// `p^{-1/2} A_r e^{-i k r}` from the lookup tables; `position` must be
/// held.
pub(super) fn orbit_coefficient(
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
pub(super) fn scatter<T>(total: usize, min_rows: usize, x: &[Complex], entry: T) -> Vec<Complex>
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
        out.par_chunks_mut(ROWS)
            .enumerate()
            .for_each(|(index, rows)| fill(index * ROWS, rows));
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
pub(super) fn gather<T>(count: usize, total: usize, min_rows: usize, entry: T) -> Vec<Complex>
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
        out.par_chunks_mut(ROWS)
            .enumerate()
            .for_each(|(index, rows)| fill(index * ROWS, rows));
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
pub(super) fn restrict_transformed(
    transform: &Matrix,
    rows: usize,
    min_rows: usize,
    z: &[Complex],
) -> Vec<Complex> {
    let cols = transform.ncols();
    let raw = transform.raw();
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
        let parts = threads().min(cols / RESTRICT_COLUMNS).max(1);
        let width = cols.div_ceil(parts);
        y.par_chunks_mut(width)
            .enumerate()
            .for_each(|(index, columns)| range(index * width, columns));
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
pub(super) fn restrict_images(basis: &ImageBasis, min_rows: usize, z: &[Complex]) -> Vec<Complex> {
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
        parts
            .into_par_iter()
            .enumerate()
            .for_each(|(index, columns)| {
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

/// The diagonal of the operator compressed into a block: one pass of the
/// row collection over the states held. For a row `r'` the terms of the
/// adjoint are applied to its state, and a term landing on the column
/// state `r` with the coefficient `a_r` gives `O[r', r] = conj(a_r)` as
/// in the product; the element of the diagonal of the column is
/// `Re(conj(c_r') conj(a_r) c_r)`, `c` the coefficients of the lift.
/// The conjugate goes with the coefficient of the row, not with the one
/// of the landing state: otherwise a momentum block of a complex phase
/// gets the transpose of the operator.
pub(super) fn compressed_diagonal(
    fock: &FockRows<'_>,
    count: usize,
    column: impl Fn(usize) -> u32,
    coefficient: impl Fn(usize) -> Complex,
) -> Vec<f64> {
    let sector = fock.sector;
    let mut diagonal = vec![0.0f64; count];
    for row in 0..sector.len() {
        let a = column(row);
        if a == u32::MAX {
            continue;
        }
        let lifted = coefficient(row).conj();
        let state = sector.state(row);
        for term in &fock.adjoint {
            let Some((target, amplitude)) = chain(&term.steps, state) else {
                continue;
            };
            let other = if target == state {
                Some(row)
            } else {
                sector.position(target)
            };
            if let Some(other) = other
                && column(other) == a
            {
                let value = term.coef * Complex::from(amplitude);
                diagonal[a as usize] += (lifted * value.conj() * coefficient(other)).re;
            }
        }
    }
    diagonal
}

/// The sparse matrix of the transition `table` on `dim` states, its
/// longest row holding at most `longest` entries, checked to be
/// Hermitian when `check`.
///
/// # Errors
/// Returns the errors of `TransitionTable::to_csr_within` and of
/// `Csr::check_hermitian`.
pub(super) fn to_matrix(
    table: &TransitionTable,
    dim: usize,
    longest: usize,
    check: bool,
) -> Result<Csr, Error> {
    note(Stage::Conversion);
    let matrix = table.to_csr_within(dim, dim, Some(longest))?;
    if check {
        matrix.check_hermitian()?;
    }
    Ok(matrix)
}
