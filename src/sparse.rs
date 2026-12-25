//
// Project : RustED (风荷)
// File    : src/sparse.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : sparse matrices in the compressed sparse row format
//

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;

use crate::dense::hermiticity;
#[cfg(feature = "parallel")]
use crate::parallel::par_chunks;

/// Largest dense matrix `Csr::to_dense` builds, in bytes.
const DENSE_LIMIT: usize = 64 << 20;

/// Hermiticity tolerance relative to the Frobenius norm.
const HERMITICITY_TOLERANCE: f64 = 1e-12;

/// Rows of one task of the product: the rows are handed to the threads
/// in slices of this many, the sum of a row is never split.
#[cfg(feature = "parallel")]
const ROWS: usize = 4096;

/// A matrix in the compressed sparse row format: the entries of a row
/// are contiguous, with ascending columns.
#[derive(Clone, Debug, PartialEq)]
pub struct Csr {
    /// Number of rows.
    nrows: usize,

    /// Number of columns.
    ncols: usize,

    /// For each row, the position of its first entry in `cols` and
    /// `values`; the last element is the number of entries.
    row_ptr: Vec<usize>,

    /// Column of each entry.
    cols: Vec<usize>,

    /// Value of each entry.
    values: Vec<Complex>,
}

impl Csr {
    /// The `rows * cols` matrix of the `(row, column, value)` triples
    /// `entries` in any order: equal positions are summed and zero
    /// values dropped.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when a triple lies outside the
    /// matrix.
    pub fn from_entries(
        rows: usize,
        cols: usize,
        entries: Vec<(usize, usize, Complex)>,
    ) -> Result<Csr, Error> {
        Csr::from_entries_within(rows, cols, entries, None)
    }

    /// `from_entries` with the buffer that sorts the entries of a row
    /// reserved for `longest` entries when it is given: no buffer grows
    /// while every row holds at most that many entries.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when a triple lies outside the
    /// matrix.
    pub(crate) fn from_entries_within(
        rows: usize,
        cols: usize,
        entries: Vec<(usize, usize, Complex)>,
        longest: Option<usize>,
    ) -> Result<Csr, Error> {
        for &(row, col, _) in &entries {
            if row >= rows || col >= cols {
                return Err(Error::InvalidInput(format!(
                    "Csr::from_entries: ({row}, {col}) lies outside the {rows}x{cols} matrix"
                )));
            }
        }
        // counting sort by row: `start[row]..start[row + 1]` receives
        // the entries of the row
        let mut start = vec![0usize; rows + 1];
        for &(row, _, _) in &entries {
            start[row + 1] += 1;
        }
        for row in 0..rows {
            start[row + 1] += start[row];
        }
        let mut next = start.clone();
        let mut sorted_cols = vec![0usize; entries.len()];
        let mut sorted_values = vec![Complex::ZERO; entries.len()];
        for (row, col, value) in entries {
            let k = next[row];
            next[row] += 1;
            sorted_cols[k] = col;
            sorted_values[k] = value;
        }
        // sort the columns within each row and merge the equal
        // positions, compacting in place: the written entries never
        // reach the unread ones
        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut written = 0usize;
        row_ptr.push(0);
        let mut line: Vec<(usize, Complex)> = match longest {
            Some(longest) => Vec::with_capacity(longest),
            None => Vec::new(),
        };
        for row in 0..rows {
            let (from, to) = (start[row], start[row + 1]);
            line.clear();
            line.extend(
                sorted_cols[from..to]
                    .iter()
                    .zip(&sorted_values[from..to])
                    .map(|(&col, &value)| (col, value)),
            );
            line.sort_unstable_by_key(|&(col, _)| col);
            let first = written;
            for &(col, value) in &line {
                if written > first && sorted_cols[written - 1] == col {
                    sorted_values[written - 1] += value;
                } else {
                    sorted_cols[written] = col;
                    sorted_values[written] = value;
                    written += 1;
                }
            }
            let mut kept = first;
            for k in first..written {
                if sorted_values[k] != Complex::ZERO {
                    sorted_cols[kept] = sorted_cols[k];
                    sorted_values[kept] = sorted_values[k];
                    kept += 1;
                }
            }
            written = kept;
            row_ptr.push(written);
        }
        sorted_cols.truncate(written);
        sorted_values.truncate(written);
        Ok(Csr {
            nrows: rows,
            ncols: cols,
            row_ptr,
            cols: sorted_cols,
            values: sorted_values,
        })
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// The row pointers: `row_ptr[row]..row_ptr[row + 1]` is the range
    /// of the entries of the row.
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// Column of each entry.
    pub fn cols(&self) -> &[usize] {
        &self.cols
    }

    /// Value of each entry.
    pub fn values(&self) -> &[Complex] {
        &self.values
    }

    /// Memory of the matrix in bytes: each entry a column index and a
    /// value, and a row pointer per row.
    pub fn bytes(&self) -> usize {
        self.nnz() * (size_of::<usize>() + size_of::<Complex>())
            + self.row_ptr.len() * size_of::<usize>()
    }

    /// Memory the matrix holds, in bytes, by the capacity of its
    /// allocations: the columns, the values and the row pointers.
    pub(crate) fn capacity_bytes(&self) -> usize {
        (self.cols.capacity() + self.row_ptr.capacity()) * size_of::<usize>()
            + self.values.capacity() * size_of::<Complex>()
    }

    /// The element `(row, col)`, zero when the matrix holds no entry
    /// there.
    ///
    /// # Panics
    /// Panics when `(row, col)` lies outside the matrix.
    pub fn get(&self, row: usize, col: usize) -> Complex {
        assert!(
            row < self.nrows && col < self.ncols,
            "Csr::get: ({row}, {col}) lies outside the {}x{} matrix",
            self.nrows,
            self.ncols
        );
        self.cols[self.row_ptr[row]..self.row_ptr[row + 1]]
            .binary_search(&col)
            .map(|k| self.values[self.row_ptr[row] + k])
            .unwrap_or(Complex::ZERO)
    }

    /// The product `A x` of the matrix by the vector `x`, on one thread.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `x` does not have one element
    /// per column.
    pub fn matvec(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.matvec_shared(x, usize::MAX)
    }

    /// `matvec` with the rows shared among the threads when the matrix
    /// has `min_rows` rows at least, under the feature `parallel`: the
    /// rows are handed to the threads in slices of `ROWS`, the sum of a
    /// row is never split, so the product is that of `matvec` to the
    /// bit.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `x` does not have one element
    /// per column.
    pub(crate) fn matvec_shared(
        &self,
        x: &[Complex],
        min_rows: usize,
    ) -> Result<Vec<Complex>, Error> {
        if x.len() != self.ncols {
            return Err(Error::InvalidInput(format!(
                "Csr::matvec: the vector has {} elements, the matrix {cols} columns",
                x.len(),
                cols = self.ncols
            )));
        }
        let product = |first: usize, rows: &mut [Complex]| {
            for (offset, y_row) in rows.iter_mut().enumerate() {
                let row = first + offset;
                let mut sum = Complex::ZERO;
                for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                    sum += self.values[k] * x[self.cols[k]];
                }
                *y_row = sum;
            }
        };
        let mut y = vec![Complex::ZERO; self.nrows];
        #[cfg(feature = "parallel")]
        if self.nrows >= min_rows {
            par_chunks(&mut y, ROWS, |index, rows| product(index * ROWS, rows));
            return Ok(y);
        }
        #[cfg(not(feature = "parallel"))]
        let _ = min_rows;
        product(0, &mut y);
        Ok(y)
    }

    /// The dense matrix, for a small matrix only.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the matrix has no row or no
    /// column, a dense matrix having at least one of each, and
    /// `Error::CapacityExceeded` when the dense matrix would exceed
    /// 64 MiB.
    pub fn to_dense(&self) -> Result<DenseMat, Error> {
        if self.nrows == 0 || self.ncols == 0 {
            return Err(Error::InvalidInput(format!(
                "Csr::to_dense: the matrix is {}x{}, a dense matrix has at least one row and one column",
                self.nrows, self.ncols
            )));
        }
        let requested = self
            .nrows
            .checked_mul(self.ncols)
            .and_then(|n| n.checked_mul(size_of::<Complex>()))
            .unwrap_or(usize::MAX);
        if requested > DENSE_LIMIT {
            return Err(Error::CapacityExceeded {
                requested,
                limit: DENSE_LIMIT,
            });
        }
        let mut out = DenseMat::zeros_shape(self.nrows, self.ncols);
        for row in 0..self.nrows {
            for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                out.set(row, self.cols[k], self.values[k]);
            }
        }
        Ok(out)
    }

    /// Check that the matrix is Hermitian, comparing each entry with
    /// the conjugate of its transpose.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the matrix is not square and
    /// `Error::HermiticityViolation` when `max |A_ij - A_ji^*|` exceeds
    /// `1e-12` times the Frobenius norm.
    pub fn check_hermitian(&self) -> Result<(), Error> {
        if self.nrows != self.ncols {
            return Err(Error::InvalidInput(format!(
                "Csr::check_hermitian: the matrix is {}x{}",
                self.nrows, self.ncols
            )));
        }
        let mut worst = 0.0f64;
        for row in 0..self.nrows {
            for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                let mirror = self.get(self.cols[k], row).conj();
                worst = worst.max((self.values[k] - mirror).abs());
            }
        }
        let (violation, tolerance) = hermiticity(worst, HERMITICITY_TOLERANCE, self.values.iter());
        if violation > tolerance {
            return Err(Error::HermiticityViolation {
                violation,
                tolerance,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng as _, Xorshift64};

    use crate::testing::assert_close;

    /// A random index below `n`.
    fn pick(n: usize, rng: &mut Xorshift64) -> usize {
        ((rng.next_f64() * n as f64) as usize).min(n - 1)
    }

    /// A random list of `nnz` `(row, column, value)` triples of a
    /// `rows * cols` matrix, with repeated positions.
    fn triples(
        rows: usize,
        cols: usize,
        nnz: usize,
        rng: &mut Xorshift64,
    ) -> Vec<(usize, usize, Complex)> {
        (0..nnz)
            .map(|_| {
                let value = Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5);
                (pick(rows, rng), pick(cols, rng), value)
            })
            .collect()
    }

    /// The dense matrix of the triples, the equal positions summed.
    fn dense_of(entries: &[(usize, usize, Complex)], rows: usize, cols: usize) -> DenseMat {
        let mut out = DenseMat::zeros_shape(rows, cols);
        for &(row, col, value) in entries {
            out.add_to(row, col, value);
        }
        out
    }

    /// The matrix is its triples: element by element, also where it
    /// holds no entry, and its product with a vector is that of the
    /// dense matrix.
    #[test]
    fn is_the_dense_matrix() {
        let mut rng = Xorshift64::new(41);
        let (rows, cols) = (9, 7);
        let entries = triples(rows, cols, 40, &mut rng);
        let dense = dense_of(&entries, rows, cols);
        let csr = Csr::from_entries(rows, cols, entries).expect("csr");
        assert_eq!((csr.nrows(), csr.ncols()), (rows, cols));
        for row in 0..rows {
            assert!(csr.cols()[csr.row_ptr()[row]..csr.row_ptr()[row + 1]].is_sorted());
            for col in 0..cols {
                assert_eq!(csr.get(row, col), dense.get(row, col), "({row}, {col})");
            }
        }
        assert_close(&csr.to_dense().expect("dense"), &dense, 0.0);
        let x: Vec<Complex> = triples(1, cols, cols, &mut rng)
            .into_iter()
            .map(|(_, _, value)| value)
            .collect();
        let y = csr.matvec(&x).expect("matvec");
        for (row, &got) in y.iter().enumerate() {
            let mut sum = Complex::ZERO;
            for (col, &value) in x.iter().enumerate() {
                sum += dense.get(row, col) * value;
            }
            assert!((got - sum).abs() < 1e-15, "row {row}");
        }
    }

    /// The product with the rows shared among the threads is the serial
    /// one to the bit, over several slices of rows; a short vector is
    /// refused as by `matvec`.
    #[test]
    fn the_shared_product_is_the_serial_one() {
        let mut rng = Xorshift64::new(97);
        let (rows, cols) = (9_000, 11);
        let entries = triples(rows, cols, 27_000, &mut rng);
        let csr = Csr::from_entries(rows, cols, entries).expect("csr");
        let x: Vec<Complex> = triples(1, cols, cols, &mut rng)
            .into_iter()
            .map(|(_, _, value)| value)
            .collect();
        let serial = csr.matvec(&x).expect("serial");
        assert_eq!(csr.matvec_shared(&x, 1).expect("shared"), serial);
        assert_eq!(
            csr.matvec_shared(&x, rows).expect("at the threshold"),
            serial
        );
        let short = vec![Complex::ZERO; cols - 1];
        assert!(matches!(
            csr.matvec_shared(&short, 1),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Equal positions are summed, zero values dropped, and the columns
    /// of a row ascend.
    #[test]
    fn merges_and_drops() {
        let entries = vec![
            (0, 1, Complex::ONE),
            (1, 0, Complex::from(2.0)),
            (0, 1, -Complex::ONE),
            (0, 0, Complex::ZERO),
        ];
        let csr = Csr::from_entries(2, 2, entries).expect("csr");
        assert_eq!(csr.nnz(), 1);
        assert_eq!(csr.get(0, 1), Complex::ZERO);
        assert_eq!(csr.get(1, 0), Complex::from(2.0));
        assert_eq!(csr.cols(), &[0]);
        assert_eq!(csr.values(), &[Complex::from(2.0)]);
        assert_eq!(csr.row_ptr(), &[0, 0, 1]);
        assert_eq!(Csr::from_entries(0, 0, Vec::new()).expect("csr").nnz(), 0);
    }

    /// An entry outside the matrix, a vector of the wrong length, the dense
    /// form of a matrix without a row and a dense matrix over the limit
    /// are rejected.
    #[test]
    fn rejects_invalid_uses() {
        let one = vec![(0, 0, Complex::ONE)];
        let err = Csr::from_entries(1, 1, vec![(0, 1, Complex::ONE)]).expect_err("column");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let err = Csr::from_entries(1, 1, vec![(1, 0, Complex::ONE)]).expect_err("row");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let csr = Csr::from_entries(1, 1, one).expect("csr");
        let err = csr.matvec(&[]).expect_err("length");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let empty = Csr::from_entries(0, 0, Vec::new()).expect("csr");
        let err = empty.to_dense().expect_err("empty");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let big = Csr::from_entries(3000, 3000, vec![(0, 0, Complex::ONE)]).expect("csr");
        let err = big.to_dense().expect_err("limit");
        assert!(
            matches!(err, Error::CapacityExceeded { requested, limit } if requested == 3000 * 3000 * size_of::<Complex>() && limit == DENSE_LIMIT),
            "{err:?}"
        );
    }

    /// A Hermitian matrix passes the check, a perturbed or a non-square
    /// matrix is rejected.
    #[test]
    fn hermiticity() {
        let value = Complex::new(0.5, 0.25);
        let hermitian = vec![
            (0, 0, Complex::ONE),
            (1, 1, Complex::from(2.0)),
            (0, 1, value),
            (1, 0, value.conj()),
        ];
        Csr::from_entries(2, 2, hermitian)
            .expect("csr")
            .check_hermitian()
            .expect("hermitian");
        let mut broken = vec![
            (0, 0, Complex::ONE),
            (1, 1, Complex::from(2.0)),
            (0, 1, value),
            (1, 0, value.conj()),
        ];
        broken.push((1, 0, Complex::from(1e-3)));
        let csr = Csr::from_entries(2, 2, broken).expect("csr");
        let err = csr.check_hermitian().expect_err("not hermitian");
        assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
        // a norm beyond the largest number leaves the check relative
        let huge = vec![
            (0, 0, Complex::from(1.4e308)),
            (1, 1, Complex::from(1.4e308)),
            (0, 1, Complex::from(1e307)),
        ];
        let err = Csr::from_entries(2, 2, huge)
            .expect("csr")
            .check_hermitian()
            .expect_err("not hermitian, huge entries");
        assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
        let err = Csr::from_entries(1, 2, vec![(0, 1, Complex::ONE)])
            .expect("csr")
            .check_hermitian()
            .expect_err("not square");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// The memory is the entries plus the row pointers.
    #[test]
    fn memory_formula() {
        let mut entries = Vec::new();
        for k in 0..5 {
            entries.push((k % 3, k, Complex::ONE));
        }
        let csr = Csr::from_entries(3, 5, entries).expect("csr");
        assert_eq!(csr.nnz(), 5);
        assert_eq!(
            csr.bytes(),
            5 * (size_of::<usize>() + size_of::<Complex>()) + 4 * size_of::<usize>()
        );
    }
}
