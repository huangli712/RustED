//
// Project : RustED (风荷)
// File    : src/sparse.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the operations of the sparse matrix RustED needs and the Csr
//           of Fir lacks, as its extension CsrExt
//

use fir::complex::Complex;
use fir::sparse::Csr;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, for_chunks_of};

use crate::error::Error;

use crate::dense::hermiticity;

/// Hermiticity tolerance relative to the Frobenius norm.
const HERMITICITY_TOLERANCE: f64 = 1e-12;

/// Rows of one task of the product: the rows are handed to the threads
/// in slices of this many, the sum of a row is never split.
#[cfg(feature = "parallel")]
const ROWS: usize = 4096;

/// The operations of the sparse matrix RustED needs and the `Csr` of
/// Fir lacks.
pub trait CsrExt {
    /// `Csr::mat_vec` with the rows shared among the threads when the
    /// matrix has `min_rows` rows at least, under the feature
    /// `parallel`: the rows are handed to the threads in slices of
    /// `ROWS`, the sum of a row is never split, so the product is that
    /// of `Csr::mat_vec` to the bit.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `x` does not have one element
    /// per column.
    fn matvec_shared(&self, x: &[Complex], min_rows: usize) -> Result<Vec<Complex>, Error>;

    /// Check that the matrix is Hermitian, comparing each entry with
    /// the conjugate of its transpose.
    ///
    /// # Panics
    /// Panics when the matrix is not square, as `Csr::hermiticity` does.
    ///
    /// # Errors
    /// Returns `Error::HermiticityViolation` when the violation
    /// `Csr::hermiticity` reports, `max |A_ij - A_ji^*|`, is non-finite or exceeds
    /// `1e-12` times the Frobenius norm of the entries.
    fn check_hermitian(&self) -> Result<(), Error>;
}

impl CsrExt for Csr {
    fn matvec_shared(&self, x: &[Complex], min_rows: usize) -> Result<Vec<Complex>, Error> {
        if x.len() != self.ncols() {
            return Err(Error::InvalidInput(format!(
                "Csr::matvec_shared: the vector has {} elements, the matrix {cols} columns",
                x.len(),
                cols = self.ncols()
            )));
        }
        #[cfg(feature = "parallel")]
        if self.nrows() >= min_rows {
            let mut y = vec![Complex::ZERO; self.nrows()];
            for_chunks_of(available_threads(), &mut y, ROWS, |first, rows| {
                self.mat_vec_rows_into(first, x, rows);
            });
            return Ok(y);
        }
        #[cfg(not(feature = "parallel"))]
        let _ = min_rows;
        Ok(self.mat_vec(x))
    }

    fn check_hermitian(&self) -> Result<(), Error> {
        let (violation, tolerance) = hermiticity(
            self.hermiticity(),
            HERMITICITY_TOLERANCE,
            self.values().iter(),
        );
        if !violation.is_finite() || violation > tolerance {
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

    use fir::rng::{Rng, Xorshift64};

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

    /// The product with the rows shared among the threads is the serial
    /// one to the bit, over several slices of rows; a short vector is
    /// refused as by `Csr::mat_vec`.
    #[test]
    fn the_shared_product_is_the_serial_one() {
        let mut rng = Xorshift64::new(97);
        let (rows, cols) = (9_000, 11);
        let entries = triples(rows, cols, 27_000, &mut rng);
        let csr = Csr::from_entries(rows, cols, entries);
        let x: Vec<Complex> = triples(1, cols, cols, &mut rng)
            .into_iter()
            .map(|(_, _, value)| value)
            .collect();
        let serial = csr.mat_vec(&x);
        assert_eq!(csr.matvec_shared(&x, 1).expect("shared"), serial);
        assert_eq!(
            csr.matvec_shared(&x, rows).expect("at the threshold"),
            serial
        );
        assert_eq!(csr.matvec_shared(&x, rows + 1).expect("serial"), serial);
        let short = vec![Complex::ZERO; cols - 1];
        assert!(matches!(
            csr.matvec_shared(&short, 1),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A non-finite violation must not pass the relative tolerance check.
    #[test]
    fn non_finite_violation_is_rejected() {
        let csr = Csr::from_entries(1, 1, vec![(0, 0, Complex::new(f64::NAN, 0.0))]);
        assert!(matches!(
            csr.check_hermitian(),
            Err(Error::HermiticityViolation { violation, .. }) if violation.is_nan()
        ));
    }

    /// The Hermiticity check is relative to the Frobenius norm of the
    /// entries: a Hermitian matrix passes, a perturbed one is refused
    /// with its violation and the tolerance, and so is one whose
    /// violation is small beside a norm beyond the largest number.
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
            .check_hermitian()
            .expect("hermitian");
        let mut broken = vec![
            (0, 0, Complex::ONE),
            (1, 1, Complex::from(2.0)),
            (0, 1, value),
            (1, 0, value.conj()),
        ];
        broken.push((1, 0, Complex::from(1e-3)));
        let csr = Csr::from_entries(2, 2, broken);
        let err = csr.check_hermitian().expect_err("not hermitian");
        assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
        // a norm beyond the largest number leaves the check relative
        let huge = vec![
            (0, 0, Complex::from(1.4e308)),
            (1, 1, Complex::from(1.4e308)),
            (0, 1, Complex::from(1e307)),
        ];
        let err = Csr::from_entries(2, 2, huge)
            .check_hermitian()
            .expect_err("not hermitian, huge entries");
        assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
    }
}
