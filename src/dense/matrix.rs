//
// Project : RustED (风荷)
// File    : src/dense/matrix.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the operations of the dense complex matrix RustED needs and
//           the DenseMat of Fir lacks, as its extension MatrixExt
//

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::linalg::block_product;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, for_chunks_of};

use crate::error::Error;

/// The bytes of rows of a product one block holds: the block stays in the
/// cache of its thread while the rows of `right` pass over it.
const BLOCK_BYTES: usize = 1 << 19;

/// The products of at least so many complex multiply-adds are shared
/// among the threads.
#[cfg(feature = "parallel")]
const PARALLEL_PRODUCT: usize = 1 << 22;

/// The operations of the dense complex matrix RustED needs and the
/// `DenseMat` of Fir lacks.
///
/// The trait holds no `scale`: `DenseMat::scale` scales the matrix in
/// place, and the matrix scaled by `z` is `DenseMat::scaled`.
pub trait MatrixExt: Sized {
    /// The sum `self + other`, element by element.
    ///
    /// # Panics
    /// Panics if the shapes differ.
    fn add(&self, other: &Self) -> Self;

    /// The difference `self - other`, element by element.
    ///
    /// # Panics
    /// Panics if the shapes differ.
    fn sub(&self, other: &Self) -> Self;

    /// The Hermitian part `(A + A^dag) / 2` of the square matrix.
    ///
    /// # Panics
    /// Panics if the matrix is not square.
    fn hermitian_part(&self) -> Self;

    /// The elementwise product `A_ij B_ji`: `B` the same operator as
    /// `A` from the rows back to the columns.
    fn hadamard_reverse(&self, other: &Self) -> Self;

    /// The product `self * other`: an element takes the rows of `other`
    /// one after the other, in the order of the elements of its row of
    /// `self`, the exact zeros skipped. The rows of the product are
    /// taken in blocks, so that a row of `other` serves a whole block
    /// instead of one row, and the blocks are shared among the threads
    /// when the feature `parallel` is on and the product is large,
    /// enough of them to feed every thread: the value of an element is
    /// the same whatever the block or the thread.
    ///
    /// # Panics
    /// Panics if the shapes do not match.
    fn matmul(&self, other: &Self) -> Self;

    /// The diagonal of the product `self * other`, the values of
    /// [`MatrixExt::matmul`] bit for bit, without the product: an
    /// element takes the rows of `other` one after the other, the
    /// exact zeros skipped.
    ///
    /// # Panics
    /// Panics if the shapes do not match.
    fn diagonal_of_product(&self, other: &Self) -> Vec<Complex>;

    /// The inverse of the square matrix by the Gauss-Jordan elimination
    /// with partial pivoting.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a singular matrix.
    fn invert(&self) -> Result<Self, Error>;

    /// Whether every element is finite.
    fn is_finite(&self) -> bool;
}

impl MatrixExt for DenseMat {
    fn add(&self, other: &Self) -> Self {
        combined(self, other, "add", |a, b| a + b)
    }

    fn sub(&self, other: &Self) -> Self {
        combined(self, other, "sub", |a, b| a - b)
    }

    fn hermitian_part(&self) -> Self {
        let size = self.nrows();
        assert_eq!(
            size,
            self.ncols(),
            "DenseMat::hermitian_part: {}x{} is not square",
            size,
            self.ncols()
        );
        let a = self.as_slice();
        let mut out = vec![Complex::ZERO; size * size];
        for i in 0..size {
            for j in 0..size {
                out[i * size + j] = (a[i * size + j] + a[j * size + i].conj()).scale(0.5);
            }
        }
        DenseMat::from_vec(size, size, out)
    }

    fn hadamard_reverse(&self, other: &Self) -> Self {
        let (rows, cols) = (self.nrows(), self.ncols());
        let (a, b) = (self.as_slice(), other.as_slice());
        let mut out = vec![Complex::ZERO; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                out[i * cols + j] = a[i * cols + j] * b[j * other.ncols() + i];
            }
        }
        DenseMat::from_vec(rows, cols, out)
    }

    fn matmul(&self, other: &Self) -> Self {
        let (rows, inner, cols) = (self.nrows(), self.ncols(), other.ncols());
        assert_eq!(
            inner,
            other.nrows(),
            "DenseMat::matmul: {}x{} times {}x{}",
            rows,
            inner,
            other.nrows(),
            cols
        );
        let mut out = DenseMat::zeros_shape(rows, cols);
        let cached = BLOCK_BYTES / size_of::<Complex>() / cols;
        #[cfg(feature = "parallel")]
        if rows.saturating_mul(inner).saturating_mul(cols) >= PARALLEL_PRODUCT {
            let threads = available_threads();
            let block = cached.clamp(1, (rows / (4 * threads)).max(1));
            for_chunks_of(
                threads,
                out.as_slice_mut(),
                block * cols,
                |start, rows_of_out| {
                    let first = start / cols * inner;
                    let stop = first + rows_of_out.len() / cols * inner;
                    block_product(
                        &self.as_slice()[first..stop],
                        rows_of_out,
                        other.as_slice(),
                        inner,
                        cols,
                    );
                },
            );
            return out;
        }
        let block = cached.clamp(1, rows);
        for (rows_of_out, rows_of_left) in out
            .as_slice_mut()
            .chunks_mut(block * cols)
            .zip(self.as_slice().chunks(block * inner))
        {
            block_product(rows_of_left, rows_of_out, other.as_slice(), inner, cols);
        }
        out
    }

    fn diagonal_of_product(&self, other: &Self) -> Vec<Complex> {
        let (rows, inner, cols) = (self.nrows(), self.ncols(), other.ncols());
        assert_eq!(
            inner,
            other.nrows(),
            "DenseMat::diagonal_of_product: {}x{} times {}x{}",
            rows,
            inner,
            other.nrows(),
            cols
        );
        let mut diagonal = vec![Complex::ZERO; rows.min(cols)];
        for (n, sum) in diagonal.iter_mut().enumerate() {
            for (k, row) in other.as_slice().chunks_exact(cols).enumerate() {
                let value = self.as_slice()[n * inner + k];
                if value == Complex::ZERO {
                    continue;
                }
                *sum += value * row[n];
            }
        }
        diagonal
    }

    fn invert(&self) -> Result<Self, Error> {
        let size = self.nrows();
        assert_eq!(
            size,
            self.ncols(),
            "DenseMat::invert: {}x{} is not square",
            size,
            self.ncols()
        );
        let mut work = self.as_slice().to_vec();
        let mut inverse = vec![Complex::ZERO; size * size];
        for i in 0..size {
            inverse[i * (size + 1)] = Complex::ONE;
        }
        for col in 0..size {
            let pivot = (col..size)
                .max_by(|&x, &y| {
                    work[x * size + col]
                        .abs()
                        .total_cmp(&work[y * size + col].abs())
                })
                .expect("a column");
            let lead = work[pivot * size + col];
            if lead.abs() <= 1e-300 {
                return Err(Error::InvalidInput(format!(
                    "DenseMat::invert: the matrix is singular in column {col}"
                )));
            }
            for k in 0..size {
                if pivot != col {
                    work.swap(pivot * size + k, col * size + k);
                    inverse.swap(pivot * size + k, col * size + k);
                }
                inverse[col * size + k] /= lead;
                work[col * size + k] /= lead;
            }
            for r in 0..size {
                if r != col {
                    let factor = work[r * size + col];
                    if factor != Complex::ZERO {
                        for k in 0..size {
                            work[r * size + k] = work[r * size + k] - factor * work[col * size + k];
                            inverse[r * size + k] =
                                inverse[r * size + k] - factor * inverse[col * size + k];
                        }
                    }
                }
            }
        }
        Ok(DenseMat::from_vec(size, size, inverse))
    }

    fn is_finite(&self) -> bool {
        self.as_slice().iter().all(|z| z.is_finite())
    }
}

/// Two matrices of the same shape combined element by element.
fn combined(
    a: &DenseMat,
    b: &DenseMat,
    what: &str,
    join: impl Fn(Complex, Complex) -> Complex,
) -> DenseMat {
    assert_eq!(
        (a.nrows(), a.ncols()),
        (b.nrows(), b.ncols()),
        "DenseMat::{what}: {}x{} against {}x{}",
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols()
    );
    let data = a
        .as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(&x, &y)| join(x, y))
        .collect();
    DenseMat::from_vec(a.nrows(), a.ncols(), data)
}

/// The square orbital matrix `h` over the spin orbitals `2 a + s`, the
/// same for the spin up and down: the Kronecker product `h (x) I_2`, of
/// twice the order.
pub fn with_spin(h: &DenseMat) -> DenseMat {
    let n = h.nrows();
    let mut full = DenseMat::zeros(2 * n);
    for a in 0..n {
        for b in 0..n {
            full.set(2 * a, 2 * b, h.get(a, b));
            full.set(2 * a + 1, 2 * b + 1, h.get(a, b));
        }
    }
    full
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng, Xorshift64};

    /// Constructors, element access and the real conversion round-trip.
    #[test]
    fn constructors_element_access_and_the_real_conversion_round_trip_agree() {
        let mut m = DenseMat::zeros_shape(2, 3);
        assert_eq!((m.nrows(), m.ncols()), (2, 3));
        m.set(1, 2, Complex::new(1.0, -1.0));
        m.add_to(1, 2, Complex::new(0.5, 1.0));
        assert_eq!(m.get(1, 2), Complex::new(1.5, 0.0));
        assert_eq!(m.as_slice()[3 + 2], Complex::new(1.5, 0.0));
        let eye = DenseMat::identity(3);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { Complex::ONE } else { Complex::ZERO };
                assert_eq!(eye.get(i, j), expected);
            }
        }
        let r = DenseMat::from_real(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(r.get(0, 1), Complex::from(2.0));
        let v = DenseMat::from_vec(2, 2, r.as_slice().to_vec());
        assert_eq!(v, r);
    }

    /// A matrix has at least one row and one column: `zeros` refuses the
    /// size zero.
    #[test]
    #[should_panic(expected = "DenseMat shape must be >= 1, got 0x0")]
    fn zeros_refuses_the_size_zero() {
        let _ = DenseMat::zeros(0);
    }

    /// `identity` refuses the size zero.
    #[test]
    #[should_panic(expected = "DenseMat shape must be >= 1, got 0x0")]
    fn identity_refuses_the_size_zero() {
        let _ = DenseMat::identity(0);
    }

    /// `zeros_shape` refuses a shape with a zero.
    #[test]
    #[should_panic(expected = "DenseMat shape must be >= 1, got 0x3")]
    fn zeros_shape_refuses_a_shape_with_a_zero() {
        let _ = DenseMat::zeros_shape(0, 3);
    }

    /// `from_vec` refuses a shape with a zero before the length of the
    /// data is compared.
    #[test]
    #[should_panic(expected = "DenseMat: shape must be >= 1, got 2x0")]
    fn from_vec_refuses_a_shape_with_a_zero() {
        let _ = DenseMat::from_vec(2, 0, Vec::new());
    }

    /// `from_real` refuses a shape with a zero before the length of the
    /// data is compared.
    #[test]
    #[should_panic(expected = "DenseMat: shape must be >= 1, got 0x2")]
    fn from_real_refuses_a_shape_with_a_zero() {
        let _ = DenseMat::from_real(0, 2, &[]);
    }

    /// The adjoint and the product.
    #[test]
    fn the_adjoint_and_the_product_agree_with_their_definitions() {
        let a = DenseMat::from_real(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = DenseMat::from_real(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let c = a.matmul(&b);
        assert_eq!((c.nrows(), c.ncols()), (2, 2));
        assert_eq!(c.get(0, 0), Complex::from(4.0));
        assert_eq!(c.get(1, 1), Complex::from(11.0));
        let d = a.adjoint();
        assert_eq!((d.nrows(), d.ncols()), (3, 2));
        assert_eq!(d.get(2, 1), Complex::from(6.0));
        let z = DenseMat::from_vec(1, 1, vec![Complex::new(0.0, 1.0)]);
        assert_eq!(z.adjoint().get(0, 0), Complex::new(0.0, -1.0));
        assert_eq!(a.matmul(&a.adjoint()).get(0, 0), Complex::from(14.0));
    }

    /// A random matrix of the shape with a tenth of exact zeros.
    fn scattered(rows: usize, cols: usize, rng: &mut Xorshift64) -> DenseMat {
        let mut a = DenseMat::zeros_shape(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                if rng.next_f64() > 0.1 {
                    a.set(
                        i,
                        j,
                        Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                    );
                }
            }
        }
        a
    }

    /// The product element by element: the definition of the product,
    /// the order of the sums of one element.
    fn elementwise(left: &DenseMat, right: &DenseMat) -> DenseMat {
        let mut out = DenseMat::zeros_shape(left.nrows(), right.ncols());
        for i in 0..left.nrows() {
            for k in 0..left.ncols() {
                let a = left.get(i, k);
                if a == Complex::ZERO {
                    continue;
                }
                for j in 0..right.ncols() {
                    out.add_to(i, j, a * right.get(k, j));
                }
            }
        }
        out
    }

    /// `matmul` is the product element by element, bit for bit: the
    /// zeros of `left` skipped by both, several blocks of rows above the
    /// parallel threshold, a partial last block and products below it.
    #[test]
    fn the_product_is_the_sum_of_the_rows() {
        let mut rng = Xorshift64::new(2026_1205);
        for (rows, inner, cols) in [
            (170, 200, 130),
            (7, 5, 9),
            (3000, 1, 40),
            (1, 1, 1),
            (64, 65, 63),
            (200, 200, 220),
            (2049, 33, 97),
        ] {
            let left = scattered(rows, inner, &mut rng);
            let right = scattered(inner, cols, &mut rng);
            let product = left.matmul(&right);
            let expected = elementwise(&left, &right);
            assert_eq!(
                product.as_slice(),
                expected.as_slice(),
                "{rows}x{inner} times {inner}x{cols}"
            );
        }
    }

    /// The bits of the elements come through the sums in the order of
    /// the rows: the signed zeros and the subnormals included.
    #[test]
    fn the_bits_of_the_elements_are_summed_in_order() {
        let left = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::new(-0.0, 0.0),
                Complex::new(1e-310, -1e-320),
                Complex::ZERO,
                Complex::new(0.0, -0.0),
            ],
        );
        let right = DenseMat::from_vec(2, 2, vec![Complex::new(0.0, 1.0); 4]);
        assert_eq!(
            left.matmul(&right).as_slice(),
            elementwise(&left, &right).as_slice()
        );
    }

    /// Out-of-range access is a programming error.
    #[test]
    #[should_panic(expected = "outside")]
    fn out_of_range_access_is_a_programming_error() {
        let _ = DenseMat::zeros(2).get(2, 0);
    }

    /// The trace of a matrix that is not square is a programming error,
    /// whichever side is the longer one.
    #[test]
    #[should_panic(expected = "trace on non-square matrix")]
    fn the_trace_of_a_tall_matrix_is_a_programming_error() {
        let _ = DenseMat::zeros_shape(3, 2).trace();
    }

    /// The same with more columns than rows.
    #[test]
    #[should_panic(expected = "trace on non-square matrix")]
    fn the_trace_of_a_wide_matrix_is_a_programming_error() {
        let _ = DenseMat::zeros_shape(2, 3).trace();
    }

    /// The Hermitian part of a matrix is Hermitian and leaves a Hermitian
    /// one.
    #[test]
    fn the_hermitian_part_is_hermitian() {
        let b = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::new(1.0, 0.5),
                Complex::new(2.0, -1.0),
                Complex::new(0.0, 1.0),
                Complex::new(3.0, -0.5),
            ],
        );
        let part = b.hermitian_part();
        assert_eq!(part.adjoint(), part);
        assert_eq!(part.get(0, 0), Complex::new(1.0, 0.0));
        assert_eq!(part.get(0, 1), Complex::new(1.0, -1.0));
        assert_eq!(part.get(1, 0), Complex::new(1.0, 1.0));
        assert_eq!(part.get(1, 1), Complex::new(3.0, 0.0));
        assert_eq!(part.hermitian_part(), part);
    }

    /// The inverse gives the identity on both sides; a singular matrix is
    /// refused.
    #[test]
    fn the_inverse_gives_the_identity() {
        let a = DenseMat::from_vec(
            3,
            3,
            vec![
                Complex::new(2.0, 1.0),
                Complex::new(0.0, -1.0),
                Complex::new(1.0, 0.0),
                Complex::new(0.5, 0.0),
                Complex::new(3.0, 0.0),
                Complex::new(2.0, -1.0),
                Complex::new(1.0, -1.0),
                Complex::new(0.25, 0.5),
                Complex::new(1.0, 2.0),
            ],
        );
        let inverse = a.invert().expect("invertible");
        for product in [a.matmul(&inverse), inverse.matmul(&a)] {
            for i in 0..3 {
                for j in 0..3 {
                    let wanted = if i == j { Complex::ONE } else { Complex::ZERO };
                    assert!((product.get(i, j) - wanted).abs() < 1e-12);
                }
            }
        }
        let singular = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::ONE,
                Complex::from(2.0),
                Complex::ONE,
                Complex::from(2.0),
            ],
        );
        assert!(matches!(singular.invert(), Err(Error::InvalidInput(_))));
    }

    /// The sum and the difference are element by element, the finiteness
    /// that of every element; shapes that differ are a programming error.
    #[test]
    fn the_sum_and_the_difference_are_element_by_element_and_the_finiteness_that_of_every_element()
    {
        let a = DenseMat::from_vec(1, 2, vec![Complex::new(1.0, 1.0), Complex::from(2.0)]);
        let b = DenseMat::from_vec(1, 2, vec![Complex::new(0.5, -1.0), Complex::from(-1.0)]);
        assert_eq!(
            a.add(&b),
            DenseMat::from_vec(1, 2, vec![Complex::new(1.5, 0.0), Complex::ONE])
        );
        assert_eq!(
            a.sub(&b),
            DenseMat::from_vec(1, 2, vec![Complex::new(0.5, 2.0), Complex::from(3.0)])
        );
        assert!(a.add(&b).is_finite());
        let mut vast = a.clone();
        vast.set(0, 0, Complex::new(f64::INFINITY, 0.0));
        assert!(!vast.is_finite());
    }

    /// A sum of matrices of different shapes is a programming error.
    #[test]
    #[should_panic(expected = "DenseMat::sub: 1x2 against 2x1")]
    fn shapes_must_agree() {
        let _ = DenseMat::zeros_shape(1, 2).sub(&DenseMat::zeros_shape(2, 1));
    }

    /// The reversed Hadamard product takes its second factor transposed.
    #[test]
    fn hadamard_reverse_takes_the_second_transposed() {
        let a = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::from(1.0),
                Complex::from(2.0),
                Complex::from(3.0),
                Complex::from(4.0),
            ],
        );
        let b = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::from(5.0),
                Complex::from(6.0),
                Complex::from(7.0),
                Complex::from(8.0),
            ],
        );
        assert_eq!(
            a.hadamard_reverse(&b),
            DenseMat::from_vec(
                2,
                2,
                vec![
                    Complex::from(5.0),
                    Complex::from(14.0),
                    Complex::from(18.0),
                    Complex::from(32.0),
                ]
            )
        );
    }

    /// `with_spin` gives the Kronecker product of the orbital matrix with
    /// the identity of order two, in the order `2 a + s` of the spin
    /// orbitals.
    #[test]
    fn with_spin_is_the_product_with_the_spin_identity() {
        let h = DenseMat::from_vec(
            2,
            2,
            vec![
                Complex::new(1.0, -2.0),
                Complex::new(0.0, 1.0),
                Complex::from(3.0),
                Complex::ZERO,
            ],
        );
        let full = with_spin(&h);
        assert_eq!((full.nrows(), full.ncols()), (4, 4));
        for a in 0..2 {
            for b in 0..2 {
                for s in 0..2 {
                    for t in 0..2 {
                        let expected = if s == t { h.get(a, b) } else { Complex::ZERO };
                        assert_eq!(full.get(2 * a + s, 2 * b + t), expected);
                    }
                }
            }
        }
    }
}
