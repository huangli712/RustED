//
// Project : RustED (风荷)
// File    : src/dense/matrix.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dense complex matrix type: storage, constructors,
//           element access and the basic operations
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::error::Error;

#[cfg(feature = "parallel")]
use crate::parallel::{par_chunks, threads};

/// The bytes of rows of a product one block holds: the block stays in the
/// cache of its thread while the rows of `right` pass over it.
const BLOCK_BYTES: usize = 1 << 19;

/// The products of at least so many complex multiply-adds are shared
/// among the threads.
#[cfg(feature = "parallel")]
const PARALLEL_PRODUCT: usize = 1 << 22;

/// Dense complex matrix, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    /// Number of rows.
    rows: usize,

    /// Number of columns.
    cols: usize,

    /// Row-major storage of `rows * cols` elements.
    pub(crate) data: Vec<Complex>,
}

impl Matrix {
    /// Zero **square** matrix.
    ///
    /// `size` is the matrix size (rows = columns).
    ///
    /// # Panics
    /// Panics if `size` is zero and if `size * size` overflows.
    pub fn zeros(size: usize) -> Matrix {
        Matrix::zeros_shape(size, size)
    }

    /// Zero matrix of the given shape (row-major).
    ///
    /// `rows` is the number of rows and `cols` the number of columns.
    ///
    /// # Panics
    /// Panics if `rows` or `cols` is zero, a matrix having at least one
    /// of each, and if `rows * cols` overflows.
    pub fn zeros_shape(rows: usize, cols: usize) -> Matrix {
        let n = elements("zeros_shape", rows, cols).expect("Matrix::zeros_shape: shape overflows");
        Matrix {
            rows,
            cols,
            data: vec![Complex::ZERO; n],
        }
    }

    /// Identity matrix of the given size.
    ///
    /// # Panics
    /// Panics if `size` is zero.
    pub fn identity(size: usize) -> Matrix {
        let mut m = Matrix::zeros(size);
        for i in 0..size {
            m.data[i * (size + 1)] = Complex::ONE;
        }
        m
    }

    /// Construct from a row-major vector (`rows * cols` elements).
    ///
    /// # Panics
    /// Panics if `rows` or `cols` is zero and if `data` does not hold
    /// exactly `rows * cols` elements.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<Complex>) -> Matrix {
        assert_eq!(
            Some(data.len()),
            elements("from_vec", rows, cols),
            "Matrix::from_vec length mismatch"
        );
        Matrix { rows, cols, data }
    }

    /// Construct from a row-major real slice (`rows * cols` elements).
    ///
    /// # Panics
    /// Panics if `rows` or `cols` is zero and if `data` does not hold
    /// exactly `rows * cols` elements.
    pub fn from_real(rows: usize, cols: usize, data: &[f64]) -> Matrix {
        assert_eq!(
            Some(data.len()),
            elements("from_real", rows, cols),
            "Matrix::from_real length mismatch"
        );
        Matrix {
            rows,
            cols,
            data: data.iter().map(|&x| Complex::from(x)).collect(),
        }
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Element `(i, j)`.
    ///
    /// # Panics
    /// Panics if `(i, j)` is outside the matrix.
    pub fn get(&self, i: usize, j: usize) -> Complex {
        self.check(i, j, "get");
        self.data[i * self.cols + j]
    }

    /// Set the element `(i, j)` to `z`.
    ///
    /// # Panics
    /// Panics if `(i, j)` is outside the matrix.
    pub fn set(&mut self, i: usize, j: usize, z: Complex) {
        self.check(i, j, "set");
        self.data[i * self.cols + j] = z;
    }

    /// Add `z` to the element `(i, j)`.
    ///
    /// # Panics
    /// Panics if `(i, j)` is outside the matrix.
    pub fn add_to(&mut self, i: usize, j: usize, z: Complex) {
        self.check(i, j, "add_to");
        self.data[i * self.cols + j] += z;
    }

    /// Raw row-major element slice.
    pub fn raw(&self) -> &[Complex] {
        &self.data
    }

    /// Raw row-major element slice, mutable.
    pub(crate) fn raw_mut(&mut self) -> &mut [Complex] {
        &mut self.data
    }

    /// The Hermitian conjugate `A^dag`.
    pub fn adjoint(&self) -> Matrix {
        let mut out = Matrix::zeros_shape(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j].conj();
            }
        }
        out
    }

    /// The Hermitian part `(A + A^dag) / 2` of the square matrix.
    ///
    /// # Panics
    /// Panics if the matrix is not square.
    pub(crate) fn hermitian_part(&self) -> Matrix {
        assert_eq!(
            self.rows, self.cols,
            "Matrix::hermitian_part: {}x{} is not square",
            self.rows, self.cols
        );
        let mut out = Matrix::zeros(self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[i * self.cols + j] =
                    (self.data[i * self.cols + j] + self.data[j * self.cols + i].conj()).scale(0.5);
            }
        }
        out
    }

    /// The trace.
    ///
    /// # Panics
    /// Panics if the matrix is not square.
    pub fn trace(&self) -> Complex {
        assert_eq!(
            self.rows, self.cols,
            "Matrix::trace: {}x{} is not square",
            self.rows, self.cols
        );
        (0..self.rows).map(|i| self.data[i * self.cols + i]).sum()
    }

    /// Whether every element is finite.
    pub(crate) fn is_finite(&self) -> bool {
        self.data.iter().all(|z| z.is_finite())
    }

    /// The matrix scaled by `z`.
    pub fn scale(&self, z: Complex) -> Matrix {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&a| a * z).collect(),
        }
    }

    /// The sum `self + other`, element by element.
    ///
    /// # Panics
    /// Panics if the shapes differ.
    pub(crate) fn add(&self, other: &Matrix) -> Matrix {
        self.combined(other, "add", |a, b| a + b)
    }

    /// The difference `self - other`, element by element.
    ///
    /// # Panics
    /// Panics if the shapes differ.
    pub(crate) fn sub(&self, other: &Matrix) -> Matrix {
        self.combined(other, "sub", |a, b| a - b)
    }

    /// The elementwise product `A_ij B_ji`: `B` the same operator as
    /// `A` from the rows back to the columns.
    pub(crate) fn hadamard_reverse(&self, other: &Matrix) -> Matrix {
        let mut out = Matrix::zeros_shape(self.nrows(), self.ncols());
        for i in 0..self.nrows() {
            for j in 0..self.ncols() {
                out.set(i, j, self.get(i, j) * other.get(j, i));
            }
        }
        out
    }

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
    pub fn matmul(&self, other: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, other.rows,
            "Matrix::matmul: {}x{} times {}x{}",
            self.rows, self.cols, other.rows, other.cols
        );
        let (rows, inner, cols) = (self.rows, self.cols, other.cols);
        let mut out = Matrix::zeros_shape(rows, cols);
        if rows > 0 && cols > 0 && inner > 0 {
            let cached = BLOCK_BYTES / size_of::<Complex>() / cols;
            #[cfg(feature = "parallel")]
            if rows.saturating_mul(inner).saturating_mul(cols) >= PARALLEL_PRODUCT {
                let threads = threads();
                let block = cached.clamp(1, (rows / (4 * threads)).max(1));
                par_chunks(&mut out.data, block * cols, |index, rows_of_out| {
                    block_product(
                        &self.data[index * block * inner..],
                        rows_of_out,
                        &other.data,
                        inner,
                        cols,
                    );
                });
                return out;
            }
            let block = cached.clamp(1, rows);
            for (rows_of_out, rows_of_left) in out
                .data
                .chunks_mut(block * cols)
                .zip(self.data.chunks(block * inner))
            {
                block_product(rows_of_left, rows_of_out, &other.data, inner, cols);
            }
        }
        out
    }

    /// The diagonal of the product `self * other`, the values of
    /// `Self::matmul` bit for bit, without the product: an element takes
    /// the rows of `other` one after the other, the exact zeros skipped.
    ///
    /// # Panics
    /// Panics if the shapes do not match.
    pub(crate) fn diagonal_of_product(&self, other: &Matrix) -> Vec<Complex> {
        assert_eq!(
            self.cols, other.rows,
            "Matrix::diagonal_of_product: {}x{} times {}x{}",
            self.rows, self.cols, other.rows, other.cols
        );
        let mut diagonal = vec![Complex::ZERO; self.rows.min(other.cols)];
        for (n, sum) in diagonal.iter_mut().enumerate() {
            for (k, row) in other.data.chunks_exact(other.cols).enumerate() {
                let value = self.data[n * self.cols + k];
                if value == Complex::ZERO {
                    continue;
                }
                *sum += value * row[n];
            }
        }
        diagonal
    }

    /// The inverse of the square matrix by the Gauss-Jordan elimination
    /// with partial pivoting.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a singular matrix.
    pub(crate) fn invert(&self) -> Result<Matrix, Error> {
        assert_eq!(
            self.rows, self.cols,
            "Matrix::invert: {}x{} is not square",
            self.rows, self.cols
        );
        let size = self.rows;
        let mut work = self.clone();
        let mut inverse = Matrix::identity(size);
        for col in 0..size {
            let pivot = (col..size)
                .max_by(|&x, &y| work.get(x, col).abs().total_cmp(&work.get(y, col).abs()))
                .expect("a column");
            let lead = work.get(pivot, col);
            if lead.abs() <= 1e-300 {
                return Err(Error::InvalidInput(format!(
                    "Matrix::invert: the matrix is singular in column {col}"
                )));
            }
            for k in 0..size {
                if pivot != col {
                    let (row, other) = (work.get(pivot, k), work.get(col, k));
                    work.set(pivot, k, other);
                    work.set(col, k, row);
                    let (row, other) = (inverse.get(pivot, k), inverse.get(col, k));
                    inverse.set(pivot, k, other);
                    inverse.set(col, k, row);
                }
                inverse.set(col, k, inverse.get(col, k) / lead);
                work.set(col, k, work.get(col, k) / lead);
            }
            for r in 0..size {
                if r != col {
                    let factor = work.get(r, col);
                    if factor != Complex::ZERO {
                        for k in 0..size {
                            work.set(r, k, work.get(r, k) - factor * work.get(col, k));
                            inverse.set(r, k, inverse.get(r, k) - factor * inverse.get(col, k));
                        }
                    }
                }
            }
        }
        Ok(inverse)
    }

    /// Two matrices of the same shape combined element by element.
    fn combined(
        &self,
        other: &Matrix,
        what: &str,
        join: impl Fn(Complex, Complex) -> Complex,
    ) -> Matrix {
        assert_eq!(
            (self.rows, self.cols),
            (other.rows, other.cols),
            "Matrix::{what}: {}x{} against {}x{}",
            self.rows,
            self.cols,
            other.rows,
            other.cols
        );
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(&a, &b)| join(a, b))
                .collect(),
        }
    }

    /// Assert `(i, j)` is inside the matrix.
    fn check(&self, i: usize, j: usize, what: &str) {
        assert!(
            i < self.rows && j < self.cols,
            "Matrix::{what}: ({i}, {j}) is outside a {}x{} matrix",
            self.rows,
            self.cols
        );
    }
}

/// The square orbital matrix `h` over the spin orbitals `2 a + s`, the
/// same for the spin up and down: the Kronecker product `h (x) I_2`, of
/// twice the order.
pub fn with_spin(h: &Matrix) -> Matrix {
    let n = h.nrows();
    let mut full = Matrix::zeros(2 * n);
    for a in 0..n {
        for b in 0..n {
            full.set(2 * a, 2 * b, h.get(a, b));
            full.set(2 * a + 1, 2 * b + 1, h.get(a, b));
        }
    }
    full
}

/// One block of rows of a product: the rows of `left`, `inner` elements
/// each, times the `inner x cols` matrix `right`, summed into the rows
/// of `out`.
fn block_product(
    left: &[Complex],
    out: &mut [Complex],
    right: &[Complex],
    inner: usize,
    cols: usize,
) {
    for (k, row_of_right) in right.chunks_exact(cols).enumerate() {
        for (row_of_out, row_of_left) in out.chunks_exact_mut(cols).zip(left.chunks_exact(inner)) {
            let value = row_of_left[k];
            if value == Complex::ZERO {
                continue;
            }
            for (element, &factor) in row_of_out.iter_mut().zip(row_of_right) {
                *element += value * factor;
            }
        }
    }
}

/// Number of elements a `rows * cols` matrix holds, `None` when the
/// product overflows.
///
/// # Panics
/// Panics when `rows` or `cols` is zero: a matrix has at least one row
/// and one column. The projection of a symmetry onto an irreducible
/// representation its sector does not hold is no matrix without a
/// column, it is the empty projection, which holds no data.
fn elements(name: &str, rows: usize, cols: usize) -> Option<usize> {
    assert!(
        rows > 0 && cols > 0,
        "Matrix::{name}: a matrix has at least one row and one column, not {rows}x{cols}"
    );
    rows.checked_mul(cols)
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng as _, Xorshift64};

    /// Constructors, element access and the real conversion round-trip.
    #[test]
    fn construction_and_access() {
        let mut m = Matrix::zeros_shape(2, 3);
        assert_eq!((m.nrows(), m.ncols()), (2, 3));
        m.set(1, 2, Complex::new(1.0, -1.0));
        m.add_to(1, 2, Complex::new(0.5, 1.0));
        assert_eq!(m.get(1, 2), Complex::new(1.5, 0.0));
        assert_eq!(m.raw()[3 + 2], Complex::new(1.5, 0.0));
        let eye = Matrix::identity(3);
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { Complex::ONE } else { Complex::ZERO };
                assert_eq!(eye.get(i, j), expected);
            }
        }
        let r = Matrix::from_real(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(r.get(0, 1), Complex::from(2.0));
        let v = Matrix::from_vec(2, 2, r.raw().to_vec());
        assert_eq!(v, r);
    }

    /// A matrix has at least one row and one column: `zeros` refuses the
    /// size zero.
    #[test]
    #[should_panic(expected = "Matrix::zeros_shape: a matrix has at least one row")]
    fn zeros_refuses_the_size_zero() {
        let _ = Matrix::zeros(0);
    }

    /// `identity` refuses the size zero.
    #[test]
    #[should_panic(expected = "Matrix::zeros_shape: a matrix has at least one row")]
    fn identity_refuses_the_size_zero() {
        let _ = Matrix::identity(0);
    }

    /// `zeros_shape` refuses a shape with a zero.
    #[test]
    #[should_panic(
        expected = "Matrix::zeros_shape: a matrix has at least one row and one column, not 0x3"
    )]
    fn zeros_shape_refuses_a_shape_with_a_zero() {
        let _ = Matrix::zeros_shape(0, 3);
    }

    /// `from_vec` refuses a shape with a zero before the length of the
    /// data is compared.
    #[test]
    #[should_panic(expected = "Matrix::from_vec: a matrix has at least one row")]
    fn from_vec_refuses_a_shape_with_a_zero() {
        let _ = Matrix::from_vec(2, 0, Vec::new());
    }

    /// `from_real` refuses a shape with a zero before the length of the
    /// data is compared.
    #[test]
    #[should_panic(expected = "Matrix::from_real: a matrix has at least one row")]
    fn from_real_refuses_a_shape_with_a_zero() {
        let _ = Matrix::from_real(0, 2, &[]);
    }

    /// The adjoint and the product.
    #[test]
    fn adjoint_and_product() {
        let a = Matrix::from_real(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Matrix::from_real(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let c = a.matmul(&b);
        assert_eq!((c.nrows(), c.ncols()), (2, 2));
        assert_eq!(c.get(0, 0), Complex::from(4.0));
        assert_eq!(c.get(1, 1), Complex::from(11.0));
        let d = a.adjoint();
        assert_eq!((d.nrows(), d.ncols()), (3, 2));
        assert_eq!(d.get(2, 1), Complex::from(6.0));
        let z = Matrix::from_vec(1, 1, vec![Complex::new(0.0, 1.0)]);
        assert_eq!(z.adjoint().get(0, 0), Complex::new(0.0, -1.0));
        assert_eq!(a.matmul(&a.adjoint()).get(0, 0), Complex::from(14.0));
    }

    /// A random matrix of the shape with a tenth of exact zeros.
    fn scattered(rows: usize, cols: usize, rng: &mut Xorshift64) -> Matrix {
        let mut a = Matrix::zeros_shape(rows, cols);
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
    fn elementwise(left: &Matrix, right: &Matrix) -> Matrix {
        let mut out = Matrix::zeros_shape(left.nrows(), right.ncols());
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
                product.raw(),
                expected.raw(),
                "{rows}x{inner} times {inner}x{cols}"
            );
        }
    }

    /// The bits of the elements come through the sums in the order of
    /// the rows: the signed zeros and the subnormals included.
    #[test]
    fn the_bits_of_the_elements_are_summed_in_order() {
        let left = Matrix::from_vec(
            2,
            2,
            vec![
                Complex::new(-0.0, 0.0),
                Complex::new(1e-310, -1e-320),
                Complex::ZERO,
                Complex::new(0.0, -0.0),
            ],
        );
        let right = Matrix::from_vec(2, 2, vec![Complex::new(0.0, 1.0); 4]);
        assert_eq!(left.matmul(&right).raw(), elementwise(&left, &right).raw());
    }

    /// Out-of-range access is a programming error.
    #[test]
    #[should_panic(expected = "outside")]
    fn get_outside() {
        let _ = Matrix::zeros(2).get(2, 0);
    }

    /// The trace of a matrix that is not square is a programming error,
    /// whichever side is the longer one.
    #[test]
    #[should_panic(expected = "Matrix::trace: 3x2 is not square")]
    fn trace_of_a_tall_matrix() {
        let _ = Matrix::zeros_shape(3, 2).trace();
    }

    /// The same with more columns than rows.
    #[test]
    #[should_panic(expected = "Matrix::trace: 2x3 is not square")]
    fn trace_of_a_wide_matrix() {
        let _ = Matrix::zeros_shape(2, 3).trace();
    }

    /// The Hermitian part of a matrix is Hermitian and leaves a Hermitian
    /// one.
    #[test]
    fn the_hermitian_part_is_hermitian() {
        let b = Matrix::from_vec(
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
        let a = Matrix::from_vec(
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
        let singular = Matrix::from_vec(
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
    fn sum_difference_and_finiteness() {
        let a = Matrix::from_vec(1, 2, vec![Complex::new(1.0, 1.0), Complex::from(2.0)]);
        let b = Matrix::from_vec(1, 2, vec![Complex::new(0.5, -1.0), Complex::from(-1.0)]);
        assert_eq!(
            a.add(&b),
            Matrix::from_vec(1, 2, vec![Complex::new(1.5, 0.0), Complex::ONE])
        );
        assert_eq!(
            a.sub(&b),
            Matrix::from_vec(1, 2, vec![Complex::new(0.5, 2.0), Complex::from(3.0)])
        );
        assert!(a.add(&b).is_finite());
        let mut vast = a.clone();
        vast.set(0, 0, Complex::new(f64::INFINITY, 0.0));
        assert!(!vast.is_finite());
    }

    /// A sum of matrices of different shapes is a programming error.
    #[test]
    #[should_panic(expected = "Matrix::sub: 1x2 against 2x1")]
    fn shapes_must_agree() {
        let _ = Matrix::zeros_shape(1, 2).sub(&Matrix::zeros_shape(2, 1));
    }

    /// The reversed Hadamard product takes its second factor transposed.
    #[test]
    fn hadamard_reverse_takes_the_second_transposed() {
        let a = Matrix::from_vec(
            2,
            2,
            vec![
                Complex::from(1.0),
                Complex::from(2.0),
                Complex::from(3.0),
                Complex::from(4.0),
            ],
        );
        let b = Matrix::from_vec(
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
            Matrix::from_vec(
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
        let h = Matrix::from_vec(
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
