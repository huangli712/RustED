//
// Project : RustED (风荷)
// File    : src/linalg/matrix.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dense complex matrix type: storage, constructors,
//           element access and the basic operations
//

use std::mem::size_of;

#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
#[cfg(feature = "parallel")]
use rayon::slice::{ParallelSlice, ParallelSliceMut};

#[cfg(feature = "parallel")]
use rayon::current_num_threads;

use serde::{Deserialize, Serialize};

use crate::complex::Complex;

/// The bytes of rows of a product one block holds: the block stays in the
/// cache of its thread while the rows of `right` pass over it.
const BLOCK_BYTES: usize = 1 << 19;

/// The products of at least so many complex multiply-adds are shared
/// among the threads.
#[cfg(feature = "parallel")]
const PARALLEL_PRODUCT: usize = 1 << 22;

/// Dense complex matrix, row-major: its shape and its row-major elements
/// serialized, a deserialized matrix holding the elements its shape
/// announces, all finite. The floats come back within the rounding of
/// the JSON parser: `serde_json` parses them exactly with its
/// `float_roundtrip` feature.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "MatrixData")]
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
    pub fn zeros(size: usize) -> Matrix {
        Matrix::zeros_shape(size, size)
    }

    /// Zero matrix of the given shape (row-major).
    ///
    /// `rows` is the number of rows and `cols` the number of columns.
    ///
    /// # Panics
    /// Panics if `rows * cols` overflows.
    pub fn zeros_shape(rows: usize, cols: usize) -> Matrix {
        let n = elements(rows, cols).expect("Matrix::zeros_shape: shape overflows");
        Matrix {
            rows,
            cols,
            data: vec![Complex::ZERO; n],
        }
    }

    /// Identity matrix of the given size.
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
    /// Panics if `data` does not hold exactly `rows * cols` elements.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<Complex>) -> Matrix {
        assert_eq!(
            Some(data.len()),
            elements(rows, cols),
            "Matrix::from_vec length mismatch"
        );
        Matrix { rows, cols, data }
    }

    /// Construct from a row-major real slice (`rows * cols` elements).
    ///
    /// # Panics
    /// Panics if `data` does not hold exactly `rows * cols` elements.
    pub fn from_real(rows: usize, cols: usize, data: &[f64]) -> Matrix {
        assert_eq!(
            Some(data.len()),
            elements(rows, cols),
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

    /// The matrix as a non-owning view.
    pub fn as_view(&self) -> MatrixRef<'_> {
        MatrixRef {
            rows: self.rows,
            cols: self.cols,
            data: &self.data,
        }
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

    /// The trace.
    pub fn trace(&self) -> Complex {
        (0..self.rows).map(|i| self.data[i * self.cols + i]).sum()
    }

    /// The matrix scaled by `z`.
    pub fn scale(&self, z: Complex) -> Matrix {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&a| a * z).collect(),
        }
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
                let threads = current_num_threads();
                let block = cached.clamp(1, (rows / (4 * threads)).max(1));
                out.data
                    .par_chunks_mut(block * cols)
                    .zip(self.data.par_chunks(block * inner))
                    .for_each(|(rows_of_out, rows_of_left)| {
                        block_product(rows_of_left, rows_of_out, &other.data, inner, cols)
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

impl Serialize for Matrix {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.as_view().serialize(serializer)
    }
}

/// A borrowed view of a row-major `rows * cols` slice.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct MatrixRef<'a> {
    /// Number of rows.
    rows: usize,

    /// Number of columns.
    cols: usize,

    /// Row-major storage of `rows * cols` elements.
    data: &'a [Complex],
}

impl<'a> MatrixRef<'a> {
    /// View the row-major slice `data` as a `rows * cols` matrix.
    ///
    /// # Panics
    /// Panics if the slice does not hold `rows * cols` elements.
    pub fn new(rows: usize, cols: usize, data: &'a [Complex]) -> MatrixRef<'a> {
        assert_eq!(
            Some(data.len()),
            elements(rows, cols),
            "MatrixRef::new length mismatch"
        );
        MatrixRef { rows, cols, data }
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
        assert!(
            i < self.rows && j < self.cols,
            "MatrixRef::get: ({i}, {j}) is outside a {}x{} matrix",
            self.rows,
            self.cols
        );
        self.data[i * self.cols + j]
    }
}

/// Number of elements a `rows * cols` matrix holds, `None` when the
/// product overflows.
fn elements(rows: usize, cols: usize) -> Option<usize> {
    rows.checked_mul(cols)
}

/// A matrix as deserialized, before its shape is checked against its
/// elements.
#[derive(Deserialize)]
struct MatrixData {
    /// Number of rows.
    rows: usize,

    /// Number of columns.
    cols: usize,

    /// Row-major elements.
    data: Vec<Complex>,
}

impl TryFrom<MatrixData> for Matrix {
    type Error = String;

    fn try_from(raw: MatrixData) -> Result<Matrix, String> {
        let expected = elements(raw.rows, raw.cols)
            .ok_or_else(|| format!("Matrix: the shape {}x{} overflows", raw.rows, raw.cols))?;
        if expected != raw.data.len() {
            return Err(format!(
                "Matrix: {} elements for a {}x{} matrix, {} announced",
                expected,
                raw.rows,
                raw.cols,
                raw.data.len()
            ));
        }
        if raw.data.iter().any(|z| !z.is_finite()) {
            return Err("Matrix: an element is not finite".to_owned());
        }
        Ok(Matrix {
            rows: raw.rows,
            cols: raw.cols,
            data: raw.data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::testing::Rng;

    /// A matrix is its shape and its row-major elements in JSON, a
    /// complex number its two parts; a deserialized matrix holds the
    /// elements its shape announces, all finite.
    #[test]
    fn serde_round_trip() {
        let m = Matrix::from_vec(
            2,
            2,
            vec![
                Complex::ONE,
                Complex::new(0.0, -0.5),
                Complex::from(-2.25),
                Complex::ZERO,
            ],
        );
        let json = serde_json::to_string(&m).expect("serialize");
        assert_eq!(
            json,
            r#"{"rows":2,"cols":2,"data":[{"re":1.0,"im":0.0},{"re":0.0,"im":-0.5},{"re":-2.25,"im":0.0},{"re":0.0,"im":0.0}]}"#
        );
        let back: Matrix = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, m);
        let err =
            serde_json::from_str::<Matrix>(r#"{"rows":2,"cols":2,"data":[{"re":1.0,"im":0.0}]}"#)
                .expect_err("fewer elements than the shape");
        assert!(err.to_string().contains("elements"), "{err}");
        let err =
            serde_json::from_str::<Matrix>(r#"{"rows":18446744073709551615,"cols":2,"data":[]}"#)
                .expect_err("an overflowing shape");
        assert!(err.to_string().contains("overflow"), "{err}");
        assert!(
            serde_json::from_str::<Matrix>(r#"{"rows":1,"cols":1,"data":[{"re":null,"im":0.0}]}"#)
                .is_err(),
            "an element that is not a number"
        );
    }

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
        assert!(Matrix::zeros_shape(0, 3).raw().is_empty());
    }

    /// Views share the elements with the matrix they view.
    #[test]
    fn views() {
        let m = Matrix::from_real(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let view = m.as_view();
        assert_eq!((view.nrows(), view.ncols()), (2, 2));
        assert_eq!(view.get(1, 0), Complex::from(3.0));
        let direct = MatrixRef::new(1, 4, m.raw());
        assert_eq!(direct.get(0, 3), Complex::from(4.0));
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
    fn scattered(rows: usize, cols: usize, rng: &mut Rng) -> Matrix {
        let mut a = Matrix::zeros_shape(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                if rng.next() > 0.1 {
                    a.set(i, j, Complex::new(rng.next() - 0.5, rng.next() - 0.5));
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
    /// parallel threshold, a partial last block, products below it, and
    /// no column or no inner index to sum.
    #[test]
    fn the_product_is_the_sum_of_the_rows() {
        let mut rng = Rng(2026_1205);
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
        assert_eq!(
            Matrix::zeros_shape(3, 0)
                .matmul(&Matrix::zeros_shape(0, 4))
                .raw(),
            Matrix::zeros_shape(3, 4).raw()
        );
        assert_eq!(
            Matrix::zeros_shape(5, 3)
                .matmul(&Matrix::zeros_shape(3, 0))
                .raw(),
            Matrix::zeros_shape(5, 0).raw()
        );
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

    /// A slice of the wrong length is a programming error.
    #[test]
    #[should_panic(expected = "length mismatch")]
    fn wrong_length() {
        let _ = MatrixRef::new(2, 2, &[Complex::ZERO; 3]);
    }
}
