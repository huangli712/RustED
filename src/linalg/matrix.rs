//
// Project : RustED (风荷)
// File    : src/linalg/matrix.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dense complex matrix type: storage, constructors,
//           element access and the basic operations
//

use crate::complex::Complex;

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

    /// The product `self * other`.
    ///
    /// # Panics
    /// Panics if the shapes do not match.
    pub fn matmul(&self, other: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, other.rows,
            "Matrix::matmul: {}x{} times {}x{}",
            self.rows, self.cols, other.rows, other.cols
        );
        let mut out = Matrix::zeros_shape(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                if a == Complex::ZERO {
                    continue;
                }
                for j in 0..other.cols {
                    out.data[i * other.cols + j] += a * other.data[k * other.cols + j];
                }
            }
        }
        out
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

/// A borrowed view of a row-major `rows * cols` slice.
#[derive(Clone, Copy, Debug, PartialEq)]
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

#[cfg(test)]
mod tests {
    use super::*;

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
