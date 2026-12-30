//
// Project : RustED (风荷)
// File    : src/krylov/jacobi.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Lanczos Jacobi matrix, its eigendecomposition and spectral measure
//

use std::sync::OnceLock;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;

use crate::dense::eigh;

/// The eigendecomposition of a tridiagonal matrix, kept once taken.
type Decomposition = Result<(Vec<f64>, DenseMat), Error>;

/// The tridiagonal matrix `T_k` of a Lanczos recursion with the norm of
/// the start vector: its diagonal, its off-diagonal and its
/// eigendecomposition, taken once. Both tridiagonalizations hold it.
pub(super) struct JacobiMatrix {
    /// The diagonal of `T_k`.
    pub(super) alphas: Vec<f64>,

    /// The off-diagonal of `T_k`: `betas[j]` couples the vectors `j` and
    /// `j + 1`. The last one is the coupling that left the basis; it is
    /// zero when the recursion ended by a breakdown, the basis spanning
    /// an invariant subspace, and for a `Tridiagonalization` also when the
    /// `m`-th vector is reached, the measured coupling being its
    /// `terminal`.
    pub(super) betas: Vec<f64>,

    /// The norm of the start vector.
    pub(super) norm: f64,

    /// The eigendecomposition of `T_k`, taken once.
    eigen: OnceLock<Decomposition>,
}

impl JacobiMatrix {
    /// The matrix of a Lanczos recursion, before its first eigendecomposition.
    pub(super) fn new(alphas: Vec<f64>, betas: Vec<f64>, norm: f64) -> Self {
        Self {
            alphas,
            betas,
            norm,
            eigen: OnceLock::new(),
        }
    }

    /// The tridiagonal matrix `T_k`.
    pub(super) fn matrix(&self) -> DenseMat {
        let mut t = DenseMat::zeros_shape(self.alphas.len(), self.alphas.len());
        for (j, &alpha) in self.alphas.iter().enumerate() {
            t.set(j, j, Complex::from(alpha));
            if j + 1 < self.alphas.len() {
                let beta = Complex::from(self.betas[j]);
                t.set(j, j + 1, beta);
                t.set(j + 1, j, beta);
            }
        }
        t
    }

    /// Solve `(zeta I - T_k) y = e_1` by tridiagonal elimination. For a
    /// non-real `zeta` the pivots of the shifted Jacobi matrix are nonzero.
    pub(super) fn first_column(&self, zeta: Complex) -> Vec<Complex> {
        let size = self.alphas.len();
        let mut pivots = Vec::with_capacity(size);
        let mut values = Vec::with_capacity(size);
        for k in 0..size {
            let coupling = Complex::from(if k == 0 { 0.0 } else { self.betas[k - 1] });
            let mut pivot = zeta - Complex::from(self.alphas[k]);
            if k > 0 {
                pivot -= coupling * coupling / pivots[k - 1];
            }
            pivots.push(pivot);
            values.push(if k == 0 {
                Complex::ONE / pivot
            } else {
                coupling * values[k - 1] / pivot
            });
        }
        for k in (0..size - 1).rev() {
            let correction = Complex::from(self.betas[k]) * values[k + 1] / pivots[k];
            values[k] += correction;
        }
        values
    }

    /// The eigendecomposition of `T_k`: the eigenvalues ascending and the
    /// normalized eigenvectors by columns, taken once and kept.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(super) fn eigen(&self) -> Result<(&[f64], &DenseMat), Error> {
        match self.eigen.get_or_init(|| eigh(&self.matrix())) {
            Ok((values, vectors)) => Ok((values.as_slice(), vectors)),
            Err(error) => Err(error.clone()),
        }
    }

    /// The spectral measure of the start vector: the eigenvalues of
    /// `T_k` with the weights `|b|^2 |<e_1, v_i>|^2`, `v_i` the normalized
    /// eigenvectors, whose sum is `|b|^2`.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(super) fn spectral_measure(&self) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let (values, vectors) = self.eigen()?;
        let weights = (0..values.len())
            .map(|i| vectors.get(0, i).abs_sqr() * self.norm * self.norm)
            .collect();
        Ok((values.to_vec(), weights))
    }
}

/// The coordinates of `|b| f(T_k) e_1` on the eigenvectors of `T_k`, for
/// its eigendecomposition `values`, `vectors`: `sum_i f(theta_i) v_{1 i}^*
/// v_{j i}` on the vector `j`, the first row read conjugated since `f(T_k)
/// is applied to `e_1` through `V^dag`.
pub(super) fn coordinates(
    norm: f64,
    values: &[f64],
    vectors: &DenseMat,
    f: impl Fn(f64) -> Complex,
) -> Vec<Complex> {
    let mut coordinates = vec![Complex::ZERO; values.len()];
    for (i, &theta) in values.iter().enumerate() {
        let weight = f(theta) * vectors.get(0, i).conj() * Complex::from(norm);
        for (j, coordinate) in coordinates.iter_mut().enumerate() {
            *coordinate += weight * vectors.get(j, i);
        }
    }
    coordinates
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::ptr::eq;

    use fir::rng::Rng;
    use fir::rng::Xorshift64;

    use crate::dense::eigh;

    /// A Jacobi matrix of `k` vectors at random: a diagonal in `[-2, 2)`
    /// and positive couplings below one, the norm of the start vector
    /// `0.7`.
    fn jacobi(k: usize, rng: &mut Xorshift64) -> JacobiMatrix {
        let alphas = (0..k).map(|_| 4.0 * rng.next_f64() - 2.0).collect();
        let betas = (0..k).map(|_| rng.next_f64()).collect();
        JacobiMatrix::new(alphas, betas, 0.7)
    }

    /// `eigen` is the eigendecomposition of the matrix, ascending, taken
    /// once and kept.
    #[test]
    fn eigen_is_that_of_the_matrix_and_is_taken_once() {
        let mut rng = Xorshift64::new(41);
        for k in [1usize, 2, 7] {
            let jacobi = jacobi(k, &mut rng);
            let matrix = jacobi.matrix();
            assert_eq!(matrix.nrows(), k);
            // the couplings of the off-diagonal, the last beta left out
            for j in 0..k.saturating_sub(1) {
                assert_eq!(matrix.get(j, j + 1), Complex::from(jacobi.betas[j]));
                assert_eq!(matrix.get(j + 1, j), Complex::from(jacobi.betas[j]));
            }
            let (exact, _) = eigh(&matrix).expect("eigh");
            let (values, vectors) = jacobi.eigen().expect("eigen");
            assert_eq!(values.len(), k);
            for (x, y) in values.iter().zip(&exact) {
                assert!((x - y).abs() < 1e-14 * (1.0 + y.abs()), "{x} against {y}");
            }
            // `(V diag(values) V^dag)_rc` is the matrix again
            for r in 0..k {
                for c in 0..k {
                    let entry: Complex = (0..k)
                        .map(|i| {
                            vectors.get(r, i) * Complex::from(values[i]) * vectors.get(c, i).conj()
                        })
                        .sum();
                    assert!(
                        (entry - matrix.get(r, c)).abs() < 1e-13,
                        "({r}, {c}): {entry}"
                    );
                }
            }
            // taken once
            let again = jacobi.eigen().expect("eigen");
            assert!(eq(values.as_ptr(), again.0.as_ptr()));
            assert!(eq(vectors, again.1));
        }
    }

    /// `first_column` solves `(zeta I - T_k) y = e_1` for a `zeta` off the
    /// real axis, and the spectral measure weighs the eigenvalues by
    /// `|b|^2 |<e_1, v_i>|^2`, of sum `|b|^2`.
    #[test]
    fn first_column_solves_the_shifted_system_and_the_spectral_measure_weighs_the_eigenvalues() {
        let mut rng = Xorshift64::new(43);
        let jacobi = jacobi(7, &mut rng);
        let matrix = jacobi.matrix();
        let zeta = Complex::new(0.3, 0.9);
        let y = jacobi.first_column(zeta);
        assert_eq!(y.len(), 7);
        for r in 0..7 {
            let mut residual = Complex::ZERO;
            for (c, &value) in y.iter().enumerate() {
                let diagonal = if r == c { zeta } else { Complex::ZERO };
                residual += (diagonal - matrix.get(r, c)) * value;
            }
            residual -= if r == 0 { Complex::ONE } else { Complex::ZERO };
            assert!(
                residual.abs() <= 1e-12 * (1.0 + y[r].abs()),
                "row {r}: {residual}"
            );
        }
        let (values, weights) = jacobi.spectral_measure().expect("measure");
        assert_eq!(values, jacobi.eigen().expect("eigen").0);
        let total: f64 = weights.iter().sum();
        assert!(
            (total - 0.49).abs() <= 1e-14,
            "the sum of the weights is {total}"
        );
        assert!(weights.iter().all(|&w| (0.0..=0.49).contains(&w)));
    }
}
