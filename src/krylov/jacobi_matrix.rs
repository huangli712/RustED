//
// Project : RustED (风荷)
// File    : src/krylov/jacobi_matrix.rs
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
pub(super) struct TridiagonalData {
    /// The diagonal of `T_k`.
    pub(super) alphas: Vec<f64>,

    /// The off-diagonal of `T_k`: `betas[j]` couples the vectors `j` and
    /// `j + 1`. The last one is the coupling that left the basis; it is
    /// zero when the recursion ended by a breakdown, the basis spanning
    /// an invariant subspace, and for a `Tridiagonal` also when the
    /// `m`-th vector is reached, the measured coupling being its
    /// `terminal`.
    pub(super) betas: Vec<f64>,

    /// The norm of the start vector.
    pub(super) norm: f64,

    /// The eigendecomposition of `T_k`, taken once.
    eigen: OnceLock<Decomposition>,
}

impl TridiagonalData {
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
