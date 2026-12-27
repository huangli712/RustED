//
// Project : RustED (风荷)
// File    : src/krylov/space.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Krylov space of a start vector under a Hermitian operator:
//           its basis and the functions of the operator applied to the
//           vector
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;
use crate::krylov::jacobi_matrix::TridiagonalData;

/// The Lanczos tridiagonalization of a Hermitian operator `H` on the
/// Krylov space of a start vector `b`: the orthonormal basis
/// `q_1, ..., q_k` of that space, `q_1 = b / |b|`, with
/// `H Q_k = Q_k T_k + beta_k q_{k+1} e_k^T`, `T_k` the tridiagonal
/// matrix of the `alphas` and the `betas`. The basis is kept whole and
/// reorthogonalized twice at every step.
pub(crate) struct Krylov {
    /// The vectors of the basis, each of the dimension of the space.
    pub(super) basis: Vec<Vec<Complex>>,

    /// The matrix `T_k` and the norm of the start vector.
    pub(super) tridiag: TridiagonalData,

    /// Whether the recursion ended by a breakdown before the `m`-th
    /// vector: the start vector spans an invariant subspace.
    pub(super) invariant: bool,
}

impl Krylov {
    /// Whether the basis spans an invariant subspace: the recursion ended
    /// by a breakdown before the `m`-th vector.
    pub(super) fn invariant(&self) -> bool {
        self.invariant
    }

    /// The vectors of the basis, `q_1, ..., q_k`.
    pub(crate) fn basis(&self) -> &[Vec<Complex>] {
        &self.basis
    }

    /// The diagonal of `T_k`.
    pub(crate) fn alphas(&self) -> &[f64] {
        &self.tridiag.alphas
    }

    /// The off-diagonal of `T_k`: `betas[j]` couples the vectors `j` and
    /// `j + 1`, the last one being zero.
    pub(crate) fn betas(&self) -> &[f64] {
        &self.tridiag.betas
    }

    /// The norm of the start vector.
    pub(crate) fn norm(&self) -> f64 {
        self.tridiag.norm
    }

    /// The eigendecomposition of `T_k`: the eigenvalues ascending and the
    /// normalized eigenvectors by columns, taken once and kept.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(crate) fn eigen(&self) -> Result<(&[f64], &DenseMat), Error> {
        self.tridiag.eigen()
    }

    /// `exp(-beta (H - shift)) b` for every `beta` of `betas`, in their
    /// order, through one eigendecomposition of `T_k`: the exponentials of
    /// the shifted operator applied to the start vector, every inverse
    /// temperature at once.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(crate) fn exp_minus(&self, betas: &[f64], shift: f64) -> Result<Vec<Vec<Complex>>, Error> {
        let (values, vectors) = self.eigen()?;
        let coordinates: Vec<Vec<Complex>> = betas
            .iter()
            .map(|&beta| {
                self.coordinates(values, vectors, |theta| {
                    Complex::from((-beta * (theta - shift)).exp())
                })
            })
            .collect();
        self.expand(&coordinates)
    }

    /// `(z - H)^-1 b`, the resolvent, for every `z` of `zs` in their
    /// order, through one
    /// eigendecomposition of `T_k`: the shifts of one right-hand side
    /// share the basis.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(super) fn resolvents(&self, zs: &[Complex]) -> Result<Vec<Vec<Complex>>, Error> {
        let (values, vectors) = self.eigen()?;
        let coordinates: Vec<Vec<Complex>> = zs
            .iter()
            .map(|z| {
                self.coordinates(values, vectors, |theta| {
                    Complex::ONE / (*z - Complex::from(theta))
                })
            })
            .collect();
        self.expand(&coordinates)
    }

    /// The spectral measure of the start vector: the eigenvalues of
    /// `T_k` with the weights `|b|^2 |<e_1, v_i>|^2`, `v_i` the normalized
    /// eigenvectors, whose sum is `|b|^2`.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(crate) fn spectral_measure(&self) -> Result<(Vec<f64>, Vec<f64>), Error> {
        self.tridiag.spectral_measure()
    }

    /// The vectors `sum_j coordinates[k][j] q_j` over the stored basis,
    /// one per `coordinates[k]`, in the order of the vectors of the basis.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a list of coordinates that is
    /// not as long as the basis.
    pub(super) fn expand(&self, coordinates: &[Vec<Complex>]) -> Result<Vec<Vec<Complex>>, Error> {
        if coordinates
            .iter()
            .any(|vector| vector.len() != self.basis.len())
        {
            return Err(Error::InvalidInput(format!(
                "Krylov::expand: one coordinate per vector of the basis, {} vectors",
                self.basis.len()
            )));
        }
        let mut out = Vec::with_capacity(coordinates.len());
        for coordinates in coordinates {
            let mut vector = vec![Complex::ZERO; self.basis[0].len()];
            for (coordinate, q) in coordinates.iter().zip(&self.basis) {
                for (x, &y) in vector.iter_mut().zip(q) {
                    *x += *coordinate * y;
                }
            }
            out.push(vector);
        }
        Ok(out)
    }

    /// The coordinates of `|b| f(T_k) e_1` on the basis, in the
    /// eigendecomposition `values`, `vectors` of `T_k`.
    fn coordinates(
        &self,
        values: &[f64],
        vectors: &DenseMat,
        f: impl Fn(f64) -> Complex,
    ) -> Vec<Complex> {
        let mut coordinates = vec![Complex::ZERO; self.tridiag.alphas.len()];
        for (i, &theta) in values.iter().enumerate() {
            let weight = f(theta) * vectors.get(0, i) * Complex::from(self.tridiag.norm);
            for (j, coordinate) in coordinates.iter_mut().enumerate() {
                *coordinate += weight * vectors.get(j, i);
            }
        }
        coordinates
    }
}
