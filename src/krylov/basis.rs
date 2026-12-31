//
// Project : RustED (风荷)
// File    : src/krylov/basis.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Krylov space of a start vector under a Hermitian operator:
//           its basis and the functions of the operator applied to the
//           vector
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;

use crate::krylov::jacobi::JacobiMatrix;

use crate::krylov::jacobi::coordinates;

/// The Lanczos tridiagonalization of a Hermitian operator `H` on the
/// Krylov space of a start vector `b`: the orthonormal basis
/// `q_1, ..., q_k` of that space, `q_1 = b / |b|`, with
/// `H Q_k = Q_k T_k + beta_k q_{k+1} e_k^T`, `T_k` the tridiagonal
/// matrix of the `alphas` and the `betas`. The basis is kept whole and
/// reorthogonalized at every step.
pub(crate) struct LanczosBasis {
    /// The vectors of the basis, each of the dimension of the space.
    pub(super) basis: Vec<Vec<Complex>>,

    /// The matrix `T_k` and the norm of the start vector.
    pub(super) tridiag: JacobiMatrix,

    /// Whether the recursion ended by a breakdown before the `m`-th
    /// vector: the start vector spans an invariant subspace.
    pub(super) invariant: bool,
}

impl LanczosBasis {
    /// `(zeta I - T_k)^{-1} e_1` in basis coordinates, for non-real `zeta`.
    pub(crate) fn first_column(&self, zeta: Complex) -> Vec<Complex> {
        self.tridiag.first_column(zeta)
    }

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
                coordinates(self.tridiag.norm, values, vectors, |theta| {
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
                coordinates(self.tridiag.norm, values, vectors, |theta| {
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
                "LanczosBasis::expand: one coordinate per vector of the basis, {} vectors",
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
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::slice_norm;
    use fir::rng::Xorshift64;

    use crate::krylov::tridiagonalize;
    use crate::testing::{hermitian, overlap, product_by, random};

    /// The vectors of the basis are orthonormal and the first one is the
    /// normalized start vector, the accessors give the recurrence and the
    /// norm of the start, and `expand` forms `sum_j c_j q_j` in the order
    /// of the basis, refusing coordinates of another length.
    #[test]
    fn the_basis_is_orthonormal_and_expands_in_order() {
        let mut rng = Xorshift64::new(2026_1206);
        let a = hermitian(12, false, &mut rng);
        let b = random(12, &mut rng);
        let k = tridiagonalize(12, &product_by(&a), &b, 12).expect("tridiagonalize");
        let n = k.basis().len();
        assert_eq!(n, 12);
        assert_eq!(k.alphas().len(), n);
        assert_eq!(k.betas().len(), n);
        assert!(!k.invariant());
        assert!((k.norm() - slice_norm(&b)).abs() <= 1e-14 * k.norm());
        for (i, q) in k.basis().iter().enumerate() {
            for (j, p) in k.basis().iter().enumerate() {
                let want = if i == j { Complex::ONE } else { Complex::ZERO };
                assert!((overlap(q, p) - want).abs() <= 1e-13, "q_{i} against q_{j}");
            }
        }
        let factor = Complex::from(k.norm().recip());
        for (&x, &q) in b.iter().zip(&k.basis()[0]) {
            assert!(
                (q - x * factor).abs() <= 1e-14,
                "the first vector is not the start"
            );
        }
        // the coordinates on a unit vector give that vector of the basis
        for i in 0..n {
            let mut c = vec![Complex::ZERO; n];
            c[i] = Complex::ONE;
            let out = k.expand(&[c]).expect("expand");
            for (&x, &q) in out[0].iter().zip(&k.basis()[i]) {
                assert_eq!(x, q);
            }
        }
        // a combination is formed vector by vector, in the order of the basis
        let c: Vec<Complex> = (0..n).map(|j| Complex::from(j as f64 + 1.0)).collect();
        let out = k.expand(std::slice::from_ref(&c)).expect("expand");
        assert_eq!(out.len(), 1);
        for r in 0..n {
            let want: Complex = c.iter().zip(k.basis()).map(|(&x, q)| x * q[r]).sum();
            assert_eq!(out[0][r], want);
        }
        let Err(Error::InvalidInput(text)) = k.expand(&[c[..n - 1].to_vec()]) else {
            panic!("coordinates of another length were accepted")
        };
        assert_eq!(
            text,
            "LanczosBasis::expand: one coordinate per vector of the basis, 12 vectors"
        );
    }

    /// `first_column` is the first column of the inverse of the shifted
    /// Jacobi matrix: `(zeta I - T_k) y = e_1`.
    #[test]
    fn the_first_column_solves_the_shifted_system() {
        let mut rng = Xorshift64::new(41);
        let a = hermitian(9, false, &mut rng);
        let b = random(9, &mut rng);
        let k = tridiagonalize(9, &product_by(&a), &b, 7).expect("tridiagonalize");
        let n = k.alphas().len();
        assert_eq!(n, 7);
        let zeta = Complex::new(0.3, 0.9);
        let y = k.first_column(zeta);
        assert_eq!(y.len(), n);
        for r in 0..n {
            let mut residual = (zeta - Complex::from(k.alphas()[r])) * y[r];
            if r > 0 {
                residual -= Complex::from(k.betas()[r - 1]) * y[r - 1];
            }
            if r + 1 < n {
                residual -= Complex::from(k.betas()[r]) * y[r + 1];
            }
            if r == 0 {
                residual -= Complex::ONE;
            }
            assert!(
                residual.abs() <= 1e-12 * (1.0 + y[r].abs()),
                "row {r}: {residual}"
            );
        }
    }
}
