//
// Project : RustED
// File    : src/krylov/ritz.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Lanczos projections, Ritz vectors and their true residuals
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;
use crate::krylov::{Eigenpairs, Product};

use crate::dense::eigh;
use crate::krylov::product::image;
use crate::krylov::sturm::sturm_agrees;

/// The tridiagonal projection with the optional arrow of a thick restart.
/// `couplings[j]` joins retained vector `j` to the first new direction.
pub(super) fn projection(alphas: &[f64], betas: &[f64], couplings: &[Complex]) -> DenseMat {
    let mut t = DenseMat::zeros(alphas.len());
    for (j, &alpha) in alphas.iter().enumerate() {
        t.set(j, j, Complex::from(alpha));
        if j > 0 {
            t.set(j - 1, j, Complex::from(betas[j - 1]));
            t.set(j, j - 1, Complex::from(betas[j - 1]));
        }
    }
    let first = couplings.len();
    for (j, &c) in couplings.iter().enumerate() {
        t.set(j, first, c);
        t.set(first, j, c.conj());
    }
    t
}

/// Whether `|t y - theta y|` is at most `1e-12` of the Frobenius norm of `t`.
pub(super) fn eigen_pair_is_exact(t: &DenseMat, y: &DenseMat, i: usize, theta: f64) -> bool {
    let k = t.nrows();
    let mut norm = 0.0f64;
    let mut error = 0.0f64;
    for r in 0..k {
        let mut sum = Complex::ZERO;
        for c in 0..k {
            let entry = t.get(r, c);
            norm += entry.abs_sqr();
            sum += entry * y.get(c, i);
        }
        error += (sum - y.get(r, i) * Complex::from(theta)).abs_sqr();
    }
    error.sqrt() <= 1e-12 * norm.sqrt()
}

/// Expand one column of the projected eigenvectors in basis order.
pub(super) fn ritz_vector(
    basis: &[Vec<Complex>],
    y: &DenseMat,
    i: usize,
    dim: usize,
) -> Vec<Complex> {
    let mut v = vec![Complex::ZERO; dim];
    for (j, b) in basis.iter().enumerate() {
        let c = y.get(j, i);
        for (x, &bb) in v.iter_mut().zip(b) {
            *x += c * bb;
        }
    }
    v
}

/// Residual against the original operator, including the product length check.
pub(super) fn true_residual(matvec: &Product, v: &[Complex], theta: f64) -> Result<f64, Error> {
    let hv = image(matvec, v, "lanczos")?;
    Ok(v.iter()
        .zip(&hv)
        .map(|(&x, &hx)| (hx - x * Complex::from(theta)).abs_sqr())
        .sum::<f64>()
        .sqrt())
}

/// The wanted Ritz pairs of the unrestarted basis, checked by the Sturm count.
///
/// # Errors
/// Returns the errors of `eigh` and `image`, or `Error::NotConverged`
/// when the count disagrees with the spectrum of the projection.
pub(super) fn ritz(
    basis: &[Vec<Complex>],
    alphas: &[f64],
    betas: &[f64],
    dim: usize,
    matvec: &Product,
    n_eigen: usize,
) -> Result<Eigenpairs, Error> {
    let k = alphas.len();
    let t = projection(alphas, betas, &[]);
    let (thetas, y) = eigh(&t)?;
    let mut eigenvalues = Vec::with_capacity(n_eigen);
    let mut eigenvectors = Vec::with_capacity(n_eigen);
    let mut residuals = Vec::with_capacity(n_eigen);
    for (i, &theta) in thetas.iter().take(n_eigen).enumerate() {
        let v = ritz_vector(basis, &y, i, dim);
        residuals.push(true_residual(matvec, &v, theta)?);
        eigenvalues.push(theta);
        eigenvectors.push(v);
    }
    if !sturm_agrees(alphas, betas, &thetas) {
        return Err(Error::NotConverged {
            iterations: k,
            residual: residuals.iter().copied().fold(0.0, f64::max),
        });
    }
    Ok(Eigenpairs::new(eigenvalues, eigenvectors, residuals, k))
}
