//
// Project : RustED (风荷)
// File    : src/linalg/lanczos.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Lanczos eigensolver for the lowest eigenpairs of a large
//           Hermitian operator given through its product
//

use std::f64::consts::FRAC_1_SQRT_2;

#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
#[cfg(feature = "parallel")]
use rayon::slice::{ParallelSlice, ParallelSliceMut};

use serde::{Deserialize, Serialize};

use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;

use crate::linalg::eigh;

/// Default largest Krylov dimension.
const DEFAULT_MAX_ITER: usize = 300;

/// Default tolerance of the Ritz residual `||H v - theta v||`.
const DEFAULT_TOL: f64 = 1e-10;

/// Krylov iterations between two convergence checks.
const CHECK_INTERVAL: usize = 5;

/// Depth the current Krylov block must reach before a converged pair
/// is accepted: the exact eigenvector of a higher eigenvalue may hide
/// in a small Krylov space, also in the one a fresh direction starts
/// once an invariant subspace is exhausted. A complete Krylov space is
/// checked at once.
const MIN_KRYLOV: usize = 4 * CHECK_INTERVAL;

/// A coupling below this many machine epsilons of the scale of the
/// tridiagonal matrix ends a Krylov block.
const BREAKDOWN: f64 = 32.0 * f64::EPSILON;

/// Seed of the pseudo-random vectors.
const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// The vectors of a basis whose components are removed from a vector
/// at the same time.
const BLOCK: usize = 16;

/// The coordinates of a vector one chunk holds.
const CHUNK: usize = 4096;

/// Components of at least so many complex multiply-adds are removed
/// with the threads. The tests always take that path.
#[cfg(feature = "parallel")]
const PARALLEL_PROJECT: usize = if cfg!(test) { 1 } else { 1 << 16 };

/// The product of an operator: `matvec(x)` is `A x`.
type Product<'a> = dyn Fn(&[Complex]) -> Result<Vec<Complex>, Error> + 'a;

/// A small xorshift generator, for the pseudo-random vectors of the
/// solver.
struct Rng(u64);

impl Rng {
    /// The next uniform number in `[0, 1)`.
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The options of the Lanczos eigensolver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LanczosOpts {
    /// Number of lowest eigenpairs wanted.
    pub n_eigen: usize,

    /// Largest Krylov dimension.
    pub max_iter: usize,

    /// Convergence criterion: the Ritz residual `||H v - theta v||` of
    /// every returned pair is at most `tol`.
    pub tol: f64,

    /// The start vector of the Krylov space, normalized on entry. A
    /// pseudo-random vector when `None`.
    pub start: Option<Vec<Complex>>,
}

impl Default for LanczosOpts {
    fn default() -> Self {
        Self {
            n_eigen: 1,
            max_iter: DEFAULT_MAX_ITER,
            tol: DEFAULT_TOL,
            start: None,
        }
    }
}

/// The lowest eigenpairs found by the Lanczos eigensolver.
#[derive(Clone, Debug, PartialEq)]
pub struct Lanczos {
    /// The Ritz values, ascending.
    eigenvalues: Vec<f64>,

    /// The Ritz vector of each Ritz value.
    eigenvectors: Vec<Vec<Complex>>,

    /// The residual `||H v - theta v||` of each pair.
    residuals: Vec<f64>,

    /// Number of Krylov iterations, restarts included.
    iterations: usize,
}

impl Lanczos {
    /// The Ritz values, ascending.
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// The Ritz vector of the `i`-th Ritz value, of unit norm.
    pub fn eigenvector(&self, i: usize) -> &[Complex] {
        &self.eigenvectors[i]
    }

    /// The residual `||H v - theta v||` of each pair.
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// Number of Krylov iterations, restarts included.
    pub fn iterations(&self) -> usize {
        self.iterations
    }
}

/// The `opts.n_eigen` lowest eigenpairs `H v = theta v` of the
/// Hermitian operator `matvec` on a space of dimension `dim`, by the
/// Lanczos method with full reorthogonalization: the lowest Ritz pairs
/// of the Krylov space built from the start vector.
///
/// One Ritz vector is found per distinct eigenvalue: a degenerate
/// partner is orthogonal to the Krylov space of the start vector and is
/// not reported. A converged pair is accepted once the current Krylov
/// block holds 20 vectors, earlier only when the space is complete:
/// when the start vector exhausts an invariant subspace, a fresh
/// direction starts a new block, and the converged pairs of the former
/// one wait for it.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, more eigenpairs
/// than the dimension, a Krylov dimension below the number of
/// eigenpairs, a tolerance that is not positive and finite or a start
/// vector of the wrong length, zero or non-finite (and when `matvec`
/// returns a vector of the wrong length), the errors of `matvec`, and
/// `Error::NotConverged` when a Ritz residual still exceeds `opts.tol`
/// after `opts.max_iter` iterations, when the budget ends before the
/// current Krylov block holds 20 vectors without the space being
/// complete, or when the Sturm count disagrees with the spectrum of the
/// tridiagonal matrix.
pub fn lanczos<F>(dim: usize, matvec: F, opts: &LanczosOpts) -> Result<Lanczos, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    deflated(dim, matvec, opts, &[])
}

/// `lanczos` in the orthogonal complement of the orthonormal `deflate`,
/// an invariant subspace of the operator: the start vector, every Krylov
/// vector and every fresh direction of a restart are made orthogonal to
/// `deflate` as well, and the limit of the iterations, the completeness
/// of the space and the restarts count the effective dimension
/// `dim - deflate.len()`. The operator stays the original one, so that
/// the residuals are those of `matvec` and no pair is taken from the
/// artificial zero modes the excluded directions would be in a
/// projected operator. Without `deflate` the run is the one of
/// `lanczos`.
///
/// # Errors
/// Returns the errors of `lanczos`, the effective dimension in place of
/// the dimension, and `Error::InvalidInput` for a vector of `deflate`
/// of the wrong length, a `deflate` that spans the whole space and a
/// start vector that lies in the deflated subspace.
pub(crate) fn deflated<F>(
    dim: usize,
    matvec: F,
    opts: &LanczosOpts,
    deflate: &[Vec<Complex>],
) -> Result<Lanczos, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    validate(dim, opts)?;
    let effective = dim - deflate.len();
    if let Some(short) = deflate.iter().position(|v| v.len() != dim) {
        return Err(Error::InvalidInput(format!(
            "lanczos: the deflation vector {short} has {} elements on a space of dimension {dim}",
            deflate[short].len()
        )));
    }
    if opts.n_eigen > effective {
        return Err(Error::InvalidInput(format!(
            "lanczos: {} eigenpairs wanted in a complement of dimension {effective}",
            opts.n_eigen
        )));
    }
    let max_iter = opts.max_iter.min(effective);
    let mut rng = Rng(SEED);
    let mut basis: Vec<Vec<Complex>> = Vec::with_capacity(max_iter);
    let mut alphas: Vec<f64> = Vec::with_capacity(max_iter);
    let mut betas: Vec<f64> = Vec::with_capacity(max_iter);
    let mut v = match &opts.start {
        Some(start) => {
            let mut v = start.clone();
            normalize(&mut v);
            v
        }
        None => random_unit(dim, &mut rng),
    };
    if !deflate.is_empty() {
        if orthogonalize(&mut v, deflate) <= 1e-8 {
            return Err(Error::InvalidInput(
                "lanczos: the start vector lies in the deflated subspace".to_owned(),
            ));
        }
        normalize(&mut v);
    }
    let mut previous: Option<Vec<Complex>> = None;
    // the position of the first vector of the Krylov block under
    // construction
    let mut block = 0usize;
    let mut worst = f64::INFINITY;
    loop {
        basis.push(v.clone());
        let mut w = matvec(&v)?;
        if w.len() != dim {
            return Err(Error::InvalidInput(format!(
                "lanczos: the product returns {} elements on a space of dimension {dim}",
                w.len()
            )));
        }
        let alpha = inner(&v, &w).re;
        for (x, &y) in w.iter_mut().zip(&v) {
            *x -= Complex::from(alpha) * y;
        }
        if let Some(previous) = &previous {
            let beta = Complex::from(betas[betas.len() - 1]);
            for (x, &y) in w.iter_mut().zip(previous) {
                *x -= beta * y;
            }
        }
        // the rounding that left the complement along the way
        if !deflate.is_empty() {
            project(&mut w, deflate);
        }
        let beta = orthogonalize(&mut w, &basis);
        alphas.push(alpha);
        if beta <= BREAKDOWN * scale(alpha, betas.last()) {
            // an invariant subspace: a fresh direction starts a new
            // block of the tridiagonal matrix
            betas.push(0.0);
            previous = None;
            block = basis.len();
            if basis.len() >= effective {
                // the basis spans the complement: the check below ends the run
                v = Vec::new();
            } else {
                let Some(fresh) = fresh_unit(&basis, deflate, dim, &mut rng) else {
                    return Err(Error::NotConverged {
                        iterations: basis.len(),
                        residual: worst,
                    });
                };
                v = fresh;
            }
        } else {
            betas.push(beta);
            for x in w.iter_mut() {
                *x *= Complex::from(beta.recip());
            }
            previous = Some(v);
            v = w;
        }

        let k = basis.len();
        let depth = k - block;
        let due = k >= opts.n_eigen
            && ((k.is_multiple_of(CHECK_INTERVAL) && depth >= MIN_KRYLOV)
                || k == max_iter
                || k >= effective);
        if due {
            let found = ritz(&basis, &alphas, &betas, dim, &matvec, opts.n_eigen)?;
            worst = found.residuals.iter().copied().fold(0.0, f64::max);
            // a converged pair is trusted from MIN_KRYLOV vectors of the
            // current block on, before that only from a complete space
            if worst <= opts.tol && (depth >= MIN_KRYLOV || k >= effective) {
                return Ok(found);
            }
        }
        if k == max_iter {
            break;
        }
    }
    Err(Error::NotConverged {
        iterations: basis.len(),
        residual: worst,
    })
}

/// Reject an empty space and unusable options.
fn validate(dim: usize, opts: &LanczosOpts) -> Result<(), Error> {
    if dim == 0 {
        return Err(Error::InvalidInput(
            "lanczos: the space has the dimension 0".to_owned(),
        ));
    }
    if opts.n_eigen == 0 || opts.n_eigen > dim {
        return Err(Error::InvalidInput(format!(
            "lanczos: {} eigenpairs wanted on a space of dimension {dim}",
            opts.n_eigen
        )));
    }
    if opts.max_iter < opts.n_eigen {
        return Err(Error::InvalidInput(format!(
            "lanczos: a Krylov dimension of {} for {} eigenpairs",
            opts.max_iter, opts.n_eigen
        )));
    }
    if !(opts.tol.is_finite() && opts.tol > 0.0) {
        return Err(Error::InvalidInput(
            "lanczos: the tolerance must be positive and finite".to_owned(),
        ));
    }
    if let Some(start) = &opts.start {
        if start.len() != dim {
            return Err(Error::InvalidInput(format!(
                "lanczos: the start vector has {} elements on a space of dimension {dim}",
                start.len()
            )));
        }
        if start.iter().any(|z| !z.is_finite()) || norm(start) == 0.0 {
            return Err(Error::InvalidInput(
                "lanczos: the start vector must be finite and non-zero".to_owned(),
            ));
        }
    }
    Ok(())
}

/// The wanted Ritz pairs of the Krylov basis: the Ritz values of its
/// tridiagonal matrix ascending with their vectors and residuals.
///
/// # Errors
/// Returns the errors of the dense eigensolver and of `matvec`, and
/// `Error::NotConverged` when the Sturm count disagrees with the
/// spectrum of the tridiagonal matrix.
fn ritz(
    basis: &[Vec<Complex>],
    alphas: &[f64],
    betas: &[f64],
    dim: usize,
    matvec: &Product,
    n_eigen: usize,
) -> Result<Lanczos, Error> {
    let k = alphas.len();
    let mut t = Matrix::zeros(k);
    for (j, &alpha) in alphas.iter().enumerate() {
        t.set(j, j, Complex::from(alpha));
        if j > 0 {
            t.set(j - 1, j, Complex::from(betas[j - 1]));
            t.set(j, j - 1, Complex::from(betas[j - 1]));
        }
    }
    let (thetas, y) = eigh(&t)?;
    let mut eigenvalues = Vec::with_capacity(n_eigen);
    let mut eigenvectors = Vec::with_capacity(n_eigen);
    let mut residuals = Vec::with_capacity(n_eigen);
    for (i, &theta) in thetas.iter().take(n_eigen).enumerate() {
        let mut v = vec![Complex::ZERO; dim];
        for (j, b) in basis.iter().enumerate() {
            let c = y.get(j, i);
            for (x, &y) in v.iter_mut().zip(b) {
                *x += c * y;
            }
        }
        let hv = matvec(&v)?;
        let residual = v
            .iter()
            .zip(&hv)
            .map(|(&x, &hx)| (hx - x * Complex::from(theta)).abs_sqr())
            .sum::<f64>()
            .sqrt();
        eigenvalues.push(theta);
        eigenvectors.push(v);
        residuals.push(residual);
    }
    if !sturm_agrees(alphas, betas, &thetas) {
        return Err(Error::NotConverged {
            iterations: k,
            residual: residuals.iter().copied().fold(0.0, f64::max),
        });
    }
    Ok(Lanczos {
        eigenvalues,
        eigenvectors,
        residuals,
        iterations: k,
    })
}

/// Whether the Sturm counts of the tridiagonal matrix `(alphas,
/// betas)` agree with its spectrum `thetas`, ascending: none below the
/// first, `i + 1` below the midpoint of two values separated by more
/// than a margin, all of them below the last.
fn sturm_agrees(alphas: &[f64], betas: &[f64], thetas: &[f64]) -> bool {
    let margin = 1e-8 * thetas.iter().fold(1.0f64, |m, &theta| m.max(theta.abs()));
    sturm_count(alphas, betas, thetas[0] - margin) == 0
        && thetas.windows(2).enumerate().all(|(i, pair)| {
            pair[1] - pair[0] <= margin
                || sturm_count(alphas, betas, 0.5 * (pair[0] + pair[1])) == i + 1
        })
        && sturm_count(alphas, betas, thetas[thetas.len() - 1] + margin) == thetas.len()
}

/// Number of eigenvalues of the tridiagonal matrix `(alphas, betas)`
/// at most `sigma`, by its Sturm sequence: the sign changes of the
/// leading principal minors, counted on the ratios `q_j = (alpha_j -
/// sigma) - beta_(j-1)^2 / q_(j-1)`.
fn sturm_count(alphas: &[f64], betas: &[f64], sigma: f64) -> usize {
    let mut count = 0;
    let mut q_previous = 0.0f64;
    for (j, &alpha) in alphas.iter().enumerate() {
        let mut q = alpha - sigma;
        if j > 0 && betas[j - 1] != 0.0 {
            q -= betas[j - 1] * betas[j - 1] / q_previous;
        }
        if q == 0.0 {
            // `sigma` is an eigenvalue of a leading block: counted below
            q = -f64::MIN_POSITIVE;
        }
        if q < 0.0 {
            count += 1;
        }
        q_previous = q;
    }
    count
}

/// The inner product `a^dag b`.
fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.conj() * y)
        .fold(Complex::ZERO, |sum, term| sum + term)
}

/// The norm of `v`.
fn norm(v: &[Complex]) -> f64 {
    v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
}

/// Scale `v` to the unit norm.
fn normalize(v: &mut [Complex]) {
    let factor = Complex::from(norm(v).recip());
    for x in v.iter_mut() {
        *x *= factor;
    }
}

/// A pseudo-random vector of the unit norm.
fn random_unit(dim: usize, rng: &mut Rng) -> Vec<Complex> {
    let mut v: Vec<Complex> = (0..dim)
        .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
        .collect();
    normalize(&mut v);
    v
}

/// A pseudo-random vector of the unit norm, orthogonal to the
/// orthonormal `basis` and to the orthonormal `deflate`; `None` when no
/// direction is left.
fn fresh_unit(
    basis: &[Vec<Complex>],
    deflate: &[Vec<Complex>],
    dim: usize,
    rng: &mut Rng,
) -> Option<Vec<Complex>> {
    (0..8).find_map(|_| {
        let mut v = random_unit(dim, rng);
        if orthogonalize(&mut v, basis) <= 1e-8 {
            return None;
        }
        if !deflate.is_empty() && orthogonalize(&mut v, deflate) <= 1e-8 {
            return None;
        }
        normalize(&mut v);
        Some(v)
    })
}

/// Remove the components of the orthonormal `basis` from `v`, with the
/// Daniel-Golub-Kahan correction: a second pass when the first one
/// halves the norm. Returns the norm of the result.
pub(crate) fn orthogonalize(v: &mut [Complex], basis: &[Vec<Complex>]) -> f64 {
    let before = norm(v);
    project(v, basis);
    let mut after = norm(v);
    if after < FRAC_1_SQRT_2 * before {
        project(v, basis);
        after = norm(v);
    }
    after
}

/// Remove the components of the orthonormal `basis` from `v`: the basis
/// in blocks of `BLOCK` vectors, the components of a block those of the
/// same `v`, removed together from every coordinate in the order of the
/// block. The coordinates are taken in chunks of `CHUNK`, the partial
/// components of every chunk summed in the order of the chunks, so that
/// the result is the same whatever the threads; the chunks are shared
/// among the threads when the feature `parallel` is on and the work is
/// large.
pub(crate) fn project(v: &mut [Complex], basis: &[Vec<Complex>]) {
    for block in basis.chunks(BLOCK) {
        #[cfg(feature = "parallel")]
        if v.len().saturating_mul(block.len()) >= PARALLEL_PROJECT {
            // the chunks read once by the components and again, from the
            // cache, by the removal
            let partials: Vec<Vec<Complex>> = v
                .par_chunks(CHUNK)
                .enumerate()
                .map(|(index, range)| components_of(block, range, index * CHUNK))
                .collect();
            let components = summed(&partials, block.len());
            v.par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(index, range)| remove(range, block, &components, index * CHUNK));
            continue;
        }
        let partials: Vec<Vec<Complex>> = v
            .chunks(CHUNK)
            .enumerate()
            .map(|(index, range)| components_of(block, range, index * CHUNK))
            .collect();
        let components = summed(&partials, block.len());
        remove(v, block, &components, 0);
    }
}

/// The partial components of the vectors `block` along the coordinates
/// `first..` of `v` that `range` holds.
fn components_of(block: &[Vec<Complex>], range: &[Complex], first: usize) -> Vec<Complex> {
    block
        .iter()
        .map(|b| inner(&b[first..first + range.len()], range))
        .collect()
}

/// The components of `count` vectors, the partials of every chunk summed
/// in the order of the chunks.
fn summed(partials: &[Vec<Complex>], count: usize) -> Vec<Complex> {
    (0..count)
        .map(|i| {
            partials
                .iter()
                .map(|part| part[i])
                .fold(Complex::ZERO, |sum, term| sum + term)
        })
        .collect()
}

/// Remove the `components` of the vectors `block` from the coordinates
/// `first..` of `v`.
fn remove(v: &mut [Complex], block: &[Vec<Complex>], components: &[Complex], first: usize) {
    for (k, x) in v.iter_mut().enumerate() {
        for (&c, b) in components.iter().zip(block) {
            *x -= c * b[first + k];
        }
    }
}

/// The scale of the tridiagonal matrix at the current step.
fn scale(alpha: f64, beta: Option<&f64>) -> f64 {
    alpha.abs().max(beta.copied().unwrap_or(0.0)).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use std::mem::size_of;

    use crate::basis::{Charge, Sector};
    use crate::linalg::Csr;

    use crate::models::hubbard_chain;

    use crate::testing::Rng;

    use crate::testing::hermitian;

    /// The product by the matrix `a`.
    fn product(a: Matrix) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> {
        move |x| {
            let mut y = vec![Complex::ZERO; a.nrows()];
            for (i, y_i) in y.iter_mut().enumerate() {
                for (j, &x_j) in x.iter().enumerate() {
                    *y_i += a.get(i, j) * x_j;
                }
            }
            Ok(y)
        }
    }

    /// The `n_eigen` lowest eigenpairs of the dense matrix `a`.
    fn dense_lowest(a: &Matrix, n_eigen: usize) -> (Vec<f64>, Vec<Vec<Complex>>) {
        let (w, v) = eigh(a).expect("eigh");
        let eigenvalues: Vec<f64> = w.iter().take(n_eigen).copied().collect();
        let eigenvectors: Vec<Vec<Complex>> = (0..n_eigen)
            .map(|i| (0..a.nrows()).map(|r| v.get(r, i)).collect())
            .collect();
        (eigenvalues, eigenvectors)
    }

    /// Assert the Lanczos eigenpairs are the lowest dense ones within
    /// `tol`, the vectors equal up to a phase, and the reported
    /// residuals are the true ones.
    fn assert_lowest(
        found: &Lanczos,
        expected: &[f64],
        vectors: &[Vec<Complex>],
        matvec: &Product,
        tol: f64,
    ) {
        assert_eq!(found.eigenvalues().len(), expected.len());
        for (i, ((&theta, v), reference)) in expected
            .iter()
            .zip(&found.eigenvectors)
            .zip(vectors)
            .enumerate()
        {
            assert!(
                (found.eigenvalues()[i] - theta).abs() <= tol,
                "eigenvalue {i}"
            );
            assert!((norm(v) - 1.0).abs() < 1e-12);
            let overlap = inner(reference, v).abs();
            assert!((overlap - 1.0).abs() < 1e-8, "vector {i}: {overlap}");
            let hv = matvec(v).expect("matvec");
            let ritz = found.eigenvalues()[i];
            let residual = v
                .iter()
                .zip(&hv)
                .map(|(&x, &hx)| (hx - x * Complex::from(ritz)).abs_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(residual <= tol, "residual {i}: {residual}");
            assert!(
                (residual - found.residuals()[i]).abs() < 1e-14,
                "reported residual {i}: {} vs {residual}",
                found.residuals()[i]
            );
        }
    }

    /// The lowest Ritz pairs are the lowest dense eigenpairs of random
    /// Hermitian matrices, real and complex.
    #[test]
    fn matches_the_dense_spectrum() {
        let mut rng = Rng(17);
        for real in [true, false] {
            let a = hermitian(30, real, &mut rng);
            let matvec = product(a.clone());
            let (expected, vectors) = dense_lowest(&a, 3);
            let opts = LanczosOpts {
                n_eigen: 3,
                tol: 1e-12,
                ..Default::default()
            };
            let found = lanczos(30, &matvec, &opts).expect("lanczos");
            assert_lowest(&found, &expected, &vectors, &matvec, 1e-12);
        }
    }

    /// A converged pair is accepted from 20 Krylov vectors on, earlier
    /// only from a complete space: the eigenvector of a higher
    /// eigenvalue as the start vector, with a budget of one iteration,
    /// has a zero residual and must still not pass for the lowest pair.
    /// `deflated` finds the lowest pair of the complement of its vectors,
    /// through the restarts in the complement too: the searches of
    /// `diag(1, 2, 3)`, each one deflated by the vectors found before,
    /// give `1, 2, 3`, the last one in a complement of dimension one; on
    /// `diag(1, 1, 2)` the partner of the twofold level comes first.
    #[test]
    fn the_deflated_searches_enumerate_the_levels() {
        let opts = LanczosOpts {
            n_eigen: 1,
            max_iter: 3,
            tol: 1e-12,
            start: None,
        };
        for (diagonal, expected) in [
            (vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]),
            (vec![1.0, 1.0, 2.0], vec![1.0, 1.0, 2.0]),
        ] {
            let mut data = Vec::new();
            for (i, &e) in diagonal.iter().enumerate() {
                for j in 0..diagonal.len() {
                    data.push(if i == j {
                        Complex::from(e)
                    } else {
                        Complex::ZERO
                    });
                }
            }
            let product = product(Matrix::from_vec(3, 3, data));
            let mut known: Vec<Vec<Complex>> = Vec::new();
            for &level in &expected {
                let found = deflated(3, &product, &opts, &known).expect("search");
                assert!((found.eigenvalues()[0] - level).abs() < 1e-12);
                assert!(found.residuals()[0] <= opts.tol);
                // orthonormal to the states kept before
                let mut state = found.eigenvector(0).to_vec();
                for v in &known {
                    let overlap: Complex = state.iter().zip(v).map(|(a, b)| a.conj() * *b).sum();
                    assert!(overlap.abs() < 1e-12, "{overlap}");
                }
                orthogonalize(&mut state, &known);
                normalize(&mut state);
                known.push(state);
            }
        }
        // a wrong deflation vector, the whole space deflated and a start
        // inside the deflated subspace are refused
        let product = product(Matrix::identity(3));
        let whole: Vec<Vec<Complex>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| Complex::from(if i == j { 1.0 } else { 0.0 }))
                    .collect()
            })
            .collect();
        let first = vec![Complex::ONE, Complex::ZERO, Complex::ZERO];
        assert!(deflated(3, &product, &opts, &[vec![Complex::ONE; 2]]).is_err());
        assert!(deflated(3, &product, &opts, &whole).is_err());
        assert!(
            deflated(
                3,
                &product,
                &LanczosOpts {
                    start: Some(first),
                    ..opts.clone()
                },
                &[vec![Complex::ONE, Complex::ZERO, Complex::ZERO]]
            )
            .is_err()
        );
    }

    #[test]
    fn a_shallow_krylov_space_accepts_nothing() {
        let diagonal = || {
            let mut a = Matrix::zeros(2);
            a.set(0, 0, Complex::from(3.0));
            product(a)
        };
        let opts = LanczosOpts {
            n_eigen: 1,
            max_iter: 1,
            tol: 1e-10,
            start: Some(vec![Complex::ONE, Complex::ZERO]),
        };
        let err = lanczos(2, diagonal(), &opts).expect_err("one vector is not enough");
        assert!(
            matches!(err, Error::NotConverged { iterations: 1, residual } if residual <= 1e-10),
            "{err:?}"
        );
        // the complete space of the two states is accepted at once
        let opts = LanczosOpts {
            max_iter: 2,
            ..opts
        };
        let found = lanczos(2, diagonal(), &opts).expect("the complete space");
        assert_eq!(found.eigenvalues(), [0.0]);
    }

    /// The lowest five eigenpairs of Hubbard blocks held in a sparse
    /// matrix are the dense ones, within `1e-12`.
    #[test]
    fn hubbard_blocks() {
        for (sites, n) in [(4usize, 2usize), (6, 2)] {
            let model = hubbard_chain(sites, 1.0, 4.0, 0.0).expect("model");
            let sector =
                Sector::new(&model.space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
            let dim = sector.len();
            let csr: Csr = model
                .hamiltonian
                .transitions(&model.space, &sector, &sector, 0.0)
                .expect("table")
                .to_csr(dim, dim)
                .expect("csr");
            let matvec = |x: &[Complex]| csr.matvec(x);
            let (expected, vectors) = dense_lowest(&csr.to_dense().expect("dense"), 5);
            let opts = LanczosOpts {
                n_eigen: 5,
                tol: 1e-12,
                ..Default::default()
            };
            let found = lanczos(dim, matvec, &opts).expect("lanczos");
            assert_lowest(&found, &expected, &vectors, &matvec, 1e-12);
        }
    }

    /// A start vector in a small invariant subspace exhausts it: a
    /// fresh direction is started, and the converged eigenvector of the
    /// subspace (the eigenvalue 3) does not pass for the lowest
    /// eigenpair of the whole space.
    #[test]
    fn restarts_after_an_invariant_subspace() {
        let diagonal = [3.0, 5.0, 1.0, 7.0, 0.5, 2.0, 9.0, 4.0, 4.5, 6.0, 8.0, 3.5];
        let dim = diagonal.len();
        let matvec = |x: &[Complex]| {
            Ok(x.iter()
                .zip(diagonal)
                .map(|(&x, d)| Complex::from(d) * x)
                .collect())
        };
        let mut start = vec![Complex::ZERO; dim];
        start[0] = Complex::ONE;
        start[1] = Complex::from(0.3);
        let opts = LanczosOpts {
            n_eigen: 1,
            tol: 1e-12,
            start: Some(start),
            ..Default::default()
        };
        let found = lanczos(dim, matvec, &opts).expect("lanczos");
        assert!((found.eigenvalues()[0] - 0.5).abs() < 1e-14);
        assert!(found.iterations() > 2);
        assert!((found.eigenvector(0)[4].abs() - 1.0).abs() < 1e-10);
    }

    /// The options are JSON and come back, the start vector included.
    #[test]
    fn the_options_are_json() {
        let opts = LanczosOpts {
            n_eigen: 2,
            max_iter: 40,
            tol: 1e-8,
            start: Some(vec![Complex::ONE, Complex::I]),
        };
        let json = serde_json::to_string(&opts).expect("serialize");
        let back: LanczosOpts = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, opts);
    }

    /// A start vector whose Krylov space closes exactly at the 20th
    /// vector: the end of a chain of 20 sites, next to an isolated
    /// level. The lowest value of the chain is converged when its block
    /// is exhausted and a fresh direction starts: it must not pass for
    /// the lowest one of the whole space before that direction is
    /// explored.
    #[test]
    fn a_closed_block_waits_for_the_fresh_direction() {
        let (chain, level) = (20usize, -10.0);
        let dim = chain + 1;
        let matvec = |x: &[Complex]| {
            let mut y = vec![Complex::ZERO; dim];
            for i in 0..chain {
                if i > 0 {
                    y[i] += x[i - 1];
                }
                if i + 1 < chain {
                    y[i] += x[i + 1];
                }
            }
            y[chain] = Complex::from(level) * x[chain];
            Ok(y)
        };
        let mut start = vec![Complex::ZERO; dim];
        start[0] = Complex::ONE;
        let opts = LanczosOpts {
            n_eigen: 1,
            tol: 1e-10,
            start: Some(start),
            ..Default::default()
        };
        let found = lanczos(dim, matvec, &opts).expect("lanczos");
        let lowest = found.eigenvalues()[0];
        assert!((lowest - level).abs() < 1e-10, "{lowest}");
    }

    /// The Sturm count is the number of dense eigenvalues below a
    /// shift, also with a repeated eigenvalue and a zero coupling.
    #[test]
    fn sturm_count_agrees_with_the_dense_eigenvalues() {
        let mut rng = Rng(23);
        for k in [1usize, 2, 3, 10, 30] {
            let alphas: Vec<f64> = (0..k).map(|_| 4.0 * rng.next() - 2.0).collect();
            let betas: Vec<f64> = (0..k.saturating_sub(1)).map(|_| rng.next()).collect();
            let mut t = Matrix::zeros(k);
            for (j, &alpha) in alphas.iter().enumerate() {
                t.set(j, j, Complex::from(alpha));
                if j > 0 {
                    t.set(j - 1, j, Complex::from(betas[j - 1]));
                    t.set(j, j - 1, Complex::from(betas[j - 1]));
                }
            }
            let (thetas, _) = eigh(&t).expect("eigh");
            assert!(sturm_agrees(&alphas, &betas, &thetas), "k = {k}");
        }
        // the repeated eigenvalue 1 of two decoupled blocks, counted at the shift itself
        assert_eq!(sturm_count(&[1.0, 1.0, 2.0], &[0.0, 0.0], 0.5), 0);
        assert_eq!(sturm_count(&[1.0, 1.0, 2.0], &[0.0, 0.0], 1.0), 2);
        assert_eq!(sturm_count(&[1.0, 1.0, 2.0], &[0.0, 0.0], 2.5), 3);
        // the eigenvalues -2, 2 and 4 of a 2 x 2 block and a 1 x 1 block
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], -3.0), 0);
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], 1.5), 1);
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], 3.0), 2);
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], 5.0), 3);
    }

    /// Unusable options are rejected, and a Krylov dimension too small
    /// to resolve the eigenpairs is reported as not converged.
    #[test]
    fn rejects_invalid_options_and_reports_stagnation() {
        let mut rng = Rng(5);
        let a = hermitian(30, false, &mut rng);
        let matvec = product(a);
        let mut opts = LanczosOpts::default();
        assert!(matches!(
            lanczos(0, &matvec, &opts),
            Err(Error::InvalidInput(_))
        ));
        for (n_eigen, max_iter, tol) in [
            (0usize, 300usize, 1e-10),
            (31, 300, 1e-10),
            (3, 2, 1e-10),
            (3, 300, 0.0),
        ] {
            opts = LanczosOpts {
                n_eigen,
                max_iter,
                tol,
                start: None,
            };
            assert!(matches!(
                lanczos(30, &matvec, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
        for start in [vec![], vec![Complex::ZERO; 30]] {
            opts = LanczosOpts {
                start: Some(start),
                ..Default::default()
            };
            assert!(matches!(
                lanczos(30, &matvec, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
        opts = LanczosOpts {
            n_eigen: 3,
            max_iter: 3,
            ..Default::default()
        };
        match lanczos(30, &matvec, &opts) {
            Err(Error::NotConverged {
                iterations,
                residual,
            }) => {
                assert_eq!(iterations, 3);
                assert!(residual > opts.tol);
            }
            other => panic!("{other:?}"),
        }
    }

    /// The lowest five eigenpairs of the half-filled spin-zero block
    /// of the 8-site Hubbard chain (16 spin orbitals, 4,900 states) are
    /// those of the explicit dense full spectrum, within the byte
    /// budget, within `1e-12`. Half an hour in the release profile, so
    /// run it with `cargo test --release --lib
    /// lowest_five_of_the_4900_block -- --ignored --nocapture`.
    #[test]
    #[ignore = "minutes: the dense spectrum of a 4900 x 4900 matrix"]
    fn lowest_five_of_the_4900_block() {
        let model = hubbard_chain(8, 1.0, 4.0, 0.0).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(4), Charge::NDown(4)]).expect("sector");
        let dim = sector.len();
        assert_eq!(dim, 4900);
        let csr: Csr = model
            .hamiltonian
            .transitions(&model.space, &sector, &sector, 0.0)
            .expect("table")
            .to_csr(dim, dim)
            .expect("csr");
        let opts = LanczosOpts {
            n_eigen: 5,
            tol: 1e-12,
            ..Default::default()
        };
        let matvec = |x: &[Complex]| csr.matvec(x);
        let start = Instant::now();
        let found = lanczos(dim, matvec, &opts).expect("lanczos");
        eprintln!(
            "lanczos: {} iterations in {:.3} s, residuals {:?}",
            found.iterations(),
            start.elapsed().as_secs_f64(),
            found.residuals()
        );
        // the explicit dense full spectrum: the block comes from `assemble`
        // and passes the default budget of `eigh`, five dense matrices
        let dense = model
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("dense");
        assert_eq!((dense.nrows(), dense.ncols()), (dim, dim));
        assert!(5 * dim * dim * size_of::<Complex>() <= 2 << 30);
        let start = Instant::now();
        let (expected, vectors) = dense_lowest(&dense, 5);
        eprintln!("dense spectrum in {:.1} s", start.elapsed().as_secs_f64());
        let matvec = |x: &[Complex]| dense_lowest_product(&dense, x);
        assert_lowest(&found, &expected, &vectors, &matvec, 1e-12);
    }

    /// The product by the dense matrix `a`.
    fn dense_lowest_product(a: &Matrix, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        let mut y = vec![Complex::ZERO; a.nrows()];
        for (i, y_i) in y.iter_mut().enumerate() {
            for (j, &x_j) in x.iter().enumerate() {
                *y_i += a.get(i, j) * x_j;
            }
        }
        Ok(y)
    }

    /// `orthogonalize` removes the components of the basis from a
    /// vector, a basis of several blocks long, and keeps the result
    /// orthogonal for a vector almost inside the span, where the second
    /// pass comes: the overlaps below `1e-13`, the norm returned the one
    /// of the result.
    #[test]
    fn a_vector_is_made_orthogonal_to_a_long_basis() {
        let (dim, count) = (100, 3 * BLOCK + 5);
        let mut rng = Rng(2026_1205);
        // an orthonormal basis: the eigenvectors of a random matrix
        let (_, vectors) = eigh(&hermitian(dim, false, &mut rng)).expect("eigh");
        let basis: Vec<Vec<Complex>> = (0..count)
            .map(|c| (0..dim).map(|r| vectors.get(r, c)).collect())
            .collect();
        let overlaps = |v: &[Complex]| {
            basis
                .iter()
                .map(|b| inner(b, v).abs())
                .fold(0.0f64, f64::max)
        };
        // a generic vector
        let mut v: Vec<Complex> = (0..dim)
            .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
            .collect();
        normalize(&mut v);
        let after = orthogonalize(&mut v, &basis);
        assert!(overlaps(&v) < 1e-13, "{}", overlaps(&v));
        assert!((after - norm(&v)).abs() < 1e-14);
        assert!(after > 0.1, "{after}");
        // a vector almost inside the span: the first basis vector and a
        // small part of the last one
        let mut v: Vec<Complex> = basis[0]
            .iter()
            .zip(&basis[count - 1])
            .map(|(&x, &y)| x + y.scale(1e-7))
            .collect();
        normalize(&mut v);
        let before = norm(&v);
        let after = orthogonalize(&mut v, &basis);
        assert!(after < FRAC_1_SQRT_2 * before, "the second pass is due");
        assert!(overlaps(&v) < 1e-13, "{}", overlaps(&v));
        // what is left points along the last basis vector
        assert!((inner(&basis[count - 1], &v).abs() - after).abs() < 1e-13);
    }
}
