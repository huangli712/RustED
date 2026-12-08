//
// Project : RustED (风荷)
// File    : src/linalg/krylov.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Lanczos tridiagonalization of a Hermitian operator on
//           the Krylov space of a start vector, and the functions of
//           the operator applied to that vector
//

use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;

use crate::linalg::eigh;
use crate::linalg::project;

/// A coupling below this many machine epsilons of the scale of the
/// tridiagonal matrix ends the recursion: the basis spans an invariant
/// subspace.
const BREAKDOWN: f64 = 32.0 * f64::EPSILON;

/// The product of an operator: `matvec(x)` is `H x`.
pub(crate) type Product<'a> = dyn Fn(&[Complex]) -> Result<Vec<Complex>, Error> + 'a;

/// The Lanczos tridiagonalization of a Hermitian operator `H` on the
/// Krylov space of a start vector `b`: the orthonormal basis
/// `q_1, ..., q_k` of that space, `q_1 = b / |b|`, with
/// `H Q_k = Q_k T_k + beta_k q_{k+1} e_k^T`, `T_k` the tridiagonal
/// matrix of the `alphas` and the `betas`. The basis is kept whole and
/// reorthogonalized twice at every step.
pub(crate) struct Krylov {
    /// The vectors of the basis, each of the dimension of the space.
    basis: Vec<Vec<Complex>>,

    /// The diagonal of `T_k`.
    alphas: Vec<f64>,

    /// The off-diagonal of `T_k`: `betas[j]` couples the vectors `j` and
    /// `j + 1`. The last one is the coupling that left the basis; it is
    /// zero when the basis spans an invariant subspace.
    betas: Vec<f64>,

    /// The norm of the start vector.
    norm: f64,

    /// Whether the recursion ended by a breakdown before the `m`-th
    /// vector: the start vector spans an invariant subspace.
    invariant: bool,
}

impl Krylov {
    /// Whether the basis spans an invariant subspace: the recursion ended
    /// by a breakdown before the `m`-th vector.
    pub(crate) fn invariant(&self) -> bool {
        self.invariant
    }

    /// `exp(-beta (H - shift)) b` for every `beta` of `betas`, in their
    /// order, through one eigendecomposition of `T_k`: the exponentials of
    /// the shifted operator applied to the start vector, every inverse
    /// temperature at once.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(crate) fn exp_minus(&self, betas: &[f64], shift: f64) -> Result<Vec<Vec<Complex>>, Error> {
        let (values, vectors) = eigh(&self.matrix())?;
        Ok(betas
            .iter()
            .map(|&beta| {
                self.on_eigen(&values, &vectors, |theta| {
                    Complex::from((-beta * (theta - shift)).exp())
                })
            })
            .collect())
    }

    /// `(z - H)^-1 b`, the resolvent, for every `z` of `zs` in their
    /// order, through one
    /// eigendecomposition of `T_k`: the shifts of one right-hand side
    /// share the basis.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(crate) fn resolvents(&self, zs: &[Complex]) -> Result<Vec<Vec<Complex>>, Error> {
        let (values, vectors) = eigh(&self.matrix())?;
        Ok(zs
            .iter()
            .map(|z| {
                self.on_eigen(&values, &vectors, |theta| {
                    Complex::ONE / (*z - Complex::from(theta))
                })
            })
            .collect())
    }

    /// The spectral measure of the start vector: the eigenvalues of
    /// `T_k` with the weights `|b|^2 |<e_1, v_i>|^2`, `v_i` the normalized
    /// eigenvectors, whose sum is `|b|^2`.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(crate) fn spectral_measure(&self) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let (values, vectors) = eigh(&self.matrix())?;
        let weights = (0..values.len())
            .map(|i| vectors.get(0, i).abs_sqr() * self.norm * self.norm)
            .collect();
        Ok((values, weights))
    }

    /// The tridiagonal matrix `T_k`.
    fn matrix(&self) -> Matrix {
        let mut t = Matrix::zeros_shape(self.alphas.len(), self.alphas.len());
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

    /// `|b| Q_k f(T_k) e_1` for the eigendecomposition `values`,
    /// `vectors` of `T_k`.
    fn on_eigen(
        &self,
        values: &[f64],
        vectors: &Matrix,
        f: impl Fn(f64) -> Complex,
    ) -> Vec<Complex> {
        // `|b| f(T_k) e_1` in the coordinates of the basis
        let mut coordinates = vec![Complex::ZERO; self.alphas.len()];
        for (i, &theta) in values.iter().enumerate() {
            let weight = f(theta) * vectors.get(0, i) * Complex::from(self.norm);
            for (j, coordinate) in coordinates.iter_mut().enumerate() {
                *coordinate += weight * vectors.get(j, i);
            }
        }
        let mut out = vec![Complex::ZERO; self.basis[0].len()];
        for (coordinate, q) in coordinates.into_iter().zip(&self.basis) {
            for (x, &y) in out.iter_mut().zip(q) {
                *x += coordinate * y;
            }
        }
        out
    }
}

/// The Lanczos tridiagonalization of the Hermitian operator given by its
/// product `matvec(x) = H x` on the Krylov space of the `start` vector
/// `b`: at most `m` vectors, the dimension of the space at most. The
/// recursion ends with `invariant` set when the basis spans an invariant
/// subspace before the `m`-th vector.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, `m = 0`, a start
/// vector of another length than the space, zero or not finite, and
/// when `matvec` returns a vector of another length; the errors of
/// `matvec` are passed on unchanged.
pub(crate) fn tridiagonalize(
    dim: usize,
    matvec: &Product,
    start: &[Complex],
    m: usize,
) -> Result<Krylov, Error> {
    if dim == 0 {
        return Err(Error::InvalidInput(
            "tridiagonalize: the space has the dimension 0".to_owned(),
        ));
    }
    if m == 0 {
        return Err(Error::InvalidInput(
            "tridiagonalize: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if start.len() != dim {
        return Err(Error::InvalidInput(format!(
            "tridiagonalize: the start vector has {} elements on a space of dimension {dim}",
            start.len()
        )));
    }
    let norm_start = norm(start);
    if start.iter().any(|z| !z.is_finite()) || norm_start == 0.0 {
        return Err(Error::InvalidInput(
            "tridiagonalize: the start vector must be finite and non-zero".to_owned(),
        ));
    }
    let m = m.min(dim);
    let mut v: Vec<Complex> = start.iter().map(|z| z.scale(norm_start.recip())).collect();
    let mut basis: Vec<Vec<Complex>> = Vec::with_capacity(m);
    let mut alphas: Vec<f64> = Vec::with_capacity(m);
    let mut betas: Vec<f64> = Vec::new();
    let mut previous: Option<Vec<Complex>> = None;
    let mut invariant = false;
    while basis.len() < m {
        basis.push(v.clone());
        let mut w = matvec(&v)?;
        if w.len() != dim {
            return Err(Error::InvalidInput(format!(
                "tridiagonalize: the product returns {} elements on a space of dimension {dim}",
                w.len()
            )));
        }
        let alpha = inner(&v, &w).re;
        for (x, &y) in w.iter_mut().zip(&v) {
            *x -= y.scale(alpha);
        }
        if let Some(previous) = &previous {
            let beta = betas[betas.len() - 1];
            for (x, &y) in w.iter_mut().zip(previous) {
                *x -= y.scale(beta);
            }
        }
        // the basis is kept whole: the new direction is orthogonal to
        // every vector of it, twice
        project(&mut w, &basis);
        project(&mut w, &basis);
        let beta = norm(&w);
        alphas.push(alpha);
        if beta <= BREAKDOWN * scale(alpha, betas.last()) {
            // an invariant subspace
            betas.push(0.0);
            invariant = basis.len() < m;
            break;
        }
        if basis.len() == m {
            // the coupling that leaves the basis is dropped
            betas.push(0.0);
            break;
        }
        betas.push(beta);
        for x in w.iter_mut() {
            *x = x.scale(beta.recip());
        }
        previous = Some(v);
        v = w;
    }
    Ok(Krylov {
        basis,
        alphas,
        betas,
        norm: norm_start,
        invariant,
    })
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

/// The scale of the tridiagonal matrix at the current step.
fn scale(alpha: f64, beta: Option<&f64>) -> f64 {
    alpha.abs().max(beta.copied().unwrap_or(0.0)).max(1.0)
}

/// The Lanczos tridiagonalization of a Hermitian operator on the Krylov
/// space of a start vector, without the basis: the three-term recurrence
/// alone, three vectors alive at a time.
///
/// An approximation. The basis is neither kept nor reorthogonalized, so
/// the vectors that `Tridiagonal::exp_minus` regenerates from the
/// `alphas` and the `betas` are orthonormal up to rounding only: when
/// the spectral cluster is dense, the Krylov dimension large or the
/// start vector spans the whole space, the error of the exponentials is
/// far beyond the machine precision. On the diagonal matrix
/// `diag([0, 1e-6, linspace(1, 2, 37), 1e6])` of order 40 at
/// `beta = 1e6`, with a start vector of equal components and `m = 40`,
/// it is about `4e-5`. The nodes of the spectral measure repeat through
/// ghost Ritz values: the nodes and the weights are no longer an exact
/// spectral measure, although the integral of a trace stays accurate in
/// the usual use. The path is for the blocks whose Krylov bases do not
/// fit the budget; the standard error of an estimate over such start
/// vectors covers their spread alone, not this bias.
pub(crate) struct Tridiagonal {
    /// The diagonal of `T_k`.
    alphas: Vec<f64>,

    /// The off-diagonal of `T_k`: `betas[j]` couples the vectors `j` and
    /// `j + 1`. The last one is the coupling that left the basis; it is
    /// zero when the start vector spans an invariant subspace or the
    /// `m`-th vector is reached.
    betas: Vec<f64>,

    /// The norm of the start vector.
    norm: f64,

    /// Number of steps taken, the vectors of the basis generated.
    steps: usize,
}

impl Tridiagonal {
    /// The spectral measure of the start vector: the eigenvalues of
    /// `T_k` with the weights `|b|^2 |<e_1, v_i>|^2`, `v_i` the
    /// normalized eigenvectors, whose sum is `|b|^2`.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(crate) fn spectral_measure(&self) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let (values, vectors) = eigh(&self.matrix())?;
        let weights = (0..values.len())
            .map(|i| vectors.get(0, i).abs_sqr() * self.norm * self.norm)
            .collect();
        Ok((values, weights))
    }

    /// `exp(-beta (H - shift)) b` for every `beta` of `betas`, in their
    /// order: the coordinates of the result on the eigenvectors of `T_k`
    /// through one eigendecomposition, then a second pass that
    /// regenerates the vectors of the basis one by one with the very
    /// recurrence of the first pass, from the `alphas` and the `betas`,
    /// and accumulates the coordinates on them. Three vectors and one
    /// output per inverse temperature are alive.
    ///
    /// The product must be deterministic, the same vector in giving the
    /// same vector out, since the second pass has to reproduce every
    /// vector of the first one; the product of a block by rows, summed
    /// over the rows independently, is.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a start vector of another
    /// length than the space and when `matvec` returns a vector of
    /// another length, and the errors of `eigh` and of `matvec`.
    pub(crate) fn exp_minus(
        &self,
        dim: usize,
        matvec: &Product,
        start: &[Complex],
        betas: &[f64],
        shift: f64,
    ) -> Result<Vec<Vec<Complex>>, Error> {
        if start.len() != dim {
            return Err(Error::InvalidInput(format!(
                "Tridiagonal::exp_minus: the start vector has {} elements on a space of dimension {dim}",
                start.len()
            )));
        }
        let (values, vectors) = eigh(&self.matrix())?;
        // `|b| f(T_k) e_1` in the coordinates of the eigenvectors, for
        // every inverse temperature
        let coordinates: Vec<Vec<Complex>> = betas
            .iter()
            .map(|&beta| {
                let mut coordinates = vec![Complex::ZERO; self.alphas.len()];
                for (i, &theta) in values.iter().enumerate() {
                    let weight = Complex::from((-beta * (theta - shift)).exp())
                        * vectors.get(0, i)
                        * Complex::from(self.norm);
                    for (j, coordinate) in coordinates.iter_mut().enumerate() {
                        *coordinate += weight * vectors.get(j, i);
                    }
                }
                coordinates
            })
            .collect();
        let mut out = vec![vec![Complex::ZERO; dim]; betas.len()];
        // the second pass: `q_1 = b / |b|`, then the recurrence of the
        // first pass with its coefficients, its order of subtraction and
        // its number of steps
        let mut v: Vec<Complex> = start.iter().map(|z| z.scale(self.norm.recip())).collect();
        let mut previous: Option<Vec<Complex>> = None;
        for j in 0..self.steps {
            let beta = self.betas[j];
            // the vector `j` of the regenerated basis carries the
            // coordinate `j` of every output
            for (o, coordinates) in out.iter_mut().zip(&coordinates) {
                for (x, &y) in o.iter_mut().zip(&v) {
                    *x += coordinates[j] * y;
                }
            }
            if beta == 0.0 {
                // the last vector: an invariant subspace or the `m`-th one
                break;
            }
            let mut w = matvec(&v)?;
            if w.len() != dim {
                return Err(Error::InvalidInput(format!(
                    "Tridiagonal::exp_minus: the product returns {} elements on a space of dimension {dim}",
                    w.len()
                )));
            }
            for (x, &y) in w.iter_mut().zip(&v) {
                *x -= y.scale(self.alphas[j]);
            }
            if let Some(previous) = &previous {
                let beta = self.betas[j - 1];
                for (x, &y) in w.iter_mut().zip(previous) {
                    *x -= y.scale(beta);
                }
            }
            for x in w.iter_mut() {
                *x = x.scale(beta.recip());
            }
            previous = Some(v);
            v = w;
        }
        Ok(out)
    }

    /// The tridiagonal matrix `T_k`.
    fn matrix(&self) -> Matrix {
        let mut t = Matrix::zeros_shape(self.alphas.len(), self.alphas.len());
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
}

/// The Lanczos tridiagonalization of the Hermitian operator given by its
/// product `matvec(x) = H x` on the Krylov space of the `start` vector
/// `b`, by the three-term recurrence without reorthogonalization and
/// without keeping the basis: at most `m` vectors, the dimension of the
/// space at most, the result `Tridiagonal`. The recurrence and its
/// breakdown test are those of `tridiagonalize`; the basis is not
/// reorthogonalized, see `Tridiagonal`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, `m = 0`, a start
/// vector of another length than the space, zero or not finite, and
/// when `matvec` returns a vector of another length; the errors of
/// `matvec` are passed on unchanged.
pub(crate) fn tridiagonalize_free(
    dim: usize,
    matvec: &Product,
    start: &[Complex],
    m: usize,
) -> Result<Tridiagonal, Error> {
    if dim == 0 {
        return Err(Error::InvalidInput(
            "tridiagonalize_free: the space has the dimension 0".to_owned(),
        ));
    }
    if m == 0 {
        return Err(Error::InvalidInput(
            "tridiagonalize_free: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if start.len() != dim {
        return Err(Error::InvalidInput(format!(
            "tridiagonalize_free: the start vector has {} elements on a space of dimension {dim}",
            start.len()
        )));
    }
    let norm_start = norm(start);
    if start.iter().any(|z| !z.is_finite()) || norm_start == 0.0 {
        return Err(Error::InvalidInput(
            "tridiagonalize_free: the start vector must be finite and non-zero".to_owned(),
        ));
    }
    let m = m.min(dim);
    let mut v: Vec<Complex> = start.iter().map(|z| z.scale(norm_start.recip())).collect();
    let mut alphas: Vec<f64> = Vec::with_capacity(m);
    let mut betas: Vec<f64> = Vec::with_capacity(m);
    let mut previous: Option<Vec<Complex>> = None;
    let mut steps = 0usize;
    while steps < m {
        let mut w = matvec(&v)?;
        if w.len() != dim {
            return Err(Error::InvalidInput(format!(
                "tridiagonalize_free: the product returns {} elements on a space of dimension {dim}",
                w.len()
            )));
        }
        let alpha = inner(&v, &w).re;
        for (x, &y) in w.iter_mut().zip(&v) {
            *x -= y.scale(alpha);
        }
        if let Some(previous) = &previous {
            let beta = betas[betas.len() - 1];
            for (x, &y) in w.iter_mut().zip(previous) {
                *x -= y.scale(beta);
            }
        }
        let beta = norm(&w);
        alphas.push(alpha);
        steps += 1;
        if beta <= BREAKDOWN * scale(alpha, betas.last()) {
            // an invariant subspace
            betas.push(0.0);
            break;
        }
        if steps == m {
            // the coupling that leaves the basis is dropped
            betas.push(0.0);
            break;
        }
        betas.push(beta);
        for x in w.iter_mut() {
            *x = x.scale(beta.recip());
        }
        previous = Some(v);
        v = w;
    }
    Ok(Tridiagonal {
        alphas,
        betas,
        norm: norm_start,
        steps,
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    use crate::testing::Rng;

    use crate::testing::hermitian;

    /// The product by the matrix `a`.
    fn product(a: &Matrix) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> + '_ {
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

    /// `f(A) b` by the dense spectral decomposition.
    fn dense(a: &Matrix, b: &[Complex], f: impl Fn(f64) -> Complex) -> Vec<Complex> {
        let (values, vectors) = eigh(a).expect("eigh");
        let n = a.nrows();
        // `f(A) v_i <v_i|b>` of every eigenvector
        let terms: Vec<(Complex, usize)> = (0..n)
            .map(|i| {
                let overlap: Complex = (0..n)
                    .map(|r| vectors.get(r, i).conj() * b[r])
                    .fold(Complex::ZERO, |sum, z| sum + z);
                (overlap * f(values[i]), i)
            })
            .collect();
        (0..n)
            .map(|r| {
                terms
                    .iter()
                    .map(|&(weight, i)| weight * vectors.get(r, i))
                    .fold(Complex::ZERO, |sum, z| sum + z)
            })
            .collect()
    }

    /// The largest distance of the values `found` to `expected`, relative
    /// to the largest expected value.
    fn gap(found: &[Complex], expected: &[Complex]) -> f64 {
        let scale = expected
            .iter()
            .map(|z| z.abs())
            .fold(0.0, f64::max)
            .max(1e-300);
        found
            .iter()
            .zip(expected)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
            / scale
    }

    /// A random start vector.
    fn start(n: usize, rng: &mut Rng) -> Vec<Complex> {
        (0..n)
            .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
            .collect()
    }

    /// With `m` the dimension the functions of the operator are those of
    /// the dense spectral decomposition, real and complex matrices, a
    /// larger `m` being cut to the dimension; the spectral measure is
    /// that of the dense eigenvectors and sums to the squared norm of the
    /// start vector.
    #[test]
    fn a_complete_basis_reproduces_the_dense_functions() {
        let mut rng = Rng(2026_1206);
        let (beta, z) = (0.7, Complex::new(1.3, 0.4));
        for (n, real) in [(1, true), (2, false), (7, true), (12, false), (16, true)] {
            let a = hermitian(n, real, &mut rng);
            let b = start(n, &mut rng);
            let norm_sqr = norm(&b).powi(2);
            let matvec = product(&a);
            let krylov = tridiagonalize(n, &matvec, &b, n + 5).expect("tridiagonalize");
            assert_eq!(krylov.alphas.len(), n);
            assert!(!krylov.invariant());
            assert!(
                gap(
                    &krylov.exp_minus(&[beta], 0.0).expect("exp")[0],
                    &dense(&a, &b, |e| Complex::from((-beta * e).exp()))
                ) < 1e-12
            );
            assert!(
                gap(
                    &krylov.resolvents(&[z]).expect("resolvents")[0],
                    &dense(&a, &b, |e| Complex::ONE / (z - Complex::from(e)))
                ) < 1e-12
            );

            let (values, weights) = krylov.spectral_measure().expect("measure");
            let (exact, vectors) = eigh(&a).expect("eigh");
            let dense_weights: Vec<f64> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|r| vectors.get(r, i).conj() * b[r])
                        .fold(Complex::ZERO, |sum, w| sum + w)
                        .abs_sqr()
                })
                .collect();
            for (x, y) in values.iter().zip(&exact) {
                assert!((x - y).abs() < 1e-12, "n = {n}: {x} vs {y}");
            }
            for (x, y) in weights.iter().zip(&dense_weights) {
                assert!((x - y).abs() < 1e-12 * norm_sqr, "n = {n}: {x} vs {y}");
            }
            let total: f64 = weights.iter().sum();
            assert!(
                (total - norm_sqr).abs() < 1e-14 * norm_sqr,
                "n = {n}: {total}"
            );
        }
    }

    /// A start vector inside an invariant subspace ends the recursion
    /// before the `m`-th vector, `invariant` is set and the functions
    /// are exact: an eigenvector, then a combination of three.
    #[test]
    fn an_eigenstate_spans_an_invariant_subspace() {
        let mut rng = Rng(77);
        let n = 8;
        let a = hermitian(n, false, &mut rng);
        let (values, vectors) = eigh(&a).expect("eigh");
        let matvec = product(&a);
        let column = |i: usize| -> Vec<Complex> { (0..n).map(|r| vectors.get(r, i)).collect() };
        let (beta, z) = (1.1, Complex::new(-0.4, 2.0));

        let b: Vec<Complex> = column(3).iter().map(|x| x.scale(2.5)).collect();
        let krylov = tridiagonalize(n, &matvec, &b, n).expect("tridiagonalize");
        assert_eq!(krylov.alphas.len(), 1);
        assert!(krylov.invariant());
        let expected: Vec<Complex> = b
            .iter()
            .map(|x| x.scale((-beta * values[3]).exp()))
            .collect();
        assert!(gap(&krylov.exp_minus(&[beta], 0.0).expect("exp")[0], &expected) < 1e-12);
        let expected: Vec<Complex> = b
            .iter()
            .map(|x| *x / (z - Complex::from(values[3])))
            .collect();
        assert!(gap(&krylov.resolvents(&[z]).expect("resolvents")[0], &expected) < 1e-12);
        let (found, weights) = krylov.spectral_measure().expect("measure");
        assert_eq!(found.len(), 1);
        assert!((found[0] - values[3]).abs() < 1e-12);
        assert!((weights[0] - norm(&b).powi(2)).abs() < 1e-12);

        let mut b = vec![Complex::ZERO; n];
        for (i, weight) in [(0, 0.7), (4, -1.3), (7, 0.9)] {
            for (x, y) in b.iter_mut().zip(column(i)) {
                *x += y.scale(weight);
            }
        }
        let krylov = tridiagonalize(n, &matvec, &b, n).expect("tridiagonalize");
        assert_eq!(krylov.alphas.len(), 3);
        assert!(krylov.invariant());
        assert!(
            gap(
                &krylov.exp_minus(&[beta], 0.0).expect("exp")[0],
                &dense(&a, &b, |e| Complex::from((-beta * e).exp()))
            ) < 1e-12
        );
        assert!(
            gap(
                &krylov.resolvents(&[z]).expect("resolvents")[0],
                &dense(&a, &b, |e| Complex::ONE / (z - Complex::from(e)))
            ) < 1e-12
        );
    }

    /// The basis stays orthonormal to rounding and obeys its three-term
    /// relation with the operator, the whole of it kept and
    /// reorthogonalized.
    #[test]
    fn the_basis_stays_orthonormal() {
        let mut rng = Rng(5);
        for (n, real) in [(24, false), (30, true)] {
            let a = hermitian(n, real, &mut rng);
            let b = start(n, &mut rng);
            let matvec = product(&a);
            let krylov = tridiagonalize(n, &matvec, &b, n).expect("tridiagonalize");
            let basis = &krylov.basis;
            for (i, q) in basis.iter().enumerate() {
                assert!((norm(q) - 1.0).abs() < 1e-13);
                for (j, other) in basis.iter().enumerate().take(i) {
                    assert!(inner(other, q).abs() < 1e-13, "n = {n}: ({j}, {i})");
                }
            }
            // `H q_j = alpha_j q_j + beta_{j-1} q_{j-1} + beta_j q_{j+1}`
            let scale = n as f64;
            for (j, q) in basis.iter().enumerate() {
                let mut hq = matvec(q).expect("matvec");
                for (x, &y) in hq.iter_mut().zip(q) {
                    *x -= y.scale(krylov.alphas[j]);
                }
                if j > 0 {
                    for (x, &y) in hq.iter_mut().zip(&basis[j - 1]) {
                        *x -= y.scale(krylov.betas[j - 1]);
                    }
                }
                if j + 1 < basis.len() {
                    for (x, &y) in hq.iter_mut().zip(&basis[j + 1]) {
                        *x -= y.scale(krylov.betas[j]);
                    }
                }
                assert!(
                    norm(&hq) < 1e-12 * scale,
                    "n = {n}, the vector {j}: {}",
                    norm(&hq)
                );
            }
        }
    }

    /// The error of the product passes through unchanged; a product of
    /// another length, `m = 0`, an empty space and a start vector of
    /// another length, zero or not finite are refused.
    #[test]
    fn errors_pass_through_and_bad_requests_are_refused() {
        let failing = |_x: &[Complex]| -> Result<Vec<Complex>, Error> {
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5,
            })
        };
        let one = [Complex::ONE];
        assert!(matches!(
            tridiagonalize(1, &failing, &one, 1),
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5
            })
        ));
        let short = |_x: &[Complex]| -> Result<Vec<Complex>, Error> { Ok(Vec::new()) };
        assert!(matches!(
            tridiagonalize(1, &short, &one, 1),
            Err(Error::InvalidInput(_))
        ));
        let identity = Matrix::identity(2);
        let matvec = product(&identity);
        let b = [Complex::ONE, Complex::from(2.0)];
        assert!(matches!(
            tridiagonalize(2, &matvec, &b, 0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            tridiagonalize(0, &matvec, &[], 1),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            tridiagonalize(2, &matvec, &one, 1),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            tridiagonalize(2, &matvec, &[Complex::ZERO, Complex::ZERO], 1),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            tridiagonalize(2, &matvec, &[Complex::ONE, Complex::new(f64::NAN, 0.0)], 1),
            Err(Error::InvalidInput(_))
        ));
        // the identity: every start vector spans an invariant subspace
        let krylov = tridiagonalize(2, &matvec, &b, 9).expect("tridiagonalize");
        assert_eq!(krylov.alphas.len(), 1);
        assert!(krylov.invariant());
        assert!((krylov.alphas[0] - 1.0).abs() < 1e-15);

        // `sigma_x`: two vectors, `m` cut to the dimension, the
        // tridiagonal matrix `[[0.8, 0.6], [0.6, -0.8]]`
        let flip = Matrix::from_real(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        let matvec = product(&flip);
        let krylov = tridiagonalize(2, &matvec, &b, 9).expect("tridiagonalize");
        assert_eq!(krylov.alphas.len(), 2);
        assert!(!krylov.invariant());
        for (x, y) in krylov.alphas.iter().zip([0.8, -0.8]) {
            assert!((x - y).abs() < 1e-15);
        }
        assert!((krylov.betas[0] - 0.6).abs() < 1e-15);
        assert_eq!(krylov.betas[1], 0.0);
    }

    /// The three-term recurrence of `tridiagonalize_free` with its basis
    /// kept explicitly: the reference of the regeneration.
    struct Explicit {
        /// The vectors generated, `q_1` first.
        basis: Vec<Vec<Complex>>,

        /// The diagonal.
        alphas: Vec<f64>,

        /// The off-diagonal, the last coupling included.
        betas: Vec<f64>,

        /// The norm of the start vector.
        norm: f64,
    }

    /// The three-term recurrence of `tridiagonalize_free`, the basis
    /// kept.
    fn explicit(dim: usize, matvec: &Product, start: &[Complex], m: usize) -> Explicit {
        let norm_start = norm(start);
        let m = m.min(dim);
        let mut v: Vec<Complex> = start.iter().map(|z| z.scale(norm_start.recip())).collect();
        let (mut basis, mut alphas, mut betas) = (Vec::new(), Vec::new(), Vec::new());
        let mut previous: Option<Vec<Complex>> = None;
        while alphas.len() < m {
            basis.push(v.clone());
            let mut w = matvec(&v).expect("matvec");
            let alpha = inner(&v, &w).re;
            for (x, &y) in w.iter_mut().zip(&v) {
                *x -= y.scale(alpha);
            }
            if let Some(previous) = &previous {
                let beta = betas[betas.len() - 1];
                for (x, &y) in w.iter_mut().zip(previous) {
                    *x -= y.scale(beta);
                }
            }
            let beta = norm(&w);
            alphas.push(alpha);
            if beta <= BREAKDOWN * scale(alpha, betas.last()) || alphas.len() == m {
                betas.push(0.0);
                break;
            }
            betas.push(beta);
            for x in w.iter_mut() {
                *x = x.scale(beta.recip());
            }
            previous = Some(v);
            v = w;
        }
        Explicit {
            basis,
            alphas,
            betas,
            norm: norm_start,
        }
    }

    /// `|b| Q f(T) e_1` on the explicit basis for every `beta` of
    /// `betas`, the coordinates as `Krylov::on_eigen` forms them.
    fn explicit_exp(found: &Explicit, betas: &[f64], shift: f64) -> Vec<Vec<Complex>> {
        let k = found.alphas.len();
        let mut t = Matrix::zeros_shape(k, k);
        for (j, &alpha) in found.alphas.iter().enumerate() {
            t.set(j, j, Complex::from(alpha));
            if j + 1 < k {
                t.set(j, j + 1, Complex::from(found.betas[j]));
                t.set(j + 1, j, Complex::from(found.betas[j]));
            }
        }
        let (values, vectors) = eigh(&t).expect("eigh");
        betas
            .iter()
            .map(|&beta| {
                let mut out = vec![Complex::ZERO; found.basis[0].len()];
                for (j, q) in found.basis.iter().enumerate() {
                    let mut coordinate = Complex::ZERO;
                    for (i, &theta) in values.iter().enumerate() {
                        coordinate += Complex::from((-beta * (theta - shift)).exp())
                            * vectors.get(0, i)
                            * Complex::from(found.norm)
                            * vectors.get(j, i);
                    }
                    for (x, &y) in out.iter_mut().zip(q) {
                        *x += coordinate * y;
                    }
                }
                out
            })
            .collect()
    }

    /// The second pass of `Tridiagonal::exp_minus` regenerates the
    /// vectors of the first one: against the same recurrence run with its
    /// basis kept, the exponentials agree to rounding, with three inverse
    /// temperatures and a random start of a real symmetric matrix of
    /// order 60 at `m = 20`.
    #[test]
    fn the_free_exponentials_come_from_the_regenerated_basis() {
        let mut rng = Rng(2026_1207);
        let a = hermitian(60, true, &mut rng);
        let b = start(60, &mut rng);
        let matvec = product(&a);
        let betas = [0.3, 1.0, 2.5];
        let free = tridiagonalize_free(60, &matvec, &b, 20).expect("free");
        assert_eq!(free.steps, 20);
        let expected = explicit_exp(&explicit(60, &matvec, &b, 20), &betas, 0.0);
        let found = free.exp_minus(60, &matvec, &b, &betas, 0.0).expect("exp");
        assert_eq!(found.len(), 3);
        for (found, expected) in found.iter().zip(&expected) {
            let scale = 1.0 + expected.iter().map(|z| z.abs()).fold(0.0, f64::max);
            for (x, y) in found.iter().zip(expected) {
                assert!((*x - *y).abs() <= 1e-12 * scale, "{x} against {y}");
            }
        }
    }

    /// Before the loss of orthogonality, `m = 12` on a matrix of order
    /// 60, the spectral measure of the free recurrence is that of the
    /// stored basis: the eigenvalues and the weights within `1e-9`.
    #[test]
    fn the_free_measure_is_the_stored_one_before_the_loss_of_orthogonality() {
        let mut rng = Rng(2026_1208);
        let a = hermitian(60, true, &mut rng);
        let b = start(60, &mut rng);
        let matvec = product(&a);
        let free = tridiagonalize_free(60, &matvec, &b, 12).expect("free");
        let stored = tridiagonalize(60, &matvec, &b, 12).expect("stored");
        let (found, found_weights) = free.spectral_measure().expect("measure");
        let (expected, expected_weights) = stored.spectral_measure().expect("measure");
        assert_eq!((found.len(), expected.len()), (12, 12));
        for (x, y) in found.iter().zip(&expected) {
            assert!((x - y).abs() <= 1e-9, "{x} against {y}");
        }
        for (x, y) in found_weights.iter().zip(&expected_weights) {
            assert!((x - y).abs() <= 1e-9, "{x} against {y}");
        }
    }

    /// The limitation of the free path, locked: on the diagonal matrix
    /// `diag([0, 1e-6, linspace(1, 2, 37), 1e6])` at `beta = 1e6` with a
    /// start vector of equal components and `m = 40`,
    /// `Tridiagonal::exp_minus` is off the dense exponential by a
    /// relative `1e-12` to `1e-3`, the order of the `4e-5` of its
    /// documentation; the stored basis of the same matrix is within
    /// `1e-3`.
    #[test]
    fn the_free_path_is_an_approximation() {
        let n = 40;
        let mut a = Matrix::zeros(n);
        let mut diagonal = vec![0.0, 1e-6];
        diagonal.extend((0..37).map(|k| 1.0 + k as f64 / 36.0));
        diagonal.push(1e6);
        for (i, &e) in diagonal.iter().enumerate() {
            a.set(i, i, Complex::from(e));
        }
        let b = vec![Complex::ONE; n];
        let matvec = product(&a);
        let beta = 1e6;

        let free = tridiagonalize_free(n, &matvec, &b, n).expect("free");
        let shift = free.spectral_measure().expect("measure").0[0];
        let expected = dense(&a, &b, |e| Complex::from((-beta * (e - shift)).exp()));
        let found = free.exp_minus(n, &matvec, &b, &[beta], shift).expect("exp");
        let missed = gap(&found[0], &expected);
        assert!((1e-12..=1e-3).contains(&missed), "{missed:e}");

        let stored = tridiagonalize(n, &matvec, &b, n).expect("stored");
        let shift = stored.spectral_measure().expect("measure").0[0];
        let expected = dense(&a, &b, |e| Complex::from((-beta * (e - shift)).exp()));
        // the stored basis is no better on this matrix: at `beta = 1e6`
        // over a spectrum spread by `1e6` the exponentials are sensitive
        // to the `1e-10` absolute precision of the Ritz values, about
        // `3e-5` relative, a limit of the eigendecomposition of `T` that
        // both paths share; the loss of orthogonality of the free path is
        // isolated by the two tests above
        let found = stored.exp_minus(&[beta], shift).expect("exp");
        assert!(gap(&found[0], &expected) <= 1e-3);
    }

    /// `tridiagonalize_free` refuses what `tridiagonalize` refuses, its
    /// own name in the message; `m` above the dimension gives
    /// `steps == dim` and the coefficients of the stored path; a start
    /// vector in an invariant subspace ends with a vanishing last
    /// coupling and no error.
    #[test]
    fn the_free_recurrence_refuses_what_the_stored_one_refuses() {
        let one = [Complex::ONE];
        let failing = |_x: &[Complex]| -> Result<Vec<Complex>, Error> {
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5,
            })
        };
        assert!(matches!(
            tridiagonalize_free(1, &failing, &one, 1),
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5
            })
        ));
        let short = |_x: &[Complex]| -> Result<Vec<Complex>, Error> { Ok(Vec::new()) };
        let message = |found: Result<Tridiagonal, Error>| match found {
            Err(Error::InvalidInput(message)) => Some(message),
            _ => None,
        };
        assert!(
            message(tridiagonalize_free(1, &short, &one, 1))
                .is_some_and(|m| m.starts_with("tridiagonalize_free: the product returns"))
        );
        let identity = Matrix::identity(2);
        let matvec = product(&identity);
        let b = [Complex::ONE, Complex::from(2.0)];
        assert!(
            message(tridiagonalize_free(2, &matvec, &b, 0))
                .is_some_and(|m| m.starts_with("tridiagonalize_free: at least one"))
        );
        assert!(
            message(tridiagonalize_free(0, &matvec, &[], 1))
                .is_some_and(|m| m.starts_with("tridiagonalize_free: the space"))
        );
        assert!(
            message(tridiagonalize_free(2, &matvec, &one, 1))
                .is_some_and(|m| m.starts_with("tridiagonalize_free: the start vector has"))
        );
        assert!(
            message(tridiagonalize_free(
                2,
                &matvec,
                &[Complex::ZERO, Complex::ZERO],
                1
            ))
            .is_some_and(|m| m.starts_with("tridiagonalize_free: the start vector must"))
        );
        assert!(
            message(tridiagonalize_free(
                2,
                &matvec,
                &[Complex::ONE, Complex::new(f64::NAN, 0.0)],
                1
            ))
            .is_some_and(|m| m.starts_with("tridiagonalize_free: the start vector must"))
        );
        // the identity: an invariant subspace at the first step
        let free = tridiagonalize_free(2, &matvec, &b, 9).expect("free");
        assert_eq!((free.steps, free.alphas.len(), free.betas.len()), (1, 1, 1));
        assert_eq!(free.betas[0], 0.0);
        // `sigma_x`: `m` cut to the dimension, the coefficients of the
        // stored path
        let flip = Matrix::from_real(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        let matvec = product(&flip);
        let free = tridiagonalize_free(2, &matvec, &b, 9).expect("free");
        let stored = tridiagonalize(2, &matvec, &b, 9).expect("stored");
        assert_eq!(free.steps, 2);
        // the stored path projects its vectors before it normalizes them:
        // the coefficients agree to rounding only
        for (x, y) in free.alphas.iter().zip(&stored.alphas) {
            assert!((x - y).abs() <= 1e-14, "{x} against {y}");
        }
        for (x, y) in free.betas.iter().zip(&stored.betas) {
            assert!((x - y).abs() <= 1e-14, "{x} against {y}");
        }
    }
}
