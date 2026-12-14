//
// Project : RustED (风荷)
// File    : src/iterative/krylov.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Lanczos tridiagonalization of a Hermitian operator on
//           the Krylov space of a start vector, and the functions of
//           the operator applied to that vector
//

use std::mem::size_of;
use std::sync::OnceLock;

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::eigh;
use crate::vector::{inner, norm, project, scale};

/// A coupling below this many machine epsilons of the scale of the
/// tridiagonal matrix ends the recursion: the basis spans an invariant
/// subspace.
const BREAKDOWN: f64 = 32.0 * f64::EPSILON;

/// A start vector whose norm off the deflating vectors is below this
/// fraction of its norm lies in their span.
const DEFLATED: f64 = 1e-8;

/// The product of an operator: `matvec(x)` is `H x`.
pub(crate) type Product<'a> = dyn Fn(&[Complex]) -> Result<Vec<Complex>, Error> + 'a;

/// The eigendecomposition of a tridiagonal matrix, kept once taken.
type Decomposition = Result<(Vec<f64>, Matrix), Error>;

/// The bytes of one vector of the dimension `dim`.
pub(super) fn vector_bytes(dim: usize) -> usize {
    dim.saturating_mul(size_of::<Complex>())
}

/// The product `matvec(x)` of an operator, refused unless it holds one
/// amplitude per component of `x`: a certification pairs the product
/// with its vector component by component, so a shorter one would
/// truncate its residual and an empty one make it vanish, and a
/// recurrence takes the product for its next vector. `caller` names
/// the search in the error.
pub(super) fn image<F>(matvec: &F, x: &[Complex], caller: &str) -> Result<Vec<Complex>, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error> + ?Sized,
{
    let product = matvec(x)?;
    if product.len() != x.len() {
        return Err(Error::InvalidInput(format!(
            "{caller}: the product returns {} elements on a space of dimension {}",
            product.len(),
            x.len()
        )));
    }
    Ok(product)
}

/// The tridiagonal matrix `T_k` of a Lanczos recursion with the norm of
/// the start vector: its diagonal, its off-diagonal and its
/// eigendecomposition, taken once. Both tridiagonalizations hold it.
struct TridiagonalData {
    /// The diagonal of `T_k`.
    alphas: Vec<f64>,

    /// The off-diagonal of `T_k`: `betas[j]` couples the vectors `j` and
    /// `j + 1`. The last one is the coupling that left the basis; it is
    /// zero when the recursion ended by a breakdown, the basis spanning
    /// an invariant subspace, and for a `Tridiagonal` also when the
    /// `m`-th vector is reached, the measured coupling being its
    /// `terminal`.
    betas: Vec<f64>,

    /// The norm of the start vector.
    norm: f64,

    /// The eigendecomposition of `T_k`, taken once.
    eigen: OnceLock<Decomposition>,
}

impl TridiagonalData {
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

    /// The eigendecomposition of `T_k`: the eigenvalues ascending and the
    /// normalized eigenvectors by columns, taken once and kept.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    fn eigen(&self) -> Result<(&[f64], &Matrix), Error> {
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
    fn spectral_measure(&self) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let (values, vectors) = self.eigen()?;
        let weights = (0..values.len())
            .map(|i| vectors.get(0, i).abs_sqr() * self.norm * self.norm)
            .collect();
        Ok((values.to_vec(), weights))
    }
}

/// The Lanczos tridiagonalization of a Hermitian operator `H` on the
/// Krylov space of a start vector `b`: the orthonormal basis
/// `q_1, ..., q_k` of that space, `q_1 = b / |b|`, with
/// `H Q_k = Q_k T_k + beta_k q_{k+1} e_k^T`, `T_k` the tridiagonal
/// matrix of the `alphas` and the `betas`. The basis is kept whole and
/// reorthogonalized twice at every step.
pub(crate) struct Krylov {
    /// The vectors of the basis, each of the dimension of the space.
    basis: Vec<Vec<Complex>>,

    /// The matrix `T_k` and the norm of the start vector.
    tridiag: TridiagonalData,

    /// Whether the recursion ended by a breakdown before the `m`-th
    /// vector: the start vector spans an invariant subspace.
    invariant: bool,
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
    pub(crate) fn eigen(&self) -> Result<(&[f64], &Matrix), Error> {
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
        vectors: &Matrix,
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

/// The Lanczos tridiagonalization of a Hermitian operator on the Krylov
/// space of a start vector, without the basis: the three-term recurrence
/// alone, three vectors alive at a time.
///
/// An approximation. The basis is neither kept nor reorthogonalized, so
/// the vectors that `Tridiagonal::expand` regenerates from the `alphas`
/// and the `betas` are orthonormal up to rounding only: when the
/// spectral cluster is dense, the Krylov dimension large or the start
/// vector spans the whole space, the error of the exponentials is far
/// beyond the machine precision. On the diagonal matrix
/// `diag([0, 1e-6, linspace(1, 2, 37), 1e6])` of order 40 at
/// `beta = 1e6`, with a start vector of equal components and `m = 40`,
/// it is about `4e-5`. The nodes of the spectral measure repeat through
/// ghost Ritz values: the nodes and the weights are no longer an exact
/// spectral measure, although the integral of a trace stays accurate in
/// the usual use. The path is for the blocks whose Krylov bases do not
/// fit the budget; the standard error of an estimate over such start
/// vectors covers their spread alone, not this bias.
pub(crate) struct Tridiagonal {
    /// The matrix `T_k` and the norm of the start vector.
    tridiag: TridiagonalData,

    /// Number of steps taken, the vectors of the basis generated.
    steps: usize,

    /// The coupling that leaves the basis after the last vector taken:
    /// the one measured at the `m`-th step, zero when the recursion
    /// ended by a breakdown, the basis spanning an invariant subspace.
    terminal: f64,
}

impl Tridiagonal {
    /// The eigendecomposition of `T_k`: the eigenvalues ascending and the
    /// normalized eigenvectors by columns, taken once and kept.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(super) fn eigen(&self) -> Result<(&[f64], &Matrix), Error> {
        self.tridiag.eigen()
    }

    /// The coupling that leaves the basis after the last vector taken:
    /// the one measured at the `m`-th step, zero when the recursion
    /// ended by a breakdown, the basis spanning an invariant subspace.
    pub(super) fn terminal(&self) -> f64 {
        self.terminal
    }

    /// The spectral measure of the start vector: the eigenvalues of
    /// `T_k` with the weights `|b|^2 |<e_1, v_i>|^2`, `v_i` the
    /// normalized eigenvectors, whose sum is `|b|^2`.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(crate) fn spectral_measure(&self) -> Result<(Vec<f64>, Vec<f64>), Error> {
        self.tridiag.spectral_measure()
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
        let (values, vectors) = self.eigen()?;
        // `|b| f(T_k) e_1` in the coordinates of the eigenvectors, for
        // every inverse temperature
        let coordinates: Vec<Vec<Complex>> = betas
            .iter()
            .map(|&beta| {
                let mut coordinates = vec![Complex::ZERO; self.tridiag.alphas.len()];
                for (i, &theta) in values.iter().enumerate() {
                    let weight = Complex::from((-beta * (theta - shift)).exp())
                        * vectors.get(0, i)
                        * Complex::from(self.tridiag.norm);
                    for (j, coordinate) in coordinates.iter_mut().enumerate() {
                        *coordinate += weight * vectors.get(j, i);
                    }
                }
                coordinates
            })
            .collect();
        self.expand(dim, matvec, start, &coordinates)
    }

    /// The vectors `sum_j coordinates[k][j] q_j` for every
    /// `coordinates[k]`, in their order: the second pass of the basis
    /// without storage, which regenerates the vectors `q_1, ..., q_k` of
    /// the basis one by one with the very recurrence of the first pass,
    /// from the normalized `start` and the `alphas` and the `betas`, and
    /// accumulates the coordinates on them. The coordinates carry the
    /// norm of the start vector themselves; nothing is multiplied here.
    ///
    /// The product must be the one of the first pass, the same vector in
    /// giving the same vector out.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a start vector of another
    /// length than the space, a list of coordinates that is not as long
    /// as the basis and when `matvec` returns a vector of another
    /// length, and the errors of `matvec`.
    pub(super) fn expand(
        &self,
        dim: usize,
        matvec: &Product,
        start: &[Complex],
        coordinates: &[Vec<Complex>],
    ) -> Result<Vec<Vec<Complex>>, Error> {
        if start.len() != dim {
            return Err(Error::InvalidInput(format!(
                "Tridiagonal::expand: the start vector has {} elements on a space of dimension {dim}",
                start.len()
            )));
        }
        if coordinates
            .iter()
            .any(|vector| vector.len() != self.tridiag.alphas.len())
        {
            return Err(Error::InvalidInput(format!(
                "Tridiagonal::expand: one coordinate per vector of the basis, {} vectors",
                self.tridiag.alphas.len()
            )));
        }
        let mut out = vec![vec![Complex::ZERO; dim]; coordinates.len()];
        // the second pass: `q_1 = b / |b|`, then the recurrence of the
        // first pass with its coefficients, its order of subtraction and
        // its number of steps
        let mut v: Vec<Complex> = start
            .iter()
            .map(|z| z.scale(self.tridiag.norm.recip()))
            .collect();
        let mut previous: Option<Vec<Complex>> = None;
        for j in 0..self.steps {
            let beta = self.tridiag.betas[j];
            // the vector `j` of the regenerated basis carries the
            // coordinate `j` of every output
            for (o, coordinates) in out.iter_mut().zip(coordinates) {
                for (x, &y) in o.iter_mut().zip(&v) {
                    *x += coordinates[j] * y;
                }
            }
            if beta == 0.0 {
                // the last vector: an invariant subspace or the `m`-th one
                break;
            }
            let mut w = image(matvec, &v, "Tridiagonal::expand")?;
            residual(
                &mut w,
                &v,
                self.tridiag.alphas[j],
                previous.as_deref(),
                j.checked_sub(1).map(|k| self.tridiag.betas[k]),
            );
            for x in w.iter_mut() {
                *x = x.scale(beta.recip());
            }
            previous = Some(v);
            v = w;
        }
        Ok(out)
    }
}

/// The Lanczos tridiagonalization of the Hermitian operator given by its
/// product `matvec(x) = H x` on the Krylov space of the `start` vector
/// `b`: at most `m` vectors, the dimension of the space at most. The
/// recursion ends with `invariant` set when the basis spans an invariant
/// subspace before the `m`-th vector. The Krylov space is that of the
/// start vector alone; `tridiagonalize_deflated` keeps it orthogonal to
/// given vectors.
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
    tridiagonalize_deflated(dim, matvec, start, m, &[])
}

/// The Lanczos tridiagonalization of the Hermitian operator given by its
/// product `matvec(x) = H x` on the Krylov space of the `start` vector
/// `b`, kept orthogonal to the deflating vectors `deflate`, which must
/// be orthonormal: the operator is `P H P`, `P` projecting onto their
/// complement. The start vector is projected onto the complement and
/// normalized, and every new vector is reorthogonalized twice against
/// the basis and twice against the deflating vectors. At most `m`
/// vectors, the dimension of the space at most; the recursion ends with
/// `invariant` set when the basis spans an invariant subspace before the
/// `m`-th vector. Without deflating vectors the result is that of
/// `tridiagonalize`, bit for bit.
///
/// # Errors
/// Returns `Error::InvalidInput` for what `tridiagonalize` refuses, for
/// a deflating vector of another length than the space and for a start
/// vector lying in the span of the deflating vectors, its norm off them
/// below `1e-8` of its norm; the errors of `matvec` are passed on
/// unchanged.
pub(crate) fn tridiagonalize_deflated(
    dim: usize,
    matvec: &Product,
    start: &[Complex],
    m: usize,
    deflate: &[Vec<Complex>],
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
    if start.iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidInput(
            "tridiagonalize: the start vector must be finite and non-zero".to_owned(),
        ));
    }
    for vector in deflate {
        if vector.len() != dim {
            return Err(Error::InvalidInput(format!(
                "tridiagonalize_deflated: a deflating vector has {} elements on a space of dimension {dim}",
                vector.len()
            )));
        }
    }
    // the start vector on the complement of the deflating vectors
    let mut first: Vec<Complex> = start.to_vec();
    let whole = norm(start);
    project(&mut first, deflate);
    project(&mut first, deflate);
    let norm_start = norm(&first);
    if norm_start == 0.0 || (!deflate.is_empty() && norm_start <= DEFLATED * whole) {
        return Err(Error::InvalidInput(
            "tridiagonalize: the start vector must be finite and non-zero".to_owned(),
        ));
    }
    let m = m.min(dim);
    for x in first.iter_mut() {
        *x = x.scale(norm_start.recip());
    }
    let mut v = first;
    let mut basis: Vec<Vec<Complex>> = Vec::with_capacity(m);
    let mut alphas: Vec<f64> = Vec::with_capacity(m);
    let mut betas: Vec<f64> = Vec::new();
    let mut previous: Option<Vec<Complex>> = None;
    let mut invariant = false;
    while basis.len() < m {
        basis.push(v.clone());
        let mut w = image(matvec, &v, "tridiagonalize")?;
        let alpha = inner(&v, &w).re;
        residual(
            &mut w,
            &v,
            alpha,
            previous.as_deref(),
            betas.last().copied(),
        );
        // the basis is kept whole: the new direction is orthogonal to
        // every vector of it and to the deflating vectors, twice
        project(&mut w, &basis);
        project(&mut w, &basis);
        project(&mut w, deflate);
        project(&mut w, deflate);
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
        tridiag: TridiagonalData {
            alphas,
            betas,
            norm: norm_start,
            eigen: OnceLock::new(),
        },
        invariant,
    })
}

/// The residual of the three-term recurrence, in place: `H v` loses
/// `alpha v`, then `beta` times the vector of the step before, when
/// there is one.
fn residual(
    w: &mut [Complex],
    v: &[Complex],
    alpha: f64,
    previous: Option<&[Complex]>,
    beta: Option<f64>,
) {
    for (x, &y) in w.iter_mut().zip(v) {
        *x -= y.scale(alpha);
    }
    if let Some((previous, beta)) = previous.zip(beta) {
        for (x, &y) in w.iter_mut().zip(previous) {
            *x -= y.scale(beta);
        }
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
    let mut terminal = 0.0;
    while steps < m {
        let mut w = image(matvec, &v, "tridiagonalize_free")?;
        let alpha = inner(&v, &w).re;
        residual(
            &mut w,
            &v,
            alpha,
            previous.as_deref(),
            betas.last().copied(),
        );
        let beta = norm(&w);
        alphas.push(alpha);
        steps += 1;
        if beta <= BREAKDOWN * scale(alpha, betas.last()) {
            // an invariant subspace
            betas.push(0.0);
            break;
        }
        if steps == m {
            // the coupling that leaves the basis is kept apart and
            // dropped from the `betas`
            terminal = beta;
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
        tridiag: TridiagonalData {
            alphas,
            betas,
            norm: norm_start,
            eigen: OnceLock::new(),
        },
        steps,
        terminal,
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
            assert_eq!(krylov.tridiag.alphas.len(), n);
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
        assert_eq!(krylov.tridiag.alphas.len(), 1);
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
        assert_eq!(krylov.tridiag.alphas.len(), 3);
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
                    *x -= y.scale(krylov.tridiag.alphas[j]);
                }
                if j > 0 {
                    for (x, &y) in hq.iter_mut().zip(&basis[j - 1]) {
                        *x -= y.scale(krylov.tridiag.betas[j - 1]);
                    }
                }
                if j + 1 < basis.len() {
                    for (x, &y) in hq.iter_mut().zip(&basis[j + 1]) {
                        *x -= y.scale(krylov.tridiag.betas[j]);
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
        assert_eq!(krylov.tridiag.alphas.len(), 1);
        assert!(krylov.invariant());
        assert!((krylov.tridiag.alphas[0] - 1.0).abs() < 1e-15);

        // `sigma_x`: two vectors, `m` cut to the dimension, the
        // tridiagonal matrix `[[0.8, 0.6], [0.6, -0.8]]`
        let flip = Matrix::from_real(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        let matvec = product(&flip);
        let krylov = tridiagonalize(2, &matvec, &b, 9).expect("tridiagonalize");
        assert_eq!(krylov.tridiag.alphas.len(), 2);
        assert!(!krylov.invariant());
        for (x, y) in krylov.tridiag.alphas.iter().zip([0.8, -0.8]) {
            assert!((x - y).abs() < 1e-15);
        }
        assert!((krylov.tridiag.betas[0] - 0.6).abs() < 1e-15);
        assert_eq!(krylov.tridiag.betas[1], 0.0);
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
        assert_eq!(
            (
                free.steps,
                free.tridiag.alphas.len(),
                free.tridiag.betas.len()
            ),
            (1, 1, 1)
        );
        assert_eq!(free.tridiag.betas[0], 0.0);
        // `sigma_x`: `m` cut to the dimension, the coefficients of the
        // stored path
        let flip = Matrix::from_real(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        let matvec = product(&flip);
        let free = tridiagonalize_free(2, &matvec, &b, 9).expect("free");
        let stored = tridiagonalize(2, &matvec, &b, 9).expect("stored");
        assert_eq!(free.steps, 2);
        // the stored path projects its vectors before it normalizes them:
        // the coefficients agree to rounding only
        for (x, y) in free.tridiag.alphas.iter().zip(&stored.tridiag.alphas) {
            assert!((x - y).abs() <= 1e-14, "{x} against {y}");
        }
        for (x, y) in free.tridiag.betas.iter().zip(&stored.tridiag.betas) {
            assert!((x - y).abs() <= 1e-14, "{x} against {y}");
        }
    }

    /// The bits of the real and the imaginary parts of the values.
    fn bits(values: &[Complex]) -> Vec<u64> {
        values
            .iter()
            .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
            .collect()
    }

    /// The bits of the values.
    fn bits_of(values: &[f64]) -> Vec<u64> {
        values.iter().map(|x| x.to_bits()).collect()
    }

    /// A 64-bit fingerprint of the bits: FNV-1a over their bytes, the
    /// least significant one first.
    fn fingerprint(bits: &[u64]) -> u64 {
        bits.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
            (0..8).fold(hash, |hash, k| {
                (hash ^ ((value >> (8 * k)) & 0xff)).wrapping_mul(0x0100_0000_01b3)
            })
        })
    }

    /// The numbers are those taken before `eigen`, `expand` and
    /// `tridiagonalize_deflated` were introduced, bit for bit: the
    /// fingerprints of the bits on three fixed inputs, the first values
    /// written out. The dumps are in the evidence of the step.
    #[test]
    fn the_accessors_left_the_numbers_unchanged() {
        let mut rng = Rng(2026_1203);
        let a = hermitian(12, false, &mut rng);
        let b = start(12, &mut rng);
        let k = tridiagonalize(12, &product(&a), &b, 12).expect("tridiagonalize");
        let out = k.exp_minus(&[0.3, 2.0], 0.5).expect("exp");
        assert_eq!(
            bits(&out[0])[..4],
            [
                0xbfd13e6cfaf5b436,
                0x3fd7e5a552c831ae,
                0xbfde8b80bf24d3a0,
                0x3fe48410de34968b
            ]
        );
        assert_eq!(fingerprint(&bits(&out[0])), 0xf1f00a8654bd928c);
        assert_eq!(fingerprint(&bits(&out[1])), 0xdaf495c08e2e5f3f);

        let mut rng = Rng(77);
        let a = hermitian(20, true, &mut rng);
        let b = start(20, &mut rng);
        let k = tridiagonalize(20, &product(&a), &b, 9).expect("tridiagonalize");
        let zs = [Complex::new(1.3, 0.4), Complex::new(-0.7, 0.05)];
        let out = k.resolvents(&zs).expect("resolvents");
        assert_eq!(fingerprint(&bits(&out[0])), 0xeb6a42c253a75d8b);
        assert_eq!(fingerprint(&bits(&out[1])), 0xc95fe36ffc541138);
        assert_eq!(fingerprint(&bits_of(&k.tridiag.alphas)), 0xf7659c183f108ac0);
        assert_eq!(fingerprint(&bits_of(&k.tridiag.betas)), 0x1145ada216dc1427);
        assert_eq!(k.tridiag.norm.to_bits(), 0x3ffc8585c291c8b8);
        let expected = [
            0xf50906a3ac6a03c1,
            0x66334f51fab4fef5,
            0x621fdf3cf38a0f06,
            0x2bae04b70f9f89b2,
            0xe806e74e19778c4d,
            0xed2ee69d2ae701ac,
            0x91d5ea33baadf63e,
            0x3446e6e1124003d9,
            0xcfc912c7344033ed,
        ];
        for (q, &hash) in k.basis.iter().zip(&expected) {
            assert_eq!(fingerprint(&bits(q)), hash);
        }

        let mut rng = Rng(5);
        let a = hermitian(16, false, &mut rng);
        let b = start(16, &mut rng);
        let matvec = product(&a);
        let free = tridiagonalize_free(16, &matvec, &b, 10).expect("free");
        let betas = [0.7, 1.3, 4.0];
        let out = free.exp_minus(16, &matvec, &b, &betas, -0.2).expect("exp");
        let expected = [0xb120d2bc4ffd390d, 0x971355f9d4af94b2, 0xca16a49b495d4927];
        for (v, &hash) in out.iter().zip(&expected) {
            assert_eq!(fingerprint(&bits(v)), hash);
        }
        assert_eq!(
            fingerprint(&bits_of(&free.tridiag.alphas)),
            0x0084177bcec7c081
        );
        assert_eq!(
            fingerprint(&bits_of(&free.tridiag.betas)),
            0x9efbd3f2c6ad82c5
        );
        assert_eq!(free.steps, 10);

        // `expand` alone, on the coordinates of `eigen`, is `exp_minus`
        let (values, vectors) = free.eigen().expect("eigen");
        let coordinates: Vec<Vec<Complex>> = betas
            .iter()
            .map(|&beta| {
                let mut coordinates = vec![Complex::ZERO; free.tridiag.alphas.len()];
                for (i, &theta) in values.iter().enumerate() {
                    let weight = Complex::from((-beta * (theta + 0.2)).exp())
                        * vectors.get(0, i)
                        * Complex::from(free.tridiag.norm);
                    for (j, coordinate) in coordinates.iter_mut().enumerate() {
                        *coordinate += weight * vectors.get(j, i);
                    }
                }
                coordinates
            })
            .collect();
        let expanded = free.expand(16, &matvec, &b, &coordinates).expect("expand");
        for (x, y) in expanded.iter().zip(&out) {
            assert_eq!(bits(x), bits(y));
        }
    }

    /// `eigen` is the eigendecomposition of the tridiagonal matrix of
    /// both paths, taken once.
    #[test]
    fn eigen_is_that_of_the_tridiagonal_matrix_and_is_taken_once() {
        let mut rng = Rng(41);
        let a = hermitian(14, false, &mut rng);
        let b = start(14, &mut rng);
        let matvec = product(&a);
        let stored = tridiagonalize(14, &matvec, &b, 7).expect("stored");
        let free = tridiagonalize_free(14, &matvec, &b, 7).expect("free");
        let (exact, _) = eigh(&stored.tridiag.matrix()).expect("eigh");
        let (exact_free, _) = eigh(&free.tridiag.matrix()).expect("eigh");
        let (values, vectors) = stored.eigen().expect("eigen");
        let (free_values, free_vectors) = free.eigen().expect("eigen");
        assert_eq!(values.len(), 7);
        for ((x, y), z) in values.iter().zip(&exact).zip(&exact_free) {
            assert!((x - y).abs() < 1e-14 && (x - z).abs() < 1e-14, "{x}");
        }
        for (values, vectors, matrix) in [
            (values, vectors, stored.tridiag.matrix()),
            (free_values, free_vectors, free.tridiag.matrix()),
        ] {
            for r in 0..7 {
                for c in 0..7 {
                    // `(V diag(values) V^dag)_rc`
                    let entry: Complex = (0..7)
                        .map(|i| {
                            vectors.get(r, i) * Complex::from(values[i]) * vectors.get(c, i).conj()
                        })
                        .sum();
                    assert!((entry - matrix.get(r, c)).abs() < 1e-13);
                }
            }
        }
        let again = stored.eigen().expect("eigen");
        assert!(std::ptr::eq(values.as_ptr(), again.0.as_ptr()));
        assert!(std::ptr::eq(vectors, again.1));
        let again = free.eigen().expect("eigen");
        assert!(std::ptr::eq(free_values.as_ptr(), again.0.as_ptr()));
        assert!(std::ptr::eq(free_vectors, again.1));
    }

    /// `terminal` is the coupling of the last vector of the basis with
    /// the next one, and zero on an invariant subspace.
    #[test]
    fn the_terminal_coupling_is_the_one_that_leaves_the_basis() {
        let mut rng = Rng(60);
        let n = 60;
        let a = hermitian(n, false, &mut rng);
        let b = start(n, &mut rng);
        let matvec = product(&a);
        let stored = tridiagonalize(n, &matvec, &b, 20).expect("stored");
        let free = tridiagonalize_free(n, &matvec, &b, 20).expect("free");
        assert_eq!((stored.tridiag.alphas.len(), free.steps), (20, 20));
        assert!(free.terminal() > 0.0);
        // `H q_20 - alpha_20 q_20 - beta_19 q_19` from the stored basis
        let last = &stored.basis[19];
        let image = matvec(last).expect("matvec");
        let mut next: Vec<Complex> = image
            .iter()
            .zip(last)
            .map(|(&h, &q)| h - q.scale(stored.tridiag.alphas[19]))
            .collect();
        for (x, &y) in next.iter_mut().zip(&stored.basis[18]) {
            *x -= y.scale(stored.tridiag.betas[18]);
        }
        assert!((norm(&next) - free.terminal()).abs() < 1e-12);
        // it points to the twenty-first vector of the longer basis
        let longer = tridiagonalize(n, &matvec, &b, 21).expect("stored");
        let overlap = inner(&longer.basis[20], &next);
        assert!((overlap.abs() - norm(&next)).abs() < 1e-12);

        // a start vector in an invariant subspace of dimension three: the
        // first three coordinates of a block-diagonal matrix
        let mut a = hermitian(n, false, &mut rng);
        for r in 0..n {
            for c in 0..n {
                if (r < 3) != (c < 3) {
                    a.set(r, c, Complex::ZERO);
                }
            }
        }
        let mut b = vec![Complex::ZERO; n];
        for x in &mut b[..3] {
            *x = Complex::new(rng.next() - 0.5, rng.next() - 0.5);
        }
        let matvec = product(&a);
        let free = tridiagonalize_free(n, &matvec, &b, 40).expect("free");
        assert_eq!((free.steps, free.terminal()), (3, 0.0));
        let stored = tridiagonalize(n, &matvec, &b, 40).expect("stored");
        assert!(stored.invariant());
        assert_eq!(stored.tridiag.alphas.len(), 3);
    }

    /// The deflated basis stays out of the span of the deflating vectors
    /// and its measure loses their weight; without deflating vectors the
    /// numbers are those of `tridiagonalize`, and `expand` on the
    /// deflated path is the plain path on `P H P`.
    #[test]
    fn the_deflated_basis_stays_out_of_the_deflated_states() {
        let mut rng = Rng(23);
        let n = 60;
        let a = hermitian(n, false, &mut rng);
        let b = start(n, &mut rng);
        let matvec = product(&a);
        let (values, vectors) = eigh(&a).expect("eigh");
        let deflate: Vec<Vec<Complex>> = (0..2)
            .map(|i| (0..n).map(|r| vectors.get(r, i)).collect())
            .collect();
        let k = tridiagonalize_deflated(n, &matvec, &b, 20, &deflate).expect("deflated");
        assert!(!k.invariant());
        assert_eq!(k.tridiag.alphas.len(), 20);
        for q in &k.basis {
            for v in &deflate {
                assert!(inner(q, v).abs() < 1e-13);
            }
        }
        // the Ritz values keep away from the two deflated eigenvalues,
        // the weights add up to the norm of the projected start vector
        let width = values[n - 1] - values[0];
        let (ritz, weights) = k.spectral_measure().expect("measure");
        assert!(
            ritz.iter()
                .all(|theta| (theta - values[0]).abs() > 1e-6 * width
                    && (theta - values[1]).abs() > 1e-6 * width)
        );
        let removed = |v: &Vec<Complex>| inner(v, &b).abs_sqr();
        let kept = norm(&b).powi(2) - removed(&deflate[0]) - removed(&deflate[1]);
        assert!((weights.iter().sum::<f64>() - kept).abs() < 1e-12);

        // without deflating vectors: `tridiagonalize` bit for bit
        let plain = tridiagonalize(n, &matvec, &b, 20).expect("plain");
        let empty = tridiagonalize_deflated(n, &matvec, &b, 20, &[]).expect("empty");
        assert_eq!(plain.tridiag.alphas, empty.tridiag.alphas);
        assert_eq!(plain.tridiag.betas, empty.tridiag.betas);
        assert_eq!(plain.tridiag.norm.to_bits(), empty.tridiag.norm.to_bits());
        for (x, y) in plain.basis.iter().zip(&empty.basis) {
            assert_eq!(bits(x), bits(y));
        }

        // `P H P` and `P b` written out
        let project_columns = |m: &Matrix| -> Matrix {
            let mut out = Matrix::zeros_shape(n, n);
            for c in 0..n {
                let mut column: Vec<Complex> = (0..n).map(|r| m.get(r, c)).collect();
                for v in &deflate {
                    let overlap = inner(v, &column);
                    for (x, &y) in column.iter_mut().zip(v) {
                        *x -= y * overlap;
                    }
                }
                for (r, &x) in column.iter().enumerate() {
                    out.set(r, c, x);
                }
            }
            out
        };
        let projected = project_columns(&project_columns(&a).adjoint());
        let mut start = b.clone();
        for v in &deflate {
            let overlap = inner(v, &b);
            for (x, &y) in start.iter_mut().zip(v) {
                *x -= y * overlap;
            }
        }
        let betas = [0.5, 3.0];
        let (theta, vecs) = k.eigen().expect("eigen");
        let coordinates: Vec<Vec<Complex>> = betas
            .iter()
            .map(|&beta| {
                let mut coordinates = vec![Complex::ZERO; k.tridiag.alphas.len()];
                for (i, &value) in theta.iter().enumerate() {
                    let weight = Complex::from((-beta * value).exp())
                        * vecs.get(0, i)
                        * Complex::from(k.tridiag.norm);
                    for (j, coordinate) in coordinates.iter_mut().enumerate() {
                        *coordinate += weight * vecs.get(j, i);
                    }
                }
                coordinates
            })
            .collect();
        let found = k.expand(&coordinates).expect("expand");
        let product = product(&projected);
        let reference = tridiagonalize(n, &product, &start, 20)
            .expect("plain")
            .exp_minus(&betas, 0.0)
            .expect("exp");
        for (x, y) in found.iter().zip(&reference) {
            assert!(gap(x, y) < 1e-12);
        }
        // the free path on the same operator
        let free = tridiagonalize_free(n, &product, &start, 20).expect("free");
        let found = free
            .exp_minus(n, &product, &start, &betas, 0.0)
            .expect("exp");
        for (x, y) in found.iter().zip(&reference) {
            assert!(gap(x, y) < 1e-10);
        }
    }

    /// `expand` refuses coordinates of another length than the basis and
    /// a start vector of another length than the space;
    /// `tridiagonalize_deflated` refuses a deflating vector of another
    /// length than the space and a start vector in the span of the
    /// deflating vectors, and what `tridiagonalize` refuses.
    #[test]
    fn the_second_pass_and_the_deflation_refuse_what_they_cannot_use() {
        let mut rng = Rng(8);
        let a = hermitian(6, false, &mut rng);
        let b = start(6, &mut rng);
        let matvec = product(&a);
        let stored = tridiagonalize(6, &matvec, &b, 4).expect("stored");
        let free = tridiagonalize_free(6, &matvec, &b, 4).expect("free");
        let short = vec![Complex::ZERO; 3];
        let good = vec![Complex::ZERO; 4];
        assert!(matches!(
            stored.expand(std::slice::from_ref(&short)),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            free.expand(6, &matvec, &b, std::slice::from_ref(&short)),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            free.expand(5, &matvec, &b, std::slice::from_ref(&good)),
            Err(Error::InvalidInput(_))
        ));
        let failing = |_x: &[Complex]| -> Result<Vec<Complex>, Error> { Ok(Vec::new()) };
        assert!(matches!(
            free.expand(6, &failing, &b, std::slice::from_ref(&good)),
            Err(Error::InvalidInput(_))
        ));
        assert!(
            free.expand(6, &matvec, &b, std::slice::from_ref(&good))
                .expect("expand")
                .len()
                == 1
        );

        let (_, vectors) = eigh(&a).expect("eigh");
        let low: Vec<Complex> = (0..6).map(|r| vectors.get(r, 0)).collect();
        assert!(matches!(
            tridiagonalize_deflated(6, &matvec, &b, 4, &[vec![Complex::ONE; 5]]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            tridiagonalize_deflated(6, &matvec, &low, 4, std::slice::from_ref(&low)),
            Err(Error::InvalidInput(_))
        ));
        for found in [
            tridiagonalize_deflated(0, &matvec, &[], 1, &[]),
            tridiagonalize_deflated(6, &matvec, &b, 0, &[]),
            tridiagonalize_deflated(6, &matvec, &low[..5], 1, &[]),
            tridiagonalize_deflated(6, &matvec, &[Complex::ZERO; 6], 1, &[]),
            tridiagonalize_deflated(6, &failing, &b, 4, &[]),
        ] {
            assert!(matches!(found, Err(Error::InvalidInput(_))));
        }
        // an eigenstate is a start vector on a one-dimensional space
        // once its own direction is deflated: refused as zero
        let kept = tridiagonalize_deflated(6, &matvec, &b, 4, std::slice::from_ref(&low))
            .expect("deflated");
        assert_eq!(kept.tridiag.alphas.len(), 4);
        assert!(inner(&kept.basis[0], &low).abs() < 1e-14);
    }
}
