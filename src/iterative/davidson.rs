//
// Project : RustED (风荷)
// File    : src/iterative/davidson.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : block Davidson eigensolver for the lowest eigenpairs of a
//           large Hermitian operator given through its product and its
//           diagonal
//

use std::f64;
use std::mem::size_of;

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;
use crate::iterative::{Lanczos, LanczosOpts, Product, Rng};

use crate::capacity::{DENSE_BUDGET, EIGH_COPIES};
use crate::iterative::{MIN_KRYLOV, SEED};

use crate::capacity::{dense, ensure};
use crate::dense::eigh;
use crate::iterative::{
    complement, inner, norm, normalize, note_pass, note_start, project, random_unit, retained,
    validate,
};

/// Smallest magnitude of a denominator `D - theta` of a Jacobi
/// correction, this fraction of the range of the diagonal.
const FLOOR: f64 = 1e-4;

/// A candidate vector whose norm falls below this fraction of the one it
/// had before its orthogonalization is dropped.
const COLLAPSE: f64 = 1e-8;

/// The capacity of one pass of the Davidson search: at most `m` vectors
/// in its subspace, `kept` of them kept at a restart; `pressed` when the
/// budget holds the subspace below the size asked for, the one case a
/// restart happens in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Capacity {
    /// Largest number of vectors of the subspace.
    m: usize,

    /// Ritz vectors kept at a restart.
    kept: usize,

    /// Whether the budget holds the subspace down.
    pressed: bool,
}

/// What a pass of the search did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    /// Products `A v` of the vectors added to the subspace.
    products: usize,

    /// Restarts.
    restarts: usize,
}

/// The result of a pass with its count.
struct Found {
    /// The eigenpairs of the pass.
    found: Lanczos,

    /// The products and the restarts of the pass.
    tally: Tally,
}

/// The Davidson search of one call: the space, the operator with its
/// diagonal, the options and the deflation, shared by its passes.
#[derive(Clone, Copy)]
struct Search<'a> {
    /// Dimension of the space.
    dim: usize,

    /// The operator.
    matvec: &'a Product<'a>,

    /// The diagonal of the operator.
    diagonal: &'a [f64],

    /// The options.
    opts: &'a LanczosOpts,

    /// The deflation, an invariant subspace left out.
    deflate: &'a [Vec<Complex>],
}

impl Search<'_> {
    /// Run the pass: the subspace grows by corrections until the wanted
    /// pairs are accepted, reaches the size asked for, or the restarts
    /// are exhausted.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `matvec` returns a vector of
    /// another length and for a start vector in the deflated subspace,
    /// `Error::CapacityExceeded` when the small dense problem of the
    /// subspace exceeds the dense budget, `Error::NotConverged` when the
    /// pairs are not accepted in time or a number that is not finite
    /// appears, and the errors of `matvec` and of `eigh`.
    fn run(
        &self,
        capacity: Capacity,
        start: Option<Vec<Complex>>,
        rng: &mut Rng,
        tally: &mut Tally,
    ) -> Result<Lanczos, Error> {
        let Search {
            dim,
            opts,
            deflate,
            diagonal,
            ..
        } = *self;
        let Capacity { m, kept, pressed } = capacity;
        let effective = dim - deflate.len();
        let block = opts.block.min(opts.n_eigen).min(m);
        // the range of the diagonal gives the floor of the denominators
        if diagonal.iter().any(|d| !d.is_finite()) {
            return Err(stuck(tally));
        }
        let highest = diagonal.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lowest = diagonal.iter().copied().fold(f64::INFINITY, f64::min);
        let range = highest - lowest;
        let floor = FLOOR * range;
        let mut subspace = self.initial(block, start, rng, tally)?;
        // the chain of Krylov vectors: the position of its last vector in
        // the subspace, `None` once it collapsed, and how many vectors it
        // counts; the products at the start of the last chain a fresh
        // vector opened, the depth of the search is counted from there
        let mut chain = Some(0);
        let mut chain_len = 1usize;
        let mut fresh = 0usize;
        let mut renew = false;
        loop {
            let k = subspace.len();
            ensure(dense(k, k, EIGH_COPIES + 1), DENSE_BUDGET)?;
            let (thetas, y) = eigh(&subspace.projection())?;
            let want = k.min(opts.n_eigen);
            // the wanted pairs with their exact residuals, one formed
            // and dropped at a time; the residual vectors of the lowest
            // `block` pairs stay for their corrections
            let mut residuals = Vec::with_capacity(want);
            let mut converged = Vec::with_capacity(want);
            let mut corrections = Vec::with_capacity(block);
            for (i, &theta) in thetas.iter().enumerate().take(want) {
                let (v, image) = subspace.combinations(&y, i);
                let residual = residual_of(&v, &image, theta);
                if !residual.is_finite() {
                    return Err(stuck(tally));
                }
                residuals.push(residual);
                converged.push(residual <= opts.tol);
                if i < block {
                    corrections.push(difference(&image, &v, theta));
                }
            }
            let worst = residuals.iter().copied().fold(0.0, f64::max);
            let accepted = want == opts.n_eigen
                && converged.iter().all(|&c| c)
                && (tally.products - fresh >= MIN_KRYLOV || k >= effective);
            if accepted {
                // the images and the corrections go first, then the
                // eigenvectors are formed from the vectors alone
                subspace.images = Vec::new();
                drop(corrections);
                let eigenvectors = (0..want).map(|i| subspace.combination(&y, i)).collect();
                return Ok(Lanczos::new(
                    thetas[..want].to_vec(),
                    eigenvectors,
                    residuals,
                    tally.products,
                ));
            }
            // the subspace spans the complement, or is as large as asked
            // for: no vector can be added
            if k >= effective || (k == m && !pressed) {
                return Err(Error::NotConverged {
                    iterations: tally.products,
                    residual: worst,
                });
            }
            if k == m {
                // the subspace is full and the budget holds it down: the
                // lowest Ritz vectors are kept, and the chain of Krylov
                // vectors starts again from the lowest of them
                if tally.restarts == opts.max_restarts {
                    return Err(Error::NotConverged {
                        iterations: tally.products,
                        residual: worst,
                    });
                }
                subspace.restart(&y, kept);
                tally.restarts += 1;
                chain = Some(0);
                chain_len = 1;
                // the residual vector of a kept pair is its image less
                // its Ritz value times the pair
                corrections = (0..block)
                    .map(|j| difference(&subspace.images[j], &subspace.vectors[j], thetas[j]))
                    .collect();
            }
            // the vectors of the round, at most a block of them within the
            // room left: a Krylov direction first
            let room = block.min(m - subspace.len());
            let mut added: Vec<Vec<Complex>> = Vec::with_capacity(room);
            if let Some(index) = chain
                && chain_len < MIN_KRYLOV
            {
                let direction = subspace.images[index].clone();
                match orthogonalized(direction, deflate, subspace.basis(), &added) {
                    Some(v) => {
                        chain = Some(subspace.len() + added.len());
                        chain_len += 1;
                        added.push(v);
                    }
                    None => {
                        // the Krylov space of a chain that grew is
                        // complete: an exact eigenvector of a higher level
                        // may sit in it, so a fresh vector opens the next
                        // chain and the depth is counted from there
                        renew = chain_len > 1;
                        chain = None;
                    }
                }
            }
            if renew && chain.is_none() {
                renew = false;
                if let Some(v) = self.fresh(deflate, subspace.basis(), &added, rng) {
                    chain = Some(subspace.len() + added.len());
                    chain_len = 1;
                    fresh = tally.products;
                    added.push(v);
                }
            }
            // the corrections of the pairs that are not converged, the
            // lowest first, within the room left
            for (j, r) in corrections.iter().enumerate().take(room) {
                if added.len() == room {
                    break;
                }
                if converged[j] {
                    continue;
                }
                let t = jacobi(r, diagonal, thetas[j], floor, range);
                if t.iter().any(|z| !z.is_finite()) {
                    return Err(stuck(tally));
                }
                if let Some(v) = orthogonalized(t, deflate, subspace.basis(), &added) {
                    added.push(v);
                }
            }
            // every pair converged and the depth rule unmet, or too few
            // valid corrections: pseudo-random orthogonal vectors, the
            // first of them a chain of Krylov vectors when none is open
            while added.len() < room {
                let Some(v) = self.fresh(deflate, subspace.basis(), &added, rng) else {
                    break;
                };
                if chain.is_none() {
                    chain = Some(subspace.len() + added.len());
                    chain_len = 1;
                }
                added.push(v);
            }
            if added.is_empty() {
                return Err(Error::NotConverged {
                    iterations: tally.products,
                    residual: worst,
                });
            }
            for v in added {
                let image = self.product(&v, tally)?;
                subspace.push(v, image);
            }
        }
    }

    /// The initial block of the subspace, `block` vectors at most: the
    /// start vector first when one is given, then pseudo-random vectors,
    /// each orthogonal to the deflation and to the ones before.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a start vector that lies in the
    /// deflated subspace or when `matvec` returns a vector of another
    /// length, and `Error::NotConverged` when no random vector is left.
    fn initial(
        &self,
        block: usize,
        start: Option<Vec<Complex>>,
        rng: &mut Rng,
        tally: &mut Tally,
    ) -> Result<Subspace, Error> {
        let mut subspace = Subspace::new();
        for index in 0..block {
            let vector = match start.as_ref() {
                Some(start) if index == 0 => {
                    let mut v = start.clone();
                    normalize(&mut v);
                    orthogonalized(v, self.deflate, &[], &[]).ok_or_else(|| {
                        Error::InvalidInput(
                            "lanczos: the start vector lies in the deflated subspace".to_owned(),
                        )
                    })?
                }
                _ => self
                    .fresh(self.deflate, subspace.basis(), &[], rng)
                    .ok_or_else(|| stuck(tally))?,
            };
            let image = self.product(&vector, tally)?;
            subspace.push(vector, image);
        }
        Ok(subspace)
    }

    /// The product of the operator with `v`, its length checked and
    /// counted.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a product of another length than
    /// the space, and the errors of the operator.
    fn product(&self, v: &[Complex], tally: &mut Tally) -> Result<Vec<Complex>, Error> {
        let image = (self.matvec)(v)?;
        if image.len() != self.dim {
            return Err(Error::InvalidInput(format!(
                "davidson: the product returns {} elements on a space of dimension {}",
                image.len(),
                self.dim
            )));
        }
        tally.products += 1;
        Ok(image)
    }

    /// A pseudo-random vector of the unit norm, orthogonal to the
    /// `deflate`, the `basis` and the `others`; `None` when eight
    /// attempts all collapse.
    fn fresh(
        &self,
        deflate: &[Vec<Complex>],
        basis: &[Vec<Complex>],
        others: &[Vec<Complex>],
        rng: &mut Rng,
    ) -> Option<Vec<Complex>> {
        (0..8).find_map(|_| orthogonalized(random_unit(self.dim, rng), deflate, basis, others))
    }
}

/// The vectors `V` of the subspace of the Davidson method with their
/// images `A V` by the operator and the projection `V^dag A V`, a row and
/// a column of it added as a vector comes.
struct Subspace {
    /// The vectors, orthonormal and orthogonal to the deflation.
    vectors: Vec<Vec<Complex>>,

    /// Their images by the operator.
    images: Vec<Vec<Complex>>,

    /// The projection of the operator on the subspace, with room for
    /// more vectors than it holds: the leading square of its length is
    /// the one in use.
    projection: Matrix,
}

impl Subspace {
    /// The empty subspace.
    fn new() -> Subspace {
        Subspace {
            vectors: Vec::new(),
            images: Vec::new(),
            projection: Matrix::zeros(4),
        }
    }

    /// Number of vectors of the subspace.
    fn len(&self) -> usize {
        self.vectors.len()
    }

    /// The vectors, a basis for the orthogonalizations.
    fn basis(&self) -> &[Vec<Complex>] {
        &self.vectors
    }

    /// Add the orthonormal `vector` with its `image`, with its row and
    /// its column of the projection.
    fn push(&mut self, vector: Vec<Complex>, image: Vec<Complex>) {
        let j = self.vectors.len();
        if j == self.projection.nrows() {
            let mut larger = Matrix::zeros(2 * j);
            for r in 0..j {
                for c in 0..j {
                    larger.set(r, c, self.projection.get(r, c));
                }
            }
            self.projection = larger;
        }
        for c in 0..j {
            let entry = inner(&vector, &self.images[c]);
            self.projection.set(j, c, entry);
            self.projection.set(c, j, entry.conj());
        }
        self.projection.set(j, j, inner(&vector, &image));
        self.vectors.push(vector);
        self.images.push(image);
    }

    /// The projection `V^dag A V` on the vectors of the subspace.
    fn projection(&self) -> Matrix {
        let k = self.len();
        let mut t = Matrix::zeros(k);
        for r in 0..k {
            for c in 0..k {
                t.set(r, c, self.projection.get(r, c));
            }
        }
        t
    }

    /// The Ritz vector `V y` of the column `i` of the eigenvectors `y`
    /// of the projection.
    fn combination(&self, y: &Matrix, i: usize) -> Vec<Complex> {
        let mut v = vec![Complex::ZERO; self.vectors[0].len()];
        for (j, basis) in self.vectors.iter().enumerate() {
            let c = y.get(j, i);
            for (x, &b) in v.iter_mut().zip(basis) {
                *x += c * b;
            }
        }
        v
    }

    /// The Ritz vector of the column `i` with its image `(A V) y`.
    fn combinations(&self, y: &Matrix, i: usize) -> (Vec<Complex>, Vec<Complex>) {
        let mut v = vec![Complex::ZERO; self.vectors[0].len()];
        let mut image = vec![Complex::ZERO; self.vectors[0].len()];
        for (j, (basis, av)) in self.vectors.iter().zip(&self.images).enumerate() {
            let c = y.get(j, i);
            for (x, &b) in v.iter_mut().zip(basis) {
                *x += c * b;
            }
            for (o, &a) in image.iter_mut().zip(av) {
                *o += c * a;
            }
        }
        (v, image)
    }

    /// Keep the `kept` lowest Ritz vectors, the columns of the
    /// eigenvectors `y` of the projection: every new vector is a
    /// combination of all the old ones, so the new columns of `V` and of
    /// `A V` are formed in temporary slots and moved into the first
    /// positions once all are formed; the projection is formed again.
    fn restart(&mut self, y: &Matrix, kept: usize) {
        let mut vectors = Vec::with_capacity(kept);
        let mut images = Vec::with_capacity(kept);
        for i in 0..kept {
            let (v, image) = self.combinations(y, i);
            vectors.push(v);
            images.push(image);
        }
        for (slot, v) in self.vectors.iter_mut().zip(vectors) {
            *slot = v;
        }
        for (slot, image) in self.images.iter_mut().zip(images) {
            *slot = image;
        }
        self.vectors.truncate(kept);
        self.images.truncate(kept);
        for r in 0..kept {
            for c in 0..kept {
                let entry = inner(&self.vectors[r], &self.images[c]);
                self.projection.set(r, c, entry);
            }
        }
    }
}

/// The `opts.n_eigen` lowest eigenpairs `H v = theta v` of the
/// Hermitian operator `matvec` on a space of dimension `dim`, whose
/// diagonal `D` on the space is `diagonal`, by the block Davidson
/// method: the subspace of orthonormal vectors grows by the Jacobi
/// corrections `r / (D - theta)` of the lowest Ritz pairs whose residual
/// exceeds `opts.tol`, `opts.block` at a time, random orthogonal vectors
/// when the corrections collapse, until the wanted pairs are converged.
/// The first vector of every round is a Krylov vector of the start
/// vector, the image by the operator of the last one orthogonalized,
/// until the subspace holds 20 of them: a subspace that holds that Krylov
/// space represents the lowest pairs as the Lanczos method does, while
/// the Jacobi corrections alone may converge an eigenvector of a higher
/// level exactly and offer it as the lowest Ritz pair. A Ritz residual is
/// the exact one, `(A V) y - theta V y`, and a converged pair is accepted
/// once the search used 20 products or its subspace spans the space.
///
/// The subspace holds at most `opts.max_iter` vectors, each with its
/// image by the operator, when `opts.budget` holds them; otherwise the
/// budget holds it down and the search restarts once it is full: the
/// lowest Ritz vectors are kept and the search goes on, at most
/// `opts.max_restarts` times. A start vector inside an invariant
/// subspace of more dimensions than the subspace holds would stay
/// trapped there through the restarts, so a search that restarted is
/// repeated once from pseudo-random vectors within what `opts.budget`
/// holds beside the result of the first one, and the lower eigenvalues
/// of the two are returned. Guaranteed: every returned pair is
/// orthonormal to the others and has a residual within `opts.tol`, and
/// fewer than `opts.n_eigen` such pairs is `Error::NotConverged`. Not
/// guaranteed: that the pairs are the lowest ones for a start vector
/// built against the internal seed; a start vector that does not depend
/// on the seed gives the lowest pairs. Every option counts as for
/// `lanczos` but `method`, which this entry ignores, and `block`.
///
/// # Errors
/// Returns `Error::InvalidInput` for the unusable options of `lanczos`,
/// for a block of no vector, for a diagonal of another length than the
/// space and when `matvec` returns a vector of another length, the
/// errors of `matvec`, `Error::CapacityExceeded` when `opts.budget`
/// cannot hold the smallest subspace the search needs, and
/// `Error::NotConverged` when the pairs are not accepted before the
/// subspace reaches `opts.max_iter` vectors, before `opts.max_restarts`
/// restarts, or when a number that is not finite appears.
pub fn davidson<F>(
    dim: usize,
    matvec: F,
    diagonal: &[f64],
    opts: &LanczosOpts,
) -> Result<Lanczos, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    davidson_deflated(dim, matvec, diagonal, opts, &[])
}

/// `davidson` in the orthogonal complement of the orthonormal `deflate`,
/// an invariant subspace of the operator: every vector of the subspace
/// is made orthogonal to `deflate`, and the completeness of the space
/// and the restarts count the effective dimension `dim -
/// deflate.len()`. The operator stays the original one and the diagonal
/// its diagonal. The start vectors of the verification search are
/// orthogonal to `deflate` as well.
///
/// # Errors
/// Returns the errors of `davidson`, the effective dimension in place of
/// the dimension, and `Error::InvalidInput` for a vector of `deflate` of
/// the wrong length, a `deflate` that leaves fewer dimensions than
/// eigenpairs wanted and a start vector that lies in the deflated
/// subspace.
pub(crate) fn davidson_deflated<F>(
    dim: usize,
    matvec: F,
    diagonal: &[f64],
    opts: &LanczosOpts,
    deflate: &[Vec<Complex>],
) -> Result<Lanczos, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    validate(dim, opts)?;
    let effective = complement(dim, opts, deflate)?;
    if diagonal.len() != dim {
        return Err(Error::InvalidInput(format!(
            "davidson: the diagonal has {} elements on a space of dimension {dim}",
            diagonal.len()
        )));
    }
    let search = Search {
        dim,
        matvec: &matvec,
        diagonal,
        opts,
        deflate,
    };
    let mut rng = Rng(SEED);
    let capacity = admitted(opts.budget, 0, dim, opts, effective)?;
    let main = pass(&search, capacity, opts.start.clone(), &mut rng)?;
    if main.tally.restarts == 0 {
        return Ok(main.found);
    }
    // the result of the main search stays: the verification search is
    // admitted within what the budget holds beside it
    let held = opts
        .n_eigen
        .saturating_mul(dim)
        .saturating_mul(size_of::<Complex>());
    let capacity = admitted(opts.budget.saturating_sub(held), held, dim, opts, effective)?;
    note_start();
    let verification = match pass(&search, capacity, None, &mut rng) {
        Err(Error::NotConverged {
            iterations,
            residual,
        }) => {
            return Err(Error::NotConverged {
                iterations: iterations + main.tally.products,
                residual,
            });
        }
        other => other?,
    };
    // the lower eigenvalues of the two, those of the main search when
    // the sums are equal
    let sum = |found: &Lanczos| found.eigenvalues().iter().sum::<f64>();
    let found = if sum(&verification.found) < sum(&main.found) {
        verification.found
    } else {
        main.found
    };
    let products = main.tally.products + verification.tally.products;
    let eigenvectors = (0..found.eigenvalues().len())
        .map(|i| found.eigenvector(i).to_vec())
        .collect();
    Ok(Lanczos::new(
        found.eigenvalues().to_vec(),
        eigenvectors,
        found.residuals().to_vec(),
        products,
    ))
}

/// The largest subspace the capacity `cap` holds with its restart,
/// `2 (m + k(m)) + 3 <= cap`, zero when none does: a vector with its
/// image takes two, the restart forms `2 k` beside them, and three more
/// are the working vectors.
fn davidson_capacity(cap: usize, n_eigen: usize) -> usize {
    let mut m = cap.saturating_sub(3) / 2;
    while m > 0 && 2 * (m + retained(m, n_eigen)) + 3 > cap {
        m -= 1;
    }
    m
}

/// The capacity of a pass with the `pass_budget` bytes for the vectors
/// of the `dim` states, `held` bytes of the result of another pass
/// alive: the size asked for when it fits without a restart,
/// `2 m + 3` vectors; otherwise the largest subspace that fits with its
/// restart.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the budget holds a subspace
/// smaller than the smallest one a restarting search needs, `n_eigen`
/// vectors and a block of corrections, the bytes of that one beside the
/// `held` ones against `opts.budget`, before anything is built.
fn admitted(
    pass_budget: usize,
    held: usize,
    dim: usize,
    opts: &LanczosOpts,
    effective: usize,
) -> Result<Capacity, Error> {
    let m_dim = opts.max_iter.min(effective);
    let block = opts.block.min(opts.n_eigen).min(effective);
    let Some(vec_bytes) = dim.checked_mul(size_of::<Complex>()) else {
        return Err(Error::CapacityExceeded {
            requested: usize::MAX,
            limit: opts.budget,
        });
    };
    let cap = pass_budget / vec_bytes;
    let plain = m_dim.checked_mul(2).and_then(|need| need.checked_add(3));
    if plain.is_some_and(|need| need <= cap) {
        return Ok(Capacity {
            m: m_dim,
            kept: retained(m_dim, opts.n_eigen),
            pressed: false,
        });
    }
    let m = davidson_capacity(cap, opts.n_eigen);
    let smallest = opts.n_eigen + block;
    if m < smallest {
        let requested = retained(smallest, opts.n_eigen)
            .checked_add(smallest)
            .and_then(|need| need.checked_mul(2))
            .and_then(|need| need.checked_add(3))
            .and_then(|need| need.checked_mul(vec_bytes))
            .and_then(|need| need.checked_add(held))
            .unwrap_or(usize::MAX);
        return Err(Error::CapacityExceeded {
            requested,
            limit: opts.budget,
        });
    }
    Ok(Capacity {
        m,
        kept: retained(m, opts.n_eigen),
        pressed: true,
    })
}

/// One pass of the search from the `start` vector when one is given,
/// within the `capacity`, counted.
///
/// # Errors
/// Returns the errors of `Search::run`.
fn pass(
    search: &Search<'_>,
    capacity: Capacity,
    start: Option<Vec<Complex>>,
    rng: &mut Rng,
) -> Result<Found, Error> {
    let mut tally = Tally::default();
    let found = search.run(capacity, start, rng, &mut tally);
    note_pass(tally.products, tally.restarts);
    found.map(|found| Found { found, tally })
}

/// `Error::NotConverged` for a number that is not finite: the residual
/// is not one either.
fn stuck(tally: &Tally) -> Error {
    Error::NotConverged {
        iterations: tally.products,
        residual: f64::INFINITY,
    }
}

/// The exact residual `|A v - theta v|` of the Ritz pair `(theta, v)`
/// with the image `A v`.
fn residual_of(v: &[Complex], image: &[Complex], theta: f64) -> f64 {
    v.iter()
        .zip(image)
        .map(|(&x, &hx)| (hx - x * Complex::from(theta)).abs_sqr())
        .sum::<f64>()
        .sqrt()
}

/// The residual vector `A v - theta v`.
fn difference(image: &[Complex], v: &[Complex], theta: f64) -> Vec<Complex> {
    image
        .iter()
        .zip(v)
        .map(|(&hx, &x)| hx - x * Complex::from(theta))
        .collect()
}

/// The Jacobi correction of the residual `r` for the Ritz value `theta`:
/// `r / (D - theta)`, a denominator below the `floor` in magnitude
/// replaced by the floor of its sign, `+floor` when it is zero; the
/// residual itself when the `range` of the diagonal is zero.
fn jacobi(r: &[Complex], diagonal: &[f64], theta: f64, floor: f64, range: f64) -> Vec<Complex> {
    if range == 0.0 {
        return r.to_vec();
    }
    r.iter()
        .zip(diagonal)
        .map(|(&r, &d)| {
            let denominator = d - theta;
            let denominator = if denominator.abs() < floor {
                if denominator == 0.0 {
                    floor
                } else {
                    floor.copysign(denominator)
                }
            } else {
                denominator
            };
            r / Complex::from(denominator)
        })
        .collect()
}

/// Make `v` orthogonal to the `deflate`, to the `basis` and to the
/// `others`, and of the unit norm: `None` when it collapses, its norm
/// below `COLLAPSE` of the one it had. The orthogonalization runs twice
/// against every group; a vector that shrank much is scaled before it
/// runs once more, since the rounding of the projections is relative to
/// the size it had and would keep it out of the complement it must lie
/// in.
fn orthogonalized(
    mut v: Vec<Complex>,
    deflate: &[Vec<Complex>],
    basis: &[Vec<Complex>],
    others: &[Vec<Complex>],
) -> Option<Vec<Complex>> {
    let before = norm(&v);
    for group in [deflate, basis, others] {
        project(&mut v, group);
        project(&mut v, group);
    }
    let after = norm(&v);
    if before == 0.0 || after < COLLAPSE * before {
        return None;
    }
    normalize(&mut v);
    for group in [deflate, basis, others] {
        project(&mut v, group);
    }
    normalize(&mut v);
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use crate::basis::{Charge, Sector};
    use crate::iterative::{Csr, Eigensolver};
    use crate::models::Model;

    use crate::dense::eigh;
    use crate::iterative::lanczos;
    use crate::iterative::{forget_passes, passes_run, solve, verification_starts};
    use crate::models::{KanamoriParams, hubbard_chain, hubbard_cluster, kanamori_cluster};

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

    /// The product by the diagonal operator of the `entries`.
    fn diagonal_product(entries: Vec<f64>) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> {
        move |x| {
            Ok(x.iter()
                .zip(&entries)
                .map(|(&x, &d)| x * Complex::from(d))
                .collect())
        }
    }

    /// The diagonal of the dense matrix `a`.
    fn diagonal_of(a: &Matrix) -> Vec<f64> {
        (0..a.nrows()).map(|r| a.get(r, r).re).collect()
    }

    /// The `n_eigen` lowest eigenvalues of the dense matrix `a`.
    fn dense_lowest(a: &Matrix, n_eigen: usize) -> Vec<f64> {
        eigh(a).expect("eigh").0[..n_eigen].to_vec()
    }

    /// Assert the pairs found are the `expected` lowest dense ones within
    /// `tol`, their residuals within `tol` and the true ones.
    fn assert_lowest(found: &Lanczos, expected: &[f64], matvec: &Product, tol: f64) {
        assert_eq!(found.eigenvalues().len(), expected.len());
        for (i, (&theta, &expected)) in found.eigenvalues().iter().zip(expected).enumerate() {
            assert!(
                (theta - expected).abs() <= tol,
                "eigenvalue {i}: {theta} against {expected}"
            );
            assert!(
                found.residuals()[i] <= tol,
                "residual {i}: {}",
                found.residuals()[i]
            );
            let v = found.eigenvector(i);
            let hv = matvec(v).expect("matvec");
            assert_eq!(hv.len(), v.len());
            let residual = v
                .iter()
                .zip(&hv)
                .map(|(&x, &hx)| (hx - x * Complex::from(theta)).abs_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(residual <= tol, "the true residual {i}: {residual}");
            assert!(
                (residual - found.residuals()[i]).abs() <= 1e-12,
                "the reported residual {i}: {} against {residual}",
                found.residuals()[i]
            );
        }
    }

    /// The sparse matrix of the Hamiltonian of the `model` on the `sector`.
    fn sparse(model: &Model, sector: &Sector) -> Csr {
        model
            .hamiltonian
            .transitions(&model.space, sector, sector, 0.0)
            .expect("table")
            .to_csr(sector.len(), sector.len())
            .expect("csr")
    }

    /// The diagonal of the sparse matrix.
    fn diagonal_of_sparse(csr: &Csr) -> Vec<f64> {
        (0..csr.nrows()).map(|r| csr.get(r, r).re).collect()
    }

    /// The trapped model of the Lanczos tests, a diagonal operator of
    /// order 30 whose eight lowest levels, `-1` among them, are the
    /// lowest.
    fn trap() -> Vec<f64> {
        let mut diagonal = vec![-1.0, 2.0, 2.5, 2.9, 3.0, 3.5, 4.0, 4.5, 4.9];
        diagonal.extend((0..21).map(|k| 10.0 + 1.5 * k as f64));
        diagonal
    }

    /// A diagonal operator near the trapped model with an off-diagonal
    /// coupling a tenth of a random Hermitian one: a dominant diagonal,
    /// on which the corrections of the Davidson method are effective (on
    /// a purely diagonal one the correction of a Ritz vector is the
    /// vector itself and collapses).
    fn near_diagonal(seed: u64) -> Matrix {
        let off = hermitian(30, false, &mut Rng(seed));
        let trap = trap();
        let mut a = Matrix::zeros(30);
        for (r, &level) in trap.iter().enumerate() {
            for c in 0..30 {
                let entry = if r == c {
                    Complex::from(level)
                } else {
                    off.get(r, c) * Complex::from(0.1)
                };
                a.set(r, c, entry);
            }
        }
        a
    }

    /// The trapped model's diagonal with its `low` lowest coordinates
    /// coupled among themselves and to nothing else, by a random
    /// Hermitian coupling of the `strength`: the lowest eigenvectors live
    /// on those coordinates alone, where the corrections of a subspace of
    /// the smallest size converge (elsewhere the Jacobi correction of a
    /// vector spread over the diagonal walks the spectrum down one level
    /// at a time).
    fn low_block(low: usize, strength: f64, seed: u64) -> Matrix {
        let coupling = hermitian(low, false, &mut Rng(seed));
        let trap = trap();
        let mut a = Matrix::zeros(30);
        for (r, &level) in trap.iter().enumerate() {
            for c in 0..30 {
                let entry = if r == c {
                    Complex::from(level)
                } else if r < low && c < low {
                    coupling.get(r, c) * Complex::from(strength)
                } else {
                    Complex::ZERO
                };
                a.set(r, c, entry);
            }
        }
        a
    }

    /// A vector of the `dim` coordinates supported on the first
    /// `support` of them, pseudo-random from the `seed`.
    fn supported(dim: usize, support: usize, seed: u64) -> Vec<Complex> {
        let mut rng = Rng(seed);
        (0..dim)
            .map(|k| {
                if k < support {
                    Complex::new(rng.next() - 0.5, rng.next() - 0.5)
                } else {
                    Complex::ZERO
                }
            })
            .collect()
    }

    /// A block diagonal operator: an invariant subspace on the first
    /// `inside` coordinates whose eigenvalues lie at least `0.1` above
    /// the lowest one of the complement, with that lowest one.
    fn block_diagonal(inside: usize, outside: usize, rng: &mut Rng) -> (Matrix, f64) {
        let complement = hermitian(outside, false, rng);
        let highest = eigh(&complement).expect("eigh").0[outside - 1];
        let block = hermitian(inside, false, rng);
        let lowest = eigh(&block).expect("eigh").0[0];
        let shift = highest + 0.5 - lowest;
        let dim = inside + outside;
        let mut a = Matrix::zeros(dim);
        for r in 0..dim {
            for c in 0..dim {
                let value = if r < inside && c < inside {
                    block.get(r, c)
                        + if r == c {
                            Complex::from(shift)
                        } else {
                            Complex::ZERO
                        }
                } else if r >= inside && c >= inside {
                    complement.get(r - inside, c - inside)
                } else {
                    Complex::ZERO
                };
                a.set(r, c, value);
            }
        }
        (a, lowest + shift)
    }

    /// A block of the Kanamori atom, a strong diagonal: five orbitals at
    /// five electrons and `Sz = 1/2`, 100 states.
    fn kanamori() -> Csr {
        let model = kanamori_cluster(&KanamoriParams::uniform(5, 4.0, 2.0, 1.0)).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NFermion(5), Charge::Sz(1)]).expect("sector");
        let csr = sparse(&model, &sector);
        assert_eq!(csr.nrows(), 100);
        csr
    }

    /// The lowest eigenpairs of random Hermitian matrices are the dense
    /// ones within `1e-9`, the residuals within the tolerance, and the
    /// eigenvalues those of the Lanczos search within `1e-9`: the order
    /// 200 with one and four pairs and blocks of one to three vectors.
    #[test]
    fn matches_the_dense_spectrum_and_lanczos() {
        let n = 200;
        let a = hermitian(n, false, &mut Rng(77));
        let diagonal = diagonal_of(&a);
        let expected = dense_lowest(&a, 4);
        let tol = 1e-10;
        for (n_eigen, block) in [(1usize, 1usize), (1, 2), (1, 3), (4, 1), (4, 2), (4, 3)] {
            let opts = LanczosOpts {
                n_eigen,
                block,
                tol,
                ..Default::default()
            };
            let found = davidson(n, product(a.clone()), &diagonal, &opts).expect("davidson");
            assert_lowest(&found, &expected[..n_eigen], &product(a.clone()), tol);
            let by_lanczos = solve(
                n,
                product(a.clone()),
                None,
                &LanczosOpts {
                    method: Eigensolver::Lanczos,
                    ..opts.clone()
                },
                &[],
            )
            .expect("lanczos");
            for (x, y) in found.eigenvalues().iter().zip(by_lanczos.eigenvalues()) {
                assert!((x - y).abs() <= 1e-9, "block {block}: {x} against {y}");
            }
        }
    }

    /// Four pairs of the 400-state sector of the 6-site Hubbard ring, and
    /// the partner of the doubly degenerate ground level of two
    /// triangular rings from a search deflated by the first vector: the
    /// dense eigenvalues within `1e-9`.
    #[test]
    fn the_hubbard_blocks() {
        let tol = 1e-10;
        let model = hubbard_chain(6, 1.0, 4.0, 2.0).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let csr = sparse(&model, &sector);
        assert_eq!(csr.nrows(), 400);
        let expected = dense_lowest(&csr.to_dense().expect("dense"), 4);
        let diagonal = diagonal_of_sparse(&csr);
        let opts = LanczosOpts {
            n_eigen: 4,
            block: 4,
            tol,
            ..Default::default()
        };
        let matvec = |x: &[Complex]| csr.matvec(x);
        let start = Instant::now();
        let found = davidson(400, matvec, &diagonal, &opts).expect("davidson");
        eprintln!(
            "the ring: {} products in {:.2} s, the residuals {:?}",
            found.iterations(),
            start.elapsed().as_secs_f64(),
            found.residuals()
        );
        assert_lowest(&found, &expected, &matvec, tol);

        let model = hubbard_cluster(
            6,
            &[0.0; 6],
            &[
                (0, 1, -1.0),
                (1, 2, -1.0),
                (2, 0, -1.0),
                (3, 4, -1.0),
                (4, 5, -1.0),
                (5, 3, -1.0),
            ],
            &[4.0; 6],
            0.0,
        )
        .expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        let csr = sparse(&model, &sector);
        let dim = csr.nrows();
        assert_eq!(dim, 36);
        let diagonal = diagonal_of_sparse(&csr);
        let opts = LanczosOpts {
            n_eigen: 1,
            tol,
            ..Default::default()
        };
        let matvec = |x: &[Complex]| csr.matvec(x);
        let first = davidson(dim, matvec, &diagonal, &opts).expect("the first partner");
        assert!((first.eigenvalues()[0] + 4.0).abs() < 1e-10);
        let known = first.eigenvector(0).to_vec();
        let second = davidson_deflated(dim, matvec, &diagonal, &opts, std::slice::from_ref(&known))
            .expect("the second");
        assert!((second.eigenvalues()[0] - first.eigenvalues()[0]).abs() <= 1e-10);
        assert!(inner(second.eigenvector(0), &known).abs() < 1e-10);
    }

    /// A block of the Kanamori atom, five orbitals at five electrons and
    /// `Sz = 1/2`: four pairs from the start vector of the seed 11, the
    /// dense eigenvalues within `1e-9` and those of the Lanczos search.
    #[test]
    fn the_kanamori_block() {
        let csr = kanamori();
        let dim = csr.nrows();
        let expected = dense_lowest(&csr.to_dense().expect("dense"), 4);
        let diagonal = diagonal_of_sparse(&csr);
        let mut rng = Rng(11);
        let start: Vec<Complex> = (0..dim)
            .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
            .collect();
        let opts = LanczosOpts {
            n_eigen: 4,
            block: 2,
            tol: 1e-10,
            start: Some(start),
            ..Default::default()
        };
        let matvec = |x: &[Complex]| csr.matvec(x);
        let found = davidson(dim, matvec, &diagonal, &opts).expect("davidson");
        assert_lowest(&found, &expected, &matvec, opts.tol);
        let by_lanczos = solve(
            dim,
            matvec,
            None,
            &LanczosOpts {
                method: Eigensolver::Lanczos,
                ..opts
            },
            &[],
        )
        .expect("lanczos");
        for (x, y) in found.eigenvalues().iter().zip(by_lanczos.eigenvalues()) {
            assert!((x - y).abs() <= 1e-9, "{x} against {y}");
        }
    }

    /// The model with the dominant diagonal, one eigenpair, one
    /// correction per round and the budget of 22 vectors: both passes
    /// hold six vectors and restart; the lowest eigenvalue is the dense
    /// one for three given starts and a random one, the iterations those
    /// of both passes. The counts are printed.
    #[test]
    fn the_restarted_search_is_verified() {
        let a = near_diagonal(77);
        let dim = a.nrows();
        let matvec = product(a.clone());
        let diagonal = diagonal_of(&a);
        let expected = dense_lowest(&a, 1);
        let vector = dim * size_of::<Complex>();
        let opts = LanczosOpts {
            n_eigen: 1,
            block: 1,
            budget: 22 * vector,
            ..Default::default()
        };
        assert_eq!(
            admitted(opts.budget, 0, dim, &opts, dim),
            Ok(Capacity {
                m: 6,
                kept: 3,
                pressed: true
            })
        );
        assert_eq!(
            admitted(21 * vector, vector, dim, &opts, dim),
            Ok(Capacity {
                m: 6,
                kept: 3,
                pressed: true
            })
        );
        for seed in [11u64, 22, 33] {
            let opts = LanczosOpts {
                start: Some(supported(dim, 8, seed)),
                ..opts.clone()
            };
            forget_passes();
            let found = davidson(dim, &matvec, &diagonal, &opts).expect("verified");
            assert!(
                (found.eigenvalues()[0] - expected[0]).abs() <= 1e-9,
                "seed {seed}: {} against {}",
                found.eigenvalues()[0],
                expected[0]
            );
            assert!(found.residuals()[0] <= opts.tol);
            let recorded = passes_run();
            assert_eq!(recorded.len(), 2, "seed {seed}");
            assert!(
                recorded[0].1 > 0 && recorded[1].1 > 0,
                "seed {seed}: {recorded:?}"
            );
            assert_eq!(found.iterations(), recorded[0].0 + recorded[1].0);
            eprintln!(
                "seed {seed}: the passes {:?}, the accepted residual {:.3e}, {} products",
                recorded,
                found.residuals()[0],
                found.iterations()
            );
        }
        forget_passes();
        let found = davidson(dim, &matvec, &diagonal, &opts).expect("a random start");
        assert!((found.eigenvalues()[0] - expected[0]).abs() <= 1e-9);
        assert_eq!(passes_run().len(), 2);
        // the default budget holds the subspace asked for: no restart, no
        // verification
        forget_passes();
        let found = davidson(
            dim,
            &matvec,
            &diagonal,
            &LanczosOpts {
                budget: DENSE_BUDGET,
                ..opts
            },
        )
        .expect("the default budget");
        let recorded = passes_run();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].1, 0);
        assert_eq!(found.iterations(), recorded[0].0);
    }

    /// A start vector inside an invariant subspace of more dimensions
    /// than the subspace of the search holds, six vectors in twelve: the
    /// main search stays in it and converges to its lowest pair, the
    /// verification search gives the lowest pair of the complement, which
    /// is returned.
    #[test]
    fn a_start_inside_an_invariant_subspace_is_rescued() {
        let (a, lowest_inside) = block_diagonal(12, 18, &mut Rng(51));
        let dim = a.nrows();
        let expected = dense_lowest(&a, 1);
        assert!(lowest_inside >= expected[0] + 0.1);
        let opts = LanczosOpts {
            n_eigen: 1,
            block: 1,
            budget: 22 * dim * size_of::<Complex>(),
            start: Some(supported(dim, 12, 7)),
            ..Default::default()
        };
        forget_passes();
        let found = davidson(dim, product(a.clone()), &diagonal_of(&a), &opts).expect("rescued");
        assert!((found.eigenvalues()[0] - expected[0]).abs() <= 1e-9);
        assert!(found.residuals()[0] <= opts.tol);
        assert!(found.iterations() >= MIN_KRYLOV);
        let recorded = passes_run();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[0].1 > 0, "the main search restarted: {recorded:?}");
    }

    /// The budget boundaries of the two passes: the main search needs
    /// `(2 (n_eigen + block + k) + 3)` vectors, the verification one
    /// `n_eigen` more. Exactly the main need refuses the verification
    /// before its initial block, one vector less admits both, one byte
    /// less refuses the main search; no subspace at all is refused. The
    /// main search starts on the lowest eigenvectors.
    #[test]
    fn the_budget_boundaries_of_the_two_passes() {
        let dim = 30;
        let vector = dim * size_of::<Complex>();
        for (n_eigen, block) in [(1usize, 1usize), (2, 2), (3, 3)] {
            let a = low_block(n_eigen, 0.3, 13);
            let matvec = product(a.clone());
            let diagonal = diagonal_of(&a);
            let expected = dense_lowest(&a, n_eigen);
            let mut rng = Rng(99);
            let mut start = vec![Complex::ZERO; dim];
            for x in &mut start[..n_eigen] {
                let noise = Complex::new(0.05 * (rng.next() - 0.5), 0.05 * (rng.next() - 0.5));
                *x = Complex::ONE + noise;
            }
            let smallest = n_eigen + block;
            let need = (2 * (smallest + retained(smallest, n_eigen)) + 3) * vector;
            let opts = LanczosOpts {
                n_eigen,
                block,
                start: Some(start),
                max_restarts: 5000,
                ..Default::default()
            };
            // exactly the need of the main search: it restarts and
            // converges, the verification search is refused
            forget_passes();
            let err = davidson_deflated(
                dim,
                &matvec,
                &diagonal,
                &LanczosOpts {
                    budget: need,
                    ..opts.clone()
                },
                &[],
            )
            .expect_err("refused");
            assert_eq!(
                err,
                Error::CapacityExceeded {
                    requested: need + n_eigen * vector,
                    limit: need
                },
                "({n_eigen}, {block})"
            );
            let recorded = passes_run();
            assert_eq!(recorded.len(), 1, "the main search alone");
            assert!(recorded[0].1 > 0, "it restarted: {recorded:?}");
            assert_eq!(
                verification_starts(),
                0,
                "no initial block of the verification"
            );

            // one byte less: the main search is refused before its block
            forget_passes();
            let err = davidson_deflated(
                dim,
                &matvec,
                &diagonal,
                &LanczosOpts {
                    budget: need - 1,
                    ..opts.clone()
                },
                &[],
            )
            .expect_err("refused");
            assert_eq!(
                err,
                Error::CapacityExceeded {
                    requested: need,
                    limit: need - 1
                }
            );
            assert!(passes_run().is_empty());
            assert_eq!(verification_starts(), 0);

            // one vector more: both passes run, the verification from
            // pseudo-random vectors, which may or may not converge in a
            // subspace of the smallest size
            forget_passes();
            let found = davidson_deflated(
                dim,
                &matvec,
                &diagonal,
                &LanczosOpts {
                    budget: need + n_eigen * vector,
                    ..opts.clone()
                },
                &[],
            );
            let recorded = passes_run();
            assert_eq!(recorded.len(), 2, "({n_eigen}, {block}): {recorded:?}");
            assert_eq!(verification_starts(), 1);
            let converged = found.is_ok();
            match found {
                Ok(found) => {
                    for (x, y) in found.eigenvalues().iter().zip(&expected) {
                        assert!((x - y).abs() <= 1e-9, "{x} against {y}");
                    }
                    assert_eq!(found.iterations(), recorded[0].0 + recorded[1].0);
                }
                Err(Error::NotConverged { iterations, .. }) => {
                    assert_eq!(iterations, recorded[0].0 + recorded[1].0);
                }
                other => panic!("{other:?}"),
            }
            eprintln!("({n_eigen}, {block}): the passes {recorded:?}, converged {converged}");
        }
        // no subspace at all fits
        let a = low_block(1, 0.0, 13);
        let err = davidson_deflated(
            dim,
            product(a.clone()),
            &diagonal_of(&a),
            &LanczosOpts {
                budget: 3 * vector - 1,
                ..Default::default()
            },
            &[],
        )
        .expect_err("refused");
        assert!(matches!(err, Error::CapacityExceeded { .. }));
    }

    /// A single restart allowed where more are needed: the search ends by
    /// `NotConverged`, the products counted.
    #[test]
    fn too_few_restarts_report_stagnation() {
        let a = near_diagonal(21);
        let dim = a.nrows();
        let opts = LanczosOpts {
            budget: 22 * dim * size_of::<Complex>(),
            max_restarts: 1,
            ..Default::default()
        };
        match davidson(dim, product(a.clone()), &diagonal_of(&a), &opts) {
            Err(Error::NotConverged {
                iterations,
                residual,
            }) => {
                assert!(iterations > 0);
                assert!(residual.is_finite());
            }
            other => panic!("{other:?}"),
        }
    }

    /// A block larger than the number of eigenpairs is cut to it: the
    /// search is the one of the cut block.
    #[test]
    fn the_block_is_cut_to_the_eigenpairs() {
        let a = hermitian(40, true, &mut Rng(3));
        let diagonal = diagonal_of(&a);
        let run = |block: usize| {
            davidson(
                40,
                product(a.clone()),
                &diagonal,
                &LanczosOpts {
                    n_eigen: 3,
                    block,
                    ..Default::default()
                },
            )
            .expect("davidson")
        };
        let cut = run(3);
        assert_eq!(run(5).eigenvalues(), cut.eigenvalues());
        assert_eq!(run(3).eigenvalues(), cut.eigenvalues());
    }

    /// The start vector is the first vector of the initial block, the
    /// others pseudo-random and orthogonal to it; a start vector in the
    /// deflated subspace is refused.
    #[test]
    fn the_start_vector_is_the_first_vector() {
        let a = hermitian(30, false, &mut Rng(5));
        let dim = a.nrows();
        let mut start = vec![Complex::ZERO; dim];
        start[4] = Complex::ONE;
        start[7] = Complex::from(2.0);
        let diagonal = diagonal_of(&a);
        let matvec = product(a);
        let opts = LanczosOpts {
            n_eigen: 2,
            block: 2,
            ..Default::default()
        };
        let search = Search {
            dim,
            matvec: &matvec,
            diagonal: &diagonal,
            opts: &opts,
            deflate: &[],
        };
        let subspace = search
            .initial(
                2,
                Some(start.clone()),
                &mut super::Rng(SEED),
                &mut Tally::default(),
            )
            .expect("the initial block");
        assert_eq!(subspace.len(), 2);
        normalize(&mut start);
        assert!((inner(&start, &subspace.vectors[0]).abs() - 1.0).abs() < 1e-12);
        assert!(inner(&subspace.vectors[0], &subspace.vectors[1]).abs() < 1e-12);

        let whole: Vec<Vec<Complex>> = (0..dim)
            .map(|i| {
                let mut v = vec![Complex::ZERO; dim];
                v[i] = Complex::ONE;
                v
            })
            .collect();
        let deflated = &whole[..dim - 1];
        let search = Search {
            deflate: deflated,
            ..search
        };
        assert!(matches!(
            search.initial(1, Some(start), &mut super::Rng(SEED), &mut Tally::default()),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Unusable requests: a diagonal of another length, a block of no
    /// vector, the public `lanczos` and `solve` without a diagonal asked
    /// for the Davidson method, a product of another length, a diagonal
    /// that is not finite.
    #[test]
    fn refusals() {
        let a = hermitian(4, true, &mut Rng(1));
        let diagonal = diagonal_of(&a);
        let as_davidson = LanczosOpts {
            method: Eigensolver::Davidson,
            ..Default::default()
        };
        let message = |found: Result<Lanczos, Error>| match found {
            Err(Error::InvalidInput(message)) => message,
            other => panic!("{other:?}"),
        };
        assert!(
            message(davidson(
                4,
                product(a.clone()),
                &diagonal[..3],
                &Default::default()
            ))
            .starts_with("davidson: the diagonal has 3 elements")
        );
        assert!(
            message(davidson(
                4,
                product(a.clone()),
                &diagonal,
                &LanczosOpts {
                    block: 0,
                    ..Default::default()
                }
            ))
            .starts_with("lanczos: a round of the Davidson method")
        );
        assert!(
            message(lanczos(4, product(a.clone()), &as_davidson))
                .starts_with("lanczos: the Davidson method needs the diagonal")
        );
        assert!(
            message(solve(4, product(a.clone()), None, &as_davidson, &[]))
                .starts_with("lanczos: the Davidson method needs the diagonal")
        );
        // a product of another length is refused, not truncated
        let short = |_: &[Complex]| Ok(vec![Complex::ZERO; 3]);
        assert!(
            message(davidson(4, short, &diagonal, &Default::default()))
                .starts_with("davidson: the product returns 3 elements")
        );
        // a diagonal that is not finite is not converged
        let mut bad = diagonal.clone();
        bad[2] = f64::NAN;
        assert!(matches!(
            davidson(4, product(a), &bad, &Default::default()),
            Err(Error::NotConverged {
                residual,
                ..
            }) if residual == f64::INFINITY
        ));
    }

    /// A space of one state, and a space smaller than the eigenpairs and
    /// their block, work with the default budget.
    #[test]
    fn the_smallest_spaces() {
        let one = [3.0];
        let opts = LanczosOpts::default();
        let found = davidson(
            1,
            diagonal_product(one.to_vec()),
            &one,
            &LanczosOpts {
                n_eigen: 1,
                block: 2,
                ..opts.clone()
            },
        )
        .expect("one state");
        assert!((found.eigenvalues()[0] - 3.0).abs() < 1e-14);

        let a = hermitian(3, true, &mut Rng(9));
        let expected = dense_lowest(&a, 2);
        let opts = LanczosOpts {
            n_eigen: 2,
            block: 2,
            tol: 1e-10,
            ..opts
        };
        assert!(3 < opts.n_eigen + opts.block);
        let found = davidson(3, product(a.clone()), &diagonal_of(&a), &opts).expect("three states");
        assert_lowest(&found, &expected, &product(a), opts.tol);
    }

    /// The images of the subspace are the products of its vectors, of the
    /// length of the space, and the projection is Hermitian.
    #[test]
    fn the_images_are_the_products() {
        let a = hermitian(12, false, &mut Rng(21));
        let dim = a.nrows();
        let mut rng = super::Rng(SEED);
        let (matvec, diagonal, opts) =
            (product(a.clone()), diagonal_of(&a), LanczosOpts::default());
        let search = Search {
            dim,
            matvec: &matvec,
            diagonal: &diagonal,
            opts: &opts,
            deflate: &[],
        };
        let mut tally = Tally::default();
        let mut subspace = Subspace::new();
        for _ in 0..3 {
            let v = random_unit(dim, &mut rng);
            let image = search.product(&v, &mut tally).expect("product");
            assert_eq!(image.len(), dim);
            subspace.push(v, image);
        }
        assert_eq!(tally.products, 3);
        for (v, image) in subspace.basis().iter().zip(&subspace.images) {
            let product = product(a.clone())(v).expect("product");
            assert_eq!(product.len(), dim);
            assert_eq!(image.len(), dim);
            for (x, y) in image.iter().zip(&product) {
                assert!((*x - *y).abs() <= 1e-13 * (1.0 + y.abs()));
            }
        }
        let t = subspace.projection();
        for r in 0..3 {
            for c in 0..3 {
                assert!((t.get(r, c) - t.get(c, r).conj()).abs() < 1e-13);
            }
        }
    }

    /// `davidson_capacity` gives the largest subspace whose restart fits
    /// the capacity.
    #[test]
    fn the_capacity_tables() {
        for (cap, n_eigen, expected) in [
            (0usize, 1usize, 0usize),
            (4, 1, 0),
            (5, 1, 1),
            (8, 1, 1),
            (9, 1, 2),
            (21, 1, 6),
            (22, 1, 6),
            (23, 1, 7),
            (11, 2, 3),
            (17, 3, 5),
            (21, 3, 6),
        ] {
            let m = davidson_capacity(cap, n_eigen);
            assert_eq!(m, expected, "cap {cap} for {n_eigen} eigenpairs");
            if m > 0 || cap >= 3 {
                assert!(2 * (m + retained(m, n_eigen)) + 3 <= cap);
            }
            assert!(2 * (m + 1 + retained(m + 1, n_eigen)) + 3 > cap);
        }
    }
}
