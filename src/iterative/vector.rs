//
// Project : RustED (风荷)
// File    : src/iterative/vector.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the vectors of the Krylov methods: inner products, norms,
//           orthogonalization, projection in blocks and the random start vectors
//

use std::f64::consts::FRAC_1_SQRT_2;

use fir::complex::Complex;
#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
#[cfg(feature = "parallel")]
use rayon::slice::{ParallelSlice, ParallelSliceMut};

/// The vectors of a basis whose components are removed from a vector
/// at the same time.
const BLOCK: usize = 16;

/// The coordinates of a vector one chunk holds.
const CHUNK: usize = 4096;

/// Components of at least so many complex multiply-adds are removed
/// with the threads. The tests always take that path.
#[cfg(feature = "parallel")]
const PARALLEL_PROJECT: usize = if cfg!(test) { 1 } else { 1 << 16 };

/// A small xorshift generator, for the pseudo-random vectors of the
/// solver.
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    /// The next uniform number in `[0, 1)`.
    pub(crate) fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The inner product `a^dag b`.
pub(crate) fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.conj() * y)
        .fold(Complex::ZERO, |sum, term| sum + term)
}

/// The norm of `v`.
pub(crate) fn norm(v: &[Complex]) -> f64 {
    v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
}

/// Scale `v` to the unit norm.
pub(crate) fn normalize(v: &mut [Complex]) {
    let factor = Complex::from(norm(v).recip());
    for x in v.iter_mut() {
        *x *= factor;
    }
}

/// A pseudo-random vector of the unit norm.
pub(crate) fn random_unit(dim: usize, rng: &mut Rng) -> Vec<Complex> {
    let mut v: Vec<Complex> = (0..dim)
        .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
        .collect();
    normalize(&mut v);
    v
}

/// A pseudo-random vector of the unit norm, orthogonal to the
/// orthonormal `basis` and to the orthonormal `deflate`; `None` when no
/// direction is left.
pub(super) fn fresh_unit(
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
pub(super) fn scale(alpha: f64, beta: Option<&f64>) -> f64 {
    alpha.abs().max(beta.copied().unwrap_or(0.0)).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::testing::Rng;

    use crate::testing::hermitian;

    use crate::dense::eigh;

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
