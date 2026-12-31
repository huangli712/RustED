//
// Project : RustED (风荷)
// File    : src/vector.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : complex vectors: orthogonalization, projection in blocks and
//           the pseudo-random unit vectors orthogonal to a basis
//

use std::f64::consts::FRAC_1_SQRT_2;

use fir::complex::Complex;
use fir::rng::Xorshift64;

use fir::linalg::{random_unit_vector, slice_dotc, slice_norm, slice_normalize};

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, for_chunks_of, map_indices};

/// The vectors of a basis whose components are removed from a vector
/// at the same time.
const BLOCK: usize = 16;

/// The coordinates of a vector one chunk holds.
const CHUNK: usize = 4096;

/// Components of at least so many complex multiply-adds are removed
/// with the threads.
#[cfg(feature = "parallel")]
const PARALLEL_PROJECT: usize = 1 << 16;

/// A pseudo-random vector of the unit norm, orthogonal to the
/// orthonormal `basis` and to the orthonormal `deflate`; `None` when no
/// direction is left.
pub(crate) fn fresh_unit(
    basis: &[Vec<Complex>],
    deflate: &[Vec<Complex>],
    dim: usize,
    rng: &mut Xorshift64,
) -> Option<Vec<Complex>> {
    (0..8).find_map(|_| {
        let mut v = random_unit_vector(dim, rng);
        if orthogonalize(&mut v, basis) <= 1e-8 {
            return None;
        }
        if !deflate.is_empty() && orthogonalize(&mut v, deflate) <= 1e-8 {
            return None;
        }
        slice_normalize(&mut v);
        Some(v)
    })
}

/// Remove the components of the orthonormal `basis` from `v`, with the
/// Daniel-Golub-Kahan correction: a second pass when the first one
/// halves the norm. Returns the norm of the result.
pub(crate) fn orthogonalize(v: &mut [Complex], basis: &[Vec<Complex>]) -> f64 {
    let before = slice_norm(v);
    project_out(v, basis);
    let mut after = slice_norm(v);
    if after < FRAC_1_SQRT_2 * before {
        project_out(v, basis);
        after = slice_norm(v);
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
pub(crate) fn project_out(v: &mut [Complex], basis: &[Vec<Complex>]) {
    for block in basis.chunks(BLOCK) {
        #[cfg(feature = "parallel")]
        if v.len().saturating_mul(block.len()) >= PARALLEL_PROJECT {
            // the chunks read once by the components and again, from the
            // cache, by the removal
            let chunks = v.len().div_ceil(CHUNK);
            let partials: Vec<Vec<Complex>> = map_indices(available_threads(), chunks, |index| {
                let last = ((index + 1) * CHUNK).min(v.len());
                components_of(block, &v[index * CHUNK..last], index * CHUNK)
            });
            let components = summed(&partials, block.len());
            for_chunks_of(available_threads(), v, CHUNK, |start, range| {
                remove(range, block, &components, start);
            });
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
        .map(|b| slice_dotc(&b[first..first + range.len()], range))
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
pub(crate) fn scale(alpha: f64, beta: Option<&f64>) -> f64 {
    alpha.abs().max(beta.copied().unwrap_or(0.0)).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::Rng;

    use crate::dense::eigh;

    use crate::testing::hermitian;

    /// `orthogonalize` removes the components of the basis from a
    /// vector, a basis of several blocks long, and keeps the result
    /// orthogonal for a vector almost inside the span, where the second
    /// pass comes: the overlaps below `1e-13`, the norm returned the one
    /// of the result.
    #[test]
    fn a_vector_is_made_orthogonal_to_a_long_basis() {
        let (dim, count) = (100, 3 * BLOCK + 5);
        let mut rng = Xorshift64::new(2026_1205);
        // an orthonormal basis: the eigenvectors of a random matrix
        let (_, vectors) = eigh(&hermitian(dim, false, &mut rng)).expect("eigh");
        let basis: Vec<Vec<Complex>> = (0..count)
            .map(|c| (0..dim).map(|r| vectors.get(r, c)).collect())
            .collect();
        let overlaps = |v: &[Complex]| {
            basis
                .iter()
                .map(|b| slice_dotc(b, v).abs())
                .fold(0.0f64, f64::max)
        };
        // a generic vector
        let mut v: Vec<Complex> = (0..dim)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        slice_normalize(&mut v);
        let after = orthogonalize(&mut v, &basis);
        assert!(overlaps(&v) < 1e-13, "{}", overlaps(&v));
        assert!((after - slice_norm(&v)).abs() < 1e-14);
        assert!(after > 0.1, "{after}");
        // a vector almost inside the span: the first basis vector and a
        // small part of the last one
        let mut v: Vec<Complex> = basis[0]
            .iter()
            .zip(&basis[count - 1])
            .map(|(&x, &y)| x + y.scale(1e-7))
            .collect();
        slice_normalize(&mut v);
        let before = slice_norm(&v);
        let after = orthogonalize(&mut v, &basis);
        assert!(after < FRAC_1_SQRT_2 * before, "the second pass is due");
        assert!(overlaps(&v) < 1e-13, "{}", overlaps(&v));
        // what is left points along the last basis vector
        assert!((slice_dotc(&basis[count - 1], &v).abs() - after).abs() < 1e-13);
    }

    /// The chunks shared among the threads give the result of the one
    /// thread bit for bit: the partial components are summed in the
    /// order of the chunks whatever thread found them. Two blocks of
    /// basis vectors, both long enough for the threads to step in.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_shared_projection_is_the_serial_one() {
        use std::f64::consts::TAU;

        let (dim, count) = (8192, 2 * BLOCK);
        assert!(dim * BLOCK >= PARALLEL_PROJECT);
        // the columns of the Fourier matrix, orthonormal to the rounding
        let scale = 1.0 / (dim as f64).sqrt();
        let basis: Vec<Vec<Complex>> = (0..count)
            .map(|k| {
                (0..dim)
                    .map(|j| {
                        let angle = TAU * (j * k) as f64 / dim as f64;
                        Complex::new(angle.cos(), angle.sin()).scale(scale)
                    })
                    .collect()
            })
            .collect();
        let mut rng = Xorshift64::new(2026_1221);
        let mut v: Vec<Complex> = (0..dim).map(|_| rng.rand_complex(1.0)).collect();
        // the same removal, chunk after chunk on one thread
        let mut expected = v.clone();
        project_out(&mut v, &basis);
        for block in basis.chunks(BLOCK) {
            let partials: Vec<Vec<Complex>> = expected
                .chunks(CHUNK)
                .enumerate()
                .map(|(index, range)| components_of(block, range, index * CHUNK))
                .collect();
            let components = summed(&partials, block.len());
            remove(&mut expected, block, &components, 0);
        }
        assert_eq!(v, expected);
    }
}
