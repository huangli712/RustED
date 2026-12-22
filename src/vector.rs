//
// Project : RustED (风荷)
// File    : src/vector.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : complex vectors: inner products, norms, orthogonalization,
//           projection in blocks and the pseudo-random unit vectors
//

#[cfg(feature = "parallel")]
use std::sync::Mutex;

use std::f64::consts::FRAC_1_SQRT_2;

use fir::complex::Complex;
use fir::rng::Xorshift64;

use fir::linalg::{random_unit as linalg_random_unit, slice_dotc, slice_norm, slice_normalize};
#[cfg(feature = "parallel")]
use fir::parallel::for_chunks;

#[cfg(feature = "parallel")]
use crate::error::Error;

/// The vectors of a basis whose components are removed from a vector
/// at the same time.
const BLOCK: usize = 16;

/// The coordinates of a vector one chunk holds.
const CHUNK: usize = 4096;

/// Components of at least so many complex multiply-adds are removed
/// with the threads.
#[cfg(feature = "parallel")]
const PARALLEL_PROJECT: usize = 1 << 16;

/// The threads a parallel loop may use.
#[cfg(feature = "parallel")]
pub(crate) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// `each(i)` over `0..count`, in their order.
#[cfg(feature = "parallel")]
pub(crate) fn par_map<T: Send>(count: usize, each: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    let threads = threads();
    if threads == 1 {
        return (0..count).map(each).collect();
    }
    let mut out: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for_chunks(threads, &mut out, |first, chunk| {
        for (k, slot) in chunk.iter_mut().enumerate() {
            *slot = Some(each(first + k));
        }
    });
    out.into_iter()
        .map(|slot| slot.expect("every index is mapped"))
        .collect()
}

/// `each(index, chunk)` over the chunks of `width` elements of `t`, in
/// their order.
#[cfg(feature = "parallel")]
pub(crate) fn par_chunks<T: Send>(
    t: &mut [T],
    width: usize,
    each: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    let threads = threads();
    if threads == 1 {
        for (index, chunk) in t.chunks_mut(width).enumerate() {
            each(index, chunk);
        }
        return;
    }
    let mut chunks: Vec<&mut [T]> = t.chunks_mut(width).collect();
    for_chunks(threads, &mut chunks, |first, part| {
        for (k, chunk) in part.iter_mut().enumerate() {
            each(first + k, chunk);
        }
    });
}

/// `each(i, items[i])` over the `items`, the items handed over to their
/// closures on `threads` threads: the results in the order of the items.
#[cfg(feature = "parallel")]
fn drain<I: Send, T: Send>(
    threads: usize,
    items: Vec<I>,
    each: impl Fn(usize, I) -> T + Sync + Send,
) -> Vec<T> {
    if threads == 1 {
        return items
            .into_iter()
            .enumerate()
            .map(|(i, item)| each(i, item))
            .collect();
    }
    let count = items.len();
    let items = Mutex::new(items.into_iter().map(Some).collect::<Vec<_>>());
    let mut out: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for_chunks(threads, &mut out, |first, chunk| {
        for (k, slot) in chunk.iter_mut().enumerate() {
            let i = first + k;
            let item = items.lock().expect("the items are at hand")[i]
                .take()
                .expect("every item is handed over once");
            *slot = Some(each(i, item));
        }
    });
    out.into_iter()
        .map(|slot| slot.expect("every item gives its result"))
        .collect()
}

/// `each(i, items[i])` over the `items`, the results in their order.
#[cfg(feature = "parallel")]
pub(crate) fn par_drain<I: Send, T: Send>(
    items: Vec<I>,
    each: impl Fn(usize, I) -> T + Sync + Send,
) -> Vec<T> {
    drain(threads(), items, each)
}

/// `each(i, items[i])` over the `items`, `threads` of them at a time:
/// the results in their order, or the failure of the first failing item.
#[cfg(feature = "parallel")]
pub(crate) fn try_par_drain<I: Send, T: Send>(
    threads: usize,
    items: Vec<I>,
    each: impl Fn(usize, I) -> Result<T, Error> + Sync + Send,
) -> Result<Vec<T>, Error> {
    drain(threads, items, each).into_iter().collect()
}

/// The inner product `a^dag b`.
pub(crate) fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    slice_dotc(a, b)
}

/// The norm of `v`.
pub(crate) fn norm(v: &[Complex]) -> f64 {
    slice_norm(v)
}

/// Scale `v` to the unit norm.
pub(crate) fn normalize(v: &mut [Complex]) {
    slice_normalize(v);
}

/// A pseudo-random vector of the unit norm.
pub(crate) fn random_unit(dim: usize, rng: &mut Xorshift64) -> Vec<Complex> {
    linalg_random_unit(dim, rng)
}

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
            let chunks = v.len().div_ceil(CHUNK);
            let partials: Vec<Vec<Complex>> = par_map(chunks, |index| {
                let last = ((index + 1) * CHUNK).min(v.len());
                components_of(block, &v[index * CHUNK..last], index * CHUNK)
            });
            let components = summed(&partials, block.len());
            par_chunks(v, CHUNK, |index, range| {
                remove(range, block, &components, index * CHUNK);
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
pub(crate) fn scale(alpha: f64, beta: Option<&f64>) -> f64 {
    alpha.abs().max(beta.copied().unwrap_or(0.0)).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::Rng as _;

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
        let mut rng = Xorshift64::new(2026_1205);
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
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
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

    /// The chunks shared among the threads give the result of the one
    /// thread bit for bit: the partial components are summed in the
    /// order of the chunks whatever thread found them. Two blocks of
    /// basis vectors, both long enough for the threads to step in.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_shared_projection_is_the_serial_one() {
        let (dim, count) = (8192, 2 * BLOCK);
        assert!(dim * BLOCK >= PARALLEL_PROJECT);
        // the columns of the Fourier matrix, orthonormal to the rounding
        let scale = 1.0 / (dim as f64).sqrt();
        let basis: Vec<Vec<Complex>> = (0..count)
            .map(|k| {
                (0..dim)
                    .map(|j| {
                        let angle = std::f64::consts::TAU * (j * k) as f64 / dim as f64;
                        Complex::new(angle.cos(), angle.sin()).scale(scale)
                    })
                    .collect()
            })
            .collect();
        let mut rng = Xorshift64::new(2026_1221);
        let mut v: Vec<Complex> = (0..dim).map(|_| rng.rand_complex(1.0)).collect();
        // the same removal, chunk after chunk on one thread
        let mut expected = v.clone();
        project(&mut v, &basis);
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
