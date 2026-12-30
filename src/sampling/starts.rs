//
// Project : RustED (风荷)
// File    : src/sampling/starts.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : uniform, Gaussian and basis start vectors of a sampled trace
//

use std::f64::consts::TAU;

use fir::complex::Complex;
use fir::rng::{Lcg, Rng, Xorshift64};

use fir::linalg::{random_unit_vector, slice_normalize};
use fir::rng::mix_seed;

use crate::vector::project;

/// The start vectors of the finite-temperature Lanczos method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartKind {
    /// Pseudo-random unit vectors from the generator of the seed, of
    /// zero mean and the same covariance in every direction: the
    /// estimates carry their standard errors. `ftlm` draws them uniform
    /// in the cube and normalizes, `ltlm` and `canonical_tpq` take
    /// isotropic Gaussian ones.
    Random,

    /// The unit basis vectors of every block, in order: no sampling, the
    /// standard errors are zero and `samples` is ignored.
    Basis,
}

/// The number of start vectors of a block: `samples` for random starts,
/// the states of the block for basis starts.
pub(crate) fn start_count(dim: usize, start: StartKind, samples: usize) -> usize {
    match start {
        StartKind::Random => samples,
        StartKind::Basis => dim,
    }
}

/// The unit vector at position `i` of the basis.
fn basis_start(dim: usize, i: usize) -> Vec<Complex> {
    let mut v = vec![Complex::ZERO; dim];
    v[i] = Complex::ONE;
    v
}

/// A vector of the unit norm, uniform in the cube and normalized: the
/// pseudo-random vector of the `seed` for the sample `i` of the block
/// `b`. Of the mean zero and the covariance `1 / dim` of a vector
/// uniform on the sphere, so that the estimates stay unbiased, though
/// not isotropic.
pub(crate) fn random_unit(dim: usize, seed: u64, b: usize, i: usize) -> Vec<Complex> {
    random_unit_vector(dim, &mut Lcg::new(mix_seed(seed, b, i)))
}

/// The start vector `i` of the block `b` of `dim` states.
pub(crate) fn uniform_or_basis_start(
    start: StartKind,
    dim: usize,
    seed: u64,
    b: usize,
    i: usize,
) -> Vec<Complex> {
    match start {
        StartKind::Random => random_unit(dim, seed, b, i),
        StartKind::Basis => basis_start(dim, i),
    }
}

/// The start vector `r` of the block `b`: the unit vector `r` of the
/// block for `StartKind::Basis`, a Gaussian one otherwise.
pub(crate) fn gaussian_or_basis_start(
    kind: StartKind,
    dim: usize,
    seed: u64,
    b: usize,
    r: usize,
) -> Vec<Complex> {
    match kind {
        StartKind::Random => gaussian_start(seed, b, r, dim, &[]),
        StartKind::Basis => basis_start(dim, r),
    }
}

/// A vector of the unit norm whose direction is isotropic: every
/// component a Gaussian number `N(0, 1) + i N(0, 1)`, by the Box-Muller
/// transform of two numbers of the `rng`, the vector normalized then.
/// Projected onto a subspace and normalized again the vector is isotropic
/// in that subspace too, which the vectors of `random_unit`, uniform in
/// the cube, are not: `ltlm` starts from them.
fn gaussian_unit(dim: usize, rng: &mut Xorshift64) -> Vec<Complex> {
    let mut v: Vec<Complex> = (0..dim)
        .map(|_| {
            // the radius `sqrt(-2 ln u)` of a number `u` in `(0, 1]` and
            // the angle `2 pi w` of a number `w` in `[0, 1)`
            let radius = (-2.0 * (1.0 - rng.next_f64()).ln()).sqrt();
            Complex::from_polar(radius, TAU * rng.next_f64())
        })
        .collect();
    slice_normalize(&mut v);
    v
}

/// The Gaussian start vector `r` of the block `b`: the vector of the
/// generator of the `seed` for it, projected onto the complement of the
/// `low` states and normalized, isotropic in that complement. Without
/// `low` states it is the Gaussian vector itself, the start of
/// `canonical_tpq`.
pub(crate) fn gaussian_start(
    seed: u64,
    b: usize,
    r: usize,
    dim: usize,
    low: &[Vec<Complex>],
) -> Vec<Complex> {
    // mixed as `ftlm` mixes the seeds of its start vectors, and never
    // zero: a state of zero is one the generator would keep
    let mut rng = Xorshift64::new(mix_seed(seed, b, r) | 1);
    let mut v = gaussian_unit(dim, &mut rng);
    project(&mut v, low);
    slice_normalize(&mut v);
    v
}
