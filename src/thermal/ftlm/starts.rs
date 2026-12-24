//
// Project : RustED (风荷)
// File    : src/thermal/ftlm/starts.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the start vectors of the finite-temperature Lanczos method: the
//           ones and the first basis states
//

use fir::complex::Complex;
use fir::rng::Lcg;

use fir::linalg::random_unit_vector;
use fir::rng::mix_seed;

use crate::sampling::StartKind;

/// A vector of the unit norm, uniform in the cube and normalized: the
/// pseudo-random vector of the `seed` for the sample `i` of the block
/// `b`. Of the mean zero and the covariance `1 / dim` of a vector
/// uniform on the sphere, so that the estimates stay unbiased, though
/// not isotropic.
pub(super) fn random_unit(dim: usize, seed: u64, b: usize, i: usize) -> Vec<Complex> {
    random_unit_vector(dim, &mut Lcg::new(mix_seed(seed, b, i)))
}

/// The start vector `i` of the block `b` of `dim` states.
pub(super) fn uniform_or_basis_start(
    start: StartKind,
    dim: usize,
    seed: u64,
    b: usize,
    i: usize,
) -> Vec<Complex> {
    match start {
        StartKind::Random => random_unit(dim, seed, b, i),
        StartKind::Basis => {
            let mut v = vec![Complex::ZERO; dim];
            v[i] = Complex::ONE;
            v
        }
    }
}
