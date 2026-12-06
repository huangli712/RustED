//
// Project : RustED (风荷)
// File    : src/testing.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : deterministic random matrices and model Hamiltonians for
//           the unit tests
//

use crate::basis::BlockBasis;
use crate::basis::Charge;
use crate::basis::Projection;
use crate::basis::Sector;
use crate::basis::Space;
use crate::complex::Complex;
use crate::linalg::Matrix;
use crate::ops::Expr;
use crate::spectrum::DiagOpts;
use crate::spectrum::ThermalState;

use crate::models::hubbard_chain;

use crate::spectrum::diagonalize;

/// Small deterministic xorshift generator.
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    /// The next number in `[0, 1)`.
    pub(crate) fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A random Hermitian matrix with entries in the unit square, real
/// when `real`.
pub(crate) fn hermitian(n: usize, real: bool, rng: &mut Rng) -> Matrix {
    let mut a = Matrix::zeros(n);
    for i in 0..n {
        for j in i..n {
            let im = if real || i == j {
                0.0
            } else {
                rng.next() - 0.5
            };
            let z = Complex::new(rng.next() - 0.5, im);
            a.set(i, j, z);
            a.set(j, i, z.conj());
        }
    }
    a
}

/// A chain of `n_sites` Hubbard sites (see `models::hubbard_chain`).
pub(crate) fn hubbard(n_sites: usize, t: f64, u: f64, mu: f64) -> (Space, Expr) {
    let model = hubbard_chain(n_sites, t, u, mu).expect("chain");
    (model.space, model.hamiltonian)
}

/// The particle-number sectors of `space` as Fock blocks.
pub(crate) fn fock_blocks(space: &Space) -> Vec<BlockBasis> {
    (0..=space.n_factors())
        .map(|k| BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(k)]).expect("sector")))
        .collect()
}

/// The particle-number sectors of `space` as blocks, the odd ones
/// projected onto a subspace with a general transform: the
/// one-particle sector onto all of its states, the others onto half of
/// them.
pub(crate) fn mixed_blocks(space: &Space, rng: &mut Rng) -> Vec<BlockBasis> {
    (0..=space.n_factors())
        .map(|k| {
            let sector = Sector::new(space, &[Charge::NFermion(k)]).expect("sector");
            let states = sector.len();
            if k % 2 == 0 {
                return BlockBasis::Fock(sector);
            }
            let cols = if k == 1 { states } else { states.div_ceil(2) };
            let transform = Matrix::from_vec(
                states,
                cols,
                (0..states * cols)
                    .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
                    .collect(),
            );
            BlockBasis::Projected(Projection::new(sector, transform).expect("projection"))
        })
        .collect()
}

/// Diagonalize `h` on the particle-number blocks and thermalize it.
pub(crate) fn thermal(h: &Expr, space: &Space, beta: f64) -> ThermalState {
    let diag =
        diagonalize(h, space, &fock_blocks(space), &DiagOpts::default()).expect("diagonalize");
    ThermalState::new(diag, beta).expect("thermal state")
}
