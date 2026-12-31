//
// Project : RustED (风荷)
// File    : src/xray/transient.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the transient state, a density matrix at an instant
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::math::max_abs;

use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::realtime::SpectralQuench;

use crate::dense::eigh;

/// A deviation of at most this fraction of the largest entry of a
/// density matrix is rounding.
const HERMITICITY: f64 = 1e-10;

/// The largest fraction of the norm of a state that may lie outside the
/// eigenvectors its block keeps: rounding.
const OUTSIDE: f64 = 1e-10;

/// The density matrix of the states without a core hole at an instant,
/// in the eigenbasis of the Hamiltonian they evolve under.
#[derive(Clone, Debug)]
pub struct TransientState {
    /// The spectrum of the states without a core hole: after a quench
    /// the post-quench one, the eigenvectors those of `SpectralQuench::post`.
    spectrum: Diagonalized,

    /// Per block, the density matrix in the eigenbasis of the block.
    rho: Vec<DenseMat>,
}

impl TransientState {
    /// The density matrices `rho`, one per block of the `spectrum`, in
    /// the eigenbasis of the block: finite, Hermitian and positive
    /// semidefinite.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a number of matrices other than
    /// the number of blocks, a matrix of another order than its block, a
    /// non-finite entry, a matrix that is not Hermitian or not positive
    /// semidefinite beyond rounding, and the errors of `eigh`.
    pub fn new(spectrum: Diagonalized, rho: Vec<DenseMat>) -> Result<TransientState, Error> {
        if rho.len() != spectrum.blocks().len() {
            return Err(Error::InvalidInput(format!(
                "TransientState::new: {} density matrices for {} blocks",
                rho.len(),
                spectrum.blocks().len()
            )));
        }
        for (b, (block, matrix)) in spectrum.blocks().iter().zip(&rho).enumerate() {
            let n = block.basis.len();
            if matrix.nrows() != n || matrix.ncols() != n {
                return Err(Error::InvalidInput(format!(
                    "TransientState::new: the density matrix of the block {b} is {}x{}, the block has {n} states",
                    matrix.nrows(),
                    matrix.ncols()
                )));
            }
            if matrix.as_slice().iter().any(|z| !z.is_finite()) {
                return Err(Error::InvalidInput(format!(
                    "TransientState::new: the density matrix of the block {b} holds a non-finite entry"
                )));
            }
            let scale = max_abs(matrix.as_slice());
            for i in 0..n {
                for j in 0..n {
                    if (matrix.get(i, j) - matrix.get(j, i).conj()).abs() > HERMITICITY * scale {
                        return Err(Error::InvalidInput(format!(
                            "TransientState::new: the density matrix of the block {b} is not Hermitian"
                        )));
                    }
                }
            }
            let (values, _) = eigh(matrix)?;
            if values.iter().any(|&e| e < -HERMITICITY * scale) {
                return Err(Error::InvalidInput(format!(
                    "TransientState::new: the density matrix of the block {b} is not positive semidefinite"
                )));
            }
        }
        Ok(TransientState { spectrum, rho })
    }

    /// The density matrix at the time `t` of the quench `real_time`: the
    /// initial density matrix of every block in the eigenbasis of the
    /// post-quench Hamiltonian carries the phase
    /// `e^{-i (E_k - E_l) t}`, `rho_kl(t) = M_kl e^{-i (E_k - E_l) t}`.
    /// The populations of the eigenbasis do not change, the time
    /// dependence lies in the coherences alone.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a time that is not finite.
    pub fn from_real_time(real_time: &SpectralQuench, t: f64) -> Result<TransientState, Error> {
        if !t.is_finite() {
            return Err(Error::InvalidInput(format!(
                "TransientState::from_real_time: the time {t} is not finite"
            )));
        }
        let post = real_time.post_quench();
        let mut rho = Vec::with_capacity(post.blocks().len());
        for (b, block) in post.blocks().iter().enumerate() {
            let n = block.evals.len();
            let mut f = DenseMat::zeros(n);
            for k in 0..n {
                for l in 0..n {
                    let phase = Complex::from_polar(1.0, -(block.evals[k] - block.evals[l]) * t);
                    f.set(k, l, real_time.initial_density_matrix(b).get(k, l) * phase);
                }
            }
            rho.push(f);
        }
        // the density matrix of a quench is Hermitian and positive
        // semidefinite by construction
        Ok(TransientState {
            spectrum: post.clone(),
            rho,
        })
    }

    /// The density matrices of the `states` on the blocks of the
    /// `spectrum`, in the eigenbases of its blocks: a state `(weight,
    /// block, psi)` lies on the block `block` in the basis of the block,
    /// the states of a Fock sector or the basis of a projection, the
    /// basis `evolve_state` and `evolve_quench` record their states in,
    /// and `rho_block = sum w V^dag |psi><psi| V` over the states of the
    /// block, `V` the eigenvectors of the block. A weight is the trace
    /// of the density matrix of a state of unit norm: the weights are
    /// taken as they are, nothing is normalized. A state with a part
    /// outside the eigenvectors its block keeps, beyond rounding, is
    /// refused: the part would be lost without a sign.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a weight that is not finite or
    /// negative, a block the spectrum does not have, a state without one
    /// amplitude per state of its block, a state of an entry that is not
    /// finite and a state that lies partly outside the eigenvectors its
    /// block keeps, and the errors of `TransientState::new`.
    pub fn from_states(
        spectrum: Diagonalized,
        states: Vec<(f64, usize, Vec<Complex>)>,
    ) -> Result<TransientState, Error> {
        let mut rho: Vec<DenseMat> = spectrum
            .blocks()
            .iter()
            .map(|block| DenseMat::zeros(block.evals.len()))
            .collect();
        for (s, (weight, b, psi)) in states.iter().enumerate() {
            let refuse = |what: String| {
                Error::InvalidInput(format!("TransientState::from_states: the state {s} {what}"))
            };
            if !weight.is_finite() || *weight < 0.0 {
                return Err(refuse(
                    "carries a weight that is not finite or negative".to_owned(),
                ));
            }
            let Some(block) = spectrum.blocks().get(*b) else {
                return Err(refuse(format!(
                    "lies on the block {b} of {} blocks",
                    spectrum.blocks().len()
                )));
            };
            let n = block.basis.len();
            if psi.len() != n {
                return Err(refuse(format!(
                    "has {} amplitudes for the {n} states of its block",
                    psi.len()
                )));
            }
            if psi.iter().any(|z| !z.is_finite()) {
                return Err(refuse("holds an entry that is not finite".to_owned()));
            }
            // `c = V^dag psi`, the state in the eigenbasis of the block
            let vectors = &block.evecs;
            let c: Vec<Complex> = (0..block.evals.len())
                .map(|k| {
                    (0..n)
                        .map(|r| vectors.get(r, k).conj() * psi[r])
                        .fold(Complex::ZERO, |sum, z| sum + z)
                })
                .collect();
            // the part of the state outside the eigenvectors kept
            let norm: f64 = psi.iter().map(|z| z.abs_sqr()).sum();
            let kept: f64 = c.iter().map(|z| z.abs_sqr()).sum();
            if norm - kept > OUTSIDE * norm {
                return Err(refuse(
                    "lies partly outside the eigenvectors its block keeps".to_owned(),
                ));
            }
            let density = &mut rho[*b];
            for (k, &x) in c.iter().enumerate() {
                for (l, &y) in c.iter().enumerate() {
                    let value = density.get(k, l) + x * y.conj() * Complex::from(*weight);
                    density.set(k, l, value);
                }
            }
        }
        TransientState::new(spectrum, rho)
    }

    /// The spectrum of the states without a core hole.
    pub fn spectrum(&self) -> &Diagonalized {
        &self.spectrum
    }

    /// The density matrix of the block `block`, in the eigenbasis of the
    /// block.
    pub fn density_matrix(&self, block: usize) -> Option<&DenseMat> {
        self.rho.get(block)
    }
}

/// `sum_{m m'} row_m rho_{m m'} conj(row_{m'})`: the intensity the
/// amplitudes `row` carry through the density matrix `rho`, real for a
/// Hermitian `rho`.
pub(super) fn coherence(rho: &DenseMat, row: &[Complex]) -> f64 {
    let mut sum = Complex::ZERO;
    for (m, &x) in row.iter().enumerate() {
        if x == Complex::ZERO {
            continue;
        }
        let mut t = Complex::ZERO;
        for (k, &y) in row.iter().enumerate() {
            t += rho.get(m, k) * y.conj();
        }
        sum += x * t;
    }
    sum.re
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::slice::from_ref;

    use fir::math::max_abs_diff_real;

    use crate::blocks::BlockBasis;
    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{FactorId, Sector, Space};
    use crate::lineshape::Broadening;
    use crate::models::{Hopping, Lattice};
    use crate::operators::{Elem, Expr};
    use crate::realtime::{SpectralQuench, StateEvolutionOpts};
    use crate::xray::XpsOpts;

    use crate::diagonalization::diagonalize;
    use crate::models::hubbard_lattice;
    use crate::realtime::evolve_quench;
    use crate::xray::xps_transient;

    /// The largest distance of two matrices of the same shape.
    fn apart(a: &DenseMat, b: &DenseMat) -> f64 {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        let mut gap: f64 = 0.0;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                gap = gap.max((a.get(i, j) - b.get(i, j)).abs());
            }
        }
        gap
    }

    /// The ring of two Hubbard sites of the hopping `1` and `mu = 0`,
    /// `U = 4` before and `U = 2` after: the space, the two Hamiltonians
    /// and the modes `2 j + s`.
    fn ring() -> (Space, Expr, Expr, Vec<FactorId>) {
        let lattice = Lattice::chain(2, true).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let before = hubbard_lattice(&lattice, &hopping, &[4.0, 4.0], 0.0).expect("model");
        let after = hubbard_lattice(&lattice, &hopping, &[2.0, 2.0], 0.0).expect("model");
        let modes = (0..4).map(FactorId::new).collect();
        (before.space, before.hamiltonian, after.hamiltonian, modes)
    }

    /// A state `evolve_quench` records, made a transient state on the
    /// post-quench spectrum by `TransientState::from_states`, gives the
    /// density matrix `TransientState::from_real_time` gives for the
    /// quench from the ground state, entry by entry, and the same
    /// transient photoemission: the lowest state of the ring before the
    /// quench over 13 steps of `0.1`.
    #[test]
    fn an_evolved_state_gives_the_density_matrix_of_the_quench() {
        let (space, before, after, modes) = ring();
        let sector = Sector::from_occupations(&space, &[(modes.as_slice(), 2)]).expect("sector");
        let basis = BlockBasis::Fock(sector.clone());
        let first = diagonalize(
            &before,
            &space,
            from_ref(&basis),
            &DiagonalizationOpts::default(),
        )
        .expect("diagonalized");
        // the ground state of the ring before the quench
        let evecs = &first.blocks()[0].evecs;
        let psi: Vec<Complex> = (0..evecs.nrows()).map(|r| evecs.get(r, 0)).collect();
        // the quench of the ground state: the excited states lie above the
        // ground state by more than `1.2`, `beta` leaves them below `1e-20`
        let quench = SpectralQuench::quench_constant(
            &before,
            &after,
            &space,
            from_ref(&basis),
            40.0,
            &DiagonalizationOpts::default(),
        )
        .expect("quench");
        let opts = StateEvolutionOpts {
            keep_state: true,
            ..StateEvolutionOpts::default()
        };
        let out = evolve_quench(&space, &after, &basis, &psi, 0.1, 13, 1, &opts).expect("evolved");
        assert_eq!(out.states.len(), 14);
        // the photoemission: the states of one electron fewer after the quench
        let last = Sector::from_occupations(&space, &[(modes.as_slice(), 1)]).expect("sector");
        let last = diagonalize(
            &after,
            &space,
            from_ref(&BlockBasis::Fock(last)),
            &DiagonalizationOpts::default(),
        )
        .expect("diagonalized");
        let cores: Vec<Expr> = modes
            .iter()
            .map(|id| Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]))
            .collect();
        let grid: Vec<f64> = (-100..=100).map(|i| 0.05 * i as f64).collect();
        let xps = XpsOpts {
            omega: grid.clone(),
            edge: 2.0,
            cutoff: 0.0,
            broadening: Broadening::Gaussian(0.2),
        };
        let mut peak: f64 = 0.0;
        for (k, &t) in out.times.iter().enumerate() {
            let found = TransientState::from_states(
                quench.post_quench().clone(),
                vec![(1.0, 0, out.states[k].clone())],
            )
            .expect("the transient state");
            let expected = TransientState::from_real_time(&quench, t).expect("the quench");
            let gap = apart(
                found.density_matrix(0).expect("a block"),
                expected.density_matrix(0).expect("a block"),
            );
            assert!(gap <= 1e-9, "the density matrix at t = {t}: {gap:e}");
            let found = xps_transient(&found, &last, &cores, &xps).expect("the transient");
            let expected = xps_transient(&expected, &last, &cores, &xps).expect("the quench");
            let gap = max_abs_diff_real(&found.intensity, &expected.intensity);
            assert!(gap <= 1e-8, "the photoemission at t = {t}: {gap:e}");
            peak = peak.max(found.intensity.iter().cloned().fold(0.0, f64::max));
        }
        assert!(peak > 0.1, "the spectrum is not empty: {peak:e}");
    }
}
