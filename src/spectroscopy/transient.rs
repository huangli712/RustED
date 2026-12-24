//
// Project : RustED (风荷)
// File    : src/spectroscopy/transient.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spectra of a density matrix at an instant: X-ray absorption
//           and RIXS out of a transient state
//

use std::f64::consts::PI;

use fir::complex::Complex;
use fir::math::max_abs;

use crate::correlation::SpectralQuench;
use crate::dense::{Matrix, eigh};
use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::lineshape::{Broadening, LineWidth};
use crate::ops::Expr;
use crate::spectroscopy::common::SpectralCurve;
use crate::spectroscopy::rixs::{RixsOpts, SpectralCurve2D};
use crate::spectroscopy::xas::XasOpts;

use crate::lineshape::line;
use crate::spectroscopy::common::{check_common, check_grid};
use crate::spectroscopy::rixs::check;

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
    rho: Vec<Matrix>,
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
    pub fn new(spectrum: Diagonalized, rho: Vec<Matrix>) -> Result<TransientState, Error> {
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
            if matrix.raw().iter().any(|z| !z.is_finite()) {
                return Err(Error::InvalidInput(format!(
                    "TransientState::new: the density matrix of the block {b} holds a non-finite entry"
                )));
            }
            let scale = max_abs(matrix.raw());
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
        let post = real_time.post();
        let mut rho = Vec::with_capacity(post.blocks().len());
        for (b, block) in post.blocks().iter().enumerate() {
            let n = block.evals.len();
            let mut f = Matrix::zeros(n);
            for k in 0..n {
                for l in 0..n {
                    let phase = Complex::from_polar(1.0, -(block.evals[k] - block.evals[l]) * t);
                    f.set(k, l, real_time.initial(b).get(k, l) * phase);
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
        let mut rho: Vec<Matrix> = spectrum
            .blocks()
            .iter()
            .map(|block| Matrix::zeros(block.evals.len()))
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
    pub fn rho(&self, block: usize) -> Option<&Matrix> {
        self.rho.get(block)
    }
}

/// `sum_{m m'} row_m rho_{m m'} conj(row_{m'})`: the intensity the
/// amplitudes `row` carry through the density matrix `rho`, real for a
/// Hermitian `rho`.
pub(super) fn coherence(rho: &Matrix, row: &[Complex]) -> f64 {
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

/// The transient X-ray absorption spectrum of the density matrix `rho`
/// under the absorption operator `d`, per polarization channel: the
/// populations of `xas` give way to the whole density matrix,
/// `I(omega) = (gamma / pi) sum_n sum_{m m'} <n| D |m> rho_{m m'}
/// conj(<n| D |m'>) / [(omega - edge - E_n + E_m + i gamma) (omega -
/// edge - E_n + E_m' - i gamma)]`: the amplitude of every intermediate
/// state `n` is the resolvent at the complex energy `omega + i gamma`,
/// and the amplitudes towards the eigenstates `m` of one block
/// interfere through their coherences. The line is the Lorentzian of the
/// broadening; for a diagonal `rho` this is `xas` without any cutoff.
/// The `cutoff` is not applied: a coherence carries the weight of both
/// of its states.
///
/// # Errors
/// Returns `Error::InvalidInput` for the errors of `xas` about the
/// options, for a broadening that is not Lorentzian or a table of
/// widths, for a `hole` of
/// another space than the spectrum of `rho`, and the errors of
/// `Diagonalized::cross` for an operator that maps a state outside the
/// blocks of `hole`.
pub fn xas_transient(
    rho: &TransientState,
    hole: &Diagonalized,
    d: &Expr,
    opts: &XasOpts,
) -> Result<SpectralCurve, Error> {
    check_grid(&opts.omega, "energies")?;
    check_common(opts.edge, opts.cutoff, opts.broadening)?;
    let Broadening::Lorentzian(gamma) = opts.broadening else {
        return Err(Error::InvalidInput(
            "xas_transient: the transient spectrum broadens Lorentzian, the amplitude carries the resolvent at the complex energy"
                .to_owned(),
        ));
    };
    if matches!(opts.width, LineWidth::Table(_)) {
        return Err(Error::InvalidInput(
            "xas_transient: the transient spectrum takes the width of the broadening, the amplitude carries the resolvent at the complex energy"
                .to_owned(),
        ));
    }
    let first = rho.spectrum();
    if first.space != hole.space {
        return Err(Error::InvalidInput(
            "xas_transient: the states without a core hole and the intermediate ones do not come from the same space"
                .to_owned(),
        ));
    }
    let mut intensity = vec![0.0; opts.omega.len()];
    // the amplitude of one intermediate state towards every initial
    // eigenstate, at one energy
    let mut row = Vec::new();
    for (p, block) in first.blocks().iter().enumerate() {
        let density = &rho.rho[p];
        for (q, matrix) in first.cross(hole, d, p, 0.0)? {
            let target = &hole.blocks()[q];
            for (n, &energy) in target.evals.iter().enumerate() {
                for (i, &omega) in opts.omega.iter().enumerate() {
                    row.clear();
                    for (m, &initial) in block.evals.iter().enumerate() {
                        // `1 / (omega - edge - (E_n - E_m) + i gamma)`
                        let denominator = Complex::new(omega - opts.edge - energy + initial, gamma);
                        row.push(
                            matrix.get(n, m) * denominator.conj() * (1.0 / denominator.abs_sqr()),
                        );
                    }
                    intensity[i] += gamma / PI * coherence(density, &row);
                }
            }
        }
    }
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}

/// The transient RIXS spectrum of the density matrix `rho`: the
/// amplitudes of `rixs` between every initial eigenstate `m` and every
/// final eigenstate `f`, `C_fm(omega_in) = sum_n <f| D_out |n> <n| D_in
/// |m> / (omega_in - edge - E_n + E_m + i gamma_h)`, are carried by the
/// whole density matrix and not by populations alone, and the lifetime
/// of the final states enters as the real amplitude `g_f = sqrt(L)` on
/// the path `(m, f)`,
/// `I = sum_f sum_{m m'} rho_{m m'} C_fm C_fm'^* g_f(l - E_f + E_m) g_f(l
/// - E_f + E_m')`: the paths towards one final state interfere. The
/// phases the equilibrium line shape leaves open are fixed by this
/// model. A path of an excitation energy of at most
/// `opts.elastic_tolerance` has the amplitude zero unless
/// `opts.elastic`. For a diagonal `rho` this is the Kramers-Heisenberg
/// sum of `rixs` without any cutoff.
///
/// # Errors
/// Returns the errors of `rixs` about the options, `Error::InvalidInput`
/// for a `hole` of another space than the spectrum of `rho`, and the
/// errors of `Diagonalized::cross` for an operator that maps a state
/// outside the blocks of the other spectrum.
pub fn rixs_transient(
    rho: &TransientState,
    hole: &Diagonalized,
    d_in: &Expr,
    d_out: &Expr,
    opts: &RixsOpts,
) -> Result<SpectralCurve2D, Error> {
    check(opts)?;
    let first = rho.spectrum();
    if first.space != hole.space {
        return Err(Error::InvalidInput(
            "rixs_transient: the states without a core hole and the intermediate ones do not come from the same space"
                .to_owned(),
        ));
    }
    // the emission `V_r^dag D_out V_q` from every block of the states
    // with one core hole
    let emission: Vec<Vec<(usize, Matrix)>> = (0..hole.blocks().len())
        .map(|q| hole.cross(first, d_out, q, 0.0))
        .collect::<Result<_, _>>()?;
    let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
    // per block of the absorption, the amplitude of every intermediate
    // state towards every initial eigenstate at one incident energy
    let mut propagated: Vec<Vec<Vec<Complex>>> = Vec::new();
    // the amplitudes of one final state on its paths towards every
    // initial eigenstate, at one energy loss
    let mut paths = Vec::new();
    for (p, block) in first.blocks().iter().enumerate() {
        let density = rho.rho(p).expect("a block of the spectrum");
        let absorption = first.cross(hole, d_in, p, 0.0)?;
        for (i, &omega) in opts.omega_in.iter().enumerate() {
            // `R_nm = <n| D_in |m> / (omega_in - edge - (E_n - E_m) + i gamma_h)`
            propagated.clear();
            for (q, matrix) in &absorption {
                let target = &hole.blocks()[*q];
                propagated.push(
                    target
                        .evals
                        .iter()
                        .enumerate()
                        .map(|(n, &energy)| {
                            block
                                .evals
                                .iter()
                                .enumerate()
                                .map(|(m, &initial)| {
                                    let denominator = Complex::new(
                                        omega - opts.edge - energy + initial,
                                        opts.gamma_h,
                                    );
                                    matrix.get(n, m)
                                        * denominator.conj()
                                        * (1.0 / denominator.abs_sqr())
                                })
                                .collect::<Vec<Complex>>()
                        })
                        .collect::<Vec<Vec<Complex>>>(),
                );
            }
            // `C_fm = sum_n <f| D_out |n> R_nm`, the sum over the
            // intermediate states of every block: the paths towards one
            // final state through different blocks interfere too
            for r in 0..first.blocks().len() {
                let final_block = &first.blocks()[r];
                for (f, &final_energy) in final_block.evals.iter().enumerate() {
                    let mut amplitudes = vec![Complex::ZERO; block.evals.len()];
                    for (s, (q, _)) in absorption.iter().enumerate() {
                        let Some((_, emitted)) =
                            emission[*q].iter().find(|(target, _)| *target == r)
                        else {
                            continue;
                        };
                        for (n, row) in propagated[s].iter().enumerate() {
                            for (m, &value) in row.iter().enumerate() {
                                amplitudes[m] += emitted.get(f, n) * value;
                            }
                        }
                    }
                    for (j, &ell) in opts.loss.iter().enumerate() {
                        paths.clear();
                        for (m, &c) in amplitudes.iter().enumerate() {
                            let loss = final_energy - block.evals[m];
                            let shape = opts.width.at(opts.broadening, loss);
                            if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                                paths.push(Complex::ZERO);
                            } else {
                                paths.push(c.scale(line(shape, ell - loss).sqrt()));
                            }
                        }
                        intensity[i][j] += coherence(density, &paths);
                    }
                }
            }
        }
    }
    Ok(SpectralCurve2D {
        omega_in: opts.omega_in.clone(),
        loss: opts.loss.clone(),
        intensity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::slice::from_ref;

    use fir::math::max_abs_diff_real;

    use crate::basis::{FactorId, Sector, Space};
    use crate::blocks::BlockBasis;
    use crate::correlation::{SpectralQuench, StateOpts};
    use crate::diagonalization::DiagOpts;
    use crate::lineshape::Broadening;
    use crate::models::{Hopping, Lattice};
    use crate::ops::{Elem, Expr};
    use crate::spectroscopy::XpsOpts;

    use crate::correlation::evolve_quench;
    use crate::diagonalization::diagonalize;
    use crate::models::hubbard_lattice;
    use crate::spectroscopy::xps_transient;

    /// The largest distance of two matrices of the same shape.
    fn apart(a: &Matrix, b: &Matrix) -> f64 {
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
        let first = diagonalize(&before, &space, from_ref(&basis), &DiagOpts::default())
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
            &DiagOpts::default(),
        )
        .expect("quench");
        let opts = StateOpts {
            keep_state: true,
            ..StateOpts::default()
        };
        let out = evolve_quench(&space, &after, &basis, &psi, 0.1, 13, 1, &opts).expect("evolved");
        assert_eq!(out.states.len(), 14);
        // the photoemission: the states of one electron fewer after the quench
        let last = Sector::from_occupations(&space, &[(modes.as_slice(), 1)]).expect("sector");
        let last = diagonalize(
            &after,
            &space,
            from_ref(&BlockBasis::Fock(last)),
            &DiagOpts::default(),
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
                quench.post().clone(),
                vec![(1.0, 0, out.states[k].clone())],
            )
            .expect("the transient state");
            let expected = TransientState::from_real_time(&quench, t).expect("the quench");
            let gap = apart(
                found.rho(0).expect("a block"),
                expected.rho(0).expect("a block"),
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
