//
// Project : RustED (风荷)
// File    : src/spectroscopy/transient.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spectra of a density matrix at an instant: X-ray absorption
//           and RIXS out of a transient state
//

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::dense::{Matrix, eigh};
use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::lineshape::{Broadening, LineWidth};
use crate::ops::Expr;
use crate::realtime::SpectralQuench;
use crate::spectroscopy::common::SpectralCurve;
use crate::spectroscopy::rixs::{RixsOpts, SpectralCurve2D};
use crate::spectroscopy::xas::XasOpts;

use crate::lineshape::line;
use crate::spectroscopy::common::{check_common, check_grid};
use crate::spectroscopy::rixs::check;

/// A deviation of at most this fraction of the largest entry of a
/// density matrix is rounding.
const HERMITICITY: f64 = 1e-10;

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
            let scale = matrix.raw().iter().map(|z| z.abs()).fold(0.0, f64::max);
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
                            let shape = opts.width.at(opts.broadening, loss)?;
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
