//
// Project : RustED (风荷)
// File    : src/dynamics/states.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Krylov spectra of enumerated eigenstates and their operator images
//

use std::f64::consts::PI;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::assembly::{BlockHamiltonian, HamiltonianCache};
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::dynamics::DynamicsTerminator;
use crate::dynamics::pair::OperatorPair;
use crate::error::Error;
use crate::hilbert::Space;
use crate::lineshape::Broadening;
use crate::operators::Expr;

use crate::budget::EIGH_COPIES;

use crate::budget::dense_bytes;
use crate::dynamics::fraction::continued_fraction;
use crate::krylov::{check_krylov, peak_within, tridiagonalize};
use crate::spectral::check_frequencies;

/// Inputs shared by the spectra of all enumerated states of a call.
pub(super) struct StateSpectrumRequest<'a> {
    pub(super) caller: &'a str,
    pub(super) h: &'a Expr,
    pub(super) space: &'a Space,
    pub(super) omega: &'a [f64],
    pub(super) krylov: usize,
    pub(super) broadening: Broadening,
    pub(super) terminator: DynamicsTerminator,
    pub(super) budget: usize,
    pub(super) limits: MemoryLimits,
}

impl<'a> StateSpectrumRequest<'a> {
    /// The request of the spectra of enumerated states: the frequency
    /// grid, the line shape and the Krylov dimension checked, the limits
    /// of the `budget` taken. The blocks are the caller's to check.
    ///
    /// # Errors
    /// Returns the refusals of `check_frequencies`, `Broadening::check`,
    /// `check_krylov` and `MemoryLimits::new`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        caller: &'a str,
        h: &'a Expr,
        space: &'a Space,
        omega: &'a [f64],
        krylov: usize,
        broadening: Broadening,
        terminator: DynamicsTerminator,
        budget: usize,
    ) -> Result<Self, Error> {
        check_frequencies(caller, omega)?;
        broadening.check(caller)?;
        check_krylov(caller, krylov)?;
        Ok(Self {
            caller,
            h,
            space,
            omega,
            krylov,
            broadening,
            terminator,
            budget,
            limits: MemoryLimits::new(budget)?,
        })
    }
}

/// The broadened spectrum of one state at every frequency, and the
/// weight of its unbroadened spectrum.
pub(super) struct StateSpectrum {
    /// The spectrum at every frequency.
    pub(super) value: Vec<Complex>,

    /// The integral of the unbroadened spectrum, `<w|v>`.
    pub(super) weight: Complex,
}

/// The spectrum of every state of `states`, in their order with its
/// energy: each state is in the block at its position of the `blocks`,
/// `v = a|n>` and, for a cross correlation, `w = b^dag|n>` are taken
/// in the common target block of the operators. A state whose images
/// vanish, or fall in different blocks, adds nothing.
///
/// # Errors
///
/// Returns the errors of the allowances of the call, of `jump_of`, of the
/// block Hamiltonians, of `BlockTransition::apply` and of `spectrum`.
pub(super) fn start_spectra(
    call: &StateSpectrumRequest<'_>,
    blocks: &[BlockBasis],
    operators: &OperatorPair<'_>,
    states: &[(usize, Vec<Complex>, f64)],
) -> Result<Vec<StateSpectrum>, Error> {
    let mut held = MemoryUsage::default();
    let mut hamiltonians = HamiltonianCache::new(call.h, call.space, blocks, call.limits);
    let mut pairs: Vec<_> = blocks.iter().map(|_| None).collect();
    let mut found = Vec::with_capacity(states.len());
    let nothing = || StateSpectrum {
        value: vec![Complex::ZERO; call.omega.len()],
        weight: Complex::ZERO,
    };
    for (b, state, energy) in states {
        let (b, energy) = (*b, *energy);
        let pair = match &mut pairs[b] {
            Some(pair) => pair,
            slot @ None => slot.insert(operators.on_block(
                call.caller,
                call.space,
                blocks,
                b,
                &mut held,
                call.limits,
            )?),
        };
        let Some(to) = pair.target else {
            found.push(nothing());
            continue;
        };
        hamiltonians.ensure(to, &mut held)?;
        let target = hamiltonians.at(to)?;
        let v = pair
            .jump
            .apply(call.caller, state, &blocks[b], target.basis)?;
        let w = pair
            .cross
            .as_ref()
            .map(|cross| cross.apply(call.caller, state, &blocks[b], target.basis))
            .transpose()?;
        found.push(spectrum(call, target, &v, w.as_deref(), energy)?);
    }
    Ok(found)
}

/// The spectrum of the state of energy `energy` whose `v` and `w` are
/// taken in the block of `target`: from the Krylov space of `v` under
/// the Hamiltonian of that block. Without `w` it is the diagonal one,
/// `<v| L(omega - (H - E_n)) |v>`, `L` the line shape of the request, from
/// the spectral measure of `v` or from its continued fraction closed by
/// the terminator, the Lorentzian alone then; with `w` the cross one,
/// `<w| L(omega - (H - E_n)) |v>`, from the lines of the Ritz states
/// between `w` and `v`. A vector `v` that is zero gives nothing.
///
/// # Errors
///
/// Returns the errors of `peak_within`, of `tridiagonalize`, of the spectral
/// measure and of the eigendecomposition of the Krylov space, and
/// `Error::InvalidInput` for a square-root terminator with a line shape
/// that is not Lorentzian.
fn spectrum(
    call: &StateSpectrumRequest<'_>,
    target: &BlockHamiltonian<'_>,
    v: &[Complex],
    w: Option<&[Complex]>,
    energy: f64,
) -> Result<StateSpectrum, Error> {
    let dim = target.basis.len();
    let weight = Complex::from(slice_dotc(v, v).re.max(0.0));
    let nothing = || StateSpectrum {
        value: vec![Complex::ZERO; call.omega.len()],
        weight: Complex::ZERO,
    };
    if weight.re == 0.0 {
        return Ok(nothing());
    }
    let krylov = call.krylov.min(dim);
    // the basis, its small dense problem and the working vectors:
    // peak_within before anything large is allocated
    peak_within(
        call.budget,
        call.limits.peak,
        &[(krylov, dim)],
        dense_bytes(krylov, krylov, EIGH_COPIES + 1),
        target.hamiltonian.lifted_bytes().unwrap_or(0),
    )?;
    let matvec = |x: &[Complex]| target.hamiltonian.apply(x);
    let space = tridiagonalize(dim, &matvec, v, krylov)?;
    // the line shape of the request on `x`
    let line_at = |x: f64| call.broadening.profile(x);
    let value: Vec<Complex> = match w {
        // the diagonal case
        None => match call.terminator {
            DynamicsTerminator::Open => {
                let (theta, weights) = space.spectral_measure()?;
                call.omega
                    .iter()
                    .map(|&omega| {
                        Complex::from(
                            theta
                                .iter()
                                .zip(&weights)
                                .map(|(&theta, &mass)| mass * line_at(omega - (theta - energy)))
                                .sum::<f64>(),
                        )
                    })
                    .collect()
            }
            DynamicsTerminator::SquareRoot => {
                // the fraction is taken at the complex energy: its line is
                // the Lorentzian alone
                let Some(eta) = call.broadening.lorentzian() else {
                    return Err(Error::InvalidInput(format!(
                        "{}: the square-root terminator broadens Lorentzian, the fraction being taken at the complex energy",
                        call.caller
                    )));
                };
                call.omega
                    .iter()
                    .map(|&omega| {
                        let z = Complex::new(omega + energy, eta);
                        let g = continued_fraction(
                            space.alphas(),
                            space.betas(),
                            weight.re,
                            z,
                            DynamicsTerminator::SquareRoot,
                        );
                        Complex::from(-g.im / PI)
                    })
                    .collect()
            }
        },
        // the cross case: the lines of the Ritz states between `w` and `v`
        Some(w) => {
            let (theta, vectors) = space.eigen()?;
            // `w` on the basis of `v`, then on the Ritz vectors
            let on_basis: Vec<Complex> = space.basis().iter().map(|q| slice_dotc(q, w)).collect();
            let on_ritz: Vec<Complex> = (0..theta.len())
                .map(|j| {
                    on_basis
                        .iter()
                        .enumerate()
                        .map(|(k, &p)| p * vectors.get(k, j))
                        .sum()
                })
                .collect();
            let start = space.norm();
            // `<j|v>` lies in the first basis vector alone
            let strengths: Vec<Complex> = (0..theta.len())
                .map(|j| start * vectors.get(0, j).conj() * on_ritz[j].conj())
                .collect();
            call.omega
                .iter()
                .map(|&omega| {
                    strengths
                        .iter()
                        .zip(theta.iter())
                        .map(|(&strength, &theta)| {
                            strength.scale(line_at(omega - (theta - energy)))
                        })
                        .sum()
                })
                .collect()
        }
    };
    Ok(StateSpectrum {
        value,
        weight: match w {
            None => weight,
            Some(w) => slice_dotc(w, v),
        },
    })
}
