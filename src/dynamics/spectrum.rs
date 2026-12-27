//
// Project : RustED (风荷)
// File    : src/dynamics/spectrum.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Krylov spectra of enumerated eigenstates and their operator images
//

use std::f64::consts::PI;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::assembly::{BlockHamiltonian, BlockTransition, HamiltonianCache};
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::dynamics::DynamicsTerminator;
use crate::error::Error;
use crate::hilbert::Space;
use crate::lineshape::Broadening;
use crate::operators::Expr;

use crate::budget::EIGH_COPIES;

use crate::assembly::jump_of;
use crate::budget::{dense, uncountable};
use crate::dynamics::continued::continued;
use crate::krylov::tridiagonalize;
use crate::lineshape::line;
use crate::sampling::admitted;

/// Inputs shared by the spectra of all enumerated states of a call.
pub(super) struct SpectrumRequest<'a> {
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
/// `v = a|n>` is taken where `a` maps that block and, when `raised` is
/// given, `w = raised|n>` where it maps the block. A state whose images
/// vanish, or fall in different blocks, adds nothing.
///
/// # Errors
///
/// Returns the errors of the allowances of the call, of `jump_of`, of the
/// block Hamiltonians, of `BlockTransition::apply` and of `spectrum`.
pub(super) fn start_spectra(
    call: &SpectrumRequest<'_>,
    blocks: &[BlockBasis],
    a: &Expr,
    raised: Option<&Expr>,
    states: &[(usize, Vec<Complex>, f64)],
) -> Result<Vec<StateSpectrum>, Error> {
    let (caller, limits) = (call.caller, call.limits);
    let mut held = MemoryUsage::default();
    let mut hamiltonians = HamiltonianCache::new(call.h, call.space, blocks, call.limits);
    let mut within: Vec<Option<BlockTransition>> = blocks.iter().map(|_| None).collect();
    let mut across: Vec<Option<BlockTransition>> = blocks.iter().map(|_| None).collect();
    let mut found = Vec::with_capacity(states.len());
    let nothing = || StateSpectrum {
        value: vec![Complex::ZERO; call.omega.len()],
        weight: Complex::ZERO,
    };
    for (b, state, energy) in states {
        let (b, energy) = (*b, *energy);
        let (peak, resident) = held.allowances(limits)?;
        let jump = cached(&mut within, b, &mut held, || {
            jump_of(caller, call.space, blocks, b, a, peak, resident)
        })?;
        let Some(to) = jump.target(b) else {
            found.push(nothing());
            continue;
        };
        let lift = match raised {
            None => None,
            Some(raised) => {
                let (peak, resident) = held.allowances(limits)?;
                Some(cached(&mut across, b, &mut held, || {
                    jump_of(caller, call.space, blocks, b, raised, peak, resident)
                })?)
            }
        };
        // the two images must live in the same block: in different
        // blocks the correlation function is zero
        if lift.is_some_and(|lift| lift.target(b) != Some(to)) {
            found.push(nothing());
            continue;
        }
        // the source block needs its Hamiltonian to lift its vectors
        // only when it is no Fock sector
        let lifted = !matches!(blocks[b], BlockBasis::Fock(_));
        if lifted {
            hamiltonians.ensure(b, &mut held)?;
        }
        hamiltonians.ensure(to, &mut held)?;
        let source = if lifted {
            Some(hamiltonians.at(b)?)
        } else {
            None
        };
        let target = hamiltonians.at(to)?;
        let v = jump.apply(caller, state, source, target)?;
        let w = match lift {
            None => None,
            Some(lift) => Some(lift.apply(caller, state, source, target)?),
        };
        found.push(spectrum(call, target, &v, w.as_deref(), energy)?);
    }
    Ok(found)
}

/// The jump of the block at `b` as cached, built when it is the first
/// time it is asked for; what it holds is charged to the call.
///
/// # Errors
///
/// Returns the errors of `build` and `Error::CapacityExceeded` through
/// `uncountable` when the jump is not held.
fn cached<'a, 'x>(
    cache: &'x mut [Option<BlockTransition<'a>>],
    b: usize,
    held: &mut MemoryUsage,
    build: impl FnOnce() -> Result<BlockTransition<'a>, Error>,
) -> Result<&'x BlockTransition<'a>, Error> {
    if cache[b].is_none() {
        let jump = build()?;
        held.resident += jump.bytes();
        cache[b] = Some(jump);
    }
    cache[b]
        .as_ref()
        .ok_or(uncountable(held.kept.saturating_add(1)))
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
/// Returns the errors of `admitted`, of `tridiagonalize`, of the spectral
/// measure and of the eigendecomposition of the Krylov space, and
/// `Error::InvalidInput` for a square-root terminator with a line shape
/// that is not Lorentzian.
fn spectrum(
    call: &SpectrumRequest<'_>,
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
    // admitted before anything large is allocated
    admitted(
        call.budget,
        call.limits.total,
        &[(krylov, dim)],
        dense(krylov, krylov, EIGH_COPIES + 1),
        target.hamiltonian.lifted_bytes().unwrap_or(0),
    )?;
    let matvec = |x: &[Complex]| target.hamiltonian.apply(x);
    let space = tridiagonalize(dim, &matvec, v, krylov)?;
    // the line shape of the request on `x`
    let line_at = |x: f64| line(call.broadening, x);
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
                let Broadening::Lorentzian(eta) = call.broadening else {
                    return Err(Error::InvalidInput(format!(
                        "{}: the square-root terminator broadens Lorentzian, the fraction being taken at the complex energy",
                        call.caller
                    )));
                };
                call.omega
                    .iter()
                    .map(|&omega| {
                        let z = Complex::new(omega + energy, eta);
                        let g = continued(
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
                .map(|j| start * vectors.get(0, j) * on_ritz[j].conj())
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
