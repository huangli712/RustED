//
// Project : RustED (风荷)
// File    : src/greens/floquet_state.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the stationary state over the Floquet states of a periodically
//           driven Hamiltonian and the options of its Green's function
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;
use crate::error::Error;
use crate::greens::floquet_modes::Modes;
use crate::hilbert::{FactorId, Sector, Space};
use crate::operators::Expr;
use crate::realtime::FloquetSpectrum;

use crate::budget::DENSE_BUDGET;
use crate::greens::floquet_modes::CALLER;

use crate::dense::eigh;
use crate::realtime::folded;

/// The stationary state the Green's function of a driven Hamiltonian is
/// taken in: the weights over the Floquet states, which the stroboscopic
/// evolution keeps.
#[derive(Clone)]
pub enum FloquetState {
    /// The state prepared before the drive, the thermal state of the
    /// undriven Hamiltonian `h0` at the inverse temperature `beta`: its
    /// diagonal in the Floquet basis,
    /// `w_A = <u_A| e^{-beta h0} |u_A> / Z`.
    Prepared {
        /// The undriven Hamiltonian, boxed: the variants would differ
        /// in size otherwise.
        h0: Box<Expr>,

        /// The inverse temperature of the state prepared.
        beta: f64,
    },

    /// The Floquet-Gibbs state at the inverse temperature `beta` over
    /// the quasi-energies in the zone
    /// `(reference - Omega / 2, reference + Omega / 2]`, the weights
    /// `e^{-beta eps~_A} / Z_F`.
    Gibbs {
        /// The center of the zone of the quasi-energies.
        reference: f64,

        /// The inverse temperature.
        beta: f64,
    },

    /// The weights over the Floquet states, in the order of the
    /// quasi-energies of `FloquetGreen::quasi`, scaled to the sum one.
    Weights(Vec<f64>),
}

/// The normalized state in the Floquet basis, its diagonal and the pairs
/// of states with a nonzero density within each multiplet.
pub(super) struct Population {
    pub(super) density: DenseMat,
    pub(super) weights: Vec<f64>,
    pub(super) pairs: Vec<(usize, usize)>,
}

impl FloquetState {
    /// Check the state before sampling the drive.
    pub(super) fn check(&self) -> Result<(), Error> {
        let inverse_temperature = |beta: &f64| -> Result<(), Error> {
            if !beta.is_finite() || *beta < 0.0 {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the inverse temperature must be finite and non-negative, got {beta}"
                )));
            }
            Ok(())
        };
        match self {
            Self::Prepared { beta, .. } => inverse_temperature(beta)?,
            Self::Gibbs { reference, beta } => {
                inverse_temperature(beta)?;
                if !reference.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "{CALLER}: the reference energy must be finite, got {reference}"
                    )));
                }
            }
            Self::Weights(given) => {
                for weight in given {
                    if !weight.is_finite() || *weight < 0.0 {
                        return Err(Error::InvalidInput(format!(
                            "{CALLER}: every weight must be finite and non-negative, got {weight}"
                        )));
                    }
                }
                let total: f64 = given.iter().sum();
                if !total.is_finite() || total <= 0.0 {
                    return Err(Error::InvalidInput(format!(
                        "{CALLER}: the weights must sum to a positive number, got {total}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Check the number of weights once the spectrum is known.
    pub(super) fn check_count(&self, dim: usize) -> Result<(), Error> {
        if let Self::Weights(given) = self
            && given.len() != dim
        {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: {} weights for {dim} Floquet states",
                given.len()
            )));
        }
        Ok(())
    }

    /// The state `rho_{AA'} = <u_A| rho |u_A'>`, block diagonal over the multiplets.
    pub(super) fn population(
        &self,
        space: &Space,
        all: &Sector,
        found: &FloquetSpectrum,
        modes: &Modes,
    ) -> Result<Population, Error> {
        let dim = found.states.nrows();
        let mut density = DenseMat::zeros(dim);
        match self {
            Self::Prepared { h0, beta } => {
                let (levels, vectors) = eigh(&h0.assemble(space, all, all, 0.0)?)?;
                let lowest = levels.iter().cloned().fold(f64::INFINITY, f64::min);
                // `[l, A]` is `<l|u_A>`
                let overlaps = vectors.adjoint().matmul(&found.states);
                for (a, &multiplet) in modes.multiplets.iter().enumerate() {
                    for b in modes.members(multiplet) {
                        let mut sum = Complex::ZERO;
                        for (l, &e) in levels.iter().enumerate() {
                            sum += Complex::from((-beta * (e - lowest)).exp())
                                * overlaps.get(l, a).conj()
                                * overlaps.get(l, b);
                        }
                        density.set(a, b, sum);
                    }
                }
            }
            Self::Gibbs { reference, beta } => {
                // The common reference cancels in the Boltzmann factors.
                let zone: Vec<f64> = found
                    .energies
                    .iter()
                    .map(|&eps| folded(eps - reference, modes.ohm))
                    .collect();
                let lowest = zone.iter().cloned().fold(f64::INFINITY, f64::min);
                for (a, &e) in zone.iter().enumerate() {
                    density.set(a, a, Complex::from((-beta * (e - lowest)).exp()));
                }
            }
            Self::Weights(given) => {
                let total: f64 = given.iter().sum();
                for (a, &weight) in given.iter().enumerate() {
                    density.set(a, a, Complex::from(weight / total));
                }
            }
        }
        let total: f64 = (0..dim).map(|a| density.get(a, a).re).sum();
        density = density.scaled(Complex::from(1.0 / total));
        let weights = (0..dim).map(|a| density.get(a, a).re).collect();
        let mut pairs = Vec::new();
        for (a, &multiplet) in modes.multiplets.iter().enumerate() {
            for b in modes.members(multiplet) {
                if density.get(a, b) != Complex::ZERO {
                    pairs.push((a, b));
                }
            }
        }
        Ok(Population {
            density,
            weights,
            pairs,
        })
    }
}

/// The options of the Floquet Green's function.
#[derive(Clone, Debug)]
pub struct FloquetGreenOpts {
    /// The modes whose annihilation operators are resolved.
    pub modes: Vec<FactorId>,

    /// The largest photon index of the micromotion resolved, on either
    /// side of the dominant Fourier component of every Floquet mode.
    pub photons: usize,

    /// The budget of the matrices held, in bytes.
    pub budget: usize,
}

impl Default for FloquetGreenOpts {
    /// No mode, four photons on either side, the dense budget.
    fn default() -> Self {
        Self {
            modes: Vec::new(),
            photons: 4,
            budget: DENSE_BUDGET,
        }
    }
}
