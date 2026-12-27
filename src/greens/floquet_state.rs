//
// Project : RustED (风荷)
// File    : src/greens/floquet_state.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the stationary state over the Floquet states of a periodically
//           driven Hamiltonian and the options of its Green's function
//

use crate::hilbert::FactorId;
use crate::operators::Expr;

use crate::budget::DENSE_BUDGET;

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
