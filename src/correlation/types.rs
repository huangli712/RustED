//
// Project : RustED (风荷)
// File    : src/correlation/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options and the result types of the correlation functions
//

use crate::basis::FactorId;
use crate::correlation::pair::TwoParticleModes;
use crate::lineshape::Broadening;
use crate::ops::Expr;

use crate::budget::{DENSE_BUDGET, VECTOR_BUDGET};

/// The options of `dynamics_thermal`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsThermalOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The line shape every spectral line is broadened with, of unit
    /// integral.
    pub broadening: Broadening,
    /// Start vectors per block. A block of fewer than two gives no
    /// standard error.
    pub samples: usize,

    /// Seed of the pseudo-random generator of the start vectors.
    pub seed: u64,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors of the start vectors handled at the same time, as
    /// `FtlmOpts::budget`.
    pub budget: usize,
}

impl Default for DynamicsThermalOpts {
    /// Three hundred Krylov vectors, the Lorentzian of half width `0.1`,
    /// twenty start vectors, the seed `1` and the budget of the vectors.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: Broadening::Lorentzian(0.1),
            samples: 20,
            seed: 1,
            budget: VECTOR_BUDGET,
        }
    }
}

/// The settings of the two-particle Green's functions.
#[derive(Clone, Debug)]
pub struct TwoParticleOpts {
    /// The channels `(i, j, k, l)`.
    pub channels: Vec<TwoParticleModes>,

    /// Maximal memory of the candidate chains of one channel, in bytes.
    pub budget: usize,
}

impl Default for TwoParticleOpts {
    /// No channel and the default budget `DENSE_BUDGET`.
    fn default() -> TwoParticleOpts {
        TwoParticleOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
        }
    }
}

/// The settings of a three-point susceptibility.
#[derive(Clone, Debug)]
pub struct ThreePointOpts {
    /// The modes of `c^dag_1`, `c_2`, `c^dag_3` and `c_4`, in the order
    /// of the definition of `ThreePoint`.
    pub modes: (FactorId, FactorId, FactorId, FactorId),

    /// Maximal memory of the chains of one region, in bytes.
    pub budget: usize,
}

impl ThreePointOpts {
    /// The settings of the susceptibility of the `modes`, with the
    /// default budget `DENSE_BUDGET`.
    pub fn new(modes: (FactorId, FactorId, FactorId, FactorId)) -> ThreePointOpts {
        ThreePointOpts {
            modes,
            budget: DENSE_BUDGET,
        }
    }
}

/// The settings of full vertices.
#[derive(Clone, Debug)]
pub struct VertexOpts {
    /// The channels `(i, j, k, l)`.
    pub channels: Vec<TwoParticleModes>,

    /// Maximal memory of the candidate chains of one channel, in bytes.
    pub budget: usize,
}

impl Default for VertexOpts {
    /// No channel and the default budget `DENSE_BUDGET`.
    fn default() -> VertexOpts {
        VertexOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
        }
    }
}

/// The settings of the Green's functions of several imaginary times.
#[derive(Clone, Debug)]
pub struct MultiTimeOpts {
    /// Maximal memory of the chains of one ordering, in bytes.
    pub budget: usize,
}

impl Default for MultiTimeOpts {
    /// The default budget `DENSE_BUDGET`.
    fn default() -> MultiTimeOpts {
        MultiTimeOpts {
            budget: DENSE_BUDGET,
        }
    }
}

/// The response functions of the first, the second and the third order
/// in the time domain, the real parts.
#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearResponse {
    /// `R^{(1)}(g)`, one value per interval of the `first`.
    pub first: Vec<f64>,

    /// `R^{(2)}(g_1, g_2)`, one value per pair of intervals of the
    /// `second`.
    pub second: Vec<f64>,

    /// `R^{(3)}(g_1, g_2, g_3)`, one value per triple of intervals of
    /// the `third`.
    pub third: Vec<f64>,
}
use fir::complex::Complex;

/// The options of the evolution of a state.
#[derive(Clone)]
pub struct StateOpts {
    /// The single-time observables, measured on every recorded step:
    /// operators that stay in the block, a Fock sector or a projection.
    pub observables: Vec<Expr>,

    /// The factors of a subsystem: given, the entanglement entropy of
    /// the subsystem is computed on every recorded step.
    pub system: Option<Vec<FactorId>>,

    /// The largest number of Krylov vectors of a step, given to
    /// `exp_iht`: `0` leaves it to its certificate.
    pub krylov: usize,

    /// The relative error every step is certified to by `exp_iht`,
    /// `1e-12` by default. Its certificate carries a rounding margin
    /// that grows with the number of vectors, with the length of the
    /// step and with the width of the spectrum: with `krylov` left to
    /// the certificate, a step whose length times the width of the
    /// spectrum is above `2.2` is certified on the default tolerance
    /// with `16` vectors alone, and the evolution then ends in
    /// `Error::NotConverged` unless the tolerance is larger or the
    /// steps shorter.
    pub tolerance: f64,

    /// The state vector is recorded on every recorded step too:
    /// `StateTrajectory::states` then holds the state of each of them in
    /// the basis of the block, `16` bytes per amplitude, and is empty
    /// otherwise.
    pub keep_state: bool,
}

impl Default for StateOpts {
    /// No observable, no subsystem, the state not recorded, the basis
    /// left to the certificate and the tolerance of `exp_iht`.
    fn default() -> Self {
        StateOpts {
            observables: Vec::new(),
            system: None,
            krylov: 0,
            tolerance: 1e-12,
            keep_state: false,
        }
    }
}

/// The evolution of a state: what was recorded on the way.
#[derive(Clone, Debug)]
pub struct StateTrajectory {
    /// The times of the recorded steps, `k dt` at the step `k`: the
    /// step `0` and then every `stride` steps.
    pub times: Vec<f64>,

    /// `expectations[o][k]`, the expectation value of the observable
    /// `o` on the recorded step `k`.
    pub expectations: Vec<Vec<Complex>>,

    /// `entropies[k]`, the entanglement entropy of the subsystem on the
    /// recorded step `k`: empty without a subsystem.
    pub entropies: Vec<f64>,

    /// `states[k]`, the state vector on the recorded step `k`, in the
    /// basis of the block: empty unless `StateOpts::keep_state` is set.
    pub states: Vec<Vec<Complex>>,

    /// The largest difference of the norm of the state from that of
    /// the start over the steps, the diagnostic of `exp_iht`.
    pub norm_error: f64,

    /// `|<H>_final - <H>_initial|` under the constant Hamiltonian of
    /// `evolve_quench`, which conserves it: zero from `evolve_state`.
    pub energy_error: f64,
}
