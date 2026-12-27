//
// Project : RustED (风荷)
// File    : src/dynamics/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical correlation function on a grid of frequencies,
//           the result shared by its entries
//

use fir::complex::Complex;

use crate::lineshape::Broadening;
use crate::sampling::SampleEstimate;

use crate::budget::VECTOR_BUDGET;

/// A dynamical correlation function on a grid of frequencies.
#[derive(Clone, Debug, PartialEq)]
pub struct Dynamics {
    /// The frequencies, in the order given.
    pub omega: Vec<f64>,

    /// `value[k][w]`: the correlation function of the `k`-th inverse
    /// temperature, one row for `dynamics_zero`, at `omega[w]`.
    pub value: Vec<Vec<Complex>>,

    /// `error[k][w]`: the standard error of `value[k][w]`, zero when no
    /// random start vector enters the trace.
    pub error: Vec<Vec<f64>>,

    /// `norm[k]`: the integral of the unbroadened spectrum of the `k`-th
    /// inverse temperature, `sum_n p_n <n|b a|n>` over the states the
    /// trace runs, with its standard error.
    pub norm: Vec<SampleEstimate>,
}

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
