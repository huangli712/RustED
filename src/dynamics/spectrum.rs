//
// Project : RustED (风荷)
// File    : src/dynamics/spectrum.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical correlation function on a grid of frequencies,
//           the result shared by its entries
//

use fir::complex::Complex;

use crate::sampling::SampleEstimate;

/// A dynamical correlation function on a grid of frequencies.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicalSpectrum {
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
