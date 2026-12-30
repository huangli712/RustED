//
// Project : RustED (风荷)
// File    : src/dynamics/spectrum.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical correlation function on a grid of frequencies,
//           the result shared by its entries
//

use fir::complex::Complex;

use crate::diagonalization::ThermalTruncation;
use crate::error::Error;
use crate::sampling::SampleEstimate;

/// A dynamical correlation function on a grid of frequencies.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicalSpectrum {
    /// The frequencies, in the order given.
    pub omega: Vec<f64>,

    /// `value[k][w]`: the correlation function of the `k`-th inverse
    /// temperature, one row for `dynamics_zero`, at `omega[w]`.
    pub value: Vec<Vec<Complex>>,

    /// `sampling_error[k][w]`: the larger standard error of the two parts
    /// of `value[k][w]`, zero when no random start vector enters the trace.
    pub sampling_error: Vec<Vec<f64>>,

    /// `integrated_weight[k]`: the real part of the unbroadened integral
    /// `sum_n p_n <n|b a|n>` at inverse temperature `k`, with its sampling
    /// error. For a self-correlation `b = a^dag`.
    pub integrated_weight: Vec<SampleEstimate>,

    /// One retained-state diagnostic per inverse temperature for `dynamics_low`,
    /// in input order. Empty for ground-state and sampled spectra.
    pub truncation: Vec<ThermalTruncation>,
}

impl DynamicalSpectrum {
    /// Reject overflow of a spectral mean, including the equal-time weight.
    pub(super) fn checked_means(self, caller: &str) -> Result<Self, Error> {
        if self.value.iter().flatten().any(|x| !x.is_finite())
            || self
                .integrated_weight
                .iter()
                .any(|weight| !weight.mean.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "{caller}: the spectral mean is not finite"
            )));
        }
        Ok(self)
    }
}
