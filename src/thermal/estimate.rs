//
// Project : RustED (风荷)
// File    : src/thermal/estimate.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : thermodynamic estimates shared by the finite-temperature
//           and low-temperature Lanczos methods
//

use crate::sampling::SampleEstimate;

/// The thermodynamic sums and the expectation values at one inverse
/// temperature, by `ftlm` or `ltlm`.
#[derive(Clone, Debug, PartialEq)]
pub struct ThermodynamicEstimate {
    /// The inverse temperature.
    pub beta: f64,

    /// The reference of the shifted sums, `E_min`: the lowest energy of
    /// the enumerated low states, or the lowest Ritz value met without
    /// an enumeration.
    pub emin: f64,

    /// `Z e^{beta E_min}`: the partition function on the scale of the
    /// reference.
    pub partition: SampleEstimate,

    /// The internal energy `E = -d ln Z / d beta`.
    pub energy: SampleEstimate,

    /// The free energy `F = -ln Z / beta`; `None` at `beta = 0`.
    pub free: Option<SampleEstimate>,

    /// The entropy `S = ln Z + beta E`, in units of `k_B`.
    pub entropy: SampleEstimate,

    /// The heat capacity `C = beta^2 (<E^2> - <E>^2)`, in units of
    /// `k_B`.
    pub heat: SampleEstimate,

    /// `<O>` of every observable, in the order they are given.
    pub observables: Vec<SampleEstimate>,
}
