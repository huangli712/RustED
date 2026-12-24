//
// Project : RustED (风荷)
// File    : src/xray/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options of the X-ray spectra
//

use crate::lineshape::{Broadening, LineWidth};

/// The options of a RIXS spectrum.
#[derive(Clone, Debug)]
pub struct RixsOpts {
    /// The incident photon energies, at least one.
    pub omega_in: Vec<f64>,

    /// The energy losses, at least one.
    pub loss: Vec<f64>,

    /// The energy added to the excitation energies `E_n - E_m` of the
    /// intermediate states, as in `XasOpts`; it cancels in the energy
    /// loss.
    pub edge: f64,

    /// The half width `gamma_h` of the Lorentzian of the lifetime of
    /// the core hole.
    pub gamma_h: f64,

    /// The initial states of a population below it are left out.
    pub cutoff: f64,

    /// The line shape of the lifetime of the final states, of unit
    /// integral.
    pub broadening: Broadening,

    /// Whether every line takes the width of the broadening, or the
    /// Lorentzian half width a table gives at its energy loss.
    pub width: LineWidth,

    /// Whether the elastic channel is kept.
    pub elastic: bool,

    /// A final state of an excitation energy `E_f - E_m` of at most
    /// this amount is elastic; the channel is dropped by `elastic`.
    pub elastic_tolerance: f64,
}

impl RixsOpts {
    /// The options with the `width` of the lines.
    pub fn width(mut self, width: LineWidth) -> Self {
        self.width = width;
        self
    }
}
