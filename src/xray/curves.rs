//
// Project : RustED (风荷)
// File    : src/xray/curves.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : X-ray curves on energy grids
//

/// A spectrum on a grid of energies.
#[derive(Clone, Debug, PartialEq)]
pub struct SpectralCurve {
    /// The energies of the grid, as they were given.
    pub omega: Vec<f64>,

    /// The intensity at each energy of the grid.
    pub intensity: Vec<f64>,
}

/// A spectrum on a grid of incident energies and energy losses.
#[derive(Clone, Debug, PartialEq)]
pub struct SpectralCurve2D {
    /// The incident photon energies, as they were given.
    pub omega_in: Vec<f64>,

    /// The energy losses, the incident energy minus the outgoing one,
    /// as they were given.
    pub loss: Vec<f64>,

    /// The intensity `intensity[i][j]` at the incident energy
    /// `omega_in[i]` and the energy loss `loss[j]`.
    pub intensity: Vec<Vec<f64>>,
}
