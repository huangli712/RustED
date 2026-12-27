//
// Project : RustED (风荷)
// File    : src/dmft/iteration.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the steps, history and settings of the dynamical mean-field loop
//

use fir::linalg::DenseMat;

use crate::impurity::LowEnergyReport;

/// One iteration of the loop: its four lists of matrices of one shape,
/// an occupation for every row of their matrices, and a finite residual
/// and bath discretization error.
#[derive(Clone, Debug, PartialEq)]
pub struct DmftStep {
    /// The target `Delta(i omega_n)` before mixing. For a fixed star,
    /// the supplied levels define this field instead of the unused data.
    pub input_delta: Vec<DenseMat>,

    /// The Green's function `G(i omega_n)` of the impurity.
    pub g: Vec<DenseMat>,

    /// The self-energy `Sigma(i omega_n)`.
    pub sigma: Vec<DenseMat>,

    /// The occupations of the impurity modes.
    pub occupations: Vec<f64>,

    /// The Bethe candidate `t^2 G`, before mixing with `input_delta`.
    pub candidate_delta: Vec<DenseMat>,

    /// The relative change of the Weiss field,
    /// `max |t^2 G - Delta| / (1 + |Delta|)`.
    pub residual: f64,

    /// The largest residual of the bath discretizations of the
    /// iteration.
    pub bath_residual: f64,

    /// The diagnostics of the low-energy solve at this iteration, if any.
    pub low_energy_report: Option<LowEnergyReport>,
}

/// The history of a loop.
#[derive(Clone, Debug, PartialEq)]
pub struct DmftHistory {
    /// The iterations, in order.
    pub steps: Vec<DmftStep>,

    /// Whether the loop ended within the tolerance.
    pub converged: bool,
}

/// The settings of the loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DmftOpts {
    /// Maximal number of iterations.
    pub max_iter: usize,

    /// The loop ends once the relative change of the Weiss field per
    /// iteration is below this value.
    pub tolerance: f64,

    /// Weight of the new Weiss field `t^2 G` in the update, the old
    /// one keeping `1 - mixing`.
    pub mixing: f64,

    /// The number of earlier iterations the Broyden mixing remembers:
    /// `0` mixes linearly.
    pub memory: usize,
}

impl DmftOpts {
    /// The default settings: `200` iterations, the tolerance `1e-10`,
    /// no mixing.
    pub fn new() -> DmftOpts {
        DmftOpts {
            max_iter: 200,
            tolerance: 1e-10,
            mixing: 1.0,
            memory: 0,
        }
    }
}

impl Default for DmftOpts {
    /// The default settings.
    fn default() -> DmftOpts {
        DmftOpts::new()
    }
}
