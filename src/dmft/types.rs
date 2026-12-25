//
// Project : RustED (风荷)
// File    : src/dmft/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the types of the dynamical mean-field loop: a step, its
//           history and the options
//

use fir::linalg::DenseMat;

/// One iteration of the loop: its four lists of matrices of one shape,
/// an occupation for every row of their matrices, and a finite residual
/// and bath discretization error.
#[derive(Clone, Debug, PartialEq)]
pub struct DmftStep {
    /// The Weiss field `Delta(i omega_n)` the impurity was solved with,
    /// as `hybridization` reports it: the hybridization function of the
    /// bath of a `Star` or `MatrixStar` method, the data of the input for
    /// any other one, whose discretized bath is fitted to that data and
    /// stands for it.
    pub weiss: Vec<DenseMat>,

    /// The Green's function `G(i omega_n)` of the impurity.
    pub g: Vec<DenseMat>,

    /// The self-energy `Sigma(i omega_n)`.
    pub sigma: Vec<DenseMat>,

    /// The occupations of the impurity modes.
    pub occupations: Vec<f64>,

    /// The Weiss field of the Bethe lattice for the next iteration,
    /// `t^2 G`.
    pub new_weiss: Vec<DenseMat>,

    /// The relative change of the Weiss field,
    /// `max |t^2 G - Delta| / (1 + |Delta|)`.
    pub residual: f64,

    /// The largest residual of the bath discretizations of the
    /// iteration.
    pub bath: f64,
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
