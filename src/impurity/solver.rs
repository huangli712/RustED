//
// Project : RustED (风荷)
// File    : src/impurity/solver.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver protocol and its results
//

use fir::linalg::DenseMat;

use crate::bath::{ChainBath, MatrixStarBath};
use crate::error::Error;
use crate::greens::SingleParticleGreen;
use crate::impurity::input::ImpurityInput;
use crate::thermal::ThermalState;

/// An impurity solver.
pub trait ImpuritySolver {
    /// The solution of the impurity `input`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an input the solver cannot
    /// use, and the errors of the bath discretization and of the
    /// diagonalization.
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error>;
}

/// The solution of an impurity problem on the Matsubara axis.
#[derive(Clone, Debug)]
pub struct ImpurityOutput {
    /// `G_ab(i omega_n)`, one matrix per Matsubara index of the input.
    pub g_iw: Vec<DenseMat>,

    /// The self-energy `Sigma_ab(i omega_n) = G_0^{-1} - G^{-1}` with
    /// `G_0^{-1} = i omega_n + mu - Delta`.
    pub sigma_iw: Vec<DenseMat>,

    /// The occupations `<n_a>` of the impurity modes.
    pub occupations: Vec<f64>,

    /// The chain bath of every impurity mode, `None` where its
    /// hybridization vanishes; empty for a hybridization with
    /// off-diagonal elements, whose bath is `matrix_bath`.
    pub baths: Vec<Option<ChainBath>>,

    /// The star bath of a hybridization with off-diagonal elements,
    /// `None` for one diagonal in the modes.
    pub matrix_bath: Option<MatrixStarBath>,

    /// The retarded Green's function `G^R_ab(omega + i eta)`, one matrix
    /// per frequency of the input, empty without any.
    pub g_omega: Vec<DenseMat>,

    /// The spectral function `A_ab(omega) = -Im G^R_ab(omega + i eta) / pi`.
    pub a_omega: Vec<DenseMat>,

    /// The retarded self-energy
    /// `Sigma^R_ab(omega + i eta) = G_0^{-1} - G^{-1}` with
    /// `G_0^{-1} = omega + i eta + mu - Delta`, the hybridization function
    /// of the bath the impurity saw.
    pub sigma_omega: Vec<DenseMat>,

    /// The Lehmann representation of `G_ab` of every pair of impurity
    /// modes, without pruning: `tau` on any grid, and through
    /// `term_list` with the pairs of `modes` as the channels, `imfreq`,
    /// `retarded` and the spectral function on any points. `None` outside
    /// `FullSpectrumSolver`.
    pub lehmann: Option<SingleParticleGreen>,

    /// The thermal state of the impurity and of its bath: the
    /// thermodynamics, the occupations, `d`, `expectation` of any operator
    /// and the origin of the correlators of `correlation`. `None` outside
    /// `FullSpectrumSolver`.
    pub thermal: Option<ThermalState>,
}
