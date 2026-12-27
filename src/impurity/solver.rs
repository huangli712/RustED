//
// Project : RustED (风荷)
// File    : src/impurity/solver.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver interface, its modes, bath discretization,
//           input and output
//

use fir::linalg::DenseMat;

use crate::bath::{ChainBath, MatrixStarBath};
use crate::error::Error;
use crate::greens::SingleParticleGreen;
use crate::hilbert::{Charge, FactorId, Space};
use crate::operators::Expr;
use crate::thermal::ThermalState;

/// The mode of an impurity solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SolverMode {
    /// The finite-temperature full spectrum of the Hamiltonian of the
    /// impurity and of its bath.
    FullSpectrum,

    /// The zero temperature of the ensemble of the input, by Lanczos
    /// continued fractions from its ground state.
    GroundState,

    /// The finite temperature on the lowest eigenpairs of the blocks,
    /// found by Lanczos, the resolvents by the Arnoldi factorizations of
    /// the shifted Krylov spaces: `LanczosSolver`.
    Lanczos,
}

/// How the bath of the impurity modes is discretized.
#[derive(Clone, Debug)]
pub enum BathMethod<'a> {
    /// The positive measure on the grid of the input closest to the
    /// hybridization data.
    Grid,

    /// The star bath of every impurity mode, given directly: the
    /// `(energy, weight)` of its levels, one list per mode in the order
    /// of `modes`, an empty list for a mode without bath. The values of
    /// the hybridization data of the input are not read, their number
    /// of Matsubara indices sets the points of the output; the Weiss
    /// field in the self-energy is the one of this bath.
    Star(&'a [Vec<(f64, f64)>]),

    /// The star bath of a hybridization with off-diagonal elements,
    /// given directly: the `(energy, weight)` of its levels, the weights
    /// Hermitian positive semidefinite matrices over the modes. The
    /// values of the hybridization data are not read either; the
    /// imaginary-time data must be empty.
    MatrixStar(&'a [(f64, DenseMat)]),
}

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

/// The impurity problem: the hybridization function of the impurity
/// `modes`, the interaction and the thermodynamics.
#[derive(Clone)]
pub struct ImpurityInput<'a> {
    /// The space of the impurity: the factors of the `modes` and of the
    /// interaction.
    pub space: &'a Space,

    /// The impurity modes, the spin orbitals `a` of `Delta_ab` and of
    /// `G_ab`.
    pub modes: &'a [FactorId],

    /// `Delta_ab(i omega_n)`, one matrix per Matsubara index `n`, from
    /// `omega_0 = pi / beta` up. With `BathMethod::Star` only their
    /// number sets the Matsubara points of the output, the values are
    /// not read.
    pub delta_iw: &'a [DenseMat],

    /// `Delta_ab(tau_j)` on the imaginary-time points `taus`: when not
    /// empty, the bath is discretized from the imaginary time instead
    /// of the Matsubara axis. The kernel resolves bath levels within a
    /// few `1 / beta` of the chemical potential only; take the Matsubara
    /// axis for the others.
    pub delta_tau: &'a [DenseMat],

    /// The imaginary-time points of `delta_tau`, strictly inside
    /// `(0, beta)`.
    pub taus: &'a [f64],

    /// The energy grid of the bath discretization of `BathMethod::Grid`.
    pub grid: &'a [f64],

    /// The inverse temperature.
    pub beta: f64,

    /// The chemical potential: `G_0^{-1} = i omega + mu - Delta`.
    pub mu: f64,

    /// The impurity Hamiltonian without the term `- mu N` and without
    /// the bath. Its one-body part ends up in the self-energy.
    pub h_int: Expr,

    /// The mode of the solver.
    pub mode: SolverMode,

    /// The charges of the ensemble whose ground state `SolverMode::GroundState`
    /// takes: empty is the whole space. The other modes ignore it.
    pub ensemble: &'a [Charge],

    /// How the bath of the impurity modes is discretized.
    pub bath: BathMethod<'a>,

    /// The real frequencies `omega` of the retarded Green's function of
    /// the output: empty for none.
    pub omega: &'a [f64],

    /// The broadening `eta` of the retarded Green's function, finite and
    /// positive when `omega` is not empty.
    pub eta: f64,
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
    /// `SolverMode::FullSpectrum`.
    pub lehmann: Option<SingleParticleGreen>,

    /// The thermal state of the impurity and of its bath: the
    /// thermodynamics, the occupations, `d`, `expectation` of any operator
    /// and the origin of the correlators of `correlation`. `None` outside
    /// `SolverMode::FullSpectrum`.
    pub thermal: Option<ThermalState>,
}
