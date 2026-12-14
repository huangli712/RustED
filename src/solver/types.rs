//
// Project : RustED (风荷)
// File    : src/solver/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the interface of the impurity solvers: the input, the output,
//           the mode and the trait
//

use crate::basis::{Charge, FactorId, Space};
use crate::bath::{Bath, MatrixBath};
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::Expr;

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

    /// This many free bath levels per mode, their energies and weights
    /// fitted to the Matsubara data by `fit_star` from the measure of
    /// `Grid`. The imaginary-time data cannot be fitted that way.
    Fitted(usize),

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
    MatrixStar(&'a [(f64, Matrix)]),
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
    pub delta_iw: &'a [Matrix],

    /// `Delta_ab(tau_j)` on the imaginary-time points `taus`: when not
    /// empty, the bath is discretized from the imaginary time instead
    /// of the Matsubara axis. The kernel resolves bath levels within a
    /// few `1 / beta` of the chemical potential only; take the Matsubara
    /// axis for the others.
    pub delta_tau: &'a [Matrix],

    /// The imaginary-time points of `delta_tau`, strictly inside
    /// `(0, beta)`.
    pub taus: &'a [f64],

    /// The energy grid of the bath discretization of `BathMethod::Grid`
    /// and of the start of `BathMethod::Fitted`.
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
    pub g_iw: Vec<Matrix>,

    /// The self-energy `Sigma_ab(i omega_n) = G_0^{-1} - G^{-1}` with
    /// `G_0^{-1} = i omega_n + mu - Delta`.
    pub sigma_iw: Vec<Matrix>,

    /// The occupations `<n_a>` of the impurity modes.
    pub occupations: Vec<f64>,

    /// The chain bath of every impurity mode, `None` where its
    /// hybridization vanishes; empty for a hybridization with
    /// off-diagonal elements, whose bath is `matrix_bath`.
    pub baths: Vec<Option<Bath>>,

    /// The star bath of a hybridization with off-diagonal elements,
    /// `None` for one diagonal in the modes.
    pub matrix_bath: Option<MatrixBath>,

    /// The retarded Green's function `G^R_ab(omega + i eta)`, one matrix
    /// per frequency of the input, empty without any.
    pub g_omega: Vec<Matrix>,

    /// The spectral function `A_ab(omega) = -Im G^R_ab(omega + i eta) / pi`.
    pub a_omega: Vec<Matrix>,

    /// The retarded self-energy
    /// `Sigma^R_ab(omega + i eta) = G_0^{-1} - G^{-1}` with
    /// `G_0^{-1} = omega + i eta + mu - Delta`, the hybridization function
    /// of the bath the impurity saw.
    pub sigma_omega: Vec<Matrix>,
}

/// The solution of a superconducting impurity problem on the Matsubara
/// axis.
#[derive(Clone, Debug)]
pub struct ScImpurityOutput {
    /// The normal component: `G_ab` and `Sigma_ab` are the particle
    /// blocks of the Nambu functions, with the occupations and the
    /// retarded Green's function with its spectral function. On the
    /// superconducting path `baths` is empty, `matrix_bath` is `None`
    /// and the retarded self-energy is empty: it would need the Nambu
    /// function on the real axis.
    pub normal: ImpurityOutput,

    /// `G_N(i omega_n) = [[G, F], [-F*, -G*]]`, the Green's function of
    /// the Nambu spinor `-<T Psi Psi^dag>`, one `2n x 2n` matrix per
    /// Matsubara index.
    pub g_nambu_iw: Vec<Matrix>,

    /// `Sigma_N(i omega_n) = (i omega_n + mu tau_z - Delta_N) - G_N^{-1}`
    /// with the hybridization function of the bath actually used: the
    /// convention of `ImpurityOutput::sigma_iw`, whose particle block it
    /// carries.
    pub sigma_nambu_iw: Vec<Matrix>,

    /// The Nambu star bath actually used: the `(energy, residue)` of its
    /// positive levels, ascending.
    pub(super) bath: Vec<(f64, Matrix)>,

    /// The largest deviation of the hybridization function of that bath
    /// from the data on the Matsubara axis; of the bath discretization
    /// of the normal path there; `0` for a bath given directly.
    pub(super) bath_residual: f64,
}

impl ScImpurityOutput {
    /// The Nambu star bath actually used: the `(energy, residue)` of its
    /// positive levels, ascending.
    pub fn bath(&self) -> &[(f64, Matrix)] {
        &self.bath
    }

    /// The largest deviation of the hybridization function of that bath
    /// from the data on the Matsubara axis; of the bath discretization of
    /// the normal path there; `0` for a bath given directly.
    pub fn bath_residual(&self) -> f64 {
        self.bath_residual
    }
}
