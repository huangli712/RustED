//
// Project : RustED
// File    : src/impurity/input.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : physical impurity input, bath discretization and output grids
//

use fir::linalg::DenseMat;

use crate::hilbert::{Charge, FactorId, Space};
use crate::operators::Expr;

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

/// The impurity problem: the hybridization function of the impurity
/// `modes`, the interaction and the thermodynamics. Select a solver
/// separately when calling `solve_impurity` or `ImpuritySolver::solve`.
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

    /// The charges of the ensemble used by `GroundStateSolver`: empty
    /// is the whole space. The other solvers ignore it.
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
