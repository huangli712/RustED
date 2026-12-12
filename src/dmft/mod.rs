//
// Project : RustED (风荷)
// File    : src/dmft/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dynamical mean-field theory: the bath discretization, the
//           impurity solvers and the self-consistency loop
//

mod bath_discretize;
mod bath_fit;
mod bath_nambu;
mod bath_symmetry;
mod bethe;
mod bethe_sc;
mod solver;
mod solver_lanczos;
mod solver_sc;
mod solver_t0;

pub use bath_discretize::{Bath, MatrixBath};
pub use bath_fit::{BathFit, BathFitOpts, FitStatus};
pub use bath_symmetry::{GroupAction, Permutation};
pub use bethe::{DmftHistory, DmftOpts, DmftStep, Matrices};
pub use bethe_sc::{ScDmftOpts, ScDmftResult, ScDmftStep};
pub use solver::{
    BathMethod, FullSpectrum, ImpurityInput, ImpurityOutput, ImpuritySolver, SolverMode,
};
pub use solver_lanczos::{LanczosReport, LanczosSolver};
pub use solver_sc::{ScBath, ScImpurityInput, ScImpurityOutput};
pub use solver_t0::GroundState;

pub use bath_discretize::{fit_imtime, fit_matrix, fit_matsubara, uniform_grid};
pub use bath_fit::{fit_star, refine_star};
pub use bath_symmetry::{break_symmetry, symmetrize};
pub use bethe::{bethe_delta, bethe_dmft, bethe_g};
pub use bethe_sc::bethe_sc_dmft;
pub use solver::solve_impurity;
