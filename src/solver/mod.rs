//
// Project : RustED (风荷)
// File    : src/solver/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solvers: the full spectrum at a finite
//           temperature, the lowest eigenpairs by Lanczos, the zero
//           temperature and the superconducting impurity
//

mod dyson;
mod full_spectrum;
mod ground_state;
mod lanczos_solver;
mod problem;
mod sc_nambu;
mod spectrum;
mod superconducting;
mod types;

pub use full_spectrum::FullSpectrumSolver;
pub use ground_state::GroundStateSolver;
pub use lanczos_solver::{LanczosReport, LanczosSolver};
pub use superconducting::{ScBath, ScImpurityInput};
pub use types::{
    BathMethod, ImpurityInput, ImpurityOutput, ImpuritySolver, ScImpurityOutput, SolverMode,
};

pub use spectrum::solve_impurity;
pub use superconducting::solve_sc_impurity;

pub(crate) use dyson::hybridization;

pub(crate) use superconducting::normal_path;

#[cfg(test)]
pub(crate) use dyson::dyson;
