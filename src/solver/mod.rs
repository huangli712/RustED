//
// Project : RustED (风荷)
// File    : src/solver/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solvers: the full spectrum at a finite
//           temperature, the lowest eigenpairs by Lanczos, the zero
//           temperature and the superconducting impurity
//

mod dyson;
mod ground;
mod lanczos;
mod nambu;
mod problem;
mod solve;
mod spectrum;
mod superconducting;
mod types;

pub use ground::GroundStateSolver;
pub use lanczos::{LanczosReport, LanczosSolver};
pub use spectrum::FullSpectrumSolver;
pub use superconducting::{ScBath, ScImpurityInput};
pub use types::{
    BathMethod, ImpurityInput, ImpurityOutput, ImpuritySolver, ScImpurityOutput, SolverMode,
};

pub use solve::solve_impurity;
pub use superconducting::solve_sc_impurity;

pub(crate) use dyson::hybridization;

pub(crate) use superconducting::normal_path;

#[cfg(test)]
pub(crate) use dyson::dyson;
