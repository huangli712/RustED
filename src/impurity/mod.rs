//
// Project : RustED (风荷)
// File    : src/impurity/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solvers: the full spectrum at a finite
//           temperature, the lowest eigenpairs by Lanczos and the zero
//           temperature
//

mod correlators;
mod dispatch;
mod dyson;
mod full_spectrum;
mod ground;
mod input;
mod lanczos;
mod lanczos_types;
mod problem;
mod sectors;
mod solver;
mod starts;

pub use dispatch::SolverMode;
pub use full_spectrum::FullSpectrumSolver;
pub use ground::GroundStateSolver;
pub use input::{BathMethod, ImpurityInput};
pub use lanczos_types::{LanczosReport, LanczosSolver};
pub use problem::ImpurityProblem;
pub use solver::{ImpurityOutput, ImpuritySolver};

pub use dispatch::solve_impurity;
pub use problem::impurity_problem;

pub(crate) use dyson::hybridization;

#[cfg(test)]
pub(crate) use dyson::dyson;
