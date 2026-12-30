//
// Project : RustED (风荷)
// File    : src/impurity/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solvers: the full spectrum at a finite
//           temperature, the lowest eigenpairs and the zero
//           temperature
//

mod bath;
mod dispatch;
mod dyson;
mod ground;
mod input;
mod low;
mod neighbour;
mod output;
mod problem;
mod resolvent;
mod solver;
mod spectral;
mod spectrum;
mod starts;

pub use bath::ImpurityBath;
pub use dispatch::SolverMode;
pub use ground::GroundStateSolver;
pub use input::{BathMethod, ImpurityInput};
pub use low::LowEnergySolver;
pub use output::{ImpurityOutput, LowEnergyReport};
pub use problem::ImpurityProblem;
pub use solver::ImpuritySolver;
pub use spectrum::FullSpectrumSolver;

pub use dispatch::solve_impurity;
pub use problem::impurity_problem;

pub(crate) use output::check_matrices;
