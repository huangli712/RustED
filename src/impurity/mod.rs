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
mod full_spectrum;
mod ground;
mod input;
mod low_energy;
mod low_energy_options;
mod neighbour_sectors;
mod output;
mod problem;
mod resolvent_green;
mod solver;
mod spectral_matrix;
mod starts;

pub use bath::ImpurityBath;
pub use dispatch::SolverMode;
pub use full_spectrum::FullSpectrumSolver;
pub use ground::GroundStateSolver;
pub use input::{BathMethod, ImpurityInput};
pub use low_energy_options::{LowEnergyReport, LowEnergySolver};
pub use output::ImpurityOutput;
pub use problem::ImpurityProblem;
pub use solver::ImpuritySolver;

pub use dispatch::solve_impurity;
pub use problem::impurity_problem;

pub(crate) use output::check_matrices;

#[cfg(test)]
pub(crate) use dyson::dyson;
