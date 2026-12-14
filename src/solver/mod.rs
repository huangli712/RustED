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
mod lanczos;
mod problem;
mod sc;
mod sc_nambu;
mod spectrum;
mod t0;
mod types;

pub use full_spectrum::FullSpectrumSolver;
pub use lanczos::{LanczosReport, LanczosSolver};
pub use sc::{ScBath, ScImpurityInput};
pub use t0::GroundStateSolver;
pub use types::{
    BathMethod, ImpurityInput, ImpurityOutput, ImpuritySolver, ScImpurityOutput, SolverMode,
};

pub use sc::solve_sc_impurity;
pub use spectrum::solve_impurity;

pub(crate) use dyson::hybridization;

pub(crate) use sc::normal_path;

#[cfg(test)]
pub(crate) use dyson::dyson;
