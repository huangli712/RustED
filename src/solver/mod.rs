//
// Project : RustED (风荷)
// File    : src/solver/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solvers: the full spectrum at a finite
//           temperature, the lowest eigenpairs by Lanczos, the zero
//           temperature and the superconducting impurity
//

mod lanczos;
mod sc;
mod spectrum;
mod t0;

pub use lanczos::{LanczosReport, LanczosSolver};
pub use sc::{ScBath, ScImpurityInput, ScImpurityOutput};
pub use spectrum::{
    BathMethod, FullSpectrum, ImpurityInput, ImpurityOutput, ImpuritySolver, SolverMode,
};
pub use t0::GroundState;

pub use spectrum::solve_impurity;

pub(crate) use sc::{normal_path, solve_sc_impurity};
pub(crate) use spectrum::hybridization;

#[cfg(test)]
pub(crate) use spectrum::dyson;
