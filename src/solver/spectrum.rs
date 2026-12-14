//
// Project : RustED (风荷)
// File    : src/solver/spectrum.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver of the mode of the input: the full
//           spectrum, the ground state or the lowest eigenpairs
//

use crate::error::Error;
use crate::solver::full_spectrum::FullSpectrumSolver;
use crate::solver::ground_state::GroundStateSolver;
use crate::solver::lanczos_solver::LanczosSolver;
use crate::solver::types::{ImpurityInput, ImpurityOutput, ImpuritySolver, SolverMode};

/// The solver of the `mode` of the `input`.
///
/// # Errors
/// Returns the errors of the solver.
pub fn solve_impurity(input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
    match input.mode {
        SolverMode::FullSpectrum => FullSpectrumSolver.solve(input),
        SolverMode::GroundState => GroundStateSolver::default().solve(input),
        SolverMode::Lanczos => LanczosSolver::default().solve(input),
    }
}
