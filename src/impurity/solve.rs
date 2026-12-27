//
// Project : RustED (风荷)
// File    : src/impurity/solve.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver of the mode of the input: the full
//           spectrum, the ground state or the lowest eigenpairs
//

use crate::error::Error;
use crate::impurity::ground::GroundStateSolver;
use crate::impurity::lanczos_types::LanczosSolver;
use crate::impurity::solver::{ImpurityInput, ImpurityOutput, ImpuritySolver, SolverMode};
use crate::impurity::spectrum::FullSpectrumSolver;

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
