//
// Project : RustED (风荷)
// File    : src/impurity/solver.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver protocol and the default solver selected
//           by `solve_impurity`
//

use crate::error::Error;
use crate::impurity::full::FullSpectrumSolver;
use crate::impurity::ground::GroundStateSolver;
use crate::impurity::input::ImpurityInput;
use crate::impurity::low::LowEnergySolver;
use crate::impurity::output::ImpurityOutput;

/// An impurity solver.
pub trait ImpuritySolver {
    /// The solution of the impurity `input`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an input the solver cannot
    /// use, and the errors of the bath discretization and of the
    /// diagonalization.
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error>;
}

/// The default solver selected by `solve_impurity`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SolverMode {
    /// The finite-temperature full spectrum of the impurity and its bath.
    FullSpectrum,

    /// Zero-temperature Lanczos continued fractions in the input ensemble.
    GroundState,

    /// The lowest thermally relevant eigenpairs and their Arnoldi resolvents.
    LowEnergy,
}

/// Solve `input` with the default settings of `mode`. For custom settings,
/// call `ImpuritySolver::solve` on the configured solver instead.
///
/// # Errors
/// Returns the errors of the solver.
pub fn solve_impurity(input: &ImpurityInput, mode: SolverMode) -> Result<ImpurityOutput, Error> {
    match mode {
        SolverMode::FullSpectrum => FullSpectrumSolver.solve(input),
        SolverMode::GroundState => GroundStateSolver::default().solve(input),
        SolverMode::LowEnergy => LowEnergySolver::default().solve(input),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;

    use crate::impurity::BathMethod;
    use crate::krylov::{EigenMethod, EigensolverOpts};
    use crate::operators::{Elem, Expr};

    use crate::testing::{modes, zero_hybridization};

    /// One physical input, three default solvers and a configured eigensolver.
    /// At beta = ln(3) the level at -1 has occupation 3/4, not the ground
    /// state's unit occupation. Only the full solver stores the thermal state.
    #[test]
    fn solver_selection_is_independent_of_the_impurity_input() {
        let (space, ids) = modes(1);
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &zero_hybridization(1, 4),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta: 3.0f64.ln(),
            mu: 0.0,
            h_int: Expr::new(Complex::from(-1.0), vec![Elem::Number(ids[0])]),
            ensemble: &[],
            bath: BathMethod::Grid,
            omega: &[],
            eta: 0.0,
        };
        for mode in [
            SolverMode::FullSpectrum,
            SolverMode::GroundState,
            SolverMode::LowEnergy,
        ] {
            let solved = solve_impurity(&input, mode).expect("default solver");
            let expected = if mode == SolverMode::GroundState {
                1.0
            } else {
                0.75
            };
            assert!((solved.occupations[0] - expected).abs() < 1e-12);
            assert_eq!(solved.thermal.is_some(), mode == SolverMode::FullSpectrum);
            assert_eq!(
                solved.low_energy_report.is_some(),
                mode == SolverMode::LowEnergy
            );
        }
        let configured = LowEnergySolver {
            eigensolver: EigensolverOpts {
                method: EigenMethod::Davidson,
                ..Default::default()
            },
            ..Default::default()
        };
        let solved = configured.solve(&input).expect("Davidson eigenpairs");
        assert!((solved.occupations[0] - 0.75).abs() < 1e-12);
        assert_eq!(solved.low_energy_report.expect("report").kept, 2);
    }
}
