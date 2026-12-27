//
// Project : RustED (风荷)
// File    : src/impurity/solver.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver protocol
//

use crate::error::Error;
use crate::impurity::input::ImpurityInput;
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
