//
// Project : RustED (风荷)
// File    : src/error.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the error type returned by every fallible entry point
//

use std::error::Error as StdError;
use std::fmt::{Display, Formatter, Result};

/// The error returned by the fallible entry points of the crate.
///
/// Caller errors are reported as values and never as panics; assertions
/// are reserved for internal invariants.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// A caller supplied an input an operation cannot use; the message
    /// names the offending input.
    InvalidInput(String),

    /// The requested Hilbert space exceeds the state encoding or the
    /// machine word; the message gives the offending numbers.
    DimensionOverflow(String),

    /// A request needs `requested` bytes, above the `limit` bytes of
    /// the applicable budget.
    CapacityExceeded {
        /// Number of bytes the request needs.
        requested: usize,

        /// Number of bytes the budget allows.
        limit: usize,
    },

    /// The Hermiticity violation of a matrix exceeds the tolerance.
    HermiticityViolation {
        /// Largest `|a_ij - a_ji^*|`.
        violation: f64,

        /// Allowed violation.
        tolerance: f64,
    },

    /// An iterative solver did not converge.
    NotConverged {
        /// Number of iterations performed.
        iterations: usize,

        /// Remaining residual.
        residual: f64,
    },
}

impl Display for Error {
    /// Describe the error.
    ///
    /// `f` is the formatter.
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        match self {
            Error::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Error::DimensionOverflow(msg) => write!(f, "dimension overflow: {msg}"),
            Error::CapacityExceeded { requested, limit } => {
                write!(
                    f,
                    "capacity exceeded: {requested} bytes requested, {limit} allowed"
                )
            }
            Error::HermiticityViolation {
                violation,
                tolerance,
            } => write!(
                f,
                "hermiticity violation: {violation} exceeds the tolerance {tolerance}"
            ),
            Error::NotConverged {
                iterations,
                residual,
            } => write!(
                f,
                "not converged after {iterations} iterations, residual {residual}"
            ),
        }
    }
}

impl StdError for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every variant describes itself.
    #[test]
    fn display_names_the_variant() {
        let e = Error::InvalidInput("bad factor".to_owned());
        assert_eq!(e.to_string(), "invalid input: bad factor");
        let e = Error::DimensionOverflow("129 bits".to_owned());
        assert_eq!(e.to_string(), "dimension overflow: 129 bits");
        let e = Error::CapacityExceeded {
            requested: 10,
            limit: 4,
        };
        assert_eq!(
            e.to_string(),
            "capacity exceeded: 10 bytes requested, 4 allowed"
        );
    }
}
