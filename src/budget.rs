//
// Project : RustED (风荷)
// File    : src/budget.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the bytes the requests are billed for and the budgets they
//           are checked against
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::error::Error;

/// The default budget of the large allocations, in bytes (2 GiB): the
/// dense matrices of an eigendecomposition or of the blocks of a full
/// spectrum, the state list of a sector, the operators stored by a
/// two-time evolution, the candidate chains of a channel of a
/// correlation function, the grid of a function of several imaginary
/// times and the kernels of a Lehmann representation.
/// It is a budget of bytes, not a limit of dimension: a dense matrix of
/// order 5000 takes about 400 MiB and is admitted.
pub const DENSE_BUDGET: usize = 2 << 30;

/// The number of dense matrices the eigendecomposition of a block works
/// on: the complex Householder path holds the matrix itself, its
/// reduced copy, the transformation, the product with the eigenvectors
/// of the tridiagonal matrix and the sorted result. The blocks of one
/// round of `diagonalize` are admitted by it.
pub(crate) const EIGH_COPIES: usize = 5;

/// The bytes of `copies` dense matrices of `rows x columns` complex
/// numbers, `usize::MAX` when they do not fit in a `usize`.
pub(crate) fn dense(rows: usize, cols: usize, copies: usize) -> usize {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(copies))
        .and_then(|n| n.checked_mul(size_of::<Complex>()))
        .unwrap_or(usize::MAX)
}

/// `Error::CapacityExceeded` when the `requested` bytes exceed the
/// `limit` bytes of the budget.
pub(crate) fn ensure(requested: usize, limit: usize) -> Result<(), Error> {
    if requested > limit {
        return Err(Error::CapacityExceeded { requested, limit });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dense matrices of the roadmap: `D = 4900` takes 366 MiB and
    /// `D = 5000` about 400 MiB; five copies are billed for a complex
    /// eigendecomposition.
    #[test]
    fn the_dense_estimates_are_those_of_the_roadmap() {
        assert_eq!(dense(4900, 4900, 1), 384_160_000);
        assert_eq!(dense(5000, 5000, 1), 400_000_000);
        assert_eq!(dense(4900, 4900, 5), 5 * 384_160_000);
        assert_eq!(dense(usize::MAX, 2, 1), usize::MAX);
        assert_eq!(dense(2, 2, usize::MAX), usize::MAX);
    }

    /// Over the budget is `Error::CapacityExceeded` with the bytes,
    /// within it nothing.
    #[test]
    fn over_the_budget_is_an_error() {
        assert!(ensure(DENSE_BUDGET, DENSE_BUDGET).is_ok());
        assert!(matches!(
            ensure(DENSE_BUDGET + 1, DENSE_BUDGET),
            Err(Error::CapacityExceeded {
                requested,
                limit
            }) if requested == DENSE_BUDGET + 1 && limit == DENSE_BUDGET
        ));
    }
}
