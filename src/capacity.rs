//
// Project : RustED (风荷)
// File    : src/capacity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the bytes the requests are billed for and the budgets they
//           are checked against
//

use std::mem::size_of;

use crate::complex::Complex;
use crate::error::Error;

/// The default budget of the large allocations, in bytes (2 GiB): the
/// dense matrices of an eigendecomposition or of the blocks of a full
/// spectrum, the state list of a sector, the operators stored by a
/// two-time evolution, the candidate chains of a channel of a
/// correlation function and the kernels of a Lehmann representation.
/// It is a budget of bytes, not a limit of dimension: a dense matrix of
/// order 5000 takes about 400 MiB and is admitted.
pub const DENSE_BUDGET: usize = 2 << 30;

/// The largest dimension the Lindblad evolution accepts. The bound
/// limits the storage of the stages, it does not make a stiff generator
/// tractable: the explicit pair needs steps of the scale of the
/// fastest rate.
pub const LIND_BLAD_DIM: usize = 128;

/// The number of dense matrices the eigendecomposition of a block works
/// on: the complex Householder path holds the matrix itself, its
/// reduced copy, the transformation, the product with the eigenvectors
/// of the tridiagonal matrix and the sorted result. The blocks of one
/// round of `diagonalize` are admitted by it.
pub(crate) const EIGH_COPIES: usize = 5;

/// The bytes of `copies` dense matrices of `rows x columns` complex
/// numbers, `usize::MAX` when they do not fit in a `usize`.
pub fn dense(rows: usize, cols: usize, copies: usize) -> usize {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(copies))
        .and_then(|n| n.checked_mul(size_of::<Complex>()))
        .unwrap_or(usize::MAX)
}

/// The bytes of the history of a two-time evolution of `nsteps` steps
/// on the pairs of connected blocks `(D_to, D_from)`: the rectangular
/// block of every pair is stored at each of the `nsteps + 1` times,
/// `(nsteps + 1) sum D_to D_from 16`.
fn history(pairs: &[(usize, usize)], nsteps: usize) -> usize {
    pairs
        .iter()
        .map(|&(to, from)| dense(to, from, 1))
        .fold(0, usize::saturating_add)
        .saturating_mul(nsteps.saturating_add(1))
}

/// The bytes of a two-time evolution of `nsteps` steps on the pairs
/// of connected blocks `(D_to, D_from)` bridged by the tracked
/// operators, one pair per bridged block and operator: its history and
/// the four working matrices of the order `D_max` of the largest
/// block, `(nsteps + 1) sum D_to D_from 16 + 4 D_max^2 16`. One block
/// of `D = 512` on `N_t = 300` steps takes `1,279,262,720` bytes,
/// below the accepted peak of 1.24 GiB.
pub fn two_time(pairs: &[(usize, usize)], nsteps: usize) -> usize {
    let largest = pairs
        .iter()
        .flat_map(|&(to, from)| [to, from])
        .max()
        .unwrap_or(0);
    history(pairs, nsteps).saturating_add(dense(largest, largest, 4))
}

/// `Error::CapacityExceeded` when the `requested` bytes exceed the
/// `limit` bytes of the budget.
pub fn ensure(requested: usize, limit: usize) -> Result<(), Error> {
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

    /// The two-time gate of the roadmap: one block of `D = 512` on
    /// `N_t = 300` steps takes `1,279,262,720` bytes, below the
    /// accepted peak of 1.24 GiB; on block pairs the history is the
    /// rectangular blocks times the number of times, the working
    /// matrices those of the largest block.
    #[test]
    fn the_two_time_estimates_are_those_of_the_roadmap() {
        assert_eq!(two_time(&[(512, 512)], 300), 1_279_262_720);
        assert!((two_time(&[(512, 512)], 300) as f64) < 1.24 * 1_073_741_824.0);
        assert_eq!(two_time(&[], 300), 0);
        let pairs = [(2, 3), (3, 2), (3, 3)];
        assert_eq!(history(&pairs, 4), 5 * (6 + 6 + 9) * 16);
        assert_eq!(two_time(&pairs, 4), 5 * 21 * 16 + 4 * 9 * 16);
        assert_eq!(
            two_time(&[(usize::MAX, usize::MAX)], usize::MAX),
            usize::MAX
        );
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
