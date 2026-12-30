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

/// The default budget of the dense allocations, in bytes (2 GiB): the
/// dense matrices of an eigendecomposition or of the blocks of a full
/// spectrum, the state list of a sector, the operators stored by a
/// two-time evolution, the candidate chains of a channel of a
/// correlation function, the grid of a function of several imaginary
/// times and the kernels of a Lehmann representation.
/// It is a budget of bytes, not a limit of dimension: a dense matrix of
/// order 5000 takes about 400 MiB and is admitted.
pub const DENSE_BUDGET: usize = 2 << 30;

/// The default budget of the entries that hold state vectors, in bytes
/// (10 GiB): the Krylov bases and the working vectors of the Lanczos,
/// Davidson and Arnoldi searches, of the resolvents and the propagators,
/// and of the sampled estimates of the finite-temperature methods and of
/// the spectra taken at their scale. A state vector of `10^7` states
/// takes 160 MB: the budget holds sixty-seven of them, a Lanczos search
/// of fifty vectors with its convergence check and its restart. It is a
/// budget of admission, not a reservation: a call within it allocates
/// what it needs, and a machine with less memory fails later, by the
/// system, where a budget over it refuses the call. The dense
/// allocations keep `DENSE_BUDGET`.
pub const VECTOR_BUDGET: usize = 10 << 30;

/// The number of dense matrices the eigendecomposition of a block works
/// on: the complex Householder path holds the matrix itself, its
/// reduced copy, the transformation, the product with the eigenvectors
/// of the tridiagonal matrix and the sorted result. The blocks of one
/// round of `diagonalize` are admitted by it.
pub(crate) const EIGH_COPIES: usize = 5;

/// The bytes of `copies` dense matrices of `rows x columns` complex
/// numbers, `usize::MAX` when they do not fit in a `usize`.
pub(crate) fn dense_bytes(rows: usize, cols: usize, copies: usize) -> usize {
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

/// `Error::CapacityExceeded` for a count that does not fit a `usize`:
/// the largest number of bytes against the `limit`.
pub(crate) fn uncountable(limit: usize) -> Error {
    Error::CapacityExceeded {
        requested: usize::MAX,
        limit,
    }
}

/// The bytes one call may hold: at its peak, and the part of it the
/// operators built for its blocks may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MemoryLimits {
    /// Bytes alive at the peak of the call: the budget of the vectors
    /// and the dense budget.
    pub(crate) peak: usize,

    /// Bytes the operators built for the blocks may hold: the dense
    /// budget.
    pub(crate) resident: usize,
}

impl MemoryLimits {
    /// The limits of a call with the `budget` for the vectors.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when the two budgets do not fit
    /// a `usize`.
    pub(crate) fn new(budget: usize) -> Result<MemoryLimits, Error> {
        Ok(MemoryLimits {
            peak: budget
                .checked_add(DENSE_BUDGET)
                .ok_or(uncountable(usize::MAX))?,
            resident: DENSE_BUDGET,
        })
    }
}

/// What a call holds at a moment: the operators built for the block under
/// way and the contributions kept from the blocks passed, by the
/// capacity of their allocations. `ltlm` charges what it keeps for its
/// whole call the same way, the eigenvectors of its low states among it.
#[derive(Debug, Default)]
pub(crate) struct MemoryUsage {
    /// Bytes held by the operators.
    pub(crate) resident: usize,

    /// Bytes held by the kept contributions and the records of the
    /// blocks.
    pub(crate) kept: usize,
}

impl MemoryUsage {
    /// The allowances of the next operator of a block: what is left of
    /// the limits beside what is held, the peak one and the resident one.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when what is held already
    /// exceeds a limit, or does not fit a `usize`.
    pub(crate) fn allowances(&self, limits: MemoryLimits) -> Result<(usize, usize), Error> {
        if self.resident > limits.resident {
            return Err(Error::CapacityExceeded {
                requested: self.resident,
                limit: limits.resident,
            });
        }
        let held = self
            .resident
            .checked_add(self.kept)
            .ok_or(uncountable(limits.peak))?;
        if held > limits.peak {
            return Err(Error::CapacityExceeded {
                requested: held,
                limit: limits.peak,
            });
        }
        Ok((limits.peak - held, limits.resident - self.resident))
    }

    /// Admit `kept` more bytes of records, counted twice for reduction,
    /// and `peak` bytes of work. Return how many such workspaces fit.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` if one workspace does not fit
    /// or a byte count overflows.
    pub(crate) fn admit(
        &self,
        kept: usize,
        peak: usize,
        limits: MemoryLimits,
    ) -> Result<usize, Error> {
        let kept = self
            .kept
            .checked_add(kept)
            .ok_or(uncountable(limits.peak))?;
        let twice = kept.checked_mul(2).ok_or(uncountable(limits.peak))?;
        let needed = self
            .resident
            .checked_add(twice)
            .and_then(|n| n.checked_add(peak))
            .ok_or(uncountable(limits.peak))?;
        if needed > limits.peak {
            return Err(Error::CapacityExceeded {
                requested: needed,
                limit: limits.peak,
            });
        }
        let room = limits.peak - self.resident - 2 * kept;
        Ok((room / peak.max(1)).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dense matrices of the roadmap: `D = 4900` takes 366 MiB and
    /// `D = 5000` about 400 MiB; five copies are billed for a complex
    /// eigendecomposition.
    #[test]
    fn the_dense_estimates_are_those_of_the_roadmap() {
        assert_eq!(dense_bytes(4900, 4900, 1), 384_160_000);
        assert_eq!(dense_bytes(5000, 5000, 1), 400_000_000);
        assert_eq!(dense_bytes(4900, 4900, 5), 5 * 384_160_000);
        assert_eq!(dense_bytes(usize::MAX, 2, 1), usize::MAX);
        assert_eq!(dense_bytes(2, 2, usize::MAX), usize::MAX);
    }

    /// The budget of the vectors holds a Lanczos search of fifty vectors
    /// at `10^7` states with its convergence check and its restart, not
    /// one of a hundred, and stands above the dense budget.
    #[test]
    fn the_vector_budget_holds_the_searches_of_the_scale() {
        let vector = 16 * 10_000_000;
        assert!(
            57 * vector <= VECTOR_BUDGET,
            "fifty vectors and the restart"
        );
        assert!(107 * vector > VECTOR_BUDGET, "a hundred vectors");
        assert!(DENSE_BUDGET < 20 * vector, "the smallest Krylov space");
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
