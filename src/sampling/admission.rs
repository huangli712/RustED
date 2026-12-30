//
// Project : RustED (风荷)
// File    : src/sampling/admission.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the number of samples admitted together
//

#[cfg(feature = "parallel")]
use fir::parallel::available_threads;

use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;

/// Number of start vectors to handle at the same time: every thread when
/// the feature `parallel` is on, as many as the `budget` holds the
/// admitted vectors of `basis_bytes` of.
pub(crate) fn concurrency(basis_bytes: usize, budget: usize) -> usize {
    #[cfg(feature = "parallel")]
    let threads = available_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;
    (budget / basis_bytes.max(1)).clamp(1, threads.max(1))
}

/// Admit the records and workspace of a block before the first sample.
/// Limit concurrency by the available threads and both memory budgets.
pub(crate) fn admit_samples(
    held: &MemoryUsage,
    kept: usize,
    peak: usize,
    budget: usize,
    limits: MemoryLimits,
) -> Result<usize, Error> {
    let capacity = held.admit(kept, peak, limits)?;
    Ok(concurrency(peak, budget).min(capacity))
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use fir::complex::Complex;

    use super::concurrency;

    /// Every thread without a limit on the budget, one start vector when
    /// the budget holds one, and never more than the budget holds.
    #[test]
    fn the_concurrency_is_bounded_by_the_threads_and_the_budget() {
        let threads = concurrency(1, usize::MAX);
        let basis = 20 * size_of::<Complex>();
        assert_eq!(concurrency(basis, basis), 1);
        assert_eq!(concurrency(basis, 10 * basis), threads.min(10));
        assert_eq!(concurrency(basis, usize::MAX), threads);
    }
}
