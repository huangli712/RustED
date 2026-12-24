//
// Project : RustED (风荷)
// File    : src/sampling/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the limits of a call of the stochastic methods and what it holds
//

use crate::error::Error;

use crate::budget::DENSE_BUDGET;
use crate::sampling::block::{at_once, uncountable};

/// The bytes one call may hold: at its peak, and the part of it the
/// operators built for its blocks may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    /// Bytes alive at the peak of the call: the budget of the vectors
    /// and the dense budget.
    pub(crate) total: usize,

    /// Bytes the operators built for the blocks may hold: the dense
    /// budget.
    pub(crate) resident: usize,
}

impl Limits {
    /// The limits of a call with the `budget` for the vectors.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when the two budgets do not fit
    /// a `usize`.
    pub(crate) fn new(budget: usize) -> Result<Limits, Error> {
        Ok(Limits {
            total: budget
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
pub(crate) struct Held {
    /// Bytes held by the operators.
    pub(crate) resident: usize,

    /// Bytes held by the kept contributions and the records of the
    /// blocks.
    pub(crate) kept: usize,
}

impl Held {
    /// The allowances of the next operator of a block: what is left of
    /// the limits beside what is held, the peak one and the resident one.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when what is held already
    /// exceeds a limit, or does not fit a `usize`.
    pub(crate) fn allowances(&self, limits: Limits) -> Result<(usize, usize), Error> {
        if self.resident > limits.resident {
            return Err(Error::CapacityExceeded {
                requested: self.resident,
                limit: limits.resident,
            });
        }
        let held = self
            .resident
            .checked_add(self.kept)
            .ok_or(uncountable(limits.total))?;
        if held > limits.total {
            return Err(Error::CapacityExceeded {
                requested: held,
                limit: limits.total,
            });
        }
        Ok((limits.total - held, limits.resident - self.resident))
    }

    /// Admit the samples of a block: `kept` more bytes of contributions
    /// and one sample of `peak` bytes beside what is held, twice the kept
    /// contributions for the rows of the reduction. The number of samples
    /// at a time is the smallest of the one the `budget` holds samples of
    /// `peak` bytes of and the one the room left in the limits allows,
    /// one at least.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded`, before a sample starts, when
    /// they do not fit the limits or a `usize`.
    pub(crate) fn admit(
        &self,
        kept: usize,
        peak: usize,
        budget: usize,
        limits: Limits,
    ) -> Result<usize, Error> {
        let kept = self
            .kept
            .checked_add(kept)
            .ok_or(uncountable(limits.total))?;
        let twice = kept.checked_mul(2).ok_or(uncountable(limits.total))?;
        let needed = self
            .resident
            .checked_add(twice)
            .and_then(|n| n.checked_add(peak))
            .ok_or(uncountable(limits.total))?;
        if needed > limits.total {
            return Err(Error::CapacityExceeded {
                requested: needed,
                limit: limits.total,
            });
        }
        let room = limits.total - self.resident - 2 * kept;
        Ok(at_once(peak, budget).min(room / peak.max(1)).max(1))
    }
}
