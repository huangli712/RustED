//
// Project : RustED (风荷)
// File    : src/sampling/schedule.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : scheduling the start vectors of a sampled block
//

use fir::parallel::Shard;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, try_map_items};

use crate::error::Error;

/// The start vectors of a block a run takes: the numbers
/// `first + k * step`, `k = 0..count`, among those of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SampleRange {
    /// The smallest number taken.
    pub(crate) first: usize,

    /// The step from one number taken to the next.
    pub(crate) step: usize,

    /// The number of the start vectors taken.
    pub(crate) count: usize,
}

impl SampleRange {
    /// The `k`-th number taken.
    pub(crate) fn at(&self, k: usize) -> usize {
        self.first + k * self.step
    }

    /// The samples `i` with `(b + i) % shard.count == shard.index`.
    /// Subtract modulo the step without overflowing even for large shards.
    pub(crate) fn of(b: usize, count: usize, shard: Shard) -> SampleRange {
        let step = shard.count();
        let offset = b % step;
        let first = if shard.index() >= offset {
            shard.index() - offset
        } else {
            step - (offset - shard.index())
        };
        SampleRange {
            first,
            step,
            count: count.saturating_sub(first).div_ceil(step),
        }
    }
}

/// The results of the `task` over `0..count`, in their order: over the
/// indices in parallel when the feature `parallel` is on, `at_once` of
/// them at the same time at most.
pub(crate) fn over<T: Send>(
    count: usize,
    at_once: usize,
    task: impl Fn(usize) -> Result<T, Error> + Sync + Send,
) -> Result<Vec<T>, Error> {
    #[cfg(feature = "parallel")]
    {
        try_map_items(
            at_once.min(available_threads()),
            (0..count).collect(),
            |_, i| task(i),
        )
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = at_once;
        (0..count).map(&task).collect()
    }
}
