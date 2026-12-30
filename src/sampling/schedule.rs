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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every start vector of the block lands in exactly one shard, and
    /// the numbers of a shard are its own: `(b + i) % count == index`.
    #[test]
    fn the_shards_partition_the_start_vectors() {
        for (b, total) in [(0, 10), (3, 10), (5, 7), (2, 0)] {
            for shards in [1, 2, 3, 7] {
                let mut seen = Vec::new();
                for index in 0..shards {
                    let range = SampleRange::of(b, total, Shard::new(index, shards));
                    for k in 0..range.count {
                        let i = range.at(k);
                        assert!(i < total, "block {b}, shard {index} of {shards}: {i}");
                        assert_eq!((b + i) % shards, index, "block {b}, the start vector {i}");
                        seen.push(i);
                    }
                }
                seen.sort_unstable();
                let expected: Vec<usize> = (0..total).collect();
                assert_eq!(seen, expected, "block {b} over {shards} shards");
            }
        }
    }

    /// A large offset does not overflow: the first number is the
    /// modular difference whatever the block.
    #[test]
    fn a_large_block_does_not_overflow() {
        let b = usize::MAX - 2;
        let range = SampleRange::of(b, 5, Shard::new(1, 4));
        assert_eq!(range.step, 4);
        for k in 0..range.count {
            assert_eq!((b.wrapping_add(range.at(k))) % 4, 1);
        }
    }
}
