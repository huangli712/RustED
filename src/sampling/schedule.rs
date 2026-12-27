//
// Project : RustED (风荷)
// File    : src/sampling/schedule.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : scheduling the start vectors of a sampled block
//

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, try_map_items};

use crate::error::Error;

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
