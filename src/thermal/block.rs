//
// Project : RustED (风荷)
// File    : src/thermal/block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the block step of the low-temperature methods: the admission
//           and the sampling of the draws of a block
//

use crate::assembly::Action;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::sampling::BasisStorage;
use crate::thermal::plan::Plan;

use crate::budget::uncountable;
use crate::sampling::{admit_samples, over, path, sample_peak, small_problem};
use crate::thermal::draw::per_draw;

/// The refusal of the observable `o` on the block `b`, reported for the
/// `caller`: what is not a question of memory is reported as an input
/// the caller cannot take, its cause in the message.
pub(super) fn refused(caller: &str, o: usize, b: usize, error: Error) -> Error {
    match error {
        Error::CapacityExceeded { .. } => error,
        error => Error::InvalidInput(format!(
            "{caller}: the observable {o} cannot be taken on the block {b}: {error}"
        )),
    }
}

/// Admit the draws of a block of the `plan` within the `budget` and the
/// `limits`: the small dense problem of every start vector is refused,
/// then the path of the block and the peak of one sample are found,
/// refused before any large allocation; a peak beyond the limits is
/// refused; the records of the block are counted before its start
/// vectors start. Gives the path of the block, what may be held at once
/// and the records of the block.
///
/// # Errors
/// Returns the errors of `small_problem` and `path`,
/// `Error::CapacityExceeded` for a peak beyond the limits or a number of
/// records that cannot be counted, and the errors of `admit_samples`.
pub(super) fn admit_draws(
    held: &mut MemoryUsage,
    action: &Action,
    plan: Plan,
    budget: usize,
    limits: MemoryLimits,
) -> Result<(BasisStorage, usize, usize), Error> {
    let Plan {
        dim,
        krylov,
        betas,
        observables,
        images,
        samples,
    } = plan;
    small_problem(krylov)?;
    let path = path(dim, krylov, betas, images, budget)?;
    let peak = sample_peak(action, krylov, path, betas, images).ok_or(uncountable(limits.total))?;
    if peak > limits.total {
        return Err(Error::CapacityExceeded {
            requested: peak,
            limit: limits.total,
        });
    }
    let records = per_draw(betas, observables)
        .and_then(|per| per.checked_mul(samples))
        .ok_or(uncountable(limits.total))?;
    let at_once = admit_samples(held, records, peak, budget, limits)?;
    Ok((path, at_once, records))
}

/// The `count` draws of a block by `one`: in parallel when the operator
/// of the block takes the threads, the start vectors one at a time,
/// outside the pools of `over`; else `at_once` of them at a time.
pub(super) fn draw_all<T: Send>(
    action: &Action,
    count: usize,
    at_once: usize,
    one: impl Fn(usize) -> Result<T, Error> + Sync + Send,
) -> Result<Vec<T>, Error> {
    if action.rows_parallel() {
        (0..count).map(one).collect::<Result<Vec<_>, Error>>()
    } else {
        over(count, at_once, one)
    }
}
