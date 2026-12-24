//
// Project : RustED (风荷)
// File    : src/thermal/draw.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the plan of the draws of the low-temperature methods: the
//           temperatures, the samples of a block, and the admission and the
//           sampling of its draws
//

use crate::error::Error;
use crate::ops::Action;
use crate::sampling::{Held, Limits, Path, StartKind};

use crate::sampling::{over, path, sample_peak, small_problem, uncountable};
use crate::thermal::stratified::per_draw;

/// The inverse temperatures of a call, and their halves: the exponents of
/// the vectors `|psi>`.
#[derive(Clone, Copy)]
pub(crate) struct Temperatures<'a> {
    /// The inverse temperatures.
    pub(crate) betas: &'a [f64],

    /// Their halves, `beta / 2`.
    pub(crate) halves: &'a [f64],
}

/// What the draws of one block need to be admitted.
pub(crate) struct Plan {
    /// The states of the block.
    pub(crate) dim: usize,

    /// The Krylov vectors one start vector takes at most.
    pub(crate) krylov: usize,

    /// The inverse temperatures.
    pub(crate) betas: usize,

    /// The observables, without the Hamiltonian.
    pub(crate) observables: usize,

    /// The images of one start vector: the observables and what else it
    /// keeps.
    pub(crate) images: usize,

    /// The start vectors of the block.
    pub(crate) samples: usize,
}

/// The number of the start vectors of a block of `dim` states: the
/// `samples` of a random start, the states of the block for a basis
/// start.
pub(crate) fn samples_of(dim: usize, start: StartKind, samples: usize) -> usize {
    match start {
        StartKind::Random => samples,
        StartKind::Basis => dim,
    }
}

/// The refusal of the observable `o` on the block `b`, reported for the
/// `caller`: what is not a question of memory is reported as an input
/// the caller cannot take, its cause in the message.
pub(crate) fn refused(caller: &str, o: usize, b: usize, error: Error) -> Error {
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
/// records that cannot be counted, and the errors of `Held::admit`.
pub(crate) fn admit_draws(
    held: &mut Held,
    action: &Action,
    plan: Plan,
    budget: usize,
    limits: Limits,
) -> Result<(Path, usize, usize), Error> {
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
    let at_once = held.admit(records, peak, budget, limits)?;
    Ok((path, at_once, records))
}

/// The `count` draws of a block by `one`: in parallel when the operator
/// of the block takes the threads, the start vectors one at a time,
/// outside the pools of `over`; else `at_once` of them at a time.
pub(crate) fn draw_all<T: Send>(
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
