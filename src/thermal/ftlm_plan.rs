//
// Project : RustED (风荷)
// File    : src/thermal/ftlm_plan.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the inputs, sample ranges and validation of a
//           finite-temperature Lanczos run
//

#[cfg(test)]
use std::cell::RefCell;

use fir::parallel::Shard;

use crate::budget::MemoryLimits;
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::sampling::StartKind;
use crate::thermal::basis_storage::BasisStorage;
use crate::thermal::ftlm_options::FtlmOpts;

#[cfg(test)]
thread_local! {
    /// The path and the number of samples at a time of every block whose
    /// samples were started, in order, for the tests of the admission.
    pub(super) static DISPATCHED: RefCell<Vec<(BasisStorage, usize)>> = const { RefCell::new(Vec::new()) };
}

/// The way a call is run: within the `limits` of the whole call, with
/// the transition-table representation refused when `table` is false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RunPolicy {
    /// The limits of the whole call.
    pub(super) limits: MemoryLimits,

    /// Whether the transition-table representation may be chosen.
    pub(super) table: bool,
}

/// What the call without shards holds before the block under way of a
/// shard: the records of the blocks and the contributions of the blocks
/// before it, with every one of their samples, and what the operators of
/// the block hold meanwhile. It serves the choice of the representation
/// of the operators of the shard alone, so that a block is represented
/// as it is when the call is not cut.
#[derive(Debug, Default)]
pub(super) struct WholeRunUsage {
    /// Bytes held by the operators.
    pub(super) resident: usize,

    /// Bytes held by the kept contributions and the records of the
    /// blocks.
    pub(super) kept: usize,
}

impl WholeRunUsage {
    /// The allowances of the next operator of the block as the call
    /// without shards sees them: by subtractions that stop at zero,
    /// since a call that could not hold what it holds already keeps no
    /// transition table.
    pub(super) fn allowances(&self, limits: MemoryLimits) -> (usize, usize) {
        (
            limits
                .total
                .saturating_sub(self.resident.saturating_add(self.kept)),
            limits.resident.saturating_sub(self.resident),
        )
    }
}

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
pub(super) struct FtlmCall<'a> {
    /// The Hamiltonian.
    pub(super) h: &'a Expr,

    /// The space.
    pub(super) space: &'a Space,

    /// The inverse temperatures.
    pub(super) betas: &'a [f64],

    /// The observables.
    pub(super) observables: &'a [Expr],

    /// The options.
    pub(super) opts: &'a FtlmOpts,

    /// The limits of the whole call.
    pub(super) limits: MemoryLimits,

    /// Whether the transition-table representation may be chosen.
    pub(super) table: bool,
}

/// The start vectors of a block a run takes: the numbers
/// `first + k * step`, `k = 0..count`, among those of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SampleRange {
    /// The smallest number taken.
    pub(super) first: usize,

    /// The step from one number taken to the next.
    pub(super) step: usize,

    /// The number of the start vectors taken.
    pub(super) count: usize,
}

impl SampleRange {
    /// The `k`-th number taken.
    pub(super) fn at(&self, k: usize) -> usize {
        self.first + k * self.step
    }

    /// The numbers of the start vectors the `shard` takes among the
    /// `count` of the block at the position `b` of the complete list:
    /// those with `(b + i) % shard.count == shard.index`, judged by a
    /// modular addition that cannot overflow.
    pub(super) fn of(b: usize, count: usize, shard: Shard) -> SampleRange {
        let step = shard.count();
        let first = (shard.index() + step - b % step) % step;
        SampleRange {
            first,
            step,
            count: if first < count {
                (count - first).div_ceil(step)
            } else {
                0
            },
        }
    }
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(test)]
pub(super) fn note(path: BasisStorage, at_once: usize) {
    DISPATCHED.with(|dispatched| dispatched.borrow_mut().push((path, at_once)));
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(not(test))]
pub(super) fn note(_: BasisStorage, _: usize) {}

/// Reject unusable options and inverse temperatures.
pub(super) fn check_ftlm(opts: &FtlmOpts, betas: &[f64]) -> Result<(), Error> {
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(
            "ftlm: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if opts.start == StartKind::Random && opts.samples < 2 {
        return Err(Error::InvalidInput(format!(
            "ftlm: at least two samples for the standard errors of StartKind::Random, got {}",
            opts.samples
        )));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(
            "ftlm: the inverse temperatures must be finite and non-negative".to_owned(),
        ));
    }
    Ok(())
}
