//
// Project : RustED (风荷)
// File    : src/thermal/ftlm/call.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the inputs and validation of a finite-temperature Lanczos run
//

use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::sampling::StartKind;
use crate::thermal::ftlm::options::FtlmOpts;

#[cfg(test)]
use std::cell::RefCell;

#[cfg(test)]
use crate::thermal::storage::BasisStorage;

#[cfg(test)]
thread_local! {
    /// The path and the number of samples at a time of every block whose
    /// samples were started, in order, for the tests of the admission.
    pub(super) static DISPATCHED: RefCell<Vec<(BasisStorage, usize)>> = const { RefCell::new(Vec::new()) };
}

/// The blocks whose samples were started since the last `forget`, in
/// order, for the tests.
#[cfg(test)]
pub(super) fn dispatched() -> Vec<(BasisStorage, usize)> {
    DISPATCHED.with(|dispatched| dispatched.borrow().clone())
}

/// Forget the blocks whose samples were started, for the tests.
#[cfg(test)]
pub(super) fn forget() {
    DISPATCHED.with(|dispatched| dispatched.borrow_mut().clear());
}

/// The way a call is run: within the `limits` of the whole call, with
/// the transition-table representation refused when `table` is false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FtlmRunPolicy {
    /// The limits of the whole call.
    pub(super) limits: MemoryLimits,

    /// Whether the transition-table representation may be chosen.
    pub(super) table: bool,
}

impl MemoryUsage {
    /// The allowances of the next operator of the block as the call
    /// without shards sees them: beside what that call would hold before
    /// the block under way of a shard, the records of the blocks and the
    /// contributions of the blocks before it with every one of their
    /// samples, and what the operators of the block hold meanwhile. The
    /// subtractions stop at zero, since a call that could not hold what
    /// it holds already keeps no transition table. It serves the choice
    /// of the representation of the operators of the shard alone, so
    /// that a block is represented as it is when the call is not cut.
    pub(super) fn saturating_allowances(&self, limits: MemoryLimits) -> (usize, usize) {
        (
            limits
                .peak
                .saturating_sub(self.resident.saturating_add(self.kept)),
            limits.resident.saturating_sub(self.resident),
        )
    }
}

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
pub(super) struct FtlmRequest<'a> {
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

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(test)]
pub(super) fn note(path: BasisStorage, at_once: usize) {
    DISPATCHED.with(|dispatched| dispatched.borrow_mut().push((path, at_once)));
}

/// Refuse unusable options and inverse temperatures.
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
