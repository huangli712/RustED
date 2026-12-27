//
// Project : RustED (风荷)
// File    : src/sampling/block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : building operators of a sampled block and scheduling its start vectors
//

use std::mem::size_of;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, try_map_items};

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;

/// The operators of a block of a call, the Hamiltonian and the
/// observables, built one at a time within what the call holds and
/// charged to it while the block lasts.
pub(crate) struct Operators<'a> {
    /// The Hamiltonian of the block.
    pub(crate) action: Action<'a>,

    /// The observables of the block, in the order of the call.
    pub(crate) ops: Vec<Action<'a>>,

    /// Bytes of the Hamiltonian charged to what the call holds.
    action_bytes: usize,

    /// Bytes of the list of the observables charged to what it keeps.
    ops_bytes: usize,

    /// Bytes of the observables charged to what the call holds.
    ops_resident: usize,
}
impl Operators<'_> {
    /// The Hamiltonian `h`, then the `observables`, each built within
    /// what the call `held` holds already against the `limits`; the
    /// operator of an observable that is refused is reported by `refuse`.
    ///
    /// # Errors
    /// Returns the errors of `Action::on_block_within`, those of an
    /// observable through `refuse`.
    pub(crate) fn build<'a>(
        space: &Space,
        h: &Expr,
        observables: &[Expr],
        basis: &'a BlockBasis,
        held: &mut MemoryUsage,
        limits: MemoryLimits,
        refuse: impl Fn(usize, Error) -> Error,
    ) -> Result<Operators<'a>, Error> {
        let (peak, resident) = held.allowances(limits)?;
        let action = Action::on_block_within(space, h, basis, true, peak, resident, true)?;
        let action_bytes = action.bytes();
        held.resident += action_bytes;
        let mut ops: Vec<Action> = Vec::with_capacity(observables.len());
        let ops_bytes = ops.capacity() * size_of::<Action>();
        held.kept += ops_bytes;
        // what the observables hold, released with the block
        let mut ops_resident = 0usize;
        for (o, expr) in observables.iter().enumerate() {
            let (peak, resident) = held.allowances(limits)?;
            let built = Action::on_block_within(space, expr, basis, true, peak, resident, true)
                .map_err(|error| refuse(o, error))?;
            let bytes = built.bytes();
            held.resident += bytes;
            ops_resident += bytes;
            ops.push(built);
        }
        Ok(Operators {
            action,
            ops,
            action_bytes,
            ops_bytes,
            ops_resident,
        })
    }

    /// The operators go with the block: their bytes are refunded.
    pub(crate) fn release(self, held: &mut MemoryUsage) {
        let Self {
            action,
            ops,
            action_bytes,
            ops_bytes,
            ops_resident,
        } = self;
        drop(ops);
        drop(action);
        held.resident -= action_bytes + ops_resident;
        held.kept -= ops_bytes;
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
