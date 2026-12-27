//
// Project : RustED
// File    : src/thermal/block_operators.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : building the operators of a sampled block
//

use std::mem::size_of;

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;

/// The operators of a block of a call, the Hamiltonian and the
/// observables, built one at a time within what the call holds and
/// charged to it while the block lasts.
pub(super) struct BlockOperators<'a> {
    /// The Hamiltonian of the block.
    pub(super) action: Action<'a>,

    /// The observables of the block, in the order of the call.
    pub(super) ops: Vec<Action<'a>>,

    /// Bytes of the Hamiltonian charged to what the call holds.
    action_bytes: usize,

    /// Bytes of the list of the observables charged to what it keeps.
    ops_bytes: usize,

    /// Bytes of the observables charged to what the call holds.
    ops_resident: usize,
}
impl BlockOperators<'_> {
    /// The Hamiltonian `h`, then the `observables`, each built within
    /// what the call `held` holds already against the `limits`; the
    /// operator of an observable that is refused is reported by `refuse`.
    ///
    /// # Errors
    /// Returns the errors of `Action::on_block_within`, those of an
    /// observable through `refuse`.
    pub(super) fn build<'a>(
        space: &Space,
        h: &Expr,
        observables: &[Expr],
        basis: &'a BlockBasis,
        held: &mut MemoryUsage,
        limits: MemoryLimits,
        refuse: impl Fn(usize, Error) -> Error,
    ) -> Result<BlockOperators<'a>, Error> {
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
        Ok(BlockOperators {
            action,
            ops,
            action_bytes,
            ops_bytes,
            ops_resident,
        })
    }

    /// The operators go with the block: their bytes are refunded.
    pub(super) fn release(self, held: &mut MemoryUsage) {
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
