//
// Project : RustED (风荷)
// File    : src/assembly/hamiltonian.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Hamiltonian blocks assembled on demand within a shared memory budget
//

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;

use crate::budget::uncountable;

/// A block with the Hamiltonian on it.
pub(crate) struct BlockHamiltonian<'a> {
    /// The block.
    pub(crate) basis: &'a BlockBasis,

    /// The Hamiltonian on the block.
    pub(crate) hamiltonian: Action<'a>,
}

impl BlockHamiltonian<'_> {
    /// What the Hamiltonian holds.
    fn bytes(&self) -> usize {
        self.hamiltonian.bytes()
    }
}

/// The blocks of a call with their Hamiltonians, built as the states or
/// the start vectors need them.
pub(crate) struct HamiltonianCache<'a> {
    h: &'a Expr,
    space: &'a Space,
    limits: MemoryLimits,
    blocks: &'a [BlockBasis],

    /// The blocks built so far, by their position.
    found: Vec<Option<BlockHamiltonian<'a>>>,
}

impl<'a> HamiltonianCache<'a> {
    /// No block built.
    pub(crate) fn new(
        h: &'a Expr,
        space: &'a Space,
        blocks: &'a [BlockBasis],
        limits: MemoryLimits,
    ) -> Self {
        Self {
            h,
            space,
            limits,
            blocks,
            found: blocks.iter().map(|_| None).collect(),
        }
    }

    /// The block at `b` with its Hamiltonian, built when it is the first
    /// time it is asked for, within what the call holds (`held`).
    ///
    /// # Errors
    ///
    /// Returns the errors of the allowances of the call and of
    /// `Action::on_block_within`.
    pub(crate) fn ensure(&mut self, b: usize, held: &mut MemoryUsage) -> Result<(), Error> {
        if self.found[b].is_none() {
            let (peak, resident) = held.allowances(self.limits)?;
            let hamiltonian = Action::on_block_within(
                self.space,
                self.h,
                &self.blocks[b],
                true,
                peak,
                resident,
                true,
            )?;
            held.resident += hamiltonian.bytes();
            self.found[b] = Some(BlockHamiltonian {
                basis: &self.blocks[b],
                hamiltonian,
            });
        }
        Ok(())
    }

    /// The block at `b` with its Hamiltonian.
    ///
    /// # Errors
    ///
    /// Returns `Error::CapacityExceeded` through `uncountable` when the block
    /// is not held.
    pub(crate) fn at(&self, b: usize) -> Result<&BlockHamiltonian<'a>, Error> {
        self.found[b].as_ref().ok_or(uncountable(self.limits.total))
    }

    /// What the Hamiltonians hold.
    pub(crate) fn bytes(&self) -> usize {
        self.found
            .iter()
            .flatten()
            .map(BlockHamiltonian::bytes)
            .sum()
    }
}
