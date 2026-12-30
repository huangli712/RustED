//
// Project : RustED (风荷)
// File    : src/dynamics/pair.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the two operator images of a dynamical correlation
//

use crate::assembly::BlockTransition;
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;

use crate::assembly::jump_of;
use crate::budget::uncountable;

/// The transitions from one source block and their common target, if any.
pub(super) struct BlockJumps<'a> {
    pub(super) jump: BlockTransition<'a>,
    pub(super) cross: Option<BlockTransition<'a>>,
    pub(super) target: Option<usize>,
}

/// The kets of `<n|b ... a|n>` are `a|n>` and `b^dag|n>`. A self-correlation
/// reuses `a` instead of building a second transition.
pub(super) struct OperatorPair<'a> {
    a: &'a Expr,
    b_dagger: Option<Expr>,
}

impl<'a> OperatorPair<'a> {
    pub(super) fn new(a: &'a Expr, b: Option<&Expr>) -> Self {
        Self {
            a,
            b_dagger: b.map(Expr::dagger),
        }
    }

    /// Charge each transition before choosing the storage of the next.
    pub(super) fn on_block<'b>(
        &'b self,
        caller: &str,
        space: &'b Space,
        blocks: &'b [BlockBasis],
        source: usize,
        held: &mut MemoryUsage,
        limits: MemoryLimits,
    ) -> Result<BlockJumps<'b>, Error> {
        let mut build = |expr: &'b Expr| {
            let (peak, resident) = held.allowances(limits)?;
            let jump = jump_of(caller, space, blocks, source, expr, peak, resident)?;
            held.resident = held
                .resident
                .checked_add(jump.bytes())
                .ok_or(uncountable(limits.resident))?;
            Ok::<_, Error>(jump)
        };
        let jump = build(self.a)?;
        let target = jump.target(source);
        let cross = target.and(self.b_dagger.as_ref()).map(build).transpose()?;
        held.allowances(limits)?;
        let target = target.filter(|&to| {
            cross
                .as_ref()
                .is_none_or(|op| op.target(source) == Some(to))
        });
        Ok(BlockJumps {
            jump,
            cross,
            target,
        })
    }
}
