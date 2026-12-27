//
// Project : RustED (风荷)
// File    : src/operators/parity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : fermionic parity of an operator expression
//

use crate::hilbert::{Factor, Space};
use crate::operators::{Elem, Expr, Term};

/// Whether the operator `op` is odd in the fermionic ladder operators:
/// `Some(true)` when every term holds an odd number of them,
/// `Some(false)` when every term holds an even number, `None` when the
/// terms differ, the sign of a time ordering being then no number. A
/// mode outside the space is none of them: the operator is refused
/// afterwards, by the operator layer.
pub(crate) fn oddness(space: &Space, op: &Expr) -> Option<bool> {
    let count = |term: &Term| {
        term.ops
            .iter()
            .filter(|elem| {
                matches!(elem, Elem::Create(id) | Elem::Annihilate(id)
                    if space.storage_order().contains(id)
                        && matches!(space.factor(*id), Factor::Fermion { .. }))
            })
            .count()
    };
    let mut parities = op.terms().iter().map(|term| count(term) % 2 == 1);
    let first = parities.next()?;
    parities.all(|odd| odd == first).then_some(first)
}
