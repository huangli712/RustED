//
// Project : RustED (风荷)
// File    : src/operators/oddness.rs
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
/// afterwards, by `Expr::transitions`.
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

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;

    use crate::hilbert::FactorId;

    use crate::testing::mixed_with_boson;

    /// Only the ladder operators of the fermions count: a number
    /// operator, a boson and a spin leave an operator even, one ladder
    /// operator makes it odd, terms of both parities and no term at all
    /// are neither.
    #[test]
    fn oddness_counts_the_fermionic_ladder_operators() {
        let (space, [up, down, boson, spin]) = mixed_with_boson(1, 1);
        let outside = FactorId::new(9);
        let of = |ops: Vec<Elem>| oddness(&space, &Expr::new(Complex::ONE, ops));
        for ops in [
            vec![Elem::Number(up)],
            vec![Elem::Create(up), Elem::Annihilate(down)],
            vec![Elem::Annihilate(boson), Elem::Create(boson)],
            vec![Elem::Splus(spin), Elem::Sz(spin)],
            vec![Elem::Create(outside), Elem::Annihilate(outside)],
            Vec::new(),
        ] {
            assert_eq!(of(ops), Some(false));
        }
        for ops in [
            vec![Elem::Create(up)],
            vec![Elem::Annihilate(down), Elem::Number(up), Elem::Sz(spin)],
            vec![
                Elem::Create(up),
                Elem::Annihilate(down),
                Elem::Annihilate(up),
                Elem::Create(outside),
            ],
        ] {
            assert_eq!(of(ops), Some(true));
        }

        let mixed = Expr::new(Complex::ONE, vec![Elem::Create(up)])
            + Expr::new(Complex::ONE, vec![Elem::Number(up)]);
        assert_eq!(oddness(&space, &mixed), None);
        assert_eq!(oddness(&space, &Expr::from_terms(Vec::new())), None);
    }
}
