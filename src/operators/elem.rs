//
// Project : RustED (风荷)
// File    : src/operators/elem.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the elementary operators acting on a single factor
//

use crate::hilbert::FactorId;

/// An elementary operator acting on one factor, ordered by kind, then
/// by factor and occupation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Elem {
    /// Annihilate the factor: `c` for a fermion, `b` for a boson.
    Annihilate(FactorId),

    /// Create in the factor: `c^dag` for a fermion, `b^dag` for a boson.
    Create(FactorId),

    /// Number operator `c^dag c` or `b^dag b`.
    Number(FactorId),

    /// Project onto the occupation `v` of the factor.
    Project(FactorId, usize),

    /// Spin raising operator `S^+` of a spin factor.
    Splus(FactorId),

    /// Spin lowering operator `S^-` of a spin factor.
    Sminus(FactorId),

    /// Spin projection `S^z` of a spin factor.
    Sz(FactorId),
}

impl Elem {
    /// The factor the operator acts on.
    pub fn factor(&self) -> FactorId {
        match self {
            Elem::Annihilate(id)
            | Elem::Create(id)
            | Elem::Number(id)
            | Elem::Project(id, _)
            | Elem::Splus(id)
            | Elem::Sminus(id)
            | Elem::Sz(id) => *id,
        }
    }

    /// The Hermitian conjugate operator.
    pub fn dagger(&self) -> Elem {
        match self {
            Elem::Annihilate(id) => Elem::Create(*id),
            Elem::Create(id) => Elem::Annihilate(*id),
            Elem::Number(id) => Elem::Number(*id),
            Elem::Project(id, v) => Elem::Project(*id, *v),
            Elem::Splus(id) => Elem::Sminus(*id),
            Elem::Sminus(id) => Elem::Splus(*id),
            Elem::Sz(id) => Elem::Sz(*id),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Double conjugation is the identity on every operator.
    #[test]
    fn dagger_is_an_involution() {
        let id = FactorId::new(0);
        for elem in [
            Elem::Annihilate(id),
            Elem::Create(id),
            Elem::Number(id),
            Elem::Project(id, 2),
            Elem::Splus(id),
            Elem::Sminus(id),
            Elem::Sz(id),
        ] {
            assert_eq!(elem.dagger().dagger(), elem);
            assert_eq!(elem.factor(), id);
        }
        assert_eq!(Elem::Annihilate(id).dagger(), Elem::Create(id));
        assert_eq!(Elem::Splus(id).dagger(), Elem::Sminus(id));
    }
}
