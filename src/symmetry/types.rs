//
// Project : RustED (风荷)
// File    : src/symmetry/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the input types of the symmetry methods: the members of an
//           SU(2) multiplet and the options of the automatic partition
//

use crate::hilbert::{FactorId, State};
use crate::operators::Expr;

/// A spin object of a free coupling tree, `Su2::with_tree`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Su2Unit {
    /// The spin-1/2 made of the spin-up and the spin-down mode of a
    /// fermion pair.
    Pair(FactorId, FactorId),

    /// The spin `S` of a spin-`S` factor.
    Spin(FactorId),
}

/// A member `|S, M, alpha>` of the coupled basis of the fixed coupling
/// tree, which couples the spin objects one by one: the fermion pairs
/// in the order they are given, then the spin-`S` factors. The label
/// `alpha` is the list of the intermediate total spins of the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Su2Member {
    /// Twice the total spin `S`.
    pub s2: usize,

    /// Twice the projection `M`.
    pub m2: isize,

    /// Twice the intermediate total spins of the tree. By `Su2::new`
    /// they are `S_1, ..., S_{n-1}`, the spin of the first `k` objects
    /// for `k < n`, the root alone left out; by `Su2::with_tree` every
    /// intermediate spin of the tree in its order, the root last.
    pub tree: Vec<usize>,

    /// The number of fermions of every pair.
    pub occupation: Vec<u8>,

    /// The bits of the factors that are not spin objects, the same for
    /// every state the member is made of.
    pub rest: State,
}

/// The options of the automatic partition.
#[derive(Clone, Default)]
pub struct PartitionOpts {
    /// The probe operators that must not break the subspaces: the
    /// states their non-zero elements connect are joined into one
    /// subspace, and a probe that moves a state out of the sectors is
    /// rejected. Their coefficients are evaluated at time 0.
    pub symmetry_breakers: Vec<Expr>,
}
