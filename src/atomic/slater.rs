//
// Project : RustED (风荷)
// File    : src/atomic/slater.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Slater integrals of the Coulomb interaction: the integrals of
//           a shell, between two shells and the set of them
//

/// An atomic shell of the angular momentum `l` and its direct Slater
/// integrals `F^k` for `k = 0, 2, ..., 2 l`.
#[derive(Clone, Debug, PartialEq)]
pub struct SlaterShell {
    /// The orbital angular momentum.
    pub l: usize,

    /// The direct integrals `F^0, F^2, ..., F^{2 l}`.
    pub f: Vec<f64>,
}

/// The Coulomb integrals between two distinct shells `a` and `b` of a
/// `SlaterShells`: the direct `F^k` for `k = 0, 2, ..., 2 min(l_a, l_b)` and
/// the exchange `G^k` for `k = |l_a - l_b|, |l_a - l_b| + 2, ...,
/// l_a + l_b`.
#[derive(Clone, Debug, PartialEq)]
pub struct InterShell {
    /// The first shell, its index in `SlaterShells::shells`.
    pub a: usize,

    /// The second shell, its index in `SlaterShells::shells`.
    pub b: usize,

    /// The direct integrals.
    pub f: Vec<f64>,

    /// The exchange integrals.
    pub g: Vec<f64>,
}

/// A set of atomic shells, the Coulomb integrals within the shells and
/// between the pairs of shells that are listed.
#[derive(Clone, Debug, PartialEq)]
pub struct SlaterShells {
    /// The shells.
    pub shells: Vec<SlaterShell>,

    /// The integrals between the pairs of shells, each pair at most
    /// once.
    pub inter: Vec<InterShell>,
}
