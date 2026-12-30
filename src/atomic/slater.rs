//
// Project : RustED (风荷)
// File    : src/atomic/slater.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Slater integrals of the Coulomb interaction: the integrals of
//           a shell, between two shells, the set of them and the layout of
//           their flat list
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
pub struct ShellPair {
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
    pub pairs: Vec<ShellPair>,
}

/// The number of the direct and of the exchange integrals of two
/// shells of the angular momenta `a` and `b`: as many `F^k` for
/// `k = 0, 2, ..., 2 min(a, b)` as `G^k` for `k = |a - b|`,
/// `|a - b| + 2, ..., a + b`.
pub(super) fn pair_integrals(a: usize, b: usize) -> usize {
    a.min(b) + 1
}

/// The full length of the flat list of the shells `l` and the position
/// of the `F^0` of every shell in it.
pub(super) fn slater_layout(l: &[usize]) -> (usize, Vec<usize>) {
    let (mut at, mut zeros) = (l[0] + 1, vec![0]);
    for b in 1..l.len() {
        for a in 0..b {
            at += 2 * pair_integrals(l[a], l[b]);
        }
        zeros.push(at);
        at += l[b] + 1;
    }
    (at, zeros)
}
