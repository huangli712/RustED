//
// Project : RustED (风荷)
// File    : src/impurity/lanczos_types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : settings and report of the Lanczos impurity solver
//

use crate::krylov::EigensolverOpts;

/// The impurity solver on the lowest eigenpairs of the blocks, for an
/// impurity whose full spectrum is out of reach. The thermally relevant
/// eigenpairs of every conserved block come from a Lanczos enumeration by
/// the rule of the weight, `cutoff` and `max_states`: the blocks in the
/// order of their lowest state, in a block the states in ascending order
/// up to the first one the `cutoff` leaves out. The Matsubara and the
/// retarded Green's functions are the sums of the resolvents
/// `q(z) = <u | (z - H)^-1 | u'>` of the Hamiltonian between the starts
/// `c^dag |n>` and `c |n>` of the kept states `|n>`, on the blocks the
/// starts land in. A start gives one Arnoldi factorization, whose
/// shifted Krylov spaces solve every frequency at once, and every
/// resolvent is certified by its true residual (`arnoldi_resolvent`):
/// the solve fails when one is not. The bath of the impurity modes, the
/// Weiss field and the self-energy are those of `FullSpectrumSolver`.
///
/// The kept states are normalized by their own partition function and
/// the weight of the states left out is not corrected:
/// `LanczosReport::omitted` is a conditional estimate of it, not a
/// certificate. A start is dropped when its vector vanishes; the
/// `krylov` at least the dimension of a target block makes its
/// resolvents exact, and brings back none of the states left out.
#[derive(Clone, Debug)]
pub struct LanczosSolver {
    /// The rule of the kept states: a state of shifted weight at most
    /// `cutoff Z_0` is left out, `Z_0` the sum over the blocks of the
    /// shifted weights of their lowest states. A state of normalized
    /// weight above `cutoff / (1 - N cutoff)` is kept, `N` the number
    /// of the blocks: the rule of the normalized weight itself while
    /// `cutoff` is far below `1 / N`. Finite, in `[0, 1)`, `1e-9` by
    /// default.
    pub cutoff: f64,

    /// The largest number of kept states over all the blocks. The blocks
    /// are taken in the order of their lowest state, the one of the
    /// ground state first, so the limit leaves out the blocks of the
    /// least weight: the report tells by `capped` that the limit ended
    /// the enumeration. A positive number, `20` by default. A small
    /// limit keeps the ground state and the states about it only, and
    /// may leave whole sectors out. Raise it until `capped` is false.
    pub max_states: usize,

    /// The largest number of Krylov vectors of the Arnoldi factorization
    /// of a start, its basis at most. A positive number, `200` by
    /// default. The basis a resolvent needs grows with the width of the
    /// spectrum and shrinks with the distance of the lowest Matsubara
    /// point from the real axis, for the `tolerance` of `1e-10` at
    /// `beta = 20`: on the blocks of 1,225 states of six bath levels
    /// per spin the worst residual of a start is `8.6e-7` on 200
    /// vectors and `1.9e-11` on 400; on the blocks of 15,876 states of
    /// eight bath levels per spin it is `4.2e-8` on 200 vectors and
    /// `6.1e-10` on 400, and the start is certified on 512. The default
    /// then ends in `Error::NotConverged`, and `krylov` is to be raised.
    pub krylov: usize,

    /// The true residual a resolvent is certified to, relative to the
    /// norm of its start. Finite and positive, `1e-10` by default.
    pub tolerance: f64,

    /// The bytes the Arnoldi bases, the projected matrices and the
    /// solutions may take. `VECTOR_BUDGET` by default.
    pub budget: usize,

    /// The options of the Lanczos searches for the lowest eigenpairs.
    pub lanczos: EigensolverOpts,
}

/// What the solve of `LanczosSolver` kept, and what certifies it.
#[derive(Clone, Copy, Debug)]
pub struct LanczosReport {
    /// The number of the kept eigenpairs, over all the blocks.
    pub kept: usize,

    /// The bound `sum_p b_p / Z_K` on the shifted weight of the omitted
    /// states over the shifted partition function `Z_K` of the kept
    /// ones: the whole weight of a block left out, and `(D_p - k_p)`
    /// times the weight of the state that ended an entered block, which
    /// counts every state left in it at that weight. A conditional
    /// estimate, not a certificate: it is about `cutoff` times the
    /// dimension of a block that ends by the rule, and the Green's
    /// functions are normalized by `Z_K` alone.
    pub omitted: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left.
    pub capped: bool,

    /// The largest true residual of a resolvent over the norm of its
    /// start, over every start and every frequency. At most the
    /// `tolerance`: the solve fails otherwise.
    pub max_residual: f64,

    /// The largest deviation, over the frequencies and the pairs of
    /// modes, of `G_ab(z)` from `conj(G_ba(conj z))` and of `F_ab(z)`
    /// from `-F_ba(-z)`. The two sides come from the resolvents of two
    /// different starts, so the figure is a consistency check of the
    /// solves at the level of their residuals; the solve does not fail
    /// on it.
    pub asymmetry: f64,

    /// The products `H x`: the Arnoldi recursions and the certificates,
    /// every start and every round of the bases.
    pub products: usize,
}
