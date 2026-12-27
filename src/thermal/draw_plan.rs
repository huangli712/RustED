//
// Project : RustED (风荷)
// File    : src/thermal/draw_plan.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the plan of the draws of the low-temperature methods: the
//           temperatures, the samples of a block and what its draws need
//           to be admitted
//

use crate::sampling::StartKind;

/// The inverse temperatures of a call, and their halves: the exponents of
/// the vectors `|psi>`.
#[derive(Clone, Copy)]
pub(super) struct Temperatures<'a> {
    /// The inverse temperatures.
    pub(super) betas: &'a [f64],

    /// Their halves, `beta / 2`.
    pub(super) halves: &'a [f64],
}

/// What the draws of one block need to be admitted.
pub(super) struct DrawPlan {
    /// The states of the block.
    pub(super) dim: usize,

    /// The Krylov vectors one start vector takes at most.
    pub(super) krylov: usize,

    /// The inverse temperatures.
    pub(super) betas: usize,

    /// The observables, without the Hamiltonian.
    pub(super) observables: usize,

    /// The images of one start vector: the observables and what else it
    /// keeps.
    pub(super) images: usize,

    /// The start vectors of the block.
    pub(super) samples: usize,
}

/// The number of the start vectors of a block of `dim` states: the
/// `samples` of a random start, the states of the block for a basis
/// start.
pub(super) fn samples_of(dim: usize, start: StartKind, samples: usize) -> usize {
    match start {
        StartKind::Random => samples,
        StartKind::Basis => dim,
    }
}
