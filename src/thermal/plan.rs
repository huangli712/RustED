//
// Project : RustED (风荷)
// File    : src/thermal/draw.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the plan of the draws of the low-temperature methods: the
//           temperatures, the samples of a block, and the admission and the
//           sampling of its draws
//

use crate::error::Error;
use crate::ops::Action;
use crate::sampling::{Held, Limits, Path, StartKind};

use crate::sampling::{over, path, sample_peak, small_problem, uncountable};
use crate::thermal::stratified::per_draw;

/// The inverse temperatures of a call, and their halves: the exponents of
/// the vectors `|psi>`.
#[derive(Clone, Copy)]
pub(crate) struct Temperatures<'a> {
    /// The inverse temperatures.
    pub(crate) betas: &'a [f64],

    /// Their halves, `beta / 2`.
    pub(crate) halves: &'a [f64],
}

/// What the draws of one block need to be admitted.
pub(crate) struct Plan {
    /// The states of the block.
    pub(crate) dim: usize,

    /// The Krylov vectors one start vector takes at most.
    pub(crate) krylov: usize,

    /// The inverse temperatures.
    pub(crate) betas: usize,

    /// The observables, without the Hamiltonian.
    pub(crate) observables: usize,

    /// The images of one start vector: the observables and what else it
    /// keeps.
    pub(crate) images: usize,

    /// The start vectors of the block.
    pub(crate) samples: usize,
}

/// The number of the start vectors of a block of `dim` states: the
/// `samples` of a random start, the states of the block for a basis
/// start.
pub(crate) fn samples_of(dim: usize, start: StartKind, samples: usize) -> usize {
    match start {
        StartKind::Random => samples,
        StartKind::Basis => dim,
    }
}
