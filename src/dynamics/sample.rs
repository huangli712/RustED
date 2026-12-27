//
// Project : RustED
// File    : src/dynamics/sample.rs
// Purpose : the spectral records of individual start vectors
//

use std::mem::size_of;

use crate::sampling::Kept;

/// The contributions of a start vector on the scale of its `shift`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SampleSpectrum {
    /// The lowest Ritz value of the Krylov space of the start vector.
    pub(super) shift: f64,

    /// One row per inverse temperature: real spectral numerators, their
    /// unbroadened integral and the denominator.
    pub(super) rows: Vec<Vec<f64>>,

    /// The imaginary numerators and integral with the same denominator.
    pub(super) imaginary: Vec<Vec<f64>>,
}

/// A spectrum identified by the block and start vector of the full trace.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct IndexedSpectrum {
    pub(super) b: usize,
    pub(super) i: usize,
    pub(super) lines: SampleSpectrum,
}

impl Kept for IndexedSpectrum {
    fn place(&self) -> (usize, usize) {
        (self.b, self.i)
    }

    fn shift(&self) -> f64 {
        self.lines.shift
    }

    fn rows(&self) -> &[Vec<f64>] {
        &self.lines.rows
    }
}

/// The real and imaginary rows retained for one sample, including their slots.
pub(super) fn lines_bytes(omega: usize, betas: usize) -> Option<usize> {
    omega
        .checked_add(2)?
        .checked_mul(2 * size_of::<f64>())?
        .checked_add(2 * size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<SampleSpectrum>())
}
