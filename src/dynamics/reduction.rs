//
// Project : RustED (风荷)
// File    : src/dynamics/reduction.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spectral records of individual start vectors, their thermal
//           reweighting and the stratified errors of the sampled spectra
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::dynamics::DynamicalSpectrum;
use crate::error::Error;
use crate::sampling::{Kept, SampleEstimate};

use crate::budget::uncountable;
use crate::sampling::{stratified_variances, stratum_totals};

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

/// The bytes the reduction of `count` samples of `width` frequencies at
/// `betas` inverse temperatures takes beside the `held` bytes: the real
/// and the imaginary rows of one inverse temperature, `8` bytes a
/// number, the two lists that hold them and a sample pointer a sample,
/// and the outputs, a spectrum of `width` complex numbers, its sampling
/// errors and its integrated weight per inverse temperature.
///
/// # Errors
/// Returns `Error::CapacityExceeded` for a byte count no `usize` can
/// hold.
pub(super) fn dynamics_reduction_bytes(
    limit: usize,
    width: usize,
    betas: usize,
    count: usize,
    held: usize,
) -> Result<usize, Error> {
    let row = width
        .checked_add(2)
        .and_then(|n| n.checked_mul(16))
        .and_then(|n| n.checked_add(2 * size_of::<Vec<f64>>() + size_of::<&IndexedSpectrum>()));
    let outputs = width
        .checked_mul(size_of::<Complex>() + size_of::<f64>())
        .and_then(|n| n.checked_add(size_of::<SampleEstimate>()))
        .and_then(|n| n.checked_mul(betas));
    row.and_then(|row| row.checked_mul(count))
        .and_then(|rows| outputs.and_then(|outputs| rows.checked_add(outputs)))
        .and_then(|n| n.checked_add(held))
        .ok_or(uncountable(limit))
}

/// The correlation function at every inverse temperature from what the
/// start vectors add: every start vector rescaled to the reference
/// energy, the lowest Ritz value met, and weighted by `D_b / R_b`; the
/// ratios of the numerators to the denominators, with the standard
/// errors of the stratified Jackknife over the start vectors. The `held`
/// bytes the call keeps are counted beside the rows of the reduction,
/// one inverse temperature at a time, and the outputs, within the
/// `limit`.
///
/// # Errors
/// Returns `Error::InvalidInput` for no start vector, an invalid partition
/// sum, or a non-finite mean or variance, and
/// `Error::CapacityExceeded` when the rows of the reduction and the
/// outputs do not fit beside what is held.
pub(super) fn reduce_dynamics(
    caller: &str,
    betas: &[f64],
    omega: &[f64],
    held: usize,
    limit: usize,
    dims: &[usize],
    samples: &[&IndexedSpectrum],
) -> Result<DynamicalSpectrum, Error> {
    // the reference energy: the lowest Ritz value met
    let e_0 = samples
        .iter()
        .map(|sample| sample.lines.shift)
        .fold(f64::INFINITY, f64::min);
    if !e_0.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{caller}: the blocks hold no start vector"
        )));
    }
    let width = omega.len();
    // the rows of one inverse temperature, and the outputs
    let needed = dynamics_reduction_bytes(limit, width, betas.len(), samples.len(), held)?;
    if needed > limit {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit,
        });
    }
    let mut value = Vec::with_capacity(betas.len());
    let mut sampling_error = Vec::with_capacity(betas.len());
    let mut integrated_weight = Vec::with_capacity(betas.len());
    for (k, &beta) in betas.iter().enumerate() {
        // every start vector rescaled to the reference energy, by block:
        // the real rows and the imaginary ones
        let real = rescaled(samples, dims, beta, e_0, k, |sample, k| {
            &sample.lines.rows[k]
        });
        let imaginary = rescaled(samples, dims, beta, e_0, k, |sample, k| {
            &sample.lines.imaginary[k]
        });
        let strata: Vec<(f64, &[Vec<f64>])> = real
            .iter()
            .map(|(weight, rows)| (*weight, rows.as_slice()))
            .collect();
        let other: Vec<(f64, &[Vec<f64>])> = imaginary
            .iter()
            .map(|(weight, rows)| (*weight, rows.as_slice()))
            .collect();
        let base = vec![0.0; width + 2];
        let totals = stratum_totals(&base, &strata);
        let other_totals = stratum_totals(&base, &other);
        // the numerators over the denominator
        let z = totals[width + 1];
        if !z.is_finite() || z <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "{caller}: the partition sum must be finite and positive"
            )));
        }
        let of =
            |t: &[f64]| -> Vec<f64> { t[..=width].iter().map(|&x| x / t[width + 1]).collect() };
        let variances = stratified_variances(&base, &strata, of);
        let other_variances = stratified_variances(&base, &other, of);
        // Check both components before `max` can hide a NaN in just one.
        if variances
            .iter()
            .chain(&other_variances)
            .any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(Error::InvalidInput(format!(
                "{caller}: the sampling variance must be finite and non-negative"
            )));
        }
        value.push(
            (0..width)
                .map(|w| Complex::new(totals[w] / z, other_totals[w] / z))
                .collect(),
        );
        // the larger standard error of the two parts
        sampling_error.push(
            (0..width)
                .map(|w| variances[w].max(other_variances[w]).sqrt())
                .collect(),
        );
        integrated_weight.push(SampleEstimate {
            mean: totals[width] / z,
            error: variances[width].sqrt(),
        });
    }
    DynamicalSpectrum {
        omega: omega.to_vec(),
        value,
        sampling_error,
        integrated_weight,
        truncation: Vec::new(),
    }
    .checked_means(caller)
}

/// The rows of every start vector at the inverse temperature of the row
/// `k`, rescaled to the reference energy `e_0` and gathered by block:
/// `pick` the real or the imaginary row of a start vector.
fn rescaled<'a>(
    samples: &[&'a IndexedSpectrum],
    dims: &[usize],
    beta: f64,
    e_0: f64,
    k: usize,
    pick: impl Fn(&'a IndexedSpectrum, usize) -> &'a Vec<f64>,
) -> Vec<(f64, Vec<Vec<f64>>)> {
    let mut scaled: Vec<(f64, Vec<Vec<f64>>)> = Vec::new();
    let mut last = usize::MAX;
    for &sample in samples {
        let scale = (-beta * (sample.lines.shift - e_0)).exp();
        let row = pick(sample, k)
            .iter()
            .map(|&x| scale * x)
            .collect::<Vec<f64>>();
        if sample.b != last {
            scaled.push((dims[sample.b] as f64, Vec::new()));
            last = sample.b;
        }
        let block = scaled.len() - 1;
        scaled[block].1.push(row);
    }
    scaled
}
