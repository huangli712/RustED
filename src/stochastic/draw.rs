//
// Project : RustED (风荷)
// File    : src/stochastic/draw.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : what one start vector of the low-temperature methods adds to
//           a thermal estimate: the draw, the temperatures, the Gaussian
//           start vectors, the quantities of the totals and their variances
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::error::Error;
use crate::iterative::Rng;

use crate::iterative::{normalize, project};

use super::gaussian_unit;

/// What one start vector adds to the sums of a thermal estimate, per
/// inverse temperature, on the scale of its `shift`: the rows of
/// `observables + 4` numbers. The partition function
/// `<r| e^{-beta (H - shift)} |r>`, the first two moments of the energy,
/// `<psi|O|psi>` per observable for
/// `|psi> = e^{-beta (H - shift) / 2} |r>`, and a zero in the place of
/// the share of the low states of `ltlm`. The moments are taken in the
/// form of the method: `<psi|H|psi>` and `<psi|H^2|psi>` by `ltlm`, the
/// spectral measure of the Krylov space by `canonical_tpq`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Draw {
    /// The lowest Ritz value of the Krylov space of the start vector.
    pub(super) shift: f64,

    /// One row per inverse temperature.
    pub(super) rows: Vec<Vec<f64>>,
}

/// The inverse temperatures of a call, and their halves: the exponents of
/// the vectors `|psi>`.
#[derive(Clone, Copy)]
pub(super) struct Temperatures<'a> {
    /// The inverse temperatures.
    pub(super) betas: &'a [f64],

    /// Their halves, `beta / 2`.
    pub(super) halves: &'a [f64],
}

/// The bytes one start vector adds to the records kept for the
/// reduction: its record and, per inverse temperature, the slot of a row
/// and the row of `4 + observables` numbers.
pub(super) fn per_draw(betas: usize, observables: usize) -> Option<usize> {
    observables
        .checked_add(4)?
        .checked_mul(8)?
        .checked_add(size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Draw>())
}

/// The Gaussian start vector `r` of the block `b`: the vector of the
/// generator of the `seed` for it, projected onto the complement of the
/// `low` states and normalized, isotropic in that complement. Without
/// `low` states it is the Gaussian vector itself, the start of
/// `canonical_tpq`.
pub(super) fn gaussian_start(
    seed: u64,
    b: usize,
    r: usize,
    dim: usize,
    low: &[Vec<Complex>],
) -> Vec<Complex> {
    // mixed as `ftlm` mixes the seeds of its start vectors, and never
    // zero: a state of zero is one the generator would keep
    let mixed = (seed
        ^ (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (r as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        | 1;
    let mut rng = Rng(mixed);
    let mut v = gaussian_unit(dim, &mut rng);
    project(&mut v, low);
    normalize(&mut v);
    v
}

/// The refusal of the observable `o` on the block `b`, reported for the
/// `caller`: what is not a question of memory is reported as an input
/// the caller cannot take, its cause in the message.
pub(super) fn refused(caller: &str, o: usize, b: usize, error: Error) -> Error {
    match error {
        Error::CapacityExceeded { .. } => error,
        error => Error::InvalidInput(format!(
            "{caller}: the observable {o} cannot be taken on the block {b}: {error}"
        )),
    }
}

/// Every quantity of the totals `t` at the inverse temperature `beta`,
/// the sums shifted by `e_ref`: the partition function, the energy, the
/// heat capacity, the entropy, the observables and the share of the low
/// states. The free energy is taken from the partition function apart.
pub(super) fn quantities(beta: f64, e_ref: f64, t: &[f64]) -> Vec<f64> {
    let (z, a, b) = (t[0], t[1], t[2]);
    let u = a / z;
    let mut found = vec![
        z,
        u,
        beta * beta * (b / z - u * u),
        z.ln() + beta * (u - e_ref),
    ];
    found.extend(t[3..t.len() - 1].iter().map(|&value| value / z));
    found.push(t[t.len() - 1] / z);
    found
}

/// The variances of the quantities by the stratified Jackknife over the
/// start vectors. `base` is the exact part of the totals, the low states;
/// `strata` the weight of one start vector of every block, `D_b - M_b`,
/// with the rows of its start vectors on the scale of the reference
/// energy; `quantities` gives the quantities of the totals. For every
/// start vector `r` of a block of `R` start vectors the totals without
/// it, the random part of the block rescaled to `R - 1` start vectors,
/// give `theta_{b,-r}`, and the variance of a quantity is
/// `sum_b (R - 1) / R sum_r (theta_{b,-r} - mean_r theta_{b,-r})^2`. A
/// block of fewer than two start vectors contributes nothing.
pub(super) fn stratified(
    base: &[f64],
    strata: &[(f64, &[Vec<f64>])],
    quantities: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let mut totals = base.to_vec();
    for (weight, rows) in strata {
        for row in rows.iter() {
            for (total, &value) in totals.iter_mut().zip(row.iter()) {
                *total += weight / rows.len() as f64 * value;
            }
        }
    }
    let mut variances = vec![0.0; quantities(&totals).len()];
    for (weight, rows) in strata {
        let count = rows.len();
        if count < 2 {
            continue;
        }
        let sums: Vec<f64> = (0..totals.len())
            .map(|w| rows.iter().map(|row| row[w]).sum())
            .collect();
        let deviations: Vec<Vec<f64>> = rows
            .iter()
            .map(|row| {
                let mut without = totals.clone();
                for ((total, &sum), &value) in without.iter_mut().zip(&sums).zip(row.iter()) {
                    // the random part of the block without the start
                    // vector, rescaled to `count - 1` of them
                    *total += weight * ((sum - value) / (count - 1) as f64 - sum / count as f64);
                }
                quantities(&without)
            })
            .collect();
        for (q, variance) in variances.iter_mut().enumerate() {
            let mean = deviations.iter().map(|d| d[q]).sum::<f64>() / count as f64;
            *variance += (count - 1) as f64 / count as f64
                * deviations
                    .iter()
                    .map(|d| (d[q] - mean) * (d[q] - mean))
                    .sum::<f64>();
        }
    }
    variances
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stratified Jackknife on data by hand: two blocks of three
    /// start vectors, of the weights `2` and `1`, over the totals `1`.
    /// For the first total the estimate is `23 / 3`, without a start
    /// vector of the first block `26 / 3`, `20 / 3` and `23 / 3`, without
    /// one of the second `7`, `51 / 6` and `45 / 6`: the variance
    /// `2 / 3 (1 + 1 + 0) + 2 / 3 (4 / 9 + 25 / 36 + 1 / 36)`,
    /// `4 / 3 + 7 / 9 = 19 / 9`. For the ratio of the two totals it is
    /// `0.0563032 + 0.0387765 = 0.0950797`. A block of one start vector
    /// changes the totals and contributes no variance.
    #[test]
    fn the_stratified_jackknife_is_the_hand_formula() {
        let first = [vec![1.0, 2.0], vec![3.0, 5.0], vec![2.0, 1.0]];
        let second = [vec![4.0, 1.0], vec![1.0, 3.0], vec![3.0, 2.0]];
        let base = [1.0, 1.0];
        let of = |t: &[f64]| vec![t[0], t[1] / t[0]];
        let strata = [(2.0, first.as_slice()), (1.0, second.as_slice())];
        let found = stratified(&base, &strata, of);
        let linear = 19.0 / 9.0;
        assert!(
            (found[0] - linear).abs() <= 1e-14,
            "{} against {linear}",
            found[0]
        );
        let ratio = 0.056_303_2 + 0.038_776_5;
        assert!(
            (found[1] - ratio).abs() <= 1e-6,
            "{} against {ratio}",
            found[1]
        );
        // a block of one start vector contributes nothing: the first
        // total keeps its variance
        let single = [vec![5.0, 5.0]];
        let strata = [
            (2.0, first.as_slice()),
            (1.0, second.as_slice()),
            (3.0, single.as_slice()),
        ];
        let again = stratified(&base, &strata, of);
        assert!(
            (again[0] - linear).abs() <= 1e-14,
            "{} against {linear}",
            again[0]
        );
    }
}
