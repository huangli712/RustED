//
// Project : RustED (风荷)
// File    : src/krylov_spectrum/draw.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : what one start vector of the low-temperature methods adds to
//           a thermal estimate: the draw, the temperatures, the Gaussian
//           start vectors, the quantities of the totals and their
//           variances, and the admission and the sampling of the draws of
//           a block
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::error::Error;
use crate::ops::Action;
use crate::rng::Rng;

use super::{Held, Limits, Path, StartKind};

use crate::rng::mixed;
use crate::vector::{normalize, project};

use super::{gaussian_unit, over, path, sample_peak, small_problem, uncountable};

/// The number of the start vectors of a block of `dim` states: the
/// `samples` of a random start, the states of the block for a basis
/// start, none for a block without a state.
pub(crate) fn samples_of(dim: usize, start: StartKind, samples: usize) -> usize {
    if dim == 0 {
        return 0;
    }
    match start {
        StartKind::Random => samples,
        StartKind::Basis => dim,
    }
}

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
pub(crate) struct Draw {
    /// The lowest Ritz value of the Krylov space of the start vector.
    pub(crate) shift: f64,

    /// One row per inverse temperature.
    pub(crate) rows: Vec<Vec<f64>>,
}

/// The inverse temperatures of a call, and their halves: the exponents of
/// the vectors `|psi>`.
#[derive(Clone, Copy)]
pub(crate) struct Temperatures<'a> {
    /// The inverse temperatures.
    pub(crate) betas: &'a [f64],

    /// Their halves, `beta / 2`.
    pub(crate) halves: &'a [f64],
}

/// The bytes one start vector adds to the records kept for the
/// reduction: its record and, per inverse temperature, the slot of a row
/// and the row of `4 + observables` numbers.
pub(crate) fn per_draw(betas: usize, observables: usize) -> Option<usize> {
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
pub(crate) fn gaussian_start(
    seed: u64,
    b: usize,
    r: usize,
    dim: usize,
    low: &[Vec<Complex>],
) -> Vec<Complex> {
    // mixed as `ftlm` mixes the seeds of its start vectors, and never
    // zero: a state of zero is one the generator would keep
    let mut rng = Rng(mixed(seed, b, r) | 1);
    let mut v = gaussian_unit(dim, &mut rng);
    project(&mut v, low);
    normalize(&mut v);
    v
}

/// The refusal of the observable `o` on the block `b`, reported for the
/// `caller`: what is not a question of memory is reported as an input
/// the caller cannot take, its cause in the message.
pub(crate) fn refused(caller: &str, o: usize, b: usize, error: Error) -> Error {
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
pub(crate) fn quantities(beta: f64, e_ref: f64, t: &[f64]) -> Vec<f64> {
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

/// The totals of the exact part `base` and of the `strata`: every
/// row of a stratum taken with the weight of one of its start vectors.
pub(crate) fn stratum_totals(base: &[f64], strata: &[(f64, &[Vec<f64>])]) -> Vec<f64> {
    let mut totals = base.to_vec();
    for (weight, rows) in strata {
        for row in rows.iter() {
            for (total, &value) in totals.iter_mut().zip(row.iter()) {
                *total += weight / rows.len() as f64 * value;
            }
        }
    }
    totals
}

/// The rows of the `draws` at the inverse temperature of index `j`, on
/// the scale of the reference energy `shift`: the row of a draw times
/// `exp(-beta (shift_draw - shift))`.
pub(crate) fn rescaled(draws: &[Draw], j: usize, beta: f64, shift: f64) -> Vec<Vec<f64>> {
    draws
        .iter()
        .map(|draw| {
            let scale = (-beta * (draw.shift - shift)).exp();
            draw.rows[j]
                .iter()
                .map(|&value| scale * value)
                .collect::<Vec<f64>>()
        })
        .collect()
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
pub(crate) fn stratified(
    base: &[f64],
    strata: &[(f64, &[Vec<f64>])],
    quantities: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let totals = stratum_totals(base, strata);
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

/// Admit the draws of a block of the `plan` within the `budget` and the
/// `limits`: the small dense problem of every start vector is refused,
/// then the path of the block and the peak of one sample are found,
/// refused before any large allocation; a peak beyond the limits is
/// refused; the records of the block are counted before its start
/// vectors start. Gives the path of the block, what may be held at once
/// and the records of the block.
///
/// # Errors
/// Returns the errors of `small_problem` and `path`,
/// `Error::CapacityExceeded` for a peak beyond the limits or a number of
/// records that cannot be counted, and the errors of `Held::admit`.
pub(crate) fn admit_draws(
    held: &mut Held,
    action: &Action,
    plan: Plan,
    budget: usize,
    limits: Limits,
) -> Result<(Path, usize, usize), Error> {
    let Plan {
        dim,
        krylov,
        betas,
        observables,
        images,
        samples,
    } = plan;
    small_problem(krylov)?;
    let path = path(dim, krylov, betas, images, budget)?;
    let peak = sample_peak(action, krylov, path, betas, images).ok_or(uncountable(limits.total))?;
    if peak > limits.total {
        return Err(Error::CapacityExceeded {
            requested: peak,
            limit: limits.total,
        });
    }
    let records = per_draw(betas, observables)
        .and_then(|per| per.checked_mul(samples))
        .ok_or(uncountable(limits.total))?;
    let at_once = held.admit(records, peak, budget, limits)?;
    Ok((path, at_once, records))
}

/// The `count` draws of a block by `one`: in parallel when the operator
/// of the block takes the threads, the start vectors one at a time,
/// outside the pools of `over`; else `at_once` of them at a time.
pub(crate) fn draw_all<T: Send>(
    action: &Action,
    count: usize,
    at_once: usize,
    one: impl Fn(usize) -> Result<T, Error> + Sync + Send,
) -> Result<Vec<T>, Error> {
    if action.rows_parallel() {
        (0..count).map(one).collect::<Result<Vec<_>, Error>>()
    } else {
        over(count, at_once, one)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The totals are the exact part plus the rows of the strata, each
    /// with the weight of one of its start vectors; the rescaled rows are
    /// those of the draws times their factor on the new scale.
    #[test]
    fn the_totals_and_the_rescaled_rows() {
        let first = [vec![1.0, 0.0], vec![3.0, 0.0]];
        let second = [vec![10.0, 10.0]];
        let strata = [(0.5, first.as_slice()), (2.0, second.as_slice())];
        // 1 + 0.5 / 2 * (1 + 3) + 2 * 10, 2 + 2 * 10
        assert_eq!(stratum_totals(&[1.0, 2.0], &strata), vec![22.0, 22.0]);

        let draws = [Draw {
            shift: 1.5,
            rows: vec![vec![2.0, -4.0]],
        }];
        let scale = (-0.5f64 * (1.5 - 0.5)).exp();
        assert_eq!(
            rescaled(&draws, 0, 0.5, 0.5),
            vec![vec![scale * 2.0, scale * -4.0]]
        );
    }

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
