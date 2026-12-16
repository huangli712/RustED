//
// Project : RustED (风荷)
// File    : src/statmech/levels.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the eigenstate thermalization hypothesis: the statistics of
//           the levels
//

use crate::error::Error;

/// The relative distance below which two energies are one level.
const DEGENERATE: f64 = 1e-12;

/// The statistics of the levels of a spectrum, by `level_statistics`.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelStatistics {
    /// The distinct levels, ascending: the energies of one level merged
    /// into their mean.
    pub levels: Vec<f64>,

    /// The degeneracy of every level.
    pub degeneracies: Vec<usize>,

    /// The spacings `delta_n = E_{n + 1} - E_n` of the consecutive
    /// levels.
    pub spacings: Vec<f64>,

    /// The ratios `r_n = min(delta_n, delta_{n + 1}) / max(delta_n,
    /// delta_{n + 1})` of the consecutive spacings, in `[0, 1]`: a
    /// scale-free measure, the levels need no unfolding.
    pub ratios: Vec<f64>,

    /// The mean of the ratios: about `0.5307` for the Gaussian
    /// orthogonal ensemble, `0.5996` for the Gaussian unitary one and
    /// `0.3863` for uncorrelated levels.
    pub mean_ratio: f64,

    /// The fraction of the ratios in every one of `bins` bins of equal
    /// width on `[0, 1]`.
    pub histogram: Vec<f64>,

    /// The level density, the number of the spacings over the range of
    /// the spectrum: `(L - 1) / (E_max - E_min)`.
    pub density: f64,
}

/// The levels of the `energies` in ascending order: the ones within
/// `DEGENERATE (1 + |E|)` of their neighbour one level, at the mean
/// energy of its states. The degeneracies of the levels and the level of
/// every energy are returned with them.
pub(super) fn cluster(energies: &[f64]) -> (Vec<f64>, Vec<usize>, Vec<usize>) {
    // the sums of the energies and the numbers of the states of the levels
    let mut sums: Vec<f64> = Vec::new();
    let mut degeneracies: Vec<usize> = Vec::new();
    let mut level: Vec<usize> = Vec::with_capacity(energies.len());
    let mut previous = 0.0f64;
    for &energy in energies {
        match sums.last_mut() {
            Some(sum) if energy - previous <= DEGENERATE * (1.0 + energy.abs()) => {
                *sum += energy;
                *degeneracies.last_mut().expect("a level") += 1;
            }
            _ => {
                sums.push(energy);
                degeneracies.push(1);
            }
        }
        level.push(sums.len() - 1);
        previous = energy;
    }
    let levels = sums
        .iter()
        .zip(&degeneracies)
        .map(|(sum, &count)| sum / count as f64)
        .collect();
    (levels, degeneracies, level)
}

/// The statistics of the levels of the spectrum `evals`. The energies
/// are sorted and the ones within `1e-12 (1 + |E|)` of their neighbour
/// merged into one level, of the degeneracy met and the mean energy: a
/// degeneracy makes no spacing. The spacings of the consecutive levels
/// give the ratios of the consecutive spacings, their mean and their
/// histogram on `bins` bins of equal width on `[0, 1]`.
///
/// # Errors
/// Returns `Error::InvalidInput` for no bin, an energy that is not
/// finite and fewer than three distinct levels, which leave no ratio.
pub fn level_statistics(evals: &[f64], bins: usize) -> Result<LevelStatistics, Error> {
    if bins == 0 {
        return Err(Error::InvalidInput(
            "level_statistics: at least one bin".to_owned(),
        ));
    }
    if evals.iter().any(|e| !e.is_finite()) {
        return Err(Error::InvalidInput(
            "level_statistics: the energies are finite".to_owned(),
        ));
    }
    // the energies ascending, the ones within the tolerance of their
    // neighbour one level
    let mut sorted = evals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (levels, degeneracies, _) = cluster(&sorted);
    if levels.len() < 3 {
        return Err(Error::InvalidInput(format!(
            "level_statistics: at least three levels leave a ratio of spacings, got {}",
            levels.len()
        )));
    }
    let spacings: Vec<f64> = levels.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let ratios: Vec<f64> = spacings
        .windows(2)
        .map(|pair| pair[0].min(pair[1]) / pair[0].max(pair[1]))
        .collect();
    let mean_ratio = ratios.iter().sum::<f64>() / ratios.len() as f64;
    let mut histogram = vec![0.0f64; bins];
    for &ratio in &ratios {
        let bin = ((ratio * bins as f64) as usize).min(bins - 1);
        histogram[bin] += 1.0;
    }
    for fraction in &mut histogram {
        *fraction /= ratios.len() as f64;
    }
    let density = (levels.len() - 1) as f64 / (levels[levels.len() - 1] - levels[0]);
    Ok(LevelStatistics {
        levels,
        degeneracies,
        spacings,
        ratios,
        mean_ratio,
        histogram,
        density,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng as _, Xorshift64};

    use crate::dense::eigh;

    use crate::testing::hermitian;

    /// The ratios of the spacings of the levels in the middle of the
    /// spectra of `matrices` random Hermitian matrices of the `order`,
    /// real symmetric or complex: the levels of the index in
    /// `[order / 4, 3 order / 4)`, the middle half, away from the edges
    /// of the spectrum. One list of ratios per matrix, a fixed seed.
    fn middle_ratios(order: usize, real: bool, matrices: usize) -> Vec<Vec<f64>> {
        let mut rng = Xorshift64::new(2026_1206);
        let mut ratios = Vec::with_capacity(matrices);
        for _ in 0..matrices {
            let (values, _) = eigh(&hermitian(order, real, &mut rng)).expect("eigh");
            let found =
                level_statistics(&values[order / 4..3 * order / 4], 10).expect("the statistics");
            ratios.push(found.ratios);
        }
        ratios
    }

    /// The levels of `count` spacings drawn one after the other, the
    /// first level at zero.
    fn spaced_levels(count: usize, mut draw: impl FnMut() -> f64) -> Vec<f64> {
        let mut energy = 0.0f64;
        let mut levels = vec![0.0f64];
        for _ in 0..count {
            energy += draw();
            levels.push(energy);
        }
        levels
    }

    /// The Gaussian ensembles: with a fixed seed, about ten thousand
    /// ratios of the middle of the spectra of random real symmetric
    /// matrices average to `0.5307`, the orthogonal ensemble, and of
    /// random complex Hermitian matrices to `0.5996`, the unitary
    /// ensemble. Seven hundred matrices of the order 32 and four hundred
    /// and fifty of the order 48 take seconds in debug: the dense `eigh`
    /// is `O(n^3)`, ten thousand spacings of one matrix are out of reach.
    #[test]
    fn the_gaussian_ensembles_have_their_mean_ratio() {
        // `715` matrices of `14` ratios
        let ratios: Vec<f64> = middle_ratios(32, true, 715).into_iter().flatten().collect();
        assert_eq!(ratios.len(), 10010);
        let found = ratios.iter().sum::<f64>() / ratios.len() as f64;
        assert!(
            (found - 0.5307).abs() <= 0.02,
            "the orthogonal ensemble: {found}"
        );
        // `455` matrices of `22` ratios
        let ratios: Vec<f64> = middle_ratios(48, false, 455)
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(ratios.len(), 10010);
        let found = ratios.iter().sum::<f64>() / ratios.len() as f64;
        assert!(
            (found - 0.5996).abs() <= 0.02,
            "the unitary ensemble: {found}"
        );
    }

    /// Uncorrelated levels: ten thousand ratios of independent exponential
    /// spacings, the Poisson spectrum, average to `0.3863` and fill a
    /// histogram that sums to one. Independent uniform spacings average to
    /// `0.5`: they are no reference for the Poisson spectrum.
    #[test]
    fn uncorrelated_levels_average_to_the_poisson_value() {
        let mut rng = Xorshift64::new(2026_1206);
        let levels = spaced_levels(10001, || -(1.0 - rng.next_f64()).ln());
        let found = level_statistics(&levels, 10).expect("the statistics");
        assert_eq!(found.ratios.len(), 10000);
        assert!(
            (found.mean_ratio - 0.3863).abs() <= 0.01,
            "{}",
            found.mean_ratio
        );
        let total: f64 = found.histogram.iter().sum();
        assert!((total - 1.0).abs() <= 1e-12, "{total}");
        let levels = spaced_levels(10001, || rng.next_f64());
        let found = level_statistics(&levels, 10).expect("the statistics");
        assert!(
            (found.mean_ratio - 0.5).abs() <= 0.02,
            "{}",
            found.mean_ratio
        );
    }

    /// The ratios need no unfolding: a scale and a shift of the energies
    /// leave them, the density scales with the energies.
    #[test]
    fn the_ratios_need_no_unfolding() {
        let levels = [0.0, 1.0, 3.0, 6.0, 10.0];
        let found = level_statistics(&levels, 4).expect("the statistics");
        assert_eq!(found.degeneracies, vec![1; 5]);
        let expected = [0.5, 2.0 / 3.0, 0.75];
        for (x, y) in found.ratios.iter().zip(expected) {
            assert!((x - y).abs() <= 1e-15, "{x} against {y}");
        }
        let gap = found.mean_ratio - 23.0 / 36.0;
        assert!(gap.abs() <= 1e-15, "{gap}");
        let gap = found.density - 0.4;
        assert!(gap.abs() <= 1e-15, "{gap}");
        assert_eq!(found.histogram, vec![0.0, 0.0, 2.0 / 3.0, 1.0 / 3.0]);
        let scaled: Vec<f64> = levels.iter().map(|e| 100.0 + 37.0 * e).collect();
        let rescaled = level_statistics(&scaled, 4).expect("the statistics");
        assert_eq!(rescaled.ratios, found.ratios);
        let gap = rescaled.density - 0.4 / 37.0;
        assert!(gap.abs() <= 1e-15, "{gap}");
    }

    /// The degenerate levels are merged: the spacings, the ratios, the
    /// histogram and the density are those of the levels left.
    #[test]
    fn degenerate_levels_are_merged() {
        let evals = [2.0 + 3e-13, 0.0, 5.0, 1.0, 0.0, 1.0, 2.0, 1.0];
        let found = level_statistics(&evals, 2).expect("the statistics");
        assert_eq!(found.degeneracies, vec![2, 3, 2, 1]);
        assert_eq!(found.levels.len(), 4);
        assert_eq!(found.levels[0], 0.0);
        assert_eq!(found.levels[1], 1.0);
        let gap = found.levels[2] - (2.0 + 1.5e-13);
        assert!(gap.abs() <= 1e-15, "{gap}");
        assert_eq!(found.levels[3], 5.0);
        // the mean of the merged level carries the `3e-13`
        for (x, y) in found.spacings.iter().zip([1.0, 1.0, 3.0]) {
            assert!((x - y).abs() <= 1e-12, "{x} against {y}");
        }
        for (x, y) in found.ratios.iter().zip([1.0, 1.0 / 3.0]) {
            assert!((x - y).abs() <= 1e-12, "{x} against {y}");
        }
        let gap = found.mean_ratio - 2.0 / 3.0;
        assert!(gap.abs() <= 1e-12, "{gap}");
        assert_eq!(found.histogram, vec![0.5, 0.5]);
        let gap = found.density - 0.6;
        assert!(gap.abs() <= 1e-12, "{gap}");
    }

    /// No bin, an energy that is not finite and fewer than three levels
    /// are refused.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        assert!(level_statistics(&[0.0, 1.0, 2.0], 0).is_err());
        assert!(level_statistics(&[], 4).is_err());
        assert!(level_statistics(&[0.0, 1.0], 4).is_err());
        assert!(level_statistics(&[0.0, 0.0, 1.0], 4).is_err());
        assert!(level_statistics(&[0.0, f64::NAN, 1.0], 4).is_err());
        assert!(level_statistics(&[0.0, f64::INFINITY, 1.0], 4).is_err());
    }
}
