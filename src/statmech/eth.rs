//
// Project : RustED (风荷)
// File    : src/statmech/eth.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the eigenstate thermalization hypothesis: the statistics of
//           the levels and the diagonal ensemble
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::Expr;
use crate::realtime::SpectralQuench;

use crate::entanglement::{renyi_entropy, von_neumann_entropy};

/// The relative distance below which two energies are one level.
const DEGENERATE: f64 = 1e-12;

/// The weight per state below which a block of the diagonal ensemble is
/// left out of the Renyi entropies, the cutoff of `renyi_entropy`.
const WEIGHT: f64 = 1e-12;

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

/// The diagonal ensemble of a real-time evolution, by
/// `diagonal_ensemble`.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagonalEnsemble {
    /// The blocks `sum_E P_E rho0 P_E` of the diagonal ensemble in the
    /// eigenbasis of the post-quench Hamiltonian, per block of
    /// `SpectralQuench::post`: the coherence between two levels removed, the
    /// one inside a level kept.
    pub blocks: Vec<Matrix>,

    /// The levels over all the blocks, ascending: the eigenvalues within
    /// `1e-12 (1 + |E|)` of their neighbour merged into their mean.
    pub energies: Vec<f64>,

    /// The number of eigenstates of every level, over all the blocks.
    pub degeneracies: Vec<usize>,

    /// The probability of every level, `p_E = Tr[P_E rho0 P_E]`: the
    /// energy distribution of the diagonal ensemble, the trace of the
    /// initial density matrix over all the levels.
    pub probabilities: Vec<f64>,

    /// The mean energy `sum_E p_E E`.
    pub energy: f64,

    /// The von Neumann entropy `-Tr[rho_DE ln rho_DE]`, in units of
    /// `k_B`.
    pub entropy: f64,
}

impl DiagonalEnsemble {
    /// The block `b` of the diagonal ensemble, once the evolution has
    /// that block of that size: the ensemble was made from it.
    fn block(&self, b: usize, size: usize) -> Result<&Matrix, Error> {
        self.blocks
            .get(b)
            .filter(|block| block.nrows() == size && block.ncols() == size)
            .ok_or_else(|| {
                Error::InvalidInput(
                    "DiagonalEnsemble: the evolution is not the one of the diagonal ensemble"
                        .to_owned(),
                )
            })
    }

    /// `<O>_DE = Tr[rho_DE O]` for the operator `op` that leaves the
    /// blocks of the evolution, and `<O^2>_DE = Tr[rho_DE O^2]` with it
    /// for `square`.
    fn moments(
        &self,
        real_time: &SpectralQuench,
        op: &Expr,
        square: bool,
    ) -> Result<(Complex, Complex), Error> {
        let post = real_time.post();
        let (mut mean, mut second) = (Complex::ZERO, Complex::ZERO);
        for (b, block) in post.blocks().iter().enumerate() {
            let ensemble = self.block(b, block.basis.len())?;
            let rotated = post.op_in_eigenbasis(op, &block.basis, &block.basis, 0.0)?;
            // the square is a product of matrices: the fluctuation alone
            let product = square.then(|| rotated.matmul(&rotated));
            for k in 0..ensemble.nrows() {
                for l in 0..ensemble.nrows() {
                    mean += ensemble.get(k, l) * rotated.get(l, k);
                    if let Some(product) = &product {
                        second += ensemble.get(k, l) * product.get(l, k);
                    }
                }
            }
        }
        Ok((mean, second))
    }

    /// `<O>_DE = Tr[rho_DE O]` for an operator that leaves the blocks
    /// of the evolution the ensemble was made from: the operator in the
    /// eigenbasis of the post-quench Hamiltonian and the ensemble of the
    /// blocks, the coherence inside a level included.
    ///
    /// `real_time` is the evolution the ensemble was made from, the one
    /// given to `diagonal_ensemble`: its blocks are told from those of
    /// another evolution by their positions and sizes alone, and an
    /// evolution of the same shape over another Hamiltonian would be
    /// taken for it.
    ///
    /// # Errors
    /// Returns the errors of `Diagonalized::op_in_eigenbasis`, among
    /// others `Error::InvalidInput` for an operator that leaves a block
    /// or for an evolution of other blocks.
    pub fn expectation(&self, real_time: &SpectralQuench, op: &Expr) -> Result<Complex, Error> {
        Ok(self.moments(real_time, op, false)?.0)
    }

    /// The fluctuation `sqrt(<O^2>_DE - <O>_DE^2)` of a Hermitian
    /// operator that leaves the blocks of the evolution the ensemble was
    /// made from, `real_time` being that evolution as for
    /// `DiagonalEnsemble::expectation`.
    ///
    /// # Errors
    /// Returns the errors of `DiagonalEnsemble::expectation`.
    pub fn fluctuation(&self, real_time: &SpectralQuench, op: &Expr) -> Result<f64, Error> {
        let (mean, second) = self.moments(real_time, op, true)?;
        Ok((second.re - mean.re * mean.re).max(0.0).sqrt())
    }

    /// The Renyi entropy `S_alpha = ln Tr[rho_DE^alpha] / (1 - alpha)` of
    /// the diagonal ensemble, the order infinite giving the largest
    /// eigenvalue alone: `renyi_entropy` on every block that carries
    /// weight, more than `1e-12` per state, and the blocks put together.
    /// The order `1` is the von Neumann entropy, the field `entropy`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an order that is not positive or
    /// is `1`, and the errors of `renyi_entropy`.
    pub fn renyi(&self, alpha: f64) -> Result<f64, Error> {
        if alpha.is_nan() || alpha <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "DiagonalEnsemble::renyi: the order is positive, got {alpha}"
            )));
        }
        if alpha == 1.0 {
            return Err(Error::InvalidInput(
                "DiagonalEnsemble::renyi: the order 1 is the von Neumann entropy, the field `entropy`"
                    .to_owned(),
            ));
        }
        let mut parts: Vec<f64> = Vec::new();
        for block in &self.blocks {
            let trace: f64 = (0..block.nrows()).map(|k| block.get(k, k).re).sum();
            if trace <= WEIGHT * block.nrows() as f64 {
                continue;
            }
            let part = renyi_entropy(block, alpha)?;
            parts.push(if alpha.is_infinite() {
                part
            } else {
                (1.0 - alpha) * part
            });
        }
        let Some(first) = parts.first().copied() else {
            return Err(Error::InvalidInput(
                "DiagonalEnsemble::renyi: the diagonal ensemble carries no weight".to_owned(),
            ));
        };
        if alpha.is_infinite() {
            // the largest eigenvalue over the blocks: the smallest entropy
            return Ok(parts.iter().copied().fold(first, f64::min));
        }
        // `ln` of the sum of the terms by its largest one
        let largest = parts.iter().copied().fold(first, f64::max);
        let sum = parts.iter().map(|part| (part - largest).exp()).sum::<f64>();
        Ok((largest + sum.ln()) / (1.0 - alpha))
    }

    /// The canonical probabilities of the levels of the post-quench
    /// Hamiltonian at the inverse temperature `beta`, on the levels of
    /// the diagonal ensemble: `g_E e^{-beta (E - E_min)} / Z`, `g_E` the
    /// degeneracy, the levels grouped as in `probabilities`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an inverse temperature that is
    /// not finite and non-negative.
    pub fn thermal_probabilities(&self, beta: f64) -> Result<Vec<f64>, Error> {
        if !beta.is_finite() || beta < 0.0 {
            return Err(Error::InvalidInput(format!(
                "DiagonalEnsemble::thermal_probabilities: a finite non-negative inverse temperature, got {beta}"
            )));
        }
        if self.energies.is_empty() || self.degeneracies.len() != self.energies.len() {
            return Err(Error::InvalidInput(
                "DiagonalEnsemble::thermal_probabilities: one degeneracy per level, at least one level"
                    .to_owned(),
            ));
        }
        let lowest = self.energies[0];
        let weights: Vec<f64> = self
            .energies
            .iter()
            .zip(&self.degeneracies)
            .map(|(energy, &count)| count as f64 * (-beta * (energy - lowest)).exp())
            .collect();
        let total = weights.iter().sum::<f64>();
        if total <= 0.0 || total.is_nan() {
            return Err(Error::InvalidInput(
                "DiagonalEnsemble::thermal_probabilities: a level with a state".to_owned(),
            ));
        }
        Ok(weights.iter().map(|weight| weight / total).collect())
    }

    /// The Kullback-Leibler divergence of the energy distribution of the
    /// diagonal ensemble from the canonical one at the inverse
    /// temperature `beta`: the levels grouped the same way on both sides.
    ///
    /// # Errors
    /// Returns the errors of `DiagonalEnsemble::thermal_probabilities`
    /// and of `kullback_leibler`.
    pub fn divergence(&self, beta: f64) -> Result<f64, Error> {
        kullback_leibler(&self.probabilities, &self.thermal_probabilities(beta)?)
    }

    /// The inverse temperature at which the energy `E(beta)` of the
    /// `table` of points `(beta, E)` equals the mean energy of the
    /// diagonal ensemble: the energy strictly monotone in the inverse
    /// temperature, interpolated linearly between the two points around
    /// it, a point of the table giving its inverse temperature.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for fewer than two points, an
    /// inverse temperature that is not finite and non-negative or that
    /// repeats, an energy that is not finite or not strictly monotone,
    /// and a mean energy outside the table.
    pub fn effective_temperature(&self, table: &[(f64, f64)]) -> Result<f64, Error> {
        if table.len() < 2 {
            return Err(Error::InvalidInput(
                "DiagonalEnsemble::effective_temperature: a table of at least two points"
                    .to_owned(),
            ));
        }
        let mut points = table.to_vec();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (k, &(beta, energy)) in points.iter().enumerate() {
            if !beta.is_finite() || beta < 0.0 || !energy.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "DiagonalEnsemble::effective_temperature: a finite non-negative inverse temperature and a finite energy, got {beta} and {energy}"
                )));
            }
            if k > 0 && points[k - 1].0 == beta {
                return Err(Error::InvalidInput(format!(
                    "DiagonalEnsemble::effective_temperature: the inverse temperatures are distinct, {beta} twice"
                )));
            }
        }
        let rising = points.windows(2).all(|pair| pair[1].1 > pair[0].1);
        let falling = points.windows(2).all(|pair| pair[1].1 < pair[0].1);
        if !rising && !falling {
            return Err(Error::InvalidInput(
                "DiagonalEnsemble::effective_temperature: the energy is strictly monotone in the inverse temperature"
                    .to_owned(),
            ));
        }
        let last = points.len() - 1;
        let (low, high) = if rising {
            (points[0].1, points[last].1)
        } else {
            (points[last].1, points[0].1)
        };
        if self.energy < low || self.energy > high {
            return Err(Error::InvalidInput(format!(
                "DiagonalEnsemble::effective_temperature: the mean energy {} is outside the table, [{low}, {high}]",
                self.energy
            )));
        }
        if let Some(&(beta, _)) = points.iter().find(|&&(_, energy)| energy == self.energy) {
            return Ok(beta);
        }
        for pair in points.windows(2) {
            let ((b0, e0), (b1, e1)) = (pair[0], pair[1]);
            if (self.energy - e0) * (self.energy - e1) < 0.0 {
                return Ok(b0 + (self.energy - e0) * (b1 - b0) / (e1 - e0));
            }
        }
        Err(Error::InvalidInput(format!(
            "DiagonalEnsemble::effective_temperature: no interval of the table holds the mean energy {}",
            self.energy
        )))
    }
}

/// The levels of the `energies` in ascending order: the ones within
/// `DEGENERATE (1 + |E|)` of their neighbour one level, at the mean
/// energy of its states. The degeneracies of the levels and the level of
/// every energy are returned with them.
fn cluster(energies: &[f64]) -> (Vec<f64>, Vec<usize>, Vec<usize>) {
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

/// The diagonal ensemble of the evolution `real_time`: the initial
/// density matrix with the coherence between two distinct energy levels
/// of the post-quench Hamiltonian removed and the one inside a level
/// kept, `rho_DE = sum_E P_E rho0 P_E`, per block in the eigenbasis of
/// the block. The eigenvalues within `1e-12 (1 + |E|)` of their
/// neighbour are one level, over all the blocks, at their mean energy;
/// the probability of a level is the trace of the initial density
/// matrix in it and the entropy those of the blocks put together.
///
/// # Errors
/// Returns `Error::InvalidInput` for an evolution without a state and
/// the errors of `von_neumann_entropy`.
pub fn diagonal_ensemble(real_time: &SpectralQuench) -> Result<DiagonalEnsemble, Error> {
    let post = real_time.post();
    // every eigenstate with its energy and its block
    let mut ordered: Vec<(f64, usize, usize)> = post
        .blocks()
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block
                .evals
                .iter()
                .enumerate()
                .map(move |(k, &energy)| (energy, b, k))
        })
        .collect();
    if ordered.is_empty() {
        return Err(Error::InvalidInput(
            "diagonal_ensemble: the evolution has no state".to_owned(),
        ));
    }
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
    // the levels over every block, and the level of every eigenstate
    let sorted: Vec<f64> = ordered.iter().map(|&(energy, _, _)| energy).collect();
    let (energies, degeneracies, level_of) = cluster(&sorted);
    let mut level: Vec<Vec<usize>> = post
        .blocks()
        .iter()
        .map(|block| vec![0usize; block.basis.len()])
        .collect();
    for (i, &(_, b, k)) in ordered.iter().enumerate() {
        level[b][k] = level_of[i];
    }
    // the blocks with the coherence between two levels removed
    let mut blocks = Vec::with_capacity(post.blocks().len());
    let mut probabilities = vec![0.0f64; energies.len()];
    let mut entropy = 0.0;
    for (b, block) in post.blocks().iter().enumerate() {
        let mut ensemble = real_time.initial(b).clone();
        for k in 0..block.basis.len() {
            for l in 0..block.basis.len() {
                if level[b][k] != level[b][l] {
                    ensemble.set(k, l, Complex::ZERO);
                }
            }
            probabilities[level[b][k]] += ensemble.get(k, k).re;
        }
        entropy += von_neumann_entropy(&ensemble)?;
        blocks.push(ensemble);
    }
    let energy = probabilities
        .iter()
        .zip(&energies)
        .map(|(p, e)| p * e)
        .sum();
    Ok(DiagonalEnsemble {
        blocks,
        energies,
        degeneracies,
        probabilities,
        energy,
        entropy,
    })
}

/// The Kullback-Leibler divergence `sum_i p_i ln(p_i / q_i)` of the
/// distribution `p` from the distribution `q`, both on the same groups:
/// a group without weight in `p` counts nothing, a group with weight in
/// `p` and none in `q` gives an infinite divergence.
///
/// # Errors
/// Returns `Error::InvalidInput` for two vectors of different lengths
/// or with an element that is not finite and non-negative, or that do
/// not sum to one.
pub fn kullback_leibler(p: &[f64], q: &[f64]) -> Result<f64, Error> {
    if p.len() != q.len() {
        return Err(Error::InvalidInput(format!(
            "kullback_leibler: two distributions on the same groups, {} against {}",
            p.len(),
            q.len()
        )));
    }
    let distribution = |v: &[f64]| {
        v.iter().all(|x| x.is_finite() && *x >= 0.0) && (v.iter().sum::<f64>() - 1.0).abs() <= 1e-9
    };
    if !distribution(p) || !distribution(q) {
        return Err(Error::InvalidInput(
            "kullback_leibler: finite non-negative weights that sum to one".to_owned(),
        ));
    }
    let mut out = 0.0;
    for (&p, &q) in p.iter().zip(q) {
        if p > 0.0 {
            if q == 0.0 {
                return Ok(f64::INFINITY);
            }
            out += p * (p / q).ln();
        }
    }
    Ok(out.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, FactorId, Sector, Space, Spin};
    use crate::blocks::BlockBasis;
    use crate::diagonalization::{DiagOpts, ThermalState};
    use crate::ops::{Elem, Term};
    use crate::realtime::SpectralQuench;
    use crate::testing::Rng;

    use crate::dense::eigh;
    use crate::diagonalization::diagonalize;
    use crate::testing::{fock_blocks, hermitian, hubbard};

    /// The ratios of the spacings of the levels in the middle of the
    /// spectra of `matrices` random Hermitian matrices of the `order`,
    /// real symmetric or complex: the levels of the index in
    /// `[order / 4, 3 order / 4)`, the middle half, away from the edges
    /// of the spectrum. One list of ratios per matrix, a fixed seed.
    fn middle_ratios(order: usize, real: bool, matrices: usize) -> Vec<Vec<f64>> {
        let mut rng = Rng(2026_1206);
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
        let mut rng = Rng(2026_1206);
        let levels = spaced_levels(10001, || -(1.0 - rng.next()).ln());
        let found = level_statistics(&levels, 10).expect("the statistics");
        assert_eq!(found.ratios.len(), 10000);
        assert!(
            (found.mean_ratio - 0.3863).abs() <= 0.01,
            "{}",
            found.mean_ratio
        );
        let total: f64 = found.histogram.iter().sum();
        assert!((total - 1.0).abs() <= 1e-12, "{total}");
        let levels = spaced_levels(10001, || rng.next());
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

    /// A space of `count` fermionic modes.
    fn modes(count: usize) -> Space {
        Space::new(
            (0..count)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("the space")
    }

    /// `sum_i energies[i] n_i + u n_0 n_1` on a space of two modes.
    fn atom(energies: &[f64], u: f64) -> Expr {
        let mut terms: Vec<Term> = energies
            .iter()
            .enumerate()
            .map(|(i, energy)| {
                Term::new(Complex::from(*energy), vec![Elem::Number(FactorId::new(i))])
            })
            .collect();
        terms.push(Term::new(
            Complex::from(u),
            vec![
                Elem::Number(FactorId::new(0)),
                Elem::Number(FactorId::new(1)),
            ],
        ));
        Expr::from_terms(terms)
    }

    /// `delta (phase c_0^dag c_1 + conj(phase) c_1^dag c_0)`.
    fn mixing(delta: f64, phase: Complex) -> Expr {
        let first = Complex::from(delta) * phase;
        Expr::from_terms(vec![
            Term::new(
                first,
                vec![
                    Elem::Create(FactorId::new(0)),
                    Elem::Annihilate(FactorId::new(1)),
                ],
            ),
            Term::new(
                first.conj(),
                vec![
                    Elem::Create(FactorId::new(1)),
                    Elem::Annihilate(FactorId::new(0)),
                ],
            ),
        ])
    }

    /// The two modes of a doublet: `-(n_0 + n_1) + 2.5 n_0 n_1`, the
    /// one-particle level twofold at `-1`, the ground one, the empty
    /// state at `0` and the full one at `0.5`; one block, the whole
    /// space.
    fn doublet() -> (Space, Expr, Vec<BlockBasis>) {
        let space = modes(2);
        let blocks = vec![BlockBasis::Fock(
            Sector::new(&space, &[]).expect("the sector"),
        )];
        (space, atom(&[-1.0, -1.0], 2.5), blocks)
    }

    /// The evolution of the thermal state of `h0` at the inverse
    /// temperature `beta` under the constant `h1`.
    fn evolve(
        h0: &Expr,
        h1: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
        beta: f64,
    ) -> SpectralQuench {
        SpectralQuench::quench_constant(h0, h1, space, blocks, beta, &DiagOpts::default())
            .expect("the evolution")
    }

    /// The largest distance between two matrices of the same shape.
    fn apart(a: &Matrix, b: &Matrix) -> f64 {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        a.raw()
            .iter()
            .zip(b.raw())
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0f64, |high, value| high.max(value))
    }

    /// The canonical energy `E(beta)` of `h` on the `blocks`, from the
    /// shifted weights of the thermal state.
    fn thermal_energy(h: &Expr, space: &Space, blocks: &[BlockBasis], beta: f64) -> f64 {
        let dense = diagonalize(h, space, blocks, &DiagOpts::default()).expect("the spectrum");
        let state = ThermalState::new(dense, beta).expect("the thermal state");
        let (mut numerator, mut total) = (0.0f64, 0.0f64);
        for (b, block) in state.diagonalized().blocks().iter().enumerate() {
            for (&energy, &weight) in block.evals.iter().zip(state.weights(b)) {
                numerator += energy * weight;
                total += weight;
            }
        }
        numerator / total
    }

    /// Without a quench the thermal state of a large `beta` is the pure
    /// ground state: the diagonal ensemble is concentrated on it. The
    /// dimer at `mu = 0` keeps its one-particle states `0.118` above the
    /// ground one, `beta = 400` leaves them below `1e-20`.
    #[test]
    fn without_a_quench_the_ground_state_stays() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let evolution = evolve(&h, &h, &space, &blocks, 400.0);
        let found = diagonal_ensemble(&evolution).expect("the diagonal ensemble");
        assert_eq!(found.degeneracies[0], 1);
        let gap = found.probabilities[0] - 1.0;
        assert!(gap.abs() <= 1e-12, "{gap}");
        assert!(found.entropy.abs() <= 1e-12, "{}", found.entropy);
        // the block of the ground state holds it alone, the others nothing
        for (b, block) in evolution.post().blocks().iter().enumerate() {
            let mut expected = Matrix::zeros(block.basis.len());
            if block.evals[0] == found.energies[0] {
                expected.set(0, 0, Complex::ONE);
            }
            let gap = apart(&found.blocks[b], &expected);
            assert!(gap <= 1e-12, "the block {b}: {gap}");
        }
    }

    /// Without a quench the probability of a level is the thermal weight
    /// of its states, the canonical distribution on the same levels
    /// agrees and the divergence vanishes.
    #[test]
    fn without_a_quench_the_levels_hold_the_thermal_weights() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let beta = 3.0;
        let evolution = evolve(&h, &h, &space, &blocks, beta);
        let found = diagonal_ensemble(&evolution).expect("the diagonal ensemble");
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("the spectrum");
        let state = ThermalState::new(dense, beta).expect("the thermal state");
        let mut expected = vec![0.0f64; found.energies.len()];
        for (b, block) in state.diagonalized().blocks().iter().enumerate() {
            for (&energy, &weight) in block.evals.iter().zip(state.weights(b)) {
                let level = found
                    .energies
                    .iter()
                    .position(|e| (*e - energy).abs() <= 1e-9)
                    .expect("the level");
                expected[level] += weight / state.shifted_partition_function();
            }
        }
        for (x, y) in found.probabilities.iter().zip(&expected) {
            assert!((x - y).abs() <= 1e-12, "{x} against {y}");
        }
        let canonical = found
            .thermal_probabilities(beta)
            .expect("the canonical probabilities");
        for (x, y) in canonical.iter().zip(&expected) {
            assert!((x - y).abs() <= 1e-12, "{x} against {y}");
        }
        let divergence = found.divergence(beta).expect("the divergence");
        assert!(divergence.abs() <= 1e-12, "{divergence}");
    }

    /// The energy is conserved: the diagonal ensemble gives the energy
    /// the evolution gives at every time, the mean of its distribution,
    /// and the fluctuation of its distribution.
    #[test]
    fn the_energy_of_the_diagonal_ensemble_is_conserved() {
        let (space, h0) = hubbard(2, 0.5, 0.0, 0.0);
        let (_, h1) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let evolution = evolve(&h0, &h1, &space, &blocks, 5.0);
        let found = diagonal_ensemble(&evolution).expect("the diagonal ensemble");
        let expected = evolution
            .expectation(&h1, &[0.0, 0.3, 1.1, 7.7])
            .expect("the energy");
        for z in &expected {
            let gap = (*z - Complex::from(found.energy)).abs();
            assert!(gap <= 1e-12, "{z} against {}", found.energy);
        }
        let mean = found.expectation(&evolution, &h1).expect("the mean energy");
        let gap = (mean - Complex::from(found.energy)).abs();
        assert!(gap <= 1e-12, "{gap}");
        let variance: f64 = found
            .probabilities
            .iter()
            .zip(&found.energies)
            .map(|(p, e)| p * (e - found.energy) * (e - found.energy))
            .sum();
        let gap = found.fluctuation(&evolution, &h1).expect("the fluctuation") - variance.sqrt();
        assert!(gap.abs() <= 1e-12, "{gap}");
    }

    /// A pure state of a twofold level and the maximally mixed state on
    /// it give the same energy distribution, `p_E = 1`, and the entropies
    /// `0` and `ln 2`.
    #[test]
    fn a_pure_state_and_the_mixed_state_of_a_doublet() {
        let (space, h1, blocks) = doublet();
        // the maximally mixed state: the thermal state of the doublet
        let found = diagonal_ensemble(&evolve(&h1, &h1, &space, &blocks, 60.0))
            .expect("the diagonal ensemble");
        assert_eq!(found.degeneracies, vec![2, 1, 1]);
        let gap = found.probabilities[0] - 1.0;
        assert!(gap.abs() <= 1e-12, "{gap}");
        let gap = found.entropy - 2.0f64.ln();
        assert!(gap.abs() <= 1e-12, "{gap}");
        for alpha in [0.5, 2.0, f64::INFINITY] {
            let gap = found.renyi(alpha).expect("the Renyi entropy") - 2.0f64.ln();
            assert!(gap.abs() <= 1e-12, "{alpha}: {gap}");
        }
        // the pure state: the doublet split by a field in `h0`, its
        // lower state occupied
        let h0 = atom(&[-0.7, -1.3], 2.5);
        let found = diagonal_ensemble(&evolve(&h0, &h1, &space, &blocks, 60.0))
            .expect("the diagonal ensemble");
        let gap = found.probabilities[0] - 1.0;
        assert!(gap.abs() <= 1e-12, "{gap}");
        assert!(found.entropy.abs() <= 1e-12, "{}", found.entropy);
        for alpha in [0.5, 2.0, f64::INFINITY] {
            let gap = found.renyi(alpha).expect("the Renyi entropy");
            assert!(gap.abs() <= 1e-12, "{alpha}: {gap}");
        }
    }

    /// The coherence inside a level is kept: a pure state of the doublet
    /// delocalized over the two modes and an operator off-diagonal in the
    /// Fock basis give the expectation value of the state, `-1`, where
    /// the diagonal elements of the Fock basis alone give `0`.
    #[test]
    fn the_coherence_inside_a_level_is_kept() {
        let (space, h1, blocks) = doublet();
        let x = mixing(1.0, Complex::ONE);
        // the ground state of `h0` is an eigenstate of `x`, of the
        // eigenvalue that lowers the energy
        let h0 = h1.clone() + mixing(0.3, Complex::ONE);
        let evolution = evolve(&h0, &h1, &space, &blocks, 60.0);
        let found = diagonal_ensemble(&evolution).expect("the diagonal ensemble");
        let value = found.expectation(&evolution, &x).expect("the expectation");
        let gap = (value + Complex::ONE).abs();
        assert!(gap <= 1e-12, "{value}");
        // the diagonal elements of the Fock basis alone
        let sector = Sector::new(&space, &[]).expect("the sector");
        let dense = x
            .assemble(&space, &sector, &sector, 0.0)
            .expect("the matrix");
        let rho = evolution
            .density_operator(&blocks[0], 0.0)
            .expect("the density matrix");
        let diagonal: f64 = (0..4).map(|i| rho.get(i, i).re * dense.get(i, i).re).sum();
        assert!(diagonal.abs() <= 1e-12, "{diagonal}");
        // the block of the level is the initial density matrix itself,
        // back in the Fock basis
        let v = &evolution.post().blocks()[0].evecs;
        let kept = v.matmul(&found.blocks[0]).matmul(&v.adjoint());
        let gap = apart(&kept, &rho);
        assert!(gap <= 1e-12, "{gap}");
        // an occupation: one half, the fluctuation of a fair coin
        let n = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let value = found.expectation(&evolution, &n).expect("the expectation");
        let gap = (value - Complex::from(0.5)).abs();
        assert!(gap <= 1e-12, "{value}");
        let gap = found.fluctuation(&evolution, &n).expect("the fluctuation") - 0.5;
        assert!(gap.abs() <= 1e-12, "{gap}");
    }

    /// A change of the eigenbasis inside a degenerate level changes
    /// nothing: post-quench Hamiltonians that differ by a perturbation
    /// far below the tolerance of a level take other eigenbases of the
    /// doublet and give the same diagonal ensemble.
    #[test]
    fn a_change_of_basis_inside_a_level_changes_nothing() {
        let (space, h1, blocks) = doublet();
        let h0 = h1.clone() + mixing(0.3, Complex::ONE);
        let x = mixing(1.0, Complex::ONE);
        let n = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let split = Complex::from_polar(1.0, 2.0 * std::f64::consts::FRAC_PI_3);
        let posts = [
            h1.clone(),
            h1.clone() + mixing(2e-13, Complex::ONE),
            h1.clone() + mixing(2e-13, split),
            h1.clone() + atom(&[2e-13, -2e-13], 0.0),
        ];
        let mut evolutions = Vec::new();
        let mut found = Vec::new();
        for post in &posts {
            let evolution = evolve(&h0, post, &space, &blocks, 60.0);
            found.push(diagonal_ensemble(&evolution).expect("the diagonal ensemble"));
            evolutions.push(evolution);
        }
        // the eigenbases of the doublet, the two lowest eigenvectors, do
        // differ
        let basis = |k: usize| {
            let v = &evolutions[k].post().blocks()[0].evecs;
            (0..4)
                .flat_map(|i| (0..2).map(move |j| v.get(i, j)))
                .collect::<Vec<Complex>>()
        };
        for k in [1, 2, 3] {
            let difference = basis(k)
                .iter()
                .zip(&basis(0))
                .map(|(a, b)| (*a - *b).abs())
                .fold(0.0f64, |high, value| high.max(value));
            assert!(difference > 0.1, "the eigenbasis {k}: {difference}");
        }
        for k in 1..posts.len() {
            let (first, other) = (&found[0], &found[k]);
            for (x, y) in other.probabilities.iter().zip(&first.probabilities) {
                assert!((x - y).abs() <= 1e-12, "{k}: {x} against {y}");
            }
            for (x, y) in other.energies.iter().zip(&first.energies) {
                assert!((x - y).abs() <= 1e-12, "{k}: {x} against {y}");
            }
            let gap = other.entropy - first.entropy;
            assert!(gap.abs() <= 1e-12, "{k}: {gap}");
            let gap = other.energy - first.energy;
            assert!(gap.abs() <= 1e-12, "{k}: {gap}");
            let gap = other.renyi(2.0).expect("the Renyi entropy")
                - first.renyi(2.0).expect("the Renyi entropy");
            assert!(gap.abs() <= 1e-12, "{k}: {gap}");
            for (name, op) in [&x, &n, &h1].into_iter().enumerate() {
                let a = first
                    .expectation(&evolutions[0], op)
                    .expect("the expectation");
                let b = other
                    .expectation(&evolutions[k], op)
                    .expect("the expectation");
                let gap = (a - b).abs();
                assert!(gap <= 1e-12, "{k}: the operator {name}: {gap}");
            }
        }
    }

    /// The divergence of a distribution from itself is zero, from another
    /// one positive, infinite without weight where the other has some;
    /// what is not a distribution is refused.
    #[test]
    fn the_divergence_is_positive() {
        let mut rng = Rng(7);
        let draw = |rng: &mut Rng| {
            let mut v: Vec<f64> = (0..9).map(|_| rng.next() + 0.1).collect();
            let total: f64 = v.iter().sum();
            v.iter_mut().for_each(|x| *x /= total);
            v
        };
        let p = draw(&mut rng);
        let q = draw(&mut rng);
        let same = kullback_leibler(&p, &p).expect("the divergence");
        assert!(same.abs() <= 1e-15, "{same}");
        assert!(kullback_leibler(&p, &q).expect("the divergence") > 0.0);
        assert!(kullback_leibler(&q, &p).expect("the divergence") > 0.0);
        // a group of `q` without weight
        let mut hole = q.clone();
        hole[3] = 0.0;
        let total: f64 = hole.iter().sum();
        hole.iter_mut().for_each(|x| *x /= total);
        assert_eq!(
            kullback_leibler(&p, &hole).expect("the divergence"),
            f64::INFINITY
        );
        assert!(
            kullback_leibler(&hole, &p)
                .expect("the divergence")
                .is_finite()
        );
        // refused
        assert!(kullback_leibler(&p, &q[..8]).is_err());
        let mut negative = p.clone();
        negative[0] = -0.1;
        assert!(kullback_leibler(&negative, &q).is_err());
        let mut unscaled = q.clone();
        unscaled[0] *= 2.0;
        assert!(kullback_leibler(&p, &unscaled).is_err());
    }

    /// The effective temperature is the inverse temperature of the table
    /// whose energy is the one of the diagonal ensemble, interpolated
    /// linearly; outside the table and for a table that is not monotone it
    /// is refused.
    #[test]
    fn the_effective_temperature_inverts_the_energy_table() {
        let (space, h1) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let table: Vec<(f64, f64)> = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
            .iter()
            .map(|&beta| (beta, thermal_energy(&h1, &space, &blocks, beta)))
            .collect();
        // no quench at `beta = 2`: a point of the table
        let found = diagonal_ensemble(&evolve(&h1, &h1, &space, &blocks, 2.0))
            .expect("the diagonal ensemble");
        let gap = found
            .effective_temperature(&table)
            .expect("the temperature")
            - 2.0;
        assert!(gap.abs() <= 1e-12, "{gap}");
        // a quench: the energy lies between two points of the table
        let (_, h0) = hubbard(2, 0.5, 0.0, 0.0);
        let found = diagonal_ensemble(&evolve(&h0, &h1, &space, &blocks, 4.0))
            .expect("the diagonal ensemble");
        let beta = found
            .effective_temperature(&table)
            .expect("the temperature");
        assert!((0.0..=8.0).contains(&beta), "{beta}");
        let k = table
            .windows(2)
            .position(|pair| beta >= pair[0].0 && beta <= pair[1].0)
            .expect("the interval");
        let ((b0, e0), (b1, e1)) = (table[k], table[k + 1]);
        let interpolated = e0 + (beta - b0) * (e1 - e0) / (b1 - b0);
        let gap = interpolated - found.energy;
        assert!(gap.abs() <= 1e-12, "{gap}");
        // the energy outside the table
        let found = diagonal_ensemble(&evolve(&h1, &h1, &space, &blocks, 2.0))
            .expect("the diagonal ensemble");
        let short: Vec<(f64, f64)> = table[4..].to_vec();
        assert!(found.effective_temperature(&short).is_err());
        // tables that cannot be inverted
        assert!(found.effective_temperature(&table[..1]).is_err());
        assert!(
            found
                .effective_temperature(&[(1.0, 0.0), (1.0, 1.0), (2.0, 2.0)])
                .is_err()
        );
        assert!(
            found
                .effective_temperature(&[(0.0, 1.0), (1.0, 0.0), (2.0, 1.0)])
                .is_err()
        );
        assert!(
            found
                .effective_temperature(&[(-1.0, 1.0), (1.0, 0.0)])
                .is_err()
        );
        assert!(
            found
                .effective_temperature(&[(0.0, f64::NAN), (1.0, 0.0)])
                .is_err()
        );
        // a falling table works the same
        let reversed: Vec<(f64, f64)> = table
            .iter()
            .map(|&(beta, energy)| (beta, -energy))
            .collect();
        let falling = diagonal_ensemble(&evolve(&h1, &h1, &space, &blocks, 1.0))
            .expect("the diagonal ensemble");
        let flipped = DiagonalEnsemble {
            energy: -falling.energy,
            ..falling
        };
        let gap = flipped
            .effective_temperature(&reversed)
            .expect("the temperature")
            - 1.0;
        assert!(gap.abs() <= 1e-12, "{gap}");
    }

    /// The Renyi entropies decrease with their order and meet the von
    /// Neumann entropy at the order one; the orders that are no Rényi
    /// entropy are refused.
    #[test]
    fn the_renyi_entropies_meet_the_von_neumann_entropy() {
        let (space, h0) = hubbard(2, 0.5, 0.0, 0.0);
        let (_, h1) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let found = diagonal_ensemble(&evolve(&h0, &h1, &space, &blocks, 5.0))
            .expect("the diagonal ensemble");
        assert!(found.entropy > 0.1, "{}", found.entropy);
        let near = found.renyi(1.0 + 1e-6).expect("the Renyi entropy");
        let gap = near - found.entropy;
        assert!(gap.abs() <= 1e-5, "{gap}");
        assert!(found.renyi(2.0).expect("the Renyi entropy") <= found.entropy + 1e-12);
        assert!(found.renyi(0.5).expect("the Renyi entropy") >= found.entropy - 1e-12);
        assert!(found.renyi(f64::INFINITY).expect("the Renyi entropy") >= 0.0);
        for alpha in [0.0, -1.0, f64::NAN, 1.0] {
            assert!(found.renyi(alpha).is_err(), "{alpha}");
        }
    }

    /// An evolution of other blocks, an operator that leaves the blocks
    /// and an inverse temperature that is not one are refused.
    #[test]
    fn the_diagonal_ensemble_refuses_what_it_cannot_take() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let evolution = evolve(&h, &h, &space, &blocks, 3.0);
        let found = diagonal_ensemble(&evolution).expect("the diagonal ensemble");
        // the evolution of another space
        let (other, h2) = hubbard(3, 0.5, 1.0, 0.0);
        let other = evolve(&h2, &h2, &other, &fock_blocks(&other), 3.0);
        assert!(found.expectation(&other, &h2).is_err());
        assert!(found.fluctuation(&other, &h2).is_err());
        // an operator that leaves the blocks
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(0))]);
        assert!(found.expectation(&evolution, &c).is_err());
        // an inverse temperature that is not one
        assert!(found.thermal_probabilities(-1.0).is_err());
        assert!(found.divergence(f64::NAN).is_err());
    }
}
