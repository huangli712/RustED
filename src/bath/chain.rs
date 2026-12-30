//
// Project : RustED (风荷)
// File    : src/bath/chain.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the chain bath of an impurity: a star bath given directly
//           or a hybridization function fitted on the Matsubara axis or
//           in imaginary time, Lanczos tridiagonalized into a chain
//

use fir::complex::Complex;

use fir::math::{iomega, max_abs_real};

use crate::error::Error;

use crate::bath::measure::{check_grid, kernel, measure, relative_weight};
use crate::dense::non_negative_least_squares;

/// A step of the Lanczos recursion ends when its off-diagonal falls
/// below this fraction of the largest energy of the grid: the Krylov
/// space is exhausted.
const BREAKDOWN: f64 = 1e-13;

/// A weight of the fit below this fraction of the total weight is a
/// leftover of the roundoff of the solver and is dropped: it would only
/// lengthen the chain.
const DROPPED: f64 = 1e-13;

/// A pivot of the continued fraction of `ChainBath::delta` at or below
/// this fraction of the pivots and the hoppings met before it: `z` is a
/// pole of the bath.
const POLE: f64 = 1e-12;

/// The chain bath of a discretized hybridization function
/// `Delta(z) = sum_k w_k / (z - eps_k)`, a positive measure on a grid
/// of energies, tridiagonalized into a chain.
#[derive(Clone, Debug)]
pub struct ChainBath {
    /// On-site energies of the chain: the diagonal of the Jacobi
    /// matrix.
    pub energies: Vec<f64>,

    /// Hoppings of the chain: the off-diagonal of the Jacobi matrix,
    /// one less than the on-site energies.
    pub hoppings: Vec<f64>,

    /// Square of the coupling of the impurity to the first site of the
    /// chain: the zeroth moment `sum_k w_k` of the measure.
    pub total_weight: f64,

    /// The weights of the measure on the grid.
    pub weights: Vec<f64>,

    /// The energies of the grid.
    pub grid: Vec<f64>,

    /// The root mean square relative distance of the measure to the
    /// data it was fitted to.
    pub residual: f64,
}

impl ChainBath {
    /// The hybridization function `Delta(z)` of the chain at `z`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` at a pole of the bath, within
    /// roundoff.
    pub fn delta(&self, z: Complex) -> Result<Complex, Error> {
        let size = self.energies.len();
        let mut pivots = Vec::with_capacity(size);
        let mut values = Vec::with_capacity(size);
        let mut reference = 0.0f64;
        for k in 0..size {
            let coupling = Complex::from(if k == 0 { 0.0 } else { self.hoppings[k - 1] });
            let mut pivot = z - Complex::from(self.energies[k]);
            if k > 0 {
                pivot -= coupling * coupling / pivots[k - 1];
            }
            reference = reference.max(coupling.abs()).max(pivot.abs());
            if pivot.abs() <= POLE * reference {
                return Err(Error::InvalidInput(format!(
                    "ChainBath::delta: {z:?} is a pole of the bath"
                )));
            }
            values.push(if k == 0 {
                Complex::ONE / pivot
            } else {
                coupling * values[k - 1] / pivot
            });
            pivots.push(pivot);
        }
        // `x_k = d_k + (t_k / pivot_k) x_{k + 1}`
        let mut x = values[size - 1];
        for k in (0..size - 1).rev() {
            x = values[k] + Complex::from(self.hoppings[k]) * x / pivots[k];
        }
        Ok(x.scale(self.total_weight))
    }

    /// The moments `sum_k w_k eps_k^p` of the measure for `p` below
    /// `count`.
    pub fn moments(&self, count: usize) -> Vec<f64> {
        let mut moments = vec![0.0; count];
        for (k, &w) in self.weights.iter().enumerate() {
            let mut power = 1.0;
            for moment in moments.iter_mut().take(count) {
                *moment += w * power;
                power *= self.grid[k];
            }
        }
        moments
    }

    /// The chain of the star bath of the `levels` `(eps_k, w_k)`: the
    /// measure `sum_k w_k / (z - eps_k)` tridiagonalized, the levels
    /// ascending, those of one energy merged and those without weight
    /// left out. `ChainBath::residual` is zero: nothing was fitted.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an energy or a weight that is not
    /// finite, for a negative weight and for a measure without positive
    /// weight.
    pub fn from_star(levels: &[(f64, f64)]) -> Result<ChainBath, Error> {
        let mut poles: Vec<(f64, f64)> = Vec::with_capacity(levels.len());
        for &(eps, w) in levels {
            if !eps.is_finite() || !w.is_finite() || w < 0.0 {
                return Err(Error::InvalidInput(
                    "bath: the levels are finite energies with finite, not negative weights"
                        .to_owned(),
                ));
            }
            if w == 0.0 {
                continue;
            }
            match poles.iter_mut().find(|(found, _)| *found == eps) {
                Some(pole) => pole.1 += w,
                None => poles.push((eps, w)),
            }
        }
        let weight: f64 = poles.iter().map(|pole| pole.1).sum();
        if weight.is_nan() || weight <= 0.0 {
            return Err(Error::InvalidInput(
                "bath: the star bath has no positive weight".to_owned(),
            ));
        }
        poles.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (grid, weights): (Vec<f64>, Vec<f64>) = poles.into_iter().unzip();
        Ok(chain_of_measure(&grid, weights, 0.0))
    }

    /// The residual of the bath once its parts are checked to belong
    /// together: the hoppings one less than the on-site energies, the
    /// weights on the grid, every value finite, the residual finite and
    /// not negative. The baths of this module are so by construction; a
    /// bath a solver assembles from the public fields is checked here.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput`, named after the `caller`, for a
    /// bath whose parts do not belong together.
    pub(crate) fn checked_residual(&self, caller: &str) -> Result<f64, Error> {
        if !self.residual.is_finite()
            || self.residual < 0.0
            || self.energies.len() != self.hoppings.len() + 1
            || self.weights.len() != self.grid.len()
            || !self.total_weight.is_finite()
            || self
                .energies
                .iter()
                .chain(&self.hoppings)
                .chain(&self.grid)
                .chain(&self.weights)
                .any(|x| !x.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "{caller}: invalid chain dimensions, values or fit residual"
            )));
        }
        Ok(self.residual)
    }
}

/// The Lanczos tridiagonalization of the diagonal matrix of the `grid`
/// started from the square roots of the `weights`: the diagonal and the
/// off-diagonal of the Jacobi matrix.
fn jacobi_of_measure(grid: &[f64], weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let size = grid.len();
    let norm = weights.iter().sum::<f64>().sqrt();
    let scale = max_abs_real(grid).max(1.0);
    let mut current: Vec<f64> = weights.iter().map(|w| w.sqrt() / norm).collect();
    let mut previous = vec![0.0; size];
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let (mut diagonal, mut off) = (Vec::new(), Vec::new());
    loop {
        basis.push(current.clone());
        let beta = off.last().copied().unwrap_or(0.0);
        let mut next: Vec<f64> = (0..size)
            .map(|k| grid[k] * current[k] - beta * previous[k])
            .collect();
        let alpha: f64 = next.iter().zip(&current).map(|(x, y)| x * y).sum();
        diagonal.push(alpha);
        for (x, &y) in next.iter_mut().zip(&current) {
            *x -= alpha * y;
        }
        for vector in &basis {
            let overlap: f64 = vector.iter().zip(&next).map(|(x, y)| x * y).sum();
            for (x, &y) in next.iter_mut().zip(vector) {
                *x -= overlap * y;
            }
        }
        let beta = next.iter().map(|x| x * x).sum::<f64>().sqrt();
        if beta <= BREAKDOWN * scale {
            break;
        }
        off.push(beta);
        previous = current;
        current = next.into_iter().map(|x| x / beta).collect();
    }
    (diagonal, off)
}

/// The chain of the measure `weights` on the `grid`, of residual
/// `residual`: the measure tridiagonalized, its sum
/// `ChainBath::total_weight`.
fn chain_of_measure(grid: &[f64], weights: Vec<f64>, residual: f64) -> ChainBath {
    let weight: f64 = weights.iter().sum();
    let (energies, hoppings) = jacobi_of_measure(grid, &weights);
    ChainBath {
        energies,
        hoppings,
        total_weight: weight,
        weights,
        grid: grid.to_vec(),
        residual,
    }
}

/// The relative least squares system of the Matsubara data: the
/// row-major matrix of the columns `1 / (i omega_n - eps_k)`, real and
/// imaginary rows, and the data, every frequency scaled by the inverse
/// magnitude of its datum.
fn matsubara_system(beta: f64, delta: &[Complex], grid: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a = Vec::with_capacity(2 * delta.len() * grid.len());
    let mut b = Vec::with_capacity(2 * delta.len());
    for (n, &datum) in delta.iter().enumerate() {
        let omega = iomega(beta, n as i64);
        let weight = relative_weight(datum.abs());
        // `1 / (i omega - eps) = (-eps - i omega) / (omega^2 + eps^2)`
        for real in [true, false] {
            for &eps in grid {
                let entry = if real { -eps } else { -omega };
                a.push(weight * entry / (omega * omega + eps * eps));
            }
        }
        b.push(weight * datum.re);
        b.push(weight * datum.im);
    }
    (a, b)
}

/// The root mean square over `count` data of the relative `distances` of
/// a measure to them.
fn rms(distances: impl Iterator<Item = f64>, count: usize) -> f64 {
    (distances.map(|distance| distance * distance).sum::<f64>() / count as f64).sqrt()
}

/// The measure of the hybridization function given on the Matsubara axis
/// `delta[n] = Delta(i omega_n)`, `omega_n = (2 n + 1) pi / beta`: the
/// weights of the positive measure on the `grid` closest to the data in
/// the relative least squares sense, those below `DROPPED` of the total
/// weight left out, and the root mean square relative distance of the
/// measure to the data.
///
/// # Errors
/// Returns `Error::InvalidInput` for a grid that is not finite,
/// increasing and not empty, for a `beta` that is not finite and
/// positive, for data that are not finite and not empty and for data
/// that are not a positive measure on the grid, `Error::NotConverged`
/// when the active set method does not settle.
pub(super) fn measure_matsubara(
    beta: f64,
    delta: &[Complex],
    grid: &[f64],
) -> Result<(Vec<f64>, f64), Error> {
    check_grid(grid)?;
    if !beta.is_finite()
        || beta <= 0.0
        || delta.is_empty()
        || delta.iter().any(|d| !d.re.is_finite() || !d.im.is_finite())
    {
        return Err(Error::InvalidInput(
            "fit_matsubara: beta must be finite and positive, the data finite and not empty"
                .to_owned(),
        ));
    }
    let columns = grid.len();
    let (a, b) = matsubara_system(beta, delta, grid);
    let weights = non_negative_least_squares(&a, &b, columns)?;
    let residual = rms(
        delta.iter().enumerate().map(|(n, &datum)| {
            let z = Complex::new(0.0, iomega(beta, n as i64));
            (measure(&weights, grid, z) - datum).abs() * relative_weight(datum.abs())
        }),
        delta.len(),
    );
    fitted(weights, residual)
}

/// The measure of the hybridization function given on the imaginary-time
/// points `taus[j]`, `delta[j] = Delta(taus[j])` with
/// `Delta(tau) = - sum_k w_k exp(-eps_k tau) / (1 + exp(-beta eps_k))`:
/// the weights of the positive measure on the `grid` closest to the data
/// in the relative least squares sense, those below `DROPPED` of the
/// total weight left out, and the root mean square relative distance of
/// the measure to the data.
///
/// # Errors
/// Returns `Error::InvalidInput` for a grid that is not finite,
/// increasing and not empty, for a `beta` that is not finite and
/// positive, for times that are not finite and strictly between `0` and
/// `beta` with one finite datum each, for data that are not a positive
/// measure on the grid, and `Error::NotConverged` when the active set
/// method does not settle.
pub(super) fn measure_imtime(
    beta: f64,
    taus: &[f64],
    delta: &[f64],
    grid: &[f64],
) -> Result<(Vec<f64>, f64), Error> {
    check_grid(grid)?;
    if !beta.is_finite()
        || beta <= 0.0
        || taus.is_empty()
        || taus.len() != delta.len()
        || taus
            .iter()
            .any(|&tau| !tau.is_finite() || !(tau > 0.0 && tau < beta))
        || delta.iter().any(|d| !d.is_finite())
    {
        return Err(Error::InvalidInput(
            "fit_imtime: beta must be finite and positive, the times finite and strictly inside (0, beta) with one finite datum each".to_owned(),
        ));
    }
    let columns = grid.len();
    let mut a = Vec::with_capacity(taus.len() * columns);
    let mut b = Vec::with_capacity(taus.len());
    for (j, &tau) in taus.iter().enumerate() {
        let weight = relative_weight(delta[j].abs());
        for &eps in grid {
            a.push(weight * kernel(eps, tau, beta));
        }
        b.push(weight * delta[j]);
    }
    let weights = non_negative_least_squares(&a, &b, columns)?;
    let residual = rms(
        taus.iter().enumerate().map(|(j, &tau)| {
            let model: f64 = weights
                .iter()
                .zip(grid)
                .map(|(&w, &eps)| w * kernel(eps, tau, beta))
                .sum();
            (model - delta[j]).abs() * relative_weight(delta[j].abs())
        }),
        taus.len(),
    );
    fitted(weights, residual)
}

/// The measure the `weights` of the solver make on the grid: those below
/// `DROPPED` of their sum left out, with the `residual` of the measure.
///
/// # Errors
/// Returns `Error::InvalidInput` for a measure without positive weight.
fn fitted(weights: Vec<f64>, residual: f64) -> Result<(Vec<f64>, f64), Error> {
    let total: f64 = weights.iter().sum();
    let weights: Vec<f64> = weights
        .iter()
        .map(|w| {
            if *w > DROPPED * total {
                w.max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    let weight: f64 = weights.iter().sum();
    if weight.is_nan() || weight <= 0.0 {
        return Err(Error::InvalidInput(
            "bath: the fit has no positive weight, the data are not a positive measure on the grid"
                .to_owned(),
        ));
    }
    Ok((weights, residual))
}

/// The bath of the hybridization function given on the Matsubara axis
/// `delta[n] = Delta(i omega_n)`, `omega_n = (2 n + 1) pi / beta`: the
/// positive measure on the `grid` closest to the data in the relative
/// least squares sense, tridiagonalized into a chain. `ChainBath::residual`
/// is the root mean square relative distance of the measure to the
/// data.
///
/// # Errors
/// Returns `Error::InvalidInput` for a grid that is not finite,
/// increasing and not empty, for a `beta` that is not finite and
/// positive, for data that are not finite and not empty and for data
/// that are not a positive measure on the grid, `Error::NotConverged`
/// when the active set method does not settle.
pub fn fit_matsubara(beta: f64, delta: &[Complex], grid: &[f64]) -> Result<ChainBath, Error> {
    let (weights, residual) = measure_matsubara(beta, delta, grid)?;
    Ok(chain_of_measure(grid, weights, residual))
}

/// The bath of the hybridization function given on the imaginary-time
/// points `taus[j]`, `delta[j] = Delta(taus[j])` with
/// `Delta(tau) = - sum_k w_k exp(-eps_k tau) / (1 + exp(-beta eps_k))`:
/// the positive measure on the `grid` closest to the data in the
/// relative least squares sense, tridiagonalized into a chain.
/// `ChainBath::residual` is the root mean square relative distance of the
/// measure to the data.
///
/// # Errors
/// Returns `Error::InvalidInput` for a grid that is not finite,
/// increasing and not empty, for a `beta` that is not finite and
/// positive, for times that are not finite and strictly between `0` and
/// `beta` with one finite datum each, for data that are not a positive
/// measure on the grid, and `Error::NotConverged` when the active set
/// method does not settle.
pub fn fit_imtime(
    beta: f64,
    taus: &[f64],
    delta: &[f64],
    grid: &[f64],
) -> Result<ChainBath, Error> {
    let (weights, residual) = measure_imtime(beta, taus, delta, grid)?;
    Ok(chain_of_measure(grid, weights, residual))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::math::linspace;

    /// The star bath `sum_a v_a^2 / (z - eps_a)`.
    fn star(poles: &[(f64, f64)], z: Complex) -> Complex {
        poles.iter().fold(Complex::ZERO, |acc, &(eps, v)| {
            acc + Complex::from(v * v) / (z - Complex::from(eps))
        })
    }

    /// Whether the `bath` reproduces the star `poles` at the `points`,
    /// up to `tolerence` times `1 + |Delta|`.
    fn reproduces(
        bath: &ChainBath,
        poles: &[(f64, f64)],
        points: &[Complex],
        tolerance: f64,
    ) -> bool {
        points.iter().all(|&z| {
            let exact = star(poles, z);
            (bath.delta(z).expect("delta") - exact).abs() <= tolerance * (1.0 + exact.abs())
        })
    }

    /// The Matsubara data of the star bath: `n` frequencies at the
    /// inverse temperature `beta`.
    fn matsubara(poles: &[(f64, f64)], beta: f64, n: usize) -> Vec<Complex> {
        (0..n)
            .map(|k| star(poles, Complex::new(0.0, (2 * k + 1) as f64 * PI / beta)))
            .collect()
    }

    /// The imaginary-time data of the star bath on the midpoints of `n`
    /// intervals: the times and the values.
    fn imtime(poles: &[(f64, f64)], beta: f64, n: usize) -> (Vec<f64>, Vec<f64>) {
        let taus: Vec<f64> = (0..n).map(|j| beta * (j as f64 + 0.5) / n as f64).collect();
        let delta = taus
            .iter()
            .map(|&tau| {
                poles
                    .iter()
                    .map(|&(eps, v)| v * v * kernel(eps, tau, beta))
                    .sum()
            })
            .collect();
        (taus, delta)
    }

    /// Whether the `bath` is the star `poles` exactly: the residual,
    /// the weights, `Delta` at the `points`, the moments and the length
    /// of the chain.
    fn assert_recovered(bath: &ChainBath, poles: &[(f64, f64)], grid: &[f64], points: &[Complex]) {
        assert!(bath.residual < 1e-10, "{}", bath.residual);
        for (k, &w) in bath.weights.iter().enumerate() {
            let exact: f64 = poles
                .iter()
                .filter(|&&(eps, _)| (eps - grid[k]).abs() < 1e-12)
                .map(|&(_, v)| v * v)
                .sum();
            assert!((w - exact).abs() < 1e-10, "{k}: {w} vs {exact}");
        }
        assert!(reproduces(bath, poles, points, 1e-10));
        let exact: Vec<f64> = (0..5)
            .map(|p| poles.iter().map(|&(eps, v)| v * v * eps.powi(p)).sum())
            .collect();
        let moments = bath.moments(5);
        assert!(
            moments
                .iter()
                .zip(&exact)
                .all(|(x, y)| (x - y).abs() < 1e-10),
            "{moments:?} vs {exact:?}"
        );
        assert_eq!(bath.energies.len(), 3);
    }

    /// Whether the `weights` solve the non-negative least squares
    /// problem `(a, b)`: they are positive, the residual is orthogonal
    /// to the columns in use and its slope is not positive on the others.
    fn assert_optimal(a: &[f64], b: &[f64], weights: &[f64]) {
        let columns = weights.len();
        let residual: Vec<f64> = (0..b.len())
            .map(|r| {
                b[r] - a[r * columns..(r + 1) * columns]
                    .iter()
                    .zip(weights)
                    .map(|(x, &y)| x * y)
                    .sum::<f64>()
            })
            .collect();
        let slope: Vec<f64> = (0..columns)
            .map(|c| (0..b.len()).map(|r| a[r * columns + c] * residual[r]).sum())
            .collect();
        let scale = (0..columns)
            .map(|c| {
                (0..b.len())
                    .map(|r| a[r * columns + c] * b[r])
                    .sum::<f64>()
                    .abs()
            })
            .fold(0.0f64, f64::max);
        for (k, &w) in weights.iter().enumerate() {
            assert!(w >= 0.0, "{k}: {w}");
            if w > 0.0 {
                assert!(
                    slope[k].abs() <= 1e-10 * scale,
                    "{k}: weight {w}, slope {}",
                    slope[k]
                );
            } else {
                assert!(
                    slope[k] <= 1e-10 * scale,
                    "{k}: weight {w}, slope {}",
                    slope[k]
                );
            }
        }
    }

    /// A grid that is not increasing, data that are not a positive
    /// measure, a time outside `(0, beta)` and a pole of the bath are
    /// rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let (beta, n) = (10.0, 64);
        let poles = [(-2.0, 1.0f64), (1.0, 0.8)];
        let grid = linspace(-4.0, 4.0, 41);
        let data = matsubara(&poles, beta, n);
        assert!(matches!(
            fit_matsubara(beta, &data, &[0.0, 0.0]),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            fit_matsubara(beta, &data, &[1.0, -1.0]),
            Err(Error::InvalidInput(_))
        ));
        let negative: Vec<Complex> = data.iter().map(|z| -*z).collect();
        assert!(matches!(
            fit_matsubara(beta, &negative, &grid),
            Err(Error::InvalidInput(_))
        ));
        let (mut taus, values) = imtime(&poles, beta, 32);
        taus[0] = beta;
        assert!(matches!(
            fit_imtime(beta, &taus, &values, &grid),
            Err(Error::InvalidInput(_))
        ));
        let bath = fit_matsubara(beta, &data, &grid).expect("fit");
        assert!(matches!(
            bath.delta(Complex::new(-2.0, 0.0)),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            bath.delta(Complex::new(1.0, 0.0)),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The measures fitted to the star bath off the grid and to the
    /// Bethe semicircle solve their non-negative least squares problems.
    #[test]
    fn the_measures_are_optimal() {
        let (beta, n) = (10.0, 256);
        let poles = [
            (-1.7, 0.9f64.sqrt()),
            (0.35, 1.1f64.sqrt()),
            (2.55, 0.7f64.sqrt()),
        ];
        let grid = linspace(-4.0, 4.0, 81);
        let delta = matsubara(&poles, beta, n);
        let bath = fit_matsubara(beta, &delta, &grid).expect("fit");
        let (a, b) = matsubara_system(beta, &delta, &grid);
        assert_optimal(&a, &b, &bath.weights);

        let (d, beta, n) = (2.0, 200.0, 1024);
        let grid = linspace(-d, d, 81);
        let delta: Vec<Complex> = (0..n)
            .map(|k| {
                let omega = (2 * k + 1) as f64 * PI / beta;
                Complex::new(0.0, (omega - (omega * omega + d * d).sqrt()) / 2.0)
            })
            .collect();
        let bath = fit_matsubara(beta, &delta, &grid).expect("fit");
        let (a, b) = matsubara_system(beta, &delta, &grid);
        assert_optimal(&a, &b, &bath.weights);
    }

    /// The Bethe semicircle `Delta(z) = (z - sqrt(z^2 - D^2)) / 2`: its
    /// moments `D^2 / 4, 0, D^4 / 16, 0, D^6 / 8` to the resolution of
    /// the grid and of the frequencies, and the chain reproducing its
    /// own measure.
    #[test]
    fn the_bethe_semicircle_matches_its_moments() {
        let (d, beta, n) = (2.0, 200.0, 1024);
        let grid = linspace(-d, d, 81);
        let delta: Vec<Complex> = (0..n)
            .map(|k| {
                let omega = (2 * k + 1) as f64 * PI / beta;
                Complex::new(0.0, (omega - (omega * omega + d * d).sqrt()) / 2.0)
            })
            .collect();
        let bath = fit_matsubara(beta, &delta, &grid).expect("fit");
        let moments = bath.moments(5);
        assert!(bath.residual < 1e-3, "{}", bath.residual);
        // the odd moments vanish by symmetry
        assert!((moments[0] - 1.0).abs() < 1e-4, "{}", moments[0]);
        assert!(moments[1].abs() < 1e-6, "{}", moments[1]);
        assert!((moments[2] - 1.0).abs() < 1e-2, "{}", moments[2]);
        assert!(moments[3].abs() < 1e-6, "{}", moments[3]);
        assert!((moments[4] - 2.0).abs() < 0.1, "{}", moments[4]);
        for z in [
            Complex::new(0.0, 0.1),
            Complex::new(0.3, 2.7),
            Complex::new(-1.5, 0.02),
        ] {
            let sum = measure(&bath.weights, &bath.grid, z);
            let difference = (bath.delta(z).expect("delta") - sum).abs();
            assert!(
                difference < 1e-10 * (1.0 + sum.abs()),
                "{z:?}: {difference}"
            );
        }
        assert!(bath.energies.len() <= grid.len());
    }

    /// `ChainBath::from_star` is the chain of the star bath: the same
    /// function on the Matsubara axis and away from it and the same
    /// moments, the levels ascending and those of one energy merged, the
    /// levels without weight left out, and no residual: nothing was
    /// fitted. A negative weight, an energy or a weight that is not a
    /// number and a bath without weight are rejected.
    #[test]
    fn a_star_bath_given_directly_is_its_chain() {
        let beta = 10.0;
        let poles = [
            (-2.0, 0.25f64.sqrt()),
            (0.0, 0.5f64.sqrt()),
            (1.0, 0.125f64.sqrt()),
        ];
        let points: Vec<Complex> = (0..60)
            .map(|k| Complex::new(0.0, (2 * k + 1) as f64 * PI / beta))
            .chain([Complex::new(0.3, 0.7), Complex::new(-2.1, 0.05)])
            .collect();
        // the levels of one energy given apart, one without weight
        let levels = [
            (1.0, 0.0625),
            (0.0, 0.5),
            (7.0, 0.0),
            (-2.0, 0.25),
            (1.0, 0.0625),
        ];
        let bath = ChainBath::from_star(&levels).expect("bath");
        assert_eq!(bath.residual, 0.0);
        assert_eq!(bath.grid, vec![-2.0, 0.0, 1.0]);
        assert_eq!(bath.weights, vec![0.25, 0.5, 0.125]);
        assert_eq!(bath.total_weight, 0.875);
        assert_eq!(bath.energies.len(), 3);
        assert!(reproduces(&bath, &poles, &points, 1e-12));
        let exact: Vec<f64> = (0..5)
            .map(|p| levels.iter().map(|&(eps, w)| w * eps.powi(p)).sum())
            .collect();
        assert!(
            bath.moments(5) == exact,
            "{:?} vs {exact:?}",
            bath.moments(5)
        );
        for bad in [
            vec![(0.0, -1.0)],
            vec![(f64::NAN, 1.0)],
            vec![(0.0, f64::INFINITY)],
            vec![(1.0, 0.0)],
            Vec::new(),
        ] {
            assert!(
                matches!(ChainBath::from_star(&bad), Err(Error::InvalidInput(_))),
                "{bad:?}"
            );
        }
    }

    /// A star bath with its poles on the grid is recovered exactly from
    /// the Matsubara axis: the weights, `Delta(z)` away from the fitted
    /// frequencies, the moments and the length of the chain.
    #[test]
    fn a_star_bath_on_the_grid_is_recovered_from_the_matsubara_axis() {
        let (beta, n) = (10.0, 256);
        let poles = [
            (-2.0, 0.5f64.sqrt()),
            (0.0, 1.5f64.sqrt()),
            (1.0, 0.8f64.sqrt()),
        ];
        let grid = linspace(-4.0, 4.0, 41);
        let bath = fit_matsubara(beta, &matsubara(&poles, beta, n), &grid).expect("fit");
        let held_out: Vec<Complex> = (n..n + 60)
            .map(|k| Complex::new(0.0, (2 * k + 1) as f64 * PI / beta))
            .chain([Complex::new(0.3, 0.7), Complex::new(-2.1, 0.05)])
            .collect();
        assert_recovered(&bath, &poles, &grid, &held_out);
    }

    /// The same from the imaginary times, with the poles within
    /// `beta eps = +- 5`: beyond, the kernel `exp(-eps tau) / (1 + exp(-beta eps))`
    /// hardly tells the neighbouring grid points apart.
    #[test]
    fn a_star_bath_on_the_grid_is_recovered_from_imaginary_times() {
        let (beta, n) = (10.0, 128);
        let poles = [
            (-0.5, 0.5f64.sqrt()),
            (0.0, 1.5f64.sqrt()),
            (0.5, 0.8f64.sqrt()),
        ];
        let grid = linspace(-1.0, 1.0, 21);
        let (taus, values) = imtime(&poles, beta, n);
        let bath = fit_imtime(beta, &taus, &values, &grid).expect("fit");
        assert_recovered(
            &bath,
            &poles,
            &grid,
            &[Complex::new(0.3, 0.7), Complex::new(-0.6, 0.05)],
        );
    }

    /// A star bath with poles off the grid is not recovered pole by
    /// pole: the measure matches `Delta` to the grid resolution on the
    /// data and away from them, and its zeroth moment.
    #[test]
    fn a_star_bath_off_the_grid_keeps_the_function() {
        let (beta, n) = (10.0, 256);
        let poles = [
            (-1.7, 0.9f64.sqrt()),
            (0.35, 1.1f64.sqrt()),
            (2.55, 0.7f64.sqrt()),
        ];
        let grid = linspace(-4.0, 4.0, 81);
        let bath = fit_matsubara(beta, &matsubara(&poles, beta, n), &grid).expect("fit");
        let held_out: Vec<Complex> = (n..n + 200)
            .map(|k| Complex::new(0.0, (2 * k + 1) as f64 * PI / beta))
            .chain([Complex::new(0.3, 0.7), Complex::new(-2.1, 0.05)])
            .collect();
        let weight: f64 = poles.iter().map(|&(_, v)| v * v).sum();
        let away = held_out
            .iter()
            .map(|&z| {
                let exact = star(&poles, z);
                (bath.delta(z).expect("delta") - exact).abs() / (1.0 + exact.abs())
            })
            .fold(0.0f64, f64::max);
        assert!(bath.residual < 1e-3, "{}", bath.residual);
        assert!(away < 2e-2, "{away}");
        assert!(
            (bath.total_weight - weight).abs() < 1e-4,
            "{} vs {weight}",
            bath.total_weight
        );
    }
}
