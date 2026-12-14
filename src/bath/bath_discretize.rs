//
// Project : RustED (风荷)
// File    : src/bath/bath_discretize.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a hybridization function discretized into a star bath: a positive
//           measure on a fixed grid by non-negative least squares,
//           then a Lanczos tridiagonalization; a hybridization matrix as
//           a star bath of Hermitian positive weights
//

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::{eigh, non_negative_least_squares};

use super::star::{Bath, MatrixBath};

use super::star::tridiagonalize;

#[cfg(test)]
use crate::grid::uniform_grid;

/// A weight of the fit below this fraction of the total weight is a
/// leftover of the roundoff of the solver and is dropped: it would only
/// lengthen the chain.
const DROPPED: f64 = 1e-13;

/// Whether the `grid` is finite, increasing and not empty.
fn check_grid(grid: &[f64]) -> Result<(), Error> {
    if grid.is_empty()
        || grid.iter().any(|&eps| !eps.is_finite())
        || grid.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(Error::InvalidInput(
            "bath: the grid must be finite, increasing and not empty".to_owned(),
        ));
    }
    Ok(())
}

/// The weight of a datum of the `magnitude`: a relative error, `1` for
/// a vanishing datum.
fn relative(magnitude: f64) -> f64 {
    if magnitude > 0.0 {
        1.0 / magnitude
    } else {
        1.0
    }
}

/// `- exp(-eps tau) / (1 + exp(-beta eps))`, the kernel of the
/// imaginary-time hybridization function.
fn kernel(eps: f64, tau: f64, beta: f64) -> f64 {
    let up = eps * tau;
    let down = -eps * (beta - tau);
    let high = up.max(down);
    -(-high).exp() / (1.0 + (down.min(up) - high).exp())
}

/// The hybridization function `sum_k w_k / (z - eps_k)` of the measure.
fn measure(weights: &[f64], grid: &[f64], z: Complex) -> Complex {
    weights
        .iter()
        .zip(grid)
        .fold(Complex::ZERO, |acc, (&w, &eps)| {
            acc + Complex::from(w) / (z - Complex::from(eps))
        })
}

/// The bath of the measure `weights` on the `grid`, of residual
/// `residual`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a measure without positive weight.
fn assemble(grid: &[f64], weights: Vec<f64>, residual: f64) -> Result<Bath, Error> {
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
    let (energies, hoppings) = tridiagonalize(grid, &weights);
    Ok(Bath {
        energies,
        hoppings,
        weight,
        weights,
        grid: grid.to_vec(),
        residual,
    })
}

/// The relative least squares system of the Matsubara data: the
/// row-major matrix of the columns `1 / (i omega_n - eps_k)`, real and
/// imaginary rows, and the data, every frequency scaled by the inverse
/// magnitude of its datum.
fn matsubara_system(beta: f64, delta: &[Complex], grid: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut a = Vec::with_capacity(2 * delta.len() * grid.len());
    let mut b = Vec::with_capacity(2 * delta.len());
    for (n, &datum) in delta.iter().enumerate() {
        let omega = (2 * n + 1) as f64 * PI / beta;
        let weight = relative(datum.abs());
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

/// The bath of the hybridization function given on the Matsubara axis
/// `delta[n] = Delta(i omega_n)`, `omega_n = (2 n + 1) pi / beta`: the
/// positive measure on the `grid` closest to the data in the relative
/// least squares sense, tridiagonalized into a chain. `Bath::residual`
/// is the root mean square relative distance of the measure to the
/// data.
///
/// # Errors
/// Returns `Error::InvalidInput` for a grid that is not finite,
/// increasing and not empty, for a `beta` that is not finite and
/// positive, for data that are not finite and not empty and for data
/// that are not a positive measure on the grid, `Error::NotConverged`
/// when the active set method does not settle.
pub fn fit_matsubara(beta: f64, delta: &[Complex], grid: &[f64]) -> Result<Bath, Error> {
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
    let frequency = |n: usize| (2 * n + 1) as f64 * PI / beta;
    let (a, b) = matsubara_system(beta, delta, grid);
    let weights = non_negative_least_squares(&a, &b, columns)?;
    let mut residual = 0.0;
    for (n, &datum) in delta.iter().enumerate() {
        let z = Complex::new(0.0, frequency(n));
        let distance = (measure(&weights, grid, z) - datum).abs() * relative(datum.abs());
        residual += distance * distance;
    }
    assemble(grid, weights, (residual / delta.len() as f64).sqrt())
}

/// The matrix star bath of the hybridization function given on the
/// Matsubara axis by square matrices, `delta[n] = Delta(i omega_n)` with
/// `Delta(i omega_n) = sum_k W_k / (i omega_n - eps_k)`: the eigenvectors
/// of the spectral weight of the data summed over the frequencies give
/// a basis common to the levels, the diagonal of the data in that basis
/// is the positive measure of `fit_matsubara` on the `grid`, channel by
/// channel, and the weights of a level are those weights carried back
/// to the basis of the modes, Hermitian positive semidefinite. The
/// measure is exact for weights with common eigenvectors; otherwise
/// the part of the data off that diagonal is left out, and
/// `MatrixBath::residual`, the root mean square relative distance of the
/// measure to the data, tells how much.
///
/// # Errors
/// Returns `Error::InvalidInput` for a grid that is not finite,
/// increasing and not empty, for a `beta` that is not finite and
/// positive and for data that are not finite, not empty and not square
/// matrices of one order, the errors of `fit_matsubara` for a channel
/// that is not a positive measure on the grid, and the errors of
/// `eigh`.
pub fn fit_matrix(beta: f64, delta: &[Matrix], grid: &[f64]) -> Result<MatrixBath, Error> {
    check_grid(grid)?;
    let order = delta.first().map_or(0, Matrix::nrows);
    if !beta.is_finite()
        || beta <= 0.0
        || order == 0
        || delta
            .iter()
            .any(|matrix| matrix.nrows() != order || matrix.ncols() != order)
    {
        return Err(Error::InvalidInput(
            "fit_matrix: beta must be finite and positive, the data square hybridization matrices of one order, not empty"
                .to_owned(),
        ));
    }
    if delta.iter().any(|matrix| {
        matrix
            .raw()
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    }) {
        return Err(Error::InvalidInput(
            "fit_matrix: the hybridization function must be finite".to_owned(),
        ));
    }
    // the spectral weight of the data, summed over the frequencies:
    // `-(Delta - Delta^dag) / (2 i omega_n) = sum_k W_k / (omega_n^2 + eps_k^2)`,
    // Hermitian positive semidefinite whatever the sign of `eps_k`, its
    // eigenvectors common to the weights when the weights share them
    let mut source = Matrix::zeros_shape(order, order);
    for (n, matrix) in delta.iter().enumerate() {
        let omega = (2 * n + 1) as f64 * PI / beta;
        for a in 0..order {
            for b in 0..order {
                let antihermitian = matrix.get(a, b) - matrix.get(b, a).conj();
                source.set(
                    a,
                    b,
                    source.get(a, b) + antihermitian / Complex::new(0.0, 2.0 * omega),
                );
            }
        }
    }
    let (_, vectors) = eigh(&source)?;
    // the diagonal of the data in the basis of the channels
    let channels: Vec<Option<Bath>> = (0..order)
        .map(|j| {
            let data: Vec<Complex> = delta
                .iter()
                .map(|matrix| {
                    (0..order)
                        .map(|a| {
                            (0..order)
                                .map(|b| {
                                    vectors.get(a, j).conj() * matrix.get(a, b) * vectors.get(b, j)
                                })
                                .fold(Complex::ZERO, |sum, term| sum + term)
                        })
                        .fold(Complex::ZERO, |sum, term| sum + term)
                })
                .collect();
            if data.iter().all(|z| *z == Complex::ZERO) {
                return Ok(None);
            }
            fit_matsubara(beta, &data, grid).map(Some)
        })
        .collect::<Result<Vec<Option<Bath>>, Error>>()?;
    let mut energies = Vec::new();
    let mut weights = Vec::new();
    for (k, &eps) in grid.iter().enumerate() {
        let diagonal: Vec<f64> = (0..order)
            .map(|j| channels[j].as_ref().map_or(0.0, |bath| bath.weights[k]))
            .collect();
        if diagonal.iter().all(|w| *w == 0.0) {
            continue;
        }
        energies.push(eps);
        weights.push(diagonal_weight(&vectors, &diagonal));
    }
    if energies.is_empty() {
        return Err(Error::InvalidInput(
            "fit_matrix: the fit has no positive weight, the data are not a positive measure on the grid"
                .to_owned(),
        ));
    }
    let bath = MatrixBath {
        energies,
        weights,
        residual: 0.0,
    };
    let mut residual = 0.0;
    for (n, matrix) in delta.iter().enumerate() {
        let z = Complex::new(0.0, (2 * n + 1) as f64 * PI / beta);
        let found = bath.delta(z);
        for a in 0..order {
            for b in 0..order {
                let distance =
                    (found.get(a, b) - matrix.get(a, b)).abs() * relative(matrix.get(a, b).abs());
                residual += distance * distance;
            }
        }
    }
    Ok(MatrixBath {
        residual: (residual / (delta.len() * order * order) as f64).sqrt(),
        ..bath
    })
}

/// The weight `sum_j d_j v_j v_j^dag` carried by the columns `v_j` of
/// `vectors`, a weight with the `vectors` for eigenvectors.
fn diagonal_weight(vectors: &Matrix, diagonal: &[f64]) -> Matrix {
    let order = vectors.nrows();
    let mut out = Matrix::zeros_shape(order, order);
    for (j, &d) in diagonal.iter().enumerate() {
        if d == 0.0 {
            continue;
        }
        for a in 0..order {
            for b in 0..order {
                out.set(
                    a,
                    b,
                    out.get(a, b) + (vectors.get(a, j) * vectors.get(b, j).conj()).scale(d),
                );
            }
        }
    }
    out
}

/// The bath of the hybridization function given on the imaginary-time
/// points `taus[j]`, `delta[j] = Delta(taus[j])` with
/// `Delta(tau) = - sum_k w_k exp(-eps_k tau) / (1 + exp(-beta eps_k))`:
/// the positive measure on the `grid` closest to the data in the
/// relative least squares sense, tridiagonalized into a chain.
/// `Bath::residual` is the root mean square relative distance of the
/// measure to the data.
///
/// # Errors
/// Returns `Error::InvalidInput` for a grid that is not finite,
/// increasing and not empty, for a `beta` that is not finite and
/// positive, for times that are not finite and strictly between `0` and
/// `beta` with one finite datum each, for data that are not a positive
/// measure on the grid, and `Error::NotConverged` when the active set
/// method does not settle.
pub fn fit_imtime(beta: f64, taus: &[f64], delta: &[f64], grid: &[f64]) -> Result<Bath, Error> {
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
        let weight = relative(delta[j].abs());
        for &eps in grid {
            a.push(weight * kernel(eps, tau, beta));
        }
        b.push(weight * delta[j]);
    }
    let weights = non_negative_least_squares(&a, &b, columns)?;
    let mut residual = 0.0;
    for (j, &tau) in taus.iter().enumerate() {
        let model: f64 = weights
            .iter()
            .zip(grid)
            .map(|(&w, &eps)| w * kernel(eps, tau, beta))
            .sum();
        let distance = (model - delta[j]).abs() * relative(delta[j].abs());
        residual += distance * distance;
    }
    assemble(grid, weights, (residual / taus.len() as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The star bath `sum_a v_a^2 / (z - eps_a)`.
    fn star(poles: &[(f64, f64)], z: Complex) -> Complex {
        poles.iter().fold(Complex::ZERO, |acc, &(eps, v)| {
            acc + Complex::from(v * v) / (z - Complex::from(eps))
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

    /// Whether the `bath` reproduces the star `poles` at the `points`,
    /// up to `tolerence` times `1 + |Delta|`.
    fn reproduces(bath: &Bath, poles: &[(f64, f64)], points: &[Complex], tolerance: f64) -> bool {
        points.iter().all(|&z| {
            let exact = star(poles, z);
            (bath.delta(z).expect("delta") - exact).abs() <= tolerance * (1.0 + exact.abs())
        })
    }

    /// Whether the `bath` is the star `poles` exactly: the residual,
    /// the weights, `Delta` at the `points`, the moments and the length
    /// of the chain.
    fn assert_recovered(bath: &Bath, poles: &[(f64, f64)], grid: &[f64], points: &[Complex]) {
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
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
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
        let grid = uniform_grid(-1.0, 1.0, 21).expect("grid");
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
        let grid = uniform_grid(-4.0, 4.0, 81).expect("grid");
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
            (bath.weight - weight).abs() < 1e-4,
            "{} vs {weight}",
            bath.weight
        );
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
        let grid = uniform_grid(-4.0, 4.0, 81).expect("grid");
        let delta = matsubara(&poles, beta, n);
        let bath = fit_matsubara(beta, &delta, &grid).expect("fit");
        let (a, b) = matsubara_system(beta, &delta, &grid);
        assert_optimal(&a, &b, &bath.weights);

        let (d, beta, n) = (2.0, 200.0, 1024);
        let grid = uniform_grid(-d, d, 81).expect("grid");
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

    /// A grid that is not increasing, data that are not a positive
    /// measure, a time outside `(0, beta)` and a pole of the bath are
    /// rejected.
    #[test]
    fn invalid_requests_are_rejected() {
        let (beta, n) = (10.0, 64);
        let poles = [(-2.0, 1.0f64), (1.0, 0.8)];
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let data = matsubara(&poles, beta, n);
        assert!(matches!(
            uniform_grid(0.0, 1.0, 1),
            Err(Error::InvalidInput(_))
        ));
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

    /// The Bethe semicircle `Delta(z) = (z - sqrt(z^2 - D^2)) / 2`: its
    /// moments `D^2 / 4, 0, D^4 / 16, 0, D^6 / 8` to the resolution of
    /// the grid and of the frequencies, and the chain reproducing its
    /// own measure.
    #[test]
    fn the_bethe_semicircle_matches_its_moments() {
        let (d, beta, n) = (2.0, 200.0, 1024);
        let grid = uniform_grid(-d, d, 81).expect("grid");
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

    /// The hybridization matrix `sum_k W_k / (z - eps_k)` of the `levels`.
    fn matrix_star(levels: &[(f64, Matrix)], z: Complex) -> Matrix {
        let order = levels[0].1.nrows();
        let mut out = Matrix::zeros_shape(order, order);
        for &(eps, ref weight) in levels {
            let factor = Complex::ONE / (z - Complex::from(eps));
            for a in 0..order {
                for b in 0..order {
                    out.set(a, b, out.get(a, b) + weight.get(a, b) * factor);
                }
            }
        }
        out
    }

    /// The weights `U diag(w) U^dag` of the `levels` `(eps, w)` in the
    /// basis of the modes, `U` the rotation of the cosine `cos` and the
    /// sine `sin`: not diagonal unless the weights of a level are equal.
    fn rotated(levels: &[(f64, [f64; 2])], cos: f64, sin: f64) -> Vec<(f64, Matrix)> {
        levels
            .iter()
            .map(|&(eps, w)| {
                let mut weight = Matrix::zeros_shape(2, 2);
                weight.set(0, 0, Complex::from(w[0] * cos * cos + w[1] * sin * sin));
                weight.set(1, 1, Complex::from(w[0] * sin * sin + w[1] * cos * cos));
                weight.set(0, 1, Complex::from(w[0] * cos * sin - w[1] * sin * cos));
                weight.set(1, 0, weight.get(0, 1));
                (eps, weight)
            })
            .collect()
    }

    /// Whether two lists of matrices agree entry by entry.
    fn agree_matrices(found: &[Matrix], exact: &[Matrix], tolerance: f64) -> bool {
        found.len() == exact.len()
            && found.iter().zip(exact).all(|(f, e)| {
                (0..f.nrows())
                    .all(|i| (0..f.ncols()).all(|j| (f.get(i, j) - e.get(i, j)).abs() < tolerance))
            })
    }

    /// A hybridization matrix whose weights share their eigenvectors is
    /// recovered from the Matsubara axis by `fit_matrix`: the levels on
    /// their grid points, the weights in the basis of the modes, `Delta`
    /// away from the data and no residual to speak of.
    #[test]
    fn a_matrix_measure_with_common_eigenvectors_is_recovered() {
        let (beta, n) = (10.0, 256);
        let (cos, sin) = (0.6f64.sqrt(), 0.8f64.sqrt());
        let poles = [
            (-1.0, [0.5, 0.25]),
            (0.4, [0.125, 0.5]),
            (2.0, [0.25, 0.125]),
        ];
        let levels = rotated(&poles, cos, sin);
        let data: Vec<Matrix> = (0..n)
            .map(|k| matrix_star(&levels, Complex::new(0.0, (2 * k + 1) as f64 * PI / beta)))
            .collect();
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let bath = fit_matrix(beta, &data, &grid).expect("fit");
        assert_eq!(bath.energies.len(), 3);
        for (found, &(eps, _)) in bath.energies.iter().zip(&poles) {
            assert!((found - eps).abs() < 1e-12, "{found} vs {eps}");
        }
        let exact: Vec<Matrix> = levels.iter().map(|(_, weight)| weight.clone()).collect();
        assert!(
            agree_matrices(&bath.weights, &exact, 1e-9),
            "{:?} vs {exact:?}",
            bath.weights
        );
        assert!(bath.residual < 1e-9, "{}", bath.residual);
        let held_out: Vec<Complex> = (n..n + 60)
            .map(|k| Complex::new(0.0, (2 * k + 1) as f64 * PI / beta))
            .chain([Complex::new(0.3, 0.7)])
            .collect();
        for z in held_out {
            let exact = matrix_star(&levels, z);
            let found = bath.delta(z);
            assert!(agree_matrices(&[found], &[exact], 1e-9), "{z:?}");
        }
    }

    /// Weights without common eigenvectors are fitted on the diagonal of
    /// their channels alone: a positive semidefinite bath whose residual
    /// tells that the data are not reproduced.
    #[test]
    fn a_matrix_measure_without_common_eigenvectors_keeps_its_residual() {
        let (beta, n) = (10.0, 256);
        let first = Matrix::from_real(2, 2, &[1.0, 0.0, 0.0, 0.0]);
        let second = Matrix::from_real(2, 2, &[0.5, 0.3, 0.3, 0.5]);
        let levels = [(-1.0, first), (0.4, second)];
        let data: Vec<Matrix> = (0..n)
            .map(|k| matrix_star(&levels, Complex::new(0.0, (2 * k + 1) as f64 * PI / beta)))
            .collect();
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let bath = fit_matrix(beta, &data, &grid).expect("fit");
        assert!(bath.residual > 1e-3, "{}", bath.residual);
        for weight in &bath.weights {
            let (eigenvalues, _) = eigh(weight).expect("eigh");
            assert!(eigenvalues[0] >= -1e-12, "{eigenvalues:?}");
        }
    }

    /// The weights `U diag(w) U^dag` of the `levels` `(eps, w)` in the
    /// basis of the modes through the rotation of the phase `phase`
    /// between the two eigenvectors: their common eigenvectors are then
    /// complex, off the real axis.
    fn phased(levels: &[(f64, [f64; 2])], phase: f64) -> Vec<(f64, Matrix)> {
        let (cos, sin) = (0.6f64.sqrt(), 0.8f64.sqrt());
        let mut unitary = Matrix::zeros_shape(2, 2);
        unitary.set(0, 0, Complex::from(cos));
        unitary.set(1, 0, Complex::from(sin) * Complex::from_polar(1.0, phase));
        unitary.set(0, 1, Complex::from(-sin) * Complex::from_polar(1.0, -phase));
        unitary.set(1, 1, Complex::from(cos));
        levels
            .iter()
            .map(|&(eps, w)| {
                let mut diagonal = Matrix::zeros_shape(2, 2);
                diagonal.set(0, 0, Complex::from(w[0]));
                diagonal.set(1, 1, Complex::from(w[1]));
                (eps, unitary.matmul(&diagonal).matmul(&unitary.adjoint()))
            })
            .collect()
    }

    /// Weights with complex common eigenvectors are recovered too: the
    /// basis of the channels follows the imaginary part of the data, the
    /// weights and the hybridization away from the data are exact.
    #[test]
    fn a_matrix_measure_with_complex_common_eigenvectors_is_recovered() {
        let (beta, n) = (10.0, 256);
        let poles = [
            (-1.0, [0.5, 0.25]),
            (0.4, [0.125, 0.5]),
            (2.0, [0.25, 0.125]),
        ];
        let levels = phased(&poles, 0.7);
        // the weights are not real: the imaginary part carries the phase
        assert!(levels.iter().any(|(_, w)| w.get(0, 1).im.abs() > 1e-3));
        let data: Vec<Matrix> = (0..n)
            .map(|k| matrix_star(&levels, Complex::new(0.0, (2 * k + 1) as f64 * PI / beta)))
            .collect();
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let bath = fit_matrix(beta, &data, &grid).expect("fit");
        assert_eq!(bath.energies.len(), 3);
        for (found, &(eps, _)) in bath.energies.iter().zip(&poles) {
            assert!((found - eps).abs() < 1e-12, "{found} vs {eps}");
        }
        let exact: Vec<Matrix> = levels.iter().map(|(_, weight)| weight.clone()).collect();
        assert!(
            agree_matrices(&bath.weights, &exact, 1e-9),
            "{:?} vs {exact:?}",
            bath.weights
        );
        assert!(bath.residual < 1e-9, "{}", bath.residual);
    }
}
