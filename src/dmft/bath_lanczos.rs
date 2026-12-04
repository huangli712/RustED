//
// Project : RustED (风荷)
// File    : src/dmft/bath_lanczos.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a hybridization function discretized into a chain bath: a
//           positive measure on a fixed grid by non-negative least
//           squares, then a Lanczos tridiagonalization
//

use std::f64::consts::PI;

use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;

use crate::linalg::eigh;

/// Relative tolerance of the eigenvalues of the normal matrix of the
/// passive set: the smaller ones are discarded.
const RANK_CUTOFF: f64 = 1e-14;

/// A step of the Lanczos recursion ends when its off-diagonal falls
/// below this fraction of the largest energy of the grid: the Krylov
/// space is exhausted.
const BREAKDOWN: f64 = 1e-13;

/// A weight of the fit below this fraction of the total weight is a
/// leftover of the roundoff of the solver and is dropped: it would only
/// lengthen the chain.
const DROPPED: f64 = 1e-13;

/// The chain bath of a discretized hybridization function
/// `Delta(z) = sum_k w_k / (z - eps_k)`, a positive measure on a grid
/// of energies, tridiagonalized into a chain.
#[derive(Clone, Debug)]
pub struct Bath {
    /// On-site energies of the chain: the diagonal of the Jacobi
    /// matrix.
    pub energies: Vec<f64>,

    /// Hoppings of the chain: the off-diagonal of the Jacobi matrix,
    /// one less than the on-site energies.
    pub hoppings: Vec<f64>,

    /// Square of the coupling of the impurity to the first site of the
    /// chain: the zeroth moment `sum_k w_k` of the measure.
    pub weight: f64,

    /// The weights of the measure on the grid.
    pub weights: Vec<f64>,

    /// The energies of the grid.
    pub grid: Vec<f64>,

    /// The root mean square relative distance of the measure to the
    /// data it was fitted to.
    pub residual: f64,
}

impl Bath {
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
            if pivot.abs() <= 1e-12 * reference {
                return Err(Error::InvalidInput(format!(
                    "Bath::delta: {z:?} is a pole of the bath"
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
        Ok(x.scale(self.weight))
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
}

/// The uniform grid of `points` energies from `low` to `high`, ends
/// included.
///
/// # Errors
/// Returns `Error::InvalidInput` for less than two points or a bound
/// that is not finite.
pub fn uniform_grid(low: f64, high: f64, points: usize) -> Result<Vec<f64>, Error> {
    if points < 2 || !low.is_finite() || !high.is_finite() {
        return Err(Error::InvalidInput(
            "uniform_grid: at least two points between finite bounds".to_owned(),
        ));
    }
    Ok((0..points)
        .map(|k| low + (high - low) * k as f64 / (points - 1) as f64)
        .collect())
}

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

/// The least squares solution of the data `b` by the columns `passive`
/// of `a`: the normal equations of the columns equilibrated to the unit
/// norm, solved through their eigenvalues, the eigenvalues below
/// `RANK_CUTOFF` of the largest one being dropped, with two rounds of
/// refinement on the residual of the data.
fn passive_solution(
    a: &[f64],
    b: &[f64],
    columns: usize,
    passive: &[usize],
    rows: usize,
) -> Result<Vec<f64>, Error> {
    let size = passive.len();
    let mut norms = Vec::with_capacity(size);
    let mut scaled: Vec<Vec<f64>> = Vec::with_capacity(size);
    for &c in passive {
        let norm = (0..rows)
            .map(|r| a[r * columns + c].powi(2))
            .sum::<f64>()
            .sqrt();
        let norm = if norm > 0.0 { norm } else { 1.0 };
        norms.push(norm);
        scaled.push((0..rows).map(|r| a[r * columns + c] / norm).collect());
    }
    let mut normal = Matrix::zeros_shape(size, size);
    for i in 0..size {
        for j in 0..size {
            let entry: f64 = scaled[i].iter().zip(&scaled[j]).map(|(x, y)| x * y).sum();
            normal.set(i, j, Complex::from(entry));
        }
    }
    let (values, vectors) = eigh(&normal)?;
    let largest = values
        .iter()
        .fold(0.0f64, |high, value| high.max(value.abs()));
    // the solution of the normal equations in the equilibrated variables
    let solve = |right: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; size];
        for (k, &value) in values.iter().enumerate() {
            if value > RANK_CUTOFF * largest {
                let projection: f64 = (0..size).map(|i| vectors.get(i, k).re * right[i]).sum();
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot += projection / value * vectors.get(i, k).re;
                }
            }
        }
        out
    };
    let right: Vec<f64> = scaled
        .iter()
        .map(|col| col.iter().zip(b).map(|(x, y)| x * y).sum())
        .collect();
    let mut solution = solve(&right);
    // the refinement works on the residual of the data, not of the
    // normal equations
    for _ in 0..2 {
        let residual: Vec<f64> = (0..rows)
            .map(|r| {
                let model: f64 = scaled
                    .iter()
                    .zip(&solution)
                    .map(|(col, &z)| col[r] * z)
                    .sum();
                b[r] - model
            })
            .collect();
        let correction: Vec<f64> = scaled
            .iter()
            .map(|col| col.iter().zip(&residual).map(|(x, y)| x * y).sum())
            .collect();
        for (slot, step) in solution.iter_mut().zip(solve(&correction)) {
            *slot += step;
        }
    }
    // the equilibrated variables are `z'_k = norm_k z_k`
    Ok(solution
        .iter()
        .zip(&norms)
        .map(|(&z, &norm)| z / norm)
        .collect())
}

/// The non-negative minimizer of `|a w - b|^2`, `a` being row-major
/// with `columns` columns, by the Lawson-Hanson active set method.
///
/// # Errors
/// Returns `Error::NotConverged` when the active set keeps changing
/// beyond the iteration bound, and the errors of the passive solutions.
fn non_negative_least_squares(a: &[f64], b: &[f64], columns: usize) -> Result<Vec<f64>, Error> {
    let rows = b.len();
    let model = |w: &[f64]| -> Vec<f64> {
        (0..rows)
            .map(|r| {
                a[r * columns..(r + 1) * columns]
                    .iter()
                    .zip(w)
                    .map(|(x, &y)| x * y)
                    .sum()
            })
            .collect()
    };
    let transpose = |v: &[f64]| -> Vec<f64> {
        (0..columns)
            .map(|c| (0..rows).map(|r| a[r * columns + c] * v[r]).sum())
            .collect()
    };
    let mut weights = vec![0.0; columns];
    let scale = transpose(b)
        .iter()
        .fold(0.0f64, |high, g| high.max(g.abs()));
    if scale == 0.0 {
        return Ok(weights);
    }
    let tolerance = 1e-12 * scale;
    let mut passive: Vec<usize> = Vec::new();
    let bound = 30 * columns + 30;
    let mut converged = false;
    for _ in 0..bound {
        let residual: Vec<f64> = b.iter().zip(model(&weights)).map(|(x, y)| x - y).collect();
        let slope = transpose(&residual);
        let next = (0..columns)
            .filter(|c| !passive.contains(c))
            .max_by(|&x, &y| slope[x].total_cmp(&slope[y]));
        let Some(next) = next else {
            converged = true;
            break;
        };
        if slope[next] <= tolerance {
            converged = true;
            break;
        }
        passive.push(next);
        loop {
            let trial = passive_solution(a, b, columns, &passive, rows)?;
            if trial.iter().all(|&z| z > 0.0) {
                for (k, &c) in passive.iter().enumerate() {
                    weights[c] = trial[k];
                }
                break;
            }
            // stop at the first weight that would turn negative
            let mut alpha = 1.0f64;
            for (k, &c) in passive.iter().enumerate() {
                if trial[k] <= 0.0 && weights[c] > 0.0 {
                    alpha = alpha.min(weights[c] / (weights[c] - trial[k]));
                }
            }
            for (k, &c) in passive.iter().enumerate() {
                weights[c] += alpha * (trial[k] - weights[c]);
            }
            let mut k = 0;
            while k < passive.len() {
                if weights[passive[k]] <= 0.0 {
                    weights[passive[k]] = 0.0;
                    passive.remove(k);
                } else {
                    k += 1;
                }
            }
            if passive.is_empty() {
                break;
            }
        }
    }
    if !converged {
        return Err(Error::NotConverged {
            iterations: bound,
            residual: transpose(
                &b.iter()
                    .zip(model(&weights))
                    .map(|(x, y)| x - y)
                    .collect::<Vec<f64>>(),
            )
            .into_iter()
            .fold(0.0f64, |high, g| high.max(g)),
        });
    }
    Ok(weights)
}

/// The Lanczos tridiagonalization of the diagonal matrix of the `grid`
/// started from the square roots of the `weights`: the diagonal and the
/// off-diagonal of the Jacobi matrix.
fn tridiagonalize(grid: &[f64], weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let size = grid.len();
    let norm = weights.iter().sum::<f64>().sqrt();
    let scale = grid.iter().fold(1.0f64, |high, &eps| high.max(eps.abs()));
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
}
