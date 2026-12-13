//
// Project : RustED (风荷)
// File    : src/bath/nnls.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the non-negative least squares: a positive measure on a fixed grid
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::eigh;

/// Relative tolerance of the eigenvalues of the normal matrix of the
/// passive set: the smaller ones are discarded.
const RANK_CUTOFF: f64 = 1e-14;

/// The hybridization function `sum_k w_k / (z - eps_k)` of the measure.
pub(super) fn measure(weights: &[f64], grid: &[f64], z: Complex) -> Complex {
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
pub(super) fn non_negative_least_squares(
    a: &[f64],
    b: &[f64],
    columns: usize,
) -> Result<Vec<f64>, Error> {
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

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    use super::super::bath_discretize::{fit_matsubara, uniform_grid};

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
}
