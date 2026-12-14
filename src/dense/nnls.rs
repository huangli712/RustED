//
// Project : RustED (风荷)
// File    : src/dense/nnls.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the non-negative least squares: a positive measure on a fixed grid
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::{eigh, spectral_solve};

/// Relative tolerance of the eigenvalues of the normal matrix of the
/// passive set: the smaller ones are discarded.
const RANK_CUTOFF: f64 = 1e-14;

/// The hybridization function `sum_k w_k / (z - eps_k)` of the measure.
pub(crate) fn measure(weights: &[f64], grid: &[f64], z: Complex) -> Complex {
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
        spectral_solve(&values, &vectors, right, |value| {
            value > RANK_CUTOFF * largest
        })
        .unwrap_or_else(|| vec![0.0; size])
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
pub(crate) fn non_negative_least_squares(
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
    use super::*;

    /// The non-negative minimizer of `|a w - b|^2`: the positive solution
    /// of a consistent system is found, a component the unconstrained
    /// solution takes negative stays at zero.
    #[test]
    fn the_minimizer_stays_non_negative() {
        // the columns `(1, 0, 1)` and `(0, 1, 1)`
        let a = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let found = non_negative_least_squares(&a, &[1.0, 1.0, 2.0], 2).expect("solved");
        assert!(
            (found[0] - 1.0).abs() < 1e-12 && (found[1] - 1.0).abs() < 1e-12,
            "{found:?}"
        );
        // the least squares solution `(1.5, -0.25)` is not admissible
        let found = non_negative_least_squares(&a, &[2.0, 0.0, 1.0], 2).expect("solved");
        assert!(
            (found[0] - 1.5).abs() < 1e-12 && found[1].abs() < 1e-12,
            "{found:?}"
        );
    }
}
