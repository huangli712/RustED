//
// Project : RustED (风荷)
// File    : src/dmft/bath_lanczos.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a hybridization function discretized into a bath: a
//           positive measure on a fixed grid by non-negative least
//           squares, or a star bath given directly, then a Lanczos
//           tridiagonalization; a hybridization matrix as a star bath
//           of Hermitian positive weights
//

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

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
/// of energies, tridiagonalized into a chain; one deserialized holds a
/// hop less than on-site energies, a weight for every energy of its
/// grid, the weights not negative.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "BathData")]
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

/// `Bath` as deserialized, before its parts are checked.
#[derive(Deserialize)]
struct BathData {
    /// On-site energies of the chain.
    energies: Vec<f64>,

    /// Hoppings of the chain.
    hoppings: Vec<f64>,

    /// Square of the coupling to the first site.
    weight: f64,

    /// Weights of the measure.
    weights: Vec<f64>,

    /// Energies of the grid.
    grid: Vec<f64>,

    /// Root mean square relative distance to the data.
    residual: f64,
}

impl TryFrom<BathData> for Bath {
    type Error = String;

    fn try_from(raw: BathData) -> Result<Bath, String> {
        if raw.energies.is_empty() {
            return Err("Bath: a chain without a site".to_owned());
        }
        if raw.hoppings.len() + 1 != raw.energies.len() {
            return Err(format!(
                "Bath: {} hoppings for {} on-site energies",
                raw.hoppings.len(),
                raw.energies.len()
            ));
        }
        if raw.weights.len() != raw.grid.len() {
            return Err(format!(
                "Bath: {} weights on a grid of {} energies",
                raw.weights.len(),
                raw.grid.len()
            ));
        }
        let numbers = raw
            .energies
            .iter()
            .chain(&raw.hoppings)
            .chain(&raw.weights)
            .chain(&raw.grid)
            .copied()
            .chain([raw.weight, raw.residual]);
        if numbers.clone().any(|x| !x.is_finite()) {
            return Err("Bath: an element is not finite".to_owned());
        }
        if raw.weight < 0.0 || raw.weights.iter().any(|w| *w < 0.0) {
            return Err("Bath: a negative weight".to_owned());
        }
        if raw.residual < 0.0 {
            return Err("Bath: a negative residual".to_owned());
        }
        Ok(Bath {
            energies: raw.energies,
            hoppings: raw.hoppings,
            weight: raw.weight,
            weights: raw.weights,
            grid: raw.grid,
            residual: raw.residual,
        })
    }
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

    /// The chain of the star bath of the `levels` `(eps_k, w_k)`: the
    /// measure `sum_k w_k / (z - eps_k)` tridiagonalized, the levels
    /// ascending, those of one energy merged. `Bath::residual` is zero:
    /// nothing was fitted.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an energy or a weight that is not
    /// finite, for a negative weight and for a measure without positive
    /// weight.
    pub fn from_star(levels: &[(f64, f64)]) -> Result<Bath, Error> {
        chain(levels, 0.0)
    }
}

/// The star bath of a hybridization function with off-diagonal elements,
/// `Delta(z) = sum_k W_k / (z - eps_k)`, with Hermitian positive
/// semidefinite weights; one deserialized holds as many weights as
/// energies, every one square and of the order of the first, Hermitian
/// and positive semidefinite.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "MatrixBathData")]
pub struct MatrixBath {
    /// The energies of the levels, ascending and distinct.
    pub energies: Vec<f64>,

    /// The weights `W_k` of the levels, Hermitian positive semidefinite.
    pub weights: Vec<Matrix>,

    /// The root mean square relative distance of the measure to the
    /// data it was fitted to.
    pub residual: f64,
}

/// `MatrixBath` as deserialized, before its parts are checked.
#[derive(Deserialize)]
struct MatrixBathData {
    /// The energies of the levels.
    energies: Vec<f64>,

    /// The weights of the levels.
    weights: Vec<Matrix>,

    /// The residual of the fit.
    residual: f64,
}

impl TryFrom<MatrixBathData> for MatrixBath {
    type Error = String;

    fn try_from(raw: MatrixBathData) -> Result<MatrixBath, String> {
        let bath = MatrixBath {
            energies: raw.energies,
            weights: raw.weights,
            residual: raw.residual,
        };
        bath.problem()?;
        Ok(bath)
    }
}

impl MatrixBath {
    /// What is wrong with the bath when its parts do not belong together.
    fn problem(&self) -> Result<(), String> {
        if self.energies.is_empty() {
            return Err("MatrixBath: a bath without a level".to_owned());
        }
        if self.weights.len() != self.energies.len() {
            return Err(format!(
                "MatrixBath: {} weights for {} levels",
                self.weights.len(),
                self.energies.len()
            ));
        }
        let order = self.weights[0].nrows();
        if order == 0 {
            return Err("MatrixBath: a weight without a row".to_owned());
        }
        if self
            .weights
            .iter()
            .any(|w| w.nrows() != order || w.ncols() != order)
        {
            return Err(format!(
                "MatrixBath: the weights are square matrices of the order {order}"
            ));
        }
        let largest = self
            .weights
            .iter()
            .flat_map(|weight| weight.raw().iter().map(|z| z.abs()))
            .chain(self.energies.iter().map(|eps| eps.abs()))
            .fold(0.0f64, |high, value| high.max(value));
        if self.energies.iter().any(|eps| !eps.is_finite())
            || !self.residual.is_finite()
            || self.residual < 0.0
        {
            return Err(
                "MatrixBath: an element is not finite or the residual is negative".to_owned(),
            );
        }
        for (before, after) in self.energies.windows(2).map(|pair| (pair[0], pair[1])) {
            if before >= after {
                return Err("MatrixBath: the energies are ascending and distinct".to_owned());
            }
        }
        for weight in &self.weights {
            if weight.raw().iter().any(|z| !z.is_finite()) {
                return Err("MatrixBath: an element of a weight is not finite".to_owned());
            }
            for a in 0..order {
                for b in 0..order {
                    if (weight.get(a, b) - weight.get(b, a).conj()).abs() > 1e-12 * (1.0 + largest)
                    {
                        return Err("MatrixBath: a weight is not Hermitian".to_owned());
                    }
                }
            }
            let (eigenvalues, _) =
                eigh(&hermitian_part(weight)).map_err(|error| error.to_string())?;
            if eigenvalues[0] < -1e-12 * (1.0 + largest) {
                return Err("MatrixBath: a weight is not positive semidefinite".to_owned());
            }
        }
        Ok(())
    }

    /// The hybridization function `Delta(z)` of the bath at `z`.
    pub fn delta(&self, z: Complex) -> Matrix {
        let order = self.weights[0].nrows();
        let mut out = Matrix::zeros_shape(order, order);
        for (&eps, weight) in self.energies.iter().zip(&self.weights) {
            let factor = Complex::ONE / (z - Complex::from(eps));
            for a in 0..order {
                for b in 0..order {
                    out.set(a, b, out.get(a, b) + weight.get(a, b) * factor);
                }
            }
        }
        out
    }

    /// The bath of the star `levels` `(eps_k, W_k)` given directly: the
    /// levels of one energy merged, ascending, the levels without weight
    /// left out, the residual zero because nothing was fitted.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for levels that do not make a bath
    /// of one order, with finite energies and weights Hermitian positive
    /// semidefinite.
    pub fn from_star(levels: &[(f64, Matrix)]) -> Result<MatrixBath, Error> {
        let Some((_, first)) = levels.first() else {
            return Err(Error::InvalidInput(
                "MatrixBath::from_star: a bath without a level".to_owned(),
            ));
        };
        let order = first.nrows();
        if order == 0 || first.ncols() != order {
            return Err(Error::InvalidInput(
                "MatrixBath::from_star: square weights".to_owned(),
            ));
        }
        let mut poles: Vec<(f64, Matrix)> = Vec::with_capacity(levels.len());
        let largest = levels
            .iter()
            .flat_map(|(_, weight)| weight.raw().iter().map(|z| z.abs()))
            .fold(0.0f64, |high, value| high.max(value));
        for &(eps, ref weight) in levels {
            if !eps.is_finite() || weight.nrows() != order || weight.ncols() != order {
                return Err(Error::InvalidInput(
                    "MatrixBath::from_star: finite energies and square weights of one order"
                        .to_owned(),
                ));
            }
            if (0..order).any(|a| {
                (a..order).any(|b| {
                    (weight.get(a, b) - weight.get(b, a).conj()).abs() > 1e-12 * (1.0 + largest)
                })
            }) {
                return Err(Error::InvalidInput(
                    "MatrixBath::from_star: Hermitian weights".to_owned(),
                ));
            }
            if weight.raw().iter().all(|z| *z == Complex::ZERO) {
                continue;
            }
            match poles.iter_mut().find(|(found, _)| *found == eps) {
                Some((_, found)) => {
                    for i in 0..order {
                        for j in 0..order {
                            found.set(i, j, found.get(i, j) + weight.get(i, j));
                        }
                    }
                }
                None => poles.push((eps, weight.clone())),
            }
        }
        poles.sort_by(|a, b| a.0.total_cmp(&b.0));
        let bath = MatrixBath {
            energies: poles.iter().map(|pole| pole.0).collect(),
            weights: poles
                .into_iter()
                .map(|pole| hermitian_part(&pole.1))
                .collect(),
            residual: 0.0,
        };
        match bath.problem() {
            Ok(()) => Ok(bath),
            Err(message) => Err(Error::InvalidInput(format!(
                "MatrixBath::from_star: {message}"
            ))),
        }
    }

    /// The modes of every level: the coupling matrix `B` of the level
    /// between the impurity modes, its rows, and the fermions of the
    /// level, its columns, with `B B^dag = W_k`: one fermion per
    /// eigenvalue of the weight that is not zero.
    ///
    /// # Errors
    /// Returns the errors of `eigh`.
    pub(super) fn couplings(&self) -> Result<Vec<Matrix>, Error> {
        self.weights
            .iter()
            .map(|weight| {
                let order = weight.nrows();
                let (eigenvalues, vectors) = eigh(&hermitian_part(weight))?;
                let largest = eigenvalues[order - 1].max(0.0);
                let kept: Vec<usize> = (0..order)
                    .filter(|&k| eigenvalues[k] > 1e-13 * largest)
                    .collect();
                let mut coupling = Matrix::zeros_shape(order, kept.len());
                for (column, &k) in kept.iter().enumerate() {
                    let scale = eigenvalues[k].sqrt();
                    for a in 0..order {
                        coupling.set(a, column, vectors.get(a, k).scale(scale));
                    }
                }
                Ok(coupling)
            })
            .collect()
    }
}

/// The Hermitian part `(a + a^dag) / 2` of the square `a`.
fn hermitian_part(a: &Matrix) -> Matrix {
    let order = a.nrows();
    let mut out = Matrix::zeros_shape(order, order);
    for i in 0..order {
        for j in 0..order {
            out.set(i, j, (a.get(i, j) + a.get(j, i).conj()).scale(0.5));
        }
    }
    out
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

/// The chain of the star bath of the `levels` `(eps_k, w_k)`, the
/// measure `sum_k w_k / (z - eps_k)` tridiagonalized: the levels
/// ascending, those of one energy merged, the levels without weight
/// left out, and `Bath::residual` equal to `residual`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an energy or a weight that is not
/// finite, for a negative weight and for a measure without positive
/// weight.
pub(super) fn chain(levels: &[(f64, f64)], residual: f64) -> Result<Bath, Error> {
    let mut poles: Vec<(f64, f64)> = Vec::with_capacity(levels.len());
    for &(eps, w) in levels {
        if !eps.is_finite() || !w.is_finite() || w < 0.0 {
            return Err(Error::InvalidInput(
                "bath: the levels are finite energies with finite, not negative weights".to_owned(),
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
    let (energies, hoppings) = tridiagonalize(&grid, &weights);
    Ok(Bath {
        energies,
        hoppings,
        weight,
        weights,
        grid,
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
    // the spectral weight of the data, summed over the frequencies: a
    // Hermitian positive semidefinite matrix for the data of a measure
    let mut source = Matrix::zeros_shape(order, order);
    for (n, matrix) in delta.iter().enumerate() {
        let omega = (2 * n + 1) as f64 * PI / beta;
        for a in 0..order {
            for b in 0..order {
                let part = matrix.get(a, b).im / omega;
                let hermitian = 0.5 * (part + matrix.get(b, a).im / omega);
                source.set(a, b, source.get(a, b) - Complex::from(hermitian));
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

    /// A chain bath is JSON and comes back, and one without a site,
    /// with a hop too many, without the weight of an energy of its grid
    /// or with a negative weight is refused.
    #[test]
    fn a_chain_is_json_and_comes_back() {
        let bath = Bath {
            energies: vec![0.0, 1.0],
            hoppings: vec![0.5],
            weight: 1.0,
            weights: vec![0.6, 0.4],
            grid: vec![-1.0, 1.0],
            residual: 0.0,
        };
        let json = serde_json::to_string(&bath).expect("serialize");
        let back: Bath = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.energies, bath.energies);
        assert_eq!(back.hoppings, bath.hoppings);
        assert_eq!(back.weight, bath.weight);
        assert_eq!(back.weights, bath.weights);
        assert_eq!(back.grid, bath.grid);
        assert_eq!(back.residual, bath.residual);
        let value = serde_json::to_value(&bath).expect("value");
        for (field, bad) in [
            ("energies", serde_json::json!([])),
            ("hoppings", serde_json::json!([0.5, 0.2])),
            ("weights", serde_json::json!([0.5])),
            ("weight", serde_json::json!(-1.0)),
        ] {
            let mut broken = value.clone();
            broken[field] = bad;
            let err = serde_json::from_value::<Bath>(broken).expect_err(field);
            assert!(err.to_string().contains("Bath"), "{err}");
        }
    }

    /// `Bath::from_star` is the chain of the star bath: the same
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
        let bath = Bath::from_star(&levels).expect("bath");
        assert_eq!(bath.residual, 0.0);
        assert_eq!(bath.grid, vec![-2.0, 0.0, 1.0]);
        assert_eq!(bath.weights, vec![0.25, 0.5, 0.125]);
        assert_eq!(bath.weight, 0.875);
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
                matches!(Bath::from_star(&bad), Err(Error::InvalidInput(_))),
                "{bad:?}"
            );
        }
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

    /// `MatrixBath::from_star` is the star bath of the levels: the same
    /// function, the levels ascending and those of one energy merged, a
    /// level without weight left out, the couplings of every level with
    /// `B B^dag = W` and a fermion per eigenvalue that is not zero. A
    /// weight that is not Hermitian or not positive semidefinite, an
    /// energy that is not a number and no level are rejected, and the
    /// bath is JSON and comes back.
    #[test]
    fn a_matrix_star_bath_given_directly_is_its_levels() {
        let (cos, sin) = (0.6f64.sqrt(), 0.8f64.sqrt());
        let poles = [
            (-1.0, [0.5, 0.25]),
            (0.4, [0.125, 0.5]),
            (2.0, [0.25, 0.125]),
        ];
        let levels = rotated(&poles, cos, sin);
        let mut given = levels.clone();
        given.swap(0, 2);
        given.push((7.0, Matrix::zeros(2)));
        given.push((-1.0, Matrix::from_real(2, 2, &[0.0, 0.0, 0.0, 0.125])));
        let bath = MatrixBath::from_star(&given).expect("bath");
        assert_eq!(bath.energies, vec![-1.0, 0.4, 2.0]);
        assert_eq!(bath.residual, 0.0);
        let mut merged = levels[0].1.clone();
        merged.set(1, 1, merged.get(1, 1) + Complex::from(0.125));
        let exact = [merged, levels[1].1.clone(), levels[2].1.clone()];
        assert!(agree_matrices(&bath.weights, &exact, 1e-15));
        for z in [Complex::new(0.0, PI), Complex::new(0.3, 0.7)] {
            let found = bath.delta(z);
            let exact = matrix_star(
                &[
                    (-1.0, exact[0].clone()),
                    (0.4, exact[1].clone()),
                    (2.0, exact[2].clone()),
                ],
                z,
            );
            assert!(agree_matrices(&[found], &[exact], 1e-14), "{z:?}");
        }
        let couplings = bath.couplings().expect("couplings");
        assert_eq!(
            couplings.iter().map(|b| b.ncols()).collect::<Vec<_>>(),
            vec![2, 2, 2]
        );
        for (b, weight) in couplings.iter().zip(&exact) {
            let product = b.matmul(&b.adjoint());
            assert!(agree_matrices(
                &[product],
                std::slice::from_ref(weight),
                1e-14
            ));
        }
        let json = serde_json::to_string(&bath).expect("serialize");
        let back: MatrixBath = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, bath);
        let not_hermitian = Matrix::from_vec(
            2,
            2,
            vec![Complex::ONE, Complex::ONE, Complex::ZERO, Complex::ONE],
        );
        let not_positive = Matrix::from_real(2, 2, &[-1.0, 0.0, 0.0, 0.0]);
        let not_square = Matrix::zeros_shape(2, 1);
        for bad in [
            vec![(0.0, not_hermitian)],
            vec![(0.0, not_positive)],
            vec![(0.0, not_square)],
            vec![(f64::NAN, Matrix::identity(1))],
            Vec::new(),
        ] {
            assert!(
                matches!(MatrixBath::from_star(&bad), Err(Error::InvalidInput(_))),
                "{bad:?}"
            );
        }
    }
}
