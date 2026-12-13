//
// Project : RustED (风荷)
// File    : src/bath/star.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the star bath of an impurity model: its levels and couplings,
//           scalar or a matrix, built from the chain they come of
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::eigh;

/// A step of the Lanczos recursion ends when its off-diagonal falls
/// below this fraction of the largest energy of the grid: the Krylov
/// space is exhausted.
const BREAKDOWN: f64 = 1e-13;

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
/// semidefinite weights.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixBath {
    /// The energies of the levels, ascending and distinct.
    pub energies: Vec<f64>,

    /// The weights `W_k` of the levels, Hermitian positive semidefinite.
    pub weights: Vec<Matrix>,

    /// The root mean square relative distance of the measure to the
    /// data it was fitted to.
    pub residual: f64,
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
    pub(crate) fn couplings(&self) -> Result<Vec<Matrix>, Error> {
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

/// The Lanczos tridiagonalization of the diagonal matrix of the `grid`
/// started from the square roots of the `weights`: the diagonal and the
/// off-diagonal of the Jacobi matrix.
pub(super) fn tridiagonalize(grid: &[f64], weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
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

/// The chain of the star bath of the `levels` `(eps_k, w_k)`, the
/// measure `sum_k w_k / (z - eps_k)` tridiagonalized: the levels
/// ascending, those of one energy merged, the levels without weight
/// left out, and `Bath::residual` equal to `residual`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an energy or a weight that is not
/// finite, for a negative weight and for a measure without positive
/// weight.
pub(crate) fn chain(levels: &[(f64, f64)], residual: f64) -> Result<Bath, Error> {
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

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    /// The star bath `sum_a v_a^2 / (z - eps_a)`.
    fn star(poles: &[(f64, f64)], z: Complex) -> Complex {
        poles.iter().fold(Complex::ZERO, |acc, &(eps, v)| {
            acc + Complex::from(v * v) / (z - Complex::from(eps))
        })
    }

    /// Whether the `bath` reproduces the star `poles` at the `points`,
    /// up to `tolerence` times `1 + |Delta|`.
    fn reproduces(bath: &Bath, poles: &[(f64, f64)], points: &[Complex], tolerance: f64) -> bool {
        points.iter().all(|&z| {
            let exact = star(poles, z);
            (bath.delta(z).expect("delta") - exact).abs() <= tolerance * (1.0 + exact.abs())
        })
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

    /// `MatrixBath::from_star` is the star bath of the levels: the same
    /// function, the levels ascending and those of one energy merged, a
    /// level without weight left out, the couplings of every level with
    /// `B B^dag = W` and a fermion per eigenvalue that is not zero. A
    /// weight that is not Hermitian or not positive semidefinite, an
    /// energy that is not a number and no level are rejected.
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
