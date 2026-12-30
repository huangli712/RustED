//
// Project : RustED (风荷)
// File    : src/bath/matrix.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the star bath of an impurity model with off-diagonal elements:
//           the levels and their matrix weights, given directly or fitted
//           to the hybridization matrix on the Matsubara axis
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::math::iomega;

use crate::dense::MatrixExt;
use crate::error::Error;

use crate::dense::HERMITICITY_TOLERANCE;

use crate::bath::chain::measure_matsubara;
use crate::bath::measure::{check_grid, relative_weight};
use crate::dense::eigh;

/// The smallest eigenvalue of a weight below `-INDEFINITE` times one plus
/// the largest magnitude of the bath: the weight is not positive
/// semidefinite, an eigenvalue that little below zero being the roundoff
/// of the eigensolver.
const INDEFINITE: f64 = 1e-12;

/// An eigenvalue of a weight above `KEPT` times the largest eigenvalue of
/// the weight gets a fermion: the smaller ones are zero within roundoff.
const KEPT: f64 = 1e-13;

/// The star bath of a hybridization function with off-diagonal elements,
/// `Delta(z) = sum_k W_k / (z - eps_k)`, with Hermitian positive
/// semidefinite weights.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixStarBath {
    /// The energies of the levels, ascending and distinct.
    pub energies: Vec<f64>,

    /// The weights `W_k` of the levels, Hermitian positive semidefinite.
    pub weights: Vec<DenseMat>,

    /// The root mean square relative distance of the measure to the
    /// data it was fitted to.
    pub residual: f64,
}

impl MatrixStarBath {
    /// What is wrong with the bath when its parts do not belong together,
    /// the weights Hermitian by construction: `from_star` refuses the
    /// others before taking their Hermitian part.
    fn problem(&self) -> Result<(), String> {
        if self.energies.is_empty() {
            return Err("a bath without a level".to_owned());
        }
        if self.weights.len() != self.energies.len() {
            return Err(format!(
                "{} weights for {} levels",
                self.weights.len(),
                self.energies.len()
            ));
        }
        let order = self.weights[0].nrows();
        if self
            .weights
            .iter()
            .any(|w| w.nrows() != order || w.ncols() != order)
        {
            return Err(format!(
                "the weights are square matrices of the order {order}"
            ));
        }
        let largest = self
            .weights
            .iter()
            .flat_map(|weight| weight.as_slice().iter().map(|z| z.abs()))
            .chain(self.energies.iter().map(|eps| eps.abs()))
            .fold(0.0f64, |high, value| high.max(value));
        if self.energies.iter().any(|eps| !eps.is_finite())
            || !self.residual.is_finite()
            || self.residual < 0.0
        {
            return Err("an element is not finite or the residual is negative".to_owned());
        }
        for (before, after) in self.energies.windows(2).map(|pair| (pair[0], pair[1])) {
            if before >= after {
                return Err("the energies are ascending and distinct".to_owned());
            }
        }
        for weight in &self.weights {
            if weight.as_slice().iter().any(|z| !z.is_finite()) {
                return Err("an element of a weight is not finite".to_owned());
            }
            let (eigenvalues, _) =
                eigh(&weight.hermitian_part()).map_err(|error| error.to_string())?;
            if eigenvalues[0] < -INDEFINITE * (1.0 + largest) {
                return Err("a weight is not positive semidefinite".to_owned());
            }
        }
        Ok(())
    }

    /// The hybridization function `Delta(z)` of the bath at `z`.
    pub fn delta(&self, z: Complex) -> DenseMat {
        let order = self.weights[0].nrows();
        let mut out = DenseMat::zeros_shape(order, order);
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
    pub fn from_star(levels: &[(f64, DenseMat)]) -> Result<MatrixStarBath, Error> {
        let Some((_, first)) = levels.first() else {
            return Err(Error::InvalidInput(
                "MatrixStarBath::from_star: a bath without a level".to_owned(),
            ));
        };
        let order = first.nrows();
        if order == 0 || first.ncols() != order {
            return Err(Error::InvalidInput(
                "MatrixStarBath::from_star: square weights".to_owned(),
            ));
        }
        let mut poles: Vec<(f64, DenseMat)> = Vec::with_capacity(levels.len());
        let largest = levels
            .iter()
            .flat_map(|(_, weight)| weight.as_slice().iter().map(|z| z.abs()))
            .fold(0.0f64, |high, value| high.max(value));
        for &(eps, ref weight) in levels {
            if !eps.is_finite() || weight.nrows() != order || weight.ncols() != order {
                return Err(Error::InvalidInput(
                    "MatrixStarBath::from_star: finite energies and square weights of one order"
                        .to_owned(),
                ));
            }
            if (0..order).any(|a| {
                (a..order).any(|b| {
                    (weight.get(a, b) - weight.get(b, a).conj()).abs()
                        > HERMITICITY_TOLERANCE * (1.0 + largest)
                })
            }) {
                return Err(Error::InvalidInput(
                    "MatrixStarBath::from_star: Hermitian weights".to_owned(),
                ));
            }
            if weight.as_slice().iter().all(|z| *z == Complex::ZERO) {
                continue;
            }
            match poles.iter_mut().find(|(found, _)| *found == eps) {
                Some((_, found)) => *found = found.add(weight),
                None => poles.push((eps, weight.clone())),
            }
        }
        poles.sort_by(|a, b| a.0.total_cmp(&b.0));
        let bath = MatrixStarBath {
            energies: poles.iter().map(|pole| pole.0).collect(),
            weights: poles
                .into_iter()
                .map(|pole| pole.1.hermitian_part())
                .collect(),
            residual: 0.0,
        };
        match bath.problem() {
            Ok(()) => Ok(bath),
            Err(message) => Err(Error::InvalidInput(format!(
                "MatrixStarBath::from_star: {message}"
            ))),
        }
    }

    /// The modes of every level: the coupling matrix `B` of the level
    /// between the impurity modes, its rows, and the fermions of the
    /// level, its columns, with `B B^dag = W_k`: one fermion per
    /// eigenvalue of the weight that is not zero.
    ///
    /// # Errors
    /// Returns the errors of `eigh` and `Error::InvalidInput` when the
    /// weight of a level holds no positive eigenvalue, the level
    /// connecting no fermion.
    pub(crate) fn couplings(&self) -> Result<Vec<DenseMat>, Error> {
        self.weights
            .iter()
            .enumerate()
            .map(|(k, weight)| {
                let order = weight.nrows();
                let (eigenvalues, vectors) = eigh(&weight.hermitian_part())?;
                let largest = eigenvalues[order - 1].max(0.0);
                let kept: Vec<usize> = (0..order)
                    .filter(|&a| eigenvalues[a] > KEPT * largest)
                    .collect();
                if kept.is_empty() {
                    return Err(Error::InvalidInput(format!(
                        "MatrixStarBath::couplings: the weight of the level {k} holds no positive eigenvalue"
                    )));
                }
                let mut coupling = DenseMat::zeros_shape(order, kept.len());
                for (column, &e) in kept.iter().enumerate() {
                    let scale = eigenvalues[e].sqrt();
                    for a in 0..order {
                        coupling.set(a, column, vectors.get(a, e).scale(scale));
                    }
                }
                Ok(coupling)
            })
            .collect()
    }

    /// The residual of the bath once its parts are checked to belong
    /// together: at least one level, one weight per level, the weights
    /// square matrices of the `order`, every value finite, the residual
    /// finite and not negative. The baths of this module are so by
    /// construction; a bath a solver assembles from the public fields is
    /// checked here.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput`, named after the `caller`, for a
    /// bath whose parts do not belong together.
    pub(crate) fn checked_residual(&self, caller: &str, order: usize) -> Result<f64, Error> {
        if !self.residual.is_finite()
            || self.residual < 0.0
            || self.energies.is_empty()
            || self.energies.len() != self.weights.len()
            || self.energies.iter().any(|x| !x.is_finite())
            || self.weights.iter().any(|weight| {
                weight.nrows() != order || weight.ncols() != order || !weight.is_finite()
            })
        {
            return Err(Error::InvalidInput(format!(
                "{caller}: invalid matrix bath dimensions, values or fit residual"
            )));
        }
        Ok(self.residual)
    }
}

/// The matrix star bath of the hybridization function given on the
/// Matsubara axis by square matrices, `delta[n] = Delta(i omega_n)` with
/// `Delta(i omega_n) = sum_k W_k / (i omega_n - eps_k)`: the eigenvectors
/// of the spectral weight of the data summed over the frequencies give
/// a basis common to the levels, the diagonal of the data in that basis
/// is the positive measure on the `grid` of a fit channel by channel,
/// and the weights of a level are those weights carried back to the
/// basis of the modes, Hermitian positive semidefinite. The measure is
/// exact for weights with common eigenvectors; otherwise the part of
/// the data off that diagonal is left out, and `MatrixStarBath::residual`,
/// the root mean square relative distance of the measure to the data,
/// tells how much.
///
/// # Errors
/// Returns `Error::InvalidInput` for a grid that is not finite,
/// increasing and not empty, for a `beta` that is not finite and
/// positive and for data that are not finite, not empty and not square
/// matrices of one order or not a positive measure on the grid in a
/// channel, and the errors of `eigh`.
pub fn fit_matrix_matsubara(
    beta: f64,
    delta: &[DenseMat],
    grid: &[f64],
) -> Result<MatrixStarBath, Error> {
    check_grid(grid)?;
    let order = delta.first().map_or(0, DenseMat::nrows);
    if !beta.is_finite()
        || beta <= 0.0
        || order == 0
        || delta
            .iter()
            .any(|matrix| matrix.nrows() != order || matrix.ncols() != order)
    {
        return Err(Error::InvalidInput(
            "fit_matrix_matsubara: beta must be finite and positive, the data square hybridization matrices of one order, not empty"
                .to_owned(),
        ));
    }
    if delta.iter().any(|matrix| {
        matrix
            .as_slice()
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    }) {
        return Err(Error::InvalidInput(
            "fit_matrix_matsubara: the hybridization function must be finite".to_owned(),
        ));
    }
    // the spectral weight of the data, summed over the frequencies:
    // `-(Delta - Delta^dag) / (2 i omega_n) = sum_k W_k / (omega_n^2 + eps_k^2)`,
    // Hermitian positive semidefinite whatever the sign of `eps_k`, its
    // eigenvectors common to the weights when the weights share them
    let mut source = DenseMat::zeros_shape(order, order);
    for (n, matrix) in delta.iter().enumerate() {
        let omega = iomega(beta, n as i64);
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
    let (_, vectors) = eigh(&source.hermitian_part())?;
    // the diagonal of the data in the basis of the channels
    let channels: Vec<Option<Vec<f64>>> = (0..order)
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
            measure_matsubara(beta, &data, grid).map(|(weights, _)| Some(weights))
        })
        .collect::<Result<_, _>>()?;
    let mut energies = Vec::new();
    let mut weights = Vec::new();
    for (k, &eps) in grid.iter().enumerate() {
        let diagonal: Vec<f64> = (0..order)
            .map(|j| channels[j].as_ref().map_or(0.0, |fitted| fitted[k]))
            .collect();
        if diagonal.iter().all(|w| *w == 0.0) {
            continue;
        }
        energies.push(eps);
        weights.push(diagonal_weight(&vectors, &diagonal));
    }
    if energies.is_empty() {
        return Err(Error::InvalidInput(
            "fit_matrix_matsubara: the fit has no positive weight, the data are not a positive measure on the grid"
                .to_owned(),
        ));
    }
    let bath = MatrixStarBath {
        energies,
        weights,
        residual: 0.0,
    };
    let mut residual = 0.0;
    for (n, matrix) in delta.iter().enumerate() {
        let z = Complex::new(0.0, iomega(beta, n as i64));
        let found = bath.delta(z);
        for a in 0..order {
            for b in 0..order {
                let distance = (found.get(a, b) - matrix.get(a, b)).abs()
                    * relative_weight(matrix.get(a, b).abs());
                residual += distance * distance;
            }
        }
    }
    Ok(MatrixStarBath {
        residual: (residual / (delta.len() * order * order) as f64).sqrt(),
        ..bath
    })
}

/// The weight `sum_j d_j v_j v_j^dag` carried by the columns `v_j` of
/// `vectors`, a weight with the `vectors` for eigenvectors.
fn diagonal_weight(vectors: &DenseMat, diagonal: &[f64]) -> DenseMat {
    let order = vectors.nrows();
    let mut out = DenseMat::zeros_shape(order, order);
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

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use std::slice::from_ref;

    use fir::math::linspace;

    use crate::testing::matrix_lists_close;

    /// The hybridization matrix `sum_k W_k / (z - eps_k)` of the `levels`.
    fn matrix_star(levels: &[(f64, DenseMat)], z: Complex) -> DenseMat {
        let order = levels[0].1.nrows();
        let mut out = DenseMat::zeros_shape(order, order);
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
    fn rotated(levels: &[(f64, [f64; 2])], cos: f64, sin: f64) -> Vec<(f64, DenseMat)> {
        levels
            .iter()
            .map(|&(eps, w)| {
                let mut weight = DenseMat::zeros_shape(2, 2);
                weight.set(0, 0, Complex::from(w[0] * cos * cos + w[1] * sin * sin));
                weight.set(1, 1, Complex::from(w[0] * sin * sin + w[1] * cos * cos));
                weight.set(0, 1, Complex::from(w[0] * cos * sin - w[1] * sin * cos));
                weight.set(1, 0, weight.get(0, 1));
                (eps, weight)
            })
            .collect()
    }

    /// The weights `U diag(w) U^dag` of the `levels` `(eps, w)` in the
    /// basis of the modes through the rotation of the phase `phase`
    /// between the two eigenvectors: their common eigenvectors are then
    /// complex, off the real axis.
    fn phased(levels: &[(f64, [f64; 2])], phase: f64) -> Vec<(f64, DenseMat)> {
        let (cos, sin) = (0.6f64.sqrt(), 0.8f64.sqrt());
        let mut unitary = DenseMat::zeros_shape(2, 2);
        unitary.set(0, 0, Complex::from(cos));
        unitary.set(1, 0, Complex::from(sin) * Complex::from_polar(1.0, phase));
        unitary.set(0, 1, Complex::from(-sin) * Complex::from_polar(1.0, -phase));
        unitary.set(1, 1, Complex::from(cos));
        levels
            .iter()
            .map(|&(eps, w)| {
                let mut diagonal = DenseMat::zeros_shape(2, 2);
                diagonal.set(0, 0, Complex::from(w[0]));
                diagonal.set(1, 1, Complex::from(w[1]));
                (eps, unitary.matmul(&diagonal).matmul(&unitary.adjoint()))
            })
            .collect()
    }

    /// `MatrixStarBath::from_star` is the star bath of the levels: the same
    /// function, the levels ascending and those of one energy merged, a
    /// level without weight left out, the couplings of every level with
    /// `B B^dag = W` and a fermion per eigenvalue that is not zero. A
    /// weight that is not Hermitian or not positive semidefinite, an
    /// energy that is not a number and no level are refused.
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
        given.push((7.0, DenseMat::zeros(2)));
        given.push((-1.0, DenseMat::from_real(2, 2, &[0.0, 0.0, 0.0, 0.125])));
        let bath = MatrixStarBath::from_star(&given).expect("bath");
        assert_eq!(bath.energies, vec![-1.0, 0.4, 2.0]);
        assert_eq!(bath.residual, 0.0);
        let mut merged = levels[0].1.clone();
        merged.set(1, 1, merged.get(1, 1) + Complex::from(0.125));
        let exact = [merged, levels[1].1.clone(), levels[2].1.clone()];
        assert!(matrix_lists_close(&bath.weights, &exact, 1e-15));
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
            assert!(matrix_lists_close(&[found], &[exact], 1e-14), "{z:?}");
        }
        let couplings = bath.couplings().expect("couplings");
        assert_eq!(
            couplings.iter().map(|b| b.ncols()).collect::<Vec<_>>(),
            vec![2, 2, 2]
        );
        for (b, weight) in couplings.iter().zip(&exact) {
            let product = b.matmul(&b.adjoint());
            assert!(matrix_lists_close(&[product], from_ref(weight), 1e-14));
        }
        let not_hermitian = DenseMat::from_vec(
            2,
            2,
            vec![Complex::ONE, Complex::ONE, Complex::ZERO, Complex::ONE],
        );
        let not_positive = DenseMat::from_real(2, 2, &[-1.0, 0.0, 0.0, 0.0]);
        let not_square = DenseMat::zeros_shape(2, 1);
        for bad in [
            vec![(0.0, not_hermitian)],
            vec![(0.0, not_positive)],
            vec![(0.0, not_square)],
            vec![(f64::NAN, DenseMat::identity(1))],
            Vec::new(),
        ] {
            assert!(
                matches!(MatrixStarBath::from_star(&bad), Err(Error::InvalidInput(_))),
                "{bad:?}"
            );
        }
    }

    /// A level whose weight has no positive eigenvalue, a weight that is
    /// zero within the tolerance of the check, connects no fermion: its
    /// couplings are refused naming the level, no matrix without a column
    /// being built.
    #[test]
    fn a_level_without_a_positive_eigenvalue_is_refused() {
        let bath = MatrixStarBath {
            energies: vec![0.0],
            weights: vec![DenseMat::from_real(2, 2, &[-1e-20, 0.0, 0.0, -1e-20])],
            residual: 0.0,
        };
        assert!(bath.problem().is_ok());
        let err = bath.couplings().expect_err("no fermion");
        assert!(
            matches!(err, Error::InvalidInput(ref message) if message == "MatrixStarBath::couplings: the weight of the level 0 holds no positive eigenvalue"),
            "{err:?}"
        );
    }

    /// A hybridization matrix whose weights share their eigenvectors is
    /// recovered from the Matsubara axis by `fit_matrix_matsubara`: the
    /// levels on their grid points, the weights in the basis of the
    /// modes, `Delta` away from the data and no residual to speak of.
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
        let data: Vec<DenseMat> = (0..n)
            .map(|k| matrix_star(&levels, Complex::new(0.0, (2 * k + 1) as f64 * PI / beta)))
            .collect();
        let grid = linspace(-4.0, 4.0, 41);
        let bath = fit_matrix_matsubara(beta, &data, &grid).expect("fit");
        assert_eq!(bath.energies.len(), 3);
        for (found, &(eps, _)) in bath.energies.iter().zip(&poles) {
            assert!((found - eps).abs() < 1e-12, "{found} vs {eps}");
        }
        let exact: Vec<DenseMat> = levels.iter().map(|(_, weight)| weight.clone()).collect();
        assert!(
            matrix_lists_close(&bath.weights, &exact, 1e-9),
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
            assert!(matrix_lists_close(&[found], &[exact], 1e-9), "{z:?}");
        }
    }

    /// Weights without common eigenvectors are fitted on the diagonal of
    /// their channels alone: a positive semidefinite bath whose residual
    /// tells that the data are not reproduced.
    #[test]
    fn a_matrix_measure_without_common_eigenvectors_keeps_its_residual() {
        let (beta, n) = (10.0, 256);
        let first = DenseMat::from_real(2, 2, &[1.0, 0.0, 0.0, 0.0]);
        let second = DenseMat::from_real(2, 2, &[0.5, 0.3, 0.3, 0.5]);
        let levels = [(-1.0, first), (0.4, second)];
        let data: Vec<DenseMat> = (0..n)
            .map(|k| matrix_star(&levels, Complex::new(0.0, (2 * k + 1) as f64 * PI / beta)))
            .collect();
        let grid = linspace(-4.0, 4.0, 41);
        let bath = fit_matrix_matsubara(beta, &data, &grid).expect("fit");
        assert!(bath.residual > 1e-3, "{}", bath.residual);
        for weight in &bath.weights {
            let (eigenvalues, _) = eigh(weight).expect("eigh");
            assert!(eigenvalues[0] >= -1e-12, "{eigenvalues:?}");
        }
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
        let data: Vec<DenseMat> = (0..n)
            .map(|k| matrix_star(&levels, Complex::new(0.0, (2 * k + 1) as f64 * PI / beta)))
            .collect();
        let grid = linspace(-4.0, 4.0, 41);
        let bath = fit_matrix_matsubara(beta, &data, &grid).expect("fit");
        assert_eq!(bath.energies.len(), 3);
        for (found, &(eps, _)) in bath.energies.iter().zip(&poles) {
            assert!((found - eps).abs() < 1e-12, "{found} vs {eps}");
        }
        let exact: Vec<DenseMat> = levels.iter().map(|(_, weight)| weight.clone()).collect();
        assert!(
            matrix_lists_close(&bath.weights, &exact, 1e-9),
            "{:?} vs {exact:?}",
            bath.weights
        );
        assert!(bath.residual < 1e-9, "{}", bath.residual);
    }
}
