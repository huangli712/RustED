//
// Project : RustED (风荷)
// File    : src/bath/matrix.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the star bath of an impurity model with off-diagonal elements:
//           the levels and their matrix weights
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;
use crate::error::Error;

use crate::dense::eigh;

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
    /// What is wrong with the bath when its parts do not belong together.
    fn problem(&self) -> Result<(), String> {
        if self.energies.is_empty() {
            return Err("MatrixStarBath: a bath without a level".to_owned());
        }
        if self.weights.len() != self.energies.len() {
            return Err(format!(
                "MatrixStarBath: {} weights for {} levels",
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
                "MatrixStarBath: the weights are square matrices of the order {order}"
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
            return Err(
                "MatrixStarBath: an element is not finite or the residual is negative".to_owned(),
            );
        }
        for (before, after) in self.energies.windows(2).map(|pair| (pair[0], pair[1])) {
            if before >= after {
                return Err("MatrixStarBath: the energies are ascending and distinct".to_owned());
            }
        }
        for weight in &self.weights {
            if weight.as_slice().iter().any(|z| !z.is_finite()) {
                return Err("MatrixStarBath: an element of a weight is not finite".to_owned());
            }
            for a in 0..order {
                for b in 0..order {
                    if (weight.get(a, b) - weight.get(b, a).conj()).abs() > 1e-12 * (1.0 + largest)
                    {
                        return Err("MatrixStarBath: a weight is not Hermitian".to_owned());
                    }
                }
            }
            let (eigenvalues, _) =
                eigh(&weight.hermitian_part()).map_err(|error| error.to_string())?;
            if eigenvalues[0] < -1e-12 * (1.0 + largest) {
                return Err("MatrixStarBath: a weight is not positive semidefinite".to_owned());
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
                    (weight.get(a, b) - weight.get(b, a).conj()).abs() > 1e-12 * (1.0 + largest)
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
                    .filter(|&a| eigenvalues[a] > 1e-13 * largest)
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
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use crate::dense::MatrixExt;

    use crate::testing::{matrices_agree, matrix_star, rotated};

    /// `MatrixStarBath::from_star` is the star bath of the levels: the same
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
        given.push((7.0, DenseMat::zeros(2)));
        given.push((-1.0, DenseMat::from_real(2, 2, &[0.0, 0.0, 0.0, 0.125])));
        let bath = MatrixStarBath::from_star(&given).expect("bath");
        assert_eq!(bath.energies, vec![-1.0, 0.4, 2.0]);
        assert_eq!(bath.residual, 0.0);
        let mut merged = levels[0].1.clone();
        merged.set(1, 1, merged.get(1, 1) + Complex::from(0.125));
        let exact = [merged, levels[1].1.clone(), levels[2].1.clone()];
        assert!(matrices_agree(&bath.weights, &exact, 1e-15));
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
            assert!(matrices_agree(&[found], &[exact], 1e-14), "{z:?}");
        }
        let couplings = bath.couplings().expect("couplings");
        assert_eq!(
            couplings.iter().map(|b| b.ncols()).collect::<Vec<_>>(),
            vec![2, 2, 2]
        );
        for (b, weight) in couplings.iter().zip(&exact) {
            let product = b.matmul(&b.adjoint());
            assert!(matrices_agree(
                &[product],
                std::slice::from_ref(weight),
                1e-14
            ));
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
}
