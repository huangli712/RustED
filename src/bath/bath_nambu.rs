//
// Project : RustED (风荷)
// File    : src/bath/bath_nambu.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the star bath of a superconducting impurity in the Nambu
//           spinor: its hybridization function and its bath fermions
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::eigh;

/// The relative tolerance within which a residue is Hermitian and
/// positive semidefinite.
pub(super) const SYMMETRY: f64 = 1e-10;

/// The relative eigenvalue of a residue below which no bath fermion is
/// made.
const RANK_CUTOFF: f64 = 1e-14;

/// The relative distance of two energies below which two levels are
/// one.
pub(crate) const MERGE: f64 = 1e-12;

/// The largest absolute entry of the matrix.
pub(super) fn largest(matrix: &Matrix) -> f64 {
    matrix
        .raw()
        .iter()
        .fold(0.0f64, |high, z| high.max(z.abs()))
}

/// The eigenvalues and the eigenvectors of the Hermitian part of the
/// square matrix `a`.
///
/// # Errors
/// Returns the errors of `eigh`.
pub(super) fn hermitian_eigh(a: &Matrix) -> Result<(Vec<f64>, Matrix), Error> {
    eigh(&a.hermitian_part())
}

/// Whether the `levels` are a Nambu star bath of the spinor of `order`
/// impurity modes: the energies finite, not negative and ascending, the
/// residues square of twice the order, finite, Hermitian and positive
/// semidefinite.
///
/// # Errors
/// Returns `Error::InvalidInput` for a level that is not one, and the
/// errors of `eigh`.
pub(crate) fn check(levels: &[(f64, Matrix)], order: usize) -> Result<(), Error> {
    let size = 2 * order;
    for (k, (eps, residue)) in levels.iter().enumerate() {
        let refuse =
            |what: String| Error::InvalidInput(format!("Nambu star bath: the level {k} {what}"));
        if !eps.is_finite() || *eps < 0.0 {
            return Err(refuse(
                "has an energy that is not finite and not negative".to_owned(),
            ));
        }
        if k > 0 && eps - levels[k - 1].0 <= MERGE * (1.0 + eps.abs()) {
            return Err(refuse("does not follow the level before it".to_owned()));
        }
        if residue.nrows() != size || residue.ncols() != size {
            return Err(refuse(format!("has a residue that is not {size} x {size}")));
        }
        if !residue.is_finite() {
            return Err(refuse("has a residue that is not finite".to_owned()));
        }
        let high = largest(residue);
        let hermitian = (0..size).all(|i| {
            (0..size).all(|j| {
                (residue.get(i, j) - residue.get(j, i).conj()).abs() <= SYMMETRY * (1.0 + high)
            })
        });
        if !hermitian {
            return Err(refuse("has a residue that is not Hermitian".to_owned()));
        }
        let (values, _) = hermitian_eigh(residue)?;
        if values.iter().any(|&value| value < -SYMMETRY * (1.0 + high)) {
            return Err(refuse(
                "has a residue that is not positive semidefinite".to_owned(),
            ));
        }
    }
    Ok(())
}

/// The hybridization function of the Nambu star bath `levels` at `z`, a
/// matrix of the `size` twice the number of impurity modes:
/// `Delta_N(z) = sum_k R_k / (z - eps_k) + tau_x R_k^T tau_x / (z + eps_k)`.
pub(crate) fn delta(levels: &[(f64, Matrix)], size: usize, z: Complex) -> Matrix {
    let mut out = Matrix::zeros_shape(size, size);
    for (eps, residue) in levels {
        let (own, image) = (z - Complex::from(*eps), z + Complex::from(*eps));
        for i in 0..size {
            for j in 0..size {
                // `tau_x R^T tau_x` swaps the particles and the holes and
                // transposes
                let mirrored = residue.get((j + size / 2) % size, (i + size / 2) % size);
                out.set(
                    i,
                    j,
                    out.get(i, j) + residue.get(i, j) / own + mirrored / image,
                );
            }
        }
    }
    out
}

/// The coupling vectors of the residue, one bath fermion each: the
/// eigenvectors of the eigenvalues above `RANK_CUTOFF` of the largest
/// one, scaled by the square root of the eigenvalue, so that the residue
/// is their `sum t t^dag`.
///
/// # Errors
/// Returns the errors of `eigh`.
pub(crate) fn couplings(residue: &Matrix) -> Result<Vec<Vec<Complex>>, Error> {
    let size = residue.nrows();
    let (values, vectors) = hermitian_eigh(residue)?;
    let high = values
        .iter()
        .fold(0.0f64, |largest, value| largest.max(*value));
    Ok((0..size)
        .filter(|&k| values[k] > RANK_CUTOFF * high)
        .map(|k| {
            (0..size)
                .map(|i| vectors.get(i, k).scale(values[k].sqrt()))
                .collect()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `sum t t^dag` over the coupling vectors.
    fn residue(couplings: &[Vec<Complex>]) -> Matrix {
        let size = couplings[0].len();
        let mut out = Matrix::zeros_shape(size, size);
        for t in couplings {
            for i in 0..size {
                for j in 0..size {
                    out.add_to(i, j, t[i] * t[j].conj());
                }
            }
        }
        out
    }

    /// Four coupling vectors with phases, of the spinor
    /// `(c_up, c_down, c_up^dag, c_down^dag)` of one orbital.
    fn vectors() -> Vec<Vec<Complex>> {
        vec![
            vec![
                Complex::new(0.7, -0.2),
                Complex::new(0.1, 0.5),
                Complex::new(-0.3, 0.4),
                Complex::new(0.6, 0.9),
            ],
            vec![
                Complex::new(-0.4, 0.1),
                Complex::new(0.2, -0.6),
                Complex::new(0.5, 0.3),
                Complex::new(0.1, -0.7),
            ],
            vec![
                Complex::new(0.3, 0.8),
                Complex::new(-0.6, -0.2),
                Complex::new(0.2, 0.1),
                Complex::new(-0.8, 0.4),
            ],
            vec![
                Complex::new(0.9, -0.5),
                Complex::new(0.4, 0.7),
                Complex::new(-0.1, -0.3),
                Complex::new(0.3, 0.6),
            ],
        ]
    }

    #[test]
    fn the_hybridization_is_that_of_the_bath_fermions() {
        let t = &vectors()[0];
        let eps = 0.8;
        let levels = vec![(eps, residue(std::slice::from_ref(t)))];
        for z in [
            Complex::new(0.0, 1.3),
            Complex::new(0.4, 2.0),
            Complex::new(-0.9, -3.7),
        ] {
            let found = delta(&levels, 4, z);
            for i in 0..4 {
                for j in 0..4 {
                    // `t t^dag / (z - eps)` and the image
                    // `tau_x t* t^T tau_x / (z + eps)`
                    let expected = t[i] * t[j].conj() / (z - Complex::from(eps))
                        + t[(i + 2) % 4].conj() * t[(j + 2) % 4] / (z + Complex::from(eps));
                    assert!((found.get(i, j) - expected).abs() < 1e-13);
                }
            }
        }
        // two levels add up
        let two = vec![
            (0.8, residue(std::slice::from_ref(t))),
            (2.1, residue(&[vectors()[1].clone()])),
        ];
        for i in 0..4 {
            for j in 0..4 {
                let sum = delta(&two[..1], 4, z0()).get(i, j) + delta(&two[1..], 4, z0()).get(i, j);
                assert!((delta(&two, 4, z0()).get(i, j) - sum).abs() < 1e-14);
            }
        }
    }

    /// A point off the Matsubara axis.
    fn z0() -> Complex {
        Complex::new(0.37, -1.21)
    }

    #[test]
    fn levels_that_are_not_a_bath_are_refused() {
        let one = residue(&[vec![
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::ZERO,
        ]]);
        assert!(check(&[], 2).is_ok());
        assert!(check(&[(0.5, one.clone()), (1.5, one.clone())], 2).is_ok());
        let refused = |levels: &[(f64, Matrix)]| assert!(check(levels, 2).is_err());
        refused(&[(1.5, one.clone()), (0.5, one.clone())]);
        refused(&[(0.5, one.clone()), (0.5, one.clone())]);
        refused(&[(-0.5, one.clone())]);
        refused(&[(f64::NAN, one.clone())]);
        refused(&[(0.5, Matrix::identity(3))]);
        refused(&[(
            0.5,
            Matrix::from_vec(4, 4, vec![Complex::new(f64::NAN, 0.0); 16]),
        )]);
        let mut skew = Matrix::zeros_shape(4, 4);
        skew.set(0, 1, Complex::new(0.0, 0.3));
        refused(&[(0.5, skew)]);
        refused(&[(0.5, one.scale(Complex::from(-1.0)))]);
        assert!(check(&[(0.5, one)], 1).is_err());
    }

    #[test]
    fn the_couplings_sum_to_the_residue() {
        let t = vectors();
        let full = residue(&[t[0].clone(), t[1].clone()]);
        let found = couplings(&full).expect("the couplings");
        assert_eq!(found.len(), 2);
        let sum = residue(&found);
        for i in 0..4 {
            for j in 0..4 {
                assert!((sum.get(i, j) - full.get(i, j)).abs() < 1e-13);
            }
        }
        // a component below the cutoff gives no fermion, nor does a
        // residue without weight
        let mut small = full.clone();
        small.add_to(2, 3, Complex::new(1e-17, 0.0));
        assert_eq!(couplings(&small).expect("the couplings").len(), 2);
        assert!(
            couplings(&Matrix::zeros_shape(4, 4))
                .expect("the couplings")
                .is_empty()
        );
    }
}
