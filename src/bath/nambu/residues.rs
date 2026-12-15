//
// Project : RustED (风荷)
// File    : src/bath/nambu/residues.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the least squares residues of the levels of a Nambu star bath
//           at fixed energies, the residuals of the model and the
//           positive semidefinite form of the residues
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::dense::eigh;
use crate::greens::iomega;

use crate::bath::nambu::star::{MERGE, delta, hermitian_eigh};

/// The least squares solver of one real design shared by the data of
/// many entries: the eigendecomposition of the normal matrix of its
/// columns is taken once, the components along the eigenvalues below
/// `1e-12` times the largest one left out, so that two levels of one
/// energy stay harmless.
struct LeastSquares {
    /// The eigenvalues of the normal matrix, ascending.
    values: Vec<f64>,

    /// The columns of the design.
    columns: Vec<Vec<f64>>,

    /// The eigenvectors of the normal matrix.
    vectors: Matrix,
}

impl LeastSquares {
    /// # Errors
    /// Returns the errors of `eigh`.
    fn new(columns: Vec<Vec<f64>>) -> Result<LeastSquares, Error> {
        let width = columns.len();
        let mut gram = Matrix::zeros_shape(width, width);
        for i in 0..width {
            for j in 0..width {
                let entry: f64 = (0..columns[i].len())
                    .map(|n| columns[i][n] * columns[j][n])
                    .sum();
                gram.set(i, j, Complex::from(entry));
            }
        }
        let (values, vectors) = eigh(&gram)?;
        Ok(LeastSquares {
            values,
            columns,
            vectors,
        })
    }

    /// The coefficients of the columns that come closest to the `data`.
    fn solve(&self, data: &[f64]) -> Vec<f64> {
        let width = self.columns.len();
        let high = self
            .values
            .iter()
            .fold(0.0f64, |largest, value| largest.max(*value));
        let right: Vec<f64> = self
            .columns
            .iter()
            .map(|column| column.iter().zip(data).map(|(c, d)| c * d).sum())
            .collect();
        (0..width)
            .map(|i| {
                self.values
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| **value > 1e-12 * high)
                    // the component of the solution along the eigenvector `k`
                    .map(|(k, value)| {
                        let projection: f64 = (0..width)
                            .map(|j| self.vectors.get(j, k).re * right[j])
                            .sum();
                        self.vectors.get(i, k).re * projection / value
                    })
                    .sum()
            })
            .collect()
    }
}

/// The positive semidefinite square root of the Hermitian part of the
/// square matrix `a`: its eigenvectors kept with the eigenvalues clamped
/// at zero.
///
/// # Errors
/// Returns the errors of `eigh`.
fn root(a: &Matrix) -> Result<Matrix, Error> {
    let size = a.nrows();
    let (values, vectors) = hermitian_eigh(a)?;
    let mut out = Matrix::zeros_shape(size, size);
    for (k, &value) in values.iter().enumerate() {
        if value <= 0.0 {
            continue;
        }
        for i in 0..size {
            for j in 0..size {
                out.add_to(
                    i,
                    j,
                    vectors.get(i, k) * vectors.get(j, k).conj().scale(value.sqrt()),
                );
            }
        }
    }
    Ok(out)
}

/// The residues of the levels of the `energies` whose hybridization
/// function comes closest to the data in the least squares sense, the
/// model being linear in them: `X_k = [[P_k, Q_k], [Q_k^dag, H_k]]` with
/// `P_k` and `H_k` Hermitian. The columns `1 / (z - eps_k)` and
/// `1 / (z + eps_k)` are shared by every entry, their designs in real
/// arithmetic are solved once for all the entries of a kind: an entry
/// of the normal data with its conjugate partner gives `P_k` and `H_k`,
/// a pair of anomalous entries `Q_k` and its transpose, a diagonal entry
/// alone the same without the partner.
///
/// # Errors
/// Returns the errors of `eigh`.
pub(super) fn residues(
    energies: &[f64],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
) -> Result<Vec<Matrix>, Error> {
    let half = normal[0].nrows();
    let size = 2 * half;
    let count = normal.len();
    let poles = energies.len();
    let points: Vec<Complex> = (0..count)
        .map(|n| Complex::new(0.0, iomega(beta, n as i64)))
        .collect();
    let column = |sign: f64| -> Vec<Vec<Complex>> {
        energies
            .iter()
            .map(|eps| {
                points
                    .iter()
                    .map(|z| Complex::ONE / (*z + Complex::from(*eps).scale(sign)))
                    .collect()
            })
            .collect()
    };
    let (own, image) = (column(-1.0), column(1.0));
    // the design of two unknowns with their imaginary parts, one on the
    // pole and one on the opposite one: a row of the real and a row of
    // the imaginary part of the first equation and of the second, where
    // `swapped` exchanges the two unknowns (an anomalous pair) and not
    // conjugates both (an entry with its conjugate partner)
    let quad = |swapped: bool| -> Vec<Vec<f64>> {
        let mut columns: Vec<Vec<f64>> = vec![Vec::with_capacity(4 * count); 4 * poles];
        for n in 0..count {
            for k in 0..poles {
                let (a, b) = (own[k][n], image[k][n]);
                let (c, d) = if swapped { (b, a) } else { (a, b) };
                // in the second equation the imaginary part of an unknown
                // enters with the opposite sign when it is swapped, with
                // the other sign when it is conjugated
                let (third, fourth) = if swapped {
                    (-c.im, c.re)
                } else {
                    (c.im, -c.re)
                };
                let (d_third, d_fourth) = if swapped {
                    (-d.im, d.re)
                } else {
                    (d.im, -d.re)
                };
                columns[k].extend([a.re, a.im, c.re, c.im]);
                columns[poles + k].extend([-a.im, a.re, third, fourth]);
                columns[2 * poles + k].extend([b.re, b.im, d.re, d.im]);
                columns[3 * poles + k].extend([-b.im, b.re, d_third, d_fourth]);
            }
        }
        columns
    };
    let paired = LeastSquares::new(quad(false))?;
    let mixed = LeastSquares::new(quad(true))?;
    // the design of one unknown, real on the diagonal of a Hermitian
    // residue, with its imaginary part on the diagonal of the anomalous
    // block, on the pole and on the opposite one together
    let mut plain: Vec<Vec<f64>> = vec![Vec::with_capacity(2 * count); 2 * poles];
    let mut single: Vec<Vec<f64>> = vec![Vec::with_capacity(2 * count); 2 * poles];
    for n in 0..count {
        for k in 0..poles {
            let (a, b) = (own[k][n], image[k][n]);
            plain[k].extend([a.re, a.im]);
            plain[poles + k].extend([b.re, b.im]);
            let both = a + b;
            single[k].extend([both.re, both.im]);
            single[poles + k].extend([-both.im, both.re]);
        }
    }
    let (plain, single) = (LeastSquares::new(plain)?, LeastSquares::new(single)?);
    let mut out = vec![Matrix::zeros_shape(size, size); poles];
    for i in 0..half {
        for j in i + 1..half {
            let mut data = Vec::with_capacity(4 * count);
            for matrix in normal {
                let (p, h) = (matrix.get(i, j), matrix.get(j, i));
                data.extend([p.re, p.im, h.re, h.im]);
            }
            let solved = paired.solve(&data);
            for k in 0..poles {
                let p = Complex::new(solved[k], solved[poles + k]);
                let h = Complex::new(solved[2 * poles + k], solved[3 * poles + k]);
                // `P_k[i, j]` on the pole, `H_k[j, i]` on the opposite one
                out[k].set(i, j, p);
                out[k].set(j, i, p.conj());
                out[k].set(half + j, half + i, h);
                out[k].set(half + i, half + j, h.conj());
            }
        }
        // the diagonal of a Hermitian residue is real
        let mut data = Vec::with_capacity(2 * count);
        for matrix in normal {
            let z = matrix.get(i, i);
            data.extend([z.re, z.im]);
        }
        let solved = plain.solve(&data);
        for k in 0..poles {
            out[k].set(i, i, Complex::from(solved[k]));
            out[k].set(half + i, half + i, Complex::from(solved[poles + k]));
        }
    }
    for i in 0..half {
        for j in i + 1..half {
            let mut data = Vec::with_capacity(4 * count);
            for matrix in anomalous {
                let (q, other) = (matrix.get(i, j), matrix.get(j, i));
                data.extend([q.re, q.im, other.re, other.im]);
            }
            let solved = mixed.solve(&data);
            for k in 0..poles {
                // `Q_k[i, j]` on the pole, `Q_k[j, i]` on the opposite one
                let q = Complex::new(solved[k], solved[poles + k]);
                let other = Complex::new(solved[2 * poles + k], solved[3 * poles + k]);
                out[k].set(i, half + j, q);
                out[k].set(j, half + i, other);
                out[k].set(half + j, i, q.conj());
                out[k].set(half + i, j, other.conj());
            }
        }
        // `Q_k[i, i]` on the pole and on the opposite one
        let mut data = Vec::with_capacity(2 * count);
        for matrix in anomalous {
            let z = matrix.get(i, i);
            data.extend([z.re, z.im]);
        }
        let solved = single.solve(&data);
        for k in 0..poles {
            let q = Complex::new(solved[k], solved[poles + k]);
            out[k].set(i, half + i, q);
            out[k].set(half + i, i, q.conj());
        }
    }
    Ok(out)
}

/// The upper blocks of the model minus the data on the Matsubara axis,
/// relative to the largest entry `scale` of the data: the real and the
/// imaginary part of the normal and of the anomalous hybridization of
/// every point. The blocks of the holes are the model's own: they follow
/// from the levels, the data do not hold them.
pub(super) fn residuals(
    levels: &[(f64, Matrix)],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
) -> Vec<f64> {
    let half = normal[0].nrows();
    let size = 2 * half;
    let mut out = Vec::with_capacity(4 * normal.len() * half * size);
    for (n, (d, s)) in normal.iter().zip(anomalous).enumerate() {
        let found = delta(levels, size, Complex::new(0.0, iomega(beta, n as i64)));
        for i in 0..half {
            for j in 0..size {
                let wanted = if j < half {
                    d.get(i, j)
                } else {
                    s.get(i, j - half)
                };
                let z = (found.get(i, j) - wanted).scale(1.0 / scale);
                out.push(z.re);
                out.push(z.im);
            }
        }
    }
    out
}

/// The largest deviation of the normal and of the anomalous
/// hybridization of the `levels` from the data on the Matsubara axis.
pub(super) fn deviation(
    levels: &[(f64, Matrix)],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
) -> f64 {
    let half = normal[0].nrows();
    normal
        .iter()
        .zip(anomalous)
        .enumerate()
        .map(|(n, (d, s))| {
            let found = delta(levels, 2 * half, Complex::new(0.0, iomega(beta, n as i64)));
            let mut high = 0.0f64;
            for i in 0..half {
                for j in 0..2 * half {
                    let wanted = if j < half {
                        d.get(i, j)
                    } else {
                        s.get(i, j - half)
                    };
                    high = high.max((found.get(i, j) - wanted).abs());
                }
            }
            high
        })
        .fold(0.0f64, f64::max)
}

/// The levels ascending, the levels of one energy merged by the sum of
/// their residues.
pub(super) fn merge(mut levels: Vec<(f64, Matrix)>) -> Vec<(f64, Matrix)> {
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, Matrix)> = Vec::with_capacity(levels.len());
    for (eps, residue) in levels {
        match out.last_mut() {
            Some((last, sum)) if eps - *last <= MERGE * (1.0 + eps.abs()) => {
                let size = sum.nrows();
                for i in 0..size {
                    for j in 0..size {
                        sum.add_to(i, j, residue.get(i, j));
                    }
                }
            }
            _ => out.push((eps, residue)),
        }
    }
    out
}

/// The residue with its eigenvalues below zero set to zero, by their
/// square root.
///
/// # Errors
/// Returns the errors of `eigh`.
pub(super) fn projected(residue: &Matrix) -> Result<Matrix, Error> {
    let factor = root(residue)?;
    Ok(factor.matmul(&factor.adjoint()))
}

/// The free real entries of the Hermitian `matrix`: its real diagonal
/// and the real and the imaginary part of its strict upper triangle.
pub(super) fn flatten(matrix: &Matrix) -> Vec<f64> {
    let order = matrix.nrows();
    let mut out = Vec::with_capacity(order * order);
    for i in 0..order {
        for j in i..order {
            let z = matrix.get(i, j);
            out.push(z.re);
            if i != j {
                out.push(z.im);
            }
        }
    }
    out
}

/// The Hermitian matrix of the free real `entries`, those of `flatten`
/// for the `order`.
pub(super) fn unflatten(entries: &[f64], order: usize) -> Matrix {
    let mut out = Matrix::zeros_shape(order, order);
    let mut k = 0;
    for i in 0..order {
        for j in i..order {
            if i == j {
                out.set(i, j, Complex::from(entries[k]));
                k += 1;
            } else {
                let z = Complex::new(entries[k], entries[k + 1]);
                k += 2;
                out.set(i, j, z);
                out.set(j, i, z.conj());
            }
        }
    }
    out
}
