//
// Project : RustED (风荷)
// File    : src/bath/bath_nambu.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the star bath of a superconducting impurity in the Nambu
//           spinor: its hybridization function, its bath fermions and
//           its fit to the hybridization data on the Matsubara axis
//

use fir::complex::Complex;

use crate::bath::BathFitOpts;
use crate::dense::Matrix;
use crate::error::Error;

use crate::bath::bath_fit::step;
use crate::dense::eigh;
use crate::greens::iomega;

/// The relative tolerance within which a residue is Hermitian and
/// positive semidefinite.
const SYMMETRY: f64 = 1e-10;

/// The relative eigenvalue of a residue below which no bath fermion is
/// made.
const RANK_CUTOFF: f64 = 1e-14;

/// The relative distance of two energies below which two levels are
/// one.
pub(crate) const MERGE: f64 = 1e-12;

/// The accepted steps over which the objective of a fit is watched, and
/// the relative change below which the fit stalled: a valley too flat to
/// be worth following, that of a level whose weight vanishes.
const WINDOW: usize = 10;
const STALL: f64 = 0.3;

/// The energies over which a new level is tried, spread logarithmically
/// over the range of the grid.
const CANDIDATES: usize = 24;

/// The candidates at which the last level of a fit starts besides the
/// best one, spread over the candidates.
const LAST_STARTS: [usize; 3] = [3, 11, 19];

/// The residual of a fit as a function of its parameters.
type Model<'a> = &'a dyn Fn(&[f64]) -> Result<Vec<f64>, Error>;

/// The levels of a Nambu star bath, their energies ascending.
type Levels = Vec<(f64, Matrix)>;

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

/// The largest absolute entry of the matrix.
fn largest(matrix: &Matrix) -> f64 {
    matrix
        .raw()
        .iter()
        .fold(0.0f64, |high, z| high.max(z.abs()))
}

/// Whether every entry of the matrix is finite.
fn finite(matrix: &Matrix) -> bool {
    matrix
        .raw()
        .iter()
        .all(|z| z.re.is_finite() && z.im.is_finite())
}

/// The eigenvalues and the eigenvectors of the Hermitian part of the
/// square matrix `a`.
///
/// # Errors
/// Returns the errors of `eigh`.
fn hermitian_eigh(a: &Matrix) -> Result<(Vec<f64>, Matrix), Error> {
    let size = a.nrows();
    let mut part = a.clone();
    for i in 0..size {
        for j in 0..size {
            part.set(i, j, (a.get(i, j) + a.get(j, i).conj()).scale(0.5));
        }
    }
    eigh(&part)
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
        if !finite(residue) {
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
fn residues(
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
fn residuals(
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
fn deviation(levels: &[(f64, Matrix)], normal: &[Matrix], anomalous: &[Matrix], beta: f64) -> f64 {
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
fn merge(mut levels: Vec<(f64, Matrix)>) -> Vec<(f64, Matrix)> {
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

/// The objective of the least squares residues of the `energies`, the
/// data alone.
///
/// # Errors
/// Returns the errors of `eigh`.
fn objective(
    energies: &[f64],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
) -> Result<f64, Error> {
    let residues = residues(energies, normal, anomalous, beta)?;
    let levels: Vec<(f64, Matrix)> = energies.iter().copied().zip(residues).collect();
    Ok(residuals(&levels, normal, anomalous, beta, scale)
        .iter()
        .map(|value| value * value)
        .sum())
}

/// A new level added to the `energies`: it starts where it lowers the
/// objective most among the `CANDIDATES` energies over the `range`, then
/// all the energies are refined together. A level added to positive
/// weights starts with a positive one.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn add(
    energies: &mut Vec<f64>,
    range: (f64, f64),
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(), Error> {
    let eps = best(energies, range, normal, anomalous, beta, scale)?;
    place(energies, eps, normal, anomalous, beta, scale, opts)
}

/// The `k`-th of the `CANDIDATES` energies over the `range`.
fn candidate(range: (f64, f64), k: usize) -> f64 {
    range.0 * (range.1 / range.0).powf(k as f64 / (CANDIDATES - 1) as f64)
}

/// The energy of the candidate that lowers the objective most when a
/// level is added to the `energies` there.
///
/// # Errors
/// Returns the errors of `eigh`.
fn best(
    energies: &[f64],
    range: (f64, f64),
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
) -> Result<f64, Error> {
    let mut best: Option<(f64, f64)> = None;
    for k in 0..CANDIDATES {
        let eps = candidate(range, k);
        let mut trial = energies.to_vec();
        trial.push(eps);
        trial.sort_by(f64::total_cmp);
        let value = objective(&trial, normal, anomalous, beta, scale)?;
        if best.as_ref().is_none_or(|(low, _)| value < *low) {
            best = Some((value, eps));
        }
    }
    Ok(best.expect("a candidate").1)
}

/// The `energies` with a new level at the energy `eps`, all the energies
/// refined together.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn place(
    energies: &mut Vec<f64>,
    eps: f64,
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(), Error> {
    energies.push(eps);
    energies.sort_by(f64::total_cmp);
    *energies = refine(energies, normal, anomalous, beta, scale, opts)?.0;
    Ok(())
}

/// The residue with its eigenvalues below zero set to zero, by their
/// square root.
///
/// # Errors
/// Returns the errors of `eigh`.
fn projected(residue: &Matrix) -> Result<Matrix, Error> {
    let factor = root(residue)?;
    Ok(factor.matmul(&factor.adjoint()))
}

/// The free real entries of the Hermitian `matrix`: its real diagonal
/// and the real and the imaginary part of its strict upper triangle.
fn flatten(matrix: &Matrix) -> Vec<f64> {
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
fn unflatten(entries: &[f64], order: usize) -> Matrix {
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

/// The parameter vector the Levenberg-Marquardt method reaches from the
/// `start` along the `model`, whose Jacobian is taken by differences,
/// forward ones or central ones when `central`: the latter let a
/// direction that a projection inside the model cut off open again. The
/// run ends below the tolerance of `opts`, or stalls above it: the
/// objective lowered by a relative `STALL` at most over the last
/// `WINDOW` accepted steps, a valley too flat to be worth following,
/// that of a level whose weight vanishes. Returns the parameters, the
/// objective, whether the run ended, and the iterations.
///
/// # Errors
/// Returns the errors of the model and of `step`.
fn descend(
    model: Model<'_>,
    start: &[f64],
    central: bool,
    opts: &BathFitOpts,
) -> Result<(Vec<f64>, f64, bool, usize), Error> {
    let width = start.len();
    let mut y = start.to_vec();
    let mut r = model(&y)?;
    let mut cost = 0.5 * r.iter().map(|value| value * value).sum::<f64>();
    let (mut lambda, mut solved, mut stalled) = (1e-3, false, false);
    // the objective before the last accepted steps, the oldest first
    let mut before: Vec<f64> = Vec::with_capacity(WINDOW);
    let mut iterations = 0;
    while iterations < opts.max_steps {
        if (2.0 * cost / r.len() as f64).sqrt() < opts.tolerance {
            solved = true;
            break;
        }
        // the Jacobian by differences
        let mut jacobian = vec![0.0; r.len() * width];
        for i in 0..width {
            let move_by = 1e-7 * (1.0 + y[i].abs());
            y[i] += move_by;
            let plus = model(&y)?;
            y[i] -= move_by;
            if central {
                y[i] -= move_by;
                let minus = model(&y)?;
                y[i] += move_by;
                for (k, (a, b)) in plus.iter().zip(&minus).enumerate() {
                    jacobian[k * width + i] = (a - b) / (2.0 * move_by);
                }
            } else {
                for (k, (a, b)) in plus.iter().zip(&r).enumerate() {
                    jacobian[k * width + i] = (a - b) / move_by;
                }
            }
        }
        // the step, damped until it lowers the objective
        loop {
            let by = step(&jacobian, &r, lambda)?;
            let candidate: Vec<f64> = y.iter().zip(&by).map(|(a, b)| a + b).collect();
            let moved = model(&candidate)?;
            let value = 0.5 * moved.iter().map(|x| x * x).sum::<f64>();
            if value < cost {
                before.push(cost);
                if before.len() > WINDOW {
                    before.remove(0);
                }
                // the objective hardly moved over the window: a stall
                stalled = before.len() == WINDOW && before[0] - value <= STALL * before[0];
                y = candidate;
                r = moved;
                cost = value;
                lambda = (lambda / 3.0).max(1e-15);
                break;
            }
            lambda *= 10.0;
            if lambda >= 1e15 {
                stalled = true;
                break;
            }
        }
        iterations += 1;
        if stalled {
            solved = (2.0 * cost / r.len() as f64).sqrt() < opts.tolerance;
            break;
        }
    }
    Ok((y, cost, solved || stalled, iterations))
}

/// The energies the Levenberg-Marquardt method reaches from the `start`:
/// the residues are the least squares ones of the energies, and only the
/// energies move, as their logarithms, kept positive. Returns the
/// energies, whether the run ended, and the iterations.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn refine(
    start: &[f64],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(Vec<f64>, bool, usize), Error> {
    let model = |y: &[f64]| -> Result<Vec<f64>, Error> {
        let energies: Vec<f64> = y.iter().map(|value| value.exp()).collect();
        let residues = residues(&energies, normal, anomalous, beta)?;
        let levels: Vec<(f64, Matrix)> = energies.into_iter().zip(residues).collect();
        Ok(residuals(&levels, normal, anomalous, beta, scale))
    };
    let y: Vec<f64> = start.iter().map(|eps| eps.ln()).collect();
    let (y, _, ended, iterations) = descend(&model, &y, false, opts)?;
    let energies: Vec<f64> = y.iter().map(|value| value.exp()).collect();
    Ok((energies, ended, iterations))
}

/// The levels the Levenberg-Marquardt method reaches from the `start`
/// with the energies and the residues moving together, the residues
/// projected to be Hermitian positive semidefinite inside the model: the
/// objective is the deviation of a bath that could be used, never that
/// of a fit that needs a negative weight. The energies move as their
/// logarithms, the residues by their free entries, and the Jacobian is
/// taken by central differences. Returns the levels, whether the run
/// ended, and the iterations.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn constrain(
    start: &[(f64, Matrix)],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(Levels, bool, usize), Error> {
    let poles = start.len();
    let order = 2 * normal[0].nrows();
    // the logarithms of the energies, then the free entries of every
    // residue
    let levels = |y: &[f64]| -> Result<Vec<(f64, Matrix)>, Error> {
        (0..poles)
            .map(|k| {
                let entries = &y[poles + k * order * order..poles + (k + 1) * order * order];
                Ok((y[k].exp(), projected(&unflatten(entries, order))?))
            })
            .collect()
    };
    let model = |y: &[f64]| -> Result<Vec<f64>, Error> {
        Ok(residuals(&levels(y)?, normal, anomalous, beta, scale))
    };
    let mut y: Vec<f64> = start.iter().map(|(eps, _)| eps.ln()).collect();
    for (_, residue) in start {
        y.extend(flatten(residue));
    }
    let (y, _, ended, iterations) = descend(&model, &y, true, opts)?;
    Ok((levels(&y)?, ended, iterations))
}

/// The levels the fit reaches from the complete `energies`: they are
/// refined once more, and the fit stands when their least squares
/// residues are positive semidefinite; else the energies and the
/// residues move together under the constraint, from the fit projected
/// onto it. Returns the levels, whether the fit stands, whether the run
/// ended, and the iterations.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn settle(
    energies: &[f64],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(Levels, bool, bool, usize), Error> {
    let refined = refine(energies, normal, anomalous, beta, scale, opts)?;
    let residues = residues(&refined.0, normal, anomalous, beta)?;
    let lowest = residues
        .iter()
        .map(|residue| hermitian_eigh(residue).map(|(values, _)| values[0]))
        .collect::<Result<Vec<f64>, Error>>()?
        .into_iter()
        .fold(0.0f64, f64::min);
    let start: Levels = refined
        .0
        .iter()
        .copied()
        .zip(residues)
        .map(|(eps, residue)| Ok((eps, projected(&residue)?)))
        .collect::<Result<Levels, Error>>()?;
    if lowest >= -1e-9 * scale {
        return Ok((start, true, refined.1, refined.2));
    }
    let constrained = constrain(&start, normal, anomalous, beta, scale, opts)?;
    Ok((
        constrained.0,
        false,
        constrained.1,
        refined.2 + constrained.2,
    ))
}

/// The levels of the fit with its last level added to the `energies`,
/// all the others given: the level starts where it lowers the objective
/// most and again at the candidates of `LAST_STARTS`, every start
/// settled by `settle`; the bath that deviates least from the data is
/// kept, a fit that stands ends the tries at once. The objective of the
/// candidates is flat near the end of a fit, all of them lower it about
/// as much, and it does not tell which start leads to a fit that stands
/// or needs a negative weight and stays far from the data under the
/// constraint. Returns the levels, whether the run ended, and the
/// iterations.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn complete(
    energies: &[f64],
    range: (f64, f64),
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(Levels, bool, usize), Error> {
    let mut starts = vec![best(energies, range, normal, anomalous, beta, scale)?];
    starts.extend(LAST_STARTS.iter().map(|&k| candidate(range, k)));
    let mut kept: Option<(Levels, f64, usize)> = None;
    for (index, &eps) in starts.iter().enumerate() {
        if starts[..index].contains(&eps) {
            continue;
        }
        let mut trial = energies.to_vec();
        place(&mut trial, eps, normal, anomalous, beta, scale, opts)?;
        let (levels, stands, ended, iterations) =
            settle(&trial, normal, anomalous, beta, scale, opts)?;
        if !ended {
            return Ok((levels, false, iterations));
        }
        let found = deviation(&levels, normal, anomalous, beta);
        if kept.as_ref().is_none_or(|(_, high, _)| found < *high) {
            kept = Some((levels, found, iterations));
        }
        if stands {
            break;
        }
    }
    let (levels, _, iterations) = kept.expect("a start");
    Ok((levels, true, iterations))
}

/// The Nambu star bath with `poles` positive levels fitted to the normal
/// hybridization `normal` and the anomalous one `anomalous` on the
/// Matsubara axis: the squared Frobenius distance of the two upper
/// blocks of the model to the data on every Matsubara point, relative to
/// the largest entry of the data, is minimized without a weight and
/// without a constraint on the moments; the blocks of the holes of the
/// model follow from the levels. The model is linear in the residues: at
/// every energy the residues are the least squares ones, and only the
/// energies move, by the Levenberg-Marquardt method. The energies start
/// from the positive ones of the `grid` when it holds exactly `poles` of
/// them, a bath fitted before; else the levels are built one at a time,
/// a new one where it lowers the objective most, the others refined
/// with it after every addition, the last one also started at the
/// candidates of `LAST_STARTS`: of the fits reached the one that
/// deviates least from the data is returned, one that stands at once.
/// The least squares residues of a fit
/// that are not positive semidefinite, a fit that needs a negative
/// weight, give way to a run with the energies and the residues moving
/// together under the constraint. The run ends below the tolerance of
/// `opts`, or stalls at a local minimum above it, the bath then
/// returned with its deviation from the data; the residues are made
/// Hermitian positive semidefinite by their square root. Returns the
/// levels ascending, the levels of one energy merged, and the largest
/// deviation from the data.
///
/// # Errors
/// Returns `Error::InvalidInput` for data that cannot be fitted, for a
/// `grid` without a positive energy and for settings that are not
/// positive and finite, `Error::NotConverged` when the step bound of the
/// last run is reached above the tolerance while it still changes, and
/// the errors of `eigh`.
pub(crate) fn fit(
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    poles: usize,
    grid: &[f64],
    opts: &BathFitOpts,
) -> Result<(Vec<(f64, Matrix)>, f64), Error> {
    let Some(first) = normal.first() else {
        return Err(Error::InvalidInput(
            "Nambu star bath: hybridization data on at least one Matsubara point".to_owned(),
        ));
    };
    let orbitals = first.nrows();
    if orbitals == 0
        || first.ncols() != orbitals
        || anomalous.len() != normal.len()
        || normal.iter().chain(anomalous).any(|matrix| {
            matrix.nrows() != orbitals || matrix.ncols() != orbitals || !finite(matrix)
        })
    {
        return Err(Error::InvalidInput(format!(
            "Nambu star bath: one {orbitals} x {orbitals} finite normal and anomalous hybridization matrix per Matsubara index"
        )));
    }
    if !beta.is_finite() || beta <= 0.0 {
        return Err(Error::InvalidInput(
            "Nambu star bath: beta must be finite and positive".to_owned(),
        ));
    }
    if poles == 0 {
        return Err(Error::InvalidInput(
            "Nambu star bath: at least one level".to_owned(),
        ));
    }
    if !opts.tolerance.is_finite() || opts.tolerance <= 0.0 || opts.max_steps == 0 {
        return Err(Error::InvalidInput(
            "Nambu star bath: the tolerance must be finite and positive, the step bound not zero"
                .to_owned(),
        ));
    }
    let mut positive: Vec<f64> = grid
        .iter()
        .copied()
        .filter(|eps| eps.is_finite() && *eps > 0.0)
        .collect();
    if positive.is_empty() {
        return Err(Error::InvalidInput(
            "Nambu star bath: the grid has no positive energy".to_owned(),
        ));
    }
    positive.sort_by(f64::total_cmp);
    let scale = normal
        .iter()
        .chain(anomalous)
        .map(largest)
        .fold(0.0f64, f64::max);
    let scale = if scale > 0.0 { scale } else { 1.0 };
    // the start: the positive energies of the grid when it holds exactly
    // `poles` of them, a bath fitted before; else none, the levels are
    // built one at a time over the range of the grid, one energy alone
    // widened to the range below it
    let range = (positive[0], positive[positive.len() - 1]);
    let range = if range.0 < range.1 {
        range
    } else {
        (0.25 * range.0, range.0)
    };
    let mut energies: Vec<f64> = if positive.len() == poles {
        positive.clone()
    } else {
        Vec::new()
    };
    while energies.len() + 1 < poles {
        add(&mut energies, range, normal, anomalous, beta, scale, opts)?;
    }
    let (levels, ended, iterations) = if energies.len() == poles {
        // the grid holds all the levels of the start
        let found = settle(&energies, normal, anomalous, beta, scale, opts)?;
        (found.0, found.2, found.3)
    } else {
        complete(&energies, range, normal, anomalous, beta, scale, opts)?
    };
    let levels = merge(levels);
    let residual = deviation(&levels, normal, anomalous, beta);
    if !ended {
        return Err(Error::NotConverged {
            iterations,
            residual,
        });
    }
    check(&levels, orbitals)?;
    Ok((levels, residual))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::bath::uniform_grid;
    use crate::dmft::bethe_delta;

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

    /// The `rows`, `columns` block of a matrix in the Nambu spinor, `0`
    /// the particles and `1` the holes.
    fn block(matrix: &Matrix, rows: usize, columns: usize) -> Matrix {
        let half = matrix.nrows() / 2;
        let mut out = Matrix::zeros_shape(half, half);
        for i in 0..half {
            for j in 0..half {
                out.set(i, j, matrix.get(rows * half + i, columns * half + j));
            }
        }
        out
    }

    /// The hybridization data of the `levels` on `count` Matsubara
    /// points: the normal and the anomalous blocks, and the largest
    /// entry of the full function.
    fn data(levels: &[(f64, Matrix)], beta: f64, count: usize) -> (Vec<Matrix>, Vec<Matrix>, f64) {
        let full: Vec<Matrix> = (0..count as i64)
            .map(|n| delta(levels, 4, Complex::new(0.0, iomega(beta, n))))
            .collect();
        let normal: Vec<Matrix> = full.iter().map(|m| block(m, 0, 0)).collect();
        let anomalous: Vec<Matrix> = full.iter().map(|m| block(m, 0, 1)).collect();
        let high = full.iter().map(largest).fold(0.0f64, f64::max);
        (normal, anomalous, high)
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

    #[test]
    fn a_star_bath_is_fitted_back() {
        let t = vectors();
        let exact = vec![
            (0.7, residue(&[t[0].clone(), t[1].clone()])),
            (1.9, residue(&[t[2].clone(), t[3].clone()])),
        ];
        let (beta, count) = (12.0, 48);
        let (normal, anomalous, high) = data(&exact, beta, count);
        let (found, residual) = fit(
            &normal,
            &anomalous,
            beta,
            2,
            &[-3.0, 3.0],
            &BathFitOpts::default(),
        )
        .expect("the fit");
        assert!(residual < 1e-9 * high, "the residual {residual}");
        assert_eq!(found.len(), 2);
        // the upper blocks of the data fix the bath, its blocks of the
        // holes included, away from the data too
        let mut points: Vec<Complex> = (0..count as i64)
            .map(|n| Complex::new(0.0, iomega(beta, n)))
            .collect();
        points.extend(
            [60, 75, 99]
                .map(|n| Complex::new(0.0, iomega(beta, n)))
                .to_vec(),
        );
        points.extend([Complex::new(0.3, 0.2), Complex::new(-1.1, 0.05)]);
        for z in points {
            let (a, b) = (delta(&found, 4, z), delta(&exact, 4, z));
            for i in 0..4 {
                for j in 0..4 {
                    let missed = (a.get(i, j) - b.get(i, j)).abs();
                    assert!(missed < 1e-8 * high, "at {z:?}: {missed}");
                }
            }
        }
    }

    #[test]
    fn a_fit_that_reaches_its_step_bound_is_refused() {
        let t = vectors();
        let exact = vec![
            (0.7, residue(&[t[0].clone()])),
            (1.3, residue(&[t[1].clone()])),
            (2.4, residue(&[t[2].clone()])),
        ];
        let (beta, count) = (12.0, 48);
        let (normal, anomalous, high) = data(&exact, beta, count);
        // three levels in two steps: the bound is reached above the tolerance
        let opts = BathFitOpts {
            tolerance: 1e-14,
            max_steps: 2,
        };
        match fit(&normal, &anomalous, beta, 3, &[-3.0, 3.0], &opts) {
            Err(Error::NotConverged {
                iterations,
                residual,
            }) => {
                assert!(iterations >= 2, "the iterations {iterations}");
                assert!(residual > 0.0);
            }
            other => panic!("the fit is refused, got {other:?}"),
        }
        // one level for three: the fit stalls above the tolerance and is
        // returned with its deviation
        let (found, residual) = fit(
            &normal,
            &anomalous,
            beta,
            1,
            &[-3.0, 3.0],
            &BathFitOpts::default(),
        )
        .expect("the fit");
        assert_eq!(found.len(), 1);
        assert!(residual > 1e-6 * high, "the residual {residual}");
        // what cannot be fitted
        let opts = BathFitOpts::default();
        assert!(fit(&normal, &anomalous, beta, 0, &[-3.0, 3.0], &opts).is_err());
        assert!(fit(&normal, &anomalous, beta, 2, &[-3.0, -1.0], &opts).is_err());
        assert!(fit(&[], &[], beta, 2, &[-3.0, 3.0], &opts).is_err());
        assert!(fit(&normal, &anomalous[..1], beta, 2, &[-3.0, 3.0], &opts).is_err());
        assert!(
            fit(
                &normal,
                &anomalous,
                beta,
                2,
                &[-3.0, 3.0],
                &BathFitOpts {
                    tolerance: 0.0,
                    max_steps: 2
                }
            )
            .is_err()
        );
    }
    #[test]
    fn a_lattice_hybridization_is_fitted() {
        // the Weiss field of the Bethe lattice on 32 Matsubara points of
        // a spinless mode: four and six levels come close to it, data
        // that no Nambu star bath holds exactly
        let (beta, mu, hopping, count) = (20.0, 0.3, 1.0, 32);
        let normal: Vec<Matrix> = (0..count)
            .map(|n| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(
                    0,
                    0,
                    bethe_delta(Complex::new(0.0, iomega(beta, n as i64)), mu, hopping),
                );
                matrix
            })
            .collect();
        let anomalous = vec![Matrix::zeros_shape(1, 1); count];
        let grid = uniform_grid(-2.0, 2.0, 17).expect("the grid");
        let high = normal.iter().map(largest).fold(0.0f64, f64::max);
        for (poles, bound) in [(4, 1e-4), (6, 1e-5)] {
            let (levels, residual) = fit(
                &normal,
                &anomalous,
                beta,
                poles,
                &grid,
                &BathFitOpts::default(),
            )
            .expect("the fit");
            check(&levels, 1).expect("a bath");
            assert_eq!(levels.len(), poles);
            assert!(
                residual < bound * high,
                "{poles} levels: the residual {residual}"
            );
            // the residues are those of a normal bath, without an
            // anomalous coupling beyond the noise of a constrained run
            assert!(levels.iter().all(|(_, residue)| {
                residue.get(0, 1).abs() <= SYMMETRY * (1.0 + largest(residue))
                    && residue.get(1, 0).abs() <= SYMMETRY * (1.0 + largest(residue))
            }));
        }
    }

    /// The hybridization of the Bethe lattice on 32 Matsubara points of
    /// a spinless mode with the hopping `hopping`, every entry scaled by
    /// the `factor`: the normal one, the zero anomalous one and the
    /// largest entry of the data.
    fn lattice(beta: f64, mu: f64, hopping: f64, factor: f64) -> (Vec<Matrix>, Vec<Matrix>, f64) {
        let normal: Vec<Matrix> = (0..32)
            .map(|n| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(
                    0,
                    0,
                    bethe_delta(Complex::new(0.0, iomega(beta, n as i64)), mu, hopping)
                        .scale(factor),
                );
                matrix
            })
            .collect();
        let high = normal.iter().map(largest).fold(0.0f64, f64::max);
        (normal, vec![Matrix::zeros_shape(1, 1); 32], high)
    }

    /// The fit of six levels does not depend on the last bits of the
    /// data: the hopping, the data, `beta` or `mu` changed by one ulp
    /// give a bath as good as the one of the unchanged data. The last
    /// level used to start at one candidate, the one of the smallest
    /// least squares objective, flat enough for those bits to pick
    /// another one, and baths thousands of times further from the data
    /// came out of them.
    #[test]
    fn the_fit_does_not_depend_on_the_last_bits_of_the_data() {
        let (beta, mu, hopping) = (20.0, 0.3, 1.0);
        let grid = uniform_grid(-2.0, 2.0, 17).expect("the grid");
        let (normal, anomalous, _) = lattice(beta, mu, hopping, 1.0);
        let (_, plain) =
            fit(&normal, &anomalous, beta, 6, &grid, &BathFitOpts::default()).expect("the fit");
        let changed = [
            ("the hopping", hopping + f64::EPSILON, 1.0, beta, mu),
            ("the data", hopping, 1.0 + f64::EPSILON, beta, mu),
            ("beta", hopping, 1.0, beta + beta * f64::EPSILON, mu),
            ("mu", hopping, 1.0, beta, mu + mu * f64::EPSILON),
        ];
        for (what, hopping, factor, beta, mu) in changed {
            let (normal, anomalous, high) = lattice(beta, mu, hopping, factor);
            let (_, residual) =
                fit(&normal, &anomalous, beta, 6, &grid, &BathFitOpts::default()).expect("the fit");
            assert!(residual < 1e-5 * high, "{what}: the residual {residual}");
            assert!(
                residual < 4.0 * plain,
                "{what}: the residual {residual} against {plain}"
            );
        }
    }
}
