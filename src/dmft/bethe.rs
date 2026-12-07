//
// Project : RustED (风荷)
// File    : src/dmft/bethe.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical mean-field loop on the Bethe lattice
//

use serde::{Deserialize, Serialize};

use crate::complex::Complex;
use crate::dmft::{BathMethod, ImpurityInput, ImpurityOutput, ImpuritySolver};
use crate::error::Error;
use crate::linalg::Matrix;

use crate::linalg::eigh;

use crate::dmft::solver::hybridization;

/// A list of matrices as nested arrays of their real and imaginary
/// parts, for serialization; a list deserialized holds the arrays of
/// matrices of one shape, the two parts entry by entry. The floats come
/// back within the rounding of the JSON parser: `serde_json` parses
/// them exactly with its `float_roundtrip` feature.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "MatricesData")]
pub struct Matrices {
    /// `real[n][a][b]`: the real part of the matrix of the Matsubara
    /// index `n`.
    pub real: Vec<Vec<Vec<f64>>>,

    /// `imag[n][a][b]`: the imaginary part.
    pub imag: Vec<Vec<Vec<f64>>>,
}

impl Matrices {
    /// The arrays of the `matrices`, one matrix per Matsubara index.
    pub fn new(matrices: &[Matrix]) -> Matrices {
        let part = |imag: bool| -> Vec<Vec<Vec<f64>>> {
            matrices
                .iter()
                .map(|matrix| {
                    (0..matrix.nrows())
                        .map(|a| {
                            (0..matrix.ncols())
                                .map(|b| {
                                    let entry = matrix.get(a, b);
                                    if imag { entry.im } else { entry.re }
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect()
        };
        Matrices {
            real: part(false),
            imag: part(true),
        }
    }

    /// Whether the arrays are those of the `matrices`, entry by entry
    /// up to `tolerance`.
    pub fn agrees(&self, matrices: &[Matrix], tolerance: f64) -> bool {
        let other = Matrices::new(matrices);
        let same = |a: &[Vec<Vec<f64>>], b: &[Vec<Vec<f64>>]| -> bool {
            let flat = |arrays: &[Vec<Vec<f64>>]| -> Vec<f64> {
                arrays
                    .iter()
                    .flat_map(|matrix| matrix.iter().flat_map(|row| row.iter().copied()))
                    .collect()
            };
            let (a, b) = (flat(a), flat(b));
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance)
        };
        same(&self.real, &other.real) && same(&self.imag, &other.imag)
    }

    /// Whether the list has as many matrices as `other`, each of the
    /// same shape.
    fn shares_shape(&self, other: &Matrices) -> bool {
        let same = |a: &[Vec<Vec<f64>>], b: &[Vec<Vec<f64>>]| {
            a.len() == b.len()
                && a.iter().zip(b).all(|(a, b)| {
                    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len())
                })
        };
        same(&self.real, &other.real) && same(&self.imag, &other.imag)
    }

    /// The matrices of the arrays, one per Matsubara index.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the arrays are not those of a
    /// list of matrices: a different number of matrices in the two
    /// parts, an imaginary matrix without the shape of its real one,
    /// rows of different lengths in a matrix or an element that is not
    /// finite.
    pub fn matrices(&self) -> Result<Vec<Matrix>, Error> {
        problem(&self.real, &self.imag).map_err(Error::InvalidInput)?;
        Ok((0..self.real.len())
            .map(|n| {
                let rows = self.real[n].len();
                let cols = self.real[n].first().map_or(0, |row| row.len());
                let data = (0..rows)
                    .flat_map(|a| {
                        (0..cols).map(move |b| Complex::new(self.real[n][a][b], self.imag[n][a][b]))
                    })
                    .collect();
                Matrix::from_vec(rows, cols, data)
            })
            .collect())
    }
}

/// `Matrices` as deserialized, before its arrays are checked.
#[derive(Deserialize)]
struct MatricesData {
    /// Real parts.
    real: Vec<Vec<Vec<f64>>>,

    /// Imaginary parts.
    imag: Vec<Vec<Vec<f64>>>,
}

impl TryFrom<MatricesData> for Matrices {
    type Error = String;

    fn try_from(raw: MatricesData) -> Result<Matrices, String> {
        problem(&raw.real, &raw.imag)?;
        Ok(Matrices {
            real: raw.real,
            imag: raw.imag,
        })
    }
}

/// What is wrong with the two `parts` of a list of matrices when they
/// are not those of matrices of one shape with finite elements.
fn problem(real: &[Vec<Vec<f64>>], imag: &[Vec<Vec<f64>>]) -> Result<(), String> {
    let width = |matrix: &[Vec<f64>]| matrix.first().map_or(0, |row| row.len());
    if real.len() != imag.len() {
        return Err(format!(
            "Matrices: {} matrices in the real part and {} in the imaginary one",
            real.len(),
            imag.len()
        ));
    }
    for (real, imag) in real.iter().zip(imag) {
        if real.len() != imag.len() || width(real) != width(imag) {
            return Err(
                "Matrices: an imaginary matrix without the shape of its real one".to_owned(),
            );
        }
        if real.iter().chain(imag).any(|row| row.len() != width(real)) {
            return Err("Matrices: a matrix whose rows differ in length".to_owned());
        }
    }
    if real
        .iter()
        .chain(imag)
        .flatten()
        .flatten()
        .any(|x| !x.is_finite())
    {
        return Err("Matrices: an element is not finite".to_owned());
    }
    Ok(())
}

/// One iteration of the loop; one deserialized holds its four lists of
/// matrices of one shape, an occupation for every row of their
/// matrices, and a finite residual and bath discretization error.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "DmftStepData")]
pub struct DmftStep {
    /// The Weiss field `Delta(i omega_n)` the impurity was solved
    /// with.
    pub delta: Matrices,

    /// The Green's function `G(i omega_n)` of the impurity.
    pub g: Matrices,

    /// The self-energy `Sigma(i omega_n)`.
    pub sigma: Matrices,

    /// The occupations of the impurity modes.
    pub occupations: Vec<f64>,

    /// The Weiss field of the Bethe lattice for the next iteration,
    /// `t^2 G`.
    pub weiss: Matrices,

    /// The relative change of the Weiss field,
    /// `max |t^2 G - Delta| / (1 + |Delta|)`.
    pub residual: f64,

    /// The largest residual of the bath discretizations of the
    /// iteration.
    pub bath: f64,
}

impl DmftStep {
    /// What is wrong with the step when its parts do not belong to one
    /// iteration.
    fn problem(&self) -> Result<(), String> {
        if [&self.g, &self.sigma, &self.weiss]
            .iter()
            .any(|other| !self.delta.shares_shape(other))
        {
            return Err(
                "DmftStep: the Green's function, the self-energy or the new Weiss field without the shape of the Weiss field of the step"
                    .to_owned(),
            );
        }
        let order = self.delta.real.first().map_or(0, |matrix| matrix.len());
        if self.occupations.len() != order {
            return Err(format!(
                "DmftStep: {} occupations for matrices of the order {order}",
                self.occupations.len()
            ));
        }
        if self.occupations.iter().any(|n| !n.is_finite()) {
            return Err("DmftStep: an occupation is not finite".to_owned());
        }
        for (name, value) in [("residual", self.residual), ("bath", self.bath)] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("DmftStep: {name} must be finite and non-negative"));
            }
        }
        Ok(())
    }
}

/// `DmftStep` as deserialized, before its parts are checked against each
/// other.
#[derive(Deserialize)]
struct DmftStepData {
    /// The Weiss field of the step.
    delta: Matrices,

    /// The Green's function.
    g: Matrices,

    /// The self-energy.
    sigma: Matrices,

    /// The occupations.
    occupations: Vec<f64>,

    /// The new Weiss field.
    weiss: Matrices,

    /// The relative change of the Weiss field.
    residual: f64,

    /// The largest residual of the bath discretizations.
    bath: f64,
}

impl TryFrom<DmftStepData> for DmftStep {
    type Error = String;

    fn try_from(raw: DmftStepData) -> Result<DmftStep, String> {
        let step = DmftStep {
            delta: raw.delta,
            g: raw.g,
            sigma: raw.sigma,
            occupations: raw.occupations,
            weiss: raw.weiss,
            residual: raw.residual,
            bath: raw.bath,
        };
        step.problem()?;
        Ok(step)
    }
}

/// The history of a loop; one deserialized is not converged without a
/// step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "DmftHistoryData")]
pub struct DmftHistory {
    /// The iterations, in order.
    pub steps: Vec<DmftStep>,

    /// Whether the loop ended within the tolerance.
    pub converged: bool,
}

/// `DmftHistory` as deserialized, before its end is checked.
#[derive(Deserialize)]
struct DmftHistoryData {
    /// The iterations.
    steps: Vec<DmftStep>,

    /// Whether the loop ended within the tolerance.
    converged: bool,
}

impl TryFrom<DmftHistoryData> for DmftHistory {
    type Error = String;

    fn try_from(raw: DmftHistoryData) -> Result<DmftHistory, String> {
        if raw.converged && raw.steps.is_empty() {
            return Err("DmftHistory: converged without a step".to_owned());
        }
        Ok(DmftHistory {
            steps: raw.steps,
            converged: raw.converged,
        })
    }
}

/// The settings of the loop.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DmftOpts {
    /// Maximal number of iterations.
    pub max_iter: usize,

    /// The loop ends once the relative change of the Weiss field per
    /// iteration is below this value.
    pub tolerance: f64,

    /// Weight of the new Weiss field `t^2 G` in the update, the old
    /// one keeping `1 - mixing`.
    pub mixing: f64,

    /// The number of earlier iterations the Broyden mixing remembers:
    /// `0` mixes linearly.
    pub memory: usize,
}

impl DmftOpts {
    /// The default settings: `200` iterations, the tolerance `1e-10`,
    /// no mixing.
    pub fn new() -> DmftOpts {
        DmftOpts {
            max_iter: 200,
            tolerance: 1e-10,
            mixing: 1.0,
            memory: 0,
        }
    }
}

impl Default for DmftOpts {
    /// The default settings.
    fn default() -> DmftOpts {
        DmftOpts::new()
    }
}

/// The principal square root.
fn sqrt(z: Complex) -> Complex {
    let (modulus, half) = (z.abs().sqrt(), z.arg() / 2.0);
    Complex::new(modulus * half.cos(), modulus * half.sin())
}

/// The Green's function of the Bethe lattice of the half bandwidth
/// `2 t` without interaction: the solution of
/// `G^{-1} = z + mu - t^2 G` that decays as `1 / z`.
pub fn bethe_g(z: Complex, mu: f64, t: f64) -> Complex {
    let w = z + Complex::from(mu);
    if t == 0.0 {
        return Complex::ONE / w;
    }
    let root = sqrt(w * w - Complex::from(4.0 * t * t));
    // `Delta = t^2 G` solves `Delta^2 - w Delta + t^2 = 0`: the two
    // roots `(w -+ root) / 2` multiply to `t^2`, the physical one has
    // the smaller modulus, and `G = 1 / Delta` is the inverse of the
    // larger one without the cancellation of the difference
    let (small, large) = ((w - root).scale(0.5), (w + root).scale(0.5));
    if small.abs() <= large.abs() {
        Complex::ONE / large
    } else {
        Complex::ONE / small
    }
}

/// The Weiss field of the Bethe lattice without interaction, `t^2 G`,
/// the solution of `Delta = z + mu - G^{-1}` that decays as `1 / z`.
pub fn bethe_delta(z: Complex, mu: f64, t: f64) -> Complex {
    bethe_g(z, mu, t).scale(t * t)
}

/// The dynamical mean-field loop on the Bethe lattice of the hopping
/// `t`: the impurity is solved with the Weiss field `delta_iw` of the
/// `input`, the Weiss field is updated to `t^2 G` and so on until it
/// stops changing within the tolerance of `opts` or `opts.max_iter`
/// iterations passed. Every iteration is recorded. A bath given
/// directly (`BathMethod::Star`) cannot follow the Weiss field: the
/// loop stops after one step, whose residual is the distance between
/// `t^2 G` and the hybridization function of that bath.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `t` that is not finite and
/// non-zero, for settings that are not positive, for a Weiss field
/// that has no Matsubara index, is not square on the impurity modes or
/// carries an imaginary-time part the loop cannot update, and for a
/// solver answer of the wrong shape or with a non-finite element, and
/// the errors of the solver.
pub fn bethe_dmft(
    input: &ImpurityInput,
    t: f64,
    solver: &dyn ImpuritySolver,
    opts: &DmftOpts,
) -> Result<DmftHistory, Error> {
    let valid = |value: f64| value.is_finite() && value > 0.0;
    if !valid(t) {
        return Err(Error::InvalidInput(
            "bethe_dmft: t must be finite and positive".to_owned(),
        ));
    }
    if opts.max_iter == 0 || !valid(opts.tolerance) || !valid(opts.mixing) || opts.mixing > 1.0 {
        return Err(Error::InvalidInput(
            "bethe_dmft: positive iterations, tolerance and a mixing in (0, 1]".to_owned(),
        ));
    }
    if !input.delta_tau.is_empty() {
        return Err(Error::InvalidInput(
            "bethe_dmft: the loop updates the Weiss field on the Matsubara axis only, the imaginary-time Weiss field would never follow".to_owned(),
        ));
    }
    let n = input.delta_iw.len();
    if n == 0 {
        return Err(Error::InvalidInput(
            "bethe_dmft: the Weiss field has no Matsubara index".to_owned(),
        ));
    }
    let order = input.modes.len();
    if order == 0 {
        return Err(Error::InvalidInput(
            "bethe_dmft: the impurity has no mode".to_owned(),
        ));
    }
    check_answer("the Weiss field", input.delta_iw, n, order)?;
    let fixed = matches!(input.bath, BathMethod::Star(_) | BathMethod::MatrixStar(_));
    let mut delta: Vec<Matrix> = input.delta_iw.to_vec();
    let mut steps: Vec<DmftStep> = Vec::new();
    let mut converged = false;
    // the Broyden mixing: the input and the residual of the iteration
    // before, and the changes of the last `memory` iterations
    let mut before: Option<(Vec<Matrix>, Vec<Matrix>)> = None;
    let mut history: Vec<(Vec<Matrix>, Vec<Matrix>)> = Vec::new();
    for _ in 0..opts.max_iter {
        let trial = ImpurityInput {
            delta_iw: &delta,
            ..input.clone()
        };
        let ImpurityOutput {
            g_iw,
            sigma_iw,
            occupations,
            baths,
            matrix_bath,
            ..
        } = solver.solve(&trial)?;
        check_answer("the Green's function of the solver", &g_iw, n, order)?;
        check_answer("the self-energy of the solver", &sigma_iw, n, order)?;
        let weiss = weiss(&g_iw, t);
        check_answer("the new Weiss field", &weiss, n, order)?;
        // the Weiss field the impurity saw: its data, or what a bath
        // given directly represents
        let seen = hybridization(&trial, &baths, matrix_bath.as_ref())?;
        let residual = distance(&weiss, &seen);
        let bath = baths
            .iter()
            .flatten()
            .map(|chain| chain.residual)
            .fold(0.0, f64::max)
            .max(matrix_bath.as_ref().map_or(0.0, |star| star.residual));
        steps.push(DmftStep {
            delta: Matrices::new(&seen),
            g: Matrices::new(&g_iw),
            sigma: Matrices::new(&sigma_iw),
            occupations,
            weiss: Matrices::new(&weiss),
            residual,
            bath,
        });
        if residual <= opts.tolerance {
            converged = true;
        }
        // a bath given directly cannot follow the Weiss field: its one
        // step tells how far it is from self-consistency
        if converged || fixed {
            break;
        }
        let residual = difference(&weiss, &delta);
        // a residual that grows: the history misleads, it starts again
        if before
            .as_ref()
            .is_some_and(|(_, r)| dot(&residual, &residual) > dot(r, r))
        {
            history.clear();
        }
        if opts.memory > 0
            && let Some((x, r)) = &before
        {
            history.push((difference(&delta, x), difference(&residual, r)));
            if history.len() > opts.memory {
                history.remove(0);
            }
        }
        let current = delta;
        delta = mixed(&current, &weiss, &residual, opts.mixing, &history);
        before = Some((current, residual));
    }
    Ok(DmftHistory { steps, converged })
}

/// The difference `a - b` of two fields of the Matsubara axis.
pub(super) fn difference(a: &[Matrix], b: &[Matrix]) -> Vec<Matrix> {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let mut out = Matrix::zeros_shape(x.nrows(), x.ncols());
            for i in 0..x.nrows() {
                for j in 0..x.ncols() {
                    out.set(i, j, x.get(i, j) - y.get(i, j));
                }
            }
            out
        })
        .collect()
}

/// The real inner product of two fields of the Matsubara axis, over
/// every element of every matrix.
pub(super) fn dot(a: &[Matrix], b: &[Matrix]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            (0..x.nrows())
                .flat_map(|i| (0..x.ncols()).map(move |j| (x.get(i, j).conj() * y.get(i, j)).re))
                .sum::<f64>()
        })
        .sum()
}

/// The coefficients of the least-squares problem `min |b - a c|` with the
/// positive semidefinite real symmetric `a`: the pseudo-inverse of `a`
/// with its eigenvalues below `1e-8` times the largest one left out,
/// so that a history of nearly parallel changes stays harmless. `None`
/// without an eigenvalue to keep.
fn least_squares(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut gram = Matrix::zeros_shape(n, n);
    for (i, row) in a.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            gram.set(i, j, Complex::from(value));
        }
    }
    let (eigenvalues, vectors) = eigh(&gram).ok()?;
    let largest = eigenvalues[n - 1];
    let mut out = vec![0.0; n];
    let mut kept = false;
    for (k, &lambda) in eigenvalues.iter().enumerate() {
        if lambda <= 1e-8 * largest {
            continue;
        }
        kept = true;
        // the component `q_k^T b / lambda_k` of the solution along the
        // eigenvector `q_k`
        let mut projection = 0.0;
        for (i, &value) in b.iter().enumerate() {
            projection += vectors.get(i, k).re * value;
        }
        let factor = projection / lambda;
        for (i, component) in out.iter_mut().enumerate() {
            *component += factor * vectors.get(i, k).re;
        }
    }
    kept.then_some(out)
}

/// The input of the next iteration: the `input` of the one ending, the
/// `output` `t^2 G` it gave, the `residual` `output - input` and the
/// `history` of the changes of the input and of the residual of the
/// last iterations. Without a history the linear mixing
/// `(1 - mixing) input + mixing output`; with one the Broyden method,
/// the linear mixing of `input` and of the residual less the
/// combination of the changes that comes closest to the residual, their
/// Gram matrix giving the metric, the linear mixing again when every
/// change lies along the others.
pub(super) fn mixed(
    input: &[Matrix],
    output: &[Matrix],
    residual: &[Matrix],
    mixing: f64,
    history: &[(Vec<Matrix>, Vec<Matrix>)],
) -> Vec<Matrix> {
    let mut next: Vec<Matrix> = input
        .iter()
        .zip(output)
        .map(|(x, y)| {
            let mut out = Matrix::zeros_shape(x.nrows(), x.ncols());
            for i in 0..x.nrows() {
                for j in 0..x.ncols() {
                    out.set(
                        i,
                        j,
                        x.get(i, j).scale(1.0 - mixing) + y.get(i, j).scale(mixing),
                    );
                }
            }
            out
        })
        .collect();
    if history.is_empty() {
        return next;
    }
    // the Gram matrix of the changes of the residual, scaled by the
    // first one, and its product with the residual
    let scale = dot(&history[0].1, &history[0].1).max(1e-300);
    let gram: Vec<Vec<f64>> = history
        .iter()
        .map(|(_, change)| {
            history
                .iter()
                .map(|(_, other)| dot(change, other) / scale)
                .collect()
        })
        .collect();
    let rhs: Vec<f64> = history
        .iter()
        .map(|(_, change)| dot(change, residual) / scale)
        .collect();
    let Some(coefficients) = least_squares(&gram, &rhs) else {
        return next;
    };
    // the Broyden correction, damped by the weight of the linear mixing
    // like the residual itself
    for (k, (change, difference)) in history.iter().enumerate() {
        for (n, next) in next.iter_mut().enumerate() {
            for i in 0..next.nrows() {
                for j in 0..next.ncols() {
                    let correction = change[n].get(i, j) + difference[n].get(i, j).scale(mixing);
                    next.set(
                        i,
                        j,
                        next.get(i, j) - correction.scale(mixing * coefficients[k]),
                    );
                }
            }
        }
    }
    next
}

/// Reject the `matrices` of the Matsubara axis, `name`d, unless there
/// is one finite square matrix of the `order` of the impurity per
/// Matsubara index.
fn check_answer(name: &str, matrices: &[Matrix], n: usize, order: usize) -> Result<(), Error> {
    if matrices.len() != n {
        return Err(Error::InvalidInput(format!(
            "bethe_dmft: {name} holds {} matrices for {n} Matsubara indices",
            matrices.len()
        )));
    }
    for matrix in matrices {
        if matrix.nrows() != order || matrix.ncols() != order {
            return Err(Error::InvalidInput(format!(
                "bethe_dmft: {name} holds a {}x{} matrix, the impurity has {order} modes",
                matrix.nrows(),
                matrix.ncols()
            )));
        }
        if matrix.raw().iter().any(|z| !z.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "bethe_dmft: {name} holds a non-finite element"
            )));
        }
    }
    Ok(())
}

/// The Weiss field `t^2 G`.
fn weiss(g: &[Matrix], t: f64) -> Vec<Matrix> {
    g.iter()
        .map(|matrix| {
            let mut out = Matrix::zeros_shape(matrix.nrows(), matrix.ncols());
            for a in 0..matrix.nrows() {
                for b in 0..matrix.ncols() {
                    out.set(a, b, matrix.get(a, b).scale(t * t));
                }
            }
            out
        })
        .collect()
}

/// `max |a - b| / (1 + |b|)` over the matrices, not a number when
/// one of the changes is.
pub(super) fn distance(a: &[Matrix], b: &[Matrix]) -> f64 {
    let mut largest = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                let change = (x.get(i, j) - y.get(i, j)).abs() / (1.0 + y.get(i, j).abs());
                // a change that is not a number is kept, `max` would drop it
                if change.is_nan() || change > largest {
                    largest = change;
                }
            }
        }
    }
    largest
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, FactorId, Space, Spin};
    use crate::dmft::{FullSpectrum, SolverMode};
    use crate::ops::{Elem, Expr};

    use crate::dmft::solver::dyson;
    use crate::greens::iomega;
    use crate::ops::constant;

    /// The solver of one mode without interaction and without bath:
    /// `G = (i omega + mu - Delta)^{-1}`, whatever the bath.
    struct NonInteracting;

    impl ImpuritySolver for NonInteracting {
        fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
            let g: Vec<Matrix> = (0..input.delta_iw.len())
                .map(|n| {
                    let mut matrix = Matrix::zeros_shape(1, 1);
                    let z = Complex::new(0.0, iomega(input.beta, n as i64))
                        + Complex::from(input.mu)
                        - input.delta_iw[n].get(0, 0);
                    matrix.set(0, 0, Complex::ONE / z);
                    matrix
                })
                .collect();
            let sigma = dyson(input, input.delta_iw, &g)?;
            Ok(ImpurityOutput {
                g_iw: g,
                sigma_iw: sigma,
                occupations: vec![0.5],
                baths: vec![None],
                matrix_bath: None,
                g_omega: Vec::new(),
                a_omega: Vec::new(),
                sigma_omega: Vec::new(),
            })
        }
    }

    /// One spinless mode and the vanishing Weiss field at `n` Matsubara
    /// indices.
    fn start(n: usize) -> (Space, Vec<FactorId>, Vec<Matrix>) {
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("space");
        let ids = vec![FactorId::new(0)];
        let delta = vec![Matrix::zeros_shape(1, 1); n];
        (space, ids, delta)
    }

    /// The settings of the loop are JSON and come back.
    #[test]
    fn the_settings_are_json() {
        let opts = DmftOpts {
            max_iter: 7,
            ..DmftOpts::new()
        };
        let json = serde_json::to_string(&opts).expect("serialize");
        let back: DmftOpts = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, opts);
    }

    /// The history is JSON and comes back unchanged: `Matrices` as
    /// nested arrays of the two parts, the matrices rebuilt from them.
    /// Arrays that are not those of matrices of one shape, a step whose
    /// matrices disagree and a loop converged without a step are
    /// refused.
    #[test]
    fn the_history_is_json_and_comes_back() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 4);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let opts = DmftOpts {
            max_iter: 2,
            ..DmftOpts::new()
        };
        let history = bethe_dmft(&input, t, &NonInteracting, &opts).expect("loop");
        assert_eq!(history.steps.len(), 2);
        let json = serde_json::to_string(&history).expect("serialize");
        assert!(
            json.starts_with(r#"{"steps":[{"delta":{"real":[[["#),
            "{json}"
        );
        let back: DmftHistory = serde_json::from_str(&json).expect("deserialize");
        // the floats come back within the rounding of the JSON parser:
        // `serde_json` parses exactly with its `float_roundtrip` feature
        assert_eq!(back.converged, history.converged);
        assert_eq!(back.steps.len(), history.steps.len());
        for (back, step) in back.steps.iter().zip(&history.steps) {
            for (back, mine) in [
                (&back.delta, &step.delta),
                (&back.g, &step.g),
                (&back.sigma, &step.sigma),
                (&back.weiss, &step.weiss),
            ] {
                let mine = mine.matrices().expect("matrices");
                assert!(back.agrees(&mine, 1e-14), "{back:?} vs {mine:?}");
            }
            for (a, b) in back.occupations.iter().zip(&step.occupations) {
                assert!((a - b).abs() < 1e-14);
            }
            assert!((back.residual - step.residual).abs() < 1e-14);
            assert!((back.bath - step.bath).abs() < 1e-14);
        }
        let step = &history.steps[0];
        let green = step.g.matrices().expect("matrices");
        assert_eq!(Matrices::new(&green), step.g);
        for bad in [
            r#"{"real":[[[1.0]]],"imag":[[[1.0]],[[2.0]]]}"#,
            r#"{"real":[[[1.0,2.0],[3.0]]],"imag":[[[0.0,0.0],[0.0,0.0]]]}"#,
            r#"{"real":[[[1.0]]],"imag":[[[null]]]}"#,
        ] {
            assert!(serde_json::from_str::<Matrices>(bad).is_err(), "{bad}");
        }
        let step = serde_json::to_value(&history.steps[0]).expect("value");
        let mut broken = step.clone();
        broken["sigma"] = serde_json::json!({ "real": [], "imag": [] });
        let err = serde_json::from_value::<DmftStep>(broken).expect_err("another shape");
        assert!(err.to_string().contains("DmftStep"), "{err}");
        let mut broken = step;
        broken["occupations"] = serde_json::json!([]);
        let err = serde_json::from_value::<DmftStep>(broken).expect_err("no occupation");
        assert!(err.to_string().contains("DmftStep"), "{err}");
        let err = serde_json::from_str::<DmftHistory>(r#"{"steps":[],"converged":true}"#)
            .expect_err("converged without a step");
        assert!(err.to_string().contains("DmftHistory"), "{err}");
        let empty: DmftHistory = serde_json::from_str(r#"{"steps":[],"converged":false}"#)
            .expect("a loop that did not run");
        assert!(!empty.converged);
    }

    /// The Bethe lattice without interaction: the loop with a solver
    /// that never sees a bath converges to the analytic solution
    /// `G^{-1} = z + mu - t^2 G`, starting from the atomic limit.
    #[test]
    fn the_loop_without_bath_reaches_the_analytic_solution() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 64);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let history = bethe_dmft(&input, t, &NonInteracting, &DmftOpts::default()).expect("loop");
        assert!(history.converged);
        let last = history.steps.last().expect("a step");
        assert!(last.residual <= 1e-10, "{}", last.residual);
        let exact: Vec<Matrix> = (0..n)
            .map(|k| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(
                    0,
                    0,
                    bethe_g(Complex::new(0.0, iomega(beta, k as i64)), mu, t),
                );
                matrix
            })
            .collect();
        assert!(last.g.agrees(&exact, 1e-10));
        let weiss: Vec<Matrix> = exact
            .iter()
            .map(|matrix| {
                let mut out = Matrix::zeros_shape(1, 1);
                out.set(0, 0, matrix.get(0, 0).scale(t * t));
                out
            })
            .collect();
        assert!(last.weiss.agrees(&weiss, 1e-10));
        // the self-energy vanishes without interaction
        assert!(last.sigma.agrees(&delta, 1e-10));
        // the iteration spirals in: its last step contracts
        let steps = &history.steps;
        assert!(steps[steps.len() - 2].residual > last.residual);
    }

    /// The analytic solution satisfies `G^{-1} = z + mu - t^2 G` on the
    /// Matsubara axis and away from it, the Weiss field
    /// `Delta = z + mu - G^{-1}` equals `t^2 G`, and `G` decays as
    /// `1 / z`.
    #[test]
    fn the_analytic_solution_satisfies_its_equation() {
        let mut points: Vec<Complex> = (0..40).map(|k| Complex::new(0.0, iomega(5.0, k))).collect();
        points.extend([
            Complex::new(0.3, 0.7),
            Complex::new(-2.1, 0.05),
            Complex::new(5.0, 0.0),
            Complex::new(-1.0, 0.0),
        ]);
        for (mu, t) in [(0.0, 1.0), (0.3, 1.0), (-0.7, 2.0)] {
            for &z in &points {
                let g = bethe_g(z, mu, t);
                let inverse = Complex::ONE / g;
                let scale = 1.0 + inverse.abs();
                assert!(
                    (inverse - (z + Complex::from(mu) - g.scale(t * t))).abs() < 1e-13 * scale,
                    "{z:?}: {g}"
                );
                let delta = bethe_delta(z, mu, t);
                assert!((delta - g.scale(t * t)).abs() < 1e-13 * scale);
                assert!((delta - (z + Complex::from(mu) - inverse)).abs() < 1e-13 * scale);
            }
            // `G = 1 / (z + mu - t^2 G)`: `G z` is `1 - mu / z` up to `1 / z^2`
            let far = Complex::new(0.0, 1e6);
            let decayed = bethe_g(far, mu, t) * far;
            let leading = Complex::ONE - Complex::from(mu) / far;
            assert!((decayed - leading).abs() < 1e-10);
        }
    }

    /// With too few iterations the loop reports that it did not
    /// converge and keeps its steps.
    #[test]
    fn a_short_loop_reports_its_failure() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 16);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let opts = DmftOpts {
            max_iter: 3,
            ..DmftOpts::default()
        };
        let history = bethe_dmft(&input, t, &NonInteracting, &opts).expect("loop");
        assert!(!history.converged);
        assert_eq!(history.steps.len(), 3);
        assert!(history.steps[2].residual > opts.tolerance);
    }

    /// A solver that returns the given matrices as its Green's
    /// function and as its self-energy, whatever the input.
    struct Echo(Vec<Matrix>);

    impl ImpuritySolver for Echo {
        fn solve(&self, _input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
            Ok(ImpurityOutput {
                g_iw: self.0.clone(),
                sigma_iw: self.0.clone(),
                occupations: vec![0.5],
                baths: vec![None],
                matrix_bath: None,
                g_omega: Vec::new(),
                a_omega: Vec::new(),
                sigma_omega: Vec::new(),
            })
        }
    }

    /// A solver answering on no Matsubara index, or with a non-finite
    /// matrix, would leave a vanishing residual: the loop rejects its
    /// answer instead of reporting a convergence on nothing.
    #[test]
    fn an_unusable_solver_output_is_rejected() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 8);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let opts = DmftOpts::default();
        let empty = bethe_dmft(&input, t, &Echo(Vec::new()), &opts);
        assert!(matches!(empty, Err(Error::InvalidInput(_))), "{empty:?}");
        let mut nan = vec![Matrix::zeros_shape(1, 1); n];
        nan[3].set(0, 0, Complex::new(f64::NAN, 0.0));
        let nan = bethe_dmft(&input, t, &Echo(nan), &opts);
        assert!(matches!(nan, Err(Error::InvalidInput(_))), "{nan:?}");
    }

    /// A solver answering `G = Sigma = 0` with a hopping whose square
    /// exceeds the largest number: the new Weiss field `t^2 G` is not a
    /// number (`0 * inf`), and its residual, which `max` drops, must not
    /// pass for a convergence: the loop rejects the Weiss field it
    /// builds. An impurity without a mode is rejected before the solver
    /// runs.
    #[test]
    fn an_unusable_new_weiss_field_is_rejected() {
        let (t, mu, beta, n) = (1e200, 0.3, 10.0, 8);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let zero = vec![Matrix::zeros_shape(1, 1); n];
        let found = bethe_dmft(&input, t, &Echo(zero), &DmftOpts::default());
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
        let no_modes: Vec<FactorId> = Vec::new();
        let no_matrices = vec![Matrix::zeros_shape(0, 0); n];
        let bare = ImpurityInput {
            bath: BathMethod::Grid,
            modes: &no_modes,
            delta_iw: &no_matrices,
            ..input
        };
        let found = bethe_dmft(&bare, 1.0, &Echo(no_matrices.clone()), &DmftOpts::default());
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
    }

    /// The loop updates the Weiss field on the Matsubara axis only: an
    /// input carrying an imaginary-time Weiss field would keep the bath
    /// fitted to the imaginary time of the first iteration, it is
    /// rejected.
    #[test]
    fn an_imaginary_time_weiss_field_is_rejected() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 8);
        let (space, ids, delta) = start(n);
        let tau = vec![Matrix::zeros_shape(1, 1); 4];
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &tau,
            taus: &[1.0, 2.0, 3.0, 4.0],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let err = bethe_dmft(&input, t, &NonInteracting, &DmftOpts::default())
            .expect_err("imaginary time");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// A vanishing `t`, settings that are not positive and a mixing
    /// above one are rejected.
    #[test]
    fn invalid_settings_are_rejected() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 8);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let opts = DmftOpts::default();
        assert!(matches!(
            bethe_dmft(&input, 0.0, &NonInteracting, &opts),
            Err(Error::InvalidInput(_))
        ));
        for opts in [
            DmftOpts {
                max_iter: 0,
                ..opts
            },
            DmftOpts {
                tolerance: 0.0,
                ..opts
            },
            DmftOpts {
                mixing: 1.5,
                ..opts
            },
        ] {
            assert!(matches!(
                bethe_dmft(&input, t, &NonInteracting, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    /// A bath given directly stops the loop after one step: the Weiss
    /// field of the step is the one of the bath, not the data of the
    /// input, and the residual is the distance of `t^2 G` to it.
    #[test]
    fn a_star_bath_stops_the_loop_after_one_step() {
        let (t, u, beta, n) = (1.0, 3.0, 20.0, 16);
        let mu = u / 2.0;
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("space");
        let ids = [FactorId::new(0), FactorId::new(1)];
        let levels = [vec![(-1.0, 0.5), (1.0, 0.5)], vec![(-1.0, 0.5), (1.0, 0.5)]];
        let delta = vec![Matrix::zeros_shape(2, 2); n];
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Star(&levels),
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: Expr::new(
                Complex::from(u),
                vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
            ),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let opts = DmftOpts {
            max_iter: 20,
            ..DmftOpts::new()
        };
        let history = bethe_dmft(&input, t, &FullSpectrum, &opts).expect("loop");
        assert_eq!(history.steps.len(), 1);
        assert!(!history.converged);
        let step = &history.steps[0];
        let seen = step.delta.matrices().expect("matrices");
        let weiss = step.weiss.matrices().expect("matrices");
        assert_eq!(step.bath, 0.0);
        let mut expected = 0.0f64;
        for (k, (seen, weiss)) in seen.iter().zip(&weiss).enumerate() {
            let z = Complex::new(0.0, iomega(beta, k as i64));
            for (a, star) in levels.iter().enumerate() {
                let exact = star.iter().fold(Complex::ZERO, |acc, &(eps, w)| {
                    acc + Complex::from(w) / (z - Complex::from(eps))
                });
                assert!((seen.get(a, a) - exact).abs() < 1e-12);
                assert_eq!(seen.get(0, 1), Complex::ZERO);
                let change = (weiss.get(a, a) - exact).abs() / (1.0 + exact.abs());
                expected = expected.max(change);
            }
        }
        assert!(
            (step.residual - expected).abs() < 1e-14,
            "{} vs {expected}",
            step.residual
        );
    }
    /// The settings of a loop: `memory` earlier iterations remembered.
    fn settings(mixing: f64, memory: usize) -> DmftOpts {
        DmftOpts {
            max_iter: 200,
            tolerance: 1e-10,
            mixing,
            memory,
        }
    }

    /// The Broyden mixing reaches the fixed point of the loop in fewer
    /// iterations than the linear mixing of the same weight, the same
    /// Weiss field at the end: the Bethe lattice without interaction,
    /// a smooth map. A history without a usable direction falls back on
    /// the linear mixing.
    #[test]
    fn the_broyden_mixing_takes_fewer_iterations() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 64);
        let (space, ids, delta) = start(n);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        for (mixing, memory) in [(1.0, 5), (0.5, 5), (0.2, 5)] {
            let linear = bethe_dmft(&input, t, &NonInteracting, &settings(mixing, 0))
                .expect("linear mixing");
            let broyden = bethe_dmft(&input, t, &NonInteracting, &settings(mixing, memory))
                .expect("Broyden mixing");
            assert!(linear.converged);
            assert!(broyden.converged);
            let plain = linear.steps.len();
            let mixed = broyden.steps.len();
            assert!(
                mixed < plain,
                "the mixing {mixing}: {mixed} iterations against {plain}"
            );
            let (plain, mixed) = (
                linear.steps[plain - 1].clone(),
                broyden.steps[mixed - 1].clone(),
            );
            assert!(
                mixed
                    .weiss
                    .agrees(&plain.weiss.matrices().expect("matrices"), 1e-9)
            );
        }
        // the pseudo-inverse of a Gram matrix of parallel changes keeps
        // the one direction and leaves the other out
        let parallel = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let coefficients = least_squares(&parallel, &[2.0, 2.0]).expect("a direction");
        assert!(
            coefficients.iter().all(|c| (c - 1.0).abs() < 1e-12),
            "{coefficients:?}"
        );
        assert!(least_squares(&[vec![0.0]], &[1.0]).is_none());
    }
}
