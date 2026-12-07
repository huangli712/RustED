//
// Project : RustED (风荷)
// File    : src/spectrum/ftlm.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the finite-temperature Lanczos method: thermodynamic sums
//           and expectation values from start vectors in every block
//

use std::mem::size_of;

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelIterator, ParallelIterator};

use crate::basis::{BlockBasis, Space};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Csr;
use crate::ops::Expr;
use crate::spectrum::partial::Noise;

use crate::capacity::DENSE_BUDGET;

use crate::capacity::ensure;
use crate::linalg::tridiagonalize;
use crate::spectrum::partial::sparse;

/// The start vectors of the finite-temperature Lanczos method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// Vectors uniform on the unit sphere, from a pseudo-random
    /// generator of the seed: the estimates carry their standard errors.
    Random,

    /// The unit basis vectors of every block, in order: no sampling, the
    /// standard errors are zero and `samples` is ignored.
    Basis,
}

/// The options of the finite-temperature Lanczos method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FtlmOpts {
    /// Start vectors per block, ignored for `Start::Basis`: at least two
    /// for `Start::Random`, whose standard errors need them.
    pub samples: usize,

    /// Largest Krylov dimension per start vector, the dimension of the
    /// block at most: the exponentials of the Hamiltonian are exact for
    /// the dimension.
    pub krylov: usize,

    /// The start vectors.
    pub start: Start,

    /// Seed of the pseudo-random generator of `Start::Random`.
    pub seed: u64,

    /// Largest memory, in bytes, of the Krylov bases of the start vectors
    /// handled at the same time.
    pub budget: usize,
}

impl Default for FtlmOpts {
    fn default() -> Self {
        Self {
            samples: 100,
            krylov: 200,
            start: Start::Random,
            seed: 0x2545_F491_4F6C_DD1D,
            budget: DENSE_BUDGET,
        }
    }
}

/// An estimate and its standard error.
#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    /// The estimate.
    pub mean: f64,

    /// The standard error, the sampling error of the start vectors: zero
    /// for `Start::Basis`. It does not cover the error of a Krylov
    /// dimension below the dimension of the block.
    pub error: f64,
}

/// The thermodynamic sums and the expectation values at one inverse
/// temperature, by `ftlm`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ftlm {
    /// The inverse temperature.
    pub beta: f64,

    /// The lowest Ritz value met, `E_min`, the reference of the shifted
    /// sums.
    pub emin: f64,

    /// `Z e^{beta E_min}`: the partition function on the scale of the
    /// reference.
    pub partition: Estimate,

    /// The internal energy `E = -d ln Z / d beta`.
    pub energy: Estimate,

    /// The free energy `F = -ln Z / beta`; `None` at `beta = 0`.
    pub free: Option<Estimate>,

    /// The entropy `S = ln Z + beta E`, in units of `k_B`.
    pub entropy: Estimate,

    /// The heat capacity `C = beta^2 (<E^2> - <E>^2)`, in units of
    /// `k_B`.
    pub heat: Estimate,

    /// `<O>` of every observable, in the order they are given.
    pub observables: Vec<Estimate>,
}

/// What one start vector `r` adds to the traces, per inverse
/// temperature: `<r| e^{-beta (H - shift)} |r>`, the first two moments of
/// the shifted energy and `<r| O e^{-beta (H - shift)} |r>` per
/// observable, `shift` the lowest Ritz value of the vector.
struct Contribution {
    /// The lowest Ritz value of the start vector.
    shift: f64,

    /// The traces of one inverse temperature per row: the partition
    /// function, the first and the second moment of the energy, then the
    /// observables.
    rows: Vec<Vec<f64>>,
}

/// The traces over the start vectors at one inverse temperature, and
/// their covariance.
struct Sums {
    /// `Tr[e^{-beta (H - E_min)}]`, `Tr[H e^{-beta (H - E_min)}]`,
    /// `Tr[H^2 e^{-beta (H - E_min)}]` and `Tr[O e^{-beta (H - E_min)}]`.
    total: Vec<f64>,

    /// The covariance of the sums.
    covariance: Vec<Vec<f64>>,
}

impl Sums {
    /// Zero sums of `width` components.
    fn new(width: usize) -> Self {
        Self {
            total: vec![0.0; width],
            covariance: vec![vec![0.0; width]; width],
        }
    }

    /// Add the block of `dim` states whose `rows` are the traces of its
    /// start vectors: the sums grow by `dim / count` times their total,
    /// their covariance by the spread of the vectors when they are
    /// `sampled`.
    fn add(&mut self, dim: usize, rows: &[Vec<f64>], sampled: bool) {
        let count = rows.len();
        let gain = dim as f64 / count as f64;
        let width = self.total.len();
        if sampled && count > 1 {
            let mean: Vec<f64> = (0..width)
                .map(|j| rows.iter().map(|row| row[j]).sum::<f64>() / count as f64)
                .collect();
            let factor = gain * gain * count as f64 / (count as f64 - 1.0);
            for row in rows {
                for (a, x) in row.iter().enumerate() {
                    for (b, y) in row.iter().enumerate() {
                        self.covariance[a][b] += factor * (x - mean[a]) * (y - mean[b]);
                    }
                }
            }
        }
        for row in rows {
            for (j, x) in row.iter().enumerate() {
                self.total[j] += gain * x;
            }
        }
    }

    /// The standard deviation of `gradient . total`, the covariance
    /// propagated.
    fn spread(&self, gradient: &[f64]) -> f64 {
        let mut variance = 0.0f64;
        for (a, &g) in gradient.iter().enumerate() {
            let mut row = 0.0f64;
            for (&c, &h) in self.covariance[a].iter().zip(gradient) {
                row += c * h;
            }
            variance += g * row;
        }
        variance.max(0.0).sqrt()
    }
}

/// The thermodynamics of the `sums` at the inverse temperature `beta`,
/// the exponentials shifted by `e_ref`, the traces those of `H` itself:
/// every quantity with the standard error the covariance of the sums
/// gives, by the first order.
fn thermodynamics(beta: f64, e_ref: f64, sums: &Sums) -> Ftlm {
    let total = &sums.total;
    let (z, a, b) = (total[0], total[1], total[2]);
    let width = total.len();
    // `<H>` and `<H^2>` against the shifted exponential
    let u = a / z;
    let mut gradient = vec![0.0f64; width];
    gradient[0] = 1.0;
    let partition = Estimate {
        mean: z,
        error: sums.spread(&gradient),
    };
    // `E = A / Z`
    gradient[0] = -a / (z * z);
    gradient[1] = 1.0 / z;
    let energy = Estimate {
        mean: u,
        error: sums.spread(&gradient),
    };
    // `C = beta^2 (B / Z - (A / Z)^2)`
    gradient[0] = (2.0 * u * a - b) / (z * z);
    gradient[1] = -2.0 * u / z;
    gradient[2] = 1.0 / z;
    let heat = Estimate {
        mean: beta * beta * (b / z - u * u),
        error: beta * beta * sums.spread(&gradient),
    };
    // `F = e_ref - ln Z / beta`
    let free = if beta == 0.0 {
        None
    } else {
        gradient.fill(0.0);
        gradient[0] = -1.0 / (beta * z);
        Some(Estimate {
            mean: e_ref - z.ln() / beta,
            error: sums.spread(&gradient),
        })
    };
    // `S = ln Z + beta (E - E_min)`, `Z` on the scale of `E_min`
    gradient.fill(0.0);
    gradient[0] = 1.0 / z;
    gradient[1] = beta / z;
    let entropy = Estimate {
        mean: z.ln() + beta * (u - e_ref),
        error: sums.spread(&gradient),
    };
    // `<O> = O_trace / Z`
    let observables = (0..width - 3)
        .map(|j| {
            gradient.fill(0.0);
            gradient[0] = -total[3 + j] / (z * z);
            gradient[3 + j] = 1.0 / z;
            Estimate {
                mean: total[3 + j] / z,
                error: sums.spread(&gradient),
            }
        })
        .collect();
    Ftlm {
        beta,
        emin: e_ref,
        partition,
        energy,
        free,
        entropy,
        heat,
        observables,
    }
}

/// The contribution of the `start` vector of a block: the spectral
/// measure of its Krylov space for the traces of the Hamiltonian, the
/// exponentials of the shifted Hamiltonian for the observables.
///
/// # Errors
/// Returns the errors of `tridiagonalize`, of `eigh` and of the products.
fn contribute(
    matrix: &Csr,
    observables: &[Csr],
    start: &[Complex],
    krylov: usize,
    betas: &[f64],
) -> Result<Contribution, Error> {
    let dim = matrix.nrows();
    let matvec = |x: &[Complex]| matrix.matvec(x);
    let space = tridiagonalize(dim, &matvec, start, krylov)?;
    let (values, weights) = space.spectral_measure()?;
    let shift = values[0];
    let exponentials = space.exp_minus(betas, shift)?;
    // `<r| O e^{-beta H} |r> = <O r| e^{-beta H} r>` for a Hermitian `O`
    let images: Vec<Vec<Complex>> = observables
        .iter()
        .map(|op| op.matvec(start))
        .collect::<Result<_, _>>()?;
    let rows = betas
        .iter()
        .zip(exponentials)
        .map(|(&beta, exponential)| {
            let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for (&theta, &weight) in values.iter().zip(&weights) {
                let energy = theta - shift;
                let boltzmann = weight * (-beta * energy).exp();
                z += boltzmann;
                a += energy * boltzmann;
                b += energy * energy * boltzmann;
            }
            let mut row = Vec::with_capacity(3 + images.len());
            row.extend([z, a, b]);
            row.extend(images.iter().map(|image| {
                image
                    .iter()
                    .zip(&exponential)
                    .map(|(x, y)| x.conj() * *y)
                    .sum::<Complex>()
                    .re
            }));
            row
        })
        .collect();
    Ok(Contribution { shift, rows })
}

/// A vector of the unit norm, uniform on the sphere: the pseudo-random
/// vector of the `seed` for the sample `i` of the block `b`.
fn random_unit(dim: usize, seed: u64, b: usize, i: usize) -> Vec<Complex> {
    let mut noise = Noise(
        seed ^ (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (i as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
    );
    let mut v: Vec<Complex> = (0..dim).map(|_| noise.next()).collect();
    let norm = v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
    v.iter_mut().for_each(|z| *z = z.scale(norm.recip()));
    v
}

/// The start vector `i` of the block `b` of `dim` states.
fn start_of(start: Start, dim: usize, seed: u64, b: usize, i: usize) -> Vec<Complex> {
    match start {
        Start::Random => random_unit(dim, seed, b, i),
        Start::Basis => {
            let mut v = vec![Complex::ZERO; dim];
            v[i] = Complex::ONE;
            v
        }
    }
}

/// The results of the `task` over `0..count`, in their order: over the
/// indices in parallel when the feature `parallel` is on, `at_once` of
/// them at the same time at most.
fn over<T: Send>(
    count: usize,
    at_once: usize,
    task: impl Fn(usize) -> Result<T, Error> + Sync + Send,
) -> Result<Vec<T>, Error> {
    #[cfg(feature = "parallel")]
    {
        if at_once >= rayon::current_num_threads() {
            return (0..count).into_par_iter().map(&task).collect();
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(at_once)
            .build()
            .map_err(|error| Error::InvalidInput(format!("ftlm: {error}")))?;
        pool.install(|| (0..count).into_par_iter().map(&task).collect())
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = at_once;
        (0..count).map(&task).collect()
    }
}

/// Number of start vectors to handle at the same time: every thread when
/// the feature `parallel` is on, as many as the `budget` holds the Krylov
/// bases of `basis_bytes` of.
fn at_once(basis_bytes: usize, budget: usize) -> usize {
    #[cfg(feature = "parallel")]
    let threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;
    (budget / basis_bytes.max(1)).clamp(1, threads.max(1))
}

/// Reject unusable options and inverse temperatures.
fn check(opts: &FtlmOpts, betas: &[f64]) -> Result<(), Error> {
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(
            "ftlm: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if opts.start == Start::Random && opts.samples < 2 {
        return Err(Error::InvalidInput(format!(
            "ftlm: at least two samples for the standard errors of Start::Random, got {}",
            opts.samples
        )));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(
            "ftlm: the inverse temperatures must be finite and non-negative".to_owned(),
        ));
    }
    Ok(())
}

/// The thermodynamic sums and the expectation values of the Hermitian
/// `observables` of the Hamiltonian `h` on the Fock `blocks` of `space`
/// at every inverse temperature of `betas`, in their order, by the
/// finite-temperature Lanczos method. The traces are estimated over the
/// start vectors of every block: `Tr[O e^{-beta H}]` is `D_p / R_p` times
/// the sum of `<r| O e^{-beta H} |r>` over the `R_p` vectors of the
/// block. The exponentials of the Hamiltonian come from the Krylov space
/// of every vector, exact for a Krylov dimension equal to the dimension
/// of the block; the sampling error remains and is reported as the
/// standard error, propagated from the full covariance of the sums.
///
/// The sums are shifted by the lowest Ritz value met, `E_min`: the
/// partition function is reported on that scale. At `beta = 0` the free
/// energy is `None`, the entropy `ln D` and the heat capacity zero.
/// Observables must not leave a block. The start vectors are handled in
/// parallel when the feature `parallel` is on, as many at the same time
/// as `opts.budget` holds the Krylov bases of.
///
/// # Errors
/// Returns `Error::InvalidInput` for a projected block, no Krylov
/// vector, fewer than two samples for `Start::Random`, an inverse
/// temperature that is not finite and non-negative and blocks without a
/// state; `Error::HermiticityViolation` when `h` or an observable is not
/// Hermitian on a block or leaves it; `Error::CapacityExceeded` when a
/// Krylov basis exceeds `opts.budget`; and the errors of `tridiagonalize`
/// and `eigh`.
pub fn ftlm(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &FtlmOpts,
) -> Result<Vec<Ftlm>, Error> {
    check(opts, betas)?;
    // the contributions of every start vector of every block
    let mut data: Vec<(usize, bool, Vec<Contribution>)> = Vec::new();
    for (b, basis) in blocks.iter().enumerate() {
        let sector = match basis {
            BlockBasis::Fock(sector) => sector,
            BlockBasis::Projected(_) => {
                return Err(Error::InvalidInput(
                    "ftlm: the blocks must be Fock blocks, a projected one needs its transform on the operator"
                        .to_owned(),
                ));
            }
        };
        if sector.is_empty() {
            continue;
        }
        let matrix = sparse(h, space, sector)?;
        let ops: Vec<Csr> = observables
            .iter()
            .map(|op| sparse(op, space, sector))
            .collect::<Result<_, _>>()?;
        let dim = sector.len();
        let count = match opts.start {
            Start::Random => opts.samples,
            Start::Basis => dim,
        };
        let krylov = opts.krylov.min(dim);
        let basis_bytes = krylov
            .saturating_mul(dim)
            .saturating_mul(size_of::<Complex>());
        ensure(basis_bytes, opts.budget)?;
        let contributions = over(count, at_once(basis_bytes, opts.budget), |i| {
            contribute(
                &matrix,
                &ops,
                &start_of(opts.start, dim, opts.seed, b, i),
                krylov,
                betas,
            )
        })?;
        data.push((dim, opts.start == Start::Random, contributions));
    }
    let e_ref = data
        .iter()
        .flat_map(|(_, _, contributions)| contributions.iter().map(|c| c.shift))
        .fold(f64::INFINITY, f64::min);
    if !e_ref.is_finite() {
        return Err(Error::InvalidInput(
            "ftlm: the blocks hold no state".to_owned(),
        ));
    }
    // the sums at every inverse temperature, the contributions rescaled to the reference
    let width = 3 + observables.len();
    let mut found = Vec::with_capacity(betas.len());
    for (k, &beta) in betas.iter().enumerate() {
        let mut sums = Sums::new(width);
        for (dim, sampled, contributions) in &data {
            let rows: Vec<Vec<f64>> = contributions
                .iter()
                .map(|c| {
                    let scale = (-beta * (c.shift - e_ref)).exp();
                    let row = &c.rows[k];
                    let (shift, z, a) = (c.shift, row[0], row[1]);
                    let mut scaled = vec![0.0; width];
                    scaled[0] = scale * z;
                    scaled[1] = scale * (a + shift * z);
                    scaled[2] = scale * (row[2] + 2.0 * shift * a + shift * shift * z);
                    for (o, value) in scaled[3..].iter_mut().zip(&row[3..]) {
                        *o = scale * value;
                    }
                    scaled
                })
                .collect();
            sums.add(*dim, &rows, *sampled);
        }
        found.push(thermodynamics(beta, e_ref, &sums));
    }
    Ok(found)
}

/// The spectral mass above the thresholds, a diagnostic of what a
/// partial thermal enumeration left out:
/// `sum_p sum_{E_j > above[p]} e^{-beta (E_j - e_ref)} / z_kept`,
/// estimated over the start vectors of the blocks as `ftlm` does, with
/// its standard error. `reference` is the shift `e_ref` and the
/// denominator `z_kept`, those of the `PartialThermal` the thresholds
/// come from: `above[p]` the largest eigenvalue the enumeration kept in
/// the block `p`, or below its lowest one when it kept none. The
/// comparison with the `bound` of the enumeration holds only when the
/// degenerate cluster at a threshold is kept as a whole; the standard
/// error covers the sampling alone and not the bias a Krylov dimension
/// below the dimension of a block gives to a step function.
///
/// # Errors
/// Returns the errors of `ftlm`, and `Error::InvalidInput` for a
/// threshold list of another length than the blocks and a reference that
/// is not finite with a positive denominator.
pub fn ftlm_tail(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    above: &[f64],
    reference: (f64, f64),
    beta: f64,
    opts: &FtlmOpts,
) -> Result<Estimate, Error> {
    let (e_ref, z_kept) = reference;
    check(opts, &[beta])?;
    if above.len() != blocks.len() {
        return Err(Error::InvalidInput(format!(
            "ftlm_tail: {} thresholds for {} blocks",
            above.len(),
            blocks.len()
        )));
    }
    if !e_ref.is_finite() || !z_kept.is_finite() || z_kept <= 0.0 {
        return Err(Error::InvalidInput(
            "ftlm_tail: the reference must be finite with a positive denominator".to_owned(),
        ));
    }
    let mut total = 0.0f64;
    let mut variance = 0.0f64;
    for (b, (basis, &threshold)) in blocks.iter().zip(above).enumerate() {
        let sector = match basis {
            BlockBasis::Fock(sector) => sector,
            BlockBasis::Projected(_) => {
                return Err(Error::InvalidInput(
                    "ftlm_tail: the blocks must be Fock blocks, a projected one needs its transform on the operator"
                        .to_owned(),
                ));
            }
        };
        if sector.is_empty() {
            continue;
        }
        let matrix = sparse(h, space, sector)?;
        let dim = sector.len();
        let count = match opts.start {
            Start::Random => opts.samples,
            Start::Basis => dim,
        };
        let krylov = opts.krylov.min(dim);
        let basis_bytes = krylov
            .saturating_mul(dim)
            .saturating_mul(size_of::<Complex>());
        ensure(basis_bytes, opts.budget)?;
        let masses = over(count, at_once(basis_bytes, opts.budget), |i| {
            let start = start_of(opts.start, dim, opts.seed, b, i);
            let matvec = |x: &[Complex]| matrix.matvec(x);
            let space = tridiagonalize(dim, &matvec, &start, krylov)?;
            let (values, weights) = space.spectral_measure()?;
            Ok(values
                .iter()
                .copied()
                .zip(weights)
                .filter(|&(theta, _)| theta > threshold)
                .map(|(theta, weight)| weight * (-beta * (theta - e_ref)).exp())
                .sum::<f64>())
        })?;
        let gain = dim as f64 / count as f64;
        total += gain * masses.iter().sum::<f64>();
        if opts.start == Start::Random && count > 1 {
            let mean = masses.iter().sum::<f64>() / count as f64;
            variance += gain * gain * count as f64 / (count as f64 - 1.0)
                * masses.iter().map(|m| (m - mean).powi(2)).sum::<f64>();
        }
    }
    Ok(Estimate {
        mean: total / z_kept,
        error: variance.max(0.0).sqrt() / z_kept,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use crate::basis::{Charge, FactorId, Projection, Sector};
    use crate::models::{Heisenberg, Model};
    use crate::ops::{Elem, Term};
    use crate::spectrum::{DiagOpts, ThermalState};

    use crate::linalg::{Matrix, eigh};
    use crate::models::heisenberg_model;
    use crate::spectrum::diagonalize;
    use crate::testing::{fock_blocks, hubbard};

    /// The operator of the total number of fermions of the `space`.
    fn number(space: &Space) -> Expr {
        Expr::from_terms(
            (0..space.n_factors())
                .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
                .collect(),
        )
    }

    /// `f(a)` of the Hermitian `a` by its dense eigendecomposition.
    fn function(a: &Matrix, f: impl Fn(f64) -> f64) -> Matrix {
        let (e, v) = eigh(a).expect("eigh");
        let mut middle = Matrix::zeros(e.len());
        for (k, &x) in e.iter().enumerate() {
            middle.set(k, k, Complex::from(f(x)));
        }
        v.matmul(&middle).matmul(&v.adjoint())
    }

    /// `a x`.
    fn apply(a: &Matrix, x: &[Complex]) -> Vec<Complex> {
        (0..a.nrows())
            .map(|i| {
                x.iter()
                    .enumerate()
                    .map(|(j, &xj)| a.get(i, j) * xj)
                    .sum::<Complex>()
            })
            .collect()
    }

    /// `<x| a |y>`.
    fn between(a: &Matrix, x: &[Complex], y: &[Complex]) -> Complex {
        x.iter().zip(apply(a, y)).map(|(x, ax)| x.conj() * ax).sum()
    }

    /// The spin-1/2 Heisenberg chain of `sites` sites, open bonds of the
    /// exchange `1`, in the field `field` along `S^z`.
    fn chain(sites: usize, field: f64) -> Model {
        heisenberg_model(&Heisenberg {
            sites: vec![1; sites],
            bonds: (0..sites - 1).map(|i| (i, i + 1, 1.0, 1.0)).collect(),
            field,
        })
        .expect("model")
    }

    /// The exact `<H>` and `<O>` of the Fock `sector` at the inverse
    /// temperature `beta`.
    fn exact(h: &Expr, op: &Expr, space: &Space, sector: &Sector, beta: f64) -> (f64, f64) {
        let (e, v) =
            eigh(&h.assemble(space, sector, sector, 0.0).expect("assemble")).expect("eigh");
        let dense = op.assemble(space, sector, sector, 0.0).expect("assemble");
        let rotated = v.adjoint().matmul(&dense).matmul(&v);
        let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
        for (n, &energy) in e.iter().enumerate() {
            let w = (-beta * (energy - e[0])).exp();
            z += w;
            a += energy * w;
            b += rotated.get(n, n).re * w;
        }
        (a / z, b / z)
    }

    /// The given `value` is within `1e-11` relative of `expected`.
    fn close(value: f64, expected: f64, what: &str) {
        let missed = (value - expected).abs();
        assert!(
            missed <= 1e-11 * (1.0 + expected.abs()),
            "{what}: {value} against {expected}"
        );
    }

    /// With the unit basis vectors and a complete Krylov space the method
    /// is exact and carries no error: the thermodynamics and the
    /// expectation values are those of the thermal state, at infinite
    /// temperature `<O> = Tr[O] / D` and `S = ln D`.
    #[test]
    fn basis_starts_with_a_complete_krylov_space_are_the_thermal_state() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let op = number(&space);
        let opts = FtlmOpts {
            start: Start::Basis,
            ..FtlmOpts::default()
        };
        let betas = [0.0, 0.7, 5.0];
        let found = ftlm(
            &h,
            &space,
            &blocks,
            &betas,
            std::slice::from_ref(&op),
            &opts,
        )
        .expect("ftlm");
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let dimension: f64 = blocks.iter().map(|basis| basis.sector().len() as f64).sum();
        for (found, &beta) in found.iter().zip(&betas) {
            let state = ThermalState::new(dense.clone(), beta).expect("thermal state");
            let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for (k, block) in dense.blocks.iter().enumerate() {
                for (&e, &w) in block.evals.iter().zip(state.weights(k)) {
                    z += w;
                    a += e * w;
                    b += e * e * w;
                }
            }
            let (u, u2) = (a / z, b / z);
            close(found.partition.mean, z, "Z");
            close(found.energy.mean, u, "E");
            close(found.heat.mean, beta * beta * (u2 - u * u), "C");
            // `S = ln Z + beta (U - E_min)`, `Z` on the scale of `E_min`
            close(
                found.entropy.mean,
                z.ln() + beta * (u - state.energy_min()),
                "S",
            );
            close(
                found.observables[0].mean,
                state.expectation(&op).expect("expectation").re,
                "<O>",
            );
            let errors = [
                found.partition.error,
                found.energy.error,
                found.entropy.error,
                found.heat.error,
                found.observables[0].error,
            ];
            assert!(errors.iter().all(|&e| e == 0.0), "{errors:?}");
            match &found.free {
                None => {
                    assert_eq!(beta, 0.0);
                    // at infinite temperature the traces over the states
                    assert!((found.entropy.mean - dimension.ln()).abs() <= 1e-12);
                    assert_eq!(found.observables[0].mean, space.n_factors() as f64 / 2.0);
                    assert_eq!(found.heat.mean, 0.0);
                }
                Some(free) => {
                    close(free.mean, state.energy_min() - z.ln() / beta, "F");
                    assert_eq!(free.error, 0.0);
                }
            }
        }
    }

    /// Random starts with a complete Krylov space give the dense sums
    /// over the same vectors, to `1e-12`, with the standard errors of the
    /// sampling.
    #[test]
    fn random_starts_with_a_complete_krylov_space_are_the_dense_sums() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let op = number(&space);
        let opts = FtlmOpts {
            samples: 7,
            krylov: 16,
            seed: 11,
            ..FtlmOpts::default()
        };
        let betas = [0.3, 2.0];
        let found = ftlm(
            &h,
            &space,
            &blocks,
            &betas,
            std::slice::from_ref(&op),
            &opts,
        )
        .expect("ftlm");
        // the ground energy, the reference of the dense sums
        let e_ref = blocks
            .iter()
            .filter(|basis| !basis.sector().is_empty())
            .map(|basis| {
                let sector = basis.sector();
                eigh(&h.assemble(&space, sector, sector, 0.0).expect("assemble"))
                    .expect("eigh")
                    .0[0]
            })
            .fold(f64::INFINITY, f64::min);
        for (found, &beta) in found.iter().zip(&betas) {
            let (mut z, mut a, mut b, mut o) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (k, basis) in blocks.iter().enumerate() {
                let sector = basis.sector();
                if sector.is_empty() {
                    continue;
                }
                let dim = sector.len();
                let dense = h.assemble(&space, sector, sector, 0.0).expect("assemble");
                let boltzmann = |e: f64| (-beta * (e - e_ref)).exp();
                let exponential = function(&dense, boltzmann);
                let first = function(&dense, |e| e * boltzmann(e));
                let second = function(&dense, |e| e * e * boltzmann(e));
                let observable = op.assemble(&space, sector, sector, 0.0).expect("assemble");
                for i in 0..opts.samples {
                    let r = random_unit(dim, opts.seed, k, i);
                    let gain = dim as f64 / opts.samples as f64;
                    z += gain * between(&exponential, &r, &r).re;
                    a += gain * between(&first, &r, &r).re;
                    b += gain * between(&second, &r, &r).re;
                    // `<r| O e^{-beta H} |r> = <O r| e^{-beta H} r>`
                    let image = apply(&observable, &r);
                    o += gain * between(&exponential, &image, &r).re;
                }
            }
            let (u, u2, average) = (a / z, b / z, o / z);
            close(found.partition.mean, z, "Z");
            close(found.energy.mean, u, "E");
            close(found.heat.mean, beta * beta * (u2 - u * u), "C");
            close(found.entropy.mean, z.ln() + beta * (u - e_ref), "S");
            close(found.observables[0].mean, average, "<O>");
            let errors = [
                found.partition.error,
                found.energy.error,
                found.heat.error,
                found.entropy.error,
                found.observables[0].error,
            ];
            assert!(errors.iter().all(|&e| e > 0.0), "{errors:?}");
        }
    }

    /// `<H>` and `<O>` of five seeds on the chain sector come within four
    /// standard errors of the exact values, their mean within two
    /// standard errors of that mean.
    fn within_the_error_bars(sites: usize, samples: usize, krylov: usize, seeds: &[u64]) {
        let model = chain(sites, 0.3);
        let (space, h) = (&model.space, &model.hamiltonian);
        let blocks = [BlockBasis::Fock(
            Sector::new(space, &[Charge::Sz((sites % 2) as isize)]).expect("sector"),
        )];
        let bond = Expr::new(
            Complex::ONE,
            vec![Elem::Sz(FactorId::new(0)), Elem::Sz(FactorId::new(1))],
        );
        let beta = 4.0;
        let (energy, correlation) = exact(h, &bond, space, blocks[0].sector(), beta);
        let mut energies = Vec::new();
        let mut correlations = Vec::new();
        for &seed in seeds {
            let opts = FtlmOpts {
                samples,
                krylov,
                seed,
                ..FtlmOpts::default()
            };
            let found = ftlm(
                h,
                space,
                &blocks,
                &[beta],
                std::slice::from_ref(&bond),
                &opts,
            )
            .expect("ftlm")[0]
                .clone();
            let missed = (found.energy.mean - energy).abs();
            assert!(
                missed <= 4.0 * found.energy.error,
                "seed {seed}: E {missed} against the bar {}",
                found.energy.error
            );
            let missed = (found.observables[0].mean - correlation).abs();
            assert!(
                missed <= 4.0 * found.observables[0].error,
                "seed {seed}: the bond {missed} against the bar {}",
                found.observables[0].error
            );
            energies.push(found.energy);
            correlations.push(found.observables[0].clone());
        }
        // the mean of the seeds, its error that of a mean
        for (values, target) in [
            (energies.as_slice(), energy),
            (correlations.as_slice(), correlation),
        ] {
            let mean: f64 = values.iter().map(|v| v.mean).sum::<f64>() / values.len() as f64;
            let error =
                values.iter().map(|v| v.error * v.error).sum::<f64>().sqrt() / values.len() as f64;
            let missed = (mean - target).abs();
            assert!(missed <= 2.0 * error, "{missed} against the bar {error}");
        }
    }

    /// Random starts of a complete Krylov space land within their error
    /// bars: the `Sz = 0` sector of the chain of nine sites, 126 states,
    /// `R = 40`, three seeds.
    #[test]
    fn random_starts_land_within_the_error_bars() {
        within_the_error_bars(9, 40, 126, &[11, 22, 33]);
    }

    /// The statistical acceptance of the plan: the `Sz = 0` sector of
    /// the spin-1/2 chain of ten sites, 252 states, with `R = 200`
    /// random starts of a complete Krylov space, five fixed seeds. Heavy:
    /// one thousand tridiagonalizations of 252 states, minutes in debug.
    /// `cargo test --lib five_seeds -- --ignored --nocapture`.
    #[test]
    #[ignore = "heavy: one thousand tridiagonalizations of 252 states"]
    fn five_seeds_of_the_heisenberg_sector_land_within_the_error_bars() {
        within_the_error_bars(10, 200, 252, &[11, 22, 33, 44, 55]);
    }

    /// The error bars shrink as the square root of the number of the
    /// samples; a fixed seed gives the same result again, in parallel or
    /// one start vector at a time.
    #[test]
    fn the_error_bars_shrink_as_the_square_root_of_the_samples() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let op = number(&space);
        // the Krylov basis of one vector of the largest block, twenty
        // states, is 6400 bytes: the budget of one vector at a time
        let one_at_a_time = 6400;
        let run = |samples: usize, budget: usize| {
            ftlm(
                &h,
                &space,
                &blocks,
                &[2.0],
                std::slice::from_ref(&op),
                &FtlmOpts {
                    samples,
                    krylov: 64,
                    seed: 5,
                    budget,
                    ..FtlmOpts::default()
                },
            )
            .expect("ftlm")[0]
                .clone()
        };
        let (few, many) = (run(100, DENSE_BUDGET), run(400, DENSE_BUDGET));
        for (a, b) in [
            (few.partition.error, many.partition.error),
            (few.energy.error, many.energy.error),
            (few.heat.error, many.heat.error),
            (few.observables[0].error, many.observables[0].error),
        ] {
            // four times the samples, half the error bar
            let ratio = a / b;
            assert!(
                (1.75..=2.3).contains(&ratio),
                "the error bars {a} and {b}, ratio {ratio}"
            );
        }
        assert_eq!(run(100, DENSE_BUDGET), few);
        assert_eq!(run(100, one_at_a_time), few);
    }

    /// `- d ln Z / d beta` by a numerical derivative is the energy, within
    /// the error bars: the three inverse temperatures share their start
    /// vectors.
    #[test]
    fn the_numerical_derivative_of_the_logarithm_is_the_energy() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let opts = FtlmOpts {
            samples: 64,
            krylov: 64,
            seed: 9,
            ..FtlmOpts::default()
        };
        let (beta, step) = (1.0, 0.05);
        let found = ftlm(
            &h,
            &space,
            &blocks,
            &[beta - step, beta, beta + step],
            &[],
            &opts,
        )
        .expect("ftlm");
        let logarithm = |f: &Ftlm| f.partition.mean.ln() - f.beta * f.emin;
        let derivative = -(logarithm(&found[2]) - logarithm(&found[0])) / (2.0 * step);
        // a conservative bar: the errors of the two ends, uncorrelated
        let error = (found[2].partition.error / found[2].partition.mean
            + found[0].partition.error / found[0].partition.mean)
            / (2.0 * step);
        let missed = (derivative - found[1].energy.mean).abs();
        assert!(
            missed <= 4.0 * (found[1].energy.error + error),
            "{missed} against the bar {}",
            found[1].energy.error + error
        );
    }

    /// The tail is the dense mass above the thresholds: exact with the
    /// unit basis vectors, within four standard errors with random starts
    /// of a complete Krylov space; a short Krylov space biases the step
    /// function, the estimate stays a finite positive mass.
    #[test]
    fn the_tail_is_the_dense_mass_above_the_thresholds() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let beta = 2.0;
        // the thresholds and the dense mass: above the lowest distinct level of every block
        let mut above = Vec::new();
        let (mut z, mut mass) = (0.0f64, 0.0f64);
        let mut e_ref = f64::INFINITY;
        let mut levels = Vec::new();
        for basis in &blocks {
            let sector = basis.sector();
            let e = if sector.is_empty() {
                Vec::new()
            } else {
                eigh(&h.assemble(&space, sector, sector, 0.0).expect("assemble"))
                    .expect("eigh")
                    .0
            };
            e_ref = e_ref.min(e.first().copied().unwrap_or(f64::INFINITY));
            levels.push(e);
        }
        for e in &levels {
            for &energy in e.iter() {
                z += (-beta * (energy - e_ref)).exp();
            }
            above.push(match e.iter().position(|energy| *energy > e[0] + 1e-8) {
                // between two distinct levels
                Some(k) => 0.5 * (e[k - 1] + e[k]),
                None => f64::INFINITY,
            });
        }
        for (e, &threshold) in levels.iter().zip(&above) {
            for &energy in e.iter().filter(|&&energy| energy > threshold) {
                mass += (-beta * (energy - e_ref)).exp();
            }
        }
        let expected = mass / z;
        let exact = ftlm_tail(
            &h,
            &space,
            &blocks,
            &above,
            (e_ref, z),
            beta,
            &FtlmOpts {
                start: Start::Basis,
                ..FtlmOpts::default()
            },
        )
        .expect("tail");
        close(exact.mean, expected, "the tail");
        assert_eq!(exact.error, 0.0);
        let sampled = ftlm_tail(
            &h,
            &space,
            &blocks,
            &above,
            (e_ref, z),
            beta,
            &FtlmOpts {
                samples: 64,
                krylov: 16,
                seed: 3,
                ..FtlmOpts::default()
            },
        )
        .expect("tail");
        let missed = (sampled.mean - expected).abs();
        assert!(
            missed <= 4.0 * sampled.error,
            "{missed} against the bar {}",
            sampled.error
        );
        let short = ftlm_tail(
            &h,
            &space,
            &blocks,
            &above,
            (e_ref, z),
            beta,
            &FtlmOpts {
                samples: 64,
                krylov: 3,
                seed: 3,
                ..FtlmOpts::default()
            },
        )
        .expect("tail");
        assert!(
            short.mean.is_finite() && short.mean >= 0.0,
            "{}",
            short.mean
        );
    }

    /// Fewer than two samples, no Krylov vector, a negative inverse
    /// temperature, a Krylov basis above the budget, a projected block,
    /// no state and an operator that leaves a block are refused; the tail
    /// also refuses another number of thresholds than blocks and a
    /// reference without a positive denominator.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let one = [0.5];
        for opts in [
            FtlmOpts {
                samples: 1,
                ..FtlmOpts::default()
            },
            FtlmOpts {
                krylov: 0,
                ..FtlmOpts::default()
            },
        ] {
            assert!(ftlm(&h, &space, &blocks, &one, &[], &opts).is_err());
            assert!(ftlm_tail(&h, &space, &blocks, &[0.0; 5], (0.0, 1.0), 0.5, &opts).is_err());
        }
        assert!(ftlm(&h, &space, &blocks, &[-1.0], &[], &FtlmOpts::default()).is_err());
        assert!(matches!(
            ftlm(
                &h,
                &space,
                &blocks,
                &one,
                &[],
                &FtlmOpts {
                    budget: 8,
                    ..FtlmOpts::default()
                }
            ),
            Err(Error::CapacityExceeded { .. })
        ));
        let sector = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let projected = [BlockBasis::Projected(
            Projection::new(sector, Matrix::identity(6)).expect("projection"),
        )];
        assert!(ftlm(&h, &space, &projected, &one, &[], &FtlmOpts::default()).is_err());
        assert!(
            ftlm_tail(
                &h,
                &space,
                &projected,
                &[0.0],
                (0.0, 1.0),
                0.5,
                &FtlmOpts::default()
            )
            .is_err()
        );
        assert!(ftlm(&h, &space, &[], &one, &[], &FtlmOpts::default()).is_err());
        let leaving = Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(0))]);
        assert!(
            ftlm(
                &h,
                &space,
                &blocks,
                &one,
                std::slice::from_ref(&leaving),
                &FtlmOpts::default()
            )
            .is_err()
        );
        assert!(
            ftlm_tail(
                &h,
                &space,
                &blocks,
                &[0.0],
                (0.0, 1.0),
                0.5,
                &FtlmOpts::default()
            )
            .is_err()
        );
        assert!(
            ftlm_tail(
                &h,
                &space,
                &blocks,
                &[0.0; 5],
                (0.0, 0.0),
                0.5,
                &FtlmOpts::default()
            )
            .is_err()
        );
    }

    /// The half-filled sector of the eight-site Hubbard chain, 12870
    /// states: twenty random starts of a Krylov dimension of 100, in
    /// release, a timing for `benches/log.md`. Heavy: `cargo test
    /// --release ftlm -- --ignored --nocapture`.
    #[test]
    #[ignore = "heavy: 12870 states, a timing for benches/log.md"]
    fn the_half_filled_chain_of_eight_sites_in_release() {
        let (space, h) = hubbard(8, 1.0, 4.0, 2.0);
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(8)]).expect("sector"),
        )];
        assert_eq!(blocks[0].sector().len(), 12870);
        let opts = FtlmOpts {
            samples: 20,
            krylov: 100,
            seed: 2026,
            ..FtlmOpts::default()
        };
        let start = Instant::now();
        let found = ftlm(&h, &space, &blocks, &[2.0, 5.0], &[], &opts).expect("ftlm");
        println!(
            "ftlm: 20 starts of 100 vectors on 12870 states in {:?}",
            start.elapsed()
        );
        for f in &found {
            println!(
                "beta {}: E = {} +- {}, C = {} +- {}, S = {} +- {}",
                f.beta,
                f.energy.mean,
                f.energy.error,
                f.heat.mean,
                f.heat.error,
                f.entropy.mean,
                f.entropy.error
            );
        }
    }
}
